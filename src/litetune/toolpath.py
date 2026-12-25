"""Measuring a tool-calling model the way an application calls it.

`evaluate.LiteRtLmBackend` asks litert-lm for text and scores the text. That
is the text path, and a FunctionGemma model does not answer on it the way it
answers an application: the runtime renders the declarations into the prompt,
parses the model's output itself, and hands back a structured call. A number
measured by scraping text is a number about a path nobody serves.

So this asks the runtime the question an application asks --
`create_conversation(tools=..., automatic_tool_calling=False)` then
`send_message` -- and reads `tool_calls` off the reply. Three things follow from
that, and each of them is the reason for a piece of this module:

**The runtime's parser is the one being measured, not ours.** A model that
writes a call the runtime cannot read is a model that fails for an application.
The transformers reference produces text and nothing else, and `verify` reads
it with `metrics.runtime_calls`, which follows the runtime's reading of a reply.
In 0.21.0 the binding calls `create_checked` from `conversation.py:481-488`, so
`_ffi.py:1580-1612` raises `LiteRtLmError` (a `RuntimeError`),
"litert_lm_conversation_send_message failed with status <NAME> (<n>): <last
error>": the reason is in the exception
as well as the native log. The last error may carry the model's response, so the
script classifies the log around each reply and never stores that exception text.

**Constrained decoding is a choice the caller makes, and both are measured.**
LiteRT-LM v0.17.1 through v0.21.0 leave it off unless the caller enables it
(`ConstrainedDecodingConfig(enable=True)`; the binding sets nothing otherwise,
`engine.py:487-501`, and the C API's default is false, `c/conversation_internal.h:74`),
so the unconstrained number is what an application gets by default. With it on
the runtime holds the model to the declared grammar -- which can carry a model
that never learned the format, and which, measured on 2026-09-17, removed
arguments written out of declared order. One number from each mode is the only
way to see either, so both are run and neither is reported alone.

**Automatic tool calling is off.** Left on, the runtime would execute the
declared tools and loop until prose. With it off the binding returns the reply
before it reaches `_handle_tool_calls`, so no declared tool can run; if one were
ever asked to, the script stops and says so rather than carry on.

The script runs under `envs.RUNTIME` in the shape `rendering.py` established: a
spec file in, a JSON row file out, one row per prompt in order.
"""

from __future__ import annotations

import functools
import json
import logging
import re
import secrets
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from litetune import devices, envs
from litetune.evaluate import (
    BACKEND_OBSERVED,
    GREEDY,
    RUNTIME_ENGINE_SOURCE,
    DecodeConfig,
    Generation,
    adapter_refusal,
    adapter_selected_note,
    adapters_of,
    bundle_activation_error_of,
    bundle_activation_of,
    cpu_cache_dir,
    cpu_of,
    gpu_evidence,
    gpu_observed,
    gpu_unused,
    lora_spec,
    lora_unbound,
    runtime_engine_spec,
    software_adapter,
    software_adapter_refusal,
    with_adapters,
)
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.metrics import ToolCall, call_format, tool_call_config_fields
from litetune.prompt_mode import PromptMode

logger = logging.getLogger(__name__)

TOOL_PATH_TIMEOUT_S = 3600
# Added to a CPU run's budget per prompt, so its budget grows with the split: a choice.
# The fixed hour alone ended a measured run unfinished -- Gemma 4 E2B's float32 bundle on
# LiteRT-LM 0.20.0's CPU backend, 640 prompts, gave no result after 3600 s, where its int8
# bundle took about 58 minutes (2026-12-14). Not on a GPU, where an engine on a host with
# no usable one has been measured to answer nothing (docs/limitations.md), and the fixed
# hour is how long that is waited out.
TOOL_PATH_PROMPT_TIMEOUT_S = 30
# Added to a run's budget for the LoRA file's binding probe (`evaluate.lora_probe`): a
# choice, the budget one prompt of the text path gets (`LiteRtLmBackend.timeout_s`).
LORA_PROBE_TIMEOUT_S = 300


class ToolPathError(RuntimeError):
    """The tool path could not be measured at all. Never a statement about the model."""


class ConversationRefused(ToolPathError):
    """The runtime would not create a conversation with these declarations in this mode."""


class NotMeasured(ToolPathError):
    """The runtime replied to the run, and not in a way litetune reads as the model's.

    Apart from its parent because it is the one failure a grammar-on run may
    be reported with while the grammar-off run stands: the script ran to its
    end and wrote every row. Anything else ends the run in either mode.
    """


_TOOL_PATH_SCRIPT = (
    r'''
"""The runtime's answer to each prompt, through its own tool path."""
import json
import os
import re
import sys
from pathlib import Path
'''
    + RUNTIME_ENGINE_SOURCE
    + r'''

# The substring in 0.21.0's status-bearing exception when the runtime gave no
# reply (`conversation.py:481-488`, `_ffi.py:1580-1612`). The last error is in
# that exception too, but may carry the model's response, so it is not stored.
# Anything else `send_message` raises is not an answer from the model -- an API
# change, memory, a closed conversation -- and ends the run as a harness failure
# rather than being scored, in either decoding mode.
NO_REPLY = "send_message failed"

# 0.21.0's sentence when the LLGuidance provider cannot build the tool-call
# constraint for one message (`llg_constraint_provider.cc:252-254`), returned to the
# send through `conversation.cc:733-737`. The rest of it is LLGuidance's own error,
# which is not kept.
LLG_ROW_REFUSAL = "Failed to create LLGuidance constraint"

# The line an ANTLR parser or lexer writes for an error: `line <n>:<col> ...`.
ANTLR_LINE = re.compile(r"^line [0-9]+:[0-9]+ ")

# absl's line prefix: severity, date, time, thread, file:line].
ABSL_PREFIX = re.compile(r"^[IWEF][0-9]{4} [0-9:.]+ +[0-9]+ [^ \]]+:[0-9]+\] *")

# Written to the log on lines of their own before and after each reply, so a
# process that dies mid-reply leaves its log cut into prompts and the parent
# reads only the one it died on. Each begins with a token the parent draws for
# the run, which no model output can carry, because the log holds the model's
# text too.
STARTED = "started prompt"
FINISHED = "finished prompt"

# The script's exit when the runtime would not create a conversation at all.
CREATE_REFUSED = 4
# The script's exit when the engine was built on a software adapter.
SOFTWARE_ADAPTER = 5
# The script's exit when the bundle is not typed as the family needs: its runtime
# reader would hand every call back as text, and the rows would read as a model
# that never called a tool.
WRONG_TYPE = 6
# The script's exit when the bundle does not carry the tool_call_config the family
# needs: its runtime reader would hand every call back as text, the same way.
WRONG_CALL_CONFIG = 7


def bundle_model_type(path):
    """The `llm_model_type` case the bundle's LlmMetadata sets, or None. Raises when unread."""
    meta = llm_metadata_of(path)
    if meta is None or not meta.HasField("llm_model_type"):
        return None
    return meta.llm_model_type.WhichOneof("model_type")


def bundle_call_config(path):
    """The bundle's LlmMetadata `tool_call_config`, as a dict, or None. Raises when unread.

    Read through this runtime's own builder, whose proto has the field from
    LiteRT-LM 0.19.0: an older one would read the bytes as an unknown field and
    report none, so it is refused instead.
    """
    meta = llm_metadata_of(path)
    if meta is None:
        return None
    if "tool_call_config" not in meta.DESCRIPTOR.fields_by_name:
        raise ValueError(
            "this runtime's litert_lm_builder has no tool_call_config field to read it with"
        )
    if not meta.HasField("tool_call_config"):
        return None
    config = meta.tool_call_config
    read = {"fence_start": config.fence_start, "fence_end": config.fence_end}
    if config.HasField("regex_syntax"):
        read["tool_call_regex"] = config.regex_syntax.tool_call_regex
        read["argument_regex"] = config.regex_syntax.argument_regex
    return read


def llm_metadata_of(path):
    """The bundle's LlmMetadata, parsed from its section's bytes, or None. Raises when unread.

    The header's sections are read by type name, through this runtime's builder.
    """
    import io

    from litert_lm_builder import litertlm_core as core
    from litert_lm_builder import litertlm_peek as peek

    header = peek.read_litertlm_header(str(path), io.StringIO())
    listed = header.SectionMetadata()
    for index in range(listed.ObjectsLength() if listed else 0):
        section = listed.Objects(index)
        try:
            name = core.any_section_data_type_to_string(section.DataType())
        except ValueError:
            continue
        if name != "LlmMetadataProto":
            continue
        from litert_lm_builder.runtime.proto import llm_metadata_pb2

        begin, end = section.BeginOffset(), section.EndOffset()
        if not 0 <= begin <= end <= os.path.getsize(path):
            raise ValueError(
                "its LlmMetadata section spans bytes %d to %d of a %d-byte file"
                % (begin, end, os.path.getsize(path))
            )
        with open(path, "rb") as handle:
            handle.seek(begin)
            data = handle.read(end - begin)
        meta = llm_metadata_pb2.LlmMetadata()
        meta.ParseFromString(data)
        return meta
    return None


# Why a bundle typed lfm2 has no grammar-on mode, on every runtime read: LiteRT-LM
# v0.21.0's `Lfm2DataProcessor::Create` logs a warning, "Constrained decoding is not
# supported for Lfm2DataProcessor." (`lfm2_data_processor.cc:52-55`), and builds no
# constraint, so with it enabled the reply is decoded without one (commit 4630f51c).
# Through v0.20.0 the same sentence was a FAILED_PRECONDITION and no conversation was
# created (lora_project/measurements/2026-12-14-tool-formats-research/).
LFM2_NO_GRAMMAR = (
    "the bundle is typed lfm2, and LiteRT-LM's LFM2 reader has no grammar: with constrained "
    "decoding on, 0.21.0 logs a warning (Lfm2DataProcessor) and decodes without one, while "
    "this mode would be reported as grammar on"
)

# Why a bundle typed qwen3 or qwen2p5 has no grammar-on mode: both get
# `Qwen3DataProcessor` (`model_data_processor_factory.cc`, LiteRT-LM v0.20.0 to v0.21.0),
# which does not override `CreateConstraint`; the base class's Unimplemented is what a
# conversation with constrained decoding enabled gets, and `conversation.cc` then decodes
# without a constraint and says nothing. Measured 2026-12-14 on LiteRT-LM 0.20.0: Qwen3-0.6B's
# and Qwen2.5-0.5B-Instruct's tuned int8 bundles gave the same reply with it on as off on 40
# of 40 prompts each (MEASUREMENTS.md).
QWEN_NO_GRAMMAR = (
    "the bundle is typed %s, and LiteRT-LM's Qwen reader (Qwen3DataProcessor) has no grammar: "
    "with constrained decoding on it decodes without one and says nothing, so this mode would "
    "be the grammar-off run reported as grammar on"
)


# Why a bundle typed generic_model has no grammar-on mode: LiteRT-LM's
# `GenericDataProcessor` does not override `CreateConstraint`, whose base answers
# UNIMPLEMENTED (`model_data_processor.h`), and a conversation opened with constrained
# decoding on takes that as no constraint and decodes without one (`conversation.cc`,
# v0.20.2; `:722-736` at v0.21.0, `model_data_processor.h:129-131`). On a Qwen 3.5
# bundle carrying its tool_call_config, 0.20.1 and a 0.21.0 nightly handed back the
# same call with it on as off, a one-prompt probe
# (lora_project/measurements/2026-12-15-qwen35-tools/).
GENERIC_NO_GRAMMAR = (
    "the bundle is typed generic_model, and LiteRT-LM's generic reader has no grammar: with "
    "constrained decoding on it decodes without one, while this mode would be reported as "
    "grammar on"
)


# The bundle types whose LiteRT-LM reader has no grammar, and why, by type.
NO_GRAMMAR = {
    "lfm2": LFM2_NO_GRAMMAR,
    "qwen3": QWEN_NO_GRAMMAR % "qwen3",
    "qwen2p5": QWEN_NO_GRAMMAR % "qwen2p5",
    "generic_model": GENERIC_NO_GRAMMAR,
}

# The bundle types the grammar-on mode is offered for: those whose LiteRT-LM v0.21.0 reader
# overrides `CreateConstraint` and builds the LLGuidance tool-call constraint. gemma3 and
# gemma3n get `Gemma3DataProcessor`, function_gemma `FunctionGemmaDataProcessor`, gemma4
# `Gemma4DataProcessor` (`model_data_processor_factory.cc:341-363`), and these three are the
# readers in `runtime/conversation/model_data_processor/` that override it. Every other reader
# answers the base class's UNIMPLEMENTED (`model_data_processor.h:129-131`), which a
# conversation with constrained decoding on takes as no constraint (`conversation.cc:722-738`),
# so its rows would be the grammar-off run reported as grammar on. An allowlist, not the types
# above alone: a type nobody read would otherwise be offered the mode by default.
GRAMMAR_TYPES = ("gemma3", "gemma3n", "function_gemma", "gemma4")

NO_CONSTRAINT = (
    "the bundle is typed %s, and LiteRT-LM 0.21.0's reader for that type builds no tool-call "
    "grammar (it does not override CreateConstraint): with constrained decoding on it decodes "
    "without one, while this mode would be reported as grammar on"
)

# The first LiteRT-LM release whose Gemma readers build their grammar from any tokenizer.
ANY_TOKENIZER_FROM = (0, 21, 0)


def release_of(version):
    """(major, minor, patch) of a litert-lm version string, or None when it reads as none."""
    found = re.match(r"([0-9]+)\.([0-9]+)\.([0-9]+)", version or "")
    return tuple(int(part) for part in found.groups()) if found else None


def tokenizer_sections(path):
    """The tokenizer section types the bundle's header lists, e.g. {"SP_Tokenizer"}.

    Read for the grammar on a runtime before v0.21.0: there LiteRT-LM builds its
    constraint only from a SentencePiece tokenizer, and where it cannot build one
    v0.16.1 refused the conversation and v0.17.1 through v0.20.0 log a warning
    ("Constrained decoding is only supported for SentencePiece tokenizer.") and decode
    unconstrained. In v0.20.0 that is the path of the default build, which defines
    `LITERT_LM_USE_FST_TOOL_CALL_CONSTRAINTS` (`gemma3_data_processor.cc:128-131`,
    `function_gemma_data_processor.cc:204-207`). Raises when the header cannot be read.
    """
    import io

    from litert_lm_builder import litertlm_core as core
    from litert_lm_builder import litertlm_peek as peek

    metadata = peek.read_litertlm_header(str(path), io.StringIO())
    sections = metadata.SectionMetadata()
    found = set()
    for i in range(sections.ObjectsLength() if sections else 0):
        try:
            name = core.any_section_data_type_to_string(sections.Objects(i).DataType())
        except ValueError:
            continue  # a section type this builder does not name is not a tokenizer it knows
        if name in ("SP_Tokenizer", "HF_Tokenizer_Zlib"):
            found.add(name)
    return found


def grammar_refusal(spec, version):
    """Why the grammar-on mode cannot be what it says, or None when it can.

    `version` is the litert-lm the script runs under (`runtime_version`), or None.
    """
    if not spec["constrained"]:
        return None
    try:
        typed = bundle_model_type(spec["model"])
    except (ImportError, AttributeError):
        # The builder's API, not the bundle: every family's grammar-on mode would
        # read as declined, so the run ends instead.
        raise
    except Exception as exc:  # noqa: BLE001
        return (
            "could not read the bundle's model type (%s: %s), so whether the runtime has a "
            "grammar for it is not established" % (type(exc).__name__, exc)
        )
    if typed not in GRAMMAR_TYPES:
        return NO_GRAMMAR.get(typed) or NO_CONSTRAINT % (typed or "nothing")
    release = release_of(version)
    if release is not None and release >= ANY_TOKENIZER_FROM:
        # From v0.21.0 the Gemma 3, FunctionGemma and Gemma 4 readers build the grammar
        # through LLGuidance from whichever tokenizer the bundle carries
        # (`gemma3_data_processor.cc:121-127`, `function_gemma_data_processor.cc:188-195`,
        # `gemma4_data_processor.cc:115-151`, `llg_constraint_provider.cc:262-293`), and
        # refuse the conversation where they cannot.
        return None
    try:
        found = tokenizer_sections(spec["model"])
    except Exception as exc:  # noqa: BLE001
        return (
            "could not read which tokenizer the bundle carries (%s: %s), so whether the "
            "runtime can apply its grammar is not established" % (type(exc).__name__, exc)
        )
    if "SP_Tokenizer" not in found:
        return (
            "the bundle carries no SentencePiece tokenizer (%s), and the runtime is %s: "
            "v0.17.1 through v0.20.0 build the grammar only with one and decode without it "
            "otherwise, while this mode would be reported as grammar on"
            % (
                ", ".join(sorted(found)) or "no tokenizer section",
                "of a version that was not read"
                if not version
                else "litert-lm %s, %s"
                % (version, "older than 0.21.0" if release else "not read as a release"),
            )
        )
    return None


def text_of(reply):
    """Whatever prose came back beside the call, for the record.

    A tool-calling reply usually has none. It is kept because a model that
    answered in prose instead of calling anything is a result worth seeing, and
    a row with no call and no text cannot be told apart from a row that failed.
    """
    content = reply.get("content") or []
    if isinstance(content, str):
        # A v0.18.0 `Message` keeps a string `content` as the string.
        return content
    parts = []
    for item in content:
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            parts.append(item["text"])
        elif isinstance(item, str):
            parts.append(item)
    return "".join(parts)


def calls_of(reply):
    """Every `tool_calls` entry, flattened to name and arguments.

    The runtime returns the OpenAI shape, `{"type": "function", "function":
    {...}}`. All of them, not the first: an application acts on each call it
    is handed, so a second one the target does not ask for is part of the
    answer.

    From litert-lm 0.18.0 `send_message` returns a `Message`, whose `tool_calls`
    are rebuilt from the call's fields (`_messages.py`, `_parse_json_fields`):
    arguments given as a JSON string holding an object come back as that
    object and any other non-object as `{}`, a missing name as `""`, and a call
    whose `function` is not a mapping is dropped. A name that is not a string
    passes through, and the parent's check of a row's shape
    (`ToolPathRow.read`) still refuses it. What keeps a malformed call out of a
    measurement is the runtime's parser, not `Message`: FunctionGemma's writes
    a string name and an object for every call, `{}` when none was written
    (`fc_parser.rs`, `enter_functionCall`).
    """
    calls = []
    for entry in reply.get("tool_calls") or []:
        function = entry.get("function", entry) if isinstance(entry, dict) else {}
        calls.append({"name": function.get("name"), "arguments": function.get("arguments") or {}})
    return calls


def logged(action, log_path, row, mark):
    """Run `action` with file descriptor 2 appended to `log_path`.

    Returns (reply, no-reply exception, what the runtime logged). LiteRT-LM
    0.21.0 includes the last error in its exception (`conversation.py:481-488`,
    `_ffi.py:1580-1612`), but that text may include the model's response and is
    not stored. The descriptor is redirected because `sys.stderr` is not where
    native code writes. Into a file the
    parent can read, not a temporary one: if native code aborts mid-call, the
    reason it wrote would otherwise vanish with the process. The reply's lines
    sit between its two marks, so the parent can tell them from the others.
    """
    sys.stderr.flush()
    saved = os.dup(2)
    with open(log_path, "ab") as capture:
        capture.write(f"\n{mark} {STARTED} {row}\n".encode("utf-8"))
        capture.flush()
        start = capture.tell()
        os.dup2(capture.fileno(), 2)
        try:
            result, error = action(), None
        except RuntimeError as exc:
            if NO_REPLY not in str(exc):
                raise
            result, error = None, exc
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
    with open(log_path, "rb") as written:
        written.seek(start)
        log = written.read().decode("utf-8", errors="replace")
    with open(log_path, "ab") as capture:
        capture.write(f"\n{mark} {FINISHED} {row}\n".encode("utf-8"))
    return result, error, log


def reason_of(log, quote=True, raised=""):
    """(kind, reason) for a reply the runtime did not give, without the model's text.

    A parse failure's message carries the model's code block and full response
    (`parser_utils.cc`), and that must not travel into a manifest a bundle
    ships, so a parse failure is its kind alone. In 0.21.0 the exception carries
    the same last error (`_ffi.py:1580-1612`), so the reason kept is never the
    exception's: the kind is read off the log and the exception, and any other
    reason is quoted from the log alone. The two kinds are told apart by the runtime's own
    sentences, in `liblitert-lm` 0.17.1 through 0.21.0
    (`parser_utils.cc:211`, `:218`, `tasks.cc:704`, `:1076` at v0.21.0). One more
    sentence is named rather than quoted on any version: "Failed to create LLGuidance
    constraint" (`llg_constraint_provider.cc:252-254`), 0.21.0's when the provider
    cannot build the tool-call constraint for a message, which the send returns
    (`conversation.cc:733-737`). Its kind is `other` and the LLGuidance error after
    it is not kept. The provider's own refusal, "Failed to create the LLGuidance tool
    call constraint provider" (`:287`), is not read here: it comes when the
    conversation is created, which ends the mode as CREATE_REFUSED before any row.
    Any other reason is the runtime's last
    error line, or its last line -- only where `quote` says the runtime is
    the version those sentences were read from: on another, a parse failure
    worded differently would land here, model text and all.

    `raised` is the binding's exception text, read for the kind and never kept:
    a reply LFM2's call parser rejects left no such sentence on the log of
    LiteRT-LM 0.20.0, only the ANTLR parser's own lines, which quote the model
    (measured 2026-12-14 on LFM2.5-350M's int8 bundle), while the exception
    carries the status `ParseTextAndToolCalls` returned (`parser_utils.cc`,
    `_ffi.py` `check_status`). A Qwen bundle's JSON parser refusing a reply on the
    same runtime wrote nothing to the log at all, and the exception carried the
    same sentence (measured 2026-12-14 on Qwen2.5-0.5B-Instruct's int4 bundle).
    """
    if "Failed to parse tool calls" in log or "Failed to parse tool calls" in raised:
        return "parse", "its call parser rejected the generation"
    if "Input token ids are too long" in log or "Input token ids are too long" in raised:
        return (
            "too_long",
            "the prompt, with the declarations the runtime renders into it, reached the "
            "bundle's token limit",
        )
    if LLG_ROW_REFUSAL in log or LLG_ROW_REFUSAL in raised:
        return "other", "the runtime could not build this reply's tool-call grammar (LLGuidance)"
    if not quote:
        return "other", "not quoted: litetune read the log of another runtime version"
    lines = [ABSL_PREFIX.sub("", line).strip() for line in log.splitlines()]
    # Not the ANTLR parser's own lines (`line 1:12 no viable alternative at input
    # '...'`), which quote the model.
    lines = [line for line in lines if line and not ANTLR_LINE.match(line)]
    errors = [line for line in lines if "rror" in line or "ailed" in line] or lines
    return "other", (errors[-1] if errors else "nothing in its log")[:200]


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))

    import litert_lm

    def quiet():
        try:
            litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
        except AttributeError:
            pass

    # On the GPU not before the engine exists: building it is when the runtime
    # logs, at INFO, the adapter it selected, which the parent reads off stderr
    # (`evaluate.adapters_of`); at ERROR that line is not written.
    if spec.get("backend", "cpu") != "gpu":
        quiet()

    executed = []
    version = runtime_version()

    class Declared(litert_lm.Tool):
        """A declaration the runtime renders and must never run.

        `create_conversation` takes `Tool` instances, never raw JSON: it asks
        each for `get_tool_description()`. Handing the file's entries back
        unchanged keeps the runtime's own refusal as the refusal. `execute` is
        unreachable with automatic tool calling off; if it is reached it is
        recorded, because the binding catches what it raises and would feed
        the text back to the model as a tool response.
        """

        def __init__(self, description):
            self._description = description

        def get_tool_description(self):
            return self._description

        def execute(self, param):
            executed.append(self._description.get("function", {}).get("name"))
            return {"error": "not executed: litetune is measuring, not running tools"}

    conversation_args = {
        "sampler_config": litert_lm.SamplerConfig(
            top_k=1, top_p=1.0, temperature=1.0, seed=0
        ),
        "max_output_tokens": spec["max_tokens"],
        "tools": [Declared(entry) for entry in spec["tools"]],
        "automatic_tool_calling": False,
        "constrained_decoding_config": litert_lm.ConstrainedDecodingConfig(
            enable=spec["constrained"]
        ),
        # The LoRA file, on every conversation, when one is measured.
        **lora_kwargs(spec),
        # The template's `enable_thinking`, where the checkpoint trained with one.
        **thinking_kwargs(spec),
    }

    needed = spec.get("model_type")
    if needed:
        try:
            carried = bundle_model_type(spec["model"])
        except Exception as exc:  # noqa: BLE001
            carried = "unread (%s: %s)" % (type(exc).__name__, exc)
        if carried != needed:
            sys.stderr.write(
                "the bundle is typed %s where this family needs %s: LiteRT-LM picks the reader "
                "of a reply's calls by the bundle's type, and with another it would not hand "
                "back this family's calls; convert litertlm writes the type\n"
                % (carried or "nothing", needed)
            )
            return WRONG_TYPE

    wanted = spec.get("call_config")
    if wanted:
        try:
            carried = bundle_call_config(spec["model"])
        except ImportError as exc:
            # The runtime environment, not the bundle: its builder cannot read field 15.
            raise RuntimeError(
                "this runtime environment cannot read a bundle's tool_call_config (%s); the "
                "bundle was not judged" % exc
            ) from exc
        except Exception as exc:  # noqa: BLE001
            if "has no tool_call_config" in str(exc):
                raise RuntimeError(
                    "this runtime environment's litert_lm_builder has no tool_call_config "
                    "field, so the bundle's could not be read; the bundle was not judged"
                ) from exc
            carried = "unread (%s: %s)" % (type(exc).__name__, exc)
        if carried != wanted:
            # The type it is read in, generic_model, is the family's `model_type` above.
            sys.stderr.write(
                "the bundle does not carry the tool_call_config this family's calls are read "
                "with; without it the runtime hands back every call as text. convert litertlm "
                "writes it. The bundle carries %s; this family needs %s\n"
                % (json.dumps(carried) if carried else "none", json.dumps(wanted))
            )
            return WRONG_CALL_CONFIG

    refused = grammar_refusal(spec, version)
    if refused is not None:
        sys.stderr.write(refused + "\n")
        return CREATE_REFUSED

    rows = []

    def make():
        # The run's own cache directory, which the parent creates on either backend
        # (`ToolPathBackend.generate`); none named leaves the runtime its default.
        cache = {"cache_dir": spec["cache_dir"]} if spec.get("cache_dir") is not None else {}
        return litert_lm.Engine(spec["model"], **cache, **engine_kwargs(spec))

    on_gpu = spec.get("backend", "cpu") == "gpu"
    # On the GPU the adapter the runtime names while the engine is built is
    # read here too, so a software one ends the run before its first reply.
    built, software = build_watching_adapter(make) if on_gpu else (make(), None)
    import contextlib

    with contextlib.ExitStack() as engines:
        engine = engines.enter_context(built)
        if software is not None:
            sys.stderr.write(
                "stopped once the engine was built: LiteRT-LM selected a software adapter, "
                "%s, which computes on the CPU\n" % (software.get("name") or software.get("raw"))
            )
            return SOFTWARE_ADAPTER
        if on_gpu:
            quiet()
        # Once the engine exists, which is when a GPU engine opens the GPU.
        at_engine = device_report()
        # The LoRA file's binding on this engine, before the first prompt.
        probed = lora_probe(spec, lambda: contextlib.nullcontext(engine))
        for index, prompt in enumerate(spec["prompts"]):
            if index and spec.get("engine_per_prompt"):
                # An Engine per prompt, the previous one closed first: for a model
                # whose state a session on a shared Engine does not reset
                # (`ModelRules.engine_per_prompt_reason`, google-ai-edge/LiteRT-LM#3165),
                # a prompt sharing the declarations with the one before would be
                # answered from that one's state.
                engines.close()
                engine = engines.enter_context(make())
            # One conversation per prompt: each row is a first turn, the way
            # every other measurement in this project asks it.
            try:
                conversation = engine.create_conversation(**conversation_args)
            except Exception as exc:  # noqa: BLE001
                # Not a row failure. If a conversation with these declarations
                # cannot be created, no row can be measured and reporting the
                # rest as wrong answers would be a lie about the model.
                sys.stderr.write(
                    "could not create a conversation with declarations: "
                    f"{type(exc).__name__}: {exc}\n"
                )
                return CREATE_REFUSED
            with conversation:
                reply, exc, log = logged(
                    lambda: conversation.send_message(prompt), spec["log"], index, spec["mark"]
                )
            if executed:
                sys.stderr.write(
                    f"the runtime executed the declared tool {executed[0]!r} while measuring, "
                    "with automatic tool calling off\n"
                )
                return 3
            if exc is not None:
                # A result about this row: the runtime gave no reply an
                # application could act on. Its reason is in its log.
                kind, reason = reason_of(
                    log, quote=version == spec["log_read_from"], raised=str(exc)
                )
                rows.append(
                    {"index": index, "calls": [], "text": "", "error": reason, "kind": kind}
                )
                continue
            rows.append(
                {
                    "index": index,
                    "calls": calls_of(reply),
                    "text": text_of(reply),
                    "error": None,
                    "kind": None,
                }
            )
        # Inside the engine's lifetime: its GPU time is read off a client
        # that exists only while the engine does.
        device = run_report(spec, at_engine, device_report())
        if probed is not None:
            device["lora"] = probed
    Path(spec["out"]).write_text(
        json.dumps({"runtime_version": version, "rows": rows, "device": device}),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
)


@functools.cache
def _script() -> dict[str, Any]:
    """The script's own definitions, for the parent to apply the same rules.

    Read from the one source rather than copied, so the mark the script writes
    and the reason it would have given are the ones the parent reads a crashed
    run's log with.
    """
    namespace: dict[str, Any] = {"__name__": "litetune_toolpath_script"}
    exec(compile(_TOOL_PATH_SCRIPT, "litetune toolpath script", "exec"), namespace)  # noqa: S102
    return namespace


def _said_before_dying(log: Path, mark: str, quote: bool) -> str:
    """Why a run that died mid-reply died, from that reply's lines only.

    The log holds every earlier reply's lines too, and a parse failure's carry
    the model's code block and full response (`parser_utils.cc`), so they are
    never quoted: the lines after the last reply that started and never
    finished go through the rule the script uses for a row. Empty when the run
    died outside a reply. The marks carry the run's own token, which no line
    the model wrote can.
    """
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    script = _script()
    marks = list(
        re.finditer(
            rf"^{re.escape(mark)} ({script['STARTED']}|{script['FINISHED']}) ([0-9]+)$",
            text,
            re.MULTILINE,
        )
    )
    if not marks or marks[-1].group(1) != script["STARTED"]:
        return ""
    _, reason = script["reason_of"](text[marks[-1].end() :], quote=quote)
    return f" on prompt {marks[-1].group(2)}: {reason}"


@dataclass(frozen=True)
class ToolPathRow:
    """One prompt's answer through the tool path.

    No calls and no error is a real result -- the model answered without
    calling anything. `error` is set when the runtime gave no reply at all,
    with `kind` saying why: `parse` for its call parser rejecting the
    generation, `too_long` for a prompt at the bundle's token limit, `other`
    for anything else it logged. The first two are scored as wrong answers,
    counted apart so the reason is visible: an application got nothing it
    could act on. `other` is not the model's to answer for, and a mode with one
    is not scored (`_refuse_a_mode_with_unread_reasons`).
    """

    index: int
    calls: tuple[dict[str, Any], ...] = ()
    text: str = ""
    error: str | None = None
    kind: str | None = None

    def __post_init__(self) -> None:
        # The states a reply can be in, and no others: every count and every
        # score below reads a row as exactly one of them.
        if (self.error is None) != (self.kind is None) or self.kind not in (
            None,
            *NO_REPLY_KINDS,
        ):
            raise ToolPathError(
                f"row {self.index} has error {self.error!r} and kind {self.kind!r}: a reply the "
                f"runtime did not give has both, and its kind is one of {NO_REPLY_KINDS}"
            )
        if self.error is not None and self.calls:
            raise ToolPathError(f"row {self.index} has both a reply and no reply")

    @property
    def refused(self) -> bool:
        return self.error is not None

    @property
    def handed(self) -> list[ToolCall] | None:
        """What an application is handed: `None` for no reply, else these calls in order.

        The shape `metrics.runtime_calls` gives a text, so the two compare as
        the same kind of thing. The arguments arrive typed -- `1234.0`, `True`
        -- and `ToolCall` keeps that beside the flattened view the comparison
        uses. Nothing is re-rendered and nothing is re-parsed on the way: the
        point of this path is that the runtime's parser is the one being
        measured.
        """
        if self.refused:
            return None
        return [ToolCall(name=c["name"], args=dict(c["arguments"])) for c in self.calls]

    @classmethod
    def read(cls, position: int, row: Any) -> ToolPathRow:
        """A row as the script wrote it. Raises `ToolPathError` for anything else."""
        if not isinstance(row, dict) or row.get("index") != position:
            raise ToolPathError(
                f"the tool-path script wrote row {position} as {str(row)[:200]}, which is not "
                "that row"
            )
        calls = row.get("calls")
        if not isinstance(calls, list) or not all(
            isinstance(c, dict)
            and isinstance(c.get("name"), str)
            and isinstance(c.get("arguments"), dict)
            for c in calls
        ):
            raise ToolPathError(f"the tool-path script wrote row {position} with calls {calls!r}")
        error = row.get("error")
        return cls(
            index=position,
            calls=tuple(calls),
            text=str(row.get("text") or ""),
            error=None if error is None else str(error),
            kind=row.get("kind"),
        )


NO_REPLY_KINDS = ("parse", "too_long", "other")


@dataclass
class ToolPathProbe:
    """Runs the script above in the runtime's environment, once per decoding mode."""

    model: Path
    declarations: list
    max_tokens: int = 128
    env: envs.StageEnv = envs.RUNTIME
    auto_provision: bool = True
    timeout_s: int = TOOL_PATH_TIMEOUT_S
    # The litert-lm backend asked for, in the word `evaluate.CANDIDATE_BACKENDS`
    # lists. It used to be `Backend.CPU()` written into the script, with no
    # reason given anywhere; the tool path ran on Metal on 2026-09-25 with it
    # changed, 40 of 40 rows answered and every function name agreeing with
    # the CPU run.
    backend_flag: str = "cpu"
    # The CPU engine's thread count, from `devices.runtime_cpu_threads`; `None`
    # passes none and leaves the runtime's default. Ignored on the GPU.
    thread_count: int | None = None
    # The LoRA file every conversation is opened with, and the slots' rank.
    lora_file: Path | None = None
    lora_rank: int | None = None
    # What every conversation asks the template for as `enable_thinking`; `None` asks nothing.
    enable_thinking: bool | None = None
    # The `llm_model_type` case the family's runtime reads its calls by
    # (`ModelRules.bundle_model_type`); a bundle typed otherwise is not measured.
    model_type: str | None = None
    # The call format whose `tool_call_config` the bundle has to carry
    # (`ModelRules.bundle_call_config`); a bundle without it is not measured.
    call_config: str | None = None
    # Why each prompt gets an Engine of its own (`ModelRules.engine_per_prompt_reason`);
    # empty for one Engine per mode.
    engine_per_prompt_reason: str = ""
    # What the script saw of its process after building the engine.
    device_report: dict[str, Any] | None = field(default=None, init=False)
    # Filled by `observe`, from the runtime's own metadata: which runtime
    # produced the rows, because a manifest that cannot say so cannot be
    # compared with a run on another one.
    runtime_version: str | None = field(default=None, init=False)

    def observe(
        self,
        prompts: Sequence[str],
        constrained: bool,
        events: EventStream | None = None,
    ) -> list[ToolPathRow]:
        """One row per prompt, in order. Raises only when nothing could be measured."""
        if self.auto_provision:
            self.env.provision(events=events)
        with tempfile.TemporaryDirectory(prefix="litetune-toolpath-") as tmp:
            work = Path(tmp)
            # As `LiteRtLmBackend.generate`: the verify run's cache folder on the CPU, whose
            # default writes one beside --model, and a cache of this run's own on the GPU.
            cache_dir: str | None = cpu_cache_dir()
            if self.backend_flag == "gpu":
                cache = work / "cache-toolpath"
                cache.mkdir()
                cache_dir = str(cache)
            script = work / "toolpath.py"
            script.write_text(_TOOL_PATH_SCRIPT, encoding="utf-8")
            out = work / "rows.json"
            log = work / "runtime.log"
            spec = work / "spec.json"
            mark = f"litetune-{secrets.token_hex(8)}"
            spec.write_text(
                json.dumps(
                    {
                        "model": str(self.model),
                        "prompts": list(prompts),
                        "tools": self.declarations,
                        "max_tokens": self.max_tokens,
                        "constrained": constrained,
                        "model_type": self.model_type,
                        "call_config": (
                            tool_call_config_fields(call_format(self.call_config))
                            if self.call_config
                            else None
                        ),
                        "engine_per_prompt": bool(self.engine_per_prompt_reason),
                        "cache_dir": cache_dir,
                        **runtime_engine_spec(self.backend_flag, self.thread_count),
                        **lora_spec(self.lora_file, self.lora_rank),
                        **(
                            {"enable_thinking": self.enable_thinking}
                            if self.enable_thinking is not None
                            else {}
                        ),
                        "out": str(out),
                        "log": str(log),
                        "mark": mark,
                        "log_read_from": GRAMMAR_OFF_BY_DEFAULT_IN,
                    }
                ),
                encoding="utf-8",
            )
            if events:
                events.note(
                    f"tool path: {len(prompts)} prompts, "
                    f"{'constrained' if constrained else 'unconstrained'}",
                    total=len(prompts),
                    constrained=constrained,
                )
            budget = (
                self.timeout_s
                + (TOOL_PATH_PROMPT_TIMEOUT_S * len(prompts) if self.backend_flag == "cpu" else 0)
                + (LORA_PROBE_TIMEOUT_S if self.lora_file is not None else 0)
            )
            try:
                proc = self.env.run(["python", str(script), str(spec)], timeout=budget)
            except subprocess.TimeoutExpired as expired:
                said = (
                    f"the tool-path script gave no result after {budget}s on the "
                    f"{self.backend_flag} backend"
                )
                raise ToolPathError(self._adapter_first(expired.stderr, said)) from None
            except OSError as exc:
                raise ToolPathError(f"could not start the tool-path script: {exc}") from exc
            if proc.returncode != 0 or not out.is_file():
                reading = read_returncode(proc.returncode)
                # Where a native abort mid-reply leaves its reason: the log,
                # which fd 2 pointed at. Outside a reply it is stderr. The log
                # is quoted only where the environment pins the runtime whose
                # sentences were read, as the script quotes a row's.
                pinned = f"litert-lm=={GRAMMAR_OFF_BY_DEFAULT_IN}" in getattr(
                    self.env, "requirements", ()
                )
                stderr = (proc.stderr or "").strip()[-400:]
                said = (
                    f"the tool-path script {reading.describe('the model')}"
                    f"{_said_before_dying(log, mark, pinned)}; stderr: {stderr or 'empty'}"
                )
                # A software adapter is said before anything else the run
                # failed on, and is not the grammar's refusal.
                first = self._adapter_first(proc.stderr, said)
                if first != said:
                    raise ToolPathError(first)
                if proc.returncode == _script()["CREATE_REFUSED"]:
                    raise ConversationRefused(said)
                raise ToolPathError(said)
            try:
                written = json.loads(out.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ToolPathError(f"the tool-path script's output is unreadable: {exc}") from exc
        rows = written.get("rows") if isinstance(written, dict) else None
        if not isinstance(rows, list) or len(rows) != len(prompts):
            raise ToolPathError(
                f"the tool-path script wrote {len(rows) if isinstance(rows, list) else 'no'} rows "
                f"for {len(prompts)} prompts"
            )
        self.runtime_version = written.get("runtime_version")
        device = written.get("device")
        self.device_report = with_adapters(
            device if isinstance(device, dict) else None, proc.stderr
        )
        if self.lora_file is not None:
            # Read off the probe the script ran on the engine that answered
            # (`evaluate.lora_probe`): without it every call could be the base's.
            unbound = lora_unbound(
                device if isinstance(device, dict) else {}, "the tool path's runtime"
            )
            if unbound is not None:
                raise ToolPathError(unbound)
        # Rows from a software adapter are the CPU's, which the runtime reports
        # as a success; none of them is a GPU row. On Linux a finished run must
        # also have named a hardware adapter (`evaluate.adapter_refusal`).
        if self.backend_flag == "gpu":
            refused = adapter_refusal(adapters_of(proc.stderr), finished=True)
            if refused is not None:
                raise ToolPathError(refused)
        return [ToolPathRow.read(position, row) for position, row in enumerate(rows)]

    def _adapter_first(self, stderr: str | bytes | None, said: str) -> str:
        """`said`, or the software adapter `stderr` names followed by it, on the GPU."""
        if self.backend_flag != "gpu":
            return said
        software = software_adapter(adapters_of(stderr))
        if software is None:
            return said
        return f"{software_adapter_refusal(software)}; the run then failed: {said}"


def _refuse_a_mode_with_unread_reasons(rows: list[ToolPathRow]) -> None:
    """A mode where the runtime gave no reply for a reason litetune does not read.

    Two reasons are read: its call parser rejecting what the model wrote, which
    is the model's wrong answer, and a prompt reaching the bundle's token limit,
    which is the bundle's and is scored as what an application gets. Any other
    -- a constraint it could not build, memory, a sentence another runtime
    version words differently -- could be the machine as easily as the model,
    so no row of the mode is scored. On one row as on all of them: the first
    version asked whether every row failed, and one answered row turned the
    other 639 into the model's wrong answers.
    """
    unread = [row for row in rows if row.kind == "other"]
    if unread:
        reasons = sorted({row.error or "" for row in unread})
        which = ", ".join(str(row.index) for row in unread[:5]) + (
            f" and {len(unread) - 5} more" if len(unread) > 5 else ""
        )
        raise NotMeasured(
            f"the runtime gave no reply to {len(unread)} of {len(rows)} prompts (prompt "
            f"{which}) for a reason litetune does not read as the model's: "
            f"{'; '.join(reasons)[:300]}"
        )


# The runtime version on which it was established, from its source, that
# constrained decoding is off unless the caller enables it -- and whose log
# sentences `reason_of` reads a missing reply's kind from. `verify` says when a
# run used another.
GRAMMAR_OFF_BY_DEFAULT_IN = "0.21.0"

DISAGREEING_MODES = (
    "the two decoding modes did not agree: {constrained:.4f} with the runtime's grammar on and "
    "{unconstrained:.4f} with it off, over {n} rows. {direction} The runtime leaves the grammar "
    "off unless the application enables it, so the grammar-off number is what an application "
    "gets by default and the grammar-on number what it gets if it enables it; neither describes "
    "the other."
)

GRAMMAR_HELPED = (
    "The grammar raised the score: rows were right with it on that were wrong with it off. "
    "These numbers do not say what it changed on them."
)
GRAMMAR_HURT = (
    "The grammar lowered the score: rows were wrong with it on that were right with it off. "
    "These numbers do not say what it changed on them; measured once, on a model trained in "
    "an argument order other than the declared one, it dropped the arguments written out of "
    "that order."
)


def _one_or_none(values: list[Any]) -> Any:
    """The value every entry agrees on, or None where they differ or there is none.

    None entries do not vote: a mode that could not read its runtime or CPU
    says nothing against one that could.
    """
    read = [v for v in values if v is not None]
    return read[0] if read and all(v == read[0] for v in read) else None


@dataclass
class ToolPathBackend:
    """The candidate, measured through the runtime's tool path in both modes.

    A `GenerationBackend` because it is one -- one answer per prompt, in order,
    never raising for a failed run. What it adds is on each `Generation`: the
    structured call the runtime returned, and why it gave no reply when it gave
    none -- its call parser rejecting the generation being one reason of several.

    `prompt_mode` is `RUNTIME_RENDERED` and cannot be anything else: the runtime
    builds this prompt, declarations and all. `verify._tool_path_reason` keeps a
    `prerendered` run on the text path, so it never builds this.
    """

    model: Path
    declarations: list
    decode: DecodeConfig = GREEDY
    env: envs.StageEnv = envs.RUNTIME
    auto_provision: bool = True
    timeout_s: int = TOOL_PATH_TIMEOUT_S
    # The litert-lm backend asked for, in the word `evaluate.CANDIDATE_BACKENDS`
    # lists. It used to be `Backend.CPU()` written into the script, with no
    # reason given anywhere; the tool path ran on Metal on 2026-09-25 with it
    # changed, 40 of 40 rows answered and every function name agreeing with
    # the CPU run.
    backend_flag: str = "cpu"
    # The CPU threads asked for; `None` asks for none, the runtime's default.
    # On a CPU with SME2 both modes get one (`devices.runtime_cpu_threads`).
    threads: int | None = None
    # A LoRA file for `model`, a base with LoRA slots, and the slots' rank
    # (`verify --lora-file`); `None` for a merged model.
    lora_file: Path | None = None
    lora_rank: int | None = None
    # What every conversation asks the bundle's template for as `enable_thinking`, as the
    # checkpoint trained (`models.trained_thinking`); `None` asks nothing.
    enable_thinking: bool | None = None
    # The bundle type the family needs (`ToolPathProbe.model_type`).
    model_type: str | None = None
    # The bundle call config the family needs (`ToolPathProbe.call_config`).
    call_config: str | None = None
    # Why each prompt gets an Engine of its own (`ToolPathProbe.engine_per_prompt_reason`).
    engine_per_prompt_reason: str = ""
    # What both modes' CPU engines used; `None` before a run and on the GPU.
    cpu_threads: devices.CpuThreads | None = field(default=None, init=False)
    # One `ToolPathProbe.device_report` per decoding mode that ran.
    device_reports: list[dict[str, Any] | None] = field(default_factory=list, init=False)
    # Filled by `generate`: the rows from each mode, kept so the manifest can
    # carry both numbers rather than only the one that was scored.
    rows: dict[str, list[ToolPathRow]] = field(default_factory=dict, init=False)
    # A mode that was not measured, and why. Grammar off landing here, or
    # anything ending the run, means nothing is scored: the reason says which.
    unavailable: dict[str, str] = field(default_factory=dict, init=False)
    # One runtime for the run where every mode that read one agrees, else None.
    runtime_version: str | None = field(default=None, init=False)
    # Each mode's own reading: two processes, which need not agree.
    runtime_versions: list[str | None] = field(default_factory=list, init=False)

    name = "litert-lm tool path"
    # The runtime version whose source says the grammar is off unless an application enables
    # it, and words the log sentences a missing reply's kind is read from; `None` for a runtime
    # with no grammar built from declarations and no log read.
    grammar_default_read_from: ClassVar[str | None] = GRAMMAR_OFF_BY_DEFAULT_IN

    @property
    def model_ref(self) -> str:
        return str(self.model)

    @property
    def prompt_mode(self) -> PromptMode:
        return PromptMode.RUNTIME_RENDERED

    @property
    def decode_enforced(self) -> bool:
        # `max_output_tokens` and a greedy sampler are passed to the
        # conversation, so the numbers in `decode` governed this run.
        return True

    @property
    def backend_observed(self) -> bool:
        """Whether the kernel held a GPU client for every mode that ran.

        Both decoding modes build their own engine in their own process, so
        one mode's reading says nothing about the other's; a run is observed
        on the GPU only if each did. See `evaluate.gpu_observed`.
        """
        return bool(self.device_reports) and all(
            gpu_observed(self.backend_flag, report) for report in self.device_reports
        )

    @property
    def scores_structurally(self) -> bool:
        """This backend's answers are calls, not text, and are scored as calls.

        On the Protocol rather than sniffed from the rows, for the reason
        `decode_enforced` records: a run where the model answered in prose on
        every prompt produces rows with no call and no refusal, which is
        indistinguishable from the text path by inspection. A backend that
        forgets to declare this must fail to type-check.
        """
        return True

    def _bundle_readings(self) -> list[dict[str, Any]]:
        """The modes' reports that carry a reading of the bundle's key."""
        return [
            r
            for r in self.device_reports
            if isinstance(r, dict)
            and (bundle_activation_error_of(r) is None or "bundle_activation_error" in r)
        ]

    def describe(self) -> dict[str, Any]:
        readings = self._bundle_readings()
        return {
            # The same keys and vocabulary `LiteRtLmBackend` uses, because
            # `verify` reads the device from them: the first version put this
            # backend's name under `backend`, and a real run's manifest then
            # said the candidate was measured on "litert-lm tool path
            # (unknown)" instead of on the CPU the script asks for.
            "engine": "litert-lm",
            "backend": self.backend_flag,
            BACKEND_OBSERVED: self.backend_observed,
            "engine_per_prompt": bool(self.engine_per_prompt_reason),
            "engine_per_prompt_reason": self.engine_per_prompt_reason or None,
            **(
                {"lora_file": str(self.lora_file), "lora_rank": self.lora_rank}
                if self.lora_file is not None
                else {}
            ),
            "activation_data_type": runtime_engine_spec(self.backend_flag)["activation_data_type"],
            # One per decoding mode that ran, verbatim; see `backend_observed`.
            "device_reports": list(self.device_reports),
            # Either mode showing no GPU work is enough: each built its own
            # engine, and the one that did not use the GPU produced rows too.
            "gpu_unused": any(gpu_unused(self.backend_flag, r) for r in self.device_reports),
            # The first mode's note when its runtime selected an adapter nothing
            # showed working (`evaluate.adapter_selected_note`).
            "adapter_selected_note": next(
                (
                    note
                    for note in (
                        adapter_selected_note(self.backend_flag, r) for r in self.device_reports
                    )
                    if note
                ),
                None,
            ),
            # What established the GPU in each mode, once each, when every mode's did.
            "gpu_evidence": (
                "; ".join(
                    dict.fromkeys(
                        str(gpu_evidence(self.backend_flag, r)) for r in self.device_reports
                    )
                )
                if self.backend_observed
                else None
            ),
            # From the modes whose report carries a reading of the bundle; with
            # none, why none did -- not "declares none", which is a claim.
            "bundle_activation": next(
                (a for a in map(bundle_activation_of, readings) if a is not None), None
            ),
            "bundle_activation_error": (
                next((e for e in map(bundle_activation_error_of, readings) if e is not None), None)
                if readings
                else bundle_activation_error_of(None)
            ),
            "backend_vocabulary": "litert-lm Python API Backend",
            "path": "tool path",
            "model": self.model_ref,
            "env": self.env.name,
            "declarations": len(self.declarations),
            "automatic_tool_calling": False,
            "modes": sorted(self.rows),
            "runtime_version": self.runtime_version,
            # Both modes run on this host, so the first report that read one names it.
            # Each mode is its own process. One attribution stands only where
            # every mode that read one agrees; otherwise each mode's is kept.
            "cpu": _one_or_none(
                [
                    c
                    for c in map(cpu_of, self.device_reports)
                    if c and (c.get("model") or c.get("models"))
                ]
            ),
            "cpu_by_mode": [cpu_of(r) for r in self.device_reports],
            # Both modes' CPU engine threads, as `LiteRtLmBackend` records them.
            "cpu_threads": self.cpu_threads.as_dict() if self.cpu_threads else None,
            "runtime_versions_by_mode": list(self.runtime_versions),
            # The pin beside what ran, as the text path records it, so verify
            # can say when the two differ.
            "requirements": envs.shown_requirements(getattr(self.env, "requirements", ())),
        }

    def generate(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> list[Generation]:
        """The unconstrained run's answers. Both runs happen; both are kept.

        Unconstrained is what is returned, because it is what an application
        gets by default and it is what liveness judges: a model whose own output
        never parses is not alive for an application that has not enabled the
        grammar. The constrained rows sit in `self.rows` beside them for the
        manifest and the grammar's paired effect.
        """
        # First, before any return: this run's readings or none.
        self.device_reports = []
        self.cpu_threads = (
            devices.runtime_cpu_threads(self.threads) if self.backend_flag == "cpu" else None
        )
        probe = ToolPathProbe(
            model=self.model,
            declarations=self.declarations,
            max_tokens=self.decode.max_tokens,
            env=self.env,
            auto_provision=self.auto_provision,
            timeout_s=self.timeout_s,
            backend_flag=self.backend_flag,
            thread_count=self.cpu_threads.used if self.cpu_threads else None,
            lora_file=self.lora_file,
            lora_rank=self.lora_rank,
            enable_thinking=self.enable_thinking,
            model_type=self.model_type,
            call_config=self.call_config,
            engine_per_prompt_reason=self.engine_per_prompt_reason,
        )
        self.rows, self.unavailable, self.runtime_version = {}, {}, None
        self.runtime_versions = []
        # Grammar off first: it is the run the reference is compared with, so
        # the grammar-on run not being measured must not cost it.
        for mode, constrained in (("unconstrained", False), ("constrained", True)):
            state = "on" if constrained else "off"
            try:
                rows = probe.observe(prompts, constrained=constrained, events=events)
                # Before the rows are judged: a mode not measured is where the
                # runtime's version matters most.
                self.runtime_versions.append(probe.runtime_version)
                self.runtime_version = _one_or_none(self.runtime_versions)
                self.device_reports.append(probe.device_report)
                _refuse_a_mode_with_unread_reasons(rows)
            except ToolPathError as exc:
                logger.warning("the tool path could not be measured (%s): %s", mode, exc)
                # A conversation the runtime would not create with the grammar
                # on is the grammar's refusal: with it off, the same
                # declarations made one for every prompt a moment ago.
                if constrained and isinstance(exc, NotMeasured | ConversationRefused):
                    self.unavailable[mode] = str(exc)
                    continue
                self.unavailable[mode] = f"the run ended: {exc}"
                # Nothing is scored. Every prompt carries the same harness
                # error, which is what keeps these rows out of the score
                # entirely instead of counting as wrong answers.
                ended = f"with the grammar {state}: {exc}"
                return [Generation(i, p, harness_error=ended) for i, p in enumerate(prompts)]
            self.rows[mode] = rows
        return [
            Generation(
                index=row.index,
                prompt=prompts[row.index],
                text=row.text,
                returncode=0,
            )
            for row in self.rows["unconstrained"]
        ]
