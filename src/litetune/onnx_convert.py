"""`convert onnx`: a checkpoint as the folder onnxruntime-genai loads.

onnxruntime-genai's model builder (`python -m onnxruntime_genai.models.builder`, in
`envs.ONNX_EXPORT`) writes one flat folder per recipe and execution provider:
`genai_config.json`, `model.onnx` and `model.onnx.data`, and the tokenizer files. That folder is
what an app hands `og.Model(folder)`, and the layout flutter_edge_ai's ONNX package reads; no
folder has been run in flutter_edge_ai.

**One folder per execution provider.** The builder's `-e` names the provider in
genai_config.json's `provider_options` and changes the graph: which attention operator is used
depends on the provider and the activation type. Measured with builder 0.20.0 on a Mac, 2026-12-06
and 2026-12-08 (lora_project/measurements/2026-12-08-onnx-accel/mac/probe_ep.log): a folder built
for the CPU fails to load on WebGPU, and one built for WebGPU fails at its first token on the CPU.
So every recipe is built once per provider it works on (`EXECUTION_PROVIDERS`,
`PAIR_REFUSALS`), into `<output-dir>/<provider>-<recipe>/` (`variant_name`).

What was measured before this module existed, 2026-12-06, with onnxruntime-genai 0.20.0 and a
script re-implementing verify's float reference, on banking77 with 600 held-out rows:

- **fp32**: the same text as the reference on every row for a gemma-3-270m-it and a
  Qwen2.5-0.5B-Instruct tuned by litetune, and the runtime's own template and tokenizer gave the
  reference's ids on every row;
- **int8** (the builder's `-p int8`): cost -0.0017 (gemma) and +0.0017 (Qwen), both unresolved;
- **int4** (the builder's default, block 32) cost gemma-3-270m-it 0.2583, resolved.

Measured on 2026-12-08 (lora_project/measurements/2026-12-08-onnx-accel/, the same 600 rows, two
other checkpoints of those models): fp32 matched the reference on every row on the CPU and on
WebGPU; fp16 and int8 cost nothing resolved on CUDA and WebGPU; int4 cost every provider about the
same. k_quant with the last MatMul at int8 cost gemma-3-270m less than the builder's default,
resolved, and Qwen2.5-0.5B no differently that the sample resolves (a research run outside
litetune), which is why `int4` here means k_quant (`RECIPE_OPTIONS`). What a recipe costs is
verify's to say: no recipe is refused for its cost.

**Scope** (`SIZES`): the sizes litetune's family rules claim for Gemma 3 text, Qwen 3,
Qwen 2.5, LFM2 and LFM2.5, each checked against the checkpoint's own config.json. Other
families are refused with the reason that applies (`REFUSED_FAMILIES`), as are decision,
embedding and tool-calling checkpoints, LoRA adapters, and a checkpoint trained on prompts
other than runtime-rendered ones: none of them is served by this folder the way it was trained.

**What reaches the folder.** The builder re-saves the tokenizer with `AutoTokenizer.
save_pretrained`, and the `vocab_file` a tuned checkpoint's tokenizer_config.json can carry (a
tuned gemma-3-270m-it did; `export.vocab_file_repair` says why `tune` writes it) survived that
as an absolute path (2026-12-06): it is removed (`scrub_vocab_file`), and every published file,
the report included, is searched for the local paths this run knows (`local_paths`). The
builder writes a `search` block into genai_config.json; it stays, since that is what an app
reads, and the report names the settings in it that verify does not apply.

Each recipe is built into a staging folder beside its destination. When its checks passed, its
convert.json is written into that folder and the folder is moved to its destination in one
rename that refuses an existing destination (`rename_no_replace`), so a destination either is the
finished folder or was never written; where the system has no such rename, an existence check
comes first and the publish check says so. Nothing here says the folder is right:
`litetune verify --model <folder>` measures it.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NoReturn, NotRequired, TypedDict

from litetune import (
    envs,
    general_text,
    int4_gptq,
    int4_onnx,
    int4_resume,
    int4_tune,
    llm_images,
    models,
    onnx_mobius,
    onnx_templates,
    owned,
)
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.onnx_mobius import BuilderPath, Exporter, MobiusPath
from litetune.onnx_own_layout import (
    EMBED_WEIGHT,
    EMBEDDINGS_GRAPH,
    PARITY_TOLERANCE,
    PARTS_META,
    PARTS_SCRIPT_NAME,
    PARTS_SOURCE,
    TEXT_DIR,
    VISION_BATCH,
    VISION_GRAPH,
    OwnLayout,
    finish_folder,
    layout_for,
    max_frames_of,
)
from litetune.owned import output_root
from litetune.prompt_mode import RENDERING_SOURCE, PromptMode
from litetune.verdict import Refusal

if TYPE_CHECKING:
    from litetune.export import Toolchain

logger = logging.getLogger(__name__)

ONNX_SCHEMA: Final = "litetune.convert.onnx/2"
# Folders written before execution providers were recorded: every one was built for the CPU.
ONNX_SCHEMA_CPU_ONLY: Final = "litetune.convert.onnx/1"
# The recipes a report of that schema can name: litetune 0.11.0 built fp32 and int8 only.
CPU_ONLY_RECIPES: Final = ("fp32", "int8")
REPORT_NAME: Final = "convert.json"
GENAI_CONFIG: Final = "genai_config.json"
TOKENIZER_CONFIG: Final = "tokenizer_config.json"
BUILDER_MODULE: Final = "onnxruntime_genai.models.builder"
PROBE_SCRIPT_NAME: Final = "onnx_probe.py"
QUANTIZE_SCRIPT_NAME: Final = "onnx_quantize.py"
MEDIA_SCRIPT_NAME: Final = "onnx_media.py"
GRAPH_NAMES_SCRIPT_NAME: Final = "onnx_graph_names.py"
# The execution providers `convert onnx` builds for, in the order it builds them: onnxruntime's
# CPU, CUDA, and WebGPU (`-e cpu`, `-e cuda`, `-e webgpu`). The builder also targets dml and
# NvTensorRtRtx (builder.py:991-996 in onnxruntime-genai 0.20.0); neither has been run here.
EXECUTION_PROVIDERS: Final = ("cpu", "cuda", "webgpu")
# The providers a GPU runs: verify measures them with --backend gpu, the CPU's with --backend cpu.
GPU_PROVIDERS: Final = frozenset({"cuda", "webgpu"})
# The builder took 5 to 32 s per export of a checkpoint of 1B parameters or fewer on the Mac it
# was first run on (2026-12-06); the budget is for slower machines, and the probe gets its own.
DEFAULT_TIMEOUT_S: Final = 3600
PROBE_TIMEOUT_S: Final = 900

# The recipe names `--recipe` takes, and the builder's `-p` for each.
RECIPES: Final[Mapping[str, str]] = MappingProxyType(
    {"fp32": "fp32", "fp16": "fp16", "int8": "int8", "int4": "int4", "int4-tuned": "int4"}
)
# `int4-tuned`: built as `int4` is, then its decoder layers' 4-bit weights, norms and biases
# replaced by GPTQ's codes at tuned scales (`int4_onnx`). It needs a GPU to tune on, as
# `convert litertlm --recipe int4-tuned` does (`int4_tune`).
TUNED_RECIPE: Final = "int4-tuned"
# What the builder gets after `-p` for a recipe, beside the precision. int4 is k_quant with the
# last MatMul (the lm_head) at int8 (`algo_config=k_quant_last`, quantization/quant_config.py:
# 351-354 in onnxruntime-genai 0.20.0), not the builder's default: on 2026-12-08, 600 banking77
# rows, it cost less than the default in every cell measured -- gemma-3-270m +0.0700 to +0.0883
# better, resolved, on CPU, CUDA and WebGPU; Qwen2.5-0.5B +0.0033 to +0.0083, unresolved -- for
# 85 to 135 MB more (lora_project/docs/research/2026-12-08-onnx-accel.md, section 3).
RECIPE_OPTIONS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {"int4": ("algo_config=k_quant_last",), "int4-tuned": ("algo_config=k_quant_last",)}
)
# What the builder gets after `--extra_options` for a family, beside the recipe's. Qwen 3.5's
# multi-token-prediction head is left out: a Qwen3.5-4B `tune` wrote (2026-12-22) holds 426
# tensors and no mtp.* one, though its config.json still says `mtp_num_hidden_layers: 1`, and
# the builder then stops on it (`No 'mtp.*' weights found`, builder 0.20.0, 2026-12-23).
# Without the option the builder writes mtp.onnx and turns it on in genai_config.json (`mtp`,
# `enabled: true`) for a checkpoint that has the head (Qwen/Qwen3.5-0.8B at 2fc0636).
# LFM2.5-VL's `exclude_embeds=true` routes `Lfm2VlForConditionalGeneration` to the builder's
# `LFM2VLModel`, which writes the vision and embedding graphs and genai_config.json's `vision`
# and `embedding` sections (onnxruntime-genai 0.20.0 builder.py:803-806,
# builders/lfm2_vl.py:621-662); without it the folder is the decoder alone (builder.py:807-810).
# The builder reads one `--extra_options` list (`nargs="+"`, builder.py:1009-1012), so a
# family's and a recipe's go in one.
# SmolVLM2's decoder is built from its text decoder saved as a Llama (`onnx_own_layout`), and
# `exclude_embeds=true` makes it take `inputs_embeds`, which litetune's embeddings graph gives.
FAMILY_OPTIONS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "qwen-3.5": ("exclude_mtp=true",),
        "lfm2.5-vl": ("exclude_embeds=true",),
        "smolvlm2": ("exclude_embeds=true",),
        "internvl3": ("exclude_embeds=true",),
    }
)

# Fully connected weights the builder keeps in float whatever the precision, by the end of their
# module's name: `int4-tuned` leaves them off GPTQ's grid, so the tuning's student computes them
# as the folder does. Qwen 3.5's linear-attention decay and beta gates (`in_proj_a`, `in_proj_b`)
# are excluded from quantization by the builder (builders/qwen3_5/text.py:509-522 in
# onnxruntime-genai 0.20.0); put on the grid, 36 tuned weights of a Qwen3.5-0.8B had no 4-bit
# node to go to (2026-12-24).
FAMILY_DENSE: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {"qwen-3.5": ("linear_attn.in_proj_a", "linear_attn.in_proj_b")}
)

# MiniCPM5's tokenizer.json (openbmb/MiniCPM5-1B at 87179e5) pre-tokenizes in two Split steps:
# runs of one to three digits, isolated, then a GPT-4-style pattern with `\p{N}+` among its
# alternatives. onnxruntime-extensions ff54fe1, which onnxruntime-genai 0.20.0 builds on, matches
# the alternatives it has code for by their text and hands what is left to std::regex, which has
# no `\p{N}` (operators/tokenizer/bpe_utils.hpp:790-873); `\p{N}+` is not among them, so the
# folder does not load (`Invalid regex: \p{N}+`). Every piece the second step is given is either
# a run of one to three digits or holds no digit at all, so `\p{N}{1,3}` there splits every piece
# as `\p{N}+` does, and the second pattern becomes Llama 3's, which onnxruntime-extensions has
# code for whole. Measured 2026-12-25 on 172,784 texts -- every vocabulary entry decoded, the 13,069
# banking77 messages, each of the 1,831 code points of category N in five contexts, and 20,000
# random strings (lora_project/measurements/2026-12-25-onnx-every-family/minicpm5-tokenizer/):
# HF tokenizers gave the same ids for the file as published and as rewritten on every text, and
# onnxruntime-genai's ids differed from them on 53, each a NUL or a digit from a script newer than
# onnxruntime-extensions' Unicode tables (Kawi, Tangsa, Kaktovik). Built the same way from its own
# vocabulary, Qwen2.5-0.5B-Instruct's 193,889 texts differed between transformers and a folder
# `convert onnx` already builds on 323.
TOKENIZER_JSON: Final = "tokenizer.json"
MINICPM5_DIGITS: Final = r"\p{N}{1,3}"
MINICPM5_WORDS: Final = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
MINICPM5_WORDS_REWRITTEN: Final = MINICPM5_WORDS.replace(r"|\p{N}+|", r"|\p{N}{1,3}|", 1)
TOKENIZER_REWRITE_FAMILIES: Final = frozenset({"minicpm5"})

# LiquidAI's LFM2 and LFM2.5 tokenizer.json files (LFM2-700M, LFM2.5-230M, LFM2.5-350M,
# LFM2.5-1.2B, LFM2.5-VL-450M and others; not LFM2.5-2.6B) write their decoder as a Sequence
# holding one ByteLevel. onnxruntime-genai 0.20.0 hands tokenizer.json to llguidance when an
# application constrains a reply (`set_guidance`, constrained_logits_processor.cpp:226-280), and
# llguidance (94fa391, the commit 0.20.0 pins) recognises ByteLevel only as the top-level decoder
# (parser/src/tokenizer_json.rs:43-72), so the Generator is refused with "can't determine
# decoder type", naming the Sequence. A Sequence decodes by applying its decoders in order, so
# one of one decodes as that one alone. Measured 2026-12-26 on LFM2.5-230M and LFM2-700M folders
# (lora_project/measurements/2026-12-26-onnx-lfm-guidance/): every vocabulary id, 5,000 random id
# sequences and 20,000 random texts decoded and encoded alike through onnxruntime-genai, and every
# id and the 5,000 sequences through HF tokenizers. On the LFM2.5-230M folder with the decoder
# unwrapped, the constrained Generator builds and accepts spaced JSON and a spaced enum value, as
# Qwen2.5-0.5B's does.


def unwrapped_decoder(data: Any) -> dict[str, Any] | None:
    """`data`, a tokenizer.json, with a decoder that is a Sequence of exactly one ByteLevel
    replaced by that ByteLevel, or None when its decoder is anything else: the one measured, and
    the one llguidance reads only at the top level."""
    if not isinstance(data, dict):
        return None
    decoder = data.get("decoder")
    if not (isinstance(decoder, dict) and decoder.get("type") == "Sequence"):
        return None
    inner = decoder.get("decoders")
    if not (isinstance(inner, list) and len(inner) == 1 and isinstance(inner[0], dict)):
        return None
    if inner[0].get("type") != "ByteLevel":
        return None
    out = json.loads(json.dumps(data))
    out["decoder"] = out["decoder"]["decoders"][0]
    return out


def rewritten_pre_tokenizer(data: Any) -> dict[str, Any] | None:
    """`data`, a tokenizer.json, with MiniCPM5's second Split pattern rewritten as above, or None
    when its pre-tokenizer is not MiniCPM5's two Split steps and byte-level step exactly."""
    if not isinstance(data, dict):
        return None
    pre = data.get("pre_tokenizer")
    steps = pre.get("pretokenizers") if isinstance(pre, dict) else None
    if not (isinstance(pre, dict) and pre.get("type") == "Sequence" and isinstance(steps, list)):
        return None
    expected = (
        {
            "type": "Split",
            "pattern": {"Regex": MINICPM5_DIGITS},
            "behavior": "Isolated",
            "invert": False,
        },
        {
            "type": "Split",
            "pattern": {"Regex": MINICPM5_WORDS},
            "behavior": "Isolated",
            "invert": False,
        },
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    )
    if tuple(steps) != expected:
        return None
    out = json.loads(json.dumps(data))
    out["pre_tokenizer"]["pretokenizers"][1]["pattern"]["Regex"] = MINICPM5_WORDS_REWRITTEN
    return out


def builder_options(recipe: str, family: str | None = None) -> tuple[str, ...]:
    """What follows the builder's `-c`: one `--extra_options` with the recipe's pairs and then
    the family's, or nothing."""
    pairs = (*RECIPE_OPTIONS.get(recipe, ()), *FAMILY_OPTIONS.get(family or "", ()))
    return ("--extra_options", *pairs) if pairs else ()


# A checkpoint `tune` wrote names the text model's class in config.json, Qwen3_5ForCausalLM,
# and the builder routes Qwen 3.5 on Qwen3_5ForConditionalGeneration only (builder.py:875 in
# onnxruntime-genai 0.20.0), whose decoder class reads `text_config` where a config has one and
# the config itself where not (builders/qwen3_5/model.py:77). So for these families the builder
# is started by `ALIAS_LAUNCHER`, which renames the class in the config object the builder
# loads, in memory; the checkpoint's files are not touched. A tuned Qwen3.5-0.8B built that way
# at fp32 generated the same 16 greedy tokens as transformers on each of three prompts, from the
# same prompt ids (2026-12-23, lora_project/measurements/2026-12-23-qwen35-onnx/).
ARCHITECTURE_ALIASES: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {"qwen-3.5": MappingProxyType({"Qwen3_5ForCausalLM": "Qwen3_5ForConditionalGeneration"})}
)
ALIAS_LAUNCHER: Final = """\
import runpy, sys, transformers
ALIASES = json_aliases
load = transformers.AutoConfig.from_pretrained
def from_pretrained(*args, **kwargs):
    config = load(*args, **kwargs)
    names = list(getattr(config, "architectures", None) or [])
    if names and names[0] in ALIASES:
        config.architectures = [ALIASES[names[0]], *names[1:]]
    return config
transformers.AutoConfig.from_pretrained = from_pretrained
runpy.run_module("onnxruntime_genai.models.builder", run_name="__main__", alter_sys=True)
"""


def builder_launcher(family: str | None) -> list[str]:
    """How the builder is started for `family`: as a module, or by `ALIAS_LAUNCHER` with the
    family's aliases written into it."""
    aliases = ARCHITECTURE_ALIASES.get(family or "")
    if not aliases:
        return ["python", "-m", BUILDER_MODULE]
    code = ALIAS_LAUNCHER.replace("json_aliases", json.dumps(dict(aliases), sort_keys=True))
    return ["python", "-c", code]


# Qwen3.5-4B, -9B, -27B and -35B-A3B ship one chat template (`models.QWEN35_4B_TEMPLATE_SHA256`)
# that opens a think block when `enable_thinking` is unset, and a folder carries no template
# variables: onnxruntime-genai 0.20.0 takes them from the app alone, as the tokenizer option
# `chat_template_kwargs` (ort_genai_c.h:965), so an app that does not set it gets thinking on.
# A checkpoint trained
# with thinking off gets, in its folder, that template with its last block swapped for the
# 0.8B's, which closes an empty block unless thinking is asked for: the 0.8B's template byte for
# byte (`QWEN35_SMALL_TEMPLATE_SHA256`). Rendered by onnxruntime-genai 0.20.0 it gave the same
# text as transformers rendering the 4B's own with enable_thinking=False on conversations of 1, 2,
# 3 and 5 messages (2026-12-23, the measurement record above).
QWEN35_THINKING_BLOCK: Final = (
    "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
    "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "    {%- else %}\n"
    "        {{- '<think>\\n' }}\n"
    "    {%- endif %}\n"
    "{%- endif %}"
)
QWEN35_CLOSED_BLOCK: Final = (
    "    {%- if enable_thinking is defined and enable_thinking is true %}\n"
    "        {{- '<think>\\n' }}\n"
    "    {%- else %}\n"
    "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "    {%- endif %}\n"
    "{%- endif %}"
)
# Qwen/Qwen3.5-0.8B's chat_template.jinja at 2fc0636 (and -2B's).
QWEN35_SMALL_TEMPLATE_SHA256: Final = (
    "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
)
CHAT_TEMPLATE: Final = "chat_template.jinja"


def thinking_off_template(text: str) -> str | None:
    """The 4B's template with its last block closed, or None when `text` is not the 4B's
    template byte for byte or the result is not the 0.8B's."""
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != models.QWEN35_4B_TEMPLATE_SHA256:
        return None
    # The result's own sha256 is what makes the swap safe: a text that does not end in the
    # block gives some other string, which is refused below.
    closed = text.removesuffix(QWEN35_THINKING_BLOCK) + QWEN35_CLOSED_BLOCK
    if hashlib.sha256(closed.encode("utf-8")).hexdigest() != QWEN35_SMALL_TEMPLATE_SHA256:
        return None
    return closed


# The (provider, recipe) pairs that are not built, and why: each measured on a gemma-3-270m-it and
# a Qwen2.5-0.5B-Instruct tuned on banking77 (2026-12-08, lora_project/measurements/
# 2026-12-08-onnx-accel/). Every other pair was built and measured on both.
PAIR_REFUSALS: Final[Mapping[tuple[str, str], str]] = MappingProxyType(
    {
        ("cuda", "fp32"): (
            "cuda-fp32 is not built: onnxruntime-genai 0.20.0's builder writes a CUDA fp32 graph "
            "that onnxruntime refuses to load (`Graph output (present.0.key) does not exist in "
            "the graph`; every present.* output is declared and none is produced), measured on a "
            "gemma-3-270m-it and a Qwen2.5-0.5B-Instruct on 2026-12-08. fp32 is built for the CPU "
            "and WebGPU, where it matched the float reference on every row"
        ),
        ("cpu", "fp16"): (
            "cpu-fp16 is not built: onnxruntime's CPU provider stops at the first decode step "
            "after the prompt of the builder's fp16 graph (`Shape mismatch attempting to re-use "
            "buffer. {1,1,1024} != {1,48,1024}` in repeat_kv), measured on a gemma-3-270m-it "
            "and a Qwen2.5-0.5B-Instruct on 2026-12-08; fp16 on the CPU is not among the "
            "builder's own valid pairs either (builder.py:1337, a list that also leaves out "
            "fp32 and fp16 on WebGPU, which work). fp16 is built for CUDA and WebGPU"
        ),
    }
)


@dataclass(frozen=True)
class Size:
    """One checkpoint size this path takes: the name litetune's family rule claims it by, and
    what its config.json says."""

    family: str
    name: str
    pattern: str
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    # Where config.json holds `hidden_size` and `num_hidden_layers`, for a checkpoint that
    # nests its decoder's under a key (a vision-language one's `text_config`); `None` for the
    # top level.
    text_config: str | None = None
    # Which exporter writes the folder: onnxruntime-genai's builder, or mobius (`onnx_mobius`).
    exporter: Exporter = BuilderPath()


# Each claimed by `models.RULES`'s patterns for its family. The shapes are from config.json of:
# google/gemma-3-270m-it (ac82b4e), a gemma-3-1b-it tuned by litetune (the run MEASUREMENTS.md
# reports for Gemma 3 1B), Qwen/Qwen3-0.6B (c1899de), Qwen/Qwen3-1.7B (70d244c),
# Qwen/Qwen2.5-0.5B-Instruct (7ae5576) and Qwen/Qwen2.5-1.5B-Instruct (main, read 2026-12-06),
# LiquidAI/LFM2.5-350M (9921cd4) and LiquidAI/LFM2.5-1.2B-Instruct (b9d816a, read 2026-12-10),
# and LiquidAI's LFM2.5-230M (40cb2ad), -1.2B-Thinking (fa4681e), -1.2B-JP (58ef35c),
# -1.2B-JP-202606 (52b8b44), -2.6B (7141b56), LFM2-700M (86f49fc), LFM2-2.6B (36ed799) and
# LFM2-2.6B-Exp (2251c86, read 2026-12-13); LFM2-700M's has no layer_types and no
# intermediate_size, which transformers derives from full_attn_idxs and block_ff_dim. A longer
# name comes before the shorter one it begins with: the first pattern found wins.
# What mobius builds into Gemma 4's `embedding/` graph beside the token tables, from the float
# checkpoint: the per-layer projection, which it quantizes at 8 bits as it does a table, and that
# projection's norm (`models/gemma4.py:91-96` and `_compute_per_layer_inputs` at
# `onnx_mobius.MOBIUS_COMMIT`). int4-tuned's GPTQ leaves the projection off its int4 grid and
# the tuning leaves the norm untuned, since the tuned-weights writer reads the decoder graph only:
# the student computes the projection from its float weights, where the file's `embedding/`
# graph computes it from 8-bit ones.
GEMMA4_EMBEDDING_GRAPH: Final = ("per_layer_model_projection", "per_layer_projection_norm")

SIZES: Final[tuple[Size, ...]] = (
    Size("gemma-3-text", "gemma-3-270m", r"gemma-?3-270m", "gemma3_text", 640, 18),
    Size("gemma-3-text", "gemma-3-1b", r"gemma-?3-1b", "gemma3_text", 1152, 26),
    # google/functiongemma-270m-it at 39eccb0: Gemma 3 270M's shape, named by --base-model or
    # the checkpoint's record (its config.json says only gemma3_text). Its template is written
    # so that onnxruntime-genai renders declarations as transformers does (`onnx_templates`).
    Size("functiongemma", "functiongemma-270m", r"functiongemma-270m", "gemma3_text", 640, 18),
    Size("qwen-3", "Qwen3-0.6B", r"qwen-?3-0-6b", "qwen3", 1024, 28),
    Size("qwen-3", "Qwen3-1.7B", r"qwen-?3-1-7b", "qwen3", 2048, 28),
    Size("qwen-2.5", "Qwen2.5-0.5B-Instruct", r"qwen-?2-5-0-5b-instruct", "qwen2", 896, 24),
    Size("qwen-2.5", "Qwen2.5-1.5B-Instruct", r"qwen-?2-5-1-5b-instruct", "qwen2", 1536, 28),
    Size("lfm2.5", "LFM2.5-230M", r"lfm-?2-5-230m", "lfm2", 1024, 14),
    Size("lfm2.5", "LFM2.5-350M", r"lfm-?2-5-350m", "lfm2", 1024, 16),
    Size("lfm2.5", "LFM2.5-1.2B-Instruct", r"lfm-?2-5-1-2b-instruct", "lfm2", 2048, 16),
    Size("lfm2.5", "LFM2.5-1.2B-Thinking", r"lfm-?2-5-1-2b-thinking", "lfm2", 2048, 16),
    Size("lfm2", "LFM2.5-1.2B-JP-202606", r"lfm-?2-5-1-2b-jp-202606", "lfm2", 2048, 16),
    Size("lfm2.5", "LFM2.5-1.2B-JP", r"lfm-?2-5-1-2b-jp", "lfm2", 2048, 16),
    Size("lfm2.5-2.6b", "LFM2.5-2.6B", r"lfm-?2-5-2-6b", "lfm2", 2048, 30),
    Size("lfm2", "LFM2-700M", r"lfm-?2-700m", "lfm2", 1536, 16),
    Size("lfm2", "LFM2-2.6B-Exp", r"lfm-?2-2-6b-exp", "lfm2", 2048, 30),
    Size("lfm2", "LFM2-2.6B", r"lfm-?2-2-6b", "lfm2", 2048, 30),
    # Qwen 3.5's shapes are its text_config's, which `config_refusal` reads where a config.json
    # has one: Qwen/Qwen3.5-0.8B (2fc0636), -2B and -4B (851bf6e, read 2026-12-23) nest them
    # under `text_config`, a checkpoint `tune` wrote holds them at the top (`qwen3_5_text`).
    Size("qwen-3.5", "Qwen3.5-0.8B", r"qwen-?3-5-0-8b", "qwen3_5_text", 1024, 24),
    Size("qwen-3.5", "Qwen3.5-2B", r"qwen-?3-5-2b", "qwen3_5_text", 2048, 24),
    Size("qwen-3.5", "Qwen3.5-4B", r"qwen-?3-5-4b", "qwen3_5_text", 2560, 32),
    # LiquidAI/LFM2.5-VL-450M at fc6221ca: `model_type` lfm2_vl, its LFM2 decoder's shape
    # under `text_config` (LFM2.5-350M's).
    Size("lfm2.5-vl", "LFM2.5-VL-450M", r"lfm-?2-5-vl-450m", "lfm2_vl", 1024, 16, "text_config"),
    # HuggingFaceTB/SmolVLM2-500M-Video-Instruct at 4cde9d20: `model_type` smolvlm, its Llama
    # decoder's shape under `text_config`. Built in litetune's own layout (`onnx_own_layout`).
    Size("smolvlm2", "SmolVLM2-500M", r"smolvlm-?2-500m-video", "smolvlm", 960, 32, "text_config"),
    # OpenGVLab/InternVL3-1B-hf at 014c0583: `model_type` internvl, its Qwen2 decoder's shape
    # under `text_config`. Built in litetune's own layout (`onnx_own_layout`).
    Size("internvl3", "InternVL3-1B-hf", r"internvl-?3-1b-hf", "internvl", 896, 24, "text_config"),
    # openbmb/MiniCPM5-1B at 87179e5: a Llama decoder (`LlamaForCausalLM`), which the builder
    # routes to its LlamaModel; its tokenizer.json is rewritten in the folder
    # (`rewritten_pre_tokenizer`).
    Size("minicpm5", "MiniCPM5-1B", r"minicpm-?5-1b", "llama", 1536, 24),
    # ibm-granite/granite-4.1-3b at c065040: `GraniteForCausalLM`, dense, no hybrid layers,
    # which the builder routes to its GraniteModel (builder.py:790-791 in onnxruntime-genai
    # 0.20.0).
    Size("granite-4.1", "granite-4.1-3b", r"granite-?4-1-3b", "granite", 2560, 40),
    # Gemma 4, built by mobius (`onnx_mobius`): `model_type` gemma4, the text tower's shape under
    # `text_config`, read from config.json of google/gemma-4-E2B-it (4adf1574), -E4B-it and
    # -31B-it (842da379), nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 (a72c56a6) and -E4B-BF16
    # (45cdd367, read 2026-12-24). What each takes is its spec's (`llm_images.GEMMA4_SPECS`),
    # held to its config.json's `vision_config` and `audio_config` (`onnx_mobius.config_refusal`).
    Size(
        "gemma-4-e2b",
        "gemma-4-E2B",
        r"gemma-?4-e2b",
        "gemma4",
        1536,
        35,
        "text_config",
        MobiusPath(llm_images.GEMMA4_E2B, dense=GEMMA4_EMBEDDING_GRAPH),
    ),
    Size(
        "gemma-4-e4b",
        "gemma-4-E4B",
        r"gemma-?4-e4b",
        "gemma4",
        2560,
        42,
        "text_config",
        MobiusPath(llm_images.GEMMA4_E4B, dense=GEMMA4_EMBEDDING_GRAPH),
    ),
    Size(
        "gemma-4-31b",
        "gemma-4-31B",
        r"gemma-?4-31b",
        "gemma4",
        5376,
        60,
        "text_config",
        MobiusPath(llm_images.GEMMA4_31B, dense=GEMMA4_EMBEDDING_GRAPH),
    ),
    Size(
        "nemotron-3.5-bolt-e2b",
        "NVIDIA-Nemotron-3.5-Bolt-E2B",
        r"nemotron-?3-5-bolt-e2b",
        "gemma4",
        1536,
        35,
        "text_config",
        MobiusPath(llm_images.BOLT_E2B, dense=GEMMA4_EMBEDDING_GRAPH),
    ),
    Size(
        "nemotron-3.5-bolt-e4b",
        "NVIDIA-Nemotron-3.5-Bolt-E4B",
        r"nemotron-?3-5-bolt-e4b",
        "gemma4",
        2560,
        42,
        "text_config",
        MobiusPath(llm_images.BOLT_E4B, dense=GEMMA4_EMBEDDING_GRAPH),
    ),
)
ACCEPTED: Final = (
    "gemma-3-270m and gemma-3-1b (Gemma 3 text), functiongemma-270m-it, Qwen3-0.6B and Qwen3-1.7B, "
    "Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, LFM2.5-230M, LFM2.5-350M, "
    "LFM2.5-1.2B-Instruct, LFM2.5-1.2B-Thinking, LFM2.5-1.2B-JP, LFM2.5-1.2B-JP-202606 and "
    "LFM2.5-2.6B, LFM2-700M, LFM2-2.6B and LFM2-2.6B-Exp, Qwen3.5-0.8B, Qwen3.5-2B and "
    "Qwen3.5-4B, LFM2.5-VL-450M, SmolVLM2-500M-Video-Instruct and InternVL3-1B-hf, MiniCPM5-1B, "
    "granite-4.1-3b, gemma-4-E2B, gemma-4-E4B and gemma-4-31B, and NVIDIA-Nemotron-3.5-Bolt-E2B "
    "and NVIDIA-Nemotron-3.5-Bolt-E4B"
)
# A family named, at a size `SIZES` does not hold.
FAMILY_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "gemma-3-text": r"gemma-?3(?![\d])",
        "functiongemma": r"functiongemma",
        "qwen-3": r"qwen-?3(?!-?5(?![\d]))(?![\d])",
        "qwen-2.5": r"qwen-?2-5",
        "lfm2.5": r"lfm-?2-5",
        "lfm2": r"lfm-?2(?!-?5(?![\d]))(?![\d])",
        "qwen-3.5": r"qwen-?3-5(?![\d])",
        "smolvlm2": r"smolvlm-?2",
        "internvl3": r"internvl-?3",
        "minicpm5": r"minicpm-?5",
        "granite-4.1": r"granite-?4-1",
    }
)

# Gemma 4 through mobius: what is measured of each model on this path (MEASUREMENTS.md, "Gemma 4
# and Nemotron 3.5 Bolt tuned on pictures and audio clips"), by the spec's model.
_GEMMA4_SECTION: Final = (
    "MEASUREMENTS.md, Gemma 4 and Nemotron 3.5 Bolt tuned on pictures and audio clips"
)
_GEMMA4_EVERY_PRECISION: Final = (
    "tuned on beans pictures and, apart, on Speech Commands clips, 300 held-out rows each: fp32, "
    "int8 and int4 folders on the CPU and fp16 with CUDA on an NVIDIA A100, on picture and on "
    "audio rows"
)
GEMMA4_MEASURED: Final[Mapping[str, str]] = MappingProxyType(
    {
        llm_images.GEMMA4_E2B.model: _GEMMA4_EVERY_PRECISION,
        llm_images.GEMMA4_E4B.model: _GEMMA4_EVERY_PRECISION,
        llm_images.BOLT_E2B.model: _GEMMA4_EVERY_PRECISION,
        llm_images.BOLT_E4B.model: _GEMMA4_EVERY_PRECISION,
    }
)


def gemma4_measured(model: str) -> str:
    """What this path measured of a Gemma 4 spec's model (`GEMMA4_MEASURED`)."""
    built = f"built through mobius {onnx_mobius.MOBIUS_COMMIT[:8]} (onnx_mobius); "
    said = GEMMA4_MEASURED.get(model)
    if said is None:
        return built + f"{model} was not measured through verify on this path"
    return (
        built + f"measured through convert onnx and verify ({_GEMMA4_SECTION}): {model} {said}; "
        "int4-tuned was not measured on this path"
    )


# What was measured for each family on this path.
FAMILIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "gemma-3-text": (
            "measured through convert onnx and verify (2026-12-06, MEASUREMENTS.md): "
            "a gemma-3-270m-it tuned on banking77, 600 held-out rows, fp32 the same text as the "
            "float reference on every row, int8 cost -0.0033 ±0.0146, unresolved; gemma-3-1b-it "
            "was not measured on this path"
        ),
        "qwen-2.5": (
            "measured through convert onnx and verify (2026-12-06, MEASUREMENTS.md): "
            "a Qwen2.5-0.5B-Instruct tuned on banking77, 600 held-out rows, fp32 the same text "
            "as the float reference on every row, int8 cost -0.0017 ±0.0057, unresolved; the "
            "1.5B was not measured on this path"
            "; on the tool path (2026-12-25, MEASUREMENTS.md), a Qwen2.5-0.5B-Instruct tuned on "
            "mobile-actions with its declarations, 640 held-out rows on the CPU, fp32 scored as "
            "the float reference on every row, int8 cost -0.0016 ±0.0047 and int4 +0.0063 "
            "±0.0123, both unresolved"
        ),
        "lfm2.5": (
            "measured through convert onnx and verify (MEASUREMENTS.md): banking77 fine-tunes, "
            "600 held-out rows, fp32 the same answer as the float reference on every row; "
            "LFM2.5-350M (2026-12-10) int8 cost -0.0033 ±0.0065 and int4 -0.0150 ±0.0188, both "
            "unresolved; LFM2.5-230M (2026-12-13) int8 +0.0050 ±0.0098, unresolved, and int4 "
            "+0.0367 ±0.0207, resolved; the 1.2B models were built, not measured, on this path"
            "; on the tool path (2026-12-25, MEASUREMENTS.md), an LFM2.5-350M tuned on "
            "mobile-actions with its declarations, 640 held-out rows on the CPU, fp32 scored as "
            "the float reference on every row, int8 cost 0.0000 ±0.0047 and int4 +0.0094 ±0.0123, "
            "both unresolved"
        ),
        "lfm2": (
            "measured through convert onnx and verify (2026-12-13, MEASUREMENTS.md): a "
            "LFM2-700M tuned on banking77, 600 held-out rows, fp32 the same answer as the float "
            "reference on every row, int8 cost +0.0050 ±0.0057 and int4 +0.0133 ±0.0167, both "
            "unresolved; LFM2-2.6B, LFM2-2.6B-Exp and LFM2.5-1.2B-JP-202606 were built, not "
            "measured, on this path"
            "; on the tool path (2026-12-25, MEASUREMENTS.md), an LFM2-700M tuned on "
            "mobile-actions with its declarations, 640 held-out rows on the CPU, fp32 scored as "
            "the float reference on every row, int8 cost +0.0016 ±0.0047 and int4 -0.0016 "
            "±0.0081, both unresolved"
        ),
        "lfm2.5-2.6b": (
            "measured through convert onnx and verify (2026-12-13, MEASUREMENTS.md): a "
            "LFM2.5-2.6B tuned on banking77, 600 held-out rows, fp32 the same answer as the "
            "float reference on every row, int8 cost +0.0017 ±0.0033, unresolved, and int4 "
            "+0.0183 ±0.0150, resolved"
        ),
        "lfm2.5-vl": (
            "measured through convert onnx and verify (2026-12-24, MEASUREMENTS.md, "
            "LFM2.5-VL-450M on beans pictures): an LFM2.5-VL-450M tuned on 865 beans pictures, "
            "300 held-out pictures, the cpu-int4-tuned folder 0.8333 against the float "
            "reference's 0.8267, cost -0.0067 ±0.0131, unresolved; fp32 on the CPU and on WebGPU "
            "and int8 and int4 on the CPU were measured on a 20-picture smoke only "
            "(docs/notes/vlm-pictures.md); fp16 was built, not measured, on this path"
        ),
        "smolvlm2": (
            "built in litetune's own layout, typed lfm2_vl (onnx_own_layout), and measured "
            "through convert onnx and verify (2026-12-23, MEASUREMENTS.md, SmolVLM2-500M on beans "
            "pictures): a SmolVLM2-500M tuned on 865 beans pictures, 300 held-out pictures, the "
            "cpu-int8 folder 0.8233 against the float reference's 0.8267, cost +0.0033 ±0.0146, "
            "unresolved; the other recipes and WebGPU were measured on a 20-picture smoke only "
            "(docs/notes/vlm-pictures.md)"
        ),
        "internvl3": (
            "built in litetune's own layout, typed lfm2_vl (onnx_own_layout), and measured "
            "through convert onnx and verify (2026-12-23, MEASUREMENTS.md, InternVL3-1B on beans "
            "pictures): an InternVL3-1B tuned on 865 beans pictures, 300 held-out pictures, the "
            "cpu-int8 folder 0.8633 against the float reference's 0.8600, cost -0.0033 ±0.0173, "
            "unresolved; the other recipes and WebGPU were measured on a 20-picture smoke only "
            "(docs/notes/vlm-pictures.md)"
        ),
        "qwen-3": (
            "measured with onnxruntime-genai 0.20.0's builder and runtime (2026-12-06): "
            "Qwen3-0.6B built at fp32 and int4, and its template and ids matched transformers on "
            "one prompt; on the tool path (2026-12-25, MEASUREMENTS.md), a Qwen3-0.6B tuned on "
            "mobile-actions with its declarations, 640 held-out rows on the CPU, fp32 scored as "
            "the float reference on every row, int8 cost +0.0031 ±0.0047 and int4 +0.0016 "
            "±0.0092, both unresolved"
        ),
        "minicpm5": (
            "measured through convert onnx and verify (2026-12-25, MEASUREMENTS.md): a "
            "MiniCPM5-1B tuned on banking77, 600 held-out rows, fp32 the same answer as the float "
            "reference on every row on the CPU and WebGPU; int8 cost +0.0083 ±0.0073 on the CPU "
            "and +0.0033 ±0.0080 on WebGPU, int4 +0.0267 ±0.0222 and +0.0333 ±0.0226, the CPU "
            "int8 and each int4 cost resolved; on CUDA on an NVIDIA A100, fp16 cost 0.0000 "
            "±0.0050 and int4-tuned -0.0033 ±0.0131, and the cpu-int4-tuned folder on that host's "
            "CPU -0.0017 ±0.0135, each unresolved"
        ),
        "granite-4.1": (
            "measured through convert onnx and verify (2026-12-25, MEASUREMENTS.md): a "
            "granite-4.1-3b tuned on banking77, 600 held-out rows on the CPU, fp32 the same "
            "answer as the float reference on every row, int8 cost -0.0017 ±0.0057 and int4 "
            "+0.0083 ±0.0127, both unresolved; on CUDA on an NVIDIA A100, fp16 the same answer "
            "as the float reference on every row, int4-tuned 0.0000 ±0.0065, and the "
            "cpu-int4-tuned folder on that host's CPU 0.0000 ±0.0080, both unresolved"
        ),
        "functiongemma": (
            "measured through convert onnx and verify on the tool path (2026-12-25, "
            "MEASUREMENTS.md): a functiongemma-270m-it tuned on mobile-actions with its "
            "declarations, 640 held-out rows, fp32 and int8 scored as the float reference on "
            "every row on the CPU and WebGPU; int4 cost +0.1703 ±0.0331 on the CPU and "
            "+0.1797 ±0.0342 on WebGPU, both resolved; on CUDA on an NVIDIA A100 fp16 scored as "
            "the float reference on every row and int4-tuned cost +0.0156 ±0.0130, resolved, the "
            "cpu-int4-tuned folder on that host's CPU the same"
        ),
        "qwen-3.5": (
            "measured through convert onnx and verify (2026-12-23, MEASUREMENTS.md, Qwen 3.5 as "
            "ONNX folders): a Qwen3.5-0.8B, -2B and -4B each tuned on banking77, 300 held-out "
            "rows, on a Mac's CPU and WebGPU and, tuned again, on CUDA on an NVIDIA A100: fp32 "
            "on the Mac and fp16 on CUDA gave the reference's text on every row; the one cost "
            "that resolved is int4's on the A100's 0.8B, +0.0267 ±0.0244"
        ),
        **{spec.family: gemma4_measured(spec.model) for spec in llm_images.GEMMA4_SPECS},
    }
)
REFUSED_FAMILIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        # The Gemma 4 sizes no rule of litetune's claims by name (`models.RULES`' bare
        # `gemma-4`): gemma-4-26B-A4B and -12B among them.
        "gemma-4": (
            "not built through mobius here: the 2026-12-24 spike built Gemma 4 E2B, E4B, 31B and "
            "Nemotron 3.5 Bolt E2B configs, not 26B-A4B (a mixture of experts) or 12B"
        ),
        "gemma3-text-unidentified": (
            "config.json says gemma3_text, which FunctionGemma and Gemma 3 share, and nothing "
            "names which this is: pass --base-model"
        ),
    }
)
UNKNOWN_FAMILY_REFUSAL: Final = (
    f"no rule of litetune's names this checkpoint's family; convert onnx takes {ACCEPTED}"
)
# A checkpoint `tune` trained with declarations, of a model litetune records no tool path for.
TOOLS_RECORD_REFUSAL: Final = (
    "the checkpoint records tool declarations, and litetune records no tool path for {model}: "
    "an app could not be handed what the model was trained to call"
)
# A family litetune has a rule for (Granite 4.1, say), but not on this path.
NO_ONNX_RULE_REFUSAL: Final = (
    "litetune has a rule for this family but none on the ONNX path: it has not been built "
    f"or measured through convert onnx; convert onnx takes {ACCEPTED}"
)

# The one switch for a platform this path is refused on, by `sys.platform`. Empty: every pin of
# both environments has a wheel for win_amd64, linux x86_64 and macOS arm64 (`wheels`); the
# path has been run on macOS arm64 only.
REFUSED_PLATFORMS: frozenset[str] = frozenset()

REQUEST_CHECK: Final = "onnx request"
ENV_CHECK: Final = "onnx environment"
OUTPUT_CHECK: Final = "onnx output folder"
BUILD_CHECK: Final = "onnx build {recipe}"
PROBE_CHECK: Final = "onnx probe {recipe}"
TEMPLATE_CHECK: Final = "onnx template {recipe}"
TOKENIZER_CHECK: Final = "onnx tokenizer {recipe}"
DECODER_CHECK: Final = "onnx tokenizer decoder {recipe}"
ENGINE_TEMPLATE_CHECK: Final = "onnx template engine {recipe}"
FOLDER_CHECK: Final = "onnx folder {recipe}"
PICTURE_CHECK: Final = "onnx pictures {recipe}"
MOBIUS_CHECK: Final = "onnx mobius folder {recipe}"
QUANT_CHECK: Final = "onnx quantize {recipe}"
MEDIA_CHECK: Final = "onnx media {recipe}"
GRAPH_NAMES_CHECK: Final = "onnx graph names {recipe}"
PARTS_CHECK: Final = "onnx own layout"
PUBLISH_CHECK: Final = "onnx publish {recipe}"
ACCUMULATION_CHECK: Final = "onnx webgpu accumulation {recipe}"
# The WebGPU execution provider's option that makes MatMul, Gemm and MatMulNBits add up their
# products in float32. Off by default, they add up in the output's type, float16 for a folder
# whose activations are float16 (onnxruntime 1.32.0 `webgpu_provider_options.h:71`,
# `webgpu_execution_provider.h:69-72`, `math/matmul.cc:86`); onnxruntime-genai 0.20.0 passes
# provider_options through as written and turns it on itself only for a batch above 1 and for
# dflash2 (`src/ep/webgpu/session_options.cpp:18-31`). It acts only where a MatMul's input is
# float16 (`math/matmul.cc:314-315`), so an fp32 folder is left without it, and so is an int4
# or int4-tuned one. On five checkpoints (2026-12-29, an Apple GPU, 1,000 emotion rows each)
# fp16 and int8 came closer to the float model on all five; int4's rows that differed from it
# went 175/58/158/49/284 -> 177/55/147/46/283, small against int4's own distance from the float
# model, no interval measured. Prefill on Qwen2.5-0.5B-Instruct alone: int4 3,694 -> 3,452
# tokens/s, fp16 4,348 -> 3,875; int8's speed was not measured. On an Apple GPU it
# also turns off the subgroup-matrix MatMul (`math/matmul.cc:515`), whose Metal kernels cannot
# yet take float16 inputs to float32 results (microsoft/onnxruntime#34028): measure its price
# there again when the pin moves. microsoft/onnxruntime#34521 makes the 8x8x8 MatMulNBits tile
# add up in float32 by itself. Measured on Qwen2.5-0.5B-Instruct's webgpu-fp16 folder, an Apple
# Silicon Mac's GPU, 1000 emotion rows against the float32 model: 17 rows answered differently
# without it, 2 with it.
WEBGPU_FP32_ACCUMULATION: Final = ("enableMatmulFp32Accumulation", "1")

NOT_VERIFIED: Final = (
    "not verified: a folder the builder wrote and the runtime loaded is not a measured model. "
    "Run `litetune verify --model <folder> --reference <checkpoint> --data <held-out>`"
)
QWEN35_LATER_TURNS: Final = (
    "a later turn: Qwen 3.5's template renders an earlier assistant reply without the think "
    "block its generation prompt began that reply with (an empty one, closed, when thinking is "
    "off), so an app that keeps the ids it has fed and appends only each new turn feeds a "
    "history that a rendering of the whole conversation does not produce; verify measures "
    "single-turn prompts"
)
GEMMA3_LATER_TURNS: Final = (
    "a later turn: onnxruntime-genai 0.20.0's apply_chat_template of one Gemma 3 user message "
    "starts with <bos>, which the template's rendering of the whole conversation has only at "
    "its start (measured 2026-12-06), so an app that templates each new message alone and "
    "appends it puts a second <bos> mid-conversation; verify measures single-turn prompts"
)
PROVIDER_ONLY: Final = (
    "built for onnxruntime's {provider} execution provider (`-e {provider}`), which its "
    "genai_config.json opens the session on. Of the folders built for one provider and run on "
    "another, two were tried, both gemma-3-270m-it: a CPU fp32 folder failed to load on WebGPU "
    "and a WebGPU fp16 folder failed on the CPU (2026-12-08); no other pair was tried. Measure "
    "it with `litetune verify --backend {backend}`"
)
NOT_LOADED_ON_PROVIDER: Final = (
    "the probe loaded this folder with its execution providers cleared, on the CPU, to check how "
    "it renders a prompt; loading it on {provider} was not attempted, and nothing here ran a token "
    "there. verify does"
)
PATH_LEFT_OUT: Final = (
    "a note naming a local path is left out of this file; the convert run's own report "
    "(--json) carries it"
)
PUBLISH_WHERE: Final = (
    "this file carries every check up to the folder check; the publish check, which only "
    "succeeds once this file is in place, is in the convert run's own report (--json)"
)

# What verify's candidate sets on every row, besides max_length: each search setting
# onnxruntime-genai 0.20.0's `set_search_options` accepted (tried 2026-12-06), at the value that
# leaves greedy decoding unchanged. `max_length` is set per row (`onnx_verify`), and
# `past_present_share_buffer` is the KV cache's layout, not a decoding setting.
GREEDY_SEARCH: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "do_sample": False,
        "repetition_penalty": 1.0,
        "num_beams": 1,
        "num_return_sequences": 1,
        "no_repeat_ngram_size": 0,
        "min_length": 0,
        "length_penalty": 1.0,
        "diversity_penalty": 0.0,
        "early_stopping": True,
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 1.0,
    }
)


class OnnxConvertError(ValueError):
    """`convert onnx` was asked for something it does not do. Said before anything
    runs; a statement about the request, never about a model."""


def host_refusal(platform: str = sys.platform) -> str | None:
    """Why this path does not run on `platform`, or None (`REFUSED_PLATFORMS`)."""
    if platform in REFUSED_PLATFORMS:
        return f"convert onnx is not supported on {platform}"
    return None


def variant_name(provider: str, recipe: str) -> str:
    """The folder one recipe is built into for one provider: `cpu-int8`, `webgpu-int4`."""
    return f"{provider}-{recipe}"


def backend_for_provider(provider: str) -> str:
    """The `verify --backend` that measures a folder built for `provider`."""
    return "gpu" if provider in GPU_PROVIDERS else "cpu"


def variants(recipes: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Every (provider, recipe) pair `recipes` builds, recipe by recipe, providers in order."""
    return tuple(
        (provider, recipe)
        for recipe in recipes
        for provider in EXECUTION_PROVIDERS
        if (provider, recipe) not in PAIR_REFUSALS
    )


def recipe_problem(recipes: Sequence[str]) -> str | None:
    """Why `recipes` cannot be built, or None. There is no default recipe."""
    if not recipes:
        return (
            f"convert onnx needs --recipe; there is no default. One or more of "
            f"{', '.join(RECIPES)}"
        )
    for recipe in recipes:
        if recipe not in RECIPES:
            return (
                f"convert onnx builds {', '.join(RECIPES)}; {recipe!r} is not one of them "
                "(the .litertlm recipes are not ONNX ones)"
            )
    return None


def settings_not_applied(search: Mapping[str, Any] | None) -> dict[str, Any]:
    """The settings of a genai_config.json `search` block that verify's greedy run sets to
    something else (`GREEDY_SEARCH`): what an app reading the block gets that verify does not
    measure. Shared by convert's report and verify's limitation."""
    if not isinstance(search, Mapping):
        return {}
    return {k: search[k] for k, v in GREEDY_SEARCH.items() if k in search and search[k] != v}


def sampling_limitation(search: Mapping[str, Any] | None) -> str | None:
    """The sentence naming `settings_not_applied`, or None when there are none."""
    left = settings_not_applied(search)
    if not left:
        return None
    shown = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(left.items()))
    return (
        f"genai_config.json's search block holds settings verify does not apply, as the builder "
        f"wrote them: {shown}. An app that reads them does not decode the way verify measures "
        "(greedy, repetition_penalty 1.0)"
    )


def read_search(folder: Path) -> tuple[dict[str, Any] | None, str | None]:
    """genai_config.json's `search` block, and why it could not be read."""
    try:
        config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"{GENAI_CONFIG} could not be read: {type(exc).__name__}"
    search = config.get("search") if isinstance(config, dict) else None
    if not isinstance(search, dict):
        return None, f"{GENAI_CONFIG} has no search block"
    return dict(search), None


def generation_config_differences(
    search: Mapping[str, Any] | None, checkpoint: Path
) -> dict[str, dict[str, Any]]:
    """Where the folder's search block and the checkpoint's generation_config.json disagree, for
    each setting both name: {setting: {"folder": value, "checkpoint": value}}."""
    if not isinstance(search, Mapping):
        return {}
    try:
        generation = json.loads((checkpoint / "generation_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(generation, dict):
        return {}
    return {
        k: {"folder": search[k], "checkpoint": generation[k]}
        for k in sorted(search)
        if k in generation and generation[k] != search[k]
    }


# -- digests --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FileDigest:
    bytes: int
    sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {"bytes": self.bytes, "sha256": self.sha256}


@dataclass(frozen=True)
class FolderDigest(Mapping[str, FileDigest]):
    """Every file of a folder but its report, by relative name."""

    files: Mapping[str, FileDigest]

    def __getitem__(self, name: str) -> FileDigest:
        return self.files[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.files)

    def __len__(self) -> int:
        return len(self.files)

    @property
    def total_bytes(self) -> int:
        return sum(f.bytes for f in self.files.values())

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return {name: self.files[name].as_dict() for name in sorted(self.files)}

    @classmethod
    def parse(cls, value: Any) -> FolderDigest | None:
        """A digest as `as_dict` writes it, or None for anything else."""
        if not isinstance(value, dict):
            return None
        files: dict[str, FileDigest] = {}
        for name, entry in value.items():
            if not (isinstance(name, str) and isinstance(entry, dict)):
                return None
            size, sha = entry.get("bytes"), entry.get("sha256")
            if not (isinstance(size, int) and not isinstance(size, bool) and size >= 0):
                return None
            if not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
                return None
            files[name] = FileDigest(size, sha)
        return cls(MappingProxyType(files))


def local_paths(*paths: str | Path | None) -> list[bytes]:
    """The byte strings a file would carry if it named one of `paths`: each made absolute,
    resolved, as given when it has more than one component, and as JSON writes each (a Windows
    path's backslashes doubled). The home folder is always one of them."""
    found: list[str] = []
    for path in (*paths, Path.home()):
        if path is None or str(path) == "":
            continue
        given = Path(path)
        variants = [str(given.absolute()), str(given.resolve())]
        if len(given.parts) > 1:
            variants.append(str(path))
        for variant in variants:
            for text in (variant, json.dumps(variant)[1:-1]):
                if len(text) > 1 and text not in found:
                    found.append(text)
    return [text.encode("utf-8") for text in found]


_CHUNK = 1 << 20


def _one_name_homes() -> frozenset[bytes]:
    """The home folder as a file would write it, where it is a folder of one name: `/root`, the
    home of root on Linux (`one_name_posix_paths`)."""
    home = Path.home()
    return one_name_posix_paths((home.absolute(), home.resolve()))


def one_name_posix_paths(paths: Iterable[PurePath]) -> frozenset[bytes]:
    """Those of `paths` that are a POSIX folder of one name below `/`, each judged by itself: a
    home that links elsewhere keeps the exception only for the spelling of one name, and a
    Windows drive or a folder on one is never in it."""
    return frozenset(str(p).encode("utf-8") for p in paths if p.anchor == "/" and len(p.parts) == 2)


def _path_pattern(needle: bytes, home_of_one_name: bool) -> re.Pattern[bytes]:
    """Where a file holds `needle`: anywhere, because a binary format stores a string with no
    end mark and any byte may follow it, except for a home folder of one name, which counts only
    where a separator follows it, a path below it: Qwen 3.5's vocabulary has the token `/root`,
    and the builder's fp16 graph names nodes `.../MRotaryEmbedding/root_input/Cast`
    (2026-12-23)."""
    return re.compile(re.escape(needle) + (rb"(?=[/\\])" if home_of_one_name else b""))


def digest_and_search(path: Path, needles: Sequence[bytes]) -> tuple[FileDigest, list[bytes]]:
    """The file's digest, and which of `needles` it names as a path (`_path_pattern`), in one
    read."""
    digest = hashlib.sha256()
    found: list[bytes] = []
    homes = _one_name_homes() if needles else frozenset()
    patterns = [(n, _path_pattern(n, n in homes)) for n in needles]
    # The window keeps the previous chunk's last bytes, as many as the longest needle, so a
    # needle split between chunks is whole in the next window, with the byte after it.
    overlap = max((len(n) for n in needles), default=0)
    tail = b""
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
            size += len(chunk)
            window = tail + chunk
            for needle, pattern in patterns:
                if needle not in found and pattern.search(window):
                    found.append(needle)
            tail = window[-overlap:] if overlap else b""
    return FileDigest(size, digest.hexdigest()), found


def folder_digests(
    folder: Path, needles: Sequence[bytes] = ()
) -> tuple[FolderDigest, dict[str, list[str]]]:
    """Every file under `folder` but its report, and the files holding one of `needles`, with
    the ones they hold."""
    files: dict[str, FileDigest] = {}
    leaks: dict[str, list[str]] = {}
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        name = path.relative_to(folder).as_posix()
        if name == REPORT_NAME:
            continue
        files[name], found = digest_and_search(path, needles)
        if found:
            leaks[name] = [n.decode("utf-8", "replace") for n in found]
    return FolderDigest(MappingProxyType(files)), leaks


# -- what a path may be called in a report --------------------------------------------------------

_HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")


def is_local_path(name: str | None) -> bool:
    """Whether `name` is, or is written as, a local path rather than a Hub id."""
    if not name:
        return False
    return not (_HUB_ID.fullmatch(name) and not Path(name).exists())


def shareable_name(name: str) -> str:
    """`name` as a report may carry it: a Hub id as it is, anything that is or looks like a
    local path as its last component."""
    return Path(name).name or name if is_local_path(name) else name


# -- the request ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class OnnxExportRequest:
    model: str
    output_dir: Path
    recipes: tuple[str, ...]
    base_model: str | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    build_env: envs.StageEnv = envs.ONNX_EXPORT
    # The environment a family mobius builds (`onnx_mobius.MobiusPath`) is built in; it takes
    # `build_env`'s place once the checkpoint is identified (`run_onnx_export`).
    mobius_env: envs.StageEnv = envs.ONNX_MOBIUS
    # `int4-tuned`'s GPTQ step and tuning: no time limit unless the caller gives one
    # (`convert onnx --timeout-s`), as for a `.litertlm` (`ExportRequest.gptq_timeout_s`).
    tune_timeout_s: int | None = None

    def __post_init__(self) -> None:
        cleaned: list[str] = []
        for recipe in self.recipes:
            name = recipe.strip()
            if name not in cleaned:
                cleaned.append(name)
        problem = recipe_problem(cleaned)
        if problem:
            raise OnnxConvertError(problem)
        if not isinstance(self.timeout_s, int) or isinstance(self.timeout_s, bool):
            raise OnnxConvertError(f"--timeout-s must be a whole number, not {self.timeout_s!r}")
        if self.timeout_s <= 0:
            raise OnnxConvertError(f"--timeout-s must be positive, not {self.timeout_s}")
        if self.tune_timeout_s is not None and (
            not isinstance(self.tune_timeout_s, int)
            or isinstance(self.tune_timeout_s, bool)
            or self.tune_timeout_s <= 0
        ):
            raise OnnxConvertError(
                f"--timeout-s must be a positive whole number, not {self.tune_timeout_s!r}"
            )
        object.__setattr__(self, "recipes", tuple(cleaned))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))

    @property
    def tuning_env(self) -> envs.StageEnv:
        """Where `int4-tuned`'s GPTQ step and tuning run: `build_env`, but for a checkpoint `tune`
        trained on pictures (`int4_gptq.checkpoint_pictures`) `envs.EXPORT_VISION`. Both read each
        row's picture through the checkpoint's processor, whose Pillow and torchvision the build
        environment does not hold; `convert litertlm`'s GPTQ step calibrates the same rows there.
        Asked only for a run with `int4-tuned`. A picture record that cannot be read, or that the
        records beside it contradict, is the GPTQ step's to refuse; its environment is then the
        one a picture checkpoint's would be. A checkpoint trained on audio clips
        (`int4_gptq.checkpoint_audio`) calibrates there too: its rows are read through the same
        `AutoProcessor`, which does not load without torchvision (`envs.TRAIN_VISION`'s note),
        and `convert litertlm` exports it there (`export.ExportRequest.vision_env`)."""
        try:
            pictures = int4_gptq.checkpoint_pictures(self.model, self.base_model)
            audio = int4_gptq.checkpoint_audio(self.model, self.base_model)
        except int4_gptq.PictureRecordError:
            return envs.EXPORT_VISION
        if pictures is not None or audio is not None:
            return envs.EXPORT_VISION
        return self.build_env

    @property
    def variants(self) -> tuple[tuple[str, str], ...]:
        """The (provider, recipe) pairs this request builds."""
        return variants(self.recipes)

    @property
    def refused_pairs(self) -> tuple[tuple[str, str], ...]:
        """The (provider, recipe) pairs of the requested recipes that are not built."""
        return tuple(
            (provider, recipe)
            for recipe in self.recipes
            for provider in EXECUTION_PROVIDERS
            if (provider, recipe) in PAIR_REFUSALS
        )

    def dir_for(self, provider: str, recipe: str) -> Path:
        assert (provider, recipe) in self.variants, (provider, recipe)
        return self.output_dir / variant_name(provider, recipe)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "output_dir": str(self.output_dir),
            "recipes": list(self.recipes),
            "base_model": self.base_model,
            "timeout_s": self.timeout_s,
            "environment": {"name": self.build_env.name, "identity": self.build_env.identity},
        }


# -- the report a folder carries ------------------------------------------------------------------


@dataclass(frozen=True)
class OnnxFolderReport:
    """The convert.json in a published folder, written by `convert` and read by `verify`."""

    recipe: str
    family: str
    identity: str
    prompt_mode: str | None
    outcome: str
    checks: tuple[Mapping[str, Any], ...]
    request: Mapping[str, Any]
    environment: Mapping[str, Any]
    toolchain: Mapping[str, Any] | None
    files: FolderDigest
    sampling_defaults: Mapping[str, Any] | None
    settings_not_applied: Mapping[str, Any]
    generation_config_differences: Mapping[str, Any]
    scrubbed: Mapping[str, Any]
    probe: Mapping[str, Any]
    limitations: tuple[str, ...]
    # Which onnxruntime execution provider the folder was built for; "cpu" for a folder whose
    # report predates the field (`ONNX_SCHEMA_CPU_ONLY`).
    execution_provider: str = "cpu"

    @property
    def shipped_bytes(self) -> int:
        return self.files.total_bytes

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": ONNX_SCHEMA,
            "direction": "llm",
            "kind": "onnx",
            "verified": False,
            "unverified_reason": NOT_VERIFIED,
            "outcome": self.outcome,
            "checks": [dict(c) for c in self.checks],
            "checks_note": PUBLISH_WHERE,
            "request": dict(self.request),
            "environment": dict(self.environment),
            "toolchain": dict(self.toolchain) if self.toolchain is not None else None,
            "family": self.family,
            "family_measured": FAMILIES.get(self.family),
            "identity": self.identity,
            "prompt_mode": self.prompt_mode,
            "recipe": self.recipe,
            "execution_provider": self.execution_provider,
            "builder": exporter_record(self.execution_provider, self.recipe, self.family),
            "files": self.files.as_dict(),
            "shipped_bytes": self.shipped_bytes,
            "sampling_defaults": (
                dict(self.sampling_defaults) if self.sampling_defaults is not None else None
            ),
            "settings_not_applied": dict(self.settings_not_applied),
            "generation_config_differences": dict(self.generation_config_differences),
            "scrubbed": dict(self.scrubbed),
            "probe": dict(self.probe),
            "limitations": list(self.limitations),
        }

    @classmethod
    def parse(cls, value: Any) -> tuple[OnnxFolderReport | None, str | None]:
        """The report, or why `value` is not one this module wrote."""
        schema = value.get("schema") if isinstance(value, dict) else None
        if not isinstance(value, dict) or schema not in (ONNX_SCHEMA, ONNX_SCHEMA_CPU_ONLY):
            return None, f"its {REPORT_NAME} is not one `convert onnx` wrote"
        recipe, family = value.get("recipe"), value.get("family")
        # A string first: a JSON list or object is unhashable, and the tests below would raise.
        if not isinstance(recipe, str) or recipe not in RECIPES:
            return None, f"its {REPORT_NAME} names recipe {recipe!r}, not one of {list(RECIPES)}"
        if schema == ONNX_SCHEMA_CPU_ONLY and recipe not in CPU_ONLY_RECIPES:
            return None, (
                f"its {REPORT_NAME} is an {ONNX_SCHEMA_CPU_ONLY} report naming {recipe!r}; that "
                f"version built {', '.join(CPU_ONLY_RECIPES)} only"
            )
        provider = value.get("execution_provider") if schema == ONNX_SCHEMA else "cpu"
        if not isinstance(provider, str) or provider not in EXECUTION_PROVIDERS:
            return None, (
                f"its {REPORT_NAME} names execution provider {provider!r}, not one of "
                f"{list(EXECUTION_PROVIDERS)}"
            )
        if (provider, recipe) in PAIR_REFUSALS:
            return None, (
                f"its {REPORT_NAME} names {variant_name(provider, recipe)}, a pair `convert onnx` "
                "does not build"
            )
        if not isinstance(family, str) or family not in FAMILIES:
            return None, f"its {REPORT_NAME} names family {family!r}, not one this path builds"
        files = FolderDigest.parse(value.get("files"))
        if files is None:
            return None, f"its {REPORT_NAME} lists no readable file digests"
        problem = _report_field_problem(value)
        if problem is not None:
            return None, f"its {REPORT_NAME} {problem}"

        def mapping(key: str) -> Mapping[str, Any]:
            return MappingProxyType(dict(value[key]))

        return (
            cls(
                recipe=str(recipe),
                family=str(family),
                identity=value["identity"],
                prompt_mode=value["prompt_mode"],
                outcome=value["outcome"],
                checks=tuple(MappingProxyType(dict(c)) for c in value["checks"]),
                request=mapping("request"),
                environment=mapping("environment"),
                toolchain=mapping("toolchain") if value["toolchain"] is not None else None,
                files=files,
                sampling_defaults=(
                    mapping("sampling_defaults") if value["sampling_defaults"] is not None else None
                ),
                settings_not_applied=mapping("settings_not_applied"),
                generation_config_differences=mapping("generation_config_differences"),
                scrubbed=mapping("scrubbed"),
                probe=mapping("probe"),
                limitations=tuple(value["limitations"]),
                execution_provider=provider,
            ),
            None,
        )


_OBJECTS: Final = (
    "request",
    "environment",
    "settings_not_applied",
    "generation_config_differences",
    "scrubbed",
    "probe",
)
_NULLABLE_OBJECTS: Final = ("toolchain", "sampling_defaults")


def _report_field_problem(value: Mapping[str, Any]) -> str | None:
    """Why one of a report's fields is not what `OnnxFolderReport.as_dict` writes, or None."""
    for key in (*_OBJECTS, *_NULLABLE_OBJECTS, "identity", "prompt_mode", "outcome"):
        if key not in value:
            return f"has no {key}"
    for key in _OBJECTS:
        if not isinstance(value[key], dict):
            return f"has a {type(value[key]).__name__} for {key}, not an object"
    for key in _NULLABLE_OBJECTS:
        if value[key] is not None and not isinstance(value[key], dict):
            return f"has a {type(value[key]).__name__} for {key}, not an object or null"
    if not isinstance(value["identity"], str):
        return f"has a {type(value['identity']).__name__} for identity, not a string"
    if value["prompt_mode"] is not None and (
        not isinstance(value["prompt_mode"], str)
        or value["prompt_mode"] not in {m.value for m in PromptMode}
    ):
        return f"names prompt_mode {value['prompt_mode']!r}, not a prompt mode or null"
    if not isinstance(value["outcome"], str) or value["outcome"] not in {o.value for o in Outcome}:
        return f"names outcome {value['outcome']!r}, not an outcome"
    checks = value.get("checks")
    if not isinstance(checks, list) or not all(
        isinstance(c, dict)
        and all(isinstance(c.get(k), str) for k in ("name", "outcome", "detail"))
        for c in checks
    ):
        return "has checks that are not a list of named checks"
    limitations = value.get("limitations")
    if not isinstance(limitations, list) or not all(isinstance(t, str) for t in limitations):
        return "has limitations that are not a list of strings"
    return None


# -- the result -----------------------------------------------------------------------------------


@dataclass
class OnnxExport:
    """One attempted recipe: its checks, and the folder when it was published."""

    recipe: str
    checks: CheckSet
    folder: Path | None = None
    files: FolderDigest | None = None
    execution_provider: str = "cpu"
    # The checkpoint's family, which decides how the builder is started (`builder_argv`).
    family: str | None = None

    @property
    def variant(self) -> str:
        return variant_name(self.execution_provider, self.recipe)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def published(self) -> bool:
        return self.folder is not None

    @property
    def verified(self) -> bool:
        return False

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "execution_provider": self.execution_provider,
            "variant": self.variant,
            "outcome": self.outcome.value,
            "published": self.published,
            "folder": str(self.folder) if self.folder is not None else None,
            "shipped_bytes": self.files.total_bytes if self.files is not None else None,
            "files": self.files.as_dict() if self.files is not None else None,
            "checks": self.checks.as_dict(),
            "verified": self.verified,
        }


@dataclass
class OnnxExportResult:
    request: OnnxExportRequest
    # The request's and the environment's checks; each recipe's are on its export.
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="convert:onnx"))
    family: str | None = None
    identity: str | None = None
    # Whether litetune reads calls of the checkpoint's family (`has_tool_path`), decided once on
    # the identity as it was read (a snapshot path included), not on `identity`, which is
    # shortened.
    tool_path: bool = False
    prompt_mode: PromptMode | None = None
    toolchain: Toolchain | None = None
    exports: list[OnnxExport] = field(default_factory=list)
    not_attempted: tuple[str, ...] = ()
    limitations: list[str] = field(default_factory=list)
    # `int4-tuned`'s GPTQ and tuning, run once for every provider's folder: the tuned file and
    # the tuning's record, or why there is none (`tuned_reason`).
    tuned_file: Path | None = None
    tuning: Mapping[str, Any] | None = None
    tuned_reason: str | None = None
    calibration_paths: list[Path] = field(default_factory=list)
    # GPTQ's result and the tuning's, for what the store kept for a rerun (`int4_resume`).
    int4_steps: list[int4_gptq.Int4Weights] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        every = CheckSet(name="all", checks=list(self.checks.checks))
        for export in self.exports:
            every.checks.extend(export.checks.checks)
        return every.outcome

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": ONNX_SCHEMA,
            "direction": "llm",
            "kind": "onnx",
            "verified": False,
            "outcome": self.outcome.value,
            "family": self.family,
            "family_measured": FAMILIES.get(self.family or ""),
            "identity": self.identity,
            "prompt_mode": self.prompt_mode.value if self.prompt_mode else None,
            "exports": [e.as_dict() for e in self.exports],
            "not_attempted": list(self.not_attempted),
            "request": self.request.as_dict(),
            "toolchain": self.toolchain.as_dict() if self.toolchain is not None else None,
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            **({"tuning": dict(self.tuning)} if self.tuning is not None else {}),
        }


def _add(checks: CheckSet, events: EventStream, check: Check) -> Check:
    checks.add(check)
    events.check(check)
    return check


def _refuse(result: OnnxExportResult, events: EventStream, detail: str) -> OnnxExportResult:
    """A refusal of the request: could-not-check, nothing attempted."""
    _add(result.checks, events, Check.unchecked(REQUEST_CHECK, detail))
    result.not_attempted = tuple(result.request.recipes)
    events.stage_finished(result.outcome.value, attempted=0)
    return result


# -- what the checkpoint is -----------------------------------------------------------------------


# An embedding record `convert onnx` reaches: one of a family it does not export (the CLI
# routes an exported family's record to `embedding_encoder` first).
EMBEDDING_RECORD_REFUSAL: Final = (
    "the checkpoint is an embedding one of a family convert onnx does not export; "
    "this path builds generation models"
)


def record_refusal(model: Path, record: Mapping[str, Any] | None) -> str | None:
    """Why the checkpoint at `model` is not one this path serves as it was trained, or None."""
    from litetune.embedding_tune import DIRECTION as EMBEDDING_DIRECTION

    if (model / "adapter_config.json").exists():
        return (
            "the checkpoint is a LoRA adapter (it has adapter_config.json); convert onnx builds "
            "a whole checkpoint: convert the merged model `tune` wrote"
        )
    if record is None:
        return None
    if record.get("direction") == EMBEDDING_DIRECTION:
        return EMBEDDING_RECORD_REFUSAL
    if record.get("decision") is not None:
        return (
            "the checkpoint records a decision; a decision is measured by option scoring, which "
            "this path has no runtime side for"
        )
    if record.get("delivery") == "adapter":
        return (
            "the checkpoint records that `tune` delivered an adapter; convert onnx builds a "
            "whole checkpoint"
        )
    mode = record.get("prompt_mode")
    if mode is not None and mode != PromptMode.RUNTIME_RENDERED.value:
        return (
            f"the checkpoint was trained on {mode!r} prompts, and onnxruntime-genai renders every "
            "prompt through the folder's chat template, as an app does; verify measures only "
            "runtime_rendered on this path"
        )
    return None


def picture_record_refusal(model: str, base_model: str | None = None) -> str | None:
    """Why the picture record of the checkpoint at `model` does not hold for the files beside
    it, or None, as `convert litertlm` holds it (`export._recorded_images`): a record that is not
    one `tune` writes, records that disagree on whether it was trained on pictures
    (`int4_gptq.picture_evidence_problem`), a kept template whose bytes are not the recorded
    ones (`llm_images.checked_template`) and processor or tokenizer files that are not the
    recorded ones (`llm_images.processor_mismatch`). Asked before anything is built: every
    folder carries that processor and tokenizer, and `int4-tuned` calibrates and tunes through
    them. The files are named by name alone, as the rest of a refusal names them."""
    from litetune import llm_images

    folder = str(Path(model))
    shown = shareable_name(model)

    def said(text: str) -> str:
        return text.replace(folder, shown)

    try:
        record = llm_images.image_record(model, base_model)
    except (OSError, ValueError) as exc:  # llm_images.ImageRowError among them
        return said(f"its picture record cannot be read: {exc}")
    problem = int4_gptq.picture_evidence_problem(
        record, int4_gptq.picture_evidence(model, base_model)
    )
    if problem is not None:
        return problem
    if record is None:
        return None
    try:
        llm_images.checked_template(model, record)
        mismatch = llm_images.processor_mismatch(model, record)
    except llm_images.ImageRowError as exc:
        return said(str(exc))
    except (OSError, ValueError) as exc:
        return said(
            "its processor files could not be compared with the ones `tune` recorded "
            f"({type(exc).__name__}: {exc})"
        )
    return said(mismatch) if mismatch is not None else None


def audio_record_refusal(model: str) -> str | None:
    """`picture_record_refusal` for a checkpoint `tune` trained on audio clips
    (`llm_audio.audio_record`): the kept template's bytes and the processor files against the
    ones recorded, as `convert litertlm` holds them (`export.py`, the audio record's checks)."""
    from litetune import llm_audio

    folder = str(Path(model))
    shown = shareable_name(model)

    def said(text: str) -> str:
        return text.replace(folder, shown)

    try:
        record = llm_audio.audio_record(model)
    except (OSError, ValueError) as exc:  # llm_audio.AudioRowError among them
        return said(f"its audio record cannot be read: {exc}")
    if record is None:
        return None
    try:
        llm_images.checked_template(model, record, llm_audio.AUDIO_MEDIA)
        mismatch = llm_images.processor_mismatch(model, record, llm_audio.AUDIO_MEDIA)
    except llm_images.ImageRowError as exc:
        return said(str(exc))
    except (OSError, ValueError) as exc:
        return said(
            "its processor files could not be compared with the ones `tune` recorded "
            f"({type(exc).__name__}: {exc})"
        )
    return said(mismatch) if mismatch is not None else None


def trained_template(model: str, base_model: str | None = None) -> str | None:
    """The bundle template `tune` trained a picture or audio checkpoint with, kept beside it
    (`llm_images.TEMPLATE_FILE`) and held to the record's sha256; None for a checkpoint trained
    on text. Asked after `picture_record_refusal` and `audio_record_refusal` passed."""
    from litetune import llm_audio

    record = llm_images.image_record(model, base_model)
    if record is not None:
        return llm_images.checked_template(model, record)
    audio = llm_audio.audio_record(model)
    if audio is not None:
        return llm_images.checked_template(model, audio, llm_audio.AUDIO_MEDIA)
    return None


def _normalised(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower())


def size_of(text: str) -> Size | None:
    """The `SIZES` entry whose name `text` carries."""
    normalised = _normalised(text)
    return next((s for s in SIZES if re.search(s.pattern, normalised)), None)


def exporter_for(family: str | None) -> Exporter:
    """The exporter `family`'s sizes are built by; the builder for a family `SIZES` does not
    hold. Every size of one family has the same."""
    return next((s.exporter for s in SIZES if s.family == family), BuilderPath())


def family_refusal(family: str | None, identity: str) -> str | None:
    """Why a checkpoint of `family`, named `identity`, is not converted to ONNX, or None."""
    verdict = family_verdict(family, identity)
    return verdict.reason if verdict is not None else None


def family_verdict(family: str | None, identity: str) -> Refusal | None:
    """`family_refusal`, saying which kind it is: a family `REFUSED_FAMILIES` names is refused;
    a size, a family or a name nothing has been built for is not built."""
    shown = shareable_name(identity)
    if family in FAMILIES:
        if size_of(identity) is not None:
            return None
        return Refusal("not_built", _size_refusal(shown))
    if family is None:
        if any(re.search(p, _normalised(identity)) for p in FAMILY_NAMES.values()):
            return Refusal("not_built", _size_refusal(shown))
        return Refusal("not_built", f"{shown}: {UNKNOWN_FAMILY_REFUSAL}")
    if family in REFUSED_FAMILIES:
        return Refusal("refused", f"{family}: {REFUSED_FAMILIES[family]}")
    return Refusal("not_built", f"{family}: {NO_ONNX_RULE_REFUSAL}")


def _size_refusal(shown: str) -> str:
    return f"{shown}: convert onnx has not been built for this size; it takes {ACCEPTED}"


def config_refusal(model: Path, size: Size) -> str | None:
    """Why the checkpoint's own config.json is not `size`'s, or None."""
    try:
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"the checkpoint's config.json could not be read: {type(exc).__name__}"
    if not isinstance(config, dict):
        return "the checkpoint's config.json is not an object"
    return config_shape_refusal(config, size)


def config_shape_refusal(config: Mapping[str, Any], size: Size) -> str | None:
    """Why `config`, a checkpoint's config.json, is not `size`'s, or None: its model_type,
    hidden_size and layer count."""
    if size.family == "qwen-3.5":
        # Qwen 3.5's published checkpoints are multimodal and keep the text shapes under
        # `text_config` (Qwen/Qwen3.5-0.8B's do); one `tune` wrote has them at the top. No other
        # family's config is read there.
        text = config.get("text_config")
        shapes = text if isinstance(text, dict) else config
        seen = (
            shapes.get("model_type"),
            shapes.get("hidden_size"),
            shapes.get("num_hidden_layers"),
        )
    else:
        shape = config.get(size.text_config) if size.text_config is not None else config
        if not isinstance(shape, dict):
            shape = {}
        seen = (config.get("model_type"), shape.get("hidden_size"), shape.get("num_hidden_layers"))
    wanted = (size.model_type, size.hidden_size, size.num_hidden_layers)
    if seen != wanted:
        return (
            f"the checkpoint is taken for {size.name}, and its config.json says model_type "
            f"{seen[0]!r}, hidden_size {seen[1]!r}, {seen[2]!r} layers, where {size.name} has "
            f"{wanted[0]!r}, {wanted[1]}, {wanted[2]}: it is not that model"
        )
    return None


def _identify(request: OnnxExportRequest) -> tuple[models.ModelRules | None, str, str | None]:
    """(rules, identity, refusal). The checkpoint's own identity first; `--base-model` only
    where that is ambiguous or agrees with it."""
    recorded = models.recorded_identity(request.model)
    local = models.identify(request.model)
    if not request.base_model:
        return local, recorded or request.model, None
    override = models.identify(request.base_model)
    if recorded and not models.same_family(request.base_model, recorded):
        return (
            None,
            "",
            f"--base-model says {shareable_name(request.base_model)!r} and the checkpoint "
            f"records {shareable_name(recorded)!r}, different families; litetune will not pick "
            "one",
        )
    ambiguous = local is None or local.family == "gemma3-text-unidentified"
    if not ambiguous and (override is None or local is None or override.family != local.family):
        return (
            None,
            "",
            f"--base-model says {shareable_name(request.base_model)!r}, and the checkpoint "
            f"itself is {local.family if local else 'unknown'}; an override is taken only where "
            "the checkpoint does not say what it is",
        )
    return override, request.base_model, None


# -- the run --------------------------------------------------------------------------------------


def run_onnx_export(
    request: OnnxExportRequest, events: EventStream | None = None
) -> OnnxExportResult:
    """Build every requested recipe. Raises nothing about the model: every refusal and failure
    is a check in the result, and only a recipe whose folder was published passed."""
    from litetune.export import resolve_toolchain

    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started("convert-onnx", model=request.model, recipes=list(request.recipes))
    result = OnnxExportResult(request=request)
    env = request.build_env

    problem = host_refusal()
    if problem is None and not env.ready:
        problem = env.refusal()
    if problem:
        return _refuse(result, events, problem)
    model = Path(request.model)
    if not model.is_dir():
        return _refuse(
            result,
            events,
            f"convert onnx reads a local checkpoint directory, and "
            f"{shareable_name(request.model)} is not one (a Hub id is not downloaded here)",
        )
    try:
        read = models.read_training_record(request.model)
    except (OSError, ValueError) as exc:
        return _refuse(result, events, f"its litetune.json cannot be read: {type(exc).__name__}")
    record = read[0] if read else None
    refused = (
        record_refusal(model, record)
        or picture_record_refusal(request.model, request.base_model)
        or audio_record_refusal(request.model)
    )
    if refused:
        return _refuse(result, events, refused)
    rules, identity, refused = _identify(request)
    if refused:
        return _refuse(result, events, refused)
    result.family = rules.family if rules is not None else None
    result.identity = shareable_name(identity)
    refused = family_refusal(result.family, identity)
    if refused:
        return _refuse(result, events, refused)
    result.tool_path = has_tool_path(identity)
    if (record or {}).get("declarations_sha256") and not result.tool_path:
        return _refuse(result, events, TOOLS_RECORD_REFUSAL.format(model=result.identity))
    size = size_of(identity)
    assert size is not None
    refused = config_refusal(model, size)
    if refused:
        return _refuse(result, events, refused)
    if isinstance(size.exporter, MobiusPath):
        refused = _mobius_refusal(model, size.exporter)
        if refused:
            return _refuse(result, events, refused)
        # Built in mobius' environment from here on, every script with it.
        request = replace(request, build_env=request.mobius_env)
        result.request = request
        env = request.build_env
        problem = None if env.ready else env.refusal()
        if problem:
            return _refuse(result, events, problem)
    mode = (record or {}).get("prompt_mode")
    result.prompt_mode = PromptMode(mode) if mode is not None else None
    for provider, recipe in request.variants:
        target = request.dir_for(provider, recipe)
        if target.exists() or target.is_symlink():
            return _refuse(
                result,
                events,
                f"{target} already exists; nothing is written over it. Use another --output-dir",
            )
    _add(
        result.checks,
        events,
        Check.passed(
            REQUEST_CHECK,
            f"{result.family} ({result.identity}, {size.name}), recipes "
            f"{', '.join(request.recipes)}, built as "
            f"{', '.join(variant_name(p, r) for p, r in request.variants)}",
        ),
    )
    result.limitations.extend(PAIR_REFUSALS[pair] for pair in request.refused_pairs)
    broken = models.provenance_error(request.model)
    if broken:
        result.limitations.append(broken)
    result.limitations.append(FAMILIES[result.family or ""])
    if result.prompt_mode is None:
        result.limitations.append(
            "the checkpoint has no litetune.json naming its prompt mode; the folder's runtime "
            "renders every prompt through the chat template, which is right only for a "
            "checkpoint trained on rendered prompts"
        )

    try:
        if request.auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
        logger.exception("provisioning %s failed", env.name)
        return _env_failed(result, events, f"{env.name}: {type(exc).__name__}: {exc}")
    if not env.ready:
        return _env_failed(result, events, f"environment {env.name!r} {env.unready_detail}")
    tuning = request.tuning_env if TUNED_RECIPE in request.recipes else env
    if tuning is not env:
        try:
            if request.auto_provision:
                tuning.provision(events=events)
        except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
            logger.exception("provisioning %s failed", tuning.name)
            return _env_failed(result, events, f"{tuning.name}: {type(exc).__name__}: {exc}")
        if not tuning.ready:
            return _env_failed(
                result, events, f"environment {tuning.name!r} {tuning.unready_detail}"
            )
    _add(result.checks, events, Check.passed(ENV_CHECK, f"{env.name} ({env.identity}) ready"))
    result.toolchain = resolve_toolchain(env)
    if not result.toolchain.available:
        result.limitations.append(
            f"which versions the {env.name} environment holds was not read: "
            f"{result.toolchain.unresolved_reason}"
        )
    try:
        request.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.exception("could not make %s", request.output_dir)
        _add(
            result.checks,
            events,
            Check.unchecked(OUTPUT_CHECK, f"{request.output_dir} could not be made: {exc}"),
        )
        result.not_attempted = tuple(request.recipes)
        events.stage_finished(result.outcome.value, attempted=0)
        return result
    work: Path | None = None
    finished = False
    layout = layout_for(result.family)
    # Made below (`tempfile.mkdtemp`: a name no other run has) for `_own_parts` to write into,
    # and removed when the run ends only once it is there.
    parts: Path | None = None
    try:
        if TUNED_RECIPE in request.recipes:
            # A folder of this run's own (`owned.fresh_dir`: never through a link, never one an
            # earlier run left), removed with everything in it when the run ends.
            try:
                work = owned.fresh_dir(request.output_dir, int4_gptq.WORK_DIR_NAME, "onnx.")
            except OSError as exc:  # owned.OwnedPathError among them
                _add(
                    result.checks,
                    events,
                    Check.unchecked(OUTPUT_CHECK, f"the tuning's work folder: {exc}"),
                )
                result.not_attempted = tuple(request.recipes)
                events.stage_finished(result.outcome.value, attempted=0)
                return result
            try:
                refused = _tuned_int4(request, result, events, record, work)
            except Exception as exc:  # noqa: BLE001 -- the other recipes still build
                logger.exception("int4-tuned's GPTQ and tuning stopped")
                refused = None
                result.tuned_reason = f"GPTQ or the tuning stopped: {type(exc).__name__}: {exc}"
                result.limitations.append(int4_tune.tuned_limitation(result.tuned_reason))
            if refused:
                _add(result.checks, events, Check.unchecked(int4_tune.CHECK_NAME, refused))
                result.not_attempted = tuple(request.recipes)
                result.limitations.append(int4_tune.tuned_limitation(refused))
                events.stage_finished(result.outcome.value, attempted=0)
                return result
        if layout is not None:
            try:
                parts = Path(tempfile.mkdtemp(prefix=".parts.partial-", dir=request.output_dir))
            except OSError as exc:
                _add(
                    result.checks,
                    events,
                    Check.unchecked(PARTS_CHECK, f"the parts' folder could not be made: {exc}"),
                )
                result.not_attempted = tuple(request.recipes)
                events.stage_finished(result.outcome.value, attempted=0)
                return result
            if not _own_parts(request, result, events, layout, parts):
                result.not_attempted = tuple(request.recipes)
                events.stage_finished(result.outcome.value, attempted=0)
                return result
        for provider, recipe in request.variants:
            export = OnnxExport(
                recipe=recipe,
                checks=CheckSet(name=f"convert:onnx:{variant_name(provider, recipe)}"),
                execution_provider=provider,
                family=result.family,
            )
            result.exports.append(export)
            _build_one(request, result, export, events, parts)
        finished = True
    finally:
        if parts is not None:
            _remove_staging(result, _Staging(parts))
        # What the store kept for a rerun (GPTQ serves `int4-tuned` alone here) is cleared once
        # every such folder passed or the tuning gained too little, and left for the rerun
        # otherwise (`int4_resume.keeps`), a convert with no such folder included.
        served = [e for e in result.exports if e.recipe == TUNED_RECIPE]
        int4_resume.settle(
            int4_resume.Store(request.output_dir),
            [entry for step in result.int4_steps for entry in step.kept],
            keep=int4_resume.keeps(
                succeeded=finished
                and bool(served)
                and all(
                    e.outcome is Outcome.PASSED
                    or (
                        result.tuned_file is None
                        and any(int4_resume.declined(step) for step in result.int4_steps)
                    )
                    for e in served
                )
            ),
            whole=True,
        )
        # GPTQ's codes and the tuned file are inputs of the folders, not part of them.
        if work is not None and work.exists():
            shutil.rmtree(work, ignore_errors=True)
            with contextlib.suppress(OSError):  # left where another run's folder is in it
                work.parent.rmdir()
    events.stage_finished(result.outcome.value, attempted=len(result.exports))
    return result


def _mobius_refusal(model: Path, exporter: MobiusPath) -> str | None:
    """Why mobius does not build the checkpoint at `model` as litetune serves it
    (`onnx_mobius.config_refusal`), or None."""
    try:
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"the checkpoint's config.json could not be read: {type(exc).__name__}"
    if not isinstance(config, dict):
        return "the checkpoint's config.json is not an object"
    return onnx_mobius.config_refusal(config, exporter)


def _run_parts_script(
    request: OnnxExportRequest, work: Path, spec: dict[str, Any], name: str
) -> tuple[dict[str, Any] | None, str]:
    """`onnx_own_layout.PARTS_SOURCE` in the build environment: (its answer, or None, and
    what to say when there is none)."""
    script, spec_path = work / PARTS_SCRIPT_NAME, work / f"{name}_spec.json"
    answer = work / f"{name}_answer.json"
    try:
        # Written in the output directory, where the disk may be full: a script that could not
        # be written is one that did not run, said as such.
        script.write_text(PARTS_SOURCE, encoding="utf-8")
        spec_path.write_text(json.dumps({**spec, "answer": str(answer)}), encoding="utf-8")
    except OSError as exc:
        return None, f"the script could not be written: {type(exc).__name__}: {exc}"
    try:
        proc = request.build_env.run(
            ["python", str(script), str(spec_path)],
            timeout=request.timeout_s,
            env={"HF_HUB_OFFLINE": "1"},
        )
    except subprocess.TimeoutExpired:
        return None, f"no result within {request.timeout_s}s"
    except OSError as exc:
        return None, f"the script could not be started: {type(exc).__name__}: {exc}"
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        return None, f"{reading.describe('the script')}: {said}"
    try:
        got = json.loads(answer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"the script exited {proc.returncode} with no readable answer ({exc}): {said}"
    if not isinstance(got, dict):
        return None, f"the script's answer is not an object: {got!r:.200}"
    return got, said


# The parts' comparisons, each a difference relative to the larger output
# (`onnx_own_layout.PARTS_SOURCE`): three with the checkpoint, and the vision graph's rows for
# two pictures in one batch against each alone.
PARITY_GAPS: Final = (
    "wrapper_vs_transformers",
    "graph_vs_wrapper",
    "text_decoder_vs_checkpoint",
    "batch_vs_alone",
)
# What the parts' answer says of the vision graph's batch (`onnx_own_layout.PARTS_SOURCE`).
BATCH_FACTS: Final = (
    "vision_batch",
    "max_frames",
    "vision_rows_at_max_frames",
    "peak_rss_mb_before_max_frames",
    "vision_peak_rss_mb_at_max_frames",
)


# What the parts' answer says of the vision graph's attention (`onnx_own_layout.attention_held`):
# onnxruntime's MultiHeadAttention, which the CPU provider runs without a score matrix where it
# takes its flash path (`onnx_own_layout.MHA_IMPLEMENTATION`'s note).
VISION_ATTENTION_OP: Final = "com.microsoft.MultiHeadAttention"


def attention_problem(got: Mapping[str, Any]) -> str | None:
    """Why the parts' answer does not show `vision.onnx`'s attention as `VISION_ATTENTION_OP`
    nodes, or None. Eager attention holds every layer's scores for all the pictures of a run,
    and onnxruntime-genai runs the graph once over a video's frames."""
    told = got.get("vision_attention")
    nodes = told.get("nodes") if isinstance(told, Mapping) else None
    if (
        not isinstance(told, Mapping)
        or told.get("op") != VISION_ATTENTION_OP
        or not isinstance(nodes, int)
        or isinstance(nodes, bool)
        or nodes < 1
    ):
        return (
            f"{VISION_GRAPH}'s attention is said to be {told!r}, not {VISION_ATTENTION_OP} "
            "nodes: attention written eager holds every layer's scores for all the pictures "
            "of a run"
        )
    return None


def batch_problem(got: Mapping[str, Any], layout: OwnLayout) -> str | None:
    """Why the parts' answer does not show `vision.onnx` taking what the layout needs in one run,
    or None: the bound it was exported for is not `VISION_BATCH`'s for the family, and for a
    layout a video spec names (`max_frames_of`), the frames it was run on are not `max_frames`
    or did not give `tokens_per_picture` rows each."""
    bound = VISION_BATCH[layout.family]
    if got.get("vision_batch") != bound:
        return (
            f"{VISION_GRAPH} was exported for {got.get('vision_batch')!r} pictures in one run, "
            f"where {layout.family} takes {bound}"
        )
    frames = max_frames_of(layout)
    if got.get("max_frames") != frames:
        return (
            f"{VISION_GRAPH} was run on {got.get('max_frames')!r} pictures in one batch, where "
            f"a {layout.family} video gives up to {frames} frames"
        )
    rows = got.get("vision_rows_at_max_frames")
    if frames is not None and rows != frames * layout.tokens_per_picture:
        return (
            f"{VISION_GRAPH} gives {rows!r} rows for {frames} pictures in one batch, not "
            f"{frames} x {layout.tokens_per_picture}"
        )
    return None


def _own_parts(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    events: EventStream,
    layout: OwnLayout,
    parts: Path,
) -> bool:
    """Write, once for every recipe, what the builder does not for `layout`'s family: the text
    decoder as a checkpoint the builder takes, the vision graph and the embedding table
    (`onnx_own_layout`), into `parts`, a new empty folder of this run's. Whether they were
    written; a check either way."""
    events.note(f"writing the vision graph and text decoder of {layout.family}")
    spec = {
        "mode": "parts",
        "family": layout.family,
        "model": str(Path(request.model).absolute()),
        "out": str(parts),
        "vision_batch": VISION_BATCH[layout.family],
        "max_frames": max_frames_of(layout),
    }
    got, said = _run_parts_script(request, parts, spec, "parts")
    if got is None:
        _add(result.checks, events, Check.unchecked(PARTS_CHECK, said))
        return False
    if got.get("ok") is not True:
        _add(
            result.checks,
            events,
            Check.failed(
                PARTS_CHECK, f"the parts were not written: {str(got.get('reason'))[-600:]}"
            ),
        )
        return False
    gaps = {k: got.get(k) for k in PARITY_GAPS}
    off = [
        f"{k} {v!r}"
        for k, v in gaps.items()
        if isinstance(v, bool)
        or not isinstance(v, int | float)
        or not math.isfinite(v)
        or v > PARITY_TOLERANCE
    ]
    if off:
        # The script holds each to the bound itself (`onnx_own_layout.held`); an answer that
        # says otherwise is not taken on its word.
        _add(
            result.checks,
            events,
            Check.failed(
                PARTS_CHECK,
                f"the parts' agreement with the checkpoint is not within {PARITY_TOLERANCE:g} of "
                f"the largest value: {', '.join(off)}",
                observed=gaps,
            ),
        )
        return False
    rows = got.get("tokens_per_picture")
    if rows != layout.tokens_per_picture:
        _add(
            result.checks,
            events,
            Check.failed(
                PARTS_CHECK,
                f"{VISION_GRAPH} gives {rows!r} rows for a picture, where {layout.family} is "
                f"trained at {layout.tokens_per_picture}",
            ),
        )
        return False
    facts = {k: got.get(k) for k in BATCH_FACTS}
    problem = attention_problem(got) or batch_problem(got, layout)
    if problem is not None:
        _add(
            result.checks,
            events,
            Check.failed(PARTS_CHECK, problem, observed={**gaps, **facts}),
        )
        return False
    frames = facts["max_frames"]
    # A measurement, not a cap (`onnx_own_layout.max_frames_run`); the peak is the script's
    # whole process, the checkpoint's load included.
    after, before = (
        facts["vision_peak_rss_mb_at_max_frames"],
        facts["peak_rss_mb_before_max_frames"],
    )
    peak = (
        f"the script's peak RSS {after} MiB after that run and {before} MiB before it"
        if after is not None and before is not None
        else "the script's peak RSS could not be read on this platform"
    )
    at_frames = (
        f"; {frames} pictures in one batch, as a video's frames are sent, gave "
        f"{facts['vision_rows_at_max_frames']} rows, {peak}"
        if frames is not None
        else ""
    )
    _add(
        result.checks,
        events,
        Check.passed(
            PARTS_CHECK,
            f"{VISION_GRAPH} (fp32 at every recipe) gives {rows} rows for a picture, at most "
            f"{got['wrapper_vs_transformers']:.2g} of their largest value from transformers' "
            f"get_image_features and {got['graph_vs_wrapper']:.2g} from the module it was "
            "exported from, on one random picture, and two pictures in one batch give each "
            f"one's rows alone, in order, to {got['batch_vs_alone']:.2g}; it is exported for up "
            f"to {facts['vision_batch']} pictures in one run, its attention "
            f"{got['vision_attention']['nodes']} {VISION_ATTENTION_OP} nodes{at_frames}; the "
            "text decoder saved "
            f"for the builder gives logits {got['text_decoder_vs_checkpoint']:.2g} of their "
            "largest from the checkpoint's on one prompt",
            observed={**gaps, **facts, "vision_attention": got["vision_attention"]},
        ),
    )
    return True


def _env_failed(result: OnnxExportResult, events: EventStream, detail: str) -> OnnxExportResult:
    _add(result.checks, events, Check.unchecked(ENV_CHECK, detail))
    result.not_attempted = tuple(result.request.recipes)
    result.limitations.append(f"nothing was built: {detail}")
    events.stage_finished(result.outcome.value, attempted=0)
    return result


class _RecipeStopped(Exception):
    """One recipe's build stopped; its check is already recorded."""


@dataclass(frozen=True)
class _Staging:
    root: Path

    @property
    def out(self) -> Path:
        return self.root / "out"

    @property
    def cache(self) -> Path:
        return self.root / "cache"


def _needles(
    request: OnnxExportRequest, staging: _Staging, result: OnnxExportResult | None = None
) -> list[bytes]:
    """Every local path this run knows of, in the forms `local_paths` gives."""
    recorded = models.recorded_identity(request.model)
    return local_paths(
        request.model,
        staging.root,
        request.output_dir,
        request.base_model if is_local_path(request.base_model) else None,
        recorded if is_local_path(recorded) else None,
        *(result.calibration_paths if result is not None else ()),
    )


def _build_one(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    export: OnnxExport,
    events: EventStream,
    parts: Path | None = None,
) -> None:
    """Build, probe, scrub and publish one recipe. Every outcome is a check on `export`.
    `parts` is what `_own_parts` wrote, for a family in litetune's own layout."""
    recipe = export.variant
    staging = _Staging(request.output_dir / f".{recipe}.partial-{os.getpid()}")
    try:
        staging.root.mkdir()
    except OSError as exc:
        _add(
            export.checks,
            events,
            Check.unchecked(
                BUILD_CHECK.format(recipe=recipe), f"the staging folder could not be made: {exc}"
            ),
        )
        return
    try:
        if export.recipe == TUNED_RECIPE and result.tuned_file is None:
            _stop(
                export.checks,
                events,
                Check.unchecked(
                    BUILD_CHECK.format(recipe=recipe),
                    int4_tune.tuned_limitation(result.tuned_reason or "no tuned weights"),
                ),
            )
        exporter = exporter_for(result.family)
        template: str | None = None
        if isinstance(exporter, MobiusPath):
            _build_mobius(request, export, events, staging)
            _graph_names(request, export, events, staging)
            template = _mobius_folder(request, result, export, events, staging, exporter)
            if onnx_mobius.quantized_bits(export.recipe) is not None:
                _quantize(request, export, events, staging)
        else:
            _build(request, export, events, staging, result.family, parts)
            if parts is not None:
                _own_folder(request, export, events, staging, result.family, parts)
            _picture_folder(export, events, staging, result.family)
        if export.recipe == TUNED_RECIPE:
            _write_tuned(request, result, export, events, staging)
        _webgpu_accumulation(export, events, staging)
        scrubbed = _scrub(export, events, staging)
        _rewrite_tokenizer(export, events, staging, result.family)
        _unwrap_decoder(export, events, staging)
        _close_thinking(request, export, events, staging)
        _write_template(export, events, staging, result.family)
        probe = _probe(request, export, events, staging, result.tool_path, template)
        if isinstance(exporter, MobiusPath):
            probe["media"] = _media(request, export, events, staging, exporter, template)
        needles = _needles(request, staging, result)
        files = _checked_files(export, events, staging, scrubbed, needles)
        report = _folder_report(request, result, export, staging, files, scrubbed, probe, needles)
        _publish(request, export, events, staging, files, report, needles)
    except _RecipeStopped:
        pass
    except Exception as exc:  # noqa: BLE001 -- one recipe's fault must not lose the others'
        logger.exception("building %s stopped", recipe)
        _add(
            export.checks,
            events,
            Check.unchecked(
                FOLDER_CHECK.format(recipe=recipe),
                f"{type(exc).__name__}: {exc}; nothing published",
            ),
        )
    finally:
        _remove_staging(result, staging)


def student_table(family: str | None) -> str:
    """How the tuning's student reads `family`'s token table on ONNX: as the folder stores the
    table the decoder's input is computed from.

    - "head": the builder's decoder, where a tied table reads the output projection's 8 bits
      (`int4_onnx.head8`), and an untied one stays float (`int4_tune`);
    - "float": the builder's decoder takes `inputs_embeds` (`exclude_embeds=true`) from an
      embeddings graph whose table is float -- the builder's own for LFM2.5-VL, which it never
      quantizes (onnxruntime-genai 0.20.0 builders/lfm2_vl.py `LFM2VLModel`), litetune's for
      SmolVLM2 and InternVL3 (`onnx_own_layout.embeddings`);
    - `int4_onnx.TABLE_8BIT_BLOCKS`: mobius' embedding graph (Gemma 4, Bolt), whose Gather of the
      token table `onnx_mobius.gather_8bit` makes 8-bit GatherBlockQuantized, symmetric, in blocks
      of 32, the embedding scale multiplied after it (mobius models/gemma4.py
      `Gemma4ScaledWordEmbedding`)."""
    if isinstance(exporter_for(family), MobiusPath):
        return int4_onnx.TABLE_8BIT_BLOCKS
    if "exclude_embeds=true" in FAMILY_OPTIONS.get(family or "", ()):
        return "float"
    return "head"


def _tuned_int4(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    events: EventStream,
    record: Mapping[str, Any] | None,
    work: Path,
) -> str | None:
    """GPTQ on the ONNX grid and its tuning, once for every provider's `int4-tuned` folder.
    Returns why the run is refused (no GPU to tune on, asked before GPTQ runs), or None; a
    tuning that made no file leaves `result.tuned_reason` and the folders unbuilt."""
    from litetune import devices

    env = request.tuning_env
    try:
        setting = devices.device_setting(os.environ)
    except devices.DeviceSettingError as exc:
        return str(exc)
    problem = int4_tune.probe(env, request.model, work / "probe", device_setting=setting)
    if problem:
        return problem
    _add(
        result.checks, events, Check.passed(int4_tune.CHECK_NAME, "the export environment has one")
    )
    source = int4_gptq.calibration_source(request.model, None, general=True)
    if source.origin == int4_gptq.GENERAL_TEXT:
        built, said = general_text.ensure(events=events, provision=request.auto_provision)
        if built is None:
            # The way out names the cache file: a report that quotes it leaves it out (`_needles`).
            said = general_text.for_onnx(said)
            result.calibration_paths = [general_text.rows_path()]
            result.tuned_reason = said
            result.limitations.append(int4_tune.tuned_limitation(said))
            return None
    # Where the rows are is this machine's, and so is every path the records beside the
    # checkpoint name (a reason quotes them): a report that names one leaves it out (`_needles`).
    result.calibration_paths = [
        *([source.path] if source.path is not None else []),
        *int4_gptq.recorded_paths(request.model),
    ]
    rendering = int4_gptq.rendering_of(
        request.model, (record or {}).get("prompt_mode"), request.base_model
    )
    gptq = int4_gptq.run_gptq(
        env,
        request.model,
        source,
        work / "gptq",
        rendering=rendering,
        untie_head=False,
        timeout=request.tune_timeout_s,
        events=events,
        grid=int4_gptq.ONNX_GRID,
        dense=_dense(result.family),
        base_model=request.base_model,
        store=int4_resume.Store(request.output_dir),
    )
    result.int4_steps.append(gptq)
    if not gptq.gptq:
        result.tuned_reason = f"GPTQ did not run: {gptq.reason}"
        result.limitations.append(int4_tune.tuned_limitation(result.tuned_reason))
        return None
    # The exporter's 8-bit output projection, computed in the build environment, where its
    # quantizer is (the tuning's may not have onnxruntime: `envs.EXPORT_VISION`), as that exporter
    # quantizes it, with zero points (k_quant, for the builder and mobius alike). The student
    # reads it as stored, and its token table as the folder stores that (`student_table`); the
    # write step holds the CPU folder's projection to it.
    table = student_table(result.family)
    head8, said = int4_onnx.head8(
        request.build_env,
        request.model,
        work / "head8",
        symmetric=table == int4_onnx.TABLE_8BIT_BLOCKS,
        table_reads_head=table == "head",
        table=table if table == int4_onnx.TABLE_8BIT_BLOCKS else None,
        auto_model=int4_gptq.loader_fields(request.model, request.base_model).get("auto_model"),
        timeout=request.tune_timeout_s,
    )
    if head8 is None:
        result.tuned_reason = said
        result.limitations.append(int4_tune.tuned_limitation(said))
        return None
    tuned = int4_tune.run_tune(
        env,
        request.model,
        gptq,
        work / "gptq" / int4_tune.WORK_NAME,
        rendering=rendering,
        device_setting=setting,
        timeout=request.tune_timeout_s,
        events=events,
        target=int4_gptq.ONNX_GRID,
        base_model=request.base_model,
        store=int4_resume.Store(request.output_dir),
        head8=head8,
    )
    result.int4_steps.append(tuned)
    result.tuning = (tuned.report or {}).get("tuning")
    if not tuned.gptq or tuned.checkpoint is None:
        result.tuned_reason = tuned.reason or "the tuning made no file"
        result.limitations.append(int4_tune.tuned_limitation(result.tuned_reason))
        return None
    result.tuned_file = tuned.checkpoint / int4_tune.TUNED_ONNX_NAME
    return None


def _dense(family: str | None) -> tuple[str, ...]:
    """The modules `family`'s exporter keeps in float, which GPTQ leaves off its grid."""
    exporter = exporter_for(family)
    if isinstance(exporter, MobiusPath):
        return exporter.dense
    return FAMILY_DENSE.get(family or "", ())


def _write_tuned(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    export: OnnxExport,
    events: EventStream,
    staging: _Staging,
) -> None:
    """The tuned weights written into the folder the builder made as `int4` (`int4_onnx`)."""
    assert result.tuned_file is not None
    name = int4_onnx.WRITE_CHECK.format(variant=export.variant)
    # The decoder genai_config.json names: the folder itself for the builder's, a folder of its
    # own for mobius' (`decoder/model.onnx`), which the writer takes as its folder.
    try:
        decoder = onnx_mobius.graph_file(staging.out, "decoder") or "model.onnx"
    except (OSError, ValueError) as exc:
        _stop(export.checks, events, Check.failed(name, f"{GENAI_CONFIG} could not be read: {exc}"))
    graph = PurePosixPath(decoder)
    if graph.name != "model.onnx" or ".." in graph.parts or graph.is_absolute():
        _stop(
            export.checks,
            events,
            Check.failed(name, f"{GENAI_CONFIG} names the decoder {decoder}, not a model.onnx"),
        )
    written = int4_onnx.write_tuned(
        request.build_env,
        staging.out.joinpath(*graph.parent.parts),
        result.tuned_file,
        staging.root / "write",
        request.timeout_s,
        # The student computes as the CPU provider does, on the CPU folder's head; the CUDA and
        # WebGPU folders store their head in float16 scales of their own, which it does not model.
        head_digest=(
            ((result.tuning or {}).get("student_head") or {}).get("digest")
            if export.execution_provider == "cpu"
            else None
        ),
        table_reads_head=(result.tuning or {}).get("student_table")
        == "the output projection's 8 bits, which it reads",
    )
    if not written.passed:
        _stop(
            export.checks,
            events,
            Check.failed(name, written.detail)
            if written.ran
            else Check.unchecked(name, f"the tuned weights were not written: {written.detail}"),
        )
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            written.detail
            + "".join(int4_gptq.reused_said(step) for step in result.int4_steps[:1])
            + int4_tune.tuning_said({"tuning": result.tuning})
            + (
                ""
                if export.execution_provider == "cpu"
                else f"; that KL is the CPU provider's arithmetic (its int8 inputs in blocks), "
                f"which {export.execution_provider} does not compute"
            ),
        ),
    )


def _remove_staging(result: OnnxExportResult, staging: _Staging) -> None:
    if not staging.root.exists():
        return
    try:
        shutil.rmtree(staging.root)
    except OSError as exc:
        logger.exception("the staging folder %s was not removed", staging.root)
        result.limitations.append(f"the staging folder {staging.root} was not removed: {exc}")


def builder_argv(
    model: PurePath,
    out: PurePath,
    cache: PurePath,
    provider: str,
    recipe: str,
    family: str | None = None,
) -> list[str]:
    """The builder's command line inside the environment."""
    return [
        *builder_launcher(family),
        "-i",
        str(model),
        "-o",
        str(out),
        "-p",
        RECIPES[recipe],
        "-e",
        provider,
        "-c",
        str(cache),
        *builder_options(recipe, family),
    ]


def recorded_argv(provider: str, recipe: str, family: str | None = None) -> list[str]:
    """`builder_argv` as the report records it: no local path, and the same text on every system.
    For a family mobius builds, `onnx_mobius.mobius_argv` so recorded."""
    if isinstance(exporter_for(family), MobiusPath):
        return onnx_mobius.mobius_argv(
            PurePosixPath("<checkpoint>"),
            PurePosixPath("<output>", variant_name(provider, recipe)),
            provider,
            recipe,
        )
    return builder_argv(
        PurePosixPath("<checkpoint>"),
        PurePosixPath("<output>", variant_name(provider, recipe)),
        PurePosixPath("<cache>"),
        provider,
        recipe,
        family,
    )


def exporter_record(provider: str, recipe: str, family: str | None) -> dict[str, Any]:
    """What a folder's report records of the export that wrote it, under `builder`."""
    record: dict[str, Any] = {
        "argv": recorded_argv(provider, recipe, family),
        "precision": RECIPES[recipe],
        "execution_provider": provider,
        "options": list(builder_options(recipe, family)),
    }
    if isinstance(exporter_for(family), MobiusPath):
        record.update(
            {
                "exporter": "mobius",
                "commit": onnx_mobius.MOBIUS_COMMIT,
                "options": [],
                "dtype": onnx_mobius.mobius_dtype(provider, recipe),
                "quantized_bits": onnx_mobius.quantized_bits(recipe),
            }
        )
    return record


def _stop(checks: CheckSet, events: EventStream, check: Check) -> NoReturn:
    _add(checks, events, check)
    raise _RecipeStopped(check.name)


def _build(
    request: OnnxExportRequest,
    export: OnnxExport,
    events: EventStream,
    staging: _Staging,
    family: str | None = None,
    parts: Path | None = None,
) -> None:
    name = BUILD_CHECK.format(recipe=export.variant)
    argv = builder_argv(
        (parts / TEXT_DIR) if parts is not None else Path(request.model).absolute(),
        staging.out,
        staging.cache,
        export.execution_provider,
        export.recipe,
        export.family,
    )
    events.note(
        f"building {export.variant} with onnxruntime-genai's builder",
        recipe=export.recipe,
        execution_provider=export.execution_provider,
    )
    try:
        proc = request.build_env.run(argv, timeout=request.timeout_s, env={"HF_HUB_OFFLINE": "1"})
    except subprocess.TimeoutExpired:
        _stop(
            export.checks, events, Check.unchecked(name, f"no result within {request.timeout_s}s")
        )
    except OSError as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the builder could not be started: {type(exc).__name__}: {exc}"),
        )
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"{reading.describe('the builder')}: {said}"),
        )
    if proc.returncode != 0:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the builder exited {proc.returncode}: {said}"),
        )
    missing = [n for n in (GENAI_CONFIG, "model.onnx") if not (staging.out / n).is_file()]
    if missing:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the builder exited 0 and wrote no {', '.join(missing)}"),
        )
    written = provider_of(staging.out)
    if written != export.execution_provider:
        # The runtime opens the session where genai_config.json says, so a folder that names
        # another provider than the one asked for would be published under the wrong name.
        _stop(
            export.checks,
            events,
            Check.failed(
                name,
                f"the builder was asked for -e {export.execution_provider} and its "
                f"{GENAI_CONFIG} opens the session on {written or _sessions_said(staging.out)}",
            ),
        )
    options = " ".join(builder_options(export.recipe, export.family))
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            f"-p {RECIPES[export.recipe]} -e {export.execution_provider}"
            + (f" {options}" if options else ""),
        ),
    )


def _build_mobius(
    request: OnnxExportRequest, export: OnnxExport, events: EventStream, staging: _Staging
) -> None:
    """mobius' export of one variant into `staging.out` (`onnx_mobius.mobius_argv`), as `_build`
    runs the builder."""
    name = BUILD_CHECK.format(recipe=export.variant)
    argv = onnx_mobius.mobius_argv(
        Path(request.model).absolute(), staging.out, export.execution_provider, export.recipe
    )
    dtype = onnx_mobius.mobius_dtype(export.execution_provider, export.recipe)
    events.note(
        f"building {export.variant} with mobius from {dtype}",
        recipe=export.recipe,
        execution_provider=export.execution_provider,
    )
    try:
        proc = request.build_env.run(argv, timeout=request.timeout_s, env={"HF_HUB_OFFLINE": "1"})
    except subprocess.TimeoutExpired:
        _stop(
            export.checks, events, Check.unchecked(name, f"no result within {request.timeout_s}s")
        )
    except OSError as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"mobius could not be started: {type(exc).__name__}: {exc}"),
        )
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _stop(export.checks, events, Check.unchecked(name, f"{reading.describe('mobius')}: {said}"))
    if proc.returncode != 0:
        _stop(export.checks, events, Check.failed(name, f"mobius exited {proc.returncode}: {said}"))
    if not (staging.out / GENAI_CONFIG).is_file():
        _stop(
            export.checks,
            events,
            Check.failed(name, f"mobius exited 0 and wrote no {GENAI_CONFIG}"),
        )
    written = provider_of(staging.out)
    if written != export.execution_provider:
        _stop(
            export.checks,
            events,
            Check.failed(
                name,
                f"mobius was asked for --ep {export.execution_provider} and its {GENAI_CONFIG} "
                f"opens the session on {written or _sessions_said(staging.out)}",
            ),
        )
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            f"mobius {onnx_mobius.MOBIUS_COMMIT[:8]} --dtype {dtype} --ep "
            f"{export.execution_provider}",
        ),
    )


def _graph_names(
    request: OnnxExportRequest, export: OnnxExport, events: EventStream, staging: _Staging
) -> None:
    """mobius' graphs named without the checkpoint's path (`onnx_mobius.GRAPH_NAMES_SOURCE`)."""
    name = GRAPH_NAMES_CHECK.format(recipe=export.variant)
    script = staging.root / GRAPH_NAMES_SCRIPT_NAME
    spec_path, answer = staging.root / "graph_names_spec.json", staging.root / "graph_names.json"
    try:
        spec = onnx_mobius.graph_names_spec(
            staging.out,
            str(Path(request.model).absolute()),
            shareable_name(request.model),
            answer,
        )
        script.write_text(onnx_mobius.GRAPH_NAMES_SOURCE, encoding="utf-8")
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
    except (OSError, ValueError) as exc:
        _stop(export.checks, events, Check.unchecked(name, f"the step could not be set up: {exc}"))
    try:
        proc = request.build_env.run(
            ["python", str(script), str(spec_path)], timeout=PROBE_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        _stop(export.checks, events, Check.unchecked(name, f"no result within {PROBE_TIMEOUT_S}s"))
    except OSError as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the step could not be started: {type(exc).__name__}: {exc}"),
        )
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive or proc.returncode != 0:
        _stop(
            export.checks, events, Check.unchecked(name, f"{reading.describe('the step')}: {said}")
        )
    try:
        got = json.loads(answer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the step exited 0 with no readable answer ({exc}): {said}"),
        )
    problem = onnx_mobius.graph_names_problem(got, spec)
    if problem is not None:
        _stop(export.checks, events, Check.failed(name, problem))
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            "mobius names each graph after the checkpoint's path; renamed "
            + ", ".join(f"{g} {n!r}" for g, n in got["names"].items()),
        ),
    )


def _mobius_folder(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    export: OnnxExport,
    events: EventStream,
    staging: _Staging,
    exporter: MobiusPath,
) -> str | None:
    """mobius' folder held to what the checkpoint takes and edited as `onnx_mobius` says: its
    genai_config.json, its processors against the trained budget and the checkpoint's
    feature extraction, and its chat template. Returns the template `tune` trained with, which
    the probe renders with; None for a checkpoint trained on text, whose folder keeps the
    checkpoint's own template as mobius copied it."""
    name = MOBIUS_CHECK.format(recipe=export.variant)
    out = staging.out
    try:
        problem = onnx_mobius.folder_problem(out, exporter.takes_audio)
        if problem is None:
            problem = onnx_mobius.image_processor_problem(out, exporter.spec)
        if problem is None and exporter.takes_audio:
            problem = onnx_mobius.audio_processor_problem(out, Path(request.model))
        if problem is not None:
            _stop(export.checks, events, Check.failed(name, problem))
        edits = onnx_mobius.edit_genai_config(out, exporter.takes_audio)
        trained = trained_template(request.model, request.base_model)
        if trained is not None:
            written = onnx_mobius.folder_template(trained, exporter)
            (out / CHAT_TEMPLATE).write_text(written, encoding="utf-8", newline="")
            if (out / CHAT_TEMPLATE).read_bytes().decode("utf-8") != written:
                raise ValueError(f"{CHAT_TEMPLATE} did not read back as written")
    except (OSError, ValueError, KeyError, TypeError) as exc:  # llm_images.ImageRowError too
        _stop(
            export.checks,
            events,
            Check.failed(name, f"mobius' folder could not be read or edited: {exc}"),
        )
    takes = "text, pictures and audio clips" if exporter.takes_audio else "text and pictures"
    template_said = (
        f"{CHAT_TEMPLATE} is the bundle template `tune` trained with, its image part written "
        f"{exporter.folder_image_part[1]!r} so that the runtime's own wrap rebuilds the trained "
        f"{exporter.folder_image_part[0]!r}"
        if trained is not None
        else f"{CHAT_TEMPLATE} is the checkpoint's own, as mobius copied it"
    )
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            f"typed {onnx_mobius.GENAI_TYPE}, taking {takes} as the checkpoint does; "
            f"{onnx_mobius.IMAGE_PROCESSOR} gives a picture at most {exporter.spec.vision_tokens} "
            "soft tokens"
            + (
                f", {onnx_mobius.AUDIO_PROCESSOR} computes the checkpoint's log-mel features"
                if exporter.takes_audio
                else ""
            )
            + f"; {GENAI_CONFIG}: "
            + ", ".join(f"{k} {json.dumps(v)}" for k, v in edits.items())
            + f"; {template_said}",
            observed={"edits": edits},
        ),
    )
    return trained


def _quantize(
    request: OnnxExportRequest, export: OnnxExport, events: EventStream, staging: _Staging
) -> None:
    """The decoder and embedding graphs of mobius' float folder quantized for the recipe
    (`onnx_mobius.QUANTIZE_SOURCE`), and the files read back (`onnx_mobius.quant_problem`)."""
    name = QUANT_CHECK.format(recipe=export.variant)
    bits = onnx_mobius.quantized_bits(export.recipe)
    assert bits is not None
    script, spec_path = staging.root / QUANTIZE_SCRIPT_NAME, staging.root / "quantize_spec.json"
    answer = staging.root / "quantize_answer.json"
    try:
        vocab = onnx_mobius.read_config(staging.out)["model"].get("vocab_size")
        if not isinstance(vocab, int) or isinstance(vocab, bool):
            raise ValueError(f"{GENAI_CONFIG} names no vocab_size")
        script.write_text(onnx_mobius.QUANTIZE_SOURCE, encoding="utf-8")
        spec = onnx_mobius.quantize_spec(
            staging.out, export.execution_provider, export.recipe, vocab, answer
        )
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
    except (OSError, ValueError) as exc:
        _stop(export.checks, events, Check.unchecked(name, f"the step could not be set up: {exc}"))
    events.note(f"quantizing {export.variant} at {bits} bits", recipe=export.recipe)
    try:
        proc = request.build_env.run(
            ["python", str(script), str(spec_path)], timeout=request.timeout_s
        )
    except subprocess.TimeoutExpired:
        _stop(
            export.checks, events, Check.unchecked(name, f"no result within {request.timeout_s}s")
        )
    except OSError as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the step could not be started: {type(exc).__name__}: {exc}"),
        )
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _stop(
            export.checks, events, Check.unchecked(name, f"{reading.describe('the step')}: {said}")
        )
    try:
        got = json.loads(answer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(
                name, f"the step exited {proc.returncode} with no answer ({exc}): {said}"
            ),
        )
    if not isinstance(got, dict) or got.get("ok") is not True:
        reason = got.get("reason") if isinstance(got, dict) else got
        _stop(export.checks, events, Check.failed(name, f"not quantized: {str(reason)[-600:]}"))
    problem = onnx_mobius.quant_problem(got, bits)
    if problem is not None:
        _stop(export.checks, events, Check.failed(name, problem, observed=got.get("graphs")))
    _add(
        export.checks,
        events,
        Check.passed(name, onnx_mobius.quant_said(got, bits), observed=got.get("graphs")),
    )


def _media(
    request: OnnxExportRequest,
    export: OnnxExport,
    events: EventStream,
    staging: _Staging,
    exporter: MobiusPath,
    template: str | None,
) -> dict[str, Any]:
    """The folder's multimodal processor against transformers' on one picture and, for a
    checkpoint that takes them, one audio clip (`onnx_mobius.MEDIA_SOURCE`): the picture's ids
    must be the trained ones, the clip's the trained ones with the runtime's wrap."""
    name = MEDIA_CHECK.format(recipe=export.variant)
    script = staging.root / MEDIA_SCRIPT_NAME
    spec_path, answer = staging.root / "media_spec.json", staging.root / "media_answer.json"
    script.write_text(onnx_mobius.media_script(CPU_CONFIG_SOURCE), encoding="utf-8")
    spec = onnx_mobius.media_spec(
        staging.out,
        Path(request.model).absolute(),
        exporter,
        template,
        answer,
        staging.root / "media",
    )
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    try:
        proc = request.build_env.run(
            ["python", str(script), str(spec_path)],
            timeout=PROBE_TIMEOUT_S,
            env={"HF_HUB_OFFLINE": "1"},
        )
    except subprocess.TimeoutExpired:
        _stop(export.checks, events, Check.unchecked(name, f"no result within {PROBE_TIMEOUT_S}s"))
    except OSError as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the check could not be started: {type(exc).__name__}: {exc}"),
        )
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive or proc.returncode != 0:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"{reading.describe('the check')}: {said}"),
        )
    try:
        got = json.loads(answer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the check exited 0 with no readable answer ({exc}): {said}"),
        )
    problem, about_folder = onnx_mobius.media_problem(got, exporter.takes_audio)
    if problem is not None:
        _stop(
            export.checks,
            events,
            Check.failed(name, problem) if about_folder else Check.unchecked(name, problem),
        )
    wrap = exporter.runtime_wrap.get("audio")
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            "onnxruntime-genai's processor gave one synthetic picture's prompt the ids "
            "transformers' processor gives the trained rendering, each run of soft tokens taken "
            "as one"
            + (
                f", and one synthetic audio clip's the trained ones with the runtime's "
                f"{json.dumps(wrap[0])} on each side of the clip"
                if exporter.takes_audio and wrap is not None
                else ""
            ),
        ),
    )
    return {k: {"tokens": got[k]["og_tokens"]} for k in ("picture", "audio") if k in got}


def _own_folder(
    request: OnnxExportRequest,
    export: OnnxExport,
    events: EventStream,
    staging: _Staging,
    family: str | None,
    parts: Path,
) -> None:
    """The builder's decoder folder made one in litetune's own layout: the embeddings graph at
    the decoder's dtype, the vision graph, the processor, the renamed tokens and the folder's
    template (`onnx_own_layout.finish_folder`)."""
    layout = layout_for(family)
    assert layout is not None
    name = PICTURE_CHECK.format(recipe=export.variant)
    meta = json.loads((parts / PARTS_META).read_text(encoding="utf-8"))
    spec = {
        "mode": "embeddings",
        "decoder": str(staging.out / "model.onnx"),
        "weight": str(parts / EMBED_WEIGHT),
        "out": str(staging.out / EMBEDDINGS_GRAPH),
        "image_token_id": meta["image_token_id"],
    }
    got, said = _run_parts_script(request, staging.root, spec, "embeddings")
    if got is None:
        _stop(export.checks, events, Check.unchecked(name, f"{EMBEDDINGS_GRAPH}: {said}"))
    if got.get("ok") is not True:
        _stop(
            export.checks,
            events,
            Check.failed(
                name, f"{EMBEDDINGS_GRAPH} was not written: {str(got.get('reason'))[-600:]}"
            ),
        )
    try:
        shutil.copyfile(parts / VISION_GRAPH, staging.out / VISION_GRAPH)
        finish_folder(staging.out, layout)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the folder could not be laid out for pictures: {exc}"),
        )


def _scrub(export: OnnxExport, events: EventStream, staging: _Staging) -> dict[str, list[str]]:
    try:
        return scrub_vocab_file(staging.out)
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.failed(
                FOLDER_CHECK.format(recipe=export.variant),
                f"the builder's {TOKENIZER_CONFIG} could not be read: {exc}",
            ),
        )


def _rewrite_tokenizer(
    export: OnnxExport, events: EventStream, staging: _Staging, family: str | None
) -> None:
    """For MiniCPM5, the folder's tokenizer.json with its second Split pattern rewritten
    (`rewritten_pre_tokenizer`). A pre-tokenizer that is not the one measured stops the recipe:
    onnxruntime-genai would not load it, and nothing here has measured another rewrite."""
    if family not in TOKENIZER_REWRITE_FAMILIES:
        return
    name = TOKENIZER_CHECK.format(recipe=export.variant)
    path = staging.out / TOKENIZER_JSON
    try:
        data = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"its {TOKENIZER_JSON} could not be read: {exc}"),
        )
    rewritten = rewritten_pre_tokenizer(data)
    if rewritten is None:
        _stop(
            export.checks,
            events,
            Check.failed(
                name,
                f"its {TOKENIZER_JSON} does not pre-tokenize as openbmb/MiniCPM5-1B's does, the "
                "one whose rewrite for onnxruntime-extensions was measured; nothing was published",
            ),
        )
    path.write_text(
        json.dumps(rewritten, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline=""
    )
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            f"{TOKENIZER_JSON}'s second Split pattern written with `{MINICPM5_DIGITS}` where it "
            "had `\\p{N}+`, which onnxruntime-extensions cannot compile; after the first step, "
            "which isolates runs of one to three digits, the two split every text alike",
        ),
    )


def _unwrap_decoder(export: OnnxExport, events: EventStream, staging: _Staging) -> None:
    """The folder's tokenizer.json with a Sequence of one ByteLevel written as that ByteLevel
    (`unwrapped_decoder`), for any family whose file has that shape; a folder with no
    tokenizer.json, or another decoder, is left as it is."""
    path = staging.out / TOKENIZER_JSON
    if not path.is_file():
        return
    name = DECODER_CHECK.format(recipe=export.variant)
    try:
        data = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"its {TOKENIZER_JSON} could not be read: {exc}"),
        )
    unwrapped = unwrapped_decoder(data)
    if unwrapped is None:
        return
    path.write_text(
        json.dumps(unwrapped, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline=""
    )
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            f"{TOKENIZER_JSON}'s decoder, a Sequence of one ByteLevel, written as that "
            "ByteLevel: it decodes alike, and llguidance, which constrains replies in "
            "onnxruntime-genai, reads ByteLevel only at the top level",
        ),
    )


def has_tool_path(identity: str | None) -> bool:
    """Whether litetune serves the checkpoint named `identity` through a tool path: its rule
    names a wire format and the template it was measured with (`models.wire_format_for`)."""
    return identity is not None and models.wire_format_for(identity).name is not None


def _write_template(
    export: OnnxExport, events: EventStream, staging: _Staging, family: str | None
) -> None:
    """The folder's chat template as `onnx_templates.folder_template` writes it for `family`;
    any other family's is left as the builder (or `_close_thinking`) wrote it. The probe then
    renders it against the checkpoint's own through transformers."""
    path = staging.out / CHAT_TEMPLATE
    name = ENGINE_TEMPLATE_CHECK.format(recipe=export.variant)
    if not path.is_file():
        if family in onnx_templates.PRELUDES or family in (
            onnx_templates.REWRITES_IN | onnx_templates.REWRITES_DICTSORT
        ):
            _stop(
                export.checks,
                events,
                Check.failed(name, f"the builder wrote no {CHAT_TEMPLATE} for convert to write"),
            )
        return
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"its {CHAT_TEMPLATE} could not be read: {exc}"),
        )
    try:
        written = onnx_templates.folder_template(family, text)
    except onnx_templates.UnwrittenTest as exc:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"its {CHAT_TEMPLATE} holds {exc}"),
        )
    if written is None:
        return
    path.write_text(written[0], encoding="utf-8", newline="")
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            f"{CHAT_TEMPLATE} written for onnxruntime-extensions' template engine: "
            + "; ".join(written[1]),
        ),
    )


def _close_thinking(
    request: OnnxExportRequest, export: OnnxExport, events: EventStream, staging: _Staging
) -> None:
    """For a checkpoint trained with thinking off, the folder's chat template as
    `thinking_off_template` writes it, where the builder copied the 4B's. Any other template is
    left as the builder wrote it; the probe then says whether it renders as training did."""
    if models.trained_thinking(request.model, request.base_model) is not False:
        return
    name = TEMPLATE_CHECK.format(recipe=export.variant)
    path = staging.out / CHAT_TEMPLATE
    try:
        # Bytes, decoded strictly: read_text would turn CRLF into LF before the sha256 check.
        text = path.read_bytes().decode("utf-8") if path.is_file() else None
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"its {CHAT_TEMPLATE} could not be read: {exc}"),
        )
    closed = thinking_off_template(text) if text is not None else None
    if closed is None:
        return
    path.write_text(closed, encoding="utf-8", newline="")
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            f"{CHAT_TEMPLATE} was Qwen 3.5's 4B template, which opens a think block when "
            "enable_thinking is unset, and the checkpoint was trained with thinking off: "
            "written with that block closed by default, Qwen/Qwen3.5-0.8B's template byte for "
            f"byte (sha256 {QWEN35_SMALL_TEMPLATE_SHA256[:12]})",
        ),
    )


# -- a folder that takes a picture -----------------------------------------------------------------

PROCESSOR_CONFIG: Final = "processor_config.json"
PICTURE_GRAPHS: Final = ("vision.onnx", "embeddings.onnx")
# The size a family's picture is resized to, straight, as `tune` and the LiteRT bundle give it
# (`llm_images.LFM25_VL_450M`'s `image_tensor_height`/`width`).
PICTURE_SIZES: Final[Mapping[str, tuple[int, int]]] = MappingProxyType(
    {"lfm2.5-vl": (512, 512), "smolvlm2": (512, 512), "internvl3": (448, 448)}
)
# The builder writes the checkpoint's processor as onnxruntime-extensions' `Resize` with
# `smart_resize` 1 (builders/lfm2_vl.py:568-603), which keeps a picture's aspect and snaps it to
# the patch grid; with 0 it resizes to `height` x `width` (onnxruntime-extensions 172c72d,
# shared/api/image_transforms.hpp:178-192, read 2026-12-23). An 800 x 400 picture took 242
# image tokens as built and 256 with 0, and with 0 its pixels, sent as a PNG, matched the trained
# processor's to 1.2e-7 (onnxruntime-genai 0.20.0, the lora_project tree's
# measurements/2026-12-23-vlm-tune-spike/part1b/onnx/resize-and-pixels.log).
STRAIGHT_RESIZE: Final = {"smart_resize": 0}


def picture_size_of(folder: Path) -> tuple[int, int] | None:
    """The size the folder's processor resizes a picture to, straight, or None where it does not
    resize every picture to one size. Raises `OSError`/`ValueError` for a file not readable, or
    not of the shape onnxruntime-extensions reads."""
    data = json.loads((folder / PROCESSOR_CONFIG).read_text(encoding="utf-8"))
    processor = data.get("processor") if isinstance(data, dict) else None
    transforms = processor.get("transforms") if isinstance(processor, dict) else None
    if not isinstance(transforms, list):
        raise ValueError(f"{PROCESSOR_CONFIG} lists no transforms")
    resizes = []
    for step in transforms:
        operation = step.get("operation") if isinstance(step, dict) else None
        if isinstance(operation, dict) and operation.get("type") == "Resize":
            attrs = operation.get("attrs", {})
            if attrs is None:
                attrs = {}
            if not isinstance(attrs, dict):
                raise ValueError(f"{PROCESSOR_CONFIG}'s Resize gives its attrs as {attrs!r:.80}")
            resizes.append(attrs)
    if len(resizes) != 1:
        raise ValueError(f"{PROCESSOR_CONFIG} has {len(resizes)} Resize steps, not one")
    attrs = resizes[0]
    # With `smart_resize` 0 the target is `height` x `width` and `keep_aspect_ratio`'s scale
    # comes to 1 (image_transforms.hpp:184-192 above), so it does not change the size.
    if attrs.get("smart_resize", 0) != 0:
        return None
    height, width = attrs.get("height"), attrs.get("width")
    if not (isinstance(height, int) and isinstance(width, int)):
        raise ValueError(f"{PROCESSOR_CONFIG}'s Resize names no height and width")
    return height, width


def vision_config_problem(folder: Path) -> str | None:
    """Why the folder's genai_config.json does not name a vision model that reads
    `PROCESSOR_CONFIG`, the processor `convert onnx` writes and checks, or None. Raises
    `OSError`/`ValueError` for a file not readable or not an object."""
    config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    model = config.get("model") if isinstance(config, dict) else None
    if not isinstance(model, dict):
        raise ValueError(f"{GENAI_CONFIG} has no model object")
    vision = model.get("vision")
    if not isinstance(vision, dict) or vision.get("config_filename") != PROCESSOR_CONFIG:
        return f"{GENAI_CONFIG} names no vision model reading {PROCESSOR_CONFIG}"
    return None


def resize_straight(folder: Path, size: tuple[int, int]) -> None:
    """Rewrite the folder's processor to resize every picture to `size`, straight."""
    path = folder / PROCESSOR_CONFIG
    data = json.loads(path.read_text(encoding="utf-8"))
    for step in data["processor"]["transforms"]:
        operation = step["operation"]
        if operation.get("type") == "Resize":
            operation.setdefault("attrs", {}).update(
                {"height": size[0], "width": size[1], **STRAIGHT_RESIZE}
            )
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# The precisions whose WebGPU folders get `WEBGPU_FP32_ACCUMULATION` (see there for why).
ACCUMULATED_PRECISIONS: Final = ("fp16", "int8")


def accumulates_in_float32(provider: str, precision: str) -> bool:
    """Whether litetune sets `WEBGPU_FP32_ACCUMULATION` on a folder: a WebGPU fp16 or int8
    folder (`ACCUMULATED_PRECISIONS`)."""
    return provider.lower() == "webgpu" and precision in ACCUMULATED_PRECISIONS


def _sessions(node: Any, path: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Every dict under `node` with a `session_options` -- a model section and the sessions
    nested in it, such as a decoder's `pipeline` list -- with where it is."""
    if isinstance(node, dict):
        if isinstance(node.get("session_options"), dict):
            yield path, node
        for key, value in node.items():
            if key != "session_options":
                yield from _sessions(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for value in node:
            yield from _sessions(value, path)


def add_webgpu_fp32_accumulation(config_path: Path) -> list[str]:
    """Set `WEBGPU_FP32_ACCUMULATION` in every session of the genai_config.json at
    `config_path` that opens on WebGPU, for every path that builds a folder (the builder's,
    mobius', litetune's own layout and Whisper's in `stt_onnx`). The provider's name is matched
    without case, as onnxruntime-genai does (`config.cpp:238-239`), and a value the builder
    wrote is replaced. Returns the sessions edited; raises ValueError when none opens on WebGPU,
    and OSError or ValueError when the file cannot be read."""
    key, value = WEBGPU_FP32_ACCUMULATION
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = config.get("model") if isinstance(config, dict) else None
    if not isinstance(model, dict):
        raise ValueError("it has no model block")
    written = []
    for where, section in _sessions(model, ""):
        for entry in _section_options(section) or []:
            for provider, options in entry.items():
                if provider.lower() == "webgpu" and isinstance(options, dict):
                    options[key] = value
                    written.append(where)
    if not written:
        raise ValueError("no session opens on the webgpu provider")
    config_path.write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")
    return written


def accumulation_detail(written: list[str]) -> str:
    key, value = WEBGPU_FP32_ACCUMULATION
    return (
        f"{key}={value} in the webgpu provider_options of {', '.join(written)}: MatMul adds "
        "up its float16 inputs in float32, not in float16"
    )


def _webgpu_accumulation(export: OnnxExport, events: EventStream, staging: _Staging) -> None:
    """For a WebGPU folder, the builder's, mobius' or litetune's own layout:
    `add_webgpu_fp32_accumulation`, where `accumulates_in_float32`."""
    if not accumulates_in_float32(export.execution_provider, export.recipe):
        return
    name = ACCUMULATION_CHECK.format(recipe=export.variant)
    try:
        written = add_webgpu_fp32_accumulation(staging.out / GENAI_CONFIG)
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"{GENAI_CONFIG} could not be edited: {exc}"),
        )
    _add(export.checks, events, Check.passed(name, accumulation_detail(written)))


def _picture_folder(
    export: OnnxExport, events: EventStream, staging: _Staging, family: str | None
) -> None:
    """For a family that takes a picture: the folder has the graphs and processor the runtime
    reads one with, and its processor gives a picture as `tune` trained on it."""
    size = PICTURE_SIZES.get(family or "")
    if size is None:
        return
    name = PICTURE_CHECK.format(recipe=export.variant)
    missing = [n for n in (*PICTURE_GRAPHS, PROCESSOR_CONFIG) if not (staging.out / n).is_file()]
    if missing:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the builder wrote no {', '.join(missing)}; a picture cannot run"),
        )
    try:
        problem = vision_config_problem(staging.out)
        if problem is not None:
            _stop(export.checks, events, Check.failed(name, problem))
        resize_straight(staging.out, size)
        resized = picture_size_of(staging.out)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the builder's {PROCESSOR_CONFIG} could not be read: {exc}"),
        )
    if resized != size:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"{PROCESSOR_CONFIG} resizes to {resized}, not {size} straight"),
        )
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            f"{', '.join(PICTURE_GRAPHS)} written; {PROCESSOR_CONFIG} resizes every picture to "
            f"{size[0]} x {size[1]}, straight, as tune trained on it",
        ),
    )


def scrub_vocab_file(folder: Path) -> dict[str, list[str]]:
    """Remove `vocab_file` from the folder's tokenizer_config.json. Returns what was removed,
    by file and key name; never the value, which is a local path.

    The folder carries no tokenizer.model for it to name, and onnxruntime-genai reads
    tokenizer.json. Raises `ValueError` for a file that is not a JSON object."""
    path = folder / TOKENIZER_CONFIG
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{TOKENIZER_CONFIG} holds {type(data).__name__}, not an object")
    if "vocab_file" not in data:
        return {}
    del data["vocab_file"]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {TOKENIZER_CONFIG: ["vocab_file"]}


def _checked_files(
    export: OnnxExport,
    events: EventStream,
    staging: _Staging,
    scrubbed: dict[str, list[str]],
    needles: Sequence[bytes],
) -> FolderDigest:
    name = FOLDER_CHECK.format(recipe=export.variant)
    files, leaks = folder_digests(staging.out, needles)
    if leaks:
        # Which file, never which path: the path is what must not travel.
        _stop(
            export.checks,
            events,
            Check.failed(
                name,
                f"{', '.join(sorted(leaks))} name a local path (the checkpoint's, the base "
                "model's, the output folder's or the home folder's); nothing was published",
            ),
        )
    removed = ", ".join(f"{k} from {f}" for f, keys in scrubbed.items() for k in keys)
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            f"{len(files)} files, no local path in any"
            + (f"; removed {removed}" if removed else ""),
        ),
    )
    return files


# -- the probe ------------------------------------------------------------------------------------


class ProbeSpec(TypedDict):
    folder: str
    checkpoint: str
    answer: str
    # What the checkpoint's training handed its chat template (`models.trained_thinking`).
    enable_thinking: bool | None
    # The conversations rendered both ways beside the one message, with their declarations for a
    # family with a tool path (`onnx_templates.probe_cases`).
    conversations: list[dict[str, Any]]
    # The template `tune` trained a picture or audio checkpoint with, which the transformers
    # side renders with in place of the tokenizer's own (`trained_template`).
    template: NotRequired[str]


# Where a probe stopped, and which of those are statements about the folder.
PROBE_PHASES: Final = ("import", "hf_tokenizer", "cpu_twin", "og_load", "og_render", "compare")
FOLDER_PHASES: Final = frozenset({"og_load", "og_render", "compare"})


def _probe(
    request: OnnxExportRequest,
    export: OnnxExport,
    events: EventStream,
    staging: _Staging,
    tools: bool = False,
    template: str | None = None,
) -> dict[str, Any]:
    """Load the folder as an app does, render and encode one message through it, and compare
    that with transformers' rendering of the checkpoint's own tokenizer; then render
    `onnx_templates.probe_cases(tools)` both ways and fail the folder on any difference."""
    name = PROBE_CHECK.format(recipe=export.variant)
    script = staging.root / PROBE_SCRIPT_NAME
    spec_path, answer = staging.root / "probe_spec.json", staging.root / "probe_answer.json"
    script.write_text(_PROBE_SCRIPT, encoding="utf-8")
    spec: ProbeSpec = {
        "folder": str(staging.out),
        "checkpoint": str(Path(request.model).absolute()),
        "answer": str(answer),
        "enable_thinking": models.trained_thinking(request.model, request.base_model),
        "conversations": onnx_templates.probe_cases(tools),
    }
    if template is not None:
        spec["template"] = template
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    try:
        proc = request.build_env.run(
            ["python", str(script), str(spec_path)],
            timeout=PROBE_TIMEOUT_S,
            env={"HF_HUB_OFFLINE": "1"},
        )
    except subprocess.TimeoutExpired:
        _stop(export.checks, events, Check.unchecked(name, f"no result within {PROBE_TIMEOUT_S}s"))
    except OSError as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the probe could not be started: {type(exc).__name__}: {exc}"),
        )
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"{reading.describe('the probe')}: {said}"),
        )
    if proc.returncode != 0:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the probe exited {proc.returncode}: {said}"),
        )
    try:
        got = json.loads(answer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the probe exited 0 with no readable answer ({exc}): {said}"),
        )
    check = probe_verdict(name, got)
    if check.outcome is Outcome.PASSED and (
        not got.get("conversations") or got["conversations"]["n"] != len(spec["conversations"])
    ):
        check = Check.unchecked(
            name,
            "the probe's answer does not say how it rendered the "
            f"{len(spec['conversations'])} conversations it was given",
        )
    if check.outcome is not Outcome.PASSED:
        _stop(export.checks, events, check)
    _add(export.checks, events, check)
    return {
        "versions": got.get("versions"),
        "sentinel_tokens": len(got["og_ids"]),
        "rendering_matches_transformers": True,
        "conversations_identical": got.get("conversations"),
    }


def _ids(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(i, int) and not isinstance(i, bool) for i in value
    )


def _count_of(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def probe_verdict(name: str, got: Any) -> Check:
    """The probe's answer as a check: failed only for what the folder did, could-not-check for
    anything the harness did or an answer that is not one."""
    if not isinstance(got, dict):
        return Check.unchecked(name, f"the probe's answer is not an object: {got!r:.200}")
    if got.get("ok") is not True:
        phase = got.get("phase")
        reason = str(got.get("reason"))[-600:]
        if phase in FOLDER_PHASES:
            return Check.failed(
                name, f"onnxruntime-genai stopped at {phase} on the folder: {reason}"
            )
        return Check.unchecked(name, f"the probe stopped at {phase!r}, not at the folder: {reason}")
    same_text, same_ids = got.get("same_text"), got.get("same_ids")
    if not (isinstance(same_text, bool) and isinstance(same_ids, bool)) or not (
        _ids(got.get("og_ids")) and _ids(got.get("hf_ids"))
    ):
        return Check.unchecked(name, "the probe's answer does not say what it compared")
    tools = got.get("conversations")
    if tools is not None:
        if not (
            isinstance(tools, dict)
            and _count_of(tools.get("same"))
            and _count_of(tools.get("n"))
            and 0 < tools["n"]
            and tools["same"] <= tools["n"]
        ):
            return Check.unchecked(name, "the probe's answer does not say what it compared")
        if tools["same"] != tools["n"]:
            return Check.failed(
                name,
                f"onnxruntime-genai renders {tools['n'] - tools['same']} of {tools['n']} "
                "conversations otherwise than transformers with the "
                "checkpoint's template, text or ids; an app would send the model a prompt it was "
                "not trained on",
                observed={"first_difference": tools.get("first_difference")},
            )
    if same_text is True and same_ids is True:
        versions = got.get("versions")
        version = versions.get("onnxruntime-genai") if isinstance(versions, dict) else None
        return Check.passed(
            name,
            f"onnxruntime-genai {version} loaded the folder with its execution providers cleared, "
            "on the CPU, and rendered one message as transformers does, text and ids"
            + (f", and {tools['n']} conversations" if isinstance(tools, dict) else "")
            + "; nothing ran on the provider the folder is built for, which verify measures",
        )
    return Check.failed(
        name,
        "onnxruntime-genai renders one message differently from transformers with the "
        f"checkpoint's tokenizer (text identical: {same_text}, ids identical: {same_ids}); an "
        "app would send the model a prompt it was not trained on",
        observed={k: got.get(k) for k in ("og_tail", "hf_tail", "og_ids", "hf_ids")},
    )


# -- the report and the publish -------------------------------------------------------------------


def _folder_report(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    export: OnnxExport,
    staging: _Staging,
    files: FolderDigest,
    scrubbed: dict[str, list[str]],
    probe: dict[str, Any],
    needles: Sequence[bytes],
) -> OnnxFolderReport:
    """The convert.json written into the folder: the result for this recipe, with no local
    path in it (the folder is the thing that is shared)."""
    search, unread = read_search(staging.out)
    differences = generation_config_differences(search, Path(request.model))

    def local(text: str) -> bool:
        return any(n in text.encode("utf-8") for n in needles)

    shareable = [t for t in result.limitations if not local(t)]
    provider = export.execution_provider
    limitations = [
        NOT_VERIFIED,
        PROVIDER_ONLY.format(provider=provider, backend=backend_for_provider(provider)),
        *([NOT_LOADED_ON_PROVIDER.format(provider=provider)] if provider in GPU_PROVIDERS else []),
        *shareable,
    ]
    if len(shareable) < len(result.limitations):
        limitations.append(PATH_LEFT_OUT)
    if unread:
        limitations.append(f"which settings an app gets from the folder is not known: {unread}")
    said = sampling_limitation(search)
    if said:
        limitations.append(said)
    if differences:
        shown = ", ".join(
            f"{k} {json.dumps(v['folder'])} (the checkpoint's generation_config.json: "
            f"{json.dumps(v['checkpoint'])})"
            for k, v in differences.items()
        )
        limitations.append(
            f"the builder's search block differs from the checkpoint's generation config: {shown}"
        )
    if result.family == "gemma-3-text":
        limitations.append(GEMMA3_LATER_TURNS)
    if result.family == "qwen-3.5":
        limitations.append(QWEN35_LATER_TURNS)
    exporter = exporter_for(result.family)
    if isinstance(exporter, MobiusPath):
        limitations.extend(_mobius_limitations(staging.out, export, exporter))
    checks = [*result.checks.checks, *export.checks.checks]
    so_far = CheckSet(name="so far", checks=list(checks))
    toolchain = result.toolchain
    return OnnxFolderReport(
        recipe=export.recipe,
        execution_provider=export.execution_provider,
        family=result.family or "",
        identity=result.identity or "",
        prompt_mode=result.prompt_mode.value if result.prompt_mode else None,
        outcome=so_far.outcome.value,
        checks=tuple(
            c.as_dict() if not local(c.detail) else {**c.as_dict(), "detail": PATH_LEFT_OUT}
            for c in checks
        ),
        request={
            "model": shareable_name(request.model),
            "base_model": shareable_name(request.base_model) if request.base_model else None,
            "recipe": export.recipe,
            "execution_provider": export.execution_provider,
            "timeout_s": request.timeout_s,
        },
        environment={"name": request.build_env.name, "identity": request.build_env.identity},
        toolchain=dict(toolchain.resolved) if toolchain is not None else None,
        files=files,
        sampling_defaults=search,
        settings_not_applied=settings_not_applied(search),
        generation_config_differences=differences,
        scrubbed=scrubbed,
        probe=probe,
        limitations=tuple(limitations),
    )


def _mobius_limitations(folder: Path, export: OnnxExport, exporter: MobiusPath) -> list[str]:
    """What a mobius folder holds that its checks do not show, read from the folder."""
    out: list[str] = []
    audio = exporter.takes_audio
    out.append(
        onnx_mobius.TOWERS_FLOAT.format(
            audio=" and audio" if audio else "",
            s="s" if audio else "",
            verb="" if audio else "s",
            dtype=onnx_mobius.mobius_dtype(export.execution_provider, export.recipe),
        )
    )
    bits = onnx_mobius.quantized_bits(export.recipe)
    if bits is not None:
        out.append(
            onnx_mobius.QUANTIZED_MEANS.format(
                recipe=export.recipe,
                bits=bits,
                zeros=", each with zero points" if bits == 4 else "",
                algo="k_quant, the output projection at 8 bits" if bits == 4 else "8 bits",
            )
        )
    if audio:
        out.append(onnx_mobius.AUDIO_WRAP)
    try:
        shared = onnx_mobius.share_buffer(folder)
    except (OSError, ValueError):
        logger.warning(
            "genai_config.json in %s was not read for its KV cache", folder, exc_info=True
        )
        shared = None
    if shared is False:
        out.append(onnx_mobius.REWIND_LIMITATION)
    elif shared is None:
        out.append(onnx_mobius.REWIND_UNREAD)
    return out


RENAME_EXCL_METHOD: Final = "renamex_np(RENAME_EXCL), one rename that does not replace"
RENAME_NOREPLACE_METHOD: Final = "renameat2(RENAME_NOREPLACE), one rename that does not replace"
WINDOWS_METHOD: Final = "os.rename, which on Windows raises FileExistsError for an existing target"
FALLBACK_METHOD: Final = (
    "an existence check and os.rename, since this system has no rename that refuses an existing "
    "target: a folder created between the two would be replaced"
)
# <sys/stdio.h> on macOS; <linux/fs.h> on Linux, with AT_FDCWD from <fcntl.h>.
_RENAME_EXCL: Final = 0x00000004
_RENAME_NOREPLACE: Final = 1
_AT_FDCWD: Final = -100
# What a system without the primitive, or a filesystem that does not take its flag, answers.
_UNSUPPORTED: Final = frozenset({errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP})


def _native_rename_no_replace(src: Path, dst: Path) -> str | None:
    """Rename `src` to `dst` with the system call that refuses an existing `dst`; the method's
    name, or None when this system has no such call. Raises `OSError` from the call."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(src), os.fsencode(dst)
    if sys.platform == "darwin":
        call = getattr(libc, "renamex_np", None)
        if call is None:
            return None
        result = call(old, new, ctypes.c_uint(_RENAME_EXCL))
        return _renamed_or_raise(result, dst, RENAME_EXCL_METHOD)
    if sys.platform.startswith("linux"):
        call = getattr(libc, "renameat2", None)
        if call is None:  # glibc before 2.28
            return None
        result = call(_AT_FDCWD, old, _AT_FDCWD, new, ctypes.c_uint(_RENAME_NOREPLACE))
        return _renamed_or_raise(result, dst, RENAME_NOREPLACE_METHOD)
    return None


def _renamed_or_raise(result: int, dst: Path, method: str) -> str:
    """The method's name when the system call returned 0; otherwise its errno as `OSError`."""
    import ctypes

    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(dst))
    return method


def rename_no_replace(src: Path, dst: Path) -> str:
    """Move the folder `src` to `dst` in one rename that never replaces what is at `dst`
    (`FileExistsError` then). Returns how.

    Windows: `os.rename` raises FileExistsError when `dst` exists (the CPython documentation of
    `os.rename`: "On Windows, if dst exists a FileExistsError is always raised")."""
    if sys.platform == "win32":
        os.rename(src, dst)
        return WINDOWS_METHOD
    try:
        method = _native_rename_no_replace(src, dst)
    except OSError as exc:
        if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(exc.errno, f"{dst} exists", str(dst)) from exc
        if exc.errno not in _UNSUPPORTED:
            raise
        method = None
    if method is not None:
        return method
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, f"{dst} exists", str(dst))
    os.rename(src, dst)
    return FALLBACK_METHOD


def _publish(
    request: OnnxExportRequest,
    export: OnnxExport,
    events: EventStream,
    staging: _Staging,
    files: FolderDigest,
    report: OnnxFolderReport,
    needles: Sequence[bytes],
) -> None:
    name = PUBLISH_CHECK.format(recipe=export.variant)
    recorded = report.as_dict()
    text = json.dumps(recorded, indent=2, ensure_ascii=False, default=str) + "\n"
    # The builder's command is recorded with placeholders (`recorded_argv`), never a local
    # path; searched, `<output>/cpu-fp32` would hold a root folder `/cpu` given as a path.
    searched = recorded | {"builder": {**recorded["builder"], "argv": []}}
    if any(n in json.dumps(searched, ensure_ascii=False, default=str).encode() for n in needles):
        # A defect here, not in the model: the report is built from names, not paths.
        _stop(export.checks, events, Check.unchecked(name, "the report would name a local path"))
    target = request.dir_for(export.execution_provider, export.recipe)
    (staging.out / REPORT_NAME).write_text(text, encoding="utf-8")
    try:
        method = rename_no_replace(staging.out, target)
    except OSError as exc:
        logger.exception("publishing %s failed", target)
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"{target} was not published: {exc}; nothing was published"),
        )
    export.folder, export.files = target, files
    _add(
        export.checks,
        events,
        Check.passed(
            name, f"{target} ({files.total_bytes:,} bytes in {len(files)} files), by {method}"
        ),
    )
    events.artifact(str(target), name=f"onnx {export.variant}", verified=False)


# -- reading a folder back ------------------------------------------------------------------------


@dataclass(frozen=True)
class OnnxFolder:
    """A folder onnxruntime-genai loads, as `verify` sees it."""

    path: Path
    files: FolderDigest | None
    # The convert.json in it, when it is this module's and describes these files.
    report: OnnxFolderReport | None
    # Why there is no report; None when there is one.
    report_problem: str | None

    @property
    def family(self) -> str | None:
        return self.report.family if self.report is not None else None

    @property
    def recipe(self) -> str | None:
        return self.report.recipe if self.report is not None else None

    @property
    def execution_provider(self) -> str | None:
        """The provider the folder runs on: genai_config.json's, which is what the runtime reads
        (`provider_of`); None when that file does not say one this path knows."""
        return provider_of(self.path)

    @property
    def convert_json_matches(self) -> bool:
        return self.report is not None


def folder_frames_problem(folder: OnnxFolder, max_frames: int) -> str | None:
    """Why the folder is not shown to take `max_frames` pictures in one run of its vision graph,
    or None: its convert.json's parts check (`PARTS_CHECK`, `batch_problem`) passed and records
    the graph exported for at least that many and run on that many. An ONNX graph's symbolic
    dimension carries no range, so the folder's own record is what says the bound; a folder
    without one, or built before the bound followed the video specs (16 pictures), is not taken
    for a video of more frames than it records."""
    report = folder.report
    if report is None:
        return (
            f"the folder has no convert.json of this litetune ({folder.report_problem}), so "
            f"nothing records that its {VISION_GRAPH} takes {max_frames} pictures in one run"
        )
    found = [c for c in report.checks if c.get("name") == PARTS_CHECK]
    if len(found) != 1 or found[0].get("outcome") != Outcome.PASSED.value:
        return (
            f"the folder's convert.json records no passed {PARTS_CHECK!r} check, so nothing says "
            f"its {VISION_GRAPH} takes {max_frames} pictures in one run"
        )
    bound, ran = _recorded_frames(found[0])
    counts = [n for n in (bound, ran) if isinstance(n, int) and not isinstance(n, bool)]
    if len(counts) != 2 or min(counts) < max_frames:
        return (
            f"the folder's {VISION_GRAPH} is recorded exported for {bound!r} pictures in one run "
            f"and run on {ran!r}, where a video here gives up to {max_frames} frames; convert "
            "the checkpoint again with this litetune"
        )
    return None


def _recorded_frames(check: Mapping[str, Any]) -> tuple[Any, Any]:
    """The bound and the frames a parts check records its vision graph exported for and run
    on (`vision_batch`, `max_frames` of its observed)."""
    observed = check.get("observed")
    observed = observed if isinstance(observed, Mapping) else {}
    return observed.get("vision_batch"), observed.get("max_frames")


def folder_vision_batch(folder: OnnxFolder, max_frames: int) -> int:
    """The most pictures the folder's convert.json records its vision graph exported for in one
    run, for a folder `folder_frames_problem` takes for `max_frames` frames; `ValueError` for one
    it does not, with its reason."""
    problem = folder_frames_problem(folder, max_frames)
    if problem is not None:
        raise ValueError(problem)
    checks = folder.report.checks if folder.report is not None else ()
    found = [c for c in checks if c.get("name") == PARTS_CHECK]
    bound = _recorded_frames(found[0])[0] if len(found) == 1 else None
    if not isinstance(bound, int) or isinstance(bound, bool):
        raise ValueError(f"the folder's convert.json records no bound of its {VISION_GRAPH}")
    return bound


# The models of a folder besides its decoder, each with a session of its own where the folder
# has it (onnxruntime-genai 0.20.0's `model.vision`, `model.embedding`, `model.speech`).
OTHER_SESSIONS: Final = ("vision", "embedding", "speech")


def _section_options(section: Any) -> list[dict[str, Any]] | None:
    """A model section's `session_options.provider_options`: [] where it names none, None where
    a step of that path is not what the builder writes (an object, then a list of objects)."""
    if not isinstance(section, dict):
        return None
    node = section.get("session_options", {})
    if not isinstance(node, dict):
        return None
    options = node.get("provider_options", [])
    if not isinstance(options, list) or not all(isinstance(o, dict) for o in options):
        return None
    return options


def session_options(folder: Path) -> dict[str, list[dict[str, Any]]] | None:
    """Each session's `provider_options` in genai_config.json -- the decoder's and those of the
    models beside it the folder has (`OTHER_SESSIONS`) that name a graph -- [] for one that names
    none; None when the file cannot be read or any of them is not what the builder writes."""
    try:
        config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    model = config.get("model") if isinstance(config, dict) else None
    if not isinstance(model, dict):
        return None
    out: dict[str, list[dict[str, Any]]] = {}
    for name in ("decoder", *OTHER_SESSIONS):
        if name not in model and name != "decoder":
            continue
        section = model.get(name)
        if name != "decoder" and isinstance(section, dict) and not section.get("filename"):
            # A section naming no graph opens no session: the speech block `convert onnx`
            # writes for a model that takes no audio (`onnx_mobius.edit_genai_config`).
            continue
        if name != "decoder" and isinstance(section, dict) and "session_options" not in section:
            # The runtime opens a section without its own options on the decoder's
            # (`models/multi_modal.cpp:82,88,93` in onnxruntime-genai 0.20.0).
            section = model.get("decoder", {})
        options = _section_options({} if section is None else section)
        if options is None:
            return None
        out[name] = options
    return out


def provider_options(folder: Path) -> list[dict[str, Any]] | None:
    """genai_config.json's `model.decoder.session_options.provider_options`: [] when the file names
    none, None when the file cannot be read or any step of that path is not what the builder
    writes (an object, then a list of objects)."""
    sessions = session_options(folder)
    return sessions["decoder"] if sessions is not None else None


def _named(options: list[dict[str, Any]]) -> str | None:
    named = [name for entry in options for name in entry]
    if not named:
        return "cpu"
    if len(named) == 1 and named[0] in EXECUTION_PROVIDERS:
        return named[0]
    return None


def session_providers(folder: Path) -> dict[str, str | None] | None:
    """The execution provider each of the folder's sessions opens on (`provider_of`'s reading,
    session by session); None when genai_config.json cannot be read."""
    sessions = session_options(folder)
    if sessions is None:
        return None
    return {name: _named(options) for name, options in sessions.items()}


def _sessions_said(folder: Path) -> str:
    """Where genai_config.json opens each session, for a refusal when they are not all on one
    provider `provider_of` names."""
    providers = session_providers(folder)
    if providers is None or len(set(providers.values())) <= 1:
        return "a provider list it cannot read"
    return "different providers: " + ", ".join(
        f"{name} {provider or 'another'}" for name, provider in providers.items()
    )


def provider_of(folder: Path) -> str | None:
    """The execution provider genai_config.json opens the folder's sessions on: "cpu" when it
    names none, the one it names when that is one of `EXECUTION_PROVIDERS`, None otherwise
    (another provider, more than one, a file that cannot be read, or a vision, embedding or
    speech session on another provider than the decoder's: `convert onnx` writes every session
    on the same one). The runtime reads this file, so it is what decides where the folder runs,
    whatever convert.json says."""
    providers = session_providers(folder)
    if providers is None or len(set(providers.values())) != 1:
        return None
    return providers["decoder"]


def is_onnx_folder(path: Path) -> bool:
    """Whether `path` is a folder onnxruntime-genai would load: it holds genai_config.json."""
    return path.is_dir() and (path / GENAI_CONFIG).is_file()


def onnx_subfolders(path: Path) -> list[str]:
    """The folders inside `path` that are ONNX folders: a convert output root's recipes."""
    if not path.is_dir() or is_onnx_folder(path):
        return []
    try:
        return sorted(p.name for p in path.iterdir() if is_onnx_folder(p))
    except OSError:
        return []


def onnx_folder(path: Path) -> OnnxFolder | None:
    """`path` as an ONNX folder, its files hashed once and its report read; None when it is not
    one (`is_onnx_folder`)."""
    if not is_onnx_folder(path):
        return None
    try:
        files, _ = folder_digests(path)
    except OSError as exc:
        logger.exception("could not read the files of %s", path)
        return OnnxFolder(
            path, None, None, f"its files could not be read ({type(exc).__name__}: {exc})"
        )
    report_path = path / REPORT_NAME
    if not report_path.is_file():
        return OnnxFolder(
            path, files, None, f"it has no {REPORT_NAME}, so what built it is not recorded"
        )
    try:
        loaded = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return OnnxFolder(path, files, None, f"its {REPORT_NAME} cannot be read: {exc}")
    try:
        report, problem = OnnxFolderReport.parse(loaded)
    except Exception as exc:  # noqa: BLE001 -- a report that cannot be read is not trusted
        logger.exception("could not read the report of %s", path)
        return OnnxFolder(
            path, files, None, f"its {REPORT_NAME} cannot be read: {type(exc).__name__}: {exc}"
        )
    if report is None:
        return OnnxFolder(path, files, None, problem)
    if report.files.as_dict() != files.as_dict():
        return OnnxFolder(
            path,
            files,
            None,
            f"its {REPORT_NAME} does not describe the files beside it (names, sizes or sha256 "
            "differ), so what it says about them is not taken",
        )
    return OnnxFolder(path, files, report, None)


def summarise(result: OnnxExportResult) -> list[str]:
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {result.request.model} ({result.family or 'unknown family'}): ONNX for "
        f"onnxruntime-genai, {', '.join(result.request.recipes)}",
    ]
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for export in result.exports:
        if export.files is not None:
            lines.append(
                f"  {export.variant}: {export.files.total_bytes:,} bytes — {export.folder}"
            )
        for check in export.checks.checks:
            if check.outcome is not Outcome.PASSED:
                lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    if any(e.published for e in result.exports):
        lines.append(f"  note: {NOT_VERIFIED}")
    return lines


# Runs inside envs.ONNX_EXPORT. Spec: `ProbeSpec`. Writes the answer:
#   {"ok": true, "versions", "same_text", "same_ids", "og_ids", "hf_ids", "og_tail", "hf_tail"}
#   or {"ok": false, "phase": one of PROBE_PHASES, "reason"}; exits 0 once it is written.
# The scripts' `cpu_config`: the folder's config with every execution provider cleared, so a
# folder built for CUDA or WebGPU loads on the CPU. onnxruntime-genai 0.20.0's
# `Config.clear_providers` clears the decoder's alone (src/config.cpp:3800-3802 at v0.20.0), and
# a picture folder's vision and embedding models open their sessions on the decoder's providers
# (builders/lfm2_vl.py:625-660): a webgpu-fp32 LFM2.5-VL folder stopped at load with "WebGPU
# execution provider is not supported in this build" on the CPU environment (2026-12-23, the
# lora_project tree's measurements/2026-12-23-vlm-tune-spike/part1b/onnx/
# convert-before-twin.log). Such a folder is loaded from a twin, a temporary folder whose
# genai_config.json names no provider for any model and whose other files are links to the
# folder's; any other folder as it is.
CPU_CONFIG_SOURCE: Final = r'''
import atexit as _atexit
import shutil as _shutil
import tempfile as _tempfile

_OTHER_MODELS = ("vision", "embedding", "speech")


def _named_elsewhere(model):
    named = []
    for name in _OTHER_MODELS:
        section = model.get(name)
        options = ((section or {}).get("session_options") or {}).get("provider_options")
        if isinstance(section, dict) and options:
            named.append(name)
    return named


def _remove_twin(twin):
    try:
        _shutil.rmtree(twin)
    except OSError as exc:
        sys.stderr.write("the CPU twin %s was not removed: %s\n" % (twin, exc))


def cpu_folder(folder):
    """`folder`, or a twin of it that names no provider for any model."""
    source = os.path.abspath(folder)
    try:
        with open(os.path.join(source, "genai_config.json"), encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        # Not this function's to judge: the runtime's own load reads the file and says why.
        return folder
    model = config.get("model") if isinstance(config, dict) else None
    if not isinstance(model, dict):
        return folder
    named = _named_elsewhere(model)
    if not named:
        return folder
    twin = _tempfile.mkdtemp(prefix="litetune-cpu-twin-")
    _atexit.register(_remove_twin, twin)
    for name in os.listdir(source):
        if name == "genai_config.json":
            continue
        src, dst = os.path.join(source, name), os.path.join(twin, name)
        try:
            os.symlink(src, dst, target_is_directory=os.path.isdir(src))
        except OSError:
            # Where links are not allowed (Windows without Developer Mode), hard links: a
            # file's, and a subfolder's files one by one (a mobius folder's decoder/, embedding/
            # and encoders), since a folder cannot be hard-linked.
            if os.path.isdir(src):
                _shutil.copytree(src, dst, copy_function=os.link)
            else:
                os.link(src, dst)
    for name in named:
        model[name]["session_options"]["provider_options"] = []
    with open(os.path.join(twin, "genai_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)
    return twin


def cpu_config(og, folder):
    config = og.Config(cpu_folder(folder))
    config.clear_providers()
    return config
'''

_PROBE_SCRIPT = (
    r'''
"""Load an onnxruntime-genai folder as an app does and render one message through it."""
import importlib.metadata
import json
import os
import sys
import traceback

SENTINEL = "litetune onnx probe 5c3e: what is two plus two?"
VERSIONED = ("onnxruntime-genai", "onnxruntime", "transformers", "torch", "onnx", "onnx-ir",
             "onnxscript", "tokenizers", "numpy")


class Stopped(Exception):
    def __init__(self, phase, exc):
        super().__init__(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}")
        self.phase = phase
'''
    + RENDERING_SOURCE
    + r"""

def versions():
    out = {}
    for name in VERSIONED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def phase(name, fn):
    try:
        return fn()
    except Exception as exc:
        raise Stopped(name, exc) from exc


# The folder's config with its execution providers cleared: a folder built for CUDA or WebGPU
# loads on the CPU, which is all the rendering needs (a gemma-3-270m cuda-fp16 and webgpu-int4
# folder and a Qwen2.5-0.5B webgpu-fp16 one, Mac, 2026-12-08, the lora_project tree's
# measurements/2026-12-08-onnx-accel/mac/cpu_load_probe.log). Nothing runs on the CPU here.
"""
    + CPU_CONFIG_SOURCE
    + r"""

def main(spec):
    og = phase("import", lambda: __import__("onnxruntime_genai"))
    transformers = phase("import", lambda: __import__("transformers"))
    hf = phase("hf_tokenizer",
               lambda: transformers.AutoTokenizer.from_pretrained(spec["checkpoint"]))
    if spec.get("template") is not None:
        hf.chat_template = spec["template"]
    hf_text, add_special = phase("hf_tokenizer", lambda: render_prompt(
        hf, SENTINEL, True, None, spec.get("enable_thinking")))
    hf_ids = phase("hf_tokenizer", lambda: [
        int(i) for i in hf(hf_text, add_special_tokens=add_special)["input_ids"]])
    refs = phase("hf_tokenizer", lambda: references(
        hf, spec.get("conversations"), spec.get("enable_thinking")))
    folder = phase("cpu_twin", lambda: cpu_folder(spec["folder"]))
    tok = phase("og_load", lambda: og.Tokenizer(og.Model(cpu_config(og, folder))))
    messages = json.dumps([{"role": "user", "content": SENTINEL}])
    og_text = phase("og_render", lambda: tok.apply_chat_template(
        messages, add_generation_prompt=True))
    og_ids = phase("og_render", lambda: [int(i) for i in tok.encode(og_text)])
    tools = phase("og_render", lambda: conversations(hf, tok, spec.get("conversations"), refs))
    return phase("compare", lambda: {
        "conversations": tools,
        "ok": True,
        "versions": versions(),
        "same_text": og_text == hf_text,
        "same_ids": og_ids == hf_ids,
        "og_ids": og_ids,
        "hf_ids": hf_ids,
        "og_tail": og_text[-120:],
        "hf_tail": hf_text[-120:],
    })


def references(hf, cases, thinking):
    # Each case as transformers renders it through the checkpoint's template, the declarations
    # handed over as an app hands them and the thinking setting the checkpoint trained with, as
    # the one message is. A failure here is the reference's, not the folder's.
    if not cases:
        return None
    extra = {} if thinking is None else {"enable_thinking": thinking}
    out = []
    for case in cases:
        text = hf.apply_chat_template(
            case["messages"], tools=case["tools"], tokenize=False,
            add_generation_prompt=case["add_generation_prompt"], **extra)
        out.append((text, [int(t) for t in hf(text, add_special_tokens=False)["input_ids"]]))
    return out


def conversations(hf, tok, cases, refs):
    # Each case rendered by onnxruntime-genai through the folder's template, with its
    # declarations, against transformers' render of it: how many gave the same text and the same
    # ids, and the first that did not.
    if not cases:
        return None
    same, first = 0, None
    for i, (case, (ref, ref_ids)) in enumerate(zip(cases, refs)):
        given = {} if case["tools"] is None else {"tools": json.dumps(case["tools"])}
        out = tok.apply_chat_template(
            json.dumps(case["messages"]), add_generation_prompt=case["add_generation_prompt"],
            **given)
        ids = [int(t) for t in tok.encode(out)]
        ok = out == ref and ids == ref_ids
        same += ok
        if not ok and first is None and out == ref:
            # The same text, other ids: where the ids part.
            at = next((k for k in range(min(len(ids), len(ref_ids))) if ids[k] != ref_ids[k]),
                      min(len(ids), len(ref_ids)))
            first = {"case": i, "id_at": at, "og_ids": ids[max(0, at - 8):at + 8],
                     "hf_ids": ref_ids[max(0, at - 8):at + 8]}
        elif not ok and first is None:
            at = next((k for k in range(min(len(out), len(ref))) if out[k] != ref[k]),
                      min(len(out), len(ref)))
            first = {"case": i, "at": at, "og": out[max(0, at - 60):at + 60],
                     "hf": ref[max(0, at - 60):at + 60]}
    return {"same": same, "n": len(cases), "first_difference": first}


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    try:
        answer = main(spec)
    except Stopped as exc:
        answer = {"ok": False, "phase": exc.phase, "reason": str(exc)}
    with open(spec["answer"], "w", encoding="utf-8") as f:
        json.dump(answer, f)
"""
)
