"""`convert litertlm` for a Whisper checkpoint: the `.litertlm` flutter_edge_ai_speech runs.

`litetune convert litertlm --model T --output-dir C` lands here when `--model` is a Whisper
(`stt_dataset.is_stt_model`: a `tune` output, a folder of one, or one of `stt_dataset.MODELS`).

**The file.** One stateless `.tflite` with two signatures, the layout of Google's
`litert-community/whisper-*` files (`whisper_tiny_30s_i8.tflite` at d0662bb, the file
flutter_edge_ai's catalog names), which the app's Whisper profile runs:

- `encode(args_0 f32[1, 80, 3000]) -> output_0 f32[1, 1500, d]`
- `decode(args_0 f32[1, 1500, d], args_1 i32[1, 128], args_2 f32[1, 1, 128, 128])
  -> output_0 f32[1, 128, vocab]`

The decoder takes the caller's additive mask and derives none itself; it is written over the
checkpoint's own modules (`ENCODER`, `DECODER` in the script), and checked against transformers
before export (`WRAPPER_CHECK`).

**The container.** `C/<precision>/model.litertlm` (`FILE_NAME`, packed by `pack_container` in the
script with litert-lm-builder) holds three sections: the graph as a `TFLiteModel` of type
`tf_lite_encoder_decoder` with its weights in it and a `Speech2TextMetadataProto` naming Whisper
and the tokenizer's stop token, the two the app's container check reads, and the checkpoint's
`tokenizer.json` (`HF_Tokenizer_Zlib`; the app reads the folder's own `tokenizer.json`). The
language is the app's to set and is not in the file.
Each container is read back and judged (`CONTAINER_CHECK`), and its folder holds the checkpoint's
tokenizer and processor files beside it.

**Precisions** (`PRECISIONS`), each a set of litert-quantizer 0.12.0 rules:

- `fp32`: the export as it is.
- `fp16`: fully connected weights stored as float16 and the embedding table float32
  (`FP16_TABLES`), or int8 channelwise when a float32 table makes the file larger than the fp32
  export (`fp16_rules`; the Metal GPU delegate refuses a float16 table, and litert-torch does
  not convert a float16 gather).
- `int8`: `INT8_RECIPE`, the quantizer's dynamic int8 (its weight-only int8 file is refused by
  the Metal GPU delegate: "Failed to modify graph with delegate", 2026-12-26).
- `int4`: every weight int4 (`int4_rules`): the fully connected weights of the encoder and the
  decoder and the embedding table on the int4 grid (block 32), the table in one buffer with the
  output projection, which reads it; the encoder's two convolutions int4 with one scale per
  output channel. Quantization-aware training (`QAT`, `qat_int4` in the script) trains all of
  them and their biases as float weights seen through those grids and through the int8 inputs
  the runtime's dynamic kernels compute, toward the float model's next-token distributions on the
  training clips the checkpoint's `litetune.json` records, or `--calibration-data`; it keeps the
  step whose KL on clips it never trains on is lowest. Then the tuning (`TUNING`, `tune_int4` in
  the script) keeps those integers and trains one gain on every block's scale (every channel's,
  for a convolution) and the int4 layers' biases, and is kept only where it brings the held-back
  KL `TUNING["min_gain"]` nearer. The file is read back from those weights
  (`recipes.readback_definition`, the shared table's rules), and every int4 weight in it is
  required to equal one the script wrote, value for value, and the table to be the output
  projection's int4 tensor (`INT4_CHECK`).
  Each LayerNorm's scale and shift is moved into the weights it feeds first (`fold` in the
  script): the converter folds the scale into them itself, column by column, which would take the
  trained weights off the grid; for the same reason QAT and the tuning leave the LayerNorms alone.
  Without calibration clips the quantizer rounds the weights to nearest on the same grid, with a
  caveat on the check.

`C/convert.json` records the run: the checkpoint and its digests, the language it was tuned
for, each file's sha256 and the rules it was quantized with.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import random
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from litetune import envs, int4_gptq, jsonfile, recipes, stt_dataset
from litetune._version import __version__
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.owned import InstallError, NotOurs, OwnedFolder, RecordRefused
from litetune.stt_dataset import SttError
from litetune.tune import _tail

logger = logging.getLogger(__name__)

SCHEMA: Final = "litetune.convert-stt/1"
FORMAT: Final = "litertlm"
# Each precision folder's model: the `.litertlm` container (`CONTAINER_SOURCE`) holding the
# graph, its `Speech2TextMetadata` and the tokenizer; the graph itself, the bare `.tflite`, is
# made in the work folder and packed as it is.
FILE_NAME: Final = "model.litertlm"
GRAPH_NAME: Final = "model.tflite"
OWNER_MARKER: Final = ".litetune-convert-stt-run"
SCRIPT_NAME: Final = "stt_export_script.py"
SPEC_NAME: Final = "stt_export_spec.json"
RESULT_NAME: Final = "stt_export_result.json"
LOG_NAME: Final = "export.log"
DEFAULT_TIMEOUT_S: Final = 6 * 3600

# The signatures, inputs and outputs the app's Whisper profile calls (module docstring).
ENCODE: Final = "encode"
DECODE: Final = "decode"
FRAMES: Final = 3000
ENCODER_POSITIONS: Final = 1500

PRECISIONS: Final = ("fp32", "fp16", "int8", "int4")
INT8_RECIPE: Final = "dynamic_wi8_afp32"
# The int4 file is int4 in every weight: litert-quantizer's block-32 int4
# (`dynamic_wi4b32_afp32`) for every fully connected op, the embedding table read back by the rule
# the output projection is, so that the two keep one int4 buffer
# (`recipes.SHARED_READBACK_RECIPES`), and the encoder's two convolutions at int4 channelwise
# (`INT4_CONV_CONFIG`): litert-quantizer 0.12.0 takes CONV_2D at int4 channelwise
# (`dynamic_wi4_afp32`) and not in blocks (`dynamic_wi4_afp32_blockwise` lists FULLY_CONNECTED and
# EMBEDDING_LOOKUP alone, `default_policy.py`).
INT4_RECIPE: Final = "dynamic_wi4b32_afp32"
# litert-quantizer matches a rule against the op's output names joined by ";" (the output
# projection's is "decode_output_0_output;"), so no pattern is anchored at its end.
HEAD_SCOPE: Final = r"^decode_output_0_output;"
# One symmetric scale per output channel, max |w| / 7 at float32
# (`uniform_quantize_tensor.py` in litert-quantizer 0.12.0), integers -8..7.
INT4_CONV_CONFIG: Final[Mapping[str, Any]] = {
    "weight_tensor_config": {
        "num_bits": 4,
        "symmetric": True,
        "granularity": "CHANNELWISE",
        "dtype": "INT",
    },
    "compute_precision": "INTEGER",
    "explicit_dequantize": False,
    "skip_checks": False,
    "min_weight_elements": 0,
}
# The fp16 file's embedding table. LiteRT 2.4.1's Metal delegate refuses a float16 one
# ("EMBEDDING_LOOKUP: Empty quantization params"), so the table stays float32, the fully
# connected rules of litetune's weight_only_wf16_afp32 alone. In the fp32 export the table and the
# output projection share one buffer, which the quantizer splits once the projection is float16;
# where that makes the file larger than the fp32 export, the table is int8 channelwise, the
# embedding rule of `dynamic_wi4b32_emb8_afp32`. On FLEURS Swahili the int8 table cost word error
# rate above noise on whisper-base and the float32 one did not (MEASUREMENTS.md, *Where Whisper's
# int4 loss comes from*).
_FP16_BASE: Final = "weight_only_wf16_afp32"
_EMB8_RECIPE: Final = "dynamic_wi4b32_emb8_afp32"
FP16_TABLES: Final[Mapping[str, Mapping[str, str]]] = {
    "float32": {
        "recipe": "weight_only_wf16_emb32_afp32",
        "storage": "fp16 weights, float32 embedding table",
    },
    "int8": {
        "recipe": "weight_only_wf16_emb8_afp32",
        "storage": (
            "fp16 weights, int8 embedding table (a float32 one made the file larger than the "
            "fp32 export)"
        ),
    },
}
# What each precision's file stores, as `convert.json` and the summary name it.
STORAGE: Final[Mapping[str, str]] = {
    "fp32": "float32 weights",
    "fp16": (
        "fp16 weights, float32 embedding table, or int8 where float32 makes the file larger "
        "than the fp32 export"
    ),
    "int8": "int8 weights, activations quantized at run time",
    "int4": (
        "int4 weights and embedding table in blocks of 32, the table shared with the output "
        "projection; convolutions int4 channelwise"
    ),
}
# The tuning after QAT (`tune_int4` in the script): one gain on every int4 block's scale and the
# bias of every int4 layer, trained toward the float model's next-token distributions (KL) on
# training clips, some to fit on and others, never fitted by it or by QAT, to choose the step by.
# The numbers are `int4_tune.TUNING`'s; each phase is (steps, learning rate) at a constant rate. A
# tuning that does not bring the held-back KL `min_gain` nearer is not kept, and the file holds
# QAT's weights.
TUNING: Final[Mapping[str, Any]] = {
    "fit_rows": 768,
    "choose_rows": 96,
    "min_fit_rows": 64,
    "min_choose_rows": 8,
    "batch": 8,
    "phases": [[160, 2e-4], [240, 1e-4]],
    "check_every": 40,
    "min_gain": 0.1,
    "seed": 1,
}
# Quantization-aware training before the tuning (`qat_int4` in the script), on the training clips
# outside the groups the tuning's `choose` ones are in (`tuning_clips`). Every int4 weight -- the
# fully connected ones of the encoder and the decoder, the embedding table (one tensor with the
# output projection) and the encoder's two convolutions -- and those layers' biases are trained as
# float weights seen through the grid the file holds them on (blocks of 32 with the scale
# max |w| / 7 as the file stores it, or for a convolution one scale max |w| / 7 per output
# channel; integers -8..7) and with every input of those weights through int8, as the runtime's
# dynamic kernels compute them; the gradient passes both roundings unchanged (straight-through).
# The float model's encoder states are computed once per clip, the int4 encoder's every step. The
# loss is the KL to the float model's next-token distributions plus `ce` times the transcript's
# cross-entropy; Adam at `lr`, `batch` clips a step.
# Every `check_every` steps, and after the last step, the KL on the `choose` clips is measured; the
# weights kept are those of the lowest (step 0, the float weights rounded to the grid, included);
# training stops after `patience` checks without a lower one, or after `epochs` passes over the
# clips. At most `max_train_rows` clips are trained on: QAT holds the float encoder's states of
# every one in memory (1500 positions x the model's width at float16, 2.3 MB a clip for small).
# Under `envs.litetune_cache_root()`: one folder per checkpoint and training (`int4_cache`).
INT4_CACHE_DIR: Final = "stt-int4"
QAT: Final[Mapping[str, Any]] = {
    "lr": 1e-5,
    "batch": 8,
    "ce": 0.2,
    "check_every": 100,
    "patience": 3,
    "epochs": 6,
    "min_train_rows": 64,
    "max_train_rows": 3000,
    "seed": 3,
    # The encoder's int4 weights start from GPTQ's integers (`gptq_start`) rather than from the
    # nearest ones, on the inputs of this many training clips.
    "init": "gptq",
    "gptq_rows": 128,
    # The encoder's weights and biases train at this multiple of `lr`.
    "encoder_lr": 1.0,
    # The weight, per decoded token, of the int4 encoder's output error against the float
    # encoder's (its squared error over the float output's sum of squares) in the loss.
    "encoder_mse": 0.0,
    # GPTQ's block-32 scales by the clip ratio of least error (`core.group_scale`), not the
    # block's largest value over 7.
    "gptq_clip": False,
}
# The largest difference allowed between the wrapper's outputs and transformers' on one input.
WRAPPER_TOLERANCE: Final = 1e-3
# The largest difference allowed between the fp32 file's logits and the wrapper's.
FLOAT_TOLERANCE: Final = 1e-2

REQUEST_CHECK: Final = "stt convert request"
ENV_CHECK: Final = "export environment"
MODEL_CHECK: Final = "Whisper checkpoint"
WRAPPER_CHECK: Final = "export graph matches transformers"
EXPORT_CHECK: Final = "stt litert export"
SIGNATURE_CHECK: Final = "stt litert signatures {precision}"
PARITY_CHECK: Final = "stt litert fp32 parity"
INT4_CHECK: Final = "stt litert int4 weights"
FOLDER_CHECK: Final = "stt litert folders"
CONTAINER_CHECK: Final = "stt litertlm container {precision}"
# The largest metadata section the app reads (`stt_litertlm_container.dart` in
# flutter_edge_ai_speech).
METADATA_LIMIT: Final = 64 * 1024

REFUSED_EXIT: Final = 3

# Files of the checkpoint each precision's folder carries beside the model: the tokenizer the
# app decodes with, and what verify reads the decode policy's ids from.
CARRIED: Final = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "normalizer.json",
)


class SttConvertError(SttError):
    """A speech convert request that cannot run, with the reason. Not a statement about a model."""


def _export_env() -> envs.StageEnv:
    return envs.EXPORT


def precision_rules(precision: str, tuned: bool) -> Any:
    """What the script hands litert-quantizer for `precision`: None for fp32, a rules list read
    from litetune's recipes, or a named recipe of the quantizer."""
    if precision == "fp32":
        return None
    if precision == "fp16":
        return fp16_rules()
    if precision == "int8":
        return INT8_RECIPE
    return int4_rules(tuned)


def int4_rules(tuned: bool) -> list[dict[str, Any]]:
    """The int4 rules: every fully connected weight and the embedding table at block-32 int4, read
    back from weights QAT and the tuning put on the grid (`recipes.readback_definition`, the
    shared table's rules) or rounded to nearest without calibration clips; the convolutions at
    int4 channelwise, whose min-max rounding gives back weights already on that grid
    (`conv_grid` in the script). litert-quantizer takes the last rule whose scope matches an op."""
    shared = recipes.readback_definition(INT4_RECIPE, shared_table=True) or []
    fc = [r for r in shared if r.get("operation") == "FULLY_CONNECTED"]
    table = [r for r in shared if r.get("operation") == "EMBEDDING_LOOKUP"]
    if len(fc) != 1 or len(table) != 1:
        raise SttConvertError(f"litetune's recipes no longer hold the rules of {INT4_RECIPE}")
    int4 = [
        {**r, "algorithm_key": r["algorithm_key"] if tuned else "min_max_uniform_quantize"}
        for r in (*fc, *table)
    ]
    conv = {
        "regex": ".*",
        "operation": "CONV_2D",
        "algorithm_key": "min_max_uniform_quantize",
        "op_config": {
            **INT4_CONV_CONFIG,
            "weight_tensor_config": dict(INT4_CONV_CONFIG["weight_tensor_config"]),
        },
    }
    return [*int4, conv]


def fp16_rules() -> dict[str, list[dict[str, Any]]]:
    """The rules of each of `FP16_TABLES`: the fully connected rules of litetune's float16 recipe,
    with the embedding rule of `_EMB8_RECIPE` for the int8 table. The script builds the float32
    one first and the int8 one only when the first is larger than the fp32 export."""
    fc = [
        r
        for r in recipes.definition_of(_FP16_BASE) or []
        if r.get("operation") != "EMBEDDING_LOOKUP"
    ]
    emb = [
        r
        for r in recipes.definition_of(_EMB8_RECIPE) or []
        if r.get("operation") == "EMBEDDING_LOOKUP"
    ]
    if not fc or len(emb) != 1:
        raise SttConvertError(
            "litetune's recipes no longer hold the rules the fp16 files are built from"
        )
    # The output projection reads the table's own float32 buffer, which the quantizer would copy
    # at float16 for it.
    head = {
        "regex": HEAD_SCOPE,
        "operation": "FULLY_CONNECTED",
        "algorithm_key": "no_quantize",
        "op_config": {},
    }
    return {"float32": [*fc, head], "int8": [*fc, *emb]}


def recipe_name(precision: str, tuned: bool, fp16_table: str | None = None) -> str | None:
    """The name `precision_rules` stands for, as `convert.json` records it; for fp16, that of the
    table the script chose (None when it recorded none)."""
    if precision == "fp32":
        return None
    if precision == "fp16":
        chosen = FP16_TABLES.get(fp16_table) if fp16_table is not None else None
        return chosen["recipe"] if chosen is not None else None
    if precision == "int8":
        return INT8_RECIPE
    name = (
        f"{INT4_RECIPE}, embedding table shared with the output projection, convolutions int4 "
        "channelwise"
    )
    return f"readback_{name} (QAT, tuned)" if tuned else name


@dataclass(frozen=True)
class SttConvertRequest:
    model: str
    output_dir: Path
    recipes: tuple[str, ...] = ()
    calibration_data: Path | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    env: envs.StageEnv = field(default_factory=_export_env)

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.calibration_data is not None:
            object.__setattr__(self, "calibration_data", Path(self.calibration_data))
        unknown = [r for r in self.recipes if r not in PRECISIONS]
        if unknown:
            raise SttConvertError(
                f"--recipe {', '.join(unknown)}: a Whisper is converted at {', '.join(PRECISIONS)}"
            )
        if len(set(self.recipes)) != len(self.recipes):
            raise SttConvertError(f"--recipe names a precision twice: {', '.join(self.recipes)}")
        if self.timeout_s < 1:
            raise SttConvertError(f"--timeout-s must be at least 1, got {self.timeout_s}")
        if not stt_dataset.is_stt_model(self.model):
            raise SttConvertError(
                f"--model {self.model} is not a Whisper checkpoint litetune takes"
            )

    @property
    def precisions(self) -> tuple[str, ...]:
        return self.recipes or PRECISIONS


@dataclass
class SttConvertResult:
    request: SttConvertRequest
    checks: CheckSet
    checkpoint: str | None = None
    checkpoint_sha256: dict[str, str] | None = None
    revision: str | None = None
    language: str | None = None
    calibration: dict[str, Any] | None = None
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    script: dict[str, Any] = field(default_factory=dict)
    seconds: float | None = None
    limitations: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "litetune_version": __version__,
            "direction": stt_dataset.DIRECTION,
            "format": FORMAT,
            "outcome": self.outcome.value,
            "model": self.request.model,
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256,
            "revision": self.revision,
            "language": self.language,
            "precisions": list(self.request.precisions),
            "files": self.files,
            "calibration": self.calibration,
            "wrapper": self.script.get("wrapper"),
            "int4": self.script.get("int4"),
            "fp16_table": self.script.get("fp16_table"),
            "versions": self.script.get("versions"),
            "seconds": round(self.seconds, 1) if self.seconds is not None else None,
            "checks": self.checks.as_dict()["checks"],
            "limitations": self.limitations,
        }


def summarise(result: SttConvertResult) -> list[str]:
    lines = [f"outcome: {result.outcome.value}"]
    for precision, entry in result.files.items():
        lines.append(
            f"  {precision}: {entry['path']} ({entry['bytes'] / 1e6:.1f} MB; "
            f"{entry.get('storage') or STORAGE[precision]})"
        )
    for check in result.checks.checks:
        if check.outcome != Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name}: {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    return lines


# --- what the checkpoint is ---------------------------------------------------------------------


def _record(path: Path) -> dict[str, Any] | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(record, dict) and record.get("direction") == stt_dataset.DIRECTION:
        return record
    return None


def tune_record(model: str) -> dict[str, Any] | None:
    """The `litetune.json` `tune` wrote for this checkpoint (beside `model/`, or in it), or None."""
    path = Path(model)
    if not path.is_dir():
        return None
    for place in (path, path.parent):
        record = _record(place / stt_dataset.RECORD_NAME)
        if record is not None and record.get("schema") == stt_dataset.RECORD_SCHEMA:
            return record
    return None


def _clip_groups(clips: Sequence[stt_dataset.Clip]) -> list[list[int]]:
    """The clips' indices in groups, as `prepare` keeps them together: clips that share a
    `group` or the same bytes are one group. Groups are in the order of their first clip."""
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for c in clips:
        clip = root(f"clip:{c.sha256}")
        if c.group is not None:
            parent[root(f"group:{c.group}")] = clip
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(clips):
        groups.setdefault(root(f"clip:{c.sha256}"), []).append(i)
    return list(groups.values())


def tuning_clips(
    split_path: Path,
) -> tuple[list[stt_dataset.Clip], list[stt_dataset.Clip], list[stt_dataset.Clip]]:
    """(clips QAT trains on, clips the tuning fits on, clips both choose their step by), from the
    split's training clips. Their groups (`_clip_groups`) are shuffled by `TUNING["seed"]`; whole
    groups from the end are the ones to choose by, up to `TUNING["choose_rows"]` clips and at most
    half of them all, so that no clip to choose by shares a group with one fitted or trained on.
    The first `TUNING["fit_rows"]` of the others, in that order, are the tuning's to fit on;
    QAT trains on the others too, at most `QAT["max_train_rows"]` of them, drawn by
    `QAT["seed"]`. The clips to choose by and to train on keep the split's order."""
    clips = list(stt_dataset.read_split(split_path).train)
    groups = _clip_groups(clips)
    random.Random(TUNING["seed"]).shuffle(groups)
    choose_n = min(int(TUNING["choose_rows"]), len(clips) // 2)
    chosen: set[int] = set()
    for g in reversed(groups):
        if len(chosen) + len(g) > choose_n:
            continue
        chosen.update(g)
    rest = [i for g in groups for i in g if i not in chosen]
    fit = [clips[i] for i in rest[: int(TUNING["fit_rows"])]]
    choose = [c for i, c in enumerate(clips) if i in chosen]
    train_n = min(len(rest), int(QAT["max_train_rows"]))
    taken = set(random.Random(QAT["seed"]).sample(sorted(rest), train_n))
    train = [c for i, c in enumerate(clips) if i in taken]
    return train, fit, choose


# --- the script that runs in envs.EXPORT -------------------------------------------------------

# What the export script and `convert onnx`'s script share: the export's encoder and decoder over
# the checkpoint's own modules, and QAT with the tuning after it (`tuned_grids`). It reads the
# names `WINDOW`, `SAMPLE_RATE`, `MAX_TOKENS`, `PROMPT_TOKENS`, `END_TOKEN` and `NEG`, and
# `clip_samples` (`stt_dataset.CLIP_SOURCE`), which the script including it defines.
TUNE_SOURCE: Final = r'''
import time

# litert-quantizer 0.12.0's smallest range (`min_bound` in uniform_quantize_tensor.py): a channel
# whose weights are all 0 gets this over 7 for its scale.
CONV_MIN_BOUND = 1e-9


def attention(m, x, kv, mask, heads):
    import torch
    b, t, d = x.shape
    hd = d // heads
    q = m.q_proj(x).view(b, t, heads, hd).transpose(1, 2)
    k = m.k_proj(kv).view(b, kv.shape[1], heads, hd).transpose(1, 2)
    v = m.v_proj(kv).view(b, kv.shape[1], heads, hd).transpose(1, 2)
    s = (q @ k.transpose(-1, -2)) * (hd ** -0.5)
    if mask is not None:
        s = s + mask
    o = torch.softmax(s, dim=-1) @ v
    return m.out_proj(o.transpose(1, 2).reshape(b, t, d))


def wrappers(model):
    import torch
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.e = model.model.encoder
            self.heads = model.config.encoder_attention_heads

        def forward(self, mel):
            e = self.e
            x = nn.functional.gelu(e.conv1(mel))
            x = nn.functional.gelu(e.conv2(x)).permute(0, 2, 1)
            x = x + e.embed_positions.weight[: x.shape[1]]
            for layer in e.layers:
                h = layer.self_attn_layer_norm(x)
                x = x + attention(layer.self_attn, h, h, None, self.heads)
                x = x + layer.fc2(nn.functional.gelu(layer.fc1(layer.final_layer_norm(x))))
            return e.layer_norm(x)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = model.model.decoder
            self.proj = model.proj_out
            self.heads = model.config.decoder_attention_heads

        def forward(self, hidden, ids, mask):
            d = self.d
            x = d.embed_tokens(ids) + d.embed_positions.weight[: ids.shape[1]]
            for layer in d.layers:
                h = layer.self_attn_layer_norm(x)
                x = x + attention(layer.self_attn, h, h, mask, self.heads)
                h = layer.encoder_attn_layer_norm(x)
                x = x + attention(layer.encoder_attn, h, hidden, None, self.heads)
                x = x + layer.fc2(nn.functional.gelu(layer.fc1(layer.final_layer_norm(x))))
            return self.proj(d.layer_norm(x))

    return Encoder().eval(), Decoder().eval()


def app_mask(torch, length):
    """The app's additive mask for `length` fed tokens: causal, and padding columns masked."""
    m = torch.full((MAX_TOKENS, MAX_TOKENS), NEG)
    for i in range(MAX_TOKENS):
        m[i, : min(i, length - 1) + 1] = 0.0
    return m[None, None]


def fold(torch, norm, linears):
    """A LayerNorm's scale and shift moved into the fully connected weights it feeds: the
    converter folds the scale into those weights itself, column by column, which takes them off
    the int4 grid; folded here first, the file holds the weights QAT and the tuning write."""
    g, b = norm.weight.detach().clone(), norm.bias.detach().clone()
    for lin in linears:
        w = lin.weight.detach()
        bias = lin.bias.detach() if lin.bias is not None else torch.zeros(w.shape[0])
        lin.bias = torch.nn.Parameter(bias + w @ b, requires_grad=False)
        lin.weight = torch.nn.Parameter(w * g[None, :], requires_grad=False)
    norm.weight = torch.nn.Parameter(torch.ones_like(g), requires_grad=False)
    norm.bias = torch.nn.Parameter(torch.zeros_like(b), requires_grad=False)


def fold_norms(torch, enc, dec):
    with torch.no_grad():
        for layer in enc.e.layers:
            a = layer.self_attn
            fold(torch, layer.self_attn_layer_norm, [a.q_proj, a.k_proj, a.v_proj])
            fold(torch, layer.final_layer_norm, [layer.fc1])
        for layer in dec.d.layers:
            a = layer.self_attn
            fold(torch, layer.self_attn_layer_norm, [a.q_proj, a.k_proj, a.v_proj])
            fold(torch, layer.encoder_attn_layer_norm, [layer.encoder_attn.q_proj])
            fold(torch, layer.final_layer_norm, [layer.fc1])


def all_linears(torch, enc, dec):
    linears = {}
    for prefix, root in (("encoder", enc.e.layers), ("decoder", dec.d.layers)):
        for name, module in root.named_modules():
            if isinstance(module, torch.nn.Linear):
                linears["%s.layers.%s" % (prefix, name)] = module
    linears["proj_out"] = dec.proj
    return linears


def int4_modules(torch, enc, dec):
    """Every module whose weight the int4 file holds at int4: the fully connected ones
    (`all_linears`) and the encoder's two convolutions (`conv_grid`)."""
    modules = all_linears(torch, enc, dec)
    modules["encoder.conv1"] = enc.e.conv1
    modules["encoder.conv2"] = enc.e.conv2
    return modules


def is_conv(name):
    return name in ("encoder.conv1", "encoder.conv2")


def conv_scale(s):
    """A channelwise scale the quantizer finds again from the weights on its grid: litert-quantizer
    takes max |w| / 7 at float32 for each output channel, and the largest code of a channel is 7,
    so its scale has to be what float32 gives for (7 s) / 7; a scale that is not is moved to the
    one it gives, which is."""
    import numpy as np

    s = np.asarray(s, np.float32)
    for _ in range(4):
        back = (np.maximum(np.float32(7) * s, np.float32(CONV_MIN_BOUND)) / np.float32(7))
        back = back.astype(np.float32)
        if np.array_equal(back, s):
            return s
        s = back
    raise ValueError("a convolution scale does not settle on one the quantizer reads back")


def conv_grid(w):
    """`w` (O, C, K) on the convolutions' int4 grid: one symmetric scale per output channel,
    max |w| / 7 at float32 (`conv_scale`), integers -8..7. Returns (codes, scales)."""
    import numpy as np

    w = np.asarray(w, np.float32)
    amax = np.abs(w.reshape(w.shape[0], -1)).max(axis=1)
    s = conv_scale(np.maximum(amax, np.float32(CONV_MIN_BOUND)) / np.float32(7))
    q = np.clip(np.rint(w / s[:, None, None]), -8, 7).astype(np.int8)
    return q, s


def grid_values(core, name, q, s):
    """A grid's float values: block-32 for a fully connected weight, channelwise for a
    convolution."""
    import numpy as np

    if is_conv(name):
        return (np.asarray(q, np.float32) * np.asarray(s, np.float32)[:, None, None]).astype(
            np.float32)
    return core.dequantize(q, s).astype(np.float32)


def grid_of(core, name, w):
    """(codes, scales, blocks repaired) of `w` on its grid, rounded to nearest."""
    import numpy as np

    if is_conv(name):
        q, s = conv_grid(w)
        return q, s, 0
    q, s = core.rtn(w, clip=False)
    q, changed = core.make_recoverable(q, s, w)
    return q, s.astype(np.float32), changed


def write_grids(torch, core, linears, grids):
    """Each grid's values written into its module's own weight, in place: the output
    projection's weight is the embedding table's, and stays one tensor. Returns the values."""
    on_grid = {}
    with torch.no_grad():
        for name, (q, s) in grids.items():
            values = grid_values(core, name, q, s)
            linears[name].weight.copy_(torch.from_numpy(values))
            on_grid[name] = values
    return on_grid


def causal(torch, length):
    return torch.full((length, length), NEG).triu(1)[None, None]


def tune_int4(torch, core, enc, dec, teacher_enc, teacher, processor, tok, modules, grids, tuning,
              language, progress):
    """The grids' integers kept; one gain on every block's scale (every channel's, for a
    convolution) and the bias of every int4 layer trained toward the float model's next-token
    distributions (`teacher`, which hears the float encoder `teacher_enc`; KL(float || int4) from
    the last prompt token on), the int4 encoder computing every step. Returns (grids, report);
    the grids are the ones given when the tuning is not kept."""
    import random
    import numpy as np

    F = torch.nn.functional
    fit_clips, choose_clips = tuning["fit"], tuning["choose"]
    report = {"fit_rows": len(fit_clips), "choose_rows": len(choose_clips), "tuned": False}
    if len(fit_clips) < tuning["min_fit_rows"] or len(choose_clips) < tuning["min_choose_rows"]:
        report["reason"] = ("%d clips to fit on and %d to choose the step by; the tuning takes "
                            "at least %d and %d" % (len(fit_clips), len(choose_clips),
                                                    tuning["min_fit_rows"],
                                                    tuning["min_choose_rows"]))
        return grids, report
    started = time.time()
    dev = dec.proj.weight.device
    for p in [*teacher.parameters(), *teacher_enc.parameters(), *dec.parameters(),
              *enc.parameters()]:
        p.requires_grad_(False)

    def mel_of(clip):
        samples = clip_samples(clip["audio"], clip["sha256"])
        window = np.zeros(WINDOW, np.float32)
        window[: len(samples)] = samples
        return torch.from_numpy(processor.feature_extractor(
            window, sampling_rate=SAMPLE_RATE, return_tensors="np").input_features)

    def ids_of(clip):
        lang = clip.get("language") or language
        prompt = [tok.convert_tokens_to_ids(t.replace("{language}", lang)) for t in PROMPT_TOKENS]
        y = prompt + tok.encode(" " + clip["completion"].strip(), add_special_tokens=False)
        y = y[: MAX_TOKENS - 1] + [tok.convert_tokens_to_ids(END_TOKEN)]
        return torch.tensor([y[:-1]]), len(prompt) - 1

    clips = list(fit_clips) + list(choose_clips)
    rows = []
    with torch.no_grad():
        for c in clips:
            mel = mel_of(c)
            ids, start = ids_of(c)
            # The clip is kept, not its mel: the int4 encoder hears the float32 mel the
            # feature extractor gives, computed again each time.
            rows.append({"clip": c, "float": teacher_enc(mel.to(dev)).half().cpu(), "ids": ids,
                         "start": start})
    fit, choose = rows[: len(fit_clips)], rows[len(fit_clips):]
    report["rows_seconds"] = time.time() - started

    integers = {n: torch.from_numpy(np.asarray(q, np.float32)).to(dev)
                for n, (q, _) in grids.items()}
    scales = {n: torch.from_numpy(np.asarray(s, np.float32)).to(dev)
              for n, (_, s) in grids.items()}
    gains = {n: torch.nn.Parameter(torch.ones_like(s)) for n, s in scales.items()}
    biases = [modules[n].bias for n in grids if modules[n].bias is not None]
    for b in biases:
        b.requires_grad_(True)
    trainable = list(gains.values()) + biases
    weights = {n: modules[n].weight for n in grids}
    tied = dec.d.embed_tokens.weight is dec.proj.weight

    def place():
        for n in grids:
            if is_conv(n):
                w = integers[n] * (scales[n] * gains[n])[:, None, None]
            else:
                w = integers[n] * (scales[n] * gains[n]).repeat_interleave(core.GROUP, dim=1)
            for m in [modules[n]] + ([dec.d.embed_tokens] if n == "proj_out" and tied else []):
                del m.weight
                m.weight = w

    def kl_of(r):
        ids = r["ids"].to(dev)
        mask = causal(torch, ids.shape[1]).to(dev)
        with torch.no_grad():
            t = teacher(r["float"].to(dev).float(), ids, mask)[0, r["start"]:]
        s = dec(enc(mel_of(r["clip"]).to(dev)), ids, mask)[0, r["start"]:]
        return F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), log_target=True,
                        reduction="sum")

    def kl_of_count(r):
        return r["ids"].shape[1] - r["start"]

    def choose_kl():
        with torch.no_grad():
            place()
            return float(sum(float(kl_of(r)) / kl_of_count(r) for r in choose) / len(choose))

    def state():
        return [t.detach().clone() for t in trainable]

    initial = state()
    first = choose_kl()
    best = {"kl": first, "step": 0, "state": initial}
    history = [[0, first]]
    report.update(kl_before=first, history=history)
    progress(report)
    opt = torch.optim.Adam(trainable, lr=tuning["phases"][0][1])
    rng, step = random.Random(tuning["seed"]), 0
    for steps, lr in tuning["phases"]:
        for group in opt.param_groups:
            group["lr"] = lr
        for _ in range(steps):
            step += 1
            batch = rng.sample(fit, tuning["batch"])
            count = sum(kl_of_count(r) for r in batch)
            opt.zero_grad()
            # One clip's graph at a time: the int4 encoder's activations of a whole batch do not
            # fit beside each other; the gradients add up to the batch's mean.
            for r in batch:
                place()
                (kl_of(r) / count).backward()
            opt.step()
            if step % tuning["check_every"] == 0:
                k = choose_kl()
                history.append([step, k])
                if k < best["kl"]:
                    best = {"kl": k, "step": step, "state": state()}
                report["seconds"] = time.time() - started
                progress(report)
    gain = (first - best["kl"]) / first if first > 0 else 0.0
    keep = gain >= tuning["min_gain"]
    with torch.no_grad():
        for t, v in zip(trainable, best["state"] if keep else initial):
            t.copy_(v)
    for b in biases:
        b.requires_grad_(False)
    # The modules take their own weights back (the table and the projection one tensor again).
    for n, w in weights.items():
        for m in [modules[n]] + ([dec.d.embed_tokens] if n == "proj_out" and tied else []):
            del m.weight
            m.weight = w
    report.update(kl_kept=best["kl"] if keep else first, step_kept=best["step"] if keep else 0,
                  gain=gain, tuned=keep, seconds=time.time() - started)
    if not keep:
        report["reason"] = ("the held-back KL came %.1f%% nearer, under the %.0f%% the tuning "
                            "takes" % (100 * gain, 100 * tuning["min_gain"]))
        return grids, report
    tuned, repaired = {}, 0
    for n, (q, s) in grids.items():
        moved = (scales[n] * gains[n]).detach().cpu().numpy()
        if is_conv(n):
            tuned[n] = (q, conv_scale(moved))
            continue
        s2 = core.stored_scale(moved)
        q2, changed = core.make_recoverable(q, s2, None)
        repaired += changed
        tuned[n] = (q2, s2.astype(np.float32))
    report["blocks_made_recoverable"] = repaired
    return tuned, report


def training_device(torch):
    """Where QAT and the tuning run: a CUDA GPU, else the Mac's GPU (mps), else the CPU. The file
    is exported and quantized on the CPU either way."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fake_int4(torch, core, w):
    """`w` as the file holds it on the int4 grid -- blocks of 32 along a row, the scale max |w| / 7
    stored as the file stores it (a bfloat16 mantissa in float16), integers -8..7 -- with the
    gradient passed to `w` unchanged. `core.rtn(w, clip=False)` gives the same values."""
    rows, cols = w.shape
    b = w.reshape(rows, cols // core.GROUP, core.GROUP)
    amax = b.detach().abs().amax(dim=-1, keepdim=True).clamp(min=float(core.MIN_SCALE))
    s = (amax / core.QMAX).to(torch.bfloat16).to(torch.float16).to(torch.float32)
    safe = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.where(s > 0, torch.clamp(torch.round(b / safe), core.QMIN, core.QMAX), 0.0) * s
    return (b + (q - b).detach()).reshape(rows, cols)


def fake_int4_conv(torch, w):
    """`w` (O, C, K) as the file holds it on the convolutions' int4 grid -- one symmetric scale per
    output channel, max |w| / 7, integers -8..7 -- with the gradient passed to `w` unchanged."""
    amax = w.detach().abs().reshape(w.shape[0], -1).amax(dim=1).clamp(min=CONV_MIN_BOUND)
    s = (amax / 7.0)[:, None, None]
    return w + (torch.clamp(torch.round(w / s), -8.0, 7.0) * s - w).detach()


def int8_input(torch, x, per_row=True):
    """`x` through int8 as the runtime's dynamic kernels quantize a fully connected input (per
    row, asymmetric, the range widened to take 0) or a convolution's (one range for the whole
    tensor), with the gradient passed unchanged."""
    dims = -1 if per_row else tuple(range(1, x.dim()))
    lo = torch.clamp(x.amin(dim=dims, keepdim=True), max=0.0)
    hi = torch.clamp(x.amax(dim=dims, keepdim=True), min=0.0)
    scale = torch.clamp((hi - lo) / 255.0, min=1e-12)
    zero = torch.round(-lo / scale) - 128.0
    q = torch.clamp(torch.round(x / scale) + zero, -128.0, 127.0)
    return x + ((q - zero) * scale - x).detach()


def conv_columns(torch, module, x):
    """A convolution's input `x` (1, C, T) as the rows its weight (O, C, K) multiplies, one per
    output frame: (frames, C * K), in the order of `weight.reshape(O, C * K)`."""
    k, = module.kernel_size
    stride, = module.stride
    pad, = module.padding
    x = torch.nn.functional.pad(x, (pad, pad))
    cols = x.unfold(2, k, stride)  # (1, C, frames, K)
    return cols.permute(0, 2, 1, 3).reshape(-1, x.shape[1] * k)


def gptq_start(torch, core, enc, int4, mels, clip=False):
    """Every int4 weight of the encoder, its fully connected ones and its two convolutions, set
    to GPTQ's values on its grid (block-32 for the fully connected ones, `core.gptq`;
    channelwise for the convolutions, `core.channel_gptq`), each from the Hessian of the inputs
    it takes in the float encoder on `mels`. Returns how many weights it set."""
    import numpy as np

    names = [n for n in int4 if n.startswith("encoder.")]
    hessians, handles = {}, []

    def hook(name):
        module = int4[name]

        def pre(m, inputs):
            x = inputs[0].detach().float()
            rows = conv_columns(torch, m, x) if is_conv(name) else x.reshape(-1, x.shape[-1])
            add = (rows.T @ rows).cpu().double().numpy()  # no float64 on MPS
            hessians[name] = hessians.get(name, 0) + add
            return None
        return module.register_forward_pre_hook(pre)

    handles = [hook(n) for n in names]
    with torch.no_grad():
        for mel in mels:
            enc(mel)
    for h in handles:
        h.remove()
    with torch.no_grad():
        for n in names:
            m = int4[n]
            w = m.weight.detach().float().cpu().numpy()
            if is_conv(n):
                q, sc = core.channel_gptq(w.reshape(w.shape[0], -1), hessians[n])
                v = core.channel_values(q, sc).reshape(w.shape)
            else:
                q, sc = core.gptq(w, hessians[n].astype(np.float32), clip=clip)
                v = core.dequantize(q, sc).astype(np.float32)
            if not np.isfinite(v).all():
                raise ValueError("GPTQ of %s gave values that are not finite" % n)
            m.weight.copy_(torch.from_numpy(v).to(m.weight.device, m.weight.dtype))
    return len(names)


def qat_int4(torch, core, enc, dec, teacher_enc, teacher, processor, tok, int4, tuning, qat,
             language, progress):
    """Quantization-aware training of every int4 weight (`QAT`), the encoder's and its two
    convolutions' with the decoder's: returns (grids, report), the grids (`grid_of`) of the
    weights kept, which are also left in the modules with their biases. With too few clips the
    float weights are rounded to the grid untrained."""
    import random
    import numpy as np

    F = torch.nn.functional
    train_clips, choose_clips = tuning["train"], tuning["choose"]
    report = {"train_rows": len(train_clips), "choose_rows": len(choose_clips), "trained": False}
    tied = dec.d.embed_tokens.weight is dec.proj.weight

    def grids_of():
        out, repaired = {}, 0
        for n, m in int4.items():
            q, s, changed = grid_of(core, n, m.weight.detach().float().cpu().numpy())
            repaired += changed
            out[n] = (q, s)
        report["blocks_made_recoverable"] = repaired
        return out

    if len(train_clips) < qat["min_train_rows"] or len(choose_clips) < tuning["min_choose_rows"]:
        report["reason"] = ("%d clips to train on and %d to choose the step by; QAT takes at least "
                            "%d and %d" % (len(train_clips), len(choose_clips),
                                           qat["min_train_rows"], tuning["min_choose_rows"]))
        return grids_of(), report
    started = time.time()
    dev = dec.proj.weight.device
    for p in [*teacher.parameters(), *teacher_enc.parameters(), *dec.parameters(),
              *enc.parameters()]:
        p.requires_grad_(False)
    act = {"on": False}

    def pre(per_row):
        def hook(module, inputs):
            if act["on"]:
                return (int8_input(torch, inputs[0], per_row),) + tuple(inputs[1:])
            return None
        return hook

    # Every input of an int4 weight through int8, as the runtime's dynamic kernels compute it:
    # the fully connected ones per row, the convolutions' over the whole tensor.
    handles = [m.register_forward_pre_hook(pre(not is_conv(n))) for n, m in int4.items()]
    end = tok.convert_tokens_to_ids(END_TOKEN)

    def mel_of(clip):
        samples = clip_samples(clip["audio"], clip["sha256"])
        window = np.zeros(WINDOW, np.float32)
        window[: len(samples)] = samples
        return torch.from_numpy(processor.feature_extractor(
            window, sampling_rate=SAMPLE_RATE, return_tensors="np").input_features).to(dev)

    def row_of(clip):
        lang = clip.get("language") or language
        prompt = [tok.convert_tokens_to_ids(t.replace("{language}", lang)) for t in PROMPT_TOKENS]
        y = prompt + tok.encode(" " + clip["completion"].strip(), add_special_tokens=False)
        y = y[: MAX_TOKENS - 1] + [end]
        with torch.no_grad():
            float_hidden = teacher_enc(mel_of(clip)).half().cpu()
        # The clip is kept, not its mel: the int4 encoder hears the float32 mel the feature
        # extractor gives, computed again each step.
        return {"clip": clip, "float": float_hidden, "ids": torch.tensor([y[:-1]]),
                "labels": torch.tensor(y[1:]), "start": len(prompt) - 1}

    # The teacher hears the float encoder's states, held once per clip; the student, the encoder
    # as the file computes it, computed every step.
    train = [row_of(c) for c in train_clips]
    choose = [row_of(c) for c in choose_clips]
    report["rows_seconds"] = time.time() - started

    if qat.get("init") == "gptq":
        mels = [mel_of(r["clip"]) for r in train[: qat["gptq_rows"]]]
        report["init"] = {"method": "gptq", "rows": len(mels),
                          "weights": gptq_start(torch, core, enc, int4, mels,
                                                clip=bool(qat.get("gptq_clip")))}
        report["rows_seconds"] = time.time() - started
    else:
        report["init"] = {"method": "nearest"}

    masters = {n: torch.nn.Parameter(m.weight.detach().clone()) for n, m in int4.items()}
    biased = {n: m.bias for n, m in int4.items() if m.bias is not None}
    biases = list(biased.values())
    for b in biases:
        b.requires_grad_(True)
    trainable = list(masters.values()) + biases
    encoder_params = [masters[n] for n in masters if n.startswith("encoder.")] + [
        b for n, b in biased.items() if n.startswith("encoder.")]
    other_params = [masters[n] for n in masters if not n.startswith("encoder.")] + [
        b for n, b in biased.items() if not n.startswith("encoder.")]

    def place(quantize):
        for n, w in masters.items():
            if not quantize:
                v = w
            elif is_conv(n):
                v = fake_int4_conv(torch, w)
            else:
                v = fake_int4(torch, core, w)
            for m in [int4[n]] + ([dec.d.embed_tokens] if n == "proj_out" and tied else []):
                del m.weight
                m.weight = v

    def loss_of(r, ce):
        ids = r["ids"].to(dev)
        mask = causal(torch, ids.shape[1]).to(dev)
        with torch.no_grad():
            act["on"] = False
            t = teacher(r["float"].to(dev).float(), ids, mask)[0, r["start"]:]
        act["on"] = True
        hidden = enc(mel_of(r["clip"]))
        s = dec(hidden, ids, mask)[0, r["start"]:]
        total = F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), log_target=True,
                         reduction="sum")
        if mse and ce:  # a training step's loss; the held-back KL stays the KL alone
            ref = r["float"].to(dev).float()
            total = total + mse * count_of(r) * ((hidden - ref) ** 2).sum() / (ref ** 2).sum()
        if ce:
            labels = r["labels"][r["start"]:].to(dev)
            total = total + ce * F.cross_entropy(s, labels, reduction="sum")
        return total

    def count_of(r):
        return r["ids"].shape[1] - r["start"]

    mse = float(qat.get("encoder_mse", 0.0))

    def choose_kl():
        with torch.no_grad():
            place(True)
            return float(sum(float(loss_of(r, 0)) / count_of(r) for r in choose) / len(choose))

    def state():
        return [t.detach().clone() for t in trainable]

    first = choose_kl()
    best = {"kl": first, "step": 0, "state": state()}
    history = [[0, first]]
    report.update(kl_before=first, history=history)
    progress(report)
    opt = torch.optim.Adam([
        {"params": encoder_params, "lr": qat["lr"] * qat.get("encoder_lr", 1.0)},
        {"params": other_params, "lr": qat["lr"]},
    ])
    rng, step, since = random.Random(qat["seed"]), 0, 0
    report["stopped"] = "epochs"
    for epoch in range(qat["epochs"]):
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in range(0, len(order) - qat["batch"] + 1, qat["batch"]):
            step += 1
            batch = [train[j] for j in order[i: i + qat["batch"]]]
            count = sum(count_of(r) for r in batch)
            opt.zero_grad()
            # One clip's graph at a time: the encoder's activations of a whole batch do not fit
            # beside each other; the gradients add up to the batch's mean.
            for r in batch:
                place(True)
                (loss_of(r, qat["ce"]) / count).backward()
            opt.step()
            if step % qat["check_every"] == 0:
                k = choose_kl()
                history.append([step, k])
                if k < best["kl"]:
                    best, since = {"kl": k, "step": step, "state": state()}, 0
                else:
                    since += 1
                report.update(steps=step, epochs=epoch + 1, seconds=time.time() - started)
                progress(report)
                if since >= qat["patience"]:
                    report["stopped"] = "patience"
                    break
        if report["stopped"] == "patience":
            break
    if step % qat["check_every"]:
        k = choose_kl()
        history.append([step, k])
        if k < best["kl"]:
            best = {"kl": k, "step": step, "state": state()}
    act["on"] = False
    for h in handles:
        h.remove()
    with torch.no_grad():
        for t, v in zip(trainable, best["state"]):
            t.copy_(v)
    for b in biases:
        b.requires_grad_(False)
    # The modules take the kept float weights as their own (the table and the projection one
    # tensor again).
    for n, w in masters.items():
        weight = torch.nn.Parameter(w.detach().clone(), requires_grad=False)
        for m in [int4[n]] + ([dec.d.embed_tokens] if n == "proj_out" and tied else []):
            del m.weight
            m.weight = weight
    report.update(kl_kept=best["kl"], step_kept=best["step"], steps=step,
                  trained=best["step"] > 0, seconds=time.time() - started)
    if best["step"] == 0:
        report["reason"] = "no check brought the held-back KL below the untrained grid's"
    return grids_of(), report


def tuned_grids(torch, core, enc, dec, processor, tok, calibration, tuning, language, progress,
                cache=None):
    """The int4 grids of every weight the int4 file holds at int4 (`int4_modules`): the fully
    connected ones, the output projection, which is the embedding table, and the encoder's two
    convolutions. The LayerNorms folded first (`fold_norms`), then QAT (`qat_int4`) on
    `calibration`, the clips to train on, then the tuning (`tune_int4`) on its integers. Returns
    (the int4 modules, the same by name, their grids, a report); `progress(key, report)` is called
    with "qat" and "tuning" as each goes. With `cache` (`int4_cache`, a folder), an earlier
    convert's grids, biases and report are read from it when it holds them, and nothing trains;
    otherwise they are written there."""
    import copy

    fold_norms(torch, enc, dec)
    int4 = int4_modules(torch, enc, dec)
    hit = read_int4_cache(cache) if cache else None
    if hit is not None:
        grids, biases, found = hit
        with torch.no_grad():
            for n, b in biases.items():
                int4[n].bias.copy_(torch.from_numpy(b))
        found["cache"] = {"read": cache}
        progress("qat", found["qat"])
        progress("tuning", found["tuning"])
        return int4, dict(int4), grids, found
    # The float model the int4 one is trained toward: its encoder and its decoder, copied before
    # QAT changes either.
    teacher_enc = copy.deepcopy(enc).eval()
    teacher = copy.deepcopy(dec).eval()
    device = training_device(torch)
    found = {"clips": len(calibration), "device": device}
    for m in (enc, dec, teacher_enc, teacher):
        m.to(device)
    grids, found["qat"] = qat_int4(torch, core, enc, dec, teacher_enc, teacher, processor, tok,
                                   int4, {**tuning, "train": calibration}, tuning["qat"],
                                   language, lambda report: progress("qat", report))
    found["weights"] = len(grids)
    found["blocks_made_recoverable"] = found["qat"].get("blocks_made_recoverable", 0)
    grids, found["tuning"] = tune_int4(torch, core, enc, dec, teacher_enc, teacher, processor, tok,
                                       int4, grids, tuning, language,
                                       lambda report: progress("tuning", report))
    for m in (enc, dec):
        m.to("cpu")
    if cache:
        biases = {n: m.bias.detach().float().numpy() for n, m in int4.items()
                  if m.bias is not None}
        write_int4_cache(cache, grids, biases, found)
        found["cache"] = {"written": cache}
    return int4, dict(int4), grids, found


def read_int4_cache(folder):
    """(grids, biases, report) an earlier convert wrote (`write_int4_cache`), or None."""
    import json, os
    import numpy as np
    arrays, report = os.path.join(folder, "int4.npz"), os.path.join(folder, "int4.json")
    if not (os.path.isfile(arrays) and os.path.isfile(report)):
        return None
    with open(report) as f:
        found = json.load(f)
    with np.load(arrays) as z:
        grids = {n: (z["q:" + n], z["s:" + n]) for n in found["names"]}
        biases = {n: z["b:" + n] for n in found["biased"]}
    return grids, biases, found["report"]


def write_int4_cache(folder, grids, biases, found):
    """The grids, the int4 layers' biases and the report, into `folder`, whole or not at all."""
    import json, os, shutil, tempfile
    import numpy as np
    parent = os.path.dirname(folder)
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=parent, prefix=".writing-")
    arrays = {**{"q:" + n: q for n, (q, _) in grids.items()},
              **{"s:" + n: np.asarray(s, np.float32) for n, (_, s) in grids.items()},
              **{"b:" + n: np.asarray(b, np.float32) for n, b in biases.items()}}
    np.savez(os.path.join(tmp, "int4.npz"), **arrays)
    with open(os.path.join(tmp, "int4.json"), "w") as f:
        json.dump({"names": sorted(grids), "biased": sorted(biases), "report": found}, f)
    try:
        os.rename(tmp, folder)
    except OSError:  # another convert wrote it first: theirs stays
        shutil.rmtree(tmp, ignore_errors=True)

'''

# What the export script and verify's LiteRT script share: the Whisper `.litertlm` container
# litert-torch's own ASR export writes (`package_speech2text_model` in litert_torch 0.11.1's
# export_hf/core/litert_lm_builder.py): one `TFLiteModel` section of type
# `tf_lite_encoder_decoder`, the graph with its weights in it; a `Speech2TextMetadata` section;
# the tokenizer as `HF_Tokenizer_Zlib`. The metadata names the model type and the stop token and
# no start tokens, which litert-torch's export adds (`model_ext/whisper/whisper.py`); the
# metadata of litert-community's whisper_tiny_30s_i8 `.litertlm` names the model type alone
# (quoted in flutter_edge_ai_speech's test/litert/stt_litertlm_container_test.dart). The app
# starts a transcription in the language its recognizer is given, and refuses a container whose
# start tokens name any language but English.
CONTAINER_SOURCE: Final = r'''

def container_sections(data):
    """[{"type": its data type's name, "items": its string items, "begin", "end"}] of a
    `.litertlm` file's sections, from its header."""
    from litert_lm_builder import litertlm_header_schema_py_generated as hs
    names = {v: k for k, v in vars(hs.AnySectionDataType).items() if not k.startswith("_")}
    end = int.from_bytes(data[24:32], "little")
    objs = hs.LiteRTLMMetaData.GetRootAs(data[32:end], 0).SectionMetadata()
    out = []
    for i in range(objs.ObjectsLength()):
        o = objs.Objects(i)
        items = {}
        for j in range(o.ItemsLength()):
            kv = o.Items(j)
            if kv.ValueType() == hs.VData.StringValue:
                v = hs.StringValue()
                v.Init(kv.Value().Bytes, kv.Value().Pos)
                items[kv.Key().decode()] = v.Value().decode()
            else:
                items[kv.Key().decode()] = None
        out.append({"type": names.get(o.DataType(), str(o.DataType())), "items": items,
                    "begin": o.BeginOffset(), "end": o.EndOffset()})
    return out


def pack_container(graph, tokenizer_json, stop_id, dest, work):
    """`graph` (a Whisper `.tflite`), its metadata and `tokenizer_json` into `dest`."""
    from litert_lm_builder import litertlm_builder as lb
    from litert_lm_builder.runtime.proto import speech2text_metadata_pb2 as pb
    metadata = pb.Speech2TextMetadata()
    metadata.asr_model_type.whisper.SetInParent()
    metadata.decode_stop_token_id = int(stop_id)
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, "speech2text_metadata.pb")
    with open(path, "wb") as f:
        f.write(metadata.SerializeToString())
    builder = lb.LitertLmFileBuilder()
    builder.add_speech2text_metadata(path)
    builder.add_hf_tokenizer(tokenizer_json)
    builder.add_tflite_model(graph, pb.Speech2TextMetadata.TF_LITE_ENCODER_DECODER)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        builder.build(f, weights_in_model_graph=True)


def tflite_metadata_names(model):
    """The names of a `.tflite` flatbuffer's `Model.metadata` entries (field 6; each entry's
    name is its field 0), where LiteRT's AOT compiler writes its `LiteRtStamp`."""
    import flatbuffers
    from flatbuffers.table import Table
    root = Table(model, flatbuffers.encode.Get(flatbuffers.packer.uoffset, model, 0))
    field = root.Offset(16)
    if not field:
        return []
    names = []
    start = root.Vector(field)
    for i in range(root.VectorLen(field)):
        entry = Table(model, root.Indirect(start + 4 * i))
        name = entry.Offset(4)
        names.append(entry.String(name + entry.Pos).decode() if name else "")
    return names


def read_container(dest, graph=None, tokenizer_json=None, graph_out=None):
    """What `dest` holds, read back from one read of the file: its preamble, its sections and
    whether each lies inside the file, its metadata's fields, its graph's metadata names, and
    whether its graph and tokenizer are `graph`'s and `tokenizer_json`'s bytes. `graph_out`
    receives the graph section from that same read, the bytes `graph_sha256` names."""
    import hashlib, zlib
    from litert_lm_builder.runtime.proto import speech2text_metadata_pb2 as pb
    with open(dest, "rb") as f:
        data = f.read()
    out = {"bytes": len(data), "magic": data[:8].decode("latin-1"),
           "major_version": int.from_bytes(data[8:12], "little")}
    secs = container_sections(data)
    out["sections"] = [{"type": x["type"], "items": x["items"], "bytes": x["end"] - x["begin"]}
                       for x in secs]
    out["sections_in_file"] = all(0 <= x["begin"] <= x["end"] <= len(data) for x in secs)
    for x in secs:
        body = data[x["begin"]:x["end"]]
        if x["type"] == "TFLiteModel":
            out["graph_sha256"] = hashlib.sha256(body).hexdigest()
            out["graph_metadata"] = tflite_metadata_names(body)
            if graph is not None:
                with open(graph, "rb") as f:
                    out["graph_same"] = body == f.read()
            if graph_out is not None:
                with open(graph_out, "wb") as f:
                    f.write(body)
        elif x["type"] == "HF_Tokenizer_Zlib":
            raw = zlib.decompress(body[8:])
            out["tokenizer_size_matches"] = int.from_bytes(body[:8], "little") == len(raw)
            if tokenizer_json is not None:
                with open(tokenizer_json, "rb") as f:
                    out["tokenizer_same"] = raw == f.read()
        elif x["type"] == "Speech2TextMetadataProto":
            m = pb.Speech2TextMetadata.FromString(body)
            fields = {}
            for field, value in m.ListFields():
                if field.name == "asr_model_type":
                    fields[field.name] = value.WhichOneof("model_type")
                elif (field.is_repeated if hasattr(field, "is_repeated")
                      else field.label == field.LABEL_REPEATED):
                    fields[field.name] = list(value)
                elif field.message_type is not None:
                    fields[field.name] = sorted(f.name for f, _ in value.ListFields())
                else:
                    fields[field.name] = value
            out["metadata"] = fields
    return out


def stop_token_of(tokenizer_json):
    """The id `tokenizer_json` gives `<|endoftext|>`, read from the file as the app reads it."""
    import json
    with open(tokenizer_json, encoding="utf-8") as f:
        tokenizer = json.load(f)
    for token in tokenizer.get("added_tokens") or []:
        if token.get("content") == "<|endoftext|>":
            return token.get("id")
    return (tokenizer.get("model") or {}).get("vocab", {}).get("<|endoftext|>")
'''


_EXPORT_SOURCE: Final = (
    r"""
import json, os, shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

REFUSED_EXIT = @REFUSED_EXIT@
WINDOW = @WINDOW@
SAMPLE_RATE = @SAMPLE_RATE@
MAX_TOKENS = @MAX_TOKENS@
MEL_BINS = @MEL_BINS@
FRAMES = @FRAMES@
POSITIONS = @POSITIONS@
PROMPT_TOKENS = @PROMPT_TOKENS@
END_TOKEN = @END_TOKEN@
ENCODE = @ENCODE@
DECODE = @DECODE@
WRAPPER_TOLERANCE = @WRAPPER_TOLERANCE@
NEG = -1e9
"""
    + stt_dataset.CLIP_SOURCE
    + TUNE_SOURCE
    + CONTAINER_SOURCE
    + r'''

def write(path, record):
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1)
    os.replace(path + ".tmp", path)


def export(litert_torch, torch, enc, dec, d_model, path):
    mel = torch.zeros(1, MEL_BINS, FRAMES)
    hidden = torch.zeros(1, POSITIONS, d_model)
    ids = torch.zeros(1, MAX_TOKENS, dtype=torch.int32)
    mask = torch.zeros(1, 1, MAX_TOKENS, MAX_TOKENS)
    edge = litert_torch.signature(ENCODE, enc, (mel,)).signature(
        DECODE, dec, (hidden, ids, mask)).convert()
    edge.export(path)


def quantize(source, dest, rules):
    from litert_quantizer import quantizer, recipe as named

    qt = quantizer.Quantizer(source)
    qt.load_quantization_recipe(rules if isinstance(rules, list) else getattr(named, rules)())
    qt.quantize().export_model(dest, overwrite=True)


def run_file(path, mel, ids, mask):
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=path)
    sigs = it.get_signature_list()
    enc = it.get_signature_runner(ENCODE)
    dec = it.get_signature_runner(DECODE)
    hidden = enc(args_0=mel)["output_0"]
    logits = dec(args_0=hidden, args_1=ids, args_2=mask)["output_0"]
    return sigs, hidden, logits


def tensor_data(model, raw, tensor):
    import numpy as np

    buffer = model.buffers[tensor.buffer]
    if buffer.data is not None and len(buffer.data):
        return np.asarray(buffer.data, dtype=np.uint8)
    if getattr(buffer, "offset", 0) and buffer.offset > 1:
        return np.frombuffer(raw, dtype=np.uint8, offset=buffer.offset, count=buffer.size)
    raise ValueError("no data for tensor %r" % tensor.name)


def int4_weights(path, core):
    """Every int4 block-32 fully connected weight in the file, dequantised; every other fully
    connected weight's name and type; each embedding table, with whether it is int4 block-32
    and whether a fully connected op reads the same buffer; and every convolution's weight, with
    its values in torch's (O, C, K) order when it is int4 channelwise."""
    import numpy as np
    from litert_quantizer.utils import tfl_flatbuffer_utils as tfl

    model = tfl.read_model(path)
    raw = Path(path).read_bytes()
    shipped, other, seen, lookups, convs = [], [], set(), [], []
    for graph in model.subgraphs:
        for op in graph.operators:
            kind = tfl.TFL_OP_CODE_TO_NAME.get(model.operatorCodes[op.opcodeIndex].builtinCode)
            if kind == "EMBEDDING_LOOKUP":
                lookups.append(graph.tensors[op.inputs[1]])
            if kind == "CONV_2D":
                convs.append(conv_weight(model, raw, graph.tensors[op.inputs[1]], core))
            if kind != "FULLY_CONNECTED":
                continue
            tensor = graph.tensors[op.inputs[1]]
            name = tensor.name.decode("utf-8", "replace")
            q = tensor.quantization
            if tensor.buffer in seen:
                continue
            seen.add(tensor.buffer)
            if not block32(tensor):
                other.append({"tensor": name, "type": int(tensor.type)})
                continue
            rows, cols = (int(x) for x in tensor.shape)
            ints = core.unpack_int4(tensor_data(model, raw, tensor), rows * cols)
            st = graph.tensors[q.details.scales]
            dtype = {1: np.float16, 0: np.float32}[int(st.type)]
            scales = np.frombuffer(tensor_data(model, raw, st).tobytes(), dtype=dtype)
            shipped.append((name, core.dequantize(ints.reshape(rows, cols),
                                                  scales.astype(np.float32).reshape(rows, -1))))
    tables = [{"tensor": t.name.decode("utf-8", "replace"), "int4_block32": block32(t),
               "shared": t.buffer in seen} for t in lookups]
    return shipped, other, tables, convs


def conv_weight(model, raw, tensor, core):
    """A CONV_2D weight: its name, type, and, when it is int4 with one scale per output channel,
    its values (O, 1, K, C) in the file given back in torch's (O, C, K) order."""
    import numpy as np

    out = {"tensor": tensor.name.decode("utf-8", "replace"), "type": int(tensor.type),
           "values": None}
    q = tensor.quantization
    shape = [int(x) for x in tensor.shape]
    if tensor.type != 17 or q is None or q.scale is None or len(shape) != 4 or shape[1] != 1:
        return out
    o, _, k, c = shape
    scale = np.asarray(q.scale, np.float32)
    if len(scale) != o or int(q.quantizedDimension) != 0:
        return out
    ints = core.unpack_int4(tensor_data(model, raw, tensor), o * k * c).reshape(o, k, c)
    out["values"] = (ints.astype(np.float32) * scale[:, None, None]).transpose(0, 2, 1)
    return out


def match_convs(convs, on_grid):
    """Each convolution grid the script wrote paired with the file's int4 weight of exactly its
    values: the names paired, and those of either side left over."""
    import numpy as np

    written = {n: v for n, v in on_grid.items() if is_conv(n)}
    paired, left = [], [c["tensor"] for c in convs]
    for n, v in sorted(written.items()):
        hit = next((c for c in convs if c["values"] is not None and c["tensor"] in left
                    and c["values"].shape == v.shape and np.array_equal(c["values"], v)), None)
        if hit is not None:
            paired.append(n)
            left.remove(hit["tensor"])
    return {"paired": paired, "absent": sorted(set(written) - set(paired)), "unpaired": left}


def block32(tensor):
    q = tensor.quantization
    return bool(tensor.type == 17 and q is not None and q.detailsType == 2
                and q.details.blockSize == 32)


def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    result_path = spec["result_out"]
    out = {"stage": "model"}

    def refuse(text):
        out.update(refused=text)
        write(result_path, out)
        sys.exit(REFUSED_EXIT)

    import numpy as np
    import torch
    import transformers
    import litert_torch
    out["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                       "litert_torch": getattr(litert_torch, "__version__", None)}
    try:
        import litert_quantizer
        out["versions"]["litert_quantizer"] = getattr(litert_quantizer, "__version__", None)
    except ImportError:
        pass
    write(result_path, out)
    kw = {"revision": spec["revision"]} if spec.get("revision") else {}
    config = transformers.AutoConfig.from_pretrained(spec["model"], **kw)
    if config.model_type != "whisper" or config.num_mel_bins != MEL_BINS:
        refuse("%s is a %r checkpoint with %s mel bins; the app's Whisper profile takes a "
               "Whisper with %d" % (spec["model"], config.model_type,
                                    getattr(config, "num_mel_bins", None), MEL_BINS))
    if config.max_source_positions != POSITIONS or config.max_target_positions < MAX_TOKENS:
        refuse("%s has %d encoder and %d decoder positions; the app's profile takes %d and %d"
               % (spec["model"], config.max_source_positions, config.max_target_positions,
                  POSITIONS, MAX_TOKENS))
    processor = transformers.WhisperProcessor.from_pretrained(spec["model"], **kw)
    tok = processor.tokenizer
    model = transformers.WhisperForConditionalGeneration.from_pretrained(
        spec["model"], dtype=torch.float32, **kw).eval()
    if spec.get("save_checkpoint"):
        model.save_pretrained(spec["save_checkpoint"])
        processor.save_pretrained(spec["save_checkpoint"])
    enc, dec = wrappers(model)

    out["stage"] = "wrapper"
    write(result_path, out)
    torch.manual_seed(0)
    prompt = [tok.convert_tokens_to_ids(t.replace("{language}", spec["language"]))
              for t in PROMPT_TOKENS]
    mel = torch.randn(1, MEL_BINS, FRAMES)
    ids = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    ids[0, : len(prompt)] = torch.tensor(prompt)
    mask = app_mask(torch, len(prompt))
    with torch.no_grad():
        ref_hidden = model.model.encoder(mel).last_hidden_state
        ref_logits = model(encoder_outputs=(ref_hidden,),
                           decoder_input_ids=ids[:, : len(prompt)]).logits[0]
        hidden = enc(mel)
        logits = dec(ref_hidden, ids, mask)[0, : len(prompt)]
    out["wrapper"] = {
        "encoder_max_abs": float((hidden - ref_hidden).abs().max()),
        "decoder_max_abs": float((logits - ref_logits).abs().max()),
    }
    if max(out["wrapper"].values()) > WRAPPER_TOLERANCE:
        out.update(failed="the export graph differs from transformers by %.3g (encoder) and %.3g "
                   "(decoder), over %g" % (out["wrapper"]["encoder_max_abs"],
                                           out["wrapper"]["decoder_max_abs"], WRAPPER_TOLERANCE))
        write(result_path, out)
        sys.exit(1)
    probe = {
        "mel": mel.numpy(),
        "ids": ids.to(torch.int32).numpy(),
        "mask": mask.numpy(),
        "logits": dec(enc(mel), ids, mask).detach().numpy()[0, : len(prompt)],
    }

    out["stage"] = "export"
    write(result_path, out)
    work = Path(spec["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    float_file = str(work / "float32.tflite")
    started = time.time()
    export(litert_torch, torch, enc, dec, config.d_model, float_file)
    out["export_seconds"] = time.time() - started
    files = {}
    for entry in spec["precisions"]:
        name, rules, dest = entry["precision"], entry["rules"], entry["path"]
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        out["stage"] = "quantize %s" % name
        write(result_path, out)
        started = time.time()
        if name == "fp32":
            shutil.copyfile(float_file, dest)
        elif name == "int4":
            import gptq_core as core
            # Every fully connected weight and both convolutions are int4 (`int4_modules`).
            expected = int4_modules(torch, enc, dec)
            info = {"method": "round_to_nearest" if not spec.get("calibration") else "qat",
                    "fc_expected": sum(1 for n in expected if not is_conv(n)),
                    "conv_expected": sum(1 for n in expected if is_conv(n))}
            if spec.get("calibration"):

                def progress(key, report):
                    info[key] = report
                    write(result_path, out)

                out["int4"] = info
                out["stage"] = "tune int4"
                write(result_path, out)
                linears, int4, grids, found = tuned_grids(
                    torch, core, enc, dec, processor, tok, spec["calibration"], spec["tuning"],
                    spec["language"], progress, spec.get("int4_cache"))
                info.update(found)
                out["stage"] = "quantize int4"
                on_grid = write_grids(torch, core, int4, grids)
                grid_file = str(work / "int4_grid.tflite")
                export(litert_torch, torch, enc, dec, config.d_model, grid_file)
                quantize(grid_file, dest, rules)
                shipped, other, tables, convs = int4_weights(dest, core)
                report = core.match_exact(
                    shipped, {n: v for n, v in on_grid.items() if not is_conv(n)})
                info["match"] = {
                    "pairs": len(report.get("pairs", [])),
                    "unmatched": [u.get("tensor") for u in report.get("unmatched", [])],
                    "absent": report.get("absent", []),
                    "duplicates": len(report.get("duplicates", [])),
                    "fused": len(report.get("fused", [])),
                    "not_int4_block32": other,
                    "convs": match_convs(convs, on_grid),
                }
            else:
                quantize(float_file, dest, rules)
                shipped, other, tables, convs = int4_weights(dest, core)
                info["match"] = {"not_int4_block32": other}
            info["fc_int4_found"] = len(shipped)
            info["conv_int4_found"] = sum(1 for c in convs if c["values"] is not None)
            info["conv_other"] = [{k: c[k] for k in ("tensor", "type")} for c in convs
                                  if c["values"] is None]
            info["tables"] = tables
            out["int4"] = info
        elif name == "fp16":
            # A float32 table, unless that makes the file larger than the fp32 export.
            quantize(float_file, dest, rules["float32"])
            table = {"float32_bytes": os.path.getsize(dest),
                     "fp32_bytes": os.path.getsize(float_file)}
            table["table"] = "float32" if table["float32_bytes"] <= table["fp32_bytes"] else "int8"
            if table["table"] == "int8":
                quantize(float_file, dest, rules["int8"])
            table["bytes"] = os.path.getsize(dest)
            out["fp16_table"] = table
        else:
            quantize(float_file, dest, rules)
        sigs, _, file_logits = run_file(dest, probe["mel"], probe["ids"], probe["mask"])
        files[name] = {
            "seconds": time.time() - started,
            "signatures": {k: {"inputs": sorted(v["inputs"]), "outputs": sorted(v["outputs"])}
                           for k, v in sigs.items()},
            "logits_max_abs": float(np.abs(file_logits[0, : len(prompt)] - probe["logits"]).max()),
            "prompt_argmax_same": bool((file_logits[0, : len(prompt)].argmax(-1)
                                        == probe["logits"].argmax(-1)).all()),
        }
        out["stage"] = "pack %s" % name
        write(result_path, out)
        pack_container(dest, spec["tokenizer_json"], tok.convert_tokens_to_ids(END_TOKEN),
                       entry["container"], str(work / name))
        files[name]["container"] = read_container(entry["container"], dest,
                                                  spec["tokenizer_json"])
        files[name]["container"]["stop_token_id"] = tok.convert_tokens_to_ids(END_TOKEN)
        out["files"] = files
        write(result_path, out)
    out["stage"] = "done"
    write(result_path, out)


main()
'''
)
_FILLED: Final[Mapping[str, Any]] = {
    "@REFUSED_EXIT@": REFUSED_EXIT,
    "@WINDOW@": stt_dataset.WINDOW_SAMPLES,
    "@SAMPLE_RATE@": stt_dataset.SAMPLE_RATE,
    "@MAX_TOKENS@": stt_dataset.MAX_TOKENS,
    "@MEL_BINS@": stt_dataset.MEL_BINS,
    "@FRAMES@": FRAMES,
    "@POSITIONS@": ENCODER_POSITIONS,
    "@PROMPT_TOKENS@": stt_dataset.PROMPT_TOKENS,
    "@END_TOKEN@": stt_dataset.END_TOKEN,
    "@ENCODE@": ENCODE,
    "@DECODE@": DECODE,
    "@WRAPPER_TOLERANCE@": WRAPPER_TOLERANCE,
}


def _filled(source: str, values: Mapping[str, Any]) -> str:
    for key, value in values.items():
        source = source.replace(key, repr(value))
    return source


_EXPORT_SCRIPT: Final = _filled(_EXPORT_SOURCE, _FILLED)


# --- the run ------------------------------------------------------------------------------------


def _add(result: SttConvertResult, events: EventStream, check: Check) -> Check:
    result.checks.add(check)
    events.check(check)
    return check


def environment_check(
    env: envs.StageEnv, auto_provision: bool, events: EventStream, name: str = ENV_CHECK
) -> Check:
    """Whether `env` is ready to run a stage script, provisioning it first when allowed."""
    try:
        if auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 - a provisioning fault is the machine's
        logger.exception("could not provision %s", env.name)
        return Check.unchecked(name, f"environment {env.name!r} could not be built: {exc}")
    if not env.ready:
        return Check.unchecked(name, f"environment {env.name!r} {env.unready_detail}")
    return Check.passed(name, f"{env.name} ({env.identity}) ready at {env.path}")


def claim_output_dir(output_dir: Path, precisions: Sequence[str]) -> OwnedFolder:
    folder = OwnedFolder.claim(
        output_dir,
        OWNER_MARKER,
        files=(stt_dataset.CONVERT_RECORD_NAME, LOG_NAME),
        folders=tuple(PRECISIONS),
    )
    folder.refuse_foreign([stt_dataset.CONVERT_RECORD_NAME, LOG_NAME, *folder.previous])
    return folder


def run_stt_convert(
    request: SttConvertRequest, events: EventStream | None = None
) -> SttConvertResult:
    events = events or EventStream(echo_json=False)
    result = SttConvertResult(request=request, checks=CheckSet(name=f"convert:{request.model}:stt"))
    try:
        folder = claim_output_dir(request.output_dir, request.precisions)
    except (RecordRefused, NotOurs, OSError) as exc:
        raise SttConvertError(f"--output-dir: {exc}") from exc
    events.stage_started("convert", model=request.model, direction=stt_dataset.DIRECTION)
    try:
        _run(request, events, result, folder)
    finally:
        _write_record(result, events, folder)
        try:
            folder.discard_staging()
        except OSError:
            logger.exception("could not remove the staging folder in %s", folder.root)
    events.stage_finished(result.outcome.value, direction=stt_dataset.DIRECTION)
    return result


def _write_record(result: SttConvertResult, events: EventStream, folder: OwnedFolder) -> None:
    try:
        staging = folder.stage()
        payload = jsonfile.finite(result.as_dict())
        (staging / stt_dataset.CONVERT_RECORD_NAME).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        folder.install([stt_dataset.CONVERT_RECORD_NAME])
        folder.record_files(folder.actual())
    except (OSError, RecordRefused, NotOurs, InstallError):
        logger.exception("could not write %s", folder.root / stt_dataset.CONVERT_RECORD_NAME)
        return
    events.artifact(
        str(folder.root / stt_dataset.CONVERT_RECORD_NAME), name=stt_dataset.CONVERT_RECORD_NAME
    )


def _checkpoint(request: SttConvertRequest) -> tuple[str, str | None, dict[str, Any] | None]:
    """(what the script loads, its Hub revision or None, the tune record or None)."""
    record = tune_record(request.model)
    path = Path(request.model)
    if path.is_dir():
        return str(stt_dataset.checkpoint_dir(path)), None, record
    return request.model, stt_dataset.MODELS.get(request.model), None


def _run(
    request: SttConvertRequest,
    events: EventStream,
    result: SttConvertResult,
    folder: OwnedFolder,
) -> None:
    checkpoint, revision, record = _checkpoint(request)
    result.checkpoint, result.revision = checkpoint, revision
    if Path(checkpoint).is_dir() and not (Path(checkpoint) / "tokenizer.json").is_file():
        # Before any export: the container packs the checkpoint's tokenizer.json, and a
        # checkpoint of vocab.json and merges.txt alone has none. A Hub id's is saved by the
        # script.
        _add(
            result,
            events,
            Check.failed(
                MODEL_CHECK,
                f"{checkpoint} has no tokenizer.json, which each .litertlm carries",
            ),
        )
        return
    result.checkpoint_sha256 = stt_dataset.checkpoint_digests(Path(checkpoint))
    result.language = (record or {}).get("language") or stt_dataset.DEFAULT_LANGUAGE
    if record is None:
        result.limitations.append(
            f"{request.model} has no litetune.json from tune: the probe decodes in "
            f"{stt_dataset.DEFAULT_LANGUAGE!r}"
        )

    calibration: list[stt_dataset.Clip] = []
    fit: list[stt_dataset.Clip] = []
    choose: list[stt_dataset.Clip] = []
    if "int4" in request.precisions:
        source = request.calibration_data
        if source is None and record is not None:
            recorded = (record.get("split") or {}).get("path")
            source = Path(recorded) if isinstance(recorded, str) else None
        if source is not None:
            try:
                calibration, fit, choose = tuning_clips(source)
            except (OSError, SttError) as exc:
                raise SttConvertError(f"calibration clips from {source}: {exc}") from exc
            result.calibration = {
                "split": str(source),
                "clips": len(calibration),
                "tuning_clips": {"fit": len(fit), "choose": len(choose)},
            }
        else:
            result.limitations.append(
                "int4: no calibration clips (no split recorded by tune, no --calibration-data); "
                "the weights are rounded to nearest on the int4 grid"
            )

    env_check = _add(result, events, environment_check(request.env, request.auto_provision, events))
    if not env_check.conclusive or env_check.outcome != Outcome.PASSED:
        return

    staging = folder.stage()
    work = staging / "_work"
    shutil.copyfile(int4_gptq.CORE_FILE, staging / int4_gptq.CORE_FILE.name)
    entries = [
        {
            "precision": p,
            "rules": precision_rules(p, tuned=bool(calibration)),
            "path": str(work / p / GRAPH_NAME),
            "container": str(staging / p / FILE_NAME),
        }
        for p in request.precisions
    ]
    tuning = tuning_spec(fit, choose)
    spec = {
        "model": checkpoint,
        "revision": revision,
        "language": result.language,
        "precisions": entries,
        "calibration": [_clip_spec(c) for c in calibration],
        "tuning": tuning,
        "work_dir": str(work),
        "save_checkpoint": str(work / "checkpoint") if not Path(checkpoint).is_dir() else None,
        # The tokenizer the folder carries (`CARRIED`) is the one the container packs.
        "tokenizer_json": str(
            (Path(checkpoint) if Path(checkpoint).is_dir() else work / "checkpoint")
            / "tokenizer.json"
        ),
        "result_out": str(staging / RESULT_NAME),
    }
    cache = int4_cache(result.checkpoint_sha256, calibration, tuning, result.language)
    spec["int4_cache"] = str(cache) if cache and calibration else None
    (staging / SCRIPT_NAME).write_text(_EXPORT_SCRIPT, encoding="utf-8")
    (staging / SPEC_NAME).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    events.note(f"exporting {checkpoint} at {', '.join(request.precisions)}")
    started = time.perf_counter()
    try:
        proc = request.env.run(
            ["python", str(staging / SCRIPT_NAME), str(staging / SPEC_NAME)],
            timeout=request.timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        (staging / LOG_NAME).write_text(_drained(exc), encoding="utf-8")
        _add(
            result,
            events,
            Check.unchecked(
                EXPORT_CHECK,
                f"no result after {request.timeout_s}s (timeout); no file was kept, the "
                f"script's output is in {LOG_NAME}",
            ),
        )
        _keep_log(folder)
        return
    except OSError as exc:
        _add(result, events, Check.unchecked(EXPORT_CHECK, f"the export could not start: {exc}"))
        return
    result.seconds = time.perf_counter() - started
    (staging / LOG_NAME).write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    try:
        loaded = json.loads((staging / RESULT_NAME).read_text(encoding="utf-8"))
        result.script = loaded if isinstance(loaded, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        result.script = {}
    stage = result.script.get("stage")
    stderr = proc.stderr or ""
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _add(
            result,
            events,
            Check.unchecked(
                EXPORT_CHECK,
                f"the export was {reading.describe('the model')}. "
                f"stderr: {_tail(stderr) or 'none'}",
            ),
        )
    elif proc.returncode == REFUSED_EXIT and "refused" in result.script:
        _add(result, events, Check.failed(MODEL_CHECK, str(result.script["refused"])))
    elif proc.returncode != 0 and stage == "model":
        _add(
            result,
            events,
            Check.unchecked(
                MODEL_CHECK, f"the checkpoint could not be loaded: {_tail(stderr) or 'no stderr'}"
            ),
        )
    elif proc.returncode != 0 and stage == "wrapper":
        why = result.script.get("failed") or _tail(stderr) or "no stderr"
        _add(
            result, events, Check.failed(WRAPPER_CHECK, why, observed=result.script.get("wrapper"))
        )
    elif proc.returncode != 0:
        _add(
            result,
            events,
            Check.failed(
                EXPORT_CHECK,
                f"the export script exited {proc.returncode} at its {stage!r} stage: "
                f"{_tail(stderr) or 'no stderr'}",
            ),
        )
    elif stage != "done":
        _add(
            result,
            events,
            Check.unchecked(EXPORT_CHECK, f"the export script exited 0 at its {stage!r} stage"),
        )
    if result.checks.outcome != Outcome.PASSED:
        _keep_log(folder)
        return

    wrapper = result.script.get("wrapper") or {}
    _add(
        result,
        events,
        Check.passed(
            WRAPPER_CHECK,
            f"encoder within {wrapper.get('encoder_max_abs', float('nan')):.2g}, decoder within "
            f"{wrapper.get('decoder_max_abs', float('nan')):.2g} of transformers on one input",
            observed=wrapper,
        ),
    )
    written = result.script.get("files") or {}
    for precision in request.precisions:
        entry = written.get(precision) or {}
        _add(result, events, _signature_check(precision, entry))
        _add(result, events, _container_check(precision, entry.get("container")))
    fp32 = written.get("fp32")
    if fp32 is not None:
        diff = float(fp32.get("logits_max_abs", float("inf")))
        make = Check.passed if diff <= FLOAT_TOLERANCE else Check.failed
        _add(
            result,
            events,
            make(
                PARITY_CHECK,
                f"the fp32 file's logits are within {diff:.2g} of the export graph's on one input "
                f"(tolerance {FLOAT_TOLERANCE:g})",
                observed={"logits_max_abs": diff},
            ),
        )
    if "int4" in request.precisions:
        _add(result, events, _int4_check(result.script.get("int4") or {}))
    if result.checks.outcome != Outcome.PASSED:
        _keep_log(folder)
        return
    _install(request, result, events, folder, staging, checkpoint)


def _clip_spec(clip: stt_dataset.Clip) -> dict[str, Any]:
    return {
        "audio": str(clip.audio),
        "sha256": clip.sha256,
        "completion": clip.text,
        "language": clip.language,
    }


def int4_cache(
    digests: Mapping[str, str] | None,
    calibration: Sequence[stt_dataset.Clip],
    tuning: Mapping[str, Any],
    language: str,
) -> Path | None:
    """The folder of this checkpoint's trained int4 weights (`tuned_grids`), shared by `convert
    litertlm` and `convert onnx`: whichever runs first trains and writes it, the other reads it
    and trains nothing, so both formats hold the same int4 weights. Keyed by the checkpoint's
    digests, the recipe, litetune's version, the training script, the language, the clips (by
    content) and the settings. None for a checkpoint with no local weights to key by."""
    if not digests:
        return None
    clips = lambda cs: [[c["sha256"], c["completion"], c["language"]] for c in cs]  # noqa: E731
    key = {
        "litetune": __version__,
        "recipe": "int4",
        "checkpoint": dict(sorted(digests.items())),
        "script": hashlib.sha256(TUNE_SOURCE.encode()).hexdigest(),
        "language": language,
        "train": [[c.sha256, c.text, c.language] for c in calibration],
        "tuning": {
            **{k: v for k, v in tuning.items() if k not in ("fit", "choose")},
            "fit": clips(tuning.get("fit", [])),
            "choose": clips(tuning.get("choose", [])),
        },
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return envs.litetune_cache_root() / INT4_CACHE_DIR / digest[:40]


def tuning_spec(
    fit: Sequence[stt_dataset.Clip], choose: Sequence[stt_dataset.Clip]
) -> dict[str, Any]:
    """What the script's `tuned_grids` reads as `tuning`: `TUNING`'s settings, its clips, and
    `QAT`'s settings."""
    return {
        **{k: v for k, v in TUNING.items() if k not in ("fit_rows", "choose_rows")},
        "fit": [_clip_spec(c) for c in fit],
        "choose": [_clip_spec(c) for c in choose],
        "qat": dict(QAT),
    }


def _container_check(precision: str, found: Mapping[str, Any] | None) -> Check:
    """The precision's `.litertlm`, read back by the script (`read_container`), against exactly
    what litetune writes, which is inside what the app's container check accepts: the
    `LITERTLM` preamble at version 1 and every section inside the file; one graph section of
    type `tf_lite_encoder_decoder` with its weights in it and no `LiteRtStamp` (the app's NPU
    test), holding the bare file's bytes; one metadata section of at most `METADATA_LIMIT`
    bytes, naming Whisper and the tokenizer's stop token and nothing else; the folder's
    tokenizer. The app accepts more (fields equal to its profile, no tokenizer section)."""
    name = CONTAINER_CHECK.format(precision=precision)
    if not found:
        return Check.failed(name, "the script reports no container for this precision")
    secs = found.get("sections") or []
    problems = []
    if found.get("magic") != "LITERTLM" or found.get("major_version") != 1:
        problems.append(
            f"its preamble is {found.get('magic')!r} version {found.get('major_version')}, "
            "where the app reads LITERTLM version 1"
        )
    if found.get("sections_in_file") is not True:
        problems.append("a section ends past the end of the file")
    names = found.get("graph_metadata")
    if names is None:
        problems.append("the graph's metadata was not read")
    elif "LiteRtStamp" in names:
        # The app reads the stamp LiteRT's AOT compiler writes, and loads NPU builds as bare
        # .tflite files only.
        problems.append("the graph carries a LiteRtStamp: it is compiled for an NPU")
    kinds = [x.get("type") for x in secs]
    for kind in ("TFLiteModel", "Speech2TextMetadataProto", "HF_Tokenizer_Zlib"):
        if kinds.count(kind) != 1:
            problems.append(f"{kinds.count(kind)} {kind} sections, where it takes one")
    others = sorted(
        {k for k in kinds} - {"TFLiteModel", "Speech2TextMetadataProto", "HF_Tokenizer_Zlib"}
    )
    if others:
        problems.append("sections litetune does not write: " + ", ".join(str(k) for k in others))
    for x in secs:
        items = x.get("items") or {}
        if x.get("type") == "TFLiteModel":
            if items.get("model_type") != "tf_lite_encoder_decoder":
                problems.append(f"the graph section's model type is {items.get('model_type')!r}")
            if items.get("backend_constraint"):
                problems.append(f"the graph is bound to {items.get('backend_constraint')!r}")
        if x.get("type") == "Speech2TextMetadataProto" and (x.get("bytes") or 0) > METADATA_LIMIT:
            problems.append(f"the metadata is {x.get('bytes')} bytes, over {METADATA_LIMIT}")
    if found.get("graph_same") is not True:
        problems.append("the graph section is not the file the export wrote")
    if found.get("tokenizer_same") is not True or found.get("tokenizer_size_matches") is not True:
        problems.append("the tokenizer section is not the folder's tokenizer.json")
    metadata = dict(found.get("metadata") or {})
    if metadata.pop("asr_model_type", None) != "whisper":
        problems.append("the metadata does not name Whisper")
    stop = metadata.pop("decode_stop_token_id", None)
    if stop != found.get("stop_token_id"):
        problems.append(
            f"the metadata stops at {stop}, the tokenizer at " f"{found.get('stop_token_id')}"
        )
    if metadata:
        problems.append("the metadata sets " + ", ".join(sorted(metadata)))
    if problems:
        return Check.failed(
            name,
            "the container is not the one the app reads: " + "; ".join(problems),
            observed=dict(found),
        )
    return Check.passed(
        name,
        f"one graph section ({found.get('graph_sha256', '')[:12]}, the file the export wrote), "
        f"Whisper metadata with stop token {stop}, the folder's tokenizer",
        observed=dict(found),
    )


def _signature_check(precision: str, entry: Mapping[str, Any]) -> Check:
    name = SIGNATURE_CHECK.format(precision=precision)
    want = {
        ENCODE: {"inputs": ["args_0"], "outputs": ["output_0"]},
        DECODE: {"inputs": ["args_0", "args_1", "args_2"], "outputs": ["output_0"]},
    }
    found = entry.get("signatures")
    if found is None:
        return Check.unchecked(name, f"the {precision} file was not written")
    if found != want:
        return Check.failed(name, f"signatures {found}, where the app calls {want}")
    observed = {k: entry.get(k) for k in ("logits_max_abs", "prompt_argmax_same", "seconds")}
    diff = entry.get("logits_max_abs")
    if not isinstance(diff, int | float) or not math.isfinite(diff):
        return Check.failed(
            name,
            f"the {precision} file's prompt logits are not finite numbers ({diff!r})",
            observed,
        )
    check = Check.passed(
        name,
        f"{ENCODE} and {DECODE} take and give what the app's Whisper profile calls; the prompt's "
        f"logits are within {diff:.3g} of the float graph's",
        observed=observed,
    )
    if entry.get("prompt_argmax_same") is False:
        check = dataclasses.replace(
            check,
            caveat="the file's first token after the prompt is not the float graph's; verify "
            "measures what that costs",
        )
    return check


def _coverage_problem(info: Mapping[str, Any]) -> str | None:
    """Why the file is not int4 in every weight: its int4 block-32 fully connected weights and
    its int4 channelwise convolutions, counted against the model's (`int4_modules`)."""
    problems = []
    for found, expected, what in (
        ("fc_int4_found", "fc_expected", "int4 block-32 fully connected weights"),
        ("conv_int4_found", "conv_expected", "int4 channelwise convolutions"),
    ):
        want = info.get(expected)
        if not isinstance(want, int) or info.get(found) != want:
            problems.append(f"{info.get(found)} {what} in the file where the model has {want}")
    if info.get("conv_other"):
        problems.append(f"convolutions not int4 channelwise {info.get('conv_other')}")
    return "; ".join(problems) or None


def _table_problem(info: Mapping[str, Any]) -> str | None:
    """Why the file's embedding table is not one int4 block-32 tensor shared with the output
    projection."""
    tables = info.get("tables")
    if not isinstance(tables, list) or len(tables) != 1:
        return f"{tables!r} embedding tables in the file where the decoder has one"
    if not (tables[0].get("int4_block32") and tables[0].get("shared")):
        return (
            f"the embedding table {tables[0].get('tensor')} is not int4 block-32 in the output "
            "projection's buffer"
        )
    return None


def _int4_check(info: Mapping[str, Any]) -> Check:
    coverage = _coverage_problem(info)
    table = _table_problem(info)
    if info.get("method") != "qat":
        other = (info.get("match") or {}).get("not_int4_block32")
        if coverage or other or table:
            problems = [p for p in (coverage, other and f"not_int4_block32 {other}", table) if p]
            return Check.failed(
                INT4_CHECK,
                "the file's weights are not the int4 recipe's: " + "; ".join(problems),
                observed=dict(info),
            )
        return dataclasses.replace(
            Check.passed(
                INT4_CHECK,
                "int4 weights rounded to nearest: the fully connected ones on the block-32 grid, "
                "the convolutions channelwise",
            ),
            caveat="no calibration clips: the int4 weights are not trained on the grid",
        )
    match = info.get("match") or {}
    if not match.get("pairs"):
        return Check.unchecked(
            INT4_CHECK,
            "no int4 weight of the file was paired with one the script wrote",
            dict(info),
        )
    problems = [
        f"{key} {match[key]}"
        for key in ("unmatched", "absent", "not_int4_block32")
        if match.get(key)
    ]
    convs = match.get("convs") or {}
    if convs.get("absent") or convs.get("unpaired") or not convs.get("paired"):
        problems.append(f"convolutions {convs!r}")
    problems += [p for p in (coverage, table) if p]
    if problems:
        return Check.failed(
            INT4_CHECK,
            "the file's int4 weights are not the ones the script wrote: " + "; ".join(problems),
            observed=dict(info),
        )
    qat = info.get("qat") or {}
    tuning = info.get("tuning") or {}
    steps = []
    if qat.get("trained"):
        steps.append(
            f"QAT trained on {info.get('clips')} clips (held-back KL "
            f"{qat.get('kl_before', float('nan')):.4g} -> {qat.get('kl_kept', float('nan')):.4g})"
        )
    if tuning.get("tuned"):
        steps.append(
            f"the tuning moved (held-back KL {tuning.get('kl_before', float('nan')):.4g} -> "
            f"{tuning.get('kl_kept', float('nan')):.4g})"
        )
    how = " and ".join(steps) if steps else "the float weights rounded to the grid"
    once = (
        "; trained by an earlier convert of this checkpoint and read back here"
        if steps and (info.get("cache") or {}).get("read")
        else ""
    )
    check = Check.passed(
        INT4_CHECK,
        f"every one of the {match.get('pairs')} int4 fully connected weights and the "
        f"{len(convs.get('paired') or [])} int4 convolutions in the file equals the one {how} "
        f"gave; the embedding table is the output projection's int4 tensor{once}",
        observed=dict(info),
    )
    caveats = []
    if not qat.get("trained"):
        caveats.append(f"int4 not trained by QAT: {qat.get('reason') or 'QAT did not run'}")
    if not tuning.get("tuned"):
        caveats.append(f"int4 not tuned: {tuning.get('reason') or 'the tuning did not run'}")
    if caveats:
        check = dataclasses.replace(check, caveat="; ".join(caveats))
    return check


def _drained(exc: subprocess.TimeoutExpired) -> str:
    """What a timed-out script wrote before it was stopped (`envs` drains it into `exc`)."""
    parts = []
    for out in (exc.output, exc.stderr):
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        parts.append(out or "")
    return "".join(parts)


def _keep_log(folder: OwnedFolder) -> None:
    try:
        folder.install([LOG_NAME])
    except (OSError, RecordRefused, NotOurs, InstallError):
        logger.exception("could not keep %s", LOG_NAME)


def _install(
    request: SttConvertRequest,
    result: SttConvertResult,
    events: EventStream,
    folder: OwnedFolder,
    staging: Path,
    checkpoint: str,
) -> None:
    source = Path(checkpoint) if Path(checkpoint).is_dir() else staging / "_work" / "checkpoint"
    names: list[str] = []
    for precision in request.precisions:
        for carried in CARRIED:
            if (source / carried).is_file():
                shutil.copyfile(source / carried, staging / precision / carried)
                names.append(f"{precision}/{carried}")
        names.append(f"{precision}/{FILE_NAME}")
    stale = [k for k in folder.previous if k.split("/")[0] in PRECISIONS and k not in names]
    try:
        folder.remove_owned(stale)
        folder.install([*names, LOG_NAME])
        folder.record_files(folder.actual())
    except (OSError, RecordRefused, NotOurs, InstallError) as exc:
        _add(
            result, events, Check.unchecked(FOLDER_CHECK, f"the files could not be moved in: {exc}")
        )
        return
    table = (result.script.get("fp16_table") or {}).get("table")
    for precision in request.precisions:
        path = request.output_dir / precision / FILE_NAME
        result.files[precision] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": stt_dataset.sha256_file(path),
            "graph_sha256": ((result.script.get("files") or {}).get(precision) or {})
            .get("container", {})
            .get("graph_sha256"),
            "recipe": recipe_name(
                precision, tuned=bool((result.calibration or {}).get("clips")), fp16_table=table
            ),
            "storage": FP16_TABLES[str(table)]["storage"]
            if precision == "fp16" and table in FP16_TABLES
            else STORAGE[precision],
        }
        events.artifact(str(path), name=f"{precision}/{FILE_NAME}")
    _add(
        result,
        events,
        Check.passed(
            FOLDER_CHECK,
            f"{len(request.precisions)} folders in {request.output_dir}, each a {FILE_NAME} "
            "with the checkpoint's tokenizer beside it",
        ),
    )
