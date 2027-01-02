"""`convert litertlm` and `convert tflite` for a Whisper checkpoint: the `.litertlm`
flutter_edge_ai_speech is given, whose graph it copies out and runs, or that graph as a bare
`.tflite`.

`litetune convert litertlm --model T --output-dir C` and `litetune convert tflite --model T
--output-dir C` land here when `--model` is a Whisper (`stt_dataset.is_stt_model`: a `tune`
output, a folder of one, or one of `stt_dataset.MODELS`). Both run the same export, with the same
int4 weights (`int4_cache`); they differ only in what each precision folder holds
(`SttConvertRequest.fmt`, `FILE_NAMES`).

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

**The bare file.** `convert tflite` writes `C/<precision>/model.tflite` (`GRAPH_NAME`) instead:
the graph the container would hold, copied from the export as it is, read back and required to be
that file's bytes with no `LiteRtStamp` (`GRAPH_CHECK`), with the same tokenizer and processor
files beside it, for an app that loads the `.tflite` with LiteRT's CompiledModel.

**Precisions** (`PRECISIONS`), each a set of litert-quantizer 0.12.0 rules:

- `fp32`: the export as it is.
- `fp16`: fully connected weights stored as float16 and the embedding table float32
  (`FP16_TABLES`), or int8 channelwise when a float32 table makes the file larger than the fp32
  export (`fp16_rules`; the Metal GPU delegate refuses a float16 table, and litert-torch does
  not convert a float16 gather).
- `int8`: `INT8_RECIPE`, the quantizer's dynamic int8 (its weight-only int8 file is refused by
  the Metal GPU delegate: "Failed to modify graph with delegate", 2026-12-26).
- `int4`: every fully connected weight of the encoder and the decoder int4 in blocks of 32, and
  the output projection, which is the embedding table, int8 with one scale per row, the table in
  the same buffer, which the lookup reads (`int4_rules`); the convolutions, the position tables,
  the norms and the biases float32. Quantization-aware training (`QAT`, `qat_int4` in the
  script) trains every quantized weight and its bias as float weights seen through the grid the
  file holds it on and through the int8 inputs the runtime's dynamic kernels compute, toward the
  float model's next-token distributions on the training clips the checkpoint's
  `litetune.json` records, or `--calibration-data`; it keeps the step whose KL on clips it never
  trains on is lowest. Then the tuning (`TUNING`, `tune_int4` in the script) keeps those
  integers and trains one gain on every block's scale (every row's, for the output projection)
  and those layers' biases, and is kept only where it brings the held-back KL
  `TUNING["min_gain"]` nearer. The file is read back from those weights
  (`recipes.readback_definition`), and every quantized weight in it is required to equal one the
  script wrote, value for value, the table to be the output projection's int8 tensor, and every
  other weight float32 (`INT4_CHECK`).
  Each LayerNorm's scale and shift is moved into the weights it feeds first (`fold` in the
  script): the converter folds the scale into them itself, column by column, which would take the
  trained weights off the grid; for the same reason QAT and the tuning leave the LayerNorms alone.
  Without calibration clips the quantizer rounds the weights to nearest on the same grids, with a
  caveat on the check.

`C/convert.json` records the run: its format, the checkpoint and its digests, the language it
was tuned for, each file's sha256, its graph's, and the rules it was quantized with.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from litetune import devices, envs, int4_gptq, jsonfile, recipes, stt_dataset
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
TFLITE_FORMAT: Final = "tflite"
# Each precision folder's model: for `convert litertlm`, the `.litertlm` container
# (`CONTAINER_SOURCE`) holding the graph, its `Speech2TextMetadata` and the tokenizer; for
# `convert tflite`, the graph itself, the bare `.tflite`. The graph is made in the work folder
# either way, and packed or copied as it is.
FILE_NAME: Final = "model.litertlm"
GRAPH_NAME: Final = "model.tflite"
FILE_NAMES: Final[Mapping[str, str]] = {FORMAT: FILE_NAME, TFLITE_FORMAT: GRAPH_NAME}
OWNER_MARKER: Final = ".litetune-convert-stt-run"
SCRIPT_NAME: Final = "stt_export_script.py"
SPEC_NAME: Final = "stt_export_spec.json"
RESULT_NAME: Final = "stt_export_result.json"
LOG_NAME: Final = "export.log"
# A cold int4 convert trains: QAT up to `QAT["max_steps"]` steps, then the tuning. Whisper-base
# on an L4 took 2.5 s a step and 721 s to tune (2026-12-31, two other builds beside it): 2000
# steps are about 1.4 h of it.
DEFAULT_TIMEOUT_S: Final = 8 * 3600

# The signatures, inputs and outputs the app's Whisper profile calls (module docstring).
ENCODE: Final = "encode"
DECODE: Final = "decode"
FRAMES: Final = 3000
ENCODER_POSITIONS: Final = 1500

PRECISIONS: Final = ("fp32", "fp16", "int8", "int4")
INT8_RECIPE: Final = "dynamic_wi8_afp32"
# The int4 file (`int4_rules`): every fully connected weight at litert-quantizer's int4 in blocks
# of 32, the fully connected rule of `_EMB8_RECIPE`, but the output projection, which is the
# embedding table and is held with it at int8 per row, that recipe's embedding rule: the two ops
# are given the same int8 parameters, so the quantizer keeps one buffer for both
# (params_generator.py:414-466, `_compatible_tensor_params` at :532-564). The convolutions, the
# position tables, the norms and the biases stay float32: no rule names their ops.
# litert-quantizer matches a rule against the op's output names joined by ";" (the output
# projection's is "decode_output_0_output;"), so no pattern is anchored at its end.
HEAD_SCOPE: Final = r"^decode_output_0_output;"
# The fp16 file's embedding table. LiteRT 2.4.1's Metal delegate refuses a float16 one
# ("EMBEDDING_LOOKUP: Empty quantization params"), so the table stays float32, the fully
# connected rules of litetune's weight_only_wf16_afp32 alone, and the output projection, which in
# the fp32 export reads the table's buffer, kept float32 to go on reading it (`fp16_rules`; the
# script reads both files back, `FP16_CHECK`). Where the float32 table makes the file larger than
# the fp32 export, the table is int8 channelwise, the embedding rule of `dynamic_wi4b32_emb8_afp32`.
# On FLEURS Swahili the int8 table cost word error rate above noise on whisper-base and the float32
# one did not (MEASUREMENTS.md, *Where Whisper's int4 loss comes from*).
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
        "int4 fully connected weights in blocks of 32; embedding table int8 per row, shared with "
        "the output projection; convolutions, position tables, norms and biases float32"
    ),
}
# The tuning after QAT (`tune_int4` in the script): one gain on every int4 block's scale and on
# every row's of the output projection, and the bias of every one of those layers, trained toward
# the float model's next-token distributions (KL) on training clips, some to fit on and others,
# never fitted by it or by QAT, to choose the step by.
# The numbers are `int4_tune.TUNING`'s; each phase is (steps, learning rate) at a constant rate.
# Every `check_every` steps the held-back KL is measured with the weights as the file stores them
# (scales rounded, blocks made readable), and the step of the lowest is kept; a tuning that does
# not bring it `min_gain` nearer is not kept, and the file holds QAT's weights.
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
# outside the groups the tuning's `choose` ones are in (`tuning_clips`). Every weight the int4
# file quantizes -- the fully connected ones of the encoder and the decoder and the output
# projection, which is one tensor with the embedding table -- and those layers' biases are
# trained as float weights seen through the grid the file holds them on (blocks of 32 with the
# scale max |w| / 7 as the file stores it, integers -8..7; for the output projection one scale
# max |w| / 127 per row, integers -127..127) and with every input of those weights through int8,
# as the runtime's dynamic kernels compute them; the gradient passes both roundings unchanged
# (straight-through).
# The float model's encoder states are computed once per clip, the int4 encoder's every step. The
# loss is the KL to the float model's next-token distributions plus `ce` times the transcript's
# cross-entropy; Adam at `lr`, `batch` clips a step.
# Every `check_every` steps, and after the last step, the KL on the `choose` clips is measured; the
# weights kept are those of the lowest (step 0, the float weights rounded to the grid, included);
# training stops after `patience` checks without a lower one, after `epochs` passes over the
# clips, or after `max_steps` steps where that is given, so the training's length does not grow
# with the clips. At most `max_train_rows` clips are trained on: QAT holds the float encoder's
# states of every one in memory (1500 positions x the model's width at float16, 2.3 MB a clip
# for small).
# Under `envs.litetune_cache_root()`: one folder per checkpoint and training (`int4_cache`).
INT4_CACHE_DIR: Final = "stt-int4"
QAT: Final[Mapping[str, Any]] = {
    "lr": 1e-5,
    "batch": 8,
    "ce": 0.2,
    "check_every": 100,
    "patience": 5,
    "epochs": 14,
    "max_steps": 2000,
    "min_train_rows": 64,
    "max_train_rows": 3000,
    "seed": 3,
    # The encoder's int4 weights start from GPTQ's integers (`gptq_start`) rather than from the
    # nearest ones, on the inputs of this many training clips.
    "init": "gptq",
    "gptq_rows": 128,
    # The encoder's weights and biases train at this multiple of `lr`.
    "encoder_lr": 3.0,
}
# The largest difference allowed between the wrapper's outputs and transformers' on one input.
WRAPPER_TOLERANCE: Final = 1e-3
# The additive mask value the export's and the training's attention use for a hidden position.
ATTENTION_NEG: Final = -1e9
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
FP16_CHECK: Final = "stt litert fp16 table"
FOLDER_CHECK: Final = "stt litert folders"
CONTAINER_CHECK: Final = "stt litertlm container {precision}"
GRAPH_CHECK: Final = "stt tflite graph {precision}"
# The largest metadata section the app reads (`stt_litertlm_container.dart` in
# flutter_edge_ai_speech).
METADATA_LIMIT: Final = 64 * 1024

REFUSED_EXIT: Final = 3
# How a convert that would have to train int4 where it may not says so (`training_placement`).
TRAINING_REFUSED: Final = "int4 training was not attempted"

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
    """The int4 rules, `_EMB8_RECIPE`'s readback rules (`recipes.readback_definition`): every
    fully connected weight at block-32 int4, read back from weights QAT and the tuning put on the
    grid, or rounded to nearest without calibration clips; the embedding lookup at int8 per row;
    and after them the output projection (`HEAD_SCOPE`) at that same int8, whose min-max
    rounding gives back weights already on its grid (`head_grid` in the script). litert-quantizer
    takes the last rule whose scope matches an op (`recipe_manager.py:166-183`)."""
    # The language model's head rule is left out: Whisper scopes its own (`HEAD_SCOPE`).
    rules = recipes.without_head_rule(recipes.readback_definition(_EMB8_RECIPE))
    fc = [r for r in rules if r.get("operation") == "FULLY_CONNECTED"]
    table = [r for r in rules if r.get("operation") == "EMBEDDING_LOOKUP"]
    if len(fc) != 1 or len(table) != 1:
        raise SttConvertError(f"litetune's recipes no longer hold the rules of {_EMB8_RECIPE}")
    algorithm = fc[0]["algorithm_key"] if tuned else "min_max_uniform_quantize"
    int4 = {**fc[0], "algorithm_key": algorithm}
    head = {
        **table[0],
        "regex": HEAD_SCOPE,
        "operation": "FULLY_CONNECTED",
        "op_config": {
            **table[0]["op_config"],
            "weight_tensor_config": dict(table[0]["op_config"]["weight_tensor_config"]),
        },
    }
    return [int4, table[0], head]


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


def training_placement(
    env: envs.StageEnv, events: EventStream, limitations: list[str]
) -> tuple[str | None, dict[str, str] | None, str | None]:
    """Where the int4 training (QAT and the tuning) runs, as `tune` decides it: the operator's
    `LITETUNE_DEVICE` over what `env`'s torch reaches (`devices`), and on mps the memory limits
    `devices.prepare_mps` sets. Returns (the device, or None where the probe could not say and
    the script chooses, never mps (`training_device`); the environment the script runs with, or
    None; why the training may not run, or None). mps memory `prepare_mps` refuses is that
    reason: the script refuses with it only where no cached entry spares the training
    (`tuned_grids`). Raises SttConvertError on a setting litetune does not take."""
    try:
        setting = devices.device_setting(os.environ)
    except devices.DeviceSettingError as exc:
        raise SttConvertError(f"int4 training: {exc}") from exc
    probe = devices.apply_device_setting(envs.resolve_device(env, events=events), setting)
    if not probe.answered:
        limitations.append(f"{probe.detail}; the int4 training chose the device itself")
    child = None
    if probe.device == "mps":
        try:
            memory = devices.prepare_mps(probe, os.environ)
        except devices.MpsMemoryRefused as exc:
            return None, None, f"{TRAINING_REFUSED} on mps: {exc}"
        child = memory.child_env
        limitations.extend(memory.limitations)
    return probe.device, child, None


def refuse_untrained(refusal: str | None, cache: Path | None) -> None:
    """Stop the convert before it builds anything where the int4 training may not run
    (`training_placement`'s reason) and no trained entry (`<key>`) is cached to spare it. An
    entry that is there but cannot be read is the script's to refuse, after its read."""
    if refusal and not (cache is not None and cache.is_dir()):
        raise SttConvertError(refusal)


def recipe_name(
    precision: str,
    tuned: bool,
    fp16_table: str | None = None,
    int4: Mapping[str, Any] | None = None,
) -> str | None:
    """The name `precision_rules` stands for, as `convert.json` records it; for fp16, that of the
    table the script chose (None when it recorded none). For int4 read back from its grids
    (`tuned`), it says what made them as the script reports it (`int4`): QAT, the tuning, both,
    or neither (each weight rounded to its grid, too few clips to train on)."""
    if precision == "fp32":
        return None
    if precision == "fp16":
        chosen = FP16_TABLES.get(fp16_table) if fp16_table is not None else None
        return chosen["recipe"] if chosen is not None else None
    if precision == "int8":
        return INT8_RECIPE
    name = f"{_EMB8_RECIPE}, output projection int8 per row in the embedding table's buffer"
    if not tuned:
        return name
    made = [
        label
        for label, key, done in (("QAT", "qat", "trained"), ("tuned", "tuning", "tuned"))
        if ((int4 or {}).get(key) or {}).get(done)
    ]
    untrained = (
        "GPTQ start, untrained"
        if (((int4 or {}).get("qat") or {}).get("init") or {}).get("method") == "gptq"
        else "rounded to its grid, untrained"
    )
    return f"readback_{name} ({', '.join(made) or untrained})"


@dataclass(frozen=True)
class SttConvertRequest:
    model: str
    output_dir: Path
    recipes: tuple[str, ...] = ()
    calibration_data: Path | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    env: envs.StageEnv = field(default_factory=_export_env)
    # What each precision folder holds: `FORMAT`'s container or `TFLITE_FORMAT`'s bare graph.
    fmt: str = FORMAT

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.fmt not in FILE_NAMES:
            raise SttConvertError(
                f"a Whisper is written as {' or '.join(FILE_NAMES)}, not {self.fmt!r}"
            )
        if self.calibration_data is not None:
            object.__setattr__(self, "calibration_data", Path(self.calibration_data))
            if self.recipes and "int4" not in self.recipes:
                raise SttConvertError(
                    "--calibration-data is read by int4 alone, and --recipe "
                    f"{', '.join(self.recipes)} names no int4"
                )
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

    @property
    def file_name(self) -> str:
        """The model file each precision folder holds."""
        return FILE_NAMES[self.fmt]


@dataclass
class SttConvertResult:
    request: SttConvertRequest
    checks: CheckSet
    checkpoint: str | None = None
    checkpoint_sha256: dict[str, str] | None = None
    revision: str | None = None
    language: str | None = None
    # How verify decodes the held-out rows (`DECODE_TUNED`, `DECODE_PER_ROW`): set by whether
    # the checkpoint has the litetune.json `tune` wrote.
    decode: str | None = None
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
            "format": self.request.fmt,
            "outcome": self.outcome.value,
            "model": self.request.model,
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256,
            "revision": self.revision,
            "language": self.language,
            "decode": self.decode,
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


def with_detected_language(
    clips: list[stt_dataset.Clip], record: Mapping[str, Any] | None
) -> list[stt_dataset.Clip]:
    """The tune's own split's clips, each that names no language given the one tune detected
    for such rows (its litetune.json's `detected_language`), the prompt tune trained them with.
    Unchanged where tune recorded none."""
    detected = ((record or {}).get("detected_language") or {}).get("language")
    if not isinstance(detected, str):
        return clips
    return [c if c.language else dataclasses.replace(c, language=detected) for c in clips]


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

# litert-quantizer 0.12.0's smallest range (`min_bound`, uniform_quantize_tensor.py:550): a row
# of the output projection whose weights are all 0 gets this over HEAD_QMAX for its scale.
HEAD_MIN_BOUND = 1e-9
# The output projection's largest int8 code: litert-quantizer's symmetric int8 is narrow range,
# integers -127..127 (uniform_quantize_tensor.py:325-331, 69-75), the scale max |w| / 127
# (:37-45, 578-587).
HEAD_QMAX = 127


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
    """Every module whose weight the int4 file quantizes, by name: the fully connected ones
    (`all_linears`), at int4 in blocks of 32, and among them the output projection
    (`is_head`), whose weight is the embedding table, at int8 with one scale per row
    (`head_grid`). The convolutions are not among them: the file keeps them float."""
    return all_linears(torch, enc, dec)


def is_head(name):
    """Whether `name` is the output projection, the one weight the int4 file holds at int8."""
    return name == "proj_out"


def head_scale(s):
    """A per-row scale the quantizer finds again from the weights on its grid: litert-quantizer
    takes max |w| / 127 at float32 for each row, and a row's largest code is 127, so its scale
    has to be what float32 gives for (127 s) / 127; a scale that is not is moved to the one it
    gives, which is."""
    import numpy as np

    s = np.asarray(s, np.float32)
    for _ in range(4):
        back = (np.maximum(np.float32(HEAD_QMAX) * s, np.float32(HEAD_MIN_BOUND))
                / np.float32(HEAD_QMAX))
        back = back.astype(np.float32)
        if np.array_equal(back, s):
            return s
        s = back
    raise ValueError("an output projection scale does not settle on one the quantizer reads back")


def head_grid(w):
    """`w` (rows, cols) on the output projection's int8 grid, the quantizer's channelwise int8:
    one symmetric scale per row, max |w| / 127 at float32 (`head_scale`), integers
    -127..127. Returns (codes, scales)."""
    import numpy as np

    w = np.asarray(w, np.float32)
    amax = np.abs(w).max(axis=1)
    s = head_scale(np.maximum(amax, np.float32(HEAD_MIN_BOUND)) / np.float32(HEAD_QMAX))
    q = np.clip(np.rint(w / s[:, None]), -HEAD_QMAX, HEAD_QMAX).astype(np.int8)
    return q, s


def grid_values(core, name, q, s):
    """A grid's float values: per row for the output projection, block-32 for every other fully
    connected weight."""
    import numpy as np

    if is_head(name):
        return (np.asarray(q, np.float32) * np.asarray(s, np.float32)[:, None]).astype(np.float32)
    return core.dequantize(q, s).astype(np.float32)


def grid_of(core, name, w):
    """(codes, scales, blocks repaired) of `w` on its grid, rounded to nearest."""
    import numpy as np

    if is_head(name):
        q, s = head_grid(w)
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
    """The grids' integers kept; one gain on every block's scale (every row's, for the output
    projection) and the bias of every layer with a grid trained toward the float model's
    next-token distributions (`teacher`, which hears the float encoder `teacher_enc`;
    KL(float || int4) from the last prompt token on), the int4 encoder computing every step.
    Returns (grids, report); the grids are the ones given when the tuning is not kept."""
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
            if is_head(n):
                w = integers[n] * (scales[n] * gains[n])[:, None]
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

    def stored():
        """The grids the gains give as the file stores them: every block's scale rounded as the
        file rounds it and its codes made readable again, every row's head scale settled where
        the quantizer reads it back. Returns (grids, blocks made recoverable)."""
        out, repaired = {}, 0
        for n, (q, s) in grids.items():
            moved = (scales[n] * gains[n]).detach().cpu().numpy()
            if is_head(n):
                out[n] = (q, head_scale(moved))
                continue
            s2 = core.stored_scale(moved)
            q2, changed = core.make_recoverable(q, s2, None)
            repaired += changed
            out[n] = (q2, s2.astype(np.float32))
        return out, repaired

    def choose_kl(on):
        """The KL on the `choose` clips with the grids `on` in the model: the weights the file
        would hold, not the float products the steps train through."""
        with torch.no_grad():
            for n, (q, s) in on.items():
                w = torch.from_numpy(grid_values(core, n, q, s)).to(dev)
                for m in [modules[n]] + ([dec.d.embed_tokens] if n == "proj_out" and tied else []):
                    del m.weight
                    m.weight = w
            return float(sum(float(kl_of(r)) / kl_of_count(r) for r in choose) / len(choose))

    def state():
        return [t.detach().clone() for t in trainable]

    initial = state()
    first = choose_kl(grids)
    best = {"kl": first, "step": 0, "state": initial, "grids": grids, "repaired": 0}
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
                on, repaired = stored()
                k = choose_kl(on)
                history.append([step, k])
                if k < best["kl"]:
                    best = {"kl": k, "step": step, "state": state(), "grids": on,
                            "repaired": repaired}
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
    # The step was chosen, and its KL measured, on the very grids the file gets.
    report["blocks_made_recoverable"] = best["repaired"]
    return best["grids"], report


def training_device(torch):
    """Where QAT and the tuning run when the convert could not say (`training_placement`): a
    CUDA GPU, else the CPU. Never the Mac's GPU: the convert gives mps only with the memory
    limits it set for it, and this script would run on it without them. The file is exported
    and quantized on the CPU either way."""
    return "cuda" if torch.cuda.is_available() else "cpu"


class TrainingRefused(Exception):
    """The int4 weights are not cached and the training may not run (`training_placement`)."""


def fake_int4(torch, core, w):
    """`w` as the file holds it on the int4 grid -- blocks of 32 along a row, the scale max |w| / 7
    stored as the file stores it (a bfloat16 mantissa in float16), integers -8..7 -- with the
    gradient passed to `w` unchanged. `core.rtn(w, clip=False)` gives the same values."""
    return through_grid(w, int4_values(torch, core, w))


def int4_values(torch, core, w):
    """The values `fake_int4` gives `w`, as blocks (rows, cols / 32, 32), detached: the codes
    times their scales. No gradient passes through them, so QAT computes them once for each
    state of the weights (`Int4Grid`)."""
    rows, cols = w.shape
    with torch.no_grad():
        b = w.detach().reshape(rows, cols // core.GROUP, core.GROUP)
        amax = b.abs().amax(dim=-1, keepdim=True).clamp(min=float(core.MIN_SCALE))
        s = (amax / core.QMAX).to(torch.bfloat16).to(torch.float16).to(torch.float32)
        safe = torch.where(s > 0, s, torch.ones_like(s))
        q = torch.where(s > 0, torch.clamp(torch.round(b / safe), core.QMIN, core.QMAX), 0.0)
        return recoverable_codes(torch, core, b / safe, q, s) * s


def through_grid(w, q):
    """`w` (rows, cols) with the values `q` (`int4_values`) and the gradient passed to `w`
    unchanged (straight-through)."""
    rows, cols = w.shape
    b = w.reshape(q.shape)
    return (b + (q - b).detach()).reshape(rows, cols)


class Int4Grid:
    """`int4_values` of each weight QAT trains, computed when first asked for and kept until
    `clear()`, which QAT calls whenever the weights change: after every optimizer step and when
    it puts the kept step's weights back. Every clip of a step goes through the same grid."""

    def __init__(self, torch, core):
        self.torch, self.core, self.values = torch, core, {}

    def of(self, name, w):
        if name not in self.values:
            self.values[name] = int4_values(self.torch, self.core, w)
        return self.values[name]

    def clear(self):
        self.values.clear()


def readable_blocks(torch, core, q, s):
    """Per block of `q` (..., 32) at scales `s` (..., 1): True where the quantizer's readback
    (`core.readback`: the scale the least gap above 1e-9 between the sorted absolute values with 0
    added, the integers the values over it rounded and clipped, the scale stored as
    `core.stored_scale` does) gives back exactly q * s, as `core.readable` says."""
    v = q * s
    a = torch.cat([v.abs(), torch.zeros_like(v[..., :1])], dim=-1).sort(dim=-1).values
    gaps = a[..., 1:] - a[..., :-1]
    gaps = torch.where(gaps > 1e-9, gaps, torch.full_like(gaps, float("inf"))).amin(-1, True)
    r = torch.where(torch.isinf(gaps), torch.full_like(gaps, float(core.MIN_SCALE)),
                    gaps.clamp(min=float(core.MIN_SCALE)))
    q2 = torch.clamp(torch.round(v / r), core.QMIN, core.QMAX)
    s2 = r.to(torch.bfloat16).to(torch.float16).to(torch.float32)
    return (q2 * s2 == v).all(-1)


def recoverable_codes(torch, core, pull, q, s):
    """The codes `q` (..., 32) with each block the quantizer's readback would not give back
    (`readable_blocks`) changed as `core.make_recoverable` changes it, pass for pass, so the grid
    QAT trains through is the file's: the zero whose `pull` (the weight over its scale) lies
    farthest from 0 becomes +-1 with the pull's sign, or, in a block with no zero, the code of
    least |q| becomes +-1 with its own sign."""
    for _ in range(3):
        bad = ~readable_blocks(torch, core, q, s)
        if not bool(bad.any()):
            return q
        zeros = q == 0
        has_zero = zeros.any(-1, keepdim=True)
        away = torch.where(zeros, pull.abs(), torch.full_like(pull, -1.0))
        k = torch.where(has_zero.squeeze(-1), away.argmax(-1), q.abs().argmin(-1)).unsqueeze(-1)
        sign_of = torch.where(has_zero, pull, q).gather(-1, k)
        one = torch.where(sign_of < 0, -1.0, 1.0).to(q.dtype)
        q = torch.where(bad.unsqueeze(-1), q.scatter(-1, k, one), q)
    return q

def fake_int8_head(torch, w):
    """`w` (rows, cols) as the file holds the output projection on its int8 grid -- one symmetric
    scale per row, max |w| / 127, integers -127..127 (`head_grid`) -- with the gradient passed
    to `w` unchanged."""
    amax = w.detach().abs().amax(dim=1).clamp(min=HEAD_MIN_BOUND)
    s = (amax / float(HEAD_QMAX))[:, None]
    q = torch.clamp(torch.round(w / s), -float(HEAD_QMAX), float(HEAD_QMAX)) * s
    return w + (q - w).detach()


def int8_input(torch, x):
    """`x` through int8 as the runtime's dynamic kernels quantize a fully connected input (per
    row, asymmetric, the range widened to take 0), with the gradient passed unchanged."""
    lo = torch.clamp(x.amin(dim=-1, keepdim=True), max=0.0)
    hi = torch.clamp(x.amax(dim=-1, keepdim=True), min=0.0)
    scale = torch.clamp((hi - lo) / 255.0, min=1e-12)
    zero = torch.round(-lo / scale) - 128.0
    q = torch.clamp(torch.round(x / scale) + zero, -128.0, 127.0)
    return x + ((q - zero) * scale - x).detach()


def gptq_start(torch, core, enc, int4, mels):
    """Every int4 weight of the encoder, its fully connected ones, set to GPTQ's values on the
    block-32 grid (`core.gptq`, each block's scale from its largest value over 7), each from the
    Hessian of the inputs it takes in the float encoder on `mels`. Returns how many weights it
    set."""
    import numpy as np

    names = [n for n in int4 if n.startswith("encoder.")]
    hessians, handles = {}, []

    def hook(name):
        module = int4[name]

        def pre(m, inputs):
            x = inputs[0].detach().float()
            rows = x.reshape(-1, x.shape[-1])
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
            q, sc = core.gptq(w, hessians[n].astype(np.float32), clip=False)
            v = core.dequantize(q, sc).astype(np.float32)
            if not np.isfinite(v).all():
                raise ValueError("GPTQ of %s gave values that are not finite" % n)
            m.weight.copy_(torch.from_numpy(v).to(m.weight.device, m.weight.dtype))
    return len(names)


def qat_int4(torch, core, enc, dec, teacher_enc, teacher, processor, tok, int4, tuning, qat,
             language, progress):
    """Quantization-aware training of every weight with a grid (`QAT`), the encoder's with the
    decoder's, the output projection (the embedding table) among them: returns (grids, report),
    the grids (`grid_of`) of the weights kept, which are also left in the modules with their
    biases. With too few clips the float weights are rounded to the grid untrained."""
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

    def pre(module, inputs):
        if act["on"]:
            return (int8_input(torch, inputs[0]),) + tuple(inputs[1:])
        return None

    # Every input of a weight with a grid through int8, per row, as the runtime's dynamic fully
    # connected kernels compute it, the output projection's too.
    handles = [m.register_forward_pre_hook(pre) for m in int4.values()]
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
                          "weights": gptq_start(torch, core, enc, int4, mels)}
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

    grid = Int4Grid(torch, core)

    def place(quantize):
        for n, w in masters.items():
            if not quantize:
                v = w
            elif is_head(n):
                v = fake_int8_head(torch, w)
            else:
                v = through_grid(w, grid.of(n, w))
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
        s = dec(enc(mel_of(r["clip"])), ids, mask)[0, r["start"]:]
        total = F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), log_target=True,
                         reduction="sum")
        if ce:
            labels = r["labels"][r["start"]:].to(dev)
            total = total + ce * F.cross_entropy(s, labels, reduction="sum")
        return total

    def count_of(r):
        return r["ids"].shape[1] - r["start"]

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
    cap = qat.get("max_steps")
    if cap is not None:
        report["max_steps"] = int(cap)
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
            grid.clear()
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
            if cap is not None and step >= cap:
                report["stopped"] = "max_steps"
                break
        if report["stopped"] in ("patience", "max_steps"):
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
    grid.clear()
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
                cache=None, device=None, refusal=None):
    """The grids of every weight the int4 file quantizes (`int4_modules`): the fully connected
    ones at int4, and the output projection, which is the embedding table, at int8 per row. The
    LayerNorms folded first (`fold_norms`), then QAT (`qat_int4`) on `calibration`, the clips to
    train on, then the tuning (`tune_int4`) on its integers. Returns (those modules, the same by
    name, their grids, a report); `progress(key, report)` is called
    with "qat" and "tuning" as each goes. With `cache` (`int4_cache`, a folder), an earlier
    convert's grids, biases and report are read from it when it holds them, and nothing trains;
    otherwise they are written there. With `refusal` (`training_placement`), TrainingRefused
    is raised where nothing cached spares the training."""
    import copy

    fold_norms(torch, enc, dec)
    int4 = int4_modules(torch, enc, dec)
    hit, refused = read_int4_cache(cache, int4) if cache else (None, None)
    if hit is not None:
        grids, found = use_int4_cache(torch, int4, hit)
        found["cache"] = {"read": cache}
        progress("qat", found["qat"])
        progress("tuning", found["tuning"])
        return int4, dict(int4), grids, found
    if refusal:
        raise TrainingRefused(refusal)
    # The float model the int4 one is trained toward: its encoder and its decoder, copied before
    # QAT changes either.
    teacher_enc = copy.deepcopy(enc).eval()
    teacher = copy.deepcopy(dec).eval()
    # The device the convert chose (`training_placement`); this one's own choice where it could
    # not.
    device = device or training_device(torch)
    found = {"clips": len(calibration), "device": device}
    for m in (enc, dec, teacher_enc, teacher):
        m.to(device)
    # QAT's weights are kept as soon as it ends (`<cache>-qat`): a convert stopped during the
    # tuning starts again from them, not from QAT's first step.
    after_qat = cache + "-qat" if cache else None
    resumed, qat_refused = (read_int4_cache(after_qat, int4, QAT_REPORT) if after_qat
                            else (None, None))
    if resumed is not None:
        grids, kept = use_int4_cache(torch, int4, resumed)
        found["qat"] = kept["qat"]
        progress("qat", found["qat"])
    else:
        grids, found["qat"] = qat_int4(torch, core, enc, dec, teacher_enc, teacher, processor,
                                       tok, int4, {**tuning, "train": calibration},
                                       tuning["qat"], language,
                                       lambda report: progress("qat", report))
    found["weights"] = len(grids)
    found["blocks_made_recoverable"] = found["qat"].get("blocks_made_recoverable", 0)
    notes = {}
    if after_qat and resumed is None:
        try:
            write_int4_cache(after_qat, grids, biases_of(int4), {"qat": found["qat"]}, int4,
                             QAT_REPORT)
        except OSError as exc:
            # Only a convert stopped in the tuning misses it; the final entry is written below.
            notes["qat_not_written"] = "%s: %s" % (after_qat, exc)
    grids, found["tuning"] = tune_int4(torch, core, enc, dec, teacher_enc, teacher, processor, tok,
                                       int4, grids, tuning, language,
                                       lambda report: progress("tuning", report))
    for m in (enc, dec):
        m.to("cpu")
    if cache:
        try:
            winner = write_int4_cache(cache, grids, biases_of(int4), found, int4)
        except OSError as exc:
            # The training is done and stays this convert's; only the next one trains again.
            winner, notes["not_written"] = None, "%s: %s" % (cache, exc)
        if winner is not None:
            # Another convert wrote it first: this one's file holds the same weights as theirs.
            grids, found = use_int4_cache(torch, int4, winner)
            found["cache"] = {"read": cache}
        elif "not_written" in notes:
            found["cache"] = dict(notes)
        else:
            found["cache"] = {"written": cache, **notes}
        if resumed is not None:
            found["cache"]["qat_read"] = after_qat
        refused = refused or qat_refused
        if refused:
            found["cache"]["refused"] = refused
    return int4, dict(int4), grids, found


def biases_of(int4):
    return {n: m.bias.detach().float().cpu().numpy() for n, m in int4.items()
            if m.bias is not None}


# The int4 cache entry's layout; an entry of another is not read (and trained again).
INT4_CACHE_SCHEMA = "litetune.stt-int4-cache/2"


def use_int4_cache(torch, int4, hit):
    """An entry's biases put in their layers; returns (grids, report)."""
    grids, biases, found = hit
    with torch.no_grad():
        for n, b in biases.items():
            int4[n].bias.copy_(torch.from_numpy(b))
    return grids, found


def check_int4_entry(folder, int4, grids, biases, meta):
    """Why the entry in `folder` cannot be the int4 weights of the modules `int4`, or None: its
    layout and key, every module's grid and bias there with its shape, its integers in range,
    its scales finite and not negative, 0 only on a block whose integers are all 0, its biases
    finite."""
    import os
    import numpy as np
    if meta.get("schema") != INT4_CACHE_SCHEMA:
        return "its layout is %r, not %r" % (meta.get("schema"), INT4_CACHE_SCHEMA)
    if meta.get("key") != os.path.basename(os.path.normpath(folder)):
        return "it was written under the key %r" % meta.get("key")
    if sorted(grids) != sorted(int4):
        return "its weights are not this model's"
    if sorted(biases) != sorted(n for n, m in int4.items() if m.bias is not None):
        return "its biases are not this model's"
    for n, m in int4.items():
        q, s = grids[n]
        rows, cols = m.weight.shape
        head = is_head(n)
        if q.dtype != np.int8 or q.shape != (rows, cols):
            return "%s's integers are %s %s, not int8 %s" % (n, q.dtype, q.shape, (rows, cols))
        want = (rows,) if head else (rows, cols // 32)
        if s.shape != want:
            return "%s's scales are %s, not %s" % (n, s.shape, want)
        lo, hi = (-HEAD_QMAX, HEAD_QMAX) if head else (-8, 7)
        if q.size and (int(q.min()) < lo or int(q.max()) > hi):
            return "%s's integers leave %d..%d" % (n, lo, hi)
        if not (np.isfinite(s).all() and (s >= 0).all()):
            return "%s has a scale that is negative or not finite" % n
        # A scale of 0 is GPTQ's for a block whose every weight is 0: its integers are all 0,
        # which any scale gives back. On a block with a code that is not 0 it would lose it.
        blocks = q.reshape(rows, -1) if head else q.reshape(rows, cols // 32, 32)
        if ((s == 0) & (blocks != 0).any(axis=-1)).any():
            return "%s has a scale of 0 on a block whose integers are not 0" % n
        if n in biases and (biases[n].shape != tuple(m.bias.shape)
                            or not np.isfinite(biases[n]).all()):
            return "%s's bias is not its layer's" % n
    return None


# The report sections each entry holds: the final one QAT's and the tuning's, the one kept after
# QAT (`<key>-qat`) QAT's alone.
FINAL_REPORT = ("qat", "tuning")
QAT_REPORT = ("qat",)


def read_int4_cache(folder, int4, needs=FINAL_REPORT):
    """(entry, why it was refused): the (grids, biases, report) an earlier convert wrote
    (`write_int4_cache`) when it is whole and fits the modules `int4` (`check_int4_entry`) and
    its report holds the sections `needs`, else None with the reason, or (None, None) where
    there is no entry. An entry malformed in any way is refused, never raised."""
    import hashlib, json, os, zipfile
    import numpy as np
    arrays, report = os.path.join(folder, "int4.npz"), os.path.join(folder, "int4.json")
    if not os.path.exists(folder):
        return None, None
    try:
        with open(report) as f:
            meta = json.load(f)
        if not isinstance(meta, dict):
            return None, "%s: its record is not an object" % folder
        found = meta.get("report")
        if not isinstance(found, dict) or not all(isinstance(found.get(k), dict) for k in needs):
            return None, "%s: its report does not hold %s" % (folder, " and ".join(needs))
        with open(arrays, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != meta.get("npz_sha256"):
                return None, "%s: its arrays are not the ones it recorded" % folder
        with np.load(arrays) as z:
            grids = {n: (z["q:" + n], z["s:" + n]) for n in meta["names"]}
            biases = {n: z["b:" + n] for n in meta["biased"]}
        why = check_int4_entry(folder, int4, grids, biases, meta)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError,
            zipfile.BadZipFile) as exc:
        return None, "%s: %s: %s" % (folder, type(exc).__name__, exc)
    if why is not None:
        return None, "%s: %s" % (folder, why)
    return (grids, biases, found), None


class key_lock:
    """`<folder>.lock` held while the block runs: one convert at a time checks, sets aside and
    publishes the entry of one key; the others wait."""

    def __init__(self, folder):
        import os
        self.path = os.path.normpath(folder) + ".lock"

    def __enter__(self):
        import os
        self.handle = open(self.path, "a+b")
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    pass  # LK_LOCK gives up after ten seconds; wait on
        else:
            import fcntl
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        self.handle.close()  # closing the file lets the lock go
        return False


def write_int4_cache(folder, grids, biases, found, int4, needs=FINAL_REPORT):
    """The grids, their layers' biases and the report, into `folder`, whole or not at all. Under
    the key's lock (`key_lock`) the entry there is checked again (`read_int4_cache`, with
    `needs`): one that can be read stays and is returned, one that cannot is set aside and this
    one published in its place, and None is returned."""
    import hashlib, json, os, shutil, tempfile
    import numpy as np
    parent = os.path.dirname(folder)
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=parent, prefix=".writing-")
    try:
        arrays = {**{"q:" + n: q for n, (q, _) in grids.items()},
                  **{"s:" + n: np.asarray(s, np.float32) for n, (_, s) in grids.items()},
                  **{"b:" + n: np.asarray(b, np.float32) for n, b in biases.items()}}
        np.savez(os.path.join(tmp, "int4.npz"), **arrays)
        with open(os.path.join(tmp, "int4.npz"), "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        with open(os.path.join(tmp, "int4.json"), "w") as f:
            json.dump({"schema": INT4_CACHE_SCHEMA,
                       "key": os.path.basename(os.path.normpath(folder)),
                       "npz_sha256": digest, "names": sorted(grids), "biased": sorted(biases),
                       "report": found}, f)
        with key_lock(folder):
            if os.path.lexists(folder):
                hit, why = read_int4_cache(folder, int4, needs)
                if hit is not None:
                    return hit
                # An entry that cannot be read: set aside, and this one written in its place.
                aside = tempfile.mkdtemp(dir=parent, prefix=".refused-")
                os.rename(folder, os.path.join(aside, "entry"))
                shutil.rmtree(aside, ignore_errors=True)
            os.rename(tmp, folder)
            return None
    finally:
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
# The largest tokenizer a container is inflated to with no tokenizer.json to compare it with.
# Whisper's is 2.5 MB (openai/whisper-small's tokenizer.json, 2,480,466 bytes).
MAX_TOKENIZER_BYTES = 64 << 20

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


def read_graph(path, graph=None):
    """What the bare `.tflite` at `path` holds, from one read of the file: its size, its digest
    (the `graph_sha256` a container's graph section is named by) and its metadata names, and
    whether it is `graph`'s bytes."""
    import hashlib
    with open(path, "rb") as f:
        data = f.read()
    out = {"bytes": len(data), "graph_sha256": hashlib.sha256(data).hexdigest(),
           "graph_metadata": tflite_metadata_names(data)}
    if graph is not None:
        with open(graph, "rb") as f:
            out["graph_same"] = data == f.read()
    return out


def read_container(dest, graph=None, tokenizer_json=None, graph_out=None):
    """What `dest` holds, read back from one read of the file: its preamble, its sections and
    whether each lies inside the file, its metadata's fields, its graph's metadata names, and
    whether its graph and tokenizer are `graph`'s and `tokenizer_json`'s bytes. `graph_out`
    receives the graph section from that same read, the bytes `graph_sha256` names."""
    import hashlib, os, zlib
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
            # Never inflated past the size it declares, nor past the tokenizer it is compared
            # with (or MAX_TOKENIZER_BYTES): a stream that would be larger, or does not end
            # there, is not the tokenizer.
            declared = int.from_bytes(body[:8], "little")
            limit, compared = MAX_TOKENIZER_BYTES, tokenizer_json
            if tokenizer_json is not None:
                out["tokenizer_same"] = False
                sidecar = os.path.getsize(tokenizer_json)
                if sidecar > MAX_TOKENIZER_BYTES:
                    # A tokenizer.json over the bound is neither read nor matched.
                    out["tokenizer_json_bytes"] = sidecar
                    limit, compared = -1, None
                else:
                    limit = sidecar
            raw, whole = b"", False
            if declared <= limit:
                z = zlib.decompressobj()
                try:
                    raw = z.decompress(body[8:], declared + 1)
                    whole = z.eof and not z.unconsumed_tail
                except zlib.error:
                    raw = b""
            out["tokenizer_size_matches"] = whole and declared == len(raw)
            if compared is not None:
                with open(compared, "rb") as f:
                    out["tokenizer_same"] = out["tokenizer_size_matches"] and raw == f.read()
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
NEG = @NEG@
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


def is_constant(model, tensor):
    buffer = model.buffers[tensor.buffer]
    return bool((buffer.data is not None and len(buffer.data))
                or (getattr(buffer, "offset", 0) and buffer.offset > 1))


def table_shares_head(model, op_name):
    """Whether an embedding table of `model` (a parsed `.tflite`) is in the buffer of a fully
    connected weight: the output projection, in Whisper, whose weight is the table. `op_name`
    names an operator code."""
    tables, weights = set(), set()
    for graph in model.subgraphs:
        for op in graph.operators:
            kind = op_name(model.operatorCodes[op.opcodeIndex].builtinCode)
            if kind in ("EMBEDDING_LOOKUP", "FULLY_CONNECTED"):
                buffer = graph.tensors[op.inputs[1]].buffer
                (tables if kind == "EMBEDDING_LOOKUP" else weights).add(buffer)
    return bool(tables & weights)


def shares_head(path):
    """`table_shares_head` of the `.tflite` at `path`."""
    from litert_quantizer.utils import tfl_flatbuffer_utils as tfl

    return table_shares_head(tfl.read_model(path), tfl.TFL_OP_CODE_TO_NAME.get)


def int4_weights(path, core):
    """What the file holds its weights as: every int4 block-32 fully connected weight,
    dequantised (`int4`); every int8 per-row one, dequantised, with its buffer (`int8`); every
    other fully connected weight's name and type (`other`); each embedding table, with whether
    it is int8 per row, its values then, and whether it is in the buffer of an int8 fully
    connected weight (`tables`); each convolution's weight, its name and type (`convs`); and
    every other constant held quantized or at float16 (`quantized_other`), the block-32 scales
    aside. Each buffer is counted once."""
    import numpy as np
    from litert_quantizer.utils import tfl_flatbuffer_utils as tfl

    model = tfl.read_model(path)
    raw = Path(path).read_bytes()
    found = {"int4": [], "int8": [], "other": [], "tables": [], "convs": [],
             "quantized_other": []}
    seen, weights, lookups, scales = set(), set(), [], set()
    for graph in model.subgraphs:
        for op in graph.operators:
            kind = tfl.TFL_OP_CODE_TO_NAME.get(model.operatorCodes[op.opcodeIndex].builtinCode)
            if kind not in ("EMBEDDING_LOOKUP", "CONV_2D", "DEPTHWISE_CONV_2D",
                            "FULLY_CONNECTED"):
                continue
            tensor = graph.tensors[op.inputs[1]]
            weights.add(tensor.buffer)
            name = tensor.name.decode("utf-8", "replace")
            if kind == "EMBEDDING_LOOKUP":
                lookups.append((graph, tensor))
                continue
            if kind != "FULLY_CONNECTED":
                found["convs"].append({"tensor": name, "type": int(tensor.type)})
                continue
            if tensor.buffer in seen:
                continue
            seen.add(tensor.buffer)
            if block32(tensor):
                rows, cols = (int(x) for x in tensor.shape)
                ints = core.unpack_int4(tensor_data(model, raw, tensor), rows * cols)
                st = graph.tensors[tensor.quantization.details.scales]
                scales.add(st.buffer)
                dtype = {1: np.float16, 0: np.float32}[int(st.type)]
                stored = np.frombuffer(tensor_data(model, raw, st).tobytes(), dtype=dtype)
                found["int4"].append((name, core.dequantize(
                    ints.reshape(rows, cols), stored.astype(np.float32).reshape(rows, -1))))
            elif per_row_int8(tensor):
                found["int8"].append({"tensor": name, "buffer": int(tensor.buffer),
                                      "values": int8_values(model, raw, tensor)})
            else:
                found["other"].append({"tensor": name, "type": int(tensor.type)})
    heads = {h["buffer"] for h in found["int8"]}
    for graph, t in lookups:
        int8 = per_row_int8(t)
        found["tables"].append({"tensor": t.name.decode("utf-8", "replace"), "int8_per_row": int8,
                                "shared": int(t.buffer) in heads,
                                "values": int8_values(model, raw, t) if int8 else None})
    named = set()
    for graph in model.subgraphs:
        for t in graph.tensors:
            if t.buffer in weights or t.buffer in scales or not is_constant(model, t):
                continue
            q = t.quantization
            quantized = q is not None and ((q.scale is not None and len(q.scale)) or q.detailsType)
            name = t.name.decode("utf-8", "replace")
            if (quantized or int(t.type) in (1, 3, 9, 17)) and name not in named:
                named.add(name)
                found["quantized_other"].append({"tensor": name, "type": int(t.type)})
    return found


def per_row_int8(tensor):
    """Whether `tensor` (rows, cols) is int8 with one symmetric scale per row."""
    q = tensor.quantization
    if tensor.type != 9 or q is None or q.scale is None or len(tensor.shape) != 2:
        return False
    zero = q.zeroPoint if q.zeroPoint is not None else []
    return bool(len(q.scale) == int(tensor.shape[0]) and int(q.quantizedDimension) == 0
                and all(int(z) == 0 for z in zero))


def int8_values(model, raw, tensor):
    """An int8 per-row tensor's values, its codes times its row's scale at float32."""
    import numpy as np

    rows, cols = (int(x) for x in tensor.shape)
    ints = np.frombuffer(tensor_data(model, raw, tensor).tobytes(), np.int8).reshape(rows, cols)
    scale = np.asarray(tensor.quantization.scale, np.float32)
    return (ints.astype(np.float32) * scale[:, None]).astype(np.float32)


def match_head(found, on_grid):
    """Whether the file's int8 output projection and its embedding table hold exactly the values
    the script wrote for the output projection: None for each where there is not one of it."""
    import numpy as np

    want = next((v for n, v in on_grid.items() if is_head(n)), None)

    def same(values):
        return bool(want is not None and values is not None and values.shape == want.shape
                    and np.array_equal(values, want))

    heads, tables = found["int8"], found["tables"]
    return {"head": same(heads[0]["values"]) if len(heads) == 1 else None,
            "table": same(tables[0]["values"]) if len(tables) == 1 else None}


def layout(found):
    """What `int4_weights` found, as the result records it: counts and names, no values."""
    return {
        "fc_int4_found": len(found["int4"]),
        "head_int8_found": len(found["int8"]),
        "not_int4_block32": found["other"],
        "tables": [{k: t[k] for k in ("tensor", "int8_per_row", "shared")}
                   for t in found["tables"]],
        "convs": len(found["convs"]),
        "conv_other": [c for c in found["convs"] if c["type"] != 0],
        "quantized_other": found["quantized_other"],
    }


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
            # Every fully connected weight is int4 but the output projection, which is int8 per
            # row and the embedding table's buffer (`int4_modules`).
            expected = int4_modules(torch, enc, dec)
            info = {"method": "round_to_nearest" if not spec.get("calibration") else "qat",
                    "fc_expected": sum(1 for n in expected if not is_head(n)),
                    "head_expected": sum(1 for n in expected if is_head(n))}
            if spec.get("calibration"):

                def progress(key, report):
                    info[key] = report
                    write(result_path, out)

                out["int4"] = info
                out["stage"] = "tune int4"
                write(result_path, out)
                try:
                    linears, int4, grids, found = tuned_grids(
                        torch, core, enc, dec, processor, tok, spec["calibration"],
                        spec["tuning"], spec["language"], progress, spec.get("int4_cache"),
                        spec.get("training_device"), spec.get("training_refused"))
                except TrainingRefused as exc:
                    out["training_refused"] = str(exc)
                    write(result_path, out)
                    sys.exit(REFUSED_EXIT)
                info.update(found)
                out["stage"] = "quantize int4"
                on_grid = write_grids(torch, core, int4, grids)
                grid_file = str(work / "int4_grid.tflite")
                export(litert_torch, torch, enc, dec, config.d_model, grid_file)
                quantize(grid_file, dest, rules)
                weights = int4_weights(dest, core)
                report = core.match_exact(
                    weights["int4"], {n: v for n, v in on_grid.items() if not is_head(n)})
                info["match"] = {
                    "pairs": len(report.get("pairs", [])),
                    "unmatched": [u.get("tensor") for u in report.get("unmatched", [])],
                    "absent": report.get("absent", []),
                    "duplicates": len(report.get("duplicates", [])),
                    "fused": len(report.get("fused", [])),
                    "head": match_head(weights, on_grid),
                }
            else:
                quantize(float_file, dest, rules)
                weights = int4_weights(dest, core)
                info["match"] = {}
            info.update(layout(weights))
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
            # Whether the table and the output projection are one buffer, read from each file.
            table["fp32_shared"] = shares_head(float_file)
            table["shared"] = shares_head(dest)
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
        if entry.get("container"):
            out["stage"] = "pack %s" % name
            write(result_path, out)
            pack_container(dest, spec["tokenizer_json"], tok.convert_tokens_to_ids(END_TOKEN),
                           entry["container"], str(work / name))
            files[name]["container"] = read_container(entry["container"], dest,
                                                      spec["tokenizer_json"])
            files[name]["container"]["stop_token_id"] = tok.convert_tokens_to_ids(END_TOKEN)
        else:
            # The bare file: the graph a container would hold, copied as it is.
            out["stage"] = "copy %s" % name
            write(result_path, out)
            os.makedirs(os.path.dirname(entry["tflite"]), exist_ok=True)
            shutil.copyfile(dest, entry["tflite"])
            files[name]["graph"] = read_graph(entry["tflite"], dest)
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
    "@NEG@": ATTENTION_NEG,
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
    return OwnedFolder.claim(
        output_dir,
        OWNER_MARKER,
        files=(stt_dataset.CONVERT_RECORD_NAME, LOG_NAME),
        folders=tuple(PRECISIONS),
        guarded=(stt_dataset.CONVERT_RECORD_NAME, LOG_NAME),
    )


def run_stt_convert(
    request: SttConvertRequest, events: EventStream | None = None
) -> SttConvertResult:
    events = events or EventStream(echo_json=False)
    result = SttConvertResult(request=request, checks=CheckSet(name=f"convert:{request.model}:stt"))
    try:
        folder = claim_output_dir(request.output_dir, request.precisions)
    except (RecordRefused, NotOurs, OSError) as exc:
        raise SttConvertError(f"--output-dir: {exc}") from exc
    # The record is written only once the stage began: a failure before that leaves an
    # earlier run's convert.json as it was, and only gives the folder back.
    started = False
    try:
        events.stage_started("convert", model=request.model, direction=stt_dataset.DIRECTION)
        started = True
        _run(request, events, result, folder)
    finally:
        if started:
            _write_record(result, events, folder)
        try:
            folder.discard_staging()
        except OSError:
            logger.exception("could not remove the staging folder in %s", folder.root)
        folder.release()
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
        # Before any export: the container packs the checkpoint's tokenizer.json, the bare
        # file's folder carries it for the app to decode with, and a checkpoint of vocab.json and
        # merges.txt alone has none. A Hub id's is saved by the script.
        carried = (
            "which each .litertlm carries"
            if request.fmt == FORMAT
            else f"which each folder carries beside its {GRAPH_NAME}"
        )
        _add(
            result,
            events,
            Check.failed(MODEL_CHECK, f"{checkpoint} has no tokenizer.json, {carried}"),
        )
        return
    result.checkpoint_sha256 = stt_dataset.checkpoint_digests(Path(checkpoint))
    result.language = (record or {}).get("language") or stt_dataset.DEFAULT_LANGUAGE
    result.decode = stt_dataset.decode_policy(record)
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
        if source is None:
            try:
                source = stt_dataset.recorded_split(record)
            except SttError as exc:
                raise SttConvertError(
                    f"calibration clips: {exc}; --calibration-data calibrates on a split as it is"
                ) from exc
        if source is not None:
            try:
                calibration, fit, choose = tuning_clips(source)
                digest = stt_dataset.sha256_file(Path(source))
            except (OSError, SttError) as exc:
                raise SttConvertError(f"calibration clips from {source}: {exc}") from exc
            if request.calibration_data is None:
                calibration, fit, choose = (
                    with_detected_language(c, record) for c in (calibration, fit, choose)
                )
            result.calibration = {
                "split": str(source),
                "sha256": digest,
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
    # The script packs a "container" or copies the graph to "tflite", the folder's file.
    out_key = "container" if request.fmt == FORMAT else "tflite"
    entries = [
        {
            "precision": p,
            "rules": precision_rules(p, tuned=bool(calibration)),
            "path": str(work / p / GRAPH_NAME),
            out_key: str(staging / p / request.file_name),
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
    cache = int4_cache(
        result.checkpoint_sha256,
        calibration,
        tuning,
        result.language,
        processor=stt_dataset.processor_digests(Path(checkpoint)),
    )
    spec["int4_cache"] = str(cache) if cache and calibration else None
    child_env = None
    if calibration:
        spec["training_device"], child_env, refusal = training_placement(
            request.env, events, result.limitations
        )
        spec["training_refused"] = refusal
        refuse_untrained(refusal, cache)
    (staging / SCRIPT_NAME).write_text(_EXPORT_SCRIPT, encoding="utf-8")
    (staging / SPEC_NAME).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    events.note(f"exporting {checkpoint} at {', '.join(request.precisions)}")
    started = time.perf_counter()
    try:
        proc = request.env.run(
            ["python", str(staging / SCRIPT_NAME), str(staging / SPEC_NAME)],
            timeout=request.timeout_s,
            env=child_env,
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
        result.script = envs.masked_messages(loaded) if isinstance(loaded, dict) else {}
    except envs.UNREADABLE_REPORT:
        result.script = {}
    if proc.returncode == REFUSED_EXIT and isinstance(result.script.get("training_refused"), str):
        _keep_log(folder)
        raise SttConvertError(result.script["training_refused"])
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
        why = _tail(str(result.script.get("failed") or stderr)) or "no stderr"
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
        if request.fmt == FORMAT:
            _add(result, events, _container_check(precision, entry.get("container")))
        else:
            _add(result, events, _graph_check(precision, entry.get("graph")))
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
    if "fp16" in request.precisions:
        _add(result, events, _fp16_check(result.script.get("fp16_table") or {}))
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


def tune_constants() -> dict[str, Any]:
    """The values `TUNE_SOURCE` reads from the script that includes it, by the name it reads
    them under: filled in from these same constants, they shape the training examples (the
    window, the transcript's cut, its prompt and end) as much as the source does."""
    return {
        "WINDOW": stt_dataset.WINDOW_SAMPLES,
        "SAMPLE_RATE": stt_dataset.SAMPLE_RATE,
        "MAX_TOKENS": stt_dataset.MAX_TOKENS,
        "PROMPT_TOKENS": list(stt_dataset.PROMPT_TOKENS),
        "END_TOKEN": stt_dataset.END_TOKEN,
        "NEG": ATTENTION_NEG,
    }


def int4_cache(
    digests: Mapping[str, str] | None,
    calibration: Sequence[stt_dataset.Clip],
    tuning: Mapping[str, Any],
    language: str,
    *,
    processor: Mapping[str, str],
) -> Path | None:
    """The folder of this checkpoint's trained int4 weights (`tuned_grids`), shared by `convert
    litertlm`, `convert tflite` and `convert onnx`: whichever runs first trains and writes it, the
    others read it and train nothing, so every format holds the same int4 weights. Keyed by the
    checkpoint's digests, its feature extractor's and tokenizer's files (`processor`,
    `stt_dataset.processor_digests`), the recipe, litetune's version, the training script with the
    clip code and `gptq_core.py` it runs and the constants filled into it (`tune_constants`), the
    language, the clips (by content) and the settings.
    None for a checkpoint with no local weights to key by."""
    if not digests:
        return None
    clips = lambda cs: [[c["sha256"], c["completion"], c["language"]] for c in cs]  # noqa: E731
    key = {
        "litetune": __version__,
        "recipe": "int4",
        "checkpoint": dict(sorted(digests.items())),
        "processor": dict(sorted(processor.items())),
        "script": hashlib.sha256(TUNE_SOURCE.encode()).hexdigest(),
        "constants": tune_constants(),
        "clip_source": hashlib.sha256(stt_dataset.CLIP_SOURCE.encode()).hexdigest(),
        "core": hashlib.sha256(int4_gptq.CORE_FILE.read_bytes()).hexdigest(),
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
    problems += _graph_problems(found, "the graph section")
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


def _graph_problems(found: Mapping[str, Any], what: str) -> list[str]:
    """Why the graph `found` describes (`read_graph`, or a container's graph section read by
    `read_container`) is not the export's: no metadata names read, a `LiteRtStamp` among them,
    or bytes not shown to be the file the export wrote."""
    problems = []
    names = found.get("graph_metadata")
    if names is None:
        problems.append(f"{what}'s metadata was not read")
    elif "LiteRtStamp" in names:
        # The app reads the stamp LiteRT's AOT compiler writes, and loads NPU builds as bare
        # .tflite files only.
        problems.append(f"{what} carries a LiteRtStamp: it is compiled for an NPU")
    if found.get("graph_same") is not True:
        problems.append(f"{what} is not the file the export wrote")
    return problems


def _graph_check(precision: str, found: Mapping[str, Any] | None) -> Check:
    """The precision's bare `model.tflite`, read back by the script (`read_graph`): the bytes of
    the graph the export wrote, the file `convert litertlm` packs as a container's graph section
    (`_container_check` holds that section to the same file), with no `LiteRtStamp`."""
    name = GRAPH_CHECK.format(precision=precision)
    if not found:
        return Check.failed(name, f"the script reports no {GRAPH_NAME} for this precision")
    problems = _graph_problems(found, GRAPH_NAME)
    if problems:
        return Check.failed(
            name,
            f"the {GRAPH_NAME} is not the export's graph: " + "; ".join(problems),
            observed=dict(found),
        )
    return Check.passed(
        name,
        f"{GRAPH_NAME} ({str(found.get('graph_sha256', ''))[:12]}) is the file the export wrote",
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
    """Why the file's weights are not the int4 file's (`int4_rules`): its int4 block-32 fully
    connected weights and its int8 per-row output projection counted against the model's
    (`int4_modules`); a fully connected weight held otherwise; a convolution not at float32; any
    other constant held quantized or at float16 (`int4_weights` in the script)."""
    problems = []
    for found, expected, what in (
        ("fc_int4_found", "fc_expected", "int4 block-32 fully connected weights"),
        ("head_int8_found", "head_expected", "int8 per-row output projections"),
    ):
        want = info.get(expected)
        if not isinstance(want, int) or info.get(found) != want:
            problems.append(f"{info.get(found)} {what} in the file where the model has {want}")
    if info.get("not_int4_block32"):
        problems.append(
            f"fully connected weights neither int4 block-32 nor the int8 output projection "
            f"{info.get('not_int4_block32')}"
        )
    if info.get("conv_other"):
        problems.append(f"convolutions not float32 {info.get('conv_other')}")
    if info.get("quantized_other"):
        problems.append(f"other constants not float32 {info.get('quantized_other')}")
    return "; ".join(problems) or None


def _table_problem(info: Mapping[str, Any]) -> str | None:
    """Why the file's embedding table is not one int8 per-row tensor shared with the output
    projection."""
    tables = info.get("tables")
    if not isinstance(tables, list) or len(tables) != 1:
        return f"{tables!r} embedding tables in the file where the decoder has one"
    if not (tables[0].get("int8_per_row") and tables[0].get("shared")):
        return (
            f"the embedding table {tables[0].get('tensor')} is not int8 per row in the output "
            "projection's buffer"
        )
    return None


def _fp16_check(table: Mapping[str, Any]) -> Check:
    """The fp16 file's embedding table as the script read it back: a float32 one is the output
    projection's buffer too (`fp16_rules`), which the size guard alone does not show, since a
    second float32 copy of whisper-base's table still leaves the file below the fp32 export."""
    if table.get("table") == "int8":
        return Check.passed(FP16_CHECK, "the embedding table int8 per row, its own buffer")
    if table.get("table") == "float32" and table.get("shared") is True:
        return Check.passed(
            FP16_CHECK, "the embedding table float32, one buffer with the output projection"
        )
    return Check.failed(
        FP16_CHECK,
        "the fp16 file's float32 embedding table is not the output projection's buffer, "
        "so the file holds it twice",
        observed=dict(table),
    )


def _int4_check(info: Mapping[str, Any]) -> Check:
    coverage = _coverage_problem(info)
    table = _table_problem(info)
    if info.get("method") != "qat":
        if coverage or table:
            problems = [p for p in (coverage, table) if p]
            return Check.failed(
                INT4_CHECK,
                "the file's weights are not the int4 recipe's: " + "; ".join(problems),
                observed=dict(info),
            )
        return dataclasses.replace(
            Check.passed(
                INT4_CHECK,
                "weights rounded to nearest: the fully connected ones int4 in blocks of 32, the "
                "output projection int8 per row in the embedding table's buffer, the "
                "convolutions and every other constant float32",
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
    problems = [f"{key} {match[key]}" for key in ("unmatched", "absent") if match.get(key)]
    head = match.get("head") or {}
    if head.get("head") is not True:
        problems.append("the file's int8 output projection is not the one the script wrote")
    if head.get("table") is not True:
        problems.append("the file's int8 embedding table is not the one the script wrote")
    problems += [p for p in (coverage, table) if p]
    if problems:
        return Check.failed(
            INT4_CHECK,
            "the file's weights are not the ones the script wrote: " + "; ".join(problems),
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
    gptq = (qat.get("init") or {}).get("method") == "gptq"
    how = (
        " and ".join(steps)
        if steps
        else "GPTQ's integers for the encoder and the other float weights rounded to the grid"
        if gptq
        else "the float weights rounded to the grid"
    )
    once = (
        "; trained by an earlier convert of this checkpoint and read back here"
        if steps and (info.get("cache") or {}).get("read")
        else ""
    )
    check = Check.passed(
        INT4_CHECK,
        f"every one of the {match.get('pairs')} int4 fully connected weights and the int8 output "
        f"projection in the file equals the one {how} gave; the embedding table is the output "
        f"projection's int8 tensor; the convolutions and every other constant are "
        f"float32{once}",
        observed=dict(info),
    )
    caveats = []
    if not qat.get("trained"):
        caveats.append(f"int4 not trained by QAT: {qat.get('reason') or 'QAT did not run'}")
    if not tuning.get("tuned"):
        caveats.append(f"int4 not tuned: {tuning.get('reason') or 'the tuning did not run'}")
    if (
        qat.get("stopped") == "max_steps"
        and qat.get("trained")
        and qat.get("step_kept") == qat.get("steps")
    ):
        caveats.append(
            f"QAT stopped at its {qat.get('max_steps')} steps with the held-back KL still falling "
            "at its last check"
        )
    refused = (info.get("cache") or {}).get("refused")
    if refused:
        caveats.append(f"the int4 cache entry was not read ({refused}); trained again in its place")
    not_written = (info.get("cache") or {}).get("not_written")
    if not_written:
        caveats.append(f"the int4 weights were not kept for the next convert ({not_written})")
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
        names.append(f"{precision}/{request.file_name}")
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
    # Where the script reported the graph it read back: the container's section, or the file.
    report = "container" if request.fmt == FORMAT else "graph"
    for precision in request.precisions:
        path = request.output_dir / precision / request.file_name
        result.files[precision] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": stt_dataset.sha256_file(path),
            "graph_sha256": ((result.script.get("files") or {}).get(precision) or {})
            .get(report, {})
            .get("graph_sha256"),
            "recipe": recipe_name(
                precision,
                tuned=bool((result.calibration or {}).get("clips")),
                fp16_table=table,
                int4=result.script.get("int4"),
            ),
            "storage": FP16_TABLES[str(table)]["storage"]
            if precision == "fp16" and table in FP16_TABLES
            else STORAGE[precision],
        }
        events.artifact(str(path), name=f"{precision}/{request.file_name}")
    _add(
        result,
        events,
        Check.passed(
            FOLDER_CHECK,
            f"{len(request.precisions)} folders in {request.output_dir}, each a "
            f"{request.file_name} "
            "with the checkpoint's tokenizer beside it",
        ),
    )
