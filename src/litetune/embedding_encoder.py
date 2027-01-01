"""`convert` for an exported embedding family (`embedding_models.EXPORT`): the fine-tune's own
graphs, as an ONNX graph and as a LiteRT-LM embedding bundle, in fp32, fp16, int8 and int4.

`convert onnx --model <checkpoint>` and `convert litertlm --model <checkpoint>` land here when the
checkpoint's `litetune.json` is an embedding record of such a family (bge-small-en-v1.5). There
is no published file to graft into, as there is for EmbeddingGemma 2 (`embedding_export`), so the
graphs are exported from the checkpoint. Every precision is written unless `--recipe` names some.

**The function exported** is what sentence-transformers computes for the checkpoint: the
transformer, then the pooling its 1_Pooling/config.json names (the first token for CLS, the
masked mean otherwise), then the L2 normalisation its modules.json ends in. All three are inside
each graph, so the vector an application reads is the sentence embedding itself.

- **ONNX** (`envs.ONNX_EXPORT`): `torch.onnx.export(..., dynamo=True)` at opset `OPSET`, inputs
  `input_ids` and `attention_mask` (int64, batch and length dynamic), output
  `sentence_embedding`, the name flutter_edge_ai's ONNX embedding backend reads first
  (`flutter_edge_ai_onnx/lib/src/embedding/ort_client.dart:101-109`). One file, `model.onnx`,
  with no external data (`MAX_ONNX_BYTES`), and the tokenizer files beside it.
  `fp16` stores every float32 initializer of at least `HALF_MIN_ELEMENTS` values in float16, read
  through a Cast to float32, so every operator computes as in fp32 (the meaning `fp16` has on
  the VLA path, `vla_convert`). `int8` and `int4` fold the exporter's Transposes of weights into
  constants (`vla_convert.FOLD_TRANSPOSES_SOURCE`) and write every MatMul with a constant weight
  as com.microsoft MatMulNBits by onnxruntime's MatMulNBitsQuantizer, symmetric, blocks of 32:
  `int8` 8 bits with `accuracy_level` 4 (`vla_convert.INT8_NBITS`), `int4` 4 bits rounded to
  nearest with the level unset and the other initializers as `fp16` stores them. The attention
  products of two activations have no weight and stay float32, and so does the token table,
  which a Gather reads: so the `int8` file is larger than the `fp16` one. ONNX `int4` is rounded
  to nearest, not GPTQ's: on bge-small-en-v1.5 tuned on banking77 it passed `verify`'s gate on
  the CPU and WebGPU (MEASUREMENTS.md, "bge-small-en-v1.5: a decider fine-tuned and exported").
- **LiteRT-LM** (`envs.EXPORT`): a `.litertlm` with LiteRT-LM's generic embedding model type
  (`runtime/proto/embedding_model_type.proto`, `GenericEmbeddingModel`), built by
  litert-lm-builder from three sections and an `EmbeddingMetadata`:
  an `embedder` graph, one token id (int32 [1, 1]) to its row of the token table; a
  `text_encoder` graph with one signature per length in `TEXT_SIGNATURES` up to the model's own
  position table, each named `encoder_<n>`, taking `embeddings` [1, n, width] and `input_mask`
  [1, n] float32 and giving the sentence embedding [1, width]; and the checkpoint's
  tokenizer.json, uncut (`embedding_tokenizer`), as an `HF_Tokenizer` section. In LiteRT-LM's
  source at v0.20.1 (`runtime/executor/embedding_litert_compiled_model_executor.cc`) the engine
  takes only
  signatures whose key starts with "encoder" (lines 101, 124), finds the inputs by those two
  names (103-104) and fills the mask with 1 for a token and 0 for padding (447-449); its HF
  tokenizer adds no special tokens (`support/tokenizer/huggingface_tokenizer.cc:73`), so the
  metadata declares the family's own as `bos_token` and `eos_token`, and `max_input_length` is
  the largest signature. The encoder adds the position and token-type rows itself, and masks
  padding with -10000, which a float16 activation holds: the smallest float32 there made the
  Mac GPU's float16 vectors NaN (2026-12-25). The text encoder section declares
  `prefer_activation_type` fp32 (`ACTIVATION_TYPE`): with the runtime's default, float16, the
  Mac GPU's fp32 file gave vectors at a mean cosine of 0.63 to the reference, and with fp32 at
  1.0 (2026-12-25, 50 sentences). Each precision is litetune's recipe of that name for the LLM path
  (`recipes.ALIASES`), `int4` excepted (`INT4_RECIPE`), applied by litert-quantizer to both graphs.
  `int4`'s fully connected weights are GPTQ's, as on the LLM path (`int4_gptq`): the recipe rounded
  to nearest cost the decider a resolved 0.0084 ±0.0042 in a draw of the 10-shot gate and left it
  inconclusive on both backends (MEASUREMENTS.md, same section). GPTQ (`gptq_core`) runs in the
  export environment on `CALIBRATION_ROWS` training rows on an encoder written with each LayerNorm's
  scale and shift moved into the weights that read it (`folded_encoder`, held to the model in
  float32 first), whose text encoder is then quantized with the readback rules
  (`recipes.readback_recipe`); the file is refused unless every int4 fully connected weight in it
  equals one GPTQ wrote. The token table is the recipe's int4, rounded to nearest.

**Parity.** The reference is sentence-transformers itself (`REFERENCE_SCRIPT`, in
`envs.EMBED_TRAIN`, the environment `tune` trained in): the checkpoint loaded with its own
modules on the CPU in float32 at `max_seq_length` the family's position table, one text at a
time. Each file is run where it was written -- ONNX Runtime's CPU provider; LiteRT-LM's
`EmbeddingEngine` on the CPU at the threads `devices.runtime_cpu_threads` gives, tokenizer and
special tokens from the bundle -- on the first `PARITY_ROWS` texts of the held-out rows `tune`
wrote beside the checkpoint, each behind the decider's prefix, and compared by cosine. A file
whose least cosine is under its precision's `PARITY_FLOORS`, or with a vector that is not
finite or has a zero norm, is not published: such a graph does not compute the model. The
floors are litetune's, not a measurement of the decider, which `verify` measures. Each file is
also given a long input (at most `LONG_INPUT_TOKENS`, within `LONG_INPUT_SLACK` of it, under the
position table), which it must embed whole, to the floor against the reference's vector of the
whole text, and an input past the position table (`OVER_INPUT_TOKENS` or more), which it must
refuse rather than cut, with the error the runtime gives a text past its positions
(`OVER_REFUSALS`); any other error fails the file. Both are decoded from the held-out texts'
token ids, cut to their length, never joined texts. Where the family's modules end in
Normalize, every vector the file gives -- each text, the long input, the padded batch -- must be
unit length as it comes out (`UNIT_NORM_TOLERANCE`): the cosine alone would pass a graph
without the normalisation. LiteRT-LM's engine is asked not to normalise here, so the norms are
the graph's; `verify` runs it asked to, as flutter_edge_ai does. The ONNX graph is run on one
right-padded batch of up to eight texts, the first of each token length before the rest, and
must give one vector per text, each against the same text alone. The tokenizer
shipped is the checkpoint's with no truncation and no padding (`embedding_tokenizer`). Every
weight must be held in its recipe's type (`WEIGHT_TYPES`): a quantizer that skipped a weight
leaves the file refused, not published under a name it does not hold.

Each precision is published into `<output-dir>/<precision>/` with `convert.json`
(`EMBEDDING_CONVERT_SCHEMA`, `kind` "export"), staged first and moved into place in one rename
that refuses an existing destination (`onnx_convert.rename_no_replace`); every file is hashed
and searched for a local path first.
"""

from __future__ import annotations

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
from typing import Any, Final, Literal

from litetune import devices, envs, int4_gptq, recipes
from litetune.checks import Check, CheckSet, Outcome
from litetune.decisions import state_problem
from litetune.embedding_export import (
    EMBEDDING_CONVERT_SCHEMA,
    EXPORT_KIND,
    ONNX_OUTPUT,
    REPORT_NAME,
)
from litetune.embedding_models import (
    DECIDER_PREFIX,
    UNIT_NORM_TOLERANCE,
    EmbeddingFamily,
    family_of,
)
from litetune.embedding_tokenizer import (
    TOKENIZER_FILES,
    TokenizerFileError,
    cut_problem,
    write_uncut,
)
from litetune.embedding_tune import EmbeddingRecord
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.onnx_convert import folder_digests, local_paths, rename_no_replace
from litetune.owned import output_root
from litetune.storage import hash_file
from litetune.vla_convert import FOLD_TRANSPOSES_SOURCE, HALF_MIN_ELEMENTS, INT8_NBITS

logger = logging.getLogger(__name__)

Format = Literal["onnx", "litertlm"]
FORMATS: Final[tuple[str, ...]] = ("onnx", "litertlm")
PRECISIONS: Final[tuple[str, ...]] = ("fp32", "fp16", "int8", "int4")
KIND: Final = EXPORT_KIND

ONNX_FILE: Final = "model.onnx"
LITERT_FILE: Final = "model.litertlm"
ARTIFACT: Final[Mapping[str, str]] = {"onnx": ONNX_FILE, "litertlm": LITERT_FILE}
SCRIPT_NAME: Final[Mapping[str, str]] = {
    "onnx": "embedding_onnx_export.py",
    "litertlm": "embedding_litert_export.py",
}
OUTPUT_NAME: Final = ONNX_OUTPUT
OPSET: Final = 18
# protobuf's limit on one message; past it the weights would need an external data file, which
# flutter_edge_ai's single-file ONNX pass does not open (`onnx_embedding_pass.dart:43`).
MAX_ONNX_BYTES: Final = 2**31 - 1
# The LiteRT text encoder's signature lengths: the engine runs the smallest one an input fits.
# Capped by the family's position table (`EmbeddingFamily.max_input_tokens`).
TEXT_SIGNATURES: Final[tuple[int, ...]] = (16, 32, 64, 128, 256, 512)
ACTIVATION_TYPE: Final = "fp32"
# int4 on ONNX: 4-bit MatMulNBits rounded to nearest (module docstring).
INT4_NBITS: Final[Mapping[str, Any]] = {
    "bits": 4,
    "block_size": 32,
    "symmetric": True,
    "accuracy_level": None,
}

# The held-out rows `tune` writes beside the checkpoint (`embedding_tune`), and how many of them
# the parity check embeds.
HELDOUT_ROWS: Final = "embed_heldout_rows.jsonl"
PARITY_ROWS: Final = 256
# LiteRT-LM int4's GPTQ (module docstring): calibration texts drawn from the training rows `tune`
# writes beside the checkpoint, as many and with the seed `convert litertlm`'s GPTQ of a language
# model uses (`int4_gptq`), in batches of `GPTQ_BATCH`.
TRAIN_ROWS: Final = "embed_train_rows.jsonl"
CALIBRATION_ROWS: Final = int4_gptq.CALIBRATION_ROWS
CALIBRATION_SEED: Final = int4_gptq.SEED
GPTQ_BATCH: Final = 32
GPTQ_CORE: Final = "gptq_core.py"
# The least cosine to sentence-transformers a file must reach on every parity text, per
# precision: litetune's floors for "this graph computes the model", set under what each
# precision gave on bge-small-en-v1.5 (MEASUREMENTS.md, "bge-small-en-v1.5: a decider
# fine-tuned and exported"); the decider's cost is `verify`'s.
PARITY_FLOORS: Final[Mapping[str, float]] = {
    "fp32": 0.9999,
    "fp16": 0.999,
    "int8": 0.99,
    "int4": 0.9,
}
# The long input every file must embed whole, and the one past the position table it must refuse
# (`input_checks`), prefix and special tokens included: the reference script decodes the
# held-out texts' token ids, cycled, cut to the most ids whose text is at most
# `LONG_INPUT_TOKENS` tokens, and to the fewest whose text is `OVER_INPUT_TOKENS` or more
# (`sized_text`). 300 is past the 128 a cut tokenizer gave (`embedding_tokenizer`) and under
# bge-small-en-v1.5's 512 positions. A decoded text re-tokenizes to about one token per id,
# not always exactly: the long input is refused under `LONG_INPUT_TOKENS - LONG_INPUT_SLACK`.
LONG_INPUT_TOKENS: Final = 300
LONG_INPUT_SLACK: Final = 16
OVER_INPUT_TOKENS: Final = 600
# The error each runtime gives the input past the model, by its type's name and a part of its
# message: anything else the run raises is not a refusal. ONNX Runtime's, as the r2 exports of
# bge-small-en-v1.5 gave it (an Expand of a [1, 512] constant, gathered at a Slice of the
# position ids, to the input's shape); LiteRT-LM's
# from `embedding_engine_impl.cc` ("Input sequence length (608) exceeds maximum supported
# signature length (512)."). The ONNX folder's convert.json records `max_input_tokens`, and
# `embedding_verify` refuses a text past it before the session runs.
OVER_REFUSALS: Final[Mapping[str, tuple[str, str]]] = {
    "onnx": ("InvalidArgument", "Status Message: invalid expand shape"),
    "litertlm": ("LiteRtLmError", "exceeds maximum supported signature length"),
}
# How every fully connected weight of the encoder's layers is held, per format and precision
# (the scripts' `weight_types` and `weight_audit`): fp32 as float32, fp16 as float16, int8 and
# int4 as their integers. A file holding any other way is refused. The LiteRT embedder's token
# table, its largest constant, is held to the same type.
WEIGHT_TYPES: Final[Mapping[str, Mapping[str, str]]] = {
    "onnx": {"fp32": "FLOAT", "fp16": "FLOAT16", "int8": "MatMulNBits:8", "int4": "MatMulNBits:4"},
    "litertlm": {"fp32": "FLOAT32", "fp16": "FLOAT16", "int8": "INT8", "int4": "INT4"},
}
# The reference script's torch threads.
REFERENCE_THREADS: Final = 4
# A whole convert of a 33M-parameter encoder took minutes on a Mac mini; a bound, not a
# measurement of anything larger.
DEFAULT_TIMEOUT_S: Final = 2 * 3600

REQUEST_CHECK: Final = "embedding export request"
REFERENCE_CHECK: Final = "embedding export reference"
ENV_CHECK: Final = "embedding export environment"
EXPORT_CHECK: Final = "embedding export"
BUILD_CHECK: Final = "embedding {format} build {recipe}"
PARITY_CHECK: Final = "embedding {format} parity {recipe}"
PUBLISH_CHECK: Final = "embedding {format} publish {recipe}"

NOT_VERIFIED: Final = (
    "written and compared with sentence-transformers on the parity texts only; the decider the "
    "application builds from it has not been measured: `litetune verify` measures it"
)
NOT_ON_APP: Final = (
    "the file was run here by the runtime's Python package on this host, not by "
    "flutter_edge_ai on a device"
)


class EncoderExportError(ValueError):
    """A request this path will not run. Not a statement about any model."""


def recipe_problem(recipes_given: Sequence[str]) -> str | None:
    """Why `--recipe` is not a list of this path's precisions, or None."""
    unknown = [r for r in recipes_given if r not in PRECISIONS]
    if unknown:
        return (
            f"--recipe {', '.join(unknown)}: an exported embedding model is written in "
            f"{', '.join(PRECISIONS)}; name some of those, or none for all four"
        )
    if len(set(recipes_given)) != len(recipes_given):
        return f"--recipe repeats a precision: {list(recipes_given)}"
    return None


@dataclass(frozen=True)
class EncoderExportRequest:
    model: Path
    output_dir: Path
    format: Format
    recipes: tuple[str, ...] = PRECISIONS
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True

    def __post_init__(self) -> None:
        if self.format not in FORMATS:
            raise EncoderExportError(f"format {self.format!r} is not one of {FORMATS}")
        given = tuple(self.recipes) or PRECISIONS
        if (problem := recipe_problem(given)) is not None:
            raise EncoderExportError(problem)
        # In PRECISIONS' order, whatever order they were given in.
        object.__setattr__(self, "recipes", tuple(p for p in PRECISIONS if p in given))
        if self.timeout_s < 1:
            raise EncoderExportError(f"timeout_s must be at least 1, got {self.timeout_s}")
        object.__setattr__(self, "model", Path(self.model))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))

    @property
    def env(self) -> envs.StageEnv:
        return envs.ONNX_EXPORT if self.format == "onnx" else envs.EXPORT

    @property
    def reference_env(self) -> envs.StageEnv:
        """Where the reference runs: sentence-transformers, as `tune` trained with it."""
        return envs.EMBED_TRAIN

    @property
    def gptq(self) -> bool:
        """Whether this export runs GPTQ: LiteRT-LM int4 (module docstring)."""
        return self.format == "litertlm" and "int4" in self.recipes

    def dir_for(self, recipe: str) -> Path:
        return self.output_dir / recipe

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": str(self.model),
            "output_dir": str(self.output_dir),
            "format": self.format,
            "recipes": list(self.recipes),
            "timeout_s": self.timeout_s,
        }


@dataclass
class EncoderExportResult:
    request: EncoderExportRequest
    checks: CheckSet
    family: EmbeddingFamily | None = None
    answer: dict[str, Any] | None = None
    folders: dict[str, str] = field(default_factory=dict)
    reports: dict[str, dict[str, Any]] = field(default_factory=dict)
    seconds: float | None = None
    stderr_tail: str = ""
    limitations: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    def limitation(self, text: str) -> None:
        if text not in self.limitations:
            self.limitations.append(text)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": EMBEDDING_CONVERT_SCHEMA,
            "kind": KIND,
            "outcome": self.outcome.value,
            "verified": False,
            "unverified_reason": NOT_VERIFIED,
            "request": self.request.as_dict(),
            "base_model": self.family.model if self.family else None,
            "folders": dict(self.folders),
            "precisions": {
                name: {
                    "parity": report.get("parity"),
                    "bytes": _mapping(report.get("file")).get("bytes"),
                }
                for name, report in self.reports.items()
            },
            "seconds": round(self.seconds, 1) if self.seconds is not None else None,
            "checks": self.checks.as_dict(),
            "stderr_tail": self.stderr_tail,
            "limitations": list(self.limitations),
        }


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def parity_texts(model: Path, limit: int = PARITY_ROWS) -> tuple[list[str], Path]:
    """The first `limit` texts of the held-out rows `tune` wrote beside `model`, and that file.
    Raises `EncoderExportError` when there is no such file or it has no text rows."""
    return _row_texts(Path(model).parent / HELDOUT_ROWS, model, limit)


def calibration_texts(model: Path) -> tuple[list[str], Path]:
    """`CALIBRATION_ROWS` texts of the training rows `tune` wrote beside `model`, drawn with
    `CALIBRATION_SEED` (all of them when there are fewer), in the file's order."""
    texts, path = _row_texts(Path(model).parent / TRAIN_ROWS, model, None)
    if len(texts) > CALIBRATION_ROWS:
        keep = sorted(random.Random(CALIBRATION_SEED).sample(range(len(texts)), CALIBRATION_ROWS))
        texts = [texts[i] for i in keep]
    return texts, path


def _row_texts(path: Path, model: Path, limit: int | None) -> tuple[list[str], Path]:
    """The texts of the rows `tune` wrote at `path`, the first `limit` (all for None).

    Each text is a decision state, checked as `prepare` checks one: a file
    written by hand or by another release reaches here without `tune`.
    """
    if not path.is_file():
        raise EncoderExportError(
            f"there is no {path.name} beside {model}: convert reads the rows `tune` wrote into "
            "its output directory (held-out ones to compare each file with the checkpoint, "
            "training ones to calibrate int4), so give the model/ directory inside it"
        )
    texts: list[str] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                text = row.get("text") if isinstance(row, dict) else None
                if not isinstance(text, str):
                    raise EncoderExportError(f"{path}:{lineno} has no 'text'")
                problem = state_problem(text)
                if problem is not None:
                    raise EncoderExportError(f"{path}:{lineno}: {problem}")
                texts.append(text)
                if len(texts) == limit:
                    break
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.exception("could not read %s", path)
        raise EncoderExportError(f"{path} could not be read: {exc}") from exc
    if not texts:
        raise EncoderExportError(f"{path} has no rows")
    return texts, path


def signatures_for(family: EmbeddingFamily) -> tuple[int, ...]:
    """The LiteRT text encoder's signature lengths for `family`: `TEXT_SIGNATURES` up to its
    position table, which is the largest one."""
    cap = family.max_input_tokens
    if cap is None:
        raise EncoderExportError(f"{family.model} records no position table to size signatures by")
    lengths = tuple(n for n in TEXT_SIGNATURES if n < cap) + (cap,)
    return lengths


def record_problem(record: EmbeddingRecord) -> str | None:
    """Why `record` is not a checkpoint this path exports, or None."""
    family = family_of(record.base_model)
    if family is None or not family.exported:
        return (
            f"the checkpoint records {record.base_model}, which convert writes into Google's file "
            "rather than exporting"
        )
    if record.base_model_revision != family.revision:
        return (
            f"the checkpoint records {family.model} at {record.base_model_revision}, not "
            f"{family.revision}"
        )
    if record.is_image or record.modality != "text":
        return f"the checkpoint records modality {record.modality!r}; {family.model} takes text"
    if record.prefix != DECIDER_PREFIX or record.prompt_name != family.prompt_name:
        return (
            f"the checkpoint was trained with prompt {record.prompt_name!r} = {record.prefix!r}, "
            f"not {family.prompt_name!r} = {DECIDER_PREFIX!r}, the decider's prefix"
        )
    return None


# An encoder's int4: block-32 int4 everywhere, its token table too, the layout its GPTQ, its
# readback and its file checks were built and measured with. The LLM path's `int4` keeps its
# table at int8 now (`recipes.ALIASES`); an encoder has not been converted that way.
INT4_RECIPE: Final = "dynamic_wi4b32_afp32"


def litert_recipe_argument(precision: str) -> str | None:
    """What litert-quantizer is given for `precision`: None for fp32, `INT4_RECIPE` for int4,
    else the LLM path's recipe of that name (`recipes.ALIASES`), a rules file or the quantizer's
    own recipe name."""
    if precision == "int4":
        return INT4_RECIPE
    resolved = recipes.resolve(precision)
    if resolved == recipes.NO_QUANTIZATION:
        return None
    return recipes.toolchain_argument(precision)


def script_spec(
    request: EncoderExportRequest,
    family: EmbeddingFamily,
    texts_path: Path,
    out: Path,
    answer: Path,
    calibration: Path | None = None,
    *,
    tokenizer: Path,
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    """What the export script reads: it writes each precision under `out` and its answer to
    `answer`, outside `out`, so that a script stopped before making `out` still answers.
    `calibration`, the calibration texts, is given where LiteRT-LM int4 is GPTQ's; `tokenizer`
    is the folder of the tokenizer files shipped (`embedding_tokenizer.write_uncut`), and
    `reference` where the reference script's vectors and ids are, with its long inputs."""
    spec: dict[str, Any] = {
        "model": str(request.model),
        "tokenizer": str(tokenizer),
        "reference": dict(reference),
        "out": str(out),
        "recipes": list(request.recipes),
        "texts": str(texts_path),
        "prefix": DECIDER_PREFIX,
        "pooling": family.pooling,
        "normalize": family.normalize,
        "max_input_tokens": family.max_input_tokens,
        "embedding_dim": family.embedding_dim,
        "parity_floors": dict(PARITY_FLOORS),
        "answer": str(answer),
        "output_name": OUTPUT_NAME,
        "over_refusal": list(OVER_REFUSALS[request.format]),
        "unit_tolerance": UNIT_NORM_TOLERANCE if family.normalize else None,
    }
    if request.format == "onnx":
        spec |= {
            "opset": OPSET,
            "max_bytes": MAX_ONNX_BYTES,
            "half_min_elements": HALF_MIN_ELEMENTS,
            "int8": dict(INT8_NBITS),
            "int4": dict(INT4_NBITS),
            "pad_token_id": family.pad_token_id,
        }
    else:
        spec |= {
            "signatures": list(signatures_for(family)),
            "bos_token_id": family.bos_token_id,
            "eos_token_id": family.eos_token_id,
            "activation_type": ACTIVATION_TYPE,
            # As `verify` runs LiteRT-LM on this host: one thread where SME2 is present.
            "cpu_threads": devices.runtime_cpu_threads(REFERENCE_THREADS).used,
            "quantizer": {p: litert_recipe_argument(p) for p in request.recipes},
            "recipe_names": {
                p: INT4_RECIPE if p == "int4" else recipes.resolve(p) for p in request.recipes
            },
        }
        if calibration is not None:
            readback = recipes.readback_recipe(INT4_RECIPE)
            if readback is None:
                raise EncoderExportError("litetune has no readback rules for int4")
            spec["gptq"] = {
                "calibration": str(calibration),
                "batch": GPTQ_BATCH,
                "readback": str(readback),
            }
    return spec


def reference_spec(
    request: EncoderExportRequest,
    family: EmbeddingFamily,
    texts_path: Path,
    where: Path,
) -> dict[str, Any]:
    """What `REFERENCE_SCRIPT` reads; it writes into `where`."""
    return {
        "model": str(request.model),
        "modules": ["Transformer", "Pooling"] + (["Normalize"] if family.normalize else []),
        "prefix": DECIDER_PREFIX,
        "texts": str(texts_path),
        "max_input_tokens": family.max_input_tokens,
        "long_tokens": LONG_INPUT_TOKENS,
        "over_tokens": OVER_INPUT_TOKENS,
        "threads": REFERENCE_THREADS,
        "vectors": str(where / "reference.npy"),
        "ids": str(where / "reference_ids.json"),
        "answer": str(where / "reference.json"),
    }


def reference_problem(answer: Any, family: EmbeddingFamily, rows: int) -> str | None:
    """Why the reference script's answer cannot stand for the checkpoint, or None."""
    a = _mapping(answer)
    if a.get("ok") is not True:
        return f"the reference stopped: {str(a.get('reason'))[:900]}" if a else "no answer"
    if a.get("rows") != rows:
        return f"the reference embedded {a.get('rows')} texts, not {rows}"
    if a.get("max_seq_length") != family.max_input_tokens:
        return (
            f"sentence-transformers ran at max_seq_length {a.get('max_seq_length')}, not the "
            f"model's {family.max_input_tokens}"
        )
    long, over = _mapping(a.get("long")), _mapping(a.get("over"))
    cap = family.max_input_tokens or 0
    least = LONG_INPUT_TOKENS - LONG_INPUT_SLACK
    most = min(LONG_INPUT_TOKENS, cap)
    if not isinstance(long.get("tokens"), int) or not least <= long["tokens"] <= most:
        return f"the long input is {long.get('tokens')} tokens, not {least} to {most}"
    if not isinstance(over.get("tokens"), int) or over["tokens"] < max(OVER_INPUT_TOKENS, cap + 1):
        return (
            f"the input past the model is {over.get('tokens')} tokens, not "
            f"{max(OVER_INPUT_TOKENS, cap + 1)} or more"
        )
    if not isinstance(long.get("text"), str) or not isinstance(over.get("text"), str):
        return "the reference gives no long inputs' texts"
    return None


def export_script(fmt: str) -> str:
    """The export script for `fmt`: the shared head, then the format's own part."""
    if fmt == "onnx":
        return _HEAD + FOLD_TRANSPOSES_SOURCE + _ONNX
    return _HEAD + _LITERT


# ---------------------------------------------------------------------------
# The scripts
# ---------------------------------------------------------------------------
#
# The helpers above `main` take the modules they use, so the tests run the ones that need only
# numpy in this process.

REFERENCE_SCRIPT: Final = r'''
"""The reference of an exported embedding family's convert: sentence-transformers itself.

Reads a spec JSON from argv[1] {model, modules, prefix, texts, max_input_tokens, long_tokens,
over_tokens, threads, vectors, ids, answer}. Loads the checkpoint with its own modules on the
CPU in float32, at `max_seq_length` the family's position table, and embeds each text behind the
prefix one at a time, then a long input of at most `long_tokens` (`sized_text`). Writes
the vectors (numpy.save, float64) to spec["vectors"], the ids sentence-transformers' tokenizer
gives each (special tokens included, no truncation) to spec["ids"], and the answer JSON:
  {"ok": true, "rows", "long": {"text", "tokens"}, "over": {"text", "tokens"}, "modules",
   "max_seq_length", "versions", "seconds"} or {"ok": false, "phase", "reason"}.
"over" is an input of `over_tokens` or more (`sized_text`), past the model, which no file may
embed. Both are decoded from the texts' token ids, not joined texts: two texts each under the
model can join past it.
"""
import importlib.metadata
import json
import sys
import time
import traceback
from pathlib import Path


def sized_text(count, decode, pool, prefix, target, over):
    """A text decoded from the first ids of `pool`, cycled, at its length.

    `count(text)` is its tokens, special tokens included; `decode(ids)` the text of ids. With
    `over` False, the text of the most ids whose `count(prefix + text)` is at most `target`;
    with `over` True, of the fewest at which it is `target` or more. None when `pool` is empty
    or no cut gets there."""
    if not pool:
        return None
    best = None
    for n in range(1, 2 * target + len(pool) + 1):
        ids = [pool[i % len(pool)] for i in range(n)]
        text = decode(ids)
        tokens = count(prefix + text)
        if over and tokens >= target:
            return text
        if not over:
            if tokens > target:
                return best
            best = text
    return None if over else best


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    answer = {"ok": False}
    started = time.time()
    try:
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(spec["threads"])
        st = SentenceTransformer(spec["model"], device="cpu",
                                 model_kwargs={"dtype": torch.float32})
        st.max_seq_length = spec["max_input_tokens"]
        modules = [type(m).__name__ for m in st]
        if modules != spec["modules"]:
            raise ValueError(f"the checkpoint's modules are {modules}, not {spec['modules']}")
        prefix = spec["prefix"]

        def ids_of(text):
            return st.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]

        def count(text):
            return len(ids_of(text))

        texts = json.loads(Path(spec["texts"]).read_text(encoding="utf-8"))
        limit = spec["max_input_tokens"]
        if not spec["long_tokens"] <= limit < spec["over_tokens"]:
            raise ValueError(f"the long inputs' lengths {spec['long_tokens']} and "
                             f"{spec['over_tokens']} do not stand either side of {limit}")
        pool = [i for t in texts
                for i in st.tokenizer(t, add_special_tokens=False)["input_ids"]]

        def decode(ids):
            return st.tokenizer.decode(ids, skip_special_tokens=True)

        long_text = sized_text(count, decode, pool, prefix, spec["long_tokens"], over=False)
        over_text = sized_text(count, decode, pool, prefix, spec["over_tokens"], over=True)
        if long_text is None or over_text is None:
            raise ValueError("the parity texts' ids do not cut into the long inputs")
        every = [*texts, long_text]
        ids = [ids_of(prefix + t) for t in every]
        longest = max(len(i) for i in ids)
        if longest > spec["max_input_tokens"]:
            raise ValueError(f"an input is {longest} tokens, past the model's "
                             f"{spec['max_input_tokens']}")
        vectors = st.encode(every, prompt=prefix, batch_size=1, convert_to_numpy=True,
                            normalize_embeddings=False, show_progress_bar=False)
        np.save(spec["vectors"], np.asarray(vectors, dtype=np.float64))
        Path(spec["ids"]).write_text(json.dumps(ids), encoding="utf-8")
        answer = {
            "ok": True,
            "rows": len(texts),
            "long": {"text": long_text, "tokens": len(ids[-1])},
            "over": {"text": over_text, "tokens": count(prefix + over_text)},
            "modules": modules,
            "max_seq_length": st.max_seq_length,
            "versions": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "sentence-transformers", "numpy")},
            "seconds": round(time.time() - started, 1),
        }
    except Exception as exc:  # noqa: BLE001 -- the script's top: every failure is answered
        answer = {"ok": False, "phase": "reference",
                  "reason": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}"}
    Path(spec["answer"]).write_text(json.dumps(answer, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


_HEAD: Final = r'''
"""Export a sentence-transformers encoder's sentence embedding; see litetune.embedding_encoder.

Reads a spec JSON from argv[1]; writes each precision's file into spec["out"]/<precision>/ and
the answer JSON to spec["answer"]:
  {"ok": true, "versions", "reference", "recipes": {p: {"ok": true, "parity", "audit", "bytes",
   "seconds", "recipe"} | {"ok": false, "phase", "reason"}}, ...}
  or {"ok": false, "phase", "reason"}.
"""
import importlib.metadata
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path


class Stopped(Exception):
    def __init__(self, phase, reason):
        super().__init__(reason)
        self.phase = phase
        self.reason = reason


def phase(name, fn):
    """`fn()`, any exception it raises turned into `Stopped(name, ...)`."""
    try:
        return fn()
    except Stopped:
        raise
    except Exception as exc:
        raise Stopped(name, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}")


def versions(names):
    out = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def cosines(np, a, b):
    """Row-wise cosine of two float arrays of the same shape, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def usable(np, v):
    """Per row of `v`: every value finite and a norm that is finite and above zero."""
    v = np.asarray(v, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        norms = np.linalg.norm(v, axis=1)
    return np.isfinite(v).all(axis=1) & np.isfinite(norms) & (norms > 0)


def one_vector(np, output, dim):
    """The one vector of a single text's `output`, which must be shaped (1, `dim`): a graph
    giving more rows for one text, or another width, is an error, never its first row."""
    output = np.asarray(output)
    if output.shape != (1, dim):
        raise ValueError(f"one text gave an output shaped {list(output.shape)}, not [1, {dim}]")
    return output[0]


def unit_norms(np, v, tol):
    """How far the L2 norm of each row of `v` is from 1, as the file gave it: {"max_dev",
    "tolerance", "within"}, `within` when every row's is at most `tol`. None when `tol` is None
    (a family whose modules do not normalise)."""
    if tol is None:
        return None
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 2 or not len(v):
        return {"max_dev": None, "tolerance": tol, "within": False}
    with np.errstate(invalid="ignore", over="ignore"):
        dev = np.abs(np.linalg.norm(v, axis=1) - 1.0)
    if not np.isfinite(dev).all():
        return {"max_dev": None, "tolerance": tol, "within": False}
    worst = float(dev.max())
    return {"max_dev": worst, "tolerance": tol, "within": worst <= tol}


def parity(np, got, ref, floor):
    """The cosine of each file vector to the reference's, and whether every one reaches `floor`.
    A row with a value that is not finite or a zero norm, on either side, is a failure whatever
    its cosine, and so is a cosine that is not finite."""
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if got.shape != ref.shape:
        return {"rows": int(len(got)), "finite": False, "unusable_rows": None,
                "shape": [list(got.shape), list(ref.shape)], "cos_min": None, "cos_mean": None,
                "max_abs": None, "floor": floor, "within": False}
    bad = int((~(usable(np, got) & usable(np, ref))).sum())
    c = cosines(np, got, ref) if bad == 0 and len(got) else None
    least = float(np.min(c)) if c is not None else None
    finite = bad == 0 and least is not None and bool(np.isfinite(c).all())
    return {
        "rows": int(len(got)),
        "finite": finite,
        "unusable_rows": bad,
        "cos_min": least if finite else None,
        "cos_mean": float(np.mean(c)) if finite else None,
        "max_abs": float(np.abs(got - ref).max()) if finite else None,
        "floor": floor,
        "within": bool(finite and least >= floor),
    }


def padded_check(np, batch, alone, mask, tol):
    """The least cosine of each padded-batch vector to the same text's vector alone (`alone`,
    those texts' vectors in the batch's order), with `mask` the batch's attention mask; None,
    with the count, when the batch is not one vector per text, holds no padding, a row on either
    side is unusable (`usable`) or a cosine is not finite. The batch's raw norms are
    `unit_norms`'."""
    batch = np.asarray(batch, dtype=np.float64)
    alone = np.asarray(alone, dtype=np.float64)
    mask = np.asarray(mask)
    said = {"rows": int(len(alone)), "padding": int((mask == 0).sum()),
            "lengths": sorted({int(n) for n in mask.sum(axis=1)}),
            "norms": unit_norms(np, batch, tol)}
    if batch.shape != alone.shape or not len(alone):
        return {**said, "unusable_rows": None, "cos_min": None,
                "shape": [list(batch.shape), list(alone.shape)]}
    bad = int((~(usable(np, batch) & usable(np, alone))).sum())
    if bad:
        return {**said, "unusable_rows": bad, "cos_min": None}
    c = cosines(np, batch, alone)
    least = float(np.min(c))
    return {**said, "unusable_rows": 0, "cos_min": least if bool(np.isfinite(c).all()) else None}


def pool(torch, hidden, mask, pooling, normalize):
    """The sentence embedding of `hidden` [b, n, d] under `mask` [b, n] (1 a token, 0 padding),
    as sentence-transformers' Pooling then Normalize compute it. Written in what numpy arrays
    take too, `torch` giving only `clamp` and `nn.functional.normalize`, so the tests run it."""
    if pooling == "cls":
        v = hidden[:, 0]
    elif pooling == "mean":
        m = mask[..., None] * 1.0
        v = (hidden * m).sum(1) / torch.clamp(m.sum(1), min=1e-9)
    else:
        raise ValueError(f"no pooling named {pooling!r}")
    return torch.nn.functional.normalize(v, p=2, dim=-1) if normalize else v


def with_positions(embeddings, position_table, token_type_row):
    """BERT's embedding sum after the token table: each position's row of `position_table` and
    the token type 0 row, added to `embeddings` [b, n, d] (the LayerNorm is the caller's)."""
    n = embeddings.shape[1]
    return embeddings + position_table[:n][None] + token_type_row


def padding_bias(mask):
    """The additive attention bias of a float `mask` [b, n]: 0 on a token, -10000 on padding.
    -10000, not float32's least value: a float16 activation holds it (module docstring)."""
    return (1.0 - mask)[:, None, None, :] * -10000.0


def load(torch, spec):
    """The checkpoint's encoder in float32 eager, and the tokenizer convert ships (`spec
    ["tokenizer"]`, `embedding_tokenizer.write_uncut`)."""
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(
        spec["model"], dtype=torch.float32, attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(spec["tokenizer"])
    return model, tokenizer


def linear_count(torch, model):
    """The fully connected layers of the encoder's layers: the weights each recipe must hold in
    its own type (`embedding_encoder.WEIGHT_TYPES`)."""
    return sum(1 for m in model.encoder.modules() if isinstance(m, torch.nn.Linear))


def encoded(tokenizer, spec, texts):
    """Each text behind the prefix as the tokenizer gives it, its special tokens included."""
    ids = [tokenizer(spec["prefix"] + t, add_special_tokens=True)["input_ids"] for t in texts]
    longest = max(len(i) for i in ids)
    if longest > spec["max_input_tokens"]:
        raise ValueError(f"a parity text is {longest} tokens, past the model's "
                         f"{spec['max_input_tokens']}")
    return ids


def reference(np, spec, ids):
    """sentence-transformers' vectors of the parity texts and of the long input, as the
    reference script wrote them (`embedding_encoder.REFERENCE_SCRIPT`), after checking that the
    ids the export embeds are the ones it embedded."""
    given = spec["reference"]
    vectors = np.load(given["vectors"]).astype(np.float64)
    expected = json.loads(Path(given["ids"]).read_text(encoding="utf-8"))
    if [list(i) for i in ids] != [list(i) for i in expected[: len(ids)]]:
        differ = sum(1 for a, b in zip(ids, expected) if list(a) != list(b))
        raise ValueError(f"the shipped tokenizer gives other ids than sentence-transformers' for "
                         f"{differ} of {len(ids)} parity texts")
    if vectors.shape[0] != len(ids) + 1:
        raise ValueError(f"the reference holds {vectors.shape[0]} vectors for {len(ids)} texts "
                         "and the long input")
    return vectors[: len(ids)], vectors[len(ids)], expected[len(ids)]


def over_outcome(run, expected):
    """What `run()` on the input past the model gave: {"refused": the error} when it raised the
    error `expected` names ([its type's name, a part of its message]), {"error": it} when it
    raised another, and {"refused": None} when it embedded the input."""
    try:
        run()
    except Exception as exc:  # noqa: BLE001 -- matched below; any other error is recorded
        said = f"{type(exc).__name__}: {str(exc)[:300]}"
        kind, part = expected
        if type(exc).__name__ == kind and part in str(exc):
            return {"refused": said}
        return {"refused": None, "error": said}
    return {"refused": None}


def input_checks(np, long_vector, long_ref, long_tokens, over_tokens, over, floor, tol):
    """What the file did with the long input (embedded whole, against the reference's vector,
    its raw norm `unit_norms`') and the input past the model (`over_outcome`): `parity_verdict`
    reads it."""
    one = parity(np, np.asarray([long_vector]), np.asarray([long_ref]), floor)
    return {"long": {"tokens": long_tokens, "cos": one["cos_min"], "within": one["within"],
                     "norms": unit_norms(np, np.asarray([long_vector]), tol)},
            "over": {"tokens": over_tokens, **over}}


def finish(spec, answer):
    Path(spec["answer"]).write_text(json.dumps(answer, indent=1), encoding="utf-8")
'''

_ONNX: Final = r'''

def all_nodes(model):
    def walk(nodes):
        for node in nodes:
            yield node
            for attr in node.attribute:
                if attr.HasField("g"):
                    yield from walk(attr.g.node)
                for graph in attr.graphs:
                    yield from walk(graph.node)

    yield from walk(model.graph.node)
    for function in model.functions:
        yield from walk(function.node)


def scrub(model):
    """Drop the exporter's per-node records (metadata_props, doc_string): torch writes each
    node's Python stack trace there, which names the files the traced code came from."""
    for node in all_nodes(model):
        del node.metadata_props[:]
        node.doc_string = ""
    model.graph.doc_string = ""
    return model


def half_initializers(np, model, min_elements):
    """Every float32 initializer of at least `min_elements` values stored as float16 and read
    through a Cast to float32 under its own name; one float16 cannot hold stays float32."""
    from onnx import TensorProto, helper, numpy_helper

    top = float(np.finfo(np.float16).max)
    inits, casts, kept, halved = [], [], [], 0
    for tensor in model.graph.initializer:
        count = 1
        for d in tensor.dims:
            count *= d
        if tensor.data_type != TensorProto.FLOAT or count < min_elements:
            inits.append(tensor)
            continue
        values = numpy_helper.to_array(tensor)
        if not np.isfinite(values).all() or float(np.abs(values).max()) > top:
            kept.append(tensor.name)
            inits.append(tensor)
            continue
        half = numpy_helper.from_array(values.astype(np.float16), f"{tensor.name}_fp16")
        inits.append(half)
        casts.append(helper.make_node("Cast", [half.name], [tensor.name], to=TensorProto.FLOAT,
                                      name=f"{tensor.name}_to_float"))
        halved += 1
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits)
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(casts + nodes)
    return {"tensors": halved, "kept_float32": kept, "min_elements": min_elements}


def nbits(np, model, config):
    """`model` with its Transposes of weights folded and every MatMul with a constant weight in
    MatMulNBits as `config` says; the quantizer's own lines are dropped."""
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        DefaultWeightOnlyQuantConfig,
        MatMulNBitsQuantizer,
    )

    logging.getLogger(MatMulNBitsQuantizer.__module__).setLevel(logging.WARNING)
    folded = fold_constant_transposes(np, model)
    kwargs = {"block_size": config["block_size"], "is_symmetric": config["symmetric"],
              "bits": config["bits"]}
    if config["accuracy_level"] is not None:
        kwargs["accuracy_level"] = config["accuracy_level"]
    quantizer = MatMulNBitsQuantizer(model, algo_config=DefaultWeightOnlyQuantConfig(**kwargs))
    quantizer.process()
    return quantizer.model.model, folded


def weight_of(inits, made, name):
    """The initializer a MatMul's weight input `name` reads, through Transposes and Casts of
    it, or None when it reads an activation (attention's MatMuls)."""
    while name not in inits:
        node = made.get(name)
        if node is None or node.op_type not in ("Transpose", "Cast") or not node.input:
            return None
        name = node.input[0]
    return inits[name]


def weight_types(model):
    """How each MatMul with a weight holds it: a MatMulNBits by its bits ("MatMulNBits:8"), a
    MatMul by its initializer's type ("FLOAT", "FLOAT16"), counted."""
    import collections

    import onnx
    from onnx import helper

    inits = {t.name: t for t in model.graph.initializer}
    made = {o: n for n in model.graph.node for o in n.output}
    kinds = collections.Counter()
    for node in model.graph.node:
        if node.op_type == "MatMulNBits":
            a = {x.name: helper.get_attribute_value(x) for x in node.attribute}
            kinds[f"MatMulNBits:{a.get('bits')}"] += 1
        elif node.op_type == "MatMul" and len(node.input) > 1:
            weight = weight_of(inits, made, node.input[1])
            if weight is not None:
                kinds[onnx.TensorProto.DataType.Name(weight.data_type)] += 1
    return dict(sorted(kinds.items()))


def audit(path):
    """What the file holds: its operators by type, each MatMulNBits' bits and accuracy level,
    how every MatMul with a weight holds it (`weight_types`), and the initializers' bytes by
    type."""
    import collections

    import onnx
    from onnx import helper

    model = onnx.load(str(path))
    ops = collections.Counter(n.op_type for n in model.graph.node)
    by_bits = collections.Counter()
    for node in model.graph.node:
        if node.op_type == "MatMulNBits":
            a = {x.name: helper.get_attribute_value(x) for x in node.attribute}
            by_bits[f"{a.get('bits')}:{a.get('accuracy_level', 0)}"] += 1
    sizes = collections.Counter()
    for t in model.graph.initializer:
        sizes[onnx.TensorProto.DataType.Name(t.data_type)] += len(t.raw_data)
    return {"ops": dict(sorted(ops.items())), "matmul_nbits": dict(by_bits),
            "weights": weight_types(model),
            "initializer_bytes": dict(sorted(sizes.items()))}


def padded_rows(ids, size=8):
    """The indices of up to `size` id lists of `ids` for the padded batch: the first of each
    length in order, so the batch holds as many lengths as there are, then the next lists in
    order; an error when the lists are all one length, which pads nothing."""
    picked, lengths = [], set()
    for i, row in enumerate(ids):
        if len(row) not in lengths and len(picked) < size:
            lengths.add(len(row))
            picked.append(i)
    for i in range(len(ids)):
        if len(picked) >= size:
            break
        if i not in picked:
            picked.append(i)
    if len(lengths) < 2:
        raise ValueError("the parity texts are all one token length: a batch of them pads nothing")
    return sorted(picked)


def padded_batch(np, ids, pad, size=8):
    """The `padded_rows` of `ids` right-padded with `pad` to the longest, their mask, and their
    indices."""
    picked = padded_rows(ids, size)
    rows = [ids[i] for i in picked]
    width = max(len(r) for r in rows)
    x = np.array([r + [pad] * (width - len(r)) for r in rows], dtype=np.int64)
    m = np.array([[1] * len(r) + [0] * (width - len(r)) for r in rows], dtype=np.int64)
    return x, m, picked


def run_file(np, ort, path, ids, pad, threads, dim):
    """The file's session, its vectors of each text alone, then one right-padded batch of up to
    eight of them (`padded_batch`), with its mask and which texts it holds."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    alone = []
    for row in ids:
        x = np.array([row], dtype=np.int64)
        out = session.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})[0]
        alone.append(one_vector(np, out, dim))
    x, m, picked = padded_batch(np, ids, pad)
    batch = session.run(None, {"input_ids": x, "attention_mask": m})[0]
    io = {"inputs": [{"name": i.name, "type": i.type, "shape": [str(d) for d in i.shape]}
                     for i in session.get_inputs()],
          "outputs": [{"name": o.name, "type": o.type, "shape": [str(d) for d in o.shape]}
                      for o in session.get_outputs()]}
    padded = {"batch": np.array(batch, dtype=np.float64), "mask": m, "rows": picked}
    return session, np.array(alone, dtype=np.float64), padded, io


def run_inputs(np, session, shipped, spec, long_ref, long_ref_ids, floor):
    """The long input and the one past the model through the session, tokenized by the
    shipped tokenizer.json: the first embedded whole, the second refused (`input_checks`)."""
    prefix, given = spec["prefix"], spec["reference"]
    long_ids = shipped.encode(prefix + given["long_text"]).ids
    over_ids = shipped.encode(prefix + given["over_text"]).ids
    x = np.array([long_ids], dtype=np.int64)
    out = session.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})[0]
    vector = one_vector(np, out, spec["embedding_dim"])
    over = np.array([over_ids], dtype=np.int64)
    outcome = over_outcome(
        lambda: session.run(None, {"input_ids": over, "attention_mask": np.ones_like(over)}),
        spec["over_refusal"])
    checks = input_checks(np, vector, long_ref, len(long_ids), len(over_ids), outcome, floor,
                          spec["unit_tolerance"])
    checks["long"]["ids_as_reference"] = list(long_ids) == list(long_ref_ids)
    # The runtime contract convert.json's max_input_tokens states: a runner refuses this input
    # before its session, as embedding_verify does.
    checks["over"]["past_limit"] = len(over_ids) > spec["max_input_tokens"]
    return checks


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    answer = {"ok": False, "versions": {}, "recipes": {}}
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        import torch
        from tokenizers import Tokenizer

        torch.set_num_threads(4)
        answer["versions"] = versions(("torch", "transformers", "tokenizers", "onnx",
                                       "onnxruntime", "onnxscript", "onnx-ir", "numpy"))
        model, tokenizer = phase("load", lambda: load(torch, spec))
        shipped = Tokenizer.from_file(str(Path(spec["tokenizer"]) / "tokenizer.json"))
        answer["linears"] = linear_count(torch, model)
        texts = json.loads(Path(spec["texts"]).read_text(encoding="utf-8"))
        ids = phase("inputs", lambda: encoded(tokenizer, spec, texts))
        ref, long_ref, long_ref_ids = phase("reference", lambda: reference(np, spec, ids))
        answer["reference"] = {"rows": len(ids), "longest_tokens": max(len(i) for i in ids)}

        class Wrapped(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, input_ids, attention_mask):
                h = self.inner(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                return pool(torch, h, attention_mask, spec["pooling"], spec["normalize"])

        out = Path(spec["out"])
        float_dir = out / "_export"
        float_dir.mkdir(parents=True)
        float_path = float_dir / "model.onnx"

        def export():
            sample = torch.tensor([ids[0], ids[0]], dtype=torch.long)
            batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq")
            started = time.time()
            program = torch.onnx.export(
                Wrapped(model).eval(), (sample, torch.ones_like(sample)), dynamo=True,
                input_names=["input_ids", "attention_mask"], output_names=[spec["output_name"]],
                dynamic_shapes=({0: batch, 1: seq}, {0: batch, 1: seq}),
                opset_version=spec["opset"], external_data=False)
            program.save(str(float_path), external_data=False)
            graph = scrub(onnx.load(str(float_path)))
            onnx.save(graph, str(float_path))
            return round(time.time() - started, 1)

        answer["export_seconds"] = phase("export", export)
        for recipe in spec["recipes"]:
            started = time.time()
            folder = out / recipe
            folder.mkdir()
            path = folder / "model.onnx"
            floor = spec["parity_floors"][recipe]
            try:
                record = {}
                if recipe == "fp32":
                    graph = onnx.load(str(float_path))
                elif recipe == "fp16":
                    graph = onnx.load(str(float_path))
                    record["halved"] = half_initializers(np, graph, spec["half_min_elements"])
                else:
                    graph, folded = phase("quantize", lambda: nbits(
                        np, onnx.load(str(float_path)), spec[recipe]))
                    record["transposes_folded"] = folded
                    record["nbits"] = spec[recipe]
                    if recipe == "int4":
                        record["halved"] = half_initializers(np, graph, spec["half_min_elements"])
                if graph.ByteSize() > spec["max_bytes"]:
                    raise Stopped("save", f"the {recipe} graph is {graph.ByteSize()} bytes, past "
                                  "the one-file limit")
                onnx.save(graph, str(path))
                del graph
                session, got, padded, io = phase("session", lambda: run_file(
                    np, ort, path, ids, spec["pad_token_id"], 4, spec["embedding_dim"]))
                check = parity(np, got, ref, floor)
                check["norms"] = unit_norms(np, got, spec["unit_tolerance"])
                check["padded"] = padded_check(np, padded["batch"], got[padded["rows"]],
                                               padded["mask"], spec["unit_tolerance"])
                check["inputs"] = phase("inputs", lambda: run_inputs(
                    np, session, shipped, spec, long_ref, long_ref_ids, floor))
                del session
                answer["recipes"][recipe] = {
                    "ok": True, "recipe": record, "parity": check, "interface": io,
                    "audit": phase("audit", lambda: audit(path)),
                    "bytes": path.stat().st_size, "seconds": round(time.time() - started, 1)}
            except Stopped as stop:
                answer["recipes"][recipe] = {"ok": False, "phase": stop.phase,
                                             "reason": stop.reason}
        answer["ok"] = True
    except Stopped as stop:
        answer.update(phase=stop.phase, reason=stop.reason)
    except Exception as exc:  # noqa: BLE001 -- the script's top: every failure is answered
        answer.update(phase="script", reason=f"{type(exc).__name__}: {exc}\n"
                      f"{traceback.format_exc()[-1500:]}")
    finish(spec, answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


_LITERT: Final = r'''

METADATA = """embedding_model_type {{ generic_model {{}} }}
bos_token {{ token_ids {{ ids: {bos} }} }}
eos_token {{ token_ids {{ ids: {eos} }} }}
max_input_length: {longest}
"""

TOML = """[[section]]
section_type = "EmbeddingMetadata"
data_path = "embedding_metadata.textproto"

[[section]]
section_type = "TFLiteModel"
model_type = "embedder"
data_path = "embedder.tflite"

[[section]]
section_type = "TFLiteModel"
model_type = "text_encoder"
prefer_activation_type = "{activation}"
data_path = "text_encoder.tflite"

[[section]]
section_type = "HF_Tokenizer"
data_path = "tokenizer.json"
"""


def metadata_text(spec):
    """The EmbeddingMetadata textproto: generic model type, the family's special tokens, the
    largest signature as the input cap."""
    return METADATA.format(bos=int(spec["bos_token_id"]), eos=int(spec["eos_token_id"]),
                           longest=max(spec["signatures"]))


def toml_text(spec):
    return TOML.format(activation=spec["activation_type"])


def graphs(torch, model, spec):
    """The embedder (one token id to its table row) and the text encoder (embeddings and a
    float mask to the sentence embedding) as torch modules over `model`'s own weights."""

    class Embedder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = model.embeddings.word_embeddings

        def forward(self, token_ids):
            return self.table(token_ids)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, embeddings, input_mask):
            e = self.m.embeddings
            h = e.LayerNorm(with_positions(embeddings, e.position_embeddings.weight,
                                           e.token_type_embeddings.weight[0]))
            extended = padding_bias(input_mask)
            for layer in self.m.encoder.layer:
                out = layer(h, attention_mask=extended)
                h = out[0] if isinstance(out, tuple) else out
            return pool(torch, h, input_mask, spec["pooling"], spec["normalize"])

    return Embedder().eval(), Encoder().eval()


def convert(torch, model, spec, where):
    import litert_torch

    embedder, encoder = graphs(torch, model, spec)
    edge = litert_torch.signature(
        "embedder", embedder, (torch.zeros((1, 1), dtype=torch.int32),)).convert()
    edge.export(str(where / "embedder.tflite"))
    converter = None
    width = spec["embedding_dim"]
    for n in spec["signatures"]:
        kwargs = {"embeddings": torch.zeros((1, n, width)), "input_mask": torch.ones((1, n))}
        add = litert_torch.signature if converter is None else converter.signature
        converter = add(f"encoder_{n}", encoder, sample_kwargs=kwargs)
    converter.convert().export(str(where / "text_encoder.tflite"))


def quantizer_recipe(argument):
    """What `Quantizer.load_quantization_recipe` takes: a rules file by its path, else the
    quantizer's own recipe function of that name, called."""
    from litert_quantizer import recipe as recipe_lib

    if argument.endswith(".json"):
        return argument
    if callable(getattr(recipe_lib, argument, None)):
        return getattr(recipe_lib, argument)()
    raise ValueError(f"litert-quantizer has no recipe named {argument!r}")


def quantize(src, dst, argument):
    from litert_quantizer import quantizer

    qt = quantizer.Quantizer(str(src))
    qt.load_quantization_recipe(quantizer_recipe(argument))
    qt.quantize().export_model(str(dst), overwrite=True)


def flatbuffer(path):
    from ai_edge_litert import schema_py_generated as schema

    data = Path(path).read_bytes()
    return schema, schema.Model.GetRootAs(data, 0)


def buffer_size(model, index):
    buffer = model.Buffers(index)
    return buffer.DataLength() or int(buffer.Size())


def tensor_types(path):
    """The constant tensors of a .tflite by type: count and bytes, from its flatbuffer, each
    buffer once (the signatures share their weights' buffers)."""
    import collections

    schema, model = flatbuffer(path)
    names = {v: k for k, v in vars(schema.TensorType).items() if not k.startswith("_")}
    counts, sizes, seen = collections.Counter(), collections.Counter(), set()
    for g in range(model.SubgraphsLength()):
        sub = model.Subgraphs(g)
        for t in range(sub.TensorsLength()):
            tensor = sub.Tensors(t)
            index = tensor.Buffer()
            if index <= 0 or index in seen:
                continue
            size = buffer_size(model, index)
            if size <= 0:
                continue
            seen.add(index)
            kind = names.get(tensor.Type(), str(tensor.Type()))
            counts[kind] += 1
            sizes[kind] += size
    return {"constants": dict(sorted(counts.items())), "bytes": dict(sorted(sizes.items()))}


def weight_audit(path):
    """How the .tflite holds its weights: the type of every distinct weight buffer a
    FULLY_CONNECTED reads, through a DEQUANTIZE of it, counted; and the type of its largest
    constant (the embedder's token table)."""
    import collections

    schema, model = flatbuffer(path)
    types = {v: k for k, v in vars(schema.TensorType).items() if not k.startswith("_")}
    ops = {v: k for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_")}

    def op_name(op):
        code = model.OperatorCodes(op.OpcodeIndex())
        return ops.get(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()))

    weights, seen = collections.Counter(), set()
    largest = (0, None)
    for g in range(model.SubgraphsLength()):
        sub = model.Subgraphs(g)
        made = {}
        for o in range(sub.OperatorsLength()):
            op = sub.Operators(o)
            for k in range(op.OutputsLength()):
                made[op.Outputs(k)] = op
        for t in range(sub.TensorsLength()):
            tensor = sub.Tensors(t)
            if tensor.Buffer() > 0 and (size := buffer_size(model, tensor.Buffer())) > largest[0]:
                largest = (size, types.get(tensor.Type(), str(tensor.Type())))
        for o in range(sub.OperatorsLength()):
            op = sub.Operators(o)
            if op_name(op) != "FULLY_CONNECTED" or op.InputsLength() < 2:
                continue
            index = op.Inputs(1)
            source = made.get(index)
            if source is not None and op_name(source) == "DEQUANTIZE":
                index = source.Inputs(0)
            tensor = sub.Tensors(index)
            buffer = tensor.Buffer()
            if buffer <= 0 or buffer_size(model, buffer) <= 0:
                weights["activation"] += 1
                continue
            if buffer in seen:
                continue
            seen.add(buffer)
            weights[types.get(tensor.Type(), str(tensor.Type()))] += 1
    return {"weights": dict(sorted(weights.items())), "largest_constant": largest[1]}


def build(folder):
    from litert_lm_builder import litertlm_builder

    builder = litertlm_builder.LitertLmFileBuilder.from_toml_file(str(folder / "build.toml"))
    with open(folder / "model.litertlm", "wb") as handle:
        builder.build(handle)


# The fully connected weights of one layer of `folded_encoder`, in the order its forward reads
# them, each group one input: query, key and value read the layer's normalised input; the rest
# one each.
GPTQ_GROUPS = (("query", "key", "value"), ("attn_out",), ("inter",), ("out",))


def folded_encoder(torch, model, spec):
    """The text encoder `graphs` builds, written out layer by layer with each LayerNorm's scale
    and shift moved into the fully connected weights that read it: those read the LayerNorm's
    normalised input, the residual stream its output. The same function. Why: the converter
    folds a LayerNorm's scale into the weight after it (the int4 readback of the unfolded graph
    failed on layer 0's query, a tensor named for the LayerNorm and the Linear both,
    2026-12-25), which takes GPTQ's integers off the grid; with the weights folded here, the
    ones GPTQ puts on the grid are the ones the file holds. The residual stream still reads
    the scale and shift, so they cannot simply be set to 1 and 0 (that broke the file's
    vectors, least cosine 0.31, 2026-12-25)."""
    import math

    nn, F = torch.nn, torch.nn.functional
    config = model.config
    if config.hidden_act != "gelu":
        raise ValueError(f"the folded encoder computes GELU, not {config.hidden_act!r}")
    heads = config.num_attention_heads
    eps = config.layer_norm_eps

    def linear(source, gamma=None, beta=None):
        """`source` as a new Linear; reading gamma * x + beta, folded to read x."""
        w = source.weight.detach().clone()
        b = source.bias.detach().clone()
        if gamma is not None:
            b = b + w @ beta.detach()
            w = w * gamma.detach()[None, :]
        out = nn.Linear(w.shape[1], w.shape[0])
        out.weight.data, out.bias.data = w, b
        return out

    class Layer(nn.Module):
        def __init__(self, layer, before):
            super().__init__()
            g, b = before.weight, before.bias
            self.query = linear(layer.attention.self.query, g, b)
            self.key = linear(layer.attention.self.key, g, b)
            self.value = linear(layer.attention.self.value, g, b)
            self.attn_out = linear(layer.attention.output.dense)
            mid = layer.attention.output.LayerNorm
            self.inter = linear(layer.intermediate.dense, mid.weight, mid.bias)
            self.out = linear(layer.output.dense)
            self.mid = (mid.weight.detach().clone(), mid.bias.detach().clone())
            end = layer.output.LayerNorm
            self.end = (end.weight.detach().clone(), end.bias.detach().clone())

        def forward(self, normed, stream, extended):
            batch, n, width = normed.shape
            size = width // heads

            def split(x):
                return x.reshape(batch, n, heads, size).transpose(1, 2)

            q, k, v = (split(f(normed)) for f in (self.query, self.key, self.value))
            scores = q @ k.transpose(-1, -2) / math.sqrt(size) + extended
            context = (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, n, width)
            mid = F.layer_norm(self.attn_out(context) + stream, (width,), eps=eps)
            mid_stream = mid * self.mid[0] + self.mid[1]
            hidden = F.gelu(self.inter(mid))
            end = F.layer_norm(self.out(hidden) + mid_stream, (width,), eps=eps)
            return end, end * self.end[0] + self.end[1]

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            e = model.embeddings
            self.position = e.position_embeddings.weight.detach().clone()
            self.token_type = e.token_type_embeddings.weight.detach().clone()[0]
            self.first = (e.LayerNorm.weight.detach().clone(), e.LayerNorm.bias.detach().clone())
            befores = [e.LayerNorm] + [layer.output.LayerNorm for layer in model.encoder.layer]
            self.layers = nn.ModuleList(
                Layer(layer, before) for layer, before in zip(model.encoder.layer, befores))

        def forward(self, embeddings, input_mask):
            width = embeddings.shape[2]
            x = with_positions(embeddings, self.position, self.token_type)
            normed = F.layer_norm(x, (width,), eps=eps)
            stream = normed * self.first[0] + self.first[1]
            extended = padding_bias(input_mask)
            for layer in self.layers:
                normed, stream = layer(normed, stream, extended)
            return pool(torch, stream, input_mask, spec["pooling"], spec["normalize"])

    return Encoder().eval()


def calibration_batches(torch, model, tokenizer, spec, texts, size):
    """The calibration texts behind the prefix, tokenized with the specials, in padded batches,
    as the encoder's inputs: the token table's rows and a float mask."""
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), size):
            batch = [spec["prefix"] + t for t in texts[start:start + size]]
            enc = tokenizer(batch, padding=True, truncation=True,
                            max_length=spec["max_input_tokens"], return_tensors="pt")
            rows = model.embeddings.word_embeddings(enc["input_ids"])
            out.append((rows, enc["attention_mask"].to(rows.dtype)))
    return out


def input_hessian(torch, encoder, module, batches):
    """The mean of x x^T over the inputs `module` reads on every real token of `batches`
    (padding left out), float64, from forwards of `encoder` as it stands."""
    sums, count, mask = None, 0, {}

    def hook(_module, inputs, _output):
        nonlocal sums, count
        x = inputs[0].reshape(-1, inputs[0].shape[-1])[mask["now"].reshape(-1) > 0]
        x = x.double()
        sums = x.T @ x if sums is None else sums + x.T @ x
        count += x.shape[0]

    handle = module.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for rows, attention in batches:
                mask["now"] = attention
                encoder(rows, attention)
    finally:
        handle.remove()
    return (sums / count).numpy(), count


def gptq_layers(torch, np, core, encoder, batches):
    """Every layer's fully connected weights put on litert-quantizer's block-32 int4 grid by GPTQ
    (`gptq_core`), layer by layer and group by group, each group's input measured after every
    weight before it is on the grid; the blocks the quantizer's readback would not give back
    made so (`make_recoverable`). Returns the values written, by name, and what was done."""
    written, report = {}, {"weights": 0, "blocks_changed": 0, "tokens": None,
                           "weighted_error": {"gptq": 0.0, "round_to_nearest": 0.0}}
    for index, layer in enumerate(encoder.layers):
        for group in GPTQ_GROUPS:
            modules = [getattr(layer, name) for name in group]
            h, tokens = input_hessian(torch, encoder, modules[0], batches)
            report["tokens"] = tokens
            hinv = core.inverse_factor(h)
            for name, module in zip(group, modules):
                w = module.weight.detach().numpy().astype(np.float32)
                q, scales = core.gptq(w, h, hinv=hinv)
                q, changed = core.make_recoverable(q, scales, w)
                values = core.dequantize(q, scales)
                rq, rs = core.rtn(w)
                report["weighted_error"]["gptq"] += core.weighted_error(w, values, h)
                report["weighted_error"]["round_to_nearest"] += core.weighted_error(
                    w, core.dequantize(rq, rs), h)
                report["weights"] += 1
                report["blocks_changed"] += changed
                module.weight.data = torch.from_numpy(values)
                written[f"layers.{index}.{name}.weight"] = values
    return written, report


def shipped_int4(np, core, path):
    """The int4 block-32 fully connected weights of the .tflite at `path`, dequantised, once per
    buffer, and every fully connected weight that is not that."""
    from litert_quantizer.utils import tfl_flatbuffer_utils as tfl

    data = Path(path).read_bytes()
    model = tfl.read_model(data)

    def raw(tensor):
        buffer = model.buffers[tensor.buffer]
        if buffer.data is not None and len(buffer.data):
            held = buffer.data
            # The object API gives bytes or a uint8 array, as the file was read.
            if isinstance(held, (bytes, bytearray, memoryview)):
                return np.frombuffer(bytes(held), dtype=np.uint8)
            return np.asarray(held, dtype=np.uint8)
        return np.frombuffer(data, dtype=np.uint8, offset=buffer.offset, count=buffer.size)

    shipped, other, seen = [], [], set()
    for graph in model.subgraphs:
        for op in graph.operators:
            code = model.operatorCodes[op.opcodeIndex].builtinCode
            if tfl.TFL_OP_CODE_TO_NAME.get(code) != "FULLY_CONNECTED":
                continue
            tensor = graph.tensors[op.inputs[1]]
            name = tensor.name.decode("utf-8", "replace")
            q = tensor.quantization
            if tensor.type != 17 or q is None or q.detailsType != 2 or q.details.blockSize != 32:
                other.append(name)
                continue
            scales_tensor = graph.tensors[q.details.scales]
            key = (tensor.buffer, scales_tensor.buffer)
            if key in seen:
                continue
            seen.add(key)
            rows, cols = (int(x) for x in tensor.shape)
            ints = core.unpack_int4(raw(tensor), rows * cols).reshape(rows, cols)
            dtype = np.float16 if scales_tensor.type == 1 else np.float32
            scales = np.frombuffer(raw(scales_tensor).tobytes(), dtype=dtype).astype(np.float32)
            shipped.append((name, core.dequantize(ints, scales.reshape(rows, -1))))
    return shipped, sorted(set(other))


def gptq_encoder(torch, np, model, tokenizer, spec, ids, ref, where):
    """The folded encoder (`folded_encoder`) with GPTQ's weights, exported as the text encoder
    into `where`; first held to the model on the parity texts in float32."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gptq_core as core

    g = spec["gptq"]
    encoder = folded_encoder(torch, model, spec)
    with torch.no_grad():
        got = []
        for row in ids:
            x = torch.tensor([row], dtype=torch.long)
            got.append(encoder(model.embeddings.word_embeddings(x), torch.ones((1, len(row))))[0])
        folded = parity(np, torch.stack(got).numpy(), ref, spec["parity_floors"]["fp32"])
    if not folded["within"]:
        raise Stopped("gptq", f"the folded encoder is not the model: {folded}")
    texts = json.loads(Path(g["calibration"]).read_text(encoding="utf-8"))
    batches = calibration_batches(torch, model, tokenizer, spec, texts, g["batch"])
    started = time.time()
    written, report = gptq_layers(torch, np, core, encoder, batches)
    # GPTQ's arithmetic alone; the recipe's seconds also hold the export, pack and parity.
    report["seconds"] = round(time.time() - started, 1)
    report["rows"] = len(texts)
    report["folded_float_parity"] = folded
    width = spec["embedding_dim"]
    converter = None
    import litert_torch

    for n in spec["signatures"]:
        kwargs = {"embeddings": torch.zeros((1, n, width)), "input_mask": torch.ones((1, n))}
        add = litert_torch.signature if converter is None else converter.signature
        converter = add(f"encoder_{n}", encoder, sample_kwargs=kwargs)
    started = time.time()
    converter.convert().export(str(where / "text_encoder.tflite"))
    report["export_seconds"] = round(time.time() - started, 1)
    return core, written, report


def run_bundle(np, path, texts, spec, cache, long_ref, floor):
    """The bundle's vectors through LiteRT-LM's EmbeddingEngine on the CPU at spec["cpu_threads"]
    (`devices.runtime_cpu_threads`): its tokenizer, its special tokens, the decider's prefix on
    each text, as the graph gives it (the engine asked not to normalise, so the vectors' norms
    are the graph's own, `unit_norms`); then the long input, embedded whole, and the input past
    the model, which the engine must refuse (`input_checks`)."""
    import litert_lm

    threads = spec["cpu_threads"]
    backend = (litert_lm.Backend.CPU() if threads is None
               else litert_lm.Backend.CPU(thread_count=threads))
    out = []
    given = spec["reference"]
    with litert_lm.EmbeddingEngine(str(path), backend=backend, cache_dir=str(cache),
                                   max_input_length=max(spec["signatures"])) as engine:
        options = litert_lm.EmbeddingOptions(
            normalize=False, insert_special_tokens=True,
            input_overflow_strategy=litert_lm.InputOverflowStrategy.ERROR)

        def embed(text):
            answer = engine.compute_embedding(spec["prefix"] + text, options=options)
            return one_vector(np, [list(answer.embedding)], spec["embedding_dim"])

        for text in texts:
            out.append(embed(text))
        long_vector = embed(given["long_text"])
        outcome = over_outcome(lambda: embed(given["over_text"]), spec["over_refusal"])
    checks = input_checks(np, long_vector, long_ref, None, None, outcome, floor,
                          spec["unit_tolerance"])
    return np.array(out, dtype=np.float64), checks


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    answer = {"ok": False, "versions": {}, "recipes": {}}
    try:
        import shutil

        import numpy as np
        import torch

        torch.set_num_threads(4)
        answer["versions"] = versions(("torch", "transformers", "litert-torch", "litert-lm",
                                       "litert-lm-builder", "litert-quantizer",
                                       "ai-edge-litert", "numpy"))
        model, tokenizer = phase("load", lambda: load(torch, spec))
        answer["linears"] = linear_count(torch, model)
        texts = json.loads(Path(spec["texts"]).read_text(encoding="utf-8"))
        ids = phase("inputs", lambda: encoded(tokenizer, spec, texts))
        ref, long_ref, _ = phase("reference", lambda: reference(np, spec, ids))
        answer["reference"] = {"rows": len(ids), "longest_tokens": max(len(i) for i in ids)}
        answer["cpu_threads"] = spec["cpu_threads"]
        out = Path(spec["out"])
        float_dir = out / "_float"
        float_dir.mkdir(parents=True)
        started = time.time()
        phase("export", lambda: convert(torch, model, spec, float_dir))
        answer["export_seconds"] = round(time.time() - started, 1)
        # The tokenizer convert ships, uncut (`embedding_tokenizer.write_uncut`).
        tokenizer_json = Path(spec["tokenizer"]) / "tokenizer.json"
        for recipe in spec["recipes"]:
            started = time.time()
            folder = out / recipe
            work = out / f"_{recipe}"
            try:
                folder.mkdir()
                work.mkdir()
                argument = spec["quantizer"][recipe]
                gptq = None
                if recipe == "int4" and spec.get("gptq"):
                    gptq_dir = out / "_gptq"
                    gptq_dir.mkdir()
                    core, written, gptq = phase("gptq", lambda: gptq_encoder(
                        torch, np, model, tokenizer, spec, ids, ref, gptq_dir))
                for part in ("embedder", "text_encoder"):
                    src = float_dir / f"{part}.tflite"
                    dst = work / f"{part}.tflite"
                    if argument is None:
                        shutil.copyfile(src, dst)
                    elif gptq is not None and part == "text_encoder":
                        # GPTQ's integers, read back by the readback rules (`int4_gptq`).
                        phase("quantize", lambda: quantize(
                            gptq_dir / "text_encoder.tflite", dst, spec["gptq"]["readback"]))
                    else:
                        phase("quantize", lambda: quantize(src, dst, argument))
                if gptq is not None:
                    shipped, other = phase("gptq-check", lambda: shipped_int4(
                        np, core, work / "text_encoder.tflite"))
                    match = core.match_exact(shipped, written)
                    gptq["bundle"] = {
                        "shipped": match["shipped"], "equal": match["equal"],
                        "unmatched": match["unmatched"], "absent": match["absent"],
                        "duplicates": len(match["duplicates"]), "not_int4": other}
                    if match["unmatched"] or match["absent"] or other:
                        raise Stopped("gptq-check", "the text encoder's int4 weights are not "
                                      f"GPTQ's: {json.dumps(gptq['bundle'])[:900]}")
                audit = {part: phase("audit", lambda: {
                    **tensor_types(work / f"{part}.tflite"),
                    **weight_audit(work / f"{part}.tflite")})
                    for part in ("embedder", "text_encoder")}
                (work / "embedding_metadata.textproto").write_text(metadata_text(spec))
                (work / "build.toml").write_text(toml_text(spec))
                shutil.copyfile(tokenizer_json, work / "tokenizer.json")
                phase("pack", lambda: build(work))
                os.replace(work / "model.litertlm", folder / "model.litertlm")
                cache = work / "cache"
                cache.mkdir()
                floor = spec["parity_floors"][recipe]
                got, inputs = phase("engine", lambda: run_bundle(
                    np, folder / "model.litertlm", texts, spec, cache, long_ref, floor))
                check = parity(np, got, ref, floor)
                check["norms"] = unit_norms(np, got, spec["unit_tolerance"])
                check["inputs"] = inputs
                answer["recipes"][recipe] = {
                    "ok": True, "parity": check, "audit": audit,
                    # A rules file by its name: its path is this machine's, and the report
                    # is published.
                    "recipe": {"quantizer": Path(argument).name if argument else None,
                               "name": Path(spec["recipe_names"][recipe]).name,
                               "gptq": gptq,
                               "signatures": spec["signatures"],
                               "prefer_activation_type": spec["activation_type"],
                               "metadata": metadata_text(spec)},
                    "bytes": (folder / "model.litertlm").stat().st_size,
                    "seconds": round(time.time() - started, 1)}
            except Stopped as stop:
                answer["recipes"][recipe] = {"ok": False, "phase": stop.phase,
                                             "reason": stop.reason}
            finally:
                shutil.rmtree(work, ignore_errors=True)
                shutil.rmtree(out / "_gptq", ignore_errors=True)
        shutil.rmtree(float_dir, ignore_errors=True)
        answer["ok"] = True
    except Stopped as stop:
        answer.update(phase=stop.phase, reason=stop.reason)
    except Exception as exc:  # noqa: BLE001 -- the script's top: every failure is answered
        answer.update(phase="script", reason=f"{type(exc).__name__}: {exc}\n"
                      f"{traceback.format_exc()[-1500:]}")
    finish(spec, answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _add(result: EncoderExportResult, events: EventStream, check: Check) -> Check:
    result.checks.add(check)
    events.check(check)
    return check


def _refuse(
    result: EncoderExportResult, events: EventStream, name: str, detail: str
) -> EncoderExportResult:
    _add(result, events, Check.failed(name, detail))
    events.stage_finished(result.outcome.value, attempted=False)
    return result


def checkpoint_problem(model: Path) -> str | None:
    """Why `model` lacks a file the export reads, or None."""
    missing = [
        name
        for name in ("model.safetensors", "config.json", "tokenizer.json", "modules.json")
        if not (model / name).is_file()
    ]
    if missing:
        return f"{model} has no {', '.join(missing)}: give the model/ directory `tune` wrote"
    return None


def run_encoder_export(
    request: EncoderExportRequest, record: EmbeddingRecord, events: EventStream | None = None
) -> EncoderExportResult:
    """Export, compare and publish every requested precision. Every refusal and failure is a
    check in the result; a precision is published only when its own checks passed."""
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    fmt = request.format
    events.stage_started(f"convert-{fmt}-embedding", model=str(request.model))
    result = EncoderExportResult(request=request, checks=CheckSet(name=f"convert:{fmt}:embedding"))
    if (problem := record_problem(record)) is not None:
        return _refuse(result, events, REQUEST_CHECK, problem)
    family = family_of(record.base_model)
    assert family is not None
    result.family = family
    if (problem := checkpoint_problem(request.model)) is not None:
        return _refuse(result, events, REQUEST_CHECK, problem)
    for recipe in request.recipes:
        target = request.dir_for(recipe)
        if target.exists() or target.is_symlink():
            return _refuse(
                result,
                events,
                REQUEST_CHECK,
                f"{target} already exists; nothing is written over it. Use another --output-dir",
            )
    try:
        texts, texts_source = parity_texts(request.model)
        calibration = calibration_texts(request.model) if request.gptq else None
    except EncoderExportError as exc:
        return _refuse(result, events, REQUEST_CHECK, str(exc))
    try:
        checkpoint_sha256 = hash_file(request.model / "model.safetensors")
    except OSError as exc:
        logger.exception("could not hash the checkpoint")
        return _refuse(result, events, REQUEST_CHECK, f"the checkpoint could not be read: {exc}")
    _add(
        result,
        events,
        Check.passed(
            REQUEST_CHECK,
            f"{family.model} fine-tune, {len(record.labels)} options; {fmt} in "
            f"{', '.join(request.recipes)}; parity on {len(texts)} held-out texts",
        ),
    )
    for env in (request.reference_env, request.env):
        try:
            if request.auto_provision:
                env.provision(events=events)
        except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
            logger.exception("provisioning %s failed", env.name)
            _add(
                result,
                events,
                Check.unchecked(ENV_CHECK, f"{env.name}: {type(exc).__name__}: {exc}"),
            )
            events.stage_finished(result.outcome.value, attempted=False)
            return result
        if not env.ready:
            _add(result, events, Check.unchecked(ENV_CHECK, f"{env.name} {env.unready_detail}"))
            events.stage_finished(result.outcome.value, attempted=False)
            return result
        _add(result, events, Check.passed(ENV_CHECK, f"{env.name} ({env.identity}) ready"))

    request.output_dir.mkdir(parents=True, exist_ok=True)
    staging = request.output_dir / f".embedding-{fmt}.partial-{os.getpid()}"
    try:
        staging.mkdir()
    except OSError as exc:
        logger.exception("could not make %s", staging)
        _add(result, events, Check.unchecked(EXPORT_CHECK, f"{staging} could not be made: {exc}"))
        return result
    try:
        _export(
            request,
            record,
            family,
            result,
            events,
            staging,
            texts,
            texts_source,
            checkpoint_sha256,
            calibration,
        )
    finally:
        try:
            shutil.rmtree(staging)
        except OSError as exc:
            logger.exception("the staging folder %s was not removed", staging)
            result.limitation(f"the staging folder {staging} was not removed: {exc}")
    events.stage_finished(result.outcome.value, attempted=True)
    return result


def _export(
    request: EncoderExportRequest,
    record: EmbeddingRecord,
    family: EmbeddingFamily,
    result: EncoderExportResult,
    events: EventStream,
    staging: Path,
    texts: Sequence[str],
    texts_source: Path,
    checkpoint_sha256: str,
    calibration: tuple[list[str], Path] | None = None,
) -> None:
    fmt = request.format
    texts_path = staging / "texts.json"
    texts_path.write_text(json.dumps(list(texts), ensure_ascii=False), encoding="utf-8")
    tokenizer = staging / "tokenizer"
    cap = family.max_input_tokens
    assert cap is not None  # `signatures_for` and the family hold an exported model to one
    try:
        write_uncut(request.model, tokenizer, cap)
    except (TokenizerFileError, OSError) as exc:
        logger.exception("could not write the tokenizer files")
        _add(result, events, Check.failed(EXPORT_CHECK, f"the tokenizer files: {exc}"))
        return
    if (problem := cut_problem(tokenizer, cap)) is not None:
        _add(result, events, Check.failed(EXPORT_CHECK, problem))
        return
    reference = _reference(request, family, result, events, staging, texts_path, len(texts))
    if reference is None:
        return
    out = staging / "out"
    calibration_path = None
    if calibration is not None:
        calibration_path = staging / "calibration.json"
        calibration_path.write_text(
            json.dumps(calibration[0], ensure_ascii=False), encoding="utf-8"
        )
        # The arithmetic, beside the script that imports it (`gptq_core`'s docstring).
        shutil.copyfile(int4_gptq.CORE_FILE, staging / GPTQ_CORE)
    spec = script_spec(
        request,
        family,
        texts_path,
        out,
        staging / "answer.json",
        calibration_path,
        tokenizer=tokenizer,
        reference=reference,
    )
    events.note(f"exporting {family.model} to {fmt}: {', '.join(request.recipes)}")
    started = time.perf_counter()
    answer, failure, result.stderr_tail = _run_script(
        request, request.env, staging, SCRIPT_NAME[fmt], export_script(fmt), spec, "export"
    )
    result.seconds = time.perf_counter() - started
    if answer is None:
        _add(result, events, Check.unchecked(EXPORT_CHECK, failure or "no answer"))
        return
    result.answer = answer
    if not answer.get("ok"):
        _add(
            result,
            events,
            Check.failed(
                EXPORT_CHECK,
                f"the export stopped at {answer.get('phase')}: {str(answer.get('reason'))[:900]}",
            ),
        )
        return
    _add(
        result,
        events,
        Check.passed(
            EXPORT_CHECK,
            f"{family.model} exported to {fmt} in {answer.get('export_seconds')}s",
            observed={"versions": answer.get("versions")},
        ),
    )
    per_recipe = _mapping(answer.get("recipes"))
    needles = local_paths(request.model, request.output_dir, staging, texts_source)
    for recipe in request.recipes:
        one = _mapping(per_recipe.get(recipe))
        build_name = BUILD_CHECK.format(format=fmt, recipe=recipe)
        if not one.get("ok"):
            _add(
                result,
                events,
                Check.failed(
                    build_name,
                    f"{recipe} stopped at {one.get('phase')}: {str(one.get('reason'))[:900]}"
                    if one
                    else f"the script answered nothing for {recipe}",
                ),
            )
            continue
        held = weights_problem(fmt, recipe, one.get("audit"), answer.get("linears"))
        if held is not None:
            _add(
                result,
                events,
                Check.failed(build_name, held, observed={"audit": one.get("audit")}),
            )
            continue
        _add(
            result,
            events,
            Check.passed(
                build_name,
                f"{one.get('bytes')} bytes in {one.get('seconds')}s, every one of "
                f"{answer.get('linears')} fully connected weights {WEIGHT_TYPES[fmt][recipe]}",
                observed={"audit": one.get("audit")},
            ),
        )
        verdict = parity_verdict(
            fmt, recipe, one.get("parity"), reference, normalize=family.normalize
        )
        _add(result, events, verdict)
        if verdict.outcome is not Outcome.PASSED:
            continue
        _publish(
            request,
            record,
            family,
            result,
            events,
            out / recipe,
            recipe,
            one,
            answer,
            checkpoint_sha256,
            needles,
            tokenizer,
        )


def _run_script(
    request: EncoderExportRequest,
    env: envs.StageEnv,
    staging: Path,
    name: str,
    source: str,
    spec: Mapping[str, Any],
    what: str,
) -> tuple[dict[str, Any] | None, str | None, str]:
    """Run one script in `env` on `spec` (written beside it) and read the JSON it wrote to
    spec["answer"]: the answer, or None and why there is none; and the end of its stderr."""
    spec_path = staging / f"{Path(name).stem}.spec.json"
    spec_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    script = staging / name
    script.write_text(source, encoding="utf-8")
    try:
        proc = env.run(["python", str(script), str(spec_path)], timeout=request.timeout_s)
    except subprocess.TimeoutExpired:
        logger.warning("the embedding %s timed out after %ss", what, request.timeout_s)
        return None, f"no answer after {request.timeout_s}s (timeout)", ""
    except OSError as exc:
        logger.exception("could not start the embedding %s script", what)
        return None, f"the {what} script could not be started: {exc}", ""
    tail = (proc.stderr or "")[-2000:]
    answer_path = Path(spec["answer"])
    answer: dict[str, Any] | None = None
    if answer_path.is_file():
        try:
            loaded = json.loads(answer_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            logger.exception("the %s script's answer could not be read", what)
            loaded = None
        answer = loaded if isinstance(loaded, dict) else None
    if answer is not None:
        return answer, None, tail
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        return (
            None,
            f"the {what} script was {reading.describe('the model')} and wrote no answer",
            tail,
        )
    return (
        None,
        f"the {what} script exited {proc.returncode} and wrote no answer: "
        f"{tail[-600:] or 'no stderr'}",
        tail,
    )


def _reference(
    request: EncoderExportRequest,
    family: EmbeddingFamily,
    result: EncoderExportResult,
    events: EventStream,
    staging: Path,
    texts_path: Path,
    rows: int,
) -> dict[str, Any] | None:
    """sentence-transformers' vectors of the parity texts and the long input
    (`REFERENCE_SCRIPT`), as the export script reads them; None, with a failed check, when
    there are none."""
    where = staging / "reference"
    where.mkdir()
    spec = reference_spec(request, family, texts_path, where)
    events.note(f"embedding the parity texts with {family.model} in sentence-transformers")
    answer, failure, _tail = _run_script(
        request,
        request.reference_env,
        staging,
        "embedding_reference.py",
        REFERENCE_SCRIPT,
        spec,
        "reference",
    )
    problem = failure if answer is None else reference_problem(answer, family, rows)
    if problem is not None:
        _add(result, events, Check.failed(REFERENCE_CHECK, problem))
        return None
    assert answer is not None
    long, over = answer["long"], answer["over"]
    _add(
        result,
        events,
        Check.passed(
            REFERENCE_CHECK,
            f"sentence-transformers embedded {rows} texts and a long input of {long['tokens']} "
            f"tokens at max_seq_length {answer['max_seq_length']}",
            observed={k: answer.get(k) for k in ("modules", "versions", "seconds")},
        ),
    )
    return {
        "vectors": spec["vectors"],
        "ids": spec["ids"],
        "long_text": long["text"],
        "long_tokens": long["tokens"],
        "over_text": over["text"],
        "over_tokens": over["tokens"],
    }


def weights_problem(fmt: str, recipe: str, audit: Any, linears: Any) -> str | None:
    """Why the script's audit of one file does not show every fully connected weight held in
    `recipe`'s type (`WEIGHT_TYPES`), or None."""
    if not isinstance(linears, int) or isinstance(linears, bool) or linears < 1:
        return f"the script counts no fully connected layers: {linears!r}"
    want = WEIGHT_TYPES[fmt][recipe]
    a = _mapping(audit)
    parts = {"model": a} if fmt == "onnx" else {p: _mapping(a.get(p)) for p in ("text_encoder",)}
    for part, held in parts.items():
        weights = held.get("weights")
        if weights != {want: linears}:
            return (
                f"the {part} holds its {linears} fully connected weights as {weights!r}, not "
                f"all {want}: the file is not {recipe}"
            )
    if fmt == "litertlm":
        table = _mapping(a.get("embedder")).get("largest_constant")
        if table != want:
            return f"the embedder holds its token table as {table!r}, not {want}"
    return None


def _number(value: Any) -> float | None:
    """`value` when it is a finite int or float (not a bool), else None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _norms_problem(what: str, norms: Any) -> str | None:
    """Why `norms` (the script's `unit_norms`) does not show unit vectors, or None."""
    n = _mapping(norms)
    if n.get("within") is True and _number(n.get("max_dev")) is not None:
        return None
    return (
        f"{what} not unit length as the file gave them ({n!r}; tolerance "
        f"{UNIT_NORM_TOLERANCE}): the graph does not end in the model's normalisation"
    )


def parity_verdict(
    fmt: str, recipe: str, parity: Any, reference: Any = None, *, normalize: bool
) -> Check:
    """The parity check of one file from the script's record of it: every vector usable and at
    the floor, unit length as the file gave it where the family normalises (`normalize`), the
    ONNX graph's padded batch too, the long input embedded whole and the one past the model
    refused (`reference`, the reference's long inputs, gives their tokens)."""
    name = PARITY_CHECK.format(format=fmt, recipe=recipe)
    p = _mapping(parity)
    floor = PARITY_FLOORS[recipe]
    if p.get("finite") is not True or p.get("unusable_rows") != 0:
        return Check.failed(
            name,
            f"the file's vectors are not all usable: {p.get('unusable_rows')!r} with a value "
            "that is not finite or a zero norm",
            observed=p,
        )
    least = _number(p.get("cos_min"))
    if least is None:
        return Check.failed(name, f"the script reports no least cosine: {p!r}", observed=p)
    if least < floor:
        return Check.failed(
            name,
            f"least cosine {least:.6f} to sentence-transformers over {p.get('rows')} texts is "
            f"under {recipe}'s floor {floor}: the file does not compute the model",
            observed=p,
        )
    if fmt == "onnx":
        padded = _mapping(p.get("padded"))
        padded_least = _number(padded.get("cos_min"))
        lengths = padded.get("lengths")
        if (
            not isinstance(padded.get("padding"), int)
            or padded["padding"] < 1
            or not isinstance(lengths, list)
            or len(lengths) < 2
        ):
            return Check.failed(
                name,
                f"the padded batch holds no padding: {padded!r}; it cannot show that padding "
                "stays out of the embedding",
                observed=p,
            )
        if padded.get("unusable_rows") != 0 or padded_least is None:
            return Check.failed(
                name,
                f"the right-padded batch gives no usable vectors: {padded!r}",
                observed=p,
            )
        if padded_least < floor:
            return Check.failed(
                name,
                f"a right-padded batch gives vectors at a least cosine of {padded_least:.6f} to "
                f"the same texts alone, under {recipe}'s floor {floor}: padding leaks into the "
                "embedding",
                observed=p,
            )
    if (problem := _inputs_problem(fmt, recipe, p.get("inputs"), reference, floor)) is not None:
        return Check.failed(name, problem, observed=p)
    if normalize:
        inputs = _mapping(p.get("inputs"))
        probes = [
            ("the texts' vectors are", p.get("norms")),
            ("the long input's vector is", _mapping(inputs.get("long")).get("norms")),
        ]
        if fmt == "onnx":
            probes.append(
                ("the padded batch's vectors are", _mapping(p.get("padded")).get("norms"))
            )
        for what, norms in probes:
            if (problem := _norms_problem(what, norms)) is not None:
                return Check.failed(name, problem, observed=p)
    long = _mapping(_mapping(p.get("inputs")).get("long"))
    return Check.passed(
        name,
        f"cosine to sentence-transformers over {p.get('rows')} texts: least {least:.6f}, mean "
        f"{p.get('cos_mean'):.6f} (floor {floor}); a long input embedded whole at "
        f"{long.get('cos'):.6f}, one past the model refused"
        + ("; every vector unit length as the file gave it" if normalize else ""),
        observed=p,
    )


def _inputs_problem(fmt: str, recipe: str, inputs: Any, reference: Any, floor: float) -> str | None:
    """Why the file's record of the long inputs is not "the long one embedded whole, the one past
    the model refused", or None."""
    given = _mapping(inputs)
    ref = _mapping(reference)
    long, over = _mapping(given.get("long")), _mapping(given.get("over"))
    if not long or not over:
        return f"the script reports no long inputs: {given!r}"
    if fmt == "onnx":
        if long.get("ids_as_reference") is not True or long.get("tokens") != ref.get("long_tokens"):
            return (
                f"the shipped tokenizer gives the long input {long.get('tokens')} tokens, not "
                f"the {ref.get('long_tokens')} sentence-transformers embedded: it cuts or "
                "changes the text"
            )
        if over.get("tokens") != ref.get("over_tokens"):
            return (
                f"the shipped tokenizer gives the input past the model {over.get('tokens')} "
                f"tokens, not {ref.get('over_tokens')}: it cuts the text"
            )
    cos = _number(long.get("cos"))
    if cos is None or long.get("within") is not True or cos < floor:
        return (
            f"the long input of {ref.get('long_tokens')} tokens gives a vector at a cosine of "
            f"{long.get('cos')!r} to sentence-transformers' of the whole text, under {recipe}'s "
            f"floor {floor}: the file cuts or garbles a long input"
        )
    if fmt == "onnx" and over.get("past_limit") is not True:
        return (
            f"the input past the model is not past the max_input_tokens convert.json records: "
            f"{over!r}"
        )
    if isinstance(over.get("error"), str):
        return (
            f"the input of {ref.get('over_tokens')} tokens past the model's positions failed "
            f"with {over['error']!r}, not the refusal {fmt} gives such a text "
            f"({OVER_REFUSALS[fmt][0]}: ...{OVER_REFUSALS[fmt][1]}...)"
        )
    kind, part = OVER_REFUSALS[fmt]
    refused = over.get("refused")
    if not isinstance(refused, str) or not refused.startswith(f"{kind}: ") or part not in refused:
        return (
            f"an input of {ref.get('over_tokens')} tokens, past the model's positions, was "
            f"embedded rather than refused ({over!r}): the file cuts a text past the model "
            "without a word"
        )
    return None


def _publish(
    request: EncoderExportRequest,
    record: EmbeddingRecord,
    family: EmbeddingFamily,
    result: EncoderExportResult,
    events: EventStream,
    staged: Path,
    recipe: str,
    one: Mapping[str, Any],
    answer: Mapping[str, Any],
    checkpoint_sha256: str,
    needles: Sequence[bytes],
    tokenizer: Path,
) -> None:
    fmt = request.format
    name = PUBLISH_CHECK.format(format=fmt, recipe=recipe)
    try:
        if fmt == "onnx":
            # The uncut files (`embedding_tokenizer.write_uncut`), not the checkpoint's.
            for tokenizer_file in TOKENIZER_FILES:
                source = tokenizer / tokenizer_file
                if source.is_file():
                    shutil.copyfile(source, staged / tokenizer_file)
        artifact = staged / ARTIFACT[fmt]
        digests, leaks = folder_digests(staged, needles)
        if leaks:
            _add(
                result,
                events,
                Check.failed(name, f"files name a local path: {sorted(leaks)}", observed=leaks),
            )
            return
        report = convert_report(
            record,
            family,
            fmt,
            recipe,
            one,
            answer,
            checkpoint_sha256,
            hash_file(artifact),
            artifact.stat().st_size,
            digests.as_dict(),
        )
        text = json.dumps(report, indent=2) + "\n"
        # The report is published too: searched as the files are (`folder_digests` skips it).
        named = sorted({n.decode("utf-8", "replace") for n in needles if n in text.encode()})
        if named:
            _add(
                result,
                events,
                Check.failed(
                    name, f"{REPORT_NAME} would name a local path: {named}", observed=named
                ),
            )
            return
        (staged / REPORT_NAME).write_text(text, encoding="utf-8")
        target = request.dir_for(recipe)
        how = rename_no_replace(staged, target)
    except (OSError, FileExistsError) as exc:
        logger.exception("could not publish %s", recipe)
        _add(result, events, Check.failed(name, f"{recipe} could not be published: {exc}"))
        return
    result.folders[recipe] = str(target)
    result.reports[recipe] = report
    events.artifact(str(target / ARTIFACT[fmt]), name=f"{fmt}-{recipe}", verified=False)
    _add(result, events, Check.passed(name, f"{target} ({how})"))


def convert_report(
    record: EmbeddingRecord,
    family: EmbeddingFamily,
    fmt: str,
    recipe: str,
    one: Mapping[str, Any],
    answer: Mapping[str, Any],
    checkpoint_sha256: str,
    file_sha256: str,
    file_bytes: int,
    files: Mapping[str, Any],
) -> dict[str, Any]:
    """`convert.json` beside one precision's file: what `verify` ties the file to."""
    return {
        "schema": EMBEDDING_CONVERT_SCHEMA,
        "kind": KIND,
        "format": fmt,
        "precision": recipe,
        "modality": "text",
        "base_model": family.model,
        "base_model_revision": family.revision,
        "pooling": family.pooling,
        "normalize": family.normalize,
        "prefix": record.prefix,
        "max_input_tokens": family.max_input_tokens,
        "checkpoint": {
            "sha256": checkpoint_sha256,
            "decision_sha256": record.decision_sha256,
        },
        "file": {"name": ARTIFACT[fmt], "sha256": file_sha256, "bytes": file_bytes},
        "files": dict(files),
        "recipe": one.get("recipe"),
        "interface": one.get("interface"),
        "parity": one.get("parity"),
        "audit": one.get("audit"),
        "versions": answer.get("versions"),
        "verified": False,
        "unverified_reason": NOT_VERIFIED,
        "limitations": [NOT_ON_APP],
    }


def summarise(result: EncoderExportResult) -> list[str]:
    lines = [f"outcome: {result.outcome.value}"]
    family = result.family.model if result.family else "?"
    lines.append(f"  {family} to {result.request.format}: {', '.join(result.request.recipes)}")
    for recipe, folder in result.folders.items():
        parity = _mapping(result.reports.get(recipe, {}).get("parity"))
        size = _mapping(result.reports.get(recipe, {}).get("file")).get("bytes")
        lines.append(f"  {recipe}: {folder} ({size} bytes), least cosine {parity.get('cos_min')}")
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    lines.append(f"  not verified: {NOT_VERIFIED}")
    return lines
