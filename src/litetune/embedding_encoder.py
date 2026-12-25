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
  tokenizer.json as an `HF_Tokenizer` section. In LiteRT-LM's source at v0.20.1
  (`runtime/executor/embedding_litert_compiled_model_executor.cc`) the engine takes only
  signatures whose key starts with "encoder" (lines 101, 124), finds the inputs by those two
  names (103-104) and fills the mask with 1 for a token and 0 for padding (447-449); its HF
  tokenizer adds no special tokens (`support/tokenizer/huggingface_tokenizer.cc:73`), so the
  metadata declares the family's own as `bos_token` and `eos_token`, and `max_input_length` is
  the largest signature. The encoder adds the position and token-type rows itself, and masks
  padding with -10000, which a float16 activation holds: the smallest float32 there made the
  Mac GPU's float16 vectors NaN (2026-12-25). The text encoder section declares
  `prefer_activation_type` fp32 (`ACTIVATION_TYPE`): with the runtime's default, float16, the
  Mac GPU's fp32 file gave vectors at a mean cosine of 0.63 to the reference, and with fp32 at
  1.0 (2026-12-25, 50 sentences). Each precision is litetune's recipe of that name for the LLM
  path (`recipes.ALIASES`), applied by litert-quantizer to both graphs. `int4`'s fully
  connected weights are GPTQ's, as on the LLM path (`int4_gptq`): the recipe rounded to
  nearest cost the decider a resolved 0.0084 ±0.0042 in a draw of the 10-shot gate and left it
  inconclusive on both backends (MEASUREMENTS.md, same section). GPTQ (`gptq_core`) runs in the
  export environment on `CALIBRATION_ROWS` training rows on an encoder written with each
  LayerNorm's scale and shift moved into the weights that read it (`folded_encoder`, held to
  the model in float32 first), whose text encoder is then quantized with the readback rules
  (`recipes.readback_recipe`); the file is refused unless every int4 fully connected weight in
  it equals one GPTQ wrote. The token table is the recipe's int4, rounded to nearest.

**Parity.** Each file is run where it was written -- ONNX Runtime's CPU provider; LiteRT-LM's
`EmbeddingEngine` on the CPU, tokenizer and special tokens from the bundle -- on the first
`PARITY_ROWS` texts of the held-out rows `tune` wrote beside the checkpoint, each behind the
decider's prefix, and compared by cosine with the same function in torch, float32, eager. A
file whose least cosine is under its precision's `PARITY_FLOORS` is not published: such a graph
does not compute the model. The floors are litetune's, not a measurement of the decider, which
`verify` measures; the ONNX graph is also run on one right-padded batch of eight texts against
the same texts alone.

Each precision is published into `<output-dir>/<precision>/` with `convert.json`
(`EMBEDDING_CONVERT_SCHEMA`, `kind` "export"), staged first and moved into place in one rename
that refuses an existing destination (`onnx_convert.rename_no_replace`); every file is hashed
and searched for a local path first.
"""

from __future__ import annotations

import json
import logging
import os
import random
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from litetune import envs, int4_gptq, recipes
from litetune.checks import Check, CheckSet, Outcome
from litetune.embedding_export import (
    EMBEDDING_CONVERT_SCHEMA,
    EXPORT_KIND,
    ONNX_OUTPUT,
    REPORT_NAME,
)
from litetune.embedding_models import DECIDER_PREFIX, EmbeddingFamily, family_of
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
# The tokenizer files written beside an ONNX graph, those of them the checkpoint has; the
# application reads tokenizer.json.
TOKENIZER_FILES: Final[tuple[str, ...]] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)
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
# The least cosine to the torch function a file must reach on every parity text, per
# precision: litetune's floors for "this graph computes the model", set under what each
# precision gave on bge-small-en-v1.5 (MEASUREMENTS.md, "bge-small-en-v1.5: a decider
# fine-tuned and exported"); the decider's cost is `verify`'s.
PARITY_FLOORS: Final[Mapping[str, float]] = {
    "fp32": 0.9999,
    "fp16": 0.999,
    "int8": 0.99,
    "int4": 0.9,
}
# A whole convert of a 33M-parameter encoder took minutes on a Mac mini; a bound, not a
# measurement of anything larger.
DEFAULT_TIMEOUT_S: Final = 2 * 3600

REQUEST_CHECK: Final = "embedding export request"
ENV_CHECK: Final = "embedding export environment"
EXPORT_CHECK: Final = "embedding export"
BUILD_CHECK: Final = "embedding {format} build {recipe}"
PARITY_CHECK: Final = "embedding {format} parity {recipe}"
PUBLISH_CHECK: Final = "embedding {format} publish {recipe}"

NOT_VERIFIED: Final = (
    "written and compared with the torch function on the parity texts only; the decider the "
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
    """The texts of the rows `tune` wrote at `path`, the first `limit` (all for None)."""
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


def litert_recipe_argument(precision: str) -> str | None:
    """What litert-quantizer is given for `precision`: None for fp32, else the LLM path's recipe
    of that name (`recipes.ALIASES`), a rules file or the quantizer's own recipe name."""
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
) -> dict[str, Any]:
    """What the export script reads: it writes each precision under `out` and its answer to
    `answer`, outside `out`, so that a script stopped before making `out` still answers.
    `calibration`, the calibration texts, is given where LiteRT-LM int4 is GPTQ's."""
    spec: dict[str, Any] = {
        "model": str(request.model),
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
            "quantizer": {p: litert_recipe_argument(p) for p in request.recipes},
            "recipe_names": {p: recipes.resolve(p) for p in request.recipes},
        }
        if calibration is not None:
            readback = recipes.readback_recipe("int4")
            if readback is None:
                raise EncoderExportError("litetune has no readback rules for int4")
            spec["gptq"] = {
                "calibration": str(calibration),
                "batch": GPTQ_BATCH,
                "readback": str(readback),
            }
    return spec


def export_script(fmt: str) -> str:
    """The script for `fmt`: the shared head, then the format's own part."""
    if fmt == "onnx":
        return _HEAD + FOLD_TRANSPOSES_SOURCE + _ONNX
    return _HEAD + _LITERT


# ---------------------------------------------------------------------------
# The scripts
# ---------------------------------------------------------------------------
#
# The helpers above `main` take the modules they use, so the tests run the ones that need only
# numpy in this process.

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


def parity(np, got, ref, floor):
    """The cosine of each file vector to the reference's, and whether every one reaches `floor`.
    A vector that is not finite is a failure whatever its cosine."""
    got = np.asarray(got, dtype=np.float64)
    finite = bool(np.isfinite(got).all())
    c = cosines(np, got, ref) if finite else np.full(len(got), np.nan)
    least = float(np.nanmin(c)) if finite else None
    return {
        "rows": int(len(got)),
        "finite": finite,
        "cos_min": least,
        "cos_mean": float(np.mean(c)) if finite else None,
        "max_abs": float(np.abs(got - ref).max()) if finite else None,
        "floor": floor,
        "within": bool(finite and least is not None and least >= floor),
    }


def pool(torch, hidden, mask, pooling, normalize):
    """The sentence embedding of `hidden` [b, n, d] under `mask` [b, n] (1 a token, 0 padding),
    as sentence-transformers' Pooling then Normalize compute it."""
    if pooling == "cls":
        v = hidden.narrow(1, 0, 1).reshape(hidden.shape[0], hidden.shape[2])
    elif pooling == "mean":
        m = mask.to(hidden.dtype).unsqueeze(-1)
        v = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
    else:
        raise ValueError(f"no pooling named {pooling!r}")
    return torch.nn.functional.normalize(v, p=2, dim=-1) if normalize else v


def load(torch, spec):
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(
        spec["model"], dtype=torch.float32, attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(spec["model"])
    return model, tokenizer


def encoded(tokenizer, spec, texts):
    """Each text behind the prefix as the tokenizer gives it, its special tokens included."""
    ids = [tokenizer(spec["prefix"] + t, add_special_tokens=True)["input_ids"] for t in texts]
    longest = max(len(i) for i in ids)
    if longest > spec["max_input_tokens"]:
        raise ValueError(f"a parity text is {longest} tokens, past the model's "
                         f"{spec['max_input_tokens']}")
    return ids


def reference(torch, np, model, spec, ids):
    """The function exported, in torch float32 eager, one text at a time."""
    out = []
    with torch.no_grad():
        for row in ids:
            x = torch.tensor([row], dtype=torch.long)
            m = torch.ones_like(x)
            h = model(input_ids=x, attention_mask=m).last_hidden_state
            out.append(pool(torch, h, m, spec["pooling"], spec["normalize"])[0].numpy())
    return np.array(out, dtype=np.float64)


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


def audit(path):
    """What the file holds: its operators by type, each MatMulNBits' bits and accuracy level,
    the MatMuls left reading a constant weight, and the initializers' bytes by type."""
    import collections

    import onnx
    from onnx import helper

    model = onnx.load(str(path))
    inits = {t.name: t for t in model.graph.initializer}
    made = {o: n for n in model.graph.node for o in n.output}
    ops = collections.Counter(n.op_type for n in model.graph.node)
    by_bits = collections.Counter()
    float_weight_matmuls = 0
    for node in model.graph.node:
        if node.op_type == "MatMulNBits":
            a = {x.name: helper.get_attribute_value(x) for x in node.attribute}
            by_bits[f"{a.get('bits')}:{a.get('accuracy_level', 0)}"] += 1
        elif node.op_type == "MatMul" and len(node.input) > 1:
            b = node.input[1]
            if b in inits or (b in made and made[b].op_type in ("Transpose", "Cast")):
                float_weight_matmuls += 1
    sizes = collections.Counter()
    for t in model.graph.initializer:
        sizes[onnx.TensorProto.DataType.Name(t.data_type)] += len(t.raw_data)
    return {"ops": dict(sorted(ops.items())), "matmul_nbits": dict(by_bits),
            "matmuls_reading_a_constant": float_weight_matmuls,
            "initializer_bytes": dict(sorted(sizes.items()))}


def run_file(np, ort, path, ids, pad):
    """The file's vectors, each text alone, then one right-padded batch of the first eight."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    alone = []
    for row in ids:
        x = np.array([row], dtype=np.int64)
        alone.append(session.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})[0][0])
    rows = ids[:8]
    width = max(len(r) for r in rows)
    x = np.array([r + [pad] * (width - len(r)) for r in rows], dtype=np.int64)
    m = np.array([[1] * len(r) + [0] * (width - len(r)) for r in rows], dtype=np.int64)
    batch = session.run(None, {"input_ids": x, "attention_mask": m})[0]
    io = {"inputs": [{"name": i.name, "type": i.type, "shape": [str(d) for d in i.shape]}
                     for i in session.get_inputs()],
          "outputs": [{"name": o.name, "type": o.type, "shape": [str(d) for d in o.shape]}
                      for o in session.get_outputs()]}
    return np.array(alone, dtype=np.float64), np.array(batch, dtype=np.float64), io


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    answer = {"ok": False, "versions": {}, "recipes": {}}
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        import torch

        torch.set_num_threads(4)
        answer["versions"] = versions(("torch", "transformers", "onnx", "onnxruntime",
                                       "onnxscript", "onnx-ir", "numpy"))
        model, tokenizer = phase("load", lambda: load(torch, spec))
        texts = json.loads(Path(spec["texts"]).read_text(encoding="utf-8"))
        ids = phase("inputs", lambda: encoded(tokenizer, spec, texts))
        ref = phase("reference", lambda: reference(torch, np, model, spec, ids))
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
                got, batch, io = phase("session", lambda: run_file(
                    np, ort, path, ids, spec["pad_token_id"]))
                check = parity(np, got, ref, spec["parity_floors"][recipe])
                padded = cosines(np, batch, got[: len(batch)])
                check["padded_batch_vs_alone_cos_min"] = float(np.min(padded))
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
            n = embeddings.shape[1]
            h = embeddings + e.position_embeddings.weight[:n].unsqueeze(0)
            h = h + e.token_type_embeddings.weight[0]
            h = e.LayerNorm(h)
            # -10000, not float32's least value: a float16 activation holds it (module docstring).
            extended = (1.0 - input_mask)[:, None, None, :] * -10000.0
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


def tensor_types(path):
    """The constant tensors of a .tflite by type: count and bytes, from its flatbuffer."""
    import collections

    from ai_edge_litert import schema_py_generated as schema

    names = {v: k for k, v in vars(schema.TensorType).items() if not k.startswith("_")}
    data = Path(path).read_bytes()
    model = schema.Model.GetRootAs(data, 0)
    counts, sizes = collections.Counter(), collections.Counter()
    for g in range(model.SubgraphsLength()):
        sub = model.Subgraphs(g)
        for t in range(sub.TensorsLength()):
            tensor = sub.Tensors(t)
            if tensor.Buffer() <= 0:
                continue
            buffer = model.Buffers(tensor.Buffer())
            size = buffer.DataLength() or int(buffer.Size())
            if size <= 0:
                continue
            kind = names.get(tensor.Type(), str(tensor.Type()))
            counts[kind] += 1
            sizes[kind] += size
    return {"constants": dict(sorted(counts.items())), "bytes": dict(sorted(sizes.items()))}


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
            n, width = embeddings.shape[1], embeddings.shape[2]
            x = embeddings + self.position[:n].unsqueeze(0) + self.token_type
            normed = F.layer_norm(x, (width,), eps=eps)
            stream = normed * self.first[0] + self.first[1]
            # -10000, not float32's least value: a float16 activation holds it (module docstring).
            extended = (1.0 - input_mask)[:, None, None, :] * -10000.0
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


def fold_layer_norms(torch, model):
    """Each LayerNorm's scale and shift moved into the fully connected weights that read it,
    the LayerNorm left with scale 1 and shift 0: the same function. The converter folds a
    LayerNorm's affine into the weight after it (the int4 readback of an unfolded model failed
    on layer 0's query, named for the LayerNorm and the Linear both, 2026-12-25), which takes
    GPTQ's weights off the grid; folded here first, the weights GPTQ puts on the grid are the
    ones the file holds."""
    readers = [(model.embeddings.LayerNorm, model.encoder.layer[0], GPTQ_GROUPS[0])]
    for index, layer in enumerate(model.encoder.layer):
        readers.append((layer.attention.output.LayerNorm, layer, GPTQ_GROUPS[2]))
        if index + 1 < len(model.encoder.layer):
            readers.append((layer.output.LayerNorm, model.encoder.layer[index + 1],
                            GPTQ_GROUPS[0]))
    with torch.no_grad():
        for norm, layer, group in readers:
            gamma, beta = norm.weight.clone(), norm.bias.clone()
            for name in group:
                linear = layer.get_submodule(name)
                linear.bias += linear.weight @ beta
                linear.weight *= gamma[None, :]
            norm.weight.fill_(1.0)
            norm.bias.zero_()
    return len(readers)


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
    written, report = gptq_layers(torch, np, core, encoder, batches)
    report["rows"] = len(texts)
    report["folded_float_parity"] = folded
    width = spec["embedding_dim"]
    converter = None
    import litert_torch

    for n in spec["signatures"]:
        kwargs = {"embeddings": torch.zeros((1, n, width)), "input_mask": torch.ones((1, n))}
        add = litert_torch.signature if converter is None else converter.signature
        converter = add(f"encoder_{n}", encoder, sample_kwargs=kwargs)
    converter.convert().export(str(where / "text_encoder.tflite"))
    return core, written, report


def run_bundle(np, path, texts, spec, cache):
    """The bundle's vectors through LiteRT-LM's EmbeddingEngine on the CPU: its tokenizer, its
    special tokens, the decider's prefix on each text, normalised by the engine."""
    import litert_lm

    out = []
    with litert_lm.EmbeddingEngine(str(path), backend=litert_lm.Backend.CPU(thread_count=4),
                                   cache_dir=str(cache),
                                   max_input_length=max(spec["signatures"])) as engine:
        options = litert_lm.EmbeddingOptions(
            normalize=True, insert_special_tokens=True,
            input_overflow_strategy=litert_lm.InputOverflowStrategy.ERROR)
        for text in texts:
            out.append(list(engine.compute_embedding(spec["prefix"] + text,
                                                     options=options).embedding))
    return np.array(out, dtype=np.float64)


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
        texts = json.loads(Path(spec["texts"]).read_text(encoding="utf-8"))
        ids = phase("inputs", lambda: encoded(tokenizer, spec, texts))
        ref = phase("reference", lambda: reference(torch, np, model, spec, ids))
        answer["reference"] = {"rows": len(ids), "longest_tokens": max(len(i) for i in ids)}
        out = Path(spec["out"])
        float_dir = out / "_float"
        float_dir.mkdir(parents=True)
        started = time.time()
        phase("export", lambda: convert(torch, model, spec, float_dir))
        answer["export_seconds"] = round(time.time() - started, 1)
        tokenizer_json = Path(spec["model"]) / "tokenizer.json"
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
                audit = {part: phase("audit", lambda: tensor_types(work / f"{part}.tflite"))
                         for part in ("embedder", "text_encoder")}
                (work / "embedding_metadata.textproto").write_text(metadata_text(spec))
                (work / "build.toml").write_text(toml_text(spec))
                shutil.copyfile(tokenizer_json, work / "tokenizer.json")
                phase("pack", lambda: build(work))
                os.replace(work / "model.litertlm", folder / "model.litertlm")
                cache = work / "cache"
                cache.mkdir()
                got = phase("engine", lambda: run_bundle(np, folder / "model.litertlm", texts,
                                                         spec, cache))
                check = parity(np, got, ref, spec["parity_floors"][recipe])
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
    env = request.env
    try:
        if request.auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
        logger.exception("provisioning %s failed", env.name)
        _add(result, events, Check.unchecked(ENV_CHECK, f"{env.name}: {type(exc).__name__}: {exc}"))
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
    out = staging / "out"
    calibration_path = None
    if calibration is not None:
        calibration_path = staging / "calibration.json"
        calibration_path.write_text(
            json.dumps(calibration[0], ensure_ascii=False), encoding="utf-8"
        )
        # The arithmetic, beside the script that imports it (`gptq_core`'s docstring).
        shutil.copyfile(int4_gptq.CORE_FILE, staging / GPTQ_CORE)
    spec = script_spec(request, family, texts_path, out, staging / "answer.json", calibration_path)
    spec_path = staging / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    script = staging / SCRIPT_NAME[fmt]
    script.write_text(export_script(fmt), encoding="utf-8")
    events.note(f"exporting {family.model} to {fmt}: {', '.join(request.recipes)}")
    started = time.perf_counter()
    try:
        proc = request.env.run(["python", str(script), str(spec_path)], timeout=request.timeout_s)
    except subprocess.TimeoutExpired:
        result.seconds = time.perf_counter() - started
        logger.warning("the embedding export timed out after %ss", request.timeout_s)
        _add(
            result,
            events,
            Check.unchecked(EXPORT_CHECK, f"no answer after {request.timeout_s}s (timeout)"),
        )
        return
    except OSError as exc:
        logger.exception("could not start the embedding export script")
        _add(
            result,
            events,
            Check.unchecked(EXPORT_CHECK, f"the export script could not be started: {exc}"),
        )
        return
    result.seconds = time.perf_counter() - started
    result.stderr_tail = (proc.stderr or "")[-2000:]
    answer_path = Path(spec["answer"])
    answer: dict[str, Any] | None = None
    if answer_path.is_file():
        try:
            loaded = json.loads(answer_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            logger.exception("the export script's answer could not be read")
            loaded = None
        answer = loaded if isinstance(loaded, dict) else None
    reading = read_returncode(proc.returncode)
    if answer is None:
        detail = (
            f"the export script was {reading.describe('the model')} and wrote no answer"
            if not reading.conclusive
            else f"the export script exited {proc.returncode} and wrote no answer: "
            f"{result.stderr_tail[-600:] or 'no stderr'}"
        )
        _add(result, events, Check.unchecked(EXPORT_CHECK, detail))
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
        _add(
            result,
            events,
            Check.passed(
                build_name,
                f"{one.get('bytes')} bytes in {one.get('seconds')}s",
                observed={"audit": one.get("audit")},
            ),
        )
        verdict = parity_verdict(fmt, recipe, one.get("parity"))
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
        )


def parity_verdict(fmt: str, recipe: str, parity: Any) -> Check:
    """The parity check of one file from the script's record of it."""
    name = PARITY_CHECK.format(format=fmt, recipe=recipe)
    p = _mapping(parity)
    floor = PARITY_FLOORS[recipe]
    if p.get("finite") is not True:
        return Check.failed(name, "the file's vectors are not all finite", observed=p)
    least = p.get("cos_min")
    if not isinstance(least, int | float) or isinstance(least, bool):
        return Check.failed(name, f"the script reports no least cosine: {p!r}", observed=p)
    if least < floor:
        return Check.failed(
            name,
            f"least cosine {least:.6f} to the torch function over {p.get('rows')} texts is under "
            f"{recipe}'s floor {floor}: the file does not compute the model",
            observed=p,
        )
    padded = p.get("padded_batch_vs_alone_cos_min")
    if isinstance(padded, int | float) and padded < floor:
        return Check.failed(
            name,
            f"a right-padded batch gives vectors at a least cosine of {padded:.6f} to the same "
            f"texts alone, under {recipe}'s floor {floor}: padding leaks into the embedding",
            observed=p,
        )
    return Check.passed(
        name,
        f"cosine to the torch function over {p.get('rows')} texts: least {least:.6f}, mean "
        f"{p.get('cos_mean'):.6f} (floor {floor})",
        observed=p,
    )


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
) -> None:
    fmt = request.format
    name = PUBLISH_CHECK.format(format=fmt, recipe=recipe)
    try:
        if fmt == "onnx":
            for tokenizer_file in TOKENIZER_FILES:
                source = request.model / tokenizer_file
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
