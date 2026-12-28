"""`verify` for an embedding checkpoint: the decider the application builds, on both sides.

`litetune verify --reference <checkpoint>` lands here when the checkpoint's
`litetune.json` is an embedding record (`embedding_tune`). flutter_edge_ai's
`EmbeddingModel.createDecider` embeds every input behind `DECIDER_PREFIX` and
answers with the option whose centroid -- the mean of its examples' vectors,
L2-normalised -- is nearest by cosine. So that is what is measured, the way
the measurement this path rests on measured it
(MEASUREMENTS.md, "EmbeddingGemma 2: many labels"):

- **the reference**, the fine-tune in float32 through sentence-transformers on
  the device tune would use (the environment's probe, or `LITETUNE_DEVICE`;
  TF32 off on CUDA), prompt `PROMPT_NAME`, normalised (`REFERENCE_SCRIPT`, in
  `envs.EMBED_TRAIN`);
- **the candidate**, the `.litertlm`, through LiteRT-LM's `EmbeddingEngine` on
  the CPU backend, `DECIDER_PREFIX` + the text, normalised (`ENGINE_SCRIPT`, in
  `envs.RUNTIME`);
- optionally **Google's file**, measured as the candidate is, for the gain.

Every train and held-out state is embedded once per side. The deciders
(`EVAL_SCRIPT`, in `envs.EMBED_TRAIN`, which has numpy and torch): the centroid
of every training row; the centroid of `k` rows per option, `k` in `KS`, drawn
`DRAWS` times with seeds 0.. -- the same rows for every side, so the sides are
paired; and a linear layer (LBFGS, cross-entropy, weight decay `LINEAR_DECAY`).

**The gate.** The conversion cost is the reference's accuracy minus the
candidate's on the `GATED_K`-shot centroid decider, on the same held-out rows,
with `metrics.paired_difference`'s CI95 -- once per draw. It passes when every
draw's interval lies at or under the threshold, fails when any draw's lies
entirely above it, and is inconclusive otherwise, as `verify._gate` reads one
interval. Per draw, not pooled: the draws share rows and vectors, so pooling
them would count each row `DRAWS` times.

The engine hazard: LiteRT-LM writes the XNNPack weight cache beside the model
unless it is given a cache directory, and processes writing one cache path at
once failed with "could not verify buffer list mapping"
(MEASUREMENTS.md, "EmbeddingGemma 2: the graft"). Here each engine run
gets its own cache directory under this run's temporary directory
(`cache_dir`), so nothing is written beside the user's file or Google's, and no
two runs -- of this verify or of another one -- share a cache path.

The candidate and Google's file are embedded side by side, one process each
(`ENGINES_SCRIPT`), when they are two files and the machine has the CPUs for
both at `threads` each; otherwise one after another. On a 32-vCPU Intel Xeon @
2.20GHz, LiteRT-LM 0.18.0 at 4 threads, 11,775 texts, `verify` took 76 and 62
minutes (int8, int4) one side after another and 47 and 35 side by side
(MEASUREMENTS.md, "EmbeddingGemma 2: litetune end to end"). The side-by-side
processes are started by one child of
`StageEnv.run`, not by threads here: `envs`' signal guard works on the main
thread only, and a grandchild stays in the child's session and job object, so
`envs` stops it with the child.

Only the candidate decides the verdict. When Google's file cannot be embedded,
that is a limitation and the gain is not reported; the candidate is still
gated.

**A checkpoint tuned on images** (`EmbeddingRecord.is_image`) is measured the
same way on its image split, read by `embedding_tune.read_image_split`, the
reader `tune` uses: each row's file is confined to the split and checked against
its `image_sha256` before anything runs, and a picture in both halves is
refused. Each script reads a picture's file once, hashes those bytes against
the row's `image_sha256` and embeds them, so a file changed after the check is
refused rather than embedded. The reference is the checkpoint through
transformers with its vision tower and its own processor, whose files must be
the ones `tune` recorded (`EmbeddingRecord.processor_sha256`), each picture
turned into a vector by the source
`tune` trains with (`embedding_tune.IMAGE_INPUT_SOURCE`) at the record's budget
of vision tokens, the mean over every token (`IMAGE_REFERENCE_SCRIPT`). It
reports the soft tokens it made of each picture, and a count other than the
one `tune` recorded for it is refused. The candidate is the file through
`EmbeddingEngine` with the backends litetune gives text and vision at that
budget, each image given as its bytes (`IMAGE_ENGINE_SCRIPT`); the engine
reports no per-image count, so only the reference's is compared. Google's file
is the text-vision file (`embedding_vision.VISION_FILE`). On the GPU, both
towers are given that backend when the vision encoder constraints allow it;
adapter constraints are recorded and left to LiteRT-LM
(`IMAGE_GPU_MEASURED`). A convert report that records another budget, or another
modality, than the reference is refused.

Nothing litetune reads shows which device the vision encoder itself ran on.
On a CPU image run, litert-lm 0.18.0 sets no thread count for the vision encoder (its Python
`EmbeddingEngine` and its C API set the main and the audio backends' only), so
the vision encoder is given the runtime's default CPU thread setting. An image run
therefore never embeds the candidate and Google's file side by side on the CPU, and on a
CPU with SME2, or one whose answer could not be read, where litetune's CPU runs
are held to one thread for repeatability (`devices.runtime_cpu_threads`), the
candidate is embedded twice and any difference between the two is a harness
failure. A GPU image run always repeats the candidate too.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from litetune import devices, envs, npu_intel, npu_qualcomm
from litetune.checks import Check, CheckSet, Outcome
from litetune.decisions import Decision, DecisionError, decision_from, read_questions
from litetune.embedding_export import (
    EMBEDDING_CONVERT_SCHEMA,
    EXPORT_KIND,
    GOOGLE_HUB_FILE,
    ONNX_OUTPUT,
    REPORT_NAME,
    VISION_HUB_FILE,
    DownloadFailed,
    HubFile,
    check_google_file,
    check_vision_file,
    download,
)
from litetune.embedding_models import UNIT_NORM_TOLERANCE, EmbeddingFamily, family_of
from litetune.embedding_tune import (
    DECIDER_PREFIX,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    IMAGE_INPUT_SOURCE,
    IMAGE_PREFIX,
    IMAGE_TOKEN_TEXT,
    PROCESSOR_FILES,
    PROMPT_NAME,
    EmbeddingRecord,
    EmbeddingTuneError,
    LabelledImage,
    LabelledText,
    derive_script,
    groups_in_both,
    pictures_in_both,
    processor_digests,
    read_image_split,
    refuse_audio_rows,
    refuse_video_rows,
    states_of,
    texts_in_both,
)
from litetune.evaluate import (
    GPU_IDLE_READING,
    RUNTIME_ENGINE_SOURCE,
    adapter_refusal,
    adapter_selected,
    adapter_selected_note,
    adapters_of,
    gpu_evidence,
    gpu_observed,
    gpu_read_here,
    gpu_unbound,
    gpu_unused,
    software_adapter,
    software_adapter_refusal,
    windows_luid_times,
    with_adapters,
)
from litetune.events import EventStream
from litetune.llm_images import VISION_BACKEND_SOURCE
from litetune.metrics import (
    Difference,
    cost_warnings,
    paired_difference,
    resolved_cost_limitation,
    rows_to_resolve,
    warning_lines,
)
from litetune.prepare import (
    PrepareError,
    read_objects,
    read_rows,
    refuse_image_and_prompt,
    rows_are_images,
)
from litetune.storage import hash_file

logger = logging.getLogger(__name__)

SCORER = "embedding-centroid"
SCORER_MEANS = (
    "flutter_edge_ai's EmbeddingModel.createDecider's centroid answer with no abstention: the "
    "option whose centroid -- the mean of its examples' embeddings, L2-normalised -- has the "
    "highest cosine to the input's embedding, every input answered; every text embedded behind "
    "the decider's prefix"
)

# eval_s5.py's `KS` and `DRAWS`; the gate reads the larger k.
KS = (5, 10)
DRAWS = 5
GATED_K = 10
# eval_s5.py's linear layer.
LINEAR_DECAY = 1e-5
# flutter_edge_ai's default calibration, EmbeddingDeciderCalibration.crossFit:
# keep 0.95 (lib/src/decision/decider_method.dart:99). Its five folds are fixed
# in EVAL_SCRIPT, as they are in the app.
CROSSFIT_KEEP = 0.95
# The spike's criterion (the design, "Gate").
DEFAULT_MAX_CONVERSION_COST = 0.01
DEFAULT_THREADS = 4
REFERENCE_BATCH = 64
# flutter_edge_ai's input cap (litert_lm_embedding_pass.dart, "The input cap is
# set explicitly to 1024 tokens").
MAX_INPUT_TOKENS = 1024
# Only these runs stop the others when they fail: Google's file is not gated.
# (The candidate's second run of an image verify, `REPEAT_SIDE`, stops them too.)
STOP_ON = ("candidate",)

# Allowances, not measurements: a start-up, then a budget per text.
STARTUP_TIMEOUT_S = 900
ROW_TIMEOUT_S = 2
EVAL_TIMEOUT_S = 3600
# How long a terminated engine run gets to exit before it is killed.
STOP_TIMEOUT_S = 30

RECORD_CHECK = "the reference is an embedding checkpoint"
ROWS_CHECK = "rows are the decision's states"
BASE_CHECK = "Google's file"
REFERENCE_CHECK = "reference embeddings"
CANDIDATE_CHECK = "candidate embeddings"
BASE_EMBED_CHECK = "Google's file embeddings"
EVAL_CHECK = "decider accuracy"
GATE_CHECK = "conversion cost within threshold"

CPU_ONLY = (
    "measured on the CPU backend of LiteRT-LM's EmbeddingEngine, {threads}, from the "
    "litert-lm package on PyPI on this host's CPU -- not the application's own build of the "
    "runtime on a device's CPU; the GPU and the NPU are not measured"
)
CALIBRATION_MEASURED = (
    "the application's default calibration, EmbeddingDeciderCalibration.crossFit keeping {keep} "
    "(flutter_edge_ai lib/src/decision/decider_method.dart:99, "
    "lib/src/embedding/embedding_model.dart:181-182), is fitted here as the app fits it, on the "
    "k examples per option of each draw, and reported as crossfit_k*: how many held-out inputs "
    "it answers and how many of those it answers right; it is not gated. The gated accuracy "
    "answers every input. The examples enter the folds in the draw's order and no option has a "
    "description; an app that lists them otherwise, or passes descriptions (each one an input "
    "of rank 0), gets other folds and another threshold. The held-out rows are in scope only, so "
    "how many out-of-scope inputs it refuses is not measured, nor are a threshold carried from "
    "one file to another and the minSimilarity and fromLabelled calibrations"
)
FITTED_ON_EXAMPLES = (
    "the application's decider is fitted on the examples it is given at run time. Here it is "
    "fitted on {ks} training rows per option ({draws} draws each) and on every training row; "
    "an application given other examples gets another accuracy"
)
DESCRIPTIONS_UNUSED = (
    "the options' descriptions are not embedded here, nor were they trained on; an application "
    "that passes them to the decider is not measured"
)
LINEAR_NOT_GATED = (
    f"the linear decider (LBFGS, cross-entropy, weight decay {LINEAR_DECAY:g}) is fitted on every "
    "training row, and is reported and not gated"
)
BASE_FAILED = (
    "Google's file could not be embedded, so the gain over it is not reported; the candidate is "
    "gated as without it: {reason}"
)
NOT_TIED = "the file is not tied to the reference checkpoint: {reason}"
# An exported family's file (`embedding_encoder`): ONNX or LiteRT-LM, no NPU file, no Google file.
ONNX_NOT_EXPORTED = (
    "--model {model} is an ONNX file, and the reference is a {base} fine-tune, which convert "
    "does not write to ONNX"
)
EXPORTED_NO_NPU = (
    "--backend npu: convert writes no NPU file of {model}; measure its file on the CPU or the GPU"
)
EXPORTED_NO_BASE = (
    "--with-base and --base-litertlm run Google's EmbeddingGemma 2 file, and there is no such "
    "file of {model}; refused rather than ignored"
)
NO_BASE_EXPORTED = "the gain over the untuned {model} was not measured"
NO_TOKENIZER = (
    "there is no tokenizer.json beside {model}: the ONNX graph takes ids, and verify makes them "
    "from the tokenizer the folder ships"
)
ONNX_CPU_ONLY = (
    "measured on onnxruntime's CPU execution provider, {threads}, from the onnxruntime package "
    "on PyPI on this host's CPU -- not the application's ONNX runtime on a device; the GPU is "
    "not measured in this run"
)
ONNX_GPU_MEASURED = (
    "{how} onnxruntime's WebGPU plugin execution provider (onnxruntime-ep-webgpu, from PyPI) on "
    "this host's GPU, one text at a time -- not the application's ONNX runtime on a device; "
    "each MatMul and MatMulNBits convert's audit counts in the graph ran on it, and the other "
    "nodes by provider are recorded "
    "(`placement`, from onnxruntime's profiler on one text); the CPU is not measured in this run"
)
# The operators that hold an ONNX graph's weights; the GPU run must see each the convert audit
# counted, every one on WebGPU (ONNX_ENGINE_SCRIPT's `placement_problem`).
WEIGHT_OPS = ("MatMul", "MatMulNBits")
ONNX_NO_WEIGHT_OPS = (
    "{source} records no MatMul or MatMulNBits in the graph's audit: the GPU run could not show "
    "where the weights ran; convert the folder again"
)
ONNX_LIMIT_DIFFERS = (
    "{source} records the file takes {recorded!r} tokens, not the {cap} positions of {model}"
)
ONNX_TOKENIZED = (
    "the ids were made from the folder's tokenizer.json by the Hugging Face tokenizers library "
    "-- the same ids as the checkpoint's own tokenizer for all {rows} texts -- not by the "
    "application's tokenizer"
)
ONNX_IDS_DIFFER = (
    "the tokenizer.json beside {model} gives the ids the checkpoint's own tokenizer gives for "
    "{same} of {rows} texts only: the reference and the graph would embed different inputs"
)
ONNX_TOKENS_OVER = (
    "the folder's tokenizer gives a text of {longest} tokens, past the {cap} positions of "
    "{model}; the graph has no position for it"
)
NO_BASE = (
    "the gain over Google's file was not measured; pass --base-litertlm or --with-base to measure "
    "it on these rows"
)
# The precision of every GPU run here, text or image.
GPU_PRECISION = (
    "The Python EmbeddingEngine takes no activation data type: litert-lm "
    "0.18.0's to 0.21.0's embedding_engine.py deletes the keyword arguments it is given, so "
    "the GPU computes "
    "in the precision the runtime picks -- the file's own prefer_activation_type when it declares "
    "one, F16 otherwise -- which can differ from the application's"
)
GPU_MEASURED = (
    "{how} the GPU backend of LiteRT-LM's EmbeddingEngine, from the litert-lm package on "
    "PyPI on this host's GPU, one file at a time -- not the "
    "application's own build of the runtime on a device's GPU; the CPU and the NPU are not "
    "measured in this run. " + GPU_PRECISION
)
GPU_SEEN = "measured on"
# Not observed: the engine process's GPU work was not read or did not settle the
# question (`evaluate.gpu_observed`: the kernel on macOS, the GPU engine counters
# on Windows, the adapter the runtime names on Linux).
GPU_ASKED_FOR = "asked of, and not observed on,"
GPU_NOT_MEASURED_HERE = (
    "--backend gpu on {platform}: LiteRT-LM's GPU path for a {model} file is read "
    'for GPU work on macOS, Windows and Linux only (MEASUREMENTS.md, "The CPU and the GPU on a '
    'Mac" and "The GPU on Windows and Linux"), so it is refused here'
)
NPU_MEASURED = (
    "the candidate{base} ran on the {soc} NPU of {host} ({cpu}) through flutter_edge_ai's "
    "{native} Windows libraries (LiteRT-LM's EmbeddingEngine C API, LiteRtLm.dll, called "
    "from Python with ctypes in a process of its own), the same settings as the CPU path; the "
    "runtime's log named the Intel NPU {contexts} time(s). That is one "
    "machine, one driver and one runtime build; an application on another Windows "
    "installation or another flutter_edge_ai build is not measured here"
)
NPU_NOT_REPEATED = (
    "the runner embedded the first input twice before the run and the two vectors were not the "
    "same ({repeat}): the NPU run is not shown repeatable, and a measurement of it would not "
    "describe the file. Every Intel NPU run measured repeated its first input exactly, and so "
    "did every Qualcomm NPU run on the Galaxy S25 Ultra that embedded at all"
)
NPU_MEASURED_PHONE = (
    "the candidate{base} ran on the {soc} NPU of {serial} ({model}, Android API {sdk}) through "
    "flutter_edge_ai's {native} Android libraries (LiteRT-LM's EmbeddingEngine C API, "
    "libLiteRtLm.so, through a JNI shim in litetune's runner APK) and Qualcomm's QNN runtime "
    "{qnn}, the same settings as the CPU path; the runner's logcat showed {contexts} QNN "
    "context(s) for the run. That is one phone, one Android build and one runtime build; an "
    "application on another phone or another flutter_edge_ai build is not measured here"
)
SIDE_BY_SIDE = (
    "the candidate and Google's file were embedded at the same time, each on its own {threads}; "
    "each file's time per input was measured with the other running"
)
DEVICE_WORDS = {"cpu": "the CPU", "cuda": "CUDA (TF32 off)", "mps": "MPS"}
# {device}: "the CPU", or "CUDA (TF32 off)" / "MPS", from the reference's report.
REFERENCE_ON = "the reference ran on {device} in float32 through sentence-transformers"

# -- a checkpoint tuned on images ------------------------------------------------
SCORER_MEANS_IMAGES = (
    "the centroid answer with no abstention, as flutter_edge_ai's EmbeddingModel.createDecider "
    "computes it for text, applied here to image embeddings (whether the application's decider "
    "takes image examples the same way was not checked): the option whose centroid -- the mean "
    "of its examples' embeddings, L2-normalised -- has the highest cosine to the input's "
    "embedding, every input answered; every image embedded on its own, with no task prompt"
)
# An allowance per image, not a measurement: an image runs the vision tower as
# well as the text tower.
IMAGE_ROW_TIMEOUT_S = 15
IMAGE_GPU_MEASURED = (
    "{how} LiteRT-LM's EmbeddingEngine, with both the text tower and vision encoder given the "
    "GPU backend, each image given as its "
    "bytes at a budget of at most {vision_tokens} vision tokens per image, from the litert-lm "
    "package on PyPI on this host, one file at a time -- not the application's own build of the "
    "runtime on a device; the NPU is not measured. litetune has run one image checkpoint so, "
    "on one Mac (MEASUREMENTS.md, \"The same int8 file on a Mac's CPU and GPU, and on "
    'Windows"); not with the vision encoder on a Windows or Linux GPU. ' + GPU_PRECISION
)
IMAGE_REFERENCE_ON = (
    "the reference ran on {device} in float32 through transformers: "
    "the checkpoint with its vision tower and its own processor, each image the processor's "
    "input at a budget of at most {vision_tokens} soft tokens, the mean over every token, "
    "L2-normalised"
)
VISION_THREADS = (
    "the vision encoder was given the CPU backend with its default thread setting: litert-lm "
    "0.18.0 to 0.21.0 set a thread "
    "count for an EmbeddingEngine's main and audio backends only (its Python embedding_engine.py "
    "and its C API), so {threads} applied to the text tower alone, and the candidate and Google's "
    "file were embedded one after the other. Nothing litetune reads shows which device the "
    "vision encoder itself ran on"
)
NOT_REPEATABLE = (
    "the candidate embedded twice on this CPU did not give the same vectors ({differ}): on a CPU "
    "with SME2, or one whose answer could not be read, litetune holds LiteRT-LM to one thread for "
    "repeatable results, and the vision encoder takes no thread count, so a difference between "
    "two runs of one file is the harness's, not the file's"
)
REPEATED = (
    "the candidate was embedded twice, the vision encoder given the CPU backend with its "
    "default thread setting, and "
    "gave the same vectors both times"
)
NOT_REPEATABLE_GPU = (
    "the candidate embedded twice with both towers given the GPU did not give the same vectors "
    "({differ}): a difference between two runs of one file is the harness's, not the file's"
)
REPEATED_GPU = (
    "the candidate was embedded twice with both its text tower and vision encoder given the GPU, "
    "and gave the same vectors both times"
)
NO_PROCESSOR = (
    "the reference {reference} has no {missing}: a checkpoint `tune` saved has its processor "
    "beside it ({files}), and the pictures are prepared by that one or not at all"
)
PROCESSOR_CHANGED = (
    "the reference's {names} hash to {found}, not the sha256 `tune` recorded in litetune.json "
    "({recorded}): the processor beside the checkpoint is not the one it was tuned with, and "
    "the pictures would be prepared otherwise. Restore the files `tune` saved"
)
SOFT_TOKENS_COMPARED = (
    "the reference made of each of {compared} pictures the soft tokens `tune` recorded for it, "
    "between {low} and {high} at a budget of {budget}; the engine reports no count per image, "
    "so the candidate's are not known"
)
SOFT_TOKENS_UNRECORDED = (
    "{n} of the pictures here were not in the splits `tune` read, so their soft tokens were not "
    "compared with tune's"
)
IMAGE_CPU_ONLY = (
    "measured on the CPU backend of LiteRT-LM's EmbeddingEngine, {threads}, each image given as "
    "its bytes (litert_lm.Content.ImageBytes) at a budget of at most {vision_tokens} vision "
    "tokens per image, from the litert-lm package on PyPI on this host's CPU -- not the "
    "application's own build of the runtime on a device's CPU; the NPU is not measured"
)
IMAGE_CALIBRATION = (
    "; the application's calibration is fitted here on image embeddings as it is on text ones, "
    "and whether the application's image path calibrates the same way was not checked"
)
IMAGE_DESCRIPTIONS_UNUSED = (
    "the options' descriptions are not embedded here, nor were they trained on; an application "
    "that passes them to the decider -- as text, beside image examples -- is not measured"
)


@dataclass
class EmbeddingVerify:
    """Everything one embedding verification needs from `verify`'s request."""

    model: Path
    reference: str
    heldout: Path
    # Where the decider's examples come from; `None` is train.jsonl beside `heldout`.
    train: Path | None = None
    base_litertlm: Path | None = None
    with_base: bool = False
    threads: int = DEFAULT_THREADS
    max_conversion_cost: float | None = None
    backend: str = "cpu"
    reference_role: str = "float_twin"
    limit: int | None = None
    # The other verify flags given that do not apply here, by their CLI names.
    not_applicable: tuple[str, ...] = ()
    train_env: envs.StageEnv = envs.EMBED_TRAIN
    runtime_env: envs.StageEnv = envs.RUNTIME
    auto_provision: bool = True

    @property
    def train_path(self) -> Path:
        return self.train if self.train is not None else Path(self.heldout).parent / "train.jsonl"

    @property
    def threshold(self) -> float:
        if self.max_conversion_cost is None:
            return DEFAULT_MAX_CONVERSION_COST
        return self.max_conversion_cost


# ---------------------------------------------------------------------------
# The scripts
# ---------------------------------------------------------------------------

# Defined before `ENCODER_REFERENCE_SCRIPT`, which carries it.
CANDIDATE_IDS_SOURCE = r'''
def candidate_ids(st, prompt, texts, spec):
    """For an ONNX candidate: the ids its folder's tokenizer.json gives each text behind
    `prompt`, special tokens included, written to spec["ids_out"]; how many are the ids the
    checkpoint's own tokenizer gives, and the longest. None without such a candidate."""
    if not spec.get("candidate_tokenizer"):
        return None
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(spec["candidate_tokenizer"])
    ids = [tokenizer.encode(prompt + text).ids for text in texts]
    own = st.tokenizer([prompt + text for text in texts], add_special_tokens=True,
                       truncation=False)["input_ids"]
    Path(spec["ids_out"]).write_text(json.dumps(ids), encoding="utf-8")
    return {
        "rows": len(ids),
        "max": max(len(row) for row in ids) if ids else None,
        "same_as_checkpoint": sum(1 for a, b in zip(ids, own) if list(a) == list(b)),
    }

'''

REFERENCE_SCRIPT = r'''
"""Embed texts with a fine-tuned EmbeddingGemma 2: sentence-transformers, float32, spec["device"].

Reads JSON {model, prompt_name, prefix, texts, threads, batch_size, out, report}
from argv[1]. Writes the L2-normalised vectors, float32, one row per text, to
spec["out"] (numpy.save) and JSON to spec["report"]. A checkpoint whose prompt
is not the decider's prefix, or a vector with a non-finite value or a zero norm,
is {"error": ...} and exit 3. As the measurement's sentence-transformers side
(MEASUREMENTS.md, "EmbeddingGemma 2: many labels").

The report's "tokens" counts each text's tokens with the prompt and the
tokenizer's specials, through the model's tokenizer without truncation, and how
many exceed `max_seq_length`: sentence-transformers cuts a text there, so such a
row's reference vector is of a shorter text than the one the engine embeds. A
text of exactly `max_seq_length` tokens fits, as prepare's
`measure_embedded_lengths` counts it (`n > limit` is over).
"""
import importlib.metadata
import json
import sys
import time
from pathlib import Path

REFUSED_EXIT = 3
# Pictures per language-model pass on an accelerator; the CPU takes one at a time.
REFERENCE_IMAGE_BATCH = 32


def reference_device(torch, given):
    """The device verify resolved (the probe, or LITETUNE_DEVICE); without an
    answer, CUDA if any, else the CPU. Float32 throughout: TF32 is turned off on
    CUDA, where torch would otherwise round matrix products to it."""
    device = given or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return device


def unusable_rows(np, v):
    """Indices of the rows with a non-finite value or a zero (or overflowing) norm."""
    with np.errstate(invalid="ignore", over="ignore"):
        norms = np.linalg.norm(v, axis=1)
    return np.flatnonzero(~np.isfinite(v).all(axis=1) | ~(np.isfinite(norms) & (norms > 0)))


def token_counts(st, prompt, texts, batch_size):
    """Each text's token count behind `prompt`, with the tokenizer's specials and
    without truncation: `st.tokenize` cuts at max_seq_length, so its count could
    never show a text longer than that."""
    counts = []
    for start in range(0, len(texts), batch_size):
        batch = [prompt + text for text in texts[start : start + batch_size]]
        ids = st.tokenizer(batch, add_special_tokens=True, truncation=False)["input_ids"]
        counts.extend(len(row) for row in ids)
    return counts


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    report = Path(spec["report"])

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(spec["threads"])
    device = reference_device(torch, spec.get("device"))
    started = time.time()
    st = SentenceTransformer(
        spec["model"],
        device=device,
        model_kwargs={"dtype": torch.float32},
        config_kwargs={"vision_config": None, "audio_config": None},
    )
    found = st.prompts.get(spec["prompt_name"])
    if found != spec["prefix"]:
        report.write_text(json.dumps({"error": (
            f"the checkpoint's prompt {spec['prompt_name']!r} is {found!r}, not the decider's "
            f"prefix {spec['prefix']!r}")}), encoding="utf-8")
        return REFUSED_EXIT
    texts = json.loads(Path(spec["texts"]).read_text(encoding="utf-8"))
    counts = token_counts(st, found, texts, spec["batch_size"])
    limit = st.max_seq_length
    raw = st.encode(
        texts,
        prompt_name=spec["prompt_name"],
        batch_size=spec["batch_size"],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float64)
    bad = unusable_rows(np, raw)
    if len(bad):
        report.write_text(json.dumps({"error": (
            f"{len(bad)} of {raw.shape[0]} reference vectors have a non-finite value or a zero "
            f"norm (rows {bad[:10].tolist()})")}), encoding="utf-8")
        return REFUSED_EXIT
    v = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    np.save(spec["out"], v.astype(np.float32))
    report.write_text(json.dumps({
        "rows": int(v.shape[0]),
        "dim": int(v.shape[1]),
        "seconds": round(time.time() - started, 1),
        "device": device,
        "dtype": "float32",
        "threads": torch.get_num_threads(),
        "max_seq_length": limit,
        "tokens": {
            "max": max(counts) if counts else None,
            "over_max_seq_length": sum(1 for n in counts if n > limit),
        },
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "sentence-transformers", "numpy")},
    }), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

ENGINE_SCRIPT = (
    r'''
"""Embed texts with a .litertlm through LiteRT-LM's EmbeddingEngine on spec["backend"].

Reads JSON {model, prefix, texts, backend, threads, cache_dir, max_input_length,
out, report} from argv[1]. The engine's cache -- XNNPack's weights on the CPU, the
GPU's programs on the GPU -- goes to spec["cache_dir"], not beside the model.
The settings flutter_edge_ai's litert_lm_embedding_pass.dart pins are set here
as the 0.18.0 wrapper names them: max_input_length, normalize, insert_special_tokens; an input past
max_input_length is an error (InputOverflowStrategy.ERROR) where the app
truncates and refuses the truncated response, a getter the PyPI wrapper does
not have. Writes the L2-normalised vectors, float32, one row per text, to
spec["out"] (numpy.save) and JSON to spec["report"], with what was set. A text
the engine refuses, or a vector with a non-finite value or a zero norm, is
{"error": ...} and exit 3. As the measurement's engine side
(MEASUREMENTS.md, "EmbeddingGemma 2: many labels").
"""
import importlib.metadata
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REFUSED_EXIT = 3


def unusable_rows(v):
    """Indices of the rows with a non-finite value or a zero (or overflowing) norm."""
    with np.errstate(invalid="ignore", over="ignore"):
        norms = np.linalg.norm(v, axis=1)
    return np.flatnonzero(~np.isfinite(v).all(axis=1) | ~(np.isfinite(norms) & (norms > 0)))

'''
    + RUNTIME_ENGINE_SOURCE
    + r"""

def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    report = Path(spec["report"])
    import litert_lm

    texts = json.loads(Path(spec["texts"]).read_text(encoding="utf-8"))
    settings = {
        "cache_dir": spec["cache_dir"],
        "max_input_length": spec["max_input_length"],
        "normalize": True,
        "insert_special_tokens": True,
        "input_overflow_strategy": "ERROR",
    }
    started = time.time()
    out, times = [], []
    on_gpu = spec.get("backend", "cpu") == "gpu"
    backend = backend_for("gpu") if on_gpu else litert_lm.Backend.CPU(thread_count=spec["threads"])
    device = {}
    with litert_lm.EmbeddingEngine(
        spec["model"],
        backend=backend,
        cache_dir=spec["cache_dir"],
        max_input_length=spec["max_input_length"],
    ) as engine:
        # On the GPU, the kernel's GPU time for this process once the engine
        # exists and again after the last text, with the engine still open: the
        # reading evaluate.gpu_observed takes as GPU work. Not asked on
        # the CPU, where it would only cost the probe's time.
        if on_gpu:
            device["at_engine"] = device_report()
            # The runtime has named its adapter by now, in this script's stderr
            # file; on a software one every vector would be the CPU's.
            software = software_adapter_in(spec.get("stderr"))
            if software is not None:
                report.write_text(json.dumps({"error": (
                    "stopped once the engine was built: LiteRT-LM selected a software "
                    "adapter, %s, which computes on the CPU" % software["name"])}),
                    encoding="utf-8")
                return REFUSED_EXIT
        options = litert_lm.EmbeddingOptions(
            normalize=True,
            insert_special_tokens=True,
            input_overflow_strategy=litert_lm.InputOverflowStrategy.ERROR,
        )
        for i, text in enumerate(texts):
            t1 = time.perf_counter()
            try:
                answer = engine.compute_embedding(spec["prefix"] + text, options=options)
            except RuntimeError as exc:
                report.write_text(json.dumps({"error": (
                    f"the engine refused text {i} ({len(text)} characters): {exc}; an input "
                    f"longer than {spec['max_input_length']} tokens is refused here")}),
                    encoding="utf-8")
                return REFUSED_EXIT
            out.append(list(answer.embedding))
            times.append(time.perf_counter() - t1)
        if on_gpu:
            device["after_generation"] = device_report()
    raw = np.array(out, dtype=np.float64)
    bad = unusable_rows(raw)
    if len(bad):
        report.write_text(json.dumps({"error": (
            f"{len(bad)} of {raw.shape[0]} engine vectors have a non-finite value or a zero "
            f"norm (rows {bad[:10].tolist()})")}), encoding="utf-8")
        return REFUSED_EXIT
    v = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    np.save(spec["out"], v.astype(np.float32))
    runtime = {}
    for dist in ("litert-lm", "litert-lm-api"):
        try:
            runtime[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    report.write_text(json.dumps({
        "rows": int(v.shape[0]),
        "dim": int(v.shape[1]),
        "seconds": round(time.time() - started, 1),
        "ms_median": round(1000 * statistics.median(times), 2) if times else None,
        "backend": "gpu" if on_gpu else "cpu",
        "threads": None if on_gpu else spec["threads"],
        "device": device,
        "settings": settings,
        "runtime": runtime,
        "cpu": cpu_report(),
        "python": platform.python_version(),
    }), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
)

# An exported family's reference (`embedding_models.EXPORT`): the same script, with the
# decider's prefix given as text -- the checkpoint has no prompt by that name, its
# sentence-transformers config has none at all -- and no vision or audio config to drop. For an
# ONNX candidate it also writes the ids the folder's tokenizer.json gives each text, which the
# ONNX runtime has no tokenizer to make (`ONNX_ENGINE_SCRIPT`).
ENCODER_REFERENCE_SCRIPT = derive_script(
    REFERENCE_SCRIPT,
    (
        (
            '"""Embed texts with a fine-tuned EmbeddingGemma 2: sentence-transformers, float32, '
            'spec["device"].',
            '"""Embed texts with a fine-tuned exported embedding model: sentence-transformers, '
            'float32, spec["device"].',
        ),
        ('        config_kwargs={"vision_config": None, "audio_config": None},\n', ""),
        (
            """    found = st.prompts.get(spec["prompt_name"])
    if found != spec["prefix"]:
        report.write_text(json.dumps({"error": (
            f"the checkpoint's prompt {spec['prompt_name']!r} is {found!r}, not the decider's "
            f"prefix {spec['prefix']!r}")}), encoding="utf-8")
        return REFUSED_EXIT
""",
            # At the model's own length, not the checkpoint's saved one: the files convert
            # writes embed up to it (`embedding_tokenizer`).
            """    found = spec["prefix"]
    st.max_seq_length = spec["max_seq_length"]
""",
        ),
        ('        prompt_name=spec["prompt_name"],\n', "        prompt=found,\n"),
        (
            "    limit = st.max_seq_length\n",
            "    limit = st.max_seq_length\n"
            "    candidate = candidate_ids(st, found, texts, spec)\n",
        ),
        (
            '            "over_max_seq_length": sum(1 for n in counts if n > limit),\n        },\n',
            '            "over_max_seq_length": sum(1 for n in counts if n > limit),\n        },\n'
            '        "candidate_tokens": candidate,\n',
        ),
        (
            "\ndef main():\n",
            CANDIDATE_IDS_SOURCE + "\ndef main():\n",
        ),
    ),
)

# An exported family's ONNX file (`embedding_encoder`) through onnxruntime: on the CPU provider,
# or with `--backend gpu` on the WebGPU plugin provider (onnxruntime-ep-webgpu, registered as
# `onnx_verify` registers it for onnxruntime-genai). Each text alone, as the application embeds
# one at a time; the ids are the reference script's, from the folder's tokenizer.json.
ONNX_ENGINE_SCRIPT = (
    r'''
"""Embed token ids with an ONNX sentence-embedding graph through onnxruntime on spec["backend"].

Reads JSON {model, ids, backend, threads, output, out, report, max_input_tokens, weight_ops,
unit_tolerance, embedding_dim} from argv[1]: `ids` a JSON file of one id list per text,
`output` the graph output to read, `max_input_tokens` the length convert.json records the file
takes, `weight_ops` the graph's MatMul and MatMulNBits by convert's audit, `unit_tolerance`
how far from 1 a raw vector's norm may be (None: the model does not normalise). Writes the
L2-normalised vectors, float32, one row per text, to spec["out"] (numpy.save) and JSON to
spec["report"]. A text past `max_input_tokens` (refused before any session), a vector with a
non-finite value or a zero norm, or a raw norm past `unit_tolerance`, a GPU session that does
not list the WebGPU provider before the run or after it, or a GPU run that did not run each of
`weight_ops` on WebGPU (`placement_problem`), or a text whose output is not one vector of
`embedding_dim`, is {"error": ...} and exit 3. A GPU session runs with onnxruntime's CPU
fallback off (`session_for`): a WebGPU failure stops the script.
"""
import importlib.metadata
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REFUSED_EXIT = 3


def unusable_rows(v):
    """Indices of the rows with a non-finite value or a zero (or overflowing) norm."""
    with np.errstate(invalid="ignore", over="ignore"):
        norms = np.linalg.norm(v, axis=1)
    return np.flatnonzero(~np.isfinite(v).all(axis=1) | ~(np.isfinite(norms) & (norms > 0)))


def session_for(ort, spec, options=None):
    """The session on the CPU provider at spec["threads"], or on the WebGPU plugin provider.

    onnxruntime's Python session runs a model again on the CPU when a provider fails, unless
    told not to; a GPU session here is told not to, so a WebGPU failure is an error, never a
    CPU run counted as the GPU's."""
    options = options or ort.SessionOptions()
    if spec["backend"] != "gpu":
        options.intra_op_num_threads = spec["threads"]
        return ort.InferenceSession(spec["model"], options, providers=["CPUExecutionProvider"])
    import onnxruntime_ep_webgpu

    name = onnxruntime_ep_webgpu.get_ep_name()
    # Once per process: onnxruntime refuses a library registered already (the placement
    # session and the measured one both come here).
    if not any(d.ep_name == name for d in ort.get_ep_devices()):
        ort.register_execution_provider_library(name, onnxruntime_ep_webgpu.get_library_path())
    devices = [d for d in ort.get_ep_devices() if d.ep_name == name]
    if not devices:
        raise RuntimeError(f"onnxruntime lists no device for {name}")
    options.add_provider_for_devices(devices, {})
    session = ort.InferenceSession(spec["model"], options)
    session.disable_fallback()
    return session


def feeds_of(row):
    """One text's inputs: its ids, every one a token to attend to."""
    ids = np.array([row], dtype=np.int64)
    return {"input_ids": ids, "attention_mask": np.ones_like(ids)}


# The operators that hold the graph's weights: on the GPU, every one must run on WebGPU.
WEIGHT_OPS = ("MatMul", "MatMulNBits")


def placement_of(events):
    """Per provider, the operators onnxruntime's profiler saw it run, counted: its "Node" events
    whose name ends in "_kernel_time", by their `provider` and `op_name`."""
    by = {}
    for event in events:
        args = event.get("args") or {}
        if event.get("cat") != "Node" or not str(event.get("name", "")).endswith("_kernel_time"):
            continue
        ops = by.setdefault(str(args.get("provider")), {})
        op = str(args.get("op_name"))
        ops[op] = ops.get(op, 0) + 1
    return {k: dict(sorted(v.items())) for k, v in sorted(by.items())}


def off_gpu(placed):
    """The weight operators `placed` shows on a provider other than WebGPU, by provider."""
    return {provider: {op: n for op, n in ops.items() if op in WEIGHT_OPS}
            for provider, ops in placed.items()
            if provider != "WebGpuExecutionProvider" and any(op in WEIGHT_OPS for op in ops)}


def placement_problem(placed, expected):
    """Why `placed` does not show every weight operator of the graph on WebGPU, or None:
    `expected` the graph's count of each (convert's audit), at least one; each seen that many
    times on WebGPU, and none on another provider."""
    if sum(expected.values()) < 1:
        return f"convert's audit counts no weight operators in the graph: {expected}"
    moved = off_gpu(placed)
    if moved:
        return f"the session ran weight operators elsewhere: {moved} (nodes by provider: {placed})"
    on = placed.get("WebGpuExecutionProvider", {})
    seen = {op: on.get(op, 0) for op in WEIGHT_OPS}
    if any(seen[op] != n for op, n in expected.items()):
        return (f"the profile shows {seen} weight operators on WebGPU, not the graph's {expected}"
                f" (nodes by provider: {placed})")
    return None


def past_limit(rows, limit):
    """The indices of the rows longer than `limit` tokens."""
    return [i for i, row in enumerate(rows) if len(row) > limit]


def placement(ort, spec, row):
    """Which provider ran each node: a session of its own with onnxruntime's profiler on, run
    once on `row` (`placement_of`)."""
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = spec["profile_prefix"]
    session = session_for(ort, spec, options)
    session.run([spec["output"]], feeds_of(row))
    path = Path(session.end_profiling())
    return placement_of(json.loads(path.read_text(encoding="utf-8")))

'''
    + RUNTIME_ENGINE_SOURCE
    + r"""

def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    report = Path(spec["report"])
    import onnxruntime as ort

    rows = json.loads(Path(spec["ids"]).read_text(encoding="utf-8"))
    # The file's contract (convert.json's max_input_tokens): a text past it is refused here,
    # before any session, never cut.
    if over := past_limit(rows, spec["max_input_tokens"]):
        report.write_text(json.dumps({"error": (
            f"{len(over)} texts are past the {spec['max_input_tokens']} tokens the file takes "
            f"(rows {over[:10]}); refused before the session")}), encoding="utf-8")
        return REFUSED_EXIT
    on_gpu = spec["backend"] == "gpu"
    started = time.time()
    session = session_for(ort, spec)
    providers = session.get_providers()
    if on_gpu and "WebGpuExecutionProvider" not in providers:
        report.write_text(json.dumps({"error": (
            f"the session was asked for WebGPU and lists {providers}")}), encoding="utf-8")
        return REFUSED_EXIT
    placed = None
    if on_gpu:
        placed = placement(ort, spec, rows[0])
        if (problem := placement_problem(placed, spec["weight_ops"])) is not None:
            report.write_text(json.dumps({"error": (
                f"the session was asked for WebGPU: {problem}")}), encoding="utf-8")
            return REFUSED_EXIT
    device = {"at_engine": device_report()} if on_gpu else {}
    out, times = [], []
    for row in rows:
        feeds = feeds_of(row)
        t1 = time.perf_counter()
        output = np.asarray(session.run([spec["output"]], feeds)[0])
        if output.shape != (1, spec["embedding_dim"]):
            report.write_text(json.dumps({"error": (
                f"text {len(out)} gave an output shaped {list(output.shape)}, not "
                f"[1, {spec['embedding_dim']}]: one text is one vector")}), encoding="utf-8")
            return REFUSED_EXIT
        vector = output[0]
        times.append(time.perf_counter() - t1)
        out.append(vector)
    if on_gpu:
        device["after_generation"] = device_report()
        # The providers once every text ran, not only before the first.
        after = session.get_providers()
        if "WebGpuExecutionProvider" not in after:
            report.write_text(json.dumps({"error": (
                f"the session was asked for WebGPU and lists {after} after the run")}),
                encoding="utf-8")
            return REFUSED_EXIT
    raw = np.array(out, dtype=np.float64)
    bad = unusable_rows(raw)
    if len(bad):
        report.write_text(json.dumps({"error": (
            f"{len(bad)} of {raw.shape[0]} vectors have a non-finite value or a zero "
            f"norm (rows {bad[:10].tolist()})")}), encoding="utf-8")
        return REFUSED_EXIT
    norms = np.linalg.norm(raw, axis=1)
    tol = spec["unit_tolerance"]
    if tol is not None and (worst := float(np.abs(norms - 1.0).max())) > tol:
        report.write_text(json.dumps({"error": (
            f"the graph's vectors are not unit length: a norm {worst:.6g} from 1, past "
            f"{tol}; the graph does not end in the model's normalisation")}), encoding="utf-8")
        return REFUSED_EXIT
    v = raw / norms[:, None]
    np.save(spec["out"], v.astype(np.float32))
    runtime = {}
    for dist in ("onnxruntime", "onnxruntime-ep-webgpu"):
        try:
            runtime[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    report.write_text(json.dumps({
        "rows": int(v.shape[0]),
        "dim": int(v.shape[1]),
        "seconds": round(time.time() - started, 1),
        "ms_median": round(1000 * statistics.median(times), 2) if times else None,
        "backend": "gpu" if on_gpu else "cpu",
        "providers": providers,
        "placement": placed,
        "threads": None if on_gpu else spec["threads"],
        "device": device,
        "runtime": runtime,
        "cpu": cpu_report(),
        "python": platform.python_version(),
    }), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
)

# Shared by both image scripts: the parent checks each picture's sha256 before
# they run, and each script reads the file once more, so it hashes the bytes it
# read and embeds those, never a second read of the path.
PICTURE_BYTES_SOURCE = r'''

def digests_problem(images, digests):
    """Why `digests` is not one sha256 per image, in order, or None."""
    if not isinstance(digests, list) or len(digests) != len(images):
        return (
            f"the spec gives {len(digests) if isinstance(digests, list) else digests!r} "
            f"sha256 for {len(images)} images"
        )
    return None


def picture_bytes(path, expected):
    """(the file's bytes, read once; why they are not the row's picture, or None)."""
    data = Path(path).read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != expected:
        return data, (
            f"{path} hashes to {found}, not the {expected} its row names; the picture changed "
            "after verify checked it"
        )
    return data, None
'''

IMAGE_REFERENCE_SCRIPT = (
    r'''
"""Embed images with an EmbeddingGemma 2 checkpoint tuned on images: transformers, float32,
on spec["device"] (`reference_device`).

Reads JSON {model, processor, images, image_sha256, image_text, vision_tokens,
threads, out, report} from argv[1]. The model is loaded from `model` with its
vision tower and without its audio tower (audio_config None), and its processor
from `processor`: verify's private copy of the checkpoint's processor files,
hashed against what tune recorded, not the checkpoint directory. Each
picture's file is read once and its bytes hashed against the row's sha256
(`picture_bytes`); a mismatch is {"error": ...} and exit 3, and the picture is
decoded from those bytes. Each picture becomes
its vector by the source tune trains with (`image_input`, `masked_mean`): the
processor's own input for `image_text` and the picture at a budget of
`vision_tokens` soft tokens, its soft tokens scattered into the token
embeddings, the language model run over every token, the mean over every token,
then L2-normalised. Writes the vectors, float32, one row per image, to
spec["out"] (numpy.save) and JSON to spec["report"], with the soft tokens of each
row. A vector with a non-finite value or a zero norm is {"error": ...} and exit 3.
"""
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

REFUSED_EXIT = 3
# Pictures per language-model pass on an accelerator; the CPU takes one at a time.
REFERENCE_IMAGE_BATCH = 32


def reference_device(torch, given):
    """The device verify resolved (the probe, or LITETUNE_DEVICE); without an
    answer, CUDA if any, else the CPU. Float32 throughout: TF32 is turned off on
    CUDA, where torch would otherwise round matrix products to it."""
    device = given or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return device


def unusable_rows(np, v):
    """Indices of the rows with a non-finite value or a zero (or overflowing) norm."""
    with np.errstate(invalid="ignore", over="ignore"):
        norms = np.linalg.norm(v, axis=1)
    return np.flatnonzero(~np.isfinite(v).all(axis=1) | ~(np.isfinite(norms) & (norms > 0)))
'''
    + PICTURE_BYTES_SOURCE
    + IMAGE_INPUT_SOURCE
    + r"""

def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    report = Path(spec["report"])

    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoConfig, AutoModel, AutoProcessor

    strict_pillow(Image)
    torch.set_num_threads(spec["threads"])
    device = reference_device(torch, spec.get("device"))
    started = time.time()
    config = AutoConfig.from_pretrained(spec["model"])
    config.audio_config = None
    model = AutoModel.from_pretrained(spec["model"], config=config, dtype=torch.float32)
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(spec["processor"])
    images = json.loads(Path(spec["images"]).read_text(encoding="utf-8"))
    if (problem := digests_problem(images, spec["image_sha256"])) is not None:
        report.write_text(json.dumps({"error": problem}), encoding="utf-8")
        return REFUSED_EXIT
    rows, soft, tokens = [], [], []
    # On the CPU one picture at a time, as every earlier measurement ran; on an
    # accelerator `batch` pictures at once, padded and masked out of the mean.
    batch = 1 if device == "cpu" else REFERENCE_IMAGE_BATCH
    pending = []

    def flush():
        width = max(e.shape[1] for e in pending)
        embeds = torch.zeros(len(pending), width, pending[0].shape[2], device=device)
        mask = torch.zeros(len(pending), width, dtype=torch.long, device=device)
        for i, e in enumerate(pending):
            embeds[i, : e.shape[1]] = e[0]
            mask[i, : e.shape[1]] = 1
        state = model.language_model(
            inputs_embeds=embeds, attention_mask=mask, return_dict=True
        ).last_hidden_state
        rows.extend(masked_mean(state, mask).cpu().numpy().astype(np.float64))
        pending.clear()

    with torch.no_grad():
        for path, expected in zip(images, spec["image_sha256"]):
            data, problem = picture_bytes(path, expected)
            if problem is not None:
                report.write_text(json.dumps({"error": problem}), encoding="utf-8")
                return REFUSED_EXIT
            picture = picture_of(Image, ImageOps, data, False)
            embeds, n = image_input(
                torch, model, processor, picture, spec["image_text"], spec["vision_tokens"], device
            )
            pending.append(embeds)
            soft.append(n)
            tokens.append(int(embeds.shape[1]))
            if len(pending) == batch:
                flush()
        if pending:
            flush()
    raw = np.stack(rows) if rows else np.zeros((0, 0))
    bad = unusable_rows(np, raw)
    if len(bad):
        report.write_text(json.dumps({"error": (
            f"{len(bad)} of {raw.shape[0]} reference vectors have a non-finite value or a zero "
            f"norm (rows {bad[:10].tolist()})")}), encoding="utf-8")
        return REFUSED_EXIT
    v = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    np.save(spec["out"], v.astype(np.float32))
    report.write_text(json.dumps({
        "rows": int(v.shape[0]),
        "dim": int(v.shape[1]),
        "seconds": round(time.time() - started, 1),
        "device": device,
        "dtype": "float32",
        "threads": torch.get_num_threads(),
        "vision_tokens": spec["vision_tokens"],
        "processor": spec["processor"],
        # The image tokens the processor wrote for each row, in the rows' order,
        # and every token with the specials: what the budget made of each picture.
        "soft_tokens_per_row": soft,
        "soft_tokens": {"min": min(soft), "max": max(soft)} if soft else None,
        "tokens": {"min": min(tokens), "max": max(tokens)} if tokens else None,
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "pillow", "numpy")},
    }), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
)

IMAGE_ENGINE_SCRIPT = (
    r'''
"""Embed images with a .litertlm through LiteRT-LM's EmbeddingEngine.

Reads JSON {model, images, image_sha256, threads, vision_tokens, cache_dir,
max_input_length, out, report, backend} from argv[1]. The engine is built with a
CPU backend of spec["threads"] -- or, when spec["backend"] is "gpu", the GPU
backend the text engine script builds (`backend_for`), the kernel's GPU time
read around the work as that script reads it -- and the same requested vision
backend. On the CPU, litert-lm 0.18.0 sets a thread count for the main and audio
backends only, so none is passed that would not be applied to vision.
`vision_tokens_per_image` =
spec["vision_tokens"], its cache in spec["cache_dir"]. Each image's file is read
once and its bytes hashed against the row's sha256 (`picture_bytes`), and those
bytes are given (`litert_lm.Content.ImageBytes`; litert-lm 0.18.0's `ImageFile`
reads the file into the same bytes in Python) with the options the text engine
script sets. Writes the L2-normalised vectors, float32, one row per image, to
spec["out"] (numpy.save) and JSON to spec["report"]. A picture whose bytes are
not the row's, an image the engine refuses, or a vector with a non-finite value
or a zero norm, is {"error": ...} and exit 3.
"""
import hashlib
import importlib.metadata
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REFUSED_EXIT = 3


def unusable_rows(v):
    """Indices of the rows with a non-finite value or a zero (or overflowing) norm."""
    with np.errstate(invalid="ignore", over="ignore"):
        norms = np.linalg.norm(v, axis=1)
    return np.flatnonzero(~np.isfinite(v).all(axis=1) | ~(np.isfinite(norms) & (norms > 0)))
'''
    + PICTURE_BYTES_SOURCE
    + "\n"
    + RUNTIME_ENGINE_SOURCE
    + "\n"
    + VISION_BACKEND_SOURCE
    + r"""

def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    report = Path(spec["report"])
    import litert_lm

    images = json.loads(Path(spec["images"]).read_text(encoding="utf-8"))
    if (problem := digests_problem(images, spec["image_sha256"])) is not None:
        report.write_text(json.dumps({"error": problem}), encoding="utf-8")
        return REFUSED_EXIT
    settings = {
        "cache_dir": spec["cache_dir"],
        "max_input_length": spec["max_input_length"],
        "vision_tokens_per_image": spec["vision_tokens"],
        "normalize": True,
        "insert_special_tokens": True,
        "input_overflow_strategy": "ERROR",
    }
    started = time.time()
    out, times = [], []
    on_gpu = spec.get("backend", "cpu") == "gpu"
    backend = backend_for("gpu") if on_gpu else litert_lm.Backend.CPU(thread_count=spec["threads"])
    constraints = bundle_vision_constraints(spec["model"])
    try:
        vision_backend_name, vision_reason = choose_vision_backend(
            spec.get("backend", "cpu"), constraints
        )
    except ValueError as exc:
        report.write_text(
            json.dumps({"error": str(exc), "vision_backend_constraints": constraints}),
            encoding="utf-8",
        )
        return REFUSED_EXIT
    vision_backend = backend_for(vision_backend_name)
    device = {}
    with litert_lm.EmbeddingEngine(
        spec["model"],
        backend=backend,
        vision_backend=vision_backend,
        vision_tokens_per_image=spec["vision_tokens"],
        cache_dir=spec["cache_dir"],
        max_input_length=spec["max_input_length"],
    ) as engine:
        # As the text engine script reads it: the kernel's GPU time once the
        # engine exists and after the last image, with the engine still open.
        if on_gpu:
            device["at_engine"] = device_report()
            # The runtime has named its adapter by now, in this script's stderr
            # file; on a software one every vector would be the CPU's.
            software = software_adapter_in(spec.get("stderr"))
            if software is not None:
                report.write_text(json.dumps({"error": (
                    "stopped once the engine was built: LiteRT-LM selected a software "
                    "adapter, %s, which computes on the CPU" % software["name"])}),
                    encoding="utf-8")
                return REFUSED_EXIT
        options = litert_lm.EmbeddingOptions(
            normalize=True,
            insert_special_tokens=True,
            input_overflow_strategy=litert_lm.InputOverflowStrategy.ERROR,
        )
        for i, (path, expected) in enumerate(zip(images, spec["image_sha256"])):
            data, problem = picture_bytes(path, expected)
            if problem is not None:
                report.write_text(json.dumps({"error": problem}), encoding="utf-8")
                return REFUSED_EXIT
            t1 = time.perf_counter()
            try:
                answer = engine.compute_embedding(
                    litert_lm.Content.ImageBytes(data), options=options
                )
            except RuntimeError as exc:
                report.write_text(json.dumps({"error": (
                    f"the engine refused image {i} ({path}): {exc}")}), encoding="utf-8")
                return REFUSED_EXIT
            out.append(list(answer.embedding))
            times.append(time.perf_counter() - t1)
        if on_gpu:
            device["after_generation"] = device_report()
    raw = np.array(out, dtype=np.float64)
    bad = unusable_rows(raw)
    if len(bad):
        report.write_text(json.dumps({"error": (
            f"{len(bad)} of {raw.shape[0]} engine vectors have a non-finite value or a zero "
            f"norm (rows {bad[:10].tolist()})")}), encoding="utf-8")
        return REFUSED_EXIT
    v = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    np.save(spec["out"], v.astype(np.float32))
    runtime = {}
    for dist in ("litert-lm", "litert-lm-api"):
        try:
            runtime[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    report.write_text(json.dumps({
        "rows": int(v.shape[0]),
        "dim": int(v.shape[1]),
        "seconds": round(time.time() - started, 1),
        "ms_median": round(1000 * statistics.median(times), 2) if times else None,
        "backend": "gpu" if on_gpu else "cpu",
        # What litetune gave EmbeddingEngine, not a reading of where the vision
        # encoder ran: the runtime exposes no such reading.
        "vision_backend": vision_backend_name,
        "vision_backend_constraints": constraints,
        "vision_backend_reason": vision_reason,
        "threads": None if on_gpu else spec["threads"],
        # None: the runtime's default; the engine takes no count for it.
        "vision_threads": None,
        "device": device,
        "settings": settings,
        "runtime": runtime,
        "cpu": cpu_report(),
        "python": platform.python_version(),
    }), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
)

ENGINES_SCRIPT = r'''
"""Run the engine script once per file: side by side, or one after another.

Reads JSON {script, runs: [{name, spec, stderr}], parallel, stop_on, stop_s,
report} from argv[1]. Starts `python script spec` for each run, its stderr to
the run's file; side by side when `parallel`, else in order. A run named in
`stop_on` that exits non-zero stops the rest: a run still going is terminated
and one not yet started is not started, and both report returncode null. Any
other run's failure is only reported. A run stopped here, or still going when
this script ends for any reason, is terminated, given `stop_s` seconds, then
killed. Writes {runs: {name: {returncode, seconds}}, parallel} to
spec["report"] and exits 0; reading each run's own report is the caller's.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

POLL_S = 1.0


def start(script, run):
    err = open(run["stderr"], "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, script, run["spec"]], stdout=subprocess.DEVNULL, stderr=err
    )
    return proc, err, time.time()


def stop(proc, err, stop_s):
    """Terminate one run, wait `stop_s` seconds for it, then kill it."""
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=stop_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    finally:
        err.close()


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    runs = spec["runs"]
    stop_on = set(spec["stop_on"])
    results = {run["name"]: {"returncode": None, "seconds": None} for run in runs}
    waiting = list(runs)
    live = {}
    stopping = False
    try:
        while waiting or live:
            while waiting and not stopping and (spec["parallel"] or not live):
                run = waiting.pop(0)
                live[run["name"]] = start(spec["script"], run)
            if stopping:
                waiting.clear()
            for name in list(live):
                proc, err, began = live[name]
                code = proc.poll()
                if code is None:
                    continue
                err.close()
                del live[name]
                results[name] = {"returncode": code, "seconds": round(time.time() - began, 1)}
                if code != 0 and name in stop_on:
                    stopping = True
                    while live:
                        stop(*live.popitem()[1][:2], spec["stop_s"])
                    break
            if live:
                time.sleep(POLL_S)
    finally:
        while live:
            stop(*live.popitem()[1][:2], spec["stop_s"])
    Path(spec["report"]).write_text(
        json.dumps({"runs": results, "parallel": bool(spec["parallel"])}), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

# Its helpers above `main` use numpy alone (the linear layer is handed torch),
# so the tests run them in this process.
EVAL_SCRIPT = r'''
"""The deciders on each side's vectors, as the measurement computed them
(MEASUREMENTS.md, "EmbeddingGemma 2: many labels").

Reads JSON {vectors: {name: path}, train_labels, heldout_labels, n_labels, ks,
draws, decay, keep, pairs, report} from argv[1]. Each vectors file holds
the train rows, then the held-out rows. Writes to spec["report"]: per side the
accuracy of every decider, the k-shot decider's crossFit abstention (the
app's default calibration, fitted on the same k examples), and, per held-out
row, whether each centroid decider was right; and the per-row cosine between
each pair of sides on the held-out rows.
A side with too few or too many vectors, with a vector that has a
non-finite value or a zero norm, or with a label whose training vectors
cancel out (`centroids`), is {"error": ...} and exit 3.
"""
import json
import sys
from pathlib import Path

import numpy as np


def unusable_rows(v):
    """Indices of the rows with a non-finite value or a zero (or overflowing) norm."""
    with np.errstate(invalid="ignore", over="ignore"):
        norms = np.linalg.norm(v, axis=1)
    return np.flatnonzero(~np.isfinite(v).all(axis=1) | ~(np.isfinite(norms) & (norms > 0)))


def kshot_picks(ytr, n_labels, k, draw):
    """k training rows per label, drawn as eval_s5.py draws them: one generator
    seeded `draw` per label, without replacement."""
    return np.concatenate([
        np.random.default_rng(draw).choice(np.flatnonzero(ytr == c), k, replace=False)
        for c in range(n_labels)
    ])


def centroid_correct(xtr, ytr, xte, yte, n_labels):
    """Per held-out row, whether the nearest normalised label mean is its label. A label whose
    rows cancel out is refused as `centroids` refuses it: its NaN column would win every row."""
    c = centroids(xtr, ytr, n_labels)
    return (xte @ c.T).argmax(1) == yte


def linear_correct(torch, xtr, ytr, xte, yte, n_labels, decay):
    torch.manual_seed(0)
    X, Y = torch.tensor(xtr), torch.tensor(ytr)
    W = torch.zeros(X.shape[1], n_labels, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(n_labels, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=500, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W + b, Y) + decay * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (torch.tensor(xte) @ W + b).numpy().argmax(1) == yte


# The app's crossFit has five folds and takes no other number
# (decider_fit.dart crossFitSignal, `ranks[i] % 5`).
CROSSFIT_FOLDS = 5


class Uncalibrated(ValueError):
    """Why the crossFit threshold could not be fitted, where the app refuses too."""


def centroids(x, y, n_labels):
    """flutter_edge_ai's optionCentroids: each label's mean row, renormalised, in
    float64. Refused where the app throws: an option with no row, or rows that
    cancel out."""
    out = []
    for k in range(n_labels):
        rows = x[y == k]
        if not len(rows):
            raise Uncalibrated(f"option {k} has no input to take a centroid of")
        mean = rows.mean(0)
        norm = np.linalg.norm(mean)
        if not norm > 0:
            raise Uncalibrated(f"option {k}'s inputs cancel out; their centroid has no direction")
        out.append(mean / norm)
    return np.stack(out)


def unit_rows(x):
    """Each row renormalised in float64, as the app's unitRowInto does to every
    vector the engine returns."""
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def crossfit_threshold(x, y, n_labels, keep):
    """flutter_edge_ai's default calibration, EmbeddingDeciderCalibration.crossFit:
    input i of each option sits in fold i % 5, in the order the inputs are given;
    each held-out input's highest cosine to the float64 centroids of the other
    folds; the threshold is that signal, sorted ascending, at
    floor((1 - keep) * n + 1e-9) (decider_fit.dart crossFitSignal, keepThreshold).
    Refused, as the app refuses, when an option has fewer than two inputs."""
    for k in range(n_labels):
        if np.count_nonzero(y == k) < 2:
            raise Uncalibrated(f"option {k} has fewer than two inputs, which crossFit needs")
    ranks = np.empty(len(y), dtype=int)
    for k in range(n_labels):
        rows = np.flatnonzero(y == k)
        ranks[rows] = np.arange(len(rows))
    signal = np.empty(len(y))
    for f in range(CROSSFIT_FOLDS):
        held = np.flatnonzero(ranks % CROSSFIT_FOLDS == f)
        if not len(held):
            continue
        rest = ranks % CROSSFIT_FOLDS != f
        signal[held] = (x[held] @ centroids(x[rest], y[rest], n_labels).T).max(1)
    return keep_threshold(signal, keep)


def keep_threshold(signal, keep):
    """decider_fit.dart keepThreshold: the ascending signal at
    floor((1 - keep) * n + 1e-9); the 1e-9 because (1 - 0.9) * 10 is
    0.9999999999999998 in doubles, which would floor to 0 and keep every input."""
    ordered = np.sort(signal)
    return float(ordered[min(int(np.floor((1 - keep) * len(ordered) + 1e-9)), len(ordered) - 1)])


def abstention(xs, ys, xte, yte, n_labels, keep):
    """The k-shot decider with the crossFit threshold fitted on its own examples:
    (threshold, per held-out row whether it was answered, and whether right).

    As the app computes it: rows renormalised in float64, the threshold fitted
    against float64 centroids, and each request scored against the centroids
    the app stores, float32 (decider_fit.dart Float32List), answered when its
    highest cosine is not below the threshold (embedding_decider.dart _score,
    `similarity < limit` abstains)."""
    xs, xte = unit_rows(xs), unit_rows(xte)
    t = crossfit_threshold(xs, ys, n_labels, keep)
    stored = centroids(xs, ys, n_labels).astype(np.float32).astype(np.float64)
    scores = xte @ stored.T
    return t, scores.max(1) >= t, scores.argmax(1) == yte


def summary(values):
    """mean, min and every draw; a draw with no value (None) is listed and left
    out of the mean and min, and `missing` says how many there were."""
    known = [float(x) for x in values if x is not None]
    out = {"mean": round(float(np.mean(known)), 4) if known else None,
           "min": round(min(known), 4) if known else None,
           "draws": [None if x is None else round(float(x), 4) for x in values]}
    if len(known) < len(values):
        out["missing"] = len(values) - len(known)
    return out


def crossfit_report(xtr, ytr, xte, yte, n_labels, k, draws, keep):
    """crossfit_k<k>: the abstention of each draw, or why it could not be fitted."""
    thresholds, coverage, answered_right, right_share = [], [], [], []
    for d in range(draws):
        idx = kshot_picks(ytr, n_labels, k, d)
        try:
            t, answered, right = abstention(xtr[idx], ytr[idx], xte, yte, n_labels, keep)
        except Uncalibrated as exc:
            return {"keep": keep, "folds": CROSSFIT_FOLDS, "error": f"draw {d}: {exc}"}
        thresholds.append(t)
        coverage.append(float(np.mean(answered)))
        # Undefined when nothing was answered: None, not a 0.0 that reads as
        # every answer wrong.
        answered_right.append(float(np.mean(right[answered])) if answered.any() else None)
        right_share.append(float(np.mean(answered & right)))
    return {
        "keep": keep,
        "folds": CROSSFIT_FOLDS,
        "threshold": [round(t, 6) for t in thresholds],
        "answered": summary(coverage),
        "right_when_answered": summary(answered_right),
        "answered_and_right": summary(right_share),
    }


def evaluate(v, ytr, yte, n_labels, ks, draws, linear=None, keep=None):
    """(accuracies, per-row correctness) of every decider on one side's vectors;
    with `keep`, also each k-shot decider's crossFit abstention, which does not
    touch the gated numbers."""
    ntr = len(ytr)
    xtr, xte = v[:ntr], v[ntr:]
    acc, correct = {}, {}
    hit = centroid_correct(xtr, ytr, xte, yte, n_labels)
    acc["centroid"] = round(float(np.mean(hit)), 4)
    correct["centroid"] = hit.astype(int).tolist()
    if linear is not None:
        acc["linear"] = round(float(np.mean(linear(xtr, ytr, xte, yte))), 4)
    for k in ks:
        hits = []
        for d in range(draws):
            idx = kshot_picks(ytr, n_labels, k, d)
            hits.append(centroid_correct(xtr[idx], ytr[idx], xte, yte, n_labels))
        acc[f"centroid_k{k}"] = summary([float(np.mean(h)) for h in hits])
        correct[f"centroid_k{k}"] = [h.astype(int).tolist() for h in hits]
        if keep is not None:
            acc[f"crossfit_k{k}"] = crossfit_report(xtr, ytr, xte, yte, n_labels, k, draws, keep)
    return acc, correct


def cosine_rows(a, b):
    cs = np.sum(a * b, 1)
    return {"mean": round(float(cs.mean()), 6), "min": round(float(cs.min()), 6),
            "rows": int(cs.shape[0])}


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    import torch

    ytr = np.array(spec["train_labels"])
    yte = np.array(spec["heldout_labels"])
    ntr, n = len(ytr), spec["n_labels"]
    vectors = {}
    for name, path in spec["vectors"].items():
        v = np.load(path).astype(np.float64)
        if v.shape[0] != ntr + len(yte):
            Path(spec["report"]).write_text(json.dumps({"error": (
                f"{name}: {v.shape[0]} vectors for {ntr + len(yte)} rows")}), encoding="utf-8")
            return 3
        bad = unusable_rows(v)
        if len(bad):
            Path(spec["report"]).write_text(json.dumps({"error": (
                f"{name}: {len(bad)} vectors have a non-finite value or a zero norm "
                f"(rows {bad[:10].tolist()})")}), encoding="utf-8")
            return 3
        vectors[name] = v
    out = {"accuracy": {}, "correct": {}, "cosine": {},
           "versions": {"numpy": np.__version__, "torch": torch.__version__}}

    def linear(xtr, ytr_, xte, yte_):
        return linear_correct(torch, xtr, ytr_, xte, yte_, n, spec["decay"])

    for name, v in vectors.items():
        try:
            out["accuracy"][name], out["correct"][name] = evaluate(
                v, ytr, yte, n, spec["ks"], spec["draws"], linear, spec["keep"])
        except Uncalibrated as exc:
            # A label whose rows cancel out has no centroid (`centroid_correct`).
            Path(spec["report"]).write_text(
                json.dumps({"error": f"{name}: {exc}"}), encoding="utf-8")
            return 3
    for a, b in spec["pairs"]:
        out["cosine"][f"{a}|{b}"] = cosine_rows(vectors[a][ntr:], vectors[b][ntr:])
    Path(spec["report"]).write_text(json.dumps(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


@dataclass
class ScriptRun:
    """One script's report, or why there is none."""

    report: dict[str, Any] = field(default_factory=dict)
    failure: str | None = None


def _tail(text: str | None, limit: int = 2000) -> str:
    return (text or "").strip()[-limit:]


# What a helper script litetune writes and runs by path must not be named: the
# script's directory is first on its sys.path, so `<name>.py` there is what
# `import <name>` finds. The standard modules, and the third-party packages the
# stage scripts import (tests/test_evaluate.py checks this list against the
# source's imports).
SHADOWABLE_MODULES = frozenset(sys.stdlib_module_names) | frozenset(
    {
        "bitsandbytes",
        "OpenGL", "PIL", "ai_edge_litert", "ai_edge_litert_sdk_intel",
        "ai_edge_litert_sdk_qualcomm", "ai_edge_quantizer", "diffusers",
        "flatbuffers", "google",
        "huggingface_hub", "jinja2", "litert_lm", "litert_lm_builder", "litert_quantizer",
        "litert_torch",
        "lerobot", "libero", "litetune", "mujoco", "num2words", "numpy", "onnx", "onnxruntime",
        "onnxruntime_ep_webgpu", "onnxruntime_genai", "onnxscript", "openvino",
        "packaging", "peft", "psutil", "pyarrow", "safetensors",
        "sentence_transformers", "tokenizers",
        "torch", "torchcodec",
        "transformers", "yaml",
    }
)  # fmt: skip


def run_script(
    env: envs.StageEnv,
    source: str,
    spec: dict[str, Any],
    work: Path,
    name: str,
    timeout: int,
    child_env: Mapping[str, str] | None = None,
) -> ScriptRun:
    """Write `source` and `spec` under `work`, run it in `env`, read back its report.

    `child_env` is added to the child's environment: the MPS memory policy."""
    if name in SHADOWABLE_MODULES:
        # The script's directory is first on its own sys.path, so it would be
        # what `import <name>` finds.
        raise ValueError(f"a script named {name}.py would shadow the module {name}")
    run = ScriptRun()
    script, spec_path, report = work / f"{name}.py", work / f"{name}.json", work / f"{name}.out"
    script.write_text(source, encoding="utf-8")
    spec_path.write_text(json.dumps({**spec, "report": str(report)}), encoding="utf-8")
    try:
        proc = env.run(["python", str(script), str(spec_path)], timeout=timeout, env=child_env)
    except subprocess.TimeoutExpired:
        run.failure = f"no result after {timeout} s (timeout)"
        return run
    except OSError as exc:
        run.failure = f"the script could not be started: {type(exc).__name__}: {exc}"
        return run
    return read_run(report, proc.returncode, proc.stderr)


def read_run(report: Path, returncode: int, stderr: str | None) -> ScriptRun:
    """One finished script's report, or why there is none."""
    run = ScriptRun()
    if report.is_file():
        try:
            run.report = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            run.failure = f"the script's report could not be read: {exc}"
            return run
    if returncode != 0:
        said = run.report.get("error") or _tail(stderr) or "no stderr"
        run.failure = f"the script exited {returncode}: {said}"
    elif not report.is_file():
        run.failure = "the script wrote no report" + (f": {_tail(stderr)}" if _tail(stderr) else "")
    return run


STOPPED = "the launcher reports no exit for this file: it was stopped or never started"

# The candidate's second run, on a host where an image run must show itself
# repeatable (`verify_embedding`).
REPEAT_SIDE = "candidate-repeat"


def repeat_problem(
    runs: Mapping[str, ScriptRun], work: Path, rows: int, not_repeatable: str = NOT_REPEATABLE
) -> str | None:
    """Why the candidate's second run does not show the first repeatable, or `None`.

    Repeatable is bit for bit: the two vector files `numpy.save` wrote are the
    same bytes, which they are when the arrays are equal in shape, type and
    every value. `not_repeatable` supplies the failure text when they differ;
    callers use the default `NOT_REPEATABLE`.
    """
    run = runs.get(REPEAT_SIDE, ScriptRun(failure=STOPPED))
    if run.failure is not None:
        return (
            "the candidate's second run, which shows the first one repeatable, failed: "
            f"{run.failure}"
        )
    first, second = work / "candidate.npy", work / f"{REPEAT_SIDE}.npy"
    if run.report.get("rows") != rows or not second.is_file():
        return (
            f"the candidate's second run reports {run.report.get('rows')} vectors for {rows} "
            f"images{'' if second.is_file() else ' and wrote none'}"
        )
    if first.read_bytes() != second.read_bytes():
        return not_repeatable.format(differ=f"{first.name} and {second.name} differ")
    return None


def usable_cpus() -> int | None:
    """The CPUs this process may use: `os.process_cpu_count` where it exists
    (3.13+), else the affinity mask's size where there is one, else
    `os.cpu_count`. `None` when none of them can say."""
    counter = getattr(os, "process_cpu_count", None)
    if counter is not None:
        return counter()
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        return len(affinity(0))
    return os.cpu_count()


def side_by_side(files: Sequence[Path], threads: int, cpus: int | None) -> bool:
    """Whether the engine files can be embedded at once: two of them, and the CPUs for both.

    Each run has its own XNNPack cache directory (`run_engines`), so two runs
    never write one cache path -- the hazard measured as "could not verify
    buffer list mapping" in an earlier measurement
    (MEASUREMENTS.md, "EmbeddingGemma 2: the graft"). A machine
    without `threads` CPUs per file would have the runs compete, and each
    file's time per text is reported.
    """
    if len(files) < 2:
        return False
    return (cpus or 1) >= threads * len(files)


def _threads_text(threads: int | None) -> str:
    """ "1 thread", "4 threads"."""
    return f"{threads} thread" + ("" if threads == 1 else "s")


def run_engines(
    env: envs.StageEnv,
    sides: Sequence[tuple[str, Path]],
    common: dict[str, Any],
    work: Path,
    parallel: bool,
    timeout: int,
    backend: str = "cpu",
    script_source: str = ENGINE_SCRIPT,
    max_input_length: int = MAX_INPUT_TOKENS,
) -> tuple[dict[str, ScriptRun], str | None]:
    """Embed each (name, file) with `script_source` (`ENGINE_SCRIPT`, or
    `IMAGE_ENGINE_SCRIPT` for images) on `backend` through one `ENGINES_SCRIPT` child.

    Each side's engine gets its own cache directory, `work/cache-<name>`,
    created here, so no cache is written beside the file and no two runs share
    one. Only a failure of a side in `STOP_ON` stops the others.

    Returns each side's run and, when the launcher itself gave no result, why.
    A side the launcher stopped or never started has the failure `STOPPED`.
    """
    script = work / "engine.py"
    script.write_text(script_source, encoding="utf-8")
    runs, reports = [], {}
    for name, model in sides:
        spec_path, report = work / f"{name}.json", work / f"{name}.out"
        cache = work / f"cache-{name}"
        cache.mkdir()
        spec_path.write_text(
            json.dumps(
                {
                    **common,
                    "backend": backend,
                    "model": str(model),
                    "cache_dir": str(cache),
                    "max_input_length": max_input_length,
                    "out": str(work / f"{name}.npy"),
                    "report": str(report),
                    # Where the launcher sends this side's stderr, which the
                    # script reads for the adapter the runtime selected.
                    "stderr": str(work / f"{name}.err"),
                }
            ),
            encoding="utf-8",
        )
        runs.append({"name": name, "spec": str(spec_path), "stderr": str(work / f"{name}.err")})
        reports[name] = report
    launched = run_script(
        env,
        ENGINES_SCRIPT,
        {
            "script": str(script),
            "runs": runs,
            "parallel": parallel,
            "stop_on": [name for name in (*STOP_ON, REPEAT_SIDE) if name in reports],
            "stop_s": STOP_TIMEOUT_S,
        },
        work,
        "engines",
        timeout,
    )
    if launched.failure is not None:
        return {}, launched.failure
    out: dict[str, ScriptRun] = {}
    for name, _ in sides:
        entry = _mapping(_mapping(launched.report.get("runs")).get(name))
        code = entry.get("returncode")
        if not isinstance(code, int):
            out[name] = ScriptRun(failure=STOPPED)
            continue
        err = work / f"{name}.err"
        stderr = err.read_text(encoding="utf-8", errors="replace") if err.is_file() else None
        out[name] = read_run(reports[name], code, stderr)
        if backend == "gpu":
            # The adapter the runtime named on this side's stderr, which its
            # script cannot read (`evaluate.with_adapters`). A side that failed
            # on a software adapter says so first: the failure is that
            # adapter's (Gemma 4 E2B ran out of llvmpipe's buffer size).
            with_adapters(out[name].report.get("device"), stderr)
            software = software_adapter(adapters_of(stderr))
            if software is not None and out[name].failure is not None:
                out[name].failure = (
                    f"{software_adapter_refusal(software)}; the run then failed: "
                    f"{out[name].failure}"
                )
    return out, None


# ---------------------------------------------------------------------------
# The arithmetic the host does: pairing, and the gate
# ---------------------------------------------------------------------------


def _bools(values: Sequence[Any]) -> list[bool]:
    return [bool(x) for x in values]


def kshot_costs(correct: dict[str, Any], a: str, b: str, k: int) -> list[Difference]:
    """`a` minus `b` on the k-shot centroid decider, one paired difference per draw."""
    left, right = correct[a][f"centroid_k{k}"], correct[b][f"centroid_k{k}"]
    if len(left) != len(right) or not left:
        raise ValueError(f"{a} has {len(left)} draws of the {k}-shot decider, {b} {len(right)}")
    return [paired_difference(_bools(x), _bools(y)) for x, y in zip(left, right, strict=True)]


def centroid_cost(correct: dict[str, Any], a: str, b: str) -> Difference:
    """`a` minus `b` on the centroid of every training row, paired on the held-out rows."""
    return paired_difference(_bools(correct[a]["centroid"]), _bools(correct[b]["centroid"]))


def gate(costs: Sequence[Difference], threshold: float) -> tuple[str, Check]:
    """`verify._gate`'s reading of an interval against a threshold, over every draw.

    Failed when any draw's interval lies entirely above the threshold; passed
    when every draw's lies at or under it; inconclusive otherwise. Returns a
    `verify.Status` value and the check.
    """
    if not costs:
        raise ValueError("no draws to gate")
    observed = {
        "threshold": threshold,
        "draws": [
            {"value": d.value, "ci95": d.ci95, "low": d.lower, "high": d.upper} for d in costs
        ],
    }
    shown = ", ".join(f"{d.value:+.4f} [{d.lower:+.4f}, {d.upper:+.4f}]" for d in costs)
    above = [i for i, d in enumerate(costs) if d.lower > threshold]
    if above:
        return "failed_gate", Check.failed(
            GATE_CHECK,
            f"the conversion cost on the {GATED_K}-shot centroid decider lies entirely above "
            f"{threshold:.4f} in draw(s) {above} ({shown})",
            observed=observed,
        )
    if all(d.upper <= threshold for d in costs):
        return "passed", Check.passed(
            GATE_CHECK,
            f"the conversion cost on the {GATED_K}-shot centroid decider is within "
            f"{threshold:.4f} in every draw ({shown})",
            observed=observed,
        )
    rows = min(d.n_a for d in costs)
    need = rows_to_resolve(threshold)
    short = (
        f": with no row on which the two sides disagree the interval still reaches "
        f"z²/(n + z²), so a gate of {threshold:.4f} needs at least {need} held-out rows to "
        f"pass a file that costs nothing, and this split has {rows}"
        if need is not None and rows < need
        else (
            f": no finite number of agreeing held-out rows passes a gate of {threshold:.1e}; only "
            "a file measurably better than the fine-tune can"
            # NaN passes no gate at all, better file or not (`spec` lets one through).
            if need is None and not math.isnan(threshold)
            else ""
        )
    )
    return "inconclusive", Check.unchecked(
        GATE_CHECK,
        f"at least one draw's interval straddles the threshold {threshold:.4f} ({shown}); these "
        f"rows cannot resolve the gate{short}",
        observed=observed,
    )


def resolved_costs(k_costs: Sequence[Difference], all_cost: Difference) -> list[str]:
    """The resolved conversion costs (`metrics.resolved_cost_limitation`): the centroid of every
    training row, and of the k-shot draws the worst one resolved, with how many were."""
    said = []
    worse = [i for i, d in enumerate(k_costs) if d.resolved and d.value > 0]
    if worse:
        worst = max(worse, key=lambda i: k_costs[i].value)
        said.append(
            resolved_cost_limitation(
                k_costs[worst],
                candidate="the candidate",
                metric=f"{GATED_K}-shot centroid accuracy",
                where=f" in draw {worst}, {len(worse)} of {len(k_costs)} draws resolved worse",
            )
        )
    said.append(
        resolved_cost_limitation(
            all_cost, candidate="the candidate", metric="centroid accuracy (every training row)"
        )
    )
    return [text for text in said if text is not None]


def mean_value(costs: Sequence[Difference]) -> float:
    return sum(d.value for d in costs) / len(costs)


def labels_short_of(
    train: Sequence[LabelledText | LabelledImage], labels: Sequence[str], k: int
) -> list[str]:
    """The labels with fewer than `k` training rows: a k-shot draw cannot be made for them."""
    counts = dict.fromkeys(labels, 0)
    for row in train:
        counts[row.label] = counts.get(row.label, 0) + 1
    return [label for label in labels if counts[label] < k]


def truncated(run: ScriptRun, texts: int) -> str | None:
    """Why the reference cannot stand for the engine on these texts, when its report says so.

    `REFERENCE_SCRIPT` counts the texts whose tokens, with the prompt and the
    tokenizer's specials, exceed the checkpoint's `max_seq_length`, as
    `prepare.measure_embedded_lengths` counts them: sentence-transformers cuts
    those, the engine (`MAX_INPUT_TOKENS`) does not, so the two sides would embed
    different texts. A run that failed is left to its own check.
    """
    if run.failure is not None:
        return None
    tokens = _mapping(run.report.get("tokens"))
    over = tokens.get("over_max_seq_length")
    if not isinstance(over, int) or isinstance(over, bool):
        return "the reference script reports no token counts, so truncation cannot be ruled out"
    if over:
        return (
            f"{over} of {texts} texts exceed the reference's max_seq_length of "
            f"{run.report.get('max_seq_length')} tokens with the prompt (longest "
            f"{tokens.get('max')}); sentence-transformers cuts them and the engine does not, so "
            "the two sides would embed different texts. `litetune prepare --tokenizer` measures "
            "this before training"
        )
    return None


@dataclass(frozen=True)
class ConvertFacts:
    """What `convert.json` records about the file it wrote: `None` where it records nothing."""

    weights: str | None
    # `storage.hash_file` of the tuned checkpoint's model.safetensors.
    checkpoint_sha256: str | None
    decision_sha256: str | None
    decision_sha256s: tuple[str, ...] = ()
    # "text" or "image"; "text" for a report written before image checkpoints.
    modality: str = "text"
    # An image report's vision tokens per image; `None` where it records none.
    vision_tokens: int | None = None
    # "litertlm", or "onnx" for an exported family's ONNX file (`embedding_encoder`).
    format: str = "litertlm"
    # An exported family's report: the bare sha256 of every file convert wrote into the folder,
    # by name (`onnx_convert.folder_digests`); empty for any other report.
    files: Mapping[str, str] = field(default_factory=dict)
    # An exported family's report: the input length it records the file takes, and an ONNX
    # file's weight operators (`WEIGHT_OPS`) counted from its graph by convert's audit.
    max_input_tokens: int | None = None
    weight_ops: Mapping[str, int] = field(default_factory=dict)


def convert_facts(model: Path) -> tuple[ConvertFacts | None, str]:
    """What `convert` recorded for `model`, and where that came from (or why nothing).

    Read from `convert.json` beside the file, and only when that report names
    this file's sha256: `graft.sha256` for a text checkpoint's, `splice.sha256`
    for an image checkpoint's, whose `graft` is the text file it spliced from.
    """
    report_path = Path(model).parent / REPORT_NAME
    if not report_path.is_file():
        return None, f"no {REPORT_NAME} beside {model}"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("could not read %s: %s", report_path, exc)
        return None, f"{report_path} could not be read: {exc}"
    if not isinstance(report, dict):
        return None, f"{report_path} is not a JSON object"
    graft = report.get("graft")
    npu = report.get("npu")
    written: Any
    fmt = "litertlm"
    if (
        report.get("schema") == EMBEDDING_CONVERT_SCHEMA
        and report.get("kind") == EXPORT_KIND
        and isinstance(report.get("file"), dict)
    ):
        # An exported family's report (`embedding_encoder`): the precision is its weight mode,
        # the file's sha256 under `file`.
        graft = {"weights": report.get("precision")}
        written = report["file"]
        modality = report.get("modality", "text")
        recorded = report.get("format")
        fmt = recorded if isinstance(recorded, str) and recorded in ("onnx", "litertlm") else ""
        if modality != "text" or not fmt:
            return None, (
                f"{report_path} records the format {report.get('format')!r} and the modality "
                f"{modality!r}"
            )
    elif (
        report.get("schema") == EMBEDDING_CONVERT_SCHEMA
        and report.get("kind") == "npu"
        and isinstance(npu, dict)
    ):
        # `convert litertlm --npu`'s report beside the NPU file: the weights at the top, the
        # checkpoint as the CPU report's, the file's bare sha256 under `npu`.
        graft = {"weights": report.get("weights")}
        written = {"sha256": f"sha256:{npu.get('sha256')}"}
        modality = report.get("modality", "text")
        if modality not in ("text", "image"):
            return None, f"{report_path} records the modality {modality!r}"
    elif report.get("schema") != EMBEDDING_CONVERT_SCHEMA or not isinstance(graft, dict):
        return None, f"{report_path} is not an embedding convert report with a graft"
    else:
        modality = report.get("modality", "text")
        if modality == "image":
            written = report.get("splice")
            if not isinstance(written, dict):
                return None, f"{report_path} is an image convert report without a splice"
        elif modality == "text":
            written = graft
        else:
            return None, f"{report_path} records the modality {modality!r}"
    if written.get("sha256") != hash_file(model):
        return None, f"{report_path} describes another file than {model}"
    checkpoint = _mapping(report.get("checkpoint"))
    raw_tasks = checkpoint.get("tasks")
    task_digests = (
        tuple(
            task["decision_sha256"]
            for task in raw_tasks
            if isinstance(task, dict) and isinstance(task.get("decision_sha256"), str)
        )
        if isinstance(raw_tasks, list)
        else ()
    )

    def text(value: object) -> str | None:
        return value if isinstance(value, str) else None

    def whole(value: object) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    ops = _mapping(_mapping(report.get("audit")).get("ops"))
    weight_ops = {op: n for op in WEIGHT_OPS if (n := whole(ops.get(op))) is not None}
    tokens = report.get("vision_tokens")
    files = {
        name: entry["sha256"]
        for name, entry in _mapping(report.get("files")).items()
        if isinstance(entry, dict) and isinstance(entry.get("sha256"), str)
    }

    return (
        ConvertFacts(
            weights=text(graft.get("weights")),
            checkpoint_sha256=text(checkpoint.get("sha256")),
            decision_sha256=text(checkpoint.get("decision_sha256")),
            decision_sha256s=task_digests,
            modality=modality,
            vision_tokens=(
                tokens if isinstance(tokens, int) and not isinstance(tokens, bool) else None
            ),
            format=fmt,
            files=files if report.get("kind") == EXPORT_KIND else {},
            max_input_tokens=whole(report.get("max_input_tokens")),
            weight_ops=weight_ops if report.get("kind") == EXPORT_KIND else {},
        ),
        str(report_path),
    )


def files_problem(model: Path, facts: ConvertFacts, source: str) -> str | None:
    """Why the files beside an exported family's `model` are not the ones its report names, or
    None: each file the report lists, with that sha256, and an ONNX folder's tokenizer.json
    among them -- the ids the graph is given come from it."""
    folder = Path(model).parent
    if facts.format == "onnx" and "tokenizer.json" not in facts.files:
        return f"{source} records no sha256 of the tokenizer.json beside {model}"
    for name, sha in sorted(facts.files.items()):
        path = folder / name
        if not path.is_file():
            return f"{source} lists {name}, and there is no {path}"
        if hash_file(path) != f"sha256:{sha}":
            return f"{path} is not the {name} {source} records (sha256 {sha}): it was changed"
    return None


def npu_target_of(model: Path) -> str | None:
    """The SoC `model` was compiled for, when the report beside it is `convert litertlm --npu`'s
    and names this file's sha256; else None."""
    bound = npu_binding_of(model)
    return bound[0] if bound is not None else None


def npu_binding_of(model: Path) -> tuple[str, str] | None:
    """The SoC `model` was compiled for and the bare sha256 `convert litertlm --npu`'s report beside
    it binds, when that report names this file's sha256; else None."""
    report_path = Path(model).parent / REPORT_NAME
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(report, dict) or report.get("schema") != EMBEDDING_CONVERT_SCHEMA:
        return None
    npu = report.get("npu")
    if report.get("kind") != "npu" or not isinstance(npu, dict):
        return None
    sha = npu.get("sha256")
    if not isinstance(sha, str) or f"sha256:{sha}" != hash_file(model):
        return None
    soc = npu.get("soc")
    return (soc, sha) if isinstance(soc, str) else None


def weights_of(model: Path) -> tuple[str | None, str]:
    """The weight mode `convert` recorded for `model`, and where that came from."""
    facts, source = convert_facts(model)
    return (facts.weights if facts is not None else None), source


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


@dataclass
class _State:
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="verify:embedding"))
    limitations: list[str] = field(default_factory=list)

    def add(self, check: Check, events: EventStream) -> Check:
        self.checks.add(check)
        events.check(check)
        return check

    def limitation(self, text: str) -> None:
        if text not in self.limitations:
            self.limitations.append(text)


def _record_problem(record: EmbeddingRecord) -> str | None:
    family = family_of(record.base_model)
    if family is not None and family.exported:
        return _exported_record_problem(record, family)
    if (record.base_model, record.base_model_revision) != (EMBEDDING_MODEL, EMBEDDING_REVISION):
        return (
            f"the checkpoint records {record.base_model} at {record.base_model_revision}, not "
            f"{EMBEDDING_MODEL} at {EMBEDDING_REVISION}"
        )
    if record.is_image:
        # An image is embedded alone, with no task prompt: the prompt name is
        # not read on either side.
        if record.prefix != IMAGE_PREFIX:
            return (
                f"the checkpoint was tuned on images with the prefix {record.prefix!r}; an image "
                f"checkpoint is embedded with {IMAGE_PREFIX!r}, the image alone"
            )
        return None
    if record.prompt_name != PROMPT_NAME or record.prefix != DECIDER_PREFIX:
        return (
            f"the checkpoint was trained with prompt {record.prompt_name!r} = {record.prefix!r}, "
            f"not {PROMPT_NAME!r} = {DECIDER_PREFIX!r}, the decider's prefix"
        )
    return None


def _exported_record_problem(record: EmbeddingRecord, family: EmbeddingFamily) -> str | None:
    """`_record_problem` for a family `convert` exports (`embedding_models.EXPORT`)."""
    if record.base_model_revision != family.revision:
        return (
            f"the checkpoint records {family.model} at {record.base_model_revision}, not "
            f"{family.model} at {family.revision}"
        )
    if record.modality not in family.modalities:
        return f"the checkpoint records modality {record.modality!r}; {family.model} takes text"
    if record.prompt_name != family.prompt_name or record.prefix != DECIDER_PREFIX:
        return (
            f"the checkpoint was trained with prompt {record.prompt_name!r} = {record.prefix!r}, "
            f"not {family.prompt_name!r} = {DECIDER_PREFIX!r}, the decider's prefix"
        )
    return None


def _read_states(path: Path, decision: Decision, what: str) -> list[LabelledText]:
    if not Path(path).is_file():
        raise EmbeddingTuneError(f"the {what} split {path} does not exist")
    try:
        rows = read_rows(Path(path))
    except PrepareError as exc:
        raise EmbeddingTuneError(str(exc)) from exc
    refuse_audio_rows(Path(path), what)
    refuse_video_rows(Path(path), what)
    states = states_of(rows, decision, Path(path))
    if not states:
        raise EmbeddingTuneError(f"the {what} split {path} has no rows")
    return states


def _split_objects(path: Path, what: str) -> tuple[list[tuple[int, dict[str, Any]]], bool]:
    """The split's rows and whether they are image rows (`prepare.rows_are_images`).

    A row that gives both an image and a prompt is refused with `prepare`'s
    reason (`prepare.refuse_image_and_prompt`) rather than read as a text row.
    """
    if not Path(path).is_file():
        raise EmbeddingTuneError(f"the {what} split {path} does not exist")
    try:
        objects = read_objects(Path(path), images=True)
        refuse_image_and_prompt(Path(path), objects)
        return objects, rows_are_images(Path(path), objects)
    except PrepareError as exc:
        raise EmbeddingTuneError(str(exc)) from exc


def split_modality_problem(path: Path, images: bool, what: str) -> str | None:
    """Why the split at `path` is not of the checkpoint's modality, or `None`."""
    _, are_images = _split_objects(path, what)
    if are_images == images:
        return None
    if images:
        return (
            f"the {what} split {path} holds text rows and the reference was tuned on images; "
            "verify it on the image split prepare wrote for it"
        )
    return (
        f"the {what} split {path} holds image rows and the reference was tuned on text; "
        "verify it on the text split prepare wrote for it"
    )


def processor_problem(reference: Path, recorded: Mapping[str, str]) -> str | None:
    """Why the reference has no processor of its own to prepare the pictures with, or `None`.

    No other processor stands in for a missing one, and none whose files are
    not the ones `tune` recorded (`recorded`, `EmbeddingRecord.processor_sha256`):
    the pictures would be prepared otherwise than the checkpoint was tuned on,
    and nothing would say so.
    """
    missing = [name for name in PROCESSOR_FILES if not (Path(reference) / name).is_file()]
    if missing:
        return NO_PROCESSOR.format(
            reference=reference, missing=", ".join(missing), files=", ".join(PROCESSOR_FILES)
        )
    found = processor_digests(Path(reference))
    changed = [name for name in PROCESSOR_FILES if found[name] != recorded.get(name)]
    if changed:
        return PROCESSOR_CHANGED.format(
            names=", ".join(changed),
            found=", ".join(found[name] for name in changed),
            recorded=", ".join(str(recorded.get(name)) for name in changed),
        )
    return None


def copy_processor(reference: Path, dest: Path) -> None:
    """Copy the reference's `PROCESSOR_FILES` into `dest`, a directory it creates.

    The reference script reads its processor from the copy, which only this run
    can write, so the files `processor_problem` hashes there are the ones the
    script reads, whatever happens to the reference directory meanwhile.
    """
    dest.mkdir()
    for name in PROCESSOR_FILES:
        shutil.copyfile(Path(reference) / name, dest / name)


@dataclass(frozen=True)
class SoftTokens:
    """The reference's soft tokens per picture held against the ones `tune` recorded."""

    compared: int
    unrecorded: int
    low: int | None
    high: int | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "compared": self.compared,
            "unrecorded": self.unrecorded,
            "min": self.low,
            "max": self.high,
        }


def compare_soft_tokens(
    recorded: Mapping[str, int], rows: Sequence[LabelledImage], reported: object
) -> SoftTokens | str:
    """The comparison, or why the reference's counts are not tune's.

    `reported` is the reference script's `soft_tokens_per_row`, one count per row
    of `rows` in order. A picture `tune` did not record is counted, not compared.
    """
    if (
        not isinstance(reported, list)
        or len(reported) != len(rows)
        or not all(isinstance(n, int) and not isinstance(n, bool) for n in reported)
    ):
        return (
            f"the reference reports soft tokens {str(reported)[:80]} for {len(rows)} pictures, "
            "not one count per picture"
        )
    compared: set[str] = set()
    unrecorded: set[str] = set()
    for row, count in zip(rows, reported, strict=True):
        tuned = recorded.get(row.sha256)
        if tuned is None:
            unrecorded.add(row.sha256)
        elif tuned != count:
            return (
                f"the reference made {count} soft tokens of {row.path} (sha256 {row.sha256}), "
                f"and tune recorded {tuned} for it: the picture was not prepared as it was tuned "
                "on, so the reference would not measure the checkpoint as trained"
            )
        else:
            compared.add(row.sha256)
    counts = [recorded[sha] for sha in compared]
    return SoftTokens(
        compared=len(compared),
        unrecorded=len(unrecorded),
        low=min(counts) if counts else None,
        high=max(counts) if counts else None,
    )


def verify_embedding(
    job: EmbeddingVerify, record: EmbeddingRecord, events: EventStream
) -> tuple[str, dict[str, Any]]:
    """Measure an embedding checkpoint and its file. Returns (status, manifest fields).

    The status is one of `verify.Status`'s values; `verify` wraps the fields in
    its manifest. Whatever is wrong with the request, the files, the rows or a
    script's run comes back as a failed check and a status, not as an exception.
    """
    state = _State()
    threshold = job.threshold
    images = record.is_image
    fields: dict[str, Any] = {
        "scorer": {"name": SCORER, "means": SCORER_MEANS_IMAGES if images else SCORER_MEANS},
        "gates": [],
    }

    def finish(status: str) -> tuple[str, dict[str, Any]]:
        fields["checks"] = state.checks.as_dict()
        fields["limitations"] = state.limitations
        return status, fields

    def refuse(name: str, detail: str, observed: Any = None) -> tuple[str, dict[str, Any]]:
        state.add(Check.failed(name, detail, observed=observed), events)
        return finish("failed_harness")

    # -- the request -------------------------------------------------------------
    if (problem := _record_problem(record)) is not None:
        return refuse(RECORD_CHECK, problem)
    family = family_of(record.base_model)
    assert family is not None  # `_record_problem` holds the record to a family
    exported = family.exported
    # An exported family's ONNX file (`embedding_encoder`) runs on onnxruntime, by what it is.
    onnx_file = Path(job.model).suffix == ".onnx"
    if job.reference_role != "float_twin":
        return refuse(
            RECORD_CHECK,
            f"--reference-role {job.reference_role}: an embedding checkpoint is measured against "
            "itself in float32, the role float_twin",
        )
    if job.limit is not None:
        return refuse(
            RECORD_CHECK,
            "--limit does not apply to an embedding checkpoint: every train and held-out row is "
            "embedded, because the decider is fitted on the training rows",
        )
    if job.backend not in ("cpu", "gpu", "npu"):
        return refuse(
            CANDIDATE_CHECK,
            f"--backend {job.backend}: the embedding path runs on LiteRT-LM's CPU or GPU backend, "
            "or on an NPU",
        )
    on_npu = job.backend == "npu"
    if onnx_file and not exported:
        return refuse(
            CANDIDATE_CHECK, ONNX_NOT_EXPORTED.format(model=job.model, base=record.base_model)
        )
    if exported and on_npu:
        return refuse(CANDIDATE_CHECK, EXPORTED_NO_NPU.format(model=family.model))
    if exported and (job.with_base or job.base_litertlm is not None):
        return refuse(BASE_CHECK, EXPORTED_NO_BASE.format(model=family.model))
    if onnx_file and not (Path(job.model).parent / "tokenizer.json").is_file():
        return refuse(CANDIDATE_CHECK, NO_TOKENIZER.format(model=job.model))
    if job.backend == "gpu" and not gpu_read_here():
        return refuse(
            CANDIDATE_CHECK, GPU_NOT_MEASURED_HERE.format(platform=sys.platform, model=family.model)
        )
    if job.not_applicable:
        return refuse(
            RECORD_CHECK,
            f"{', '.join(job.not_applicable)} do(es) not apply to an embedding checkpoint, which "
            "is measured by the centroid decider against its own float32 reference; refused "
            "rather than ignored",
        )
    if not 0.0 <= threshold < 1.0:
        return refuse(GATE_CHECK, f"--max-conversion-cost {threshold} is not in [0, 1)")
    multitask = bool(record.tasks)
    multitask_training_pictures = {
        digest for task in record.tasks for digest in task.train_pictures_sha256
    }
    multitask_training_groups = {
        group for task in record.tasks for group in (task.train_groups or ())
    }
    if record.tasks:
        decision_path = Path(job.heldout).parent / "decision.json"
        try:
            selected_decision, _ = read_questions(decision_path)
        except DecisionError as exc:
            return refuse(
                RECORD_CHECK,
                f"the multi-task reference selects a task from {decision_path}: {exc}",
            )
        digest = selected_decision.digest()
        matches = [task for task in record.tasks if task.decision_sha256 == digest]
        if not matches:
            return refuse(
                RECORD_CHECK,
                f"the decision beside --data hashes to {digest}, which matches none of the "
                f"{len(record.tasks)} tasks in the reference",
            )
        task = matches[0]
        record = replace(
            record,
            labels=task.labels,
            rows=task.rows,
            head_heldout_accuracy=task.head_heldout_accuracy,
            decision=task.decision,
            decision_sha256=task.decision_sha256,
            train_sha256=task.train_sha256,
            mirror=task.mirror,
            mirror_swap=task.mirror_swap,
            tasks=(),
        )
    try:
        decision = decision_from(record.decision, "the reference's litetune.json")
    except DecisionError as exc:
        return refuse(RECORD_CHECK, str(exc))
    if record.decision_sha256 != decision.digest():
        return refuse(
            RECORD_CHECK,
            f"the reference's litetune.json records a decision whose digest is not its own: "
            f"{record.decision_sha256} against {decision.digest()}",
        )
    if decision.type != "choice" or decision.none_option is not None:
        return refuse(
            RECORD_CHECK,
            "the embedding decider is measured for a choice question without a none_option; "
            f"this decision is a {decision.type} question"
            + (f" with none_option {decision.none_option!r}" if decision.none_option else ""),
        )
    labels = list(record.labels)
    if sorted(labels) != sorted(decision.ids):
        return refuse(
            RECORD_CHECK,
            f"the checkpoint's labels {labels[:6]} are not the decision's options",
        )
    if not Path(job.model).is_file():
        return refuse(CANDIDATE_CHECK, f"--model {job.model}: no such file")
    bound = npu_binding_of(job.model)
    soc = bound[0] if bound is not None else None
    # On a phone (a Qualcomm SoC) or on this machine (an Intel one), read from the report.
    on_phone = False
    if on_npu:
        if soc is None:
            return refuse(
                CANDIDATE_CHECK,
                f"--backend npu reads the SoC the file was compiled for from the {REPORT_NAME} "
                f"`convert litertlm --npu` writes beside it, naming its sha256; there is none for "
                f"{job.model}",
            )
        on_phone = soc not in npu_intel.INTEL_SOCS
        if not on_phone and (problem := npu_intel.host_problem()) is not None:
            return refuse(CANDIDATE_CHECK, f"--model {job.model} is compiled for {soc}: {problem}")
    elif soc is not None:
        return refuse(
            CANDIDATE_CHECK,
            f"--model {job.model} is compiled for "
            f"{'an Intel' if soc in npu_intel.INTEL_SOCS else 'a Qualcomm'} {soc} NPU (the "
            f"{REPORT_NAME} beside "
            "it says so and names its sha256); LiteRT-LM's CPU or GPU cannot run its "
            "DISPATCH_OP. Verify the int8 file it was compiled from"
            + (
                f", or this one with --backend npu on the Windows machine with a {soc} NPU"
                if soc in npu_intel.INTEL_SOCS
                else f", or this one with --backend npu and a phone with a {soc} that adb reaches"
            ),
        )
    facts, weights_source = convert_facts(job.model)
    weights = facts.weights if facts is not None else None
    if facts is None:
        state.limitation(NOT_TIED.format(reason=weights_source))
    else:
        if facts.format != ("onnx" if onnx_file else "litertlm"):
            return refuse(
                CANDIDATE_CHECK,
                f"{weights_source} records a {facts.format} file, and {job.model} is "
                f"{'an ONNX' if onnx_file else 'a .litertlm'} file by its name",
            )
        if exported and (problem := files_problem(job.model, facts, weights_source)) is not None:
            return refuse(CANDIDATE_CHECK, problem)
        if onnx_file and facts.max_input_tokens != family.max_input_tokens:
            return refuse(
                CANDIDATE_CHECK,
                ONNX_LIMIT_DIFFERS.format(
                    source=weights_source,
                    recorded=facts.max_input_tokens,
                    cap=family.max_input_tokens,
                    model=family.model,
                ),
            )
    onnx_weight_ops = dict(facts.weight_ops) if facts is not None else {}
    if onnx_file and job.backend == "gpu" and sum(onnx_weight_ops.values()) == 0:
        return refuse(CANDIDATE_CHECK, ONNX_NO_WEIGHT_OPS.format(source=weights_source))
    if facts is not None:
        if facts.modality != record.modality:
            return refuse(
                CANDIDATE_CHECK,
                f"{weights_source} says the file was converted from a checkpoint tuned on "
                f"{facts.modality}; the reference's litetune.json was tuned on {record.modality}",
            )
        if images and facts.vision_tokens != record.vision_tokens:
            return refuse(
                CANDIDATE_CHECK,
                f"{weights_source} records a budget of {facts.vision_tokens} vision tokens per "
                f"image; the reference was tuned at {record.vision_tokens}. The engine is given "
                "the reference's, so the file's record would not describe this measurement; "
                "convert the reference again",
            )
        if multitask and record.decision_sha256 not in facts.decision_sha256s:
            return refuse(
                RECORD_CHECK,
                f"{weights_source} does not list the selected task's decision "
                f"{record.decision_sha256} among the decisions converted from the checkpoint",
            )
        if (
            not multitask
            and facts.decision_sha256 is not None
            and facts.decision_sha256 != record.decision_sha256
        ):
            return refuse(
                RECORD_CHECK,
                f"{weights_source} says the file was converted from a checkpoint of decision "
                f"{facts.decision_sha256}; the reference's litetune.json records "
                f"{record.decision_sha256}",
            )
        safetensors = Path(job.reference) / "model.safetensors"
        if facts.checkpoint_sha256 is None:
            state.limitation(
                NOT_TIED.format(reason=f"{weights_source} records no checkpoint sha256")
            )
        elif not safetensors.is_file():
            state.limitation(NOT_TIED.format(reason=f"there is no {safetensors} to compare"))
        elif (found := hash_file(safetensors)) != facts.checkpoint_sha256:
            return refuse(
                RECORD_CHECK,
                f"{weights_source} says the file was grafted from a model.safetensors of "
                f"{facts.checkpoint_sha256}; {safetensors} is {found}: the file was not "
                "converted from this reference",
            )
        if not multitask and facts.decision_sha256 is None:
            state.limitation(NOT_TIED.format(reason=f"{weights_source} records no decision sha256"))
    state.add(
        Check.passed(
            RECORD_CHECK,
            f"{family.model} fine-tune, {len(labels)} options, prefix {record.prefix!r}",
        ),
        events,
    )
    # LiteRT-LM's CPU threads are held to what repeats (`devices.runtime_cpu_threads`);
    # onnxruntime's CPU provider takes --threads as given.
    engine_cpu = (
        devices.runtime_cpu_threads(job.threads) if job.backend == "cpu" and not onnx_file else None
    )
    engine_threads = (
        engine_cpu.used
        if engine_cpu
        else (job.threads if onnx_file and job.backend == "cpu" else None)
    )
    runtime_env = (
        (envs.ONNX_RUNTIME_WEBGPU if job.backend == "gpu" else envs.ONNX_RUNTIME)
        if onnx_file
        else job.runtime_env
    )
    fields["embedding"] = {
        "prefix": record.prefix,
        "prompt_name": record.prompt_name,
        "weights": weights,
        "weights_source": weights_source,
        # What convert.json says the file was grafted from; None when it says nothing.
        "checkpoint_sha256": facts.checkpoint_sha256 if facts is not None else None,
        "labels": labels,
        "decision_sha256": record.decision_sha256,
        "ks": list(KS),
        "draws": DRAWS,
        "gated_on": f"centroid_k{GATED_K}",
        # --threads as asked: the reference's torch threads, and what the engines
        # were asked for. `engine_threads` is what the LiteRT-LM CPU engines
        # used -- one on a CPU with SME2 (`devices.runtime_cpu_threads`) -- and
        # `None` on the GPU, which takes no thread count.
        "threads": job.threads,
        "engine_threads": engine_threads,
        "engine_threads_reason": engine_cpu.reason if engine_cpu else None,
        # "text" or "image"; an image checkpoint's vision tokens per image, which
        # the engine is given and the reference's processor uses (None for text).
        "modality": record.modality,
        "vision_tokens": record.vision_tokens,
    }
    # The engine takes no thread count for the CPU vision encoder, so a CPU
    # image run embeds one file at a time, and where one thread is what is
    # repeatable it embeds the candidate twice to see that it is. A GPU image
    # run always repeats the candidate: GPU evidence is process-wide and says
    # nothing about repeatability.
    on_gpu = job.backend == "gpu"
    vision_cpu = engine_cpu
    # On an NPU the runner embeds its first input twice before the run instead.
    repeat = (
        images
        and not on_npu
        and (on_gpu or (vision_cpu is not None and vision_cpu.reason is not None))
    )
    if images:
        try:
            problem = processor_problem(Path(job.reference), record.processor_sha256 or {})
        except OSError as exc:
            logger.exception("could not hash the reference's processor files")
            return refuse(
                REFERENCE_CHECK, f"the reference's processor files could not be read: {exc}"
            )
        if problem is not None:
            return refuse(REFERENCE_CHECK, problem)
        fields["embedding"] |= {
            "processor": str(job.reference),
            # Filled from the candidate report: what litetune gave its vision
            # tower, not a reading of where that tower ran.
            "vision_backend": None,
            "vision_threads": None,
            "candidate_repeated": repeat,
        }
    if weights is None:
        state.limitation(f"the weight mode of the file is not known: {weights_source}")

    # -- the rows ----------------------------------------------------------------
    train: Sequence[LabelledText | LabelledImage]
    heldout: Sequence[LabelledText | LabelledImage]
    try:
        for path, what in ((job.train_path, "training"), (job.heldout, "held-out")):
            if (problem := split_modality_problem(path, images, what)) is not None:
                return refuse(ROWS_CHECK, problem)
        if images:
            train_images = read_image_split(job.train_path, decision, "training")
            heldout_images = read_image_split(job.heldout, decision, "held-out")
            if both := pictures_in_both(train_images, heldout_images):
                return refuse(
                    ROWS_CHECK,
                    f"{len(both)} picture(s) are in both the training split {job.train_path} and "
                    f"the held-out split {job.heldout} (sha256 {', '.join(both[:3])}); the "
                    "decider would be scored on pictures it was fitted on. Split them with prepare",
                )
            if shared := groups_in_both(train_images, heldout_images):
                return refuse(
                    ROWS_CHECK,
                    f"{len(shared)} supplied group(s) are in both the training split "
                    f"{job.train_path} and the held-out split {job.heldout} "
                    f"({', '.join(map(repr, shared[:3]))}); the decider would be scored on rows "
                    "kept with the ones it was fitted on. Split them with prepare",
                )
            if multitask and (
                leaked := sorted(
                    {row.sha256 for row in heldout_images} & multitask_training_pictures
                )
            ):
                return refuse(
                    ROWS_CHECK,
                    f"{len(leaked)} held-out picture(s) of the selected task were training "
                    f"pictures of a task in the checkpoint (sha256 {', '.join(leaked[:3])})",
                )
            if multitask and (
                leaked_groups := sorted(
                    {row.group for row in heldout_images if row.group is not None}
                    & multitask_training_groups
                )
            ):
                return refuse(
                    ROWS_CHECK,
                    f"{len(leaked_groups)} held-out supplied group(s) of the selected task were "
                    f"training groups of a task in the checkpoint "
                    f"({', '.join(map(repr, leaked_groups[:3]))})",
                )
            train, heldout = train_images, heldout_images
        else:
            train = _read_states(job.train_path, decision, "training")
            heldout = _read_states(job.heldout, decision, "held-out")
    except EmbeddingTuneError as exc:
        return refuse(ROWS_CHECK, str(exc))
    short = labels_short_of(train, labels, max(KS))
    if short:
        return refuse(
            ROWS_CHECK,
            f"{len(short)} option(s) have fewer than {max(KS)} training rows "
            f"({', '.join(map(repr, short[:12]))}); the {max(KS)}-shot decider the gate reads "
            "cannot be drawn",
        )
    train_sha256, heldout_sha256 = hash_file(job.train_path), hash_file(job.heldout)
    if train_sha256 == heldout_sha256:
        return refuse(
            ROWS_CHECK,
            f"the training split {job.train_path} and the held-out split {job.heldout} are the "
            f"same content ({train_sha256}); the decider would be measured on its own examples",
        )
    texts = [row for row in train if isinstance(row, LabelledText)]
    held_texts = [row for row in heldout if isinstance(row, LabelledText)]
    if both := texts_in_both(texts, held_texts):
        return refuse(
            ROWS_CHECK,
            f"{len(both)} text(s) are in both the training split {job.train_path} and the "
            f"held-out split {job.heldout} (sha256 of the text, whitespace collapsed: "
            f"{', '.join(both[:3])}); the decider "
            "would be scored on states it was fitted on. Split them with prepare",
        )
    if record.train_sha256 is not None and record.train_sha256 != train_sha256:
        detail = (
            f"the training split here is {train_sha256}; the one tune read was "
            f"{record.train_sha256}"
        )
        if multitask:
            return refuse(ROWS_CHECK, detail)
        state.limitation(detail)
    index = {label: i for i, label in enumerate(labels)}
    fields["data"] = {
        "train": {"path": str(job.train_path), "rows": len(train), "sha256": train_sha256},
        "heldout": {"path": str(job.heldout), "rows": len(heldout), "sha256": heldout_sha256},
    }
    for what, rows in (("train", train), ("heldout", heldout)):
        trained = record.rows.get(what)
        if trained is not None and trained != len(rows):
            state.limitation(
                f"the {what} split here has {len(rows)} rows; the one tune recorded had {trained}"
            )
    noun = "images" if images else "states"
    state.add(
        Check.passed(ROWS_CHECK, f"{len(train)} training and {len(heldout)} held-out {noun}"),
        events,
    )

    # -- Google's file, when asked for ---------------------------------------------
    google: Path | None = None
    google_npu: npu_intel.GoogleIntelFile | None = None
    # On an NPU: Google's NPU file for the SoC, downloaded here.
    google_device: Path | None = None
    if on_npu and job.base_litertlm is not None:
        return refuse(
            BASE_CHECK,
            "--base-litertlm is Google's CPU file; with --backend npu, --with-base runs Google's "
            "NPU file for the SoC, downloaded here and held to its pinned sha256",
        )
    if on_npu and job.with_base:
        assert soc is not None
        google_for = npu_qualcomm.google_file if on_phone else npu_intel.google_file
        google_npu = google_for("image" if images else "text", soc)
        if google_npu is None:
            return refuse(
                BASE_CHECK,
                f"Google publishes no {soc} {'text-vision' if images else 'text'} file at the "
                "revision litetune pins; --with-base has nothing to run on this NPU",
            )
        if job.auto_provision:
            try:
                job.train_env.provision(events=events)
            except Exception as exc:  # noqa: BLE001 - a failed environment is a harness failure
                logger.exception("could not provision environment %r", job.train_env.name)
                return refuse(
                    REFERENCE_CHECK,
                    f"the {job.train_env.name} environment could not be provisioned: {exc}",
                )
        try:
            google_device = download(
                job.train_env,
                [HubFile(google_npu.repo, google_npu.filename, google_npu.revision)],
            )[0]
        except (DownloadFailed, RuntimeError, OSError) as exc:
            logger.exception("could not fetch Google's %s file", soc)
            return refuse(BASE_CHECK, f"Google's {soc} file could not be fetched: {exc}")
        found = hash_file(google_device)
        if found != f"sha256:{google_npu.sha256}":
            return refuse(
                BASE_CHECK,
                f"{google_device} is {found}, not Google's {google_npu.filename} "
                f"(sha256:{google_npu.sha256})",
            )
        state.add(
            Check.passed(
                BASE_CHECK,
                f"{google_npu.filename} of {google_npu.repo} at {google_npu.revision}, "
                f"{google_device}, held to sha256 {google_npu.sha256[:16]}…",
            ),
            events,
        )
    elif job.base_litertlm is not None or job.with_base:
        if job.base_litertlm is not None:
            google = Path(job.base_litertlm)
            if not google.is_file():
                return refuse(BASE_CHECK, f"--base-litertlm {google}: no such file")
        else:
            # In the reference's environment, which verify needs anyway and which
            # installs wherever verify runs: the download needs huggingface_hub only,
            # and the export environment's litert-converter has no Windows wheel. An
            # environment that cannot be installed is the reference's failure, named so.
            if job.auto_provision:
                try:
                    job.train_env.provision(events=events)
                except Exception as exc:  # noqa: BLE001 - a failed environment is a harness failure
                    logger.exception("could not provision environment %r", job.train_env.name)
                    return refuse(
                        REFERENCE_CHECK,
                        f"the {job.train_env.name} environment could not be provisioned: {exc}",
                    )
            try:
                hub_file = VISION_HUB_FILE if images else GOOGLE_HUB_FILE
                google = download(job.train_env, [hub_file])[0]
            except (DownloadFailed, RuntimeError, OSError) as exc:
                logger.exception("could not fetch Google's file")
                return refuse(BASE_CHECK, f"Google's file could not be fetched: {exc}")
        # An image checkpoint's file is Google's text-vision file with the tuned
        # text tower spliced in, so the file to compare is that one.
        check_file = check_vision_file if images else check_google_file
        if (problem := check_file(google)) is not None:
            return refuse(BASE_CHECK, problem)
        state.add(Check.passed(BASE_CHECK, f"{google}, Google's file by its sha256"), events)
    elif exported:
        state.limitation(NO_BASE_EXPORTED.format(model=family.model))
    else:
        state.limitation(NO_BASE)

    # -- the embeddings, one process per file ---------------------------------------
    # Each side embeds the train rows, then the held-out rows: the texts, or the
    # images' absolute paths.
    inputs = [
        str(row.path) if isinstance(row, LabelledImage) else row.text for row in (*train, *heldout)
    ]
    kind = "images" if images else "texts"
    per_row = IMAGE_ROW_TIMEOUT_S if images else ROW_TIMEOUT_S
    budget = STARTUP_TIMEOUT_S + per_row * len(inputs)
    with tempfile.TemporaryDirectory(prefix="litetune-embedding-") as tmp:
        work = Path(tmp)
        inputs_path = work / f"{kind}.json"
        inputs_path.write_text(json.dumps(inputs, ensure_ascii=False), encoding="utf-8")
        common: dict[str, Any] = {kind: str(inputs_path), "threads": job.threads}
        if images:
            common["vision_tokens"] = record.vision_tokens
            # Each script hashes the bytes it reads against these, in the inputs' order.
            common["image_sha256"] = [
                row.sha256 for row in (*train, *heldout) if isinstance(row, LabelledImage)
            ]
        else:
            common["prefix"] = record.prefix
        engine_sides: list[tuple[str, Path]] = [("candidate", Path(job.model))]
        if repeat:
            engine_sides.append((REPEAT_SIDE, Path(job.model)))
        if google is not None:
            engine_sides.append(("base", google))
        with_base = google is not None or google_npu is not None
        # One GPU engine at a time: two files on one GPU at once is not measured.
        # Nor two image files: their vision encoders take threads nobody set.
        parallel = (
            not images
            and engine_threads is not None
            and side_by_side([f for _, f in engine_sides], engine_threads, usable_cpus())
        )
        fields["embedding"]["engines_side_by_side"] = parallel

        for env, check_name in (
            (job.train_env, REFERENCE_CHECK),
            (runtime_env, CANDIDATE_CHECK),
        ):
            if not job.auto_provision or (on_npu and env is runtime_env):
                continue
            try:
                env.provision(events=events)
            except Exception as exc:  # noqa: BLE001 - a failed environment is a harness failure
                logger.exception("could not provision environment %r", env.name)
                return refuse(
                    check_name, f"the {env.name} environment could not be provisioned: {exc}"
                )

        vectors: dict[str, str] = {}
        harness: dict[str, Any] = {}

        def accept(name: str, check_name: str, run: ScriptRun) -> str | None:
            """Record one side's vectors; the failure, when they are not there."""
            out = work / f"{name}.npy"
            if run.failure is not None:
                return run.failure
            if run.report.get("rows") != len(inputs):
                return (
                    f"the script reports {run.report.get('rows')} vectors for {len(inputs)} {kind}"
                )
            if not out.is_file():
                return f"the script reports {len(inputs)} vectors but wrote no {out.name}"
            device = run.report.get("device")
            refused = adapter_refusal(_mapping(device).get("adapters"), finished=True)
            if name != "reference" and job.backend == "gpu" and refused is not None:
                return refused
            if name != "reference" and gpu_unused(job.backend, device):
                return (
                    "the GPU backend was asked for and the GPU reading "
                    f"({GPU_IDLE_READING}) shows this process did no GPU work: the vectors came "
                    "from somewhere else"
                )
            harness[name] = run.report
            vectors[name] = str(out)
            state.add(
                Check.passed(
                    check_name, f"{len(inputs)} vectors of {run.report.get('dim')} values"
                ),
                events,
            )
            return None

        # The reference's device as the decision reference's (`place_reference`):
        # the environment's own torch, or LITETUNE_DEVICE; on MPS with its memory
        # policy; the script asks torch itself when neither answers.
        from litetune.decision_verify import mps_ending, place_reference

        try:
            setting = devices.device_setting(os.environ)
        except devices.DeviceSettingError as exc:
            return refuse(REFERENCE_CHECK, str(exc))
        placed = place_reference(
            types.SimpleNamespace(train_env=job.train_env, device=setting), events
        )
        for text in placed.limitations:
            state.limitation(text)
        fields["embedding"]["reference_device_probe"] = placed.probe.as_dict()
        reference_device = None if placed.device == "auto" else placed.device
        events.note(f"embedding {len(inputs)} {kind}: reference", env=job.train_env.name)
        if images:
            # The check before the rows refuses early; this one ties the files
            # the script reads, a copy the reference directory cannot change.
            processor_dir = work / "processor"
            try:
                copy_processor(Path(job.reference), processor_dir)
                problem = processor_problem(processor_dir, record.processor_sha256 or {})
            except OSError as exc:
                logger.exception("could not copy the reference's processor files")
                return refuse(
                    REFERENCE_CHECK, f"the reference's processor files could not be copied: {exc}"
                )
            if problem is not None:
                return refuse(
                    REFERENCE_CHECK,
                    f"verify's copy of the processor files, taken after the first check: {problem}",
                )
            reference_spec: dict[str, Any] = {
                **common,
                "model": job.reference,
                "processor": str(processor_dir),
                "image_text": IMAGE_TOKEN_TEXT,
                "device": reference_device,
                "out": str(work / "reference.npy"),
            }
        else:
            reference_spec = {
                **common,
                "model": job.reference,
                "prompt_name": record.prompt_name,
                "batch_size": REFERENCE_BATCH,
                "device": reference_device,
                "out": str(work / "reference.npy"),
            }
            if exported:
                reference_spec["max_seq_length"] = family.max_input_tokens
            if onnx_file:
                reference_spec |= {
                    "candidate_tokenizer": str(Path(job.model).parent / "tokenizer.json"),
                    "ids_out": str(work / "candidate-ids.json"),
                }
        text_reference = ENCODER_REFERENCE_SCRIPT if exported else REFERENCE_SCRIPT
        reference_run = run_script(
            job.train_env,
            IMAGE_REFERENCE_SCRIPT if images else text_reference,
            reference_spec,
            work,
            "reference",
            budget,
            child_env=placed.memory.child_env if placed.memory is not None else None,
        )
        if placed.memory is not None and (ending := mps_ending(reference_run.failure)):
            # As the decision reference: a Mac short of memory for this model, or
            # a torch without an operation it needs, still gets a reference, on
            # the CPU and more slowly.
            advice = (
                devices.mps_oom_advice(placed.memory)
                if ending == "out of memory"
                else "torch's MPS backend could not run an operation the reference needs"
            )
            fields["embedding"]["reference_on_mps"] = {
                "failure": reference_run.failure,
                "ending": ending,
            }
            state.limitation(
                f"the float reference stopped on MPS ({ending}: {advice}) and was run again on "
                "the CPU"
            )
            events.note(f"the reference stopped on MPS ({ending}); running it on the CPU")
            reference_run = run_script(
                job.train_env,
                IMAGE_REFERENCE_SCRIPT if images else text_reference,
                {**reference_spec, "device": "cpu"},
                work,
                "reference",
                budget,
            )
        # An image has no tokens to cut: the processor's input is the image at
        # its budget of vision tokens on both sides; what that made of each
        # picture is held to what tune recorded instead.
        if not images and (problem := truncated(reference_run, len(inputs))) is not None:
            return refuse(REFERENCE_CHECK, problem)
        soft_tokens: SoftTokens | None = None
        if images and reference_run.failure is None:
            compared = compare_soft_tokens(
                record.soft_tokens or {},
                [row for row in (*train, *heldout) if isinstance(row, LabelledImage)],
                reference_run.report.get("soft_tokens_per_row"),
            )
            if isinstance(compared, str):
                return refuse(REFERENCE_CHECK, compared)
            soft_tokens = compared
            fields["embedding"]["soft_tokens"] = compared.as_dict()
        if (problem := accept("reference", REFERENCE_CHECK, reference_run)) is not None:
            return refuse(REFERENCE_CHECK, problem)
        reference_on = str(reference_run.report.get("device"))
        fields["embedding"]["reference_device"] = reference_on
        if onnx_file:
            tokens = _mapping(reference_run.report.get("candidate_tokens"))
            fields["embedding"]["candidate_tokens"] = tokens
            longest, cap = tokens.get("max"), family.max_input_tokens
            if not isinstance(longest, int) or tokens.get("rows") != len(inputs):
                return refuse(
                    REFERENCE_CHECK,
                    f"the reference script reports no ids from the folder's tokenizer: {tokens}",
                )
            if cap is not None and longest > cap:
                return refuse(
                    CANDIDATE_CHECK,
                    ONNX_TOKENS_OVER.format(longest=longest, cap=cap, model=family.model),
                )
            if tokens.get("same_as_checkpoint") != len(inputs):
                return refuse(
                    CANDIDATE_CHECK,
                    ONNX_IDS_DIFFER.format(
                        same=tokens.get("same_as_checkpoint"), rows=len(inputs), model=job.model
                    ),
                )
            state.limitation(ONNX_TOKENIZED.format(rows=len(inputs)))

        names = " and ".join(name for name, _ in engine_sides)
        how = ", side by side" if parallel else ""
        if on_npu:
            assert soc is not None
            npu_sides: list[tuple[str, Path]] = [("candidate", Path(job.model))]
            described: dict[str, dict[str, Any]] = {}
            if google_device is not None and google_npu is not None:
                npu_sides.append(("base", google_device))
                described["base"] = {"google": google_npu.as_dict()}
            npu_common = {**common, "max_input_length": MAX_INPUT_TOKENS}
            if on_phone:
                events.note(f"embedding {len(inputs)} {kind} on a phone's {soc} NPU")
                device_run = npu_qualcomm.run_sides(
                    npu_sides,
                    npu_common,
                    work,
                    soc,
                    budget,
                    described=described,
                    events=events,
                )
            else:
                events.note(f"embedding {len(inputs)} {kind} on this machine's {soc} NPU")
                # The budget is each runner process's, one side after another.
                device_run = npu_intel.run_sides(
                    npu_sides, npu_common, work, soc, budget, events=events
                )
            fields["embedding"]["device"] = device_run.device
            # Whatever the run's outcome: what it could not take off the phone stays there.
            if left := device_run.device.get("left_on_phone"):
                state.limitation(
                    "litetune could not remove everything it put on the phone: " + "; ".join(left)
                )
            engine_runs = {
                name: ScriptRun(report=side.report, failure=side.failure)
                for name, side in device_run.sides.items()
            }
            launch_failure = device_run.failure
            if launch_failure is None and "candidate" not in engine_runs:
                launch_failure = "the NPU run reports no candidate run"
            if launch_failure is None:
                # The file the run embedded with is the one `convert litertlm --npu` compiled: the
                # sha256 the run recorded for it against the one its report binds.
                assert bound is not None
                ran = _mapping(_mapping(device_run.device.get("models")).get("candidate"))
                if ran.get("sha256") != bound[1]:
                    launch_failure = (
                        f"the NPU run embedded with a candidate of sha256 {ran.get('sha256')}, "
                        f"not the {bound[1]} the {REPORT_NAME} beside it binds"
                    )
        elif onnx_file:
            events.note(f"embedding {len(inputs)} {kind}: candidate", env=runtime_env.name)
            engine_runs = {
                "candidate": run_script(
                    runtime_env,
                    ONNX_ENGINE_SCRIPT,
                    {
                        "model": str(job.model),
                        "ids": str(work / "candidate-ids.json"),
                        "backend": job.backend,
                        "threads": engine_threads,
                        "output": ONNX_OUTPUT,
                        "out": str(work / "candidate.npy"),
                        "profile_prefix": str(work / "candidate-placement"),
                        "max_input_tokens": family.max_input_tokens,
                        "weight_ops": onnx_weight_ops,
                        "unit_tolerance": UNIT_NORM_TOLERANCE if family.normalize else None,
                        "embedding_dim": family.embedding_dim,
                    },
                    work,
                    "candidate",
                    budget,
                )
            }
            launch_failure = None
        else:
            events.note(f"embedding {len(inputs)} {kind}: {names}{how}", env=runtime_env.name)
            engine_runs, launch_failure = run_engines(
                runtime_env,
                engine_sides,
                {**common, "threads": engine_threads},
                work,
                parallel,
                budget if parallel else budget * len(engine_sides),
                job.backend,
                IMAGE_ENGINE_SCRIPT if images else ENGINE_SCRIPT,
                max_input_length=min(MAX_INPUT_TOKENS, family.max_input_tokens or MAX_INPUT_TOKENS),
            )
        if engine_cpu is not None and (said := engine_cpu.limitation("each EmbeddingEngine side")):
            state.limitation(said)
        if launch_failure is not None:
            return refuse(CANDIDATE_CHECK, launch_failure)
        # The candidate first: when it failed, Google's file was stopped
        # because of it, and the failure to report is the candidate's.
        if (problem := accept("candidate", CANDIDATE_CHECK, engine_runs["candidate"])) is not None:
            return refuse(CANDIDATE_CHECK, problem)
        repeat_text = NOT_REPEATABLE_GPU if on_gpu else NOT_REPEATABLE
        if repeat and (problem := repeat_problem(engine_runs, work, len(inputs), repeat_text)):
            return refuse(CANDIDATE_CHECK, problem)
        if on_npu:
            # As the GPU path refuses a second run that differs: the runner's own repeat.
            repeated = _mapping(
                _mapping(engine_runs["candidate"].report.get("device_run")).get("repeat")
            )
            if repeated.get("identical") is not True:
                return refuse(CANDIDATE_CHECK, NPU_NOT_REPEATED.format(repeat=repeated or "none"))
        base_run = engine_runs.get("base", ScriptRun(failure=STOPPED))
        if on_npu and base_run.failure is None:
            # Google's file is held to what the candidate is: a first input that does not
            # repeat makes it a base failure, and no gain is reported from it.
            base_repeat = _mapping(_mapping(base_run.report.get("device_run")).get("repeat"))
            if base_repeat.get("identical") is not True:
                base_run = ScriptRun(
                    report=base_run.report,
                    failure=NPU_NOT_REPEATED.format(repeat=base_repeat or "none"),
                )
        if with_base and (problem := accept("base", BASE_EMBED_CHECK, base_run)):
            state.add(Check.unchecked(BASE_EMBED_CHECK, problem), events)
            state.limitation(BASE_FAILED.format(reason=problem))
            with_base = False
        fields["harness"] = harness

        pairs = [["reference", "candidate"]] + ([["candidate", "base"]] if with_base else [])
        evaluated = run_script(
            job.train_env,
            EVAL_SCRIPT,
            {
                "vectors": vectors,
                "train_labels": [index[row.label] for row in train],
                "heldout_labels": [index[row.label] for row in heldout],
                "n_labels": len(labels),
                "ks": list(KS),
                "draws": DRAWS,
                "decay": LINEAR_DECAY,
                "keep": CROSSFIT_KEEP,
                "pairs": pairs,
            },
            work,
            "evaluate",
            EVAL_TIMEOUT_S,
        )
    if evaluated.failure is not None:
        return refuse(EVAL_CHECK, evaluated.failure)
    report = evaluated.report
    harness["evaluation"] = report.get("versions")
    try:
        accuracy = report["accuracy"]
        correct = report["correct"]
        k_costs = kshot_costs(correct, "reference", "candidate", GATED_K)
        all_cost = centroid_cost(correct, "reference", "candidate")
    except (KeyError, TypeError, ValueError) as exc:
        logger.exception("the evaluation's report is incomplete")
        return refuse(EVAL_CHECK, f"the evaluation's report is incomplete: {exc}")
    state.add(
        Check.passed(
            EVAL_CHECK,
            f"reference {accuracy['reference'].get(f'centroid_k{GATED_K}')}, candidate "
            f"{accuracy['candidate'].get(f'centroid_k{GATED_K}')} on the {GATED_K}-shot decider",
        ),
        events,
    )
    fields["measurements"] = {name: {"available": True, **accuracy[name]} for name in accuracy}
    candidate_report = harness.get("candidate") or {}
    if images:
        fields["embedding"]["vision_backend"] = candidate_report.get("vision_backend")
        fields["embedding"]["vision_backend_constraints"] = candidate_report.get(
            "vision_backend_constraints"
        )
        fields["embedding"]["vision_backend_reason"] = candidate_report.get("vision_backend_reason")
        vision_reason = candidate_report.get("vision_backend_reason")
        if isinstance(vision_reason, str) and vision_reason:
            state.limitation(vision_reason)
    engine_name = "onnxruntime" if onnx_file else "litert-lm"
    fields["measurements"]["candidate"]["engine"] = {
        "engine": engine_name,
        **({k: candidate_report.get(k) for k in ("providers", "placement")} if onnx_file else {}),
        "api": "InferenceSession"
        if onnx_file
        else (
            "EmbeddingEngine C API (flutter_edge_ai libLiteRtLm.so)"
            if on_phone
            else "EmbeddingEngine C API (flutter_edge_ai LiteRtLm.dll)"
        )
        if on_npu
        else "EmbeddingEngine",
        "backend": job.backend,
        # Whether the GPU work was read (`evaluate.gpu_observed`); False on the CPU.
        "backend_observed": gpu_observed(job.backend, candidate_report.get("device")),
        "gpu_evidence": gpu_evidence(job.backend, candidate_report.get("device")),
        "adapter_selected": adapter_selected(job.backend, candidate_report.get("device")),
        "gpu_luids": windows_luid_times(candidate_report.get("device")) or None,
        "gpu_unbound": gpu_unbound(job.backend, candidate_report.get("device")),
        "device": _mapping(candidate_report.get("device")),
        "runtime_version": (candidate_report.get("runtime") or {}).get(engine_name),
        # `evaluate.cpu_report`, run by the engine script on the CPU it computed on.
        "cpu": _mapping(candidate_report.get("cpu")),
        "threads": engine_threads,
        "threads_requested": job.threads if engine_cpu else None,
        "threads_reason": engine_cpu.reason if engine_cpu else None,
        "settings": _mapping(candidate_report.get("settings")),
        # An image file's vision encoder: the backend litetune gave the engine,
        # not a reading of the device where the encoder ran.
        **(
            {
                "vision_backend": candidate_report.get("vision_backend"),
                "vision_backend_constraints": candidate_report.get("vision_backend_constraints"),
                "vision_backend_reason": candidate_report.get("vision_backend_reason"),
            }
            if images
            else {}
        ),
        ("ms_per_image_median" if images else "ms_per_text_median"): candidate_report.get(
            "ms_median"
        ),
        **(
            {
                "npu": {
                    "soc": soc,
                    **_mapping(_mapping(candidate_report.get("device")).get("npu")),
                    **_mapping(candidate_report.get("device_run")),
                },
                "runtime": _mapping(candidate_report.get("runtime")),
            }
            if on_npu
            else {}
        ),
    }
    fields["quality"] = {
        "available": True,
        "cosine": report.get("cosine", {}),
        "conversion_cost": {
            "measures": "reference minus candidate accuracy, paired on the held-out rows",
            f"centroid_k{GATED_K}": {
                "mean": round(mean_value(k_costs), 6),
                "draws": [d.as_dict() for d in k_costs],
            },
            "centroid": all_cost.as_dict(),
        },
    }
    if with_base:
        try:
            gain_k = kshot_costs(correct, "candidate", "base", GATED_K)
            gain_all = centroid_cost(correct, "candidate", "base")
        except (KeyError, TypeError, ValueError) as exc:
            logger.exception("the evaluation's report has no base side")
            return refuse(EVAL_CHECK, f"the evaluation's report has no base side: {exc}")
        fields["quality"]["gain_over_base"] = {
            "measures": "candidate minus Google's file, paired on the held-out rows; not gated",
            f"centroid_k{GATED_K}": {
                "mean": round(mean_value(gain_k), 6),
                "draws": [d.as_dict() for d in gain_k],
            },
            "centroid": gain_all.as_dict(),
            # Google's file on the same backend; whether the kernel showed its GPU
            # work, as for the candidate.
            "base_backend": job.backend,
            **(
                {
                    "base_file": google_npu.as_dict() if google_npu else None,
                    "base_ms_median": (harness.get("base") or {}).get("ms_median"),
                }
                if on_npu
                else {}
            ),
            "base_backend_observed": gpu_observed(
                job.backend, (harness.get("base") or {}).get("device")
            ),
        }

    for said in resolved_costs(k_costs, all_cost):
        state.limitation(said)

    # -- the gate --------------------------------------------------------------------
    status, check = gate(k_costs, threshold)
    state.add(check, events)
    fields["gates"].append(
        {"name": "conversion_cost", "outcome": check.outcome.value, "detail": check.detail}
        | {"threshold": threshold, "mean": round(mean_value(k_costs), 6)}
    )
    if on_npu and on_phone:
        phone = _mapping(_mapping(fields["embedding"].get("device")).get("phone"))
        evidence = _mapping(_mapping(candidate_report.get("device")).get("npu"))
        state.limitation(
            NPU_MEASURED_PHONE.format(
                base=" and Google's file" if with_base else "",
                soc=soc,
                serial=_mapping(fields["embedding"].get("device")).get("serial"),
                model=phone.get("model") or "an unnamed phone",
                sdk=phone.get("sdk"),
                native=npu_qualcomm.NATIVE_TAG,
                qnn=npu_qualcomm.QNN_VERSION,
                contexts=evidence.get("qnn_contexts"),
            )
        )
        for side in ("candidate", "base"):
            lost = _mapping(_mapping(_mapping(harness.get(side)).get("device")).get("not_fetched"))
            if lost:
                state.limitation(
                    f"adb reported an error pulling the {side}'s "
                    + ", ".join(lost)
                    + ", and yet each file arrived whole and was read and checked: "
                    + "; ".join(f"{leaf}: {why}" for leaf, why in lost.items())
                )
            skel = _mapping(_mapping(_mapping(harness.get(side)).get("device")).get("skel"))
            if not skel:
                continue
            if skel.get("held"):
                state.limitation(
                    f"for the {side}, the DSP opened {skel.get('expected')}, read from the "
                    "runner APK's directory with the bytes the APK carries, as FastRPC's lines in "
                    "the runner's logcat show"
                )
            else:
                state.limitation(
                    f"for the {side}, logcat did not show where the DSP read its HTP Skel "
                    f"({skel.get('expected')}) from: only the libraries mapped into the runner's "
                    "own process are held byte for byte to the APK, not what the DSP loaded"
                )
        shown = evidence.get("npu_signatures") or []
        state.limitation(
            (f"each picture was given at {record.vision_tokens} vision tokens; " if images else "")
            + "the runner's logcat shows a QNN context for "
            + ", ".join(map(str, shown))
            + " -- every signature verify required of the run "
            + f"({', '.join(map(str, evidence.get('expected_signatures') or []))})"
        )
    elif on_npu:
        host = _mapping(_mapping(candidate_report.get("device_run")).get("host"))
        evidence = _mapping(_mapping(candidate_report.get("device")).get("npu"))
        state.limitation(
            NPU_MEASURED.format(
                base=" and Google's file" if with_base else "",
                soc=soc,
                host=host.get("node") or "this machine",
                cpu=host.get("processor") or "an unnamed CPU",
                native=npu_intel.NATIVE_TAG,
                contexts=evidence.get("intel_npu_contexts"),
            )
        )
        shown = evidence.get("npu_signatures") or []
        state.limitation(
            (f"each picture was given at {record.vision_tokens} vision tokens; " if images else "")
            + "the runtime's log shows a dispatch context for every signature of the file "
            + f"({', '.join(map(str, evidence.get('expected_signatures') or []))}) and the "
            + "NPU import of "
            + ", ".join(map(str, shown))
            + " -- the runtime imports a signature on its first run, so these are the ones the "
            + "run used"
        )
    elif on_gpu:
        how = GPU_SEEN if gpu_observed("gpu", candidate_report.get("device")) else GPU_ASKED_FOR
        selected = adapter_selected_note("gpu", candidate_report.get("device"))
        if selected is not None:
            state.limitation(selected)
        if images:
            state.limitation(IMAGE_GPU_MEASURED.format(how=how, vision_tokens=record.vision_tokens))
            if repeat:
                state.limitation(REPEATED_GPU)
        elif onnx_file:
            state.limitation(ONNX_GPU_MEASURED.format(how=how))
        else:
            state.limitation(GPU_MEASURED.format(how=how))
    elif images:
        state.limitation(
            IMAGE_CPU_ONLY.format(
                threads=_threads_text(engine_threads), vision_tokens=record.vision_tokens
            )
        )
        state.limitation(VISION_THREADS.format(threads=_threads_text(engine_threads)))
        if repeat:
            state.limitation(REPEATED)
    elif onnx_file:
        state.limitation(ONNX_CPU_ONLY.format(threads=_threads_text(engine_threads)))
    else:
        state.limitation(CPU_ONLY.format(threads=_threads_text(engine_threads)))
    if soft_tokens is not None:
        state.limitation(
            SOFT_TOKENS_COMPARED.format(
                compared=soft_tokens.compared,
                low=soft_tokens.low,
                high=soft_tokens.high,
                budget=record.vision_tokens,
            )
        )
        if soft_tokens.unrecorded:
            state.limitation(SOFT_TOKENS_UNRECORDED.format(n=soft_tokens.unrecorded))
    if parallel:
        state.limitation(SIDE_BY_SIDE.format(threads=_threads_text(engine_threads)))
    state.limitation(FITTED_ON_EXAMPLES.format(ks=" and ".join(f"k={k}" for k in KS), draws=DRAWS))
    state.limitation(
        (IMAGE_REFERENCE_ON if images else REFERENCE_ON).format(
            device=DEVICE_WORDS.get(reference_on, reference_on),
            vision_tokens=record.vision_tokens,
        )
    )
    state.limitation(LINEAR_NOT_GATED)
    state.limitation(IMAGE_DESCRIPTIONS_UNUSED if images else DESCRIPTIONS_UNUSED)
    state.limitation(
        CALIBRATION_MEASURED.format(keep=CROSSFIT_KEEP) + (IMAGE_CALIBRATION if images else "")
    )
    if job.max_conversion_cost is None:
        state.limitation(
            f"no --max-conversion-cost was given; the gate used {DEFAULT_MAX_CONVERSION_COST}, "
            "the embedding path's default"
        )
    return finish(status)


def _mapping(value: object) -> dict[str, Any]:
    """A mapping, whatever arrived: `summarise` reads a document it did not build."""
    return value if isinstance(value, dict) else {}


def summarise(manifest: dict[str, Any]) -> list[str]:
    """An embedding checkpoint's result: accuracy on each side, the cost, the gate."""
    lines = [f"status: {manifest.get('status')}", *warning_lines(manifest.get("limitations"))]
    embedding = _mapping(manifest.get("embedding"))
    if embedding:
        if embedding.get("modality") == "image":
            lines.append(
                f"  embedding decider on images, {len(embedding.get('labels') or [])} options, "
                f"weights {embedding.get('weights') or 'unknown'}, "
                f"at most {embedding.get('vision_tokens')} vision tokens per image"
            )
        else:
            lines.append(
                f"  embedding decider, {len(embedding.get('labels') or [])} options, weights "
                f"{embedding.get('weights') or 'unknown'}, prefix {embedding.get('prefix')!r}"
            )
    measured = _mapping(manifest.get("measurements"))
    key = f"centroid_k{GATED_K}"
    for name in ("reference", "candidate", "base"):
        point = _mapping(measured.get(name))
        if not point:
            continue
        k = _mapping(point.get(key))
        lines.append(
            f"  {name}: centroid {point.get('centroid')}, {key} mean {k.get('mean')} "
            f"(min {k.get('min')}), linear {point.get('linear')}"
        )
    cosine = _mapping(
        _mapping(_mapping(manifest.get("quality")).get("cosine")).get("reference|candidate")
    )
    if cosine:
        lines.append(
            f"  cosine reference|candidate: mean {cosine.get('mean')}, min {cosine.get('min')}"
        )
    checks = manifest.get("checks")
    for check in checks if isinstance(checks, list) else []:
        check = _mapping(check)
        if check and check.get("outcome") != Outcome.PASSED.value:
            lines.append(f"  {check.get('outcome')}: {check.get('name')} — {check.get('detail')}")
        elif check.get("name") == GATE_CHECK:
            lines.append(f"  {check.get('detail')}")
    for text in cost_warnings(manifest.get("limitations"))[1]:
        lines.append(f"  note: {text}")
    return lines
