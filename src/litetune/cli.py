"""The `litetune` command line.

Every subcommand runs standalone. `verify` is the one the product is built on --
a `.litertlm` file, a float reference and a held-out split are enough, and
nothing about a job spec, a run directory or a previous stage is assumed, so it
works on artifacts litetune did not produce -- but `convert`, `tune`, `prepare`
and `bundle` are the same shape: arguments mirror the stage's request dataclass,
the stage is called, and its own result is printed.

Progress goes to stderr as events; the result owns stdout. The exit code
distinguishes "the model failed" from "the run could not tell you", because a
release gate that collapses the two is the failure this whole tool exists to
prevent -- see `verify.EXIT_CODES`, which every subcommand here reuses rather
than inventing a second vocabulary.

A request litetune refuses -- a forbidden export flag, a sweep with no recipes,
a bundle with no prompt-rendering mode -- exits with the "could not check" code
and prints the reason. Refusing is not a verdict about a model, so it must not
share an exit code with one.
"""

from __future__ import annotations

import argparse
import contextvars
import errno
import json
import logging
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import IO, Any, NamedTuple, NoReturn

from litetune import (
    calibration,
    envs,
    jsonfile,
    llm_video,
    models,
    owned,
    structured,
    stt_dataset,
    verify_rows,
)
from litetune._version import __version__
from litetune.bundle import (
    BundleError,
    BundleRequest,
    BundleResult,
    Contract,
    ContractError,
    VideoArtifactError,
    WireConvention,
    build_bundle,
    versions_from,
    video_section,
)
from litetune.checks import Outcome, worst
from litetune.decision_verify import (
    DEFAULT_ENGINE_ROWS,
    DEFAULT_THREADS,
    SCORER,
    decision_of_section,
)
from litetune.decisions import DecisionError
from litetune.declarations import DeclarationsError
from litetune.embedding_convert import GRAFT_TIMEOUT_S
from litetune.embedding_export import (
    ARTIFACT_NAME as EMBEDDING_ARTIFACT_NAME,
)
from litetune.embedding_export import (
    DEFAULT_WEIGHTS,
    EMBEDDING_CONVERT_SCHEMA,
    IMAGE_DEFAULT_WEIGHTS,
    WEIGHT_MODES,
    EmbeddingExportError,
    EmbeddingExportRequest,
    default_weights,
    run_embedding_export,
)
from litetune.embedding_export import REPORT_NAME as EMBEDDING_REPORT_NAME
from litetune.embedding_export import summarise as summarise_embedding_convert
from litetune.embedding_models import BGE_SMALL_EN_V15, ENCODER_EXPORT_UNREAD_FLAGS, family_of
from litetune.embedding_npu import NPU_SOCS, NPU_TIMEOUT_S
from litetune.embedding_tune import (
    APP_VISION_TOKENS,
    DIRECTION,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    VISION_TOKENS,
    VISION_TOKENS_SETTING,
    EmbeddingRecord,
    EmbeddingTuneError,
    EmbeddingTuneRequest,
    is_embedding_model,
    model_dir_hint,
    run_embedding_tune,
    single_decision_problem,
)
from litetune.embedding_tune import summarise as summarise_embedding_tune
from litetune.embedding_tune import write_report as write_embedding_report
from litetune.embedding_verify import SCORER as EMBEDDING_SCORER
from litetune.embedding_verify import summarise as summarise_embedding_verify
from litetune.envs import PROVISION_TIMEOUT_S, cached_environments, env_cache_root, remove_cached
from litetune.evaluate import CANDIDATE_BACKENDS, GREEDY, DataError
from litetune.events import (
    CloseProgressLine,
    EventStream,
    TerminalRenderer,
    close_progress_lines,
)
from litetune.export import (
    EXPORT_SECONDS_PER_WEIGHT_GB,
    HUB_EXPORT_TIMEOUT_S,
    MEASURED_RECIPES,
    ExportRequest,
    ExportResult,
    NoRecipesRequested,
    RecipeExport,
    RecipesConflict,
    SizeComparison,
    default_export_timeout_s,
    describe_gpu_activation,
    recorded_decision,
    run_export,
)
from litetune.llm_npu import (
    DEFAULT_CACHE_LENGTH,
    NPU_LLM_TIMEOUT_S,
    LlmNpuRequest,
    run_llm_npu_export,
)
from litetune.llm_npu import recipe_problem as llm_npu_recipe_problem
from litetune.llm_npu import summarise as summarise_llm_npu
from litetune.lora import DEFAULT_SLOT_RANK, SLOT_RANKS, LoraError
from litetune.lora_export import (
    BASE_TIMEOUT_S,
    DEFAULT_KV_CACHE_LENGTH,
    LoraBaseRequest,
    bundle_adapter,
    convert_adapter,
    export_lora_base,
)
from litetune.manifest import RunStatus, worst_status
from litetune.metrics import SCORERS, cost_warnings, interval_text, warning_lines
from litetune.npu_intel import INTEL_SOCS
from litetune.onnx_convert import (
    ACCEPTED as ONNX_ACCEPTED,
)
from litetune.onnx_convert import (
    DEFAULT_TIMEOUT_S as ONNX_TIMEOUT_S,
)
from litetune.onnx_convert import (
    RECIPES as ONNX_RECIPES,
)
from litetune.onnx_convert import (
    OnnxConvertError,
    OnnxExportRequest,
    folder_digests,
    is_onnx_folder,
    run_onnx_export,
)
from litetune.onnx_convert import recipe_problem as onnx_recipe_problem
from litetune.onnx_convert import summarise as summarise_onnx
from litetune.prepare import (
    HuggingFaceTokenCounter,
    LengthStats,
    PrepareError,
    PrepareRequest,
    PrepareResult,
    prepare,
)
from litetune.prompt_mode import PromptMode, parse_prompt_mode
from litetune.quantized_base import CHOICES as QUANTIZED_BASE_CHOICES
from litetune.recipes import ALIASES as RECIPE_ALIASES
from litetune.recipes import DEFINED_RECIPES, readback_recipe, tuned_int4_problem
from litetune.recipes import tuned as recipe_tuned
from litetune.spec import DTYPES, SpecError, mutable_ref_refusal, weak_revision_limitations
from litetune.storage import hash_file
from litetune.stt_dataset import SCORER as STT_SCORER
from litetune.towers import TOWER_SECTIONS, TowersError, add_towers, drop_towers
from litetune.towers import summarise as summarise_towers
from litetune.tune import (
    CHECKPOINT_EVERY,
    DELIVERIES,
    METHODS,
    RESUME_FLAG,
    TuneError,
    TuneRequest,
    TuneResult,
    run_tune,
    write_report,
)
from litetune.verify import BY_FLAG, EXIT_CODES, ReferenceRole, Status, VerifyRequest, run_verify
from litetune.vla_convert import DEFAULT_TIMEOUT_S as VLA_ONNX_TIMEOUT_S
from litetune.vla_dataset import VlaError, is_vla_policy, is_vla_split, looks_like_lerobot_dataset
from litetune.vla_groot import DEFAULT_TIMEOUT_S as GROOT_TIMEOUT_S
from litetune.vla_groot_onnx import DEFAULT_TIMEOUT_S as GROOT_ONNX_TIMEOUT_S
from litetune.vla_npu import DEFAULT_TIMEOUT_S as VLA_NPU_TIMEOUT_S
from litetune.vla_npu import NPU_SOCS as VLA_NPU_SOCS
from litetune.vla_pi05 import DEFAULT_TIMEOUT_S as PI05_TIMEOUT_S
from litetune.vla_pi05_onnx import DEFAULT_TIMEOUT_S as PI05_ONNX_TIMEOUT_S
from litetune.vla_verify import OFFLINE_THREADS
from litetune.vla_verify import SCORER as VLA_SCORER
from litetune.vla_verify import summarise as summarise_vla_verify

logger = logging.getLogger(__name__)

# The stage modules answer in `checks.Outcome`, `verify` answers in
# `verify.Status`, and the shell only understands integers. These are the same
# integers `verify` uses: a stage that failed exits like a verification that
# failed, and a stage that could not be performed exits like a verification that
# could not be performed. The Status *names* are not reused -- `failed_gate`
# would be a lie in an export report -- only the numbers.
OUTCOME_EXIT_CODES: dict[Outcome, int] = {
    Outcome.PASSED: EXIT_CODES[Status.PASSED],
    Outcome.FAILED: EXIT_CODES[Status.FAILED_GATE],
    Outcome.UNCHECKED: EXIT_CODES[Status.FAILED_HARNESS],
}


# Requests litetune will not run. Every one of them is a statement about the
# request, never about a model, so they share the "could not check" exit code
# with an unexpected crash rather than the "failed" one.
class BundleInputError(BundleError):
    """A file this command was handed cannot be read as what it claims to be.

    A `BundleError` so it lands in `REFUSALS` and exits `could not check`: a
    malformed manifest says nothing about the model. Before this it raised a
    bare `JSONDecodeError` into `main`'s catch-all and produced "litetune could
    not complete the run", which names neither the file nor the fault.
    """


class TfliteConvertError(ValueError):
    """`convert tflite` of a checkpoint whose family has no bare .tflite form."""


REFUSALS = (
    models.FlagRefused,
    # A VLA (LeRobot) dataset, split, policy or export litetune cannot use, or an LLM flag
    # given on that path (`vla_dataset.VlaError` and its subclasses in vla_*.py).
    VlaError,
    # A speech split, checkpoint or folder litetune cannot use, or a text flag given on that
    # path (`stt_dataset.SttError` and its subclasses in stt_*.py).
    stt_dataset.SttError,
    NoRecipesRequested,
    # `convert litertlm` given int4 recipes one GPTQ run cannot serve together.
    RecipesConflict,
    BundleError,
    TuneError,
    # `tune --model google/embeddinggemma-2` with a flag its recipe does not
    # read, a decision it does not train, or rows that are not that decision's.
    EmbeddingTuneError,
    # `convert` of an embedding checkpoint with an LLM flag, or `--weights` for
    # an LLM; a malformed embedding record; an output already there.
    EmbeddingExportError,
    # `convert onnx` given no --recipe, or a timeout that is not positive
    # (`OnnxExportRequest`); a recipe it does not build is refused by its parser.
    OnnxConvertError,
    PrepareError,
    TowersError,
    # A declarations file the runtime or the reference template would render
    # differently is refused with the property named; printed as a traceback,
    # the sentence that says what to change was buried under it.
    DeclarationsError,
    DataError,
    SpecError,
    FileNotFoundError,
    # A LoRA base or adapter request litetune cannot honour: a family without a
    # slotted export, a recipe the converter has no counterpart for, an adapter
    # that is not plain LoRA on attention (or on the seven projections, for a
    # base with MLP slots), or that does not fit the base's slots.
    LoraError,
    # `convert tflite` of a checkpoint whose family writes no bare .tflite folder.
    TfliteConvertError,
)

# `verify` can return all five; the stage commands map an outcome through
# `OUTCOME_EXIT_CODES` and can only ever return 0, 1 or 4. Advertising codes a
# command cannot produce is the same overclaim in miniature, so they get
# different text.
EXIT_CODE_HELP = (
    "Exit codes: 0 passed, 1 failed, 2 inconclusive, 3 nothing was established "
    "(no labelled data, a difference that cannot be attributed, or for a robot policy no "
    "task-success result), 4 could not check "
    "(including a request litetune refused to run)."
)
STAGE_EXIT_CODE_HELP = (
    "Exit codes: 0 passed, 1 failed, 4 could not check "
    "(including a request litetune refused to run)."
)
# `bundle` carries a verdict it did not produce, so it can return any of the
# five: with no `--status` and no `--verify-manifest` it is `inconclusive` (2),
# because bundling re-measures nothing and must not decide its own verdict.
BUNDLE_EXIT_CODE_HELP = (
    "Exit codes: the status this bundle carries -- 0 passed, 1 failed, "
    "2 inconclusive (the default: nothing was carried in, and bundling decides "
    "nothing), 3 nothing was established, 4 could not check (including a request "
    "litetune refused to run)."
)


# ---------------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------------


def _positive(text: str) -> int:
    """An integer argument that must be at least 1.

    `--limit 0` used to evaluate one example -- the slice check ran after the
    append -- and `--max-tokens 0` was silently replaced by the default. Both
    reported the requested value in the manifest, so the record disagreed with
    the run. Refusing at the boundary keeps them equal.
    """
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {value}")
    return value


def _finite(text: str) -> float:
    """A number that must be finite. `--max-conversion-cost inf` passed every run, exit 0,
    and `-inf` failed every run: a gate that judged nothing. `nan` read as inconclusive."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text}")
    return value


CONVERT_FORMATS = (
    "`litetune convert litertlm` writes the .litertlm bundles LiteRT-LM loads; "
    "`litetune convert onnx` writes the folders onnxruntime-genai loads, one per execution "
    "provider and recipe; `litetune convert tflite` writes a bare .tflite folder per precision "
    "for the families that have one"
)
CONVERT_FORMAT_REQUIRED = f"convert needs a format, named as a subcommand: {CONVERT_FORMATS}"
FORMAT_FLAG_GONE = f"`--format` is not a flag; the format is the subcommand: {CONVERT_FORMATS}"
# The command line being parsed, so a usage error raised by any of the nested parsers can
# tell `convert`'s from another command's.
_ARGV: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("argv", default=())


def _convert_hint(message: str) -> str | None:
    """What to add to a usage error of a `convert` command line, or None."""
    argv = _ARGV.get()
    command = next((a for a in argv if not a.startswith("-")), None)
    if command != "convert" or CONVERT_FORMAT_REQUIRED in message or FORMAT_FLAG_GONE in message:
        return None
    old_flag = any(a == "--format" or a.startswith("--format=") for a in argv)
    return FORMAT_FLAG_GONE if old_flag else CONVERT_FORMAT_REQUIRED


class _Parser(argparse.ArgumentParser):
    """An argument parser whose usage errors do not collide with a verdict.

    argparse exits 2 for a malformed command line. For `verify` this tool
    defines 2 as `inconclusive` -- "the interval does not resolve the
    threshold" -- so a typo produced a statement about a measurement that never
    ran. A usage error is a request litetune will not run, which is what 4
    means everywhere else in this vocabulary.
    """

    def _print_message(self, message: str, file: IO[str] | None = None) -> None:
        # Every argparse write -- `--help`, `--version`, usage -- goes through
        # here, and writes `message` as is: `litetune verify --help > help.txt`
        # under the cp932 code page raised `UnicodeEncodeError` on a `—`. The
        # same escape `_say_out` gives a summary; `file` is what argparse
        # writes to, stderr where it names none.
        if message:
            message = _encodable(message, file if file is not None else sys.stderr)
        try:
            super()._print_message(message, file)
        except OSError as exc:
            # A reader that has gone. argparse swallows this itself from 3.11;
            # on 3.10 it raised out of `parse_args` as soon as a message was
            # longer than the stream's 8 KiB buffer -- `verify --help` grew
            # past it -- and `main` reported a help request as a refusal.
            # Swallowed here as 3.11 does, the `SystemExit` argparse raises
            # next carries what it decided, and `main` flushes and silences.
            if not _a_closed_pipe(exc):
                raise

    def error(self, message: str) -> NoReturn:
        # A usage error on a `convert` command line gets a hint. With `--format` given (a flag of
        # the pre-merge branch, never released), any parser adds FORMAT_FLAG_GONE; otherwise only
        # `convert`'s own parser adds CONVERT_FORMAT_REQUIRED, since an error there came before a
        # format was named.
        hint = _convert_hint(message)
        if hint is not None and (self.prog == "litetune convert" or hint == FORMAT_FLAG_GONE):
            message = f"{message}. {hint}"
        self.print_usage(sys.stderr)
        self.exit(EXIT_CODES[Status.ERROR], f"{self.prog}: error: {message}\n")

    def parse_args(self, args=None, namespace=None):
        # Held for the whole parse: argparse reports unrecognized arguments after
        # `parse_known_args` has returned.
        token = _ARGV.set(tuple(sys.argv[1:] if args is None else args))
        try:
            return super().parse_args(args, namespace)
        finally:
            _ARGV.reset(token)

    def parse_known_args(self, args=None, namespace=None):
        if self.prog != "litetune":
            return super().parse_known_args(args, namespace)
        token = _ARGV.set(_ARGV.get() or tuple(sys.argv[1:] if args is None else args))
        try:
            parsed, extra = super().parse_known_args(args, namespace)
            # `convert` writes two formats and takes neither by default: a usage error, said
            # here so it leaves through argparse's own path and exit code.
            if (
                getattr(parsed, "command", None) == "convert"
                and getattr(parsed, "format", "") is None
            ):
                self.error(_convert_hint("") or CONVERT_FORMAT_REQUIRED)
        finally:
            _ARGV.reset(token)
        return parsed, extra


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="litetune",
        description=(
            "Fine-tune a small language or embedding model, convert it for LiteRT-LM on native "
            "devices -- a whole model or a LoRA file on a shared base -- or for onnxruntime-genai "
            "(onnxruntime for an embedding model), and compare it with the model it came from, "
            "on CPU, GPU or NPU. A SmolVLA, GR00T N1.7 or π0.5 robot "
            "policy goes the same way, to LiteRT or ONNX, compared on its actions and in a "
            "simulator, and so does a Whisper (tiny, base or small), compared on word error rate."
        ),
    )
    # A real `--version`, because argparse's prefix matching gave it away.
    # `litetune --version` matched `--verbose` as an abbreviation, so a user
    # checking which version they had silently turned on debug logging and was
    # then told they had not named a command. Declaring the flag both answers
    # the question and removes the collision.
    parser.add_argument(
        "--version",
        action="version",
        version=f"litetune {__version__}",
        help="print the version and exit",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help=(
            "log at debug level. A refused request prints its reason either way; this also "
            "shows the traceback behind it"
        ),
    )
    sub = parser.add_subparsers(parser_class=_Parser, dest="command", required=True)
    _add_verify(sub)
    _add_prepare(sub)
    _add_tune(sub)
    _add_convert(sub)
    _add_bundle(sub)
    _add_towers(sub)

    env = sub.add_parser(
        "env",
        help="show or clear the environments the stages provisioned",
        description=(
            "Stage environments are cached under a path nothing else prints, and their "
            "sizes differ by an order of magnitude: the export toolchain is over a "
            "gigabyte, the runtime a tenth of that. A failed provision also leaves a "
            "directory that looks like a working one from the outside."
        ),
    )
    env.add_argument(
        "--clean",
        action="store_true",
        help="remove every cached environment. The next stage that needs one rebuilds it",
    )
    return parser


def _add_verify(sub) -> None:
    verify = sub.add_parser(
        "verify",
        help="measure what conversion cost, on held-out data",
        description=(
            "Evaluate a converted .litertlm model or `convert onnx` folder against a float "
            "reference on held-out data, or a robot policy's converted folder against the "
            "policy (scored by action), or a Whisper's .litertlm, .tflite or ONNX folder against "
            f"the checkpoint it was converted from (scored by word error rate). {EXIT_CODE_HELP}"
        ),
    )
    verify.add_argument(
        "--model",
        required=True,
        type=Path,
        help=(
            "path to the .litertlm artifact, or to a folder onnxruntime-genai loads (one holding "
            "genai_config.json, as `convert onnx` writes): measured through onnxruntime-genai on "
            "the execution provider its genai_config.json names, with --backend cpu for a cpu-* "
            "folder and --backend gpu for a cuda-* or webgpu-* one; or a folder `convert "
            "litertlm` or `convert onnx` wrote for a robot policy (SmolVLA, GR00T N1.7 or "
            "π0.5), scored by action, or one `convert litertlm`, `convert tflite` or "
            "`convert onnx` wrote for a Whisper (one precision's folder, or its "
            "model.litertlm or model.tflite), scored by word error rate"
        ),
    )
    verify.add_argument(
        "--reference",
        required=True,
        help=(
            "HF id or path of the float model to compare against (a robot policy: the folder "
            "tune wrote, or the policy directory it was converted from)"
        ),
    )
    verify.add_argument(
        "--reference-role",
        choices=[role.value for role in ReferenceRole],
        default=ReferenceRole.FLOAT_TWIN.value,
        help=(
            "what the reference is. float_twin (default): the same weights before conversion, "
            "so the difference is the conversion cost. untuned_base: a different checkpoint, so "
            "the difference confounds training with conversion and neither is attributed"
        ),
    )
    verify.add_argument(
        "--data", required=True, type=Path, help="held-out JSONL, or a VLA split.json from prepare"
    )
    verify.add_argument(
        "--limit",
        type=_positive,
        help="use only the first N examples (VLA: held-out episodes, offline part only)",
    )
    verify.add_argument(
        "--scorer",
        # `json-schema` is chosen by rows that give a `schema`, never by this flag.
        choices=sorted(
            {*(name for name in SCORERS if name != structured.SCORER), VLA_SCORER, STT_SCORER}
        ),
        help=(
            "what counts as correct. Without it, verify chooses from what it is given: rows "
            "whose targets are calls (objects with a 'name') are scored tool-call, rows whose "
            "targets are strings exact-text, rows that give a 'schema' json-schema, and a "
            "robot policy's export action; a file that mixes calls and strings is refused. "
            "Given, it must agree with the rows, or verify refuses before running anything. "
            "tool-call: the parsed call's operation name and every argument value match the "
            "target. exact-text: matches the target text once whitespace is collapsed; the "
            "generation must still contain every terminator the target ends with, counting "
            "repeats, and any terminator beyond that is ignored — for any task with one right "
            "answer and no structure inside it. action: a robot policy's "
            "LiteRT or ONNX export against the float policy -- action error offline, and task "
            "success in LIBERO's simulator in closed loop (Linux x86-64; on a Mac with Docker, "
            "for a SmolVLA policy, a smoke run of one episode per suite and side in a "
            "container, which adds that run to verify's time and measures no conversion cost)"
        ),
    )
    verify.add_argument(
        "--max-conversion-cost",
        type=_finite,
        help=(
            "fail if conversion costs more than this much exact match (VLA: task success). A "
            "threshold finer than "
            "the split's confidence interval returns inconclusive, not a verdict. For an "
            "embedding checkpoint: accuracy of the 10-shot centroid decider, every draw "
            "(default 0.01 there). A VLA smoke run that completed cannot apply it and ends "
            "failed_harness; one Docker could not run before its first episode ends unmeasured"
        ),
    )
    verify.add_argument(
        "--prompt-mode",
        choices=[mode.value for mode in PromptMode],
        help=(
            "how the prompt reaching the model is built. prerendered: the prompt already contains "
            "the declarations and every control token, and the runtime is told not to template it "
            "(--no-template). runtime_rendered: the runtime applies its own chat template. "
            "When --reference is a checkpoint tune trained, the mode tune recorded beside it "
            "is used and a different value here is refused. Otherwise, without this litetune "
            "reads --contract, and without that it infers the mode from the prompts and says so"
        ),
    )
    verify.add_argument(
        "--contract",
        type=Path,
        help=(
            "path to the bundle contract.json this model shipped with; its prompt_mode is the "
            "mode the checkpoint was trained for. Refused when it disagrees with the mode recorded "
            "beside --reference"
        ),
    )
    verify.add_argument(
        "--declarations",
        type=Path,
        help=(
            "tool declarations JSON, the same file bundle takes. Refused when its digest "
            "disagrees with the one recorded beside --reference, because a model measured "
            "against a different tool list than it trained on is measured on another task. "
            "Required when a runtime_rendered checkpoint recorded declarations: without them the "
            "model would be measured on a prompt lacking the tool list it learned, and the run is "
            "refused. A prerendered checkpoint's prompts carry the tool list already"
        ),
    )
    verify.add_argument(
        "--max-tokens",
        type=_positive,
        help=(
            "generation limit for the reference side (default 256). On the text path "
            "litetune passes no decoding flags to the device side, so there this bounds the "
            "reference only (the tool path and the constrained run of rows that give a schema "
            "do pass the device side an output-token limit); the manifest names that asymmetry "
            "and counts how many runtime generations end without a terminator. The pinned "
            "litert-lm does accept --top-k, --top-p, --temperature and --seed; wiring them "
            "through would close the gap"
        ),
    )
    verify.add_argument(
        "--backend",
        choices=(*CANDIDATE_BACKENDS, "npu"),
        default="cpu",
        help=(
            "backend for the converted model (default cpu). A robot policy's LiteRT file runs "
            "through LiteRT's CompiledModel on the accelerator named, with no CPU fallback, gpu "
            "in float32 (a π0.5 policy's on cpu or gpu); its ONNX folder on the "
            "CPU, a π0.5 one also on gpu, through ONNX Runtime's CUDA provider on Linux and its "
            "WebGPU plugin elsewhere, with no CPU fallback. A folder `convert onnx` wrote for a "
            "language model runs on the provider it was built for: cpu for a cpu-* folder, gpu "
            "for a cuda-* or webgpu-* one; litetune reads its GPU work from the kernel on macOS "
            "and from nvidia-smi on Linux, and runs a WebGPU folder on Linux where Vulkan lists "
            "a GPU. The rest is about a .litertlm. On gpu litetune passes "
            "--activation-data-type=fp32 itself (an option upstream calls experimental) and "
            "records what the bundle alone declares, since an app that passes no override gets "
            "that instead. litert-lm reports no device back; litetune reads whether its process "
            "did GPU work from the kernel on macOS, from the GPU engine counters of the adapter "
            "the runtime selected on Windows, and on Linux from the hardware adapter the runtime "
            "names on stderr together with nvidia-smi listing the process. It records the run as "
            "measured on the GPU only then, as selected when on Linux only the adapter was "
            "named, and otherwise as asked for. A GPU run whose runtime names a software "
            "adapter (llvmpipe and the like) fails the harness, and so does a finished GPU run "
            "on Linux that names none; on Ubuntu with an NVIDIA GPU, install "
            "libnvidia-gl-<driver version> and libegl1. On the text path a GPU split starts "
            "with one prompt and stops if it gets no answer within one prompt's budget; the tool "
            "path has no such check. An EmbeddingGemma 2 file runs on gpu on macOS, Windows and "
            "Linux, without the fp32 option, which its engine does not take; image verification "
            "gives its vision encoder gpu too unless its encoder constraints exclude it. A "
            "bge-small-en-v1.5 file runs on gpu too: its .litertlm on LiteRT-LM's GPU, its "
            "model.onnx on onnxruntime's WebGPU provider with the CPU fallback off. A "
            "language model's picture verification also selects vision from encoder constraints "
            "only; adapter "
            "constraints are recorded and left to LiteRT-LM. A cpu request is refused when the "
            "encoder allows only gpu, so pass --backend gpu and its safeguards apply. The backend "
            "given and both kinds of constraint are recorded; "
            "nothing litetune reads shows which device the vision encoder itself ran on. A "
            "decision bundle's "
            "option scoring runs on gpu there too, every row scored twice and the rows the two "
            "runs differ on five more times in a third run, keeping the scores most readings "
            "gave. MEASUREMENTS.md says which of these ran on which machine. Elsewhere both are "
            "refused on gpu, and so is a family that scores each option on an Engine of its own. "
            "This is not a torch device: the float reference resolves its own. npu: a file "
            "`convert litertlm --npu` wrote, on the NPU it was compiled for: an EmbeddingGemma 2 "
            "PTL or LNL file on this Windows machine's Intel NPU; an EmbeddingGemma 2 or LLM file "
            "for a Qualcomm SoC (an LLM file: generation, prompts the runtime renders, text "
            "answers or tool calls, rows that give a schema unconstrained; no decision checkpoint, "
            "pictures, audio clips or LoRA file) "
            "on the phone "
            "adb reaches -- the one ANDROID_SERIAL names when it is set, else the one device "
            "adb lists as ready. litetune never reserves a phone. A phone run builds litetune's "
            "runner APK from runners/android with Gradle (an Android SDK and a JDK 17 to 24), "
            "installs it, runs it with am instrument and removes what it put there"
        ),
    )
    verify.add_argument(
        "--calibration",
        type=Path,
        help=(
            "decision checkpoints: the calibration.jsonl prepare wrote. The temperature and the "
            "abstain threshold are fitted on it, never on --data"
        ),
    )
    verify.add_argument(
        "--lora-file",
        type=Path,
        help=(
            "a checkpoint trained with tune --delivery adapter: the .lora.tflite convert "
            "litertlm --for-base wrote. --model is then the base convert litertlm --lora-slots "
            "exported, and every session and conversation the runtime opens attaches this file "
            "(LiteRT-LM 0.21.0; the files measured ran on 0.20.0): for a decision its options "
            "are scored, otherwise its answers are generated and scored as a merged model's "
            "are, text, JSON by a schema (with its constrained run), tool calls, or Gemma 4 E2B's "
            "pictures or audio clips. Measured on the CPU only: "
            "--backend gpu and --backend npu are refused with it"
        ),
    )
    verify.add_argument(
        "--float-twin",
        type=Path,
        help=(
            "a decision checkpoint: a --recipe none export of the same checkpoint, whose "
            "per-token option scores are compared with the reference's and refused beyond the "
            "family's tolerance (1e-3 nats by default): the check that the runtime's scoring "
            "method is right on this runtime. Required for a family other than Gemma 3 text, the "
            "one the method was measured on without a twin. With --lora-file: the --recipe none "
            "export of the same slotted base, given the file too; it is compared with the "
            "reference token by token on a few held-out rows (their completions, for a generative "
            "checkpoint), which shows the base plus the file computes the merged function. "
            "Required for any checkpoint but a decision, and for a decision on a base with MLP "
            "slots, which convert litertlm --lora-slots exports by default"
        ),
    )
    verify.add_argument(
        "--engine-rows",
        type=_positive,
        default=DEFAULT_ENGINE_ROWS,
        help=(
            "decision checkpoints: how many held-out rows the runtime scores (default "
            f"{DEFAULT_ENGINE_ROWS}). The reference scores all of them; at 151 options a runtime "
            "decision took 7.2 s on four server CPU threads"
        ),
    )
    verify.add_argument(
        "--threads",
        type=_positive,
        default=None,
        help=(
            "decision and embedding checkpoints: the runtime's CPU threads (default "
            f"{DEFAULT_THREADS}; a VLA export: {OFFLINE_THREADS}, or every CPU where there are "
            "fewer, for the offline comparison, and every CPU of the machine shared among the "
            "closed loop's processes; given, it sets both). On a Mac whose CPU "
            "has SME2, or whose answer cannot be read, "
            "every LiteRT-LM CPU run uses one thread instead and the manifest says so; an "
            "embedding checkpoint's torch reference keeps this count"
        ),
    )
    verify.add_argument(
        "--train-data",
        type=Path,
        help=(
            "embedding checkpoints: the split the decider's examples are drawn from, k per option "
            "and all of them (default train.jsonl beside --data, where prepare writes it)"
        ),
    )
    verify.add_argument(
        "--base-litertlm",
        type=Path,
        help=(
            "embedding checkpoints: a local copy of Google's embeddinggemma-2-text-270m.litertlm "
            "(embeddinggemma-2-text-vision-440m.litertlm for a checkpoint tuned on images), "
            "checked by its sha256, measured on the same rows for the gain over it"
        ),
    )
    verify.add_argument(
        "--with-base",
        action="store_true",
        help=(
            "embedding checkpoints: download Google's file at the pinned revision (the 440m "
            "text-vision file for a checkpoint tuned on images) and measure the gain over it"
        ),
    )
    verify.add_argument(
        verify_rows.FLAG,
        type=Path,
        metavar="PATH",
        help=(
            "write every scored held-out row to PATH, one JSON object per line: its index, "
            "prompt and target, each side's answer (the text, and under tool-call the call it "
            "was read as), each side's verdict, whether the two agree, and candidate_wrong; for "
            "rows that give a schema, whether each answer conforms to it and the candidate's "
            "constrained reply. The "
            "rows stay in this file: the manifest records only its path, sha256 and counts, and "
            "the summary one line. A PATH that exists is refused before anything runs. The "
            "candidate's wrong rows: jq -c 'select(.candidate_wrong)' PATH. A decision "
            "checkpoint writes every held-out row, with candidate null where the runtime did not "
            "score it (see --engine-rows); an embedding checkpoint is refused, having no one "
            "answer per row"
        ),
    )
    verify.add_argument("--json", action="store_true", help="write the manifest to stdout")


def _add_prepare(sub) -> None:
    prep = sub.add_parser(
        "prepare",
        help="split a dataset and report every reason it might not be measurable",
        description=(
            "Read a raw JSONL dataset, profile it, and write a content-keyed train/held-out "
            "split; or split a LeRobot dataset by episode for a robot policy; or, with "
            "--base-model a Whisper, split speech rows (a 16 kHz WAV clip and its transcript) by "
            f"group or clip. Runs before anyone books a GPU. {STAGE_EXIT_CODE_HELP}"
        ),
    )
    prep.add_argument(
        "--data",
        required=True,
        type=Path,
        help="raw JSONL dataset, or a LeRobot dataset (a directory or a Hub id), split by episode",
    )
    prep.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help=(
            "where the splits are written: a new or empty folder, or one an earlier prepare "
            "wrote, whose files it replaces only while they are the ones it recorded; any other "
            "is refused. A link given here is followed once; a link below it is refused"
        ),
    )
    prep.add_argument(
        "--context-length",
        type=int,
        help=(
            "text rows: required, the binding context window: pass the smaller of "
            "export.context_length and train.max_seq_length. Rows that do not fit are named, "
            f"never truncated. Image rows (--base-model {EMBEDDING_MODEL}) have no text to "
            "measure and refuse it"
        ),
    )
    prep.add_argument("--seed", type=int, default=0, help="split seed (with the file's content)")
    prep.add_argument("--heldout-fraction", type=float, default=0.2)
    prep.add_argument(
        "--heldout-size",
        type=int,
        help=(
            "number of held-out rows; rows kept on one side (a group, a repeated prompt, a "
            "picture) can make it another, which the report says"
        ),
    )
    prep.add_argument(
        "--calibration-fraction",
        type=float,
        help=(
            "decision rows only: the share of rows set aside to fit the temperature and the "
            "abstain threshold on (default 0.1)"
        ),
    )
    prep.add_argument(
        "--calibration-size", type=int, help="decision rows only: exact number of calibration rows"
    )
    prep.add_argument(
        "--min-heldout-examples",
        type=int,
        default=PrepareRequest.min_heldout_examples,
        help="below this the split is flagged as too small to read differences off",
    )
    prep.add_argument(
        "--tokenizer",
        help=(
            "HF id whose tokenizer measures example lengths, as the sequence tune trains: the "
            "prompt through its chat template, the completion and the ending tune appends. "
            "Defaults to --base-model's for a language model, and another one beside "
            "--base-model is refused. "
            "Without either no example is measured against the context window and that check "
            "reports could_not_check. Refused for image rows, which have no text"
        ),
    )
    prep.add_argument("--tokenizer-revision", help="revision of --tokenizer")
    prep.add_argument(
        "--declarations",
        type=Path,
        help=(
            "tool declarations JSON, the same file bundle takes. A row whose target names a "
            "tool the declarations do not offer is rejected, rather than teaching a call the "
            "prompt never offers, and so is one whose arguments contradict its declaration; "
            "so is a call in a completion the row gives, where the call format is known. "
            "Without it no row is checked against a tool list"
        ),
    )
    prep.add_argument(
        "--questions",
        type=Path,
        help=(
            "the decision the rows are trained for: one question, its type (choice, noul or "
            "score), its options in order with optional descriptions, and an optional "
            'none_option for rows labelled null. Each row is {"prompt": <the state>, '
            '"label": <option id>}, rendered into the prompt flutter_edge_ai\'s '
            "createDecider (2.9.6, experimental) scores. Rows with labels and no completions "
            "are decisions without it too, asked a generic question about their sorted labels. "
            "For --base-model "
            f"{EMBEDDING_MODEL} a row may instead be an image row, "
            '{"image": <a PNG or JPEG file, relative to --data or absolute>, "label": <option '
            "id>}; the file is checked and copied into the split, and a rows file is all image "
            'rows or all text rows. A choice question about pictures may add "mirror": '
            '[["left", "right"]] to train each picture\'s horizontal mirror too, the paired '
            'options exchanged on the copy ([] flips without exchanging); no "mirror", no copies. '
            'Any row may carry "group": <string>; the rows of a group stay '
            "in one split, and a group is placed by its name and --seed alone, so rows files "
            "prepared with one seed agree on where a shared group goes, except a group the report "
            "names as placed to fill an empty split"
        ),
    )
    prep.add_argument(
        "--base-model",
        help=(
            "the model this split is for, resolved the way convert and bundle resolve it. It "
            "decides how a tool-call target is spelled: litetune records that per family and "
            "refuses a family whose calls it has never measured, rather than rendering "
            "FunctionGemma's format for everyone. Its tokenizer measures the rows unless "
            "--tokenizer names the same model, and tune's checks of calls and tool channels "
            "run here. Without it a tool-call target is rendered in FunctionGemma's format, "
            "and the report says that format was assumed. "
            "A row that gives a schema is spelled one way for every family"
        ),
    )
    prep.add_argument("--json", action="store_true", help="write the report to stdout")


def _add_tune(sub) -> None:
    tune = sub.add_parser(
        "tune",
        help="supervised fine-tuning, with the loss on the completion only",
        description=(
            "Fine-tune inside the pinned training environment. Training completing is not "
            f"evidence: a run that scored nine times worse than its base finished cleanly with a "
            f"lower loss. --model {EMBEDDING_MODEL} or {BGE_SMALL_EN_V15.model} trains an "
            "embedding model for a choice "
            "--decision instead: on text rows with its measured "
            f"recipe, on image rows ({EMBEDDING_MODEL}) with a recipe litetune has measured on "
            "one dataset; --epochs, --learning-rate, --batch-size, --seed and (text rows "
            "only) --max-seq-length set those recipes' values, and the other LLM flags are "
            "refused; "
            "--tasks trains several image decisions into one fine-tune, one head each. "
            "--data a split.json prepare wrote from a LeRobot dataset trains a SmolVLA policy, "
            "or a local GR00T N1.7 or π0.5 policy directory given as --model, with LeRobot's "
            "lerobot-train, full or LoRA (merged). "
            "--data a split.json prepare wrote with a Whisper as --base-model trains that "
            "Whisper on the speech rows, LoRA merged by default. "
            f"{STAGE_EXIT_CODE_HELP}"
        ),
    )
    tune.add_argument("--model", required=True, help="HF id or path of the base checkpoint")
    tune.add_argument(
        "--data", type=Path, help="training JSONL, or a VLA split.json (trains a LeRobot policy)"
    )
    tune.add_argument("--output-dir", required=True, type=Path)
    tune.add_argument(
        "--tasks",
        type=Path,
        help=(
            f"only with --model {EMBEDDING_MODEL} and image rows: a JSON object "
            '{"tasks": [{"name": ..., "data": ..., "decision": ...}, ...]} of decisions trained '
            "into one fine-tune, one head each; data is a train.jsonl prepare wrote, decision the "
            "decision.json beside it, paths relative to the file. Each question's mirror comes "
            "from its decision.json. --data, --decision and --heldout are refused with it"
        ),
    )
    tune.add_argument(
        "--heldout",
        type=Path,
        help=(
            "only with an embedding --model: the held-out split the discarded head is "
            "scored on; default heldout.jsonl beside --data, where prepare writes it"
        ),
    )
    tune.add_argument(
        "--vision-tokens",
        type=int,
        choices=list(VISION_TOKENS),
        help=(
            f"image splits of --model {EMBEDDING_MODEL} only, and required for them: at most "
            "how many vision tokens each image becomes, the budget the model is tuned at (the "
            "processor keeps the aspect ratio, so an image may take fewer). Give the runtime the "
            f"same budget in the application, flutter_edge_ai's "
            f"{VISION_TOKENS_SETTING.format(n='N')}, whose default is {APP_VISION_TOKENS}"
        ),
    )
    # The LLM-only flags below default to None, not to their values, so that the
    # embedding path can tell a flag that was given from one that was not and
    # refuse it rather than ignore it. `_tune` fills in `TuneRequest`'s defaults.
    tune.add_argument(
        "--method",
        choices=list(METHODS),
        help="default full, which refuses --lora-rank, --lora-alpha, --lora-dropout and "
        "--adapter-targets; lora on CUDA or a Mac's GPU holds the base in 4 bits (QLoRA) per "
        "--quantized-base",
    )
    tune.add_argument("--revision", help="pin the base checkpoint's revision")
    tune.add_argument(
        "--prompt-mode",
        choices=[mode.value for mode in PromptMode],
        help=(
            "how this run builds its prompts, which is the convention the checkpoint will expect "
            "for the rest of its life. prerendered: the prompt carries the declarations and every "
            "control token, and the serving runtime must not template it. runtime_rendered: the "
            "prompt is bare text and the runtime applies its own chat template. Without it tune "
            "reads the training prompts: a turn opened as the chat template writes it (marker, "
            "role, separator) in every prompt means prerendered, in none runtime_rendered, and "
            "a split with both is refused, naming a row of each. A declared mode any prompt "
            "contradicts is refused too unless --force-prompt-mode, because calling a model in "
            "the wrong one produces a fluent wrong answer rather than an error"
        ),
    )
    tune.add_argument(
        "--force-prompt-mode",
        action="store_true",
        help=(
            "train in --prompt-mode even though the training prompts contradict it. The check "
            "reads control tokens and cannot see how your application calls the model; the "
            "report records that it was overridden"
        ),
    )
    tune.add_argument(
        "--declarations",
        type=Path,
        help=(
            "tool declarations JSON, the same file bundle takes. Their digest is recorded "
            "beside the checkpoint, so verify reads what this run trained against rather than "
            "being told it. Without it no declaration turn is rendered into the training "
            "prompt, which a family whose runtime renders declarations refuses for a "
            "runtime_rendered split that trains calls"
        ),
    )
    tune.add_argument(
        "--decision",
        type=Path,
        help=(
            "the decision.json prepare wrote beside a decision split. Every text row is checked "
            "to be that decision rendered around a state, every image row to name one of its "
            "options and a picture in the split that matches its digest, and the decision is "
            "recorded beside the checkpoint, where convert, verify and bundle read it"
        ),
    )
    tune.add_argument(
        "--learning-rate",
        type=float,
        help="default is per method: 1e-5 for full, 2e-4 for lora (VLA: 1e-4 for full; for lora, "
        "1e-3 on SmolVLA and 1e-4 on GR00T N1.7; π0.5: 2.5e-5 for both; Whisper: 1e-5 for full, "
        "1e-3 for lora; an embedding model: 2e-5)",
    )
    tune.add_argument(
        "--epochs",
        type=float,
        help="default 1; a part of an epoch is rounded up to whole optimiser steps "
        "(VLA: 20,000 steps; GR00T N1.7: 10,000; π0.5: 30,000; Whisper: 5; an embedding model: "
        "2, whole epochs only, 3 with --tasks)",
    )
    tune.add_argument(
        "--batch-size",
        type=int,
        help="default 8 (VLA: 64; GR00T N1.7: 32; π0.5: 64; Whisper: 16; an embedding model: 8, "
        "16 on an image split)",
    )
    tune.add_argument(
        "--micro-batch-size",
        type=int,
        help=(
            "examples per forward pass while accumulating one optimiser batch; defaults to "
            "--batch-size on CPU/CUDA and 1 on MPS (VLA and Whisper: the whole batch; a VLA "
            "micro-batch divides the batch)"
        ),
    )
    tune.add_argument(
        "--max-seq-length",
        type=int,
        help=(
            "default 1024 (an embedding model: 128, text splits only; a VLA or Whisper run "
            "refuses it and says why)"
        ),
    )
    tune.add_argument("--seed", type=int, help="default 0")
    tune.add_argument("--lora-rank", type=int, help="default 16 (VLA: 64; π0.5: 16)")
    tune.add_argument("--lora-alpha", type=int, help="default 32 (VLA: 64; π0.5: 8)")
    tune.add_argument(
        "--lora-dropout", type=float, help="default 0.05 (a VLA run refuses it and says why)"
    )
    tune.add_argument(
        "--quantized-base",
        choices=QUANTIZED_BASE_CHOICES,
        help=(
            "with --method lora on CUDA or a Mac's GPU: hold the frozen base in 4 bits (NF4, as "
            "QLoRA does) while the adapter trains. auto, the default, does so only when the "
            "base's weights do not fit the GPU in the dtype the run trains in (on a Mac, "
            "Metal's recommended working set); nf4 always, for a base that fits and runs out of "
            "memory on long rows; none never. Measured where both fit, 4 bits scored lower"
        ),
    )
    tune.add_argument(
        "--adapter-targets",
        choices=("attention", "all"),
        help=(
            "with --delivery adapter: all (the default) trains the seven projections, for a base "
            "with MLP slots, which convert litertlm --lora-slots exports by default; attention "
            "trains q, k, v and o, which fit any slotted base, including one exported with "
            "--lora-slot-targets attention. Gemma 4 E2B's, Nemotron 3.5 Bolt E2B's, LFM2's and "
            "LFM2.5's bases are "
            "attention-only: their default is attention, and all is refused"
        ),
    )
    tune.add_argument(
        "--delivery",
        choices=list(DELIVERIES),
        help=(
            "default merged. adapter: adapt the seven projections (q, k, v and o with "
            "--adapter-targets attention, and on Gemma 4 E2B, Nemotron 3.5 Bolt E2B, LFM2 and "
            "LFM2.5) and keep the "
            "adapter for LiteRT-LM's session-level "
            "LoRA (convert litertlm --lora-slots builds the base). The run records the revision "
            "it loaded, which convert litertlm --for-base matches to the base's: pass --revision "
            "to pin one, or train from a Hugging Face cache snapshot directory; a directory of "
            "your own names none and is refused"
        ),
    )
    # `choices`, not just a default: spec.py's `DTYPES` excludes float16
    # because a 270M model's loss goes to NaN in it while bfloat16 holds. The
    # spec file was closed and this line was not, so the path everyone actually
    # uses stayed open to the one value the design refuses.
    #
    # No default here: leaving it out is "not declared", and the default is
    # decided once the device is known (`tune.decide_dtype`) -- bfloat16, or
    # on mps float32, the dtype the float reference loads at. Only that default
    # has had a guarded MPS training run; neither dtype has an MPS quality
    # result. The report records which, and what was declared.
    tune.add_argument(
        "--dtype",
        choices=sorted(DTYPES),
        help=(
            "default bfloat16, or float32 when training on Apple's GPU (mps): the dtype the "
            "float reference loads at; only that default has had a guarded MPS training run, "
            "and neither dtype has an MPS quality result. The report records what was declared "
            "and what the run trained in. GR00T and π0.5: float32 or bfloat16, default the "
            "policy's; Whisper and an embedding model: float32 only"
        ),
    )
    tune.add_argument("--attn-implementation", help="default eager")
    tune.add_argument(
        RESUME_FLAG,
        action="store_true",
        help=(
            "continue a run that stopped (a crash, a kill, the timeout) from the checkpoint it "
            f"left in <output-dir>/checkpoint/, written at every epoch end and every "
            f"{CHECKPOINT_EVERY} optimiser steps. Give the stopped run's arguments again: a "
            "checkpoint whose run differs in anything that decides training (model and what it "
            "resolved to, revision, method, device, dtype, hyperparameters, prompt mode, "
            "declarations or decision, split, litetune version, training script) is refused, "
            "naming each difference. Without it a checkpoint there is refused, not overwritten. "
            "A run writes only into an --output-dir that is new, empty, or one an earlier tune "
            "marked as its own, and replaces the outputs that tune recorded there. LLM runs only"
        ),
    )
    # None, resolved per path: the LLM and embedding paths take `TuneRequest.timeout_s`, the VLA
    # path its own `vla_tune.DEFAULT_TIMEOUT_S`.
    tune.add_argument(
        "--timeout-s",
        type=int,
        default=None,
        help=f"default {TuneRequest.timeout_s} (VLA: 86400)",
    )
    tune.add_argument(
        "--no-provision",
        action="store_true",
        help=(
            "do not build the pinned training environment; use it as it is. Without it the first "
            "run installs torch and transformers, which takes minutes and needs the network"
        ),
    )
    tune.add_argument("--json", action="store_true", help="write the report to stdout")


def _convert_shared(
    model_help: str,
    timeout_help: str,
    provision_help: str,
    train_metrics_help: str,
    output_dir_help: str = "one directory per recipe",
) -> argparse.ArgumentParser:
    """The flags both formats of `convert` read, defined here once and given to each subcommand
    as a parent. Five take their help text from the format: what --model may name, the
    timeout's default, the environment provisioned, what the base model is used for and what
    the output directory holds differ between them."""
    shared = _Parser(add_help=False)
    shared.add_argument("--model", required=True, help=model_help)
    shared.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help=output_dir_help,
    )
    shared.add_argument("--train-metrics", type=Path, help=train_metrics_help)
    shared.add_argument(
        "--base-model",
        help=(
            "what this checkpoint was fine-tuned from, when `--model` is a local directory "
            "and there is no `--train-metrics` to read it out of"
        ),
    )
    shared.add_argument("--timeout-s", type=int, default=None, help=timeout_help)
    shared.add_argument("--no-provision", action="store_true", help=provision_help)
    shared.add_argument("--json", action="store_true", help="write the report to stdout")
    return shared


def _onnx_recipe(value: str) -> str:
    """`convert onnx --recipe`: a recipe the builder builds, or why not."""
    value = value.strip()
    problem = onnx_recipe_problem([value])
    if problem:
        raise argparse.ArgumentTypeError(problem)
    return value


# A Whisper's whole convert, `stt_litert.DEFAULT_TIMEOUT_S` and `stt_onnx.DEFAULT_TIMEOUT_S`,
# written out so the help does not import either (`tests/test_cli.py` ties them).
WHISPER_TIMEOUT_S = 28800


def _add_convert_onnx(formats) -> None:
    convert = formats.add_parser(
        "onnx",
        parents=[
            _convert_shared(
                "path of a local checkpoint directory (a Hub id is not downloaded here)",
                f"seconds each recipe's build may run (default {ONNX_TIMEOUT_S}; a SmolVLA "
                f"policy's export {VLA_ONNX_TIMEOUT_S}, a GR00T N1.7 policy's "
                f"{GROOT_ONNX_TIMEOUT_S}, a π0.5 policy's {PI05_ONNX_TIMEOUT_S}; a Whisper's "
                f"whole build, its int4 training included, {WHISPER_TIMEOUT_S}). When given, it "
                "also bounds int4-tuned's GPTQ step and its tuning, each; without it they have no "
                "time limit. Provisioning an "
                f"environment has its own budget, {PROVISION_TIMEOUT_S} s",
                "do not build the pinned onnx-export environment (vla for a SmolVLA policy, "
                "vla-groot for a GR00T N1.7 one, vla-pi05 for a π0.5 one); use it as it is. "
                "Without it the first run installs the toolchain, which takes minutes and needs "
                "the network",
                "the `metrics.json` a `tune` run wrote: the base model it names is the "
                "checkpoint's identity, checked against its config.json. Pass `--base-model` "
                "instead if you did not train here",
                "one directory per execution provider and recipe, <provider>-<recipe>",
            )
        ],
        help="checkpoint to the folders onnxruntime-genai loads, one per provider and recipe; a "
        "robot policy to an ONNX graph per recipe",
        description=(
            f"A local checkpoint directory of {ONNX_ACCEPTED} as the folders onnxruntime-genai "
            "loads (genai_config.json, model.onnx -- for a picture model also vision.onnx and "
            "embeddings.onnx -- the tokenizer files and a convert.json), built by "
            "onnxruntime-genai 0.20.0's model builder (for SmolVLM2 and InternVL3 its decoder, "
            "the rest in litetune's own layout; for Gemma 4 and Nemotron 3.5 Bolt, Microsoft's "
            "mobius exporter, whose folder holds decoder/, embedding/, vision_encoder/ and, for a "
            "checkpoint that takes audio, audio_encoder/) for each --recipe and each execution "
            "provider it works on -- the CPU, CUDA and WebGPU -- into <output-dir>/<provider>-"
            "<recipe>/; its genai_config.json opens the session on that provider. "
            "`litetune verify --model <folder>` measures it, with --backend gpu for a cuda-* or "
            "webgpu-* folder. A robot policy's directory (SmolVLA) is exported instead as one "
            "ONNX graph per recipe -- fp32, fp16 (float16 weights), int8 (8-bit MatMulNBits "
            "weights, computed in int8 at accuracy_level 4) or int4 (MatMulNBits, by GPTQ on the "
            "split a tune output records, else on prepare's default split of the training dataset "
            "the policy names) -- into "
            "<output-dir>/<recipe>/; a GR00T N1.7 policy's as five graphs per recipe, embed, "
            "vision, llm, head_prefix and head_step; a π0.5 policy's as four, embed, vision, "
            "prefix and step, the denoising loop run by the host; a GR00T or π0.5 policy's int4 "
            "by GPTQ graph by graph, each graph calibrated on the activations of the graphs "
            "before it already quantized. "
            "A Whisper's (tiny, base or small) is exported as an encoder and a decoder per "
            "provider and precision, fp32, fp16, int8 or int4, into <output-dir>/<provider>-"
            "<precision>/. "
            "A bge-small-en-v1.5 fine-tune is exported as one graph per recipe, token ids and "
            "attention mask to the normalised sentence_embedding, with its tokenizer files and a "
            "convert.json, into <output-dir>/<recipe>/. "
            f"{STAGE_EXIT_CODE_HELP}"
        ),
    )
    convert.add_argument(
        "--recipe",
        action="append",
        type=_onnx_recipe,
        metavar="{" + ",".join(ONNX_RECIPES) + "}",
        help=(
            "a precision to build; repeat it. There is no default, except for a "
            "bge-small-en-v1.5 fine-tune, which builds all four. int4 is k_quant with the "
            "lm_head at int8. Built for every provider it works on: fp32 for the CPU and WebGPU "
            "(the builder's CUDA fp32 graph does not load), fp16 for CUDA and WebGPU (the CPU "
            "fails on it), int8 and int4 for all three. int4-tuned is int4's graph with its "
            "integers by GPTQ and its scales, norms and biases tuned on a GPU toward the float "
            "model's answers; without a GPU it is refused before anything runs (language models "
            "only). What a recipe costs is verify's to say"
        ),
    )


def _add_convert(sub) -> None:
    formats = sub.add_parser(
        "convert",
        help="checkpoint to .litertlm bundles (convert litertlm) or onnxruntime-genai folders "
        "(convert onnx); a Whisper to .litertlm, bare .tflite or onnxruntime-genai folders; a "
        "robot policy "
        "to LiteRT or ONNX files",
        description=(
            "Convert a checkpoint into one artifact per recipe. The format is a subcommand: "
            f"{CONVERT_FORMATS}. A robot policy takes both: SmolVLA as one LiteRT file for "
            "LiteRT's CompiledModel or one ONNX graph per recipe, GR00T N1.7 as four LiteRT "
            "graphs or five ONNX graphs per recipe, π0.5 as four of either. A Whisper takes "
            "all three: one .litertlm per precision, holding a LiteRT graph with two "
            "signatures, encode and decode; that graph as a bare model.tflite per precision "
            "(convert tflite); or an "
            "onnxruntime-genai folder per provider and precision."
        ),
    ).add_subparsers(dest="format", parser_class=_Parser, metavar="{litertlm,onnx,tflite}")
    no_provision = (
        "do not build the pinned export environment (and, with --npu, the NPU compiler's: "
        "npu-llm, npu-qualcomm, npu-intel or npu-vla); use them as they are. Without it the "
        "first run installs the toolchain, which takes minutes and needs the network"
    )
    timeout = (
        f"seconds the conversion may run (default {ExportRequest.timeout_s}, or "
        f"{EXPORT_SECONDS_PER_WEIGHT_GB} per GB of a local checkpoint's weights when that is more, "
        f"and {HUB_EXPORT_TIMEOUT_S} for a Hub id, never under {BASE_TIMEOUT_S} with --lora-slots; "
        f"{GRAFT_TIMEOUT_S} for an embedding checkpoint's graft). For the int4 block-32 recipes, "
        "when given, it also bounds the GPTQ step, int4-tuned's tuning and the bundle check, "
        "each; without it they "
        "have no time limit, and a GPTQ step it ends exports nothing for the recipe rather than "
        "rounded int4 in its place. With --npu, for an embedding checkpoint it also bounds "
        f"each SoC's compile (default {NPU_TIMEOUT_S}); for an LLM checkpoint it bounds the whole "
        f"run, the export and every SoC's compile (default {NPU_LLM_TIMEOUT_S}). A SmolVLA "
        f"policy's export and its NPU compile: default {VLA_NPU_TIMEOUT_S} each; a GR00T N1.7 "
        f"policy's export: default {GROOT_TIMEOUT_S}; a π0.5 policy's: default "
        f"{PI05_TIMEOUT_S}; a Whisper's whole conversion, its int4 training included: default "
        f"{WHISPER_TIMEOUT_S}. Provisioning an "
        f"environment has its own budget, {PROVISION_TIMEOUT_S} s"
    )
    train_metrics = (
        "the `metrics.json` a `tune` run wrote. `--model` is a directory after training, "
        "and a directory carries no identity — so without this the per-family export "
        "flags have nothing to key on and are silently not applied, which is how a "
        "FunctionGemma bundle ends up typed gemma3 with no tool-call channel. "
        "Pass `--base-model` instead if you did not train here"
    )
    convert = formats.add_parser(
        "litertlm",
        parents=[
            _convert_shared("HF id or path of the checkpoint", timeout, no_provision, train_metrics)
        ],
        help="checkpoint to .litertlm, one artifact per candidate recipe; a robot policy to "
        "LiteRT files per recipe",
        description=(
            "Sweep quantization recipes and report what each one produced. A produced file is "
            "not a verified model: run `litetune verify` on each artifact against held-out data. "
            "Each bundle is then repacked with prefer_activation_type=fp32 on its prefill/decode "
            "section: without it the Android GPU backend computes in F16 and answers wrong while "
            "reporting success (measured on one Snapdragon Galaxy S24, 20 rows: <pad> floods and "
            "3/20 right tool names on litert-lm 0.16.1, 8/20 replies with no text and no call on "
            "0.18.0, against 20/20 with the key). The repack changes one metadata string and no "
            "bytes of the model; a bundle that could not be repacked is kept, named in the "
            "report, and gets the F16 default on the GPU in an app that passes no activation "
            "type. "
            "--json records what each bundle carries as exports[].gpu_activation. "
            "A robot policy's directory (SmolVLA) is exported instead as one LiteRT file per "
            "recipe for LiteRT's CompiledModel, model.tflite in <output-dir>/<recipe>/, where "
            "fp16, int8 and int4 stand for the policy path's own recipes (docs/formats.md); a "
            "GR00T N1.7 policy's as four graphs per recipe, embed.tflite, vision.tflite, "
            "llm.tflite and head.tflite; a π0.5 policy's as embed.tflite, vision.tflite, "
            "prefix.tflite and head.tflite. "
            "A Whisper's (tiny, base or small) is exported per precision, fp32, fp16, int8 or "
            "int4, as <output-dir>/<precision>/model.litertlm: one LiteRT graph with two "
            "signatures, encode and decode, its speech-to-text metadata and the checkpoint's "
            "tokenizer, with the tokenizer and processor files beside it. "
            f"{STAGE_EXIT_CODE_HELP}"
        ),
    )
    convert.add_argument(
        "--recipe",
        action="append",
        metavar="NAME",
        help=(
            "a quantization recipe to sweep; repeat it. There is no default: the toolchain's own "
            f"choice cost 0.024 exact match. A defensible minimum is {list(MEASURED_RECIPES)}. "
            "A precision name stands for a recipe: "
            + ", ".join(f"{alias} = {recipe}" for alias, recipe in RECIPE_ALIASES.items())
            + "; the report records both. litetune also defines "
            + "; ".join(
                f"{r.name} ({r.describes})".replace("%", "%%") for r in DEFINED_RECIPES.values()
            )
            + ". int4-tuned is int4's file with its scales, norms and biases tuned on a GPU toward "
            "the "
            "float model's answers; without a GPU it is refused before anything runs "
            "(language models only). With --npu, a language model takes int8 (the default: "
            "dynamic_wi8_afp32, then "
            "A16W8) or int4 (int4 channelwise FULLY_CONNECTED weights under int16 activations; "
            "measured to break a tuned gemma-3-270m-it, the report says how), one per run, and a "
            "SmolVLA policy only fp16, its default. "
            "With --lora-slots the precision names are not taken: a slotted base takes the "
            "recipe names its own list gives. A bge-small-en-v1.5 fine-tune is exported from its "
            "checkpoint in fp32, fp16, int8 and int4 when no --recipe is given, or in the "
            "precisions given"
        ),
    )
    convert.add_argument(
        "--externalize-embedder",
        action=argparse.BooleanOptionalAction,
        # `None`, not `True`: the default belongs to `ExportRequest`, and a
        # `True` here reached `plan_export` looking exactly like a flag the user
        # had typed -- so `report.json` credited them with it and the "added by
        # litetune, required by gemma-4" line was never printed.
        default=None,
        help=(
            "write the tied embedding as its own section (default: on). Required for Gemma 4, "
            "and every artifact this project has measured but MEASUREMENTS.md's one-table rows "
            "was exported with it -- on "
            "Gemma-3-270M the embedding is over 60%% of the parameters, so the same model is "
            "286 MB without it and 457 MB with it, and two exports differing in it cannot be "
            "compared on .litertlm size at all. Defaulting it off meant a plain `convert litertlm` "
            "produced an artifact structurally unlike every size in the catalogue. "
            "`--no-externalize-embedder` turns it off: the language model then holds one table "
            "that the lookup and the projection both read, and an int4 recipe rounds that table "
            "to nearest and computes the other weights with GPTQ"
        ),
    )
    convert.add_argument(
        "--flag",
        action="append",
        metavar="FLAG",
        default=[],
        help=(
            "an extra flag passed to the exporter verbatim; repeat it. Write it attached, "
            "--flag=--some_exporter_flag=value, so argparse does not read it as one of ours. "
            "Flags this model family requires are added automatically and named in the report. "
            "--flag=--experimental_use_mixed_precision pre-empts the fp32 repack: it writes "
            "prefer_activation_type=fp32_fp16 and also runs a graph pass, so the bundle is no "
            "longer the one the CPU figures describe; the report records it as fp32_fp16"
        ),
    )
    convert.add_argument(
        "--weights",
        choices=WEIGHT_MODES,
        help=(
            "embedding checkpoints only (a `tune --model google/embeddinggemma-2` output): how "
            "the fine-tune's weights are quantized into Google's file. int8: both graphs int8; "
            f"int4: both int4, Google's own size (default {DEFAULT_WEIGHTS}; for a checkpoint "
            f"tuned on images {IMAGE_DEFAULT_WEIGHTS}, whose vectors stayed closer to the "
            "float32 fine-tune's in the one image measurement)"
        ),
    )
    convert.add_argument(
        "--npu",
        action="append",
        choices=(*NPU_SOCS, *VLA_NPU_SOCS, *INTEL_SOCS),
        metavar="SOC",
        help=(
            "on Linux x86-64 (Debian packages libc++1 and libatomic1, and libvulkan1 for an "
            "LLM; the first run downloads Qualcomm's QAIRT). An LLM checkpoint of a measured "
            "family and size (gemma-3-270m-it, Qwen3-0.6B, Qwen2.5-0.5B-Instruct, MiniCPM5-1B), "
            "with --calibration-data: a generation bundle compiled for this SoC through "
            "litert-torch's npu_export, into <output-dir>/npu-<SOC>/model.litertlm with its own "
            "convert.json, instead of the CPU/GPU bundles; one export serves every SoC, so a "
            "failure stops all of them; a decision checkpoint is refused (the NPU executor rolls "
            "back one token only). An embedding checkpoint, with --weights int8: also compile the "
            "graft's text encoder ahead of time for this Qualcomm SoC, into "
            "<output-dir>/int8-npu-<SOC>/model.litertlm with its own convert.json; repeat for "
            "more SoCs. Every SoC is compiled, a failed compile included, and publishing starts "
            "only when all have compiled; a failure while publishing one stops the ones after "
            "it, and the report says which were published. verify --backend npu runs such a "
            "file on the phone adb reaches; a file compiled this way for SM8750 ran on one phone, "
            "no other SoC's on any. An "
            "embedding checkpoint tuned on images: the same compile, spliced into Google's "
            "text-vision file for the SoC in place of its text encoder, everything else of "
            "that file kept; no such file has run on a device. "
            f"One of {', '.join(NPU_SOCS)}. {', '.join(VLA_NPU_SOCS)} (a SmolVLA policy, on Linux "
            "x86-64, or on a Mac in a Linux x86-64 container where Docker runs): the policy "
            "compiled in float16 for that robot board's NPU, into "
            "<output-dir>/npu-<SOC>/model.tflite with its own convert.json. PTL or LNL (an "
            "embedding checkpoint, on Windows x86-64 with Python 3.12 to 3.14): the int8 graft's "
            "text encoder compiled for that Intel NPU -- RMSNorm rewritten to stay inside "
            "float16, ai-edge-litert 2.5.0 and "
            "ai-edge-litert-sdk-intel 2.5.0 in a stage environment of their own, weight "
            "sharing, NPUW_ONLINE_PIPELINE=NONE -- and packed into "
            "<output-dir>/int8-npu-<SOC>/model.litertlm; the machine needs no NPU of its own. "
            "For a checkpoint tuned on images, PTL splices it into Google's PTL text-vision "
            "file, LNL compiles the vision encoder too. verify --backend npu runs it on the "
            "Windows machine with that NPU"
        ),
    )
    convert.add_argument(
        "--calibration-data",
        type=Path,
        help=(
            "LLM checkpoints: the training JSONL `prepare` wrote. With --npu: half the "
            "calibration prompts are its prompts, half long prompts packed from its examples up "
            "to the longest prompt the bundle serves (--cache-length minus 128 for the reply); "
            "the report names the calibrated length range, and longer prompts are outside it. "
            "Without --npu, for the int4 block-32 recipes (int4, dynamic_wi4b32_emb8_afp32, "
            "dynamic_wi4b32_afp32): the rows GPTQ calibrates the int4 weights on, 256 of them "
            "drawn at random; by default the training split `tune` recorded beside the "
            "checkpoint, an LFM2.5-VL, SmolVLM2 or InternVL3 row with its picture; for a "
            "checkpoint with no tune record beside it, general text (wikitext-2 and C4); with a "
            "record whose split is not here, or fewer than 16 usable rows, rows the model "
            "writes itself -- except for an LFM2.5-VL, SmolVLM2 or InternVL3 checkpoint trained "
            "on pictures, which is never calibrated on text: with no rows with their pictures "
            "its int4 recipes export nothing, and with fewer than 16 they fail. With "
            "--lora-slots (recipe dynamic_wi4b32_afp32): the rows the shared "
            "base is calibrated on, best the union of the training splits of the tasks its "
            "adapters are for; without it, rows the model writes itself. A VLA policy (SmolVLA, "
            "pi0.5, GR00T N1.7), for int4: the split.json `prepare` wrote, whose training "
            "episodes give the frames GPTQ calibrates on. Without it, the split `tune` recorded "
            "beside a tune output; for a policy that is no tune output, the split `prepare` "
            "makes with its defaults from the dataset the policy's train_config.json names. "
            "Where none of these gives a split, int4 is not written and the other recipes are. "
            "A split given here that cannot be read is an error: the run stops before it "
            "converts anything"
        ),
    )
    convert.add_argument(
        "--cache-length",
        type=int,
        default=None,
        help=(
            f"LLM checkpoints with --npu only: the NPU bundle's KV-cache length (default "
            f"{DEFAULT_CACHE_LENGTH}, the only one measured); a multiple of 128 from 256 to 4096"
        ),
    )
    convert.add_argument(
        "--base-litertlm",
        type=Path,
        help=(
            "embedding checkpoints only: a local copy of Google's "
            "embeddinggemma-2-text-270m.litertlm, checked by its sha256; without it the file is "
            "downloaded at the pinned revision. The graft writes into it for a checkpoint tuned "
            "on images too, before the splice into the 440m file (--base-litertlm-440m)"
        ),
    )
    convert.add_argument(
        "--base-litertlm-440m",
        type=Path,
        help=(
            "embedding checkpoints tuned on images only: a local copy of Google's "
            "embeddinggemma-2-text-vision-440m.litertlm, checked by its sha256; without it the "
            "file is downloaded at the pinned revision. The graft's text tower is spliced into "
            "it, and its vision tower is kept as Google's"
        ),
    )
    convert.add_argument(
        "--lora-slots",
        type=int,
        metavar="RANK",
        help=(
            "export a base for LiteRT-LM's session-level LoRA: --model's weights, with LoRA inputs "
            "of this rank on prefill and decode (one of "
            f"{list(SLOT_RANKS)}; {DEFAULT_SLOT_RANK} matches tune's --lora-rank). --model is "
            "the Hub id the adapters are trained on, or its Hugging Face cache snapshot directory "
            "(.../models--<org>--<name>/snapshots/<revision>) to export at that revision; a tuned "
            "checkpoint is refused. FunctionGemma "
            "and Gemma 3 270M/1B export through litert-torch's Gemma 3 builder; Qwen 3, Qwen 2.5, "
            "MiniCPM5, Qwen 3.5, LFM2, LFM2.5, Gemma 4 E2B and Nemotron 3.5 Bolt E2B through "
            "export_hf, as convert litertlm does, with "
            "the slots added in its process (the two E2B bases also carry the vision and audio "
            "encoders). "
            "0: the same exporter without slots, for a tuned checkpoint too: the merged twin a "
            "base and adapter are compared with"
        ),
    )
    convert.add_argument(
        "--lora-slot-targets",
        choices=("attention", "all"),
        help=(
            "with --lora-slots: all (the default) gives q, k, v and o slots, the ones LiteRT-LM "
            "names, and the MLP's gate, up and down under attention slot names with indices past "
            "the last layer, which a stock LiteRT-LM 0.20.0 binds by name and size (undocumented; "
            "recorded in the base's litetune.lora_base section); attention gives the four alone. "
            "Gemma 4 E2B, Nemotron 3.5 Bolt E2B, LFM2 and LFM2.5 are attention-only: their default "
            "is attention, and all "
            "is refused"
        ),
    )
    convert.add_argument(
        "--for-base",
        type=Path,
        metavar="LITERTLM",
        help=(
            "write the adapter in --model (a tune --delivery adapter run's adapter/ directory) as "
            "the <task>.<8hex>.lora.tflite this base's slots take, checked against its "
            "litetune.lora_base section: the base model the adapter names, and from the record "
            "it carries (litetune-adapter.json, or the run's model/litetune.json beside it) its "
            "revision, delivery and adapter digest; an adapter with neither is refused"
        ),
    )
    convert.add_argument(
        "--kv-cache-length",
        type=int,
        help=(
            "with --lora-slots: the KV cache the base is exported with "
            f"(default {DEFAULT_KV_CACHE_LENGTH})"
        ),
    )
    _add_convert_onnx(formats)
    _add_convert_tflite(formats)


def _add_convert_tflite(formats) -> None:
    names = _tflite_family_names()
    convert = formats.add_parser(
        "tflite",
        parents=[
            _convert_shared(
                "HF id or path of the checkpoint",
                "seconds the conversion may run (default: the family's own, as for "
                f"`convert litertlm`; a Whisper's whole conversion, its int4 training included, "
                f"{WHISPER_TIMEOUT_S})",
                "do not build the pinned export environment; use it as it is. Without it the "
                "first run installs the toolchain, which takes minutes and needs the network",
                "the `metrics.json` a `tune` run wrote. Pass `--base-model` instead if you did "
                "not train here",
                "one directory per precision, <precision>/model.tflite",
            )
        ],
        help=f"checkpoint to a bare .tflite folder per precision ({names})",
        description=(
            "Write a checkpoint as bare LiteRT files, one folder per precision holding "
            "model.tflite and what the family's runtime reads beside it, for an app that loads "
            f"a .tflite with LiteRT's CompiledModel rather than a .litertlm. Families: {names}. "
            "A Whisper is written at fp32, fp16, int8 or int4 as <output-dir>/<precision>/"
            "model.tflite, the graph `convert litertlm` packs into its .litertlm, from the same "
            "export and the same trained int4 weights, with the checkpoint's tokenizer and "
            "processor files beside it. "
            "Any other checkpoint is refused before anything runs. `litetune verify --model "
            f"<folder>` measures what it wrote. {STAGE_EXIT_CODE_HELP}"
        ),
    )
    convert.add_argument(
        "--recipe",
        action="append",
        metavar="NAME",
        help="a precision to write; repeat it. Which ones a family takes is the family's",
    )
    convert.add_argument(
        "--calibration-data",
        type=Path,
        help="the rows a family's int4 calibrates on, where it reads any",
    )


def _add_bundle(sub) -> None:
    bundle = sub.add_parser(
        "bundle",
        help="assemble the deliverable: model + declarations + contract + report",
        description=(
            "A model file on its own is not a deliverable. This writes the model, the tool "
            "declarations, the calling contract and the report into one directory. "
            f"{BUNDLE_EXIT_CODE_HELP}"
        ),
    )
    bundle.add_argument("--output-dir", required=True, type=Path)
    bundle.add_argument(
        "--model", required=True, type=Path, help=".litertlm file or checkpoint dir"
    )
    bundle.add_argument(
        "--declarations",
        type=Path,
        help=(
            "tool declarations JSON, for a tool-calling model. Required, except for a decision "
            "or a structured-output model, for which it is refused, and refused with --lora-file: "
            "when --verify-manifest measured a decision, the bundle carries its decision section "
            "instead, if verify passed or was inconclusive; when it measured rows that give a "
            "schema, the contract carries the schema"
        ),
    )
    bundle.add_argument(
        "--prompt-mode",
        choices=[mode.value for mode in PromptMode],
        help=(
            "how this model must be called. Taken from --train-metrics, which records the mode "
            "training used, and a different value here is refused; needed only without a training "
            "record. Never defaulted: a runtime cannot infer it, both conventions are in the "
            "field, and the wrong one is a fluent wrong answer"
        ),
    )
    bundle.add_argument("--base-model", required=True, help="the checkpoint this started from")
    bundle.add_argument(
        "--base-model-revision",
        required=True,
        help="its revision; a bundle whose starting weights are unrecorded cannot be reproduced",
    )
    bundle.add_argument(
        "--wire-convention",
        choices=[w.value for w in WireConvention],
        help=(
            "the order this model's tool declarations were rendered in. Two conventions are in "
            "the field for the same model -- an app that renders the declarations itself may keep "
            "declaration order, as flutter_gemma before core 1.8.4 did; the jinja template inside "
            "the .litertlm sorts them -- and they disagree for every declaration with more than "
            "one property. "
            "Measured twice on the base "
            "checkpoint, choosing wrong costs a resolved 0.019-0.036 exact match, and the "
            "failure is a wrong argument value rather than a reordered one. Left unset the "
            "bundle records that it does not know, which is the honest answer and not a default"
        ),
    )
    bundle.add_argument("--context-length", type=int)
    bundle.add_argument(
        "--adapter",
        type=Path,
        help=(
            "the LoRA weights this run produced (`<tune output>/adapter`). "
            "`merge_and_unload()` is one-way, so an adapter left outside the bundle is "
            "gone the first time the training directory is cleaned up"
        ),
    )
    bundle.add_argument("--stop-token", action="append", default=[], metavar="TOKEN")
    bundle.add_argument(
        "--train-metrics",
        type=Path,
        help=(
            "training metrics JSON. Its recorded turn terminator becomes the contract's "
            "stop token unless --stop-token says otherwise, so the bundle declares what the "
            "model was trained to emit rather than what someone remembered to type"
        ),
    )
    bundle.add_argument("--note", action="append", default=[], help="a note for the contract")
    bundle.add_argument(
        "--status",
        choices=[status.value for status in RunStatus],
        help=(
            "the run's status, carried in rather than decided here: bundling re-measures nothing. "
            "Read from --verify-manifest when one is given, otherwise inconclusive. Beside a "
            "manifest it may repeat verify's status or record a worse one, not a better one"
        ),
    )
    bundle.add_argument(
        "--verify-manifest",
        type=Path,
        help=(
            "a `litetune verify --json` manifest whose measurements and status "
            "this bundle carries; --model must be the file (or ONNX folder) it measured"
        ),
    )
    bundle.add_argument(
        "--lora-file",
        type=Path,
        help=(
            "the .lora.tflite verify --lora-file measured, with --model the base it was "
            "measured on: writes a copy of the file carrying what verify measured through it "
            "-- for a decision, the decision and its calibration (when verify passed or was "
            "inconclusive); for any other task, the prompt mode, the tool declarations' digest "
            "and the scorer, and for rows that give a schema the schema, its digest and the "
            "constrained run -- and the base build it was verified on. "
            "The base is not copied: one base serves every adapter"
        ),
    )
    bundle.add_argument("--json", action="store_true", help="write the report to stdout")


def _add_towers(sub) -> None:
    towers = sub.add_parser(
        "towers",
        help="write a .litertlm without its vision or audio sections, or with another's",
        description=(
            "Google's Gemma 4 E2B CPU/GPU bundle carries its vision and audio towers as "
            "sections of their own. --drop writes a copy without the ones named, chosen by "
            "section type and model type; --add writes a copy with the ones named taken from "
            "--from, after checking that each added adapter writes as many values per token "
            "as the bundle's embedder, that the metadata kept is Gemma 4's and names each "
            "added tower's start token, and that every token string and id it names is the "
            "same piece, of the same type, at the same id in both tokenizers. Either way the "
            "copy is read back, every section byte for byte, before it is put at --output. "
            "The work directory beside --output needs about the bundle's size plus the "
            "result's, and the donor's size on top with --add. What the model answers is not "
            "checked here; run `litetune verify` on the result. Exit codes: 0 written, 4 "
            "refused or not written, or written but its --json report could not be delivered."
        ),
    )
    towers.add_argument("--model", required=True, type=Path, help="the .litertlm to read")
    what = towers.add_mutually_exclusive_group(required=True)
    what.add_argument(
        "--drop",
        action="append",
        choices=sorted(TOWER_SECTIONS),
        help="a tower to drop; repeat for both",
    )
    what.add_argument(
        "--add",
        action="append",
        choices=sorted(TOWER_SECTIONS),
        help="a tower to add from --from; repeat for both",
    )
    towers.add_argument(
        "--from",
        dest="donor",
        type=Path,
        help="with --add: the .litertlm whose tower sections are taken",
    )
    towers.add_argument(
        "--metadata-from-donor",
        action="store_true",
        help=(
            "with --add: replace the bundle's whole LlmMetadata with the donor's, byte for "
            "byte. That changes its prompt template, its stop tokens and its model type, which "
            "selects the runtime's model-specific code paths, and every other field the two "
            "differ in; the report lists each the builder's text form shows. Refused when the "
            "two differ in max_num_tokens "
            "or kv_cache_init_value, which LiteRT-LM's NPU executor reads, or in the settings "
            "of a tower the bundle keeps. Needed when the bundle's own metadata is not Gemma "
            "4's or names no start token for a tower's input"
        ),
    )
    towers.add_argument(
        "--output", required=True, type=Path, help="the new .litertlm; must not exist yet"
    )
    towers.add_argument(
        "--no-provision",
        action="store_true",
        help="fail instead of provisioning the runtime environment the builder runs in",
    )
    towers.add_argument("--json", action="store_true", help="write the report to stdout")


# ---------------------------------------------------------------------------
# Shared plumbing
# ---------------------------------------------------------------------------


def _stream() -> EventStream:
    """Progress on stderr, rendered for a person. Nothing here prints directly."""
    events = EventStream(stream=sys.stderr, echo_json=False)
    events.subscribe(TerminalRenderer(sys.stderr))
    return events


# Set when stdout's reader closed the pipe. `main` acts on it; nothing else does.
_BROKEN_PIPE = False


def _write(payload: dict[str, Any], lines: Sequence[str], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
        return
    for line in lines:
        _say_out(line)


def _say_out(line: str) -> None:
    """Print one line of a human summary, spelling what stdout cannot encode as an escape.

    A summary carries `→` and `—`, and paths and labels from the user's own
    data. Redirected to a file or a pipe on Windows, stdout is "the system
    locale encoding (i.e. the ANSI codepage)" (`sys.stdout`, Python's
    documentation), and its error handler there is `surrogateescape`
    (`PyConfig.stdio_errors`), which round-trips undecodable bytes and nothing
    else. So `prepare > log.txt` raised `UnicodeEncodeError` on the `→` -- a
    `ValueError`, which `_report` does not catch -- and a run that had written
    its split exited "could not check". The escape is what CPython's own
    `sys.displayhook` writes in this case, and the handler `sys.stderr`
    "always uses" (the same `PyConfig` entry), which is why the progress lines
    on stderr never raised. `--json` needs none of this: `json.dumps` escapes
    everything outside ASCII.
    """
    print(_encodable(line, sys.stdout))


def _encodable(line: str, stream: object) -> str:
    """`line`, with what `stream` cannot encode as a backslash escape."""
    encoding = getattr(stream, "encoding", None)
    if not encoding:
        return line
    try:
        line.encode(encoding, getattr(stream, "errors", None) or "strict")
    except UnicodeEncodeError:
        return line.encode(encoding, "backslashreplace").decode(encoding)
    return line


def _report(payload: dict[str, Any], render: Callable[[], Sequence[str]], as_json: bool) -> bool:
    """Write the result. Never raises; returns whether it was delivered.

    Three faults used to reach `main`'s catch-all and come back as exit 4 --
    "could not check" -- for runs that had completed:

    * a `KeyError` in a summariser, because the summary was evaluated as an
      argument to `_write` and so ran before the exit code was returned;
    * `litetune verify --json | head`, which closes the pipe;
    * any write failure at all.

    None says anything about the model. The distinctions that do matter:

    * a **closed pipe** is the reader's choice (`| head`), so it is absorbed and
      the verdict stands;
    * a **failed write** with `--json` loses the deliverable -- the manifest
      *is* the output there -- so the caller is told, and exits accordingly.

    The first version flushed nothing, so `print`'s buffer meant the pipe was
    only touched at interpreter exit, outside the guard: the fix never fired for
    a payload under a pipe buffer, which is every real manifest. `flush()` here
    is what makes the guard reachable.
    """
    try:
        lines = render()
    except Exception:  # noqa: BLE001 - a rendering fault must not restate the verdict
        logger.exception("could not render the summary; the payload is unaffected")
        lines = [
            f"status: {payload.get('status') or payload.get('outcome') or 'unknown'}",
            "  (summary unavailable)",
        ]
    try:
        _write(payload, lines, as_json)
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader went away on purpose. Record it so `main` can silence the
        # interpreter's own exit-time flush -- that belongs at process scope,
        # not in a helper a library caller may have imported.
        global _BROKEN_PIPE
        _BROKEN_PIPE = True
        return True
    except OSError:
        logger.exception("could not write the result to stdout")
        # Only `--json` loses something by this. The human summary is a
        # rendering of a verdict the exit code already carries; the manifest is
        # the deliverable, and a run whose manifest never landed has not been
        # reported. The docstring claimed this distinction before the code made
        # it, which is the same overclaim this tool exists to catch.
        return not as_json
    return True


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


# `verify`'s flags a Whisper run does not read: recorded as not applied, as the VLA path does.
_NOT_FOR_STT_VERIFY = (
    ("prompt_mode", "--prompt-mode"),
    ("contract", "--contract"),
    ("declarations", "--declarations"),
    ("calibration", "--calibration"),
    ("float_twin", "--float-twin"),
    ("lora_file", "--lora-file"),
    ("train_data", "--train-data"),
    ("base_litertlm", "--base-litertlm"),
    ("max_tokens", "--max-tokens"),
    ("engine_rows", "--engine-rows"),
)
# A flag above whose parser default is not None: given when it differs from that default, as
# verify.py reads it.
_STT_VERIFY_DEFAULTS: dict[str, object] = {"engine_rows": DEFAULT_ENGINE_ROWS}


def _verify_stt(args: argparse.Namespace) -> int:
    """`verify` of a converted Whisper against its checkpoint (`stt_verify`), chosen by what
    --model and --reference are, not by a flag."""
    from litetune import stt_verify

    if args.scorer not in (None, stt_verify.SCORER):
        raise stt_verify.SttVerifyError(
            f"--scorer {args.scorer}: a Whisper's transcripts are scored by {stt_verify.SCORER}"
        )
    if args.reference_role != ReferenceRole.FLOAT_TWIN.value:
        raise stt_verify.SttVerifyError(
            "--reference-role: a Whisper run compares the file with the checkpoint it was "
            "converted from (float_twin)"
        )
    request = stt_verify.SttVerifyRequest(
        model=args.model,
        reference=args.reference,
        data=args.data,
        backend=args.backend,
        limit=args.limit,
        max_conversion_cost=args.max_conversion_cost,
        with_base=args.with_base,
        threads=args.threads,
        dump_rows=args.dump_rows,
        not_applicable=tuple(
            flag
            for name, flag in _NOT_FOR_STT_VERIFY
            if getattr(args, name, None) not in (None, _STT_VERIFY_DEFAULTS.get(name))
        ),
    )
    run = stt_verify.run_stt_verify(request, _stream())
    code = EXIT_CODES[Status(run.status)]
    delivered = _report(run.manifest, lambda: stt_verify.summarise(run.manifest), args.json)
    return code if delivered else EXIT_CODES[Status.ERROR]


def _verify(args: argparse.Namespace) -> int:
    from litetune import stt_verify

    if stt_verify.is_stt_run(args.model, args.reference):
        return _verify_stt(args)
    events = _stream()
    request = VerifyRequest(
        model=args.model,
        reference=args.reference,
        data=args.data,
        limit=args.limit,
        reference_role=ReferenceRole(args.reference_role),
        scorer=args.scorer,
        max_conversion_cost=args.max_conversion_cost,
        prompt_mode=PromptMode(args.prompt_mode) if args.prompt_mode else None,
        contract=args.contract,
        declarations=args.declarations,
        backend=args.backend,
        calibration=args.calibration,
        float_twin=args.float_twin,
        lora_file=args.lora_file,
        engine_rows=args.engine_rows,
        threads=args.threads,
        train_data=args.train_data,
        base_litertlm=args.base_litertlm,
        with_base=args.with_base,
        dump_rows=args.dump_rows,
        # `is not None`, not truthiness: `--max-tokens 0` is a request this
        # cannot honour, and silently substituting the default would report a
        # limit the run did not use.
        decode=(
            replace(GREEDY, max_tokens=args.max_tokens) if args.max_tokens is not None else GREEDY
        ),
    )
    result = run_verify(request, events=events)
    # The exit code is the verdict; the summary is a rendering of it. Computing
    # the summary as an argument to `_write` put a KeyError in a formatter on
    # the path to `main`'s catch-all, where it became exit 4 -- "could not
    # check" -- for a run that had passed. Those two must never be confused,
    # which is the whole subject of this tool.
    code = result.exit_code
    delivered = _report(result.manifest, lambda: summarise(result.manifest), args.json)
    return code if delivered else EXIT_CODES[Status.ERROR]


def _mapping(value: object) -> dict:
    """A mapping, whatever arrived.

    `summarise` reads a document it did not build -- a manifest from an older
    version, a hand-edited file, a different tool. A list where an object was
    expected used to raise `AttributeError` through to `main`'s catch-all and
    come back as exit 4.
    """
    return value if isinstance(value, dict) else {}


def _num(value: object, *, signed: bool = False) -> str:
    """Format a number that a manifest may not carry.

    Total by construction: `summarise` reads a document it did not build, and a
    missing key here used to raise through to `main`'s catch-all and change the
    run's exit code.
    """
    if not isinstance(value, int | float) or isinstance(value, bool):
        return "?"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def summarise_decision(manifest: dict) -> list[str]:
    """A decision checkpoint's result: what it answers, how well on each side, at what cost."""
    lines = [f"status: {manifest.get('status')}", *warning_lines(manifest.get("limitations"))]
    decision = _mapping(manifest.get("decision"))
    asked = _mapping(decision.get("decision"))
    fit = _mapping(decision.get("fit"))
    options = asked.get("options")
    count = (len(options) if isinstance(options, list) else 0) + (
        1 if asked.get("none_option") else 0
    )
    line = f"  decision: {asked.get('type', '?')}, {count} options"
    if fit:
        line += f", temperature {_num(fit.get('temperature'))}"
        below = fit.get("abstain_below")
        if isinstance(below, int | float) and not isinstance(below, bool):
            # Not `_num`: four decimals printed 0.99995 as 1.0000.
            line += f", abstain below {calibration.threshold_text(below)} ({fit.get('rule')})"
        elif below is not None:
            line += f", abstain below ? ({fit.get('rule')})"
    lines.append(line)
    measurements = _mapping(manifest.get("measurements"))
    for side, label in (("reference", "reference"), ("candidate", "runtime")):
        block = _mapping(measurements.get(side))
        if not block:
            continue
        text = (
            f"  {label:<9}  accuracy {_num(block.get('accuracy'))} "
            f"(n={block.get('in_scope_rows', '?')} in scope)"
        )
        if block.get("coverage") is not None:
            text += (
                f", answers {_num(block.get('coverage'))}, error on answered "
                f"{_num(block.get('error_on_answered'))}"
            )
        if block.get("out_of_scope_rejected") is not None:
            text += f", out-of-scope rejected {_num(block.get('out_of_scope_rejected'))}"
        lines.append(text)
    quality = _mapping(manifest.get("quality"))
    if quality.get("available"):
        lines.append(
            f"  runtime against reference on {quality.get('rows', '?')} rows: same top option "
            f"{_num(quality.get('argmax_agreement'))}, same answer (abstentions included) "
            f"{_num(quality.get('answer_agreement'))}, mean KL {_num(quality.get('mean_kl'))}"
        )
    cost = _mapping(manifest.get("cost"))
    if cost:
        lines.append(
            f"  cost: {_num(cost.get('ms_per_decision_median'))} ms per decision (median), "
            f"{cost.get('options', '?')} options, mode {cost.get('mode')}, "
            + (
                "on the GPU backend"
                if cost.get("backend") == "gpu"
                else f"{cost.get('threads', '?')} threads, {cost.get('cpu') or 'CPU not reported'}"
            )
        )
    for check in _mapping(manifest.get("checks")).get("checks") or []:
        check = _mapping(check)
        if check.get("outcome") != "passed":
            lines.append(f"  {check.get('outcome')}: {check.get('name')} — {check.get('detail')}")
    for text in cost_warnings(manifest.get("limitations"))[1]:
        lines.append(f"  note: {text}")
    return lines


def scorer_lines(scorer: object) -> list[str]:
    """How the scorer was chosen: by `--scorer`, or by what verify was given."""
    record = _mapping(scorer)
    name, chosen_by = record.get("name"), record.get("chosen_by")
    if name is None or not chosen_by:
        return []
    if chosen_by == BY_FLAG:
        return [f"  scorer: {name}, chosen by --scorer"]
    return [f"  scorer: {name}, chosen from the data: {chosen_by}"]


def summarise(manifest: dict) -> list[str]:
    """The human-readable result. Every number printed carries n and its interval."""
    rows_line = verify_rows.pointer(manifest.get("rows_file"))
    rows_lines = [rows_line] if rows_line else []
    if _mapping(manifest.get("scorer")).get("name") == SCORER:
        return summarise_decision(manifest) + rows_lines
    if _mapping(manifest.get("scorer")).get("name") == EMBEDDING_SCORER:
        return summarise_embedding_verify(manifest) + rows_lines
    if _mapping(manifest.get("scorer")).get("name") == VLA_SCORER:
        return summarise_vla_verify(manifest) + scorer_lines(manifest.get("scorer")) + rows_lines
    status = manifest.get("status")
    lines = [
        f"status: {status}",
        *warning_lines(manifest.get("limitations")),
        *scorer_lines(manifest.get("scorer")),
    ]
    onnx = _mapping(_mapping(manifest.get("harness")).get("onnx"))
    if onnx:
        lines.append(
            f"  onnx folder: {onnx.get('family')}, {onnx.get('recipe')}"
            if onnx.get("convert_json_matches")
            else f"  onnx folder: {onnx.get('report_problem')}"
        )
    reference_engine = _mapping(
        _mapping(_mapping(manifest.get("measurements")).get("reference")).get("engine")
    )
    if reference_engine.get("mps_out_of_memory") is not None:
        lines.append(
            "  float reference: MPS ran out of memory; it was started again on the CPU from "
            "the first prompt"
        )

    quality = _mapping(manifest.get("quality"))
    if quality.get("available"):
        for side in ("candidate", "reference"):
            block = _mapping(quality.get(side))
            exact = _mapping(block.get("exact_match"))
            lines.append(
                f"  {side:<9}  exact match {_num(exact.get('value'))} "
                f"±{_num(exact.get('ci95'))} (n={exact.get('n', '?')})"
            )
            if "schema_valid" in block:
                # Structured output: no operation/argument split; its own two.
                valid = _mapping(block.get("schema_valid"))
                fields = _mapping(block.get("field_accuracy"))
                field_text = (
                    f"{_num(fields.get('value'))} (n={fields.get('n', '?')})"
                    if fields.get("available")
                    else f"unavailable — {fields.get('reason')}"
                )
                lines.append(
                    f"  {'':<9}  schema-valid {_num(valid.get('value'))}, fields {field_text}"
                )
                continue
            name = _mapping(block.get("name_accuracy"))
            args_ = _mapping(block.get("argument_accuracy"))
            arg_text = (
                f"{_num(args_.get('value'))} ±{_num(args_.get('ci95'))}"
                if args_.get("available")
                else f"unavailable — {args_.get('reason')}"
            )
            lines.append(f"  {'':<9}  operation {_num(name.get('value'))}, arguments {arg_text}")
    else:
        lines.append(f"  quality: not measured — {quality.get('reason')}")

    # Structured output's second run: the candidate with every reply held to
    # the schema. Said either way, so a reader never has to guess it ran.
    constrained = _mapping(_mapping(manifest.get("structured_output")).get("constrained"))
    if constrained.get("available"):
        held = _mapping(constrained.get("candidate"))
        exact = _mapping(held.get("exact_match"))
        valid = _mapping(held.get("schema_valid"))
        cost = _mapping(constrained.get("conversion_cost"))
        lines.append(
            f"  constrained to the schema: exact match {_num(exact.get('value'))} "
            f"±{_num(exact.get('ci95'))} (n={exact.get('n', '?')}), schema-valid "
            f"{_num(valid.get('value'))}; against the reference {_num(cost.get('value'))} "
            f"{interval_text(cost) or '±' + _num(cost.get('ci95'))}"
        )
        if constrained.get("held_all") is False:
            lines.append(f"  {'':<9}  did not hold — {constrained.get('held')}")
        for gate in manifest.get("gates") or []:
            if gate.get("name") == "constraint_effect" and gate.get("outcome") == "failed":
                lines.append(
                    f"  {'':<9}  loses {_num(-gate['value'])} of exact match against the same "
                    f"model unconstrained ({gate['lost']} replies lost, {gate['gained']} gained)"
                )
    elif constrained.get("applicable") is False:
        reason = str(constrained.get("reason")).removeprefix("not applicable: ")
        lines.append(f"  constrained to the schema: not applicable — {reason}")
    elif constrained.get("applicable") is True:
        lines.append(f"  constrained to the schema: could not check — {constrained.get('reason')}")
    elif constrained:
        # A manifest from before the run said whether it applied.
        lines.append(f"  constrained to the schema: not measured — {constrained.get('reason')}")

    # On the tool path the candidate line above is the grammar-off run. Both
    # modes are printed with what each one is, because "candidate" alone would
    # leave the reader to guess which of two numbers it was.
    selection = _mapping(_mapping(manifest.get("harness")).get("tool_path_selection"))
    if selection:
        lines.append(f"  path: {'tool path' if selection.get('tool_path') else 'text path'}")
    tool_path = _mapping(manifest.get("tool_path"))
    for mode, meaning, state in (
        ("unconstrained", "grammar off: the candidate above, the runtime's default", "grammar off"),
        ("constrained", "grammar on: what an application that enables it gets", "grammar on"),
    ):
        block = _mapping(_mapping(tool_path.get("modes")).get(mode))
        if block.get("available") is False:
            # Not "the candidate above": when a mode was not measured, no
            # candidate line was printed for it.
            lines.append(f"  {state}: not measured — {block.get('reason')}")
            continue
        exact = _mapping(_mapping(block.get("score")).get("exact_match"))
        if exact:
            lines.append(
                f"  {meaning}: {_num(exact.get('value'))} ±{_num(exact.get('ci95'))} "
                f"(n={exact.get('n', '?')})"
            )
    grammar = _mapping(tool_path.get("grammar_effect"))
    if grammar.get("available"):
        # The number is grammar off minus grammar on, so its sign alone reads
        # backwards: say which way the grammar moved the score.
        value = grammar.get("value") or 0
        resolved = "" if grammar.get("resolved") else "  (unresolved at this sample size)"
        if value > 0:
            moved = f"lowered the score by {_num(value)}"
        elif value < 0:
            moved = f"raised the score by {_num(-value)}"
        else:
            moved = "did not change the score"
        lines.append(
            f"  grammar_effect: the grammar {moved} "
            # Raised is stated as minus the value, so its interval is the negated one.
            f"{interval_text(grammar, negated=value < 0) or '±' + _num(grammar.get('ci95'))}"
            f"{resolved}"
        )

    for name, value in _mapping(manifest.get("attribution")).items():
        if not isinstance(value, dict):
            continue
        if value.get("available"):
            resolved = "" if value.get("resolved") else "  (unresolved at this sample size)"
            lines.append(
                f"  {name}: {_num(value.get('value'), signed=True)} "
                f"{interval_text(value) or '±' + _num(value.get('ci95'))}{resolved}"
            )
        else:
            lines.append(f"  {name}: unavailable — {value.get('reason')}")

    decision = _mapping(_mapping(manifest.get("harness")).get("prompt_mode_decision"))
    if decision:
        lines.append(
            f"  prompt mode: {decision.get('prompt_mode', '?')} ({decision.get('source', '?')})"
        )

    # Printed beside the score, never folded into it: a model that reasons on
    # most rows is still scored on the answers that follow.
    measurements = _mapping(manifest.get("measurements"))
    reasoning = []
    for side in ("candidate", "reference"):
        removed = _mapping(_mapping(measurements.get(side)).get("reasoning_removed"))
        if removed:
            unclosed = removed.get("generations_with_unclosed_reasoning")
            reasoning.append(
                f"{side} {removed.get('generations_with_reasoning', '?')} of "
                f"{removed.get('over_generations_that_ran', '?')}"
                + (f" ({unclosed} never closed)" if unclosed else "")
            )
    if reasoning:
        lines.append(f"  reasoning removed before scoring: {', '.join(reasoning)}")
    lines.extend(rows_lines)

    for limitation in cost_warnings(manifest.get("limitations"))[1]:
        lines.append(f"  note: {limitation}")
    if status != Status.PASSED.value:
        lines.append("  this model is not verified; see the manifest for what was and was not run")
    return lines


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def _token_counter(args: argparse.Namespace) -> HuggingFaceTokenCounter | None:
    """The tokenizer `prepare` counts with, in the environment that can load it.

    google/embeddinggemma-2's tokenizer is counted in EMBED_TRAIN, at the
    pinned revision: TRAIN's transformers predates the model
    (`envs.EMBED_TRAIN`). A split for that model counted with another
    tokenizer would measure rows the model never sees, and is refused.

    For any other `--base-model` the same holds: `tune` trains with the base's
    own tokenizer, so another `--tokenizer` is refused, and none given takes the
    base's. EmbeddingGemma 2 is the exception to the default: its image rows
    take no tokenizer (`prepare.IMAGE_FLAGS_FOR_TEXT`).
    """
    family = family_of(args.base_model)
    if family is not None and family.model != EMBEDDING_MODEL:
        # Another embedding model: its own tokenizer at its pinned revision, counted in the
        # environment that trains it, with its special tokens, whether --tokenizer names it
        # or not.
        if args.tokenizer not in (None, family.model):
            raise PrepareError(
                f"--tokenizer {args.tokenizer}: a split for {family.model} is measured with its "
                "own tokenizer; pass that one, or none"
            )
        if args.tokenizer_revision not in (None, family.revision):
            raise PrepareError(
                f"--tokenizer-revision {args.tokenizer_revision}: {family.model} is trained at "
                f"{family.revision}; leave it out or pass that one"
            )
        return HuggingFaceTokenCounter(
            model=family.model,
            revision=family.revision,
            env=envs.EMBED_TRAIN,
            special_tokens=True,
        )
    if args.base_model == EMBEDDING_MODEL and args.tokenizer not in (None, EMBEDDING_MODEL):
        raise PrepareError(
            f"--tokenizer {args.tokenizer}: a split for {EMBEDDING_MODEL} is measured with its "
            "own tokenizer; pass that one, or none"
        )
    if args.base_model is not None and args.tokenizer not in (None, args.base_model):
        raise PrepareError(
            f"--tokenizer {args.tokenizer} and --base-model {args.base_model}: `tune` trains "
            "with the base model's own tokenizer, so lengths counted with another one are not "
            "the lengths it trains. Leave out --tokenizer to count with the base's"
        )
    if args.tokenizer is None and args.base_model not in (None, EMBEDDING_MODEL):
        return HuggingFaceTokenCounter(model=args.base_model, revision=args.tokenizer_revision)
    if args.tokenizer is None:
        return None
    if args.tokenizer != EMBEDDING_MODEL:
        return HuggingFaceTokenCounter(model=args.tokenizer, revision=args.tokenizer_revision)
    if args.tokenizer_revision not in (None, EMBEDDING_REVISION):
        raise PrepareError(
            f"--tokenizer-revision {args.tokenizer_revision}: {EMBEDDING_MODEL} is trained at "
            f"{EMBEDDING_REVISION}; leave it out or pass that one"
        )
    return HuggingFaceTokenCounter(
        model=EMBEDDING_MODEL,
        revision=EMBEDDING_REVISION,
        env=envs.EMBED_TRAIN,
        # Only the embedding path measures one text with its specials; the LLM
        # path adds `prepare.SEQUENCE_OVERHEAD_TOKENS` to a count without them.
        special_tokens=args.base_model == EMBEDDING_MODEL,
    )


def _prepare(args: argparse.Namespace) -> int:
    if looks_like_lerobot_dataset(args.data):
        return _prepare_vla(args)
    if args.base_model is not None and stt_dataset.is_stt_model(args.base_model):
        return _prepare_stt(args)
    events = _stream()
    counter = _token_counter(args)
    request = PrepareRequest(
        data=args.data,
        output_dir=args.output_dir,
        context_length=args.context_length,
        seed=args.seed,
        heldout_fraction=args.heldout_fraction,
        heldout_size=args.heldout_size,
        min_heldout_examples=args.min_heldout_examples,
        tokens=counter,
        tokenizer_revision=args.tokenizer_revision,
        declarations=args.declarations,
        base_model=args.base_model,
        questions=args.questions,
        calibration_fraction=args.calibration_fraction,
        calibration_size=args.calibration_size,
    )
    result = prepare(request, events=events)
    delivered = _report(result.as_dict(), lambda: summarise_prepare(result), args.json)
    if not delivered:
        # The report is the deliverable when `--json` is on, and a run whose
        # result could not be written has not been reported.
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def _prepare_vla(args: argparse.Namespace) -> int:
    """`prepare --data <LeRobot dataset or Hub id>`: an episode-level split (`vla_prepare`).

    Chosen by what `--data` is, not by a flag. The LLM-only flags are refused by name.
    """
    from litetune import vla_prepare

    given = [
        flag
        for name, flag in (
            ("context_length", "--context-length"),
            ("tokenizer", "--tokenizer"),
            ("tokenizer_revision", "--tokenizer-revision"),
            ("declarations", "--declarations"),
            ("questions", "--questions"),
            ("base_model", "--base-model"),
            ("calibration_fraction", "--calibration-fraction"),
            ("calibration_size", "--calibration-size"),
        )
        if getattr(args, name) is not None
    ]
    if given:
        raise vla_prepare.VlaPrepareError(
            f"{', '.join(given)}: --data is a LeRobot dataset, split by episode; "
            "these flags apply to JSONL rows only"
        )
    request = vla_prepare.VlaPrepareRequest(
        data=str(args.data),
        output_dir=args.output_dir,
        seed=args.seed,
        heldout_fraction=args.heldout_fraction,
        heldout_size=args.heldout_size,
        min_heldout_examples=args.min_heldout_examples,
    )
    result = vla_prepare.run_vla_prepare(request, _stream())
    if not _report(result.as_dict(), lambda: vla_prepare.summarise(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def _prepare_stt(args: argparse.Namespace) -> int:
    """`prepare --base-model <Whisper>`: speech rows split by group or clip (`stt_prepare`).

    Chosen by the base model, not by a flag. The text-only flags are refused by name.
    """
    from litetune import stt_prepare

    given = [
        flag
        for name, flag in (
            ("context_length", "--context-length"),
            ("tokenizer", "--tokenizer"),
            ("tokenizer_revision", "--tokenizer-revision"),
            ("declarations", "--declarations"),
            ("questions", "--questions"),
            ("calibration_fraction", "--calibration-fraction"),
            ("calibration_size", "--calibration-size"),
        )
        if getattr(args, name) is not None
    ]
    if given:
        raise stt_dataset.SttError(
            f"{', '.join(given)}: --base-model is a Whisper, which takes speech rows; "
            "these flags apply to text rows only"
        )
    request = stt_prepare.SttPrepareRequest(
        data=args.data,
        output_dir=args.output_dir,
        base_model=args.base_model,
        seed=args.seed,
        heldout_fraction=args.heldout_fraction,
        heldout_size=args.heldout_size,
        min_heldout_examples=args.min_heldout_examples,
    )
    result = stt_prepare.run_stt_prepare(request, _stream())
    if not _report(result.as_dict(), lambda: stt_prepare.summarise(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def summarise_prepare(result: PrepareResult) -> list[str]:
    lines = [f"outcome: {result.outcome.value}"]
    if result.train is not None and result.heldout is not None:
        lines.append(
            f"  {result.n_rows} rows → {result.train.n} train, {result.heldout.n} held out "
            f"(content {result.content_sha256.split(':')[-1][:16]}, seed {result.request.seed})"
        )
        lines.append(f"  {result.train.path}")
        if result.calibration is not None:
            lines.append(f"  {result.calibration.path} ({result.calibration.n} for calibration)")
        lines.append(f"  {result.heldout.path}")
    else:
        lines.append(f"  {result.n_rows} rows read; no split was written")
    if result.duplicates.contradicting:
        lines.append(
            f"  prompts given different answers: {len(result.duplicates.contradicting)} "
            "(kept; listed in the report under duplicates.conflicts)"
        )
    if result.decision is not None:
        asked = result.decision.decision
        lines.append(
            f"  decision: {asked.type}, {len(asked.ids)} options"
            + (f" (none option {asked.none_option!r})" if asked.none_option else "")
            + f": {asked.question}"
        )
        if result.decision.path is not None:
            lines.append(f"  {result.decision.path}")
        if result.decision.untrained:
            lines.append(f"  options with no training row: {', '.join(result.decision.untrained)}")
    if isinstance(result.lengths, LengthStats):
        lines.append(
            f"  longest example {result.lengths.total['max']} tokens against a "
            f"{result.lengths.context_length}-token window; expected supervised fraction "
            f"{result.lengths.expected_supervised_fraction:.4f}"
        )
    else:
        lines.append(f"  token lengths: not measured — {result.lengths.reason}")
    for profile in result.unscoreable:
        lines.append(f"  unscoreable: {profile.tool}.{profile.argument}")
    for skipped in result.skipped:
        lines.append(f"  skipped {skipped.name}: {skipped.reason}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    return lines


# ---------------------------------------------------------------------------
# tune
# ---------------------------------------------------------------------------


# The `tune` flags of the LLM recipe, by `argparse` dest; an embedding run reads
# `_EMBEDDING_RECIPE_FLAGS` of them and refuses the rest. Each is None (False
# for the switch) unless it was given.
_LLM_ONLY_TUNE_FLAGS = (
    ("method", "--method"),
    ("prompt_mode", "--prompt-mode"),
    ("force_prompt_mode", "--force-prompt-mode"),
    ("declarations", "--declarations"),
    ("learning_rate", "--learning-rate"),
    ("epochs", "--epochs"),
    ("batch_size", "--batch-size"),
    ("micro_batch_size", "--micro-batch-size"),
    ("max_seq_length", "--max-seq-length"),
    ("seed", "--seed"),
    ("lora_rank", "--lora-rank"),
    ("lora_alpha", "--lora-alpha"),
    ("lora_dropout", "--lora-dropout"),
    ("attn_implementation", "--attn-implementation"),
    ("delivery", "--delivery"),
    ("adapter_targets", "--adapter-targets"),
    ("quantized_base", "--quantized-base"),
)


def _given(value: object) -> bool:
    """Whether a flag was given: None, or False for a switch, is not; a given 0 is.

    `0 in (None, False)` is true, so that test let `--lora-rank 0` through unread.
    """
    return value is not None and value is not False


# The flags above that an embedding run reads, over its recipe's values
# (`EmbeddingTuneRequest.overrides`); the rest of them it refuses by name.
_EMBEDDING_RECIPE_FLAGS = ("learning_rate", "epochs", "batch_size", "seed", "max_seq_length")

# The flags above that configure a LoRA adapter, which `--method full` refuses.
_LORA_ONLY_TUNE_FLAGS = (
    ("lora_rank", "--lora-rank"),
    ("lora_alpha", "--lora-alpha"),
    ("lora_dropout", "--lora-dropout"),
    ("adapter_targets", "--adapter-targets"),
    ("quantized_base", "--quantized-base"),
)

# What `TuneRequest` takes for the flags above when they were not given.
_TUNE_DEFAULTED = (
    "method",
    "epochs",
    "batch_size",
    "max_seq_length",
    "seed",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
    "attn_implementation",
    "delivery",
    "adapter_targets",
    "quantized_base",
)


def _tune(args: argparse.Namespace) -> int:
    if is_embedding_model(args.model):
        return _tune_embedding(args)
    if args.data is not None and is_vla_split(args.data):
        return _tune_vla(args)
    if args.data is not None and stt_dataset.is_stt_split(args.data):
        return _tune_stt(args)
    if args.heldout is not None:
        raise TuneError(f"--heldout is read only with --model {EMBEDDING_MODEL}")
    if args.tasks is not None:
        raise TuneError(f"--tasks is read only with --model {EMBEDDING_MODEL}")
    if args.data is None:
        raise TuneError("--data is required unless --tasks is used with the embedding model")
    image_flags = [
        flag for flag, value in (("--vision-tokens", args.vision_tokens is not None),) if value
    ]
    if image_flags:
        raise TuneError(
            f"{', '.join(image_flags)}: read only with --model {EMBEDDING_MODEL} on an image split"
        )
    if (args.method or "full") == "full":
        # Refused by name rather than recorded and ignored, as the embedding
        # path refuses the flags its recipe does not read: a recorded value
        # reads as one that took effect, and a --resume without it is refused.
        lora = [flag for name, flag in _LORA_ONLY_TUNE_FLAGS if getattr(args, name) is not None]
        if lora:
            raise TuneError(
                f"{', '.join(lora)}: --method full trains every weight and builds no LoRA "
                "adapter, which these flags configure; pass --method lora, or leave them out"
            )
    events = _stream()
    given = {
        name: getattr(args, name) for name in _TUNE_DEFAULTED if getattr(args, name) is not None
    }
    request = TuneRequest(
        model=args.model,
        data=args.data,
        output_dir=args.output_dir,
        revision=args.revision,
        learning_rate=args.learning_rate,
        micro_batch_size=args.micro_batch_size,
        dtype=args.dtype,
        prompt_mode=PromptMode(args.prompt_mode) if args.prompt_mode else None,
        force_prompt_mode=args.force_prompt_mode,
        declarations=args.declarations,
        decision=args.decision,
        timeout_s=args.timeout_s if args.timeout_s is not None else TuneRequest.timeout_s,
        auto_provision=not args.no_provision,
        resume=args.resume,
        **given,
    )
    result = run_tune(request, events=events)
    try:
        return _tune_report(request, result, events, args)
    finally:
        # The report is the run's last write; after it, or without one, the folder this run
        # claimed is given back (`owned.hold`). A run that claimed nothing has nothing to.
        if result.run_id is not None:
            owned.release(request.output_dir, result.run_id)


def _tune_report(
    request: TuneRequest, result: TuneResult, events: EventStream, args: argparse.Namespace
) -> int:
    """`tune.json` written for a run that claimed its folder, the result printed, the code."""
    unwritten: str | None = None
    if result.run_id is not None and not result.refused_over_another_run:
        # Refused the directory (`run_id` None), or stopped before training in
        # one another run wrote into, the report is printed, not written there.
        try:
            report = write_report(result)
            events.artifact(str(report), name="tune.json")
        except (OSError, ValueError) as exc:
            # The training's own outcome is still printed below; the report that
            # could not be written is a fault of the harness, said beside it.
            unwritten = owned.report_unwritten(Path(request.output_dir) / "tune.json", exc)
            logger.warning("%s", unwritten)
            logger.debug("the report's write failed", exc_info=exc)
            result.limitation(unwritten)
    # As `write_report` writes it: a NaN or infinite number as a string.
    delivered = _report(
        jsonfile.finite(result.as_dict()), lambda: summarise_tune(result), args.json
    )
    if not delivered:
        # The report is the deliverable when `--json` is on, and a run whose
        # result could not be written has not been reported.
        return EXIT_CODES[Status.ERROR]
    if unwritten is not None:
        print(f"litetune: {unwritten}", file=sys.stderr)
        # Could not check, unless training itself measured a failure (`worst`).
        return OUTCOME_EXIT_CODES[worst((result.outcome, Outcome.UNCHECKED))]
    return OUTCOME_EXIT_CODES[result.outcome]


def summarise_tune(result: TuneResult) -> list[str]:
    request = result.request
    source = "default for the method" if request.rate_is_default else "declared"
    decision = result.prompt_mode_decision
    if decision is not None:
        described = f"prompt mode {decision.mode.value} ({decision.source})"
    elif request.prompt_mode is not None:
        # Declared but never settled: the run stopped before the check, or was
        # refused by it. Printing the bare mode read as though it had trained.
        described = f"prompt mode {request.prompt_mode.value} declared, not decided"
    else:
        described = "prompt mode not decided"
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {request.method} fine-tune at learning rate {request.rate:g} ({source}), {described}",
    ]
    if result.mps_out_of_memory is not None:
        # Its own line near the top, not only among the notes: the run the
        # operator started on Apple's GPU is not the run that is reported.
        # How the CPU run ended is the outcome line's and the checks'.
        lines.append(
            f"  MPS ran out of memory after {result.mps_out_of_memory.seconds:.1f}s; the run "
            "was started again on the CPU"
        )
    metrics = result.metrics
    if metrics is not None:
        fraction = metrics.supervised_token_fraction
        if fraction is not None:
            lines.append(
                f"  loss computed on {fraction:.4f} of tokens "
                f"({metrics.supervised_tokens} of {metrics.total_tokens})"
            )
        if metrics.final_loss is not None:
            lines.append(
                f"  final loss {metrics.final_loss:.4f} over {len(metrics.epochs)} epoch(s)"
            )
        if metrics.resumed_at_steps:
            after = ", ".join(str(step) for step in metrics.resumed_at_steps)
            lines.append(f"  resumed from a checkpoint after step {after}")
    if result.model_dir is not None:
        lines.append(f"  checkpoint {result.model_dir}")
    if result.adapter_dir is not None:
        lines.append(f"  adapter {result.adapter_dir}")
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    return lines


def _tune_embedding(args: argparse.Namespace) -> int:
    """`tune --model <an embedding model>`: the measured embedding recipe.

    Without a flag the run is the recipe as measured (`embedding_tune.RECIPE`,
    the image ones for an image split). `--learning-rate`, `--epochs`,
    `--batch-size`, `--seed` and `--max-seq-length` set the recipe's own values
    (`_EMBEDDING_RECIPE_FLAGS`); every other LLM flag that was given is refused
    by name rather than ignored, as a flag that silently changed nothing reads
    as one that took effect.
    """
    if args.resume:
        # Refused by name rather than folded into the list below: it is not a
        # recipe override, and an embedding run keeps no checkpoint to resume.
        raise EmbeddingTuneError(
            f"{RESUME_FLAG}: --model {args.model} keeps no checkpoint while it trains, so "
            "there is nothing to resume; run it again without the flag to start from the beginning"
        )
    given = [
        flag
        for name, flag in _LLM_ONLY_TUNE_FLAGS
        if name not in _EMBEDDING_RECIPE_FLAGS and _given(getattr(args, name))
    ]
    if given:
        raise EmbeddingTuneError(
            f"{', '.join(given)}: --model {args.model} trains with the measured embedding "
            "recipe (full fine-tune with a classifier head), which these flags do not apply to; "
            "--learning-rate, --epochs, --batch-size, --seed and --max-seq-length set its values"
        )
    if args.epochs is not None and not (math.isfinite(args.epochs) and args.epochs.is_integer()):
        raise EmbeddingTuneError(
            f"--epochs {args.epochs:g}: an embedding run trains whole epochs; pass a whole number"
        )
    if args.dtype not in (None, "float32"):
        raise EmbeddingTuneError(
            f"--dtype {args.dtype}: the embedding recipe trains in float32 on every device; "
            "float16 is documented to give NaN embeddings and bfloat16 was not measured"
        )
    if args.tasks is not None:
        mixed = [
            flag
            for flag, value in (
                ("--data", args.data is not None),
                ("--heldout", args.heldout is not None),
                ("--decision", args.decision is not None),
            )
            if value
        ]
        if mixed:
            raise EmbeddingTuneError(f"--tasks cannot be mixed with {', '.join(mixed)}")
    elif args.data is None:
        raise EmbeddingTuneError(f"--model {args.model} needs --data, or --tasks for image rows")
    elif args.decision is None:
        raise EmbeddingTuneError(
            f"--model {args.model} needs --decision, the decision.json prepare wrote beside "
            "the split: its options are the labels the model is trained to separate"
        )
    pinned = family_of(args.model)
    assert pinned is not None
    if args.revision is not None and args.revision != pinned.revision:
        raise EmbeddingTuneError(
            f"--revision {args.revision}: the embedding recipe and convert were established on "
            f"{pinned.model} at {pinned.revision}; leave it out or pass that one"
        )
    events = _stream()
    request = EmbeddingTuneRequest(
        model=args.model,
        tasks=args.tasks,
        data=args.data,
        heldout=(args.heldout if args.heldout is not None else args.data.parent / "heldout.jsonl")
        if args.data is not None
        else None,
        decision=args.decision,
        output_dir=args.output_dir,
        revision=args.revision,
        timeout_s=args.timeout_s if args.timeout_s is not None else TuneRequest.timeout_s,
        auto_provision=not args.no_provision,
        vision_tokens=args.vision_tokens,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=int(args.epochs) if args.epochs is not None else None,
        seed=args.seed,
        max_seq_length=args.max_seq_length,
    )
    result = run_embedding_tune(request, events=events)
    # Only into the directory the run claimed (`owned`).
    unwritten = _write_tune_report(write_embedding_report, result, events)
    if not _report(
        jsonfile.finite(result.as_dict()), lambda: summarise_embedding_tune(result), args.json
    ):
        return EXIT_CODES[Status.ERROR]
    return _tune_exit(result.outcome, unwritten)


def _write_tune_report(
    write: Callable[[Any], Path], result: Any, events: EventStream
) -> str | None:
    """`tune.json` for a run that claimed its directory, as the language tune writes it: a
    report that could not be written is a limitation of the printed result, and its text is
    returned for `_tune_exit`, so the trained result is still printed."""
    if result.run_id is None:
        return None
    try:
        events.artifact(str(write(result)), name="tune.json")
    except (OSError, ValueError) as exc:
        unwritten = owned.report_unwritten(Path(result.request.output_dir) / "tune.json", exc)
        logger.warning("%s", unwritten)
        logger.debug("the report's write failed", exc_info=exc)
        result.limitation(unwritten)
        return unwritten
    return None


def _tune_exit(outcome: Outcome, unwritten: str | None) -> int:
    """The exit code of a tune whose result was printed: could not check when its report was
    not written, unless training itself measured a failure."""
    if unwritten is None:
        return OUTCOME_EXIT_CODES[outcome]
    print(f"litetune: {unwritten}", file=sys.stderr)
    return OUTCOME_EXIT_CODES[worst((outcome, Outcome.UNCHECKED))]


def _tune_vla(args: argparse.Namespace) -> int:
    """`tune --data <VLA split.json>`: a LeRobot policy trained with `lerobot-train` (`vla_tune`).

    Chosen by the split prepare wrote, not by a flag. Every LLM flag this path does not read
    that was given is refused by name rather than ignored; a recipe flag LeRobot gives it no way
    to set (`vla_tune.UNSET_RECIPE_FLAGS`), with the reason.
    """
    from litetune import vla_tune

    given = [flag for name, flag in vla_tune.LLM_ONLY_FLAGS if _given(getattr(args, name))]
    if given:
        raise vla_tune.VlaTuneError(
            f"{', '.join(given)}: --data is a VLA split, which trains a LeRobot policy; "
            "these flags apply to the LLM path only"
        )
    for name, flag, why in vla_tune.UNSET_RECIPE_FLAGS:
        if _given(getattr(args, name)):
            raise vla_tune.VlaTuneError(f"{flag}: a VLA run cannot set it: {why}")
    request = vla_tune.VlaTuneRequest(
        model=args.model,
        data=args.data,
        output_dir=args.output_dir,
        method=args.method or vla_tune.DEFAULT_METHOD,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        epochs=args.epochs,
        seed=args.seed,
        dtype=args.dtype,
        revision=args.revision,
        timeout_s=args.timeout_s if args.timeout_s is not None else vla_tune.DEFAULT_TIMEOUT_S,
        auto_provision=not args.no_provision,
    )
    events = _stream()
    result = vla_tune.run_vla_tune(request, events)
    # Only into the directory the run claimed (`owned`).
    unwritten = _write_tune_report(vla_tune.write_report, result, events)
    if not _report(
        jsonfile.finite(result.as_dict()), lambda: vla_tune.summarise(result), args.json
    ):
        return EXIT_CODES[Status.ERROR]
    return _tune_exit(result.outcome, unwritten)


def _tune_stt(args: argparse.Namespace) -> int:
    """`tune --data <speech split.json>`: a Whisper checkpoint trained and merged (`stt_tune`).

    Chosen by the split prepare wrote, not by a flag. Every flag this path does not read is
    refused by name rather than ignored; `--max-seq-length` with the reason
    (`stt_tune.UNSET_RECIPE_FLAGS`).
    """
    from litetune import stt_tune

    given = [flag for name, flag in stt_tune.OTHER_FLAGS if _given(getattr(args, name, None))]
    if given:
        raise stt_tune.SttTuneError(
            f"{', '.join(given)}: --data is a speech split, which trains a Whisper checkpoint; "
            "these flags apply to the LLM path only"
        )
    for name, flag, why in stt_tune.UNSET_RECIPE_FLAGS:
        if _given(getattr(args, name, None)):
            raise stt_tune.SttTuneError(f"{flag}: a Whisper run has no value to set: {why}")
    request = stt_tune.SttTuneRequest(
        model=args.model,
        data=args.data,
        output_dir=args.output_dir,
        method=args.method or stt_tune.DEFAULT_METHOD,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        epochs=args.epochs,
        seed=args.seed,
        dtype=args.dtype,
        revision=args.revision,
        timeout_s=args.timeout_s if args.timeout_s is not None else stt_tune.DEFAULT_TIMEOUT_S,
        auto_provision=not args.no_provision,
    )
    events = _stream()
    result = stt_tune.run_stt_tune(request, events)
    if not _report(
        jsonfile.finite(result.as_dict()), lambda: stt_tune.summarise(result), args.json
    ):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


# ---------------------------------------------------------------------------
# env
# ---------------------------------------------------------------------------


def _human(size: int) -> str:
    scaled = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if scaled < 1024 or unit == "GB":
            return f"{scaled:.0f} {unit}" if unit == "B" else f"{scaled:.1f} {unit}"
        scaled /= 1024.0
    return f"{scaled:.1f} GB"


def _env(args: argparse.Namespace) -> int:
    entries = cached_environments()
    if not entries:
        _say_out(f"no cached environments under {env_cache_root()}")
        return EXIT_CODES[Status.PASSED]

    total = sum(e.bytes for e in entries)
    if not args.clean:
        _say_out(f"{env_cache_root()}  —  {_human(total)} in {len(entries)} environment(s)")
        for entry in entries:
            # "Not for this interpreter" rather than "unused": the identity is a
            # hash of the pins *and* the running Python, so an environment built
            # by another version looks foreign from here and is not junk. Saying
            # "unclaimed" would invite deleting the ones that work.
            belongs = (
                entry.stage or f"not for python{sys.version_info.major}.{sys.version_info.minor}"
            )
            state = "ready" if entry.ready else "incomplete"
            _say_out(f"  {_human(entry.bytes):>9}  {state:<10} {belongs:<28} {entry.path.name}")
        _say_out("\nRe-run with --clean to remove them; the next stage that needs one rebuilds it.")
        return EXIT_CODES[Status.PASSED]

    freed, failures = remove_cached(entries)
    _say_out(f"removed {len(entries) - len(failures)} environment(s), freed {_human(freed)}")
    for failure in failures:
        _say_out(f"  could not remove {failure}")
    return EXIT_CODES[Status.PASSED] if not failures else EXIT_CODES[Status.ERROR]


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------


def _load_json(path: Path, error: type[ValueError]) -> Any:
    """`path` parsed as JSON, or `error` naming the file and what was wrong with it.

    Read as bytes and decoded by `jsonfile`, because the manifest a Windows
    PowerShell 5.1 `>` writes is UTF-16 with a byte-order mark. Every refusal
    names the file: the three readers this replaced let `UnicodeDecodeError`
    through, which named nothing.
    """
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise error(f"could not read {path}: {exc}") from None
    try:
        return json.loads(jsonfile.decode(raw))
    except UnicodeDecodeError as exc:
        raise error(f"{path} {jsonfile.UNREADABLE} ({exc})") from None
    except json.JSONDecodeError as exc:
        raise error(f"{path} is not valid JSON: {exc}") from None


def _read_base_model(metrics: Path | None) -> str | None:
    """The model a `tune` run started from, out of the file it wrote.

    `convert` needs the name because a trained checkpoint is a directory, and
    the per-family export flags key on the name. Reading it from the run that
    produced the checkpoint beats asking the caller to retype it, which is how
    the two come to disagree.
    """
    if metrics is None:
        return None
    recorded = _load_json(metrics, DataError)
    if not isinstance(recorded, dict):
        raise DataError(f"{metrics} holds {type(recorded).__name__}, not training metrics")
    base = recorded.get("base_model")
    if base is None:
        # The caller typed --train-metrics; answering None sends them back to
        # guessing from the path, and the refusal they would then get tells them
        # to pass the flag they just passed.
        raise DataError(
            f"{metrics} records no 'base_model'. Runs from before litetune 0.1.3 did not "
            "write one; pass --base-model <id> instead"
        )
    if not isinstance(base, str) or not base.strip():
        raise DataError(f"{metrics} records a 'base_model' that is not a name: {base!r}")
    return base


def _embedding_record(model: str) -> EmbeddingRecord | None:
    """The embedding record beside `model`, `None` for any other checkpoint.

    A record that cannot be read at all is left to the LLM path, which reads it
    again and says what is wrong with it, as it did before the embedding path
    existed. One that says it is an embedding record and is malformed is
    refused here.
    """
    try:
        read = models.read_training_record(model)
    except (OSError, ValueError):
        return None
    if read is None or read[0].get("direction") != DIRECTION:
        return None
    try:
        record = EmbeddingRecord.from_dict(read[0], str(read[1]))
    except ValueError as exc:
        raise EmbeddingExportError(str(exc)) from exc
    # The single decision is parsed as `verify` parses it, so a record `verify`
    # would refuse is refused before anything runs (a multi-task record's
    # decisions are parsed by `from_dict`).
    if not record.tasks:
        problem = single_decision_problem(
            record.decision, record.decision_sha256, record.labels, str(read[1])
        )
        if problem is not None:
            raise EmbeddingExportError(problem)
    return record


# `convert`'s flags for an LLM, which an embedding checkpoint's graft does not read.
_LLM_ONLY_CONVERT_FLAGS = (
    ("calibration_data", "--calibration-data"),
    ("cache_length", "--cache-length"),
    ("recipe", "--recipe"),
    ("flag", "--flag"),
    ("externalize_embedder", "--externalize-embedder"),
    ("train_metrics", "--train-metrics"),
    ("base_model", "--base-model"),
)


# `convert`'s flags that the session-level LoRA path does not read: it exports
# each family through its own exporter (`lora_export`: Gemma 3's builder, or
# `export_hf` with the family's own plan), has no NPU path, and reads the base
# model from --model itself. A LoRA file is verified on the CPU only:
# `verify --lora-file --backend gpu` is refused.
_NOT_FOR_LORA = (
    ("train_metrics", "--train-metrics"),
    ("base_model", "--base-model"),
    ("externalize_embedder", "--externalize-embedder"),
    ("flag", "--flag"),
    ("weights", "--weights"),
    ("npu", "--npu"),
    ("cache_length", "--cache-length"),
    ("base_litertlm", "--base-litertlm"),
    ("base_litertlm_440m", "--base-litertlm-440m"),
)


def _convert_lora(args: argparse.Namespace) -> int:
    """`convert litertlm --lora-slots` and `convert litertlm --for-base`: the session-level
    LoRA path.

    Every flag it does not read is refused by name rather than ignored.
    """
    given = [
        flag
        for name, flag in _NOT_FOR_LORA
        # `False` is `--no-externalize-embedder`, given; `[]` is no `--flag`.
        if getattr(args, name) is not None and getattr(args, name) != []
    ]
    if given:
        raise LoraError(
            f"{', '.join(given)}: not read with --lora-slots or --for-base, which export with the "
            "family's own plan and read only --recipe, --kv-cache-length, --calibration-data and "
            "--timeout-s, for "
            "LiteRT-LM's CPU (verify refuses a LoRA file on the GPU, where session-level LoRA "
            "is unmeasured)"
        )
    events = _stream()
    if args.for_base is not None:
        if args.lora_slots is not None or args.recipe:
            raise LoraError(
                "--for-base writes an adapter for a base already exported; --lora-slots and "
                "--recipe are the base's, and were given"
            )
        if (
            args.kv_cache_length is not None
            or args.timeout_s is not None
            or args.calibration_data is not None
        ):
            raise LoraError(
                "--kv-cache-length, --calibration-data and --timeout-s are read with --lora-slots "
                "only; --for-base writes an adapter, which has none of them"
            )
        written = convert_adapter(
            Path(args.model),
            args.for_base,
            args.output_dir,
            auto_provision=not args.no_provision,
            events=events,
        )
        payload = {"checks": written.checks.as_dict(), "adapter": written.record}
        lines = [f"  {c.outcome.value}: {c.name} — {c.detail}" for c in written.checks.checks]
        if not _report(payload, lambda: lines, args.json):
            return EXIT_CODES[Status.ERROR]
        return OUTCOME_EXIT_CODES[written.checks.outcome]
    if not args.recipe:
        raise NoRecipesRequested("--lora-slots needs --recipe; there is no default recipe")
    # The recorded decision is checked as a plain convert checks it, before the exporter
    # provisions anything or runs a script (`--for-base` checks the adapter's record in
    # `convert_adapter`).
    recorded_decision(args.model)
    if args.calibration_data is not None and not any(
        readback_recipe(r) is not None for r in args.recipe
    ):
        raise LoraError(
            "--calibration-data is read by the int4 block-32 recipe (dynamic_wi4b32_afp32), "
            f"whose weights GPTQ computes; none of {list(args.recipe)} is one"
        )
    outcomes, records = [], []
    for recipe in args.recipe:
        request = LoraBaseRequest(
            model=args.model,
            output_dir=args.output_dir,
            recipe=recipe,
            rank=args.lora_slots,
            kv_cache_length=args.kv_cache_length or DEFAULT_KV_CACHE_LENGTH,
            # Unset: the family's default, MLP slots wherever it takes them
            # (`lora_export.default_mlp_slots`).
            mlp=None if args.lora_slot_targets is None else args.lora_slot_targets == "all",
            auto_provision=not args.no_provision,
            timeout_s=(
                args.timeout_s
                if args.timeout_s is not None
                else max(BASE_TIMEOUT_S, default_export_timeout_s(args.model))
            ),
            calibration_data=args.calibration_data,
            # GPTQ has no time limit unless one is given (`int4_gptq.GPTQ_UNFINISHED`).
            gptq_timeout_s=args.timeout_s,
        )
        result = export_lora_base(request, events=events)
        outcomes.append(result.checks.outcome)
        records.append(
            {
                "recipe": recipe,
                "checks": result.checks.as_dict(),
                **result.record,
                # Read from the result: a run that stopped early wrote no record.
                "limitations": list(result.limitations),
            }
        )
    lines = []
    for r in records:
        lines.append(f"  {r['recipe']}: {r['checks']['outcome']} {r.get('artifact', '')}")
        lines += [
            f"    {c['outcome']}: {c['name']} — {c['detail']}"
            for c in r["checks"]["checks"]
            if c["outcome"] != "passed"
        ]
        # A pass with a known cost (`checks.Check.caveat`) is said with "!", never hidden
        # among the passes this summary leaves out.
        lines += [
            f"    ! {c['name']} — {c['caveat']}"
            for c in r["checks"]["checks"]
            if c["outcome"] == "passed" and c.get("caveat")
        ]
        lines += [f"    limitation: {text}" for text in r.get("limitations", ())]
    if not _report({"bases": records}, lambda: lines, args.json):
        return EXIT_CODES[Status.ERROR]
    # Not the highest exit code: that put "could not check" (4) above a recipe
    # that was measured and failed (1).
    return OUTCOME_EXIT_CODES[worst(outcomes)]


def _convert_onnx(args: argparse.Namespace) -> int:
    """`convert onnx`: one onnxruntime-genai folder per recipe, or for a VLA policy one ONNX
    graph per recipe (`vla_convert`). Its parser takes none of `convert litertlm`'s flags."""
    if is_vla_policy(Path(args.model)):
        return _convert_vla_onnx(args)
    if stt_dataset.is_stt_model(args.model):
        return _convert_stt_onnx(args)
    record = _embedding_record(args.model)
    if record is not None and _exported_family(record):
        return _convert_encoder(args, record, "onnx")
    request = OnnxExportRequest(
        model=args.model,
        output_dir=args.output_dir,
        recipes=tuple(args.recipe or ()),
        base_model=args.base_model or _read_base_model(args.train_metrics),
        timeout_s=args.timeout_s if args.timeout_s is not None else ONNX_TIMEOUT_S,
        auto_provision=not args.no_provision,
        tune_timeout_s=args.timeout_s,
    )
    result = run_onnx_export(request, events=_stream())
    if not _report(result.as_dict(), lambda: summarise_onnx(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def _convert_stt_onnx(args: argparse.Namespace) -> int:
    """`convert onnx --model <Whisper>`: one onnxruntime-genai Whisper folder per provider and
    precision (`stt_onnx`), chosen by what the checkpoint is, not by a flag."""
    from litetune import stt_onnx

    given = [
        flag
        for name, flag in (("base_model", "--base-model"), ("train_metrics", "--train-metrics"))
        if getattr(args, name) is not None
    ]
    if given:
        raise stt_onnx.SttOnnxError(
            f"{', '.join(given)}: {args.model} is a Whisper, which records its own base; "
            "these flags apply to LLM checkpoints only"
        )
    request = stt_onnx.SttOnnxRequest(
        model=args.model,
        output_dir=args.output_dir,
        recipes=tuple(args.recipe or ()),
        timeout_s=args.timeout_s if args.timeout_s is not None else stt_onnx.DEFAULT_TIMEOUT_S,
        auto_provision=not args.no_provision,
    )
    result = stt_onnx.run_stt_onnx(request, events=_stream())
    if not _report(result.as_dict(), lambda: stt_onnx.summarise(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def _convert_vla_onnx(args: argparse.Namespace) -> int:
    """`convert onnx --model <VLA policy>`: chosen by what the checkpoint is, not by a flag."""
    from litetune import vla_convert

    given = [
        flag
        for name, flag in (("base_model", "--base-model"), ("train_metrics", "--train-metrics"))
        if getattr(args, name) is not None
    ]
    if given:
        raise vla_convert.VlaConvertError(
            f"{', '.join(given)}: {args.model} is a VLA policy, which records its own base; "
            "these flags apply to LLM checkpoints only"
        )
    from litetune import vla_groot

    if vla_groot.is_groot_policy(Path(args.model)):
        # GR00T N1.7: five graphs, its own environment and report (`vla_groot_onnx`).
        from litetune import vla_groot_onnx

        grequest = vla_groot_onnx.GrootOnnxExportRequest(
            model=args.model,
            output_dir=args.output_dir,
            recipes=tuple(args.recipe or ()),
            timeout_s=(
                args.timeout_s if args.timeout_s is not None else vla_groot_onnx.DEFAULT_TIMEOUT_S
            ),
            auto_provision=not args.no_provision,
        )
        grooted = vla_groot_onnx.run_groot_onnx_export(grequest, events=_stream())
        if not _report(grooted.as_dict(), lambda: vla_groot_onnx.summarise(grooted), args.json):
            return EXIT_CODES[Status.ERROR]
        return OUTCOME_EXIT_CODES[grooted.outcome]
    from litetune import vla_pi05

    if vla_pi05.is_pi05_policy(Path(args.model)):
        # π0.5: four graphs, the denoising loop on the host, its own environment and report
        # (`vla_pi05_onnx`).
        from litetune import vla_pi05_onnx

        prequest = vla_pi05_onnx.Pi05OnnxExportRequest(
            model=args.model,
            output_dir=args.output_dir,
            recipes=tuple(args.recipe or ()),
            timeout_s=(
                args.timeout_s if args.timeout_s is not None else vla_pi05_onnx.DEFAULT_TIMEOUT_S
            ),
            auto_provision=not args.no_provision,
        )
        pied = vla_pi05_onnx.run_pi05_onnx_export(prequest, events=_stream())
        if not _report(pied.as_dict(), lambda: vla_pi05_onnx.summarise(pied), args.json):
            return EXIT_CODES[Status.ERROR]
        return OUTCOME_EXIT_CODES[pied.outcome]
    request = vla_convert.VlaOnnxExportRequest(
        model=args.model,
        output_dir=args.output_dir,
        recipes=tuple(args.recipe or ()),
        timeout_s=args.timeout_s if args.timeout_s is not None else vla_convert.DEFAULT_TIMEOUT_S,
        auto_provision=not args.no_provision,
    )
    result = vla_convert.run_vla_onnx_export(request, events=_stream())
    if not _report(result.as_dict(), lambda: vla_convert.summarise(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


# `convert litertlm`'s flags for an LLM or an embedding checkpoint, which a VLA policy's export
# does not read: it reads --recipe, --output-dir, --npu, --timeout-s and --no-provision
# (`vla_litert`, `vla_npu`).
_NOT_FOR_VLA_LITERT = (
    ("train_metrics", "--train-metrics"),
    ("base_model", "--base-model"),
    ("externalize_embedder", "--externalize-embedder"),
    ("flag", "--flag"),
    ("weights", "--weights"),
    ("cache_length", "--cache-length"),
    ("base_litertlm", "--base-litertlm"),
    ("base_litertlm_440m", "--base-litertlm-440m"),
    ("lora_slots", "--lora-slots"),
    ("lora_slot_targets", "--lora-slot-targets"),
    ("for_base", "--for-base"),
    ("kv_cache_length", "--kv-cache-length"),
)


def _convert_vla_litert(args: argparse.Namespace) -> int:
    """`convert litertlm --model <VLA policy>`: one LiteRT graph per recipe (`vla_litert`),
    chosen by what the checkpoint is, not by a flag."""
    from litetune import vla_litert

    given = [
        flag
        for name, flag in _NOT_FOR_VLA_LITERT
        # `False` is `--no-externalize-embedder`, given; `[]` is no `--flag`.
        if getattr(args, name) is not None and getattr(args, name) != []
    ]
    if given:
        raise vla_litert.VlaLitertConvertError(
            f"{', '.join(given)}: {args.model} is a VLA policy, whose LiteRT export reads only "
            "--recipe, --output-dir, --npu, --calibration-data, --timeout-s and --no-provision; "
            "these flags apply to LLM and embedding checkpoints"
        )
    from litetune import vla_groot, vla_pi05

    groot = vla_groot.is_groot_policy(Path(args.model))
    pi05 = vla_pi05.is_pi05_policy(Path(args.model))
    if args.npu:
        return _convert_vla_npu(args, groot, pi05)
    default_timeout = (
        vla_pi05.DEFAULT_TIMEOUT_S
        if pi05
        else vla_groot.DEFAULT_TIMEOUT_S
        if groot
        else vla_litert.DEFAULT_TIMEOUT_S
    )
    request = vla_litert.VlaLitertExportRequest(
        model=args.model,
        output_dir=args.output_dir,
        recipes=tuple(args.recipe or ()),
        timeout_s=args.timeout_s if args.timeout_s is not None else default_timeout,
        auto_provision=not args.no_provision,
        calibration_data=args.calibration_data,
    )
    if groot:
        # GR00T N1.7: four graphs, its own environment and report (`vla_groot`).
        grooted = vla_groot.run_groot_litert_export(request, events=_stream())
        if not _report(grooted.as_dict(), lambda: vla_groot.summarise(grooted), args.json):
            return EXIT_CODES[Status.ERROR]
        return OUTCOME_EXIT_CODES[grooted.outcome]
    if pi05:
        # π0.5: four graphs, its own environment and report (`vla_pi05`).
        pied = vla_pi05.run_pi05_litert_export(request, events=_stream())
        if not _report(pied.as_dict(), lambda: vla_pi05.summarise(pied), args.json):
            return EXIT_CODES[Status.ERROR]
        return OUTCOME_EXIT_CODES[pied.outcome]
    result = vla_litert.run_vla_litert_export(request, events=_stream())
    if not _report(result.as_dict(), lambda: vla_litert.summarise(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def _convert_stt_litert(args: argparse.Namespace, fmt: str = "litertlm") -> int:
    """`convert litertlm --model <Whisper>`: one `.litertlm` per precision (`stt_litert`),
    chosen by what the checkpoint is, not by a flag; with `fmt` "tflite", `convert tflite`'s
    bare `model.tflite` per precision from the same export."""
    from litetune import stt_litert

    given = [
        flag
        for name, flag in (*_NOT_FOR_VLA_LITERT, ("npu", "--npu"))
        # `False` is `--no-externalize-embedder` given, and 0 a count given; `[]` is no `--flag`.
        if getattr(args, name, None) is not None and getattr(args, name) != []
    ]
    if given:
        raise stt_litert.SttConvertError(
            f"{', '.join(given)}: {args.model} is a Whisper, whose LiteRT export "
            f"(`litetune convert {fmt}`) reads only --recipe, --output-dir, --calibration-data, "
            "--timeout-s and --no-provision"
        )
    request = stt_litert.SttConvertRequest(
        model=args.model,
        output_dir=args.output_dir,
        recipes=tuple(args.recipe or ()),
        calibration_data=args.calibration_data,
        timeout_s=args.timeout_s if args.timeout_s is not None else stt_litert.DEFAULT_TIMEOUT_S,
        auto_provision=not args.no_provision,
        fmt=fmt,
    )
    result = stt_litert.run_stt_convert(request, events=_stream())
    if not _report(result.as_dict(), lambda: stt_litert.summarise(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def _convert_stt_tflite(args: argparse.Namespace) -> int:
    """`convert tflite --model <Whisper>`: one bare `model.tflite` per precision, the graph
    `convert litertlm` packs, with the checkpoint's tokenizer beside it (`stt_litert`)."""
    return _convert_stt_litert(args, fmt="tflite")


def _convert_vla_npu(args: argparse.Namespace, groot: bool, pi05: bool = False) -> int:
    """`convert litertlm --npu` of a VLA policy: the policy compiled per SoC, nothing else."""
    from litetune import vla_npu

    if args.calibration_data is not None:
        raise vla_npu.VlaNpuError(
            "--calibration-data is read by int4; --npu compiles a VLA policy in fp16"
        )
    result = vla_npu.run_vla_npu(
        vla_npu.VlaNpuRequest(
            model=args.model,
            output_dir=args.output_dir,
            socs=tuple(args.npu),
            recipes=tuple(args.recipe or ()),
            timeout_s=args.timeout_s if args.timeout_s is not None else vla_npu.DEFAULT_TIMEOUT_S,
            auto_provision=not args.no_provision,
            groot=groot,
            pi05=pi05,
        ),
        events=_stream(),
    )
    if not _report(result.as_dict(), lambda: vla_npu.summarise(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def _tuned_int4_problem(args: argparse.Namespace) -> str | None:
    """Why `--recipe int4-tuned` is refused for this `convert litertlm`, or None: it is the
    language model path's (`int4_tune`), for a checkpoint of one task."""
    if not any(recipe_tuned(r) for r in args.recipe or ()):
        return None
    # In this order: each later question reads the checkpoint further.
    if is_vla_policy(Path(args.model)):
        return tuned_int4_problem(policy=True)
    if args.lora_slots is not None or args.for_base is not None:
        return tuned_int4_problem(lora_base=True)
    if args.npu:
        return tuned_int4_problem(npu=True)
    return tuned_int4_problem(embedding=_embedding_record(args.model) is not None)


class _TfliteFamily(NamedTuple):
    """A family `convert tflite` writes: what it is called in help and refusals, how its
    checkpoint is recognised from `--model`, and the handler that writes its folders."""

    name: str
    accepts: Callable[[str], bool]
    convert: Callable[[argparse.Namespace], int]


# The families with a bare .tflite form, tried in order; the first whose `accepts` takes
# `--model` writes it. A family adds one row here and its own handler.
TFLITE_FAMILIES: tuple[_TfliteFamily, ...] = (
    _TfliteFamily(
        "a Whisper (tiny, base or small)",
        stt_dataset.is_stt_model,
        _convert_stt_tflite,
    ),
)


def _tflite_family_names() -> str:
    return "; ".join(family.name for family in TFLITE_FAMILIES)


def _convert_tflite(args: argparse.Namespace) -> int:
    """`convert tflite`: the checkpoint's family writes it, or it is refused."""
    for family in TFLITE_FAMILIES:
        if family.accepts(args.model):
            return family.convert(args)
    raise TfliteConvertError(
        f"{args.model} is not of a family convert tflite writes ({_tflite_family_names()}); "
        "`litetune convert litertlm` writes its .litertlm bundles and `litetune convert onnx` "
        "its ONNX folders"
    )


def _convert(args: argparse.Namespace) -> int:
    if args.format == "onnx":
        return _convert_onnx(args)
    if args.format == "tflite":
        return _convert_tflite(args)
    tuned_problem = _tuned_int4_problem(args)
    if tuned_problem is not None:
        raise EmbeddingExportError(tuned_problem)
    if is_vla_policy(Path(args.model)):
        return _convert_vla_litert(args)
    if stt_dataset.is_stt_model(args.model):
        return _convert_stt_litert(args)
    if args.lora_slot_targets is not None and args.lora_slots is None:
        # Refused rather than ignored: a plain convert or `--for-base` would
        # otherwise run as if the MLP slots had been asked for and not given.
        raise LoraError("--lora-slot-targets is read only with --lora-slots")
    if args.lora_slots is not None or args.for_base is not None:
        return _convert_lora(args)
    if args.kv_cache_length is not None:
        raise LoraError("--kv-cache-length is read only with --lora-slots")
    record = _embedding_record(args.model)
    if record is not None and _exported_family(record):
        return _convert_encoder(args, record, "litertlm")
    if record is not None:
        return _convert_embedding(args, record)
    if args.npu:
        return _convert_llm_npu(args)
    if args.cache_length is not None:
        raise EmbeddingExportError(
            "--cache-length is for --npu; without it convert litertlm writes the CPU/GPU "
            "bundles, which do not take it"
        )
    if args.calibration_data is not None and not any(
        readback_recipe(r) is not None for r in args.recipe or ()
    ):
        raise EmbeddingExportError(
            "--calibration-data is read with --npu, or by the int4 block-32 recipes (int4, "
            "dynamic_wi4b32_emb8_afp32, dynamic_wi4b32_afp32) whose weights GPTQ computes; "
            f"none of {list(args.recipe or ())} is one"
        )
    if (
        args.weights is not None
        or args.base_litertlm is not None
        or args.base_litertlm_440m is not None
    ):
        raise EmbeddingExportError(
            "--weights, --base-litertlm and --base-litertlm-440m are for an embedding "
            "checkpoint, one whose "
            f"litetune.json `tune --model {EMBEDDING_MODEL}` wrote; {args.model} is not one"
            f"{model_dir_hint(args.model)}. Pick an LLM's quantization with --recipe"
        )
    events = _stream()
    # Explicit beats recorded: a caller who names the base model has a reason,
    # and the recorded one is only ever a convenience for the common case.
    base_model = args.base_model or _read_base_model(args.train_metrics)
    request = ExportRequest(
        model=args.model,
        base_model=base_model,
        output_dir=args.output_dir,
        # Not defaulted here either: `ExportRequest` refuses an empty sweep with
        # the measurement that makes the refusal worth reading.
        recipes=args.recipe or (),
        externalize_embedder=args.externalize_embedder,
        extra_flags=tuple(args.flag),
        timeout_s=(
            args.timeout_s if args.timeout_s is not None else default_export_timeout_s(args.model)
        ),
        auto_provision=not args.no_provision,
        # The block-32 int4 recipes get GPTQ's weights (`int4_gptq`), calibrated on
        # --calibration-data or on the training split `tune` recorded; a checkpoint with no
        # `tune` record beside it on general text (`general_text`); a recorded split not on
        # this machine, or fewer than 16 usable rows, on rows the model writes itself.
        gptq=True,
        calibration_data=args.calibration_data,
        self_calibration=True,
        # No time limit on GPTQ unless one is given: a limit that ends it ends the recipe.
        gptq_timeout_s=args.timeout_s,
    )
    result = run_export(request, events=events)
    delivered = _report(result.as_dict(), lambda: summarise_convert(result), args.json)
    if not delivered:
        # The report is the deliverable when `--json` is on, and a run whose
        # result could not be written has not been reported.
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


# `convert`'s flags that the LLM --npu path does not read: it fixes the exporter flags (the
# family's own). --recipe is read: int8 (the default, stage 1 dynamic_wi8_afp32, then A16W8) or
# int4 (litetune's w4a16 stage-1 recipe); any other is refused (`llm_npu.recipe_problem`).
_NOT_FOR_LLM_NPU = (
    ("flag", "--flag"),
    ("externalize_embedder", "--externalize-embedder"),
    ("weights", "--weights"),
    ("base_litertlm", "--base-litertlm"),
    ("base_litertlm_440m", "--base-litertlm-440m"),
)


def _convert_llm_npu(args: argparse.Namespace) -> int:
    """`convert litertlm --npu` of an LLM checkpoint: a generation bundle per SoC, nothing else."""
    given = [
        flag
        for name, flag in _NOT_FOR_LLM_NPU
        if getattr(args, name) is not None and getattr(args, name) != []
    ]
    if given:
        raise EmbeddingExportError(
            f"{', '.join(given)}: --npu exports an LLM checkpoint with its family's own exporter "
            "flags, and with dynamic_wi8_afp32 then A16W8 static quantization unless --recipe "
            "int4 asks for int4 fully connected weights; nothing else is chosen here"
        )
    recipe_refusal = llm_npu_recipe_problem(args.recipe or ())
    if recipe_refusal:
        raise EmbeddingExportError(recipe_refusal)
    if args.calibration_data is None:
        raise EmbeddingExportError(
            "--npu needs --calibration-data, the training JSONL `prepare` wrote: the NPU "
            "bundle is calibrated on prompts built from it"
        )
    events = _stream()
    request = LlmNpuRequest(
        model=args.model,
        output_dir=args.output_dir,
        socs=tuple(args.npu),
        calibration_data=args.calibration_data,
        cache_length=args.cache_length if args.cache_length is not None else DEFAULT_CACHE_LENGTH,
        base_model=args.base_model or _read_base_model(args.train_metrics),
        timeout_s=args.timeout_s if args.timeout_s is not None else NPU_LLM_TIMEOUT_S,
        auto_provision=not args.no_provision,
        recipes=tuple(args.recipe or ()),
    )
    result = run_llm_npu_export(request, events=events)
    if not _report(result.as_dict(), lambda: summarise_llm_npu(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def _exported_family(record: EmbeddingRecord) -> bool:
    """Whether `record` is a fine-tune of a family `convert` exports (`embedding_encoder`)
    rather than writes into Google's file."""
    family = family_of(record.base_model)
    return family is not None and family.exported


# `convert`'s flags that an exported embedding family's export does not read: it writes the
# checkpoint's own graphs, so there is no published file to name or quantize by --weights, no
# NPU build, and no LLM option. `--recipe` picks its precisions.
_NOT_FOR_ENCODER_EXPORT = ENCODER_EXPORT_UNREAD_FLAGS


def _convert_encoder(args: argparse.Namespace, record: EmbeddingRecord, fmt: str) -> int:
    """`convert onnx|litertlm` of an exported embedding family's checkpoint (bge-small-en-v1.5):
    the checkpoint's own graphs in each precision `--recipe` names, all four by default.

    Every flag it does not read is refused by name rather than ignored.
    """
    from litetune import embedding_encoder

    given = [
        flag
        for name, flag in _NOT_FOR_ENCODER_EXPORT
        # `getattr` with a default: `convert onnx`'s parser has none of litertlm's flags.
        if getattr(args, name, None) is not None and getattr(args, name, None) != []
    ]
    if given:
        raise EmbeddingExportError(
            f"{', '.join(given)}: {args.model} is a {record.base_model} fine-tune, which convert "
            "exports from the checkpoint itself; pick its precisions with --recipe"
        )
    request = embedding_encoder.EncoderExportRequest(
        model=Path(args.model),
        output_dir=Path(args.output_dir),
        format="onnx" if fmt == "onnx" else "litertlm",
        recipes=tuple(args.recipe or ()),
        timeout_s=(
            args.timeout_s if args.timeout_s is not None else embedding_encoder.DEFAULT_TIMEOUT_S
        ),
        auto_provision=not args.no_provision,
    )
    result = embedding_encoder.run_encoder_export(request, record, events=_stream())
    if not _report(result.as_dict(), lambda: embedding_encoder.summarise(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def _convert_embedding(args: argparse.Namespace, record: EmbeddingRecord) -> int:
    """`convert` of an embedding checkpoint: the graft into Google's file, nothing else;
    for one tuned on images, then the splice into Google's text-vision file.

    Every LLM flag given is refused by name rather than ignored.
    """
    given = [
        flag
        for name, flag in _LLM_ONLY_CONVERT_FLAGS
        # `False` is `--no-externalize-embedder`, given; `[]` is no `--flag`.
        if getattr(args, name) is not None and getattr(args, name) != []
    ]
    if given:
        raise EmbeddingExportError(
            f"{', '.join(given)}: {args.model} is an embedding checkpoint, which convert grafts "
            "into Google's EmbeddingGemma 2 file; pick its quantization with --weights"
        )
    events = _stream()
    request = EmbeddingExportRequest(
        model=Path(args.model),
        output_dir=args.output_dir,
        weights=args.weights or default_weights(record),
        base_litertlm=args.base_litertlm,
        base_litertlm_440m=args.base_litertlm_440m,
        npu=tuple(args.npu or ()),
        npu_timeout_s=args.timeout_s if args.timeout_s is not None else NPU_TIMEOUT_S,
        timeout_s=args.timeout_s if args.timeout_s is not None else GRAFT_TIMEOUT_S,
        auto_provision=not args.no_provision,
    )
    result = run_embedding_export(request, record, events=events)
    if not _report(result.as_dict(), lambda: summarise_embedding_convert(result), args.json):
        return EXIT_CODES[Status.ERROR]
    return OUTCOME_EXIT_CODES[result.outcome]


def _towers(args: argparse.Namespace) -> int:
    events, provision = _stream(), not args.no_provision
    if args.add:
        if args.donor is None:
            raise TowersError("--add takes its towers --from another bundle; name it")
        result = add_towers(
            args.model,
            args.output,
            args.add,
            args.donor,
            metadata_from_donor=args.metadata_from_donor,
            events=events,
            auto_provision=provision,
        )
    else:
        if args.donor is not None or args.metadata_from_donor:
            raise TowersError("--from and --metadata-from-donor go with --add, not --drop")
        result = drop_towers(
            args.model, args.output, args.drop, events=events, auto_provision=provision
        )
    delivered = _report(result.as_dict(), lambda: summarise_towers(result), args.json)
    if not delivered:
        logger.error("%s was written, but its --json report could not be delivered", result.output)
    return EXIT_CODES[Status.PASSED] if delivered else EXIT_CODES[Status.ERROR]


def _artifact_line(export: RecipeExport) -> str:
    """One produced artifact. Companion files are named, not folded into one number.

    `--externalize_embedder` writes the embedding as its own section *inside* the
    `.litertlm`, not beside it: the same 270M model measures 285,577,392 bytes
    without the flag and 455,759,152 with it, both as one file. So this normally
    prints one number and the companion clause never fires.

    It is kept anyway, and is not dead code: `shipped_bytes` is the sum of
    everything the recipe produced and `artifact_bytes` is the model file alone,
    so a toolchain version that starts emitting a sidecar shows up here as a
    named difference instead of silently making every recorded size wrong.
    """
    beside = (export.shipped_bytes or 0) - (export.artifact_bytes or 0)
    companions = f" (+{beside:,} bytes beside it)" if beside > 0 else ""
    # Named on the line, not only in the JSON: a bundle without it floods on a GPU
    # and looks identical to one with it from every other field here.
    gpu = describe_gpu_activation(export.gpu_activation)
    line = (
        f"  {export.recipe}: {export.artifact_bytes:,} bytes{companions} "
        f"in {export.seconds:.1f}s, {gpu} — {export.artifact}"
    )
    if export.check.caveat:
        # On the artifact's own line: a bundle whose int4 weights were rounded to nearest is
        # usable and worse than asked for, and must not read like the others.
        line = f"! {line.lstrip()}\n    ! {export.check.caveat}"
        line = "  " + line
    return line


def summarise_convert(result: ExportResult) -> list[str]:
    plan = result.request.plan
    lines = [f"outcome: {result.outcome.value}"]
    if plan.rules is not None:
        lines.append(f"  model family: {plan.rules.family}")
    for flag in plan.added:
        lines.append(
            f"  added {flag} (required by {plan.rules.family if plan.rules else 'litetune'})"
        )
    decision = result.request.decision_record()
    if decision is not None:
        lines.append(
            f"  decision checkpoint: {decision['prefill_lengths']} "
            f"({decision['prefill_lengths_source']})"
        )
    template = result.chat_template
    if template is not None and template.source == "canonical":
        # The file the marker above stood for, which no flag in the plan names.
        lines.append(
            f"  chat template: {template.path}, LiteRT-LM's {template.canonical}, which renders "
            f"single turns as the checkpoint's own (sha256 {template.template_sha256[:12]}) does"
        )
    elif template is not None:
        lines.append(
            f"  chat template: {template.path}, the checkpoint's own (sha256 "
            f"{template.template_sha256[:12]}) behind litetune's text-parts block"
        )
    for export in result.exports:
        if export.ok and export.artifact is not None:
            lines.append(_artifact_line(export))
        else:
            lines.append(f"  {export.recipe}: {export.check.outcome.value} — {export.check.detail}")
    if result.not_attempted:
        lines.append(f"  not attempted: {', '.join(result.not_attempted)}")
    if isinstance(result.comparison, SizeComparison):
        lines.append(
            f"  size spread {result.comparison.spread_share:.4%} between "
            f"{result.comparison.smallest} and {result.comparison.largest}; accuracy is not "
            "observable at export time"
        )
    for text in result.recommendations:
        lines.append(f"  recommendation: {text}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    if result.artifacts:
        # Never omitted when there is an artifact: a file of the right size that
        # loads without error is the documented shape of a bad conversion.
        lines.append("  produced, not verified: run `litetune verify` on each artifact")
    return lines


# ---------------------------------------------------------------------------
# bundle
# ---------------------------------------------------------------------------


# What `verify` calls its two measurement points, and what a bundle calls them.
# The reference's name depends on what it was: against the float twin it is the
# tuned model in float, against an untuned base it is the base. Getting this
# wrong would file a measurement under a point it is not.
_REFERENCE_POINT: dict[str, str] = {
    ReferenceRole.FLOAT_TWIN.value: "tuned_float",
    ReferenceRole.UNTUNED_BASE.value: "base_float",
}


def measurements_from_verify(manifest: dict[str, Any]) -> dict[str, Any]:
    """Map a verify manifest's measurement points onto the bundle's names."""
    # `or {}` keeps a non-empty list, and `.get` on a list raises through to
    # `main`'s catch-all as exit 4 -- "could not check" about a model, for a
    # malformed file. The manifest is a document this function did not build.
    measured = _mapping(manifest.get("measurements"))
    role = _mapping(manifest.get("reference")).get("role", ReferenceRole.FLOAT_TWIN.value)
    points: dict[str, Any] = {}
    candidate = measured.get("candidate")
    if isinstance(candidate, dict) and candidate.get("available") is not False:
        points["tuned_converted"] = candidate
    # A decision's reference scores every held-out row and its runtime
    # `engine_rows` of them; the float point that sits beside the converted one is
    # the reference on the runtime's own rows, or the two would differ in what
    # they were asked as well as in what they ran on.
    decision = _mapping(manifest.get("scorer")).get("name") == SCORER
    reference = measured.get("reference_on_runtime_rows" if decision else "reference")
    if isinstance(reference, dict) and reference.get("available") is not False:
        name = (
            _REFERENCE_POINT[ReferenceRole.FLOAT_TWIN.value]
            if decision
            else _REFERENCE_POINT.get(role)
        )
        if name is not None:
            points[name] = reference
    return points


def _candidate_engine(manifest: dict[str, Any]) -> dict:
    measured = _mapping(manifest.get("measurements"))
    return _mapping(_mapping(measured.get("candidate")).get("engine"))


def cpu_from_verify(manifest: dict[str, Any]) -> str | None:
    """The CPU model a verify manifest's litert-lm candidate computed on, or None."""
    engine = _candidate_engine(manifest)
    cpu = engine.get("cpu") if engine.get("engine") == "litert-lm" else None
    model = cpu.get("model") if isinstance(cpu, dict) else None
    return model if isinstance(model, str) and model else None


def cpu_features_from_verify(manifest: dict[str, Any]) -> str | None:
    """The recorded instruction-set features of that CPU, space-separated, or None.

    The model name alone does not identify a CPU: one Intel name has been seen
    both with AVX-512 and without it (MEASUREMENTS.md, "Which runtime a number
    was taken on").
    """
    engine = _candidate_engine(manifest)
    cpu = engine.get("cpu") if engine.get("engine") == "litert-lm" else None
    flags = cpu.get("flags") if isinstance(cpu, dict) else None
    if not isinstance(flags, list) or not all(isinstance(f, str) for f in flags):
        return None
    return " ".join(flags)


def runtime_from_verify(manifest: dict[str, Any]) -> str | None:
    """The litert-lm version a verify manifest's candidate was measured on, or None.

    The version the driver script read off its own installation; for a manifest
    that predates that record, the runtime pin its environment declared. Two
    runtimes are not to be assumed to give each
    other's answers (MEASUREMENTS.md, "Which runtime a number was taken on"), so
    a bundle records this and not the pin of whichever litetune packs it.
    """
    engine = _candidate_engine(manifest)
    if engine.get("engine") != "litert-lm":
        return None
    installed = engine.get("runtime_version")
    if isinstance(installed, str) and installed:
        return installed
    if "runtime_version" in engine:
        # Asked and not answered: a manifest from this version whose driver
        # could not read its runtime. The pin beside it is what was asked for,
        # not what ran -- verify's own limitation says as much.
        return None
    # A manifest from before the text path recorded the version: the pin is
    # the only record there is, and 0.1.x pinned one runtime throughout.
    requirements = engine.get("requirements")
    for requirement in requirements if isinstance(requirements, list) else ():
        if isinstance(requirement, str):
            name, sep, version = requirement.partition("==")
            if sep and name.strip() == "litert-lm" and version.strip():
                return version.strip()
    return None


def _runtime_established(
    manifest: dict[str, Any], pinned: dict[str, str]
) -> tuple[dict[str, str], tuple[str, ...]]:
    """`established_against` for a bundle, and what to say where it is not certain."""
    established = dict(pinned)
    notes: list[str] = []
    cpu = cpu_from_verify(manifest) if manifest else None
    if cpu is not None:
        established["cpu"] = cpu
        features = cpu_features_from_verify(manifest)
        if features is not None:
            established["cpu_features"] = features
    if not manifest or _candidate_engine(manifest).get("engine") != "litert-lm":
        # No measurement of a litert-lm candidate to attribute: the pins stand,
        # and there is no runtime a note could be about.
        return established, ()
    if cpu is None:
        notes.append(
            "the verify manifest does not record which CPU model its candidate computed on, and "
            "two CPU models are not to be assumed to give the same arithmetic -- an Intel and "
            "an AMD server CPU did not -- so these numbers cannot be matched to another bundle's"
        )
    measured_on = runtime_from_verify(manifest)
    ours = pinned.get("litert-lm")
    if measured_on is None:
        notes.append(
            "the verify manifest does not record which litert-lm its candidate ran on, so "
            f"established_against names this litetune's pin, litert-lm {ours}, which is not "
            "established to be the runtime the measurements were taken on"
        )
        return established, tuple(notes)
    established["litert-lm"] = measured_on
    engine = _candidate_engine(manifest)
    if not isinstance(engine.get("runtime_version"), str):
        notes.append(
            f"the verify manifest records its runtime pin, litert-lm {measured_on}, and not the "
            "version it read at run time, which it predates; established_against takes the pin"
        )
    if measured_on != ours:
        notes.append(
            f"the measurements were taken on litert-lm {measured_on}, and this litetune pins "
            f"{ours}. Two runtimes are not to be assumed to give the same answers, so these "
            "numbers describe "
            f"the bundle on {measured_on}; re-run verify with this litetune, on the same CPU "
            f"model, to measure it on {ours}"
        )
    return established, tuple(notes)


def _bundle_prompt_mode(
    args: argparse.Namespace, recorded: Mapping[str, Any]
) -> tuple[PromptMode, str]:
    """The mode the contract declares, and a note saying where it came from.

    The training record is what the weights learned, so it is the source and
    `--prompt-mode` can only agree with it. Retyping it by hand was how a bundle
    could tell an application to call a model in the mode it was not trained in.
    """
    raw = recorded.get("prompt_mode")
    trained: PromptMode | None = None
    if raw is not None:
        try:
            trained = parse_prompt_mode(raw, str(args.train_metrics))
        except ValueError as exc:
            raise BundleInputError(str(exc)) from None
    declared = PromptMode(args.prompt_mode) if args.prompt_mode else None
    if trained is not None and declared is not None and declared is not trained:
        raise BundleInputError(
            f"--prompt-mode is {declared.value}, but {args.train_metrics} records that the model "
            f"was trained {trained.value}. A contract telling the application to call it "
            f"{declared.value} produces a fluent wrong answer; leave out --prompt-mode, or pass "
            "the metrics of the run that produced this model"
        )
    if trained is not None:
        decision = recorded.get("prompt_mode_decision")
        how = decision.get("source") if isinstance(decision, Mapping) else None
        return trained, (
            f"prompt mode {trained.value} taken from the training run's record"
            + (f" ({how})" if how else "")
        )
    if declared is not None:
        return declared, f"prompt mode {declared.value} declared with --prompt-mode"
    raise BundleInputError(
        "no prompt mode: pass --train-metrics from the tune run that produced this model, or "
        "--prompt-mode. It is never defaulted: a runtime cannot infer it, and the wrong one is a "
        "fluent wrong answer"
    )


EMBEDDING_BUNDLE_REFUSED = (
    "{model} is an embedding fine-tune's {what}. The embedding path ends at `convert litertlm` "
    "and `verify`: `bundle` assembles a generative model's deliverable (declarations, calling "
    "contract), which an embedding model has none of. The application loads the "
    "{artifact} that `convert litertlm` wrote through EmbeddingModel.createDecider"
)


def _embedding_bundle_input(model: Path) -> str | None:
    """What `model` is, when it is an embedding checkpoint or the file `convert` wrote from one.

    The file is recognised by the `convert.json` beside it (`embedding_export`
    writes the report next to the artifact). A report that cannot be read
    proves nothing either way, so such a file goes on to `bundle`'s own checks.
    """
    if _embedding_record(str(model)) is not None:
        return "checkpoint"
    report = model.parent / EMBEDDING_REPORT_NAME
    if model.is_file() and report.is_file():
        try:
            loaded = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("%s could not be read as a convert report", report, exc_info=True)
            return None
        if isinstance(loaded, dict) and loaded.get("schema") == EMBEDDING_CONVERT_SCHEMA:
            return "converted file"
    return None


def _bundle_lora(args: argparse.Namespace) -> int:
    """`bundle --lora-file`: the adapter, with what verify measured through it -- the decision,
    or for a generative task how the prompts were sent.

    Every flag of a merged bundle that this path does not read is refused by name.
    """
    given = [
        flag
        for flag, value in (
            ("--declarations", args.declarations),
            ("--adapter", args.adapter),
            ("--train-metrics", args.train_metrics),
            ("--prompt-mode", args.prompt_mode),
            ("--status", args.status),
            ("--stop-token", args.stop_token),
            ("--note", args.note),
            ("--context-length", args.context_length),
            ("--wire-convention", args.wire_convention),
        )
        # `[]` is the default of the repeatable flags: none given.
        if value is not None and value != []
    ]
    if given:
        raise LoraError(f"{', '.join(given)} do(es) not apply with --lora-file")
    if args.verify_manifest is None:
        raise LoraError(
            "--lora-file needs --verify-manifest: the copy carries what verify measured through "
            "the file"
        )
    manifest = _load_json(Path(args.verify_manifest), BundleInputError)
    if not isinstance(manifest, dict):
        raise BundleInputError(
            f"{args.verify_manifest} holds {type(manifest).__name__}, not a manifest object"
        )
    measured = manifest.get("lora")
    measured_base = (measured.get("base") if isinstance(measured, dict) else None) or {}
    if not isinstance(measured_base, dict):
        raise BundleInputError(
            f"{args.verify_manifest}: lora.base holds {type(measured_base).__name__}, not the "
            "record of the base verify measured"
        )
    named = (args.base_model, args.base_model_revision)
    recorded = (measured_base.get("base_model"), measured_base.get("base_model_revision"))
    if measured_base and named != recorded:
        raise LoraError(
            f"--base-model {named[0]} --base-model-revision {named[1]}, and the base verify "
            f"measured was exported from {recorded[0]} at {recorded[1]}"
        )
    result, status = bundle_adapter(
        args.model,
        args.lora_file,
        manifest,
        args.output_dir,
        auto_provision=not getattr(args, "no_provision", False),
        events=_stream(),
    )
    lines = [f"  {c.outcome.value}: {c.name} — {c.detail}" for c in result.checks.checks]
    lines += [f"  note: {text}" for text in result.record.get("limitations", ())]
    if not _report(
        {"checks": result.checks.as_dict(), "adapter": result.record}, lambda: lines, args.json
    ):
        return EXIT_CODES[Status.ERROR]
    if result.artifact is None:
        # Nothing was bundled: the exit code is the check's.
        return OUTCOME_EXIT_CODES[result.checks.outcome]
    # The copy is written and carries verify's status, which the check follows
    # (`lora_export.bundle_adapter`); the exit code is that status's.
    return EXIT_CODES.get(Status(status), EXIT_CODES[Status.FAILED_HARNESS])


def _bundle(args: argparse.Namespace) -> int:
    if getattr(args, "lora_file", None) is not None:
        return _bundle_lora(args)
    events = _stream()

    if (what := _embedding_bundle_input(args.model)) is not None:
        raise BundleInputError(
            EMBEDDING_BUNDLE_REFUSED.format(
                model=args.model, what=what, artifact=EMBEDDING_ARTIFACT_NAME
            )
        )

    # The same refusal a spec file gets. `--base-model-revision main` was
    # accepted here while `base_model.revision: main` was refused there, so the
    # bundle -- the artifact whose whole purpose is to record what it was built
    # from -- was the lenient path.
    refusal = mutable_ref_refusal(args.base_model_revision, "--base-model-revision")
    if refusal:
        raise BundleInputError(refusal)

    manifest: dict[str, Any] = {}
    if args.verify_manifest is not None:
        manifest = _load_json(args.verify_manifest, BundleInputError)
        if not isinstance(manifest, dict):
            raise BundleInputError(
                f"{args.verify_manifest} holds {type(manifest).__name__}, not a manifest object"
            )
        # Before anything is written: the manifest's status and measurements are
        # about the bytes verify hashed, and a bundle of other bytes carrying them
        # would say a model passed that was never measured (audit 2026-12-17 #1).
        mismatch = _measured_model_problem(Path(args.model), manifest)
        if mismatch is not None:
            raise BundleInputError(f"{args.verify_manifest}: {mismatch}")
        if isinstance(manifest.get("lora"), dict):
            # `verify --lora-file` records the base as `model`, so the digest above
            # matches the base alone, while the status and measurements are of the
            # base with the adapter.
            raise BundleInputError(
                f"{args.verify_manifest} measured {args.model} with a LoRA file; its status "
                "and measurements are of the two together. Bundle it with --lora-file"
            )

    # A status string this version does not know is a fact about the file, not
    # about the model, so it lands in `REFUSALS` and exits "could not check"
    # rather than as an anonymous ValueError from `main`'s catch-all.
    try:
        recorded_status = (
            RunStatus(manifest["status"]) if manifest.get("status") else RunStatus.INCONCLUSIVE
        )
        status = RunStatus(args.status) if args.status else recorded_status
    except ValueError as exc:
        raise BundleInputError(f"unrecognised run status: {exc}") from None
    # `--status` carries a verdict in for a bundle with no manifest. Beside one it
    # may repeat verify's status or record a worse one, never a better one: that
    # turned a failed_harness verify into a passed bundle, exit 0 (audit
    # 2026-12-17 #2). Worse means: anything instead of passed, or a harness fault
    # (failed_harness, error) in `worst_status`'s order, which puts a measured
    # failure (failed_gate, failed_smoke) above any harness fault. Not a move between a
    # verdict about the model (failed_gate, failed_smoke) and "not established"
    # (inconclusive, unmeasured), in either direction: each would claim something
    # verify did not find.
    if args.status and args.verify_manifest is not None:
        worse = recorded_status is RunStatus.PASSED or (
            status in (RunStatus.FAILED_HARNESS, RunStatus.ERROR)
            and worst_status((status, recorded_status)) is status
        )
        if status is not recorded_status and not worse:
            shown = manifest.get("status") or "no status (read as inconclusive)"
            raise BundleInputError(
                f"--status {status.value}: verify recorded {shown} in "
                f"{args.verify_manifest}, and --status may repeat it or record a worse one, "
                "not a better one; bundling re-measures nothing"
            )
    # A stop token typed from memory and one taken from the run that produced
    # the model are different claims. Training records which terminator it
    # supervised; preferring it here means an empty declaration is a choice
    # rather than an oversight -- and a bundle whose runtime waits for a token
    # the model was never trained to emit does not stop.
    stop_tokens = tuple(args.stop_token)
    terminator_note = None
    recorded: dict[str, Any] = {}
    if args.train_metrics is not None:
        loaded = _load_json(args.train_metrics, BundleInputError)
        if not isinstance(loaded, dict):
            raise BundleInputError(
                f"{args.train_metrics} holds {type(loaded).__name__}, not training metrics"
            )
        recorded = loaded
    prompt_mode, prompt_mode_note = _bundle_prompt_mode(args, recorded)
    if not stop_tokens:
        term = (recorded.get("turn_terminator") or {}).get("text")
        if term:
            stop_tokens = (term,)
            terminator_note = (
                "stop token taken from the training run's recorded terminator "
                f"({(recorded.get('turn_terminator') or {}).get('source')})"
            )

    # Terminators the family needs that the training run could not record. Added
    # after the recorded one and never instead of it: the run observed what the
    # model was trained to emit, and this observes what the serving convention
    # additionally requires it to stop at. Both are named in the notes, because
    # "the bundle declares two stop tokens" and "litetune added one of them" are
    # different claims and the report is where a reader tells them apart.
    #
    # This completes the *contract*, not the artifact: the `.litertlm` already
    # carries the same terminator as a token id. A consumer reading contract.json
    # instead of parsing the bundle's protobuf was the one being short-changed.
    family_stops, stop_reason = models.stop_tokens_for(args.base_model)
    added_stops = tuple(t for t in family_stops if t not in stop_tokens)
    unrecorded_primary = added_stops and not stop_tokens
    if added_stops:
        stop_tokens = stop_tokens + added_stops
        terminator_notes = tuple(n for n in (terminator_note,) if n) + (
            f"litetune added the stop token(s) {', '.join(added_stops)} for "
            f"{args.base_model}: {stop_reason}",
        )
        if unrecorded_primary:
            # The family token supplements the trained terminator; it must not
            # stand in for it. A bundle declaring only "stop where the app takes
            # over" and not "stop at the end of the turn" is worse than one
            # declaring nothing, because it looks specified.
            terminator_notes += (
                "the stop token(s) above are the only ones declared: no training run was "
                "supplied (--train-metrics) and none was named (--stop-token), so the "
                "terminator the model was actually trained to emit is unrecorded. Declaring "
                "only the family's token tells the runtime where the application takes over "
                "and not where the turn ends",
            )
    else:
        terminator_notes = tuple(n for n in (terminator_note,) if n)

    decision = _decision_payload(manifest)
    if decision is not None:
        # The section is written only for the status verify recorded: an
        # override, or a default standing in for a missing one, would put a
        # failed verify's calibration into the file.
        if args.status:
            raise BundleInputError(
                f"--status {args.status}: a decision model is given its section for the status "
                f"verify recorded, {manifest.get('status')}, and --status does not replace it"
            )
        if not manifest.get("status"):
            raise BundleInputError(
                "the verify manifest records no status, and a decision model is given its "
                "section only for a verify that passed or was inconclusive"
            )
        _check_decision(decision, manifest, recorded, prompt_mode, args.train_metrics)
    try:
        structured_output = structured.bundle_section(manifest)
    except structured.SchemaError as exc:
        raise BundleInputError(f"{args.verify_manifest}: {exc}") from exc
    schema_note = None
    if structured_output is not None:
        schema_note = structured.schema_note(structured_output["schema"])
        structured_output = structured.with_app_schema(structured_output)
    if structured_output is not None and args.declarations is not None:
        raise BundleInputError(
            "--verify-manifest measured a structured-output model, which answers with a JSON "
            "value its schema describes and calls no tools; drop --declarations"
        )
    if decision is None and structured_output is None and args.declarations is None:
        raise BundleInputError(
            "--declarations is required: the bundle records the tools its model is called with. "
            "Only a decision model, whose --verify-manifest carries a decision section, and a "
            "structured-output model, whose manifest carries its schema, have none"
        )
    if decision is not None and args.declarations is not None:
        raise BundleInputError(
            "--verify-manifest measured a decision model, which answers with an option id and "
            "calls no tools; drop --declarations"
        )
    established_against, runtime_notes = _runtime_established(manifest, versions_from(envs.RUNTIME))
    # A model trained on rows with a video: how an application sends it one, from the training
    # record that says so.
    try:
        video = video_section(recorded.get(llm_video.RECORD_KEY), args.base_model, Path(args.model))
    except VideoArtifactError as exc:
        raise BundleInputError(str(exc)) from exc
    except ContractError as exc:
        raise BundleInputError(f"{args.train_metrics}: {exc}") from exc
    if video is None and _measured_video(manifest):
        raise BundleInputError(
            f"{args.verify_manifest} measured rows with a video (harness.pictures.video), and "
            + (
                "no --train-metrics gives the training record"
                if args.train_metrics is None
                else f"{args.train_metrics} records no training on video"
            )
            + ": the contract's video block, how an application samples and sends the frames, "
            "is read from that record, and a bundle without it would not say"
        )
    contract = Contract(
        prompt_mode=prompt_mode,
        wire_convention=(WireConvention(args.wire_convention) if args.wire_convention else None),
        # The runtime the verify manifest's candidate ran on, where it records
        # one; the runtime's pins otherwise, said so in the limitations.
        established_against=established_against,
        base_model=args.base_model,
        base_model_revision=args.base_model_revision,
        # Which declarations the model was trained against, from the run that
        # trained it. `bundle` refuses a file that hashes differently: the same
        # weights against another tool list are another model to the caller. A
        # record from before `tune` took declarations carries none, and the
        # bundle then records the digest of the file it was given.
        declarations_sha256=recorded.get("declarations_sha256"),
        context_length=args.context_length,
        stop_tokens=stop_tokens,
        notes=tuple(args.note) + terminator_notes + (prompt_mode_note,),
        structured_output=structured_output,
        video=video,
    )
    request = BundleRequest(
        output_dir=args.output_dir,
        model=args.model,
        adapter=args.adapter,
        declarations=args.declarations,
        decision=decision,
        verified_sha256=(
            _mapping(manifest.get("model")).get("sha256") if decision is not None else None
        ),
        contract=contract,
        status=status,
        measurements=measurements_from_verify(manifest),
        attribution=manifest.get("attribution") or {},
        limitations=tuple(manifest.get("limitations") or ())
        + runtime_notes
        + ((schema_note,) if schema_note is not None else ())
        + tuple(models.limitations_for(args.base_model))
        # Only when there are declarations to order. A model called without
        # tools cannot be affected by this, and a limitation that does not
        # apply teaches readers to skim them.
        + (
            (
                "--wire-convention was not given, so this bundle does not record which property "
                "order its declarations were rendered in. The two conventions in the field "
                "disagree for every declaration with more than one property, and on the base "
                "checkpoint the wrong one costs a resolved 0.019-0.036 exact match -- as a wrong "
                "argument value, not a reordered one. A consumer has to guess.",
            )
            if args.wire_convention is None and args.declarations is not None
            else ()
        )
        # A tag can be moved. Recorded rather than refused: it still pins
        # something, and the bundle is where a reader finds out how much.
        + tuple(weak_revision_limitations(args.base_model_revision, "--base-model-revision")),
    )
    result = build_bundle(request, events=events)
    delivered = _report(result.as_dict(), lambda: summarise_bundle(result), args.json)
    if not delivered:
        return EXIT_CODES[Status.ERROR]
    return EXIT_CODES[Status(result.status.value)]


def _measured_model_problem(model: Path, manifest: dict[str, Any]) -> str | None:
    """Why `model` cannot be shown to be what the verify manifest measured; None when it is.

    A file is matched by the sha256 verify recorded (`verify._model_provenance`), an ONNX
    folder by the digest of every file in it (`verify._onnx_provenance`, the same
    `onnx_convert.folder_digests`). A manifest that records neither cannot be matched to any
    file, so it is a refusal too: its status and measurements would travel with bytes nobody
    showed it measured.
    """
    measured = _mapping(manifest.get("model"))
    if measured.get("kind") == "onnx":
        recorded_files = measured.get("files")
        if not isinstance(recorded_files, dict) or not recorded_files:
            return (
                "the verify manifest records no file digests for the folder it measured, so "
                f"{model} cannot be matched to it"
            )
        if not is_onnx_folder(model):
            return f"verify measured an ONNX folder, and {model} is not one"
        try:
            files, _ = folder_digests(model)
        except OSError as exc:
            return f"the files of {model} could not be read to match them to the manifest: {exc}"
        on_disk = files.as_dict()
        if on_disk == recorded_files:
            return None
        differ = sorted(
            name
            for name in set(on_disk) | set(recorded_files)
            if on_disk.get(name) != recorded_files.get(name)
        )
        return (
            f"{model} is not the folder verify measured: {', '.join(differ[:5])}"
            f"{' and others' if len(differ) > 5 else ''} differ(s) in name, size or sha256"
        )
    recorded = measured.get("sha256")
    if not isinstance(recorded, str) or not recorded:
        return (
            "the verify manifest records no sha256 for the file it measured, so "
            f"{model} cannot be matched to it"
        )
    if not model.is_file():
        return f"verify measured a file (sha256 {recorded[:16]}), and {model} is not a file"
    try:
        digest = hash_file(model).split(":", 1)[-1]
    except OSError as exc:
        return f"{model} could not be read to match it to the manifest: {exc}"
    if digest != recorded.split(":", 1)[-1]:
        return (
            f"{model} is not the file verify measured (sha256 {digest[:16]} against "
            f"{recorded.split(':', 1)[-1][:16]})"
        )
    return None


def _decision_payload(manifest: dict[str, Any]) -> dict[str, Any] | None:
    """The decision section a decision manifest carries, or `None` for any other manifest."""
    if _mapping(manifest.get("scorer")).get("name") != SCORER:
        return None
    decision = _mapping(manifest.get("decision"))
    payload = _mapping(_mapping(decision.get("section")).get("payload"))
    if not payload:
        raise BundleInputError(
            "the verify manifest measured a decision model but carries no decision section: "
            "verify did not reach the calibration, so there is nothing to bundle"
        )
    fit = _mapping(decision.get("fit"))
    error_budget = calibration.C1 in (payload.get("abstain_rule"), fit.get("rule"))
    if payload.get("type") == "choice" and error_budget:
        # Whatever the status: a threshold verify did not certify is not bundled.
        if not fit.get("certification"):
            raise BundleInputError(
                "the verify manifest's abstain threshold was verified before thresholds were "
                "certified (it records no certification); run verify again"
            )
        if payload.get("abstain_below") is None:
            raise BundleInputError(
                "the verify manifest carries no abstain threshold: verify certified none for "
                "this decision, so there is no decision to bundle. More calibration rows "
                "(`prepare --calibration-size`) can let one be certified; run verify again"
            )
    return payload


def _measured_video(manifest: Any) -> bool:
    "Whether a verify manifest records rows with a video (`PictureInputs.as_dict`'s `video`)."
    harness = manifest.get("harness") if isinstance(manifest, Mapping) else None
    pictures = harness.get("pictures") if isinstance(harness, Mapping) else None
    return isinstance(pictures, Mapping) and pictures.get("video") is not None


def _check_decision(
    payload: dict[str, Any],
    manifest: dict[str, Any],
    recorded: Mapping[str, Any],
    prompt_mode: PromptMode,
    train_metrics: Path | None,
) -> None:
    """Refuse a decision that is not the one the model was trained on.

    The section is written into the file as verify's manifest carries it, and the
    only tie between that payload and the training run was the manifest's own
    word, so each digest recorded for the decision is held against the payload's.
    """
    if prompt_mode is not PromptMode.RUNTIME_RENDERED:
        raise BundleInputError(
            f"the bundle's prompt mode is {prompt_mode.value}, and tune trains a decision only "
            f"in {PromptMode.RUNTIME_RENDERED.value}; a decision section on a model trained "
            "otherwise would be asked in a form it never learned. Pass the metrics of the tune "
            "run that produced this model"
        )
    try:
        digest = decision_of_section(payload).digest()
    except DecisionError as exc:
        raise BundleInputError(
            f"the decision section in the verify manifest is not a decision: {exc}"
        ) from None
    # Both are written whenever there is a decision: verify records the digest
    # beside the payload, and a `tune --decision` run in its metrics. A missing
    # one is a manifest or metrics from another run, not a pass.
    recorded_digests = [
        ("the verify manifest", _mapping(manifest.get("decision")).get("decision_sha256"))
    ]
    if train_metrics is not None:
        recorded_digests.append((str(train_metrics), recorded.get("decision_sha256")))
    for where, expected in recorded_digests:
        if expected is None:
            raise BundleInputError(
                f"{where} records no decision digest, and every run that measured or trained "
                "this decision records one: it comes from another run, so the section is not "
                "written into the file"
            )
        if expected != digest:
            raise BundleInputError(
                f"the decision section hashes to {digest}, and {where} records {expected} for the "
                "decision; the section is not the decision this model was measured and trained "
                "on, so it is not written into the file"
            )


def summarise_bundle(result: BundleResult) -> list[str]:
    contract = result.request.contract
    lines = [
        f"status: {result.status.value}",
        f"  {len(result.members)} file(s) in {result.request.output_dir}",
        f"  contract: prompt mode {contract.prompt_mode.value}, base {contract.base_model}"
        f"@{contract.base_model_revision}",
    ]
    if contract.decision is not None:
        lines.append(
            f"  decision section {contract.decision.get('section')}: sha256 "
            f"{str(contract.decision.get('section_sha256', '')).split(':')[-1][:16]}"
        )
        lines.append("  use it with:")
        call = str(contract.decision.get("dart", ""))
        lines.extend(f"    {line}" for line in call.splitlines())
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    if result.withheld_section is not None:
        lines.append(f"  decision section withheld — {result.withheld_section.detail}")
    if result.missing_measurements:
        lines.append(f"  measurements not made: {', '.join(result.missing_measurements)}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    return lines


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


HANDLERS = {
    "verify": _verify,
    "prepare": _prepare,
    "tune": _tune,
    "convert": _convert,
    "bundle": _bundle,
    "towers": _towers,
    "env": _env,
}


def main(argv: list[str] | None = None) -> int:
    """Every exit code this tool produces comes from here.

    Which means every path out of it has to survive a reader that closed the
    pipe. Three attempts got this wrong in three different places -- the
    result write, argparse's own output, and the refusal messages printed by
    the handlers below -- each time leaving `Py_FinalizeEx` to turn the unread
    buffer into status 120, or returning 0 for a request that failed. The
    structure here is: decide the code, then write, then make sure nothing is
    left in a buffer aimed at a dead pipe.
    """
    # argparse writes usage errors straight to stderr, and whether that raises
    # here or at interpreter exit depends on the version -- 3.11 wraps the write
    # in `except OSError: pass`, 3.10 does not. Both paths are covered below;
    # what matters is that neither returns 0.
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        # `--help` and usage errors. argparse printed and exited; the write is
        # buffered, so a closed pipe does not raise here -- it raises during the
        # interpreter's exit flush. Flushing inside the guard is what makes it
        # observable, and `exc.code` is what argparse decided: 0 for help, 2 for
        # a usage error. Returning 0 for both reported a malformed command line
        # as success.
        if not _flush_streams():
            _silence_streams()
            # Not 2: that is `inconclusive`, a claim about a measurement, and
        # `_Parser` exists to stop this command emitting it for a request
        # it would not run.
        return exc.code if isinstance(exc.code, int) else EXIT_CODES[Status.ERROR]
    except OSError as exc:
        # The parser could not report. A usage error is still a usage error, and
        # returning 0 here reported a malformed command line as success.
        if not _a_closed_pipe(exc):
            raise
        _silence_streams()
        return EXIT_CODES[Status.ERROR]

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    _close_progress_line_before_logs()
    code = _dispatch(args)
    if not _flush_streams():
        # Anything still buffered is aimed at a reader that is gone. Silence
        # both streams so the interpreter's own flush cannot raise after this
        # function has already decided the answer.
        _silence_streams()
    return code


def _a_closed_pipe(exc: OSError) -> bool:
    """Whether a failed write means the reader of the pipe had gone.

    `BrokenPipeError` says so on POSIX. Windows says it with `EINVAL`: a write
    to a pipe whose reader has gone fails that way there -- CPython's own
    `Popen._stdin_write` ignores it for exactly that reason ("bpo-19612,
    bpo-30418: On Windows, stdin.write() fails with EINVAL if the child
    process exited or if the child process is still running but closed the
    pipe", `Lib/subprocess.py`). It reaches `main` on CPython 3.10 only:
    argparse's `_print_message` writes without a guard there and swallows
    `OSError` from 3.11 (`Lib/argparse.py`). Measured on windows-latest,
    CPython 3.10.11: a usage error with stderr closed exited 120, the code
    `Py_FinalizeEx` leaves, instead of 4.

    `EINVAL` counts only on Windows, so nothing changes on POSIX: an `EINVAL`
    there is some other fault, and is raised as before.
    """
    if isinstance(exc, BrokenPipeError):
        return True
    return sys.platform == "win32" and exc.errno == errno.EINVAL


def _flush_streams() -> bool:
    """Flush stdout and stderr. False if a reader had closed one of them."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (BrokenPipeError, ValueError):
            return False
        except OSError:
            return False
    return True


def _dispatch(args: argparse.Namespace) -> int:
    """Run the command and convert every failure into a code."""
    try:
        return _run(args)
    except BrokenPipeError:
        # `2>&1 | head` while the run is still going: the event stream writes
        # progress to stderr, so this aborts the command partway. There is no
        # verdict yet, and returning 0 turned a failing bundle into a passing
        # one -- the single thing this tool exists to prevent.
        #
        # A closed pipe *after* the result is written is a different case and
        # never reaches here: `_report` absorbs it and the verdict stands.
        logger.debug("stderr closed mid-run", exc_info=True)
        return EXIT_CODES[Status.ERROR]
    except REFUSALS as exc:
        # litetune will not run this request, and said why. Not a verdict about
        # any model, so it shares the "could not check" code and not the
        # "failed" one. The reason is printed rather than logged: these messages
        # exist to be read by the person who typed the command. `_say` because
        # this print is itself on a stream that may be gone, and a refusal that
        # cannot be printed is still a refusal.
        logger.debug("litetune %s refused the request", args.command, exc_info=True)
        _say(f"litetune {args.command} did not run: {exc}")
        _say("no claim is made about the model")
        return EXIT_CODES[Status.ERROR]
    except envs.StageInterrupted as exc:
        # A termination signal reached litetune while a stage was running. It
        # is not an `Exception`, so it would otherwise pass this boundary
        # untouched and end the process on an uncaught traceback -- which
        # CPython exits 1 for, and 1 is this tool's code for a failed gate.
        # Measured: an uncaught `StageInterrupted` gives 1 where the
        # `KeyboardInterrupt` it replaced gave 130. The run is over either way;
        # what must not happen is a signal being reported as a verdict.
        logger.debug("litetune %s was interrupted by a signal", args.command, exc_info=True)
        _say(f"litetune {args.command} was interrupted: {exc}")
        _say("no claim is made about the model")
        return EXIT_CODES[Status.ERROR]
    except Exception:  # noqa: BLE001 - top-level boundary: a crash must not read as a verdict
        logger.exception("litetune %s could not run", args.command)
        _say(
            f"status: {Status.ERROR.value} — litetune could not complete the run; "
            "no claim is made about the model"
        )
        return EXIT_CODES[Status.ERROR]


def _close_progress_line_before_logs() -> None:
    """Have every root handler end an open progress line before writing a record.

    Once per handler: `main` may run more than once in a process.
    """
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, CloseProgressLine) for f in handler.filters):
            handler.addFilter(CloseProgressLine())


def _say(message: str) -> None:
    """Write to stderr, and do not let a closed pipe replace the verdict."""
    try:
        close_progress_lines()
        print(message, file=sys.stderr)
    except (BrokenPipeError, OSError, ValueError):
        logger.debug("could not write to stderr: %s", message)


def _run(args: argparse.Namespace) -> int:
    """Dispatch, then stop a closed pipe from rewriting the verdict.

    When the reader goes away (`| head`), the interpreter's exit-time flush
    raises `BrokenPipeError` and `Py_FinalizeEx` sets exit status **120** -- a
    code in neither of this tool's vocabularies, for a run that finished. The
    only way to prevent that is to leave nothing in the buffer pointed at a
    dead pipe.

    Here rather than in `_report` for one reason only: at this point the command
    has finished and its output is written, so replacing stdout cannot discard
    anything the run still needed.

    It is **not** a smaller trap for a library caller -- `main` is one frame up,
    and the descriptor is not restored. It cannot be: the whole purpose is to
    leave nothing pointed at a dead pipe when the interpreter flushes at exit,
    and putting the original back would undo exactly that. A caller that keeps
    running after `main()` returns and writes to a stream whose reader had gone
    away will find its output discarded. That is why `docs/limitations.md` says there is
    no library API yet and to treat everything below `litetune.<module>` as
    private. An earlier version of this docstring claimed the descriptor was
    restored; it never was.
    """
    global _BROKEN_PIPE
    _BROKEN_PIPE = False
    try:
        code = HANDLERS[args.command](args)
    finally:
        if _BROKEN_PIPE:
            _silence_streams()
    return code


def _silence_streams() -> None:
    """Point stdout and stderr at devnull. Both, because either can be the pipe.

    `_report` only ever covered stdout, but the event stream writes progress and
    errors to stderr, so `litetune tune ... 2>&1 | head` broke on the channel
    nothing was guarding.
    """
    for stream in (sys.stdout, sys.stderr):
        _silence(stream)


def _silence(stream: Any) -> None:
    """Redirect one stream, keeping fd-backed and replaced ones apart.

    `stream.fileno()` raises for anything not backed by a descriptor -- which
    `contextlib.redirect_stdout` installs, and which is the obvious way to drive
    this entry point in-process. Raising there turned a good verdict into exit 4.
    """
    try:
        fileno = stream.fileno()
    except Exception:  # noqa: BLE001 - a replaced stream has no descriptor to fix
        if stream is sys.stdout:
            sys.stdout = open(os.devnull, "w")  # noqa: SIM115 - closed at exit
        else:
            sys.stderr = open(os.devnull, "w")  # noqa: SIM115 - closed at exit
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fileno)
    finally:
        os.close(devnull)


if __name__ == "__main__":
    sys.exit(main())
