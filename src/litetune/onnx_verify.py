"""`verify` of a folder onnxruntime-genai loads (`onnx_convert`): the candidate side.

The candidate runs where an app runs the folder: onnxruntime-genai 0.20.0's Python runtime on the
execution provider the folder was built for (`onnx_convert.provider_of`): the CPU
(`envs.ONNX_RUNTIME`), CUDA (`envs.ONNX_RUNTIME_CUDA`) or WebGPU (`envs.ONNX_RUNTIME_WEBGPU`,
whose provider is a plugin library registered before the folder loads). Each prompt is rendered
and encoded the way an app does it -- `og.Tokenizer.apply_chat_template` over one user message,
then `encode` -- and its ids are
appended to a generator whose every search setting is pinned to greedy decoding
(`onnx_convert.GREEDY_SEARCH`), which is what the float reference does with the checkpoint's
own settings left out (`evaluate.greedy_generation_config`). Everything else -- the reference,
the scorer, liveness, the paired interval, the gates and the rows file -- is verify's.

- **max_length.** Gemma 3 under onnxruntime-genai 0.20.0 refuses a KV capacity below its
  512-token sliding window (`sliding_window_cache: KV cache capacity (303) must be at least
  local_window_size (512)`, 2026-12-06), so the generator gets
  `max(prompt + max_tokens, MIN_MAX_LENGTH, window)` and the token cap is enforced in the loop.
- **Decoding.** `og.Tokenizer.decode` drops special tokens: on a gemma-3-270m-it export, ids
  `[236812, 106]` decode to `4` there and to `4<end_of_turn>` through transformers with
  `skip_special_tokens=False`, and `<pad>` comes back as U+FFFD (2026-12-06). Liveness reads
  both the terminator and a leaked pad, and the reference decodes through transformers' wrapper,
  whose own steps can change the text of the same ids. So the generated ids are decoded by the
  reference's own call -- `AutoTokenizer.from_pretrained(...).decode(ids,
  skip_special_tokens=False)` -- in the reference's environment (`envs.TRAIN`), from the
  folder's tokenizer files. The text is therefore not what an app displays through
  `og.Tokenizer.decode`; it is the generated ids, spelled the way the reference's are.
- **Stopping.** The generator stops at the eos ids in genai_config.json, and the stop token is
  part of the ids decoded, as the reference's `generate` keeps it. A row the runtime ended for
  another reason is not scored.
- **Where it ran.** A GPU folder's run is read the way verify reads a GPU run of a .litertlm
  (`evaluate.RUNTIME_ENGINE_SOURCE`'s `device_report`, taken once the model is loaded and again
  after generating): on macOS the kernel's GPU time for the process, on Linux `nvidia-smi`
  listing it. onnxruntime names no adapter on stderr, so there is no adapter line to read; on
  Linux the script asks Vulkan for its devices before the WebGPU folder loads, and a host whose
  Vulkan offers only a software device (Mesa's llvmpipe) is refused rather than measured.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import logging
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal, NotRequired, TypedDict, get_args

from litetune import envs, llm_video, onnx_mobius
from litetune._version import __version__
from litetune.evaluate import (
    BACKEND_OBSERVED,
    DARWIN_EVIDENCE,
    GENERATION_SETTINGS_NOT_APPLIED,
    GREEDY,
    LINUX_VULKAN_PACKAGES,
    RUNTIME_ENGINE_SOURCE,
    DecodeConfig,
    Generation,
    assemble_generations,
    gpu_observed,
    gpu_unused,
    salvage_after_kill,
)
from litetune.events import EventStream
from litetune.metrics import runtime_calls, strip_reasoning
from litetune.onnx_convert import (
    CPU_CONFIG_SOURCE,
    GENAI_CONFIG,
    GREEDY_SEARCH,
    PICTURE_SIZES,
    PROCESSOR_CONFIG,
    backend_for_provider,
    exporter_for,
    picture_size_of,
    read_search,
    sampling_limitation,
    session_options,
    session_providers,
    settings_not_applied,
)
from litetune.picture_orientation import UPRIGHT_SOURCE
from litetune.prompt_mode import PromptMode
from litetune.rendering import (
    _REFERENCE_SCRIPT,
    RenderingComparison,
    RenderingProbe,
    compare_renderings,
    video_spec,
)
from litetune.toolpath import (
    NotMeasured,
    ToolPathBackend,
    ToolPathRow,
    _refuse_a_mode_with_unread_reasons,
)

logger = logging.getLogger(__name__)

ENGINE: Final = "onnxruntime-genai"
SCRIPT_NAME: Final = "onnx_runtime.py"
DECODE_SCRIPT_NAME: Final = "onnx_decode.py"
RUNTIME_VERSION: Final = "0.20.0"
# The generator's KV capacity floor: what the generation loop above ran with when gemma-3-270m-it
# and Qwen2.5-0.5B-Instruct fp32 exports first matched the float reference (2026-12-06).
MIN_MAX_LENGTH: Final = 1024
# The decode step (`OnnxTextBackend._decode`) runs once for the whole split, in the reference's
# environment, so it gets a budget of its own rather than one prompt's (`timeout_s`): a floor for
# starting that environment cold on a loaded machine, and a little more per row. Measured
# 2026-12-26 on an Apple M5 Pro whose environments sit on an external disk: 1,000 rows of 1,024
# ids decoded in 36 s of wall time (3 s of CPU) on a quiet machine, while the same step of a
# WebGPU split of LFM2.5-2.6B, under another job's load, did not finish in 300 s.
DECODE_FLOOR_S: Final = 1800
DECODE_PER_ROW_S: Final = 2
# Under `envs.litetune_cache_root()`: a split's generated ids, kept from the end of generation
# until they are decoded, so a decode that fails is redone without generating again. Each entry
# holds the rows, the run report, `kept.json` (when, where and by which litetune they were made,
# the script's exit status and the end of its stderr) and, written last, the `complete` marker.
KEPT_GENERATIONS: Final = "onnx-generations"
# Under `envs.litetune_cache_root()` too: the upright copies of one run's turned pictures
# (`upright_folder`), each a lossless PNG of a whole photo.
UPRIGHT_COPIES: Final = "onnx-upright-pictures"
KEPT_MARKER: Final = "complete"
KEPT_ABOUT: Final = "kept.json"
# A folder file up to this size enters the key by its content, a larger one (the weights) by its
# size and modification time, which a re-export changes.
KEY_HASHED_BYTES: Final = 16 * 1024 * 1024


def decode_budget(rows: int) -> int:
    """Seconds the decode step gets for a split of `rows` rows."""
    return DECODE_FLOOR_S + DECODE_PER_ROW_S * rows


@contextlib.contextmanager
def upright_folder() -> Iterator[Path]:
    """A folder for one run's upright copies, removed with them when the run ends.

    Under litetune's cache folder (`LITETUNE_CACHE_DIR`, the place the user already points at
    a disk with room), as a verify run's engine cache is (`evaluate.cpu_engine_cache`), not
    under the system's temporary directory: a copy is a lossless PNG of a whole photo, and a
    split can hold hundreds that are turned."""
    root = envs.litetune_cache_root() / UPRIGHT_COPIES
    # The folders this makes on the way, removed again if the run leaves them empty.
    made = [p for p in (root, *root.parents) if not p.exists()]
    root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="verify-", dir=root) as folder:
            yield Path(folder)
    finally:
        for path in made:
            try:
                path.rmdir()
            except OSError:
                # Not empty (another run's folder is in it), or gone: left as it is.
                break


def _host() -> str:
    return socket.gethostname() or platform.node()


def _is_kept(kept: Path | None) -> bool:
    return kept is not None and (kept / KEPT_MARKER).is_file()


def _keep(
    kept: Path | None, results: Path, report: Path, proc: subprocess.CompletedProcess[str]
) -> str | None:
    """Keep a finished generation's rows, report and provenance at `kept`: built in a folder of
    this process's own and moved into place whole, so no reader sees a copy cut short. Returns
    why they were not kept, or None. Not raised: keeping serves a later run, not this one."""
    if kept is None:
        return "this run's key could not be computed"
    if not results.is_file():
        return "the generation wrote no rows"
    if _is_kept(kept):
        return None  # another run with this key kept the same split
    building = kept.with_name(f"{kept.name}.building-{os.getpid()}")
    try:
        building.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(results, building / results.name)
        if report.is_file():
            shutil.copyfile(report, building / report.name)
        about = {
            "made_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "host": _host(),
            "pid": os.getpid(),
            "litetune": __version__,
            "returncode": proc.returncode,
            "stderr": (proc.stderr or "")[-2000:],
        }
        (building / KEPT_ABOUT).write_text(json.dumps(about), encoding="utf-8")
        (building / KEPT_MARKER).write_text("", encoding="utf-8")
        os.replace(building, kept)
    except OSError as exc:
        shutil.rmtree(building, ignore_errors=True)
        logger.warning("could not keep the generated ids in %s: %s", kept, exc)
        return f"{type(exc).__name__}: {exc}"
    return None


def _discard(kept: Path | None) -> None:
    """Remove a decoded split's kept ids, the marker first, so a removal cut short leaves
    nothing a later run would take for a whole entry."""
    if kept is None or not kept.exists():
        return
    try:
        (kept / KEPT_MARKER).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("could not remove the kept ids' marker in %s: %s", kept, exc)
        return
    shutil.rmtree(kept, ignore_errors=True)


Stop = Literal["eos", "max_tokens", "runtime_done"]
SCORED_STOPS: Final = frozenset({"eos", "max_tokens"})

BACKEND_REFUSAL: Final = (
    "--backend {backend}: this folder is built for onnxruntime's {provider} execution provider, "
    "which its genai_config.json opens the session on; measure it with --backend {expected}"
)
NPU_REFUSAL: Final = (
    "--backend npu: `convert onnx` builds no NPU folder (onnxruntime-genai's builder has no QNN "
    "or OpenVINO target); measure a .litertlm built with `convert litertlm --npu` instead"
)
PROVIDER_REFUSAL: Final = (
    "this folder's genai_config.json opens its session on {named}, not on one of the execution "
    "providers verify runs (cpu, cuda, webgpu)"
)
SESSIONS_REFUSAL: Final = (
    "this folder's genai_config.json opens its sessions on different execution providers "
    "({named}): `convert onnx` writes every session on the decoder's, and verify measures a "
    "folder on one"
)
CUDA_HOST_REFUSAL: Final = (
    "this folder is built for onnxruntime's CUDA execution provider, and onnxruntime-genai-cuda "
    "0.20.0 publishes no wheel for {platform}: measure it on Linux or Windows with an NVIDIA GPU"
)
# What `envs` provides each provider's runtime in.
RUNTIME_ENVS: Final[Mapping[str, envs.StageEnv]] = {
    "cpu": envs.ONNX_RUNTIME,
    "cuda": envs.ONNX_RUNTIME_CUDA,
    "webgpu": envs.ONNX_RUNTIME_WEBGPU,
}
WINDOWS_UNREAD: Final = (
    "on Windows litetune does not read where an onnxruntime run worked: a CUDA or WebGPU folder "
    "verified there is never recorded as observed on the GPU, whatever the GPU did"
)
NVIDIA_EVIDENCE: Final = (
    "nvidia-smi listed the candidate's process holding {mib} MiB on the host's only NVIDIA GPU "
    "after the work: the process held a context there, which places the run on that GPU and is "
    "not a reading of each operation"
)
DECISION_REFUSAL: Final = (
    "an ONNX folder is measured by generation, and `convert onnx` builds no LoRA slots: option "
    "scoring of a decision checkpoint, --calibration, --float-twin, --lora-file, --engine-rows "
    "and --threads have no ONNX runtime side here"
)
EMBEDDING_REFUSAL: Final = (
    "--model is an ONNX folder of a generation model; {why}. The embedding path does not read "
    "ONNX"
)
TOOLS_REFUSAL: Final = (
    "an ONNX folder is measured on the tool path for a family litetune reads calls of: {why}"
)
# Why an ONNX tool path has one decoding mode. onnxruntime-genai 0.20.0 constrains generation to a
# grammar the application writes, a json_schema, regex or lark grammar
# (`constrained_logits_processor.cpp:37`, `GeneratorParams.set_guidance`), and builds none from
# the declarations; nothing is constrained unless the application sets one.
GRAMMAR_UNAVAILABLE: Final = (
    "onnxruntime-genai 0.20.0 builds no grammar from declarations: it constrains generation only "
    "to a json_schema, regex or lark grammar the application writes and sets, so what an "
    "application gets without one is what is measured"
)
# How the candidate's calls are read: onnxruntime-genai returns text and has no call parser.
CALLS_READ_BY: Final = (
    "onnxruntime-genai returns text and parses no calls: each reply, decoded with its special "
    "tokens kept, is read by the family's call format (`metrics.runtime_calls`), the rule the "
    "reference's text is read by. An app gets the same text once it sets the tokenizer option "
    "skip_special_tokens to false; with the default, true, LFM2-700M's and LFM2.5-VL-450M's call "
    "markers are dropped and no call is found (measured 2026-12-25)"
)
PARSE_REFUSAL: Final = (
    "a block between the family's call markers is not one whole call, which the family's call "
    "format reads as no reply"
)
PICTURES_REFUSAL: Final = (
    "the held-out rows carry pictures, and this ONNX folder has no vision model "
    f"(its {GENAI_CONFIG} names none): `convert onnx` builds one for a family that takes "
    "pictures only"
)
PICTURE_SIZE_REFUSAL: Final = (
    "the held-out rows carry pictures, and the folder's {file} {how}, where `tune` trained on "
    "each resized to {height} x {width}, straight: the runtime would send the model pictures it "
    "was not trained on. Convert the checkpoint again with this litetune"
)
# What onnxruntime-genai 0.20.0's LFM2-VL processor writes around each placeholder of a prompt,
# the soft tokens between them (`lfm2_vl_image_processor.h:14-16`): read from the processor's
# ids on a beans picture for an LFM2.5-VL-450M, a SmolVLM2-500M and an InternVL3-1B folder,
# each `<|image_start|>`, the run of `<image>` and `<|image_end|>` (2026-12-24). Under the
# folder's names: `verify` reads the reference's ids for them (`reference_picture_ids`).
PICTURE_MARKERS: Final = ("<|image_start|>", "<|image_end|>")
# What the two sides do with a picture, beside the score.
PICTURES_COMPARED: Final = (
    "the held-out rows carry pictures. The reference reads each through the checkpoint's own "
    "processor at {tokens} soft tokens and the template `tune` trained with; the candidate opens "
    "the picture's file with og.Images.open, an upright copy of it where its EXIF Orientation "
    "turns it, and runs it through the folder's own processor "
    f"({PROCESSOR_CONFIG}, onnxruntime-extensions), which resizes it straight as `tune` did. The "
    "two sides do not decode and resize a picture with the same code, so a difference here holds "
    "that as well as the conversion. The vision model runs on the provider the folder was built "
    "for. The rendering check compares the text around each picture's placeholder as token ids; "
    "the ids the generator was given are held to them, the picture's soft tokens taken as one "
    "run between the processor's markers, and the soft tokens are counted from those ids"
)
# What the two sides do with an audio clip, beside the score (a folder mobius built).
AUDIO_COMPARED: Final = (
    "the held-out rows carry audio clips. The reference reads each with the standard library's "
    "`wave` as 16-bit samples scaled to float32 and gives them to the checkpoint's own processor "
    "with the template `tune` trained with, the text before the clip; the candidate opens the "
    "clip's file with og.Audios.open and runs it through the folder's own feature extraction "
    f"({onnx_mobius.AUDIO_PROCESSOR}, onnxruntime-extensions). The two sides do not decode a clip "
    "or compute its features with the same code, so a difference here holds that as well as the "
    "conversion. The audio model runs on the provider the folder was built for. The rendering "
    "check compares the text around each clip's placeholder as token ids; the ids the generator "
    "was given are held to them, the clip's soft tokens taken as one run between the "
    "processor's markers and the runtime's own text around them ({wrap}), and the folder's "
    "count of a clip's soft tokens is not compared with the reference processor's"
)
AUDIO_REFUSAL: Final = (
    "the held-out rows carry audio clips, and this ONNX folder {why}: `convert onnx` builds an "
    "audio model for the checkpoints mobius exports that take audio"
)
PROMPT_MODE_REFUSAL: Final = (
    "an ONNX folder renders every prompt through its chat template, as an app's "
    "apply_chat_template does; the prompt mode here is {mode}, which that path does not send"
)
ROOT_HINT: Final = (
    "{model} is not an ONNX folder (it has no genai_config.json); it holds the ONNX folders "
    "{names}, which `convert onnx` writes one per provider and recipe: pass one of them, e.g. "
    "--model {first}"
)


class RenderSpec(TypedDict):
    mode: Literal["render"]
    folder: str
    prompts: list[str]
    out: str
    # Rows with a picture: each prompt's `{"path", "sha256"}`, rendered as one image part
    # and then the text; a row with a video its manifest's (`llm_video.script_entry`).
    images: NotRequired[list[dict[str, Any]]]
    # The declarations every prompt is rendered with, as an app hands them to
    # `apply_chat_template`; absent for none.
    tools: NotRequired[list[Any]]
    # Rows with an audio clip, likewise: the text and then one audio part.
    audios: NotRequired[list[dict[str, str]]]


class GenerateSpec(TypedDict):
    mode: Literal["generate"]
    provider: str
    folder: str
    prompts: list[str]
    max_tokens: int
    min_max_length: int
    search: dict[str, Any]
    out: str
    report: str
    # Rows with a picture: each prompt's `{"path", "sha256"}` (a video's manifest,
    # `llm_video.script_entry`), and the placeholder whose ids the processor's are counted by.
    images: NotRequired[list[dict[str, Any]]]
    image_token: NotRequired[str]
    # The reference's ids for what the folder's processor must give in place of the placeholder,
    # the soft token standing for its run (`reference_picture_ids`): a picture's opening marker,
    # its soft token and its closing marker. For a folder mobius built, the text the trained
    # image part writes around them is held through `trained_ids`, not here.
    reference_around: NotRequired[list[int]]
    tools: NotRequired[list[Any]]
    # Rows with an audio clip, as pictures: each prompt's clip, the placeholder, and what the
    # folder's processor must give in its place (with the runtime's own wrap, which training
    # did not have: `onnx_mobius.MobiusPath.runtime_wrap`).
    audios: NotRequired[list[dict[str, str]]]
    audio_token: NotRequired[str]
    reference_audio_around: NotRequired[list[int]]
    # Rows with a picture or a clip in a folder mobius built: each prompt's ids as the
    # reference's tokenizer gives them (`TrainedIds`), its placeholder one id, which the
    # processor's ids are held to in place of the folder's own rendering.
    expected: NotRequired[list[list[int]]]


class DecodeSpec(TypedDict):
    tokenizer: str
    rows: dict[str, list[int]]
    out: str


@dataclass(frozen=True)
class TrainedIds:
    """Where the ids a folder's processor is held to come from, for a folder mobius built: the
    reference's tokenizer rendering each row with the template `tune` trained with
    (`rendering._REFERENCE_SCRIPT`, in `env`), and for a clip its placeholder written as
    `form[1]`, the runtime's own text around it, which training did not have. The folder's
    template writes the trained picture part bare and the runtime writes the rest
    (`onnx_mobius.folder_template`), so its ids are held to the trained ones, not to its own
    rendering."""

    reference: str
    env: envs.StageEnv
    template: str
    media: Literal["picture", "audio"]
    form: tuple[str, str] | None = None


@dataclass(frozen=True)
class GeneratedRow:
    index: int
    ids: tuple[int, ...]
    stop: Stop
    prompt_tokens: int
    # A row with a picture: the placeholder's ids among the ones the generator was given, as the
    # folder's processor expanded it; `None` for text.
    image_tokens: int | None = None
    # A row with an audio clip, likewise.
    audio_tokens: int | None = None
    # A row with a video: how many frames the generator was given, each as a picture; `None`
    # for any other row.
    frames: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "stop": self.stop,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": len(self.ids),
            "ids": list(self.ids),
            **({"image_tokens": self.image_tokens} if self.image_tokens is not None else {}),
            **({"audio_tokens": self.audio_tokens} if self.audio_tokens is not None else {}),
            **({"frames": self.frames} if self.frames is not None else {}),
        }


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def parse_rows(path: Path) -> tuple[dict[int, GeneratedRow], dict[int, str]]:
    """The rows the generate script wrote, and the prompts whose row is not an answer.

    As `evaluate.read_jsonl_results` reads its rows: a row naming no usable index is dropped
    with a warning, two rows claiming one prompt make it a fault, and nothing here raises."""
    rows: dict[int, GeneratedRow] = {}
    faults: dict[int, str] = {}
    if not path.is_file():
        return rows, faults
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError:
            logger.warning("malformed row in %s: %.120s", path.name, line)
            continue
        index = raw.get("index") if isinstance(raw, dict) else None
        if not _count(index):
            logger.warning("row without a usable index in %s: %.120s", path.name, line)
            continue
        assert isinstance(raw, dict) and isinstance(index, int)
        if index in rows or index in faults:
            rows.pop(index, None)
            faults[index] = f"two rows claim prompt {index}; which one the runtime produced is lost"
            continue
        if isinstance(raw.get("error"), str):
            faults[index] = f"the runtime raised on this prompt: {raw['error'][:200]}"
            continue
        ids, stop, prompt = raw.get("ids"), raw.get("stop"), raw.get("prompt_tokens")
        if not (isinstance(ids, list) and all(_count(i) for i in ids) and _count(prompt)):
            faults[index] = "the runtime's row for this prompt carries no readable ids"
            continue
        if stop not in get_args(Stop):
            faults[index] = f"the runtime's row for this prompt names no known stop ({stop!r})"
            continue
        if stop not in SCORED_STOPS:
            faults[index] = (
                "the runtime ended this prompt's generation without an eos id and before the "
                "token cap, so what it produced is not the model's whole answer"
            )
            continue
        pictured = raw.get("image_tokens")
        if pictured is not None and not _count(pictured):
            faults[index] = "the runtime's row for this prompt counts its picture's ids unreadably"
            continue
        heard = raw.get("audio_tokens")
        if heard is not None and not _count(heard):
            faults[index] = "the runtime's row for this prompt counts its clip's ids unreadably"
            continue
        frames = raw.get("frames")
        if frames is not None and not (_count(frames) and frames > 0):
            faults[index] = "the runtime's row for this prompt counts its video's frames unreadably"
            continue
        rows[index] = GeneratedRow(
            index,
            tuple(ids),
            stop,
            prompt if isinstance(prompt, int) else 0,
            pictured if isinstance(pictured, int) else None,
            heard if isinstance(heard, int) else None,
            frames if isinstance(frames, int) else None,
        )
    return rows, faults


@dataclass(frozen=True)
class OnnxRunReport:
    """What the generate script said about its run."""

    versions: Mapping[str, str | None]
    eos_token_id: tuple[int, ...]
    max_length_floor: int | None
    # `device_report`'s readings, {"at_engine", "after_generation"}, on a GPU provider only.
    device: Mapping[str, Any] | None = None
    # Why the GPU was not asked: the host offers none this provider can use (`vulkan_devices`).
    gpu_unavailable: str | None = None
    # The devices Vulkan listed on Linux before a WebGPU folder loaded.
    vulkan: Any = None
    # CUDA: True when onnxruntime.preload_dlls() ran, else why it did not.
    preloaded: bool | str | None = None

    @classmethod
    def parse(cls, path: Path) -> OnnxRunReport | None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        versions = raw.get("versions")
        eos = raw.get("eos_token_id")
        floor = raw.get("max_length_floor")
        device = raw.get("device")
        unavailable = raw.get("gpu_unavailable")
        return cls(
            versions={str(k): v if isinstance(v, str) else None for k, v in versions.items()}
            if isinstance(versions, dict)
            else {},
            eos_token_id=tuple(eos)
            if isinstance(eos, list) and all(_count(i) for i in eos)
            else (),
            max_length_floor=floor if _count(floor) else None,
            device=device if isinstance(device, dict) else None,
            gpu_unavailable=unavailable if isinstance(unavailable, str) else None,
            vulkan=raw.get("vulkan"),
            preloaded=raw.get("preloaded")
            if isinstance(raw.get("preloaded"), bool | str)
            else None,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "versions": dict(self.versions),
            "eos_token_id": list(self.eos_token_id),
            "max_length_floor": self.max_length_floor,
            "device": dict(self.device) if self.device is not None else None,
            "gpu_unavailable": self.gpu_unavailable,
            "vulkan": self.vulkan,
            "preloaded": self.preloaded,
        }


# PCI vendor id Vulkan reports for NVIDIA.
NVIDIA_VENDOR_ID: Final = 0x10DE


def gpu_reading(
    provider: str, device: Mapping[str, Any] | None, vulkan: Any = None
) -> tuple[bool | None, str | None]:
    """Whether a GPU provider's run is shown on the GPU, and what showed it.

    (True, evidence) when it is; (False, None) when the reading shows the GPU was not used (the
    kernel on macOS saw no GPU time grow); (None, None) when nothing was established either way.
    The CPU provider is never "observed": nothing below it is asked. On Linux nvidia-smi listing
    the process is the reading; for WebGPU it counts only when Vulkan listed exactly one GPU and
    that one is NVIDIA's (`vulkan`, the script's `vulkan_devices`), since onnxruntime names no
    adapter and nvidia-smi sees NVIDIA's GPUs alone.
    """
    if provider == "cpu" or not isinstance(device, Mapping):
        return None, None
    end = device.get("after_generation")
    platform = str(end.get("platform") or "") if isinstance(end, Mapping) else ""
    if platform == "darwin":
        report = dict(device)
        if gpu_observed("gpu", report):
            return True, DARWIN_EVIDENCE
        return (False, None) if gpu_unused("gpu", report) else (None, None)
    smi = end.get("nvidia_smi") if isinstance(end, Mapping) else None
    if provider == "webgpu" and not _one_nvidia_vulkan_gpu(vulkan):
        return None, None
    if isinstance(smi, Mapping) and smi.get("listed") is True and smi.get("gpus") == 1:
        return True, NVIDIA_EVIDENCE.format(mib=smi.get("used_memory_mib"))
    return None, None


def _one_nvidia_vulkan_gpu(vulkan: Any) -> bool:
    """Whether Vulkan listed exactly one integrated or discrete device, and it is NVIDIA's."""
    if not isinstance(vulkan, list):
        return False
    gpus = [
        d for d in vulkan if isinstance(d, Mapping) and d.get("type") in ("integrated", "discrete")
    ]
    return len(gpus) == 1 and gpus[0].get("vendor_id") == NVIDIA_VENDOR_ID


def provider_refusal(folder: Path) -> str:
    """Why verify runs the folder on none of its providers (`onnx_convert.provider_of` gave
    None): sessions on different providers, or a decoder's verify does not run."""
    providers = session_providers(folder)
    if providers is not None and len(set(providers.values())) > 1:
        return SESSIONS_REFUSAL.format(named=named_providers(folder))
    return PROVIDER_REFUSAL.format(named=named_providers(folder))


def named_providers(folder: Path) -> str:
    """The providers genai_config.json names, said for a refusal: the decoder's, and each other
    session's (`onnx_convert.OTHER_SESSIONS`) where the folder has one."""
    sessions = session_options(folder)
    if sessions is None:
        return "a provider list it cannot read"

    def said(options: list[dict[str, Any]]) -> str:
        names = [str(n) for entry in options for n in entry]
        return ", ".join(names) if names else "no provider"

    if len(sessions) == 1:
        return said(sessions["decoder"])
    return "; ".join(f"{name}: {said(options)}" for name, options in sessions.items())


def cuda_library_path(env: envs.StageEnv) -> str | None:
    """The library folders of the nvidia-* wheels in `env`, joined for LD_LIBRARY_PATH, on Linux;
    None elsewhere or when there are none. onnxruntime-genai-cuda opens libcublasLt.so.13 and
    the rest by name, and the loader looks only where LD_LIBRARY_PATH says (2026-12-08)."""
    if not sys.platform.startswith("linux"):
        return None
    found = sorted({str(p) for p in env.path.glob("lib/python3*/site-packages/nvidia/*/lib")})
    if not found:
        return None
    current = os.environ.get("LD_LIBRARY_PATH")
    return os.pathsep.join([*found, *([current] if current else [])])


@dataclass
class OnnxTextBackend:
    """The candidate: onnxruntime-genai's Python runtime on the folder, one process per split,
    and the reference's decode call in the reference's environment."""

    folder: Path
    decode: DecodeConfig = GREEDY
    # The execution provider the folder was built for (`onnx_convert.provider_of`).
    provider: str = "cpu"
    env: envs.StageEnv = envs.ONNX_RUNTIME
    decode_env: envs.StageEnv = envs.TRAIN
    # Where a turned picture's upright copy is written (`UPRIGHT_SCRIPT`): an environment with
    # Pillow, which `decode_env` and the onnxruntime-genai ones do not carry. `verify` gives the
    # reference's own for rows with a picture.
    picture_env: envs.StageEnv = envs.TRAIN_VISION
    auto_provision: bool = True
    # The budget one prompt gets; the split gets the sum, as `LiteRtLmBackend`'s does.
    timeout_s: int = 300
    # Rows with a picture: each prompt's `{"path", "sha256"}`, the template's placeholder for
    # one, and the soft tokens `tune` gave each; `None` for text.
    images: tuple[Mapping[str, str], ...] | None = None
    image_token: str | None = None
    vision_tokens: int | None = None
    # The reference's ids for the opening marker, the soft token and the closing marker of a
    # picture (`reference_picture_ids`), and for a folder mobius built the trained text around
    # them: what the folder's processor is held to in place of each placeholder, not the ids the
    # folder's own tokenizer gives its markers.
    reference_around: tuple[int, ...] | None = None
    # The declarations every prompt is rendered with (`OnnxToolPathBackend`); `None` for none.
    declarations: list[Any] | None = None
    # Rows with an audio clip: each prompt's `{"path", "sha256"}`, the placeholder, and what
    # the folder's processor is held to in its place; `None` for text and pictures.
    audios: tuple[Mapping[str, str], ...] | None = None
    audio_token: str | None = None
    reference_audio_around: tuple[int, ...] | None = None
    trained_ids: TrainedIds | None = None
    report: OnnxRunReport | None = field(default=None, init=False)
    rows: dict[int, GeneratedRow] | None = field(default=None, init=False)
    # Set when this run decoded ids a run before it generated and kept (`_take_kept`): where they
    # were kept, when, on which host and by which litetune. The run report is that run's.
    reused: dict[str, Any] | None = field(default=None, init=False)
    # The rows whose picture this run handed the candidate as an upright copy; None for a run
    # that copied none because it has no pictures or decoded kept ids.
    upright: list[int] | None = field(default=None, init=False)

    name = ENGINE
    # Every search setting, the token cap and greedy decoding reach the runtime on every row.
    decode_enforced = True
    scores_structurally = False

    @property
    def backend(self) -> str:
        """The `verify --backend` word for where this runs: cpu, or gpu for CUDA and WebGPU."""
        return backend_for_provider(self.provider)

    @property
    def backend_observed(self) -> bool:
        """Whether a reading showed the run on the GPU (`gpu_reading`); never for the CPU, which
        is asked for by building the folder for it and has nothing below it to fall back to."""
        device = self.report.device if self.report is not None else None
        vulkan = self.report.vulkan if self.report is not None else None
        return gpu_reading(self.provider, device, vulkan)[0] is True

    def __post_init__(self) -> None:
        if not self.decode.greedy:
            raise ValueError(
                f"an ONNX candidate is measured greedily only; {self.decode.as_dict()} is not"
            )
        if self.images is not None and (
            self.image_token is None or self.vision_tokens is None or self.reference_around is None
        ):
            raise ValueError(
                "rows with a picture need the placeholder, the soft tokens and the reference's "
                "ids around a picture"
            )
        if self.audios is not None and (
            self.audio_token is None or self.reference_audio_around is None
        ):
            raise ValueError("rows with an audio clip need the placeholder and the ids around it")
        if self.audios is not None and self.images is not None:
            raise ValueError("a split's rows carry pictures or audio clips, not both")

    def unlike_training(self, image_tokens: int | None, frames: int | None = None) -> bool:
        """Whether a row's soft tokens are not what `tune` trained with: another number than
        `vision_tokens` for each of its pictures -- one, or a video's `frames` -- or for a folder
        mobius built (`trained_ids`) more than that. Gemma 4's processor gives a picture at most
        that many, fewer by its aspect and size (`max_soft_tokens` in transformers'
        Gemma4ImageProcessor and in the folder's Gemma4ImageTransform,
        `onnx_mobius.image_processor_problem`)."""
        if self.vision_tokens is None:
            return image_tokens is not None
        expected = self.vision_tokens * (1 if frames is None else frames)
        if self.trained_ids is not None and image_tokens is not None:
            return image_tokens > expected
        return image_tokens != expected

    @property
    def prompt_mode(self) -> PromptMode:
        return PromptMode.RUNTIME_RENDERED

    @property
    def model_ref(self) -> str:
        return str(self.folder)

    @property
    def runtime_version(self) -> str | None:
        if self.report is None:
            return None
        versions = self.report.versions
        return versions.get("onnxruntime-genai") or versions.get("onnxruntime-genai-cuda")

    def describe(self) -> dict[str, Any]:
        search, unread = read_search(self.folder)
        rows = sorted((self.rows or {}).values(), key=lambda r: r.index)
        stops: dict[str, int] = {}
        for row in rows:
            stops[row.stop] = stops.get(row.stop, 0) + 1
        device = self.report.device if self.report is not None else None
        observed, evidence = gpu_reading(
            self.provider, device, self.report.vulkan if self.report is not None else None
        )
        return {
            "engine": ENGINE,
            "backend": self.backend,
            "execution_provider": self.provider,
            BACKEND_OBSERVED: self.backend_observed,
            "gpu_evidence": evidence,
            "gpu_unused": observed is False,
            "backend_vocabulary": "onnxruntime execution provider",
            "runtime_version": self.runtime_version,
            "run_report": self.report.as_dict() if self.report else None,
            "requirements": envs.shown_requirements(self.env.requirements),
            "transport": "onnxruntime_genai python api, one process per split",
            "generations_reused": self.reused,
            "rendering": "og.Tokenizer.apply_chat_template, then og.Tokenizer.encode",
            "decoder": (
                f"transformers AutoTokenizer from the folder's tokenizer files, "
                f".decode(ids, skip_special_tokens=False), in the {self.decode_env.name} "
                "environment, as the reference decodes"
            ),
            "search_set": {
                **GREEDY_SEARCH,
                "max_length": f"max(prompt + max_tokens, {MIN_MAX_LENGTH}, sliding window)",
            },
            "genai_search": search,
            "genai_search_unread": unread,
            GENERATION_SETTINGS_NOT_APPLIED: settings_not_applied(search) if search else None,
            "stops": stops,
            "prompt_tokens": sum(r.prompt_tokens for r in rows),
            "generated_tokens": sum(len(r.ids) for r in rows),
            "per_row": [r.as_dict() for r in rows],
            **(
                {
                    "vision_backend": self.backend,
                    # The vision model's own session, as genai_config.json opens it: verify runs
                    # a folder only where it is the decoder's (`onnx_convert.provider_of`).
                    "vision_execution_provider": (session_providers(self.folder) or {}).get(
                        "vision"
                    ),
                    "vision_tokens": self.vision_tokens,
                    # onnxruntime-genai opens a picture as stored: these rows' pictures carry an
                    # EXIF Orientation that turns them, and it was given their upright copies.
                    "pictures_given_upright": self.upright,
                    "upright_copies_environment": self.picture_env.name,
                    "image_tokens_unlike_training": [
                        r.index for r in rows if self.unlike_training(r.image_tokens, r.frames)
                    ],
                }
                if self.images is not None
                else {}
            ),
            **(
                {
                    "audio_backend": self.backend,
                    "audio_execution_provider": (session_providers(self.folder) or {}).get(
                        "speech"
                    ),
                    "audio_tokens": [r.audio_tokens for r in rows],
                }
                if self.audios is not None
                else {}
            ),
            "prompt_mode": self.prompt_mode.value,
            "prompt_mode_declared": True,
            "decode_declared": self.decode.as_dict(),
            "decode_passed_to_runtime": self.decode_enforced,
        }

    def _ensure(self, env: envs.StageEnv, events: EventStream | None) -> str | None:
        if not self.auto_provision:
            return None if env.ready else f"environment {env.name!r} {env.unready_detail}"
        try:
            env.provision(events=events)
        except (RuntimeError, OSError) as exc:
            logger.exception("could not provision environment %r", env.name)
            return f"environment {env.name!r} unavailable: {exc}"
        return None

    def generate(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> list[Generation]:
        self.report, self.rows, self.reused, self.upright = None, None, None, None
        blocked = self._ensure(self.env, events) or self._ensure(self.decode_env, events)
        if blocked is None and self.images is not None:
            blocked = self._ensure(self.picture_env, events)
        if blocked is None and self.trained_ids is not None:
            blocked = self._ensure(self.trained_ids.env, events)
        if blocked is not None:
            return [Generation(i, p, harness_error=blocked) for i, p in enumerate(prompts)]
        if not prompts:
            return []
        with (
            contextlib.ExitStack() as held,
            tempfile.TemporaryDirectory(prefix="litetune-onnx-") as tmp,
        ):
            work = Path(tmp)
            script, spec_path = work / SCRIPT_NAME, work / "spec.json"
            results, report = work / "generations.jsonl", work / "report.json"
            script.write_text(RUNTIME_SCRIPT, encoding="utf-8")
            spec: GenerateSpec = {
                "mode": "generate",
                "provider": self.provider,
                "folder": str(self.folder),
                "prompts": list(prompts),
                "max_tokens": self.decode.max_tokens,
                "min_max_length": MIN_MAX_LENGTH,
                "search": dict(GREEDY_SEARCH),
                "out": str(results),
                "report": str(report),
            }
            if self.images is not None:
                spec["images"] = [llm_video.script_entry(i) for i in self.images]
                spec["image_token"] = str(self.image_token)
                assert self.reference_around is not None
                spec["reference_around"] = [int(i) for i in self.reference_around]
            if self.declarations is not None:
                spec["tools"] = list(self.declarations)
            if self.audios is not None:
                spec["audios"] = [
                    {"path": str(c["path"]), "sha256": str(c["sha256"])} for c in self.audios
                ]
                spec["audio_token"] = str(self.audio_token)
                assert self.reference_audio_around is not None
                spec["reference_audio_around"] = [int(i) for i in self.reference_audio_around]
            if self.trained_ids is not None:
                expected, unread = self._trained(work, prompts)
                if expected is None:
                    return [Generation(i, p, harness_error=unread) for i, p in enumerate(prompts)]
                spec["expected"] = expected
            # Named by the split's own files: the upright copies' paths are this run's.
            kept = self._kept_dir(spec)
            budget = self.timeout_s * len(prompts)
            killed: str | None = None
            kept_failure: str | None = None
            proc = self._take_kept(kept, results, report, len(prompts), events)
            if proc is None:
                self._note_unmatched(kept, events)
                if self.images is not None:
                    # After the kept ids were looked for: a run that only decodes copies nothing.
                    turned, unturned = self._upright(
                        work, held.enter_context(upright_folder()), spec["images"]
                    )
                    if turned is None:
                        return [
                            Generation(i, p, harness_error=unturned) for i, p in enumerate(prompts)
                        ]
                    spec["images"] = [turned.get(i, e) for i, e in enumerate(spec["images"])]
                    self.upright = sorted(i for i, e in turned.items() if "upright_error" not in e)
                    if turned and events:
                        events.note(
                            f"{ENGINE}: {len(turned)} of {len(prompts)} rows carry a picture its "
                            f"EXIF Orientation turns; {len(self.upright)} upright copies written "
                            f"in the {self.picture_env.name} environment",
                            backend=ENGINE,
                        )
                spec_path.write_text(json.dumps(spec), encoding="utf-8")
                if events:
                    events.note(
                        f"{ENGINE}: generating {len(prompts)} completions on {self.provider}",
                        backend=ENGINE,
                        total=len(prompts),
                    )
                library_path = cuda_library_path(self.env) if self.provider == "cuda" else None
                try:
                    proc = self.env.run(
                        ["python", str(script), str(spec_path)],
                        timeout=budget,
                        env={"LD_LIBRARY_PATH": library_path} if library_path else None,
                    )
                except subprocess.TimeoutExpired as expired:
                    said = expired.stderr or ""
                    killed = (
                        said.decode("utf-8", "surrogateescape") if isinstance(said, bytes) else said
                    )
                    proc = subprocess.CompletedProcess([], -1, "", killed)
                except OSError as exc:
                    logger.exception("could not start the onnxruntime-genai generation script")
                    reason = f"{type(exc).__name__}: {exc}"
                    return [Generation(i, p, harness_error=reason) for i, p in enumerate(prompts)]
                if killed is None:
                    # Kept whatever the exit status: `assemble_generations` scores a split that
                    # wrote every row and then exited non-zero, and a reuse replays the status.
                    kept_failure = _keep(kept, results, report, proc)
            self.report = OnnxRunReport.parse(report)
            if self.report is not None and self.report.gpu_unavailable is not None:
                reason = self.report.gpu_unavailable
                if "Vulkan" in reason:
                    reason = (
                        f"{reason}. {LINUX_VULKAN_PACKAGES[0].upper()}{LINUX_VULKAN_PACKAGES[1:]}"
                    )
                return [Generation(i, p, harness_error=reason) for i, p in enumerate(prompts)]
            self.rows, faults = parse_rows(results)
            texts, decode_failure = self._decode(work, events)
            if decode_failure is not None:
                if _is_kept(kept):
                    decode_failure += (
                        f"; the generated ids are kept in {kept}: running verify again decodes "
                        "them without generating, and deleting that folder generates them again"
                    )
                elif kept_failure is not None:
                    decode_failure += f"; the generated ids could not be kept ({kept_failure})"
                for index in self.rows:
                    faults[index] = decode_failure
                texts = {}
            else:
                _discard(kept)
        if killed is not None:
            reason = f"no result after {budget}s on onnxruntime-genai's {self.provider} (timeout)"
            return salvage_after_kill(prompts, texts, faults, killed[-2000:], reason)
        return assemble_generations(prompts, texts, proc, faults)

    def _upright(
        self, work: Path, folder: Path, images: Sequence[Mapping[str, Any]]
    ) -> tuple[dict[int, dict[str, Any]] | None, str]:
        """What the candidate is given in place of each still picture whose EXIF Orientation
        turns it (`UPRIGHT_SCRIPT`), by its index: its upright copy under `folder`, or the
        picture's own entry with why the copy could not be written (`upright_error`), which the
        generation script makes that row's error. None and why when the script gave no report.

        The script runs once for the split, so its budget is one prompt's for each still
        picture, as the generation's is one for each prompt."""
        script, spec_path = work / UPRIGHT_SCRIPT_NAME, work / "upright.json"
        out = work / "upright-written.json"
        script.write_text(UPRIGHT_SCRIPT, encoding="utf-8")
        spec_path.write_text(
            json.dumps({"images": list(images), "dir": str(folder), "out": str(out)}),
            encoding="utf-8",
        )
        stills = sum(1 for entry in images if entry.get("kind") is None)
        try:
            proc = self.picture_env.run(
                ["python", str(script), str(spec_path)],
                timeout=self.timeout_s * max(1, stills),
                env=None,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.exception("the pictures' EXIF orientations were not read")
            return None, f"the pictures' EXIF orientations were not read: {type(exc).__name__}"
        try:
            written = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            said = (proc.stderr or "").strip()[-300:] or "no stderr"
            return None, f"the upright-pictures script exited {proc.returncode}: {said}"
        given: dict[int, dict[str, Any]] = {}
        copies = written.get("turned") if isinstance(written, dict) else None
        failed = written.get("failed") if isinstance(written, dict) else None
        if not isinstance(copies, dict) or not isinstance(failed, dict):
            return None, "the upright-pictures script's report is not its two mappings"
        for index, entry in (*copies.items(), *failed.items()):
            if not (index.isdigit() and int(index) < len(images) and int(index) not in given):
                return None, f"the upright-pictures script's report names {index!r} wrongly"
            if isinstance(entry, str):
                given[int(index)] = {**images[int(index)], "upright_error": entry}
            elif (
                isinstance(entry, dict)
                and isinstance(entry.get("path"), str)
                and isinstance(entry.get("sha256"), str)
            ):
                given[int(index)] = {"path": entry["path"], "sha256": entry["sha256"]}
            else:
                return None, f"the upright-pictures script's report names {index!r} wrongly"
        return given, ""

    def _trained(self, work: Path, prompts: Sequence[str]) -> tuple[list[list[int]] | None, str]:
        """Each prompt's ids from the reference's tokenizer (`TrainedIds`), or None and why."""
        trained = self.trained_ids
        assert trained is not None
        script, spec_path, out = work / "trained_ids.py", work / "trained.json", work / "trained"
        script.write_text(_REFERENCE_SCRIPT, encoding="utf-8")
        spec: dict[str, Any] = {
            "model": trained.reference,
            "prompts": list(prompts),
            "tools": None,
            "template": trained.template,
            **({"media": "audio"} if trained.media == "audio" else {}),
            **({"audio_form": list(trained.form)} if trained.form is not None else {}),
            "out": str(out),
        }
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        try:
            proc = trained.env.run(
                ["python", str(script), str(spec_path)], timeout=self.timeout_s, env=None
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.exception("the reference's ids for the media rows were not read")
            return None, f"the reference's ids were not read: {type(exc).__name__}"
        try:
            rows = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            said = (proc.stderr or "").strip()[-300:] or "no stderr"
            return None, f"the reference's ids script exited {proc.returncode}: {said}"
        ids = (
            {r.get("index"): r.get("ids") for r in rows if isinstance(r, dict)}
            if isinstance(rows, list)
            else {}
        )
        found = [ids.get(i) for i in range(len(prompts))]
        if not all(isinstance(r, list) and all(_count(i) for i in r) for r in found):
            return None, "the reference's ids script did not give every prompt's ids"
        return [[int(i) for i in r] for r in found if isinstance(r, list)], ""

    def _kept_dir(self, spec: GenerateSpec) -> Path | None:
        """Where this split's generated ids are kept until decoded, named by everything that
        decides them: the spec without its paths of output and of the folder; every file of the
        folder but dotfiles, by its content when small and by size and modification time when
        large; the generation script; the environment's identity; for rows with a picture the
        script that turns it upright and that script's environment; and the host, since the run
        report's device readings are this machine's. None when the folder cannot be read, and
        then nothing is kept."""
        try:
            files = []
            for p in sorted(self.folder.rglob("*")):
                rel = p.relative_to(self.folder)
                if not p.is_file() or any(part.startswith(".") for part in rel.parts):
                    continue
                st = p.stat()
                if st.st_size <= KEY_HASHED_BYTES:
                    files.append((rel.as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()))
                else:
                    files.append((rel.as_posix(), f"{st.st_size}:{st.st_mtime_ns}"))
        except OSError as exc:
            logger.warning("the kept-ids key of %s could not be computed: %s", self.folder, exc)
            return None
        what = {
            "spec": {k: v for k, v in spec.items() if k not in ("out", "report", "folder")},
            "folder": files,
            "script": hashlib.sha256(RUNTIME_SCRIPT.encode("utf-8")).hexdigest(),
            "env": self.env.identity,
            # What turns a picture upright before the candidate opens it, where rows carry one.
            **(
                {
                    "upright": [
                        hashlib.sha256(UPRIGHT_SCRIPT.encode("utf-8")).hexdigest(),
                        self.picture_env.identity,
                    ]
                }
                if "images" in spec
                else {}
            ),
            "host": [_host(), sys.platform, platform.machine()],
        }
        key = hashlib.sha256(json.dumps(what, sort_keys=True).encode("utf-8")).hexdigest()[:24]
        return envs.litetune_cache_root() / KEPT_GENERATIONS / key

    def _take_kept(
        self,
        kept: Path | None,
        results: Path,
        report: Path,
        n: int,
        events: EventStream | None,
    ) -> subprocess.CompletedProcess[str] | None:
        """The kept generation of this split copied into place, its exit status and stderr
        replayed, and `self.reused` saying where it came from; None to generate."""
        self.reused = None
        if not _is_kept(kept):
            return None
        assert kept is not None
        try:
            about = json.loads((kept / KEPT_ABOUT).read_text(encoding="utf-8"))
            shutil.copyfile(kept / results.name, results)
            if (kept / report.name).is_file():
                shutil.copyfile(kept / report.name, report)
            proc = subprocess.CompletedProcess(
                [], int(about["returncode"]), "", str(about.get("stderr", ""))
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.warning("the ids kept in %s could not be read; generating again: %s", kept, exc)
            if events:
                events.note(
                    f"{ENGINE}: the ids kept in {kept} could not be read ({exc}); "
                    "generating again",
                    backend=ENGINE,
                )
            results.unlink(missing_ok=True)
            report.unlink(missing_ok=True)
            return None
        self.reused = {
            "from": str(kept),
            "made_at": about.get("made_at"),
            "host": about.get("host"),
            "litetune": about.get("litetune"),
        }
        logger.info("decoding the ids generated at %s, kept in %s", about.get("made_at"), kept)
        if events:
            events.note(
                f"{ENGINE}: decoding the {n} completions generated earlier "
                f"({about.get('made_at')}) on {self.provider}, kept in {kept}",
                backend=ENGINE,
                total=n,
            )
        return proc

    def _note_unmatched(self, kept: Path | None, events: EventStream | None) -> None:
        """Say so when ids are kept for this folder's machine but none for this split: a run
        that expected to decode them is about to generate."""
        root = envs.litetune_cache_root() / KEPT_GENERATIONS
        try:
            others = [p for p in root.iterdir() if p != kept and _is_kept(p)]
        except OSError:
            return
        if others and events:
            events.note(
                f"{ENGINE}: {len(others)} kept generation(s) under {root}, none of them this "
                "split's (its prompts, settings, folder files, environment or host differ)",
                backend=ENGINE,
            )

    def _decode(self, work: Path, events: EventStream | None) -> tuple[dict[int, str], str | None]:
        """Each row's ids through the reference's decode call, or why that did not run."""
        if not self.rows:
            return {}, None
        script, spec_path, out = work / DECODE_SCRIPT_NAME, work / "decode.json", work / "texts"
        script.write_text(DECODE_SCRIPT, encoding="utf-8")
        spec: DecodeSpec = {
            "tokenizer": str(self.folder),
            "rows": {str(i): list(r.ids) for i, r in self.rows.items()},
            "out": str(out),
        }
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        try:
            proc = self.decode_env.run(
                ["python", str(script), str(spec_path)], timeout=decode_budget(len(self.rows))
            )
        except subprocess.TimeoutExpired as exc:
            logger.exception("the decode script did not finish")
            said = exc.stderr or ""
            said = said.decode("utf-8", "replace") if isinstance(said, bytes) else said
            tail = said.strip()[-300:] or "no stderr"
            return {}, (
                f"the generated ids were not decoded within {decode_budget(len(self.rows))}s "
                f"(TimeoutExpired): {tail}"
            )
        except OSError as exc:
            logger.exception("the decode script did not start")
            return {}, f"the generated ids were not decoded: {type(exc).__name__}: {exc}"
        try:
            texts = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            said = (proc.stderr or "").strip()[-300:] or "no stderr"
            return {}, f"the decode script exited {proc.returncode} with no texts: {said}"
        if not isinstance(texts, dict) or not all(isinstance(t, str) for t in texts.values()):
            return {}, "the decode script's texts are not a mapping of strings"
        return {int(i): t for i, t in texts.items() if int(i) in self.rows}, None


@dataclass
class OnnxToolPathBackend(ToolPathBackend):
    """The candidate on the tool path through onnxruntime-genai: each prompt rendered with the
    declarations by the folder's template and generated as on the text path (`text`), each reply
    decoded with its special tokens kept and read by the family's call format (`CALLS_READ_BY`). One
    decoding mode, the grammar off (`GRAMMAR_UNAVAILABLE`)."""

    text: OnnxTextBackend | None = None
    # The family's call format (`models.wire_format_for(...).name`).
    wire: str | None = None
    name = "onnxruntime-genai tool path"
    grammar_default_read_from = None

    def _text(self) -> OnnxTextBackend:
        if self.text is None or self.text.declarations is None:
            raise ValueError("an ONNX tool-path backend needs its text backend, given declarations")
        if self.wire is None:
            raise ValueError("an ONNX tool-path backend needs its family's call format")
        return self.text

    @property
    def backend_observed(self) -> bool:
        return self._text().backend_observed

    def describe(self) -> dict[str, Any]:
        return self._text().describe() | {
            "path": "tool path",
            "declarations": len(self.declarations),
            "modes": sorted(self.rows),
            "calls_read_by": CALLS_READ_BY,
            "call_format": self.wire,
        }

    def generate(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> list[Generation]:
        text = self._text()
        self.rows, self.unavailable = {}, {}
        self.device_reports, self.cpu_threads = [], None
        generations = text.generate(prompts, events)
        self.runtime_version = text.runtime_version
        self.runtime_versions = [self.runtime_version]
        if generations and all(g.harness_error is not None for g in generations):
            self.unavailable["unconstrained"] = f"the run ended: {generations[0].harness_error}"
            return generations
        rows = []
        for g in generations:
            if g.harness_error is not None:
                rows.append(ToolPathRow(index=g.index, error=g.harness_error, kind="other"))
                continue
            calls = runtime_calls(strip_reasoning(g.text), self.wire, self.declarations)
            if calls is None:
                rows.append(
                    ToolPathRow(index=g.index, text=g.text, error=PARSE_REFUSAL, kind="parse")
                )
                continue
            handed = tuple({"name": c.name, "arguments": dict(c.raw)} for c in calls)
            rows.append(ToolPathRow(index=g.index, calls=handed, text=g.text))
        try:
            _refuse_a_mode_with_unread_reasons(rows)
        except NotMeasured as exc:
            self.unavailable["unconstrained"] = f"the run ended: {exc}"
            ended = f"with the grammar off: {exc}"
            return [Generation(i, p, harness_error=ended) for i, p in enumerate(prompts)]
        self.rows["unconstrained"] = rows
        self.unavailable["constrained"] = GRAMMAR_UNAVAILABLE
        # Each row as the text path returned it -- its batch's return code and stderr kept, so a
        # run that ended badly after its last row still says so -- with the text the calls were
        # read from.
        by_index = {g.index: g for g in generations}
        return [replace(by_index[r.index], text=r.text) for r in rows]


@dataclass
class OnnxRenderingProbe(RenderingProbe):
    """The rendering check with onnxruntime-genai as the runtime side: each prompt rendered by
    `og.Tokenizer.apply_chat_template` and encoded by `og.Tokenizer.encode`, which are the ids
    the candidate appends, against the reference's ids from transformers. No prefill count is
    taken: the ids compared are the ones the generator is given, with nothing added after."""

    runtime_env: envs.StageEnv = envs.ONNX_RUNTIME
    # For a folder in litetune's own layout, whose template writes an image part otherwise
    # than the bundle template `tune` trained with: (that template's part, the folder's as
    # the checkpoint's tokenizer spells it), which the reference side writes in place of the
    # one (`onnx_own_layout.OwnLayout.reference_image_form`). `None` for any other folder.
    image_form: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        if self.images is not None and self.audio is not None:
            raise ValueError("a split's rows carry pictures or audio clips, not both")
        if (self.images is None and self.audio is None) != (self.template is None):
            raise ValueError(
                "rows with a picture or a clip are rendered with the template `tune` used"
            )

    def observe(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> RenderingComparison:
        spec: RenderSpec = {
            "mode": "render",
            "folder": str(self.model),
            "prompts": list(prompts),
            "out": "",
        }
        if self.images is not None:
            spec["images"] = [llm_video.script_entry(i) for i in self.images]
        if self.declarations is not None:
            spec["tools"] = list(self.declarations)
        if self.audio is not None:
            spec["audios"] = [
                {"path": str(c["path"]), "sha256": str(c["sha256"])} for c in self.audio
            ]
        runtime_rows, _ = self._run(self.runtime_env, RUNTIME_SCRIPT, dict(spec), events)
        reference_rows, _ = self._run(
            self.reference_env,
            _REFERENCE_SCRIPT,
            {
                "model": self.reference,
                "prompts": list(prompts),
                "tools": self.declarations,
                "enable_thinking": self.enable_thinking,
                **({"template": self.template} if self.template is not None else {}),
                **({"media": "audio"} if self.audio is not None else {}),
                **({"image_form": list(self.image_form)} if self.image_form is not None else {}),
                **video_spec(self.images),
            },
            events,
        )
        return compare_renderings(prompts, runtime_rows, reference_rows, prefill_sent=0)


def _special_ids(ref: Path, texts: Sequence[str]) -> tuple[frozenset[int], list[str]]:
    """The ids tokenizer.json's added tokens give `texts`, and which it does not name."""
    read = _read_json(ref / "tokenizer.json")
    added = read.get("added_tokens") if isinstance(read, dict) else None
    ids = {
        t["content"]: t["id"]
        for t in (added if isinstance(added, list) else [])
        if isinstance(t, dict) and isinstance(t.get("content"), str) and _count(t.get("id"))
    }
    return frozenset(ids[t] for t in texts if t in ids), [t for t in texts if t not in ids]


def reference_picture_ids(
    reference: str, names: Sequence[str]
) -> tuple[tuple[int, ...] | None, str | None]:
    """(the ids the reference's tokenizer.json gives `names`, in order, as added tokens; or None,
    and why they were not read). The ids a picture's markers and soft token have in the model
    `tune` trained, which a folder's processor must give around each picture: the folder's own
    tokenizer names them too, and a folder whose names were moved onto other ids gives those."""
    read = _read_json(Path(reference) / "tokenizer.json")
    added = read.get("added_tokens") if isinstance(read, dict) else None
    if not isinstance(added, list):
        return (
            None,
            "the reference's tokenizer.json could not be read as one that lists added tokens",
        )
    ids: dict[str, list[int]] = {}
    for token in added:
        if (
            isinstance(token, dict)
            and isinstance(token.get("content"), str)
            and _count(token.get("id"))
        ):
            ids.setdefault(token["content"], []).append(token["id"])
    unnamed = [n for n in names if len(ids.get(n, [])) != 1]
    if unnamed:
        return None, (
            f"the reference's tokenizer.json does not name {', '.join(unnamed)} once as an "
            "added token"
        )
    return tuple(ids[n][0] for n in names), None


def _eos_ids(value: Any) -> frozenset[int] | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return frozenset({value})
    if isinstance(value, list) and value and all(_count(v) for v in value):
        return frozenset(value)
    return None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        # RecursionError: nested past the interpreter's limit, as unreadable as `models` reads it.
        return None


def eos_comparison(
    folder: Path, reference: str, stop_tokens: Sequence[str] = ()
) -> tuple[str | None, str | None]:
    """(why the two sides stop on different ids, why that was not compared); at most one set.

    The folder's ids are genai_config.json's `model.eos_token_id`; the reference's are its
    generation_config.json's, which its `generate` keeps (`evaluate.KEPT_GENERATION_SETTINGS`),
    or its config.json's when that file names none, and the ids of the `stop_tokens` the
    reference is handed beside them (`models.ModelRules.bundle_stop_tokens`, which `generate`
    adds to its eos ids), read from the reference's tokenizer.json."""
    config = _read_json(folder / GENAI_CONFIG)
    ours = (
        _eos_ids((config.get("model") or {}).get("eos_token_id"))
        if isinstance(config, dict)
        else None
    )
    if ours is None:
        return None, "the folder's genai_config.json names no eos ids, so they were not compared"
    ref = Path(reference)
    if not ref.is_dir():
        return None, (
            f"the reference {reference} is not a local folder, so the eos ids it stops on were "
            "not compared with the folder's"
        )
    theirs = None
    for name in ("generation_config.json", "config.json"):
        read = _read_json(ref / name)
        theirs = _eos_ids(read.get("eos_token_id")) if isinstance(read, dict) else None
        if theirs is not None:
            break
    stops, missing = _special_ids(ref, stop_tokens) if stop_tokens else (frozenset(), [])
    if theirs is None and not stops:
        return None, (
            "the reference names no eos ids in generation_config.json or config.json, so they "
            "were not compared with the folder's"
        )
    theirs = (theirs or frozenset()) | stops
    if missing:
        # Each unread token adds at most one id to the reference's: whatever those ids are, the
        # two sets cannot be equal when the folder lacks one the reference stops on, or has
        # more beyond them than the unread tokens could add.
        if not theirs <= ours or len(ours - theirs) > len(missing):
            return (
                f"the reference stops on eos ids {sorted(theirs)} and on {missing!r}, which its "
                f"tokenizer.json does not name, and the folder (genai_config.json) on "
                f"{sorted(ours)}: the two cannot be the same set, so a reply can end at a "
                "different token on each side for a reason that is not the conversion",
                None,
            )
        return None, (
            f"the reference's tokenizer.json names no special token {missing!r}, which its "
            "generate stops on beside its eos ids, so they were not compared with the folder's"
        )
    if ours != theirs:
        return (
            f"the folder stops on eos ids {sorted(ours)} (genai_config.json) and the reference "
            f"on {sorted(theirs)}, so a reply can end at a different token on each side for a "
            "reason that is not the conversion",
            None,
        )
    return None, None


def picture_refusal(folder: Path, family: str | None) -> str | None:
    """Why the folder cannot be sent the held-out rows' pictures as `tune` trained on them, or
    None: it has a vision model, and its processor resizes every picture to the size the
    family's were trained at (`onnx_convert.PICTURE_SIZES`); for a family mobius builds, its
    processor gives a picture the budget `tune` trained with
    (`onnx_mobius.image_processor_problem`)."""
    exporter = exporter_for(family)
    if isinstance(exporter, onnx_mobius.MobiusPath):
        return _mobius_picture_refusal(folder, exporter)
    try:
        config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
        model = config.get("model") if isinstance(config, dict) else None
        vision = model.get("vision") if isinstance(model, dict) else None
    except (OSError, ValueError) as exc:
        return f"the folder's {GENAI_CONFIG} could not be read: {type(exc).__name__}"
    if vision is None:
        return PICTURES_REFUSAL
    if not isinstance(vision, dict) or vision.get("config_filename") != PROCESSOR_CONFIG:
        # The processor the runtime reads a picture with is the one the vision model names; the
        # one checked below is `convert onnx`'s, so a folder naming another is not taken.
        return (
            f"the held-out rows carry pictures, and the folder's {GENAI_CONFIG} names no vision "
            f"model reading {PROCESSOR_CONFIG}, the processor `convert onnx` writes and checks"
        )
    size = PICTURE_SIZES.get(family or "")
    if size is None:
        return (
            f"the held-out rows carry pictures, and the folder's convert.json names "
            f"{family or 'no family'}, which `convert onnx` builds no picture path for"
        )
    try:
        resized = picture_size_of(folder)
    except (OSError, ValueError) as exc:
        how = f"could not be read ({type(exc).__name__}: {exc})"
    else:
        if resized == size:
            return None
        how = (
            "keeps each picture's aspect and size (smart_resize)"
            if resized is None
            else f"resizes each to {resized[0]} x {resized[1]}"
        )
    return PICTURE_SIZE_REFUSAL.format(
        file=PROCESSOR_CONFIG, how=how, height=size[0], width=size[1]
    )


def _mobius_picture_refusal(folder: Path, exporter: onnx_mobius.MobiusPath) -> str | None:
    try:
        sections = onnx_mobius.sections_present(folder)
        vision = onnx_mobius.read_config(folder)["model"].get("vision")
        if "vision" not in sections:
            return PICTURES_REFUSAL
        if not isinstance(vision, dict) or vision.get("config_filename") != (
            onnx_mobius.IMAGE_PROCESSOR
        ):
            return (
                f"the held-out rows carry pictures, and the folder's {GENAI_CONFIG} names no "
                f"vision model reading {onnx_mobius.IMAGE_PROCESSOR}, the processor mobius writes "
                "and `convert onnx` checks"
            )
        problem = onnx_mobius.image_processor_problem(folder, exporter.spec)
    except (OSError, ValueError) as exc:
        return (
            "the held-out rows carry pictures, and the folder's picture processor could not be "
            f"read ({type(exc).__name__}: {exc})"
        )
    if problem is not None:
        return f"the held-out rows carry pictures, and {problem}. Convert the checkpoint again"
    return None


def audio_refusal(folder: Path, family: str | None, reference: str) -> str | None:
    """Why the folder cannot be sent the held-out rows' audio clips as `tune` trained on them,
    or None: it is a folder mobius built for a family that takes audio, it has a speech model
    reading `onnx_mobius.AUDIO_PROCESSOR`, and that file computes the reference checkpoint's
    log-mel features (`onnx_mobius.audio_processor_problem`)."""
    exporter = exporter_for(family)
    if not isinstance(exporter, onnx_mobius.MobiusPath) or not exporter.takes_audio:
        return AUDIO_REFUSAL.format(
            why=f"is of {family or 'no family'}, for which `convert onnx` builds no audio model"
        )
    try:
        if "speech" not in onnx_mobius.sections_present(folder):
            return AUDIO_REFUSAL.format(why=f"has no speech model (its {GENAI_CONFIG} names none)")
        speech = onnx_mobius.read_config(folder)["model"]["speech"]
        if speech.get("config_filename") != onnx_mobius.AUDIO_PROCESSOR:
            return AUDIO_REFUSAL.format(
                why=f"has a speech model reading no {onnx_mobius.AUDIO_PROCESSOR}"
            )
        ref = Path(reference)
        if not ref.is_dir():
            return (
                f"the held-out rows carry audio clips, and the reference {reference} is not a "
                "local folder, so the folder's feature extraction was not compared with its "
                "processor_config.json"
            )
        problem = onnx_mobius.audio_processor_problem(folder, ref)
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        return (
            "the held-out rows carry audio clips, and the folder's or the reference's audio "
            f"processor could not be read ({type(exc).__name__}: {exc})"
        )
    if problem is not None:
        return f"the held-out rows carry audio clips, and {problem}. Convert the checkpoint again"
    return None


def audio_compared(family: str | None) -> str:
    """`AUDIO_COMPARED` with the runtime's wrap of a clip for `family`'s exporter."""
    exporter = exporter_for(family)
    wrap = (
        exporter.runtime_wrap.get("audio") if isinstance(exporter, onnx_mobius.MobiusPath) else None
    )
    said = (
        f"{wrap[0]!r} before and {wrap[1]!r} after, {onnx_mobius.AUDIO_WRAP}"
        if wrap is not None
        else "none"
    )
    return AUDIO_COMPARED.format(wrap=said)


def limitations(backend: OnnxTextBackend) -> list[str]:
    """What an ONNX candidate's number holds that its score does not show."""
    out: list[str] = []
    rows = sorted((backend.rows or {}).values(), key=lambda r: r.index)
    unlike = [
        r
        for r in rows
        if backend.images is not None and backend.unlike_training(r.image_tokens, r.frames)
    ]
    if unlike:
        shown = ", ".join(
            f"row {r.index}: {r.image_tokens}"
            + (f" for {r.frames} frames" if r.frames is not None else "")
            for r in unlike[:5]
        )
        budget = (
            f"more soft tokens than the {backend.vision_tokens} at most"
            if backend.trained_ids is not None
            else f"another number of soft tokens than the {backend.vision_tokens}"
        )
        out.append(
            f"the folder's processor gave {len(unlike)} of {len(rows)} pictures {budget} `tune` "
            f"trained with ({shown}), so those rows hold that as well as the conversion"
        )
    if backend.images is not None and backend.trained_ids is not None:
        out.append(
            f"a picture gets at most {backend.vision_tokens} soft tokens from Gemma 4's "
            "processor, fewer by its aspect and size; how many the folder's processor gave each "
            "one (per_row image_tokens) was not compared with the reference processor's count"
        )
    if backend.reused is not None:
        out.append(
            f"the generations were made by an earlier run ({backend.reused.get('made_at')}, on "
            f"{backend.reused.get('host')}) whose decode did not finish, and decoded by this one; "
            "the run report and its device readings are that run's"
        )
    ran = backend.runtime_version
    if ran is None:
        out.append(
            "the candidate's runtime did not report which onnxruntime-genai it was, so which "
            f"runtime produced these numbers is not recorded; {RUNTIME_VERSION} was pinned"
        )
    elif ran != RUNTIME_VERSION:
        out.append(
            f"the candidate ran on onnxruntime-genai {ran}, not the pinned {RUNTIME_VERSION}, so "
            f"these numbers are {ran}'s"
        )
    preloaded = backend.report.preloaded if backend.report is not None else None
    if backend.provider == "cuda" and isinstance(preloaded, str):
        out.append(
            "onnxruntime.preload_dlls(), which loads the CUDA libraries of the nvidia-* wheels "
            f"before the folder does, failed ({preloaded[:200]}); the run went on without it "
            "(on Linux LD_LIBRARY_PATH also names them; on Windows nothing else does)"
        )
    versions = backend.report.versions if backend.report is not None else {}
    if versions.get("onnxruntime") and versions.get("onnxruntime-gpu"):
        out.append(
            f"both onnxruntime {versions['onnxruntime']} and onnxruntime-gpu "
            f"{versions['onnxruntime-gpu']} are installed in the candidate's environment; they "
            "install the same module, and which one ran is not recorded"
        )
    search, unread = read_search(backend.folder)
    if unread:
        out.append(f"which settings an app gets from the folder is not known: {unread}")
    said = sampling_limitation(search)
    if said:
        out.append(f"{said}; verify set them to {dict(GREEDY_SEARCH)} on every row")
    out.append(
        "the candidate's text is its generated ids decoded by the reference's own call "
        "(transformers, skip_special_tokens=False) from the folder's tokenizer files; an app "
        "that decodes with og.Tokenizer.decode does not get the special tokens (measured "
        "2026-12-06: the ids of `4<end_of_turn>` decode to `4` there)"
    )
    return out


# Runs inside envs.TRAIN, the reference's environment: the reference's decode call on the ids
# the candidate generated. Spec: `DecodeSpec`. Writes {index: text}.
DECODE_SCRIPT: Final = r'''
"""Decode generated ids the way verify's reference decodes its own."""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer


def main(spec):
    tok = AutoTokenizer.from_pretrained(spec["tokenizer"])
    texts = {i: tok.decode(ids, skip_special_tokens=False) for i, ids in spec["rows"].items()}
    Path(spec["out"]).write_text(json.dumps(texts), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))))
'''


# Runs inside `OnnxTextBackend.picture_env`, the reference's environment for rows with a
# picture (`envs.TRAIN_VISION`), where Pillow is: the onnxruntime-genai environments and
# `envs.TRAIN` carry none. onnxruntime-genai 0.20.0 hands its processor a picture's pixels as
# stored, without turning them by the EXIF Orientation (onnxruntime-extensions ff54fe17,
# `operators/vision/image_decoder*.hpp`: no reading of the tag; on macOS arm64 a JPEG stored
# turned gave a SmolVLM2 folder's processor the same pixel values with Orientation 6 and with
# no tag, 2026-12-31), where LiteRT-LM and the reference turn them (`picture_orientation`). So
# each still picture that carries an Orientation other than 1 is written upright, a lossless
# PNG, and the candidate opens that copy. A video's frames are the PNGs `llm_video` wrote,
# which carry no EXIF, and are left; so is a file that cannot be read or is not the split's,
# which the generation script says for its row. The Orientation is read from the bytes alone,
# so a picture that is not turned is never opened here.
# Spec: {"images": [{"path", "sha256"}, ...], "dir", "out"}. Writes {"turned": {index:
# {"path", "sha256"}}, "failed": {index: why}}: a picture whose turn is known and whose copy
# could not be written is that row's error, never the stored pixels in the copy's place.
UPRIGHT_SCRIPT_NAME: Final = "upright_pictures.py"
UPRIGHT_SCRIPT: Final = (
    r'''
"""Write an upright copy of each picture whose EXIF Orientation turns it."""
import hashlib
import io
import json
import sys
from pathlib import Path

from PIL import Image
'''
    + UPRIGHT_SOURCE
    + r"""


def upright_copy(data, target):
    with Image.open(io.BytesIO(data)) as image:
        turned = upright(image, data).convert("RGB")
    turned.save(target, format="PNG")
    return {"path": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}


def main(spec):
    turned, failed = {}, {}
    for index, entry in enumerate(spec["images"]):
        if entry.get("kind") is not None:
            continue
        try:
            data = Path(entry["path"]).read_bytes()
        except OSError:
            continue
        if hashlib.sha256(data).hexdigest() != entry["sha256"] or exif_orientation(data) == 1:
            continue
        try:
            turned[str(index)] = upright_copy(data, Path(spec["dir"]) / ("%d.png" % index))
        except Exception as exc:
            failed[str(index)] = "%s: %s" % (type(exc).__name__, exc)
    Path(spec["out"]).write_text(
        json.dumps({"turned": turned, "failed": failed}), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))))
"""
)


# Runs inside envs.ONNX_RUNTIME. Spec: `RenderSpec` (writes a JSON list of
# {"index", "rendered", "ids"} or "render_error", `rendering.compare_renderings` rows) or
# `GenerateSpec` (writes JSONL {"index", "ids", "stop", "prompt_tokens"} or {"index", "error"},
# flushed per row, and the run report). Its top level imports the standard library only, so
# tests run it against a fake `onnxruntime_genai` on PYTHONPATH.
RUNTIME_SCRIPT: Final = (
    r'''
"""onnxruntime-genai on an ONNX folder: render, or render and generate, each prompt."""
import hashlib
import importlib.metadata
import json
import os
import sys
import traceback
from pathlib import Path

# The CPU and WebGPU environments install onnxruntime-genai and onnxruntime; the CUDA one
# installs their CUDA builds under other names; WebGPU's provider is its own distribution.
VERSIONED = ("onnxruntime-genai", "onnxruntime-genai-cuda", "onnxruntime", "onnxruntime-gpu",
             "onnxruntime-ep-webgpu", "numpy")
'''
    + RUNTIME_ENGINE_SOURCE
    # `video_entry_turn`, a row's video as `tune` rendered it: its frames as pictures.
    + llm_video.VIDEO_ENTRY_SOURCE
    + r'''


def versions():
    out = {}
    for name in VERSIONED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def render(tok, prompt, picture=None, clip=None, tools=None):
    """The app's path: one user message through the folder's template, then encode. A row with
    a picture is one image part and then the text, as `tune` rendered it; a row with a video its
    turn (`video_entry_turn`), an image part for each frame with the manifest's text between
    them and then the text; a row with an audio clip the text and then one audio part
    (`llm_audio.AUDIO_ORDER`); declarations are handed to the template as an app hands them."""
    content = prompt
    if is_video(picture):
        content, _ = video_entry_turn(prompt, picture)
    elif picture is not None:
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
    elif clip is not None:
        content = [{"type": "text", "text": prompt}, {"type": "audio"}]
    messages = [{"role": "user", "content": content}]
    given = {"tools": json.dumps(tools)} if tools is not None else {}
    text = tok.apply_chat_template(json.dumps(messages), add_generation_prompt=True, **given)
    return text, [int(i) for i in tok.encode(text)]


def checked_picture(picture):
    """The picture's or clip's path, once its bytes are the ones the split names. Refused for
    a picture whose EXIF Orientation turns it and whose upright copy verify could not write
    (`upright_error`): opened as stored, it would not be the picture the reference read."""
    if picture.get("upright_error"):
        raise ValueError(
            "no upright copy could be written of this picture, which its EXIF Orientation "
            "turns (%s): %s" % (picture["upright_error"], picture["path"])
        )
    data = Path(picture["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != picture["sha256"]:
        raise ValueError("the file %s is not the one the split names (sha256 %s)"
                         % (picture["path"], picture["sha256"]))
    return picture["path"]


def eos_ids(config):
    value = (config.get("model") or {}).get("eos_token_id")
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    if isinstance(value, list) and value and all(isinstance(v, int) for v in value):
        return [int(v) for v in value]
    raise ValueError(f"genai_config.json names no eos ids: {value!r}")


def window_of(config):
    window = ((config.get("model") or {}).get("decoder") or {}).get("sliding_window") or {}
    return int(window.get("window_size") or 0)


def max_length(prompt_tokens, max_tokens, floor):
    return max(prompt_tokens + max_tokens, floor)


def stop_of(ids, eos, cap):
    if ids and ids[-1] in eos:
        return "eos"
    if len(ids) >= cap:
        return "max_tokens"
    return "runtime_done"


# The folder's config with its execution providers cleared: rendering needs the tokenizer only,
# and a folder built for CUDA or WebGPU loads on the CPU (`onnx_convert.CPU_CONFIG_SOURCE`).
'''
    + CPU_CONFIG_SOURCE
    + r'''


# Vulkan's physical devices, [(name, type)], or why they were not read. Linux only: Dawn, under
# onnxruntime's WebGPU provider, computes through Vulkan there, and with only Mesa's llvmpipe
# installed Vulkan lists a CPU device alone, which a GPU run must not land on. The types are
# VkPhysicalDeviceType: 1 integrated, 2 discrete, 3 virtual, 4 CPU, 0 other.
VK_TYPES = {0: "other", 1: "integrated", 2: "discrete", 3: "virtual", 4: "cpu"}


def vulkan_devices():
    import ctypes

    try:
        vk = ctypes.CDLL("libvulkan.so.1")
    except OSError as exc:
        return None, "no Vulkan loader (libvulkan.so.1): %s" % exc

    class CreateInfo(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                    ("flags", ctypes.c_uint32), ("pApplicationInfo", ctypes.c_void_p),
                    ("enabledLayerCount", ctypes.c_uint32),
                    ("ppEnabledLayerNames", ctypes.c_void_p),
                    ("enabledExtensionCount", ctypes.c_uint32),
                    ("ppEnabledExtensionNames", ctypes.c_void_p)]

    info = CreateInfo(1, None, 0, None, 0, None, 0, None)
    instance = ctypes.c_void_p()
    result = vk.vkCreateInstance(ctypes.byref(info), None, ctypes.byref(instance))
    if result != 0:
        return None, "vkCreateInstance returned %d" % result
    try:
        count = ctypes.c_uint32(0)
        result = vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
        if result != 0:
            return None, "vkEnumeratePhysicalDevices returned %d" % result
        handles = (ctypes.c_void_p * max(count.value, 1))()
        # VK_INCOMPLETE (5) still fills what fits; anything else is a failure.
        result = vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), handles)
        if result not in (0, 5):
            return None, "vkEnumeratePhysicalDevices returned %d" % result
        found = []
        for i in range(count.value):
            # VkPhysicalDeviceProperties: apiVersion, driverVersion, vendorID, deviceID (uint32
            # each), deviceType, then deviceName[256]; the rest (limits) is read into a buffer far
            # larger than it.
            props = ctypes.create_string_buffer(8192)
            vk.vkGetPhysicalDeviceProperties(ctypes.c_void_p(handles[i]), props)
            vendor = int.from_bytes(props.raw[8:12], sys.byteorder)
            kind = int.from_bytes(props.raw[16:20], sys.byteorder)
            name = props.raw[20:276].split(b"\0", 1)[0].decode("utf-8", "replace")
            found.append({"name": name, "type": VK_TYPES.get(kind, str(kind)), "vendor_id": vendor})
        return found, None
    finally:
        vk.vkDestroyInstance(instance, None)


# A GPU is an integrated or discrete device; a virtual one can be backed by a software renderer
# on the host, so it does not count.
def hardware_vulkan(devices):
    return [d for d in devices or [] if d["type"] in ("integrated", "discrete")]


def prepare(provider, og, report):
    """Make the provider loadable; returns why the GPU cannot be asked, or None."""
    if provider == "webgpu":
        # Vulkan first: the plugin's load is not what should say a Linux host has no GPU.
        if sys.platform.startswith("linux"):
            devices, error = vulkan_devices()
            report["vulkan"] = devices if error is None else {"error": error}
            if error is not None:
                return "Vulkan could not be asked for its devices: %s" % error
            if not hardware_vulkan(devices):
                names = ", ".join("%s (%s)" % (d["name"], d["type"]) for d in devices) or "none"
                return "Vulkan lists no GPU on this host, only: %s" % names
        import onnxruntime_ep_webgpu

        og.register_execution_provider_library(
            onnxruntime_ep_webgpu.get_ep_name(), onnxruntime_ep_webgpu.get_library_path())
    if provider == "cuda":
        try:
            import onnxruntime

            onnxruntime.preload_dlls()
            report["preloaded"] = True
        except Exception as exc:
            report["preloaded"] = "%s: %s" % (type(exc).__name__, exc)
    return None


def run_render(spec, og):
    tok = og.Tokenizer(og.Model(cpu_config(og, spec["folder"])))
    rows = []
    pictures = spec.get("images")
    clips = spec.get("audios")
    for index, prompt in enumerate(spec["prompts"]):
        try:
            text, ids = render(tok, prompt, pictures[index] if pictures else None,
                               clips[index] if clips else None, spec.get("tools"))
            rows.append({"index": index, "rendered": text, "ids": ids})
        except Exception as exc:
            rows.append({"index": index, "rendered": "", "ids": [],
                         "render_error": f"{type(exc).__name__}: {exc}"})
    Path(spec["out"]).write_text(json.dumps(rows), encoding="utf-8")


def collapse(ids, placeholder):
    "`ids` with every run of `placeholder` as one."
    out = []
    for i in ids:
        if not (out and i == placeholder and out[-1] == placeholder):
            out.append(i)
    return out


def expand(ids, placeholder, around):
    "`ids` with each `placeholder` written as `around`, the markers and the placeholder."
    out = []
    for i in ids:
        out.extend(around if i == placeholder else [i])
    return out


def run_generate(spec, og):
    import numpy as np

    folder = Path(spec["folder"])
    config = json.loads((folder / "genai_config.json").read_text(encoding="utf-8"))
    eos = eos_ids(config)
    floor = max(int(spec["min_max_length"]), window_of(config))
    cap = int(spec["max_tokens"])
    provider = spec.get("provider", "cpu")
    report = {"versions": versions(), "eos_token_id": eos, "max_length_floor": floor}

    def write_report():
        # Whole or not at all: a run killed while writing must not leave half a report.
        target = Path(spec["report"])
        partial = target.with_name(target.name + ".partial")
        partial.write_text(json.dumps(report), encoding="utf-8")
        os.replace(partial, target)

    write_report()
    unavailable = prepare(provider, og, report)
    if unavailable is not None:
        report["gpu_unavailable"] = unavailable
        write_report()
        return
    model = og.Model(str(folder))
    tok = og.Tokenizer(model)
    pictures = spec.get("images")
    clips = spec.get("audios")
    processor = model.create_multimodal_processor() if pictures or clips else None
    if pictures or clips:
        token = spec["image_token"] if pictures else spec["audio_token"]
        placeholder = [int(i) for i in tok.encode(token)]
        if len(placeholder) != 1:
            raise ValueError("the folder encodes %r as %s, not one id" % (token, placeholder))
        # The reference's ids for the markers and the soft token, not the ones the folder's own
        # tokenizer gives its names: a folder whose names sit on other ids gives those, and its
        # processor would write them too.
        around = [int(i) for i in (spec["reference_around"] if pictures
                                   else spec["reference_audio_around"])]
    if provider != "cpu":
        report["device"] = {"at_engine": device_report()}
        write_report()
    with open(spec["out"], "w", encoding="utf-8") as sink:
        for index, prompt in enumerate(spec["prompts"]):
            try:
                picture = pictures[index] if pictures else None
                clip = clips[index] if clips else None
                text, ids = render(tok, prompt, picture, clip, spec.get("tools"))
                rendered_ids = ids
                inputs = None
                if picture is not None or clip is not None:
                    # The processor expands the placeholder into the picture's soft tokens
                    # and markers; those ids, not the rendering's, are what the model is given.
                    if is_video(picture):
                        # Each frame a picture, in the order of the turn's image parts, all in
                        # one processor call: the i-th frame for the turn's i-th placeholder.
                        frames = video_entry_turn(prompt, picture)[1]
                        inputs = processor(
                            text, images=og.Images.open(*[checked_picture(f) for f in frames]))
                    elif picture is not None:
                        inputs = processor(text, images=og.Images.open(checked_picture(picture)))
                    else:
                        inputs = processor(text, audios=og.Audios.open(checked_picture(clip)))
                    given = inputs["input_ids"]
                    given = given.as_numpy() if hasattr(given, "as_numpy") else np.asarray(given)
                    ids = [int(i) for i in given.reshape(-1)]
                    # The rendering check compares the rendered ids; the model is given these.
                    # With the picture's run of soft tokens as one, they must be the rendered
                    # ones, id for id, the placeholder written as the reference's markers around
                    # its soft token; for a folder mobius built, the reference's own ids for the
                    # row (`TrainedIds`) in place of the folder's rendering.
                    base = spec["expected"][index] if "expected" in spec else rendered_ids
                    expected = expand(base, placeholder[0], around)
                    if collapse(ids, placeholder[0]) != expected:
                        raise ValueError(
                            "the folder's processor gave the prompt %s around its %s, and "
                            "the rendering gives %s" % (collapse(ids, placeholder[0]),
                                                        "picture" if picture else "clip",
                                                        expected))
                params = og.GeneratorParams(model)
                params.set_search_options(
                    **spec["search"], max_length=max_length(len(ids), cap, floor), batch_size=1
                )
                generator = og.Generator(model, params)
                if inputs is not None:
                    generator.set_inputs(inputs)
                else:
                    generator.append_tokens(np.array(ids, dtype=np.int32))
                out = []
                while not generator.is_done() and len(out) < cap:
                    generator.generate_next_token()
                    out.append(int(generator.get_next_tokens()[0]))
                del generator
                row = {"index": index, "ids": out, "stop": stop_of(out, eos, cap),
                       "prompt_tokens": len(ids)}
                if picture is not None:
                    row["image_tokens"] = ids.count(placeholder[0])
                if is_video(picture):
                    row["frames"] = len(frames)
                if clip is not None:
                    row["audio_tokens"] = ids.count(placeholder[0])
            except Exception as exc:
                row = {"index": index, "error": f"{type(exc).__name__}: {exc}"}
            sink.write(json.dumps(row) + "\n")
            sink.flush()
    if provider != "cpu":
        report["device"]["after_generation"] = device_report()
        write_report()


def main(spec):
    import onnxruntime_genai as og

    if spec["mode"] == "render":
        run_render(spec, og)
    else:
        run_generate(spec, og)
    return 0


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        sys.exit(main(spec))
    except Exception:
        traceback.print_exc()
        sys.exit(3)
'''
)
