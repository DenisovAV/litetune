"""`convert` for an embedding checkpoint: Google's EmbeddingGemma 2 file, with the fine-tune in it.

`litetune convert litertlm --model <dir>` lands here instead of `export.run_export`
when the checkpoint's `litetune.json` is an embedding record (`embedding_tune`,
`"direction": "embedding"`). The work is `embedding_convert.graft`; this stage
finds its three inputs and writes its report:

- **Google's file**, `embedding_convert.GOOGLE_FILE` of
  `embedding_convert.GOOGLE_REPO` at `GOOGLE_REVISION`, downloaded through
  `huggingface_hub` inside `envs.EMBED_EXPORT`, or `--base-litertlm PATH`. Either way
  its sha256 must be `embedding_convert.GOOGLE_SHA256`;
- **the base checkpoint**, `BASE_FILE` of `embedding_convert.BASE_MODEL` at
  `embedding_convert.BASE_REVISION`, downloaded the same way; its sha256 must be
  `embedding_convert.BASE_SHA256`. The graft reads the tensor mapping and the
  fold factors against it;
- **the fine-tune**, `BASE_FILE` in the checkpoint directory `tune` wrote; its
  sha256 is recorded in the report as `checkpoint.sha256`.

The file is written to `<output-dir>/<weights>/model.litertlm`, one directory
per weight mode as `convert` writes one per recipe (`export.ExportRequest.dir_for`),
with `convert.json` beside it. `verify` reads the weight mode from that report.

**An image checkpoint** (`EmbeddingRecord.modality` "image") needs a fourth input,
Google's text-vision file (`embedding_vision.VISION_FILE` at `VISION_REVISION`,
downloaded the same way, or `--base-litertlm-440m PATH`; its sha256 must be
`embedding_vision.VISION_SHA256`). Before the graft, its frozen tensors are held
to the base's (`embedding_vision.frozen_changes`): the splice keeps Google's
vision sections, which come from them. The graft writes the text file as for a
text checkpoint, into the run's own scratch directory, and
`embedding_vision.splice` puts its text tower into the text-vision file at the
same output path; the text file is removed with the scratch directory. Its
weights default to int8, the mode whose vectors stayed closer to the float32
fine-tune's in the one image measurement (`IMAGE_DEFAULT_WEIGHTS`). Its
report adds `google_vision_file` and `splice`; `splice.sha256` is the file's,
which `verify` ties the report to, and `graft` describes the text file, whose
`output` is `null` because it is not kept.

`--npu <SoC>` on an image checkpoint writes the CPU file as above, then, per SoC,
compiles the graft's text encoder as for a text checkpoint (`compile_for_npu`,
unchanged) and splices the compiled encoder into Google's text-vision file for
that SoC (`embedding_vision.splice_npu`, the file pinned in `VISION_NPU_FILES`,
downloaded and checked against its sha256 before the graft). Only that file's
`text_encoder` graph is replaced; its vision encoder, Google's NPU build, and
every other section stay Google's, the embedder too: an image checkpoint's
token table is frozen and held to the base's, and Google's embedder holds it in
Google's own int4, where the CPU file holds the graft's int8. Each SoC's file is
published into `int8-npu-<SoC>/` with a report of kind `npu`, as a text
checkpoint's is; the compile's own file is not kept.

What the file embeds is not checked here: `litetune verify` measures it.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, get_args

from litetune import envs, owned
from litetune.checks import Check, CheckSet, Outcome, guard
from litetune.embedding_convert import (
    BASE_MODEL,
    BASE_REVISION,
    BASE_SHA256,
    DEFAULT_WEIGHTS,
    GOOGLE_FILE,
    GOOGLE_REPO,
    GOOGLE_SHA256,
    GRAFT_TIMEOUT_S,
    EmbeddingConvertError,
    GraftResult,
    WeightMode,
    graft,
)
from litetune.embedding_npu import (
    IMAGE_DEVICE_RUNS,
    NPU_SIGNATURES,
    NPU_SOCS,
    NPU_TIMEOUT_S,
    EmbeddingNpuError,
    NpuResult,
    compile_for_npu,
    dir_for,
    host_problem,
    request_problem,
)
from litetune.embedding_tune import DECIDER_PREFIX, IMAGE_PREFIX, EmbeddingRecord
from litetune.embedding_vision import (
    FROZEN_PREFIXES,
    VISION_FILE,
    VISION_NPU_FILES,
    VISION_REPO,
    VISION_REVISION,
    VISION_SHA256,
    SpliceResult,
    frozen_changes,
    npu_socs,
    splice,
    splice_npu,
)
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.npu_intel import DEVICE_RUNS as INTEL_DEVICE_RUNS
from litetune.npu_intel import IMAGE_DEVICE_RUNS as INTEL_IMAGE_DEVICE_RUNS
from litetune.npu_intel import INTEL_SOCS, compile_for_intel
from litetune.npu_intel import host_problem as intel_host_problem
from litetune.owned import output_root
from litetune.storage import hash_file

logger = logging.getLogger(__name__)

EMBEDDING_CONVERT_SCHEMA = "litetune.convert-embedding/1"
# The report's `kind` for an exported family's file (`embedding_encoder`), written from the
# checkpoint itself rather than grafted into Google's.
EXPORT_KIND = "export"
# Its ONNX graph's output, the sentence embedding: the name flutter_edge_ai's ONNX embedding
# backend reads first (`flutter_edge_ai_onnx/lib/src/embedding/ort_client.dart:101-109`).
ONNX_OUTPUT = "sentence_embedding"

# The revision of `GOOGLE_REPO` the graft was built and measured on
# (MEASUREMENTS.md, "EmbeddingGemma 2: the graft"). The file fetched at it is checked against
# `GOOGLE_SHA256` all the same.
GOOGLE_REVISION = "9be6e8b90982095dc05c2bd162e4b954ee4dbac7"
# The checkpoint file the graft reads, in the base repository and in the
# directory `tune` saved the fine-tune to.
BASE_FILE = "model.safetensors"

WEIGHT_MODES: tuple[str, ...] = get_args(WeightMode)
# `DEFAULT_WEIGHTS` is `embedding_convert`'s, imported above, so that `graft`
# defaults to it too; this module's name for it stays.

ARTIFACT_NAME = "model.litertlm"
# An image checkpoint's compile, staged until its encoder is spliced; not published.
COMPILED_NAME = "compiled.litertlm"
REPORT_NAME = "convert.json"

# An allowance for two files of hundreds of MB each, not a measurement.
DOWNLOAD_TIMEOUT_S = 3600

ENV_CHECK = "export environment"
BASE_FILE_CHECK = "Google's file"
BASE_CHECKPOINT_CHECK = "base checkpoint"
GRAFT_CHECK = "graft"
REPORT_CHECK = "convert.json"
VISION_FILE_CHECK = "Google's text-vision file"
FROZEN_CHECK = "frozen tensors are the base's"
SPLICE_CHECK = "splice"

# An image checkpoint's weights when --weights is not given. Both modes were
# measured once, on beans (MEASUREMENTS.md, "EmbeddingGemma 2 on images: beans"):
# the int4 file's 10-shot centroid decider scored 0.9413 and the int8 file's
# 0.9347, but int8's vectors stayed closer to the float32 fine-tune's (mean
# cosine 0.9601 against 0.9164), and neither conversion cost was resolved at 300
# held-out rows. One dataset does not show int4's accuracy to hold, so the
# default is the mode whose vectors moved less.
IMAGE_DEFAULT_WEIGHTS = "int8"
IMAGE_INT4_NOT_MEASURED = (
    'int4 has been measured on one image checkpoint (beans; MEASUREMENTS.md, "EmbeddingGemma 2 '
    "on images: beans\"): its 10-shot centroid decider scored 0.9413 against int8's 0.9347, "
    "its vectors were further from the float32 fine-tune's (mean cosine 0.9164 against 0.9601), "
    "and neither file's conversion cost was resolved at 300 held-out rows. `litetune verify` "
    "measures this file"
)
NPU_IMAGE_SOC_REFUSED = (
    "--npu {socs}: {model} was tuned on images, and its NPU file is Google's text-vision file "
    "for the SoC with the compiled text encoder in it; Google's file is pinned for {pinned} only"
)


NPU_ENV_CHECK = "npu environment"


def vision_npu_check(soc: str) -> str:
    return f"Google's {soc} text-vision file"


def npu_splice_check(soc: str) -> str:
    return f"npu {soc} splice"


def npu_image_not_verified(soc: str, filename: str) -> str:
    """The limitation of an image checkpoint's file for `soc`."""
    measured = [s for s in NPU_SOCS if s in IMAGE_DEVICE_RUNS]
    if measured:
        unmeasured = ", ".join(s for s in NPU_SOCS if s in VISION_NPU_FILES and s not in measured)
        embeds = (
            f"What such a file embeds has been measured on {', '.join(measured)} only, once "
            f"(see device_run), not on {unmeasured}"
        )
    else:
        embeds = f"What the file embeds has not been measured on any SoC ({npu_socs()})"
    return (
        f"compiled, never run on a device by this code: the {soc} text encoder was compiled "
        "from the int8 graft and checked as a text checkpoint's --npu file is, then spliced "
        f"into Google's {filename} in place of its text encoder and read back. The vision "
        "encoder is Google's NPU build from that file, not compiled by litetune; the vision "
        "adapter, end_of_vision, embedder, tokenizer and metadata are that file's too, byte for "
        "byte, so the token table is Google's int4 one where the CPU file has the graft's int8. "
        f"{embeds}, and `litetune verify` cannot measure it: "
        "LiteRT-LM's CPU and GPU do not run a DISPATCH_OP"
    )


# Causes that say nothing about the model or the compiler: the run itself, and an error
# in litetune's own script.
NPU_RUN_CAUSES = ("run", "script", "device")
NPU_PUBLISH_CHECK = "npu files"


def npu_check(soc: str) -> str:
    return f"npu {soc}"


def npu_artifact_name(soc: str) -> str:
    """The artifact event name of an NPU file, which `ARTIFACT_NAME` would not tell apart."""
    return f"{ARTIFACT_NAME} (npu {soc})"


NPU_NOT_VERIFIED = (
    "the NPU file was compiled, checked (one DISPATCH_OP per signature over one QNN context "
    "no larger than twice the encoder's weights, stamped for its SoC, signatures unchanged) "
    "and read back section by section; "
    "what it embeds has not been measured by this convert: LiteRT-LM's CPU and GPU do not "
    "run a DISPATCH_OP. `litetune verify --backend npu` measures it on a phone with that SoC "
    "that adb reaches"
)


INTEL_NOT_VERIFIED = (
    "the {soc} NPU file was compiled, checked (one DISPATCH_OP per signature, stamped "
    "IntelOpenVINO/{soc}, signatures unchanged) and read back section by section: {how}. What "
    "it embeds has not been measured by this convert; `litetune verify --backend npu` measures "
    "it on a Windows machine with that NPU. Measured before, by hand: {measured}"
)


NOT_VERIFIED = (
    "the file was written and read back section by section; what it embeds has not been "
    "measured. Run `litetune verify --model <file> --reference <checkpoint> --data <heldout>`"
)

_DOWNLOAD_SCRIPT = r'''
"""Download files from the Hugging Face Hub at pinned revisions.

Reads JSON {files: [{repo, filename, revision}], out} from argv[1]; writes
{"paths": [...], "huggingface_hub": <version>} to spec["out"].
"""
import importlib.metadata
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    paths = [
        hf_hub_download(f["repo"], f["filename"], revision=f["revision"]) for f in spec["files"]
    ]
    Path(spec["out"]).write_text(
        json.dumps(
            {"paths": paths, "huggingface_hub": importlib.metadata.version("huggingface_hub")}
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


class EmbeddingExportError(ValueError):
    """A `convert` request the embedding path will not run. Not a statement about any model."""


class DownloadFailed(Exception):
    """The Hub files could not be fetched; says nothing about any model."""


@dataclass(frozen=True)
class HubFile:
    """One file at a pinned revision."""

    repo: str
    filename: str
    revision: str

    def as_dict(self) -> dict[str, str]:
        return {"repo": self.repo, "filename": self.filename, "revision": self.revision}


GOOGLE_HUB_FILE = HubFile(GOOGLE_REPO, GOOGLE_FILE, GOOGLE_REVISION)
BASE_HUB_FILE = HubFile(BASE_MODEL, BASE_FILE, BASE_REVISION)
VISION_HUB_FILE = HubFile(VISION_REPO, VISION_FILE, VISION_REVISION)


def vision_npu_hub_file(soc: str) -> HubFile:
    """Google's text-vision file for `soc`, at `VISION_REVISION`."""
    return HubFile(VISION_REPO, VISION_NPU_FILES[soc].filename, VISION_REVISION)


def default_weights(record: EmbeddingRecord) -> str:
    """The weight mode `convert` writes `record`'s checkpoint in when none is asked for."""
    return IMAGE_DEFAULT_WEIGHTS if record.is_image else DEFAULT_WEIGHTS


def download(
    env: envs.StageEnv,
    files: list[HubFile],
    timeout: int = DOWNLOAD_TIMEOUT_S,
) -> list[Path]:
    """Each file's path in the Hub cache, fetched inside `env`. Raises `DownloadFailed`."""
    with tempfile.TemporaryDirectory(prefix="litetune-hub-") as tmp:
        work = Path(tmp)
        script, spec, out = work / "download.py", work / "spec.json", work / "paths.json"
        script.write_text(_DOWNLOAD_SCRIPT, encoding="utf-8")
        spec.write_text(
            json.dumps({"files": [f.as_dict() for f in files], "out": str(out)}),
            encoding="utf-8",
        )
        try:
            proc = env.run(["python", str(script), str(spec)], timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise DownloadFailed(f"the download did not finish within {timeout}s") from exc
        except OSError as exc:
            raise DownloadFailed(
                f"the download could not be started: {type(exc).__name__}: {exc}"
            ) from exc
        if proc.returncode != 0 or not out.is_file():
            reading = read_returncode(proc.returncode)
            said = (proc.stderr or "").strip()[-300:] or "no stderr"
            raise DownloadFailed(f"the download {reading.describe('the files')}: {said}")
        try:
            paths = json.loads(out.read_text(encoding="utf-8"))["paths"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DownloadFailed(f"the download script's answer could not be read: {exc}") from exc
    if not isinstance(paths, list) or len(paths) != len(files):
        raise DownloadFailed(f"the download script named {paths!r} for {len(files)} files")
    return [Path(p) for p in paths]


def check_google_file(path: Path) -> str | None:
    """Why `path` is not Google's file, or `None` when its sha256 is `GOOGLE_SHA256`."""
    return _google_file_problem(path, hash_file(path))


def check_vision_file(path: Path) -> str | None:
    """Why `path` is not Google's text-vision file, or `None` when its sha256 is `VISION_SHA256`."""
    return _vision_file_problem(path, hash_file(path))


def _google_file_problem(path: Path, digest: str) -> str | None:
    if digest != f"sha256:{GOOGLE_SHA256}":
        return (
            f"{path} has {digest}, not sha256:{GOOGLE_SHA256}, the {GOOGLE_FILE} of {GOOGLE_REPO} "
            f"at {GOOGLE_REVISION} that the graft's mapping was established on"
        )
    return None


def _vision_file_problem(path: Path, digest: str) -> str | None:
    if digest != f"sha256:{VISION_SHA256}":
        return (
            f"{path} has {digest}, not sha256:{VISION_SHA256}, the {VISION_FILE} of "
            f"{VISION_REPO} at {VISION_REVISION} whose text sections are the ones the graft "
            "writes"
        )
    return None


def _base_checkpoint_problem(path: Path, digest: str) -> str | None:
    if digest != f"sha256:{BASE_SHA256}":
        return (
            f"{path} has {digest}, not sha256:{BASE_SHA256}, the {BASE_FILE} of {BASE_MODEL} "
            f"at {BASE_REVISION} that the graft's mapping and fold factors were established on"
        )
    return None


@dataclass(frozen=True)
class EmbeddingExportRequest:
    """One graft of an embedding checkpoint into Google's file."""

    model: Path
    output_dir: Path
    weights: str = DEFAULT_WEIGHTS
    # A local copy of Google's file; `None` downloads it.
    base_litertlm: Path | None = None
    # An image checkpoint's: a local copy of Google's text-vision file; `None` downloads it.
    base_litertlm_440m: Path | None = None
    timeout_s: int = GRAFT_TIMEOUT_S
    env: envs.StageEnv = envs.EMBED_EXPORT
    auto_provision: bool = True
    # `--npu`: Qualcomm SoCs to compile the int8 graft's text encoder for (embedding_npu).
    npu: tuple[str, ...] = ()
    npu_env: envs.StageEnv = envs.NPU_QUALCOMM
    # `--npu PTL|LNL`: the Intel compile's environment, on the Windows machine litetune runs on.
    intel_env: envs.StageEnv = envs.NPU_INTEL
    # Seconds each NPU compile may run; the NPU environment's provision has its own
    # budget, `envs.PROVISION_TIMEOUT_S`.
    npu_timeout_s: int = NPU_TIMEOUT_S

    def __post_init__(self) -> None:
        if self.weights not in WEIGHT_MODES:
            raise EmbeddingExportError(
                f"--weights {self.weights}: one of {', '.join(WEIGHT_MODES)}"
            )
        if self.timeout_s < 1:
            raise EmbeddingExportError(f"timeout_s must be at least 1, got {self.timeout_s}")
        if self.npu_timeout_s < 1:
            raise EmbeddingExportError(
                f"npu_timeout_s must be at least 1, got {self.npu_timeout_s}"
            )
        object.__setattr__(self, "npu", tuple(self.npu))
        problem = npu_request_problem(self.npu, self.weights)
        if problem is not None:
            raise EmbeddingExportError(problem)
        object.__setattr__(self, "model", Path(self.model))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))
        if self.base_litertlm is not None:
            object.__setattr__(self, "base_litertlm", Path(self.base_litertlm))
        if self.base_litertlm_440m is not None:
            object.__setattr__(self, "base_litertlm_440m", Path(self.base_litertlm_440m))

    @property
    def intel(self) -> bool:
        """Whether `--npu` names Intel SoCs (one vendor per request)."""
        return bool(self.npu) and all(soc in INTEL_SOCS for soc in self.npu)

    @property
    def npu_environment(self) -> envs.StageEnv:
        """The environment `--npu`'s SoCs compile in."""
        return self.intel_env if self.intel else self.npu_env

    @property
    def tuned_safetensors(self) -> Path:
        return self.model / BASE_FILE

    @property
    def output(self) -> Path:
        return self.output_dir / self.weights / ARTIFACT_NAME

    @property
    def report_path(self) -> Path:
        return self.output_dir / self.weights / REPORT_NAME

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": str(self.model),
            "output_dir": str(self.output_dir),
            "weights": self.weights,
            "base_litertlm": str(self.base_litertlm) if self.base_litertlm else None,
            "base_litertlm_440m": (
                str(self.base_litertlm_440m) if self.base_litertlm_440m else None
            ),
            "timeout_s": self.timeout_s,
            "environment": {"name": self.env.name, "identity": self.env.identity},
            "npu": list(self.npu),
            "npu_timeout_s": self.npu_timeout_s if self.npu else None,
            "npu_environment": (
                {"name": self.npu_environment.name, "identity": self.npu_environment.identity}
                if self.npu
                else None
            ),
        }


def npu_image_soc_problem(socs: tuple[str, ...], model: str) -> str | None:
    """Why `--npu` with these SoCs is refused for a checkpoint tuned on images, or None. An
    Intel LNL image file compiles both encoders (Google publishes no LNL text-vision file);
    every other SoC splices into Google's file for it, which `VISION_NPU_FILES` pins."""
    unpinned = [soc for soc in socs if soc not in VISION_NPU_FILES and soc not in INTEL_SOCS]
    if not unpinned:
        return None
    return NPU_IMAGE_SOC_REFUSED.format(socs=", ".join(unpinned), model=model, pinned=npu_socs())


def npu_request_problem(socs: tuple[str, ...], weights: str) -> str | None:
    """Why `--npu` with these SoCs and weights is refused, or None."""
    intel = [s for s in socs if s in INTEL_SOCS]
    qualcomm = [s for s in socs if s not in INTEL_SOCS]
    if intel and qualcomm:
        return (
            f"--npu {', '.join(socs)}: Qualcomm and Intel SoCs are compiled in different places "
            "(Linux x86-64, Windows x86-64); convert them in two runs"
        )
    if not intel:
        unknown = [s for s in socs if s not in NPU_SOCS]
        if unknown:
            return f"--npu {', '.join(unknown)}: one of {', '.join(NPU_SOCS + INTEL_SOCS)}"
        return request_problem(socs, weights)
    if len(set(intel)) != len(intel):
        return f"--npu names a SoC twice: {', '.join(socs)}"
    if weights != "int8":
        return (
            f"--npu {', '.join(intel)} needs --weights int8, not {weights}: the Intel compile "
            "was measured on the int8 graft with RMSNorm rewritten, and int4 cost 0.0096 on a "
            "Lunar Lake NPU (resolved)"
        )
    return None


@dataclass
class EmbeddingExportResult:
    """What the graft wrote, or why it did not."""

    request: EmbeddingExportRequest
    record: EmbeddingRecord
    checks: CheckSet
    google: dict[str, Any] = field(default_factory=dict)
    base: dict[str, Any] = field(default_factory=dict)
    graft: GraftResult | None = None
    # An image checkpoint's: Google's text-vision file, and the splice into it.
    vision: dict[str, Any] = field(default_factory=dict)
    splice: SpliceResult | None = None
    # An image checkpoint's `--npu`: per SoC, Google's text-vision file for it, as checked.
    vision_npu: dict[str, dict[str, Any]] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    # `hash_file` of the fine-tune's safetensors, taken before the graft reads it.
    checkpoint_sha256: str | None = None
    # `--npu`: one entry per SoC compiled, at its published path once all are.
    npu: list[NpuResult] = field(default_factory=list)
    npu_published: bool = False
    # What publishing got to: each SoC whose directory this run created, with its result,
    # and why publishing stopped. `_npus_on_disk` reads `npu` and `npu_published` from these
    # and the disk when the report is written.
    npu_created: dict[str, NpuResult] = field(default_factory=dict)
    npu_publish_error: str | None = None

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def ok(self) -> bool:
        return self.outcome is Outcome.PASSED

    @property
    def artifact(self) -> Path | None:
        if self.record.is_image:
            # The graft's text file is scratch; the splice writes the file.
            return self.splice.output if self.splice is not None else None
        return self.graft.output if self.graft is not None else None

    def as_dict(self) -> dict[str, Any]:
        graft = self.graft.as_dict() if self.graft else None
        if graft is not None and self.record.is_image:
            graft["output"] = None  # removed with the run's scratch directory
        return {
            "schema": EMBEDDING_CONVERT_SCHEMA,
            "direction": "embedding",
            "verified": False,
            "outcome": self.outcome.value,
            "weights": self.request.weights,
            "prefix": self.record.prefix,
            "modality": self.record.modality,
            "vision_tokens": self.record.vision_tokens,
            "artifact": str(self.artifact) if self.artifact else None,
            "graft": graft,
            "splice": self.splice.as_dict() if self.splice else None,
            "npu": [r.as_dict() for r in self.npu],
            "npu_published": self.npu_published if self.request.npu else None,
            "google_file": self.google,
            "google_vision_file": self.vision if self.record.is_image else None,
            "google_vision_npu_files": (
                self.vision_npu if self.record.is_image and self.request.npu else None
            ),
            "base_checkpoint": self.base,
            "checkpoint": {
                "path": str(self.request.model),
                "sha256": self.checkpoint_sha256,
                "base_model": self.record.base_model,
                "base_model_revision": self.record.base_model_revision,
                "labels": len(self.record.labels) if not self.record.tasks else None,
                "decision_sha256": (self.record.decision_sha256 if not self.record.tasks else None),
                "tasks": (
                    [
                        {
                            "name": task.name,
                            "labels": len(task.labels),
                            "decision_sha256": task.decision_sha256,
                        }
                        for task in self.record.tasks
                    ]
                    if self.record.tasks
                    else None
                ),
            },
            "request": self.request.as_dict(),
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
        }


def _refuse_request(request: EmbeddingExportRequest, record: EmbeddingRecord) -> None:
    # Before any write: the weights folder is written through, and its report replaced, only
    # where no link is on the way and the report there is an earlier one of this stage's.
    below = owned.link_below(request.output_dir, request.report_path)
    if below is not None:
        raise EmbeddingExportError(
            f"{below} is a link, or a file where a folder goes, and convert writes nothing "
            "through one; move it away or pass another --output-dir"
        )
    try:
        owned.check_destination(request.report_path, owned.has_schema(EMBEDDING_CONVERT_SCHEMA))
    except owned.NotOurs as exc:
        raise EmbeddingExportError(f"{exc}; move it away or pass another --output-dir") from exc
    if record.is_image and (problem := npu_image_soc_problem(request.npu, str(request.model))):
        raise EmbeddingExportError(problem)
    if not record.is_image and request.base_litertlm_440m is not None:
        raise EmbeddingExportError(
            f"--base-litertlm-440m is Google's text-vision file, for a checkpoint tuned on "
            f"images; {request.model} was tuned on text, which convert grafts into "
            f"{GOOGLE_FILE} alone"
        )
    if (record.base_model, record.base_model_revision) != (BASE_MODEL, BASE_REVISION):
        raise EmbeddingExportError(
            f"{request.model} records {record.base_model} at {record.base_model_revision}; the "
            f"graft's mapping was established for {BASE_MODEL} at {BASE_REVISION}"
        )
    if record.is_image:
        prefix, whose = IMAGE_PREFIX, "image input's"
    else:
        prefix, whose = DECIDER_PREFIX, "decider's"
    if record.prefix != prefix:
        raise EmbeddingExportError(
            f"{request.model} was trained with the prefix {record.prefix!r}, not the {whose} "
            f"{prefix!r}"
        )
    if not request.tuned_safetensors.is_file():
        found = sorted(p.name for p in request.model.iterdir()) if request.model.is_dir() else []
        raise EmbeddingExportError(
            f"no {BASE_FILE} in {request.model} (it holds {found[:12]}); the graft reads the "
            "fine-tune from that one file"
        )
    if request.base_litertlm is not None and not request.base_litertlm.is_file():
        raise EmbeddingExportError(f"--base-litertlm {request.base_litertlm}: no such file")
    if request.base_litertlm_440m is not None and not request.base_litertlm_440m.is_file():
        raise EmbeddingExportError(
            f"--base-litertlm-440m {request.base_litertlm_440m}: no such file"
        )
    if request.npu:
        if request.intel:
            problem = intel_host_problem() or request.intel_env.refusal()
        else:
            problem = host_problem() or request.npu_env.refusal()
        if problem is not None:
            raise EmbeddingExportError(problem)
    for target in [request.output] + [dir_for(request.output_dir, soc) for soc in request.npu]:
        if target.exists() or target.is_symlink():
            raise EmbeddingExportError(
                f"{target} already exists; name another --output-dir, nothing is written "
                "over a file"
            )


def run_embedding_export(
    request: EmbeddingExportRequest,
    record: EmbeddingRecord,
    events: EventStream | None = None,
) -> EmbeddingExportResult:
    """Graft the checkpoint into Google's file. A refused request raises
    `EmbeddingExportError`; everything after the environment is a check."""
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    _refuse_request(request, record)
    events.stage_started("convert", model=str(request.model), direction="embedding")
    result = EmbeddingExportResult(
        request=request, record=record, checks=CheckSet(name=f"convert:{request.weights}")
    )
    try:
        # The graft reads a copy of the fine-tune, and the digest convert.json
        # records -- the one `verify` binds the file to -- is the copy's: the
        # bytes the graft read, whatever happens to the checkpoint meanwhile.
        request.report_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".litetune-checkpoint-", dir=request.report_path.parent
        ) as snapshot:
            _run(request, result, events, Path(snapshot))
    except BaseException as exc:
        # Whatever `_run` did not turn into a check: the report must not say
        # passed for a file the graft did not finish.
        logger.exception("convert stopped on an unexpected %s", type(exc).__name__)
        _add(result, events, Check.unchecked(GRAFT_CHECK, f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        if request.npu:
            _npus_on_disk(request, result, events)
        request.report_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Never through a link below the output folder, and over an earlier report of
            # this stage only.
            owned.check_owned(request.output_dir, request.report_path)
            owned.write_owned_file(
                request.report_path,
                json.dumps(result.as_dict(), indent=2, default=str) + "\n",
                owned.has_schema(EMBEDDING_CONVERT_SCHEMA),
            )
            events.artifact(str(request.report_path), name=REPORT_NAME)
        except (owned.NotOurs, owned.OwnedPathError) as exc:
            # Checked before the run (`_refuse_request`); something put there since. The
            # run is not passed without the report `verify` reads.
            _add(result, events, Check.unchecked(REPORT_CHECK, f"not written: {exc}"))
        events.stage_finished(result.outcome.value, direction="embedding")
    return result


def _add(result: EmbeddingExportResult, events: EventStream, check: Check) -> Check:
    result.checks.add(check)
    events.check(check)
    return check


def _run(
    request: EmbeddingExportRequest,
    result: EmbeddingExportResult,
    events: EventStream,
    snapshot: Path,
) -> None:
    env = request.env
    tuned = snapshot / request.tuned_safetensors.name
    shutil.copyfile(request.tuned_safetensors, tuned)
    result.checkpoint_sha256 = hash_file(tuned)
    with guard(ENV_CHECK) as sink:
        if request.auto_provision:
            env.provision(events=events)
        sink.append(
            Check.passed(ENV_CHECK, f"{env.name} ({env.identity}) ready at {env.path}")
            if env.ready
            else Check.unchecked(ENV_CHECK, f"environment {env.name!r} {env.unready_detail}")
        )
    if not _add(result, events, sink[0]).conclusive:
        result.limitations.append(f"the graft was not attempted: {sink[0].detail}")
        return

    # -- the inputs -------------------------------------------------------------
    image = result.record.is_image
    wanted = [] if request.base_litertlm else [GOOGLE_HUB_FILE]
    if image and request.base_litertlm_440m is None:
        wanted.append(VISION_HUB_FILE)
    npu_files = (
        {soc: vision_npu_hub_file(soc) for soc in request.npu if soc in VISION_NPU_FILES}
        if image
        else {}
    )
    wanted.extend(npu_files.values())
    wanted.append(BASE_HUB_FILE)
    try:
        fetched = dict(zip(wanted, download(env, wanted, timeout=request.timeout_s), strict=True))
    except DownloadFailed as exc:
        logger.error("could not download %s: %s", [f.filename for f in wanted], exc)
        _add(result, events, Check.unchecked(BASE_CHECKPOINT_CHECK, f"not fetched: {exc}"))
        result.limitations.append(f"the graft was not attempted: {exc}")
        return
    google = request.base_litertlm or fetched[GOOGLE_HUB_FILE]
    base = fetched[BASE_HUB_FILE]
    google_digest = hash_file(google)
    result.google = {
        "path": str(google),
        "source": "--base-litertlm" if request.base_litertlm else "downloaded",
        **GOOGLE_HUB_FILE.as_dict(),
        "sha256": google_digest,
    }
    result.base = {"path": str(base), **BASE_HUB_FILE.as_dict()}
    problem = _google_file_problem(google, google_digest)
    if problem is not None:
        _add(result, events, Check.failed(BASE_FILE_CHECK, problem, observed=result.google))
        return
    _add(
        result,
        events,
        Check.passed(BASE_FILE_CHECK, f"{google.name}, sha256 {GOOGLE_SHA256[:16]}…"),
    )
    vision: Path | None = None
    if image:
        vision = request.base_litertlm_440m or fetched[VISION_HUB_FILE]
        if not _vision_file_checked(request, result, events, vision):
            return
        for soc, hub_file in npu_files.items():
            if not _vision_npu_file_checked(result, events, soc, fetched[hub_file]):
                return
    result.base["sha256"] = hash_file(base)
    problem = _base_checkpoint_problem(base, result.base["sha256"])
    if problem is not None:
        _add(result, events, Check.failed(BASE_CHECKPOINT_CHECK, problem, observed=result.base))
        return
    _add(
        result,
        events,
        Check.passed(
            BASE_CHECKPOINT_CHECK, f"{BASE_MODEL} at {BASE_REVISION}, sha256 {BASE_SHA256[:16]}…"
        ),
    )
    if image and not _frozen_checked(result, events, base, tuned):
        return

    # -- the graft ---------------------------------------------------------------
    if image and request.weights == "int4":
        result.limitations.append(IMAGE_INT4_NOT_MEASURED)
    try:
        grafted = graft(
            env,
            google,
            base,
            tuned,
            # An image checkpoint's text file is scratch, removed with the snapshot.
            snapshot / f"text-{request.weights}.litertlm" if image else request.output,
            request.weights,  # type: ignore[arg-type]
            events=events,
            auto_provision=False,
            timeout=request.timeout_s,
        )
    except EmbeddingConvertError as exc:
        logger.error("the graft refused (%s): %s", exc.cause, exc)
        make = Check.unchecked if exc.cause == "run" else Check.failed
        _add(
            result, events, make(GRAFT_CHECK, f"{exc.cause}: {exc}", observed={"cause": exc.cause})
        )
        return
    except FileNotFoundError as exc:
        logger.exception("a graft input went missing")
        _add(result, events, Check.unchecked(GRAFT_CHECK, f"an input went missing: {exc}"))
        return
    result.graft = grafted
    _add(
        result,
        events,
        Check.passed(
            GRAFT_CHECK,
            f"{grafted.weights}: {grafted.bytes:,} bytes, read back; "
            f"{grafted.norms_written} norms written, folds {grafted.folds}"
            + (f"; spliced into {VISION_FILE} next" if image else ""),
            observed={"sha256": grafted.sha256, "bytes": grafted.bytes},
        ),
    )
    if vision is not None:
        if not _spliced(request, result, events, grafted, vision):
            return
        result.limitations.append(NOT_VERIFIED)
        events.artifact(str(request.output), name=ARTIFACT_NAME, verified=False)
        if request.npu:
            # The graft's text file is still in the snapshot, which outlives this call.
            _compile_npus(request, result, events, grafted)
        return
    result.limitations.append(NOT_VERIFIED)
    events.artifact(str(grafted.output), name=ARTIFACT_NAME, verified=False)
    if request.npu:
        _compile_npus(request, result, events, grafted)


def _vision_file_checked(
    request: EmbeddingExportRequest,
    result: EmbeddingExportResult,
    events: EventStream,
    vision: Path,
) -> bool:
    """Whether `vision` is Google's text-vision file, recorded as a check either way."""
    digest = hash_file(vision)
    result.vision = {
        "path": str(vision),
        "source": "--base-litertlm-440m" if request.base_litertlm_440m else "downloaded",
        **VISION_HUB_FILE.as_dict(),
        "sha256": digest,
    }
    problem = _vision_file_problem(vision, digest)
    if problem is not None:
        _add(result, events, Check.failed(VISION_FILE_CHECK, problem, observed=result.vision))
        return False
    _add(
        result,
        events,
        Check.passed(VISION_FILE_CHECK, f"{vision.name}, sha256 {VISION_SHA256[:16]}…"),
    )
    return True


def _vision_npu_file_checked(
    result: EmbeddingExportResult, events: EventStream, soc: str, path: Path
) -> bool:
    """Whether `path` is Google's text-vision file for `soc` (`VISION_NPU_FILES`),
    recorded as a check either way."""
    pinned = VISION_NPU_FILES[soc]
    digest = hash_file(path)
    result.vision_npu[soc] = {
        "path": str(path),
        "source": "downloaded",
        **vision_npu_hub_file(soc).as_dict(),
        "sha256": digest,
        "bytes": path.stat().st_size,
    }
    if digest != f"sha256:{pinned.sha256}":
        _add(
            result,
            events,
            Check.failed(
                vision_npu_check(soc),
                f"{path} has {digest}, not sha256:{pinned.sha256}, the {pinned.filename} of "
                f"{VISION_REPO} at {VISION_REVISION} whose text encoder the compile replaces",
                observed=result.vision_npu[soc],
            ),
        )
        return False
    _add(
        result,
        events,
        Check.passed(vision_npu_check(soc), f"{path.name}, sha256 {pinned.sha256[:16]}…"),
    )
    return True


def _frozen_checked(
    result: EmbeddingExportResult, events: EventStream, base: Path, tuned: Path
) -> bool:
    """Whether the fine-tune holds the base's frozen tensors, recorded as a check either way.

    The splice keeps Google's vision sections and `end_of_vision`, which are the
    base's (`embedding_vision.frozen_changes`); a checkpoint that changed what
    they come from would be spliced into a file that is not it.
    """
    try:
        changes = frozen_changes(base, tuned)
    except EmbeddingConvertError as exc:
        logger.error("the frozen tensors could not be compared: %s", exc)
        _add(result, events, Check.failed(FROZEN_CHECK, f"{exc.cause}: {exc}"))
        return False
    if changes:
        more = f" and {len(changes) - 5} more" if len(changes) > 5 else ""
        shown = ", ".join(changes[:5]) + more
        _add(
            result,
            events,
            Check.failed(
                FROZEN_CHECK,
                f"the fine-tune holds {len(changes)} of the tensors the image recipe freezes "
                f"otherwise than the base: {shown}. The splice keeps Google's vision encoder, "
                "vision adapter and end_of_vision, which hold the base's, so the file would not "
                "be this checkpoint",
                observed={"changed": changes},
            ),
        )
        return False
    _add(
        result,
        events,
        Check.passed(
            FROZEN_CHECK,
            f"every tensor under {', '.join(FROZEN_PREFIXES)} holds the base's values",
        ),
    )
    return True


def _spliced(
    request: EmbeddingExportRequest,
    result: EmbeddingExportResult,
    events: EventStream,
    grafted: GraftResult,
    vision: Path,
) -> bool:
    """The graft's text tower spliced into `vision` at the output, as one check."""
    try:
        spliced = splice(
            request.env,
            grafted.output,
            vision,
            request.output,
            events=events,
            auto_provision=False,
            timeout=request.timeout_s,
        )
    except EmbeddingConvertError as exc:
        logger.error("the splice refused (%s): %s", exc.cause, exc)
        make = Check.unchecked if exc.cause == "run" else Check.failed
        _add(
            result,
            events,
            make(SPLICE_CHECK, f"{exc.cause}: {exc}", observed={"cause": exc.cause}),
        )
        return False
    except FileNotFoundError as exc:
        logger.exception("a splice input went missing")
        _add(result, events, Check.unchecked(SPLICE_CHECK, f"an input went missing: {exc}"))
        return False
    result.splice = spliced
    _add(
        result,
        events,
        Check.passed(
            SPLICE_CHECK,
            f"{spliced.bytes:,} bytes, read back; {', '.join(spliced.replaced)} from the graft, "
            f"the other {len(spliced.sections) - len(spliced.replaced)} sections {VISION_FILE}'s",
            observed={"sha256": spliced.sha256, "bytes": spliced.bytes},
        ),
    )
    return True


def _compile_npus(
    request: EmbeddingExportRequest,
    result: EmbeddingExportResult,
    events: EventStream,
    grafted: GraftResult,
) -> None:
    """Every `--npu` SoC compiled into a staging directory beside the outputs; when all of
    them compiled, each published into a directory of its own with its report
    (`_publish_npus`). Nothing published is ever removed or moved again."""
    npu_env = request.npu_environment
    with guard(NPU_ENV_CHECK) as sink:
        if request.auto_provision:
            npu_env.provision(events=events)
        sink.append(
            Check.passed(
                NPU_ENV_CHECK,
                f"{npu_env.name} ({npu_env.identity}) ready at {npu_env.path}",
            )
            if npu_env.ready
            else Check.unchecked(
                NPU_ENV_CHECK,
                f"environment {npu_env.name!r} {npu_env.unready_detail}",
            )
        )
    if not _add(result, events, sink[0]).conclusive:
        result.limitations.append(f"no NPU file was compiled: {sink[0].detail}")
        return
    _stage_npus(request, result, events, grafted)


def _stage_npus(
    request: EmbeddingExportRequest,
    result: EmbeddingExportResult,
    events: EventStream,
    grafted: GraftResult,
) -> None:
    request.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".litetune-npu-stage-", dir=request.output_dir) as tmp:
        staged = [
            r
            for soc in request.npu
            if (r := _compile_npu(request, result, events, grafted.output, soc, Path(tmp)))
        ]
        if len(staged) != len(request.npu):
            failed = [soc for soc in request.npu if soc not in {r.soc for r in staged}]
            result.limitations.append(
                f"no NPU file was published: {', '.join(failed)} did not compile. Run again "
                "with another --output-dir"
            )
            return
        _publish_npus(request, result, staged)


def _mkdir(target: Path) -> None:
    """The SoC's directory, created by this run or not at all: an existing one -- made
    since the check before the compile -- is a FileExistsError, and nothing is replaced."""
    os.mkdir(target)


def _place(source: Path, target: Path) -> None:
    """One staged file put into the SoC's new directory without replacing anything: a
    hard link fails with FileExistsError where a file of that name appeared, which a
    rename would overwrite. Then the staged name is removed. Staging is inside the
    output directory, so both are on one filesystem."""
    os.link(source, target)
    source.unlink()


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")


def _publish_npus(
    request: EmbeddingExportRequest, result: EmbeddingExportResult, staged: list[NpuResult]
) -> None:
    """Each staged SoC published in turn: its report written in staging, its directory
    created exclusively, the model and then the report linked into it. The first failure
    stops the rest; an OSError is recorded, anything else (an interrupt) goes on once it
    is. Nothing is rolled back: what reached the disk is what the report says, read from
    the disk (`_npus_on_disk`)."""
    try:
        for compiled in staged:
            target = dir_for(request.output_dir, compiled.soc)
            published = compiled.moved_to(target / ARTIFACT_NAME)
            staged_report = compiled.output.parent / REPORT_NAME
            _write_report(staged_report, npu_report(result, published))
            # Recorded before the mkdir, so an interrupt right after it still names the
            # directory; taken back if the directory was not ours to make. The directory is
            # identified by its path: one deleted and recreated by someone else meanwhile
            # would read as this run's.
            result.npu_created[compiled.soc] = published
            try:
                _mkdir(target)
            except FileExistsError:
                del result.npu_created[compiled.soc]
                raise
            _place(compiled.output, target / ARTIFACT_NAME)
            _place(staged_report, target / REPORT_NAME)
    except BaseException as exc:
        logger.exception("publishing the NPU files stopped")
        result.npu_publish_error = f"{type(exc).__name__}: {exc}"
        if not isinstance(exc, OSError):
            raise


def _npus_on_disk(
    request: EmbeddingExportRequest, result: EmbeddingExportResult, events: EventStream
) -> None:
    """`npu` and `npu_published` from the disk: an SoC counts as published when the
    directory this run created holds a report whose `npu.sha256` is the model's there.
    A directory it created that does not is named as partial; none is removed."""
    published, partial = [], []
    for npu in result.npu_created.values():
        if _published_whole(npu.output):
            published.append(npu)
        else:
            partial.append(str(npu.output.parent))
    result.npu = published
    result.npu_published = bool(request.npu) and len(published) == len(request.npu)
    for npu in published:
        events.artifact(str(npu.output), name=npu_artifact_name(npu.soc), verified=False)
        events.artifact(str(npu.output.parent / REPORT_NAME), name=f"{REPORT_NAME} (npu {npu.soc})")
    for text in dict.fromkeys(npu_limitation(npu) for npu in published):
        result.limitations.append(text)
    if result.npu_publish_error is None and not partial:
        if published:
            _add(result, events, Check.passed(NPU_PUBLISH_CHECK, f"{len(published)} published"))
        return
    detail = f"published {len(published)} of {len(request.npu)}"
    if result.npu_publish_error:
        detail += f"; publishing stopped on {result.npu_publish_error}"
    if partial:
        detail += f"; written in part, left as they are: {', '.join(partial)}"
    _add(result, events, Check.unchecked(NPU_PUBLISH_CHECK, f"run: {detail}"))
    result.limitations.append(f"{detail}. Run the rest with another --output-dir")


def _published_whole(model: Path) -> bool:
    """Whether `model`'s directory holds it and a report naming its sha256."""
    try:
        report = json.loads((model.parent / REPORT_NAME).read_text(encoding="utf-8"))
        return model.is_file() and f"sha256:{report['npu']['sha256']}" == hash_file(model)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def npu_report(result: EmbeddingExportResult, npu: NpuResult) -> dict[str, Any]:
    """The report beside an NPU file: what it was compiled from, what it is, and that it
    is not verified. `kind` "npu" and `npu.sha256` are what `verify` reads to refuse it."""
    whole = result.as_dict()
    report = {
        "schema": EMBEDDING_CONVERT_SCHEMA,
        "direction": "embedding",
        "kind": "npu",
        "verified": False,
        "outcome": Outcome.PASSED.value,
        "weights": result.request.weights,
        "prefix": result.record.prefix,
        "artifact": str(npu.output),
        "npu": npu.as_dict(),
        "signatures": list(NPU_SIGNATURES),
        "source_graft": whole["graft"],
        "google_file": result.google,
        "checkpoint": whole["checkpoint"],
        "request": result.request.as_dict(),
        "limitations": [NPU_NOT_VERIFIED],
    }
    report["limitations"] = [npu_limitation(npu)]
    if npu.image is not None:
        report |= {
            "modality": result.record.modality,
            "vision_tokens": result.record.vision_tokens,
            "google_vision_npu_file": npu.image.get("google_vision_npu_file"),
        }
    return report


def npu_limitation(npu: NpuResult) -> str:
    """What is not known of one published NPU file."""
    if npu.vendor == "Qualcomm":
        if npu.image is not None:
            return npu_image_not_verified(npu.soc, npu.image["google_vision_npu_file"]["filename"])
        return NPU_NOT_VERIFIED
    runs = INTEL_IMAGE_DEVICE_RUNS if npu.image is not None else INTEL_DEVICE_RUNS
    how = (
        f"Google's {npu.image['google_vision_npu_file']['filename']} with the compiled text "
        "encoder spliced in; its vision encoder is Google's NPU build"
        if npu.image is not None and npu.image.get("google_vision_npu_file")
        else "both encoders compiled by litetune, packed with the CPU file's other sections"
        if npu.image is not None
        else "the compiled text encoder packed with the graft's other sections"
    )
    return INTEL_NOT_VERIFIED.format(soc=npu.soc, how=how, measured=runs.get(npu.soc, "none"))


def _compile_npu(
    request: EmbeddingExportRequest,
    result: EmbeddingExportResult,
    events: EventStream,
    grafted: Path,
    soc: str,
    stage: Path,
) -> NpuResult | None:
    """The int8 graft's text encoder compiled for `soc` into `stage`, as one check; its
    result, or None. Anything that escapes the compile is this SoC's, as `run`. An image
    checkpoint's is then spliced into Google's text-vision file for `soc`, as one more
    check (`_spliced_npu`)."""
    name = npu_check(soc)
    image = result.record.is_image
    # An Intel image file for a SoC Google has no text-vision file for: both encoders
    # compiled from the CPU file and packed, nothing spliced.
    both = image and soc in INTEL_SOCS and soc not in VISION_NPU_FILES
    try:
        if soc in INTEL_SOCS:
            compiled = compile_for_intel(
                request.env,
                request.intel_env,
                request.output if both else grafted,
                soc,
                stage / soc / (COMPILED_NAME if image and not both else ARTIFACT_NAME),
                vision=both,
                events=events,
                timeout=request.npu_timeout_s,
            )
        else:
            compiled = compile_for_npu(
                request.npu_env,
                grafted,
                soc,
                stage / soc / (COMPILED_NAME if image else ARTIFACT_NAME),
                events=events,
                auto_provision=False,
                timeout=request.npu_timeout_s,
            )
    except EmbeddingNpuError as exc:
        logger.error("the %s compile stopped (%s): %s", soc, exc.cause, exc)
        make = Check.unchecked if exc.cause in NPU_RUN_CAUSES else Check.failed
        _add(result, events, make(name, f"{exc.cause}: {exc}", observed={"cause": exc.cause}))
        return None
    except Exception as exc:  # noqa: BLE001 -- the SoC's own check, the others go on
        logger.exception("the %s compile raised", soc)
        _add(
            result,
            events,
            Check.unchecked(name, f"run: {type(exc).__name__}: {exc}", observed={"cause": "run"}),
        )
        return None
    if compiled.vendor == "Qualcomm":
        context = compiled.report["qnn_context"]
        detail = (
            f"{compiled.bytes:,} bytes; the text encoder ({compiled.encoder_bytes:,} bytes) one "
            f"DISPATCH_OP per signature over one {context['bytecode_size']:,}-byte QNN context, "
            f"{context['to_weights']}x the encoder's weight bytes (gate: {context['gate']}), "
            f"stamped for {'/'.join(compiled.report['stamp'])}, QAIRT {compiled.report['qairt']}; "
            f"compiled in {compiled.compile_s:.0f} s, read back"
        )
    else:
        versions = compiled.report.get("compiler") or {}
        vision = compiled.report.get("vision_encoder")
        detail = (
            f"{compiled.bytes:,} bytes; the text encoder ({compiled.encoder_bytes:,} bytes) one "
            f"DISPATCH_OP per signature, stamped {'/'.join(compiled.report['stamp'])}, "
            f"{compiled.report['rms_norm']['rewritten']} RMSNorms rewritten"
            + (
                f"; the vision encoder ({vision['bytes']:,} bytes) likewise, "
                f"{vision['rms_norm']['rewritten']} RMSNorms rewritten"
                if vision
                else ""
            )
            + f"; compiled with ai-edge-litert {versions.get('ai-edge-litert')} and OpenVINO "
            f"{versions.get('openvino')} in "
            f"{compiled.compile_s:.0f} s; read back"
        )
    _add(
        result,
        events,
        Check.passed(name, detail, observed={"sha256": compiled.sha256, "bytes": compiled.bytes}),
    )
    if both:
        return replace(
            compiled,
            image={
                "google_vision_npu_file": None,
                "packed_from": {
                    "path": str(request.output),
                    "sha256": result.splice.sha256 if result.splice else None,
                },
            },
        )
    if image:
        return _spliced_npu(request, result, events, compiled)
    return compiled


def _spliced_npu(
    request: EmbeddingExportRequest,
    result: EmbeddingExportResult,
    events: EventStream,
    compiled: NpuResult,
) -> NpuResult | None:
    """`compiled`'s text encoder spliced into Google's text-vision file for its SoC, beside
    it as `ARTIFACT_NAME`, as one check; the result describing the spliced file, or None.
    The compile's own file is removed either way."""
    soc, name = compiled.soc, npu_splice_check(compiled.soc)
    try:
        spliced = splice_npu(
            request.env,
            compiled.output,
            Path(result.vision_npu[soc]["path"]),
            compiled.output.parent / ARTIFACT_NAME,
            soc,
            compiled.encoder_sha256,
            events=events,
            auto_provision=False,
            timeout=request.timeout_s,
        )
    except EmbeddingConvertError as exc:
        logger.error("the %s splice refused (%s): %s", soc, exc.cause, exc)
        make = Check.unchecked if exc.cause == "run" else Check.failed
        _add(result, events, make(name, f"{exc.cause}: {exc}", observed={"cause": exc.cause}))
        return None
    except Exception as exc:  # noqa: BLE001 -- the SoC's own check, the others go on
        logger.exception("the %s splice raised", soc)
        _add(
            result,
            events,
            Check.unchecked(name, f"run: {type(exc).__name__}: {exc}", observed={"cause": "run"}),
        )
        return None
    finally:
        compiled.output.unlink(missing_ok=True)
    pinned = VISION_NPU_FILES[soc]
    _add(
        result,
        events,
        Check.passed(
            name,
            f"{spliced.bytes:,} bytes, read back; {', '.join(spliced.replaced)} from the compile, "
            f"the other {len(spliced.sections) - len(spliced.replaced)} sections "
            f"{pinned.filename}'s",
            observed={"sha256": spliced.sha256, "bytes": spliced.bytes},
        ),
    )
    return replace(
        compiled,
        output=spliced.output,
        bytes=spliced.bytes,
        sha256=spliced.sha256.removeprefix("sha256:"),
        image={
            "google_vision_npu_file": result.vision_npu[soc],
            # Its `output` is the staged path; the report's `artifact` is the published one.
            "splice": {k: v for k, v in spliced.as_dict().items() if k != "output"},
            "compiled_file": {
                "bytes": compiled.bytes,
                "sha256": compiled.sha256,
                "kept": False,
            },
        },
    )


def summarise(result: EmbeddingExportResult) -> list[str]:
    into = f"{GOOGLE_FILE}, spliced into {VISION_FILE}" if result.record.is_image else GOOGLE_FILE
    lines = [
        f"outcome: {result.outcome.value}",
        f"  embedding checkpoint {result.request.model}: {result.request.weights} graft into "
        f"{into}",
    ]
    if result.record.is_image:
        lines.append(
            f"  tuned on images at most {result.record.vision_tokens} vision tokens per image; "
            "the app must give the runtime the same budget"
        )
    written = result.splice if result.record.is_image else result.graft
    if written is not None:
        lines.append(f"  {written.bytes:,} bytes — {written.output}")
    for npu in result.npu:
        lines.append(f"  {npu.soc} NPU: {npu.bytes:,} bytes — {npu.output}")
        if npu.as_dict()["device_run"]:
            lines.append(f"    on a device: {npu.as_dict()['device_run']}")
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    if result.artifact is not None:
        lines.append("  produced, not verified: run `litetune verify` on the artifact")
    return lines
