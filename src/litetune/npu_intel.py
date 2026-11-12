"""EmbeddingGemma 2 on an Intel NPU (Panther Lake, Lunar Lake): `convert --npu PTL|LNL` and
`verify --backend npu`, both through a Windows machine with that NPU over ssh (`ssh_box`).

Every step here is one the hand-made measurements took (MEASUREMENTS.md, "The same fine-tune
on Intel Panther Lake and Lunar Lake"; measurements/2026-11-01-eg2-lunar-lake and
2026-11-05-eg2-image-intel in the project tree), ported, not changed:

**convert** (`compile_for_intel`):
  1. here, in `envs.EXPORT`: the int8 graft's text encoder cut out with its weights inline and
     only `NPU_SIGNATURES` (as for Qualcomm), and every `odml.rms_norm` composite of its
     signatures replaced by its decomposition with x scaled by 1/16 before it is squared,
     `RMS_NORM_SCALE` -- the square of the int8 graft overflowed float16 inside OpenVINO's
     TFLite frontend (up to 1.6e6), which the NPU computes in; the frontend translates the
     composite itself, so the decomposition must be inlined to be seen. For a checkpoint tuned
     on images and compiled for LNL, the vision encoder the same way (`VISION_SIGNATURES`,
     the CPU file's order: LiteRT-LM 0.18.0 refused every picture with `vision_70` first);
  2. on the box, Python 3.12 or later: a private environment in the run's directory. What is
     pinned, and how: the ai-edge-litert 2.3.0 wheel and the ai-edge-litert-sdk-intel 2.3.0
     source distribution by sha256, downloaded on the box and hashed there before pip sees them
     (`COMPILER_WHEELS`, `INTEL_SDK`); every other distribution by version only, through a pip
     constraints file (`COMPILE_CONSTRAINTS`; openvino 2026.3.1 among them), and the installed
     versions are compared with `COMPILE_VERSIONS` before anything compiles; the two NPU
     compiler DLLs the SDK's build downloads from OpenVINO's archive by sha256
     (`NPU_COMPILER_DLLS`), compared after the install. A mismatch compiles nothing. Then
     LiteRT's `aot_compile` for the SoC with weight
     sharing and `NPUW_ONLINE_PIPELINE=NONE` (`COMPILE_OPTIONS`) -- without the latter NPUW
     split each signature into ~30 compiled pieces, the file 911.9 MB and 20.6 ms per text on
     PTL against 635.2 MB and 12.3 ms;
  3. here: every signature one DISPATCH_OP, the stamp `IntelOpenVINO`/<SoC>, every
     signature's inputs and outputs as cut; the compiled encoder packed with the graft's
     metadata, tokenizer and embedder (Google's Qualcomm section order, as `embedding_npu`)
     and read back. An image checkpoint's PTL file is then Google's
     `embeddinggemma-2-text-vision-440m_Intel_PTL.litertlm` with its text encoder replaced
     (`embedding_vision.splice_npu`); Google publishes no LNL text-vision file, so an LNL
     file packs both compiled encoders with the CPU text-vision file's other sections.

**verify** (`run_sides`): the file and the inputs are copied to the box, flutter_edge_ai's
Windows native archive (`NATIVE`, sha256-pinned) is downloaded there, `device_runner`'s
runner embeds every input in the desktop session through PsExec, and the vectors come back
as `embedding_verify`'s engine scripts write them. Google's Intel file for the SoC
(`GOOGLE_INTEL_FILES`) is downloaded on the box for `--with-base`.

The box's NPU generation is read from the PCI device id of its compute accelerator
(`NPU_PCI_IDS`): an Intel NPU file runs on the generation it was compiled for only (Google's
PTL file on LNL: "Encountered unresolved custom op: DISPATCH_OP").
"""

from __future__ import annotations

import hashlib
import json
import logging
import ntpath
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from litetune import envs
from litetune.device_runner import RUNNER_SCRIPT, npu_evidence, read_output
from litetune.embedding_convert import GOOGLE_REPO
from litetune.embedding_npu import NPU_SIGNATURES, EmbeddingNpuError, NpuResult
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.ssh_box import BoxError, SshTarget, WindowsBox

logger = logging.getLogger(__name__)

VENDOR = "Intel"
INTEL_SOCS: tuple[str, ...] = ("PTL", "LNL")
# The PCI device id of each generation's NPU: Linux's ivpu driver
# (drivers/accel/ivpu/ivpu_drv.h, PCI_DEVICE_ID_PTL 0xb03e, PCI_DEVICE_ID_LNL 0x643e). The
# Panther Lake box measured on (Core Ultra X7 358H) lists its NPU as PCI\VEN_8086&DEV_B03E.
NPU_PCI_IDS: dict[str, str] = {"B03E": "PTL", "643E": "LNL"}
# The stamp the Intel plugin writes, manufacturer then model, as on every compiled section
# of the measurements.
STAMP_MAKER = "IntelOpenVINO"
STAMP_BYTES = 250
# The vision encoder's signatures, in the order the CPU file has them.
VISION_SIGNATURES: tuple[str, ...] = ("vision_140", "vision_70")
RMS_NORM_SCALE = 0.0625
COMPILE_OPTIONS: dict[str, Any] = {
    "intel_openvino_enable_weight_sharing": True,
    "intel_openvino_configs_map": "NPUW_ONLINE_PIPELINE=NONE",
}
# An allowance for one SoC's compile and the box's environment, not a measurement: the
# compiles took 114-148 s on the laptops measured.
INTEL_TIMEOUT_S = 3600
# Seconds a transfer may take per MB, and at least: the transfers measured from this
# project's Mac to the PTL box ran at about 1 MB/s.
TRANSFER_S_PER_MB = 10
TRANSFER_MIN_S = 600


@dataclass(frozen=True)
class Pinned:
    url: str
    sha256: str
    bytes: int

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[-1]

    def as_dict(self) -> dict[str, Any]:
        return {"url": self.url, "sha256": self.sha256, "bytes": self.bytes}


# flutter_edge_ai's Windows native archive the Intel NPU measurements ran:
# LiteRtLm.dll (LiteRT-LM v0.18.0's C API), LiteRtDispatch.dll and OpenVINO's NPU stack.
NATIVE_TAG = "native-v0.18.0-h"
NATIVE = Pinned(
    "https://github.com/DenisovAV/flutter_gemma/releases/download/native-v0.18.0-h/"
    "litertlm-windows_x86_64.tar.gz",
    "9b550ad40c5ef33346596d21df9498217eb96662a7bd457272b6c5e6742d5d59",
    104_948_433,
)
# The oldest Python the compile environment installs on: numpy 2.5.4 (`COMPILE_CONSTRAINTS`)
# requires 3.12 (PyPI, read 2026-11-12).
COMPILE_MIN_PYTHON = (3, 12)
# ai-edge-litert 2.3.0's Windows wheels for 3.12 and later, from PyPI's JSON for the release
# (read 2026-11-12): the compiles measured ran the cp312 one.
_WHEELS = "https://files.pythonhosted.org/packages/"
COMPILER_WHEELS: dict[tuple[int, int], Pinned] = {
    (3, 12): Pinned(
        _WHEELS + "3e/f6/529d465a222282252226d272325d85bcbcf33e618eb3fc241d18f1a645a5/"
        "ai_edge_litert-2.3.0-cp312-cp312-win_amd64.whl",
        "b33b039667da6c57815f88d4709c1b31890375fa2cd35f165a3bf9dfd36f23a3",
        20_670_680,
    ),
    (3, 13): Pinned(
        _WHEELS + "74/67/2cba4e358d8acdf0953e132a5fb2618c5f7944a1b82b0fa0247133d2592e/"
        "ai_edge_litert-2.3.0-cp313-cp313-win_amd64.whl",
        "c61e7bfe1938f94f2de7062e580b95f141157220af46c59c65fac8dd72d426b0",
        20_670_587,
    ),
    (3, 14): Pinned(
        _WHEELS + "4b/e6/71e7c3164c7c4c3d3e06e224ba54559b7f5730fa4527fda5a48bf59d3ed0/"
        "ai_edge_litert-2.3.0-cp314-cp314-win_amd64.whl",
        "08cec0910d071345743379c9bac1b1d76f5050d9dd2d525e2300826ba132e89c",
        21_401_139,
    ),
}
# A source distribution: building it downloads OpenVINO 2026.3.1's Windows archive for the
# NPU compiler DLLs the openvino wheel lacks (its setup.py).
INTEL_SDK = Pinned(
    _WHEELS + "0a/0e/8fe2dbf979f2be7397739100915577b8dc00a44882a3a1051be07949e9d9/"
    "ai_edge_litert_sdk_intel-2.3.0.tar.gz",
    "906b408dfa4942f90ef2fdbb83b7f488f411745b2f748b1a706e1eeff9d7daa7",
    6_986,
)
# The rest of the compile environment, as `pip freeze` listed it in the environment the
# 2026-11-01 compiles ran in.
COMPILE_CONSTRAINTS: tuple[str, ...] = (
    "openvino==2026.3.1",
    "openvino-telemetry==2025.2.0",
    "flatbuffers==25.12.19",
    "numpy==2.5.4",
    "ml_dtypes==0.6.0",
    "protobuf==7.36.2",
    "backports.strenum==1.2.8",
    "tqdm==4.70.1",
    "typing_extensions==4.16.0",
)
# What the box's compile environment must hold before it compiles, checked there
# (`_COMPILE_SCRIPT`'s `pins_problem`): every version above and the two 2.3.0 packages, and
# the sha256 of the two NPU compiler DLLs the SDK's setup.py extracts from OpenVINO 2026.3.1's
# Windows archive (`runtime/bin/intel64/Release/`, hashed from that archive 2026-11-12) into
# its `data` directory.
COMPILE_VERSIONS: dict[str, str] = {
    "ai-edge-litert": "2.3.0",
    "ai-edge-litert-sdk-intel": "2.3.0",
    **dict(c.split("==") for c in COMPILE_CONSTRAINTS),
}
NPU_COMPILER_DLLS: dict[str, str] = {
    "openvino_intel_npu_compiler.dll": (
        "b34404e27ab935d178706160cfe789658e8a6398ee8343143692beb150514a89"
    ),
    "openvino_intel_npu_compiler_loader.dll": (
        "c854b0eba42e10389f9b2612c335d34564167654cb543500df6e352a493c29bf"
    ),
}


@dataclass(frozen=True)
class GoogleIntelFile:
    soc: str
    repo: str
    filename: str
    revision: str
    sha256: str
    bytes: int

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.filename}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "filename": self.filename,
            "revision": self.revision,
            "sha256": self.sha256,
            "bytes": self.bytes,
        }


# Google's Intel builds at the revisions litetune pins (`embedding_export.GOOGLE_REVISION`,
# `embedding_vision.VISION_REVISION`); sha256 and size are the Hub's LFS ones. Neither
# repository has an LNL file at those revisions.
GOOGLE_TEXT_REVISION = "9be6e8b90982095dc05c2bd162e4b954ee4dbac7"
GOOGLE_VISION_REPO = "litert-community/embeddinggemma-2-text-vision-440m-litert-lm"
GOOGLE_VISION_REVISION = "e301f74d5551b0c2641bd5cb4652a76239d5c5f8"
GOOGLE_INTEL_FILES: dict[tuple[str, str], GoogleIntelFile] = {
    ("text", "PTL"): GoogleIntelFile(
        "PTL",
        GOOGLE_REPO,
        "embeddinggemma-2-text-270m_Intel_PTL.litertlm",
        GOOGLE_TEXT_REVISION,
        "048e219d702d23cf19cb9a75e7595e61e320bc61a3919e0cbf1a30dfb5cc64f4",
        316_715_544,
    ),
    ("image", "PTL"): GoogleIntelFile(
        "PTL",
        GOOGLE_VISION_REPO,
        "embeddinggemma-2-text-vision-440m_Intel_PTL.litertlm",
        GOOGLE_VISION_REVISION,
        "7f4c104b30ea6185516439aef534b84d9e7066366112506d5d8843e350fd08c9",
        752_061_108,
    ),
}

# What a file of this kind has done on a device, per SoC: the only statements this module
# makes about one. MEASUREMENTS.md and the measurements directories hold the numbers.
DEVICE_RUNS: dict[str, str] = {
    "PTL": (
        "an int8 graft's text encoder compiled this way for PTL (RMSNorm rewritten, "
        "NPUW_ONLINE_PIPELINE=NONE) ran on one Panther Lake NPU on 2026-11-01, by hand: k=10 "
        "decider 0.9311 against 0.9312 for float32 on banking77, 11.4 ms per text"
    ),
    "LNL": (
        "an int8 graft's text encoder compiled this way for LNL ran on one Lunar Lake NPU on "
        "2026-11-01, by hand: k=10 decider 0.9310 against 0.9312 for float32 on banking77, "
        "13.6 ms per text"
    ),
}
IMAGE_DEVICE_RUNS: dict[str, str] = {
    "PTL": (
        "a text-vision file made this way (Google's PTL file, our compiled text encoder) ran "
        "on one Panther Lake NPU on 2026-11-05, by hand: beans k=10 decider 0.9347 against "
        "0.9380 on that machine's CPU, 52.7 ms per picture"
    ),
    "LNL": (
        "a text-vision file made this way (both encoders compiled for LNL) ran on one Lunar "
        "Lake NPU on 2026-11-05, by hand: beans k=10 decider 0.9347 against 0.9380 on that "
        "machine's CPU, 298.6 ms per picture"
    ),
}


def soc_of(facts_ids: Sequence[str]) -> str | None:
    found = {NPU_PCI_IDS[i] for i in facts_ids if i in NPU_PCI_IDS}
    return found.pop() if len(found) == 1 else None


def google_file(kind: str, soc: str) -> GoogleIntelFile | None:
    return GOOGLE_INTEL_FILES.get((kind, soc))


def transfer_timeout(size: int) -> int:
    return max(TRANSFER_MIN_S, int(size / 1e6 * TRANSFER_S_PER_MB))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


BoxFactory = Callable[[SshTarget, "str | None"], WindowsBox]


def _default_box(target: SshTarget, psexec: str | None) -> WindowsBox:
    return WindowsBox.over_ssh(target, psexec=psexec)


# ---------------------------------------------------------------------------
# verify: the runner on the box
# ---------------------------------------------------------------------------


@dataclass
class SideRun:
    """One side's run on the box: its report as an engine script's, or why there is none."""

    report: dict[str, Any]
    failure: str | None


@dataclass
class BoxRun:
    sides: dict[str, SideRun]
    # Why nothing usable came back, before any side ran; None when the sides did run.
    failure: str | None
    # What the box was and what was done there, for the manifest.
    device: dict[str, Any]


def box_problem_for_run(box: WindowsBox, soc: str) -> str | None:
    """Why `box` cannot run an NPU file for `soc`, from its probe, or None."""
    facts = box.facts
    if facts is None:
        return "the box was not probed"
    problem = box.python_problem(facts) or box.console_problem(facts)
    if problem:
        return problem
    found = soc_of(facts.npu_pci_ids)
    if found is None:
        listed = ", ".join(facts.npu_pci_ids) or "none"
        return (
            f"{box.target.host} has no Intel NPU litetune knows (compute accelerator PCI ids: "
            f"{listed}; known: {', '.join(f'{k} {v}' for k, v in NPU_PCI_IDS.items())})"
        )
    if found != soc:
        return (
            f"the file is compiled for {soc}, and {box.target.host}'s NPU is {found} "
            f"(PCI id {', '.join(facts.npu_pci_ids)}): an Intel NPU file runs on the generation "
            "it was compiled for only"
        )
    return None


def run_sides(
    target: SshTarget,
    sides: Sequence[tuple[str, Path | GoogleIntelFile]],
    common: dict[str, Any],
    work: Path,
    soc: str,
    timeout: int,
    *,
    psexec: str | None = None,
    events: EventStream | None = None,
    box_factory: BoxFactory | None = None,
) -> BoxRun:
    """Embed `common`'s inputs with each side's file on the box's NPU, one after another in
    one desktop session, and write each side's vectors to `work/<name>.npy`.

    `common` is `embedding_verify`'s: {"texts": path, "prefix"} or {"images": path,
    "image_sha256", "vision_tokens"}. The first side is the candidate; when it fails the
    others do not run. Raises nothing about the box: what went wrong is `failure`.
    """
    device: dict[str, Any] = {
        "target": target.text,
        "native": {"tag": NATIVE_TAG, **NATIVE.as_dict()},
        "soc": soc,
    }
    try:
        box = (box_factory or _default_box)(target, psexec)
    except BoxError as exc:
        return BoxRun({}, str(exc), device)
    try:
        facts = box.probe()
    except BoxError as exc:
        return BoxRun({}, f"the box could not be probed: {exc}", device)
    device["box"] = facts.as_dict()
    if (problem := box_problem_for_run(box, soc)) is not None:
        return BoxRun({}, problem, device)
    try:
        return _run_on_box(box, sides, common, work, timeout, device, events)
    finally:
        left = box.remove_work()
        device["timings_s"] = dict(box.timings)
        device["work_removed"] = left is None
        if left is not None:
            logger.warning("%s", left)
            device["work_left"] = left


def _run_on_box(
    box: WindowsBox,
    sides: Sequence[tuple[str, Path | GoogleIntelFile]],
    common: dict[str, Any],
    work: Path,
    timeout: int,
    device: dict[str, Any],
    events: EventStream | None,
) -> BoxRun:
    assert box.facts is not None and box.facts.python is not None
    images = "images" in common
    try:
        remote = box.make_work()
        device["work"] = remote
        if events:
            events.note(f"{box.target.host}: fetching {NATIVE_TAG} on the box")
        box.fetch(
            NATIVE.url, NATIVE.sha256, box.remote("native.tar.gz"), transfer_timeout(NATIVE.bytes)
        )
        box.untar(box.remote("native.tar.gz"), box.remote("native"))
        stage = work / "box"
        stage.mkdir()
        (stage / "runner.py").write_text(RUNNER_SCRIPT, encoding="utf-8")
        box.put(stage / "runner.py", box.remote("runner.py"), COMMAND_PUT_S)
        spec: dict[str, Any] = {
            "native": box.remote("native"),
            "native_files": sorted(NATIVE_FILES),
            "max_input_length": common.get("max_input_length", 1024),
            "threads": common.get("threads") or 4,
        }
        if images:
            paths = json.loads(Path(common["images"]).read_text(encoding="utf-8"))
            digests = common["image_sha256"]
            listed = _pack_images(paths, digests, stage / "images.tar")
            box.put(
                stage / "images.tar",
                box.remote("images.tar"),
                transfer_timeout((stage / "images.tar").stat().st_size),
            )
            box.untar(box.remote("images.tar"), box.remote("images"))
            spec |= {
                "kind": "images",
                "images": listed,
                "images_dir": box.remote("images"),
                "vision_tokens": common["vision_tokens"],
                "backend": "npu",
                "vision_backend": "npu",
            }
            rows = len(listed)
        else:
            texts = json.loads(Path(common["texts"]).read_text(encoding="utf-8"))
            spec |= {"kind": "texts", "texts": texts, "prefix": common["prefix"], "backend": "npu"}
            rows = len(texts)
        models: dict[str, dict[str, Any]] = {}
        for name, source in sides:
            target_path = box.remote(f"{name}.litertlm")
            if isinstance(source, GoogleIntelFile):
                if events:
                    events.note(f"{box.target.host}: downloading {source.filename} on the box")
                box.fetch(source.url, source.sha256, target_path, transfer_timeout(source.bytes))
                models[name] = {"source": "downloaded on the box", **source.as_dict()}
            else:
                size = source.stat().st_size
                if events:
                    events.note(f"{box.target.host}: copying {source.name} ({size:,} bytes)")
                box.put(source, target_path, transfer_timeout(size))
                models[name] = {"source": str(source), "bytes": size, "sha256": _sha256(source)}
            side_spec = {
                **spec,
                "model": target_path,
                "cache_dir": box.remote(f"cache-{name}"),
                "out_dir": box.remote(f"out-{name}"),
                "runtime": {"flutter_edge_ai_native": NATIVE_TAG, "native_sha256": NATIVE.sha256},
            }
            local_spec = stage / f"spec-{name}.json"
            local_spec.write_text(json.dumps(side_spec, ensure_ascii=False), encoding="utf-8")
            box.put(local_spec, box.remote(f"spec-{name}.json"), COMMAND_PUT_S)
        device["models"] = models
        cmd = stage / "run.cmd"
        cmd.write_text(_run_cmd(box.facts.python, [name for name, _ in sides]), encoding="utf-8")
        box.put(cmd, box.remote("run.cmd"), COMMAND_PUT_S)
        if events:
            events.note(
                f"{box.target.host}: embedding {rows} inputs on the NPU, "
                f"{' then '.join(name for name, _ in sides)}"
            )
        code = box.run_console(box.remote("run.cmd"), timeout, "the NPU run")
        device["exit"] = code
        expected = list(NPU_SIGNATURES) + ([f"vision_{common['vision_tokens']}"] if images else [])
        device["expected_signatures"] = expected
        out: dict[str, SideRun] = {}
        for name, _ in sides:
            local = work / f"out-{name}"
            local.mkdir()
            missing: dict[str, str] = {}
            for leaf in SIDE_FILES:
                try:
                    box.get(
                        box.remote(f"out-{name}", leaf),
                        local / leaf,
                        transfer_timeout(rows * 768 * 4 if leaf == "vectors.bin" else 0),
                    )
                except BoxError as exc:
                    missing[leaf] = str(exc)
            out[name] = _side(
                name, local, rows, work, models[name], expected, box.remote("native"), missing
            )
        return BoxRun(out, None, device)
    except BoxError as exc:
        return BoxRun({}, str(exc), device)


COMMAND_PUT_S = 300
# What each side leaves in its out directory on the box: the contract's two files, the
# runtime's stderr, the runner's stdout, and the exit code the command file recorded.
SIDE_FILES = ("exit.txt", "run.json", "vectors.bin", "runtime.log", "runner.out")
# The libraries the NPU run must load from the pinned native archive and nowhere else: the
# C API, LiteRT's dispatch and OpenVINO (names compared without case).
NATIVE_LIBRARIES = ("litertlm.dll", "litertdispatch.dll", "openvino.dll")
# The pinned archive's files (`NATIVE`), all at its top level, with their sizes: read with
# `tar tzvf` of the archive of that sha256 on 2026-11-12. A library of one of these names
# loaded from anywhere but the run's copy of the archive fails the run.
NATIVE_FILES: dict[str, int] = {
    "libwebgpu_dawn.dll": 11906048,
    "dxil.dll": 1503304,
    "libGemmaModelConstraintProvider.dll": 12997120,
    "LiteRtWebGpuAccelerator.dll": 10115584,
    "webgpu_dawn.dll": 11906048,
    "StreamProxy.dll": 115712,
    "LiteRtTopKWebGpuSampler.dll": 9698816,
    "openvino.dll": 16485640,
    "dxcompiler.dll": 17951808,
    "openvino_intel_npu_compiler.dll": 100343560,
    "LiteRt.dll": 12177408,
    "libLiteRtWebGpuAccelerator.dll": 10115584,
    "tbbbind_2_5.dll": 209168,
    "libLiteRtTopKWebGpuSampler.dll": 9698816,
    "LiteRtLm.dll": 19565056,
    "LiteRtDispatch.dll": 208896,
    "GemmaModelConstraintProvider.dll": 12997120,
    "openvino_tensorflow_lite_frontend.dll": 1263368,
    "tbb12.dll": 337160,
    "tbbmalloc.dll": 119056,
    "libLiteRt.dll": 12177408,
    "openvino_intel_npu_vm_runtime.dll": 561928,
    "openvino_intel_npu_plugin.dll": 7635208,
    "openvino_intel_npu_compiler_loader.dll": 529672,
    "tbbmalloc_proxy.dll": 41744,
}
NATIVE_PREFIXES = ("litertlm", "litertdispatch", "openvino")


def _run_cmd(python: str, names: Sequence[str]) -> str:
    """The command file the desktop session runs: each side in turn, the candidate first;
    the runtime's stderr to each side's runtime.log, %TEMP% inside the run directory (the
    OpenVINO dispatch stages its weights bank there)."""
    lines = [
        "@echo off",
        'set "W=%~dp0"',
        'set "TEMP=%~dp0tmp"',
        'set "TMP=%~dp0tmp"',
        f'set "PY={python}"',
    ]
    # The exit code is kept in RC at once and compared with "0": a native crash exits with a
    # negative code, which `if errorlevel 1` does not see.
    for i, name in enumerate(names):
        lines += [
            f'mkdir "%W%out-{name}" 2>nul',
            f'"%PY%" -I "%W%runner.py" "%W%spec-{name}.json" > "%W%out-{name}\\runner.out" '
            f'2> "%W%out-{name}\\runtime.log"',
            'set "RC=%errorlevel%"',
            f'> "%W%out-{name}\\exit.txt" echo %RC%',
        ]
        if i == 0:
            lines.append('if not "%RC%"=="0" (> "%W%exit.txt" echo 1 & exit /b 1)')
    lines.append('> "%W%exit.txt" echo 0')
    return "\r\n".join(lines) + "\r\n"


def _pack_images(paths: Sequence[str], digests: Sequence[str], tar: Path) -> list[dict[str, str]]:
    """The pictures, by row, into one tar as `<row>.<suffix>`; what the runner reads."""
    listed = []
    with tarfile.open(tar, "w") as t:
        for i, (path, digest) in enumerate(zip(paths, digests, strict=True)):
            suffix = "".join(c for c in Path(path).suffix.lower() if c.isalnum() or c == ".")[:8]
            name = f"{i}{suffix}"
            t.add(path, arcname=name)
            listed.append({"file": name, "sha256": digest})
    return listed


def _side(
    name: str,
    local: Path,
    rows: int,
    work: Path,
    model: dict[str, Any],
    expected: Sequence[str],
    native: str,
    missing: dict[str, str] | None = None,
) -> SideRun:
    """One side's files, brought back into `local`, as a run or the reason it is not one.
    `missing` names each file that could not be fetched, and why; every one of them is in
    the failure, or, for a side that is otherwise whole, in its report (`not_fetched`)."""
    missing = dict(missing or {})
    not_fetched = "; ".join(f"{leaf}: {why}" for leaf, why in missing.items())
    exit_path = local / "exit.txt"
    if not exit_path.is_file():
        return SideRun(
            {},
            "it did not run: the command file recorded no exit for it (the candidate failed "
            "first, or the run stopped)" + (f"; not fetched: {not_fetched}" if missing else ""),
        )
    code_text = exit_path.read_text(encoding="utf-8", errors="replace").strip()
    report, failure = read_output(local, rows, work / f"{name}.npy")
    log_path = local / "runtime.log"
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    evidence = npu_evidence(log)
    report["device"] = {
        "npu": {**evidence, "expected_signatures": list(expected)},
        "not_fetched": missing,
    }
    if failure is None and code_text != "0":
        failure = f"the runner exited {code_text}"
    if failure is not None:
        out_path = local / "runner.out"
        said = (
            out_path.read_text(encoding="utf-8", errors="replace").strip()[-300:]
            if (out_path.is_file())
            else ""
        )
        tail = log.strip()[-600:]
        return SideRun(
            report,
            f"{failure} (exit {code_text})"
            + (f"; not fetched: {not_fetched}" if missing else "")
            + (f"; the runner printed: {said}" if said else "")
            + (f"; the runtime's last words: {tail}" if tail else ""),
        )
    ran = _mapping(report.get("device_run"))
    read = _mapping(ran.get("model")).get("sha256")
    if model.get("sha256") and read != model["sha256"]:
        return SideRun(
            report,
            f"the runner read a model of sha256 {read}, not the {model['sha256']} that was sent",
        )
    if "runtime.log" in missing:
        return SideRun(
            report,
            f"the runtime's log, which shows where each signature ran, could not be fetched: "
            f"{missing['runtime.log']}",
        )
    absent = [s for s in expected if s not in evidence["npu_signatures"]]
    if absent:
        return SideRun(
            report,
            f"the runtime's log does not show every signature of the run on the Intel NPU: "
            f"no NPU context initialised after the dispatch of {absent} (dispatch initialised "
            f"for {evidence['dispatch_signatures'] or 'none'}, on the NPU "
            f"{evidence['npu_signatures'] or 'none'}): the vectors are not shown to come from "
            "the NPU",
        )
    if problem := library_problem(_mapping(report.get("device_run")).get("libraries"), native):
        return SideRun(report, problem)
    return SideRun(report, None)


def library_problem(libraries: Any, native: str) -> str | None:
    """Why the libraries the runner listed do not show the run on the pinned native archive:
    `NATIVE_LIBRARIES` each loaded, and every library of the archive's file list
    (`NATIVE_FILES`) or named like LiteRT-LM, its dispatch or OpenVINO loaded from `native`,
    the archive's directory on the box. None when they do."""
    listed = [x for x in libraries if isinstance(x, dict)] if isinstance(libraries, list) else []
    home = ntpath.normcase(ntpath.normpath(native))
    names = {ntpath.basename(str(x.get("path", ""))).lower() for x in listed}
    archive = {n.lower() for n in NATIVE_FILES}
    lacking = [n for n in NATIVE_LIBRARIES if n not in names]
    if lacking:
        return (
            f"the runner did not list {', '.join(lacking)} among the libraries it loaded: the "
            "run is not shown on the pinned native archive"
        )
    stray = [
        str(x.get("path"))
        for x in listed
        if (
            (name := ntpath.basename(str(x.get("path", ""))).lower()) in archive
            or name.startswith(NATIVE_PREFIXES)
        )
        and ntpath.normcase(ntpath.dirname(ntpath.normpath(str(x.get("path"))))) != home
    ]
    if stray:
        return (
            f"the run loaded {', '.join(stray)} from outside the pinned native archive's "
            f"directory {native}"
        )
    return None


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


# ---------------------------------------------------------------------------
# convert: cut here, compile on the box, pack here
# ---------------------------------------------------------------------------

# Runs in envs.EXPORT. Ported from the measurements' make_encoder_tflite.py and
# safe_rmsnorm.py --inline.
_CUT_SCRIPT = r'''
"""Cut encoders out of an EmbeddingGemma 2 .litertlm for an Intel NPU compile.

argv[1]: JSON {source, parts: [{name, model_type, keep}], scale, work, answer}. For each
part: the TFLiteModel section of that model_type with its TFLiteWeights inline, only the
`keep` signatures and the decomposition subgraphs they reach; then every rms_norm
decomposition rewritten to scale x by `scale` before it is squared, and every rms_norm
composite in the signatures replaced by its rewritten decomposition. Writes
{"ok": true, "parts": {name: {path, bytes, sha256, signatures, io, rms_norm}}} or
{"ok": false, "cause", "reason"} to spec["answer"].
"""
import hashlib
import json
import pathlib
import sys
import traceback

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as s
from litert_lm_builder import litertlm_header_schema_py_generated as hs

PATTERN = ["MUL", "MEAN", "ADD", "RSQRT", "MUL", "MUL"]


class Refused(Exception):
    def __init__(self, cause, reason):
        super().__init__(reason)
        self.cause = cause


def text(value):
    return value.decode() if isinstance(value, bytes) else (value or "")


def sections(data):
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
        out.append({"type": o.DataType(), "items": items, "begin": o.BeginOffset(),
                    "end": o.EndOffset()})
    return out


def one(secs, dtype, model_type, required=True):
    found = [x for x in secs if x["type"] == dtype and x["items"].get("model_type") == model_type]
    if len(found) > 1 or (required and not found):
        raise Refused("input", f"the file has {len(found)} sections of type {dtype} {model_type}")
    return found[0] if found else None


def composites(sg):
    for op in sg.operators or []:
        if op.builtinOptions2Type == s.BuiltinOptions2.StableHLOCompositeOptions:
            yield op.builtinOptions2


def cut_model(m, weights, keep):
    sigs = {text(d.signatureKey): d for d in m.signatureDefs}
    missing = [k for k in keep if k not in sigs]
    if missing:
        raise Refused("input", f"no signature {missing} (the graph has {sorted(sigs)})")
    order = [sigs[k].subgraphIndex for k in keep]
    seen = set(order)
    i = 0
    while i < len(order):
        for opt in composites(m.subgraphs[order[i]]):
            if opt.decompositionSubgraphIndex not in seen:
                seen.add(opt.decompositionSubgraphIndex)
                order.append(opt.decompositionSubgraphIndex)
        i += 1
    index = {old: new for new, old in enumerate(order)}
    ext = {e.id: e for e in (m.externalBuffers or [])}
    groups = [text(g.name) for g in (m.externalBufferGroups or [])]
    inline = {}
    for old in order:
        for t in m.subgraphs[old].tensors or []:
            if not t.externalBuffer:
                continue
            e = ext.get(t.externalBuffer)
            if e is None or groups[e.group] != "tflite_weights":
                raise Refused("input", f"tensor {t.name!r} names a buffer outside tflite_weights")
            if e.offset + e.length > len(weights):
                raise Refused("input", f"tensor {t.name!r}'s range ends past the weights")
            key = (e.offset, e.length)
            if key not in inline:
                b = s.BufferT()
                b.data = np.frombuffer(weights, dtype=np.uint8, count=e.length,
                                       offset=e.offset).copy()
                m.buffers.append(b)
                inline[key] = len(m.buffers) - 1
            t.buffer = inline[key]
            t.externalBuffer = 0
    m.externalBuffers = None
    m.externalBufferGroups = None
    m.subgraphs = [m.subgraphs[old] for old in order]
    for sg in m.subgraphs:
        for opt in composites(sg):
            opt.decompositionSubgraphIndex = index[opt.decompositionSubgraphIndex]
    m.signatureDefs = [sigs[k] for k in keep]
    for d in m.signatureDefs:
        d.subgraphIndex = index[d.subgraphIndex]
    return m


def safe_rms_norm(m, scale):
    """Every rms_norm decomposition: x scaled by `scale` first; then every rms_norm
    composite in the signatures' subgraphs replaced by its decomposition."""
    names = {v: k for k, v in vars(s.BuiltinOperator).items() if not k.startswith("_")}

    def code(op):
        oc = m.operatorCodes[op.opcodeIndex]
        return names[max(oc.builtinCode, oc.deprecatedBuiltinCode)]

    mul_index = next(i for i, oc in enumerate(m.operatorCodes)
                     if max(oc.builtinCode, oc.deprecatedBuiltinCode) == s.BuiltinOperator.MUL)
    kb = s.BufferT()
    kb.data = np.frombuffer(np.float32(scale).tobytes(), dtype=np.uint8).copy()
    m.buffers.append(kb)
    k_buf = len(m.buffers) - 1
    done = skipped = 0
    for sg in m.subgraphs:
        name = text(sg.name)
        if "rms_norm" not in name:
            continue
        ops = sg.operators or []
        if [code(op) for op in ops] != PATTERN:
            skipped += 1
            continue
        x = int(sg.inputs[0])
        sq, _mean, _add, _rsqrt, mul_r, _mul_w = ops
        if list(sq.inputs) != [x, x] or int(mul_r.inputs[0]) != x:
            skipped += 1
            continue
        src = sg.tensors[x]
        kt = s.TensorT()
        kt.name, kt.type, kt.shape, kt.buffer = (f"{name}_safe_k".encode(), s.TensorType.FLOAT32,
                                                 np.array([], dtype=np.int32), k_buf)
        xs = s.TensorT()
        xs.name, xs.type, xs.buffer = f"{name}_scaled_x".encode(), s.TensorType.FLOAT32, 0
        xs.shape, xs.shapeSignature = src.shape, src.shapeSignature
        sg.tensors += [kt, xs]
        k_i, xs_i = len(sg.tensors) - 2, len(sg.tensors) - 1
        op = s.OperatorT()
        op.opcodeIndex = mul_index
        op.inputs = np.array([x, k_i], dtype=np.int32)
        op.outputs = np.array([xs_i], dtype=np.int32)
        op.builtinOptionsType = s.BuiltinOptions.MulOptions
        op.builtinOptions = s.MulOptionsT()
        sq.inputs = np.array([xs_i, xs_i], dtype=np.int32)
        mul_r.inputs = np.array([xs_i, int(mul_r.inputs[1])], dtype=np.int32)
        sg.operators = [op] + list(ops)
        done += 1
    decomposition = {i: sg for i, sg in enumerate(m.subgraphs) if "rms_norm" in text(sg.name)}
    inlined = 0
    for gi in {d.subgraphIndex for d in m.signatureDefs}:
        sg = m.subgraphs[gi]
        new_ops = []
        for op in sg.operators:
            opt = (op.builtinOptions2
                   if op.builtinOptions2Type == s.BuiltinOptions2.StableHLOCompositeOptions
                   else None)
            if opt is None or opt.decompositionSubgraphIndex not in decomposition:
                new_ops.append(op)
                continue
            d = decomposition[opt.decompositionSubgraphIndex]
            remap = {int(t): int(c) for t, c in zip(d.inputs, op.inputs)}
            remap.update({int(t): int(c) for t, c in zip(d.outputs, op.outputs)})
            for ti, t in enumerate(d.tensors):
                if ti in remap:
                    continue
                copy = s.TensorT()
                copy.name = (t.name or b"") + f"_inl{inlined}".encode()
                copy.type, copy.shape, copy.shapeSignature, copy.buffer = (
                    t.type, t.shape, t.shapeSignature, t.buffer)
                copy.quantization = t.quantization
                sg.tensors.append(copy)
                remap[ti] = len(sg.tensors) - 1
            for dop in d.operators:
                c = s.OperatorT()
                c.opcodeIndex = dop.opcodeIndex
                c.inputs = np.array([remap[int(v)] if int(v) >= 0 else -1 for v in dop.inputs],
                                    dtype=np.int32)
                c.outputs = np.array([remap[int(v)] for v in dop.outputs], dtype=np.int32)
                c.builtinOptionsType, c.builtinOptions = dop.builtinOptionsType, dop.builtinOptions
                new_ops.append(c)
            inlined += 1
        sg.operators = new_ops
    return {"rewritten": done, "skipped": skipped, "inlined": inlined, "scale": scale}


def io_of(data):
    m = s.Model.GetRootAs(bytearray(data), 0)
    io = {}
    for i in range(m.SignatureDefsLength()):
        d = m.SignatureDefs(i)
        sg = m.Subgraphs(d.SubgraphIndex())

        def spec(t):
            tensor = sg.Tensors(t.TensorIndex())
            shape = tensor.ShapeAsNumpy().tolist() if tensor.ShapeLength() else []
            return [t.Name().decode(), shape, int(tensor.Type())]

        io[d.SignatureKey().decode()] = {
            "inputs": sorted(spec(d.Inputs(j)) for j in range(d.InputsLength())),
            "outputs": sorted(spec(d.Outputs(j)) for j in range(d.OutputsLength())),
        }
    return io


def main(spec):
    data = open(spec["source"], "rb").read()
    secs = sections(data)
    T = hs.AnySectionDataType
    work = pathlib.Path(spec["work"])
    parts = {}
    for part in spec["parts"]:
        graph = one(secs, T.TFLiteModel, part["model_type"])
        weights = one(secs, T.TFLiteWeights, part["model_type"], required=False)
        wbytes = data[weights["begin"]:weights["end"]] if weights else b""
        m = s.ModelT.InitFromPackedBuf(bytearray(data[graph["begin"]:graph["end"]]), 0)
        m = cut_model(m, wbytes, part["keep"])
        rms = safe_rms_norm(m, spec["scale"])
        if rms["skipped"] or not rms["rewritten"] or rms["inlined"] != rms["rewritten"]:
            raise Refused("rms_norm", f"{part['name']}: the RMSNorm rewrite did not take every "
                          f"norm: {rms}")
        b = flatbuffers.Builder(1024 * 1024)
        b.Finish(m.Pack(b), file_identifier=b"TFL3")
        out = bytes(b.Output())
        path = work / f"{part['name']}.tflite"
        path.write_bytes(out)
        parts[part["name"]] = {"path": str(path), "bytes": len(out),
                               "sha256": hashlib.sha256(out).hexdigest(),
                               "signatures": list(part["keep"]), "io": io_of(out),
                               "rms_norm": rms, "weights_bytes": len(wbytes)}
    return {"ok": True, "parts": parts}


if __name__ == "__main__":
    spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        answer = main(spec)
    except Refused as exc:
        answer = {"ok": False, "cause": exc.cause, "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001 -- recorded in the answer
        tail = "".join(traceback.format_exc().splitlines(keepends=True)[-6:])
        answer = {"ok": False, "cause": "script", "reason": f"{type(exc).__name__}: {exc}\n{tail}"}
    pathlib.Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
    sys.exit(0 if answer["ok"] else 3)
'''

# Runs on the box in its own environment. Ported from the measurements' compile_intel.py.
_COMPILE_SCRIPT = r'''
"""AOT-compile cut encoders for an Intel NPU with ai_edge_litert.aot.aot_compile.

argv[1]: JSON {soc, options, parts: [{name, model, out_dir}], answer}. Writes
{"ok": true, "parts": {name: {path, bytes, sha256, wall_s, partitions, ops, io, dispatch,
stamp_hex, failed_backends}}, "versions"} or {"ok": false, "cause", "reason"}.
"""
import collections
import hashlib
import importlib.metadata
import json
import os
import pathlib
import sys
import time
import traceback

# Imported by `load_vendor`, inside the handler that writes the answer: an environment that
# cannot import them is this script's failure, cause "script", with an answer all the same.
s = aot_compile = intel = flexbuffers = None


def load_vendor():
    global s, aot_compile, intel, flexbuffers
    from ai_edge_litert import schema_py_generated as s
    from ai_edge_litert.aot import aot_compile
    from ai_edge_litert.aot.vendors.intel_openvino import target as intel
    from flatbuffers import flexbuffers


def describe(path):
    data = open(path, "rb").read()
    m = s.Model.GetRootAs(bytearray(data), 0)
    names = []
    for i in range(m.OperatorCodesLength()):
        oc = m.OperatorCodes(i)
        names.append(oc.CustomCode().decode() if oc.CustomCode()
                     else str(max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())))
    ops, io, dispatch = {}, {}, []
    for i in range(m.SignatureDefsLength()):
        d = m.SignatureDefs(i)
        key = d.SignatureKey().decode()
        sg = m.Subgraphs(d.SubgraphIndex())
        ops[key] = dict(collections.Counter(
            names[sg.Operators(j).OpcodeIndex()] for j in range(sg.OperatorsLength())))

        def spec(t):
            tensor = sg.Tensors(t.TensorIndex())
            shape = tensor.ShapeAsNumpy().tolist() if tensor.ShapeLength() else []
            return [t.Name().decode(), shape, int(tensor.Type())]

        io[key] = {"inputs": sorted(spec(d.Inputs(j)) for j in range(d.InputsLength())),
                   "outputs": sorted(spec(d.Outputs(j)) for j in range(d.OutputsLength()))}
        for j in range(sg.OperatorsLength()):
            op = sg.Operators(j)
            if names[op.OpcodeIndex()] == "DISPATCH_OP":
                raw = op.CustomOptionsAsNumpy().tobytes() if op.CustomOptionsLength() else b""
                opts = flexbuffers.Loads(raw) if raw else {}
                dispatch.append({"signature": key, **{k: opts.get(k) for k in (
                    "name", "bytecode_offset", "bytecode_size")}})
    stamp = None
    for i in range(m.MetadataLength()):
        md = m.Metadata(i)
        if md.Name().decode() == "LiteRtStamp":
            buf = m.Buffers(md.Buffer())
            stamp = buf.DataAsNumpy().tobytes() if buf.DataLength() else b""
    return {"ops": ops, "io": io, "dispatch": dispatch,
            "stamp_hex": stamp.hex() if stamp is not None else None,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def compile_part(part, soc, options):
    os.makedirs(part["out_dir"], exist_ok=True)
    started = time.time()
    try:
        res = aot_compile.aot_compile(part["model"], output_dir=part["out_dir"],
                                      target=intel.Target(intel.SocModel(soc)), keep_going=False,
                                      **options)
    except Exception as exc:  # aot_compile's own refusal: the compiler's, cause "compile"
        tail = "".join(traceback.format_exc().splitlines(keepends=True)[-6:])
        return {"error": f"aot_compile raised {type(exc).__name__}: {exc}\n{tail}",
                "wall_s": round(time.time() - started, 1)}
    wall = round(time.time() - started, 1)
    out = []
    for backend, model in res.models_with_backend:
        path = None if model.in_memory else str(model.path)
        stats = getattr(model, "partition_stats", None)
        out.append({"backend": str(backend.id() if hasattr(backend, "id") else backend),
                    "path": path,
                    "partitions": [[x.subgraph_index, x.num_ops_offloaded, x.num_total_ops,
                                    x.num_partitions_offloaded]
                                   for x in (stats.subgraph_stats if stats else [])]})
    written = [o for o in out if o["path"] and os.path.exists(o["path"])]
    if len(written) != 1:
        return {"error": f"aot_compile wrote {len(written)} files: {out}",
                "failed_backends": [str(f) for f in res.failed_backends], "wall_s": wall}
    got = written[0]
    return {"path": got["path"], "wall_s": wall, "partitions": got["partitions"],
            "failed_backends": [str(f) for f in res.failed_backends], **describe(got["path"])}


def pins_problem(pins):
    """Why the environment is not the pinned one -- a distribution of another version, an
    NPU compiler DLL of another sha256 -- or None. Also returns what was found."""
    found = {"versions": {}, "dlls": {}}
    wrong = []
    for dist, want in pins["versions"].items():
        try:
            got = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            got = None
        found["versions"][dist] = got
        if got != want:
            wrong.append(f"{dist} {got}, not {want}")
    import ai_edge_litert_sdk_intel

    sdk = ai_edge_litert_sdk_intel.get_sdk_path()
    for name, want in pins["dlls"].items():
        path = pathlib.Path(sdk) / name if sdk else None
        got = (hashlib.sha256(path.read_bytes()).hexdigest()
               if path is not None and path.is_file() else None)
        found["dlls"][name] = {"path": str(path) if path else None, "sha256": got}
        if got != want:
            wrong.append(f"{name} sha256 {got}, not {want}")
    return ("; ".join(wrong) or None), found


def main(spec):
    load_vendor()
    problem, found = pins_problem(spec["pins"])
    if problem is not None:
        return {"ok": False, "cause": "run",
                "reason": f"the compile environment is not the pinned one: {problem}"}
    parts = {}
    for part in spec["parts"]:
        got = compile_part(part, spec["soc"], spec["options"])
        if "error" in got:
            return {"ok": False, "cause": "compile", "reason": f"{part['name']}: {got['error']}"}
        parts[part["name"]] = got
    return {"ok": True, "parts": parts, "versions": found["versions"], "dlls": found["dlls"]}


if __name__ == "__main__":
    # The answer goes beside the spec unless the spec names another place: an unreadable
    # spec is answered too.
    answer_path = pathlib.Path(sys.argv[1]).with_name("compile_answer.json")
    try:
        spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
        answer_path = pathlib.Path(spec["answer"])
        answer = main(spec)
    except Exception as exc:  # noqa: BLE001 -- this script's own error, not the compiler's
        tail = "".join(traceback.format_exc().splitlines(keepends=True)[-8:])
        answer = {"ok": False, "cause": "script", "reason": f"{type(exc).__name__}: {exc}\n{tail}"}
    answer_path.write_text(json.dumps(answer), encoding="utf-8")
    sys.exit(0 if answer["ok"] else 3)
'''

# Runs in envs.EXPORT. Ported from the measurements' repack_npu.py and pack_npu_440m.py.
_PACK_SCRIPT = r'''
"""Pack compiled encoders with a .litertlm's other sections, and read the result back.

argv[1]: JSON {base, text, vision (or null), out, answer}. Without vision: the base's
metadata, tokenizer and embedder graph, the compiled text encoder, the embedder's weights
(Google's Qualcomm section order). With vision: metadata, tokenizer, embedder, text encoder,
vision encoder, vision adapter, end_of_vision, then the embedder's and the vision adapter's
weights (Google's Intel PTL text-vision file's order). Every section is compared with its
source after packing.
"""
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import traceback

from litert_lm_builder import litertlm_builder as lb
from litert_lm_builder import litertlm_header_schema_py_generated as hs


class Refused(Exception):
    def __init__(self, cause, reason):
        super().__init__(reason)
        self.cause = cause


def sections(data):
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
        out.append({"type": o.DataType(), "items": items,
                    "bytes": data[o.BeginOffset():o.EndOffset()]})
    return out


def pick(secs, dtype, model_type=None):
    found = [x for x in secs
             if x["type"] == dtype
             and (model_type is None or x["items"].get("model_type") == model_type)]
    if len(found) != 1:
        raise Refused("input", f"the base has {len(found)} sections of type {dtype} {model_type}")
    if set(found[0]["items"]) - {"model_type"}:
        raise Refused("input", f"section items {found[0]['items']} would be lost")
    return found[0]["bytes"]


def main(spec):
    T, M = hs.AnySectionDataType, lb.TfLiteModelType
    base = sections(open(spec["base"], "rb").read())
    text = open(spec["text"], "rb").read()
    vision = open(spec["vision"], "rb").read() if spec.get("vision") else None
    meta = pick(base, T.EmbeddingMetadataProto)
    tok = pick(base, T.SP_Tokenizer)
    emb = pick(base, T.TFLiteModel, "tf_lite_embedder")
    embw = pick(base, T.TFLiteWeights, "tf_lite_embedder")
    with tempfile.TemporaryDirectory(dir=os.path.dirname(spec["out"])) as d:
        def put(name, blob):
            p = os.path.join(d, name)
            with open(p, "wb") as f:
                f.write(blob)
            return p

        b = lb.LitertLmFileBuilder()
        b.add_embedding_metadata(put("meta.pb", meta))
        b.add_sentencepiece_tokenizer(put("tok.spm", tok))
        b.add_tflite_model(put("emb.tflite", emb), M.EMBEDDER)
        b.add_tflite_model(spec["text"], M.TEXT_ENCODER)
        want = [meta, tok, emb, text]
        if vision is None:
            b.add_tflite_weights(put("emb.weights", embw), M.EMBEDDER)
            want += [embw]
        else:
            adp = pick(base, T.TFLiteModel, "tf_lite_vision_adapter")
            eov = pick(base, T.TFLiteModel, "tf_lite_end_of_vision")
            adpw = pick(base, T.TFLiteWeights, "tf_lite_vision_adapter")
            b.add_tflite_model(spec["vision"], M.VISION_ENCODER)
            b.add_tflite_model(put("adp.tflite", adp), M.VISION_ADAPTER)
            b.add_tflite_model(put("eov.tflite", eov), M.END_OF_VISION)
            b.add_tflite_weights(put("emb.weights", embw), M.EMBEDDER)
            b.add_tflite_weights(put("adp.weights", adpw), M.VISION_ADAPTER)
            want += [vision, adp, eov, embw, adpw]
        with open(spec["out"], "wb") as f:
            b.build(f)
    back = open(spec["out"], "rb").read()
    got = [x["bytes"] for x in sections(back)]
    if got != want:
        raise Refused("readback", "the packed file does not read back section by section")
    return {"ok": True, "packed": spec["out"], "bytes": len(back),
            "sha256": hashlib.sha256(back).hexdigest(), "sections": len(got)}


if __name__ == "__main__":
    spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        answer = main(spec)
    except Refused as exc:
        answer = {"ok": False, "cause": exc.cause, "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001 -- recorded in the answer
        tail = "".join(traceback.format_exc().splitlines(keepends=True)[-6:])
        answer = {"ok": False, "cause": "script", "reason": f"{type(exc).__name__}: {exc}\n{tail}"}
    pathlib.Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
    sys.exit(0 if answer["ok"] else 3)
'''


def run_local_script(
    env: envs.StageEnv, source: str, name: str, spec: dict[str, Any], work: Path, timeout: int
) -> dict[str, Any]:
    """One of the scripts above in `env`; its answer when ok, else EmbeddingNpuError."""
    script, spec_path, answer = work / f"{name}.py", work / f"{name}.json", work / f"{name}.out"
    script.write_text(source, encoding="utf-8")
    spec_path.write_text(json.dumps({**spec, "answer": str(answer)}), encoding="utf-8")
    try:
        proc = env.run(["python", str(script), str(spec_path)], timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise EmbeddingNpuError("run", f"the {name} did not finish within {timeout}s") from exc
    except OSError as exc:
        raise EmbeddingNpuError("run", f"the {name} could not be started: {exc}") from exc
    return _answer(answer, proc.returncode, proc.stderr, name)


def _answer(answer: Path, returncode: int, stderr: str | None, name: str) -> dict[str, Any]:
    said = (stderr or "").strip()[-400:] or "no stderr"
    if not answer.is_file():
        reading = read_returncode(returncode)
        raise EmbeddingNpuError("run", f"the {name} {reading.describe('the script')}: {said}")
    try:
        got = json.loads(answer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EmbeddingNpuError("run", f"the {name}'s answer could not be read: {exc}") from exc
    if not isinstance(got, dict):
        raise EmbeddingNpuError("run", f"the {name}'s answer is not an object")
    if not got.get("ok"):
        raise EmbeddingNpuError(str(got.get("cause", "run")), str(got.get("reason", got)))
    if returncode != 0:
        raise EmbeddingNpuError("run", f"the {name} answered ok but exited {returncode}: {said}")
    return got


def check_compiled(
    name: str, compiled: dict[str, Any], cut: dict[str, Any], soc: str
) -> dict[str, Any]:
    """The compiled part against what it must be; EmbeddingNpuError naming the first thing it
    is not. Returns the facts the report records."""
    signatures = cut["signatures"]
    ops = compiled.get("ops") or {}
    whole = {k for k, v in ops.items() if v == {"DISPATCH_OP": 1}}
    if whole != set(signatures) or set(ops) != set(signatures):
        raise EmbeddingNpuError(
            "partitioned", f"{name}: not every signature compiled to one DISPATCH_OP: {ops}"
        )
    raw = bytes.fromhex(compiled.get("stamp_hex") or "")
    if len(raw) != STAMP_BYTES:
        raise EmbeddingNpuError("stamp", f"{name}: the LiteRtStamp is {len(raw)} bytes, not 250")
    half = STAMP_BYTES // 2
    stamp = (
        raw[:half].rstrip(b"\0").decode("ascii", "replace"),
        raw[half:].rstrip(b"\0").decode("ascii", "replace"),
    )
    if stamp != (STAMP_MAKER, soc):
        raise EmbeddingNpuError(
            "stamp",
            f"{name}: the compiled encoder is stamped {stamp}, not ({STAMP_MAKER!r}, {soc!r})",
        )
    for key in signatures:
        if (compiled.get("io") or {}).get(key) != cut["io"].get(key):
            raise EmbeddingNpuError(
                "signature",
                f"{name}: {key}'s inputs and outputs changed in the compile: "
                f"{cut['io'].get(key)} -> {(compiled.get('io') or {}).get(key)}",
            )
    functions = [d.get("name") for d in compiled.get("dispatch") or []]
    return {
        "stamp": list(stamp),
        "ops_per_signature": ops,
        "dispatch_functions": functions,
        "signatures": {k: cut["io"][k] for k in signatures},
    }


def partition_summary(stats: Any, signatures: int) -> dict[str, Any]:
    """aot_compile's partition statistics, [subgraph, ops taken, ops, partitions] per
    subgraph, as the report keeps them: the signatures' subgraphs (the cut puts them first)
    in full, the decomposition subgraphs the compile also took counted."""
    rows = (
        [r for r in stats if isinstance(r, list) and len(r) == 4] if isinstance(stats, list) else []
    )
    return {
        "signature_subgraphs": rows[:signatures],
        "other_subgraphs": len(rows) - min(len(rows), signatures),
        "every_subgraph_whole": bool(rows) and all(r[1] == r[2] and r[3] == 1 for r in rows),
    }


def _setup_cmd(python: str, wheel: str, sdk: str) -> str:
    return (
        "\r\n".join(
            [
                "@echo off",
                'set "W=%~dp0"',
                'set "TEMP=%~dp0tmp"',
                'set "TMP=%~dp0tmp"',
                "set PIP_NO_CACHE_DIR=1",
                "set PIP_DISABLE_PIP_VERSION_CHECK=1",
                f'"{python}" -m venv "%W%env" > "%W%setup.log" 2>&1',
                'if errorlevel 1 (echo 11 > "%W%setup_exit.txt" & exit /b 11)',
                f'"%W%env\\Scripts\\python.exe" -m pip install --no-input "%W%{wheel}" "%W%{sdk}" '
                '-c "%W%constraints.txt" >> "%W%setup.log" 2>&1',
                'echo %errorlevel% > "%W%setup_exit.txt"',
            ]
        )
        + "\r\n"
    )


def _compile_cmd() -> str:
    return (
        "\r\n".join(
            [
                "@echo off",
                'set "W=%~dp0"',
                'set "TEMP=%~dp0tmp"',
                'set "TMP=%~dp0tmp"',
                '"%W%env\\Scripts\\python.exe" -I "%W%compile.py" "%W%compile.json" '
                '> "%W%compile.log" 2>&1',
                'echo %errorlevel% > "%W%compile_exit.txt"',
            ]
        )
        + "\r\n"
    )


def compile_for_intel(
    target: SshTarget,
    export_env: envs.StageEnv,
    source: Path,
    soc: str,
    output: Path,
    *,
    vision: bool = False,
    psexec: str | None = None,
    events: EventStream | None = None,
    timeout: int = INTEL_TIMEOUT_S,
    box_factory: BoxFactory | None = None,
) -> NpuResult:
    """`source`'s text encoder (and, with `vision`, its vision encoder) compiled for `soc` on
    the box, packed with `source`'s other sections at `output`.

    `source` is the int8 graft (text only), or with `vision` the CPU text-vision file
    `convert` wrote. Its working directory is a temporary one beside `output`. Raises
    EmbeddingNpuError: cause `device` for a box that cannot compile, `run` for a failure of
    ssh or a step, anything else for what the compiled file lacked.
    """
    if soc not in INTEL_SOCS:
        raise EmbeddingNpuError("input", f"{soc}: one of {', '.join(INTEL_SOCS)}")
    if output.exists() or output.is_symlink():
        raise EmbeddingNpuError("input", f"{output} already exists; nothing is written over a file")
    output.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        {"name": "text_encoder", "model_type": "tf_lite_text_encoder", "keep": list(NPU_SIGNATURES)}
    ]
    if vision:
        parts.append(
            {
                "name": "vision_encoder",
                "model_type": "tf_lite_vision_encoder",
                "keep": list(VISION_SIGNATURES),
            }
        )
    with tempfile.TemporaryDirectory(prefix=".litetune-intel-", dir=output.parent) as tmp:
        work = Path(tmp)
        if events:
            events.note(f"npu {soc}: cutting {', '.join(str(p['name']) for p in parts)} here")
        cut = run_local_script(
            export_env,
            _CUT_SCRIPT,
            "cut",
            {"source": str(source), "parts": parts, "scale": RMS_NORM_SCALE, "work": str(work)},
            work,
            timeout,
        )["parts"]
        compiled, box_report = _compile_on_box(
            target, psexec, cut, soc, work, timeout, events, box_factory
        )
        facts = {name: check_compiled(name, compiled[name], cut[name], soc) for name in cut}
        if events:
            events.note(f"npu {soc}: packing here")
        packed = run_local_script(
            export_env,
            _PACK_SCRIPT,
            "pack",
            {
                "base": str(source),
                "text": compiled["text_encoder"]["local"],
                "vision": compiled["vision_encoder"]["local"] if vision else None,
                "out": str(work / "packed.litertlm"),
            },
            work,
            timeout,
        )
        Path(packed["packed"]).replace(output)
    text = compiled["text_encoder"]
    report: dict[str, Any] = {
        "vendor": VENDOR,
        "signatures": facts["text_encoder"]["signatures"],
        "ops_per_signature": facts["text_encoder"]["ops_per_signature"],
        "partitions": partition_summary(text.get("partitions"), len(NPU_SIGNATURES)),
        "stamp": facts["text_encoder"]["stamp"],
        "compiler": {**box_report.pop("versions"), "options": COMPILE_OPTIONS},
        "rms_norm": cut["text_encoder"]["rms_norm"],
        "cut_encoder": {k: cut["text_encoder"][k] for k in ("bytes", "sha256", "weights_bytes")},
        "box": box_report,
    }
    if vision:
        v = compiled["vision_encoder"]
        report["vision_encoder"] = {
            "bytes": v["bytes"],
            "sha256": v["sha256"],
            "compile_s": v.get("wall_s"),
            "partitions": partition_summary(v.get("partitions"), len(VISION_SIGNATURES)),
            "rms_norm": cut["vision_encoder"]["rms_norm"],
            **{k: facts["vision_encoder"][k] for k in ("stamp", "ops_per_signature", "signatures")},
        }
    return NpuResult(
        soc=soc,
        output=output,
        bytes=int(packed["bytes"]),
        sha256=str(packed["sha256"]),
        compile_s=float(text.get("wall_s") or 0.0),
        encoder_bytes=int(text["bytes"]),
        encoder_sha256=str(text["sha256"]),
        report=report,
    )


def _compile_on_box(
    target: SshTarget,
    psexec: str | None,
    cut: dict[str, Any],
    soc: str,
    work: Path,
    timeout: int,
    events: EventStream | None,
    box_factory: BoxFactory | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The cut parts compiled on the box and brought back into `work`; each part's answer
    with `local`, its path here, and what the box was and took."""
    try:
        box = (box_factory or _default_box)(target, psexec)
        facts = box.probe()
    except BoxError as exc:
        raise EmbeddingNpuError("run", f"the box could not be reached: {exc}") from None
    report: dict[str, Any] = {"target": target.text, **facts.as_dict()}
    problem = box.python_problem(facts, COMPILE_MIN_PYTHON)
    if problem is None and facts.python_version is not None:
        if facts.python_version[:2] not in COMPILER_WHEELS:
            problem = (
                f"{target.host}'s Python {'.'.join(map(str, facts.python_version))} has no "
                f"ai-edge-litert 2.3.0 Windows wheel litetune pins "
                f"({', '.join('.'.join(map(str, v)) for v in COMPILER_WHEELS)})"
            )
    if problem is not None:
        raise EmbeddingNpuError("device", problem)
    assert facts.python is not None and facts.python_version is not None
    wheel = COMPILER_WHEELS[facts.python_version[:2]]
    try:
        try:
            box.make_work()
            report["work"] = box.work
            if events:
                events.note(f"npu {soc}: preparing the compile environment on {target.host}")
            for pinned in (wheel, INTEL_SDK):
                box.fetch(
                    pinned.url,
                    pinned.sha256,
                    box.remote(pinned.name),
                    transfer_timeout(pinned.bytes),
                )
            stage = work / "box"
            stage.mkdir()
            files = {
                "constraints.txt": "\n".join(COMPILE_CONSTRAINTS) + "\n",
                "setup.cmd": _setup_cmd(facts.python, wheel.name, INTEL_SDK.name),
                "compile.py": _COMPILE_SCRIPT,
                "compile.cmd": _compile_cmd(),
                "compile.json": json.dumps(
                    {
                        "soc": soc,
                        "options": COMPILE_OPTIONS,
                        "pins": {"versions": COMPILE_VERSIONS, "dlls": NPU_COMPILER_DLLS},
                        "parts": [
                            {
                                "name": n,
                                "model": box.remote(f"{n}.tflite"),
                                "out_dir": box.remote(f"out-{n}"),
                            }
                            for n in cut
                        ],
                        "answer": box.remote("compile_answer.json"),
                    }
                ),
            }
            for leaf, content in files.items():
                (stage / leaf).write_text(content, encoding="utf-8")
                box.put(stage / leaf, box.remote(leaf), COMMAND_PUT_S)
            for name, part in cut.items():
                path = Path(part["path"])
                if events:
                    events.note(f"npu {soc}: copying the cut {name} ({part['bytes']:,} bytes)")
                box.put(path, box.remote(f"{name}.tflite"), transfer_timeout(part["bytes"]))
            code = box.run_plain(box.remote("setup.cmd"), timeout, "the compile environment")
            setup_code = _int(box.read_text(box.remote("setup_exit.txt")))
            if code != 0 or setup_code != 0:
                log = (box.read_text(box.remote("setup.log")) or "").strip()[-800:]
                raise EmbeddingNpuError(
                    "run",
                    f"the compile environment did not install on the box (exit "
                    f"{setup_code}): {log}",
                )
            if events:
                events.note(f"npu {soc}: compiling on {target.host}")
            started = time.monotonic()
            box.run_plain(box.remote("compile.cmd"), timeout, "the compile")
            report["compile_wall_s"] = round(time.monotonic() - started, 1)
            answer_local = stage / "compile_answer.json"
            try:
                box.get(box.remote("compile_answer.json"), answer_local, COMMAND_PUT_S)
            except BoxError:
                log = (box.read_text(box.remote("compile.log")) or "").strip()[-800:]
                raise EmbeddingNpuError("run", f"the compile wrote no answer: {log}") from None
            got = json.loads(answer_local.read_text(encoding="utf-8"))
            if not isinstance(got, dict) or not got.get("ok"):
                cause = str(got.get("cause", "compile")) if isinstance(got, dict) else "run"
                reason = got.get("reason") if isinstance(got, dict) else got
                raise EmbeddingNpuError(cause, f"the compile on the box refused: {reason}")
            parts = got["parts"]
            for name in cut:
                local = work / f"{name}_compiled.tflite"
                if events:
                    events.note(
                        f"npu {soc}: bringing back the compiled {name} "
                        f"({parts[name]['bytes']:,} bytes)"
                    )
                box.get(parts[name]["path"], local, transfer_timeout(parts[name]["bytes"]))
                found = _sha256(local)
                if found != parts[name]["sha256"]:
                    raise EmbeddingNpuError(
                        "run",
                        f"the compiled {name} arrived as sha256 {found}, not the box's "
                        f"{parts[name]['sha256']}",
                    )
                parts[name]["local"] = str(local)
            report["versions"] = got.get("versions") or {}
            report["npu_compiler_dlls"] = got.get("dlls") or {}
            return parts, report
        except BoxError as exc:
            raise EmbeddingNpuError("run", f"on {target.host}: {exc}") from None
    finally:
        left = box.remove_work()
        report["timings_s"] = dict(box.timings)
        report["work_removed"] = left is None
        if left is not None:
            logger.warning("%s", left)
            report["work_left"] = left


def _int(text: str | None) -> int | None:
    try:
        return int((text or "").strip())
    except ValueError:
        return None
