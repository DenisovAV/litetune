"""EmbeddingGemma 2 on an Intel NPU (Panther Lake, Lunar Lake): `convert litertlm --npu PTL|LNL` and
`verify --backend npu`, both on the Windows x86-64 machine litetune runs on.

Every step here is one the hand-made measurements took (MEASUREMENTS.md, "The same fine-tune
on Intel Panther Lake and Lunar Lake"; measurements/2026-11-01-eg2-lunar-lake and
2026-11-05-eg2-image-intel in the project tree), ported with one change: the measured runs
started the runner through PsExec in the desktop session, and verify starts it here as a
local child process of litetune's:

**convert** (`compile_for_intel`):
  1. in `envs.EMBED_EXPORT`: the int8 graft's text encoder cut out with its weights inline and
     only `NPU_SIGNATURES` (as for Qualcomm), and every `odml.rms_norm` composite of its
     signatures replaced by its decomposition with x scaled by 1/16 before it is squared,
     `RMS_NORM_SCALE` -- the square of the int8 graft overflowed float16 inside OpenVINO's
     TFLite frontend (up to 1.6e6), which the NPU computes in; the frontend translates the
     composite itself, so the decomposition must be inlined to be seen. For a checkpoint tuned
     on images and compiled for LNL, the vision encoder the same way (`VISION_SIGNATURES`,
     the CPU file's order: LiteRT-LM 0.18.0 refused every picture with `vision_70` first);
  2. in `envs.NPU_INTEL` (ai-edge-litert 2.3.0, ai-edge-litert-sdk-intel 2.3.0 from its sdist
     by sha256, OpenVINO 2026.3.1 and the rest of the measured compile environment by version):
     the installed versions compared with `COMPILE_VERSIONS` and the two NPU compiler DLLs the
     SDK's build downloads with `NPU_COMPILER_DLLS` before anything compiles; a mismatch
     compiles nothing. Then LiteRT's `aot_compile` for the SoC with weight sharing and
     `NPUW_ONLINE_PIPELINE=NONE` (`COMPILE_OPTIONS`) -- without the latter NPUW split each
     signature into ~30 compiled pieces, the file 911.9 MB and 20.6 ms per text on PTL
     against 635.2 MB and 12.3 ms;
  3. the compiled file read in `envs.NPU_INTEL` (the compile script's `describe`) and checked
     in litetune's own process (`check_compiled`): every signature one DISPATCH_OP, the stamp
     `IntelOpenVINO`/<SoC>, every signature's inputs and outputs as cut; then, in
     `envs.EMBED_EXPORT`, the compiled encoder packed with the graft's metadata, tokenizer and
     embedder (Google's Qualcomm section order, as `embedding_npu`) and read back. An image
     checkpoint's PTL file is then Google's `embeddinggemma-2-text-vision-440m_Intel_PTL.litertlm`
     with its text encoder replaced (`embedding_vision.splice_npu`); Google publishes no LNL
     text-vision file, so an LNL file packs both compiled encoders with the CPU text-vision
     file's other sections.

The compile needs no NPU of its own; litetune runs the compile on Windows x86-64 only, the
setup it was measured on.

**verify** (`run_sides`): flutter_edge_ai's Windows native archive (`NATIVE`) is downloaded
into litetune's cache once, held to its sha256, and each of its files to its own
(`NATIVE_FILES`); `device_runner`'s runner then embeds every input in a process of its own,
started with the Python running litetune as a guarded stage (`envs._run_guarded`: on Windows
in a job object, so whatever ends litetune ends it too), one side after another, and writes
the vectors as
`embedding_verify`'s engine scripts write them. Google's Intel file for the SoC
(`GOOGLE_INTEL_FILES`) is the base for `--with-base`. litetune started from an ssh
session ran every signature on the NPU on a Panther Lake and a Lunar Lake laptop (MEASUREMENTS.md,
"`convert litertlm --npu` and `verify --backend npu` with no device flags").

The machine's NPU generation is read from the PCI device id of its compute accelerator
(`NPU_PCI_IDS`): an Intel NPU file runs on the generation it was compiled for only (Google's
PTL file on LNL: "Encountered unresolved custom op: DISPATCH_OP").
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import logging
import ntpath
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from litetune import envs
from litetune.device_runner import RUNNER_SCRIPT, npu_evidence, read_output
from litetune.embedding_convert import GOOGLE_REPO
from litetune.embedding_npu import NPU_SIGNATURES, EmbeddingNpuError, NpuResult
from litetune.events import EventStream
from litetune.exits import read_returncode

logger = logging.getLogger(__name__)

VENDOR = "Intel"
INTEL_SOCS: tuple[str, ...] = ("PTL", "LNL")
# The PCI device id of each generation's NPU: Linux's ivpu driver
# (drivers/accel/ivpu/ivpu_drv.h, PCI_DEVICE_ID_PTL 0xb03e, PCI_DEVICE_ID_LNL 0x643e). The
# Panther Lake laptop measured on (Core Ultra X7 358H) lists its NPU as PCI\VEN_8086&DEV_B03E.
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
# An allowance for one SoC's compile, not a measurement: the compiles took 114-148 s on the
# laptops measured.
INTEL_TIMEOUT_S = 3600
# Seconds a download may take per MB, and at least: an allowance, not a measurement.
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
# What the compile environment must hold before it compiles, checked by the compile itself
# (`_COMPILE_SCRIPT`'s `pins_problem`): `envs.NPU_INTEL`'s pins, and the sha256 of the two NPU
# compiler DLLs the SDK's setup.py extracts from OpenVINO 2026.3.1's Windows archive
# (`runtime/bin/intel64/Release/`, hashed from that archive 2026-11-12) into its `data`
# directory.
COMPILE_VERSIONS: dict[str, str] = {
    name: version for name, _, version in (r.partition("==") for r in envs.NPU_INTEL.requirements)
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


def soc_of(pci_ids: Sequence[str]) -> str | None:
    found = {NPU_PCI_IDS[i] for i in pci_ids if i in NPU_PCI_IDS}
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


def host_problem(system: str | None = None, machine: str | None = None) -> str | None:
    """Why this machine cannot compile or run an Intel NPU file, or None: both happen on
    Windows x86-64 only (the AOT compiler and the native archive are Windows x86-64 builds)."""
    system = system if system is not None else sys.platform
    machine = (machine if machine is not None else platform.machine()).lower()
    if system == "win32" and machine in ("amd64", "x86_64"):
        return None
    return (
        f"an Intel NPU file is compiled on a Windows x86-64 machine and run on one with that "
        f"NPU (this is {system} {machine}): run litetune there"
    )


# ---------------------------------------------------------------------------
# The machine's NPU
# ---------------------------------------------------------------------------

Run = Callable[..., "subprocess.CompletedProcess[str]"]
# How `read_npu` asks PowerShell, when given nothing else; tests replace it.
process: Run = subprocess.run
# How `run_sides` starts the runner, when given nothing else: (argv, timeout, variables set
# over the host's environment), the output captured. Guarded as `StageEnv.run` guards a
# stage (`envs._run_guarded`; on Windows a job object): Ctrl-Break, a closed console or
# litetune's own end take the runner with it. Tests replace it.
Start = Callable[
    [Sequence[str], float, Mapping[str, str] | None], "subprocess.CompletedProcess[str]"
]
start_runner: Start = envs._run_guarded

# PnP's present compute accelerators of Intel's PCI vendor id (8086): one line per device, its
# PCI device id and its name. Measured on the Panther Lake laptop on 2026-12-04 (without the
# VEN_8086 part, which was added after): the ComputeAccelerator class exits 0 and prints
# `B03E<tab>Intel(R) NPU`; a class with no device exits 0 and prints nothing; an unknown
# cmdlet exits 3 with the error on stderr. The earlier `-ErrorAction SilentlyContinue` form
# exited 1 with an empty stderr when no device matched, so "no NPU" read as PowerShell
# failing.
_NPU_QUERY = (
    "try { $d = @(Get-PnpDevice -PresentOnly -Class ComputeAccelerator -ErrorAction Stop) } "
    "catch { if ($_.FullyQualifiedErrorId -like 'CmdletizationQuery_NotFound*') { exit 0 }; "
    "[Console]::Error.WriteLine($_.ToString()); exit 3 }; "
    "$d | ForEach-Object { if ($_.InstanceId -match 'VEN_8086&DEV_([0-9A-Fa-f]{4})') "
    '{ $Matches[1].ToUpper() + "`t" + $_.FriendlyName } }'
)
PROBE_TIMEOUT_S = 60


@dataclass(frozen=True)
class NpuFacts:
    """The machine's compute accelerators as PnP lists them."""

    pci_ids: tuple[str, ...]
    names: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"npu_pci_ids": list(self.pci_ids), "npu_names": list(self.names)}


class NpuProbeError(Exception):
    pass


def read_npu(run: Run | None = None) -> NpuFacts:
    """This machine's compute accelerators, through Windows PowerShell's Get-PnpDevice. Raises
    NpuProbeError with what PowerShell said when it could not be asked."""
    try:
        proc = (run or process)(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _NPU_QUERY],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=PROBE_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise NpuProbeError(f"PowerShell could not list the compute accelerators: {exc}") from exc
    if proc.returncode != 0:
        said = (proc.stderr or proc.stdout or "").strip()[-400:]
        raise NpuProbeError(f"PowerShell exited {proc.returncode} listing them: {said}")
    ids, names = [], []
    for line in (proc.stdout or "").splitlines():
        pci, sep, name = line.strip().partition("\t")
        if sep and len(pci) == 4:
            ids.append(pci.upper())
            names.append(name.strip())
    return NpuFacts(tuple(ids), tuple(names))


def npu_problem(facts: NpuFacts, soc: str) -> str | None:
    """Why this machine's NPU cannot run a file compiled for `soc`, or None."""
    found = soc_of(facts.pci_ids)
    known = sorted({NPU_PCI_IDS[i] for i in facts.pci_ids if i in NPU_PCI_IDS})
    if len(known) > 1:
        return (
            f"this machine lists Intel NPUs of {len(known)} generations ({', '.join(known)}; "
            f"PCI ids {', '.join(facts.pci_ids)}), and litetune cannot tell which one runs the file"
        )
    if found is None:
        listed = ", ".join(facts.pci_ids) or "none"
        return (
            f"this machine has no Intel NPU litetune knows (compute accelerator PCI ids: "
            f"{listed}; known: {', '.join(f'{k} {v}' for k, v in NPU_PCI_IDS.items())})"
        )
    if found != soc:
        return (
            f"the file is compiled for {soc}, and this machine's NPU is {found} (PCI id "
            f"{', '.join(facts.pci_ids)}): an Intel NPU file runs on the generation it was "
            "compiled for only"
        )
    return None


# ---------------------------------------------------------------------------
# The pinned native archive, in litetune's cache
# ---------------------------------------------------------------------------

# The pinned archive's files (`NATIVE`), all at its top level, with their sizes and sha256:
# read from the archive of that sha256 on 2026-12-04. A library of one of these names loaded
# from anywhere but the cache's copy of the archive, or with other bytes, fails the run.
NATIVE_FILES: dict[str, tuple[int, str]] = {
    "GemmaModelConstraintProvider.dll": (
        12997120,
        "373d666c3afb9541763b49b193e867c997b53844763d3fb51cddf1b884661f1a",
    ),
    "LiteRt.dll": (12177408, "d027bceb59db9402abe3b20f61e3e6eab329b4f7c5665e7228b64871e7164c8a"),
    "LiteRtDispatch.dll": (
        208896,
        "e97826e1523e9ff4a5fad85f766d4a0e2d70592b84fdcf8a428757fa14b1fa13",
    ),
    "LiteRtLm.dll": (19565056, "938ec7575dea5f3146e04a6c15200720343576b67723f179dc8243f01426b423"),
    "LiteRtTopKWebGpuSampler.dll": (
        9698816,
        "aa00fe38deb625aa984eab8c7e5ae1d1de752130e4809f6abe02b2dc0210092f",
    ),
    "LiteRtWebGpuAccelerator.dll": (
        10115584,
        "2fb3583681ffb28d2fa8c08803445839e579a8e67417bde480415a4360e18ed0",
    ),
    "StreamProxy.dll": (115712, "8432f6853059ccfe8d60e0b195333df63e1914fe01cab329f5c478131f7dd965"),
    "dxcompiler.dll": (
        17951808,
        "b86a738ece4c05dbe2d9bbb29668a2ccb28a0740773c9b027cdc61e8d07b4d75",
    ),
    "dxil.dll": (1503304, "058f2f52a680c38b223a5615b7df969def21f77e577562e5099d971dede992de"),
    "libGemmaModelConstraintProvider.dll": (
        12997120,
        "373d666c3afb9541763b49b193e867c997b53844763d3fb51cddf1b884661f1a",
    ),
    "libLiteRt.dll": (
        12177408,
        "d027bceb59db9402abe3b20f61e3e6eab329b4f7c5665e7228b64871e7164c8a",
    ),
    "libLiteRtTopKWebGpuSampler.dll": (
        9698816,
        "aa00fe38deb625aa984eab8c7e5ae1d1de752130e4809f6abe02b2dc0210092f",
    ),
    "libLiteRtWebGpuAccelerator.dll": (
        10115584,
        "2fb3583681ffb28d2fa8c08803445839e579a8e67417bde480415a4360e18ed0",
    ),
    "libwebgpu_dawn.dll": (
        11906048,
        "3b16ef13395e1b1885384f21f09f5f338089cb0465c17313842152d413a1bb8d",
    ),
    "openvino.dll": (16485640, "a4ea3aa9dc4dc5136aa9d2abd94edafa67d7e0798829a0b93e5f289b9ee36892"),
    "openvino_intel_npu_compiler.dll": (
        100343560,
        "ac888208cf84081acf6e88edabcc32b56f6b0d5840f1ea6db17d1bd2b7112ce7",
    ),
    "openvino_intel_npu_compiler_loader.dll": (
        529672,
        "8a6523265e229f53531e68ddbbb631763445c7d61e64284247c9e2940e8c1002",
    ),
    "openvino_intel_npu_plugin.dll": (
        7635208,
        "6155f114669572df0ff6650f216b2c040a8569769dfa1a9888f6d15add08ecb5",
    ),
    "openvino_intel_npu_vm_runtime.dll": (
        561928,
        "05c9b2d2c7d17bdaec45b37da84ec880a084f9470f87ea6ee9146e4ae25f82b1",
    ),
    "openvino_tensorflow_lite_frontend.dll": (
        1263368,
        "e35d9dbe1b621d373140ee1cd5635f88ae78a8d89566a0c6790a31d34369b1f8",
    ),
    "tbb12.dll": (337160, "d7603904d45426c05db2d5cb5541aaa861ad36dc481c7fbf3befd11acd596343"),
    "tbbbind_2_5.dll": (209168, "9a54a33b5c33866c3846e7b8939609dd08449f9037cff568d92dae88baad01dc"),
    "tbbmalloc.dll": (119056, "ef627edf5b1c19ead180f8fdf027b5800c4ffdfbfcc00d67c7e66df7d62b4f92"),
    "tbbmalloc_proxy.dll": (
        41744,
        "eeb7a129d60a9b700cf4236dfc198bf596b391f6151db126749a6fb4bcf819d8",
    ),
    "webgpu_dawn.dll": (
        11906048,
        "3b16ef13395e1b1885384f21f09f5f338089cb0465c17313842152d413a1bb8d",
    ),
}
# The libraries the NPU run must load, each from the cache's copy of the archive: the C API,
# LiteRT's dispatch and OpenVINO (names compared without case).
NATIVE_LIBRARIES = ("litertlm.dll", "litertdispatch.dll", "openvino.dll")
NATIVE_PREFIXES = ("litertlm", "litertdispatch", "openvino")


class NativeError(Exception):
    pass


Fetch = Callable[[Pinned, Path], None]


def download(pinned: Pinned, dest: Path) -> None:
    """`pinned`'s URL to `dest`. Raises OSError."""
    with (
        urllib.request.urlopen(pinned.url, timeout=transfer_timeout(pinned.bytes)) as response,
        dest.open("wb") as f,
    ):
        shutil.copyfileobj(response, f, 1 << 20)


def cache_root(environ: Mapping[str, str] | None = None) -> Path:
    """litetune's download cache: `$XDG_CACHE_HOME/litetune`, else `~/.cache/litetune`."""
    env = os.environ if environ is None else environ
    base = env.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "litetune"


def _native_whole(home: Path) -> str | None:
    """Why `home` is not every file of `NATIVE_FILES` at its size and sha256, or None. A file
    that goes while it is read (another run replacing the directory) is a reason too."""
    try:
        return _native_problem(home)
    except OSError as exc:
        return f"{home} could not be read whole: {exc}"


def _native_problem(home: Path) -> str | None:
    for name, (size, sha) in NATIVE_FILES.items():
        path = home / name
        if not path.is_file():
            return f"{path} is missing"
        if path.stat().st_size != size:
            return f"{path} is {path.stat().st_size:,} bytes, not {size:,}"
        if _sha256(path) != sha:
            return f"{path} is not the pinned file (sha256 {sha[:16]}…)"
    return None


def native_dir(environ: Mapping[str, str] | None = None, fetch: Fetch = download) -> Path:
    """The pinned archive's files under litetune's cache, each held to its size and sha256 on
    every call; downloaded and extracted when they are not all there. Two runs at once
    serialise on a file lock beside the directory, and one that waited uses what the other
    published. Raises NativeError."""
    root = cache_root(environ) / "intel-native"
    home = root / f"{NATIVE_TAG}-{NATIVE.sha256[:16]}"
    if home.is_dir() and _native_whole(home) is None:
        return home
    root.mkdir(parents=True, exist_ok=True)
    # An allowance, not a measurement: another run's download and extraction.
    wait = 2 * transfer_timeout(NATIVE.bytes)
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(envs._provision_lock(home, wait))
        except RuntimeError as exc:
            raise NativeError(f"the native libraries' cache is held by another run: {exc}") from exc
        if home.is_dir() and _native_whole(home) is None:
            return home
        _fetch_native(root, home, fetch)
    return home


def _fetch_native(root: Path, home: Path, fetch: Fetch) -> None:
    """Download `NATIVE` into a part file of this call's own under `root`, hold it to its size
    and sha256, extract `NATIVE_FILES` and publish them as `home`. Raises NativeError."""
    handle, part_name = tempfile.mkstemp(prefix=f".{NATIVE.name}.", suffix=".part", dir=root)
    os.close(handle)
    part = Path(part_name)
    try:
        fetch(NATIVE, part)
    except (OSError, http.client.HTTPException) as exc:
        part.unlink(missing_ok=True)
        raise NativeError(f"{NATIVE.url} could not be downloaded: {exc}") from exc
    try:
        size = part.stat().st_size
        if size != NATIVE.bytes:
            raise NativeError(
                f"{NATIVE.url} downloaded {size:,} of {NATIVE.bytes:,} bytes: not the pinned file"
            )
        found = _sha256(part)
        if found != NATIVE.sha256:
            raise NativeError(
                f"{NATIVE.url} downloaded as sha256 {found}, not the pinned {NATIVE.sha256}"
            )
        staging = Path(tempfile.mkdtemp(prefix=".extract-", dir=root))
        try:
            with tarfile.open(part) as t:
                for member in t.getmembers():
                    name = PurePosixPath(member.name).name
                    if not member.isfile() or name not in NATIVE_FILES:
                        continue
                    if PurePosixPath(member.name).parent not in (PurePosixPath("."),):
                        raise NativeError(f"{NATIVE.name} holds {member.name} below its top level")
                    source = t.extractfile(member)
                    assert source is not None
                    with (staging / name).open("wb") as out:
                        shutil.copyfileobj(source, out, 1 << 20)
            if (problem := _native_whole(staging)) is not None:
                raise NativeError(f"{NATIVE.name} is not the pinned archive's files: {problem}")
            if home.exists():
                shutil.rmtree(home)
            os.replace(staging, home)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    finally:
        part.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# verify: the runner here
# ---------------------------------------------------------------------------


@dataclass
class SideRun:
    """One side's run: its report as an engine script's, or why there is none."""

    report: dict[str, Any]
    failure: str | None


@dataclass
class DeviceRun:
    sides: dict[str, SideRun]
    # Why nothing usable came back, before any side ran; None when the sides did run.
    failure: str | None
    # What the device was and what was done there, for the manifest.
    device: dict[str, Any]


def run_sides(
    sides: Sequence[tuple[str, Path]],
    common: dict[str, Any],
    work: Path,
    soc: str,
    timeout: int,
    *,
    events: EventStream | None = None,
    run: Run | None = None,
    start: Start | None = None,
    probe: Callable[[], NpuFacts] | None = None,
    native: Callable[[], Path] | None = None,
    system: str | None = None,
    machine: str | None = None,
) -> DeviceRun:
    """Embed `common`'s inputs with each side's file on this machine's Intel NPU, one runner
    process after another, the candidate first, and write each side's vectors to
    `work/<name>.npy`.

    `common` is `embedding_verify`'s: {"texts": path, "prefix"} or {"images": path,
    "image_sha256", "vision_tokens"}. When the candidate fails the others do not run. Raises
    nothing about the machine: what went wrong is `failure`.
    """
    run = run or process
    device: dict[str, Any] = {
        "vendor": VENDOR,
        "native": {"tag": NATIVE_TAG, **NATIVE.as_dict()},
        "soc": soc,
    }
    if (problem := host_problem(system, machine)) is not None:
        return DeviceRun({}, problem, device)
    try:
        facts = (probe or (lambda: read_npu(run)))()
    except NpuProbeError as exc:
        return DeviceRun({}, f"this machine's NPU could not be read: {exc}", device)
    device["machine"] = facts.as_dict()
    if (problem := npu_problem(facts, soc)) is not None:
        return DeviceRun({}, problem, device)
    if events:
        events.note(f"npu {soc}: the pinned {NATIVE_TAG} Windows libraries")
    try:
        home = (native or native_dir)()
    except (NativeError, OSError) as exc:
        return DeviceRun({}, f"the pinned native libraries could not be had: {exc}", device)
    device["native"]["dir"] = str(home)
    images = "images" in common
    stage = work / "npu"
    stage.mkdir()
    runner = stage / "runner.py"
    runner.write_text(RUNNER_SCRIPT, encoding="utf-8")
    spec: dict[str, Any] = {
        "native": str(home),
        "native_files": sorted(NATIVE_FILES),
        "max_input_length": common.get("max_input_length", 1024),
        "threads": common.get("threads") or 4,
    }
    if images:
        paths = json.loads(Path(common["images"]).read_text(encoding="utf-8"))
        listed = _stage_images(paths, common["image_sha256"], stage / "images")
        spec |= {
            "kind": "images",
            "images": listed,
            "images_dir": str(stage / "images"),
            "vision_tokens": common["vision_tokens"],
            "backend": "npu",
            "vision_backend": "npu",
        }
        rows = len(listed)
    else:
        texts = json.loads(Path(common["texts"]).read_text(encoding="utf-8"))
        spec |= {"kind": "texts", "texts": texts, "prefix": common["prefix"], "backend": "npu"}
        rows = len(texts)
    expected = list(NPU_SIGNATURES) + ([f"vision_{common['vision_tokens']}"] if images else [])
    device["expected_signatures"] = expected
    models: dict[str, dict[str, Any]] = {}
    out: dict[str, SideRun] = {}
    for name, source in sides:
        models[name] = {
            "source": str(source),
            "bytes": source.stat().st_size,
            "sha256": _sha256(source),
        }
        side_dir = stage / f"out-{name}"
        tmp = stage / f"tmp-{name}"
        tmp.mkdir()
        side_spec = {
            **spec,
            "model": str(source),
            "cache_dir": str(stage / f"cache-{name}"),
            "out_dir": str(side_dir),
            "runtime": {"flutter_edge_ai_native": NATIVE_TAG, "native_sha256": NATIVE.sha256},
        }
        spec_path = stage / f"spec-{name}.json"
        spec_path.write_text(json.dumps(side_spec, ensure_ascii=False), encoding="utf-8")
        if events:
            events.note(f"npu {soc}: embedding {rows} inputs with the {name}")
        code = _run_runner(start or start_runner, runner, spec_path, side_dir, tmp, timeout)
        out[name] = _side(name, side_dir, rows, work, models[name], expected, str(home), code)
        if out[name].failure is not None and name == sides[0][0]:
            break
    device["models"] = models
    return DeviceRun(out, None, device)


def _run_runner(
    start: Start, runner: Path, spec: Path, out_dir: Path, tmp: Path, timeout: int
) -> int | str:
    """The runner on `spec` with the Python running litetune, isolated (`-I`), started by
    `start`; what it wrote to stdout kept as `out_dir/runner.out`, the runtime's stderr as
    `out_dir/runtime.log` (on a timeout too, as far as it came), %TEMP% in `tmp` (the
    OpenVINO dispatch stages its weights bank there). Its exit code, or why there is none.

    The output is held in memory until the runner ends. The runtime logs per engine, not per
    input: on the Panther Lake laptop (2026-12-04) the runner's stderr was 13,497 bytes for 3
    texts and for 300 alike."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        proc = start(
            [sys.executable, "-I", str(runner), str(spec)],
            timeout,
            {"TEMP": str(tmp), "TMP": str(tmp)},
        )
    except subprocess.TimeoutExpired as exc:
        _keep_output(out_dir, exc.output, exc.stderr)
        return f"did not finish within {timeout}s"
    except OSError as exc:
        _keep_output(out_dir, None, None)
        return f"could not be started: {exc}"
    _keep_output(out_dir, proc.stdout, proc.stderr)
    return int(proc.returncode)


def _keep_output(out_dir: Path, stdout: str | bytes | None, stderr: str | bytes | None) -> None:
    """The runner's stdout and stderr as `runner.out` and `runtime.log` in `out_dir`. Bytes a
    guarded stage could not decode as UTF-8 come back as surrogates, and are written back as
    the bytes they were."""
    for name, text in (("runner.out", stdout), ("runtime.log", stderr)):
        data = text if isinstance(text, bytes) else (text or "").encode("utf-8", "surrogateescape")
        (out_dir / name).write_bytes(data)


def _stage_images(paths: Sequence[str], digests: Sequence[str], dest: Path) -> list[dict[str, str]]:
    """The pictures, by row, copied into `dest` as `<row>.<suffix>`; what the runner reads."""
    dest.mkdir()
    listed = []
    for i, (path, digest) in enumerate(zip(paths, digests, strict=True)):
        suffix = "".join(c for c in Path(path).suffix.lower() if c.isalnum() or c == ".")[:8]
        name = f"{i}{suffix}"
        shutil.copyfile(path, dest / name)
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
    code: int | str,
) -> SideRun:
    """One side's output in `local`, as a run or the reason it is not one."""
    report, failure = read_output(local, rows, work / f"{name}.npy")
    log_path = local / "runtime.log"
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    evidence = npu_evidence(log)
    report["device"] = {"npu": {**evidence, "expected_signatures": list(expected)}}
    if isinstance(code, str):
        failure = f"the runner {code}"
    elif failure is None and code != 0:
        failure = f"the runner {read_returncode(code).describe('the runner')}"
    if failure is not None:
        out_path = local / "runner.out"
        said = (
            out_path.read_text(encoding="utf-8", errors="replace").strip()[-300:]
            if out_path.is_file()
            else ""
        )
        tail = log.strip()[-600:]
        return SideRun(
            report,
            failure
            + (f" (exit {code})" if isinstance(code, int) else "")
            + (f"; the runner printed: {said}" if said else "")
            + (f"; the runtime's last words: {tail}" if tail else ""),
        )
    ran = _mapping(report.get("device_run"))
    read = _mapping(ran.get("model")).get("sha256")
    if read != model["sha256"]:
        return SideRun(
            report,
            f"the runner read a model of sha256 {read}, not the {model['sha256']} it was given",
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
    if problem := library_problem(ran.get("libraries"), native):
        return SideRun(report, problem)
    return SideRun(report, None)


def library_problem(libraries: Any, native: str) -> str | None:
    """Why the libraries the runner listed do not show the run on the pinned native archive:
    `NATIVE_LIBRARIES` each loaded, every library of the archive's file list (`NATIVE_FILES`)
    or named like LiteRT-LM, its dispatch or OpenVINO loaded from `native`, the archive's
    directory, every library loaded from that directory one of the archive's files, and
    every one of the archive's files the bytes pinned for it. None when they do."""
    listed = [x for x in libraries if isinstance(x, dict)] if isinstance(libraries, list) else []
    home = ntpath.normcase(ntpath.normpath(native))
    names = {ntpath.basename(str(x.get("path", ""))).lower() for x in listed}
    archive = {n.lower(): sha for n, (_, sha) in NATIVE_FILES.items()}
    lacking = [n for n in NATIVE_LIBRARIES if n not in names]
    if lacking:
        return (
            f"the runner did not list {', '.join(lacking)} among the libraries it loaded: the "
            "run is not shown on the pinned native archive"
        )
    stray = []
    foreign = []
    changed = []
    for x in listed:
        path = str(x.get("path", ""))
        name = ntpath.basename(path).lower()
        in_home = ntpath.normcase(ntpath.dirname(ntpath.normpath(path))) == home
        if in_home and name not in archive:
            foreign.append(path)
        elif name not in archive and not name.startswith(NATIVE_PREFIXES):
            continue
        elif not in_home:
            stray.append(path)
        elif x.get("sha256") != archive[name]:
            changed.append(f"{path} (sha256 {x.get('sha256') or x.get('error') or 'unread'})")
    if stray:
        return (
            f"the run loaded {', '.join(stray)} from outside the pinned native archive's "
            f"directory {native}"
        )
    if foreign:
        return (
            f"the run loaded {', '.join(foreign)} from the pinned native archive's directory "
            f"{native}, and the archive holds no file of that name"
        )
    if changed:
        return f"the run loaded {', '.join(changed)}, not the pinned archive's bytes"
    return None


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


# ---------------------------------------------------------------------------
# convert: cut, compile, pack
# ---------------------------------------------------------------------------

# Runs in envs.EMBED_EXPORT. Ported from the measurements' make_encoder_tflite.py and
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

# Runs in envs.NPU_INTEL. Ported from the measurements' compile_intel.py.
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
    NPU compiler DLL of another sha256, in the SDK's `data` directory or in openvino/libs --
    or None. Also returns what was found.

    Importing the SDK copies the two DLLs from its `data` directory into openvino/libs, where
    OpenVINO's NPU plugin loads them from, and skips a file already there at the same size
    (ai_edge_litert_sdk_intel 2.3.0, `_ensure_compiler_in_openvino_libs`); so both copies
    are held to the pins."""
    found = {"versions": {}, "dlls": {}, "openvino_libs_dlls": {}}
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
    import openvino

    sdk = ai_edge_litert_sdk_intel.get_sdk_path()
    libs = pathlib.Path(openvino.__file__).parent / "libs"
    for key, where, folder in (("dlls", "", sdk), ("openvino_libs_dlls", "openvino/libs/", libs)):
        for name, want in pins["dlls"].items():
            path = pathlib.Path(folder) / name if folder else None
            got = (hashlib.sha256(path.read_bytes()).hexdigest()
                   if path is not None and path.is_file() else None)
            found[key][name] = {"path": str(path) if path else None, "sha256": got}
            if got != want:
                wrong.append(f"{where}{name} sha256 {got}, not {want}")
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
    return {"ok": True, "parts": parts, "versions": found["versions"], "dlls": found["dlls"],
            "openvino_libs_dlls": found["openvino_libs_dlls"]}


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

# Runs in envs.EMBED_EXPORT. Ported from the measurements' repack_npu.py and pack_npu_440m.py.
_PACK_SCRIPT = r'''
"""Pack compiled encoders with a .litertlm's other sections, and read the result back.

argv[1]: JSON {base, text, vision (or null), out, answer}. Without vision: the base's
metadata, tokenizer and embedder graph, the compiled text encoder, the embedder's weights
(Google's Qualcomm section order). With vision: metadata, tokenizer, embedder, text encoder,
vision encoder, vision adapter, end_of_vision, then the embedder's and the vision adapter's
weights (Google's Intel PTL text-vision file's order). Every section is compared with its
source after packing, the metadata with the builder's min_runtime_version floor in it.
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
from litert_lm_builder.runtime.proto import embedding_metadata_pb2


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


TFLITE = hs.AnySectionDataType.TFLiteModel


def pick(secs, dtype, model_type=None):
    found = [x for x in secs
             if x["type"] == dtype
             and (model_type is None or x["items"].get("model_type") == model_type)]
    if len(found) != 1:
        raise Refused("input", f"the base has {len(found)} sections of type {dtype} {model_type}")
    # litert-lm-builder 0.21.0 writes each section's sha256 beside it, and writes it again for
    # the packed file; one that is not the section's own is refused. `model_type` is given again
    # by name, and a model's `backend_constraint` (Google's text-vision file has one on its
    # vision adapter) by `put_model`.
    items = dict(found[0]["items"])
    stamped = items.pop("sha256", None)
    if stamped is not None and stamped != hashlib.sha256(found[0]["bytes"]).hexdigest():
        raise Refused("input", f"the base's section of type {dtype} is not the sha256 it records")
    kept = {"model_type"} | ({"backend_constraint"} if dtype == TFLITE else set())
    if set(items) - kept:
        raise Refused("input", f"section items {found[0]['items']} would be lost")
    return found[0]


def with_floor(meta):
    """`meta` as the builder writes it beside TFLiteWeights sections: litert-lm-builder 0.21.0
    raises an unset or lower min_runtime_version to its floor, and changes nothing else."""
    was = embedding_metadata_pb2.EmbeddingMetadata.FromString(meta)
    floor = lb.MIN_RUNTIME_VERSION_FOR_EXTERNAL_WEIGHTS
    if was.min_runtime_version and not lb._version_less_than(
            was.min_runtime_version, floor):
        return meta
    was.min_runtime_version = floor
    return was.SerializeToString()


def main(spec):
    T = hs.AnySectionDataType
    base = sections(open(spec["base"], "rb").read())
    text = open(spec["text"], "rb").read()
    vision = open(spec["vision"], "rb").read() if spec.get("vision") else None
    meta = pick(base, T.EmbeddingMetadataProto)["bytes"]
    tok = pick(base, T.SP_Tokenizer)["bytes"]
    emb = pick(base, T.TFLiteModel, "tf_lite_embedder")
    embw = pick(base, T.TFLiteWeights, "tf_lite_embedder")["bytes"]
    with tempfile.TemporaryDirectory(dir=os.path.dirname(spec["out"])) as d:
        def put(name, blob):
            p = os.path.join(d, name)
            with open(p, "wb") as f:
                f.write(blob)
            return p

        def put_model(name, section):
            items = section["items"]
            b.add_tflite_model(put(name, section["bytes"]), items["model_type"],
                               backend_constraint=items.get("backend_constraint"))

        b = lb.LitertLmFileBuilder()
        b.add_embedding_metadata(put("meta.pb", meta))
        b.add_sentencepiece_tokenizer(put("tok.spm", tok))
        put_model("emb.tflite", emb)
        b.add_tflite_model(spec["text"], "tf_lite_text_encoder")
        want = [meta, tok, emb["bytes"], text]
        if vision is None:
            b.add_tflite_weights(put("emb.weights", embw), "tf_lite_embedder")
            want += [embw]
        else:
            adp = pick(base, T.TFLiteModel, "tf_lite_vision_adapter")
            eov = pick(base, T.TFLiteModel, "tf_lite_end_of_vision")
            adpw = pick(base, T.TFLiteWeights, "tf_lite_vision_adapter")["bytes"]
            b.add_tflite_model(spec["vision"], "tf_lite_vision_encoder")
            put_model("adp.tflite", adp)
            put_model("eov.tflite", eov)
            b.add_tflite_weights(put("emb.weights", embw), "tf_lite_embedder")
            b.add_tflite_weights(put("adp.weights", adpw), "tf_lite_vision_adapter")
            want += [vision, adp["bytes"], eov["bytes"], embw, adpw]
        with open(spec["out"], "wb") as f:
            # Unset, litert-lm-builder 0.21.0 moves each model's weights into a section of
            # their own; the compiled encoder and Google's section order keep them in place.
            b.build(f, weights_in_model_graph=True)
    back = open(spec["out"], "rb").read()
    got = [x["bytes"] for x in sections(back)]
    # Both files carry the embedder's weights as a section, which is what the floor is about.
    want[0] = with_floor(meta)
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
    env: envs.StageEnv,
    source: str,
    name: str,
    spec: dict[str, Any],
    work: Path,
    timeout: int,
    *,
    variables: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """One of the scripts above in `env`, with `variables` set for it; its answer when ok,
    else EmbeddingNpuError."""
    script, spec_path, answer = work / f"{name}.py", work / f"{name}.json", work / f"{name}.out"
    script.write_text(source, encoding="utf-8")
    spec_path.write_text(json.dumps({**spec, "answer": str(answer)}), encoding="utf-8")
    try:
        proc = env.run(["python", str(script), str(spec_path)], timeout=timeout, env=variables)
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


def compile_for_intel(
    export_env: envs.StageEnv,
    npu_env: envs.StageEnv,
    source: Path,
    soc: str,
    output: Path,
    *,
    vision: bool = False,
    events: EventStream | None = None,
    timeout: int = INTEL_TIMEOUT_S,
) -> NpuResult:
    """`source`'s text encoder (and, with `vision`, its vision encoder) compiled for `soc` in
    `npu_env`, packed with `source`'s other sections at `output`. `npu_env` must be
    provisioned already.

    `source` is the int8 graft (text only), or with `vision` the CPU text-vision file
    `convert` wrote. Its working directory is a temporary one beside `output`. Raises
    EmbeddingNpuError: cause `device` for a machine that cannot compile, `run` or `script`
    for a step that failed, anything else for what the compiled file lacked.
    """
    if soc not in INTEL_SOCS:
        raise EmbeddingNpuError("input", f"{soc}: one of {', '.join(INTEL_SOCS)}")
    if (problem := host_problem()) is not None:
        raise EmbeddingNpuError("device", problem)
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
            events.note(f"npu {soc}: cutting {', '.join(str(p['name']) for p in parts)}")
        cut = run_local_script(
            export_env,
            _CUT_SCRIPT,
            "cut",
            {"source": str(source), "parts": parts, "scale": RMS_NORM_SCALE, "work": str(work)},
            work,
            timeout,
        )["parts"]
        if events:
            events.note(f"npu {soc}: compiling in {npu_env.name}")
        (work / "tmp").mkdir()
        started = time.monotonic()
        answer = run_local_script(
            npu_env,
            _COMPILE_SCRIPT,
            "compile",
            {
                "soc": soc,
                "options": COMPILE_OPTIONS,
                "pins": {"versions": COMPILE_VERSIONS, "dlls": NPU_COMPILER_DLLS},
                "parts": [
                    {"name": n, "model": part["path"], "out_dir": str(work / f"out-{n}")}
                    for n, part in cut.items()
                ],
            },
            work,
            timeout,
            # The OpenVINO compiler writes its temporary files under %TEMP%.
            variables={"TEMP": str(work / "tmp"), "TMP": str(work / "tmp")},
        )
        compile_wall_s = round(time.monotonic() - started, 1)
        compiled = answer["parts"]
        for name in cut:
            found = _sha256(Path(compiled[name]["path"]))
            if found != compiled[name]["sha256"]:
                raise EmbeddingNpuError(
                    "run",
                    f"the compiled {name} is sha256 {found}, not the {compiled[name]['sha256']} "
                    "the compile read",
                )
        facts = {name: check_compiled(name, compiled[name], cut[name], soc) for name in cut}
        if events:
            events.note(f"npu {soc}: packing")
        packed = run_local_script(
            export_env,
            _PACK_SCRIPT,
            "pack",
            {
                "base": str(source),
                "text": compiled["text_encoder"]["path"],
                "vision": compiled["vision_encoder"]["path"] if vision else None,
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
        "compiler": {
            **(answer.get("versions") or {}),
            "options": COMPILE_OPTIONS,
            "environment": {"name": npu_env.name, "identity": npu_env.identity},
            "npu_compiler_dlls": answer.get("dlls") or {},
            "npu_compiler_dlls_openvino_libs": answer.get("openvino_libs_dlls") or {},
            "wall_s": compile_wall_s,
        },
        "rms_norm": cut["text_encoder"]["rms_norm"],
        "cut_encoder": {k: cut["text_encoder"][k] for k in ("bytes", "sha256", "weights_bytes")},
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
