"""EmbeddingGemma 2 on a Qualcomm phone NPU: `verify --backend npu` for a file
`convert litertlm --npu SM8550|SM8650|SM8750|SM8850` wrote (`embedding_npu`), text or pictures,
on the phone adb reaches (`pick_phone`).

The candidate runs in litetune's Android device runner, an instrumentation APK built here
from `runners/android` beside this module: LiteRT-LM's EmbeddingEngine C API from
flutter_edge_ai's native-v0.21.0 Android archive (`NATIVE`, LiteRT-LM 0.21.0) through a JNI
shim, Qualcomm's QNN runtime 2.53.0 from Maven Central (`QNN_RUNTIME`), both downloaded here
and held to their sha256 before Gradle (`GRADLE`, also pinned) sees them. It is a port of the
hand-made harnesses the Qualcomm measurements ran (measurements/2026-10-31-eg2-npu-aot/harness,
text, and 2026-11-04-eg2-image-npu/harness, pictures; MEASUREMENTS.md), with the same calls
and settings in the status-code form LiteRT-LM 0.21.0's C API gives them, writing
`device_runner`'s contract: vectors.bin and run.json.

`run_sides`, as `npu_intel.run_sides` does for an Intel NPU: find the phone (`pick_phone`),
read it over adb (`adb -s <serial>`) and refuse one whose `ro.soc.model` is not the file's SoC;
build (or reuse) the APKs; install both; push the model, the inputs and a spec per side into
`DEVICE_DIR` (a file already there with the same size and sha256 is not pushed again); run
`am instrument` once per side, the candidate first, with logcat cleared before each run and
dumped after it; pull each side's run.json and vectors.bin; then uninstall both packages and
remove `DEVICE_DIR`. Every adb failure is kept with what adb said. A side's vectors count
only when its process's logcat lines show every signature of the run on the NPU
(`device_runner.qualcomm_npu_evidence`), the dispatch library loaded from the APK, and the
libraries the runner lists are the APK's, byte for byte.

litetune never reserves a phone: it uses one that adb already reaches. When `ANDROID_SERIAL` is
set, the device it names is used; otherwise the one device `adb devices` lists as ready.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from litetune import envs
from litetune.device_runner import qualcomm_npu_evidence, read_output
from litetune.embedding_convert import GOOGLE_REPO
from litetune.embedding_npu import NPU_SIGNATURES, NPU_SOCS
from litetune.embedding_vision import VISION_NPU_FILES, VISION_REPO, VISION_REVISION
from litetune.events import EventStream
from litetune.npu_intel import DeviceRun, Pinned, SideRun, transfer_timeout
from litetune.npu_intel import GoogleIntelFile as GoogleFile

logger = logging.getLogger(__name__)

VENDOR = "Qualcomm"
# A serial as adb takes it: a USB serial, or host:port for a forwarded device. No leading
# dash, so it cannot be an option.
_SERIAL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")

RUNNER_SOURCE = Path(__file__).parent / "runners" / "android"
PACKAGE = "dev.litetune.runner"
TEST_PACKAGE = f"{PACKAGE}.test"
TEST_CLASS = f"{PACKAGE}.DeviceRunTest"
INSTRUMENTATION = f"{TEST_PACKAGE}/androidx.test.runner.AndroidJUnitRunner"
# Where the inputs go on the phone, under /data/local/tmp as the measured runs put theirs
# (/data/local/tmp/eg2npu): a directory of each run's own, `DEVICE_PREFIX<run id>`, the only
# one a run removes. The lock is one per phone: two verifies on one phone would install the
# same packages over each other. The runner writes into its external files directory, which
# uninstalling removes.
DEVICE_ROOT = "/data/local/tmp"
DEVICE_PREFIX = f"{DEVICE_ROOT}/litetune-verify-"
LOCK_DIR = f"{DEVICE_ROOT}/litetune-verify.lock"
OUT_DIR = f"/sdcard/Android/data/{PACKAGE}/files/out"
_RUN_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
SIDE_FILES = ("run.json", "vectors.bin")

# flutter_edge_ai's Android archive of the release its app runs (litertlm_dart
# lib/src/runtime/native_release.dart: LiteRT-LM 0.21.0), and the two libraries of it the
# runner packages, each sha256 as it is in that archive (hashed 2026-12-22). The archive has
# no libGemmaModelConstraintProvider.so any more: LiteRT-LM 0.21.0 dropped that provider, and
# the tool grammar is LLGuidance inside libLiteRtLm. The flutter_edge_ai hook pins the archive
# by the same sha256 (litertlm_dart hook/build.dart).
NATIVE_TAG = "native-v0.21.0"
NATIVE = Pinned(
    "https://github.com/DenisovAV/flutter_edge_ai/releases/download/native-v0.21.0/"
    "litertlm-android_arm64.tar.gz",
    "f18931335a7ccb45f4e4a39de1e9b49f8b8c4c5ecea06244a61bfb395d9256eb",
    14_992_835,
)
NATIVE_LIBRARIES: dict[str, str] = {
    "libLiteRtLm.so": "cfb1eddbe6a42ac3014f8d179f66aa68a7bcdf89841fd16b14aed0db2d5d9576",
    "libLiteRtDispatch_Qualcomm.so": (
        "9a066d13e527bf07b89dadd0bc8a7d73da86c7a3f70ff2ced4b55cbd800a8ab8"
    ),
}
# Qualcomm's QNN runtime the dispatch above is built against (QAIRT 2.53.0), as Maven Central
# serves it; flutter_edge_ai pins the same version and sha256 (litertlm_dart
# lib/src/hook/qnn_runtime.dart).
QNN_VERSION = "2.53.0"
QNN_RUNTIME = Pinned(
    "https://repo1.maven.org/maven2/com/qualcomm/qti/qnn-runtime/2.53.0/qnn-runtime-2.53.0.aar",
    "19145be81c2a0d9d067a8b9570dbda29686946757f482337cff25fd8126bccb7",
    84_395_958,
)
# The Gradle the measured harnesses were built with (their gradle-wrapper.properties); its
# sha256 as services.gradle.org publishes it.
GRADLE_VERSION = "8.14.3"
GRADLE = Pinned(
    "https://services.gradle.org/distributions/gradle-8.14.3-bin.zip",
    "bd71102213493060956ec229d946beee57158dbd89d0e62b91bca0fa2c5f3531",
    137_393_837,
)
# The Java versions this Gradle runs on (Gradle's compatibility matrix: 8.14 runs on Java up
# to 24; the Android Gradle plugin 8.13 needs 17 or later). On this project's Mac, 2026-11-12,
# Gradle 8.14.3 on Java 25 failed before reading the build ("What went wrong: 25.0.3"), and
# built the runner on Java 17.
JAVA_MIN, JAVA_MAX = 17, 24
# An allowance for one build with an empty Gradle cache, not a measurement.
BUILD_TIMEOUT_S = 3600
# The libraries a run on the NPU must load, each from the APK.
REQUIRED_LIBRARIES = (
    "libLiteRtLm.so",
    "libLiteRtDispatch_Qualcomm.so",
    "libQnnHtp.so",
    "libQnnSystem.so",
)
# The Hexagon version of each SoC's NPU, whose HTP Skel the DSP loads (flutter_edge_ai_litertlm
# hook/build.dart: "sm8550=V73, sm8650=V75, sm8750=V79, sm8850=V81"); the measured SM8750
# runs' logcat shows libQnnHtpV79Skel.so opened.
HEXAGON: dict[str, str] = {"SM8550": "V73", "SM8650": "V75", "SM8750": "V79", "SM8850": "V81"}
# Seconds for one small adb command; transfers and runs pass their own.
COMMAND_TIMEOUT_S = 120
INSTALL_TIMEOUT_S = 600

# Google's Qualcomm text files at the graft's revision (`embedding_export.GOOGLE_REVISION`):
# the Hub's LFS sha256 and size, listed 2026-11-12 (`/api/models/<repo>/revision/<rev>?
# blobs=true`). SM8750's size is that of the file the 2026-10-31 phone runs pushed.
GOOGLE_TEXT_REVISION = "9be6e8b90982095dc05c2bd162e4b954ee4dbac7"
_TEXT_FILES = (
    ("SM8550", "6a5043146940e738cfa9111aa445b1cdb3dc7bbef30caef367622f14ada1a895", 207_896_576),
    ("SM8650", "7dabcb17eed982d6de4435aaf29cc56147a627f6ab20a1e37aadd7af5399457b", 207_798_272),
    ("SM8750", "b5615709768db4ca4fb4f04514e7e41b0680ccb12dd5f90371193f7fd12e7c99", 187_596_800),
    ("SM8850", "72992b649c812ae9e30ffa9ad88fc662e649f7b643500d28051fbd457ad0d22a", 202_293_248),
)
GOOGLE_QUALCOMM_FILES: dict[tuple[str, str], GoogleFile] = {
    **{
        ("text", soc): GoogleFile(
            soc,
            GOOGLE_REPO,
            f"embeddinggemma-2-text-270m_Qualcomm_{soc}.litertlm",
            GOOGLE_TEXT_REVISION,
            sha256,
            size,
        )
        for soc, sha256, size in _TEXT_FILES
    },
    **{
        ("image", soc): GoogleFile(soc, VISION_REPO, f.filename, VISION_REVISION, f.sha256, f.bytes)
        for soc, f in VISION_NPU_FILES.items()
        if soc in NPU_SOCS
    },
}


def google_file(kind: str, soc: str) -> GoogleFile | None:
    return GOOGLE_QUALCOMM_FILES.get((kind, soc))


# ---------------------------------------------------------------------------
# The device
# ---------------------------------------------------------------------------


class AdbError(Exception):
    """adb could not do what was asked; the message keeps what adb said. `cause` is
    `refused` for a phone that lacks something litetune needs, `run` for anything else."""

    def __init__(self, cause: str, message: str) -> None:
        super().__init__(message)
        self.cause = cause


Run = Callable[..., "subprocess.CompletedProcess[str]"]
# How `run_sides` calls adb when it is given nothing else; tests replace it.
adb_process: Run = subprocess.run


def _tail(text: str | None, limit: int = 600) -> str:
    said = envs.masked_tail(text, limit + 1)
    return said if len(said) <= limit else "…" + said[-limit:]


def _said_so_far(exc: subprocess.TimeoutExpired) -> str:
    """What a process that ran out of time had written, stderr then stdout, tails."""
    parts = []
    for name, value in (("stderr", exc.stderr), ("stdout", exc.stdout)):
        text = value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")
        if text.strip():
            parts.append(f"{name} so far: {_tail(text)}")
    return "; ".join(parts)


@dataclass(frozen=True)
class PhoneFacts:
    model: str
    soc_manufacturer: str
    soc_model: str
    abi: str
    sdk: int | None
    fingerprint: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "soc_manufacturer": self.soc_manufacturer,
            "soc_model": self.soc_model,
            "abi": self.abi,
            "sdk": self.sdk,
            "fingerprint": self.fingerprint,
        }


_PROPS = (
    "ro.product.model",
    "ro.soc.manufacturer",
    "ro.soc.model",
    "ro.product.cpu.abi",
    "ro.build.version.sdk",
    "ro.build.fingerprint",
)


class Phone:
    """One phone over `adb -s <serial>`. Every method raises `AdbError` with adb's own words
    when adb fails; nothing is retried or ignored."""

    def __init__(self, serial: str, adb: str, run: Run = subprocess.run) -> None:
        self.serial = serial
        self.adb = adb
        self._run = run

    def call(self, args: Sequence[str], timeout: float, what: str) -> str:
        argv = [self.adb, "-s", self.serial, *args]
        try:
            proc = self._run(
                argv,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            said = _said_so_far(exc)
            raise AdbError(
                "run",
                f"{what}: adb did not finish within {timeout:.0f}s"
                + (f" ({said})" if said else ""),
            ) from exc
        except OSError as exc:
            raise AdbError("run", f"{what}: adb could not be started: {exc}") from exc
        if proc.returncode != 0:
            said = "; ".join(
                f"{name}: {_tail(text)}"
                for name, text in (("stderr", proc.stderr), ("stdout", proc.stdout))
                if (text or "").strip()
            )
            raise AdbError(
                "run", f"{what}: adb exited {proc.returncode}" + (f" ({said})" if said else "")
            )
        return proc.stdout or ""

    def shell(self, command: str, timeout: float, what: str) -> str:
        return self.call(["shell", command], timeout, what)

    def facts(self) -> PhoneFacts:
        script = "; ".join(f"echo {p}=$(getprop {p})" for p in _PROPS)
        text = self.shell(script, COMMAND_TIMEOUT_S, "reading the phone's properties")
        found: dict[str, str] = {}
        for line in text.splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key in _PROPS:
                found[key] = value.strip()
        missing = [p for p in _PROPS if p not in found]
        if missing:
            raise AdbError("run", f"the phone did not answer {', '.join(missing)}: {_tail(text)}")
        sdk = found["ro.build.version.sdk"]
        return PhoneFacts(
            model=found["ro.product.model"],
            soc_manufacturer=found["ro.soc.manufacturer"],
            soc_model=found["ro.soc.model"],
            abi=found["ro.product.cpu.abi"],
            sdk=int(sdk) if sdk.isdigit() else None,
            fingerprint=found["ro.build.fingerprint"],
        )

    def install(self, apk: Path) -> None:
        out = self.call(
            # No -r: a package that appeared since the check fails the install instead of
            # being replaced, and so is never taken for ours and uninstalled.
            ["install", "-g", str(apk)],
            INSTALL_TIMEOUT_S,
            f"installing {apk.name}",
        )
        if "Success" not in out:
            raise AdbError(
                "run", f"installing {apk.name}: adb did not report Success: {_tail(out)}"
            )

    def uninstall(self, package: str) -> None:
        out = self.call(["uninstall", package], INSTALL_TIMEOUT_S, f"uninstalling {package}")
        if "Success" not in out:
            raise AdbError(
                "run", f"uninstalling {package}: adb did not report Success: {_tail(out)}"
            )

    def file_digest(self, remote: str) -> tuple[int, str] | None:
        """The size and sha256 of the file `remote`, or None when there is none."""
        q = shlex.quote(remote)
        out = self.shell(
            f"if [ -f {q} ]; then stat -c %s {q} && sha256sum {q}; else echo absent; fi",
            COMMAND_TIMEOUT_S * 5,
            f"reading {remote}",
        )
        lines = out.split()
        if lines[:1] == ["absent"]:
            return None
        if len(lines) < 2 or not lines[0].isdigit():
            raise AdbError("run", f"reading {remote}: unexpected answer {_tail(out)}")
        return int(lines[0]), lines[1].lower()

    def push(self, local: Path | str, remote: str, timeout: float) -> None:
        self.call(["push", str(local), remote], timeout, f"pushing {local}")

    def pull(self, remote: str, local: Path, timeout: float) -> None:
        self.call(["pull", remote, str(local)], timeout, f"pulling {remote}")

    def instrument(self, spec: str, timeout: float) -> str:
        """`am instrument` of the runner for `spec`; its output, whatever it says."""
        return self.shell(
            f"am instrument -w -e class {TEST_CLASS} -e spec {shlex.quote(spec)} "
            f"{INSTRUMENTATION}",
            timeout,
            "the runner",
        )

    def logcat_clear(self) -> None:
        self.call(["logcat", "-c"], COMMAND_TIMEOUT_S, "clearing logcat")

    def logcat(self) -> str:
        return self.call(["logcat", "-d", "-v", "threadtime"], COMMAND_TIMEOUT_S, "reading logcat")

    def installed_packages(self) -> set[str]:
        """Which of the runner's two packages are installed now."""
        out = self.shell(
            f"pm list packages {PACKAGE}", COMMAND_TIMEOUT_S, "listing the installed packages"
        )
        listed = {line.strip().removeprefix("package:") for line in out.splitlines()}
        return listed & {PACKAGE, TEST_PACKAGE}

    def take_lock(self, run_id: str, owner: str) -> str | None:
        """Take the phone's verify lock for `run_id`: None, or who holds it. `mkdir` either
        makes the directory or fails, so two runs cannot both take it."""
        q = shlex.quote(LOCK_DIR)
        out = self.shell(
            f"if mkdir {q} 2>/dev/null; then echo {shlex.quote(run_id + ' ' + owner)} > "
            f"{q}/owner && echo taken; else echo held; cat {q}/owner 2>/dev/null; fi",
            COMMAND_TIMEOUT_S,
            "taking the phone's lock",
        )
        lines = out.strip().splitlines()
        if lines[:1] == ["taken"]:
            return None
        if lines[:1] == ["held"]:
            return " ".join(lines[1:]).strip() or "an owner that wrote nothing"
        raise AdbError("run", f"taking the phone's lock: unexpected answer {_tail(out)}")

    def release_lock(self, run_id: str) -> str | None:
        """Remove the lock if it is still `run_id`'s; why it was not, or None."""
        if not _RUN_ID.fullmatch(run_id):
            raise ValueError(f"{run_id!r} is not a run id")
        q = shlex.quote(LOCK_DIR)
        try:
            out = self.shell(
                f"if [ \"$(cut -d ' ' -f 1 {q}/owner 2>/dev/null)\" = {run_id} ]; then "
                f"rm -r -f {q} && echo released; else echo other; fi",
                COMMAND_TIMEOUT_S,
                "releasing the phone's lock",
            )
        except AdbError as exc:
            return str(exc)
        if out.strip() == "released":
            return None
        return f"{LOCK_DIR} no longer named this run ({run_id}); it was left as it was"

    def remove_run_dir(self, path: str) -> str | None:
        """Remove `path`, a run's own directory; why it is still there, or None."""
        if not path.startswith(DEVICE_PREFIX) or not _RUN_ID.fullmatch(path[len(DEVICE_PREFIX) :]):
            raise ValueError(f"{path} is not a run directory litetune made")
        q = shlex.quote(path)
        try:
            self.shell(f"rm -r -f {q}", COMMAND_TIMEOUT_S, f"removing {path}")
            left = self.shell(
                f"if [ -e {q} ]; then echo left; else echo gone; fi",
                COMMAND_TIMEOUT_S,
                f"checking {path}",
            )
        except AdbError as exc:
            return str(exc)
        return None if left.strip() == "gone" else f"{path} is still on the phone"


def attached(adb: str, run: Run) -> dict[str, str]:
    """`adb devices`: every serial adb lists, with its state (`device` for one ready to use;
    `unauthorized`, `offline` and others for one that is not). Raises AdbError."""
    return _devices(adb, run)[0]


def _devices(adb: str, run: Run) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """`attached`, and the (serial, state) lines of `adb devices` whose serial does not match
    `_SERIAL`, which litetune does not take (one starting with a dash, say)."""
    try:
        proc = run(
            [adb, "devices"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=COMMAND_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise AdbError("run", f"`adb devices` did not finish within {COMMAND_TIMEOUT_S}s") from exc
    except OSError as exc:
        raise AdbError("run", f"adb could not be started: {exc}") from exc
    if proc.returncode != 0:
        said = _tail((proc.stderr or "") + (proc.stdout or ""))
        raise AdbError("run", f"`adb devices` exited {proc.returncode}: {said}")
    found: dict[str, str] = {}
    skipped: list[tuple[str, str]] = []
    for line in (proc.stdout or "").splitlines():
        serial, sep, state = line.strip().partition("\t")
        if not sep:
            continue
        if _SERIAL.fullmatch(serial):
            found[serial] = state.strip()
        else:
            skipped.append((serial, state.strip()))
    return found, skipped


def pick_phone(adb: str, run: Run, environ: Mapping[str, str] | None = None) -> str:
    """The serial of the phone to use: the device `ANDROID_SERIAL` names whenever it is set,
    else the one device `adb devices` lists as ready. Raises AdbError (`refused`) naming what
    adb lists, a line whose serial litetune does not take included, when that is not exactly
    one phone ready to use."""
    env = os.environ if environ is None else environ
    listed, skipped = _devices(adb, run)
    shown = (
        ", ".join(
            [f"{serial} ({state})" for serial, state in listed.items()]
            + [f"{serial!r} ({state}; not a serial litetune takes)" for serial, state in skipped]
        )
        or "nothing"
    )
    wanted = (env.get("ANDROID_SERIAL") or "").strip()
    if wanted:
        state = listed.get(wanted)
        if state is None:
            raise AdbError(
                "refused",
                f"ANDROID_SERIAL is {wanted}, and adb lists no such device (it lists {shown})",
            )
        if state != "device":
            raise AdbError(
                "refused",
                f"ANDROID_SERIAL is {wanted}, which adb lists as {state}, not ready to use",
            )
        return wanted
    ready = [serial for serial, state in listed.items() if state == "device"]
    if len(ready) == 1:
        return ready[0]
    if not ready:
        raise AdbError(
            "refused",
            f"--backend npu runs a Qualcomm NPU file on a phone adb reaches, and adb lists none "
            f"ready to use ({shown}). Connect the phone with that SoC (an unauthorized one "
            "needs its USB debugging prompt accepted)",
        )
    raise AdbError(
        "refused",
        f"adb lists several phones ready to use ({', '.join(ready)}); set ANDROID_SERIAL to "
        "the one to run on",
    )


def phone_problem(facts: PhoneFacts, soc: str, serial: str) -> str | None:
    """Why the phone cannot run a file compiled for `soc`, or None."""
    if facts.soc_model != soc:
        return (
            f"the file is compiled for {soc}, and {serial} is a {facts.model or 'phone'} whose "
            f"ro.soc.model is {facts.soc_model or 'empty'}: litetune runs a Qualcomm NPU file "
            "on the SoC it was compiled for only"
        )
    if facts.abi != "arm64-v8a":
        return f"{serial}'s ABI is {facts.abi or 'empty'}; the runner is built for arm64-v8a only"
    if facts.sdk is None or facts.sdk < 31:
        return f"{serial} runs Android API {facts.sdk}; the runner needs 31 or later"
    return None


# ---------------------------------------------------------------------------
# The runner APKs
# ---------------------------------------------------------------------------


class RunnerBuildError(Exception):
    """The runner APKs could not be built; nothing about any model."""


@dataclass(frozen=True)
class RunnerApks:
    app: Path
    test: Path
    key: str
    # The native libraries inside the app APK (lib/arm64-v8a/), name to sha256: what the
    # phone must load. AGP strips debug symbols from the archive's libraries as it packages
    # them, so these, not `NATIVE_LIBRARIES`, are the bytes on the phone.
    libraries: dict[str, str]
    info: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "app": str(self.app),
            "test": str(self.test),
            "libraries": dict(self.libraries),
            **self.info,
        }


def runner_key(source: Path = RUNNER_SOURCE) -> str:
    """sha256 over the runner's source files (path and bytes) and every pin the build takes."""
    h = hashlib.sha256()
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        rel = path.relative_to(source).as_posix()
        h.update(rel.encode() + b"\0" + path.read_bytes() + b"\0")
    pins = {
        "native": NATIVE.as_dict(),
        "native_libraries": NATIVE_LIBRARIES,
        "qnn_runtime": QNN_RUNTIME.as_dict(),
        "gradle": GRADLE.as_dict(),
    }
    h.update(json.dumps(pins, sort_keys=True).encode())
    return h.hexdigest()


def cache_root(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    base = env.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "litetune" / "android-runner"


def android_sdk(environ: Mapping[str, str] | None = None) -> Path | None:
    """The Android SDK: ANDROID_HOME, ANDROID_SDK_ROOT, or the default place Android Studio
    installs it; None when none of them is a directory."""
    env = os.environ if environ is None else environ
    candidates = [env.get("ANDROID_HOME"), env.get("ANDROID_SDK_ROOT")]
    home = Path.home()
    if sys.platform == "darwin":
        candidates.append(str(home / "Library" / "Android" / "sdk"))
    elif sys.platform.startswith("win"):
        local = env.get("LOCALAPPDATA")
        if local:
            candidates.append(str(Path(local) / "Android" / "Sdk"))
    else:
        candidates.append(str(home / "Android" / "Sdk"))
    for c in candidates:
        if c and Path(c).is_dir():
            return Path(c)
    return None


def _java_major(java: Path, run: Run) -> int | None:
    try:
        proc = run(
            [str(java), "-version"],
            capture_output=True,
            text=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r'version "(\d+)(?:\.(\d+))?', (proc.stderr or "") + (proc.stdout or ""))
    if m is None:
        return None
    major = int(m.group(1))
    # Java 8 and older say "1.8".
    return int(m.group(2) or 0) if major == 1 else major


def platform_javas() -> list[tuple[str, Path]]:
    """The Java homes looked for where the platform's tools put them: on macOS, Android
    Studio's own runtime and Homebrew's openjdk@21 and @17."""
    if sys.platform != "darwin":
        return []
    found = [
        (
            "Android Studio's runtime",
            Path("/Applications/Android Studio.app/Contents/jbr/Contents/Home"),
        )
    ]
    for prefix in ("/opt/homebrew", "/usr/local"):
        for version in (21, 17):
            jdk = Path(prefix) / "opt" / f"openjdk@{version}" / "libexec" / "openjdk.jdk"
            found.append((f"Homebrew openjdk@{version}", jdk / "Contents" / "Home"))
    return found


def find_java(
    environ: Mapping[str, str] | None = None, run: Run = subprocess.run
) -> tuple[Path, int]:
    """A Java home Gradle `GRADLE_VERSION` runs on: JAVA_HOME, then (on macOS) Android
    Studio's own runtime and Homebrew's openjdk@21 and @17, then `java` on PATH. Raises
    RunnerBuildError naming what was found."""
    env = os.environ if environ is None else environ
    exe = "java.exe" if sys.platform.startswith("win") else "java"
    candidates: list[tuple[str, Path]] = []
    if env.get("JAVA_HOME"):
        candidates.append(("JAVA_HOME", Path(env["JAVA_HOME"])))
    candidates += platform_javas()
    on_path = shutil.which("java", path=env.get("PATH"))
    if on_path:
        real = Path(on_path).resolve()
        candidates.append(("java on PATH", real.parent.parent))
    found = []
    for name, home in candidates:
        java = home / "bin" / exe
        if not java.is_file():
            found.append(f"{name} ({home}): no {exe}")
            continue
        major = _java_major(java, run)
        if major is not None and JAVA_MIN <= major <= JAVA_MAX:
            return home, major
        found.append(f"{name} ({home}): Java {major if major is not None else 'unknown'}")
    raise RunnerBuildError(
        f"building the Android runner needs a JDK {JAVA_MIN} to {JAVA_MAX} (Gradle "
        f"{GRADLE_VERSION} runs on those); found "
        + ("; ".join(found) if found else "no JAVA_HOME, no Android Studio runtime, no java")
        + f". Set JAVA_HOME to a JDK {JAVA_MIN}-{JAVA_MAX}"
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


Fetch = Callable[[Pinned, Path], None]


def download(pinned: Pinned, dest: Path) -> None:
    """`pinned`'s URL to `dest`. Raises OSError."""
    with urllib.request.urlopen(pinned.url, timeout=120) as response, dest.open("wb") as f:
        shutil.copyfileobj(response, f, 1 << 20)


def fetch_pinned(pinned: Pinned, downloads: Path, fetch: Fetch = download) -> Path:
    """`pinned` in `downloads`, downloaded when it is not there with its sha256. Raises
    RunnerBuildError when the bytes are not the pinned ones."""
    downloads.mkdir(parents=True, exist_ok=True)
    dest = downloads / pinned.name
    if dest.is_file() and _sha256(dest) == pinned.sha256:
        return dest
    part = downloads / f"{pinned.name}.part"
    try:
        fetch(pinned, part)
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise RunnerBuildError(f"{pinned.url} could not be downloaded: {exc}") from exc
    found = _sha256(part)
    if found != pinned.sha256:
        part.unlink(missing_ok=True)
        raise RunnerBuildError(
            f"{pinned.url} downloaded as sha256 {found}, not the pinned {pinned.sha256}"
        )
    os.replace(part, dest)
    return dest


def _extract_libraries(archive: Path, dest: Path) -> None:
    """`NATIVE_LIBRARIES` from the native archive into `dest`, each held to its sha256."""
    with tarfile.open(archive) as t:
        members = {PurePosixPath(m.name).name: m for m in t.getmembers() if m.isfile()}
        for name, sha in NATIVE_LIBRARIES.items():
            member = members.get(name)
            if member is None:
                raise RunnerBuildError(f"{NATIVE.name} has no {name}")
            source = t.extractfile(member)
            assert source is not None
            data = source.read()
            found = hashlib.sha256(data).hexdigest()
            if found != sha:
                raise RunnerBuildError(f"{name} in {NATIVE.name} is sha256 {found}, not {sha}")
            (dest / name).write_bytes(data)


def _unpack_gradle(zip_path: Path, root: Path) -> Path:
    """The `gradle` launcher of the pinned distribution, unpacked under `root` once."""
    home = root / f"gradle-{GRADLE_VERSION}"
    launcher = home / "bin" / ("gradle.bat" if sys.platform.startswith("win") else "gradle")
    marker = root / f"gradle-{GRADLE_VERSION}.sha256"
    if launcher.is_file() and marker.is_file() and marker.read_text().strip() == GRADLE.sha256:
        return launcher
    if home.exists():
        shutil.rmtree(home)
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            target = (root / info.filename).resolve()
            if not target.is_relative_to(root.resolve()):
                raise RunnerBuildError(f"{zip_path.name} holds a path outside it: {info.filename}")
        z.extractall(root)
    if not sys.platform.startswith("win"):
        launcher.chmod(0o755)
    marker.write_text(GRADLE.sha256)
    return launcher


def apk_libraries(apk: Path) -> dict[str, str]:
    """The native libraries an APK carries for arm64-v8a, name to sha256."""
    out = {}
    with zipfile.ZipFile(apk) as z:
        for info in z.infolist():
            path = PurePosixPath(info.filename)
            if path.parent == PurePosixPath("lib/arm64-v8a") and path.suffix == ".so":
                out[path.name] = hashlib.sha256(z.read(info)).hexdigest()
    return out


def _cached(out: Path, key: str) -> RunnerApks | None:
    record = out / "build.json"
    try:
        info = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    app, test = out / "app.apk", out / "test.apk"
    if not (isinstance(info, dict) and info.get("key") == key and app.is_file() and test.is_file()):
        return None
    if _sha256(app) != info.get("app_sha256") or _sha256(test) != info.get("test_sha256"):
        return None
    libraries = info.get("libraries")
    if not isinstance(libraries, dict):
        return None
    return RunnerApks(app, test, key, libraries, {**info, "built_now": False})


def build_runner(
    *,
    events: EventStream | None = None,
    environ: Mapping[str, str] | None = None,
    run: Run = subprocess.run,
    fetch: Fetch = download,
    cache: Path | None = None,
    source: Path = RUNNER_SOURCE,
) -> RunnerApks:
    """The runner's app and test APKs, built from `source` with the pinned libraries and
    Gradle, or the ones a previous build left in the cache under the same key. Raises
    RunnerBuildError."""
    env = dict(os.environ if environ is None else environ)
    root = cache if cache is not None else cache_root(env)
    key = runner_key(source)
    out = root / "apks" / key[:16]
    if (found := _cached(out, key)) is not None:
        return found
    sdk = android_sdk(env)
    if sdk is None:
        raise RunnerBuildError(
            "building the Android runner needs an Android SDK: set ANDROID_HOME (none was "
            "found there, in ANDROID_SDK_ROOT or where Android Studio installs it). Gradle "
            "installs the platform, NDK and CMake versions runners/android names into it "
            "when they are missing and their licences are accepted"
        )
    java_home, java = find_java(env, run)
    downloads = root / "downloads"
    if events:
        events.note(f"building the Android runner (Gradle {GRADLE_VERSION}, Java {java})")
    archive = fetch_pinned(NATIVE, downloads, fetch)
    aar = fetch_pinned(QNN_RUNTIME, downloads, fetch)
    gradle = _unpack_gradle(fetch_pinned(GRADLE, downloads, fetch), root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build-", dir=root) as tmp:
        project = Path(tmp) / "android"
        shutil.copytree(source, project)
        jni = project / "app" / "src" / "main" / "jniLibs" / "arm64-v8a"
        jni.mkdir(parents=True)
        _extract_libraries(archive, jni)
        libs = project / "app" / "libs"
        libs.mkdir()
        shutil.copyfile(aar, libs / QNN_RUNTIME.name)
        build_env = {**env, "JAVA_HOME": str(java_home), "ANDROID_HOME": str(sdk)}
        argv = [
            str(gradle),
            "--no-daemon",
            "--console=plain",
            "-p",
            str(project),
            "assembleDebug",
            "assembleDebugAndroidTest",
        ]
        try:
            proc = run(
                argv,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=BUILD_TIMEOUT_S,
                env=build_env,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            raise RunnerBuildError(f"Gradle did not finish within {BUILD_TIMEOUT_S}s") from exc
        except OSError as exc:
            raise RunnerBuildError(f"Gradle could not be started: {exc}") from exc
        if proc.returncode != 0:
            raise RunnerBuildError(
                f"Gradle exited {proc.returncode}: "
                + _tail((proc.stdout or "") + "\n" + (proc.stderr or ""), 2000)
            )
        outputs = project / "app" / "build" / "outputs" / "apk"
        app = outputs / "debug" / "app-debug.apk"
        test = outputs / "androidTest" / "debug" / "app-debug-androidTest.apk"
        missing = [p.name for p in (app, test) if not p.is_file()]
        if missing:
            raise RunnerBuildError(f"Gradle exited 0 and wrote no {', '.join(missing)}")
        libraries = apk_libraries(app)
        lacking = [n for n in REQUIRED_LIBRARIES if n not in libraries]
        if lacking:
            raise RunnerBuildError(f"the built APK carries no {', '.join(lacking)}")
        stage = root / "apks" / f"{key[:16]}.tmp-{os.getpid()}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        shutil.copyfile(app, stage / "app.apk")
        shutil.copyfile(test, stage / "test.apk")
        info = {
            "key": key,
            "app_sha256": _sha256(stage / "app.apk"),
            "test_sha256": _sha256(stage / "test.apk"),
            "libraries": libraries,
            "gradle": GRADLE_VERSION,
            "java": java,
            "native": {"tag": NATIVE_TAG, **NATIVE.as_dict()},
            "qnn_runtime": {"version": QNN_VERSION, **QNN_RUNTIME.as_dict()},
        }
        (stage / "build.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        if out.exists():
            shutil.rmtree(out)
        os.replace(stage, out)
    return RunnerApks(
        out / "app.apk", out / "test.apk", key, libraries, {**info, "built_now": True}
    )


Builder = Callable[..., RunnerApks]


def find_adb(environ: Mapping[str, str] | None = None) -> str | None:
    env = os.environ if environ is None else environ
    found = shutil.which("adb", path=env.get("PATH"))
    if found:
        return found
    sdk = android_sdk(env)
    if sdk is not None:
        exe = sdk / "platform-tools" / ("adb.exe" if sys.platform.startswith("win") else "adb")
        if exe.is_file():
            return str(exe)
    return None


# ---------------------------------------------------------------------------
# verify: the runner on the phone
# ---------------------------------------------------------------------------


def new_run_id() -> str:
    """A run's own id: the time and eight random hex digits."""
    return time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(4)


def run_sides(
    sides: Sequence[tuple[str, Path]],
    common: dict[str, Any],
    work: Path,
    soc: str,
    timeout: int,
    *,
    described: Mapping[str, Mapping[str, Any]] | None = None,
    events: EventStream | None = None,
    adb_run: Run | None = None,
    build: Builder | None = None,
    environ: Mapping[str, str] | None = None,
    run_id: str | None = None,
) -> DeviceRun:
    """Embed `common`'s inputs with each side's file on the NPU of the phone adb reaches
    (`pick_phone`), one `am instrument` after another, the candidate first, and write each
    side's vectors to `work/<name>.npy`.

    `common` is `embedding_verify`'s: {"texts": path, "prefix"} or {"images": path,
    "image_sha256", "vision_tokens"}. When the candidate fails the others do not run. Raises
    nothing about the phone: what went wrong is `failure`.

    The run holds the phone's lock (`LOCK_DIR`) from before it installs anything until it
    has removed what it put there, works in a directory of its own (`DEVICE_PREFIX<run id>`)
    under names of its own, and accepts a side's output only when the runner says it read
    this run's spec, byte for byte. A runner package already installed is refused, not
    removed: litetune uninstalls only what it installed (`phone_session`).
    """
    return phone_session(
        soc,
        lambda session: _run_on_phone(
            session, sides, common, work, soc, timeout, described or {}, events
        ),
        events=events,
        adb_run=adb_run,
        build=build,
        environ=environ,
        run_id=run_id,
    )


@dataclass
class PhoneSession:
    """What `phone_session` hands its body: the phone, the runner installed on it, this run's
    id and its directory there (made), and the device's record, which the body adds to."""

    phone: Phone
    apks: RunnerApks
    device: dict[str, Any]
    run_id: str
    run_dir: str


def phone_session(
    soc: str,
    body: Callable[[PhoneSession], DeviceRun],
    *,
    events: EventStream | None = None,
    adb_run: Run | None = None,
    build: Builder | None = None,
    environ: Mapping[str, str] | None = None,
    run_id: str | None = None,
) -> DeviceRun:
    """Run `body` on the phone adb reaches (`pick_phone`) once that phone is shown to be a
    `soc`, the runner is built (or reused), this run holds the phone's lock (`LOCK_DIR`), both
    runner packages are installed and this run's directory (`DEVICE_PREFIX<run id>`) is made;
    then uninstall what this run installed, remove the directory and release the lock,
    whatever `body` did. Raises nothing about the phone: what went wrong is the `DeviceRun`'s
    `failure`, and what could not be removed is `device["left_on_phone"]`.

    A runner package already installed is refused, not removed: litetune uninstalls only what
    it installed.
    """
    run_id = run_id or new_run_id()
    device: dict[str, Any] = {
        "vendor": VENDOR,
        "native": {"tag": NATIVE_TAG, **NATIVE.as_dict()},
        "qnn_runtime": {"version": QNN_VERSION, **QNN_RUNTIME.as_dict()},
        "soc": soc,
        "run_id": run_id,
    }
    adb = find_adb(environ)
    if adb is None:
        return DeviceRun(
            {},
            "no adb: it is neither on PATH nor in the Android SDK's platform-tools",
            device,
        )
    run = adb_run or adb_process
    try:
        serial = pick_phone(adb, run, environ)
    except AdbError as exc:
        return DeviceRun({}, str(exc), device)
    device["serial"] = serial
    phone = Phone(serial, adb, run)
    try:
        facts = phone.facts()
    except AdbError as exc:
        return DeviceRun({}, f"the phone could not be read: {exc}", device)
    device["phone"] = facts.as_dict()
    if (problem := phone_problem(facts, soc, serial)) is not None:
        return DeviceRun({}, problem, device)
    # The phone first: a phone that cannot run the file is refused before a build that can
    # take minutes.
    try:
        apks = (build or build_runner)(events=events, environ=environ)
    except RunnerBuildError as exc:
        return DeviceRun({}, f"the Android runner could not be built: {exc}", device)
    device["runner"] = apks.as_dict()
    since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    owner = f"host {socket.gethostname()} pid {os.getpid()} since {since}"
    try:
        holder = phone.take_lock(run_id, owner)
    except AdbError as exc:
        return DeviceRun({}, f"the phone's lock could not be taken: {exc}", device)
    if holder is not None:
        return DeviceRun(
            {},
            f"another litetune verify holds {serial} ({LOCK_DIR}: run {holder}). Wait "
            "for it to finish; if none is running, a run that was stopped left the lock, and "
            f"`adb -s {serial} shell rm -r {LOCK_DIR}` removes it",
            device,
        )
    run_dir = f"{DEVICE_PREFIX}{run_id}"
    installed: list[str] = []
    # Each package this run tried to install, and how that ended.
    attempts: dict[str, str] = {}
    made_dir = False
    try:
        try:
            already = phone.installed_packages()
        except AdbError as exc:
            return DeviceRun({}, str(exc), device)
        if already:
            names = sorted(already)
            return DeviceRun(
                {},
                f"{', '.join(names)} is already installed on {serial}: a run that was "
                "stopped, or something else, installed it, and litetune removes only what it "
                "installed itself. If it is not in use: "
                + "; ".join(f"adb -s {serial} uninstall {n}" for n in reversed(names)),
                device,
            )
        made_dir = True
        try:
            _install(phone, apks, installed, attempts)
            phone.shell(
                f"mkdir -p {shlex.quote(run_dir)}", COMMAND_TIMEOUT_S, "making the directory"
            )
        except AdbError as exc:
            return DeviceRun({}, str(exc), device)
        device["run_dir"] = run_dir
        return body(PhoneSession(phone, apks, device, run_id, run_dir))
    finally:
        left: list[str] = []
        if made_dir:
            # An install that failed, timed out or lost its answer may still have committed.
            # The check found neither package and this run holds the lock since, so one there
            # now was put there by this run: it is removed too, and reported.
            try:
                present = phone.installed_packages()
            except AdbError as exc:
                left.append(f"which runner packages are installed could not be read: {exc}")
                present = set()
            # Only a package this run tried to install, and whose install was not refused
            # because the package was already there (no -r: then it is someone else's).
            mine = {p for p, outcome in attempts.items() if outcome != "already there"}
            unclaimed = sorted((present & mine) - set(installed))
            if unclaimed:
                device["installed_without_success"] = unclaimed
                installed.extend(unclaimed)
            others = sorted(present - mine - set(installed))
            if others:
                device["found_not_ours"] = others
        for package in sorted(set(installed), key=installed.index, reverse=True):
            try:
                phone.uninstall(package)
            except AdbError as exc:
                left.append(str(exc))
        if made_dir and (why := phone.remove_run_dir(run_dir)) is not None:
            left.append(why)
        if (why := phone.release_lock(run_id)) is not None:
            left.append(why)
        device["cleaned"] = not left
        if left:
            for why in left:
                logger.warning("%s", why)
            device["left_on_phone"] = left


def _push_checked(phone: Phone, local: Path, remote: str, pushed: dict[str, Any]) -> str:
    """Push `local` to `remote` and read it back: its sha256, once the phone holds the same
    bytes."""
    size = local.stat().st_size
    sha = _sha256(local)
    phone.push(local, remote, transfer_timeout(size))
    after = phone.file_digest(remote)
    if after != (size, sha):
        raise AdbError(
            "run", f"{remote} on the phone is {after}, not the {size} bytes, sha256 {sha} pushed"
        )
    pushed[remote] = {"bytes": size, "sha256": sha}
    return sha


def _install(
    phone: Phone, apks: RunnerApks, installed: list[str], attempts: dict[str, str]
) -> None:
    """Install both runner packages, recording each attempt's outcome in `attempts` and each
    package installed in `installed`."""
    for package, apk in ((PACKAGE, apks.app), (TEST_PACKAGE, apks.test)):
        attempts[package] = "unknown"
        try:
            phone.install(apk)
        except AdbError as exc:
            if "INSTALL_FAILED_ALREADY_EXISTS" in str(exc):
                attempts[package] = "already there"
            raise
        attempts[package] = "installed"
        # Recorded once the install succeeded: only what litetune installed is removed.
        installed.append(package)


def _run_on_phone(
    session: PhoneSession,
    sides: Sequence[tuple[str, Path]],
    common: dict[str, Any],
    work: Path,
    soc: str,
    timeout: int,
    described: Mapping[str, Mapping[str, Any]],
    events: EventStream | None,
) -> DeviceRun:
    phone, apks, device = session.phone, session.apks, session.device
    run_id, run_dir = session.run_id, session.run_dir
    images = "images" in common
    try:
        stage = work / "phone"
        stage.mkdir()
        pushed: dict[str, Any] = {}
        spec: dict[str, Any] = {
            "run_id": run_id,
            "max_input_length": common.get("max_input_length", 1024),
            "threads": common.get("threads") or 4,
            "runtime": {
                "flutter_edge_ai_native": NATIVE_TAG,
                "native_sha256": NATIVE.sha256,
                "qnn_runtime": QNN_VERSION,
                "qnn_runtime_sha256": QNN_RUNTIME.sha256,
            },
        }
        if images:
            paths = json.loads(Path(common["images"]).read_text(encoding="utf-8"))
            listed = _stage_images(paths, common["image_sha256"], stage / "images")
            remote_images = f"{run_dir}/images"
            phone.shell(
                f"mkdir -p {shlex.quote(remote_images)}", COMMAND_TIMEOUT_S, "making images/"
            )
            size = sum(p.stat().st_size for p in (stage / "images").iterdir())
            if events:
                events.note(f"{phone.serial}: pushing {len(listed)} pictures ({size:,} bytes)")
            # The directory's contents, not the directory: `<dir>/.`, as the measured runs pushed.
            phone.push(f"{stage / 'images'}/.", f"{remote_images}/", transfer_timeout(size))
            pushed[remote_images] = {"files": len(listed), "bytes": size}
            spec |= {
                "kind": "images",
                "images": listed,
                "images_dir": remote_images,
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
        specs: dict[str, tuple[str, str]] = {}
        for name, source in sides:
            remote = f"{run_dir}/{name}.litertlm"
            size = source.stat().st_size
            if events:
                events.note(f"{phone.serial}: pushing {source.name} ({size:,} bytes)")
            sha = _push_checked(phone, source, remote, pushed)
            models[name] = {
                **dict(described.get(name, {})),
                "source": str(source),
                "bytes": size,
                "sha256": sha,
            }
            local_spec = stage / f"spec-{name}.json"
            local_spec.write_text(
                json.dumps(
                    {**spec, "model": remote, "out_name": f"{name}-{run_id}"}, ensure_ascii=False
                ),
                encoding="utf-8",
            )
            remote_spec = f"{run_dir}/spec-{name}.json"
            specs[name] = (remote_spec, _push_checked(phone, local_spec, remote_spec, pushed))
        device["models"] = models
        device["pushed"] = pushed
        expected = list(NPU_SIGNATURES) + ([f"vision_{common['vision_tokens']}"] if images else [])
        device["expected_signatures"] = expected
        out: dict[str, SideRun] = {}
        for i, (name, _) in enumerate(sides):
            if i > 0 and out[sides[0][0]].failure is not None:
                out[name] = SideRun({}, "it did not run: the candidate failed first")
                continue
            if events:
                events.note(f"{phone.serial}: embedding {rows} inputs on the NPU with {name}")
            local = work / f"out-{name}"
            local.mkdir()
            phone.logcat_clear()
            remote_spec, spec_sha = specs[name]
            said = phone.instrument(remote_spec, timeout)
            (local / "instrument.txt").write_text(said, encoding="utf-8")
            log = phone.logcat()
            (local / "logcat.txt").write_text(log, encoding="utf-8")
            missing: dict[str, str] = {}
            for leaf in SIDE_FILES:
                try:
                    phone.pull(
                        f"{OUT_DIR}/{name}-{run_id}/{leaf}",
                        local / leaf,
                        transfer_timeout(rows * 768 * 4 if leaf == "vectors.bin" else 0),
                    )
                except AdbError as exc:
                    missing[leaf] = str(exc)
            out[name] = _side(
                name,
                local,
                rows,
                work,
                models[name],
                expected,
                apks,
                said,
                log,
                missing,
                soc=soc,
                spec_sha256=spec_sha,
                run_id=run_id,
            )
        return DeviceRun(out, None, device)
    except AdbError as exc:
        return DeviceRun({}, str(exc), device)


def _stage_images(paths: Sequence[str], digests: Sequence[str], dest: Path) -> list[dict[str, str]]:
    """The pictures, by row, into `dest` as `<row>.<suffix>`; what the runner reads."""
    dest.mkdir()
    listed = []
    for i, (path, digest) in enumerate(zip(paths, digests, strict=True)):
        suffix = "".join(c for c in Path(path).suffix.lower() if c.isalnum() or c == ".")[:8]
        name = f"{i}{suffix}"
        shutil.copyfile(path, dest / name)
        listed.append({"file": name, "sha256": digest})
    return listed


def instrumentation_problem(said: str) -> str | None:
    """Why `am instrument`'s output does not show the runner's test passing, or None."""
    if re.search(r"^OK \(1 test\)", said, re.MULTILINE):
        return None
    return f"the instrumentation did not pass: {_tail(said)}"


def _side(
    name: str,
    local: Path,
    rows: int,
    work: Path,
    model: Mapping[str, Any],
    expected: Sequence[str],
    apks: RunnerApks,
    said: str,
    log: str,
    missing: dict[str, str],
    *,
    soc: str,
    spec_sha256: str,
    run_id: str,
) -> SideRun:
    """One side's files, brought back into `local`, as a run or the reason it is not one."""
    report, failure = read_output(local, rows, work / f"{name}.npy")

    def raw_norms(ran: Mapping[str, Any]) -> str | None:
        if ran.get("raw_norm_max_deviation") is None:
            return (
                "the runner reported no raw norms: whether the engine normalised its vectors is "
                "not shown"
            )
        return None

    return checked_side(
        name,
        report,
        failure,
        model,
        expected,
        apks,
        said,
        log,
        missing,
        soc=soc,
        spec_sha256=spec_sha256,
        run_id=run_id,
        extra=raw_norms,
    )


def checked_side(
    name: str,
    report: dict[str, Any],
    failure: str | None,
    model: Mapping[str, Any],
    expected: Sequence[str],
    apks: RunnerApks,
    said: str,
    log: str,
    missing: dict[str, str],
    *,
    soc: str,
    spec_sha256: str,
    run_id: str,
    extra: Callable[[Mapping[str, Any]], str | None] | None = None,
) -> SideRun:
    """A run's report as read back (`report`, and `failure` when reading it failed), held to
    what shows it is this run's and ran on the NPU: the runner read this run's spec and the
    model pushed, the instrumentation passed, logcat shows every `expected` signature on the
    Qualcomm NPU with the dispatch, QNN and DSP session of the APK's own libraries, and the
    HTP Skel is the APK's where FastRPC says which it was (`skel_held`). `extra` is the kind's
    own check of the runner's report, made before the Skel's."""
    not_fetched = "; ".join(f"{leaf}: {why}" for leaf, why in missing.items())
    # No run.json, or none that reads: nothing binds it to a run, and what the
    # instrumentation said (a crash, say) is the account there is.
    unread = not report
    ran = report.get("device_run") if isinstance(report.get("device_run"), dict) else None
    said_by = ran or report
    pid = said_by.get("pid")
    evidence = qualcomm_npu_evidence(log, pid)
    report["device"] = {
        "npu": {**evidence, "expected_signatures": list(expected)},
        "not_fetched": missing,
    }
    if unread and failure is not None:
        return SideRun(
            report,
            failure
            + (f"; not fetched: {not_fetched}" if missing else "")
            + (f"; the instrumentation said: {_tail(said, 300)}" if said.strip() else ""),
        )
    # First: an output that is not this run's says nothing about it, its error included.
    if said_by.get("spec_sha256") != spec_sha256 or said_by.get("run_id") != run_id:
        return SideRun(
            report,
            f"the output pulled for {name} is not this run's: the runner names spec sha256 "
            f"{said_by.get('spec_sha256')!r} and run {said_by.get('run_id')!r}, this run pushed "
            f"{spec_sha256} as run {run_id}" + (f"; not fetched: {not_fetched}" if missing else ""),
        )
    if failure is None and (problem := instrumentation_problem(said)) is not None:
        failure = problem
    if failure is not None:
        return SideRun(
            report,
            failure
            + (f"; not fetched: {not_fetched}" if missing else "")
            + (f"; the instrumentation said: {_tail(said, 300)}" if said.strip() else ""),
        )
    assert ran is not None
    read = (ran.get("model") or {}).get("sha256") if isinstance(ran.get("model"), dict) else None
    if model.get("sha256") and read != model["sha256"]:
        return SideRun(
            report,
            f"the runner read a model of sha256 {read}, not the {model['sha256']} that was pushed",
        )
    if not evidence["log_lines"]:
        return SideRun(
            report,
            f"logcat holds no line of the runner's process ({pid!r}): where each signature ran "
            "is not shown",
        )
    absent = [s for s in expected if s not in evidence["npu_signatures"]]
    if absent:
        return SideRun(
            report,
            f"the runner's logcat does not show every signature of the run on the Qualcomm NPU: "
            f"no QNN context after the dispatch of {absent} (dispatch initialised for "
            f"{evidence['dispatch_signatures'] or 'none'}, on the NPU "
            f"{evidence['npu_signatures'] or 'none'}): the output is not shown to come from "
            "the NPU",
        )
    native = str(ran.get("native") or "")
    dispatch = evidence["dispatch_library"]
    if not dispatch or not native or str(PurePosixPath(dispatch).parent) != native.rstrip("/"):
        return SideRun(
            report,
            f"the runner's logcat shows the Qualcomm dispatch loaded from {dispatch!r}, not from "
            f"the APK's native directory {native!r}",
        )
    if not (evidence["qnn_loaded"] and evidence["dsp_session"]):
        return SideRun(
            report,
            "the runner's logcat does not show QNN loaded and a DSP session opened "
            f"(qnn loaded: {evidence['qnn_loaded']}, DSP session: {evidence['dsp_session']})",
        )
    if problem := library_problem(ran.get("libraries"), native, apks.libraries):
        return SideRun(report, problem)
    if extra is not None and (problem := extra(ran)) is not None:
        return SideRun(report, problem)
    skel, problem = skel_held(evidence, native, ran.get("native_files"), apks.libraries, soc)
    report["device"]["skel"] = skel
    if problem is not None:
        return SideRun(report, problem)
    return SideRun(report, None)


def skel_held(
    evidence: Mapping[str, Any],
    native: str,
    native_files: Any,
    packaged: Mapping[str, str],
    soc: str,
) -> tuple[dict[str, Any], str | None]:
    """Whether the DSP's HTP Skel is shown to be the APK's: held only when both of FastRPC's
    lines are there -- the file read for the DSP and the module the DSP opened -- and name
    `HEXAGON[soc]`'s Skel in the APK's directory, with the APK's bytes. No line, or one of
    the two, is not a failure -- FastRPC's lines are a vendor's logging -- and `held` False
    says so; a line that shows another Skel, another directory or other bytes fails the run."""
    want = f"libQnnHtp{HEXAGON[soc]}Skel.so"
    files = [str(p) for p in evidence.get("skel_files") or []]
    opened = sorted(str(n) for n in evidence.get("skel_opened") or [])
    out: dict[str, Any] = {"expected": want, "files": files, "opened": opened, "held": False}
    if not files and not opened:
        return out, None
    wrong = [n for n in opened if n != want]
    if wrong:
        return out, f"the DSP opened {', '.join(wrong)}, not {want}, the {soc}'s HTP Skel"
    home = native.rstrip("/")
    for path in files:
        if PurePosixPath(path).name != want or str(PurePosixPath(path).parent) != home:
            return out, (
                f"the DSP's Skel was read from {path}, not {want} in the APK's directory {native}"
            )
    if not files or want not in opened:
        # One of FastRPC's two lines alone does not show which file the DSP ran.
        return out, None
    listed = (
        {str(x.get("name")): x for x in native_files if isinstance(x, dict)}
        if isinstance(native_files, list)
        else {}
    )
    found = listed.get(want, {}).get("sha256")
    if found != packaged.get(want):
        return out, (
            f"{want} in the APK's directory on the phone is sha256 {found}, not the "
            f"{packaged.get(want)} the runner APK carries"
        )
    out["held"] = True
    return out, None


def library_problem(libraries: Any, native: str, packaged: Mapping[str, str]) -> str | None:
    """Why the libraries the runner listed do not show the run on the APK's own: each of
    `REQUIRED_LIBRARIES` loaded from `native` with the bytes the APK carries, and no library
    of the APK's names loaded from anywhere else. None when they do."""
    listed = [x for x in libraries if isinstance(x, dict)] if isinstance(libraries, list) else []
    home = native.rstrip("/")
    by_name: dict[str, list[dict[str, Any]]] = {}
    for x in listed:
        by_name.setdefault(PurePosixPath(str(x.get("path", ""))).name, []).append(x)
    lacking = [n for n in REQUIRED_LIBRARIES if n not in by_name]
    if lacking:
        return (
            f"the runner did not list {', '.join(lacking)} among the libraries it loaded: the "
            "run is not shown on the APK's libraries"
        )
    stray = [
        str(x.get("path"))
        for name, xs in by_name.items()
        if name in packaged
        for x in xs
        if str(PurePosixPath(str(x.get("path"))).parent) != home
    ]
    if stray:
        return f"the run loaded {', '.join(stray)} from outside the APK's directory {native}"
    changed = [
        f"{name} ({x.get('sha256') or x.get('error')})"
        for name, xs in by_name.items()
        if name in packaged
        for x in xs
        if x.get("sha256") != packaged[name]
    ]
    if changed:
        return (
            f"the phone loaded {', '.join(changed)}, not the bytes the runner APK carries: the "
            "run is not shown on the pinned libraries"
        )
    return None
