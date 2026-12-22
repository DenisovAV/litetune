"""The device-runner contract: one EmbeddingGemma 2 file run in a process litetune starts for
it -- a child process on this Windows machine for an Intel NPU, an instrumentation on a phone
for a Qualcomm one -- its vectors brought back in the shape `embedding_verify` reads from its
own engine scripts.

A runner takes a model file, the inputs -- texts, each given to the engine as the decider's
prefix and the text, or pictures as bytes held to their sha256 -- the vision-token budget and
the backend (`npu`, or `cpu` as a control), and writes two files into its output directory:

- `vectors.bin`: float32 little-endian, one row of `dim` values per input, in the inputs'
  order, each L2-normalised again in float64 after the engine's own normalisation (as
  `embedding_verify.ENGINE_SCRIPT` does);
- `run.json`: `RUN_SCHEMA`; the rows and `dim`, the backend asked for, the engine's settings,
  `load_ms`, the milliseconds of each input, the first input embedded twice before the run
  (`repeat`), the model's bytes and sha256 as the runner read them, and the path, bytes and
  sha256 of every native library loaded into the process from the runtime's directory or
  named like the NPU stack. A refusal is `{"error": ...}` there and exit 3; nothing else is
  written then.

`RUNNER_SCRIPT` is the Windows runner: standard-library Python 3.10+, ctypes over the C API of
flutter_edge_ai's `LiteRtLm.dll` (LiteRT-LM's EmbeddingEngine; C API 1.x, whose major is
checked before any other call and every call's status after it, a failure reported with the
runtime's last error message, as the Android shims do), the calls and settings the
hand-made harnesses of MEASUREMENTS.md, "The same fine-tune on Intel Panther Lake and Lunar
Lake", made: settings_create(model, backend, vision backend), the dispatch directory set on
the main settings whenever either tower is on the NPU and on the vision settings when vision
is, max input 1024, normalize on, special tokens on, overflow ERROR; each picture
`litert_lm_input_data_create(1, bytes)`, each text `(0, prefix + text)`.

The Android runner is an instrumentation APK built from `runners/android` beside this module
(`npu_qualcomm`): the same calls through a JNI shim over flutter_edge_ai's `libLiteRtLm.so`,
the same spec and the same two files, plus the process id, whose logcat lines show where each
signature ran (`qualcomm_npu_evidence`).

`read_output` turns a runner's output into `embedding_verify`'s: the vectors as a `.npy`
(written here, without numpy) and a report with the keys the engine scripts write.
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path, PurePosixPath
from typing import Any

RUN_SCHEMA = "litetune.device-run/1"
VECTORS = "vectors.bin"
RUN_JSON = "run.json"
REFUSED_EXIT = 3

# What the runtime's log says when a signature runs on the Intel NPU: LiteRT's OpenVINO
# dispatch at LiteRT e12b78b3, the build native-v0.21.0's release notes name
# (litert/vendors/intel_openvino/dispatch/invocation_context.cc there). A dispatched
# signature's "DispatchDelegate::Initialize <signature>" (runtime/dispatch/dispatch_delegate.cc)
# is followed, while its kernel is initialised and before the next signature's Initialize, by
# "Openvino InvocationContext created, import deferred ('<partition>')". The partition is
# imported on the signature's first run only -- "a signature that is never run is never
# attached either, and so never imports" (`AttachInput`) -- which logs "OpenVINO partition
# '<partition>' using device: <device>" and then "Openvino InvocationContext import SUCCESS
# ('<partition>')". An unnamed partition is "<unnamed>" in the first and last and "(unnamed)"
# in the second. This is read from that source: no log of this build from an Intel NPU has
# been read here. The build of the measured runs (native-v0.18.0-h) imported every signature at
# load and logged "Using Intel OpenVINO device: NPU" and "Openvino InvocationContext Initialize
# SUCCESS" instead; this build has neither line in its dispatch.
DISPATCH_INIT = re.compile(r"DispatchDelegate::Initialize (\S+)")
CONTEXT_CREATED = re.compile(r"Openvino InvocationContext created, import deferred \('([^']*)'\)")
PARTITION_DEVICE = re.compile(r"OpenVINO partition '([^']*)' using device: (\S+)")
IMPORT_OK = re.compile(r"Openvino InvocationContext import SUCCESS \('([^']*)'\)")
INTEL_NPU_DEVICE = "NPU"


def _partition(name: str) -> str:
    return "<unnamed>" if name == "(unnamed)" else name


def npu_evidence(log: str | None) -> dict[str, Any]:
    """What the runtime's stderr says about the Intel NPU: `dispatch_signatures`, those the
    dispatch initialised; `created_signatures`, those whose Initialize was followed, before the
    next signature's, by an invocation context created for a partition; `npu_signatures`, those
    whose partition the runtime then imported on the NPU, the import's success after the
    device line; `off_npu`, every partition imported on another device; `shared_partitions`,
    partition names created for more than one signature, whose imports count for none of them;
    and `intel_npu_contexts`, how many partitions were imported on the NPU."""
    text = log or ""
    current: str | None = None
    seen: set[str] = set()
    created: dict[str, list[str]] = {}
    on_npu: set[str] = set()
    imported: set[str] = set()
    off_npu: list[dict[str, str]] = []
    contexts = 0
    for line in text.splitlines():
        if (m := DISPATCH_INIT.search(line)) is not None:
            current = m.group(1)
            seen.add(current)
        elif (m := CONTEXT_CREATED.search(line)) is not None:
            if current is not None:
                created.setdefault(_partition(m.group(1)), []).append(current)
                current = None
        elif (m := PARTITION_DEVICE.search(line)) is not None:
            name, device = _partition(m.group(1)), m.group(2)
            if device == INTEL_NPU_DEVICE:
                contexts += 1
                on_npu.add(name)
            else:
                off_npu.append({"partition": name, "device": device})
        elif (m := IMPORT_OK.search(line)) is not None:
            name = _partition(m.group(1))
            if name in on_npu:
                imported.add(name)
    shared = sorted(name for name, sigs in created.items() if len(sigs) > 1)
    return {
        "intel_npu_contexts": contexts,
        "dispatch_signatures": sorted(seen),
        "created_signatures": sorted({s for sigs in created.values() for s in sigs}),
        "npu_signatures": sorted(
            sigs[0] for name, sigs in created.items() if len(sigs) == 1 and name in imported
        ),
        "off_npu": off_npu,
        "shared_partitions": shared,
    }


# What logcat says when a signature runs on a Qualcomm NPU: LiteRT's Qualcomm dispatch
# (`dispatch_delegate.cc`, `litert_dispatch_device_context.cc`). In every NPU logcat of the
# hand-made runs on a Galaxy S25 Ultra (measurements 2026-10-31-eg2-npu-aot and
# 2026-11-04-eg2-image-npu), each signature's "DispatchDelegate::Initialize <signature>" is
# followed, before the next signature's, by "Creating new QNN context for bytecode" or
# "Reusing cached QNN context for bytecode"; the runs on the CPU have neither line. The same
# logs load the dispatch library by its path ("Loading shared library: .../
# libLiteRtDispatch_Qualcomm.so"), QNN ("Loaded qnn shared library"), and open the DSP
# session ("Created user PD on domain 3", FastRPC's line, under the app's own tag).
QNN_CONTEXT = re.compile(r"(?:Creating new|Reusing cached) QNN context for bytecode")
QUALCOMM_DISPATCH_LOAD = re.compile(r"Loading shared library: (\S*/libLiteRtDispatch_Qualcomm\.so)")
QNN_LOADED = re.compile(r"Loaded qnn shared library")
DSP_SESSION = re.compile(r"Created user PD on domain 3\b")
# Where the DSP's HTP Skel came from: FastRPC serves the DSP's file reads from the app's side
# ("apps_std_imp.c:1160: Successfully opened file <native dir>/./libQnnHtpV79Skel.so") and
# names the module it opened ("remote_handle64_open: opened handle ... for
# file:///libQnnHtpV79Skel.so?..."), both under the app's process in the measured SM8750 runs.
SKEL_FILE = re.compile(r"apps_std_imp\.c:\d+: Successfully opened file (\S*/libQnnHtpV\d+Skel\.so)")
SKEL_OPENED = re.compile(
    r"remote_handle64_open: opened handle .* for file:///(libQnnHtpV\d+Skel\.so)"
)
# How far from 1 the engine's own L2 norm of a vector may be. Over the 46,262 vectors the
# hand-made phone runs wrote as the engine returned them (measurements 2026-10-31-eg2-npu-aot
# and 2026-11-04-eg2-image-npu, CPU and NPU, ours and Google's) the largest distance was
# 1.07e-6; a hundred times that still tells a normalised vector from one that is not.
RAW_NORM_TOLERANCE = 1e-4
# One line of `logcat -v threadtime`: date, time, pid, tid, level, tag.
LOGCAT_LINE = re.compile(r"^\d\d-\d\d \d\d:\d\d:\d\d\.\d+\s+(\d+)\s+\d+\s+[VDIWEFS]\s")
# The same line's tag: what follows the level, up to the padded " : " logcat ends it with.
LOGCAT_TAG = re.compile(r"^\d\d-\d\d \d\d:\d\d:\d\d\.\d+\s+\d+\s+\d+\s+[VDIWEFS]\s+(.*?)\s*: ")
# The tag LiteRT's own lines carry: every dispatch, QNN-context, dispatch-library and QNN-load
# line of the measured logcats (tests/fixtures/qualcomm-npu-logcat) is under it. Those four
# kinds of evidence are read from its lines alone. FastRPC's lines are under the process's
# own name instead, so they are read from any tag but the runner's.
RUNTIME_TAG = "litert"
# The tag the runner writes its own lines under (DeviceRunTest.kt's TAG, the shims' TAG). The
# runner reports the runtime's errors, which can quote the model's text, so no line of it is
# evidence: a reply naming a signature would otherwise read as that signature dispatched.
RUNNER_TAG = "litetune-runner"


def logcat_tag(line: str) -> str | None:
    """The tag of one `logcat -v threadtime` line, or None for a line not in that shape."""
    m = LOGCAT_TAG.match(line)
    return m.group(1) if m is not None else None


def logcat_lines_of(log: str | None, pid: int) -> list[str]:
    """The lines of a `logcat -v threadtime` dump that process `pid` wrote."""
    out = []
    for line in (log or "").splitlines():
        m = LOGCAT_LINE.match(line)
        if m is not None and int(m.group(1)) == pid:
            out.append(line)
    return out


def qualcomm_npu_evidence(log: str | None, pid: object) -> dict[str, Any]:
    """What process `pid`'s lines of a logcat dump say about the Qualcomm NPU: the
    signatures the dispatch initialised, `npu_signatures` -- those whose own Initialize was
    followed, before the next signature's, by a QNN context -- how many QNN contexts were
    created or reused, the dispatch library it loaded, and whether QNN was loaded and a DSP
    session opened. The dispatch, QNN and dispatch-library lines count under LiteRT's tag
    only (`RUNTIME_TAG`), and no line under the runner's own (`RUNNER_TAG`) counts at all.
    Nothing for a `pid` that is not an int."""
    lines = logcat_lines_of(log, pid) if isinstance(pid, int) else []
    current: str | None = None
    seen: set[str] = set()
    done: set[str] = set()
    contexts = 0
    dispatch: str | None = None
    skel_files: list[str] = []
    skel_opened: set[str] = set()
    qnn_loaded = dsp_session = False
    for line in lines:
        tag = logcat_tag(line)
        if tag is None or tag == RUNNER_TAG:
            continue
        runtime = tag == RUNTIME_TAG
        if runtime and (m := DISPATCH_INIT.search(line)) is not None:
            current = m.group(1)
            seen.add(current)
        elif runtime and QNN_CONTEXT.search(line):
            contexts += 1
            if current is not None:
                done.add(current)
        elif runtime and dispatch is None and (m := QUALCOMM_DISPATCH_LOAD.search(line)):
            dispatch = m.group(1)
        elif runtime and QNN_LOADED.search(line):
            qnn_loaded = True
        elif DSP_SESSION.search(line):
            dsp_session = True
        elif (m := SKEL_FILE.search(line)) is not None:
            if (path := str(PurePosixPath(m.group(1)))) not in skel_files:
                skel_files.append(path)
        elif (m := SKEL_OPENED.search(line)) is not None:
            skel_opened.add(m.group(1))
    return {
        "log_lines": len(lines),
        "qnn_contexts": contexts,
        "dispatch_signatures": sorted(seen),
        "npu_signatures": sorted(done),
        "dispatch_library": dispatch,
        "qnn_loaded": qnn_loaded,
        "dsp_session": dsp_session,
        "skel_files": skel_files,
        "skel_opened": sorted(skel_opened),
    }


def write_npy(path: Path, rows: int, dim: int, data: bytes) -> None:
    """`data` (float32 LE, `rows` x `dim`) as a version 1.0 .npy file numpy.load reads."""
    if len(data) != rows * dim * 4:
        raise ValueError(f"{len(data)} bytes are not {rows} x {dim} float32 values")
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {dim}), }}"
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * (pad % 64) + "\n"
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin1"))
        f.write(data)


def read_output(out_dir: Path, rows: int, npy: Path) -> tuple[dict[str, Any], str | None]:
    """A runner's `run.json` and `vectors.bin` as an engine script's report, with the
    vectors written to `npy`; or the report so far and why it is not usable."""
    run_path = out_dir / RUN_JSON
    if not run_path.is_file():
        return {}, "the runner wrote no run.json"
    try:
        run = json.loads(run_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return {}, f"the runner's run.json could not be read: {exc}"
    if not isinstance(run, dict):
        return {}, "the runner's run.json is not an object"
    if run.get("error"):
        return run, str(run["error"])
    if run.get("schema") != RUN_SCHEMA:
        return run, f"run.json is {run.get('schema')!r}, not {RUN_SCHEMA}"
    dim = run.get("dim")
    if run.get("rows") != rows or not isinstance(dim, int) or dim < 1:
        return run, f"the runner reports {run.get('rows')} rows of {dim} values for {rows} inputs"
    vectors = out_dir / VECTORS
    data = vectors.read_bytes() if vectors.is_file() else b""
    if len(data) != rows * dim * 4:
        return run, f"{VECTORS} holds {len(data)} bytes, not {rows} x {dim} float32 values"
    values = struct.unpack(f"<{rows * dim}f", data)
    for i in range(rows):
        row = values[i * dim : (i + 1) * dim]
        if not all(math.isfinite(x) for x in row):
            return run, f"row {i} of {VECTORS} has a non-finite value"
        if abs(math.sqrt(sum(x * x for x in row)) - 1.0) > 1e-3:
            return run, f"row {i} of {VECTORS} is not L2-normalised"
    raw = run.get("raw_norms")
    worst: float | None = None
    if raw is not None:
        if (
            not isinstance(raw, list)
            or len(raw) != rows
            or not all(isinstance(x, int | float) and math.isfinite(x) for x in raw)
        ):
            return run, f"run.json's raw_norms are not {rows} finite numbers, one per input"
        worst = max((abs(x - 1.0) for x in raw), default=0.0)
        if worst > RAW_NORM_TOLERANCE:
            i = max(range(rows), key=lambda j: abs(raw[j] - 1.0))
            return run, (
                f"the engine's own vector for input {i} has L2 norm {raw[i]}, not 1 within "
                f"{RAW_NORM_TOLERANCE}: the engine did not normalise it"
            )
    write_npy(npy, rows, dim, data)
    ms = [x for x in run.get("ms") or [] if isinstance(x, int | float)]
    report = {
        "rows": rows,
        "dim": dim,
        "seconds": run.get("seconds"),
        "ms_median": round(sorted(ms)[len(ms) // 2], 2) if ms else None,
        "backend": run.get("backend"),
        "vision_backend": run.get("vision_backend"),
        "threads": run.get("threads"),
        "settings": run.get("settings") or {},
        "runtime": run.get("runtime") or {},
        "device_run": {
            k: run.get(k)
            for k in (
                "load_ms",
                "repeat",
                "model",
                "libraries",
                "host",
                "python",
                "native",
                "pid",
                "spec_sha256",
                "run_id",
                "native_files",
            )
        }
        | {"raw_norm_max_deviation": worst},
    }
    return report, None


RUNNER_SCRIPT = r'''
"""litetune's Windows device runner (litetune.device_runner). Standard-library Python 3.10+.

    python -I runner.py spec.json

spec: {model, native, kind: "texts"|"images", prefix, texts | images: [{file, sha256}],
images_dir, vision_tokens, backend, vision_backend, threads, max_input_length, cache_dir,
out_dir, runtime}. Writes out_dir/vectors.bin and out_dir/run.json; exit 0, or 3 with
{"error"} in run.json for a refusal.
"""
import ctypes
import hashlib
import json
import math
import os
import platform
import struct
import sys
import time
import traceback
from ctypes import POINTER, byref, c_bool, c_char_p, c_float, c_int, c_size_t, c_void_p

SCHEMA = "litetune.device-run/1"
REFUSED_EXIT = 3
# Library names hashed outside the runtime's directory: the NPU driver stack the dispatch loads.
STACK_WORDS = ("openvino", "npu", "level_zero", "ze_", "litert", "tbb")


class Refused(Exception):
    pass


# LiteRT-LM's C API 1.x (c/engine.h, c/embedding_engine.h, c/error_reporter.h of v0.21.0, C API
# 1.2.0): every call that can fail returns a LiteRtLmStatusCode, 0 for OK, and hands its result
# through a trailing out-parameter; the message of a failure is litert_lm_get_last_error_message()
# on the same thread. Destructors return void. C API 1.0.0 first came with LiteRT-LM 0.19.0;
# the 0.18.0 library returned handles, NULL on failure, and exported no version.
STATUS = c_int
SIGNATURES = {
    "litert_lm_get_last_error_message": (c_char_p, []),
    "litert_lm_set_min_log_level": (STATUS, [c_int]),
    "litert_lm_embedding_engine_settings_create": (
        STATUS, [c_char_p] * 4 + [POINTER(c_void_p)]),
    "litert_lm_embedding_engine_settings_delete": (None, [c_void_p]),
    "litert_lm_embedding_engine_settings_set_num_threads": (STATUS, [c_void_p, c_int]),
    "litert_lm_embedding_engine_settings_set_cache_dir": (STATUS, [c_void_p, c_char_p]),
    "litert_lm_embedding_engine_settings_set_litert_dispatch_lib_dir": (
        STATUS, [c_void_p, c_char_p]),
    "litert_lm_embedding_engine_settings_set_vision_litert_dispatch_lib_dir": (
        STATUS, [c_void_p, c_char_p]),
    "litert_lm_embedding_engine_settings_set_vision_tokens_per_image": (
        STATUS, [c_void_p, c_int]),
    "litert_lm_embedding_engine_settings_set_max_input_length": (STATUS, [c_void_p, c_int]),
    "litert_lm_embedding_engine_create": (STATUS, [c_void_p, POINTER(c_void_p)]),
    "litert_lm_embedding_engine_delete": (None, [c_void_p]),
    "litert_lm_embedding_options_create": (STATUS, [POINTER(c_void_p)]),
    "litert_lm_embedding_options_delete": (None, [c_void_p]),
    "litert_lm_embedding_options_set_normalize": (STATUS, [c_void_p, c_bool]),
    "litert_lm_embedding_options_set_insert_special_tokens": (STATUS, [c_void_p, c_bool]),
    "litert_lm_embedding_options_set_input_overflow_strategy": (STATUS, [c_void_p, c_int]),
    "litert_lm_input_data_create": (
        STATUS, [c_int, c_void_p, c_size_t, POINTER(c_void_p)]),
    "litert_lm_input_data_delete": (None, [c_void_p]),
    "litert_lm_embedding_engine_compute_embedding": (
        STATUS, [c_void_p, POINTER(c_void_p), c_size_t, c_void_p, POINTER(c_void_p)]),
    "litert_lm_embedding_response_delete": (None, [c_void_p]),
    "litert_lm_embedding_response_get_size": (STATUS, [c_void_p, POINTER(c_size_t)]),
    "litert_lm_embedding_response_get_values": (
        STATUS, [c_void_p, POINTER(POINTER(c_float))]),
}
OK = 0
# The C API major every signature above is written for. A library of another major is
# ABI-incompatible, and one older than 1.0.0 does not export litert_lm_get_api_version at all
# (c/engine.h). As the Android shims, the minor is not checked: every call here is of 1.0.0.
API_MAJOR = 1
# EmbeddingOptions.input_overflow_strategy: 2 is kLiteRtLmInputOverflowStrategyError, as the
# harnesses set it.
OVERFLOW_ERROR = 2
# kLiteRtLmInputDataTypeText and kLiteRtLmInputDataTypeImage.
INPUT_TEXT, INPUT_IMAGE = 0, 1
# kLiteRtLmLogSeverityVerbose: the dispatch's INFO lines are the NPU evidence.
LOG_VERBOSE = 0


def api_version(lib):
    """The library's C API version as "major.minor.patch", checked before any other call.
    Raises Refused for a library without one, or of another major."""
    try:
        f = lib.litert_lm_get_api_version
    except AttributeError:
        raise Refused("missing symbol litert_lm_get_api_version: the library's C API "
                      "predates 1.0.0") from None
    f.restype, f.argtypes = STATUS, [POINTER(c_int)] * 3
    major, minor, patch = c_int(-1), c_int(-1), c_int(-1)
    status = f(byref(major), byref(minor), byref(patch))
    if status != OK:
        raise Refused(f"get_api_version failed (status {status})")
    found = f"{major.value}.{minor.value}.{patch.value}"
    if major.value != API_MAJOR:
        raise Refused(f"the library's C API is {found}, not {API_MAJOR}.x")
    return found


def load_api(native):
    os.add_dll_directory(native)
    os.environ["PATH"] = native + os.pathsep + os.environ.get("PATH", "")
    lib = ctypes.CDLL(os.path.join(native, "LiteRtLm.dll"))
    api_version(lib)
    for name, (res, args) in SIGNATURES.items():
        try:
            f = getattr(lib, name)
        except AttributeError:
            raise Refused(f"missing symbol {name}") from None
        f.restype, f.argtypes = res, args
    return lib


def check(lib, status, call):
    """Nothing when `status` is OK; otherwise Refused, naming the call, the status and the
    runtime's message for it."""
    if status == OK:
        return
    why = lib.litert_lm_get_last_error_message()
    why = why.decode("utf-8", "replace") if isinstance(why, bytes) else ""
    raise Refused(f"{call} failed (status {status})" + (f": {why}" if why else ""))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def watched_library(path, native, watched):
    """Whether a module at `path` is one the run lists: from `native`, named in `watched`
    (lower case), or named like the NPU stack."""
    name = os.path.basename(path).lower()
    root = os.path.normcase(os.path.abspath(native))
    mine = os.path.normcase(os.path.abspath(path)).startswith(root + os.sep)
    return mine or name in watched or any(w in name for w in STACK_WORDS)


def loaded_libraries(native, watched=()):
    """Every module loaded into this process from `native`, named like the NPU stack, or
    named in `watched` (the native archive's files, wherever they were loaded from): path,
    bytes, sha256. Empty where the process cannot list its modules (not Windows)."""
    watched = {w.lower() for w in watched}
    if os.name != "nt":
        return []
    psapi, kernel32 = ctypes.WinDLL("psapi"), ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = c_void_p
    psapi.EnumProcessModules.argtypes = [c_void_p, POINTER(c_void_p), ctypes.c_ulong,
                                         POINTER(ctypes.c_ulong)]
    psapi.GetModuleFileNameExW.argtypes = [c_void_p, c_void_p, ctypes.c_wchar_p, ctypes.c_ulong]
    proc = kernel32.GetCurrentProcess()
    count = 1024
    mods = (c_void_p * count)()
    needed = ctypes.c_ulong()
    if not psapi.EnumProcessModules(proc, mods, ctypes.sizeof(mods), ctypes.byref(needed)):
        return []
    out = []
    for i in range(min(count, needed.value // ctypes.sizeof(c_void_p))):
        buf = ctypes.create_unicode_buffer(1024)
        psapi.GetModuleFileNameExW(proc, mods[i], buf, 1024)
        path = buf.value
        if watched_library(path, native, watched):
            try:
                out.append({"path": path, "bytes": os.path.getsize(path),
                            "sha256": sha256_file(path)})
            except OSError as exc:
                out.append({"path": path, "error": str(exc)})
    return sorted(out, key=lambda x: x["path"].lower())


def normalised(values):
    """`values` divided by their norm in float64, or None when a value is not finite or the
    norm is not positive."""
    if not all(math.isfinite(x) for x in values):
        return None
    norm = math.sqrt(sum(x * x for x in values))
    if not (math.isfinite(norm) and norm > 0):
        return None
    return [x / norm for x in values]


def picture(images_dir, item):
    path = os.path.join(images_dir, item["file"])
    with open(path, "rb") as f:
        data = f.read()
    found = hashlib.sha256(data).hexdigest()
    if found != item["sha256"]:
        raise Refused(f"{item['file']} hashes to {found}, not the {item['sha256']} its row names")
    return data


def embed_one(lib, engine, opt, i, kind_code, data):
    """Input `i`'s embedding as a list of floats. Raises Refused when the engine refuses it or
    gives no values."""
    inp = c_void_p()
    try:
        check(lib, lib.litert_lm_input_data_create(kind_code, data, len(data), byref(inp)),
              "input_data_create")
    except Refused as exc:
        raise Refused(f"the engine refused input {i}: {exc}") from None
    r = c_void_p()
    try:
        arr = (c_void_p * 1)(inp)
        status = lib.litert_lm_embedding_engine_compute_embedding(engine, arr, 1, opt, byref(r))
    finally:
        lib.litert_lm_input_data_delete(inp)
    try:
        check(lib, status, "compute_embedding")
        n, values = c_size_t(0), POINTER(c_float)()
        check(lib, lib.litert_lm_embedding_response_get_size(r, byref(n)),
              "embedding_response_get_size")
        check(lib, lib.litert_lm_embedding_response_get_values(r, byref(values)),
              "embedding_response_get_values")
        # A successful response with no values is not an embedding (as the Android shim).
        if n.value == 0:
            raise Refused("embedding_response_get_size gave 0 values")
        if not values:
            raise Refused("embedding_response_get_values gave no array")
        return list(values[:n.value])
    except Refused as exc:
        raise Refused(f"the engine refused input {i}: {exc}") from None
    finally:
        lib.litert_lm_embedding_response_delete(r)


def embed_all(spec, lib, engine, opt, report):
    """Every input embedded, the first one twice before the run (`repeat`): the rows as
    float32 bytes, their dimension and each input's milliseconds."""
    if spec["kind"] == "images":
        items = spec["images"]

        def given(i):
            return INPUT_IMAGE, picture(spec["images_dir"], items[i])
    else:
        items = spec["texts"]

        def given(i):
            return INPUT_TEXT, (spec["prefix"] + items[i]).encode("utf-8")

    times, rows, dim = [], [], None
    if items:
        code, data = given(0)
        t = time.perf_counter()
        first = embed_one(lib, engine, opt, 0, code, data)
        first_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        second = embed_one(lib, engine, opt, 0, code, data)
        report["repeat"] = {"first_ms": round(first_ms, 3),
                            "second_ms": round((time.perf_counter() - t) * 1000, 3),
                            "identical": first == second}
    for i in range(len(items)):
        code, data = given(i)
        t = time.perf_counter()
        values = embed_one(lib, engine, opt, i, code, data)
        times.append(round((time.perf_counter() - t) * 1000, 3))
        unit = normalised(values)
        if unit is None:
            raise Refused(f"input {i}'s vector has a non-finite value or a zero norm")
        if dim is None:
            dim = len(unit)
        elif len(unit) != dim:
            raise Refused(f"input {i}'s vector has {len(unit)} values, not {dim}")
        rows.append(struct.pack(f"<{dim}f", *unit))
    return rows, dim, times


def run(spec, lib, out_dir, report):
    kind, backend = spec["kind"], spec["backend"]
    if kind not in ("texts", "images"):
        # Anything else would be read as texts below (`given`).
        raise Refused(f"the runner embeds texts or images, not {kind!r}")
    vision = spec.get("vision_backend") or backend
    native = spec["native"]
    report.update({
        "schema": SCHEMA, "kind": kind, "backend": backend,
        "vision_backend": vision if kind == "images" else None,
        "threads": spec.get("threads") if backend == "cpu" else None,
        "native": native, "runtime": spec.get("runtime") or {},
        "host": {"node": platform.node(), "processor": platform.processor(),
                 "platform": platform.platform()},
        "python": platform.python_version(),
    })
    model = spec["model"]
    report["model"] = {"path": model, "bytes": os.path.getsize(model), "sha256": sha256_file(model)}
    settings = {"max_input_length": spec["max_input_length"], "normalize": True,
                "insert_special_tokens": True, "input_overflow_strategy": "ERROR",
                "cache_dir": spec["cache_dir"]}
    report["c_api_version"] = api_version(lib)
    check(lib, lib.litert_lm_set_min_log_level(LOG_VERBOSE), "set_min_log_level")
    started = time.perf_counter()
    st = c_void_p()
    check(lib, lib.litert_lm_embedding_engine_settings_create(
        model.encode(), backend.encode(), vision.encode() if kind == "images" else None, None,
        byref(st)), "embedding_engine_settings_create")
    engine = c_void_p()
    try:
        if backend == "cpu":
            check(lib, lib.litert_lm_embedding_engine_settings_set_num_threads(
                st, spec["threads"]), "settings_set_num_threads")
        check(lib, lib.litert_lm_embedding_engine_settings_set_cache_dir(
            st, spec["cache_dir"].encode()), "settings_set_cache_dir")
        if "npu" in (backend, vision if kind == "images" else backend):
            check(lib, lib.litert_lm_embedding_engine_settings_set_litert_dispatch_lib_dir(
                st, native.encode()), "settings_set_litert_dispatch_lib_dir")
        if kind == "images":
            if vision == "npu":
                check(lib,
                      lib.litert_lm_embedding_engine_settings_set_vision_litert_dispatch_lib_dir(
                          st, native.encode()), "settings_set_vision_litert_dispatch_lib_dir")
            check(lib, lib.litert_lm_embedding_engine_settings_set_vision_tokens_per_image(
                st, spec["vision_tokens"]), "settings_set_vision_tokens_per_image")
            settings["vision_tokens_per_image"] = spec["vision_tokens"]
        check(lib, lib.litert_lm_embedding_engine_settings_set_max_input_length(
            st, spec["max_input_length"]), "settings_set_max_input_length")
        status = lib.litert_lm_embedding_engine_create(st, byref(engine))
    finally:
        lib.litert_lm_embedding_engine_settings_delete(st)
    report["load_ms"] = round((time.perf_counter() - started) * 1000, 1)
    report["settings"] = settings
    check(lib, status, "embedding_engine_create")
    opt = c_void_p()
    try:
        check(lib, lib.litert_lm_embedding_options_create(byref(opt)),
              "embedding_options_create")
        check(lib, lib.litert_lm_embedding_options_set_normalize(opt, True),
              "embedding_options_set_normalize")
        check(lib, lib.litert_lm_embedding_options_set_insert_special_tokens(opt, True),
              "embedding_options_set_insert_special_tokens")
        check(lib, lib.litert_lm_embedding_options_set_input_overflow_strategy(
            opt, OVERFLOW_ERROR), "embedding_options_set_input_overflow_strategy")
        rows, dim, times = embed_all(spec, lib, engine, opt, report)
        # While the engine is alive, as the Android runner lists them: deleting it may
        # unload the dispatch and the NPU stack it loaded.
        report["libraries"] = loaded_libraries(native, spec.get("native_files") or ())
    finally:
        # Both destructors take NULL (c/error_reporter.h: the *_delete functions).
        lib.litert_lm_embedding_options_delete(opt)
        lib.litert_lm_embedding_engine_delete(engine)
    with open(os.path.join(out_dir, "vectors.bin"), "wb") as f:
        for row in rows:
            f.write(row)
    report.update({"rows": len(rows), "dim": dim or 0, "ms": times,
                   "seconds": round(time.perf_counter() - started, 1)})


def main(argv, load=load_api):
    with open(argv[1], encoding="utf-8") as f:
        spec = json.load(f)
    out_dir = spec["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(spec["cache_dir"], exist_ok=True)
    report = {}
    code = 0
    try:
        run(spec, load(spec["native"]), out_dir, report)
    except Refused as exc:
        report["error"], code = str(exc), REFUSED_EXIT
    except Exception as exc:  # recorded in run.json
        tail = "".join(traceback.format_exc().splitlines(keepends=True)[-6:])
        report["error"], code = f"{type(exc).__name__}: {exc}\n{tail}", 2
    if code:
        try:
            os.remove(os.path.join(out_dir, "vectors.bin"))
        except OSError:
            pass
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''
