"""Stand-ins for adb, a phone and the runner APK build.

`FakeAdb` is what `npu_qualcomm` calls instead of `subprocess.run`: it reads the argv
litetune builds (`adb devices`, `adb -s <serial> ...`) and answers as adb does, the phone's
storage a local directory. `am instrument` runs `emulate_runner`, which writes what the
Android runner writes (`device_runner`'s contract) and logs, under the runner's process id,
the logcat lines the measured NPU runs logged for each signature
(tests/fixtures/qualcomm-npu-logcat). So the commands litetune sends and everything it reads
back are the real thing; only adb, the phone and the runtime are not.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shlex
import shutil
import struct
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from litetune import npu_qualcomm

NATIVE_DIR = "/data/app/~~abc==/dev.litetune.runner-def==/lib/arm64"
PID = 16591

# The APK's libraries as the fake build reports them; the fake phone loads these bytes.
APK_LIBRARIES: dict[str, str] = {
    name: hashlib.sha256(name.encode()).hexdigest()
    for name in (
        "libLiteRtLm.so",
        "libLiteRtDispatch_Qualcomm.so",
        "libQnnHtp.so",
        "libQnnSystem.so",
        "libQnnHtpV79Stub.so",
        "libQnnHtpV79Skel.so",
        "liblitetune_runner_capi.so",
    )
}


def fake_build(root: Path) -> Callable[..., npu_qualcomm.RunnerApks]:
    """A `build_runner` that writes two stand-in APKs under `root` and counts its calls."""
    calls: list[int] = []

    def build(**_kwargs: Any) -> npu_qualcomm.RunnerApks:
        calls.append(1)
        root.mkdir(parents=True, exist_ok=True)
        (root / "app.apk").write_bytes(b"app")
        (root / "test.apk").write_bytes(b"test")
        return npu_qualcomm.RunnerApks(
            root / "app.apk", root / "test.apk", "k" * 64, dict(APK_LIBRARIES), {"built_now": True}
        )

    build.calls = calls  # type: ignore[attr-defined]
    return build


def _line(pid: int, tag: str, message: str) -> str:
    return f"10-31 04:43:15.342 {pid:5d} {pid + 15:5d} I {tag:<8}: {message}\n"


def npu_logcat(
    spec: dict[str, Any],
    pid: int = PID,
    skip: tuple[str, ...] = (),
    no_context: tuple[str, ...] = (),
    skel: str | None = f"{NATIVE_DIR}/./libQnnHtpV79Skel.so",
    skel_opened: str | None = "libQnnHtpV79Skel.so",
) -> str:
    """The logcat lines a run of `spec` on the NPU logs, as the measured runs did: the
    dispatch library loaded from the APK, QNN loaded, the DSP session, then per signature its
    Initialize and a QNN context; plus a line of another process. `skip`: signatures with
    neither line; `no_context`: signatures with their Initialize and no QNN context; `skel`,
    `skel_opened`: FastRPC's lines for the HTP Skel the DSP read and opened, None for none."""
    signatures = ["encoder_1x128", "encoder_1x256", "encoder_1x512", "encoder_1x1024"]
    # An LLM bundle `convert litertlm --npu` wrote, in the order a measured phone run logged them
    # (docs/research/2026-11-01-npu-all-models, litetune-r4): four signatures on the NPU, the
    # rope and cache-update ones initialised with no QNN context.
    on_cpu: tuple[str, ...] = ()
    if spec["kind"] == "generate":
        signatures = [
            "prefill_128",
            "decode",
            "prefill_rope_128",
            "decode_rope",
            "prefill_mask_128",
            "decode_mask",
            "prefill_cache_update_128",
            "decode_cache_update",
        ]
        on_cpu = (
            "prefill_rope_128",
            "decode_rope",
            "prefill_cache_update_128",
            "decode_cache_update",
        )
        no_context = (*no_context, *on_cpu)
    if spec["kind"] == "images":
        signatures.insert(0, f"vision_{spec['vision_tokens']}")
    text = _line(2343, "ActivityManager", f"Start proc {pid}:dev.litetune.runner/u0a358")
    text += _line(
        pid,
        "litert",
        "[litert_dispatch.cc:186] Loading shared library: "
        f"{NATIVE_DIR}/libLiteRtDispatch_Qualcomm.so",
    )
    text += _line(pid, "litert", "[qnn_manager.cc:200] Loaded qnn shared library")
    text += _line(
        pid,
        "dev.litetune.runner",
        "vendor/qcom/proprietary/adsprpc/src/fastrpc_apps_user.c:3948: Created user PD on "
        "domain 3, dbg_trace 0x0",
    )
    if skel is not None:
        text += _line(
            pid,
            "dev.litetune.runner",
            "vendor/qcom/proprietary/adsprpc/src/apps_std_imp.c:1160: Successfully opened file "
            + skel,
        )
    if skel_opened is not None:
        text += _line(
            pid,
            "dev.litetune.runner",
            "vendor/qcom/proprietary/adsprpc/src/fastrpc_apps_user.c:1800: remote_handle64_open: "
            f"opened handle 0xb40000741c029fd0 (remote 0x2d2f40) for file:///{skel_opened}"
            "?qnn_2_50_0_skel_handle_invoke",
        )
    for i, s in enumerate(signatures):
        if s in skip:
            continue
        text += _line(pid, "litert", f"[dispatch_delegate.cc:128] DispatchDelegate::Initialize {s}")
        if s in no_context:
            continue
        how = "Creating new" if i == 0 else "Reusing cached"
        text += _line(
            pid,
            "litert",
            f"[litert_dispatch_device_context.cc:248] {how} QNN context for bytecode "
            "0x755ee40ed0 (size 169590784)",
        )
    return text


@dataclass
class FakeAdb:
    """adb and one phone. `root` is the phone's storage; `serial` is the phone every
    `adb -s` call must name."""

    root: Path
    vectors_for: Callable[[bytes, int], list[float]]
    serial: str = "R5CX0001"
    # What `adb devices` lists, serial -> state; None lists only `serial`, ready to use.
    listed: dict[str, str] | None = None
    # Lines `adb devices` prints before its list (adb's daemon notices).
    devices_notice: str = ""
    # Raised by `adb devices` instead of answering (a timeout, adb not starting).
    devices_raise: BaseException | None = None
    # How many times `adb devices` was run.
    device_lists: int = 0
    props: dict[str, str] = field(
        default_factory=lambda: {
            "ro.product.model": "SM-S938U1",
            "ro.soc.manufacturer": "QTI",
            "ro.soc.model": "SM8750",
            "ro.product.cpu.abi": "arm64-v8a",
            "ro.build.version.sdk": "35",
            "ro.build.fingerprint": "samsung/pa3quew/pa3q:15/AP3A/S938U1:user/release-keys",
        }
    )
    # argv (after `adb -s <serial>`) of every call, in order.
    calls: list[list[str]] = field(default_factory=list)
    installed: list[str] = field(default_factory=list)
    pushes: list[str] = field(default_factory=list)
    ran: list[str] = field(default_factory=list)
    # Per side (out_name): the logcat the run leaves; default `npu_logcat`.
    logcat_for: dict[str, str] = field(default_factory=dict)
    # Per side: libraries the runner lists as (directory, name, sha256); default the APK's.
    libraries_for: dict[str, list[tuple[str, str, str]]] = field(default_factory=dict)
    # A first input whose second embedding differs, per side.
    drift: set[str] = field(default_factory=set)
    # The runner's own refusal, per side.
    runner_error: dict[str, str] = field(default_factory=dict)
    # Sides whose runner process dies before it writes anything.
    silent: set[str] = field(default_factory=set)
    # Calls that fail: the first argv word (or "shell:<first word of the command>") -> stderr.
    fail: dict[str, str] = field(default_factory=dict)
    # Files whose pull fails, by name.
    fail_pull: set[str] = field(default_factory=set)
    instrument_output: str = "INSTRUMENTATION_STATUS_CODE: 0\nOK (1 test)\n"
    # APK paths whose install commits on the phone and then times out on the host.
    install_then_timeout: set[str] = field(default_factory=set)
    # Packages installed on the phone, by name; what `pm list packages` lists.
    packages: set[str] = field(default_factory=set)
    # Sides whose engine output is not unit length (the engine stopped normalising).
    unnormalised: set[str] = field(default_factory=set)
    # Per side: the native directory's files the runner lists, as (name, sha256).
    native_files_for: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    # An LLM run (`generate`): the reply message to a prompt, or None for no reply, given the
    # mode's constrained flag; and what the runtime logs while it fails to reply.
    reply_for: Callable[[str, bool], dict[str, Any] | None] | None = None
    no_reply_log: str = "E0000 00:00:00.000000 1 conversation.cc:1] Failed to parse tool calls"
    # What the runner writes for a send that got no reply: the call, its status and, from
    # LiteRT-LM 0.21.0, the runtime's last error message (llm_shim.cpp `ok`).
    send_error: str = "send_message failed (status 13): Failed to parse tool calls"
    # Per side: the runtime refuses to create any conversation, with this reason (the runner
    # then refuses the run); per (side, prompt): it refuses that prompt's conversation only.
    conversation_refused: dict[str, str] = field(default_factory=dict)
    prompt_conversation_refused: dict[tuple[str, int], str] = field(default_factory=dict)
    # Per side: the run.json and generations.jsonl rewritten before litetune pulls them.
    report_hook: dict[str, Callable[[dict[str, Any]], None]] = field(default_factory=dict)
    rows_hook: dict[str, Callable[[list[dict[str, Any]]], None]] = field(default_factory=dict)
    # Per side: the benchmark the runtime gives for every prompt; default one prefill turn.
    benchmark_for: dict[str, Any] = field(default_factory=dict)
    # Every `am instrument` timeout litetune passed, in order.
    instrument_timeouts: list[Any] = field(default_factory=list)
    # Per side: tokens the runtime prefilled beyond the rendering's own (a BOS it added).
    extra_prefill: dict[str, int] = field(default_factory=dict)
    # Per side: prefill turns the runtime runs after the prompt's own, as on the NPU after a
    # thinking model's thought channel closes.
    later_prefills: dict[str, list[int]] = field(default_factory=dict)
    _log: str = ""

    def path(self, remote: str) -> Path:
        """Where a path on the phone (POSIX, absolute) is kept under `root` on any host."""
        return self.root.joinpath(*PurePosixPath(remote).parts[1:])

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if argv[1:] == ["devices"]:
            return self._devices(argv)
        assert argv[1:3] == ["-s", self.serial], argv
        args = list(argv[3:])
        self.calls.append(args)
        if args[0] == "shell" and args[1].startswith("am instrument"):
            self.instrument_timeouts.append(kwargs.get("timeout"))
        word = args[0] if args[0] != "shell" else "shell:" + args[1].split()[0]
        if word in self.fail:
            return subprocess.CompletedProcess(argv, 1, "", self.fail[word])
        try:
            out = self._answer(args)
        except _TimedOut as exc:
            raise subprocess.TimeoutExpired(argv, kwargs.get("timeout", 0)) from exc
        except _Failed as exc:
            return subprocess.CompletedProcess(argv, 1, "", str(exc))
        return subprocess.CompletedProcess(argv, 0, out, "")

    def _devices(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        """`adb devices`, in adb's own output format."""
        self.device_lists += 1
        if self.devices_raise is not None:
            raise self.devices_raise
        if "devices" in self.fail:
            return subprocess.CompletedProcess(argv, 1, "", self.fail["devices"])
        listed = {self.serial: "device"} if self.listed is None else self.listed
        out = (
            self.devices_notice
            + "List of devices attached\n"
            + "".join(f"{s}\t{st}\n" for s, st in listed.items())
        )
        return subprocess.CompletedProcess(argv, 0, out + "\n", "")

    def _answer(self, args: list[str]) -> str:
        cmd = args[0]
        if cmd == "install":
            package = (
                npu_qualcomm.TEST_PACKAGE
                if Path(args[-1]).name == "test.apk"
                else npu_qualcomm.PACKAGE
            )
            if package in self.packages and "-r" not in args:
                # As `pm install` answers without -r (adb exits 1).
                raise _Failed(
                    f"adb: failed to install {args[-1]}: Failure [INSTALL_FAILED_ALREADY_EXISTS: "
                    f"Attempt to re-install {package} without first uninstalling.]"
                )
            self.installed.append(Path(args[-1]).name)
            self.packages.add(package)
            if args[-1] in self.install_then_timeout:
                raise _TimedOut(args[-1])
            return "Performing Streamed Install\nSuccess\n"
        if cmd == "uninstall":
            self.installed.append(f"-{args[1]}")
            self.packages.discard(args[1])
            return "Success\n"
        if cmd == "push":
            local, remote = args[1], args[2]
            self.pushes.append(remote)
            if local.endswith("/."):
                dest = self.path(remote)
                dest.mkdir(parents=True, exist_ok=True)
                for f in Path(local[:-2]).iterdir():
                    shutil.copyfile(f, dest / f.name)
            else:
                self.path(remote).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local, self.path(remote))
            return "1 file pushed\n"
        if cmd == "pull":
            remote, local = args[1], args[2]
            if Path(remote).name in self.fail_pull or not self.path(remote).is_file():
                raise _Failed(f"adb: error: failed to stat remote object '{remote}'")
            shutil.copyfile(self.path(remote), local)
            return "1 file pulled\n"
        if cmd == "logcat":
            if args[1] == "-c":
                self._log = ""
                return ""
            return self._log
        if cmd == "shell":
            return self._shell(args[1])
        raise AssertionError(f"unexpected adb call {args}")

    def _shell(self, command: str) -> str:
        if m := re.match(r"if mkdir (\S+) 2>/dev/null; then echo (.+?) > \S+/owner", command):
            lock = self.path(shlex.split(m.group(1))[0])
            if lock.exists():
                owner = lock / "owner"
                return "held\n" + (owner.read_text() if owner.is_file() else "")
            lock.mkdir(parents=True)
            (lock / "owner").write_text(shlex.split(m.group(2))[0] + "\n")
            return "taken\n"
        if m := re.match(
            r"if \[ \"\$\(cut -d ' ' -f 1 (\S+)/owner 2>/dev/null\)\" = (\S+) \]", command
        ):
            lock = self.path(shlex.split(m.group(1))[0])
            owner = lock / "owner"
            if owner.is_file() and owner.read_text().split()[0] == m.group(2):
                shutil.rmtree(lock)
                return "released\n"
            return "other\n"
        if command.startswith("pm list packages "):
            prefix = command.split()[-1]
            return "".join(f"package:{p}\n" for p in sorted(self.packages) if p.startswith(prefix))
        words = shlex.split(command.replace(";", " ; "))
        if command.startswith("echo ro."):
            return "".join(f"{p}={self.props.get(p, '')}\n" for p in npu_qualcomm._PROPS)
        if words[:2] == ["mkdir", "-p"]:
            self.path(words[2]).mkdir(parents=True, exist_ok=True)
            return ""
        if words[:3] == ["if", "[", "-f"]:
            p = self.path(words[3])
            if not p.is_file():
                return "absent\n"
            data = p.read_bytes()
            return f"{len(data)}\n{hashlib.sha256(data).hexdigest()}  {words[3]}\n"
        if words[:3] == ["if", "[", "-e"]:
            return "left\n" if self.path(words[3]).exists() else "gone\n"
        if words[:3] == ["rm", "-r", "-f"]:
            p = self.path(words[3])
            if p.exists():
                shutil.rmtree(p)
            return ""
        if words[:2] == ["am", "instrument"]:
            spec_path = words[words.index("spec") + 1] if "spec" in words else None
            assert words[words.index("-e") + 1] == "class"
            assert words[-1] == npu_qualcomm.INSTRUMENTATION
            assert spec_path is not None
            spec = json.loads(self.path(spec_path).read_text(encoding="utf-8"))
            side = spec["out_name"].rsplit("-", 3)[0]
            self.ran.append(side)
            self._log += self.logcat_for.get(side, npu_logcat(spec))
            if side not in self.silent:
                if spec["kind"] == "generate":
                    self._log += emulate_generate(self, spec)
                else:
                    emulate_runner(self, spec)
            return self.instrument_output
        raise AssertionError(f"unexpected shell command {command!r}")


class _Failed(Exception):
    pass


class _TimedOut(Exception):
    pass


def emulate_runner(phone: FakeAdb, spec: dict[str, Any]) -> None:
    """What DeviceRunTest writes for `spec`: run.json and vectors.bin in its out directory."""
    out_name = spec["out_name"]
    name = out_name.rsplit("-", 3)[0]  # the side: `<side>-<run id>`
    out = phone.path(f"{npu_qualcomm.OUT_DIR}/{out_name}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    model = phone.path(spec["model"]).read_bytes()
    spec_path = phone.path(f"{PurePosixPath(spec['model']).parent}/spec-{name}.json")
    report: dict[str, Any] = {
        "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        "run_id": spec["run_id"],
        "schema": "litetune.device-run/1",
        "kind": spec["kind"],
        "backend": spec["backend"],
        "vision_backend": spec.get("vision_backend"),
        "threads": None,
        "native": NATIVE_DIR,
        "runtime": spec["runtime"],
        "pid": PID,
        "host": {"model": phone.props["ro.product.model"], "soc_model": "SM8750"},
        "model": {
            "path": spec["model"],
            "bytes": len(model),
            "sha256": hashlib.sha256(model).hexdigest(),
        },
        "settings": {"max_input_length": spec["max_input_length"]},
        "load_ms": 1100.0,
    }
    if name in phone.runner_error:
        report["error"] = phone.runner_error[name]
        (out / "run.json").write_text(json.dumps(report), encoding="utf-8")
        return
    if spec["kind"] == "images":
        inputs = [
            (1, phone.path(f"{spec['images_dir']}/{item['file']}").read_bytes())
            for item in spec["images"]
        ]
    else:
        inputs = [(0, (spec["prefix"] + t).encode("utf-8")) for t in spec["texts"]]

    def engine(data: bytes, kind: int) -> list[float]:
        """What the engine returns: normalised, as it is asked to, unless told otherwise."""
        v = phone.vectors_for(data, kind)
        if name in phone.unnormalised:
            return v
        norm = math.sqrt(sum(x * x for x in v))
        return [x / norm for x in v]

    first = engine(inputs[0][1], inputs[0][0])
    second = list(first)
    if name in phone.drift:
        second[0] += 1e-3
    report["repeat"] = {"first_ms": 70.0, "second_ms": 69.0, "identical": first == second}
    rows = b""
    dim = 0
    raw_norms = []
    for kind, data in inputs:
        v = engine(data, kind)
        norm = math.sqrt(sum(x * x for x in v))
        raw_norms.append(norm)
        dim = len(v)
        rows += struct.pack(f"<{dim}f", *(x / norm for x in v))
    (out / "vectors.bin").write_bytes(rows)
    report |= {
        "rows": len(inputs),
        "dim": dim,
        "ms": [70.0] * len(inputs),
        "seconds": 1.0,
        "raw_norms": raw_norms,
        "native_files": [
            {"name": n, "bytes": 1, "sha256": sha}
            for n, sha in phone.native_files_for.get(name, list(APK_LIBRARIES.items()))
        ],
        "libraries": [
            {"path": f"{d}/{n}", "bytes": 1, "sha256": sha}
            for d, n, sha in phone.libraries_for.get(
                name, [(NATIVE_DIR, n, sha) for n, sha in APK_LIBRARIES.items()]
            )
        ],
    }
    (out / "run.json").write_text(json.dumps(report), encoding="utf-8")


def fake_render(prompt: str) -> str:
    """The rendering the fake runtime gives a first turn: a template around the text."""
    return f"<bos><start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"


def fake_ids(rendered: str) -> list[int]:
    """The fake tokenizer: one id per whitespace-separated word, after the BOS id 2."""
    return [2, *(len(word) for word in rendered.removeprefix("<bos>").split())]


def emulate_generate(phone: FakeAdb, spec: dict[str, Any]) -> str:
    """What DeviceRunTest's `generate` writes for `spec`: run.json and generations.jsonl in its
    out directory. Returns the logcat lines the runner writes around each prompt."""
    out_name = spec["out_name"]
    name = out_name.rsplit("-", 3)[0]
    out = phone.path(f"{npu_qualcomm.OUT_DIR}/{out_name}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    model = phone.path(spec["model"]).read_bytes()
    spec_path = phone.path(f"{PurePosixPath(spec['model']).parent}/spec-{name}.json")
    report: dict[str, Any] = {
        "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        "run_id": spec["run_id"],
        "schema": "litetune.device-run/1",
        "kind": "generate",
        "backend": spec["backend"],
        "native": NATIVE_DIR,
        "runtime": spec["runtime"],
        "pid": PID,
        "host": {"model": phone.props["ro.product.model"], "soc_model": "SM8750"},
        "model": {
            "path": spec["model"],
            "bytes": len(model),
            "sha256": hashlib.sha256(model).hexdigest(),
        },
        "settings": {"max_num_tokens": spec["max_num_tokens"]},
        "load_ms": 900.0,
        # `fake_ids` puts the start token 2 first, as a session does.
        "start_token": 2,
        "session_prefix_tokens": 1,
    }
    if name in phone.runner_error or name in phone.conversation_refused:
        if name in phone.conversation_refused:
            report["conversation_refused"] = phone.conversation_refused[name]
            report["error"] = (
                "the runtime did not create a conversation: " + phone.conversation_refused[name]
            )
        else:
            report["error"] = phone.runner_error[name]
        (out / "run.json").write_text(json.dumps(report), encoding="utf-8")
        return ""
    assert isinstance(spec["constrained"], bool)
    tools = None if spec["tools_json"] is None else json.loads(spec["tools_json"])
    assert tools is None or isinstance(tools, list)
    log = ""
    rows = []
    for i, prompt in enumerate(spec["prompts"]):
        rendered = fake_render(prompt)
        ids = fake_ids(rendered)
        log += _line(PID, "litetune-runner", f"{spec['mark']} started prompt {i}")
        refused = phone.prompt_conversation_refused.get((name, i))
        reply = (
            None
            if refused
            else (phone.reply_for or (lambda p, c: None))(prompt, spec["constrained"])
        )
        if reply is None and not refused:
            log += _line(PID, "litert", phone.no_reply_log)
        log += _line(PID, "litetune-runner", f"{spec['mark']} finished prompt {i}")
        prefill = len(ids) + phone.extra_prefill.get(name, 0)
        rows.append(
            {
                "index": i,
                "rendered": rendered,
                "ids": ids,
                "render_error": None,
                "reply": None if reply is None else json.dumps(reply),
                "conversation_error": refused,
                "send_error": None if refused or reply is not None else phone.send_error,
                "ms": 100.0 + i,
                "benchmark": None
                if refused
                else phone.benchmark_for.get(
                    name,
                    {
                        "prefill": [
                            {"tokens": tokens, "tps": 1.0}
                            for tokens in [prefill, *phone.later_prefills.get(name, [])]
                        ]
                    },
                ),
                "benchmark_error": None,
            }
        )
    if name in phone.rows_hook:
        phone.rows_hook[name](rows)
    (out / "generations.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    report |= {
        "rows": len(rows),
        "ms": [r["ms"] for r in rows],
        "seconds": 1.0,
        "native_files": [
            {"name": n, "bytes": 1, "sha256": sha}
            for n, sha in phone.native_files_for.get(name, list(APK_LIBRARIES.items()))
        ],
        "libraries": [
            {"path": f"{d}/{n}", "bytes": 1, "sha256": sha}
            for d, n, sha in phone.libraries_for.get(
                name, [(NATIVE_DIR, n, sha) for n, sha in APK_LIBRARIES.items()]
            )
        ],
    }
    if name in phone.report_hook:
        phone.report_hook[name](report)
    (out / "run.json").write_text(json.dumps(report), encoding="utf-8")
    return log
