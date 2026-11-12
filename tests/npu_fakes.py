"""Stand-ins for the Windows NPU box and the C API the device runner calls.

`FakeBox` is `ssh_box.WindowsBox` with the box a local directory: its "remote" paths are local
ones, a download writes the bytes it is told to, and `run_console` runs the real
`device_runner.RUNNER_SCRIPT` for each side the command file names, in this process, over
`FakeLib` instead of LiteRtLm.dll. So everything litetune writes for the box and reads back
from it is the real thing; only ssh, PsExec and the runtime are not.

`FakeLib` answers the C API calls the runner makes with vectors from `vectors_for(input)`,
where an input is a text (prefix included) or a picture's bytes.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tarfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litetune.device_runner import RUNNER_SCRIPT
from litetune.ssh_box import BoxError, BoxFacts, SshTarget, WindowsBox

PTL_FACTS = BoxFacts(
    os="Microsoft Windows 11 Pro",
    arch="AMD64",
    cpu="Intel(R) Core(TM) Ultra X7 358H",
    temp="C:\\Users\\u\\AppData\\Local\\Temp",
    python="C:\\Python312\\python.exe",
    python_version=(3, 12, 10),
    psexec="C:\\tools\\PsExec64.exe",
    console_session=1,
    npu_pci_ids=("B03E",),
    npu_names=("Intel(R) NPU",),
)


class _Values(list):
    """What `get_values(r)` returns: sliceable like a ctypes float pointer."""


@dataclass
class FakeLib:
    vectors_for: Callable[[bytes, int], list[float]]
    # Inputs (by index of the call) the engine refuses; None as a vector.
    refuse: set[int] = field(default_factory=set)
    create_fails: bool = False
    calls: list[str] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    _inputs: dict[int, tuple[int, bytes]] = field(default_factory=dict)
    _responses: dict[int, list[float]] = field(default_factory=dict)
    _next: int = 100
    _computed: int = 0

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("litert_lm_"):
            raise AttributeError(name)

        def call(*args: Any) -> Any:
            self.calls.append(name)
            return self._call(name, args)

        return call

    def _handle(self) -> int:
        self._next += 1
        return self._next

    def _call(self, name: str, args: tuple[Any, ...]) -> Any:
        if name == "litert_lm_embedding_engine_settings_create":
            self.settings["create"] = [a.decode() if isinstance(a, bytes) else a for a in args]
            return self._handle()
        if name.startswith("litert_lm_embedding_engine_settings_set_"):
            value = args[1]
            self.settings[name.rsplit("set_", 1)[1]] = (
                value.decode() if isinstance(value, bytes) else value
            )
            return None
        if name == "litert_lm_embedding_engine_create":
            return 0 if self.create_fails else self._handle()
        if name == "litert_lm_embedding_options_create":
            return self._handle()
        if name == "litert_lm_input_data_create":
            h = self._handle()
            kind, data, _n = args
            self._inputs[h] = (kind, bytes(data))
            return h
        if name == "litert_lm_embedding_engine_compute_embedding":
            _engine, arr, _n, _opt = args
            kind, data = self._inputs[int(arr[0])]
            index = self._computed
            self._computed += 1
            if index in self.refuse:
                return 0
            h = self._handle()
            self._responses[h] = self.vectors_for(data, kind)
            return h
        if name == "litert_lm_embedding_response_get_size":
            return len(self._responses[args[0]])
        if name == "litert_lm_embedding_response_get_values":
            return _Values(self._responses[args[0]])
        return None


def runner_namespace() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "runner"}
    exec(compile(RUNNER_SCRIPT, "runner.py", "exec"), namespace)
    return namespace


@dataclass
class FakeBox(WindowsBox):
    """A `WindowsBox` whose remote side is `root`, a local directory."""

    root: Path = Path()
    facts_given: BoxFacts = PTL_FACTS
    lib_factory: Callable[[], FakeLib] | None = None
    # Bytes a download of each URL yields; a URL not here fails as curl would.
    downloads: dict[str, bytes] = field(default_factory=dict)
    # What the runtime writes to stderr per side; default: the dispatch's NPU lines for every
    # signature the run uses (`npu_log`).
    runtime_log: dict[str, str] = field(default_factory=dict)
    # Libraries the runner lists, per side, as (directory, name); default: the three the run
    # must load, from the native directory (`loaded`). The runner cannot list them off
    # Windows, so this stands in for its `loaded_libraries`.
    libraries: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    puts: list[str] = field(default_factory=list)
    fetched: list[str] = field(default_factory=list)
    ran: list[str] = field(default_factory=list)
    removed: bool = False
    fail_put: bool = False
    # Files (by name) whose fetch from the box fails.
    fail_get: set[str] = field(default_factory=set)

    def probe(self) -> BoxFacts:
        self.facts = self.facts_given
        return self.facts

    def make_work(self) -> str:
        work = self.root / "litetune-20261112-000000-0000abcd"
        (work / "tmp").mkdir(parents=True)
        self.work = str(work)
        return self.work

    def remove_work(self) -> str | None:
        if self.work is not None:
            shutil.rmtree(self.work)
            self.removed = True
            self.work = None
        return None

    def remote(self, *parts: str) -> str:
        assert self.work is not None
        return str(Path(self.work, *parts))

    def put(self, local: Path, remote: str, timeout: float) -> None:
        if self.fail_put:
            raise BoxError("run", "scp exited 1: lost connection")
        self.puts.append(Path(remote).name)
        shutil.copyfile(local, remote)

    def get(self, remote: str, local: Path, timeout: float) -> None:
        if Path(remote).name in self.fail_get:
            raise BoxError("run", f"scp {remote}: connection reset")
        if not Path(remote).is_file():
            raise BoxError("run", f"scp: {remote}: No such file")
        shutil.copyfile(remote, local)

    def fetch(self, url: str, sha256: str, dest: str, timeout: float) -> dict[str, Any]:
        self.fetched.append(url)
        data = self.downloads.get(url)
        if data is None:
            raise BoxError("run", f"the box could not download {url}")
        if hashlib.sha256(data).hexdigest() != sha256:
            raise BoxError("refused", f"{url} downloaded as another sha256")
        Path(dest).write_bytes(data)
        return {"url": url, "sha256": sha256, "bytes": len(data)}

    def untar(self, archive: str, dest: str, timeout: float = 600) -> None:
        Path(dest).mkdir(parents=True, exist_ok=True)
        try:
            with tarfile.open(archive) as t:
                t.extractall(dest, filter="data")
        except tarfile.ReadError:
            pass  # the native archive stand-in is not a tar

    def read_text(self, path: str, limit: int = 200_000) -> str | None:
        p = Path(path)
        return p.read_text(encoding="utf-8") if p.is_file() else None

    def run_console(self, cmd_file: str, timeout: float, what: str) -> int:
        text = Path(cmd_file).read_text(encoding="utf-8")
        names = re.findall(r'spec-(\w+(?:-\w+)*)\.json"', text)
        ns = runner_namespace()
        work = Path(cmd_file).parent
        code = 0
        for i, name in enumerate(names):
            self.ran.append(name)
            spec_path = work / f"spec-{name}.json"
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            out = Path(spec["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            assert self.lib_factory is not None
            lib = self.lib_factory()
            code = ns["main"](["runner.py", str(spec_path)], load=lambda _native, lib=lib: lib)
            run_path = out / "run.json"
            run = json.loads(run_path.read_text(encoding="utf-8"))
            if "error" not in run:
                run["libraries"] = [
                    {"path": str(Path(d) / n), "bytes": 1, "sha256": "00"}
                    for d, n in self.libraries.get(name, loaded(spec["native"]))
                ]
                run_path.write_text(json.dumps(run), encoding="utf-8")
            (out / "runner.out").write_text("", encoding="utf-8")
            (out / "runtime.log").write_text(
                self.runtime_log.get(name, npu_log(spec)), encoding="utf-8"
            )
            (out / "exit.txt").write_text(str(code), encoding="utf-8")
            if i == 0 and code != 0:
                break
        (work / "exit.txt").write_text(str(1 if code else 0), encoding="utf-8")
        return 1 if code else 0


def loaded(native: str) -> list[tuple[str, str]]:
    return [(native, n) for n in ("LiteRtLm.dll", "LiteRtDispatch.dll", "openvino.dll")]


def npu_log(spec: dict[str, Any], skip: tuple[str, ...] = ()) -> str:
    """The runtime's stderr for a run of `spec` on the NPU, as the measured logs have it: per
    signature it uses, its Initialize, its OpenVINO NPU context, and that context's success."""
    signatures = ["encoder_1x128", "encoder_1x256", "encoder_1x512", "encoder_1x1024"]
    if spec["kind"] == "images":
        signatures.append(f"vision_{spec['vision_tokens']}")
    return "".join(
        f"INFO: [dispatch_delegate.cc:128] DispatchDelegate::Initialize {s}\n"
        "INFO: [invocation_context.cc:293] Using Intel OpenVINO device: NPU\n"
        "INFO: [invocation_context.cc:402] Openvino InvocationContext Initialize SUCCESS\n"
        for s in signatures
        if s not in skip
    )


def fake_box_factory(box: FakeBox) -> Callable[[SshTarget, str | None], FakeBox]:
    def factory(target: SshTarget, psexec: str | None) -> FakeBox:
        box.target = target
        box.psexec_override = psexec
        return box

    return factory
