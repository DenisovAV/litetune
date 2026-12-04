"""Stand-ins for the process `npu_intel.run_sides` starts and the C API the device runner calls.

`FakeRunner` takes the place of `npu_intel.process` (`subprocess.run`), which answers the
PowerShell NPU query with `npu_answer`, and its `start` that of `npu_intel.start_runner`
(`envs._run_guarded`): it runs the real `device_runner.RUNNER_SCRIPT` on the spec it was
given, in this process, over `FakeLib` instead of LiteRtLm.dll, and returns as captured
output what the process would print: the runner's stdout, the runtime's log on stderr. So
everything litetune writes for the runner and reads back from it is the real thing; only the
process and the runtime are not.

`FakeLib` answers the C API calls the runner makes with vectors from `vectors_for(input)`,
where an input is a text (prefix included) or a picture's bytes.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litetune import npu_intel
from litetune.device_runner import RUNNER_SCRIPT
from litetune.npu_intel import NpuFacts

# What PnP lists on the Panther Lake laptop of the measurements, as `read_npu` reads it.
PTL_FACTS = NpuFacts(pci_ids=("B03E",), names=("Intel(R) AI Boost",))
LNL_FACTS = NpuFacts(pci_ids=("643E",), names=("Intel(R) AI Boost",))


def npu_answer(facts: NpuFacts) -> str:
    """The PowerShell query's stdout for `facts`: one `<pci id>\\t<name>` line per device."""
    return "".join(f"{i}\t{n}\r\n" for i, n in zip(facts.pci_ids, facts.names, strict=True))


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


def loaded(native: str) -> list[tuple[str, str]]:
    """The libraries the NPU run must load, as (directory, name), from `native`."""
    return [(native, n) for n in ("LiteRtLm.dll", "LiteRtDispatch.dll", "openvino.dll")]


def pinned_sha256(name: str) -> str:
    """The sha256 `npu_intel.NATIVE_FILES` pins for a file of that name (without case), or a
    stand-in for a name the archive does not hold."""
    pins = {n.lower(): sha for n, (_, sha) in npu_intel.NATIVE_FILES.items()}
    return pins.get(name.lower(), "00")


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


@dataclass
class FakeRunner:
    """`npu_intel.process` for one `run_sides`: every setting below is per side name (the
    `<name>` of the `spec-<name>.json` it is started on)."""

    lib_factory: Callable[[], FakeLib]
    # The PowerShell NPU query's answer.
    facts: NpuFacts = PTL_FACTS
    # What the runtime writes to stderr; default: the dispatch's NPU lines for every
    # signature the run uses (`npu_log`).
    runtime_log: dict[str, str] = field(default_factory=dict)
    # What the runner prints to stdout; default nothing.
    printed: dict[str, str] = field(default_factory=dict)
    # Libraries the runner lists, as (directory, name); default: `loaded(native)`. The runner
    # cannot list them off Windows, so this stands in for its `loaded_libraries`.
    libraries: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    # The sha256 a listed library reads as, by name (without case); default `pinned_sha256`.
    library_sha256: dict[str, str] = field(default_factory=dict)
    # Bytes the runner reads as the model instead of the file it was given.
    model_bytes: dict[str, bytes] = field(default_factory=dict)
    # The exit code the process returns instead of the runner's.
    exit_code: dict[str, int] = field(default_factory=dict)
    # Sides whose process dies before the runner writes anything, with that exit code.
    crash: dict[str, int] = field(default_factory=dict)
    # What starting the side's process raises (subprocess.TimeoutExpired, OSError).
    raises: dict[str, BaseException] = field(default_factory=dict)
    # Side names in the order they were started.
    ran: list[str] = field(default_factory=list)
    # Every call: its argv and keyword arguments.
    calls: list[tuple[list[str], dict[str, Any]]] = field(default_factory=list)

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(argv), kwargs))
        assert argv[0] == "powershell", argv
        return subprocess.CompletedProcess(argv, 0, npu_answer(self.facts), "")

    def start(
        self, argv: Sequence[str], timeout: float, variables: Mapping[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        """`npu_intel.start_runner`: (argv, timeout, variables), the output captured."""
        self.calls.append((list(argv), {"timeout": timeout, "variables": variables}))
        spec_path = Path(argv[-1])
        name = spec_path.stem.removeprefix("spec-")
        self.ran.append(name)
        if name in self.raises:
            raise self.raises[name]
        printed = self.printed.get(name, "")
        if name in self.crash:
            return subprocess.CompletedProcess(
                list(argv), self.crash[name], printed, self.runtime_log.get(name, "")
            )
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        given = spec_path
        if name in self.model_bytes:
            other = spec_path.with_name(f"other-{name}.litertlm")
            other.write_bytes(self.model_bytes[name])
            given = spec_path.with_name(f"given-{name}.json")
            given.write_text(json.dumps({**spec, "model": str(other)}), encoding="utf-8")
        lib = self.lib_factory()
        code = runner_namespace()["main"](["runner.py", str(given)], load=lambda _native: lib)
        run_path = Path(spec["out_dir"]) / "run.json"
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if "error" not in run:
            run["libraries"] = [
                {
                    "path": str(Path(d) / n),
                    "bytes": 1,
                    "sha256": self.library_sha256.get(n.lower(), pinned_sha256(n)),
                }
                for d, n in self.libraries.get(name, loaded(spec["native"]))
            ]
            run_path.write_text(json.dumps(run), encoding="utf-8")
        return subprocess.CompletedProcess(
            list(argv),
            self.exit_code.get(name, code),
            printed,
            self.runtime_log.get(name, npu_log(spec)),
        )
