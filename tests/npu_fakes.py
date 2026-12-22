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
from ctypes import c_float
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


# What a refused call's status is in the fake: kLiteRtLmStatusInternal (c/error_reporter.h).
FAKE_FAILURE = 13


def _handle_of(value: Any) -> int:
    """A handle the runner passes back: a c_void_p (its value) or an int."""
    return int(getattr(value, "value", value) or 0)


def _set_out(out: Any, value: Any) -> None:
    """Write `value` through the runner's `byref(...)` out-parameter."""
    out._obj.value = value


@dataclass
class FakeLib:
    """LiteRT-LM's C API 1.x as the runner calls it: every call that can fail returns a
    status, 0 for OK, and its result through the trailing `byref` out-parameter; a failure's
    message is `litert_lm_get_last_error_message()`."""

    vectors_for: Callable[[bytes, int], list[float]]
    # Inputs (by index of the call) the engine refuses with FAKE_FAILURE.
    refuse: set[int] = field(default_factory=set)
    create_fails: bool = False
    # The version `litert_lm_get_api_version` reports.
    api: tuple[int, int, int] = (1, 2, 0)
    # The name of a call that fails with FAKE_FAILURE, whichever it is.
    fail_call: str | None = None
    calls: list[str] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    # Handles given out and not deleted yet, by kind.
    live: dict[str, set[int]] = field(default_factory=dict)
    last_error: bytes | None = None
    _inputs: dict[int, tuple[int, bytes]] = field(default_factory=dict)
    _responses: dict[int, Any] = field(default_factory=dict)
    _next: int = 100
    _computed: int = 0

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("litert_lm_"):
            raise AttributeError(name)

        def call(*args: Any) -> Any:
            self.calls.append(name)
            return self._call(name, args)

        return call

    def _handle(self, kind: str) -> int:
        self._next += 1
        self.live.setdefault(kind, set()).add(self._next)
        return self._next

    def _fail(self, why: str) -> int:
        self.last_error = why.encode()
        return FAKE_FAILURE

    def _delete(self, kind: str, handle: Any) -> None:
        self.live.setdefault(kind, set()).discard(_handle_of(handle))

    def _call(self, name: str, args: tuple[Any, ...]) -> Any:
        if name == "litert_lm_get_last_error_message":
            return self.last_error
        if name == "litert_lm_get_api_version":
            for out, part in zip(args, self.api, strict=True):
                _set_out(out, part)
            return 0
        if name.endswith("_delete"):
            self._delete(name.removeprefix("litert_lm_").removesuffix("_delete"), args[0])
            return None
        if name == self.fail_call:
            return self._fail(f"{name} refused by the fake")
        if name == "litert_lm_embedding_engine_settings_create":
            self.settings["create"] = [a.decode() if isinstance(a, bytes) else a for a in args[:-1]]
            _set_out(args[-1], self._handle("embedding_engine_settings"))
            return 0
        if name.startswith("litert_lm_embedding_engine_settings_set_"):
            value = args[1]
            self.settings[name.rsplit("set_", 1)[1]] = (
                value.decode() if isinstance(value, bytes) else value
            )
            return 0
        if name == "litert_lm_embedding_engine_create":
            if self.create_fails:
                return self._fail("the fake builds no engine")
            _set_out(args[-1], self._handle("embedding_engine"))
            return 0
        if name == "litert_lm_embedding_options_create":
            _set_out(args[-1], self._handle("embedding_options"))
            return 0
        if name.startswith("litert_lm_embedding_options_set_"):
            return 0
        if name == "litert_lm_input_data_create":
            kind, data, _n, out = args
            h = self._handle("input_data")
            self._inputs[h] = (kind, bytes(data))
            _set_out(out, h)
            return 0
        if name == "litert_lm_embedding_engine_compute_embedding":
            _engine, arr, _n, _opt, out = args
            kind, data = self._inputs[_handle_of(arr[0])]
            index = self._computed
            self._computed += 1
            if index in self.refuse:
                return self._fail(f"input {index} refused by the fake")
            h = self._handle("embedding_response")
            values = self.vectors_for(data, kind)
            self._responses[h] = (c_float * max(len(values), 1))(*values), len(values)
            _set_out(out, h)
            return 0
        if name == "litert_lm_embedding_response_get_size":
            response, out = args
            _set_out(out, self._responses[_handle_of(response)][1])
            return 0
        if name == "litert_lm_embedding_response_get_values":
            response, out = args
            array, n = self._responses[_handle_of(response)]
            if n:
                out._obj.contents = c_float.from_buffer(array)
            return 0
        if name == "litert_lm_set_min_log_level":
            return 0
        raise AssertionError(f"the runner called {name}, which the fake does not know")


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


def npu_log(
    spec: dict[str, Any],
    skip: tuple[str, ...] = (),
    used: tuple[str, ...] | None = None,
    device: str = "NPU",
) -> str:
    """The runtime's stderr for a run of `spec` on the NPU, in the shape LiteRT e12b78b3's
    OpenVINO dispatch logs it (`device_runner.npu_evidence`): per signature of the file its
    Initialize and its invocation context, created with the import deferred; then, for each
    signature the run `used` (default: the shortest text signature, and the vision signature
    of a picture run), its partition's device line and the import's success. A signature in
    `skip` has no line at all."""
    signatures = ["encoder_1x128", "encoder_1x256", "encoder_1x512", "encoder_1x1024"]
    if spec["kind"] == "images":
        signatures.append(f"vision_{spec['vision_tokens']}")
    if used is None:
        used = ("encoder_1x128",) + ((signatures[-1],) if spec["kind"] == "images" else ())
    partition = {s: f"Partition_{i}" for i, s in enumerate(signatures)}
    head = "".join(
        f"INFO: [dispatch_delegate.cc:132] DispatchDelegate::Initialize {s}\n"
        "INFO: [invocation_context.cc:221] Openvino InvocationContext created, import deferred "
        f"('{partition[s]}')\n"
        for s in signatures
        if s not in skip
    )
    imports = "".join(
        f"INFO: [invocation_context.cc:500] OpenVINO partition '{partition[s]}' using device: "
        f"{device}\n"
        f"INFO: [invocation_context.cc:661] Openvino InvocationContext import SUCCESS "
        f"('{partition[s]}')\n"
        for s in used
        if s not in skip
    )
    return head + imports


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
