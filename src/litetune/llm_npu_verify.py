"""`verify --backend npu` for an LLM bundle `convert litertlm --npu` compiled for a Qualcomm SoC
(`llm_npu`): the candidate runs on the NPU of the phone adb reaches, the float reference on
this machine, and both are scored as the CPU and GPU paths score them.

The phone side is `npu_qualcomm`'s: the same phone selection (`pick_phone`: one attached
device, or the one `ANDROID_SERIAL` names), the same runner APKs built from
`runners/android`, the same lock, per-run directory and clean-up (`phone_session`), and the
same proof that the run was on the NPU (`checked_side`): every signature the Qualcomm compile
turned into a DISPATCH_OP (`NPU_SIGNATURES`) initialised with a QNN context, the dispatch, QNN
and DSP session from the APK's own libraries. The runner's `generate` kind drives LiteRT-LM's
Engine and Conversation C API from flutter_edge_ai's native-v0.21.0 archive
(`npu_qualcomm.NATIVE_TAG`): LiteRT-LM 0.21.0, the runtime flutter_edge_ai's app loads.

What it measures, per prompt, all on the phone:

- the rendering check's runtime side (`rendering.compare_renderings`): the message rendered
  through the bundle's template as a first turn, tokenized as prefill tokenizes it, and the
  number of tokens the runtime then prefilled when the prompt was sent -- every prompt, not a
  sample, since each is sent anyway;
- the answer: one conversation per prompt, sampler TOP_K with top_k 1 (what the SM8750
  measurements gave their NPU runs), `max_output_tokens` from the decoding config; with
  declarations, once with constrained decoding off and once with it on, as
  `toolpath.ToolPathBackend` measures the CPU and GPU;
- the time from creating the prompt's conversation to closing it, the send, the benchmark
  read and the close included (`ms_per_row`).

The phone runs once per verify (`PhoneGeneration`): the rendering check and the candidate
read the same run.

Not measured here: decision checkpoints (`llm_npu.DECISION_REFUSAL`), pictures, pre-rendered
prompts and LoRA files; `verify` refuses each before the phone is used.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from litetune import llm_npu, npu_qualcomm
from litetune.device_runner import RUN_SCHEMA, logcat_lines_of
from litetune.evaluate import BACKEND_OBSERVED, GREEDY, DecodeConfig, Generation
from litetune.events import EventStream
from litetune.npu_intel import DeviceRun, SideRun, transfer_timeout
from litetune.prompt_mode import PromptMode
from litetune.rendering import (
    _REFERENCE_SCRIPT,
    RenderingComparison,
    RenderingProbe,
    RenderingProbeError,
    compare_renderings,
)
from litetune.toolpath import (
    ConversationRefused,
    NotMeasured,
    ToolPathBackend,
    ToolPathError,
    ToolPathRow,
    _refuse_a_mode_with_unread_reasons,
    _script,
)

logger = logging.getLogger(__name__)

# The signatures `convert litertlm --npu` compiles to one DISPATCH_OP each (`llm_npu`'s script,
# `compiled_signatures`): prefill and decode, and the aux graph's two masks. The phone logs of
# the SM8750 runs (MEASUREMENTS.md, "LLMs on a Qualcomm NPU": one `DispatchDelegate`
# partition for each of these four) show each initialised with a QNN context, new or cached
# (`device_runner.QNN_CONTEXT`).
NPU_SIGNATURES: tuple[str, ...] = (
    f"prefill_{llm_npu.PREFILL_LENGTH}",
    "decode",
    f"prefill_mask_{llm_npu.PREFILL_LENGTH}",
    "decode_mask",
)
GENERATIONS = "generations.jsonl"
SIDE_FILES = ("run.json", GENERATIONS)


def runtime_version(tag: str) -> str:
    """The LiteRT-LM release a flutter_edge_ai native tag is named for: `native-v<version>`,
    or `native-v<version>-<suffix>` as native-v0.18.0-h was."""
    match = re.fullmatch(r"native-v([0-9]+(?:\.[0-9]+)*)(?:-[0-9A-Za-z.]+)?", tag)
    if match is None:
        raise ValueError(f"{tag!r} is not a flutter_edge_ai native tag")
    return match.group(1)


# The runtime the runner drives: the LiteRT-LM release flutter_edge_ai's archive is named
# for (`npu_qualcomm.NATIVE_TAG`).
RUNTIME_VERSION = runtime_version(npu_qualcomm.NATIVE_TAG)
ENGINE = "litert-lm C API on a Qualcomm NPU"
TEXT_MODE = "text"
TOOL_MODES: tuple[tuple[str, bool], ...] = (("unconstrained", False), ("constrained", True))
# What one `am instrument` may take: loading the bundle, then each prompt. An allowance, not a
# measurement. On SM8750 the time to first token was 52-429 ms and decode 45-178 tokens/s by
# family (MEASUREMENTS.md), so a reply capped at 128 tokens took up to a few seconds.
LOAD_ALLOWANCE_S = 600
ROW_ALLOWANCE_S = 30
_MARK = re.compile(r"^[0-9a-f]{16}$")


def _int(value: Any) -> bool:
    """An int JSON gave, not a boolean (which Python counts as one)."""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class PhoneRow:
    """One prompt as the runner wrote it, with the runtime's log lines while it was sent."""

    index: int
    rendered: str
    # Why the rendering is empty: the runtime returned none, or not UTF-8.
    render_error: str | None
    ids: tuple[int, ...]
    reply: dict[str, Any] | None
    # Why there is no reply. `conversation_error`: the runtime would not create the prompt's
    # conversation, so nothing was sent. `send_error`: it was sent and the runtime gave no
    # reply (or none in UTF-8); the runtime's own log lines are in `log`.
    conversation_error: str | None
    send_error: str | None
    ms: float
    # The tokens the runtime prefilled for the prompt when it was sent, as the host's rendering
    # check reads them: every prefill turn of the prompt's conversation (the runner opens one per
    # prompt) but the turn a reply's thought channel adds. Qwen3-0.6B on the NPU (LiteRT-LM
    # 0.21.0) prefilled the prompt, then 4-5 tokens after its thought channel closed, on every
    # row; the host keeps that turn out by not filtering channel content from the KV cache.
    # A later turn on a reply with no channel content is counted as the prompt's, so tokens the
    # runtime adds in a turn of their own still fail the check. None with `benchmark_error`.
    prefill_tokens: int | None
    # Every prefill turn's count, in order, and the one not counted as the prompt's: the turn
    # after the reply's thought channel, or None.
    prefill_turns: tuple[int, ...]
    after_thought: int | None
    benchmark_error: str | None
    log: str

    @property
    def sent(self) -> bool:
        return self.conversation_error is None

    @classmethod
    def read(cls, position: int, row: Any, log: Mapping[int, str]) -> PhoneRow:
        """A row of generations.jsonl. Raises `ValueError` for anything else."""
        if not isinstance(row, dict) or not _int(row.get("index")) or row["index"] != position:
            raise ValueError(f"row {position} of {GENERATIONS} is {str(row)[:200]}")
        ids = row.get("ids")
        if not isinstance(ids, list) or not all(_int(i) for i in ids):
            raise ValueError(f"row {position} of {GENERATIONS} has ids {str(ids)[:200]}")
        raw = row.get("reply")
        reply: dict[str, Any] | None = None
        if raw is not None:
            if not isinstance(raw, str):
                raise ValueError(f"row {position} of {GENERATIONS} has a reply that is no text")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError(f"row {position}'s reply is not a message: {raw[:200]}")
            reply = parsed
        ms = row.get("ms")
        if isinstance(ms, bool) or not isinstance(ms, int | float):
            raise ValueError(f"row {position} of {GENERATIONS} has no time")
        bench = row.get("benchmark")
        bench_error = row.get("benchmark_error")
        prefill_tokens = None
        counts: tuple[int, ...] = ()
        after_thought = None
        if isinstance(bench, dict):
            turns = bench.get("prefill")
            found: list[Any] = [
                t.get("tokens") if isinstance(t, dict) else None
                for t in (turns if isinstance(turns, list) else [])
            ]
            if found and all(_int(c) for c in found):
                counts = tuple(found)
                if len(counts) > 1 and _thought(reply):
                    after_thought = counts[-1]
                    prefill_tokens = sum(counts[:-1])
                else:
                    prefill_tokens = sum(counts)
            elif bench_error is None:
                bench_error = f"the benchmark names no prefill count: {str(bench)[:200]}"
        elif bench_error is None and row.get("conversation_error") is None:
            bench_error = "the runner wrote no benchmark"

        def text(key: str) -> str | None:
            value = row.get(key)
            return None if value is None else str(value)

        return cls(
            index=position,
            rendered=str(row.get("rendered") or ""),
            render_error=text("render_error"),
            ids=tuple(ids),
            reply=reply,
            conversation_error=text("conversation_error"),
            send_error=text("send_error"),
            ms=float(ms),
            prefill_tokens=prefill_tokens,
            prefill_turns=counts,
            after_thought=after_thought,
            benchmark_error=None if bench_error is None else str(bench_error),
            log=log.get(position, ""),
        )


def row_logs(log: str, pid: Any, mark: str) -> dict[int, str]:
    """The runner process's logcat lines between its "<mark> started prompt <i>" and
    "<mark> finished prompt <i>" lines, by prompt. `mark` is 16 random hex digits drawn per
    run, so a reply would have to reproduce them to open or close a span."""
    if not _int(pid) or not _MARK.match(mark):
        return {}
    spans: dict[int, list[str]] = {}
    current: int | None = None
    for line in logcat_lines_of(log, pid):
        if (m := re.search(rf"{mark} (started|finished) prompt (\d+)\b", line)) is not None:
            current = int(m.group(2)) if m.group(1) == "started" else None
            if current is not None:
                spans[current] = []
            continue
        if current is not None:
            spans[current].append(line)
    return {i: "\n".join(lines) for i, lines in spans.items()}


@dataclass
class ModeRun:
    """One `am instrument` of the runner: its rows in prompt order, or why there are none.
    `conversation_refused` is the runtime's reason when it would not create a conversation
    with this mode's settings at all."""

    rows: list[PhoneRow] | None
    failure: str | None
    report: dict[str, Any] = field(default_factory=dict)
    conversation_refused: str | None = None


@dataclass
class PhoneGeneration:
    """The bundle on the phone's NPU, once per verify: each mode's rows, kept for the
    rendering check and the candidate. `modes` is [(name, constrained)]: one text mode, or
    the tool path's two. The first mode runs first and, when it fails, the others do not."""

    bundle: llm_npu.NpuBundle
    modes: Sequence[tuple[str, bool]]
    max_tokens: int
    declarations: list | None = None
    events: EventStream | None = None
    adb_run: npu_qualcomm.Run | None = None
    build: npu_qualcomm.Builder | None = None
    environ: Mapping[str, str] | None = None
    # Filled by `run`.
    prompts: tuple[str, ...] | None = None
    failure: str | None = None
    device: dict[str, Any] = field(default_factory=dict)
    runs: dict[str, ModeRun] = field(default_factory=dict)

    def run(self, prompts: Sequence[str], events: EventStream | None = None) -> None:
        """Run every mode on the phone for `prompts`, unless this object already did."""
        if self.prompts is not None:
            if tuple(prompts) != self.prompts:
                raise ValueError("the phone already ran other prompts for this verify")
            return
        self.prompts = tuple(prompts)
        events = events or self.events
        try:
            with tempfile.TemporaryDirectory(prefix="litetune-npu-llm-") as tmp:
                done = npu_qualcomm.phone_session(
                    self.bundle.soc,
                    lambda session: self._on_phone(session, Path(tmp), events),
                    events=events,
                    adb_run=self.adb_run,
                    build=self.build,
                    environ=self.environ,
                )
        except Exception as exc:
            # Kept, so a second reader of this run is told what happened, not that it did
            # not happen.
            self.failure = f"the phone run raised {type(exc).__name__}: {exc}"
            raise
        self.failure = done.failure
        self.device = done.device
        for name, side in done.sides.items():
            rows = side.report.pop("rows", None)
            refused = side.report.pop("conversation_refused", None)
            self.runs[name] = ModeRun(rows, side.failure, side.report, refused)

    def mode(self, name: str) -> ModeRun:
        """A mode's run; one that did not run says why."""
        if self.failure is not None:
            return ModeRun(None, self.failure)
        return self.runs.get(name) or ModeRun(None, f"the {name} run did not happen")

    def _on_phone(
        self, session: npu_qualcomm.PhoneSession, work: Path, events: EventStream | None
    ) -> DeviceRun:
        phone, device, run_id = session.phone, session.device, session.run_id
        prompts = list(self.prompts or ())
        try:
            remote = f"{session.run_dir}/model.litertlm"
            size = self.bundle.path.stat().st_size
            if events:
                events.note(f"{phone.serial}: pushing {self.bundle.path.name} ({size:,} bytes)")
            pushed: dict[str, Any] = {}
            sha = npu_qualcomm._push_checked(phone, self.bundle.path, remote, pushed)
            model = {"source": str(self.bundle.path), "bytes": size, "sha256": sha}
            device["models"] = {"candidate": model}
            device["pushed"] = pushed
            device["expected_signatures"] = list(NPU_SIGNATURES)
            if sha != self.bundle.sha256:
                return DeviceRun(
                    {},
                    f"{self.bundle.path} is sha256 {sha} now, not the {self.bundle.sha256} its "
                    f"{llm_npu.REPORT_NAME} names: the file changed after verify started",
                    device,
                )
            mark = secrets.token_hex(8)
            timeout = LOAD_ALLOWANCE_S + ROW_ALLOWANCE_S * len(prompts)
            device["instrument_timeout_s"] = timeout
            out: dict[str, SideRun] = {}
            for i, (name, constrained) in enumerate(self.modes):
                if i > 0 and out[self.modes[0][0]].failure is not None:
                    out[name] = SideRun({}, f"it did not run: the {self.modes[0][0]} run failed")
                    continue
                spec = {
                    "kind": "generate",
                    "backend": "npu",
                    "run_id": run_id,
                    "out_name": f"{name}-{run_id}",
                    "model": remote,
                    "prompts": prompts,
                    # As the host serialises them for the CPU path's runtime (`json.dumps`),
                    # handed to the C API as these bytes.
                    "tools_json": (
                        json.dumps(self.declarations) if self.declarations is not None else None
                    ),
                    "constrained": constrained,
                    "max_num_tokens": self.bundle.cache_length,
                    "max_output_tokens": self.max_tokens,
                    "mark": mark,
                    "runtime": {
                        "flutter_edge_ai_native": npu_qualcomm.NATIVE_TAG,
                        "native_sha256": npu_qualcomm.NATIVE.sha256,
                        "qnn_runtime": npu_qualcomm.QNN_VERSION,
                        "qnn_runtime_sha256": npu_qualcomm.QNN_RUNTIME.sha256,
                    },
                }
                local = work / f"out-{name}"
                local.mkdir()
                local_spec = work / f"spec-{name}.json"
                local_spec.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
                remote_spec = f"{session.run_dir}/spec-{name}.json"
                spec_sha = npu_qualcomm._push_checked(phone, local_spec, remote_spec, pushed)
                if events:
                    events.note(
                        f"{phone.serial}: {len(prompts)} prompts on the NPU ({name})", mode=name
                    )
                phone.logcat_clear()
                said = phone.instrument(remote_spec, timeout)
                (local / "instrument.txt").write_text(said, encoding="utf-8")
                log = phone.logcat()
                missing: dict[str, str] = {}
                for leaf in SIDE_FILES:
                    try:
                        phone.pull(
                            f"{npu_qualcomm.OUT_DIR}/{name}-{run_id}/{leaf}",
                            local / leaf,
                            transfer_timeout(0),
                        )
                    except npu_qualcomm.AdbError as exc:
                        missing[leaf] = str(exc)
                report, failure = read_generations(local, len(prompts), log, mark)
                side = npu_qualcomm.checked_side(
                    name,
                    report,
                    failure,
                    model,
                    NPU_SIGNATURES,
                    session.apks,
                    said,
                    log,
                    missing,
                    soc=self.bundle.soc,
                    spec_sha256=spec_sha,
                    run_id=run_id,
                )
                if side.failure is not None and prompts and f"{mark} started prompt 0" not in log:
                    side = SideRun(
                        side.report,
                        side.failure + "; logcat no longer holds this run's first prompt line, so "
                        "its ring buffer may have dropped the lines written while the engine was "
                        "built",
                    )
                out[name] = side
            return DeviceRun(out, None, device)
        except npu_qualcomm.AdbError as exc:
            return DeviceRun({}, str(exc), device)


def read_generations(
    local: Path, rows: int, log: str, mark: str
) -> tuple[dict[str, Any], str | None]:
    """The runner's run.json and generations.jsonl in `local` as a report carrying the
    runner's own record (`device_run`) and the rows (`rows`); or the report so far and why
    the run is not usable. A run the runtime refused a conversation for carries its reason as
    `conversation_refused`."""
    run_path = local / "run.json"
    if not run_path.is_file():
        return {}, "the runner wrote no run.json"
    try:
        run = json.loads(run_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return {}, f"the runner's run.json could not be read: {exc}"
    if not isinstance(run, dict):
        return {}, "the runner's run.json is not an object"
    if run.get("error"):
        if run.get("conversation_refused") is not None:
            run = {**run, "conversation_refused": str(run["conversation_refused"])}
        return run, str(run["error"])
    if run.get("schema") != RUN_SCHEMA or run.get("kind") != "generate":
        return run, f"run.json is {run.get('schema')!r} of kind {run.get('kind')!r}"
    if not _int(run.get("rows")) or run["rows"] != rows:
        return run, f"the runner reports {run.get('rows')} rows for {rows} prompts"
    report: dict[str, Any] = {"device_run": run}
    path = local / GENERATIONS
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return report, f"the runner's {GENERATIONS} could not be read: {exc}"
    if len(lines) != rows:
        return report, f"{GENERATIONS} holds {len(lines)} rows for {rows} prompts"
    logs = row_logs(log, run.get("pid"), mark)
    try:
        report["rows"] = [PhoneRow.read(i, json.loads(line), logs) for i, line in enumerate(lines)]
    except ValueError as exc:
        return report, str(exc)
    return report, None


def _thought(reply: Mapping[str, Any] | None) -> bool:
    """Whether a reply carries channel content (a thinking model's thought)."""
    channels = (reply or {}).get("channels")
    return isinstance(channels, dict) and any(
        isinstance(content, str) and content for content in channels.values()
    )


def compose_text(reply: Mapping[str, Any] | None) -> str:
    """A reply message's text as the CPU path composes a stream (`evaluate`'s
    `text_from_conversation`): each channel as `[name] ... [/name]` and a newline, then the
    content's text parts. A blocking reply keeps no order between its channels and its text;
    channels are put first, so the scorer's cut at the last `[/thought]`
    (`metrics._split_reasoning`) removes a thought and nothing of the answer."""
    if not reply:
        return ""
    parts: list[str] = []
    channels = reply.get("channels")
    if isinstance(channels, dict):
        for name, content in channels.items():
            if isinstance(content, str) and content:
                parts.append(f"[{name}] {content} [/{name}]\n")
    content = reply.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        parts.extend(
            item if isinstance(item, str) else str(item.get("text", ""))
            for item in content
            if isinstance(item, str) or (isinstance(item, dict) and item.get("type") == "text")
        )
    return "".join(parts)


def normalised_calls(reply: Mapping[str, Any]) -> dict[str, Any]:
    """`reply` with its `tool_calls` rebuilt as the CPU path's runtime binding rebuilds them
    before `toolpath.calls_of` reads them (litert-lm 0.18.0 `_messages.py`,
    `_parse_json_fields`): `arguments` given as a JSON string holding an object become that
    object, any other non-object `{}`; a missing name `""`, an explicit null kept; a call whose
    `function` is not a mapping is dropped."""
    calls = []
    for entry in reply.get("tool_calls") or []:
        if not isinstance(entry, dict):
            continue
        function = entry.get("function", entry)
        if not isinstance(function, dict):
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        # `fn.get("name", "")`, as the binding reads it: an explicit null stays null, and
        # `ToolPathRow.read` refuses it as it does on the CPU path.
        calls.append(
            {
                **entry,
                "function": {**function, "name": function.get("name", ""), "arguments": arguments},
            }  # fmt: skip
        )
    return {**reply, "tool_calls": calls}


def _ms_summary(rows: Sequence[PhoneRow]) -> dict[str, Any]:
    ms = [r.ms for r in rows]
    if not ms:
        return {"rows": 0}
    return {
        "rows": len(ms),
        "median": round(statistics.median(ms), 1),
        "mean": round(statistics.fmean(ms), 1),
        "first": round(ms[0], 1),
        "max": round(max(ms), 1),
        "measured": (
            "on the phone, from creating the prompt's conversation to closing it: the send, "
            "the benchmark read and the close included"
        ),
    }


def _engine(phone: PhoneGeneration, mode: str) -> dict[str, Any]:
    run = phone.mode(mode)
    ran = (run.report or {}).get("device_run") or {}
    rows = run.rows or []
    return {
        "engine": ENGINE,
        "backend": "npu",
        BACKEND_OBSERVED: run.failure is None and run.rows is not None,
        "backend_vocabulary": "the Qualcomm NPU, shown by the runner's logcat",
        "model": str(phone.bundle.path),
        "soc": phone.bundle.soc,
        "cache_length": phone.bundle.cache_length,
        "runtime_version": RUNTIME_VERSION,
        "sampler": "TOP_K, top_k 1",
        "load_ms": ran.get("load_ms") if isinstance(ran, dict) else None,
        "ms_per_row": _ms_summary(rows),
        "rows_without_benchmark": sum(1 for r in rows if r.benchmark_error is not None),
        "rows_prefilling_after_the_thought": sum(1 for r in rows if r.after_thought is not None),
        "device": phone.device,
        "npu": (run.report or {}).get("device"),
        "failure": run.failure,
    }


def _no_reply(row: PhoneRow) -> str:
    """Why a row has no reply, without the model's text (`toolpath.reason_of`, unquoted: the
    sentences it reads were read from litert-lm 0.21.0's source, and this runtime is
    `RUNTIME_VERSION`)."""
    if row.conversation_error is not None:
        return f"the runtime did not create the prompt's conversation: {row.conversation_error}"
    kind, reason = _script()["reason_of"](row.log, False, raised=row.send_error or "")
    said = f" ({_call_and_status(row.send_error)})" if row.send_error else ""
    return f"the runtime gave no reply{said}: {kind}, {reason}"


# The runner's error for a failed call: `<call> failed (status <code>)` -- the status code
# of C API 1.0.0, first released in LiteRT-LM 0.19.0 (c/error_reporter.h) -- then ": " and
# the runtime's last error message, which can quote the model's own text: a tool call the
# parser could not read. Only the call and the status are kept; the whole of it goes to
# `reason_of` as `raised`, which reads it and keeps none of it.
_CALL_AND_STATUS = re.compile(r"^\w+ failed \(status -?\d+\)")
# The sentences the runner writes itself (DeviceRunTest.kt, llm_shim.cpp), which carry no
# runtime message and so no model text, kept whole.
_RUNNER_SAID = re.compile(
    r"the reply is not valid UTF-8"
    r"|dlopen: [^\n]*"
    r"|missing symbol \w+"
    r"|the library's C API is -?\d+\.-?\d+\.-?\d+, not \d+\.x"
    r"|\w+ gave no string"
)


def _call_and_status(error: str) -> str:
    if _RUNNER_SAID.fullmatch(error):
        return error
    found = _CALL_AND_STATUS.match(error)
    return found.group(0) if found else "the runner's error is not kept: it can quote the model"


@dataclass
class NpuTextBackend:
    """The candidate on the text path, on the phone's NPU (`PhoneGeneration`)."""

    phone: PhoneGeneration
    decode: DecodeConfig = GREEDY

    @property
    def name(self) -> str:
        return "litert-lm-npu"

    @property
    def model_ref(self) -> str:
        return str(self.phone.bundle.path)

    @property
    def prompt_mode(self) -> PromptMode:
        return PromptMode.RUNTIME_RENDERED

    @property
    def decode_enforced(self) -> bool:
        # top_k 1 and the token cap reach the runtime with every prompt.
        return True

    @property
    def backend_observed(self) -> bool:
        run = self.phone.mode(TEXT_MODE)
        return run.failure is None and run.rows is not None

    @property
    def scores_structurally(self) -> bool:
        return False

    def describe(self) -> dict[str, Any]:
        return _engine(self.phone, TEXT_MODE)

    def generate(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> list[Generation]:
        self.phone.run(prompts, events)
        run = self.phone.mode(TEXT_MODE)
        if run.rows is None or run.failure is not None:
            why = f"the phone's NPU run failed: {run.failure}"
            return [Generation(i, p, harness_error=why) for i, p in enumerate(prompts)]
        out = []
        for row in run.rows:
            if row.reply is None:
                # As the CPU path records a prompt the runtime raised on: not the model's
                # answer, so not scored as one.
                out.append(Generation(row.index, prompts[row.index], harness_error=_no_reply(row)))
            else:
                out.append(
                    Generation(
                        row.index, prompts[row.index], text=compose_text(row.reply), returncode=0
                    )
                )
        return out


@dataclass
class NpuToolPathBackend(ToolPathBackend):
    """The candidate on the tool path, on the phone's NPU: both decoding modes, read as
    `ToolPathBackend` reads them, from the runtime's reply messages."""

    phone: PhoneGeneration | None = None
    name = "litert-lm tool path on a Qualcomm NPU"

    def _phone(self) -> PhoneGeneration:
        if self.phone is None:
            raise ValueError("an NPU tool-path backend needs the phone run it reads")
        return self.phone

    @property
    def backend_observed(self) -> bool:
        phone = self._phone()
        return bool(self.rows) and all(phone.mode(m).failure is None for m in self.rows)

    def describe(self) -> dict[str, Any]:
        phone = self._phone()
        engine = _engine(phone, "unconstrained")
        engine |= {
            "modes": sorted(self.rows),
            "runtime_version": RUNTIME_VERSION,
            "npu_by_mode": {m: (phone.mode(m).report or {}).get("device") for m, _ in TOOL_MODES},
        }
        return engine

    def _rows(self, run: ModeRun) -> list[ToolPathRow]:
        """A mode's rows as the CPU path's script writes them, or why it was not measured."""
        if run.conversation_refused is not None:
            raise ConversationRefused(
                f"the runtime created no conversation with these declarations and settings: "
                f"{run.conversation_refused}"
            )
        if run.rows is None or run.failure is not None:
            raise ToolPathError(f"the phone's NPU run failed: {run.failure}")
        calls_of, text_of = _script()["calls_of"], _script()["text_of"]
        rows = []
        for r in run.rows:
            if r.reply is not None:
                reply = normalised_calls(r.reply)
                rows.append(
                    ToolPathRow.read(
                        r.index,
                        {"index": r.index, "calls": calls_of(reply), "text": text_of(reply)},
                    )
                )
            elif r.conversation_error is not None:
                rows.append(
                    ToolPathRow(
                        index=r.index,
                        error=f"no conversation was created: {r.conversation_error}",
                        kind="other",
                    )
                )
            else:
                kind, reason = _script()["reason_of"](r.log, False, raised=r.send_error or "")
                rows.append(ToolPathRow(index=r.index, error=reason, kind=kind))
        _refuse_a_mode_with_unread_reasons(rows)
        return rows

    def generate(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> list[Generation]:
        phone = self._phone()
        phone.run(prompts, events)
        self.rows, self.unavailable = {}, {}
        self.runtime_version = RUNTIME_VERSION
        self.runtime_versions = [RUNTIME_VERSION]
        self.device_reports = []
        self.cpu_threads = None
        for mode, constrained in TOOL_MODES:
            try:
                rows = self._rows(phone.mode(mode))
            except ToolPathError as exc:
                logger.warning("the tool path could not be measured (%s): %s", mode, exc)
                # As on the CPU path: only the grammar's own refusal, or replies litetune does
                # not read as the model's, leave the grammar-on mode unmeasured while the
                # grammar-off run stands. Anything else ends the run.
                if constrained and isinstance(exc, NotMeasured | ConversationRefused):
                    self.unavailable[mode] = str(exc)
                    continue
                self.unavailable[mode] = f"the run ended: {exc}"
                ended = f"with the grammar {'on' if constrained else 'off'}: {exc}"
                return [Generation(i, p, harness_error=ended) for i, p in enumerate(prompts)]
            self.rows[mode] = rows
        return [
            Generation(index=row.index, prompt=prompts[row.index], text=row.text, returncode=0)
            for row in self.rows["unconstrained"]
        ]


@dataclass
class NpuRenderingProbe(RenderingProbe):
    """The rendering check with its runtime side read from the phone's run: each prompt's
    rendering, its ids and the prefill count the runtime reported when it sent it."""

    phone: PhoneGeneration | None = None
    mode: str = TEXT_MODE

    def observe(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> RenderingComparison:
        if self.phone is None:
            raise RenderingProbeError("the NPU rendering check needs the phone run it reads")
        self.phone.run(prompts, events)
        run = self.phone.mode(self.mode)
        if run.rows is None or run.failure is not None:
            raise RenderingProbeError(f"the phone's NPU run failed: {run.failure}")
        runtime_rows = [
            {
                "index": row.index,
                "rendered": row.rendered,
                "ids": list(row.ids),
                "prefill_tokens": row.prefill_tokens,
                **({"render_error": row.render_error} if row.render_error is not None else {}),
            }
            for row in run.rows
        ]
        # Every prompt is sent on the phone, its rendering empty or not; a row the runtime
        # created no conversation for was not.
        sent = sum(1 for row in run.rows if row.sent)
        reference_rows, _ = self._run(
            self.reference_env,
            _REFERENCE_SCRIPT,
            {"model": self.reference, "prompts": list(prompts), "tools": self.declarations},
            events,
        )
        return replace(
            compare_renderings(prompts, runtime_rows, reference_rows, prefill_sent=sent),
            cpu_threads=None,
        )
