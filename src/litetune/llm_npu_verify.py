"""`verify --backend npu` for an LLM bundle `convert --npu` compiled for a Qualcomm SoC
(`llm_npu`): the candidate runs on the NPU of the phone adb reaches, the float reference on
this machine, and both are scored as the CPU and GPU paths score them.

The phone side is `npu_qualcomm`'s: the same phone selection (`pick_phone`: one attached
device, or the one `ANDROID_SERIAL` names), the same runner APKs built from
`runners/android`, the same lock, per-run directory and clean-up (`phone_session`), and the
same proof that the run was on the NPU (`checked_side`): every signature the Qualcomm compile
turned into a DISPATCH_OP (`NPU_SIGNATURES`) initialised with a QNN context, the dispatch, QNN
and DSP session from the APK's own libraries. The runner's `generate` kind drives LiteRT-LM's
Engine and Conversation C API from flutter_edge_ai's native-v0.18.0-h archive
(`npu_qualcomm.NATIVE_TAG`): the runtime version that matches the litert-lm-builder 0.18.0
`convert --npu` packs with.

What it measures, per prompt, all on the phone:

- the rendering check's runtime side (`rendering.compare_renderings`): the message rendered
  through the bundle's template as a first turn, tokenized as prefill tokenizes it, and the
  number of tokens the runtime then prefilled when the prompt was sent -- every prompt, not a
  sample, since each is sent anyway;
- the answer: one conversation per prompt, greedy (`top_k` 1; the NPU executor argmaxes),
  `max_output_tokens` from the decoding config; with declarations, once with constrained
  decoding off and once with it on, as `toolpath.ToolPathBackend` measures the CPU and GPU;
- the time from creating the conversation to the reply, per prompt (`ms_per_row`).

The phone runs once per verify (`PhoneGeneration`): the rendering check and the candidate
read the same run.

Not measured here: decision checkpoints (`llm_npu.DECISION_REFUSAL`), pictures, and
pre-rendered prompts; `verify` refuses each before anything runs.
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
from litetune.device_runner import logcat_lines_of
from litetune.evaluate import BACKEND_OBSERVED, GREEDY, DecodeConfig, Generation
from litetune.events import EventStream
from litetune.npu_intel import DeviceRun, SideRun, transfer_timeout
from litetune.prompt_mode import PromptMode
from litetune.rendering import (
    _REFERENCE_SCRIPT,
    RenderingComparison,
    RenderingProbe,
    compare_renderings,
)
from litetune.toolpath import (
    ToolPathBackend,
    ToolPathError,
    ToolPathRow,
    _refuse_a_mode_with_unread_reasons,
    _script,
)

logger = logging.getLogger(__name__)

# The signatures `convert --npu` compiles to one DISPATCH_OP each (`llm_npu`'s script,
# `compiled_signatures`): prefill and decode, and the aux graph's two masks. The aux graph's
# rope and cache-update signatures stay on the CPU. A phone's log for such a bundle shows a
# QNN context after the dispatch initialises each of these four and none after the others
# (docs: MEASUREMENTS.md, "LLMs on a Qualcomm NPU").
NPU_SIGNATURES: tuple[str, ...] = (
    f"prefill_{llm_npu.PREFILL_LENGTH}",
    "decode",
    f"prefill_mask_{llm_npu.PREFILL_LENGTH}",
    "decode_mask",
)
GENERATIONS = "generations.jsonl"
SIDE_FILES = ("run.json", GENERATIONS)
# The runtime the runner drives: LiteRT-LM v0.18.0, as flutter_edge_ai's native-v0.18.0-h
# archive builds it (`npu_qualcomm.NATIVE`).
RUNTIME_VERSION = "0.18.0"
ENGINE = "litert-lm C API on a Qualcomm NPU"
TEXT_MODE = "text"
TOOL_MODES: tuple[tuple[str, bool], ...] = (("unconstrained", False), ("constrained", True))
# What one `am instrument` may take: loading the bundle, then each prompt. An allowance, not a
# measurement: the measured rows took well under a second each (MEASUREMENTS.md).
LOAD_ALLOWANCE_S = 600
ROW_ALLOWANCE_S = 30
_MARK = re.compile(r"^[0-9a-f]{16}$")


@dataclass(frozen=True)
class PhoneRow:
    """One prompt as the runner wrote it, with the runtime's log lines while it was sent."""

    index: int
    rendered: str
    ids: tuple[int, ...]
    reply: dict[str, Any] | None
    # Why there is no reply: the runner's own reason, when the runtime would not create the
    # conversation; None when it did and only the send gave nothing (the log says why).
    conversation_error: str | None
    ms: float
    prefill_tokens: int | None
    log: str

    @classmethod
    def read(cls, position: int, row: Any, log: Mapping[int, str]) -> PhoneRow:
        """A row of generations.jsonl. Raises `ValueError` for anything else."""
        if not isinstance(row, dict) or row.get("index") != position:
            raise ValueError(f"row {position} of {GENERATIONS} is {str(row)[:200]}")
        ids = row.get("ids")
        if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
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
        if not isinstance(ms, int | float):
            raise ValueError(f"row {position} of {GENERATIONS} has no time")
        bench = row.get("benchmark")
        bench = bench if isinstance(bench, dict) else {}
        prefill = bench.get("prefill") if isinstance(bench.get("prefill"), list) else []
        first = prefill[0].get("tokens") if prefill and isinstance(prefill[0], dict) else None
        error = row.get("conversation_error")
        return cls(
            index=position,
            rendered=str(row.get("rendered") or ""),
            ids=tuple(ids),
            reply=reply,
            conversation_error=None if error is None else str(error),
            ms=float(ms),
            prefill_tokens=first if isinstance(first, int) else None,
            log=log.get(position, ""),
        )


def row_logs(log: str, pid: Any, mark: str) -> dict[int, str]:
    """The runner process's logcat lines between its "<mark> started prompt <i>" and
    "<mark> finished prompt <i>" lines, by prompt. `mark` is drawn per run and no model text
    can hold it, so a reply's own text cannot open or close a span."""
    if not isinstance(pid, int) or not _MARK.match(mark):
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
    """One `am instrument` of the runner: its rows in prompt order, or why there are none."""

    rows: list[PhoneRow] | None
    failure: str | None
    report: dict[str, Any] = field(default_factory=dict)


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
        with tempfile.TemporaryDirectory(prefix="litetune-npu-llm-") as tmp:
            done = npu_qualcomm.phone_session(
                self.bundle.soc,
                lambda session: self._on_phone(session, Path(tmp), events),
                events=events,
                adb_run=self.adb_run,
                build=self.build,
                environ=self.environ,
            )
        self.failure = done.failure
        self.device = done.device
        for name, side in done.sides.items():
            rows = side.report.pop("rows", None)
            self.runs[name] = ModeRun(rows, side.failure, side.report)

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
            mark = secrets.token_hex(8)
            timeout = LOAD_ALLOWANCE_S + ROW_ALLOWANCE_S * len(prompts)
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
                    "tools": self.declarations,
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
                        f"{phone.serial}: {len(prompts)} prompts on the NPU ({name})",
                        mode=name,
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
                out[name] = npu_qualcomm.checked_side(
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
            return DeviceRun(out, None, device)
        except npu_qualcomm.AdbError as exc:
            return DeviceRun({}, str(exc), device)


def read_generations(
    local: Path, rows: int, log: str, mark: str
) -> tuple[dict[str, Any], str | None]:
    """The runner's run.json and generations.jsonl in `local` as a report carrying the
    runner's own record (`device_run`) and the rows (`rows`); or the report so far and why
    the run is not usable."""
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
        return run, str(run["error"])
    if run.get("schema") != npu_qualcomm_schema() or run.get("kind") != "generate":
        return run, f"run.json is {run.get('schema')!r} of kind {run.get('kind')!r}"
    if run.get("rows") != rows:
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


def npu_qualcomm_schema() -> str:
    from litetune.device_runner import RUN_SCHEMA

    return RUN_SCHEMA


def compose_text(reply: Mapping[str, Any] | None) -> str:
    """A reply message's text as the CPU path composes a stream (`evaluate`'s
    `text_from_conversation`): each channel as `[name] ... [/name]` and a newline, then the
    content's text parts. A blocking reply keeps no order between its channels and its text;
    channels are put first, and the scorer takes a `[thought]` block off wherever it is
    (`metrics.REASONING_BLOCKS`)."""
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
        "measured": "from creating the prompt's conversation to its reply, on the phone",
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
        "sampler": "TOP_K, top_k 1; the NPU executor argmaxes",
        "load_ms": ran.get("load_ms") if isinstance(ran, dict) else None,
        "ms_per_row": _ms_summary(rows),
        "device": phone.device,
        "npu": (run.report or {}).get("device"),
        "failure": run.failure,
    }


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
        # Greedy and the token cap reach the runtime; the NPU argmaxes whatever it is given.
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
                reason = row.conversation_error or _no_reply_reason(row.log)
                out.append(Generation(row.index, prompts[row.index], returncode=1, stderr=reason))
            else:
                out.append(
                    Generation(
                        row.index, prompts[row.index], text=compose_text(row.reply), returncode=0
                    )
                )
        return out


def _no_reply_reason(log: str) -> str:
    kind, reason = _script()["reason_of"](log, False)
    return f"the runtime gave no reply ({kind}): {reason}"


@dataclass
class NpuToolPathBackend(ToolPathBackend):
    """The candidate on the tool path, on the phone's NPU: both decoding modes, read as
    `ToolPathBackend` reads them, from the runtime's reply messages."""

    phone: PhoneGeneration | None = None
    name = "litert-lm tool path on a Qualcomm NPU"

    @property
    def backend_observed(self) -> bool:
        assert self.phone is not None
        return bool(self.rows) and all(self.phone.mode(m).failure is None for m in self.rows)

    def describe(self) -> dict[str, Any]:
        assert self.phone is not None
        engine = _engine(self.phone, "unconstrained")
        engine |= {
            "modes": sorted(self.rows),
            "runtime_version": RUNTIME_VERSION,
            "npu_by_mode": {
                m: (self.phone.mode(m).report or {}).get("device") for m, _ in TOOL_MODES
            },
        }
        return engine

    def generate(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> list[Generation]:
        assert self.phone is not None
        self.phone.run(prompts, events)
        self.rows, self.unavailable = {}, {}
        self.runtime_version = RUNTIME_VERSION
        self.runtime_versions = [RUNTIME_VERSION]
        self.device_reports = []
        self.cpu_threads = None
        reasons = _script()["reason_of"]
        for mode, constrained in TOOL_MODES:
            run = self.phone.mode(mode)
            state = "on" if constrained else "off"
            try:
                if run.rows is None or run.failure is not None:
                    raise ToolPathError(f"the phone's NPU run failed: {run.failure}")
                created = [r for r in run.rows if r.conversation_error is None]
                if not created:
                    raise ToolPathError(
                        "the runtime created no conversation with these declarations: "
                        f"{run.rows[0].conversation_error}"
                    )
                rows = []
                for r in run.rows:
                    if r.reply is not None:
                        rows.append(
                            ToolPathRow.read(
                                r.index,
                                {
                                    "index": r.index,
                                    "calls": _script()["calls_of"](r.reply),
                                    "text": _script()["text_of"](r.reply),
                                },
                            )
                        )
                    else:
                        # The 0.18.0 runtime is among the versions whose sentences `reason_of`
                        # reads (`toolpath.reason_of`), so the reason is quoted.
                        kind, reason = (
                            ("other", r.conversation_error)
                            if r.conversation_error is not None
                            else reasons(r.log, True)
                        )
                        rows.append(ToolPathRow(index=r.index, error=reason, kind=kind))
                _refuse_a_mode_with_unread_reasons(rows)
            except ToolPathError as exc:
                logger.warning("the tool path could not be measured (%s): %s", mode, exc)
                if constrained:
                    self.unavailable[mode] = str(exc)
                    continue
                self.unavailable[mode] = f"the run ended: {exc}"
                ended = f"with the grammar {state}: {exc}"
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
        assert self.phone is not None
        self.phone.run(prompts, events)
        run = self.phone.mode(self.mode)
        if run.rows is None or run.failure is not None:
            from litetune.rendering import RenderingProbeError

            raise RenderingProbeError(f"the phone's NPU run failed: {run.failure}")
        runtime_rows: list[dict[str, Any]] = []
        sent = 0
        for row in run.rows:
            entry: dict[str, Any] = {
                "index": row.index,
                "rendered": row.rendered,
                "ids": list(row.ids),
                "prefill_tokens": row.prefill_tokens,
            }
            if not row.rendered:
                entry["prefill_skipped"] = True
                entry["prefill_tokens"] = None
            elif row.conversation_error is None:
                sent += 1
            runtime_rows.append(entry)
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
