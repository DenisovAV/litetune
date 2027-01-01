"""Structured progress events.

Stages emit JSONL to stderr (see `EventStream`), keeping stdout free for
the result a caller pipes; nothing prints progress directly. The terminal
renderer and the hosted service's status feed are both consumers of the same
stream, which is what lets the identical pipeline code run locally and behind an
API without a fork.

The practical reason this is worth the indirection: during the measurement work,
progress lived in ad-hoc `print` calls and shell `echo`s, and more than once the
message was emitted from a place that had not observed the thing it announced
("image ready" printed after a wait loop that had merely run out of attempts).
An event carries its observed payload, so a claim without data is visible as
such.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TextIO, cast


@dataclass
class Event:
    kind: str
    stage: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        d = {"ts": round(self.ts, 3), "kind": self.kind}
        if self.stage:
            d["stage"] = self.stage
        d.update(self.data)
        return d


class EventStream:
    """Emits events as JSONL and fans them out to listeners.

    `stream` defaults to stderr so that a command's *result* can own stdout.
    Machine consumers redirect it; the terminal renderer subscribes instead.
    """

    def __init__(self, stream: TextIO | None = None, echo_json: bool = True):
        self._stream = stream if stream is not None else sys.stderr
        self._echo_json = echo_json
        self._listeners: list[Callable[[Event], None]] = []
        self._stage: str | None = None

    def subscribe(self, fn: Callable[[Event], None]) -> None:
        self._listeners.append(fn)

    def emit(self, kind: str, **data: Any) -> Event:
        event = Event(kind=kind, stage=self._stage, data=data)
        if self._echo_json:
            print(json.dumps(event.as_dict(), default=str), file=self._stream, flush=True)
        for fn in self._listeners:
            fn(event)
        return event

    # -- conveniences the stages actually call ------------------------------

    def stage_started(self, stage: str, **data: Any) -> None:
        self._stage = stage
        self.emit("stage_started", **data)

    @property
    def stage(self) -> str | None:
        """The stage events are named for now, None between stages."""
        return self._stage

    def resume_stage(self, stage: str) -> None:
        """Name `stage` again after a stage run inside it finished, without a second start."""
        self._stage = stage

    def stage_finished(self, status: str, **data: Any) -> None:
        self.emit("stage_finished", status=status, **data)
        self._stage = None

    def metric(self, name: str, value: Any, **data: Any) -> None:
        self.emit("metric", name=name, value=value, **data)

    def artifact(self, path: str, **data: Any) -> None:
        self.emit("artifact_written", path=path, **data)

    def check(self, check) -> None:  # litetune.checks.Check
        self.emit("check", **check.as_dict())

    def note(self, message: str, **data: Any) -> None:
        """Human-facing commentary. Never used to assert a result."""
        self.emit("note", message=message, **data)

    def progress(self, message: str, **data: Any) -> None:
        """How far a running stage has got (`litetune.progress`). Commentary, like a note."""
        self.emit("progress", message=message, **data)

    def progress_end(self) -> None:
        """No more `progress` for now: a renderer ends a line it left open."""
        self.emit("progress_end")


def _is_terminal(out: TextIO | None) -> bool:
    """Whether `out` is a terminal. No stream, or one that cannot say, is not one."""
    isatty = getattr(out, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except ValueError:
        # A closed stream. Nothing will be rendered on it either way; plain
        # lines are the choice that cannot leave a line open.
        return False


def _width(out: TextIO) -> int:
    """Columns of the terminal `out` writes to.

    Its own descriptor first: `shutil.get_terminal_size` measures stdout,
    and progress goes to stderr, which may be a terminal while stdout is a
    file (`--json > report.json`). Where `out` has no descriptor or the
    descriptor is not a terminal, `shutil`'s answer: COLUMNS, stdout, 80.
    """
    try:
        return os.get_terminal_size(out.fileno()).columns
    except (OSError, ValueError, AttributeError):
        # io.UnsupportedOperation is both an OSError and a ValueError.
        return shutil.get_terminal_size().columns


class _NullStream:
    """A stream that discards what is written, for a process with no stderr."""

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


# Every renderer that may hold a progress line open, for `close_progress_lines`.
_RENDERERS: weakref.WeakSet[TerminalRenderer] = weakref.WeakSet()


def close_progress_lines() -> None:
    """End any progress line a renderer left open, before something else writes.

    Text written straight to the stream -- a log record, `cli._say` -- would
    otherwise continue the line a carriage return left the cursor on.
    """
    for renderer in list(_RENDERERS):
        try:
            renderer.close_line()
        except Exception:  # noqa: BLE001
            # That renderer's stream is closed, gone or refuses the write, so
            # there is no line on it left to end. Not logged: this runs inside
            # a logging filter, and a raise here would fail the log call.
            continue


class CloseProgressLine(logging.Filter):
    """A handler filter that ends an open progress line before the record is written.

    Filters run before the handler writes, so the record starts on its own
    line. It never drops a record.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        close_progress_lines()
        return True


# On a stream that is not a terminal -- a log file, CI -- a progress line is
# printed at most this often, plus one at every epoch end, so a six-hour run
# leaves a short log. A choice, not a measurement.
PLAIN_PROGRESS_EVERY_S = 120.0


class TerminalRenderer:
    """Renders an event stream for a person. Subscribe, don't print.

    `progress` events on a terminal rewrite one line in place with a carriage
    return; the line is ended with a newline at an epoch end and before any
    other event is printed. Off a terminal, a progress line is printed at most
    every `plain_progress_every_s` seconds and at every epoch end. `tty`
    overrides what `out.isatty()` says; a stream without one, or no stream
    at all (`sys.stderr` is None under pythonw), is not a terminal.

    Events can arrive from `progress.ProgressWatcher`'s thread while the main
    thread logs, so every write this renderer makes is under one lock.
    """

    SYMBOL = {"passed": "✓", "failed": "✗", "could_not_check": "?"}

    def __init__(
        self,
        out: TextIO | None = None,
        *,
        tty: bool | None = None,
        plain_progress_every_s: float = PLAIN_PROGRESS_EVERY_S,
    ):
        # No stream at all (`sys.stderr` is None under pythonw): write nowhere.
        # `print(file=None)` would fall back to stdout, which under `--json`
        # carries only the report.
        self._out = out if out is not None else (sys.stderr or cast(TextIO, _NullStream()))
        self._tty = tty if tty is not None else _is_terminal(self._out)
        self._plain_every_s = plain_progress_every_s
        # Width of a progress line on screen without its newline; 0 for none.
        self._open_width = 0
        self._last_plain: float | None = None
        self._lock = threading.RLock()
        _RENDERERS.add(self)

    def close_line(self) -> None:
        """End the progress line left open on the terminal, if there is one."""
        with self._lock:
            if self._open_width:
                self._open_width = 0
                print(file=self._out, flush=True)

    def __call__(self, event: Event) -> None:
        with self._lock:
            self._render(event)

    def _render(self, event: Event) -> None:
        d = event.data
        if event.kind == "progress":
            self._progress(event)
            return
        self.close_line()
        if event.kind == "progress_end":
            # The next training run's first record prints without waiting.
            self._last_plain = None
        elif event.kind == "stage_started":
            print(f"→ {event.stage}", file=self._out, flush=True)
        elif event.kind == "stage_finished":
            print(f"  {event.stage}: {d.get('status')}", file=self._out, flush=True)
        elif event.kind == "metric":
            value = d.get("value")
            ci = d.get("ci95")
            low, high = d.get("low"), d.get("high")
            shown = f"{value:.4f}" if isinstance(value, float) else value
            if isinstance(low, float) and isinstance(high, float):
                # A paired interval is not symmetric: show the ends its verdict was read from.
                suffix = f" [{low:+.4f}, {high:+.4f}]"
            else:
                suffix = f" ±{ci:.4f}" if isinstance(ci, float) else ""
            print(f"  {d.get('name')}: {shown}{suffix}", file=self._out, flush=True)
        elif event.kind == "check":
            mark = self.SYMBOL.get(d.get("outcome", ""), "?")
            caveat = d.get("caveat")
            if caveat and d.get("outcome") == "passed":
                # A pass with a known cost (`checks.Check.caveat`): never a plain ✓.
                mark = "!"
            line = f"  {mark} {d.get('name')} — {d.get('detail')}"
            if caveat:
                line += f" [! {caveat}]"
            print(line, file=self._out, flush=True)
        elif event.kind == "note":
            print(f"  {d.get('message')}", file=self._out, flush=True)

    def _progress(self, event: Event) -> None:
        text = f"  {event.data.get('message')}"
        epoch_end = bool(event.data.get("epoch_end"))
        if self._tty and self._out is not None:
            # One column short of the width: a line that fills it wraps, and a
            # carriage return then rewrites only the last row, leaving a copy
            # above on every update. Asked each time; the window can resize.
            width = _width(self._out)
            text = text[: max(width - 1, 1)]
            # Padded over the previous line rather than cleared with an ANSI
            # escape, which a console without VT processing prints literally.
            # The pad is capped at the same width: after the window narrows,
            # padding to the old line's length would wrap it.
            self._out.write("\r" + text.ljust(min(self._open_width, max(width - 1, 1))))
            if epoch_end:
                self._out.write("\n")
                self._open_width = 0
            else:
                self._open_width = len(text)
            self._out.flush()
            return
        due = self._last_plain is None or event.ts - self._last_plain >= self._plain_every_s
        if due or epoch_end:
            print(text, file=self._out, flush=True)
            self._last_plain = event.ts
