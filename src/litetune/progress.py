"""Training progress while a training script is still running.

A training script reports nothing until it finishes: its per-epoch losses come
back in the metrics file it writes at the end, and a long CPU run used to show
"training lora on train.jsonl" and nothing else until then (issue #134).

The contract is a file, not the child's stdout. Each training script appends
one JSON object per line to the path its spec names as `progress_out`, and the
parent tails that file from a thread while `StageEnv.run` waits on the child.
Reading the child's pipes while it runs would mean replacing `communicate` in
`envs._run_guarded` and its Windows job-object twin, which carry the timeout,
the kill and the drain; a file leaves all of that as it was.

Progress is commentary, never a result. A record that does not parse is
logged and skipped, a script that writes none still finishes the way it always
did, and nothing here reaches a report: the per-epoch losses a report carries
still come from the metrics file.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from litetune.events import EventStream

logger = logging.getLogger(__name__)

# Beside the script and its config in the run's workspace.
PROGRESS_FILE_NAME = "progress.jsonl"

# How often a training script appends a record, at most, between epoch ends.
# A choice, not a measurement: often enough that a terminal line moves, rarely
# enough that the file stays small over a six-hour run.
PROGRESS_EVERY_S = 5.0

# How often the parent looks at the file. A choice, like the one above.
POLL_S = 1.0

# The script half. Training scripts cannot import litetune, so this text is
# concatenated into each of them, as `devices.MPS_SCRIPT_SOURCE` is. It uses
# the standard library only.
PROGRESS_SCRIPT_SOURCE = (
    f"\nPROGRESS_EVERY_S = {PROGRESS_EVERY_S!r}\n"
    + r'''
import json as _progress_json
import sys as _progress_sys
import time as _progress_time


class Progress:
    """Appends progress records to `path` while the loop runs; does nothing for None.

    `epoch` is 1-based. `step` counts optimiser steps over the whole run and
    `steps` is the run's total, so the parent can estimate what is left.
    `loss` may be a number, None or a callable returning one; a callable is
    only called when a record is written, so a caller can pass `loss.item`
    without a device sync on every step.

    A record is written at most every PROGRESS_EVERY_S seconds from `step`,
    always for the first step, and always from `epoch_end`. If the file
    cannot be written, the script says so once on stderr and goes on
    training without progress: it is commentary, and the run is the result.
    """

    def __init__(self, path, epochs, steps):
        self.path = path
        self.epochs = epochs
        self.steps = steps
        self.started = _progress_time.monotonic()
        self.last = None
        self.broken = False

    def step(self, epoch, step, loss):
        now = _progress_time.monotonic()
        if self.last is not None and now - self.last < PROGRESS_EVERY_S:
            return
        self._write(epoch, step, loss, False, now)

    def epoch_end(self, epoch, step, loss):
        self._write(epoch, step, loss, True, _progress_time.monotonic())

    def _write(self, epoch, step, loss, epoch_end, now):
        self.last = now
        if self.path is None or self.broken:
            return
        value = loss() if callable(loss) else loss
        record = {
            "epoch": int(epoch),
            "epochs": int(self.epochs),
            "step": int(step),
            "steps": int(self.steps),
            "loss": None if value is None else float(value),
            "seconds": round(now - self.started, 3),
            "epoch_end": bool(epoch_end),
        }
        try:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(_progress_json.dumps(record) + "\n")
        except OSError as exc:
            self.broken = True
            print(
                f"progress records stopped: could not write {self.path}: {exc}",
                file=_progress_sys.stderr,
                flush=True,
            )

'''
)


@dataclass(frozen=True)
class ProgressRecord:
    """One record a training script appended, checked."""

    epoch: int
    epochs: int
    step: int
    steps: int
    loss: float | None
    seconds: float
    epoch_end: bool

    @classmethod
    def parse(cls, line: str) -> ProgressRecord:
        """The record on one line. Raises ValueError for anything else."""
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"not JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"not a JSON object: {type(data).__name__}")
        counts = {name: _count(data, name) for name in ("epoch", "epochs", "step", "steps")}
        if counts["epoch"] > counts["epochs"]:
            raise ValueError(f"epoch {counts['epoch']} of {counts['epochs']}")
        if counts["step"] > counts["steps"]:
            raise ValueError(f"step {counts['step']} of {counts['steps']}")
        # None is a record's way of saying no step has a loss yet; anything
        # else has to be a finite number.
        raw_loss = data.get("loss")
        loss = None if raw_loss is None else _finite(raw_loss)
        if raw_loss is not None and loss is None:
            raise ValueError(f"loss is not a finite number: {raw_loss!r}")
        seconds = _finite(data.get("seconds"))
        if seconds is None or seconds < 0:
            raise ValueError(f"seconds is not a non-negative number: {data.get('seconds')!r}")
        epoch_end = data.get("epoch_end", False)
        if not isinstance(epoch_end, bool):
            raise ValueError(f"epoch_end is not a boolean: {epoch_end!r}")
        return cls(
            epoch=counts["epoch"],
            epochs=counts["epochs"],
            step=counts["step"],
            steps=counts["steps"],
            loss=loss,
            seconds=seconds,
            epoch_end=epoch_end,
        )

    def eta_seconds(self) -> float | None:
        """Seconds of training left at the pace so far; None before any step.

        The pace is the mean over every step so far, so a slow first step
        (loading, compiling) weighs on it until later steps outnumber it. It
        covers the training loop only: the merge and the save that follow are
        not in it.
        """
        if self.step <= 0 or self.seconds <= 0:
            return None
        return self.seconds / self.step * (self.steps - self.step)

    def as_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "epochs": self.epochs,
            "step": self.step,
            "steps": self.steps,
            "loss": self.loss,
            "seconds": self.seconds,
            "epoch_end": self.epoch_end,
        }


def _count(data: dict[str, Any], name: str) -> int:
    value = data.get(name)
    # bool is an int; `true` is not a step count.
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} is not a non-negative integer: {value!r}")
    return value


def _finite(value: object) -> float | None:
    """`value` as a float when it is a finite JSON number; None when it is not one."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def format_eta(seconds: float | None) -> str:
    """'about 14 min of training left', rounded so it claims no precision."""
    if seconds is None:
        return "time left not known yet"
    if seconds < 60:
        return "under a minute of training left"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"about {minutes} min of training left"
    hours, rest = divmod(minutes, 60)
    return f"about {hours} h {rest} min of training left"


def describe(record: ProgressRecord) -> str:
    """The line a person reads: epoch, step, loss and what is left."""
    loss = "n/a" if record.loss is None else f"{record.loss:.4f}"
    if record.epoch_end and record.step >= record.steps:
        left = "training loop done"
    else:
        left = format_eta(record.eta_seconds())
    return (
        f"epoch {record.epoch}/{record.epochs}  step {record.step}/{record.steps}  "
        f"loss {loss}  {left}"
    )


def emit(events: EventStream, record: ProgressRecord) -> None:
    """One `progress` event for one record."""
    eta = record.eta_seconds()
    events.progress(
        describe(record),
        **record.as_dict(),
        eta_seconds=None if eta is None else round(eta, 1),
    )


class ProgressWatcher:
    """Tails a progress file from a thread and emits a `progress` event per record.

    Used as a context manager around the blocking `StageEnv.run`. The thread
    stops and is joined on exit; when the block ended normally the file is
    read once more, so records written after the last poll still arrive, in
    order, before anything the caller emits next.

    A file that does not exist yet is a script that has not written a record
    yet. A line that does not parse is logged at warning and skipped. A file
    that exists but cannot be read is logged at warning and not read again:
    training goes on, without progress, rather than ending over commentary.
    """

    def __init__(self, path: Path, events: EventStream, poll_s: float = POLL_S) -> None:
        self._path = path
        self._events = events
        self._poll_s = poll_s
        self._offset = 0
        self._pending = b""
        self._unreadable = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="litetune-progress", daemon=True)
        self.records = 0
        self.malformed = 0

    def __enter__(self) -> ProgressWatcher:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()
        if exc_type is None:
            self.read_new()
            if self._pending.strip():
                # A script killed part way through a write leaves this.
                logger.warning(
                    "ignoring an unfinished progress record at the end of %s: %r",
                    self._path,
                    self._pending[:200],
                )

    def _run(self) -> None:
        # A thread's top level: an exception escaping here would end progress
        # with a traceback on stderr mid-run and nothing in the log.
        try:
            while not self._stop.wait(self._poll_s):
                self.read_new()
        except Exception:
            logger.exception("progress reporting stopped; training continues without it")

    def read_new(self) -> None:
        """Emit every complete record appended since the last read."""
        with self._lock:
            if self._unreadable:
                return
            try:
                with self._path.open("rb") as handle:
                    handle.seek(self._offset)
                    chunk = handle.read()
            except FileNotFoundError:
                return
            except OSError:
                logger.warning(
                    "could not read the progress file %s; no more progress this run",
                    self._path,
                    exc_info=True,
                )
                self._unreadable = True
                return
            self._offset += len(chunk)
            *lines, self._pending = (self._pending + chunk).split(b"\n")
            for raw in lines:
                if not raw.strip():
                    continue
                try:
                    record = ProgressRecord.parse(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    self.malformed += 1
                    logger.warning("skipping a progress record that does not parse: %s", exc)
                    continue
                self.records += 1
                emit(self._events, record)
