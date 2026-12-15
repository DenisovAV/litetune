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
from collections import deque
from collections.abc import Callable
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

# No time estimate before this many optimiser steps, or this fraction of the
# run's steps if that is more (`estimate_from`). Choices, not measurements.
ESTIMATE_AFTER_STEPS = 5
ESTIMATE_AFTER_FRACTION = 0.1

# The window `Pace` measures over: from the newest record back to the latest
# earlier one at least this many steps or this many seconds before it. Choices,
# not measurements: wide enough that one odd step does not swing the estimate,
# narrow enough that a warm-up drops out of it within a few steps.
PACE_WINDOW_STEPS = 5
PACE_WINDOW_S = 60.0

# Records `Pace` keeps. Records come at most every PROGRESS_EVERY_S, so a
# window of PACE_WINDOW_S spans about a dozen; this leaves room for epoch ends.
PACE_HISTORY = 64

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
    `start` is the step a resumed run starts after (0 for a fresh one): its
    records carry it as `from_step`, because `seconds` counts from when this
    process created its `Progress` and covers only the steps after `start`.
    `loss` may be a number, None or a callable returning one; a callable is
    only called when a record is written, so a caller can pass `loss.item`
    without a device sync on every step.

    A record is written at most every PROGRESS_EVERY_S seconds from `step`,
    always for the first step, and always from `epoch_end`. If a record cannot
    be built or written -- the file, the loss callable, a value that is not a
    number -- the script says so once on stderr and goes on training without
    progress: it is commentary, and the run is the result.
    """

    def __init__(self, path, epochs, steps, start=0):
        self.path = path
        self.epochs = epochs
        self.steps = steps
        self.start = start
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
        # Everything that can raise is inside the `try`, building the record
        # as well as writing it: nothing here may end the training run.
        try:
            value = loss() if callable(loss) else loss
            # `epochs` as requested, which may be fractional (2.5); a NaN or
            # infinite loss is written as JSON's NaN/Infinity, as json.dumps does.
            record = {
                "epoch": int(epoch),
                "epochs": self.epochs,
                "step": int(step),
                "steps": int(self.steps),
                "loss": None if value is None else float(value),
                "seconds": round(now - self.started, 3),
                "epoch_end": bool(epoch_end),
                "from_step": int(self.start),
            }
            line = _progress_json.dumps(record) + "\n"
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line)
        except Exception as exc:
            self.broken = True
            print(
                f"progress records stopped: could not write {self.path}: "
                f"{type(exc).__name__}: {exc}",
                file=_progress_sys.stderr,
                flush=True,
            )

'''
)


@dataclass(frozen=True)
class ProgressRecord:
    """One record a training script appended, checked."""

    epoch: int
    # As requested: a fractional number of epochs (`tune.epoch_schedule`)
    # runs ceil(epochs) of them, the last one partial.
    epochs: float
    step: int
    steps: int
    loss: float | None
    seconds: float
    epoch_end: bool
    # The step a resumed run started after; `seconds` covers the steps since.
    # 0 for a run that started at the beginning, and for a record without it.
    from_step: int = 0

    @classmethod
    def parse(cls, line: str) -> ProgressRecord:
        """The record on one line. Raises ValueError for anything else."""
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"not JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"not a JSON object: {type(data).__name__}")
        counts = {name: _count(data, name) for name in ("epoch", "step", "steps")}
        epochs = _finite(data.get("epochs"))
        if epochs is None or epochs <= 0:
            raise ValueError(f"epochs is not a positive number: {data.get('epochs')!r}")
        if counts["epoch"] > math.ceil(epochs):
            raise ValueError(f"epoch {counts['epoch']} of {epochs:g}")
        if counts["step"] > counts["steps"]:
            raise ValueError(f"step {counts['step']} of {counts['steps']}")
        # None is a record's way of saying no step has a loss yet. NaN and
        # infinity are a diverged run's loss, and are shown as they are: a
        # record dropped for them would freeze the line on exactly the run
        # someone needs to see.
        raw_loss = data.get("loss")
        if raw_loss is not None and (
            isinstance(raw_loss, bool) or not isinstance(raw_loss, int | float)
        ):
            raise ValueError(f"loss is not a number: {raw_loss!r}")
        loss = None if raw_loss is None else float(raw_loss)
        seconds = _finite(data.get("seconds"))
        if seconds is None or seconds < 0:
            raise ValueError(f"seconds is not a non-negative number: {data.get('seconds')!r}")
        epoch_end = data.get("epoch_end", False)
        if not isinstance(epoch_end, bool):
            raise ValueError(f"epoch_end is not a boolean: {epoch_end!r}")
        from_step = _count(data, "from_step") if "from_step" in data else 0
        if from_step > counts["step"]:
            raise ValueError(f"from_step {from_step} is past step {counts['step']}")
        return cls(
            epoch=counts["epoch"],
            epochs=epochs,
            step=counts["step"],
            steps=counts["steps"],
            loss=loss,
            seconds=seconds,
            epoch_end=epoch_end,
            from_step=from_step,
        )

    @property
    def stepped(self) -> int:
        """Steps this process took: `step` less the step a resumed run started after."""
        return self.step - self.from_step

    def too_early(self) -> bool:
        """Whether this process has taken too few steps to estimate from (`estimate_from`)."""
        return self.stepped < estimate_from(self.steps - self.from_step)

    def eta_seconds(self) -> float | None:
        """Seconds of training left at the mean pace so far; None too early to say.

        The mean is over every step this process took, so a slow first step
        weighs on it until later steps outnumber it. `Pace` uses it only until
        it has a window of recent records. Either way there is none before
        `estimate_from` steps of this process, and it covers the training loop
        only, not what the script does after it (a held-out pass, a merge, the
        save).
        """
        if self.too_early() or self.seconds <= 0:
            return None
        return self.seconds / self.stepped * (self.steps - self.step)

    def as_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "epochs": int(self.epochs) if self.epochs.is_integer() else self.epochs,
            "step": self.step,
            "steps": self.steps,
            "loss": self.loss,
            "seconds": self.seconds,
            "epoch_end": self.epoch_end,
            "from_step": self.from_step,
        }


def estimate_from(steps: int) -> int:
    """The first step with a time estimate: ESTIMATE_AFTER_STEPS, or a tenth of the run.

    A choice: a slow first step weighs on a mean over few steps the most, and
    an estimate taken there overstates what is left.
    """
    return max(ESTIMATE_AFTER_STEPS, math.ceil(steps * ESTIMATE_AFTER_FRACTION))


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


class Pace:
    """Time left from the recent pace, fed every record in the order they came.

    The pace is the seconds per step between the newest record and the latest
    earlier one at least PACE_WINDOW_STEPS steps or PACE_WINDOW_S seconds
    before it. Every record is written after its step, so a window that starts
    at the step-1 record leaves step 1's own time -- the warm-up -- out. Until
    there is such a window, or if the clock in the records runs backwards, it
    is the mean so far (`ProgressRecord.eta_seconds`). Nothing before
    `estimate_from` steps.
    """

    def __init__(self) -> None:
        self._history: deque[tuple[int, float]] = deque(maxlen=PACE_HISTORY)

    def eta_seconds(self, record: ProgressRecord) -> float | None:
        base = self._window_start(record)
        self._history.append((record.step, record.seconds))
        if record.too_early():
            return None
        if base is None:
            return record.eta_seconds()
        steps = record.step - base[0]
        seconds = record.seconds - base[1]
        if seconds <= 0:
            return record.eta_seconds()
        return seconds / steps * (record.steps - record.step)

    def _window_start(self, record: ProgressRecord) -> tuple[int, float] | None:
        for step, seconds in reversed(self._history):
            if step >= record.step:
                continue
            if record.step - step >= PACE_WINDOW_STEPS or record.seconds - seconds >= PACE_WINDOW_S:
                return step, seconds
        return None


def describe(record: ProgressRecord, eta_seconds: float | None, label: str | None = None) -> str:
    """The line a person reads: epoch, step, loss and, when there is one, what is left.

    `label`, when given, starts the line: in front, so a terminal too narrow
    for the whole line still shows it.
    """
    loss = "n/a" if record.loss is None else f"{record.loss:.4f}"
    # `:g` shows 2.0 as 2 and 2.5 as 2.5; `.4f` shows NaN as nan.
    line = f"epoch {record.epoch}/{record.epochs:g}  step {record.step}/{record.steps}  loss {loss}"
    if label:
        line = f"{label}: {line}"
    if record.epoch_end and record.step >= record.steps:
        return f"{line}  training loop done"
    return line if eta_seconds is None else f"{line}  {format_eta(eta_seconds)}"


def emit(
    events: EventStream,
    record: ProgressRecord,
    eta_seconds: float | None,
    label: str | None = None,
) -> None:
    """One `progress` event for one record."""
    events.progress(
        describe(record, eta_seconds, label),
        **record.as_dict(),
        eta_seconds=None if eta_seconds is None else round(eta_seconds, 1),
        **({"label": label} if label else {}),
    )


def fresh_progress_file(path: Path) -> Path | None:
    """`path` with any previous run's records removed; None when they could not be.

    A previous run's records would be read as this run's. When they cannot be
    removed -- the path is a directory, or Windows holds the file open -- the
    run goes ahead without progress rather than failing over commentary.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning(
            "could not remove the previous progress file %s; no progress this run",
            path,
            exc_info=True,
        )
        return None
    return path


class ProgressWatcher:
    """Tails a progress file from a thread and emits a `progress` event per record.

    Used as a context manager around the blocking `StageEnv.run`. The thread
    stops and is joined on exit; when the block ended normally the file is
    read once more, so records written after the last poll still arrive, in
    order, before anything the caller emits next.

    A file that does not exist yet is a script that has not written a record
    yet. The first line that does not parse is logged at warning and the rest
    are counted, with one summary at the end. A file that exists but cannot be
    read is logged at warning and not read again.

    Progress must never fail or change a training run. Whatever a subscriber
    raises -- a renderer writing to a closed stderr -- is logged, ends progress
    for this watcher, and does not leave `__exit__`. However the block ends,
    a `progress_end` event follows the last record, so a renderer can end a
    line it left open -- unless a subscriber has failed, which ends progress
    without one. `path` None watches nothing (`fresh_progress_file`).
    `label` starts every line (`describe`): `tune` marks a run retried on the
    CPU with it.
    """

    def __init__(
        self,
        path: Path | None,
        events: EventStream,
        poll_s: float = POLL_S,
        *,
        label: str | None = None,
    ) -> None:
        self._path = path
        self._label = label
        self._events = events
        self._poll_s = poll_s
        self._offset = 0
        self._pending = b""
        self._unreadable = False
        self._failed = False
        self._pace = Pace()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="litetune-progress", daemon=True)
        self.records = 0
        self.malformed = 0

    def __enter__(self) -> ProgressWatcher:
        if self._path is not None:
            self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        if exc_type is None:
            self._guarded(self.read_new)
            if self._pending.strip():
                # A script killed part way through a write leaves this.
                logger.warning(
                    "ignoring an unfinished progress record at the end of %s: %r",
                    self._path,
                    self._pending[:200],
                )
        if self.malformed > 1:
            logger.warning("%d progress records in all did not parse", self.malformed)
        if self.records:
            self._guarded(self._events.progress_end)

    def _guarded(self, step: Callable[[], None]) -> None:
        # The boundary between progress and the run: anything a subscriber
        # raises stops here, logged with its traceback, and progress stops
        # with it rather than failing the same way on every record.
        if self._failed:
            return
        try:
            step()
        except Exception:
            self._failed = True
            logger.exception("progress reporting stopped; training continues without it")

    def _run(self) -> None:
        while not self._stop.wait(self._poll_s) and not self._failed:
            self._guarded(self.read_new)

    def read_new(self) -> None:
        """Emit every complete record appended since the last read."""
        with self._lock:
            if self._unreadable or self._failed or self._path is None:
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
                    record = self._parse(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    self.malformed += 1
                    if self.malformed == 1:
                        logger.warning(
                            "skipping a progress record that does not parse: %s "
                            "(later ones are counted, not logged)",
                            exc,
                        )
                    continue
                self.records += 1
                self._emit(record)

    # A training script's records. A watcher of another script's records overrides the two
    # (`int4_gptq.GptqProgressWatcher`); what `_emit` raises is a subscriber's, not a record's.

    def _parse(self, line: str) -> Any:
        """The record on one line; ValueError for a line that is not one."""
        return ProgressRecord.parse(line)

    def _emit(self, record: Any) -> None:
        emit(self._events, record, self._pace.eta_seconds(record), self._label)
