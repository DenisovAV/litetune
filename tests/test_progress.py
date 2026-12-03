"""Training progress: the script's writer, the parent's reader, the terminal line.

No subprocess and no torch: the script half is `exec`'d here, as the training
scripts' other helpers are, and the reader is pointed at files this test writes.
"""

from __future__ import annotations

import io
import json
import logging
import threading
from pathlib import Path
from typing import Any

import pytest

from litetune.events import Event, EventStream, TerminalRenderer
from litetune.progress import (
    PROGRESS_SCRIPT_SOURCE,
    ProgressRecord,
    ProgressWatcher,
    describe,
    format_eta,
)


def _record(**overrides: Any) -> dict[str, Any]:
    record = {
        "epoch": 1,
        "epochs": 2,
        "step": 10,
        "steps": 100,
        "loss": 0.21,
        "seconds": 20.0,
        "epoch_end": False,
    }
    record.update(overrides)
    return record


def _line(**overrides: Any) -> str:
    return json.dumps(_record(**overrides)) + "\n"


# -- parsing and the estimate -------------------------------------------------


def test_a_record_parses_into_its_fields():
    record = ProgressRecord.parse(_line())
    assert record == ProgressRecord(
        epoch=1, epochs=2, step=10, steps=100, loss=0.21, seconds=20.0, epoch_end=False
    )


def test_a_record_without_a_loss_yet_parses():
    assert ProgressRecord.parse(_line(loss=None)).loss is None


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[1, 2]",
        _line(step=True),
        _line(step=-1),
        _line(step=1.5),
        _line(step=101),
        _line(epoch=3),
        _line(loss="0.2"),
        _line(loss=float("nan")),
        _line(seconds=-1.0),
        _line(seconds=None),
        _line(epoch_end="yes"),
        json.dumps({k: v for k, v in _record().items() if k != "steps"}),
    ],
)
def test_anything_else_is_refused(line):
    with pytest.raises(ValueError):
        ProgressRecord.parse(line)


def test_the_estimate_is_the_pace_so_far_times_what_is_left():
    # Ten steps in 20 s, ninety to go: 180 s.
    assert ProgressRecord.parse(_line()).eta_seconds() == pytest.approx(180.0)


def test_there_is_no_estimate_before_a_step():
    assert ProgressRecord.parse(_line(step=0, seconds=0.0)).eta_seconds() is None


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (None, "time left not known yet"),
        (0.0, "under a minute of training left"),
        (59.0, "under a minute of training left"),
        (14 * 60 + 10, "about 14 min of training left"),
        (14 * 60 + 50, "about 15 min of training left"),
        (2 * 3600 + 5 * 60, "about 2 h 5 min of training left"),
    ],
)
def test_the_estimate_is_said_in_rounded_minutes(seconds, text):
    assert format_eta(seconds) == text


def test_the_line_names_epoch_step_loss_and_what_is_left():
    record = ProgressRecord.parse(_line(seconds=840.0, step=50))
    assert describe(record) == (
        "epoch 1/2  step 50/100  loss 0.2100  about 14 min of training left"
    )


def test_the_last_epoch_end_says_the_loop_is_done():
    record = ProgressRecord.parse(_line(epoch=2, step=100, epoch_end=True))
    assert describe(record).endswith("training loop done")


# -- the reader ---------------------------------------------------------------


def _collect() -> tuple[EventStream, list[Event]]:
    seen: list[Event] = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)
    return events, seen


def test_a_missing_file_is_no_records_yet(tmp_path):
    events, seen = _collect()
    watcher = ProgressWatcher(tmp_path / "progress.jsonl", events)
    watcher.read_new()
    assert seen == []


def test_only_complete_lines_are_read_and_a_partial_one_waits(tmp_path):
    path = tmp_path / "progress.jsonl"
    events, seen = _collect()
    watcher = ProgressWatcher(path, events)
    first, second = _line(step=1), _line(step=2)
    path.write_text(first + second[:10], encoding="utf-8")
    watcher.read_new()
    assert [e.data["step"] for e in seen] == [1]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(second[10:])
    watcher.read_new()
    assert [e.data["step"] for e in seen] == [1, 2]
    assert seen[1].kind == "progress"
    assert seen[1].data["eta_seconds"] == pytest.approx(20.0 / 2 * 98, abs=0.1)


def test_a_line_that_does_not_parse_is_logged_and_skipped(tmp_path, caplog):
    path = tmp_path / "progress.jsonl"
    path.write_bytes(b"garbage\n\xff\xfe\n\n" + _line(step=3).encode())
    events, seen = _collect()
    watcher = ProgressWatcher(path, events)
    with caplog.at_level(logging.WARNING, logger="litetune.progress"):
        watcher.read_new()
    assert [e.data["step"] for e in seen] == [3]
    assert (watcher.records, watcher.malformed) == (1, 2)
    assert caplog.text.count("skipping a progress record") == 2


def test_a_file_that_cannot_be_read_stops_progress_and_says_so(tmp_path, caplog):
    path = tmp_path / "progress.jsonl"
    path.mkdir()
    events, seen = _collect()
    watcher = ProgressWatcher(path, events)
    with caplog.at_level(logging.WARNING, logger="litetune.progress"):
        watcher.read_new()
        watcher.read_new()
    assert seen == []
    assert caplog.text.count("could not read the progress file") == 1


def test_the_watcher_reads_while_the_block_runs_and_drains_at_the_end(tmp_path):
    path = tmp_path / "progress.jsonl"
    events, seen = _collect()
    arrived = threading.Event()
    events.subscribe(lambda event: arrived.set())
    with ProgressWatcher(path, events, poll_s=0.01):
        path.write_text(_line(step=1), encoding="utf-8")
        # Read by the thread, not by the exit: the block is still running.
        assert arrived.wait(timeout=10)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(_line(step=2, epoch_end=True))
    assert [e.data["step"] for e in seen] == [1, 2]


def test_the_watcher_does_not_drain_when_the_block_raised(tmp_path):
    path = tmp_path / "progress.jsonl"
    events, seen = _collect()
    with pytest.raises(TimeoutError), ProgressWatcher(path, events, poll_s=3600):
        path.write_text(_line(), encoding="utf-8")
        raise TimeoutError
    assert seen == []


# -- the script half ----------------------------------------------------------


@pytest.fixture
def script_progress(monkeypatch) -> tuple[Any, list[float]]:
    """The script's `Progress` class, on a clock this test moves."""
    namespace: dict[str, Any] = {"__name__": "progress_script_under_test"}
    exec(compile(PROGRESS_SCRIPT_SOURCE, "progress_script.py", "exec"), namespace)  # noqa: S102
    clock = [100.0]
    monkeypatch.setattr(namespace["_progress_time"], "monotonic", lambda: clock[0])
    return namespace["Progress"], clock


def _written(path: Path) -> list[ProgressRecord]:
    return [ProgressRecord.parse(line) for line in path.read_text().splitlines()]


def test_the_script_writes_the_first_step_then_at_most_every_few_seconds(script_progress, tmp_path):
    progress_class, clock = script_progress
    path = tmp_path / "progress.jsonl"
    progress = progress_class(str(path), 2, 4)
    clock[0] += 1.0
    progress.step(1, 1, 0.9)
    clock[0] += 1.0
    progress.step(1, 2, 0.8)  # 1 s after the last record: skipped
    clock[0] += 5.0
    progress.step(2, 3, 0.7)  # 6 s after it: written
    progress.epoch_end(2, 4, 0.6)  # an epoch end always is
    assert [(r.step, r.loss, r.seconds, r.epoch_end) for r in _written(path)] == [
        (1, 0.9, 1.0, False),
        (3, 0.7, 7.0, False),
        (4, 0.6, 7.0, True),
    ]
    assert {(r.epochs, r.steps) for r in _written(path)} == {(2, 4)}


def test_a_callable_loss_is_read_only_when_a_record_is_written(script_progress, tmp_path):
    progress_class, _ = script_progress
    calls: list[int] = []

    def loss() -> float:
        calls.append(1)
        return 0.5

    progress = progress_class(str(tmp_path / "progress.jsonl"), 1, 3)
    progress.step(1, 1, loss)
    progress.step(1, 2, loss)
    progress.epoch_end(1, 3, None)
    assert len(calls) == 1
    assert _written(tmp_path / "progress.jsonl")[-1].loss is None


def test_without_a_path_the_script_writes_nothing(script_progress, tmp_path):
    progress_class, _ = script_progress
    progress = progress_class(None, 1, 1)
    progress.step(1, 1, 0.5)
    progress.epoch_end(1, 1, 0.5)
    assert list(tmp_path.iterdir()) == []


def test_a_progress_file_that_cannot_be_written_is_said_once(script_progress, tmp_path, capsys):
    progress_class, _ = script_progress
    blocked = tmp_path / "progress.jsonl"
    blocked.mkdir()
    progress = progress_class(str(blocked), 1, 2)
    progress.step(1, 1, 0.5)
    progress.epoch_end(1, 2, 0.5)
    assert capsys.readouterr().err.count("progress records stopped") == 1


# -- the terminal -------------------------------------------------------------


def _progress_event(ts: float, step: int, epoch_end: bool = False, message: str = "") -> Event:
    return Event(
        kind="progress",
        data={"message": message or f"step {step}", "step": step, "epoch_end": epoch_end},
        ts=ts,
    )


def test_on_a_terminal_progress_rewrites_one_line():
    out = io.StringIO()
    render = TerminalRenderer(out, tty=True)
    render(_progress_event(0.0, 1, message="step 10 of many"))
    render(_progress_event(1.0, 2, message="step 11"))
    # The shorter line is padded over the longer one, with no newline yet.
    assert out.getvalue() == "\r  step 10 of many\r  step 11        "
    render(Event(kind="note", data={"message": "next"}))
    assert out.getvalue().endswith("  step 11        \n  next\n")


def test_on_a_terminal_an_epoch_end_keeps_its_line():
    out = io.StringIO()
    render = TerminalRenderer(out, tty=True)
    render(_progress_event(0.0, 1))
    render(_progress_event(1.0, 5, epoch_end=True))
    render(_progress_event(2.0, 6))
    render(Event(kind="note", data={"message": "next"}))
    assert out.getvalue() == "\r  step 1\r  step 5\n\r  step 6\n  next\n"


def test_off_a_terminal_progress_is_a_plain_line_now_and_then():
    out = io.StringIO()
    render = TerminalRenderer(out, tty=False, plain_progress_every_s=60.0)
    render(_progress_event(0.0, 1))
    render(_progress_event(30.0, 2))
    render(_progress_event(61.0, 3))
    render(_progress_event(62.0, 4, epoch_end=True))
    render(_progress_event(70.0, 5))
    assert out.getvalue() == "  step 1\n  step 3\n  step 4\n"


def test_the_renderer_asks_the_stream_whether_it_is_a_terminal():
    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    out = Terminal()
    TerminalRenderer(out)(_progress_event(0.0, 1))
    assert out.getvalue() == "\r  step 1"
