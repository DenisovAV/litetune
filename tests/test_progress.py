"""Training progress: the script's writer, the parent's reader, the terminal line.

No subprocess and no torch: the script half is `exec`'d here, as the training
scripts' other helpers are, and the reader is pointed at files this test writes.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from litetune import events as events_module
from litetune.events import (
    CloseProgressLine,
    Event,
    EventStream,
    TerminalRenderer,
    close_progress_lines,
)
from litetune.progress import (
    PROGRESS_SCRIPT_SOURCE,
    Pace,
    ProgressRecord,
    ProgressWatcher,
    describe,
    format_eta,
    fresh_progress_file,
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
        _line(loss=True),
        _line(epochs=0),
        _line(epochs="2"),
        _line(epochs=float("inf")),
        _line(epoch=4, epochs=2.5),
        _line(seconds=-1.0),
        _line(seconds=None),
        _line(epoch_end="yes"),
        json.dumps({k: v for k, v in _record().items() if k != "steps"}),
    ],
)
def test_anything_else_is_refused(line):
    with pytest.raises(ValueError):
        ProgressRecord.parse(line)


@pytest.mark.parametrize(("value", "shown"), [("NaN", "nan"), ("Infinity", "inf")])
def test_a_diverged_loss_is_a_record_and_is_shown_as_it_is(value, shown):
    # What `json.dumps` writes for float("nan") and float("inf"): a diverged
    # run must keep moving its line, not have every record dropped.
    record = ProgressRecord.parse(_line().replace("0.21", value))
    assert describe(record, None).split("  ")[2] == f"loss {shown}"


def test_fractional_epochs_are_shown_as_requested():
    record = ProgressRecord.parse(_line(epoch=3, epochs=2.5, step=90))
    assert record.epochs == 2.5
    assert describe(record, None).startswith("epoch 3/2.5  step 90/100")
    assert describe(ProgressRecord.parse(_line(epochs=2.0)), None).startswith("epoch 1/2  ")


def test_the_estimate_is_the_pace_so_far_times_what_is_left():
    # Ten steps in 20 s, ninety to go: 180 s.
    assert ProgressRecord.parse(_line()).eta_seconds() == pytest.approx(180.0)


def test_a_resumed_run_estimates_from_the_steps_it_took_itself():
    # Resumed after step 50: this process took ten steps in 20 s, forty to go.
    record = ProgressRecord.parse(_line(step=60, from_step=50))
    assert record.from_step == 50
    assert record.eta_seconds() == pytest.approx(80.0)
    # Two steps of its own are too few, however far into the run they are.
    assert ProgressRecord.parse(_line(step=52, from_step=50)).eta_seconds() is None
    assert Pace().eta_seconds(ProgressRecord.parse(_line(step=52, from_step=50))) is None


def test_how_early_is_counted_from_the_steps_left_at_the_resume():
    # 200 steps, resumed after 150: a tenth of the 50 left is 5, so ten steps
    # of this process are enough. A tenth of all 200 would be 20.
    record = ProgressRecord.parse(_line(step=160, steps=200, from_step=150))
    assert not record.too_early()
    assert record.eta_seconds() == pytest.approx(80.0)


def test_the_progress_event_carries_the_step_a_resume_started_after(tmp_path):
    path = tmp_path / "progress.jsonl"
    path.write_text(_line(step=60, from_step=50), encoding="utf-8")
    seen: list[Event] = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    ProgressWatcher(path, events).read_new()

    (event,) = [e for e in seen if e.kind == "progress"]
    assert event.data["from_step"] == 50


@pytest.mark.parametrize("from_step", [-1, True, 11, "5"])
def test_a_from_step_that_is_not_one_before_this_step_is_refused(from_step):
    with pytest.raises(ValueError):
        ProgressRecord.parse(_line(from_step=from_step))


def test_the_script_writes_the_step_it_started_after(tmp_path):
    namespace: dict[str, Any] = {}
    exec(compile(PROGRESS_SCRIPT_SOURCE, "progress.py", "exec"), namespace)  # noqa: S102
    path = tmp_path / "progress.jsonl"
    namespace["Progress"](str(path), 2, 10, 6).epoch_end(2, 10, 0.5)
    namespace["Progress"](str(path), 2, 10).epoch_end(2, 10, 0.5)
    first, second = (ProgressRecord.parse(line) for line in path.read_text().splitlines())
    assert (first.from_step, second.from_step) == (6, 0)


def test_there_is_no_estimate_before_a_step():
    assert ProgressRecord.parse(_line(step=0, seconds=0.0)).eta_seconds() is None


@pytest.mark.parametrize(
    ("steps", "first_estimated"),
    [
        # 10% of 136 steps, rounded up, is 14: the gemma-3-270m run whose
        # 43 s first step made step 1 read "about 1 h 37 min" for a 26 min run.
        (136, 14),
        # Never before step 5, however short the run.
        (10, 5),
    ],
)
def test_there_is_no_estimate_until_a_few_steps_have_passed(steps, first_estimated):
    before = ProgressRecord.parse(_line(step=first_estimated - 1, steps=steps, seconds=60.0))
    after = ProgressRecord.parse(_line(step=first_estimated, steps=steps, seconds=60.0))
    assert before.eta_seconds() is None
    assert Pace().eta_seconds(before) is None
    assert describe(before, None).endswith(f"step {first_estimated - 1}/{steps}  loss 0.2100")
    assert after.eta_seconds() is not None
    assert Pace().eta_seconds(after) is not None
    assert describe(after, after.eta_seconds()).endswith("of training left")


def _steady_run(steps: int, first_s: float, step_s: float) -> list[ProgressRecord]:
    """One record a step: a slow first step, then a steady pace."""
    return [
        ProgressRecord.parse(_line(step=step, steps=steps, seconds=first_s + (step - 1) * step_s))
        for step in range(1, steps + 1)
    ]


def test_the_first_estimate_is_the_steady_pace_not_the_warm_up():
    # A 136-step run with a 43 s first step, the shape of the run that showed
    # the mean's overestimate. With 10 s steps after it, step 14 has 122 steps,
    # 1220 s, left.
    pace = Pace()
    run = _steady_run(136, 43.0, 10.0)
    etas = [pace.eta_seconds(record) for record in run]
    first = next(i for i, eta in enumerate(etas) if eta is not None)
    assert first + 1 == 14
    assert etas[first] == pytest.approx(122 * 10.0)
    # The mean over every step, step 1 included, says more: what this replaces.
    mean = run[first].eta_seconds()
    assert mean is not None and mean > 1.2 * etas[first]


def test_the_window_reaches_back_at_least_a_few_steps():
    pace = Pace()
    # Step 1 takes 43 s, steps 2 to 15 one second each, then 1, 1, 1, 1, 6:
    # every window here is well under PACE_WINDOW_S.
    durations = [43.0] + [1.0] * 14 + [1.0, 1.0, 1.0, 1.0, 6.0]
    at = 0.0
    eta = None
    for step, took in enumerate(durations, start=1):
        at += took
        eta = pace.eta_seconds(ProgressRecord.parse(_line(step=step, steps=40, seconds=at)))
    # The window starts PACE_WINDOW_STEPS (5) back, at step 15: 10 s over five
    # steps, 2 s a step, twenty steps left. The last step alone would say 6 s
    # a step, the mean since step 1 about 3.4.
    assert eta == pytest.approx(20 * 2.0)


def test_the_window_reaches_back_a_minute_when_steps_are_slow():
    pace = Pace()
    # Step 6 at 100 s, step 8 at 220 s: two steps is under PACE_WINDOW_STEPS,
    # 120 s is over PACE_WINDOW_S, so the window is these two records.
    pace.eta_seconds(ProgressRecord.parse(_line(step=6, steps=20, seconds=100.0)))
    eta = pace.eta_seconds(ProgressRecord.parse(_line(step=8, steps=20, seconds=220.0)))
    assert eta == pytest.approx(60.0 * 12)


def test_a_record_too_close_is_not_a_window():
    pace = Pace()
    # Step 9 at 19 s, step 10 at 20 s: one step and one second, under both,
    # so the estimate is the mean so far.
    pace.eta_seconds(ProgressRecord.parse(_line(step=9, steps=100, seconds=19.0)))
    record = ProgressRecord.parse(_line(step=10, steps=100, seconds=20.0))
    assert pace.eta_seconds(record) == record.eta_seconds()


def test_without_a_window_yet_the_estimate_is_the_mean_so_far():
    record = ProgressRecord.parse(_line(step=10, steps=100, seconds=20.0))
    assert Pace().eta_seconds(record) == record.eta_seconds()


def test_a_repeated_step_is_never_a_window():
    # An epoch-end record repeats the step of the record before it. Were it a
    # window's start, the pace would divide by zero steps.
    pace = Pace()
    pace.eta_seconds(ProgressRecord.parse(_line(step=10, steps=100, seconds=20.0)))
    record = ProgressRecord.parse(_line(step=10, steps=100, seconds=90.0, epoch_end=True))
    assert pace.eta_seconds(record) == record.eta_seconds()


def test_time_running_backwards_falls_back_to_the_mean():
    pace = Pace()
    pace.eta_seconds(ProgressRecord.parse(_line(step=1, steps=100, seconds=500.0)))
    record = ProgressRecord.parse(_line(step=10, steps=100, seconds=20.0))
    assert pace.eta_seconds(record) == record.eta_seconds()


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
    assert describe(record, record.eta_seconds()) == (
        "epoch 1/2  step 50/100  loss 0.2100  about 14 min of training left"
    )


def test_the_last_epoch_end_says_the_loop_is_done():
    record = ProgressRecord.parse(_line(epoch=2, step=100, epoch_end=True))
    assert describe(record, 0.0).endswith("training loop done")


def test_an_earlier_epoch_end_says_what_is_left():
    record = ProgressRecord.parse(_line(epoch=1, step=50, epoch_end=True))
    assert describe(record, 600.0).endswith("about 10 min of training left")
    # And the last step without an epoch end is not "done" either.
    last = ProgressRecord.parse(_line(epoch=2, step=100, epoch_end=False))
    assert describe(last, 0.0).endswith("under a minute of training left")


def test_a_label_starts_the_line_and_rides_on_the_event(tmp_path):
    record = ProgressRecord.parse(_line(seconds=840.0, step=50))
    assert describe(record, record.eta_seconds(), "CPU retry") == (
        "CPU retry: epoch 1/2  step 50/100  loss 0.2100  about 14 min of training left"
    )
    path = tmp_path / "progress.jsonl"
    path.write_text(_line(step=1), encoding="utf-8")
    events, seen = _collect()
    ProgressWatcher(path, events, label="CPU retry").read_new()
    assert seen[0].data["label"] == "CPU retry"
    assert seen[0].data["message"].startswith("CPU retry: epoch 1/2  step 1/100")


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
    first, second = _line(step=1), _line(step=20)
    path.write_text(first + second[:10], encoding="utf-8")
    watcher.read_new()
    assert [e.data["step"] for e in seen] == [1]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(second[10:])
    watcher.read_new()
    assert [e.data["step"] for e in seen] == [1, 20]
    assert seen[1].kind == "progress"
    assert seen[0].data["eta_seconds"] is None
    assert seen[1].data["eta_seconds"] == pytest.approx(20.0 / 20 * 80, abs=0.1)


def test_the_watcher_estimates_from_the_recent_pace(tmp_path):
    path = tmp_path / "progress.jsonl"
    path.write_text(
        _line(step=1, steps=20, seconds=43.0) + _line(step=6, steps=20, seconds=48.0),
        encoding="utf-8",
    )
    events, seen = _collect()
    ProgressWatcher(path, events).read_new()
    # Steps 2 to 6 took a second each; the warm-up in step 1 is not in it.
    assert [e.data["eta_seconds"] for e in seen] == [None, 14.0]
    assert seen[1].data["message"].endswith("under a minute of training left")


def test_lines_that_do_not_parse_are_skipped_and_warned_about_once(tmp_path, caplog):
    path = tmp_path / "progress.jsonl"
    path.write_bytes(b"garbage\n\xff\xfe\n\n" + _line(step=3).encode() + b"[]\n")
    events, seen = _collect()
    with caplog.at_level(logging.WARNING, logger="litetune.progress"):
        with ProgressWatcher(path, events, poll_s=3600) as watcher:
            watcher.read_new()
            watcher.read_new()
    assert [e.data["step"] for e in seen if e.kind == "progress"] == [3]
    assert (watcher.records, watcher.malformed) == (1, 3)
    assert caplog.text.count("skipping a progress record") == 1
    assert "3 progress records in all did not parse" in caplog.text


def test_a_subscriber_that_fails_on_the_last_read_does_not_fail_the_block(tmp_path, caplog):
    path = tmp_path / "progress.jsonl"
    events = EventStream(echo_json=False)

    def closed_stderr(event: Event) -> None:
        raise ValueError("I/O operation on closed file")

    events.subscribe(closed_stderr)
    with caplog.at_level(logging.WARNING, logger="litetune.progress"):
        with ProgressWatcher(path, events, poll_s=3600):
            path.write_text(_line(), encoding="utf-8")
    assert "progress reporting stopped" in caplog.text


def test_a_failed_subscriber_is_not_called_again(tmp_path, caplog):
    path = tmp_path / "progress.jsonl"
    events = EventStream(echo_json=False)
    calls: list[str] = []

    def closed_stderr(event: Event) -> None:
        calls.append(event.kind)
        raise ValueError("I/O operation on closed file")

    events.subscribe(closed_stderr)
    with caplog.at_level(logging.WARNING, logger="litetune.progress"):
        with ProgressWatcher(path, events, poll_s=0.01):
            path.write_text(_line(step=1), encoding="utf-8")
            deadline = time.monotonic() + 10
            while not calls and time.monotonic() < deadline:
                time.sleep(0.01)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(_line(step=2))
            # Several polls' worth, then the read on exit and the end event.
            time.sleep(0.1)
    assert calls == ["progress"]
    assert caplog.text.count("progress reporting stopped") == 1


@pytest.mark.parametrize("raises", [False, True])
def test_the_watcher_ends_the_progress_line_however_the_block_ends(tmp_path, raises):
    path = tmp_path / "progress.jsonl"
    events, seen = _collect()
    with pytest.raises(TimeoutError) if raises else contextlib.nullcontext():
        with ProgressWatcher(path, events, poll_s=0.01) as watcher:
            path.write_text(_line(), encoding="utf-8")
            while not watcher.records:
                time.sleep(0.01)
            if raises:
                raise TimeoutError
    assert [e.kind for e in seen] == ["progress", "progress_end"]


def test_a_watcher_with_no_file_does_nothing(tmp_path):
    events, seen = _collect()
    with ProgressWatcher(None, events) as watcher:
        watcher.read_new()
    assert seen == []


def test_a_stale_file_that_cannot_be_removed_turns_progress_off(tmp_path, caplog):
    stale = tmp_path / "progress.jsonl"
    stale.mkdir()
    with caplog.at_level(logging.WARNING, logger="litetune.progress"):
        assert fresh_progress_file(stale) is None
    assert "no progress this run" in caplog.text
    (tmp_path / "other.jsonl").write_text("old\n", encoding="utf-8")
    assert fresh_progress_file(tmp_path / "other.jsonl") == tmp_path / "other.jsonl"
    assert not (tmp_path / "other.jsonl").exists()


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
    assert [e.data.get("step") for e in seen] == [1, 2, None]
    assert seen[-1].kind == "progress_end"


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


def test_the_script_writes_fractional_epochs_and_a_diverged_loss_as_they_are(
    script_progress, tmp_path
):
    progress_class, _ = script_progress
    path = tmp_path / "progress.jsonl"
    progress = progress_class(str(path), 2.5, 12)
    progress.epoch_end(3, 12, float("nan"))
    (record,) = _written(path)
    assert record.epochs == 2.5
    assert record.loss is not None and record.loss != record.loss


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


def test_a_record_that_cannot_be_built_stops_progress_not_training(
    script_progress, tmp_path, capsys
):
    progress_class, _ = script_progress

    def loss() -> float:
        raise RuntimeError("the device went away")

    # A loss that raises when read, and a step total that is not a number:
    # either would end the run if the record were built outside the guard.
    raising = progress_class(str(tmp_path / "a.jsonl"), 1, 2)
    raising.step(1, 1, loss)
    raising.epoch_end(1, 2, loss)
    wrong = progress_class(str(tmp_path / "b.jsonl"), 1, (1, 2))
    wrong.step(1, 1, 0.5)
    wrong.epoch_end(1, 2, 0.5)
    err = capsys.readouterr().err
    assert err.count("progress records stopped") == 2
    assert "the device went away" in err
    assert not (tmp_path / "a.jsonl").exists() and not (tmp_path / "b.jsonl").exists()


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


def test_an_epoch_end_then_the_end_of_progress_prints_no_blank_line():
    out = io.StringIO()
    render = TerminalRenderer(out, tty=True)
    render(_progress_event(0.0, 1))
    render(_progress_event(1.0, 5, epoch_end=True))
    render(Event(kind="progress_end"))
    render(Event(kind="note", data={"message": "next"}))
    assert out.getvalue() == "\r  step 1\r  step 5\n  next\n"


def test_a_closed_stream_is_not_a_terminal_and_does_not_raise():
    out = io.StringIO()
    out.close()
    render = TerminalRenderer(out)
    assert render._tty is False


def test_the_width_is_the_renderers_own_terminal(monkeypatch):
    # The renderer writes to stderr; shutil.get_terminal_size measures stdout.
    asked: list[int] = []

    def size_of(fd: int) -> os.terminal_size:
        asked.append(fd)
        return os.terminal_size((12, 24))

    class Terminal(io.StringIO):
        def fileno(self) -> int:
            return 7

    monkeypatch.setattr(events_module.os, "get_terminal_size", size_of)
    monkeypatch.setattr(
        events_module.shutil, "get_terminal_size", lambda fallback=None: os.terminal_size((80, 24))
    )
    out = Terminal()
    TerminalRenderer(out, tty=True)(_progress_event(0.0, 1, message="epoch 1/2  step 3/10"))
    assert asked == [7]
    assert out.getvalue() == "\r  epoch 1/2"


def test_off_a_terminal_a_second_run_prints_its_first_record_at_once():
    out = io.StringIO()
    render = TerminalRenderer(out, tty=False, plain_progress_every_s=60.0)
    render(_progress_event(0.0, 1))
    render(Event(kind="progress_end"))
    render(_progress_event(10.0, 1, message="run two"))
    assert out.getvalue() == "  step 1\n  run two\n"


def test_on_a_narrowed_terminal_the_pad_stays_inside_the_width(monkeypatch):
    widths = iter([80, 10])
    monkeypatch.setattr(events_module, "_width", lambda stream: next(widths))
    out = io.StringIO()
    render = TerminalRenderer(out, tty=True)
    render(_progress_event(0.0, 1, message="a long first progress line"))
    render(_progress_event(1.0, 2, message="ab"))
    last = out.getvalue().rsplit("\r", 1)[1]
    assert last == "  ab".ljust(9)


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


def test_the_end_of_progress_ends_an_open_line_and_only_an_open_one():
    out = io.StringIO()
    render = TerminalRenderer(out, tty=True)
    render(Event(kind="progress_end"))
    assert out.getvalue() == ""
    render(_progress_event(0.0, 1))
    render(Event(kind="progress_end"))
    render(Event(kind="progress_end"))
    assert out.getvalue() == "\r  step 1\n"


def test_a_log_record_starts_on_its_own_line(caplog):
    out = io.StringIO()
    render = TerminalRenderer(out, tty=True)
    handler = logging.StreamHandler(out)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    handler.addFilter(CloseProgressLine())
    log = logging.getLogger("litetune.test_progress_line")
    log.addHandler(handler)
    try:
        render(_progress_event(0.0, 1))
        log.warning("training timed out")
    finally:
        log.removeHandler(handler)
    assert out.getvalue() == "\r  step 1\nWARNING training timed out\n"


def test_closing_progress_lines_reaches_every_renderer():
    first, second = io.StringIO(), io.StringIO()
    renderers = [TerminalRenderer(first, tty=True), TerminalRenderer(second, tty=True)]
    renderers[0](_progress_event(0.0, 1))
    close_progress_lines()
    close_progress_lines()
    assert (first.getvalue(), second.getvalue()) == ("\r  step 1\n", "")


def test_a_stream_without_isatty_or_no_stream_at_all_is_not_a_terminal(monkeypatch):
    class WriteOnly:
        def __init__(self) -> None:
            self.text = ""

        def write(self, text: str) -> int:
            self.text += text
            return len(text)

        def flush(self) -> None:
            pass

    out = WriteOnly()
    TerminalRenderer(out)(_progress_event(0.0, 1))
    assert out.text == "  step 1\n"
    # pythonw: no console, so no sys.stderr.
    monkeypatch.setattr(sys, "stderr", None)
    TerminalRenderer()(_progress_event(0.0, 1))


def test_on_a_terminal_the_line_is_cut_to_its_width(monkeypatch):
    monkeypatch.setattr(
        events_module.shutil, "get_terminal_size", lambda fallback=None: os.terminal_size((12, 24))
    )
    out = io.StringIO()
    TerminalRenderer(out, tty=True)(_progress_event(0.0, 1, message="epoch 1/2  step 3/10"))
    # One column short of the width, so the cursor never wraps to a new row.
    assert out.getvalue() == "\r  epoch 1/2"


def test_no_stderr_at_all_writes_nothing_to_stdout(monkeypatch, capsys):
    """Under pythonw there is no stderr; `--json` stdout must stay the report only."""
    monkeypatch.setattr(sys, "stderr", None)
    renderer = TerminalRenderer()
    renderer(Event(kind="note", data={"message": "progress commentary"}))
    renderer(Event(kind="progress", data={"message": "epoch 1/2  step 3/10"}))
    assert capsys.readouterr().out == ""


def test_a_stream_that_refuses_the_newline_does_not_fail_a_log_call():
    class Refusing:
        def isatty(self) -> bool:
            return True

        def write(self, text: str) -> int:
            if text == "\n":
                raise RuntimeError("wrapper rejected write")
            return len(text)

        def flush(self) -> None:
            pass

    renderer = TerminalRenderer(Refusing(), tty=True)
    renderer(Event(kind="progress", data={"message": "step 1"}))
    handler = logging.StreamHandler(io.StringIO())
    handler.addFilter(CloseProgressLine())
    log = logging.getLogger("litetune.test.refusing")
    log.handlers[:] = [handler]
    log.propagate = False
    log.warning("training timed out")  # must not raise
    assert "training timed out" in handler.stream.getvalue()


def test_a_metric_with_its_interval_ends_is_shown_by_them():
    # A paired interval is not symmetric (`metrics.paired_difference`): its ends, not ±ci95.
    out = io.StringIO()
    render = TerminalRenderer(out, tty=False)
    render(
        Event(
            kind="metric",
            data={
                "name": "conversion_cost",
                "value": 0.0078,
                "ci95": 0.0103,
                "low": 0.0018,
                "high": 0.0182,
            },
        )
    )
    render(Event(kind="metric", data={"name": "accuracy", "value": 0.9, "ci95": 0.02}))
    assert (
        out.getvalue()
        == "  conversion_cost: 0.0078 [+0.0018, +0.0182]\n  accuracy: 0.9000 ±0.0200\n"
    )
