"""A per-test deadline that ends a hung pytest and says where it hung.

A test blocked in `Thread.join` -- which is where `subprocess.communicate`
waits on Windows, uninterruptible there before 3.14 (gh-125541) -- cannot be
failed from inside the process: no exception reaches a thread that never
returns to the interpreter. What can still run is another Python thread,
since the join releases the GIL. So at the deadline a timer thread flushes
what pytest has already written, names the test, lists what it was told is
still alive, dumps every thread's stack and ends the process with a non-zero
status, instead of the run holding its CI job until the job is cancelled.

`faulthandler.dump_traceback_later` is not used for this: there is one such
timer per process, and pytest's `faulthandler_timeout` (pyproject.toml) is
already using it for the whole suite.
"""

from __future__ import annotations

import faulthandler
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

# The status a hung test ends pytest with. 1 is pytest's own "tests failed"
# (`pytest.ExitCode.TESTS_FAILED`): the run failed, and a CI step reads it so.
EXIT_STATUS = 1

# How long the message may take before the process is ended without the rest of it.
WRITE_S = 30.0


def _flush() -> None:
    # pytest's terminal reporter writes to the stream it was started with, and
    # `os._exit` flushes nothing: without this the progress dots of the tests
    # that passed before the hang, and its summary so far, would be lost.
    for stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
        try:
            if stream is not None:
                stream.flush()
        except (OSError, ValueError):
            pass


def _write(stream: Any, text: str) -> None:
    """Best effort: a closed or broken stream must not keep the exit from happening."""
    try:
        stream.write(text)
        stream.flush()
    except Exception:  # noqa: BLE001, S110 - the exit comes after, whatever this does
        pass


def _said(capture: Any) -> list[tuple[str, str]]:
    """What the hung test wrote, from pytest's global capture and from the `capsys`-style
    fixture it asked for, if any (`CaptureManager._capture_fixture`, pytest's own name)."""
    found: list[tuple[str, str]] = []
    if capture is None:
        return found
    try:
        capture.suspend_global_capture(in_=False)
        out, err = capture.read_global_capture()
        found += [("stdout", out), ("stderr", err)]
    except Exception as exc:  # noqa: BLE001 - the exit must still happen
        found.append(("stderr", f"(pytest's capture could not be read: {exc})"))
    try:
        fixture = getattr(capture, "_capture_fixture", None)
    except Exception as exc:  # noqa: BLE001 - the exit must still happen
        fixture = None
        found.append(("stderr (capsys)", f"(the fixture could not be found: {exc})"))
    if fixture is not None:
        try:
            out, err = fixture.readouterr()
            found += [("stdout (capsys)", out), ("stderr (capsys)", err)]
        except Exception as exc:  # noqa: BLE001 - the exit must still happen
            found.append(("stderr (capsys)", f"(the fixture's capture could not be read: {exc})"))
    return found


@contextmanager
def deadline(
    name: str,
    seconds: float,
    alive: Callable[[], list[str]] = lambda: [],
    *,
    capture: Any = None,
    failed: Callable[[], list[str]] = lambda: [],
    end: Callable[[int], None] = os._exit,
    write_s: float = WRITE_S,
) -> Iterator[None]:
    """Run the block; if it is still running after `seconds`, end the process.

    `alive` describes what the test still has running (a job's process ids);
    it runs on the timer thread, so it must not wait on anything the test
    could be blocked on. An error from it is printed, not raised.

    `capture` is pytest's capture manager (`request.config.pluginmanager
    .getplugin("capturemanager")`). While a test runs it has file descriptors
    1 and 2 pointed at files of its own, which `os._exit` leaves unread: it is
    suspended first, so the message reaches the real stderr, and what the hung
    test had written so far is printed with it.

    `failed` gives the reports of the tests that had already failed: `os._exit` skips pytest's
    summary, where they would have been printed.

    Whatever the printing does, `end` is called, at most `write_s` after the deadline: the
    printing runs on a thread of its own, since a write to a pipe no one reads blocks for ever
    and raises nothing.
    """

    def say() -> None:
        try:
            said = _said(capture)
            _flush()
            err = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr
            try:
                held = alive()
            except Exception as exc:  # noqa: BLE001 - reported, the exit must still happen
                held = [f"(could not be listed: {type(exc).__name__}: {exc})"]
            lines = [
                "",
                f"[watchdog] {name} did not finish within {seconds:g} s; ending pytest",
                f"[watchdog] still alive: {', '.join(held) if held else 'nothing it was told of'}",
            ]
            for stream, text in said:
                if text:
                    lines += [f"[watchdog] the test's {stream} so far:", text.rstrip("\n")]
            try:
                earlier = failed()
            except Exception as exc:  # noqa: BLE001 - reported, the exit must still happen
                earlier = [f"(could not be read: {type(exc).__name__}: {exc})"]
            for report in earlier:
                lines += ["[watchdog] failed before the hang:", report.rstrip("\n")]
            lines.append("[watchdog] every thread's stack:")
            _write(err, "\n".join(lines) + "\n")
            try:
                faulthandler.dump_traceback(file=err, all_threads=True)
                err.flush()
            except Exception:  # noqa: BLE001, S110 - the exit comes after, whatever this does
                pass
        except Exception:  # noqa: BLE001, S110 - the exit comes after, whatever this does
            pass

    def fire() -> None:
        try:
            printing = threading.Thread(target=say, name="watchdog-say", daemon=True)
            printing.start()
            printing.join(write_s)
        finally:
            end(EXIT_STATUS)

    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
