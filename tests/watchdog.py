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


@contextmanager
def deadline(
    name: str,
    seconds: float,
    alive: Callable[[], list[str]] = lambda: [],
    *,
    capture: Any = None,
    end: Callable[[int], None] = os._exit,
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
    """

    def fire() -> None:
        said = ("", "")
        if capture is not None:
            try:
                capture.suspend_global_capture(in_=False)
                said = capture.read_global_capture()
            except Exception as exc:  # noqa: BLE001 - the exit must still happen
                said = ("", f"(pytest's capture could not be read: {exc})")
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
        for stream, text in zip(("stdout", "stderr"), said, strict=True):
            if text:
                lines += [f"[watchdog] the test's {stream} so far:", text.rstrip("\n")]
        lines.append("[watchdog] every thread's stack:")
        err.write("\n".join(lines) + "\n")
        err.flush()
        faulthandler.dump_traceback(file=err, all_threads=True)
        err.flush()
        end(EXIT_STATUS)

    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
