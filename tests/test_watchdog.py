"""`watchdog.deadline`: a hung test ends pytest with a non-zero status, naming the test, what it
still had running and where every thread was, and keeps what pytest had already written.

The hang is a `Thread.join` on a thread that never ends -- the wait `subprocess.communicate`
makes on Windows -- run in a child pytest, so the process the watchdog ends is not this one.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest
from watchdog import EXIT_STATUS, deadline

HERE = Path(__file__).parent
ROOT = HERE.parent

HUNG = """
import threading, time
import pytest
from watchdog import deadline

@pytest.fixture(autouse=True)
def _watched(request):
    plugins = request.config.pluginmanager
    capture = plugins.getplugin("capturemanager")
    reporter = plugins.getplugin("terminalreporter")

    def failed():
        return [r.nodeid + chr(10) + r.longreprtext for r in reporter.stats.get("failed", [])]

    with deadline(
        request.node.nodeid, 2.0, lambda: ["job 7: pids [4242]"], capture=capture, failed=failed
    ):
        yield

def test_before_the_hang():
    print("said by the passing test")

def test_fails_before_the_hang():
    assert 1 == 2, "failed on purpose, before the hang"

def test_hangs_in_a_join(request, capsys):
    # Into `capsys`'s own buffer, which the global capture never sees.
    print("said by the hung test")
    # Past the capture, as the real-tree tests print their measurements, with no newline to
    # flush it, on a stdout that is a pipe.
    request.config.pluginmanager.getplugin("terminalreporter").write("[measured] before the hang")
    forever = threading.Event()
    reader = threading.Thread(target=forever.wait, daemon=True)
    reader.start()
    reader.join()

def test_never_reached():
    pass
"""


def _child_env() -> dict[str, str]:
    # SYSTEMROOT as this process has it: Windows' Python needs it to start (its sockets, its
    # random numbers), and an empty one is not the environment a real run has.
    env = {"PYTHONPATH": str(HERE), "PATH": ""}
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


@pytest.fixture(scope="module")
def hung_run(tmp_path_factory) -> subprocess.CompletedProcess[str]:
    root = tmp_path_factory.mktemp("hung")
    (root / "test_hung.py").write_text(HUNG, encoding="utf-8")
    started = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_hung.py"],
        cwd=root,
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    done.seconds = time.monotonic() - started  # type: ignore[attr-defined]
    return done


def test_a_hung_test_ends_pytest_with_a_failing_status(hung_run):
    assert hung_run.returncode == EXIT_STATUS != 0, (hung_run.stdout, hung_run.stderr)
    assert hung_run.seconds < 60


def test_the_message_names_the_test_and_what_it_still_had(hung_run):
    assert (
        "[watchdog] test_hung.py::test_hangs_in_a_join did not finish within 2 s" in hung_run.stderr
    )
    assert "[watchdog] still alive: job 7: pids [4242]" in hung_run.stderr


def test_the_stack_shows_where_it_hung(hung_run):
    stacks = hung_run.stderr.split("every thread's stack:", 1)[1]
    assert "test_hangs_in_a_join" in stacks
    assert "join" in stacks


def test_what_pytest_wrote_before_the_hang_is_kept(hung_run):
    # `-q` writes a passed test's dot with no newline; `os._exit` would have dropped it.
    assert hung_run.stdout.startswith(".F"), hung_run.stdout
    assert "test_never_reached" not in hung_run.stdout + hung_run.stderr


def test_what_the_hung_test_wrote_past_the_capture_is_kept(hung_run):
    assert "[measured] before the hang" in hung_run.stdout, hung_run.stdout


def test_what_the_hung_test_itself_said_is_printed(hung_run):
    said = "[watchdog] the test's stdout (capsys) so far:\nsaid by the hung test"
    assert said in hung_run.stderr, hung_run.stderr


def test_a_test_that_failed_before_the_hang_is_printed_with_its_traceback(hung_run):
    # `os._exit` skips pytest's summary, where it would have been.
    earlier = hung_run.stderr.split("[watchdog] failed before the hang:", 1)[1]
    assert "test_fails_before_the_hang" in earlier
    assert "failed on purpose, before the hang" in earlier and "assert 1 == 2" in earlier


def test_a_block_that_finishes_in_time_ends_nothing():
    ended: list[int] = []
    with deadline("quick", 0.2, end=ended.append):
        pass
    time.sleep(0.5)
    assert ended == []


def test_a_listing_that_fails_is_reported_and_the_run_still_ends(capfd):
    ended = threading.Event()

    def broken() -> list[str]:
        raise OSError("the job handle was closed")

    with deadline("slow", 0.1, broken, end=lambda status: ended.set()):
        assert ended.wait(10)
    err = capfd.readouterr().err
    assert "still alive: (could not be listed: OSError: the job handle was closed)" in err


class _Closed:
    def write(self, text: str) -> int:
        raise ValueError("I/O operation on closed file")

    def flush(self) -> None:
        raise ValueError("I/O operation on closed file")

    def fileno(self) -> int:
        raise ValueError("I/O operation on closed file")


def test_a_closed_stderr_does_not_keep_the_run_from_ending(monkeypatch):
    ended = threading.Event()
    monkeypatch.setattr(sys, "__stderr__", _Closed())
    monkeypatch.setattr(sys, "stderr", _Closed())
    with deadline("slow", 0.1, end=lambda status: ended.set()):
        assert ended.wait(10)


class _Blocked:
    """A pipe that is still open and no longer read: every write waits for ever."""

    def write(self, text: str) -> int:
        threading.Event().wait()
        return 0

    def flush(self) -> None:
        threading.Event().wait()

    def fileno(self) -> int:
        raise ValueError("not a file")


def test_a_stderr_that_blocks_does_not_keep_the_run_from_ending(monkeypatch):
    ended = threading.Event()
    monkeypatch.setattr(sys, "__stderr__", _Blocked())
    monkeypatch.setattr(sys, "stderr", _Blocked())
    started = time.monotonic()
    with deadline("slow", 0.1, end=lambda status: ended.set(), write_s=0.5):
        assert ended.wait(10)
    assert time.monotonic() - started < 5


def test_a_capture_that_cannot_be_read_does_not_keep_the_run_from_ending():
    ended = threading.Event()

    class Broken:
        def suspend_global_capture(self, in_: bool) -> None:
            raise RuntimeError("already torn down")

        @property
        def _capture_fixture(self) -> object:
            raise RuntimeError("torn down too")

    with deadline("slow", 0.1, capture=Broken(), end=lambda status: ended.set()):
        assert ended.wait(10)


# The real-tree file's own fixture, in a child pytest: remove it, or its autouse, and the hung
# test there runs until the child's timeout instead.
REAL_FIXTURE = """
import threading
import test_windows_real_tree as tree
from test_windows_real_tree import _hung_test_ends_the_run  # noqa: F401 - autouse, by import

tree.TEST_DEADLINE_S = 2.0

def test_hangs_under_the_real_fixture():
    threading.Event().wait()
"""


def test_the_real_tree_tests_run_under_the_watchdog(tmp_path):
    (tmp_path / "test_real_fixture.py").write_text(REAL_FIXTURE, encoding="utf-8")
    started = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_real_fixture.py"],
        cwd=tmp_path,
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == EXIT_STATUS, (done.stdout, done.stderr)
    assert time.monotonic() - started < 60
    assert (
        "[watchdog] test_real_fixture.py::test_hangs_under_the_real_fixture did not finish "
        "within 2 s" in done.stderr
    ), done.stderr


# The two bounds the watchdog stands beside, read where CI reads them.


def test_the_whole_suite_prints_stacks_well_after_its_longest_windows_test():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    timeout = config["tool"]["pytest"]["ini_options"]["faulthandler_timeout"]
    assert timeout >= 3 * 199


def test_the_windows_job_gives_up_before_github_does():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = text.split("\n  windows:\n", 1)[1].split("\n  # ", 1)[0].split("\n    steps:", 1)[0]
    assert "timeout-minutes: 60" in job
