"""`watchdog.deadline`: a hung test ends pytest with a non-zero status, naming the test, what it
still had running and where every thread was, and keeps what pytest had already written.

The hang is a `Thread.join` on a thread that never ends -- the wait `subprocess.communicate`
makes on Windows -- run in a child pytest, so the process the watchdog ends is not this one.
"""

from __future__ import annotations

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
    capture = request.config.pluginmanager.getplugin("capturemanager")
    with deadline(request.node.nodeid, 2.0, lambda: ["job 7: pids [4242]"], capture=capture):
        yield

def test_before_the_hang():
    print("said by the passing test")

def test_hangs_in_a_join(request):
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


@pytest.fixture(scope="module")
def hung_run(tmp_path_factory) -> subprocess.CompletedProcess[str]:
    root = tmp_path_factory.mktemp("hung")
    (root / "test_hung.py").write_text(HUNG, encoding="utf-8")
    started = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_hung.py"],
        cwd=root,
        env={"PYTHONPATH": str(HERE), "PATH": "", "SYSTEMROOT": ""},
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
    assert hung_run.stdout.startswith("."), hung_run.stdout
    assert "test_never_reached" not in hung_run.stdout + hung_run.stderr


def test_what_the_hung_test_wrote_past_the_capture_is_kept(hung_run):
    assert "[measured] before the hang" in hung_run.stdout, hung_run.stdout


def test_what_the_hung_test_itself_said_is_printed(hung_run):
    assert "[watchdog] the test's stdout so far:\nsaid by the hung test" in hung_run.stderr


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


# The two bounds the watchdog stands beside, read where CI reads them.


def test_the_whole_suite_prints_stacks_well_after_its_longest_windows_test():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    timeout = config["tool"]["pytest"]["ini_options"]["faulthandler_timeout"]
    assert timeout >= 3 * 199


def test_the_windows_job_gives_up_before_github_does():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = text.split("\n  windows:\n", 1)[1].split("\n  # ", 1)[0].split("\n    steps:", 1)[0]
    assert "timeout-minutes: 60" in job
