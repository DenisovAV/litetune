"""The general-text calibration rows (`litetune.general_text`): built once, kept as measured."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from litetune import general_text

# The real functions: the suite's autouse fixture puts a small file in their place.
ENSURE = general_text.ensure
ROWS_PATH = general_text.rows_path


class FakeEnv:
    name = "calibration-text"
    ready = True
    unready_detail = "is not provisioned at /envs/calibration-text"

    def __init__(self, writes: bytes | None = b"", returncode: int = 0, raises=None):
        self.writes, self.returncode, self.raises = writes, returncode, raises
        self.runs: list[list[str]] = []
        self.provisioned = 0

    def provision(self, events=None):
        self.provisioned += 1

    def run(self, args, timeout=None, env=None):
        self.runs.append(args)
        if self.raises is not None:
            raise self.raises
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        assert spec["wikitext"]["revision"] == general_text.WIKITEXT.revision
        assert spec["c4"]["sha256"] == general_text.C4.sha256
        assert spec["per_source"] == 2000 and spec["seed"] == 0
        if self.writes is not None:
            Path(args[3]).write_bytes(self.writes)
        return subprocess.CompletedProcess(args, self.returncode, "", "Traceback\nboom")


@pytest.fixture
def kept(monkeypatch, tmp_path):
    path = tmp_path / "cache" / general_text.ROWS_NAME
    monkeypatch.setattr(general_text, "rows_path", lambda: path)
    return path


def _measured(monkeypatch, content: bytes) -> None:
    monkeypatch.setattr(general_text, "ROWS_SHA256", hashlib.sha256(content).hexdigest())


def test_the_rows_are_built_once_and_kept(kept, monkeypatch):
    content = b'{"prompt": "a", "completion": "b"}\n'
    _measured(monkeypatch, content)
    env = FakeEnv(writes=content)
    assert ENSURE(env=env) == (kept, general_text.DETAIL)
    assert kept.read_bytes() == content and env.provisioned == 1
    # The build folder is gone, and a second call takes the kept file without building.
    assert sorted(p.name for p in kept.parent.iterdir()) == [kept.name]
    again = FakeEnv(writes=None)
    assert ENSURE(env=again) == (kept, general_text.DETAIL)
    assert again.runs == [] and again.provisioned == 0


def test_rows_that_are_not_the_measured_ones_are_refused_and_not_kept(kept, monkeypatch):
    _measured(monkeypatch, b"the measured rows\n")
    path, said = ENSURE(env=FakeEnv(writes=b"other rows\n"))
    assert path is None
    assert said.startswith("the general-text calibration rows built here have sha256 ")
    assert not kept.exists()


def test_a_kept_file_of_other_content_is_built_again(kept, monkeypatch):
    content = b"the measured rows\n"
    _measured(monkeypatch, content)
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"changed\n")
    env = FakeEnv(writes=content)
    assert ENSURE(env=env)[0] == kept and len(env.runs) == 1
    assert kept.read_bytes() == content


@pytest.mark.parametrize(
    "env, said",
    [
        (FakeEnv(writes=None, returncode=1), "were not built (exit 1): boom"),
        (FakeEnv(raises=subprocess.TimeoutExpired(["python"], 5)), "were not built within"),
        (FakeEnv(raises=OSError("no interpreter")), "could not be built: no interpreter"),
    ],
)
def test_a_build_that_does_not_finish_gives_no_rows(kept, env, said):
    path, why = ENSURE(env=env)
    assert path is None and said in why and not kept.exists()
    # Each reason names the way out that needs no network.
    assert why.endswith(general_text.OWN_ROWS) and "--calibration-data FILE" in why
    assert sorted(p.name for p in kept.parent.iterdir()) == []


def test_an_environment_that_cannot_be_built_gives_no_rows(kept):
    class Broken(FakeEnv):
        def provision(self, events=None):
            raise RuntimeError("pip failed")

    path, why = ENSURE(env=Broken())
    assert path is None and "pip failed" in why


def test_the_rows_are_kept_in_litetunes_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path))
    assert ROWS_PATH() == tmp_path / "calibration" / general_text.ROWS_NAME
    assert general_text.ROWS_NAME == f"general-text-{general_text.ROWS_SHA256[:12]}.jsonl"


def test_the_build_script_cuts_each_text_at_its_middle():
    source = general_text.BUILD_SCRIPT
    start = source.index("def split(text):")
    namespace: dict = {}
    exec(source[start : source.index("\n\ndef main", start)], namespace)  # noqa: S102
    split = namespace["split"]
    assert split("short text") is None
    words = [f"w{i}" for i in range(400)]
    row = split(" ".join(words))
    assert row == {"prompt": " ".join(words[:150]), "completion": " ".join(words[150:300])}


def test_no_provision_leaves_an_environment_not_installed_as_it_is(kept, monkeypatch):
    _measured(monkeypatch, b"rows\n")
    env = FakeEnv(writes=b"rows\n")
    env.ready = False
    path, why = ENSURE(env=env, provision=False)
    assert path is None and env.provisioned == 0 and env.runs == []
    assert "is not provisioned at /envs/calibration-text, and --no-provision leaves it so" in why
    assert why.endswith(general_text.OWN_ROWS)
    # One installed already is used as it is.
    env.ready = True
    assert ENSURE(env=env, provision=False)[0] == kept and env.provisioned == 0


def test_two_builds_at_once_each_keep_to_their_own_folder(kept, monkeypatch):
    # A second conversion starts on the same cold cache while the first one's build runs: each
    # builds in a folder of its own, and both get the rows.
    content = b"the measured rows\n"
    _measured(monkeypatch, content)
    inner = FakeEnv(writes=content)
    got = {}

    class First(FakeEnv):
        def run(self, args, timeout=None, env=None):
            got["inner"] = ENSURE(env=inner)
            got["inner_folder"] = Path(inner.runs[0][1]).parent
            assert Path(args[1]).parent != got["inner_folder"]
            return super().run(args, timeout=timeout, env=env)

    outer = First(writes=content)
    assert ENSURE(env=outer) == (kept, general_text.DETAIL)
    assert got["inner"] == (kept, general_text.DETAIL)
    assert kept.read_bytes() == content
    assert sorted(p.name for p in kept.parent.iterdir()) == [kept.name]


def test_another_builds_folder_is_left_as_it_is(kept, monkeypatch):
    content = b"the measured rows\n"
    _measured(monkeypatch, content)
    other = kept.parent / f".build-{general_text.ROWS_SHA256[:12]}"
    other.mkdir(parents=True)
    (other / general_text.ROWS_NAME).write_bytes(b"half written")
    (other / general_text.SCRIPT_NAME).symlink_to(kept.parent / "elsewhere")
    assert ENSURE(env=FakeEnv(writes=content))[0] == kept
    assert (other / general_text.ROWS_NAME).read_bytes() == b"half written"
    assert (other / general_text.SCRIPT_NAME).is_symlink()
    assert not (kept.parent / "elsewhere").exists()
