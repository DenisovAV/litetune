"""`prepare` of a LeRobot dataset: the episode split, and the stage around it.

The split (`split_episodes`) is pure and tested directly. The stage is tested with
`StageEnv.run` faked: the metadata script never runs here, its answer is written by the fake,
so nothing imports pyarrow, lerobot or huggingface_hub in this process.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import stat
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from conftest import buildable_here, mark_provisioned

from litetune import envs
from litetune.checks import Outcome
from litetune.vla_dataset import VlaError, read_split
from litetune.vla_prepare import (
    CODEBASE_VERSION,
    FEATURES_CHECK,
    METADATA_SCRIPT,
    OWNER_MARKER,
    REQUEST_CHECK,
    SCRIPT_NAME,
    Episode,
    VlaPrepareError,
    VlaPrepareRequest,
    episodes_from,
    features_problem,
    heldout_count,
    heldout_rule,
    placement_key,
    run_vla_prepare,
    split_episodes,
    summarise,
)

SHA = "0123456789abcdef0123456789abcdef01234567"
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": [8]},
    "action": {"dtype": "float32", "shape": [7]},
    "observation.images.image": {"dtype": "video", "shape": [256, 256, 3]},
}


def _episodes(per_task: dict[str, int], length: Callable[[int], int] = lambda i: 10 + i % 7):
    """Episodes numbered across tasks in turn, as recordings of several tasks interleave."""
    out: list[Episode] = []
    queues = {task: n for task, n in per_task.items()}
    index = 0
    while any(queues.values()):
        for task in per_task:
            if queues[task]:
                out.append(Episode(index=index, tasks=(task,), length=length(index)))
                queues[task] -= 1
                index += 1
    return out


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------


def test_the_placement_key_is_sha256_of_seed_colon_index():
    assert placement_key(3, 41) == hashlib.sha256(b"3:41").hexdigest()


@pytest.mark.parametrize(
    ("n", "fraction", "size", "expected"),
    [
        (1, 0.2, None, 0),
        (2, 0.2, None, 1),
        (5, 0.2, None, 1),
        (6, 0.2, None, 2),
        (10, 0.3, None, 3),
        (100, 0.07, None, 7),  # 100 * 0.07 is 7.000000000000001 in binary floating point
        (10, 0.99, None, 9),
        (50, 0.2, None, 10),
        (4, 0.2, 2, 2),
        (4, 0.2, 9, 3),
        (1, 0.2, 5, 0),
    ],
)
def test_how_many_of_a_task_are_held_out(n, fraction, size, expected):
    assert heldout_count(n, fraction, size) == expected


def test_the_split_is_per_task_by_the_placement_key():
    episodes = _episodes({"pick": 10, "place": 5})
    split = split_episodes(episodes, seed=7, fraction=0.2)
    for task, n in (("pick", 10), ("place", 5)):
        members = [e.index for e in episodes if e.tasks == (task,)]
        ordered = sorted(members, key=lambda i: placement_key(7, i))
        k = math.ceil(n * 0.2)
        assert split.tasks[task]["heldout"] == tuple(sorted(ordered[:k]))
        assert split.tasks[task]["train"] == tuple(sorted(ordered[k:]))


def test_the_same_seed_gives_the_same_split_in_any_input_order():
    episodes = _episodes({"a": 12, "b": 7, "c": 30})
    first = split_episodes(episodes, seed=3, fraction=0.2)
    for shuffle_seed in range(5):
        shuffled = list(episodes)
        random.Random(shuffle_seed).shuffle(shuffled)
        assert split_episodes(shuffled, seed=3, fraction=0.2) == first


def test_another_seed_gives_another_split():
    episodes = _episodes({"a": 40, "b": 40})
    splits = {split_episodes(episodes, seed=s, fraction=0.2).heldout for s in range(6)}
    assert len(splits) == 6


def test_every_task_with_two_or_more_episodes_is_in_both_halves():
    per_task = {"t0": 2, "t1": 3, "t2": 9, "t3": 50}
    split = split_episodes(_episodes(per_task), seed=0, fraction=0.2)
    for task, n in per_task.items():
        sides = split.tasks[task]
        assert len(sides["heldout"]) == heldout_count(n, 0.2) >= 1
        assert len(sides["train"]) == n - len(sides["heldout"]) >= 1


def test_no_episode_and_no_frame_crosses_the_split():
    episodes = _episodes({"a": 17, "b": 23}, length=lambda i: 5 + (i * 13) % 11)
    split = split_episodes(episodes, seed=11, fraction=0.25)
    train, heldout = set(split.train), set(split.heldout)
    assert not train & heldout
    assert train | heldout == {e.index for e in episodes}
    assert len(split.train) + len(split.heldout) == len(episodes)
    lengths = {e.index: e.length for e in episodes}
    assert split.frames == {
        "train": sum(lengths[i] for i in train),
        "heldout": sum(lengths[i] for i in heldout),
    }
    per_task = [i for sides in split.tasks.values() for side in sides.values() for i in side]
    assert sorted(per_task) == sorted(lengths)


def test_a_size_holds_out_that_many_per_task():
    split = split_episodes(_episodes({"a": 10, "b": 3}), seed=0, fraction=0.2, size=4)
    assert len(split.tasks["a"]["heldout"]) == 4
    assert len(split.tasks["b"]["heldout"]) == 2


def test_a_single_episode_task_stays_in_train_and_is_named():
    split = split_episodes(_episodes({"lonely": 1, "many": 6}), seed=0, fraction=0.2)
    assert split.tasks["lonely"] == {"train": (0,), "heldout": ()}
    assert split.single_episode_tasks == ("lonely",)


def test_an_episode_with_several_tasks_is_placed_once_and_listed_under_each():
    """Placed under its first task in sorted order; `tasks` is keyed by real task text."""
    episodes = [
        Episode(0, ("open", "close"), 5),
        Episode(1, ("open", "close"), 5),
        Episode(2, ("open",), 5),
        Episode(3, ("open",), 5),
        Episode(4, ("close",), 5),
    ]
    split = split_episodes(episodes, seed=0, fraction=0.2)
    assert set(split.tasks) == {"open", "close"}
    # The "close" stratum is episodes 0, 1 and 4 (min("open", "close") is "close"); "open" is 2, 3.
    close = sorted([0, 1, 4], key=lambda i: placement_key(0, i))
    opened = sorted([2, 3], key=lambda i: placement_key(0, i))
    assert set(split.heldout) == {close[0], opened[0]}
    for name, members in (("close", {0, 1, 4}), ("open", {0, 1, 2, 3})):
        sides = split.tasks[name]
        assert set(sides["train"]) | set(sides["heldout"]) == members
        assert set(sides["heldout"]) == members & set(split.heldout)
    assert len(split.train) + len(split.heldout) == 5


def test_a_repeated_episode_index_is_refused():
    with pytest.raises(VlaError, match="episode 1 appears more than once"):
        split_episodes([Episode(1, ("a",), 3), Episode(1, ("b",), 3)], seed=0, fraction=0.2)


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ([], "the episode table is empty"),
        ([1], "is not a record"),
        ([{"episode_index": -1, "tasks": ["a"], "length": 3}], "not a non-negative integer"),
        ([{"episode_index": True, "tasks": ["a"], "length": 3}], "not a non-negative integer"),
        ([{"episode_index": 0, "tasks": [], "length": 3}], "lists no task"),
        ([{"episode_index": 0, "tasks": "a", "length": 3}], "lists no task"),
        ([{"episode_index": 0, "tasks": [" "], "length": 3}], "not non-empty text"),
        ([{"episode_index": 0, "tasks": ["a"], "length": 0}], "not a frame count"),
    ],
)
def test_a_bad_episode_table_is_named(rows, reason):
    with pytest.raises(VlaError, match=reason):
        episodes_from(rows)


def test_the_rule_says_what_was_applied():
    assert "ceil(n*0.2), at most n-1" in heldout_rule(0.2, None)
    assert "min(5, n-1)" in heldout_rule(0.2, 5)
    assert "sha256(f'{seed}:{episode_index}')" in heldout_rule(0.2, None)


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"heldout_fraction": 0.0}, "--heldout-fraction"),
        ({"heldout_fraction": 1.0}, "--heldout-fraction"),
        ({"heldout_size": 0}, "--heldout-size"),
        ({"min_heldout_examples": -1}, "--min-heldout-examples"),
        ({"timeout_s": 0}, "--timeout-s"),
        ({"timeout_s": 1.5}, "--timeout-s"),
        ({"seed": True}, "--seed"),
    ],
)
def test_a_bad_request_is_named(tmp_path, kwargs, reason):
    with pytest.raises(VlaPrepareError, match=reason):
        VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path, **kwargs)


def test_the_defaults_are_the_llm_prepares():
    from litetune.prepare import DEFAULT_HELDOUT_FRACTION, MIN_HELDOUT_EXAMPLES

    request = VlaPrepareRequest(data="lerobot/libero", output_dir=Path("out"))
    assert request.heldout_fraction == DEFAULT_HELDOUT_FRACTION
    assert request.min_heldout_examples == MIN_HELDOUT_EXAMPLES
    assert request.heldout_size is None and request.seed == 0
    assert request.env is envs.VLA


# ---------------------------------------------------------------------------
# The stage, with the environment faked
# ---------------------------------------------------------------------------


def _info(version: str = CODEBASE_VERSION, episodes: int = 15, frames: int = 150) -> dict:
    return {
        "codebase_version": version,
        "fps": 10,
        "robot_type": "panda",
        "total_episodes": episodes,
        "total_frames": frames,
        "total_tasks": 2,
        "features": FEATURES,
    }


def _rows(episodes: list[Episode]) -> list[dict[str, Any]]:
    return [
        {"episode_index": e.index, "tasks": list(e.tasks), "length": e.length} for e in episodes
    ]


@dataclass
class FakeRun:
    """Stands in for `StageEnv.run`: answers the metadata script as the stage env would."""

    episodes: list[Episode] = field(default_factory=lambda: _episodes({"pick": 10, "place": 5}))
    info: dict[str, Any] | None = None
    answer: dict[str, Any] | None = None
    returncode: int = 0
    raises: BaseException | None = None
    writes: bool = True
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, args, timeout: int = 3600, env=None, **kwargs):
        self.calls.append({"argv": list(args), "timeout": timeout, "env": env})
        assert args[0] == "python" and Path(args[1]).name == SCRIPT_NAME, args
        assert Path(args[1]).read_text(encoding="utf-8") == METADATA_SCRIPT
        if self.raises is not None:
            raise self.raises
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.calls[-1]["spec"] = spec
        if self.writes:
            Path(spec["answer"]).write_text(json.dumps(self._answer(spec)), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.returncode, "", "script said no")

    def _answer(self, spec: dict[str, Any]) -> dict[str, Any]:
        if self.answer is not None:
            return self.answer
        frames = sum(e.length for e in self.episodes)
        info = self.info or _info(episodes=len(self.episodes), frames=frames)
        hub = spec["path"] is None
        return {
            "ok": True,
            "versions": {"lerobot": "0.7.0", "huggingface-hub": "2.6.0", "pyarrow": "26.0.1"},
            "revision": SHA if hub else None,
            "revision_ref": spec["ref"] if hub else None,
            "info": info,
            "info_sha256": "1" * 64,
            "episodes_meta_sha256": "2" * 64,
            "episode_files": ["meta/episodes/chunk-000/file-000.parquet"],
            "episodes": _rows(self.episodes),
            "task_source": "data",
            "task_source_sha256": "3" * 64,
        }


@pytest.fixture
def provisions(monkeypatch, tmp_path) -> list[str]:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    done: list[str] = []

    def provision(self, events=None, force: bool = False) -> Path:
        done.append(self.name)
        mark_provisioned(self)
        return self.path

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    buildable_here(monkeypatch)
    return done


@pytest.fixture
def run(monkeypatch, provisions) -> FakeRun:
    fake = FakeRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


@pytest.fixture
def local(tmp_path) -> Path:
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(_info()), encoding="utf-8")
    return root


def _checks(result) -> dict[str, str]:
    return {c.name: c.outcome.value for c in result.checks.checks}


def _last(result) -> str:
    return result.checks.checks[-1].detail


def test_a_hub_dataset_is_split_at_the_resolved_commit(run, provisions, tmp_path):
    out = tmp_path / "out"
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out, seed=3))

    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert provisions == ["vla"]
    (call,) = run.calls
    assert call["spec"] == {
        "repo_id": "lerobot/libero",
        "path": None,
        "ref": "v3.0",
        "answer": call["spec"]["answer"],
    }
    assert call["env"] is None, "a Hub read needs the network"
    record = json.loads((out / "split.json").read_text(encoding="utf-8"))
    assert record["dataset"] == {
        "repo_id": "lerobot/libero",
        "path": None,
        "revision": SHA,
        "revision_ref": "v3.0",
        "codebase_version": "v3.0",
        "fps": 10,
        "robot_type": "panda",
        "total_episodes": 15,
        "total_frames": sum(e.length for e in run.episodes),
        "features": FEATURES,
        "info_sha256": "1" * 64,
        "episodes_meta_sha256": "2" * 64,
        "task_source": "data",
        "task_source_sha256": "3" * 64,
    }
    expected = split_episodes(run.episodes, seed=3, fraction=0.2)
    assert record["kind"] == "lerobot-episodes" and record["schema"] == 1
    assert record["seed"] == 3
    assert record["heldout_rule"] == heldout_rule(0.2, None)
    assert record["train_episodes"] == list(expected.train)
    assert record["heldout_episodes"] == list(expected.heldout)
    assert record["tasks"] == {
        t: {"train": list(s["train"]), "heldout": list(s["heldout"])}
        for t, s in expected.tasks.items()
    }
    assert record["frames"] == expected.frames
    split = read_split(out / "split.json")
    assert split.revision == SHA and split.repo_id == "lerobot/libero"
    assert result.split_path == out / "split.json"
    report = json.loads((out / "prepare.json").read_text(encoding="utf-8"))
    assert report["outcome"] == "passed" and report["direction"] == "vla"
    assert report["episodes"]["heldout"] == len(expected.heldout)
    json.dumps(result.as_dict())


def test_a_local_dataset_is_read_offline_and_recorded_by_path(run, local, tmp_path):
    result = run_vla_prepare(VlaPrepareRequest(data=str(local), output_dir=tmp_path / "out"))

    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    (call,) = run.calls
    assert call["env"] == {"HF_HUB_OFFLINE": "1"}
    assert call["spec"]["path"] == str(local.resolve()) and call["spec"]["repo_id"] is None
    dataset = read_split(tmp_path / "out" / "split.json").dataset
    assert dataset["path"] == str(local.resolve())
    assert dataset["repo_id"] is None and dataset["revision"] is None


def test_the_split_file_does_not_depend_on_the_order_of_the_episode_table(run, tmp_path):
    run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "a"))
    run.episodes = list(reversed(run.episodes))
    run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "b"))
    first = (tmp_path / "a" / "split.json").read_bytes()
    assert first == (tmp_path / "b" / "split.json").read_bytes()


def test_an_older_format_on_the_hub_is_refused_with_the_reason(run, tmp_path):
    run.info = _info(version="v2.1")
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/old", output_dir=tmp_path / "out"))

    assert result.outcome is Outcome.UNCHECKED
    assert _checks(result)["vla dataset metadata"] == "could_not_check"
    assert "codebase_version 'v2.1'" in _last(result) and "v3.0" in _last(result)
    assert not (tmp_path / "out" / "split.json").exists()


def test_an_older_local_format_is_refused_before_anything_is_provisioned(
    run, provisions, local, tmp_path
):
    (local / "meta" / "info.json").write_text(json.dumps(_info("v2.1")), encoding="utf-8")
    result = run_vla_prepare(VlaPrepareRequest(data=str(local), output_dir=tmp_path / "out"))

    assert result.outcome is Outcome.UNCHECKED
    assert "codebase_version 'v2.1'" in _last(result)
    assert run.calls == [] and provisions == []


def test_something_that_is_not_a_dataset_is_refused(run, provisions, tmp_path):
    (tmp_path / "rows.jsonl").write_text("{}\n", encoding="utf-8")
    result = run_vla_prepare(
        VlaPrepareRequest(data=str(tmp_path / "rows.jsonl"), output_dir=tmp_path / "out")
    )
    assert _checks(result) == {"vla prepare request": "could_not_check"}
    assert "neither a LeRobot dataset directory" in _last(result)
    assert run.calls == [] and provisions == []


def test_an_environment_this_host_cannot_build_is_refused_by_its_reason(
    monkeypatch, run, provisions, tmp_path
):
    monkeypatch.setattr(envs.StageEnv, "refusal", lambda self: "environment 'vla' needs 3.12")
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o"))
    assert _last(result) == "environment 'vla' needs 3.12"
    assert run.calls == [] and provisions == []


def test_no_provision_reports_the_unready_environment(run, provisions, tmp_path):
    result = run_vla_prepare(
        VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o", auto_provision=False)
    )
    assert _checks(result)["vla prepare environment"] == "could_not_check"
    assert "is not provisioned" in _last(result)
    assert run.calls == []


@pytest.mark.parametrize(
    ("setup", "said"),
    [
        (lambda r: setattr(r, "raises", subprocess.TimeoutExpired("python", 5)), "within 1800s"),
        (lambda r: setattr(r, "raises", OSError("no python")), "could not be started"),
        (lambda r: setattr(r, "returncode", 1), "exited 1: script said no"),
        (lambda r: setattr(r, "writes", False), "no readable answer"),
        (
            lambda r: setattr(
                r, "answer", {"ok": False, "phase": "revision", "reason": "no 'v3.0' ref"}
            ),
            "stopped at 'revision': no 'v3.0' ref",
        ),
        (lambda r: setattr(r, "answer", [1]), "not an object"),
    ],
)
def test_a_metadata_read_that_gives_no_answer_is_could_not_check(run, tmp_path, setup, said):
    setup(run)
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o"))
    assert result.outcome is Outcome.UNCHECKED
    assert _checks(result)["vla dataset metadata"] == "could_not_check"
    assert said in _last(result)
    assert not (tmp_path / "o" / "split.json").exists()
    assert (tmp_path / "o" / "prepare.json").exists(), "the failed run's reasons are written"


@pytest.mark.parametrize("answer", ["exit", "resolve"])
def test_a_hub_id_beside_a_folder_named_like_its_owner_is_read_from_the_hub(
    run, provisions, tmp_path, monkeypatch, answer
):
    """A LeRobot home at ./lerobot does not turn lerobot/libero into a path; when the Hub does
    not give it, the reason names the folder, so a misspelt local path is still explained."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lerobot").mkdir()
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o"))
    assert result.outcome is Outcome.PASSED, _last(result)
    assert run.calls[0]["spec"]["repo_id"] == "lerobot/libero"
    assert "Hub dataset lerobot/libero" in result.checks.checks[0].detail
    if answer == "exit":
        run.returncode = 1
    else:
        run.answer = {"ok": False, "phase": "resolve", "reason": "RepositoryNotFoundError: 404"}
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "p"))
    assert _checks(result)["vla dataset metadata"] == "could_not_check"
    assert "there is a folder lerobot here, but no libero in it" in _last(result)


def test_a_hub_read_beside_a_folder_named_like_its_owner_says_which_dataset_was_read(
    run, tmp_path, monkeypatch
):
    from litetune.events import EventStream

    monkeypatch.chdir(tmp_path)
    (tmp_path / "lerobot").mkdir()
    notes: list[tuple[str, int]] = []

    class Seen(EventStream):
        def note(self, message: str, **data: Any) -> None:
            notes.append((message, len(run.calls)))

    out = tmp_path / "o"
    result = run_vla_prepare(
        VlaPrepareRequest(data="lerobot/libero", output_dir=out), Seen(echo_json=False)
    )
    assert result.outcome is Outcome.PASSED
    said = "lerobot/libero was read from the Hub"
    # Said before the metadata read downloads anything, without a revision yet.
    assert [n for n in notes if said in n[0]] == [
        (
            f"{said}, not from the folder lerobot here, which holds no libero; a local dataset "
            "meant by that path is misspelt",
            0,
        )
    ]
    read = f"{said} at {SHA}, not from the folder lerobot here"
    assert any(read in t for t in result.limitations)
    report = json.loads((out / "prepare.json").read_text(encoding="utf-8"))
    (line,) = [t for t in report["limitations"] if read in t]
    assert str(tmp_path) not in line


def test_a_hub_read_with_no_folder_named_like_its_owner_adds_no_note(run, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o"))
    assert result.outcome is Outcome.PASSED
    assert not any("read from the Hub" in t for t in result.limitations)


def test_a_hub_read_that_fails_with_no_such_folder_says_nothing_of_one(run, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run.answer = {"ok": False, "phase": "resolve", "reason": "RepositoryNotFoundError: 404"}
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o"))
    assert "RepositoryNotFoundError: 404" in _last(result) and "folder" not in _last(result)


@pytest.mark.parametrize(
    ("info", "said"),
    [
        (_info(episodes=99), "says 99 episodes and the episode table has 15"),
        (_info(frames=1), "says 1 frames and the episode table's lengths sum to"),
    ],
)
def test_an_episode_table_that_disagrees_with_info_json_is_refused(run, tmp_path, info, said):
    run.info = info
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o"))
    assert said in _last(result)
    assert result.outcome is Outcome.UNCHECKED


def test_a_dataset_of_single_episode_tasks_cannot_be_split(run, tmp_path):
    run.episodes = _episodes({"a": 1, "b": 1, "c": 1})
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o"))
    # Failed, as text prepare's unsplittable rows are: the dataset was read, and
    # what it holds is the answer. "Could not check" would send the user to
    # run it again.
    assert _checks(result)["vla episode split"] == "failed"
    assert result.outcome is Outcome.FAILED
    assert "every one of the 3 task(s) has a single episode" in _last(result)
    assert not (tmp_path / "o" / "split.json").exists()


def test_single_episode_tasks_and_a_small_heldout_are_limitations(run, tmp_path):
    run.episodes = _episodes({"lonely": 1, "many": 9})
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o"))
    assert result.outcome is Outcome.PASSED
    assert any("1 task(s) have one episode" in t and "'lonely'" in t for t in result.limitations)
    assert any("held-out split has 2 episodes, below 200" in t for t in result.limitations)
    lines = summarise(result)
    assert lines[0] == "outcome: passed"
    assert any("8 train / 2 held-out episodes" in line for line in lines)
    assert any(line.startswith("  note: ") for line in lines)


def test_min_heldout_examples_zero_records_no_size_limitation(run, tmp_path):
    result = run_vla_prepare(
        VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o", min_heldout_examples=0)
    )
    assert result.limitations == []


def test_the_metadata_script_compiles_and_reads_only_metadata():
    compile(METADATA_SCRIPT, SCRIPT_NAME, "exec")
    assert "allow_patterns=[pattern]" in METADATA_SCRIPT
    assert 'sha, "meta/**")' in METADATA_SCRIPT and 'sha, "data/**")' in METADATA_SCRIPT
    assert "import torch" not in METADATA_SCRIPT


def test_a_task_source_the_host_does_not_know_is_refused(run, tmp_path):
    run.answer = {**run._answer({"path": None, "ref": "v3.0"}), "task_source": "guess"}
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o"))
    assert "names no task source it knows ('guess')" in _last(result)


def test_a_windows_spelled_hub_id_is_passed_on_with_slashes(monkeypatch, run, tmp_path):
    from pathlib import PureWindowsPath

    from litetune import vla_dataset

    monkeypatch.setattr(vla_dataset, "PurePath", PureWindowsPath)
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot\\libero", output_dir=tmp_path / "o"))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert run.calls[0]["spec"]["repo_id"] == "lerobot/libero"
    assert read_split(tmp_path / "o" / "split.json").repo_id == "lerobot/libero"


# ---------------------------------------------------------------------------
# The metadata script itself, with pyarrow faked by file
#
# The episode table below has exactly the columns lerobot/libero's has at a1aaacb7 (read on a
# Linux VM, 2026-12-08): no `tasks`. Its meta/tasks.parquet has `task_index` and the pandas index
# `__index_level_0__`, which holds the task text.
# ---------------------------------------------------------------------------

LIBERO_CAMERAS = ("observation.images.image", "observation.images.image2")
LIBERO_EPISODE_COLUMNS = (
    "episode_index",
    "length",
    "dataset_from_index",
    "dataset_to_index",
    "data/chunk_index",
    "data/file_index",
    *(
        f"videos/{camera}/{field}"
        for camera in LIBERO_CAMERAS
        for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    ),
    "stats/action/mean",
    "stats/observation.state/max",
)
TASK_TEXTS = ("put the bowl on the plate", "open the top drawer")


class _Column:
    def __init__(self, values: list[Any]) -> None:
        self._values = values

    def to_pylist(self) -> list[Any]:
        return list(self._values)


class _Schema:
    def __init__(self, names: list[str], pandas: dict[str, Any] | None) -> None:
        self.names = names
        self.pandas_metadata = pandas


class _Table:
    def __init__(self, columns: dict[str, list[Any]], pandas: dict[str, Any] | None) -> None:
        self._columns = columns
        self.column_names = list(columns)
        self.schema = _Schema(list(columns), pandas)

    def column(self, name: str) -> _Column:
        return _Column(self._columns[name])

    def to_pylist(self) -> list[dict[str, Any]]:
        n = len(next(iter(self._columns.values())))
        return [{k: v[i] for k, v in self._columns.items()} for i in range(n)]


class FakeParquet:
    """`pyarrow.parquet` as the script calls it: `read_schema` and `read_table`, by file."""

    def __init__(self) -> None:
        self.tables: dict[Path, _Table] = {}
        self.read: list[tuple[Path, tuple[str, ...] | None]] = []

    def add(self, path: Path, columns: dict[str, list[Any]], pandas=None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(repr(columns).encode())
        self.tables[path] = _Table(columns, pandas)

    def read_schema(self, path: Path) -> _Schema:
        return self.tables[Path(path)].schema

    def read_table(self, path: Path, columns: list[str] | None = None) -> _Table:
        self.read.append((Path(path), tuple(columns) if columns is not None else None))
        table = self.tables[Path(path)]
        if columns is None:
            return table
        return _Table({c: table._columns[c] for c in columns}, table.schema.pandas_metadata)


def _libero_like(root: Path, pq: FakeParquet, lengths=(3, 2, 4, 3), tasks=(0, 1, 0, 1)) -> None:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    info = _info(episodes=len(lengths), frames=sum(lengths))
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    n = len(lengths)
    episode_table: dict[str, list[Any]] = {c: [0.0] * n for c in LIBERO_EPISODE_COLUMNS}
    episode_table["episode_index"] = list(range(n))
    episode_table["length"] = list(lengths)
    pq.add(root / "meta/episodes/chunk-000/file-000.parquet", episode_table)
    pq.add(
        root / "meta/tasks.parquet",
        {"task_index": [0, 1], "__index_level_0__": list(TASK_TEXTS)},
        pandas={"index_columns": ["__index_level_0__"]},
    )
    frames = [(e, tasks[e]) for e in range(n) for _ in range(lengths[e])]
    half = len(frames) // 2
    for i, chunk in enumerate((frames[:half], frames[half:])):
        pq.add(
            root / f"data/chunk-000/file-00{i}.parquet",
            {
                "episode_index": [e for e, _ in chunk],
                "task_index": [t for _, t in chunk],
                "index": list(range(len(chunk))),
                "observation.state": [[0.0] * 8 for _ in chunk],
                "action": [[0.0] * 7 for _ in chunk],
            },
        )


@pytest.fixture
def script(monkeypatch) -> tuple[dict[str, Any], FakeParquet]:
    import sys
    import types

    fake = FakeParquet()
    pyarrow = types.ModuleType("pyarrow")
    parquet = types.ModuleType("pyarrow.parquet")
    parquet.read_schema = fake.read_schema  # type: ignore[attr-defined]
    parquet.read_table = fake.read_table  # type: ignore[attr-defined]
    pyarrow.parquet = parquet  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    namespace: dict[str, Any] = {"__name__": "litetune_vla_metadata"}
    exec(compile(METADATA_SCRIPT, SCRIPT_NAME, "exec"), namespace)
    return namespace, fake


def _hub(namespace: dict[str, Any], root: Path) -> list[str]:
    downloads: list[str] = []
    namespace["resolve"] = lambda repo_id, ref: SHA

    def download(repo_id, sha, pattern):
        assert (repo_id, sha) == ("lerobot/libero", SHA)
        downloads.append(pattern)
        return root

    namespace["download"] = download
    return downloads


def test_libero_shaped_metadata_takes_tasks_from_data(script, tmp_path):
    namespace, pq = script
    root = tmp_path / "snapshot"
    _libero_like(root, pq)
    downloads = _hub(namespace, root)

    out = namespace["main"]({"repo_id": "lerobot/libero", "path": None, "ref": "v3.0"})

    assert downloads == ["meta/**", "data/**"]
    assert out["task_source"] == "data"
    assert out["revision"] == SHA
    assert [(e["episode_index"], e["tasks"], e["length"]) for e in out["episodes"]] == [
        (0, [TASK_TEXTS[0]], 3),
        (1, [TASK_TEXTS[1]], 2),
        (2, [TASK_TEXTS[0]], 4),
        (3, [TASK_TEXTS[1]], 3),
    ]
    data_reads = [cols for path, cols in pq.read if "data" in path.parts]
    assert data_reads and all(cols == ("episode_index", "task_index") for cols in data_reads)
    episode_reads = [cols for path, cols in pq.read if "episodes" in path.parts]
    assert episode_reads == [("episode_index", "length")]
    files = [root / "meta/tasks.parquet", *sorted((root / "data").glob("**/*.parquet"))]
    digest = hashlib.sha256()
    for f in files:
        rel = f.relative_to(root).as_posix()
        digest.update(f"{rel}\0{hashlib.sha256(f.read_bytes()).hexdigest()}\n".encode())
    assert out["task_source_sha256"] == digest.hexdigest()
    # And the host accepts what it produced.
    episodes = episodes_from(out["episodes"])
    assert {e.stratum for e in episodes} == set(TASK_TEXTS)


def test_a_tasks_column_is_used_when_there_is_one_and_data_is_not_fetched(script, tmp_path):
    namespace, pq = script
    root = tmp_path / "snapshot"
    _libero_like(root, pq)
    table = pq.tables[root / "meta/episodes/chunk-000/file-000.parquet"]
    table._columns["tasks"] = [["a"], ["b"], ["a"], ["b"]]
    table.column_names.append("tasks")
    table.schema.names.append("tasks")
    downloads = _hub(namespace, root)

    out = namespace["main"]({"repo_id": "lerobot/libero", "path": None, "ref": "v3.0"})

    assert downloads == ["meta/**"]
    assert out["task_source"] == "meta/episodes" and out["task_source_sha256"] is None
    assert [e["tasks"] for e in out["episodes"]] == [["a"], ["b"], ["a"], ["b"]]


def test_a_local_dataset_reads_its_own_data_folder(script, tmp_path):
    namespace, pq = script
    _libero_like(tmp_path / "ds", pq)
    out = namespace["main"]({"repo_id": None, "path": str(tmp_path / "ds"), "ref": "v3.0"})
    assert out["task_source"] == "data" and len(out["episodes"]) == 4


@pytest.mark.parametrize(
    ("damage", "said"),
    [
        ("length", "episode 1 has length 9 in the episode table and 2 frames in data/"),
        ("task", "task_index 7 is not in meta/tasks.parquet"),
        ("episode", "data/ and the episode table list different episodes"),
        ("mixed", "some meta/episodes files have a tasks column and some do not"),
        ("tasks_file", "meta/tasks.parquet has columns"),
    ],
)
def test_data_that_disagrees_with_the_episode_table_stops_the_read(script, tmp_path, damage, said):
    namespace, pq = script
    root = tmp_path / "ds"
    _libero_like(root, pq)
    if damage == "length":
        pq.tables[root / "meta/episodes/chunk-000/file-000.parquet"]._columns["length"][1] = 9
    elif damage == "task":
        pq.tables[root / "data/chunk-000/file-001.parquet"]._columns["task_index"][0] = 7
    elif damage == "episode":
        pq.tables[root / "data/chunk-000/file-001.parquet"]._columns["episode_index"][-1] = 99
    elif damage == "mixed":
        pq.add(
            root / "meta/episodes/chunk-000/file-001.parquet",
            {"episode_index": [4], "length": [1], "tasks": [["a"]]},
        )
    else:
        pq.add(root / "meta/tasks.parquet", {"task_index": [0, 1], "a": ["x", "y"], "b": [1, 2]})
    with pytest.raises(namespace["Stopped"], match=re.escape(said)):
        namespace["main"]({"repo_id": None, "path": str(root), "ref": "v3.0"})


@pytest.mark.parametrize("with_tasks", [False, True], ids=["data", "meta-episodes"])
def test_prepare_records_what_digest_source_recomputes(script, tmp_path, with_tasks):
    """tune and verify embed `vla_dataset.DIGEST_SOURCE`; over the same tree it must give exactly
    what prepare's metadata script recorded."""
    from litetune.vla_dataset import DIGEST_SOURCE

    namespace, pq = script
    root = tmp_path / "snapshot"
    _libero_like(root, pq)
    if with_tasks:
        table = pq.tables[root / "meta/episodes/chunk-000/file-000.parquet"]
        table._columns["tasks"] = [["a"], ["b"], ["a"], ["b"]]
        table.column_names.append("tasks")
        table.schema.names.append("tasks")
    out = namespace["main"]({"repo_id": None, "path": str(root), "ref": "v3.0"})

    fresh: dict[str, Any] = {}
    exec(compile(DIGEST_SOURCE, "digest", "exec"), fresh)
    again = fresh["dataset_digests"](str(root), out["task_source"])
    assert again == {k: out[k] for k in again}
    assert out["task_source"] == ("meta/episodes" if with_tasks else "data")
    assert (out["task_source_sha256"] is None) is with_tasks


def test_meta_and_data_in_different_snapshots_stop_the_read(script, tmp_path):
    namespace, pq = script
    root = tmp_path / "snapshot"
    _libero_like(root, pq)
    namespace["resolve"] = lambda repo_id, ref: SHA
    namespace["download"] = lambda r, s, pattern: root if pattern == "meta/**" else tmp_path
    with pytest.raises(namespace["Stopped"], match="not beside meta/"):
        namespace["main"]({"repo_id": "lerobot/libero", "path": None, "ref": "v3.0"})


@pytest.mark.parametrize("name", ["prepare.json", "split.json"])
@pytest.mark.parametrize("kind", ["file", "folder", "link"])
def test_what_is_at_the_report_or_split_name_refuses_before_anything_is_written(
    run, tmp_path, name, kind
):
    """Audit 2, and Codex on 40871bc: a foreign or linked prepare.json was skipped with a note
    and the run still passed. Now the run is refused before it writes anything."""
    out = tmp_path / "out"
    out.mkdir()
    victim = tmp_path / "victim.json"
    victim.write_text("theirs", encoding="utf-8")
    if kind == "file":
        (out / name).write_text("my notes\n", encoding="utf-8")
    elif kind == "folder":
        (out / name).mkdir()
    else:
        (out / name).symlink_to(victim)
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out))

    assert result.outcome is Outcome.UNCHECKED
    assert _checks(result)[REQUEST_CHECK] == "could_not_check"
    assert run.calls == []
    assert sorted(p.name for p in out.iterdir()) == [name]
    assert victim.read_text(encoding="utf-8") == "theirs"
    assert result.report_path is None and result.split_path is None


def test_a_second_run_replaces_its_own_split_and_report(run, tmp_path):
    out = tmp_path / "out"
    run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out, seed=1))
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out, seed=2))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert json.loads((out / "split.json").read_text(encoding="utf-8"))["seed"] == 2
    assert json.loads((out / "prepare.json").read_text(encoding="utf-8"))["outcome"] == "passed"


def test_a_linked_output_root_is_written_under_the_folder_it_points_at(run, tmp_path):
    disk = tmp_path / "other-disk"
    disk.mkdir()
    (tmp_path / "out").symlink_to(disk, target_is_directory=True)
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "out"))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert (disk / "split.json").is_file() and (disk / "prepare.json").is_file()


# ---------------------------------------------------------------------------
# A dataset no policy tune trains can learn from
# ---------------------------------------------------------------------------

NO_ACTION = {k: v for k, v in FEATURES.items() if k != "action"}
NO_CAMERA = {k: v for k, v in FEATURES.items() if not k.startswith("observation.images.")}


@pytest.mark.parametrize(
    ("features", "said"), [(NO_ACTION, "no `action` feature"), (NO_CAMERA, "no camera")]
)
def test_a_hub_dataset_tune_cannot_train_on_fails_with_the_reason(run, tmp_path, features, said):
    run.info = {**_info(episodes=len(run.episodes), frames=sum(e.length for e in run.episodes))}
    run.info["features"] = features
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/x", output_dir=tmp_path / "out"))
    assert result.outcome is Outcome.FAILED
    assert _checks(result)[FEATURES_CHECK] == "failed"
    assert said in _last(result)
    assert not (tmp_path / "out" / "split.json").exists()
    report = json.loads((tmp_path / "out" / "prepare.json").read_text(encoding="utf-8"))
    assert report["outcome"] == "failed"


@pytest.mark.parametrize(
    ("features", "said"),
    [
        (NO_ACTION, "no `action` feature"),
        (NO_CAMERA, "no camera"),
        ({**NO_CAMERA, "observation.images.top": {"dtype": "image", "shape": [64, 64, 3]}}, None),
    ],
)
def test_a_local_dataset_tune_cannot_train_on_fails_before_anything_is_provisioned(
    run, provisions, local, tmp_path, features, said
):
    info = {**_info(), "features": features}
    (local / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    result = run_vla_prepare(VlaPrepareRequest(data=str(local), output_dir=tmp_path / "out"))
    if said is None:
        assert FEATURES_CHECK not in _checks(result)
        return
    assert result.outcome is Outcome.FAILED
    assert _checks(result)[FEATURES_CHECK] == "failed" and said in _last(result)
    assert run.calls == [] and provisions == []


def test_features_problem_reads_the_features_alone():
    assert features_problem(FEATURES) is None
    assert "action" in (features_problem(NO_ACTION) or "")
    assert "camera" in (features_problem(NO_CAMERA) or "")


# ---------------------------------------------------------------------------
# --output-dir: only what an earlier prepare wrote is replaced, never through a link
# ---------------------------------------------------------------------------


def test_split_json_is_written_with_the_folder_s_normal_mode(run, tmp_path):
    out = tmp_path / "out"
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out))
    assert result.outcome is Outcome.PASSED
    umask = os.umask(0)
    os.umask(umask)
    for name in ("split.json", "prepare.json"):
        assert stat.S_IMODE((out / name).stat().st_mode) == 0o666 & ~umask, name
    assert (out / OWNER_MARKER).is_file()


def test_prepare_runs_again_into_its_own_folder(run, tmp_path):
    out = tmp_path / "out"
    run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out, seed=0))
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out, seed=5))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert read_split(out / "split.json").seed == 5


@pytest.mark.parametrize("name", ["prepare.json", "split.json"])
def test_a_link_where_prepare_writes_is_refused_and_its_target_is_left_alone(run, tmp_path, name):
    out, target = tmp_path / "out", tmp_path / "unrelated" / "notes.txt"
    target.parent.mkdir()
    target.write_text("my notes", encoding="utf-8")
    out.mkdir()
    (out / name).symlink_to(target)
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out))
    assert result.outcome is Outcome.UNCHECKED
    assert "--output-dir" in _last(result)
    assert target.read_text(encoding="utf-8") == "my notes"
    assert run.calls == []


@pytest.mark.parametrize("name", ["prepare.json", "split.json"])
def test_a_link_put_in_place_of_an_earlier_run_s_file_is_refused(run, tmp_path, name):
    out, target = tmp_path / "out", tmp_path / "notes.txt"
    run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out))
    target.write_text("my notes", encoding="utf-8")
    (out / name).unlink()
    (out / name).symlink_to(target)
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out))
    assert result.outcome is Outcome.UNCHECKED
    assert "symbolic link" in _last(result)
    assert target.read_text(encoding="utf-8") == "my notes"


def test_a_folder_of_other_files_is_not_written_into(run, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out))
    assert result.outcome is Outcome.UNCHECKED
    assert sorted(p.name for p in out.iterdir()) == ["notes.txt"]


def test_a_split_changed_since_prepare_wrote_it_is_not_replaced(run, tmp_path):
    out = tmp_path / "out"
    run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out))
    (out / "split.json").write_text("edited by hand", encoding="utf-8")
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out))
    assert result.outcome is Outcome.UNCHECKED
    assert (out / "split.json").read_text(encoding="utf-8") == "edited by hand"


def test_a_failed_rerun_says_the_split_in_the_folder_is_an_earlier_run_s(run, tmp_path):
    out = tmp_path / "out"
    run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out))
    earlier = (out / "split.json").read_bytes()
    run.info = {**_info(episodes=len(run.episodes), frames=sum(e.length for e in run.episodes))}
    run.info["features"] = NO_ACTION
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=out))
    assert result.outcome is Outcome.FAILED
    assert (out / "split.json").read_bytes() == earlier
    report = json.loads((out / "prepare.json").read_text(encoding="utf-8"))
    assert report["split_written"] is False
    assert report["files_from_an_earlier_run"] == ["split.json"]
    assert any("is an earlier run's" in line for line in summarise(result))


def test_a_first_run_that_fails_names_no_earlier_split(run, tmp_path):
    run.info = {**_info(episodes=len(run.episodes), frames=sum(e.length for e in run.episodes))}
    run.info["features"] = NO_ACTION
    result = run_vla_prepare(VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o"))
    report = json.loads((tmp_path / "o" / "prepare.json").read_text(encoding="utf-8"))
    assert report["files_from_an_earlier_run"] == []
    assert not any("earlier run's" in line for line in summarise(result))
