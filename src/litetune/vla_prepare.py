"""`prepare` for a LeRobot dataset: an episode-level, per-task, seeded train/held-out split.

A LeRobot dataset is a set of episodes, each a run of frames recorded under one or more task
instructions. Frames of one episode are consecutive samples of one trajectory, so a split by
frame would put near-copies of a held-out frame into training; the split here is by episode,
never by frame. It is stratified by task, so every task with more than one episode is seen in
both halves, and seeded, so the same dataset and seed give the same split on any machine and
in any input order.

What this stage reads is the dataset's metadata only (`meta/info.json` and the episode table
under `meta/episodes/`, LeRobot dataset format v3.0). Reading the episode table needs pyarrow,
so that read runs as a script inside `envs.VLA`; for a Hub dataset the script also resolves the
revision to a commit and downloads `meta/` alone. The split itself is computed here, in pure
Python (`split_episodes`), and written to `<output_dir>/split.json`, the record `tune` and
`verify` read (`vla_dataset.read_split`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Final, TypeGuard

from litetune import envs, owned
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.owned import output_root
from litetune.prepare import DEFAULT_HELDOUT_FRACTION, MIN_HELDOUT_EXAMPLES
from litetune.vla_dataset import (
    DIGEST_SOURCE,
    SPLIT_KIND,
    SPLIT_SCHEMA,
    TASK_SOURCES,
    VlaError,
    hub_dataset_id,
    looks_like_lerobot_dataset,
    read_split,
)

logger = logging.getLogger(__name__)

VLA_PREPARE_SCHEMA: Final = "litetune.vla-prepare/1"
SPLIT_NAME: Final = "split.json"
REPORT_NAME: Final = "prepare.json"
SCRIPT_NAME: Final = "litetune_vla_metadata.py"

# The dataset format LeRobot 0.7.0 reads (`CODEBASE_VERSION`,
# lerobot/datasets/dataset_metadata.py:64). Given no revision, LeRobot asks for the Hub ref of
# that name (`get_safe_version`, lerobot/datasets/utils.py:447); prepare resolves the same ref, and
# refuses a dataset that lacks it rather than following get_safe_version's fallbacks.
CODEBASE_VERSION: Final = "v3.0"

# A bound on the metadata read, not a measurement of it. The read downloads `meta/` (whose episode
# files carry per-episode statistics too: `save_episode`, lerobot/datasets/dataset_metadata.py)
# and, for a dataset whose episode table has no `tasks` column, the `data/` files' two columns.
DEFAULT_TIMEOUT_S: Final = 1800

REQUEST_CHECK: Final = "vla prepare request"
ENV_CHECK: Final = "vla prepare environment"
METADATA_CHECK: Final = "vla dataset metadata"
SPLIT_CHECK: Final = "vla episode split"
OUTPUT_CHECK: Final = "vla split written"


class VlaPrepareError(VlaError):
    """A request that cannot be made, named before anything runs."""


@dataclass(frozen=True)
class VlaPrepareRequest:
    """One split of one LeRobot dataset.

    `heldout_fraction` and `min_heldout_examples` default as the LLM `prepare` does
    (`prepare.DEFAULT_HELDOUT_FRACTION`, `prepare.MIN_HELDOUT_EXAMPLES`). Both they and
    `heldout_size` apply per task: a task of n episodes holds out ceil(n * fraction), or
    `heldout_size`, and never all n. `min_heldout_examples` counts held-out episodes, the unit
    `verify`'s interval is taken over; below it the split is written with a limitation.
    """

    data: str
    output_dir: Path
    seed: int = 0
    heldout_fraction: float = DEFAULT_HELDOUT_FRACTION
    heldout_size: int | None = None
    min_heldout_examples: int = MIN_HELDOUT_EXAMPLES
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    env: envs.StageEnv = field(default=envs.VLA)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", str(self.data))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise VlaPrepareError(f"--seed must be a whole number, not {self.seed!r}")
        if not 0.0 < self.heldout_fraction < 1.0:
            raise VlaPrepareError(
                f"--heldout-fraction must be between 0 and 1 exclusive, not {self.heldout_fraction}"
            )
        if self.heldout_size is not None and self.heldout_size < 1:
            raise VlaPrepareError(f"--heldout-size must be at least 1, not {self.heldout_size}")
        if self.min_heldout_examples < 0:
            raise VlaPrepareError(
                f"--min-heldout-examples must not be negative, not {self.min_heldout_examples}"
            )
        if not isinstance(self.timeout_s, int) or isinstance(self.timeout_s, bool):
            raise VlaPrepareError(f"--timeout-s must be a whole number, not {self.timeout_s!r}")
        if self.timeout_s <= 0:
            raise VlaPrepareError(f"--timeout-s must be positive, not {self.timeout_s}")

    @property
    def local(self) -> Path | None:
        """The dataset directory, when `data` names one; None for a Hub id."""
        path = Path(self.data)
        return path if path.is_dir() else None

    @property
    def repo_id(self) -> str | None:
        """The Hub dataset id, `/`-separated, when `data` is one; None for a local dataset."""
        return None if self.local is not None else hub_dataset_id(self.data)

    @property
    def split_path(self) -> Path:
        return self.output_dir / SPLIT_NAME

    def as_dict(self) -> dict[str, Any]:
        return {
            "data": self.data,
            "output_dir": str(self.output_dir),
            "seed": self.seed,
            "heldout_fraction": self.heldout_fraction,
            "heldout_size": self.heldout_size,
            "min_heldout_examples": self.min_heldout_examples,
            "timeout_s": self.timeout_s,
            "environment": {"name": self.env.name, "identity": self.env.identity},
        }


# -- the split, in pure Python ----------------------------------------------------------------


@dataclass(frozen=True)
class Episode:
    """One row of the dataset's episode table: its index, its tasks and its frame count."""

    index: int
    tasks: tuple[str, ...]
    length: int

    @property
    def stratum(self) -> str:
        """The task the episode is placed under: its first task, in sorted order.

        Each episode is placed once. An episode with several tasks is listed under every one of
        them in `split.json`'s `tasks`, on the side it was placed on.
        """
        return min(self.tasks)


@dataclass(frozen=True)
class EpisodeSplit:
    train: tuple[int, ...]
    heldout: tuple[int, ...]
    tasks: Mapping[str, Mapping[str, tuple[int, ...]]]
    frames: Mapping[str, int]
    # Strata (tasks) with a single episode, which stays in train.
    single_episode_tasks: tuple[str, ...]


def placement_key(seed: int, episode_index: int) -> str:
    """Where an episode sorts within its task: sha256 of `f"{seed}:{episode_index}"`, hex."""
    return hashlib.sha256(f"{seed}:{episode_index}".encode()).hexdigest()


def heldout_count(n: int, fraction: float, size: int | None = None) -> int:
    """How many of a task's `n` episodes are held out: ceil(n * fraction), or `size`; never all.

    The fraction is taken as the decimal it was written as (`Fraction(repr(fraction))`): in
    binary floating point 100 * 0.07 is 7.000000000000001, whose ceiling is 8.
    """
    if n < 2:
        return 0
    wanted = size if size is not None else math.ceil(n * Fraction(repr(fraction)))
    return max(1, min(wanted, n - 1))


def heldout_rule(fraction: float, size: int | None) -> str:
    """The rule `split_episodes` applied, as `split.json` records it."""
    count = f"min({size}, n-1)" if size is not None else f"ceil(n*{fraction!r}), at most n-1"
    return (
        "per task: sort episodes by sha256(f'{seed}:{episode_index}'), hold out the first "
        f"{count}; a task with one episode stays in train. An episode with several tasks is "
        "placed under the first of them in sorted order, and listed under each of them"
    )


def split_episodes(
    episodes: Sequence[Episode], seed: int, fraction: float, size: int | None = None
) -> EpisodeSplit:
    """Split by episode, per task, by each episode's `placement_key`.

    Depends on the set of episodes and the seed only, not on the order they arrive in.
    """
    seen: set[int] = set()
    by_task: dict[str, list[Episode]] = {}
    for episode in episodes:
        if episode.index in seen:
            raise VlaError(f"episode {episode.index} appears more than once in the episode table")
        seen.add(episode.index)
        by_task.setdefault(episode.stratum, []).append(episode)
    train: list[int] = []
    heldout: list[int] = []
    frames = {"train": 0, "heldout": 0}
    sides: dict[str, dict[str, list[int]]] = {}
    single: list[str] = []
    for task in sorted(by_task):
        members = sorted(by_task[task], key=lambda e: (placement_key(seed, e.index), e.index))
        k = heldout_count(len(members), fraction, size)
        if len(members) == 1:
            single.append(task)
        for side, chosen, out in (("heldout", members[:k], heldout), ("train", members[k:], train)):
            for episode in chosen:
                out.append(episode.index)
                frames[side] += episode.length
                for name in set(episode.tasks):
                    sides.setdefault(name, {"train": [], "heldout": []})[side].append(episode.index)
    tasks = {
        name: {side: tuple(sorted(found)) for side, found in sides[name].items()}
        for name in sorted(sides)
    }
    return EpisodeSplit(
        train=tuple(sorted(train)),
        heldout=tuple(sorted(heldout)),
        tasks=tasks,
        frames=frames,
        single_episode_tasks=tuple(single),
    )


def _whole(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def episodes_from(rows: Any) -> list[Episode]:
    """The episode table the script read, checked; a `VlaError` names the first bad row."""
    if not isinstance(rows, list) or not rows:
        raise VlaError("the episode table is empty")
    out: list[Episode] = []
    for i, row in enumerate(rows):
        where = f"episode table row {i}"
        if not isinstance(row, dict):
            raise VlaError(f"{where} is not a record")
        index, tasks, length = row.get("episode_index"), row.get("tasks"), row.get("length")
        if not _whole(index) or index < 0:
            raise VlaError(f"{where}: episode_index {index!r} is not a non-negative integer")
        if not isinstance(tasks, list) or not tasks:
            raise VlaError(f"{where}: episode {index} lists no task")
        if not all(isinstance(t, str) and t.strip() for t in tasks):
            raise VlaError(f"{where}: episode {index} has a task that is not non-empty text")
        if not _whole(length) or length < 1:
            raise VlaError(f"{where}: episode {index} has length {length!r}, not a frame count")
        out.append(Episode(index=index, tasks=tuple(tasks), length=length))
    return out


INFO_FIELDS: Final = ("codebase_version", "fps", "robot_type", "total_episodes", "total_frames")


def check_info(info: Any) -> dict[str, Any]:
    """`meta/info.json`, checked for what the split records; a `VlaError` names the problem."""
    if not isinstance(info, dict):
        raise VlaError("meta/info.json is not a JSON object")
    version = info.get("codebase_version")
    if version != CODEBASE_VERSION:
        raise VlaError(
            f"meta/info.json says codebase_version {version!r}; litetune reads LeRobot datasets "
            f"of format {CODEBASE_VERSION}, the version LeRobot 0.7.0 reads. Convert the dataset "
            "with LeRobot's converter first"
        )
    fps = info.get("fps")
    if not isinstance(fps, int | float) or isinstance(fps, bool) or fps <= 0:
        raise VlaError(f"meta/info.json has fps {fps!r}, not a positive number")
    for key in ("total_episodes", "total_frames"):
        if not _whole(info.get(key)) or info[key] < 1:
            raise VlaError(f"meta/info.json has {key} {info.get(key)!r}, not a positive integer")
    if not isinstance(info.get("features"), dict) or not info["features"]:
        raise VlaError("meta/info.json lists no features")
    return info


def _task_source(answer: Mapping[str, Any]) -> str:
    source = answer.get("task_source")
    if source not in TASK_SOURCES:
        raise VlaError(f"the metadata read names no task source it knows ({source!r})")
    return str(source)


def dataset_block(answer: Mapping[str, Any], request: VlaPrepareRequest) -> dict[str, Any]:
    """`split.json`'s `dataset` object from the script's answer; `VlaError` on a bad info.json."""
    info = check_info(answer.get("info"))
    local = request.local
    return {
        "repo_id": request.repo_id,
        "path": str(local.resolve()) if local is not None else None,
        "revision": answer.get("revision") if local is None else None,
        "revision_ref": answer.get("revision_ref") if local is None else None,
        **{key: info.get(key) for key in INFO_FIELDS},
        "features": info["features"],
        "info_sha256": answer.get("info_sha256"),
        "episodes_meta_sha256": answer.get("episodes_meta_sha256"),
        "task_source": _task_source(answer),
        "task_source_sha256": answer.get("task_source_sha256"),
    }


def consistency_problem(dataset: Mapping[str, Any], episodes: Sequence[Episode]) -> str | None:
    """Whether the episode table and info.json describe the same dataset."""
    if len(episodes) != dataset["total_episodes"]:
        return (
            f"meta/info.json says {dataset['total_episodes']} episodes and the episode table "
            f"has {len(episodes)}"
        )
    frames = sum(e.length for e in episodes)
    if frames != dataset["total_frames"]:
        return (
            f"meta/info.json says {dataset['total_frames']} frames and the episode table's "
            f"lengths sum to {frames}"
        )
    return None


def split_record(
    dataset: Mapping[str, Any], split: EpisodeSplit, request: VlaPrepareRequest
) -> dict[str, Any]:
    """`split.json`, in the shape `vla_dataset.read_split` reads."""
    return {
        "kind": SPLIT_KIND,
        "schema": SPLIT_SCHEMA,
        "dataset": dict(dataset),
        "seed": request.seed,
        "heldout_rule": heldout_rule(request.heldout_fraction, request.heldout_size),
        "train_episodes": list(split.train),
        "heldout_episodes": list(split.heldout),
        "tasks": {
            task: {"train": list(sides["train"]), "heldout": list(sides["heldout"])}
            for task, sides in split.tasks.items()
        },
        "frames": dict(split.frames),
    }


# -- the run -------------------------------------------------------------------------------------


@dataclass
class VlaPrepareResult:
    request: VlaPrepareRequest
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="prepare:vla"))
    dataset: dict[str, Any] | None = None
    split: EpisodeSplit | None = None
    split_path: Path | None = None
    report_path: Path | None = None
    versions: dict[str, Any] | None = None
    limitations: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    def as_dict(self) -> dict[str, Any]:
        split = self.split
        return {
            "schema": VLA_PREPARE_SCHEMA,
            "direction": "vla",
            "outcome": self.outcome.value,
            "request": self.request.as_dict(),
            "split_path": str(self.split_path) if self.split_path is not None else None,
            "dataset": (
                {k: v for k, v in self.dataset.items() if k != "features"}
                if self.dataset is not None
                else None
            ),
            "episodes": (
                {
                    "train": len(split.train),
                    "heldout": len(split.heldout),
                    "tasks": len(split.tasks),
                    "single_episode_tasks": list(split.single_episode_tasks),
                }
                if split is not None
                else None
            ),
            "frames": dict(split.frames) if split is not None else None,
            "versions": self.versions,
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
        }


def _add(result: VlaPrepareResult, events: EventStream, check: Check) -> Check:
    result.checks.add(check)
    events.check(check)
    return check


def _stop(result: VlaPrepareResult, events: EventStream, check: Check) -> VlaPrepareResult:
    _add(result, events, check)
    _write_report(result, events)
    events.stage_finished(result.outcome.value, heldout=0)
    return result


def _output_refusal(request: VlaPrepareRequest) -> str | None:
    """Why `prepare.json` or `split.json` in --output-dir cannot be written, or None: a link,
    or a file where a folder goes, on the way to either, or a file at either name that is not
    an earlier one of this stage's (by its schema). Nothing there is touched."""
    for path, schema in (
        (request.output_dir / REPORT_NAME, VLA_PREPARE_SCHEMA),
        (request.split_path, SPLIT_SCHEMA),
    ):
        below = owned.link_below(request.output_dir, path)
        if below is not None:
            return (
                f"{below} is a link, or a file where a folder goes, and prepare writes nothing "
                "through one; move it away or pass another --output-dir"
            )
        try:
            owned.check_destination(path, owned.has_schema(schema))
        except owned.NotOurs as exc:
            return f"{exc}; move it away or pass another --output-dir"
    return None


def _write_report(result: VlaPrepareResult, events: EventStream) -> None:
    """`prepare.json`, whatever the outcome, when the output folder can be made."""
    path = result.request.output_dir / REPORT_NAME
    try:
        result.request.output_dir.mkdir(parents=True, exist_ok=True)
        # Never through a link, and over an earlier report of this stage only.
        owned.write_owned_file(
            path, json.dumps(result.as_dict(), indent=2), owned.has_schema(VLA_PREPARE_SCHEMA)
        )
    except owned.NotOurs as exc:
        events.note(f"{REPORT_NAME} was not written: {exc}")
        return
    except OSError:
        logger.exception("could not write %s", path)
        return
    result.report_path = path
    events.artifact(str(path), name=REPORT_NAME)


def _local_version_problem(local: Path) -> str | None:
    """A local dataset's format, read here so that a wrong one is refused before any provision."""
    try:
        info = json.loads((local / "meta" / "info.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return f"{local}/meta/info.json could not be read: {type(exc).__name__}: {exc}"
    try:
        check_info(info)
    except VlaError as exc:
        return str(exc)
    return None


def run_vla_prepare(
    request: VlaPrepareRequest, events: EventStream | None = None
) -> VlaPrepareResult:
    """Read the dataset's metadata in `envs.VLA` and write the split. Every refusal and failure
    is a check in the result; only a split that was written and read back passes."""
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started("prepare-vla", data=request.data, seed=request.seed)
    result = VlaPrepareResult(request=request)
    env = request.env

    refused_output = _output_refusal(request)
    if refused_output is not None:
        # Before anything is written, its report included: the folder is not this stage's to
        # write into, as `prepare` refuses one (`claim_output_dir`).
        _add(result, events, Check.unchecked(OUTPUT_CHECK, refused_output))
        events.stage_finished(result.outcome.value, heldout=0)
        return result
    if not looks_like_lerobot_dataset(request.data):
        return _stop(
            result,
            events,
            Check.unchecked(
                REQUEST_CHECK,
                f"{request.data} is neither a LeRobot dataset directory (one with meta/info.json) "
                "nor a Hub dataset id (org/name)",
            ),
        )
    local = request.local
    if local is not None:
        problem = _local_version_problem(local)
        if problem:
            return _stop(result, events, Check.unchecked(REQUEST_CHECK, problem))
    if not env.ready:
        refused = env.refusal()
        if refused:
            return _stop(result, events, Check.unchecked(REQUEST_CHECK, refused))
    named = f"local dataset {local}" if local is not None else f"Hub dataset {request.repo_id}"
    _add(result, events, Check.passed(REQUEST_CHECK, f"{named}, seed {request.seed}"))
    try:
        if request.auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
        logger.exception("provisioning %s failed", env.name)
        return _stop(
            result, events, Check.unchecked(ENV_CHECK, f"{env.name}: {type(exc).__name__}: {exc}")
        )
    if not env.ready:
        return _stop(
            result,
            events,
            Check.unchecked(ENV_CHECK, f"environment {env.name!r} {env.unready_detail}"),
        )
    _add(result, events, Check.passed(ENV_CHECK, f"{env.name} ({env.identity}) ready"))

    answer = _read_metadata(request, result, events)
    if answer is None:
        _write_report(result, events)
        events.stage_finished(result.outcome.value, heldout=0)
        return result
    result.versions = answer.get("versions") if isinstance(answer.get("versions"), dict) else None
    try:
        dataset = dataset_block(answer, request)
        episodes = episodes_from(answer.get("episodes"))
        problem = consistency_problem(dataset, episodes)
        if problem:
            raise VlaError(problem)
    except VlaError as exc:
        return _stop(result, events, Check.unchecked(METADATA_CHECK, str(exc)))
    result.dataset = dataset
    where = (
        f"{dataset['repo_id']} at {dataset['revision']} ({dataset['revision_ref']})"
        if dataset["repo_id"]
        else str(dataset["path"])
    )
    _add(
        result,
        events,
        Check.passed(
            METADATA_CHECK,
            f"{where}: {CODEBASE_VERSION}, {len(episodes)} episodes, "
            f"{dataset['total_frames']} frames at {dataset['fps']} fps",
        ),
    )

    try:
        split = split_episodes(
            episodes, request.seed, request.heldout_fraction, request.heldout_size
        )
    except VlaError as exc:
        # An episode listed twice: the table is malformed, the class of fault
        # the metadata checks above read as could-not-check.
        return _stop(result, events, Check.unchecked(SPLIT_CHECK, str(exc)))
    if not split.heldout:
        # Failed, not could-not-check, as text prepare's unsplittable rows are:
        # the episode table was read, and what it holds is the answer.
        return _stop(
            result,
            events,
            Check.failed(
                SPLIT_CHECK,
                f"every one of the {len(split.tasks)} task(s) has a single episode, so no episode "
                "can be held out without taking a task out of training",
            ),
        )
    result.split = split
    _add(
        result,
        events,
        Check.passed(
            SPLIT_CHECK,
            f"{len(split.train)} train and {len(split.heldout)} held-out episodes "
            f"({split.frames['train']} and {split.frames['heldout']} frames) over "
            f"{len(split.tasks)} task(s)",
            observed={"train": len(split.train), "heldout": len(split.heldout)},
        ),
    )
    if split.single_episode_tasks:
        text = (
            f"{len(split.single_episode_tasks)} task(s) have one episode, which stays in train, so "
            "nothing held out measures them: "
            + "; ".join(repr(t) for t in split.single_episode_tasks[:5])
            + ("; ..." if len(split.single_episode_tasks) > 5 else "")
        )
        result.limitations.append(text)
        events.note(text, tasks=len(split.single_episode_tasks))
    if len(split.heldout) < request.min_heldout_examples:
        text = (
            f"the held-out split has {len(split.heldout)} episodes, below "
            f"{request.min_heldout_examples}: verify's offline interval is taken over held-out "
            "episodes, so it is wide; treat a difference measured on this split as unresolved "
            "unless its interval says otherwise"
        )
        result.limitations.append(text)
        events.note(
            f"held-out split is {len(split.heldout)} episodes, below "
            f"{request.min_heldout_examples}",
            n=len(split.heldout),
            minimum=request.min_heldout_examples,
        )

    _write_split(result, events, split_record(dataset, split, request))
    _write_report(result, events)
    events.stage_finished(
        result.outcome.value,
        train=len(split.train),
        heldout=len(split.heldout),
        limitations=len(result.limitations),
    )
    return result


def _write_split(result: VlaPrepareResult, events: EventStream, record: Mapping[str, Any]) -> None:
    """Write `split.json` whole or not at all, and read it back as `tune` will."""
    path = result.request.split_path
    text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Over an earlier split of this stage only, and never a link at its name.
        owned.check_destination(path, owned.has_schema(SPLIT_SCHEMA))
        fd, staged = tempfile.mkstemp(prefix=".split-", suffix=".json", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(staged, path)
        except BaseException:
            Path(staged).unlink(missing_ok=True)
            raise
    except owned.NotOurs as exc:
        _add(result, events, Check.unchecked(OUTPUT_CHECK, f"{exc}; move it away"))
        return
    except OSError as exc:
        logger.exception("could not write %s", path)
        _add(result, events, Check.unchecked(OUTPUT_CHECK, f"{path} could not be written: {exc}"))
        return
    try:
        read_split(path)
    except VlaError as exc:
        _add(result, events, Check.failed(OUTPUT_CHECK, f"{path} does not read back: {exc}"))
        return
    result.split_path = path
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    events.artifact(str(path), name=SPLIT_NAME, content_hash=digest)
    _add(result, events, Check.passed(OUTPUT_CHECK, f"{path} (sha256 {digest[:16]})"))


def _read_metadata(
    request: VlaPrepareRequest, result: VlaPrepareResult, events: EventStream
) -> dict[str, Any] | None:
    """Run the metadata script in the stage environment; its answer, or None after a check."""
    local = request.local
    with tempfile.TemporaryDirectory(prefix="litetune-vla-prepare-") as staging:
        root = Path(staging)
        script, spec_path, answer_path = (
            root / SCRIPT_NAME,
            root / "spec.json",
            root / "answer.json",
        )
        script.write_text(METADATA_SCRIPT, encoding="utf-8")
        spec = {
            "repo_id": request.repo_id,
            "path": str(local.resolve()) if local is not None else None,
            "ref": CODEBASE_VERSION,
            "answer": str(answer_path),
        }
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        # A local dataset is read without the network; a Hub one needs it.
        variables = {"HF_HUB_OFFLINE": "1"} if local is not None else None
        try:
            proc = request.env.run(
                ["python", str(script), str(spec_path)], timeout=request.timeout_s, env=variables
            )
        except subprocess.TimeoutExpired:
            _add(
                result,
                events,
                Check.unchecked(
                    METADATA_CHECK, f"the metadata read gave no result within {request.timeout_s}s"
                ),
            )
            return None
        except OSError as exc:
            _add(
                result,
                events,
                Check.unchecked(
                    METADATA_CHECK,
                    f"the metadata read could not be started: {type(exc).__name__}: {exc}",
                ),
            )
            return None
        said = (proc.stderr or "").strip()[-600:] or "no stderr"
        reading = read_returncode(proc.returncode)
        if not reading.conclusive or proc.returncode != 0:
            text = (
                reading.describe("the metadata read")
                if not reading.conclusive
                else f"the metadata read exited {proc.returncode}"
            )
            _add(result, events, Check.unchecked(METADATA_CHECK, f"{text}: {said}"))
            return None
        try:
            answer = json.loads(answer_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            _add(
                result,
                events,
                Check.unchecked(
                    METADATA_CHECK,
                    f"the metadata read exited 0 with no readable answer ({exc}): {said}",
                ),
            )
            return None
    if not isinstance(answer, dict):
        _add(
            result,
            events,
            Check.unchecked(METADATA_CHECK, "the metadata read's answer is not an object"),
        )
        return None
    if answer.get("ok") is not True:
        _add(
            result,
            events,
            Check.unchecked(
                METADATA_CHECK,
                f"the metadata read stopped at {answer.get('phase')!r}: {answer.get('reason')}",
            ),
        )
        return None
    return answer


def summarise(result: VlaPrepareResult) -> list[str]:
    lines = [f"outcome: {result.outcome.value}"]
    dataset, split = result.dataset, result.split
    if dataset is not None:
        where = (
            f"{dataset['repo_id']} at {str(dataset['revision'])[:12]}"
            if dataset["repo_id"]
            else str(dataset["path"])
        )
        lines.append(
            f"  {where}: {dataset['total_episodes']} episodes, {dataset['total_frames']} frames, "
            f"{dataset['robot_type']}"
        )
    if split is not None:
        lines.append(
            f"  {len(split.train)} train / {len(split.heldout)} held-out episodes "
            f"({split.frames['train']} / {split.frames['heldout']} frames) over "
            f"{len(split.tasks)} task(s), seed {result.request.seed}, split by episode per task"
        )
    if result.split_path is not None:
        lines.append(f"  {result.split_path}")
    else:
        lines.append("  no split was written")
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    return lines


# Runs inside envs.VLA. Spec: {"repo_id": str | None, "path": str | None, "ref": "v3.0",
# "answer": path}. Writes {"ok": true, "revision", "revision_ref", "info", "info_sha256",
# "episodes_meta_sha256", "episode_files", "episodes": [{episode_index, tasks, length}],
# "task_source", "task_source_sha256", "versions"} or {"ok": false, "phase", "reason"}, and exits
# 0 once it is written.
#
# Where an episode's tasks come from. LeRobot 0.7.0 writes `episode_index`, `tasks` and `length`
# for every episode it records (`save_episode`, lerobot/datasets/dataset_metadata.py), and the
# episode table is read for those columns alone (its per-episode statistics are not). A dataset
# converted to v3.0 can lack `tasks`: lerobot/libero at a1aaacb7 has `episode_index`, `length`,
# the `dataset_*_index`, `data/*`, `videos/*` and `stats/*` columns and no `tasks` (read on a
# Linux VM, 2026-12-08). Then each frame's `task_index` in `data/**/*.parquet` (that column and
# `episode_index` only) is mapped through `meta/tasks.parquet`, whose pandas index holds the task
# text (lerobot/libero's: columns `task_index` and `__index_level_0__`), and `data/**` is
# downloaded only in that case. `task_source` says which was read; `task_source_sha256` covers
# `meta/tasks.parquet` and the data files when they were.
METADATA_SCRIPT: Final = (
    r'''
"""Read a LeRobot dataset's metadata: info.json and the episode table, nothing else."""
import importlib.metadata
import json
import sys
import traceback
from pathlib import Path

COLUMNS = ("episode_index", "length")
DATA_COLUMNS = ("episode_index", "task_index")
VERSIONED = ("lerobot", "huggingface-hub", "pyarrow")


class Stopped(Exception):
    def __init__(self, phase, reason):
        super().__init__(reason)
        self.phase = phase
'''
    + DIGEST_SOURCE
    + r'''


def versions():
    out = {}
    for name in VERSIONED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def resolve(repo_id, ref):
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RevisionNotFoundError

    api = HfApi()
    try:
        return api.dataset_info(repo_id, revision=ref).sha
    except RevisionNotFoundError:
        refs = api.list_repo_refs(repo_id, repo_type="dataset")
        names = sorted(r.name for r in [*refs.branches, *refs.tags])
        raise Stopped(
            "revision",
            f"{repo_id} has no {ref!r} ref, which LeRobot 0.7.0 loads a dataset at; its refs are "
            f"{names}",
        ) from None


def download(repo_id, sha, pattern):
    from huggingface_hub import snapshot_download
    from lerobot.utils.constants import HF_LEROBOT_HUB_CACHE

    return Path(snapshot_download(
        repo_id, repo_type="dataset", revision=sha, cache_dir=HF_LEROBOT_HUB_CACHE,
        allow_patterns=[pattern],
    ))


def task_texts(path):
    """meta/tasks.parquet as {task_index: text}; the text is the pandas index column."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    names = table.column_names
    pandas = table.schema.pandas_metadata or {}
    index = [c for c in pandas.get("index_columns", []) if isinstance(c, str) and c in names]
    others = [n for n in names if n != "task_index"]
    column = index[0] if len(index) == 1 else (others[0] if len(others) == 1 else None)
    if "task_index" not in names or column is None:
        raise Stopped("read", f"meta/tasks.parquet has columns {names}; no task_index and text")
    keys, texts = table.column("task_index").to_pylist(), table.column(column).to_pylist()
    if len(set(keys)) != len(keys) or not all(isinstance(t, str) and t for t in texts):
        raise Stopped("read", "meta/tasks.parquet repeats a task_index or has a task with no text")
    return dict(zip(keys, texts))


def tasks_from_data(root, episodes):
    """Each episode's tasks, from its frames' task_index; checks the frame counts too."""
    import pyarrow.parquet as pq

    files = sorted((root / "data").glob("**/*.parquet"))
    if not files:
        raise Stopped("read", "the episode table has no tasks column and data/ has no parquet")
    texts = task_texts(root / "meta" / "tasks.parquet")
    found, frames = {}, {}
    for path in files:
        rel = path.relative_to(root).as_posix()
        missing = [c for c in DATA_COLUMNS if c not in pq.read_schema(path).names]
        if missing:
            raise Stopped("read", f"{rel} has no column {missing}")
        table = pq.read_table(path, columns=list(DATA_COLUMNS))
        for episode, task in zip(
            table.column("episode_index").to_pylist(), table.column("task_index").to_pylist()
        ):
            if task not in texts:
                raise Stopped("read", f"{rel}: task_index {task} is not in meta/tasks.parquet")
            found.setdefault(episode, {})[texts[task]] = None
            frames[episode] = frames.get(episode, 0) + 1
    listed = {e["episode_index"] for e in episodes}
    if set(found) != listed:
        extra, absent = sorted(set(found) - listed), sorted(listed - set(found))
        raise Stopped(
            "read",
            f"data/ and the episode table list different episodes (only in data/: {extra[:5]}, "
            f"only in the table: {absent[:5]})",
        )
    for e in episodes:
        if frames[e["episode_index"]] != e["length"]:
            raise Stopped(
                "read",
                f"episode {e['episode_index']} has length {e['length']} in the episode table "
                f"and {frames[e['episode_index']]} frames in data/",
            )
        e["tasks"] = list(found[e["episode_index"]])


def read(root, out, fetch_data):
    raw = (root / "meta" / "info.json").read_bytes()
    out["info"] = json.loads(raw)
    if not isinstance(out["info"], dict) or out["info"].get("codebase_version") != "v3.0":
        return
    import pyarrow.parquet as pq

    files = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    if not files:
        raise Stopped("read", "the dataset has no meta/episodes/**/*.parquet")
    schemas = {path: pq.read_schema(path).names for path in files}
    with_tasks = {path for path, names in schemas.items() if "tasks" in names}
    if with_tasks and len(with_tasks) != len(files):
        raise Stopped("read", "some meta/episodes files have a tasks column and some do not")
    episodes = []
    for path in files:
        missing = [c for c in COLUMNS if c not in schemas[path]]
        if missing:
            raise Stopped("read", f"{path.relative_to(root).as_posix()} has no column {missing}")
        columns = [*COLUMNS, "tasks"] if with_tasks else list(COLUMNS)
        episodes.extend(pq.read_table(path, columns=columns).to_pylist())
    out["episode_files"] = [p.relative_to(root).as_posix() for p in files]
    if with_tasks:
        out["task_source"] = "meta/episodes"
    else:
        out["task_source"] = "data"
        data_root = fetch_data()
        if data_root != root:
            raise Stopped("download", f"data/ landed in {data_root}, not beside meta/ in {root}")
        tasks_from_data(root, episodes)
    # The digests tune and verify recompute over the dataset LeRobot loads: one algorithm.
    out.update(dataset_digests(root, out["task_source"]))
    out["episodes"] = episodes


def main(spec):
    out = {"ok": True, "versions": versions(), "revision": None, "revision_ref": None}
    if spec["path"] is not None:
        root = Path(spec["path"])
        fetch_data = lambda: root  # noqa: E731
    else:
        try:
            sha = resolve(spec["repo_id"], spec["ref"])
        except Stopped:
            raise
        except Exception as exc:
            raise Stopped("resolve", f"{type(exc).__name__}: {exc}") from exc
        out["revision"], out["revision_ref"] = sha, spec["ref"]
        try:
            root = download(spec["repo_id"], sha, "meta/**")
        except Exception as exc:
            raise Stopped("download", f"{type(exc).__name__}: {exc}") from exc

        def fetch_data():
            try:
                return download(spec["repo_id"], sha, "data/**")
            except Exception as exc:
                raise Stopped("download", f"data/: {type(exc).__name__}: {exc}") from exc
    try:
        read(root, out, fetch_data)
    except Stopped:
        raise
    except Exception as exc:
        raise Stopped("read", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}")
    return out


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    try:
        answer = main(spec)
    except Stopped as exc:
        answer = {"ok": False, "phase": exc.phase, "reason": str(exc)}
    with open(spec["answer"], "w", encoding="utf-8") as f:
        json.dump(answer, f)
'''
)
