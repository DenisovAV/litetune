"""`vla_verify`: the arithmetic, the pairing, the verdict and the manifest, with faked stage envs.

No torch, lerobot or onnxruntime here: the fake environments write what the scripts write.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from vla_processors import write_processors

from litetune import container as containers
from litetune import vla_verify
from litetune.checks import Outcome
from litetune.events import Event, EventStream
from litetune.metrics import Z95, Difference, Proportion
from litetune.verify import EXIT_CODES, MANIFEST_SCHEMA, Status, VerifyRequest, _gate, _Run
from litetune.vla_dataset import DATASET_CHECK_SOURCE, DIGEST_SOURCE, read_split
from litetune.vla_verify import (
    CLOSED_LOOP_SCRIPT,
    EPISODES_PER_TASK,
    LIBERO_SUITES,
    OFFLINE_SCRIPT,
    PROTOCOL_EPISODES,
    REFUSED_EXIT,
    SEED_SOURCE,
    TASKS_PER_SUITE,
    CameraNamesError,
    VlaVerifyRequest,
    camera_rename_map,
    episode_interval,
    floor_reason,
    gate,
    is_libero,
    libero_tasks,
    offline_summary,
    pair_episodes,
    protocol_problem,
    run_vla_verify,
    served_problem,
    summarise,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

Handler = Callable[[dict[str, Any]], tuple[int, dict[str, Any] | None]]

SEED = 7
EGL = {
    "variables": {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "MUJOCO_EGL_DEVICE_ID": "1"},
    "probe": {"egl": {"usable_devices": [False, True], "error": None}},
}


class FakeEnv:
    """A stage environment that runs nothing: `handler` returns what the script would write."""

    def __init__(
        self,
        name: str,
        handler: Handler,
        ready: bool = True,
        refusal: str | None = None,
        stderr: str = "",
    ) -> None:
        self.name = name
        # What the script's runtime writes on stderr, a GPU adapter line among it.
        self._stderr = stderr
        self._handler = handler
        self._ready = ready
        self._refusal = refusal
        self.specs: list[dict[str, Any]] = []
        self.scripts: list[str] = []
        self.provisioned = 0

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def unready_detail(self) -> str:
        return "is not provisioned at /nowhere"

    def refusal(self) -> str | None:
        return self._refusal

    def provision(self, events: Any = None, force: bool = False) -> Path:
        self.provisioned += 1
        return Path("/nowhere")

    def run(
        self, args: list[str], timeout: int = 0, env: Mapping[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        assert args[0] == "python"
        self.scripts.append(Path(args[1]).read_text(encoding="utf-8"))
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.specs.append(spec)
        code, report = self._handler(spec)
        if report is not None:
            Path(spec["report"]).write_text(json.dumps(report), encoding="utf-8")
        said = self._stderr + ("" if code == 0 else "boom")
        return subprocess.CompletedProcess(args, code, "", said)


def sample(
    episode: int,
    frame: int,
    *,
    norm: list[float],
    raw: list[float],
    steps: int = 2,
    gt_steps: int = 2,
    ref_gt: list[float] | None = None,
    cand_gt: list[float] | None = None,
) -> dict[str, Any]:
    """A sample whose every step has |Δ| equal to `norm` / `raw` per dimension."""
    return {
        "episode": episode,
        "frame": frame,
        "steps": steps,
        "norm_sum": [x * steps for x in norm],
        "norm_max": list(norm),
        "raw_sum": [x * steps for x in raw],
        "raw_max": list(raw),
        "gt_steps": gt_steps,
        "reference_gt_sum": ref_gt if ref_gt is not None else [0.0] * len(norm),
        "candidate_gt_sum": cand_gt if cand_gt is not None else [0.0] * len(norm),
    }


def offline_report(**overrides: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "versions": {"lerobot": "0.7.0", "torch": "2.15.0"},
        "device": "cpu",
        "dtype": "float32",
        "threads": 4,
        "metadata_root": "/cache/lerobot/libero",
        "width": 48,
        "max_length": 48,
        "chunk_size": 2,
        "num_steps": 10,
        "action_dim": 2,
        "action_names": ["x", "grip"],
        "camera_inputs": ["image0", "image1"],
        "tokens": {"pick the bowl": 9},
        "rows": 2,
        "skipped": 0,
        "onnx_calls": 2,
        "samples": [
            sample(2, 0, norm=[0.1, 0.2], raw=[1.0, 2.0]),
            sample(3, 0, norm=[0.3, 0.4], raw=[3.0, 4.0]),
        ],
        "nonfinite": {"reference": [], "candidate": []},
        "seconds": 1.0,
    }
    report.update(overrides)
    return report


def suite_rows(suite: str, tasks: int, tokens: int = 12, first: str | None = None) -> list[dict]:
    return [
        {
            "task_id": i,
            "language": first if (first is not None and i == 0) else f"{suite} task {i}",
            "tokens": tokens,
        }
        for i in range(tasks)
    ]


# lerobot 0.7.0's TASK_SUITE_MAX_STEPS (sim/integrations/libero.py:134-140).
STEP_LIMITS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


PROCESSOR_COMMIT = "5f2b0c1d" * 5
TOKENIZER_COMMIT = "35e4f464" * 5
TOKENIZER_FINGERPRINT = "ab" * 32


def listing(
    tokens: int = 12,
    languages: Mapping[str, str] | None = None,
    tasks: int = TASKS_PER_SUITE,
    cuda: bool = False,
) -> dict[str, Any]:
    """What the listing run writes: the four suites, `tasks` tasks each (the protocol's ten)."""
    names = languages or {}
    return {
        "mode": "tasks",
        "render": EGL,
        "gl": {"gl_vendor": "NVIDIA Corporation", "gl_renderer": "NVIDIA Tesla T4/PCIe/SSE2"},
        "threads_per_child": 3,
        "libero_config": "/tmp/x/config.yaml",
        "libero_assets_sha256": "a" * 64,
        "cuda_available": cuda,
        "torch_cuda_build": "12.8",
        "step_limits": dict(STEP_LIMITS),
        "suites": {
            suite: suite_rows(suite, tasks, tokens, names.get(suite)) for suite in LIBERO_SUITES
        },
        "width": 48,
        "max_length": 48,
        "versions": {},
    }


def protocol_keys(tasks: int = TASKS_PER_SUITE) -> list[tuple[str, int, int]]:
    return [
        (s, t, i) for s in LIBERO_SUITES for t in range(tasks) for i in range(EPISODES_PER_TASK)
    ]


def episodes(successes: Mapping[tuple[str, int, int], bool], seed: int = SEED) -> list[dict]:
    return [
        {"suite": s, "task_id": t, "episode_index": i, "seed": seed + i, "success": ok}
        for (s, t, i), ok in successes.items()
    ]


def start_line(
    side: str = "reference",
    device: str = "cpu",
    renderer: str | None = "NVIDIA Tesla T4/PCIe/SSE2",
    unread: str | None = None,
) -> dict[str, Any]:
    """The side_start line a rollouts parent writes first."""
    return {
        "side": side,
        "event": "side_start",
        "device": device,
        "cuda_available": device == "cuda",
        "torch_cuda_build": "12.8",
        "gpu_name": "Tesla T4" if device == "cuda" else None,
        "render": {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "MUJOCO_EGL_DEVICE_ID": "1"},
        "threads_per_child": 4,
        "children": 4,
        "gl_vendor": None if renderer is None else "vendor",
        "gl_renderer": renderer,
        "gl_unread": unread,
    }


def sim_handler(
    reference: list[dict],
    candidate: list[dict],
    *,
    refuse: str | None = None,
    tasks: dict[str, Any] | None = None,
    calls: int = 120,
    render: dict[str, Any] | None = None,
    device: str | None = None,
    starts: Mapping[str, dict[str, Any] | None] | None = None,
) -> Handler:
    """The listing and both rollouts sides. Each side writes its side_start line first
    (`starts[side]`, or `start_line(side, device)`; None writes none). A side runs where the
    host told it to (`reference_device`, `candidate_device`) unless `device` says otherwise."""

    def handler(spec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if spec["mode"] == "tasks":
            report = tasks if tasks is not None else listing()
            if spec.get("groot_processor_model") and "groot_processor" not in report:
                # A GR00T listing resolves its processor model's commit (`list_tasks`).
                pinned = {"model": spec["groot_processor_model"], "revision": PROCESSOR_COMMIT}
                report = {**report, "groot_processor": pinned}
            if spec.get("pi05_tokenizer_model") and "pi05_tokenizer" not in report:
                # A π0.5 listing resolves its tokenizer's commit (`list_tasks`).
                pinned = {
                    "source": "hub",
                    "model": spec["pi05_tokenizer_model"],
                    "requested": None,
                    "revision": TOKENIZER_COMMIT,
                    "fingerprint": TOKENIZER_FINGERPRINT,
                }
                report = {**report, "pi05_tokenizer": pinned}
            return 0, report
        told = spec.get("reference_device" if spec["side"] == "reference" else "candidate_device")
        ran = device or told or "cpu"
        start = (starts or {}).get(spec["side"], start_line(spec["side"], ran))
        if start is not None and spec.get("progress_out"):
            with open(spec["progress_out"], "a", encoding="utf-8") as handle:
                handle.write(json.dumps(start) + "\n")
        if refuse == spec["side"]:
            return REFUSED_EXIT, {"error": "too long", "refusal": {"kind": "width", "tokens": 60}}
        candidate_side = spec["side"] == "candidate"
        eps = candidate if candidate_side else reference
        return 0, {
            "mode": "rollouts",
            "side": spec["side"],
            "device": ran,
            "render": render or spec["render"],
            "onnx_calls": calls if candidate_side else None,
            "noise_draws": 3 * len(eps),
            "episodes": eps,
            "versions": {},
            "assignment": {"child-0": [[suite, None] for suite in spec["suites"]]},
            "cpu_count": 16,
            "libero_config": str(Path(spec["libero_config_dir"]) / "config.yaml"),
        }

    return handler


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def make_tree(
    tmp_path: Path,
    *,
    repo_id: str | None = "lerobot/libero",
    features: dict | None = None,
    camera_keys: list[str] | None = None,
    task_source_sha256: str | None = None,
    input_features: dict | None = None,
) -> tuple[Path, Path, Path]:
    """A split, a tune output and a convert folder tied to each other, as the contract has them.

    A `task_source_sha256` makes the split one whose tasks were read from data/. The policy's
    config declares `input_features`, by default the cameras as `lerobot/smolvla_libero` does."""
    split = _write_json(
        tmp_path / "D" / "split.json",
        {
            "kind": "lerobot-episodes",
            "schema": 1,
            "dataset": {
                "repo_id": repo_id,
                "path": None if repo_id else str(tmp_path / "local-ds"),
                "revision": "0123abcd" if repo_id else None,
                "features": features or {},
                "info_sha256": "f" * 64,
                "episodes_meta_sha256": "e" * 64,
                "task_source": "data" if task_source_sha256 else "meta/episodes",
                "task_source_sha256": task_source_sha256,
            },
            "seed": SEED,
            "train_episodes": [0, 1],
            "heldout_episodes": [2, 3, 4],
            "tasks": {
                "pick the bowl": {"train": [0], "heldout": [2, 4]},
                "open the drawer": {"train": [1], "heldout": [3]},
            },
            "frames": {"train": 10, "heldout": 15},
        },
    )
    tune = tmp_path / "T"
    cameras = camera_keys or ["observation.images.camera1", "observation.images.camera2"]
    if input_features is None:
        input_features = {
            **{key: {"type": "VISUAL", "shape": [3, 256, 256]} for key in cameras},
            "observation.state": {"type": "STATE", "shape": [8]},
        }
    config = _write_json(
        tune / "policy" / "config.json", {"type": "smolvla", "input_features": input_features}
    )
    weights = tune / "policy" / "model.safetensors"
    weights.write_bytes(b"policy weights")
    processors = write_processors(tune / "policy")
    record = _write_json(
        tune / "litetune.json",
        {"direction": "vla", "split": {"path": str(split), "sha256": _sha(split)}},
    )
    folder = tmp_path / "C" / "fp32"
    folder.mkdir(parents=True)
    (folder / "model.onnx").write_bytes(b"onnx-bytes")
    (folder / "model.onnx.data").write_bytes(b"weights")
    for name in processors:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes((tune / "policy" / name).read_bytes())
    files = {
        name: {"bytes": (folder / name).stat().st_size, "sha256": _sha(folder / name)}
        for name in ("model.onnx", "model.onnx.data", *processors)
    }
    _write_json(
        folder / "convert.json",
        {
            "direction": "vla",
            "policy": "smolvla",
            "recipe": "fp32",
            "interface": {
                "lang_width": 48,
                "camera_keys": camera_keys
                or ["observation.images.camera1", "observation.images.camera2"],
            },
            "source": {
                "model": "T",
                "litetune_json_sha256": _sha(record),
                "policy_config_sha256": _sha(config),
                "policy_weights_sha256": _sha(weights),
            },
            "files": files,
        },
    )
    return folder, tune, split


def request(
    tree: tuple[Path, Path, Path],
    offline: FakeEnv,
    sim: FakeEnv | None = None,
    **overrides: Any,
) -> VlaVerifyRequest:
    folder, tune, split = tree
    fields: dict[str, Any] = {
        "model": folder,
        "reference": tune,
        "data": split,
        "offline_env": offline,
        "sim_env": sim or FakeEnv("vla-sim", sim_handler(*_closed_loop(0))),
        "platform": "linux",
    }
    fields.update(overrides)
    return VlaVerifyRequest(**fields)


def ok_offline(report: dict[str, Any] | None = None) -> FakeEnv:
    return FakeEnv("vla", lambda spec: (0, report or offline_report()))


def outcomes(manifest: dict[str, Any]) -> dict[str, str]:
    return {c["name"]: c["outcome"] for c in manifest["checks"]}


def _closed_loop(drop: int, ref_failures: int = 0) -> tuple[list[dict], list[dict]]:
    """The protocol's 400 keys: the reference fails `ref_failures`, the candidate `drop` more."""
    keys = protocol_keys()
    ref = {k: i >= ref_failures for i, k in enumerate(keys)}
    cand = {k: i >= ref_failures + drop for i, k in enumerate(keys)}
    return episodes(ref), episodes(cand)


SUITE_KEYS = [
    (s, t, i) for s in ("libero_spatial", "libero_object") for t in (0, 1) for i in (0, 1)
]


# ---------------------------------------------------------------------------
# Interval arithmetic
# ---------------------------------------------------------------------------


def test_episode_interval_is_mean_plus_minus_z95_sample_sd_over_root_n() -> None:
    got = episode_interval([1.0, 2.0, 3.0, 6.0])
    mean = 3.0
    sd = math.sqrt(((1 - 3) ** 2 + (2 - 3) ** 2 + 0 + (6 - 3) ** 2) / 3)
    assert got["mean"] == pytest.approx(mean)
    assert got["n_episodes"] == 4
    assert got["ci95"] == pytest.approx(Z95 * sd / 2)
    assert got["low"] == pytest.approx(mean - Z95 * sd / 2)
    assert got["high"] == pytest.approx(mean + Z95 * sd / 2)


def test_one_episode_has_no_interval_rather_than_a_zero_width_one() -> None:
    got = episode_interval([0.5])
    assert got["mean"] == 0.5
    assert got["ci95"] is None
    assert "one episode" in got["detail"]


def test_no_episodes_is_an_error_not_a_zero() -> None:
    with pytest.raises(ValueError, match="no episodes"):
        episode_interval([])


def test_offline_summary_per_dimension_overall_and_per_episode() -> None:
    report = offline_report(
        samples=[
            # episode 2: two samples, episode 3: one
            sample(2, 0, norm=[0.1, 0.3], raw=[1.0, 3.0]),
            sample(2, 2, norm=[0.5, 0.1], raw=[5.0, 1.0], steps=2, gt_steps=1,
                   ref_gt=[2.0, 4.0], cand_gt=[3.0, 5.0]),
            sample(3, 0, norm=[0.2, 0.2], raw=[2.0, 2.0], steps=4, gt_steps=0),
        ]
    )  # fmt: skip
    got = offline_summary(report)
    assert got["samples"] == 3
    assert got["episodes"] == 2
    assert got["chunk_steps"] == 8
    x, grip = got["per_dim"]
    assert x["name"] == "x" and grip["name"] == "grip"
    # dim 0: (0.1·2 + 0.5·2 + 0.2·4) / 8
    assert x["normalized"]["mean_abs"] == pytest.approx(2.0 / 8)
    assert x["normalized"]["max_abs"] == pytest.approx(0.5)
    assert grip["raw"]["mean_abs"] == pytest.approx((6.0 + 2.0 + 8.0) / 8)
    assert grip["raw"]["max_abs"] == pytest.approx(3.0)
    # ground truth: only the steps the dataset did not pad, 2 + 1 + 0
    assert x["ground_truth_mae_raw"] == {"reference": pytest.approx(2 / 3), "candidate": 1.0}
    overall = got["normalized"]
    assert overall["mean_abs"] == pytest.approx((0.8 + 1.2 + 1.6) / 16)
    assert overall["max_abs"] == pytest.approx(0.5)
    # per episode: ep2 = (0.8 + 1.2) / (4·2), ep3 = 1.6 / (4·2)
    e2, e3 = 2.0 / 8, 1.6 / 8
    interval = overall["per_episode"]
    assert interval["n_episodes"] == 2
    assert interval["mean"] == pytest.approx((e2 + e3) / 2)
    sd = math.sqrt(((e2 - e3) ** 2) / 2)
    assert interval["ci95"] == pytest.approx(Z95 * sd / math.sqrt(2))
    # episode 3 had no unpadded step, so only episode 2 has a ground-truth mean
    truth = got["ground_truth_mae_raw"]["candidate"]
    assert truth["mean_abs"] == pytest.approx((3.0 + 5.0) / (3 * 2))
    assert truth["per_episode"]["n_episodes"] == 1


@pytest.mark.parametrize(
    "broken",
    [
        {"samples": []},
        {"action_dim": 0},
        {"samples": [sample(2, 0, norm=[0.1], raw=[1.0, 2.0])]},
        {"samples": [sample(2, 0, norm=[float("nan"), 0.1], raw=[1.0, 2.0])]},
        {"samples": [sample(2, 0, norm=[0.1, 0.1], raw=[1.0, 2.0], steps=0)]},
        {"samples": ["not an object"]},
    ],
)
def test_a_malformed_offline_report_is_refused(broken: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        offline_summary(offline_report(**broken))


@pytest.mark.parametrize(
    ("counts", "needle"),
    [
        ({}, None),
        ({"onnx_calls": 1}, "served 1 of 2"),
        ({"onnx_calls": 0}, "served 0 of 2"),
        ({"rows": 3, "onnx_calls": 3}, "2 measured and 0 skipped samples, of 3"),
        ({"rows": None}, "does not count"),
    ],
)
def test_the_export_must_have_served_every_offline_sample(
    counts: dict[str, Any], needle: str | None
) -> None:
    got = served_problem(offline_report(**counts))
    assert (got is None) if needle is None else (needle in (got or ""))


# ---------------------------------------------------------------------------
# Pairing and the protocol
# ---------------------------------------------------------------------------


def test_pairing_is_by_key_not_by_position() -> None:
    ref = {k: k[2] == 0 for k in SUITE_KEYS}
    cand = {k: k[1] == 0 for k in SUITE_KEYS}
    shuffled = episodes(cand, seed=0)
    random.Random(3).shuffle(shuffled)
    keys, r, c = pair_episodes({"episodes": episodes(ref, seed=0)}, {"episodes": shuffled})
    assert keys == sorted((s, t, i, i) for s, t, i in SUITE_KEYS)
    assert r == [ref[k[:3]] for k in keys]
    assert c == [cand[k[:3]] for k in keys]


def test_pairing_refuses_episodes_only_one_side_ran() -> None:
    ref = {k: True for k in SUITE_KEYS}
    cand = {k: True for k in SUITE_KEYS[:-1]}
    with pytest.raises(ValueError, match="1 only in the reference"):
        pair_episodes({"episodes": episodes(ref)}, {"episodes": episodes(cand)})


def test_pairing_refuses_the_same_episode_from_another_seed() -> None:
    ref = {k: True for k in SUITE_KEYS}
    with pytest.raises(ValueError, match="did not run the same episodes"):
        pair_episodes({"episodes": episodes(ref, seed=0)}, {"episodes": episodes(ref, seed=1)})


def test_pairing_refuses_an_episode_reported_twice() -> None:
    eps = episodes({k: True for k in SUITE_KEYS})
    with pytest.raises(ValueError, match="twice"):
        pair_episodes({"episodes": eps + eps[:1]}, {"episodes": eps})


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{"suite": "libero_10", "task_id": 0, "episode_index": 0, "seed": 0, "success": 1}],
        [{"suite": "libero_10", "task_id": -1, "episode_index": 0, "seed": 0, "success": True}],
        ["x"],
    ],
)
def test_pairing_refuses_a_malformed_side(bad: list[Any]) -> None:
    good = episodes({("libero_10", 0, 0): True})
    with pytest.raises(ValueError):
        pair_episodes({"episodes": good}, {"episodes": bad})


def test_the_listing_gives_the_protocol_s_episodes() -> None:
    tasks = libero_tasks(listing())
    expected = tasks.expected_episodes(SEED)
    assert len(expected) == PROTOCOL_EPISODES == 400
    assert ("libero_goal", 9, 9, SEED + 9) in expected
    full = {"episodes": episodes({k: True for k in protocol_keys()})}
    assert protocol_problem(full, "reference", expected) is None
    short = {"episodes": episodes({k: True for k in protocol_keys()[:-1]})}
    assert "399 episodes, the protocol 400: 1 missing" in (
        protocol_problem(short, "reference", expected) or ""
    )
    shifted = {"episodes": episodes({k: True for k in protocol_keys()}, seed=SEED + 1)}
    assert protocol_problem(shifted, "candidate", expected) is not None


def test_a_shortened_protocol_is_refused_even_when_both_sides_match_it() -> None:
    expected = {(s, 0, i, SEED + i) for s in LIBERO_SUITES for i in range(EPISODES_PER_TASK)}
    ran = {"episodes": episodes({k: True for k in protocol_keys(tasks=1)})}
    assert "derived 40 episodes, not 400" in (protocol_problem(ran, "reference", expected) or "")


def _suites(rows: Callable[[str], list[dict]]) -> dict[str, Any]:
    return {"suites": {s: rows(s) for s in LIBERO_SUITES}}


@pytest.mark.parametrize(
    ("broken", "needle"),
    [
        (_suites(lambda s: []), "no tasks"),
        (_suites(lambda s: suite_rows(s, 1)), "task ids [0], not 0..9"),
        (_suites(lambda s: suite_rows(s, 9)), "not 0..9"),
        (_suites(lambda s: suite_rows(s, 11)), "not 0..9"),
        (
            _suites(lambda s: [{**r, "task_id": r["task_id"] + 1} for r in suite_rows(s, 10)]),
            "not 0..9",
        ),
        ({"suites": {"libero_spatial": suite_rows("libero_spatial", 10)}}, "not ['libero_"),
        (
            {"suites": {**_suites(lambda s: suite_rows(s, 10))["suites"], "libero_90": []}},
            "not ['libero_",
        ),
        ({"width": 0}, "zero width"),
    ],
)
def test_a_listing_that_is_not_the_protocol_is_refused(broken: dict[str, Any], needle: str) -> None:
    with pytest.raises(ValueError, match=re.escape(needle)):
        libero_tasks({**listing(), **broken})


def test_too_long_is_against_the_narrower_of_width_and_max_length() -> None:
    report = listing(tokens=40)
    every = len(LIBERO_SUITES) * TASKS_PER_SUITE
    assert libero_tasks(report).too_long() == {}
    assert len(libero_tasks({**report, "max_length": 39}).too_long()) == every
    assert len(libero_tasks({**report, "width": 39}).too_long()) == every


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------


def _difference(value: float, ci95: float) -> Difference:
    return Difference(value=value, ci95=ci95, n_a=400, n_b=400, detail="", method="paired")


@pytest.mark.parametrize(
    ("value", "ci95", "threshold", "status"),
    [
        (0.10, 0.03, 0.05, Status.FAILED_GATE),  # 0.07..0.13, entirely above
        (0.08, 0.03, 0.05, Status.INCONCLUSIVE),  # 0.05..0.11: low == threshold is not above
        (0.02, 0.03, 0.05, Status.PASSED),  # high == threshold passes
        (0.03, 0.03, 0.05, Status.INCONCLUSIVE),  # 0.00..0.06 straddles
        (-0.04, 0.02, 0.0, Status.PASSED),  # the candidate did better
        (0.0, 0.0, 0.0, Status.PASSED),
    ],
)
def test_gate_reads_the_interval_against_the_threshold(
    value: float, ci95: float, threshold: float, status: Status
) -> None:
    got, check, entry = gate(_difference(value, ci95), threshold)
    assert got is status
    assert check is not None
    assert entry["outcome"] == check.outcome.value
    assert entry["threshold"] == threshold and entry["value"] == value


def test_gate_without_a_threshold_passes_a_measured_drop_and_says_no_bar_was_applied() -> None:
    got, check, entry = gate(_difference(0.3, 0.01), None)
    assert got is Status.PASSED
    assert check is None
    assert entry["outcome"] == Outcome.UNCHECKED.value
    assert "not that the drop met a bar" in entry["detail"]


@pytest.mark.parametrize("threshold", [None, 0.0, 0.01, 0.05, 0.2])
def test_gate_agrees_with_verify_gate_everywhere(threshold: float | None, tmp_path: Path) -> None:
    """The rule is verify._gate's; this holds the two to the same verdict on a grid."""
    for value in (-0.1, -0.02, 0.0, 0.01, 0.03, 0.05, 0.08, 0.2):
        for ci95 in (0.0, 0.01, 0.03, 0.05, 0.15):
            cost = _difference(value, ci95)
            verify_request = VerifyRequest(
                model=tmp_path / "m", reference="r", data=tmp_path / "d",
                max_conversion_cost=threshold,
            )  # fmt: skip
            run = _Run(request=verify_request, events=EventStream(echo_json=False))
            expected = _gate(run, verify_request, cost)
            assert gate(cost, threshold)[0] is expected, (value, ci95, threshold)


# Four of 100 rows lost and none won: 0.04 within [+0.0015, +0.0984], and its mirror. The
# interval is not symmetric, so value ± ci95 (ci95 the larger side, 0.0584) reads another
# verdict on each: these are the cases where a gate reading it would be wrong.
_LOST_FOUR = ([True] * 100, [False] * 4 + [True] * 96)


@pytest.mark.parametrize(
    ("mirror", "threshold", "status"),
    [
        (False, 0.0, Status.FAILED_GATE),  # lower +0.0015 is above 0; value - ci95 is not
        (True, 0.01, Status.PASSED),  # upper -0.0015 is within 0.01; value + ci95 is not
        (True, 0.0, Status.PASSED),
    ],
)
def test_both_gates_read_an_asymmetric_interval_by_its_ends(
    mirror: bool, threshold: float, status: Status, tmp_path: Path
) -> None:
    from litetune.metrics import paired_difference

    a, b = _LOST_FOUR
    cost = paired_difference(b, a) if mirror else paired_difference(a, b)
    assert cost.value - cost.ci95 < cost.lower or cost.upper < cost.value + cost.ci95
    got, check, _ = gate(cost, threshold)
    assert got is status and check is not None
    shown = f"{cost.lower:+.4f}..{cost.upper:+.4f}"
    assert shown in check.detail and "±" not in check.detail
    verify_request = VerifyRequest(
        model=tmp_path / "m", reference="r", data=tmp_path / "d", max_conversion_cost=threshold
    )
    run = _Run(request=verify_request, events=EventStream(echo_json=False))
    assert _gate(run, verify_request, cost) is status
    (entry,) = run.manifest["gates"]
    assert shown in entry["detail"] and "±" not in entry["detail"]


@pytest.mark.parametrize(
    ("successes", "floored"), [(0, True), (20, True), (21, False), (400, False)]
)
def test_a_reference_at_the_floor_has_no_cost_to_measure(successes: int, floored: bool) -> None:
    # NEAR_ZERO is 0.05: 20/400 is on it, 21/400 above.
    assert (floor_reason(Proportion.of(successes, 400)) is not None) is floored


# ---------------------------------------------------------------------------
# LIBERO detection and cameras
# ---------------------------------------------------------------------------

LIBERO_FEATURES = {
    "observation.state": {"shape": [8]},
    "action": {"shape": [7]},
    "observation.images.image": {"shape": [256, 256, 3]},
    "observation.images.image2": {"shape": [256, 256, 3]},
}


@pytest.mark.parametrize(
    ("repo_id", "features", "expected"),
    [
        ("lerobot/libero", {}, "repo"),
        ("HuggingFaceVLA/libero", {}, "repo"),
        (None, LIBERO_FEATURES, "features"),
        ("someone/so100", {**LIBERO_FEATURES, "action": {"shape": [6]}}, None),
        (None, {k: v for k, v in LIBERO_FEATURES.items() if not k.endswith("image2")}, None),
        ("someone/so100", {}, None),
    ],
)
def test_libero_is_recognised_by_repo_or_by_features(
    tmp_path: Path, repo_id: str | None, features: dict, expected: str | None
) -> None:
    _, _, split = make_tree(tmp_path, repo_id=repo_id, features=features)
    got, why = is_libero(read_split(split))
    assert got == expected
    assert why


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (
            ["observation.images.camera1", "observation.images.camera2"],
            {
                "observation.images.image": "observation.images.camera1",
                "observation.images.image2": "observation.images.camera2",
            },
        ),
        (
            ["observation.images.camera2", "observation.images.camera1"],
            {
                "observation.images.image": "observation.images.camera1",
                "observation.images.image2": "observation.images.camera2",
            },
        ),
        (["observation.images.image", "observation.images.image2"], {}),
        (["observation.images.image2", "observation.images.image"], {}),
        # IPEC-COMMUNITY's names, in the order a policy tuned on that data lists them and in the
        # other: the agent view is `image` and the wrist `wrist_image` either way.
        (
            ["observation.images.wrist_image", "observation.images.image"],
            {"observation.images.image2": "observation.images.wrist_image"},
        ),
        (
            ["observation.images.image", "observation.images.wrist_image"],
            {"observation.images.image2": "observation.images.wrist_image"},
        ),
        (
            ["observation.images.wrist_image"],
            {"observation.images.image2": "observation.images.wrist_image"},
        ),
    ],
)
def test_the_rename_map_puts_libero_s_cameras_on_the_policy_s_by_name(
    keys: list[str], expected: dict[str, str]
) -> None:
    assert camera_rename_map(keys) == expected


@pytest.mark.parametrize("keys", [None, [], ["a", "b", "c"]])
def test_a_policy_libero_cannot_feed_has_no_rename_map(keys: Any) -> None:
    with pytest.raises(ValueError):
        camera_rename_map(keys)


@pytest.mark.parametrize(
    "keys",
    [
        ["observation.images.top"],
        ["observation.images.top", "observation.images.wrist"],
        ["observation.images.image", "observation.images.top"],
        # Two keys LIBERO's one camera would feed.
        ["observation.images.image2", "observation.images.wrist_image"],
        ["observation.images.image", "observation.images.camera1"],
    ],
)
def test_camera_names_that_do_not_say_which_is_which_are_refused_not_taken_in_order(
    keys: list[str],
) -> None:
    with pytest.raises(CameraNamesError):
        camera_rename_map(keys)


@pytest.mark.parametrize(
    "keys",
    [
        ["observation.images.wrist_image", "observation.images.image"],
        ["observation.images.image", "observation.images.wrist_image"],
    ],
)
def test_an_ipec_named_policy_is_fed_the_agent_view_and_the_wrist_by_name(
    tmp_path: Path, keys: list[str]
) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    result = run_vla_verify(request(make_tree(tmp_path, camera_keys=keys), ok_offline(), sim))
    assert result.status is Status.PASSED, result.manifest["closed_loop"]
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert rollouts and all(
        s["rename_map"] == {"observation.images.image2": "observation.images.wrist_image"}
        for s in rollouts
    )


def test_a_policy_whose_cameras_cannot_be_matched_by_name_is_could_not_check(
    tmp_path: Path,
) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    tree = make_tree(tmp_path, camera_keys=["observation.images.top", "observation.images.wrist"])
    result = run_vla_verify(request(tree, ok_offline(), sim))
    assert result.status is Status.FAILED_HARNESS
    assert result.manifest["closed_loop"]["status"] == "could_not_check"
    assert "observation.images.top" in result.manifest["closed_loop"]["reason"]
    assert outcomes(result.manifest)[vla_verify.CAMERA_CHECK] == "could_not_check"
    assert result.manifest["gates"][0]["outcome"] == "could_not_check"
    assert any("observation.images.top" in t for t in result.manifest["limitations"])
    assert sim.specs == []


# ---------------------------------------------------------------------------
# The run, end to end with fake environments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("drop", "threshold", "status"),
    # Over 400 paired episodes, all discordant one way: drop d is d/400 ± 1.96·√d/400.
    [(0, 0.05, Status.PASSED), (60, 0.05, Status.FAILED_GATE), (20, 0.05, Status.INCONCLUSIVE)],
)
def test_the_closed_loop_decides_the_verdict(
    tmp_path: Path, drop: int, threshold: float, status: Status
) -> None:
    ref, cand = _closed_loop(drop)
    sim = FakeEnv("vla-sim", sim_handler(ref, cand))
    events: list[Event] = []
    stream = EventStream(echo_json=False)
    stream.subscribe(events.append)
    result = run_vla_verify(
        request(make_tree(tmp_path), ok_offline(), sim, max_conversion_cost=threshold), stream
    )
    assert result.status is status
    assert result.exit_code == EXIT_CODES[status]
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "measured"
    assert closed["success_drop"]["value"] == pytest.approx(drop / 400)
    assert closed["success_drop"]["discordant"] == drop
    assert closed["success"]["reference"]["value"] == 1.0
    assert len(closed["per_episode"]) == 400
    gate_outcome = {
        Status.PASSED: "passed",
        Status.FAILED_GATE: "failed",
        Status.INCONCLUSIVE: "could_not_check",
    }
    assert result.manifest["gates"][0]["outcome"] == gate_outcome[status]
    metric = [e for e in events if e.kind == "metric" and e.data.get("name") == "conversion_cost"]
    assert len(metric) == 1
    assert metric[0].data["value"] == pytest.approx(drop / 400)
    # d/400 > 1.96·√d/400 exactly when d > 3.84
    assert metric[0].data["resolved"] is (drop >= 4)
    drop_entry = closed["success_drop"]
    assert (metric[0].data["low"], metric[0].data["high"]) == (
        pytest.approx(drop_entry["low"], abs=1e-6),
        pytest.approx(drop_entry["high"], abs=1e-6),
    )


def test_manifest_shape(tmp_path: Path) -> None:
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline()))
    m = result.manifest
    assert m["schema"] == MANIFEST_SCHEMA
    assert m["status"] == "passed"
    assert m["scorer"]["name"] == "action"
    assert {"tool_version", "model", "reference", "data", "checks", "offline", "closed_loop",
            "gates", "versions", "limitations"} <= m.keys()  # fmt: skip
    assert m["model"]["recipe"] == "fp32"
    assert m["data"]["seed"] == SEED and m["data"]["revision"] == "0123abcd"
    assert m["data"]["digests"] == {
        "info_sha256": "f" * 64,
        "episodes_meta_sha256": "e" * 64,
        "task_source": "meta/episodes",
        "task_source_sha256": None,
    }
    assert outcomes(m)[vla_verify.DATASET_CHECK] == "passed"
    assert m["offline"]["status"] == "measured"
    assert m["offline"]["per_dim"][1]["name"] == "grip"
    assert m["versions"]["offline"]["lerobot"] == "0.7.0"
    protocol = m["closed_loop"]["protocol"]
    assert protocol["seed_source"] == SEED_SOURCE
    whole = [[suite, None] for suite in LIBERO_SUITES]
    assert m["closed_loop"]["assignment"] == {
        "reference": {"child-0": whole},
        "candidate": {"child-0": whole},
    }
    assert m["closed_loop"]["cpu_count"] == {"reference": 16, "candidate": 16}
    assert protocol["render_backend"] == EGL["variables"]
    assert protocol["rename_map"]["observation.images.image"] == "observation.images.camera1"
    assert any("not held-out episodes" in t for t in m["limitations"])
    assert any("start state, not on the trajectory" in t for t in m["limitations"])
    assert all(c["outcome"] == "passed" for c in m["checks"])
    json.dumps(m)  # the manifest is JSON as it stands


def test_scripts_receive_the_split_s_episodes_tasks_revision_and_seed(tmp_path: Path) -> None:
    offline = ok_offline()
    ref, cand = _closed_loop(0)
    sim = FakeEnv("vla-sim", sim_handler(ref, cand))
    run_vla_verify(request(make_tree(tmp_path), offline, sim, limit=2, threads=3))
    (spec,) = offline.specs
    assert spec["episodes"] == [2, 3]
    assert spec["tasks"] == ["open the drawer", "pick the bowl"]
    assert spec["dataset"] == {
        "repo_id": "lerobot/libero",
        "root": None,
        "revision": "0123abcd",
        "info_sha256": "f" * 64,
        "episodes_meta_sha256": "e" * 64,
        "task_source": "meta/episodes",
        "task_source_sha256": None,
    }
    assert spec["seed"] == SEED and spec["threads"] == 3
    assert spec["onnx"].endswith("model.onnx") and spec["policy"].endswith("policy")
    assert offline.scripts == [OFFLINE_SCRIPT]
    assert [s["mode"] for s in sim.specs] == ["tasks", "rollouts", "rollouts"]
    assert [s.get("side") for s in sim.specs] == [None, "reference", "candidate"]
    for s in sim.specs:
        assert s["suites"] == list(LIBERO_SUITES)
    for s in sim.specs[1:]:
        assert s["episodes_per_task"] == EPISODES_PER_TASK == 10
        assert s["seed"] == SEED
        assert s["render"] == EGL  # the listing's choice, on both sides
        assert s["rename_map"] == {
            "observation.images.image": "observation.images.camera1",
            "observation.images.image2": "observation.images.camera2",
        }
    assert sim.scripts == [CLOSED_LOOP_SCRIPT] * 3


def test_not_linux_is_not_run_and_never_passed(tmp_path: Path) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    result = run_vla_verify(
        request(make_tree(tmp_path), ok_offline(), sim, platform="darwin", max_conversion_cost=0.5)
    )
    assert result.status is Status.UNMEASURED
    assert result.exit_code == 3
    assert result.manifest["closed_loop"]["status"] == "not_run"
    assert "Linux only" in result.manifest["closed_loop"]["reason"]
    assert "darwin" in result.manifest["closed_loop"]["reason"]
    assert result.manifest["offline"]["status"] == "measured"
    assert sim.specs == [] and sim.provisioned == 0
    assert result.manifest["gates"][0]["outcome"] == "could_not_check"


def test_a_sim_env_this_host_cannot_build_is_not_run(tmp_path: Path) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)), refusal="is built on Linux x86-64 only")
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.UNMEASURED
    assert result.manifest["closed_loop"]["status"] == "not_run"
    assert "Linux x86-64 only" in result.manifest["closed_loop"]["reason"]
    assert sim.provisioned == 0 and sim.specs == []


def test_a_dataset_that_is_not_libero_is_not_applicable(tmp_path: Path) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    tree = make_tree(tmp_path, repo_id="someone/so100")
    result = run_vla_verify(request(tree, ok_offline(), sim))
    assert result.status is Status.UNMEASURED
    assert result.manifest["closed_loop"]["status"] == "not_applicable"
    assert "someone/so100" in result.manifest["closed_loop"]["reason"]
    assert sim.specs == []


def test_libero_shapes_with_foreign_tasks_are_not_applicable(tmp_path: Path) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    tree = make_tree(tmp_path, repo_id=None, features=LIBERO_FEATURES)
    result = run_vla_verify(request(tree, ok_offline(), sim))
    assert result.status is Status.UNMEASURED
    assert result.manifest["closed_loop"]["status"] == "not_applicable"
    assert "are not LIBERO's" in result.manifest["closed_loop"]["reason"]
    assert [s["mode"] for s in sim.specs] == ["tasks"]


def test_libero_shapes_with_libero_s_tasks_are_measured(tmp_path: Path) -> None:
    names = {"libero_spatial": "pick the bowl", "libero_object": "open the drawer"}
    # A local dataset is measured on the suites its tasks come from, not all four.
    ref, cand = ([e for e in side if e["suite"] in names] for side in _closed_loop(0))
    sim = FakeEnv("vla-sim", sim_handler(ref, cand, tasks=listing(languages=names)))
    tree = make_tree(tmp_path, repo_id=None, features=LIBERO_FEATURES)
    result = run_vla_verify(request(tree, ok_offline(), sim))
    assert result.status is Status.PASSED
    assert result.manifest["closed_loop"]["status"] == "measured"
    assert result.manifest["closed_loop"]["protocol"]["suites"] == list(names)
    rollouts = [spec for spec in sim.specs if spec["mode"] == "rollouts"]
    assert rollouts and all(spec["suites"] == list(names) for spec in rollouts)


def test_a_policy_with_more_cameras_than_libero_is_not_applicable(tmp_path: Path) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    tree = make_tree(tmp_path, camera_keys=["a", "b", "c"])
    result = run_vla_verify(request(tree, ok_offline(), sim))
    assert result.status is Status.UNMEASURED
    assert result.manifest["closed_loop"]["status"] == "not_applicable"
    assert "3 cameras" in result.manifest["closed_loop"]["reason"]
    assert sim.specs == []


def test_an_instruction_wider_than_the_export_is_refused_offline(tmp_path: Path) -> None:
    refusal = {"kind": "width", "width": 16, "over": {"pick the bowl": 20}}
    offline = FakeEnv("vla", lambda spec: (REFUSED_EXIT, {"error": "too long", "refusal": refusal}))
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    result = run_vla_verify(request(make_tree(tmp_path), offline, sim))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.WIDTH_CHECK] == "failed"
    assert result.manifest["offline"] == {"status": "refused", "refusal": refusal}
    assert sim.specs == []


def test_metadata_that_is_not_the_split_s_is_refused(tmp_path: Path) -> None:
    refusal = {"kind": "dataset", "root": "/stale", "info_sha256": "a" * 64, "expected": "f" * 64}
    offline = FakeEnv("vla", lambda spec: (REFUSED_EXIT, {"error": "stale", "refusal": refusal}))
    result = run_vla_verify(request(make_tree(tmp_path), offline))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.DATASET_CHECK] == "failed"
    assert vla_verify.WIDTH_CHECK not in outcomes(result.manifest)


def test_a_libero_instruction_wider_than_the_export_is_refused_before_rollouts(
    tmp_path: Path,
) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0), tasks=listing(tokens=49)))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.WIDTH_CHECK] == "failed"
    assert result.manifest["closed_loop"]["refusal"]["over"]["libero_10 task 9"] == 49
    assert [s["mode"] for s in sim.specs] == ["tasks"]


def test_a_closed_loop_refusal_is_reported_as_one(tmp_path: Path) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0), refuse="candidate"))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.WIDTH_CHECK] == "failed"
    assert result.manifest["closed_loop"]["refusal"]["tokens"] == 60


def test_a_side_short_of_the_protocol_is_refused_not_paired(tmp_path: Path) -> None:
    ref, cand = _closed_loop(0)
    sim = FakeEnv("vla-sim", sim_handler(ref, cand[:-1]))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.PROTOCOL_CHECK] == "could_not_check"
    assert result.manifest["closed_loop"]["status"] == "failed"


def test_a_shortened_listing_with_matching_rollouts_is_refused(tmp_path: Path) -> None:
    """One task per suite and 40-episode rollouts on both sides agree with each other, and are
    still not the protocol."""
    keys = protocol_keys(tasks=1)
    eps = episodes({k: True for k in keys})
    sim = FakeEnv("vla-sim", sim_handler(eps, eps, tasks=listing(tasks=1)))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.PROTOCOL_CHECK] == "could_not_check"
    assert "task ids [0], not 0..9" in result.manifest["closed_loop"]["reason"]
    assert [s["mode"] for s in sim.specs] == ["tasks"]


def test_a_candidate_side_the_export_never_served_is_refused(tmp_path: Path) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0), calls=0))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.SERVED_CHECK] == "could_not_check"


def test_an_offline_candidate_the_export_did_not_serve_is_refused(tmp_path: Path) -> None:
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(offline_report(onnx_calls=1))))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.SERVED_CHECK] == "could_not_check"


def test_sides_that_rendered_differently_are_refused(tmp_path: Path) -> None:
    osmesa = {"variables": {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}}
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0), render=osmesa))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.RENDER_CHECK] == "could_not_check"


def test_a_floored_reference_is_unmeasured_not_passed(tmp_path: Path) -> None:
    ref, cand = _closed_loop(0, ref_failures=390)  # 10/400 succeed
    sim = FakeEnv("vla-sim", sim_handler(ref, cand))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.UNMEASURED
    assert "at or near zero" in result.manifest["gates"][0]["detail"]
    text = "\n".join(summarise(result.manifest))
    assert "at or near zero" in text and "near the ceiling is still gated" in text
    assert result.manifest["closed_loop"]["status"] == "measured"


def test_a_threshold_on_a_floored_reference_is_a_harness_outcome(tmp_path: Path) -> None:
    # As `verify._gate`: a threshold that cannot be applied fails the harness, not unmeasured.
    ref, cand = _closed_loop(0, ref_failures=390)
    sim = FakeEnv("vla-sim", sim_handler(ref, cand))
    result = run_vla_verify(
        request(make_tree(tmp_path), ok_offline(), sim, max_conversion_cost=0.05)
    )
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.GATE_CHECK] == "could_not_check"
    assert "threshold 0.05 could not be applied" in json.dumps(result.manifest["checks"])


@pytest.mark.parametrize(
    "threshold, status",
    [(0.0, Status.INCONCLUSIVE), (0.0094, Status.INCONCLUSIVE), (0.0096, Status.PASSED)],
)
def test_no_discordant_episode_does_not_prove_a_zero_cost(threshold, status) -> None:
    from litetune.metrics import paired_difference

    same = [True] * 330 + [False] * 70
    cost = paired_difference(same, same)
    # The shared helper's interval reaches z²/(n + z²) here (`metrics.paired_difference`).
    reach = Z95**2 / (400 + Z95**2)
    assert cost.discordant == 0 and cost.upper == pytest.approx(reach)
    got, check, entry = vla_verify.gate(cost, threshold)
    assert got is status
    assert entry["ci95"] == pytest.approx(reach, abs=1e-6)
    assert entry["ci95_rule"].startswith("Tango's score interval")


def test_with_discordant_episodes_the_gate_reads_the_paired_interval() -> None:
    from litetune.metrics import paired_difference

    a = [True] * 330 + [False] * 70
    b = [False] * 4 + [True] * 326 + [False] * 70
    cost = paired_difference(a, b)
    _, _, entry = vla_verify.gate(cost, 0.5)
    assert entry["ci95"] == pytest.approx(cost.ci95, abs=1e-6)
    assert entry["ci95_rule"].startswith("Tango's score interval")
    assert (entry["low"], entry["high"]) == (
        pytest.approx(cost.lower, abs=1e-6),
        pytest.approx(cost.upper, abs=1e-6),
    )


def test_both_sides_at_the_ceiling_are_gated_with_a_note(tmp_path: Path) -> None:
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), max_conversion_cost=0.05))
    assert result.status is Status.PASSED
    assert any("near saturation" in t for t in result.manifest["limitations"])
    text = "\n".join(summarise(result.manifest))
    assert "The drop is still gated: only a reference at the floor" in text


def test_a_cpu_candidate_on_a_cuda_host_is_compared_with_a_cpu_reference(tmp_path: Path) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0), tasks=listing(cuda=True)))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.PASSED
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert {(s["reference_device"], s["candidate_device"]) for s in rollouts} == {("cpu", "cpu")}
    closed = result.manifest["closed_loop"]
    assert {s["device"] for s in closed["devices"].values()} == {"cpu"}
    cached = json.loads(Path(closed["reference_run"]["cache_path"]).read_text("utf-8"))
    assert cached["fields"]["device"]["device"] == "cpu"
    assert not any("ran on CUDA" in t for t in result.manifest["limitations"])


def test_a_failed_script_is_could_not_check(tmp_path: Path) -> None:
    offline = FakeEnv("vla", lambda spec: (1, None))
    result = run_vla_verify(request(make_tree(tmp_path), offline))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.OFFLINE_CHECK] == "could_not_check"
    assert "exited 1" in result.manifest["offline"]["reason"]


def test_a_failed_closed_loop_side_is_could_not_check(tmp_path: Path) -> None:
    def handler(spec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        return (0, listing()) if spec["mode"] == "tasks" else (1, None)

    sim = FakeEnv("vla-sim", handler)
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.CLOSED_LOOP_CHECK] == "could_not_check"
    assert len(sim.specs) == 2  # the candidate is not run after the reference failed


def test_non_finite_candidate_actions_fail_the_smoke_tier(tmp_path: Path) -> None:
    report = offline_report(nonfinite={"reference": [], "candidate": [{"episode": 2, "frame": 0}]})
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(report)))
    assert result.status is Status.FAILED_SMOKE
    assert outcomes(result.manifest)[vla_verify.FINITE_CHECK] == "failed"


def test_non_finite_reference_actions_are_a_harness_failure(tmp_path: Path) -> None:
    report = offline_report(nonfinite={"reference": [{"episode": 2, "frame": 0}], "candidate": []})
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(report)))
    assert result.status is Status.FAILED_HARNESS


def test_an_unready_env_without_provisioning_is_could_not_check(tmp_path: Path) -> None:
    offline = FakeEnv("vla", lambda spec: (0, offline_report()), ready=False)
    result = run_vla_verify(request(make_tree(tmp_path), offline, auto_provision=False))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.ENV_CHECK] == "could_not_check"
    assert offline.provisioned == 0 and offline.specs == []


def test_flags_that_do_not_apply_are_refused_by_name(tmp_path: Path) -> None:
    offline = ok_offline()
    result = run_vla_verify(
        request(make_tree(tmp_path), offline, not_applicable=("--prompt-mode", "--backend gpu"))
    )
    assert result.status is Status.FAILED_HARNESS
    assert "--prompt-mode, --backend gpu" in result.manifest["checks"][0]["detail"]
    assert offline.specs == []


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"reference_role": "untuned_base"}, "float_twin"),
        ({"max_conversion_cost": 1.5}, "not in [0, 1)"),
        ({"threads": 0}, "--threads 0"),
    ],
)
def test_requests_that_cannot_be_measured_are_refused(
    tmp_path: Path, overrides: dict[str, Any], needle: str
) -> None:
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), **overrides))
    assert result.status is Status.FAILED_HARNESS
    assert needle in result.manifest["checks"][0]["detail"]


def test_the_policy_folder_of_a_tune_output_is_read_as_the_tune_output(tmp_path: Path) -> None:
    tree = make_tree(tmp_path)
    folder, tune, split = tree
    record = json.loads((tune / "litetune.json").read_text(encoding="utf-8"))
    record["split"]["sha256"] = "0" * 64  # only the tune output's record can refuse this
    (tune / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    convert = json.loads((folder / "convert.json").read_text(encoding="utf-8"))
    convert["source"]["litetune_json_sha256"] = _sha(tune / "litetune.json")
    (folder / "convert.json").write_text(json.dumps(convert), encoding="utf-8")
    result = run_vla_verify(request(tree, ok_offline(), reference=tune / "policy"))
    assert result.manifest["reference"]["resolved"] == str(tune)
    assert outcomes(result.manifest)[vla_verify.SPLIT_CHECK] == "failed"


def _tamper(tree: tuple[Path, Path, Path], what: str) -> None:
    folder, tune, split = tree

    def edit_convert(change: Callable[[dict[str, Any]], None]) -> None:
        convert = json.loads((folder / "convert.json").read_text(encoding="utf-8"))
        change(convert)
        (folder / "convert.json").write_text(json.dumps(convert), encoding="utf-8")

    if what == "weights":
        (folder / "model.onnx.data").write_bytes(b"other weights")
    elif what == "processor":
        (tune / "policy" / "policy_postprocessor.json").write_text(
            '{"steps": [], "name": "other"}', encoding="utf-8"
        )
    elif what == "processor-artifact-only-in-export":
        (tune / "policy" / "tokenizer" / "special" / "added_tokens.json").unlink()
    elif what == "processor-artifact-missing-in-reference":
        for path in sorted((tune / "policy" / "tokenizer").rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
    elif what == "processor-artifact-differs":
        (tune / "policy" / "tokenizer" / "tokenizer.json").write_bytes(b'{"model": "other"}')
    elif what == "split":
        record = json.loads(split.read_text(encoding="utf-8"))
        record["seed"] = 8
        split.write_text(json.dumps(record), encoding="utf-8")
    elif what == "reference":
        record = json.loads((tune / "litetune.json").read_text(encoding="utf-8"))
        record["note"] = "another checkpoint"
        (tune / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    elif what == "policy-weights":
        (tune / "policy" / "model.safetensors").write_bytes(b"other policy")
    elif what == "policy-config":
        (tune / "policy" / "config.json").write_text('{"type": "smolvla", "x": 1}', "utf-8")
    elif what == "no-weights-digest":
        edit_convert(lambda c: c["source"].pop("policy_weights_sha256"))
    elif what == "no-source":
        edit_convert(lambda c: c.pop("source"))
    elif what == "not-onnx":
        (folder / "convert.json").write_text('{"direction": "llm"}', encoding="utf-8")
    elif what == "not-policy":
        (tune / "litetune.json").unlink()
        (tune / "policy" / "config.json").write_text('{"type": "act"}', encoding="utf-8")


@pytest.mark.parametrize(
    ("what", "check"),
    [
        ("weights", vla_verify.FILES_CHECK),
        ("processor", vla_verify.PROCESSOR_CHECK),
        ("processor-artifact-only-in-export", vla_verify.PROCESSOR_CHECK),
        ("processor-artifact-missing-in-reference", vla_verify.PROCESSOR_CHECK),
        ("processor-artifact-differs", vla_verify.PROCESSOR_CHECK),
        ("split", vla_verify.SPLIT_CHECK),
        ("reference", vla_verify.TIED_CHECK),
        ("policy-weights", vla_verify.TIED_CHECK),
        ("policy-config", vla_verify.TIED_CHECK),
        ("no-weights-digest", vla_verify.TIED_CHECK),
        ("no-source", vla_verify.TIED_CHECK),
        ("not-onnx", vla_verify.MODEL_CHECK),
        ("not-policy", vla_verify.REFERENCE_CHECK),
    ],
)
def test_files_that_are_not_what_was_converted_are_refused(
    tmp_path: Path, what: str, check: str
) -> None:
    tree = make_tree(tmp_path)
    _tamper(tree, what)
    offline = ok_offline()
    result = run_vla_verify(request(tree, offline))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[check] == "failed"
    assert offline.specs == []


def test_the_processor_comparison_names_what_differs(tmp_path: Path) -> None:
    export, reference = tmp_path / "export", tmp_path / "reference"
    names = write_processors(export)
    write_processors(reference)
    assert vla_verify.processor_problem(export, reference) == (None, names)
    (reference / "tokenizer" / "special" / "added_tokens.json").unlink()
    problem, _ = vla_verify.processor_problem(export, reference)
    assert problem is not None
    assert "only beside the export ['tokenizer/special/added_tokens.json']" in problem
    (reference / "tokenizer" / "special" / "added_tokens.json").write_bytes(b"other")
    problem, _ = vla_verify.processor_problem(export, reference)
    assert problem == (
        "tokenizer/special/added_tokens.json beside the export differs from the reference's"
    )
    for path in sorted((export / "tokenizer").rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    problem, _ = vla_verify.processor_problem(export, reference)
    assert problem is not None and problem.startswith("the export's processors are incomplete")


def test_a_bare_policy_reference_is_bound_by_its_files(tmp_path: Path) -> None:
    folder, tune, split = make_tree(tmp_path)
    (tune / "litetune.json").unlink()
    result = run_vla_verify(request((folder, tune / "policy", split), ok_offline()))
    assert outcomes(result.manifest)[vla_verify.TIED_CHECK] == "passed"
    assert result.status is Status.PASSED


def test_summarise_reads_a_measured_manifest(tmp_path: Path) -> None:
    ref, cand = _closed_loop(20)  # 0.05 ± 0.0219: resolved, and straddling 0.05
    result = run_vla_verify(
        request(
            make_tree(tmp_path),
            ok_offline(),
            FakeEnv("s", sim_handler(ref, cand)),
            max_conversion_cost=0.05,
        )  # fmt: skip
    )
    text = "\n".join(summarise(result.manifest))
    assert text.startswith(f"status: {result.status.value}")
    assert "offline normalized: mean |Δ|" in text
    assert "LIBERO success, reference: 1 ±0" in text
    assert "success drop: 0.05 [+" in text
    assert "discordant; resolved)" in text
    assert "gate conversion_cost: could_not_check" in text


def test_summarise_says_when_the_drop_is_not_resolved(tmp_path: Path) -> None:
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline()))
    text = "\n".join(summarise(result.manifest))
    assert "discordant; not resolved)" in text
    assert "gate conversion_cost: could_not_check — no threshold configured" in text


@pytest.mark.parametrize(
    "manifest",
    [{}, {"offline": [], "closed_loop": "x", "checks": "y"}, {"offline": {"status": "measured"}}],
)
def test_summarise_survives_a_document_it_did_not_build(manifest: dict[str, Any]) -> None:
    assert summarise(manifest)[0].startswith("status:")


# ---------------------------------------------------------------------------
# The scripts' own helpers (no heavy imports at their module level)
# ---------------------------------------------------------------------------


def _script_namespace(source: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "vla_script_under_test"}
    exec(compile(source, "<script>", "exec"), namespace)
    return namespace


def test_both_scripts_compile() -> None:
    compile(OFFLINE_SCRIPT, "vla_offline.py", "exec")
    compile(CLOSED_LOOP_SCRIPT, "vla_closed_loop.py", "exec")
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    compile(ns["EGL_PROBE"], "egl_probe", "exec")
    compile(ns["OSMESA_PROBE"], "osmesa_probe", "exec")


def test_offline_script_refuses_an_instruction_wider_than_the_export() -> None:
    ns = _script_namespace(OFFLINE_SCRIPT)
    refusal = ns["width_refusal"]({"short": 10, "long": 49}, 48, 48)
    assert refusal is not None
    assert refusal.refusal == {"kind": "width", "width": 48, "over": {"long": 49}}
    assert ns["width_refusal"]({"short": 10, "edge": 48}, 48, 48) is None
    cut = ns["width_refusal"]({"edge": 40}, 48, 32)
    assert cut is not None and cut.refusal["max_length"] == 32


def _dataset_dir(root: Path) -> Path:
    """The files `dataset_digests` reads, with placeholder bytes."""
    for name, data in (
        ("meta/info.json", b'{"codebase_version": "v3.0"}'),
        ("meta/episodes/chunk-000/file-000.parquet", b"episodes"),
        ("meta/tasks.parquet", b"tasks"),
        ("data/chunk-000/file-000.parquet", b"frames"),
    ):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    return root


def _prepared(root: Path, source: str) -> dict[str, Any]:
    """What prepare recorded for `root`: the same `DIGEST_SOURCE`, run on its own."""
    namespace: dict[str, Any] = {}
    exec(compile(DIGEST_SOURCE, "<digests>", "exec"), namespace)
    return {**namespace["dataset_digests"](str(root), source), "task_source": source}


def test_a_split_with_tasks_from_data_hands_its_task_digest_to_the_script(tmp_path: Path) -> None:
    offline = ok_offline()
    run_vla_verify(request(make_tree(tmp_path, task_source_sha256="d" * 64), offline))
    (spec,) = offline.specs
    assert spec["dataset"]["task_source"] == "data"
    assert spec["dataset"]["task_source_sha256"] == "d" * 64


def test_the_offline_script_carries_the_check_tune_runs() -> None:
    from litetune.vla_tune import _VLA_TRAIN_SCRIPT

    assert OFFLINE_SCRIPT.startswith(DATASET_CHECK_SOURCE)
    assert DATASET_CHECK_SOURCE in _VLA_TRAIN_SCRIPT
    assert DIGEST_SOURCE in DATASET_CHECK_SOURCE
    ns = _script_namespace(OFFLINE_SCRIPT)
    assert {"dataset_digests", "check_metadata", "check_dataset"} <= ns.keys()


@dataclass
class _Meta:
    """What `check_metadata` reads of a `LeRobotDatasetMetadata`."""

    root: Path
    revision: str = "0123abcd"


def _block(recorded: dict[str, Any], root: str | None) -> dict[str, Any]:
    return {"repo_id": "lerobot/libero", "root": root, "revision": "0123abcd", **recorded}


@pytest.mark.parametrize(
    ("source", "change", "differ"),
    [
        ("meta/episodes", None, None),
        ("data", None, None),
        ("meta/episodes", "meta/info.json", "info_sha256"),
        ("meta/episodes", "meta/episodes/chunk-000/file-001.parquet", "episodes_meta_sha256"),
        ("meta/episodes", "data/chunk-000/file-000.parquet", None),  # not a task source here
        ("data", "data/chunk-000/file-000.parquet", "task_source_sha256"),
        ("data", "meta/tasks.parquet", "task_source_sha256"),
    ],
)
def test_offline_script_refuses_a_dataset_that_is_not_the_split_s(
    tmp_path: Path, source: str, change: str | None, differ: str | None
) -> None:
    root = _dataset_dir(tmp_path)
    recorded = _prepared(root, source)
    if change is not None:
        (root / change).write_bytes(b"something else")
    # A root the user gave: hashed as it is, never fetched into, so no LeRobot name is needed.
    found, refused = _script_namespace(OFFLINE_SCRIPT)["dataset_refusal"](
        _Meta(root), _block(recorded, str(root))
    )
    assert found["data_fetched"] is False and found["root"] == str(root)
    if differ is None:
        assert refused is None
        return
    assert refused is not None and refused.refusal["kind"] == "dataset"
    assert f"{differ} (" in str(refused)
    others = {"info_sha256", "episodes_meta_sha256", "task_source_sha256"} - {differ}
    assert not any(f"{key} (" in str(refused) for key in others)
    assert refused.refusal["found"][differ] != recorded[differ]


def _fake_hub(monkeypatch: pytest.MonkeyPatch, cache: Path, root: Path) -> list[dict[str, Any]]:
    """`HF_LEROBOT_HUB_CACHE` at `cache`, and a `snapshot_download` writing data/ into `root`."""
    downloads: list[dict[str, Any]] = []

    def snapshot_download(repo_id: str, **kwargs: Any) -> str:
        downloads.append({"repo_id": repo_id, **kwargs})
        target = root / "data" / "chunk-000" / "file-000.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"frames")
        return str(root)

    constants = types.ModuleType("lerobot.utils.constants")
    constants.HF_LEROBOT_HUB_CACHE = cache  # type: ignore[attr-defined]
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    for name, module in (
        ("lerobot", types.ModuleType("lerobot")),
        ("lerobot.utils", types.ModuleType("lerobot.utils")),
        ("lerobot.utils.constants", constants),
        ("huggingface_hub", hub),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return downloads


def _without_data(root: Path) -> dict[str, Any]:
    """The split's digests of `root` with tasks from data/, then data/ removed, as a fresh
    snapshot of meta/ only has it."""
    recorded = _prepared(_dataset_dir(root), "data")
    (root / "data" / "chunk-000" / "file-000.parquet").unlink()
    return recorded


def test_a_hub_snapshot_gets_its_data_files_before_they_are_hashed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "hub"
    root = cache / "datasets--lerobot--libero" / "snapshots" / "0123abcd"
    recorded = _without_data(root)
    downloads = _fake_hub(monkeypatch, cache, root)
    found, refused = _script_namespace(OFFLINE_SCRIPT)["dataset_refusal"](
        _Meta(root), _block(recorded, None)
    )
    assert refused is None
    assert found["data_fetched"] is True
    assert found["task_source_sha256"] == recorded["task_source_sha256"]
    (download,) = downloads
    assert download["allow_patterns"] == ["data/**"] and download["revision"] == "0123abcd"
    assert download["cache_dir"] == cache and download["repo_type"] == "dataset"


def test_tasks_from_the_episode_files_fetch_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "hub"
    root = cache / "datasets--lerobot--libero" / "snapshots" / "0123abcd"
    recorded = _prepared(_dataset_dir(root), "meta/episodes")
    downloads = _fake_hub(monkeypatch, cache, root)
    found, refused = _script_namespace(OFFLINE_SCRIPT)["dataset_refusal"](
        _Meta(root), _block(recorded, None)
    )
    assert refused is None and downloads == [] and found["data_fetched"] is False


def test_the_offline_report_carries_what_the_check_found() -> None:
    assert '"dataset": found,' in _function_body(OFFLINE_SCRIPT, "run")


def test_a_copy_outside_the_hub_cache_is_never_fetched_into(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "home" / "lerobot" / "libero"  # a stale HF_LEROBOT_HOME copy
    recorded = _without_data(root)
    downloads = _fake_hub(monkeypatch, tmp_path / "hub", root)
    found, refused = _script_namespace(OFFLINE_SCRIPT)["dataset_refusal"](
        _Meta(root), _block(recorded, None)
    )
    assert downloads == [] and found["data_fetched"] is False
    assert refused is not None and "task_source_sha256 (" in str(refused)


def test_a_fetch_is_named_in_the_dataset_check(tmp_path: Path) -> None:
    loaded = {"root": "/hub/snap", "data_fetched": True}
    report = offline_report(dataset=loaded, metadata_root="/hub/snap")
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(report)))
    check = next(c for c in result.manifest["checks"] if c["name"] == vla_verify.DATASET_CHECK)
    assert "fetched into the revision's snapshot" in check["detail"]
    assert check["observed"] == loaded
    assert result.manifest["offline"]["dataset"] == loaded
    plain = run_vla_verify(request(make_tree(tmp_path / "plain"), ok_offline()))
    check = next(c for c in plain.manifest["checks"] if c["name"] == vla_verify.DATASET_CHECK)
    assert "fetched" not in check["detail"]


def test_offline_script_checks_the_metadata_before_loading_anything_heavy() -> None:
    body = _function_body(OFFLINE_SCRIPT, "run")
    checked = body.index("dataset_refusal(meta, ds)")
    assert checked < body.index("SmolVLAPolicy.from_pretrained")
    assert checked < body.index("LeRobotDataset(")


def test_offline_script_noise_seed_is_per_sample_and_stable() -> None:
    ns = _script_namespace(OFFLINE_SCRIPT)
    seed = ns["noise_seed"]
    assert seed(0, 2, 50) == seed(0, 2, 50)
    assert len({seed(0, 2, 0), seed(0, 2, 50), seed(0, 3, 0), seed(1, 2, 0)}) == 4
    assert 0 <= seed(0, 2, 0) < 2**63


# ---------------------------------------------------------------------------
# The rendering backend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("usable", "visible", "expected"),
    [
        ([True, True], "", 0),
        ([False, True], "", 1),
        ([False, False], "", None),
        ([], "", None),
        ([True, True], "1", 1),  # robosuite asserts the id is in CUDA_VISIBLE_DEVICES
        ([True, False], "1", None),
        ([False, True, True], "0,2", 2),
    ],
)
def test_egl_device_is_the_first_robosuite_can_open(
    usable: list[bool], visible: str, expected: int | None
) -> None:
    assert _script_namespace(CLOSED_LOOP_SCRIPT)["egl_device"](usable, visible) == expected


def _with_probes(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, tuple[str | None, str | None]]
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    seen: list[dict[str, str]] = []

    def probe(code: str, variables: dict[str, str]) -> tuple[str | None, str | None]:
        seen.append(variables)
        return answers[variables["MUJOCO_GL"]]

    ns["probe"] = probe
    for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(os.environ, "MUJOCO_EGL_DEVICE_ID", "stale")
    for name in ("mujoco", "OpenGL", "robosuite", "libero.libero"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return ns, seen


def test_choose_render_takes_the_first_egl_device_robosuite_can_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ns, seen = _with_probes(monkeypatch, {"egl": ("[false, true]", None)})
    got = ns["choose_render"](None)
    assert got["variables"] == {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "MUJOCO_EGL_DEVICE_ID": "1",
    }
    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    assert [v["MUJOCO_GL"] for v in seen] == ["egl"]


def test_choose_render_falls_back_to_osmesa_and_clears_the_egl_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ns, seen = _with_probes(
        monkeypatch,
        {"egl": (None, "Cannot initialize a EGL device display"), "osmesa": ("ok", None)},
    )
    got = ns["choose_render"](None)
    assert got["variables"] == {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}
    assert "MUJOCO_EGL_DEVICE_ID" not in os.environ
    assert got["probe"]["egl"]["error"].startswith("Cannot initialize")
    assert [v["MUJOCO_GL"] for v in seen] == ["egl", "osmesa"]


def test_choose_render_refuses_when_nothing_renders(monkeypatch: pytest.MonkeyPatch) -> None:
    ns, _ = _with_probes(monkeypatch, {"egl": ("[false]", None), "osmesa": (None, "no libOSMesa")})
    with pytest.raises(RuntimeError, match="no rendering backend"):
        ns["choose_render"](None)


def test_choose_render_takes_osmesa_when_the_environment_asks_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ns, seen = _with_probes(monkeypatch, {"egl": ("[true]", None), "osmesa": ("ok", None)})
    monkeypatch.setitem(os.environ, "MUJOCO_GL", "osmesa")
    got = ns["choose_render"](None)
    assert got["variables"] == {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}
    assert [v["MUJOCO_GL"] for v in seen] == ["osmesa"]
    assert "MUJOCO_EGL_DEVICE_ID" not in os.environ
    ns, _ = _with_probes(monkeypatch, {"osmesa": (None, "no libOSMesa")})
    monkeypatch.setitem(os.environ, "MUJOCO_GL", "osmesa")
    with pytest.raises(RuntimeError, match="MUJOCO_GL=osmesa"):
        ns["choose_render"](None)
    ns, seen = _with_probes(monkeypatch, {"egl": ("[true]", None)})
    monkeypatch.setitem(os.environ, "MUJOCO_GL", "egl")
    assert ns["choose_render"](None)["variables"]["MUJOCO_GL"] == "egl"


def test_choose_render_given_a_choice_does_not_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    ns, seen = _with_probes(monkeypatch, {})
    got = ns["choose_render"](EGL)
    assert got["variables"] == EGL["variables"] and seen == []
    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"


def test_choose_render_refuses_after_a_renderer_was_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ns, _ = _with_probes(monkeypatch, {})
    monkeypatch.setitem(sys.modules, "mujoco", object())
    with pytest.raises(RuntimeError, match="before the rendering backend"):
        ns["choose_render"](EGL)


# ---------------------------------------------------------------------------
# LIBERO's config and the renderer are set before anything can import them
# ---------------------------------------------------------------------------


def _function_body(source: str, name: str) -> str:
    start = source.index(f"\ndef {name}(")
    end = source.find("\ndef ", start + 1)
    return source[start : end if end != -1 else len(source)]


@pytest.mark.parametrize("function", ["list_tasks", "run_child"])
def test_closed_loop_script_sets_render_and_libero_config_before_any_import(function: str) -> None:
    lines = _function_body(CLOSED_LOOP_SCRIPT, function).strip().splitlines()
    assert lines[0] == f"def {function}(spec):"
    statements = lines[1:]
    if statements[0].strip().startswith('"""'):  # skip the docstring, one line or several
        end = next(
            i
            for i, line in enumerate(statements)
            if line.rstrip().endswith('"""') and (i > 0 or line.strip().count('"""') == 2)
        )
        statements = statements[end + 1 :]
    assert statements[0].strip().startswith("render = choose_render(")
    assert statements[1].strip().startswith("libero_config = write_libero_config(")
    body = "\n".join(lines)
    configured = body.index("write_libero_config(")
    for later in ("import ", "serve_candidate(", "lerobot_eval.main()"):
        if later in body:
            assert configured < body.index(later), later
    # The script's report carries what it chose; the host copies it into the manifest.
    assert '"libero_config": libero_config,' in body
    assert '"render": render,' in body
    # Nothing at the script's module level imports lerobot, libero or a renderer; the probes
    # do, in processes of their own, which is why they are strings.
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    own = CLOSED_LOOP_SCRIPT.replace(ns["EGL_PROBE"], "").replace(ns["OSMESA_PROBE"], "")
    module_level = [
        line
        for line in own.splitlines()
        if line.startswith(("import ", "from "))
        and any(m in line for m in ("lerobot", "libero", "mujoco", "OpenGL", "robosuite"))
    ]
    assert module_level == []


def test_rollouts_pass_the_rename_map_to_lerobot_eval() -> None:
    body = _function_body(CLOSED_LOOP_SCRIPT, "run_child")
    assert "argv.append(f\"--rename_map={json.dumps(spec['rename_map'])}\")" in body
    assert body.index("--rename_map") < body.index("lerobot_eval.main()")


def test_a_child_runs_each_suite_restricted_to_its_tasks() -> None:
    body = _function_body(CLOSED_LOOP_SCRIPT, "run_child")
    assert 'for suite, ids in spec["units"]:' in body
    assert '        f"--env.task={suite}",' in body
    assert "        if ids is not None:\n            argv.append(task_ids_arg(ids))" in body
    assert body.index("task_ids_arg(ids)") < body.index("lerobot_eval.main()")
    assert _script_namespace(CLOSED_LOOP_SCRIPT)["task_ids_arg"]([0, 3, 9]) == (
        "--env.task_ids=[0,3,9]"
    )


def _fake_libero(root: Path) -> Path:
    """A package laid out as hf-libero 0.1.5's: empty `libero`, and a `libero.libero` that
    fails if executed, as the real one does on an empty stdin."""
    (root / "libero" / "libero").mkdir(parents=True)
    (root / "libero" / "__init__.py").write_text("\n", encoding="utf-8")
    (root / "libero" / "libero" / "__init__.py").write_text(
        "raise EOFError('libero.libero was executed')\n", encoding="utf-8"
    )
    return root / "libero" / "libero"


def test_libero_config_holds_the_five_default_paths_and_points_the_env_at_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml = pytest.importorskip("yaml")
    package = _fake_libero(tmp_path / "site")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    for name in ("libero", "libero.libero"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    config = Path(ns["write_libero_config"](tmp_path / "work" / "libero-config"))
    assert config == tmp_path / "work" / "libero-config" / "config.yaml"
    assert os.environ["LIBERO_CONFIG_PATH"] == str(config.parent)
    root = str(package.resolve())
    assert yaml.safe_load(config.read_text(encoding="utf-8")) == {
        "benchmark_root": root,
        "bddl_files": os.path.join(root, "./bddl_files"),
        "init_states": os.path.join(root, "./init_files"),
        "datasets": os.path.join(root, "../datasets"),
        "assets": os.path.join(root, "./assets"),
    }
    assert "libero.libero" not in sys.modules  # located, never executed


def test_libero_config_refuses_when_libero_was_already_imported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "libero.libero", object())
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    with pytest.raises(RuntimeError, match="before its config was written"):
        ns["write_libero_config"](tmp_path)


def _fake_libero_assets(root: Path, assets: Path) -> None:
    """A `libero.libero` whose get_assets_path returns `assets`, as hf-libero 0.1.5's does
    after a download, or after a failed one (the path, whether or not anything is there)."""
    (root / "libero" / "libero").mkdir(parents=True)
    (root / "libero" / "__init__.py").write_text("\n", encoding="utf-8")
    (root / "libero" / "libero" / "__init__.py").write_text(
        f"def get_assets_path():\n    return {str(assets)!r}\n", encoding="utf-8"
    )


def _assets_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, present: Mapping[str, bool]
) -> tuple[dict[str, Any], Path]:
    """The closed-loop script, with a LIBERO whose asset folder holds the subdirectories
    `present` marks True (with a file in each) and empty ones for those marked False."""
    assets = tmp_path / "assets"
    for name, filled in present.items():
        (assets / name).mkdir(parents=True)
        if filled:
            (assets / name / "a.xml").write_text("<mujoco/>", encoding="utf-8")
    _fake_libero_assets(tmp_path / "site", assets)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    for name in ("libero", "libero.libero"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return _script_namespace(CLOSED_LOOP_SCRIPT), assets


ASSET_DIRS = (
    "articulated_objects",
    "stable_scanned_objects",
    "turbosquid_objects",
    "stable_hope_objects",
    "scenes",
)


def test_libero_assets_all_present_gives_their_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ns, assets = _assets_namespace(tmp_path, monkeypatch, dict.fromkeys(ASSET_DIRS, True))
    assert ns["LIBERO_ASSET_DIRS"] == ASSET_DIRS
    assert ns["libero_assets"]() == str(assets)


@pytest.mark.parametrize("gone", ASSET_DIRS)
def test_libero_assets_stop_when_one_folder_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    present = {name: True for name in ASSET_DIRS if name != gone}
    ns, assets = _assets_namespace(tmp_path, monkeypatch, present)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(ns["Stopped"]) as stopped:
        ns["libero_assets"]()
    report = stopped.value.report
    assert report["missing"] == [gone]
    assert report["libero_assets"] == str(assets)
    assert f"LIBERO's assets are not at {assets}: missing or empty {gone}." in report["error"]
    assert "lerobot/libero-assets" in report["error"]
    assert "the download did not complete" in report["error"]


def test_libero_assets_stop_on_an_empty_folder_and_name_hf_hub_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ns, _ = _assets_namespace(
        tmp_path, monkeypatch, {name: name != "scenes" for name in ASSET_DIRS}
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ns["Stopped"]) as stopped:
        ns["libero_assets"]()
    assert stopped.value.report["missing"] == ["scenes"]
    assert "HF_HUB_OFFLINE=1 is set, so it was not downloaded" in stopped.value.report["error"]


def test_libero_assets_stop_when_the_folder_does_not_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # hf-libero's fallback after a failed download: the package path, with nothing there.
    ns, _ = _assets_namespace(tmp_path, monkeypatch, {})
    with pytest.raises(ns["Stopped"]) as stopped:
        ns["libero_assets"]()
    assert stopped.value.report["missing"] == list(ASSET_DIRS)


def test_the_listing_checks_libero_s_assets_and_reports_them() -> None:
    body = _function_body(CLOSED_LOOP_SCRIPT, "list_tasks")
    assert "    assets = libero_assets()\n" in body
    # After LIBERO's config is written (the import reads it), before the policy loads.
    assert body.index("write_libero_config(") < body.index("libero_assets()")
    assert body.index("libero_assets()") < body.index("PreTrainedConfig.from_pretrained(")
    assert '"libero_assets": assets,' in body


def test_missing_libero_assets_stop_the_closed_loop_before_any_episode(tmp_path: Path) -> None:
    said = "LIBERO's assets are not at /x/assets: missing or empty scenes."
    ref, cand = _closed_loop(0)
    inner = sim_handler(ref, cand)

    def handler(spec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if spec["mode"] == "tasks":
            return 1, {"error": said, "libero_assets": "/x/assets", "missing": ["scenes"]}
        return inner(spec)

    sim = FakeEnv("vla-sim", handler)
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.FAILED_HARNESS
    assert [s["mode"] for s in sim.specs] == ["tasks"]
    assert said in result.manifest["closed_loop"]["reason"]
    assert outcomes(result.manifest)[vla_verify.CLOSED_LOOP_CHECK] == "could_not_check"


def test_the_manifest_records_where_libero_s_assets_were(tmp_path: Path) -> None:
    ref, cand = _closed_loop(0)
    tasks = {**listing(), "libero_assets": "/home/lt/.cache/libero/assets"}
    sim = FakeEnv("vla-sim", sim_handler(ref, cand, tasks=tasks))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    protocol = result.manifest["closed_loop"]["protocol"]
    assert protocol["libero_assets"] == "/home/lt/.cache/libero/assets"


def test_each_side_gets_its_own_libero_config_and_the_manifest_records_it(
    tmp_path: Path,
) -> None:
    ref, cand = _closed_loop(0)
    sim = FakeEnv("vla-sim", sim_handler(ref, cand))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    dirs = [s["libero_config_dir"] for s in sim.specs]
    assert len(set(dirs)) == 3
    recorded = result.manifest["closed_loop"]["libero_config"]
    assert recorded == {
        side: str(Path(d) / "config.yaml")
        for side, d in zip(("reference", "candidate"), dirs[1:], strict=True)
    }


def test_without_threads_the_closed_loop_gets_every_cpu_and_the_offline_run_four(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The offline run is one process: it does not take every CPU the closed loop shares out.
    monkeypatch.setattr(vla_verify._os, "cpu_count", lambda: 13)
    offline = ok_offline()
    ref, cand = _closed_loop(0)
    sim = FakeEnv("vla-sim", sim_handler(ref, cand))
    result = run_vla_verify(request(make_tree(tmp_path), offline, sim, threads=None))
    (spec,) = offline.specs
    assert spec["threads"] == vla_verify.OFFLINE_THREADS == 4
    assert [s["threads"] for s in sim.specs] == [13, 13, 13]
    assert result.manifest["threads"] == {
        "offline": {"count": 4, "from": "default"},
        "closed_loop": {"count": 13, "from": "os.cpu_count()"},
    }


@pytest.mark.parametrize(
    ("given", "cpus", "offline", "closed_loop"),
    [
        (None, 128, (4, "default"), (128, "os.cpu_count()")),
        (None, 5, (4, "default"), (5, "os.cpu_count()")),
        (None, 4, (4, "os.cpu_count()"), (4, "os.cpu_count()")),
        (None, 2, (2, "os.cpu_count()"), (2, "os.cpu_count()")),
        (None, None, (1, "os.cpu_count()"), (1, "os.cpu_count()")),
        (16, 128, (16, "--threads"), (16, "--threads")),
        (1, 2, (1, "--threads"), (1, "--threads")),
    ],
)
def test_run_threads_takes_the_given_count_else_four_offline_and_every_cpu_in_closed_loop(
    given: int | None,
    cpus: int | None,
    offline: tuple[int, str],
    closed_loop: tuple[int, str],
) -> None:
    assert vla_verify.run_threads(given, cpus) == (
        {"count": offline[0], "from": offline[1]},
        {"count": closed_loop[0], "from": closed_loop[1]},
    )


def test_given_threads_are_kept_on_both_halves_and_named_as_given(tmp_path: Path) -> None:
    # The fake script reports the count it was given, as the real one does (`"threads"`).
    offline = FakeEnv("vla", lambda spec: (0, offline_report(threads=spec["threads"])))
    ref, cand = _closed_loop(0)
    sim = FakeEnv("vla-sim", sim_handler(ref, cand))
    result = run_vla_verify(request(make_tree(tmp_path), offline, sim, threads=3))
    (spec,) = offline.specs
    assert spec["threads"] == 3
    assert [s["threads"] for s in sim.specs] == [3, 3, 3]
    assert result.manifest["threads"] == {
        "offline": {"count": 3, "from": "--threads"},
        "closed_loop": {"count": 3, "from": "--threads"},
    }
    # What the script ran each side with; ONNX Runtime's count is torch's.
    assert result.manifest["offline"]["threads"] == {"reference": 3, "candidate": 3}


# ---------------------------------------------------------------------------
# Closed-loop progress and timings
# ---------------------------------------------------------------------------


def episode_line(
    suite: str = "libero_object",
    task_id: int = 3,
    episode_index: int = 4,
    *,
    side: str = "reference",
    success: bool = True,
    steps: int = 212,
    seconds: float = 41.8,
    max_steps: int | None = 280,
    unread: str | None = None,
) -> dict[str, Any]:
    return {
        "side": side,
        "event": "episode",
        "suite": suite,
        "task_id": task_id,
        "episode_index": episode_index,
        "success": success,
        "steps": steps,
        "seconds": seconds,
        "max_steps": max_steps,
        "max_steps_unread": unread,
    }


def make_env_line(seconds: float = 12.5, side: str = "reference") -> dict[str, Any]:
    return {"side": side, "event": "make_env", "suites": ["libero_object"], "seconds": seconds}


def _write_lines(path: Path, lines: list[Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write((line if isinstance(line, str) else json.dumps(line)) + "\n")


def test_progress_lines_are_checked() -> None:
    assert vla_verify.progress_line(json.dumps(episode_line()))["steps"] == 212
    assert vla_verify.progress_line(json.dumps(make_env_line()))["event"] == "make_env"
    unread = episode_line(max_steps=None, unread="env.call raised TypeError")
    assert vla_verify.progress_line(json.dumps(unread))["max_steps"] is None


@pytest.mark.parametrize(
    ("line", "needle"),
    [
        ("{not json", "not JSON"),
        (json.dumps([1]), "side"),
        (json.dumps({**episode_line(), "event": "other"}), "event is 'other'"),
        (json.dumps({**episode_line(), "success": 1}), "success is 1"),
        (json.dumps({**episode_line(), "steps": -1}), "steps"),
        (json.dumps({**episode_line(), "seconds": -2.0}), "seconds"),
        (json.dumps({**episode_line(), "seconds": None}), "seconds"),
        (json.dumps(episode_line(max_steps=None)), "does not say why"),
        (json.dumps({**make_env_line(), "suites": "libero_object"}), "list of suites"),
    ],
)
def test_a_malformed_progress_line_names_the_problem(line: str, needle: str) -> None:
    with pytest.raises(ValueError, match=re.escape(needle)):
        vla_verify.progress_line(line)


def test_a_malformed_line_in_the_file_is_reported_not_raised(tmp_path: Path) -> None:
    path = tmp_path / "progress.jsonl"
    _write_lines(path, [make_env_line(), "{half a line", episode_line(), ""])
    read = vla_verify.read_progress(path)
    assert [r["event"] for r in read.records] == ["make_env", "episode"]
    assert len(read.malformed) == 1 and read.malformed[0].startswith("line 2: not JSON")
    timings = vla_verify.side_timings(read)
    assert timings["malformed_lines"] == 1 and timings["first_malformed"].startswith("line 2")
    missing = vla_verify.read_progress(tmp_path / "absent.jsonl")
    assert missing.records == [] and missing.unread == "the side wrote no progress file"


def test_side_timings_arithmetic() -> None:
    read = vla_verify.ProgressFile(
        records=[
            make_env_line(10.0),
            episode_line("libero_object", 0, 0, seconds=30.0, steps=280, success=False),
            episode_line("libero_object", 0, 1, seconds=10.0, steps=100),
            episode_line("libero_spatial", 0, 0, seconds=20.0, steps=50),
            episode_line("libero_spatial", 1, 0, seconds=40.0, steps=9, max_steps=None,
                         unread="no limit"),
        ]
    )  # fmt: skip
    t = vla_verify.side_timings(read)
    assert t["make_env_seconds"] == 10.0
    assert t["episodes"] == 4
    assert t["seconds_per_episode"] == {"mean": 25.0, "median": 25.0, "max": 40.0}
    assert t["total_seconds"] == 110.0
    assert t["hit_max_steps"] == pytest.approx(1 / 3)  # the unread limit is left out
    assert t["max_steps_unread"] == ["no limit"]
    obj, spatial = t["per_suite"]["libero_object"], t["per_suite"]["libero_spatial"]
    assert obj == {
        "episodes": 2,
        "successes": 1,
        "seconds_per_episode": {"mean": 20.0, "median": 20.0, "max": 30.0},
        "total_seconds": 40.0,
        "hit_max_steps": 0.5,
    }
    assert spatial["episodes"] == 2 and spatial["hit_max_steps"] == 0.0
    skewed = vla_verify.ProgressFile(records=[episode_line(seconds=s) for s in (1.0, 2.0, 10.0)])
    assert vla_verify.side_timings(skewed)["seconds_per_episode"] == {
        "mean": pytest.approx(13 / 3),
        "median": 2.0,
        "max": 10.0,
    }
    empty = vla_verify.side_timings(vla_verify.ProgressFile())
    assert empty["episodes"] == 0 and empty["seconds_per_episode"] is None
    assert empty["make_env_seconds"] is None and empty["hit_max_steps"] is None


def _progress_handler(
    reference: list[dict], candidate: list[dict], lines: dict[str, list[Any]], stop: str | None
) -> Handler:
    """`sim_handler`, writing `lines[side]` to the side's progress file first; a side named by
    `stop` then runs out of time."""
    inner = sim_handler(reference, candidate)

    def handler(spec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if spec["mode"] == "rollouts":
            if spec["side"] in lines:
                _write_lines(Path(spec["progress_out"]), lines[spec["side"]])
            if spec["side"] == stop:
                raise subprocess.TimeoutExpired(["python"], 86400)
        return inner(spec)

    return handler


def test_a_side_that_times_out_still_shows_how_far_it_got(tmp_path: Path) -> None:
    lines = {
        "reference": [
            make_env_line(),
            episode_line("libero_spatial", 0, 0),
            episode_line("libero_object", 0, 0),
            episode_line("libero_object", 0, 1),
            "garbage",
        ]
    }
    sim = FakeEnv("vla-sim", _progress_handler(*_closed_loop(0), lines, stop="reference"))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert result.status is Status.FAILED_HARNESS
    closed = result.manifest["closed_loop"]
    assert closed["side"] == "reference"
    assert (
        "(timeout); before it stopped, its progress file shows 3 episode(s) done"
        in (closed["reason"])
    )
    assert "libero_object 2, libero_spatial 1" in closed["reason"]
    reference = closed["timings"]["reference"]
    assert reference["episodes"] == 3 and reference["malformed_lines"] == 1
    assert reference["per_suite"]["libero_object"]["episodes"] == 2
    assert [s.get("side") for s in sim.specs] == [None, "reference"]


def test_a_side_with_no_progress_file_says_so(tmp_path: Path) -> None:
    sim = FakeEnv("vla-sim", _progress_handler(*_closed_loop(0), {}, stop="reference"))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert (
        "before it stopped, the side wrote no progress file"
        in (result.manifest["closed_loop"]["reason"])
    )


def test_measured_sides_carry_their_timings_and_progress_events(tmp_path: Path) -> None:
    lines = {
        side: [make_env_line(side=side), episode_line(side=side), "nope"]
        for side in ("reference", "candidate")
    }
    sim = FakeEnv("vla-sim", _progress_handler(*_closed_loop(0), lines, stop=None))
    events: list[Event] = []
    stream = EventStream(echo_json=False)
    stream.subscribe(events.append)
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim), stream)
    assert result.status is Status.PASSED
    timings = result.manifest["closed_loop"]["timings"]
    assert timings["reference"]["episodes"] == timings["candidate"]["episodes"] == 1
    assert timings["candidate"]["make_env_seconds"] == 12.5
    for spec in sim.specs[1:]:
        assert Path(spec["progress_out"]).name == f"progress-{spec['side']}.jsonl"
    shown = [e.data["message"] for e in events if e.kind == "progress"]
    assert shown[0] == "reference built the envs for libero_object in 12.5 s"
    assert shown[1] == (
        "reference libero_object task 3 ep 4: success, 212/280 steps, 41.8 s (1 episode(s) done)"
    )
    assert shown[2] == (
        "reference runs its policy on cpu, renders with NVIDIA Tesla T4/PCIe/SSE2, 4 suite "
        "process(es) × 4 thread(s)"
    )
    assert len(shown) == 6  # two side_start lines; the malformed lines are skipped
    assert sum(1 for e in events if e.kind == "progress_end") == 2


def test_a_watcher_survives_a_subscriber_that_raises(tmp_path: Path) -> None:
    path = tmp_path / "progress.jsonl"
    _write_lines(path, [episode_line(), episode_line()])
    stream = EventStream(echo_json=False)
    seen: list[Event] = []

    def broken(event: Event) -> None:
        seen.append(event)
        raise OSError("stderr closed")

    stream.subscribe(broken)
    with vla_verify.EpisodeWatcher(path, stream, poll_s=60):
        pass
    assert len(seen) == 1  # progress stopped at the first failure; the block did not


# -- the script's side of it, with stand-ins for what lerobot-eval hands it -----------------


class _Tensor:
    def __init__(self, rows: list[list[bool]]) -> None:
        self._rows = rows

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self._rows), len(self._rows[0]))

    def any(self) -> bool:
        return any(any(row) for row in self._rows)


class _VectorEnv:
    def __init__(self, limit: int | None) -> None:
        self._limit = limit
        self.stepped = 0

    def call(self, name: str) -> tuple[int, ...]:
        assert name == "_max_episode_steps"
        if self._limit is None:
            raise TypeError("Environment attributes do not take arguments")
        return (self._limit,)

    def step(self, action: Any) -> tuple[Any, ...]:
        self.stepped += 1
        return (None, 0.0, False, False, {})


def _fake_lerobot_eval(steps: int, success_at: int | None) -> types.SimpleNamespace:
    """The three names watch_episodes replaces, wired as lerobot-eval wires them: make_env,
    then run_one per task, which calls rollout once per episode through the module; rollout
    steps the env once per step, as lerobot 0.7.0's does."""
    module = types.SimpleNamespace()

    def rollout(*, env: Any, seeds: list[int], max_episode_steps: int | None = None) -> dict:
        for _ in range(steps):
            env.step(None)
        success = [[i == success_at for i in range(steps)]]
        return {"success": _Tensor(success), "done": _Tensor([[False] * steps])}

    def run_one(task_group: str, task_id: int, env: Any, *, n_episodes: int, start: int) -> None:
        for i in range(n_episodes):
            module.rollout(env=env, seeds=[start + i], max_episode_steps=None)

    module.make_env = lambda cfg: {"cfg": cfg}
    module.run_one = run_one
    module.rollout = rollout
    return module


def test_watch_episodes_writes_a_line_per_episode_and_one_for_the_envs(tmp_path: Path) -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    module = _fake_lerobot_eval(steps=37, success_at=36)
    progress = tmp_path / "progress.jsonl"
    spec = {"side": "candidate", "seed": 7, "suites": ["libero_goal"], "child": "child-3"}
    ns["watch_episodes"](module, spec, str(progress))
    assert module.make_env("cfg") == {"cfg": "cfg"}
    env = _VectorEnv(300)
    module.run_one("libero_goal", 2, env, n_episodes=2, start=7)
    module.run_one("libero_goal", 5, _VectorEnv(None), n_episodes=1, start=7)
    assert env.stepped == 74 and "step" not in env.__dict__  # stepped through, unwrapped after
    read = vla_verify.read_progress(progress)
    assert read.malformed == []
    assert {r["child"] for r in read.records} == {"child-3"}  # the supervisor reads by child
    build, *episodes = [r for r in read.records if r["event"] != "heartbeat"]
    assert build["event"] == "make_env" and build["suites"] == ["libero_goal"]
    assert [(e["suite"], e["task_id"], e["episode_index"]) for e in episodes] == [
        ("libero_goal", 2, 0),
        ("libero_goal", 2, 1),
        ("libero_goal", 5, 0),
    ]
    assert all(e["side"] == "candidate" and e["steps"] == 37 and e["success"] for e in episodes)
    assert [e["max_steps"] for e in episodes] == [300, 300, None]
    assert "TypeError" in episodes[2]["max_steps_unread"]


def test_a_rollout_outside_run_one_has_no_task(tmp_path: Path) -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    module = _fake_lerobot_eval(steps=5, success_at=None)
    progress = tmp_path / "progress.jsonl"
    ns["watch_episodes"](module, {"side": "reference", "seed": 0, "suites": ["x"]}, str(progress))
    module.rollout(env=_VectorEnv(10), seeds=[3])
    (record,) = vla_verify.read_progress(progress).records
    assert record["suite"] is None and record["task_id"] is None
    assert record["episode_index"] == 3 and record["success"] is False


def test_a_rollout_heartbeats_every_fifty_env_steps(tmp_path: Path) -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    module = _fake_lerobot_eval(steps=120, success_at=None)
    progress = tmp_path / "progress.jsonl"
    spec = {"side": "reference", "seed": 7, "suites": ["libero_10"]}
    ns["watch_episodes"](module, spec, str(progress))
    env = _VectorEnv(520)
    module.run_one("libero_10", 4, env, n_episodes=1, start=9)
    read = vla_verify.read_progress(progress)
    assert read.malformed == []
    beats = [r for r in read.records if r["event"] == "heartbeat"]
    assert [b["steps"] for b in beats] == [50, 100]
    assert all(
        b["side"] == "reference" and b["suite"] == "libero_10" and b["task_id"] == 4
        and b["episode_index"] == 2 and b["max_steps"] == 520 and b["seconds"] >= 0
        for b in beats
    )  # fmt: skip
    assert read.records[-1]["event"] == "episode"  # the heartbeats come before the episode
    assert env.stepped == 120 and "step" not in env.__dict__


def test_the_episode_limit_is_capped_as_rollout_caps_it() -> None:
    limit = _script_namespace(CLOSED_LOOP_SCRIPT)["episode_limit"]
    assert limit(_VectorEnv(520), None) == (520, None)
    assert limit(_VectorEnv(520), 100) == (100, None)
    got, why = limit(_VectorEnv(None), None)
    assert got is None and why.startswith("env.call('_max_episode_steps') raised TypeError")


def test_rollouts_install_the_watch_before_lerobot_eval_runs() -> None:
    body = _function_body(CLOSED_LOOP_SCRIPT, "run_child")
    assert (
        '    if spec.get("progress_out"):\n'
        '        watch_episodes(lerobot_eval, spec, spec["progress_out"], current)\n'
    ) in body
    # make_env lines name the suite being built
    assert body.index('current["suite"] = suite') < body.index("lerobot_eval.main()")
    assert body.index("watch_episodes(") < body.index("lerobot_eval.main()")


def test_the_script_takes_its_suites_from_the_spec_only() -> None:
    """The host holds the run to four suites; the script runs whatever spec["suites"] lists, so
    it can be driven with one."""
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    own = CLOSED_LOOP_SCRIPT.replace(ns["EGL_PROBE"], "").replace(ns["OSMESA_PROBE"], "")
    assert not any(suite in own for suite in LIBERO_SUITES)
    for function in ("list_tasks", "assignment"):
        assert re.search(r"spec\[['\"]suites['\"]\]", _function_body(own, function))


# ---------------------------------------------------------------------------
# Device and renderer on record
# ---------------------------------------------------------------------------


def _measured(tmp_path: Path, **handler: Any) -> Any:
    ref, cand = _closed_loop(0)
    sim = FakeEnv("vla-sim", sim_handler(ref, cand, **handler))
    return run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))


def test_a_reference_on_cuda_for_a_cpu_candidate_fails_the_side(tmp_path: Path) -> None:
    result = _measured(tmp_path, tasks=listing(cuda=True), device="cuda")
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.DEVICE_CHECK] == "failed"
    closed = result.manifest["closed_loop"]
    assert closed["side"] == "reference"
    assert (
        "ran on 'cuda' (read off its parameters and actions), and it is to run on 'cpu'"
        in (closed["reason"])
    )
    assert closed["devices"]["reference"]["device"] == "cuda"


@pytest.mark.parametrize("cuda", [True, False])
def test_a_cpu_candidate_and_its_reference_run_on_the_cpu_with_or_without_a_gpu(
    tmp_path: Path, cuda: bool
) -> None:
    result = _measured(tmp_path, tasks=listing(cuda=cuda))
    assert result.status is Status.PASSED
    assert outcomes(result.manifest)[vla_verify.DEVICE_CHECK] == "passed"
    closed = result.manifest["closed_loop"]
    assert {s["device"] for s in closed["devices"].values()} == {"cpu"}
    assert closed["renderer"]["candidate"]["gl_renderer"] == "NVIDIA Tesla T4/PCIe/SSE2"
    assert closed["protocol"]["listing_cuda_available"] is cuda
    assert closed["stopped_by"] is None


def test_a_policy_that_ran_elsewhere_than_asked_fails_its_side(tmp_path: Path) -> None:
    # Each side's side_start says the CPU, as asked; the policies LeRobot built ran on CUDA.
    starts = {side: start_line(side, "cpu") for side in ("reference", "candidate")}
    result = _measured(tmp_path, tasks=listing(cuda=True), starts=starts, device="cuda")
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.DEVICE_CHECK] == "failed"
    closed = result.manifest["closed_loop"]
    assert closed["side"] == "reference"
    assert (
        "the reference policy ran on 'cuda' (read off its parameters and actions)"
        in (closed["reason"])
    )
    assert not _cache_files_in(tmp_path)


def _cache_files_in(tmp_path: Path) -> list[Path]:
    return sorted(vla_verify.reference_cache_dir().glob("*.json"))


class _Device:
    def __init__(self, kind: str) -> None:
        self.type = kind


class _OnDevice:
    def __init__(self, kind: str) -> None:
        self.device = _Device(kind)


class _FakePolicy:
    """A built policy whose parameters and actions sit on `params` and `actions`; None for no
    parameters, or for actions that carry no device."""

    def __init__(self, params: str | None, actions: str | None) -> None:
        self.params, self.actions = params, actions

    def parameters(self) -> list[_OnDevice]:
        return [] if self.params is None else [_OnDevice(self.params), _OnDevice(self.params)]

    def select_action(self, observation: Any) -> Any:
        return [0.0] if self.actions is None else _OnDevice(self.actions)


@pytest.mark.parametrize(
    ("params", "actions", "reported"),
    [
        ("cuda", "cuda", "cuda"),
        ("cpu", "cpu", "cpu"),
        ("cpu", "cuda", None),
        # Either source unread: the other alone does not say where the policy ran.
        (None, "cpu", None),
        ("cpu", None, None),
    ],
    ids=["cuda", "cpu", "disagree", "no-parameters", "action-without-device"],
)
def test_a_child_reports_the_device_its_built_policy_ran_on(
    tmp_path: Path, monkeypatch, params: str | None, actions: str | None, reported: str | None
) -> None:
    policy = _FakePolicy(params, actions)

    def rollout(**kwargs: Any) -> None:
        kwargs["policy"].select_action({"observation": 1})

    def main() -> None:
        eval_mod.rollout(env=None, policy=policy, seeds=[0])
        out = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir="))
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "eval_info.json").write_text("{}", encoding="utf-8")

    eval_mod = types.ModuleType("lerobot.scripts.lerobot_eval")
    eval_mod.main = main  # type: ignore[attr-defined]
    eval_mod.rollout = rollout  # type: ignore[attr-defined]
    report = _run_child(tmp_path, monkeypatch, eval_mod)
    # Asked for the CPU; the report says where the policy LeRobot built ran.
    assert report["requested_device"] == "cpu"
    assert report["device"] == reported
    assert report["observed_devices"] == {
        "actions": [actions] if actions else [],
        "parameters": [params] if params else [],
    }
    # The policy's own select_action is back once the rollout is over.
    assert "select_action" not in vars(policy)
    expected = {"reference": "cpu", "candidate": "cpu"}
    problem = vla_verify.device_problem(expected, report, "reference")
    assert (problem is None) is (reported == "cpu")


def test_a_side_without_a_side_start_line_is_refused(tmp_path: Path) -> None:
    result = _measured(tmp_path, starts={"candidate": None})
    assert result.status is Status.FAILED_HARNESS
    assert "candidate side wrote no side_start line" in result.manifest["closed_loop"]["reason"]


def test_a_software_renderer_is_named_and_said_to_be_the_same_on_both_sides(
    tmp_path: Path,
) -> None:
    llvmpipe = "llvmpipe (LLVM 15.0.7, 256 bits)"
    starts = {side: start_line(side, renderer=llvmpipe) for side in ("reference", "candidate")}
    result = _measured(tmp_path, starts=starts)
    assert result.status is Status.PASSED
    shown = [t for t in result.manifest["limitations"] if "software rasterizer" in t]
    assert shown and llvmpipe in shown[0] and "the same way" in shown[0]
    hardware = _measured(tmp_path / "hw")
    assert not any("software rasterizer" in t for t in hardware.manifest["limitations"])


def test_sides_on_different_gl_renderers_are_refused(tmp_path: Path) -> None:
    starts = {
        "reference": start_line("reference", renderer="llvmpipe"),
        "candidate": start_line("candidate", renderer="NVIDIA Tesla T4"),
    }
    result = _measured(tmp_path, starts=starts)
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.RENDER_CHECK] == "could_not_check"


def test_an_unread_renderer_is_a_limitation(tmp_path: Path) -> None:
    starts = {
        side: start_line(side, renderer=None, unread="GLError: no context")
        for side in ("reference", "candidate")
    }
    result = _measured(tmp_path, starts=starts)
    assert result.status is Status.PASSED
    assert (
        "the reference side's GL renderer was not read: GLError: no context"
        in (result.manifest["limitations"])
    )


@pytest.mark.parametrize(
    ("name", "software"),
    [("llvmpipe (LLVM 15)", True), ("softpipe", True), ("Mesa swrast", True),
     ("LLVMPIPE", True), ("NVIDIA Tesla T4/PCIe/SSE2", False), (None, False)],
)  # fmt: skip
def test_software_renderers_by_name(name: str | None, software: bool) -> None:
    assert vla_verify.software_renderer(name) is software


def test_a_timed_out_side_still_records_its_device(tmp_path: Path) -> None:
    lines = {"reference": [start_line("reference"), episode_line("libero_10", 0, 0)]}
    sim = FakeEnv("vla-sim", _progress_handler(*_closed_loop(0), lines, stop="reference"))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    closed = result.manifest["closed_loop"]
    assert closed["devices"]["reference"]["device"] == "cpu"
    assert closed["renderer"]["reference"]["gl_renderer"] == "NVIDIA Tesla T4/PCIe/SSE2"
    assert closed["stopped_by"] == "outer_timeout"
    assert closed["reason"].startswith("the outer cap of 86400 s fired, not the script's deadline")


def test_side_start_lines_are_checked() -> None:
    assert vla_verify.progress_line(json.dumps(start_line()))["device"] == "cpu"
    for broken, needle in (
        ({**start_line(), "device": "mps"}, "device is 'mps'"),
        ({**start_line(), "cuda_available": "yes"}, "cuda_available"),
        (start_line(renderer=None), "gl_unread does not say why"),
        ({**start_line(), "gpu_name": 3}, "gpu_name is 3"),
    ):
        with pytest.raises(ValueError, match=re.escape(needle)):
            vla_verify.progress_line(json.dumps(broken))


# -- the script: side_start, the GL probe, the device refusal ------------------------------


def _fake_torch(monkeypatch: pytest.MonkeyPatch, cuda: bool) -> None:
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: cuda, get_device_name=lambda index: "Tesla T4"
    )
    torch.version = types.SimpleNamespace(cuda="12.8")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)


def test_side_start_records_device_gpu_and_renderer(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    ns["gl_strings"] = lambda: {"gl_vendor": "Mesa", "gl_renderer": "llvmpipe", "gl_unread": None}
    _fake_torch(monkeypatch, cuda=True)
    told = {"reference_device": "cuda", "candidate_device": "cpu"}
    start = ns["side_start"]({"side": "reference", **told}, EGL, 2, 4)
    assert start == {
        "side": "reference",
        "event": "side_start",
        "device": "cuda",
        "cuda_available": True,
        "torch_cuda_build": "12.8",
        "gpu_name": "Tesla T4",
        "render": EGL["variables"],
        "threads_per_child": 2,
        "children": 4,
        "gl_vendor": "Mesa",
        "gl_renderer": "llvmpipe",
        "gl_unread": None,
    }
    assert vla_verify.progress_line(json.dumps(start)) == start
    # Where the host told it, not where torch could run it: a CPU candidate on a GPU host.
    cpu = ns["side_start"]({"side": "candidate", **told}, EGL, 1, 1)
    assert cpu["device"] == "cpu" and cpu["cuda_available"] is True
    _fake_torch(monkeypatch, cuda=False)
    cpu = ns["side_start"]({"side": "candidate", **told}, EGL, 1, 1)
    assert cpu["device"] == "cpu" and cpu["gpu_name"] is None


def test_the_gl_probe_records_why_it_could_not_read(monkeypatch: pytest.MonkeyPatch) -> None:
    mujoco = types.ModuleType("mujoco")

    def no_model(xml: str) -> None:
        raise RuntimeError("gladLoadGL error")

    mujoco.MjModel = types.SimpleNamespace(from_xml_string=no_model)  # type: ignore[attr-defined]
    opengl = types.ModuleType("OpenGL")
    opengl.GL = types.SimpleNamespace()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mujoco", mujoco)
    monkeypatch.setitem(sys.modules, "OpenGL", opengl)
    got = _script_namespace(CLOSED_LOOP_SCRIPT)["gl_strings"]()
    assert got == {
        "gl_vendor": None,
        "gl_renderer": None,
        "gl_unread": "RuntimeError: gladLoadGL error",
    }


def _given_render(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID"):
        monkeypatch.delenv(name, raising=False)
    for name in ("mujoco", "OpenGL", "robosuite", "libero.libero"):
        monkeypatch.delitem(sys.modules, name, raising=False)


def _rollouts_spec(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    return {
        "side": "reference",
        "suites": ["libero_spatial", "libero_object"],
        "threads": 9,
        "seed": 7,
        "episodes_per_task": 10,
        "render": EGL,
        "output_dir": str(tmp_path / "eval"),
        "libero_config_dir": str(tmp_path / "libero"),
        "progress_out": str(tmp_path / "progress.jsonl"),
        "reference_device": "cpu",
        "candidate_device": "cpu",
        **extra,
    }


def test_a_side_whose_torch_lost_the_gpu_stops_before_any_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _given_render(monkeypatch)
    _fake_torch(monkeypatch, cuda=False)
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    ns["gl_strings"] = lambda: {"gl_vendor": None, "gl_renderer": "x", "gl_unread": None}
    ns["subprocess"] = None  # nothing may be started
    with pytest.raises(ns["Stopped"]) as stopped:
        ns["rollouts"](_rollouts_spec(tmp_path, reference_device="cuda"))
    assert "is to run on CUDA, the candidate's device class" in str(stopped.value)
    (line,) = vla_verify.read_progress(tmp_path / "progress.jsonl").records
    assert line["event"] == "side_start" and line["device"] == "cuda"
    assert line["cuda_available"] is False


# ---------------------------------------------------------------------------
# Suites in parallel: one process per suite, merged as one side
# ---------------------------------------------------------------------------


def _info(per_task: list[tuple[str, int, list[bool]]]) -> dict[str, Any]:
    return {
        "per_task": [
            {"task_group": suite, "task_id": task, "metrics": {"successes": successes}}
            for suite, task, successes in per_task
        ]
    }


def _suite_report(suite_tasks: list[tuple[str, int, list[bool]]], **extra: Any) -> dict:
    """A child's report for these (suite, task, successes): what run_child writes."""
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    suites = list(dict.fromkeys(s for s, _, _ in suite_tasks))
    return {
        "device": "cpu",
        "threads": 4,
        "onnx_width": 48,
        "onnx_calls": 10,
        "noise_draws": 30,
        "libero_config": "/c.yaml",
        "argv": {},
        "versions": {"lerobot": "0.7.0"},
        "seconds": 5.0,
        "units": [[s, sorted(t for x, t, _ in suite_tasks if x == s)] for s in suites],
        "episodes": ns["eval_info_episodes"](_info(suite_tasks), SEED),
        **extra,
    }


TASKS = [
    ("libero_spatial", 0, [True, False]),
    ("libero_spatial", 1, [False, True]),
    ("libero_object", 0, [True, True]),
    ("libero_object", 1, [False, False]),
]


def test_merged_children_have_the_list_one_process_gives() -> None:
    """Tasks split across children, each child holding parts of both suites, merge back to
    exactly the list one unsplit process gives: same keys, same order."""
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    one_process = ns["eval_info_episodes"](_info(TASKS), SEED)
    reports = {
        "child-0": _suite_report([TASKS[3], TASKS[0]]),  # object 1 and spatial 0
        "child-1": _suite_report([TASKS[2], TASKS[1]]),  # object 0 and spatial 1
    }
    spec = {"side": "candidate", "suites": ["libero_spatial", "libero_object"], "render": EGL}
    start = {"device": "cpu", "threads_per_child": 4}
    merged = ns["merge_reports"](spec, start, reports, 12.0)
    assert merged["episodes"] == one_process
    keys = {(e["suite"], e["task_id"], e["episode_index"], e["seed"]) for e in merged["episodes"]}
    assert ("libero_object", 1, 1, SEED + 1) in keys and len(keys) == 8
    assert merged["onnx_calls"] == 20 and merged["device"] == "cpu"
    assert merged["noise_draws"] == 60
    assert merged["assignment"] == {
        "child-0": [["libero_object", [1]], ["libero_spatial", [0]]],
        "child-1": [["libero_object", [0]], ["libero_spatial", [1]]],
    }
    assert merged["children"]["child-1"]["threads"] == 4
    assert merged["side_start"] is start and merged["seconds"] == 12.0
    reference = ns["merge_reports"]({**spec, "side": "reference"}, start, reports, 1.0)
    assert reference["onnx_calls"] is None


def test_merged_children_say_the_one_device_their_policies_ran_on_or_none() -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    spec = {"side": "reference", "suites": ["libero_spatial", "libero_object"], "render": EGL}
    start = {"device": "cpu", "threads_per_child": 1}
    # Asked for the CPU, ran on CUDA: the merged report says where it ran, the host compares.
    on_cuda = {"child-0": _suite_report(TASKS[:2], device="cuda")}
    merged = ns["merge_reports"](spec, start, on_cuda, 1.0)
    assert merged["device"] == "cuda" and merged["requested_device"] == "cpu"
    mixed = {
        "child-0": _suite_report(TASKS[:2], device="cuda"),
        "child-1": _suite_report(TASKS[2:], device="cpu"),
    }
    merged = ns["merge_reports"](spec, start, mixed, 1.0)
    assert merged["device"] is None
    assert {n: c["device"] for n, c in merged["child_devices"].items()} == {
        "child-0": "cuda",
        "child-1": "cpu",
    }


@pytest.mark.parametrize(("threads", "children", "each"), [(16, 4, 4), (9, 4, 2), (3, 4, 1)])
def test_threads_are_shared_among_the_suite_processes(
    threads: int, children: int, each: int
) -> None:
    assert _script_namespace(CLOSED_LOOP_SCRIPT)["threads_per_child"](threads, children) == each


@pytest.mark.parametrize(
    ("units", "cpus", "children"),
    [(40, 16, 5), (40, 18, 6), (40, 2, 1), (40, None, 1), (2, 64, 2), (40, 200, 40)],
)
def test_one_child_per_three_cpus(units: int, cpus: int | None, children: int) -> None:
    assert _script_namespace(CLOSED_LOOP_SCRIPT)["child_count"](units, cpus) == children


def test_packing_balances_the_suites_step_limits() -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    units = [(s, t) for s in LIBERO_SUITES for t in range(10)]
    bins = ns["pack_units"](units, STEP_LIMITS, 5)
    assert sorted(u for b in bins for u in b) == sorted(units)  # every unit once
    loads = [sum(STEP_LIMITS[s] for s, _ in b) for b in bins]
    assert sum(loads) == 13800 and max(loads) - min(loads) <= 300
    # heaviest first: the ten libero_10 tasks are spread over all five children
    assert all(sum(1 for s, _ in b if s == "libero_10") == 2 for b in bins)
    # a suite-per-child split would leave one child with 5200 of 13800
    assert max(loads) < 5200


def test_packing_ties_go_to_the_first_child() -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    bins = ns["pack_units"]([("a", 0), ("a", 1), ("a", 2)], {"a": 1}, 2)
    assert bins == [[("a", 0), ("a", 2)], [("a", 1)]]


def test_packing_is_heaviest_first_to_the_least_loaded_by_weight() -> None:
    pack = _script_namespace(CLOSED_LOOP_SCRIPT)["pack_units"]
    # heavy x first: x0 -> 0, x1 -> 1; then y to the lighter: y0 -> 0, y1 -> 1, y2 -> 0;
    # each child's units in the order given
    units = [("x", 0), ("y", 0), ("y", 1), ("y", 2), ("x", 1)]
    assert pack(units, {"x": 3, "y": 1}, 2) == [
        [("x", 0), ("y", 0), ("y", 2)],
        [("y", 1), ("x", 1)],
    ]
    # by weight, not by count: one heavy unit outweighs three light ones
    units = [("x", 0), ("y", 0), ("y", 1), ("y", 2)]
    assert pack(units, {"x": 10, "y": 1}, 2) == [[("x", 0)], [("y", 0), ("y", 1), ("y", 2)]]


def test_the_assignment_weighs_tasks_by_their_suite_s_step_limit() -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    spec = {
        "suites": ["libero_spatial", "libero_10"],
        "tasks_per_suite": {"libero_spatial": 3, "libero_10": 3},
        "step_limits": STEP_LIMITS,
    }
    # 520-step tasks first, then the 280-step ones to whichever child is lighter
    assert ns["assignment"](spec, 6) == {
        "child-0": [["libero_spatial", [2]], ["libero_10", [0, 2]]],
        "child-1": [["libero_spatial", [0, 1]], ["libero_10", [1]]],
    }


def test_the_assignment_groups_tasks_by_suite_in_the_side_s_order() -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    spec = {
        "suites": list(LIBERO_SUITES),
        "tasks_per_suite": {s: 10 for s in LIBERO_SUITES},
        "step_limits": STEP_LIMITS,
        "episodes_per_task": 10,
    }
    plan = ns["assignment"](spec, 16)
    assert list(plan) == [f"child-{k}" for k in range(5)]
    for units in plan.values():
        assert [s for s, _ in units] == [s for s in LIBERO_SUITES if s in dict(units)]
    held = sorted((s, t) for units in plan.values() for s, ids in units for t in ids)
    assert held == sorted((s, t) for s in LIBERO_SUITES for t in range(10))
    budgets = [ns["child_budget"](spec, units) for units in plan.values()]
    assert sum(budgets) == 10 * 13800
    whole = ns["assignment"]({"suites": ["libero_10", "libero_goal"]}, 16)
    assert whole == {"child-0": [["libero_10", None]], "child-1": [["libero_goal", None]]}
    assert ns["child_budget"]({"suites": ["libero_10"]}, [["libero_10", None]]) is None


def test_the_listing_must_give_a_step_limit_per_suite() -> None:
    assert libero_tasks(listing()).step_limits == STEP_LIMITS
    for broken in (None, {**STEP_LIMITS, "libero_10": 0}, {"libero_10": 520}):
        with pytest.raises(ValueError, match="step limit"):
            libero_tasks({**listing(), "step_limits": broken})


def _bounded_sleep(polls: int = 20) -> Callable[[float], None]:
    """A sleep that ends a supervise loop which should have ended already, as a failure."""
    left = [polls]

    def sleep(seconds: float) -> None:
        left[0] -= 1
        if left[0] < 0:
            raise AssertionError(f"supervise polled more than {polls} times")

    return sleep


class _FakeProcess:
    def __init__(self, codes: list[int | None], hang: bool = False) -> None:
        self._codes = codes
        self.terminated = False
        self.killed = False
        self._hang = hang

    def poll(self) -> int | None:
        if self.terminated or self.killed:
            return -15
        return self._codes.pop(0) if len(self._codes) > 1 else self._codes[0]

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        if self._hang and not self.killed:
            raise subprocess.TimeoutExpired(["child"], timeout or 0)
        return -15

    def kill(self) -> None:
        self.killed = True


def _child_popen(started: list[dict[str, Any]], fail: str | None = None) -> Callable[..., Any]:
    """Popen for a child: records its spec and writes the report run_child would write for its
    units (from TASKS); the child named `fail` exits 2 instead and stays the only one done."""

    def popen(argv: list[str], **kwargs: Any) -> _FakeProcess:
        child = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        started.append(child)
        if child["child"] == fail:
            Path(child["report"]).write_text(json.dumps({"error": "boom"}), encoding="utf-8")
            return _FakeProcess([2])
        held = [
            t
            for t in TASKS
            for s, ids in child["units"]
            if t[0] == s and (ids is None or t[1] in ids)
        ]
        report = _suite_report(held, threads=child["threads"])
        Path(child["report"]).write_text(json.dumps(report), encoding="utf-8")
        return _FakeProcess([None] if fail else [0])

    return popen


def test_rollouts_pack_tasks_into_children_and_merge_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _given_render(monkeypatch)
    _fake_torch(monkeypatch, cuda=False)
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    ns["gl_strings"] = lambda: {"gl_vendor": "v", "gl_renderer": "r", "gl_unread": None}
    ns["cpu_count"] = lambda: 12  # four children, one per task here
    ns["memory_bytes"] = lambda: None  # the CPUs alone decide here, not this host's memory
    started: list[dict[str, Any]] = []
    ns["subprocess"] = types.SimpleNamespace(
        Popen=_child_popen(started), STDOUT=-2, TimeoutExpired=subprocess.TimeoutExpired
    )
    ns["time"] = types.SimpleNamespace(monotonic=lambda: 0.0, sleep=_bounded_sleep())
    ns["__file__"] = str(tmp_path / "vla_closed_loop.py")  # the path a child is started with
    supervise, budgets = ns["supervise"], []

    def watched(*args: Any, **kwargs: Any) -> Any:
        budgets.append(kwargs.get("budget"))
        return supervise(*args, **kwargs)

    ns["supervise"] = watched
    spec = _rollouts_spec(
        tmp_path,
        tasks_per_suite={"libero_spatial": 2, "libero_object": 2},
        step_limits={"libero_spatial": 280, "libero_object": 300},
    )
    out = ns["rollouts"](spec)
    assert [c["units"] for c in started] == [
        [["libero_object", [0]]],
        [["libero_object", [1]]],
        [["libero_spatial", [0]]],
        [["libero_spatial", [1]]],
    ]
    # each child's worst case: 1 task × 10 episodes × its suite's step limit
    assert budgets == [{"child-0": 3000, "child-1": 3000, "child-2": 2800, "child-3": 2800}]
    for k, child in enumerate(started):
        assert child["mode"] == "child" and child["child"] == f"child-{k}"
        assert child["threads"] == 2 and child["device"] == "cpu"  # 9 threads // 4 children
        assert child["render"]["variables"] == EGL["variables"] and child["seed"] == 7
        assert Path(child["output_dir"]).parts[-2:] == ("eval", f"child-{k}")
        assert Path(child["libero_config_dir"]).parts[-2:] == ("libero", f"child-{k}")
        assert child["progress_out"] == str(tmp_path / "progress.jsonl")
    assert out["episodes"] == _script_namespace(CLOSED_LOOP_SCRIPT)["eval_info_episodes"](
        _info(TASKS), SEED
    )
    assert out["assignment"] == {c["child"]: c["units"] for c in started}
    assert out["cpu_count"] == 12
    assert out["side_start"]["threads_per_child"] == 2 and out["side_start"]["children"] == 4


def test_a_failed_suite_stops_the_side_naming_it(tmp_path: Path) -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    report = tmp_path / "libero_object.report.json"
    report.write_text(json.dumps({"error": "CUDA out of memory"}), encoding="utf-8")
    running, failed = _FakeProcess([None]), _FakeProcess([1])
    units = [["libero_object", [1, 4]], ["libero_10", [2]]]
    children = {
        "child-0": {"process": running, "report": "/none", "log": "/none", "units": []},
        "child-1": {"process": failed, "report": str(report), "log": "/none", "units": units},
    }
    got = ns["supervise"](children, None, None, "reference", lambda: 0.0, _bounded_sleep())
    assert got == {
        "error": (
            "child-1 (libero_object tasks 1,4; libero_10 tasks 2) failed (exit 1): "
            "CUDA out of memory"
        ),
        "child": "child-1",
        "units": units,
    }
    ns["stop_children"](children, wait_s=1)
    assert running.terminated
    assert not failed.terminated  # it had already exited


def test_a_failed_suite_says_what_its_log_ends_with(tmp_path: Path) -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    log = tmp_path / "suite.log"
    log.write_text("lots\nTraceback ...\nEOFError: input\n", encoding="utf-8")
    refusal_report = tmp_path / "r.json"
    refusal_report.write_text(
        json.dumps({"error": "too long", "refusal": {"kind": "width"}}), encoding="utf-8"
    )
    from_log = ns["child_failure"]("libero_10", {"report": "/none", "log": str(log)}, 1)
    assert from_log["error"].endswith("EOFError: input")
    refused = ns["child_failure"]("libero_10", {"report": str(refusal_report), "log": ""}, 3)
    assert refused["refusal"] == {"kind": "width"}


def test_a_child_that_ignores_terminate_is_killed() -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    stubborn = _FakeProcess([None], hang=True)
    ns["stop_children"]({"s": {"process": stubborn}}, wait_s=1)
    assert stubborn.terminated and stubborn.killed


def test_a_child_failure_makes_the_side_exit_with_the_suite_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _given_render(monkeypatch)
    _fake_torch(monkeypatch, cuda=False)
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    ns["gl_strings"] = lambda: {"gl_vendor": "v", "gl_renderer": "r", "gl_unread": None}
    started: list[dict[str, Any]] = []
    processes: list[_FakeProcess] = []
    popen = _child_popen(started, fail="child-1")

    def recording(argv: list[str], **kwargs: Any) -> _FakeProcess:
        processes.append(popen(argv, **kwargs))
        return processes[-1]

    ns["cpu_count"] = lambda: 6
    ns["memory_bytes"] = lambda: None  # the CPUs alone decide here, not this host's memory
    ns["subprocess"] = types.SimpleNamespace(
        Popen=recording, STDOUT=-2, TimeoutExpired=subprocess.TimeoutExpired
    )
    ns["time"] = types.SimpleNamespace(monotonic=lambda: 0.0, sleep=_bounded_sleep())
    ns["__file__"] = str(tmp_path / "vla_closed_loop.py")
    with pytest.raises(ns["Stopped"]) as stopped:
        ns["rollouts"](_rollouts_spec(tmp_path))
    report = stopped.value.report
    assert report["error"] == "child-1 (libero_object all tasks) failed (exit 2): boom"
    assert report["side_start"]["event"] == "side_start"
    assert report["assignment"] == {
        "child-0": [["libero_spatial", None]],
        "child-1": [["libero_object", None]],
    }
    assert processes[0].terminated  # child-0 was still running


# ---------------------------------------------------------------------------
# The deadline
# ---------------------------------------------------------------------------


def heartbeat_line(
    suite: str,
    steps: int,
    seconds: float,
    *,
    episode_index: int = 0,
    side: str = "reference",
    child: str | None = None,
) -> dict[str, Any]:
    """A heartbeat line; its child is named after its suite unless given."""
    return {
        "side": side,
        "child": child or suite,
        "event": "heartbeat",
        "suite": suite,
        "task_id": 0,
        "episode_index": episode_index,
        "steps": steps,
        "seconds": seconds,
        "max_steps": 520,
    }


def test_child_activity_reads_heartbeats_and_episodes_of_this_side(tmp_path: Path) -> None:
    """Per child, over all its suites: the slowest seconds-per-step of any of them."""
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    progress = tmp_path / "p.jsonl"
    _write_lines(
        progress,
        [
            make_env_line(side="reference"),
            heartbeat_line("libero_goal", 50, 15.0, child="c0"),  # 0.3 s/step
            heartbeat_line("libero_10", 50, 30.0, child="c0"),  # 0.6 s/step, reset included
            {**episode_line("libero_10", 0, 0, steps=100, seconds=35.0), "child": "c0"},
            heartbeat_line("libero_10", 50, 99.0, side="candidate", child="c1"),  # another side
            heartbeat_line("libero_10", 50, 99.0, child="nobody"),  # not a child here
            "garbage",
        ],
    )
    got = ns["child_activity"](str(progress), "reference", ["c0", "c1"])
    assert got["c0"] == {"beats": 3, "episodes": 1, "sps": 0.6}
    assert got["c1"] == {"beats": 0, "episodes": 0, "sps": None}


def test_projection_is_the_child_s_step_budget_at_its_slowest_step() -> None:
    project = _script_namespace(CLOSED_LOOP_SCRIPT)["projection"]
    activity = {"c0": {"episodes": 2, "sps": 0.4}, "c1": {"episodes": 10, "sps": 0.3}}
    got = project(activity, {"c0": 26000, "c1": 28000})
    assert got == {"c0": pytest.approx(26000 * 0.4), "c1": pytest.approx(28000 * 0.3)}
    unknown = {**activity, "c0": {"episodes": 0, "sps": None}}
    assert project(unknown, {"c0": 26000, "c1": 28000}) is None


def test_stall_allowance_has_a_floor_and_grows_with_slow_steps() -> None:
    allow = _script_namespace(CLOSED_LOOP_SCRIPT)["stall_allowance"]
    assert allow({"sps": 0.46}) == 600  # 3 × 50 × 0.46 = 69 s: the floor holds
    assert allow({"sps": 10.0}) == 1500.0
    assert allow({"sps": None}) == 600  # no seconds-per-step known yet: the floor


def test_the_deadline_follows_the_slowest_suite() -> None:
    deadline_from = _script_namespace(CLOSED_LOOP_SCRIPT)["deadline_from"]
    worst, deadline = deadline_from({"libero_spatial": 1000.0, "libero_10": 5000.0})
    assert worst == 5000.0 and deadline == 3 * 5000.0 + 1800


def test_stop_reason_past_the_deadline_and_on_both_stalls() -> None:
    stop = _script_namespace(CLOSED_LOOP_SCRIPT)["stop_reason"]
    beating = {"beats": 5, "episodes": 2, "sps": 0.4, "max_steps": 520}
    silent = {"beats": 0, "episodes": 0, "sps": None, "max_steps": None}
    activity = {"a": beating, "b": dict(beating)}
    expected = {"a": 10, "b": 10}
    recent = {"a": 990.0, "b": 990.0}
    assert stop(activity, recent, ["a", "b"], 3000.0, 1000.0, expected, 3000.0, 1000.0) is None
    past = stop(activity, recent, ["a", "b"], 3000.1, 1000.0, expected, 3000.0, 1000.0)
    assert past["deadline"] == {
        "elapsed_s": 3000.1,
        "episodes_done": {"a": 2, "b": 2},
        "episodes_expected": 20,
        "factor": 3,
        "projected_s": 1000.0,
        "deadline_s": 3000.0,
        "why": "past the deadline",
    }
    # steps: 600 s without a line is allowed (the floor), a moment more is not
    assert (
        stop(activity, {"a": 400.0, "b": 990.0}, ["a"], 1.0, 1000.0, expected, None, None) is None
    )
    steps = stop(activity, {"a": 399.9, "b": 990.0}, ["a"], 1.0, 1000.0, expected, None, None)
    assert steps["deadline"]["stall"] == "steps" and steps["deadline"]["stalled_child"] == "a"
    assert "a reported no env step for 600 s, over the 600 s allowed" in steps["deadline"]["why"]
    # startup: a suite with no heartbeat yet gets STARTUP_S, not the step allowance
    waiting = {"a": silent, "b": beating}
    assert stop(waiting, {"a": 0.0, "b": 1799.0}, ["a"], 1.0, 1800.0, expected, None, None) is None
    startup = stop(waiting, {"a": 0.0, "b": 1800.0}, ["a"], 1.0, 1800.1, expected, None, None)
    assert startup["deadline"]["stall"] == "startup"
    assert "stuck before its first episode" in startup["deadline"]["why"]
    # a finished suite never stalls the side
    assert stop(activity, {"a": 0.0, "b": 0.0}, [], 1.0, 1e9, expected, None, None) is None


class _Timeline:
    """A clock, a sleep and a progress file: lines are written when the clock reaches them,
    and each suite's process exits 0 at its own time (None: never)."""

    def __init__(self, path: Path, lines: list[tuple[float, Any]], ends: dict[str, float | None]):
        self.path, self.now = path, 0.0
        self.pending = sorted(lines, key=lambda x: x[0])
        self.children = {
            suite: {"process": self._process(end), "report": "", "log": ""}
            for suite, end in ends.items()
        }

    def _process(self, end: float | None) -> Any:
        timeline = self

        class Process(_FakeProcess):
            def poll(self) -> int | None:
                if self.terminated or self.killed:
                    return -15
                return 0 if end is not None and timeline.now >= end else None

        return Process([None])

    def clock(self) -> float:
        while self.pending and self.pending[0][0] <= self.now:
            _write_lines(self.path, [self.pending.pop(0)[1]])
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.now > 1e6:
            raise AssertionError("the timeline ran past its end without supervise returning")


def _episodes_of(suite: str, starts_at: float, durations: list[tuple[float, int, bool]]) -> list:
    """Heartbeats every 50 steps and an episode line, back to back, per (seconds, steps, ok)."""
    lines: list[tuple[float, Any]] = []
    t = starts_at
    for index, (seconds, steps, ok) in enumerate(durations):
        for beat in range(50, steps + 1, 50):
            at = seconds * beat / steps
            lines.append((t + at, heartbeat_line(suite, beat, at, episode_index=index)))
        lines.append(
            (t + seconds, {**episode_line(suite, 0, index, steps=steps, seconds=seconds,
                                          success=ok, max_steps=520), "child": suite})
        )  # fmt: skip
        t += seconds
    return lines


def _supervise(timeline: _Timeline, episodes: dict[str, int], limits: dict[str, int]) -> Any:
    """supervise over the timeline's children (named after their one suite each), each with
    `episodes[child]` episodes of step limit `limits[child]`."""
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    return ns["supervise"](
        timeline.children,
        episodes,
        str(timeline.path),
        "reference",
        timeline.clock,
        timeline.sleep,
        poll_s=5.0,
        budget={child: count * limits[child] for child, count in episodes.items()},
    )


def test_fast_early_successes_then_long_healthy_episodes_are_not_stopped(tmp_path: Path) -> None:
    """Codex's first input: two 35 s successes, then episodes that run to the 520-step limit at
    127 s each (the slowest the diagnosis measured) -- a healthy suite, never stopped."""
    durations = [(35.0, 100, True)] * 2 + [(127.0, 520, False)] * 18
    end = 20.0 + 2 * 35.0 + 18 * 127.0
    timeline = _Timeline(
        tmp_path / "p.jsonl", _episodes_of("libero_10", 20.0, durations), {"libero_10": end}
    )
    assert _supervise(timeline, {"libero_10": 20}, STEP_LIMITS) is None
    assert timeline.now >= end


def test_a_child_hung_before_its_first_episode_is_stopped_as_startup(tmp_path: Path) -> None:
    """Codex's second input: one suite runs, the other never reports a step."""
    healthy = _episodes_of("libero_goal", 15.0, [(45.0, 150, True)] * 60)
    timeline = _Timeline(tmp_path / "p.jsonl", healthy, {"libero_goal": None, "libero_10": None})
    got = _supervise(timeline, {"libero_goal": 100, "libero_10": 100}, STEP_LIMITS)
    assert got["deadline"]["stall"] == "startup"
    assert got["deadline"]["stalled_child"] == "libero_10"
    assert 1800.0 < timeline.now <= 1805.0


def test_a_suite_that_stops_stepping_is_stopped(tmp_path: Path) -> None:
    """Codex's third input: heartbeats, then nothing."""
    lines = _episodes_of("libero_object", 15.0, [(45.0, 150, True)] * 3)
    lines.append((150.0 + 30.0, heartbeat_line("libero_object", 50, 30.0, episode_index=3)))
    timeline = _Timeline(tmp_path / "p.jsonl", lines, {"libero_object": None})
    got = _supervise(timeline, {"libero_object": 100}, STEP_LIMITS)
    assert got["deadline"]["stall"] == "steps"
    assert 180.0 + 600.0 < timeline.now <= 180.0 + 605.0


def test_the_deadline_fires_when_time_outruns_the_worst_case(tmp_path: Path) -> None:
    """Steps keep coming, but between episodes time goes somewhere the steps do not show."""
    lines: list[tuple[float, Any]] = []
    t = 0.0
    for index in range(10):
        t += 500.0  # 500 s outside any episode, under the 600 s stall floor
        for beat in (50, 100):
            line = {**heartbeat_line("a", beat, beat * 0.2, episode_index=index), "max_steps": 100}
            lines.append((t + beat * 0.2, line))
        t += 20.0
        episode = episode_line("a", 0, index, steps=100, seconds=20.0, max_steps=100)
        lines.append((t, {**episode, "child": "a"}))
    timeline = _Timeline(tmp_path / "p.jsonl", lines, {"a": None})
    got = _supervise(timeline, {"a": 10}, {"a": 100})
    deadline = got["deadline"]
    assert deadline["why"] == "past the deadline"
    # worst case: 10 episodes × 100 steps × 0.2 s/step = 200 s; 3× that + 1800 s = 2400 s
    assert deadline["projected_s"] == pytest.approx(200.0)
    assert deadline["deadline_s"] == pytest.approx(2400.0)
    assert 2400.0 < timeline.now <= 2405.0


def test_the_deadline_grows_as_slower_steps_arrive(tmp_path: Path) -> None:
    """Fast steps first, slow steps later: the deadline follows the slowest, never the first."""
    heartbeat = {**heartbeat_line("a", 50, 5.0), "max_steps": 100}  # 0.1 s/step
    slow = {**heartbeat_line("a", 50, 25.0, episode_index=1), "max_steps": 100}  # 0.5 s/step
    lines = [(5.0, heartbeat), (400.0, slow)] + [
        (400.0 + 500.0 * k, {**slow, "steps": 50, "episode_index": 2 + k}) for k in range(1, 10)
    ]
    timeline = _Timeline(tmp_path / "p.jsonl", lines, {"a": None})
    got = _supervise(timeline, {"a": 10}, {"a": 100})
    # at 0.1 s/step the deadline was 3 × 100 + 1800 = 2100 s; at 0.5 it is 3 × 500 + 1800 = 3300
    assert got["deadline"]["deadline_s"] == pytest.approx(3300.0)
    assert 3300.0 < timeline.now <= 3305.0


def test_supervise_without_expected_counts_has_no_deadline(tmp_path: Path) -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    clock = iter([0.0, 1.0, 1e9])
    process = _FakeProcess([None, 0])
    got = ns["supervise"](
        {"a": {"process": process, "report": "", "log": ""}},
        None,
        None,
        "reference",
        lambda: next(clock),
        _bounded_sleep(),
    )
    assert got is None


def test_the_deadline_reason_the_manifest_gives() -> None:
    stop = {
        "elapsed_s": 27000.0,
        "episodes_done": {"libero_spatial": 70, "libero_object": 50},
        "episodes_expected": 400,
        "factor": 3,
        "projected_s": 9000.0,
        "deadline_s": 27000.0,
        "why": "past the deadline",
    }
    assert vla_verify.deadline_reason(stop) == (
        "stopped at 7.5 h: every episode run to its step limit projected 2.5 h at worst, and the "
        "deadline is 7.5 h (3x that, plus the startup allowance); 120 of 400 done "
        "(past the deadline)"
    )
    early = {**stop, "projected_s": None, "deadline_s": None, "why": "x stalled"}
    assert "no projection yet" in vla_verify.deadline_reason(early)


def test_a_side_stopped_at_its_deadline_says_so(tmp_path: Path) -> None:
    stop = {
        "elapsed_s": 27000.0,
        "episodes_done": {"libero_spatial": 70, "libero_object": 50},
        "episodes_expected": 400,
        "factor": 3,
        "projected_s": 9000.0,
        "deadline_s": 27000.0,
        "why": "past the deadline",
    }
    inner = sim_handler(*_closed_loop(0))

    def handler(spec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if spec["mode"] == "rollouts" and spec["side"] == "reference":
            inner(spec)  # its side_start line
            return 1, {"error": "deadline", "deadline": stop, "side_start": start_line()}
        return inner(spec)

    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), FakeEnv("vla-sim", handler)))
    assert result.status is Status.FAILED_HARNESS
    closed = result.manifest["closed_loop"]
    assert closed["stopped_by"] == "deadline" and closed["deadline"] == stop
    assert closed["reason"].startswith("stopped at 7.5 h: every episode run to its step limit")


def test_the_rollouts_spec_carries_the_devices_and_task_counts(tmp_path: Path) -> None:
    ref, cand = _closed_loop(0)
    sim = FakeEnv("vla-sim", sim_handler(ref, cand, tasks=listing(cuda=True)))
    run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    for spec in sim.specs[1:]:
        assert spec["reference_device"] == spec["candidate_device"] == "cpu"
        assert "cuda_expected" not in spec
        assert spec["tasks_per_suite"] == {suite: TASKS_PER_SUITE for suite in LIBERO_SUITES}
        assert spec["step_limits"] == STEP_LIMITS


def test_progress_lines_are_one_write_each_and_bounded(tmp_path: Path) -> None:
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    path = tmp_path / "p.jsonl"
    ns["append_progress"](str(path), {"side": "a", "n": 1})
    ns["append_progress"](str(path), {"side": "b", "n": 2})
    assert path.read_text(encoding="utf-8").splitlines() == [
        '{"side": "a", "n": 1}',
        '{"side": "b", "n": 2}',
    ]
    with pytest.raises(ValueError, match="kept under 4096"):
        ns["append_progress"](str(path), {"side": "x" * 5000})


# ---------------------------------------------------------------------------
# The rendered camera size: what the checkpoint declares
# ---------------------------------------------------------------------------


def test_declared_camera_shapes_reads_visual_features_channels_first() -> None:
    shapes = vla_verify.declared_camera_shapes
    smolvla = {
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [8]},
            "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
            "observation.images.camera2": {"type": "VISUAL", "shape": [3, 256, 256]},
        }
    }
    assert shapes(smolvla) == [[3, 256, 256], [3, 256, 256]]
    groot = {"input_features": {"wrist": {"type": "VISUAL", "shape": [256, 256, 3]}}}
    assert shapes(groot) == [[3, 256, 256]]
    # height x width x channels for a gray camera too; a channels-first gray one stays as it is
    assert shapes({"input_features": {"a": {"type": "VISUAL", "shape": [224, 160, 1]}}}) == [
        [1, 224, 160]
    ]
    assert shapes({"input_features": {"a": {"type": "VISUAL", "shape": [1, 224, 160]}}}) == [
        [1, 224, 160]
    ]
    # a channels-first camera three pixels wide is not turned around
    assert shapes({"input_features": {"a": {"type": "VISUAL", "shape": [3, 224, 3]}}}) == [
        [3, 224, 3]
    ]
    # a 3 x 3 x 3 camera is read channels first, as LeRobot lists its own features
    assert shapes({"input_features": {"a": {"type": "VISUAL", "shape": [3, 3, 3]}}}) == [[3, 3, 3]]
    assert shapes({"input_features": {"s": {"type": "STATE", "shape": [8]}}}) is None
    assert shapes({"type": "smolvla"}) is None
    assert shapes(None) is None


def test_observation_hw_reads_one_size_for_every_camera() -> None:
    hw = vla_verify.observation_hw
    assert hw([[3, 256, 256], [3, 256, 256]]) == [256, 256]
    assert hw([[3, 256, 320]]) == [256, 320]
    assert hw([[3, 256, 256], [3, 224, 224]]) is None
    assert hw([[3, 256]]) is None
    assert hw([[3, 256, True]]) is None
    assert hw([[3, 0, 256]]) is None
    assert hw([]) is None
    assert hw(None) is None


def test_a_smolvla_closed_loop_renders_at_the_size_its_checkpoint_declares(
    tmp_path: Path,
) -> None:
    """smolvla_libero declares [3, 256, 256] cameras; LeRobot's LIBERO env renders 360 x 360
    unless told, which lerobot-eval's channels-only camera check let through."""
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    result = vla_verify.run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert rollouts and all(s["observation_hw"] == [256, 256] for s in rollouts)
    assert result.manifest["closed_loop"]["protocol"]["observation_hw"] == [256, 256]
    assert not any("camera size" in t for t in result.manifest["limitations"])


def test_a_policy_without_one_declared_size_renders_at_lerobots_default_and_says_so(
    tmp_path: Path,
) -> None:
    features = {
        "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
        "observation.images.camera2": {"type": "VISUAL", "shape": [3, 224, 224]},
    }
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    tree = make_tree(tmp_path, input_features=features)
    result = vla_verify.run_vla_verify(request(tree, ok_offline(), sim))
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert rollouts and all("observation_hw" not in s for s in rollouts)
    assert "observation_hw" not in result.manifest["closed_loop"]["protocol"]
    assert any(
        "declares no single camera size" in t and "LeRobot's default" in t
        for t in result.manifest["limitations"]
    )


def test_the_rendered_size_is_in_the_key_none_when_not_set(tmp_path: Path) -> None:
    from test_vla_reference_cache import _fields, _policy

    policy = _policy(tmp_path)
    plain = _fields(policy)
    assert plain["protocol"]["observation_hw"] is None
    assert _fields(policy, protocol={"observation_hw": None}) == plain
    sized = _fields(policy, protocol={"observation_hw": [256, 256]})
    assert sized["protocol"]["observation_hw"] == [256, 256]
    assert vla_verify.reference_key(sized) != vla_verify.reference_key(plain)
    other = _fields(policy, protocol={"observation_hw": [224, 224]})
    assert vla_verify.reference_key(other) != vla_verify.reference_key(sized)


def _run_child_argv(tmp_path: Path, monkeypatch, **spec: Any) -> list[list[str]]:
    """run_child with the rendering, LIBERO's config, torch and lerobot-eval faked: the argv
    each lerobot-eval run was given."""
    seen: list[list[str]] = []

    def main() -> None:
        seen.append(list(sys.argv))
        out = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir="))
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "eval_info.json").write_text("{}", encoding="utf-8")

    eval_mod = types.ModuleType("lerobot.scripts.lerobot_eval")
    eval_mod.main = main  # type: ignore[attr-defined]
    _run_child(tmp_path, monkeypatch, eval_mod, observe=False, **spec)
    return seen


def _run_child(
    tmp_path: Path, monkeypatch, eval_mod: Any, observe: bool = True, **spec: Any
) -> dict[str, Any]:
    """run_child of a reference side asked for the CPU, against stand-ins for torch and
    LeRobot: `eval_mod` is lerobot_eval; its main runs each suite."""
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    ns["choose_render"] = lambda given: {"variables": {}}
    ns["write_libero_config"] = lambda directory: str(directory)
    ns["eval_info_episodes"] = lambda info, seed: []
    ns["versions"] = lambda: {}
    torch = types.SimpleNamespace(set_num_threads=lambda n: None)
    scripts = types.ModuleType("lerobot.scripts")
    scripts.lerobot_eval = eval_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "lerobot", types.ModuleType("lerobot"))
    monkeypatch.setitem(sys.modules, "lerobot.scripts", scripts)
    monkeypatch.setitem(sys.modules, "lerobot.scripts.lerobot_eval", eval_mod)
    modeling = types.ModuleType("lerobot.policies.smolvla.modeling_smolvla")
    smolvla = types.ModuleType("lerobot.policies.smolvla")
    smolvla.modeling_smolvla = modeling  # type: ignore[attr-defined]
    policies = types.ModuleType("lerobot.policies")
    policies.smolvla = smolvla  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lerobot.policies", policies)
    monkeypatch.setitem(sys.modules, "lerobot.policies.smolvla", smolvla)
    monkeypatch.setitem(sys.modules, "lerobot.policies.smolvla.modeling_smolvla", modeling)
    ns["seed_episode_noise"] = lambda lerobot_eval, modeling: {"draws": 0}
    if not observe:
        ns["observe_policy_device"] = lambda lerobot_eval, seen: None
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    return ns["run_child"](
        {
            "render": None,
            "libero_config_dir": str(tmp_path / "cfg"),
            "device": "cpu",
            "threads": 1,
            "side": "reference",
            "policy": str(tmp_path / "policy"),
            "units": [["libero_spatial", None], ["libero_10", [0, 2]]],
            "output_dir": str(tmp_path / "out"),
            "episodes_per_task": 10,
            "seed": 0,
            "rename_map": {},
            **spec,
        }
    )


def test_a_child_tells_lerobot_eval_the_declared_camera_size(tmp_path: Path, monkeypatch) -> None:
    seen = _run_child_argv(tmp_path, monkeypatch, observation_hw=[256, 224])
    assert len(seen) == 2
    for argv in seen:
        assert "--env.observation_height=256" in argv
        assert "--env.observation_width=224" in argv


def test_a_child_without_a_size_keeps_lerobots_default(tmp_path: Path, monkeypatch) -> None:
    for spec in ({}, {"observation_hw": None}):
        seen = _run_child_argv(tmp_path, monkeypatch, **spec)
        assert seen and not any(a.startswith("--env.observation_") for v in seen for a in v)


# ---------------------------------------------------------------------------
# A resolved success drop is said loudly; the gate alone decides the status
# ---------------------------------------------------------------------------


def test_a_resolved_success_drop_is_said_loudly_and_leaves_the_status_alone(
    tmp_path: Path,
) -> None:
    from litetune.metrics import COST_RESOLVED

    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(100)))
    result = vla_verify.run_vla_verify(
        request(make_tree(tmp_path), ok_offline(), sim, max_conversion_cost=0.9)
    )
    drop = result.manifest["closed_loop"]["success_drop"]
    assert drop["resolved"] and drop["value"] == pytest.approx(0.25)
    assert result.status is Status.PASSED
    (loud,) = [t for t in result.manifest["limitations"] if t.startswith(COST_RESOLVED)]
    assert loud.startswith(
        f"{COST_RESOLVED}: ONNX fp32 loses 0.2500 of LIBERO task success (95 % interval [+"
    )
    assert "100 discordant" in loud and "not a drop-in replacement" in loud
    lines = vla_verify.summarise(result.manifest)
    assert lines[1] == f"  ⚠ {loud}"
    assert f"  note: {loud}" not in lines


def test_a_resolved_success_gain_is_not_warned_about(tmp_path: Path) -> None:
    from litetune.metrics import COST_RESOLVED

    reference, candidate = _closed_loop(100)
    sim = FakeEnv("vla-sim", sim_handler(candidate, reference))
    result = vla_verify.run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    drop = result.manifest["closed_loop"]["success_drop"]
    assert drop["resolved"] and drop["value"] < 0
    assert not [t for t in result.manifest["limitations"] if t.startswith(COST_RESOLVED)]


def test_the_candidate_is_named_by_format_and_recipe() -> None:
    label = vla_verify.candidate_label
    assert label({"format": "litert", "recipe": "int4"}) == "LiteRT int4"
    assert label({"format": "onnx", "recipe": "fp32"}) == "ONNX fp32"
    assert label({}) == "the converted policy of unknown recipe"


def test_a_closed_loop_that_cannot_run_here_is_not_run_whatever_its_cameras_are_named(
    tmp_path: Path,
) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    tree = make_tree(tmp_path, camera_keys=["observation.images.top", "observation.images.wrist"])
    result = run_vla_verify(request(tree, ok_offline(), sim, platform="darwin"))
    assert result.status is Status.UNMEASURED
    assert result.manifest["closed_loop"]["status"] == "not_run"
    assert vla_verify.CAMERA_CHECK not in outcomes(result.manifest)


def test_unmatched_cameras_carry_the_limitations_every_missing_closed_loop_carries(
    tmp_path: Path,
) -> None:
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0)))
    tree = make_tree(tmp_path, camera_keys=["observation.images.top", "observation.images.wrist"])
    result = run_vla_verify(request(tree, ok_offline(), sim))
    for text in vla_verify.LIMITATIONS[2:]:
        assert text in result.manifest["limitations"]


# -- the closed loop in a container (`litetune.container`) ----------------------------------------


def _smoke(reference_finishes: bool = True, candidate_finishes: bool = True):
    keys = [(s, 0, 0) for s in LIBERO_SUITES]
    return (
        episodes({k: reference_finishes for k in keys}),
        episodes({k: candidate_finishes and k[0] != "libero_10" for k in keys}),
    )


def _in_container(
    tmp_path: Path, monkeypatch, handler, tree_root: Path | None = None, **overrides: Any
):
    from test_container import FakeDocker

    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    fake = FakeDocker()
    inside = FakeEnv("vla-sim", handler)
    mounts: list[list[tuple[str, bool]]] = []

    def entry(rest, made):
        if rest[0] == "provision":
            answer = {"ready": True, "identity": "simid", "machine": "aarch64", "versions": {}}
            return subprocess.CompletedProcess(rest, 0, json.dumps(answer), "")
        assert rest[:3] == ["run", "vla-sim", "--"], rest
        mounts.append(made["mounts"])
        return inside.run(rest[3:])

    fake.entry = entry
    fields = {"sim_env": None, "platform": "darwin", "docker": fake.docker, **overrides}
    tree = make_tree(tree_root or tmp_path)
    return request(tree, ok_offline(), **fields), inside, mounts, fake


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_on_a_mac_with_docker_the_closed_loop_runs_the_smoke_protocol(tmp_path, monkeypatch):
    req, inside, mounts, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    result = run_vla_verify(req)
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "smoke", closed.get("reason")
    assert closed["protocol"]["protocol"] == "smoke" and closed["episodes"] == 4
    assert closed["finished"] == {"reference": 4, "candidate": 3}
    assert "success" not in closed and "success_drop" not in closed
    rollouts = [s for s in inside.specs if s["mode"] == "rollouts"]
    assert {s["side"] for s in rollouts} == {"reference", "candidate"}
    for spec in rollouts:
        assert spec["episodes_per_task"] == 1
        assert set(spec["tasks_per_suite"].values()) == {1}
    (gate,) = [g for g in result.manifest["gates"] if g["name"] == "conversion_cost"]
    assert gate["outcome"] == Outcome.UNCHECKED.value and gate["detail"] == vla_verify.SMOKE_GATE
    assert vla_verify.SMOKE_LIMITATION in result.manifest["limitations"]
    assert result.status is Status.UNMEASURED
    container_record = result.manifest["container"]
    assert container_record["platform"] == "linux/arm64" and container_record["emulated"] is False
    lines = "\n".join(vla_verify.summarise(result.manifest))
    assert "smoke protocol in a linux/arm64 container" in lines
    assert "libero_10 task 0" in lines and "candidate did not finish" in lines
    assert "success" not in lines.lower().split("smoke")[1], "never a success rate"
    assert not any(line.rstrip().endswith("—") for line in lines.splitlines())
    assert "closed loop: smoke" not in lines, "the smoke lines say it, once"
    work = str(tmp_path / "cache" / "container-work")
    for one in mounts:
        # One written folder, the run's own; the reference and hub caches stay the host's.
        (written,) = [f for f, ro in one if not ro]
        assert Path(written).parent == Path(work)
        assert not any(f.startswith(str(tmp_path / "hub")) for f, _ in one)
        assert not any(f == str(Path.home()) for f, _ in one)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_relative_paths_reach_the_container_as_absolute_ones(tmp_path, monkeypatch):
    # The container starts in its own working folder: a relative path names nothing there.
    req, inside, mounts, _ = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    monkeypatch.chdir(tmp_path)
    req = replace(
        req,
        model=Path(os.path.relpath(req.model, tmp_path)),
        reference=Path(os.path.relpath(req.reference, tmp_path)),
    )
    result = run_vla_verify(req)
    assert result.manifest["closed_loop"]["status"] == "smoke"
    for spec in inside.specs:
        assert Path(spec["policy"]).is_absolute()
        for key in ("onnx", "litert"):
            if key in spec:
                assert Path(spec[key]).is_absolute(), (key, spec[key])


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_the_closed_loop_in_a_container_gets_the_cpus_of_dockers_machine(tmp_path, monkeypatch):
    monkeypatch.setattr(vla_verify._os, "cpu_count", lambda: 32)
    req, inside, *_ = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    result = run_vla_verify(req)
    rollouts = [s for s in inside.specs if s["mode"] == "rollouts"]
    assert rollouts and {s["threads"] for s in rollouts} == {6}
    assert result.manifest["threads"]["closed_loop"] == {"count": 6, "from": "docker info"}


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_threshold_cannot_be_applied_to_a_smoke_run(tmp_path, monkeypatch):
    req, *_ = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()), max_conversion_cost=0.1)
    result = run_vla_verify(req)
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[vla_verify.GATE_CHECK] == Outcome.UNCHECKED.value


def test_the_smoke_reference_has_its_own_cache_key(tmp_path, monkeypatch):
    protocol = {"suites": list(LIBERO_SUITES), "episodes_per_task": 10}
    listed = vla_verify.LiberoTasks(
        tasks={s: ((0, "x", 3), (1, "y", 3)) for s in LIBERO_SUITES}, width=48, max_length=48
    )
    policy = tmp_path / "policy"
    policy.mkdir()
    (policy / vla_verify.POLICY_CONFIG).write_text("{}")
    (policy / vla_verify.POLICY_WEIGHTS).write_bytes(b"w")
    common = dict(
        policy=policy,
        processors=(),
        listed=listed,
        listing_versions={},
        render={},
        sim_env=FakeEnv("vla-sim", lambda spec: (0, None)),
        device="cpu",
        threads_per_child=4,
        listing_gl={},
        assets_sha256=None,
    )
    full = vla_verify.reference_key_fields(protocol=protocol, **common)
    assert "name" not in full["protocol"], "the full protocol's key is what it was"
    smoke = vla_verify.reference_key_fields(
        protocol={**protocol, "episodes_per_task": 1, "protocol": "smoke"},
        **{**common, "listed": listed.first(1)},
    )
    assert smoke["protocol"]["name"] == "smoke" and smoke != full


def test_no_docker_keeps_the_linux_only_reason_and_says_why_there_is_no_container(tmp_path):
    tree = make_tree(tmp_path)
    result = run_vla_verify(request(tree, ok_offline(), sim_env=None, platform="darwin"))
    reason = result.manifest["closed_loop"]["reason"]
    assert result.manifest["closed_loop"]["status"] == "not_run"
    assert "Linux only" in reason and "there is no docker command" in reason


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_container_that_cannot_start_leaves_the_offline_result_with_dockers_words(
    tmp_path, monkeypatch
):
    req, _, _, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    fake.unshared.add(os.path.abspath(req.model))
    result = run_vla_verify(req)
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "not_run" and "not shared" in closed["reason"]
    assert result.status is Status.UNMEASURED
    assert result.manifest["offline"]["status"] == "measured"
    # Named before the environment, the long half: nothing was provisioned.
    assert not [c for c in fake.containers.values() if "provision" in c["command"]]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_work_folder_docker_does_not_share_falls_back_and_the_loop_runs(tmp_path, monkeypatch):
    req, _, _, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    fake.unshared.add(str(containers.work_root()))
    result = run_vla_verify(req)
    fallback = tmp_path / "home" / "Library" / "Caches" / "litetune" / containers.WORK_FOLDER
    assert result.manifest["container"]["work_folder"] == "user-caches"
    loops = [c for c in fake.containers.values() if "vla_libero" in " ".join(c["command"])]
    assert loops, "the closed loop ran"
    probes = [
        c
        for c in fake.containers.values()
        if c["command"][:2] == ["sh", "-c"] and str(fallback) in c["command"]
    ]
    assert len(probes) == 1, "the work folder is probed once a run"
    for c in loops:
        (written,) = [f for f, ro in c["mounts"] if not ro]
        assert Path(written).parent == fallback


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_no_shared_work_folder_is_named_before_provisioning_and_the_offline_result_stands(
    tmp_path, monkeypatch
):
    req, _, _, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    fallback = tmp_path / "home" / "Library" / "Caches" / "litetune" / containers.WORK_FOLDER
    fake.unshared |= {str(containers.work_root()), str(fallback)}
    result = run_vla_verify(req)
    closed = result.manifest["closed_loop"]
    assert result.status is Status.UNMEASURED and "LITETUNE_CACHE_DIR" in closed["reason"]
    assert closed["status"] == "not_run" and result.manifest["offline"]["status"] == "measured"
    assert not [c for c in fake.containers.values() if "provision" in c["command"]]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_policy_in_the_hub_cache_mounts_its_repository_and_nothing_else_of_it(
    tmp_path, monkeypatch
):
    repo = tmp_path / "hub" / "models--lerobot--smolvla_libero"
    other = tmp_path / "hub" / "models--someone--private"
    (other / "blobs").mkdir(parents=True)
    (other / "blobs" / "secret").write_text("private weights")
    req, _, mounts, fake = _in_container(
        tmp_path, monkeypatch, sim_handler(*_smoke()), tree_root=repo / "snapshots" / "rev"
    )
    result = run_vla_verify(req)
    assert result.manifest["closed_loop"]["status"] == "smoke"
    every = {f for c in fake.containers.values() for f, _ in c["mounts"]}
    assert str(repo) in every
    assert not any(f.startswith(str(other)) or f == str(tmp_path / "hub") for f in every)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_without_auto_provisioning_an_environment_already_built_is_used(tmp_path, monkeypatch):
    req, _, _, fake = _in_container(
        tmp_path, monkeypatch, sim_handler(*_smoke()), auto_provision=False
    )
    from litetune import container as containers_module

    tag = containers_module.image_tag(
        containers_module.dockerfile(containers_module.envs.VLA_SIM.system_requirements, False),
        "arm64",
    )
    fake.images[tag] = "sha256:there arm64"
    result = run_vla_verify(req)
    assert result.manifest["closed_loop"]["status"] == "smoke", result.manifest["closed_loop"]
    asked = [c["command"] for c in fake.containers.values() if "provision" in c["command"]]
    assert asked and all("--check" in c for c in asked), "only asked, never built"
    assert not [c for c in fake.calls if c[1] == "build"]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_without_auto_provisioning_a_missing_image_is_named_and_never_built(tmp_path, monkeypatch):
    req, _, _, fake = _in_container(
        tmp_path, monkeypatch, sim_handler(*_smoke()), auto_provision=False
    )
    result = run_vla_verify(req)
    assert result.status is Status.UNMEASURED
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "not_run" and "is not built" in closed["reason"]
    assert not [c for c in fake.calls if c[1] == "build"]


def test_the_smoke_protocol_counts_its_own_episodes():
    keys = {(s, 0, 0, SEED) for s in LIBERO_SUITES}
    report = {
        "episodes": [
            {"suite": s, "task_id": 0, "episode_index": 0, "seed": SEED, "success": True}
            for s in LIBERO_SUITES
        ]
    }
    per_suite = vla_verify.SMOKE_PROTOCOL.per_suite
    assert vla_verify.protocol_problem(report, "reference", keys, per_suite) is None
    assert "not 400" in str(vla_verify.protocol_problem(report, "reference", keys))


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_script_is_written_over_a_link_a_container_planted_never_through_it(tmp_path):
    victim = tmp_path / "victim.py"
    victim.write_text("host's own")
    work = tmp_path / "work"
    work.mkdir()
    (work / "side.py").symlink_to(victim)
    (work / "side.json").symlink_to(victim)
    env = FakeEnv("vla-sim", lambda spec: (0, {"ok": True}))
    vla_verify.run_script(env, "print('x')", {"mode": "tasks"}, work, "side", 60)
    assert victim.read_text() == "host's own"
    assert not (work / "side.py").is_symlink() and (work / "side.py").read_text() == "print('x')"


class _UnsaidStart:
    """A stage env whose docker could not say whether it started the container, after the
    script ran (`writes`) or without it."""

    name = "vla-sim"

    def __init__(self, writes: bool):
        self.writes = writes

    def run(self, args, timeout=None, env=None):
        spec = json.loads(Path(args[-1]).read_text())
        if self.writes:
            Path(spec["report"]).write_text('{"ok": true, "tasks": ["t"]}')
        proc = subprocess.CompletedProcess(args, 3, "", "the script's own stderr")
        raise containers.ContainerError("docker did not say whether the container started", proc)


def test_a_start_docker_could_not_vouch_for_counts_when_the_script_reported(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "side.out").write_text('{"ok": true, "stale": true}')
    ran = vla_verify.run_script(_UnsaidStart(True), "x", {"mode": "tasks"}, work, "side", 60)
    assert not ran.container_failed and ran.report == {"ok": True, "tasks": ["t"]}
    assert ran.failure is not None and "exited 3" in ran.failure
    unsaid = vla_verify.run_script(_UnsaidStart(False), "x", {"mode": "tasks"}, work, "side", 60)
    assert unsaid.container_failed and "did not say whether" in (unsaid.failure or "")
    assert unsaid.report == {}, "the earlier run's report is not this run's"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_report_the_container_left_as_a_link_is_not_read(tmp_path):
    secret = tmp_path / "secret.json"
    secret.write_text('{"ok": true, "planted": true}')
    work = tmp_path / "work"
    work.mkdir()

    def plant(spec):
        Path(spec["report"]).symlink_to(secret)
        return 0, None

    env = FakeEnv("vla-sim", plant)
    run = vla_verify.run_script(env, "x", {"mode": "tasks"}, work, "side", 60)
    assert "planted" not in run.report
    assert run.failure is not None and "could not be read" in run.failure


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_an_environment_the_container_cannot_provision_leaves_the_offline_result(
    tmp_path, monkeypatch
):
    req, _, _, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    fake.entry = lambda rest, made: subprocess.CompletedProcess(rest, 1, "", "no network")
    result = run_vla_verify(req)
    closed = result.manifest["closed_loop"]
    assert result.status is Status.UNMEASURED and closed["status"] == "not_run"
    assert result.manifest["offline"]["status"] == "measured"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_listing_container_docker_cannot_create_leaves_the_offline_result(tmp_path, monkeypatch):
    req, _, _, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    provisioned = fake.entry

    def entry(rest, made):
        answer = provisioned(rest, made)
        # Provisioned; the next container, the task listing's, docker refuses to create.
        fake.create_fails = "docker: Error response from daemon: no space left on device"
        return answer

    fake.entry = entry
    result = run_vla_verify(req)
    closed = result.manifest["closed_loop"]
    assert result.status is Status.UNMEASURED and closed["status"] == "not_run"
    assert "no space left" in closed["reason"]
    assert result.manifest["offline"]["status"] == "measured"


def _failing_after(fake, script: str, **failure: str):
    """Docker fails (`create_fails`, `start_fails`) from the container after `script`'s on."""
    inner = fake.entry

    def entry(rest, made):
        answer = inner(rest, made)
        if any(str(a).endswith(f"{script}.py") for a in rest):
            for name, said in failure.items():
                setattr(fake, name, said)
        return answer

    fake.entry = entry


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
def test_a_listing_container_docker_cannot_start_leaves_the_offline_result(tmp_path, monkeypatch):
    req, _, _, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    provisioned = fake.entry

    def entry(rest, made):
        answer = provisioned(rest, made)
        if rest[0] == "provision":  # the next container, the listing's, docker cannot start
            fake.start_fails = "Error response from daemon: failed to create task: runc failed"
        return answer

    fake.entry = entry
    result = run_vla_verify(req)
    closed = result.manifest["closed_loop"]
    assert result.status is Status.UNMEASURED and closed["status"] == "not_run"
    assert "listing LIBERO's tasks" in closed["reason"]
    assert "did not start the step's container" in closed["reason"]
    assert result.manifest["offline"]["status"] == "measured"


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
@pytest.mark.parametrize("failure", ["create_fails", "start_fails"])
def test_a_first_rollout_docker_cannot_run_leaves_the_offline_result(
    tmp_path, monkeypatch, failure
):
    req, _, _, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    _failing_after(fake, "vla_libero_tasks", **{failure: "Error response from daemon: no space"})
    result = run_vla_verify(req)
    closed = result.manifest["closed_loop"]
    assert result.status is Status.UNMEASURED and closed["status"] == "not_run"
    assert closed["reason"].startswith("reference: ")
    assert result.manifest["offline"]["status"] == "measured"


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
def test_a_candidate_docker_cannot_run_after_a_reference_that_ran_is_a_harness_failure(
    tmp_path, monkeypatch
):
    req, _, _, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    _failing_after(fake, "vla_closed_loop_reference", create_fails="no space left on device")
    result = run_vla_verify(req)
    assert result.status is Status.FAILED_HARNESS
    assert result.manifest["closed_loop"]["status"] == "failed"


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
def test_a_candidate_docker_cannot_run_after_a_reused_reference_leaves_the_offline_result(
    tmp_path, monkeypatch
):
    req, _, _, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))
    first = run_vla_verify(req)
    assert first.manifest["closed_loop"]["status"] == "smoke", first.manifest["closed_loop"]
    req, _, _, fake = _in_container(tmp_path / "again", monkeypatch, sim_handler(*_smoke()))
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "cache"))
    _failing_after(fake, "vla_libero_tasks", create_fails="no space left on device")
    result = run_vla_verify(req)
    closed = result.manifest["closed_loop"]
    # The listing ran, then docker failed: the reference came from the cache, not a container.
    assert result.status is Status.UNMEASURED and closed["status"] == "not_run", closed
    assert closed["reason"].startswith("candidate: ")


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
def test_a_provisioning_error_is_masked_in_the_reason_and_the_log(tmp_path, monkeypatch, caplog):
    req, _, _, fake = _in_container(tmp_path, monkeypatch, sim_handler(*_smoke()))

    def provision(self, events=None, build=None):
        # Not docker's answer (masked where it is read): an error the provisioning raised itself.
        raise RuntimeError("pip: Authorization: Bearer abcdefgh12345678")

    monkeypatch.setattr(containers.Plan, "provision", provision)
    with caplog.at_level("INFO"):
        result = run_vla_verify(req)
    assert result.manifest["closed_loop"]["status"] == "not_run"
    assert "abcdefgh12345678" not in json.dumps(result.manifest)
    assert "abcdefgh12345678" not in caplog.text and "Authorization: ***" in caplog.text
