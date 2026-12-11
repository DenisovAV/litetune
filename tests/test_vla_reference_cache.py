"""The closed loop's reference side kept for reuse (`vla_verify.reference_*`): a complete
reference side is cached under a key of everything that decides its episodes, before the
candidate side runs; a later verify with the same key runs the candidate side only; a partial
reference is never cached; the manifest says which happened. The environments are
`test_vla_verify`'s fakes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from test_vla_verify import (
    FakeEnv,
    _closed_loop,
    _script_namespace,
    listing,
    make_tree,
    ok_offline,
    outcomes,
    request,
    sim_handler,
)

from litetune import envs, vla_verify
from litetune.verify import Status
from litetune.vla_dataset import processor_files
from litetune.vla_verify import (
    CLOSED_LOOP_SCRIPT,
    DEVICE_CHECK,
    PROTOCOL_CHECK,
    REFERENCE_CACHE_SCHEMA,
    LiberoTasks,
    libero_tasks,
    load_reference,
    reference_cache_dir,
    reference_cache_path,
    reference_key,
    reference_key_fields,
    run_vla_verify,
    store_reference,
)


def _cache_files() -> list[Path]:
    root = reference_cache_dir()
    return sorted(root.glob("*.json")) if root.is_dir() else []


def _sides(sim: FakeEnv) -> list[Any]:
    return [s.get("side") for s in sim.specs if s["mode"] == "rollouts"]


def _sim(**kw: Any) -> FakeEnv:
    return FakeEnv("vla-sim", sim_handler(*_closed_loop(0), **kw))


# ---------------------------------------------------------------------------
# Where the cache is
# ---------------------------------------------------------------------------


def test_the_cache_lives_under_litetunes_cache_root_or_litetune_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "synced"))
    assert reference_cache_dir() == tmp_path / "synced" / "vla-reference"
    monkeypatch.delenv("LITETUNE_CACHE_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert envs.litetune_cache_root() == tmp_path / "xdg" / "litetune"
    assert reference_cache_dir() == tmp_path / "xdg" / "litetune" / "vla-reference"
    # Beside the environments, not among them.
    monkeypatch.delenv("LITETUNE_ENV_DIR")
    assert envs.env_cache_root().parent == envs.litetune_cache_root()


# ---------------------------------------------------------------------------
# A run that writes the cache, and one that reuses it
# ---------------------------------------------------------------------------


def test_a_complete_reference_is_cached_before_the_candidate_runs(tmp_path):
    written_before_candidate: list[bool] = []
    inner = sim_handler(*_closed_loop(0))

    def handler(spec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if spec.get("side") == "candidate":
            written_before_candidate.append(bool(_cache_files()))
        return inner(spec)

    tree = make_tree(tmp_path)
    result = run_vla_verify(request(tree, ok_offline(), FakeEnv("vla-sim", handler)))
    assert result.status is Status.PASSED
    assert written_before_candidate == [True]
    (path,) = _cache_files()
    record = json.loads(path.read_text("utf-8"))
    assert record["schema"] == REFERENCE_CACHE_SCHEMA and path.stem == record["key"]
    # A CPU reference's key holds its thread count: os.cpu_count() when none is given.
    assert record["fields"]["device"] == {"device": "cpu", "threads": os.cpu_count()}
    assert len(record["report"]["episodes"]) == 400
    assert record["side_start"]["side"] == "reference"
    assert set(record["produced"]) == {"at", "host", "litetune"}
    run = result.manifest["closed_loop"]["reference_run"]
    assert run["source"] == "run" and run["cache_path"] == str(path)
    assert run["cache_key"] == record["key"]
    assert not any("was not run now" in t for t in result.manifest["limitations"])


def test_a_second_verify_runs_the_candidate_only_and_says_so(tmp_path):
    tree = make_tree(tmp_path)
    first = run_vla_verify(request(tree, ok_offline(), _sim()))
    (path,) = _cache_files()
    record = json.loads(path.read_text("utf-8"))
    sim = _sim()
    second = run_vla_verify(request(tree, ok_offline(), sim))
    assert second.status is first.status is Status.PASSED
    assert _sides(sim) == ["candidate"]
    run = second.manifest["closed_loop"]["reference_run"]
    assert run["source"] == "reused" and run["cache_key"] == record["key"]
    assert run["cache_path"] == str(path) and run["produced"] == record["produced"]
    assert run["key_fields"] == record["fields"]
    # The reused per-episode outcomes are the cached ones, paired as before.
    assert (
        second.manifest["closed_loop"]["per_episode"]
        == first.manifest["closed_loop"]["per_episode"]
    )
    reused = [t for t in second.manifest["limitations"] if "was not run now" in t]
    assert len(reused) == 1 and record["key"] in reused[0] and "400 episodes" in reused[0]
    assert "can give different episodes from one run to the next" in reused[0]
    assert _cache_files() == [path]  # nothing new written, nothing deleted
    said = vla_verify.summarise(second.manifest)
    assert any(line.startswith("  reference reused, not run: " + str(path)) for line in said)
    assert not any("reference reused" in line for line in vla_verify.summarise(first.manifest))


def test_a_candidate_only_host_without_cuda_reuses_a_cuda_reference(tmp_path):
    tree = make_tree(tmp_path)
    gpu = _sim(device="cuda", tasks=listing(cuda=True))
    run_vla_verify(request(tree, ok_offline(), gpu))
    assert _sides(gpu) == ["reference", "candidate"]
    cpu = _sim(device="cpu", tasks=listing(cuda=False))
    result = run_vla_verify(request(tree, ok_offline(), cpu))
    assert _sides(cpu) == ["candidate"]
    assert result.status is Status.PASSED
    assert outcomes(result.manifest)[DEVICE_CHECK] == "passed"
    assert result.manifest["closed_loop"]["reference_run"]["source"] == "reused"
    assert result.manifest["closed_loop"]["devices"]["reference"]["device"] == "cuda"
    assert result.manifest["closed_loop"]["devices"]["candidate"]["device"] == "cpu"
    assert any("ran on CUDA" in t for t in result.manifest["limitations"])


def test_a_host_with_cuda_does_not_take_a_cpu_reference(tmp_path):
    tree = make_tree(tmp_path)
    run_vla_verify(request(tree, ok_offline(), _sim(device="cpu")))
    gpu = _sim(device="cuda", tasks=listing(cuda=True))
    run_vla_verify(request(tree, ok_offline(), gpu))
    assert _sides(gpu) == ["reference", "candidate"]
    assert len(_cache_files()) == 2  # one per device


def test_the_key_follows_content_not_paths_and_another_rename_map_misses(tmp_path):
    run_vla_verify(request(make_tree(tmp_path / "a"), ok_offline(), _sim()))
    # The same policy bytes and protocol in another folder: the same key.
    same = _sim()
    run_vla_verify(request(make_tree(tmp_path / "b"), ok_offline(), same))
    assert _sides(same) == ["candidate"]
    # The cameras the other way round: another rename map, another key.
    swapped = ["observation.images.camera2", "observation.images.camera1"]
    other = _sim()
    result = run_vla_verify(
        request(make_tree(tmp_path / "c", camera_keys=swapped), ok_offline(), other)
    )
    assert _sides(other) == ["reference", "candidate"]
    assert result.manifest["closed_loop"]["reference_run"]["source"] == "run"
    assert len(_cache_files()) == 2


# ---------------------------------------------------------------------------
# What is never cached
# ---------------------------------------------------------------------------


def test_a_failed_reference_side_is_not_cached(tmp_path):
    inner = sim_handler(*_closed_loop(0))

    def handler(spec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if spec.get("side") == "reference":
            return 1, None
        return inner(spec)

    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), FakeEnv("vla-sim", handler)))
    assert result.status is Status.FAILED_HARNESS
    assert _cache_files() == []
    assert result.manifest["closed_loop"]["reference_run"]["source"] == "run"


def test_a_reference_missing_episodes_is_not_cached(tmp_path):
    reference, candidate = _closed_loop(0)
    sim = FakeEnv("vla-sim", sim_handler(reference[:-1], candidate))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert _cache_files() == []
    note = result.manifest["closed_loop"]["reference_run"]["cache_note"]
    assert note.startswith("not cached: the reference side ran 399 episodes")
    assert outcomes(result.manifest)[PROTOCOL_CHECK] == "could_not_check"


def test_a_reference_without_its_side_start_is_not_cached(tmp_path):
    sim = FakeEnv("vla-sim", sim_handler(*_closed_loop(0), starts={"reference": None}))
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), sim))
    assert _cache_files() == []
    assert (
        "wrote no side_start line" in result.manifest["closed_loop"]["reference_run"]["cache_note"]
    )


def test_an_unreadable_entry_is_rerun_and_left_as_it_is(tmp_path):
    tree = make_tree(tmp_path)
    run_vla_verify(request(tree, ok_offline(), _sim()))
    (path,) = _cache_files()
    path.write_text("{not json", "utf-8")
    sim = _sim()
    result = run_vla_verify(request(tree, ok_offline(), sim))
    assert _sides(sim) == ["reference", "candidate"]
    assert path.read_text("utf-8") == "{not json"
    assert any("a cached reference was not used" in t for t in result.manifest["limitations"])
    assert "already holds this key" in result.manifest["closed_loop"]["reference_run"]["cache_note"]


# ---------------------------------------------------------------------------
# The key: every component changes it
# ---------------------------------------------------------------------------


class _Env:
    name = "vla-sim"
    identity = "abc123"


def _policy(tmp_path: Path) -> Path:
    tree = make_tree(tmp_path)
    return tree[1] / "policy"


def _listed(report: dict[str, Any] | None = None) -> LiberoTasks:
    return libero_tasks(report if report is not None else listing())


def _fields(policy: Path, **over: Any) -> dict[str, Any]:
    protocol = {
        "suites": ["libero_spatial"],
        "episodes_per_task": 10,
        "init_states": True,
        "hard_reset": True,
        "batch_size": 1,
        "start_seed": 7,
        "seed_source": "start_seed + i",
        "rename_map": {"a": "b"},
        "libero_why": "not part of the key",
    }
    protocol.update(over.pop("protocol", {}))
    args: dict[str, Any] = {
        "policy": policy,
        "processors": processor_files(policy),
        "protocol": protocol,
        "listed": _listed(),
        "listing_versions": {"lerobot": "0.7.0", "mujoco": "3.8.1"},
        "render": {"variables": {"MUJOCO_GL": "egl"}, "probe": {"ignored": 1}},
        "sim_env": _Env(),
        "device": "cuda",
        "threads": 16,
    }
    args.update(over)
    return reference_key_fields(**args)


def test_the_key_is_stable_and_ignores_what_does_not_decide_the_episodes(tmp_path):
    policy = _policy(tmp_path)
    base = reference_key(_fields(policy))
    assert reference_key(_fields(policy)) == base
    assert reference_key(_fields(policy, protocol={"libero_why": "other"})) == base
    assert reference_key(_fields(policy, render={"variables": {"MUJOCO_GL": "egl"}})) == base
    # Which EGL device carries the rendering differs between machines; the renderer itself is
    # compared between the sides by RENDER_CHECK.
    device_1 = {"variables": {"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "1"}}
    assert reference_key(_fields(policy, render=device_1)) == base
    # On CUDA the host's thread count is not part of the reference.
    assert reference_key(_fields(policy, threads=90)) == base


@pytest.mark.parametrize(
    "change",
    [
        "weights",
        "config",
        "processor",
        "suites",
        "episodes_per_task",
        "init_states",
        "hard_reset",
        "batch_size",
        "start_seed",
        "seed_source",
        "rename_map",
        "task_language",
        "step_limits",
        "versions",
        "env_identity",
        "env_name",
        "render",
        "device",
        "cpu_threads",
        "script",
        "litetune",
        "key_version",
    ],
)
def test_every_key_component_changes_the_key(tmp_path, monkeypatch, change):
    policy = _policy(tmp_path)
    base = reference_key(_fields(policy, device="cpu"))
    over: dict[str, Any] = {"device": "cpu"}
    if change == "weights":
        (policy / "model.safetensors").write_bytes(b"other weights")
    elif change == "config":
        (policy / "config.json").write_text('{"type": "smolvla", "n": 2}', "utf-8")
    elif change == "processor":
        name = processor_files(policy)[0]
        (policy / name).write_bytes((policy / name).read_bytes() + b" ")
    elif change in ("suites", "episodes_per_task", "init_states", "hard_reset", "batch_size"):
        value = {
            "suites": ["libero_goal"],
            "episodes_per_task": 5,
            "init_states": False,
            "hard_reset": False,
            "batch_size": 2,
        }[change]
        over["protocol"] = {change: value}
    elif change == "start_seed":
        over["protocol"] = {"start_seed": 8}
    elif change == "seed_source":
        over["protocol"] = {"seed_source": "other rule"}
    elif change == "rename_map":
        over["protocol"] = {"rename_map": {"a": "c"}}
    elif change == "task_language":
        over["listed"] = _listed(listing(languages={"libero_spatial": "another instruction"}))
    elif change == "step_limits":
        limits = dict(listing()["step_limits"], libero_spatial=300)
        over["listed"] = _listed({**listing(), "step_limits": limits})
    elif change == "versions":
        over["listing_versions"] = {"lerobot": "0.7.1", "mujoco": "3.8.1"}
    elif change == "env_identity":
        env = _Env()
        env.identity = "def456"
        over["sim_env"] = env
    elif change == "env_name":
        env = _Env()
        env.name = "vla-sim-cuda"
        over["sim_env"] = env
    elif change == "render":
        over["render"] = {"variables": {"MUJOCO_GL": "osmesa"}}
    elif change == "device":
        over["device"] = "cuda"
    elif change == "cpu_threads":
        over["threads"] = 4
    elif change == "script":
        monkeypatch.setattr(vla_verify, "CLOSED_LOOP_SCRIPT", CLOSED_LOOP_SCRIPT + "\n# changed\n")
    elif change == "litetune":
        monkeypatch.setattr(vla_verify, "__version__", "9.9.9")
    elif change == "key_version":
        monkeypatch.setattr(vla_verify, "REFERENCE_KEY_VERSION", 2)
    assert reference_key(_fields(policy, **over)) != base


# ---------------------------------------------------------------------------
# The entry itself
# ---------------------------------------------------------------------------


def _record_parts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    fields = {"device": {"device": "cuda"}, "code": {"key_version": 1}}
    report = {"episodes": [{"suite": "s", "task_id": 0, "episode_index": 0, "success": True}]}
    start = {"side": "reference", "event": "side_start", "device": "cuda"}
    return fields, report, start


def test_an_entry_is_written_once_and_never_over(tmp_path):
    fields, report, start = _record_parts()
    path, why = store_reference(fields, report, {"episodes": 1}, start, root=tmp_path)
    assert path == reference_cache_path(reference_key(fields), tmp_path) and why is None
    before = path.read_bytes()
    again, why = store_reference(fields, {"episodes": []}, None, start, root=tmp_path)
    assert again is None and "already holds this key" in why
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [path.name]  # no partial file left
    record, problem = load_reference(fields, root=tmp_path)
    assert problem is None and record is not None
    assert record["report"] == report and record["timings"] == {"episodes": 1}


@pytest.mark.parametrize(
    "spoil, said",
    [
        (lambda r: {**r, "schema": "other/1"}, "is not a"),
        (lambda r: {**r, "fields": {"device": {"device": "cpu"}}}, "other key fields"),
        (lambda r: {**r, "key": "0" * 64}, "other key fields"),
        (lambda r: {**r, "report": {"episodes": None}}, "no reference episodes"),
        (lambda r: {**r, "side_start": None}, "where and how"),
        (lambda r: {**r, "produced": None}, "where and how"),
    ],
)
def test_an_entry_that_is_not_this_keys_reference_is_not_used(tmp_path, spoil, said):
    fields, report, start = _record_parts()
    path, _ = store_reference(fields, report, None, start, root=tmp_path)
    assert path is not None
    path.write_text(json.dumps(spoil(json.loads(path.read_text("utf-8")))), "utf-8")
    record, problem = load_reference(fields, root=tmp_path)
    assert record is None and said in problem


def test_a_missing_entry_is_a_plain_miss(tmp_path):
    fields, _, _ = _record_parts()
    assert load_reference(fields, root=tmp_path) == (None, None)


def test_the_manifest_names_the_candidates_calls_runtime_neutrally(tmp_path):
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), _sim()))
    closed = result.manifest["closed_loop"]
    assert closed["candidate_policy_calls"] == 120 and "candidate_onnx_calls" not in closed


# ---------------------------------------------------------------------------
# Children on a big CPU host
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cpus, memory_gib, children, threads",
    [
        (16, None, 5, 3),  # the T4 VM: CPUs decide
        (16, 60, 5, 3),
        (90, 360, 30, 3),  # 90 vCPUs, enough memory: CPUs decide
        (64, 256, 21, 3),
        (64, 64, 6, 10),  # a highcpu host: memory decides, each child gets more threads
        (180, 1024, 40, 4),  # never more children than the 40 tasks
        (2, 4, 1, 2),
    ],
)
def test_children_scale_with_cpus_and_memory(cpus, memory_gib, children, threads):
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    memory = None if memory_gib is None else memory_gib * 2**30
    got = ns["child_count"](40, cpus, memory)
    assert got == children
    assert ns["threads_per_child"](cpus, got) == threads
    spec = {
        "suites": ["libero_spatial", "libero_object", "libero_goal", "libero_10"],
        "tasks_per_suite": dict.fromkeys(
            ["libero_spatial", "libero_object", "libero_goal", "libero_10"], 10
        ),
        "step_limits": {},
    }
    assert len(ns["assignment"](spec, cpus, memory)) == children


def test_the_script_reads_this_machines_memory():
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    memory = ns["memory_bytes"]()
    assert memory is None or memory > 2**30
    if hasattr(os, "sysconf"):
        assert memory == os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def test_the_rollouts_parent_sizes_its_children_by_this_machines_memory_and_records_it():
    # `rollouts` starts child processes, which these tests do not run; its text is checked.
    body = CLOSED_LOOP_SCRIPT[CLOSED_LOOP_SCRIPT.index("def rollouts(spec):") :]
    body = body[: body.index("\ndef ")]
    assert "memory = memory_bytes()" in body
    assert "plan = assignment(spec, cpus, memory)" in body
    assert 'start["memory_bytes"] = memory' in body
    assert "memory_bytes" in vla_verify.DEVICE_FIELDS


def test_the_event_stream_says_whether_the_reference_runs_here_or_is_reused(tmp_path):
    from litetune.events import EventStream

    def notes_of(run) -> list[str]:
        seen: list[str] = []
        stream = EventStream(echo_json=False)
        stream.subscribe(lambda e: seen.append(str(e.data.get("message", ""))))
        run(stream)
        return seen

    tree = make_tree(tmp_path)
    first = notes_of(lambda s: run_vla_verify(request(tree, ok_offline(), _sim()), s))
    assert "no cached reference for this key: the reference side runs here" in first
    assert not any(n.startswith("reference reused from") for n in first)
    second = notes_of(lambda s: run_vla_verify(request(tree, ok_offline(), _sim()), s))
    assert any(n.startswith("reference reused from") for n in second)
    assert "no cached reference for this key: the reference side runs here" not in second
