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
    # A CPU reference's key holds the threads each of its processes runs with, as the listing
    # planned them on this host.
    assert record["fields"]["device"] == {"device": "cpu", "threads_per_child": 3}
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
        "threads_per_child": 16,
        "listing_gl": {"gl_vendor": "Mesa", "gl_renderer": "llvmpipe (LLVM 15.0.7, 256 bits)"},
        "assets_sha256": "a" * 64,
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
    assert reference_key(_fields(policy, threads_per_child=90)) == base
    # A renderer string outside vendor and name does not count.
    gl = {"gl_vendor": "Mesa", "gl_renderer": "llvmpipe (LLVM 15.0.7, 256 bits)", "gl_unread": "x"}
    assert reference_key(_fields(policy, listing_gl=gl)) == base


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
        "renderer",
        "assets",
        "noise_rule",
        "observation_hw",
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
        env.name = "vla-sim-other"
        over["sim_env"] = env
    elif change == "render":
        over["render"] = {"variables": {"MUJOCO_GL": "osmesa"}}
    elif change == "device":
        over["device"] = "cuda"
    elif change == "renderer":
        over["listing_gl"] = {"gl_vendor": "NVIDIA Corporation", "gl_renderer": "Tesla T4"}
    elif change == "assets":
        over["assets_sha256"] = "b" * 64
    elif change == "noise_rule":
        over["protocol"] = {"noise_rule": "another rule"}
    elif change == "observation_hw":
        over["protocol"] = {"observation_hw": [256, 256]}
    elif change == "cpu_threads":
        over["threads_per_child"] = 4
    elif change == "script":
        monkeypatch.setattr(vla_verify, "CLOSED_LOOP_SCRIPT", CLOSED_LOOP_SCRIPT + "\n# changed\n")
    elif change == "litetune":
        monkeypatch.setattr(vla_verify, "__version__", "9.9.9")
    elif change == "key_version":
        monkeypatch.setattr(vla_verify, "REFERENCE_KEY_VERSION", 99)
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


# ---------------------------------------------------------------------------
# Review fixes: per-episode noise, what the key holds, how the render check reads a reuse
# ---------------------------------------------------------------------------


class _FakeGenerator:
    """torch.Generator over numpy: manual_seed starts a stream, randn draws from it."""

    def __init__(self, device: str = "cpu") -> None:
        assert device == "cpu"
        self.rng: Any = None

    def manual_seed(self, seed: int) -> _FakeGenerator:
        import numpy as np

        self.rng = np.random.default_rng(seed)
        return self


class _Drawn:
    def __init__(self, values: Any) -> None:
        self.values, self.device = values, "cpu"

    def to(self, device: str) -> _Drawn:
        moved = _Drawn(self.values)
        moved.device = device
        return moved


def _fake_torch() -> Any:
    import types

    return types.SimpleNamespace(
        Generator=_FakeGenerator,
        float32="float32",
        randn=lambda shape, generator, dtype: _Drawn(generator.rng.standard_normal(shape)),
    )


def _process_noise(monkeypatch, units: list[tuple[str, int]], device: str = "cpu") -> dict:
    """One lerobot-eval process, faked: for each (suite, task) it runs episodes 0-2 at batch 1,
    and each episode draws its noise twice, as two policy steps would. The noise per episode."""
    import sys
    import types

    from test_vla_verify import _script_namespace

    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    drawn: dict[tuple[str, int, int], list[Any]] = {}

    class VLAFlowMatching:
        def sample_noise(self, shape, device):  # replaced by seed_episode_noise
            raise AssertionError("the global generator was used")

    modeling = types.SimpleNamespace(VLAFlowMatching=VLAFlowMatching)
    current: dict[str, Any] = {}

    def run_one(task_group, task_id, env, **kwargs):
        for i in range(3):
            current["key"] = (task_group, task_id, i)
            lerobot_eval.rollout(env=env, seeds=[7 + i])

    def rollout(**kwargs):
        policy = VLAFlowMatching()
        drawn[current["key"]] = [policy.sample_noise((1, 50, 32), device) for _ in range(2)]

    lerobot_eval = types.SimpleNamespace(run_one=run_one, rollout=rollout)
    ns["seed_episode_noise"](lerobot_eval, modeling)
    for suite, task in units:
        lerobot_eval.run_one(suite, task, env=None)
    return drawn


def test_an_episodes_noise_does_not_depend_on_how_the_tasks_are_packed(monkeypatch):
    import numpy as np

    # One process running two tasks, against two processes running one each, and a GPU side.
    together = _process_noise(monkeypatch, [("libero_goal", 0), ("libero_goal", 3)])
    alone = _process_noise(monkeypatch, [("libero_goal", 3)])
    on_cuda = _process_noise(monkeypatch, [("libero_goal", 3), ("libero_10", 1)], "cuda")
    for i in range(3):
        key = ("libero_goal", 3, i)
        for a, b, c in zip(together[key], alone[key], on_cuda[key], strict=True):
            assert np.array_equal(a.values, b.values) and np.array_equal(a.values, c.values)
        assert on_cuda[key][0].device == "cuda"
        # Two draws within an episode continue one stream; they are not the same draw.
        assert not np.array_equal(together[key][0].values, together[key][1].values)
    # Different episodes, tasks and suites draw differently.
    assert not np.array_equal(
        together[("libero_goal", 3, 0)][0].values, together[("libero_goal", 3, 1)][0].values
    )
    assert not np.array_equal(
        together[("libero_goal", 0, 0)][0].values, together[("libero_goal", 3, 0)][0].values
    )
    ns_seed = _script_namespace_seed()
    assert ns_seed("libero_goal", 3, 7) != ns_seed("libero_10", 3, 7)


def _script_namespace_seed() -> Any:
    from test_vla_verify import _script_namespace

    return _script_namespace(CLOSED_LOOP_SCRIPT)["episode_noise_seed"]


def test_noise_outside_a_seeded_episode_is_refused(monkeypatch):
    import sys
    import types

    from test_vla_verify import _script_namespace

    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    ns = _script_namespace(CLOSED_LOOP_SCRIPT)

    class VLAFlowMatching:
        pass

    lerobot_eval = types.SimpleNamespace(run_one=lambda *a, **k: None, rollout=lambda **k: None)
    ns["seed_episode_noise"](lerobot_eval, types.SimpleNamespace(VLAFlowMatching=VLAFlowMatching))
    with pytest.raises(RuntimeError, match="outside a seeded episode"):
        VLAFlowMatching().sample_noise((1, 2), "cpu")
    with pytest.raises(RuntimeError, match="needs its task and one seed"):
        lerobot_eval.rollout(seeds=[1])


def test_every_child_draws_its_noise_per_episode():
    body = CLOSED_LOOP_SCRIPT[CLOSED_LOOP_SCRIPT.index("def run_child(spec):") :]
    body = body[: body.index("\ndef ")]
    assert "seed_episode_noise(lerobot_eval, modeling_smolvla)" in body
    # Installed before the progress watcher, whatever the side.
    assert body.index("seed_episode_noise(") < body.index("watch_episodes(")


def _listing_with(**over: Any) -> dict[str, Any]:
    return {**listing(), **over}


def test_a_reference_made_on_another_egl_device_is_reused_and_passes(tmp_path):
    def egl(device: str) -> dict[str, Any]:
        variables = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "MUJOCO_EGL_DEVICE_ID": device}
        return _listing_with(render={"variables": variables, "probe": {}})

    tree = make_tree(tmp_path)
    first = run_vla_verify(request(tree, ok_offline(), _sim(tasks=egl("0"))))
    assert first.status is Status.PASSED
    sim = _sim(tasks=egl("1"))
    second = run_vla_verify(request(tree, ok_offline(), sim))
    assert second.manifest["closed_loop"]["reference_run"]["source"] == "reused"
    assert _sides(sim) == ["candidate"]
    assert second.status is Status.PASSED, second.manifest["checks"]


@pytest.mark.parametrize(
    "over",
    [
        {"gl": {"gl_vendor": "Mesa", "gl_renderer": "llvmpipe (LLVM 15.0.7, 256 bits)"}},
        {"libero_assets_sha256": "c" * 64},
        {"threads_per_child": 8},
    ],
    ids=["renderer", "assets", "threads_per_child"],
)
def test_a_host_that_would_run_the_reference_differently_misses_the_cache(tmp_path, over):
    tree = make_tree(tmp_path)
    run_vla_verify(request(tree, ok_offline(), _sim()))
    sim = _sim(tasks=_listing_with(**over))
    second = run_vla_verify(request(tree, ok_offline(), sim))
    assert second.manifest["closed_loop"]["reference_run"]["source"] == "run"
    assert _sides(sim) == ["reference", "candidate"]
    assert len(_cache_files()) == 2


def test_the_protocol_records_the_noise_rule_the_renderer_and_the_assets(tmp_path):
    tree = make_tree(tmp_path)
    result = run_vla_verify(request(tree, ok_offline(), _sim()))
    protocol = result.manifest["closed_loop"]["protocol"]
    assert protocol["noise_rule"] == vla_verify.NOISE_RULE
    assert protocol["listing_gl_renderer"] == "NVIDIA Tesla T4/PCIe/SSE2"
    assert protocol["libero_assets_sha256"] == "a" * 64


def test_the_listing_plans_the_threads_as_rollouts_does():
    body = CLOSED_LOOP_SCRIPT[CLOSED_LOOP_SCRIPT.index("def list_tasks(spec):") :]
    body = body[: body.index("\ndef ")]
    assert "threads_by_units(spec, sizes, cpu_count(), memory_bytes())" in body
    rollouts = CLOSED_LOOP_SCRIPT[CLOSED_LOOP_SCRIPT.index("def assignment(spec, cpus") :]
    rollouts = rollouts[: rollouts.index("\ndef ")]
    assert "side_children(spec, len(units), cpus, memory)" in rollouts
    assert '"gl": gl_strings()' in body
    assert "tree_sha256(assets)" in body


def test_the_asset_digest_reads_every_files_path_and_bytes(tmp_path):
    from test_vla_verify import _script_namespace

    digest = _script_namespace(CLOSED_LOOP_SCRIPT)["tree_sha256"]
    root = tmp_path / "assets"
    (root / "scenes").mkdir(parents=True)
    (root / "scenes" / "a.xml").write_bytes(b"<mujoco/>")
    (root / "b.obj").write_bytes(b"v 0 0 0")
    base = digest(str(root))
    assert digest(str(root)) == base
    (root / "b.obj").write_bytes(b"v 0 0 1")
    changed = digest(str(root))
    assert changed != base
    (root / "b.obj").rename(root / "c.obj")
    assert digest(str(root)) not in (base, changed)


def test_the_parallel_limitation_names_both_sides_packing(tmp_path):
    tree = make_tree(tmp_path)
    result = run_vla_verify(request(tree, ok_offline(), _sim()))
    (said,) = [t for t in result.manifest["limitations"] if "spread across" in t]
    assert "the reference side" in said and "the candidate side" in said
    assert "its own process" not in said


def test_a_failed_write_leaves_no_partial_file(tmp_path, monkeypatch):
    fields, report, start = _record_parts()
    real_replace = os.replace

    def failing_replace(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(vla_verify._os, "replace", failing_replace)
    path, why = store_reference(fields, report, None, start, root=tmp_path)
    assert path is None and "could not be written" in why and "No space left" in why
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(vla_verify._os, "replace", real_replace)
    path, why = store_reference(fields, report, None, start, root=tmp_path)
    assert why is None and [p.name for p in tmp_path.iterdir()] == [path.name]


def test_the_offline_block_names_the_candidates_calls_by_what_served_them(tmp_path):
    result = run_vla_verify(request(make_tree(tmp_path), ok_offline(), _sim()))
    offline = result.manifest["offline"]
    assert offline["candidate_policy_calls"] == 2 and "onnx_calls" not in offline


def test_the_key_digests_the_closed_loop_script_that_runs(tmp_path):
    from litetune.vla_verify import GROOT_CLOSED_LOOP_SCRIPT

    policy = _policy(tmp_path)
    smol = reference_key(_fields(policy, device="cpu"))
    assert reference_key(_fields(policy, device="cpu", script=CLOSED_LOOP_SCRIPT)) == smol
    assert reference_key(_fields(policy, device="cpu", script=GROOT_CLOSED_LOOP_SCRIPT)) != smol


def test_a_containers_memory_limit_bounds_what_the_children_are_sized_by(tmp_path, monkeypatch):
    from test_vla_verify import _script_namespace

    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    physical = 256 * 2**30
    page = 16384
    # Windows' os has no sysconf; raising=False adds it there for this test.
    monkeypatch.setattr(
        ns["os"],
        "sysconf",
        lambda name: page if name == "SC_PAGE_SIZE" else physical // page,
        raising=False,
    )
    v2, v1 = tmp_path / "memory.max", tmp_path / "memory.limit_in_bytes"
    ns["CGROUP_MEMORY_LIMITS"] = (str(v2), str(v1))
    # No cgroup file: the physical memory.
    assert ns["memory_bytes"]() == physical
    # cgroup v2 with no limit, v1 with its no-limit value: still the physical memory.
    v2.write_text("max\n", encoding="ascii")
    v1.write_text("9223372036854771712\n", encoding="ascii")
    assert ns["memory_bytes"]() == physical
    # A container limited to 48 GiB: that, so the children are sized by it.
    v2.write_text(f"{48 * 2**30}\n", encoding="ascii")
    assert ns["memory_bytes"]() == 48 * 2**30
    v2.unlink()
    v1.write_text(f"{32 * 2**30}\n", encoding="ascii")
    assert ns["memory_bytes"]() == 32 * 2**30
    units = 40
    cpus = 128
    assert ns["child_count"](units, cpus, ns["memory_bytes"]()) < ns["child_count"](
        units, cpus, physical
    )


def test_the_listing_plans_threads_for_every_number_of_tasks_the_loop_can_run():
    from test_vla_verify import _script_namespace

    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    assert ns["subset_sums"]([10, 10, 10, 10]) == [0, 10, 20, 30, 40]
    assert ns["subset_sums"]([10, 4]) == [0, 4, 10, 14]
    # Each number of tasks planned on its own: ten tasks run in ten processes of four threads,
    # forty in forty of one, as `rollouts` would plan either (128 vCPUs, ample memory).
    spec = {"threads": 48, "suites": ["libero_spatial"]}
    planned = ns["threads_by_units"](spec, [10, 10, 10, 10], 128, 2**40)
    assert planned == {"10": 4, "20": 2, "30": 1, "40": 1}
    for units, threads in planned.items():
        children = ns["side_children"]({**spec, "side": "reference"}, int(units), 128, 2**40)
        assert threads == ns["threads_per_child"](48, children)


def test_a_cached_reference_whose_policy_ran_elsewhere_is_not_paired(tmp_path):
    tree = make_tree(tmp_path)
    run_vla_verify(request(tree, ok_offline(), _sim()))
    (path,) = _cache_files()
    record = json.loads(path.read_text(encoding="utf-8"))
    # The report says where the policy LeRobot built ran: here, not where the key says.
    record["report"]["device"] = "cuda"
    path.write_text(json.dumps(record), encoding="utf-8")
    sim = _sim()
    result = run_vla_verify(request(tree, ok_offline(), sim))
    assert _sides(sim) == []
    assert result.status is Status.FAILED_HARNESS
    closed = result.manifest["closed_loop"]
    assert closed["side"] == "reference"
    assert "the reference policy ran on 'cuda'" in closed["reason"]


def test_a_link_at_the_entry_name_is_left_and_nothing_written_through_it(tmp_path):
    """Audit 2: a link at the key, dangling or not, is something there; the entry is not
    written through it and the link is not replaced."""
    fields = {"key": "linked"}
    path = reference_cache_path(reference_key(fields), tmp_path)
    target = tmp_path / "elsewhere.json"
    path.symlink_to(target)
    written, why = store_reference(fields, {"episodes": []}, None, {}, root=tmp_path)
    assert written is None and "already holds" in (why or "")
    assert path.is_symlink() and not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


@pytest.mark.parametrize("version", ["v2", "v1"])
def test_the_lowest_limit_from_the_processs_own_cgroup_up_is_the_memory(
    tmp_path, monkeypatch, version
):
    from test_vla_verify import _script_namespace

    ns = _script_namespace(CLOSED_LOOP_SCRIPT)
    physical = 256 * 2**30
    monkeypatch.setattr(
        ns["os"], "sysconf", lambda name: 1 if name == "SC_PAGE_SIZE" else physical, raising=False
    )
    ns["CGROUP_MEMORY_LIMITS"] = (str(tmp_path / "none-a"), str(tmp_path / "none-b"))
    root = tmp_path / "cgroup"
    proc = tmp_path / "cgroup.txt"
    if version == "v2":
        proc.write_text("0::/system.slice/job.scope\n", encoding="ascii")
        base, name = root, "memory.max"
    else:
        proc.write_text("12:cpu,cpuacct:/x\n4:memory:/system.slice/job.scope\n", encoding="ascii")
        base, name = root / "memory", "memory.limit_in_bytes"
    own = base / "system.slice" / "job.scope"
    own.mkdir(parents=True)
    (own / name).write_text("max\n" if version == "v2" else "9223372036854771712\n")
    # The parent's limit, not the process's own (no limit) nor the root's, bounds it.
    (base / "system.slice" / name).write_text(f"{40 * 2**30}\n", encoding="ascii")
    assert ns["memory_bytes"](str(proc), str(root)) == 40 * 2**30
    (own / name).write_text(f"{24 * 2**30}\n", encoding="ascii")
    assert ns["memory_bytes"](str(proc), str(root)) == 24 * 2**30
    files = ns["cgroup_limit_files"](str(proc), str(root))
    # The script joins with "/", as /sys/fs/cgroup's paths are; Windows' tmp_path joins with "\\".
    assert [os.path.normpath(f) for f in files[:2]] == [
        str(own / name),
        str(base / "system.slice" / name),
    ]
