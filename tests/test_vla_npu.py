"""`convert litertlm --npu QCS8275` of a VLA policy (`litetune.vla_npu`).

The driver runs against a stand-in for the float export and for `StageEnv.run`. The script's graph
rewrites run for real on small graphs built from stand-ins for the flatbuffer schema's object
classes, and a numpy evaluator (`_evaluate`) computes each graph before and after.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from conftest import machine, mark_provisioned
from test_container import FakeDocker
from test_script_names import _undefined_globals
from test_vla_litert import _policy_dir

from litetune import cli, container, envs, vla_groot, vla_litert, vla_npu, vla_verify, wheels
from litetune.checks import Check, CheckSet, Outcome
from litetune.embedding_npu import STAMP_BYTES
from litetune.events import EventStream
from litetune.vla_dataset import CONVERT_RECORD_NAME, DIRECTION
from litetune.vla_npu import (
    ANSWER_KEYS,
    COMPILE_SCRIPT,
    MODEL_FILE,
    VlaNpuError,
    VlaNpuRequest,
    run_vla_npu,
    summarise,
)

np: Any = pytest.importorskip("numpy")

LINUX = ("linux", "x86_64")
INTERFACE = {
    "inputs": [
        {"name": "args_0", "role": "image0", "dtype": "float32", "shape": [1, 3, 4, 4]},
        {"name": "args_1", "role": "image_mask", "dtype": "bool", "shape": [1, 1]},
        {"name": "args_2", "role": "lang_tokens", "dtype": "int32", "shape": [1, 48]},
        {"name": "args_3", "role": "lang_mask", "dtype": "bool", "shape": [1, 48]},
        {"name": "args_4", "role": "state", "dtype": "float32", "shape": [1, 32]},
        {"name": "args_5", "role": "noise", "dtype": "float32", "shape": [1, 50, 32]},
    ],
    "action_dim": 7,
}


@pytest.fixture(scope="module")
def script() -> dict[str, Any]:
    space: dict[str, Any] = {"__name__": "vla_npu_script"}
    exec(compile(COMPILE_SCRIPT, "vla_npu_compile.py", "exec"), space)
    return space


# -- the driver -----------------------------------------------------------------------------------


def _ok_answer(**changed: Any) -> dict[str, Any]:
    return {
        "ok": True,
        "model": "m",
        "bytes": 8,
        "sha256": "0" * 64,
        "compile_s": 12.0,
        "partitions": [[0, 5, 5, 1]],
        "stamp": ["Qualcomm", "QCS8275"],
        "changes": {"norms": 411, "norms_rescaled": 53, "fills": 2, "projections": 8},
        "change_parity": {"max_abs": 3.3e-5},
        "compiler": {"ai-edge-litert": "2.4.1"},
        **changed,
    }


class Bench:
    """The float export and the compile script, faked where they leave the process."""

    def __init__(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
        mark_provisioned(envs.NPU_VLA)
        _policy_dir(tmp_path / "policy")
        self.tmp, self.answer, self.returncode = tmp_path, _ok_answer(), 0
        self.compiled: bytes | None = b"compiled"
        self.export_problem: Check | None = None
        self.exports: list[Any] = []
        self.specs: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        monkeypatch.setattr(vla_litert, "run_vla_litert_export", self.export)
        monkeypatch.setattr(envs.StageEnv, "run", lambda env, args, **k: self.run(env, args))

    def export(self, request, events=None):
        self.exports.append(request)
        events.stage_started("convert-litertlm-vla")
        events.stage_finished("passed")
        result = vla_litert.VlaLitertExportResult(request=request)
        one = vla_litert.VlaLitertExport(recipe="fp32", checks=CheckSet(name="fp32"))
        result.exports.append(one)
        if self.export_problem is not None:
            one.checks.add(self.export_problem)
            return result
        one.checks.add(Check.passed("vla litert publish fp32", "there"))
        one.folder = request.dir_for("fp32")
        one.folder.mkdir(parents=True)
        (one.folder / MODEL_FILE).write_bytes(b"float")
        (one.folder / "policy_preprocessor.json").write_text("{}")
        record = {
            "schema": vla_litert.VLA_LITERT_SCHEMA,
            "direction": DIRECTION,
            "format": "litert",
            "policy": "smolvla",
            "interface": INTERFACE,
            "parity": {"max_abs": 1e-6},
            "files": {MODEL_FILE: {"bytes": 5}},
        }
        (one.folder / CONVERT_RECORD_NAME).write_text(json.dumps(record))
        return result

    def run(self, env, args):
        assert env.name in (envs.NPU_VLA.name, envs.NPU_VLA_HOST.name)
        spec = json.loads(Path(args[2]).read_text())
        self.specs.append(spec)
        if spec.get("phase") == "prepare":
            graph = Path(spec["work"]) / "rewritten.tflite"
            graph.write_bytes(b"rewritten")
            prepared = {k: v for k, v in self.answer.items() if k in ("changes", "change_parity")}
            prepared |= {
                "ok": True,
                "phase": "prepare",
                "graph": str(graph),
                "compiled_from_sha256": "1" * 64,
            }
            Path(spec["answer"]).write_text(json.dumps(prepared))
            return subprocess.CompletedProcess(args, 0, "", "said")
        if self.answer is not None:
            Path(spec["answer"]).write_text(json.dumps(self.answer))
        if self.compiled is not None:
            Path(spec["out"]).write_bytes(self.compiled)
        return subprocess.CompletedProcess(args, self.returncode, "", "said")

    def go(self, host=LINUX, output_dir=None, **kwargs):
        request = VlaNpuRequest(
            model=str(self.tmp / "policy"),
            output_dir=output_dir or self.tmp / "out",
            socs=("QCS8275",),
            auto_provision=False,
            **kwargs,
        )
        events = EventStream(echo_json=False)
        events.subscribe(lambda e: self.events.append({"event": e.kind, "stage": e.stage}))
        return run_vla_npu(request, events, host=host)

    def left(self) -> list[str]:
        out = self.tmp / "out"
        return sorted(p.name for p in out.iterdir()) if out.exists() else []


@pytest.fixture
def bench(monkeypatch, tmp_path) -> Bench:
    return Bench(monkeypatch, tmp_path)


def test_the_folder_holds_the_compiled_graph_the_processors_and_its_record(bench):
    result = bench.go()
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    folder = bench.tmp / "out" / "npu-QCS8275"
    assert bench.left() == ["npu-QCS8275"], "the float graph and the staging folder are gone"
    assert (folder / MODEL_FILE).read_bytes() == b"compiled"
    assert (folder / "policy_preprocessor.json").is_file()
    record = json.loads((folder / CONVERT_RECORD_NAME).read_text())
    assert record["npu"]["soc"] == "QCS8275" and record["npu"]["precision"] == "fp16"
    assert record["interface"] == INTERFACE and record["verified"] is False
    assert set(record["files"]) == {MODEL_FILE, "policy_preprocessor.json"}
    assert "parity" not in record, "the float graph's parity is not this file's"
    assert record["float_export"]["parity"] == {"max_abs": 1e-6}
    assert str(bench.tmp) not in json.dumps(record)
    (request,) = bench.exports
    assert request.recipes == ("fp32",)
    assert bench.specs[0]["interface"] == INTERFACE and bench.specs[0]["soc"] == "QCS8275"
    assert record["environment"]["name"] == "npu-vla"
    assert "recipe" not in record["request"]
    assert any("npu-QCS8275" in line for line in summarise(result))
    finished = [e for e in bench.events if e["event"] == "stage_finished"]
    assert finished[-1]["stage"] == "convert-litertlm-vla-npu"
    (float_export,) = result.as_dict()["float_export"]["exports"]
    assert float_export["published"] is False, "it went with the staging folder"


def test_another_host_without_docker_is_refused_before_the_export(bench):
    def missing(argv, timeout, stdin=None):
        raise FileNotFoundError("docker")

    container.forget_runtimes()
    result = bench.go(host=("darwin", "arm64"), docker=container.Docker(short=missing))
    assert result.outcome is Outcome.UNCHECKED
    detail = result.checks.checks[0].detail
    assert "Linux x86-64 only" in detail and "there is no docker command" in detail
    assert bench.exports == [] and bench.left() == []


def _container_bench(
    bench, monkeypatch, pi: str = "Function not implemented", workarounds: list[str] | None = None
):
    """A Mac with Docker: the rewrites through `host_env`, the compile in a fake container."""
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    container.forget_runtimes()
    fake = FakeDocker()
    compiles: list[dict[str, Any]] = []

    def entry(rest, made):
        if rest[0] == "provision":
            answer = {
                "ready": True,
                "identity": "inner",
                "machine": "x86_64",
                "versions": {"ai-edge-litert": "2.4.1"},
                "packages": {"libc++1": "14"},
            }
            return subprocess.CompletedProcess(rest, 0, json.dumps(answer), "")
        if rest[0] == "pi-probe":
            return subprocess.CompletedProcess(rest, 0, f"pi-futex {pi}", "")
        assert rest[:3] == ["run", "npu-vla", "--"], rest
        spec = json.loads(Path(rest[-1]).read_text())
        compiles.append(
            {"spec": spec, "env": made["env"], "mounts": made["mounts"], "argv": rest[3:]}
        )
        assert spec["phase"] == "compile" and Path(spec["graph"]).read_bytes() == b"rewritten"
        answer = {k: v for k, v in bench.answer.items() if k not in ("changes", "change_parity")}
        Path(spec["answer"]).write_text(json.dumps({**answer, "workarounds": workarounds or []}))
        Path(spec["out"]).write_bytes(b"compiled")
        return subprocess.CompletedProcess(rest, 0, "", "")

    fake.entry = entry
    # The image is there: a run without provisioning never builds one.
    text = container.dockerfile(envs.NPU_VLA.system_requirements, nopi=True)
    fake.images[container.image_tag(text, "amd64")] = "sha256:there amd64"
    mark_provisioned(envs.NPU_VLA_HOST)
    return fake, compiles


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_on_a_mac_with_docker_the_compile_runs_in_an_amd64_container(bench, monkeypatch):
    fake, compiles = _container_bench(bench, monkeypatch)
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert [s["phase"] for s in bench.specs] == ["prepare"], "the rewrites ran here"
    (compiled,) = compiles
    work = Path(compiled["spec"]["work"])
    assert compiled["mounts"] == [(str(work), False)], "only the SoC's work folder is mounted"
    assert compiled["env"]["LITETUNE_PRELOAD"] == container.NOPI_LIBRARY
    record = json.loads((bench.tmp / "out" / "npu-QCS8275" / CONVERT_RECORD_NAME).read_text())
    assert record["container"]["platform"] == "linux/amd64"
    assert record["container"]["emulated"] is True
    assert record["container"]["workarounds"] == [container.PI_WORKAROUND]
    assert record["environment"]["name"] == "npu-vla-host"
    assert record["environment"]["compile"] == {"name": "npu-vla", "identity": "inner"}
    assert record["npu"]["compiled_from_sha256"] == "1" * 64
    assert record["npu"]["compiler"] == {"ai-edge-litert": "2.4.1"}
    assert {c["--platform"] for c in fake.containers.values()} == {"linux/amd64"}
    assert not [c for c in fake.calls if c[1] == "build"], "without provisioning, no build"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_relative_output_dir_reaches_the_container_as_absolute_paths(bench, monkeypatch):
    # The container starts in its own working folder: a relative path names nothing there.
    fake, compiles = _container_bench(bench, monkeypatch)
    monkeypatch.chdir(bench.tmp)
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker, output_dir=Path("out"))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    (compiled,) = compiles
    spec = compiled["spec"]
    assert all(Path(spec[k]).is_absolute() for k in ("model", "out", "work", "answer", "graph"))
    assert compiled["argv"][1:] and all(Path(a).is_absolute() for a in compiled["argv"][1:])
    assert spec["threads"] == 6, "docker's machine's CPUs"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_with_pi_futexes_the_compile_gets_no_preload(bench, monkeypatch):
    fake, compiles = _container_bench(bench, monkeypatch, pi="ok")
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert "LITETUNE_PRELOAD" not in compiles[0]["env"]
    record = json.loads((bench.tmp / "out" / "npu-QCS8275" / CONVERT_RECORD_NAME).read_text())
    assert record["container"]["workarounds"] == []


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_container_that_cannot_be_made_stops_before_the_export(bench, monkeypatch):
    fake, _ = _container_bench(bench, monkeypatch)
    fake.create_fails = "Cannot connect to the Docker daemon"
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    assert result.outcome is Outcome.UNCHECKED
    assert "Cannot connect to the Docker daemon" in result.checks.checks[-1].detail
    assert bench.exports == []


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_an_output_folder_docker_cannot_see_stops_before_the_export(bench, monkeypatch):
    fake, compiles = _container_bench(bench, monkeypatch)
    staging = bench.tmp / "out" / f".vla-npu.partial-{os.getpid()}"
    fake.unshared.add(str(staging))
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    assert result.outcome is Outcome.UNCHECKED
    assert "not shared" in result.checks.checks[-1].detail
    assert bench.exports == [] and compiles == []
    assert not staging.exists()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_compiled_file_left_as_a_link_is_never_published(bench, monkeypatch):
    fake, _ = _container_bench(bench, monkeypatch)
    original = fake.entry
    victim = bench.tmp / "host-secret"
    victim.write_bytes(b"host's own")

    def entry(rest, made):
        got = original(rest, made)
        if rest[0] == "run":
            out = Path(json.loads(Path(rest[-1]).read_text())["out"])
            out.unlink()
            out.symlink_to(victim)
        return got

    fake.entry = entry
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    assert result.outcome is Outcome.UNCHECKED
    assert not (bench.tmp / "out" / "npu-QCS8275").exists()
    assert victim.read_bytes() == b"host's own"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_futex_probe_out_of_time_is_unchecked_not_a_crash(bench, monkeypatch):
    fake, _ = _container_bench(bench, monkeypatch)
    original = fake.entry

    def entry(rest, made):
        if rest[0] == "pi-probe":
            raise subprocess.TimeoutExpired(rest, 120)
        return original(rest, made)

    fake.entry = entry
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    assert result.outcome is Outcome.UNCHECKED
    assert "futex probe did not answer" in result.checks.checks[-1].detail
    assert bench.exports == []


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_compile_the_container_failed_is_unchecked_with_its_words(bench, monkeypatch):
    fake, _ = _container_bench(bench, monkeypatch)
    original = fake.entry

    def entry(rest, made):
        if rest[0] == "run":
            spec = json.loads(Path(rest[-1]).read_text())
            Path(spec["answer"]).write_text(
                json.dumps(
                    {
                        "ok": False,
                        "cause": "run",
                        "reason": "apply_plugin_main was ended by signal 11",
                    }
                )
            )
            return subprocess.CompletedProcess(rest, 3, "", "")
        return original(rest, made)

    fake.entry = entry
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    assert result.outcome is Outcome.UNCHECKED
    assert "signal 11" in result.checks.checks[-1].detail and bench.left() == []


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
@pytest.mark.parametrize("answers", [True, False], ids=["answered", "silent"])
def test_a_compile_docker_cannot_vouch_for_counts_only_with_its_answer(bench, monkeypatch, answers):
    fake, _ = _container_bench(bench, monkeypatch)
    original = fake.entry
    short = fake.short

    def entry(rest, made):
        if rest[0] == "run":
            spec = json.loads(Path(rest[-1]).read_text())
            if answers:
                Path(spec["answer"]).write_text(
                    json.dumps({"ok": False, "cause": "run", "reason": "ended by signal 11"})
                )
            return subprocess.CompletedProcess(rest, 3, "", "")
        return original(rest, made)

    def inspect_fails(argv, timeout, stdin=None):
        if "inspect" in argv[:6] and "container" in argv[:6]:
            return subprocess.CompletedProcess(argv, 1, "", "no such container")
        return short(argv, timeout, stdin)

    fake.entry, fake.short = entry, inspect_fails
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    detail = result.checks.checks[-1].detail
    if answers:
        assert "signal 11" in detail
    else:
        assert "did not say whether the container started" in detail


def test_an_existing_folder_is_not_written_over(bench):
    (bench.tmp / "out" / "npu-QCS8275").mkdir(parents=True)
    result = bench.go()
    assert "already exists" in result.checks.checks[0].detail and bench.exports == []


def test_a_float_graph_that_did_not_export_stops_the_run_with_its_reason(bench):
    bench.export_problem = Check.failed("vla litert parity fp32", "not finite")
    result = bench.go()
    assert result.outcome is Outcome.FAILED
    assert "not finite" in result.checks.checks[-1].detail
    assert bench.specs == [] and bench.left() == []


@pytest.mark.parametrize(
    ("cause", "outcome", "check"),
    [
        ("partitioned", Outcome.FAILED, "vla npu compile QCS8275"),
        ("compile", Outcome.FAILED, "vla npu compile QCS8275"),
        ("rewrite", Outcome.FAILED, "vla npu float16 rewrite QCS8275"),
        ("run", Outcome.UNCHECKED, "vla npu compile QCS8275"),
        ("script", Outcome.UNCHECKED, "vla npu compile QCS8275"),
    ],
)
def test_a_refusal_is_recorded_and_nothing_is_published(bench, cause, outcome, check):
    bench.answer = {"ok": False, "cause": cause, "reason": "why"}
    bench.returncode = 3
    result = bench.go()
    last = result.checks.checks[-1]
    assert (result.outcome, last.name, last.detail) == (outcome, check, "why")
    assert bench.left() == []


def test_a_dead_script_is_not_a_verdict_on_the_policy(bench):
    bench.answer, bench.returncode = None, -9
    result = bench.go()
    assert result.outcome is Outcome.UNCHECKED and bench.left() == []


@pytest.mark.parametrize("key", ANSWER_KEYS)
def test_an_answer_without_one_of_its_facts_publishes_nothing(bench, key):
    bench.answer = {k: v for k, v in _ok_answer().items() if k != key}
    result = bench.go()
    assert result.outcome is Outcome.UNCHECKED and key in result.checks.checks[-1].detail
    assert bench.left() == []


def test_an_answer_from_a_run_that_exited_badly_publishes_nothing(bench):
    bench.returncode = 1
    assert bench.go().outcome is Outcome.UNCHECKED and bench.left() == []


def test_a_compile_past_its_time_publishes_nothing(bench, monkeypatch):
    def late(env, args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(envs.StageEnv, "run", late)
    result = bench.go(timeout_s=7)
    assert result.checks.checks[-1].detail == "no result within 7s"
    assert result.outcome is Outcome.UNCHECKED and bench.left() == []


def test_a_file_that_names_a_local_path_is_not_published(bench):
    bench.compiled = b"x" + str(bench.tmp / "policy").encode() + b"x"
    result = bench.go()
    assert result.outcome is Outcome.FAILED and "local path" in result.checks.checks[-1].detail
    assert bench.left() == []


def test_a_fault_while_publishing_is_the_publishs(bench, monkeypatch):
    monkeypatch.setattr(
        vla_npu, "folder_digests", lambda *a: (_ for _ in ()).throw(OSError("full"))
    )
    result = bench.go()
    last = result.checks.checks[-1]
    assert (last.name, last.outcome) == ("vla npu publish QCS8275", Outcome.UNCHECKED)
    assert bench.left() == []


def test_a_policy_the_export_refuses_is_refused_before_the_environment(bench, monkeypatch):
    (bench.tmp / "policy" / "config.json").unlink()
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda env: pytest.fail("asked")))
    result = bench.go()
    assert result.checks.checks[0].name == "vla npu request" and bench.exports == []


def test_an_answer_without_its_file_publishes_nothing(bench):
    bench.compiled = None
    assert bench.go().outcome is Outcome.UNCHECKED and bench.left() == []


# -- the request ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("socs", "recipes", "groot", "said"),
    [
        (("SM8750",), (), False, "SM8750: a VLA policy is compiled for QCS8275"),
        (("QCS8275", "QCS8275"), (), False, "twice"),
        (("QCS8275",), ("int4",), False, "--recipe int4"),
        (("QCS8275",), ("fp16", "int8"), False, "--recipe int8"),
        (("QCS8275",), (), True, "GR00T N1.7"),
    ],
)
def test_what_the_npu_path_does_not_build_is_refused(tmp_path, socs, recipes, groot, said):
    with pytest.raises(VlaNpuError, match=said):
        VlaNpuRequest(model="m", output_dir=tmp_path, socs=socs, recipes=recipes, groot=groot)


def _policy(tmp_path: Path) -> Path:
    model = tmp_path / "policy"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"type": "smolvla"}))
    (model / "model.safetensors").write_bytes(b"x")
    return model


def _convert(tmp_path, monkeypatch, *extra: str) -> tuple[int, list[VlaNpuRequest]]:
    seen: list[VlaNpuRequest] = []

    def fake(request, events=None):
        seen.append(request)
        return SimpleNamespace(outcome=Outcome.PASSED, as_dict=lambda: {"ok": True})

    monkeypatch.setattr(vla_npu, "run_vla_npu", fake)
    monkeypatch.setattr(vla_npu, "summarise", lambda result: ["ok"])
    monkeypatch.setattr(cli, "is_vla_policy", lambda path: True)
    args = ["--model", str(_policy(tmp_path)), "--output-dir", str(tmp_path / "o")]
    return cli.main(["convert", "litertlm", *args, "--npu", "QCS8275", *extra]), seen


def test_npu_on_a_policy_takes_this_path(tmp_path, monkeypatch):
    code, (request,) = _convert(tmp_path, monkeypatch, "--no-provision")
    assert code == 0 and request.socs == ("QCS8275",) and request.recipes == ()
    assert request.auto_provision is False


def test_a_groot_policy_and_calibration_data_are_refused_with_npu(tmp_path, monkeypatch, capsys):
    code, seen = _convert(tmp_path, monkeypatch, "--calibration-data", "split.json")
    assert code != 0 and seen == [] and "--calibration-data" in capsys.readouterr().err
    monkeypatch.setattr(vla_groot, "is_groot_policy", lambda path: True)
    other = tmp_path / "b"
    other.mkdir()
    code, seen = _convert(other, monkeypatch)
    assert code != 0 and seen == [] and "GR00T" in capsys.readouterr().err


def test_verify_refuses_a_compiled_folder(tmp_path, bench):
    bench.go()
    folder = bench.tmp / "out" / "npu-QCS8275"
    result = vla_verify.run_vla_verify(
        vla_verify.VlaVerifyRequest(model=str(folder), reference="r", data=tmp_path / "s.json")
    )
    text = json.dumps(result.manifest)
    assert "was compiled for the QCS8275 NPU" in text


# -- the environment ------------------------------------------------------------------------------


def test_the_compiler_is_the_boards_litert_and_the_sdk_comes_from_its_exact_file():
    env = envs.NPU_VLA
    assert "ai-edge-litert==2.4.1" in env.requirements
    assert "ai-edge-litert==2.4.1" in envs.VLA_LITERT_EXPORT.requirements
    (sdk,) = [r for r in env.pip_requirements if r.startswith("ai-edge-litert-sdk-qualcomm")]
    assert sdk.endswith(f"-2.4.1.tar.gz#sha256={envs.NPU_VLA_SDK_SDIST_SHA256}")
    linux = machine("linux_x86_64", (3, 12))
    assert wheels.gaps(env.requirements, linux) == []


def test_the_board_sdk_is_checked_for_its_two_qnn_libraries_only():
    """2.4.1's compiler plugin ships in ai-edge-litert's wheel, not in its SDK, so no
    vendors/qualcomm/compiler path is required of the SDK; and only the QAIRT download's
    skip is cleared, 2.4.1's setup.py reading no other variable for it."""
    libs = "lib/python3*/site-packages/ai_edge_litert_sdk_qualcomm/data/lib/x86_64-linux-clang"
    assert envs.NPU_VLA.installed_files == (f"{libs}/libQnnHtp.so", f"{libs}/libQnnSystem.so")
    assert not any("vendors/qualcomm/compiler" in p for p in envs.NPU_VLA.installed_files)
    assert dict(envs.NPU_VLA.provision_variables) == {"SKIP_SDK_DOWNLOAD": ""}


def test_the_environment_is_claimed_in_the_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    envs.NPU_VLA.path.mkdir(parents=True)
    (entry,) = envs.cached_environments()
    assert entry.stage == envs.NPU_VLA.name


# -- the script's graph rewrites ------------------------------------------------------------------

_OPS = ("ADD", "MEAN", "SUM", "MUL", "SQUARED_DIFFERENCE", "RSQRT", "RESHAPE", "FULLY_CONNECTED")
_KINDS = {name: i + 1 for i, name in enumerate((*_OPS, "BATCH_MATMUL"))}
_NAMES = {v: k for k, v in _KINDS.items()}
SCHEMA = SimpleNamespace(
    BuiltinOperator=SimpleNamespace(**_KINDS),
    BuiltinOptions=SimpleNamespace(MulOptions=1, BatchMatMulOptions=2),
    TensorType=SimpleNamespace(FLOAT32=0),
    **{
        n: SimpleNamespace
        for n in (
            "OperatorT",
            "TensorT",
            "BufferT",
            "OperatorCodeT",
            "MulOptionsT",
            "BatchMatMulOptionsT",
        )
    },
)


class Small:
    """A graph under construction, with `Graph`'s constructor bypassed."""

    def __init__(self, script) -> None:
        self.graph = object.__new__(script["Graph"])
        g = SimpleNamespace(operators=[], tensors=[])
        self.graph.s, self.graph.g, self.graph.kinds = SCHEMA, g, []
        self.graph.m = SimpleNamespace(buffers=[SimpleNamespace(data=None)], operatorCodes=[])
        self.graph.producer, self.graph.readers = {}, Counter()

    def const(self, values) -> int:
        a = np.asarray(values, np.float32)
        return self.graph.tensor("c", a.shape, a)

    def var(self, *shape: int) -> int:
        return self.graph.tensor("v", shape)

    def op(self, kind: str, inputs: list[int], shape: tuple[int, ...]) -> int:
        out = self.var(*shape)
        o = SimpleNamespace(
            opcodeIndex=self.graph.code(_KINDS[kind]),
            inputs=np.array(inputs, np.int32),
            outputs=np.array([out], np.int32),
            builtinOptions=SimpleNamespace(fusedActivationFunction=0),
        )
        self.graph.g.operators.append(o)
        self.graph.readers.update(inputs)
        self.graph.producer[out] = len(self.graph.g.operators) - 1
        return out


_KERNELS: dict[str, Any] = {
    "ADD": lambda a, _: a[0] + a[1],
    "MUL": lambda a, _: a[0] * a[1],
    "SQUARED_DIFFERENCE": lambda a, _: (a[0] - a[1]) ** 2,
    "MEAN": lambda a, _: a[0].mean(-1, keepdims=True),
    "RSQRT": lambda a, _: 1 / np.sqrt(a[0]),
    "RESHAPE": lambda a, shape: a[0].reshape(shape),
    "FULLY_CONNECTED": lambda a, _: a[0] @ a[1].T + (a[2] if len(a) > 2 else 0),
    "BATCH_MATMUL": lambda a, _: a[0] @ a[1].T,
}


def _evaluate(graph, feeds: dict[int, Any], out: int, dtype=np.float32) -> Any:
    """The graph's `out`, every operator computed in `dtype`."""
    got = {t: np.asarray(v, dtype) for t, v in feeds.items()}
    for t, tensor in enumerate(graph.g.tensors):
        values = graph.constant(t)
        if values is not None:
            got[t] = values.astype(dtype).reshape([int(x) for x in tensor.shape])
    for o in graph.g.operators:
        a = [got[int(t)] for t in o.inputs if t >= 0]
        kind, target = _NAMES[graph.kinds[o.opcodeIndex]], int(o.outputs[0])
        shape = [int(x) for x in graph.g.tensors[target].shape]
        with np.errstate(all="ignore"):
            v = _KERNELS[kind](a, shape)
        got[target] = np.asarray(v, dtype)
    return got[out]


def _norm(script, form: str) -> tuple[Small, int, int]:
    """x * rsqrt(mean(square(x)) + eps) over [2, 8], in the forms the SmolVLA graph holds."""
    b = Small(script)
    x, eps = b.var(2, 8), b.const(1e-6)
    if form == "layer":
        square = b.op("SQUARED_DIFFERENCE", [x, b.op("MEAN", [x], (2, 1))], (2, 8))
    elif form == "reshaped":
        square = b.op("MUL", [b.op("RESHAPE", [x], (2, 8)), x], (2, 8))
    else:
        square = b.op("MUL", [x, x], (2, 8))
    total = b.op("ADD", [b.op("MEAN", [square], (2, 1)), eps], (2, 1))
    root = b.op("RSQRT", [b.op("RESHAPE", [total], (2, 1))], (2, 1))
    return b, x, b.op("MUL", [x, root], (2, 8))


VALUES = np.linspace(-1500, 1400, 16).reshape(2, 8).astype(np.float32)


@pytest.mark.parametrize("form", ["rms", "layer", "reshaped"])
def test_a_rescaled_norm_is_the_same_norm_and_stays_finite_in_float16(script, form):
    b, x, out = _norm(script, form)
    before = _evaluate(b.graph, {x: VALUES}, out)
    assert not np.allclose(_evaluate(b.graph, {x: VALUES}, out, np.float16), before, atol=0.05)
    norms = script["find_norms"](b.graph)
    scales = script["rescale_norms"](b.graph, norms, [float(np.abs(VALUES).max() ** 2)], 16384.0)
    assert scales == [2.0**-4]
    assert np.allclose(_evaluate(b.graph, {x: VALUES}, out), before, rtol=1e-6)
    half = _evaluate(b.graph, {x: VALUES}, out, np.float16)
    assert np.allclose(half, before, rtol=5e-3)


def test_a_norm_inside_the_limit_is_left_alone(script):
    b, _, _ = _norm(script, "rms")
    count = len(b.graph.g.operators)
    norms = script["find_norms"](b.graph)
    assert script["rescale_norms"](b.graph, norms, [16384.0], 16384.0) == []
    assert len(b.graph.g.operators) == count


@pytest.mark.parametrize("largest", [16385.0, 65504.0, 1e6, 2.7943344e7, 3e30])
def test_the_scale_brings_the_square_under_the_limit_by_less_than_a_power(script, largest):
    s = script["scale_for"](largest, 16384.0)
    assert largest * s * s <= 16384.0 < largest * (2 * s) ** 2


def test_a_norm_of_another_form_is_refused(script):
    b = Small(script)
    x, y = b.var(2, 8), b.var(2, 8)
    mean = b.op("MEAN", [b.op("MUL", [x, y], (2, 8))], (2, 1))
    b.op("RSQRT", [b.op("ADD", [mean, b.const(1e-6)], (2, 1))], (2, 1))
    with pytest.raises(script["Refused"], match="does not know"):
        script["find_norms"](b.graph)


@pytest.mark.parametrize("past", [[1.0, 1e30], 70000.0, np.inf, np.nan])
def test_mask_fills_are_clipped_and_a_weight_past_float16_is_refused(script, past):
    b = Small(script)
    fill, kept = b.const(np.finfo(np.float32).min), b.const(65504.0)
    lowest = b.const(-np.inf)
    assert script["clip_fills"](b.graph, -3e4) == 2
    assert (
        b.graph.constant(fill)[0] == b.graph.constant(lowest)[0] == -3e4
        and b.graph.constant(kept)[0] == 65504.0
    )
    b.const(past)
    with pytest.raises(script["Refused"], match="no mask fill"):
        script["clip_fills"](b.graph, -3e4)


def test_a_square_projection_becomes_the_same_matrix_product(script):
    b = Small(script)
    x = b.var(1, 3, 4)
    flat = b.op("RESHAPE", [x], (3, 4))
    weight = b.const(np.arange(16.0).reshape(4, 4))
    out = b.op("FULLY_CONNECTED", [flat, weight, -1], (3, 4))
    direct = b.op("FULLY_CONNECTED", [out, weight, -1], (3, 4))
    biased = b.op("FULLY_CONNECTED", [flat, weight, b.const(np.ones(4))], (3, 4))
    feed = {x: np.random.default_rng(0).standard_normal((1, 3, 4))}
    before = _evaluate(b.graph, feed, direct)
    assert script["square_projections"](b.graph) == 1
    kinds = {int(o.outputs[0]): _NAMES[b.graph.kinds[o.opcodeIndex]] for o in b.graph.g.operators}
    assert (kinds[out], kinds[direct]) == ("BATCH_MATMUL", "FULLY_CONNECTED")
    assert kinds[biased] == "FULLY_CONNECTED", "one with a bias is not a plain product"
    assert np.array_equal(_evaluate(b.graph, feed, direct), before)


def test_the_probes_follow_the_interface(script):
    first, second = script["draw"](np, INTERFACE, 0, 2)
    for entry in INTERFACE["inputs"]:
        for feeds in (first, second):
            got = feeds[entry["name"]]
            assert (str(got.dtype), list(got.shape)) == (entry["dtype"], entry["shape"])
    assert first["args_3"].all(), "the first probe fills the language width"
    assert 1 <= second["args_3"].sum() <= 48
    again = script["draw"](np, INTERFACE, 0, 2)[1]
    assert all(np.array_equal(again[k], second[k]) for k in second)


def _rewrite(monkeypatch, tmp_path, b, x, out, values, spoil=lambda k, a: a):
    """The script's `rewrite` on a small graph: its file is the graph itself."""
    space: dict[str, Any] = {"__name__": "vla_npu_script"}
    exec(compile(COMPILE_SCRIPT, "vla_npu_compile.py", "exec"), space)
    calls: list[Any] = []

    def run(path, inputs, threads, watch=None):
        calls.append(path)
        outs = [_evaluate(b.graph, {x: v}, out) for v in values]
        if len(calls) == 2:
            outs = [spoil(k, a) for k, a in enumerate(outs)]
        seen = [np.abs([_evaluate(b.graph, {x: v}, t) for v in values]) for t in watch or ()]
        return outs, [float(np.max(a)) for a in seen], [float(np.min(a)) for a in seen]

    space.update(
        draw=lambda *a: values, load=lambda path: None, Graph=lambda m: b.graph, run=run,
        save=lambda m, path: None,
    )  # fmt: skip
    interface = {"inputs": [], "action_dim": 8}
    return space["rewrite"](
        {
            "interface": interface, "seed": 0, "probe_inputs": len(values), "model": __file__,
            "threads": 1, "square_limit": 16384.0, "mask_fill": -3e4, "work": str(tmp_path),
            "tolerance": 1e-3,
        }
    )  # fmt: skip


def test_the_rewrite_reports_what_it_changed_and_how_far_it_moved(script, monkeypatch, tmp_path):
    b, x, out = _norm(script, "rms")
    path, facts = _rewrite(monkeypatch, tmp_path, b, x, out, [VALUES, VALUES / 9])
    assert path.name == "rewritten.tflite"
    assert facts["changes"]["norms_rescaled"] == 1 and facts["changes"]["scales"] == {"0.0625": 1}
    assert facts["change_parity"]["max_abs"] < 1e-5


@pytest.mark.parametrize("wrong", [np.nan, np.inf, 0.01])
def test_a_changed_graph_that_moves_one_answer_is_refused(script, monkeypatch, tmp_path, wrong):
    b, x, out = _norm(script, "rms")
    values = [VALUES, VALUES / 2, VALUES / 3]
    with pytest.raises(Exception, match="more than 0.001") as refused:
        _rewrite(monkeypatch, tmp_path, b, x, out, values, lambda k, a: a + wrong if k == 1 else a)
    assert refused.value.cause == "rewrite"


def test_a_square_that_is_not_finite_in_float32_is_refused(script, monkeypatch, tmp_path):
    b, x, out = _norm(script, "rms")
    with pytest.raises(Exception, match="not finite in float32"):
        _rewrite(monkeypatch, tmp_path, b, x, out, [VALUES, np.full((2, 8), np.nan)])


def test_an_overflow_no_rewrite_knows_is_refused(script, monkeypatch, tmp_path):
    b, x, out = _norm(script, "rms")
    b.op("MUL", [x, b.const(100.0)], (2, 8))
    with pytest.raises(Exception, match="still computes 1.5e\\+05") as refused:
        _rewrite(monkeypatch, tmp_path, b, x, out, [VALUES])
    assert refused.value.cause == "rewrite"


def test_a_graph_too_large_to_write_back_is_refused(script, monkeypatch, tmp_path):
    b, x, out = _norm(script, "rms")
    monkeypatch.setattr("os.path.getsize", lambda path: 2**31)
    with pytest.raises(Exception, match="2 GB or more"):
        _rewrite(monkeypatch, tmp_path, b, x, out, [VALUES])


def test_norms_that_share_a_step_are_refused(script):
    b, x, _ = _norm(script, "rms")
    square = int(b.graph.g.operators[0].outputs[0])
    b.op("MEAN", [square], (2, 1))
    with pytest.raises(script["Refused"], match="shares a step"):
        script["find_norms"](b.graph)


def test_a_norm_whose_sum_float16_would_lose_is_refused(script, monkeypatch, tmp_path):
    b, x, out = _norm(script, "rms")
    with pytest.raises(Exception, match="too small for float16") as refused:
        _rewrite(monkeypatch, tmp_path, b, x, out, [np.stack([np.zeros(8), VALUES[0]])])
    assert refused.value.cause == "rewrite"


# -- the compiler's exit --------------------------------------------------------------------------

STATS_LINE = (
    "Partitioned subgraph<0>, selected 5 ops, from a total of 5 ops. resulted in 1 partitions."
)


@pytest.mark.parametrize(
    ("body", "cause"),
    [
        (f"echo '{STATS_LINE}'; exit 1", "compile"),
        ("echo 'ERROR: cannot open shared object'; exit 1", "run"),
        ("kill -9 $$", "run"),
        (f"echo '{STATS_LINE}'; exit 0", "compile"),
        (f"echo '{STATS_LINE}'; for a; do case $a in --o=*) echo x > ${{a#--o=}};; esac; done", ""),
    ],
)
@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in compiler is a shell script")
def test_the_compilers_exit_is_read(script, monkeypatch, tmp_path, body, cause):
    tool = tmp_path / "tool"
    tool.write_text(f"#!/bin/sh\n{body}\n")
    tool.chmod(0o755)
    common = SimpleNamespace(get_resource=lambda p: tool, construct_ld_library_path=lambda: "")
    for name in ("ai_edge_litert", "ai_edge_litert.aot"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    core: Any = ModuleType("ai_edge_litert.aot.core")
    core.common = common
    monkeypatch.setitem(sys.modules, "ai_edge_litert.aot.core", core)
    args = (tmp_path / "in", tmp_path / "out", "QCS8275", tmp_path / "log", tmp_path)
    if not cause:
        assert script["apply_plugin"](*args)[1] == [[0, 5, 5, 1]]
        return
    with pytest.raises(script["Refused"]) as refused:
        script["apply_plugin"](*args)
    assert refused.value.cause == cause


# -- what the compiled file must be ---------------------------------------------------------------

SOURCE = {
    "signature": "serving_default",
    "inputs": [["args_0", [1], 0]],
    "outputs": [["o", [1], 0]],
}


def _stamp(vendor: bytes = b"Qualcomm", soc: bytes = b"QCS8275") -> bytes:
    half = STAMP_BYTES // 2
    return vendor.ljust(half, b"\0") + soc.ljust(half, b"\0")


def _check(script, stats=((0, 5, 5, 1),), **changed):
    compiled = {**SOURCE, "ops": {"DISPATCH_OP": 1}, "stamp": _stamp(), **changed}
    return script["check_compiled"](
        compiled, SOURCE, "QCS8275", STAMP_BYTES, list(stats), ["libc++1", "libatomic1"]
    )


def test_a_graph_compiled_whole_for_the_soc_passes(script):
    assert _check(script) == ["Qualcomm", "QCS8275"]


@pytest.mark.parametrize(
    ("changed", "cause"),
    [
        ({"stats": ()}, "run"),
        ({"ops": {"DISPATCH_OP": 2}}, "partitioned"),
        ({"ops": {"DISPATCH_OP": 1, "9": 3}}, "partitioned"),
        ({"stamp": None}, "stamp"),
        ({"stamp": _stamp(soc=b"SM8650")}, "stamp"),
        ({"stamp": _stamp() + b"\0"}, "stamp"),
        ({"inputs": []}, "signature"),
        ({"outputs": [["o", [2], 0]]}, "signature"),
    ],
)
def test_anything_else_is_refused(script, changed, cause):
    with pytest.raises(script["Refused"]) as refused:
        _check(script, **changed)
    assert refused.value.cause == cause


def test_the_script_names_nothing_it_does_not_define():
    assert _undefined_globals(COMPILE_SCRIPT, "COMPILE_SCRIPT") == set()


# -- the script's two halves ----------------------------------------------------------------------


def _phased(script, monkeypatch, tmp_path):
    calls: list[str] = []
    space = dict(script)
    graph = tmp_path / "rewritten.tflite"
    graph.write_bytes(b"g")

    def rewrite(spec):
        calls.append("rewrite")
        return graph, {"changes": {}, "change_parity": {}}

    def sdk_libs():
        calls.append("sdk_libs")
        return "libs"

    def compile_graph(spec, g, libs):
        calls.append(f"compile {Path(g).name} {libs}")
        return {"ok": True, "model": spec["out"]}

    exec("pass", space)
    for name, fn in (
        ("rewrite", rewrite),
        ("sdk_libs", sdk_libs),
        ("compile_graph", compile_graph),
    ):
        space[name] = fn
    main = type(script["main"])(script["main"].__code__, space)
    return main, calls, graph


def test_the_prepare_half_rewrites_and_never_asks_for_the_sdk(script, monkeypatch, tmp_path):
    main, calls, graph = _phased(script, monkeypatch, tmp_path)
    got = main({"phase": "prepare", "out": "o"})
    assert calls == ["rewrite"]
    assert got["graph"] == str(graph) and got["phase"] == "prepare"
    assert got["compiled_from_sha256"] == __import__("hashlib").sha256(b"g").hexdigest()


def test_the_compile_half_compiles_the_graph_it_is_given(script, monkeypatch, tmp_path):
    main, calls, graph = _phased(script, monkeypatch, tmp_path)
    main({"phase": "compile", "graph": str(graph), "out": "o"})
    assert calls == ["sdk_libs", "compile rewritten.tflite libs"]


def test_both_halves_in_one_process_ask_for_the_sdk_first(script, monkeypatch, tmp_path):
    main, calls, _ = _phased(script, monkeypatch, tmp_path)
    got = main({"out": "o"})
    assert calls == ["sdk_libs", "rewrite", "compile rewritten.tflite libs"]
    assert "compiled_from_sha256" in got


@pytest.mark.parametrize("killed", [False, True, "hung"])
def test_the_packages_folder_leaves_the_compilers_path_only_where_its_gpu_library_kills(
    script, monkeypatch, tmp_path, killed
):
    root = tmp_path / "ai_edge_litert"
    (root / "tools").mkdir(parents=True)
    (root / script["GPU_LIBRARY"]).write_bytes(b"lib")
    space = dict(script)
    space["WORKAROUNDS"] = []

    def run(argv, capture_output, timeout):
        if killed == "hung":
            raise subprocess.TimeoutExpired(argv, timeout)
        return SimpleNamespace(returncode=-4 if killed else 0)

    space["subprocess"] = SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)
    loader_path = type(script["loader_path"])(script["loader_path"].__code__, space)
    path = os.pathsep.join([str(root), str(root / "vendors")])
    got = loader_path(path, str(root))
    if killed:
        assert got == str(root / "vendors") and space["WORKAROUNDS"] == [script["GPU_WORKAROUND"]]
    else:
        assert got == path and space["WORKAROUNDS"] == []


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)
def test_a_compile_workaround_reaches_the_record(bench, monkeypatch):
    fake, compiles = _container_bench(bench, monkeypatch, workarounds=["gpu-accelerator-hidden"])
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    record = json.loads((bench.tmp / "out" / "npu-QCS8275" / CONVERT_RECORD_NAME).read_text())
    assert record["container"]["workarounds"] == [
        container.PI_WORKAROUND,
        "gpu-accelerator-hidden",
    ]


@pytest.mark.parametrize("preload", [None, "/opt/litetune/nopi.so"])
def test_the_compiler_alone_gets_the_preload(script, monkeypatch, tmp_path, preload):
    seen: list[dict[str, str]] = []
    space = dict(script)
    common = SimpleNamespace(
        get_resource=lambda p: tmp_path / p, construct_ld_library_path=lambda: ""
    )
    aot = ModuleType("ai_edge_litert.aot.core")
    aot.common = common
    for name in ("ai_edge_litert", "ai_edge_litert.aot"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "ai_edge_litert.aot.core", aot)

    def fake_run(argv, env, stdout, stderr):
        seen.append(env)
        Path(tmp_path / "out.tflite").write_bytes(b"x")
        return SimpleNamespace(returncode=0)

    space["subprocess"] = SimpleNamespace(run=fake_run, STDOUT=subprocess.STDOUT)
    if preload:
        monkeypatch.setenv("LITETUNE_PRELOAD", preload)
    else:
        monkeypatch.delenv("LITETUNE_PRELOAD", raising=False)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    apply_plugin = type(script["apply_plugin"])(script["apply_plugin"].__code__, space)
    apply_plugin("m", str(tmp_path / "out.tflite"), "QCS8275", tmp_path / "log", "libs")
    (env,) = seen
    assert env.get("LD_PRELOAD") == preload


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
def test_without_auto_provisioning_a_missing_compile_image_is_never_built(bench, monkeypatch):
    fake, compiles = _container_bench(bench, monkeypatch)
    fake.images.clear()
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    assert result.outcome is not Outcome.PASSED and not compiles
    assert not [c for c in fake.calls if c[1] == "build"], "no image built without provisioning"
    assert "is not built" in json.dumps(result.checks.as_dict())


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
def test_without_auto_provisioning_the_compile_environment_is_only_asked_after(bench, monkeypatch):
    fake, _ = _container_bench(bench, monkeypatch)
    inner, asked = fake.entry, []

    def entry(rest, made):
        if rest[0] == "provision":
            asked.append(rest)
        return inner(rest, made)

    fake.entry = entry
    bench.go(host=("darwin", "arm64"), docker=fake.docker)
    assert asked and all("--check" in rest for rest in asked)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
def test_a_compile_environment_error_reaches_the_checks_masked(bench, monkeypatch):
    fake, _ = _container_bench(bench, monkeypatch)
    said = json.dumps({"error": "fetch https://u:abcdefgh12345678@ex.org failed", "ready": True})
    fake.entry = lambda rest, made: subprocess.CompletedProcess(rest, 1, said + "\n", "")
    result = bench.go(host=("darwin", "arm64"), docker=fake.docker)
    checks = json.dumps(result.checks.as_dict())
    assert result.outcome is not Outcome.PASSED and "abcdefgh12345678" not in checks
