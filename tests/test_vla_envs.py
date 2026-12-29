"""The VLA stage environments, and the per-environment Python floor and host rule they brought.

lerobot 0.7.1 is a `py3-none-any` wheel with `requires_python >=3.12`, so PyPI's file lists
(`wheels`) admit it on 3.11 and pip would refuse it only after resolving. The floor refuses it
first, by name; these tests hold that, and hold that no existing environment moved.
"""

from __future__ import annotations

import hashlib
import sys

import pytest
from conftest import machine, mark_provisioned
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from litetune import envs, wheels
from litetune.envs import VLA, VLA_SIM, StageEnv

# Every environment defined before the VLA ones. None of them has a floor or a host rule, so
# each identity is still the formula's: interpreter version, then the pins, sorted (plus the
# install fields for the three that set them).
_EARLIER = (
    envs.RUNTIME,
    envs.EXPORT,
    envs.EXPORT_VISION,
    envs.TRAIN,
    envs.TRAIN_VISION,
    envs.TRAIN_AUDIO,
    envs.EMBED_TRAIN,
    envs.NPU_QUALCOMM,
    envs.NPU_LLM,
    envs.EMBED_EXPORT,
    envs.NPU_INTEL,
    envs.ONNX_RUNTIME,
    envs.ONNX_EXPORT,
)


def _host(monkeypatch, name: str, python: tuple[int, int]) -> wheels.Host:
    host = machine(name, python)
    monkeypatch.setattr(envs.wheels, "current_host", lambda: host)
    return host


def _tripwires(monkeypatch) -> list[str]:
    reached: list[str] = []
    monkeypatch.setattr(envs.venv.EnvBuilder, "create", lambda *a, **k: reached.append("venv"))
    monkeypatch.setattr(envs, "_run_guarded", lambda *a, **k: reached.append("pip"))
    return reached


def _pins(env: StageEnv) -> dict[str, str]:
    pins: dict[str, str] = {}
    for requirement in env.requirements:
        pinned = wheels.pin(requirement)
        assert pinned is not None, requirement
        pins[wheels.canonical(pinned[0])] = pinned[1]
    return pins


# ---------------------------------------------------------------------------
# Nothing that existed moved
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env", _EARLIER, ids=lambda e: e.name)
def test_earlier_environments_have_no_floor_and_keep_their_identity(env):
    assert env.python_floor is None and env.only_on is None
    assert env.lowest_python == envs.STAGE_PYTHON_MIN
    plain = not (
        env.install_as or env.pip_options or env.provision_variables or env.installed_files
    )
    if plain and not any(Requirement(r).marker for r in env.requirements):
        payload = "\n".join((sys.version.split()[0], *sorted(env.requirements)))
        assert env.identity == hashlib.sha256(payload.encode()).hexdigest()[:12]


def test_the_floor_and_the_host_rule_are_not_part_of_the_identity():
    plain = StageEnv(name="x", requirements=("lerobot==0.7.1",))
    floored = StageEnv(
        name="x",
        requirements=("lerobot==0.7.1",),
        python_floor=(3, 12),
        only_on=(wheels.linux_x86_64, "Linux x86-64"),
    )
    assert plain.identity == floored.identity


# ---------------------------------------------------------------------------
# What the VLA environments pin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env", [VLA, VLA_SIM], ids=lambda e: e.name)
def test_every_vla_requirement_is_an_exact_pin(env):
    for requirement in env.requirements:
        assert wheels.pin(requirement) is not None, requirement
        assert Requirement(requirement).marker is None, requirement


def test_vla_pins_lerobot_071_with_the_extras_its_stages_use():
    lerobot = Requirement(VLA.requirements[0])
    assert (lerobot.name, str(lerobot.specifier)) == ("lerobot", "==0.7.1")
    assert lerobot.extras == {"smolvla", "peft", "dataset"}
    pins = _pins(VLA)
    assert {k: pins[k] for k in ("torch", "onnx", "onnxscript", "onnxruntime")} == {
        "torch": "2.15.0",
        "onnx": "1.24.0",
        "onnxscript": "0.7.2",
        "onnxruntime": "1.32.0",
    }
    # lerobot 0.7.1's own ranges (its `requires_dist`, PyPI's JSON API, read 2026-12-20).
    assert pins["transformers"] in SpecifierSet(">=5.22.0,<5.23.0")
    assert pins["numpy"] in SpecifierSet(">=2.0.0,<2.6.0")
    assert pins["torch"] in SpecifierSet(">=2.7,<2.16.0")
    assert pins["peft"] in SpecifierSet(">=0.18.0,<1.0.0")
    assert pins["accelerate"] in SpecifierSet(">=1.14.0,<2.0.0")
    assert pins["num2words"] in SpecifierSet(">=0.5.14,<0.6.0")
    assert pins["huggingface-hub"] in SpecifierSet(">=1.31.0,<3.0.0")
    assert pins["datasets"] in SpecifierSet(">=4.8.0,<6.0.0")
    assert pins["pyarrow"] in SpecifierSet(">=21.0.0,<30.0.0")
    assert VLA.python_floor == (3, 12)
    assert VLA.only_on is None
    assert VLA.system_requirements == ("ffmpeg",)


def test_vla_sim_is_vla_plus_libero():
    lerobot = Requirement(VLA_SIM.requirements[0])
    assert lerobot.extras == {"smolvla", "peft", "dataset", "libero"}
    assert str(lerobot.specifier) == "==0.7.1"
    assert VLA_SIM.requirements[1 : len(VLA.requirements)] == VLA.requirements[1:]
    assert _pins(VLA_SIM)["hf-libero"] == "0.1.6"
    # hf-libero 0.1.6's own range: from MuJoCo 3.4.0 one libero_spatial start state no longer
    # settles (huggingface/lerobot#4390).
    assert _pins(VLA_SIM)["mujoco"] in SpecifierSet(">=3.0.0,<3.4.0")
    assert VLA_SIM.system_requirements == (
        "libegl1",
        "libgl1",
        "libosmesa6",
        "libglib2.0-0",
        "ffmpeg",
    )
    assert VLA_SIM.python_floor == (3, 12)
    assert VLA_SIM.identity != VLA.identity


def test_both_are_claimed_in_the_cache_listing(monkeypatch, tmp_path):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path))
    for env in (VLA, VLA_SIM):
        mark_provisioned(env)
    claimed = {e.path.name: e.stage for e in envs.cached_environments()}
    assert claimed[VLA.path.name] == "vla"
    assert claimed[VLA_SIM.path.name] == "vla-sim"


# ---------------------------------------------------------------------------
# The floor, refused by name before anything is built
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["linux_x86_64", "macosx_arm64"])
def test_python_311_is_stopped_by_the_floor_and_by_numpy(name):
    """numpy 2.5.5 has no cp311 wheel; the floor refuses 3.11 first, by name."""
    gaps = wheels.gaps(VLA.requirements, machine(name, (3, 11)))
    assert [g.release.requirement for g in gaps] == ["numpy==2.5.5"]


@pytest.mark.parametrize("allowed", [False, True], ids=["default", "opted-out"])
def test_the_vla_floor_is_refused_before_a_venv_or_pip(monkeypatch, tmp_path, allowed):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path))
    if allowed:
        monkeypatch.setenv(envs.ALLOW_MISSING_WHEELS, "1")
    reached = _tripwires(monkeypatch)
    _host(monkeypatch, "linux_x86_64", (3, 11))

    with pytest.raises(RuntimeError) as caught:
        VLA.provision()

    assert str(caught.value) == "environment 'vla' needs at least python3.12; this is python3.11"
    assert reached == []
    assert VLA.refusal() == str(caught.value)
    assert VLA.unready_detail.endswith("and needs at least python3.12; this is python3.11")


@pytest.mark.parametrize("minor", [12, 13])
@pytest.mark.parametrize("name", ["linux_x86_64", "macosx_arm64", "win_amd64"])
def test_vla_is_buildable_from_312(monkeypatch, name, minor):
    _host(monkeypatch, name, (3, minor))
    assert VLA.refusal() is None


def test_an_environment_without_a_floor_takes_litetunes(monkeypatch):
    _host(monkeypatch, "linux_x86_64", (3, 12))
    assert envs.TRAIN.refusal() is None
    _host(monkeypatch, "linux_x86_64", (3, 11))
    assert (
        envs.TRAIN.refusal() == "environment 'train' needs at least python3.12; this is python3.11"
    )


def test_the_pythons_offered_start_at_the_floor(monkeypatch):
    """torchcodec 0.17.0 stops VLA at 3.15; the advice names 3.12 to 3.14, never 3.11 below
    the floor."""
    host = _host(monkeypatch, "linux_x86_64", (3, 15))
    reason = VLA.unprovisionable(host)
    assert reason is not None and "torchcodec==0.17.0" in reason
    advice = "every pin has its wheel for python3.12, python3.13, python3.14 -- run litetune"
    assert advice in reason


# ---------------------------------------------------------------------------
# VLA_SIM is built on Linux only, x86-64 or aarch64
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["macosx_arm64", "win_amd64"])
def test_vla_sim_refuses_other_hosts_by_name(monkeypatch, tmp_path, name):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path))
    monkeypatch.setenv(envs.ALLOW_MISSING_WHEELS, "1")
    reached = _tripwires(monkeypatch)
    host = _host(monkeypatch, name, (3, 12))

    with pytest.raises(RuntimeError) as caught:
        VLA_SIM.provision()

    assert str(caught.value).startswith(
        f"environment 'vla-sim' is built on Linux x86-64 or aarch64 only; this is {host.platform}"
    )
    assert reached == []


def test_vla_sim_builds_on_linux_x86_64_with_bddl_from_source(monkeypatch):
    """bddl 1.0.1 is an sdist only, and hf-libero 0.1.6 requires exactly it."""
    _host(monkeypatch, "linux_x86_64", (3, 12))
    assert VLA_SIM.refusal() is None
    assert wheels.PUBLISHED["hf-libero==0.1.6"].requires == ("robosuite==1.4.0", "bddl==1.0.1")
    assert not wheels.PUBLISHED["bddl==1.0.1"].wheels()


def test_vla_sim_on_linux_x86_64_below_the_floor_names_the_floor(monkeypatch):
    _host(monkeypatch, "linux_x86_64", (3, 11))
    assert VLA_SIM.refusal() == (
        "environment 'vla-sim' needs at least python3.12; this is python3.11"
    )


# ---------------------------------------------------------------------------
# The LiteRT runtime in the VLA environments, and the LiteRT export environment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env", [VLA, VLA_SIM], ids=lambda e: e.name)
def test_every_vla_runtime_environment_carries_the_runtime_the_export_checked_with(env):
    """verify serves a LiteRT VLA folder from the environment that serves the ONNX one, on the
    ai-edge-litert the export ran the converted policy on for parity."""
    assert _pins(env)["ai-edge-litert"] == "2.4.1"
    assert _pins(env)["ai-edge-litert"] == _pins(envs.VLA_LITERT_EXPORT)["ai-edge-litert"]
    assert _pins(env)["ai-edge-litert"] == _pins(envs.VLA_GROOT)["ai-edge-litert"]


def test_the_litert_export_environment_pins_what_the_probe_converted_with():
    env = envs.VLA_LITERT_EXPORT
    assert env.name == "vla-litert-export"
    for requirement in env.requirements:
        assert wheels.pin(requirement) is not None, requirement
        assert Requirement(requirement).marker is None, requirement
    lerobot = Requirement(env.requirements[0])
    assert (lerobot.name, str(lerobot.specifier), lerobot.extras) == (
        "lerobot",
        "==0.7.1",
        # `dataset`: the frames int4's GPTQ step calibrates on.
        {"smolvla", "dataset"},
    )
    pins = _pins(env)
    # The dataset reader at VLA's versions, and PyAV, which the GPTQ step decodes with.
    assert {k: pins[k] for k in ("datasets", "pyarrow", "pandas", "torchcodec", "av")} == {
        k: _pins(envs.VLA)[k] for k in ("datasets", "pyarrow", "pandas", "torchcodec", "av")
    }
    assert {
        k: pins[k]
        for k in ("torch", "litert-torch", "ai-edge-litert", "litert-quantizer", "jax", "jaxlib")
    } == {
        "torch": "2.14.1",
        "litert-torch": "0.11.1",
        "ai-edge-litert": "2.4.1",
        "litert-quantizer": "0.12.0",
        "jax": "0.12.2",
        "jaxlib": "0.12.2",
    }
    # litert-torch 0.11.1's own ranges (its `requires_dist`, PyPI's JSON API, read 2026-12-20).
    assert pins["torch"] in SpecifierSet(">=2.4.0,<2.16.0")
    assert pins["litert-quantizer"] in SpecifierSet("==0.12.*")
    assert pins["litert-converter"] in SpecifierSet("==0.6.*")
    assert pins["ai-edge-litert"] in SpecifierSet(">=2.4.1,<2.5.0")
    # lerobot 0.7.1's.
    assert pins["torch"] in SpecifierSet(">=2.7,<2.16.0")
    assert pins["transformers"] in SpecifierSet(">=5.22.0,<5.23.0")
    assert pins["numpy"] in SpecifierSet(">=2.0.0,<2.6.0")
    # The policy is loaded by the transformers and numpy the VLA environment tunes with.
    vla = _pins(VLA)
    for name in ("transformers", "tokenizers", "safetensors", "numpy", "ai-edge-litert"):
        assert pins[name] == vla[name], name
    assert env.python_floor == (3, 12)
    assert env.identity not in {VLA.identity, VLA_SIM.identity}


@pytest.mark.parametrize("name", ["macosx_arm64", "linux_x86_64"])
def test_the_litert_export_environment_builds_on_macos_arm64_and_linux_x86_64(monkeypatch, name):
    _host(monkeypatch, name, (3, 12))
    assert envs.VLA_LITERT_EXPORT.refusal() is None


@pytest.mark.parametrize("name", ["win_amd64", "linux_aarch64"])
def test_the_litert_export_environment_is_refused_where_litert_converter_has_no_wheel(
    monkeypatch, tmp_path, name
):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path))
    reached = _tripwires(monkeypatch)
    _host(monkeypatch, name, (3, 12))
    refusal = envs.VLA_LITERT_EXPORT.refusal()
    assert refusal is not None and "litert-converter==0.6.0" in refusal
    with pytest.raises(RuntimeError):
        envs.VLA_LITERT_EXPORT.provision()
    assert reached == []


def test_the_litert_export_environment_is_claimed_in_the_cache_listing(monkeypatch, tmp_path):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path))
    mark_provisioned(envs.VLA_LITERT_EXPORT)
    claimed = {e.path.name: e.stage for e in envs.cached_environments()}
    assert claimed[envs.VLA_LITERT_EXPORT.path.name] == "vla-litert-export"
