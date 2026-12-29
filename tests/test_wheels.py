"""What PyPI lists for each pin, and what that means for each machine.

The table in `litetune.wheels` is copied from PyPI's JSON API, file name by
file name. These tests hold it to that shape -- every pin has an entry, every
entry is the release it claims to be -- and pin what it decides, machine by
machine, so a pin moved without reading its files in fails here rather than
refusing or admitting a machine on stale facts.
"""

from __future__ import annotations

from collections.abc import Iterable

import pytest
from conftest import MACHINES, machine
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

from litetune import envs, wheels
from litetune.wheels import PUBLISHED, Host, Release, canonical, gaps

STAGES = (
    envs.RUNTIME,
    envs.EXPORT,
    envs.EXPORT_VISION,
    envs.TRAIN,
    envs.TRAIN_VISION,
    envs.TRAIN_AUDIO,
    envs.TRAIN_QLORA,
    envs.TRAIN_VISION_QLORA,
    envs.VIDEO_FRAMES,
    envs.EMBED_TRAIN,
    envs.NPU_QUALCOMM,
    envs.NPU_LLM,
    envs.NPU_VLA,
    envs.EMBED_EXPORT,
    envs.NPU_INTEL,
    envs.ONNX_RUNTIME,
    envs.ONNX_RUNTIME_CUDA,
    envs.ONNX_RUNTIME_WEBGPU,
    envs.ONNX_EXPORT,
    envs.ONNX_MOBIUS,
    envs.VLA,
    envs.VLA_SIM,
    envs.VLA_LITERT_EXPORT,
)


def _blocking(env: envs.StageEnv, name: str, minor: int) -> list[str]:
    host = machine(name, (3, minor))
    return sorted(g.release.requirement for g in gaps(env.requirements, host))


# ---------------------------------------------------------------------------
# The table is what it says it is
# ---------------------------------------------------------------------------


def test_every_pin_has_its_wheels_on_record():
    """A pin moved without reading its release in would be judged on nothing.

    `gaps` does not judge a requirement it has no release for -- that is what
    keeps a test's `pyyaml==6.0.2` out of it -- so for the stages' own pins,
    absence has to fail here instead. The exact requirements behind each pin
    are followed too: `litert-lm-api` is in no environment's list, and it is
    the package Windows on ARM64 has no wheel for.
    """
    pending = [r for env in STAGES for r in env.requirements]
    seen: set[str] = set()
    while pending:
        requirement = pending.pop()
        pinned = wheels.pin(requirement)
        assert pinned is not None, requirement
        name, version = pinned
        key = f"{canonical(name)}=={version}"
        if key in wheels.OFF_PYPI:
            # Installed from its own archive, by sha256: there is no PyPI file list to read.
            assert any(pin == requirement for env in STAGES for pin, _ in env.install_as), key
            continue
        assert key in PUBLISHED, f"{requirement}: read https://pypi.org/pypi/{name}/{version}/json"
        if key not in seen:
            seen.add(key)
            pending.extend(PUBLISHED[key].requires)


@pytest.mark.parametrize("release", list(PUBLISHED.values()), ids=lambda r: r.requirement)
def test_every_release_on_record_is_the_one_it_names(release: Release):
    """Its source is its own JSON URL, and every file is a file of that release."""
    name, _, version = release.requirement.partition("==")
    assert release.source == f"https://pypi.org/pypi/{name}/{version}/json"
    assert release.files, "a release with no files would refuse everything"
    for filename in release.files:
        if filename.endswith(".whl"):
            # Read as pip reads it, which also refuses a name that is not a wheel's.
            wheel_name, file_version, _, _ = parse_wheel_filename(filename)
            assert str(file_version) == version, filename
            assert canonical(wheel_name) == canonical(name), filename
        else:
            # An sdist's may keep its `-` (`ordered-set-4.1.0.tar.gz`): the version is last.
            sdist_name, sdist_version = filename.removesuffix(".tar.gz").rsplit("-", 1)
            assert sdist_version == version, filename
            assert canonical(sdist_name) == canonical(name), filename


# ---------------------------------------------------------------------------
# What it decides, machine by machine
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "name", "minor", "blocking"),
    [
        # Linux x86-64 on glibc 2.35: runtime, export and train install on 3.12 to 3.14.
        (envs.RUNTIME, "linux_x86_64", 12, []),
        (envs.EXPORT, "linux_x86_64", 12, []),
        (envs.TRAIN, "linux_x86_64", 12, []),
        (envs.RUNTIME, "linux_x86_64", 13, []),
        (envs.RUNTIME, "linux_x86_64", 14, []),
        (envs.EXPORT, "linux_x86_64", 13, []),
        (envs.EXPORT, "linux_x86_64", 14, []),
        (envs.TRAIN, "linux_x86_64", 13, []),
        (envs.TRAIN, "linux_x86_64", 14, []),
        (envs.TRAIN, "linux_aarch64", 13, []),
        # glibc: litert-lm-api, the converter and ai-edge-litert are
        # manylinux_2_27, so 2.27 is runtime's and export's floor. Train's is
        # 2.28, torch's.
        (
            envs.EXPORT,
            "linux_x86_64_glibc_2_26",
            12,
            [
                "ai-edge-litert==2.4.1",
                "litert-converter==0.6.0",
                "litert-lm-api==0.21.0",
                "numpy==2.5.5",
            ],
        ),
        (
            envs.TRAIN,
            "linux_x86_64_glibc_2_26",
            12,
            ["sentencepiece==0.2.3", "torch==2.15.0"],
        ),
        (envs.TRAIN, "linux_x86_64_glibc_2_27", 13, ["torch==2.15.0"]),
        (envs.RUNTIME, "linux_x86_64_glibc_2_27", 12, []),
        (envs.EXPORT, "linux_x86_64_glibc_2_27", 12, []),
        (envs.TRAIN, "linux_x86_64_glibc_2_27", 12, ["torch==2.15.0"]),
        # musl: nothing, not even the runtime's own library.
        (envs.RUNTIME, "musl_x86_64", 12, ["litert-lm-api==0.21.0"]),
        (envs.TRAIN, "musl_x86_64", 12, ["sentencepiece==0.2.3", "torch==2.15.0"]),
        # Apple Silicon: macOS 12 for what carries litert-lm-api, 14 for train.
        (envs.EXPORT, "macosx_arm64", 12, []),
        (envs.TRAIN, "macosx_arm64", 13, []),
        (envs.RUNTIME, "macosx_11_arm64", 12, ["litert-lm-api==0.21.0"]),
        (envs.TRAIN, "macosx_12_arm64", 12, ["torch==2.15.0"]),
        # A base held in 4 bits on a Mac's GPU: bitsandbytes publishes for macOS 14 on arm64.
        (envs.TRAIN_QLORA, "macosx_arm64", 13, []),
        (envs.TRAIN_QLORA, "macosx_12_arm64", 12, ["bitsandbytes==0.51.0", "torch==2.15.0"]),
        (
            envs.TRAIN_QLORA,
            "macosx_x86_64",
            12,
            ["bitsandbytes==0.51.0", "sentencepiece==0.2.3", "torch==2.15.0"],
        ),
        # The same with pictures: torchvision publishes for macOS 14 on arm64 too.
        (envs.TRAIN_VISION_QLORA, "macosx_arm64", 13, []),
        (
            envs.TRAIN_VISION_QLORA,
            "macosx_12_arm64",
            12,
            ["bitsandbytes==0.51.0", "torch==2.15.0", "torchvision==0.29.2"],
        ),
        (envs.RUNTIME, "macosx_12_arm64", 12, []),
        (envs.EXPORT, "macosx_12_arm64", 12, []),
        # Windows x64: verify and tune install; convert does not, for one pin.
        (envs.RUNTIME, "win_amd64", 12, []),
        (envs.TRAIN, "win_amd64", 12, []),
        (envs.EXPORT, "win_amd64", 12, ["litert-converter==0.6.0"]),
        (envs.TRAIN, "win_amd64", 13, []),
        # Windows on ARM64: the runtime installs, train does not. 32-bit Windows: no stage at all.
        (envs.RUNTIME, "win_arm64", 12, []),
        (envs.TRAIN, "win_arm64", 12, ["torch==2.15.0"]),
        (envs.TRAIN, "win_arm64", 13, ["torch==2.15.0"]),
        (envs.RUNTIME, "win32", 12, ["litert-lm-api==0.21.0"]),
        (envs.TRAIN, "win32", 12, ["sentencepiece==0.2.3", "torch==2.15.0"]),
        (
            envs.EXPORT,
            "win32",
            12,
            [
                "ai-edge-litert==2.4.1",
                "litert-converter==0.6.0",
                "litert-lm-api==0.21.0",
            ],
        ),
        # ARM Linux: the runtime installs, the converter does not.
        (envs.RUNTIME, "linux_aarch64", 12, []),
        (envs.EXPORT, "linux_aarch64", 12, ["litert-converter==0.6.0"]),
        # Intel macOS: neither the runtime's native library nor torch.
        (envs.RUNTIME, "macosx_x86_64", 12, ["litert-lm-api==0.21.0"]),
        (envs.TRAIN, "macosx_x86_64", 12, ["sentencepiece==0.2.3", "torch==2.15.0"]),
        # The Intel NPU convert on Windows x64 needs both of its environments, and they meet
        # from 3.12: npu-intel's numpy has no wheel below 3.12. The Intel SDK is a source
        # distribution built for Windows.
        (envs.EMBED_EXPORT, "win_amd64", 12, []),
        (envs.EMBED_EXPORT, "win_amd64", 13, []),
        (envs.NPU_INTEL, "win_amd64", 11, ["numpy==2.5.5"]),
        (envs.NPU_INTEL, "win_amd64", 12, []),
        (envs.NPU_INTEL, "win_amd64", 13, []),
        (envs.NPU_INTEL, "win_amd64", 14, []),
        (envs.NPU_INTEL, "linux_x86_64", 12, ["ai-edge-litert-sdk-intel==2.5.0"]),
    ],
)
def test_which_pins_stop_which_stage_where(env, name, minor, blocking):
    assert _blocking(env, name, minor) == blocking


def test_the_converter_has_no_windows_wheel_and_no_source_to_build():
    converter = PUBLISHED["litert-converter==0.6.0"]
    assert not converter.sdist
    assert converter.platforms() == ["macosx_12_0_arm64", "manylinux_2_27_x86_64"]
    for name in ("win_amd64", "win_arm64", "win32", "linux_aarch64", "macosx_x86_64"):
        assert converter.minors_on(machine(name, (3, 12))) == frozenset(), name


def test_an_exact_requirement_is_named_with_the_pin_that_brought_it():
    (gap,) = gaps(["litert-lm==0.18.0"], machine("win32", (3, 12)))
    assert gap.release.requirement == "litert-lm-api==0.18.0"
    assert gap.required_by == "litert-lm==0.18.0"
    assert "litert-lm-api==0.18.0 (required by litert-lm==0.18.0)" in gap.describe()


def test_a_requirement_with_no_release_on_record_is_not_judged():
    """Nothing here is refused on a guess: no file list, no claim."""
    requirements = ["pyyaml==6.0.2", "https://example.invalid/x.whl"]
    assert gaps(requirements, machine("win_arm64", (3, 13))) == []


def test_a_wheel_built_for_no_platform_installs_everywhere():
    host = Host.of(["freebsd_14_0_amd64"], (3, 12))
    assert PUBLISHED["transformers==5.16.1"].installs_on(host)


def test_a_pin_is_followed_through_any_spelling_of_its_name():
    found = gaps(["LiteRT_Converter==0.6.0"], machine("win_amd64", (3, 12)))
    assert [g.release.requirement for g in found] == ["litert-converter==0.6.0"]


def test_a_source_distribution_is_said_to_be_one():
    """pip would try to build it, which is a different failure from finding nothing."""
    host = machine("win_arm64", (3, 12))
    (numpy,) = gaps(["numpy==2.0.2"], host)
    assert "only a source distribution, which pip would try to build" in numpy.describe()
    (converter,) = gaps(["litert-converter==0.6.0"], host)
    assert "no source distribution either, so pip has nothing to install" in converter.describe()


def test_a_python_gap_names_the_versions_that_do_have_wheels():
    (gap,) = gaps(["torch==2.5.1"], machine("win_amd64", (3, 13)))
    assert not gap.platform_missing
    assert "for win_amd64 for python3.9 to python3.12 only" in gap.describe()
    assert gap.release.source in gap.describe()


def test_a_platform_gap_lists_the_tags_that_say_why():
    """On macOS 11 the wheel exists for the architecture; its tag says macOS 12."""
    (gap,) = gaps(["litert-lm-api==0.18.0"], machine("macosx_11_arm64", (3, 12)))
    said = gap.describe()
    assert "publishes no wheel for macosx_11_0_arm64" in said
    assert "macosx_12_0_arm64" in said


def test_a_python_range_with_a_hole_is_listed_rather_than_bridged():
    assert wheels._span(frozenset({10, 11, 12})) == "python3.10 to python3.12"
    assert wheels._span(frozenset({10, 12})) == "python3.10, python3.12"


# ---------------------------------------------------------------------------
# Matched as pip matches
# ---------------------------------------------------------------------------


def _release(*files: str) -> Release:
    return Release("x==1", "https://pypi.org/pypi/x/1/json", files=files)


def test_a_free_threaded_wheel_installs_on_no_regular_build():
    """`sentencepiece==0.2.1` ships `cp313t` beside `cp313`; only one is a regular build's."""
    only_free_threaded = _release("x-1-cp313-cp313t-win_arm64.whl")
    assert not only_free_threaded.installs_on(machine("win_arm64", (3, 13)))


def test_an_abi3_wheel_installs_on_every_later_python():
    stable_abi = _release("x-1-cp38-abi3-win_amd64.whl")
    assert stable_abi.installs_on(machine("win_amd64", (3, 13)))
    assert not stable_abi.installs_on(Host.of(["win_amd64"], (3, 7)))


def test_a_pypy_wheel_installs_on_no_cpython():
    assert not _release("x-1-pp39-pypy39_pp73-win_amd64.whl").installs_on(
        machine("win_amd64", (3, 9))
    )


def test_embed_train_pins_its_closure_on_trains_libraries():
    pins = envs.EMBED_TRAIN.requirements
    for shared in ("torch", "transformers"):
        assert [r for r in pins if r.startswith(f"{shared}==")] == [
            r for r in envs.TRAIN.requirements if r.startswith(f"{shared}==")
        ]
    expected = {
        "torch": "2.15.0",
        "torchvision": "0.29.2",
        "transformers": "5.27.1",
        "sentence-transformers": "6.3.0",
        "pillow": "13.0.0",
        "tokenizers": "0.23.3",
        "huggingface-hub": "2.8.0",
        "safetensors": "0.8.0",
    }
    pinned = {canonical(name): version for name, version in map(wheels.pin, pins)}
    assert pinned == {canonical(n): v for n, v in expected.items()}


def test_embed_train_installs_on_the_machines_its_comments_say_and_not_on_the_others():
    """The floors `envs.EMBED_TRAIN`'s comment states, from the files on record."""
    for name, minor in (("linux_x86_64", 14), ("linux_aarch64", 12), ("macosx_arm64", 12)):
        assert _blocking(envs.EMBED_TRAIN, name, minor) == [], (name, minor)
    # torch and torchvision: no macOS wheel for Intel, manylinux_2_28 only.
    torch_pair = ["torch==2.15.0", "torchvision==0.29.2"]
    assert _blocking(envs.EMBED_TRAIN, "macosx_x86_64", 12) == torch_pair
    assert _blocking(envs.EMBED_TRAIN, "linux_x86_64_glibc_2_27", 12) == torch_pair


def test_the_vision_environments_are_their_text_ones_plus_the_image_processors_needs():
    """A text run's environment carries nothing a picture needs."""
    assert envs.TRAIN_VISION.requirements == (
        *envs.TRAIN.requirements,
        "torchvision==0.29.2",
        "pillow==13.0.0",
        "num2words==0.5.14",
    )
    # num2words: the int4 GPTQ step renders a SmolVLM2 checkpoint's rows with its processor.
    assert envs.EXPORT_VISION.requirements == (
        *envs.EXPORT.requirements,
        "torchvision==0.29.2",
        "num2words==0.5.14",
    )
    assert envs.TRAIN_VISION.identity != envs.TRAIN.identity
    assert envs.EXPORT_VISION.identity != envs.EXPORT.identity


_ONNX_FLOOR = ["numpy==2.5.5", "onnxruntime-genai==0.20.0", "onnxruntime==1.32.0"]


@pytest.mark.parametrize("env", [envs.ONNX_RUNTIME, envs.ONNX_EXPORT], ids=lambda e: e.name)
@pytest.mark.parametrize("name", ["linux_x86_64", "macosx_arm64", "win_amd64"])
@pytest.mark.parametrize("minor", [12, 13, 14])
def test_the_onnx_environments_install_from_python_3_12(env, name, minor):
    """onnxruntime 1.32.0 and onnxruntime-genai 0.20.0 publish cp311 to cp314 wheels for these
    three, and numpy 2.5.5 cp312 to cp314 ones."""
    assert _blocking(env, name, minor) == []


def test_the_onnx_environments_refuse_python_3_11_by_numpy_and_3_10_by_their_wheels():
    for env in (envs.ONNX_RUNTIME, envs.ONNX_EXPORT):
        assert _blocking(env, "linux_x86_64", 11) == ["numpy==2.5.5"]
    assert _blocking(envs.ONNX_RUNTIME, "linux_x86_64", 10) == _ONNX_FLOOR
    # onnx 1.24.0 and torch 2.16.0 publish no cp310 wheel either.
    export_floor = sorted([*_ONNX_FLOOR, "onnx==1.24.0", "torch==2.16.0"])
    assert _blocking(envs.ONNX_EXPORT, "linux_x86_64", 10) == export_floor
    assert _blocking(envs.ONNX_EXPORT, "win_amd64", 10) == export_floor


_CUDA_ONLY = [
    "nvidia-cublas==13.11.0.59",
    "nvidia-cuda-nvrtc==13.5.79",
    "nvidia-cuda-runtime==13.5.76",
    "nvidia-cudnn-cu13==9.29.0.40",
    "nvidia-cufft==12.5.0.65",
    "nvidia-curand==10.4.5.76",
    "nvidia-nvjitlink==13.5.79",
    "onnxruntime-genai-cuda==0.20.0",
    "onnxruntime-gpu==1.32.0",
]


@pytest.mark.parametrize("name", ["linux_x86_64", "win_amd64"])
@pytest.mark.parametrize("minor", [12, 13, 14])
def test_the_onnx_cuda_environment_installs_on_linux_and_windows_x86_64(name, minor):
    assert _blocking(envs.ONNX_RUNTIME_CUDA, name, minor) == []


@pytest.mark.parametrize("minor", [12, 13, 14])
def test_the_onnx_cuda_environment_has_no_wheels_on_macos(minor):
    """No CUDA build of onnxruntime, onnxruntime-genai or the nvidia-* libraries for macOS."""
    assert _blocking(envs.ONNX_RUNTIME_CUDA, "macosx_arm64", minor) == _CUDA_ONLY


def test_the_onnx_cuda_environment_refuses_python_3_10_by_its_wheels():
    assert _blocking(envs.ONNX_RUNTIME_CUDA, "linux_x86_64", 10) == [
        "numpy==2.5.5",
        "onnxruntime-genai-cuda==0.20.0",
        "onnxruntime-gpu==1.32.0",
    ]


@pytest.mark.parametrize("name", ["linux_x86_64", "macosx_arm64", "win_amd64"])
@pytest.mark.parametrize("minor", [12, 13, 14])
def test_the_onnx_webgpu_environment_installs_where_the_cpu_one_does(name, minor):
    """onnxruntime-ep-webgpu 0.6.0 is py3-none: manylinux_2_28 x86_64 and aarch64, win_amd64,
    win_arm64 and macosx_14_0_universal2, which a macOS 14 arm64 host takes."""
    assert _blocking(envs.ONNX_RUNTIME_WEBGPU, name, minor) == []


def test_the_webgpu_plugin_wheel_is_universal2_and_an_apple_silicon_host_takes_it():
    plugin = PUBLISHED["onnxruntime-ep-webgpu==0.6.0"]
    mac = [f for f in plugin.files if "macosx" in f]
    assert mac == ["onnxruntime_ep_webgpu-0.6.0-py3-none-macosx_14_0_universal2.whl"]
    assert gaps(["onnxruntime-ep-webgpu==0.6.0"], machine("macosx_arm64", (3, 12))) == []
    # A macOS 11 host is below the wheel's floor.
    assert gaps(["onnxruntime-ep-webgpu==0.6.0"], machine("macosx_11_arm64", (3, 12))) != []


def test_the_onnx_webgpu_environment_is_the_cpu_one_plus_the_plugin():
    assert envs.ONNX_RUNTIME_WEBGPU.requirements == (
        *envs.ONNX_RUNTIME.requirements,
        "onnxruntime-ep-webgpu==0.6.0",
    )


def test_the_onnx_gpu_environments_are_claimed_in_the_cache_listing(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    for env in (envs.ONNX_RUNTIME_CUDA, envs.ONNX_RUNTIME_WEBGPU):
        env.path.mkdir(parents=True)
    stages = {e.stage for e in envs.cached_environments()}
    assert stages == {envs.ONNX_RUNTIME_CUDA.name, envs.ONNX_RUNTIME_WEBGPU.name}


def test_the_onnx_export_environment_is_the_runtime_one_plus_the_builder_toolchain():
    assert envs.ONNX_EXPORT.requirements[: len(envs.ONNX_RUNTIME.requirements)] == (
        envs.ONNX_RUNTIME.requirements
    )
    pinned = {canonical(n): v for n, v in map(wheels.pin, envs.ONNX_EXPORT.requirements)}
    assert {k: pinned[k] for k in ("torch", "transformers", "onnx", "onnx-ir", "onnxscript")} == {
        "torch": "2.16.0",
        "transformers": "5.27.1",
        "onnx": "1.24.0",
        "onnx-ir": "1.2.0",
        "onnxscript": "0.7.2",
    }


def test_train_audio_is_train_vision_under_its_own_name():
    assert envs.TRAIN_AUDIO.requirements == envs.TRAIN_VISION.requirements


def test_train_audio_installs_on_the_machines_its_comment_says_and_not_on_the_others():
    """The floors `envs.TRAIN_AUDIO`'s comment states, from the files on record."""
    for name, minor in (
        ("linux_x86_64", 14),
        ("linux_aarch64", 12),
        ("macosx_arm64", 12),
        ("linux_x86_64", 13),
    ):
        assert _blocking(envs.TRAIN_AUDIO, name, minor) == [], (name, minor)
    torch_pair = {"torch==2.15.0", "torchvision==0.29.2"}
    intel_mac = set(_blocking(envs.TRAIN_AUDIO, "macosx_x86_64", 12))
    assert intel_mac == torch_pair | {"sentencepiece==0.2.3"}
    assert set(_blocking(envs.TRAIN_AUDIO, "linux_x86_64_glibc_2_27", 12)) == torch_pair


def test_train_vision_installs_on_python_3_12_to_3_14():
    for name in ("linux_x86_64", "macosx_arm64", "win_amd64"):
        for minor in (12, 13, 14):
            assert _blocking(envs.TRAIN_VISION, name, minor) == [], (name, minor)


# Every tag a wheel on record carries: what a host's tags are asked about.
_TAGS_ON_RECORD = sorted(
    {str(tag) for release in PUBLISHED.values() for tags in release.wheels() for tag in tags}
)


def _accepted(tags: Iterable[object]) -> set[str]:
    return {str(tag) for tag in tags if str(tag) in _TAGS_ON_RECORD}


@pytest.mark.parametrize("name", sorted(MACHINES))
def test_a_machine_nobody_has_accepts_what_pip_would_accept_there(name):
    """`Host.of` against pip's own `get_supported`, for every machine the tests use.

    Compared on the tags the files on record carry, which is the decision this
    makes: the `packaging` library and pip's vendored copy are versions apart
    (26.3 spells a legacy macOS format `fat3` where 26.2 spells it `fat32`), and
    no pinned wheel is one of those. pip's module is private to pip, so only a
    test reads it.
    """
    compatibility = pytest.importorskip("pip._internal.utils.compatibility_tags")
    host = machine(name, (3, 12))
    # `get_supported` expands every macOS tag it is handed into that version's
    # whole list (`_mac_platforms`, for `--platform`), so macOS is handed its
    # most specific tag alone; other tags it takes as given.
    given = [host.platform] if host.platform.startswith("macosx") else list(host.platforms)
    pips = compatibility.get_supported(version="312", platforms=given, impl="cp", abis=["cp312"])
    assert _accepted(host.tags) == _accepted(pips)


def test_this_interpreter_answers_for_its_own_build(monkeypatch):
    """`current_host` takes `sys_tags` whole rather than rebuilding them.

    On a regular CPython the two agree; on a free-threaded or debug build, or
    another interpreter, only `sys_tags` knows the ABI -- `cp313t` here -- and a
    host rebuilt from its platforms would accept wheels the build cannot load.
    """
    from packaging.tags import Tag

    built = [Tag("cp313", "cp313t", "win_amd64")]
    monkeypatch.setattr(wheels, "sys_tags", lambda: iter(built))

    assert wheels.current_host().tags == frozenset(built)


def test_this_interpreter_is_seen_as_pip_sees_it():
    """`current_host` against pip's own answer, on whichever runner this is.

    On the Windows job this is a Windows interpreter answering for itself.
    """
    compatibility = pytest.importorskip("pip._internal.utils.compatibility_tags")
    host = wheels.current_host()

    assert _accepted(host.tags) == _accepted(compatibility.get_supported())
    assert host.tags == frozenset(sys_tags())


# ---------------------------------------------------------------------------
# Requirements as pip reads them
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("requirement", "pinned"),
    [
        ("torch==2.5.1", ("torch", "2.5.1")),
        ('sentencepiece==0.2.0; python_version < "3.13"', ("sentencepiece", "0.2.0")),
        ('torch>=2.0; python_version == "3.12"', None),
        ("torch==2.*", None),
        ("torch==2.5.1,<3", None),
        ("litert-lm", None),
        ("pkg @ https://example.invalid/pkg-1-py3-none-any.whl", None),
        ("not a requirement ==", None),
    ],
)
def test_a_pin_is_one_exact_version_and_a_marker_is_not_part_of_it(requirement, pinned):
    assert wheels.pin(requirement) == pinned


def test_a_pin_for_another_python_is_not_this_hosts_business():
    """On 3.12 `sentencepiece==0.2.1; python_version >= "3.13"` is not asked for,
    so its wheels -- `manylinux_2_27` -- do not refuse a glibc 2.26 machine."""
    pins = [
        'sentencepiece==0.2.0; python_version < "3.13"',
        'sentencepiece==0.2.1; python_version >= "3.13"',
    ]
    host = machine("linux_x86_64_glibc_2_26", (3, 12))

    assert gaps(pins, host) == []
    (gap,) = gaps(pins, machine("linux_x86_64_glibc_2_26", (3, 13)))
    assert gap.release.requirement == "sentencepiece==0.2.1"


def test_a_marker_is_read_for_the_python_asked_about():
    """Not the interpreter running the check: a POSIX 3.12 runner asking about 3.13."""
    asked = wheels.marker_environment(machine("win_amd64", (3, 13)))

    assert asked["python_version"] == "3.13"
    assert wheels.applies('x==1; python_version >= "3.13"', asked)
    assert not wheels.applies('x==1; python_version < "3.13"', asked)
    assert wheels.applies("x==1", asked), "no marker applies everywhere"


def test_the_runtime_brings_the_builder_towers_runs_with():
    """towers runs in envs.RUNTIME and imports litert-lm-builder from it; it is there
    only because litert-lm 0.21.0 requires that exact version."""
    [runtime] = [r for r in envs.RUNTIME.requirements if r.startswith("litert-lm==")]
    record = next(r for r in PUBLISHED.values() if r.requirement == runtime)
    version = runtime.split("==", 1)[1]
    assert f"litert-lm-builder=={version}" in record.requires


@pytest.mark.parametrize("minor", [10, 11, 12, 13])
def test_train_qlora_installs_wherever_train_does_with_cuda(minor):
    """Only `tune` on a CUDA machine asks for it (`quantized_base`); the wheels are there too."""
    for name in ("linux_x86_64", "win_amd64"):
        blocked = _blocking(envs.TRAIN, name, minor)
        assert _blocking(envs.TRAIN_QLORA, name, minor) == blocked, (name, minor)
