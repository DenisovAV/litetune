"""The Qualcomm half of `verify --backend npu`: the logcat reader on lines the measured phone
runs logged, the checks on what the runner reports, the APK build, and the adb sequence
against a stand-in phone (`phone_fakes`)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest
from phone_fakes import APK_LIBRARIES, NATIVE_DIR, PID, FakeAdb, fake_build, npu_logcat

from litetune import npu_qualcomm
from litetune.device_runner import logcat_lines_of, qualcomm_npu_evidence

FIXTURES = Path(__file__).parent / "fixtures" / "qualcomm-npu-logcat"
ENCODER = ["encoder_1x1024", "encoder_1x128", "encoder_1x256", "encoder_1x512"]
# The harness's process in each measured run (its "Start proc" line).
MEASURED = {
    "text-npu-c4b.logcat.txt": (16591, ENCODER),
    "text-npu-google.logcat.txt": (6577, ENCODER),
    "image-npu-ours.logcat.txt": (14250, sorted([*ENCODER, "vision_70"])),
    "image-npu-google.logcat.txt": (14721, sorted([*ENCODER, "vision_70"])),
}


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


# -- the logcat reader, on the measured runs' own lines --------------------------------------


@pytest.mark.parametrize("name", sorted(MEASURED))
def test_every_measured_npu_run_shows_each_signature_on_the_npu(name):
    pid, signatures = MEASURED[name]
    e = qualcomm_npu_evidence(_fixture(name), pid)
    assert e["npu_signatures"] == signatures
    assert e["dispatch_signatures"] == signatures
    assert e["qnn_contexts"] == len(signatures)
    assert e["dispatch_library"].endswith("/lib/arm64/libLiteRtDispatch_Qualcomm.so")
    assert e["dispatch_library"].startswith("/data/app/")
    assert e["qnn_loaded"] and e["dsp_session"]


@pytest.mark.parametrize("name", sorted(MEASURED))
def test_every_measured_npu_run_names_the_skel_the_dsp_read_from_the_apk(name):
    pid, _ = MEASURED[name]
    e = qualcomm_npu_evidence(_fixture(name), pid)
    assert e["skel_opened"] == ["libQnnHtpV79Skel.so"]
    (path,) = e["skel_files"]
    assert path.startswith("/data/app/") and path.endswith("/lib/arm64/libQnnHtpV79Skel.so")
    assert "/./" not in path
    # The Skel the harness read is in the directory its dispatch was loaded from.
    assert str(Path(path).parent) == str(Path(e["dispatch_library"]).parent)


def test_the_measured_cpu_run_shows_no_npu():
    text = _fixture("text-cpu.logcat.txt")
    e = qualcomm_npu_evidence(text, 8259)
    assert e["log_lines"] > 50
    assert e["npu_signatures"] == [] and e["dispatch_signatures"] == []
    assert e["qnn_contexts"] == 0 and e["dispatch_library"] is None
    assert not e["qnn_loaded"] and not e["dsp_session"]
    assert e["skel_files"] == [] and e["skel_opened"] == []


@pytest.mark.parametrize("pid", [2343, 1, None, "16591", 16591.0, 0, -16591])
def test_another_process_or_no_process_reads_as_nothing(pid):
    e = qualcomm_npu_evidence(_fixture("text-npu-c4b.logcat.txt"), pid)
    assert e["npu_signatures"] == [] and e["qnn_contexts"] == 0 and not e["dsp_session"]


def test_only_the_process_lines_are_read():
    text = _fixture("text-npu-c4b.logcat.txt")
    mine = logcat_lines_of(text, 16591)
    assert mine and all(" 16591 " in line[:30] for line in mine)
    assert len(logcat_lines_of(text, 2343)) >= 1
    assert len(mine) + len(logcat_lines_of(text, 2343)) == len(text.splitlines())


def _without(text: str, needle: str, after: str) -> str:
    """`text` without the first line holding `needle` that comes after the line holding
    `after`."""
    lines = text.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if after in line)
    drop = next(i for i in range(start, len(lines)) if needle in lines[i])
    return "".join(lines[:drop] + lines[drop + 1 :])


def test_a_signature_without_its_own_qnn_context_is_not_on_the_npu():
    text = _without(
        _fixture("text-npu-c4b.logcat.txt"),
        "QNN context for bytecode",
        "DispatchDelegate::Initialize encoder_1x512",
    )
    e = qualcomm_npu_evidence(text, 16591)
    assert e["dispatch_signatures"] == ENCODER
    assert "encoder_1x512" not in e["npu_signatures"]
    assert e["npu_signatures"] == ["encoder_1x1024", "encoder_1x128", "encoder_1x256"]


def test_a_vision_signature_without_its_context_is_not_on_the_npu():
    text = _without(
        _fixture("image-npu-ours.logcat.txt"),
        "QNN context for bytecode",
        "DispatchDelegate::Initialize vision_70",
    )
    e = qualcomm_npu_evidence(text, 14250)
    assert "vision_70" in e["dispatch_signatures"] and "vision_70" not in e["npu_signatures"]


# -- the device and the runner's report -------------------------------------------------------


def _facts(**changes: Any) -> npu_qualcomm.PhoneFacts:
    base: dict[str, Any] = {
        "model": "SM-S938U1",
        "soc_manufacturer": "QTI",
        "soc_model": "SM8750",
        "abi": "arm64-v8a",
        "sdk": 35,
        "fingerprint": "f",
    }
    return npu_qualcomm.PhoneFacts(**(base | changes))


def test_a_phone_with_the_files_soc_is_accepted():
    assert npu_qualcomm.phone_problem(_facts(), "SM8750", "s") is None


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        ({"soc_model": "SM8650"}, "ro.soc.model is SM8650"),
        ({"soc_model": ""}, "ro.soc.model is empty"),
        ({"abi": "x86_64"}, "ABI is x86_64"),
        ({"sdk": 30}, "API 30"),
        ({"sdk": None}, "API None"),
    ],
)
def test_a_phone_that_cannot_run_the_file_is_refused_by_name(changes, says):
    assert says in (npu_qualcomm.phone_problem(_facts(**changes), "SM8750", "s") or "")


def _libs(**changes: str | None) -> list[dict[str, Any]]:
    out = []
    for name, sha in APK_LIBRARIES.items():
        where = changes.get(name, NATIVE_DIR)
        if where is None:
            continue
        out.append({"path": f"{where}/{name}", "bytes": 1, "sha256": sha})
    return out


def test_the_apks_libraries_from_its_directory_pass():
    assert npu_qualcomm.library_problem(_libs(), NATIVE_DIR, APK_LIBRARIES) is None
    assert npu_qualcomm.library_problem(_libs(), NATIVE_DIR + "/", APK_LIBRARIES) is None


@pytest.mark.parametrize("name", npu_qualcomm.REQUIRED_LIBRARIES)
def test_a_required_library_not_loaded_fails(name):
    problem = npu_qualcomm.library_problem(_libs(**{name: None}), NATIVE_DIR, APK_LIBRARIES)
    assert problem is not None and f"did not list {name}" in problem


def test_an_apk_library_loaded_from_elsewhere_fails():
    libs = _libs(**{"libQnnHtp.so": "/vendor/lib64"})
    problem = npu_qualcomm.library_problem(libs, NATIVE_DIR, APK_LIBRARIES)
    assert problem is not None and "/vendor/lib64/libQnnHtp.so" in problem


def test_a_library_of_other_bytes_fails():
    libs = _libs()
    libs[0]["sha256"] = "0" * 64
    problem = npu_qualcomm.library_problem(libs, NATIVE_DIR, APK_LIBRARIES)
    assert problem is not None and "not the bytes the runner APK carries" in problem


def test_a_library_the_runner_could_not_hash_fails():
    libs = _libs()
    del libs[1]["sha256"]
    libs[1]["error"] = "EACCES"
    problem = npu_qualcomm.library_problem(libs, NATIVE_DIR, APK_LIBRARIES)
    assert problem is not None and "EACCES" in problem


def test_a_system_library_outside_the_apk_is_listed_but_not_held():
    libs = [*_libs(), {"path": "/vendor/lib64/libcdsprpc.so", "bytes": 1, "sha256": "ab"}]
    assert npu_qualcomm.library_problem(libs, NATIVE_DIR, APK_LIBRARIES) is None


@pytest.mark.parametrize("libraries", [None, "x", [], [1, "a"]])
def test_no_library_list_fails(libraries):
    assert npu_qualcomm.library_problem(libraries, NATIVE_DIR, APK_LIBRARIES) is not None


def test_only_a_passing_instrumentation_passes():
    assert npu_qualcomm.instrumentation_problem("...\nOK (1 test)\n") is None
    for said in (
        "INSTRUMENTATION_RESULT: shortMsg=Process crashed.\nINSTRUMENTATION_CODE: 0",
        "FAILURES!!!\nTests run: 1,  Failures: 1",
        "",
        "not OK (1 test)",
    ):
        assert npu_qualcomm.instrumentation_problem(said) is not None


# -- the APK build -------------------------------------------------------------------------


def _source(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    (src / "app").mkdir(parents=True)
    (src / "settings.gradle.kts").write_text("x", encoding="utf-8")
    (src / "app" / "build.gradle.kts").write_text("y", encoding="utf-8")
    return src


def test_the_key_moves_with_the_source_and_the_pins(tmp_path, monkeypatch):
    src = _source(tmp_path)
    key = npu_qualcomm.runner_key(src)
    assert npu_qualcomm.runner_key(src) == key
    (src / "app" / "build.gradle.kts").write_text("z", encoding="utf-8")
    moved = npu_qualcomm.runner_key(src)
    assert moved != key
    (src / "app" / "build.gradle.kts").rename(src / "app" / "other.kts")
    assert npu_qualcomm.runner_key(src) != moved
    renamed = npu_qualcomm.runner_key(src)
    monkeypatch.setattr(
        npu_qualcomm, "QNN_RUNTIME", npu_qualcomm.Pinned("https://q/qnn.aar", "1" * 64, 1)
    )
    assert npu_qualcomm.runner_key(src) != renamed


def test_the_shipped_source_is_in_the_key():
    assert (npu_qualcomm.RUNNER_SOURCE / "app" / "build.gradle.kts").is_file()
    assert (npu_qualcomm.RUNNER_SOURCE / "app" / "src" / "main" / "cpp" / "capi_shim.cpp").is_file()
    assert len(npu_qualcomm.runner_key()) == 64


def test_the_runner_build_takes_the_pinned_qnn_runtime_by_its_file_name():
    # build_runner copies the AAR into libs/ under QNN_RUNTIME.name; a Gradle file naming
    # another version fails only when Gradle runs.
    gradle = (npu_qualcomm.RUNNER_SOURCE / "app" / "build.gradle.kts").read_text(encoding="utf-8")
    assert f'implementation(files("libs/{npu_qualcomm.QNN_RUNTIME.name}"))' in gradle
    assert npu_qualcomm.QNN_RUNTIME.name == f"qnn-runtime-{npu_qualcomm.QNN_VERSION}.aar"
    assert npu_qualcomm.NATIVE_TAG in npu_qualcomm.NATIVE.url


def _pinned(data: bytes, name: str = "f.bin") -> npu_qualcomm.Pinned:
    return npu_qualcomm.Pinned(f"https://x/{name}", hashlib.sha256(data).hexdigest(), len(data))


def test_a_download_of_other_bytes_is_refused_and_not_kept(tmp_path):
    pin = _pinned(b"right")

    def fetch(pinned, dest):
        dest.write_bytes(b"wrong")

    with pytest.raises(npu_qualcomm.RunnerBuildError, match="not the pinned"):
        npu_qualcomm.fetch_pinned(pin, tmp_path, fetch)
    assert list(tmp_path.iterdir()) == []


def test_a_kept_download_is_not_fetched_again_and_a_changed_one_is(tmp_path):
    pin = _pinned(b"right")
    fetched: list[str] = []

    def fetch(pinned, dest):
        fetched.append(pinned.url)
        dest.write_bytes(b"right")

    path = npu_qualcomm.fetch_pinned(pin, tmp_path, fetch)
    assert path.read_bytes() == b"right" and len(fetched) == 1
    npu_qualcomm.fetch_pinned(pin, tmp_path, fetch)
    assert len(fetched) == 1
    path.write_bytes(b"tampered")
    npu_qualcomm.fetch_pinned(pin, tmp_path, fetch)
    assert len(fetched) == 2 and path.read_bytes() == b"right"


def test_a_failed_download_names_the_url(tmp_path):
    def fetch(pinned, dest):
        raise OSError("connection reset")

    with pytest.raises(npu_qualcomm.RunnerBuildError, match="https://x/f.bin.*connection reset"):
        npu_qualcomm.fetch_pinned(_pinned(b"a"), tmp_path, fetch)


def _archive(tmp_path: Path, files: dict[str, bytes]) -> Path:
    path = tmp_path / "native.tar.gz"
    with tarfile.open(path, "w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(f"./{name}")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return path


def test_the_archives_libraries_are_extracted_only_with_their_pinned_bytes(tmp_path, monkeypatch):
    files = {name: name.encode() for name in npu_qualcomm.NATIVE_LIBRARIES}
    monkeypatch.setattr(
        npu_qualcomm,
        "NATIVE_LIBRARIES",
        {n: hashlib.sha256(d).hexdigest() for n, d in files.items()},
    )
    dest = tmp_path / "jni"
    dest.mkdir()
    npu_qualcomm._extract_libraries(_archive(tmp_path, {**files, "libOther.so": b"o"}), dest)
    assert sorted(p.name for p in dest.iterdir()) == sorted(files)
    files["libLiteRtLm.so"] = b"changed"
    with pytest.raises(npu_qualcomm.RunnerBuildError, match="libLiteRtLm.so in"):
        npu_qualcomm._extract_libraries(_archive(tmp_path, files), dest)
    del files["libLiteRtLm.so"]
    with pytest.raises(npu_qualcomm.RunnerBuildError, match="has no libLiteRtLm.so"):
        npu_qualcomm._extract_libraries(_archive(tmp_path, files), dest)


@pytest.fixture(autouse=True)
def _no_platform_javas(monkeypatch):
    """Only the JDKs a test makes: not the ones this machine has."""
    monkeypatch.setattr(npu_qualcomm, "platform_javas", lambda: [])


def _java(tmp_path: Path, name: str) -> Path:
    home = tmp_path / name
    (home / "bin").mkdir(parents=True)
    # The launcher's name on this host, as `find_java` looks for it.
    (home / "bin" / ("java.exe" if sys.platform.startswith("win") else "java")).write_text(
        "", encoding="utf-8"
    )
    return home


def _java_says(versions: dict[str, str]):
    def run(argv, **kwargs):
        for home, version in versions.items():
            if argv[0].startswith(home):
                return subprocess.CompletedProcess(argv, 0, "", f'openjdk version "{version}"')
        raise AssertionError(argv)

    return run


def test_java_home_is_taken_when_gradle_runs_on_it(tmp_path):
    home = _java(tmp_path, "jdk17")
    run = _java_says({str(home): "17.0.20.1"})
    found = npu_qualcomm.find_java({"JAVA_HOME": str(home), "PATH": ""}, run)
    assert found == (home, 17)


@pytest.mark.parametrize(("version", "major"), [("25.0.3", 25), ("16.0.1", 16), ("1.8.0_402", 8)])
def test_a_java_gradle_does_not_run_on_is_refused_with_what_was_found(tmp_path, version, major):
    home = _java(tmp_path, "jdk")
    run = _java_says({str(home): version})
    with pytest.raises(npu_qualcomm.RunnerBuildError) as err:
        npu_qualcomm.find_java({"JAVA_HOME": str(home), "PATH": ""}, run)
    assert f"JAVA_HOME ({home}): Java {major}" in str(err.value)
    assert "JDK 17 to 24" in str(err.value)


@pytest.mark.parametrize(("version", "ok"), [("17", True), ("24.0.1", True), ("24", True)])
def test_the_ends_of_the_range_are_taken(tmp_path, version, ok):
    home = _java(tmp_path, "jdk")
    run = _java_says({str(home): version})
    assert npu_qualcomm.find_java({"JAVA_HOME": str(home), "PATH": ""}, run)[0] == home


def test_no_sdk_is_refused_before_anything_is_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(npu_qualcomm, "android_sdk", lambda env=None: None)

    def fetch(pinned, dest):
        raise AssertionError("downloaded")

    with pytest.raises(npu_qualcomm.RunnerBuildError, match="needs an Android SDK"):
        npu_qualcomm.build_runner(environ={}, fetch=fetch, cache=tmp_path, source=_source(tmp_path))


def _apk(path: Path, libraries: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("classes.dex", b"dex")
        for name, data in libraries.items():
            z.writestr(f"lib/arm64-v8a/{name}", data)
        z.writestr("lib/x86_64/libLiteRtLm.so", b"other abi")


@pytest.fixture
def buildable(tmp_path, monkeypatch):
    """Everything `build_runner` downloads, as small stand-ins with their own pins, an SDK and
    a JDK 17; `gradle` records its call and writes two APKs."""
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    monkeypatch.setattr(npu_qualcomm, "android_sdk", lambda env=None: sdk)
    jdk = _java(tmp_path, "jdk17")
    libs = {name: name.encode() for name in npu_qualcomm.NATIVE_LIBRARIES}
    monkeypatch.setattr(
        npu_qualcomm,
        "NATIVE_LIBRARIES",
        {n: hashlib.sha256(d).hexdigest() for n, d in libs.items()},
    )
    archive = _archive(tmp_path, libs).read_bytes()
    gradle_zip = io.BytesIO()
    with zipfile.ZipFile(gradle_zip, "w") as z:
        # Both launchers, as Gradle's distribution has them: `gradle.bat` is the one run on
        # Windows.
        z.writestr(f"gradle-{npu_qualcomm.GRADLE_VERSION}/bin/gradle", "#!/bin/sh\n")
        z.writestr(f"gradle-{npu_qualcomm.GRADLE_VERSION}/bin/gradle.bat", "@echo off\r\n")
    blobs = {
        "native": archive,
        "qnn": b"qnn aar",
        "gradle": gradle_zip.getvalue(),
    }
    pins = {
        "native": npu_qualcomm.Pinned("https://n/native.tar.gz", "", 0),
        "qnn": npu_qualcomm.Pinned("https://q/qnn-runtime-2.53.0.aar", "", 0),
        "gradle": npu_qualcomm.Pinned("https://g/gradle-bin.zip", "", 0),
    }
    for key, attr in (("native", "NATIVE"), ("qnn", "QNN_RUNTIME"), ("gradle", "GRADLE")):
        data = blobs[key]
        pin = npu_qualcomm.Pinned(pins[key].url, hashlib.sha256(data).hexdigest(), len(data))
        monkeypatch.setattr(npu_qualcomm, attr, pin)
    by_url = {
        getattr(npu_qualcomm, a).url: blobs[k]
        for k, a in (("native", "NATIVE"), ("qnn", "QNN_RUNTIME"), ("gradle", "GRADLE"))
    }
    fetched: list[str] = []

    def fetch(pinned, dest):
        fetched.append(pinned.url)
        dest.write_bytes(by_url[pinned.url])

    calls: list[dict[str, Any]] = []
    apk_libs = {
        **{n: b"stripped " + n.encode() for n in npu_qualcomm.REQUIRED_LIBRARIES},
        "libQnnHtpV79Skel.so": b"skel",
    }

    def run(argv, **kwargs):
        if argv[0].endswith(("java", "java.exe")):
            return subprocess.CompletedProcess(argv, 0, "", 'openjdk version "17.0.20"')
        project = Path(argv[argv.index("-p") + 1])
        calls.append(
            {
                "argv": argv,
                "env": kwargs["env"],
                "jni": sorted(
                    p.name for p in (project / "app/src/main/jniLibs/arm64-v8a").iterdir()
                ),
                "libs": sorted(p.name for p in (project / "app/libs").iterdir()),
                "source": (project / "settings.gradle.kts").read_text(encoding="utf-8"),
            }
        )
        out = project / "app/build/outputs/apk"
        _apk(out / "debug/app-debug.apk", apk_libs)
        _apk(out / "androidTest/debug/app-debug-androidTest.apk", {})
        return subprocess.CompletedProcess(argv, 0, "BUILD SUCCESSFUL", "")

    env = {"JAVA_HOME": str(jdk), "PATH": ""}
    return {
        "tmp": tmp_path,
        "fetch": fetch,
        "fetched": fetched,
        "run": run,
        "calls": calls,
        "env": env,
        "sdk": sdk,
        "jdk": jdk,
        "apk_libs": apk_libs,
    }


def test_the_runner_is_built_with_the_pinned_parts_and_then_reused(buildable):
    b = buildable
    src = _source(b["tmp"])
    cache = b["tmp"] / "cache"
    apks = npu_qualcomm.build_runner(
        environ=b["env"], run=b["run"], fetch=b["fetch"], cache=cache, source=src
    )
    call = b["calls"][0]
    assert call["argv"][1:3] == ["--no-daemon", "--console=plain"]
    assert call["argv"][-2:] == ["assembleDebug", "assembleDebugAndroidTest"]
    assert call["env"]["JAVA_HOME"] == str(b["jdk"]) and call["env"]["ANDROID_HOME"] == str(
        b["sdk"]
    )
    assert call["jni"] == sorted(npu_qualcomm.NATIVE_LIBRARIES)
    assert call["libs"] == ["qnn-runtime-2.53.0.aar"]
    assert call["source"] == "x"
    assert apks.app.is_file() and apks.test.is_file() and apks.info["built_now"]
    assert apks.libraries == {n: hashlib.sha256(d).hexdigest() for n, d in b["apk_libs"].items()}
    assert len(b["fetched"]) == 3
    # The build directory is gone; the APKs and the downloads are kept.
    assert sorted(p.name for p in cache.iterdir()) == [
        "apks",
        "downloads",
        f"gradle-{npu_qualcomm.GRADLE_VERSION}",
        f"gradle-{npu_qualcomm.GRADLE_VERSION}.sha256",
    ]
    again = npu_qualcomm.build_runner(
        environ=b["env"], run=b["run"], fetch=b["fetch"], cache=cache, source=src
    )
    assert len(b["calls"]) == 1 and again.app == apks.app and not again.info["built_now"]
    assert again.libraries == apks.libraries
    # A changed APK in the cache is built again, and so is a changed source.
    apks.app.write_bytes(b"tampered")
    npu_qualcomm.build_runner(
        environ=b["env"], run=b["run"], fetch=b["fetch"], cache=cache, source=src
    )
    assert len(b["calls"]) == 2
    (src / "settings.gradle.kts").write_text("changed", encoding="utf-8")
    npu_qualcomm.build_runner(
        environ=b["env"], run=b["run"], fetch=b["fetch"], cache=cache, source=src
    )
    assert len(b["calls"]) == 3 and b["calls"][-1]["source"] == "changed"
    assert len(b["fetched"]) == 3


def test_a_failed_gradle_build_keeps_what_gradle_said(buildable):
    b = buildable

    def run(argv, **kwargs):
        if argv[0].endswith(("java", "java.exe")):
            return b["run"](argv, **kwargs)
        return subprocess.CompletedProcess(argv, 1, "> Task :app:compileDebugKotlin FAILED", "boom")

    with pytest.raises(npu_qualcomm.RunnerBuildError) as err:
        npu_qualcomm.build_runner(
            environ=b["env"],
            run=run,
            fetch=b["fetch"],
            cache=b["tmp"] / "c",
            source=_source(b["tmp"]),
        )
    assert "Gradle exited 1" in str(err.value) and "compileDebugKotlin FAILED" in str(err.value)
    assert "boom" in str(err.value)
    assert not (b["tmp"] / "c" / "apks").exists() or not any((b["tmp"] / "c" / "apks").iterdir())


def test_an_apk_without_the_npu_libraries_is_refused(buildable):
    b = buildable
    for name in list(b["apk_libs"]):
        if name == "libQnnHtp.so":
            del b["apk_libs"][name]
    with pytest.raises(npu_qualcomm.RunnerBuildError, match="carries no libQnnHtp.so"):
        npu_qualcomm.build_runner(
            environ=b["env"],
            run=b["run"],
            fetch=b["fetch"],
            cache=b["tmp"] / "c",
            source=_source(b["tmp"]),
        )


# A real build, with this machine's Android SDK, a JDK 17-24 and network. Slow (minutes with an
# empty Gradle cache) and heavy, so it runs only when asked for.
REAL_BUILD = os.environ.get("LITETUNE_REAL_ANDROID_BUILD")


@pytest.mark.skipif(not REAL_BUILD, reason="set LITETUNE_REAL_ANDROID_BUILD=<cache dir> to build")
def test_the_runner_apks_build_for_real():
    cache = Path(str(REAL_BUILD))
    apks = npu_qualcomm.build_runner(cache=cache)
    assert apks.app.stat().st_size > 10_000_000 and apks.test.stat().st_size > 100_000
    for name in (*npu_qualcomm.REQUIRED_LIBRARIES, "liblitetune_runner_capi.so"):
        assert name in apks.libraries, name
    for soc_stub in (
        "libQnnHtpV73Stub.so",
        "libQnnHtpV75Stub.so",
        "libQnnHtpV79Stub.so",
        "libQnnHtpV81Stub.so",
        "libQnnHtpV81Skel.so",
    ):
        assert soc_stub in apks.libraries
    assert "libQnnHtpPrepare.so" not in apks.libraries and "libQnnGpu.so" not in apks.libraries
    with zipfile.ZipFile(apks.test) as z:
        assert any(n.endswith(".dex") for n in z.namelist())
    # The QNN libraries are packaged as the AAR has them; the dispatch is the archive's,
    # stripped by the Android Gradle plugin, so its bytes are recorded from the APK.
    assert npu_qualcomm.build_runner(cache=cache).info["built_now"] is False


# -- the sequence on the phone -------------------------------------------------------------


def _vector(data: bytes, kind: int) -> list[float]:
    seed = hashlib.sha256(data).digest()
    return [1.0 + b / 255 for b in seed[:8]]


@pytest.fixture
def phone(tmp_path, monkeypatch):
    adb = FakeAdb(root=tmp_path / "phone", vectors_for=_vector)
    adb.root.mkdir()
    monkeypatch.setattr(npu_qualcomm, "find_adb", lambda env=None: "/sdk/platform-tools/adb")
    return adb


def _texts(tmp_path: Path, texts: list[str]) -> dict[str, Any]:
    path = tmp_path / "texts.json"
    path.write_text(json.dumps(texts), encoding="utf-8")
    return {"texts": str(path), "prefix": "task: x | query: ", "max_input_length": 1024}


RID = "20261112-120000-0000abcd"
RUN_DIR = f"{npu_qualcomm.DEVICE_PREFIX}{RID}"


def _nothing_left(phone: FakeAdb) -> bool:
    """No run directory and no lock of litetune's on the phone."""
    root = phone.path(npu_qualcomm.DEVICE_ROOT)
    return not root.exists() or not any(p.name.startswith("litetune-") for p in root.iterdir())


def _run(phone: FakeAdb, tmp_path: Path, sides, common=None, soc="SM8750", **kwargs):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return npu_qualcomm.run_sides(
        sides,
        common or _texts(tmp_path, ["a", "b", "c"]),
        work,
        soc,
        600,
        adb_run=kwargs.pop("adb_run", phone),
        build=kwargs.pop("build", fake_build(tmp_path / "apks")),
        run_id=kwargs.pop("run_id", RID),
        environ=kwargs.pop("environ", {}),
        **kwargs,
    )


def _model(tmp_path: Path, name: str = "m.litertlm", data: bytes = b"model bytes") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_a_run_installs_pushes_runs_pulls_and_removes_everything(phone, tmp_path):
    model = _model(tmp_path)
    run = _run(phone, tmp_path, [("candidate", model)])
    assert run.failure is None, run
    side = run.sides["candidate"]
    assert side.failure is None, side.failure
    assert side.report["rows"] == 3 and side.report["dim"] == 8
    assert side.report["device"]["npu"]["npu_signatures"] == ENCODER
    assert (tmp_path / "work" / "candidate.npy").is_file()
    assert phone.ran == ["candidate"]
    assert phone.installed == [
        "app.apk",
        "test.apk",
        f"-{npu_qualcomm.TEST_PACKAGE}",
        f"-{npu_qualcomm.PACKAGE}",
    ]
    assert _nothing_left(phone) and phone.packages == set()
    assert run.device["cleaned"] is True and run.device["phone"]["soc_model"] == "SM8750"
    assert run.device["run_id"] == RID and run.device["run_dir"] == RUN_DIR
    assert run.device["models"]["candidate"]["sha256"] == hashlib.sha256(b"model bytes").hexdigest()
    # logcat cleared right before the run and read right after it.
    words = [c[0] if c[0] != "shell" else c[1].split()[0] for c in phone.calls]
    i = words.index("am")
    assert words[i - 1] == "logcat" and phone.calls[i - 1] == ["logcat", "-c"]
    assert phone.calls[i + 1] == ["logcat", "-d", "-v", "threadtime"]
    assert words[0] == "echo"  # the properties before anything is installed
    instrument = phone.calls[i][1]
    assert f"-e class {npu_qualcomm.TEST_CLASS}" in instrument
    assert f"-e spec {RUN_DIR}/spec-candidate.json" in instrument
    # The lock before the packages are listed, the packages before anything is installed.
    lock = next(i for i, w in enumerate(words) if w == "if" and "mkdir" in phone.calls[i][1])
    listed = words.index("pm")
    assert lock < listed < words.index("install")


def test_the_spec_names_what_the_runner_reads(phone, tmp_path, monkeypatch):
    specs: list[dict[str, Any]] = []
    real = phone._shell

    def shell(command):
        if command.startswith("am instrument"):
            spec = phone.path(f"{RUN_DIR}/spec-candidate.json")
            specs.append(json.loads(spec.read_text(encoding="utf-8")))
        return real(command)

    monkeypatch.setattr(phone, "_shell", shell)
    _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    spec = specs[0]
    assert spec["model"] == f"{RUN_DIR}/candidate.litertlm"
    assert spec["kind"] == "texts" and spec["backend"] == "npu"
    assert spec["out_name"] == f"candidate-{RID}" and spec["run_id"] == RID
    assert spec["texts"] == ["a", "b", "c"] and spec["prefix"] == "task: x | query: "
    assert spec["max_input_length"] == 1024
    assert spec["runtime"]["native_sha256"] == npu_qualcomm.NATIVE.sha256
    assert spec["runtime"]["qnn_runtime_sha256"] == npu_qualcomm.QNN_RUNTIME.sha256


def test_a_run_works_only_in_its_own_directory_and_leaves_others_alone(phone, tmp_path):
    other = phone.path(f"{npu_qualcomm.DEVICE_PREFIX}20261111-090000-ffffffff")
    other.mkdir(parents=True)
    (other / "candidate.litertlm").write_bytes(b"another run's model")
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.sides["candidate"].failure is None
    assert all(p.startswith(RUN_DIR + "/") for p in phone.pushes)
    assert (other / "candidate.litertlm").read_bytes() == b"another run's model"
    assert run.device["cleaned"] is True


def test_a_phone_another_verify_holds_is_refused_and_its_lock_kept(phone, tmp_path):
    lock = phone.path(npu_qualcomm.LOCK_DIR)
    lock.mkdir(parents=True)
    (lock / "owner").write_text("20261112-110000-11111111 host mini pid 42 since now\n")
    build = fake_build(tmp_path / "apks")
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))], build=build)
    assert run.failure is not None and "another litetune verify holds R5CX0001" in run.failure
    assert "20261112-110000-11111111 host mini pid 42" in run.failure
    assert f"adb -s R5CX0001 shell rm -r {npu_qualcomm.LOCK_DIR}" in run.failure
    assert phone.installed == [] and phone.pushes == [] and phone.ran == []
    assert (lock / "owner").read_text().startswith("20261112-110000-11111111")


def test_two_runs_on_one_phone_cannot_both_hold_it(phone, tmp_path, monkeypatch):
    """The second verify starts while the first is embedding: it is refused, and the first
    finishes with its own output."""
    second: list[Any] = []
    real = phone._shell

    def shell(command):
        if command.startswith("am instrument") and not second:
            work = tmp_path / "work-2"
            work.mkdir()
            second.append(
                npu_qualcomm.run_sides(
                    [("candidate", _model(tmp_path, "m2.litertlm", b"other model"))],
                    _texts(tmp_path, ["x"]),
                    work,
                    "SM8750",
                    600,
                    adb_run=phone,
                    build=fake_build(tmp_path / "apks2"),
                    run_id="20261112-120001-0000ffff",
                    environ={},
                )
            )
        return real(command)

    monkeypatch.setattr(phone, "_shell", shell)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert "another litetune verify holds" in (second[0].failure or "")
    assert "left_on_phone" not in second[0].device and phone.ran == ["candidate"]
    assert run.sides["candidate"].failure is None
    assert _nothing_left(phone)


def test_an_output_of_another_spec_is_not_accepted(phone, tmp_path, monkeypatch):
    from phone_fakes import emulate_runner

    def runner(adb, spec):
        emulate_runner(adb, spec)
        out = adb.path(f"{npu_qualcomm.OUT_DIR}/{spec['out_name']}/run.json")
        run = json.loads(out.read_text(encoding="utf-8"))
        run["spec_sha256"] = "f" * 64
        out.write_text(json.dumps(run), encoding="utf-8")

    monkeypatch.setattr("phone_fakes.emulate_runner", runner)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and "is not this run's" in failure and "f" * 64 in failure


def test_an_output_of_another_run_is_not_accepted_even_when_it_is_an_error(
    phone, tmp_path, monkeypatch
):
    from phone_fakes import emulate_runner

    def runner(adb, spec):
        emulate_runner(adb, {**spec, "run_id": "20261112-000000-00000000"})

    phone.runner_error["candidate"] = "another run's refusal"
    monkeypatch.setattr("phone_fakes.emulate_runner", runner)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure or ""
    assert "is not this run's" in failure and "another run's refusal" not in failure


@pytest.mark.parametrize("installed", [{"dev.litetune.runner"}, {"dev.litetune.runner.test"}])
def test_a_runner_already_installed_is_refused_not_removed(phone, tmp_path, installed):
    phone.packages = set(installed)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is not None and "is already installed on R5CX0001" in run.failure
    for name in installed:
        assert f"adb -s R5CX0001 uninstall {name}" in run.failure
    assert phone.packages == installed
    assert not any(x.startswith("-") for x in phone.installed) and phone.pushes == []
    assert run.device["cleaned"] is True and _nothing_left(phone)


def test_a_failed_install_removes_nothing_it_did_not_install(phone, tmp_path):
    phone.fail = {"install": "adb: failed to install app.apk: INSTALL_FAILED_UPDATE_INCOMPATIBLE"}
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is not None and "INSTALL_FAILED_UPDATE_INCOMPATIBLE" in run.failure
    assert not any(x.startswith("-") for x in phone.installed)
    assert run.device["cleaned"] is True and "left_on_phone" not in run.device


def test_a_failed_second_install_removes_the_first(phone, tmp_path):
    calls = {"n": 0}

    def call(argv, **kwargs):
        if argv[3:4] == ["install"]:
            calls["n"] += 1
            if calls["n"] == 2:
                return subprocess.CompletedProcess(
                    argv, 1, "", "INSTALL_FAILED_INSUFFICIENT_STORAGE"
                )
        return FakeAdb.__call__(phone, argv, **kwargs)

    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))], adb_run=call)
    assert run.failure is not None and "INSTALL_FAILED_INSUFFICIENT_STORAGE" in run.failure
    assert [x for x in phone.installed if x.startswith("-")] == [f"-{npu_qualcomm.PACKAGE}"]
    assert run.device["cleaned"] is True and phone.packages == set()


def test_a_push_that_does_not_land_whole_fails_the_run(phone, tmp_path, monkeypatch):
    real = phone._answer

    def answer(args):
        out = real(args)
        if args[0] == "push" and args[2].endswith(".litertlm"):
            phone.path(args[2]).write_bytes(b"short")
        return out

    monkeypatch.setattr(phone, "_answer", answer)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is not None and "not the 11 bytes" in run.failure
    assert phone.ran == [] and _nothing_left(phone)


def test_a_phone_with_another_soc_is_refused_before_anything_is_installed(phone, tmp_path):
    phone.props["ro.soc.model"] = "SM8650"
    build = fake_build(tmp_path / "apks")
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))], build=build)
    assert run.failure is not None and "compiled for SM8750" in run.failure
    assert "ro.soc.model is SM8650" in run.failure
    assert phone.installed == [] and phone.pushes == [] and build.calls == []


@pytest.mark.parametrize(
    ("fail", "says"),
    [
        ({"push": "adb: error: failed to copy: No space left on device"}, "No space left"),
        ({"shell:am": "error: closed"}, "error: closed"),
        ({"logcat": "logcat: Unable to open log device"}, "Unable to open log device"),
    ],
)
def test_an_adb_failure_is_kept_and_the_phone_is_cleaned(phone, tmp_path, fail, says):
    phone.fail = fail
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is not None and says in run.failure and "adb exited 1" in run.failure
    assert f"-{npu_qualcomm.PACKAGE}" in phone.installed and phone.packages == set()
    assert _nothing_left(phone)


def test_a_phone_that_cannot_be_read_says_what_adb_said(phone, tmp_path):
    phone.fail = {"shell:echo": "adb: device 'R5CX0001' not found"}
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is not None
    assert "could not be read" in run.failure and "device 'R5CX0001' not found" in run.failure


def test_a_cleanup_that_fails_is_recorded_not_hidden(phone, tmp_path):
    phone.fail = {"uninstall": "Failure [DELETE_FAILED_INTERNAL_ERROR]"}
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.sides["candidate"].failure is None
    assert run.device["cleaned"] is False
    assert any("DELETE_FAILED_INTERNAL_ERROR" in x for x in run.device["left_on_phone"])


def test_a_directory_left_on_the_phone_is_recorded(phone, tmp_path, monkeypatch):
    real = phone._shell

    def shell(command):
        if command.startswith("rm "):
            return ""
        return real(command)

    monkeypatch.setattr(phone, "_shell", shell)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.device["cleaned"] is False
    assert f"{RUN_DIR} is still on the phone" in run.device["left_on_phone"]


def test_no_adb_is_refused(phone, tmp_path, monkeypatch):
    monkeypatch.setattr(npu_qualcomm, "find_adb", lambda env=None: None)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is not None and "no adb" in run.failure and phone.calls == []


# -- which phone ------------------------------------------------------------------------------

ADB = "/sdk/platform-tools/adb"


def test_attached_reads_every_serial_with_its_state(phone):
    phone.listed = {"R5CX0001": "device", "R5CX0002": "unauthorized", "emulator-5554": "offline"}
    assert npu_qualcomm.attached(ADB, phone) == phone.listed
    assert phone.device_lists == 1 and phone.calls == []


def test_attached_skips_adb_notices_and_a_serial_that_would_be_an_option(phone):
    phone.devices_notice = (
        "* daemon not running; starting now at tcp:5037\n* daemon started successfully\n"
    )
    phone.listed = {"R5CX0001": "device", "-rf": "device", "a b": "device"}
    assert npu_qualcomm.attached(ADB, phone) == {"R5CX0001": "device"}


@pytest.mark.parametrize(
    "listed",
    [
        {"R5CX0001": "device"},
        {"R5CX0002": "unauthorized", "R5CX0001": "device", "emulator-5554": "offline"},
    ],
)
def test_the_one_phone_ready_to_use_is_used(phone, listed):
    phone.listed = listed
    assert npu_qualcomm.pick_phone(ADB, phone, {}) == "R5CX0001"


def test_several_phones_without_android_serial_are_refused_by_name(phone):
    phone.listed = {"R5CX0001": "device", "R5CX0002": "device"}
    with pytest.raises(npu_qualcomm.AdbError) as exc:
        npu_qualcomm.pick_phone(ADB, phone, {})
    assert exc.value.cause == "refused"
    assert "R5CX0001, R5CX0002" in str(exc.value) and "ANDROID_SERIAL" in str(exc.value)


def test_android_serial_picks_among_several(phone):
    phone.listed = {"R5CX0001": "device", "R5CX0002": "device"}
    assert npu_qualcomm.pick_phone(ADB, phone, {"ANDROID_SERIAL": "R5CX0002"}) == "R5CX0002"


def test_android_serial_is_read_from_the_process_environment_by_default(phone, monkeypatch):
    phone.listed = {"R5CX0001": "device", "R5CX0002": "device"}
    monkeypatch.setenv("ANDROID_SERIAL", "R5CX0002")
    assert npu_qualcomm.pick_phone(ADB, phone) == "R5CX0002"


def test_android_serial_naming_an_unlisted_device_is_refused(phone):
    phone.listed = {"R5CX0001": "device"}
    with pytest.raises(npu_qualcomm.AdbError) as exc:
        npu_qualcomm.pick_phone(ADB, phone, {"ANDROID_SERIAL": "R5CX0009"})
    assert exc.value.cause == "refused"
    assert "ANDROID_SERIAL is R5CX0009" in str(exc.value) and "no such device" in str(exc.value)
    assert "R5CX0001 (device)" in str(exc.value)


@pytest.mark.parametrize("state", ["unauthorized", "offline"])
def test_android_serial_naming_a_device_not_ready_is_refused(phone, state):
    phone.listed = {"R5CX0001": "device", "R5CX0002": state}
    with pytest.raises(npu_qualcomm.AdbError) as exc:
        npu_qualcomm.pick_phone(ADB, phone, {"ANDROID_SERIAL": "R5CX0002"})
    assert exc.value.cause == "refused"
    assert f"R5CX0002, which adb lists as {state}" in str(exc.value)


def test_a_listed_serial_litetune_does_not_take_is_named_in_the_refusal(phone):
    phone.listed = {"-rf": "device"}
    with pytest.raises(npu_qualcomm.AdbError) as exc:
        npu_qualcomm.pick_phone(ADB, phone, {})
    assert exc.value.cause == "refused"
    assert "(nothing)" not in str(exc.value)
    assert "'-rf' (device; not a serial litetune takes)" in str(exc.value)


@pytest.mark.parametrize(
    ("listed", "shown"),
    [({}, "nothing"), ({"R5CX0001": "unauthorized"}, "R5CX0001 (unauthorized)")],
)
def test_no_phone_ready_to_use_is_refused(phone, listed, shown):
    phone.listed = listed
    with pytest.raises(npu_qualcomm.AdbError) as exc:
        npu_qualcomm.pick_phone(ADB, phone, {})
    assert exc.value.cause == "refused"
    assert "adb lists none ready to use" in str(exc.value) and f"({shown})" in str(exc.value)


@pytest.mark.parametrize(
    ("given", "says"),
    [
        ({"fail": {"devices": "adb: cannot connect to daemon"}}, "`adb devices` exited 1"),
        (
            {"devices_raise": subprocess.TimeoutExpired([ADB, "devices"], 120)},
            "`adb devices` did not finish within",
        ),
        ({"devices_raise": FileNotFoundError(2, "No such file", ADB)}, "could not be started"),
    ],
)
def test_adb_devices_failing_is_a_run_error(phone, given, says):
    for name, value in given.items():
        setattr(phone, name, value)
    with pytest.raises(npu_qualcomm.AdbError) as exc:
        npu_qualcomm.pick_phone(ADB, phone, {})
    assert exc.value.cause == "run" and says in str(exc.value)
    if "fail" in given:
        assert "cannot connect to daemon" in str(exc.value)


def _serials_used(phone: FakeAdb) -> tuple[Any, list[str]]:
    """`phone` as `adb_run`, and the serial each `adb -s` call named."""
    serials: list[str] = []

    def call(argv, **kwargs):
        if argv[1:2] == ["-s"]:
            serials.append(argv[2])
        return FakeAdb.__call__(phone, argv, **kwargs)

    return call, serials


def test_the_run_uses_the_phone_android_serial_picks_for_every_call(phone, tmp_path):
    phone.serial = "R5CX0002"
    phone.listed = {"R5CX0001": "device", "R5CX0002": "device"}
    call, serials = _serials_used(phone)
    run = _run(
        phone,
        tmp_path,
        [("candidate", _model(tmp_path))],
        adb_run=call,
        environ={"ANDROID_SERIAL": "R5CX0002"},
    )
    assert run.failure is None and run.sides["candidate"].failure is None, run
    assert run.device["serial"] == "R5CX0002" and "target" not in run.device
    assert phone.device_lists == 1 and serials and set(serials) == {"R5CX0002"}
    assert len(serials) == len(phone.calls) and run.device["cleaned"] is True


def test_the_one_attached_phone_is_recorded(phone, tmp_path):
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is None and run.device["serial"] == "R5CX0001"


@pytest.mark.parametrize(
    ("listed", "environ", "says"),
    [
        (
            {"R5CX0001": "device", "R5CX0002": "device"},
            {},
            "several phones ready to use (R5CX0001, R5CX0002); set ANDROID_SERIAL",
        ),
        ({"R5CX0001": "device"}, {"ANDROID_SERIAL": "R5CX0009"}, "no such device"),
        ({"R5CX0001": "unauthorized"}, {"ANDROID_SERIAL": "R5CX0001"}, "as unauthorized"),
        ({"R5CX0001": "offline"}, {}, "none ready to use"),
        ({}, {}, "none ready to use (nothing)"),
    ],
)
def test_a_phone_that_cannot_be_picked_is_refused_before_anything_runs_on_it(
    phone, tmp_path, listed, environ, says
):
    phone.listed = listed
    build = fake_build(tmp_path / "apks")
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))], build=build, environ=environ)
    assert run.failure is not None and says in run.failure
    assert run.sides == {} and "serial" not in run.device
    assert phone.device_lists == 1 and phone.calls == [] and build.calls == []


def test_adb_devices_failing_fails_the_run_before_anything_runs_on_the_phone(phone, tmp_path):
    phone.fail = {"devices": "adb: cannot connect to daemon"}
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is not None and "`adb devices` exited 1" in run.failure
    assert "cannot connect to daemon" in run.failure and phone.calls == []


def test_a_runner_that_cannot_be_built_installs_nothing(phone, tmp_path):
    def build(**kwargs):
        raise npu_qualcomm.RunnerBuildError("Gradle exited 1: boom")

    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))], build=build)
    assert run.failure == "the Android runner could not be built: Gradle exited 1: boom"
    assert [c[1].split()[0] for c in phone.calls] == ["echo"]  # its properties, nothing else


def test_a_side_whose_signature_was_not_on_the_npu_fails_by_name(phone, tmp_path):
    spec = {"kind": "texts"}
    phone.logcat_for["candidate"] = npu_logcat(spec, skip=("encoder_1x256",))
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert (
        failure is not None and "no QNN context after the dispatch of ['encoder_1x256']" in failure
    )


def test_a_side_logged_by_another_process_fails(phone, tmp_path):
    phone.logcat_for["candidate"] = npu_logcat({"kind": "texts"}, pid=PID + 1)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and f"no line of the runner's process ({PID})" in failure


def test_a_signature_initialised_without_a_qnn_context_fails(phone, tmp_path):
    phone.logcat_for["candidate"] = npu_logcat({"kind": "texts"}, no_context=("encoder_1x512",))
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert (
        failure is not None and "no QNN context after the dispatch of ['encoder_1x512']" in failure
    )
    assert "dispatch initialised for ['encoder_1x1024'" in failure


@pytest.mark.parametrize(
    "line",
    [
        "[qnn_manager.cc:300] Failed to create QNN context for bytecode 0x755ee40ed0",
        "[litert_dispatch_device_context.cc:250] Releasing QNN context",
    ],
)
def test_only_the_measured_context_lines_count(line):
    """The two lines the measured runs logged for a context are the only ones that count;
    these are made up, in the same format, and say something else."""
    text = (
        "10-31 04:43:15.342 16591 16606 I litert  : [dispatch_delegate.cc:128] "
        "DispatchDelegate::Initialize encoder_1x128\n"
        f"10-31 04:43:15.342 16591 16606 I litert  : {line}\n"
    )
    e = qualcomm_npu_evidence(text, 16591)
    assert e["dispatch_signatures"] == ["encoder_1x128"] and e["npu_signatures"] == []
    assert e["qnn_contexts"] == 0


def test_the_runner_packages_the_two_libraries_of_the_native_archive():
    """LiteRT-LM and its Qualcomm dispatch: native-v0.21.0 has no constraint provider library
    any more, and every library the runner packages is one the APK is checked for."""
    assert set(npu_qualcomm.NATIVE_LIBRARIES) == {"libLiteRtLm.so", "libLiteRtDispatch_Qualcomm.so"}
    assert set(npu_qualcomm.NATIVE_LIBRARIES) <= set(APK_LIBRARIES)


@pytest.mark.parametrize("tag", ["litetune-runner", "tflite", "dev.litetune.runner"])
def test_a_signature_only_litert_logged_is_evidence(tag):
    """Found in review: the runner logs the runtime's errors, which can quote the model, and
    a rejected reply naming a signature, followed by a QNN context line, read as that
    signature dispatched to the NPU. Only LiteRT's own tag counts for the dispatch."""
    text = (
        f"10-31 04:43:15.342 16591 16606 E {tag}: send_message failed (status 13): "
        "DispatchDelegate::Initialize PRIVATE_MODEL_TEXT\n"
        f"10-31 04:43:15.343 16591 16606 E {tag}: Creating new QNN context for bytecode 0x1\n"
        f"10-31 04:43:15.344 16591 16606 E {tag}: Loaded qnn shared library\n"
        f"10-31 04:43:15.345 16591 16606 E {tag}: Loading shared library: "
        "/x/libLiteRtDispatch_Qualcomm.so\n"
    )
    e = qualcomm_npu_evidence(text, 16591)
    assert e["dispatch_signatures"] == [] and e["npu_signatures"] == []
    assert e["qnn_contexts"] == 0 and e["qnn_loaded"] is False
    assert e["dispatch_library"] is None
    assert e["log_lines"] == 4, "the lines are the process's; they are not evidence"
    litert = text.replace(f" E {tag}: ", " I litert  : ")
    e = qualcomm_npu_evidence(litert, 16591)
    assert e["npu_signatures"] == ["PRIVATE_MODEL_TEXT"] and e["qnn_loaded"] is True
    assert e["dispatch_library"] == "/x/libLiteRtDispatch_Qualcomm.so"


def test_the_runners_own_lines_open_no_dsp_session():
    line = (
        "11-04 16:21:29.433 14721 14735 {level} {tag}: vendor/qcom/proprietary/adsprpc/src/"
        "fastrpc_apps_user.c:3948: Created user PD on domain 3, dbg_trace 0x0\n"
    )
    own = line.format(level="E", tag="litetune-runner")
    app = line.format(level="I", tag="dev.litetune.runner")
    assert qualcomm_npu_evidence(own, 14721)["dsp_session"] is False
    assert qualcomm_npu_evidence(app, 14721)["dsp_session"] is True


def test_a_failed_install_is_kept_even_when_adb_exits_0(phone, tmp_path, monkeypatch):
    real = phone._answer

    def answer(args):
        if args[0] == "install":
            return "Performing Streamed Install\nFailure [INSTALL_FAILED_INSUFFICIENT_STORAGE]\n"
        return real(args)

    monkeypatch.setattr(phone, "_answer", answer)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is not None and "INSTALL_FAILED_INSUFFICIENT_STORAGE" in run.failure
    assert phone.ran == []


def test_a_failed_uninstall_is_kept_even_when_adb_exits_0(phone, tmp_path, monkeypatch):
    real = phone._answer

    def answer(args):
        if args[0] == "uninstall":
            return "Failure [DELETE_FAILED_INTERNAL_ERROR]\n"
        return real(args)

    monkeypatch.setattr(phone, "_answer", answer)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.device["cleaned"] is False
    assert any("DELETE_FAILED_INTERNAL_ERROR" in x for x in run.device["left_on_phone"])


def test_a_dispatch_loaded_from_elsewhere_fails(phone, tmp_path):
    phone.logcat_for["candidate"] = npu_logcat({"kind": "texts"}).replace(
        f"{NATIVE_DIR}/libLiteRtDispatch_Qualcomm.so", "/vendor/lib64/libLiteRtDispatch_Qualcomm.so"
    )
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and "/vendor/lib64/libLiteRtDispatch_Qualcomm.so" in failure


@pytest.mark.parametrize("line", ["Loaded qnn shared library", "Created user PD on domain 3"])
def test_no_qnn_or_no_dsp_session_fails(phone, tmp_path, line):
    phone.logcat_for["candidate"] = "".join(
        x for x in npu_logcat({"kind": "texts"}).splitlines(keepends=True) if line not in x
    )
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and "QNN loaded and a DSP session" in failure


def test_a_library_from_outside_the_apk_fails(phone, tmp_path):
    phone.libraries_for["candidate"] = [
        ("/vendor/lib64" if n == "libQnnHtp.so" else NATIVE_DIR, n, sha)
        for n, sha in APK_LIBRARIES.items()
    ]
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and "/vendor/lib64/libQnnHtp.so" in failure


def test_the_runners_refusal_is_the_failure_and_the_base_does_not_run(phone, tmp_path):
    phone.runner_error["candidate"] = (
        "the runtime did not build the engine: engine_create returned NULL"
    )
    run = _run(
        phone, tmp_path, [("candidate", _model(tmp_path)), ("base", _model(tmp_path, "g", b"g"))]
    )
    assert "engine_create returned NULL" in (run.sides["candidate"].failure or "")
    assert run.sides["base"].failure == "it did not run: the candidate failed first"
    assert phone.ran == ["candidate"]


def test_a_crashed_instrumentation_fails_with_its_words(phone, tmp_path):
    phone.instrument_output = "INSTRUMENTATION_RESULT: shortMsg=Process crashed.\n"
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and "Process crashed" in failure


def test_a_runner_that_crashed_before_writing_fails_with_the_instrumentations_words(
    phone, tmp_path
):
    phone.silent = {"candidate"}
    phone.instrument_output = (
        "INSTRUMENTATION_RESULT: shortMsg=Process crashed.\nINSTRUMENTATION_CODE: 0\n"
    )
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure or ""
    assert failure.startswith("the runner wrote no run.json; not fetched: run.json: ")
    assert "the instrumentation said: INSTRUMENTATION_RESULT: shortMsg=Process crashed." in failure
    # Not mistaken for another run's output: there is no output to bind.
    assert "not this run's" not in failure


def test_a_model_read_as_other_bytes_fails(phone, tmp_path, monkeypatch):
    from phone_fakes import emulate_runner

    def runner(adb, spec):
        adb.path(spec["model"]).write_bytes(b"swapped")
        emulate_runner(adb, spec)

    monkeypatch.setattr("phone_fakes.emulate_runner", runner)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and "not the" in failure and "that was pushed" in failure


def test_a_vectors_file_that_could_not_be_pulled_fails_with_why(phone, tmp_path):
    phone.fail_pull = {"vectors.bin"}
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and "vectors.bin: pulling" in failure and "failed to stat" in failure


def test_both_sides_run_in_order_each_with_its_own_logcat(phone, tmp_path):
    base = _model(tmp_path, "google.litertlm", b"google")
    run = _run(
        phone,
        tmp_path,
        [("candidate", _model(tmp_path)), ("base", base)],
        described={"base": {"google": {"filename": "g"}}},
    )
    assert phone.ran == ["candidate", "base"]
    assert run.sides["base"].failure is None
    assert run.device["models"]["base"]["google"] == {"filename": "g"}
    assert phone.calls.count(["logcat", "-c"]) == 2


def test_pictures_go_to_the_phone_as_files_by_row_and_both_towers_must_be_on_the_npu(
    phone, tmp_path
):
    pictures = []
    for i in range(3):
        p = tmp_path / f"p{i}.PNG"
        p.write_bytes(b"png %d" % i)
        pictures.append(p)
    listed = tmp_path / "images.json"
    listed.write_text(json.dumps([str(p) for p in pictures]), encoding="utf-8")
    common = {
        "images": str(listed),
        "image_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in pictures],
        "vision_tokens": 70,
        "max_input_length": 1024,
    }
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))], common=common)
    side = run.sides["candidate"]
    assert side.failure is None, side.failure
    assert "vision_70" in side.report["device"]["npu"]["npu_signatures"]
    assert run.device["expected_signatures"][-1] == "vision_70"
    pushed = [c for c in phone.calls if c[0] == "push" and c[1].endswith("/.")]
    assert pushed and pushed[0][2] == f"{RUN_DIR}/images/"
    phone2 = FakeAdb(root=tmp_path / "phone2", vectors_for=_vector)
    phone2.root.mkdir()
    phone2.logcat_for["candidate"] = npu_logcat(
        {"kind": "images", "vision_tokens": 70}, skip=("vision_70",)
    )
    (tmp_path / "work2").mkdir()
    run2 = npu_qualcomm.run_sides(
        [("candidate", _model(tmp_path))],
        common,
        tmp_path / "work2",
        "SM8750",
        600,
        adb_run=phone2,
        build=fake_build(tmp_path / "apks"),
        environ={},
    )
    assert "['vision_70']" in (run2.sides["candidate"].failure or "")


def test_the_google_files_are_pinned_for_every_soc_and_kind():
    for soc in npu_qualcomm.NPU_SOCS:
        for kind in ("text", "image"):
            f = npu_qualcomm.google_file(kind, soc)
            assert f is not None and f.soc == soc and len(f.sha256) == 64 and f.bytes > 1e8
            assert f"Qualcomm_{soc}" in f.filename
    assert npu_qualcomm.google_file("text", "PTL") is None


def test_a_vectors_row_is_float32_little_endian(phone, tmp_path):
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.sides["candidate"].failure is None
    data = (tmp_path / "work" / "out-candidate" / "vectors.bin").read_bytes()
    first = struct.unpack("<8f", data[:32])
    assert abs(sum(x * x for x in first) - 1) < 1e-5


# -- the Skel, the raw norms, timeouts, the lock ---------------------------------------------

SKEL = "libQnnHtpV79Skel.so"


def _skel_evidence(files=(f"{NATIVE_DIR}/{SKEL}",), opened=(SKEL,)) -> dict[str, Any]:
    return {"skel_files": list(files), "skel_opened": list(opened)}


def _native_files(sha: str | None = None) -> list[dict[str, Any]]:
    return [{"name": SKEL, "bytes": 1, "sha256": sha or "a" * 64}]


def test_a_skel_from_the_apk_with_its_bytes_is_held():
    skel, problem = npu_qualcomm.skel_held(
        _skel_evidence(), NATIVE_DIR, _native_files(), {SKEL: "a" * 64}, "SM8750"
    )
    assert problem is None and skel["held"] is True and skel["expected"] == SKEL


def test_no_skel_line_is_not_held_and_not_a_failure():
    skel, problem = npu_qualcomm.skel_held(
        _skel_evidence((), ()), NATIVE_DIR, _native_files(), {SKEL: "a" * 64}, "SM8750"
    )
    assert problem is None and skel["held"] is False


@pytest.mark.parametrize(
    ("evidence", "native_sha", "soc", "says"),
    [
        (_skel_evidence(opened=("libQnnHtpV75Skel.so",)), None, "SM8750", "opened libQnnHtpV75"),
        (_skel_evidence(), None, "SM8650", "not libQnnHtpV75Skel.so"),
        (_skel_evidence(files=(f"/vendor/dsp/cdsp/{SKEL}",)), None, "SM8750", "/vendor/dsp/cdsp"),
        (_skel_evidence(files=(f"{NATIVE_DIR}/libQnnHtpV73Skel.so",)), None, "SM8750", "V73"),
        (_skel_evidence(), "b" * 64, "SM8750", "not the " + "a" * 64),
    ],
)
def test_a_skel_from_elsewhere_or_of_other_bytes_fails(evidence, native_sha, soc, says):
    packaged = {SKEL: "a" * 64, "libQnnHtpV75Skel.so": "c" * 64}
    _, problem = npu_qualcomm.skel_held(
        evidence, NATIVE_DIR, _native_files(native_sha), packaged, soc
    )
    assert problem is not None and says in problem


def test_a_skel_the_runner_did_not_list_fails():
    _, problem = npu_qualcomm.skel_held(
        _skel_evidence(), NATIVE_DIR, None, {SKEL: "a" * 64}, "SM8750"
    )
    assert problem is not None and "is sha256 None" in problem


def test_the_hexagon_version_is_known_for_every_soc():
    assert set(npu_qualcomm.HEXAGON) == set(npu_qualcomm.NPU_SOCS)


def test_a_dsp_skel_from_elsewhere_fails_the_side(phone, tmp_path):
    phone.logcat_for["candidate"] = npu_logcat({"kind": "texts"}, skel=f"/vendor/dsp/cdsp/{SKEL}")
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and f"/vendor/dsp/cdsp/{SKEL}" in failure


def test_a_dsp_skel_of_other_bytes_fails_the_side(phone, tmp_path):
    phone.native_files_for["candidate"] = [(SKEL, "0" * 64)]
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and "not the" in failure and SKEL in failure


def test_a_held_skel_is_recorded_on_the_side(phone, tmp_path):
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.sides["candidate"].report["device"]["skel"]["held"] is True


def _output(tmp_path: Path, raw: Any, rows: int = 2) -> tuple[dict[str, Any], str | None]:
    from litetune.device_runner import read_output

    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "vectors.bin").write_bytes(struct.pack("<4f", 1, 0, 0, 1))
    run = {"schema": "litetune.device-run/1", "rows": rows, "dim": 2, "raw_norms": raw}
    (out / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return read_output(out, rows, tmp_path / "v.npy")


@pytest.mark.parametrize("raw", [[1.0, 1.0], [1.00009, 0.99991], [1, 1]])
def test_raw_norms_within_the_tolerance_pass(tmp_path, raw):
    report, failure = _output(tmp_path, raw)
    assert failure is None
    assert report["device_run"]["raw_norm_max_deviation"] == pytest.approx(
        max(abs(x - 1) for x in raw)
    )


@pytest.mark.parametrize(
    ("raw", "says"),
    [
        ([1.0, 1.00011], "input 1 has L2 norm 1.00011"),
        ([3.7, 1.0], "input 0 has L2 norm 3.7"),
        ([1.0], "not 2 finite numbers"),
        ([1.0, "1"], "not 2 finite numbers"),
        ("1,1", "not 2 finite numbers"),
    ],
)
def test_raw_norms_off_unit_length_or_malformed_fail(tmp_path, raw, says):
    _, failure = _output(tmp_path, raw)
    assert failure is not None and says in failure


def test_no_raw_norms_is_none_in_the_shared_reader(tmp_path):
    from litetune.device_runner import read_output

    out = tmp_path / "out"
    out.mkdir()
    (out / "vectors.bin").write_bytes(struct.pack("<2f", 1, 0))
    (out / "run.json").write_text(
        json.dumps({"schema": "litetune.device-run/1", "rows": 1, "dim": 2}), encoding="utf-8"
    )
    report, failure = read_output(out, 1, tmp_path / "v.npy")
    assert failure is None and report["device_run"]["raw_norm_max_deviation"] is None


def test_a_phone_side_without_raw_norms_fails(phone, tmp_path, monkeypatch):
    from phone_fakes import emulate_runner

    def runner(adb, spec):
        emulate_runner(adb, spec)
        out = adb.path(f"{npu_qualcomm.OUT_DIR}/{spec['out_name']}/run.json")
        run = json.loads(out.read_text(encoding="utf-8"))
        del run["raw_norms"]
        out.write_text(json.dumps(run), encoding="utf-8")

    monkeypatch.setattr("phone_fakes.emulate_runner", runner)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    failure = run.sides["candidate"].failure
    assert failure is not None and "reported no raw norms" in failure


@pytest.mark.parametrize("given", ["text", "bytes"])
def test_a_timeout_keeps_what_adb_had_said(given):
    def run(argv, **kwargs):
        out, err = "12 files pushed", "adb: warning: slow transfer"
        if given == "bytes":
            raise subprocess.TimeoutExpired(argv, 5, output=out.encode(), stderr=err.encode())
        raise subprocess.TimeoutExpired(argv, 5, output=out, stderr=err)

    with pytest.raises(npu_qualcomm.AdbError) as err:
        npu_qualcomm.Phone("s", "adb", run).call(["push", "a", "b"], 5, "pushing a")
    said = str(err.value)
    assert "did not finish within 5s" in said
    assert "stderr so far: adb: warning: slow transfer" in said
    assert "stdout so far: 12 files pushed" in said


def test_a_timeout_with_nothing_said_says_only_the_timeout():
    def run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 5)

    with pytest.raises(npu_qualcomm.AdbError) as err:
        npu_qualcomm.Phone("s", "adb", run).call(["push", "a", "b"], 5, "pushing a")
    assert str(err.value) == "pushing a: adb did not finish within 5s"


def test_the_lock_is_released_only_by_its_own_run(phone):
    p = npu_qualcomm.Phone(phone.serial, "adb", phone)
    assert p.take_lock(RID, "host h pid 1") is None
    assert p.take_lock("20261112-120001-0000ffff", "host h pid 2") == f"{RID} host h pid 1"
    left = p.release_lock("20261112-120001-0000ffff")
    assert left is not None and "no longer named this run" in left
    assert phone.path(npu_qualcomm.LOCK_DIR).exists()
    assert p.release_lock(RID) is None and not phone.path(npu_qualcomm.LOCK_DIR).exists()


@pytest.mark.parametrize(
    "path",
    [
        npu_qualcomm.DEVICE_ROOT,
        npu_qualcomm.LOCK_DIR,
        f"{npu_qualcomm.DEVICE_PREFIX}x",
        f"{npu_qualcomm.DEVICE_PREFIX}{RID}/..",
        "/sdcard",
    ],
)
def test_only_a_run_directory_is_ever_removed(phone, path):
    p = npu_qualcomm.Phone(phone.serial, "adb", phone)
    with pytest.raises(ValueError, match="not a run directory"):
        p.remove_run_dir(path)
    assert phone.calls == []


def test_a_run_id_is_unique_and_of_the_shape_removal_takes():
    ids = {npu_qualcomm.new_run_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(npu_qualcomm._RUN_ID.fullmatch(i) for i in ids)


def test_a_skel_opened_without_the_file_it_was_read_from_is_not_held():
    """The DSP named the right Skel, and no line says which file it came from: not a
    failure, and not held either."""
    skel, problem = npu_qualcomm.skel_held(
        _skel_evidence(files=()), NATIVE_DIR, _native_files(), {SKEL: "a" * 64}, "SM8750"
    )
    assert problem is None and skel["held"] is False and skel["opened"] == [SKEL]


# -- installs that race, fail or lose their answer ------------------------------------------


def test_installs_never_replace_a_package(phone, tmp_path):
    _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    installs = [c for c in phone.calls if c[0] == "install"]
    assert len(installs) == 2 and all("-r" not in c for c in installs)


def test_a_package_that_appears_after_the_check_is_not_replaced_or_removed(
    phone, tmp_path, monkeypatch
):
    """Someone installs the runner between litetune's check and its install: the install
    fails, and their package is neither replaced nor uninstalled."""
    real = phone._shell

    def shell(command):
        out = real(command)
        if command.startswith("pm list packages") and not phone.installed:
            phone.packages.add(npu_qualcomm.PACKAGE)  # theirs, right after the check
        return out

    monkeypatch.setattr(phone, "_shell", shell)
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is not None and "INSTALL_FAILED_ALREADY_EXISTS" in run.failure
    assert phone.installed == []  # nothing installed, nothing uninstalled
    assert phone.packages == {npu_qualcomm.PACKAGE}
    assert "installed_without_success" not in run.device
    assert run.device["found_not_ours"] == [npu_qualcomm.PACKAGE]


def test_an_install_that_committed_but_timed_out_is_found_and_removed(phone, tmp_path):
    phone.install_then_timeout = {str(tmp_path / "apks" / "test.apk")}
    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))])
    assert run.failure is not None and "did not finish within" in run.failure
    assert run.device["installed_without_success"] == [npu_qualcomm.TEST_PACKAGE]
    assert phone.packages == set()
    assert [x for x in phone.installed if x.startswith("-")] == [
        f"-{npu_qualcomm.TEST_PACKAGE}",
        f"-{npu_qualcomm.PACKAGE}",
    ]
    assert run.device["cleaned"] is True


def test_a_cleanup_that_cannot_list_the_packages_is_not_clean(phone, tmp_path):
    seen = {"n": 0}

    def call(argv, **kwargs):
        if argv[3:4] == ["shell"] and argv[4].startswith("pm list packages"):
            seen["n"] += 1
            if seen["n"] == 2:
                return subprocess.CompletedProcess(argv, 1, "", "error: closed")
        return FakeAdb.__call__(phone, argv, **kwargs)

    run = _run(phone, tmp_path, [("candidate", _model(tmp_path))], adb_run=call)
    assert run.sides["candidate"].failure is None
    assert run.device["cleaned"] is False
    assert any(
        "could not be read" in x and "error: closed" in x for x in run.device["left_on_phone"]
    )


def test_a_skel_shown_by_one_line_only_is_not_held(phone, tmp_path):
    for skel, opened in ((f"{NATIVE_DIR}/./{SKEL}", None), (None, SKEL)):
        phone.logcat_for["candidate"] = npu_logcat({"kind": "texts"}, skel=skel, skel_opened=opened)
        (tmp_path / str(bool(skel))).mkdir()
        run = _run(phone, tmp_path / str(bool(skel)), [("candidate", _model(tmp_path))])
        side = run.sides["candidate"]
        assert side.failure is None, side.failure
        assert side.report["device"]["skel"]["held"] is False


@pytest.mark.parametrize("native_sha", [None, "b" * 64])
def test_the_file_line_alone_is_not_held_in_the_check_either(native_sha):
    skel, problem = npu_qualcomm.skel_held(
        _skel_evidence(opened=()), NATIVE_DIR, _native_files(native_sha), {SKEL: "a" * 64}, "SM8750"
    )
    assert problem is None and skel["held"] is False
