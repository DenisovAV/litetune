"""The Intel NPU path's own parts: the host and its NPU, the pinned native archive in the
cache, the runner contract, a whole local run over `npu_fakes.FakeRunner`, the compile checks,
and `compile_for_intel` over stand-in environments."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import tarfile
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from npu_fakes import (
    LNL_FACTS,
    PTL_FACTS,
    FakeLib,
    FakeRunner,
    npu_log,
    pinned_sha256,
    runner_namespace,
)

from litetune import device_runner, envs, npu_intel
from litetune.embedding_npu import NPU_SIGNATURES, EmbeddingNpuError, NpuResult
from litetune.npu_intel import NpuFacts

# -- the host and its NPU ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("system", "machine", "refused"),
    [
        ("win32", "AMD64", False),
        ("win32", "x86_64", False),
        ("win32", "ARM64", True),
        ("darwin", "x86_64", True),
        ("linux", "AMD64", True),
    ],
)
def test_only_windows_x86_64_compiles_and_runs_an_intel_npu_file(system, machine, refused):
    problem = npu_intel.host_problem(system, machine)
    assert (problem is not None) == refused
    if refused:
        assert "run litetune there" in (problem or "") and system in (problem or "")


def _proc(stdout: str, code: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, stdout, stderr)


def test_read_npu_reads_each_devices_pci_id_and_name_from_powershell():
    seen: list[list[str]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(argv)
        assert kwargs["timeout"] == npu_intel.PROBE_TIMEOUT_S
        return _proc("b03e\t Intel(R) AI Boost  \r\nWARNING: noise\n\n643E\tOther NPU\nABCDE\tx\n")

    facts = npu_intel.read_npu(run)
    assert facts == NpuFacts(("B03E", "643E"), ("Intel(R) AI Boost", "Other NPU"))
    assert seen[0][0] == "powershell" and "Get-PnpDevice" in seen[0][-1]
    assert facts.as_dict() == {
        "npu_pci_ids": ["B03E", "643E"],
        "npu_names": ["Intel(R) AI Boost", "Other NPU"],
    }


@pytest.mark.parametrize(
    ("outcome", "says"),
    [
        (FileNotFoundError("powershell not found"), "could not list"),
        (subprocess.TimeoutExpired("powershell", 60), "could not list"),
        (_proc("", code=1, stderr="Get-PnpDevice : access denied"), "exited 1"),
    ],
)
def test_read_npu_fails_by_name_when_powershell_cannot_answer(outcome, says):
    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    with pytest.raises(npu_intel.NpuProbeError) as caught:
        npu_intel.read_npu(run)
    assert says in str(caught.value)
    if not isinstance(outcome, BaseException):
        assert "access denied" in str(caught.value)


@pytest.mark.parametrize(
    ("facts", "says"),
    [
        (NpuFacts((), ()), "no Intel NPU litetune knows (compute accelerator PCI ids: none"),
        (NpuFacts(("7D1D",), ("Arc",)), "no Intel NPU litetune knows (compute accelerator PCI"),
        (LNL_FACTS, "compiled for PTL, and this machine's NPU is LNL"),
        (NpuFacts(("B03E", "643E"), ("a", "b")), "2 generations (LNL, PTL; PCI ids B03E, 643E)"),
    ],
)
def test_an_npu_of_no_or_another_or_several_generations_is_refused(facts, says):
    assert says in (npu_intel.npu_problem(facts, "PTL") or "")


def test_the_npu_of_the_files_generation_is_accepted():
    assert npu_intel.npu_problem(PTL_FACTS, "PTL") is None
    assert npu_intel.npu_problem(LNL_FACTS, "LNL") is None


@pytest.mark.parametrize(
    ("ids", "soc"), [(("B03E",), "PTL"), (("643E",), "LNL"), (("7D1D",), None), ((), None)]
)
def test_the_npu_generation_is_read_from_the_pci_id(ids, soc):
    assert npu_intel.soc_of(ids) == soc


# -- the pinned native archive in the cache ------------------------------------------------

_DLLS = {"LiteRtLm.dll": b"the C API", "openvino.dll": b"OpenVINO"}


def _tar(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@dataclass
class Archive:
    """The pinned archive as these tests pin it: `data` is its bytes."""

    data: bytes
    pinned: npu_intel.Pinned
    fetched: list[Path] = field(default_factory=list)

    def fetch(self, pinned: npu_intel.Pinned, dest: Path) -> None:
        assert pinned == self.pinned
        self.fetched.append(dest)
        dest.write_bytes(self.data)


@pytest.fixture
def archive(monkeypatch) -> Archive:
    files = {n: (len(d), hashlib.sha256(d).hexdigest()) for n, d in _DLLS.items()}
    monkeypatch.setattr(npu_intel, "NATIVE_FILES", files)
    data = _tar({**_DLLS, "README.txt": b"not one of the files"})
    pinned = _pin(data)
    monkeypatch.setattr(npu_intel, "NATIVE", pinned)
    return Archive(data, pinned)


def _pin(data: bytes) -> npu_intel.Pinned:
    return npu_intel.Pinned("https://n/native.tar.gz", hashlib.sha256(data).hexdigest(), len(data))


def _cache(tmp_path: Path) -> dict[str, str]:
    return {"XDG_CACHE_HOME": str(tmp_path / "xdg")}


def _left(root: Path) -> list[str]:
    """What is in the cache's `intel-native` directory but the lock files."""
    return sorted(p.name for p in root.iterdir() if not p.name.endswith(".lock"))


def _home(tmp_path: Path) -> Path:
    return (
        tmp_path
        / "xdg"
        / "litetune"
        / "intel-native"
        / f"{npu_intel.NATIVE_TAG}-{npu_intel.NATIVE.sha256[:16]}"
    )


def test_the_native_files_are_downloaded_once_into_the_xdg_cache(tmp_path, archive):
    home = npu_intel.native_dir(_cache(tmp_path), fetch=archive.fetch)
    assert home == _home(tmp_path) and home.is_relative_to(tmp_path / "xdg")
    assert {p.name: p.read_bytes() for p in home.iterdir()} == _DLLS
    assert len(archive.fetched) == 1 and not archive.fetched[0].exists()
    # A whole cache is used as it is.
    assert npu_intel.native_dir(_cache(tmp_path), fetch=archive.fetch) == home
    assert len(archive.fetched) == 1
    assert _left(home.parent) == [home.name]


@pytest.mark.parametrize(
    "damage",
    [
        lambda home: (home / "openvino.dll").unlink(),
        lambda home: (home / "openvino.dll").write_bytes(b"OpenVINx"),  # same size, other bytes
        lambda home: (home / "openvino.dll").write_bytes(b"OpenVINO!"),
    ],
)
def test_a_missing_or_changed_native_file_is_downloaded_again(tmp_path, archive, damage):
    home = npu_intel.native_dir(_cache(tmp_path), fetch=archive.fetch)
    damage(home)
    assert npu_intel.native_dir(_cache(tmp_path), fetch=archive.fetch) == home
    assert len(archive.fetched) == 2
    assert {p.name: p.read_bytes() for p in home.iterdir()} == _DLLS


def test_a_download_of_other_bytes_is_refused_and_leaves_nothing(tmp_path, archive):
    archive.data = archive.data[:-1] + bytes([archive.data[-1] ^ 1])
    with pytest.raises(npu_intel.NativeError, match="downloaded as sha256 .*, not the pinned"):
        npu_intel.native_dir(_cache(tmp_path), fetch=archive.fetch)
    assert _left(_home(tmp_path).parent) == []


def test_a_download_of_another_size_is_refused_by_its_size_first(tmp_path, archive):
    whole = len(archive.data)
    archive.data = archive.data[: whole // 2]
    with pytest.raises(npu_intel.NativeError) as caught:
        npu_intel.native_dir(_cache(tmp_path), fetch=archive.fetch)
    assert f"downloaded {whole // 2:,} of {whole:,} bytes" in str(caught.value)
    assert "sha256" not in str(caught.value)
    assert _left(_home(tmp_path).parent) == []


def test_a_download_that_fails_is_a_native_error_and_leaves_no_part_file(tmp_path, archive):
    def fetch(pinned: npu_intel.Pinned, dest: Path) -> None:
        dest.write_bytes(b"half")
        raise ConnectionResetError("reset by peer")

    with pytest.raises(npu_intel.NativeError, match="reset by peer"):
        npu_intel.native_dir(_cache(tmp_path), fetch=fetch)
    assert _left(_home(tmp_path).parent) == []


def test_a_download_the_http_client_gives_up_on_is_a_native_error(tmp_path, archive):
    import http.client

    def fetch(pinned: npu_intel.Pinned, dest: Path) -> None:
        dest.write_bytes(b"half")
        raise http.client.IncompleteRead(b"half", 100)

    with pytest.raises(npu_intel.NativeError, match="could not be downloaded: IncompleteRead"):
        npu_intel.native_dir(_cache(tmp_path), fetch=fetch)
    assert _left(_home(tmp_path).parent) == []


def test_each_download_goes_to_a_part_file_of_its_own(tmp_path, archive):
    """Two runs at once (as two processes would be) must not write one part file."""
    parts: list[Path] = []

    def fetch(pinned: npu_intel.Pinned, dest: Path) -> None:
        parts.append(dest)
        archive.fetch(pinned, dest)

    home = npu_intel.native_dir(_cache(tmp_path), fetch=fetch)
    (home / "openvino.dll").unlink()
    npu_intel.native_dir(_cache(tmp_path), fetch=fetch)
    assert len(parts) == 2 and parts[0] != parts[1]
    assert all(p.parent == home.parent and p.name.endswith(".part") for p in parts)


def test_the_download_holds_a_lock_and_a_run_that_waited_reuses_what_it_found(
    tmp_path, archive, monkeypatch
):
    from litetune import envs

    taken: list[Path] = []
    real = envs._provision_lock

    @contextlib.contextmanager
    def lock(path: Path, timeout: float):
        taken.append(path)
        with real(path, timeout):
            # Another run finished while this one waited for the lock.
            if len(taken) == 1:
                npu_intel.native_dir(_cache(tmp_path / "other"), fetch=archive.fetch)
                other = _home(tmp_path / "other")
                target = _home(tmp_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                other.rename(target)
            yield

    monkeypatch.setattr(envs, "_provision_lock", lock)
    fetched_before = len(archive.fetched)
    home = npu_intel.native_dir(_cache(tmp_path), fetch=archive.fetch)
    assert taken[0] == _home(tmp_path)
    # Only the other run downloaded: this one found its result under the lock.
    assert len(archive.fetched) == fetched_before + 1
    assert {p.name: p.read_bytes() for p in home.iterdir()} == _DLLS


def test_a_lock_another_run_keeps_is_a_native_error(tmp_path, archive, monkeypatch):
    from litetune import envs

    @contextlib.contextmanager
    def lock(path: Path, timeout: float):
        raise RuntimeError(f"waited {timeout}s for another process")
        yield

    monkeypatch.setattr(envs, "_provision_lock", lock)
    with pytest.raises(npu_intel.NativeError, match="held by another run: waited"):
        npu_intel.native_dir(_cache(tmp_path), fetch=archive.fetch)
    assert archive.fetched == []


def test_an_archive_with_a_native_file_below_its_top_level_is_refused(
    tmp_path, archive, monkeypatch
):
    data = _tar({"LiteRtLm.dll": _DLLS["LiteRtLm.dll"], "sub/openvino.dll": _DLLS["openvino.dll"]})
    pinned = _pin(data)
    monkeypatch.setattr(npu_intel, "NATIVE", pinned)
    archive.data, archive.pinned = data, pinned
    with pytest.raises(npu_intel.NativeError, match="sub/openvino.dll below its top level"):
        npu_intel.native_dir(_cache(tmp_path), fetch=archive.fetch)
    assert _left(_home(tmp_path).parent) == []


def test_an_archive_lacking_a_native_file_is_refused(tmp_path, archive, monkeypatch):
    data = _tar({"LiteRtLm.dll": _DLLS["LiteRtLm.dll"]})
    pinned = _pin(data)
    monkeypatch.setattr(npu_intel, "NATIVE", pinned)
    archive.data, archive.pinned = data, pinned
    with pytest.raises(npu_intel.NativeError, match="openvino.dll is missing"):
        npu_intel.native_dir(_cache(tmp_path), fetch=archive.fetch)
    assert _left(_home(tmp_path).parent) == []


def test_the_cache_is_under_home_without_xdg_cache_home():
    assert npu_intel.cache_root({}) == Path.home() / ".cache" / "litetune"
    assert npu_intel.cache_root({"XDG_CACHE_HOME": "/x"}) == Path("/x/litetune")


# -- the runner ------------------------------------------------------------------------


def _vec(data: bytes, kind: int) -> list[float]:
    seed = int(hashlib.sha256(data).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    return [float(x) for x in rng.standard_normal(5)]


def _texts_spec(tmp_path: Path, texts: list[str], **extra: Any) -> Path:
    model = tmp_path / "m.litertlm"
    model.write_bytes(b"model bytes")
    spec = {
        "model": str(model),
        "native": str(tmp_path / "native"),
        "kind": "texts",
        "texts": texts,
        "prefix": "task: x | query: ",
        "backend": "npu",
        "threads": 4,
        "max_input_length": 1024,
        "cache_dir": str(tmp_path / "cache"),
        "out_dir": str(tmp_path / "out"),
        **extra,
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_the_runner_writes_normalised_rows_and_what_it_ran(tmp_path):
    lib = FakeLib(_vec)
    spec = _texts_spec(tmp_path, ["a", "bb", "ccc"])
    assert runner_namespace()["main"](["r", str(spec)], load=lambda _n: lib) == 0
    run = json.loads((tmp_path / "out" / "run.json").read_text())
    assert run["schema"] == device_runner.RUN_SCHEMA
    assert (run["rows"], run["dim"], run["backend"]) == (3, 5, "npu")
    assert run["repeat"]["identical"] is True and len(run["ms"]) == 3
    assert run["model"]["sha256"] == hashlib.sha256(b"model bytes").hexdigest()
    # The texts reach the engine behind the prefix; the NPU gets the dispatch directory.
    assert lib.settings["create"][:3] == [str(tmp_path / "m.litertlm"), "npu", None]
    assert lib.settings["litert_dispatch_lib_dir"] == str(tmp_path / "native")
    assert lib.settings["max_input_length"] == 1024
    data = (tmp_path / "out" / "vectors.bin").read_bytes()
    rows = np.frombuffer(data, dtype="<f4").reshape(3, 5)
    expected = np.array(_vec(b"task: x | query: bb", 0))
    assert np.allclose(rows[1], expected / np.linalg.norm(expected), atol=1e-6)
    assert np.allclose(np.linalg.norm(rows, axis=1), 1.0, atol=1e-6)


def test_the_runner_gives_pictures_as_bytes_and_holds_them_to_their_sha256(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "0.png").write_bytes(b"picture zero")
    (images / "1.png").write_bytes(b"picture one")
    items = [
        {"file": "0.png", "sha256": hashlib.sha256(b"picture zero").hexdigest()},
        {"file": "1.png", "sha256": hashlib.sha256(b"picture one").hexdigest()},
    ]
    lib = FakeLib(_vec)
    spec = _texts_spec(
        tmp_path,
        [],
        kind="images",
        images=items,
        images_dir=str(images),
        vision_tokens=70,
        vision_backend="npu",
    )
    assert runner_namespace()["main"](["r", str(spec)], load=lambda _n: lib) == 0
    assert lib.settings["vision_tokens_per_image"] == 70
    assert lib.settings["vision_litert_dispatch_lib_dir"] == str(tmp_path / "native")
    assert lib.settings["create"][2] == "npu"
    (images / "1.png").write_bytes(b"changed")
    lib = FakeLib(_vec)
    assert runner_namespace()["main"](["r", str(spec)], load=lambda _n: lib) == 3
    run = json.loads((tmp_path / "out" / "run.json").read_text())
    assert "1.png hashes to" in run["error"]
    assert not (tmp_path / "out" / "vectors.bin").exists()


@pytest.mark.parametrize(
    ("lib", "says"),
    [
        (FakeLib(_vec, refuse={3}), "refused input 1"),
        (FakeLib(lambda d, k: [0.0, 0.0]), "zero norm"),
        (FakeLib(lambda d, k: [math.nan, 1.0]), "non-finite"),
        (
            FakeLib(_vec, create_fails=True),
            "embedding_engine_create failed (status 13): the fake builds no engine",
        ),
        (
            FakeLib(lambda d, k: []),
            "the engine refused input 0: embedding_response_get_size gave 0",
        ),
    ],
)
def test_the_runner_refuses_what_the_engine_did_not_give(tmp_path, lib, says):
    spec = _texts_spec(tmp_path, ["a", "b"])
    assert runner_namespace()["main"](["r", str(spec)], load=lambda _n: lib) == 3
    assert says in json.loads((tmp_path / "out" / "run.json").read_text())["error"]
    assert not (tmp_path / "out" / "vectors.bin").exists()


# Every call of the C API 1.x the runner makes that returns a status (c/embedding_engine.h,
# c/engine.h of LiteRT-LM v0.21.0); a texts run on the NPU makes all of these but the thread
# count and the two vision settings.
_STATUS_CALLS = [
    "litert_lm_set_min_log_level",
    "litert_lm_embedding_engine_settings_create",
    "litert_lm_embedding_engine_settings_set_cache_dir",
    "litert_lm_embedding_engine_settings_set_litert_dispatch_lib_dir",
    "litert_lm_embedding_engine_settings_set_max_input_length",
    "litert_lm_embedding_engine_create",
    "litert_lm_embedding_options_create",
    "litert_lm_embedding_options_set_normalize",
    "litert_lm_embedding_options_set_insert_special_tokens",
    "litert_lm_embedding_options_set_input_overflow_strategy",
    "litert_lm_input_data_create",
    "litert_lm_embedding_engine_compute_embedding",
    "litert_lm_embedding_response_get_size",
    "litert_lm_embedding_response_get_values",
]


@pytest.mark.parametrize("call", _STATUS_CALLS)
def test_a_call_that_fails_is_refused_by_its_name_status_and_message(tmp_path, call):
    """C API 1.0.0 returns a status from every call that can fail (c/error_reporter.h); the
    0.18.0 runner read only NULL handles, so a failed setter went unseen."""
    lib = FakeLib(_vec, fail_call=call)
    spec = _texts_spec(tmp_path, ["a", "b"])
    assert runner_namespace()["main"](["r", str(spec)], load=lambda _n: lib) == 3
    error = json.loads((tmp_path / "out" / "run.json").read_text())["error"]
    short = call.removeprefix("litert_lm_").removeprefix("embedding_engine_")
    assert f"{short} failed (status 13): {call} refused by the fake" in error
    assert not (tmp_path / "out" / "vectors.bin").exists()


@pytest.mark.parametrize("call", _STATUS_CALLS)
def test_every_handle_the_runner_was_given_is_deleted(tmp_path, call):
    """Whichever call fails, and when none does, the settings, engine, options, inputs and
    responses it got are deleted again."""
    for lib in (FakeLib(_vec), FakeLib(_vec, fail_call=call)):
        spec = _texts_spec(tmp_path, ["a", "b"])
        runner_namespace()["main"](["r", str(spec)], load=lambda _n, lib=lib: lib)
        assert {k: v for k, v in lib.live.items() if v} == {}, lib.fail_call


def test_a_texts_run_makes_every_status_call_the_table_names(tmp_path):
    lib = FakeLib(_vec)
    spec = _texts_spec(tmp_path, ["a"])
    assert runner_namespace()["main"](["r", str(spec)], load=lambda _n: lib) == 0
    assert set(_STATUS_CALLS) <= set(lib.calls)
    assert set(_STATUS_CALLS) | {
        "litert_lm_embedding_engine_settings_set_num_threads",
        "litert_lm_embedding_engine_settings_set_vision_litert_dispatch_lib_dir",
        "litert_lm_embedding_engine_settings_set_vision_tokens_per_image",
    } == {n for n, (res, _) in runner_namespace()["SIGNATURES"].items() if res is not None} - {
        "litert_lm_get_last_error_message"
    }


@pytest.mark.parametrize(
    ("api", "says"),
    [
        ((2, 0, 0), "the library's C API is 2.0.0, not 1.x"),
        ((0, 2, 0), "the library's C API is 0.2.0, not 1.x"),
    ],
)
def test_a_library_of_another_c_api_major_runs_nothing(tmp_path, api, says):
    lib = FakeLib(_vec, api=api)
    spec = _texts_spec(tmp_path, ["a"])
    assert runner_namespace()["main"](["r", str(spec)], load=lambda _n: lib) == 3
    assert json.loads((tmp_path / "out" / "run.json").read_text())["error"] == says
    assert lib.calls == ["litert_lm_get_api_version"]


def test_the_run_records_the_c_api_version(tmp_path):
    lib = FakeLib(_vec, api=(1, 7, 3))
    spec = _texts_spec(tmp_path, ["a"])
    assert runner_namespace()["main"](["r", str(spec)], load=lambda _n: lib) == 0
    assert json.loads((tmp_path / "out" / "run.json").read_text())["c_api_version"] == "1.7.3"
    assert lib.calls[0] == "litert_lm_get_api_version"


def test_a_library_without_a_version_is_older_than_c_api_1():
    """LiteRT-LM 0.18.0's library exports no litert_lm_get_api_version (c/engine.h: libraries
    older than 1.0.0 do not)."""

    class Old:
        pass

    ns = runner_namespace()
    with pytest.raises(ns["Refused"], match="missing symbol litert_lm_get_api_version"):
        ns["api_version"](Old())


def test_read_output_writes_a_npy_numpy_reads_and_the_engine_scripts_keys(tmp_path):
    lib = FakeLib(_vec)
    spec = _texts_spec(tmp_path, ["a", "b", "c", "d"])
    runner_namespace()["main"](["r", str(spec)], load=lambda _n: lib)
    report, failure = device_runner.read_output(tmp_path / "out", 4, tmp_path / "c.npy")
    assert failure is None
    v = np.load(tmp_path / "c.npy")
    assert v.dtype == np.float32 and v.shape == (4, 5)
    raw = np.frombuffer((tmp_path / "out" / "vectors.bin").read_bytes(), dtype="<f4")
    assert np.array_equal(v.ravel(), raw)
    assert report["rows"] == 4 and report["dim"] == 5 and report["backend"] == "npu"
    assert report["ms_median"] is not None and report["device_run"]["repeat"]["identical"]


def test_read_output_refuses_rows_that_are_not_what_was_asked(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "run.json").write_text(
        json.dumps({"schema": device_runner.RUN_SCHEMA, "rows": 2, "dim": 2})
    )
    (out / "vectors.bin").write_bytes(struct.pack("<4f", 1, 0, 3, 4))
    assert "not L2-normalised" in (device_runner.read_output(out, 2, tmp_path / "x.npy")[1] or "")
    assert "reports 2 rows" in (device_runner.read_output(out, 3, tmp_path / "x.npy")[1] or "")
    (out / "run.json").write_text(json.dumps({"error": "the engine refused input 0"}))
    assert device_runner.read_output(out, 2, tmp_path / "x.npy")[1] == "the engine refused input 0"
    assert not (tmp_path / "x.npy").exists()


# The four dispatch lines of LiteRT e12b78b3 (native-v0.21.0's LiteRT), with their format
# strings' text: dispatch_delegate.cc:132, invocation_context.cc:221, :500 and :661.
_INIT = "INFO: [dispatch_delegate.cc:132] DispatchDelegate::Initialize {}\n"
_CREATED = (
    "INFO: [invocation_context.cc:221] Openvino InvocationContext created, import deferred "
    "('{}')\n"
)
_DEVICE = "INFO: [invocation_context.cc:500] OpenVINO partition '{}' using device: {}\n"
_IMPORTED = "INFO: [invocation_context.cc:661] Openvino InvocationContext import SUCCESS ('{}')\n"


def test_npu_evidence_counts_what_the_dispatch_said():
    log = (
        _INIT.format("encoder_1x128")
        + _CREATED.format("Partition_0")
        + _INIT.format("encoder_1x256")
        + _CREATED.format("Partition_1")
        + _INIT.format("vision_70")
        + _CREATED.format("<unnamed>")
        + _DEVICE.format("Partition_0", "NPU")
        + _IMPORTED.format("Partition_0")
        + _DEVICE.format("(unnamed)", "NPU")
    )
    # vision_70's partition never reported its import: it is not counted as on the NPU, and
    # encoder_1x256 was never run, so never imported.
    assert device_runner.npu_evidence(log) == {
        "intel_npu_contexts": 2,
        "dispatch_signatures": ["encoder_1x128", "encoder_1x256", "vision_70"],
        "created_signatures": ["encoder_1x128", "encoder_1x256", "vision_70"],
        "npu_signatures": ["encoder_1x128"],
        "off_npu": [],
        "shared_partitions": [],
    }
    e = device_runner.npu_evidence(log + _IMPORTED.format("<unnamed>"))
    assert e["npu_signatures"] == ["encoder_1x128", "vision_70"], "(unnamed) is <unnamed>"
    assert device_runner.npu_evidence(None)["intel_npu_contexts"] == 0


def test_an_import_counts_only_after_its_partition_was_put_on_the_npu():
    log = (
        _INIT.format("encoder_1x128")
        + _CREATED.format("Partition_0")
        + _IMPORTED.format("Partition_0")
        + _DEVICE.format("Partition_0", "NPU")
    )
    assert device_runner.npu_evidence(log)["npu_signatures"] == []


def test_a_partition_on_another_device_is_named_and_not_counted():
    log = (
        _INIT.format("encoder_1x128")
        + _CREATED.format("Partition_0")
        + _DEVICE.format("Partition_0", "CPU")
        + _IMPORTED.format("Partition_0")
    )
    e = device_runner.npu_evidence(log)
    assert e["npu_signatures"] == [] and e["intel_npu_contexts"] == 0
    assert e["off_npu"] == [{"partition": "Partition_0", "device": "CPU"}]


def test_a_partition_name_two_signatures_share_counts_for_neither():
    """Which of the two ran cannot be told from the import line."""
    log = (
        _INIT.format("encoder_1x128")
        + _CREATED.format("Partition_0")
        + _INIT.format("vision_70")
        + _CREATED.format("Partition_0")
        + _DEVICE.format("Partition_0", "NPU")
        + _IMPORTED.format("Partition_0")
    )
    e = device_runner.npu_evidence(log)
    assert e["npu_signatures"] == [] and e["shared_partitions"] == ["Partition_0"]
    assert e["created_signatures"] == ["encoder_1x128", "vision_70"]


def test_a_context_counts_for_the_signature_it_follows_only():
    """A context line before any Initialize, or a second one after a signature's first, is
    no signature's."""
    log = (
        _CREATED.format("Partition_9")
        + _INIT.format("encoder_1x128")
        + _CREATED.format("Partition_0")
        + _CREATED.format("Partition_1")
        + _DEVICE.format("Partition_9", "NPU")
        + _IMPORTED.format("Partition_9")
        + _DEVICE.format("Partition_1", "NPU")
        + _IMPORTED.format("Partition_1")
    )
    e = device_runner.npu_evidence(log)
    assert e["created_signatures"] == ["encoder_1x128"] and e["npu_signatures"] == []


def test_the_measured_runtimes_lines_are_no_evidence_on_this_one():
    """native-v0.18.0-h's dispatch lines, which this build does not log (its
    LiteRtDispatch.dll holds neither string)."""
    old = (
        _INIT.format("encoder_1x128")
        + "INFO: [invocation_context.cc:293] Using Intel OpenVINO device: NPU\n"
        + "INFO: [invocation_context.cc:402] Openvino InvocationContext Initialize SUCCESS\n"
    )
    e = device_runner.npu_evidence(old)
    assert e["dispatch_signatures"] == ["encoder_1x128"]
    assert e["created_signatures"] == [] and e["npu_signatures"] == []
    assert e["intel_npu_contexts"] == 0


def test_the_runner_lists_archive_named_libraries_wherever_they_were_loaded(tmp_path):
    ns = runner_namespace()
    native = str(tmp_path / "native")
    watched = {"dxil.dll"}
    assert ns["watched_library"](str(tmp_path / "native" / "x.dll"), native, watched)
    assert ns["watched_library"]("/sys/DXIL.dll", native, watched)
    assert ns["watched_library"]("/sys/openvino_x.dll", native, watched)
    assert not ns["watched_library"]("/sys/kernel32.dll", native, watched)


# -- the libraries a run loaded --------------------------------------------------------------


def _lib(directory: str, name: str, sha: str | None = None) -> dict[str, Any]:
    return {"path": f"{directory}\\{name}", "sha256": sha or pinned_sha256(name)}


def test_library_problem_compares_windows_paths_without_case():
    native = "C:\\w\\run\\native"
    libs = [
        {"path": f"c:\\W\\run\\NATIVE\\{n}", "sha256": pinned_sha256(n)}
        for n in ("LiteRtLm.dll", "LITERTDISPATCH.dll", "openvino.dll")
    ]
    assert npu_intel.library_problem(libs, native) is None
    assert npu_intel.library_problem(None, native) is not None


@pytest.mark.parametrize("name", ["tbb12.dll", "LiteRt.dll", "StreamProxy.dll"])
def test_any_library_of_the_archive_loaded_from_elsewhere_fails(name):
    native = "C:\\w\\native"
    libs = [_lib(native, n) for n in npu_intel.NATIVE_LIBRARIES]
    libs.append(_lib("C:\\Windows\\System32", name))
    assert name in (npu_intel.library_problem(libs, native) or "")


def test_a_copy_from_the_archive_and_one_from_elsewhere_still_fails():
    native = "C:\\w\\native"
    libs = [_lib(native, n) for n in npu_intel.NATIVE_LIBRARIES]
    libs.append(_lib("C:\\other", "openvino.dll"))
    assert "C:\\other\\openvino.dll" in (npu_intel.library_problem(libs, native) or "")


@pytest.mark.parametrize("name", ["openvino.dll", "tbb12.dll"])
def test_a_library_of_the_archive_with_other_bytes_fails(name):
    native = "C:\\w\\native"
    libs = [_lib(native, n) for n in npu_intel.NATIVE_LIBRARIES if n != name]
    libs.append(_lib(native, name, sha="ab" * 32))
    problem = npu_intel.library_problem(libs, native) or ""
    assert "not the pinned archive's bytes" in problem and name in problem


def test_a_library_whose_bytes_could_not_be_read_fails():
    native = "C:\\w\\native"
    libs = [_lib(native, n) for n in npu_intel.NATIVE_LIBRARIES]
    libs.append({"path": f"{native}\\tbb12.dll", "error": "access denied"})
    assert "access denied" in (npu_intel.library_problem(libs, native) or "")


# The file list of the pinned native archive (`npu_intel.NATIVE`, sha256 9c43703f...), read
# with `tar tzvf` on 2026-12-22: every file at the top level, name and size.
NATIVE_ARCHIVE_FILES = {
    "dxil.dll": 1503304,
    "LiteRtWebGpuAccelerator.dll": 8193536,
    "webgpu_dawn.dll": 13160448,
    "StreamProxy.dll": 149504,
    "openvino.dll": 16975624,
    "dxcompiler.dll": 17951808,
    "openvino_intel_npu_compiler.dll": 100582664,
    "LiteRt.dll": 7513088,
    "libLiteRtWebGpuAccelerator.dll": 8193536,
    "tbbbind_2_5.dll": 209160,
    "LiteRtLm.dll": 19433984,
    "LiteRtDispatch.dll": 367104,
    "openvino_tensorflow_lite_frontend.dll": 1266440,
    "tbb12.dll": 337160,
    "tbbmalloc.dll": 119056,
    "libLiteRt.dll": 7513088,
    "openvino_intel_npu_vm_runtime.dll": 561928,
    "openvino_intel_npu_plugin.dll": 8748304,
    "openvino_intel_npu_compiler_loader.dll": 576784,
    "tbbmalloc_proxy.dll": 41744,
}


def test_the_runner_and_the_library_check_fit_the_pinned_archive():
    """The runner loads `<native>/LiteRtLm.dll` and gives `<native>` as the dispatch
    directory; the check wants `NATIVE_LIBRARIES` there. All of them are top-level files of
    the archive as pinned."""
    assert npu_intel.NATIVE.sha256.startswith("9c43703f")
    sizes = {n: size for n, (size, _) in npu_intel.NATIVE_FILES.items()}
    assert sizes == NATIVE_ARCHIVE_FILES
    assert all(len(sha) == 64 for _, sha in npu_intel.NATIVE_FILES.values())
    names = {n.lower() for n in NATIVE_ARCHIVE_FILES}
    assert set(npu_intel.NATIVE_LIBRARIES) <= names
    assert all("/" not in n for n in NATIVE_ARCHIVE_FILES)
    assert 'os.path.join(native, "LiteRtLm.dll")' in device_runner.RUNNER_SCRIPT
    native = "C:\\w\\native"
    libs = [_lib(native, n) for n in NATIVE_ARCHIVE_FILES]
    assert npu_intel.library_problem(libs, native) is None


# -- a whole run here, over FakeRunner -------------------------------------------------------


@dataclass
class Run:
    result: npu_intel.DeviceRun
    work: Path
    native_calls: int

    def failure(self, side: str = "candidate") -> str:
        return self.result.sides[side].failure or ""

    def spec(self, side: str = "candidate") -> dict[str, Any]:
        return json.loads((self.work / "npu" / f"spec-{side}.json").read_text(encoding="utf-8"))


def _texts_common(tmp_path: Path, texts: list[str]) -> dict[str, Any]:
    path = tmp_path / "texts.json"
    path.write_text(json.dumps(texts), encoding="utf-8")
    return {"texts": str(path), "prefix": "p: ", "threads": 4}


def _model(tmp_path: Path, name: str = "model", data: bytes = b"our PTL file") -> Path:
    path = tmp_path / f"{name}.litertlm"
    path.write_bytes(data)
    return path


def _run_sides(
    tmp_path: Path,
    runner: FakeRunner,
    *,
    sides: list[tuple[str, Path]] | None = None,
    common: dict[str, Any] | None = None,
    probe: Callable[[], NpuFacts] | None = None,
    native: Callable[[], Path] | None = None,
    system: str = "win32",
    machine: str = "AMD64",
) -> Run:
    work = tmp_path / "work"
    work.mkdir()
    home = tmp_path / "native"
    home.mkdir(exist_ok=True)
    calls = {"n": 0}

    def native_home() -> Path:
        calls["n"] += 1
        return home

    result = npu_intel.run_sides(
        sides if sides is not None else [("candidate", _model(tmp_path))],
        common if common is not None else _texts_common(tmp_path, ["one", "two", "three"]),
        work,
        "PTL",
        60,
        run=runner,
        start=runner.start,
        probe=probe,
        native=native or native_home,
        system=system,
        machine=machine,
    )
    return Run(result, work, calls["n"])


def test_a_run_writes_each_sides_vectors_and_what_ran_where(tmp_path):
    runner = FakeRunner(lambda: FakeLib(_vec))
    base = _model(tmp_path, "google", b"Google's PTL file")
    run = _run_sides(tmp_path, runner, sides=[("candidate", _model(tmp_path)), ("base", base)])
    assert run.result.failure is None
    assert run.failure("candidate") == "" and run.failure("base") == ""
    assert runner.ran == ["candidate", "base"]
    a, b = np.load(run.work / "candidate.npy"), np.load(run.work / "base.npy")
    assert a.shape == b.shape == (3, 5)
    # The NPU was read through PowerShell, with the same `run`.
    assert runner.calls[0][0][0] == "powershell"
    assert run.result.device["machine"] == PTL_FACTS.as_dict()
    models = run.result.device["models"]
    assert models["candidate"]["sha256"] == hashlib.sha256(b"our PTL file").hexdigest()
    assert models["base"] == {
        "source": str(base),
        "bytes": len(b"Google's PTL file"),
        "sha256": hashlib.sha256(b"Google's PTL file").hexdigest(),
    }
    assert run.result.device["native"]["dir"] == str(tmp_path / "native")
    report = run.result.sides["candidate"].report
    assert report["device"]["npu"]["intel_npu_contexts"] == 1
    assert report["device"]["npu"]["dispatch_signatures"] == sorted(NPU_SIGNATURES)
    assert report["device"]["npu"]["created_signatures"] == sorted(NPU_SIGNATURES)


def test_the_runner_is_started_with_this_python_isolated_and_a_temp_of_its_own(tmp_path):
    runner = FakeRunner(lambda: FakeLib(_vec))
    run = _run_sides(tmp_path, runner)
    argv, kwargs = runner.calls[-1]
    stage = run.work / "npu"
    assert argv == [
        sys.executable,
        "-I",
        str(stage / "runner.py"),
        str(stage / "spec-candidate.json"),
    ]
    assert (stage / "runner.py").read_text(encoding="utf-8") == device_runner.RUNNER_SCRIPT
    assert kwargs["variables"] == {
        "TEMP": str(stage / "tmp-candidate"),
        "TMP": str(stage / "tmp-candidate"),
    }
    assert (stage / "tmp-candidate").is_dir()
    assert kwargs["timeout"] == 60
    assert (stage / "out-candidate" / "runtime.log").read_text() == npu_log({"kind": "texts"})
    spec = run.spec()
    assert spec["native"] == str(tmp_path / "native")
    assert spec["native_files"] == sorted(npu_intel.NATIVE_FILES)
    assert spec["model"] == str(tmp_path / "model.litertlm")
    assert (spec["kind"], spec["prefix"], spec["texts"]) == (
        "texts",
        "p: ",
        ["one", "two", "three"],
    )


def test_a_failed_candidate_stops_the_base_and_says_what_the_runtime_said(tmp_path):
    runner = FakeRunner(
        lambda: FakeLib(_vec, create_fails=True),
        runtime_log={"candidate": "Encountered unresolved custom op: DISPATCH_OP"},
    )
    base = _model(tmp_path, "google", b"G")
    run = _run_sides(tmp_path, runner, sides=[("candidate", _model(tmp_path)), ("base", base)])
    assert runner.ran == ["candidate"] and "base" not in run.result.sides
    failure = run.failure()
    assert "embedding_engine_create failed (status 13)" in failure
    assert "unresolved custom op" in failure
    assert not (run.work / "candidate.npy").exists()


def test_a_failed_base_is_the_bases_failure_alone(tmp_path):
    libs = iter([FakeLib(_vec), FakeLib(_vec, create_fails=True)])
    runner = FakeRunner(lambda: next(libs))
    base = _model(tmp_path, "google", b"G")
    run = _run_sides(tmp_path, runner, sides=[("candidate", _model(tmp_path)), ("base", base)])
    assert run.failure("candidate") == "" and "engine_create" in run.failure("base")


def test_a_runner_that_crashes_is_a_failure_with_its_exit_and_what_it_printed(tmp_path):
    runner = FakeRunner(
        lambda: FakeLib(_vec),
        crash={"candidate": -1073741819},
        printed={"candidate": "access violation"},
    )
    failure = _run_sides(tmp_path, runner).failure()
    assert "wrote no run.json" in failure and "(exit -1073741819)" in failure
    assert "access violation" in failure


def test_a_runner_that_exits_nonzero_after_whole_output_is_a_failure(tmp_path):
    runner = FakeRunner(lambda: FakeLib(_vec), exit_code={"candidate": 5})
    failure = _run_sides(tmp_path, runner).failure()
    assert failure.startswith("the runner exited 5")


@pytest.mark.parametrize(
    ("raised", "says"),
    [
        (subprocess.TimeoutExpired("python", 60), "the runner did not finish within 60s"),
        (PermissionError("access is denied"), "the runner could not be started: access is denied"),
    ],
)
def test_a_runner_that_times_out_or_cannot_start_is_a_failure_naming_why(tmp_path, raised, says):
    runner = FakeRunner(lambda: FakeLib(_vec), raises={"candidate": raised})
    base = _model(tmp_path, "google", b"G")
    run = _run_sides(tmp_path, runner, sides=[("candidate", _model(tmp_path)), ("base", base)])
    assert says in run.failure() and runner.ran == ["candidate"]


def test_a_model_read_as_other_bytes_fails(tmp_path):
    runner = FakeRunner(lambda: FakeLib(_vec), model_bytes={"candidate": b"other bytes"})
    failure = _run_sides(tmp_path, runner).failure()
    other = hashlib.sha256(b"other bytes").hexdigest()
    assert f"the runner read a model of sha256 {other}, not the" in failure


def test_a_run_the_runtime_log_does_not_place_on_the_npu_fails(tmp_path):
    runner = FakeRunner(
        lambda: FakeLib(_vec), runtime_log={"candidate": "INFO: XNNPACK CPU accelerator.\n"}
    )
    assert "not shown to come from the NPU" in _run_sides(tmp_path, runner).failure()


def test_a_run_missing_one_signature_on_the_npu_fails(tmp_path):
    log = npu_log({"kind": "texts"}, skip=("encoder_1x512",))
    runner = FakeRunner(lambda: FakeLib(_vec), runtime_log={"candidate": log})
    assert "dispatch of ['encoder_1x512']" in _run_sides(tmp_path, runner).failure()


def test_a_run_whose_signatures_were_all_delegated_and_one_imported_passes(tmp_path):
    """The dispatch imports a signature on its first run only (LiteRT e12b78b3,
    invocation_context.cc `AttachInput`): short texts use encoder_1x128 alone."""
    runner = FakeRunner(lambda: FakeLib(_vec))
    run = _run_sides(tmp_path, runner)
    assert run.failure() == ""
    npu = run.result.sides["candidate"].report["device"]["npu"]
    assert npu["created_signatures"] == sorted(NPU_SIGNATURES)
    assert npu["npu_signatures"] == ["encoder_1x128"]


def test_a_run_with_no_import_on_the_npu_fails(tmp_path):
    log = npu_log({"kind": "texts"}, used=())
    runner = FakeRunner(lambda: FakeLib(_vec), runtime_log={"candidate": log})
    failure = _run_sides(tmp_path, runner).failure()
    assert "shows no NPU import of any signature" in failure
    assert "not shown to come from the NPU" in failure


def test_a_partition_imported_on_another_device_fails(tmp_path):
    log = npu_log({"kind": "texts"}, device="CPU")
    runner = FakeRunner(lambda: FakeLib(_vec), runtime_log={"candidate": log})
    assert "imported Partition_0 on CPU, not on the Intel NPU" in (
        _run_sides(tmp_path, runner).failure()
    )


def test_one_partition_off_the_npu_fails_beside_one_on_it(tmp_path):
    log = (
        npu_log({"kind": "texts"})
        + _DEVICE.format("Partition_1", "GPU")
        + _IMPORTED.format("Partition_1")
    )
    runner = FakeRunner(lambda: FakeLib(_vec), runtime_log={"candidate": log})
    assert "imported Partition_1 on GPU" in _run_sides(tmp_path, runner).failure()


def test_an_import_without_its_success_is_not_on_the_npu(tmp_path):
    log = "".join(
        line + "\n"
        for line in npu_log({"kind": "texts"}).splitlines()
        if "import SUCCESS" not in line
    )
    runner = FakeRunner(lambda: FakeLib(_vec), runtime_log={"candidate": log})
    assert "shows no NPU import" in _run_sides(tmp_path, runner).failure()


def test_a_picture_run_needs_its_vision_signature_imported_on_the_npu(tmp_path):
    images = tmp_path / "pictures"
    images.mkdir()
    (images / "a.png").write_bytes(b"A")
    digest = hashlib.sha256(b"A").hexdigest()
    paths = tmp_path / "paths.json"
    paths.write_text(json.dumps([str(images / "a.png")]))
    common = {"images": str(paths), "image_sha256": [digest], "vision_tokens": 70}
    log = npu_log({"kind": "images", "vision_tokens": 70}, used=("encoder_1x128",))
    runner = FakeRunner(lambda: FakeLib(_vec), runtime_log={"candidate": log})
    failure = _run_sides(tmp_path, runner, common=common).failure()
    assert "shows no NPU import of ['vision_70']" in failure
    (tmp_path / "again").mkdir()
    run = _run_sides(tmp_path / "again", FakeRunner(lambda: FakeLib(_vec)), common=common)
    assert run.failure() == ""
    assert run.result.sides["candidate"].report["device"]["npu"]["npu_signatures"] == [
        "encoder_1x128",
        "vision_70",
    ]


def test_a_shared_partition_name_is_said_when_nothing_else_was_imported(tmp_path):
    log = npu_log({"kind": "texts"}).replace("('Partition_1')", "('Partition_0')")
    runner = FakeRunner(lambda: FakeLib(_vec), runtime_log={"candidate": log})
    failure = _run_sides(tmp_path, runner).failure()
    assert "partitions ['Partition_0'] were created for more than one signature" in failure


@pytest.mark.parametrize(
    ("libraries", "sha", "says"),
    [
        (
            [("NATIVE", "LiteRtLm.dll"), ("NATIVE", "openvino.dll")],
            {},
            "did not list litertdispatch.dll",
        ),
        (
            [
                ("NATIVE", "LiteRtLm.dll"),
                ("NATIVE", "LiteRtDispatch.dll"),
                ("C:/other", "openvino.dll"),
            ],
            {},
            "from outside the pinned native archive",
        ),
        (
            [
                ("NATIVE", "LiteRtLm.dll"),
                ("NATIVE", "LiteRtDispatch.dll"),
                ("NATIVE", "openvino.dll"),
                ("C:/Program Files/OV", "openvino_intel_npu_plugin.dll"),
            ],
            {},
            "openvino_intel_npu_plugin.dll",
        ),
        (
            [
                ("NATIVE", "LiteRtLm.dll"),
                ("NATIVE", "LiteRtDispatch.dll"),
                ("NATIVE", "openvino.dll"),
            ],
            {"openvino.dll": "cd" * 32},
            "not the pinned archive's bytes",
        ),
    ],
)
def test_the_run_must_load_the_pinned_archives_libraries_from_the_cache(
    tmp_path, libraries, sha, says
):
    native = str(tmp_path / "native")
    runner = FakeRunner(
        lambda: FakeLib(_vec),
        libraries={"candidate": [(native if d == "NATIVE" else d, n) for d, n in libraries]},
        library_sha256=sha,
    )
    assert says in _run_sides(tmp_path, runner).failure()


def test_pictures_are_staged_by_row_with_their_sha256(tmp_path):
    pics = []
    for i, data in enumerate((b"p0", b"p1", b"p0")):  # the same picture twice is two rows
        p = tmp_path / f"pic{i}.JPG"
        p.write_bytes(data)
        pics.append(str(p))
    listing = tmp_path / "images.json"
    listing.write_text(json.dumps(pics))
    common = {
        "images": str(listing),
        "image_sha256": [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in pics],
        "vision_tokens": 70,
    }
    run = _run_sides(tmp_path, FakeRunner(lambda: FakeLib(_vec)), common=common)
    assert run.result.failure is None and run.failure() == ""
    v = np.load(run.work / "candidate.npy")
    assert np.array_equal(v[0], v[2]) and not np.array_equal(v[0], v[1])
    spec = run.spec()
    assert [i["file"] for i in spec["images"]] == ["0.jpg", "1.jpg", "2.jpg"]
    assert (Path(spec["images_dir"]) / "1.jpg").read_bytes() == b"p1"
    assert spec["vision_tokens"] == 70 and spec["vision_backend"] == "npu"
    assert run.result.device["expected_signatures"][-1] == "vision_70"


def test_a_picture_run_needs_the_vision_signature_at_its_budget(tmp_path):
    pic = tmp_path / "p.png"
    pic.write_bytes(b"p0")
    listing = tmp_path / "images.json"
    listing.write_text(json.dumps([str(pic)]))
    common = {
        "images": str(listing),
        "image_sha256": [hashlib.sha256(b"p0").hexdigest()],
        "vision_tokens": 140,
    }
    # The text encoders on the NPU, the vision encoder not: refused.
    runner = FakeRunner(
        lambda: FakeLib(_vec), runtime_log={"candidate": npu_log({"kind": "texts"})}
    )
    run = _run_sides(tmp_path, runner, common=common)
    assert "dispatch of ['vision_140']" in run.failure()
    assert run.result.device["expected_signatures"][-1] == "vision_140"


@pytest.mark.parametrize(("system", "machine"), [("darwin", "arm64"), ("win32", "ARM64")])
def test_a_machine_that_is_not_windows_x86_64_is_refused_before_anything_runs(
    tmp_path, system, machine
):
    runner = FakeRunner(lambda: FakeLib(_vec))
    run = _run_sides(tmp_path, runner, system=system, machine=machine)
    assert "run litetune there" in (run.result.failure or "")
    assert runner.calls == [] and run.native_calls == 0 and not (run.work / "npu").exists()


@pytest.mark.parametrize(
    ("facts", "says"),
    [
        (LNL_FACTS, "compiled for PTL, and this machine's NPU is LNL"),
        (NpuFacts((), ()), "no Intel NPU litetune knows"),
    ],
)
def test_a_machine_with_another_or_no_npu_is_refused_before_anything_runs(tmp_path, facts, says):
    runner = FakeRunner(lambda: FakeLib(_vec), facts=facts)
    run = _run_sides(tmp_path, runner)
    assert says in (run.result.failure or "")
    assert runner.ran == [] and run.native_calls == 0 and not (run.work / "npu").exists()
    assert run.result.device["machine"] == facts.as_dict()


def test_an_npu_that_cannot_be_read_is_a_failure_before_anything_runs(tmp_path):
    def probe() -> NpuFacts:
        raise npu_intel.NpuProbeError("PowerShell exited 1 listing them: denied")

    runner = FakeRunner(lambda: FakeLib(_vec))
    run = _run_sides(tmp_path, runner, probe=probe)
    assert "this machine's NPU could not be read: PowerShell exited 1" in (run.result.failure or "")
    assert runner.calls == [] and run.native_calls == 0


def test_native_libraries_that_cannot_be_had_are_a_failure_before_anything_runs(tmp_path):
    def native() -> Path:
        raise npu_intel.NativeError("https://n/native.tar.gz downloaded as sha256 00")

    runner = FakeRunner(lambda: FakeLib(_vec))
    run = _run_sides(tmp_path, runner, native=native)
    assert "the pinned native libraries could not be had" in (run.result.failure or "")
    assert runner.ran == [] and not (run.work / "npu").exists()


# -- the compile checks -----------------------------------------------------------------


def _stamp(maker: str, model: str) -> str:
    return (maker.encode().ljust(125, b"\0") + model.encode().ljust(125, b"\0")).hex()


_IO = {"inputs": [["x", [1, 128, 768], 0]], "outputs": [["y", [1, 768], 0]]}


def _compiled(**change: Any) -> dict[str, Any]:
    got = {
        "ops": {"encoder_1x128": {"DISPATCH_OP": 1}, "encoder_1x256": {"DISPATCH_OP": 1}},
        "io": {"encoder_1x128": _IO, "encoder_1x256": _IO},
        "stamp_hex": _stamp("IntelOpenVINO", "PTL"),
        "dispatch": [{"name": "Partition_0"}, {"name": "Partition_1"}],
    }
    return got | change


_CUT = {
    "signatures": ["encoder_1x128", "encoder_1x256"],
    "io": {"encoder_1x128": _IO, "encoder_1x256": _IO},
}


def test_a_whole_compile_for_the_soc_passes():
    facts = npu_intel.check_compiled("text_encoder", _compiled(), _CUT, "PTL")
    assert facts["stamp"] == ["IntelOpenVINO", "PTL"]
    assert facts["dispatch_functions"] == ["Partition_0", "Partition_1"]


@pytest.mark.parametrize(
    ("change", "cause"),
    [
        (
            {"ops": {"encoder_1x128": {"DISPATCH_OP": 2}, "encoder_1x256": {"DISPATCH_OP": 1}}},
            "partitioned",
        ),
        ({"ops": {"encoder_1x128": {"DISPATCH_OP": 1}}}, "partitioned"),
        ({"stamp_hex": _stamp("IntelOpenVINO", "LNL")}, "stamp"),
        ({"stamp_hex": _stamp("Qualcomm", "PTL")}, "stamp"),
        ({"stamp_hex": "00" * 10}, "stamp"),
        (
            {"io": {"encoder_1x128": _IO, "encoder_1x256": {"inputs": [], "outputs": []}}},
            "signature",
        ),
    ],
)
def test_a_compile_that_is_not_whole_or_not_for_the_soc_is_refused(change, cause):
    with pytest.raises(EmbeddingNpuError) as caught:
        npu_intel.check_compiled("text_encoder", _compiled(**change), _CUT, "PTL")
    assert caught.value.cause == cause


def test_partition_summary_keeps_the_signatures_subgraphs_and_counts_the_rest():
    stats = [[0, 10, 10, 1], [1, 12, 12, 1], [2, 3, 3, 1], "junk"]
    assert npu_intel.partition_summary(stats, 2) == {
        "signature_subgraphs": [[0, 10, 10, 1], [1, 12, 12, 1]],
        "other_subgraphs": 1,
        "every_subgraph_whole": True,
    }
    assert not npu_intel.partition_summary([[0, 9, 10, 1]], 1)["every_subgraph_whole"]
    assert not npu_intel.partition_summary([[0, 10, 10, 2]], 1)["every_subgraph_whole"]
    assert npu_intel.partition_summary(None, 4) == {
        "signature_subgraphs": [],
        "other_subgraphs": 0,
        "every_subgraph_whole": False,
    }


def test_the_npu_result_of_an_intel_compile_reads_as_intel():
    result = NpuResult(
        "PTL",
        Path("m.litertlm"),
        1,
        "aa",
        143.6,
        2,
        "bb",
        {
            "vendor": "Intel",
            "signatures": {},
            "ops_per_signature": {},
            "partitions": [],
            "stamp": ["IntelOpenVINO", "PTL"],
            "compiler": {"ai-edge-litert": "2.3.0"},
            "rms_norm": {"rewritten": 776},
        },
    )
    out = result.as_dict()
    assert out["vendor"] == "Intel" and "qnn_context" not in out
    assert out["device_run"] == npu_intel.DEVICE_RUNS["PTL"]


def test_the_pins_are_what_the_measurements_ran():
    """The compile options and the Google files are the measured ones; the native archive is
    native-v0.21.0's, not the measured native-v0.18.0-h (sha256 9b550ad4...)."""
    assert npu_intel.NATIVE_TAG == "native-v0.21.0"
    assert npu_intel.NATIVE == npu_intel.Pinned(
        "https://github.com/DenisovAV/flutter_edge_ai/releases/download/native-v0.21.0/"
        "litertlm-windows_x86_64.tar.gz",
        "9c43703f0a2c6d85717c70488ba69917aa1c11eacea476fb438d779554e0e30b",
        82_418_765,
    )
    assert npu_intel.COMPILE_OPTIONS == {
        "intel_openvino_enable_weight_sharing": True,
        "intel_openvino_configs_map": "NPUW_ONLINE_PIPELINE=NONE",
    }
    assert npu_intel.RMS_NORM_SCALE == 1 / 16
    assert npu_intel.VISION_SIGNATURES[0] == "vision_140"
    assert npu_intel.GOOGLE_INTEL_FILES[("text", "PTL")].sha256.startswith("048e219d")
    assert npu_intel.GOOGLE_INTEL_FILES[("image", "PTL")].sha256.startswith("7f4c104b")


def test_the_compile_environment_is_the_pinned_one_whole():
    assert envs.NPU_INTEL.requirements == (
        "ai-edge-litert==2.5.0",
        "ai-edge-litert-sdk-intel==2.5.0",
        "openvino==2026.5.0",
        "openvino-telemetry==2026.5.1",
        "flatbuffers==26.12.11",
        "numpy==2.5.5",
        "ml-dtypes==0.7.0",
        "protobuf==7.37.1",
        "backports-strenum==1.2.8",
        "tqdm==4.70.2",
        "colorama==0.4.6",
        "typing-extensions==4.16.0",
    )
    assert envs.NPU_INTEL.install_as == (
        (
            "ai-edge-litert-sdk-intel==2.5.0",
            "ai-edge-litert-sdk-intel @ https://files.pythonhosted.org/packages/87/59/"
            "7dd2016505972c024258cecb5fcffa4e54085bd389092005c681715f0dcf/"
            "ai_edge_litert_sdk_intel-2.5.0.tar.gz"
            "#sha256=c241df9ebe1079426ea00d8b2c6d12d6cb0f93493e5b6382c552af5237b89d30",
        ),
    )


def test_the_sdk_install_clears_every_variable_its_setup_reads():
    """ai-edge-litert-sdk-intel 2.5.0's setup.py: SKIP_SDK_DOWNLOAD skips OpenVINO,
    LITERT_OV_OS_ID picks another archive, LITERT_PREBUILTS_URL takes an unchecked plugin
    archive and LITERT_PREBUILTS_OPTIONAL lets the plugin download fail."""
    assert dict(envs.NPU_INTEL.provision_variables) == {
        "SKIP_SDK_DOWNLOAD": "",
        "LITERT_OV_OS_ID": "",
        "LITERT_PREBUILTS_URL": "",
        "LITERT_PREBUILTS_OPTIONAL": "",
    }
    assert "--no-cache-dir" in envs.NPU_INTEL.pip_options


def test_the_sdk_install_must_leave_the_compiler_dlls_the_plugin_and_the_dispatch():
    """From 2.5.0 the plugin and the dispatch library come with the SDK, not the wheel."""
    data = "Lib/site-packages/ai_edge_litert_sdk_intel/data"
    vendor = "Lib/site-packages/ai_edge_litert_sdk_intel/vendors/intel_openvino"
    assert envs.NPU_INTEL.installed_files == (
        f"{data}/openvino_intel_npu_compiler.dll",
        f"{data}/openvino_intel_npu_compiler_loader.dll",
        f"{vendor}/compiler/LiteRtCompilerPlugin_IntelOpenvino.dll",
        f"{vendor}/dispatch/LiteRtDispatch_IntelOpenvino.dll",
    )
    assert {name.rsplit("/", 1)[1] for name in envs.NPU_INTEL.installed_files[:2]} == set(
        npu_intel.NPU_COMPILER_DLLS
    )


def test_the_installed_files_must_be_there_and_not_empty(tmp_path, monkeypatch):
    env = envs.NPU_INTEL
    monkeypatch.setattr(type(env), "path", property(lambda self: tmp_path))
    assert env.missing_installed_files() == list(env.installed_files)
    for name in env.installed_files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    assert env.missing_installed_files() == list(env.installed_files)
    for name in env.installed_files:
        (tmp_path / name).write_bytes(b"MZ")
    assert env.missing_installed_files() == []


def test_the_compile_dlls_are_the_runtimes():
    """The SDK's OpenVINO 2026.5.0.23836 compiler DLLs are the bytes of the same files in the
    native archive the compiled file runs on."""
    for name, sha in npu_intel.NPU_COMPILER_DLLS.items():
        assert npu_intel.NATIVE_FILES[name][1] == sha


def test_the_compile_versions_are_the_compile_environments_pins():
    assert npu_intel.COMPILE_VERSIONS == {
        r.split("==")[0]: r.split("==")[1] for r in envs.NPU_INTEL.requirements
    }
    assert npu_intel.COMPILE_VERSIONS["openvino"] == "2026.5.0"
    assert npu_intel.COMPILE_VERSIONS["numpy"] == "2.5.5"
    assert npu_intel.COMPILE_VERSIONS["ai-edge-litert-sdk-intel"] == "2.5.0"
    assert npu_intel.NPU_COMPILER_DLLS == {
        "openvino_intel_npu_compiler.dll": (
            "37c07a47e877c74fdf6b6f173e989fefb6b49b0bd1ca66eaacd2efad17041268"
        ),
        "openvino_intel_npu_compiler_loader.dll": (
            "854df3d1ba8fcf1bd5d2f04298b93f8ef6d62545d127c3eab49e7451d2c7aa59"
        ),
    }


# -- the compile script, with stand-ins for what it imports -----------------------------


@pytest.fixture
def compile_ns(monkeypatch):
    import types

    calls: dict[str, Any] = {"raise": None}

    def aot(model, **kwargs):
        if calls["raise"] is not None:
            raise calls["raise"]
        raise AssertionError("not reached in these tests")

    mods = {
        "ai_edge_litert": types.ModuleType("ai_edge_litert"),
        "ai_edge_litert.schema_py_generated": types.ModuleType("s"),
        "ai_edge_litert.aot": types.ModuleType("aot"),
        "ai_edge_litert.aot.aot_compile": types.SimpleNamespace(aot_compile=aot),
        "ai_edge_litert.aot.vendors": types.ModuleType("v"),
        "ai_edge_litert.aot.vendors.intel_openvino": types.ModuleType("io"),
        "ai_edge_litert.aot.vendors.intel_openvino.target": types.SimpleNamespace(
            Target=lambda x: x, SocModel=lambda x: x
        ),
        "flatbuffers": types.ModuleType("flatbuffers"),
        "flatbuffers.flexbuffers": types.ModuleType("flexbuffers"),
    }
    mods["ai_edge_litert.aot"].aot_compile = mods["ai_edge_litert.aot.aot_compile"]
    mods["ai_edge_litert.aot.vendors.intel_openvino"].target = mods[
        "ai_edge_litert.aot.vendors.intel_openvino.target"
    ]
    mods["flatbuffers"].flexbuffers = mods["flatbuffers.flexbuffers"]
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    ns: dict[str, Any] = {"__name__": "compile"}
    exec(compile(npu_intel._COMPILE_SCRIPT, "compile.py", "exec"), ns)
    ns["_calls"] = calls
    return ns


def test_aot_compiles_own_refusal_is_the_compilers(compile_ns, tmp_path):
    compile_ns["load_vendor"]()
    compile_ns["_calls"]["raise"] = RuntimeError("apply_plugin_main exited 1")
    got = compile_ns["compile_part"](
        {"model": "m.tflite", "out_dir": str(tmp_path / "o")}, "PTL", {}
    )
    assert "aot_compile raised RuntimeError" in got["error"]


def test_the_pins_are_checked_before_anything_compiles(compile_ns, monkeypatch, tmp_path):
    import importlib.metadata
    import types

    data = tmp_path / "data"
    data.mkdir()
    (data / "a.dll").write_bytes(b"dll")
    sdk = types.SimpleNamespace(get_sdk_path=lambda: data)
    monkeypatch.setitem(sys.modules, "ai_edge_litert_sdk_intel", sdk)
    # openvino/libs, where the SDK's import copies the DLLs and the NPU plugin loads them.
    libs = tmp_path / "site" / "openvino" / "libs"
    libs.mkdir(parents=True)
    (libs / "a.dll").write_bytes(b"dll")
    openvino = types.SimpleNamespace(__file__=str(libs.parent / "__init__.py"))
    monkeypatch.setitem(sys.modules, "openvino", openvino)
    versions = {"numpy": "2.5.4", "openvino": "2026.3.0"}
    monkeypatch.setattr(importlib.metadata, "version", lambda d: versions[d])
    pins = {
        "versions": {"numpy": "2.5.4", "openvino": "2026.3.1"},
        "dlls": {"a.dll": hashlib.sha256(b"other").hexdigest()},
    }
    answer = compile_ns["main"](
        {"pins": pins, "parts": [{"name": "x"}], "soc": "PTL", "options": {}}
    )
    assert answer["ok"] is False and answer["cause"] == "run"
    assert "openvino 2026.3.0, not 2026.3.1" in answer["reason"]
    assert "a.dll sha256" in answer["reason"]
    pins["versions"]["openvino"] = "2026.3.0"
    pins["dlls"]["a.dll"] = hashlib.sha256(b"dll").hexdigest()
    problem, found = compile_ns["pins_problem"](pins)
    assert problem is None
    assert found["openvino_libs_dlls"]["a.dll"]["path"] == str(libs / "a.dll")
    # The copy OpenVINO loads, of other bytes (or absent), fails the pins though the SDK's
    # own is right.
    (libs / "a.dll").write_bytes(b"old")
    problem, _ = compile_ns["pins_problem"](pins)
    assert problem == f"openvino/libs/a.dll sha256 {hashlib.sha256(b'old').hexdigest()}, not " + (
        hashlib.sha256(b"dll").hexdigest()
    )
    (libs / "a.dll").unlink()
    assert "openvino/libs/a.dll sha256 None" in (compile_ns["pins_problem"](pins)[0] or "")


@pytest.mark.parametrize("spec", ['{"answer": "ANSWER"}', "not json"])
def test_an_error_of_the_compile_script_itself_is_the_scripts(tmp_path, spec):
    """Run without ai_edge_litert importable here: the import fails inside the handler (cause
    script, an answer written); an unreadable spec is answered beside it."""
    answer = tmp_path / "compile_answer.json"
    spec_path = tmp_path / "compile.json"
    spec_path.write_text(spec.replace("ANSWER", str(answer).replace("\\", "/")))
    script = tmp_path / "compile.py"
    script.write_text(npu_intel._COMPILE_SCRIPT)
    done = subprocess.run([sys.executable, "-I", str(script), str(spec_path)], check=False)
    assert done.returncode == 3
    got = json.loads(answer.read_text())
    assert got["ok"] is False and got["cause"] == "script"


# -- compile_for_intel over stand-in environments --------------------------------------------


@dataclass
class FakeScripts:
    """Answers the cut, compile and pack scripts as they would, writing the files they write.
    Records each call: the script, the environment it ran in, the `env=` it was given."""

    soc: str = "PTL"
    output: Path | None = None
    # Bytes written over a compiled part after the compile hashed it.
    changed_after_compile: dict[str, bytes] = field(default_factory=dict)
    pack_ok: bool = True
    calls: list[tuple[str, str, dict[str, str] | None]] = field(default_factory=list)
    # (script, timeout) of every run, in order.
    timeouts: list[tuple[str, int]] = field(default_factory=list)
    temp_existed: bool | None = None
    output_existed_at_pack: bool | None = None
    specs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def answer(self, env: str, args: list[str], variables: dict[str, str] | None) -> int:
        script = Path(args[1]).stem
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.calls.append((script, env, variables))
        self.specs[script] = spec
        answer = getattr(self, f"_{script}")(spec, variables)
        Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
        return 0 if answer["ok"] else 3

    def _cut(self, spec: dict[str, Any], _variables: Any) -> dict[str, Any]:
        parts = {}
        for part in spec["parts"]:
            path = Path(spec["work"]) / f"{part['name']}.tflite"
            data = f"cut {part['name']}".encode()
            path.write_bytes(data)
            parts[part["name"]] = {
                "path": str(path),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "signatures": part["keep"],
                "io": {k: _IO for k in part["keep"]},
                "rms_norm": {"rewritten": 2, "skipped": 0, "inlined": 2, "scale": spec["scale"]},
                "weights_bytes": 16,
            }
        return {"ok": True, "parts": parts}

    def _compile(self, spec: dict[str, Any], variables: dict[str, str] | None) -> dict[str, Any]:
        self.temp_existed = variables is not None and Path(variables["TEMP"]).is_dir()
        parts = {}
        for part in spec["parts"]:
            keep = NPU_SIGNATURES if part["name"] == "text_encoder" else npu_intel.VISION_SIGNATURES
            out = Path(part["out_dir"])
            out.mkdir()
            path = out / "compiled.tflite"
            data = f"compiled {part['name']}".encode()
            path.write_bytes(data)
            parts[part["name"]] = {
                "path": str(path),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "wall_s": 1.5,
                "partitions": [[i, 5, 5, 1] for i in range(len(keep))],
                "ops": {k: {"DISPATCH_OP": 1} for k in keep},
                "io": {k: _IO for k in keep},
                "dispatch": [{"name": f"Partition_{i}"} for i in range(len(keep))],
                "stamp_hex": _stamp("IntelOpenVINO", self.soc),
                "failed_backends": [],
            }
            if part["name"] in self.changed_after_compile:
                path.write_bytes(self.changed_after_compile[part["name"]])
        return {"ok": True, "parts": parts, "versions": {"openvino": "2026.3.1"}, "dlls": {}}

    def _pack(self, spec: dict[str, Any], _variables: Any) -> dict[str, Any]:
        self.output_existed_at_pack = self.output is not None and self.output.exists()
        if not self.pack_ok:
            # The pack script writes the file, then refuses it when it does not read back.
            Path(spec["out"]).write_bytes(b"packed, unreadable")
            return {"ok": False, "cause": "readback", "reason": "does not read back"}
        Path(spec["out"]).write_bytes(b"packed file")
        return {
            "ok": True,
            "packed": spec["out"],
            "bytes": len(b"packed file"),
            "sha256": hashlib.sha256(b"packed file").hexdigest(),
            "sections": 5,
        }


@dataclass
class FakeEnv:
    """A `StageEnv` as `run_local_script` uses it: `name`, `identity`, `run`."""

    name: str
    scripts: FakeScripts
    identity: str = "fake-identity"

    def run(
        self, args: list[str], timeout: int = 3600, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        self.scripts.timeouts.append((Path(args[1]).stem, timeout))
        code = self.scripts.answer(self.name, args, None if env is None else dict(env))
        return subprocess.CompletedProcess(args, code, "", "")


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(
        npu_intel, "host_problem", functools.partial(npu_intel.host_problem, "win32", "AMD64")
    )


def _compile(
    tmp_path: Path,
    scripts: FakeScripts,
    *,
    vision: bool = False,
    soc: str | None = None,
    **kwargs: Any,
) -> NpuResult:
    source = tmp_path / "graft.litertlm"
    source.write_bytes(b"int8 graft")
    output = tmp_path / "out" / "npu.litertlm"
    scripts.output = output
    return npu_intel.compile_for_intel(
        FakeEnv("embed-export", scripts),  # type: ignore[arg-type]
        FakeEnv("npu-intel", scripts),  # type: ignore[arg-type]
        source,
        soc or scripts.soc,
        output,
        vision=vision,
        **kwargs,
    )


def test_compile_cuts_compiles_and_packs_in_their_environments(tmp_path, windows):
    scripts = FakeScripts()
    result = _compile(tmp_path, scripts)
    assert [(s, e) for s, e, _ in scripts.calls] == [
        ("cut", "embed-export"),
        ("compile", "npu-intel"),
        ("pack", "embed-export"),
    ]
    # Only the compile gets TEMP and TMP, in a directory of the run that exists.
    cut_env, compile_env, pack_env = (v for _, _, v in scripts.calls)
    assert cut_env is None and pack_env is None
    assert compile_env is not None and compile_env["TEMP"] == compile_env["TMP"]
    assert Path(compile_env["TEMP"]).name == "tmp" and scripts.temp_existed
    assert scripts.specs["compile"]["pins"] == {
        "versions": npu_intel.COMPILE_VERSIONS,
        "dlls": npu_intel.NPU_COMPILER_DLLS,
    }
    assert scripts.specs["compile"]["options"] == npu_intel.COMPILE_OPTIONS
    assert scripts.specs["cut"]["parts"] == [
        {"name": "text_encoder", "model_type": "tf_lite_text_encoder", "keep": list(NPU_SIGNATURES)}
    ]
    assert scripts.specs["pack"]["vision"] is None
    # The output is written by moving the packed file there, after the pack.
    assert scripts.output_existed_at_pack is False
    assert result.output.read_bytes() == b"packed file"
    assert result.sha256 == hashlib.sha256(b"packed file").hexdigest()
    assert result.encoder_sha256 == hashlib.sha256(b"compiled text_encoder").hexdigest()
    assert result.report["vendor"] == "Intel" and result.report["stamp"] == ["IntelOpenVINO", "PTL"]
    assert result.report["compiler"]["environment"] == {
        "name": "npu-intel",
        "identity": "fake-identity",
    }
    assert [p.name for p in result.output.parent.iterdir()] == ["npu.litertlm"]


def test_compile_with_vision_compiles_and_packs_both_encoders(tmp_path, windows):
    scripts = FakeScripts(soc="LNL")
    result = _compile(tmp_path, scripts, vision=True)
    assert [p["name"] for p in scripts.specs["compile"]["parts"]] == [
        "text_encoder",
        "vision_encoder",
    ]
    assert scripts.specs["pack"]["vision"].endswith("compiled.tflite")
    assert result.report["vision_encoder"]["stamp"] == ["IntelOpenVINO", "LNL"]


def test_compile_refuses_a_machine_that_is_not_windows_x86_64(tmp_path, monkeypatch):
    monkeypatch.setattr(
        npu_intel, "host_problem", functools.partial(npu_intel.host_problem, "darwin", "arm64")
    )
    scripts = FakeScripts()
    with pytest.raises(EmbeddingNpuError) as caught:
        _compile(tmp_path, scripts)
    assert caught.value.cause == "device" and "run litetune there" in str(caught.value)
    assert scripts.calls == [] and not (tmp_path / "out").exists()


def test_compile_refuses_a_compiled_part_whose_bytes_changed(tmp_path, windows):
    scripts = FakeScripts(changed_after_compile={"text_encoder": b"other bytes"})
    with pytest.raises(EmbeddingNpuError) as caught:
        _compile(tmp_path, scripts)
    assert caught.value.cause == "run"
    assert "the compiled text_encoder is sha256 " + hashlib.sha256(b"other bytes").hexdigest() in (
        str(caught.value)
    )
    assert [s for s, _, _ in scripts.calls] == ["cut", "compile"]
    assert list((tmp_path / "out").iterdir()) == []


def test_compile_for_another_soc_than_the_stamp_writes_nothing(tmp_path, windows):
    scripts = FakeScripts(soc="PTL")
    with pytest.raises(EmbeddingNpuError) as caught:
        _compile(tmp_path, scripts, soc="LNL")
    assert caught.value.cause == "stamp"
    assert list((tmp_path / "out").iterdir()) == []


def test_a_pack_that_fails_leaves_no_output(tmp_path, windows):
    scripts = FakeScripts(pack_ok=False)
    with pytest.raises(EmbeddingNpuError) as caught:
        _compile(tmp_path, scripts)
    assert caught.value.cause == "readback"
    assert list((tmp_path / "out").iterdir()) == []


def test_compile_writes_over_no_file(tmp_path, windows):
    output = tmp_path / "out" / "npu.litertlm"
    output.parent.mkdir()
    output.write_bytes(b"theirs")
    with pytest.raises(EmbeddingNpuError) as caught:
        _compile(tmp_path, FakeScripts())
    assert caught.value.cause == "input" and output.read_bytes() == b"theirs"


def test_compile_gives_its_timeout_to_every_script(tmp_path, windows):
    scripts = FakeScripts()
    _compile(tmp_path, scripts, timeout=1234)
    assert scripts.timeouts == [("cut", 1234), ("compile", 1234), ("pack", 1234)]


# -- run_local_script and the answer it reads ---------------------------------------------


@dataclass
class ScriptEnv:
    """A `StageEnv` whose `run` raises `raises`, or exits `code` after writing `answer` (a
    JSON value, or None for no file) where the spec says."""

    raises: BaseException | None = None
    code: int = 0
    answer: Any = None
    stderr: str = ""
    name: str = "embed-export"

    def run(
        self, args: list[str], timeout: int = 3600, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        if self.raises is not None:
            raise self.raises
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        if self.answer is not None:
            Path(spec["answer"]).write_text(json.dumps(self.answer), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.code, "", self.stderr)


@pytest.mark.parametrize(
    ("env", "says"),
    [
        (
            ScriptEnv(raises=subprocess.TimeoutExpired("python", 7)),
            "the cut did not finish within 7s",
        ),
        (ScriptEnv(raises=PermissionError("denied")), "the cut could not be started: denied"),
        (ScriptEnv(code=1, stderr="Traceback: boom"), "the cut exited 1"),
        (ScriptEnv(answer=["ok"]), "the cut's answer is not an object"),
        (
            ScriptEnv(answer={"ok": True}, code=5, stderr="late"),
            "the cut answered ok but exited 5: late",
        ),
    ],
)
def test_a_script_that_did_not_answer_ok_is_a_run_failure_naming_why(tmp_path, env, says):
    with pytest.raises(EmbeddingNpuError) as caught:
        npu_intel.run_local_script(env, "pass", "cut", {}, tmp_path, 7)
    assert caught.value.cause == "run" and says in str(caught.value)
    if env.stderr == "Traceback: boom":
        assert "Traceback: boom" in str(caught.value)


def test_a_script_that_answered_ok_and_exited_0_is_its_answer(tmp_path):
    env = ScriptEnv(answer={"ok": True, "parts": {}})
    got = npu_intel.run_local_script(env, "pass", "cut", {"a": 1}, tmp_path, 7)
    assert got == {"ok": True, "parts": {}}


# -- the runner: libraries, the query, the cache directory -----------------------------------


def test_the_runner_lists_its_libraries_while_the_engine_is_alive(tmp_path):
    lib = FakeLib(_vec)
    ns = runner_namespace()
    seen: list[list[str]] = []

    def listing(native: str, watched: Any = ()) -> list[dict[str, Any]]:
        seen.append(list(lib.calls))
        return [{"path": "x", "bytes": 1, "sha256": "00"}]

    ns["loaded_libraries"] = listing
    spec = _texts_spec(tmp_path, ["a", "b"])
    assert ns["main"](["r", str(spec)], load=lambda _n: lib) == 0
    (calls,) = seen
    assert "litert_lm_embedding_engine_compute_embedding" in calls
    assert "litert_lm_embedding_engine_delete" not in calls
    assert "litert_lm_embedding_options_delete" not in calls
    run = json.loads((tmp_path / "out" / "run.json").read_text())
    assert run["libraries"] == [{"path": "x", "bytes": 1, "sha256": "00"}]


# The query as measured on the Panther Lake laptop (2026-12-04), with Intel's PCI vendor id
# added to the match.
MEASURED_QUERY = (
    "try { $d = @(Get-PnpDevice -PresentOnly -Class ComputeAccelerator -ErrorAction Stop) } "
    "catch { if ($_.FullyQualifiedErrorId -like 'CmdletizationQuery_NotFound*') { exit 0 }; "
    "[Console]::Error.WriteLine($_.ToString()); exit 3 }; $d | ForEach-Object { if "
    "($_.InstanceId -match 'VEN_8086&DEV_([0-9A-Fa-f]{4})') { $Matches[1].ToUpper() + "
    '"`t" + $_.FriendlyName } }'
)


def test_read_npu_asks_the_measured_query_for_intels_devices_only():
    seen: list[list[str]] = []

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(argv)
        return _proc("")

    # A class with no device: exit 0 and nothing printed, which is no NPU, not a failure.
    assert npu_intel.read_npu(run) == NpuFacts((), ())
    assert seen[0] == ["powershell", "-NoProfile", "-NonInteractive", "-Command", MEASURED_QUERY]


def test_read_npu_fails_with_what_powershell_wrote_when_the_query_errs():
    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return _proc("", code=3, stderr="The term 'Get-PnpDevice' is not recognized")

    with pytest.raises(npu_intel.NpuProbeError) as caught:
        npu_intel.read_npu(run)
    assert "exited 3" in str(caught.value) and "not recognized" in str(caught.value)


def test_a_library_of_another_name_loaded_from_the_cache_directory_fails():
    native = "C:\\w\\native"
    libs = [_lib(native, n) for n in npu_intel.NATIVE_LIBRARIES]
    libs.append({"path": f"{native}\\planted.dll", "sha256": "ab" * 32})
    problem = npu_intel.library_problem(libs, native) or ""
    assert f"{native}\\planted.dll" in problem and "holds no file of that name" in problem


def test_the_runner_is_started_guarded_by_default():
    assert npu_intel.start_runner is envs._run_guarded


def test_a_runner_that_times_out_keeps_what_it_had_said(tmp_path):
    def start(argv: Any, timeout: float, variables: Any = None) -> Any:
        raise subprocess.TimeoutExpired(
            argv, timeout, output="half way", stderr=b"DispatchDelegate"
        )

    runner = FakeRunner(lambda: FakeLib(_vec))
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "native").mkdir()
    result = npu_intel.run_sides(
        [("candidate", _model(tmp_path))],
        _texts_common(tmp_path, ["one"]),
        work,
        "PTL",
        60,
        run=runner,
        start=start,
        native=lambda: tmp_path / "native",
        system="win32",
        machine="AMD64",
    )
    failure = result.sides["candidate"].failure or ""
    assert failure.startswith("the runner did not finish within 60s;")
    # The reason is said once, with no "(exit ...)" made of it.
    assert "(exit" not in failure and failure.count("did not finish") == 1
    assert "the runner printed: half way" in failure
    assert "the runtime's last words: DispatchDelegate" in failure


def test_a_native_file_that_vanishes_while_read_counts_as_not_whole(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()

    def gone(home: Path) -> str | None:
        raise FileNotFoundError(2, "No such file or directory", str(home / "LiteRtLm.dll"))

    monkeypatch.setattr(npu_intel, "_native_problem", gone)
    problem = npu_intel._native_whole(home)
    assert problem is not None and "could not be read whole" in problem


# The pack script's own code, on every platform and without its environment (CI runs it on the
# real builder in one job, `test_npu_intel_export_env`). The fake is the version that
# environment pins: it takes model types as strings only, moves a model's weights out of its
# graph unless told not to, and stamps every section's sha256.
class _FakeBuilder:
    def __init__(self) -> None:
        self.sections: list[dict[str, Any]] = []

    def _add(
        self,
        kind: str,
        path: str,
        model_type: str | None = None,
        backend_constraint: str | None = None,
    ) -> None:
        assert model_type is None or type(model_type) is str
        data = Path(path).read_bytes()
        items = {"sha256": hashlib.sha256(data).hexdigest()}
        if model_type is not None:
            items["model_type"] = f"tf_lite_{model_type.removeprefix('tf_lite_')}"
        if backend_constraint is not None:
            items["backend_constraint"] = backend_constraint
        self.sections.append({"type": kind, "items": items, "bytes": data.decode()})

    def add_embedding_metadata(self, path: str) -> None:
        self._add("meta", path)

    def add_sentencepiece_tokenizer(self, path: str) -> None:
        self._add("tok", path)

    def add_tflite_model(
        self, path: str, model_type: str, backend_constraint: str | None = None
    ) -> None:
        self._add("model", path, model_type, backend_constraint)

    def add_tflite_weights(self, path: str, model_type: str) -> None:
        self._add("weights", path, model_type)

    def build(self, stream: Any, *, weights_in_model_graph: bool | None = None) -> None:
        if not weights_in_model_graph:
            for section in self.sections:
                if section["type"] == "model":
                    section["bytes"] = "moved out"
        stream.write(json.dumps(self.sections).encode())


def _pack_script(monkeypatch) -> dict[str, Any]:
    package = types.ModuleType("litert_lm_builder")
    builder = types.ModuleType("litert_lm_builder.litertlm_builder")
    header = types.ModuleType("litert_lm_builder.litertlm_header_schema_py_generated")
    builder.LitertLmFileBuilder = _FakeBuilder  # type: ignore[attr-defined]
    header.AnySectionDataType = types.SimpleNamespace(  # type: ignore[attr-defined]
        EmbeddingMetadataProto="meta",
        SP_Tokenizer="tok",
        TFLiteModel="model",
        TFLiteWeights="weights",
    )
    package.litertlm_builder = builder  # type: ignore[attr-defined]
    package.litertlm_header_schema_py_generated = header  # type: ignore[attr-defined]
    # What the builder does to the metadata is `test_npu_intel_export_env`'s, on the real one.
    protos = types.ModuleType("litert_lm_builder.runtime.proto")
    protos.embedding_metadata_pb2 = None  # type: ignore[attr-defined]
    runtime = types.ModuleType("litert_lm_builder.runtime")
    for module in (package, builder, header, runtime, protos):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    script: dict[str, Any] = {"__name__": "pack_script"}
    exec(npu_intel._PACK_SCRIPT, script)
    script["with_floor"] = lambda meta: meta
    script["sections"] = lambda data: [
        {**x, "bytes": x["bytes"].encode()} for x in json.loads(data)
    ]
    return script


_BASE_SECTIONS = (
    ("meta", None),
    ("tok", None),
    ("model", "tf_lite_embedder"),
    ("weights", "tf_lite_embedder"),
    ("model", "tf_lite_vision_adapter"),
    ("model", "tf_lite_end_of_vision"),
    ("weights", "tf_lite_vision_adapter"),
)


def _pack_spec(tmp_path: Path, *, vision: bool, stamp: Callable[[bytes], str]) -> dict[str, Any]:
    base = []
    for kind, model_type in _BASE_SECTIONS:
        text = f"{kind} {model_type}"
        items = {"sha256": stamp(text.encode())}
        if model_type is not None:
            items["model_type"] = model_type
        base.append({"type": kind, "items": items, "bytes": text})
    (tmp_path / "base").write_text(json.dumps(base), encoding="utf-8")
    (tmp_path / "text").write_text("compiled text", encoding="utf-8")
    (tmp_path / "vision").write_text("compiled vision", encoding="utf-8")
    return {
        "base": str(tmp_path / "base"),
        "text": str(tmp_path / "text"),
        "vision": str(tmp_path / "vision") if vision else None,
        "out": str(tmp_path / "out"),
    }


@pytest.mark.parametrize("vision", [False, True])
def test_the_pack_keeps_every_section_and_the_compiled_encoders_whole(
    tmp_path, monkeypatch, vision
):
    script = _pack_script(monkeypatch)
    spec = _pack_spec(tmp_path, vision=vision, stamp=lambda b: hashlib.sha256(b).hexdigest())
    answer = script["main"](spec)
    assert answer["ok"] and answer["sections"] == (9 if vision else 5)
    packed = json.loads((tmp_path / "out").read_text(encoding="utf-8"))
    models = {x["items"]["model_type"]: x["bytes"] for x in packed if x["type"] == "model"}
    assert models["tf_lite_text_encoder"] == "compiled text"
    assert models.get("tf_lite_vision_encoder") == ("compiled vision" if vision else None)


def test_the_pack_refuses_a_base_section_that_is_not_the_sha256_it_records(tmp_path, monkeypatch):
    script = _pack_script(monkeypatch)
    spec = _pack_spec(tmp_path, vision=False, stamp=lambda b: "0" * 64)
    with pytest.raises(script["Refused"], match="is not the sha256 it records"):
        script["main"](spec)
