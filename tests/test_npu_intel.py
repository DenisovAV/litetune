"""The Intel NPU path's own parts: the device target, the box's answers, the runner contract,
the compile checks, and a whole box run over `npu_fakes.FakeBox`."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from npu_fakes import PTL_FACTS, FakeBox, FakeLib, fake_box_factory, runner_namespace

from litetune import device_runner, npu_intel, ssh_box
from litetune.embedding_npu import EmbeddingNpuError, NpuResult
from litetune.ssh_box import BoxError, SshTarget, WindowsBox, parse_device

# -- the target ------------------------------------------------------------------------


def test_a_device_is_ssh_host_and_an_optional_work_root():
    assert parse_device("ssh:intel-ptl") == SshTarget("intel-ptl", None)
    assert parse_device("ssh:me@box.lan:C:\\dev\\work\\") == SshTarget(
        "me@box.lan", "C:\\dev\\work"
    )


@pytest.mark.parametrize(
    "text",
    [
        "adb:R5CX",  # not this scheme
        "ssh:",  # no host
        "ssh:-oProxyCommand=x",  # an option, not a host
        "ssh:box:relative\\dir",  # not absolute
        "ssh:box:C:\\dir;rm",  # a shell character
    ],
)
def test_a_device_ssh_would_misread_is_refused(text):
    with pytest.raises(ValueError):
        parse_device(text)


# -- the box's answers ----------------------------------------------------------------


def _proc(stdout: str, code: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, stdout, stderr)


def test_only_the_marked_line_is_the_answer():
    out = 'noise\nLITETUNE-ANSWER {"a": 1}\nmore noise\nLITETUNE-ANSWER {"a": 2}\n'
    assert ssh_box.answer_of(_proc(out), "x") == {"a": 2}


@pytest.mark.parametrize(
    "proc",
    [_proc("no answer"), _proc('LITETUNE-ANSWER {"a": 1}', code=1), _proc("LITETUNE-ANSWER {")],
)
def test_no_answer_a_failed_command_or_bad_json_is_a_box_error(proc):
    with pytest.raises(BoxError):
        ssh_box.answer_of(proc, "x")


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"arch": "ARM64"}, "not Windows x86-64"),
        ({"python": None, "python_version": None}, "no Python"),
        ({"python_version": (3, 9, 13)}, "3.10 or later"),
    ],
)
def test_a_box_without_a_usable_python_is_refused_by_name(change, says):
    import dataclasses

    box = WindowsBox(SshTarget("box"), transport=None)
    assert says in (box.python_problem(dataclasses.replace(PTL_FACTS, **change)) or "")
    assert box.python_problem(PTL_FACTS) is None


def test_a_box_without_psexec_or_a_desktop_is_refused_by_name():
    import dataclasses

    box = WindowsBox(SshTarget("box"), transport=None)
    assert "PsExec" in (box.console_problem(dataclasses.replace(PTL_FACTS, psexec=None)) or "")
    assert "logged in" in (
        box.console_problem(dataclasses.replace(PTL_FACTS, console_session=None)) or ""
    )
    assert box.console_problem(PTL_FACTS) is None


class RecordingTransport:
    def __init__(self, answers: list[str]):
        self.answers = answers
        self.scripts: list[str] = []

    def powershell(self, script: str, timeout: float) -> subprocess.CompletedProcess[str]:
        self.scripts.append(script)
        return _proc(self.answers.pop(0))

    def put(self, local: Path, remote: str, timeout: float) -> None:  # pragma: no cover
        raise AssertionError

    def get(self, remote: str, local: Path, timeout: float) -> None:  # pragma: no cover
        raise AssertionError


def test_only_a_run_directory_this_run_made_is_removed():
    transport = RecordingTransport([])
    box = WindowsBox(SshTarget("box", "C:\\work"), transport=transport)
    box.work = "C:\\work"  # the root itself
    assert "not a run directory" in (box.remove_work() or "")
    box.work = "C:\\elsewhere\\litetune-20261112-010203-0123abcd"
    assert "not a run directory" in (box.remove_work() or "")
    box.work = "C:\\work\\someone-elses"
    assert "not a run directory" in (box.remove_work() or "")
    assert transport.scripts == []


def test_the_run_directory_is_made_under_the_root_and_removed_by_its_exact_path():
    transport = RecordingTransport(
        ['LITETUNE-ANSWER {"made": true}', 'LITETUNE-ANSWER {"left": null, "exists": false}']
    )
    box = WindowsBox(SshTarget("box", "C:\\work"), transport=transport)
    work = box.make_work()
    assert work.startswith("C:\\work\\litetune-")
    assert box.remove_work() is None and box.work is None
    assert f"$d = '{work}'" in transport.scripts[1]
    assert "Remove-Item -LiteralPath $d -Recurse -Force" in transport.scripts[1]


def test_a_download_of_other_bytes_is_removed_and_refused():
    transport = RecordingTransport(
        ['LITETUNE-ANSWER {"curl": 0, "sha256": "ab", "bytes": 1}', "LITETUNE-ANSWER 1"]
    )
    box = WindowsBox(SshTarget("box"), transport=transport)
    with pytest.raises(BoxError) as caught:
        box.fetch("https://x/f.bin", "cd", "C:\\w\\f.bin", 10)
    assert caught.value.cause == "refused"
    assert "Remove-Item -LiteralPath 'C:\\w\\f.bin'" in transport.scripts[1]


def test_quoting_doubles_single_quotes():
    assert ssh_box.ps_quote("C:\\it's") == "'C:\\it''s'"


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
        (FakeLib(_vec, create_fails=True), "engine_create returned NULL"),
    ],
)
def test_the_runner_refuses_what_the_engine_did_not_give(tmp_path, lib, says):
    spec = _texts_spec(tmp_path, ["a", "b"])
    assert runner_namespace()["main"](["r", str(spec)], load=lambda _n: lib) == 3
    assert says in json.loads((tmp_path / "out" / "run.json").read_text())["error"]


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


def test_npu_evidence_counts_what_the_dispatch_said():
    log = (
        "INFO: [dispatch_delegate.cc:128] DispatchDelegate::Initialize encoder_1x128\n"
        "INFO: [invocation_context.cc:293] Using Intel OpenVINO device: NPU\n"
        "INFO: [invocation_context.cc:402] Openvino InvocationContext Initialize SUCCESS\n"
        "INFO: [dispatch_delegate.cc:128] DispatchDelegate::Initialize vision_70\n"
        "INFO: [invocation_context.cc:293] Using Intel OpenVINO device: NPU\n"
    )
    # vision_70's context never reported success: it is not counted as on the NPU.
    assert device_runner.npu_evidence(log) == {
        "intel_npu_contexts": 2,
        "dispatch_signatures": ["encoder_1x128", "vision_70"],
        "npu_signatures": ["encoder_1x128"],
    }
    assert device_runner.npu_evidence(None)["intel_npu_contexts"] == 0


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


def test_the_run_command_runs_the_candidate_first_and_stops_when_it_fails():
    text = npu_intel._run_cmd("C:\\Py\\python.exe", ["candidate", "base"])
    assert text.index("spec-candidate.json") < text.index("spec-base.json")
    assert 'set "TEMP=%~dp0tmp"' in text
    # The exit code is compared with "0", so a native crash's negative code stops it too.
    candidate = text.split("spec-base.json")[0]
    assert 'set "RC=%errorlevel%"' in candidate and 'if not "%RC%"=="0"' in candidate
    assert "if errorlevel" not in text
    assert text.endswith("\r\n")


@pytest.mark.parametrize(
    ("ids", "soc"), [(("B03E",), "PTL"), (("643E",), "LNL"), (("7D1D",), None), ((), None)]
)
def test_the_npu_generation_is_read_from_the_pci_id(ids, soc):
    assert npu_intel.soc_of(ids) == soc


# -- a whole run on the box ---------------------------------------------------------------

NATIVE_BYTES = b"native archive stand-in"


@pytest.fixture
def native(monkeypatch):
    pinned = npu_intel.Pinned(
        "https://n/native.tar.gz", hashlib.sha256(NATIVE_BYTES).hexdigest(), 1
    )
    monkeypatch.setattr(npu_intel, "NATIVE", pinned)
    return pinned


def _box(tmp_path: Path, native: npu_intel.Pinned, **kwargs: Any) -> FakeBox:
    root = tmp_path / "box"
    root.mkdir()
    return FakeBox(
        SshTarget("box"),
        transport=None,  # type: ignore[arg-type]
        root=root,
        lib_factory=lambda: FakeLib(_vec),
        downloads={native.url: NATIVE_BYTES},
        **kwargs,
    )


def _texts_common(tmp_path: Path, texts: list[str]) -> dict[str, Any]:
    path = tmp_path / "texts.json"
    path.write_text(json.dumps(texts), encoding="utf-8")
    return {"texts": str(path), "prefix": "p: ", "threads": 4}


def test_a_box_run_brings_back_each_sides_vectors_and_removes_its_directory(tmp_path, native):
    box = _box(tmp_path, native)
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"our PTL file")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        _texts_common(tmp_path, ["one", "two", "three"]),
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    assert run.failure is None and run.sides["candidate"].failure is None
    assert box.ran == ["candidate"] and box.removed
    assert not list((tmp_path / "box").iterdir()), "nothing of the run is left on the box"
    v = np.load(work / "candidate.npy")
    assert v.shape == (3, 5)
    report = run.sides["candidate"].report
    assert report["device"]["npu"]["intel_npu_contexts"] == 4
    assert report["device"]["npu"]["dispatch_signatures"] == sorted(npu_intel.NPU_SIGNATURES)
    assert (
        run.device["models"]["candidate"]["sha256"] == hashlib.sha256(b"our PTL file").hexdigest()
    )
    assert run.device["box"]["npu_pci_ids"] == ["B03E"] and run.device["work_removed"]


def test_googles_file_is_downloaded_on_the_box_and_run_after_the_candidate(
    tmp_path, native, monkeypatch
):
    google = npu_intel.GoogleIntelFile(
        "PTL", "r", "g.litertlm", "rev", hashlib.sha256(b"G").hexdigest(), 1
    )
    box = _box(tmp_path, native)
    box.downloads[google.url] = b"G"
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model), ("base", google)],
        _texts_common(tmp_path, ["a", "b"]),
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    assert box.ran == ["candidate", "base"] and google.url in box.fetched
    assert run.sides["base"].failure is None and (work / "base.npy").is_file()
    assert run.device["models"]["base"]["source"] == "downloaded on the box"


def test_a_run_the_runtime_log_does_not_place_on_the_npu_fails(tmp_path, native):
    box = _box(
        tmp_path, native, runtime_log={"candidate": "INFO: XNNPACK CPU accelerator registered.\n"}
    )
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        _texts_common(tmp_path, ["a"]),
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    assert "not shown to come from the NPU" in (run.sides["candidate"].failure or "")


def test_a_failed_candidate_stops_the_base_and_says_what_the_runtime_said(tmp_path, native):
    google = npu_intel.GoogleIntelFile(
        "PTL", "r", "g.litertlm", "rev", hashlib.sha256(b"G").hexdigest(), 1
    )
    box = _box(
        tmp_path, native, runtime_log={"candidate": "Encountered unresolved custom op: DISPATCH_OP"}
    )
    box.lib_factory = lambda: FakeLib(_vec, create_fails=True)
    box.downloads[google.url] = b"G"
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model), ("base", google)],
        _texts_common(tmp_path, ["a"]),
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    assert box.ran == ["candidate"]
    failure = run.sides["candidate"].failure or ""
    assert "engine_create returned NULL" in failure and "unresolved custom op" in failure
    assert run.sides["base"].failure is not None and box.removed


@pytest.mark.parametrize(
    ("facts", "says"),
    [
        ({"npu_pci_ids": ("643E",)}, "compiled for PTL, and box's NPU is LNL"),
        ({"npu_pci_ids": ()}, "no Intel NPU litetune knows"),
        ({"psexec": None}, "PsExec"),
        ({"python_version": (3, 8, 0)}, "3.10 or later"),
    ],
)
def test_a_box_that_cannot_run_the_file_is_refused_before_anything_is_copied(
    tmp_path, native, facts, says
):
    import dataclasses

    box = _box(tmp_path, native, facts_given=dataclasses.replace(PTL_FACTS, **facts))
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        _texts_common(tmp_path, ["a"]),
        tmp_path,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    assert says in (run.failure or "") and box.puts == [] and box.fetched == []


def test_a_model_that_arrives_changed_is_not_measured(tmp_path, native):
    box = _box(tmp_path, native)
    real_put = box.put

    def put(local: Path, remote: str, timeout: float) -> None:
        real_put(local, remote, timeout)
        if remote.endswith(".litertlm"):
            Path(remote).write_bytes(b"other bytes")

    box.put = put
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        _texts_common(tmp_path, ["a"]),
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    assert "not the" in (run.sides["candidate"].failure or "")
    assert "that was sent" in (run.sides["candidate"].failure or "")


def test_a_lost_connection_is_a_failure_and_the_directory_is_still_removed(tmp_path, native):
    box = _box(tmp_path, native, fail_put=True)
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        _texts_common(tmp_path, ["a"]),
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    assert "lost connection" in (run.failure or "") and box.removed


def test_pictures_go_to_the_box_by_row_with_their_sha256(tmp_path, native):
    box = _box(tmp_path, native)
    pics = []
    for i, data in enumerate((b"p0", b"p1", b"p0")):  # the same picture twice is two rows
        p = tmp_path / f"pic{i}.JPG"
        p.write_bytes(data)
        pics.append(str(p))
    listing = tmp_path / "images.json"
    listing.write_text(json.dumps(pics))
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    common = {
        "images": str(listing),
        "image_sha256": [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in pics],
        "vision_tokens": 70,
    }
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        common,
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    assert run.failure is None and run.sides["candidate"].failure is None
    v = np.load(work / "candidate.npy")
    assert np.array_equal(v[0], v[2]) and not np.array_equal(v[0], v[1])
    spec = json.loads((work / "box" / "spec-candidate.json").read_text())
    assert [i["file"] for i in spec["images"]] == ["0.jpg", "1.jpg", "2.jpg"]
    assert spec["vision_tokens"] == 70 and spec["vision_backend"] == "npu"


def test_the_pins_are_what_the_measurements_ran():
    assert npu_intel.NATIVE.sha256.startswith("9b550ad4") if npu_intel.NATIVE_TAG else False
    assert npu_intel.COMPILE_OPTIONS == {
        "intel_openvino_enable_weight_sharing": True,
        "intel_openvino_configs_map": "NPUW_ONLINE_PIPELINE=NONE",
    }
    assert npu_intel.RMS_NORM_SCALE == 1 / 16
    assert npu_intel.VISION_SIGNATURES[0] == "vision_140"
    assert npu_intel.GOOGLE_INTEL_FILES[("text", "PTL")].sha256.startswith("048e219d")
    assert npu_intel.GOOGLE_INTEL_FILES[("image", "PTL")].sha256.startswith("7f4c104b")
    assert "openvino==2026.3.1" in npu_intel.COMPILE_CONSTRAINTS


def _one_side(tmp_path, native, **box_kwargs):
    box = _box(tmp_path, native, **box_kwargs)
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        _texts_common(tmp_path, ["a"]),
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    return run.sides["candidate"].failure or ""


def test_a_run_missing_one_signature_on_the_npu_fails(tmp_path, native):
    from npu_fakes import npu_log

    log = npu_log({"kind": "texts"}, skip=("encoder_1x512",))
    failure = _one_side(tmp_path, native, runtime_log={"candidate": log})
    assert "dispatch of ['encoder_1x512']" in failure


def test_a_picture_run_needs_the_vision_signature_at_its_budget(tmp_path, native):
    from npu_fakes import npu_log

    # The text encoders on the NPU, the vision encoder not: refused.
    log = npu_log({"kind": "texts"})
    box = _box(tmp_path, native, runtime_log={"candidate": log})
    pic = tmp_path / "p.png"
    pic.write_bytes(b"p0")
    listing = tmp_path / "images.json"
    listing.write_text(json.dumps([str(pic)]))
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        {
            "images": str(listing),
            "image_sha256": [hashlib.sha256(b"p0").hexdigest()],
            "vision_tokens": 140,
        },
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    assert "dispatch of ['vision_140']" in (run.sides["candidate"].failure or "")
    assert run.device["expected_signatures"][-1] == "vision_140"


@pytest.mark.parametrize(
    ("libraries", "says"),
    [
        (
            [("NATIVE", "LiteRtLm.dll"), ("NATIVE", "openvino.dll")],
            "did not list litertdispatch.dll",
        ),
        (
            [
                ("NATIVE", "LiteRtLm.dll"),
                ("NATIVE", "LiteRtDispatch.dll"),
                ("C:/other", "openvino.dll"),
            ],
            "from outside the pinned native archive",
        ),
        (
            [
                ("NATIVE", "LiteRtLm.dll"),
                ("NATIVE", "LiteRtDispatch.dll"),
                ("NATIVE", "openvino.dll"),
                ("C:/Program Files/OV", "openvino_intel_npu_plugin.dll"),
            ],
            "openvino_intel_npu_plugin.dll",
        ),
    ],
)
def test_the_run_must_load_the_runtime_from_the_pinned_archive(tmp_path, native, libraries, says):
    box = _box(tmp_path, native)
    native_dir = str(Path(tmp_path / "box" / "litetune-20261112-000000-0000abcd" / "native"))
    box.libraries = {"candidate": [(native_dir if d == "NATIVE" else d, n) for d, n in libraries]}
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        _texts_common(tmp_path, ["a"]),
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    assert says in (run.sides["candidate"].failure or "")


def test_library_problem_compares_windows_paths_without_case():
    native = "C:\\w\\run\\native"
    libs = [
        {"path": f"c:\\W\\run\\NATIVE\\{n}"}
        for n in ("LiteRtLm.dll", "LITERTDISPATCH.dll", "openvino.dll")
    ]
    assert npu_intel.library_problem(libs, native) is None
    assert npu_intel.library_problem(None, native) is not None


@pytest.mark.parametrize("name", ["tbb12.dll", "LiteRt.dll", "StreamProxy.dll"])
def test_any_library_of_the_archive_loaded_from_elsewhere_fails(name):
    native = "C:\\w\\native"
    libs = [{"path": f"{native}\\{n}"} for n in npu_intel.NATIVE_LIBRARIES]
    libs.append({"path": f"C:\\Windows\\System32\\{name}"})
    assert name in (npu_intel.library_problem(libs, native) or "")


def test_a_copy_from_the_archive_and_one_from_elsewhere_still_fails():
    native = "C:\\w\\native"
    libs = [{"path": f"{native}\\{n}"} for n in npu_intel.NATIVE_LIBRARIES]
    libs.append({"path": "C:\\other\\openvino.dll"})
    assert "C:\\other\\openvino.dll" in (npu_intel.library_problem(libs, native) or "")


def test_the_runner_is_told_the_archive_names_to_watch(tmp_path, native):
    _one_side(tmp_path, native)
    spec = json.loads((tmp_path / "work" / "box" / "spec-candidate.json").read_text())
    assert spec["native_files"] == sorted(npu_intel.NATIVE_FILES)


def test_a_runtime_log_that_could_not_be_fetched_is_said_so(tmp_path, native):
    failure = _one_side(tmp_path, native, fail_get={"runtime.log"})
    assert "runtime's log, which shows where each signature ran, could not be fetched" in failure
    assert "connection reset" in failure


def test_a_lost_runner_out_on_a_whole_side_is_kept_in_its_report(tmp_path, native):
    box = _box(tmp_path, native, fail_get={"runner.out"})
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        _texts_common(tmp_path, ["a"]),
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    side = run.sides["candidate"]
    assert side.failure is None
    assert "connection reset" in side.report["device"]["not_fetched"]["runner.out"]


def test_a_side_that_never_ran_says_so(tmp_path):
    side = npu_intel._side(
        "base", tmp_path, 1, tmp_path, {}, [], "C:\\n", {"exit.txt": "scp: no such file"}
    )
    assert "did not run" in (side.failure or "") and "exit.txt: scp" in (side.failure or "")


def test_a_runner_that_exits_nonzero_without_an_error_is_a_failure(tmp_path, native):
    box = _box(tmp_path, native)
    real = box.run_console

    def run_console(cmd_file, timeout, what):
        code = real(cmd_file, timeout, what)
        (Path(box.remote("out-candidate")) / "exit.txt").write_text("-1073741819")
        (Path(box.remote("out-candidate")) / "runner.out").write_text("access violation")
        return code

    box.run_console = run_console
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"ours")
    work = tmp_path / "work"
    work.mkdir()
    run = npu_intel.run_sides(
        SshTarget("box"),
        [("candidate", model)],
        _texts_common(tmp_path, ["a"]),
        work,
        "PTL",
        60,
        box_factory=fake_box_factory(box),
    )
    failure = run.sides["candidate"].failure or ""
    assert "exited -1073741819" in failure and "access violation" in failure


def test_no_exit_file_from_the_console_run_reports_what_psexec_said():
    transport = RecordingTransport(
        ['LITETUNE-ANSWER {"psexec": -2, "code": null, "said": "Could not start PSEXESVC service"}']
    )
    box = WindowsBox(SshTarget("box"), transport=transport)
    box.facts = PTL_FACTS
    box.work = None
    with pytest.raises(BoxError) as caught:
        box.run_console("C:\\w\\run.cmd", 10, "the NPU run")
    assert "PSEXESVC" in str(caught.value) and "exited -2" in str(caught.value)
    assert "2>&1 | Out-String" in transport.scripts[0]


@pytest.mark.parametrize(
    "answer", ['LITETUNE-ANSWER "garbled"', 'LITETUNE-ANSWER {"left": "in use", "exists": true}']
)
def test_a_removal_that_is_not_confirmed_is_reported(answer):
    transport = RecordingTransport([answer])
    box = WindowsBox(SshTarget("box", "C:\\work"), transport=transport)
    box.work = "C:\\work\\litetune-20261112-010203-0123abcd"
    assert "could not be confirmed" in (box.remove_work() or "")
    assert box.work is not None
    script = transport.scripts[0]
    assert "-ErrorAction Stop" in script and "Wait-Process" in script


@pytest.mark.parametrize("root", ["C:\\a\nb", "C:\\a%TEMP%", "C:\\a^b", "C:\\a(b)"])
def test_a_work_root_with_line_breaks_or_shell_characters_is_refused(root):
    with pytest.raises(ValueError):
        parse_device(f"ssh:box:{root}")


def test_scp_gets_absolute_local_paths(monkeypatch, tmp_path):
    seen = []

    def run(args, **kwargs):
        seen.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(ssh_box.subprocess, "run", run)
    monkeypatch.chdir(tmp_path)
    t = ssh_box.SshTransport("box")
    t.put(Path("-oProxyCommand=x"), "C:\\w\\f", 10)
    t.get("C:\\w\\f", Path("-oX"), 10)
    assert seen[0][-2] == str(tmp_path / "-oProxyCommand=x")
    assert seen[1][-1] == str(tmp_path / "-oX")


def test_the_compile_refuses_a_python_below_the_environments_minimum(tmp_path):
    import dataclasses

    box = FakeBox(
        SshTarget("box"),
        transport=None,
        root=tmp_path,
        facts_given=dataclasses.replace(PTL_FACTS, python_version=(3, 11, 9)),
    )
    with pytest.raises(EmbeddingNpuError) as caught:
        npu_intel._compile_on_box(
            SshTarget("box"), None, {}, "PTL", tmp_path, 60, None, fake_box_factory(box)
        )
    assert caught.value.cause == "device" and "3.12 or later" in str(caught.value)
    assert box.work is None and box.puts == [] and box.fetched == []


def test_the_pinned_wheels_serve_every_python_the_compile_takes():
    assert min(npu_intel.COMPILER_WHEELS) == npu_intel.COMPILE_MIN_PYTHON == (3, 12)
    assert npu_intel.COMPILE_VERSIONS["numpy"] == "2.5.4"
    assert npu_intel.COMPILE_VERSIONS["ai-edge-litert-sdk-intel"] == "2.3.0"
    assert set(npu_intel.NPU_COMPILER_DLLS) == {
        "openvino_intel_npu_compiler.dll",
        "openvino_intel_npu_compiler_loader.dll",
    }


# -- the compile script, with stand-ins for what it imports -----------------------------


@pytest.fixture
def compile_ns(monkeypatch):
    import sys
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
    import sys
    import types

    data = tmp_path / "data"
    data.mkdir()
    (data / "a.dll").write_bytes(b"dll")
    sdk = types.SimpleNamespace(get_sdk_path=lambda: data)
    monkeypatch.setitem(sys.modules, "ai_edge_litert_sdk_intel", sdk)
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
    assert compile_ns["pins_problem"](pins)[0] is None


@pytest.mark.parametrize("spec", ['{"answer": "ANSWER"}', "not json"])
def test_an_error_of_the_compile_script_itself_is_the_scripts(tmp_path, spec):
    """Run as on the box, without ai_edge_litert importable here: the import fails inside the
    handler (cause script, an answer written); an unreadable spec is answered beside it."""
    import sys

    answer = tmp_path / "compile_answer.json"
    spec_path = tmp_path / "compile.json"
    spec_path.write_text(spec.replace("ANSWER", str(answer).replace("\\", "/")))
    script = tmp_path / "compile.py"
    script.write_text(npu_intel._COMPILE_SCRIPT)
    done = subprocess.run([sys.executable, "-I", str(script), str(spec_path)], check=False)
    assert done.returncode == 3
    got = json.loads(answer.read_text())
    assert got["ok"] is False and got["cause"] == "script"


# The file list of the pinned native archive (`npu_intel.NATIVE`, sha256 9b550ad4...), read
# with `tar tzvf` on 2026-11-12: every file at the top level, name and size.
NATIVE_ARCHIVE_FILES = {
    "libwebgpu_dawn.dll": 11906048,
    "dxil.dll": 1503304,
    "libGemmaModelConstraintProvider.dll": 12997120,
    "LiteRtWebGpuAccelerator.dll": 10115584,
    "webgpu_dawn.dll": 11906048,
    "StreamProxy.dll": 115712,
    "LiteRtTopKWebGpuSampler.dll": 9698816,
    "openvino.dll": 16485640,
    "dxcompiler.dll": 17951808,
    "openvino_intel_npu_compiler.dll": 100343560,
    "LiteRt.dll": 12177408,
    "libLiteRtWebGpuAccelerator.dll": 10115584,
    "tbbbind_2_5.dll": 209168,
    "libLiteRtTopKWebGpuSampler.dll": 9698816,
    "LiteRtLm.dll": 19565056,
    "LiteRtDispatch.dll": 208896,
    "GemmaModelConstraintProvider.dll": 12997120,
    "openvino_tensorflow_lite_frontend.dll": 1263368,
    "tbb12.dll": 337160,
    "tbbmalloc.dll": 119056,
    "libLiteRt.dll": 12177408,
    "openvino_intel_npu_vm_runtime.dll": 561928,
    "openvino_intel_npu_plugin.dll": 7635208,
    "openvino_intel_npu_compiler_loader.dll": 529672,
    "tbbmalloc_proxy.dll": 41744,
}


def test_the_runner_and_the_library_check_fit_the_pinned_archive(tmp_path):
    """The runner loads `<native>/LiteRtLm.dll` and gives `<native>` as the dispatch
    directory; the check wants `NATIVE_LIBRARIES` there. All of them are top-level files of
    the archive as pinned."""
    assert npu_intel.NATIVE.sha256.startswith("9b550ad4")
    assert npu_intel.NATIVE_FILES == NATIVE_ARCHIVE_FILES
    names = {n.lower() for n in NATIVE_ARCHIVE_FILES}
    assert set(npu_intel.NATIVE_LIBRARIES) <= names
    assert all("/" not in n for n in NATIVE_ARCHIVE_FILES)
    assert 'os.path.join(native, "LiteRtLm.dll")' in device_runner.RUNNER_SCRIPT
    native = "C:\\w\\native"
    libs = [{"path": f"{native}\\{n}"} for n in NATIVE_ARCHIVE_FILES]
    assert npu_intel.library_problem(libs, native) is None


def test_every_signature_needs_its_own_npu_context(tmp_path, native):
    from npu_fakes import npu_log

    # Every signature initialised, one OpenVINO NPU context short.
    log = npu_log({"kind": "texts"}).replace("Using Intel OpenVINO device: NPU\n", "", 1)
    failure = _one_side(tmp_path, native, runtime_log={"candidate": log})
    assert "no NPU context initialised after the dispatch of ['encoder_1x128']" in failure


def test_an_extra_context_of_one_signature_does_not_cover_another(tmp_path, native):
    from npu_fakes import npu_log

    # encoder_1x512 initialised but not on the NPU; encoder_1x256 opened two NPU contexts:
    # the count matches, the signatures do not.
    log = npu_log({"kind": "texts"})
    blocks = log.split("INFO: [dispatch_delegate.cc:128] ")
    fallback = "DispatchDelegate::Initialize encoder_1x512\nINFO: XNNPACK CPU\n"
    extra = (
        "INFO: [invocation_context.cc:293] Using Intel OpenVINO device: NPU\n"
        "INFO: [invocation_context.cc:402] Openvino InvocationContext Initialize SUCCESS\n"
    )
    rebuilt = []
    for block in blocks[1:]:
        if block.startswith("DispatchDelegate::Initialize encoder_1x512"):
            block = fallback
        elif block.startswith("DispatchDelegate::Initialize encoder_1x256"):
            block = block + extra
        rebuilt.append("INFO: [dispatch_delegate.cc:128] " + block)
    log = "".join(rebuilt)
    assert log.count("Using Intel OpenVINO device: NPU") == 4
    failure = _one_side(tmp_path, native, runtime_log={"candidate": log})
    assert "['encoder_1x512']" in failure


def test_the_runner_lists_archive_named_libraries_wherever_they_were_loaded(tmp_path):
    ns = runner_namespace()
    native = str(tmp_path / "native")
    watched = {"dxil.dll"}
    assert ns["watched_library"](str(tmp_path / "native" / "x.dll"), native, watched)
    assert ns["watched_library"]("/sys/DXIL.dll", native, watched)
    assert ns["watched_library"]("/sys/openvino_x.dll", native, watched)
    assert not ns["watched_library"]("/sys/kernel32.dll", native, watched)
