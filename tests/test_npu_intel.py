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

    box = WindowsBox(SshTarget("box"), transport=None)  # type: ignore[arg-type]
    assert says in (box.python_problem(dataclasses.replace(PTL_FACTS, **change)) or "")
    assert box.python_problem(PTL_FACTS) is None


def test_a_box_without_psexec_or_a_desktop_is_refused_by_name():
    import dataclasses

    box = WindowsBox(SshTarget("box"), transport=None)  # type: ignore[arg-type]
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
        "INFO: [dispatch_delegate.cc:128] DispatchDelegate::Initialize vision_70\n"
        "INFO: [invocation_context.cc:293] Using Intel OpenVINO device: NPU\n"
    )
    assert device_runner.npu_evidence(log) == {
        "intel_npu_contexts": 2,
        "dispatch_signatures": ["encoder_1x128", "vision_70"],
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
    assert "if errorlevel 1" in text.split("spec-base.json")[0]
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
    assert report["device"]["npu"]["intel_npu_contexts"] == 1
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
    assert "did not come from the NPU" in (run.sides["candidate"].failure or "")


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

    box.put = put  # type: ignore[method-assign]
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
