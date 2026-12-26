"""`convert onnx` for a Whisper: the request's refusals, how each way the build script ends is
judged, what the probe and build checks say, and what `convert.json` and the summary record.

The build script is answered by `test_stt.built` through `test_stt.FakeSttToolchain`;
`test_stt_litert.ScriptRig` adds the script's stdout.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
from test_stt import built, toolchain, trained, tune
from test_stt_litert import ScriptRig, rig

from litetune import stt_dataset, stt_onnx
from litetune.checks import Check, CheckSet, Outcome

__all__ = ["rig", "toolchain"]  # the fixtures, imported so that pytest finds them here

BASE = "openai/whisper-tiny"


def _onnx(tmp_path: Path, model: str = BASE, **kw: Any) -> stt_onnx.SttOnnxResult:
    return stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model=model, output_dir=tmp_path / "onnx", **kw)
    )


def _cpu(tmp_path: Path, **kw: Any) -> stt_onnx.SttOnnxResult:
    return _onnx(tmp_path, providers=("cpu",), **kw)


def _check(result: stt_onnx.SttOnnxResult, name: str) -> Check:
    return next(c for c in result.checks.checks if c.name == name)


# --- the request ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "said"),
    [
        ({"recipes": ("int2",)}, "--recipe int2: a Whisper is built at fp32, fp16, int8, int4"),
        ({"timeout_s": 0}, "--timeout-s must be at least 1, got 0"),
        ({"model": "google/gemma-3-270m-it"}, "is not a Whisper checkpoint"),
    ],
)
def test_a_request_onnx_cannot_run_is_refused_with_its_reason(tmp_path, kw, said):
    kw.setdefault("model", BASE)
    with pytest.raises(stt_onnx.SttOnnxError, match=said):
        stt_onnx.SttOnnxRequest(output_dir=tmp_path / "onnx", **kw)


def test_every_precision_and_a_one_second_timeout_are_taken(tmp_path):
    request = stt_onnx.SttOnnxRequest(
        model=BASE, output_dir=tmp_path, recipes=stt_onnx.PRECISIONS, timeout_s=1
    )
    assert request.timeout_s == 1 and len(request.variants) == 12


def test_a_checked_onnx_request_cannot_be_changed_afterwards(tmp_path):
    request = stt_onnx.SttOnnxRequest(model=BASE, output_dir=tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.timeout_s = 0


# --- the record and the summary ------------------------------------------------------------------


def _result(tmp_path: Path, **kw: Any) -> stt_onnx.SttOnnxResult:
    request = stt_onnx.SttOnnxRequest(model=BASE, output_dir=tmp_path)
    return stt_onnx.SttOnnxResult(request=request, checks=CheckSet(name="c"), **kw)


def test_the_onnx_record_gives_the_run_time_to_a_tenth_of_a_second(tmp_path):
    assert _result(tmp_path, seconds=12.345).as_dict()["seconds"] == 12.3
    assert _result(tmp_path).as_dict()["seconds"] is None


def test_the_onnx_summary_gives_each_folder_in_mb_and_what_did_not_pass(tmp_path):
    result = _result(tmp_path, limitations=["a note"])
    result.folders["cpu-int4"] = {"path": "onnx/cpu-int4", "bytes": 150_050_100}
    result.checks.add(Check.passed("fine", "all good"))
    result.checks.add(Check.failed("broken", "decoded otherwise"))
    lines = stt_onnx.summarise(result)
    assert lines[0] == "outcome: failed"
    assert lines[1] == "  cpu-int4: onnx/cpu-int4 (150.1 MB)"
    assert "  failed: broken: decoded otherwise" in lines
    assert not any("fine" in line for line in lines)
    assert lines[-1] == "  note: a note"


# --- the checkpoint and the probe clip -----------------------------------------------------------


def test_a_tuned_checkpoint_is_built_for_its_language_and_probed_on_its_first_clip(
    toolchain, tmp_path
):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = built()
    result = _cpu(tmp_path, model=str(tmp_path / "tune"))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    record = json.loads((tmp_path / "onnx" / "convert.json").read_text())
    assert record["language"] == "sw"
    spec = toolchain.specs[-1][1]
    first = stt_dataset.read_split(tmp_path / "prep" / "split.json").train[0]
    assert spec["probe_clip"] == {"id": first.id, "audio": str(first.audio), "sha256": first.sha256}
    assert not any("silence" in t for t in result.limitations)


def test_a_hub_checkpoint_is_built_in_the_default_language(toolchain, tmp_path):
    toolchain.answer = built()
    result = _cpu(tmp_path)
    assert result.language == stt_dataset.DEFAULT_LANGUAGE
    assert toolchain.specs[-1][1]["probe_clip"] is None


def test_an_output_folder_litetune_did_not_write_is_refused_for_onnx(toolchain, tmp_path):
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "notes.txt").write_text("mine")
    with pytest.raises(stt_onnx.SttOnnxError, match="--output-dir"):
        _cpu(tmp_path)
    assert (tmp_path / "onnx" / "notes.txt").read_text() == "mine"


# --- how the build script ends ------------------------------------------------------------------


def test_the_onnx_log_keeps_the_scripts_stdout_and_stderr(rig: ScriptRig, tmp_path):
    rig.stdout = "building cpu-fp32\n"
    rig.returncode, rig.stderr = 1, "Traceback: boom"
    rig.answer = lambda s, spec: {"stage": "build"}
    _cpu(tmp_path)
    log = (tmp_path / "onnx" / stt_onnx.LOG_NAME).read_text()
    assert log == "building cpu-fp32\nTraceback: boom"


def test_a_build_script_that_fails_names_its_stage_and_stderr(rig: ScriptRig, tmp_path):
    rig.returncode, rig.stderr = 1, "Traceback: boom"
    rig.answer = lambda s, spec: {"stage": "build"}
    result = _cpu(tmp_path)
    check = result.checks.checks[-1]
    assert check.name == stt_onnx.FOLDER_CHECK and check.outcome is Outcome.UNCHECKED
    assert check.detail.startswith("the build script ended at its 'build' stage")
    assert check.detail.endswith(": Traceback: boom")
    assert not (tmp_path / "onnx" / "cpu-fp32").exists()


def test_a_build_script_that_fails_without_stderr_says_so(rig: ScriptRig, tmp_path):
    rig.returncode = 1
    rig.answer = lambda s, spec: {"stage": "build"}
    check = _cpu(tmp_path).checks.checks[-1]
    assert check.detail.endswith(": no stderr")


def test_a_build_script_that_exits_0_before_done_keeps_nothing(toolchain, tmp_path):
    whole = built()

    def unfinished(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        answer = whole(script, spec)
        assert answer is not None
        return {**answer, "stage": "probe"}

    toolchain.answer = unfinished
    result = _cpu(tmp_path)
    check = result.checks.checks[-1]
    assert check.name == stt_onnx.FOLDER_CHECK and check.outcome is Outcome.UNCHECKED
    assert "ended at its 'probe' stage" in check.detail
    assert not (tmp_path / "onnx" / "cpu-fp32").exists()
    assert (tmp_path / "onnx" / stt_onnx.LOG_NAME).is_file()


# --- the build and probe checks -----------------------------------------------------------------


def test_a_failed_build_names_the_builders_exit_and_output(toolchain, tmp_path):
    toolchain.answer = built(fail={"cpu-int8"})
    result = _cpu(tmp_path)
    check = _check(result, stt_onnx.BUILD_CHECK.format(variant="cpu-int8"))
    assert check.outcome is Outcome.FAILED
    assert check.detail == "the builder exited 1: boom"


def test_an_fp32_folder_that_decodes_otherwise_names_both_decodes(toolchain, tmp_path):
    toolchain.answer = built(probe_same=False)
    result = _cpu(tmp_path)
    check = _check(result, stt_onnx.PROBE_CHECK.format(variant="cpu-fp32"))
    assert check.detail == "decoded [1, 2] where the float checkpoint decodes [1, 2]"


def test_a_probe_that_decodes_as_the_float_checkpoint_says_how_many_tokens(toolchain, tmp_path):
    toolchain.answer = built()
    result = _cpu(tmp_path)
    check = _check(result, stt_onnx.PROBE_CHECK.format(variant="cpu-int4"))
    assert check.outcome is Outcome.PASSED
    assert check.detail == "loaded and decoded 2 tokens, the float checkpoint's"


def test_folders_for_other_providers_are_noted_as_not_run_here(toolchain, tmp_path):
    toolchain.answer = built()
    result = _onnx(tmp_path, providers=("cpu", "cuda"), recipes=("fp32", "int4"))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    notes = [t for t in result.limitations if "not run here" in t]
    assert notes == [
        "cuda-fp32, cuda-int4 were built and not run here; verify runs them where their "
        "provider is"
    ]


def test_cpu_folders_alone_carry_no_note_about_other_providers(toolchain, tmp_path):
    toolchain.answer = built()
    result = _cpu(tmp_path)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert not any("not run here" in t for t in result.limitations)


def test_building_again_at_fewer_precisions_removes_the_other_folders(toolchain, tmp_path):
    toolchain.answer = built()
    assert _cpu(tmp_path, recipes=("fp32", "int8")).outcome is Outcome.PASSED
    assert (tmp_path / "onnx" / "cpu-fp32" / "genai_config.json").is_file()
    result = _cpu(tmp_path, recipes=("int8",))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert not (tmp_path / "onnx" / "cpu-fp32" / "genai_config.json").exists()
    assert (tmp_path / "onnx" / "cpu-int8" / "genai_config.json").is_file()
    assert list(json.loads((tmp_path / "onnx" / "convert.json").read_text())["folders"]) == [
        "cpu-int8"
    ]


def test_a_library_onnx_run_prints_no_events(toolchain, tmp_path, capsys):
    toolchain.answer = built()
    assert _cpu(tmp_path).outcome is Outcome.PASSED
    captured = capsys.readouterr()
    assert captured.out == "" and "stage_started" not in captured.err
