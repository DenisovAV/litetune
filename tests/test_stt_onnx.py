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
import test_stt
from test_stt import built, toolchain, trained, tune
from test_stt_litert import ScriptRig, rig

from litetune import stt_dataset, stt_litert, stt_onnx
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


# --- one table, and the tuned int4 ---------------------------------------------------------------


def _tuned_cpu(toolchain: Any, tmp_path: Path, **kw: Any) -> stt_onnx.SttOnnxResult:
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = built(**kw)
    return _cpu(tmp_path, model=str(tmp_path / "tune"), recipes=("int8", "int4"))


def test_a_split_prepared_again_since_tune_is_not_calibrated_on(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    record = json.loads((tmp_path / "tune" / stt_dataset.RECORD_NAME).read_text())
    split = Path(record["split"]["path"])
    split.write_text(split.read_text() + "\n")
    toolchain.answer = built()
    with pytest.raises(stt_onnx.SttError, match="is not the split tune trained on") as raised:
        _cpu(tmp_path, model=str(tmp_path / "tune"), recipes=("int8", "int4"))
    # The way out: the split back, or no int4.
    assert "put back the split tune trained on, or leave int4 out of --recipe" in str(raised.value)


def test_calibration_clips_with_no_language_take_the_one_tune_detected(toolchain, tmp_path):
    from test_stt_litert import _relabelled

    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    _relabelled(tmp_path / "tune", "sw")
    toolchain.answer = built()
    result = _cpu(tmp_path, model=str(tmp_path / "tune"), recipes=("int8", "int4"))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    spec = toolchain.specs[-1][1]
    assert {c["language"] for c in spec["calibration"]} == {"en", "sw"}


def test_every_folder_reports_its_table_shared(toolchain, tmp_path):
    toolchain.answer = built()
    result = _cpu(tmp_path)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    for precision in stt_onnx.PRECISIONS:
        check = _check(result, stt_onnx.TABLE_CHECK.format(variant=f"cpu-{precision}"))
        assert check.outcome is Outcome.PASSED
        assert check.detail.endswith("1.0 MB of table removed")
    assert _check(result, stt_onnx.TABLE_CHECK.format(variant="cpu-int8")).detail.startswith(
        "the lookup reads the projection's 8-bit blocks of 32, 0.006 from the table"
    )
    record = json.loads((tmp_path / "onnx" / "convert.json").read_text())
    assert record["graphs"]["cpu-fp32"]["table"]["kind"] == "float"
    # Every file of every folder, by its sha256, for verify to check.
    for name, entry in record["folders"].items():
        assert entry["files"] == stt_dataset.folder_digests(tmp_path / "onnx" / name)
        assert "genai_config.json" in entry["files"]


@pytest.mark.parametrize(
    ("graph", "outcome", "said"),
    [
        (None, Outcome.UNCHECKED, "the script reports no rewrite of this folder"),
        ({}, Outcome.UNCHECKED, "the script reports no rewrite of this folder"),
        ({"error": "ValueError: two"}, Outcome.FAILED, "could not be shared: ValueError: two"),
        ({"table": {}}, Outcome.FAILED, "the rewrite reports no shared table"),
    ],
)
def test_a_folder_whose_table_was_not_shared_is_not_kept(toolchain, tmp_path, graph, outcome, said):
    whole = built()

    def answer(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = whole(script, spec)
        assert out is not None
        if graph is None:
            del out["graphs"]["cpu-int8"]
        else:
            out["graphs"]["cpu-int8"] = graph
        return out

    toolchain.answer = answer
    result = _cpu(tmp_path)
    check = _check(result, stt_onnx.TABLE_CHECK.format(variant="cpu-int8"))
    assert check.outcome is outcome and said in check.detail
    assert not (tmp_path / "onnx" / "cpu-int8").exists()
    # Nothing is probed in a folder whose table is not known to be shared.
    assert not any(
        c.name == stt_onnx.PROBE_CHECK.format(variant="cpu-int8") for c in result.checks.checks
    )


@pytest.mark.parametrize(("head", "said"), [(0.0, False), (None, False), (0.00123, True)])
def test_an_int4_folder_says_how_far_its_float16_head_is_from_the_trained_grid(head, said):
    graph = {
        "int4": {
            "written": [f"w{i}" for i in range(3)],
            "read_back_max_abs": 0.0,
            "head_storage_max_abs": head,
        }
    }
    info = {"weights": 3, "qat": test_stt.TRAINED, "tuning": test_stt.TUNED}
    check = stt_onnx._int4_check("webgpu-int4", graph, info)
    assert check.outcome is Outcome.PASSED
    assert ("up to 0.00123 from the trained int8 grid" in (check.caveat or "")) is said


def test_a_folder_trained_by_an_earlier_convert_says_so():
    graph = {"int4": {"written": [f"w{i}" for i in range(3)], "read_back_max_abs": 0.0}}
    info = {"weights": 3, "qat": test_stt.TRAINED, "tuning": test_stt.TUNED}
    fresh = stt_onnx._int4_check("cpu-int4", graph, info)
    read = stt_onnx._int4_check("cpu-int4", graph, {**info, "cache": {"read": "/c/k"}})
    assert read.detail == (
        fresh.detail + "; trained by an earlier convert of this checkpoint and read back here"
    )


def test_a_tuned_checkpoints_int4_is_its_tuned_weights(toolchain, tmp_path):
    result = _tuned_cpu(toolchain, tmp_path)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    check = _check(result, stt_onnx.INT4_CHECK.format(variant="cpu-int4"))
    assert check.detail == (
        f"{test_stt.ONNX_TUNED_WEIGHTS - 1} weights at int4 blocks of 32 and 1 output projection "
        "at int8 per row, read back within 0; QAT, held-back KL 0.05 -> 0.0125; tuned, held-back "
        "KL 0.02 -> 0.015"
    )
    assert check.caveat is None
    assert not any(
        c.name == stt_onnx.INT4_CHECK.format(variant="cpu-int8") for c in result.checks.checks
    )
    spec = toolchain.specs[-1][1]
    # The clips and settings stt_litert's convert hands its tuning (`test_stt_litert` checks
    # which clips those are).
    assert spec["calibration"]
    train, fit, choose = stt_litert.tuning_clips(tmp_path / "prep" / "split.json")
    assert [c["audio"] for c in spec["calibration"]] == [str(c.audio) for c in train]
    assert spec["tuning"] == stt_litert.tuning_spec(fit, choose)
    # The folder convert litertlm keys the same checkpoint and clips by: one training for both.
    assert result.checkpoint_sha256
    assert spec["int4_cache"] == str(
        stt_litert.int4_cache(
            result.checkpoint_sha256,
            train,
            spec["tuning"],
            result.language,
            processor=stt_dataset.processor_digests(Path(result.checkpoint)),
        )
    )
    record = json.loads((tmp_path / "onnx" / "convert.json").read_text())
    assert record["calibration"]["clips"] == len(spec["calibration"])
    assert record["int4"]["weights"] == test_stt.ONNX_TUNED_WEIGHTS


def test_the_script_is_staged_beside_gptq_core(toolchain, tmp_path):
    staged: list[bool] = []
    whole = built()

    def answer(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        staged.append((Path(spec["result_out"]).parent / "gptq_core.py").is_file())
        return whole(script, spec)

    toolchain.answer = answer
    _cpu(tmp_path)
    assert staged == [True]


@pytest.mark.parametrize(
    ("graph", "info", "said"),
    [
        ({}, None, "the tuned int4 weights were not written into this folder"),
        (
            {"written": ["a"], "read_back_max_abs": 0.0},
            None,
            f"1 weights written, where the tuning made {test_stt.ONNX_TUNED_WEIGHTS}",
        ),
        ({"written": ["a"], "read_back_max_abs": 0.0}, {"weights": 0}, "where the tuning made 0"),
        (
            {"written": [], "read_back_max_abs": 0.0},
            {"weights": 0},
            "0 weights written, where the tuning made 0",
        ),
        (
            {
                "written": [f"w{i}" for i in range(test_stt.ONNX_TUNED_WEIGHTS)],
                "read_back_max_abs": 0.5,
            },
            None,
            "read back 0.5 from their grids",
        ),
        (
            {
                "written": [f"w{i}" for i in range(test_stt.ONNX_TUNED_WEIGHTS)],
                "read_back_max_abs": 1e-7,
            },
            None,
            "read back 1e-07 from their grids",
        ),
        (
            {"written": [f"w{i}" for i in range(test_stt.ONNX_TUNED_WEIGHTS)]},
            None,
            "read back None from their grids",
        ),
    ],
)
def test_an_int4_folder_without_the_tuned_weights_fails(toolchain, tmp_path, graph, info, said):
    whole = built(int4=info)

    def answer(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = whole(script, spec)
        assert out is not None
        if "cpu-int4" in out["graphs"]:
            out["graphs"]["cpu-int4"] = {**out["graphs"]["cpu-int4"], "int4": graph}
        return out

    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = answer
    result = _cpu(tmp_path, model=str(tmp_path / "tune"), recipes=("int4",))
    check = _check(result, stt_onnx.INT4_CHECK.format(variant="cpu-int4"))
    assert check.outcome is Outcome.FAILED and said in check.detail
    assert not (tmp_path / "onnx" / "cpu-int4").exists()


def test_an_int4_the_tuning_declined_passes_with_its_reason(toolchain, tmp_path):
    info = {
        "weights": test_stt.ONNX_TUNED_WEIGHTS,
        "qat": test_stt.TRAINED,
        "tuning": {"tuned": False, "reason": "1.9%"},
    }
    result = _tuned_cpu(toolchain, tmp_path, int4=info)
    check = _check(result, stt_onnx.INT4_CHECK.format(variant="cpu-int4"))
    assert check.outcome is Outcome.PASSED
    assert check.caveat == "int4 not tuned: 1.9%"
    assert "tuned, held-back" not in check.detail
    assert "QAT, held-back KL 0.05 -> 0.0125" in check.detail


@pytest.mark.parametrize("qat", [{"trained": False, "reason": "no lower KL"}, None])
def test_an_int4_qat_did_not_train_passes_with_its_reason(toolchain, tmp_path, qat):
    info: dict[str, Any] = {"weights": test_stt.ONNX_TUNED_WEIGHTS, "tuning": test_stt.TUNED}
    if qat is not None:
        info["qat"] = qat
    result = _tuned_cpu(toolchain, tmp_path, int4=info)
    check = _check(result, stt_onnx.INT4_CHECK.format(variant="cpu-int4"))
    assert check.outcome is Outcome.PASSED
    assert check.caveat == "int4 not trained by QAT: " + (
        "no lower KL" if qat else "QAT did not run"
    )
    assert "QAT, held-back" not in check.detail


def test_int4_without_a_split_keeps_the_builders_rounding_and_says_so(toolchain, tmp_path):
    toolchain.answer = built()
    result = _cpu(tmp_path, recipes=("int4",))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert toolchain.specs[-1][1]["calibration"] == []
    assert result.calibration is None
    assert (
        "int4: no calibration clips (no split recorded by tune): the int4 folders keep the "
        "builder's own rounding of their MatMulNBits and hold the encoder's attention weights and "
        "the output projection rounded to nearest"
    ) in result.limitations
    assert not any(
        c.name == stt_onnx.INT4_CHECK.format(variant="cpu-int4") for c in result.checks.checks
    )
    # Still the int4 folder's weights.
    check = _check(result, stt_onnx.WEIGHTS_CHECK.format(variant="cpu-int4"))
    assert check.outcome is Outcome.PASSED


def test_the_tuning_is_handed_distinct_clips_to_fit_and_to_choose_by(
    toolchain, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        stt_litert, "TUNING", {**stt_litert.TUNING, "fit_rows": 2, "choose_rows": 2}
    )
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = built()
    _cpu(tmp_path, model=str(tmp_path / "tune"), recipes=("int4",))
    tuning = toolchain.specs[-1][1]["tuning"]
    _, fit, choose = stt_litert.tuning_clips(tmp_path / "prep" / "split.json")
    assert len(fit) == len(choose) == 2
    assert [c["audio"] for c in tuning["fit"]] == [str(c.audio) for c in fit]
    assert [c["audio"] for c in tuning["choose"]] == [str(c.audio) for c in choose]


# --- the encoder's attention, the int4 folder's weights, and float16 storage on the CPU ----------


def test_quantized_folders_report_their_attention_and_cpu_ones_float16_storage(toolchain, tmp_path):
    toolchain.answer = built()
    result = _onnx(tmp_path, providers=("cpu", "webgpu"))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    names = {c.name for c in result.checks.checks}
    for provider in ("cpu", "webgpu"):
        check = _check(result, stt_onnx.ATTENTION_CHECK.format(variant=f"{provider}-int8"))
        assert check.detail == (
            "the encoder's 4 attention weights are int8 in blocks of 32, within 0.004 of the "
            "float ones"
        )
        check = _check(result, stt_onnx.ATTENTION_CHECK.format(variant=f"{provider}-int4"))
        assert check.detail == "the encoder's 4 attention weights are int4 in blocks of 32"
        check = _check(result, stt_onnx.WEIGHTS_CHECK.format(variant=f"{provider}-int4"))
        assert check.detail == (
            "the encoder's 20 MatMulNBits 4-bit in blocks of 32, 4 attention weights int4 in "
            "blocks of 32, 2 convolutions float; the decoder's 24 MatMulNBits 4-bit in blocks of "
            "32, the output projection int8 per row, read by the token lookup"
        )
        assert check.observed == test_stt.ONNX_INT4_WEIGHTS
        for precision in ("fp32", "fp16", "int8"):
            assert stt_onnx.WEIGHTS_CHECK.format(variant=f"{provider}-{precision}") not in names
        for precision in ("fp32", "fp16"):
            assert stt_onnx.ATTENTION_CHECK.format(variant=f"{provider}-{precision}") not in names
    check = _check(result, stt_onnx.STORAGE_CHECK.format(variant="cpu-int8"))
    assert check.detail == (
        "25 float tensors stored at float16 and computed at float32, 13.0 MB -> 6.5 MB"
    )
    assert stt_onnx.STORAGE_CHECK.format(variant="cpu-int4") in names
    assert not any(
        stt_onnx.STORAGE_CHECK.format(variant=v) in names
        for v in ("cpu-fp32", "cpu-fp16", "webgpu-int8", "webgpu-int4")
    )
    record = json.loads((tmp_path / "onnx" / "convert.json").read_text())
    assert record["graphs"]["webgpu-int8"]["encoder_attention"]["int8"] == 4
    assert record["graphs"]["webgpu-int4"]["int4_weights"] == test_stt.ONNX_INT4_WEIGHTS


def _replaced(name: str, key: str, value: Any) -> Any:
    whole = built()

    def answer(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = whole(script, spec)
        assert out is not None
        if value is None:
            out["graphs"][name].pop(key, None)
        else:
            out["graphs"][name][key] = value
        return out

    return answer


@pytest.mark.parametrize(
    ("value", "said"),
    [
        (None, "the script reports no int8 attention for this encoder"),
        ({}, "the script reports no int8 attention for this encoder"),
        ({"attention": 4, "int8": 3, "max_moved": 0.0}, "3 of the encoder's 4 attention weights"),
        ({"attention": 0, "int8": 0, "max_moved": 0.0}, "0 of the encoder's 0 attention weights"),
        ({"attention": 4, "int8": 4, "max_moved": 0.5}, "are 0.5 from the float ones, over 0.02"),
        ({"attention": 4, "int8": 4}, "are None from the float ones"),
    ],
)
def test_an_encoder_whose_attention_is_not_int8_is_not_kept(toolchain, tmp_path, value, said):
    toolchain.answer = _replaced("cpu-int8", "encoder_attention", value)
    result = _cpu(tmp_path)
    check = _check(result, stt_onnx.ATTENTION_CHECK.format(variant="cpu-int8"))
    assert check.outcome is Outcome.FAILED and said in check.detail
    assert not (tmp_path / "onnx" / "cpu-int8").exists()
    assert not any(
        c.name == stt_onnx.PROBE_CHECK.format(variant="cpu-int8") for c in result.checks.checks
    )


def _counts(part: str, **changed: Any) -> dict[str, Any]:
    whole = test_stt.ONNX_INT4_WEIGHTS
    return {**whole, part: {**whole[part], **changed}}


@pytest.mark.parametrize(
    ("value", "said"),
    [
        (None, "0 of the encoder's 0 attention weights are int4"),
        ({}, "0 of the encoder's 0 attention weights are int4"),
        (_counts("encoder", attention_int4=3), "3 of the encoder's 4 attention weights are int4"),
        (_counts("encoder", attention=0, attention_int4=0), "0 of the encoder's 0 attention"),
    ],
)
def test_an_int4_encoder_whose_attention_is_not_int4_is_not_kept(toolchain, tmp_path, value, said):
    toolchain.answer = _replaced("cpu-int4", "int4_weights", value)
    result = _cpu(tmp_path)
    check = _check(result, stt_onnx.ATTENTION_CHECK.format(variant="cpu-int4"))
    assert check.outcome is Outcome.FAILED and said in check.detail
    assert not (tmp_path / "onnx" / "cpu-int4").exists()
    assert not any(
        c.name == stt_onnx.PROBE_CHECK.format(variant="cpu-int4") for c in result.checks.checks
    )


HEAD_8 = {"bits": 8, "block_size": 512, "blocks": 1, "K": 384}


@pytest.mark.parametrize(
    ("value", "said"),
    [
        (
            {"encoder": test_stt.ONNX_INT4_WEIGHTS["encoder"]},
            "the script reports no weights of the decoder",
        ),
        (
            _counts("decoder", matmul_int4=23),
            "the decoder holds weights the int4 folder does not: 1 MatMulNBits not 4-bit in "
            "blocks of 32",
        ),
        (
            _counts("encoder", conv_float=0),
            "the encoder holds weights the int4 folder does not: 2 convolutions not float",
        ),
        (
            _counts("encoder", matmul_int4=18, float_matmul=1),
            "the encoder holds weights the int4 folder does not: 2 MatMulNBits not 4-bit in "
            "blocks of 32, 1 MatMul with a float weight",
        ),
        (
            _counts("decoder", float_matmul=3),
            "the decoder holds weights the int4 folder does not: 3 MatMul with a float weight",
        ),
        (
            _counts("decoder", matmul=0, matmul_int4=0),
            "the script reports no weights of the decoder",
        ),
        (
            _counts("decoder", other_dequantize=["conv"]),
            "dequantized weights other than attention ['conv']",
        ),
        (_counts("decoder", float_table=1), "the float token table"),
        (_counts("decoder", head=None), "an output projection None where it is 8-bit"),
        (_counts("decoder", head={**HEAD_8, "bits": 4}), "where it is 8-bit, one block per row"),
        (_counts("decoder", head={**HEAD_8, "blocks": 12}), "where it is 8-bit, one block per row"),
        (_counts("decoder", head=[8, 1]), "where it is 8-bit, one block per row"),
        (
            _counts("decoder", lookups=[]),
            "token lookups [] where one reads the output projection at 8 bits",
        ),
        (
            _counts("decoder", lookups=[{"bits": 4, "reads_head": True}]),
            "where one reads the output projection at 8 bits",
        ),
        (
            _counts("decoder", lookups=[{"bits": 8, "reads_head": False}]),
            "where one reads the output projection at 8 bits",
        ),
        (
            _counts("decoder", lookups=[{"bits": 8, "reads_head": True}] * 2),
            "where one reads the output projection at 8 bits",
        ),
        (_counts("encoder", head=HEAD_8), "the encoder holds weights the int4 folder does not"),
        (
            _counts("encoder", lookups=[{"bits": 8, "reads_head": True}]),
            "an output projection None and token lookups",
        ),
    ],
)
def test_an_int4_folder_with_a_weight_other_than_int4_is_not_kept(toolchain, tmp_path, value, said):
    toolchain.answer = _replaced("cpu-int4", "int4_weights", value)
    result = _cpu(tmp_path)
    check = _check(result, stt_onnx.WEIGHTS_CHECK.format(variant="cpu-int4"))
    assert check.outcome is Outcome.FAILED and said in check.detail
    assert not (tmp_path / "onnx" / "cpu-int4").exists()
    assert not any(
        c.name == stt_onnx.PROBE_CHECK.format(variant="cpu-int4") for c in result.checks.checks
    )


@pytest.mark.parametrize("graph", [{}, {"int4_weights": None}, {"int4_weights": {"encoder": []}}])
def test_a_weights_record_without_the_encoder_fails(graph):
    check = stt_onnx._weights_check("cpu-int4", graph)
    assert check.outcome is Outcome.FAILED
    assert check.detail == "the script reports no weights of the encoder"


def test_an_attention_weight_not_int4_is_named_by_the_weights_check_too():
    check = stt_onnx._weights_check(
        "cpu-int4", {"int4_weights": _counts("encoder", attention_int4=3)}
    )
    assert check.outcome is Outcome.FAILED
    assert check.detail == (
        "the encoder holds weights the int4 folder does not: 1 attention weights not int4 in "
        "blocks of 32"
    )


def test_the_weights_check_names_only_the_kinds_a_part_has():
    check = stt_onnx._weights_check(
        "cpu-int4", {"int4_weights": _counts("encoder", conv=0, conv_float=0)}
    )
    assert check.outcome is Outcome.PASSED
    assert check.detail == (
        "the encoder's 20 MatMulNBits 4-bit in blocks of 32, 4 attention weights int4 in blocks "
        "of 32; the decoder's 24 MatMulNBits 4-bit in blocks of 32, the output projection int8 "
        "per row, read by the token lookup"
    )


@pytest.mark.parametrize(
    ("value", "said"),
    [
        (None, "the script reports no float16 storage for this folder"),
        ({"float32_left": ["encoder:w"]}, "float32 tensors left in the folder: ['encoder:w']"),
        ({}, "the script reports no float16 storage"),
        ({"encoder": {}}, "float32 tensors left in the folder: None"),
    ],
)
def test_a_cpu_folder_that_keeps_float32_tensors_is_not_kept(toolchain, tmp_path, value, said):
    toolchain.answer = _replaced("cpu-int4", "float16_storage", value)
    result = _cpu(tmp_path)
    check = _check(result, stt_onnx.STORAGE_CHECK.format(variant="cpu-int4"))
    assert check.outcome is Outcome.FAILED and said in check.detail
    assert not (tmp_path / "onnx" / "cpu-int4").exists()


@pytest.mark.parametrize("script", ["onnx", "litert"])
def test_the_scripts_import_the_staged_gptq_core_under_pythonsafepath(tmp_path, script):
    import os
    import subprocess
    import sys

    from litetune import int4_gptq

    source = stt_onnx._ONNX_SCRIPT if script == "onnx" else stt_litert._EXPORT_SCRIPT
    head = source.split("\nNEG = ")[0] if script == "onnx" else source.split("\nREFUSED_EXIT = ")[0]
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / int4_gptq.CORE_FILE.name).write_bytes(int4_gptq.CORE_FILE.read_bytes())
    (staged / "script.py").write_text(head + "\nimport gptq_core\nprint(gptq_core.__file__)\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    out = subprocess.run(
        [sys.executable, str(staged / "script.py")],
        cwd=elsewhere,
        env={"PYTHONSAFEPATH": "1", "PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert Path(out.stdout.strip()) == (staged / "gptq_core.py").resolve()


def test_the_onnx_int4_training_goes_where_litetune_device_puts_it(
    toolchain, tmp_path, monkeypatch
):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    toolchain.answer = built()
    result = _cpu(tmp_path, model=str(tmp_path / "tune"), recipes=("int8", "int4"))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert toolchain.specs[-1][1]["training_device"] == "cpu"


@pytest.mark.parametrize("cached", [False, True])
def test_the_onnx_int4_training_refused_on_mps_stops_the_convert_that_must_train(
    toolchain, tmp_path, monkeypatch, cached
):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED

    def refused(probe: Any, environ: Any) -> Any:
        raise stt_litert.devices.MpsMemoryRefused("no room")

    toolchain.probe_device = "mps"
    monkeypatch.setattr(stt_litert.devices, "prepare_mps", refused)
    entry = tmp_path / "cache" / "stt-int4" / "key"
    if cached:
        entry.mkdir(parents=True)
    monkeypatch.setattr(stt_onnx, "int4_cache", lambda *a, **k: entry)

    def child(script: str, spec: dict[str, Any]) -> dict[str, Any]:
        toolchain.returncode = stt_litert.REFUSED_EXIT
        return {"stage": "int4", "training_refused": spec["training_refused"]}

    toolchain.answer = child
    before = len(toolchain.specs)
    with pytest.raises(stt_onnx.SttOnnxError, match="not attempted on mps: no room"):
        _cpu(tmp_path, model=str(tmp_path / "tune"), recipes=("int8", "int4"))
    if not cached:
        assert len(toolchain.specs) == before  # refused before any build
        return
    spec = toolchain.specs[-1][1]
    assert spec["training_device"] is None and toolchain.run_envs[-1] is None
