"""What says whether a checkpoint was trained on pictures, read before text or pictures is
chosen: its `litetune.json` `images`, the bundle template `tune` kept beside it, the
`train_config.json` that belongs to it (`null` for a text run) and the model it is of
(`int4_gptq.picture_evidence`). `convert litertlm`, `convert onnx`, the GPTQ step and the tuning
read them one way; a text checkpoint with no picture evidence is read as before pictures.

Nothing runs a model: the GPTQ step's environment declines (`SpecEnv`) or must not be reached.
"""

from __future__ import annotations

import errno
import json
from pathlib import Path
from typing import Any

import pytest
from test_int4_gptq_pictures import (
    _beside,
    _picture_rows,
    _ScriptMustNotRun,
    _spec_of,
    _tuned,
)
from test_lora_int4_gptq import SpecEnv
from test_onnx_convert import (  # noqa: F401 -- the fixtures are used by name
    _checks,
    _detail_of,
    _home_elsewhere,
    _record,
    _request,
    provisions,
    run,
)
from test_onnx_own_layout import SMOL_CONFIG, _smol_checkpoint, own_run  # noqa: F401

from litetune import export, int4_gptq, int4_onnx, int4_tune, llm_images, onnx_convert
from litetune.checks import Outcome
from litetune.events import EventStream
from litetune.llm_images import (
    SMOLVLM2_500M,
    SMOLVLM2_TEMPLATE,
    TEMPLATE_FILE,
    processor_digests,
)
from litetune.onnx_convert import OnnxExportRequest, OnnxExportResult, run_onnx_export

SMOL = SMOLVLM2_500M.model
GEMMA = "google/gemma-3-270m-it"


def _text_rows(tmp_path: Path, n: int = 20) -> Path:
    data = tmp_path / "text" / "rows.jsonl"
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text(
        "".join(json.dumps({"prompt": f"p{i}", "completion": "c"}) + "\n" for i in range(n)),
        encoding="utf-8",
    )
    return data


def _gemma_with_a_cut_record(tmp_path: Path) -> Path:
    """A local text Gemma 3 270M as `tune` leaves it, its litetune.json cut short: valid config,
    no bundle template, a train_config.json saying `images: null`."""
    out = tmp_path / "gemma"
    model = out / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text(
        json.dumps({"model_type": "gemma3_text", "hidden_size": 640, "num_hidden_layers": 18}),
        encoding="utf-8",
    )
    (model / "litetune.json").write_text('{"base_model": "google/gemma-3-27', encoding="utf-8")
    config = {"model_dir": str(model), "images": None, "prompt_mode": "runtime_rendered"}
    (out / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    return model


# ---------------------------------------------------------------------------
# C2-3, N4: a known text family with no picture evidence is read as on main
# ---------------------------------------------------------------------------


def test_a_text_gemma_with_an_unreadable_record_has_no_picture_spec(tmp_path):
    model = _gemma_with_a_cut_record(tmp_path)
    with pytest.raises(ValueError):
        llm_images.image_record(str(model))
    assert int4_gptq.picture_evidence(str(model), GEMMA).of_pictures() == []
    assert int4_gptq.checkpoint_pictures(str(model), GEMMA) is None
    assert int4_gptq.checkpoint_pictures(str(model)) is None


def test_a_text_gemma_with_an_unreadable_record_is_calibrated_as_before(tmp_path):
    model = _gemma_with_a_cut_record(tmp_path)
    env = SpecEnv()
    weights = int4_gptq.run_gptq(
        env,
        str(model),
        int4_gptq.calibration_source(str(model), _text_rows(tmp_path)),
        tmp_path / "work",
        rendering={},
        untie_head=False,
        timeout=None,
        base_model=GEMMA,
    )
    # The step ran (the environment declined, as `SpecEnv` does), on the rows as text.
    assert not weights.unfinished, weights.reason
    assert env.spec["data"] is not None and "images" not in env.spec


def test_convert_litertlm_calibrates_a_text_gemma_with_an_unreadable_record(tmp_path):
    model = _gemma_with_a_cut_record(tmp_path)
    env = SpecEnv()
    request = export.ExportRequest(
        model=str(model),
        base_model=GEMMA,
        output_dir=tmp_path / "out",
        recipes=("dynamic_wi4b32_afp32",),
        gptq=True,
        calibration_data=_text_rows(tmp_path),
        env=env,
    )
    assert request._images_problem is None
    weights = request.int4_weights()
    assert not weights.unfinished, weights.reason
    assert env.spec["data"] is not None and "images" not in env.spec


@pytest.mark.parametrize("evidence", ["template", "config", "base_model"])
def test_an_unreadable_record_beside_picture_evidence_is_refused(tmp_path, evidence):
    model, _ = _tuned(tmp_path, SMOL, template=evidence == "template", beside=None)
    (model / "litetune.json").write_text("{", encoding="utf-8")
    if evidence == "config":
        config = json.loads((model.parent / "train_config.json").read_text(encoding="utf-8"))
        config["images"] = _beside(SMOLVLM2_500M)
        (model.parent / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    base = SMOL if evidence == "base_model" else None
    with pytest.raises(int4_gptq.PictureRecordError, match="its litetune.json could not be read"):
        int4_gptq.checkpoint_pictures(str(model), base)
    weights = int4_gptq.run_gptq(
        _ScriptMustNotRun(),
        str(model),
        int4_gptq.calibration_source(str(model), _picture_rows(tmp_path)),
        tmp_path / "work",
        rendering={},
        untie_head=False,
        timeout=None,
        base_model=base,
    )
    assert weights.unfinished and "its litetune.json could not be read" in str(weights.reason)


def test_an_unreadable_record_beside_a_config_of_pictures_is_refused_by_litertlm(tmp_path):
    model, _ = _tuned(tmp_path, SMOL, template=False)
    (model / "litetune.json").write_text("{", encoding="utf-8")
    images, problem = export._recorded_images(str(model))
    assert images is None and problem is not None
    assert "records the pictures it was trained on" in problem


# ---------------------------------------------------------------------------
# C2-1: the evidence for the three picture models is held together
# ---------------------------------------------------------------------------


def _drop_images(model: Path) -> None:
    sidecar = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    del sidecar["images"]
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")


def test_a_record_that_lost_its_pictures_beside_a_kept_template_and_config_is_refused(tmp_path):
    model, _ = _tuned(tmp_path, SMOL)
    _drop_images(model)
    assert llm_images.image_record(str(model)) is None
    with pytest.raises(int4_gptq.PictureRecordError, match="disagrees on whether") as raised:
        int4_gptq.checkpoint_pictures(str(model))
    said = str(raised.value)
    assert "its litetune.json records no 'images'" in said
    assert f"it keeps {TEMPLATE_FILE}" in said and "the spec of a run on pictures" in said
    weights = int4_gptq.run_gptq(
        _ScriptMustNotRun(),
        str(model),
        int4_gptq.calibration_source(str(model), None),
        tmp_path / "work",
        rendering={},
        untie_head=False,
        timeout=None,
    )
    assert weights.unfinished and "disagrees on whether" in str(weights.reason)
    assert not (tmp_path / "work").exists()


def test_convert_litertlm_does_not_plan_text_for_a_record_that_lost_its_pictures(tmp_path):
    model, _ = _tuned(tmp_path, SMOL)
    _drop_images(model)
    images, problem = export._recorded_images(str(model))
    assert images is None and problem is not None and "disagrees on whether" in problem
    request = export.ExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=("dynamic_wi8_afp32",)
    )
    assert "disagrees on whether" in str(request._images_problem)


def test_a_config_saying_text_beside_a_picture_record_is_refused(tmp_path):
    model, _ = _tuned(tmp_path, SMOL, beside=None)
    with pytest.raises(int4_gptq.PictureRecordError, match="null, as `tune` writes"):
        int4_gptq.checkpoint_pictures(str(model))
    _, problem = export._recorded_images(str(model))
    assert problem is not None and "null, as `tune` writes" in problem


def test_a_picture_record_without_its_kept_template_is_refused(tmp_path):
    model, _ = _tuned(tmp_path, SMOL, template=False)
    with pytest.raises(int4_gptq.PictureRecordError, match=f"it keeps no {TEMPLATE_FILE}"):
        int4_gptq.checkpoint_pictures(str(model))


def test_a_kept_template_beside_a_text_record_is_refused_by_its_base_model(tmp_path):
    # A copy whose record names no model: `--base-model` says it is SmolVLM2's.
    model, _ = _tuned(tmp_path, SMOL, pictures=False, template=True, records=False)
    (model / "litetune.json").write_text(json.dumps({}), encoding="utf-8")
    assert int4_gptq.checkpoint_pictures(str(model)) is None
    with pytest.raises(int4_gptq.PictureRecordError, match="disagrees on whether"):
        int4_gptq.checkpoint_pictures(str(model), SMOL)
    _, problem = export._recorded_images(str(model), SMOL)
    assert problem is not None and "disagrees on whether" in problem
    request = export.ExportRequest(
        model=str(model),
        base_model=SMOL,
        output_dir=tmp_path / "out",
        recipes=("dynamic_wi8_afp32",),
    )
    assert "disagrees on whether" in str(request._images_problem)


def test_a_text_run_of_a_picture_model_is_read_as_text(tmp_path):
    model, _ = _tuned(tmp_path, SMOL, pictures=False)
    assert int4_gptq.checkpoint_pictures(str(model), SMOL) is None
    assert export._recorded_images(str(model), SMOL) == (None, None)


def test_a_copied_picture_checkpoint_with_no_config_beside_it_is_read_from_its_record(tmp_path):
    model, _ = _tuned(tmp_path, SMOL, records=False)
    assert int4_gptq.checkpoint_pictures(str(model)) is not None
    spec = _spec_of(tmp_path, model, _picture_rows(tmp_path))
    assert spec["images"]["template_sha256"] == SMOLVLM2_500M.template_sha256


def test_the_config_images_value_that_is_neither_spec_nor_null_is_refused(tmp_path):
    model, _ = _tuned(tmp_path, SMOL, beside="pictures")
    with pytest.raises(int4_gptq.PictureRecordError, match="neither the spec"):
        int4_gptq.checkpoint_pictures(str(model))


def test_gemma_4_e2bs_picture_checkpoints_are_held_to_this(tmp_path):
    # Its GPTQ calibrates on pictures now (`PictureSpec.gptq_pictures`): a kept template with
    # neither a picture record nor an audio one, beside a config that records none, disagrees.
    model, _ = _tuned(tmp_path, "google/gemma-4-E2B-it", pictures=False, template=True)
    (model / TEMPLATE_FILE).write_text("t", encoding="utf-8")
    assert int4_gptq.picture_evidence(str(model)).spec is llm_images.GEMMA4_E2B
    with pytest.raises(int4_gptq.PictureRecordError, match="disagrees on whether"):
        int4_gptq.checkpoint_pictures(str(model))


def test_a_gemma_4_audio_checkpoint_is_not_read_as_a_disagreeing_picture_one(tmp_path, monkeypatch):
    # `tune` keeps the bundle template beside an audio checkpoint too, and records `audio`, not
    # `images`: that is an audio run's, not a picture run whose record is missing.
    from llm_audio_fixtures import write_audio_checkpoint
    from llm_image_fixtures import pin_template

    pin_template(monkeypatch)
    model = write_audio_checkpoint(tmp_path / "tuned" / "model")
    assert llm_images.template_file(model).is_file()
    evidence = int4_gptq.picture_evidence(str(model))
    assert int4_gptq.picture_evidence_problem(None, evidence) is None
    assert int4_gptq.checkpoint_pictures(str(model)) is None


# ---------------------------------------------------------------------------
# C2-4: a record whose frozen comparison has the wrong shape is a record problem
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field, value", [("changed", 1), ("missing", 1), ("missing", None)])
def test_a_frozen_comparison_of_the_wrong_shape_is_a_problem_not_a_crash(field, value):
    from test_int4_gptq_pictures import _record

    frozen = _record(SMOLVLM2_500M)["frozen"]
    frozen[field] = value
    said = llm_images.frozen_problem(frozen, SMOLVLM2_500M.frozen_prefixes)
    assert said is not None and f"'{field}' is {value!r}, not a list" in said


def _bad_frozen(model: Path, value: Any = 1) -> None:
    sidecar = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    sidecar["images"]["frozen"]["changed"] = value
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")


def test_a_frozen_comparison_of_the_wrong_shape_is_refused_by_every_reader(tmp_path):
    model, _ = _tuned(tmp_path, SMOL)
    _bad_frozen(model)
    with pytest.raises(llm_images.ImageRowError, match="not a list"):
        llm_images.image_record(str(model))
    with pytest.raises(int4_gptq.PictureRecordError, match="not a list"):
        int4_gptq.checkpoint_pictures(str(model))
    images, problem = export._recorded_images(str(model))
    assert images is None and "not a list" in str(problem)
    request = OnnxExportRequest(model=str(model), output_dir=tmp_path / "o", recipes=("int4",))
    assert request.tuning_env is not None
    assert "not a list" in str(onnx_convert.picture_record_refusal(str(model)))


# ---------------------------------------------------------------------------
# C2-2: convert onnx holds a picture record to the files beside it before building
# ---------------------------------------------------------------------------


def _smol_picture_checkpoint(tmp_path: Path) -> Path:
    from test_int4_gptq_pictures import _record as picture_record

    model = _smol_checkpoint(tmp_path)
    (model / "processor_config.json").write_text(
        json.dumps({"image_processor": {"image_mean": [0.5, 0.5, 0.5]}}), encoding="utf-8"
    )
    (model / "tokenizer.json").write_text(json.dumps({"added_tokens": []}), encoding="utf-8")
    (model / "chat_template.jinja").write_text("the checkpoint's", encoding="utf-8")
    (model / TEMPLATE_FILE).write_bytes(SMOLVLM2_TEMPLATE.encode("utf-8"))
    record = picture_record(SMOLVLM2_500M) | {"processor_sha256": processor_digests(model)}
    sidecar = _record(base_model=SMOL, images=record)
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return model


def test_convert_onnx_builds_a_picture_checkpoint_whose_files_are_the_recorded_ones(
    own_run,  # noqa: F811
    tmp_path,
):
    model = _smol_picture_checkpoint(tmp_path)
    assert onnx_convert.picture_record_refusal(str(model)) is None
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()


@pytest.mark.parametrize(
    "name, text",
    [
        ("processor_config.json", '{"image_processor": {"image_mean": [0.4, 0.5, 0.5]}}'),
        ("tokenizer.json", '{"added_tokens": [{"id": 3, "content": "<x>"}]}'),
        (TEMPLATE_FILE, "another template"),
    ],
)
def test_convert_onnx_refuses_a_picture_checkpoint_whose_files_changed(
    own_run,  # noqa: F811
    tmp_path,
    name,
    text,
):
    model = _smol_picture_checkpoint(tmp_path)
    (model / name).write_text(text, encoding="utf-8")
    said = onnx_convert.picture_record_refusal(str(model))
    assert said is not None and name in said
    assert str(model.parent) not in said
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int4-tuned")))
    assert result.outcome is Outcome.UNCHECKED
    assert result.not_attempted == ("fp32", "int4-tuned")
    assert own_run.builds == [] and own_run.modes == []
    assert name in _detail_of(result, onnx_convert.REQUEST_CHECK)


def test_convert_onnx_refuses_a_picture_record_of_the_wrong_shape_rather_than_raise(
    own_run,  # noqa: F811
    tmp_path,
):
    model = _smol_picture_checkpoint(tmp_path)
    _bad_frozen(model)
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int4-tuned")))
    assert result.outcome is Outcome.UNCHECKED
    assert result.not_attempted == ("fp32", "int4-tuned")
    assert "not a list" in _detail_of(result, onnx_convert.REQUEST_CHECK)


def test_convert_onnx_refuses_a_record_that_lost_its_pictures(own_run, tmp_path):  # noqa: F811
    model = _smol_picture_checkpoint(tmp_path)
    _drop_images(model)
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.UNCHECKED
    assert "disagrees on whether" in _detail_of(result, onnx_convert.REQUEST_CHECK)


# ---------------------------------------------------------------------------
# C2-6: the parts script that cannot be written is a check, not an exception
# ---------------------------------------------------------------------------


def test_a_parts_script_the_disk_takes_no_more_of_is_unchecked_and_nothing_attempted(
    own_run,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    from litetune.onnx_own_layout import PARTS_SCRIPT_NAME

    written = Path.write_text

    def full(self, *args, **kwargs):
        if self.name == PARTS_SCRIPT_NAME:
            raise OSError(errno.ENOSPC, "No space left on device")
        return written(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", full)
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path, recipes=("fp32",)))
    assert result.outcome is Outcome.UNCHECKED
    assert result.not_attempted == ("fp32",)
    assert _checks(result)[onnx_convert.PARTS_CHECK] == "could_not_check"
    assert "the script could not be written: OSError" in _detail_of(
        result, onnx_convert.PARTS_CHECK
    )
    assert own_run.builds == []
    assert not any(p.name.startswith(".parts") for p in (tmp_path / "out").iterdir())


# ---------------------------------------------------------------------------
# M1, M2: the callers hand the GPTQ step and the tuning the checkpoint's records and the family
# ---------------------------------------------------------------------------


def _gptq_weights(tmp_path: Path) -> int4_gptq.Int4Weights:
    checkpoint = tmp_path / "gptq" / "checkpoint"
    checkpoint.mkdir(parents=True)
    return int4_gptq.Int4Weights(method=int4_gptq.GPTQ, checkpoint=checkpoint, report={})


def test_convert_litertlm_hands_gptq_and_the_tuning_the_checkpoint_and_base_model(
    tmp_path, monkeypatch
):
    model = _gemma_with_a_cut_record(tmp_path)
    request = export.ExportRequest(
        model=str(model),
        base_model=GEMMA,
        output_dir=tmp_path / "out",
        recipes=("dynamic_wi4b32_afp32",),
        gptq=True,
        calibration_data=_text_rows(tmp_path),
        env=SpecEnv(),
    )
    shadow = str(tmp_path / "repaired")
    object.__setattr__(request, "_exporter_model", shadow)
    seen: dict[str, dict[str, Any]] = {}
    gptq = _gptq_weights(tmp_path)

    def run_gptq(env, model_, source, work, **kwargs):
        seen["gptq"] = {"model": model_, **kwargs}
        return gptq

    def run_tune(env, model_, weights, work, **kwargs):
        seen["tune"] = {"model": model_, **kwargs}
        return weights

    monkeypatch.setattr(int4_gptq, "run_gptq", run_gptq)
    monkeypatch.setattr(int4_tune, "run_tune", run_tune)
    request.int4_tuned_weights()
    for step in ("gptq", "tune"):
        assert seen[step]["model"] == shadow
        assert seen[step]["record_of"] == str(model) != shadow
        assert seen[step]["base_model"] == GEMMA


def test_convert_onnx_hands_gptq_and_the_tuning_its_base_model(tmp_path, monkeypatch):
    model, _ = _tuned(tmp_path, "Qwen/Qwen3-0.6B")
    request = OnnxExportRequest(
        model=str(model), output_dir=tmp_path / "o", recipes=("int4-tuned",), base_model=GEMMA
    )
    result = OnnxExportResult(request=request)
    seen: dict[str, dict[str, Any]] = {}
    gptq = _gptq_weights(tmp_path)

    def run_gptq(env, model_, source, work, **kwargs):
        seen["gptq"] = kwargs
        return gptq

    def run_tune(env, model_, weights, work, **kwargs):
        seen["tune"] = kwargs
        return int4_gptq.unfinished("stop here")

    monkeypatch.setattr(int4_tune, "probe", lambda *a, **k: None)
    monkeypatch.setattr(int4_gptq, "run_gptq", run_gptq)
    monkeypatch.setattr(int4_tune, "run_tune", run_tune)
    # The exporter's 8-bit head, computed in the build environment on the ONNX path.
    monkeypatch.setattr(int4_onnx, "head8", lambda *a, **k: ({"digest": "d" * 64}, None))
    onnx_convert._tuned_int4(request, result, EventStream(echo_json=False), {}, tmp_path / "work")
    assert seen["gptq"]["base_model"] == GEMMA and seen["tune"]["base_model"] == GEMMA


def test_convert_onnx_reads_the_picture_evidence_with_its_base_model(tmp_path):
    # A copy whose record names no model, its template kept: `--base-model` makes it SmolVLM2's,
    # whose records then disagree; the tuning's environment is a picture checkpoint's.
    model, _ = _tuned(tmp_path, SMOL, pictures=False, template=True, records=False)
    (model / "litetune.json").write_text(json.dumps({}), encoding="utf-8")
    plain = OnnxExportRequest(model=str(model), output_dir=tmp_path / "o", recipes=("int4",))
    assert plain.tuning_env is plain.build_env
    named = OnnxExportRequest(
        model=str(model), output_dir=tmp_path / "o", recipes=("int4",), base_model=SMOL
    )
    from litetune import envs

    assert named.tuning_env is envs.EXPORT_VISION
    assert onnx_convert.picture_record_refusal(str(model)) is None
    assert "disagrees on whether" in str(onnx_convert.picture_record_refusal(str(model), SMOL))


def test_a_base_model_of_the_family_by_another_name_is_picture_evidence(tmp_path):
    # A local snapshot of SmolVLM2 given as --base-model: its family, not its id, names it.
    from test_smolvlm2 import SNAPSHOT

    assert llm_images.picture_spec_for(SNAPSHOT) is None
    assert int4_gptq.picture_evidence(str(tmp_path), SNAPSHOT).spec is SMOLVLM2_500M
    assert int4_gptq.picture_evidence(str(tmp_path), GEMMA).spec is None


def test_convert_onnx_reads_the_picture_record_with_its_base_model(own_run, tmp_path):  # noqa: F811
    # A copy whose record names no model, its template kept, named SmolVLM2 by --base-model.
    from test_onnx_convert import _checkpoint

    model = _checkpoint(tmp_path, {"prompt_mode": "runtime_rendered"}, config=SMOL_CONFIG)
    (model / TEMPLATE_FILE).write_bytes(SMOLVLM2_TEMPLATE.encode("utf-8"))
    result = run_onnx_export(_request(model, tmp_path, base_model=SMOL))
    assert result.outcome is Outcome.UNCHECKED
    assert "disagrees on whether" in _detail_of(result, onnx_convert.REQUEST_CHECK)
    assert own_run.builds == []


# ---------------------------------------------------------------------------
# Round 3, 1: the request in tune.json is evidence as train_config.json is
# ---------------------------------------------------------------------------


def _request_records_pictures(tmp_path: Path) -> Path:
    """A SmolVLM2 picture checkpoint that kept its base and tune.json and lost the rest: no
    `images` in its litetune.json, no kept template, no train_config.json. tune.json's request
    still records the split and the `images` `tune` trained with."""
    model, split = _tuned(tmp_path, SMOL, template=False)
    _drop_images(model)
    (model.parent / "train_config.json").unlink()
    report = {
        "request": {"model_dir": str(model), "data": str(split), "images": _beside(SMOLVLM2_500M)}
    }
    (model.parent / "tune.json").write_text(json.dumps(report), encoding="utf-8")
    return model


def test_a_tune_request_that_records_pictures_is_picture_evidence(tmp_path):
    model = _request_records_pictures(tmp_path)
    evidence = int4_gptq.picture_evidence(str(model))
    assert [path.name for path in evidence.beside_pictures()] == ["tune.json"]
    with pytest.raises(int4_gptq.PictureRecordError, match="disagrees on whether") as raised:
        int4_gptq.checkpoint_pictures(str(model))
    assert "the tune.json beside it (its request) records 'images' as the spec" in str(raised.value)


def test_a_tune_request_without_an_images_key_says_nothing(tmp_path):
    model = _request_records_pictures(tmp_path)
    report = json.loads((model.parent / "tune.json").read_text(encoding="utf-8"))
    del report["request"]["images"]
    (model.parent / "tune.json").write_text(json.dumps(report), encoding="utf-8")
    assert int4_gptq.picture_evidence(str(model)).beside == ()
    assert int4_gptq.checkpoint_pictures(str(model)) is None


def test_a_tune_request_whose_pictures_disagree_with_the_record_is_refused(tmp_path):
    model, split = _tuned(tmp_path, SMOL, records=False)
    images = {**_beside(SMOLVLM2_500M), "vision_tokens": 81}
    report = {"request": {"model_dir": str(model), "data": str(split), "images": images}}
    (model.parent / "tune.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(int4_gptq.PictureRecordError, match="records images.vision_tokens 81"):
        int4_gptq.checkpoint_pictures(str(model))


def test_the_gptq_step_does_not_calibrate_a_tune_request_of_pictures_on_text(tmp_path):
    model = _request_records_pictures(tmp_path)
    source = int4_gptq.calibration_source(str(model), None)
    assert source.origin == int4_gptq.FROM_TUNE
    weights = int4_gptq.run_gptq(
        _ScriptMustNotRun(),
        str(model),
        source,
        tmp_path / "work",
        rendering={},
        untie_head=False,
        timeout=None,
    )
    assert weights.unfinished and "disagrees on whether" in str(weights.reason)


def test_convert_litertlm_does_not_plan_text_for_a_tune_request_of_pictures(tmp_path):
    model = _request_records_pictures(tmp_path)
    images, problem = export._recorded_images(str(model))
    assert images is None and "disagrees on whether" in str(problem)
    request = export.ExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=("dynamic_wi8_afp32",)
    )
    assert "disagrees on whether" in str(request._images_problem)


def test_convert_onnx_refuses_a_tune_request_of_pictures(tmp_path):
    model = _request_records_pictures(tmp_path)
    assert "disagrees on whether" in str(onnx_convert.picture_record_refusal(str(model)))


def test_an_unreadable_record_beside_a_tune_request_of_pictures_is_refused(tmp_path):
    model = _request_records_pictures(tmp_path)
    (model / "litetune.json").write_text("{", encoding="utf-8")
    with pytest.raises(int4_gptq.PictureRecordError, match="tune.json beside it"):
        int4_gptq.checkpoint_pictures(str(model))
    _, problem = export._recorded_images(str(model))
    assert "the tune.json beside" in str(problem)


# ---------------------------------------------------------------------------
# Round 3, 2: a text export never opens the records beside the checkpoint
# ---------------------------------------------------------------------------


_DEEP_JSON = "[" * 100_000 + "]" * 100_000


def _gemma_with_deep_records(tmp_path: Path) -> Path:
    """A valid text Gemma 3 270M checkpoint whose tune.json and train_config.json beside it are
    nested past the interpreter's recursion limit."""
    from test_onnx_convert import _checkpoint
    from test_onnx_convert import _record as onnx_record

    model = _checkpoint(tmp_path / "gemma", onnx_record())
    for name in ("tune.json", "train_config.json"):
        (model.parent / name).write_text(_DEEP_JSON, encoding="utf-8")
    return model


def test_a_text_checkpoints_picture_evidence_opens_no_record_beside_it(tmp_path, monkeypatch):
    model = _gemma_with_deep_records(tmp_path)

    def opened(model_: Path) -> Any:
        raise AssertionError(f"the records beside {model_} were read")

    monkeypatch.setattr(int4_gptq, "_tune_records", opened)
    assert int4_gptq.picture_evidence(str(model)).beside == ()
    assert int4_gptq.picture_evidence(str(model), GEMMA).beside == ()
    assert int4_gptq.checkpoint_pictures(str(model), GEMMA) is None
    assert export._recorded_images(str(model), GEMMA) == (None, None)
    assert onnx_convert.picture_record_refusal(str(model), GEMMA) is None


BOLT = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"


@pytest.mark.parametrize("base", [GEMMA])
def test_a_readable_text_checkpoint_of_gemmas_picture_family_opens_no_record(
    tmp_path, monkeypatch, base
):
    # A model whose GPTQ does not calibrate on pictures does not weigh what is beside a
    # readable checkpoint, so it does not open it.
    from test_onnx_convert import _checkpoint
    from test_onnx_convert import _record as onnx_record

    model = _checkpoint(tmp_path / "m", onnx_record(base_model=base))
    for name in ("tune.json", "train_config.json"):
        (model.parent / name).write_text(_DEEP_JSON, encoding="utf-8")

    def opened(model_: Path) -> Any:
        raise AssertionError(f"the records beside {model_} were read")

    monkeypatch.setattr(int4_gptq, "_tune_records", opened)
    for named in (None, base):
        assert int4_gptq.picture_evidence(str(model), named).beside == ()
        assert export._recorded_images(str(model), named) == (None, None)


@pytest.mark.parametrize("base", [BOLT, "google/gemma-4-E2B-it"])
def test_a_readable_text_checkpoint_of_a_gemma_4_picture_model_weighs_its_records(
    tmp_path, monkeypatch, base
):
    # Their GPTQ calibrates on pictures (`PictureSpec.gptq_pictures`), so what is beside a
    # readable checkpoint of theirs is weighed, as for every such model.
    from test_onnx_convert import _checkpoint
    from test_onnx_convert import _record as onnx_record

    model = _checkpoint(tmp_path / "m", onnx_record(base_model=base))
    opened: list[Path] = []

    def records(model_: Path) -> Any:
        opened.append(model_)
        return [], "none beside it"

    monkeypatch.setattr(int4_gptq, "_tune_records", records)
    assert int4_gptq.picture_evidence(str(model)).beside == ()
    assert opened == [model]
    assert int4_gptq.checkpoint_pictures(str(model)) is None


def test_convert_litertlm_int8_of_a_text_checkpoint_with_deep_records_is_planned(tmp_path):
    model = _gemma_with_deep_records(tmp_path)
    request = export.ExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=("dynamic_wi8_afp32",)
    )
    assert request._images_problem is None


def test_convert_onnx_fp32_of_a_text_checkpoint_with_deep_records_builds(run, tmp_path):  # noqa: F811
    model = _gemma_with_deep_records(tmp_path)
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()


def test_records_nested_too_deeply_are_unread_not_a_crash(tmp_path):
    model, _ = _tuned(tmp_path, SMOL)
    for name in ("tune.json", "train_config.json"):
        (model.parent / name).write_text(_DEEP_JSON, encoding="utf-8")
    records, said = int4_gptq._tune_records(model)
    assert records == [] and "nested too deeply" in said
    assert int4_gptq.recorded_paths(str(model))[0] == model.parent
    # Its record and kept template agree; nothing beside it says otherwise.
    assert int4_gptq.checkpoint_pictures(str(model)) is not None


# ---------------------------------------------------------------------------
# Round 3, 3: a record beside the checkpoint that is provably of another is no vote
# ---------------------------------------------------------------------------


def _copied_beside_a_stale_config(tmp_path: Path, *, original: bool = True, **config: Any) -> Path:
    """A SmolVLM2 picture checkpoint copied to /B/model with its record and template; beside it
    a train_config.json of a text run on another checkpoint, /A/model (on this machine when
    `original`), with `config` over it."""
    copied, _ = _tuned(tmp_path / "B", SMOL, records=False)
    other = tmp_path / "A" / "model"
    if original:
        other.mkdir(parents=True)
    stale = {"model_dir": str(other), "images": None, **config}
    (copied.parent / "train_config.json").write_text(json.dumps(stale), encoding="utf-8")
    return copied


def _of_another(model: Path) -> str | None:
    records, _ = int4_gptq._tune_records(model)
    config = next(record for path, record in records if path.name == "train_config.json")
    return int4_gptq._record_of_another(model, config)


def test_a_config_naming_another_checkpoint_on_this_machine_is_no_vote(tmp_path):
    model = _copied_beside_a_stale_config(tmp_path)
    assert "is on this machine and is not" in str(_of_another(model))
    assert int4_gptq.picture_evidence(str(model)).beside == ()
    assert int4_gptq.checkpoint_pictures(str(model)) is not None


def test_a_config_naming_another_base_is_no_vote(tmp_path):
    model = _copied_beside_a_stale_config(tmp_path, original=False, model=GEMMA)
    assert f"is the record of a run on {GEMMA}" in str(_of_another(model))
    assert int4_gptq.picture_evidence(str(model)).beside == ()
    assert int4_gptq.checkpoint_pictures(str(model)) is not None


def test_a_config_whose_checkpoint_moved_is_still_read(tmp_path):
    # The original path is gone and the base is the same: the records moved with the checkpoint.
    model = _copied_beside_a_stale_config(tmp_path, original=False, model=SMOL)
    assert _of_another(model) is None
    assert [path.name for path, _ in int4_gptq.picture_evidence(str(model)).beside] == [
        "train_config.json"
    ]
    with pytest.raises(int4_gptq.PictureRecordError, match="null, as `tune` writes"):
        int4_gptq.checkpoint_pictures(str(model))


def test_a_config_naming_this_checkpoint_by_another_path_is_read(tmp_path):
    model = _copied_beside_a_stale_config(tmp_path, original=False)
    link = tmp_path / "link"
    link.symlink_to(model.parent, target_is_directory=True)
    config = json.loads((model.parent / "train_config.json").read_text(encoding="utf-8"))
    config["model_dir"] = str(link / "model")
    (model.parent / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert _of_another(model) is None


def test_convert_litertlm_and_onnx_take_a_copy_beside_another_checkpoints_config(tmp_path):
    model = _copied_beside_a_stale_config(tmp_path)
    _, problem = export._recorded_images(str(model))
    assert problem is None or "disagrees on whether" not in problem
    refused = onnx_convert.picture_record_refusal(str(model))
    assert refused is None or "disagrees on whether" not in refused


@pytest.mark.parametrize("original", [True, False])
def test_a_text_gemma_with_an_unreadable_record_ignores_a_stale_picture_config(tmp_path, original):
    # On this machine, the config is provably another checkpoint's; gone, nothing proves it, and
    # `--base-model` naming a text family keeps it unread.
    model = _gemma_with_a_cut_record(tmp_path)
    other = tmp_path / "A" / "model"
    if original:
        other.mkdir(parents=True)
    stale = {"model_dir": str(other), "images": _beside(SMOLVLM2_500M)}
    (model.parent / "train_config.json").write_text(json.dumps(stale), encoding="utf-8")
    assert export._recorded_images(str(model), GEMMA) == (None, None)
    assert int4_gptq.checkpoint_pictures(str(model), GEMMA) is None
    # Without `--base-model`, which model it is of is unknown, and the config is read.
    if not original:
        _, problem = export._recorded_images(str(model))
        assert "records the pictures it was trained on" in str(problem)


def test_a_kept_template_opens_the_records_beside_any_checkpoint(tmp_path):
    model, _ = _tuned(tmp_path, "Qwen/Qwen3-0.6B", beside={"vision_tokens": 64})
    assert int4_gptq.picture_evidence(str(model)).beside == ()
    (model / TEMPLATE_FILE).write_text("t", encoding="utf-8")
    beside = int4_gptq.picture_evidence(str(model)).beside
    assert [path.name for path, _ in beside] == ["train_config.json"]


# ---------------------------------------------------------------------------
# Round 3, 4: a record that names no base is read by --base-model's exact id
# ---------------------------------------------------------------------------


def _smol_picture_checkpoint_without_its_base(tmp_path: Path) -> Path:
    model = _smol_picture_checkpoint(tmp_path)
    sidecar = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    del sidecar["base_model"]
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return model


def test_a_record_naming_no_base_is_read_by_the_exact_base_model(tmp_path):
    model = _smol_picture_checkpoint_without_its_base(tmp_path)
    assert llm_images.image_record(str(model), SMOL) is not None
    assert llm_images.checkpoint_spec(str(model), SMOL) is SMOLVLM2_500M
    assert llm_images.checkpoint_spec(str(model)) is llm_images.GEMMA4_E2B
    with pytest.raises(llm_images.ImageRowError, match="names no base model") as raised:
        llm_images.image_record(str(model))
    said = str(raised.value)
    assert "Pass --base-model with the exact id of the model it was tuned from" in said
    assert SMOL in said
    # Gemma 4's own settings are not this model's: no 280-token budget in the refusal.
    assert str(llm_images.GEMMA4_E2B.vision_tokens) not in said
    assert "vision_tokens" not in said


def test_a_record_naming_no_base_is_not_read_by_a_base_model_of_its_family(tmp_path):
    from test_smolvlm2 import SNAPSHOT

    model = _smol_picture_checkpoint_without_its_base(tmp_path)
    assert llm_images.checkpoint_spec(str(model), SNAPSHOT) is llm_images.GEMMA4_E2B
    with pytest.raises(llm_images.ImageRowError, match="names no base model"):
        llm_images.image_record(str(model), SNAPSHOT)


def test_a_record_naming_its_base_is_not_read_by_base_model(tmp_path):
    model = _smol_picture_checkpoint(tmp_path)
    assert llm_images.checkpoint_spec(str(model), "OpenGVLab/InternVL3-1B-hf") is SMOLVLM2_500M
    # A base it names that is no picture model's is not replaced either.
    sidecar = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    (model / "litetune.json").write_text(json.dumps(sidecar | {"base_model": GEMMA}), "utf-8")
    assert llm_images.checkpoint_spec(str(model), SMOL) is llm_images.GEMMA4_E2B


def test_the_gptq_step_reads_a_record_naming_no_base_by_base_model(tmp_path):
    model = _smol_picture_checkpoint_without_its_base(tmp_path)
    built = int4_gptq.checkpoint_pictures(str(model), SMOL)
    assert built is not None and built["vision_tokens"] == SMOLVLM2_500M.vision_tokens
    with pytest.raises(int4_gptq.PictureRecordError, match="names no base model"):
        int4_gptq.checkpoint_pictures(str(model))


def test_convert_litertlm_plans_a_record_naming_no_base_by_base_model(tmp_path):
    model = _smol_picture_checkpoint_without_its_base(tmp_path)
    images, problem = export._recorded_images(str(model), SMOL)
    assert images is not None and problem is None
    request = export.ExportRequest(
        model=str(model),
        base_model=SMOL,
        output_dir=tmp_path / "out",
        recipes=("dynamic_wi8_afp32",),
    )
    assert request._images_problem is None
    assert request._picture is SMOLVLM2_500M
    _, unnamed = export._recorded_images(str(model))
    assert "names no base model" in str(unnamed)


def test_convert_onnx_builds_a_record_naming_no_base_by_base_model(own_run, tmp_path):  # noqa: F811
    model = _smol_picture_checkpoint_without_its_base(tmp_path)
    assert onnx_convert.picture_record_refusal(str(model), SMOL) is None
    said = str(onnx_convert.picture_record_refusal(str(model)))
    assert "names no base model" in said
    assert str(llm_images.GEMMA4_E2B.vision_tokens) not in said
    result = run_onnx_export(_request(model, tmp_path, base_model=SMOL))
    assert result.outcome is Outcome.PASSED, result.as_dict()


def test_a_copied_runs_split_is_still_found_beside_another_checkpoints_record(tmp_path):
    # The split is found as before pictures were: a copied run's records name the original.
    model, split = _tuned(tmp_path / "B", "Qwen/Qwen3-0.6B")
    (tmp_path / "A" / "model").mkdir(parents=True)
    for name in ("tune.json", "train_config.json"):
        record = json.loads((model.parent / name).read_text(encoding="utf-8"))
        inner = record.get("request", record)
        inner["model_dir"] = str(tmp_path / "A" / "model")
        (model.parent / name).write_text(json.dumps(record), encoding="utf-8")
    assert int4_gptq.calibration_source(str(model), None).path == split


def test_gptq_and_the_tuning_render_with_the_base_models_thinking(tmp_path, monkeypatch):
    # A folder with no record: `--base-model` Qwen3.5-4B names the thinking setting its rows are
    # rendered with (`models.trained_thinking`), for both steps on both convert paths.
    model = tmp_path / "custom"
    model.mkdir()
    qwen = "Qwen/Qwen3.5-4B"
    expected = int4_gptq.rendering_of(str(model), None, qwen)
    assert expected != int4_gptq.rendering_of(str(model), None)
    seen: dict[str, dict[str, Any]] = {}
    gptq = _gptq_weights(tmp_path)

    def run_gptq(env, model_, source, work, **kwargs):
        seen["gptq"] = kwargs
        return gptq

    def run_tune(env, model_, weights, work, **kwargs):
        seen["tune"] = kwargs
        return int4_gptq.unfinished("stop here")

    monkeypatch.setattr(int4_tune, "probe", lambda *a, **k: None)
    monkeypatch.setattr(int4_gptq, "run_gptq", run_gptq)
    monkeypatch.setattr(int4_tune, "run_tune", run_tune)
    # The exporter's 8-bit head, computed in the build environment on the ONNX path.
    monkeypatch.setattr(int4_onnx, "head8", lambda *a, **k: ({"digest": "d" * 64}, None))
    request = export.ExportRequest(
        model=str(model),
        base_model=qwen,
        output_dir=tmp_path / "out",
        recipes=("dynamic_wi4b32_afp32",),
        gptq=True,
        calibration_data=_text_rows(tmp_path),
        env=SpecEnv(),
    )
    request.int4_tuned_weights()
    assert seen["gptq"]["rendering"] == expected == seen["tune"]["rendering"]
    seen.clear()
    onnx = OnnxExportRequest(
        model=str(model), output_dir=tmp_path / "o", recipes=("int4-tuned",), base_model=qwen
    )
    onnx_convert._tuned_int4(
        onnx, OnnxExportResult(request=onnx), EventStream(echo_json=False), {}, tmp_path / "w"
    )
    assert seen["gptq"]["rendering"] == expected == seen["tune"]["rendering"]
