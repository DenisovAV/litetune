"""int4 by GPTQ, and its tuning, on rows with an audio clip: the rows `tune` trained an audio
checkpoint on, as `test_int4_gptq_pictures` holds the picture path.

Gemma 4's audio models calibrate on their media (`PictureSpec.gptq_pictures`), so an audio
checkpoint of theirs is calibrated on its rows with their clips, its language model given the
clip spliced in by its own audio tower (`picture_rows`), or not calibrated at all.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json

import pytest
from llm_audio_fixtures import write_audio_checkpoint, write_wav
from llm_image_fixtures import pin_template
from test_int4_gptq_pictures import _GEMMA4_BASES, _picture_rows, _tuned

from litetune import int4_gptq, int4_tune, llm_images, tune


@pytest.fixture(autouse=True)
def _pinned(monkeypatch):
    pin_template(monkeypatch)


class _ScriptMustNotRun:
    def run(self, args, *a, **kwargs):
        raise AssertionError("the GPTQ script ran")


def _checkpoint(tmp_path, base="google/gemma-4-E2B-it"):
    model = write_audio_checkpoint(tmp_path / "tuned" / "model")
    record = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    record["base_model"] = base
    (model / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    return model


def _clip_rows(tmp_path, rows=1, text=False):
    data = tmp_path / "elsewhere" / "rows.jsonl"
    clip = write_wav(data.parent / "audio" / "a.wav")
    row = {"prompt": "p", "completion": "c"}
    if not text:
        row |= {
            "audio": "audio/a.wav",
            "audio_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
        }
    data.write_text((json.dumps(row) + "\n") * rows, encoding="utf-8")
    return data


def _spec_of(tmp_path, model, data, **kwargs):
    work = tmp_path / "work"
    with pytest.raises(AssertionError, match="the GPTQ script ran"):
        int4_gptq.run_gptq(
            _ScriptMustNotRun(),
            str(model),
            int4_gptq.calibration_source(str(model), data),
            work,
            rendering={},
            untie_head=False,
            timeout=None,
            **kwargs,
        )
    return json.loads((work / "gptq_spec.json").read_text(encoding="utf-8"))


def _run(tmp_path, model, data, **kwargs):
    return int4_gptq.run_gptq(
        _ScriptMustNotRun(),
        str(model),
        int4_gptq.calibration_source(str(model), data, **kwargs),
        tmp_path / "work",
        rendering={},
        untie_head=False,
        timeout=None,
    )


def test_an_audio_checkpoint_is_not_read_as_a_picture_run_that_lost_its_record(tmp_path):
    # It keeps the bundle template beside it, as a picture run does; its record says audio.
    model = _checkpoint(tmp_path)
    assert llm_images.template_file(model).is_file()
    assert int4_gptq.checkpoint_pictures(str(model)) is None


def test_an_audio_checkpoint_calibrates_on_its_rows_with_their_clips(tmp_path):
    model = _checkpoint(tmp_path)
    expected = tune.audio_script_spec("google/gemma-4-E2B-it")
    assert int4_gptq.checkpoint_audio(str(model)) == expected
    data = _clip_rows(tmp_path)
    gptq = _spec_of(tmp_path, model, data)
    assert gptq["audio"] == expected and gptq["data_dir"] == str(data.parent)
    assert "images" not in gptq and gptq["generate"] is None


def test_an_audio_checkpoint_is_not_calibrated_on_text_rows(tmp_path):
    model = _checkpoint(tmp_path)
    weights = _run(tmp_path, model, _clip_rows(tmp_path, text=True, rows=20))
    assert weights.unfinished
    assert "was trained on audio clips, and the calibration rows" in weights.reason
    assert not (tmp_path / "work").exists()


def test_an_audio_checkpoint_is_not_calibrated_on_rows_with_pictures_and_no_clips(tmp_path):
    model = _checkpoint(tmp_path)
    data = tmp_path / "elsewhere" / "rows.jsonl"
    picture = data.parent / "images" / "a.png"
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b"not a clip")
    row = {
        "prompt": "p",
        "completion": "c",
        "image": "images/a.png",
        "image_sha256": hashlib.sha256(picture.read_bytes()).hexdigest(),
    }
    data.write_text((json.dumps(row) + "\n") * 20, encoding="utf-8")
    weights = _run(tmp_path, model, data)
    assert weights.unfinished
    assert "was trained on audio clips, and the calibration rows" in weights.reason
    assert "carry none" in weights.reason


def test_an_audio_checkpoint_never_asks_for_rows_of_its_own(tmp_path):
    # Even where self-calibration may top up a short file, an audio checkpoint's rows are never
    # topped up with text the model writes, as a picture checkpoint's are not.
    model = _checkpoint(tmp_path)
    gptq = _spec_of(tmp_path, model, _clip_rows(tmp_path), may_generate=True)
    assert gptq["generate"] is None


def test_an_audio_checkpoint_is_not_calibrated_on_rows_it_writes_itself(tmp_path):
    model = _checkpoint(tmp_path)
    weights = _run(tmp_path, model, None, self_generated=True)
    assert weights.unfinished
    assert "rows the model writes itself are text" in weights.reason


def test_an_audio_record_of_another_template_is_refused(tmp_path):
    model = write_audio_checkpoint(tmp_path / "m", trained_template="another template")
    weights = _run(tmp_path, model, _clip_rows(tmp_path))
    assert weights.unfinished
    assert "audio record could not be read" in weights.reason


def test_an_audio_checkpoint_whose_model_cannot_be_named_is_refused_not_calibrated_on_text(
    tmp_path,
):
    model = _checkpoint(tmp_path, base="someone/not-a-model-litetune-knows")
    with pytest.raises(int4_gptq.PictureRecordError, match="records an audio run, and neither"):
        int4_gptq.checkpoint_audio(str(model))
    weights = _run(tmp_path, model, _clip_rows(tmp_path))
    assert weights.unfinished and "records an audio run" in weights.reason


def test_a_checkpoint_of_an_audio_model_whose_record_cannot_be_read_is_refused(tmp_path):
    model = _checkpoint(tmp_path, base="google/gemma-4-E4B-it")
    (model / "litetune.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(int4_gptq.PictureRecordError, match="litetune.json could not be read"):
        int4_gptq.checkpoint_audio(str(model), "google/gemma-4-E4B-it")
    # Named by nothing litetune knows, as well.
    with pytest.raises(int4_gptq.PictureRecordError, match="of no family litetune can name"):
        int4_gptq.checkpoint_audio(str(model))


def test_a_text_checkpoint_whose_record_cannot_be_read_is_calibrated_on_text_as_before(tmp_path):
    model = tmp_path / "qwen"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (model / "litetune.json").write_text("{not json", encoding="utf-8")
    assert int4_gptq.checkpoint_audio(str(model)) is None
    assert int4_gptq.checkpoint_audio(str(model), "Qwen/Qwen3-0.6B") is None


def test_a_checkpoint_of_a_model_without_audio_whose_record_cannot_be_read_is_no_audio_run(
    tmp_path,
):
    model = _checkpoint(tmp_path, base="google/gemma-4-31B-it")
    (model / "litetune.json").write_text("{not json", encoding="utf-8")
    assert int4_gptq.checkpoint_audio(str(model), "google/gemma-4-31B-it") is None


def test_a_text_checkpoint_has_no_audio_spec(tmp_path):
    assert int4_gptq.checkpoint_audio("Qwen/Qwen3-0.6B") is None


@pytest.fixture
def script(tmp_path):
    (tmp_path / "gptq_core.py").write_bytes(int4_gptq.CORE_FILE.read_bytes())
    path = tmp_path / "litetune_gptq.py"
    path.write_text(int4_gptq.gptq_script(), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_litetune_gptq_audio_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_scripts_render_clips_with_trainings_own_source(script):
    assert tune.AUDIO_EXAMPLES_SOURCE in int4_gptq.gptq_script()
    assert tune.AUDIO_EXAMPLES_SOURCE in int4_tune.tune_script()
    assert tune.AUDIO_EXAMPLES_SOURCE in tune._TRAIN_SCRIPT
    assert script.build_audio_examples is not None and script.clip_samples is not None


def test_rows_are_calibrated_with_clips_only_for_an_audio_checkpoint(script):
    rows = [{"prompt": "p", "completion": "c", "audio": "audio/a.wav"}]
    assert script.has_clips({"audio": {"audio_token": "<|audio|>"}}, rows)
    assert not script.has_clips({}, rows)
    assert not script.has_clips({"audio": {}}, [{"prompt": "p", "completion": "c"}])
    assert not script.has_clips({"audio": {}}, None)


def test_clip_rows_are_rendered_by_the_kept_template_as_training_renders_them(
    script, tmp_path, monkeypatch
):
    model = _checkpoint(tmp_path)
    audio = int4_gptq.checkpoint_audio(str(model))
    seen = {}

    def build(tok, processor, rows, data_dir, max_seq_length, template, given):
        seen.update(data_dir=data_dir, template=template, audio=given, rows=rows)
        return [([1, 2], [-100, 2], {})], 2, 2, {"ids": [2]}, [1]

    monkeypatch.setattr(script, "build_audio_examples", build)
    spec = {"model": str(model), "audio": audio, "data_dir": str(tmp_path / "d")}
    examples, terminator, soft = script.audio_examples(spec, None, None, [{"audio": "a"}])
    assert examples == [([1, 2], [-100, 2], {})] and soft == [1]
    assert seen["template"] == llm_images.template_file(model).read_text(encoding="utf-8")
    assert seen["audio"] is audio and seen["data_dir"] == str(tmp_path / "d")


# -- the tuning's host side: given the clips GPTQ calibrated on -------------------------------


class _TuneEnv:
    name = "export-vision"

    def __init__(self):
        self.specs = []

    def run(self, args, timeout=None, **kwargs):
        import subprocess
        from pathlib import Path

        self.specs.append(json.loads(Path(args[2]).read_text(encoding="utf-8")))
        return subprocess.CompletedProcess(args, 1, "", "stopped by the test")


def _tuning_spec(tmp_path, model, data):
    gptq_dir = tmp_path / "gptq"
    (gptq_dir / "checkpoint").mkdir(parents=True)
    (gptq_dir / "gptq.json").write_text("{}", encoding="utf-8")
    gptq = int4_gptq.Int4Weights(
        method=int4_gptq.GPTQ,
        checkpoint=gptq_dir / "checkpoint",
        report_path=gptq_dir / "gptq.json",
        report={},
        calibration=int4_gptq.calibration_source(str(model), data),
    )
    env = _TuneEnv()
    weights = int4_tune.run_tune(
        env, str(model), gptq, tmp_path / "tuned", rendering={}, device_setting=None, timeout=None
    )
    assert weights.unfinished
    return env.specs[0] if env.specs else weights


def test_the_tuning_of_an_audio_checkpoint_is_given_the_clips_gptq_calibrated_on(tmp_path):
    model = _checkpoint(tmp_path)
    data = _clip_rows(tmp_path, rows=20)
    spec = _tuning_spec(tmp_path, model, data)
    assert spec["audio"] == int4_gptq.checkpoint_audio(str(model))
    assert spec["data_dir"] == str(data.parent)
    assert "images" not in spec


def test_an_audio_checkpoint_is_not_tuned_on_text_rows(tmp_path):
    model = _checkpoint(tmp_path)
    weights = _tuning_spec(tmp_path, model, _clip_rows(tmp_path, rows=20, text=True))
    assert isinstance(weights, int4_gptq.Int4Weights)
    assert weights.reason


@pytest.mark.parametrize("base", _GEMMA4_BASES)
def test_the_tuning_of_a_gemma_4_picture_checkpoint_is_given_its_pictures(tmp_path, base):
    model, _ = _tuned(tmp_path, base)
    spec = _tuning_spec(tmp_path, model, _picture_rows(tmp_path, rows=20))
    assert spec["images"] == int4_gptq.checkpoint_pictures(str(model))
    assert spec["images"] is not None and "audio" not in spec
