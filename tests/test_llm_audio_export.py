"""`convert` of a Gemma 4 E2B checkpoint `tune` trained on audio rows.

Driven by `test_export`'s `FakeToolchain`, as `test_llm_images_export` is: the
real repack script reads back a fake bundle whose TOML (`repack_toml`) lists its
sections and whose LlmMetadata text (`metadata_extra`) carries Gemma 4's audio
markers and the sampler. Gemma 4 E2B takes pictures too, so the bundle of a checkpoint
trained on its audio carries the vision tower beside the audio one
(`llm_images.MULTIMODAL_EXPORT_FLAGS`), and is read back for both.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from conftest import buildable_here, mark_provisioned
from llm_audio_fixtures import write_audio_checkpoint
from llm_image_fixtures import TEMPLATE, pin_template, write_checkpoint
from test_export import FAKE_TOML, FakeToolchain
from test_llm_images_export import MULTIMODAL_TOML, VISION_TOML

from litetune import envs, llm_images, models
from litetune import export as export_module
from litetune.checks import Outcome
from litetune.export import REFUSED_SUFFIX, BundleTemplate, ExportRequest, run_export
from litetune.llm_audio import (
    AUDIO_SECTIONS,
    END_OF_AUDIO,
    EXPORT_FLAGS,
    RECORD_KEY,
    START_OF_AUDIO,
)
from litetune.llm_images import TEMPLATE_FILE

AUDIO_TOML = FAKE_TOML + "".join(
    f'\n[[section]]\nmodel_type = "{kind}"\nsection_type = "TFLiteModel"\n'
    f'data_path = "{kind}.tflite"\n'
    for kind in ("audio_encoder_hw", "audio_adapter", "end_of_audio")
)

# SamplerParameters.Type numbers, as `test_llm_images_export` gives them.
SAMPLER_TYPES = {"TOP_K": 1, "TOP_P": 2, "GREEDY": 3}


def _gemma4(start: str | None = START_OF_AUDIO, end: str | None = END_OF_AUDIO) -> str:
    # The picture fields too, which Gemma 4 E2B's bundle carries as its vision tower's.
    fields: dict = {
        "max_num_patches": llm_images.GEMMA4_E2B.max_num_patches,
        "start_of_image_token": {"token_str": llm_images.START_OF_IMAGE},
        "end_of_image_token": {"token_str": llm_images.END_OF_IMAGE},
    }
    if start is not None:
        fields["start_of_audio_token"] = {"token_str": start}
    if end is not None:
        fields["end_of_audio_token"] = {"token_str": end}
    return "llm_model_type: " + json.dumps({"gemma4": fields}) + "\n"


def _sampler(kind: str, k: int = 1) -> str:
    fields = {"type": SAMPLER_TYPES[kind], "k": k, "p": 0.95, "temperature": 1.0}
    return "sampler_params: " + json.dumps(fields) + "\n"


def _checkpoint(tmp_path: Path, template: str = TEMPLATE, **record) -> Path:
    return write_audio_checkpoint(tmp_path / "tuned" / "model", template=template, **record)


def _request(tmp_path: Path, model: Path, **kwargs) -> ExportRequest:
    return ExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=("dynamic_wi8_afp32",), **kwargs
    )


def _refusal(result, name: str = "audio"):
    return next(c for c in result.checks.checks if c.name == name)


@pytest.fixture(autouse=True)
def _pinned(monkeypatch):
    pin_template(monkeypatch)


@pytest.fixture
def toolchain(monkeypatch, tmp_path) -> FakeToolchain:
    """`test_export`'s fake export environment."""
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeToolchain()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    buildable_here(monkeypatch)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


@pytest.fixture
def audio_bundle(toolchain):
    # What the spike's audio bundle declares: TOP_P, k 64 (describe.tuned_A_s0.txt).
    toolchain.repack_toml = MULTIMODAL_TOML
    toolchain.metadata_extra = _gemma4() + _sampler("TOP_P", k=64)
    return toolchain


def test_an_audio_checkpoint_exports_its_audio_encoder_from_its_template(tmp_path, audio_bundle):
    model = _checkpoint(tmp_path)
    request = _request(tmp_path, model)
    assert request.env is envs.EXPORT_VISION
    result = run_export(request)
    (export,) = result.exports
    assert export.ok, export.check.detail
    (call,) = audio_bundle.exports
    # Both encoders: the model takes pictures as well as audio clips.
    assert EXPORT_FLAGS == llm_images.MULTIMODAL_EXPORT_FLAGS
    for flag in EXPORT_FLAGS:
        assert flag in call.argv
    assert "--export_vision_encoder=False" not in call.argv
    assert "--task=image_text_to_text" not in call.argv
    template = f"{models.TEMPLATE_FLAG}={(model / TEMPLATE_FILE).absolute()}"
    assert template in call.argv
    assert sum(a.startswith(models.TEMPLATE_FLAG) for a in call.argv) == 1
    assert sum(a.startswith("--task=") for a in call.argv) == 1
    sections = sorted(
        [
            "audio_adapter",
            "audio_encoder_hw",
            "embedder",
            "end_of_audio",
            "end_of_vision",
            "prefill_decode",
            "vision_adapter",
            "vision_encoder",
        ]
    )
    # Read back for pictures too, at the picture budget the model takes.
    assert export.vision is not None
    assert export.vision["vision_encoder"] is True
    assert export.vision["vision_tokens"] == llm_images.VISION_TOKENS
    assert export.vision["max_num_patches"] == llm_images.GEMMA4_E2B.max_num_patches
    assert export.vision["start_of_image_token"] == llm_images.START_OF_IMAGE
    assert export.vision["end_of_image_token"] == llm_images.END_OF_IMAGE
    assert export.vision["template_sha256"] == hashlib.sha256(TEMPLATE.encode()).hexdigest()
    assert export.audio == {
        "section_types": sections,
        "start_of_audio_token": START_OF_AUDIO,
        "end_of_audio_token": END_OF_AUDIO,
        "sampler": {"type": "TOP_P", "k": 64, "p": 0.95, "temperature": 1.0},
        "template_sha256": hashlib.sha256(TEMPLATE.encode()).hexdigest(),
    }
    assert "takes audio" in export.check.detail
    assert "an application that passes no sampler of its own samples with it" in (
        export.check.detail
    )
    assert export.check.observed["audio"] == export.audio
    assert "takes pictures at 280 soft tokens" in export.check.detail
    report = result.as_dict()
    assert report["exports"][0]["audio"] == export.audio
    assert report["exports"][0]["vision"] == export.vision
    assert report["request"]["audio"]["template_sha256"] == export.audio["template_sha256"]
    assert report["request"]["images"] is None


def test_a_bundle_with_no_sampler_is_recorded_so(tmp_path, audio_bundle):
    audio_bundle.metadata_extra = _gemma4()
    (export,) = run_export(_request(tmp_path, _checkpoint(tmp_path))).exports
    assert export.ok, export.check.detail
    assert export.audio is not None and export.audio["sampler"] is None
    assert "declares a sampler" not in export.check.detail


def test_a_picture_checkpoint_carries_the_audio_tower_of_its_model(tmp_path, toolchain):
    from test_llm_images_export import _gemma4 as image_gemma4

    toolchain.repack_toml = MULTIMODAL_TOML
    toolchain.metadata_extra = image_gemma4()
    model = write_checkpoint(tmp_path / "pictures" / "model")
    result = run_export(_request(tmp_path, model))
    (export,) = result.exports
    assert export.ok, export.check.detail
    (call,) = toolchain.exports
    for flag in EXPORT_FLAGS:
        assert flag in call.argv
    assert export.audio is not None
    assert all(section in export.audio["section_types"] for section in AUDIO_SECTIONS)
    assert export.audio["start_of_audio_token"] == START_OF_AUDIO
    assert export.audio["end_of_audio_token"] == END_OF_AUDIO
    assert export.audio["template_sha256"] == hashlib.sha256(TEMPLATE.encode()).hexdigest()
    report = result.as_dict()
    assert report["exports"][0]["audio"] == export.audio
    # Trained on pictures: the request records no audio of its own.
    assert "audio" not in report["request"]
    assert export.check.observed["audio"] == export.audio


def test_a_text_checkpoint_carries_nothing_of_audio(tmp_path, toolchain):
    model = tmp_path / "text"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "litetune.json").write_text(
        json.dumps({"base_model": "google/gemma-4-E2B-it"}), encoding="utf-8"
    )
    toolchain.repack_toml = AUDIO_TOML
    request = _request(tmp_path, model)
    assert request.env is envs.EXPORT
    result = run_export(request)
    (export,) = result.exports
    assert export.ok, export.check.detail
    (call,) = toolchain.exports
    assert not any(flag in call.argv for flag in EXPORT_FLAGS)
    assert export.audio is None
    assert "audio" not in result.as_dict()["exports"][0]


@pytest.mark.parametrize(
    "flag",
    [
        "--task=text_generation",
        "--export_audio_encoder=False",
        "--export_vision_encoder=True",
        "--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm",
    ],
)
def test_a_callers_setting_of_a_flag_litetune_owns_for_audio_is_refused(tmp_path, flag):
    with pytest.raises(models.FlagRefused, match="trained on audio") as caught:
        _request(tmp_path, _checkpoint(tmp_path), extra_flags=(flag,))
    assert flag in str(caught.value)


def test_a_changed_template_exports_nothing(tmp_path, audio_bundle):
    model = _checkpoint(tmp_path, template="{{ another }}")
    result = run_export(_request(tmp_path, model))
    assert audio_bundle.exports == []
    refused = _refusal(result)
    assert refused.outcome is Outcome.FAILED
    assert "the template changed after `tune`" in refused.detail
    assert "nothing was exported" in refused.detail


def test_an_unreadable_audio_record_exports_nothing(tmp_path, audio_bundle):
    model = _checkpoint(tmp_path)
    data = json.loads((model / "litetune.json").read_text())
    data[RECORD_KEY]["attention"]["padding"]["padding_drift"] = 0.04
    (model / "litetune.json").write_text(json.dumps(data), encoding="utf-8")
    result = run_export(_request(tmp_path, model))
    assert audio_bundle.exports == []
    assert "'audio.attention.padding'" in _refusal(result).detail


def test_a_checkpoint_recording_pictures_and_audio_exports_nothing(tmp_path, audio_bundle):
    model = _checkpoint(tmp_path)
    data = json.loads((model / "litetune.json").read_text())
    pictures = json.loads(
        (write_checkpoint(tmp_path / "other").joinpath("litetune.json")).read_text()
    )
    data[llm_images.RECORD_KEY] = pictures[llm_images.RECORD_KEY]
    (model / "litetune.json").write_text(json.dumps(data), encoding="utf-8")
    result = run_export(_request(tmp_path, model))
    assert audio_bundle.exports == []
    assert "both pictures and audio" in _refusal(result).detail


def test_a_processor_file_that_changed_exports_nothing(tmp_path, audio_bundle):
    model = _checkpoint(tmp_path)
    (model / "processor_config.json").write_text('{"audio_seq_length": 1}', encoding="utf-8")
    result = run_export(_request(tmp_path, model))
    assert audio_bundle.exports == []
    assert "processor_config.json hashes to" in _refusal(result).detail


def test_a_tokenizer_config_that_is_not_json_exports_nothing(tmp_path, audio_bundle):
    model = _checkpoint(tmp_path)
    (model / "tokenizer_config.json").write_text("{not json", encoding="utf-8")
    result = run_export(_request(tmp_path, model))
    assert audio_bundle.exports == []
    assert "processor files could not be compared" in _refusal(result).detail


def test_an_unreadable_record_beside_a_kept_template_names_both_media(tmp_path, audio_bundle):
    model = _checkpoint(tmp_path)
    (model / "litetune.json").write_text("{not json", encoding="utf-8")
    result = run_export(_request(tmp_path, model, base_model="google/gemma-4-E2B-it"))
    assert audio_bundle.exports == []
    refused = _refusal(result, "pictures")
    assert "keeps litetune_bundle_template.jinja" in refused.detail
    assert "pictures or audio" in refused.detail


def test_the_template_override_is_reported_as_litetunes(tmp_path):
    request = _request(tmp_path, _checkpoint(tmp_path))
    said = [c.detail for c in request.plan.checks if models.TEMPLATE_FLAG in c.detail]
    assert said and all("was set by litetune" in d for d in said)


def _refused(tmp_path) -> tuple[str, Path]:
    (export,) = run_export(_request(tmp_path, _checkpoint(tmp_path))).exports
    assert export.check.outcome is Outcome.FAILED
    artifact = Path(export.check.observed["artifact"])
    assert artifact.with_name(artifact.name + REFUSED_SUFFIX).exists()
    assert not artifact.exists()
    assert export.artifact is None
    return export.check.detail, artifact


@pytest.mark.parametrize("missing", AUDIO_SECTIONS)
def test_a_bundle_missing_an_audio_section_is_refused_and_set_aside(
    tmp_path, audio_bundle, missing
):
    audio_bundle.repack_toml = MULTIMODAL_TOML.replace(
        f'model_type = "{missing}"', 'model_type = "aux"'
    )
    detail, _ = _refused(tmp_path)
    assert f"carries no {missing} section, so it cannot take audio" in detail


def test_a_bundle_without_any_audio_section_names_them_all(tmp_path, audio_bundle):
    audio_bundle.repack_toml = VISION_TOML
    detail, _ = _refused(tmp_path)
    assert f"carries no {', '.join(AUDIO_SECTIONS)} section" in detail


def test_an_audio_bundle_without_the_vision_tower_is_refused(tmp_path, audio_bundle):
    audio_bundle.repack_toml = AUDIO_TOML
    detail, _ = _refused(tmp_path)
    assert (
        "carries no vision_encoder, vision_adapter, end_of_vision section, so it cannot take a "
        "picture"
    ) in detail


def test_a_bundle_with_no_section_at_all_is_refused(tmp_path, audio_bundle):
    audio_bundle.repack_toml = FAKE_TOML
    detail, _ = _refused(tmp_path)
    # The audio readback runs first for an audio checkpoint, so the refusal names audio.
    assert "carries no audio_encoder_hw, audio_adapter, end_of_audio section" in detail


@pytest.mark.parametrize(
    ("start", "end", "named"),
    [
        ("<start_of_audio>", END_OF_AUDIO, "'<start_of_audio>'"),
        (START_OF_AUDIO, "<end_of_audio>", "'<end_of_audio>'"),
    ],
)
def test_a_bundle_naming_other_audio_markers_is_refused(tmp_path, audio_bundle, start, end, named):
    audio_bundle.metadata_extra = _gemma4(start=start, end=end)
    detail, _ = _refused(tmp_path)
    assert named in detail and "start and end of audio" in detail


@pytest.mark.parametrize("missing", ["start", "end"])
def test_a_bundle_that_names_no_audio_marker_keeps_the_runtimes_own(
    tmp_path, audio_bundle, missing
):
    audio_bundle.metadata_extra = _gemma4(**{missing: None})
    (export,) = run_export(_request(tmp_path, _checkpoint(tmp_path))).exports
    assert export.ok, export.check.detail
    assert export.audio is not None
    assert export.audio[f"{missing}_of_audio_token"] is None


def test_a_bundle_that_is_not_typed_gemma4_is_refused(tmp_path, audio_bundle):
    # The audio readback runs first for an audio checkpoint.
    audio_bundle.metadata_extra = 'llm_model_type: {"generic_model": {}}\n'
    detail, _ = _refused(tmp_path)
    assert "names no Gemma 4 model type" in detail


def test_the_audio_readback_refuses_a_bundle_not_typed_gemma4(tmp_path):
    # The audio readback on its own, as `run_export` reaches it above.
    carried = BundleTemplate(
        text=TEMPLATE,
        audio={"section_types": list(AUDIO_SECTIONS), "generic_model": {}, "sampler": None},
    )
    record = {"template_sha256": hashlib.sha256(TEMPLATE.encode()).hexdigest()}
    refused, facts = export_module._audio_carried(
        "export", tmp_path / "model.litertlm", record, carried
    )
    assert facts is None and refused is not None
    assert refused.outcome is Outcome.FAILED
    assert "names no Gemma 4 model type" in refused.detail


def test_a_bundle_carrying_another_template_is_refused(tmp_path, audio_bundle):
    audio_bundle.template_embedded = lambda template: "{{ not the trained one }}"
    detail, _ = _refused(tmp_path)
    trained = hashlib.sha256(TEMPLATE.encode()).hexdigest()
    assert f"not the {trained}" in detail


def test_a_bundle_whose_audio_could_not_be_read_back_is_not_handed_on(tmp_path, audio_bundle):
    audio_bundle.repack_script_returncode = 1
    (export,) = run_export(_request(tmp_path, _checkpoint(tmp_path))).exports
    assert export.check.outcome is Outcome.UNCHECKED
    assert "could not be read back" in export.check.detail
    assert export.artifact is None


@pytest.mark.parametrize(
    ("setting", "said"),
    [
        ("template", "the audio was trained with"),
        ("unread", "what it carries for audio could not be read back"),
    ],
)
def test_an_audio_checkpoints_refusal_names_audio(tmp_path, audio_bundle, setting, said):
    if setting == "template":
        audio_bundle.template_embedded = lambda template: "{{ not the trained one }}"
    else:
        audio_bundle.repack_script_returncode = 1
    (export,) = run_export(_request(tmp_path, _checkpoint(tmp_path))).exports
    assert said in export.check.detail
    assert "pictures" not in export.check.detail


def test_a_bundle_is_kept_if_the_optional_repack_fails(tmp_path, audio_bundle):
    audio_bundle.repack_pack_fails = True
    (export,) = run_export(_request(tmp_path, _checkpoint(tmp_path))).exports
    assert export.ok, export.check.detail
    assert export.audio is not None


def test_an_audio_checkpoint_whose_model_cannot_be_named_is_refused_not_read_back_as_e2b(
    tmp_path, audio_bundle
):
    # No base_model in its record and no --base-model: its towers are not held to Gemma 4
    # E2B's, or any model's, by a guess.
    model = _checkpoint(tmp_path)
    record = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    del record["base_model"]
    (model / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    (export,) = run_export(_request(tmp_path, model)).exports
    assert not export.ok
    assert "neither its litetune.json nor --base-model names a model litetune trains on audio" in (
        export.check.detail
    )
    assert export.vision is None
