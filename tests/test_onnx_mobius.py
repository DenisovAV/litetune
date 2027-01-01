"""`convert onnx` for the families mobius builds (`litetune.onnx_mobius`): Gemma 4 E2B, E4B and
31B, and Nemotron 3.5 Bolt E2B and E4B. Driven against `test_onnx_convert`'s stand-in for
`StageEnv.run` (`FakeRun`), which writes the folder `mobius build` wrote for Bolt E2B on
2026-12-24 and answers the quantize and media scripts; the helpers that read that folder are
tested on their own first.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_onnx_convert import (  # noqa: F401
    FEATURE_EXTRACTOR,
    FakeRun,
    _checks,
    _detail_of,
    _home_elsewhere,
    _request,
    provisions,
    quantized_answer,
    write_mobius_folder,
)

from litetune import envs, llm_images, onnx_convert, onnx_mobius
from litetune.checks import Outcome
from litetune.onnx_convert import GENAI_CONFIG, run_onnx_export
from litetune.onnx_mobius import BuilderPath, MobiusPath

FIXTURES = Path(__file__).parent / "fixtures"
# The bundle template Bolt E2B's picture rows train with (`llm_images.TEMPLATE_SHA256`).
BUNDLE_TEMPLATE = (
    FIXTURES / "litert-community-gemma-4-e2b-it-b3ca0d2.chat_template.jinja"
).read_text(encoding="utf-8")
BOLT = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
TRAINED_PART = "'\\n\\n<|image|>\\n\\n'"
AUDIO_CONFIG = {"num_attention_heads": 8, "conv_kernel_size": 5, "attention_context_left": 13}
BOLT_CONFIG: dict[str, Any] = {
    "model_type": "gemma4",
    "text_config": {"model_type": "gemma4_text", "hidden_size": 1536, "num_hidden_layers": 35},
    "vision_config": {"hidden_size": 768},
    "audio_config": AUDIO_CONFIG,
}


def _bolt_mobius() -> MobiusPath:
    exporter = onnx_convert.exporter_for(llm_images.BOLT_E2B.family)
    assert isinstance(exporter, MobiusPath)
    return exporter


def _gemma4_31b() -> MobiusPath:
    exporter = onnx_convert.exporter_for(llm_images.GEMMA4_31B.family)
    assert isinstance(exporter, MobiusPath)
    return exporter


def _bolt(
    tmp_path: Path,
    config: dict[str, Any] | None = None,
    feature_extractor: dict[str, Any] = FEATURE_EXTRACTOR,
) -> Path:
    """A Bolt E2B checkpoint `tune` trained on pictures: its config, the bundle template kept
    beside it, the checkpoint's processor files and the `images` record over them."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(config or BOLT_CONFIG), encoding="utf-8")
    (model / "generation_config.json").write_text("{}", encoding="utf-8")
    (model / "processor_config.json").write_text(
        json.dumps({"feature_extractor": feature_extractor}), encoding="utf-8"
    )
    (model / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<bos>"}), encoding="utf-8"
    )
    (model / "chat_template.jinja").write_text("{{ the checkpoint's own }}", encoding="utf-8")
    (model / llm_images.TEMPLATE_FILE).write_bytes(BUNDLE_TEMPLATE.encode())
    spec = llm_images.BOLT_E2B
    record = {
        "base_model": BOLT,
        "prompt_mode": "runtime_rendered",
        "decision": None,
        llm_images.RECORD_KEY: {
            "vision_tokens": spec.vision_tokens,
            "template_sha256": llm_images.sha256_hex(model / llm_images.TEMPLATE_FILE),
            "processor_sha256": llm_images.processor_digests(model),
            "frozen": {
                "checked": len(spec.frozen_prefixes),
                "per_prefix": {p: 1 for p in spec.frozen_prefixes},
                "changed": [],
                "missing": [],
            },
        },
    }
    (model / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    return model


def _bolt_with_split(tmp_path: Path) -> Path:
    """`_bolt`, and the training split `tune` recorded beside it, its rows with their pictures,
    which GPTQ calibrates a picture checkpoint on."""
    import hashlib

    from litetune import int4_gptq

    model = _bolt(tmp_path)
    (tmp_path / "images").mkdir()
    picture = tmp_path / "images" / "a.png"
    picture.write_bytes(b"\x89PNG picture")
    digest = hashlib.sha256(picture.read_bytes()).hexdigest()
    row = {"prompt": "p", "completion": "c", "image": "images/a.png", "image_sha256": digest}
    split = tmp_path / "train.jsonl"
    split.write_text("".join(json.dumps(row) + "\n" for _ in range(40)), encoding="utf-8")
    (tmp_path / int4_gptq.TRAIN_CONFIG).write_text(
        json.dumps({"model_dir": str(model), "data": str(split)}), encoding="utf-8"
    )
    return model


@pytest.fixture
def run(monkeypatch, provisions) -> FakeRun:  # noqa: F811
    fake = FakeRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _not_passed(result) -> list[tuple[str, str]]:
    every = [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]
    return [(c.name, c.detail) for c in every if c.outcome is not Outcome.PASSED]


def _folder(tmp_path: Path, takes_audio: bool = True, provider: str = "cpu") -> Path:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    config = dict(BOLT_CONFIG)
    if not takes_audio:
        config["audio_config"] = None
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (checkpoint / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "folder"
    out.mkdir()
    write_mobius_folder(out, checkpoint, provider)
    return out


def _edit(folder: Path, change) -> None:
    config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    change(config)
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")


# -- which families, and the command line ------------------------------------------------------


def test_every_gemma_4_spec_is_built_by_mobius_and_no_other_family_is():
    mobius = {s.family for s in onnx_convert.SIZES if isinstance(s.exporter, MobiusPath)}
    assert mobius == {spec.family for spec in llm_images.GEMMA4_SPECS}
    for size in onnx_convert.SIZES:
        if size.family not in mobius:
            assert isinstance(size.exporter, BuilderPath)
    assert isinstance(onnx_convert.exporter_for("gemma-3-text"), BuilderPath)
    assert isinstance(onnx_convert.exporter_for(None), BuilderPath)
    # What each takes is its spec's: 31B takes no audio clips.
    takes = {s.name: s.exporter.takes_audio for s in onnx_convert.SIZES if s.family in mobius}
    assert takes == {
        "gemma-4-E2B": True,
        "gemma-4-E4B": True,
        "gemma-4-31B": False,
        "NVIDIA-Nemotron-3.5-Bolt-E2B": True,
        "NVIDIA-Nemotron-3.5-Bolt-E4B": True,
    }


@pytest.mark.parametrize(
    ("provider", "recipe", "dtype"),
    [
        ("cpu", "fp32", "f32"),
        ("cpu", "fp16", "f32"),
        ("cpu", "int8", "f32"),
        ("cpu", "int4", "f32"),
        ("cuda", "fp32", "f32"),
        ("cuda", "fp16", "f16"),
        ("cuda", "int4", "f16"),
        ("webgpu", "fp32", "f32"),
        ("webgpu", "int8", "f16"),
    ],
)
def test_mobius_exports_from_f32_on_the_cpu_and_for_fp32_and_from_f16_otherwise(
    provider, recipe, dtype
):
    argv = onnx_mobius.mobius_argv(Path("/m"), Path("/o"), provider, recipe)
    assert argv == [
        "mobius",
        "build",
        "--model",
        str(Path("/m")),
        "--output",
        str(Path("/o")),
        "--runtime",
        "ort-genai",
        "--dtype",
        dtype,
        "--ep",
        provider,
    ]


def test_the_builder_s_command_line_is_unchanged_for_a_family_it_builds():
    argv = onnx_convert.recorded_argv("cpu", "int4", "gemma-3-text")
    assert argv[:3] == ["python", "-m", onnx_convert.BUILDER_MODULE]
    recorded = onnx_convert.recorded_argv("cpu", "int4", llm_images.BOLT_E2B.family)
    assert recorded[:2] == ["mobius", "build"] and "<checkpoint>" in recorded


def test_the_quantized_recipes_and_their_bits():
    assert [
        onnx_mobius.quantized_bits(r) for r in ("fp32", "fp16", "int8", "int4", "int4-tuned")
    ] == [None, None, 8, 4, 4]
    assert [onnx_mobius.accuracy_level(p) for p in ("cpu", "webgpu", "cuda")] == [4, 4, 0]


# -- the checkpoint ----------------------------------------------------------------------------


def test_a_checkpoint_mobius_builds_as_its_spec_says_is_not_refused():
    assert onnx_mobius.config_refusal(BOLT_CONFIG, _bolt_mobius()) is None
    no_audio = {**BOLT_CONFIG, "audio_config": None}
    assert onnx_mobius.config_refusal(no_audio, _gemma4_31b()) is None


def test_a_checkpoint_without_its_towers_is_refused():
    no_vision = {**BOLT_CONFIG, "vision_config": None}
    assert "no vision_config" in (onnx_mobius.config_refusal(no_vision, _bolt_mobius()) or "")
    no_audio = {**BOLT_CONFIG, "audio_config": None}
    said = onnx_mobius.config_refusal(no_audio, _bolt_mobius()) or ""
    assert "takes audio clips" in said and "null" in said
    said = onnx_mobius.config_refusal(BOLT_CONFIG, _gemma4_31b()) or ""
    assert "takes no audio clips" in said and "set" in said


@pytest.mark.parametrize("key", sorted(AUDIO_CONFIG))
def test_an_audio_tower_mobius_would_not_build_as_configured_is_refused_with_its_source(key):
    config = {**BOLT_CONFIG, "audio_config": {**AUDIO_CONFIG, key: AUDIO_CONFIG[key] + 1}}
    said = onnx_mobius.config_refusal(config, _bolt_mobius()) or ""
    assert f"{key} {AUDIO_CONFIG[key] + 1}" in said
    assert "_gemma4_audio.py:31-39" in said and "gemma4.py:3305-3309" in said


def test_convert_refuses_such_a_checkpoint_before_anything_is_built(run, tmp_path):
    config = {**BOLT_CONFIG, "audio_config": {**AUDIO_CONFIG, "conv_kernel_size": 3}}
    result = run_onnx_export(_request(_bolt(tmp_path, config), tmp_path))
    assert result.outcome is not Outcome.PASSED
    assert "conv_kernel_size 3" in " ".join(d for _, d in _not_passed(result))
    assert not [c for c in run.calls if c["argv"][:2] == ["mobius", "build"]]
    assert not (tmp_path / "out" / "cpu-fp32").exists()


# -- genai_config.json -------------------------------------------------------------------------


def test_the_edits_cap_the_length_and_leave_the_speech_model_of_a_model_that_takes_audio(
    tmp_path,
):
    folder = _folder(tmp_path)
    speech = json.loads((folder / GENAI_CONFIG).read_text())["model"]["speech"]
    edits = onnx_mobius.edit_genai_config(folder, takes_audio=True)
    assert edits == {"search.max_length": {"was": 131072, "now": 4096}}
    config = json.loads((folder / GENAI_CONFIG).read_text())
    assert config["search"]["max_length"] == 4096
    assert config["model"]["speech"] == speech


def test_a_model_that_takes_no_audio_gets_a_speech_block_naming_no_processor(tmp_path):
    # onnxruntime-genai 0.20.0's gemma4 processor opens speech.config_filename unless it is "".
    folder = _folder(tmp_path, takes_audio=False)
    assert "speech" not in json.loads((folder / GENAI_CONFIG).read_text())["model"]
    edits = onnx_mobius.edit_genai_config(folder, takes_audio=False)
    assert edits["model.speech"] == {"config_filename": ""}
    assert json.loads((folder / GENAI_CONFIG).read_text())["model"]["speech"] == {
        "config_filename": ""
    }
    assert onnx_mobius.folder_problem(folder, takes_audio=False) is None


@pytest.mark.parametrize("provider", ["cuda", "webgpu"])
def test_a_picture_only_gpu_folder_still_opens_on_one_provider_after_the_edits(tmp_path, provider):
    # The speech block the edits write names no graph, so no session is opened for it.
    folder = _folder(tmp_path, takes_audio=False, provider=provider)
    assert onnx_convert.provider_of(folder) == provider
    onnx_mobius.edit_genai_config(folder, takes_audio=False)
    assert onnx_convert.provider_of(folder) == provider
    assert "speech" not in (onnx_convert.session_providers(folder) or {})


def test_the_folder_mobius_writes_takes_what_the_checkpoint_takes(tmp_path):
    assert onnx_mobius.folder_problem(_folder(tmp_path), takes_audio=True) is None


def test_a_folder_typed_as_text_only_is_a_problem(tmp_path):
    folder = _folder(tmp_path)
    _edit(folder, lambda c: c["model"].update(type="gemma4_text"))
    said = onnx_mobius.folder_problem(folder, takes_audio=True) or ""
    assert "'gemma4_text'" in said and "without its vision and speech models" in said


def test_a_folder_without_the_speech_model_a_checkpoint_takes_is_a_problem(tmp_path):
    folder = _folder(tmp_path)
    _edit(folder, lambda c: c["model"].pop("speech"))
    assert "names no speech graph" in (onnx_mobius.folder_problem(folder, True) or "")


def test_a_speech_graph_in_a_folder_for_a_model_without_audio_is_a_problem(tmp_path):
    folder = _folder(tmp_path)  # one with a speech model, checked as 31B's
    said = onnx_mobius.folder_problem(folder, takes_audio=False) or ""
    assert "names a speech graph" in said


def test_a_graph_named_and_not_written_is_a_problem(tmp_path):
    folder = _folder(tmp_path)
    (folder / "vision_encoder" / "model.onnx").unlink()
    said = onnx_mobius.folder_problem(folder, True) or ""
    assert "vision_encoder/model.onnx" in said and "wrote none" in said


def test_the_picture_processor_is_held_to_the_trained_budget(tmp_path):
    folder = _folder(tmp_path)
    spec = llm_images.BOLT_E2B
    assert onnx_mobius.image_processor_problem(folder, spec) is None
    (tmp_path / "other").mkdir()
    write_mobius_folder(tmp_path / "other", tmp_path / "checkpoint", "cpu", soft_tokens=560)
    said = onnx_mobius.image_processor_problem(tmp_path / "other", spec) or ""
    assert "[16, 560, 3]" in said and f"[16, {spec.vision_tokens}, 3]" in said


def test_the_audio_features_are_held_to_the_checkpoint_s(tmp_path):
    folder = _folder(tmp_path)
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "processor_config.json").write_text(
        json.dumps({"feature_extractor": FEATURE_EXTRACTOR}), encoding="utf-8"
    )
    assert onnx_mobius.audio_processor_problem(folder, checkpoint) is None
    (checkpoint / "processor_config.json").write_text(
        json.dumps({"feature_extractor": {**FEATURE_EXTRACTOR, "hop_length": 320}}),
        encoding="utf-8",
    )
    said = onnx_mobius.audio_processor_problem(folder, checkpoint) or ""
    assert "hop_length_ms 10.0 (the checkpoint's: 20.0)" in said


def test_a_feature_setting_the_checkpoint_does_not_name_cannot_be_compared(tmp_path):
    # Both sides leaving preemphasis out is not a match: transformers and the runtime would each
    # take their own default, which nothing compares.
    folder = _folder(tmp_path)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    without = {k: v for k, v in FEATURE_EXTRACTOR.items() if k != "preemphasis"}
    (checkpoint / "processor_config.json").write_text(
        json.dumps({"feature_extractor": without}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="names no preemphasis"):
        onnx_mobius.audio_processor_problem(folder, checkpoint)


# -- the chat template -------------------------------------------------------------------------


def test_the_folder_template_is_the_trained_one_with_its_picture_part_bare():
    written = onnx_mobius.folder_template(BUNDLE_TEMPLATE, _bolt_mobius())
    assert TRAINED_PART not in written
    assert written == BUNDLE_TEMPLATE.replace(TRAINED_PART, "'<|image|>'")
    # The audio part is the bundle's own, which the runtime wraps (`AUDIO_WRAP`).
    assert written.count("'<|audio|>'") == BUNDLE_TEMPLATE.count("'<|audio|>'") == 1


@pytest.mark.parametrize("times", [0, 2])
def test_a_template_that_does_not_write_the_trained_part_once_is_not_edited(times):
    template = "{{ x }}" + TRAINED_PART * times
    with pytest.raises(ValueError, match=f"{times} times, not once"):
        onnx_mobius.folder_template(template, _bolt_mobius())


# -- int8 and int4 -----------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [8, 4])
def test_the_quantized_graphs_as_read_back_pass(bits):
    assert onnx_mobius.quant_problem(quantized_answer(bits), bits) is None
    said = onnx_mobius.quant_said(quantized_answer(bits), bits)
    assert "2 tables as 8-bit GatherBlockQuantized" in said


def _broken(bits: int, graph: str, **fields: Any) -> dict[str, Any]:
    answer = quantized_answer(bits)
    answer["graphs"][graph].update(fields)
    return answer


@pytest.mark.parametrize(
    ("bits", "answer", "said"),
    [
        (8, _broken(8, "decoder", float_matmul=1), "keep a float weight"),
        (8, _broken(8, "embedding", blocks=[32, 64]), "blocks of [32, 64]"),
        (4, _broken(4, "decoder", matmulnbits={"4": 276}), "the one output projection 8"),
        (8, _broken(8, "decoder", matmulnbits={"8": 275, "4": 1}), "not 8 alone"),
        (8, _broken(8, "decoder", lm_head_bits=4), "output projection is at 4 bits"),
        (4, _broken(4, "decoder", four_bit_without_zero_points=3), "have no zero points"),
        (8, _broken(8, "embedding", float_gather=1), "read a float table"),
        (8, _broken(8, "embedding", gather_block_quantized={"4": 2}), "not 8"),
        (8, _broken(8, "embedding", matmulnbits={"4": 1}), "MatMulNBits are at"),
        (8, {"graphs": {"decoder": {}}}, "does not read back the decoder and embedding"),
    ],
)
def test_quantized_graphs_that_are_not_the_recipe_are_a_problem(bits, answer, said):
    assert said in (onnx_mobius.quant_problem(answer, bits) or "")


# -- media ids ---------------------------------------------------------------------------------


def test_the_media_check_passes_on_same_ids_for_what_the_model_takes():
    ok = {"ok": True, "picture": {"same": True}, "audio": {"same": True}}
    assert onnx_mobius.media_problem(ok, True) == (None, True)
    assert onnx_mobius.media_problem({"ok": True, "picture": {"same": True}}, False) == (
        None,
        True,
    )


def test_the_media_check_fails_on_ids_that_differ_and_is_unchecked_when_the_harness_broke():
    differ = {"ok": True, "picture": {"same": True}, "audio": {"same": False, "og": [1]}}
    problem, about_folder = onnx_mobius.media_problem(differ, True)
    assert about_folder and "audio prompt ids" in (problem or "")
    problem, about_folder = onnx_mobius.media_problem({"ok": True, "picture": {}}, False)
    assert not about_folder and "does not say how the picture ids compared" in (problem or "")
    stopped = {"ok": False, "phase": "hf_processor", "reason": "no"}
    assert onnx_mobius.media_problem(stopped, True)[1] is False
    assert onnx_mobius.media_problem({**stopped, "phase": "og_load"}, True)[1] is True


def test_the_media_spec_wraps_a_picture_only_where_the_folder_keeps_the_checkpoint_s_template(
    tmp_path,
):
    exporter = _bolt_mobius()
    trained = onnx_mobius.media_spec(tmp_path, tmp_path, exporter, "t", tmp_path / "a", tmp_path)
    assert trained["picture_wrap"] == ["", ""] and trained["audio_wrap"] == ["\n\n", "\n\n"]
    own = onnx_mobius.media_spec(tmp_path, tmp_path, exporter, None, tmp_path / "a", tmp_path)
    assert own["picture_wrap"] == ["\n\n", "\n\n"] and own["audio"] is True


# -- convert, end to end -----------------------------------------------------------------------


def test_a_bolt_picture_checkpoint_is_built_by_mobius_with_the_trained_template(run, tmp_path):
    model = _bolt(tmp_path)
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, _not_passed(result)
    builds = [c["argv"] for c in run.calls if c["argv"][:2] == ["mobius", "build"]]
    assert [b[b.index("--ep") + 1] for b in builds] == ["cpu", "webgpu"]
    assert all(b[b.index("--dtype") + 1] == "f32" for b in builds)
    assert all(b[b.index("--model") + 1] == str(model.absolute()) for b in builds)
    # Nothing ran the builder or quantized a float recipe.
    assert not run.builds and not run.quantize_specs
    folder = tmp_path / "out" / "cpu-fp32"
    template = (folder / "chat_template.jinja").read_text(encoding="utf-8")
    assert template == BUNDLE_TEMPLATE.replace(TRAINED_PART, "'<|image|>'")
    config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    assert config["search"]["max_length"] == 4096
    assert config["model"]["speech"]["config_filename"] == "audio_feature_extraction.json"
    # The probe renders with the trained template; the media check is handed it.
    assert run.probe_specs[0]["template"] == BUNDLE_TEMPLATE
    assert run.media_specs[0]["template"] == BUNDLE_TEMPLATE
    assert run.media_specs[0]["audio"] is True
    checks = _checks(result)
    assert "onnx mobius folder cpu-fp32" in checks and "onnx media cpu-fp32" in checks
    report = json.loads((folder / onnx_convert.REPORT_NAME).read_text(encoding="utf-8"))
    builder = report["builder"]
    assert builder["exporter"] == "mobius" and builder["commit"] == onnx_mobius.MOBIUS_COMMIT
    assert builder["argv"][:2] == ["mobius", "build"]
    limitations = " ".join(report["limitations"])
    assert "gemma4_multimodal_processor.cpp:219" in limitations
    assert "stay in float" in limitations


def test_every_session_of_a_bolt_webgpu_folder_adds_up_in_float32(run, tmp_path):
    result = run_onnx_export(_request(_bolt(tmp_path), tmp_path, recipes=("fp16",)))
    assert result.outcome is Outcome.PASSED, _not_passed(result)
    config = json.loads((tmp_path / "out" / "webgpu-fp16" / GENAI_CONFIG).read_text("utf-8"))
    sessions = {
        name: section["session_options"]["provider_options"]
        for name, section in config["model"].items()
        if isinstance(section, dict) and "session_options" in section
    }
    assert set(sessions) == {"decoder", "embedding", "vision", "speech"}
    for options in sessions.values():
        assert options == [{"webgpu": {"enableMatmulFp32Accumulation": "1"}}]
    detail = next(
        c.detail
        for e in result.exports
        for c in e.checks.checks
        if c.name == "onnx webgpu accumulation webgpu-fp16"
    )
    assert "decoder, embedding, vision, speech:" in detail


def test_the_int8_recipe_is_quantized_after_the_float_export(run, tmp_path):
    result = run_onnx_export(_request(_bolt(tmp_path), tmp_path, recipes=("int8",)))
    assert result.outcome is Outcome.PASSED, _not_passed(result)
    assert [(s["bits"], s["block"], s["accuracy_level"]) for s in run.quantize_specs] == [
        (8, 32, 4),
        (8, 32, 0),
        (8, 32, 4),
    ]
    assert all(s["vocab_size"] == 262144 for s in run.quantize_specs)
    said = _detail_of(result, "onnx quantize cpu-int8")
    assert "276 at 8 bits" in said
    report = json.loads(
        (tmp_path / "out" / "cpu-int8" / onnx_convert.REPORT_NAME).read_text(encoding="utf-8")
    )
    assert report["builder"]["quantized_bits"] == 8
    assert "GatherBlockQuantized pass" in " ".join(report["limitations"])


def test_a_quantization_that_left_a_float_weight_publishes_nothing(run, tmp_path):
    run.quantize_answer = _broken(4, "decoder", float_matmul=2)
    result = run_onnx_export(_request(_bolt(tmp_path), tmp_path, recipes=("int4",)))
    assert result.outcome is not Outcome.PASSED
    failed = dict(_not_passed(result))
    assert "keep a float weight" in failed["onnx quantize cpu-int4"]
    assert not (tmp_path / "out" / "cpu-int4").exists()


def test_a_folder_whose_picture_ids_are_not_the_trained_ones_publishes_nothing(run, tmp_path):
    run.media_answer = {
        "ok": True,
        "picture": {"same": False, "og": [1, 2], "hf": [1, 3]},
        "audio": {"same": True},
    }
    result = run_onnx_export(_request(_bolt(tmp_path), tmp_path))
    assert result.outcome is not Outcome.PASSED
    assert "picture prompt ids" in dict(_not_passed(result))["onnx media cpu-fp32"]
    assert not (tmp_path / "out" / "cpu-fp32").exists()


def test_a_folder_mobius_typed_without_its_towers_publishes_nothing(run, tmp_path):
    def text_only(out: Path) -> None:
        _edit(out, lambda c: c["model"].update(type="gemma4_text"))

    run.on_mobius = text_only
    result = run_onnx_export(_request(_bolt(tmp_path), tmp_path))
    assert result.outcome is not Outcome.PASSED
    assert "'gemma4_text'" in dict(_not_passed(result))["onnx mobius folder cpu-fp32"]
    assert not run.media_specs


def test_a_folder_whose_audio_features_are_not_the_checkpoint_s_publishes_nothing(run, tmp_path):
    model = _bolt(tmp_path, feature_extractor={**FEATURE_EXTRACTOR, "mel_floor": 1e-5})
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is not Outcome.PASSED
    said = dict(_not_passed(result))["onnx mobius folder cpu-fp32"]
    assert "mel_floor 0.001 (the checkpoint's: 1e-05)" in said
    assert not run.media_specs


def test_mobius_exiting_non_zero_fails_the_build(run, tmp_path):
    run.mobius_returncode = 2
    result = run_onnx_export(_request(_bolt(tmp_path), tmp_path))
    assert result.outcome is not Outcome.PASSED
    assert "mobius exited 2: mobius said no" in dict(_not_passed(result))["onnx build cpu-fp32"]


def test_a_graph_still_named_after_the_checkpoint_s_path_publishes_nothing(run, tmp_path):
    model = _bolt(tmp_path)
    run.graph_names_answer = {
        "ok": True,
        "names": {
            "decoder/model.onnx": f"{model.absolute()}/decoder",
            "embedding/model.onnx": "model/embedding",
            "vision_encoder/model.onnx": "model/vision_encoder",
            "audio_encoder/model.onnx": "model/audio_encoder",
        },
    }
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is not Outcome.PASSED
    said = dict(_not_passed(result))["onnx graph names cpu-fp32"]
    assert "decoder/model.onnx is named" in said
    assert not (tmp_path / "out" / "cpu-fp32").exists()


def test_the_graph_names_spec_names_every_graph_and_the_prefix_to_replace(tmp_path):
    folder = _folder(tmp_path)
    spec = onnx_mobius.graph_names_spec(folder, "/x/model", "model", tmp_path / "a")
    assert spec["graphs"] == [
        "decoder/model.onnx",
        "embedding/model.onnx",
        "vision_encoder/model.onnx",
        "audio_encoder/model.onnx",
    ]
    names = {g: "model/" + Path(g).parent.name for g in spec["graphs"]}
    assert onnx_mobius.graph_names_problem({"ok": True, "names": names}, spec) is None
    short = {"ok": True, "names": dict(list(names.items())[:2])}
    assert "not each of" in (onnx_mobius.graph_names_problem(short, spec) or "")
    stopped = {"ok": False, "reason": "ValueError: no"}
    assert "were not renamed: ValueError" in (onnx_mobius.graph_names_problem(stopped, spec) or "")


def test_the_export_runs_in_the_mobius_environment(run, tmp_path):
    result = run_onnx_export(_request(_bolt(tmp_path), tmp_path))
    assert result.outcome is Outcome.PASSED, _not_passed(result)
    assert result.request.build_env is envs.ONNX_MOBIUS
    # The builder's request is left on its own environment.
    assert _request(tmp_path / "x", tmp_path).build_env is not envs.ONNX_MOBIUS


def test_the_graph_names_script_renames_a_graph_and_leaves_its_weights_where_they_are(tmp_path):
    onnx = pytest.importorskip("onnx")
    np = pytest.importorskip("numpy")
    from onnx import helper, numpy_helper

    checkpoint = str(tmp_path / "checkpoint")
    folder = tmp_path / "folder"
    (folder / "decoder").mkdir(parents=True)
    weight = numpy_helper.from_array(np.arange(4096, dtype=np.float32).reshape(64, 64), "w")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        f"{checkpoint}/decoder",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 64])],
        [weight],
    )
    path = folder / "decoder" / "model.onnx"
    onnx.save(
        helper.make_model(graph),
        str(path),
        save_as_external_data=True,
        location="model.onnx.data",
        size_threshold=0,
    )
    data = (folder / "decoder" / "model.onnx.data").read_bytes()
    script, answer = tmp_path / "names.py", tmp_path / "answer.json"
    script.write_text(onnx_mobius.GRAPH_NAMES_SOURCE, encoding="utf-8")
    spec = {
        "folder": str(folder),
        "graphs": ["decoder/model.onnx"],
        "checkpoint": checkpoint,
        "shown": "checkpoint",
        "answer": str(answer),
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    import subprocess
    import sys

    subprocess.run([sys.executable, str(script), str(tmp_path / "spec.json")], check=True)
    got = json.loads(answer.read_text(encoding="utf-8"))
    assert got == {"ok": True, "names": {"decoder/model.onnx": "checkpoint/decoder"}}
    assert onnx_mobius.graph_names_problem(got, spec) is None
    assert checkpoint.encode() not in path.read_bytes()
    assert (folder / "decoder" / "model.onnx.data").read_bytes() == data
    loaded = onnx.load(str(path))
    assert np.array_equal(
        numpy_helper.to_array(loaded.graph.initializer[0]).reshape(-1)[:3], [0, 1, 2]
    )
    assert not list((folder / "decoder").glob("*.renamed"))


def test_int4_tuned_writes_the_tuned_weights_into_the_decoder_s_own_folder(
    monkeypatch,
    provisions,  # noqa: F811
    tmp_path,
):
    from test_onnx_int4_tuned import TunedRun

    from litetune import int4_gptq, int4_onnx

    fake = TunedRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    monkeypatch.delenv("LITETUNE_DEVICE", raising=False)
    model = _bolt_with_split(tmp_path)
    result = run_onnx_export(_request(model, tmp_path, recipes=("int4-tuned",)))
    assert result.outcome is Outcome.PASSED, _not_passed(result)
    assert fake.gptq_specs[0]["grid"] == int4_gptq.ONNX_GRID
    # mobius asks its 8-bit projection symmetric, as its quantize step does (k_quant stores
    # zero points either way: `test_head8_is_onnxruntimes_own_8_bits_of_the_checkpoints_
    # projection`), and its embedding graph stores the token table at 8 bits in blocks of 32
    # apart from it: the student reads each so.
    assert fake.head8_specs[0]["symmetric"] is True
    head8 = fake.tune_specs[0]["head8"]
    assert head8["table"] == int4_onnx.TABLE_8BIT_BLOCKS and head8["table_reads_head"] is False
    # Built as int4 by mobius and the quantize step, then written where genai_config.json puts
    # the decoder.
    assert [s["bits"] for s in fake.quantize_specs] == [4, 4, 4]
    assert [Path(w[2]).name for w in fake.writes] == ["decoder"] * 3
    assert all(Path(w[2]).parent.name == "out" for w in fake.writes)
    name = int4_onnx.WRITE_CHECK.format(variant="cpu-int4-tuned")
    assert name in _checks(result)


def test_a_decoder_graph_the_writer_does_not_take_stops_the_write(
    monkeypatch,
    provisions,  # noqa: F811
    tmp_path,
):
    from test_onnx_int4_tuned import TunedRun

    from litetune import int4_onnx

    fake = TunedRun()

    def renamed(out: Path) -> None:
        # int4_onnx's writer takes a folder and the model.onnx in it.
        (out / "decoder" / "model.onnx").rename(out / "decoder" / "graph.onnx")
        _edit(out, lambda c: c["model"]["decoder"].update(filename="decoder/graph.onnx"))

    fake.on_mobius = renamed
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    monkeypatch.delenv("LITETUNE_DEVICE", raising=False)
    model = _bolt_with_split(tmp_path)
    result = run_onnx_export(_request(model, tmp_path, recipes=("int4-tuned",)))
    assert result.outcome is not Outcome.PASSED
    assert not fake.writes
    said = dict(_not_passed(result))[int4_onnx.WRITE_CHECK.format(variant="cpu-int4-tuned")]
    assert "names the decoder decoder/graph.onnx, not a model.onnx" in said


def test_int4_tuned_on_an_audio_checkpoint_calibrates_where_its_processor_loads(
    monkeypatch, tmp_path
):
    from llm_audio_fixtures import write_audio_checkpoint
    from llm_image_fixtures import pin_template

    pin_template(monkeypatch)
    model = write_audio_checkpoint(tmp_path / "model")
    assert _request(model, tmp_path, recipes=("int4-tuned",)).tuning_env is envs.EXPORT_VISION
    text = tmp_path / "text"
    text.mkdir()
    (text / "config.json").write_text("{}", encoding="utf-8")
    assert _request(text, tmp_path).tuning_env is _request(text, tmp_path).build_env


def test_a_cpu_twin_that_cannot_be_made_is_the_harness_s_failure_not_the_folder_s(
    tmp_path, monkeypatch
):
    import sys
    import types

    source = onnx_mobius.media_script(onnx_convert.CPU_CONFIG_SOURCE)
    namespace: dict = {"__name__": "litetune_media_check"}
    exec(compile(source, "media_check.py", "exec"), namespace)

    def no_twin(folder):
        raise OSError(28, "No space left on device")

    namespace["cpu_folder"] = no_twin
    processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace())
    transformers = types.SimpleNamespace(
        AutoProcessor=types.SimpleNamespace(from_pretrained=lambda path: processor)
    )
    monkeypatch.setitem(sys.modules, "onnxruntime_genai", types.ModuleType("onnxruntime_genai"))
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    spec = {
        "work": str(tmp_path / "work"),
        "checkpoint": "ckpt",
        "template": "t",
        "folder": str(tmp_path),
        "audio": False,
    }
    with pytest.raises(namespace["Stopped"]) as stopped:
        namespace["main"](spec)
    assert stopped.value.phase == "cpu_twin"
    answer = {"ok": False, "phase": stopped.value.phase, "reason": str(stopped.value)}
    problem, about_folder = onnx_mobius.media_problem(answer, False)
    assert problem is not None and "cpu_twin" in problem and about_folder is False


def test_each_gemma_4_model_s_record_says_what_this_path_measured_of_it():
    section = "Gemma 4 and Nemotron 3.5 Bolt tuned on pictures and audio clips"
    for spec in (
        llm_images.GEMMA4_E2B,
        llm_images.GEMMA4_E4B,
        llm_images.BOLT_E2B,
        llm_images.BOLT_E4B,
    ):
        said = onnx_convert.FAMILIES[spec.family]
        assert section in said and "was not measured through verify" not in said, spec.model
        assert "int4-tuned was not measured" in said
    # E2B's audio folders were measured at every precision, as the others' were.
    assert (
        onnx_convert._GEMMA4_EVERY_PRECISION
        in (onnx_convert.FAMILIES[llm_images.GEMMA4_E2B.family])
    )
    assert (
        "was not measured through verify on this path"
        in (onnx_convert.FAMILIES[llm_images.GEMMA4_31B.family])
    )


def test_a_folder_naming_no_shared_buffer_has_the_runtime_s_default_false(tmp_path):
    # onnxruntime-genai 0.20.0 defaults search.past_present_share_buffer to false (config.h:950),
    # so a folder naming none cannot rewind, as one naming false cannot.
    folder = _folder(tmp_path)
    _edit(folder, lambda c: c.setdefault("search", {}).pop("past_present_share_buffer", None))
    assert onnx_mobius.share_buffer(folder) is False
    _edit(folder, lambda c: c["search"].update(past_present_share_buffer="yes"))
    assert onnx_mobius.share_buffer(folder) is None
    _edit(folder, lambda c: c["search"].update(past_present_share_buffer=True))
    assert onnx_mobius.share_buffer(folder) is True
