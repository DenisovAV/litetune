"""NVIDIA Nemotron 3.5 Bolt E2B and E4B: Gemma 4 checkpoints under another publisher's name.

Their `config.json` declares `model_type: gemma4`, but a Hub id names no Gemma, so
until these rules a Bolt id had no family at all: `tune` handed peft the bare
projection list, which on Gemma 4 stops in `get_peft_model`, and a checkpoint
`tune` wrote fell to the generic `gemma-4` rule, whose template override is
unknown.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from litetune import models
from litetune.models import identify, plan_export

BOLT_E2B = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BOLT_E4B = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"


def _rule(family: str) -> models.ModelRules:
    return next(r for r in models.RULES if r.family == family)


@pytest.mark.parametrize(
    "model, family",
    [
        (BOLT_E2B, "nemotron-3.5-bolt-e2b"),
        (BOLT_E4B, "nemotron-3.5-bolt-e4b"),
        ("/models/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/", "nemotron-3.5-bolt-e2b"),
    ],
)
def test_the_bf16_checkpoints_are_recognised(model, family):
    rules = identify(model)
    assert rules is not None
    assert rules.family == family


@pytest.mark.parametrize(
    "model",
    [
        # GGUF files only.
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash",
        # A Qwen3-typed draft model whose name begins with the E4B checkpoint's.
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash",
        # Repacks that keep the checkpoint's name (`repack_guard`).
        "someone/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-GGUF",
        "someone/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-FP8",
        "someone/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-NVFP4",
        "someone/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-AWQ",
        "someone/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-4bit",
    ],
)
def test_the_other_bolt_repositories_are_not_claimed(model):
    assert identify(model) is None


@pytest.mark.parametrize(
    "base, family",
    [(BOLT_E2B, "nemotron-3.5-bolt-e2b"), (BOLT_E4B, "nemotron-3.5-bolt-e4b")],
)
def test_a_checkpoint_tune_wrote_is_bolt_and_not_the_generic_gemma_4(tmp_path, base, family):
    """The config alone says `gemma4`, which the variant-unknown `gemma-4` rule takes."""
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    config = {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]}
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert identify(str(checkpoint)).family == "gemma-4"

    (checkpoint / "litetune.json").write_text(json.dumps({"base_model": base}), encoding="utf-8")
    rules = identify(str(checkpoint))
    assert rules is not None
    assert rules.family == family


@pytest.mark.parametrize(
    "model, variant",
    [(BOLT_E2B, "E2B"), (BOLT_E4B, "E4B")],
)
def test_the_export_gets_gemma_4s_flags_for_its_own_variant(model, variant):
    template = f"--jinja_chat_template_override=litert-community/gemma-4-{variant}-it-litert-lm"
    plan = plan_export(model, (), ("dynamic_wi8_afp32",))
    assert plan.usable
    assert set(plan.added) == {"--externalize_embedder", template}


@pytest.mark.parametrize(
    "bolt, gemma",
    [("nemotron-3.5-bolt-e2b", "gemma-4-e2b"), ("nemotron-3.5-bolt-e4b", "gemma-4-e4b")],
)
def test_bolt_is_its_gemma_4_variant_but_for_its_name_and_one_limitation(bolt, gemma):
    """Every other field -- flags, stop tokens, the text-tower scope, LoRA slots -- is the base's.

    Compared whole, so a field added to `_gemma4` later reaches Bolt or fails here.
    """
    mine, base = _rule(bolt), _rule(gemma)
    assert mine.limitations == (*base.limitations, models._BOLT_TEMPLATE_LIMITATION)
    assert mine.repack_guard and not base.repack_guard
    # Bolt's own template writes tool calls differently from Gemma 4's
    # (_BOLT_TEMPLATE_LIMITATION), and Bolt has not been measured through the
    # runtime's tool path, so it does not take Gemma 4's.
    assert mine.wire_format is None and not mine.renders_declarations
    assert mine.tool_path_template is None and mine.tool_path_reason == ""
    renamed = dataclasses.replace(
        mine,
        family=base.family,
        patterns=base.patterns,
        limitations=base.limitations,
        repack_guard=base.repack_guard,
        renders_declarations=base.renders_declarations,
        wire_format=base.wire_format,
        tool_path_reason=base.tool_path_reason,
        tool_path_template=base.tool_path_template,
    )
    assert renamed == base


def test_the_template_limitation_reaches_the_report():
    record = models.report(BOLT_E2B)
    assert record["known"] is True
    assert models._BOLT_TEMPLATE_LIMITATION in record["limitations"]
    assert "conversational_mode" in models._BOLT_TEMPLATE_LIMITATION
    assert models.limitations_for(BOLT_E4B)[-1] == models._BOLT_TEMPLATE_LIMITATION
    assert models._BOLT_TEMPLATE_LIMITATION not in models.limitations_for("google/gemma-4-E2B-it")


def test_a_base_with_lora_slots_is_exported_for_e2b_only():
    """As for the Gemma 4 variants: the export with slots was run for E2B, attention only."""
    e2b, e4b = identify(BOLT_E2B), identify(BOLT_E4B)
    assert e2b.lora_slots_exporter == "export_hf"
    assert e2b.lora_mlp_refused
    assert e4b.lora_slots_exporter is None
    assert not e4b.lora_base_vision and not e4b.lora_base_audio


@pytest.mark.parametrize(
    "folder, family",
    [
        ("NVIDIA-Nemotron-3.5-Bolt-E2B-BF16", "nemotron-3.5-bolt-e2b"),
        (
            "models--nvidia--NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/snapshots/45cdd367",
            "nemotron-3.5-bolt-e4b",
        ),
    ],
)
def test_a_download_with_no_record_is_bolt_by_its_folder(tmp_path, folder, family):
    """A plain download carries Gemma 4's config.json and no litetune.json: its path names it."""
    checkpoint = tmp_path / folder
    checkpoint.mkdir(parents=True)
    config = {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]}
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    rules = identify(str(checkpoint))
    assert rules is not None
    assert rules.family == family
    assert models._BOLT_TEMPLATE_LIMITATION in rules.limitations


def test_pictures_and_clips_are_refused_by_name_for_e2b_only():
    """Bolt E2B has Gemma 4 E2B's towers, so its media rows are refused by name, as for
    another id of that family; Bolt E4B's are left out with a note, as Gemma 4 E4B's are."""
    from litetune.llm_audio import in_audio_family, split_media_for
    from litetune.llm_images import in_image_family

    assert in_image_family(BOLT_E2B) and in_audio_family(BOLT_E2B)
    assert split_media_for(BOLT_E2B) == ("image", "audio")
    assert not in_image_family(BOLT_E4B) and not in_audio_family(BOLT_E4B)
    assert not in_image_family("google/gemma-4-E4B-it")


@pytest.mark.parametrize("pictures, audio", [(True, False), (False, True)])
def test_the_adapter_refusal_names_only_the_family_trained_on_that_medium(
    tmp_path, pictures, audio
):
    """Bolt E2B's base keeps both towers, but no picture or clip is trained for it."""
    from litetune import tune

    request = tune.TuneRequest(
        model="google/gemma-4-E4B-it",
        data=tmp_path / "train.jsonl",
        output_dir=tmp_path / "tuned",
        method="lora",
        delivery="adapter",
    )
    refused = tune._refuse_adapter_delivery(
        request, identify("google/gemma-4-E4B-it"), pictures=pictures, audio=audio
    )
    assert refused is not None
    assert "only for gemma-4-e2b;" in refused.detail
    assert "nemotron" not in refused.detail


@pytest.mark.parametrize("model", [BOLT_E2B, BOLT_E4B])
def test_onnx_refuses_bolt_for_gemma_4s_reason(model):
    from litetune import onnx_convert

    refused = onnx_convert.family_refusal(identify(model).family, model)
    assert refused is not None
    assert onnx_convert.GEMMA4_REFUSAL in refused
