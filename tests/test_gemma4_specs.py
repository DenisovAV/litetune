"""The Gemma 4 picture specs beside E2B's: E4B, 31B and Nemotron 3.5 Bolt E2B and E4B.

What each holds, which of them take audio clips, and the bundle template 31B's
spec packages.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from litetune import llm_audio, llm_images, models
from litetune.llm_images import (
    BOLT_E2B,
    BOLT_E4B,
    EXPORT_FLAGS,
    FROZEN_PREFIXES,
    GEMMA4_31B,
    GEMMA4_E2B,
    GEMMA4_E4B,
    GEMMA4_SPECS,
    MULTIMODAL_EXPORT_FLAGS,
    TEMPLATE_REVISION,
    TEMPLATE_SHA256,
)

PACKAGED_31B = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "litetune"
    / "templates"
    / "litert-lm-v0.20.0-gemma4-litetune.jinja"
)
E4B_REVISION = "f254b5ba6e36f7d89cc7892e268e9877bc20f0a0"
AUDIO_SPEC_PREFIXES = ("model.audio_tower.", "model.embed_audio.")


def test_the_gemma_4_specs_are_e2b_first_and_all_picture_specs():
    assert GEMMA4_SPECS == (GEMMA4_E2B, GEMMA4_E4B, BOLT_E2B, BOLT_E4B, GEMMA4_31B)
    assert llm_images.PICTURE_SPECS[: len(GEMMA4_SPECS)] == GEMMA4_SPECS


@pytest.mark.parametrize("spec", GEMMA4_SPECS[1:], ids=lambda s: s.family)
def test_each_new_spec_keeps_e2bs_budget_and_markers(spec):
    assert (spec.vision_tokens, spec.max_num_patches, spec.picture_tokens) == (
        GEMMA4_E2B.vision_tokens,
        GEMMA4_E2B.max_num_patches,
        GEMMA4_E2B.picture_tokens,
    )
    assert spec.patches_per_soft_token == GEMMA4_E2B.patches_per_soft_token
    assert (spec.image_token, spec.start_of_image, spec.end_of_image) == (
        GEMMA4_E2B.image_token,
        GEMMA4_E2B.start_of_image,
        GEMMA4_E2B.end_of_image,
    )
    # Refused by name for its own family only, not E2B's.
    assert spec.refused_families == (spec.family,)
    assert models.identify(spec.model).family == spec.family
    assert spec.gptq_pictures


@pytest.mark.parametrize(
    ("spec", "family", "model", "name"),
    [
        (GEMMA4_E4B, "gemma-4-e4b", "google/gemma-4-E4B-it", "Gemma 4"),
        (
            BOLT_E2B,
            "nemotron-3.5-bolt-e2b",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
            "Nemotron 3.5 Bolt",
        ),
        (
            BOLT_E4B,
            "nemotron-3.5-bolt-e4b",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
            "Nemotron 3.5 Bolt",
        ),
        (GEMMA4_31B, "gemma-4-31b", "google/gemma-4-31B-it", "Gemma 4"),
    ],
)
def test_each_spec_names_its_checkpoint(spec, family, model, name):
    assert (spec.family, spec.model, spec.name) == (family, model, name)
    assert llm_images.picture_spec_for(model) is spec
    assert llm_images.image_family_spec(model) is spec


@pytest.mark.parametrize("spec", [GEMMA4_E2B, GEMMA4_E4B, BOLT_E2B, BOLT_E4B])
def test_the_small_gemma_4_checkpoints_take_audio_and_export_both_towers(spec):
    assert spec.takes_audio
    assert spec.export_flags == MULTIMODAL_EXPORT_FLAGS
    assert spec.frozen_prefixes == FROZEN_PREFIXES
    assert all(prefix in spec.frozen_prefixes for prefix in AUDIO_SPEC_PREFIXES)
    assert spec.template_text is None and spec.template_source is None
    assert llm_audio.is_audio_model(spec.model)
    assert llm_audio.audio_spec_for(spec.model) is spec


def test_the_multimodal_flags_export_both_encoders_at_the_picture_budget():
    assert MULTIMODAL_EXPORT_FLAGS == (
        "--task=multimodal_lm",
        "--export_audio_encoder=True",
        "--export_vision_encoder=True",
        f"--gemma4_vision_max_soft_tokens={llm_images.VISION_TOKENS}",
    )
    assert llm_audio.EXPORT_FLAGS == MULTIMODAL_EXPORT_FLAGS


@pytest.mark.parametrize("spec", [GEMMA4_E4B, BOLT_E4B])
def test_the_e4b_checkpoints_train_with_the_e4b_repositorys_template(spec):
    assert spec.template_revision == E4B_REVISION
    assert llm_images.E4B_TEMPLATE_REVISION == E4B_REVISION
    assert spec.template_sha256 == TEMPLATE_SHA256


def test_bolt_e2b_trains_with_e2bs_template():
    assert BOLT_E2B.template_revision == TEMPLATE_REVISION
    assert BOLT_E2B.template_sha256 == TEMPLATE_SHA256


def test_gemma_4_31b_takes_pictures_alone():
    assert not GEMMA4_31B.takes_audio
    assert GEMMA4_31B.export_flags == EXPORT_FLAGS
    assert "--export_audio_encoder=True" not in GEMMA4_31B.export_flags
    assert not llm_audio.is_audio_model(GEMMA4_31B.model)
    assert llm_audio.audio_spec_for(GEMMA4_31B.model) is None
    assert llm_audio.audio_family_spec(GEMMA4_31B.model) is None
    assert GEMMA4_31B not in llm_audio.AUDIO_SPECS


def test_gemma_4_31b_freezes_its_vision_tower_and_token_embeddings_only():
    assert GEMMA4_31B.frozen_prefixes == (
        "model.vision_tower.",
        "model.embed_vision.",
        "model.language_model.embed_tokens.",
    )
    # No audio tower and no per-layer embeddings in its checkpoint.
    for prefix in (*AUDIO_SPEC_PREFIXES, "model.language_model.embed_tokens_per_layer."):
        assert prefix not in GEMMA4_31B.frozen_prefixes


def test_gemma_4_31bs_template_is_the_packaged_file():
    data = PACKAGED_31B.read_bytes()
    assert GEMMA4_31B.template_text == data.decode("utf-8")
    assert GEMMA4_31B.template_sha256 == hashlib.sha256(data).hexdigest()
    assert llm_images.pinned_template_sha256(GEMMA4_31B) == GEMMA4_31B.template_sha256
    assert GEMMA4_31B.template_source == "google-ai-edge/LiteRT-LM"
    assert Path(models.packaged_template(models.GEMMA4_31B_TEMPLATE)) == PACKAGED_31B


def test_the_audio_specs_are_those_that_take_audio_e2b_first():
    assert llm_audio.AUDIO_SPECS == (GEMMA4_E2B, GEMMA4_E4B, BOLT_E2B, BOLT_E4B)
    assert llm_audio.AUDIO_FAMILIES == (
        "gemma-4-e2b",
        "gemma-4-e4b",
        "nemotron-3.5-bolt-e2b",
        "nemotron-3.5-bolt-e4b",
    )
    assert llm_audio.audio_models() == (
        "google/gemma-4-E2B-it, google/gemma-4-E4B-it, "
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 or nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"
    )


@pytest.mark.parametrize(
    ("model", "named"),
    [
        ("google/gemma-4-E4B", "google/gemma-4-E4B-it"),
        ("google/gemma-4-E2B", "google/gemma-4-E2B-it"),
    ],
)
def test_another_id_of_an_audio_family_is_of_its_audio_spec(model, named):
    assert not llm_audio.is_audio_model(model)
    assert llm_audio.in_audio_family(model)
    spec = llm_audio.audio_family_spec(model)
    assert spec is not None and spec.model == named


def test_another_id_of_31bs_family_is_of_no_audio_family():
    assert not llm_audio.in_audio_family("google/gemma-4-31B")


def test_an_audio_record_is_held_to_its_specs_template_and_frozen_prefixes():
    record = {
        "max_audio_tokens": llm_audio.MAX_AUDIO_TOKENS,
        "order": llm_audio.AUDIO_ORDER,
        "template_sha256": "0" * 64,
    }
    problem = llm_audio.record_problem(record, GEMMA4_E4B)
    assert problem is not None and GEMMA4_E4B.template_sha256 in problem
    # Past its template, the record is read on to its frozen tensors.
    problem = llm_audio.record_problem({**record, "template_sha256": TEMPLATE_SHA256}, GEMMA4_E4B)
    assert problem is not None and problem.startswith("'audio.frozen'")


class _JinjaTok:
    """A tokenizer whose chat template renders as transformers renders it (jinja2, `trim`),
    and whose ids are its text's characters."""

    def apply_chat_template(self, messages, chat_template, tokenize, add_generation_prompt):
        import jinja2

        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        return env.from_string(chat_template).render(
            messages=messages, add_generation_prompt=add_generation_prompt
        )

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def _picture_terminator():
    from litetune import tune

    namespace: dict = {}
    # `RunRefused` comes from the text rows' source, which every script carries before it.
    exec(tune.EXAMPLES_SOURCE + tune.PICTURE_EXAMPLES_SOURCE, namespace)  # noqa: S102
    return namespace


def test_the_31b_template_gives_its_terminator_through_typed_content():
    # Its packaged template walks a list of parts and renders a string answer as nothing; the
    # probe is asked again as one text part, as LiteRT-LM sends it.
    script = _picture_terminator()
    ids, source = script["picture_terminator"](_JinjaTok(), llm_images.GEMMA4_31B_TEMPLATE)
    assert "".join(map(chr, ids)) == "<turn|>\n" and source == "chat_template"


def test_a_template_that_renders_no_answer_either_way_is_refused():
    script = _picture_terminator()
    with pytest.raises(script["RunRefused"], match="renders an answer 0 times"):
        script["picture_terminator"](_JinjaTok(), "{{ 'nothing' }}")
