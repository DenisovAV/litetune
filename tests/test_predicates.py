"""The predicates `capabilities` asks, as the commands ask them (PR 1b): each says what the
command refuses and, where it can, which kind of refusal it is."""

from __future__ import annotations

import json

import pytest

from litetune import (
    embedding_export,
    embedding_npu,
    inputs,
    llm_npu,
    recipes,
    stt_dataset,
    vla_dataset,
)
from litetune.npu_intel import INTEL_SOCS


def test_npu_refuses_a_checkpoint_that_takes_more_than_text():
    asked = dict(
        socs=("SM8750",),
        cache_length=llm_npu.DEFAULT_CACHE_LENGTH,
        family="qwen-3",
        identity="Qwen/Qwen3-0.6B",
        decision=False,
    )
    assert llm_npu.request_problem(**asked) is None
    said = llm_npu.request_problem(**asked, takes=(inputs.TEXT, inputs.IMAGES))
    assert said == llm_npu.media_problem("Qwen/Qwen3-0.6B", (inputs.TEXT, inputs.IMAGES))
    assert said is not None and "images" in said


def test_npu_reads_what_the_checkpoint_takes_from_its_config(tmp_path):
    assert llm_npu._checkpoint_takes(tmp_path) == (inputs.TEXT,)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "vision_config": {"x": 1}}), encoding="utf-8"
    )
    assert llm_npu._checkpoint_takes(tmp_path) == (inputs.TEXT, inputs.IMAGES)
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": {}}), encoding="utf-8")
    with pytest.raises(inputs.UnknownArchitecture):
        llm_npu._checkpoint_takes(tmp_path)


def test_an_image_checkpoint_compiles_for_the_socs_googles_file_is_pinned_for():
    model = "google/embeddinggemma-2"
    for soc in embedding_npu.NPU_SOCS:
        assert embedding_export.npu_image_soc_problem((soc,), model) is None
    for soc in INTEL_SOCS:
        assert embedding_export.npu_image_soc_problem((soc,), model) is None
    said = embedding_export.npu_image_soc_problem(("QCS8275",), model)
    assert said is not None and "QCS8275" in said and model in said


@pytest.mark.parametrize(
    ("asked", "word"),
    [
        ({"policy": True}, "VLA policy"),
        ({"lora_base": True}, "LoRA base"),
        ({"npu": True}, "--npu"),
        ({"embedding": True}, "embedding"),
    ],
)
def test_int4_tuned_is_refused_outside_one_task_s_language_model(asked, word):
    said = recipes.tuned_int4_problem(**asked)
    assert said is not None and word in said
    assert recipes.tuned_int4_problem() is None


def test_routing_predicates_read_a_config():
    assert vla_dataset.is_policy_config({"type": "smolvla"})
    assert not vla_dataset.is_policy_config({"type": "act"})
    assert stt_dataset.is_stt_config({"model_type": "whisper"})
    assert not stt_dataset.is_stt_config({"model_type": "qwen3"})
