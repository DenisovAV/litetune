"""`capabilities.of` against what litetune's own tables decide, and against the README matrix.

The README matrix is still written by hand. Until it is generated from the grid, every row of
it is checked here against `of`, so that the grid starts out saying what the README says, and a
change to either one that the other does not follow fails.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from litetune import capabilities as c
from litetune import (
    embedding_npu,
    embedding_vision,
    llm_npu,
    models,
    npu_intel,
    onnx_convert,
    prepare,
    stt_litert,
    stt_onnx,
    vla_convert,
    vla_npu,
)
from litetune.recipes import ALIASES

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = json.loads(
    (ROOT / "website" / "test" / "fixtures" / "model_configs.json").read_text(encoding="utf-8")
)["models"]

# The six README checkpoints with no site card, which the site's fixture therefore leaves out.
# Read from each config.json on the Hub at main, 2026-12-27: `model_type` lfm2,
# `Lfm2ForCausalLM`, no vision_config and no audio_config.
UNCARDED_TEXT_MODELS = (
    "LiquidAI/LFM2.5-1.2B-Instruct",
    "LiquidAI/LFM2.5-1.2B-Thinking",
    "LiquidAI/LFM2.5-1.2B-JP",
    "LiquidAI/LFM2.5-1.2B-JP-202606",
    "LiquidAI/LFM2-2.6B",
    "LiquidAI/LFM2-2.6B-Exp",
)

# The README row of each checkpoint, by its Hub id. The Qwen 3.5 row stands for three
# checkpoints.
ROWS: dict[str, tuple[str, ...]] = {
    "FunctionGemma 270M": ("google/functiongemma-270m-it",),
    "Gemma 3 270M": ("google/gemma-3-270m-it",),
    "Gemma 3 1B": ("google/gemma-3-1b-it",),
    "Gemma 4 E2B": ("google/gemma-4-E2B-it",),
    "Gemma 4 E4B": ("google/gemma-4-E4B-it",),
    "Gemma 4 31B": ("google/gemma-4-31B-it",),
    "Nemotron 3.5 Bolt E2B": ("nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",),
    "Nemotron 3.5 Bolt E4B": ("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",),
    "Qwen3 0.6B": ("Qwen/Qwen3-0.6B",),
    "Qwen3 1.7B": ("Qwen/Qwen3-1.7B",),
    "Qwen3 8B": ("Qwen/Qwen3-8B",),
    "Qwen2.5 0.5B Instruct": ("Qwen/Qwen2.5-0.5B-Instruct",),
    "Qwen2.5 1.5B Instruct": ("Qwen/Qwen2.5-1.5B-Instruct",),
    "Qwen 3.5": ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"),
    "MiniCPM5 1B": ("openbmb/MiniCPM5-1B",),
    "Granite 4.1 3B": ("ibm-granite/granite-4.1-3b",),
    "LFM2.5 230M": ("LiquidAI/LFM2.5-230M",),
    "LFM2.5 350M": ("LiquidAI/LFM2.5-350M",),
    "LFM2.5 1.2B Instruct": ("LiquidAI/LFM2.5-1.2B-Instruct",),
    "LFM2.5 1.2B Thinking": ("LiquidAI/LFM2.5-1.2B-Thinking",),
    "LFM2.5 1.2B JP": ("LiquidAI/LFM2.5-1.2B-JP",),
    "LFM2.5 1.2B JP-202606": ("LiquidAI/LFM2.5-1.2B-JP-202606",),
    "LFM2.5 2.6B": ("LiquidAI/LFM2.5-2.6B",),
    "LFM2 700M": ("LiquidAI/LFM2-700M",),
    "LFM2 2.6B": ("LiquidAI/LFM2-2.6B",),
    "LFM2 2.6B Exp": ("LiquidAI/LFM2-2.6B-Exp",),
    "LFM2.5 VL 450M": ("LiquidAI/LFM2.5-VL-450M",),
    "SmolVLM2 500M": ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct",),
    "InternVL3 1B": ("OpenGVLab/InternVL3-1B-hf",),
}


def config_of(hub_id: str) -> dict[str, Any]:
    """A config.json with what the site's fixture records of the checkpoint; an id the fixture
    and `UNCARDED_TEXT_MODELS` both lack is an error, not a text model."""
    if hub_id in UNCARDED_TEXT_MODELS:
        return {"model_type": "lfm2"}
    seen = CONFIGS[hub_id]
    config: dict[str, Any] = {"model_type": "from-the-fixture"}
    if seen.get("vision_config"):
        config["vision_config"] = {}
    if seen.get("audio_config"):
        config["audio_config"] = {}
    return config


def readme_matrix() -> dict[str, dict[str, str]]:
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith("| model | measured end to end |")
    )
    headings = [cell.strip() for cell in lines[start].strip("|").split(" | ")]
    rows: dict[str, dict[str, str]] = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split(" | ")]
        rows[cells[0]] = dict(zip(headings, cells, strict=True))
    return rows


def yes(cell: str) -> bool:
    assert cell, "an empty README cell says neither yes nor no"
    return re.match(r"(no|refused)\b", cell) is None


def test_every_readme_row_is_named_here():
    assert set(readme_matrix()) == set(ROWS)


@pytest.mark.parametrize("row", sorted(ROWS))
def test_the_grid_says_what_the_readme_row_says(row):
    said = readme_matrix()[row]
    for hub_id in ROWS[row]:
        cap = c.of(hub_id, config_of(hub_id))
        assert cap.kind == "llm"
        text = cap.grid[c.TEXT]
        assert text[c.LITERTLM].accepted == yes(said["`convert litertlm`"]), hub_id
        assert text[c.ONNX].accepted == yes(said["`convert onnx`"]), hub_id
        assert text[c.NPU_QUALCOMM].accepted == yes(said["NPU (Qualcomm)"]), hub_id
        lora = {"attention, MLP": "attention+mlp", "attention only": "attention"}
        expected = lora.get(said["LoRA files"], "refused" if not yes(said["LoRA files"]) else None)
        assert cap.lora_file == expected, hub_id
        for column, input in (("images", c.IMAGES), ("audio", c.AUDIO)):
            tuned = cap.cell(input, c.TUNE)
            assert (tuned is not None and tuned.accepted) == yes(said[column]), (hub_id, column)


def test_a_refused_readme_npu_cell_is_a_refused_cell():
    # FunctionGemma's README cell is "refused": `llm_npu.BLOCKED` turns it away, which is a
    # different fact from a family nobody has built (Gemma 3 1B's "no").
    blocked = c.of("google/functiongemma-270m-it", {"model_type": "gemma3_text"})
    unbuilt = c.of("google/gemma-3-1b-it", {"model_type": "gemma3_text"})
    assert blocked.grid[c.TEXT][c.NPU_QUALCOMM].status == "refused"
    assert "functiongemma" in llm_npu.BLOCKED
    assert unbuilt.grid[c.TEXT][c.NPU_QUALCOMM].status == "not_built"
    assert unbuilt.grid[c.TEXT][c.NPU_QUALCOMM].reason == llm_npu.family_problem(
        "gemma-3-text", "google/gemma-3-1b-it"
    )


# -- takes ----------------------------------------------------------------------------------


def test_takes_reads_vision_and_audio_from_the_config():
    assert c.takes({"model_type": "qwen3"}) == (c.TEXT,)
    assert c.takes({"model_type": "qwen3_5", "vision_config": {}}) == (c.TEXT, c.IMAGES)
    assert c.takes({"model_type": "gemma4", "vision_config": {}, "audio_config": {}}) == (
        c.TEXT,
        c.IMAGES,
        c.AUDIO,
    )
    # A null section is no tower.
    assert c.takes({"model_type": "gemma4", "audio_config": None}) == (c.TEXT,)


def test_a_whisper_takes_audio_with_no_audio_config():
    assert c.takes({"model_type": "whisper"}) == (c.AUDIO,)


def test_a_policy_takes_what_its_input_features_declare():
    config = {
        "type": "smolvla",
        "input_features": {
            "observation.images.image": {"type": "VISUAL"},
            "observation.state": {"type": "STATE"},
        },
    }
    assert c.takes(config) == (c.TEXT, c.IMAGES, c.ROBOT_STATE)
    assert c.takes({"type": "smolvla", "input_features": {"s": {"type": "STATE"}}}) == (
        c.TEXT,
        c.ROBOT_STATE,
    )


@pytest.mark.parametrize(
    "config",
    [{}, {"model_type": ""}, {"architectures": ["X"]}, {"type": "smolvla"}],
    ids=["empty", "blank-model-type", "architectures-only", "policy-without-features"],
)
def test_a_config_takes_cannot_read_is_refused_not_taken_for_text(config):
    with pytest.raises(c.UnknownArchitecture):
        c.takes(config)


# -- the grid by kind ------------------------------------------------------------------------


def test_gemma_4_e2b_takes_and_is_converted_on_everything():
    cap = c.of("google/gemma-4-E2B-it", config_of("google/gemma-4-E2B-it"))
    assert cap.takes == (c.TEXT, c.IMAGES, c.AUDIO)
    for input in cap.takes:
        for stage in (c.TUNE, c.LITERTLM, c.ONNX):
            assert cap.grid[input][stage].accepted, (input, stage)
    assert cap.holes() == []
    assert cap.tool_calls == "gemma4"
    assert "google/gemma-4-E2B-it" in cap.decisions_measured


def test_a_picture_model_whose_onnx_folder_carries_text_only_has_a_hole():
    # Qwen 3.5's configs carry a vision_config; litetune trains it on text only.
    cap = c.of("Qwen/Qwen3.5-0.8B", config_of("Qwen/Qwen3.5-0.8B"))
    assert cap.takes == (c.TEXT, c.IMAGES)
    assert {(h.input, h.stage) for h in cap.holes()} == {
        (c.IMAGES, c.TUNE),
        (c.IMAGES, c.LITERTLM),
        (c.IMAGES, c.ONNX),
    }


def test_a_size_convert_onnx_has_not_built_is_a_hole_in_a_required_stage():
    cap = c.of("Qwen/Qwen3-8B", {"model_type": "qwen3"})
    onnx = cap.grid[c.TEXT][c.ONNX]
    assert onnx.status == "not_built"
    assert onnx.reason == onnx_convert.family_refusal("qwen-3", "Qwen/Qwen3-8B")
    assert [(h.input, h.stage) for h in cap.holes()] == [(c.TEXT, c.ONNX)]


def test_an_npu_that_is_not_built_is_no_hole():
    cap = c.of("Qwen/Qwen3-1.7B", {"model_type": "qwen3"})
    assert cap.grid[c.TEXT][c.NPU_QUALCOMM].status == "not_built"
    assert cap.holes() == []


def test_a_built_npu_must_take_every_input_the_model_takes():
    text = c.Cell("accepted", socs=("SM8750",))
    grid = {
        c.TEXT: {c.TUNE: c.Cell("accepted"), c.LITERTLM: text, c.ONNX: text, c.NPU_QUALCOMM: text},
        c.IMAGES: {
            c.TUNE: c.Cell("accepted"),
            c.LITERTLM: text,
            c.ONNX: text,
            c.NPU_QUALCOMM: c.Cell("not_built", "text only"),
        },
    }
    cap = c.Capabilities("x/y", "llm", "f", (c.TEXT, c.IMAGES), grid)
    assert [(h.input, h.stage) for h in cap.holes()] == [(c.IMAGES, c.NPU_QUALCOMM)]


def test_an_input_with_no_cell_at_an_accepting_stage_is_a_hole():
    grid = {
        c.TEXT: {
            c.TUNE: c.Cell("accepted"),
            c.LITERTLM: c.Cell("accepted"),
            c.ONNX: c.Cell("accepted"),
        },
        c.AUDIO: {c.TUNE: c.Cell("accepted"), c.LITERTLM: c.Cell("accepted")},
    }
    cap = c.Capabilities("x/y", "llm", "f", (c.TEXT, c.AUDIO), grid)
    assert [(h.input, h.stage) for h in cap.holes()] == [(c.AUDIO, c.ONNX)]


def test_embeddinggemma_2_is_refused_by_convert_onnx_and_bge_is_not(tmp_path):
    eg2 = c.of("google/embeddinggemma-2", config_of("google/embeddinggemma-2"))
    bge = c.of("BAAI/bge-small-en-v1.5", {"model_type": "bert"})
    assert eg2.kind == bge.kind == "embedding"
    assert eg2.grid[c.TEXT][c.ONNX].status == "refused"
    # In the words `convert onnx` refuses an embedding checkpoint with.
    from litetune.embedding_tune import DIRECTION

    said = onnx_convert.record_refusal(tmp_path, {"direction": DIRECTION})
    assert eg2.grid[c.TEXT][c.ONNX].reason == said
    assert bge.grid[c.TEXT][c.ONNX].accepted
    assert eg2.grid[c.TEXT][c.NPU_QUALCOMM].accepted
    assert not bge.grid[c.TEXT][c.NPU_QUALCOMM].accepted
    # EmbeddingGemma 2 takes audio; litetune tunes it on text and pictures.
    assert eg2.takes == (c.TEXT, c.IMAGES, c.AUDIO)
    assert eg2.grid[c.IMAGES][c.TUNE].accepted
    assert not eg2.grid[c.AUDIO][c.TUNE].accepted


SMOLVLA = {
    "type": "smolvla",
    "input_features": {"cam": {"type": "VISUAL"}, "state": {"type": "STATE"}},
}


def test_smolvla_is_converted_and_compiled_for_its_npu_on_every_input():
    cap = c.of("lerobot/smolvla_libero", SMOLVLA)
    assert cap.kind == "robot"
    for input in cap.takes:
        assert cap.grid[input][c.NPU_QUALCOMM].socs == vla_npu.NPU_SOCS
    assert cap.holes() == []


def test_a_groot_policy_is_refused_on_the_npu_in_vla_npus_words():
    cap = c.of("nvidia/gr00t", dict(SMOLVLA, type="groot"))
    npu = cap.grid[c.TEXT][c.NPU_QUALCOMM]
    assert npu.status == "refused"
    assert npu.reason == vla_npu.request_problem(vla_npu.NPU_SOCS, (vla_npu.PRECISION,), True)
    assert cap.holes() == []


@pytest.mark.parametrize(
    "hub_id", ["openai/whisper-tiny", "openai/whisper-base", "openai/whisper-small"]
)
def test_a_whisper_is_tuned_and_converted_on_audio(hub_id):
    cap = c.of(hub_id, {"model_type": "whisper"})
    assert cap.kind == "stt"
    assert cap.takes == (c.AUDIO,)
    assert set(cap.grid[c.AUDIO]) == {c.TUNE, c.LITERTLM, c.ONNX}
    assert cap.holes() == []


def test_a_language_model_no_rule_names_is_an_error_not_text():
    with pytest.raises(c.UnknownArchitecture):
        c.of("someone/unknown-7b", {"model_type": "llama"})


def test_as_dict_is_json():
    cap = c.of("google/gemma-4-E2B-it", config_of("google/gemma-4-E2B-it"))
    said = json.loads(json.dumps(cap.as_dict()))
    assert said["grid"]["audio"]["convert.onnx"]["status"] == "accepted"
    npu = c.of("Qwen/Qwen3-0.6B", {"model_type": "qwen3"}).as_dict()["grid"]["text"]
    assert npu["convert.npu.qualcomm"]["socs"] == list(llm_npu.NPU_SOCS)
    assert npu["convert.npu.qualcomm"]["conditions"]


def test_a_family_convert_onnx_turns_away_is_refused_not_unbuilt():
    # Gemma 4 26B-A4B falls to the generic `gemma-4` rule, which `onnx_convert.REFUSED_FAMILIES`
    # names: a refusal, not a size nobody has built yet.
    cap = c.of("google/gemma-4-26B-A4B-it", {"model_type": "gemma4", "vision_config": {}})
    assert cap.family == "gemma-4"
    onnx = cap.grid[c.TEXT][c.ONNX]
    assert onnx.status == "refused"
    assert onnx.reason == onnx_convert.family_refusal("gemma-4", "google/gemma-4-26B-A4B-it")
    assert cap.grid[c.IMAGES][c.ONNX].status == "refused"


def test_an_onnx_folder_without_an_audio_encoder_does_not_take_audio():
    # Gemma 4 31B's mobius path carries no audio encoder (`MobiusPath.takes_audio`); a config
    # that claimed an audio tower would leave a hole there, not an accepted cell.
    cap = c.of(
        "google/gemma-4-31B-it", {"model_type": "gemma4", "vision_config": {}, "audio_config": {}}
    )
    assert not cap.grid[c.AUDIO][c.ONNX].accepted
    assert (c.AUDIO, c.ONNX) in {(h.input, h.stage) for h in cap.holes()}


@pytest.mark.parametrize(
    ("hub_id", "wire"),
    [
        ("LiquidAI/LFM2.5-350M", "lfm2"),
        ("LiquidAI/LFM2.5-230M", None),
        ("LiquidAI/LFM2.5-1.2B-JP", None),
        ("Qwen/Qwen3.5-0.8B", "qwen35"),
    ],
)
def test_tool_calls_are_the_checkpoints_not_the_familys(hub_id, wire):
    # The README's tool-call sentence names LFM2.5 350M and not 230M or 1.2B JP, all one family
    # (`ModelRules.tool_path_patterns`).
    assert c.of(hub_id, {"model_type": "lfm2"}).tool_calls == wire


# -- what the README gets wrong, which the generated matrix will not (PR 4) -----------------


@pytest.mark.parametrize(
    ("hub_id", "family"),
    [
        ("google/gemma-4-E2B-it", "gemma-4-e2b"),
        ("google/gemma-4-E4B-it", "gemma-4-e4b"),
        ("Qwen/Qwen3.5-0.8B", "qwen-3.5"),
    ],
)
def test_a_blocked_npu_family_is_refused_where_the_readme_says_no(hub_id, family):
    # README says "no"; `llm_npu.BLOCKED` names a known failure, which is a refusal.
    npu = c.of(hub_id, config_of(hub_id)).grid[c.TEXT][c.NPU_QUALCOMM]
    assert npu.status == "refused"
    assert npu.reason == llm_npu.family_problem(family, hub_id)


# -- precisions, SoCs and conditions -----------------------------------------------------------


def test_each_convert_stage_lists_the_precisions_its_command_takes():
    llm = c.of("Qwen/Qwen3-0.6B", {"model_type": "qwen3"}).grid[c.TEXT]
    assert llm[c.LITERTLM].precisions == tuple(ALIASES)
    assert llm[c.ONNX].precisions == (*onnx_convert.RECIPES, onnx_convert.TUNED_RECIPE)
    robot = c.of("lerobot/smolvla_libero", SMOLVLA).grid[c.TEXT]
    # `convert litertlm --recipe int4-tuned` is refused for a policy (`cli._tuned_int4_problem`).
    assert robot[c.LITERTLM].precisions == ("fp32", "fp16", "int8", "int4")
    assert robot[c.ONNX].precisions == tuple(vla_convert.RECIPES)
    stt = c.of("openai/whisper-tiny", {"model_type": "whisper"}).grid[c.AUDIO]
    assert stt[c.LITERTLM].precisions == stt_litert.PRECISIONS
    assert stt[c.ONNX].precisions == stt_onnx.PRECISIONS


def test_embeddinggemma_2_compiles_pictures_for_the_socs_googles_vision_file_is_pinned_for():
    eg2 = c.of("google/embeddinggemma-2", config_of("google/embeddinggemma-2"))
    text, images = eg2.grid[c.TEXT], eg2.grid[c.IMAGES]
    assert text[c.NPU_QUALCOMM].socs == embedding_npu.NPU_SOCS
    assert text[c.NPU_INTEL].socs == npu_intel.INTEL_SOCS
    assert images[c.NPU_QUALCOMM].accepted
    assert set(images[c.NPU_QUALCOMM].socs) == set(embedding_npu.NPU_SOCS) & set(
        embedding_vision.VISION_NPU_FILES
    )
    assert images[c.NPU_INTEL].socs == npu_intel.INTEL_SOCS
    for cell in (text[c.NPU_QUALCOMM], images[c.NPU_INTEL]):
        assert cell.precisions == (embedding_npu.NPU_WEIGHTS,)
    # Audio is not tuned, so nothing downstream of tune takes it either.
    assert not any(eg2.grid[c.AUDIO][stage].accepted for stage in eg2.grid[c.AUDIO])
    assert not eg2.grid[c.IMAGES][c.ONNX].accepted


def test_bge_small_is_supported_on_the_one_input_it_takes():
    bge = c.of("BAAI/bge-small-en-v1.5", {"model_type": "bert"})
    assert bge.takes == (c.TEXT,)
    for stage in (c.TUNE, c.LITERTLM, c.ONNX):
        assert bge.grid[c.TEXT][stage].accepted, stage
    assert bge.holes() == []


def test_a_built_llm_npu_compiles_no_picture_encoder():
    cap = c.of("Qwen/Qwen3-0.6B", {"model_type": "qwen3", "vision_config": {}})
    assert cap.grid[c.TEXT][c.NPU_QUALCOMM].accepted
    assert not cap.grid[c.IMAGES][c.NPU_QUALCOMM].accepted
    assert (c.IMAGES, c.NPU_QUALCOMM) in {(h.input, h.stage) for h in cap.holes()}


# -- holes ---------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["embedding", "robot", "stt"])
def test_onnx_is_required_of_every_kind(kind):
    yes_ = c.Cell("accepted")
    grid = {c.TEXT: {c.TUNE: yes_, c.LITERTLM: yes_, c.ONNX: c.Cell("not_built", "x")}}
    cap = c.Capabilities("x/y", kind, "f", (c.TEXT,), grid)
    assert [(h.input, h.stage) for h in cap.holes()] == [(c.TEXT, c.ONNX)]


def test_a_required_stage_is_a_hole_on_every_input_even_where_text_is_one_too():
    cap = c.of("Qwen/Qwen3.5-9B", {"model_type": "qwen3_5", "vision_config": {}})
    holes = {(h.input, h.stage) for h in cap.holes()}
    assert {(c.TEXT, c.ONNX), (c.IMAGES, c.ONNX)} <= holes


def test_audio_is_tuned_only_where_a_spec_names_the_checkpoint():
    cap = c.of("Qwen/Qwen3-0.6B", {"model_type": "qwen3", "audio_config": {}})
    tune = cap.grid[c.AUDIO][c.TUNE]
    assert tune.status == "not_built"
    assert "llm_audio.AUDIO_SPECS" in tune.reason


def test_a_repack_of_a_family_with_an_audio_onnx_path_is_held_back_by_its_own_spec():
    # `MobiusPath.takes_audio` is true for gemma-4-e2b, but the specs match exact ids.
    cap = c.of("unsloth/gemma-4-E2B-it", {"model_type": "gemma4", "audio_config": {}})
    assert cap.family == "gemma-4-e2b"
    assert "llm_audio.AUDIO_SPECS" in cap.grid[c.AUDIO][c.ONNX].reason
    assert (
        "takes_audio"
        in c.of("google/gemma-4-31B-it", {"model_type": "gemma4", "audio_config": {}})
        .grid[c.AUDIO][c.ONNX]
        .reason
    )


def test_an_onnx_picture_folder_needs_both_the_family_and_the_checkpoints_spec():
    qwen = c.of("Qwen/Qwen3.5-0.8B", config_of("Qwen/Qwen3.5-0.8B")).grid[c.IMAGES][c.ONNX]
    assert "PICTURE_SIZES" in qwen.reason
    vl = c.of("LiquidAI/LFM2.5-VL-450M", config_of("LiquidAI/LFM2.5-VL-450M")).grid[c.IMAGES]
    assert vl[c.ONNX].accepted


def test_a_whisper_litetune_has_not_pinned_is_speech_and_not_built():
    cap = c.of("openai/whisper-large-v3", {"model_type": "whisper"})
    assert cap.kind == "stt"
    assert cap.takes == (c.AUDIO,)
    assert {h.stage for h in cap.holes()} == {c.TUNE, c.LITERTLM, c.ONNX}


# -- the rest of a language model's facts ----------------------------------------------------


def test_lora_files_say_why_in_the_rules_words():
    lfm = c.of("LiquidAI/LFM2.5-350M", {"model_type": "lfm2"})
    rules = models.identify("LiquidAI/LFM2.5-350M")
    assert rules is not None
    assert lfm.lora_file == "attention"
    assert lfm.lora_file_reason == rules.lora_mlp_refused
    granite = c.of("ibm-granite/granite-4.1-3b", {"model_type": "granitemoehybrid"})
    assert granite.lora_file == "refused"
    assert "lora_slots_exporter" in granite.lora_file_reason


@pytest.mark.parametrize("family", sorted(prepare.DECISION_MEASURED_ONCE))
def test_decisions_measured_are_the_familys(family):
    hub_id = prepare.DECISION_MEASURED_ONCE[family][0]
    config = config_of(hub_id)
    assert c.of(hub_id, config).decisions_measured == prepare.DECISION_MEASURED_ONCE[family]


# -- the holes that remain on main, which PR 4 must close or waive (DESIGN §5.1) ---------------

EMBEDDING_AND_SPEECH = {
    "google/embeddinggemma-2": config_of("google/embeddinggemma-2"),
    "BAAI/bge-small-en-v1.5": {"model_type": "bert"},
    "openai/whisper-tiny": {"model_type": "whisper"},
    "openai/whisper-base": {"model_type": "whisper"},
    "openai/whisper-small": {"model_type": "whisper"},
}

HOLES_ON_MAIN = {
    "Qwen/Qwen3-8B": {(c.TEXT, c.ONNX)},
    **{
        q: {(c.IMAGES, c.TUNE), (c.IMAGES, c.LITERTLM), (c.IMAGES, c.ONNX)}
        for q in ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B")
    },
    "google/embeddinggemma-2": {
        (c.TEXT, c.ONNX),
        (c.IMAGES, c.ONNX),
        (c.AUDIO, c.TUNE),
        (c.AUDIO, c.LITERTLM),
        (c.AUDIO, c.ONNX),
        (c.AUDIO, c.NPU_QUALCOMM),
        (c.AUDIO, c.NPU_INTEL),
    },
}


def test_the_holes_that_remain_are_these():
    configs = {h: config_of(h) for ids in ROWS.values() for h in ids} | EMBEDDING_AND_SPEECH
    found = {}
    for hub_id, config in configs.items():
        holes = {(h.input, h.stage) for h in c.of(hub_id, config).holes()}
        if holes:
            found[hub_id] = holes
    assert found == HOLES_ON_MAIN


@pytest.mark.parametrize("hub_id", ["unsloth/LFM2.5-VL-450M", "unsloth/gemma-4-E2B-it"])
def test_a_repack_gets_no_onnx_picture_folder_without_a_spec_of_its_own(hub_id):
    # The family has a picture ONNX path (a builder's `PICTURE_SIZES` or a mobius folder), but
    # `picture_spec_for` matches exact ids.
    cap = c.of(hub_id, {"model_type": "x", "vision_config": {}})
    onnx = cap.grid[c.IMAGES][c.ONNX]
    assert onnx.status == "not_built"
    assert "llm_images.PICTURE_SPECS" in onnx.reason


def test_a_text_family_given_an_audio_tower_converts_no_audio():
    cap = c.of("Qwen/Qwen3-0.6B", {"model_type": "qwen3", "audio_config": {}})
    assert not cap.grid[c.AUDIO][c.LITERTLM].accepted
    assert "MobiusPath" in cap.grid[c.AUDIO][c.ONNX].reason
