"""`capabilities.of` against what litetune's own tables decide, and against the README matrix.

The README matrix is still written by hand. Until it is generated from the grid, every row of
it is checked here against `of`, so that the grid starts out saying what the README says, and a
change to either one that the other does not follow fails.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import pytest
from llm_video_fixtures import REVISIONS, config_of, files_of, nothing_beside

from litetune import capabilities as c
from litetune import (
    embedding_export,
    embedding_npu,
    embedding_vision,
    inputs,
    llm_audio,
    llm_images,
    llm_npu,
    llm_video,
    models,
    npu_intel,
    onnx_convert,
    onnx_mobius,
    prepare,
    stt_litert,
    stt_onnx,
    vla_convert,
    vla_npu,
)
from litetune.recipes import ALIASES

ROOT = Path(__file__).resolve().parents[1]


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


only = c.CheckpointFiles.config_only


def built_holes(cap: c.Capabilities) -> list[c.Hole]:
    """The holes besides the verify cells no predicate derives yet (`VERIFY_NOT_DERIVED`), which
    `test_verify_is_required_and_not_derived_yet` holds on their own."""
    return [h for h in cap.holes() if h.cell.reason != c.VERIFY_NOT_DERIVED]


# A video row on a language model no video spec names (`capabilities._video_tune`): not tuned,
# so no convert is held to one either.
VIDEO_HOLES = {(c.VIDEO, c.TUNE), (c.VIDEO, c.LITERTLM), (c.VIDEO, c.ONNX)}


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


def status(cell: str) -> str:
    """A README cell as a grid status: "refused (why)" is refused, "no" or "no (why)" not built,
    anything else accepted."""
    assert cell, "an empty README cell says neither yes nor no"
    if cell.startswith("refused"):
        return "refused"
    return "not_built" if re.match(r"no\b", cell) else "accepted"


def yes(cell: str) -> bool:
    assert cell, "an empty README cell says neither yes nor no"
    return re.match(r"(no|refused)\b", cell) is None


def test_every_readme_row_is_named_here():
    assert set(readme_matrix()) == set(ROWS)


@pytest.mark.parametrize("row", sorted(ROWS))
def test_the_grid_says_what_the_readme_row_says(row):
    said = readme_matrix()[row]
    for hub_id in ROWS[row]:
        cap = c.of(hub_id, files_of(hub_id))
        assert cap.kind == "llm"
        text = cap.grid[c.TEXT]
        for column, stage in (
            ("`convert litertlm`", c.LITERTLM),
            ("`convert onnx`", c.ONNX),
            ("NPU (Qualcomm)", c.NPU_QUALCOMM),
        ):
            assert text[stage].status == status(said[column]), (hub_id, column)
        lora = {"attention, MLP": ("attention", "mlp"), "attention only": ("attention",)}
        assert cap.lora_file is not None
        assert cap.lora_file.accepted == yes(said["LoRA files"]), hub_id
        assert cap.lora_file.targets == lora.get(said["LoRA files"], ()), hub_id
        for column, input in (("images", c.IMAGES), ("audio", c.AUDIO), ("video", c.VIDEO)):
            tuned = cap.cell(input, c.TUNE)
            assert (tuned is not None and tuned.accepted) == yes(said[column]), (hub_id, column)


def test_a_refused_readme_npu_cell_is_a_refused_cell():
    # FunctionGemma's README cell is "refused": `llm_npu.BLOCKED` turns it away, which is a
    # different fact from a family nobody has built (Gemma 3 1B's "no").
    blocked = c.of("google/functiongemma-270m-it", files_of("google/functiongemma-270m-it"))
    unbuilt = c.of("google/gemma-3-1b-it", files_of("google/gemma-3-1b-it"))
    assert blocked.grid[c.TEXT][c.NPU_QUALCOMM].status == "refused"
    assert "functiongemma" in llm_npu.BLOCKED
    assert unbuilt.grid[c.TEXT][c.NPU_QUALCOMM].status == "not_built"
    assert unbuilt.grid[c.TEXT][c.NPU_QUALCOMM].reason == llm_npu.family_problem(
        "gemma-3-text", "google/gemma-3-1b-it"
    )


# -- takes ----------------------------------------------------------------------------------


def test_takes_reads_vision_and_audio_from_the_config():
    assert c.takes(only({"model_type": "qwen3"})) == (c.TEXT,)
    vision = {"model_type": "qwen3_5", "vision_config": {}}
    assert c.takes(nothing_beside(vision)) == (c.TEXT, c.IMAGES)
    both = {"model_type": "gemma4", "vision_config": {}, "audio_config": {}}
    assert c.takes(nothing_beside(both)) == (c.TEXT, c.IMAGES, c.AUDIO)
    # A null section is no tower.
    assert c.takes(only({"model_type": "gemma4", "audio_config": None})) == (c.TEXT,)


def test_a_whisper_takes_audio_with_no_audio_config():
    assert c.takes(only({"model_type": "whisper"})) == (c.AUDIO,)


def test_a_policy_takes_what_its_input_features_declare():
    config = {
        "type": "smolvla",
        "input_features": {
            "observation.images.image": {"type": "VISUAL"},
            "observation.state": {"type": "STATE"},
        },
    }
    assert c.takes(only(config)) == (c.TEXT, c.IMAGES, c.ROBOT_STATE)
    state = {"type": "smolvla", "input_features": {"s": {"type": "STATE"}}}
    assert c.takes(only(state)) == (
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
        c.takes(only(config))


# -- the grid by kind ------------------------------------------------------------------------


def test_gemma_4_e2b_is_converted_on_everything_but_video():
    cap = c.of("google/gemma-4-E2B-it", files_of("google/gemma-4-E2B-it"))
    assert cap.takes == (c.TEXT, c.IMAGES, c.AUDIO, c.VIDEO)
    for input in (c.TEXT, c.IMAGES, c.AUDIO):
        for stage in (c.TUNE, c.LITERTLM, c.ONNX):
            assert cap.grid[input][stage].accepted, (input, stage)
    assert {(h.input, h.stage) for h in built_holes(cap)} == VIDEO_HOLES
    assert cap.tool_calls == "gemma4"
    assert "google/gemma-4-E2B-it" in cap.decisions_measured


def test_a_picture_model_whose_onnx_folder_carries_text_only_has_a_hole():
    # Qwen 3.5's configs carry a vision_config; litetune trains it on text only.
    cap = c.of("Qwen/Qwen3.5-0.8B", files_of("Qwen/Qwen3.5-0.8B"))
    assert cap.takes == (c.TEXT, c.IMAGES, c.VIDEO)
    assert {(h.input, h.stage) for h in built_holes(cap)} == {
        (c.IMAGES, c.TUNE),
        (c.IMAGES, c.LITERTLM),
        (c.IMAGES, c.ONNX),
        *VIDEO_HOLES,
    }


def test_a_size_convert_onnx_has_not_built_is_a_hole_in_a_required_stage():
    cap = c.of("Qwen/Qwen3-8B", files_of("Qwen/Qwen3-8B"))
    onnx = cap.grid[c.TEXT][c.ONNX]
    assert onnx.status == "not_built"
    assert onnx.reason == onnx_convert.family_refusal("qwen-3", "Qwen/Qwen3-8B")
    assert [(h.input, h.stage) for h in built_holes(cap)] == [(c.TEXT, c.ONNX)]


def test_an_npu_that_is_not_built_is_no_hole():
    cap = c.of("Qwen/Qwen3-1.7B", files_of("Qwen/Qwen3-1.7B"))
    assert cap.grid[c.TEXT][c.NPU_QUALCOMM].status == "not_built"
    assert built_holes(cap) == []


def test_a_built_npu_must_take_every_input_the_model_takes():
    text = c.Cell("accepted", socs=("SM8750",))
    grid = {
        c.TEXT: {
            c.TUNE: c.Cell("accepted"),
            c.LITERTLM: text,
            c.ONNX: text,
            c.VERIFY_CPU: text,
            c.NPU_QUALCOMM: text,
        },
        c.IMAGES: {
            c.TUNE: c.Cell("accepted"),
            c.LITERTLM: text,
            c.ONNX: text,
            c.VERIFY_CPU: text,
            c.NPU_QUALCOMM: c.Cell("not_built", "text only"),
        },
    }
    cap = c.Capabilities("x/y", "llm", "f", (c.TEXT, c.IMAGES), grid)
    assert [(h.input, h.stage) for h in built_holes(cap)] == [(c.IMAGES, c.NPU_QUALCOMM)]


def test_an_input_with_no_cell_at_an_accepting_stage_is_a_hole():
    grid = {
        c.TEXT: {
            c.TUNE: c.Cell("accepted"),
            c.LITERTLM: c.Cell("accepted"),
            c.ONNX: c.Cell("accepted"),
            c.VERIFY_CPU: c.Cell("accepted"),
        },
        c.AUDIO: {
            c.TUNE: c.Cell("accepted"),
            c.LITERTLM: c.Cell("accepted"),
            c.VERIFY_CPU: c.Cell("accepted"),
        },
    }
    cap = c.Capabilities("x/y", "llm", "f", (c.TEXT, c.AUDIO), grid)
    assert [(h.input, h.stage) for h in built_holes(cap)] == [(c.AUDIO, c.ONNX)]


def test_embeddinggemma_2_is_refused_by_convert_onnx_and_bge_is_not(tmp_path):
    eg2 = c.of("google/embeddinggemma-2", files_of("google/embeddinggemma-2"))
    bge = c.of("BAAI/bge-small-en-v1.5", only({"model_type": "bert"}))
    assert eg2.kind == bge.kind == "embedding"
    assert eg2.grid[c.TEXT][c.ONNX].status == "refused"
    # In the words `convert onnx` refuses an embedding checkpoint with.
    from litetune.embedding_tune import DIRECTION

    said = onnx_convert.record_refusal(tmp_path, {"direction": DIRECTION})
    assert eg2.grid[c.TEXT][c.ONNX].reason == said
    assert bge.grid[c.TEXT][c.ONNX].accepted
    assert eg2.grid[c.TEXT][c.NPU_QUALCOMM].accepted
    assert not bge.grid[c.TEXT][c.NPU_QUALCOMM].accepted
    # EmbeddingGemma 2 takes audio and video; litetune tunes it on text and pictures.
    assert eg2.takes == (c.TEXT, c.IMAGES, c.AUDIO, c.VIDEO)
    assert eg2.grid[c.IMAGES][c.TUNE].accepted
    assert not eg2.grid[c.AUDIO][c.TUNE].accepted
    assert not eg2.grid[c.VIDEO][c.TUNE].accepted


SMOLVLA = {
    "type": "smolvla",
    "input_features": {"cam": {"type": "VISUAL"}, "state": {"type": "STATE"}},
}


def test_smolvla_is_converted_and_compiled_for_its_npu_on_every_input():
    cap = c.of("lerobot/smolvla_libero", only(SMOLVLA))
    assert cap.kind == "robot"
    for input in cap.takes:
        assert cap.grid[input][c.NPU_QUALCOMM].socs == vla_npu.NPU_SOCS
    assert built_holes(cap) == []


def test_a_groot_policy_is_refused_on_the_npu_in_vla_npus_words():
    cap = c.of("nvidia/gr00t", only(dict(SMOLVLA, type="groot")))
    npu = cap.grid[c.TEXT][c.NPU_QUALCOMM]
    assert npu.status == "refused"
    assert npu.reason == vla_npu.request_problem(vla_npu.NPU_SOCS, (vla_npu.PRECISION,), True)
    assert built_holes(cap) == []


def test_a_pi05_policy_is_converted_in_its_own_recipes_and_refused_on_the_npu():
    from litetune import vla_pi05_onnx

    cap = c.of(
        "lerobot/pi05_libero_finetuned_v044", only(config_of("lerobot/pi05_libero_finetuned_v044"))
    )
    assert cap.takes == (c.TEXT, c.IMAGES, c.ROBOT_STATE)
    assert cap.kind == "robot" and cap.family == "pi05"
    for input in cap.takes:
        npu = cap.grid[input][c.NPU_QUALCOMM]
        assert npu.status == "refused"
        assert npu.reason == vla_npu.request_problem(
            vla_npu.NPU_SOCS, (vla_npu.PRECISION,), False, pi05=True
        )
        assert cap.grid[input][c.ONNX].precisions == tuple(vla_pi05_onnx.RECIPES)
        assert cap.grid[input][c.LITERTLM].precisions == ("fp32", "fp16", "int8", "int4")
    assert built_holes(cap) == []


@pytest.mark.parametrize(
    "hub_id", ["openai/whisper-tiny", "openai/whisper-base", "openai/whisper-small"]
)
def test_a_whisper_is_tuned_and_converted_on_audio(hub_id):
    cap = c.of(hub_id, only({"model_type": "whisper"}))
    assert cap.kind == "stt"
    assert cap.takes == (c.AUDIO,)
    assert set(cap.grid[c.AUDIO]) == {c.TUNE, c.LITERTLM, c.ONNX, *c.VERIFY_STAGES}
    assert built_holes(cap) == []


def test_a_language_model_no_rule_names_is_an_error_not_text():
    with pytest.raises(c.UnknownArchitecture):
        c.of("someone/unknown-7b", only({"model_type": "llama"}))


def test_as_dict_is_json():
    cap = c.of("google/gemma-4-E2B-it", files_of("google/gemma-4-E2B-it"))
    said = json.loads(json.dumps(cap.as_dict()))
    assert said["grid"]["audio"]["convert.onnx"]["status"] == "accepted"
    npu = c.of("Qwen/Qwen3-0.6B", files_of("Qwen/Qwen3-0.6B")).as_dict()["grid"]["text"]
    assert npu["convert.npu.qualcomm"]["socs"] == list(llm_npu.NPU_SOCS)
    assert npu["convert.npu.qualcomm"]["conditions"]


def test_a_family_convert_onnx_turns_away_is_refused_not_unbuilt():
    # Gemma 4 26B-A4B falls to the generic `gemma-4` rule, which `onnx_convert.REFUSED_FAMILIES`
    # names: a refusal, not a size nobody has built yet.
    cap = c.of(
        "google/gemma-4-26B-A4B-it", nothing_beside({"model_type": "gemma4", "vision_config": {}})
    )
    assert cap.family == "gemma-4"
    onnx = cap.grid[c.TEXT][c.ONNX]
    assert onnx.status == "refused"
    assert onnx.reason == onnx_convert.family_refusal("gemma-4", "google/gemma-4-26B-A4B-it")
    assert cap.grid[c.IMAGES][c.ONNX].status == "refused"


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
    assert c.of(hub_id, files_of(hub_id)).tool_calls == wire


# -- refusals in the deciding module's words -------------------------------------------------


@pytest.mark.parametrize(
    ("hub_id", "family"),
    [
        ("google/gemma-4-E2B-it", "gemma-4-e2b"),
        ("google/gemma-4-E4B-it", "gemma-4-e4b"),
        ("Qwen/Qwen3.5-0.8B", "qwen-3.5"),
    ],
)
def test_a_blocked_npu_family_is_refused_in_the_npu_paths_words(hub_id, family):
    # `llm_npu.BLOCKED` names a known failure, which is a refusal.
    npu = c.of(hub_id, files_of(hub_id)).grid[c.TEXT][c.NPU_QUALCOMM]
    assert npu.status == "refused"
    assert npu.reason == llm_npu.family_problem(family, hub_id)


# -- precisions, SoCs and conditions -----------------------------------------------------------


def test_each_convert_stage_lists_the_precisions_its_command_takes():
    llm = c.of("Qwen/Qwen3-0.6B", files_of("Qwen/Qwen3-0.6B")).grid[c.TEXT]
    assert llm[c.LITERTLM].precisions == tuple(ALIASES)
    assert llm[c.ONNX].precisions == ("fp32", "fp16", "int8", "int4", "int4-tuned")
    robot = c.of("lerobot/smolvla_libero", only(SMOLVLA)).grid[c.TEXT]
    # `convert litertlm --recipe int4-tuned` is refused for a policy (`cli._tuned_int4_problem`).
    assert robot[c.LITERTLM].precisions == ("fp32", "fp16", "int8", "int4")
    assert robot[c.ONNX].precisions == tuple(vla_convert.RECIPES)
    stt = c.of("openai/whisper-tiny", only({"model_type": "whisper"})).grid[c.AUDIO]
    assert stt[c.LITERTLM].precisions == stt_litert.PRECISIONS
    assert stt[c.ONNX].precisions == stt_onnx.PRECISIONS


def test_embeddinggemma_2_compiles_pictures_for_the_socs_googles_vision_file_is_pinned_for():
    eg2 = c.of("google/embeddinggemma-2", files_of("google/embeddinggemma-2"))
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


@pytest.mark.parametrize("check", ["npu_request_problem", "npu_image_soc_problem"])
def test_an_embedding_npu_soc_its_export_refuses_is_not_listed(monkeypatch, check):
    """Every SoC passes both checks today; this pins that the grid asks them, per SoC."""
    refused = embedding_npu.NPU_SOCS[0]
    real = getattr(embedding_export, check)

    def refuse(socs, *args, **kwargs):
        return "no" if refused in socs else real(socs, *args, **kwargs)

    monkeypatch.setattr(embedding_export, check, refuse)
    eg2 = c.of("google/embeddinggemma-2", files_of("google/embeddinggemma-2"))
    images = eg2.grid[c.IMAGES][c.NPU_QUALCOMM]
    assert refused not in images.socs
    text = eg2.grid[c.TEXT][c.NPU_QUALCOMM]
    assert (refused in text.socs) is (check == "npu_image_soc_problem")


def test_bge_small_is_supported_on_the_one_input_it_takes():
    bge = c.of("BAAI/bge-small-en-v1.5", only({"model_type": "bert"}))
    assert bge.takes == (c.TEXT,)
    for stage in (c.TUNE, c.LITERTLM, c.ONNX):
        assert bge.grid[c.TEXT][stage].accepted, stage
    assert built_holes(bge) == []


def test_an_npu_family_given_a_picture_tower_is_turned_away_whole():
    # `convert --npu` refuses a checkpoint that takes more than text (`llm_npu.media_problem`),
    # so no input of it is built and no NPU hole follows.
    cap = c.of("Qwen/Qwen3-0.6B", nothing_beside(config_of("Qwen/Qwen3-0.6B", vision_config={})))
    said = llm_npu.media_problem("Qwen/Qwen3-0.6B", (c.TEXT, c.IMAGES))
    assert said is not None
    for input in cap.takes:
        assert cap.grid[input][c.NPU_QUALCOMM] == c.Cell("not_built", said)
    assert c.NPU_QUALCOMM not in {h.stage for h in built_holes(cap)}


# -- holes ---------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["embedding", "robot", "stt"])
def test_onnx_is_required_of_every_kind(kind):
    yes_ = c.Cell("accepted")
    grid = {
        c.TEXT: {
            c.TUNE: yes_,
            c.LITERTLM: yes_,
            c.ONNX: c.Cell("not_built", "x"),
            c.VERIFY_CPU: yes_,
        }
    }
    cap = c.Capabilities("x/y", kind, "f", (c.TEXT,), grid)
    assert [(h.input, h.stage) for h in built_holes(cap)] == [(c.TEXT, c.ONNX)]


def test_a_required_stage_is_a_hole_on_every_input_even_where_text_is_one_too():
    cap = c.of("Qwen/Qwen3.5-9B", nothing_beside({"model_type": "qwen3_5", "vision_config": {}}))
    holes = {(h.input, h.stage) for h in built_holes(cap)}
    assert {(c.TEXT, c.ONNX), (c.IMAGES, c.ONNX)} <= holes


def test_audio_is_tuned_only_where_a_spec_names_the_checkpoint():
    cap = c.of("Qwen/Qwen3-0.6B", files_of("Qwen/Qwen3-0.6B", audio_config={}))
    tune = cap.grid[c.AUDIO][c.TUNE]
    assert tune.status == "not_built"
    assert "llm_audio.AUDIO_SPECS" in tune.reason


def test_an_onnx_picture_folder_needs_both_the_family_and_the_checkpoints_spec():
    qwen = c.of("Qwen/Qwen3.5-0.8B", files_of("Qwen/Qwen3.5-0.8B")).grid[c.IMAGES][c.ONNX]
    assert "PICTURE_SIZES" in qwen.reason
    vl = c.of("LiquidAI/LFM2.5-VL-450M", files_of("LiquidAI/LFM2.5-VL-450M")).grid[c.IMAGES]
    assert vl[c.ONNX].accepted


def test_a_whisper_litetune_has_not_pinned_is_speech_and_not_built():
    cap = c.of("openai/whisper-large-v3", only({"model_type": "whisper"}))
    assert cap.kind == "stt"
    assert cap.takes == (c.AUDIO,)
    assert {h.stage for h in built_holes(cap)} == {c.TUNE, c.LITERTLM, c.ONNX}


# -- the rest of a language model's facts ----------------------------------------------------


def test_lora_files_say_why_in_the_rules_words():
    lfm = c.of("LiquidAI/LFM2.5-350M", files_of("LiquidAI/LFM2.5-350M"))
    rules = models.identify("LiquidAI/LFM2.5-350M")
    assert rules is not None
    assert lfm.lora_file is not None and lfm.lora_file.targets == ("attention",)
    assert [x.says for x in lfm.lora_file.conditions] == [rules.lora_mlp_refused]
    granite = c.of("ibm-granite/granite-4.1-3b", files_of("ibm-granite/granite-4.1-3b"))
    assert granite.lora_file is not None and granite.lora_file.status == "not_built"
    assert "lora_slots_exporter" in granite.lora_file.reason


@pytest.mark.parametrize("family", sorted(prepare.DECISION_MEASURED_ONCE))
def test_decisions_measured_are_the_familys(family):
    hub_id = prepare.DECISION_MEASURED_ONCE[family][0]
    assert (
        c.of(hub_id, files_of(hub_id)).decisions_measured == prepare.DECISION_MEASURED_ONCE[family]
    )


# -- the holes that remain on main, which PR 4 must close or waive (DESIGN §5.1) ---------------

HOLES_ON_MAIN = {
    "Qwen/Qwen3-8B": {(c.TEXT, c.ONNX)},
    **{
        q: {(c.IMAGES, c.TUNE), (c.IMAGES, c.LITERTLM), (c.IMAGES, c.ONNX), *VIDEO_HOLES}
        for q in ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B")
    },
    # Every other checkpoint whose files say it takes video (`inputs.video_evidence`) but
    # SmolVLM2, which a video spec names.
    **{
        hub_id: VIDEO_HOLES
        for hub_id in (
            "google/gemma-4-E2B-it",
            "google/gemma-4-E4B-it",
            "google/gemma-4-31B-it",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
            "OpenGVLab/InternVL3-1B-hf",
        )
    },
    "google/embeddinggemma-2": {
        (c.TEXT, c.ONNX),
        (c.IMAGES, c.ONNX),
        *(
            (input, stage)
            for input in (c.AUDIO, c.VIDEO)
            for stage in (c.TUNE, c.LITERTLM, c.ONNX, c.NPU_QUALCOMM, c.NPU_INTEL)
        ),
    },
}


def test_the_holes_that_remain_are_these():
    found = {}
    for hub_id in REVISIONS:
        holes = {(h.input, h.stage) for h in built_holes(c.of(hub_id, files_of(hub_id)))}
        if holes:
            found[hub_id] = holes
    assert found == HOLES_ON_MAIN


@pytest.mark.parametrize(
    ("hub_id", "base"),
    [
        ("unsloth/LFM2.5-VL-450M", "LiquidAI/LFM2.5-VL-450M"),
        ("unsloth/gemma-4-E2B-it", "google/gemma-4-E2B-it"),
    ],
)
def test_a_repack_gets_no_onnx_media_without_a_spec_of_its_own(hub_id, base):
    # The family has a picture ONNX path (a builder's `PICTURE_SIZES` or a mobius folder, which
    # for gemma-4-e2b takes audio too), but the specs match exact ids.
    cap = c.of(hub_id, files_of(base))
    assert cap.grid[c.TEXT][c.ONNX].accepted
    for input in cap.takes[1:]:
        onnx = cap.grid[input][c.ONNX]
        assert onnx.status == "not_built"
        assert (
            "llm_images.PICTURE_SPECS" in onnx.reason
            or "llm_audio.AUDIO_SPECS" in onnx.reason
            or "llm_video.VIDEO_SPECS" in onnx.reason
        )


@pytest.mark.parametrize(
    ("hub_id", "changed"),
    [
        # A 31B config that claims an audio tower: its mobius folder takes none.
        ("google/gemma-4-31B-it", {"audio_config": {}}),
        # An E2B config without its vision tower.
        ("google/gemma-4-E2B-it", {"vision_config": None}),
    ],
)
def test_convert_onnx_refuses_a_config_whose_towers_are_not_the_mobius_specs(hub_id, changed):
    files = files_of(hub_id, **changed)
    config = files.config
    cap = c.of(hub_id, files)
    exporter = onnx_convert.exporter_for(cap.family)
    assert isinstance(exporter, onnx_mobius.MobiusPath)
    said = onnx_mobius.config_refusal(config, exporter)
    assert said is not None
    for input in cap.takes:
        assert cap.grid[input][c.ONNX] == c.Cell("refused", said)


def test_convert_onnx_refuses_a_config_that_is_not_the_sizes():
    # Named Qwen3-0.6B, shaped like something else (`onnx_convert.config_refusal`).
    files = files_of("Qwen/Qwen3-0.6B", model_type="llama")
    config = files.config
    cap = c.of("Qwen/Qwen3-0.6B", files)
    size = onnx_convert.size_of("Qwen/Qwen3-0.6B")
    assert size is not None
    assert cap.grid[c.TEXT][c.ONNX] == c.Cell(
        "refused", onnx_convert.config_shape_refusal(config, size) or ""
    )


def test_a_hub_id_is_never_read_as_a_local_folder(tmp_path, monkeypatch):
    # A folder named like the id, holding another model's record, changes nothing.
    folder = tmp_path / "Qwen" / "Qwen3-0.6B"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    (folder / "litetune.json").write_text(
        json.dumps({"base_model": "google/gemma-4-E2B-it"}), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    # The record would make `picture_spec_for` answer with Gemma 4's spec.
    assert llm_images.picture_spec_for("Qwen/Qwen3-0.6B") is not None
    config = config_of("Qwen/Qwen3-0.6B", vision_config={}, audio_config={})
    cap = c.of("Qwen/Qwen3-0.6B", nothing_beside(config))
    assert cap.family == "qwen-3"
    for input in (c.IMAGES, c.AUDIO):
        for stage in (c.TUNE, c.LITERTLM):
            assert cap.grid[input][stage].status == "not_built", (input, stage)


def test_a_text_family_given_an_audio_tower_converts_no_audio():
    cap = c.of("Qwen/Qwen3-0.6B", files_of("Qwen/Qwen3-0.6B", audio_config={}))
    assert not cap.grid[c.AUDIO][c.LITERTLM].accepted
    assert "MobiusPath" in cap.grid[c.AUDIO][c.ONNX].reason


@pytest.mark.parametrize("spec", llm_images.PICTURE_SPECS, ids=lambda s: s.model)
def test_a_litertlm_tower_is_the_one_the_specs_export_flags_add(spec):
    # Independent of `tune`: what `convert litertlm` exports is `PictureSpec.export_flags`.
    cap = c.of(spec.model, files_of(spec.model))
    flags = set(spec.export_flags)
    assert cap.grid[c.IMAGES][c.LITERTLM].accepted == ("--export_vision_encoder=True" in flags)
    if c.AUDIO in cap.takes:
        assert cap.grid[c.AUDIO][c.LITERTLM].accepted == ("--export_audio_encoder=True" in flags)
    assert "--export_vision_encoder=True" in llm_images.EXPORT_FLAGS
    assert "--export_audio_encoder=True" in llm_audio.EXPORT_FLAGS


def test_a_family_s_unloadable_recipes_are_not_listed(monkeypatch):
    from dataclasses import replace

    rules = models.identify_name("Qwen/Qwen3-0.6B")
    assert rules is not None
    monkeypatch.setattr(
        models,
        "identify_name",
        # What `int4` and `int4-tuned` stand for (`recipes.resolve`).
        lambda name: replace(rules, unloadable_recipes=("dynamic_wi4b32_emb8_afp32",)),
    )
    cap = c.of("Qwen/Qwen3-0.6B", files_of("Qwen/Qwen3-0.6B"))
    cell = cap.grid[c.TEXT][c.LITERTLM]
    assert cell.precisions == ("fp32", "fp16", "int8")
    # A condition belongs to a precision the cell lists, or to none.
    assert cell.conditions == ()


def test_a_built_npu_must_be_built_for_the_same_socs_on_every_input():
    yes_ = c.Cell("accepted")
    grid = {
        c.TEXT: {**dict.fromkeys(c.REQUIRED, yes_), c.NPU_QUALCOMM: c._npu(("A", "B"))},
        c.IMAGES: {**dict.fromkeys(c.REQUIRED, yes_), c.NPU_QUALCOMM: c._npu(("A",))},
    }
    cap = c.Capabilities("x/y", "llm", "f", (c.TEXT, c.IMAGES), grid)
    [hole] = cap.holes()
    assert (hole.input, hole.stage) == (c.IMAGES, c.NPU_QUALCOMM)
    assert "B" in hole.cell.reason


def test_an_npu_cell_with_no_soc_is_not_built():
    assert c._npu(()).status == "not_built"
    assert c._npu(("SM8750",), ("int8",)) == c.Cell(
        "accepted", precisions=("int8",), socs=("SM8750",)
    )


@pytest.mark.parametrize(
    ("flags", "images", "audio"),
    [
        (llm_images.MULTIMODAL_EXPORT_FLAGS, True, True),
        (llm_images.EXPORT_FLAGS, True, False),
        (("--task=multimodal_lm", "--export_audio_encoder=True"), False, True),
    ],
    ids=["both-towers", "vision-only", "audio-only"],
)
def test_the_litertlm_media_cells_follow_the_export_flags_not_tune(
    monkeypatch, flags, images, audio
):
    from dataclasses import replace

    spec = llm_images.spec_named("google/gemma-4-E2B-it")
    assert spec is not None and spec.takes_audio
    changed = replace(spec, export_flags=flags)
    monkeypatch.setattr(llm_images, "spec_named", lambda name: changed)
    cap = c.of("google/gemma-4-E2B-it", files_of("google/gemma-4-E2B-it"))
    assert cap.grid[c.IMAGES][c.TUNE].accepted and cap.grid[c.AUDIO][c.TUNE].accepted
    assert cap.grid[c.IMAGES][c.LITERTLM].accepted is images
    assert cap.grid[c.AUDIO][c.LITERTLM].accepted is audio


# -- 1b: verify cells, the schema, routing and the predicates' own kinds ----------------------


def test_verify_is_required_and_not_derived_yet():
    for hub_id in REVISIONS:
        cap = c.of(hub_id, files_of(hub_id))
        for input in cap.takes:
            for stage in c.VERIFY_STAGES:
                assert cap.grid[input][stage] == c.Cell("not_built", c.VERIFY_NOT_DERIVED)
        verify_holes = {(h.input, h.stage) for h in cap.holes()} - {
            (h.input, h.stage) for h in built_holes(cap)
        }
        assert verify_holes == {(input, c.VERIFY_CPU) for input in cap.takes}, hub_id
    assert c.VERIFY_CPU in c.REQUIRED
    assert not {c.VERIFY_GPU, c.VERIFY_NPU} & set(c.REQUIRED)


def test_as_dict_carries_the_schema_and_typed_conditions():
    said = c.of("Qwen/Qwen3-0.6B", files_of("Qwen/Qwen3-0.6B")).as_dict()
    assert said["schema"] == c.SCHEMA
    npu = said["grid"]["text"]["convert.npu.qualcomm"]
    assert npu["conditions"] == [
        {
            "kind": "checkpoint",
            "says": f"{llm_npu.MEASURED_PARAMETERS['qwen-3']:,} parameters, within 1%",
            "source": "llm_npu.MEASURED_PARAMETERS",
        }
    ]
    assert said["lora_file"] == {"status": "accepted", "targets": ["attention", "mlp"]}


def test_int4_tuned_carries_what_it_needs_beyond_the_checkpoint():
    cell = c.of("Qwen/Qwen3-0.6B", files_of("Qwen/Qwen3-0.6B")).grid[c.TEXT][c.LITERTLM]
    assert "int4-tuned" in cell.precisions
    tuned = [x for x in cell.conditions if x.precision == "int4-tuned"]
    assert {x.kind for x in tuned} == {"machine", "request"}
    assert {x.source for x in tuned} == {
        "int4_tune.probe",
        "export.ExportRequest.int4_tuned_problem",
        "recipes.tuned_int4_problem",
    }
    said = c.of("Qwen/Qwen3-0.6B", files_of("Qwen/Qwen3-0.6B")).as_dict()
    shown = said["grid"]["text"][c.LITERTLM]["conditions"]
    assert {x.get("precision") for x in shown} == {"int4-tuned"}


@pytest.mark.parametrize(
    ("hub_id", "config", "kind"),
    [
        ("someone/my-policy", config_of("lerobot/smolvla_libero"), "robot"),
        ("someone/whisper-ft", {"model_type": "whisper"}, "stt"),
        ("BAAI/bge-small-en-v1.5", config_of("BAAI/bge-small-en-v1.5"), "embedding"),
        ("Qwen/Qwen3-0.6B", config_of("Qwen/Qwen3-0.6B"), "llm"),
    ],
)
def test_the_kind_is_the_commands_routing(hub_id, config, kind):
    assert c.kind_of(hub_id, config) == kind


@pytest.mark.parametrize(
    ("hub_id", "config", "kind"),
    [
        # A config both a policy and Whisper takes the policy path, as `cli` asks it first.
        ("someone/x", {**config_of("lerobot/smolvla_libero"), "model_type": "whisper"}, "robot"),
        # An embedding id with a Whisper config is Whisper: the config is asked before the id.
        ("BAAI/bge-small-en-v1.5", {"model_type": "whisper"}, "stt"),
        ("BAAI/bge-small-en-v1.5", config_of("lerobot/smolvla_libero"), "robot"),
    ],
)
def test_the_routing_predicates_are_asked_in_the_commands_order(hub_id, config, kind):
    assert c.kind_of(hub_id, config) == kind


def _resolves(source: str) -> bool:
    import importlib

    module, _, rest = source.partition(".")
    found: Any = importlib.import_module(f"litetune.{module}")
    for name in rest.split("."):
        if not hasattr(found, name):
            return False
        found = getattr(found, name)
    return True


def test_every_condition_names_the_code_that_decides_it():
    sources = {
        condition.source
        for hub_id in REVISIONS
        for cap in [c.of(hub_id, files_of(hub_id))]
        for row in cap.grid.values()
        for cell in row.values()
        for condition in cell.conditions
    } | {
        condition.source
        for hub_id in REVISIONS
        for cap in [c.of(hub_id, files_of(hub_id))]
        if cap.lora_file is not None
        for condition in cap.lora_file.conditions
    }
    assert "models.ModelRules.lora_mlp_refused" in sources
    assert [s for s in sources if not _resolves(s)] == []


@pytest.mark.parametrize("hub_id", ["google/gemma-4-E2B-it", "Qwen/Qwen3.5-0.8B"])
def test_a_blocked_family_with_towers_gets_the_same_reason_from_grid_and_command(hub_id):
    files = files_of(hub_id)
    cell = c.of(hub_id, files).grid[c.TEXT][c.NPU_QUALCOMM]
    family = models.identify_name(hub_id).family
    said = llm_npu.request_problem(
        ("SM8750",),
        1024,
        family=family,
        identity=hub_id,
        decision=False,
        takes=inputs.takes(files),
    )
    assert inputs.takes(files) != (c.TEXT,)
    assert (cell.status, cell.reason) == ("refused", said)


def test_an_onnx_refusal_says_its_kind_itself():
    assert onnx_convert.family_verdict("gemma-4", "google/gemma-4-26B-A4B-it").kind == "refused"
    assert onnx_convert.family_verdict("qwen-3", "Qwen/Qwen3-8B").kind == "not_built"
    assert onnx_convert.family_verdict("qwen-3", "Qwen/Qwen3-0.6B") is None
    assert llm_npu.family_verdict("functiongemma", "google/functiongemma-270m-it").kind == (
        "refused"
    )
    assert llm_npu.family_verdict("gemma-3-text", "google/gemma-3-1b-it").kind == "not_built"


def test_an_exported_embedding_family_s_npu_is_a_flag_its_convert_does_not_read():
    bge = c.of("BAAI/bge-small-en-v1.5", files_of("BAAI/bge-small-en-v1.5"))
    from litetune import embedding_models

    assert ("npu", "--npu") in embedding_models.ENCODER_EXPORT_UNREAD_FLAGS
    for stage in c.NPU_STAGES:
        assert "ENCODER_EXPORT_UNREAD_FLAGS" in bge.grid[c.TEXT][stage].reason


def test_a_tower_section_that_is_not_an_object_is_no_tower():
    config = {"model_type": "qwen3", "vision_config": True, "audio_config": "x"}
    assert c.takes(only(config)) == (c.TEXT,)


# Families of `models.RULES` that name no checkpoint of their own, and why.
RULE_FAMILIES_WITHOUT_A_CHECKPOINT = {
    # The rule for a Gemma 4 size litetune has no own rule for (26B-A4B and the like).
    "gemma-4",
    # Matches a config alone, where the name cannot tell Gemma 3 from FunctionGemma.
    "gemma3-text-unidentified",
}


def test_every_family_the_code_holds_has_a_snapshot():
    snapshot_families = set()
    for hub_id in REVISIONS:
        rules = models.identify_name(hub_id)
        if rules is not None:
            snapshot_families.add(rules.family)
    missing = {r.family for r in models.RULES} - snapshot_families
    assert missing == RULE_FAMILIES_WITHOUT_A_CHECKPOINT
    from litetune import embedding_models, stt_dataset, vla_dataset

    assert {f.model for f in embedding_models.FAMILIES} <= set(REVISIONS)
    assert set(stt_dataset.MODELS) <= set(REVISIONS)
    for policy in vla_dataset.POLICY_TYPES:
        assert any(config_of(h).get("type") == policy for h in REVISIONS), policy
    # The pinned revisions are the code's where the code pins one.
    for family in embedding_models.FAMILIES:
        assert REVISIONS[family.model] == family.revision
    for model, revision in stt_dataset.MODELS.items():
        assert REVISIONS[model] == revision


# -- video --------------------------------------------------------------------------------------


HUB_SMOLVLM2 = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def test_the_schema_is_the_second_since_takes_reads_processor_files():
    assert c.SCHEMA == "litetune.capabilities/2"


def test_smolvlm2s_video_is_tuned_and_converted_as_its_pictures_are():
    assert llm_video.video_spec_named(HUB_SMOLVLM2) is llm_video.SMOLVLM2_500M_VIDEO
    cap = c.of(HUB_SMOLVLM2, files_of(HUB_SMOLVLM2))
    assert cap.takes == (c.TEXT, c.IMAGES, c.VIDEO)
    assert cap.grid[c.VIDEO][c.TUNE] == c.Cell("accepted")
    # Each convert cell is the picture's, precisions and conditions too.
    for stage in (c.LITERTLM, c.ONNX):
        assert cap.grid[c.VIDEO][stage].accepted, stage
        assert cap.grid[c.VIDEO][stage] == cap.grid[c.IMAGES][stage], stage
    assert cap.grid[c.VIDEO][c.LITERTLM] == cap.grid[c.TEXT][c.LITERTLM]
    # The NPU turns the whole checkpoint away, video with the rest.
    assert cap.grid[c.VIDEO][c.NPU_QUALCOMM] == cap.grid[c.TEXT][c.NPU_QUALCOMM]
    assert built_holes(cap) == []


def test_tune_reads_a_video_split_for_the_spec_the_cell_names():
    # The cell is accepted by the table `tune` and `prepare` read a split by.
    assert llm_video.split_media_for(HUB_SMOLVLM2) == ("image", "video")
    assert "video" not in llm_audio.split_media_for("google/gemma-4-E2B-it")


def _smolvlm2_with(monkeypatch, **changed: Any) -> c.Capabilities:
    spec = dataclasses.replace(llm_video.SMOLVLM2_500M_VIDEO, **changed)
    monkeypatch.setattr(llm_video, "video_spec_named", lambda name: spec)
    return c.of(HUB_SMOLVLM2, files_of(HUB_SMOLVLM2))


def test_a_video_bundle_needs_the_cache_its_spec_does(monkeypatch):
    rules = models.identify_name(HUB_SMOLVLM2)
    assert rules is not None
    [flag] = [f for f in rules.required_flags if f.name == "--cache_length"]
    cache = int(flag.value or 0)
    assert cache == llm_video.SMOLVLM2_500M_VIDEO.cache_length
    # At the rule's own cache, accepted; one token more than it gives, not built.
    assert _smolvlm2_with(monkeypatch, cache_length=cache).grid[c.VIDEO][c.LITERTLM].accepted
    cell = _smolvlm2_with(monkeypatch, cache_length=cache + 1).grid[c.VIDEO][c.LITERTLM]
    assert cell.status == "not_built"
    assert f"a cache of {cache} tokens" in cell.reason and str(cache + 1) in cell.reason
    # The pictures do not need it.
    assert _smolvlm2_with(monkeypatch, cache_length=cache + 1).grid[c.IMAGES][c.LITERTLM].accepted


def test_a_video_bundle_of_a_family_with_no_cache_flag_is_not_built(monkeypatch):
    rules = models.identify_name(HUB_SMOLVLM2)
    assert rules is not None
    # Another flag with a number for its value is not a cache length.
    kept = (
        *(f for f in rules.required_flags if f.name != "--cache_length"),
        models.RequiredFlag(name="--prefill_lengths", value="16384"),
    )
    monkeypatch.setattr(
        models, "identify_name", lambda name: dataclasses.replace(rules, required_flags=kept)
    )
    cap = c.of(HUB_SMOLVLM2, files_of(HUB_SMOLVLM2))
    cell = cap.grid[c.VIDEO][c.LITERTLM]
    assert cell.status == "not_built" and "the default cache" in cell.reason
    assert cap.grid[c.IMAGES][c.LITERTLM].accepted


def test_a_video_bundle_needs_its_pictures_vision_tower(monkeypatch):
    picture = dataclasses.replace(
        llm_video.SMOLVLM2_500M_VIDEO.picture, export_flags=("--task=multimodal_lm",)
    )
    cell = _smolvlm2_with(monkeypatch, picture=picture).grid[c.VIDEO][c.LITERTLM]
    assert cell.status == "not_built" and "images tower" in cell.reason


def test_a_video_onnx_folder_needs_a_vision_graph_that_takes_every_frame(monkeypatch):
    from litetune import onnx_own_layout

    spec = llm_video.SMOLVLM2_500M_VIDEO
    assert onnx_own_layout.frames_problem(spec) is None
    bound = onnx_own_layout.VISION_BATCH[spec.picture.family]
    assert bound >= spec.max_frames
    # One frame more than the graph takes in a run.
    cap = _smolvlm2_with(monkeypatch, max_frames=bound + 1)
    cell = cap.grid[c.VIDEO][c.ONNX]
    assert cell.status == "not_built"
    assert cell.reason == onnx_own_layout.frames_problem(
        dataclasses.replace(spec, max_frames=bound + 1)
    )
    assert cap.grid[c.IMAGES][c.ONNX].accepted


@pytest.mark.parametrize("over_the_bound", [False, True])
def test_a_video_onnx_cell_is_the_pictures_where_those_are_not_built(monkeypatch, over_the_bound):
    from litetune import onnx_own_layout

    monkeypatch.setattr(llm_images, "spec_named", lambda name: None)
    bound = onnx_own_layout.VISION_BATCH[llm_video.SMOLVLM2_500M_VIDEO.picture.family]
    frames = bound + 1 if over_the_bound else llm_video.SMOLVLM2_500M_VIDEO.max_frames
    # The pictures' reason comes first, whatever the frames are.
    cap = _smolvlm2_with(monkeypatch, max_frames=frames)
    assert not cap.grid[c.IMAGES][c.ONNX].accepted
    assert cap.grid[c.VIDEO][c.ONNX] == cap.grid[c.IMAGES][c.ONNX]


@pytest.mark.parametrize("hub_id", ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"])
def test_qwen_3_5s_video_is_not_built_for_the_reason_the_table_gives(hub_id):
    cap = c.of(hub_id, files_of(hub_id))
    assert cap.family == "qwen-3.5"
    said = llm_video.VIDEO_NOT_BUILT["qwen-3.5"]
    for stage in (c.TUNE, c.LITERTLM, c.ONNX):
        assert cap.grid[c.VIDEO][stage] == c.Cell("not_built", said), stage


@pytest.mark.parametrize(
    "hub_id",
    [
        "google/gemma-4-E2B-it",
        "google/gemma-4-E4B-it",
        "google/gemma-4-31B-it",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
        "OpenGVLab/InternVL3-1B-hf",
    ],
)
def test_a_video_checkpoint_without_a_spec_says_so(hub_id):
    assert llm_video.video_spec_named(hub_id) is None
    cap = c.of(hub_id, files_of(hub_id))
    said = f"llm_video.VIDEO_SPECS has no entry for {hub_id}"
    for stage in (c.TUNE, c.LITERTLM, c.ONNX):
        assert cap.grid[c.VIDEO][stage] == c.Cell("not_built", said), stage


def test_lfm2_5_vl_has_no_video_row():
    cap = c.of("LiquidAI/LFM2.5-VL-450M", files_of("LiquidAI/LFM2.5-VL-450M"))
    assert cap.takes == (c.TEXT, c.IMAGES)
    assert c.VIDEO not in cap.grid
    assert built_holes(cap) == []


def test_a_vision_checkpoint_known_by_its_config_alone_gets_no_grid():
    with pytest.raises(c.UnknownArchitecture, match="config.json alone"):
        c.of(HUB_SMOLVLM2, c.CheckpointFiles.config_only(config_of(HUB_SMOLVLM2)))


def test_a_video_row_on_an_npu_family_is_turned_away_with_the_rest():
    cap = c.of("Qwen/Qwen3-0.6B", nothing_beside(config_of("Qwen/Qwen3-0.6B", vision_config={})))
    assert c.VIDEO not in cap.takes
    files = dataclasses.replace(
        nothing_beside(config_of("Qwen/Qwen3-0.6B", vision_config={})),
        video_preprocessor_config={},
    )
    cap = c.of("Qwen/Qwen3-0.6B", files)
    said = llm_npu.media_problem("Qwen/Qwen3-0.6B", (c.TEXT, c.IMAGES, c.VIDEO))
    assert said is not None and "video" in said
    assert cap.grid[c.VIDEO][c.NPU_QUALCOMM] == c.Cell("not_built", said)


def test_a_mobius_folders_video_is_held_to_the_frames_a_run_takes(monkeypatch):
    # No mobius family has a video spec today; given one, its folder lays out no vision graph
    # of litetune's own, so the frames of a video in one run are not declared.
    from litetune import onnx_own_layout

    picture = llm_images.spec_named("google/gemma-4-E2B-it")
    assert picture is not None
    spec = dataclasses.replace(llm_video.SMOLVLM2_500M_VIDEO, picture=picture)
    monkeypatch.setattr(llm_video, "video_spec_named", lambda name: spec)
    cap = c.of("google/gemma-4-E2B-it", files_of("google/gemma-4-E2B-it"))
    assert cap.grid[c.IMAGES][c.ONNX].accepted
    assert cap.grid[c.VIDEO][c.ONNX] == c.Cell("not_built", onnx_own_layout.frames_problem(spec))
