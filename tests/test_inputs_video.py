"""`inputs.takes` on video: the five signals a checkpoint's files give, each counted only with a
vision tower, and no answer from config.json alone for a checkpoint that has one."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from llm_video_fixtures import (
    EVERY_FILE,
    FIXTURES,
    PROCESSORS,
    REVISIONS,
    TEMPLATES,
    config_of,
    files_of,
    nothing_beside,
    slug,
)

from litetune import inputs, llm_npu
from litetune.inputs import CheckpointFileError, CheckpointFiles, UnknownArchitecture

VISION = {"model_type": "x_vl", "vision_config": {"hidden_size": 8}}

# Each signal alone, set over a vision model's files that give none.
SIGNALS = {
    "config.json video_token_id": {"config": {**VISION, "video_token_id": 7}},
    "preprocessor_config.json video_sampling": {
        "preprocessor_config": {"video_sampling": {"fps": 1}}
    },
    "processor_config.json video_processor": {"processor_config": {"video_processor": {}}},
    "video_preprocessor_config.json": {"video_preprocessor_config": {}},
    "chat template video branch": {
        "chat_template": "{% if item['type'] == 'video' %}<video>{% endif %}"
    },
}


def test_inputs_are_in_their_order_with_video_after_audio():
    assert inputs.INPUTS == ("text", "images", "audio", "video", "robot_state")


@pytest.mark.parametrize("signal", sorted(SIGNALS))
def test_each_signal_alone_says_video(signal):
    files = dataclasses.replace(nothing_beside(VISION), **SIGNALS[signal])
    assert inputs.video_evidence(files) == (signal,)
    assert inputs.takes(files) == (inputs.TEXT, inputs.IMAGES, inputs.VIDEO)


def test_no_signal_is_no_video():
    files = dataclasses.replace(
        nothing_beside(VISION),
        preprocessor_config={"size": {"longest_edge": 512}},
        processor_config={"image_processor": {}},
        chat_template="{% if item['type'] == 'image' %}<image>{% endif %} a video",
    )
    assert inputs.video_evidence(files) == ()
    assert inputs.takes(files) == (inputs.TEXT, inputs.IMAGES)


@pytest.mark.parametrize("signal", sorted(SIGNALS))
def test_a_signal_without_a_vision_tower_is_no_video(signal):
    changed = dict(SIGNALS[signal])
    changed["config"] = {**changed.get("config", VISION), "vision_config": None}
    files = dataclasses.replace(nothing_beside(VISION), **changed)
    assert inputs.video_evidence(files) == (signal,)
    assert inputs.takes(files) == (inputs.TEXT,)


@pytest.mark.parametrize("value", [None, True, "7", 7.0], ids=["null", "bool", "string", "float"])
def test_a_video_token_id_that_is_not_an_id_is_no_signal(value):
    files = nothing_beside({**VISION, "video_token_id": value})
    assert inputs.video_evidence(files) == ()


@pytest.mark.parametrize(
    "branch",
    [
        "{%- elif content['type'] == 'video' %}",
        '{%- elif content["type"]=="video" %}',
        "{%- elif 'video' in item or item.type == 'video' %}",
        "{%- elif item.get('type') == 'video' -%}",
        "{%- elif part.get( 'type' ) == \"video\" -%}",
    ],
)
def test_the_template_branch_is_read_in_each_spelling(branch):
    assert inputs.VIDEO_TEMPLATE_BRANCH.search(branch)


@pytest.mark.parametrize(
    "text",
    [
        "{%- if item['type'] == 'image' %}",
        "{%- if item['type'] != 'video' %}",
        "{{ 'video' }}",
        "{%- if item.types == 'video' %}",
    ],
)
def test_what_is_no_video_branch(text):
    assert inputs.VIDEO_TEMPLATE_BRANCH.search(text) is None


# -- not silent ------------------------------------------------------------------------------


def test_a_vision_tower_known_by_its_config_alone_is_refused():
    with pytest.raises(UnknownArchitecture, match="cannot be ruled out from config.json alone"):
        inputs.takes(CheckpointFiles.config_only(VISION))


@pytest.mark.parametrize("unread", inputs.PROCESSOR_FILES)
def test_one_processor_file_not_looked_for_is_enough_to_refuse(unread):
    files = dataclasses.replace(nothing_beside(VISION), looked_for=EVERY_FILE - {unread})
    with pytest.raises(UnknownArchitecture, match=unread):
        inputs.takes(files)


def test_a_checkpoint_without_a_vision_tower_is_answered_from_its_config():
    config = {"model_type": "qwen3", "audio_config": {}}
    assert inputs.takes(CheckpointFiles.config_only(config)) == (inputs.TEXT, inputs.AUDIO)


# -- the checkpoints' own files --------------------------------------------------------------

EVIDENCE = {
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": ("preprocessor_config.json video_sampling",),
    **{
        q: (
            "config.json video_token_id",
            "video_preprocessor_config.json",
            "chat template video branch",
        )
        for q in ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B")
    },
    **{
        g: (
            "config.json video_token_id",
            "processor_config.json video_processor",
            "chat template video branch",
        )
        for g in (
            "google/gemma-4-E2B-it",
            "google/gemma-4-E4B-it",
            "google/gemma-4-31B-it",
            "google/embeddinggemma-2",
        )
    },
    # Its template is not committed (`TEMPLATES`); it has a video branch, as Gemma 4's.
    **{
        b: ("config.json video_token_id", "processor_config.json video_processor")
        for b in (
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
        )
    },
    "OpenGVLab/InternVL3-1B-hf": ("chat template video branch",),
    "LiquidAI/LFM2.5-VL-450M": (),
}


@pytest.mark.parametrize("hub_id", sorted(EVIDENCE))
def test_a_checkpoints_files_say_what_they_say(hub_id):
    files = files_of(hub_id)
    assert inputs.video_evidence(files) == EVIDENCE[hub_id]
    assert (inputs.VIDEO in inputs.takes(files)) is bool(EVIDENCE[hub_id])


def test_every_checkpoint_with_a_vision_tower_has_its_processor_files():
    towers = {h for h in REVISIONS if inputs.has_vision(config_of(h))}
    # The robot policies' configs declare their cameras as input features, not a tower.
    assert towers == set(TEMPLATES) == set(EVIDENCE)
    assert {p.name for p in PROCESSORS.iterdir() if p.is_dir()} == {slug(h) for h in TEMPLATES}


def test_lfm2_5_vl_takes_no_video():
    files = files_of("LiquidAI/LFM2.5-VL-450M")
    assert inputs.takes(files) == (inputs.TEXT, inputs.IMAGES)
    assert files.chat_template is not None and "video" not in files.chat_template


def _folder(tmp_path: Path, hub_id: str) -> Path:
    """The checkpoint's snapshot as a folder, its template in the file it ships."""
    folder = tmp_path / slug(hub_id)
    folder.mkdir()
    (folder / inputs.CONFIG).write_text(json.dumps(config_of(hub_id)), encoding="utf-8")
    for file in (PROCESSORS / slug(hub_id)).iterdir():
        (folder / file.name).write_bytes(file.read_bytes())
    template = TEMPLATES[hub_id]
    if template is not None:
        text = (FIXTURES / template).read_text(encoding="utf-8")
        if hub_id.startswith("HuggingFaceTB/"):
            # SmolVLM2 ships chat_template.json, whose string the fixture holds.
            (folder / inputs.CHAT_TEMPLATE_JSON).write_text(
                json.dumps({"chat_template": text}), encoding="utf-8"
            )
        else:
            (folder / inputs.CHAT_TEMPLATE_JINJA).write_text(text, encoding="utf-8")
    return folder


@pytest.mark.parametrize("hub_id", sorted(EVIDENCE))
def test_from_dir_reads_a_checkpoint_folder_as_the_snapshot_says(tmp_path, hub_id):
    read = CheckpointFiles.from_dir(_folder(tmp_path, hub_id))
    expected = files_of(hub_id)
    assert dataclasses.replace(read, looked_for=EVERY_FILE) == expected
    assert inputs.video_evidence(read) == EVIDENCE[hub_id]


# -- reading a folder ------------------------------------------------------------------------


def _write(folder: Path, name: str, value: object) -> None:
    text = value if isinstance(value, str) else json.dumps(value)
    (folder / name).write_text(text, encoding="utf-8")


def test_an_absent_file_is_none_and_was_looked_for(tmp_path):
    _write(tmp_path, inputs.CONFIG, VISION)
    read = CheckpointFiles.from_dir(tmp_path)
    assert read == CheckpointFiles(config=VISION, looked_for=EVERY_FILE | {inputs.TOKENIZER_CONFIG})
    assert inputs.takes(read) == (inputs.TEXT, inputs.IMAGES)


def test_a_folder_without_a_config_is_refused(tmp_path):
    with pytest.raises(CheckpointFileError, match="no config.json"):
        CheckpointFiles.from_dir(tmp_path)


@pytest.mark.parametrize(
    "name",
    [
        inputs.CONFIG,
        inputs.PREPROCESSOR_CONFIG,
        inputs.PROCESSOR_CONFIG,
        inputs.VIDEO_PREPROCESSOR_CONFIG,
        inputs.CHAT_TEMPLATE_JSON,
        inputs.TOKENIZER_CONFIG,
    ],
)
@pytest.mark.parametrize(
    ("bad", "said"),
    [("{not json", "not JSON"), ("[1, 2]", "not a JSON object"), ("null", "not a JSON object")],
    ids=["invalid", "list", "null"],
)
def test_a_file_that_is_there_and_not_an_object_is_refused(tmp_path, name, bad, said):
    _write(tmp_path, inputs.CONFIG, VISION)
    _write(tmp_path, name, bad)
    with pytest.raises(CheckpointFileError, match=f"{name}: {said}"):
        CheckpointFiles.from_dir(tmp_path)


def test_a_file_that_is_not_utf8_is_refused(tmp_path):
    _write(tmp_path, inputs.CONFIG, VISION)
    (tmp_path / inputs.CHAT_TEMPLATE_JINJA).write_bytes(b"\xff\xfe{% if %}")
    with pytest.raises(CheckpointFileError, match="chat_template.jinja"):
        CheckpointFiles.from_dir(tmp_path)


def test_chat_template_json_wins_over_the_jinja_file_as_the_processor_loads_them(tmp_path):
    _write(tmp_path, inputs.CONFIG, VISION)
    _write(tmp_path, inputs.CHAT_TEMPLATE_JSON, {"chat_template": "from json"})
    _write(tmp_path, inputs.CHAT_TEMPLATE_JINJA, "from jinja")
    _write(tmp_path, inputs.TOKENIZER_CONFIG, {"chat_template": "from tokenizer"})
    read = CheckpointFiles.from_dir(tmp_path)
    assert read.chat_template == "from json"
    assert inputs.TOKENIZER_CONFIG not in read.looked_for
    (tmp_path / inputs.CHAT_TEMPLATE_JSON).unlink()
    assert CheckpointFiles.from_dir(tmp_path).chat_template == "from jinja"


def test_a_chat_template_json_without_a_template_string_is_refused(tmp_path):
    _write(tmp_path, inputs.CONFIG, VISION)
    _write(tmp_path, inputs.CHAT_TEMPLATE_JSON, {"chat_template": ["x"]})
    with pytest.raises(CheckpointFileError, match="not a string"):
        CheckpointFiles.from_dir(tmp_path)


@pytest.mark.parametrize(
    ("template", "read"),
    [
        ("plain", "plain"),
        ([{"name": "tool_use", "template": "t"}, {"name": "default", "template": "d"}], "d"),
        (None, None),
    ],
    ids=["string", "named-list", "null"],
)
def test_the_tokenizers_template_is_read_without_a_template_file(tmp_path, template, read):
    _write(tmp_path, inputs.CONFIG, VISION)
    _write(tmp_path, inputs.TOKENIZER_CONFIG, {"chat_template": template})
    files = CheckpointFiles.from_dir(tmp_path)
    assert files.chat_template == read
    assert inputs.TOKENIZER_CONFIG in files.looked_for


@pytest.mark.parametrize(
    "template",
    [[{"name": "tool_use", "template": "t"}], 7],
    ids=["list-without-default", "number"],
)
def test_a_tokenizer_template_this_cannot_read_is_refused(tmp_path, template):
    _write(tmp_path, inputs.CONFIG, VISION)
    _write(tmp_path, inputs.TOKENIZER_CONFIG, {"chat_template": template})
    with pytest.raises(CheckpointFileError, match="default"):
        CheckpointFiles.from_dir(tmp_path)


# -- llm_npu reads the folder ----------------------------------------------------------------


def test_npu_reads_video_from_the_checkpoints_processor_files(tmp_path):
    _write(tmp_path, inputs.CONFIG, VISION)
    assert llm_npu._checkpoint_takes(tmp_path) == (inputs.TEXT, inputs.IMAGES)
    _write(tmp_path, inputs.VIDEO_PREPROCESSOR_CONFIG, {})
    assert llm_npu._checkpoint_takes(tmp_path) == (inputs.TEXT, inputs.IMAGES, inputs.VIDEO)


def test_npu_refuses_a_processor_file_it_cannot_read(tmp_path):
    _write(tmp_path, inputs.CONFIG, VISION)
    _write(tmp_path, inputs.PROCESSOR_CONFIG, "{not json")
    with pytest.raises(CheckpointFileError):
        llm_npu._checkpoint_takes(tmp_path)


def test_npu_reads_a_text_checkpoint_as_before(tmp_path):
    assert llm_npu._checkpoint_takes(tmp_path) == (inputs.TEXT,)
    _write(tmp_path, inputs.CONFIG, {"model_type": "qwen3"})
    assert llm_npu._checkpoint_takes(tmp_path) == (inputs.TEXT,)
