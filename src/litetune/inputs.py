"""What a checkpoint takes, read from its own files.

One reading for every caller: `capabilities` builds its grid on it, `onnx_mobius` refuses a
config whose towers are not the spec's with it, and `llm_npu` refuses a checkpoint that takes
more than text with it. A config section is a tower when it is an object; `null`, a missing key
or anything else is none.

Pictures and audio are the config's towers. Video is not a tower: a checkpoint takes it through
its vision tower, and says so in its processor's files and its chat template
(`video_evidence`), which `CheckpointFiles` holds beside the config.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from litetune import stt_dataset, vla_dataset

Input = Literal["text", "images", "audio", "video", "robot_state"]

TEXT: Final = "text"
IMAGES: Final = "images"
AUDIO: Final = "audio"
VIDEO: Final = "video"
ROBOT_STATE: Final = "robot_state"
INPUTS: Final[tuple[Input, ...]] = (TEXT, IMAGES, AUDIO, VIDEO, ROBOT_STATE)

CONFIG: Final = "config.json"
PREPROCESSOR_CONFIG: Final = "preprocessor_config.json"
PROCESSOR_CONFIG: Final = "processor_config.json"
VIDEO_PREPROCESSOR_CONFIG: Final = "video_preprocessor_config.json"
CHAT_TEMPLATE_JSON: Final = "chat_template.json"
CHAT_TEMPLATE_JINJA: Final = "chat_template.jinja"
TOKENIZER_CONFIG: Final = "tokenizer_config.json"

# The files beside config.json that say whether a checkpoint with a vision tower takes video:
# `takes` will not answer for such a checkpoint unless every one of them was looked for. The
# tokenizer's config is read only for a checkpoint that ships neither template file.
PROCESSOR_FILES: Final[tuple[str, ...]] = (
    PREPROCESSOR_CONFIG,
    PROCESSOR_CONFIG,
    VIDEO_PREPROCESSOR_CONFIG,
    CHAT_TEMPLATE_JSON,
    CHAT_TEMPLATE_JINJA,
)

# A template branch on a content item of type video, in the three spellings the checkpoints'
# templates use: `content['type'] == 'video'` (OpenGVLab/InternVL3-1B-hf 014c0583
# `chat_template.jinja`), `item.type == 'video'` (Qwen/Qwen3.5-0.8B 2fc06364) and
# `item.get('type') == 'video'` (google/gemma-4-E2B-it 4adf1574, google/embeddinggemma-2
# 914f7f89).
VIDEO_TEMPLATE_BRANCH: Final = re.compile(
    r"""(?:\[\s*['"]type['"]\s*\]|\.type\b|\.get\(\s*['"]type['"]\s*\))\s*==\s*['"]video['"]"""
)


class UnknownArchitecture(ValueError):
    """A checkpoint whose inputs `takes` has no rule for, or cannot rule on from what it was
    given."""


class CheckpointFileError(ValueError):
    """A checkpoint file that is there and cannot be read as the file it is named."""


@dataclass(frozen=True)
class CheckpointFiles:
    """The files of one checkpoint `takes` reads: its config, and what was found of the rest.

    A file that was looked for and is not there is `None`; `looked_for` names every file the
    reader tried, so that a file nobody looked for is not taken for one that is absent.
    """

    config: Mapping[str, Any]
    preprocessor_config: Mapping[str, Any] | None = None
    processor_config: Mapping[str, Any] | None = None
    video_preprocessor_config: Mapping[str, Any] | None = None
    # The template the checkpoint's processor loads, from the first of `chat_template.json`,
    # `chat_template.jinja` and `tokenizer_config.json`'s `chat_template` that is there.
    chat_template: str | None = None
    looked_for: frozenset[str] = frozenset({CONFIG})

    @classmethod
    def from_dir(cls, path: Path) -> CheckpointFiles:
        """The files of the checkpoint folder `path`.

        `config.json` must be there. Each other file that is not there is `None`; one that is
        there and is not a JSON object (or, for a template file, holds no template string)
        raises `CheckpointFileError`, as does an unreadable `config.json`.

        The template is read in the order transformers 5.27.1's processor loads it: the legacy
        `chat_template.json` wins over `chat_template.jinja` (`processing_utils.py:1532-1550`).
        Without either, `tokenizer_config.json`'s `chat_template` is the tokenizer's.
        """
        path = Path(path)
        config = _json_object(path / CONFIG)
        if config is None:
            raise CheckpointFileError(f"{path}: there is no {CONFIG} to read")
        looked = {CONFIG, *PROCESSOR_FILES}
        template = _template_json(path / CHAT_TEMPLATE_JSON)
        if template is None:
            template = _text(path / CHAT_TEMPLATE_JINJA)
        if template is None:
            looked.add(TOKENIZER_CONFIG)
            template = _tokenizer_template(path / TOKENIZER_CONFIG)
        return cls(
            config=config,
            preprocessor_config=_json_object(path / PREPROCESSOR_CONFIG),
            processor_config=_json_object(path / PROCESSOR_CONFIG),
            video_preprocessor_config=_json_object(path / VIDEO_PREPROCESSOR_CONFIG),
            chat_template=template,
            looked_for=frozenset(looked),
        )

    @classmethod
    def config_only(cls, config: Mapping[str, Any]) -> CheckpointFiles:
        """A checkpoint known by its config alone: enough for one without a vision tower, and
        refused by `takes` for one with it."""
        return cls(config=config, looked_for=frozenset({CONFIG}))


def _text(file: Path) -> str | None:
    try:
        return file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointFileError(f"{file}: cannot be read: {exc}") from exc


def _json(file: Path) -> Any:
    text = _text(file)
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError as exc:
        raise CheckpointFileError(f"{file}: not JSON: {exc}") from exc


def _json_object(file: Path) -> Mapping[str, Any] | None:
    read = _json(file)
    if read is None and not file.exists():
        return None
    if not isinstance(read, dict):
        raise CheckpointFileError(f"{file}: not a JSON object")
    return read


def _template_json(file: Path) -> str | None:
    read = _json_object(file)
    if read is None:
        return None
    template = read.get("chat_template")
    if not isinstance(template, str):
        raise CheckpointFileError(f"{file}: its 'chat_template' is not a string")
    return template


def _tokenizer_template(file: Path) -> str | None:
    """`tokenizer_config.json`'s `chat_template`: a string, or the one named `default` of a
    list of named templates; `None` where the file or the key is not there."""
    read = _json_object(file)
    if read is None or read.get("chat_template") is None:
        return None
    template = read["chat_template"]
    if isinstance(template, str):
        return template
    if isinstance(template, list):
        named = [
            t.get("template")
            for t in template
            if isinstance(t, Mapping) and t.get("name") == "default"
        ]
        if len(named) == 1 and isinstance(named[0], str):
            return named[0]
    raise CheckpointFileError(
        f"{file}: its 'chat_template' is neither a string nor a list naming one 'default'"
    )


def has_vision(config: Mapping[str, Any]) -> bool:
    """Whether the config carries a vision tower (`vision_config` an object)."""
    return isinstance(config.get("vision_config"), Mapping)


def has_audio(config: Mapping[str, Any]) -> bool:
    """Whether the config carries an audio tower (`audio_config` an object)."""
    return isinstance(config.get("audio_config"), Mapping)


def video_evidence(files: CheckpointFiles) -> tuple[str, ...]:
    """Where the checkpoint's files say it takes video, one entry per signal found.

    - `config.json` names a `video_token_id` (Qwen/Qwen3.5-0.8B 2fc06364, google/gemma-4-E2B-it
      4adf1574);
    - `preprocessor_config.json` carries `video_sampling` (HuggingFaceTB/SmolVLM2-500M-Video-
      Instruct 4cde9d20, whose video processor is built from it);
    - `processor_config.json` carries a `video_processor` (google/gemma-4-E2B-it 4adf1574);
    - there is a `video_preprocessor_config.json` (Qwen/Qwen3.5-0.8B 2fc06364);
    - the chat template branches on a video item (`VIDEO_TEMPLATE_BRANCH`).

    The vision tower is `takes`' concern, not this one's.
    """
    said: list[str] = []
    token = files.config.get("video_token_id")
    if isinstance(token, int) and not isinstance(token, bool):
        said.append(f"{CONFIG} video_token_id")
    pre = files.preprocessor_config
    if pre is not None and isinstance(pre.get("video_sampling"), Mapping):
        said.append(f"{PREPROCESSOR_CONFIG} video_sampling")
    processor = files.processor_config
    if processor is not None and isinstance(processor.get("video_processor"), Mapping):
        said.append(f"{PROCESSOR_CONFIG} video_processor")
    if files.video_preprocessor_config is not None:
        said.append(VIDEO_PREPROCESSOR_CONFIG)
    if files.chat_template is not None and VIDEO_TEMPLATE_BRANCH.search(files.chat_template):
        said.append("chat template video branch")
    return tuple(said)


def takes(files: CheckpointFiles) -> tuple[Input, ...]:
    """The inputs a checkpoint takes, from its own files.

    A Whisper takes audio by its architecture and has no `audio_config`
    (`stt_dataset.is_stt_config`); a robot policy (`vla_dataset.is_policy_config`) declares its
    cameras and state as `input_features` and takes its instruction as text; any other model
    takes text, pictures and audio where it carries those towers, and video where it carries a
    vision tower and its files say it takes video (`video_evidence`). A config with neither a
    `model_type` nor a policy `type` is refused rather than read as text, and so is a config
    with a vision tower whose processor files (`PROCESSOR_FILES`) were not all looked for:
    video cannot be ruled out from config.json alone.
    """
    config = files.config
    if vla_dataset.is_policy_config(config):
        features = config.get("input_features")
        if not isinstance(features, Mapping) or not features:
            raise UnknownArchitecture(
                f"a {config.get('type')} policy's config.json declares no input_features"
            )
        kinds = {
            feature.get("type") for feature in features.values() if isinstance(feature, Mapping)
        }
        said: list[Input] = [TEXT]
        if "VISUAL" in kinds:
            said.append(IMAGES)
        if "STATE" in kinds:
            said.append(ROBOT_STATE)
        return tuple(said)
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        raise UnknownArchitecture(
            "the config.json names no model_type and no policy type; litetune will not guess "
            "what it takes"
        )
    if stt_dataset.is_stt_config(config):
        return (AUDIO,)
    said = [TEXT]
    if has_vision(config):
        said.append(IMAGES)
    if has_audio(config):
        said.append(AUDIO)
    if has_vision(config):
        unread = [name for name in PROCESSOR_FILES if name not in files.looked_for]
        if unread:
            raise UnknownArchitecture(
                f"the {model_type} checkpoint carries a vision tower and {', '.join(unread)} "
                "were not looked for: video cannot be ruled out from config.json alone"
            )
        if video_evidence(files):
            said.append(VIDEO)
    return tuple(said)
