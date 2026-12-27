"""What a checkpoint takes, read from its own `config.json`.

One reading for every caller: `capabilities` builds its grid on it, `onnx_mobius` refuses a
config whose towers are not the spec's with it, and `llm_npu` refuses a checkpoint that takes
more than text with it. A config section is a tower when it is an object; `null`, a missing key
or anything else is none.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, Literal

from litetune import stt_dataset, vla_dataset

Input = Literal["text", "images", "audio", "robot_state"]

TEXT: Final = "text"
IMAGES: Final = "images"
AUDIO: Final = "audio"
ROBOT_STATE: Final = "robot_state"
INPUTS: Final[tuple[Input, ...]] = (TEXT, IMAGES, AUDIO, ROBOT_STATE)


class UnknownArchitecture(ValueError):
    """A `config.json` whose inputs `takes` has no rule for."""


def has_vision(config: Mapping[str, Any]) -> bool:
    """Whether the config carries a vision tower (`vision_config` an object)."""
    return isinstance(config.get("vision_config"), Mapping)


def has_audio(config: Mapping[str, Any]) -> bool:
    """Whether the config carries an audio tower (`audio_config` an object)."""
    return isinstance(config.get("audio_config"), Mapping)


def takes(config: Mapping[str, Any]) -> tuple[Input, ...]:
    """The inputs a checkpoint takes, from its own `config.json`.

    A Whisper takes audio by its architecture and has no `audio_config`
    (`stt_dataset.is_stt_config`); a robot policy (`vla_dataset.is_policy_config`) declares its
    cameras and state as `input_features` and takes its instruction as text; any other model
    takes text, and pictures and audio where it carries those towers. A config with neither a
    `model_type` nor a policy `type` is refused rather than read as text.
    """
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
    return tuple(said)
