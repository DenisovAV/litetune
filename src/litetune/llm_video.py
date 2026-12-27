"""A language model fine-tuned on rows that carry a video: what every stage shares.

A video is a list of pictures with the checkpoint's own text between them, as SmolVLM2's
processor builds it: it replaces the user turn's video with a line naming the frame count and
the length, then each frame's timestamp and the frame's picture markers (`replace_video_token`,
transformers 5.27.1 `models/smolvlm/processing_smolvlm.py:167-190`).

So `prepare` is the one stage that reads a clip. It writes its frames into the split as
pictures and, beside them, a manifest (`MANIFEST_SCHEMA`) of the checkpoint's text between
them (`parts`) and of its `proof` that the frames and text give the input ids of the
checkpoint's own video path. Every later stage reads the manifest with `VIDEO_TURN_SOURCE`,
which refuses one without that proof, and gives each frame to the picture path of the spec's
`PictureSpec`: the same tower, template, resize and markers as one picture.

A `VideoSpec` is that recipe on top of a picture spec. A checkpoint that takes video by its
files (`inputs.video_evidence`) and has no spec here is not tuned on video:
`VIDEO_NOT_BUILT` says why for a family where a reason is known.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from litetune import llm_audio, llm_images
from litetune.llm_images import PictureSpec

# The schema every manifest `prepare` writes carries.
MANIFEST_SCHEMA: Final = "litetune.video/1"

# Where the question goes in the user turn: after the video, as the model card's video example
# puts the video item first (HuggingFaceTB/SmolVLM2-500M-Video-Instruct 4cde9d20 README,
# "Video Inference").
VIDEO_FIRST: Final = "video,text"
ORDERS: Final[tuple[str, ...]] = (VIDEO_FIRST,)

# The media a split for a model with a `VideoSpec` is read for (`split_media_for`).
VIDEO_MEDIA: Final[tuple[str, ...]] = ("image", "video")


@dataclass(frozen=True)
class VideoSpec:
    """One checkpoint litetune trains on video, as frames of its picture spec."""

    # The tower, template, markers, resize, frozen tensors and GPTQ handling every frame goes
    # through, as one picture.
    picture: PictureSpec
    # The name of the sampling-and-text recipe, written into every manifest and record.
    recipe: str
    # The checkpoint revision whose processor defines the recipe.
    revision: str
    # The keyword arguments to the checkpoint's own `sample_frames`.
    sampling: Mapping[str, Any]
    # The most frames one video gives.
    max_frames: int
    order: str = VIDEO_FIRST
    # The bundle cache length a video of `max_frames` frames needs.
    cache_length: int = 8192
    # The placeholder the frames' soft tokens take in the ids, of the picture's or the video's.
    soft_token: str = "image"
    # Image processor settings for a frame beyond `picture.script`'s.
    processor_settings: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def model(self) -> str:
        return self.picture.model


# HuggingFaceTB/SmolVLM2-500M-Video-Instruct at 4cde9d208e19519c36917aa170fffc7e381aa0ad.
#
# - Sampling: the processor's own defaults. Its video processor takes `fps` 1 and
#   `num_frames` 64 from `preprocessor_config.json`'s `video_sampling` (`fps` 1,
#   `max_frames` 64; `video_processing_smolvlm.py:133-136` in transformers 5.27.1), and
#   `apply_chat_template` passes them on (`processing_smolvlm.py:247-253`): about a frame a
#   second, at most 64.
# - Each frame is one picture of `llm_images.SMOLVLM2_500M` without image splitting: the
#   processor counts a video's frame as "one global view per frame"
#   (`processing_smolvlm.py:305-307`).
# - The cache: `config.json`'s `text_config.max_position_embeddings` is 8192; 64 frames of 64
#   soft tokens and 3 markers each are 4,288 tokens before any text.
SMOLVLM2_500M_VIDEO = VideoSpec(
    picture=llm_images.SMOLVLM2_500M,
    recipe="smolvlm2-video/1",
    revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
    sampling=MappingProxyType({"fps": 1, "num_frames": 64}),
    max_frames=64,
    order=VIDEO_FIRST,
    cache_length=8192,
)

VIDEO_SPECS: Final[tuple[VideoSpec, ...]] = (SMOLVLM2_500M_VIDEO,)

RECIPES: Final[tuple[str, ...]] = tuple(s.recipe for s in VIDEO_SPECS)

# Families whose checkpoints take video by their files and that litetune does not tune on
# video, each with why, by `models.ModelRules.family`. `prepare` refuses their video rows with
# it, and `capabilities` says it.
VIDEO_NOT_BUILT: Final[Mapping[str, str]] = MappingProxyType(
    {
        "qwen-3.5": (
            "Qwen 3.5 takes a video as pairs of frames: its video processor pads the frames to "
            "an even count and fuses each two consecutive frames into one patch "
            "(temporal_patch_size 2; transformers 5.27.1 "
            "models/qwen3_vl/video_processing_qwen3_vl.py:237-243), where a picture is one "
            "frame copied across that axis (models/qwen2_vl/image_processing_qwen2_vl.py:"
            "201-203), so frames given as pictures are not the checkpoint's video; and "
            "litetune has no picture path for it (onnx_convert.PICTURE_SIZES and "
            "llm_images.PICTURE_SPECS have no Qwen 3.5)"
        ),
    }
)


def video_spec_named(name: str) -> VideoSpec | None:
    """The `VIDEO_SPECS` entry for the id `name`, read as a name alone (no record, no folder)."""
    return next((s for s in VIDEO_SPECS if name.casefold() == s.model.casefold()), None)


def video_spec_for(model: str | None) -> VideoSpec | None:
    """The `VIDEO_SPECS` entry whose model `model` is, by id or through its record; or `None`.

    The id itself and nothing else of its family, as `llm_images.picture_spec_for`.
    """
    named = llm_images.named_model(model)
    if named is None:
        return None
    return video_spec_named(named)


def split_media_for(model: str | None) -> tuple[str, ...]:
    """The media `split_media` reads in a split for `model`: `VIDEO_MEDIA` for a model with a
    `VideoSpec`, and `llm_audio.split_media_for`'s for any other."""
    if video_spec_for(model) is not None:
        return VIDEO_MEDIA
    return llm_audio.split_media_for(model)


# Kept as source because its consumers are scripts that run in a stage's environment and
# cannot import litetune: `tune`'s training script, `verify`'s float reference and the
# runtimes' drivers. `read_manifest` and `turn` run the same source in this process, so a
# manifest one of them accepts, the others read.
#
# `video_manifest` refuses, naming the file: bytes that are not the ones the split's row names,
# a manifest of another schema, recipe or order, one whose `prepare` proof is missing or
# unequal, more frames than the spec takes, a frame outside the manifest's folder or whose bytes
# are not the ones the manifest names, and parts that do not give every frame once and in
# order. `video_turn` builds the user turn's content: the parts, each frame an image part, then
# the question, with adjacent texts merged, and the frames' paths in the order of their parts.
VIDEO_TURN_SOURCE = r"""
VIDEO_MANIFEST_SCHEMA = @MANIFEST_SCHEMA@
VIDEO_RECIPES = @RECIPES@
VIDEO_ORDERS = @ORDERS@


def _video_refused(path, why):
    return ValueError("the video manifest %s %s" % (path, why))


def _video_parts(path, parts, frames):
    if not isinstance(parts, list) or not parts:
        raise _video_refused(path, "gives no parts")
    given = []
    for part in parts:
        if not isinstance(part, dict) or len(part) != 1:
            raise _video_refused(path, "has a part that is not one text or one frame: %r" % part)
        if "text" in part:
            if not isinstance(part["text"], str):
                raise _video_refused(path, "has a text part that is not a string")
        elif "frame" in part:
            index = part["frame"]
            if not isinstance(index, int) or isinstance(index, bool):
                raise _video_refused(path, "has a frame part that is not an index")
            given.append(index)
        else:
            raise _video_refused(path, "has a part that is not one text or one frame: %r" % part)
    if given != list(range(frames)):
        raise _video_refused(
            path, "gives frames %r in its parts, not each of its %d frames once and in order"
            % (given, frames)
        )


def video_manifest(path, sha256, max_frames):
    '''The manifest `prepare` wrote for a row's video, checked, with `frame_paths` added.

    Refused unless its bytes hash to `sha256`, the digest the split's row names, and every
    frame's bytes hash to the digest the manifest names: a frame changed after prepare
    wrote the split is not trained on as if it had not.
    '''
    import hashlib
    import json
    import os
    import re

    with open(path, "rb") as handle:
        data = handle.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise _video_refused(
            path, "hashes to %s, not the %s the split names; it changed after prepare wrote "
            "the split" % (digest, sha256)
        )
    try:
        manifest = json.loads(data.decode("utf-8"))
    except ValueError as exc:
        raise _video_refused(path, "is not JSON: %s" % exc) from exc
    if not isinstance(manifest, dict):
        raise _video_refused(path, "is not a JSON object")
    if manifest.get("schema") != VIDEO_MANIFEST_SCHEMA:
        raise _video_refused(
            path, "is of schema %r, not %r" % (manifest.get("schema"), VIDEO_MANIFEST_SCHEMA)
        )
    if manifest.get("recipe") not in VIDEO_RECIPES:
        raise _video_refused(
            path, "names the recipe %r, none of %r" % (manifest.get("recipe"), VIDEO_RECIPES)
        )
    if manifest.get("order") not in VIDEO_ORDERS:
        raise _video_refused(
            path, "names the order %r, none of %r" % (manifest.get("order"), VIDEO_ORDERS)
        )
    proof = manifest.get("proof")
    if not isinstance(proof, dict) or proof.get("input_ids_equal") is not True:
        raise _video_refused(
            path, "carries no proof that its frames and text give the input ids of the "
            "checkpoint's own video path"
        )
    frames = manifest.get("frames")
    if not isinstance(frames, list) or not frames:
        raise _video_refused(path, "gives no frames")
    if len(frames) > max_frames:
        raise _video_refused(
            path, "gives %d frames, more than the %d the spec takes" % (len(frames), max_frames)
        )
    root = os.path.dirname(os.path.realpath(path))
    frame_paths = []
    for number, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise _video_refused(path, "has frame %d that is not an object" % number)
        relative, expected = frame.get("image"), frame.get("sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise _video_refused(
                path, "names for frame %d the digest %r, not a sha256" % (number, expected)
            )
        if (
            not isinstance(relative, str)
            or not relative
            or os.path.isabs(relative)
            or "\\" in relative
            or ":" in relative
        ):
            raise _video_refused(
                path, "names frame %d as %r, not a path inside its folder" % (number, relative)
            )
        file = os.path.realpath(os.path.join(root, relative))
        if os.path.commonpath([root, file]) != root:
            raise _video_refused(
                path, "names frame %d as %r, outside its folder %s" % (number, relative, root)
            )
        try:
            with open(file, "rb") as handle:
                found = hashlib.sha256(handle.read()).hexdigest()
        except OSError as exc:
            raise _video_refused(
                path, "names frame %d as %r, which cannot be read: %s" % (number, relative, exc)
            ) from exc
        if found != expected:
            raise _video_refused(
                path, "names frame %d as %r, which hashes to %s, not the %s it names; the frame "
                "changed after prepare wrote the split" % (number, relative, found, expected)
            )
        frame_paths.append(file)
    _video_parts(path, manifest.get("parts"), len(frames))
    read = dict(manifest)
    read["frame_paths"] = frame_paths
    return read


def _video_text(content, text):
    if content and content[-1]["type"] == "text":
        content[-1] = {"type": "text", "text": content[-1]["text"] + text}
    else:
        content.append({"type": "text", "text": text})


def video_turn(prompt, manifest, order):
    '''The user turn's content for a row's video and question, and its frames' paths in order.

    `manifest` is what `video_manifest` gave. Each frame is an image part, the text between
    them the manifest's, and the question comes after the video; adjacent text parts are one.
    '''
    if order not in VIDEO_ORDERS:
        raise ValueError("the order %r is none of %r" % (order, VIDEO_ORDERS))
    if manifest.get("order") != order:
        raise ValueError(
            "the video manifest was written for the order %r, and the spec's is %r"
            % (manifest.get("order"), order)
        )
    content = []
    frames = []
    for part in manifest["parts"]:
        if "frame" in part:
            content.append({"type": "image"})
            frames.append(manifest["frame_paths"][part["frame"]])
        else:
            _video_text(content, part["text"])
    _video_text(content, prompt)
    return content, frames
"""
for _name, _value in (
    ("@MANIFEST_SCHEMA@", MANIFEST_SCHEMA),
    ("@RECIPES@", RECIPES),
    ("@ORDERS@", ORDERS),
):
    VIDEO_TURN_SOURCE = VIDEO_TURN_SOURCE.replace(_name, repr(_value))

# `read_manifest`'s and `turn`'s copy of the scripts' reader.
_TURN: dict[str, Any] = {}
exec(compile(VIDEO_TURN_SOURCE, "litetune video turn source", "exec"), _TURN)  # noqa: S102


def read_manifest(path: Path, sha256: str, spec: VideoSpec) -> dict[str, Any]:
    """A row's video manifest, checked as the scripts check it (`VIDEO_TURN_SOURCE`).

    Raises `ValueError` for what `video_manifest` refuses and lets `OSError` through for a
    manifest that cannot be read.
    """
    read: dict[str, Any] = _TURN["video_manifest"](str(path), sha256, spec.max_frames)
    return read


def turn(
    prompt: str, manifest: Mapping[str, Any], spec: VideoSpec
) -> tuple[list[dict[str, Any]], list[str]]:
    """The user turn's content and its frames' paths (`VIDEO_TURN_SOURCE`'s `video_turn`)."""
    content, frames = _TURN["video_turn"](prompt, dict(manifest), spec.order)
    return content, frames
