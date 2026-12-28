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

import json
import logging
import math
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Protocol

from litetune import envs, jsonfile, llm_audio, llm_images, models
from litetune.exits import read_returncode
from litetune.llm_images import PictureSpec

logger = logging.getLogger(__name__)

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
    # The image processor settings under which a frame given as a picture is the frame the
    # checkpoint's own video path makes of it: what `FRAMES_SCRIPT`'s proof gives the processor
    # with the frames as pictures.
    processor_settings: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    # The most the proof lets a frame's pixel values differ between the checkpoint's video path
    # and the frames as pictures.
    pixel_tolerance: float = 0.0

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
# - The proof: the processor's image path splits a picture into crops unless told not to
#   (`preprocessor_config.json` `do_image_splitting` true), and its video path never splits a
#   frame (`processing_smolvlm.py:305-307`). What the proof holds is the decoding and the
#   sampling, with the processor's own resize on both sides: a run of the real processor on a
#   10.5 s clip (2026-12-27, transformers 5.27.1, outside litetune) gave a largest pixel
#   difference of 0.0 between its video path and the frames as pictures. It says nothing of
#   `tune` and the runtimes, which resize a frame straight to 512 x 512 as a picture is
#   (docs/models.md, "Video": "Each frame is resized as a picture is").
SMOLVLM2_500M_VIDEO = VideoSpec(
    picture=llm_images.SMOLVLM2_500M,
    recipe="smolvlm2-video/1",
    revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
    sampling=MappingProxyType({"fps": 1, "num_frames": 64}),
    max_frames=64,
    order=VIDEO_FIRST,
    cache_length=8192,
    processor_settings=MappingProxyType({"do_image_splitting": False}),
    pixel_tolerance=0.0,
)

VIDEO_SPECS: Final[tuple[VideoSpec, ...]] = (SMOLVLM2_500M_VIDEO,)

RECIPES: Final[tuple[str, ...]] = tuple(s.recipe for s in VIDEO_SPECS)

# The text each recipe puts around a video's frames, as an application must write it to send a
# video the model was trained on: what `FRAMES_SCRIPT`'s recipe function (`smolvlm2_parts`)
# renders into a manifest's `parts`, said for the bundle's contract. The braces name what each
# video fills in.
PARTS_GRAMMAR: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {
        "smolvlm2-video/1": MappingProxyType(
            {
                "opening": (
                    "You are provided the following series of {frames_in_words} frames from a "
                    "{duration} [H:MM:SS] video.\n"
                ),
                "before_each_frame": "\nFrame from {minutes:02d}:{seconds:02d}:",
                "after_the_frames": "\n\n",
                "frames_in_words": "the number of frames, in English words (num2words)",
                "duration": (
                    "the clip's length in whole seconds as H:MM:SS (str of a timedelta), or the "
                    "last frame's time where the clip gives no length"
                ),
                "minutes": "the whole minutes of the frame's time in the clip",
                "seconds": "the whole seconds of the frame's time past its minutes",
            }
        ),
    }
)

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


def video_spec_of_family(family: str) -> VideoSpec | None:
    """The `VIDEO_SPECS` entry of the family `family` (`models.ModelRules.family`), by its
    picture spec's; or `None`. What a bundle of any of the family's checkpoints is held to."""
    return next((s for s in VIDEO_SPECS if s.picture.family == family), None)


def video_spec_for(model: str | None) -> VideoSpec | None:
    """The `VIDEO_SPECS` entry whose model `model` is, by id or through its record; or `None`.

    The id itself and nothing else of its family, as `llm_images.picture_spec_for`.
    """
    named = llm_images.named_model(model)
    if named is None:
        return None
    return video_spec_named(named)


def has_video(obj: Mapping[str, Any]) -> bool:
    """Whether a row gives a video: a `video` that is not null."""
    return obj.get("video") is not None


def split_media_for(model: str | None) -> tuple[str, ...]:
    """The media `split_media` reads in a split for `model`: `VIDEO_MEDIA` for a model with a
    `VideoSpec`, and `llm_audio.split_media_for`'s for any other."""
    if video_spec_for(model) is not None:
        return VIDEO_MEDIA
    return llm_audio.split_media_for(model)


def not_built_reason(model: str | None) -> str | None:
    """Why litetune does not train `model` on video (`VIDEO_NOT_BUILT`), by its family, `model`
    read by id or through its record (`llm_images.named_model`); `None` where no reason is
    recorded for its family."""
    named = llm_images.named_model(model) or model
    rules = models.identify(named) if named else None
    return VIDEO_NOT_BUILT.get(rules.family) if rules is not None else None


def unseen_videos(model: str | None, count: int, would: str) -> str:
    """Why `count` rows with a video are refused for `model`, which has no `VideoSpec`, where a
    stage would read them as their text alone and so `would` (\"measure\", ...) answers to videos
    the model never sees: the reason `VIDEO_NOT_BUILT` gives its family where there is one."""
    reason = not_built_reason(model)
    why = f": litetune does not train it on video, since {reason}" if reason is not None else ""
    return (
        f"{count} of the rows carry a video, and {model} is not {video_models()}, the models "
        f"litetune trains on video{why}. Read as their text alone, the rows would {would} "
        "answers to videos the model never sees; drop the 'video' from those rows, or name one "
        "of those models"
    )


def video_models() -> str:
    """The models litetune trains on video, as a refusal names them."""
    names = [s.model for s in VIDEO_SPECS]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def video_rows_in(path: str | Path) -> int:
    """How many rows of the JSONL split at `path` give a video (`has_video`), its lines split as
    the split's readers split them (`jsonfile.jsonl_lines`). A line that is not a JSON object is
    not counted: the split's own reader says what is wrong with it, as `llm_audio.audio_rows_in`
    leaves it. A file that cannot be read raises (`OSError`, `UnicodeDecodeError`)."""
    count = 0
    for _, line in jsonfile.jsonl_lines(jsonfile.jsonl_text(path)):
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and has_video(obj):
            count += 1
    return count


# -- the record `tune` writes --------------------------------------------------------------------

# The key of `litetune.json`, and of `tune`'s metrics, that records a run on rows with a video.
# Such a run is a run on pictures too: its `images` record (`llm_images.RECORD_KEY`) is written
# as for pictures, and this one beside it says the frames came from videos and by which recipe.
RECORD_KEY: Final = "video"


class VideoRecordError(llm_images.ImageRowError):
    """A checkpoint's `video` record is not one `tune` writes for its model."""


def script_spec(spec: VideoSpec) -> dict[str, Any]:
    """What a stage's script is told of `spec` beside its picture spec's settings, under the
    picture settings' `video`: what `video_manifest` and `video_turn` take, and the fields of the
    record `tune` writes (`record_problem`). `frame_tokens` is the soft tokens of one frame, the
    picture's `vision_tokens`; `cache_length` the bundle cache a video of `max_frames` needs."""
    return {
        "model": spec.model,
        "recipe": spec.recipe,
        "revision": spec.revision,
        "sampling": dict(spec.sampling),
        "max_frames": spec.max_frames,
        "order": spec.order,
        "frame_tokens": spec.picture.vision_tokens,
        "cache_length": spec.cache_length,
    }


def manifest_terms(spec: VideoSpec) -> dict[str, Any]:
    """What `video_manifest` holds a manifest to of `spec`: the checkpoint and revision whose
    processor sampled the frames, the recipe, the sampling and the most frames. Every reader of
    a manifest is given these, from `script_spec`'s or `video_entry`'s keys of the same names."""
    return {
        "model": spec.model,
        "revision": spec.revision,
        "recipe": spec.recipe,
        "sampling": dict(spec.sampling),
        "max_frames": spec.max_frames,
    }


def _same(a: object, b: object) -> bool:
    # As JSON: a record is read from JSON, and `True` is not the frame count 1 there.
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def record_problem(record: Any, spec: VideoSpec) -> str | None:
    """Why `record` is not a `video` record `tune` writes for `spec`'s model, or `None`.

    Every field of `script_spec` as the spec gives it, and the frames the run saw: whole counts,
    each video between one and `max_frames` frames, over at least one row.
    """
    if not isinstance(record, Mapping):
        return f"'{RECORD_KEY}' is {record!r}, not an object"
    for key, expected in script_spec(spec).items():
        if not _same(record.get(key), expected):
            return (
                f"'{RECORD_KEY}.{key}' is {record.get(key)!r}; this litetune trains and bundles "
                f"{spec.model}'s video with {key} {expected!r} (recipe {spec.recipe})"
            )
    frames = record.get("frames")
    given = [frames.get(k) for k in ("min", "max", "rows")] if isinstance(frames, Mapping) else []
    counts = [n for n in given if isinstance(n, int) and _count(n)]
    if len(counts) != 3:
        return f"'{RECORD_KEY}.frames' is {frames!r}; it gives the min, max and rows of the run"
    least, most, rows = counts
    if not (1 <= least <= most <= spec.max_frames and rows >= 1):
        return (
            f"'{RECORD_KEY}.frames' is {frames!r}; a video {spec.model} trains on is between one "
            f"and {spec.max_frames} frames, over at least one row"
        )
    return None


def video_record(reference: str | Path, base_model: str | None = None) -> dict[str, Any] | None:
    """The `video` record of a checkpoint `tune` trained on rows with a video; `None` for any
    other.

    Held to the video spec of the model it is of: its record's base, or `base_model`
    (`--base-model`) for a record that names none. Raises `VideoRecordError` for a record that
    names one and is not one this reads, one without the `images` record a run on video writes
    beside it, and one whose model has no video spec; lets `models.read_training_record`'s own
    errors through, as `llm_images.image_record` does.
    """
    read = models.read_training_record(str(reference))
    if read is None:
        return None
    record = read[0].get(RECORD_KEY)
    if record is None:
        return None
    if read[0].get(llm_images.RECORD_KEY) is None:
        raise VideoRecordError(
            f"{read[1]}: it records training on video and has no picture record, which a run on "
            "video writes beside it: its frames' tower, template and processor are not recorded"
        )
    base = read[0].get("base_model")
    named = base if isinstance(base, str) else base_model
    spec = video_spec_named(named) if named else None
    if spec is None:
        raise VideoRecordError(
            f"{read[1]}: it records training on video, and its base model {named!r} is not "
            f"{video_models()}, the models litetune trains on video"
        )
    problem = record_problem(record, spec)
    if problem is not None:
        raise VideoRecordError(f"{read[1]}: {problem}")
    return dict(record)


# Kept as source because its consumers are scripts that run in a stage's environment and
# cannot import litetune: `tune`'s training script, `verify`'s float reference and the
# runtimes' drivers. `read_manifest` and `turn` run the same source in this process, so a
# manifest one of them accepts, the others read.
#
# `video_manifest` refuses, naming the file: bytes that are not the ones the split's row names,
# a manifest of another schema, recipe or order, one written for another checkpoint, revision,
# recipe or sampling than the spec's (`manifest_terms`), one whose `prepare` proof is missing or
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


def _video_json(value):
    import json

    return json.dumps(value, sort_keys=True)


def video_manifest(path, sha256, terms):
    '''The manifest `prepare` wrote for a row's video, checked, with `frame_paths` added.

    Refused unless its bytes hash to `sha256`, the digest the split's row names, and every
    frame's bytes hash to the digest the manifest names: a frame changed after prepare
    wrote the split is not trained on as if it had not. `terms` is what the spec holds it to
    (`llm_video.manifest_terms`): the checkpoint, revision, recipe and sampling the frames were
    made by, and `max_frames`.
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
    # The frames are the ones the spec's checkpoint samples only where the manifest was made by
    # that checkpoint's processor, at that revision, by that recipe and sampling.
    checkpoint = {"model": terms["model"], "revision": terms["revision"]}
    if _video_json(manifest.get("checkpoint")) != _video_json(checkpoint):
        raise _video_refused(
            path, "was written by the checkpoint %r, and the spec's is %r"
            % (manifest.get("checkpoint"), checkpoint)
        )
    if manifest.get("recipe") != terms["recipe"]:
        raise _video_refused(
            path, "was written by the recipe %r, and the spec's is %r"
            % (manifest.get("recipe"), terms["recipe"])
        )
    if _video_json(manifest.get("sampling")) != _video_json(terms["sampling"]):
        raise _video_refused(
            path, "was sampled with %r, and the spec samples with %r"
            % (manifest.get("sampling"), terms["sampling"])
        )
    max_frames = int(terms["max_frames"])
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
    read: dict[str, Any] = _TURN["video_manifest"](str(path), sha256, manifest_terms(spec))
    return read


def turn(
    prompt: str, manifest: Mapping[str, Any], spec: VideoSpec
) -> tuple[list[dict[str, Any]], list[str]]:
    """The user turn's content and its frames' paths (`VIDEO_TURN_SOURCE`'s `video_turn`)."""
    content, frames = _TURN["video_turn"](prompt, dict(manifest), spec.order)
    return content, frames


# -- a row's video as verify hands it to a script ------------------------------------------------

# What marks a row's entry in a verify script's `images` as a video's manifest
# (`video_entry`), beside the `{"path", "sha256"}` of a picture.
VIDEO_KIND: Final = "video"


# The keys of a video entry beside its file and digest: `manifest_terms` and the order.
ENTRY_TERMS: Final[tuple[str, ...]] = ("model", "revision", "recipe", "sampling", "max_frames")


def video_entry(file: Path | str, sha256: str, spec: VideoSpec) -> dict[str, Any]:
    """A row's video as verify's scripts are given it, in the row's place among the pictures: the
    manifest's file and digest, and what `video_manifest` (`manifest_terms`) and `video_turn`
    take of `spec`."""
    return {
        "path": str(file),
        "sha256": str(sha256),
        "kind": VIDEO_KIND,
        **manifest_terms(spec),
        "order": spec.order,
    }


def is_video_entry(entry: Mapping[str, Any] | None) -> bool:
    """Whether a row's entry among a script's pictures is a video's (`video_entry`)."""
    return entry is not None and entry.get("kind") == VIDEO_KIND


def script_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """A row's picture or video as a script's spec carries it: `{"path", "sha256"}` for a
    picture, as it always was, and for a video `video_entry`'s keys too."""
    shown: dict[str, Any] = {"path": str(entry["path"]), "sha256": str(entry["sha256"])}
    if is_video_entry(entry):
        shown |= {
            "kind": VIDEO_KIND,
            **{key: entry[key] for key in ENTRY_TERMS},
            "order": str(entry["order"]),
        }
    return shown


# The scripts' reading of such an entry, after `VIDEO_TURN_SOURCE`: verify's float reference,
# the LiteRT-LM driver, the rendering check's two sides and the ONNX runtime script. A frame is
# sent as a picture of the turn, never as a video part: LiteRT-LM 0.21.0 expands one only for
# Qwen4 (`qwen4_data_processor.cc:247,259`, the one `video_expander`), and onnxruntime-genai
# 0.20.0 has no video input (`og.Images` and `og.Audios` alone, `python.cpp:783-851`).
VIDEO_ENTRY_SOURCE = (
    VIDEO_TURN_SOURCE
    + r"""


def is_video(entry):
    return entry is not None and entry.get("kind") == @VIDEO_KIND@


def video_entry_turn(prompt, entry):
    '''The user turn's content for a row's video as verify hands it (`llm_video.video_entry`),
    and its frames as {"path", "sha256"} in the order of their image parts.'''
    manifest = video_manifest(entry["path"], entry["sha256"], entry)
    content, files = video_turn(prompt, manifest, entry["order"])
    digests = dict(zip(manifest["frame_paths"], [f["sha256"] for f in manifest["frames"]]))
    return content, [{"path": file, "sha256": digests[file]} for file in files]


def video_frame_bytes(frame):
    '''A frame's bytes, read once and held to the digest its manifest names.'''
    import hashlib

    with open(frame["path"], "rb") as handle:
        data = handle.read()
    if hashlib.sha256(data).hexdigest() != frame["sha256"]:
        raise ValueError(
            "the frame %s is not the one its manifest names (sha256 %s)"
            % (frame["path"], frame["sha256"])
        )
    return data


def video_message(prompt, entry):
    '''The user turn a LiteRT-LM conversation is sent for a row's video: the turn's parts in
    order, each frame its PNG's bytes as an image part, base64, and the text between them.'''
    import base64

    content, frames = video_entry_turn(prompt, entry)
    given = iter(frames)
    sent = []
    for part in content:
        if part["type"] == "image":
            data = video_frame_bytes(next(given))
            sent.append({"type": "image", "blob": base64.b64encode(data).decode("ascii")})
        else:
            sent.append({"type": "text", "text": part["text"]})
    return {"role": "user", "content": sent}
""".replace("@VIDEO_KIND@", repr(VIDEO_KIND))
)

# `entry_turn`'s and `message`'s copy of the scripts' reading.
_ENTRY: dict[str, Any] = {}
exec(compile(VIDEO_ENTRY_SOURCE, "litetune video entry source", "exec"), _ENTRY)  # noqa: S102


def entry_turn(
    prompt: str, entry: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """`VIDEO_ENTRY_SOURCE`'s `video_entry_turn`, in this process."""
    content, frames = _ENTRY["video_entry_turn"](prompt, dict(entry))
    return content, frames


def message(prompt: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    """`VIDEO_ENTRY_SOURCE`'s `video_message`, in this process."""
    sent: dict[str, Any] = _ENTRY["video_message"](prompt, dict(entry))
    return sent


# -- the frames `prepare` writes -------------------------------------------------------------

# The folder of a split that holds its videos' manifests, and below it their frames; the prefix
# a split row's `video` carries.
VIDEO_DIR: Final = "video"
FRAMES_DIR: Final = "frames"

# The question the proof asks of every clip: the clip's manifest is the same whichever rows ask
# about it, and a row's own question is counted apart (`ClipFacts.tokens`).
PROOF_QUESTION: Final = "Q"

# The clips one call of the script decodes, and the time that call is given: a split of
# thousands of clips is decoded in batches, each a subprocess of its own with its own limit, so
# one slow batch is named by its rows and the time of the whole split is not one number. Both
# are choices: a batch loads the processor once (`AutoProcessor.from_pretrained`), and 32 clips
# in the default limit `envs.StageEnv.run` gives a stage is 112 s a clip; no clip of 64 frames
# has been timed through the script yet.
VIDEO_CHECK_BATCH: Final = 32
VIDEO_CHECK_TIMEOUT_S: Final = 3600
# The rows a timeout names of its batch before it says how many more there are.
VIDEO_CHECK_ROWS_SHOWN: Final = 5

# The script's exit status when torchcodec cannot load an FFmpeg: the environment, not a clip.
NO_FFMPEG_EXIT: Final = 3

_SHA256 = re.compile(r"[0-9a-f]{64}")


class VideoCheckUnavailable(RuntimeError):
    """The clips could not be decoded. Not a statement about the clips."""


@dataclass(frozen=True)
class ClipRequest:
    """One distinct clip of a split: its file, its digest, and what its rows ask of it, each
    `(prompt, completion)` once, in the order the rows first give it; `where` names the first
    row that gives it (`path:line`), for a batch that does not answer."""

    source: Path
    sha256: str
    turns: tuple[tuple[str, str], ...]
    where: str = ""


@dataclass(frozen=True)
class ClipFacts:
    """What the checkpoint's own processor made of one clip, or the error that stopped it.

    `manifest` and `frames` are relative to the folder the clips were decoded into: the
    manifest's name and each frame's path in it (`frames/<sha256>.png`), in frame order.
    `tokens` holds per `ClipRequest.turns` entry the tokens of the user turn, the frames and
    their text with the prompt, and of the completion as `tune` gives it.
    """

    sha256: str
    error: str | None = None
    manifest: str | None = None
    manifest_sha256: str | None = None
    frames: tuple[str, ...] = ()
    seconds: float | None = None
    proof: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    tokens: tuple[tuple[int, int], ...] = ()

    @property
    def proven(self) -> bool:
        """Whether the frames and text gave the input ids of the checkpoint's video path."""
        return self.proof.get("input_ids_equal") is True


class VideoDecoder(Protocol):
    """Turns clips into frames the way the checkpoint's own processor samples them. A Protocol
    so the tests need no torch."""

    def describe(self) -> dict[str, Any]:
        """What decoded the clips. Travels with the report."""

    def decode(
        self, clips: Sequence[ClipRequest], spec: VideoSpec, out_dir: Path
    ) -> list[ClipFacts]:
        """One `ClipFacts` per clip, in order, its manifest and frames written under `out_dir`.
        Raises `VideoCheckUnavailable` if it could not run."""


# The containers a clip may be, by the bytes it starts with; kept as source because
# `FRAMES_SCRIPT` checks the bytes it hashed with it, and `prepare` runs the same source here
# (`container_problem`) to refuse the row before anything is decoded.
#
# Only self-contained containers: FFmpeg opens a playlist (HLS, DASH), an ffconcat list, an IMF
# composition playlist, an SDP description and other text formats by reading the URLs and paths
# written in them, so a "video" of that kind would make the decoder read whatever it names into
# frames. Neither torchcodec 0.17.0 (`VideoDecoder.__init__` takes no FFmpeg options,
# `decoders/_video_decoder.py:180-194`) nor transformers 5.27.1's video path
# (`read_video_torchcodec`, `video_utils.py:639-646`) lets a caller restrict FFmpeg's demuxers.
# torchcodec empties the protocol whitelist when it reads bytes (`forbid_nested_protocols`,
# `_core/FFMPEGCommon.cpp:743-752`, `_core/SingleStreamDecoder.cpp:65`), but the checkpoint's
# video path opens a file by its path, where FFmpeg's file protocol allows "file,crypto,data"
# (libavformat/file.c:452, avio.c:237-239), so a list of local files would still be read.
#
# FFmpeg does not pick a demuxer by what this check says: it gives the first bytes of the file to
# every demuxer's read_probe and opens it as the one scoring highest (libavformat/format.c,
# `probe_input_format_internal`), reading 2048 bytes first and doubling up to the context's
# `format_probesize` (format.c:303), by default PROBE_BUF_MAX, 1 MiB (options_table.h:40,
# internal.h:36; demux.c:170 and 187 pass it, and torchcodec sets no option). A check of a few
# magic bytes is therefore a parser differential: `<!--ftypjp2 --><MPD ...` has `ftyp` at
# offset 4, mov_probe scores a `jp2 ` brand 5 (mov.c:11566-11571), and dash_probe scores the
# `<MPD` 100. So the file must be a well-formed container whose own probe scores 100, and the
# whole window FFmpeg probes must carry nothing the text demuxers' probes match. FFmpeg line
# numbers are at FFmpeg master eb8147ea (2026-12-27).
#
# The containers, each by its structure:
# - ISO base media (MP4, MOV, M4V, 3GP): a box is a 32-bit big-endian size and a 4-byte type,
#   the size 1 meaning a 64-bit size follows the type and 0 meaning "to the end of the file"
#   (ISO/IEC 14496-12, 4.2); the first box is `ftyp`, its major brand, a 4-byte minor version
#   and 4-byte compatible brands to its end (4.3). The major brand must be one of a video file
#   in the MP4 registration authority's list (mp4ra.org, data/brands.csv): the ISO file format
#   versions isom and iso2-iso9, avc1, mp41 and mp42, QuickTime's `qt  `, iTunes' `M4V `, and
#   3GPP's 3gp4-3gp9 and 3g2a; not a DASH segment (`dash`), not an image (`jp2 `, `jpx `,
#   `heic`, `mif1`, `avif`, ...). The `ftyp` is at most FTYP_MAX bytes, and the box after it has
#   a whole header inside the file.
# - Matroska and WebM: an EBML header, the element 0x1A45DFA3 with a known size (RFC 8794, 6.2,
#   8.1, 11.2.1), whose children are whole Element IDs and sizes (5, 6) and hold one DocType
#   (0x4282, 11.2.6), `matroska` or `webm` up to its first null octet (13), the two FFmpeg's
#   matroska_probe scores 100 (matroskadec.c:896, 1683); a body follows the header.
# - AVI: `RIFF`, a 32-bit little-endian size of what follows it, then the form type `AVI `
#   (Microsoft, "AVI RIFF File Reference"; avidec.c:158); the size is at least the form type's 4
#   bytes and inside the file (an OpenDML file has more RIFF chunks after the first).
#
# The text the probes match, from each read_probe at FFmpeg master: HLS `#EXTM3U` (hls.c:3557),
# DASH `<MPD` with a `dash:profile` or `3GPP:PSS:profile:DASH1` (dashdec.c:2759, matched
# case-insensitively there), ffconcat `ffconcat version 1.0` (concatdec.c:79), IMF
# `<CompositionPlaylist` with `ContentTitle>` (imfdec.c:932), SDP a line `c=IN IP`
# (rtsp.c:2636) and VobSub `# VobSub index file,` (mpeg.c:762). Some of those probes look only at
# the start of the buffer or stop at the first null byte; this check looks for each anywhere in
# the window and in any case, which only refuses more.
CONTAINER_SOURCE = r"""
VIDEO_CONTAINER_HEAD = 1 << 20
VIDEO_CONTAINER_SHOWN = 12
FTYP_MAX = 4096
ISO_VIDEO_BRANDS = frozenset([
    b"isom", b"iso2", b"iso3", b"iso4", b"iso5", b"iso6", b"iso7", b"iso8", b"iso9",
    b"avc1", b"mp41", b"mp42", b"qt  ", b"M4V ",
    b"3gp4", b"3gp5", b"3gp6", b"3gp7", b"3gp8", b"3gp9", b"3g2a",
])
EBML_HEADER_ID = 0x1A45DFA3
EBML_DOCTYPE_ID = 0x4282
EBML_DOCTYPES = (b"matroska", b"webm")
# (demuxer, every one of these, and one of these if any), lowercased.
PROBED_TEXT = (
    ("HLS", (b"#extm3u",), ()),
    ("DASH", (b"<mpd",), (b"dash:profile", b"3gpp:pss:profile:dash1")),
    ("concat", (b"ffconcat version 1.0",), ()),
    ("IMF", (b"<compositionplaylist", b"contenttitle>"), ()),
    ("SDP", (b"c=in ip",), ()),
    ("VobSub", (b"# vobsub index file,",), ()),
)


def box_header(head, at, size):
    '''(length, header length) of the ISO box at `at` of a `size`-byte file starting `head`,
    or `None` unless its header is whole, its type four printable characters and it ends
    inside the file.'''
    known = min(len(head), size)
    if at + 8 > known:
        return None
    length, header = int.from_bytes(head[at:at + 4], "big"), 8
    if length == 1:
        # Cut short, the 64-bit size reads smaller than the box would have to be.
        length, header = int.from_bytes(head[at + 8:at + 16], "big"), 16
    elif length == 0:
        length = size - at
    if length < header or at + length > size:
        return None
    if not all(0x20 <= c <= 0x7E for c in head[at + 4:at + 8]):
        return None
    return length, header


def iso_container(head, size):
    first = box_header(head, 0, size)
    if first is None or head[4:8] != b"ftyp":
        return None
    length, header = first
    if not header + 8 <= length <= FTYP_MAX or (length - header) % 4:
        return None
    if bytes(head[header:header + 4]) not in ISO_VIDEO_BRANDS:
        return None
    if box_header(head, length, size) is None:
        return None
    return "ISO base media (MP4, MOV)", ".mp4"


def ebml_vint(data, at, end, marker):
    '''(value, width) of the EBML variable-size integer at `at`, ending by `end`, its marker
    bit kept for an Element ID; `None` if it is not whole.'''
    if at >= end:
        return None
    width = 1
    while width <= 8 and not data[at] & (0x100 >> width):
        width += 1
    if width > 8 or at + width > end:
        return None
    value = data[at] if marker else data[at] & ((0x100 >> width) - 1)
    for byte in data[at + 1:at + width]:
        value = (value << 8) | byte
    return value, width


def ebml_size(data, at, end):
    '''An element's data size and its width; `None` if it is not whole or is unknown.'''
    got = ebml_vint(data, at, end, False)
    if got is None or got[0] == (1 << (7 * got[1])) - 1:
        return None
    return got


def ebml_container(head, size):
    known = min(len(head), size)
    if known < 5 or int.from_bytes(head[:4], "big") != EBML_HEADER_ID:
        return None
    got = ebml_size(head, 4, known)
    if got is None:
        return None
    at = 4 + got[1]
    end = at + got[0]
    if end > known or end >= size:
        return None
    doctypes = []
    while at < end:
        ident = ebml_vint(head, at, end, True)
        if ident is None:
            return None
        at += ident[1]
        got = ebml_size(head, at, end)
        if got is None or at + got[1] + got[0] > end:
            return None
        at += got[1]
        if ident[0] == EBML_DOCTYPE_ID:
            doctypes.append(bytes(head[at:at + got[0]]).split(b"\x00", 1)[0])
        at += got[0]
    if len(doctypes) != 1 or doctypes[0] not in EBML_DOCTYPES:
        return None
    return "Matroska or WebM", ".mkv"


def avi_container(head, size):
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"AVI ":
        return None
    riff = int.from_bytes(head[4:8], "little")
    if riff < 4 or 8 + riff > size:
        return None
    return "AVI", ".avi"


def video_container(head, size):
    '''The container a `size`-byte file starting with the bytes `head` is, as (name,
    extension); `None` for any other.'''
    for container in (iso_container, ebml_container, avi_container):
        found = container(head, size)
        if found is not None:
            return found
    return None


def probed_text(head):
    '''(demuxer, text) of the first text demuxer whose probe the bytes FFmpeg probes match.'''
    window = bytes(head[:VIDEO_CONTAINER_HEAD]).lower()
    for demuxer, every, some in PROBED_TEXT:
        if all(text in window for text in every) and (
            not some or any(text in window for text in some)
        ):
            return demuxer, every[0]
    return None


def video_container_problem(head, size):
    '''Why a `size`-byte clip whose first VIDEO_CONTAINER_HEAD bytes (or all, if fewer) are
    `head` is not one litetune decodes, or `None`.'''
    if video_container(head, size) is None:
        return (
            "is not an MP4, MOV, Matroska, WebM or AVI file: it begins %r. A playlist, a list "
            "of files or a stream description makes FFmpeg read what it names, so only a "
            "well-formed self-contained container is decoded"
            % bytes(head[:VIDEO_CONTAINER_SHOWN])
        )
    found = probed_text(head)
    if found is not None:
        return (
            "carries %r in its first %d bytes, which FFmpeg's %s demuxer probes for: FFmpeg "
            "could open it as a list of what it names, so it is not decoded"
            % (found[1], VIDEO_CONTAINER_HEAD, found[0])
        )
    return None
"""

_CONTAINER: dict[str, Any] = {}
exec(compile(CONTAINER_SOURCE, "litetune video container source", "exec"), _CONTAINER)  # noqa: S102

CONTAINER_HEAD: Final[int] = _CONTAINER["VIDEO_CONTAINER_HEAD"]


def container_problem(head: bytes, size: int) -> str | None:
    """Why a `size`-byte clip whose first `CONTAINER_HEAD` bytes (or all, if fewer) are `head`
    is not one litetune decodes (`CONTAINER_SOURCE`)."""
    problem: str | None = _CONTAINER["video_container_problem"](head, size)
    return problem


# Runs inside envs.VIDEO_FRAMES, after `VIDEO_TURN_SOURCE`, whose `video_turn` builds the turn
# from the parts here as every later stage builds it from the manifest. Per clip:
#
# - the frames: the indices the checkpoint's video processor samples (its `sample_frames`, with
#   the spec's `sampling`), from the metadata transformers itself reads with torchcodec
#   (`read_video_torchcodec`, transformers 5.27.1 `video_utils.py:639-660`), decoded at them
#   with torchcodec's `get_frames_at`, from the bytes that were hashed;
# - the text between them, as the recipe's processor writes it (`RECIPES`);
# - the proof: the checkpoint's own video path (`apply_chat_template` with the clip as a video
#   item) against the frames, re-read from the PNG files the split holds, as image items between
#   that text, given the spec's `processor_settings`. The input ids must be equal, and the
#   token count of each row's turn, read with the tokenizer alone, must give the same ids for
#   the proof's question;
# - the manifest `video_manifest` reads.
#
# An error on one clip is that clip's answer; an FFmpeg torchcodec cannot load is the
# environment's, and ends the script with NO_FFMPEG_EXIT.
FRAMES_SCRIPT = (
    VIDEO_TURN_SOURCE
    + CONTAINER_SOURCE
    + r'''

def sha256_hex(data):
    import hashlib

    return hashlib.sha256(data).hexdigest()


def smolvlm2_parts(metadata):
    """SmolVLM2's text for a video (transformers 5.27.1 `processing_smolvlm.py:27-33, 167-190`):
    the frame count in words and the length as H:MM:SS, then per frame its MM:SS, then a blank
    line; each frame a part of its own where the processor writes its markers."""
    from datetime import timedelta

    from num2words import num2words

    timestamps = [(int(second // 60), int(second % 60)) for second in metadata.timestamps]
    duration = (
        int(metadata.duration) if metadata.duration is not None else int(metadata.timestamps[-1])
    )
    parts = [{"text": (
        "You are provided the following series of %s frames from a %s [H:MM:SS] video.\n"
        % (num2words(len(timestamps)), str(timedelta(seconds=int(duration))))
    )}]
    for index, (minutes, seconds) in enumerate(timestamps):
        parts.append({"text": "\nFrame from %02d:%02d:" % (minutes, seconds)})
        parts.append({"frame": index})
    parts.append({"text": "\n\n"})
    return parts


def smolvlm2_frame(processor):
    """What SmolVLM2's processor puts in place of one frame's image token: one global view, no
    crops (`replace_image_token` with no rows and no columns)."""
    return processor.replace_image_token({"rows": [[0]], "cols": [[0]]}, 0)


# Per recipe: its text between the frames, and what one frame's image token becomes.
RECIPES = {"smolvlm2-video/1": (smolvlm2_parts, smolvlm2_frame)}


def main():
    import json
    import sys
    from pathlib import Path

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))

    import torch
    import torchcodec
    import transformers
    from PIL import Image
    from torchcodec.decoders import VideoDecoder
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata

    try:
        from torchcodec._core import get_ffmpeg_library_versions

        ffmpeg = get_ffmpeg_library_versions()
    # torchcodec raises what its loader raised, for each FFmpeg version it tried.
    except Exception as exc:
        sys.stderr.write("torchcodec could not load an FFmpeg: %s: %s\n" % (
            type(exc).__name__, exc))
        return NO_FFMPEG_EXIT

    processor = AutoProcessor.from_pretrained(spec["model"], revision=spec["revision"])
    parts_of, frame_of = RECIPES[spec["recipe"]]
    out = Path(spec["out"])
    (out / "frames").mkdir(parents=True, exist_ok=True)
    versions = {
        "torch": torch.__version__,
        "torchcodec": torchcodec.__version__,
        "transformers": transformers.__version__,
        "ffmpeg": ffmpeg,
    }
    tools = {
        "torch": torch, "Image": Image, "VideoDecoder": VideoDecoder,
        "VideoMetadata": VideoMetadata, "processor": processor, "parts_of": parts_of,
        "frame_text": frame_of(processor), "versions": versions,
    }
    found = [clip(spec, job, out, tools) for job in spec["clips"]]
    Path(spec["answer"]).write_text(
        json.dumps({"versions": versions, "clips": found}), encoding="utf-8"
    )
    return 0


def turn_ids(processor, content, frame_text):
    """The ids of one user turn, read with the tokenizer alone: the template's rendering with
    each image token replaced by what the processor puts in its place."""
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
    )
    expanded = text.replace(processor.image_token, frame_text)
    return list(processor.tokenizer(expanded)["input_ids"])


def write_new(path, data):
    """`data` at `path`, written beside it and moved in, unless a file of those bytes is there."""
    import os

    if path.is_file() and sha256_hex(path.read_bytes()) == sha256_hex(data):
        return
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(data)
    os.replace(partial, path)


def clip(spec, job, out, tools):
    import io
    import json
    from pathlib import Path

    facts = {
        "sha256": job["sha256"], "error": None, "manifest": None, "manifest_sha256": None,
        "frames": [], "seconds": None, "proof": {}, "tokens": [],
    }
    copy = None
    # Every failure is this clip's answer, reported per clip: torchcodec, the processor and
    # Pillow raise RuntimeError, ValueError, OSError and more, and one clip must not hide what
    # the others are.
    try:
        data = Path(job["path"]).read_bytes()
        if sha256_hex(data) != job["sha256"]:
            raise ValueError(
                "its bytes hash to %s, not the %s prepare read; it changed since"
                % (sha256_hex(data), job["sha256"])
            )
        head = data[:VIDEO_CONTAINER_HEAD]
        problem = video_container_problem(head, len(data))
        if problem is not None:
            raise ValueError(problem)
        # The checkpoint's own video path opens a file by its path: it is given a copy of the
        # bytes hashed and checked here, never the row's path, which could change in between.
        copy = out / (".source-%s%s" % (job["sha256"], video_container(head, len(data))[1]))
        copy.write_bytes(data)
        torch, Image, processor = tools["torch"], tools["Image"], tools["processor"]
        decoder = tools["VideoDecoder"](data, seek_mode="exact", num_ffmpeg_threads=0)
        stream = decoder.metadata
        if stream.duration_seconds is None:
            # The checkpoint's own video path cannot sample such a clip either: SmolVLM2's
            # `sample_frames` multiplies the fps by `metadata["duration"]` before anything else
            # (transformers 5.27.1 `video_processing_smolvlm.py:264`), from the length
            # `read_video_torchcodec` reads off the same metadata (`video_utils.py:652`). So it
            # is this clip's error, as that path's would be; `replace_video_token`'s fallback
            # to the last frame's time (`processing_smolvlm.py:178`) is never reached.
            raise ValueError(
                "torchcodec reports no length for it, and the checkpoint's own sampler needs "
                "one (video_processing_smolvlm.py:264 multiplies the fps by the duration), so "
                "its own video path cannot sample it either"
            )
        metadata = tools["VideoMetadata"](
            total_num_frames=stream.num_frames,
            fps=stream.average_fps,
            duration=stream.duration_seconds,
            video_backend="torchcodec",
            height=stream.height,
            width=stream.width,
        )
        indices = [int(i) for i in processor.video_processor.sample_frames(
            metadata, **spec["sampling"])]
        if len(indices) > spec["max_frames"]:
            raise ValueError(
                "the processor sampled %d frames, more than the %d the spec takes"
                % (len(indices), spec["max_frames"])
            )
        metadata.frames_indices = indices
        batch = decoder.get_frames_at(indices=indices).data
        listed, pictures, files = [], [], []
        for tensor in batch:
            array = tensor.permute(1, 2, 0).contiguous().numpy()
            buffer = io.BytesIO()
            Image.fromarray(array, "RGB").save(buffer, format="PNG")
            png = buffer.getvalue()
            digest = sha256_hex(png)
            relative = "frames/%s.png" % digest
            write_new(out / relative, png)
            height, width = array.shape[0], array.shape[1]
            listed.append({
                "image": relative,
                "sha256": digest,
                "pixels_sha256": sha256_hex(
                    ("%dx%dx3:" % (height, width)).encode("ascii") + array.tobytes()
                ),
                "width": width,
                "height": height,
            })
            files.append(str(out / relative))
            # What the split holds, read back: the frames every later stage reads.
            with Image.open(out / relative) as written:
                pictures.append(written.convert("RGB"))
        parts = tools["parts_of"](metadata)
        read = {"parts": parts, "frame_paths": files, "order": spec["order"]}
        question = spec["proof_question"]
        own = processor.apply_chat_template(
            [{"role": "user", "content": [
                {"type": "video", "path": str(copy)}, {"type": "text", "text": question}]}],
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        )
        content, _ = video_turn(question, read, spec["order"])
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
        )
        ours = processor(
            text=[text], images=[pictures], return_tensors="pt", **spec["processor_settings"]
        )
        ids_equal = bool(torch.equal(own["input_ids"], ours["input_ids"]))
        pixels = None
        if own["pixel_values"].shape == ours["pixel_values"].shape:
            pixels = float(
                (own["pixel_values"].float() - ours["pixel_values"].float()).abs().max()
            )
        counted = turn_ids(processor, content, tools["frame_text"])
        proof = {
            "question": question,
            "input_ids_equal": ids_equal,
            "pixel_max_abs_diff": pixels,
            "pixel_shapes": [list(own["pixel_values"].shape), list(ours["pixel_values"].shape)],
            "user_tokens": int(own["input_ids"].shape[-1]),
            "counted_equal": counted == [int(i) for i in ours["input_ids"][0].tolist()],
            "processor_settings": spec["processor_settings"],
        }
        facts["proof"] = proof
        for prompt, completion in job["turns"]:
            content, _ = video_turn(prompt, read, spec["order"])
            facts["tokens"].append([
                len(turn_ids(processor, content, tools["frame_text"])),
                len(processor.tokenizer(
                    spec["answer_prefix"] + completion, add_special_tokens=False
                )["input_ids"]),
            ])
        manifest = {
            "schema": VIDEO_MANIFEST_SCHEMA,
            "recipe": spec["recipe"],
            "checkpoint": {"model": spec["model"], "revision": spec["revision"]},
            "source": {"sha256": job["sha256"], "bytes": len(data)},
            "decoded": {
                "decoder": "torchcodec",
                "versions": tools["versions"],
                "fps": stream.average_fps,
                "total_frames": stream.num_frames,
                "duration_s": stream.duration_seconds,
                "width": stream.width,
                "height": stream.height,
            },
            "sampling": spec["sampling"],
            "indices": indices,
            "frames": listed,
            "parts": parts,
            "order": spec["order"],
            "proof": proof,
        }
        written = json.dumps(manifest, sort_keys=True).encode("utf-8")
        name = "%s.json" % sha256_hex(written)
        write_new(out / name, written)
        facts.update(
            manifest=name,
            manifest_sha256=sha256_hex(written),
            frames=[f["image"] for f in listed],
            seconds=stream.duration_seconds,
        )
    except Exception as exc:
        facts["error"] = "%s: %s" % (type(exc).__name__, exc)
    finally:
        if copy is not None:
            copy.unlink(missing_ok=True)
    return facts


if __name__ == "__main__":
    import sys

    sys.exit(main())
'''
).replace("NO_FFMPEG_EXIT", str(NO_FFMPEG_EXIT))


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def facts_from(answer: Mapping[str, Any], turns: int) -> ClipFacts:
    """One clip's answer from the script, checked to be the shape it writes; `turns` is how
    many `(prompt, completion)` it was asked to count."""
    sha = answer.get("sha256")
    if not (isinstance(sha, str) and _SHA256.fullmatch(sha)):
        raise VideoCheckUnavailable(f"the video check answered a sha256 of {sha!r}")
    error = answer.get("error")
    if error is not None:
        if not isinstance(error, str):
            raise VideoCheckUnavailable(f"the video check answered an error of {error!r}")
        # Redacted as every stage's subprocess text is: FFmpeg's and the Hub's errors can name
        # a URL with its credentials.
        return ClipFacts(sha256=sha, error=envs.redact_text(error))
    manifest, digest = answer.get("manifest"), answer.get("manifest_sha256")
    if not (isinstance(digest, str) and _SHA256.fullmatch(digest)) or manifest != f"{digest}.json":
        raise VideoCheckUnavailable(
            f"the video check answered the manifest {manifest!r} with the digest {digest!r}"
        )
    frames = answer.get("frames")
    if (
        not isinstance(frames, list)
        or not frames
        or not all(
            isinstance(f, str) and re.fullmatch(rf"{FRAMES_DIR}/[0-9a-f]{{64}}\.png", f)
            for f in frames
        )
    ):
        raise VideoCheckUnavailable(f"the video check answered the frames {frames!r}")
    seconds = answer.get("seconds")
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int | float)
        or not math.isfinite(seconds)
        or seconds < 0
    ):
        raise VideoCheckUnavailable(f"the video check answered a length of {seconds!r}")
    proof = answer.get("proof")
    if not isinstance(proof, dict) or not isinstance(proof.get("input_ids_equal"), bool):
        raise VideoCheckUnavailable(f"the video check answered a proof of {proof!r}")
    tokens = answer.get("tokens")
    if (
        not isinstance(tokens, list)
        or len(tokens) != turns
        or not all(
            isinstance(t, list) and len(t) == 2 and all(_count(n) for n in t) for t in tokens
        )
    ):
        raise VideoCheckUnavailable(
            f"the video check answered token counts {tokens!r} for {turns} turns"
        )
    return ClipFacts(
        sha256=sha,
        manifest=manifest,
        manifest_sha256=digest,
        frames=tuple(frames),
        seconds=float(seconds),
        proof=MappingProxyType(dict(proof)),
        tokens=tuple((int(t[0]), int(t[1])) for t in tokens),
    )


NO_FFMPEG = (
    "torchcodec found no FFmpeg it can load ({why}). It decodes with the FFmpeg already "
    "installed (torchcodec 0.17.0's description on PyPI): on Linux the `ffmpeg` package; on "
    "macOS Homebrew's `ffmpeg`, which its wheel looks for in /opt/homebrew/opt/ffmpeg/lib. "
    "Install it and run prepare again"
)


def _script_spec(spec: VideoSpec) -> dict[str, Any]:
    """What the script is told of the spec."""
    return {
        "model": spec.model,
        "revision": spec.revision,
        "recipe": spec.recipe,
        "sampling": dict(spec.sampling),
        "max_frames": spec.max_frames,
        "order": spec.order,
        "processor_settings": dict(spec.processor_settings),
        "answer_prefix": spec.picture.script.get("answer_prefix", ""),
        "proof_question": PROOF_QUESTION,
    }


@dataclass
class TorchcodecVideoDecoder:
    """The real decoder: `FRAMES_SCRIPT` inside `envs.VIDEO_FRAMES`, one subprocess for each
    batch of `batch` clips, each given `timeout_s`.

    No other decoder stands in when it cannot run: transformers 5.27.1 decodes the checkpoint's
    own video path with torchcodec, so frames another decoder gave would be proved against a
    path that is not the one the frames came from.
    """

    env: envs.StageEnv = envs.VIDEO_FRAMES
    # Per batch of `batch` clips (`VIDEO_CHECK_BATCH`).
    timeout_s: int = VIDEO_CHECK_TIMEOUT_S
    batch: int = VIDEO_CHECK_BATCH
    auto_provision: bool = True
    # Filled in by `decode` from the script's answer.
    versions: dict[str, Any] | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "decoder": "torchcodec",
            "versions": self.versions,
            "environment": self.env.name,
            "requirements": envs.shown_requirements(self.env.requirements),
        }

    def decode(
        self, clips: Sequence[ClipRequest], spec: VideoSpec, out_dir: Path
    ) -> list[ClipFacts]:
        if self.auto_provision:
            try:
                self.env.provision()
            except (RuntimeError, OSError) as exc:
                logger.exception("could not provision environment %r", self.env.name)
                raise VideoCheckUnavailable(
                    f"environment {self.env.name!r} unavailable: {exc}"
                ) from exc
        out_dir.mkdir(parents=True, exist_ok=True)
        # In the split's order, batch by batch: the same clips give the same frames and
        # manifests wherever the batches fall, and a frame two clips share is written once
        # (`write_new`).
        batches = [list(clips[at : at + self.batch]) for at in range(0, len(clips), self.batch)]
        found: list[ClipFacts] = []
        for number, batch in enumerate(batches, start=1):
            found += self._decode_batch(batch, spec, out_dir, number, len(batches))
            logger.info(
                "video check: batch %d of %d answered, %d of %d clips decoded",
                number,
                len(batches),
                len(found),
                len(clips),
            )
        return found

    def _decode_batch(
        self,
        clips: Sequence[ClipRequest],
        spec: VideoSpec,
        out_dir: Path,
        number: int,
        batches: int,
    ) -> list[ClipFacts]:
        """One call of the script on `clips`, the `number`th of `batches`."""
        with tempfile.TemporaryDirectory(prefix="litetune-video-") as tmp:
            work = Path(tmp)
            script = work / "frames.py"
            script.write_text(FRAMES_SCRIPT, encoding="utf-8")
            answer = work / "frames.json"
            config = work / "config.json"
            config.write_text(
                json.dumps(
                    {
                        **_script_spec(spec),
                        "out": str(out_dir),
                        "answer": str(answer),
                        "clips": [
                            {"path": str(c.source), "sha256": c.sha256, "turns": list(c.turns)}
                            for c in clips
                        ],
                    }
                ),
                encoding="utf-8",
            )
            try:
                proc = self.env.run(["python", str(script), str(config)], timeout=self.timeout_s)
            except subprocess.TimeoutExpired as exc:
                rows = [c.where or str(c.source) for c in clips]
                shown = ", ".join(rows[:VIDEO_CHECK_ROWS_SHOWN])
                more = len(rows) - VIDEO_CHECK_ROWS_SHOWN
                named = f"{shown} and {more} more" if more > 0 else shown
                logger.warning(
                    "video check batch %d of %d did not answer within %ss",
                    number,
                    batches,
                    self.timeout_s,
                )
                raise VideoCheckUnavailable(
                    f"the video check did not answer within {self.timeout_s}s for batch {number} "
                    f"of {batches}, {len(clips)} clip(s) first given by rows {named}"
                ) from exc
            except OSError as exc:
                logger.exception("could not start the video check script")
                raise VideoCheckUnavailable(f"{type(exc).__name__}: {exc}") from exc
            stderr = envs.redact_text(proc.stderr or "").strip()
            if proc.returncode == NO_FFMPEG_EXIT:
                raise VideoCheckUnavailable(NO_FFMPEG.format(why=stderr[-300:] or "no stderr"))
            if proc.returncode != 0 or not answer.is_file():
                reading = read_returncode(proc.returncode)
                raise VideoCheckUnavailable(
                    f"the video check was {reading.describe('the clips')} without an answer: "
                    f"{stderr[-300:] or 'no stderr'}"
                )
            try:
                payload = json.loads(answer.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                logger.exception("the video check's answer could not be read")
                raise VideoCheckUnavailable(
                    f"the video check's answer could not be read: {type(exc).__name__}: {exc}"
                ) from exc
        if not isinstance(payload, dict):
            raise VideoCheckUnavailable(
                f"the video check answered {type(payload).__name__}, not an object"
            )
        answers = payload.get("clips")
        if not isinstance(answers, list) or len(answers) != len(clips):
            raise VideoCheckUnavailable(
                f"the video check answered for {len(answers) if isinstance(answers, list) else 0} "
                f"of {len(clips)} clips"
            )
        if not all(isinstance(a, dict) for a in answers):
            raise VideoCheckUnavailable("the video check answered something other than an object")
        versions = payload.get("versions")
        if not isinstance(versions, dict):
            # The split records what decoded its frames; an answer that does not say is not one.
            raise VideoCheckUnavailable(f"the video check answered the versions {versions!r}")
        if number > 1 and versions != self.versions:
            # One environment decodes every batch; a split whose clips were decoded by two
            # versions of it would not be one decoding.
            raise VideoCheckUnavailable(
                f"the video check's batch {number} answered versions {versions!r}, and the "
                f"first {self.versions!r}"
            )
        self.versions = versions
        found = [facts_from(a, len(c.turns)) for a, c in zip(answers, clips, strict=True)]
        for facts, asked in zip(found, clips, strict=True):
            if facts.sha256 != asked.sha256:
                raise VideoCheckUnavailable(
                    f"the video check answered for {facts.sha256} where {asked.sha256} was asked"
                )
        return found
