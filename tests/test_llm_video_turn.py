"""`llm_video.VIDEO_TURN_SOURCE`, run in this process as the scripts run it: the manifest it
reads, what it refuses, and the user turn it builds, against SmolVLM2's own video expansion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import jinja2
import pytest
from llm_video_fixtures import FIXTURES, png, smolvlm2_parts, write_video

from litetune import llm_audio, llm_images, llm_video, models
from litetune.llm_images import ImageRowError

SPEC = llm_video.SMOLVLM2_500M_VIDEO
SMOLVLM2 = SPEC.model

# The scripts' reader, compiled from the source they are given.
SOURCE: dict[str, Any] = {}
exec(compile(llm_video.VIDEO_TURN_SOURCE, "video turn", "exec"), SOURCE)  # noqa: S102
video_manifest = SOURCE["video_manifest"]
video_turn = SOURCE["video_turn"]


def _terms(max_frames: int) -> dict[str, Any]:
    """What the spec holds a manifest to (`llm_video.manifest_terms`), with `max_frames`."""
    return {**llm_video.manifest_terms(SPEC), "max_frames": max_frames}


# What SmolVLM2's processor writes for one frame: 64 `<image>` between its markers, one global
# view, no splitting (transformers 5.27.1 `processing_smolvlm.py:69-76`).
FRAME = "<fake_token_around_image><global-img>" + "<image>" * 64 + "<fake_token_around_image>"


def _render(content: list[dict[str, Any]]) -> str:
    """The user turn through the checkpoint's own template (chat_template.json at 4cde9d20),
    with each `<image>` expanded as the processor expands it."""
    template = (FIXTURES / "smolvlm2-500m-4cde9d2.chat_template.jinja").read_text(encoding="utf-8")
    text = jinja2.Template(template).render(
        messages=[{"role": "user", "content": content}], add_generation_prompt=True
    )
    return text.replace("<image>", FRAME)


# The processor's expansion of a 10.5 s, 24 fps clip at its defaults, as a run of the real
# processor gave it (2026-12-27, transformers 5.27.1, outside litetune): ten frames, whose
# timestamps skip 00:07. One frame of a clip under a second and two of a 2 s clip are written
# here from the same code by hand (`processing_smolvlm.py:167-190`).
CASES = {
    1: (
        ["00:00"],
        "0:00:00",
        "one",
        "<|im_start|>User: You are provided the following series of one frames from a 0:00:00 "
        "[H:MM:SS] video.\n\nFrame from 00:00:" + FRAME + "\n\nWhat color is it?"
        "<end_of_utterance>\nAssistant:",
    ),
    2: (
        ["00:00", "00:01"],
        "0:00:02",
        "two",
        "<|im_start|>User: You are provided the following series of two frames from a 0:00:02 "
        "[H:MM:SS] video.\n\nFrame from 00:00:" + FRAME + "\nFrame from 00:01:" + FRAME + "\n\n"
        "What color is it?<end_of_utterance>\nAssistant:",
    ),
    10: (
        [f"00:{s:02d}" for s in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10)],
        "0:00:10",
        "ten",
        "<|im_start|>User: You are provided the following series of ten frames from a 0:00:10 "
        "[H:MM:SS] video.\n"
        + "".join(f"\nFrame from 00:{s:02d}:" + FRAME for s in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10))
        + "\n\nWhat color is it?<end_of_utterance>\nAssistant:",
    ),
}


@pytest.mark.parametrize("frames", sorted(CASES))
def test_the_turn_renders_as_smolvlm2s_own_video_expansion(tmp_path, frames):
    stamps, duration, count, expected = CASES[frames]
    path, digest = write_video(tmp_path, frames, smolvlm2_parts(stamps, duration, count))
    manifest = video_manifest(str(path), digest, _terms(SPEC.max_frames))
    content, paths = video_turn("What color is it?", manifest, SPEC.order)
    assert _render(content) == expected
    assert paths == manifest["frame_paths"]
    assert len(paths) == frames == sum(1 for part in content if part["type"] == "image")


def test_adjacent_texts_are_one_part_and_the_question_comes_last(tmp_path):
    path, digest = write_video(tmp_path, 2, smolvlm2_parts(["00:00", "00:01"], "0:00:02", "two"))
    content, _ = video_turn("Q?", video_manifest(str(path), digest, _terms(64)), SPEC.order)
    intro = "You are provided the following series of two frames from a 0:00:02 [H:MM:SS] video.\n"
    assert content == [
        {"type": "text", "text": intro + "\nFrame from 00:00:"},
        {"type": "image"},
        {"type": "text", "text": "\nFrame from 00:01:"},
        {"type": "image"},
        {"type": "text", "text": "\n\nQ?"},
    ]


def test_the_frames_are_given_in_the_order_of_their_parts(tmp_path):
    path, digest = write_video(tmp_path, 3)
    manifest = video_manifest(str(path), digest, _terms(64))
    listed = json.loads(path.read_text(encoding="utf-8"))["frames"]
    _, paths = video_turn("Q", manifest, SPEC.order)
    assert [Path(p).name for p in paths] == [Path(f["image"]).name for f in listed]
    assert len(set(paths)) == 3


def test_the_modules_reader_is_the_scripts(tmp_path):
    path, digest = write_video(tmp_path, 2)
    manifest = llm_video.read_manifest(path, digest, SPEC)
    assert manifest == video_manifest(str(path), digest, _terms(SPEC.max_frames))
    assert llm_video.turn("Q", manifest, SPEC) == video_turn("Q", manifest, SPEC.order)


# -- what the reader refuses ---------------------------------------------------------------


OTHER_CHECKPOINT = {"model": "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "revision": SPEC.revision}


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"checkpoint": OTHER_CHECKPOINT}, "was written by the checkpoint"),
        ({"checkpoint": {"model": SMOLVLM2, "revision": "0" * 40}}, "by the checkpoint"),
        ({"checkpoint": None}, "was written by the checkpoint None"),
        ({"sampling": {"fps": 2, "num_frames": 64}}, "was sampled with {'fps': 2"),
        ({"sampling": {"fps": 1, "num_frames": 32}}, "was sampled with"),
        ({"sampling": None}, "was sampled with None"),
    ],
    ids=["model", "revision", "no-checkpoint", "fps", "frames", "no-sampling"],
)
def test_a_manifest_of_another_checkpoint_revision_or_sampling_is_refused(tmp_path, changed, said):
    # Frames another checkpoint, revision or sampling made are not the ones this spec's model
    # sees of the clip: every reader refuses them, the scripts' and this process's alike.
    path, digest = write_video(tmp_path, 2, **changed)
    with pytest.raises(ValueError, match=said):
        video_manifest(str(path), digest, _terms(64))
    with pytest.raises(ValueError, match=said):
        llm_video.read_manifest(path, digest, SPEC)
    with pytest.raises(ValueError, match=said):
        llm_video.entry_turn("Q", llm_video.video_entry(path, digest, SPEC))


def test_a_manifest_is_held_to_the_spec_the_reader_is_given(tmp_path):
    from dataclasses import replace

    path, digest = write_video(tmp_path, 2)
    other = replace(SPEC, revision="1" * 40)
    with pytest.raises(ValueError, match="was written by the checkpoint"):
        llm_video.read_manifest(path, digest, other)
    with pytest.raises(ValueError, match="was sampled with"):
        llm_video.read_manifest(path, digest, replace(SPEC, sampling={"fps": 1}))
    with pytest.raises(ValueError, match="was written by the recipe 'smolvlm2-video/1'"):
        llm_video.read_manifest(path, digest, replace(SPEC, recipe="smolvlm2-video/2"))
    # The entry a verify script is given carries what it holds the manifest to.
    entry = llm_video.video_entry(path, digest, SPEC)
    assert {k: entry[k] for k in llm_video.ENTRY_TERMS} == llm_video.manifest_terms(SPEC)
    assert llm_video.script_entry(entry) == {k: v for k, v in entry.items()}


def test_the_record_names_its_model():
    record = {**llm_video.script_spec(SPEC), "frames": {"min": 1, "max": 3, "rows": 2}}
    assert record["model"] == SMOLVLM2
    assert llm_video.record_problem(record, SPEC) is None
    assert "'video.model'" in str(llm_video.record_problem({**record, "model": "x"}, SPEC))


def test_a_frame_changed_after_prepare_is_refused(tmp_path):
    path, digest = write_video(tmp_path, 2)
    frame = path.parent / json.loads(path.read_text(encoding="utf-8"))["frames"][1]["image"]
    frame.write_bytes(frame.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="frame 1 .*changed after prepare"):
        video_manifest(str(path), digest, _terms(64))


def test_a_missing_frame_is_refused(tmp_path):
    path, digest = write_video(tmp_path, 2)
    frame = path.parent / json.loads(path.read_text(encoding="utf-8"))["frames"][0]["image"]
    frame.unlink()
    with pytest.raises(ValueError, match="frame 0 .*cannot be read"):
        video_manifest(str(path), digest, _terms(64))


def test_a_manifest_that_is_not_the_rows_is_refused(tmp_path):
    path, digest = write_video(tmp_path, 2)
    other = "0" * 64
    with pytest.raises(ValueError, match="changed after prepare wrote the split"):
        video_manifest(str(path), other, _terms(64))


def test_the_frames_the_spec_takes_are_the_most_a_manifest_gives(tmp_path):
    path, digest = write_video(tmp_path, 3)
    assert len(video_manifest(str(path), digest, _terms(3))["frame_paths"]) == 3
    with pytest.raises(ValueError, match="gives 3 frames, more than the 2"):
        video_manifest(str(path), digest, _terms(2))


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"schema": "litetune.video/0"}, "schema"),
        ({"recipe": "smolvlm2-video/0"}, "recipe"),
        ({"order": "text,video"}, "order"),
        ({"proof": {"input_ids_equal": False}}, "no proof"),
        ({"proof": None}, "no proof"),
        ({"frames": []}, "gives no frames"),
        ({"parts": []}, "gives no parts"),
    ],
    ids=["schema", "recipe", "order", "proof-unequal", "proof-missing", "no-frames", "no-parts"],
)
def test_a_manifest_of_another_kind_is_refused(tmp_path, changed, said):
    path, digest = write_video(tmp_path, 2, **changed)
    with pytest.raises(ValueError, match=said):
        video_manifest(str(path), digest, _terms(64))


ONCE_IN_ORDER = "not each of its 2 frames once and in order"


@pytest.mark.parametrize(
    ("parts", "said"),
    [
        ([{"frame": 0}], r"gives frames \[0\] in its parts, " + ONCE_IN_ORDER),
        ([{"frame": 1}, {"frame": 0}], r"gives frames \[1, 0\] in its parts, " + ONCE_IN_ORDER),
        ([{"frame": 0}, {"frame": 0}, {"frame": 1}], r"\[0, 0, 1\] in its parts, " + ONCE_IN_ORDER),
        ([{"frame": 0}, {"frame": 1}, {"frame": 2}], r"\[0, 1, 2\] in its parts, " + ONCE_IN_ORDER),
        ([{"frame": 0}, {"frame": True}], "has a frame part that is not an index"),
    ],
    ids=["one-missing", "reversed", "twice", "one-too-many", "bool"],
)
def test_parts_that_do_not_give_each_frame_once_in_order_are_refused(tmp_path, parts, said):
    path, digest = write_video(tmp_path, 2, parts=parts)
    with pytest.raises(ValueError, match=said):
        video_manifest(str(path), digest, _terms(64))


@pytest.mark.parametrize(
    "part",
    [{"text": "a", "frame": 0}, {"image": 0}, {"text": 7}, "text"],
    ids=["both", "neither", "text-not-string", "not-an-object"],
)
def test_a_part_that_is_not_one_text_or_one_frame_is_refused(tmp_path, part):
    path, digest = write_video(tmp_path, 1, parts=[part, {"frame": 0}])
    with pytest.raises(ValueError, match="part"):
        video_manifest(str(path), digest, _terms(64))


def _outside(tmp_path: Path) -> tuple[Path, str]:
    """A file beside the split, outside the manifest's folder, and its sha256."""
    data = png(250)
    (tmp_path / "outside.png").write_bytes(data)
    return tmp_path / "outside.png", hashlib.sha256(data).hexdigest()


def test_a_frame_outside_the_manifests_folder_is_refused_with_the_right_digest(tmp_path):
    _, digest_outside = _outside(tmp_path)
    frames = [{"image": "../outside.png", "sha256": digest_outside}]
    path, digest = write_video(tmp_path, 1, frames=frames)
    with pytest.raises(ValueError, match="frame 0 as '../outside.png', outside its folder"):
        video_manifest(str(path), digest, _terms(64))


@pytest.mark.posix
def test_a_frame_linked_out_of_the_manifests_folder_is_refused(tmp_path):
    outside, digest_outside = _outside(tmp_path)
    (tmp_path / "video" / "frames").mkdir(parents=True)
    (tmp_path / "video" / "frames" / "link.png").symlink_to(outside)
    frames = [{"image": "frames/link.png", "sha256": digest_outside}]
    path, digest = write_video(tmp_path, 1, frames=frames)
    with pytest.raises(ValueError, match="outside its folder"):
        video_manifest(str(path), digest, _terms(64))


def test_a_frame_named_by_an_absolute_path_is_refused_even_inside_the_folder(tmp_path):
    path, _ = write_video(tmp_path, 1)
    [frame] = json.loads(path.read_text(encoding="utf-8"))["frames"]
    absolute = str((path.parent / frame["image"]).resolve())
    path, digest = write_video(tmp_path, 1, frames=[{**frame, "image": absolute}])
    with pytest.raises(ValueError, match="not a path inside its folder"):
        video_manifest(str(path), digest, _terms(64))


@pytest.mark.parametrize(
    "image", ["frames\\x.png", "C:x.png", ""], ids=["backslash", "drive", "empty"]
)
def test_a_frame_path_prepare_does_not_write_is_refused(tmp_path, image):
    path, digest = write_video(tmp_path, 1, frames=[{"image": image, "sha256": "0" * 64}])
    with pytest.raises(ValueError, match="not a path inside its folder"):
        video_manifest(str(path), digest, _terms(64))


def test_a_frame_without_a_digest_is_refused(tmp_path):
    path, digest = write_video(tmp_path, 1, frames=[{"image": "frames/x.png", "sha256": "abc"}])
    with pytest.raises(ValueError, match="not a sha256"):
        video_manifest(str(path), digest, _terms(64))


def test_the_turn_is_refused_for_another_order(tmp_path):
    path, digest = write_video(tmp_path, 1)
    manifest = video_manifest(str(path), digest, _terms(64))
    with pytest.raises(ValueError, match="none of"):
        video_turn("Q", manifest, "text,video")
    with pytest.raises(ValueError, match="written for the order"):
        video_turn("Q", {**manifest, "order": "other"}, SPEC.order)


# -- the spec and the split's media --------------------------------------------------------


def test_smolvlm2s_spec_is_its_picture_spec_at_its_revision():
    assert SPEC.picture is llm_images.SMOLVLM2_500M
    assert SPEC.revision == llm_images.SMOLVLM2_500M.template_revision
    assert SPEC.recipe == "smolvlm2-video/1"
    assert dict(SPEC.sampling) == {"fps": 1, "num_frames": 64}
    assert (SPEC.max_frames, SPEC.cache_length, SPEC.order) == (64, 8192, "video,text")
    assert llm_video.VIDEO_SPECS == (SPEC,)


def test_the_families_video_is_not_built_for_are_the_rules():
    families = {rule.family for rule in models.RULES}
    assert set(llm_video.VIDEO_NOT_BUILT) == {"qwen-3.5"} <= families
    said = llm_video.VIDEO_NOT_BUILT["qwen-3.5"]
    assert "temporal_patch_size 2" in said and "PICTURE_SIZES" in said


def test_a_spec_is_found_by_id_and_through_a_record(tmp_path):
    assert llm_video.video_spec_named(SMOLVLM2.upper()) is SPEC
    assert llm_video.video_spec_named("google/gemma-4-E2B-it") is None
    assert llm_video.video_spec_for(SMOLVLM2) is SPEC
    tuned = tmp_path / "tuned"
    tuned.mkdir()
    (tuned / "litetune.json").write_text(json.dumps({"base_model": SMOLVLM2}), encoding="utf-8")
    assert llm_video.video_spec_for(str(tuned)) is SPEC
    assert llm_video.video_spec_for(None) is None


def test_a_video_models_split_is_read_for_pictures_and_videos():
    assert llm_video.split_media_for(SMOLVLM2) == ("image", "video")
    assert llm_video.split_media_for("google/gemma-4-E2B-it") == llm_audio.FAMILY_MEDIA
    assert llm_video.split_media_for("Qwen/Qwen3-0.6B") == llm_images.PICTURE_MEDIA


def _split(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_split_media_reads_a_video_rows_manifest(tmp_path):
    manifest, digest = write_video(tmp_path, 2)
    relative = manifest.relative_to(tmp_path).as_posix()
    row = {"prompt": "Q", "completion": "A", "video": relative, "video_sha256": digest}
    refs = llm_images.split_media(_split(tmp_path, [row]), media=llm_video.VIDEO_MEDIA)
    assert refs is not None
    [ref] = refs
    assert (ref.kind, ref.relative, ref.sha256) == ("video", relative, digest)
    assert ref.as_dict() == {"video": relative, "video_sha256": digest}


def test_a_row_with_a_picture_and_a_video_is_refused(tmp_path):
    row = {"prompt": "Q", "completion": "A", "image": "a.png", "video": "video/x.json"}
    with pytest.raises(ImageRowError, match=r":1: this row gives a picture and a video\. "):
        llm_images.split_media(_split(tmp_path, [row]), media=llm_video.VIDEO_MEDIA)


def test_a_split_of_pictures_and_videos_is_refused_naming_both(tmp_path):
    rows = [
        {"prompt": "Q", "completion": "A", "image": "a.png"},
        {"prompt": "Q", "completion": "A", "video": "video/x.json"},
    ]
    with pytest.raises(ImageRowError, match=r":2: this row gives a video, and line 1 a picture"):
        llm_images.split_media(_split(tmp_path, rows), media=llm_video.VIDEO_MEDIA)


def test_a_picture_and_an_audio_clip_keep_their_measured_refusal():
    assert llm_images.both_media(["image", "audio"]) == llm_images.BOTH_MEDIA
    assert llm_images.BOTH_MEDIA.startswith(
        "this row gives both a picture and an audio clip. litetune trains a row with one or the "
        "other"
    )
    assert llm_images.MEDIA == {"image": "picture", "audio": "audio clip", "video": "video"}
