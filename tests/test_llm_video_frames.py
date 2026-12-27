"""`llm_video.TorchcodecVideoDecoder` and `FRAMES_SCRIPT`, without torch: what the parent
believes of the script's answer, what it refuses, and the recipe's text the script writes.

The script itself runs on a real clip in `test_llm_video_frames_real.py`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from llm_video_fixtures import smolvlm2_parts

from litetune import envs, llm_video
from litetune.llm_video import (
    NO_FFMPEG_EXIT,
    ClipRequest,
    TorchcodecVideoDecoder,
    VideoCheckUnavailable,
    facts_from,
)

SPEC = llm_video.SMOLVLM2_500M_VIDEO
SHA = "a" * 64
MANIFEST = "b" * 64


def _answer(**changed: Any) -> dict[str, Any]:
    answer: dict[str, Any] = {
        "sha256": SHA,
        "error": None,
        "manifest": f"{MANIFEST}.json",
        "manifest_sha256": MANIFEST,
        "frames": [f"frames/{'c' * 64}.png"],
        "seconds": 10.5,
        "proof": {"input_ids_equal": True, "pixel_max_abs_diff": 0.0, "counted_equal": True},
        "tokens": [[810, 1]],
    }
    answer.update(changed)
    return answer


def test_an_answer_in_the_scripts_shape_is_read():
    facts = facts_from(_answer(), 1)
    assert facts.manifest == f"{MANIFEST}.json"
    assert facts.frames == (f"frames/{'c' * 64}.png",)
    assert facts.tokens == ((810, 1),)
    assert facts.proven


def test_a_clips_error_is_its_answer():
    facts = facts_from({"sha256": SHA, "error": "RuntimeError: no video stream"}, 1)
    assert facts.error == "RuntimeError: no video stream"
    assert not facts.proven


@pytest.mark.parametrize(
    "changed",
    [
        {"sha256": "x" * 64},
        {"error": 3},
        {"manifest": "../elsewhere.json"},
        {"manifest_sha256": "nope"},
        {"frames": []},
        {"frames": ["../frames/x.png"]},
        {"frames": [f"frames/{'c' * 64}.jpg"]},
        {"seconds": True},
        {"seconds": -1},
        {"proof": {"input_ids_equal": "yes"}},
        {"proof": None},
        {"tokens": [[810, 1], [800, 2]]},
        {"tokens": [[810]]},
        {"tokens": [[810, True]]},
        {"tokens": [[810, -1]]},
    ],
)
def test_an_answer_not_in_the_scripts_shape_is_refused(changed):
    with pytest.raises(VideoCheckUnavailable):
        facts_from(_answer(**changed), 1)


def _clip(tmp_path: Path) -> ClipRequest:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"not decoded here")
    return ClipRequest(source, SHA, (("What colour is it?", "red"),))


def _answering(payload: dict[str, Any] | None, returncode: int = 0, stderr: str = ""):
    seen: list[dict[str, Any]] = []

    def run(self, args, timeout: int | None = 3600, **kwargs):
        config = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        seen.append({"env": self, "config": config, "timeout": timeout, "script": args[1]})
        if payload is not None:
            Path(config["answer"]).write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.CompletedProcess(args, returncode, "", stderr)

    return run, seen


def test_the_script_runs_once_in_video_frames_with_the_specs_recipe(monkeypatch, tmp_path):
    run, seen = _answering({"versions": {"torchcodec": "0.17.0"}, "clips": [_answer()]})
    monkeypatch.setattr(envs.StageEnv, "run", run)
    decoder = TorchcodecVideoDecoder(auto_provision=False)
    found = decoder.decode([_clip(tmp_path)], SPEC, tmp_path / "video")
    assert [f.manifest for f in found] == [f"{MANIFEST}.json"]
    assert len(seen) == 1
    assert seen[0]["env"] is envs.VIDEO_FRAMES
    assert seen[0]["timeout"] == llm_video.VIDEO_CHECK_TIMEOUT_S
    config = seen[0]["config"]
    assert config["model"] == SPEC.model and config["revision"] == SPEC.revision
    assert config["recipe"] == "smolvlm2-video/1"
    assert config["sampling"] == {"fps": 1, "num_frames": 64}
    assert config["processor_settings"] == {"do_image_splitting": False}
    assert config["answer_prefix"] == " "
    assert config["out"] == str(tmp_path / "video")
    assert config["clips"] == [
        {
            "path": str(tmp_path / "clip.mp4"),
            "sha256": SHA,
            "turns": [["What colour is it?", "red"]],
        }
    ]
    assert decoder.describe()["versions"] == {"torchcodec": "0.17.0"}
    assert decoder.describe()["environment"] == "video-frames"


def test_video_frames_is_train_vision_with_torchcodec():
    assert envs.VIDEO_FRAMES.requirements == (*envs.TRAIN_VISION.requirements, "torchcodec==0.17.0")
    assert envs.VIDEO_FRAMES.system_requirements == ("ffmpeg",)
    assert envs.VIDEO_FRAMES.identity != envs.TRAIN_VISION.identity


def test_no_ffmpeg_is_the_environment_and_says_how_to_get_one(monkeypatch, tmp_path):
    run, _ = _answering(None, NO_FFMPEG_EXIT, "torchcodec could not load an FFmpeg: OSError: x")
    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable, match=r"no FFmpeg it can load .*OSError: x"):
        TorchcodecVideoDecoder(auto_provision=False).decode([_clip(tmp_path)], SPEC, tmp_path)


def test_a_failed_script_is_unavailable_not_an_answer(monkeypatch, tmp_path):
    run, _ = _answering(None, 1, "ModuleNotFoundError: No module named 'torchcodec'")
    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable, match="No module named 'torchcodec'"):
        TorchcodecVideoDecoder(auto_provision=False).decode([_clip(tmp_path)], SPEC, tmp_path)


def test_a_script_that_exits_non_zero_after_answering_is_not_believed(monkeypatch, tmp_path):
    run, _ = _answering({"clips": [_answer()]}, 1, "killed while flushing")
    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable, match="killed while flushing"):
        TorchcodecVideoDecoder(auto_provision=False).decode([_clip(tmp_path)], SPEC, tmp_path)


def test_an_answer_for_another_clip_is_unavailable(monkeypatch, tmp_path):
    run, _ = _answering({"clips": [_answer(sha256="d" * 64)]})
    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable, match="where a{64} was asked"):
        TorchcodecVideoDecoder(auto_provision=False).decode([_clip(tmp_path)], SPEC, tmp_path)


def test_an_answer_for_fewer_clips_is_unavailable(monkeypatch, tmp_path):
    run, _ = _answering({"clips": []})
    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable, match="for 0 of 1 clips"):
        TorchcodecVideoDecoder(auto_provision=False).decode([_clip(tmp_path)], SPEC, tmp_path)


def test_a_timeout_is_unavailable(monkeypatch, tmp_path):
    def run(self, args, timeout=None, **kwargs):
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable, match="did not answer within 5s"):
        TorchcodecVideoDecoder(auto_provision=False, timeout_s=5).decode(
            [_clip(tmp_path)], SPEC, tmp_path
        )


def test_an_environment_that_cannot_be_built_is_unavailable(monkeypatch, tmp_path):
    def provision(self, *args, **kwargs):
        raise RuntimeError("pip could not reach the index")

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    with pytest.raises(VideoCheckUnavailable, match="'video-frames' unavailable: pip could"):
        TorchcodecVideoDecoder().decode([_clip(tmp_path)], SPEC, tmp_path)


# -- the recipe's text, as the script writes it ----------------------------------------------


def _script(monkeypatch) -> dict[str, Any]:
    """The script's functions, compiled from its source, with `num2words` answering the counts
    these tests ask for (the script imports it inside the function, in its environment)."""
    words = {1: "one", 2: "two", 10: "ten"}
    monkeypatch.setitem(
        sys.modules, "num2words", types.SimpleNamespace(num2words=lambda n: words[n])
    )
    namespace: dict[str, Any] = {"__name__": "frames"}
    exec(compile(llm_video.FRAMES_SCRIPT, "frames script", "exec"), namespace)  # noqa: S102
    return namespace


def _metadata(indices: list[int], fps: float, duration: float | None) -> Any:
    return types.SimpleNamespace(
        timestamps=[i / fps for i in indices], duration=duration, frames_indices=indices
    )


@pytest.mark.parametrize(
    ("indices", "fps", "duration", "stamps", "length", "count"),
    [
        # The 10.5 s, 24 fps clip at the processor's defaults: 00:07 is skipped.
        (
            [0, 27, 55, 83, 111, 139, 167, 195, 223, 251],
            24.0,
            10.5,
            [
                "00:00",
                "00:01",
                "00:02",
                "00:03",
                "00:04",
                "00:05",
                "00:06",
                "00:08",
                "00:09",
                "00:10",
            ],
            "0:00:10",
            "ten",
        ),
        ([0], 25.0, 0.4, ["00:00"], "0:00:00", "one"),
        # The length is the clip's, not its last frame's.
        ([0, 24], 24.0, 5.0, ["00:00", "00:01"], "0:00:05", "two"),
        # Past a minute, and a length the metadata does not give: the last timestamp's.
        ([1500, 1525], 25.0, None, ["01:00", "01:01"], "0:01:01", "two"),
    ],
)
def test_the_script_writes_smolvlm2s_own_text_between_the_frames(
    monkeypatch, indices, fps, duration, stamps, length, count
):
    parts = _script(monkeypatch)["smolvlm2_parts"](_metadata(indices, fps, duration))
    assert parts == smolvlm2_parts(stamps, length, count)


def test_the_scripts_recipes_are_the_specs():
    namespace: dict[str, Any] = {"__name__": "frames"}
    exec(compile(llm_video.FRAMES_SCRIPT, "frames script", "exec"), namespace)  # noqa: S102
    assert sorted(namespace["RECIPES"]) == sorted(llm_video.RECIPES)
