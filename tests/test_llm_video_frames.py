"""`llm_video.TorchcodecVideoDecoder` and `FRAMES_SCRIPT`, without torch: what the parent
believes of the script's answer, what it refuses, and the recipe's text the script writes.

The script itself runs on a real clip in `test_llm_video_frames_real.py`.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from llm_video_fixtures import clip_id, mp4, smolvlm2_parts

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
    run, _ = _answering({"versions": {}, "clips": [_answer(sha256="d" * 64)]})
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


# -- the script's clip, with stand-ins for torch, torchcodec and the processor -----------------


class _Array:
    """What the script asks of a torch tensor, over numpy."""

    def __init__(self, data: Any) -> None:
        import numpy as np

        self.data = np.asarray(data)
        self.shape = self.data.shape

    def permute(self, *axes: int) -> _Array:
        return _Array(self.data.transpose(axes))

    def contiguous(self) -> _Array:
        return self

    def numpy(self) -> Any:
        return self.data

    def float(self) -> _Array:
        return _Array(self.data.astype("float64"))

    def __sub__(self, other: _Array) -> _Array:
        return _Array(self.data - other.data)

    def abs(self) -> _Array:
        return _Array(abs(self.data))

    def max(self) -> builtins.float:
        return float(self.data.max())

    def __getitem__(self, index: int) -> _Array:
        return _Array(self.data[index])

    def __iter__(self):
        return (_Array(row) for row in self.data)

    def tolist(self) -> list[Any]:
        return self.data.tolist()


class _Decoder:
    # The length torchcodec reports; None for a clip whose container gives none.
    duration: float | None = 2.0

    def __init__(self, source: bytes, **kwargs: Any) -> None:
        self.metadata = types.SimpleNamespace(
            num_frames=4, average_fps=2.0, duration_seconds=self.duration, height=2, width=2
        )

    def get_frames_at(self, indices: list[int]) -> Any:
        import numpy as np

        frames = np.stack([np.full((3, 2, 2), 10 * i, dtype=np.uint8) for i in indices])
        return types.SimpleNamespace(data=_Array(frames))


class _Processor:
    """Records the path its video path is given and what that file holds then. `own_ids` and
    `own_pixels` are what its own video path gives, in place of what it gives the frames as
    pictures; its tokenizer counts a turn's pieces between frames from `first_id`."""

    image_token = "<image>"

    def __init__(
        self,
        own_ids: list[list[int]] | None = None,
        own_pixels: list[list[float]] | None = None,
        first_id: int = 0,
    ) -> None:
        self.video_paths: list[tuple[str, bytes]] = []
        self.video_processor = types.SimpleNamespace(sample_frames=lambda metadata, **kw: [0, 2])
        self.tokenizer = lambda text, **kw: {
            "input_ids": list(range(first_id, first_id + len(text.split("<i>"))))
        }
        self.own_ids = own_ids or [[1, 2, 3]]
        self.own_pixels = own_pixels or [[0.0]]

    def apply_chat_template(self, messages: Any, tokenize: bool = False, **kwargs: Any) -> Any:
        content = messages[0]["content"]
        video = [c for c in content if c["type"] == "video"]
        if video:
            path = video[0]["path"]
            self.video_paths.append((path, Path(path).read_bytes()))
            return {"input_ids": _Array(self.own_ids), "pixel_values": _Array(self.own_pixels)}
        return "".join(c.get("text", "<image>") for c in content)

    def __call__(self, **kwargs: Any) -> Any:
        return {"input_ids": _Array([[1, 2, 3]]), "pixel_values": _Array([[0.0]])}


def _run_clip(
    tmp_path: Path, data: bytes, processor: _Processor | None = None
) -> tuple[dict[str, Any], _Processor, Path]:
    from PIL import Image

    namespace: dict[str, Any] = {"__name__": "frames"}
    exec(compile(llm_video.FRAMES_SCRIPT, "frames script", "exec"), namespace)  # noqa: S102
    source = tmp_path / "rows" / "clip.mp4"
    source.parent.mkdir()
    source.write_bytes(data)
    processor = processor or _Processor()
    out = tmp_path / "video"
    (out / "frames").mkdir(parents=True)
    tools = {
        "torch": types.SimpleNamespace(equal=lambda a, b: a.tolist() == b.tolist()),
        "Image": Image,
        "VideoDecoder": _Decoder,
        "VideoMetadata": lambda **kw: types.SimpleNamespace(**kw, frames_indices=None),
        "processor": processor,
        "parts_of": lambda metadata: [{"text": "a"}, {"frame": 0}, {"frame": 1}, {"text": "b"}],
        "frame_text": "<i>",
        "versions": {},
    }
    spec = {
        **llm_video._script_spec(SPEC),
        "out": str(out),
    }
    job = {"path": str(source), "sha256": hashlib.sha256(data).hexdigest(), "turns": []}
    return namespace["clip"](spec, job, out, tools), processor, source


MP4 = mp4(b"frames")


def test_the_checkpoints_video_path_is_given_a_copy_of_the_hashed_bytes(tmp_path):
    facts, processor, source = _run_clip(tmp_path, MP4)
    assert facts["error"] is None
    [(path, held)] = processor.video_paths
    assert path != str(source)
    assert Path(path).parent == tmp_path / "video"
    assert held == MP4
    # Gone once the clip is done: nothing of it reaches the split.
    assert not Path(path).exists()


def test_the_proof_holds_where_the_checkpoints_own_path_gives_what_the_frames_give(tmp_path):
    facts, _, _ = _run_clip(tmp_path, MP4, _Processor(first_id=1))
    assert facts["error"] is None
    proof = facts["proof"]
    assert proof["input_ids_equal"] is True
    assert proof["pixel_max_abs_diff"] == 0.0
    assert proof["pixel_shapes"] == [[1, 1], [1, 1]]
    assert proof["user_tokens"] == 3
    assert proof["counted_equal"] is True
    assert proof["question"] == llm_video.PROOF_QUESTION


@pytest.mark.parametrize(
    ("processor", "said"),
    [
        (_Processor(own_ids=[[1, 2, 4]], first_id=1), {"input_ids_equal": False}),
        (_Processor(own_ids=[[1, 2, 3, 4]], first_id=1), {"user_tokens": 4}),
        (_Processor(own_pixels=[[0.25]], first_id=1), {"pixel_max_abs_diff": 0.25}),
        (
            _Processor(own_pixels=[[0.0, 0.0]], first_id=1),
            {"pixel_max_abs_diff": None, "pixel_shapes": [[1, 2], [1, 1]]},
        ),
        (_Processor(), {"counted_equal": False}),
    ],
    ids=["ids", "length", "pixels", "shapes", "counted"],
)
def test_the_proof_says_where_the_checkpoints_own_path_differs(tmp_path, processor, said):
    facts, _, _ = _run_clip(tmp_path, MP4, processor)
    # The script reports; prepare's `_refuse_unproven` is what refuses (test_llm_video_prepare).
    assert facts["error"] is None
    assert {key: facts["proof"][key] for key in said} == said


def test_the_script_refuses_a_playlist_before_anything_opens_it(tmp_path):
    playlist = b"#EXTM3U\nhttps://example.com/segment0.ts\n"
    facts, processor, _ = _run_clip(tmp_path, playlist)
    assert facts["error"].startswith("ValueError: is not an MP4, MOV, Matroska, WebM or AVI")
    assert processor.video_paths == []
    assert list((tmp_path / "video").iterdir()) == [tmp_path / "video" / "frames"]


MPD = b'<MPD profiles="urn:mpeg:dash:profile:isoff-live:2011"><BaseURL>/etc/</BaseURL></MPD>'


@pytest.mark.parametrize(
    ("data", "refusal"),
    [
        (b"<!--ftypjp2 -->" + MPD, "ValueError: is not an MP4, MOV, Matroska, WebM or AVI"),
        (
            mp4(b"\x00" * (llm_video.CONTAINER_HEAD - 32 - len(MPD)) + MPD),
            "ValueError: carries b'<mpd' in its first 1048576 bytes, which FFmpeg's DASH",
        ),
    ],
    ids=clip_id,
)
def test_the_script_refuses_what_ffmpeg_could_probe_as_a_manifest(tmp_path, data, refusal):
    facts, processor, _ = _run_clip(tmp_path, data)
    assert facts["error"].startswith(refusal), facts["error"]
    assert processor.video_paths == []


def test_the_script_checks_a_clip_larger_than_the_window_by_its_whole_size(tmp_path):
    data = mp4(b"\x01" * (2 * llm_video.CONTAINER_HEAD))
    facts, processor, _ = _run_clip(tmp_path, data)
    assert facts["error"] is None
    [(path, held)] = processor.video_paths
    assert path.endswith(".mp4") and held == data


SECRET = "https://user:hunter2@example.com/clip.m3u8?token=abc"


def test_a_clips_error_is_redacted():
    facts = facts_from({"sha256": SHA, "error": f"RuntimeError: could not open {SECRET}"}, 1)
    assert "hunter2" not in str(facts.error) and "token=abc" not in str(facts.error)
    assert "example.com" in str(facts.error)


def test_the_scripts_stderr_is_redacted(monkeypatch, tmp_path):
    run, _ = _answering(None, 1, f"OSError: {SECRET}")
    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable) as failed:
        TorchcodecVideoDecoder(auto_provision=False).decode([_clip(tmp_path)], SPEC, tmp_path)
    assert "hunter2" not in str(failed.value) and "example.com" in str(failed.value)


def test_the_no_ffmpeg_message_is_redacted(monkeypatch, tmp_path):
    run, _ = _answering(None, NO_FFMPEG_EXIT, f"torchcodec could not load an FFmpeg: {SECRET}")
    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable) as failed:
        TorchcodecVideoDecoder(auto_provision=False).decode([_clip(tmp_path)], SPEC, tmp_path)
    assert "hunter2" not in str(failed.value)


def test_a_clip_torchcodec_gives_no_length_is_that_clips_error(tmp_path, monkeypatch):
    # SmolVLM2's own sampler multiplies the fps by the length, so its video path cannot sample
    # such a clip: the clip's error, which prepare refuses naming its row, not the whole run's.
    monkeypatch.setattr(_Decoder, "duration", None)
    facts, processor, _ = _run_clip(tmp_path, MP4)
    assert facts["error"].startswith("ValueError: torchcodec reports no length for it")
    assert "video_processing_smolvlm.py:264" in facts["error"]
    assert processor.video_paths == []
    assert facts_from(facts, 0).error == facts["error"]


# -- the clips decoded batch by batch ------------------------------------------------------


def _clips(tmp_path: Path, count: int) -> list[ClipRequest]:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"not decoded here")
    return [
        ClipRequest(source, f"{n:064x}", (("q", "a"),), where=f"train.jsonl:{n + 1}")
        for n in range(count)
    ]


def _batches(versions: Any = None, slow: int | None = None):
    """A run that answers each call for the clips it was given; the `slow`th call times out."""
    seen: list[dict[str, Any]] = []

    def run(self, args, timeout: int | None = 3600, **kwargs):
        config = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        seen.append({"config": config, "timeout": timeout})
        if len(seen) == slow:
            raise subprocess.TimeoutExpired(args, float(timeout or 0))
        given = versions(len(seen)) if callable(versions) else {"torchcodec": "0.17.0"}
        answers = [_answer(sha256=c["sha256"]) for c in config["clips"]]
        Path(config["answer"]).write_text(
            json.dumps({"versions": given, "clips": answers}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(args, 0, "", "")

    return run, seen


def test_the_clips_are_decoded_in_batches_each_with_its_own_time(monkeypatch, tmp_path):
    run, seen = _batches()
    monkeypatch.setattr(envs.StageEnv, "run", run)
    clips = _clips(tmp_path, 2 * llm_video.VIDEO_CHECK_BATCH + 6)
    decoder = TorchcodecVideoDecoder(auto_provision=False)
    found = decoder.decode(clips, SPEC, tmp_path / "video")
    assert [len(s["config"]["clips"]) for s in seen] == [32, 32, 6]
    assert all(s["timeout"] == llm_video.VIDEO_CHECK_TIMEOUT_S for s in seen)
    # In the split's order, one answer per clip, all into the one folder.
    assert [f.sha256 for f in found] == [c.sha256 for c in clips]
    assert {s["config"]["out"] for s in seen} == {str(tmp_path / "video")}
    assert decoder.describe()["versions"] == {"torchcodec": "0.17.0"}


def test_a_batch_that_does_not_answer_in_its_time_names_its_rows(monkeypatch, tmp_path):
    run, seen = _batches(slow=2)
    monkeypatch.setattr(envs.StageEnv, "run", run)
    decoder = TorchcodecVideoDecoder(auto_provision=False, timeout_s=7, batch=10)
    with pytest.raises(VideoCheckUnavailable) as failed:
        decoder.decode(_clips(tmp_path, 25), SPEC, tmp_path / "video")
    said = str(failed.value)
    assert said.startswith("the video check did not answer within 7s for batch 2 of 3, 10 clip")
    assert "rows train.jsonl:11, train.jsonl:12, train.jsonl:13, train.jsonl:14, " in said
    assert said.endswith("train.jsonl:15 and 5 more")
    assert [s["timeout"] for s in seen] == [7, 7]


def test_batches_decoded_by_two_versions_are_not_one_decoding(monkeypatch, tmp_path):
    run, _ = _batches(versions=lambda call: {"torchcodec": f"0.17.{call}"})
    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable, match="batch 2 answered versions"):
        TorchcodecVideoDecoder(auto_provision=False, batch=1).decode(
            _clips(tmp_path, 2), SPEC, tmp_path / "video"
        )


@pytest.mark.parametrize("versions", [None, ["torchcodec"], "0.17.0"])
def test_an_answer_that_does_not_say_what_decoded_it_is_unavailable(
    monkeypatch, tmp_path, versions
):
    payload: dict[str, Any] = {"clips": [_answer()]}
    if versions is not None:
        payload["versions"] = versions
    run, _ = _answering(payload)
    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable, match="answered the versions"):
        TorchcodecVideoDecoder(auto_provision=False).decode([_clip(tmp_path)], SPEC, tmp_path)


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), -1.0])
def test_an_answer_of_a_length_that_is_not_a_finite_time_is_unavailable(
    monkeypatch, tmp_path, seconds
):
    run, _ = _answering({"versions": {}, "clips": [_answer(seconds=seconds)]})
    monkeypatch.setattr(envs.StageEnv, "run", run)
    with pytest.raises(VideoCheckUnavailable, match="answered a length of"):
        TorchcodecVideoDecoder(auto_provision=False).decode([_clip(tmp_path)], SPEC, tmp_path)
