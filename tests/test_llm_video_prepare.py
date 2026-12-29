"""`prepare --base-model HuggingFaceTB/SmolVLM2-500M-Video-Instruct` on rows that carry a video.

The clips are bytes no one decodes: `FakeVideoDecoder` (`llm_video_fixtures`) writes their frames
and manifests as `llm_video.FRAMES_SCRIPT` does, and the split is read back with the reader every
later stage uses (`llm_video.read_manifest`, `llm_images.split_media`).
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import pytest
from llm_video_fixtures import FakeVideoDecoder, avi, box, clip_id, ebml, mkv, mp4
from test_embedding_prepare_images import _fake_image, _records, _rows_file

from litetune import envs, llm_video
from litetune.checks import Outcome
from litetune.llm_images import split_media
from litetune.llm_video import (
    VIDEO_NOT_BUILT,
    VideoCheckUnavailable,
    read_manifest,
)
from litetune.prepare import (
    LENGTH_CHECK,
    SEQUENCE_OVERHEAD_TOKENS,
    VIDEO_LENGTH,
    PrepareError,
    PrepareRequest,
    prepare,
)

SPEC = llm_video.SMOLVLM2_500M_VIDEO
MODEL = SPEC.model
QUESTIONS = ("What colour is the cube?", "How many spheres are there?", "Is the cylinder moving?")
CLIPS = 8


def _clip(tmp_path: Path, name: str, data: bytes | None = None) -> str:
    path = tmp_path / "clips" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if data is not None else mp4(f"clip {name}".encode()))
    return f"clips/{name}"


def _rows(tmp_path: Path, clips: int = CLIPS) -> list[dict[str, Any]]:
    rows = []
    for c in range(clips):
        video = _clip(tmp_path, f"scene-{c}.mp4")
        for q, question in enumerate(QUESTIONS):
            rows.append({"prompt": question, "completion": f"a{c}{q}", "video": video})
    return rows


def _request(tmp_path: Path, rows: list[dict[str, Any]] | None = None, **kwargs: Any):
    params: dict[str, Any] = {
        "data": _rows_file(tmp_path, rows if rows is not None else _rows(tmp_path)),
        "output_dir": tmp_path / "split",
        "context_length": SPEC.cache_length,
        "base_model": MODEL,
        "videos": FakeVideoDecoder(),
    }
    params.update(kwargs)
    return PrepareRequest(**params)


def _split(tmp_path: Path) -> list[dict[str, Any]]:
    split = tmp_path / "split"
    return [*_records(split / "train.jsonl"), *_records(split / "heldout.jsonl")]


# -- the split ---------------------------------------------------------------------------------


def test_rows_with_a_video_keep_prompt_completion_and_the_manifest_of_their_frames(tmp_path):
    decoder = FakeVideoDecoder()
    result = prepare(_request(tmp_path, videos=decoder))
    assert result.outcome is not Outcome.FAILED
    split = tmp_path / "split"
    records = _split(tmp_path)
    assert len(records) == CLIPS * len(QUESTIONS)
    for record in records:
        assert record["prompt"] in QUESTIONS
        assert set(record) == {
            "prompt",
            "video",
            "video_sha256",
            "completion",
            "target",
            "source_line",
        }
        assert record["video"] == f"video/{record['video_sha256']}.json"
        data = (split / record["video"]).read_bytes()
        # The row names the manifest's bytes, and the manifest each frame's: the JSONL's
        # content digest covers the frames through it.
        assert hashlib.sha256(data).hexdigest() == record["video_sha256"]
        manifest = read_manifest(split / record["video"], record["video_sha256"], SPEC)
        assert len(manifest["frame_paths"]) == 3
        for frame, path in zip(manifest["frames"], manifest["frame_paths"], strict=True):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == frame["sha256"]
            assert Path(path).parent == split / "video" / "frames"
    # The split's own reader, as tune and verify read it.
    found = split_media(split / "train.jsonl", media=llm_video.split_media_for(MODEL))
    assert found is not None and {ref.kind for ref in found} == {"video"}
    report = json.loads((split / "prepare.json").read_text())
    assert report["modality"] == "video"
    assert report["video"]["clips"] == CLIPS
    assert report["video"]["frames"] == 3 * CLIPS
    assert report["video"]["rows"] == CLIPS * len(QUESTIONS)
    assert report["video"]["seconds"] == {"min": 3.0, "max": 3.0, "total": 3.0 * CLIPS}
    on_disk = sorted((split / "video").rglob("*.*"))
    assert report["video"]["bytes"] == sum(p.stat().st_size for p in on_disk)
    assert report["video"]["recipe"] == "smolvlm2-video/1"
    # One call, the clips once each, each with every question its rows ask.
    assert len(decoder.calls) == 1
    assert [len(c.turns) for c in decoder.calls[0]] == [len(QUESTIONS)] * CLIPS


def test_a_frame_changed_after_prepare_is_refused_by_the_reader_every_stage_uses(tmp_path):
    prepare(_request(tmp_path))
    split = tmp_path / "split"
    record = _split(tmp_path)[0]
    manifest = json.loads((split / record["video"]).read_text())
    frame = split / "video" / manifest["frames"][1]["image"]
    frame.write_bytes(frame.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="names frame 1 as .* which hashes to"):
        read_manifest(split / record["video"], record["video_sha256"], SPEC)


def test_the_rows_of_one_video_stay_on_one_side(tmp_path):
    prepare(_request(tmp_path))
    split = tmp_path / "split"
    train = {r["video_sha256"] for r in _records(split / "train.jsonl")}
    held = {r["video_sha256"] for r in _records(split / "heldout.jsonl")}
    assert train and held and not train & held


def test_one_clip_under_two_paths_is_decoded_once_and_written_once(tmp_path):
    rows = _rows(tmp_path)
    same = (tmp_path / "clips" / "scene-0.mp4").read_bytes()
    rows.append(
        {"prompt": "Again?", "completion": "yes", "video": _clip(tmp_path, "copy.mp4", same)}
    )
    decoder = FakeVideoDecoder()
    prepare(_request(tmp_path, rows, videos=decoder))
    assert len(decoder.calls[0]) == CLIPS
    [first] = [c for c in decoder.calls[0] if c.sha256 == hashlib.sha256(same).hexdigest()]
    assert ("Again?", "yes") in first.turns
    # Named by the first row that gives it, for a batch of clips that does not answer.
    assert first.where.endswith(".jsonl:1")
    assert all(c.where for c in decoder.calls[0])
    assert len(list((tmp_path / "split" / "video").glob("*.json"))) == CLIPS


def test_a_frame_two_clips_share_is_one_file(tmp_path):
    prepare(_request(tmp_path, videos=FakeVideoDecoder(shared=True)))
    split = tmp_path / "split"
    assert len(list((split / "video" / "frames").glob("*.png"))) == 3
    assert len(list((split / "video").glob("*.json"))) == CLIPS
    report = json.loads((split / "prepare.json").read_text())
    assert report["video"]["frames"] == 3


def test_the_lengths_are_the_processors_count_without_a_tokenizer(tmp_path):
    result = prepare(_request(tmp_path))
    check = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert check.outcome is Outcome.PASSED
    assert result.lengths.as_dict()["measures"] == VIDEO_LENGTH
    assert result.lengths.as_dict()["total_tokens"]["max"] == 300 + 3 + SEQUENCE_OVERHEAD_TOKENS


def test_a_row_over_the_context_length_fails_the_length_check(tmp_path):
    result = prepare(_request(tmp_path, context_length=300))
    check = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert check.outcome is Outcome.FAILED
    assert not (tmp_path / "split" / "train.jsonl").exists()


def test_prepare_runs_again_into_the_folder_it_wrote(tmp_path):
    prepare(_request(tmp_path))
    rows = _rows(tmp_path, clips=CLIPS - 1)
    result = prepare(_request(tmp_path, rows))
    assert result.outcome is not Outcome.FAILED
    # The clip no row names any more is gone with its frames.
    assert len(list((tmp_path / "split" / "video").glob("*.json"))) == CLIPS - 1
    assert len(list((tmp_path / "split" / "video" / "frames").glob("*.png"))) == 3 * (CLIPS - 1)


def test_the_clips_are_decoded_in_video_frames_by_default(tmp_path, monkeypatch):
    seen: list[envs.StageEnv] = []

    def decode(self, clips, spec, out_dir):
        seen.append(self.env)
        return FakeVideoDecoder().decode(clips, spec, out_dir)

    monkeypatch.setattr(llm_video.TorchcodecVideoDecoder, "decode", decode)
    prepare(_request(tmp_path, videos=None))
    assert seen == [envs.VIDEO_FRAMES]


# -- the budget --------------------------------------------------------------------------------


def _budget_rows(tmp_path: Path, answer: str) -> list[dict[str, Any]]:
    rows = _rows(tmp_path)
    rows[4]["completion"] = answer
    return rows


def test_a_row_exactly_at_the_cache_is_accepted(tmp_path):
    user = 300
    room = SPEC.cache_length - user - SEQUENCE_OVERHEAD_TOKENS
    result = prepare(_request(tmp_path, _budget_rows(tmp_path, "x" * room)))
    assert result.outcome is not Outcome.FAILED
    assert result.lengths.as_dict()["total_tokens"]["max"] == SPEC.cache_length


def test_a_row_one_token_over_the_cache_is_refused_with_its_frames_and_tokens(tmp_path):
    user = 300
    room = SPEC.cache_length - user - SEQUENCE_OVERHEAD_TOKENS
    with pytest.raises(PrepareError) as refused:
        prepare(_request(tmp_path, _budget_rows(tmp_path, "x" * (room + 1))))
    said = str(refused.value)
    assert ":5: this row is 8193 tokens with its video, over the 8192 tokens" in said
    assert "its 3 frames and their text with the prompt are 300 tokens" in said
    assert f"the answer {room + 1}" in said
    assert "more row" not in said


def test_every_row_over_the_cache_is_counted(tmp_path):
    rows = _rows(tmp_path)
    for row in rows[2:5]:
        row["completion"] = "x" * SPEC.cache_length
    with pytest.raises(PrepareError, match=r":3: this row is .*2 more row\(s\) are over it too"):
        prepare(_request(tmp_path, rows))


# -- refusals ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda rows: rows[3].pop("video"), r":4: this row gives no video, and line 1 does"),
        (
            lambda rows: rows[3].update(video=["clips/scene-0.mp4", "clips/scene-1.mp4"]),
            r":4: 'video' gives 2 clips. .*not trained SmolVLM2 on several videos",
        ),
        (lambda rows: rows[3].update(video=7), r":4: 'video' must be the path of a video file"),
        (lambda rows: rows[3].update(video=" "), r":4: 'video' must be the path of a video file"),
        (lambda rows: rows[3].update(video="clips/gone.mp4"), r":4: the video 'clips/gone.mp4'"),
        (lambda rows: rows[3].update(video="clips"), r":4: the video 'clips' is not a regular"),
        (
            lambda rows: rows[3].update(target={"name": "set", "args": {}}),
            r":4: this row's target is a tool call, and it gives a video",
        ),
    ],
)
def test_a_row_that_cannot_be_trained_is_refused_by_its_line(tmp_path, change, said):
    rows = _rows(tmp_path)
    change(rows)
    decoder = FakeVideoDecoder()
    with pytest.raises(PrepareError, match=said):
        prepare(_request(tmp_path, rows, videos=decoder))
    # Before anything is decoded.
    assert decoder.calls == []


def test_a_row_giving_a_picture_and_a_video_is_refused(tmp_path):
    rows = _rows(tmp_path)
    _fake_image(tmp_path / "pics" / "a.png")
    rows[2]["image"] = "pics/a.png"
    with pytest.raises(PrepareError, match=r":3: this row gives a picture and a video"):
        prepare(_request(tmp_path, rows))


def test_a_file_mixing_rows_with_a_picture_and_rows_with_a_video_is_refused(tmp_path):
    rows = _rows(tmp_path)
    _fake_image(tmp_path / "pics" / "a.png")
    rows[2].pop("video")
    rows[2]["image"] = "pics/a.png"
    with pytest.raises(PrepareError, match=r":3: this row gives a picture, and line 1 a video"):
        prepare(_request(tmp_path, rows))


def test_rows_with_a_video_read_as_decisions_are_refused(tmp_path):
    rows = [{"prompt": r["prompt"], "label": "yes", "video": r["video"]} for r in _rows(tmp_path)]
    with pytest.raises(PrepareError, match=r"give videos and are read as decisions"):
        prepare(_request(tmp_path, rows))


def test_rows_with_a_video_and_declarations_are_refused(tmp_path):
    declarations = tmp_path / "tools.json"
    declarations.write_text("[]")
    with pytest.raises(PrepareError, match=r"give videos, and --declarations was given"):
        prepare(_request(tmp_path, declarations=declarations))


def test_prompts_that_carry_turn_markers_are_refused(tmp_path):
    rows = _rows(tmp_path)
    for row in rows:
        row["prompt"] = f"<|im_start|>User: {row['prompt']}<end_of_utterance>\nAssistant:"
    with pytest.raises(PrepareError, match=r"give videos, and their prompts already carry"):
        prepare(_request(tmp_path, rows))


def test_a_model_whose_family_is_not_built_for_video_is_refused_with_why(tmp_path):
    with pytest.raises(PrepareError) as refused:
        prepare(_request(tmp_path, base_model="Qwen/Qwen3.5-0.8B"))
    said = str(refused.value)
    assert said.startswith("24 row(s) carry a 'video', and litetune does not train Qwen/Qwen3.5")
    assert VIDEO_NOT_BUILT["qwen-3.5"] in said


def test_a_model_litetune_reads_no_video_for_is_refused(tmp_path):
    with pytest.raises(PrepareError, match=r"^24 row\(s\) carry a 'video', and LiquidAI/LFM2.5"):
        prepare(_request(tmp_path, base_model="LiquidAI/LFM2.5-VL-450M"))


def test_a_video_row_for_the_embedding_model_is_refused_as_not_read(tmp_path):
    with pytest.raises(
        PrepareError, match=r"^24 row\(s\) carry a 'video', and google/embeddinggemma"
    ):
        prepare(_request(tmp_path, base_model="google/embeddinggemma-2"))


def test_a_video_row_without_a_model_is_refused(tmp_path):
    with pytest.raises(PrepareError, match=r"^24 row\(s\) carry a 'video', and no --base-model"):
        prepare(_request(tmp_path, base_model=None))


@pytest.mark.parametrize(
    ("decoder", "said"),
    [
        (
            FakeVideoDecoder(errors={"scene-2.mp4": "ValueError: no video stream"}),
            r":7: .*scene-2.mp4 could not be read by .*own processor: ValueError: no video stream",
        ),
        (
            FakeVideoDecoder(unproven=frozenset({"scene-2.mp4"})),
            r":7: .*scene-2.mp4's frames and text do not give the input ids",
        ),
        (
            FakeVideoDecoder(pixels={"scene-2.mp4": 1e-7}),
            r":7: .*scene-2.mp4's frames as pictures give pixel values that differ .* by 1e-07",
        ),
        # NaN compares false with any tolerance, and shapes that differ give no difference.
        (
            FakeVideoDecoder(pixels={"scene-2.mp4": float("nan")}),
            r":7: .*scene-2.mp4's frames as pictures give pixel values that differ .* by nan",
        ),
        (
            FakeVideoDecoder(pixels={"scene-2.mp4": None}),
            r":7: .*scene-2.mp4's frames as pictures give pixel values that differ .* by None",
        ),
        (
            FakeVideoDecoder(uncounted=frozenset({"scene-2.mp4"})),
            r":7: .*scene-2.mp4's turn, counted with the tokenizer alone, does not give the ids",
        ),
    ],
)
def test_a_clip_the_checkpoints_processor_does_not_vouch_for_is_refused(tmp_path, decoder, said):
    with pytest.raises(PrepareError, match=said):
        prepare(_request(tmp_path, videos=decoder))
    assert not (tmp_path / "split" / "train.jsonl").exists()


def test_a_decoder_that_cannot_run_stops_prepare(tmp_path):
    class Broken(FakeVideoDecoder):
        def decode(self, clips, spec, out_dir):
            raise VideoCheckUnavailable("torchcodec found no FFmpeg it can load")

    with pytest.raises(PrepareError, match=r"could not be decoded, so no split was written: "):
        prepare(_request(tmp_path, videos=Broken()))
    assert not (tmp_path / "split" / "video").exists()


# -- what a clip may be --------------------------------------------------------------------------

HEAD = llm_video.CONTAINER_HEAD
SYNTH = Path(__file__).resolve().parent / "fixtures" / "video" / "synth-10.5s.mp4"
# A DASH manifest's text as dash_probe matches it (libavformat/dashdec.c:2759): `<MPD` and a
# DASH profile.
MPD = (
    b'<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" '
    b'profiles="urn:mpeg:dash:profile:isoff-on-demand:2011">'
    b"<BaseURL>https://example.com/</BaseURL></MPD>"
)


def _problem(data: bytes) -> str | None:
    return llm_video.container_problem(data[:HEAD], len(data))


def _ftyp(size: int, brand: bytes = b"isom") -> bytes:
    """An `ftyp` box that says it is `size` bytes long, padded to it with compatible brands."""
    return (
        struct.pack(">I", size)
        + b"ftyp"
        + brand
        + b"\x00\x00\x02\x00"
        + b"isom" * ((size - 16) // 4)
    )


def test_the_check_reads_the_window_ffmpeg_probes():
    # FFmpeg probes up to `format_probesize`, by default PROBE_BUF_MAX = 1 << 20
    # (libavformat/options_table.h:40, internal.h:36).
    assert HEAD == 1 << 20


@pytest.mark.parametrize(
    ("data", "name"),
    [
        (mp4(b"frames"), ".mp4"),
        (mp4(b"frames", brand=b"qt  "), ".mp4"),
        (mp4(b"frames", brand=b"mp42"), ".mp4"),
        (mkv(b"webm"), ".mkv"),
        (mkv(b"matroska"), ".mkv"),
        # A DocType padded with null octets is the same string (RFC 8794, 13).
        (mkv(b"webm\x00\x00"), ".mkv"),
        (avi(), ".avi"),
        # The largest `ftyp` taken, and one given by its 64-bit size.
        (_ftyp(4096) + box(b"mdat", b"x"), ".mp4"),
        (
            struct.pack(">I", 1)
            + b"ftyp"
            + struct.pack(">Q", 24)
            + b"isom\x00\x00\x00\x00"
            + box(b"mdat", b"x"),
            ".mp4",
        ),
        # A box of size 0 runs to the end of the file (ISO/IEC 14496-12, 4.2).
        (mp4()[:24] + b"\x00\x00\x00\x00mdat" + b"frames", ".mp4"),
        # A DASH manifest's text past the window FFmpeg probes is not probed.
        (mp4(b"\x00" * HEAD + MPD), ".mp4"),
    ],
    ids=clip_id,
)
def test_a_well_formed_container_is_taken(data, name):
    assert _problem(data) is None
    assert llm_video._CONTAINER["video_container"](data[:HEAD], len(data))[1] == name


def test_the_synthetic_clip_is_taken():
    data = SYNTH.read_bytes()
    assert _problem(data) is None
    assert llm_video._CONTAINER["video_container"](data[:HEAD], len(data))[1] == ".mp4"


def test_a_clip_larger_than_the_window_is_read_by_its_whole_size():
    # Its `mdat` ends past the window: the check is told the file's size, not the window's.
    data = mp4(b"\x01" * (2 * HEAD))
    assert _problem(data) is None
    assert _problem(data[: HEAD + 100]) is not None


@pytest.mark.parametrize(
    "data",
    [
        b"#EXTM3U\n#EXT-X-VERSION:3\nhttps://example.com/segment0.ts\n",
        b"ffconcat version 1.0\nfile /etc/hosts\n",
        b"v=0\no=- 0 0 IN IP4 127.0.0.1\n",
        b'<?xml version="1.0"?>' + MPD,
        # `ftyp` at offset 4 of a DASH manifest: mov_probe scores a `jp2 ` brand 5 and
        # dash_probe the `<MPD` 100 (mov.c:11566-11571, dashdec.c:2759).
        b"<!--ftypjp2 -->" + MPD,
        # `ftyp` where a box's size belongs, not after it.
        b"ftyp\x00\x00\x00\x18isom",
        b"",
        # The first box: smaller than an `ftyp` can be, larger than FTYP_MAX, longer than the
        # file, of size 0 (to the end of the file), of a 64-bit size cut short, of a length
        # not a whole number of brands.
        struct.pack(">I", 12) + b"ftypisom" + box(b"mdat", b"x"),
        _ftyp(4100) + box(b"mdat", b"x"),
        struct.pack(">I", 64) + mp4()[4:],
        b"\x00\x00\x00\x00ftypisom\x00\x00\x02\x00isomiso2",
        struct.pack(">I", 1) + b"ftyp" + b"\x00\x00\x00",
        struct.pack(">I", 1) + b"ftyp" + struct.pack(">Q", 8) + b"isom" + box(b"mdat", b"x"),
        struct.pack(">I", 26) + b"ftypisom\x00\x00\x02\x00isomiso2is" + box(b"mdat", b"x"),
        # Brands of no video file: JPEG 2000 and JPEG XL images, HEIF and AVIF, a DASH segment.
        mp4(b"frames", brand=b"jp2 "),
        mp4(b"frames", brand=b"jxl "),
        mp4(b"frames", brand=b"heic"),
        mp4(b"frames", brand=b"avif"),
        mp4(b"frames", brand=b"dash"),
        # The box after the `ftyp`: missing, cut short, longer than the file, of an unprintable
        # type, of a size smaller than its header.
        mp4()[:24],
        mp4()[:28],
        mp4()[:24] + struct.pack(">I", 99) + b"mdat",
        mp4()[:24] + struct.pack(">I", 8) + b"md\x00t",
        mp4()[:24] + struct.pack(">I", 4) + b"mdat",
        # EBML: another DocType, none, two, an unknown header size, a header longer than the
        # file, an Element ID not whole, no body after the header.
        mkv(b"matroskb"),
        b"\x1a\x45\xdf\xa3\x84" + b"\x42\x86\x81\x01" + b"\x18\x53\x80\x67\x80",
        mkv(b"webm", body=b""),
        b"\x1a\x45\xdf\xa3\xff" + b"\x42\x82\x84webm" + b"\x18\x53\x80\x67\x80",
        b"\x1a\x45\xdf\xa3\x9f" + b"\x42\x82\x84webm",
        b"\x1a\x45\xdf\xa3\x81\x00" + b"\x18\x53\x80\x67\x80",
        # RIFF: a WAV, an AVI that says it is longer than the file, one too short for its form.
        avi(b"fmt ", form=b"WAVE"),
        avi(form=b"AVIX"),
        b"RIFF" + struct.pack("<I", 99) + b"AVI LIST",
        b"RIFF" + struct.pack("<I", 0) + b"AVI LIST",
    ],
)
def test_a_clip_that_is_not_a_well_formed_container_is_refused(data):
    assert str(_problem(data)).startswith("is not an MP4, MOV, Matroska, WebM or AVI file")


def test_an_ebml_header_of_unknown_size_is_refused():
    # All size bits set means "unknown" (RFC 8794, 6.2); here it would read as 127, the
    # header's length, a Void element (0xEC, 11.3.2) filling it after the DocType.
    def header(void: int) -> bytes:
        return ebml(0x4286, b"\x01") + ebml(0x4282, b"webm") + ebml(0xEC, b"\x00" * void)

    assert len(header(114)) == 127
    body = b"\x18\x53\x80\x67\x80"
    assert _problem(b"\x1a\x45\xdf\xa3\xfe" + header(113) + body) is None
    assert _problem(b"\x1a\x45\xdf\xa3\xff" + header(114) + body) is not None


def test_an_ebml_header_must_end_inside_the_window():
    # A DocType, then a Void element to the header's end 2 MiB in: whole in the file, but not
    # in the bytes FFmpeg probes.
    size = 2 * HEAD
    void = b"\xec" + (0x10000000 | (size - 7 - 5)).to_bytes(4, "big")
    header = b"\x42\x82\x84webm" + void
    data = b"\x1a\x45\xdf\xa3" + (0x10000000 | size).to_bytes(4, "big") + header
    data += b"\x00" * (8 + size - len(data)) + b"\x18\x53\x80\x67\x80"
    assert str(_problem(data)).startswith("is not an MP4")


def test_an_ebml_child_must_end_inside_the_header():
    # The DocType says 8 bytes in a 7-byte header; read on, null octets would end it at `webm`.
    data = b"\x1a\x45\xdf\xa3\x87\x42\x82\x88webm\x00\x00\x00\x00\x18\x53\x80\x67\x80"
    assert str(_problem(data)).startswith("is not an MP4")
    assert _problem(data.replace(b"\x88webm", b"\x84webm")) is None


def test_two_doctypes_are_refused():
    header = ebml(0x4286, b"\x01") + ebml(0x4282, b"webm") + ebml(0x4282, b"webm")
    data = ebml(0x1A45DFA3, header) + b"\x18\x53\x80\x67\x80"
    assert _problem(data) is not None
    single = ebml(0x1A45DFA3, ebml(0x4286, b"\x01") + ebml(0x4282, b"webm"))
    assert _problem(single + b"\x18\x53\x80\x67\x80") is None


@pytest.mark.parametrize(
    ("text", "demuxer"),
    [
        (MPD, "DASH"),
        (MPD.lower(), "DASH"),
        (b"<MPD profiles='urn:3GPP:PSS:profile:DASH1'>", "DASH"),
        (b"#EXTM3U\n#EXT-X-TARGETDURATION:10\n", "HLS"),
        (b"ffconcat version 1.0\nfile a.mp4\n", "concat"),
        (b"<CompositionPlaylist><ContentTitle>a</ContentTitle>", "IMF"),
        (b"\nc=IN IP4 127.0.0.1\n", "SDP"),
        (b"# VobSub index file, v7\n", "VobSub"),
    ],
)
def test_a_container_carrying_a_text_demuxers_probe_is_refused(text, demuxer):
    # In the `mdat` of a well-formed MP4, at its start and at the window's last bytes (after
    # the 24-byte `ftyp` and the `mdat`'s 8-byte header).
    at_end = mp4(b"\x00" * (HEAD - 32 - len(text)) + text)
    assert at_end[:HEAD].endswith(text)
    for data in (mp4(text), at_end):
        problem = str(_problem(data))
        assert problem.startswith("carries "), problem
        assert f"FFmpeg's {demuxer} demuxer" in problem
    for data in (mkv(body=b"\x18\x53\x80\x67\x80" + text), avi(b"LIST" + text)):
        assert f"FFmpeg's {demuxer} demuxer" in str(_problem(data))


def test_mpd_without_a_profile_is_not_what_dash_probes():
    # dash_probe takes `<MPD` only with a DASH profile (dashdec.c:2759); `<mpd` alone is a few
    # bytes any clip's frames may hold.
    assert _problem(mp4(b"<mpd" + b"\x00" * 64)) is None


def test_a_video_that_is_not_a_self_contained_container_is_refused_by_its_line(tmp_path):
    rows = _rows(tmp_path)
    (tmp_path / "clips" / "scene-1.mp4").write_bytes(b"<!--ftypjp2 -->" + MPD)
    decoder = FakeVideoDecoder()
    with pytest.raises(PrepareError, match=r":4: the video .*scene-1.mp4 is not an MP4, MOV"):
        prepare(_request(tmp_path, rows, videos=decoder))
    assert decoder.calls == []


def test_a_video_carrying_a_manifest_in_the_window_is_refused_by_its_line(tmp_path):
    rows = _rows(tmp_path)
    (tmp_path / "clips" / "scene-1.mp4").write_bytes(mp4(b"\x00" * (HEAD - 200) + MPD))
    decoder = FakeVideoDecoder()
    with pytest.raises(
        PrepareError, match=r":4: the video .*scene-1.mp4 carries b'<mpd' .* FFmpeg's DASH"
    ):
        prepare(_request(tmp_path, rows, videos=decoder))
    assert decoder.calls == []


@pytest.mark.parametrize(
    "data",
    [mp4(b"rest"), mp4(b"rest", brand=b"qt  "), mkv(), avi(), mp4(b"\x01" * (2 * HEAD))],
    ids=clip_id,
)
def test_mp4_mov_matroska_and_avi_are_decoded(tmp_path, data):
    rows = _rows(tmp_path)
    (tmp_path / "clips" / "scene-1.mp4").write_bytes(data)
    result = prepare(_request(tmp_path, rows))
    assert result.outcome is not Outcome.FAILED


def test_a_row_with_a_video_and_no_question_is_taken_as_a_picture_row_is(tmp_path):
    # A caption of the clip asks nothing in words: the video is what the row asks about.
    rows = _rows(tmp_path)
    rows[0] = {**rows[0], "prompt": ""}
    prepare(_request(tmp_path, rows=rows))
    assert any(r["prompt"] == "" and "video" in r for r in _split(tmp_path))
