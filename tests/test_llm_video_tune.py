"""`tune` on SmolVLM2 rows that carry a video, and the GPTQ step that calibrates on them.

The rows' frames go through the picture path (`tune.build_image_examples`), run here from
`tune.PICTURE_EXAMPLES_SOURCE` as every script runs it, with a tokenizer that renders through
the bundle template and a processor that expands each `<image>` into its soft tokens. The
parent is driven with `test_tune`'s `FakeTrainer`. Nothing is fetched and nothing trains.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import mark_provisioned
from llm_video_fixtures import write_video
from test_int4_gptq_pictures import _expected, _record, _spec_of, _tuned
from test_template_checks import _render
from test_tune import FakeTrainer, check_named

from litetune import envs, int4_gptq, llm_video, tune
from litetune.checks import Outcome
from litetune.llm_images import SMOLVLM2_500M, SMOLVLM2_TEMPLATE, image_record
from litetune.tune import (
    DEFAULT_MAX_SEQ_LENGTH,
    IMAGES_CHECK,
    VIDEO_CHECK,
    VIDEO_RECORD_CHECK,
    TuneRequest,
    run_tune,
)

SPEC = llm_video.SMOLVLM2_500M_VIDEO
SMOL = SPEC.model
IMAGE_ID = 1_000_000
TEMPLATE_IMAGE = SMOLVLM2_500M.script["template_image"]


# -- the script's picture path, on a video ----------------------------------------------------


def _script() -> dict[str, Any]:
    """`PICTURE_EXAMPLES_SOURCE` as the training, GPTQ and int4 tuning scripts run it: after the
    text rows' source, which gives `RunRefused`."""
    scope: dict[str, Any] = {"IGNORE_INDEX": -100, "Path": Path}
    exec(  # noqa: S102
        compile(tune.EXAMPLES_SOURCE + tune.PICTURE_EXAMPLES_SOURCE, "pictures", "exec"), scope
    )
    return scope


class _Tok:
    """A character tokenizer whose chat template is rendered as transformers renders it."""

    def apply_chat_template(self, messages, chat_template, tokenize, add_generation_prompt):
        rendered = _render(chat_template, messages, add_generation_prompt)
        return rendered["text"]

    def convert_tokens_to_ids(self, token):
        assert token == "<image>"
        return IMAGE_ID

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class _Processor:
    """SmolVLM2's processor without splitting, as far as the ids go: each `<image>` becomes
    `per_frame` image tokens (64 for the checkpoint)."""

    def __init__(self, per_frame: int = 64) -> None:
        self.per_frame = per_frame
        self.calls: list[tuple[str, Any]] = []

    def __call__(self, text, images, return_tensors, add_special_tokens):
        self.calls.append((text, images))
        pieces = text.split("<image>")
        ids: list[int] = []
        for index, piece in enumerate(pieces):
            ids += [ord(c) for c in piece]
            if index < len(pieces) - 1:
                ids += [IMAGE_ID] * self.per_frame
        return {"input_ids": np.array([ids]), "pixel_values": "pixels"}


def _images(video: bool = True) -> dict[str, Any]:
    """The `images` spec `tune` gives the script for SmolVLM2 (`TuneRequest.picture_spec`)."""
    return {
        "vision_tokens": SMOLVLM2_500M.vision_tokens,
        **SMOLVLM2_500M.script,
        **({"video": llm_video.script_spec(SPEC)} if video else {}),
    }


def _video_rows(split: Path, frames: int = 3, n: int = 1) -> list[dict[str, Any]]:
    path, sha = write_video(split, count=frames)
    relative = path.relative_to(split).as_posix()
    return [
        {
            "prompt": "what moves first",
            "completion": "the cube",
            "video": relative,
            "video_sha256": sha,
            "source_line": i + 1,
        }
        for i in range(n)
    ]


def _build(split: Path, rows, processor=None, images=None, max_seq_length=8192, script=None):
    script = script or _script()
    processor = processor or _Processor()
    built = script["build_image_examples"](
        _Tok(),
        processor,
        rows,
        split,
        max_seq_length,
        SMOLVLM2_TEMPLATE,
        SMOLVLM2_500M.vision_tokens,
        _images() if images is None else images,
    )
    return script, processor, built


@pytest.mark.parametrize("frames", [1, 3, 10])
def test_a_video_trains_as_its_frames_each_a_picture_of_64_soft_tokens(tmp_path, frames):
    rows = _video_rows(tmp_path, frames)
    _, processor, (examples, supervised, total, terminator, soft) = _build(tmp_path, rows)
    ((text, images),) = processor.calls
    # The turn is `video_turn`'s: the manifest's text, a frame's image part each, the prompt.
    assert text.count("<image>") == frames and TEMPLATE_IMAGE not in text
    assert text.startswith("<|im_start|>User: You are provided the following series of N frames")
    assert text.index("Frame from 00:00:<image>") < text.index("what moves first")
    # One turn given all its frames, each resized as a picture.
    (given,) = images
    assert len(given) == frames and all(p.size == (512, 512) for p in given)
    assert soft == [frames * 64]
    ((ids, labels, inputs),) = examples
    assert ids.count(IMAGE_ID) == frames * 64
    # Only the answer, after the template's space, and the terminator are supervised.
    answered = [i for i, label in zip(ids, labels, strict=True) if label != -100]
    assert "".join(map(chr, answered)) == " the cube<end_of_utterance>\n"
    assert supervised == len(answered) and total == len(ids)
    assert inputs == {"pixel_values": "pixels"}
    assert "".join(map(chr, terminator["ids"])) == "<end_of_utterance>\n"


@pytest.mark.parametrize("per_frame", [63, 65])
def test_frames_that_are_not_64_soft_tokens_each_are_refused(tmp_path, per_frame):
    rows = _video_rows(tmp_path, 3)
    script = _script()
    with pytest.raises(script["RunRefused"], match=r"became \d+ image tokens, where its 3 frames"):
        script["build_image_examples"](
            _Tok(),
            _Processor(per_frame),
            rows,
            tmp_path,
            8192,
            SMOLVLM2_TEMPLATE,
            64,
            _images(),
        )


def test_the_image_part_must_be_written_once_for_each_frame():
    script = _script()
    processor_text = script["processor_text"]
    three = "a" + TEMPLATE_IMAGE * 3 + "b"
    assert processor_text(three, SMOLVLM2_500M.script, 3) == "a" + "<image>" * 3 + "b"
    for text, pictures in ((three, 2), (three, 4), (three, 1), (TEMPLATE_IMAGE, 3)):
        with pytest.raises(script["RunRefused"], match=f"where {pictures} picture"):
            processor_text(text, SMOLVLM2_500M.script, pictures)
    # One picture, as it always was.
    assert processor_text(TEMPLATE_IMAGE, SMOLVLM2_500M.script) == "<image>"


def test_a_video_row_under_a_spec_that_trains_no_video_is_refused(tmp_path):
    rows = _video_rows(tmp_path, 2)
    script = _script()
    with pytest.raises(script["RunRefused"], match="trains no video"):
        _build(tmp_path, rows, images=_images(video=False), script=script)


def test_a_frame_changed_after_prepare_is_refused_naming_the_row(tmp_path):
    rows = _video_rows(tmp_path, 2)
    frame = next((tmp_path / "video" / "frames").iterdir())
    frame.write_bytes(frame.read_bytes() + b"x")
    script = _script()
    with pytest.raises(script["RunRefused"], match="source line 1: the video manifest .* frame"):
        _build(tmp_path, rows, script=script)


@pytest.mark.parametrize(
    ("field", "value", "said"),
    [
        ("model", "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "spec's is .*SmolVLM2-2.2B"),
        ("revision", "0" * 40, "spec's is .*0000"),
        ("sampling", {"fps": 2, "num_frames": 64}, "the spec samples with \\{'fps': 2"),
    ],
)
def test_the_training_script_holds_a_manifest_to_the_specs_checkpoint_and_sampling(
    tmp_path, field, value, said
):
    # The spec the script is given (`llm_video.script_spec`) names another checkpoint, revision
    # or sampling than the manifest `prepare` wrote: its frames are not the spec model's.
    rows = _video_rows(tmp_path, 2)
    images = _images()
    images["video"] = {**images["video"], field: value}
    script = _script()
    with pytest.raises(script["RunRefused"], match=f"source line 1: the video manifest .*{said}"):
        _build(tmp_path, rows, images=images, script=script)


def test_a_row_longer_than_max_seq_length_with_its_frames_is_refused(tmp_path):
    rows = _video_rows(tmp_path, 3)
    _, _, (examples, _, _, _, _) = _build(tmp_path, rows)
    length = len(examples[0][0])
    _build(tmp_path, rows, max_seq_length=length)
    script = _script()
    with pytest.raises(script["RunRefused"], match="with its video of 3 frames, over max_seq"):
        script["build_image_examples"](
            _Tok(), _Processor(), rows, tmp_path, length - 1, SMOLVLM2_TEMPLATE, 64, _images()
        )


def test_every_script_that_renders_pictures_reads_a_video_as_prepare_wrote_it():
    assert tune.PICTURE_EXAMPLES_SOURCE.startswith(llm_video.VIDEO_TURN_SOURCE)
    assert tune.PICTURE_EXAMPLES_SOURCE in tune._TRAIN_SCRIPT
    assert tune.PICTURE_EXAMPLES_SOURCE in int4_gptq.gptq_script()
    from litetune import int4_tune

    assert tune.PICTURE_EXAMPLES_SOURCE in int4_tune.tune_script()


# -- the parent -------------------------------------------------------------------------------


@pytest.fixture
def trainer(monkeypatch, tmp_path) -> FakeTrainer:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeTrainer()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _video_split(tmp_path: Path, frames: int = 3) -> Path:
    split = tmp_path / "split"
    rows = _video_rows(split, frames, n=8)
    (split / "train.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return split / "train.jsonl"


def _picture_split(tmp_path: Path) -> Path:
    split = tmp_path / "split"
    (split / "images").mkdir(parents=True)
    lines = []
    for i in range(8):
        data = f"picture {i}".encode()
        sha = hashlib.sha256(data).hexdigest()
        (split / "images" / f"{sha}.jpg").write_bytes(data)
        row = {"prompt": "which", "completion": "healthy", "image": f"images/{sha}.jpg"}
        lines.append(json.dumps(row | {"image_sha256": sha, "source_line": i + 1}))
    (split / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return split / "train.jsonl"


def _request(tmp_path: Path, data: Path, model: str = SMOL, **kwargs: Any) -> TuneRequest:
    return TuneRequest(
        model=model, data=data, output_dir=tmp_path / "tuned", method="lora", **kwargs
    )


def _video_record(**changed: Any) -> dict[str, Any]:
    return {**llm_video.script_spec(SPEC), "frames": {"min": 3, "max": 3, "rows": 8}, **changed}


def test_a_video_split_trains_its_frames_as_pictures_up_to_the_specs_cache(trainer, tmp_path):
    trainer.metrics_extra = {"video": _video_record()}
    result = run_tune(_request(tmp_path, _video_split(tmp_path)))
    seen = check_named(result, VIDEO_CHECK)
    assert seen.outcome is Outcome.PASSED, seen.detail
    assert seen.observed["videos"] == 1 and seen.observed["frames"] == {"min": 3, "max": 3}
    assert result.request.env is envs.TRAIN_VISION
    assert result.request.trains_pictures and result.request.trains_video
    (config,) = trainer.configs
    assert config["images"]["video"] == llm_video.script_spec(SPEC)
    assert config["images"]["template_image"] == TEMPLATE_IMAGE
    # No --max-seq-length: the video spec's cache, which `prepare` held every row to.
    assert config["max_seq_length"] == SPEC.cache_length == 8192
    report = result.as_dict()["request"]
    assert report["max_seq_length"] == 8192 and report["max_seq_length_declared"] is None
    assert report["max_seq_length_source"] == "the video spec's cache_length"
    assert check_named(result, VIDEO_RECORD_CHECK).outcome is Outcome.PASSED


def test_a_declared_max_seq_length_applies_to_a_video_split(trainer, tmp_path):
    result = run_tune(_request(tmp_path, _video_split(tmp_path), max_seq_length=2048))
    (config,) = trainer.configs
    assert config["max_seq_length"] == 2048
    assert result.as_dict()["request"]["max_seq_length_source"] == "declared"


def test_a_picture_split_keeps_the_default_max_seq_length(trainer, tmp_path):
    result = run_tune(_request(tmp_path, _picture_split(tmp_path)))
    assert check_named(result, IMAGES_CHECK).outcome is Outcome.PASSED
    assert not result.request.trains_video
    (config,) = trainer.configs
    assert config["max_seq_length"] == DEFAULT_MAX_SEQ_LENGTH == 1024
    assert "video" not in config["images"]
    assert VIDEO_RECORD_CHECK not in {c.name for c in result.checks.checks}


def test_a_video_split_is_refused_for_a_model_without_a_video_spec(trainer, tmp_path):
    result = run_tune(_request(tmp_path, _video_split(tmp_path), model="google/gemma-4-E2B-it"))
    refused = check_named(result, VIDEO_CHECK)
    assert refused.outcome is Outcome.FAILED
    assert "8 row(s) carry a 'video'" in refused.detail and SMOL in refused.detail
    assert trainer.configs == []


def test_a_video_split_for_qwen_3_5_is_refused_with_the_tables_reason(trainer, tmp_path):
    result = run_tune(_request(tmp_path, _video_split(tmp_path), model="Qwen/Qwen3.5-0.8B"))
    refused = check_named(result, VIDEO_CHECK)
    assert refused.outcome is Outcome.FAILED
    assert llm_video.VIDEO_NOT_BUILT["qwen-3.5"] in refused.detail
    assert trainer.configs == []


def test_a_frame_changed_since_prepare_is_refused_before_the_environment(trainer, tmp_path):
    data = _video_split(tmp_path)
    frame = next((data.parent / "video" / "frames").iterdir())
    frame.write_bytes(b"changed")
    result = run_tune(_request(tmp_path, data))
    refused = check_named(result, VIDEO_CHECK)
    assert refused.outcome is Outcome.FAILED and "changed after prepare" in refused.detail
    assert trainer.configs == []


def test_a_video_split_is_refused_for_a_full_fine_tune(trainer, tmp_path):
    request = TuneRequest(
        model=SMOL, data=_video_split(tmp_path), output_dir=tmp_path / "tuned", method="full"
    )
    refused = check_named(run_tune(request), VIDEO_CHECK)
    assert refused.outcome is Outcome.FAILED
    assert "carry a video, and --method full" in refused.detail


@pytest.mark.parametrize(
    ("video", "said"),
    [
        (None, "wrote no video record"),
        (_video_record(max_frames=32), "'video.max_frames' is 32"),
        (_video_record(recipe="smolvlm2-video/0"), "'video.recipe'"),
        (_video_record(cache_length=4096), "'video.cache_length' is 4096"),
        (_video_record(frames={"min": 0, "max": 3, "rows": 8}), "'video.frames'"),
        (_video_record(frames={"min": 3, "max": 65, "rows": 8}), "'video.frames'"),
    ],
)
def test_a_video_record_the_spec_does_not_give_fails_the_run(trainer, tmp_path, video, said):
    trainer.metrics_extra = {} if video is None else {"video": video}
    result = run_tune(_request(tmp_path, _video_split(tmp_path)))
    recorded = check_named(result, VIDEO_RECORD_CHECK)
    assert recorded.outcome is Outcome.FAILED and said in recorded.detail
    assert result.outcome is not Outcome.PASSED


# -- the record, read back --------------------------------------------------------------------


def _checkpoint(tmp_path: Path, video: Any = "spec", images: bool = True) -> Path:
    model, _ = _tuned(tmp_path, SMOL, records=False)
    sidecar = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    if not images:
        del sidecar["images"]
    if video is not None:
        sidecar["video"] = _video_record() if video == "spec" else video
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return model


def test_a_video_checkpoint_is_read_as_smolvlm2s_pictures_and_video(tmp_path):
    model = _checkpoint(tmp_path)
    assert llm_video.video_record(model) == _video_record()
    assert image_record(model) == _record(SMOLVLM2_500M)
    assert int4_gptq.checkpoint_pictures(str(model)) == {
        **_expected(SMOLVLM2_500M),
        "video": llm_video.script_spec(SPEC),
    }


def test_a_picture_checkpoint_has_no_video_record(tmp_path):
    model = _checkpoint(tmp_path, video=None)
    assert llm_video.video_record(model) is None
    assert "video" not in int4_gptq.checkpoint_pictures(str(model))


@pytest.mark.parametrize(
    ("video", "images", "said"),
    [
        ("spec", False, "has no picture record"),
        (_video_record(order="text,video"), True, "'video.order'"),
        (_video_record(sampling={"fps": 2, "num_frames": 64}), True, "'video.sampling'"),
        (_video_record(frame_tokens=True), True, "'video.frame_tokens'"),
        ("not an object", True, "not an object"),
    ],
)
def test_a_video_record_that_is_not_the_specs_is_refused(tmp_path, video, images, said):
    model = _checkpoint(tmp_path, video=video, images=images)
    with pytest.raises(llm_video.VideoRecordError, match=said):
        llm_video.video_record(model)
    if images:
        with pytest.raises(int4_gptq.PictureRecordError, match=said):
            int4_gptq.checkpoint_pictures(str(model))


def test_a_video_record_of_a_model_without_a_video_spec_is_refused(tmp_path):
    model, _ = _tuned(tmp_path, "LiquidAI/LFM2.5-VL-450M", records=False)
    sidecar = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    sidecar["video"] = _video_record()
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(llm_video.VideoRecordError, match="not HuggingFaceTB"):
        llm_video.video_record(model)


# -- GPTQ on the rows ---------------------------------------------------------------------------


def _calibration(tmp_path: Path, video: bool) -> int4_gptq.CalibrationSource:
    folder = tmp_path / "rows"
    rows = _video_rows(folder, 2, n=2) if video else None
    if rows is None:
        (folder / "images").mkdir(parents=True)
        (folder / "images" / "a.png").write_bytes(b"picture")
        sha = hashlib.sha256(b"picture").hexdigest()
        rows = [{"prompt": "p", "completion": "c", "image": "images/a.png", "image_sha256": sha}]
    data = folder / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return int4_gptq.calibration_source("unused", data)


def test_gptq_calibrates_a_video_checkpoint_on_its_video_rows(tmp_path):
    model = _checkpoint(tmp_path)
    assert int4_gptq.picture_rows_problem(str(model), _calibration(tmp_path, True)) is None
    spec = _spec_of(tmp_path, model, _calibration(tmp_path / "again", True).path)
    assert spec["images"]["video"] == llm_video.script_spec(SPEC)


def test_gptq_refuses_video_rows_for_a_checkpoint_trained_on_pictures(tmp_path):
    model = _checkpoint(tmp_path, video=None)
    said = int4_gptq.picture_rows_problem(str(model), _calibration(tmp_path, True))
    assert said is not None and "carry videos" in said
    assert int4_gptq.picture_rows_problem(str(model), _calibration(tmp_path / "p", False)) is None


def test_gptq_refuses_picture_rows_for_a_checkpoint_trained_on_video(tmp_path):
    model = _checkpoint(tmp_path)
    said = int4_gptq.picture_rows_problem(str(model), _calibration(tmp_path, False))
    assert said is not None and "trained on rows with a video" in said


def test_the_gptq_script_counts_video_rows_as_rows_with_pictures(tmp_path):
    scope: dict[str, Any] = {}
    start = int4_gptq.gptq_script().index("def has_pictures(")
    end = int4_gptq.gptq_script().index("\ndef ", start + 1)
    exec(int4_gptq.gptq_script()[start:end], scope)  # noqa: S102
    has_pictures = scope["has_pictures"]
    rows = [{"video": "video/x.json"}]
    assert has_pictures({"images": _images()}, rows)
    assert not has_pictures({"images": _images(video=False)}, rows)
    assert has_pictures({"images": _images(video=False)}, [{"image": "images/a.png"}])


# -- verify, until it gives a row's frames ------------------------------------------------------


def test_verify_reads_a_video_split_as_tune_trained_it(tmp_path):
    # The split `tune` trains on is the split `verify` measures: each row's video, read for a
    # model with a video spec (`test_llm_video_verify`).
    from litetune.evaluate import load_split

    data = _video_split(tmp_path)
    assert llm_video.split_media_for(SMOL) == llm_video.VIDEO_MEDIA
    split = load_split(data, media=llm_video.split_media_for(SMOL))
    assert split.videos is not None and len(split.videos) == split.n


def test_a_qwen_3_5_checkpoint_is_refused_with_the_tables_reason_through_its_record(
    trainer, tmp_path
):
    # A checkpoint directory is named by its record (`models.identify` reads the sidecar).
    model = tmp_path / "ckpt"
    model.mkdir()
    (model / "litetune.json").write_text(
        json.dumps({"base_model": "Qwen/Qwen3.5-0.8B"}), encoding="utf-8"
    )
    result = run_tune(_request(tmp_path, _video_split(tmp_path), model=str(model)))
    refused = check_named(result, VIDEO_CHECK)
    assert refused.outcome is Outcome.FAILED
    assert llm_video.VIDEO_NOT_BUILT["qwen-3.5"] in refused.detail
    assert trainer.configs == []


def _record_of_frames(**frames: object) -> dict[str, object]:
    """The `video` record tune writes for SmolVLM2, its frames changed by `frames`."""
    return {
        **llm_video.script_spec(llm_video.SMOLVLM2_500M_VIDEO),
        "frames": {"min": 1, "max": 64, "rows": 1, **frames},
    }


def test_a_record_of_one_to_max_frames_over_one_row_is_taken():
    assert llm_video.record_problem(_record_of_frames(), llm_video.SMOLVLM2_500M_VIDEO) is None


@pytest.mark.parametrize(
    "frames",
    [
        {"min": 0},
        {"max": 65},
        {"min": 5, "max": 4},
        {"rows": 0},
        {"min": True},
        {"max": 64.0},
        {"rows": -1},
    ],
    ids=["no-frame", "past-max", "min-past-max", "no-row", "bool", "float", "negative"],
)
def test_a_record_of_frames_out_of_bounds_is_refused(frames):
    problem = llm_video.record_problem(_record_of_frames(**frames), llm_video.SMOLVLM2_500M_VIDEO)
    assert problem is not None and problem.startswith("'video.frames' is "), problem


def test_a_record_without_frames_is_refused():
    record = _record_of_frames()
    del record["frames"]
    problem = llm_video.record_problem(record, llm_video.SMOLVLM2_500M_VIDEO)
    assert "gives the min, max and rows of the run" in str(problem)
