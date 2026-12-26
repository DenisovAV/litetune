"""`prepare --base-model google/gemma-4-E2B-it` on rows that carry an audio clip.

The clips are real WAV files (`llm_audio_fixtures.write_wav`), read in-process
by `llm_audio.read_clip`; no environment is provisioned for them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from llm_audio_fixtures import write_float_wav, write_wav
from test_embedding_prepare_images import _fake_image, _records, _rows_file

from litetune.checks import Outcome
from litetune.llm_audio import AUDIO_MODEL, CLIP_TOKENS, FAMILY_MEDIA, audio_rows_in
from litetune.llm_images import split_media
from litetune.prepare import (
    AUDIO_NOT_READ,
    LENGTH_CHECK,
    LLM_AUDIO_LENGTHS,
    LLM_AUDIO_READ,
    LLM_AUDIO_ROWS_FOR,
    SEQUENCE_OVERHEAD_TOKENS,
    PrepareError,
    PrepareRequest,
    llm_audio_read,
    prepare,
)

LABELS = ("yes", "no", "up")
QUESTION = "Which one of these words is spoken in the audio clip: yes, no, up?"


def _rows(tmp_path: Path, per_label: int = 12, samples: int = 16_000) -> list[dict[str, Any]]:
    rows = []
    for k, label in enumerate(LABELS):
        for i in range(per_label):
            name = f"clips/{label}-{i}.wav"
            write_wav(tmp_path / name, samples=samples, seed=k * 100 + i)
            rows.append({"prompt": QUESTION, "completion": label, "audio": name})
    return rows


def _request(tmp_path: Path, rows: list[dict[str, Any]] | None = None, **kwargs: Any):
    params: dict[str, Any] = {
        "data": _rows_file(tmp_path, rows if rows is not None else _rows(tmp_path)),
        "output_dir": tmp_path / "split",
        "context_length": 4096,
        "base_model": AUDIO_MODEL,
    }
    params.update(kwargs)
    return PrepareRequest(**params)


class _Counter:
    """One token per text."""

    def __init__(self) -> None:
        self.calls = 0

    def describe(self) -> dict[str, str]:
        return {"counter": "fake"}

    def count(self, texts: list[str]) -> list[int]:
        self.calls += 1
        return [1 for _ in texts]


def test_rows_with_clips_keep_prompt_completion_and_the_copied_clip(tmp_path):
    result = prepare(_request(tmp_path))
    assert result.outcome is not Outcome.FAILED
    split = tmp_path / "split"
    records = [*_records(split / "train.jsonl"), *_records(split / "heldout.jsonl")]
    assert len(records) == 36
    given = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in (tmp_path / "clips").iterdir()}
    for record in records:
        assert set(record) == {
            "prompt",
            "audio",
            "audio_sha256",
            "completion",
            "target",
            "source_line",
        }
        assert record["prompt"] == QUESTION
        assert record["target"] is None
        assert record["audio"] == f"audio/{record['audio_sha256']}.wav"
        # Byte for byte the file the row named, found by its digest.
        assert (split / record["audio"]).read_bytes() == given[record["audio_sha256"]].read_bytes()
        assert given[record["audio_sha256"]].name.startswith(record["completion"] + "-")
    # The split's own reader finds every clip and its digest, as clips.
    found = split_media(split / "train.jsonl", media=FAMILY_MEDIA)
    assert found is not None and len(found) == result.train.n
    assert {ref.kind for ref in found} == {"audio"}
    assert not (split / "images").exists()
    report = json.loads((split / "prepare.json").read_text())
    assert report["modality"] == "audio"
    assert report["images"] is None
    assert report["audio"]["rows"] == 36
    assert report["audio"]["files"] == 36
    assert report["audio"]["seconds"] == {"min": 1.0, "max": 1.0}
    assert report["audio"]["path"] == str(split / "audio")
    assert LLM_AUDIO_READ in result.limitations


def test_clip_lengths_are_reported_from_the_shortest_to_the_longest(tmp_path):
    rows = _rows(tmp_path)
    write_wav(tmp_path / "clips" / "short.wav", samples=4_000, seed=900)
    write_wav(tmp_path / "clips" / "long.wav", samples=130_560, seed=901)
    rows[0]["audio"], rows[1]["audio"] = "clips/short.wav", "clips/long.wav"
    result = prepare(_request(tmp_path, rows))
    assert result.audio is not None
    assert result.audio.as_dict()["seconds"] == {"min": 0.25, "max": 8.16}


def test_one_clip_under_several_rows_is_one_file_and_one_side_of_the_split(tmp_path):
    rows = []
    for c in range(12):
        write_wav(tmp_path / "clips" / f"c{c}.wav", seed=c)
        rows += [{"prompt": f"question {q}", "completion": "a", "audio": f"clips/c{c}.wav"}
                 for q in range(4)]  # fmt: skip
    result = prepare(_request(tmp_path, rows, heldout_size=8))
    split = tmp_path / "split"
    train = {r["audio_sha256"] for r in _records(split / "train.jsonl")}
    held = {r["audio_sha256"] for r in _records(split / "heldout.jsonl")}
    assert train and held and not (train & held)
    assert result.heldout is not None and result.heldout.n % 4 == 0
    assert len(list((split / "audio").iterdir())) == 12
    assert result.audio is not None and (result.audio.rows, result.audio.files) == (48, 12)


def test_rows_of_one_group_stay_on_one_side_whatever_their_clips(tmp_path):
    # A speaker says several words: every clip is different, and the group
    # (the speaker) keeps them together.
    rows = []
    for speaker in range(10):
        for word in range(4):
            name = f"clips/s{speaker}-w{word}.wav"
            write_wav(tmp_path / name, seed=speaker * 10 + word)
            rows.append(
                {"prompt": QUESTION, "completion": "a", "audio": name, "group": f"spk{speaker}"}
            )
    result = prepare(_request(tmp_path, rows, heldout_size=8))
    split = tmp_path / "split"
    train = {r["group"] for r in _records(split / "train.jsonl")}
    held = {r["group"] for r in _records(split / "heldout.jsonl")}
    assert train and held and not (train & held)
    assert result.groups_used


def test_an_ungrouped_clip_is_placed_by_its_bytes_in_every_rows_file(tmp_path):
    # Two rows files that ask other questions about the same clips, each with a
    # supplied group, so each group is placed by its key: a clip's key is its
    # digest, not its row's text, and it lands on the same side in both.
    for c in range(20):
        write_wav(tmp_path / "clips" / f"c{c}.wav", seed=c)
    write_wav(tmp_path / "clips" / "grouped.wav", seed=500)
    sides = []
    for name in ("first", "second"):
        rows: list[dict[str, Any]] = [
            {"prompt": f"{name} question {c}", "completion": "a", "audio": f"clips/c{c}.wav"}
            for c in range(20)
        ]
        rows.append({"prompt": name, "completion": "a", "audio": "clips/grouped.wav", "group": "g"})
        out = tmp_path / name
        data = _rows_file(tmp_path, rows, f"{name}.jsonl")
        prepare(_request(tmp_path, rows, output_dir=out, data=data))
        sides.append({r["audio_sha256"] for r in _records(out / "heldout.jsonl")})
    assert sides[0] and sides[0] == sides[1]


def test_a_clamped_grouped_split_says_it_was_kept_by_clip(tmp_path):
    rows = []
    for c in range(12):
        write_wav(tmp_path / "clips" / f"c{c}.wav", seed=c)
        rows += [{"prompt": f"question {q}", "completion": "a", "audio": f"clips/c{c}.wav"}
                 for q in range(4)]  # fmt: skip
    result = prepare(_request(tmp_path, rows, heldout_size=100))
    sizes = [t for t in result.limitations if "held out" in t]
    assert len(sizes) == 1
    assert "giving the same audio clip are kept in one split" in sizes[0]


def test_a_file_mixing_rows_with_and_without_clips_is_refused(tmp_path):
    rows = _rows(tmp_path)
    rows[5] = {"prompt": QUESTION, "completion": "yes"}
    with pytest.raises(PrepareError, match=r":6: this row gives no audio clip, and line 1 does"):
        prepare(_request(tmp_path, rows))


def test_a_null_audio_is_a_text_row(tmp_path):
    rows = [{"prompt": f"q{i}", "completion": "a", "audio": None} for i in range(40)]
    result = prepare(_request(tmp_path, rows))
    assert result.audio is None
    assert result.outcome is not Outcome.FAILED
    assert json.loads((tmp_path / "split" / "prepare.json").read_text())["modality"] == "text"


@pytest.mark.parametrize(
    ("value", "said"),
    [
        (["clips/yes-0.wav", "clips/yes-1.wav"], r":3: 'audio' gives 2 clips"),
        (7, r":3: 'audio' must be the path of a WAV file"),
        ("", r":3: 'audio' must be the path of a WAV file"),
        ("   ", r":3: 'audio' must be the path of a WAV file"),
        ("clips/nowhere.wav", r":3: the audio 'clips/nowhere.wav' does not exist"),
    ],
)
def test_an_audio_that_is_not_one_file_is_refused(tmp_path, value, said):
    rows = _rows(tmp_path)
    rows[2]["audio"] = value
    with pytest.raises(PrepareError, match=said):
        prepare(_request(tmp_path, rows))


def test_an_audio_that_is_a_directory_is_refused(tmp_path):
    rows = _rows(tmp_path)
    (tmp_path / "clips" / "folder.wav").mkdir()
    rows[1]["audio"] = "clips/folder.wav"
    with pytest.raises(
        PrepareError, match=r":2: the audio 'clips/folder.wav' is not a regular file"
    ):
        prepare(_request(tmp_path, rows))


@pytest.mark.parametrize(
    ("write", "said"),
    [
        (lambda p: write_wav(p, channels=2), r"it is 2 channel\(s\) of 16-bit PCM at 16000 Hz"),
        (lambda p: write_wav(p, rate=44_100), r"it is 1 channel\(s\) of 16-bit PCM at 44100 Hz"),
        (lambda p: write_wav(p, width=1), r"it is 1 channel\(s\) of 8-bit PCM"),
        (write_float_wav, r"it is not a PCM WAV file"),
        (lambda p: p.write_bytes(b"not audio at all"), r"it is not a PCM WAV file"),
        (lambda p: write_wav(p, samples=130_561), r"it is 8.16 s long, over the 8.16 s"),
        (lambda p: write_wav(p, samples=100), r"it holds 100 samples, too few"),
    ],
)
def test_a_clip_read_clip_refuses_is_refused_naming_the_row_and_the_file(tmp_path, write, said):
    rows = _rows(tmp_path)
    bad = tmp_path / "clips" / "bad.wav"
    write(bad)
    rows[4]["audio"] = "clips/bad.wav"
    with pytest.raises(
        PrepareError, match=r":5: .*bad\.wav is not a clip litetune trains: " + said
    ):
        prepare(_request(tmp_path, rows))


def test_a_row_with_both_a_picture_and_a_clip_is_refused(tmp_path):
    rows = _rows(tmp_path)
    _fake_image(tmp_path / "pics" / "leaf.jpg", fmt="JPEG")
    rows[7]["image"] = "pics/leaf.jpg"
    with pytest.raises(PrepareError, match=r":8: this row gives both a picture and an audio clip"):
        prepare(_request(tmp_path, rows))


@pytest.mark.parametrize(
    ("first", "said"),
    [
        ("audio", r":8: this row gives a picture, and line 1 an audio clip\. A split carries"),
        ("image", r":8: this row gives an audio clip, and line 1 a picture\. A split carries"),
    ],
)
def test_a_file_of_picture_rows_and_clip_rows_is_refused(tmp_path, first, said):
    """Whichever kind comes first, the later row is named with what it gives, as `tune` and
    `verify` name it (`llm_images.media_mix_problem`)."""
    rows = _rows(tmp_path)
    _fake_image(tmp_path / "pics" / "leaf.jpg", fmt="JPEG")
    picture = {"prompt": QUESTION, "completion": "yes", "image": "pics/leaf.jpg"}
    if first == "audio":
        rows[7] = picture
    else:
        rows = [picture] * 7 + rows[7:]
    with pytest.raises(PrepareError, match=said):
        prepare(_request(tmp_path, rows))


def test_a_clip_cut_short_after_its_header_is_refused(tmp_path):
    rows = _rows(tmp_path)
    cut = write_wav(tmp_path / "clips" / "cut.wav", samples=16_000, seed=77)
    cut.write_bytes(cut.read_bytes()[:-2])
    rows[3]["audio"] = "clips/cut.wav"
    with pytest.raises(
        PrepareError, match=r":4: .*cut\.wav is not a clip litetune trains: its header declares"
    ):
        prepare(_request(tmp_path, rows))


def test_a_clip_that_cannot_be_read_is_refused_naming_the_row(tmp_path, monkeypatch):
    from litetune import prepare as prepare_module

    def unreadable(path: Path) -> Any:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(prepare_module, "read_clip", unreadable)
    with pytest.raises(PrepareError, match=r":1: .*yes-0\.wav could not be read: .*denied"):
        prepare(_request(tmp_path))


def test_preparing_again_into_the_same_directory_replaces_the_clips(tmp_path):
    """A second run leaves exactly its own clips, and removes no folder it did not create."""
    prepare(_request(tmp_path))
    split = tmp_path / "split"
    first = sorted(p.name for p in (split / "audio").iterdir())
    staging = split / ".audio-0123456789abcdef"
    staging.mkdir()
    (staging / "half.wav").write_bytes(b"x")
    retired = split / ".audio-old-fedcba9876543210" / "audio"
    retired.mkdir(parents=True)
    (retired / "old.wav").write_bytes(b"x")
    rows = _rows(tmp_path / "again", per_label=12)
    for row in rows:
        row["audio"] = f"again/{row['audio']}"
    rows = rows[:30]
    prepare(_request(tmp_path, rows))
    second = sorted(p.name for p in (split / "audio").iterdir())
    assert second != first and len(second) == 30
    # The manifest, and the two folders this run did not create, left alone.
    hidden = sorted(p.name for p in split.iterdir() if p.name.startswith("."))
    assert hidden == [
        ".audio-0123456789abcdef",
        ".audio-old-fedcba9876543210",
        ".litetune-prepare-run",
    ]
    for row in _records(split / "train.jsonl") + _records(split / "heldout.jsonl"):
        assert (split / row["audio"]).is_file()


def test_a_tool_call_target_with_a_clip_is_refused(tmp_path):
    rows = _rows(tmp_path)
    rows[0]["target"] = {"name": "set_word", "args": {"word": "yes"}}
    with pytest.raises(PrepareError, match=r":1: this row's target is a tool call, and it gives"):
        prepare(_request(tmp_path, rows))


def test_declarations_with_clips_are_refused(tmp_path):
    declarations = tmp_path / "tools.json"
    declarations.write_text("[]", encoding="utf-8")
    with pytest.raises(PrepareError, match=r"give audio clips, and --declarations was given"):
        prepare(_request(tmp_path, declarations=declarations))


def test_labelled_rows_with_clips_are_refused_as_decisions(tmp_path):
    rows = [{k: v for k, v in r.items() if k != "completion"} for r in _rows(tmp_path)]
    for row, label in zip(rows, LABELS * 12, strict=False):
        row["label"] = label
    with pytest.raises(PrepareError, match=r"give audio clips and are read as decisions"):
        prepare(_request(tmp_path, rows))


def test_prerendered_prompts_with_clips_are_refused(tmp_path):
    rows = _rows(tmp_path)
    for row in rows:
        row["prompt"] = "<|turn>user\n" + row["prompt"] + "<turn|>\n<|turn>model\n"
    with pytest.raises(PrepareError, match=r"give audio clips, and their prompts already carry"):
        prepare(_request(tmp_path, rows))


# One id of each family litetune tunes that does not take audio clips: text models, the picture
# models without an audio tower, and the embedding models.
NO_AUDIO = (
    "google/functiongemma-270m-it",
    "google/gemma-3-270m-it",
    "google/gemma-4-31B-it",
    "google/gemma-4-26B-A4B-it",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "ibm-granite/granite-4.1-3b",
    "openbmb/MiniCPM5-1B",
    "LiquidAI/LFM2-700M",
    "LiquidAI/LFM2.5-350M",
    "LiquidAI/LFM2.5-2.6B",
    "LiquidAI/LFM2.5-VL-450M",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "OpenGVLab/InternVL3-1B-hf",
)


@pytest.mark.parametrize("model", NO_AUDIO)
def test_a_model_that_takes_no_audio_refuses_rows_with_a_clip(tmp_path, model):
    # Trained as their text alone, the rows would teach answers to clips the model never hears.
    rows = [{"prompt": f"q{i}", "completion": "a", "audio": "clips/x.wav"} for i in range(40)]
    with pytest.raises(PrepareError, match=r"40 row\(s\) carry an 'audio'") as refused:
        prepare(_request(tmp_path, rows, base_model=model))
    assert model in str(refused.value)
    assert not (tmp_path / "split" / "train.jsonl").exists()


def test_the_refusal_names_the_models_that_take_clips(tmp_path):
    rows = [{"prompt": f"q{i}", "completion": "a", "audio": "clips/x.wav"} for i in range(40)]
    with pytest.raises(PrepareError) as refused:
        prepare(_request(tmp_path, rows, base_model="Qwen/Qwen3-0.6B"))
    assert str(refused.value) == AUDIO_NOT_READ.format(count=40, model="Qwen/Qwen3-0.6B")
    assert LLM_AUDIO_ROWS_FOR in str(refused.value)


def test_no_model_with_clips_is_refused(tmp_path):
    rows = [{"prompt": f"q{i}", "completion": "a", "audio": "clips/x.wav"} for i in range(40)]
    with pytest.raises(PrepareError, match=r"40 row\(s\) carry an 'audio', and no --base-model"):
        prepare(_request(tmp_path, rows, base_model=None))


@pytest.mark.parametrize(
    "model",
    [
        "google/gemma-4-E2B",
        "someone/gemma-4-e2b-it-mirror",
    ],
)
def test_another_id_of_the_audio_family_is_refused_naming_the_one(tmp_path, model):
    with pytest.raises(
        PrepareError, match=r"carry an 'audio'.*pass --base-model google/gemma-4-E2B-it"
    ):
        prepare(_request(tmp_path, base_model=model))


@pytest.mark.parametrize(
    ("model", "named"),
    [
        ("google/gemma-4-E4B", "google/gemma-4-E4B-it"),
        ("someone/gemma-4-e4b-it-mirror", "google/gemma-4-E4B-it"),
    ],
)
def test_another_id_of_a_new_audio_family_is_refused_naming_its_own(tmp_path, model, named):
    with pytest.raises(
        PrepareError,
        match=rf"is of {named}'s family, and the rows carry an 'audio'.*pass --base-model {named}",
    ):
        prepare(_request(tmp_path, base_model=model))


@pytest.mark.parametrize(
    "model",
    [
        "google/gemma-4-E4B-it",
        # Post-trained from Gemma 4 E2B, and a model of its own now: its clips are read.
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
    ],
)
def test_the_other_audio_models_read_their_clips(tmp_path, model):
    result = prepare(_request(tmp_path, base_model=model))
    assert result.outcome is not Outcome.FAILED
    report = json.loads((tmp_path / "split" / "prepare.json").read_text())
    assert report["modality"] == "audio"
    assert report["audio"]["rows"] == 36
    assert llm_audio_read(model) in result.limitations
    assert model in llm_audio_read(model)
    assert LLM_AUDIO_READ not in result.limitations


def test_gemma_4_e2b_keeps_its_audio_limitation():
    assert llm_audio_read(AUDIO_MODEL) == LLM_AUDIO_READ


def test_the_lengths_count_each_clip_at_its_most(tmp_path):
    counter = _Counter()
    result = prepare(_request(tmp_path, tokens=counter, context_length=200))
    # One token of prompt and one of answer, and the clip's 206: over a 200-token window.
    assert result.lengths.total["max"] == 2 + CLIP_TOKENS + SEQUENCE_OVERHEAD_TOKENS
    lengths = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert lengths.outcome is Outcome.FAILED
    assert result.train is None
    assert not (tmp_path / "split" / "audio").exists()
    # Measured once: the length check reports the measurement taken before.
    assert counter.calls == 1


def test_a_split_that_fits_says_tune_counts_the_real_number(tmp_path):
    result = prepare(_request(tmp_path, tokens=_Counter(), context_length=4096))
    assert result.train is not None
    assert result.lengths.total["max"] == 2 + CLIP_TOKENS + SEQUENCE_OVERHEAD_TOKENS
    assert LLM_AUDIO_LENGTHS in result.limitations


def test_without_a_tokenizer_no_length_is_claimed_for_the_clips(tmp_path):
    result = prepare(_request(tmp_path))
    assert LLM_AUDIO_LENGTHS not in result.limitations


def _differ(result) -> list[str]:
    return [t for t in result.limitations if "give a different number of soft tokens" in t]


def test_clips_whose_soft_token_counts_differ_between_the_sides_are_counted(tmp_path):
    rows = _rows(tmp_path)
    # 16160 samples: 100 frames for the reference, 101 for LiteRT-LM, 25 tokens
    # against 26 (`llm_audio.reference_tokens`, `runtime_tokens`). Two rows, one clip.
    write_wav(tmp_path / "clips" / "edge.wav", samples=16_160, seed=999)
    rows[0]["audio"] = rows[1]["audio"] = "clips/edge.wav"
    result = prepare(_request(tmp_path, rows))
    (said,) = _differ(result)
    assert said.startswith("1 of the 35 clips")
    assert "not measured" in said and "does not report" in said
    assert result.audio is not None and result.audio.as_dict()["soft_tokens_differ"] == 1


def test_no_soft_token_difference_is_claimed_where_the_sides_agree(tmp_path):
    result = prepare(_request(tmp_path))
    assert _differ(result) == []
    assert result.audio is not None and result.audio.as_dict()["soft_tokens_differ"] == 0


def test_a_picture_split_for_gemma_4_has_no_audio_in_its_report(tmp_path):
    from test_embedding_prepare_images import FakeImageInspector

    rows = []
    for i in range(36):
        _fake_image(tmp_path / "pics" / f"p{i}.jpg", fmt="JPEG", tag=f"picture {i}")
        rows.append({"prompt": "what", "completion": "a", "image": f"pics/p{i}.jpg"})
    result = prepare(_request(tmp_path, rows, images=FakeImageInspector()))
    report = json.loads((tmp_path / "split" / "prepare.json").read_text())
    assert report["modality"] == "image"
    assert "audio" not in report
    assert result.audio is None


def test_a_text_split_has_no_audio_in_its_report(tmp_path):
    rows = [{"prompt": f"q{i}", "completion": "a"} for i in range(40)]
    prepare(_request(tmp_path, rows, base_model="Qwen/Qwen3-0.6B"))
    report = json.loads((tmp_path / "split" / "prepare.json").read_text())
    assert report["modality"] == "text"
    assert "audio" not in report


def test_an_audio_split_reports_its_clips(tmp_path):
    prepare(_request(tmp_path))
    report = json.loads((tmp_path / "split" / "prepare.json").read_text())
    assert report["modality"] == "audio"
    assert report["audio"]["files"] == 36


@pytest.mark.parametrize("model", ["google/embeddinggemma-2", "BAAI/bge-small-en-v1.5"])
def test_an_embedding_model_refuses_rows_with_a_clip(tmp_path, model):
    from test_embedding_prepare import OPTIONS, _data
    from test_embedding_prepare import _request as embedding_request

    rows = [
        {"prompt": f"message {i} about {option}", "label": option, "audio": "clips/x.wav"}
        for option in OPTIONS
        for i in range(12)
    ]
    request = replace(
        embedding_request(tmp_path, data=_data(tmp_path, rows, "audio.jsonl")), base_model=model
    )
    with pytest.raises(PrepareError, match=r"carry an 'audio'"):
        prepare(request)


def test_a_tokenizer_that_cannot_run_on_audio_rows_is_could_not_check(tmp_path):
    """Codex P1: the audio rows were counted outside the length check's guard."""
    from litetune.prepare import TokenCountUnavailable

    class Down:
        name = "down"
        calls = 0

        def describe(self):
            return {"counter": "down"}

        def count(self, texts):
            Down.calls += 1
            raise TokenCountUnavailable("environment 'train' unavailable: offline")

    result = prepare(_request(tmp_path, tokens=Down()))

    # Asked once: the failure is the one the length check reports.
    assert Down.calls == 1

    check = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "offline" in check.detail


def test_bolt_e2b_audio_rows_were_refused_before_not_trained_as_text():
    # 0.13.2 and earlier refused audio rows for Bolt E2B, so no earlier checkpoint of it was
    # trained on their text; Gemma 4 E4B's rows were left out and trained as text.
    bolt = llm_audio_read("nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16")
    assert bolt.endswith("0.13.2 and earlier refused them")
    assert "trained each row as its text" in llm_audio_read("google/gemma-4-E4B-it")


def test_audio_rows_in_counts_only_rows_that_give_a_clip(tmp_path):
    split = tmp_path / "mixed.jsonl"
    lines = [
        json.dumps({"prompt": "a", "response": "b", "audio": "clip.wav"}),
        json.dumps({"prompt": "a", "response": "b"}),
        json.dumps({"prompt": "a", "response": "b", "audio": None}),
        "not json",
        json.dumps(["audio", "clip.wav"]),
        json.dumps({"prompt": "c", "response": "d", "audio": "other.wav"}),
    ]
    split.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert audio_rows_in(split) == 2


def test_audio_rows_in_ends_a_row_at_a_line_feed_alone(tmp_path):
    # A carriage return is whitespace inside a JSON row, as the split's readers take it.
    split = tmp_path / "cr.jsonl"
    split.write_bytes(b'{"prompt": "what is said?",\r"audio": "a.wav", "completion": "x"}\n')
    assert audio_rows_in(split) == 1


def test_the_lists_of_models_refused_media_cover_every_family_litetune_knows():
    # A family added later is a row of one list or the other, or this fails.
    from test_llm_images_prepare import NO_PICTURES

    from litetune import llm_images, models
    from litetune.llm_audio import AUDIO_SPECS

    # Matched from a config.json alone, it has no Hub id to name.
    every = {rule.family for rule in models.RULES} - {"gemma3-text-unidentified"}

    def families(ids):
        found = {models.identify(model) for model in ids}
        assert None not in found
        return {rules.family for rules in found}

    audio = {spec.family for spec in AUDIO_SPECS}
    assert families(NO_AUDIO) | audio == every and not families(NO_AUDIO) & audio
    pictures = {spec.family for spec in llm_images.PICTURE_SPECS}
    assert families(NO_PICTURES) | pictures == every and not families(NO_PICTURES) & pictures
