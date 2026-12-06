"""`llm_audio` and the split reader the picture and audio paths share."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from litetune.llm_images import ImageRowError, split_images, split_media


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _split(
    tmp_path: Path,
    kinds: list[str],
    override: dict[int, dict[str, Any]] | None = None,
) -> Path:
    """A split whose row i carries the media `kinds[i]`: "image", "audio", "both" or "text"."""
    lines = []
    for i, kind in enumerate(kinds):
        row: dict[str, Any] = {"prompt": "q", "completion": "a"}
        for key, folder, ext in (("image", "images", "jpg"), ("audio", "audio", "wav")):
            if kind not in (key, "both"):
                continue
            data = f"{key} {i}".encode()
            (tmp_path / folder).mkdir(parents=True, exist_ok=True)
            name = f"{_sha(data)}.{ext}"
            (tmp_path / folder / name).write_bytes(data)
            row[key] = f"{folder}/{name}"
            row[f"{key}_sha256"] = _sha(data)
        row.update((override or {}).get(i, {}))
        lines.append(json.dumps(row))
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_an_audio_split_gives_each_rows_clip_in_order(tmp_path):
    found = split_media(_split(tmp_path, ["audio", "audio", "audio"]))
    assert found is not None
    assert [ref.kind for ref in found] == ["audio"] * 3
    assert [ref.sha256 for ref in found] == [_sha(f"audio {i}".encode()) for i in range(3)]
    assert found[0].as_dict() == {"audio": found[0].relative, "audio_sha256": found[0].sha256}


def test_a_picture_split_reads_as_before(tmp_path):
    found = split_media(_split(tmp_path, ["image", "image"]))
    assert found is not None and [ref.kind for ref in found] == ["image", "image"]
    assert found[0].as_dict() == {"image": found[0].relative, "image_sha256": found[0].sha256}
    assert split_images(tmp_path / "train.jsonl") == found


def test_a_text_split_has_no_media(tmp_path):
    assert split_media(_split(tmp_path, ["text", "text"])) is None


def test_the_picture_reader_refuses_an_audio_split_rather_than_reading_it_as_text(tmp_path):
    """Before audio rows, `split_images` gave `None` for them: a text split to its callers."""
    with pytest.raises(ImageRowError, match="audio clip"):
        split_images(_split(tmp_path, ["audio", "audio"]))


def test_a_row_with_a_picture_and_a_clip_is_refused(tmp_path):
    with pytest.raises(ImageRowError, match=r"train.jsonl:2: .*both a picture and an audio clip"):
        split_media(_split(tmp_path, ["audio", "both"]))


@pytest.mark.parametrize(
    ("kinds", "said"),
    [
        (["audio", "text"], r"train.jsonl:2: this row gives no audio clip, and line 1 does"),
        (["text", "audio"], r"train.jsonl:1: this row gives no audio clip, and line 2 does"),
        (["image", "audio"], r"train.jsonl:2: this row gives an audio clip, and line 1 a picture"),
        (["audio", "image"], r"train.jsonl:2: this row gives a picture, and line 1 an audio clip"),
    ],
)
def test_a_split_mixing_kinds_of_rows_is_refused_naming_the_row(tmp_path, kinds, said):
    with pytest.raises(ImageRowError, match=said):
        split_media(_split(tmp_path, kinds))


def test_a_clip_that_changed_after_prepare_is_refused(tmp_path):
    path = _split(tmp_path, ["audio", "audio"])
    ref = split_media(path)[1]  # type: ignore[index]
    ref.file.write_bytes(b"changed")
    with pytest.raises(ImageRowError, match=r"train.jsonl:2: the audio .* hashes to"):
        split_media(path)


@pytest.mark.parametrize(
    ("override", "said"),
    [
        ({"audio": "../outside.wav"}, "not inside the split's directory"),
        ({"audio": "audio/missing.wav"}, "does not exist"),
        ({"audio_sha256": "nope"}, "'audio_sha256' is 'nope', not a sha256"),
        ({"audio": 3}, "'audio' must be the audio clip's path in the split"),
    ],
)
def test_a_clip_row_prepare_did_not_write_is_refused(tmp_path, override, said):
    (tmp_path / "outside.wav").write_bytes(b"x")
    with pytest.raises(ImageRowError, match=said):
        split_media(_split(tmp_path, ["audio"], {0: override}))


def test_a_limit_reads_only_the_first_rows(tmp_path):
    """As `evaluate.load_split` reads them: a mix past the limit is not seen."""
    found = split_media(_split(tmp_path, ["audio", "audio", "text"]), limit=2)
    assert found is not None and len(found) == 2
