"""`llm_audio` and the split reader the picture and audio paths share."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from llm_audio_fixtures import attention_ok, write_audio_checkpoint, write_float_wav, write_wav
from llm_image_fixtures import pin_template

from litetune import llm_audio
from litetune.llm_images import PROCESSOR_FILES, ImageRowError, split_images, split_media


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
    found = split_media(path)
    assert found is not None
    ref = found[1]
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


# -- the clips `prepare` accepts ----------------------------------------------------------


def test_a_16khz_mono_16bit_clip_is_read(tmp_path):
    facts = llm_audio.read_clip(write_wav(tmp_path / "a.wav", samples=12_345))
    assert facts.error is None
    assert (facts.channels, facts.sample_width, facts.sample_rate, facts.samples) == (
        1,
        2,
        16_000,
        12_345,
    )


def test_a_clip_of_exactly_one_encoder_window_is_read(tmp_path):
    assert llm_audio.read_clip(write_wav(tmp_path / "a.wav", samples=130_560)).error is None


@pytest.mark.parametrize(
    ("shape", "said"),
    [
        ({"rate": 44_100}, "1 channel(s) of 16-bit PCM at 44100 Hz"),
        ({"channels": 2}, "2 channel(s) of 16-bit PCM at 16000 Hz"),
        ({"width": 1}, "1 channel(s) of 8-bit PCM"),
        ({"width": 3}, "1 channel(s) of 24-bit PCM"),
        ({"samples": 0}, "holds 0 samples, too few"),
        ({"samples": 160}, "holds 160 samples, too few"),
        ({"samples": 130_561}, "8.16 s long, over the 8.16 s the bundle's audio encoder"),
    ],
)
def test_a_clip_both_sides_would_not_read_as_the_same_samples_is_refused(tmp_path, shape, said):
    facts = llm_audio.read_clip(write_wav(tmp_path / "a.wav", **shape))
    assert facts.error is not None and said in facts.error


def test_a_float_wav_and_a_file_that_is_no_wav_are_refused(tmp_path):
    float_wav = llm_audio.read_clip(write_float_wav(tmp_path / "f.wav"))
    assert float_wav.error is not None and "not a PCM WAV file" in float_wav.error
    (tmp_path / "x.mp3").write_bytes(b"ID3\x03\x00" + b"\x00" * 64)
    mp3 = llm_audio.read_clip(tmp_path / "x.mp3")
    assert mp3.error is not None and "not a PCM WAV file" in mp3.error


@pytest.mark.parametrize(
    ("samples", "reference", "runtime"),
    # The research note's examples: one second, the 16160-sample clip on which the two
    # front ends differ by one frame and one token, and one whole encoder window.
    [(16_000, 25, 25), (16_160, 25, 26), (130_560, 204, 204), (160, 0, 1), (161, 1, 1)],
)
def test_the_two_sides_soft_token_counts(samples, reference, runtime):
    assert llm_audio.reference_tokens(samples) == reference
    assert llm_audio.runtime_tokens(samples) == runtime


# -- the record `tune` writes --------------------------------------------------------------


def test_an_audio_checkpoint_record_is_read(tmp_path, monkeypatch):
    pin_template(monkeypatch)
    model = write_audio_checkpoint(tmp_path / "m")
    record = llm_audio.audio_record(model)
    assert record is not None and record["attention"]["mask_dtype_after"] == "torch.bool"


def test_a_text_checkpoint_has_no_audio_record(tmp_path):
    (tmp_path / "litetune.json").write_text(json.dumps({"base_model": "x"}), encoding="utf-8")
    assert llm_audio.audio_record(tmp_path) is None


@pytest.mark.parametrize(
    ("record", "said"),
    [
        ({"attention": None}, "'audio.attention' is None"),
        (
            {"attention": {**attention_ok(), "mask_dtype_after": "torch.float32"}},
            "with a bool attention mask",
        ),
        ({"attention": {**attention_ok(), "padding": None}}, "'audio.attention.padding'"),
        (
            {"attention": {**attention_ok(), "padding": {"padding_drift": 0.03}}},
            "unmoved by padding",
        ),
        (
            {"attention": {**attention_ok(), "padding": {"padding_drift": True}}},
            "unmoved by padding",
        ),
        ({"frozen": {"checked": 0}}, "'audio.frozen'"),
        ({"template_sha256": "0" * 64}, "'audio.template_sha256'"),
        ({"processor_sha256": {}}, "'audio.processor_sha256'"),
        (
            {"processor_sha256": dict.fromkeys(PROCESSOR_FILES, "nope")},
            "not a sha256",
        ),
    ],
)
def test_an_audio_record_tune_did_not_write_is_refused(tmp_path, monkeypatch, record, said):
    pin_template(monkeypatch)
    model = write_audio_checkpoint(tmp_path / "m", **record)
    with pytest.raises(llm_audio.AudioRowError, match=re.escape(said)):
        llm_audio.audio_record(model)


def test_a_checkpoint_recording_pictures_and_audio_is_refused(tmp_path, monkeypatch):
    pin_template(monkeypatch)
    model = write_audio_checkpoint(tmp_path / "m")
    sidecar = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    sidecar["images"] = {"vision_tokens": 280}
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(llm_audio.AudioRowError, match="both pictures and audio"):
        llm_audio.audio_record(model)


# -- the audio attention guard, as the scripts run it ---------------------------------------


def _guard() -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(llm_audio.AUDIO_ATTENTION_SOURCE, namespace)
    return namespace


def test_the_scripts_tolerance_is_the_module_s():
    assert _guard()["AUDIO_PADDING_TOLERANCE"] == llm_audio.AUDIO_PADDING_TOLERANCE


def _tiny_model(implementation: str) -> Any:
    """A random Gemma 4 audio tower, small enough for a test, inside a model-shaped object."""
    torch = pytest.importorskip("torch")
    gemma4 = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
    Gemma4AudioConfig = pytest.importorskip("transformers").Gemma4AudioConfig

    torch.manual_seed(0)
    config = Gemma4AudioConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        output_proj_dims=32,
        use_clipped_linears=False,
    )
    config._attn_implementation = implementation
    tower = gemma4.Gemma4AudioModel(config).eval().to(torch.bfloat16)
    return SimpleNamespace(
        model=SimpleNamespace(audio_tower=tower),
        config=SimpleNamespace(
            audio_config=config, text_config=SimpleNamespace(_attn_implementation="eager")
        ),
    )


def _clip(torch: Any) -> tuple[Any, Any]:
    torch.manual_seed(1)
    return torch.randn(1, 100, 128), torch.ones(1, 100, dtype=torch.bool)


def test_an_eager_audio_tower_is_refused_and_the_fixed_one_passes():
    """With transformers that has Gemma 4 and torch >= 2.6; skipped where they are not installed.

    Under "eager" transformers 5.16.1 gives the audio attention an additive float mask,
    which it inverts; `fix_audio_attention` makes it bool, and only then does the padding
    check pass, the tower cast back to the dtype it was in.
    """
    model = _tiny_model("eager")
    torch = pytest.importorskip("torch")

    guard = _guard()
    features, mask = _clip(torch)
    with pytest.raises(ValueError, match="not a bool one"):
        guard["check_audio_padding"](model, features, mask, torch)
    seen = guard["fix_audio_attention"](model, torch)
    assert seen == {
        "mask_dtype_before": "torch.float32",
        "mask_dtype_after": "torch.bool",
        "text_attention": "eager",
    }
    checked = guard["check_audio_padding"](model, features, mask, torch)
    assert checked["mask_dtype"] == "torch.bool"
    assert checked["padding_drift"] <= llm_audio.AUDIO_PADDING_TOLERANCE
    assert next(model.model.audio_tower.parameters()).dtype == torch.bfloat16


def test_the_padding_check_alone_catches_an_inverted_mask():
    """A tower handed the inverted mask is refused by its output, whatever the mask's dtype."""
    model = _tiny_model("eager")
    torch = pytest.importorskip("torch")

    source = llm_audio.AUDIO_ATTENTION_SOURCE.replace(
        "if received is None or received.dtype != torch.bool:", "if False:"
    ).replace("if bool(received.all()) or not bool(received.any()):", "if False:")
    namespace: dict[str, Any] = {}
    exec(source, namespace)
    features, mask = _clip(torch)
    with pytest.raises(ValueError, match="lets the padding in"):
        namespace["check_audio_padding"](model, features, mask, torch)
