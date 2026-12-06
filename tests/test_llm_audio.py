"""`llm_audio` and the split reader the picture and audio paths share."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import wave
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


def _media(path: Path, limit: int | None = None) -> Any:
    """`split_media` as `tune` and `verify` call it for Gemma 4 E2B: pictures and audio clips."""
    return split_media(path, limit, media=llm_audio.FAMILY_MEDIA)


def test_an_audio_split_gives_each_rows_clip_in_order(tmp_path):
    found = _media(_split(tmp_path, ["audio", "audio", "audio"]))
    assert found is not None
    assert [ref.kind for ref in found] == ["audio"] * 3
    assert [ref.sha256 for ref in found] == [_sha(f"audio {i}".encode()) for i in range(3)]
    assert found[0].as_dict() == {"audio": found[0].relative, "audio_sha256": found[0].sha256}


def test_a_picture_split_reads_as_before(tmp_path):
    found = _media(_split(tmp_path, ["image", "image"]))
    assert found is not None and [ref.kind for ref in found] == ["image", "image"]
    assert found[0].as_dict() == {"image": found[0].relative, "image_sha256": found[0].sha256}
    assert split_images(tmp_path / "train.jsonl") == found
    assert split_media(tmp_path / "train.jsonl") == found


def test_a_text_split_has_no_media(tmp_path):
    assert _media(_split(tmp_path, ["text", "text"])) is None


def test_unless_asked_for_an_audio_column_is_not_read(tmp_path):
    """Every caller but Gemma 4 E2B's reads pictures alone, as before audio rows: a split with
    an `audio` column and no picture is a text split to them, and a picture row's stray
    `audio` is not a second medium."""
    audio = _split(tmp_path / "a", ["audio", "audio"])
    assert split_media(audio) is None
    assert split_images(audio) is None
    found = _media(audio)
    assert found is not None and [ref.kind for ref in found] == ["audio", "audio"]
    both = _split(tmp_path / "b", ["both", "both"])
    pictures = split_media(both)
    assert pictures is not None and [ref.kind for ref in pictures] == ["image", "image"]
    with pytest.raises(ImageRowError, match="both a picture and an audio clip"):
        _media(both)


@pytest.mark.parametrize(
    ("model", "media"),
    [
        ("google/gemma-4-E2B-it", ("image", "audio")),
        ("google/gemma-4-E2B", ("image", "audio")),
        ("google/gemma-3-270m-it", ("image",)),
        (None, ("image",)),
    ],
)
def test_the_family_reads_audio_and_every_other_model_pictures_alone(model, media):
    assert llm_audio.split_media_for(model) == media


def test_a_picture_split_with_a_text_row_is_refused_as_it_always_was(tmp_path):
    """The words `split_images` said before audio rows, for pictures."""
    with pytest.raises(ImageRowError) as caught:
        _media(_split(tmp_path, ["image", "text"]))
    assert str(caught.value) == (
        f"{tmp_path / 'train.jsonl'}:2: this row gives no picture, and line 1 does. A split is "
        "all image rows or all text rows; `prepare` writes one of the two"
    )


def test_a_row_with_a_picture_and_a_clip_is_refused(tmp_path):
    with pytest.raises(ImageRowError, match=r"train.jsonl:2: .*both a picture and an audio clip"):
        _media(_split(tmp_path, ["audio", "both"]))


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
        _media(_split(tmp_path, kinds))


def test_a_clip_that_changed_after_prepare_is_refused(tmp_path):
    path = _split(tmp_path, ["audio", "audio"])
    found = _media(path)
    assert found is not None
    ref = found[1]
    ref.file.write_bytes(b"changed")
    with pytest.raises(ImageRowError, match=r"train.jsonl:2: the audio .* hashes to"):
        _media(path)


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
        _media(_split(tmp_path, ["audio"], {0: override}))


def test_a_limit_reads_only_the_first_rows(tmp_path):
    """As `evaluate.load_split` reads them: a mix past the limit is not seen."""
    found = _media(_split(tmp_path, ["audio", "audio", "text"]), limit=2)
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


@pytest.mark.parametrize("cut", [1, 2, 1_000])
def test_a_wav_cut_short_after_its_header_is_refused(tmp_path, cut):
    """`wave` reads the length the header declares; the samples must all be there, an odd
    byte count included, or the two sides would not read the same clip."""
    path = write_wav(tmp_path / "a.wav", samples=16_000)
    path.write_bytes(path.read_bytes()[:-cut])
    facts = llm_audio.read_clip(path)
    assert facts.error is not None
    assert f"declares 16000 samples, 32000 bytes, and holds {32_000 - cut}" in facts.error


def _clip_source() -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(llm_audio.AUDIO_CLIP_SOURCE, namespace)
    return namespace


def test_the_scripts_read_a_clip_as_its_16bit_samples_over_32768(tmp_path):
    np = pytest.importorskip("numpy")
    path = write_wav(tmp_path / "a.wav", samples=400, seed=3)
    samples = _clip_source()["clip_samples"](str(path), _sha(path.read_bytes()))
    with wave.open(str(path), "rb") as clip:
        raw = np.frombuffer(clip.readframes(400), dtype="<i2")
    assert samples.dtype == np.float32
    assert np.array_equal(samples, raw.astype(np.float32) / 32768.0)


@pytest.mark.parametrize(
    ("shape", "cut"),
    [
        ({"samples": 16_000}, 0),
        ({"samples": 16_000}, 1),
        ({"samples": 16_000}, 2),
        ({"samples": 160}, 0),
        ({"samples": 161}, 0),
        ({"samples": 130_560}, 0),
        ({"samples": 130_561}, 0),
        ({"samples": 130_720}, 0),
        ({"rate": 44_100}, 0),
        ({"channels": 2}, 0),
        ({"width": 1}, 0),
    ],
)
def test_prepare_and_the_scripts_accept_and_refuse_the_same_clips(tmp_path, shape, cut):
    """One rule (`AUDIO_CLIP_SOURCE`): what `prepare` accepts is what `tune` and the reference
    read, and what it refuses they refuse with the same words. 130,720 samples, one hop over
    the encoder's window, still give 204 soft tokens, which `tune`'s count let through."""
    np = pytest.importorskip("numpy")
    assert np is not None
    path = write_wav(tmp_path / "a.wav", **shape)
    if cut:
        path.write_bytes(path.read_bytes()[:-cut])
    facts = llm_audio.read_clip(path)
    read = _clip_source()["clip_samples"]
    if facts.error is None:
        assert len(read(str(path), _sha(path.read_bytes()))) == facts.samples
    else:
        with pytest.raises(ValueError) as caught:
            read(str(path), _sha(path.read_bytes()))
        assert facts.error in str(caught.value)


def test_the_scripts_refuse_a_clip_that_is_not_the_one_the_split_names(tmp_path):
    path = write_wav(tmp_path / "a.wav")
    with pytest.raises(ValueError, match="hashes to .*, not the 0{64} the split names"):
        _clip_source()["clip_samples"](str(path), "0" * 64)


def test_the_scripts_refuse_a_file_that_is_no_pcm_wav(tmp_path):
    path = write_float_wav(tmp_path / "f.wav")
    with pytest.raises(ValueError, match="is not a PCM WAV file"):
        _clip_source()["clip_samples"](str(path), _sha(path.read_bytes()))


def test_the_scripts_turn_is_the_text_and_then_the_clip():
    assert _clip_source()["audio_turn"]("q") == [
        {"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "audio"}]}
    ]
    assert llm_audio.AUDIO_ORDER == "text,audio"


def test_the_runtime_message_is_the_text_and_then_the_clips_bytes(tmp_path):
    path = write_wav(tmp_path / "a.wav", samples=200)
    namespace: dict[str, Any] = {}
    exec(llm_audio.AUDIO_MESSAGE_SOURCE, namespace)
    data = path.read_bytes()
    message = namespace["audio_message"]("q", {"path": str(path), "sha256": _sha(data)})
    assert message == {
        "role": "user",
        "content": [
            {"type": "text", "text": "q"},
            {"type": "audio", "blob": base64.b64encode(data).decode("ascii")},
        ],
    }
    with pytest.raises(ValueError, match="not the one the split names"):
        namespace["audio_message"]("q", {"path": str(path), "sha256": "0" * 64})


@pytest.mark.parametrize(
    ("samples", "reference", "runtime"),
    # The research note's examples: one second, the 16160-sample clip on which the two
    # front ends differ by one frame and one token, and one whole encoder window.
    [(16_000, 25, 25), (16_160, 25, 26), (130_560, 204, 204), (160, 0, 1), (161, 1, 1)],
)
def test_the_two_sides_soft_token_counts(samples, reference, runtime):
    assert llm_audio.reference_tokens(samples) == reference
    assert llm_audio.runtime_tokens(samples) == runtime


def test_the_audio_environment_is_claimed_in_the_cache_listing(tmp_path, monkeypatch):
    from litetune import envs

    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    envs.TRAIN_AUDIO.path.mkdir(parents=True)
    claimed = {entry.path.name: entry.stage for entry in envs.cached_environments()}
    assert claimed[envs.TRAIN_AUDIO.path.name] == "train-audio"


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
        (
            {"attention": {**attention_ok(), "padding": {"padding_drift": -0.001}}},
            "unmoved by padding",
        ),
        (
            {"attention": {**attention_ok(), "padding": {"padding_drift": math.nan}}},
            "unmoved by padding",
        ),
        ({"order": "audio,text"}, "'audio.order' is 'audio,text'"),
        ({"order": None}, "'audio.order' is None"),
        ({"max_audio_tokens": 280}, "'audio.max_audio_tokens' is 280"),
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


def test_a_processor_file_the_checkpoint_does_not_have_is_recorded_as_none(tmp_path, monkeypatch):
    """`tune` records `None` for a processor file the checkpoint lacks (`processor_digests`)."""
    pin_template(monkeypatch)
    digests = {name: None for name in PROCESSOR_FILES}
    model = write_audio_checkpoint(tmp_path / "m", processor_sha256=digests)
    record = llm_audio.audio_record(model)
    assert record is not None and record["processor_sha256"] == digests


@pytest.mark.parametrize(
    ("attention", "said"),
    [
        (None, "'audio_attention' is None"),
        ({**attention_ok(), "mask_dtype_after": None}, "with a bool attention mask"),
        ({**attention_ok(), "padding": {"padding_drift": 0.2}}, "'audio_attention.padding'"),
    ],
)
def test_one_rule_reads_what_the_attention_fix_and_the_padding_check_returned(attention, said):
    """`record_problem` and `verify` read the scripts' report with the same function."""
    assert llm_audio.attention_problem(attention_ok(), "audio_attention") is None
    problem = llm_audio.attention_problem(attention, "audio_attention")
    assert problem is not None and said in problem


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
    ).replace("if not bool(received.any()):", "if False:")
    assert source.count("if False:") == 2
    namespace: dict[str, Any] = {}
    exec(source, namespace)
    features, mask = _clip(torch)
    with pytest.raises(ValueError, match="lets the padding in"):
        namespace["check_audio_padding"](model, features, mask, torch)


def test_a_fix_that_leaves_the_mask_float_is_refused(monkeypatch):
    """Should a transformers build the mask float whatever the config says, the fix stops."""
    model = _tiny_model("eager")
    torch = pytest.importorskip("torch")
    masking_utils = pytest.importorskip("transformers.masking_utils")

    def float_mask(**kwargs: Any) -> Any:
        return torch.zeros(1, 1, 3, 3)

    monkeypatch.setattr(masking_utils, "create_bidirectional_mask", float_mask)
    with pytest.raises(ValueError, match="is torch.float32 after the fix, not torch.bool"):
        _guard()["fix_audio_attention"](model, torch)


def test_the_padding_check_runs_the_tower_in_float32_and_casts_it_back():
    model = _tiny_model("eager")
    torch = pytest.importorskip("torch")
    guard = _guard()
    guard["fix_audio_attention"](model, torch)
    tower = model.model.audio_tower
    seen: list[Any] = []
    tower.register_forward_pre_hook(
        lambda module, args: seen.append(next(module.parameters()).dtype)
    )
    guard["check_audio_padding"](model, *_clip(torch), torch)
    assert seen == [torch.float32, torch.float32]
    assert next(tower.parameters()).dtype == torch.bfloat16


def test_a_clip_whose_mask_allows_nothing_is_refused():
    model = _tiny_model("eager")
    torch = pytest.importorskip("torch")
    guard = _guard()
    guard["fix_audio_attention"](model, torch)
    features, _ = _clip(torch)
    with pytest.raises(ValueError, match="allows no position"):
        guard["check_audio_padding"](model, features, torch.zeros(1, 100, dtype=torch.bool), torch)


def _length_telling_tower(torch: Any) -> Any:
    """A tower that passes a clip's frames through and leaves at a masked frame the number of
    frames it was given: what it puts there is not the clip's, and may be anything."""
    module: Any = torch.nn.Module
    parameter: Any = torch.nn.Parameter

    class Gemma4AudioAttention(module):
        def forward(self, hidden: Any, attention_mask: Any = None) -> Any:
            return hidden

    class Tower(module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = Gemma4AudioAttention()
            self.scale = parameter(torch.ones(()))

        def forward(self, features: Any, mask: Any, return_dict: bool = True) -> Any:
            allowed = mask[:, None, :, None] & mask[:, None, None, :]
            hidden = self.attention(features * self.scale, attention_mask=allowed)
            given = torch.full_like(hidden, float(features.shape[1]))
            hidden = torch.where(mask[..., None], hidden, given)
            return SimpleNamespace(last_hidden_state=hidden, attention_mask=mask)

    return SimpleNamespace(model=SimpleNamespace(audio_tower=Tower()))


def test_the_padding_check_compares_a_clips_own_frames_only():
    """A clip may end in masked frames of its own; what the tower leaves there is not compared."""
    torch = pytest.importorskip("torch")
    model = _length_telling_tower(torch)
    features = torch.randn(1, 10, 4)
    mask = torch.tensor([[True] * 7 + [False] * 3])
    checked = _guard()["check_audio_padding"](model, features, mask, torch)
    assert checked["padding_drift"] == 0.0


@pytest.mark.parametrize("samples", [161, 16_000, 16_160, 130_560])
def test_the_real_feature_extractor_and_processor_count_what_reference_tokens_says(
    tmp_path, samples
):
    """A WAV clip read as the scripts read it, through transformers' own feature extractor
    and the processor's placeholder expansion, and then through the padding check."""
    torch = pytest.importorskip("torch")
    extraction = pytest.importorskip("transformers.models.gemma4.feature_extraction_gemma4")
    processing = pytest.importorskip("transformers.models.gemma4.processing_gemma4")
    path = write_wav(tmp_path / "a.wav", samples=samples, seed=5)
    read = _clip_source()["clip_samples"](str(path), _sha(path.read_bytes()))
    features = extraction.Gemma4AudioFeatureExtractor()([read], return_tensors="pt")
    markers = SimpleNamespace(boa_token="<", audio_token="A", eoa_token=">")
    expanded = processing.Gemma4Processor.replace_audio_token(markers, features, 0)
    assert expanded.count("A") == llm_audio.reference_tokens(samples)

    model = _tiny_model("eager")
    guard = _guard()
    guard["fix_audio_attention"](model, torch)
    checked = guard["check_audio_padding"](
        model, features["input_features"], features["input_features_mask"], torch
    )
    assert checked["padding_drift"] <= llm_audio.AUDIO_PADDING_TOLERANCE
