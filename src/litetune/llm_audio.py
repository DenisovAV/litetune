"""Gemma 4 E2B fine-tuned on rows that carry an audio clip: what every stage shares.

A row is `{"prompt": <text>, "completion": <text>, "audio": <path>}`, one user
turn whose content is the text and then the clip -- the order flutter_edge_ai
gives Gemma 4 (`multimodal_order.dart:35-46` at flutter_edge_ai `12769095`,
`imagesTextAudio`: audio after the text, "the order of the Gemma 4 model card")
and the message shape its LiteRT-LM client builds (`user_message.dart:12-29`,
`message.dart:238-245`: `{"type": "text", ...}` then `{"type": "audio", "blob":
base64(bytes)}`, the bytes the caller gave).

It is the picture path (`llm_images`) with an audio clip in place of the
picture, and it shares that path's checkpoint, template, processor files,
frozen tensors and sampler handling:

**`prepare`** accepts one clip per row, a WAV file of `SAMPLE_RATE` Hz,
`CHANNELS` channel, `SAMPLE_WIDTH`-byte PCM and at most `MAX_SAMPLES` samples,
and copies it into the split byte for byte, named by its sha256, under
`AUDIO_DIR`. Nothing else is accepted, because nothing else reaches both sides
as the same samples: LiteRT-LM decodes WAV, MP3 and FLAC with miniaudio and
silently downmixes and resamples whatever it is given to 16 kHz mono
(`audio_preprocessor_miniaudio.cc:141-184` at LiteRT-LM v0.20.0), while the
reference's `Gemma4AudioFeatureExtractor` takes samples, never reads a
sampling rate, and computes its features as if they were 16 kHz
(`feature_extraction_gemma4.py:227-295` in transformers 5.16.1). And a longer
clip is cut by LiteRT-LM into 8.16 s windows encoded on their own
(`audio_litert_compiled_model_executor.cc:1096-1226`), where the reference
encodes it whole; that was not measured.

**`tune`** trains in `envs.TRAIN_AUDIO` with the bundle template
(`llm_images.TEMPLATE_FILE`), the clip through the checkpoint's own processor,
the audio attention mask fixed and checked (`AUDIO_ATTENTION_SOURCE`), and the
towers left as the base's (`llm_images.FROZEN_PREFIXES`).

**`convert`** exports with litert-torch's `multimodal_lm` task and the audio
encoder (`EXPORT_FLAGS`), in `envs.EXPORT_VISION`, and reads the bundle back:
it must carry `AUDIO_SECTIONS`, and Gemma 4's audio markers where its metadata
names them (LiteRT-LM uses its own defaults, the same markers, for one that does
not: `gemma4_data_processor_config.h:59-62` at v0.20.0).

**`verify`** gives the reference the clip through the processor and the same
template, and the runtime the clip's bytes in the app's message shape, with a
CPU audio backend.
"""

from __future__ import annotations

import math
import re
import wave
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from litetune import llm_images, models, towers
from litetune.llm_images import (
    IMAGE_FAMILY,
    IMAGE_MODEL,
    PROCESSOR_FILES,
    ImageRowError,
    MediaRef,
    frozen_problem,
)
from litetune.llm_images import RECORD_KEY as IMAGE_RECORD_KEY

_SHA256 = re.compile(r"[0-9a-f]{64}")

# The one model this path trains, as for pictures: the checkpoint whose template,
# processor and towers the spike measured.
AUDIO_FAMILY = IMAGE_FAMILY
AUDIO_MODEL = IMAGE_MODEL

# What refusals call the rows' media (`llm_images.checked_template`).
AUDIO_MEDIA = "audio clips"

# Where `prepare` copies the clips, beside the split.
AUDIO_DIR = "audio"

# The clips both sides read as the same samples: 16 kHz mono 16-bit PCM WAV,
# what the reference's feature extractor assumes (`sampling_rate` 16000,
# `feature_extraction_gemma4.py:95-137`), what LiteRT-LM decodes to
# (`audio_preprocessor.h:73-97`), and what flutter_edge_ai's voice session and
# agent docs hand it (`pcm_wav.dart:3-34`, `agent_loop.dart:171-173`).
SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH = 2
# One window of the exported audio encoder: its one signature takes 816 mel
# frames (`audio_exportable.py:55-61` in litert-torch-nightly 0.10.0.dev20260926)
# at a hop of 160 samples, 8.16 s. A clip of at most this many samples is
# encoded in one window by LiteRT-LM and whole by the reference.
ENCODER_FRAMES = 816
HOP_SAMPLES = 160
MAX_SAMPLES = ENCODER_FRAMES * HOP_SAMPLES
# Soft tokens per window: the encoder halves its frames twice (`audio_204`).
MAX_AUDIO_TOKENS = ENCODER_FRAMES // 4

# The placeholder the template renders for an audio part, and the markers the
# processor puts around a clip's soft tokens (`tokenizer_config.json` at
# google/gemma-4-E2B-it 3e22461f: `audio_token "<|audio|>"`, `boa_token
# "<|audio>"`, `eoa_token "<audio|>"`).
AUDIO_TOKEN = "<|audio|>"
START_OF_AUDIO = "<|audio>"
END_OF_AUDIO = "<audio|>"
# The most tokens a clip adds to a row: its soft tokens and the two markers.
CLIP_TOKENS = MAX_AUDIO_TOKENS + 2

# The sections a bundle that takes audio carries, as `litert-lm-builder unpack`
# names their `model_type`: what litert-torch's audio export wrote in the spike
# (`audio_encoder_hw`, `audio_adapter`, `end_of_audio`), as `towers` names them.
AUDIO_SECTIONS = towers.TOWER_REQUIRED["audio"]

# `litetune.json`'s key for an audio checkpoint.
RECORD_KEY = "audio"

# What `convert` adds for an audio checkpoint, beside the template override.
# litert-torch exports the vision encoder by default too; this path exports
# audio alone, as the spike did.
EXPORT_FLAGS = (
    "--task=multimodal_lm",
    "--export_audio_encoder=True",
    "--export_vision_encoder=False",
)

# The micro-batch an audio run trains with: one clip per forward, the shape the
# spike trained in. A clip's features have its own length, and a larger
# micro-batch was not measured.
MICRO_BATCH = 1


class AudioRowError(ImageRowError):
    """A split's or a checkpoint's audio cannot be read as `prepare` and `tune` wrote it."""


def is_audio_model(model: str | None) -> bool:
    """Whether `model` is `AUDIO_MODEL`, by id or as a checkpoint whose record names it."""
    from litetune.llm_images import is_image_model

    return is_image_model(model)


def in_audio_family(model: str | None) -> bool:
    """Whether `model` is of `AUDIO_FAMILY`, the family `is_audio_model` takes one id of."""
    if not model:
        return False
    rules = models.identify(model)
    return rules is not None and rules.family == AUDIO_FAMILY


def has_audio(obj: Mapping[str, Any]) -> bool:
    """Whether a row gives an audio clip: an `audio` that is not null."""
    return obj.get("audio") is not None


# What `split_media` gives for an audio split.
AudioRef = MediaRef


@dataclass(frozen=True)
class ClipFacts:
    """What `read_clip` found in a WAV file; `error` when it is not one this path trains."""

    channels: int | None = None
    sample_width: int | None = None
    sample_rate: int | None = None
    samples: int | None = None
    error: str | None = None

    @property
    def seconds(self) -> float | None:
        if self.samples is None or not self.sample_rate:
            return None
        return self.samples / self.sample_rate


def read_clip(path: Path) -> ClipFacts:
    """A clip's format, read with the standard library's `wave`, which reads PCM WAV only.

    Refused (`error`): a file `wave` cannot read -- not RIFF/WAVE, or a WAV whose
    samples are not integer PCM (`wave.Error: unknown format`) -- one that is not
    `CHANNELS` channel, `SAMPLE_WIDTH`-byte samples at `SAMPLE_RATE` Hz, one too
    short to give one soft token and one longer than `MAX_SAMPLES`.
    """
    try:
        with wave.open(str(path), "rb") as clip:
            facts = ClipFacts(
                channels=clip.getnchannels(),
                sample_width=clip.getsampwidth(),
                sample_rate=clip.getframerate(),
                samples=clip.getnframes(),
            )
    except (wave.Error, EOFError) as exc:
        return ClipFacts(error=f"it is not a PCM WAV file ({type(exc).__name__}: {exc})")
    wanted = (CHANNELS, SAMPLE_WIDTH, SAMPLE_RATE)
    found = (facts.channels, facts.sample_width, facts.sample_rate)
    if found != wanted:
        return ClipFacts(
            *found,
            facts.samples,
            error=(
                f"it is {facts.channels} channel(s) of {8 * (facts.sample_width or 0)}-bit PCM at "
                f"{facts.sample_rate} Hz, where a clip here is mono 16-bit PCM at {SAMPLE_RATE} Hz"
            ),
        )
    if not facts.samples or reference_tokens(facts.samples) < 1:
        return ClipFacts(
            *found,
            facts.samples,
            error=(
                f"it holds {facts.samples} samples, too few for the reference's processor to "
                "give it one soft token"
            ),
        )
    if facts.samples > MAX_SAMPLES:
        return ClipFacts(
            *found,
            facts.samples,
            error=(
                f"it is {facts.samples / SAMPLE_RATE:.2f} s long, over the "
                f"{MAX_SAMPLES / SAMPLE_RATE} s the bundle's audio encoder takes in one window; "
                "LiteRT-LM encodes a longer clip in windows of their own, the reference whole, "
                "and litetune has not measured that"
            ),
        )
    return facts


def reference_tokens(samples: int) -> int:
    """The soft tokens the reference's processor gives a clip of `samples` samples.

    `Gemma4AudioFeatureExtractor` counts a frame when its last sample is audio,
    floor((N-1)/160) frames (`feature_extraction_gemma4.py:220-225`), and the
    processor halves the frame mask twice (`processing_gemma4.py:192-203`).
    """
    return math.ceil(((samples - 1) // HOP_SAMPLES) / 4)


def runtime_tokens(samples: int) -> int:
    """The soft tokens LiteRT-LM 0.20.0 gives a clip of at most `MAX_SAMPLES` samples.

    Its front end emits floor(N/160) frames (`audio_preprocessor_miniaudio.h:118-128`,
    `audio_preprocessor_utils.cc:92-150`) and the encoder's output mask halves
    them twice (`audio_litert_compiled_model_executor.cc:862-871`). Read from
    the source, not measured: the runtime does not report the count.
    """
    return math.ceil((samples // HOP_SAMPLES) / 4)


def audio_record(reference: str | Path) -> dict[str, Any] | None:
    """The `audio` record of a checkpoint `tune` trained on audio rows; `None` for any other.

    Raises `AudioRowError` for a record that names one and is not one this reads,
    or a checkpoint recording both pictures and audio, and lets
    `models.read_training_record`'s own errors through.
    """
    read = models.read_training_record(str(reference))
    if read is None:
        return None
    record = read[0].get(RECORD_KEY)
    if record is None:
        return None
    if read[0].get(IMAGE_RECORD_KEY) is not None:
        raise AudioRowError(
            f"{read[1]}: it records training on both pictures and audio, which litetune never "
            "does in one run"
        )
    problem = record_problem(record)
    if problem is not None:
        raise AudioRowError(f"{read[1]}: {problem}")
    return dict(record)


def record_problem(record: Any) -> str | None:
    """Why `record` is not an `audio` record `tune` writes, or `None`."""
    if not isinstance(record, Mapping):
        return f"'{RECORD_KEY}' is {record!r}, not an object"
    template = record.get("template_sha256")
    if template != llm_images.TEMPLATE_SHA256:
        return (
            f"'{RECORD_KEY}.template_sha256' is {template!r}; this litetune trains and exports "
            f"audio with the template whose sha256 is {llm_images.TEMPLATE_SHA256} only"
        )
    problem = frozen_problem(record.get("frozen"))
    if problem is not None:
        return f"'{RECORD_KEY}.frozen': {problem}"
    attention = record.get("attention")
    if not isinstance(attention, Mapping) or attention.get("mask_dtype_after") != "torch.bool":
        return (
            f"'{RECORD_KEY}.attention' is {attention!r}: it does not show the audio tower trained "
            "with a bool attention mask, which transformers 5.16.1 inverts under eager attention "
            "unless litetune fixes it"
        )
    padding = attention.get("padding")
    drift = padding.get("padding_drift") if isinstance(padding, Mapping) else None
    if (
        not isinstance(drift, int | float)
        or isinstance(drift, bool)
        or not 0 <= drift <= AUDIO_PADDING_TOLERANCE
    ):
        return (
            f"'{RECORD_KEY}.attention.padding' is {padding!r}: it does not show the audio tower's "
            f"output unmoved by padding (at most {AUDIO_PADDING_TOLERANCE})"
        )
    digests = record.get("processor_sha256")
    if not isinstance(digests, Mapping) or set(digests) != set(PROCESSOR_FILES):
        return (
            f"'{RECORD_KEY}.processor_sha256' is {digests!r}; it gives the sha256 of each of "
            f"{', '.join(PROCESSOR_FILES)}"
        )
    for name, digest in digests.items():
        if not (digest is None or (isinstance(digest, str) and _SHA256.fullmatch(digest))):
            return f"'{RECORD_KEY}.processor_sha256' gives {name} {digest!r}, not a sha256"
    return None


# Kept as source because the two consumers are scripts that run in
# `envs.TRAIN_AUDIO` and cannot import litetune: `tune`'s training script and
# `verify`'s float reference. Both load Gemma 4 with attn_implementation
# "eager", and transformers 5.16.1 then inverts the audio tower's attention mask:
# `Gemma4AudioModel.forward` builds it with `create_bidirectional_mask`, which
# under "eager" returns an additive float mask (0 where attention is allowed,
# the dtype's minimum where it is not), and `Gemma4AudioAttention.forward` hands
# it to `masked_fill(attention_mask.logical_not(), ...)`, which is right for a
# bool mask only (`modeling_gemma4.py:342-346, 1975-1984` in 5.16.1). On the
# float mask every allowed position is masked and every padded one kept.
# Measured by a spike outside litetune (2026-12-06): the untuned checkpoint
# answered 0.1771 of 700 held-out Speech Commands clips under eager against
# 0.4171 with the fix, and a tiny random tower reproduces it with no checkpoint
# (eager against sdpa 0.40 relative L2; padding changes eager's output by 0.13,
# sdpa's by 6e-8).
#
# The fix is the spike's: the audio config's `_attn_implementation` becomes
# "sdpa". `Gemma4AudioAttention` computes its attention itself whatever that
# says, so the only thing it changes is the mask, which becomes a bool one; the
# text tower stays on "eager", as litetune runs every Gemma 4 text model.
#
# Two guards follow it, and a run that fails either stops:
# - the mask the first audio attention layer receives, on a clip with padding,
#   must be bool and must mask something and allow something;
# - the audio tower's output at a clip's frames must not change when masked
#   frames are added after them (the relative L2 at most
#   `AUDIO_PADDING_TOLERANCE`), computed in float32. The spike measured below
#   1e-6 with the fix and 0.035 to 0.045 without it, on real clips.
# The second holds whatever builds the mask, so a transformers that inverted it
# another way would stop the run too.
AUDIO_PADDING_TOLERANCE = 1e-4
AUDIO_ATTENTION_SOURCE = r'''
AUDIO_PADDING_TOLERANCE = @TOLERANCE@


def fix_audio_attention(model, torch):
    """Give the audio tower a bool attention mask; the text tower keeps its attention.

    Returns what was seen, for the record. Raises when the checkpoint has no
    audio tower or the mask is still not bool afterwards.
    """
    from transformers.masking_utils import create_bidirectional_mask

    inner = getattr(model, "model", None)
    tower = getattr(inner, "audio_tower", None)
    audio = getattr(model.config, "audio_config", None)
    if tower is None or audio is None:
        raise ValueError(
            "%s has no audio tower: the rows' audio clips would reach nothing"
            % type(model).__name__
        )

    def mask_dtype(config):
        mask = create_bidirectional_mask(
            config=config,
            inputs_embeds=torch.zeros(1, 3, 4),
            attention_mask=torch.tensor([[True, True, False]]),
        )
        return None if mask is None else str(mask.dtype)

    before = mask_dtype(audio)
    audio._attn_implementation = "sdpa"
    if tower.config is not audio:
        tower.config._attn_implementation = "sdpa"
    after = mask_dtype(tower.config)
    if after != "torch.bool":
        raise ValueError(
            "the audio tower's attention mask is %s after the fix, not torch.bool: "
            "Gemma4AudioAttention applies logical_not to it, which inverts any other mask"
            % after
        )
    text = getattr(getattr(model.config, "text_config", None), "_attn_implementation", None)
    return {"mask_dtype_before": before, "mask_dtype_after": after, "text_attention": text}


def check_audio_padding(model, features, mask, torch, pad=48):
    """Refuse an audio tower that is not padding-invariant, or whose mask is not bool.

    `features` and `mask` are one clip's `input_features` (1, frames, bins) and
    `input_features_mask` (1, frames). The clip is run as it is and with `pad`
    masked frames after it, in float32 (the tower is cast back after), and the
    two outputs are compared at the clip's own frames. Returns the relative L2
    and the mask the first audio attention layer received.
    """
    tower = model.model.audio_tower
    attention = next(
        (m for m in tower.modules() if type(m).__name__ == "Gemma4AudioAttention"), None
    )
    if attention is None:
        raise ValueError("the audio tower has no Gemma4AudioAttention layer to check")
    seen = []

    def capture(module, args, kwargs):
        seen.append(kwargs.get("attention_mask"))

    dtype = next(tower.parameters()).dtype
    device = next(tower.parameters()).device
    features = features.to(device=device, dtype=torch.float32)
    mask = mask.to(device=device).bool()
    padded = torch.cat([features, torch.zeros_like(features[:, :pad])], dim=1)
    padded_mask = torch.cat([mask, torch.zeros_like(mask[:, :pad])], dim=1)
    handle = attention.register_forward_pre_hook(capture, with_kwargs=True)
    tower.float()
    try:
        with torch.no_grad():
            plain = tower(features, mask, return_dict=True)
            seen.clear()
            extended = tower(padded, padded_mask, return_dict=True)
    finally:
        handle.remove()
        tower.to(dtype)
    received = seen[0] if seen else None
    if received is None or received.dtype != torch.bool:
        raise ValueError(
            "the audio attention received a %s mask on a padded clip, not a bool one: "
            "Gemma4AudioAttention applies logical_not to it, which inverts any other mask"
            % (None if received is None else received.dtype)
        )
    if bool(received.all()) or not bool(received.any()):
        raise ValueError(
            "the audio attention's mask on a padded clip allows %s position: it masks "
            "nothing or everything" % ("every" if bool(received.all()) else "no")
        )
    frames = int(plain.attention_mask.sum())
    a = plain.last_hidden_state[0, :frames].float()
    b = extended.last_hidden_state[0, :frames].float()
    drift = float((b - a).norm() / a.norm())
    if not drift <= AUDIO_PADDING_TOLERANCE:
        raise ValueError(
            "the audio tower's output at a clip's frames moved by %.3g (relative L2) when %d "
            "masked frames were added after them, over the %g a tower with a working mask "
            "shows: its attention mask lets the padding in" % (drift, pad, AUDIO_PADDING_TOLERANCE)
        )
    return {"padding_drift": drift, "padding_frames": pad, "mask_dtype": str(received.dtype)}
'''.replace("@TOLERANCE@", repr(AUDIO_PADDING_TOLERANCE))
