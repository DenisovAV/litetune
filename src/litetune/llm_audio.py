"""Gemma 4 E2B fine-tuned on rows that carry an audio clip: what every stage shares.

A row is `{"prompt": <text>, "completion": <text>, "audio": <path>}`, one user
turn whose content is the text and then the clip -- the order flutter_edge_ai
gives Gemma 4 (`multimodal_order.dart:35-46` at flutter_edge_ai `12769095`,
`imagesTextAudio`: audio after the text, "the order of the Gemma 4 model card")
and the message shape its LiteRT-LM client builds (`user_message.dart:12-29`,
`message.dart:238-245`: `{"type": "text", ...}` then `{"type": "audio", "blob":
base64(bytes)}`, the bytes the caller gave).

The audio spike this path follows (2026-12-06, outside litetune; `measurements/
2026-12-06-g4-audio-spike/` in the lora_project tree: `PROMPT` in its
`scripts/common.py:22-25`, and `scripts/lrt_eval.py:68-69`) trained and measured
the clip before the text. litetune puts it after, as the
app sends it, which the spike did not train; litetune's own measurement of this
path is what will show how that order trains (`AUDIO_ORDER`).

It is the picture path (`llm_images`) with an audio clip in place of the
picture, and it shares that path's checkpoint, template, processor files,
frozen tensors and sampler handling:

**`prepare`** accepts one clip per row, a WAV file of `SAMPLE_RATE` Hz,
`CHANNELS` channel, `SAMPLE_WIDTH`-byte PCM and at most `MAX_SAMPLES` samples,
and copies it into the split byte for byte, named by its sha256, under
`AUDIO_DIR`. Nothing else is accepted, because nothing else reaches both sides
as the same samples: LiteRT-LM decodes WAV, MP3 and FLAC with miniaudio
(`audio_preprocessor_miniaudio.cc:57-72` at LiteRT-LM v0.20.0 builds miniaudio
with none of its decoders turned off; `miniaudio.h:2504-2512` in miniaudio
0.11.22, the version LiteRT-LM's WORKSPACE pins, names those three) and silently
downmixes and resamples whatever it is given to 16 kHz mono
(`audio_preprocessor_miniaudio.cc:141-184`) -- read from the source, not run --
while the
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

`tune` and `verify`'s reference read a clip with `AUDIO_CLIP_SOURCE`, and
`prepare` with `read_clip`, which runs the same source: one rule for what a
clip is, in every process that reads one.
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
# As for pictures (`llm_images.IMAGE_FAMILIES`).
AUDIO_FAMILIES = llm_images.IMAGE_FAMILIES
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
    """Whether `model` is of `AUDIO_FAMILIES`, the families `is_audio_model` takes one id of."""
    if not model:
        return False
    rules = models.identify(model)
    return rules is not None and rules.family in AUDIO_FAMILIES


def has_audio(obj: Mapping[str, Any]) -> bool:
    """Whether a row gives an audio clip: an `audio` that is not null."""
    return obj.get("audio") is not None


# What `split_media` gives for an audio split.
AudioRef = MediaRef

# The media a split for `AUDIO_FAMILY` may carry, as `split_media` reads them: a
# picture or an audio clip. Every other model's split is read for pictures
# alone (`llm_images.PICTURE_MEDIA`), as it was before audio rows, so an `audio`
# column there is not read as a clip.
FAMILY_MEDIA = ("image", "audio")


def split_media_for(model: str | None) -> tuple[str, ...]:
    """The media `split_media` reads in a split for `model`: `FAMILY_MEDIA` for `AUDIO_FAMILY`
    (a checkpoint whose record names `AUDIO_MODEL` included), pictures alone for any other."""
    if is_audio_model(model) or in_audio_family(model):
        return FAMILY_MEDIA
    return llm_images.PICTURE_MEDIA


# The order of a row's user turn, the text and then the clip, as `tune` writes it
# into the checkpoint's record and `record_problem` reads it back. The turn
# itself is built by `AUDIO_CLIP_SOURCE`'s `audio_turn` and
# `AUDIO_MESSAGE_SOURCE`'s `audio_message`.
AUDIO_ORDER = "text,audio"

# The fewest samples a clip may hold: the reference's processor gives a clip of
# `HOP_SAMPLES` samples or fewer no soft token (`reference_tokens`).
MIN_SAMPLES = HOP_SAMPLES + 1

# Kept as source because its consumers are scripts that run in
# `envs.TRAIN_AUDIO` and cannot import litetune: `tune`'s training script,
# `verify`'s float reference, and the rendering check's reference side, which
# takes `audio_turn` alone. `read_clip` runs the same source in this process for
# `prepare` and `verify`, so a clip one of them accepts, the others read.
#
# `read_wav` refuses, besides a format other than 16 kHz mono 16-bit PCM and a
# length outside `MIN_SAMPLES`..`MAX_SAMPLES`, a file that holds fewer sample
# bytes than its header declares: `wave` takes the length from the header
# (`getnframes`) and `readframes` returns what is there, so a file cut short
# would otherwise read as a shorter clip on one side than its header says.
# `clip_samples` turns the 16-bit samples into float32 by / 32768, as the audio
# spike read them (its `scripts/common.py:45-51`), and refuses bytes that are
# not the ones the split names.
AUDIO_CLIP_SOURCE = r"""
CLIP_CHANNELS = @CHANNELS@
CLIP_SAMPLE_WIDTH = @SAMPLE_WIDTH@
CLIP_SAMPLE_RATE = @SAMPLE_RATE@
CLIP_MIN_SAMPLES = @MIN_SAMPLES@
CLIP_MAX_SAMPLES = @MAX_SAMPLES@


def read_wav(source):
    '''A WAV file's format and samples as `wave` reads them, and why it is no clip here.

    `source` is a path as a string or a binary file. Returns ((channels, sample
    width, sampling rate), the samples its header declares, the sample bytes --
    None when the header already refuses it -- and the refusal or None). Raises
    `wave.Error` or `EOFError` for a file `wave` cannot read: not RIFF/WAVE, or a
    WAV whose samples are not integer PCM.
    '''
    import wave

    with wave.open(source, "rb") as clip:
        found = (clip.getnchannels(), clip.getsampwidth(), clip.getframerate())
        declared = clip.getnframes()
        if found != (CLIP_CHANNELS, CLIP_SAMPLE_WIDTH, CLIP_SAMPLE_RATE):
            return found, declared, None, (
                "it is %d channel(s) of %d-bit PCM at %d Hz, where a clip here is mono 16-bit "
                "PCM at %d Hz" % (found[0], 8 * found[1], found[2], CLIP_SAMPLE_RATE)
            )
        if declared < CLIP_MIN_SAMPLES:
            return found, declared, None, (
                "it holds %d samples, too few for the reference's processor to give it one "
                "soft token" % declared
            )
        if declared > CLIP_MAX_SAMPLES:
            return found, declared, None, (
                "it is %.2f s long, over the %s s the bundle's audio encoder takes in one "
                "window; LiteRT-LM encodes a longer clip in windows of their own, the reference "
                "whole, and litetune has not measured that"
                % (declared / CLIP_SAMPLE_RATE, CLIP_MAX_SAMPLES / CLIP_SAMPLE_RATE)
            )
        frames = clip.readframes(declared)
    wanted = declared * CLIP_CHANNELS * CLIP_SAMPLE_WIDTH
    if len(frames) != wanted:
        return found, declared, frames, (
            "its header declares %d samples, %d bytes, and holds %d bytes of them: the file "
            "was cut short" % (declared, wanted, len(frames))
        )
    return found, declared, frames, None


def clip_samples(path, sha256):
    '''A clip's samples as float32 in [-1, 1): its 16-bit PCM over 32768.

    Read from the file's bytes, refused unless they hash to `sha256`, the digest
    the split's row names, and are a clip `read_wav` accepts: the processor reads
    no sampling rate and would take any samples as 16 kHz.
    '''
    import hashlib
    import io
    import wave

    import numpy as np

    with open(path, "rb") as handle:
        data = handle.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(
            "the audio clip %s hashes to %s, not the %s the split names; it changed after "
            "prepare wrote the split" % (path, digest, sha256)
        )
    try:
        _, _, frames, problem = read_wav(io.BytesIO(data))
    except (wave.Error, EOFError) as exc:
        raise ValueError(
            "the audio clip %s is not a PCM WAV file (%s: %s)" % (path, type(exc).__name__, exc)
        ) from exc
    if problem is not None:
        raise ValueError("the audio clip %s is not one litetune trains: %s" % (path, problem))
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def audio_turn(prompt):
    '''The user turn the reference's side renders for a row: the text, then the clip.

    The audio part carries nothing: the template renders it as its placeholder,
    and the processor is given the clip's samples beside the text.
    '''
    return [{"role": "user", "content": [
        {"type": "text", "text": prompt}, {"type": "audio"}]}]
"""
for _name, _value in (
    ("@CHANNELS@", CHANNELS),
    ("@SAMPLE_WIDTH@", SAMPLE_WIDTH),
    ("@SAMPLE_RATE@", SAMPLE_RATE),
    ("@MIN_SAMPLES@", MIN_SAMPLES),
    ("@MAX_SAMPLES@", MAX_SAMPLES),
):
    AUDIO_CLIP_SOURCE = AUDIO_CLIP_SOURCE.replace(_name, repr(_value))

# Kept as source for the two scripts that send a row to LiteRT-LM in
# `envs.RUNTIME`: the candidate's driver (`evaluate`) and the rendering check's
# runtime side (`rendering`).
AUDIO_MESSAGE_SOURCE = r"""

def audio_message(prompt, clip):
    '''One user turn as flutter_edge_ai sends it to Gemma 4: the text, then the clip's bytes.

    The order is the app's for Gemma 4 (`multimodal_order.dart:35-46`, audio
    after the text) and the part its client builds (`message.dart:238-245`).
    The bytes are the file's, base64, checked against the digest the split's
    row names; a clip that changed since is refused for that row.
    '''
    import base64
    import hashlib

    with open(clip["path"], "rb") as handle:
        data = handle.read()
    if hashlib.sha256(data).hexdigest() != clip["sha256"]:
        raise ValueError(
            "the audio clip %s is not the one the split names (sha256 %s)"
            % (clip["path"], clip["sha256"])
        )
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "audio", "blob": base64.b64encode(data).decode("ascii")},
        ],
    }
"""

# `read_clip`'s copy of the scripts' reader.
_CLIP_READER: dict[str, Any] = {}
exec(compile(AUDIO_CLIP_SOURCE, "litetune audio clip source", "exec"), _CLIP_READER)  # noqa: S102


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
    """A clip's format and length, read by `AUDIO_CLIP_SOURCE`'s `read_wav`, as the scripts read it.

    Refused (`error`): a file `wave` cannot read -- not RIFF/WAVE, or a WAV whose
    samples are not integer PCM (`wave.Error: unknown format`) -- one that is not
    `CHANNELS` channel, `SAMPLE_WIDTH`-byte samples at `SAMPLE_RATE` Hz, one of
    fewer than `MIN_SAMPLES` or more than `MAX_SAMPLES` samples, and one that
    holds fewer sample bytes than its header declares. Lets `OSError` through.
    """
    try:
        found, declared, _, problem = _CLIP_READER["read_wav"](str(path))
    except (wave.Error, EOFError) as exc:
        return ClipFacts(error=f"it is not a PCM WAV file ({type(exc).__name__}: {exc})")
    channels, sample_width, sample_rate = found
    return ClipFacts(
        channels=channels,
        sample_width=sample_width,
        sample_rate=sample_rate,
        samples=declared,
        error=problem,
    )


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
    `audio_preprocessor_utils.cc:92-150`); the exported encoder halves its mask
    twice, rounding up (`model_ext/gemma4/patch.py:608-619` in
    litert-torch-nightly 0.10.0.dev20260926); and LiteRT-LM counts the valid
    tokens of the mask the encoder gives back
    (`audio_litert_compiled_model_executor.cc:862-871`). Read from the source,
    not measured: the runtime does not report the count.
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
    order = record.get("order")
    if order != AUDIO_ORDER:
        return (
            f"'{RECORD_KEY}.order' is {order!r}; this litetune trains and measures a row's turn "
            f"as {AUDIO_ORDER!r}, the text and then the clip"
        )
    most = record.get("max_audio_tokens")
    if most != MAX_AUDIO_TOKENS or isinstance(most, bool):
        return (
            f"'{RECORD_KEY}.max_audio_tokens' is {most!r}; this litetune trains clips of one "
            f"encoder window, at most {MAX_AUDIO_TOKENS} soft tokens"
        )
    template = record.get("template_sha256")
    if template != llm_images.TEMPLATE_SHA256:
        return (
            f"'{RECORD_KEY}.template_sha256' is {template!r}; this litetune trains and exports "
            f"audio with the template whose sha256 is {llm_images.TEMPLATE_SHA256} only"
        )
    problem = frozen_problem(record.get("frozen"))
    if problem is not None:
        return f"'{RECORD_KEY}.frozen': {problem}"
    problem = attention_problem(record.get("attention"), f"{RECORD_KEY}.attention")
    if problem is not None:
        return problem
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


def attention_problem(attention: Any, name: str) -> str | None:
    """Why `attention` does not show the audio tower ran with a working mask, or `None`.

    `attention` is what `fix_audio_attention` returned, with what
    `check_audio_padding` returned under `padding`: the record `tune` writes
    (`record_problem`) and the reference's run report `verify` reads. `name` is
    the key it was read from, for the refusal.
    """
    if not isinstance(attention, Mapping) or attention.get("mask_dtype_after") != "torch.bool":
        return (
            f"'{name}' is {attention!r}: it does not show the audio tower ran with a bool "
            "attention mask, which transformers 5.16.1 inverts under eager attention unless "
            "litetune fixes it"
        )
    padding = attention.get("padding")
    drift = padding.get("padding_drift") if isinstance(padding, Mapping) else None
    if (
        not isinstance(drift, int | float)
        or isinstance(drift, bool)
        or not 0 <= drift <= AUDIO_PADDING_TOLERANCE
    ):
        return (
            f"'{name}.padding' is {padding!r}: it does not show the audio tower's output "
            f"unmoved by padding (at most {AUDIO_PADDING_TOLERANCE})"
        )
    return None


# Kept as source because the two consumers are scripts that run in
# `envs.TRAIN_AUDIO` and cannot import litetune: `tune`'s training script and
# `verify`'s float reference. `tune` loads Gemma 4 with --attn-implementation,
# "eager" unless the caller names another, and `verify`'s reference with "eager"
# (`evaluate.HuggingFaceBackend`). Under "eager" transformers 5.16.1 inverts the
# audio tower's attention mask:
# `Gemma4AudioModel.forward` builds it with `create_bidirectional_mask`, which
# under "eager" returns an additive float mask (0 where attention is allowed,
# the dtype's minimum where it is not), and `Gemma4AudioAttention.forward` hands
# it to `masked_fill(attention_mask.logical_not(), ...)`, which is right for a
# bool mask only (`modeling_gemma4.py:342-346, 1975-1984` in 5.16.1). On the
# float mask every allowed position is masked and every padded one kept.
# Measured by the audio spike (2026-12-06, outside litetune; `res/` of
# `measurements/2026-12-06-g4-audio-spike/` in the lora_project tree): the
# untuned checkpoint answered 0.1771 of 700 held-out Speech Commands clips under
# eager against 0.4171 with the fix (`res/compare_hf_s0.txt`), and on four real
# clips eager's audio tower output was 0.90 to 1.01 away from sdpa's (relative
# L2), and moved by 0.035 to 0.045 when padding was added, sdpa's by under 1e-6
# (`res/attn_probe.json`).
#
# The fix is the spike's: the audio config's `_attn_implementation` becomes
# "sdpa". `Gemma4AudioAttention` computes its attention itself whatever that
# says, so the only thing it changes is the mask, which becomes a bool one; the
# text tower keeps the attention it was loaded with.
#
# Two guards follow it, and a run that fails either stops:
# - the mask the first audio attention layer receives, on a clip with padding,
#   must be bool and must allow some position;
# - the audio tower's output at a clip's frames must not change when masked
#   frames are added after them (the relative L2 at most
#   `AUDIO_PADDING_TOLERANCE`), computed in float32.
# The second holds whatever builds the mask, so a transformers that inverted it
# another way would stop the run too.
#
# transformers 5.20.0 changed both halves (huggingface/transformers PR #49404,
# commit c48824e): the attention masks with `attention_mask != 0`, and
# `Gemma4AudioModel` declares no sdpa support, so the audio tower always runs
# eager with a float mask. On such a transformers this fix gives the audio
# attention a bool mask, which `!= 0` inverts again; the padding check then
# stops the run. The fix is for transformers 5.16.1 to 5.19.0, and is to be
# revisited -- removed -- when litetune's pin is raised to 5.20.0 or later.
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
    if not bool(received.any()):
        raise ValueError(
            "the audio attention's mask on a padded clip allows no position: it masks everything"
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
