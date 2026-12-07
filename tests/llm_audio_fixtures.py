"""What the audio tests share: WAV files of a given shape, and a checkpoint `tune` could have
written for audio rows."""

from __future__ import annotations

import json
import struct
import wave
from pathlib import Path
from typing import Any

from llm_image_fixtures import TEMPLATE, frozen_ok, sha

from litetune.llm_audio import AUDIO_ORDER, MAX_AUDIO_TOKENS, RECORD_KEY
from litetune.llm_images import PROCESSOR_FILES, TEMPLATE_FILE, processor_digests


def write_wav(
    path: Path,
    samples: int = 16_000,
    rate: int = 16_000,
    channels: int = 1,
    width: int = 2,
    seed: int = 0,
) -> Path:
    """A PCM WAV file; `seed` changes its samples, so two seeds are two clips."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as clip:
        clip.setnchannels(channels)
        clip.setsampwidth(width)
        clip.setframerate(rate)
        frame = bytes((seed + i) % 251 for i in range(width * channels))
        clip.writeframes(frame * samples)
    return path


def write_float_wav(path: Path, samples: int = 16_000) -> Path:
    """An IEEE-float WAV (format tag 3), which LiteRT-LM decodes and `wave` refuses."""
    data = struct.pack(f"<{samples}f", *([0.0] * samples))
    fmt = struct.pack("<HHIIHH", 3, 1, 16_000, 64_000, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def attention_ok() -> dict[str, Any]:
    """What `fix_audio_attention` and `check_audio_padding` record for a fixed tower."""
    return {
        "mask_dtype_before": "torch.float32",
        "mask_dtype_after": "torch.bool",
        "text_attention": "eager",
        "padding": {"padding_drift": 0.0, "padding_frames": 48, "mask_dtype": "torch.bool"},
    }


def write_audio_checkpoint(
    model: Path,
    template: str = TEMPLATE,
    mode: str | None = "runtime_rendered",
    trained_template: str = TEMPLATE,
    **record: Any,
) -> Path:
    """A checkpoint directory with processor files, the kept template and its audio record."""
    model.mkdir(parents=True, exist_ok=True)
    for name in PROCESSOR_FILES:
        content = {"name": name} if name == "tokenizer_config.json" else name
        text = json.dumps(content) if isinstance(content, dict) else content
        (model / name).write_text(text, encoding="utf-8")
    (model / TEMPLATE_FILE).write_bytes(template.encode())
    (model / "config.json").write_text("{}", encoding="utf-8")
    body = {
        "max_audio_tokens": MAX_AUDIO_TOKENS,
        "order": AUDIO_ORDER,
        "template_sha256": sha(trained_template.encode()),
        "processor_sha256": processor_digests(model),
        "frozen": frozen_ok(),
        "attention": attention_ok(),
        **record,
    }
    sidecar: dict[str, Any] = {"base_model": "google/gemma-4-E2B-it", RECORD_KEY: body}
    if mode is not None:
        sidecar["prompt_mode"] = mode
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return model
