"""What the video tests share: each checkpoint's files as `inputs.takes` reads them, from the
snapshots in `fixtures/` (tests/fixtures/README.md), and a split's video as `prepare` writes it."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any

from litetune import inputs, llm_video

FIXTURES = Path(__file__).resolve().parent / "fixtures"
# Each checkpoint's config.json, read from the Hub at the revision `_revisions.json` names.
CONFIGS = FIXTURES / "hf_configs"
# Each checkpoint's processor files, beside config.json, at the same revision.
PROCESSORS = FIXTURES / "hf_processor"
REVISIONS: dict[str, str] = json.loads((CONFIGS / "_revisions.json").read_text(encoding="utf-8"))

# The chat template of every checkpoint `PROCESSORS` holds files of, as a fixture file holding
# its bytes: one the other tests already pin where there is one, at the same revision or with
# the same bytes (README.md). Bolt's is not committed (`models.BOLT_TEMPLATE_SHA256`), so its
# files are read without it.
TEMPLATES: dict[str, str | None] = {
    # The `chat_template` string of its chat_template.json.
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": "smolvlm2-500m-4cde9d2.chat_template.jinja",
    "Qwen/Qwen3.5-0.8B": "qwen3.5-0.8b-2fc0636.chat_template.jinja",
    "Qwen/Qwen3.5-2B": "qwen3.5-0.8b-2fc0636.chat_template.jinja",
    "Qwen/Qwen3.5-4B": "qwen3.5-4b-851bf6e.chat_template.jinja",
    "google/gemma-4-E2B-it": "gemma-4-e2b-it-3e22461.chat_template.jinja",
    "google/gemma-4-E4B-it": "gemma-4-e2b-it-3e22461.chat_template.jinja",
    "google/gemma-4-31B-it": "gemma-4-31b-it-842da37.chat_template.jinja",
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16": None,
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16": None,
    "OpenGVLab/InternVL3-1B-hf": "internvl3-1b-hf-014c058.chat_template.jinja",
    "LiquidAI/LFM2.5-VL-450M": "lfm2.5-vl-450m-fc6221c.chat_template.jinja",
    "google/embeddinggemma-2": "hf_processor/google--embeddinggemma-2/chat_template.jinja",
}

EVERY_FILE = frozenset({inputs.CONFIG, *inputs.PROCESSOR_FILES})


def slug(hub_id: str) -> str:
    return hub_id.replace("/", "--")


def config_of(hub_id: str, **changed: Any) -> dict[str, Any]:
    """The checkpoint's config.json from its snapshot, with `changed` keys set over it; an id
    with no snapshot is an error."""
    config = json.loads((CONFIGS / f"{slug(hub_id)}.json").read_text(encoding="utf-8"))
    config.update(changed)
    return config


def _object(file: Path) -> dict[str, Any] | None:
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None


def files_of(hub_id: str, **changed: Any) -> inputs.CheckpointFiles:
    """The checkpoint's files from its snapshots: its config (with `changed` set over it), and
    for one `TEMPLATES` names its processor files and template too. A checkpoint with no
    processor snapshot is known by its config alone, which `takes` refuses for one with a
    vision tower."""
    config = config_of(hub_id, **changed)
    if hub_id not in TEMPLATES:
        return inputs.CheckpointFiles.config_only(config)
    folder = PROCESSORS / slug(hub_id)
    template = TEMPLATES[hub_id]
    return inputs.CheckpointFiles(
        config=config,
        preprocessor_config=_object(folder / inputs.PREPROCESSOR_CONFIG),
        processor_config=_object(folder / inputs.PROCESSOR_CONFIG),
        video_preprocessor_config=_object(folder / inputs.VIDEO_PREPROCESSOR_CONFIG),
        chat_template=(
            (FIXTURES / template).read_text(encoding="utf-8") if template is not None else None
        ),
        looked_for=EVERY_FILE,
    )


def nothing_beside(config: dict[str, Any]) -> inputs.CheckpointFiles:
    """A checkpoint whose folder holds config.json alone: every processor file was looked for
    and none is there."""
    return inputs.CheckpointFiles(config=config, looked_for=EVERY_FILE)


# -- a split's video, as `prepare` writes it -----------------------------------------------------


def png(seed: int) -> bytes:
    """A 2 x 2 RGB PNG; `seed` changes its pixels, so two seeds are two frames."""
    rows = b"".join(b"\x00" + bytes((seed + i) % 256 for i in range(6)) for _ in range(2))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def smolvlm2_parts(stamps: list[str], duration: str, count: str) -> list[dict[str, Any]]:
    """The text SmolVLM2's processor writes for a video, as parts with each frame in its place
    (`replace_video_token`, transformers 5.27.1 `processing_smolvlm.py:167-190`): the intro,
    then each frame's timestamp and the frame, then the outro; texts left apart, as a writer
    may leave them."""
    parts: list[dict[str, Any]] = [
        {
            "text": f"You are provided the following series of {count} frames from a "
            f"{duration} [H:MM:SS] video.\n"
        }
    ]
    for index, stamp in enumerate(stamps):
        parts += [{"text": f"\nFrame from {stamp}:"}, {"frame": index}]
    parts.append({"text": "\n\n"})
    return parts


def write_video(
    split: Path,
    count: int = 2,
    parts: list[dict[str, Any]] | None = None,
    seed: int = 0,
    **changed: Any,
) -> tuple[Path, str]:
    """A video manifest and `count` frames under `split/video/`, as `prepare` lays them out,
    with `changed` keys set over the manifest; its path and sha256."""
    folder = split / "video"
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    listed = []
    for index in range(count):
        data = png(seed * 101 + index)
        digest = hashlib.sha256(data).hexdigest()
        (folder / "frames" / f"{digest}.png").write_bytes(data)
        listed.append({"image": f"frames/{digest}.png", "sha256": digest, "width": 2, "height": 2})
    if parts is None:
        stamps = [f"00:{i:02d}" for i in range(count)]
        parts = smolvlm2_parts(stamps, f"0:00:{count:02d}", "N")
    manifest: dict[str, Any] = {
        "schema": llm_video.MANIFEST_SCHEMA,
        "recipe": llm_video.SMOLVLM2_500M_VIDEO.recipe,
        "frames": listed,
        "parts": parts,
        "order": llm_video.VIDEO_FIRST,
        "proof": {"input_ids_equal": True, "pixel_max_abs_diff": 0.0},
    }
    manifest.update(changed)
    data = json.dumps(manifest, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    path = folder / f"{digest}.json"
    path.write_bytes(data)
    return path, digest
