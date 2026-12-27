"""What the video tests share: each checkpoint's files as `inputs.takes` reads them, from the
snapshots in `fixtures/` (tests/fixtures/README.md)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from litetune import inputs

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
