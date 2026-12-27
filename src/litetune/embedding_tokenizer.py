"""The tokenizer files an exported embedding family (`embedding_models.EXPORT`) ships, uncut.

The bge-small-en-v1.5 checkpoint `tune` wrote after training at `RECIPE.max_seq_length` (128)
held a `tokenizer.json` with a truncation of 128 tokens and a padding, and a
`tokenizer_config.json` with a `model_max_length` of 128 (sentence-transformers 6.3.0's save,
2026-12-25). A runtime that tokenizes with that file -- LiteRT-LM's
HF tokenizer, the application's -- then cuts every longer text to 128 tokens without a word,
where the model's position table takes 512 (`EmbeddingFamily.max_input_tokens`). The files
written here carry no truncation and no padding, as the base model's `tokenizer.json` at its
pinned revision carries none, and the family's own limit as `model_max_length`: a longer text
is the runtime's to refuse, not to cut.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

TOKENIZER_JSON: Final = "tokenizer.json"
TOKENIZER_CONFIG: Final = "tokenizer_config.json"
# The tokenizer files written beside an exported graph, those of them the checkpoint has; the
# application reads tokenizer.json.
TOKENIZER_FILES: Final[tuple[str, ...]] = (
    TOKENIZER_JSON,
    TOKENIZER_CONFIG,
    "special_tokens_map.json",
    "vocab.txt",
)


class TokenizerFileError(ValueError):
    """A tokenizer file that is missing or not the JSON object it should be."""


def _read_object(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.exception("could not read %s", path)
        raise TokenizerFileError(f"{path} could not be read: {exc}") from exc
    if not isinstance(loaded, dict):
        raise TokenizerFileError(f"{path} is not a JSON object")
    return loaded


def write_uncut(source: Path, target: Path, max_tokens: int) -> list[str]:
    """The tokenizer files of `source` written into `target` (which may be `source`):
    `tokenizer.json` with no truncation and no padding, `tokenizer_config.json` with
    `model_max_length` `max_tokens`, the rest as they are. Returns the names written. Raises
    `TokenizerFileError` when `source` has no tokenizer.json or a file is not JSON."""
    source, target = Path(source), Path(target)
    if not (source / TOKENIZER_JSON).is_file():
        raise TokenizerFileError(f"there is no {TOKENIZER_JSON} in {source}")
    target.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for name in TOKENIZER_FILES:
        path = source / name
        if not path.is_file():
            continue
        if name == TOKENIZER_JSON:
            data = _read_object(path)
            data["truncation"] = None
            data["padding"] = None
            _write_json(target / name, data)
        elif name == TOKENIZER_CONFIG:
            data = _read_object(path)
            data["model_max_length"] = max_tokens
            _write_json(target / name, data)
        elif path.resolve() != (target / name).resolve():
            shutil.copyfile(path, target / name)
        written.append(name)
    return written


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def cut_problem(folder: Path, max_tokens: int) -> str | None:
    """Why the tokenizer in `folder` would cut, pad or cap a text short of `max_tokens`, or
    None. A missing or unreadable tokenizer.json is a problem; a missing tokenizer_config.json
    is not (the runtimes read tokenizer.json)."""
    folder = Path(folder)
    try:
        data = _read_object(folder / TOKENIZER_JSON)
    except TokenizerFileError as exc:
        return str(exc)
    if data.get("truncation") is not None:
        return (
            f"{folder / TOKENIZER_JSON} truncates: {data['truncation']!r}; a runtime would cut a "
            f"longer text without saying so, short of the model's {max_tokens} positions"
        )
    if data.get("padding") is not None:
        return f"{folder / TOKENIZER_JSON} pads: {data['padding']!r}"
    config_path = folder / TOKENIZER_CONFIG
    if config_path.is_file():
        try:
            config = _read_object(config_path)
        except TokenizerFileError as exc:
            return str(exc)
        if config.get("model_max_length") != max_tokens:
            return (
                f"{config_path} gives model_max_length {config.get('model_max_length')!r}, not "
                f"the model's {max_tokens}"
            )
    return None
