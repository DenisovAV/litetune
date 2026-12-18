"""A SmolVLA policy's processor files as LeRobot 0.7.0 saves them, for the VLA tests.

`PolicyProcessorPipeline._save_pretrained` (processor/pipeline.py:573-586) records each step's
declared artifacts in its config entry and `get_config` (`:470-482`) each stateful step's
`state_file`; the tokenizer step declares the directory `tokenizer`
(processor/tokenizer_processor.py:298-305). A real e2e run failed when `tokenizer/` was left out.
"""

from __future__ import annotations

import json
from pathlib import Path

PREPROCESSOR = {
    "name": "policy_preprocessor",
    "steps": [
        {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
        {
            "registry_name": "tokenizer_processor",
            "config": {"max_length": 48, "tokenizer_name": "tokenizer"},
            "artifacts": {"tokenizer_name": "tokenizer"},
        },
        {
            "registry_name": "normalizer_processor",
            "config": {"eps": 1e-08},
            "state_file": "policy_preprocessor_step_2_normalizer_processor.safetensors",
        },
    ],
}
POSTPROCESSOR = {
    "name": "policy_postprocessor",
    "steps": [
        {
            "registry_name": "unnormalizer_processor",
            "config": {"eps": 1e-08},
            "state_file": "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
        }
    ],
}
# Relative path -> bytes, every file `vla_dataset.processor_files` must name.
PROCESSOR_FILES: dict[str, bytes] = {
    "policy_preprocessor.json": json.dumps(PREPROCESSOR).encode(),
    "policy_preprocessor_step_2_normalizer_processor.safetensors": b"pre-stats",
    "policy_postprocessor.json": json.dumps(POSTPROCESSOR).encode(),
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors": b"post-stats",
    "tokenizer/tokenizer.json": b'{"model": "bpe"}',
    "tokenizer/tokenizer_config.json": b'{"model_max_length": 48}',
    "tokenizer/special/added_tokens.json": b"{}",
}


def write_processors(policy_dir: Path) -> list[str]:
    """Write `PROCESSOR_FILES` under `policy_dir`; their relative paths, sorted."""
    for name, data in PROCESSOR_FILES.items():
        path = policy_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return sorted(PROCESSOR_FILES)


SNAPSHOT_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"


def hub_snapshot(cache: Path, files: dict[str, bytes], repo: str = "lerobot/smolvla_base") -> Path:
    """`files` laid out as huggingface_hub's cache holds a model: each file's bytes once in
    `models--<org>--<name>/blobs/<sha256>`, and the snapshot folder
    `models--<org>--<name>/snapshots/<revision>` holding each as a relative link to its blob.
    Returns the snapshot folder."""
    import hashlib
    import os

    repo_dir = cache / ("models--" + repo.replace("/", "--"))
    snapshot = repo_dir / "snapshots" / SNAPSHOT_REVISION
    (repo_dir / "blobs").mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        blob = repo_dir / "blobs" / hashlib.sha256(data).hexdigest()
        blob.write_bytes(data)
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(blob, link.parent))
    return snapshot


def shared_blob_snapshot(cache: Path, files: dict[str, bytes]) -> Path:
    """`hub_snapshot`, with each blob moved on into huggingface_hub 2.6.0's cache-wide store
    (`<cache>/blobs/<2 hex>/<hash>`, utils/_shared_blobs.py:14-19), the repo's `blobs/<etag>`
    left as a relative link to it, as that version stores a Xet file."""
    import os

    snapshot = hub_snapshot(cache, files)
    repo_blobs = snapshot.parent.parent / "blobs"
    for blob in list(repo_blobs.iterdir()):
        shared = cache / "blobs" / blob.name[:2] / blob.name
        shared.parent.mkdir(parents=True, exist_ok=True)
        blob.rename(shared)
        blob.symlink_to(os.path.relpath(shared, blob.parent))
    return snapshot
