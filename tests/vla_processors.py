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
