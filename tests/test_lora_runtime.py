"""Parity of MLP LoRA slots on a real LiteRT-LM: a guard on undocumented runtime behaviour.

MLP slots (`lora.MLP_SLOT_OFFSETS`) are bound because LiteRT-LM v0.20.0 and v0.21.0 match
LoRA inputs by name and byte size only. Nothing documents that, so a runtime
release could stop doing it -- and a slot it stopped binding would be zero-filled
and the model would still answer, as the attention-only one. This test scores
the same rows on a merged float32 bundle and on a float32 base with MLP slots
plus the adapter, and fails when they part.

It needs real bundles and a provisioned runtime environment, so it runs only
when `LITETUNE_LORA_PARITY` names a JSON file with the arguments of
`scripts/lora_parity.py` (`merged`, `base`, `lora_file`, `reference`, `data`).
Run it on every runtime pin change.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SPEC = os.environ.get("LITETUNE_LORA_PARITY")
TOLERANCE_NATS = 1e-3

pytestmark = pytest.mark.skipif(not SPEC, reason="LITETUNE_LORA_PARITY names no parity spec")


def test_mlp_slots_are_bound_by_this_runtime(tmp_path):
    assert SPEC is not None
    spec = json.loads(Path(SPEC).read_text(encoding="utf-8"))
    out = tmp_path / "parity.json"
    script = Path(__file__).resolve().parents[1] / "scripts" / "lora_parity.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--merged",
            spec["merged"],
            "--base",
            spec["base"],
            "--lora-file",
            spec["lora_file"],
            "--reference",
            spec["reference"],
            "--data",
            spec["data"],
            "--rows",
            str(spec.get("rows", 20)),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["max_token_nats"] < TOLERANCE_NATS, result
    assert result["top_option_agreement"] == 1.0, result
