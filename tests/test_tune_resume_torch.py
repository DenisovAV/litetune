"""A stopped and resumed LoRA run against an uninterrupted one, on real torch.

Opt-in and slow-ish (tens of seconds): it needs an interpreter with the
training environment's torch, transformers and peft, named by
`LITETUNE_TRAIN_PYTHON` -- for instance the one `litetune tune` provisioned,
`<env cache>/train-*/bin/python`. It downloads nothing: the model is a
two-layer Qwen2 with random weights and the tokenizer a word-level one, both
built here from the training rows.

The claim it checks is the one `test_tune`'s stub tests cannot: that on the
CPU in float32 the real optimiser, the real LoRA dropout and the real
generators come back from a checkpoint exactly, so the resumed run's adapter
and merged weights equal the uninterrupted run's bit for bit.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from litetune.prompt_mode import PromptMode
from litetune.storage import hash_file
from litetune.tune import _TRAIN_SCRIPT, TuneRequest, checkpoint_manifest, read_checkpoint

TRAIN_PYTHON = os.environ.get("LITETUNE_TRAIN_PYTHON")

pytestmark = pytest.mark.skipif(
    not TRAIN_PYTHON, reason="LITETUNE_TRAIN_PYTHON names no interpreter with the training stack"
)

_BUILD = r"""
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

data, out = Path(sys.argv[1]), Path(sys.argv[2])
split = pre_tokenizers.WhitespaceSplit()
words = set()
for line in data.read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    for text in (row["prompt"], row["completion"]):
        words.update(piece for piece, _ in split.pre_tokenize_str(text))
vocab = {"[UNK]": 0, "<pad>": 1, "<eos>": 2}
for word in sorted(words):
    vocab[word] = len(vocab)
backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
backend.pre_tokenizer = split
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=backend, unk_token="[UNK]", pad_token="<pad>", eos_token="<eos>"
)
tokenizer.save_pretrained(out)
torch.manual_seed(0)
config = Qwen2Config(
    vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    pad_token_id=1, eos_token_id=2, bos_token_id=2, tie_word_embeddings=True,
)
Qwen2ForCausalLM(config).save_pretrained(out)
"""

# Kills the training script during its `LITETUNE_CRASH_AT`-th optimiser step,
# after the step's backward and before its update, as a crash or a kill does.
_CRASH = r"""
import os
import runpy
import sys

import torch

crash_at = int(os.environ["LITETUNE_CRASH_AT"])
calls = [0]
step = torch.optim.AdamW.step


def stopping_step(self, *args, **kwargs):
    calls[0] += 1
    if calls[0] == crash_at:
        os._exit(9)
    return step(self, *args, **kwargs)


torch.optim.AdamW.step = stopping_step
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""

_COMPARE = r"""
import json
import sys

from safetensors.torch import load_file

first, second = load_file(sys.argv[1]), load_file(sys.argv[2])
print(json.dumps({
    "names": sorted(first) == sorted(second),
    "tensors": len(first),
    "differ": sorted(n for n in first if n in second and not first[n].equal(second[n])),
    "max_abs": max(
        (float((first[n] - second[n]).abs().max()) for n in first if n in second), default=0.0
    ),
}))
"""


def _env(tmp_path: Path) -> dict[str, str]:
    scratch = tmp_path / "tmp"
    scratch.mkdir(exist_ok=True)
    return {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        # torch makes a temporary directory on import.
        "TMPDIR": str(scratch),
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def _rows(path: Path) -> Path:
    path.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"<start_of_turn>user\nset colour swatch{i} on panel {i % 3}"
                    "<end_of_turn>\n<start_of_turn>model\n",
                    "completion": f"colour swatch{i} panel {i % 3} done",
                    "source_line": i + 1,
                }
            )
            + "\n"
            for i in range(24)
        ),
        encoding="utf-8",
    )
    return path


def _run(
    request: TuneRequest, tmp_path: Path, every: int, crash_at: int | None = None
) -> subprocess.CompletedProcess:
    request.output_dir.mkdir(parents=True, exist_ok=True)
    script = request.output_dir / "train_script.py"
    script.write_text(_TRAIN_SCRIPT, encoding="utf-8")
    spec = request.config(request.output_dir / "metrics.json", device="cpu")
    spec["checkpoint"]["manifest"] = checkpoint_manifest(spec, hash_file(request.data))
    spec["checkpoint"]["every"] = every
    config = request.output_dir / "train_config.json"
    config.write_text(json.dumps(spec), encoding="utf-8")
    argv = [str(TRAIN_PYTHON), str(script), str(config)]
    env = _env(tmp_path)
    if crash_at is not None:
        crash = tmp_path / "crash.py"
        crash.write_text(_CRASH, encoding="utf-8")
        argv = [str(TRAIN_PYTHON), str(crash), str(script), str(config)]
        env["LITETUNE_CRASH_AT"] = str(crash_at)
    return subprocess.run(argv, capture_output=True, text=True, env=env, timeout=600)


def _compare(tmp_path: Path, first: Path, second: Path) -> dict:
    compare = tmp_path / "compare.py"
    compare.write_text(_COMPARE, encoding="utf-8")
    proc = subprocess.run(
        [str(TRAIN_PYTHON), str(compare), str(first), str(second)],
        capture_output=True,
        text=True,
        env=_env(tmp_path),
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.parametrize(
    ("crash_at", "resumed_from"),
    [
        # 24 rows in batches of 4: six steps an epoch, twelve in all, and a
        # step checkpoint every four. Killed during step 9, it resumes after
        # step 8, part way into the second epoch.
        pytest.param(9, 8, id="mid-epoch"),
        # Killed during step 7, the second epoch's first: it resumes from the
        # first epoch's end, and the second epoch's shuffle draws from the
        # restored Python generator.
        pytest.param(7, 6, id="epoch-end"),
    ],
)
def test_a_resumed_lora_run_trains_the_same_weights_bit_for_bit(tmp_path, crash_at, resumed_from):
    data = _rows(tmp_path / "train.jsonl")
    base = tmp_path / "base"
    build = tmp_path / "build.py"
    build.write_text(_BUILD, encoding="utf-8")
    proc = subprocess.run(
        [str(TRAIN_PYTHON), str(build), str(data), str(base)],
        capture_output=True,
        text=True,
        env=_env(tmp_path),
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr

    def request(name: str, resume: bool = False) -> TuneRequest:
        return TuneRequest(
            model=str(base),
            data=data,
            output_dir=tmp_path / name,
            method="lora",
            epochs=2,
            batch_size=4,
            max_seq_length=64,
            dtype="float32",
            prompt_mode=PromptMode.PRERENDERED,
            resume=resume,
        )

    # LoRA dropout draws from torch's generator throughout.
    whole = request("whole")
    proc = _run(whole, tmp_path, every=4)
    assert proc.returncode == 0, proc.stderr

    stopped = request("stopped")
    proc = _run(stopped, tmp_path, every=4, crash_at=crash_at)
    assert proc.returncode == 9, proc.stderr
    assert read_checkpoint(stopped.checkpoint_dir).step == resumed_from
    proc = _run(request("stopped", resume=True), tmp_path, every=4)
    assert proc.returncode == 0, proc.stderr

    for relative in ("adapter/adapter_model.safetensors", "model/model.safetensors"):
        compared = _compare(tmp_path, whole.output_dir / relative, stopped.output_dir / relative)
        assert compared["names"], relative
        assert compared["differ"] == [], (relative, compared)
        assert compared["max_abs"] == 0.0
    first = json.loads((whole.output_dir / "metrics.json").read_text(encoding="utf-8"))
    second = json.loads((stopped.output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert second["epochs"] == first["epochs"]
    assert second["resumed_at_steps"] == [resumed_from]
