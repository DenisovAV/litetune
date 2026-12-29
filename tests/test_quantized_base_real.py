"""The 4-bit size probe against transformers' own 4-bit load, skipped unless one is named.

`test_quantized_base.py` runs the probe over stand-ins for torch and transformers. This runs
it with the real ones and compares what it puts in the 4 bits with what transformers'
bitsandbytes quantizer replaces, for a model of each family `tune` may hold in 4 bits, built
from a default config on torch's meta device: no weight is read or downloaded.

- `LITETUNE_QLORA_PYTHON`: an interpreter with torch, transformers and bitsandbytes, such as
  the `train-qlora` stage environment's.

    LITETUNE_QLORA_PYTHON=~/.cache/litetune/envs/train-qlora-<hash>/bin/python \
        pytest tests/test_quantized_base_real.py
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from litetune import models
from litetune.quantized_base import SIZE_PROBE
from litetune.tune import picture_skip_modules

PYTHON = os.environ.get("LITETUNE_QLORA_PYTHON")
pytestmark = pytest.mark.skipif(
    not PYTHON, reason="LITETUNE_QLORA_PYTHON names no interpreter with transformers"
)
TIMEOUT_S = 600

# A model id litetune knows for each family, and a config of its architecture: a transformers
# config class, the sub-configs given by their classes, and other settings. Defaults, which on
# the meta device cost nothing, with the towers a Gemma 4 checkpoint has: 31B's pictures,
# E2B's pictures and audio.
TIED = {"tie_word_embeddings": True}
FAMILIES = {
    "Qwen/Qwen3-0.6B": ("Qwen3Config", {}, TIED),
    "Qwen/Qwen2.5-0.5B-Instruct": ("Qwen2Config", {}, TIED),
    "Qwen/Qwen3.5-0.8B": ("Qwen3_5Config", {}, {}),
    "LiquidAI/LFM2.5-350M": ("Lfm2Config", {}, {}),
    "google/gemma-3-270m-it": ("Gemma3TextConfig", {}, {}),
    "ibm-granite/granite-4.1-3b": ("GraniteConfig", {}, {}),
    "openbmb/MiniCPM5-1B": ("LlamaConfig", {}, {}),
    "google/gemma-4-31B-it": ("Gemma4Config", {"vision_config": "Gemma4VisionConfig"}, {}),
    "google/gemma-4-E2B-it": (
        "Gemma4Config",
        {"vision_config": "Gemma4VisionConfig", "audio_config": "Gemma4AudioConfig"},
        {},
    ),
    "LiquidAI/LFM2.5-VL-450M": ("Lfm2VlConfig", {}, {}),
    "OpenGVLab/InternVL3-1B-hf": ("InternVLConfig", {}, {}),
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": ("SmolVLMConfig", {}, {}),
}
PICTURES = (
    "google/gemma-4-31B-it",
    "google/gemma-4-E2B-it",
    "LiquidAI/LFM2.5-VL-450M",
    "OpenGVLab/InternVL3-1B-hf",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
)
CASES = [(model, False) for model in FAMILIES] + [(model, True) for model in PICTURES]

# Writes each config, then builds each case's model as `from_pretrained` does up to its
# weights (modeling_utils.py:4435-4447 in transformers 5.27.1: the class `from_pretrained`
# resolves, under `get_init_context`, then the quantizer's `preprocess_model`), ties it as the
# load does after, and counts what bitsandbytes holds in 4 bits, the linear weights it leaves
# whole, and every parameter once.
_REFERENCE = r"""
import copy, json, sys

import bitsandbytes as bnb
import torch
import transformers
from transformers import AutoConfig, BitsAndBytesConfig
from transformers.models.auto.auto_factory import _get_model_class
from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
from transformers.utils.generic import ContextManagers

configs, cases = json.loads(sys.argv[1]), json.loads(sys.argv[2])
for folder, (kind, parts, settings) in configs.items():
    parts = {key: getattr(transformers, part)() for key, part in parts.items()}
    getattr(transformers, kind)(**parts, **settings).save_pretrained(folder)
answers = []
for folder, auto, skip in cases:
    config = AutoConfig.from_pretrained(folder)
    cls = _get_model_class(config, getattr(transformers, auto)._model_mapping)
    if cls.config_class == config.sub_configs.get("text_config", None):
        config = config.get_text_config()
    quantizer = Bnb4BitHfQuantizer(BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        **({"llm_int8_skip_modules": skip} if skip else {}),
    ))
    with ContextManagers(cls.get_init_context(torch.bfloat16, True, False, None, config)):
        model = cls(copy.deepcopy(config))
        quantizer.preprocess_model(model=model, dtype=torch.bfloat16, device_map={"": 0})
    model.tie_weights()
    four_bit = {
        name: module.in_features * module.out_features
        for name, module in model.named_modules()
        if isinstance(module, bnb.nn.Linear4bit)
    }
    total = kept = 0
    seen = set()
    for name, module in model.named_modules():
        for key, parameter in module.named_parameters(recurse=False):
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            if name in four_bit and key == "weight":
                total += four_bit[name]
                continue
            total += parameter.numel()
            if type(module) is torch.nn.Linear and key == "weight":
                kept += parameter.numel()
    answers.append(
        {"four_bit": sum(four_bit.values()), "kept": kept, "total": total, "class": cls.__name__}
    )
print(json.dumps(answers))
"""


def _case(model: str, pictures: bool) -> tuple[str, str, list[str]]:
    rules = models.identify(model)
    assert rules is not None, model
    auto = rules.auto_model or "AutoModelForCausalLM"
    return auto, model.replace("/", "--"), list(picture_skip_modules(model)) if pictures else []


def _run(args: list[str]) -> str:
    proc = subprocess.run(
        [str(PYTHON), *args],
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return proc.stdout.strip().splitlines()[-1]


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    root = tmp_path_factory.mktemp("configs")
    configs = {str(root / model.replace("/", "--")): made for model, made in FAMILIES.items()}
    cases = []
    for model, pictures in CASES:
        auto, folder, skip = _case(model, pictures)
        cases.append([str(root / folder), auto, skip])
    answers = json.loads(_run(["-c", _REFERENCE, json.dumps(configs), json.dumps(cases)]))
    return root, dict(zip(CASES, answers, strict=True))


@pytest.mark.parametrize(("model", "pictures"), CASES)
def test_the_probe_puts_in_4_bits_what_transformers_4_bit_load_does(reference, model, pictures):
    root, answers = reference
    auto, folder, skip = _case(model, pictures)
    probed = json.loads(_run(["-c", SIZE_PROBE, str(root / folder), "", json.dumps(skip), auto]))
    loaded = answers[(model, pictures)]
    assert probed["linear_parameters"] == loaded["four_bit"], loaded["class"]
    assert probed["kept_whole_parameters"] == loaded["kept"]
    assert probed["linear_parameters"] + probed["other_parameters"] == loaded["total"]
