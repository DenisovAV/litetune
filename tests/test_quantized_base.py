"""QLoRA: when `tune` holds the base in 4 bits, and what the script merges into.

torch and bitsandbytes are not installed here. The decision is pure and is tested on
the sizes of bases it was measured or refused on; the size probe and the training
script run as processes over stand-ins for torch, transformers, peft and
bitsandbytes, which show what they do and not what those compute.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_prompt_mode import _checkpoint, _verify
from test_tune import (  # noqa: F401  # noqa: F401
    _STUB_PEFT,
    bare_train_data,
    request_for,
    run_real_script,
    stub_env,
    stub_log,
    train_data,
    trainer,
)
from test_tune import _STUB_TRANSFORMERS as _STUB_TRANSFORMERS_SCRIPT

from litetune import envs, quantized_base
from litetune.checks import Outcome
from litetune.events import EventStream
from litetune.prompt_mode import PromptMode
from litetune.quantized_base import (
    QUANTIZATION,
    QUANTIZED_BASE_CHECK,
    QUANTIZED_BASE_SOURCE,
    BaseSize,
    decide,
    read_size,
)
from litetune.tune import (
    LIGHTER_MPS_DTYPE_SOURCE,
    QUANTIZED_MPS_DTYPE_SOURCE,
    TuneError,
    run_tune,
)

# An A100 40GB's memory, as torch reported it to the 31B run of 2026-12-19.
A100_40GB = 42_404_806_656
A100_80GB = 2 * A100_40GB
GIB = 2**30
# `torch.mps.recommended_max_memory()` on a 64 GiB Mac mini, torch 2.15.0 (2026-12-26).
MAC_64GB = 55_662_788_608


def mac(linear: float, other: float, largest: float, gpu: int = MAC_64GB, **kwargs) -> BaseSize:
    """A base as the probe reads it on Apple's GPU: `gpu` is Metal's recommended set."""
    return BaseSize(int(linear), int(other), int(largest), gpu, gpu="mps", **kwargs)


def size(linear: float, other: float, largest: float, gpu: int = A100_40GB, **kwargs) -> BaseSize:
    return BaseSize(int(linear), int(other), int(largest), gpu, **kwargs)


def experts(gpu: int = A100_40GB) -> BaseSize:
    linear, other, largest = GEMMA4_26B_A4B
    return size(linear, other, largest, gpu, expert_parameters=int(22.8e9))


# Linear parameters, the others, and the largest tensor among them, as the probe counts
# them on transformers 5.16.1.
QWEN3_8B = (6_945_767_424, 1_244_967_936, 622_329_856)
GEMMA4_E2B = (2.337e9, 2.768e9, 2.349e9)
GEMMA3_270M = (100e6, 168e6, 167.8e6)
GEMMA4_31B = (29.839e9, 1.434e9, 1.409e9)
GEMMA4_26B_A4B = (2.205e9, 23.601e9, 0.738e9)


# -- the decision --------------------------------------------------------------


def test_auto_keeps_bfloat16_wherever_the_base_fits():
    """4 bits scored lower where both fitted, so fitting is the whole question."""
    decision = decide("auto", size(*QWEN3_8B))
    assert not decision.quantized and decision.refusal is None
    assert decision.as_dict()["base"] == "bfloat16"
    assert decision.as_dict()["quantization"] is None


def test_auto_takes_4_bits_for_a_base_whose_weights_do_not_fit():
    decision = decide("auto", size(*GEMMA4_31B))
    assert decision.quantized and decision.refusal is None
    assert "58.3 GiB" in decision.reason and "39.5 GiB" in decision.reason
    assert decision.as_dict()["base"] == "nf4"


def test_the_same_base_is_not_quantized_on_a_gpu_that_holds_it():
    assert not decide("auto", size(*GEMMA4_31B, gpu=A100_80GB)).quantized


def test_what_4_bits_need_is_what_torch_had_allocated_when_training_began():
    """9.15 GiB on Qwen3-8B and 22.34 on Gemma 4 31B (2026-12-18)."""
    assert size(*QWEN3_8B).needed_in_nf4 / GIB == pytest.approx(9.15, abs=0.03)
    assert size(*GEMMA4_31B).needed_in_nf4 / GIB == pytest.approx(22.34, abs=0.04)


def test_on_mps_nf4_that_does_not_fit_is_told_what_does():
    """Mostly embeddings: fits in bfloat16 and in neither float32 nor 4 bits, whose
    embeddings are held in float32. The refusal is about the run's own dtype."""
    decision = decide("nf4", mac(*GEMMA4_E2B, 14 * GIB), plain_dtype="float32")
    assert decision.refusal is not None
    assert decision.refusal.endswith("Train on a GPU with more memory, or a smaller base")
    # CUDA, where the run trains in bfloat16, which fits: leave nf4 out.
    on_cuda = decide("nf4", size(*GEMMA4_E2B, 14 * GIB))
    assert on_cuda.refusal.endswith("It fits in bfloat16: leave --quantized-base nf4 out")


def test_training_in_4_bits_holds_the_largest_layer_dequantized_besides():
    """Each 4-bit layer is dequantized to a whole bfloat16 weight for its matmul, one at a
    time, on CUDA and mps alike: the largest one is counted once, not the sum."""
    # A base whose step, not its float32 conversion, is the larger need.
    linear, other, largest = 3e9, 200e6, 100e6
    widest = 5376 * 21504
    without = size(linear, other, largest)
    with_layer = size(linear, other, largest, largest_linear=widest)
    held = linear * (4 + 0.127) / 8 + other * 4
    assert without.needed_in_nf4 == int(held + GIB)
    assert with_layer.needed_in_nf4 == int(held + GIB + widest * 2)
    assert with_layer.as_dict()["needed_in_nf4"] == with_layer.needed_in_nf4
    # On mps the layer is dequantized in PyTorch: a float32 lookup, a float32 product and the
    # bfloat16 result, 10 bytes a parameter at once.
    on_mac = mac(linear, other, largest, largest_linear=widest)
    assert on_mac.needed_in_nf4 == int(held + GIB + widest * 10)
    # Where the conversion of the largest unquantized tensor is the larger, it still decides.
    big_other = size(linear, other, 1e9, largest_linear=widest)
    assert big_other.needed_in_nf4 == int(held + 1e9 * 2)


def test_on_mps_the_base_is_measured_in_the_dtype_the_run_would_train_in():
    """mps trains in float32 unless declared: float32 if it fits Metal's working set, else
    bfloat16 if that does, and 4 bits only when neither does."""
    large = mac(*QWEN3_8B, 40 * GIB, ram_bytes=64 * GIB)
    whole = decide("auto", large, plain_dtype="float32")
    assert not whole.quantized and whole.plain_dtype == "float32"
    assert whole.reason.startswith("float32 fits: its weights take 30.5 GiB in float32")
    smaller = mac(*QWEN3_8B, 24 * GIB, ram_bytes=32 * GIB)
    lighter = decide("auto", smaller, plain_dtype="float32")
    assert not lighter.quantized and lighter.refusal is None
    assert lighter.plain_dtype == "bfloat16" and lighter.as_dict()["base"] == "bfloat16"
    assert lighter.reason == (
        "float32 does not fit and bfloat16 does, so it is loaded in bfloat16, not in 4 bits: "
        "its weights take 30.5 GiB in float32 and 15.3 GiB in bfloat16, and Metal recommends "
        "at most 24.0 GiB for this Mac's GPU"
    )
    assert lighter.size.plain_dtype == "bfloat16"
    # The float32 figure that decided it is on record beside the reason.
    assert lighter.size.as_dict()["needed_in_float32"] == whole.size.plain_bytes + GIB
    assert lighter.size.as_dict()["needed_in_float32"] > smaller.gpu_total_bytes
    assert lighter.size.as_dict()["needed_plain"] == lighter.size.plain_bytes + GIB
    # Asked for, 4 bits are still what was asked; and a 4-bit checkpoint resumes in them.
    assert decide("nf4", smaller, plain_dtype="float32").quantized
    assert decide("auto", smaller, resumed=True, plain_dtype="float32").quantized
    smallest = mac(*QWEN3_8B, 16 * GIB, ram_bytes=32 * GIB)
    in_float32 = decide("auto", smallest, plain_dtype="float32")
    assert in_float32.quantized
    assert in_float32.reason == (
        "float32 does not fit: its weights take 30.5 GiB in float32 and Metal recommends at "
        "most 16.0 GiB for this Mac's GPU"
    )
    assert in_float32.size.plain_dtype == "float32"
    # CUDA's rule is unchanged: bfloat16 or 4 bits.
    assert decide("auto", size(*QWEN3_8B, 16 * GIB)).quantized
    # Declared bfloat16 fits the same Mac whole, and stays whole.
    in_bfloat16 = decide("auto", smaller, plain_dtype="bfloat16")
    assert not in_bfloat16.quantized
    assert in_bfloat16.reason.startswith("bfloat16 fits: its weights take 15.3 GiB in bfloat16")


def test_on_mps_a_base_kept_whole_is_recorded_in_its_own_dtype():
    small = mac(*GEMMA3_270M, MAC_64GB)
    decision = decide("auto", small, plain_dtype="float32")
    assert decision.as_dict()["base"] == "float32"
    assert decision.as_dict()["size"]["gpu"] == "mps"
    assert decide("auto", None, "offline", plain_dtype="float32").reason.endswith(
        "so it is loaded in float32"
    )
    resumed = decide("auto", None, resumed=False, plain_dtype="float32")
    assert resumed.reason.endswith("a base held in float32")
    # And nothing about CUDA's records changes.
    assert decide("auto", size(*QWEN3_8B)).as_dict()["base"] == "bfloat16"


def test_gemma_4_31b_goes_into_4_bits_on_a_64_gb_mac():
    decision = decide("auto", mac(*GEMMA4_31B, MAC_64GB), "", None, "float32")
    assert decision.quantized and decision.refusal is None
    assert "116.5 GiB in float32" in decision.reason and "51.8 GiB" in decision.reason


def test_out_of_memory_advice_on_mps_compares_with_the_runs_own_dtype():
    """A base that 4 bits make larger than bfloat16 but smaller than float32."""
    mostly_embeddings = mac(*GEMMA4_E2B, MAC_64GB)
    in_bfloat16 = decide("auto", mostly_embeddings, plain_dtype="bfloat16")
    assert quantized_base.out_of_memory_advice(in_bfloat16) == ""
    in_float32 = decide("auto", mostly_embeddings, plain_dtype="float32")
    assert not in_float32.quantized
    assert "--quantized-base nf4" in quantized_base.out_of_memory_advice(in_float32)


@pytest.mark.parametrize("asked", ["auto", "nf4"])
def test_a_base_4_bits_does_not_shrink_is_refused_with_why(asked):
    """Gemma 4 26B-A4B ran out of memory loading on one and on two 40 GB GPUs."""
    decision = decide(asked, experts())
    assert not decision.quantized
    assert "45.0 GiB to load" in decision.refusal
    assert "22.8 of its 25.8 billion" in decision.refusal
    assert "experts" in decision.refusal
    assert "a GPU with more memory" in decision.refusal
    record = decision.as_dict()
    assert record["base"] is None and record["refusal"] == decision.refusal


def test_nf4_on_experts_that_fit_in_bfloat16_says_to_leave_it_out():
    big = experts(A100_80GB)
    assert not decide("auto", big).quantized and decide("auto", big).refusal is None
    assert "It fits in bfloat16: leave --quantized-base nf4 out" in decide("nf4", big).refusal


def test_a_base_too_large_at_4_bits_is_not_blamed_on_experts():
    assert "experts" not in decide("auto", size(200e9, 2e9, 1e9)).refusal
    # More embedding than linear layers, and no experts at all.
    embeddings = decide("auto", size(*GEMMA4_E2B, gpu=8 * GIB)).refusal
    assert "experts" not in embeddings and "2.8 of its 5.1 billion" in embeddings


def test_room_beside_the_weights_is_part_of_fitting():
    weights = int(1e9) * 2
    least = quantized_base.LEAST_WORKING_BYTES
    assert not decide("auto", size(1e9, 0, 0, gpu=weights + least)).quantized
    assert decide("auto", size(1e9, 0, 0, gpu=weights + least - 1)).quantized


@pytest.mark.parametrize("largest", [0.1e9, 1.2e9], ids=["a step's memory", "the conversion"])
def test_4_bits_are_refused_one_byte_below_what_they_need(largest):
    needed = size(30e9, 1.4e9, largest).needed_in_nf4
    assert decide("auto", size(30e9, 1.4e9, largest, gpu=needed)).quantized
    assert decide("auto", size(30e9, 1.4e9, largest, gpu=needed - 1)).refusal


def test_the_callers_choice_is_taken_either_way():
    assert decide("nf4", size(*QWEN3_8B)).quantized
    none = decide("none", size(*GEMMA4_31B))
    assert not none.quantized and none.refusal is None


def test_an_unread_size_changes_nothing_unless_4_bits_were_asked():
    auto = decide("auto", None, "offline")
    assert not auto.quantized and "offline" in auto.reason
    assert decide("nf4", None, "offline").quantized


def test_a_checkpoint_quantized_already_is_never_quantized_again():
    """`auto` leaves it to load as it did; `nf4` is refused, not dropped."""
    again = BaseSize(0, 0, 0, A100_40GB, quantized_already=True)
    assert decide("auto", again).refusal is None and not decide("auto", again).quantized
    assert "full-precision base" in decide("nf4", again).refusal
    assert decide("auto", again).as_dict()["base"] == "as stored"
    assert quantized_base.out_of_memory_advice(decide("auto", again)) == ""


@pytest.mark.parametrize("resumed", [True, False])
def test_auto_resumes_on_the_base_the_checkpoint_trained_on(resumed):
    """Whatever the GPU is now, and whether or not the size was read."""
    for seen in (size(*GEMMA4_31B), size(*GEMMA4_31B, gpu=A100_80GB), None):
        assert decide("auto", seen, resumed=resumed).quantized is resumed


def test_a_resumed_4_bit_run_is_still_refused_where_it_cannot_load():
    small = size(*GEMMA4_31B, gpu=16 * GIB)
    assert "does not fit this GPU in 4 bits" in decide("auto", small, resumed=True).refusal
    # Where bfloat16 fits, it is not trained in that instead, nor told to drop a flag
    # it was not given.
    refusal = decide("auto", size(*GEMMA4_E2B, gpu=12 * GIB), resumed=True).refusal
    assert "start a new run" in refusal and "--quantized-base" not in refusal


def test_what_the_caller_asks_outranks_the_checkpoint_resumed():
    """The manifest then refuses the resume, rather than the flag being dropped."""
    assert decide("nf4", size(*QWEN3_8B), resumed=False).quantized
    assert not decide("none", size(*GEMMA4_31B), resumed=True).quantized


def test_a_decision_is_not_both_taken_and_refused():
    with pytest.raises(ValueError):
        quantized_base.QuantizedBaseDecision(True, "auto", "x", refusal="y")


# -- what a run out of memory is told ------------------------------------------


def test_4_bits_are_offered_only_where_they_take_less():
    offered = quantized_base.out_of_memory_advice
    assert "nf4" in offered(decide("auto", size(*QWEN3_8B)))
    # Mostly embeddings, which 4 bits hold in float32.
    assert offered(decide("auto", size(*GEMMA3_270M))) == ""
    assert offered(decide("nf4", size(*QWEN3_8B))) == ""
    assert offered(None) == ""


def test_a_base_whose_size_was_not_read_may_be_what_did_not_fit():
    said = quantized_base.out_of_memory_advice(decide("auto", None, "offline"))
    assert "the base itself does not fit" in said and "offline" in said
    assert "the base itself does not fit" in quantized_base.out_of_memory_advice(
        decide("none", None)
    )


def test_the_merge_warning_is_for_a_machine_that_is_short():
    """Gemma 4 31B's merge held 60.6 GiB at its peak (2026-12-19), 58.2 GiB of them weights."""
    warn = quantized_base.merge_memory_warning
    assert "61.2 GiB" in warn(size(*GEMMA4_31B, ram_bytes=60 * GIB))
    assert warn(size(*GEMMA4_31B, ram_bytes=62 * GIB)) is None
    assert warn(size(*GEMMA4_31B)) is None and warn(None) is None


# -- reading the size ----------------------------------------------------------

_STUB_TORCH = """
import contextlib
where = []
@contextlib.contextmanager
def device(name):
    where.append(name); yield; where.pop()
class Parameter:
    def __init__(self, n): self.n = n
    def numel(self): return self.n
class nn:
    class Module: pass
    class Linear(Module): pass
class cuda:
    @staticmethod
    def is_available(): return GPU is not None
    @staticmethod
    def get_device_properties(i): return type("P", (), {"total_memory": GPU})
class backends:
    class mps:
        @staticmethod
        def is_available(): return MPS is not None
class mps:
    @staticmethod
    def recommended_max_memory(): return MPS
"""
_STUB_TRANSFORMERS = r"""
import sys, torch
def layer(kind, **parameters):
    made = kind()
    made.parameters = parameters
    made.named_parameters = lambda recurse: list(parameters.items())
    return made
class AutoConfig:
    @staticmethod
    def from_pretrained(model, revision=None):
        print("a banner before the answer")
        if model == "gone":
            raise OSError("no such model\n  and two lines\n  of advice")
        config, text = (type("Config", (), {})() for _ in range(2))
        config.asked = (model, revision)
        config.get_text_config = lambda decoder: text if decoder else None
        if model == "repack-text":
            text.quantization_config = {"quant_method": "bitsandbytes"}
        if model in ("repack", "unknown"):
            config.quantization_config = {
                "quant_method": "bitsandbytes" if model == "repack" else "custom"
            }
        return config
class Loaded:
    # What transformers' quantizer reads of a model: its parameters by full name, each once,
    # as torch's `named_parameters` gives them, its tied weights and its fp32 modules.
    all_tied_weights_keys = {}
    _keep_in_fp32_modules = set()
    ties = []
    def tie_weights(self):
        for module, parameter in self.ties:
            module.parameters["weight"] = parameter
    def get_output_embeddings(self): return self.head
    def named_parameters(self):
        seen = set()
        for path, module in self.named_modules():
            for name, parameter in module.named_parameters(recurse=False):
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield f"{path}.{name}", parameter
class Model(Loaded):
    def __init__(self, revision):
        P = torch.Parameter
        self.table = P(800)
        Linear, Module = torch.nn.Linear, torch.nn.Module
        # A head of its own until the model is tied, as transformers builds one.
        self.head = layer(Linear, weight=P(800 if revision == "tied" else 801))
        if revision == "tied":
            self.ties = [(self.head, self.table)]
            self.all_tied_weights_keys = {"lm_head.weight": "embed.weight"}
        if revision == "fp32":
            self._keep_in_fp32_modules = {"k"}
        self.parts = [
            layer(Module, weight=self.table),
            layer(Linear, weight=P(64), bias=P(8)),
            layer(Linear, weight=P(128)),
            layer(Module, down_proj=P(5000)),
            layer(type("Subclass", (Linear,), {}), weight=P(30)),
            self.head,
        ]
    def named_modules(self):
        names = ("embed", "q", "k", "layers.0.experts", "odd", "lm_head")
        return list(zip(names, self.parts, strict=True))
# Gemma 4's names, as `Gemma4ForConditionalGeneration` has them in transformers 5.27.1: the
# tower's layers wrap their `nn.Linear` as `.linear` (`Gemma4ClippableLinear`, modeling_gemma4.py
# :167-176), the embedder's projection is one (`Gemma4MultimodalEmbedder`, :2111-2124) and the
# last parameter before the head, and the head is tied to the token embeddings once the model
# is. Two names Gemma 4 does not have sit beside them: each holds a tower's name, but not as a
# module of its own.
class Gemma4(Loaded):
    def __init__(self):
        P = torch.Parameter
        Linear, Module = torch.nn.Linear, torch.nn.Module
        table = P(800)
        self.head = layer(Linear, weight=P(800))
        self.ties = [(self.head, table)]
        self.all_tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
        self.modules = [
            ("model", layer(Module)),
            ("model.language_model.embed_tokens", layer(Module, weight=table)),
            ("model.language_model.layers.0.self_attn.q_proj", layer(Linear, weight=P(64))),
            ("model.language_model.layers.0.mlp.down_proj", layer(Linear, weight=P(128))),
            ("model.language_model.vision_tower_gate", layer(Linear, weight=P(16))),
            ("model.vision_tower.encoder.layers.0.mlp.down_proj", layer(Module)),
            ("model.vision_tower.encoder.layers.0.mlp.down_proj.linear",
             layer(Linear, weight=P(900))),
            ("model.vision_tower.encoder.layers.0.self_attn.q_proj.linear",
             layer(Linear, weight=P(96))),
            ("model.embed_vision_norm", layer(Linear, weight=P(8))),
            ("model.embed_vision.embedding_projection", layer(Linear, weight=P(40))),
            ("lm_head", self.head),
        ]
    def named_modules(self): return list(self.modules)
# The three rules a name transformers keeps whole matches by (quantizers_utils.py:31-34), and
# transformers' own `Conv1D`, which its 4-bit load converts like `nn.Linear`.
class Named(Loaded):
    _keep_in_fp32_modules = ["gate"]
    def __init__(self):
        P = torch.Parameter
        Linear = torch.nn.Linear
        from transformers.pytorch_utils import Conv1D
        self.head = layer(Linear, weight=P(801))
        self.modules = [
            ("layers.0.mlp.up_proj", layer(Linear, weight=P(64))),
            ("layers.0.mlp.gate", layer(Linear, weight=P(32))),
            ("layers.0.mlp.gate_proj", layer(Linear, weight=P(16))),
            ("layers.1.mlp.down_proj", layer(Linear, weight=P(128))),
            ("layers.1.attn.c_attn", layer(Conv1D, weight=P(24), bias=P(6))),
            ("lm_head", self.head),
        ]
    def named_modules(self): return list(self.modules)
def build(config):
    assert torch.where == ["meta"], "built with real memory"
    model = {"gemma4": Gemma4, "names": Named}.get(config.asked[0])
    model = model() if model else Model(config.asked[1])
    # As `PreTrainedModel._from_config` does, unless `no_tie_weights` turned it off.
    model.tie_weights()
    return model
class AutoModelForCausalLM:
    @staticmethod
    def from_config(config):
        if config.asked[0] == "vlm":
            raise ValueError("Unrecognized configuration class for AutoModelForCausalLM.")
        return build(config)
class AutoModelForImageTextToText:
    @staticmethod
    def from_config(config): return build(config)
"""
_STUB_QUANTIZERS = """
class AutoHfQuantizer:
    @staticmethod
    def supports_quant_method(stored): return stored["quant_method"] == "bitsandbytes"
"""
# As transformers 5.27.1 has them, quantizers/base.py:38-62 and :260-280.
_STUB_QUANTIZERS_BASE = r"""
def get_keys_to_not_convert(model) -> list:
    tied_keys = set()
    if len(model.all_tied_weights_keys) > 0:
        tied = model.all_tied_weights_keys
        tied_keys = set(tied.values()) | set(tied.keys())
    last_module_key = {list(model.named_parameters())[-1][0]}
    output_emb_module = model.get_output_embeddings()
    output_emb_keys = {
        name
        for name, module in model.named_modules()
        if output_emb_module is not None and id(module) == id(output_emb_module)
    }
    modules_to_not_convert = tied_keys | last_module_key | output_emb_keys
    modules_to_not_convert = list({k.removesuffix(".weight") for k in modules_to_not_convert})
    return list(modules_to_not_convert)
class HfQuantizer:
    @staticmethod
    def get_modules_to_not_convert(
        model, skip_modules=None, keep_in_fp32_modules=None, add_default_skips=False
    ):
        if skip_modules is None or add_default_skips:
            modules_to_not_convert = get_keys_to_not_convert(model)
        else:
            modules_to_not_convert = []
        if skip_modules is not None:
            modules_to_not_convert.extend(skip_modules)
        if keep_in_fp32_modules is not None:
            modules_to_not_convert.extend(keep_in_fp32_modules)
        modules_to_not_convert = list(set(modules_to_not_convert))
        return modules_to_not_convert
"""
# As transformers 5.27.1 has it, initialization.py:290-305: tying turned off while it holds.
_STUB_INITIALIZATION = """
import contextlib
@contextlib.contextmanager
def no_tie_weights():
    from transformers import Loaded
    original = Loaded.tie_weights
    Loaded.tie_weights = lambda self: None
    try:
        yield
    finally:
        Loaded.tie_weights = original
"""
_STUB_PYTORCH_UTILS = """
import torch
class Conv1D(torch.nn.Module): pass
"""
# transformers 5.27.1's own, quantizers/quantizers_utils.py:26-37.
_STUB_QUANTIZERS_UTILS = r"""
import re
def should_convert_module(full_name, patterns=None):
    if patterns is None:
        return True
    boundary = r"(?:(?<=\.)|(?=\.|$))"
    return not any(
        re.match(rf"(?:{key}){boundary}", full_name) or full_name.endswith(key) for key in patterns
    )
"""


class ProbeEnv:
    """Runs the probe with this interpreter over stand-ins for torch and transformers."""

    def __init__(self, root: Path, gpu: int | None = A100_40GB, mps: int | None = None):
        self.stub = root / "stub"
        self.stub.mkdir(parents=True)
        (self.stub / "torch.py").write_text(
            f"GPU = {gpu}\nMPS = {mps}\n{_STUB_TORCH}", encoding="utf-8"
        )
        package = self.stub / "transformers"
        (package / "quantizers").mkdir(parents=True)
        (package / "__init__.py").write_text(_STUB_TRANSFORMERS, encoding="utf-8")
        (package / "initialization.py").write_text(_STUB_INITIALIZATION, encoding="utf-8")
        (package / "pytorch_utils.py").write_text(_STUB_PYTORCH_UTILS, encoding="utf-8")
        (package / "quantizers" / "__init__.py").write_text("", encoding="utf-8")
        (package / "quantizers" / "auto.py").write_text(_STUB_QUANTIZERS, encoding="utf-8")
        (package / "quantizers" / "base.py").write_text(_STUB_QUANTIZERS_BASE, encoding="utf-8")
        (package / "quantizers" / "quantizers_utils.py").write_text(
            _STUB_QUANTIZERS_UTILS, encoding="utf-8"
        )

    def run(self, args, timeout=None):
        return subprocess.run(
            [sys.executable, *args[1:]],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONPATH": str(self.stub)},
        )


def test_the_probe_sorts_parameters_by_what_4_bits_does_to_them(tmp_path):
    read, why = read_size(ProbeEnv(tmp_path), "org/model", None)

    assert why == ""
    # A linear layer's weight, and not its bias, nor experts in one tensor, nor the head,
    # which transformers keeps whole by default as the output layer and the last.
    assert read.linear_parameters == 64 + 128
    assert read.kept_whole_parameters == 801
    # Nor a subclass of one, which transformers leaves as it is.
    assert read.other_parameters == 800 + 8 + 5000 + 30 + 801
    assert read.expert_parameters == 5000
    assert read.largest_other == 5000
    # The largest of those linear weights, which training dequantizes whole.
    assert read.largest_linear == 128
    assert read.gpu_total_bytes == A100_40GB
    assert read.gpu == "cuda"
    assert not read.quantized_already
    assert read.ram_bytes and read.ram_bytes > 2**30


GEMMA4_SKIPPED = ("model.vision_tower", "model.embed_vision", "lm_head")


def test_the_probe_counts_what_a_picture_run_keeps_out_of_4_bits_as_held_whole(tmp_path):
    """The towers' linear layers, by Gemma 4's own names, stay in bfloat16 at load and
    float32 once peft prepares the base: counted with the others, never as 4-bit."""
    read, why = read_size(ProbeEnv(tmp_path), "gemma4", None, skip_modules=GEMMA4_SKIPPED)

    assert why == ""
    # A name that only holds a tower's, inside a module or past its end, is not the tower's.
    assert read.linear_parameters == 64 + 128 + 16 + 8
    assert read.kept_whole_parameters == 900 + 96 + 40
    assert read.other_parameters == 800 + 900 + 96 + 40
    # Converted to float32 one tensor at a time like any other, and never dequantized.
    assert read.largest_other == 900
    assert read.largest_linear == 128
    assert read.as_dict()["kept_whole_parameters"] == 900 + 96 + 40


def test_the_probe_of_a_text_run_keeps_what_transformers_keeps_whole_by_default(tmp_path):
    """With no list, transformers' own defaults: the tied weights, the output head, and the
    module of the model's last parameter, read of the model as `from_pretrained` builds it,
    untied, where the last parameter is the head's own. The embedder's projection, last
    before the head, goes into the 4 bits; the head, tied, counts once, as the table."""
    read, why = read_size(ProbeEnv(tmp_path), "gemma4", None)

    assert why == ""
    assert read.linear_parameters == 64 + 128 + 16 + 900 + 96 + 8 + 40
    assert read.kept_whole_parameters == 0
    assert read.other_parameters == 800
    assert read.largest_linear == 900


def test_the_probe_matches_names_by_suffix_and_as_a_pattern_and_converts_conv1d(tmp_path):
    """`gate` from the model's float32 modules keeps `layers.0.mlp.gate` whole by its end, and
    not `gate_proj`. transformers' `Conv1D` goes into the 4 bits; its bias does not."""
    read, why = read_size(ProbeEnv(tmp_path), "names", None)
    assert why == ""
    assert read.linear_parameters == 64 + 16 + 128 + 24
    assert read.kept_whole_parameters == 32 + 801
    assert read.other_parameters == 32 + 6 + 801

    # A name given as a pattern matches every module it describes, up to a module's end.
    pattern = r"layers\.\d\.mlp\.down_proj"
    read, why = read_size(ProbeEnv(tmp_path / "pattern"), "names", None, skip_modules=(pattern,))
    assert why == ""
    assert read.linear_parameters == 64 + 16 + 24 + 801
    assert read.kept_whole_parameters == 128 + 32


def test_the_probe_builds_the_model_with_the_class_the_run_loads_it_with(tmp_path):
    """A vision-language checkpoint `AutoModelForCausalLM` does not map is read at all only
    with the class the run names for it."""
    read, why = read_size(ProbeEnv(tmp_path), "vlm", None, auto_model="AutoModelForImageTextToText")
    assert why == "" and read.linear_parameters == 64 + 128
    read, why = read_size(ProbeEnv(tmp_path / "causal"), "vlm", None)
    assert read is None and why.startswith("ValueError: Unrecognized configuration class")


def test_a_list_of_modules_replaces_transformers_defaults_as_the_load_does(tmp_path):
    """Naming any module leaves out the defaults, the head among them: a list that does not
    name it puts it in the 4 bits, and the probe counts it so."""
    read, why = read_size(ProbeEnv(tmp_path), "org/model", None, skip_modules=("q",))
    assert why == ""
    assert read.linear_parameters == 128 + 801
    assert read.kept_whole_parameters == 64


def test_the_probe_keeps_the_models_float32_modules_whole(tmp_path):
    read, why = read_size(ProbeEnv(tmp_path), "org/model", "fp32")
    assert why == ""
    assert read.linear_parameters == 64
    assert read.kept_whole_parameters == 128 + 801


def test_the_probe_counts_a_tied_head_once_and_reads_the_revision_asked(tmp_path):
    read, _ = read_size(ProbeEnv(tmp_path), "org/model", "tied")
    assert read.other_parameters == 800 + 8 + 5000 + 30


def test_the_probe_says_when_the_checkpoint_is_quantized_already(tmp_path):
    read, why = read_size(ProbeEnv(tmp_path), "repack", None)
    assert read is not None and read.quantized_already, why
    read, why = read_size(ProbeEnv(tmp_path / "text"), "repack-text", None)
    assert read is not None and read.quantized_already, why
    # transformers skips a method it does not know and loads plain weights.
    read, why = read_size(ProbeEnv(tmp_path / "again"), "unknown", None)
    assert read is not None and not read.quantized_already, why


def test_a_base_that_cannot_be_read_is_reported_by_the_errors_own_line(tmp_path):
    read, why = read_size(ProbeEnv(tmp_path), "gone", None)
    assert read is None and why == "OSError: no such model"


def test_a_gpu_the_environment_cannot_see_is_said_so(tmp_path):
    read, why = read_size(ProbeEnv(tmp_path, gpu=None), "org/model", None)
    assert read is None and "no CUDA device and no MPS" in why


def test_on_a_mac_the_probe_reads_metals_recommended_working_set(tmp_path):
    read, why = read_size(ProbeEnv(tmp_path, gpu=None, mps=MAC_64GB), "org/model", None)
    assert why == ""
    assert (read.gpu_total_bytes, read.gpu) == (MAC_64GB, "mps")
    # CUDA first, where torch answers both.
    read, _ = read_size(ProbeEnv(tmp_path / "both", mps=MAC_64GB), "org/model", None)
    assert (read.gpu_total_bytes, read.gpu) == (A100_40GB, "cuda")


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr"),
    [(1, "", "killed"), (1, "", ""), (0, "", ""), (0, "a banner\n", ""), (0, "{}\n", "")],
)
def test_an_answer_that_cannot_be_used_is_no_size_and_says_why(returncode, stdout, stderr):
    env = SimpleNamespace(
        run=lambda args, timeout=None: subprocess.CompletedProcess(args, returncode, stdout, stderr)
    )
    read, why = read_size(env, "m", None)
    assert read is None and why


@pytest.mark.parametrize("error", [OSError("gone"), subprocess.TimeoutExpired("python", 180)])
def test_a_probe_that_does_not_run_is_no_size(error):
    def fail(args, timeout=None):
        raise error

    read, why = read_size(SimpleNamespace(run=fail), "m", None)
    assert read is None and why


# -- the merge -----------------------------------------------------------------


class Weight:
    dtype, device = "bf16", "cpu"

    def __init__(self, value, shape=(2, 2)):
        self.value, self.shape, self.data = value, shape, self

    def copy_(self, other):
        self.value = other.value

    def to(self, dtype, device):
        assert (dtype, device) == ("bf16", "cpu")
        return self


def _module(value, four_bit=True, shape=(2, 2)):
    return SimpleNamespace(weight=Weight(value, shape), four_bit=four_bit)


class RunRefused(Exception):
    pass


class Tree:
    def __init__(self, modules):
        self.modules = modules

    def named_modules(self):
        return list(self.modules.items())

    def get_submodule(self, name):
        return self.modules[name]


@pytest.fixture(scope="module")
def merge():
    # The script's own refusal type, which the spliced source raises.
    namespace: dict = {"RunRefused": RunRefused}
    exec(compile(QUANTIZED_BASE_SOURCE, "quantized_base_source.py", "exec"), namespace)

    def run(base, trained, container=None):
        return namespace["dequantize_into"](
            base, trained, container, lambda m: m.weight, lambda m: m.four_bit
        )

    return run


def test_the_merge_base_takes_the_weights_the_adapter_was_trained_against(merge):
    base = Tree({n: _module("own") for n in ("a.q_proj", "a.other", "a.norm")})
    trained = Tree(
        {
            # A layer peft adapted holds the 4-bit one inside; the wrapper is not one.
            "a.q_proj": _module("wrapper", four_bit=False),
            "a.q_proj.base_layer": _module("nf4-q"),
            "a.other": _module("nf4-other"),
            "a.norm": _module("float", four_bit=False),
        }
    )
    assert merge(base, trained) == ["a.q_proj", "a.other"]
    assert base.modules["a.q_proj"].weight.value == "nf4-q"
    assert base.modules["a.other"].weight.value == "nf4-other"
    assert base.modules["a.norm"].weight.value == "own"


def test_a_tower_that_took_no_part_in_training_keeps_its_own_weights(merge):
    names = ("model.language_model.q", "model.vision_tower.q", "model.xlanguage_model.q")
    base = Tree({n: _module("own") for n in names})
    merge(base, Tree({n: _module("nf4") for n in names}), "language_model")
    assert [base.modules[n].weight.value for n in names] == ["nf4", "own", "own"]


def test_a_merge_that_finds_nothing_or_another_shape_stops(merge):
    with pytest.raises(RunRefused, match="no 4-bit layer"):
        merge(Tree({}), Tree({"a": _module("x", four_bit=False)}))
    with pytest.raises(RunRefused, match="in the base"):
        merge(Tree({"a": _module("own")}), Tree({"a": _module("nf4", shape=(4, 4))}))


# -- the run -------------------------------------------------------------------


@pytest.fixture
def sized(trainer, monkeypatch):  # noqa: F811
    """The fake trainer on CUDA, answering the size probe with `sized.size`.

    `sized.ran_in` names the environment of every call, and a call into one that was
    not provisioned fails, as the real one does.
    """
    trainer.probe_device = "cuda"
    trainer.device = "cuda"
    state = SimpleNamespace(
        size=size(*GEMMA4_31B, ram_bytes=10**12), asked=[], classes=[], ran_in=[], trainer=trainer
    )

    def answer(env, model, revision, timeout=0, skip_modules=(), auto_model=None):
        state.asked.append((env.name, model, revision, tuple(skip_modules)))
        state.classes.append(auto_model)
        return state.size, "" if state.size else "offline"

    def run(self, args, timeout=3600, **kwargs):
        if not self.ready:
            raise FileNotFoundError(self.name)
        state.ran_in.append(self.name)
        return trainer(args, timeout=timeout, **kwargs)

    monkeypatch.setattr("litetune.tune.read_size", answer)
    monkeypatch.setattr(envs.StageEnv, "run", run)
    return state


@pytest.fixture
def on_mps(sized):
    """`sized` on Apple's GPU: the probe answers mps, the size is read against Metal's set."""
    sized.trainer.probe_device = "mps"
    sized.trainer.device = "mps"
    sized.size = mac(*GEMMA4_31B, MAC_64GB, ram_bytes=64 * GIB)
    return sized


@pytest.fixture
def lora(request_for, bare_train_data):  # noqa: F811
    def build(**kwargs):
        return request_for(
            **{
                "model": "Qwen/Qwen3-1.7B",
                "data": bare_train_data,
                "prompt_mode": PromptMode.RUNTIME_RENDERED,
                "method": "lora",
                **kwargs,
            }
        )

    return build


def the_check(result):
    return next((c for c in result.checks.checks if c.name == QUANTIZED_BASE_CHECK), None)


def said(result) -> bool:
    return any("QLoRA" in text for text in result.limitations)


def test_a_base_that_does_not_fit_trains_in_4_bits_and_says_so(sized, lora):
    result = run_tune(lora(revision="abc"))

    assert result.outcome is Outcome.PASSED
    assert sized.trainer.configs[0]["quantization"] == {
        "type": "nf4",
        "double_quant": True,
        "compute_dtype": "bfloat16",
    }
    # A run on text keeps nothing but the head out of the 4 bits, transformers' default.
    assert sized.asked == [("train", "Qwen/Qwen3-1.7B", "abc", ())]
    # Built as the run loads it, with transformers' default class for a text checkpoint.
    assert sized.classes == [None]
    assert sized.ran_in[-1] == "train-qlora"
    assert the_check(result).outcome is Outcome.PASSED
    report = result.as_dict()
    assert report["quantized_base_decision"]["base"] == "nf4"
    assert (
        report["quantized_base_decision"]["quantization"]
        == sized.trainer.configs[0]["quantization"]
    )
    assert report["request"]["quantized_base_asked"] == "auto"
    assert report["request"]["environment"]["name"] == "train-qlora"
    assert said(result)


def test_a_base_that_fits_trains_exactly_as_before(sized, lora):
    sized.size = size(*QWEN3_8B)
    result = run_tune(lora())

    assert "quantization" not in sized.trainer.configs[0]
    assert set(sized.ran_in) == {"train"}
    assert the_check(result) is None and not said(result)
    assert result.as_dict()["quantized_base_decision"]["base"] == "bfloat16"


def test_a_declared_bfloat16_is_asked_about_like_the_default(sized, lora):
    assert "quantization" in (run_tune(lora(dtype="bfloat16")) and sized.trainer.configs[0])
    assert lora(dtype="bfloat16", quantized_base="nf4").quantized_base == "nf4"


def test_a_base_that_cannot_fit_stops_before_training(sized, lora):
    sized.size = experts()
    result = run_tune(lora())

    assert sized.trainer.configs == []
    assert the_check(result).outcome is Outcome.UNCHECKED
    assert "mixture of experts" in the_check(result).detail
    assert result.as_dict()["quantized_base_decision"]["base"] is None
    assert not said(result)


def test_an_unread_size_leaves_the_run_as_it_was_and_is_reported(sized, lora):
    sized.size = None
    result = run_tune(lora())
    assert "quantization" not in sized.trainer.configs[0]
    assert any("was not checked" in text and "offline" in text for text in result.limitations)


@pytest.mark.parametrize(
    "kwargs",
    [{"method": "full"}, {"delivery": "adapter"}, {"dtype": "float32"}],
    ids=["full", "adapter", "float32"],
)
def test_runs_4_bits_was_not_measured_for_are_never_switched(sized, lora, kwargs):
    run_tune(lora(**kwargs))
    assert sized.asked == []
    (config,) = sized.trainer.configs
    assert "quantization" not in config


def test_none_is_not_asked_about(sized, lora):
    run_tune(lora(quantized_base="none"))
    assert sized.asked == []
    assert "quantization" not in sized.trainer.configs[0]


def test_nf4_is_taken_on_a_base_that_fits(sized, lora):
    sized.size = size(*QWEN3_8B)
    run_tune(lora(quantized_base="nf4"))
    assert "quantization" in sized.trainer.configs[0]
    assert set(sized.ran_in) == {"train-qlora"}


def test_nf4_on_a_quantized_checkpoint_stops_before_training(sized, lora):
    sized.size = BaseSize(0, 0, 0, A100_40GB, quantized_already=True)
    result = run_tune(lora(quantized_base="nf4"))
    assert sized.trainer.configs == []
    assert "full-precision base" in the_check(result).detail
    assert "quantization" not in (run_tune(lora()) and sized.trainer.configs[0])


@pytest.mark.parametrize("device", ["cpu", None])
def test_nf4_off_cuda_stops_before_training(sized, lora, device):
    sized.trainer.probe_device = device
    result = run_tune(lora(quantized_base="nf4"))
    assert sized.trainer.configs == []
    assert "needs CUDA" in the_check(result).detail


def test_nf4_with_the_device_set_to_cpu_is_refused_before_an_environment(sized, lora, monkeypatch):
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    result = run_tune(lora(quantized_base="nf4"))
    assert sized.ran_in == []
    assert "needs CUDA or Apple's GPU (mps)" in the_check(result).detail
    assert "this run's device is cpu" in the_check(result).detail


def test_on_mps_a_base_that_does_not_fit_trains_in_4_bits_in_bfloat16(on_mps, lora):
    result = run_tune(lora())

    assert result.outcome is Outcome.PASSED
    (config,) = on_mps.trainer.configs
    assert config["quantization"] == QUANTIZATION
    assert config["device"] == "mps"
    # bfloat16 as on CUDA, not mps's float32 default.
    assert (config["dtype"], config["dtype_source"]) == ("bfloat16", QUANTIZED_MPS_DTYPE_SOURCE)
    assert on_mps.ran_in[-1] == "train-qlora"
    assert on_mps.asked == [("train", "Qwen/Qwen3-1.7B", None, ())]
    record = result.as_dict()["quantized_base_decision"]
    assert record["base"] == "nf4"
    assert "in float32" in record["reason"] and "Metal recommends" in record["reason"]
    assert said(result)


def test_on_mps_a_base_that_fits_trains_exactly_as_before(on_mps, lora):
    on_mps.size = mac(*GEMMA3_270M, MAC_64GB)
    result = run_tune(lora())

    (config,) = on_mps.trainer.configs
    assert "quantization" not in config
    assert config["dtype"] == "float32"
    assert set(on_mps.ran_in) == {"train"}
    assert the_check(result) is None and not said(result)
    assert result.as_dict()["quantized_base_decision"]["base"] == "float32"


def test_on_mps_a_4_bit_base_past_this_runs_budget_is_said_before_the_run(
    on_mps, lora, monkeypatch
):
    """The fake Mac has 16 GiB available, so the budget is under 13 GiB: Gemma 4 31B in
    4 bits needs about 22 GiB. Said before the training script starts, not decided on."""
    events = EventStream(echo_json=False)
    heard: list[tuple[str, int]] = []
    note = events.note
    monkeypatch.setattr(
        events,
        "note",
        lambda text, **k: (heard.append((text, len(on_mps.trainer.configs))), note(text, **k)),
    )
    result = run_tune(lora(), events=events)
    assert on_mps.trainer.configs[0]["quantization"] == QUANTIZATION
    assert [n for text, n in heard if "may run out of memory" in text] == [0]
    (said_it,) = [t for t in result.limitations if "may run out of memory" in t]
    assert "needs about 22." in said_it and "was given" in said_it
    # A base that fits the budget in 4 bits is not warned about.
    on_mps.size = mac(*GEMMA3_270M, MAC_64GB)
    again = run_tune(lora(quantized_base="nf4"))
    assert not any("may run out of memory" in t for t in again.limitations)


def test_nf4_on_mps_is_taken_where_a_package_once_refused_it(on_mps, lora):
    on_mps.size = mac(*GEMMA3_270M, MAC_64GB)
    result = run_tune(lora(quantized_base="nf4"))
    assert set(on_mps.ran_in) == {"train-qlora"}
    assert on_mps.trainer.configs[0]["quantization"] == QUANTIZATION
    assert the_check(result).outcome is Outcome.PASSED


def test_a_declared_dtype_on_mps_is_what_the_base_is_measured_in(on_mps, lora):
    # 30.5 GiB in float32 does not fit 24 GiB; 15.3 in bfloat16 does.
    on_mps.size = mac(*QWEN3_8B, 24 * GIB)
    run_tune(lora(dtype="bfloat16"))
    assert "quantization" not in on_mps.trainer.configs[-1]
    result = run_tune(lora())
    # Undeclared, the run would train in float32, which does not fit: bfloat16 does, so
    # the base loads whole in bfloat16 rather than in 4 bits.
    config = on_mps.trainer.configs[-1]
    assert "quantization" not in config
    assert (config["dtype"], config["dtype_source"]) == ("bfloat16", LIGHTER_MPS_DTYPE_SOURCE)
    assert on_mps.ran_in[-1] == "train"
    record = result.as_dict()["quantized_base_decision"]
    assert record["base"] == "bfloat16"
    assert record["reason"].startswith("float32 does not fit and bfloat16 does")
    # Neither fits: 4 bits.
    on_mps.size = mac(*QWEN3_8B, 16 * GIB)
    run_tune(lora())
    assert on_mps.trainer.configs[-1]["quantization"] == QUANTIZATION


def test_a_4_bit_run_out_of_memory_on_mps_is_not_run_again_on_the_cpu(on_mps, lora):
    on_mps.trainer.returncode = 1
    on_mps.trainer.write_model = on_mps.trainer.write_adapter = False
    on_mps.trainer.write_metrics = False
    on_mps.trainer.stderr = "RuntimeError: MPS backend out of memory (MPS allocated: 40 GiB)"
    result = run_tune(lora())
    assert len(on_mps.trainer.configs) == 1
    assert result.mps_out_of_memory is None and result.device == "mps"
    # Nor told to: the CPU would load the whole base unquantized, or refuse nf4.
    failed = next(c for c in result.checks.checks if "out of memory" in c.detail)
    assert "LITETUNE_DEVICE=cpu" not in failed.detail
    assert any(
        "was not run again on the CPU: the base was held in 4 bits" in text
        for text in result.limitations
    )


def test_nf4_is_refused_for_rows_it_was_not_run_on(sized, lora, monkeypatch):
    rows = [SimpleNamespace(kind="audio", sha256="x")]
    monkeypatch.setattr("litetune.tune.split_media", lambda *a, **k: rows)
    for refusal in ("_refuse_pictures_here", "_refuse_audio_here"):
        monkeypatch.setattr(f"litetune.tune.{refusal}", lambda *a, **k: None)
    result = run_tune(lora(quantized_base="nf4"))
    assert "takes text rows and rows with a picture" in the_check(result).detail
    assert "carry audio clips" in the_check(result).detail
    assert sized.trainer.configs == []
    # And `auto` does not ask: the base loads as those rows' path always loaded it.
    run_tune(lora())
    assert sized.asked == []
    (config,) = sized.trainer.configs
    assert "quantization" not in config


def _picture_run(lora, tmp_path, model, **kwargs):
    from test_llm_images_tune import _split as picture_split

    return lora(model=model, data=picture_split(tmp_path), **kwargs)


def test_a_picture_base_that_does_not_fit_trains_in_4_bits_in_the_picture_environment(
    sized, lora, tmp_path
):
    result = run_tune(_picture_run(lora, tmp_path, "google/gemma-4-31B-it"))
    assert the_check(result).outcome is Outcome.PASSED
    (config,) = sized.trainer.configs
    assert config["quantization"] == {
        **QUANTIZATION,
        # The vision tower and its embedder stay out of the 4 bits, and so does the head.
        "skip_modules": ["model.vision_tower", "model.embed_vision", "lm_head"],
    }
    assert config["images"] is not None
    # The size is read with the same modules out of the 4 bits as the run keeps out.
    assert sized.asked == [
        (
            "train-vision",
            "google/gemma-4-31B-it",
            None,
            tuple(config["quantization"]["skip_modules"]),
        )
    ]
    assert sized.ran_in[-1] == "train-vision-qlora"
    assert "train-qlora" not in sized.ran_in
    assert result.as_dict()["request"]["environment"]["name"] == "train-vision-qlora"
    assert said(result)
    # No 4-bit run on pictures is measured: the report says so.
    assert any("Not measured on rows with a picture" in x for x in result.limitations)


@pytest.mark.parametrize(
    "model",
    [
        "LiquidAI/LFM2.5-VL-450M",
        "OpenGVLab/InternVL3-1B-hf",
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    ],
)
def test_a_vision_language_base_is_sized_with_the_class_the_run_loads_it_with(
    sized, lora, tmp_path, model
):
    """`AutoModelForCausalLM` maps none of these: built with it, the probe would read no
    size, and `auto` would keep the base whole however little the GPU has."""
    run_tune(_picture_run(lora, tmp_path, model))
    (config,) = sized.trainer.configs
    assert config["auto_model"] == "AutoModelForImageTextToText"
    assert sized.classes == [config["auto_model"]]


def test_on_mps_a_picture_base_is_not_held_in_4_bits(on_mps, lora, tmp_path):
    """Pictures on a 4-bit base are CUDA's: asked for on a Mac, refused naming CUDA; under
    `auto`, the base loads as a picture run's always did, however large."""
    result = run_tune(_picture_run(lora, tmp_path, "google/gemma-4-31B-it", quantized_base="nf4"))
    assert on_mps.trainer.configs == []
    assert the_check(result).outcome is Outcome.UNCHECKED
    assert "needs CUDA" in the_check(result).detail
    before = len(on_mps.ran_in)
    run_tune(_picture_run(lora, tmp_path / "auto", "google/gemma-4-31B-it"))
    (config,) = on_mps.trainer.configs
    assert "quantization" not in config
    assert on_mps.asked == [] and "train-vision-qlora" not in on_mps.ran_in[before:]


def test_nf4_on_pictures_trains_in_the_picture_environment(sized, lora, tmp_path):
    sized.size = size(*GEMMA4_E2B)
    result = run_tune(_picture_run(lora, tmp_path, "google/gemma-4-E2B-it", quantized_base="nf4"))
    (config,) = sized.trainer.configs
    assert config["quantization"]["skip_modules"] == [
        "model.vision_tower",
        "model.embed_vision",
        "model.audio_tower",
        "model.embed_audio",
        "lm_head",
    ]
    assert set(sized.ran_in) == {"train-vision-qlora"}
    assert the_check(result).outcome is Outcome.PASSED


def test_a_picture_base_that_fits_trains_in_train_vision_unquantized(sized, lora, tmp_path):
    sized.size = size(*GEMMA4_E2B)
    run_tune(_picture_run(lora, tmp_path, "google/gemma-4-E2B-it"))
    (config,) = sized.trainer.configs
    assert "quantization" not in config
    assert set(sized.ran_in) == {"train-vision"}


@pytest.mark.parametrize(
    ("model", "skipped"),
    [
        ("google/gemma-4-31B-it", ("model.vision_tower", "model.embed_vision", "lm_head")),
        *(
            (
                model,
                (
                    "model.vision_tower",
                    "model.embed_vision",
                    "model.audio_tower",
                    "model.embed_audio",
                    "lm_head",
                ),
            )
            for model in (
                "google/gemma-4-E2B-it",
                "google/gemma-4-E4B-it",
                "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
                "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
            )
        ),
        (
            "LiquidAI/LFM2.5-VL-450M",
            ("model.vision_tower", "model.multi_modal_projector", "lm_head"),
        ),
        (
            "OpenGVLab/InternVL3-1B-hf",
            ("model.vision_tower", "model.multi_modal_projector", "lm_head"),
        ),
        (
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            ("model.vision_model", "model.connector", "lm_head"),
        ),
    ],
)
def test_the_modules_a_picture_run_keeps_out_of_4_bits(model, skipped):
    from litetune.tune import picture_skip_modules

    assert picture_skip_modules(model) == skipped


@pytest.mark.parametrize(
    ("kwargs", "said"),
    [
        ({"method": "full"}, "--method lora"),
        ({"delivery": "adapter"}, "has not been measured"),
        ({"dtype": "float32"}, "--dtype float32"),
    ],
)
def test_nf4_is_refused_where_it_cannot_be_what_was_asked(lora, kwargs, said):
    with pytest.raises(TuneError, match=said):
        lora(quantized_base="nf4", **kwargs)


def test_an_unknown_choice_is_refused(lora):
    with pytest.raises(TuneError, match="quantized_base must be one of"):
        lora(quantized_base="int8")


# -- a stopped run -------------------------------------------------------------


@pytest.fixture
def killed_in_4_bits(sized, lora):
    sized.trainer.returncode = -9
    killed = run_tune(lora())
    # Nothing was trained to the end, so nothing is said about what was.
    assert not said(killed)
    sized.trainer.returncode = 0
    sized.trainer.configs.clear()
    return sized


@pytest.mark.parametrize("now", ["a larger GPU", "offline"])
def test_the_same_command_resumes_a_4_bit_run_wherever_it_is_run(killed_in_4_bits, lora, now):
    """The merge is what runs out of main memory, and the advice is to resume on a
    larger machine: `auto` must not decide afresh there and refuse its own checkpoint."""
    killed_in_4_bits.size = size(*GEMMA4_31B, gpu=A100_80GB) if now == "a larger GPU" else None
    result = run_tune(lora(resume=True))
    assert result.outcome is Outcome.PASSED
    assert "quantization" in killed_in_4_bits.trainer.configs[0]


def test_a_resumed_4_bit_run_needs_only_its_own_environment(killed_in_4_bits, lora):
    """A fresh machine builds one environment, not the one `auto` would ask in as well."""
    killed_in_4_bits.ran_in.clear()
    assert run_tune(lora(resume=True)).outcome is Outcome.PASSED
    assert set(killed_in_4_bits.ran_in) == {"train-qlora"}


def test_a_run_in_4_bits_is_not_resumed_as_one_in_bfloat16(killed_in_4_bits, lora):
    """The loop continues an adapter against the base it was trained on, or not at all."""
    killed_in_4_bits.ran_in.clear()
    result = run_tune(lora(quantized_base="none", resume=True))
    assert killed_in_4_bits.trainer.configs == []
    assert "train-qlora" not in killed_in_4_bits.ran_in
    assert result.outcome is not Outcome.PASSED


def test_a_bfloat16_run_resumes_in_bfloat16_on_a_smaller_gpu(sized, lora):
    sized.size = None
    sized.trainer.returncode = -9
    run_tune(lora())
    sized.trainer.returncode = 0
    sized.trainer.configs.clear()
    sized.size = size(*GEMMA4_31B)
    assert run_tune(lora(resume=True)).outcome is Outcome.PASSED
    assert "quantization" not in sized.trainer.configs[0]


def test_on_mps_a_bfloat16_run_auto_chose_resumes_in_bfloat16_where_the_size_is_not_read(
    on_mps, lora
):
    """The checkpoint says what the base was held in; the dtype `tune` would pick afresh on
    mps, float32, is not what it trained in."""
    on_mps.size = mac(*QWEN3_8B, 24 * GIB)
    on_mps.trainer.returncode = -9
    run_tune(lora())
    assert on_mps.trainer.configs[-1]["dtype"] == "bfloat16"
    on_mps.trainer.returncode = 0
    on_mps.trainer.configs.clear()
    on_mps.size = None
    result = run_tune(lora(resume=True))
    assert result.outcome is Outcome.PASSED, [c.detail for c in result.checks.checks]
    (config,) = on_mps.trainer.configs
    assert "quantization" not in config and config["dtype"] == "bfloat16"
    record = result.as_dict()["quantized_base_decision"]
    assert record["base"] == "bfloat16"
    assert record["reason"] == "the checkpoint this run resumes trained on a base held in bfloat16"


def test_on_mps_a_float32_run_resumes_in_float32_on_a_smaller_mac(on_mps, lora):
    """`auto`'s float32-or-bfloat16 choice is the first run's: a resume continues the
    checkpoint's dtype, even where float32 would not have been chosen afresh."""
    on_mps.size = mac(*QWEN3_8B, 40 * GIB)
    on_mps.trainer.returncode = -9
    run_tune(lora())
    assert on_mps.trainer.configs[-1]["dtype"] == "float32"
    on_mps.trainer.returncode = 0
    on_mps.trainer.configs.clear()
    on_mps.size = mac(*QWEN3_8B, 24 * GIB)
    result = run_tune(lora(resume=True))
    assert result.outcome is Outcome.PASSED, [c.detail for c in result.checks.checks]
    (config,) = on_mps.trainer.configs
    assert "quantization" not in config and config["dtype"] == "float32"


def test_on_mps_a_run_out_of_memory_in_bfloat16_is_offered_4_bits(on_mps, lora):
    """Not retried on the CPU (a resumed checkpoint taken on mps), so the advice is the
    way forward: 4 bits, as on CUDA, beside quitting what holds memory."""
    on_mps.size = mac(*QWEN3_8B, 24 * GIB)
    on_mps.trainer.returncode = -9
    run_tune(lora())
    on_mps.trainer.returncode = 1
    on_mps.trainer.write_model = on_mps.trainer.write_adapter = False
    on_mps.trainer.write_metrics = False
    on_mps.trainer.stderr = "RuntimeError: MPS backend out of memory (MPS allocated: 20 GiB)"
    result = run_tune(lora(resume=True))
    failed = next(c for c in result.checks.checks if "out of memory" in c.detail)
    assert "--quantized-base nf4 holds the base in 4 bits" in failed.detail


def test_running_out_of_memory_offers_4_bits_and_does_not_take_them(sized, lora):
    sized.size = size(*QWEN3_8B)
    sized.trainer.returncode = 1
    sized.trainer.write_model = sized.trainer.write_adapter = sized.trainer.write_metrics = False
    sized.trainer.stderr = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"
    result = run_tune(lora())
    assert len(sized.trainer.configs) == 1
    assert any("--quantized-base nf4" in c.detail for c in result.checks.checks)


def test_a_machine_too_small_for_the_merge_is_told_before_the_run(sized, lora, monkeypatch):
    sized.size = size(*GEMMA4_31B, ram_bytes=32 * GIB)
    events = EventStream(echo_json=False)
    heard: list[tuple[str, int]] = []
    note = events.note
    monkeypatch.setattr(
        events,
        "note",
        lambda text, **k: (heard.append((text, len(sized.trainer.configs))), note(text, **k)),
    )
    result = run_tune(lora(), events=events)
    assert [trained for text, trained in heard if "may be killed" in text] == [0]
    assert any("may be killed" in text for text in result.limitations)


def test_no_provision_without_the_4_bit_environment_says_which_one_and_why(sized, lora):
    from conftest import mark_provisioned

    mark_provisioned(envs.TRAIN)
    result = run_tune(lora(auto_provision=False))
    assert sized.trainer.configs == []
    assert any("train-qlora" in text and "4 bits" in text for text in result.limitations)


# -- the training script -------------------------------------------------------

_SCRIPT_TRANSFORMERS = (
    _STUB_TRANSFORMERS_SCRIPT
    + """
class BitsAndBytesConfig:
    def __init__(self, load_in_4bit, bnb_4bit_quant_type, bnb_4bit_use_double_quant,
                 bnb_4bit_compute_dtype):
        self.said = [load_in_4bit, bnb_4bit_quant_type, bnb_4bit_use_double_quant]

class _W:
    device = "cpu"
    def __init__(self, value, dtype):
        self.value, self.dtype, self.shape = value, dtype, (2, 2)
        self.data, self.quant_state = self, "qs"
    def copy_(self, other): self.value = other.value
    def to(self, dtype=None, device=None): return self

class Params4bit(_Parameter): pass

def _load(model, **kw):
    q = kw.get("quantization_config")
    _log({"event": "load", "revision": kw.get("revision"), "device_map": kw.get("device_map"),
          "q": q and q.said})
    m = _Model("full")
    m.config._commit_hash = "c0ffee"
    if q is None:
        m.mods = {n: type("L", (), {})() for n in
                  ("model.language_model.q", "model.vision_tower.q")}
        for x in m.mods.values(): x.weight = _W("own", "bf16")
        m.get_submodule = m.mods.__getitem__
        def save(path, old=m.save_pretrained):
            old(path)
            _log({"event": "weights", "w": {n: x.weight.value for n, x in m.mods.items()}})
        m.save_pretrained = save
        m.merge_and_unload = lambda: (_log({"event": "merge", "from": m.tag}), m)[1]
    else:
        import bitsandbytes as bnb
        m._parameters = [("base", Params4bit(500)), ("lora_A", _Parameter(10))]
        m.mods = {}
        for n in ("model.language_model.q.base_layer", "model.vision_tower.q"):
            layer = bnb.nn.Linear4bit(); layer.weight = _W("nf4", "u8"); m.mods[n] = layer
        def refuse(device): raise ValueError("moved a 4-bit model")
        m.to = refuse
        base = type("B", (), {})(); base.named_modules = lambda: list(m.mods.items())
        m.get_base_model = lambda: base
    return m
AutoModelForCausalLM.from_pretrained = staticmethod(_load)
"""
)
_SCRIPT_PEFT = (
    _STUB_PEFT
    + """
def prepare_model_for_kbit_training(model, use_gradient_checkpointing):
    import transformers
    transformers._log({"event": "prepare", "gc": use_gradient_checkpointing})
    model._parameters[0][1].requires_grad = False
    return model
"""
)
_SCRIPT_BITSANDBYTES = """
__version__ = "0.47.0"
class nn:
    class Linear4bit: pass
class functional:
    @staticmethod
    def dequantize_4bit(data, quant_state):
        import transformers
        return transformers._W("dequantized", "f32")
"""


def test_the_real_script_loads_trains_and_merges_a_4_bit_base(request_for, stub_env):  # noqa: F811
    """`main` on the 4-bit path, over stand-ins: what is loaded, at which revision, what
    the adapter is merged into and what is recorded. Not what bitsandbytes computes."""
    stubs, _ = stub_env
    (stubs / "transformers.py").write_text(_SCRIPT_TRANSFORMERS, encoding="utf-8")
    (stubs / "peft.py").write_text(_SCRIPT_PEFT, encoding="utf-8")
    (stubs / "bitsandbytes.py").write_text(_SCRIPT_BITSANDBYTES, encoding="utf-8")
    request = request_for(method="lora")

    ran = run_real_script(
        request,
        stub_env,
        cuda=True,
        device="cuda",
        lora_container="language_model",
        quantization=QUANTIZATION,
    )

    assert ran.returncode == 0, ran.stderr
    log = stub_log(stub_env)
    trained, merged_into = [e for e in log if e["event"] == "load"]
    assert trained["device_map"] == {"": 0} and trained["q"] == [True, "nf4", True]
    # The merge's base is the commit the training load resolved, though none was asked.
    assert (trained["revision"], merged_into["revision"]) == (None, "c0ffee")
    assert merged_into["q"] is None
    assert [e["gc"] for e in log if e["event"] == "prepare"] == [True]
    assert [e["from"] for e in log if e["event"] == "merge"] == ["reloaded"]
    assert [e["w"] for e in log if e["event"] == "weights"] == [
        {"model.language_model.q": "dequantized", "model.vision_tower.q": "own"}
    ]
    record = json.loads((request.output_dir / "model" / "litetune.json").read_text())
    metrics = json.loads((request.output_dir / "metrics.json").read_text())
    assert record["quantized_base"] == {
        **QUANTIZATION,
        "merged_into": "the dequantized 4-bit weights",
        "layers_dequantized": 1,
        "bitsandbytes": "0.47.0",
    }
    assert record["base_model_revision"] == "c0ffee"
    assert metrics["quantized_base"] == record["quantized_base"]
    assert metrics["base_parameters"] == 1010 and metrics["gradient_checkpointing"] is True


def _bitsandbytes_package(stubs, ops_source):
    """`_SCRIPT_BITSANDBYTES` as a package with an mps backend whose `ops` is `ops_source`."""
    package = stubs / "bitsandbytes"
    (package / "backends" / "mps").mkdir(parents=True)
    (package / "__init__.py").write_text(_SCRIPT_BITSANDBYTES, encoding="utf-8")
    (package / "backends" / "__init__.py").write_text("", encoding="utf-8")
    (package / "backends" / "mps" / "__init__.py").write_text("", encoding="utf-8")
    (package / "backends" / "mps" / "ops.py").write_text(ops_source, encoding="utf-8")


# The two module globals `backends/mps/ops.py` decides with, as bitsandbytes 0.51.0 sets
# them on macOS 26 or later: no kernel yet, and a fetch not yet refused.
_MPS_OPS = """
_kernel = None
_kernel_load_failed = False
"""


def test_on_mps_the_real_script_loads_the_4_bit_base_onto_apples_gpu(
    request_for,  # noqa: F811
    stub_env,  # noqa: F811
):
    """And keeps bitsandbytes off its Hub kernels before anything loads, which the record
    says: every Mac runs the 4-bit layers in the same PyTorch code."""
    stubs, _ = stub_env
    (stubs / "transformers.py").write_text(_SCRIPT_TRANSFORMERS, encoding="utf-8")
    (stubs / "peft.py").write_text(_SCRIPT_PEFT, encoding="utf-8")
    _bitsandbytes_package(stubs, _MPS_OPS)
    request = request_for(method="lora")

    ran = run_real_script(request, stub_env, device="mps", quantization=QUANTIZATION)

    assert ran.returncode == 0, ran.stderr
    trained = next(e for e in stub_log(stub_env) if e["event"] == "load")
    assert trained["device_map"] == {"": "mps"} and trained["q"] == [True, "nf4", True]
    kernels = json.loads((request.output_dir / "metrics.json").read_text())["quantized_base"][
        "mps_kernels"
    ]
    assert kernels["hub_kernel"] is False and kernels["revision"] is None
    assert kernels["why"].startswith("litetune keeps bitsandbytes on its PyTorch path")


def test_on_mps_a_hub_kernel_that_ran_anyway_is_recorded_with_its_snapshot(
    request_for,  # noqa: F811
    stub_env,  # noqa: F811
):
    """The record reads the module, not litetune's intent."""
    stubs, _ = stub_env
    (stubs / "transformers.py").write_text(_SCRIPT_TRANSFORMERS, encoding="utf-8")
    (stubs / "peft.py").write_text(_SCRIPT_PEFT, encoding="utf-8")
    snapshot = "df29c19e0a8d673e32006fbdb0528a85ebec35db"
    _bitsandbytes_package(
        stubs,
        "import types\n_kernel_load_failed = False\n_kernel = types.ModuleType('k')\n"
        f"_kernel.__file__ = '/hub/kernels--x/snapshots/{snapshot}/build/x.py'\n",
    )
    request = request_for(method="lora")

    ran = run_real_script(request, stub_env, device="mps", quantization=QUANTIZATION)

    assert ran.returncode == 0, ran.stderr
    kernels = json.loads((request.output_dir / "metrics.json").read_text())["quantized_base"][
        "mps_kernels"
    ]
    assert kernels == {
        "hub_kernel": True,
        "repo": "kernels-community/bitsandbytes-mps",
        "revision": snapshot,
        "macos": kernels["macos"],
    }


def test_the_environment_is_train_plus_the_4_bit_loader():
    assert envs.TRAIN_QLORA.requirements[: len(envs.TRAIN.requirements)] == envs.TRAIN.requirements
    assert {r.split("==")[0] for r in envs.TRAIN_QLORA.requirements} - {
        r.split("==")[0] for r in envs.TRAIN.requirements
    } == {"bitsandbytes", "accelerate"}
    assert envs.TRAIN_QLORA.identity != envs.TRAIN.identity


def test_the_picture_environment_is_train_vision_plus_the_4_bit_loader():
    vision = envs.TRAIN_VISION.requirements
    assert envs.TRAIN_VISION_QLORA.requirements[: len(vision)] == vision
    added = set(envs.TRAIN_VISION_QLORA.requirements[len(vision) :])
    assert added == set(envs.TRAIN_QLORA.requirements[len(envs.TRAIN.requirements) :])
    assert envs.TRAIN_VISION_QLORA.identity not in {
        envs.TRAIN_VISION.identity,
        envs.TRAIN_QLORA.identity,
    }


def test_the_picture_environment_is_claimed_in_the_cache_listing(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path))
    envs.TRAIN_VISION_QLORA.path.mkdir(parents=True)
    assert "train-vision-qlora" in {entry.stage for entry in envs.cached_environments()}


def test_the_environment_is_claimed_in_the_cache_listing(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path))
    envs.TRAIN_QLORA.path.mkdir(parents=True)
    assert "train-qlora" in {entry.stage for entry in envs.cached_environments()}


# -- what verify says ----------------------------------------------------------


@pytest.mark.parametrize("record", [{"type": "nf4", "layers_dequantized": 196}, None])
def test_verify_says_what_its_reference_was_trained_on(tmp_path, write_split, record):
    trained = {"prompt_mode": "runtime_rendered", **({"quantized_base": record} if record else {})}
    result = _verify(tmp_path, write_split, _checkpoint(tmp_path, trained))
    assert result.manifest["harness"].get("quantized_base") == record
    assert any("QLoRA" in text for text in result.manifest["limitations"]) is bool(record)


# Module names read from the safetensors header of a Gemma 4 E4B checkpoint (every linear
# layer of layer 0 of each tower, layer 11's `q_proj`, and what sits outside the layers),
# the names `from_pretrained` matches `llm_int8_skip_modules` against.
GEMMA4_E4B_MODULES = (
    "lm_head",
    "model.audio_tower.layers.0.feed_forward1.ffw_layer_1.linear",
    "model.audio_tower.layers.0.feed_forward2.ffw_layer_2.linear",
    "model.audio_tower.layers.0.lconv1d.linear_end.linear",
    "model.audio_tower.layers.0.lconv1d.linear_start.linear",
    "model.audio_tower.layers.0.self_attn.k_proj.linear",
    "model.audio_tower.layers.0.self_attn.post.linear",
    "model.audio_tower.layers.0.self_attn.q_proj.linear",
    "model.audio_tower.layers.0.self_attn.relative_k_proj",
    "model.audio_tower.layers.0.self_attn.v_proj.linear",
    "model.audio_tower.layers.11.self_attn.q_proj.linear",
    "model.audio_tower.output_proj",
    "model.audio_tower.subsample_conv_projection.input_proj_linear",
    "model.embed_audio.embedding_projection",
    "model.embed_vision.embedding_projection",
    "model.language_model.layers.0.mlp.down_proj",
    "model.language_model.layers.0.mlp.gate_proj",
    "model.language_model.layers.0.mlp.up_proj",
    "model.language_model.layers.0.per_layer_input_gate",
    "model.language_model.layers.0.per_layer_projection",
    "model.language_model.layers.0.self_attn.k_proj",
    "model.language_model.layers.0.self_attn.o_proj",
    "model.language_model.layers.0.self_attn.q_proj",
    "model.language_model.layers.0.self_attn.v_proj",
    "model.language_model.layers.11.self_attn.q_proj",
    "model.language_model.per_layer_model_projection",
    "model.vision_tower.encoder.layers.0.mlp.down_proj.linear",
    "model.vision_tower.encoder.layers.0.mlp.gate_proj.linear",
    "model.vision_tower.encoder.layers.0.mlp.up_proj.linear",
    "model.vision_tower.encoder.layers.0.self_attn.k_proj.linear",
    "model.vision_tower.encoder.layers.0.self_attn.o_proj.linear",
    "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear",
    "model.vision_tower.encoder.layers.0.self_attn.v_proj.linear",
    "model.vision_tower.encoder.layers.11.self_attn.q_proj.linear",
    "model.vision_tower.patch_embedder.input_proj",
)
FROZEN_TOWERS = (
    "model.vision_tower.",
    "model.embed_vision.",
    "model.audio_tower.",
    "model.embed_audio.",
)


def _converts_5_27_1(full_name, patterns):
    """transformers 5.27.1's `should_convert_module` (quantizers/quantizers_utils.py:26-37)."""
    boundary = r"(?:(?<=\.)|(?=\.|$))"
    return not any(
        re.match(rf"(?:{key}){boundary}", full_name) or full_name.endswith(key) for key in patterns
    )


def _converts_5_16_1(full_name, patterns):
    """transformers 5.16.1's `should_convert_module` (quantizers/quantizers_utils.py:26-42)."""
    return not any(
        re.match(f"{key}\\.", full_name) or re.match(f"{key}", full_name) or full_name.endswith(key)
        for key in patterns
    )


def _installed_converts():
    quantizers_utils = pytest.importorskip("transformers.quantizers.quantizers_utils")
    return quantizers_utils.should_convert_module


@pytest.mark.parametrize(
    "converts",
    [
        pytest.param(lambda: _converts_5_27_1, id="5.27.1"),
        pytest.param(lambda: _converts_5_16_1, id="5.16.1"),
        pytest.param(_installed_converts, id="installed"),
    ],
)
def test_no_layer_of_a_gemma_4_tower_is_converted_to_4_bits(converts):
    from litetune.tune import picture_skip_modules

    should_convert = converts()
    skip = list(picture_skip_modules("google/gemma-4-E4B-it"))
    converted = {name for name in GEMMA4_E4B_MODULES if should_convert(name, skip)}
    assert converted == {
        name
        for name in GEMMA4_E4B_MODULES
        if name.startswith("model.language_model.") and not name.startswith(FROZEN_TOWERS)
    }


def test_the_load_refuses_a_tower_layer_held_in_4_bits():
    namespace: dict = {"RunRefused": RunRefused}
    exec(compile(QUANTIZED_BASE_SOURCE, "quantized_base_source.py", "exec"), namespace)
    four_bit_under = namespace["four_bit_under"]
    skip = ("model.vision_tower", "model.embed_vision", "model.audio_tower", "model.embed_audio")

    def loaded(four_bit):
        return Tree({name: _module("w", four_bit=four_bit(name)) for name in GEMMA4_E4B_MODULES})

    # The language model's layers in 4 bits, the towers not: nothing caught.
    only_text = loaded(lambda name: name.startswith("model.language_model."))
    assert four_bit_under(only_text, skip, lambda m: m.four_bit) == []
    # Bare last names left every linear layer in 4 bits, the towers' among them.
    everything = loaded(lambda name: name != "lm_head")
    caught = four_bit_under(everything, skip, lambda m: m.four_bit)
    assert set(caught) == {n for n in GEMMA4_E4B_MODULES if n.startswith(FROZEN_TOWERS)}
    # A name that only starts like a skipped module is not under it.
    lookalike = Tree({"model.vision_towers.q": _module("w")})
    assert four_bit_under(lookalike, skip, lambda m: m.four_bit) == []
    # A skipped module that is itself the layer held in 4 bits, as `lm_head` would be.
    itself = Tree({"lm_head": _module("w"), "model.language_model.q": _module("w")})
    assert four_bit_under(itself, ("lm_head",), lambda m: m.four_bit) == ["lm_head"]


# -- the script's own 4-bit load and merge, with transformers, peft and bitsandbytes stood in --


class _Linear4bit:
    def __init__(self, value="nf4"):
        self.weight = SimpleNamespace(data=value, quant_state=None)


def _script_namespace(monkeypatch, seen):
    """`QUANTIZED_BASE_SOURCE` with stand-ins for the packages it imports."""
    import types

    def bnb_config(**kwargs):
        seen["config"] = kwargs
        return kwargs

    bnb = types.ModuleType("bitsandbytes")
    bnb.__version__ = "0"
    bnb.nn = SimpleNamespace(Linear4bit=_Linear4bit)
    bnb.functional = SimpleNamespace(dequantize_4bit=lambda data, state: Weight("dq-" + data))
    transformers = types.ModuleType("transformers")
    transformers.BitsAndBytesConfig = bnb_config
    peft = types.ModuleType("peft")
    peft.prepare_model_for_kbit_training = lambda model, **kwargs: model

    class _PeftModel:
        @staticmethod
        def from_pretrained(base, path):
            seen["order"].append("merge")
            return SimpleNamespace(merge_and_unload=lambda: base)

    peft.PeftModel = _PeftModel
    for name, module in (("bitsandbytes", bnb), ("transformers", transformers), ("peft", peft)):
        monkeypatch.setitem(sys.modules, name, module)
    namespace: dict = {"RunRefused": RunRefused}
    exec(compile(QUANTIZED_BASE_SOURCE, "quantized_base_source.py", "exec"), namespace)
    return namespace


_SPEC = {
    "model": "m",
    "dtype": "bfloat16",
    "attn_implementation": "eager",
    "quantization": {
        **QUANTIZATION,
        "skip_modules": ["model.vision_tower", "model.embed_vision", "lm_head"],
    },
}
_TORCH = SimpleNamespace(
    bfloat16="bf16", float32="f32", no_grad=lambda: __import__("contextlib").nullcontext()
)


def _loader(modules):
    class Auto:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Tree(modules)

    return Auto


def test_the_script_asks_transformers_to_keep_the_towers_out_of_4_bits(monkeypatch):
    seen: dict = {"order": []}
    ns = _script_namespace(monkeypatch, seen)
    loaded = {
        "model.language_model.layers.0.q_proj": _Linear4bit(),
        "model.vision_tower.q": object(),
    }
    ns["load_quantized_base"](_loader(loaded), _SPEC, _TORCH)
    assert seen["config"]["llm_int8_skip_modules"] == [
        "model.vision_tower",
        "model.embed_vision",
        "lm_head",
    ]
    text_only = {**_SPEC, "quantization": dict(QUANTIZATION)}
    ns["load_quantized_base"](_loader(loaded), text_only, _TORCH)
    assert "llm_int8_skip_modules" not in seen["config"]


def test_the_script_refuses_a_load_that_put_a_tower_in_4_bits(monkeypatch):
    ns = _script_namespace(monkeypatch, {"order": []})
    loaded = {
        "model.language_model.layers.0.q_proj": _Linear4bit(),
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear": _Linear4bit(),
    }
    with pytest.raises(RunRefused, match=r"1 layers under .* model\.vision_tower\.encoder"):
        ns["load_quantized_base"](_loader(loaded), _SPEC, _TORCH)


def test_the_merge_reads_the_frozen_tensors_before_the_4_bit_weights_are_copied_in(monkeypatch):
    seen: dict = {"order": []}
    ns = _script_namespace(monkeypatch, seen)
    base_modules = {"model.language_model.q": _module("own")}

    def before(base):
        seen["order"].append("before")
        seen["read"] = base.modules["model.language_model.q"].weight.value

    trained = SimpleNamespace(
        get_base_model=lambda: Tree({"model.language_model.q": _Linear4bit("w")})
    )
    ns["merge_into_dequantized_base"](
        _loader(base_modules), _SPEC, trained, "adapter", "language_model", _TORCH, before=before
    )
    assert seen["order"] == ["before", "merge"]
    # `before` saw the base as loaded; the copy came after it.
    assert seen["read"] == "own"
    assert base_modules["model.language_model.q"].weight.value == "dq-w"
