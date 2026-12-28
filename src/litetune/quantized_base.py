"""QLoRA: a LoRA run whose frozen base is held in 4 bits while it trains.

`tune --method lora` loads its base in bfloat16, 2 bytes a parameter, and a base
whose weights alone are larger than the GPU cannot train that way. This module
decides when the base is loaded in NF4 instead (`decide`), reads what that
decision needs without downloading a weight (`SIZE_PROBE`), and holds the two
pieces of the training script that differ (`QUANTIZED_BASE_SOURCE`): the load,
and the merge.

Why it is not the default wherever it fits: on Qwen3-1.7B, where both fit, five
seeds of banking77 scored 0.0233 lower on average than LoRA on the bfloat16 base,
with the merge below (MEASUREMENTS.md, "A LoRA on a 4-bit base (QLoRA)"). So `auto`
takes 4 bits only for a base that cannot train otherwise, and a run that fits and
then runs out of memory on long rows is told about the flag rather than switched to
it.

The merge: the adapter was trained against the NF4 weights, so it is merged into
those, dequantized, which is the function that was trained. Merged into the
checkpoint's own weights instead, the same adapters scored 0.0157 lower on average
over those five seeds and 0.0267 on Qwen3-8B's one. peft's `merge_and_unload` on a
4-bit model rounds the merged weight to NF4 again, which is not a checkpoint
`convert` can read.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from litetune.envs import StageEnv, redact_text

logger = logging.getLogger(__name__)

QUANTIZED_BASE_FLAG = "--quantized-base"
AUTO, NF4, NONE = "auto", "nf4", "none"
CHOICES = (AUTO, NF4, NONE)

QUANTIZED_BASE_CHECK = "how the base is held on the GPU"

# What the script loads the base with: the QLoRA paper's NF4 with double
# quantization, computing in the training dtype. The one dtype it was run in.
COMPUTE_DTYPE = "bfloat16"
QUANTIZATION: dict[str, Any] = {
    "type": NF4,
    "double_quant": True,
    "compute_dtype": COMPUTE_DTYPE,
}

# Bytes a training run needs beside the weights, below the least measured: the
# peak torch allocated over the loop less the weights was 1.06 GiB on Qwen3-1.7B
# and 1.69 GiB on Qwen3-8B in bfloat16, and 1.03 GiB and more in 4 bits, at batch 8
# on rows of about 44 tokens (2026-12-18). Longer rows take more, and that is not
# predicted here: `auto` is for a base that cannot fit whatever the rows are.
LEAST_WORKING_BYTES = 1 << 30

BFLOAT16_BYTES = 2
# What a parameter of the base takes in the dtype a run that keeps it whole trains in:
# bfloat16 on CUDA, and on mps whatever `tune` decides there (float32 unless declared).
PLAIN_BYTES = {"bfloat16": BFLOAT16_BYTES, "float32": 4}
# A parameter of a 4-bit linear layer, with its share of the block scales: one for
# 64 parameters, themselves quantized to 8 bits with a float32 pair for 256 of them
# (the QLoRA paper's double quantization, 0.127 bits a parameter).
NF4_BYTES = (4 + 0.127) / 8
# Everything else -- embeddings, the output head, norms, and any parameter that is
# not a linear layer's weight -- which `prepare_model_for_kbit_training` holds in
# float32, converting one tensor at a time with both copies in memory.
UNQUANTIZED_BYTES = 4

# What dequantizing one 4-bit layer for its matmul holds at its peak, per parameter, by
# bitsandbytes 0.51.0's code for each GPU. CUDA's kernel writes the bfloat16 weight
# directly (`cdequantize_blockwise_bf16_nf4`, backends/cuda/ops.py `_dequantize_4bit_impl`).
# On mps, kept off the Hub kernels (`keep_bitsandbytes_on_its_pytorch_path`), it is
# `_dequantize_4bit_compute` (backends/default/ops.py:270-292): the int32 codes go once
# the float32 lookup is made, and the lookup, the float32 product and the bfloat16 result
# are all alive at `.to(dtype)`, 4 + 4 + 2 bytes. That function is wrapped in
# `torch.compile`, which may fuse it, and falls back to it as written when compiling fails;
# the eager figure is the one counted.
DEQUANTIZED_BYTES = {"cuda": BFLOAT16_BYTES, "mps": 10}

SIZE_PROBE_TIMEOUT_S = 180

# The memory a base is measured against on Apple's GPU (mps): Metal's recommended
# working set, `torch.mps.recommended_max_memory()`. Read in pytorch/pytorch at tag
# v2.15.0, the torch `envs.TRAIN` pins:
#
# - torch/mps/__init__.py:130-137: `recommended_max_memory()` returns
#   `device.recommendedMaxWorkingSetSize`; aten/src/ATen/mps/MPSAllocator.h:484-486,
#   `max_device_size()`, is the same call.
# - aten/src/ATen/mps/MPSAllocator.mm:37-40 reads PYTORCH_MPS_HIGH_WATERMARK_RATIO
#   (default 1.7, MPSAllocator.h:400), and :110-113 sets the hard limit to that ratio
#   times `max_device_size()`.
# - MPSAllocator.mm:138 and :333-334 refuse an allocation once
#   `current_allocated_size()` plus the request is past the limit, and
#   MPSAllocator.h:489-491 makes that `[m_device currentAllocatedSize]`: everything
#   Metal holds for the process, cached blocks and MPS's own buffers included, which
#   is what `torch.mps.driver_allocated_memory()` reports (MPSAllocator.h:380-382).
#
# litetune sets the ratio itself for every run on mps, at budget / R with the budget
# never above R (`devices.mps_memory_policy`), so R is the most a run's tensors can
# ever hold there unless the operator sets the ratio higher. That makes it what CUDA's
# total memory is to this decision: a fixed property of the machine, where the
# budget a run is given moves with what else is running (`decide` says why that must
# not choose the base). The GPU's memory is the machine's memory: R is a share of it
# (MPSAllocator.h:483 calls it "typically 75%"; 55,662,788,608 bytes of a 64 GiB Mac
# mini's 68,719,476,736 on 2026-12-26), and the CPU side of the process -- Python,
# the rows, the merge's base -- is in the rest, outside Metal's count. The merge is
# checked against the whole machine's memory (`merge_memory_warning`), as on CUDA.

# Builds the model `tune` would load on torch's meta device, from its config alone,
# and counts what 4-bit loading does to each parameter. From the model and not from
# the checkpoint's tensors, which name things the load drops (a vision tower the
# text class ignores) or rearranges (experts stored one by one and held as a single
# tensor). No weight is read or downloaded. Prints one JSON line.
#
# Which linear layers stay whole is asked of transformers, as its bitsandbytes quantizer
# decides it (quantizers/quantizer_bnb_4bit.py:121-133 in 5.27.1): the modules from
# `get_modules_to_not_convert` (quantizers/base.py:261-280) given the run's
# `llm_int8_skip_modules` -- argv[3], the JSON list the training script passes, a run on
# pictures' towers and head, or none -- and the model's `_keep_in_fp32_modules`. With no
# list, that is transformers' defaults (`get_keys_to_not_convert`, base.py:38-62): tied
# weights, the last parameter's module and the output head. `from_pretrained` asks it of
# the model as built untied, before a weight is loaded (`init.no_tie_weights` in
# `get_init_context`, modeling_utils.py:3824 and :4435-4447), so the probe does too: there
# the last parameter is a head of its own even where the checkpoint ties it, where on the
# tied model it would be whatever precedes the head. The model is tied afterwards only so
# that a tied weight counts once. The class is the run's (argv[4], `ModelRules.auto_model`),
# which builds a vision-language checkpoint `AutoModelForCausalLM` does not map. Then
# `replace_with_bnb_linear` converts each `nn.Linear` and `Conv1D` that `should_convert_module`
# does not match (integrations/bitsandbytes.py:184-189, quantizers/quantizers_utils.py:26-37),
# and peft holds the weight of a layer left whole in float32 like every other parameter that
# is not 4-bit (`prepare_model_for_kbit_training`, peft 0.22.0 utils/other.py:233-238). So
# such a linear weight counts with the others.
SIZE_PROBE = r"""
import json, os, sys

import torch
import transformers
from transformers import AutoConfig
from transformers.quantizers.auto import AutoHfQuantizer


def ram_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        pass
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in ("total", "free", "page_total", "page_free", "v_total", "v_free", "x")
            ]

        status = Status()
        status.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total
    except (AttributeError, OSError):
        pass
    return None


config = AutoConfig.from_pretrained(sys.argv[1], revision=sys.argv[2] or None)
# As transformers' `get_hf_quantizer` reads it: a composite config may keep it on its text part.
stored = getattr(config, "quantization_config", None) or getattr(
    config.get_text_config(decoder=True), "quantization_config", None
)
# A method transformers does not know is one it skips, loading plain weights.
quantized = stored is not None and AutoHfQuantizer.supports_quant_method(stored)
skip = json.loads(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else []
# The class the run loads the model with (argv[4], `tune.auto_model_class`).
auto = getattr(transformers, (sys.argv[4:] or [""])[0] or "AutoModelForCausalLM")
linear = other = largest = experts = largest_linear = kept_whole = 0
if not quantized:
    from transformers.initialization import no_tie_weights
    from transformers.pytorch_utils import Conv1D
    from transformers.quantizers.base import HfQuantizer
    from transformers.quantizers.quantizers_utils import should_convert_module

    # Untied, as `from_pretrained` builds the model and its quantizer reads it, before any
    # weight is loaded and tied (`get_init_context`, modeling_utils.py:3824).
    with no_tie_weights(), torch.device("meta"):
        model = auto.from_config(config)
    whole = HfQuantizer.get_modules_to_not_convert(
        model, skip or None, model._keep_in_fp32_modules
    )
    # Tied as the loaded model is, so that a tied weight counts once.
    model.tie_weights()
    seen = set()
    for path, module in model.named_modules():
        skipped = not should_convert_module(path, whole)
        for name, parameter in module.named_parameters(recurse=False):
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            count = parameter.numel()
            # What transformers replaces for bitsandbytes: `nn.Linear` itself, not a
            # subclass, and its own `Conv1D`, where the modules it keeps whole do not name it.
            quantizable = (type(module) is torch.nn.Linear or isinstance(module, Conv1D)) and (
                name == "weight"
            )
            if quantizable and not skipped:
                linear += count
                largest_linear = max(largest_linear, count)
            else:
                if quantizable:
                    kept_whole += count
                other += count
                largest = max(largest, count)
                if "expert" in path:
                    experts += count
def gpu_memory():
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).total_memory, "cuda"
    if torch.backends.mps.is_available():
        # Metal's recommended working set: the ceiling of a run's MPS allocations under
        # litetune's watermark (quantized_base.py, "The memory a base is measured against").
        return torch.mps.recommended_max_memory(), "mps"
    return None, None


gpu_total_bytes, gpu = gpu_memory()
print(json.dumps({
    "linear_parameters": linear,
    "other_parameters": other,
    "largest_other": largest,
    "largest_linear": largest_linear,
    "kept_whole_parameters": kept_whole,
    "expert_parameters": experts,
    "quantized_already": quantized,
    "gpu_total_bytes": gpu_total_bytes,
    "gpu": gpu,
    "ram_bytes": ram_bytes(),
}))
"""


@dataclass(frozen=True)
class BaseSize:
    """The base's parameters by what 4-bit loading does to them, and the machine's memory."""

    linear_parameters: int
    other_parameters: int
    # The largest single tensor among `other_parameters`.
    largest_other: int
    gpu_total_bytes: int
    # Those of `other_parameters` in a mixture of experts' shared tensors.
    expert_parameters: int = 0
    quantized_already: bool = False
    ram_bytes: int | None = None
    # The largest weight among `linear_parameters`: training dequantizes each 4-bit layer
    # to a whole weight in the compute dtype, one layer at a time (bitsandbytes 0.51.0,
    # `MatMul4Bit.backward` in autograd/_functions.py, and the forward's dequantize-and-
    # linear fallback in backends/mps/ops.py and backends/cuda/ops.py), at
    # `DEQUANTIZED_BYTES` a parameter.
    largest_linear: int = 0
    # Which GPU `gpu_total_bytes` is: "cuda", the first device's total memory, or
    # "mps", Metal's recommended working set (above).
    gpu: str = "cuda"
    # The dtype the base trains in when it is not held in 4 bits: bfloat16 on CUDA,
    # float32 by default on mps. The run's, not the probe's: `decide` sets it.
    plain_dtype: str = COMPUTE_DTYPE
    # Those of `other_parameters` in linear layers transformers keeps out of the 4 bits:
    # the output head and its other defaults, or a run on pictures' `skip_modules`.
    kept_whole_parameters: int = 0

    @property
    def bfloat16_bytes(self) -> int:
        return (self.linear_parameters + self.other_parameters) * BFLOAT16_BYTES

    @property
    def needed_in_bfloat16(self) -> int:
        return self.bfloat16_bytes + LEAST_WORKING_BYTES

    @property
    def plain_bytes(self) -> int:
        """The base's weights in `plain_dtype`."""
        return (self.linear_parameters + self.other_parameters) * PLAIN_BYTES[self.plain_dtype]

    @property
    def needed_plain(self) -> int:
        """The least a run that keeps the base in `plain_dtype` needs."""
        return self.plain_bytes + LEAST_WORKING_BYTES

    @property
    def nf4_load_bytes(self) -> int:
        """The 4-bit base as it loads, before anything is converted to float32."""
        return int(self.linear_parameters * NF4_BYTES + self.other_parameters * BFLOAT16_BYTES)

    @property
    def needed_in_nf4(self) -> int:
        """The least the GPU must hold: the conversion to float32 at its largest tensor,
        or the converted base, a step's memory and the largest 4-bit layer as it is
        dequantized for its matmul (`DEQUANTIZED_BYTES`), whichever is more.

        The first is what torch had allocated when training began: 9.13 GiB computed
        and 9.15 measured on Qwen3-8B, 22.30 and 22.34 on Gemma 4 31B (2026-12-18).
        """
        held = self.linear_parameters * NF4_BYTES + self.other_parameters * UNQUANTIZED_BYTES
        training = held + LEAST_WORKING_BYTES + self.largest_linear * DEQUANTIZED_BYTES[self.gpu]
        return int(max(held + self.largest_other * BFLOAT16_BYTES, training))

    def as_dict(self) -> dict[str, Any]:
        return {
            "linear_parameters": self.linear_parameters,
            "other_parameters": self.other_parameters,
            "expert_parameters": self.expert_parameters,
            "kept_whole_parameters": self.kept_whole_parameters,
            "bfloat16_bytes": self.bfloat16_bytes,
            "needed_in_bfloat16": self.needed_in_bfloat16,
            # What mps's float32 default would need: on mps `auto` compares it first.
            "needed_in_float32": (self.linear_parameters + self.other_parameters)
            * PLAIN_BYTES["float32"]
            + LEAST_WORKING_BYTES,
            "needed_in_nf4": self.needed_in_nf4,
            "gpu_total_bytes": self.gpu_total_bytes,
            "ram_bytes": self.ram_bytes,
            "gpu": self.gpu,
            "plain_dtype": self.plain_dtype,
            "needed_plain": self.needed_plain,
        }


@dataclass(frozen=True)
class QuantizedBaseDecision:
    """Whether the base is loaded in 4 bits, who chose it, and on what numbers.

    `refusal` is set when the run cannot start, and the base is then neither.
    """

    quantized: bool
    asked: str
    reason: str
    size: BaseSize | None = None
    refusal: str | None = None
    # The checkpoint's own weights are quantized, and load that way.
    as_stored: bool = False
    # What the base is held in when it is not in 4 bits.
    plain_dtype: str = COMPUTE_DTYPE

    def __post_init__(self) -> None:
        if self.quantized and self.refusal is not None:
            raise ValueError("a refused run has no base to hold in 4 bits")

    def as_dict(self) -> dict[str, Any]:
        loaded = NF4 if self.quantized else "as stored" if self.as_stored else self.plain_dtype
        return {
            # What the base was held in; null for a run refused here, which loaded none.
            "base": None if self.refusal is not None else loaded,
            "asked": self.asked,
            "reason": self.reason,
            "refusal": self.refusal,
            "quantization": dict(QUANTIZATION) if self.quantized else None,
            "size": self.size.as_dict() if self.size is not None else None,
        }


def _gib(size: float) -> str:
    return f"{size / 2**30:.1f} GiB"


def _gpu_has(size: BaseSize) -> str:
    """What the GPU offers the base, in the words of the GPU it is."""
    if size.gpu == "mps":
        return f"Metal recommends at most {_gib(size.gpu_total_bytes)} for this Mac's GPU"
    return f"this GPU has {_gib(size.gpu_total_bytes)}"


def decide(
    asked: str,
    size: BaseSize | None,
    unknown: str = "",
    resumed: bool | None = None,
    plain_dtype: str = COMPUTE_DTYPE,
) -> QuantizedBaseDecision:
    """4 bits or `plain_dtype` for this base on this GPU. Pure.

    Against the GPU's total memory, not what is free at the moment: which base a
    run trains on changes what it scores, and must not turn on what else was
    using the GPU when it started. On mps that is Metal's recommended working set
    ("The memory a base is measured against", above).

    `plain_dtype` is what the run trains in when the base is not in 4 bits:
    bfloat16 on CUDA, and on mps the dtype `tune` decides there. On mps `auto` may
    answer bfloat16 instead (`_lighter_plain`), and the decision's `plain_dtype` says so.
    `size` is None when it could not be read, and `unknown` then says why. `auto`
    loads `plain_dtype` in that case, as every run did before this was asked.
    `resumed` is whether the checkpoint a `--resume` run continues was trained in
    4 bits: `auto` continues on that base wherever it is run, because an adapter is
    not continued against another one.
    """
    if size is not None:
        size = replace(size, plain_dtype=plain_dtype)
        lighter = _lighter_plain(asked, size, resumed)
        if lighter is not None:
            return lighter
    decision = _decide(asked, size, unknown, resumed, plain_dtype)
    return replace(decision, plain_dtype=plain_dtype)


def _lighter_plain(
    asked: str, size: BaseSize, resumed: bool | None
) -> QuantizedBaseDecision | None:
    """`auto` on mps, where the run trains in float32 unless told otherwise: a base whose
    float32 weights do not fit and whose bfloat16 ones do is loaded in bfloat16, a LoRA
    on mps measured in that dtype, rather than in 4 bits, which train in bfloat16 too and
    scored lower where both fit on CUDA. None everywhere else, `_decide`'s to answer."""
    if (
        asked != AUTO
        or resumed is not None
        or size.quantized_already
        or size.needed_plain <= size.gpu_total_bytes
        or size.needed_in_bfloat16 > size.gpu_total_bytes
    ):
        return None
    lighter = replace(size, plain_dtype=COMPUTE_DTYPE)
    reason = (
        f"{size.plain_dtype} does not fit and {COMPUTE_DTYPE} does, so it is loaded in "
        f"{COMPUTE_DTYPE}, not in 4 bits: its weights take {_gib(size.plain_bytes)} in "
        f"{size.plain_dtype} and {_gib(lighter.plain_bytes)} in {COMPUTE_DTYPE}, and "
        f"{_gpu_has(size)}"
    )
    return QuantizedBaseDecision(False, asked, reason, lighter, plain_dtype=COMPUTE_DTYPE)


def _decide(
    asked: str, size: BaseSize | None, unknown: str, resumed: bool | None, dtype: str
) -> QuantizedBaseDecision:
    if size is not None and size.quantized_already:
        reason = "the checkpoint's weights are quantized already"
        if asked != NF4:
            return QuantizedBaseDecision(
                False, asked, f"{reason}, and load as they are", as_stored=True
            )
        refusal = (
            f"{reason}, so {QUANTIZED_BASE_FLAG} nf4 has nothing to hold in 4 bits: pass the "
            "full-precision base it was made from"
        )
        return QuantizedBaseDecision(False, asked, refusal, refusal=refusal)
    if asked == NONE:
        return QuantizedBaseDecision(False, asked, f"{QUANTIZED_BASE_FLAG} none")
    kept = asked == AUTO and resumed is not None
    if kept and (not resumed or size is None or size.needed_in_nf4 <= size.gpu_total_bytes):
        held = "in 4 bits" if resumed else f"in {dtype}"
        return QuantizedBaseDecision(
            bool(resumed),
            asked,
            f"the checkpoint this run resumes trained on a base held {held}",
            size,
        )
    if size is None:
        reason = f"the base's size was not read ({unknown or 'not asked'})"
        if asked == NF4:
            return QuantizedBaseDecision(True, asked, f"{QUANTIZED_BASE_FLAG} nf4; {reason}")
        return QuantizedBaseDecision(False, asked, f"{reason}, so it is loaded in {dtype}")

    plain = f"its weights take {_gib(size.plain_bytes)} in {dtype} and {_gpu_has(size)}"
    fits = size.needed_plain <= size.gpu_total_bytes
    if asked == AUTO and fits and not kept:
        return QuantizedBaseDecision(False, asked, f"{dtype} fits: {plain}", size)
    if size.needed_in_nf4 > size.gpu_total_bytes:
        if size.nf4_load_bytes > size.gpu_total_bytes:
            needs = f"{_gib(size.nf4_load_bytes)} to load with its linear layers in 4 bits"
        else:
            needs = (
                f"{_gib(size.needed_in_nf4)} to train with its linear layers in 4 bits and the "
                "rest in float32"
            )
        refusal = f"the base does not fit this GPU in 4 bits: {plain}, and it needs {needs}"
        total = (size.linear_parameters + size.other_parameters) / 1e9
        if size.expert_parameters > size.linear_parameters:
            refusal += (
                f". {size.expert_parameters / 1e9:.1f} of its {total:.1f} billion parameters are a "
                "mixture of experts' shared tensors, which bitsandbytes leaves unquantized"
            )
        elif size.other_parameters > size.linear_parameters:
            refusal += (
                f". {size.other_parameters / 1e9:.1f} of its {total:.1f} billion parameters are "
                "embeddings and others bitsandbytes leaves unquantized"
            )
        if fits and kept:
            refusal += (
                f". It fits in {dtype}, but the checkpoint this run resumes trained in 4 bits: "
                "resume on a GPU with more memory, or start a new run"
            )
        elif fits:
            refusal += f". It fits in {dtype}: leave {QUANTIZED_BASE_FLAG} nf4 out"
        else:
            refusal += ". Train on a GPU with more memory, or a smaller base"
        return QuantizedBaseDecision(False, asked, refusal, size, refusal=refusal)
    if asked == NF4:
        return QuantizedBaseDecision(True, asked, f"{QUANTIZED_BASE_FLAG} nf4; {plain}", size)
    return QuantizedBaseDecision(True, asked, f"{dtype} does not fit: {plain}", size)


def out_of_memory_advice(decision: QuantizedBaseDecision | None) -> str:
    """What to say about 4 bits to a run that ran out of GPU memory, or "".

    Offered, never taken, and only where 4 bits take less: a base that is mostly
    embeddings takes more of them, its embeddings held in float32.
    """
    if decision is None or decision.quantized or decision.as_stored:
        return ""
    size = decision.size
    if size is not None:
        if size.needed_in_nf4 >= size.needed_plain:
            return ""
        return (
            f". {QUANTIZED_BASE_FLAG} nf4 holds the base in 4 bits, which takes less memory and "
            "scored lower where both were measured; that is a different run too"
        )
    return (
        ". If it ran out while loading, the base itself does not fit and neither of those helps"
        + ("" if decision.asked == NONE else f" ({decision.reason})")
        + f": {QUANTIZED_BASE_FLAG} nf4 holds it in 4 bits, as a different run"
    )


# The whole base in bfloat16 and what the merge and the save hold beside it: 60.6 GiB
# at its peak for Gemma 4 31B's 58.3 GiB (2026-12-19).
MERGE_MEMORY = 1.05


def merge_memory_warning(size: BaseSize | None) -> str | None:
    """What to say before training on a machine whose memory the merge may not fit."""
    if size is None or size.ram_bytes is None:
        return None
    needed = int(size.bfloat16_bytes * MERGE_MEMORY)
    if size.ram_bytes >= needed:
        return None
    return (
        f"the merge after training holds the whole base in main memory, about {_gib(needed)}, and "
        f"this machine has {_gib(size.ram_bytes)}: it may be killed there. The checkpoint is "
        "kept, and --resume with the same arguments on a machine with more memory repeats only "
        "the merge"
    )


def read_size(
    env: StageEnv,
    model: str,
    revision: str | None,
    timeout: int = SIZE_PROBE_TIMEOUT_S,
    skip_modules: Sequence[str] = (),
    auto_model: str | None = None,
) -> tuple[BaseSize | None, str]:
    """The base's size, or None and why it was not read. Never raises on an answer it cannot use.

    `skip_modules` is what the run keeps out of the 4 bits, as the training script's
    `skip_modules` names it; none leaves transformers' defaults. Linear layers kept out
    count as held whole. `auto_model` is the transformers auto class the run loads the
    model with (`ModelRules.auto_model`); none is `AutoModelForCausalLM`.
    """
    args = [model, revision or "", json.dumps(list(skip_modules)), auto_model or ""]
    try:
        proc = env.run(["python", "-c", SIZE_PROBE, *args], timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"building it from its config took more than {timeout}s"
    except (OSError, ValueError) as exc:
        return None, redact_text(f"{type(exc).__name__}: {exc}")
    if proc.returncode != 0:
        lines = redact_text(proc.stderr or "").strip().splitlines()
        # The exception's own line: some messages go on for several after it.
        named = [line for line in lines if re.match(r"[\w.]*(Error|Exception)\b", line)]
        why = (named or lines)[-1][:200] if lines else f"exit {proc.returncode}"
        logger.warning("the base's size could not be read: %s", why)
        return None, why
    lines = [line for line in (proc.stdout or "").splitlines() if line.strip()]
    try:
        answer: Mapping[str, Any] = json.loads(lines[-1])
        if answer["gpu_total_bytes"] is None:
            return None, "torch found no CUDA device and no MPS when asked for the GPU's memory"
        size = BaseSize(
            linear_parameters=int(answer["linear_parameters"]),
            other_parameters=int(answer["other_parameters"]),
            largest_other=int(answer["largest_other"]),
            largest_linear=int(answer["largest_linear"]),
            kept_whole_parameters=int(answer["kept_whole_parameters"]),
            expert_parameters=int(answer["expert_parameters"]),
            gpu_total_bytes=int(answer["gpu_total_bytes"]),
            quantized_already=bool(answer["quantized_already"]),
            ram_bytes=int(answer["ram_bytes"]) if answer.get("ram_bytes") else None,
            gpu=str(answer["gpu"]),
        )
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        return None, f"the size probe gave no usable answer ({type(exc).__name__})"
    if size.linear_parameters <= 0 and not size.quantized_already:
        return None, "the model built from its config has no linear layer bitsandbytes quantizes"
    return size, ""


# Spliced into `tune`'s training script, which runs in `envs.TRAIN_QLORA` when the
# config carries `quantization`. Cannot import litetune.
QUANTIZED_BASE_SOURCE = r'''

def load_quantized_base(auto_class, spec, torch, **kwargs):
    """The base with its linear layers in 4 bits, on the GPU, ready for an adapter.

    `prepare_model_for_kbit_training` freezes it, holds what stays unquantized in
    float32 and turns gradient checkpointing on: peft's own recipe, and the one the
    accuracy of this path was measured with.
    """
    from peft import prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig

    wanted = spec["quantization"]
    if spec.get("device") == "mps":
        keep_bitsandbytes_on_its_pytorch_path()
    # A run on pictures keeps the towers and the output head out of the 4 bits
    # (`skip_modules`): the bundle's encoders are exported from the towers as the base holds
    # them, and the merge must leave them so. Naming any module replaces transformers' own
    # default, the output head (`get_modules_to_not_convert`, quantizers/base.py:261-280 in
    # 5.27.1), so the list names it too.
    skip = wanted.get("skip_modules")
    model = auto_class.from_pretrained(
        spec["model"],
        dtype=getattr(torch, spec["dtype"]),
        attn_implementation=spec["attn_implementation"],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=wanted["type"],
            bnb_4bit_use_double_quant=wanted["double_quant"],
            bnb_4bit_compute_dtype=getattr(torch, wanted["compute_dtype"]),
            **({"llm_int8_skip_modules": list(skip)} if skip else {})
        ),
        # The first CUDA device, as it always was; on a Mac, Apple's GPU by its name.
        device_map={"": "mps" if spec.get("device") == "mps" else 0},
        **kwargs
    )
    if skip:
        import bitsandbytes as bnb

        caught = four_bit_under(
            model, skip, lambda module: isinstance(module, bnb.nn.Linear4bit)
        )
        if caught:
            raise RunRefused(
                "%d layers under modules this run keeps out of the 4 bits were loaded in 4 bits,"
                " %s among them: the adapter would be trained against towers the merged"
                " checkpoint does not carry" % (len(caught), caught[0])
            )
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)


def four_bit_under(model, skip, is_quantized):
    """The names of `model`'s 4-bit modules that sit under a module `skip` names in full
    (`model.vision_tower` holds `model.vision_tower.encoder.layers.0.mlp.down_proj.linear`)."""
    return [
        name
        for name, module in model.named_modules()
        if is_quantized(module)
        and any(name == key or name.startswith(key + ".") for key in skip)
    ]


def dequantize_into(base, quantized, container, dequantize, is_quantized):
    """Copy the weights the adapter was trained against into `base`, in its dtype.

    `quantized` is the trained model, unwrapped from peft: a layer it adapted holds
    the 4-bit one as `base_layer`. Read from there, not from a second load, so what
    is merged into is what was trained on. With a `container`, only the modules
    under it: the rest (a multimodal checkpoint's towers) took no part in training
    on text and keep the checkpoint's own weights.
    """
    copied = []
    for name, module in quantized.named_modules():
        if not is_quantized(module):
            continue
        if name.endswith(".base_layer"):
            name = name[: -len(".base_layer")]
        if container and container not in name.split("."):
            continue
        weight = dequantize(module)
        target = base.get_submodule(name).weight
        if tuple(target.shape) != tuple(weight.shape):
            raise RunRefused(
                "%s is %s in the base and %s in the 4-bit model"
                % (name, tuple(target.shape), tuple(weight.shape))
            )
        target.data.copy_(weight.to(dtype=target.dtype, device=target.device))
        copied.append(name)
    if not copied:
        raise RunRefused("no 4-bit layer was found in the trained model, so nothing to merge into")
    return copied


def merge_into_dequantized_base(
    auto_class, spec, model, adapter_dir, container, torch, before=None, **kwargs
):
    """The checkpoint `convert` reads: the NF4 weights, dequantized, plus the saved adapter.

    On the CPU, in the training dtype: the whole base is held in memory there. What
    was not quantized comes from this load, so `kwargs` names the revision trained on.
    `before`, when given, is called with the base as loaded, before the 4-bit weights are
    copied into it and before the merge: the frozen tensors are read there
    (`frozen_digests`), so a copy that reached one of them shows as a change.
    """
    import bitsandbytes as bnb
    from peft import PeftModel

    base = auto_class.from_pretrained(
        spec["model"],
        dtype=getattr(torch, spec["dtype"]),
        attn_implementation=spec["attn_implementation"],
        **kwargs
    )
    if before is not None:
        before(base)
    with torch.no_grad():
        copied = dequantize_into(
            base,
            model.get_base_model(),
            container,
            lambda module: bnb.functional.dequantize_4bit(
                module.weight.data, module.weight.quant_state
            ),
            lambda module: isinstance(module, bnb.nn.Linear4bit),
        )
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    return merged, {
        **spec["quantization"],
        "merged_into": "the dequantized 4-bit weights",
        "layers_dequantized": len(copied),
        "bitsandbytes": bnb.__version__,
        **({"mps_kernels": mps_kernels()} if spec.get("device") == "mps" else {}),
    }


# Why a run on mps does not take bitsandbytes' Hub kernels, as recorded.
HUB_KERNELS_BLOCKED = (
    "litetune keeps bitsandbytes on its PyTorch path on mps: its Hub kernels are code no "
    "environment pins, fetched at a reference that can move"
)


def keep_bitsandbytes_on_its_pytorch_path():
    """Every Mac runs the 4-bit layers the same way. On macOS 26 or later bitsandbytes
    0.51.0 fetches compiled Metal kernels at the first 4-bit operation, from
    `kernels-community/bitsandbytes-mps` at `version=1`, and runs plain PyTorch on an
    older macOS or when that fetch fails (`backends/mps/ops.py:34-50`). It has no setting
    to turn that off; `_kernel_load_failed`, the flag it pre-sets on an older macOS, makes
    `_get_kernel` return None before trying. Hub code is kept out for the same reason
    `USE_HUB_KERNELS=NO` keeps transformers' out (envs.py)."""
    from bitsandbytes.backends.mps import ops

    ops._kernel_load_failed = True


def mps_kernels():
    """Which code ran the 4-bit layers on mps, read after training from the module that
    decided (`keep_bitsandbytes_on_its_pytorch_path`)."""
    import platform
    import re

    macos = platform.mac_ver()[0] or None
    try:
        from bitsandbytes.backends.mps import ops
    except ImportError as exc:
        return {"hub_kernel": None, "why": "%s: %s" % (type(exc).__name__, exc), "macos": macos}
    kernel = getattr(ops, "_kernel", None)
    found = re.search(r"/snapshots/([0-9a-f]{40})/", getattr(kernel, "__file__", None) or "")
    record = {
        "hub_kernel": kernel is not None,
        "repo": "kernels-community/bitsandbytes-mps",
        "revision": found.group(1) if found else None,
        "macos": macos,
    }
    if kernel is None and getattr(ops, "_kernel_load_failed", False):
        record["why"] = HUB_KERNELS_BLOCKED
    return record
'''
