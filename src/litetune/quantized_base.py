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
from collections.abc import Mapping
from dataclasses import dataclass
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
# A parameter of a 4-bit linear layer, with its share of the block scales: one for
# 64 parameters, themselves quantized to 8 bits with a float32 pair for 256 of them
# (the QLoRA paper's double quantization, 0.127 bits a parameter).
NF4_BYTES = (4 + 0.127) / 8
# Everything else -- embeddings, the output head, norms, and any parameter that is
# not a linear layer's weight -- which `prepare_model_for_kbit_training` holds in
# float32, converting one tensor at a time with both copies in memory.
UNQUANTIZED_BYTES = 4

SIZE_PROBE_TIMEOUT_S = 180

# Builds the model `tune` would load on torch's meta device, from its config alone,
# and counts what 4-bit loading does to each parameter. From the model and not from
# the checkpoint's tensors, which name things the load drops (a vision tower the
# text class ignores) or rearranges (experts stored one by one and held as a single
# tensor). No weight is read or downloaded. Prints one JSON line.
SIZE_PROBE = r"""
import json, os, sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM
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
linear = other = largest = experts = 0
if not quantized:
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    model.tie_weights()
    head = model.get_output_embeddings()
    seen = set()
    for path, module in model.named_modules():
        for name, parameter in module.named_parameters(recurse=False):
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            count = parameter.numel()
            # What transformers replaces for bitsandbytes: `nn.Linear` itself, not a
            # subclass, with the output head left out.
            if type(module) is torch.nn.Linear and module is not head and name == "weight":
                linear += count
            else:
                other += count
                largest = max(largest, count)
                if "expert" in path:
                    experts += count
print(json.dumps({
    "linear_parameters": linear,
    "other_parameters": other,
    "largest_other": largest,
    "expert_parameters": experts,
    "quantized_already": quantized,
    "gpu_total_bytes": (
        torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None
    ),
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

    @property
    def bfloat16_bytes(self) -> int:
        return (self.linear_parameters + self.other_parameters) * BFLOAT16_BYTES

    @property
    def needed_in_bfloat16(self) -> int:
        return self.bfloat16_bytes + LEAST_WORKING_BYTES

    @property
    def nf4_load_bytes(self) -> int:
        """The 4-bit base as it loads, before anything is converted to float32."""
        return int(self.linear_parameters * NF4_BYTES + self.other_parameters * BFLOAT16_BYTES)

    @property
    def needed_in_nf4(self) -> int:
        """The least the GPU must hold: the conversion to float32 at its largest tensor,
        or the converted base and a step's memory, whichever is more.

        The first is what torch had allocated when training began: 9.13 GiB computed
        and 9.15 measured on Qwen3-8B, 22.31 and 22.34 on Gemma 4 31B (2026-12-18).
        """
        held = self.linear_parameters * NF4_BYTES + self.other_parameters * UNQUANTIZED_BYTES
        return int(max(held + self.largest_other * BFLOAT16_BYTES, held + LEAST_WORKING_BYTES))

    def as_dict(self) -> dict[str, Any]:
        return {
            "linear_parameters": self.linear_parameters,
            "other_parameters": self.other_parameters,
            "expert_parameters": self.expert_parameters,
            "bfloat16_bytes": self.bfloat16_bytes,
            "needed_in_bfloat16": self.needed_in_bfloat16,
            "needed_in_nf4": self.needed_in_nf4,
            "gpu_total_bytes": self.gpu_total_bytes,
            "ram_bytes": self.ram_bytes,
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

    def __post_init__(self) -> None:
        if self.quantized and self.refusal is not None:
            raise ValueError("a refused run has no base to hold in 4 bits")

    def as_dict(self) -> dict[str, Any]:
        loaded = NF4 if self.quantized else "as stored" if self.as_stored else COMPUTE_DTYPE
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


def decide(
    asked: str, size: BaseSize | None, unknown: str = "", resumed: bool | None = None
) -> QuantizedBaseDecision:
    """4 bits or bfloat16 for this base on this GPU. Pure.

    Against the GPU's total memory, not what is free at the moment: which base a
    run trains on changes what it scores, and must not turn on what else was
    using the GPU when it started.

    `size` is None when it could not be read, and `unknown` then says why. `auto`
    loads bfloat16 in that case, as every run did before this was asked.
    `resumed` is whether the checkpoint a `--resume` run continues was trained in
    4 bits: `auto` continues on that base wherever it is run, because an adapter is
    not continued against another one.
    """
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
        held = "in 4 bits" if resumed else "in bfloat16"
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
        return QuantizedBaseDecision(False, asked, f"{reason}, so it is loaded in bfloat16")

    plain = (
        f"its weights take {_gib(size.bfloat16_bytes)} in bfloat16 and this GPU has "
        f"{_gib(size.gpu_total_bytes)}"
    )
    fits = size.needed_in_bfloat16 <= size.gpu_total_bytes
    if asked == AUTO and fits and not kept:
        return QuantizedBaseDecision(False, asked, f"bfloat16 fits: {plain}", size)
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
                ". It fits in bfloat16, but the checkpoint this run resumes trained in 4 bits: "
                "resume on a GPU with more memory, or start a new run"
            )
        elif fits:
            refusal += f". It fits in bfloat16: leave {QUANTIZED_BASE_FLAG} nf4 out"
        else:
            refusal += ". Train on a GPU with more memory, or a smaller base"
        return QuantizedBaseDecision(False, asked, refusal, size, refusal=refusal)
    if asked == NF4:
        return QuantizedBaseDecision(True, asked, f"{QUANTIZED_BASE_FLAG} nf4; {plain}", size)
    return QuantizedBaseDecision(True, asked, f"bfloat16 does not fit: {plain}", size)


def out_of_memory_advice(decision: QuantizedBaseDecision | None) -> str:
    """What to say about 4 bits to a run that ran out of GPU memory, or "".

    Offered, never taken, and only where 4 bits take less: a base that is mostly
    embeddings takes more of them, its embeddings held in float32.
    """
    if decision is None or decision.quantized or decision.as_stored:
        return ""
    size = decision.size
    if size is not None:
        if size.needed_in_nf4 >= size.needed_in_bfloat16:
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
    env: StageEnv, model: str, revision: str | None, timeout: int = SIZE_PROBE_TIMEOUT_S
) -> tuple[BaseSize | None, str]:
    """The base's size, or None and why it was not read. Never raises on an answer it cannot use."""
    try:
        proc = env.run(["python", "-c", SIZE_PROBE, model, revision or ""], timeout=timeout)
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
            return None, "torch found no CUDA device when asked for the GPU's memory"
        size = BaseSize(
            linear_parameters=int(answer["linear_parameters"]),
            other_parameters=int(answer["other_parameters"]),
            largest_other=int(answer["largest_other"]),
            expert_parameters=int(answer["expert_parameters"]),
            gpu_total_bytes=int(answer["gpu_total_bytes"]),
            quantized_already=bool(answer["quantized_already"]),
            ram_bytes=int(answer["ram_bytes"]) if answer.get("ram_bytes") else None,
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
    """The base with its linear layers in 4 bits, on the first GPU, ready for an adapter.

    `prepare_model_for_kbit_training` freezes it, holds what stays unquantized in
    float32 and turns gradient checkpointing on: peft's own recipe, and the one the
    accuracy of this path was measured with.
    """
    from peft import prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig

    wanted = spec["quantization"]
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
        device_map={"": 0},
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
    }
'''
