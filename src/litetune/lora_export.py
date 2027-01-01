"""Export a base `.litertlm` with LoRA input slots, and the adapter files that fit it.

Two routes, chosen by the family's `models.ModelRules.lora_slots_exporter`:
FunctionGemma and Gemma 3 through litert-torch's authored-model builder
(`BASE_SCRIPT`), every other family with a rule through `export_hf` (below).

In the litert-torch litetune pins, `export_hf` has no LoRA inputs, and only
the older authored-model path, `litert_torch.generative.utilities.converter`,
gives a model's `prefill_*` and `decode` signatures the inputs LiteRT-LM v0.20.0
binds an adapter to (`convert_to_litert(..., lora_ranks=[R])`), for the
families it has a builder for. Three things in that path are wrong for this use,
and `BASE_SCRIPT` patches each, as LiteRT-LM's own FunctionGemma LoRA colab does
for the first two:

1. Gemma 3's decoder (`examples/gemma3/decoder.py`) takes no `lora` argument and
   so never reaches its attention's LoRA path;
2. the converter names the LoRA signatures `prefill_128_lora_r16` and
   `decode_lora_r16`, while the runtime binds an adapter to `prefill_*` and
   `decode` only;
3. `LoRA._from_tensor_generator` sizes the k and v slots as one KV group's
   `head_dim` -- right only when there is one group (Gemma 3 270M and 1B), so
   the slots are sized from `lora.slot_shapes` instead, which every family
   shares.

The same script, with no rank, exports a checkpoint without slots through the
same converter, quantizer and signatures: the merged model a base-plus-adapter is
compared with, so that a difference between the two is the delivery's and not
the exporter's.

After the export the script reads the TFLite model back and checks every
signature's LoRA inputs against `lora.slot_shapes`: every name, shape and
float32 dtype on `prefill_*` and `decode`, no LoRA input on any other signature,
no quantization on any of them. The parent then writes the GPU activation key as
`export` does (`export.repack_bundle`) and the `litetune.lora_base` section.

Every other family with a rule here (`models.ModelRules.lora_slots_exporter ==
"export_hf"`) exports through `export_hf`, the exporter `convert` uses, run by
`export.run_export` with the plan `convert` builds for the same checkpoint, so a
merged twin at rank 0 is exported as `convert` exports it (not byte for byte:
every builder pack stamps its own uuid and time). `export_hf` has no LoRA inputs in the pinned
litert-torch; google-ai-edge/litert-torch#1321 adds them and is not in any
release or nightly (read 2026-12-05 up to litert-torch-nightly
0.11.0.dev20261205). `HF_SLOTS_SCRIPT` applies that pull request's mechanism in
the exporter's own process: a forward hook on the q, k, v and o projection of
every layer that has them (with targets `all`, on every layer's MLP gate, up and
down too, under `lora.MLP_SLOT_OFFSETS`) adds `(x @ A) @ B` when weights are
bound, and the prefill and decode modules take a `lora` keyword that binds them.
It hooks the module the exportable traces, which for Qwen 3.5 is a static copy
of the checkpoint (`model_ext/qwen3_5`), not the checkpoint. Unlike the pull
request it gives the LoRA inputs to the `prefill_*` and `decode` signatures
themselves rather than to `*_lora_r<rank>` copies, since those two are the names
the runtime binds; it passes them as a plain mapping from slot name to tensor
rather than litert-torch's `LoRA` class, so a slot keeps its layer's own index
(the runtime reads the name `lora_<key>`); and it covers the MLP. It refuses
to run unless the installed files it reaches into are the ones it was written
against (`HF_PATCHED_SOURCES`), and unless every hooked
projection received bound weights while each signature was traced.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal

from litetune import (
    decision_section,
    envs,
    export,
    int4_gptq,
    llm_images,
    lora,
    models,
    owned,
    structured,
)
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.owned import output_root
from litetune.recipes import readback_recipe
from litetune.storage import hash_file

logger = logging.getLogger(__name__)

BASE_TIMEOUT_S = 3600
READ_TIMEOUT_S = 600
STDERR_TAIL_CHARS = 2000

SLOTS_CHECK = "LoRA input slots match the runtime's contract"
EXPORT_CHECK = "base exported"
SECTION_CHECK = "litetune.lora_base section written and read back"

# litetune's recipe names, as the converter's `quantize` flag spells them
# (`converter.get_quant_recipe_from_flag`). The converter quantises through its
# own path, not `export_hf`'s, so a name maps only where the two mean the same
# recipe; every other is refused by name rather than approximated.
LEGACY_RECIPES = {
    "none": "none",
    "dynamic_wi8_afp32": "dynamic_int8",
    "weight_only_wi8_afp32": "weight_only_int8",
    "dynamic_wi4b32_afp32": "dynamic_int4_block32",
}
DEFAULT_PREFILL_LENGTHS = (128,)
DEFAULT_KV_CACHE_LENGTH = 2048

# What `HF_SLOTS_SCRIPT` hooks: q, k, v and o of every layer that has them, or
# those and every layer's gate, up and down (`lora.MLP_SLOT_OFFSETS`).
SLOT_TARGETS_ATTENTION: Final = "attention"
SLOT_TARGETS_ALL: Final = "all"
SlotTargets = Literal["attention", "all"]

# The two exporters a family's rule can name (`models.ModelRules.lora_slots_exporter`).
LEGACY_BUILDER = "gemma3"
EXPORT_HF = "export_hf"
# `export_hf`'s name for no quantization (`export_lib.maybe_quantize_model`): the
# float32 base and twin the parity check compares.
FLOAT_RECIPE = "none"

# sha256 of every installed litert-torch file whose internals `HF_SLOTS_SCRIPT` relies
# on, as litert-torch 0.11.1 (EXPORT's pin) ships them: `export_lib` for
# `get_prefill_decode_exportable_cls` and the loop that traces each module's
# `get_sample_inputs`, the three module files for the `forward` keywords the wrapper
# passes through (the classes that function returns when `model_ext` has none of its own
# for the model type, as for qwen3, qwen2 and llama; a class of `model_ext`'s is wrapped
# the same way, and a projection it reaches without calling the module fails the
# script's check that every hooked projection received weights), the routing of a model
# type to classes of its own (`model_ext/exportables.py` and `model_ext/extension.py`,
# and the two families' `extension.py`), the config whose flags fuse projections
# (`core/exportable_module_config.py`), and three of Qwen 3.5's: the wrapper that traces
# a static copy of the checkpoint (`static_model`, where the script hooks), that copy's
# layers (`self_attn` on full-attention layers, `linear_attn` on the others, `mlp` on
# each), and the patch that would swap q_proj or gate_proj for fused modules under
# export flags litetune does not pass (`model_ext/qwen3_5/patch.py`); and two of Gemma
# 4's: its exportable classes, which take the per-layer embeddings beside the embeddings
# and run `model.model.language_model` (`model_ext/gemma4/exportable_module.py`), and
# the patch that would replace the attention under `fuse_qkv` or `use_rope_composite`
# and the MLP under `fuse_gate_up` (`model_ext/gemma4/patch.py`). litetune passes
# `use_rope_composite=False` and `apply_gpu_composites=False`
# (`export.EXPORTER_SETTINGS`), and the other two follow the latter when unset
# (`_GPU_OPTIMIZATION_FLAGS` in `core/exportable_module_config.py`). The LoRA inputs are
# a plain mapping of the names the runtime binds, so nothing of litert-torch's own LoRA
# classes is relied on.
HF_PATCHED_SOURCES = {
    "litert_torch/generative/export_hf/core/exportable_module_config.py": (
        "56e83c210435fb2973f3a6d2fa2887eeb56892498459571a3b98debd0857e105"
    ),
    "litert_torch/generative/export_hf/model_ext/extension.py": (
        "002884cc479a1b3dab3107328965bf2cd952528f85f0bff89b4e57c00bcda1fb"
    ),
    "litert_torch/generative/export_hf/model_ext/gemma4/extension.py": (
        "033bde557643ea6d2cbd24511f4267c3552d7aa3162326f4901157aa0215a86e"
    ),
    "litert_torch/generative/export_hf/model_ext/qwen3_5/extension.py": (
        "6b10e750385630a9394b1e1eb1e670405bb3fa9191461d8e462b5fffd74fc9dc"
    ),
    "litert_torch/generative/export_hf/model_ext/gemma4/exportable_module.py": (
        "b4fad2fb90e0f7bb3c38b3347f97592fd5f655899de9af2745ac5669fc1abc64"
    ),
    "litert_torch/generative/export_hf/model_ext/gemma4/patch.py": (
        "e3acf122978f8b169313b19e4cd28e5c67f44f1c0dccd9bf9d87bdac2716d6d4"
    ),
    "litert_torch/generative/export_hf/core/export_lib.py": (
        "91e0f54a707638eb76e4e49c0325fc2ec58dd746bdccd905d85db6d3f6ad021b"
    ),
    "litert_torch/generative/export_hf/core/exportable_module.py": (
        "dc2199f48fd69e89c9e02f8f830c291278a8c3d4ddf51b4cf095815284d556ea"
    ),
    "litert_torch/generative/export_hf/core/external_emb/exportable_module.py": (
        "2bd1def71a6517c3607a097178b2112dc510efc7c75841082b56d751a3844a1e"
    ),
    "litert_torch/generative/export_hf/core/split_cache/exportable_module.py": (
        "93aeca1b809e9d32653b9b7de38ffbcc6d3b889ca2dd1bf5e7d8969794872ae7"
    ),
    "litert_torch/generative/export_hf/model_ext/exportables.py": (
        "1d22fbcbac4b8fe1c274c7a1670a180c9633c0d0ae98aa7ce85a8ec00840dc07"
    ),
    "litert_torch/generative/export_hf/model_ext/qwen3_5/exportable_module.py": (
        "9562affb1d45cb6ded538eda0c7b06451b0eb22595439ce66ce8b16663b0c05f"
    ),
    "litert_torch/generative/export_hf/model_ext/qwen3_5/modeling_qwen3_5_static.py": (
        "8c4ec9e304cba5ddc974f755497f7ba648a6d18a57f54bb689b7480c2236be04"
    ),
    "litert_torch/generative/export_hf/model_ext/qwen3_5/patch.py": (
        "914b4889dad5ef27214c6d300b7f5dab18034fc97ee31d30bbc7bca486c89fbf"
    ),
}


# What `BASE_SCRIPT` prints, at the start of a line on stderr, when it refuses the
# checkpoint or the readback refuses its weights (as `tune.RUN_REFUSED_MARKER`): the one
# non-zero exit read as a failed export. Any other -- a crash, a kill, memory or disk
# running out -- is a fact about the run, not the model, and is read as unperformed.
BASE_REFUSED_MARKER = "litetune-base-refused: "

BASE_SCRIPT = r'''
"""Export a checkpoint through litert-torch's converter. Spec: argv[1]; result: argv[2]."""
import glob
import hashlib
import importlib.machinery
import json
import os
import shutil
import sys
import types
from pathlib import Path

# litert_torch.generative.layers.lora imports TensorFlow's flatbuffer schema
# module; ai_edge_litert ships the same generated module, and TensorFlow is not
# in this environment. Specs on the shims, because torch._dynamo calls find_spec.
from ai_edge_litert import schema_py_generated as _schema

for _name in ("tensorflow", "tensorflow.lite", "tensorflow.lite.python"):
    _mod = sys.modules.setdefault(_name, types.ModuleType(_name))
    _mod.__spec__ = importlib.machinery.ModuleSpec(_name, None, is_package=True)
    _mod.__path__ = []
sys.modules["tensorflow.lite.python.schema_py_generated"] = _schema
sys.modules["tensorflow.lite.python"].schema_py_generated = _schema

import torch
from torch.utils import _pytree as pytree
from litert_torch.generative.layers import kv_cache as kv_lib
from litert_torch.generative.layers import lora as lora_utils
from litert_torch.generative.utilities import converter
from litert_torch.generative.utilities import litertlm_builder
from litert_torch.generative.utilities.export_config import ExportConfig


def keep_weights_inline(builder):
    """Make the builder class write every model's weights in its graph. From 0.20.0 on its
    `build` moves them into sections of their own unless told otherwise, which needs LiteRT-LM
    0.19.0 (`MIN_RUNTIME_VERSION_FOR_EXTERNAL_WEIGHTS`), and `build_litertlm` does not say."""
    import functools

    builder.build = functools.partialmethod(builder.build, weights_in_model_graph=True)


def weight_sections(path):
    """How many sections of weights outside their model's graph the bundle has."""
    import io

    from litert_lm_builder import litertlm_core, litertlm_peek

    listed = litertlm_peek.read_litertlm_header(str(path), io.StringIO()).SectionMetadata()
    kinds = [
        litertlm_core.any_section_data_type_to_string(listed.Objects(i).DataType())
        for i in range(listed.ObjectsLength())
    ]
    return kinds.count("TFLiteWeights")


MLP_OFFSETS = {"gate": 1000, "up": 2000, "down": 3000}


class SlottedLoRA:
    """Attention LoRA (litert-torch's own entries) and, per layer, the MLP's gate, up, down.

    Flattened under the names the runtime binds: attention as litert-torch names
    it, the MLP as `atten_q_{a,b}_prime_weight_<offset + layer>` (lora.MLP_SLOT_OFFSETS).
    """

    def __init__(self, adapters, mlp):
        self.adapters, self.mlp = tuple(adapters), tuple(mlp)

    def get_rank(self):
        return self.adapters[0].attention.query.a_prime.shape[1]


def _flatten_slotted(obj):
    flat, (attn_names, _) = lora_utils._flatten_lora(lora_utils.LoRA(obj.adapters))
    values, names = list(flat), list(attn_names)
    for layer, weights in enumerate(obj.mlp):
        for proj, w in zip(("gate", "up", "down"), weights):
            for half, t in (("a", w.a_prime), ("b", w.b_prime)):
                values.append(t)
                names.append(f"atten_q_{half}_prime_weight_{MLP_OFFSETS[proj] + layer}")
    return values, [names, len(obj.adapters)]


def _unflatten_slotted(values, context):
    names, layers = context
    n_attn = layers * 8
    attn = lora_utils._unflatten_lora(list(values[:n_attn]), (names[:n_attn], []))
    rest = list(values[n_attn:])
    mlp = []
    for layer in range(layers):
        ws = []
        for _ in range(3):
            a, b = rest.pop(0), rest.pop(0)
            ws.append(lora_utils.LoRAWeight(a_prime=a, b_prime=b))
        mlp.append(tuple(ws))
    return SlottedLoRA(attn.adapters, mlp)


def _flatten_slotted_with_keys(obj):
    values, (names, _) = _flatten_slotted(obj)
    return [(pytree.MappingKey(k), v) for k, v in zip(names, values)], names


def register_slotted():
    pytree.register_pytree_node(
        SlottedLoRA, _flatten_slotted, _unflatten_slotted,
        flatten_with_keys_fn=_flatten_slotted_with_keys, serialized_type_name="",
    )


def ff_with_lora(ff, x, weights):
    """Gemma 3's gated feed-forward with LoRA on gate, up and down: PEFT's, term for term."""
    if not ff.config.use_separate_gating:
        raise SystemExit("MLP slots need a feed-forward with separate gating")
    gate_w, up_w, down_w = weights
    xn = ff.pre_ff_norm(x)
    gate = ff.w1(xn) + torch.matmul(torch.matmul(xn, gate_w.a_prime), gate_w.b_prime)
    up = ff.w3(xn) + torch.matmul(torch.matmul(xn, up_w.a_prime), up_w.b_prime)
    h = ff.act(gate) * up
    out = ff.w2(h) + torch.matmul(torch.matmul(h, down_w.a_prime), down_w.b_prime)
    return ff.post_ff_norm(out)


def patch_gemma3():
    from litert_torch.generative.examples.gemma3 import decoder as g3

    rope_lib, kv_utils = g3.rotary_pos_emb, g3.kv_utils

    def block_forward(self, x, rope=None, mask=None, input_pos=None, kv_cache=None, lora=None):
        attn_lora, mlp_lora = lora if isinstance(lora, tuple) else (lora, None)
        attn_out, kv = self.atten_func(
            self.pre_atten_norm(x), rope, mask, input_pos, kv_cache, attn_lora
        )
        x = x + self.post_atten_norm(attn_out)
        ff_out = self.ff(x) if mlp_lora is None else ff_with_lora(self.ff, x, mlp_lora)
        return x + ff_out, kv

    def decoder_forward(self, tokens, input_pos, kv_cache, input_embeds=None, mask=None,
                        image_indices=None, lora=None, export_config=None):
        if input_embeds is None:
            input_embeds = self.tok_embedding(tokens)
            if self.config.embedding_scale is not None:
                input_embeds = input_embeds * self.config.embedding_scale
        head_dim = self.config.block_config(0).attn_config.head_dim
        bases = [self.config.block_config(i).attn_config.rotary_base
                 for i in range(self.config.num_layers)]
        rope = [rope_lib.build_rope(input_pos, head_dim, base) for base in bases]
        if mask is None:
            mask = self.mask_cache.index_select(2, input_pos)[:, :, :, : kv_cache.get_max_seq_len()]
        masks = [self.get_local_global_attention_mask(
                    mask[i] if isinstance(mask, list) else mask,
                    self.config.block_config(i).attn_config.attn_type, input_pos,
                    self.config.block_config(i).attn_config.sliding_window_size)
                 for i in range(self.config.num_layers)]
        x, entries = input_embeds, []
        for i, block in enumerate(self.transformer_blocks):
            if lora is None:
                entry = None
            elif isinstance(lora, SlottedLoRA):
                entry = (lora.adapters[i], lora.mlp[i])
            else:
                entry = lora.adapters[i]
            x, kv = block(x, rope[i], masks[i], input_pos, kv_cache.caches[i], lora=entry)
            entries.append(kv)
        cache = kv_utils.KVCache(tuple(entries))
        prefill = torch.numel(input_pos) > 1
        if export_config is not None and prefill and not export_config.output_logits_on_prefill:
            return {"kv_cache": cache}
        return {"logits": self.lm_head(self.final_norm(x)), "kv_cache": cache}

    g3.DecoderBlock.forward = block_forward
    g3.Decoder.forward = torch.inference_mode(decoder_forward)
    return g3


def patch_slot_shapes(mlp=False):
    """Size k and v slots for every KV group, q and o for every head; and the MLP's."""
    def generator(tensor_generator, rank, config, dtype=torch.float32):
        adapters = []
        for i in range(config.num_layers):
            attn = config.block_config(i).attn_config
            q_out = attn.num_heads * attn.head_dim
            kv_out = attn.num_query_groups * attn.head_dim
            emb = config.embedding_dim

            def w(a, b):
                return lora_utils.LoRAWeight(
                    a_prime=tensor_generator(a, dtype), b_prime=tensor_generator(b, dtype)
                )

            adapters.append(lora_utils.LoRAEntry(attention=lora_utils.AttentionLoRA(
                query=w((emb, rank), (rank, q_out)),
                key=w((emb, rank), (rank, kv_out)),
                value=w((emb, rank), (rank, kv_out)),
                output=w((q_out, rank), (rank, emb)),
            )))
        if not mlp:
            return lora_utils.LoRA(tuple(adapters))
        layers = []
        for i in range(config.num_layers):
            inter = config.block_config(i).ff_config.intermediate_size
            emb = config.embedding_dim

            def w2(a, b):
                return lora_utils.LoRAWeight(
                    a_prime=tensor_generator(a, dtype), b_prime=tensor_generator(b, dtype)
                )

            layers.append((
                w2((emb, rank), (rank, inter)),
                w2((emb, rank), (rank, inter)),
                w2((inter, rank), (rank, emb)),
            ))
        return SlottedLoRA(adapters, layers)

    lora_utils.LoRA._from_tensor_generator = classmethod(
        lambda cls, tensor_generator, rank, config, dtype=torch.float32: generator(
            tensor_generator, rank, config, dtype))


def patch_signature_names():
    """The LoRA signatures under the names the runtime binds: prefill_N and decode."""
    original = converter._add_signatures

    def add(conv, model, prefill_lens, kv_len, pv_size, pv_len, config, loras, ec,
            signature_prefix=""):
        lora = next((l for l in loras if l is not None), None)
        if lora is None:
            return original(conv, model, prefill_lens, kv_len, pv_size, pv_len, config, loras, ec,
                            signature_prefix)
        mod = converter.ExportableModule(model, export_config=ec).eval()
        pkv = converter.kv_utils.KVCache.from_model_config(
            kv_len, config, kv_layout=ec.kvcache_layout)
        dkv = converter.kv_utils.KVCache.from_model_config(
            kv_len, config, batch_size=ec.decode_batch_size, kv_layout=ec.kvcache_layout)
        for n in prefill_lens:
            kw = {"tokens": torch.zeros((1, n), dtype=torch.int),
                  "input_pos": torch.arange(0, n, dtype=torch.int),
                  "kv_cache": pkv, "lora": lora}
            if ec.mask_as_input:
                m = converter._build_mask([n], kv_len, config.causal_mask_value)
                kw["mask"] = m[0] if isinstance(m, list) else m
            conv.add_signature(f"{signature_prefix}prefill_{n}", mod, sample_kwargs=kw)
        kw = {"tokens": torch.zeros((ec.decode_batch_size, 1), dtype=torch.int),
              "input_pos": torch.tensor([0], dtype=torch.int), "kv_cache": dkv, "lora": lora}
        if ec.mask_as_input:
            kw["mask"] = converter._build_mask(1, kv_len, config.causal_mask_value)
        conv.add_signature(f"{signature_prefix}decode", mod, sample_kwargs=kw)

    converter._add_signatures = add


def build_model(spec, checkpoint):
    if spec["builder"] != "gemma3":
        # litetune's fault, not the checkpoint's: unmarked (`BASE_REFUSED_MARKER`).
        raise RuntimeError(f"no builder {spec['builder']!r}")
    g3 = patch_gemma3()
    layers = json.load(open(os.path.join(checkpoint, "config.json")))["num_hidden_layers"]
    builders = {18: g3.build_model_270m, 26: g3.build_model_1b}
    if layers not in builders:
        raise SystemExit(f"Gemma 3 with {layers} layers: litert-torch builds 18 (270M) and 26 (1B)")
    return builders[layers](checkpoint)


def signatures(tflite):
    """Every signature's inputs: name -> (shape, dtype, quantised)."""
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=tflite)
    details = {d["index"]: d for d in it.get_input_details()}
    out = {}
    for key, sig in it.get_signature_list().items():
        runner = it.get_signature_runner(key)
        inputs = {}
        for name, d in runner.get_input_details().items():
            q = d.get("quantization_parameters") or {}
            inputs[name] = {
                "shape": [int(x) for x in d["shape"]],
                "dtype": str(getattr(d["dtype"], "__name__", d["dtype"])),
                "quantized": bool(len(q.get("scales", [])) or len(q.get("zero_points", []))),
            }
        out[key] = inputs
    return out


def readback(tflite, rules_path, work):
    """The float model quantised by litetune's readback rules (`int4_gptq`): the integers GPTQ
    put on the grid read back from every fully connected weight, every other weight as the
    recipe rounds it. A fully connected weight that is also an embedding table (the output
    projection Gemma 3 keeps tied) is rounded to nearest with the table, min-max, so the one
    table stays one, as the recipe alone would store it. Returns the path and those ops' scopes.
    """
    import re
    from litert_quantizer import quantizer as quantizer_lib
    from litert_quantizer.utils import tfl_flatbuffer_utils as tfu

    rules = json.loads(Path(rules_path).read_text(encoding="utf-8"))
    rounded = next(r for r in rules if r["operation"] == "*")
    model = tfu.read_model(tflite)

    def op_name(op):
        return tfu.TFL_OP_CODE_TO_NAME.get(model.operatorCodes[op.opcodeIndex].builtinCode)

    tables = {g.tensors[op.inputs[1]].buffer for g in model.subgraphs for op in g.operators
              if op_name(op) == "EMBEDDING_LOOKUP"}
    scopes = sorted({tfu.get_op_scope(op, g.tensors) for g in model.subgraphs
                     for op in g.operators
                     if op_name(op) == "FULLY_CONNECTED"
                     and g.tensors[op.inputs[1]].buffer in tables})
    rules += [{"regex": "^" + re.escape(scope) + "$", "operation": "FULLY_CONNECTED",
               "algorithm_key": rounded["algorithm_key"], "op_config": rounded["op_config"]}
              for scope in scopes]
    out = str(work / "model_readback.tflite")
    qt = quantizer_lib.Quantizer(tflite)
    qt.load_quantization_recipe(rules)
    qt.quantize().export_model(out, overwrite=True)
    return out, scopes


def main(spec):
    work = Path(spec["work"])
    checkpoint = spec["checkpoint"]
    if not os.path.isdir(checkpoint):
        from huggingface_hub import snapshot_download
        checkpoint = snapshot_download(checkpoint, revision=spec.get("revision"))
    if spec["rank"]:
        if spec.get("mlp"):
            register_slotted()
        patch_slot_shapes(bool(spec.get("mlp")))
        patch_signature_names()
    model = build_model(spec, checkpoint)
    ec = ExportConfig()
    ec.kvcache_layout = kv_lib.KV_LAYOUT_TRANSPOSED
    ec.mask_as_input = True
    # With readback rules the converter writes the float model and `readback` quantises it.
    tflite = converter.convert_to_tflite(
        model, str(work), "model", list(spec["prefill_lengths"]), spec["kv_cache_length"],
        None, 0, "none" if spec.get("readback") else spec["quantize"], None,
        [spec["rank"]] if spec["rank"] else None, ec,
    )
    tflite = tflite if os.path.isfile(tflite) else glob.glob(str(work / "*.tflite"))[0]
    tied_scopes = None
    if spec.get("readback"):
        try:
            tflite, tied_scopes = readback(tflite, spec["readback"], work)
        except (ValueError, AssertionError) as exc:
            # What the readback raises on weights it will not take (one off GPTQ's grid, an
            # op it did not reach). Anything else -- an import, the machine's memory or
            # disk -- leaves an unmarked traceback, read as not performed.
            raise SystemExit(f"the readback rules refused the model: {type(exc).__name__}: {exc}")
    sigs = signatures(tflite)
    weights = hashlib.sha256()
    with open(tflite, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            weights.update(chunk)

    from litert_lm_builder.runtime.proto import llm_metadata_pb2, llm_model_type_pb2

    meta = llm_metadata_pb2.LlmMetadata()
    if spec["model_type"] == "function_gemma":
        meta.llm_model_type.function_gemma.SetInParent()
    else:
        meta.llm_model_type.CopyFrom(llm_model_type_pb2.LlmModelType(gemma3=llm_model_type_pb2.Gemma3()))
    base_meta = work / "base_metadata.pb"
    base_meta.write_bytes(meta.SerializeToString())
    config = json.load(open(os.path.join(checkpoint, "config.json"), encoding="utf-8"))
    gen_path = os.path.join(checkpoint, "generation_config.json")
    gen = json.load(open(gen_path, encoding="utf-8")) if os.path.isfile(gen_path) else {}
    eos = gen.get("eos_token_id", [])
    stop_ids = [int(x) for x in (eos if isinstance(eos, list) else [eos])]
    start_id = int(gen.get("bos_token_id", config.get("bos_token_id", 2)))
    if spec.get("template"):
        template = Path(spec["template"]).read_text(encoding="utf-8")
    elif os.path.isfile(os.path.join(checkpoint, "chat_template.jinja")):
        template = Path(checkpoint, "chat_template.jinja").read_text(encoding="utf-8")
    else:
        tokenizer_config = os.path.join(checkpoint, "tokenizer_config.json")
        template = json.load(open(tokenizer_config)).get("chat_template")
    out_dir = work / "built"
    out_dir.mkdir()
    from litert_lm_builder import litertlm_builder as file_builder

    keep_weights_inline(file_builder.LitertLmFileBuilder)
    litertlm_builder.build_litertlm(
        tflite_model_path=tflite, workdir=str(work), output_path=str(out_dir),
        context_length=spec["kv_cache_length"],
        tokenizer_model_path=os.path.join(checkpoint, "tokenizer.model"),
        start_token_id=start_id, stop_token_ids=stop_ids,
        stop_tokens=spec["stop_tokens"] or None,
        jinja_prompt_template=template, base_llm_metadata_path=str(base_meta),
    )
    built = glob.glob(str(out_dir / "*.litertlm"))
    if len(built) != 1:
        raise RuntimeError(f"the builder wrote {len(built)} .litertlm files")
    if weight_sections(built[0]):
        raise RuntimeError("the builder moved the weights out of the model's graph")
    shutil.move(built[0], spec["output"])
    return {
        "written": True,
        "checkpoint": checkpoint,
        # The commit a Hub snapshot resolved to: the directory huggingface_hub
        # names after it. A base exported without a revision still records which
        # weights it holds, and its lineage says so.
        "resolved_revision": (
            os.path.basename(os.path.normpath(checkpoint))
            if os.path.basename(os.path.dirname(os.path.normpath(checkpoint))) == "snapshots"
            else None
        ),
        "config": config,
        "start_token_id": start_id,
        "stop_token_ids": stop_ids,
        "template_sha256": hashlib.sha256(template.encode()).hexdigest() if template else None,
        "signatures": sigs,
        "weights_digest": "sha256:" + weights.hexdigest(),
        "tflite_bytes": os.path.getsize(tflite),
        "readback_tied_scopes": tied_scopes,
    }


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        report = main(spec)
    except SystemExit as exc:
        # This script's own refusals are `SystemExit(<reason>)`; the parent reads the
        # marked line as one, and any other ending (a crash, a kill) as unperformed.
        if isinstance(exc.code, str):
            print(REFUSED_MARKER + " ".join(exc.code.split()), file=sys.stderr, flush=True)
            sys.exit(1)
        raise
    Path(sys.argv[2]).write_text(json.dumps(report), encoding="utf-8")
'''.replace("REFUSED_MARKER + ", repr(BASE_REFUSED_MARKER) + " + ")

READ_SECTION_SCRIPT = r'''
"""Print the payloads of every GenericBinaryData section named argv[2] in argv[1], as JSON."""
import io
import json
import sys

from litert_lm_builder import litertlm_peek

path, name = sys.argv[1], sys.argv[2]
md = litertlm_peek.read_litertlm_header(path, io.StringIO())
secs = md.SectionMetadata()
found = []
for i in range(secs.ObjectsLength() if secs else 0):
    obj = secs.Objects(i)
    items = [litertlm_peek.kvp_to_dict(obj.Items(j)) for j in range(obj.ItemsLength())]
    if any(it.get("key") == "name" and it.get("value") == name for it in items):
        with open(path, "rb") as fh:
            fh.seek(obj.BeginOffset())
            found.append(fh.read(obj.EndOffset() - obj.BeginOffset()).decode("utf-8"))
print(json.dumps(found))
'''

_HF_SLOTS_TEMPLATE = r'''
"""`litert-torch export_hf` with LoRA input slots.

argv: rank attention|all -- litert-torch export_hf FLAGS...

The mechanism of google-ai-edge/litert-torch#1321, applied in this process.
"""
import hashlib
import importlib.util
import os
import sys

EXPECTED = __EXPECTED_SOURCES__


def check_sources():
    root = os.path.dirname(os.path.dirname(importlib.util.find_spec("litert_torch").origin))
    wrong = []
    for rel, digest in sorted(EXPECTED.items()):
        path = os.path.join(root, rel)
        try:
            with open(path, "rb") as fh:
                found = hashlib.sha256(fh.read()).hexdigest()
        except OSError as exc:
            wrong.append(f"{rel}: {exc}")
            continue
        if found != digest:
            wrong.append(f"{rel}: sha256 {found}, expected {digest}")
    if wrong:
        raise SystemExit(
            "the installed litert-torch is not the one litetune's LoRA slot patch was written "
            "against (litert-torch 0.11.1, the export environment's pin), "
            "so it was not applied; rebuild that environment with "
            "`litetune convert litertlm` without --no-provision: " + "; ".join(wrong)
        )


check_sources()

import torch
from torch import nn
from litert_torch.generative.export_hf.core import export_lib

ATTR = "_litetune_lora_weight"
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
# The MLP's projections, named as attention slots past any layer count
# (`litetune.lora.MLP_SLOT_OFFSETS`): the runtime binds a LoRA input by its name
# and byte size alone.
MLP = (("gate_proj", 1000), ("up_proj", 2000), ("down_proj", 3000))
TARGETS = ("attention", "all")
FIRED = set()
HOOKED = {}


def traced_root(exportable):
    """The module the exportable's forward runs. Qwen 3.5's exportable wraps the
    checkpoint in a static copy (`model_ext/qwen3_5`, `Qwen3_5StaticModelHFWrapper`),
    and the checkpoint's own projections never run; every other family's exportable
    runs `model` itself. A projection hooked on a copy that is not traced never fires,
    which `with_lora`'s forward refuses."""
    static = getattr(exportable.model, "static_model", None)
    if static is None:
        return exportable.model
    if not isinstance(static, nn.Module):
        raise SystemExit(f"the exportable's static_model is {type(static).__name__}, not a module")
    return static


def decoder_layers(root):
    """The decoder's layers, in order, under the model, .model, .language_model or
    .model.language_model (Gemma 4's Gemma4ForConditionalGeneration)."""
    inner = getattr(root, "model", None)
    for cand in (
        root, inner, getattr(root, "language_model", None), getattr(inner, "language_model", None)
    ):
        layers = getattr(cand, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers):
            return layers
    raise SystemExit(
        "no decoder layers found under the model, .model, .language_model or "
        ".model.language_model"
    )


def linear(module, owner, name, layer):
    lin = getattr(module, name, None)
    if not isinstance(lin, nn.Linear):
        raise SystemExit(
            f"layer {layer}: {owner}.{name} is {type(lin).__name__}, not nn.Linear; LoRA slots "
            "hook a linear projection"
        )
    return lin


def slot_table(root, targets):
    """[(slot index, letter, module)]: q, k, v, o on every layer with self_attn under the
    layer's own index; with `all`, every layer's gate, up and down under the MLP offsets.
    A layer without self_attn must be a linear-attention layer (linear_attn), as Qwen 3.5's
    are, or a short convolution (conv), as LFM2's are; anything else is refused. o is
    o_proj, or out_proj where the attention has no o_proj (LFM2's)."""
    table = []
    layers = decoder_layers(root)
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            if getattr(layer, "linear_attn", None) is None and getattr(layer, "conv", None) is None:
                raise SystemExit(
                    f"layer {i} of {len(layers)} has neither self_attn nor linear_attn nor conv"
                )
            continue
        # A layer that shares an earlier layer's keys and values computes none and
        # has no k_proj or v_proj (Gemma 4, `is_kv_shared_layer`): q and o only.
        shared = getattr(attn, "is_kv_shared_layer", False) is True
        for name in ATTENTION:
            if shared and name in ("k_proj", "v_proj"):
                if getattr(attn, name, None) is not None:
                    raise SystemExit(
                        f"layer {i} shares an earlier layer's keys and values but has {name}"
                    )
                continue
            own = "out_proj" if name == "o_proj" and getattr(attn, name, None) is None else name
            table.append((i, name[0], linear(attn, "self_attn", own, i)))
    if not table:
        raise SystemExit("no layer has self_attn")
    if targets == "all":
        for i, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            for name, offset in MLP:
                table.append((offset + i, "q", linear(mlp, "mlp", name, i)))
    return table


def hook(module, args, out):
    weight = module.__dict__.get(ATTR)
    if weight is None:
        return out
    FIRED.add(id(module))
    a, b = weight
    return out + torch.matmul(torch.matmul(args[0], a), b).reshape(out.shape)


def slots_for(root, rank, targets):
    """Hook every projection once per model; the zero LoRA its signatures are traced with,
    keyed by the names the runtime binds (`lora_` is the keyword's)."""
    # Keyed by the module itself, which keeps it alive: an id freed by one copy
    # and reused by the next would hand the new copy the old one's table.
    if root not in HOOKED:
        table = slot_table(root, targets)
        dtype = next(root.parameters()).dtype
        zero, bound = {}, []
        for index, letter, lin in table:
            a = f"atten_{letter}_a_prime_weight_{index}"
            b = f"atten_{letter}_b_prime_weight_{index}"
            if a in zero:
                raise SystemExit(f"slot {a} would be named twice")
            lin.__dict__[ATTR] = None
            lin.register_forward_hook(hook)
            zero[a] = torch.zeros((lin.in_features, rank), dtype=dtype)
            zero[b] = torch.zeros((rank, lin.out_features), dtype=dtype)
            bound.append((a, b, lin))
        HOOKED[root] = (bound, zero)
    return HOOKED[root]


def bind(bound, lora):
    for a, b, lin in bound:
        lin.__dict__[ATTR] = None if lora is None else (lora[a], lora[b])


def with_lora(cls, rank, targets):
    class WithLoRA(cls):
        def __init__(self, model, *args, **kwargs):
            super().__init__(model, *args, **kwargs)
            self._lora_bound, self._lora_zero = slots_for(traced_root(self), rank, targets)

        def forward(self, *args, lora=None, **kwargs):
            if lora is None:
                raise SystemExit(f"{cls.__name__} was traced without its LoRA inputs")
            FIRED.clear()
            bind(self._lora_bound, lora)
            try:
                out = super().forward(*args, **kwargs)
            finally:
                bind(self._lora_bound, None)
            expected = {id(lin) for _, _, lin in self._lora_bound}
            if FIRED != expected:
                raise SystemExit(
                    f"{cls.__name__}: {len(expected - FIRED)} of {len(expected)} hooked "
                    "projections never received the bound LoRA weights while traced, so their "
                    "slots would be inputs the graph does not use"
                )
            return out

        def get_sample_inputs(self, model_config, **kwargs):
            out = {}
            samples = super().get_sample_inputs(model_config, **kwargs)
            for name, (inputs, dynamic) in samples.items():
                out[name] = (
                    {**inputs, "lora": self._lora_zero},
                    {**dynamic, "lora": None} if dynamic else dynamic,
                )
            return out

    WithLoRA.__name__ = cls.__name__
    WithLoRA.__qualname__ = cls.__qualname__
    return WithLoRA


def main():
    if sys.argv[3:4] != ["--"] or not sys.argv[1].isdigit():
        raise SystemExit("argv: rank attention|all -- litert-torch export_hf FLAGS...")
    split, rank, targets = 3, int(sys.argv[1]), sys.argv[2]
    if rank <= 0:
        raise SystemExit(f"rank {rank}: a base without slots is exported by litert-torch alone")
    if targets not in TARGETS:
        raise SystemExit(f"targets {targets!r}: one of {list(TARGETS)}")
    original = export_lib.get_prefill_decode_exportable_cls
    export_lib.get_prefill_decode_exportable_cls = lambda *a, **k: tuple(
        with_lora(c, rank, targets) for c in original(*a, **k)
    )
    from litert_torch.cli import main as cli_main

    sys.argv = sys.argv[split + 1:]
    return cli_main()


if __name__ == "__main__":
    sys.exit(main())
'''

HF_SLOTS_SCRIPT = _HF_SLOTS_TEMPLATE.replace(
    "__EXPECTED_SOURCES__", json.dumps(HF_PATCHED_SOURCES, indent=4, sort_keys=True)
)

READ_SIGNATURES_SCRIPT = r'''
"""Each TFLite section of the .litertlm argv[1]: sha256 and signature inputs, as JSON."""
import hashlib
import io
import json
import sys

from ai_edge_litert.interpreter import Interpreter
from litert_lm_builder import litertlm_peek

path = sys.argv[1]
md = litertlm_peek.read_litertlm_header(path, io.StringIO())
secs = md.SectionMetadata()
found = []
with open(path, "rb") as fh:
    for i in range(secs.ObjectsLength() if secs else 0):
        obj = secs.Objects(i)
        fh.seek(obj.BeginOffset())
        if fh.read(8)[4:8] != b"TFL3":
            continue
        fh.seek(obj.BeginOffset())
        data = fh.read(obj.EndOffset() - obj.BeginOffset())
        it = Interpreter(model_content=data)
        signatures = {}
        for key in it.get_signature_list():
            inputs = {}
            for name, d in it.get_signature_runner(key).get_input_details().items():
                q = d.get("quantization_parameters") or {}
                inputs[name] = {
                    "shape": [int(x) for x in d["shape"]],
                    "dtype": str(getattr(d["dtype"], "__name__", d["dtype"])),
                    "quantized": bool(len(q.get("scales", [])) or len(q.get("zero_points", []))),
                }
            signatures[key] = inputs
        found.append({
            "section": i,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "signatures": signatures,
        })
        del it, data
print(json.dumps(found))
'''

RESOLVE_SCRIPT = r'''
"""The local snapshot of Hub id argv[1] at revision argv[2] ('' for the default branch)."""
import json
import sys

from huggingface_hub import snapshot_download

print(json.dumps({"path": snapshot_download(sys.argv[1], revision=sys.argv[2] or None)}))
'''


# ---------------------------------------------------------------------------
# The slot check, on the signatures the script read back
# ---------------------------------------------------------------------------


def check_signatures(
    signatures: dict[str, dict[str, dict[str, Any]]], expected: dict[str, tuple[int, int]] | None
) -> list[str]:
    """Why these signatures do not carry exactly `expected`'s slots where the runtime binds them.

    `expected` None: a base exported without slots, which must have no LoRA input anywhere.
    """
    problems: list[str] = []
    for key, inputs in sorted(signatures.items()):
        found = {
            name: tuple(spec["shape"])
            for name, spec in inputs.items()
            if lora.SLOT_NAME_RE.fullmatch(name)
        }
        binds = key == "decode" or key.startswith("prefill_")
        if expected is None or not binds:
            if found:
                problems.append(f"signature {key} has {len(found)} LoRA inputs, expected none")
            continue
        problems += [f"{key}: {p}" for p in lora.compare_slots(expected, found)]
        for name in found:
            spec = inputs[name]
            if "float32" not in spec["dtype"]:
                problems.append(f"{key}: {name} is {spec['dtype']}, not float32")
            if spec["quantized"]:
                problems.append(f"{key}: {name} carries quantization parameters")
    if expected is not None and not any(
        k == "decode" or k.startswith("prefill_") for k in signatures
    ):
        problems.append(f"no prefill_* or decode signature among {sorted(signatures)}")
    return problems


# ---------------------------------------------------------------------------
# The request and its result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoraBaseRequest:
    """One export: a slotted base (`rank` > 0) or its merged twin (0), by the family's exporter."""

    model: str
    output_dir: Path
    recipe: str
    rank: int = lora.DEFAULT_SLOT_RANK
    revision: str | None = None
    # Slots for the MLP's gate, up and down too (`lora.MLP_SLOT_OFFSETS`).
    # `None`, the default, is the family's own (`default_mlp_slots`), settled
    # by `export_lora_base` once the family is known.
    mlp: bool | None = None
    prefill_lengths: Sequence[int] = DEFAULT_PREFILL_LENGTHS
    kv_cache_length: int = DEFAULT_KV_CACHE_LENGTH
    env: envs.StageEnv = envs.EXPORT
    # Where a family whose base carries its vision encoder exports it
    # (`models.ModelRules.lora_base_vision`): EXPORT plus torchvision.
    vision_env: envs.StageEnv = envs.EXPORT_VISION
    auto_provision: bool = True
    timeout_s: int = BASE_TIMEOUT_S
    # The rows GPTQ calibrates a block-32 int4 base on (`int4_gptq`); without them, the
    # training split `tune` recorded beside a tuned checkpoint, else rows the model writes
    # itself (`int4_gptq.SELF_GENERATED`).
    calibration_data: Path | None = None
    # The GPTQ step's time limit and the bundle check's; None, the default, is none, as for
    # `convert` (`export.ExportRequest.gptq_timeout_s`).
    gptq_timeout_s: int | None = None

    def __post_init__(self) -> None:
        if self.rank:
            lora.check_slot_rank(self.rank)
        elif self.mlp:
            raise lora.LoraError("MLP slots need a slot rank; --lora-slots 0 exports none")
        exporter = _exporter_of(self.model)
        if exporter == LEGACY_BUILDER and self.recipe not in LEGACY_RECIPES:
            raise lora.LoraError(
                f"recipe {self.recipe!r} has no counterpart in litert-torch's converter, which "
                f"exports this family's LoRA slots; one of {sorted(LEGACY_RECIPES)}"
            )
        if exporter == EXPORT_HF and self.recipe not in export_hf_recipes():
            raise lora.LoraError(
                f"recipe {self.recipe!r} is not one `export_hf` takes here, which exports this "
                f"family's LoRA slots; one of {sorted(export_hf_recipes())}"
            )
        if exporter is None and self.recipe not in {*LEGACY_RECIPES, *export_hf_recipes()}:
            raise lora.LoraError(
                f"recipe {self.recipe!r} is neither one litert-torch's converter has a "
                f"counterpart for ({sorted(LEGACY_RECIPES)}) nor one `export_hf` takes "
                f"({sorted(export_hf_recipes())})"
            )
        object.__setattr__(self, "output_dir", output_root(self.output_dir))


def _exporter_of(model: str) -> str | None:
    """`lora_slots_exporter` of the family `model` belongs to; None when that is not known yet.

    A directory without the litetune.json `tune` writes is not known here:
    `export_lora_base` refuses it with the reason.
    """
    try:
        base_model = _identity(model)[0]
    except lora.LoraError:
        return None
    rules = models.identify(base_model)
    return rules.lora_slots_exporter if rules is not None else None


# `convert`'s known recipes a slotted base does not take: 16-bit float weights
# were measured on a bundle without LoRA slots, never on a slotted base.
NOT_FOR_SLOTTED_BASE = ("weight_only_wf16_afp32",)


def export_hf_recipes() -> tuple[str, ...]:
    """The recipes `export_hf` takes for a slotted base: float32 (`none`) first, then `convert`'s
    known ones but those a slotted base does not take (`NOT_FOR_SLOTTED_BASE`)."""
    known = (r for r in export.KNOWN_RECIPES if r not in NOT_FOR_SLOTTED_BASE)
    return tuple(dict.fromkeys((FLOAT_RECIPE, *known)))


@dataclass
class LoraBaseResult:
    request: LoraBaseRequest
    checks: CheckSet
    artifact: Path | None = None
    payload: dict[str, Any] | None = None
    record: dict[str, Any] = field(default_factory=dict)
    sha256: str | None = None
    # What the export run said it could not establish (`export.ExportResult.limitations`
    # and its recommendations), for a base exported through `export_hf`.
    limitations: list[str] = field(default_factory=list)


def _identity(model: str) -> tuple[str, str | None, Path | None, bool]:
    """The base model id, its revision, a local directory when `model` is one, and whether
    that directory is a checkpoint `tune` wrote.

    A directory is a tuned checkpoint (its litetune.json names the base), or a Hugging Face
    cache snapshot directory (`.../models--<org>--<name>/snapshots/<commit>`), whose Hub id
    and revision its path names (`models.hub_snapshot`): the way to export a base at a
    revision of one's choosing, `convert` having no revision flag. Any other is refused.
    """
    path = Path(model)
    if path.is_dir():
        record_path = path / "litetune.json"
        try:
            record = json.loads(record_path.read_text("utf-8")) if record_path.is_file() else {}
        except (OSError, ValueError) as exc:
            raise lora.LoraError(f"{record_path} cannot be read: {exc}") from exc
        if not isinstance(record, dict):
            raise lora.LoraError(f"{record_path} holds {type(record).__name__}, not a record")
        base = record.get("base_model")
        if base:
            # A run trained from a cache snapshot directory records the path: its Hub id
            # names the family and the files, as the snapshot names it.
            return (
                models.canonical_model_id(str(base)),
                record.get("base_model_revision"),
                path,
                True,
            )
        snapshot = models.hub_snapshot(path)
        if snapshot is not None and not record_path.is_file():
            return snapshot[0], snapshot[1], path, False
        raise lora.LoraError(
            f"{model} is a directory without a litetune.json naming its base model, and not a "
            "Hugging Face cache snapshot directory (.../models--<org>--<name>/snapshots/"
            "<commit>); pass the Hub id, its snapshot directory, or a checkpoint `tune` wrote"
        )
    return model, None, None, False


def default_mlp_slots(rules: models.ModelRules, rank: int) -> bool:
    """Whether a base of this family gets MLP slots when `--lora-slot-targets` is not given.

    Yes wherever the family takes them: `tune --delivery adapter` trains the
    seven projections by default (`tune.default_adapter_targets`), and an adapter
    on them needs these slots. Not for a family that refuses them
    (`models.ModelRules.lora_mlp_refused`, Gemma 4 E2B), and not at rank 0,
    where the merged twin has no slots at all.
    """
    return bool(rank) and rules.lora_mlp_default


def export_lora_base(request: LoraBaseRequest, events: EventStream | None = None) -> LoraBaseResult:
    """Export, check the slots, repack (Gemma 3; `run_export` repacks the others), write and
    read back the section."""
    events = events or EventStream()
    checks = CheckSet(name=f"lora-base:{request.model}")
    result = LoraBaseResult(request=request, checks=checks)
    base_model, recorded_revision, local, tuned = _identity(request.model)
    if request.revision and recorded_revision and request.revision != recorded_revision:
        raise lora.LoraError(
            f"{request.model} holds revision {recorded_revision}, and revision "
            f"{request.revision} was asked for"
        )
    revision = request.revision or recorded_revision
    if tuned and request.rank:
        # A tuned checkpoint's weights already hold one task's adapter, and every
        # adapter written for the base would add to it: a refusal, before anything runs.
        raise lora.LoraError(
            f"{request.model} is a checkpoint `tune` wrote (its litetune.json names "
            f"{base_model}): a base with LoRA slots must be the model the adapters were "
            f"trained on, so export it from {base_model}"
            + (
                f" (at the tune run's revision: --model "
                f"{models.hub_snapshot_path(base_model, str(revision))})"
                if revision and not Path(base_model).is_absolute() and not Path(base_model).exists()
                else ""
            )
            + ". A tuned checkpoint exports with --lora-slots 0, as the merged model a base "
            "plus adapter is compared with"
        )
    rules = models.identify(base_model)
    if rules is None or rules.lora_slots_exporter is None:
        family = rules.family if rules is not None else "no family litetune has a rule for"
        checks.add(
            Check.failed(
                EXPORT_CHECK,
                f"{base_model} ({family}): litetune exports LoRA slots only for "
                f"{', '.join(models.lora_slot_families())}",
                observed={"model": base_model},
            )
        )
        return result
    declared = request.mlp
    mlp = default_mlp_slots(rules, request.rank) if declared is None else declared
    request = replace(request, mlp=mlp)
    result.request = request
    if declared is None and request.rank:
        events.note(
            (
                "MLP slots too (--lora-slot-targets all), the default for a family whose base "
                "takes them: verify --lora-file needs --float-twin for this base"
            )
            if mlp
            else "attention slots only, the default for this family, whose base takes no MLP slots",
            mlp=mlp,
        )
    if rules.lora_slots_exporter == EXPORT_HF:
        exported = _through_export_hf(
            request, rules, base_model, revision, local, events, checks, result.limitations
        )
    else:
        exported = _through_builder(
            request, rules, base_model, revision, local, events, checks, result.limitations
        )
    if exported is None:
        return result
    artifact, report = exported.artifact, exported.report
    if revision is None:
        revision = report.get("resolved_revision")
    # A merged twin (rank 0) has no slots and needs no geometry.
    geometry = None
    if request.rank:
        try:
            geometry = lora.AttentionGeometry.from_config(report["config"])
        except lora.LoraError as exc:
            checks.add(Check.failed(SLOTS_CHECK, f"the slots expected cannot be read: {exc}"))
            return _discard(result, artifact)
    try:
        expected = lora.slot_shapes(geometry, request.rank, mlp) if geometry else None
    except lora.LoraError as exc:
        hint = "; pass --lora-slot-targets attention" if mlp else ""
        checks.add(Check.failed(SLOTS_CHECK, f"the slots expected cannot be sized: {exc}{hint}"))
        return _discard(result, artifact)
    problems = check_signatures(report["signatures"], expected)
    for other in report.get("other_sections", ()):
        problems += [
            f"section {other['section']}: {p}" for p in check_signatures(other["signatures"], None)
        ]
    if problems:
        checks.add(
            Check.failed(SLOTS_CHECK, "; ".join(problems[:5]), observed={"problems": problems})
        )
        return _discard(result, artifact)
    bound = sorted(k for k in report["signatures"] if k == "decode" or k.startswith("prefill_"))
    checks.add(
        Check.passed(
            SLOTS_CHECK,
            (
                f"{len(expected)} float32 slots of rank {request.rank} on {', '.join(bound)}"
                if expected
                else "no LoRA input on any signature"
            ),
        )
    )

    if exported.gpu_activation is None:
        repack = export.repack_bundle(
            artifact, request.env, timeout=export.repack_timeout_for(artifact)
        )
        result.record["gpu_activation"] = {"declared": repack.declared, "note": repack.note}
        if repack.broken:
            checks.add(
                Check.failed(EXPORT_CHECK, f"the repacked bundle is unsound: {repack.broken}")
            )
            return _discard(result, artifact)
    else:
        result.record["gpu_activation"] = exported.gpu_activation

    payload = None
    if geometry is not None:
        payload = lora.base_payload(
            base_model=base_model,
            revision=revision,
            family=rules.family,
            recipe=request.recipe,
            rank=request.rank,
            geometry=geometry,
            weights_digest=report["weights_digest"],
            mlp=mlp,
            exporter=exported.exporter,
        )
        written = decision_section.write_section(
            artifact,
            payload,
            env=request.env,
            auto_provision=False,
            events=events,
            name=lora.BASE_SECTION_NAME,
        )
        if not written.written:
            checks.add(Check.failed(SECTION_CHECK, written.reason or "not written"))
            return _discard(result, artifact)
        try:
            read = read_base_section(artifact, env=request.env)
        except lora.LoraError as exc:
            checks.add(Check.failed(SECTION_CHECK, str(exc)))
            return _discard(result, artifact)
        if read != payload:
            checks.add(Check.failed(SECTION_CHECK, "the section read back is not the one written"))
            return _discard(result, artifact)
        checks.add(Check.passed(SECTION_CHECK, f"slots_digest {payload['slots_digest']}"))
    result.artifact = artifact
    result.payload = payload
    result.sha256 = _sha256(artifact)
    result.record.update(
        {
            "model": request.model,
            "base_model": base_model,
            "base_model_revision": revision,
            "family": rules.family,
            "exporter": rules.lora_slots_exporter,
            "recipe": request.recipe,
            "quantize": exported.exporter.get("quantize"),
            "rank": request.rank,
            # What the caller asked; `None` where the family's default chose
            # (`default_mlp_slots`). `lora_base.targets` is what the base has.
            "lora_slot_targets_declared": (
                None if declared is None else ("all" if declared else "attention")
            ),
            "prefill_lengths": list(request.prefill_lengths),
            "kv_cache_length": request.kv_cache_length,
            "artifact": str(artifact),
            "sha256": result.sha256,
            "bytes": artifact.stat().st_size,
            "weights_digest": report["weights_digest"],
            "lora_base": payload,
            "start_token_id": report.get("start_token_id"),
            "stop_token_ids": report.get("stop_token_ids"),
            "stop_tokens": list(rules.extra_stop_tokens),
            "template_sha256": report.get("template_sha256"),
            "checks": checks.as_dict(),
        }
    )
    if exported.export_record is not None:
        result.record["export"] = exported.export_record
    if exported.int4 is not None:
        result.record["int4"] = exported.int4
    result.record["limitations"] = list(result.limitations)
    _record_artifact(request.output_dir, artifact, result.record)
    events.artifact(str(artifact), name=artifact.name, verified=False)
    return result


@dataclass(frozen=True)
class _Exported:
    """A bundle one of the two exporters wrote, and what the slot check and the record read."""

    artifact: Path
    # config, signatures, weights_digest, resolved_revision, template_sha256; the
    # builder's also start/stop ids, export_hf's also other_sections (each TFLite
    # section but the decoder's, which must carry no LoRA input)
    report: dict[str, Any]
    # The `litetune.lora_base` section's `exporter` entry.
    exporter: dict[str, str]
    # What `export.run_export`'s repack declared; None when the bundle still needs one.
    gpu_activation: dict[str, Any] | None = None
    # `export.run_export`'s own report, for a base exported through it.
    export_record: dict[str, Any] | None = None
    # How a block-32 int4 base's weights were made (`int4_gptq.Int4Weights.as_dict`, with the
    # bundle check); None for every other recipe.
    int4: dict[str, Any] | None = None


def _stem(base_model: str, request: LoraBaseRequest, merged: str) -> str:
    slots = f".lora{request.rank}" + ("-mlp" if request.mlp else "")
    return Path(base_model).name + (slots if request.rank else merged)


def _through_builder(
    request: LoraBaseRequest,
    rules: models.ModelRules,
    base_model: str,
    revision: str | None,
    local: Path | None,
    events: EventStream,
    checks: CheckSet,
    limitations: list[str],
) -> _Exported | None:
    """Gemma 3: `BASE_SCRIPT`, through litert-torch's authored-model builder and converter.

    For a block-32 int4 recipe the weights are GPTQ's (`_builder_gptq`), read back by the
    readback rules and checked in the bundle, as `convert` does for a checkpoint of its own.
    Weights rounded to nearest instead are said in `limitations`, as `convert` says them.
    """
    out_dir = request.output_dir / request.recipe
    stem = _stem(base_model, request, ".merged-legacy")
    artifact = out_dir / f"{stem}.litertlm"
    claimed = _claim_artifact(request.output_dir, artifact)
    if claimed is not None:
        checks.add(Check.unchecked(EXPORT_CHECK, claimed))
        return None
    if request.auto_provision:
        request.env.provision(events=events)
    rules_file = readback_recipe(request.recipe)
    if rules_file is None:
        return _run_base_script(request, rules, base_model, revision, local, artifact, checks)
    # One directory per recipe and base: a slotted base and its merged twin exported into one
    # output directory keep reports of their own.
    # A folder of this run's own (`owned.fresh_dir`): what it removes or replaces there --
    # a checkpoint, a report -- is its own, and an earlier run's reports are kept.
    work = owned.fresh_dir(
        request.output_dir, f"{int4_gptq.WORK_DIR_NAME}/{request.recipe}", f"{stem}."
    )
    weights, revision = _builder_gptq(request, base_model, revision, local, work, events)
    if weights.unfinished:
        # No base rounded to nearest in place of the GPTQ one that did not finish.
        checks.add(
            Check.unchecked(
                EXPORT_CHECK,
                int4_gptq.unfinished_detail(weights.reason or "no reason given"),
                observed={"int4": weights.as_dict()},
            )
        )
        return None

    def rounded(record: dict[str, Any], exported: _Exported | None, reason: str | None):
        if exported is not None:
            limitations.append(int4_gptq.rounded_limitation(reason or "no reason given"))
        if exported is None:
            # Nothing was exported: how its weights were to be made goes with the check
            # that says why, the last one `_run_base_script` added.
            if checks.checks:
                last = checks.checks[-1]
                observed = dict(last.observed or {}) | {"int4": record}
                checks.checks[-1] = replace(last, observed=observed)
            return None
        # The export check that passed carries the caveat: a rounded base is no plain ✓.
        for i in range(len(checks.checks) - 1, -1, -1):
            check = checks.checks[i]
            if check.name == EXPORT_CHECK and check.outcome is Outcome.PASSED:
                checks.checks[i] = replace(check, caveat=int4_gptq.rounded_caveat(reason))
                break
        return replace(exported, int4=record)

    try:
        if not weights.gptq:
            exported = _run_base_script(
                request, rules, base_model, revision, local, artifact, checks
            )
            return rounded(weights.as_dict(), exported, weights.reason)
        assert weights.checkpoint is not None
        attempt = CheckSet(name=checks.name)
        exported = _run_base_script(
            request,
            rules,
            base_model,
            revision,
            weights.checkpoint,
            artifact,
            attempt,
            readback=rules_file,
        )
        if exported is None:
            failed = next(iter(attempt.checks), None)
            if failed is not None and failed.outcome is Outcome.FAILED:
                seen = failed.observed or {}
                code = seen.get("returncode")
                killed = isinstance(code, int) and not read_returncode(code).conclusive
                if killed or int4_gptq.exhausted(str(seen.get("stderr") or "")):
                    # Killed, or out of memory or disk: the machine's, not a refusal of GPTQ's
                    # weights (`litetune.exits`, `int4_gptq.RESOURCE_MARKERS`).
                    failed = replace(failed, outcome=Outcome.UNCHECKED)
                    attempt.checks[0] = failed
            if failed is None or failed.outcome is not Outcome.FAILED:
                # Out of time, not started, killed, or out of memory or disk: a fact about this
                # machine, not a refusal of GPTQ's weights, so it is not exported a second time.
                for check in attempt.checks:
                    observed = dict(check.observed or {}) | {"int4": weights.as_dict()}
                    checks.add(replace(check, observed=observed))
                return None
            # The readback refused (a weight off the grid, an op GPTQ did not reach): the
            # recipe rounded to nearest, with the converter's own words for why, which the
            # failed check carries (`BASE_REFUSED_MARKER`).
            fallback = int4_gptq.rounded(
                f"the export of GPTQ's weights failed ({failed.detail}), so the base was "
                "exported again rounded to nearest",
                weights.calibration,
            )
            exported = _run_base_script(
                request, rules, base_model, revision, local, artifact, checks
            )
            record = fallback.as_dict() | {"gptq_attempt": weights.as_dict()}
            return rounded(record, exported, fallback.reason)
        held = int4_gptq.check_bundle(
            request.env,
            artifact,
            weights,
            work,
            timeout=request.gptq_timeout_s,
            environ=export._cpu_only_environ(),
        )
        record = weights.as_dict() | {
            "bundle_check": {"passed": held.passed, "detail": held.detail} | held.observed
        }
        if not held.passed:
            artifact.unlink(missing_ok=True)
            checks.add(
                Check.failed(
                    EXPORT_CHECK,
                    f"{artifact.name} does not hold the int4 weights GPTQ wrote: {held.detail}",
                    observed={"int4": record},
                )
            )
            return None
        for check in attempt.checks:
            checks.add(check)
        return replace(exported, int4=record)
    finally:
        int4_gptq.discard_checkpoint(weights)


def _builder_gptq(
    request: LoraBaseRequest,
    base_model: str,
    revision: str | None,
    local: Path | None,
    work: Path,
    events: EventStream | None = None,
) -> tuple[int4_gptq.Int4Weights, str | None]:
    """GPTQ's weights for a base the builder exports, and the revision they were computed at.

    A tuned checkpoint (the merged twin) calibrates on what `convert` calibrates it on; a
    base from the Hub is fetched at its revision first, and calibrates on --calibration-data
    or on rows it writes itself. The output projection stays tied to the embedding table,
    which the quantizer rounds to nearest for both (`keep_tied_head`). A base that could not be
    fetched for the step is a step that did not run (`int4_gptq.GPTQ_UNFINISHED`), not one
    GPTQ does not apply to.
    """
    work.mkdir(parents=True, exist_ok=True)
    model_dir = local
    if model_dir is None:
        try:
            model_dir = _snapshot(base_model, revision, request.env, work, request.timeout_s)
        except lora.LoraError as exc:
            reason = f"the checkpoint for GPTQ could not be fetched: {exc}"
            return int4_gptq.unfinished(reason), revision
        if model_dir.parent.name == "snapshots":
            revision = revision or model_dir.name
    source = int4_gptq.calibration_source(
        str(model_dir), request.calibration_data, self_generated=True
    )
    try:
        record = models.read_training_record(str(model_dir))
    except (OSError, ValueError):
        record = None
    mode = record[0].get("prompt_mode") if record is not None else None
    weights = int4_gptq.run_gptq(
        request.env,
        str(model_dir),
        source,
        work,
        rendering=int4_gptq.rendering_of(str(model_dir), mode if isinstance(mode, str) else None),
        untie_head=False,
        keep_tied_head=True,
        timeout=request.gptq_timeout_s,
        environ=export._cpu_only_environ(),
        events=events,
    )
    return weights, revision


def _run_base_script(
    request: LoraBaseRequest,
    rules: models.ModelRules,
    base_model: str,
    revision: str | None,
    checkpoint: Path | None,
    artifact: Path,
    checks: CheckSet,
    *,
    readback: Path | None = None,
) -> _Exported | None:
    """One run of `BASE_SCRIPT` on `checkpoint` (a directory), or on `base_model` from the Hub;
    with `readback`, the float model quantised by those rules (`BASE_SCRIPT`'s `readback`)."""
    template = Path(models.functiongemma_template()) if rules.family == "functiongemma" else None
    with tempfile.TemporaryDirectory(prefix=".lora-base-", dir=artifact.parent) as tmp:
        work = Path(tmp)
        script, spec_path, result_path = work / "base.py", work / "spec.json", work / "result.json"
        script.write_text(BASE_SCRIPT, encoding="utf-8")
        spec = {
            "work": str(work),
            "checkpoint": str(checkpoint) if checkpoint is not None else base_model,
            "revision": revision,
            "builder": rules.lora_slots_exporter,
            "rank": request.rank,
            "mlp": request.mlp,
            "quantize": LEGACY_RECIPES[request.recipe],
            "readback": str(readback) if readback is not None else None,
            "prefill_lengths": list(request.prefill_lengths),
            "kv_cache_length": request.kv_cache_length,
            "model_type": "function_gemma" if rules.family == "functiongemma" else "gemma3",
            "template": str(template) if template else None,
            "stop_tokens": list(rules.extra_stop_tokens),
            "output": str(artifact),
        }
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        try:
            proc = request.env.run(
                ["python", str(script), str(spec_path), str(result_path)], timeout=request.timeout_s
            )
        except subprocess.TimeoutExpired:
            # The script moves the bundle into place before it writes its result: a run that
            # ended without one leaves no unchecked bundle behind.
            artifact.unlink(missing_ok=True)
            checks.add(Check.unchecked(EXPORT_CHECK, f"no result after {request.timeout_s} s"))
            return None
        if proc.returncode != 0 or not result_path.is_file():
            artifact.unlink(missing_ok=True)
            stderr = proc.stderr or ""
            tail = stderr.strip()[-STDERR_TAIL_CHARS:]
            observed = {"stderr": tail, "returncode": proc.returncode}
            refused = _base_refusal(stderr)
            reading = read_returncode(proc.returncode)
            exhausted = int4_gptq.exhausted(stderr) or (
                refused is not None and int4_gptq.exhausted(refused)
            )
            if refused is not None and reading.conclusive and not exhausted:
                checks.add(Check.failed(EXPORT_CHECK, refused, observed=observed))
            elif proc.returncode == 0:
                checks.add(
                    Check.unchecked(
                        EXPORT_CHECK,
                        "the converter exited 0 and wrote no result",
                        observed=observed,
                    )
                )
            else:
                # Killed, out of memory or disk, or a crash the script did not name: what
                # this run of it established about the base is nothing (as the GPTQ step's
                # export above, `int4_gptq.RESOURCE_MARKERS`).
                checks.add(
                    Check.unchecked(
                        EXPORT_CHECK,
                        f"the converter {reading.describe('the base')}"
                        + ("" if reading.killed else ", without refusing the checkpoint"),
                        observed=observed,
                    )
                )
            return None
        report = json.loads(result_path.read_text("utf-8"))
    if readback is not None:
        # The GPTQ checkpoint is a directory of its own; the weights it came from are these.
        report["resolved_revision"] = revision
    checks.add(Check.passed(EXPORT_CHECK, f"{artifact.name} ({artifact.stat().st_size} bytes)"))
    return _Exported(
        artifact=artifact,
        report=report,
        exporter={
            "converter": "litert_torch.generative.utilities.converter",
            # With readback rules the converter wrote float weights and those rules
            # quantised them; the recipe's own name otherwise.
            "quantize": (
                f"none, then {readback.name}"
                if readback is not None
                else LEGACY_RECIPES[request.recipe]
            ),
        },
    )


def _base_refusal(stderr: str) -> str | None:
    """The reason `BASE_SCRIPT` refused on (`BASE_REFUSED_MARKER`), or `None`."""
    for line in reversed(stderr.splitlines()):
        if line.startswith(BASE_REFUSED_MARKER):
            return line[len(BASE_REFUSED_MARKER) :].strip() or "refused, with no reason given"
    return None


def base_media_flags(audio: bool) -> tuple[str, ...]:
    """The exporter flags for a base that keeps its vision encoder, and with `audio` its audio
    encoder too.

    Pictures alone are `convert`'s picture flags (`llm_images.EXPORT_FLAGS`). With
    audio: `llm_images.MULTIMODAL_EXPORT_FLAGS`, both encoders at the picture budget of
    `llm_images.EXPORT_FLAGS`, which `convert` exports an audio checkpoint with too.
    """
    if not audio:
        return llm_images.EXPORT_FLAGS
    return llm_images.MULTIMODAL_EXPORT_FLAGS


def _through_export_hf(
    request: LoraBaseRequest,
    rules: models.ModelRules,
    base_model: str,
    revision: str | None,
    local: Path | None,
    events: EventStream,
    checks: CheckSet,
    limitations: list[str],
) -> _Exported | None:
    """Every other family: `export.run_export` on its plan, slots added by `HF_SLOTS_SCRIPT`.

    At rank 0 nothing is added: the bundle is exported by the plan
    (`export.ExportRequest`) `convert` builds for that checkpoint, with this
    recipe and these prefill and cache lengths.
    """
    observed = {"model": base_model, "family": rules.family}
    if request.mlp and rules.lora_mlp_refused:
        checks.add(
            Check.failed(
                EXPORT_CHECK,
                f"{rules.lora_mlp_refused}; pass --lora-slot-targets attention",
                observed=observed,
            )
        )
        return None
    # A base with slots of a family whose base carries its vision encoder exports
    # it as `convert` exports a checkpoint trained on pictures; the merged twin
    # (rank 0) is exported as `convert` exports that checkpoint.
    vision = bool(request.rank and rules.lora_base_vision)
    audio = bool(vision and rules.lora_base_audio)
    env = request.vision_env if vision else request.env
    out_dir = request.output_dir / request.recipe
    artifact = out_dir / f"{_stem(base_model, request, '.merged')}.litertlm"
    claimed = _claim_artifact(request.output_dir, artifact)
    if claimed is not None:
        checks.add(Check.unchecked(EXPORT_CHECK, claimed))
        return None
    if request.auto_provision:
        request.env.provision(events=events)
        if vision:
            env.provision(events=events)
    with tempfile.TemporaryDirectory(prefix=".lora-base-", dir=out_dir) as tmp:
        work = Path(tmp)
        if local is not None:
            checkpoint = local
        else:
            # `export_hf` takes no revision: the snapshot is fetched here, at the
            # revision asked for, and exported from its directory.
            try:
                checkpoint = _snapshot(base_model, revision, request.env, work, request.timeout_s)
            except _NotRun as exc:
                checks.add(Check.unchecked(EXPORT_CHECK, str(exc), observed=observed))
                return None
            except lora.LoraError as exc:
                checks.add(Check.failed(EXPORT_CHECK, str(exc), observed=observed))
                return None
        flags: tuple[str, ...] = (
            f"{export.PREFILL_FLAG}={','.join(str(n) for n in request.prefill_lengths)}",
            f"--cache_length={request.kv_cache_length}",
        )
        if vision:
            flags += base_media_flags(audio)
        common: dict[str, Any] = {
            "model": str(checkpoint),
            "output_dir": work / "export",
            "recipes": (request.recipe,),
            "extra_flags": flags,
            "env": env,
            "auto_provision": False,
            "timeout_s": request.timeout_s,
            # A block-32 int4 base gets GPTQ's weights as `convert` gives a checkpoint of its
            # own; one that carries its encoders gets GPTQ on its language model, the exporter
            # quantizes the encoders, and the check reads their sections too
            # (`export.ExportRequest.exports_encoders`).
            "gptq": True,
            "calibration_data": request.calibration_data,
            "self_calibration": True,
            "gptq_timeout_s": request.gptq_timeout_s,
        }
        if local is None or models.hub_snapshot(local) is not None:
            # A Hub id, or a cache snapshot directory, whose path names no family the
            # way a tuned checkpoint's record does.
            common["base_model"] = base_model
        try:
            if request.rank:
                script = work / "slots.py"
                script.write_text(HF_SLOTS_SCRIPT, encoding="utf-8")
                plan: export.ExportRequest = SlottedExportRequest(
                    **common,
                    slot_rank=request.rank,
                    slot_targets=SLOT_TARGETS_ALL if request.mlp else SLOT_TARGETS_ATTENTION,
                    slots_script=script,
                )
            else:
                plan = export.ExportRequest(**common)
        except models.FlagRefused as exc:
            # The plan refuses a flag it sets itself for this checkpoint (a local
            # directory that records pictures gets the vision flags from its record).
            checks.add(Check.failed(EXPORT_CHECK, str(exc), observed=observed))
            return None
        ran = export.run_export(plan, events=events)
        limitations.extend(ran.limitations)
        limitations.extend(ran.recommendations)
        record = _export_record(ran)
        for check in ran.checks.checks:
            checks.add(check)
        one = ran.exports[0] if ran.exports else None
        failing = next((c for c in ran.checks.checks if c.outcome is Outcome.FAILED), None)
        if one is None or one.artifact is None or failing is not None:
            kept = _keep_refused(work / "export", artifact)
            if failing is not None:
                detail = f"export_hf did not give a usable bundle: {failing.detail}"
            else:
                # A kill, a timeout or an environment that did not start: a fact
                # about this machine, recorded as not performed, as `export` does.
                unchecked = next(
                    (c for c in ran.checks.checks if c.outcome is not Outcome.PASSED), None
                )
                detail = (
                    f"export_hf gave no bundle: {unchecked.detail}"
                    if unchecked is not None
                    else "export_hf gave no bundle and no reason: " + "; ".join(ran.limitations)
                )
            if kept is not None:
                detail += f" (the refused bundle is kept at {kept})"
            make = Check.failed if failing is not None else Check.unchecked
            checks.add(make(EXPORT_CHECK, detail, observed=observed))
            return None
        template = one.bundle_template.text if one.bundle_template is not None else None
        int4 = _keep_int4_reports(
            one.int4,
            work / "export" / int4_gptq.WORK_DIR_NAME,
            lambda: owned.fresh_dir(
                request.output_dir,
                f"{int4_gptq.WORK_DIR_NAME}/{request.recipe}",
                f"{artifact.stem}.",
            ),
        )
        if vision:
            # What a checkpoint trained on pictures is held to (`export._vision_carried`):
            # the vision sections, Gemma 4's image markers and patch budget, and the
            # template the pictures path trains with (`llm_images.TEMPLATE_SHA256`),
            # read back from the bundle. export_hf handed the flags may still write
            # something else, and nothing before this reads what it wrote.
            refused, carried = export._vision_carried(
                EXPORT_CHECK,
                Path(one.artifact),
                {
                    "vision_tokens": llm_images.VISION_TOKENS,
                    "template_sha256": llm_images.TEMPLATE_SHA256,
                },
                one.bundle_template,
            )
            if refused is not None:
                checks.add(refused)
                return None
            # A picture export declares the exporter's sampler (TOP_P, k 64 at
            # litert-torch 0.11.1, `llm_images`), where the text
            # export of the merged twin declares none: said, as `convert` says it.
            sampler = (carried or {}).get("sampler")
            if sampler:
                limitations.append(llm_images.sampler_note(sampler))
        if audio:
            # What a checkpoint trained on audio clips is held to
            # (`export._audio_carried`): the audio sections, Gemma 4's audio
            # markers where named, and the template audio trains with, which is
            # the pictures' (`llm_audio.record_problem`).
            refused, _ = export._audio_carried(
                EXPORT_CHECK,
                Path(one.artifact),
                {"template_sha256": llm_images.TEMPLATE_SHA256},
                one.bundle_template,
            )
            if refused is not None:
                checks.add(refused)
                return None
        shutil.move(str(one.artifact), artifact)
        try:
            config = json.loads((Path(checkpoint) / "config.json").read_text("utf-8"))
        except (OSError, ValueError) as exc:
            checks.add(
                Check.failed(EXPORT_CHECK, f"{checkpoint}/config.json: {exc}", observed=observed)
            )
            artifact.unlink(missing_ok=True)
            return None
    try:
        sections = read_signatures(artifact, request.env)
    except lora.LoraError as exc:
        make = Check.unchecked if isinstance(exc, _NotRun) else Check.failed
        checks.add(make(SLOTS_CHECK, str(exc), observed=observed))
        artifact.unlink(missing_ok=True)
        return None
    # The decoder is the section with a `decode` signature. An externalized
    # embedder is a section of its own (signatures `embedder`,
    # `prefill_embedder_<n>`, `decode_embedder`): an adapter bound there has
    # never been measured, so it must carry no LoRA input, and is checked for
    # that alone.
    decoders = [s for s in sections if "decode" in s["signatures"]]
    if len(decoders) != 1:
        checks.add(
            Check.failed(
                SLOTS_CHECK,
                f"{len(decoders)} TFLite sections of {artifact.name} carry a decode signature; "
                "the slots are checked on exactly one",
                observed={"sections": [s["section"] for s in sections]},
            )
        )
        artifact.unlink(missing_ok=True)
        return None
    others = [
        {"section": s["section"], "signatures": s["signatures"]}
        for s in sections
        if s is not decoders[0]
    ]
    rounded = isinstance(int4, dict) and int4.get("method") == int4_gptq.ROUND_TO_NEAREST
    checks.add(
        replace(
            Check.passed(EXPORT_CHECK, f"{artifact.name} ({artifact.stat().st_size} bytes)"),
            # The base's int4 rounded to nearest: no plain pass here either.
            caveat=int4_gptq.rounded_caveat(int4.get("reason")) if rounded and int4 else None,
        )
    )
    resolved = None
    if local is None:
        name = Path(checkpoint).name
        resolved = name if Path(checkpoint).parent.name == "snapshots" else None
    return _Exported(
        artifact=artifact,
        report={
            "config": config,
            "signatures": decoders[0]["signatures"],
            "other_sections": others,
            # The decoder section's bytes: the weights the slots sit beside.
            "weights_digest": "sha256:" + decoders[0]["sha256"],
            "resolved_revision": resolved,
            # The template the bundle carries, as the repack read it back.
            "template_sha256": (
                hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None
            ),
        },
        exporter={
            "converter": "litert_torch.generative.export_hf",
            "quantize": request.recipe,
            "slots": "litetune HF_SLOTS_SCRIPT" if request.rank else "none",
        },
        gpu_activation={"declared": one.gpu_activation, "note": one.gpu_activation_note},
        export_record=record,
        int4=int4,
    )


def _keep_int4_reports(
    int4: dict[str, Any] | None, made_in: Path, keep_in: Callable[[], Path]
) -> dict[str, Any] | None:
    """`int4` with the GPTQ step's reports moved out of the export's working directory.

    `run_export` ran in a temporary directory, removed once the base is in place: its GPTQ
    report, comparison report and rows the model wrote are kept beside the base, in a new
    folder of this run's own (`keep_in`, `owned.fresh_dir`), and the record names them there;
    an earlier run's are left where they are. The float checkpoint is not kept; `run_export`
    removed it.
    """
    if int4 is None or not made_in.is_dir():
        return int4
    kept_in = keep_in()
    moved: dict[str, str] = {}
    for item in made_in.iterdir():
        if item.is_file() and item.suffix in (".json", ".jsonl"):
            target = kept_in / item.name
            shutil.copy2(item, target)
            moved[str(item)] = str(target)

    def renamed(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: renamed(v) for k, v in value.items()}
        if isinstance(value, list):
            return [renamed(v) for v in value]
        if isinstance(value, str) and value in moved:
            return moved[value]
        return value

    return renamed(int4)


def _claim_artifact(
    output_dir: Path, artifact: Path, marker: str = export.CONVERT_MARKER
) -> str | None:
    """Why `artifact` and its `.json` cannot be written under `output_dir`, or None, having
    removed an earlier run's -- so a failure here cannot leave one in place.

    Both are this stage's only where the convert record (`export.CONVERT_MARKER`, one per
    output folder) lists them with the bytes there: a file of anyone else's, a folder or a
    link at either name, or a link on the way to them, refuses the base and is kept."""
    try:
        ledger = owned.OwnedRecord.read(output_dir, marker)
    except owned.RecordRefused as exc:
        return str(exc)
    paths = (artifact, artifact.with_suffix(".json"))
    for path in paths:
        below = owned.link_below(output_dir, path)
        if below is not None:
            return (
                f"{below} is a link, or a file where a folder goes, and convert writes nothing "
                "through one; move it away or pass another --output-dir"
            )
        if os.path.lexists(path) and not ledger.owns(path.relative_to(output_dir).as_posix()):
            return (
                f"{path} is already there and {marker} does not record it as this stage's "
                "own; it is left as it is. Move it away or pass another --output-dir"
            )
    owned.make_owned_dir(output_dir, artifact.parent)
    for path in paths:
        owned.unlink_owned(output_dir, path)
    return None


def _record_artifact(
    output_dir: Path,
    artifact: Path,
    record: dict[str, Any],
    marker: str = export.CONVERT_MARKER,
) -> None:
    """Write `artifact`'s `.json` (`owned.write_owned`) and record both in the convert record
    as this stage's, so a later run may replace them."""
    text = json.dumps(record, indent=2).encode("utf-8")
    path = artifact.with_suffix(".json")
    owned.write_owned(output_dir, path, text)
    ledger = owned.OwnedRecord.read(output_dir, marker)
    ledger.settle(
        {p.relative_to(output_dir).as_posix(): owned.sha256_of(p) for p in (artifact, path)},
        replace_all=False,
    )


def _keep_refused(export_dir: Path, artifact: Path) -> Path | None:
    """`export._set_aside`'s refused bundle, moved out of the working directory before it goes."""
    refused = sorted(export_dir.rglob("*.refused"))
    if not refused:
        return None
    # A name nothing holds: a refused bundle never replaces anything (`export._new_aside`).
    kept = export._new_aside(artifact)
    owned.check_owned(artifact.parent, kept)
    os.replace(refused[0], kept)
    return kept


# What `run_export`'s own record says about paths under the working directory,
# all gone once the base is in place: the record keeps everything else.
_WORK_PATH_KEYS = ("artifact", "companions", "sha256", "path")


def _export_record(ran: Any) -> dict[str, Any]:
    """`run_export`'s record, without the bundle's path and digest and the template's path.

    Those name files in the working directory, removed once the base is in
    place, and the digest is of the bundle before the `litetune.lora_base`
    section was written: kept, either would be mistaken for the base's own
    (the record's top-level `artifact` and `sha256`). The template's digests stay:
    they are of the template the bundle carries. The command line and the
    request still name the working directory, as where the export ran.
    """
    record: dict[str, Any] = ran.as_dict()
    observed = [
        entry["check"].get("observed")
        for entry in record.get("exports") or ()
        if isinstance(entry.get("check"), dict)
    ]
    observed += [c.get("observed") for c in (record.get("checks") or {}).get("checks") or ()]
    for entry in record.get("exports") or ():
        for key in _WORK_PATH_KEYS:
            entry.pop(key, None)
    for found in observed:
        if isinstance(found, dict):
            found.pop("artifact", None)
            found.pop("sha256", None)
    if isinstance(record.get("chat_template"), dict):
        record["chat_template"].pop("path", None)
    return record


@dataclass(frozen=True)
class SlottedExportRequest(export.ExportRequest):
    """`export_hf`'s command line as `convert` builds it, run through `HF_SLOTS_SCRIPT`."""

    slot_rank: int = field(default=lora.DEFAULT_SLOT_RANK, kw_only=True)
    # `HF_SLOTS_SCRIPT`'s targets: attention alone, or the MLP's too.
    slot_targets: SlotTargets = field(default=SLOT_TARGETS_ATTENTION, kw_only=True)
    slots_script: Path = field(default=Path("slots.py"), kw_only=True)

    def argv(
        self,
        recipe: str,
        chat_template: Path | None = None,
        *,
        model: str | None = None,
        quantization: str | None = None,
    ) -> list[str]:
        exporter = super().argv(recipe, chat_template, model=model, quantization=quantization)
        return [
            "python",
            str(self.slots_script),
            str(self.slot_rank),
            self.slot_targets,
            "--",
            *exporter,
        ]


class _NotRun(lora.LoraError):
    """A step that did not run to an answer: a timeout, or an environment that did not start."""


def _snapshot(
    model: str, revision: str | None, env: envs.StageEnv, work: Path, timeout_s: int
) -> Path:
    """The local directory of `model`'s Hub snapshot at `revision`, fetched in `env`."""
    script = work / "resolve.py"
    script.write_text(RESOLVE_SCRIPT, encoding="utf-8")
    try:
        proc = env.run(["python", str(script), model, revision or ""], timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise _NotRun(f"fetching {model} gave no answer after {timeout_s} s (timeout)") from exc
    except OSError as exc:
        raise _NotRun(f"the {env.name} environment could not run the fetch: {exc}") from exc
    lines = (proc.stdout or "").strip().splitlines()
    if proc.returncode != 0 or not lines:
        tail = (proc.stderr or "").strip()[-400:]
        raise lora.LoraError(f"could not fetch {model}@{revision or 'main'}: {tail or 'no stderr'}")
    try:
        path = Path(json.loads(lines[-1])["path"])
    except (ValueError, KeyError, TypeError) as exc:
        raise lora.LoraError(f"fetching {model} ended on {lines[-1][:200]!r}") from exc
    if not path.is_dir():
        raise lora.LoraError(f"fetching {model} named {path}, which is not a directory")
    return path


def read_signatures(artifact: Path, env: envs.StageEnv = envs.EXPORT) -> list[dict[str, Any]]:
    """Each TFLite section of `artifact`: `section`, `sha256`, `bytes` and `signatures`."""
    with tempfile.TemporaryDirectory(prefix=".lora-sigs-") as tmp:
        script = Path(tmp) / "signatures.py"
        script.write_text(READ_SIGNATURES_SCRIPT, encoding="utf-8")
        try:
            proc = env.run(
                ["python", str(script), str(Path(artifact).absolute())], timeout=READ_TIMEOUT_S
            )
        except subprocess.TimeoutExpired as exc:
            raise _NotRun(
                f"reading {artifact}'s signatures gave no answer after {READ_TIMEOUT_S} s"
            ) from exc
        except OSError as exc:
            raise _NotRun(
                f"the {env.name} environment could not read the signatures: {exc}"
            ) from exc
    lines = (proc.stdout or "").strip().splitlines()
    if proc.returncode != 0 or not lines:
        tail = (proc.stderr or "").strip()[-400:]
        raise lora.LoraError(f"could not read {artifact}'s signatures: {tail or 'no stderr'}")
    try:
        sections = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise lora.LoraError(
            f"reading {artifact}'s signatures ended on {lines[-1][:200]!r}, not JSON"
        ) from exc
    if not isinstance(sections, list) or not sections:
        raise lora.LoraError(f"{artifact} has no TFLite section the signatures could be read from")
    return sections


def _discard(result: LoraBaseResult, artifact: Path) -> LoraBaseResult:
    """`result`, with the exported file removed: a base that failed a check is not left as one."""
    artifact.unlink(missing_ok=True)
    result.record["discarded"] = str(artifact)
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_base_section(artifact: Path, env: envs.StageEnv = envs.EXPORT) -> dict[str, Any] | None:
    """The `litetune.lora_base` payload of `artifact`, or None when it has none.

    Every way the read can end without an answer is a `LoraError` naming it.
    """
    with tempfile.TemporaryDirectory(prefix=".lora-read-") as tmp:
        script = Path(tmp) / "read.py"
        script.write_text(READ_SECTION_SCRIPT, encoding="utf-8")
        try:
            proc = env.run(
                ["python", str(script), str(Path(artifact).absolute()), lora.BASE_SECTION_NAME],
                timeout=READ_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired as exc:
            raise lora.LoraError(
                f"reading {artifact}'s sections gave no answer after {READ_TIMEOUT_S} s"
            ) from exc
    if proc.returncode != 0:
        raise lora.LoraError(f"could not read {artifact}'s sections: {(proc.stderr or '')[-400:]}")
    lines = (proc.stdout or "").strip().splitlines()
    if not lines:
        raise lora.LoraError(f"reading {artifact}'s sections printed nothing")
    not_a_list = (
        f"reading {artifact}'s sections ended on {lines[-1][:200]!r}, not the JSON list of "
        "payloads the script prints"
    )
    try:
        found = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise lora.LoraError(not_a_list) from exc
    if not isinstance(found, list) or not all(isinstance(f, str) for f in found):
        raise lora.LoraError(not_a_list)
    if len(found) > 1:
        raise lora.LoraError(f"{artifact} carries {len(found)} {lora.BASE_SECTION_NAME} sections")
    if not found:
        return None
    try:
        payload = json.loads(found[0])
    except json.JSONDecodeError as exc:
        raise lora.LoraError(f"{artifact}'s {lora.BASE_SECTION_NAME} section is not JSON") from exc
    if not isinstance(payload, dict):
        raise lora.LoraError(f"{artifact}'s {lora.BASE_SECTION_NAME} section is not a JSON object")
    return payload


# ---------------------------------------------------------------------------
# An adapter for a base
# ---------------------------------------------------------------------------

ADAPTER_CHECK = "adapter written for the base and read back"


@dataclass
class AdapterResult:
    checks: CheckSet
    artifact: Path | None = None
    metadata: dict[str, Any] | None = None
    record: dict[str, Any] = field(default_factory=dict)


def safetensors_keys(path: Path) -> list[str]:
    """The tensor names in a safetensors file, read from its JSON header alone."""
    import struct

    with Path(path).open("rb") as fh:
        (length,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(length))
    return [k for k in header if k != "__metadata__"]


TUNE_RECORD = Path("model") / "litetune.json"
ADAPTER_RECORD = lora.ADAPTER_RECORD


def adapter_record(adapter_dir: Path) -> tuple[dict[str, Any], Path]:
    """The tune run's record of the adapter in `adapter_dir`, and where it was read.

    The record the adapter carries (`ADAPTER_RECORD`), else the tune run's `model/litetune.json`
    beside it (a run of an earlier litetune). Raises `LoraError` -- a refusal, before anything
    runs -- for a directory that is not an adapter (naming the one that is, where it is the tune
    run's output or its merged model), for an adapter with no record, and for a record that is
    not one. Refused rather than checked on the adapter's config alone: the revision and the
    delivery are what keep an adapter off a base it was not trained on, and only the record
    says them.
    """
    adapter_dir = Path(adapter_dir)
    if not (adapter_dir / "adapter_config.json").is_file():
        for candidate in (adapter_dir / "adapter", adapter_dir.parent / "adapter"):
            if (candidate / "adapter_config.json").is_file():
                raise lora.LoraError(
                    f"{adapter_dir} is not an adapter: --for-base reads the adapter/ directory "
                    f"`tune --delivery adapter` writes; pass --model {candidate}"
                )
        raise lora.LoraError(
            f"{adapter_dir} holds no adapter_config.json: --for-base reads the adapter/ "
            "directory `tune --delivery adapter` writes"
        )
    for path in (adapter_dir / ADAPTER_RECORD, adapter_dir.parent / TUNE_RECORD):
        if not path.is_file():
            continue
        try:
            record = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise lora.LoraError(f"{path} cannot be read: {exc}") from exc
        if not isinstance(record, dict):
            raise lora.LoraError(f"{path} holds {type(record).__name__}, not a tune run's record")
        return record, path
    raise lora.LoraError(
        f"{adapter_dir} carries no record of the tune run that trained it ({ADAPTER_RECORD} in "
        f"it, or {TUNE_RECORD} beside it), so its revision and delivery cannot be checked "
        "against the base: pass the adapter/ directory a `tune --delivery adapter` run wrote, "
        "as it left it"
    )


def adapter_identity_problems(
    adapter_dir: Path,
    peft: lora.PeftAdapter,
    base: dict[str, Any],
    source_sha256: str,
    record: Mapping[str, Any] | None = None,
    record_path: Path | None = None,
) -> list[str]:
    """Why the adapter in `adapter_dir` was not trained for the model `base` was exported from.

    The adapter's own `adapter_config.json` must name the base's model id (a Hugging Face
    cache snapshot directory counting as the Hub id it holds, `models.canonical_model_id`).
    The tune run's record (`adapter_record`, read here when not given) must name the base's
    revision, record delivery `adapter`, and name this file's digest.
    """
    if record is None:
        record, record_path = adapter_record(adapter_dir)
    problems = []
    named = base.get("base_model")
    if not peft.base_model:
        problems.append(
            "adapter_config.json names no base_model_name_or_path, so the model the adapter "
            "was trained on is unknown"
        )
    elif models.canonical_model_id(peft.base_model) != models.canonical_model_id(str(named)):
        problems.append(
            f"the adapter was trained on {peft.base_model}, the base was exported from {named}"
        )
    if record.get("delivery") != "adapter":
        problems.append(
            f"{record_path} records delivery {record.get('delivery', 'merged')!r}: its "
            "reference merged the adapter as trained, not in float32 on the base; tune with "
            "--delivery adapter, or convert the merged checkpoint with convert litertlm"
        )
    revision, base_revision = record.get("base_model_revision"), base.get("base_model_revision")
    repo = models.canonical_model_id(str(named))
    if revision is None or base_revision is None:
        problems.append(
            f"the revision is unknown on one side (tune run {revision}, base {base_revision}): "
            "an adapter is written only for the revision it was trained on; tune again, which "
            "records the revision it loaded"
        )
    elif revision != base_revision:
        problems.append(
            f"the tune run trained on revision {revision}, the base was exported from "
            f"{base_revision}: export a base at the adapter's revision with convert litertlm "
            f"--lora-slots --model {models.hub_snapshot_path(repo, str(revision))} (the "
            "Hugging Face cache snapshot directory of that revision), or tune again from the "
            "base's"
        )
    recorded = record.get("adapter_sha256")
    if recorded is None:
        problems.append(
            "the tune run's record names no adapter_sha256: which adapter it merged into its "
            "reference is not established"
        )
    elif recorded != source_sha256:
        problems.append(
            f"{adapter_dir / 'adapter_model.safetensors'} is {source_sha256}, and the tune run "
            f"merged {recorded} into its reference"
        )
    return problems


# `bundle.OWNED_MARKER`: the record of a bundle's output folder, which `bundle --lora-file`
# writes into as `bundle` does. Named here, as bundle imports what this module needs.
BUNDLE_MARKER = ".litetune-bundle-run"


def _staging_dir(output_dir: Path) -> Path:
    """A new folder of this run's own in `output_dir` (made if absent, never through a link):
    the adapter is written there, its partial write too, and the folder goes when the run
    ends -- so no name an earlier run or anyone else left is written or removed."""
    owned.make_owned_dir(output_dir, output_dir)
    return Path(tempfile.mkdtemp(prefix=".litetune-adapter-", dir=output_dir))


def _install_adapter(output_dir: Path, staged: Path, final: Path, marker: str) -> str | None:
    """Move `staged` to `final`, or say why not: `final` and its `.json` are written only where
    nothing is, or where `marker`'s record lists them as this stage's (`_claim_artifact`)."""
    claimed = _claim_artifact(output_dir, final, marker)
    if claimed is not None:
        return claimed
    owned.check_owned(output_dir, final)
    os.replace(staged, final)
    return None


def convert_adapter(
    adapter_dir: Path,
    base_artifact: Path,
    output_dir: Path,
    *,
    task: str | None = None,
    env: envs.StageEnv = envs.EXPORT,
    auto_provision: bool = True,
    events: EventStream | None = None,
) -> AdapterResult:
    """The PEFT adapter in `adapter_dir`, as the LoRA file `base_artifact`'s slots take.

    The file is named by its content, `<task>.<8 hex>.lora.tflite`, and never
    rewritten in place: LiteRT-LM caches a loaded adapter by the file's device,
    inode, size and mtime in whole seconds (`GetScopedLoraKey`,
    resource_manager.cc at v0.20.0 and v0.21.0, L69 at v0.21.0) and never unloads one, so
    a file replaced under the same name within a second could be served stale.
    """
    from litetune import lora_adapter

    events = events or EventStream()
    checks = CheckSet(name=f"lora-adapter:{adapter_dir}")
    result = AdapterResult(checks=checks)
    adapter_dir, output_dir = Path(adapter_dir), output_root(output_dir)
    # Refusals of the input -- `LoraError`, which `convert` exits 4 on -- come before anything
    # runs: the wrong directory, an adapter with no record, a merged delivery.
    record, record_path = adapter_record(adapter_dir)
    # Its decision, checked as a plain convert checks a checkpoint's, before anything runs.
    from litetune.export import check_recorded_decision

    check_recorded_decision(record, record_path)
    if not Path(base_artifact).is_file():
        raise lora.LoraError(
            f"--for-base {base_artifact} is not a file: pass the .litertlm convert litertlm "
            "--lora-slots wrote"
        )
    if record.get("delivery") != "adapter":
        raise lora.LoraError(
            f"{record_path} records delivery {record.get('delivery', 'merged')!r}: the adapter "
            "of a merged run is not written for a base with LoRA slots, as its reference merged "
            "it as trained. Convert the merged checkpoint with convert litertlm --model "
            f"{adapter_dir.parent / 'model'}, or tune again with --delivery adapter"
        )
    try:
        if auto_provision:
            env.provision(events=events)
        base = read_base_section(base_artifact, env=env)
    except (lora.LoraError, OSError) as exc:
        checks.add(Check.failed(ADAPTER_CHECK, str(exc)))
        return result
    if base is None:
        raise lora.LoraError(
            f"{base_artifact} carries no {lora.BASE_SECTION_NAME} section: it was not exported "
            "with LoRA slots by litetune (`convert litertlm --lora-slots`)"
        )
    try:
        config = json.loads((adapter_dir / "adapter_config.json").read_text("utf-8"))
        # The family the section names, as exported; the model id is the fallback.
        family_rules = next(
            (r for r in models.RULES if r.family == base.get("family")), None
        ) or models.identify(str(base.get("base_model") or ""))
        peft = lora.check_adapter_config(
            config,
            int(base["rank"]),
            tuple(base.get("targets") or lora.PROJECTIONS),
            mlp_refused=family_rules.lora_mlp_refused if family_rules is not None else "",
            attention_names=family_rules.lora_attention_names if family_rules is not None else (),
        )
        weights = adapter_dir / "adapter_model.safetensors"
        source_sha256 = hash_file(weights)
        if problems := adapter_identity_problems(
            adapter_dir, peft, base, source_sha256, record, record_path
        ):
            raise lora.LoraError("; ".join(problems))
        geometry = lora.AttentionGeometry.from_dict(base["geometry"])
        keys = lora.peft_keys(
            safetensors_keys(weights),
            geometry.layers,
            peft.targets,
            attention_layers=geometry.attention_layers,
            kv_layers=geometry.kv_layer_indices,
            o_name=(
                family_rules.lora_attention_names[3]
                if family_rules is not None and family_rules.lora_attention_names
                else "o_proj"
            ),
        )
    except lora.LoraError:
        # The adapter does not fit the base, or was not trained for it: a refusal.
        raise
    except (OSError, ValueError, KeyError) as exc:
        checks.add(Check.failed(ADAPTER_CHECK, str(exc)))
        return result
    name = file_stem(task or adapter_dir.parent.name)
    metadata = lora.adapter_metadata(base, peft, task=name, source_sha256=source_sha256)
    try:
        stage = _staging_dir(output_dir)
    except OSError as exc:
        checks.add(Check.unchecked(ADAPTER_CHECK, f"{output_dir}: {exc}"))
        return result
    staging = stage / f"{name}.lora.tflite"
    try:
        spec = lora_adapter.adapter_spec(
            safetensors=weights,
            keys=keys,
            base=base,
            adapter=peft,
            metadata=metadata,
            output=staging,
        )
        written = lora_adapter.write_adapter(spec, env=env, auto_provision=False, events=events)
        if not written.written:
            fail = Check.unchecked if written.unchecked else Check.failed
            checks.add(fail(ADAPTER_CHECK, written.reason or "not written"))
            return result
        problems = lora.check_adapter_file(lora.read_adapter(staging), base)
        if problems:
            checks.add(Check.failed(ADAPTER_CHECK, "; ".join(problems[:5])))
            return result
        final = output_dir / f"{name}.{written.report['sha256'][:8]}.lora.tflite"
        refused = _install_adapter(output_dir, staging, final, export.CONVERT_MARKER)
        if refused is not None:
            checks.add(Check.unchecked(ADAPTER_CHECK, refused))
            return result
    except lora.LoraError as exc:
        checks.add(Check.failed(ADAPTER_CHECK, str(exc)))
        return result
    finally:
        # Whatever did not become the deliverable is not left beside it: the run's own folder.
        shutil.rmtree(stage, ignore_errors=True)
    result.artifact, result.metadata = final, metadata
    result.record = {
        "adapter_dir": str(adapter_dir),
        "base_artifact": str(base_artifact),
        "artifact": str(final),
        "sha256": written.report["sha256"],
        "tensors_sha256": written.report["tensors_sha256"],
        "bytes": written.report["bytes"],
        "rank_trained": peft.rank,
        "rank_slots": base["rank"],
        "scale": peft.scale,
        "metadata": metadata,
    }
    _record_artifact(output_dir, final, result.record, export.CONVERT_MARKER)
    checks.add(
        Check.passed(
            ADAPTER_CHECK,
            f"{final.name}: {len(keys)} tensors, rank {peft.rank} padded to {base['rank']}, "
            f"{written.report['bytes']} bytes",
        )
    )
    events.artifact(str(final), name=final.name, verified=False)
    return result


BUNDLE_CHECK = "adapter bundled"
# Named by the task the manifest measured: a decision's copy carries the decision
# when verify's status allows it, a generative one how verify generated.
DECISION_BUNDLE_CHECK = "adapter bundled with its decision"
GENERATION_BUNDLE_CHECK = "adapter bundled with how verify generated"


def bundle_check_name(manifest: Mapping[str, Any]) -> str:
    """The bundle check's name for what `manifest` measured: a decision, answers, or neither."""
    if isinstance(manifest.get("decision"), dict):
        return DECISION_BUNDLE_CHECK
    harness = manifest.get("harness")
    if isinstance(harness, dict) and harness.get("prompt_mode") is not None:
        return GENERATION_BUNDLE_CHECK
    return BUNDLE_CHECK


def _bundled_outcome(status: str) -> Outcome:
    """A written copy's check, as verify's status reads: only a passed verify passes it.

    The copy is made either way, carrying the status; a failed gate or smoke test is a
    measured failure, and anything else -- inconclusive, unmeasured, a harness fault --
    established nothing, so the check could not be passed by bundling alone.
    """
    if status == "passed":
        return Outcome.PASSED
    if status in ("failed_gate", "failed_smoke"):
        return Outcome.FAILED
    return Outcome.UNCHECKED


def file_stem(task: object) -> str:
    """A task name as a file name: letters, digits, `.`, `_` and `-`, never a path."""
    import re

    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(task or "")).strip("._")[:64]
    return cleaned or "adapter"


DECISION_STATUSES = ("passed", "inconclusive")


def _generation_of(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """What a generative verify manifest says an app must reproduce, and what verify found.

    The prompt mode verify generated in (`harness.prompt_mode`, which marks the
    manifest generative, `bundle_adapter`), the declarations' digest (`None` when it
    measured none), the scorer's name; the float twin's comparison with the
    reference (`None` when there was none) and each gate's outcome as verify wrote
    it, so that a copy says what it was held to and not only that it was measured.
    """
    harness = manifest.get("harness")
    harness = harness if isinstance(harness, dict) else {}
    scorer = manifest.get("scorer")
    scorer = scorer if isinstance(scorer, dict) else {}
    lora_record = manifest.get("lora")
    lora_record = lora_record if isinstance(lora_record, dict) else {}
    gates = manifest.get("gates")
    # A structured-output manifest's schema and what was measured under it,
    # checked against its digest; absent for every other task.
    section = structured.bundle_section(manifest)
    return {
        "prompt_mode": harness.get("prompt_mode"),
        "declarations_sha256": harness.get("declarations_sha256"),
        "scorer": scorer.get("name"),
        **(
            {"structured_output": structured.with_app_schema(section)}
            if section is not None
            else {}
        ),
        "twin": lora_record.get("twin"),
        "gates": [
            {"name": g.get("name"), "outcome": g.get("outcome")}
            for g in (gates if isinstance(gates, list) else [])
            if isinstance(g, dict)
        ],
    }


def tensors_sha256(adapter_path: Path, adapter: lora.AdapterFile) -> str:
    """The digest `ADAPTER_SCRIPT` reports as `tensors_sha256`: names, shapes and bytes."""
    digest = hashlib.sha256()
    with Path(adapter_path).open("rb") as fh:
        for tensor in sorted(adapter.tensors.values(), key=lambda t: t.offset):
            fh.seek(tensor.offset)
            digest.update(tensor.name.encode() + b"\0" + json.dumps(list(tensor.shape)).encode())
            digest.update(fh.read(tensor.size))
    return digest.hexdigest()


def _decision_section_problems(manifest: dict[str, Any], section: dict[str, Any]) -> list[str]:
    """Why a verify manifest's decision section cannot go into an adapter's metadata.

    The merged bundle parses the same section (`cli._check_decision`); a
    copy of the adapter carries it as the decision the application asks.
    """
    from litetune.decision_verify import decision_of_section
    from litetune.decisions import DecisionError

    try:
        digest = decision_of_section(section).digest()
    except DecisionError as exc:
        return [f"the decision section in the verify manifest is not a decision: {exc}"]
    recorded = (manifest.get("decision") or {}).get("decision_sha256")
    if recorded != digest:
        return [
            f"the verify manifest records the decision as {recorded}, and its section "
            f"holds {digest}"
        ]
    return []


def bundle_adapter(
    base_artifact: Path,
    lora_file: Path,
    manifest: dict[str, Any],
    output_dir: Path,
    *,
    env: envs.StageEnv = envs.EXPORT,
    auto_provision: bool = True,
    events: EventStream | None = None,
) -> tuple[AdapterResult, str]:
    """A copy of `lora_file` carrying the decision verify measured on `base_artifact`.

    The decision travels in the adapter, not the base: the base is shared by
    every adapter, and could carry one task's question only. It is written
    only when verify passed or was inconclusive, as `bundle` writes a merged
    model's section; otherwise the copy carries none, and the verify status is
    returned for the exit code. The tensors are copied byte for byte from the
    file verify measured, and their digest is compared before and after.
    `verified_against` pins the copy to the base build it was measured on.
    The copy keeps what the measured file says about its training -- the
    projections, the rank and alpha, the PEFT adapter it was written from.
    """
    from litetune import lora_adapter
    from litetune.verify import Status

    events = events or EventStream()
    checks = CheckSet(name=f"lora-bundle:{lora_file}")
    result = AdapterResult(checks=checks)
    check_name = bundle_check_name(manifest)
    status = str(manifest.get("status"))
    measured = manifest.get("lora") if isinstance(manifest.get("lora"), dict) else None
    model: dict[str, Any] = manifest["model"] if isinstance(manifest.get("model"), dict) else {}
    # Read by type, so a malformed manifest is a failed check below rather than a crash.
    decision_entry = manifest.get("decision")
    section_entry = decision_entry.get("section") if isinstance(decision_entry, dict) else None
    section = section_entry.get("payload") if isinstance(section_entry, dict) else None
    # A decision manifest carries `decision` once verify read the decision; a
    # generative one (text, tool calls, pictures, audio) carries the prompt mode
    # it generated in (`harness.prompt_mode`, written once the answers were
    # measured), and its copy carries `generation` instead. A manifest with
    # neither stopped before measuring anything.
    is_decision = isinstance(manifest.get("decision"), dict)
    harness = manifest.get("harness")
    is_generation = (
        not is_decision and isinstance(harness, dict) and harness.get("prompt_mode") is not None
    )
    problems = []
    # Present and not an object: neither a decision manifest nor a generative one.
    if decision_entry is not None and not isinstance(decision_entry, dict):
        problems.append(
            f"the verify manifest's decision is a {type(decision_entry).__name__}, not an object"
        )
    if status not in {s.value for s in Status}:
        problems.append(
            f"the verify manifest's status is {manifest.get('status')!r}, not one verify writes"
        )
    elif (
        status in DECISION_STATUSES
        and not is_generation
        and not (isinstance(section, dict) and section)
    ):
        problems.append(
            f"verify's status is {status} and its manifest carries no decision section and no "
            "generated answers: the copy would ship as verified without what verify measured"
        )
    if measured is None:
        problems.append("the verify manifest measured no LoRA file (`verify --lora-file`)")
    elif measured.get("sha256") is None:
        problems.append(
            f"verify did not get as far as measuring the LoRA file (status {status}): its "
            "manifest records no digest of it"
        )
    else:
        if hash_file(Path(lora_file)) != measured.get("sha256"):
            problems.append(f"{lora_file} is not the LoRA file verify measured")
        on_disk = hash_file(Path(base_artifact)).split(":", 1)[-1]
        if on_disk != str(model.get("sha256", "")).split(":", 1)[-1]:
            problems.append(f"{base_artifact} is not the base verify measured")
    if is_generation:
        try:
            structured.bundle_section(manifest)
        except structured.SchemaError as exc:
            problems.append(str(exc))
    if status in DECISION_STATUSES and is_decision and isinstance(section, dict) and section:
        problems.extend(_decision_section_problems(manifest, section))
    if problems:
        checks.add(Check.failed(check_name, "; ".join(problems)))
        return result, status
    assert measured is not None
    adapter = lora.read_adapter(Path(lora_file))
    base = measured["base"]
    # The copy's metadata is rebuilt from `base`, so checking the copy alone
    # can never catch a file keyed to another lineage: check the measured file.
    if mismatched := lora.check_adapter_file(adapter, base):
        checks.add(Check.failed(check_name, "; ".join(mismatched[:5])))
        return result, status
    source = adapter.metadata or {}
    rank_trained, alpha, targets = (source.get(k) for k in ("rank_trained", "alpha", "targets"))
    if rank_trained is None or alpha is None or targets is None:
        absent = [k for k in ("rank_trained", "alpha", "targets") if source.get(k) is None]
        checks.add(
            Check.failed(
                check_name,
                f"the measured file's metadata records no {', '.join(absent)}, which the copy "
                "carries over",
            )
        )
        return result, status
    peft = lora.PeftAdapter(
        rank=int(rank_trained),
        alpha=float(alpha),
        scale=float(alpha) / int(rank_trained),
        base_model=base.get("base_model"),
        targets=tuple(targets),
    )
    with_decision = status in DECISION_STATUSES and is_decision
    generation = _generation_of(manifest) if is_generation else None
    metadata = lora.adapter_metadata(
        base,
        peft,
        task=source.get("task"),
        decision=section if with_decision else None,
        verified_against={
            "weights_digest": base.get("weights_digest"),
            "base_sha256": model.get("sha256"),
            "recipe": base.get("recipe"),
            "status": status,
        },
        source_sha256=source.get("source_sha256"),
        generation=generation,
    )
    notes: list[str] = []
    answers = (generation or {}).get("structured_output")
    if answers is not None and (note := structured.schema_note(answers["schema"])) is not None:
        notes.append(note)
    text = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if (
        answers is not None
        and "app_schema" in answers
        and len(text.encode("utf-8")) > lora.ADAPTER_METADATA_MAX
    ):
        # The copy is not lost for the second text of its schema.
        del answers["app_schema"]
        notes.append(
            "the schema's form for flutter_edge_ai's ResponseFormat.jsonSchema is not in the "
            f"file: with it the metadata is over {lora.ADAPTER_METADATA_MAX} bytes"
        )
        text = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(text.encode("utf-8")) > lora.ADAPTER_METADATA_MAX:
        checks.add(
            Check.failed(
                check_name,
                f"the copy's metadata would be {len(text.encode('utf-8'))} bytes, over "
                f"{lora.ADAPTER_METADATA_MAX}",
            )
        )
        return result, status
    output_dir = output_root(output_dir)
    try:
        stage = _staging_dir(output_dir)
    except OSError as exc:
        checks.add(Check.unchecked(check_name, f"{output_dir}: {exc}"))
        return result, status
    staging = stage / f"{Path(lora_file).name}.staging"
    ordered = sorted(adapter.tensors.values(), key=lambda t: t.offset)
    spec = {
        "from_lora": str(Path(lora_file).absolute()),
        "tensors": [
            {"name": t.name, "offset": t.offset, "size": t.size, "shape": list(t.shape)}
            for t in ordered
        ],
        "rank_slots": int(base["rank"]),
        "metadata": text,
        "output": str(staging),
    }
    if auto_provision:
        env.provision(events=events)
    try:
        written = lora_adapter.write_adapter(spec, env=env, auto_provision=False, events=events)
        if not written.written:
            fail = Check.unchecked if written.unchecked else Check.failed
            checks.add(fail(check_name, written.reason or "not written"))
            return result, status
        before = tensors_sha256(Path(lora_file), adapter)
        copy = lora.read_adapter(staging)
        after = tensors_sha256(staging, copy)
        problems = lora.check_adapter_file(copy, base)
        if before != after:
            problems.append("the bundled copy's tensors are not the measured file's")
        if problems:
            checks.add(Check.failed(check_name, "; ".join(problems[:5])))
            return result, status
        # From the file's own metadata, which is data: never a path.
        task = file_stem(source.get("task"))
        final = output_dir / f"{task}.{written.report['sha256'][:8]}.lora.tflite"
        refused = _install_adapter(output_dir, staging, final, BUNDLE_MARKER)
        if refused is not None:
            checks.add(Check.unchecked(check_name, refused))
            return result, status
    except lora.LoraError as exc:
        checks.add(Check.failed(check_name, str(exc)))
        return result, status
    finally:
        # A copy that failed its own read-back is not left beside the deliverables.
        shutil.rmtree(stage, ignore_errors=True)
    result.artifact, result.metadata = final, metadata
    result.record = {
        "artifact": str(final),
        "sha256": written.report["sha256"],
        "tensors_sha256": after,
        "measured_lora_file": str(lora_file),
        "base_artifact": str(base_artifact),
        "verify_status": status,
        "decision_written": with_decision,
        "generation_written": generation is not None,
        "metadata": metadata,
        **({"limitations": notes} if notes else {}),
    }
    _record_artifact(output_dir, final, result.record, BUNDLE_MARKER)
    checks.add(
        Check(
            name=check_name,
            outcome=_bundled_outcome(status),
            detail=f"{final.name}: the measured tensors, "
            + (
                "with the decision and its calibration"
                if with_decision
                else (
                    "with how verify generated and what it found"
                    if generation is not None
                    else "without a decision"
                )
            )
            + f"; verify's status is {status}",
        )
    )
    # A generative copy is announced as a merged bundle is, unverified: its verify
    # status passes on a measurement with no bar set (the conversion-cost gate is
    # could_not_check without one), so it says what was measured, not that it met
    # a bar.
    events.artifact(str(final), name=final.name, verified=with_decision)
    return result, status
