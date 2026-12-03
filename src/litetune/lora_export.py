"""Export a base `.litertlm` with LoRA input slots, and the adapter files that fit it.

`export.py` drives `litert-torch export_hf`, which has no LoRA inputs. Only the
older authored-model path, `litert_torch.generative.utilities.converter`, can
give a model's `prefill_*` and `decode` signatures the inputs LiteRT-LM v0.20.0
binds an adapter to (`convert_to_litert(..., lora_ranks=[R])`), and only for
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
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litetune import decision_section, envs, lora, models
from litetune.checks import Check, CheckSet
from litetune.events import EventStream
from litetune.storage import hash_file

logger = logging.getLogger(__name__)

BASE_TIMEOUT_S = 3600
READ_TIMEOUT_S = 600
STDERR_TAIL_CHARS = 2000

SLOTS_CHECK = "LoRA input slots match the runtime's contract"
EXPORT_CHECK = "base exported through litert-torch's converter"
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
        raise SystemExit(f"no builder {spec['builder']!r}")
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
    tflite = converter.convert_to_tflite(
        model, str(work), "model", list(spec["prefill_lengths"]), spec["kv_cache_length"],
        None, 0, spec["quantize"], None, [spec["rank"]] if spec["rank"] else None, ec,
    )
    tflite = tflite if os.path.isfile(tflite) else glob.glob(str(work / "*.tflite"))[0]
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
        raise SystemExit(f"the builder wrote {len(built)} .litertlm files")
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
    }


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(sys.argv[2]).write_text(json.dumps(main(spec)), encoding="utf-8")
'''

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
    """One export through the converter: a slotted base (`rank` > 0) or a merged twin (0)."""

    model: str
    output_dir: Path
    recipe: str
    rank: int = lora.DEFAULT_SLOT_RANK
    revision: str | None = None
    # Slots for the MLP's gate, up and down too (`lora.MLP_SLOT_OFFSETS`).
    mlp: bool = False
    prefill_lengths: Sequence[int] = DEFAULT_PREFILL_LENGTHS
    kv_cache_length: int = DEFAULT_KV_CACHE_LENGTH
    env: envs.StageEnv = envs.EXPORT
    auto_provision: bool = True
    timeout_s: int = BASE_TIMEOUT_S

    def __post_init__(self) -> None:
        if self.rank:
            lora.check_slot_rank(self.rank)
        elif self.mlp:
            raise lora.LoraError("MLP slots need a slot rank; --lora-slots 0 exports none")
        if self.recipe not in LEGACY_RECIPES:
            raise lora.LoraError(
                f"recipe {self.recipe!r} has no counterpart in litert-torch's converter, which "
                f"exports LoRA slots; one of {sorted(LEGACY_RECIPES)}"
            )
        object.__setattr__(self, "output_dir", Path(self.output_dir))


@dataclass
class LoraBaseResult:
    request: LoraBaseRequest
    checks: CheckSet
    artifact: Path | None = None
    payload: dict[str, Any] | None = None
    record: dict[str, Any] = field(default_factory=dict)
    sha256: str | None = None


def _identity(model: str) -> tuple[str, str | None, Path | None]:
    """The base model id, its revision, and a local checkpoint when `model` is a directory."""
    path = Path(model)
    if path.is_dir():
        record_path = path / "litetune.json"
        record = json.loads(record_path.read_text("utf-8")) if record_path.is_file() else {}
        base = record.get("base_model")
        if not base:
            raise lora.LoraError(
                f"{model} is a directory without a litetune.json naming its base model; "
                "pass the Hub id, or a checkpoint `tune` wrote"
            )
        return str(base), record.get("base_model_revision"), path
    return model, None, None


def export_lora_base(request: LoraBaseRequest, events: EventStream | None = None) -> LoraBaseResult:
    """Export, check the slots, repack, write and read back the section."""
    from litetune.export import repack_bundle

    events = events or EventStream()
    checks = CheckSet(name=f"lora-base:{request.model}")
    result = LoraBaseResult(request=request, checks=checks)
    base_model, recorded_revision, local = _identity(request.model)
    revision = request.revision or recorded_revision
    if local is not None and request.rank:
        # `_identity` accepts a directory only with the litetune.json `tune`
        # writes, so this is a tuned checkpoint. Its weights already hold one
        # task's adapter, and every adapter written for the base would add to it.
        checks.add(
            Check.failed(
                EXPORT_CHECK,
                f"{request.model} is a checkpoint `tune` wrote (its litetune.json names "
                f"{base_model}): a base with LoRA slots must be the model the adapters were "
                f"trained on, so export it from {base_model}. A tuned checkpoint exports with "
                "--lora-slots 0, as the merged model a base plus adapter is compared with",
                observed={"model": request.model, "base_model": base_model},
            )
        )
        return result
    rules = models.identify(base_model)
    if rules is None or rules.lora_slots_exporter is None:
        family = rules.family if rules is not None else "no family litetune has a rule for"
        checks.add(
            Check.failed(
                EXPORT_CHECK,
                f"{base_model} ({family}): litetune exports LoRA slots only for families whose "
                "litert-torch builder is Gemma 3's (FunctionGemma, Gemma 3 270M and 1B); "
                "measured on Gemma 3 270M and 1B and FunctionGemma 270M",
                observed={"model": base_model},
            )
        )
        return result
    template = Path(models.functiongemma_template()) if rules.family == "functiongemma" else None

    out_dir = request.output_dir / request.recipe
    out_dir.mkdir(parents=True, exist_ok=True)
    slots = f".lora{request.rank}" + ("-mlp" if request.mlp else "")
    stem = Path(base_model).name + (slots if request.rank else ".merged-legacy")
    artifact = out_dir / f"{stem}.litertlm"
    if request.auto_provision:
        request.env.provision(events=events)
    with tempfile.TemporaryDirectory(prefix=".lora-base-", dir=out_dir) as tmp:
        work = Path(tmp)
        script, spec_path, result_path = work / "base.py", work / "spec.json", work / "result.json"
        script.write_text(BASE_SCRIPT, encoding="utf-8")
        spec = {
            "work": str(work),
            "checkpoint": str(local) if local is not None else base_model,
            "revision": revision,
            "builder": rules.lora_slots_exporter,
            "rank": request.rank,
            "mlp": request.mlp,
            "quantize": LEGACY_RECIPES[request.recipe],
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
            checks.add(Check.unchecked(EXPORT_CHECK, f"no result after {request.timeout_s} s"))
            return result
        if proc.returncode != 0 or not result_path.is_file():
            tail = (proc.stderr or "").strip()[-STDERR_TAIL_CHARS:]
            checks.add(
                Check.failed(
                    EXPORT_CHECK,
                    f"the converter exited {proc.returncode}",
                    observed={"stderr": tail},
                )
            )
            return result
        report = json.loads(result_path.read_text("utf-8"))
    checks.add(Check.passed(EXPORT_CHECK, f"{artifact.name} ({artifact.stat().st_size} bytes)"))
    geometry = lora.AttentionGeometry.from_config(report["config"])
    if revision is None:
        revision = report.get("resolved_revision")

    expected = lora.slot_shapes(geometry, request.rank, request.mlp) if request.rank else None
    problems = check_signatures(report["signatures"], expected)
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

    repack = repack_bundle(artifact, request.env)
    result.record["gpu_activation"] = {"declared": repack.declared, "note": repack.note}
    if repack.broken:
        checks.add(Check.failed(EXPORT_CHECK, f"the repacked bundle is unsound: {repack.broken}"))
        return _discard(result, artifact)

    payload = None
    if request.rank:
        payload = lora.base_payload(
            base_model=base_model,
            revision=revision,
            family=rules.family,
            recipe=request.recipe,
            rank=request.rank,
            geometry=geometry,
            weights_digest=report["weights_digest"],
            mlp=request.mlp,
            exporter={
                "converter": "litert_torch.generative.utilities.converter",
                "quantize": LEGACY_RECIPES[request.recipe],
            },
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
            "recipe": request.recipe,
            "quantize": LEGACY_RECIPES[request.recipe],
            "rank": request.rank,
            "prefill_lengths": list(request.prefill_lengths),
            "kv_cache_length": request.kv_cache_length,
            "artifact": str(artifact),
            "sha256": result.sha256,
            "bytes": artifact.stat().st_size,
            "weights_digest": report["weights_digest"],
            "lora_base": payload,
            "start_token_id": report["start_token_id"],
            "stop_token_ids": report["stop_token_ids"],
            "stop_tokens": list(rules.extra_stop_tokens),
            "template_sha256": report["template_sha256"],
            "checks": checks.as_dict(),
        }
    )
    (out_dir / f"{stem}.json").write_text(json.dumps(result.record, indent=2), encoding="utf-8")
    events.artifact(str(artifact), name=artifact.name, verified=False)
    return result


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


def adapter_identity_problems(
    adapter_dir: Path, peft: lora.PeftAdapter, base: dict[str, Any], source_sha256: str
) -> list[str]:
    """Why the adapter in `adapter_dir` was not trained for the model `base` was exported from.

    The adapter's own `adapter_config.json` must name the base's model id
    exactly. When the tune run's record is beside the adapter (`tune` writes
    `<output>/adapter` and `<output>/model/litetune.json`), it must also name
    the base's revision, record delivery `adapter`, and, when it records the
    adapter's digest, name this file's.
    """
    problems = []
    if not peft.base_model:
        problems.append(
            "adapter_config.json names no base_model_name_or_path, so the model the adapter "
            "was trained on is unknown"
        )
    elif peft.base_model != base.get("base_model"):
        problems.append(
            f"the adapter was trained on {peft.base_model}, the base was exported from "
            f"{base.get('base_model')}"
        )
    record_path = adapter_dir.parent / TUNE_RECORD
    if not record_path.is_file():
        return problems
    record = json.loads(record_path.read_text("utf-8"))
    if record.get("delivery") != "adapter":
        problems.append(
            f"{record_path} records delivery {record.get('delivery', 'merged')!r}: its "
            "reference merged the adapter as trained, not in float32 on the base; tune with "
            "--delivery adapter"
        )
    revision, base_revision = record.get("base_model_revision"), base.get("base_model_revision")
    if revision is None or base_revision is None:
        problems.append(
            f"the revision is unknown on one side (tune run {revision}, base {base_revision}): "
            "an adapter is written only for the revision it was trained on; tune with "
            "--revision set to the base's"
        )
    elif revision != base_revision:
        problems.append(
            f"the tune run trained on revision {revision}, the base was exported from "
            f"{base_revision}"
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


def _unlink_staging(staging: Path) -> None:
    """Remove a staged file and the adapter script's own partial write, if either is there."""
    for path in (staging, Path(f"{staging}.partial")):
        path.unlink(missing_ok=True)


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
    resource_manager.cc at v0.20.0) and never unloads one, so a file replaced
    under the same name within a second could be served stale.
    """
    from litetune import lora_adapter

    events = events or EventStream()
    checks = CheckSet(name=f"lora-adapter:{adapter_dir}")
    result = AdapterResult(checks=checks)
    adapter_dir, output_dir = Path(adapter_dir), Path(output_dir)
    try:
        if auto_provision:
            env.provision(events=events)
        base = read_base_section(base_artifact, env=env)
        if base is None:
            raise lora.LoraError(
                f"{base_artifact} carries no {lora.BASE_SECTION_NAME} section: it was not exported "
                "with LoRA slots by litetune (`convert --lora-slots`)"
            )
        config = json.loads((adapter_dir / "adapter_config.json").read_text("utf-8"))
        peft = lora.check_adapter_config(
            config, int(base["rank"]), tuple(base.get("targets") or lora.PROJECTIONS)
        )
        weights = adapter_dir / "adapter_model.safetensors"
        source_sha256 = hash_file(weights)
        if problems := adapter_identity_problems(adapter_dir, peft, base, source_sha256):
            raise lora.LoraError("; ".join(problems))
        geometry = lora.AttentionGeometry(**base["geometry"])
        keys = lora.peft_keys(safetensors_keys(weights), geometry.layers, peft.targets)
    except (lora.LoraError, OSError, ValueError, KeyError) as exc:
        checks.add(Check.failed(ADAPTER_CHECK, str(exc)))
        return result
    name = file_stem(task or adapter_dir.parent.name)
    metadata = lora.adapter_metadata(base, peft, task=name, source_sha256=source_sha256)
    output_dir.mkdir(parents=True, exist_ok=True)
    staging = output_dir / f".{name}.staging.lora.tflite"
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
            checks.add(Check.failed(ADAPTER_CHECK, written.reason or "not written"))
            return result
        problems = lora.check_adapter_file(lora.read_adapter(staging), base)
        if problems:
            checks.add(Check.failed(ADAPTER_CHECK, "; ".join(problems[:5])))
            return result
        final = output_dir / f"{name}.{written.report['sha256'][:8]}.lora.tflite"
        staging.replace(final)
    except lora.LoraError as exc:
        checks.add(Check.failed(ADAPTER_CHECK, str(exc)))
        return result
    finally:
        # Whatever did not become the deliverable is not left beside it.
        _unlink_staging(staging)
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
    final.with_suffix(".json").write_text(json.dumps(result.record, indent=2), encoding="utf-8")
    checks.add(
        Check.passed(
            ADAPTER_CHECK,
            f"{final.name}: {len(keys)} tensors, rank {peft.rank} padded to {base['rank']}, "
            f"{written.report['bytes']} bytes",
        )
    )
    events.artifact(str(final), name=final.name, verified=False)
    return result


BUNDLE_CHECK = "adapter bundled with its verified decision"


def file_stem(task: object) -> str:
    """A task name as a file name: letters, digits, `.`, `_` and `-`, never a path."""
    import re

    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(task or "")).strip("._")[:64]
    return cleaned or "adapter"


DECISION_STATUSES = ("passed", "inconclusive")


def tensors_sha256(adapter_path: Path, adapter: lora.AdapterFile) -> str:
    """The digest `ADAPTER_SCRIPT` reports as `tensors_sha256`: names, shapes and bytes."""
    digest = hashlib.sha256()
    with Path(adapter_path).open("rb") as fh:
        for tensor in sorted(adapter.tensors.values(), key=lambda t: t.offset):
            fh.seek(tensor.offset)
            digest.update(tensor.name.encode() + b"\0" + json.dumps(list(tensor.shape)).encode())
            digest.update(fh.read(tensor.size))
    return digest.hexdigest()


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
    status = str(manifest.get("status"))
    measured = manifest.get("lora") if isinstance(manifest.get("lora"), dict) else None
    model: dict[str, Any] = manifest["model"] if isinstance(manifest.get("model"), dict) else {}
    section = ((manifest.get("decision") or {}).get("section") or {}).get("payload")
    problems = []
    if status not in {s.value for s in Status}:
        problems.append(
            f"the verify manifest's status is {manifest.get('status')!r}, not one verify writes"
        )
    elif status in DECISION_STATUSES and not (isinstance(section, dict) and section):
        problems.append(
            f"verify's status is {status} and its manifest carries no decision section: the "
            "copy would ship as verified without the decision verify measured"
        )
    if measured is None:
        problems.append("the verify manifest measured no LoRA file (`verify --lora-file`)")
    else:
        if hash_file(Path(lora_file)) != measured.get("sha256"):
            problems.append(f"{lora_file} is not the LoRA file verify measured")
        on_disk = hash_file(Path(base_artifact)).split(":", 1)[-1]
        if on_disk != str(model.get("sha256", "")).split(":", 1)[-1]:
            problems.append(f"{base_artifact} is not the base verify measured")
    if problems:
        checks.add(Check.failed(BUNDLE_CHECK, "; ".join(problems)))
        return result, status
    assert measured is not None
    adapter = lora.read_adapter(Path(lora_file))
    base = measured["base"]
    # The copy's metadata is rebuilt from `base`, so checking the copy alone
    # can never catch a file keyed to another lineage: check the measured file.
    if mismatched := lora.check_adapter_file(adapter, base):
        checks.add(Check.failed(BUNDLE_CHECK, "; ".join(mismatched[:5])))
        return result, status
    source = adapter.metadata or {}
    rank_trained, alpha, targets = (source.get(k) for k in ("rank_trained", "alpha", "targets"))
    if rank_trained is None or alpha is None or targets is None:
        absent = [k for k in ("rank_trained", "alpha", "targets") if source.get(k) is None]
        checks.add(
            Check.failed(
                BUNDLE_CHECK,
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
    with_decision = status in DECISION_STATUSES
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
    )
    text = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(text.encode("utf-8")) > lora.ADAPTER_METADATA_MAX:
        checks.add(
            Check.failed(
                BUNDLE_CHECK,
                f"the copy's metadata would be {len(text.encode('utf-8'))} bytes, over "
                f"{lora.ADAPTER_METADATA_MAX}",
            )
        )
        return result, status
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    staging = output_dir / f".{Path(lora_file).name}.staging"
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
            checks.add(Check.failed(BUNDLE_CHECK, written.reason or "not written"))
            return result, status
        before = tensors_sha256(Path(lora_file), adapter)
        copy = lora.read_adapter(staging)
        after = tensors_sha256(staging, copy)
        problems = lora.check_adapter_file(copy, base)
        if before != after:
            problems.append("the bundled copy's tensors are not the measured file's")
        if problems:
            checks.add(Check.failed(BUNDLE_CHECK, "; ".join(problems[:5])))
            return result, status
        # From the file's own metadata, which is data: never a path.
        task = file_stem(source.get("task"))
        final = output_dir / f"{task}.{written.report['sha256'][:8]}.lora.tflite"
        staging.replace(final)
    except lora.LoraError as exc:
        checks.add(Check.failed(BUNDLE_CHECK, str(exc)))
        return result, status
    finally:
        # A copy that failed its own read-back is not left beside the deliverables.
        _unlink_staging(staging)
    result.artifact, result.metadata = final, metadata
    result.record = {
        "artifact": str(final),
        "sha256": written.report["sha256"],
        "tensors_sha256": after,
        "measured_lora_file": str(lora_file),
        "base_artifact": str(base_artifact),
        "verify_status": status,
        "decision_written": with_decision,
        "metadata": metadata,
    }
    final.with_suffix(".json").write_text(json.dumps(result.record, indent=2), encoding="utf-8")
    checks.add(
        Check.passed(
            BUNDLE_CHECK,
            f"{final.name}: the measured tensors, "
            + (
                "with the decision and its calibration"
                if with_decision
                else f"without a decision (verify's status is {status})"
            ),
        )
    )
    events.artifact(str(final), name=final.name, verified=with_decision)
    return result, status
