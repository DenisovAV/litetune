"""Session-level LoRA for LiteRT-LM: the slot contract, the adapter file, and identity.

A base `.litertlm` exported with LoRA input slots (`lora_export`) is shared by
every task; each task ships one adapter file that LiteRT-LM v0.20.0 attaches per
session (`LoraRankConfig(lora_rank=R)` on the Engine, `LoraConfig(lora_path=...)`
per session or conversation). This module holds what both sides must agree on,
in plain Python, so the parent process can check it without a stage environment:

- **The slots.** The runtime recognises a LoRA input by name alone
  (`kLoRAInputNamePattern`, runtime/util/lora_util.cc at v0.20.0 and v0.21.0, L45-L49
  at v0.21.0):
  `lora_atten_{q,k,v,o}_{a,b}_prime_weight_<layer>`. Attention only. It copies
  each adapter tensor whose name matches an input after checking nothing but
  its byte size (`LoRA::Init`, runtime/components/lora.cc), and zero-fills, with
  a WARNING, every input the adapter has no tensor for. A transposed tensor, or
  an adapter missing half its layers, therefore runs -- as another model. So
  every shape is checked here, against the base's own slots.
- **The shapes.** `a_prime` is `(in, R)` and `b_prime` is `(R, out)`:
  `x @ a_prime @ b_prime` is PEFT's `scale * B(A(x))` with `a_prime = scale *
  A.T` and `b_prime = B.T`. q's output is every head's (`num_heads * head_dim`),
  twice that where q also writes an output gate (Qwen 3.5, `query_gate`), k's
  and v's every KV group's (`num_kv_heads * head_dim`). Attention slots sit on
  the layers that have q, k, v and o, under each layer's own index
  (`attention_layers`: Qwen 3.5's full-attention layers); MLP slots on every
  layer. litert-torch's own
  `LoRA._from_tensor_generator` sizes k and v as one group's `head_dim`, which is
  the same only when there is one group (Gemma 3 270M and 1B).
- **The rank.** One per base: the engine takes one text rank. An adapter of
  rank r <= R is zero-padded to R -- zero columns in `a_prime`, zero rows in
  `b_prime`, an exact identity. The 0.20.0 and 0.21.0 wheels' libraries carry error
  strings for an adapter whose `lora_rank` metadata differs from the engine's
  and for a rank that is not a multiple of 4 (strings in liblitert-lm 0.20.0 and 0.21.0;
  neither refusal has been observed here), so the file says R, not r.
- **The file.** A TFLite flatbuffer (identifier `TFL3`) with one subgraph of
  tensors named as the slots, each tensor's `Buffer` giving the `offset` and
  `size` of its float32 bytes, which follow the flatbuffer from a 64 KiB
  boundary; `metadata["lora_rank"]` holds R in its `buffer` field, as the
  runtime reads it (`FlatBufferLoraData::GetLoRARank`, runtime/util/lora_data.cc).
  The file ends on a 64 KiB boundary: the runtime maps each tensor's page-rounded
  range and refuses one that runs past the end of the file
  (`MemoryMappedFile::Create`, support/util/memory_mapped_file_posix.cc), and
  64 KiB is Windows' allocation granularity, the largest unit any platform uses.
  litetune's own description travels as `metadata["litetune.adapter"]`, UTF-8
  JSON held inline in its buffer's `data`; the runtime looks metadata up by name
  and never reads it.
- **Identity.** The base carries a `litetune.lora_base` section, the adapter
  its metadata, and the two match on `slots_digest` (the slots' names, shapes and
  dtype: every slot is filled, none zero-filled) and `lineage_id` (which
  checkpoint, revision and rank they were built for). Calibration is pinned
  further, to the exact quantised base it was verified on, by `weights_digest`.
  None of it needs the base hashed on a device: an app compares strings it reads
  from two headers.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

BASE_SECTION_NAME = "litetune.lora_base"
ADAPTER_METADATA_NAME = "litetune.adapter"
RANK_METADATA_NAME = "lora_rank"
BASE_FORMAT = "litetune.lora_base"
ADAPTER_FORMAT = "litetune.lora_adapter"
FORMAT_VERSION = 1

PROJECTIONS = ("q", "k", "v", "o")
PEFT_PROJECTIONS = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}
# LFM2's attention writes its output through `out_proj` (transformers 5.16.1,
# modeling_lfm2.py, Lfm2Attention), which the runtime's `o` slot carries on its
# base (`models.ModelRules.lora_attention_names`); its short-convolution layers
# have an `out_proj` too, which no slot carries, so an adapter on these names is
# scoped to `self_attn` (`ATTENTION_SCOPED_TARGETS_RE`).

# MLP slots. The runtime has no name for them: `kLoRAInputNamePattern` admits
# `lora_atten_{q,k,v,o}_{a,b}_prime_weight_<digits>` and nothing else, and
# `LoRA::Init` binds an input by that name and its byte size alone -- the layer
# number is never checked against the model's layers, and the one rule across
# inputs is a rank dimension they all share. So a base can carry the MLP's
# gate, up and down projections as `lora_atten_q_{a,b}_prime_weight_<offset +
# layer>`, offsets far past any layer count, and a stock LiteRT-LM v0.20.0
# binds them as it binds attention. Undocumented behaviour: the scheme is
# recorded in `litetune.lora_base` (`mlp_slots`), and a parity check is what
# says a given runtime still honours it.
MLP_PROJECTIONS = ("gate", "up", "down")
PEFT_MLP_PROJECTIONS = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
MLP_SLOT_OFFSETS = {"gate": 1000, "up": 2000, "down": 3000}
MLP_SLOT_PROJECTION = "q"
MLP_SLOT_SCHEME = {
    "name": "lora_atten_q_{a,b}_prime_weight_<offset + layer>",
    "offsets": MLP_SLOT_OFFSETS,
}
ALL_TARGETS = PROJECTIONS + MLP_PROJECTIONS
PEFT_NAMES = {**PEFT_PROJECTIONS, **PEFT_MLP_PROJECTIONS}
SLOT_DTYPE = "float32"

# The text part of `kLoRAInputNamePattern`; the GPU-artisan names beside it are
# another exporter's, which litetune does not produce.
SLOT_NAME_RE = re.compile(r"lora_atten_(q|k|v|o)_(a|b)_prime_weight_(\d+)")

ALIGNMENT = 64 * 1024
# The slot ranks a base may be exported with: multiples of 4, as an error string
# in the 0.20.0 and 0.21.0 libraries asks. Only rank 16 has been measured.
SLOT_RANKS = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
DEFAULT_SLOT_RANK = 16
# The JSON litetune writes into an adapter, of which a decision's payload is
# the largest part (CLINC150's has 151 options). The cap only keeps a malformed
# one from growing the header without bound.
ADAPTER_METADATA_MAX = 1024 * 1024
# How much of an adapter `read_adapter` reads: the metadata at its cap, plus
# sixteen 64 KiB blocks for the tables.
HEADER_READ_MAX = ADAPTER_METADATA_MAX + 16 * ALIGNMENT


# The record `tune --delivery adapter` writes into the adapter directory itself, so that the
# adapter carries what it was trained on wherever it is moved (`lora_export.adapter_record`).
# Not `litetune.json`, which marks a directory as a tuned checkpoint for every other command.
ADAPTER_RECORD = "litetune-adapter.json"


class LoraError(ValueError):
    """A base, adapter or request that cannot be used, with the reason."""


def align_up(n: int, to: int = ALIGNMENT) -> int:
    return -(-n // to) * to


def check_slot_rank(rank: int) -> int:
    if rank not in SLOT_RANKS:
        raise LoraError(
            f"a base's LoRA slot rank must be one of {list(SLOT_RANKS)} (multiples of 4, as "
            f"LiteRT-LM 0.21.0's library asks), got {rank}"
        )
    return rank


# ---------------------------------------------------------------------------
# The slots
# ---------------------------------------------------------------------------


# What a config's `layer_types` may say about a layer, and whether it carries
# self_attn.{q,k,v,o}_proj. Gemma 3 names its layers sliding_attention and
# full_attention, both attention; Qwen 3.5 interleaves linear_attention layers,
# a gated delta net projecting through in_proj_* and out_proj, which have none
# (transformers 5.16.1, modeling_qwen3_5.py, Qwen3_5DecoderLayer). LFM2 interleaves
# `conv` layers, a short convolution between in_proj and out_proj, which have none
# either (modeling_lfm2.py, Lfm2DecoderLayer builds `conv` where the layer type is
# not full_attention).
FULL_ATTENTION = "full_attention"
# Gemma 4's text decoder, whose full-attention layers have their own head size
# (`_gemma4_full_layers`); 512 is `Gemma4TextConfig`'s default for it.
GEMMA4_TEXT_MODEL_TYPES = frozenset({"gemma4_text"})
GEMMA4_GLOBAL_HEAD_DIM_DEFAULT = 512
ATTENTION_LAYER_TYPES = frozenset({FULL_ATTENTION, "sliding_attention"})
NO_ATTENTION_LAYER_TYPES = frozenset({"linear_attention", "conv"})
# Text-decoder model types whose q_proj writes the query and an output gate,
# 2 * num_attention_heads * head_dim wide. transformers 5.16.1's Qwen3_5Attention
# sizes it so unconditionally (modeling_qwen3_5.py, `num_attention_heads *
# self.head_dim * 2`) and reads no config key for it; Qwen3.5-0.8B's config also
# says `attn_output_gate: true`, which nothing here relies on. transformers 5.27.1's
# Qwen3_5MoeAttention, Qwen3.5-35B-A3B's (`qwen3_5_moe_text`), sizes it the same way
# (modeling_qwen3_5_moe.py).
QUERY_GATE_MODEL_TYPES = frozenset({"qwen3_5_text", "qwen3_5_moe_text"})


@dataclass(frozen=True)
class AttentionGeometry:
    """What the slot shapes depend on, read from a checkpoint's `config.json`."""

    layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    # The MLP's width: needed only for a base with MLP slots.
    intermediate_size: int | None = None
    # The layers that carry q, k, v and o, when not every layer does (Qwen 3.5's
    # full_attention layers); None for every layer.
    attention_layers: tuple[int, ...] | None = None
    # q_proj writes the query and an output gate together, twice the heads' width
    # (`QUERY_GATE_MODEL_TYPES`); o_proj still reads the heads' width.
    query_gate: bool = False
    # Gemma 4: its full_attention layers have their own head size, 512 on E2B
    # against 256 on its sliding layers (`_gemma4_full_layers` reads it the way
    # transformers 5.16.1 does). `full_layers` lists them; None when every layer
    # has `head_dim`.
    full_layers: tuple[int, ...] | None = None
    global_head_dim: int | None = None
    # Gemma 4: layers from this index on reuse the keys and values of an earlier
    # layer and have no k_proj or v_proj (`num_kv_shared_layers`; transformers
    # 5.16.1 Gemma4TextAttention, `is_kv_shared_layer`), so they carry q and o
    # slots only. None when every layer computes its own.
    kv_shared_from: int | None = None
    # Gemma 4: the KV-shared layers' MLP is twice as wide (`use_double_wide_mlp`;
    # transformers 5.16.1 widens it on those layers only), which one
    # `intermediate_size` cannot size, so MLP slots are refused.
    double_wide_mlp: bool = False

    def __post_init__(self) -> None:
        """Refuse what no config gives: a geometry also arrives from a base section's JSON."""
        for flag in ("query_gate", "double_wide_mlp"):
            if not isinstance(getattr(self, flag), bool):
                raise LoraError(f"{flag} is {getattr(self, flag)!r}, not true or false")
        if self.attention_layers is not None:
            layers = _layer_list("attention_layers", self.attention_layers, self.layers)
            # Every layer is said as None, so that one geometry has one form.
            object.__setattr__(
                self, "attention_layers", None if len(layers) == self.layers else layers
            )
        if self.global_head_dim is not None and not _positive(self.global_head_dim):
            raise LoraError(
                f"global_head_dim is {self.global_head_dim!r}, not a positive whole number"
            )
        if self.full_layers is not None:
            object.__setattr__(
                self, "full_layers", _layer_list("full_layers", self.full_layers, self.layers)
            )
            if self.global_head_dim is None:
                raise LoraError("full_layers are named without their global_head_dim")
        elif self.global_head_dim is not None:
            raise LoraError("global_head_dim is given without full_layers")
        start = self.kv_shared_from
        if start is not None and not (_positive(start) and start < self.layers):
            raise LoraError(
                f"kv_shared_from is {start!r}, not a layer index from 1 to below {self.layers}"
            )

    @classmethod
    def from_dict(cls, value: Any) -> AttentionGeometry:
        """From a base section's `geometry`, refusing a key this litetune does not know."""
        if not isinstance(value, Mapping):
            raise LoraError(f"the base's geometry is {value!r}, not a mapping")
        known = {f.name for f in fields(cls)}
        if unknown := sorted(set(value) - known):
            raise LoraError(
                f"the base's geometry has {unknown}, which this litetune does not know: the "
                "base was exported by a newer litetune"
            )
        try:
            return cls(**value)
        except TypeError as exc:
            raise LoraError(f"the base's geometry is incomplete: {exc}") from exc

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> AttentionGeometry:
        """From a text decoder's `config.json` (a multimodal one's `text_config`)."""
        nested = config.get("text_config")
        text: Mapping[str, Any] = nested if isinstance(nested, Mapping) else config
        try:
            hidden = int(text["hidden_size"])
            heads = int(text["num_attention_heads"])
            layers = int(text["num_hidden_layers"])
        except (KeyError, TypeError, ValueError) as exc:
            raise LoraError(
                f"config.json lacks the attention geometry LoRA slots need: {exc}"
            ) from exc
        kv = int(text.get("num_key_value_heads") or heads)
        head_dim = int(text.get("head_dim") or hidden // heads)
        inter = text.get("intermediate_size")
        if text.get("attention_k_eq_v"):
            # Full layers then project no v (transformers 5.16.1, `v_proj` None
            # where `attention_k_eq_v` and not sliding); no checkpoint with it
            # has been exported with slots here.
            raise LoraError(
                "config.json sets attention_k_eq_v: those layers have no v_proj, and LoRA "
                "slots have not been exported for such a model"
            )
        full, global_head_dim = (
            _gemma4_full_layers(text, layers, head_dim)
            if text.get("model_type") in GEMMA4_TEXT_MODEL_TYPES
            else (None, None)
        )
        shared = int(text.get("num_kv_shared_layers") or 0)
        if shared and shared >= layers:
            raise LoraError(
                f"config.json's num_kv_shared_layers is {shared} of {layers} layers: no layer "
                "would compute the keys and values the others share"
            )
        return cls(
            layers,
            hidden,
            heads,
            kv,
            head_dim,
            int(inter) if inter else None,
            _attention_layers(_layer_types(text, layers), layers),
            text.get("model_type") in QUERY_GATE_MODEL_TYPES,
            full_layers=full,
            global_head_dim=global_head_dim,
            kv_shared_from=layers - shared if shared else None,
            double_wide_mlp=bool(text.get("use_double_wide_mlp")) and shared > 0,
        )

    @property
    def attention_layer_indices(self) -> tuple[int, ...]:
        """The layers with q, k, v and o, every layer when `attention_layers` is None."""
        if self.attention_layers is None:
            return tuple(range(self.layers))
        return self.attention_layers

    @property
    def kv_layer_indices(self) -> tuple[int, ...]:
        """The attention layers that compute keys and values: all but the KV-shared ones."""
        if self.kv_shared_from is None:
            return self.attention_layer_indices
        return tuple(i for i in self.attention_layer_indices if i < self.kv_shared_from)

    def head_dim_of(self, layer: int) -> int:
        if self.full_layers is not None and layer in self.full_layers:
            return self.global_head_dim or self.head_dim
        return self.head_dim

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "layers": self.layers,
            "hidden_size": self.hidden_size,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
        }
        if self.intermediate_size is not None:
            out["intermediate_size"] = self.intermediate_size
        # Only when set, so a base exported before these fields existed reads
        # back as the same geometry.
        if self.attention_layers is not None:
            out["attention_layers"] = list(self.attention_layers)
        if self.query_gate:
            out["query_gate"] = True
        if self.full_layers is not None:
            out["full_layers"] = list(self.full_layers)
            out["global_head_dim"] = self.global_head_dim
        if self.kv_shared_from is not None:
            out["kv_shared_from"] = self.kv_shared_from
        if self.double_wide_mlp:
            out["double_wide_mlp"] = True
        return out


def _gemma4_full_layers(
    text: Mapping[str, Any], layers: int, head_dim: int
) -> tuple[tuple[int, ...] | None, int | None]:
    """Gemma 4's full-attention layers and their head size, as transformers 5.16.1 reads them.

    `Gemma4TextConfig.__post_init__` turns `global_head_dim` (default 512) into a
    `per_layer_config` entry `{"head_dim": ...}` for every full_attention layer,
    unless the config already has `per_layer_config`, which is what a config it
    saved holds (keys the layer index as a zero-padded string). A KV head override
    there applies only with `attention_k_eq_v`, refused in `from_config`; any other
    per-layer override is refused here.
    """
    per_layer = text.get("per_layer_config")
    if per_layer is None:
        types = text.get("layer_types")
        if not isinstance(types, Sequence) or isinstance(types, str):
            raise LoraError("config.json has no layer_types to say which layers are full attention")
        # transformers forces the last layer to full_attention whatever layer_types says
        # (`Gemma4TextConfig.__post_init__`, with a warning).
        full = tuple(i for i, t in enumerate(types) if t == FULL_ATTENTION or i == len(types) - 1)
        size = int(text.get("global_head_dim", GEMMA4_GLOBAL_HEAD_DIM_DEFAULT))
    else:
        if not isinstance(per_layer, Mapping):
            raise LoraError(f"config.json's per_layer_config is {per_layer!r}, not a mapping")
        sizes = set()
        found = []
        for key, value in per_layer.items():
            if not isinstance(value, Mapping) or set(value) != {"head_dim"}:
                raise LoraError(
                    f"config.json's per_layer_config overrides {value!r} for layer {key}; LoRA "
                    "slots have been exported only where it overrides the head size alone"
                )
            try:
                found.append(int(key))
                sizes.add(int(value["head_dim"]))
            except (TypeError, ValueError) as exc:
                raise LoraError(f"config.json's per_layer_config has {key!r}: {exc}") from exc
        if len(sizes) > 1:
            raise LoraError(
                f"config.json's per_layer_config gives {sorted(sizes)} as head sizes; one was "
                "expected for every full-attention layer"
            )
        full = tuple(sorted(found))
        size = sizes.pop() if sizes else head_dim
    if not full or size == head_dim:
        return None, None
    return full, size


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _layer_list(name: str, found: Any, layers: int) -> tuple[int, ...]:
    """`found` as an increasing, non-empty tuple of layer indices below `layers`, or a refusal."""
    if isinstance(found, str | bytes) or not isinstance(found, Sequence):
        raise LoraError(f"{name} is {found!r}, not a list of layer indices")
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in found):
        raise LoraError(f"{name} {list(found)} holds something not a layer index")
    out = tuple(found)
    if not out or list(out) != sorted(set(out)) or out[0] < 0 or out[-1] >= layers:
        raise LoraError(
            f"{name} {list(out)} is not a non-empty, increasing list of layers from 0 to "
            f"below {layers}"
        )
    return out


def _layer_types(text: Mapping[str, Any], layers: int) -> Any:
    """The config's `layer_types`, or, for an LFM2 config written without them, the list
    transformers 5.16.1 builds from `full_attn_idxs` (`Lfm2Config.__post_init__`:
    `full_attention` at those indices, `conv` elsewhere). LiquidAI/LFM2-700M's config.json at
    86f49fc has `full_attn_idxs` and no `layer_types`."""
    types = text.get("layer_types")
    indices = text.get("full_attn_idxs")
    if types is not None or indices is None or text.get("model_type") != "lfm2":
        return types
    if not isinstance(indices, Sequence) or isinstance(indices, str):
        raise LoraError(f"config.json's full_attn_idxs is {indices!r}, not a list")
    return [FULL_ATTENTION if i in indices else "conv" for i in range(layers)]


def _attention_layers(layer_types: Any, layers: int) -> tuple[int, ...] | None:
    """The layers with q, k, v and o, or None when every layer has them."""
    if layer_types is None:
        return None
    if not isinstance(layer_types, Sequence) or isinstance(layer_types, str):
        raise LoraError(f"config.json's layer_types is {layer_types!r}, not a list")
    if len(layer_types) != layers:
        raise LoraError(
            f"config.json's layer_types names {len(layer_types)} layers and "
            f"num_hidden_layers is {layers}"
        )
    unknown = sorted(
        {str(t) for t in layer_types} - ATTENTION_LAYER_TYPES - NO_ATTENTION_LAYER_TYPES
    )
    if unknown:
        raise LoraError(
            f"config.json's layer_types has {unknown}, a kind of layer LoRA slots have not "
            f"been read for (known: {sorted(ATTENTION_LAYER_TYPES | NO_ATTENTION_LAYER_TYPES)})"
        )
    found = tuple(i for i, t in enumerate(layer_types) if t in ATTENTION_LAYER_TYPES)
    if not found:
        raise LoraError("config.json's layer_types names no layer with attention")
    return None if len(found) == layers else found


def slot_name(projection: str, half: str, layer: int) -> str:
    return f"lora_atten_{projection}_{half}_prime_weight_{layer}"


def mlp_slot_name(projection: str, half: str, layer: int) -> str:
    return slot_name(MLP_SLOT_PROJECTION, half, MLP_SLOT_OFFSETS[projection] + layer)


def slot_target(name: str) -> tuple[str, str, int]:
    """`(projection, half, layer)` a slot name stands for, MLP slots included."""
    found = SLOT_NAME_RE.fullmatch(name)
    if found is None:
        raise LoraError(f"{name} is not a LoRA slot name")
    projection, half, index = found[1], found[2], int(found[3])
    for mlp, offset in sorted(MLP_SLOT_OFFSETS.items(), key=lambda kv: -kv[1]):
        if index >= offset and projection == MLP_SLOT_PROJECTION:
            return mlp, half, index - offset
    return projection, half, index


def slot_shapes(
    geometry: AttentionGeometry, rank: int, mlp: bool = False
) -> dict[str, tuple[int, int]]:
    """Every slot's `(rows, columns)`: attention on `attention_layer_indices`, layer by layer
    (q, k, v, o; a, b; k and v only on `kv_layer_indices`), each layer sized by its own head
    size (`head_dim_of`), then every layer's gate, up and down when `mlp`, under
    `MLP_SLOT_OFFSETS`."""
    shapes: dict[str, tuple[int, int]] = {}
    kv_layers = set(geometry.kv_layer_indices)
    for layer in geometry.attention_layer_indices:
        head_dim = geometry.head_dim_of(layer)
        heads_out = geometry.num_heads * head_dim
        kv_out = geometry.num_kv_heads * head_dim
        io = {
            "q": (geometry.hidden_size, heads_out * (2 if geometry.query_gate else 1)),
            "k": (geometry.hidden_size, kv_out),
            "v": (geometry.hidden_size, kv_out),
            "o": (heads_out, geometry.hidden_size),
        }
        for projection in PROJECTIONS:
            if projection in ("k", "v") and layer not in kv_layers:
                continue
            fan_in, fan_out = io[projection]
            shapes[slot_name(projection, "a", layer)] = (fan_in, rank)
            shapes[slot_name(projection, "b", layer)] = (rank, fan_out)
    if mlp:
        if not geometry.intermediate_size:
            raise LoraError("MLP slots need the model's intermediate_size")
        if geometry.double_wide_mlp:
            raise LoraError(
                "MLP slots are not exported for a double-wide MLP (use_double_wide_mlp): its "
                "KV-shared layers are twice as wide as intermediate_size, and no such base "
                "has been exported with them"
            )
        inter, hidden = geometry.intermediate_size, geometry.hidden_size
        mlp_io = {"gate": (hidden, inter), "up": (hidden, inter), "down": (inter, hidden)}
        for layer in range(geometry.layers):
            for projection in MLP_PROJECTIONS:
                fan_in, fan_out = mlp_io[projection]
                shapes[mlp_slot_name(projection, "a", layer)] = (fan_in, rank)
                shapes[mlp_slot_name(projection, "b", layer)] = (rank, fan_out)
    return shapes


def has_mlp_slots(base: Mapping[str, Any]) -> bool:
    return "gate" in (base.get("targets") or ())


def slots_digest(shapes: Mapping[str, Sequence[int]], dtype: str = SLOT_DTYPE) -> str:
    """sha256 of the slots' names, shapes and dtype, order-independent."""
    canonical = sorted([name, [int(d) for d in shape], dtype] for name, shape in shapes.items())
    return "sha256:" + hashlib.sha256(_canonical_json(canonical)).hexdigest()


def compare_slots(
    expected: Mapping[str, Sequence[int]], found: Mapping[str, Sequence[int]]
) -> list[str]:
    """What differs between two slot sets, as readable lines; empty when equal."""
    problems: list[str] = []
    missing = sorted(set(expected) - set(found))
    extra = sorted(set(found) - set(expected))
    if missing:
        problems.append(f"{len(missing)} slots missing, e.g. {missing[0]}")
    if extra:
        problems.append(f"{len(extra)} unexpected slots, e.g. {extra[0]}")
    for name in sorted(set(expected) & set(found)):
        if tuple(expected[name]) != tuple(found[name]):
            problems.append(f"{name} is {list(found[name])}, expected {list(expected[name])}")
    return problems


def lineage_id(
    base_model: str,
    revision: str | None,
    family: str | None,
    rank: int,
    layers: int,
    targets: Sequence[str] = PROJECTIONS,
) -> str:
    """Which checkpoint a base was exported from and for which slots.

    No exporter version: a toolchain bump that leaves the weights alone must not
    orphan every adapter trained for the base. What a toolchain or a recipe does
    change -- the bytes -- is `weights_digest`'s to pin.
    """
    payload: dict[str, Any] = {
        "base_model": base_model,
        "revision": revision,
        "family": family,
        "rank": rank,
        "layers": layers,
        "targets": list(targets),
        "scale": "alpha/r folded into a_prime",
    }
    if tuple(targets) != PROJECTIONS:
        payload["mlp_slots"] = MLP_SLOT_SCHEME
    return "sha256:" + hashlib.sha256(_canonical_json(payload)).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


# ---------------------------------------------------------------------------
# The PEFT adapter a run trained
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeftAdapter:
    """What an `adapter_config.json` says, once checked."""

    rank: int
    alpha: float
    scale: float
    base_model: str | None
    targets: tuple[str, ...] = PROJECTIONS


def check_adapter_config(
    config: Mapping[str, Any],
    slot_rank: int,
    slot_targets: Sequence[str] = PROJECTIONS,
    *,
    mlp_refused: str = "",
    attention_names: Sequence[str] = (),
) -> PeftAdapter:
    """The adapter's rank and scale, or a refusal naming every reason.

    Only plain LoRA converts, on exactly q, k, v and o, or on exactly the
    seven projections when the base has MLP slots. Each refusal is a
    configuration that would load, bind, and compute something else: DoRA
    rescales the merged weight's columns, rsLoRA's scale is `alpha/sqrt(r)`,
    `rank_pattern`/`alpha_pattern` give layers ranks and scales one number
    cannot carry, `modules_to_save` trains whole modules the base would keep.
    `mlp_refused`: why the base's family takes no MLP slots
    (`models.ModelRules.lora_mlp_refused`), empty where it does; it decides
    which way out a refused seven-projection adapter is told.
    `attention_names`: the family's own names for q, k, v and o
    (`models.ModelRules.lora_attention_names`), empty for the usual four; an
    adapter on any other family's names is refused.
    """
    reasons: list[str] = []
    if str(config.get("peft_type", "")).upper() != "LORA":
        reasons.append(f"peft_type is {config.get('peft_type')!r}, not LORA")
    for flag in ("use_dora", "use_rslora"):
        if config.get(flag):
            reasons.append(f"{flag} is set")
    for pattern in ("rank_pattern", "alpha_pattern"):
        if config.get(pattern):
            reasons.append(f"{pattern} is set ({sorted(config[pattern])[:3]})")
    if config.get("modules_to_save"):
        reasons.append(f"modules_to_save is {config['modules_to_save']}")
    if str(config.get("bias", "none")) != "none":
        reasons.append(f"bias is {config.get('bias')!r}, not 'none'")
    if config.get("layers_to_transform") or config.get("layers_pattern"):
        reasons.append("the adapter covers only some layers")
    targets = config.get("target_modules")
    if isinstance(targets, str) and (scoped := SCOPED_TARGETS_RE.fullmatch(targets)):
        # `tune` scopes a run on a multimodal checkpoint to one container
        # (`ModelRules.lora_container`) with exactly this regex; the names in it
        # are the projections trained, and the keys peft writes say which layers.
        targets = scoped["names"].split("|")
    elif isinstance(targets, str) and (attention := ATTENTION_SCOPED_TARGETS_RE.fullmatch(targets)):
        # `tune` scopes an adapter to `self_attn` where the attention's names are
        # another layer's too (LFM2's `out_proj`), with exactly this regex.
        targets = attention["names"].split("|")
    # Attention alone fits any base; attention and the MLP need a base with MLP slots.
    allowed = [set(attention_names) if attention_names else set(PEFT_PROJECTIONS.values())]
    if tuple(slot_targets) == ALL_TARGETS:
        allowed.append(set(PEFT_NAMES.values()))
    trained: tuple[str, ...] = PROJECTIONS
    if isinstance(targets, str) or not targets or set(targets) not in allowed:
        reason = (
            f"target_modules is {targets!r}, not exactly one of "
            f"{[sorted(a) for a in allowed]} (the base's slots: {list(slot_targets)})"
        )
        if not isinstance(targets, str) and targets and set(targets) == set(PEFT_NAMES.values()):
            # The seven projections, `tune --delivery adapter`'s default, on a
            # base with attention slots only: one exported with
            # `--lora-slot-targets attention` or before MLP slots were the
            # default, or one of a family whose base takes none (Gemma 4 E2B).
            if mlp_refused:
                reason += (
                    ": this adapter trained the seven projections, and this family's base takes "
                    "attention slots only; train the adapter with --adapter-targets attention"
                )
            else:
                reason += (
                    ": this adapter trained the seven projections and the base has attention "
                    "slots only. Export the base again with convert litertlm --lora-slots (MLP "
                    "slots are its default), or train the adapter with --adapter-targets attention"
                )
        reasons.append(reason)
    elif set(targets) == set(PEFT_NAMES.values()):
        trained = ALL_TARGETS
    try:
        rank = int(config["r"])
        alpha = float(config["lora_alpha"])
    except (KeyError, TypeError, ValueError):
        reasons.append("r or lora_alpha is missing")
        rank, alpha = 0, 0.0
    else:
        if rank > slot_rank:
            reasons.append(f"rank {rank} is above the base's slot rank {slot_rank}")
        if rank <= 0:
            # 0 included: it would otherwise reach `alpha / rank` below.
            reasons.append(f"rank {rank} is not positive")
    if reasons:
        raise LoraError("the adapter cannot be delivered at session level: " + "; ".join(reasons))
    return PeftAdapter(rank, alpha, alpha / rank, config.get("base_model_name_or_path"), trained)


# `tune`'s `target_modules` for a run scoped to a container (tune.py, where
# `lora_container` is set): `(?:.*\.)?<container>\..*\.(<name>|<name>...)`, the
# container a dotted path of identifiers.
SCOPED_TARGETS_RE = re.compile(
    r"\(\?:\.\*\\\.\)\?"
    r"[A-Za-z_][A-Za-z0-9_]*(?:\\\.[A-Za-z_][A-Za-z0-9_]*)*"
    r"\\\.\.\*\\\.\((?P<names>[a-z_]+(?:\|[a-z_]+)*)\)"
)


# `tune --delivery adapter`'s `target_modules` on a family whose attention
# projections share a name with another layer's (`models.ModelRules.
# lora_attention_names`): `(?:.*\.)?self_attn\.(<name>|<name>...)`.
ATTENTION_SCOPED_TARGETS_RE = re.compile(
    r"\(\?:\.\*\\\.\)\?self_attn\\\.\((?P<names>[a-z_]+(?:\|[a-z_]+)*)\)"
)


def attention_scoped_targets(names: Sequence[str]) -> str:
    """The `target_modules` regex that reaches `names` under `self_attn` and nowhere else."""
    return r"(?:.*\.)?self_attn\.({})".format("|".join(re.escape(n) for n in names))


# `out` is LFM2's o, under `self_attn` only.
PEFT_KEY_RE = re.compile(
    r"^(?P<prefix>.*?)\.(?P<layer>\d+)\."
    r"(?:(?:self_attn|mlp)\.(?P<proj>[qkvo]|gate|up|down)|self_attn\.(?P<out>out))"
    r"_proj\.lora_(?P<half>[AB])\.weight$"
)


def peft_keys(
    keys: Sequence[str],
    layers: int,
    targets: Sequence[str] = PROJECTIONS,
    attention_layers: Sequence[int] | None = None,
    kv_layers: Sequence[int] | None = None,
    o_name: str = "o_proj",
) -> dict[tuple[str, str, int], str]:
    """Each `(projection, half, layer)` to its safetensors key, or a refusal.

    The set must be exactly `targets` x {A, B} on the layers each projection has
    -- q and o on `attention_layers` (every layer when None), k and v on
    `kv_layers` (the attention layers when None), the MLP on every layer: a
    missing layer would be zero-filled by the runtime without complaint.
    """
    found: dict[tuple[str, str, int], str] = {}
    prefixes = set()
    strays = []
    for key in keys:
        match = PEFT_KEY_RE.match(key)
        if match is None:
            strays.append(key)
            continue
        name = match["out"] or match["proj"]
        if name in ("o", "out") and f"{name}_proj" != o_name:
            # The o slot is `o_name` on this family's base (`out_proj` on LFM2's):
            # the other name is a projection the base has no slot for.
            strays.append(key)
            continue
        prefixes.add(match["prefix"])
        proj = "o" if name == "out" else name
        found[(proj, match["half"].lower(), int(match["layer"]))] = key
    # Attention on the layers that have it (`AttentionGeometry.attention_layers`),
    # the MLP on every layer.
    attn = range(layers) if attention_layers is None else attention_layers
    # k and v only on the layers that compute keys and values (Gemma 4's KV-shared
    # layers have neither, `AttentionGeometry.kv_shared_from`).
    kv = attn if kv_layers is None else kv_layers

    def layers_of(p: str) -> Sequence[int]:
        if p in ("k", "v"):
            return kv
        return attn if p in PROJECTIONS else range(layers)

    expected = {(p, h, i) for p in targets for h in ("a", "b") for i in layers_of(p)}
    problems = []
    if strays:
        problems.append(f"{len(strays)} tensors that are not projection LoRA, e.g. {strays[0]}")
    if len(prefixes) > 1:
        problems.append(f"layers under more than one prefix: {sorted(prefixes)}")
    if missing := sorted(expected - set(found)):
        problems.append(f"{len(missing)} missing, e.g. {missing[0]}")
    extra = sorted(set(found) - expected)
    if outside := [k for k in extra if k[0] not in targets]:
        problems.append(
            f"{len(outside)} tensors of projections outside {list(targets)}, e.g. {outside[0]}"
        )
    if beyond := [k for k in extra if k[0] in targets and k[2] >= layers]:
        problems.append(f"{len(beyond)} beyond the base's {layers} layers, e.g. {beyond[0]}")
    if shared := [
        k
        for k in extra
        if k[0] in ("k", "v") and k[0] in targets and k[2] in attn and k[2] < layers
    ]:
        problems.append(
            f"{len(shared)} k or v tensors on layers that share an earlier layer's keys and "
            f"values (the base computes them on {list(kv)}), e.g. {shared[0]}"
        )
    if no_attention := [k for k in extra if k[0] in targets and k[2] < layers and k not in shared]:
        problems.append(
            f"{len(no_attention)} on layers without attention (the base's attention layers: "
            f"{list(attn)}), e.g. {no_attention[0]}"
        )
    if problems:
        raise LoraError("the adapter's tensors do not match the base: " + "; ".join(problems))
    return found


# ---------------------------------------------------------------------------
# What the base and the adapter say about themselves
# ---------------------------------------------------------------------------


def base_payload(
    *,
    base_model: str,
    revision: str | None,
    family: str | None,
    recipe: str,
    rank: int,
    geometry: AttentionGeometry,
    weights_digest: str,
    exporter: Mapping[str, str],
    mlp: bool = False,
) -> dict[str, Any]:
    """The `litetune.lora_base` section's JSON."""
    shapes = slot_shapes(geometry, rank, mlp)
    targets = ALL_TARGETS if mlp else PROJECTIONS
    return {
        "format": BASE_FORMAT,
        "version": FORMAT_VERSION,
        "base_model": base_model,
        "base_model_revision": revision,
        "family": family,
        "recipe": recipe,
        "rank": rank,
        "targets": list(targets),
        "mlp_slots": MLP_SLOT_SCHEME if mlp else None,
        "geometry": geometry.as_dict(),
        "slot_dtype": SLOT_DTYPE,
        "slots_digest": slots_digest(shapes),
        "lineage_id": lineage_id(base_model, revision, family, rank, geometry.layers, targets),
        "weights_digest": weights_digest,
        "exporter": dict(exporter),
    }


def adapter_metadata(
    base: Mapping[str, Any],
    adapter: PeftAdapter,
    *,
    task: str | None = None,
    decision: Mapping[str, Any] | None = None,
    verified_against: Mapping[str, Any] | None = None,
    source_sha256: str | None = None,
    generation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The adapter's `litetune.adapter` JSON, keyed to the base it was built for.

    `generation` is set by `bundle` for a generative task instead of `decision`:
    how verify sent the prompts (the prompt mode, the tool declarations' digest),
    which an app must reproduce to get what was measured, and the scorer verify
    judged the answers with.

    `source_sha256` is the digest of the PEFT `adapter_model.safetensors` the
    file was written from (`storage.hash_file`'s format); `verify` compares it
    with the adapter its reference merged (`adapter_sha256` in the tune run's
    `litetune.json`).
    """
    return {
        "format": ADAPTER_FORMAT,
        "version": FORMAT_VERSION,
        "base_model": base.get("base_model"),
        "base_model_revision": base.get("base_model_revision"),
        "family": base.get("family"),
        "slots_digest": base["slots_digest"],
        "lineage_id": base["lineage_id"],
        "rank_slots": base["rank"],
        "rank_trained": adapter.rank,
        "alpha": adapter.alpha,
        "scale_folded": True,
        # What the adapter trained; on a base with MLP slots an attention-only
        # adapter fills the MLP's with zeros.
        "targets": list(adapter.targets),
        "dtype": SLOT_DTYPE,
        "source_sha256": source_sha256,
        "task": task,
        # Set by `bundle` from a verify manifest: the exact base the adapter's
        # calibration was measured on, and what the measurement said.
        "verified_against": dict(verified_against) if verified_against else None,
        "decision": dict(decision) if decision else None,
        **({"generation": dict(generation)} if generation else {}),
    }


def match(base: Mapping[str, Any], adapter: Mapping[str, Any]) -> list[str]:
    """Why this adapter cannot be attached to this base; empty when it can."""
    problems = []
    if base.get("format") != BASE_FORMAT:
        problems.append(f"the base's section is {base.get('format')!r}, not {BASE_FORMAT}")
    if adapter.get("format") != ADAPTER_FORMAT:
        problems.append(
            f"the adapter's metadata is {adapter.get('format')!r}, not {ADAPTER_FORMAT}"
        )
    # A field absent on either side is a problem of its own: two missing values
    # are not an agreement.
    for base_key, adapter_key in (
        ("slots_digest", "slots_digest"),
        ("lineage_id", "lineage_id"),
        ("rank", "rank_slots"),
    ):
        mine, theirs = base.get(base_key), adapter.get(adapter_key)
        if mine is None or theirs is None:
            absent = [
                side for side, v in (("the base", mine), ("the adapter", theirs)) if v is None
            ]
            problems.append(f"{base_key} is missing from {' and '.join(absent)}")
        elif mine != theirs:
            problems.append(f"{base_key}: base {mine}, adapter {theirs}")
    verified = adapter.get("verified_against") or {}
    if verified.get("weights_digest") and verified["weights_digest"] != base.get("weights_digest"):
        problems.append(
            "the adapter was verified on another build of this base (weights_digest "
            f"{verified['weights_digest']}, this base {base.get('weights_digest')}): its "
            "calibration was not measured here"
        )
    return problems


# ---------------------------------------------------------------------------
# Reading an adapter file, without flatbuffers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdapterTensor:
    name: str
    shape: tuple[int, ...]
    offset: int
    size: int


@dataclass(frozen=True)
class AdapterFile:
    """What a LoraData flatbuffer holds, read with `struct` alone."""

    tensors: dict[str, AdapterTensor]
    rank: int | None
    metadata: dict[str, Any] | None
    size: int

    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {name: t.shape for name, t in self.tensors.items()}


class _Table:
    """One flatbuffer table: field `i` is vtable slot `4 + 2 * i`."""

    def __init__(self, buf: bytes, pos: int) -> None:
        self.buf = buf
        self.pos = pos
        vtable = pos - struct.unpack_from("<i", buf, pos)[0]
        self.vtable = vtable
        self.vsize = struct.unpack_from("<H", buf, vtable)[0]

    def _field(self, index: int) -> int | None:
        slot = 4 + 2 * index
        if slot >= self.vsize:
            return None
        rel = struct.unpack_from("<H", self.buf, self.vtable + slot)[0]
        return self.pos + rel if rel else None

    def scalar(self, index: int, fmt: str, default: int = 0) -> int:
        at = self._field(index)
        return default if at is None else struct.unpack_from("<" + fmt, self.buf, at)[0]

    def _indirect(self, at: int) -> int:
        return at + struct.unpack_from("<I", self.buf, at)[0]

    def table(self, index: int) -> _Table | None:
        at = self._field(index)
        return None if at is None else _Table(self.buf, self._indirect(at))

    def string(self, index: int) -> str | None:
        raw = self.bytes_(index)
        return None if raw is None else raw.decode("utf-8")

    def bytes_(self, index: int) -> bytes | None:
        at = self._field(index)
        if at is None:
            return None
        start = self._indirect(at)
        length = struct.unpack_from("<I", self.buf, start)[0]
        if start + 4 + length > len(self.buf):
            # A slice would quietly come back short instead.
            raise IndexError(f"a {length}-byte field at {start} runs past the bytes read")
        return bytes(self.buf[start + 4 : start + 4 + length])

    def vector(self, index: int) -> tuple[int, int]:
        """(start of the elements, count); (0, 0) when absent."""
        at = self._field(index)
        if at is None:
            return 0, 0
        start = self._indirect(at)
        return start + 4, struct.unpack_from("<I", self.buf, start)[0]

    def tables(self, index: int) -> list[_Table]:
        start, count = self.vector(index)
        return [_Table(self.buf, self._indirect(start + 4 * i)) for i in range(count)]

    def ints(self, index: int) -> list[int]:
        start, count = self.vector(index)
        return list(struct.unpack_from(f"<{count}i", self.buf, start)) if count else []


# TFLite schema field indices (tensorflow/compiler/mlir/lite/schema/schema.fbs).
_MODEL_SUBGRAPHS, _MODEL_BUFFERS, _MODEL_METADATA = 2, 4, 6
_SUBGRAPH_TENSORS = 0
_TENSOR_SHAPE, _TENSOR_TYPE, _TENSOR_BUFFER, _TENSOR_NAME = 0, 1, 2, 3
_BUFFER_DATA, _BUFFER_OFFSET, _BUFFER_SIZE = 0, 1, 2
_METADATA_NAME, _METADATA_BUFFER = 0, 1
_TENSOR_TYPE_FLOAT32 = 0


def tensors_sha256(adapter_path: Path, adapter: AdapterFile) -> str:
    """The digest `lora_adapter.ADAPTER_SCRIPT` reports as `tensors_sha256`: each tensor's
    name, shape and bytes, in the order of their offsets."""
    digest = hashlib.sha256()
    with Path(adapter_path).open("rb") as fh:
        for tensor in sorted(adapter.tensors.values(), key=lambda t: t.offset):
            fh.seek(tensor.offset)
            digest.update(tensor.name.encode() + b"\0" + json.dumps(list(tensor.shape)).encode())
            digest.update(fh.read(tensor.size))
    return digest.hexdigest()


def read_adapter(path: Path, header_bytes: int | None = None) -> AdapterFile:
    """The tensors, rank and litetune metadata of an adapter file.

    Reads only the flatbuffer, which a well-formed adapter keeps in its first
    64 KiB block or blocks, up to `HEADER_READ_MAX`; the tensor bytes after it
    are not read.
    """
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as fh:
        head = fh.read(8)
        if len(head) < 8 or head[4:8] != b"TFL3":
            raise LoraError(f"{path} is not a TFLite flatbuffer (no TFL3 identifier)")
        fh.seek(0)
        buf = fh.read(header_bytes or min(size, HEADER_READ_MAX))
    try:
        model = _Table(buf, struct.unpack_from("<I", buf, 0)[0])
        buffers = model.tables(_MODEL_BUFFERS)
        subgraphs = model.tables(_MODEL_SUBGRAPHS)
        if len(subgraphs) != 1:
            raise LoraError(f"{path}: {len(subgraphs)} subgraphs, a LoRA file has one")
        tensors: dict[str, AdapterTensor] = {}
        for tensor in subgraphs[0].tables(_SUBGRAPH_TENSORS):
            name = tensor.string(_TENSOR_NAME) or ""
            if tensor.scalar(_TENSOR_TYPE, "b") != _TENSOR_TYPE_FLOAT32:
                raise LoraError(f"{path}: tensor {name} is not float32")
            index = tensor.scalar(_TENSOR_BUFFER, "I")
            if not 0 < index < len(buffers):
                raise LoraError(f"{path}: tensor {name} names buffer {index}, out of range")
            buffer = buffers[index]
            tensors[name] = AdapterTensor(
                name,
                tuple(tensor.ints(_TENSOR_SHAPE)),
                buffer.scalar(_BUFFER_OFFSET, "Q"),
                buffer.scalar(_BUFFER_SIZE, "Q"),
            )
        rank = None
        metadata = None
        for entry in model.tables(_MODEL_METADATA):
            entry_name = entry.string(_METADATA_NAME)
            value = entry.scalar(_METADATA_BUFFER, "I")
            if entry_name == RANK_METADATA_NAME:
                # The runtime's convention: the rank itself, not a buffer index.
                rank = value
            elif entry_name == ADAPTER_METADATA_NAME:
                if not 0 < value < len(buffers):
                    raise LoraError(f"{path}: {ADAPTER_METADATA_NAME} names buffer {value}")
                raw = buffers[value].bytes_(_BUFFER_DATA) or b""
                metadata = json.loads(raw.decode("utf-8"))
    except (struct.error, IndexError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LoraError(f"{path}: not a readable LoRA flatbuffer ({exc})") from exc
    for placed in tensors.values():
        if placed.offset + placed.size > size:
            raise LoraError(f"{path}: tensor {placed.name} runs past the end of the file")
        expected = 4 * _product(placed.shape)
        if placed.size != expected:
            raise LoraError(
                f"{path}: tensor {placed.name} holds {placed.size} bytes, its shape "
                f"{list(placed.shape)} needs {expected}"
            )
    return AdapterFile(tensors, rank, metadata, size)


def _product(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def check_adapter_file(adapter: AdapterFile, base: Mapping[str, Any]) -> list[str]:
    """Everything that would make the runtime attach this file as another model."""
    problems = []
    if adapter.size % ALIGNMENT:
        problems.append(
            f"the file is {adapter.size} bytes, not a multiple of {ALIGNMENT}: the runtime maps "
            "page-rounded ranges and refuses one past the end of the file"
        )
    if adapter.rank != base.get("rank"):
        problems.append(
            f"lora_rank is {adapter.rank}, the base's slots are rank {base.get('rank')}"
        )
    geometry = AttentionGeometry.from_dict(base["geometry"])
    mlp = has_mlp_slots(base)
    slot_problems = compare_slots(slot_shapes(geometry, int(base["rank"]), mlp), adapter.shapes())
    if slot_problems:
        # A file holds every slot of the base it was written for. When its slots
        # are exactly those of this base's other kind -- same layers, same rank,
        # MLP slots or none -- that is the base it was written for: since MLP
        # slots became convert's default, a file for an earlier attention-only
        # base meets a re-exported one. First, so a cut list keeps it.
        try:
            other = slot_shapes(geometry, int(base["rank"]), not mlp)
        except LoraError:
            other = None
        if other is not None and not compare_slots(other, adapter.shapes()):
            problems.append(
                (
                    "this file was written for a base with attention slots only and this base "
                    "has MLP slots too: write the adapter again for this base with convert "
                    "litertlm --for-base"
                )
                if mlp
                else (
                    "this file was written for a base with MLP slots and this base has attention "
                    "slots only, and its adapter trained the seven projections, which such a "
                    "base cannot take: export the base again with convert litertlm --lora-slots "
                    "(MLP slots are its default), or train with --adapter-targets attention"
                )
                if "gate" in ((adapter.metadata or {}).get("targets") or ())
                else (
                    "this file was written for a base with MLP slots and this base has attention "
                    "slots only: write the adapter again for this base with convert litertlm "
                    "--for-base"
                )
            )
    problems += slot_problems
    if adapter.metadata is None:
        problems.append(f"the file carries no {ADAPTER_METADATA_NAME} metadata")
    else:
        problems += match(base, adapter.metadata)
    return problems
