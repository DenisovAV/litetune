"""The embedding models litetune tunes, converts and verifies, and what each one is.

A model is one `EmbeddingFamily`: the checkpoint at its pinned revision, what its own files say it
is (config.json's `model_type`, sentence-transformers' modules.json and 1_Pooling/config.json),
and which convert path writes its files. Two paths exist:

- `GRAFT`, EmbeddingGemma 2: `convert litertlm` writes the fine-tune into Google's own
  `.litertlm` (`embedding_convert`, `embedding_export`); `convert onnx` is refused.
- `EXPORT`, a sentence encoder with no published file to graft into (bge-small-en-v1.5): its
  graphs are exported from the checkpoint, to a LiteRT-LM generic embedding bundle
  (`embedding_litert`) and to an ONNX graph ending in `sentence_embedding` (`embedding_onnx`), in
  fp32, fp16, int8 and int4.

The decider's prefix is the application's, not the model's: flutter_edge_ai's
`EmbeddingModel.createDecider` embeds every input behind `TaskType.sentenceSimilarity`
(`flutter_edge_ai/lib/src/decision/embedding_decider.dart:44`), whose prefix is
`task: sentence similarity | query: ` (`lib/src/embedding/task_type.dart:47`) whatever model
it runs, so every family trains, converts and is verified behind it.

Nothing here imports another litetune module, so every embedding module can import it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

# flutter_edge_ai's `TaskType.sentenceSimilarity.prefix` (module docstring).
DECIDER_PREFIX: Final = "task: sentence similarity | query: "

# How far a vector's L2 norm may be from 1 where a family's own modules end in Normalize: every
# file's raw output, before anything normalises it again, is held to it (`embedding_encoder`'s
# parity, `embedding_verify`'s ONNX runner). float32 rounding of a 384-wide normalisation is
# near 1e-7; float16 arithmetic, which a GPU may run, rounds at 2**-11 (about 4.9e-4); 1e-3 is
# above both. A graph without the normalisation is caught unless its vectors happen to come out
# within 1e-3 of unit length.
UNIT_NORM_TOLERANCE: Final = 1e-3
GRAFT: Final = "graft"
EXPORT: Final = "export"
ConvertPath = Literal["graft", "export"]
Pooling = Literal["mean", "cls"]


@dataclass(frozen=True)
class EmbeddingFamily:
    """One embedding model at its pinned revision, as its own files describe it."""

    model: str
    revision: str
    # config.json's `model_type` at `revision`; the training script refuses another.
    model_type: str
    # The sentence-transformers prompt whose text is `DECIDER_PREFIX`, which the recipe trains
    # with and the scripts hold the checkpoint to; "" for a model with no such prompt, whose
    # texts are given the prefix as text.
    prompt_name: str
    # The width of the sentence embedding (1_Pooling/config.json `word_embedding_dimension`).
    embedding_dim: int
    # 1_Pooling/config.json's mode, and whether modules.json ends in a Normalize module.
    pooling: Pooling
    normalize: bool
    convert: ConvertPath
    # What the model takes (config.json: a `vision_config` is pictures, an `audio_config` audio).
    modalities: tuple[str, ...]
    # The longest input the model's own position table takes (config.json
    # `max_position_embeddings`); `None` for a model whose files litetune does not export.
    max_input_tokens: int | None = None
    # The sha256 of `model.safetensors` at `revision` (the Hub's LFS oid); `None` where no path
    # reads the base weights' file.
    model_sha256: str | None = None
    # The tokenizer's own special tokens around a text (tokenizer.json's post_processor), which
    # LiteRT-LM's HF tokenizer does not add (`support/tokenizer/huggingface_tokenizer.cc:73`,
    # `add_special_tokens=0`) and the bundle's EmbeddingMetadata declares instead.
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    license: str = ""
    # The torch device the text recipe was measured on (MEASUREMENTS.md, the family's section):
    # `tune` says so when a run trains on another.
    recipe_device: str = "cpu"

    @property
    def exported(self) -> bool:
        """Whether convert exports this model's graphs (rather than grafting into Google's)."""
        return self.convert == EXPORT

    @property
    def short(self) -> str:
        return self.model.rsplit("/", 1)[-1]


EMBEDDING_GEMMA_2: Final = EmbeddingFamily(
    model="google/embeddinggemma-2",
    revision="914f7f89142e33e77833254d9c9b90c3cef7303b",
    model_type="embedding_gemma2",
    prompt_name="SentenceSimilarity",
    embedding_dim=768,
    pooling="mean",
    normalize=True,
    convert=GRAFT,
    modalities=("text", "image"),
)

# BAAI/bge-small-en-v1.5 at 5c38ec7c (MIT): config.json `model_type` "bert", hidden 384,
# 12 layers, `max_position_embeddings` 512, `pad_token_id` 0; modules.json Transformer, Pooling,
# Normalize; 1_Pooling/config.json `pooling_mode_cls_token` true, dimension 384; no
# `vision_config` or `audio_config`; tokenizer.json's post_processor puts [CLS] (101) before a
# text and [SEP] (102) after it; no sentence-transformers prompts
# (config_sentence_transformers.json). model.safetensors 133,466,304 bytes.
BGE_SMALL_EN_V15: Final = EmbeddingFamily(
    model="BAAI/bge-small-en-v1.5",
    revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    model_type="bert",
    prompt_name="",
    embedding_dim=384,
    pooling="cls",
    normalize=True,
    convert=EXPORT,
    modalities=("text",),
    max_input_tokens=512,
    model_sha256="3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
    bos_token_id=101,
    eos_token_id=102,
    pad_token_id=0,
    license="MIT",
    recipe_device="mps",
)

# The `convert` flags an exported family's convert (`embedding_encoder`) does not read, by the
# argparse name and the flag: each is refused by name rather than ignored.
ENCODER_EXPORT_UNREAD_FLAGS: Final[tuple[tuple[str, str], ...]] = (
    ("calibration_data", "--calibration-data"),
    ("cache_length", "--cache-length"),
    ("flag", "--flag"),
    ("externalize_embedder", "--externalize-embedder"),
    ("train_metrics", "--train-metrics"),
    ("base_model", "--base-model"),
    ("weights", "--weights"),
    ("npu", "--npu"),
    ("base_litertlm", "--base-litertlm"),
    ("base_litertlm_440m", "--base-litertlm-440m"),
)

FAMILIES: Final[tuple[EmbeddingFamily, ...]] = (EMBEDDING_GEMMA_2, BGE_SMALL_EN_V15)
MODEL_IDS: Final[tuple[str, ...]] = tuple(family.model for family in FAMILIES)


def family_of(model: str | None) -> EmbeddingFamily | None:
    """The family `model` names exactly, or `None`: no prefix, case or revision matching."""
    for family in FAMILIES:
        if family.model == model:
            return family
    return None


def is_embedding_model(model: str | None) -> bool:
    """Whether `model` is one of the embedding models litetune tunes: the exact id."""
    return family_of(model) is not None


def named(families: tuple[EmbeddingFamily, ...] = FAMILIES) -> str:
    """The model ids, for a message: "a, b"."""
    return ", ".join(family.model for family in families)
