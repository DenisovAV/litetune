"""`tune` for google/embeddinggemma-2: a decision's rows, as an embedding model.

`litetune tune --model google/embeddinggemma-2 --decision <decision.json>` lands
here instead of `tune.run_tune` (`cli._tune`). The model is fine-tuned so that
flutter_edge_ai's `EmbeddingModel.createDecider`, which embeds every input with
`DECIDER_PREFIX` (`flutter_edge_ai/lib/src/decision/embedding_decider.dart:41`,
`deciderTaskType`), separates the decision's options better. Nothing but the
SentenceTransformer is kept: `convert` grafts its text tower into Google's
`.litertlm` (`embedding_convert`).

**The recipe is the measured one** (`RECIPE`), and a run without a flag is exactly it.
`tune`'s `--learning-rate`, `--epochs`, `--batch-size`, `--seed` and (text only)
`--max-seq-length` set those values of it (`EmbeddingTuneRequest.overrides`), and the
values a run used are recorded beside the checkpoint. It is
the one measured (MEASUREMENTS.md, "EmbeddingGemma 2: many labels"), which is
the graft measurement's (MEASUREMENTS.md, "EmbeddingGemma 2: the graft"): the whole model trained
with a Linear(768,256)-GELU-Linear(256,K) head on the sentence embedding,
cross-entropy + Brier, AdamW at 2e-5 (head 1e-3) with no weight decay, batch 8,
2 epochs, 10% linear warmup then linear decay, seed 0, at most 128 tokens,
float32, every text prefixed with the sentence-transformers prompt
`SentenceSimilarity`. The head is discarded. The rest of it is not a parameter:
it is the recipe that was measured, and s2's soft-margin triplet loss
collapsed (the design, "Training recipe"). float32 on
every device: float16 is documented to give NaN embeddings (Google's model card
and Unsloth, as the design cites them), and bfloat16 was not measured.

**Data.** `prepare`'s decision split: each row's prompt is the state rendered
with the decision (`Decision.render`), and its completion is the option id. The
state is cut back out and is the text embedded; the id is the label. Option
descriptions are not trained on.

**What is recorded.** `litetune.json` beside the checkpoint, with
`"direction": "embedding"` (`EmbeddingRecord`), which `convert` and `verify`
dispatch on. The head's accuracy on the held-out split is in it, and is not a
measurement of the decider the application builds: that fits centroids on the
embeddings, without the head.

**Images.** A split whose rows name images (`prepare` writes them with each
picture copied into the split and its sha256 in the row) takes the image
recipe instead (`IMAGE_RECIPE`), which litetune has measured on one dataset
(`IMAGE_RECIPE_UNMEASURED` says what is and is not known): the model
with its vision tower and no audio tower, the vision tower, `embed_vision`
and the token embeddings frozen, each picture's input computed once at a
budget of at most `--vision-tokens` soft tokens and cached in the output
directory, and a Linear(768, K) head -- weights and bias, not a cosine head --
on the L2-normalised mean pool, its logits times 20. A question with a
`mirror` (`Decision.mirror`, written by prepare into decision.json) adds a
flipped copy of every training picture, its pairs' labels exchanged on the
copies. The full HF checkpoint is saved, as one `model.safetensors` convert
grafts from, with the processor; the record says `modality: "image"` with the
vision-token budget, the soft tokens each picture took, the mirror, and the
sha256 of each processor file saved, which `verify` holds the reference to.

**Several image decisions.** `--tasks tasks.json` names several image splits,
each with its own `decision.json` and so its own mirror (`_check_tasks`, each task
checked as a single-question run would be). One fine-tune of the text tower
trains one head per task on the shared pool, each with its own class weights,
all tasks' items shuffled together (`_MULTITASK_IMAGE_MAIN`). The record lists
the tasks under `tasks` (`EmbeddingTaskRecord`), and `verify` picks one by the
`decision.json` beside the held-out split it is given.

The training runs in `envs.EMBED_TRAIN` as a generated script; this process
imports neither torch nor sentence-transformers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Protocol

from litetune import devices, envs, jsonfile, models, owned
from litetune._version import __version__
from litetune.checks import Check, CheckSet, Outcome, guard
from litetune.decisions import (
    Decision,
    DecisionError,
    decision_from,
    read_questions,
    rendered_state_problem,
)
from litetune.embedding_convert import BASE_MODEL, BASE_REVISION
from litetune.embedding_models import (
    BGE_SMALL_EN_V15,
    EMBEDDING_GEMMA_2,
    EmbeddingFamily,
    family_of,
    named,
)
from litetune.embedding_models import DECIDER_PREFIX as MODELS_DECIDER_PREFIX
from litetune.embedding_models import is_embedding_model as is_embedding_model
from litetune.embedding_tokenizer import TokenizerFileError, write_uncut
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.owned import OWNED, output_root
from litetune.picture_orientation import UPRIGHT_SOURCE
from litetune.prepare import (
    PrepareError,
    Row,
    is_image_row,
    read_objects,
    read_rows,
    refuse_image_and_prompt,
    rows_are_images,
)
from litetune.progress import (
    PROGRESS_FILE_NAME,
    PROGRESS_SCRIPT_SOURCE,
    ProgressWatcher,
    fresh_progress_file,
)
from litetune.storage import hash_file
from litetune.tune import (
    _GPU_FAILURE_RE,
    DEFAULT_TIMEOUT_S,
    DEVICE_CHECK,
    ENV_CHECK,
    TRAINING_CHECK,
    _mps_advice,
    _tail,
)

logger = logging.getLogger(__name__)

EMBEDDING_TUNE_SCHEMA = "litetune.tune-embedding/1"
DIRECTION = "embedding"

# The model this path was first built for, at the revision the recipe and `convert`'s
# mapping were established on; `embedding_models.FAMILIES` lists every model it trains.
EMBEDDING_MODEL = BASE_MODEL
EMBEDDING_REVISION = BASE_REVISION
# `model_type` in google/embeddinggemma-2's config.json at that revision.
EMBEDDING_MODEL_TYPE = "embedding_gemma2"
# The sentence-transformers prompt the recipe trains with, and its text, which
# is flutter_edge_ai's `deciderTaskType` (embedding_decider.dart:41). The
# script refuses a checkpoint whose prompt of that name is another text.
PROMPT_NAME = "SentenceSimilarity"
DECIDER_PREFIX = MODELS_DECIDER_PREFIX

# What an embedding checkpoint was tuned on: `EmbeddingRecord.modality`. A record
# without the field was written before image tuning existed and is a text one.
MODALITIES: tuple[str, ...] = ("text", "image")
DEFAULT_MODALITY = "text"
# An image checkpoint trains on the processor's own image input, with no task
# prompt in front of it.
IMAGE_PREFIX = ""
# `EmbeddingRecord.vision_tokens`: the processor's `max_soft_tokens`, the most soft
# tokens an image becomes at the checkpoint's tuning, which the app gives the
# runtime as its vision tokens per image. A budget, not a count: the processor
# keeps the aspect ratio, so an image may take fewer. The two values
# `--vision-tokens` admits.
VISION_TOKENS: tuple[int, ...] = (70, 140)

# How the device note names a family's `recipe_device`.
DEVICE_NAMES: dict[str, str] = {"cpu": "the CPU", "mps": "MPS", "cuda": "CUDA"}
# The devices the unpublished game-frame runs the image recipe comes from trained
# on. litetune's one measurement of it (MEASUREMENTS.md, "EmbeddingGemma 2 on
# images: beans") trained on CUDA.
IMAGE_RECIPE_DEVICES: tuple[str, ...] = ("mps", "cuda")

MODEL_CHECK = "embedding model"
DATA_CHECK = "decision rows"

# The script's exit code for a model it refused after reading its config.
REFUSED_EXIT = 3

NOT_VERIFIED = (
    "training completed and nothing about the decider has been measured. The head's held-out "
    "accuracy is the discarded head's, not the centroid decider's the application builds from "
    "the embeddings; `litetune verify` measures that"
)
# Refused, not trained as one more label: the recipe and the decider were
# measured on decisions without one, and flutter_edge_ai's embedding decider
# abstains by a threshold on the similarity, not by an option.
NONE_OPTION_REFUSED = (
    "the decision has a none_option ({none!r}). The text recipe was measured on decisions "
    "without one, the image recipe follows the same rule, and flutter_edge_ai's embedding "
    "decider abstains by a threshold, not by an option, so a none_option trained as one more "
    "label is a decider nobody has measured. Leave the none_option out of the decision, and its "
    "rows out of the split"
)

_STDOUT_TAIL = 4000


class EmbeddingTuneError(ValueError):
    """A request the embedding path will not run. Not a statement about any model."""


@dataclass(frozen=True)
class Recipe:
    """The measured recipe (`train_s5.py`), as the script is given it."""

    learning_rate: float = 2e-5
    head_learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 8
    epochs: int = 2
    warmup_fraction: float = 0.1
    seed: int = 0
    max_seq_length: int = 128
    embedding_dim: int = 768
    head_hidden: int = 256
    eval_batch_size: int = 64
    dtype: str = "float32"
    loss: str = "cross_entropy + brier"

    @property
    def schedule(self) -> str:
        """The learning-rate schedule in words, from the fraction the script is given."""
        return (
            f"linear warmup over the first {self.warmup_fraction:.0%} of steps, "
            "then linear decay to 0"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "head_learning_rate": self.head_learning_rate,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "warmup_fraction": self.warmup_fraction,
            "seed": self.seed,
            "max_seq_length": self.max_seq_length,
            "embedding_dim": self.embedding_dim,
            "head_hidden": self.head_hidden,
            "eval_batch_size": self.eval_batch_size,
            "dtype": self.dtype,
            "loss": self.loss,
            "schedule": self.schedule,
        }


RECIPE = Recipe()


def recipe_for(family: EmbeddingFamily) -> Recipe:
    """The text recipe for `family`: EmbeddingGemma 2's measured one, the head on the family's
    own sentence-embedding width."""
    if family.embedding_dim == RECIPE.embedding_dim:
        return RECIPE
    return replace(RECIPE, embedding_dim=family.embedding_dim)


def family_for(model: str) -> EmbeddingFamily:
    """The family `model` names; `EmbeddingTuneError` for a model litetune does not tune."""
    family = family_of(model)
    if family is None:
        raise EmbeddingTuneError(
            f"the embedding recipe trains {named()} only, not {model!r}: each was "
            "measured end to end (MEASUREMENTS.md)"
        )
    return family


# Where each family's text recipe was measured (MEASUREMENTS.md), for the device note.
MEASURED_SECTION: dict[str, str] = {
    EMBEDDING_GEMMA_2.model: "EmbeddingGemma 2: many labels",
    BGE_SMALL_EN_V15.model: "bge-small-en-v1.5: a decider fine-tuned and exported",
}


@dataclass(frozen=True)
class ImageRecipe:
    """The image recipe, as the script is given it: that of unpublished runs on game
    frames, which trained two heads at once, one per task, for 2 epochs (one run
    3); here each decision is one head, and `--tasks` trains several at once,
    for three epochs (`MULTITASK_IMAGE_RECIPE`).
    litetune has measured it on one dataset with one decision (MEASUREMENTS.md,
    "EmbeddingGemma 2 on images: beans").

    A Linear(768, K) head -- weights and bias on the L2-normalised mean pool of
    every token, not a cosine head -- its logits times `logit_scale`,
    class-weighted cross-entropy (`class_weighting`), AdamW with no schedule, the
    gradient of the language model clipped. The image inputs are computed once
    with the vision tower frozen and kept as `cache_dtype`.
    """

    learning_rate: float = 2e-5
    head_learning_rate: float = 1e-3
    weight_decay: float = 0.01
    batch_size: int = 16
    epochs: int = 2
    seed: int = 0
    embedding_dim: int = 768
    logit_scale: float = 20.0
    grad_clip: float = 1.0
    eval_batch_size: int = 32
    dtype: str = "float32"
    cache_dtype: str = "float16"
    loss: str = "class-weighted cross-entropy"
    class_weighting: str = "n / (K * count) over the training items, mirrored copies included"
    schedule: str = "constant"
    pool: str = "mean over every token, then L2"
    frozen: tuple[str, ...] = ("vision_tower", "embed_vision", "language_model.embed_tokens")

    def as_dict(self) -> dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "head_learning_rate": self.head_learning_rate,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "seed": self.seed,
            "embedding_dim": self.embedding_dim,
            "logit_scale": self.logit_scale,
            "grad_clip": self.grad_clip,
            "eval_batch_size": self.eval_batch_size,
            "dtype": self.dtype,
            "cache_dtype": self.cache_dtype,
            "loss": self.loss,
            "class_weighting": self.class_weighting,
            "schedule": self.schedule,
            "pool": self.pool,
            "frozen": list(self.frozen),
        }


IMAGE_RECIPE = ImageRecipe()
# The largest `--seed`: numpy's RandomState, which the image scripts seed, takes 0 to 2**32 - 1.
MAX_SEED = 2**32 - 1
# An image run's tokens are the picture's soft tokens, bounded by --vision-tokens; its recipe has
# no text token limit for --max-seq-length to set.
_IMAGE_MAX_SEQ_LENGTH = (
    "--max-seq-length sets the text recipe's token limit; an image run has none "
    "(--vision-tokens bounds an image's tokens)"
)
# `--tasks`: three epochs. On three questions about one game's frames, two
# epochs from the base probed below the hand-made fine-tune the recipe comes
# from, on two of the three, and three epochs matched it (MEASUREMENTS.md,
# "EmbeddingGemma 2 on images: several questions").
MULTITASK_IMAGE_RECIPE = replace(IMAGE_RECIPE, epochs=3)

# The text the processor is given for one image; it expands it into the image's
# soft tokens between its begin and end markers.
IMAGE_TOKEN_TEXT = "<|image|>"
# Under the output directory: the image inputs, computed once per picture.
IMAGE_CACHE_DIR = "embed_image_inputs"
# The image script's name in the output directory, beside the text one's.
IMAGE_SCRIPT_NAME = "embed_image_train_script.py"
MULTITASK_IMAGE_SCRIPT_NAME = "embed_image_multitask_train_script.py"
# `save_pretrained` splits a checkpoint larger than `max_shard_size` into
# shards, and convert reads one `model.safetensors` (`embedding_export`): a size
# no checkpoint of this model reaches, so it is never split.
IMAGE_MAX_SHARD_SIZE = "1000GB"
# The one file of the checkpoint convert grafts from: `embedding_export.BASE_FILE`
# (not imported: that module imports this one).
BASE_CHECKPOINT_FILE = "model.safetensors"
# What transformers 5.19.0's `processor.save_pretrained` writes for this model,
# and so what `verify`'s reference reads its processor from.
PROCESSOR_FILES: tuple[str, ...] = (
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
# An image record's `prompt_name`: the image input has no sentence-transformers prompt.
IMAGE_PROMPT_NAME = ""
# Where an application sets the vision-token budget: flutter_edge_ai_litertlm
# 1.17.0, lib/src/embedding/litert_embedding_backend.dart:46-83, whose default
# is `APP_VISION_TOKENS`.
VISION_TOKENS_SETTING = "LiteRtEmbeddingBackend(visionTokensPerImage: {n})"
APP_VISION_TOKENS = 140

IMAGE_RECIPE_UNMEASURED = (
    "the image recipe has one litetune measurement, on one dataset (beans; MEASUREMENTS.md, "
    '"EmbeddingGemma 2 on images: beans"): the 10-shot centroid decider scored 0.9287 on the '
    "float32 fine-tune against 0.8233 on Google's file. It comes from unpublished runs on game "
    "frames. Whether it helps on other pictures is not known; `litetune verify` measures this "
    "checkpoint's decider"
)
IMAGE_MULTITASK_UNMEASURED = (
    "a tune of several image decisions at once (--tasks) has one litetune measurement, on one "
    "game's frames, with linear probes and not with verify (MEASUREMENTS.md, \"EmbeddingGemma 2 "
    "on images: several questions\"). `litetune verify` measures each task's decider on its own "
    "held-out split"
)
IMAGE_MIRROR_ASSUMES_SYMMETRY = (
    "the question's mirror trained on a horizontally flipped copy of every training "
    "image{swapped}. That "
    "assumes a mirrored scene means what the original means: a picture with text, a HUD, or "
    "light from one side is not its own mirror image, and the model was taught pictures the "
    "application never shows it"
)


# ---------------------------------------------------------------------------
# The script that runs inside envs.EMBED_TRAIN
# ---------------------------------------------------------------------------
#
# Written beside the checkpoint and kept, as `tune` keeps its own: a checkpoint
# whose training script is gone cannot be reproduced. Its helpers above `main`
# import nothing, so the tests run them in this process.

# Every embedding script's check of each step's loss, before the step: weights
# stepped from a loss that is not finite are not finite either, and the run
# would save them and report its accuracy on them. Uses the script's `math`.
FINITE_LOSS_SOURCE = r'''

def finite_loss(value, epoch, step):
    """`value`, one step's loss, or a `ValueError` when it is NaN or infinite."""
    if not math.isfinite(value):
        raise ValueError(
            "the training loss is %s at epoch %d, step %d: not finite, so training stopped "
            "and no model was saved" % (value, epoch, step)
        )
    return value
'''

_EMBED_TRAIN_SCRIPT = (
    r'''
"""Fine-tune google/embeddinggemma-2 for a decision with the measured recipe.

Reads a spec JSON from argv[1]; saves the SentenceTransformer to spec["model_dir"]
and writes metrics JSON to spec["metrics_out"]. A model it refuses is written as
{"refused": <why>} and exits REFUSED_EXIT.
"""
import json
import math
import random
import sys
import time
from pathlib import Path

REFUSED_EXIT = 3
'''
    + devices.MPS_SCRIPT_SOURCE
    + PROGRESS_SCRIPT_SOURCE
    + FINITE_LOSS_SOURCE
    + r'''

def model_type_refusal(config, expected):
    """Why a config.json is not the model this recipe was measured on, or None."""
    kind = config.get("model_type") if isinstance(config, dict) else None
    if kind != expected:
        return (
            f"config.json declares model_type {kind!r}, not {expected!r}; the recipe was "
            "measured on EmbeddingGemma 2 only"
        )
    return None


def prefix_refusal(prompts, name, expected):
    """Why the checkpoint's prompt `name` is not the decider's prefix, or None."""
    found = prompts.get(name) if isinstance(prompts, dict) else None
    if found != expected:
        return (
            f"the checkpoint's sentence-transformers prompt {name!r} is {found!r}, not "
            f"{expected!r}, the prefix the application's decider embeds with"
        )
    return None


def plan(n_rows, batch_size, epochs, warmup_fraction):
    """(optimiser steps, warmup steps), as train_s5.py counts them."""
    steps = epochs * math.ceil(n_rows / batch_size)
    return steps, max(1, int(warmup_fraction * steps))


def lr_factor(step, warm, steps):
    """The multiplier on each group's rate at `step`: linear warmup, then linear decay."""
    if step < warm:
        return (step + 1) / warm
    return max(0.0, (steps - step) / max(1, steps - warm))


def epoch_batches(n_rows, batch_size, shuffle):
    """One epoch's batches of row indices, in the order `shuffle` leaves them."""
    order = list(range(n_rows))
    shuffle(order)
    return [order[i : i + batch_size] for i in range(0, n_rows, batch_size)]


def accuracy(predicted, gold):
    return round(sum(p == g for p, g in zip(predicted, gold)) / len(gold), 4)


def training_device(torch, given=None):
    """What the parent resolved; without an answer, CUDA if any, else the CPU (never mps)."""
    if given is not None:
        return given
    return "cuda" if torch.cuda.is_available() else "cpu"


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def refuse(out, reason):
    Path(out).write_text(json.dumps({"refused": reason}), encoding="utf-8")
    print(reason, file=sys.stderr)
    return REFUSED_EXIT


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = spec["metrics_out"]
    recipe = spec["recipe"]

    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(spec["model"], "config.json", revision=spec["revision"])
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    refusal = model_type_refusal(config, spec["model_type"])
    if refusal is not None:
        return refuse(out, refusal)

    import importlib.metadata

    import torch
    from sentence_transformers import SentenceTransformer

    # Seeded before the load, as train_s5.py does, so the head is initialised
    # from the same generator state.
    torch.manual_seed(recipe["seed"])
    random.seed(recipe["seed"])
    if recipe["dtype"] != "float32":
        return refuse(out, f"the recipe trains in float32, the spec says {recipe['dtype']!r}")
    device = training_device(torch, spec.get("device"))
    st = SentenceTransformer(
        spec["model"],
        revision=spec["revision"],
        device=device,
        model_kwargs={"dtype": torch.float32},
        config_kwargs={"vision_config": None, "audio_config": None},
    )
    st.max_seq_length = recipe["max_seq_length"]
    refusal = prefix_refusal(st.prompts, spec["prompt_name"], spec["prefix"])
    if refusal is not None:
        return refuse(out, refusal)
    prefix = spec["prefix"]

    rows = read_jsonl(spec["train_rows"])
    heldout = read_jsonl(spec["heldout_rows"])
    labels = list(spec["labels"])
    index = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    head = torch.nn.Sequential(
        torch.nn.Linear(recipe["embedding_dim"], recipe["head_hidden"]),
        torch.nn.GELU(),
        torch.nn.Linear(recipe["head_hidden"], k),
    ).to(device)

    def embed(texts):
        features = st.tokenize([prefix + t for t in texts])
        features = {
            name: value.to(device) if hasattr(value, "to") else value
            for name, value in features.items()
        }
        return st(features)["sentence_embedding"]

    optimiser = torch.optim.AdamW(
        [
            {"params": st.parameters(), "lr": recipe["learning_rate"]},
            {"params": head.parameters(), "lr": recipe["head_learning_rate"]},
        ],
        weight_decay=recipe["weight_decay"],
    )
    steps, warm = plan(len(rows), recipe["batch_size"], recipe["epochs"], recipe["warmup_fraction"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: lr_factor(s, warm, steps)
    )
    log, step = [], 0
    st.train()
    head.train()
    progress = Progress(spec.get("progress_out"), recipe["epochs"], steps)
    started = time.time()
    for epoch in range(recipe["epochs"]):
        last = None
        for batch in epoch_batches(len(rows), recipe["batch_size"], random.shuffle):
            chosen = [rows[j] for j in batch]
            target = torch.tensor([index[r["label"]] for r in chosen], device=device)
            logits = head(embed([r["text"] for r in chosen]))
            prob = logits.softmax(-1)
            ce = torch.nn.functional.cross_entropy(logits, target)
            brier = ((prob - torch.nn.functional.one_hot(target, k).float()) ** 2).sum(-1).mean()
            loss = ce + brier
            finite_loss(loss.item(), epoch + 1, step + 1)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            scheduler.step()
            step += 1
            # The last step's loss (cross-entropy + Brier), read only when a
            # record is written.
            last = loss.detach()
            progress.step(epoch + 1, step, last.item)
            if step % 50 == 0:
                log.append(
                    {
                        "step": step,
                        "epoch": epoch,
                        "ce": round(ce.item(), 4),
                        "brier": round(brier.item(), 4),
                        "seconds": round(time.time() - started, 1),
                    }
                )
                print(json.dumps(log[-1]), flush=True)
        progress.epoch_end(epoch + 1, step, None if last is None else last.item)
    train_seconds = round(time.time() - started, 1)

    st.eval()
    head.eval()
    predicted = []
    with torch.no_grad():
        for i in range(0, len(heldout), recipe["eval_batch_size"]):
            chosen = heldout[i : i + recipe["eval_batch_size"]]
            scores = head(embed([r["text"] for r in chosen]))
            predicted += [labels[q] for q in scores.argmax(-1).tolist()]
    head_accuracy = accuracy(predicted, [r["label"] for r in heldout])

    st.save(spec["model_dir"])
    versions = {}
    for name in ("torch", "transformers", "sentence-transformers", "pillow"):
        versions[name] = importlib.metadata.version(name)
    Path(out).write_text(
        json.dumps(
            {
                "base_model": spec["model"],
                "base_model_revision": spec["revision"],
                "prefix": prefix,
                "labels": labels,
                "rows": {"train": len(rows), "heldout": len(heldout)},
                "steps_done": step,
                "steps_planned": steps,
                "warmup_steps": warm,
                "train_seconds": train_seconds,
                "device": device,
                "dtype": "float32",
                "torch_threads": torch.get_num_threads(),
                "head_heldout_accuracy": head_accuracy,
                "log": log,
                "versions": versions,
                "mps_environment": environment_seen(),
                "saved_files": sorted(p.name for p in Path(spec["model_dir"]).iterdir()),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
)


def max_seq_length_note(given: int | None) -> str | None:
    """What a given `--max-seq-length` does to a split `prepare` measured, or None without one.

    `prepare --tokenizer` writes no split holding a row over the recipe's limit
    (`RECIPE.max_seq_length`), and the training script cuts a longer row at the limit it is
    given without counting (sentence-transformers' `max_seq_length`), as it does at 128.
    """
    if given is None or given == RECIPE.max_seq_length:
        return None
    if given < RECIPE.max_seq_length:
        return (
            f"--max-seq-length {given} is below the {RECIPE.max_seq_length} tokens prepare "
            f"measures rows against: a row of {given + 1} to {RECIPE.max_seq_length} tokens, "
            f"prefix included, is cut at {given} without a count"
        )
    return (
        f"--max-seq-length {given} is above the {RECIPE.max_seq_length} tokens prepare "
        "measures rows against: a split prepare measured holds no longer row, so it trains as "
        f"at {RECIPE.max_seq_length}; only rows prepare did not measure can be longer"
    )


def derive_script(source: str, changes: Sequence[tuple[str, str]]) -> str:
    """`source` with each `(old, new)` made, every `old` found exactly once: a script derived
    from another stays the other everywhere it does not say otherwise, and a change whose text
    has moved stops the import instead of leaving the derived script unchanged."""
    for old, new in changes:
        if source.count(old) != 1:
            raise RuntimeError(f"the script to derive from has {source.count(old)} of {old!r}")
        source = source.replace(old, new)
    return source


# Checks the loaded SentenceTransformer against the family's own files, in place of the
# EmbeddingGemma 2 script's prompt check: the module types in order, the pooling mode and the
# embedding width, and the prompt where the family names one. Imports nothing; the tests run it.
MODULES_REFUSAL_SOURCE = r'''

def modules_refusal(names, pooling_mode, dim, prompts, spec):
    """Why the loaded model is not the family the spec describes, or None."""
    if list(names) != list(spec["modules"]):
        return (
            f"the checkpoint's sentence-transformers modules are {list(names)}, not "
            f"{list(spec['modules'])}"
        )
    if pooling_mode != spec["pooling"]:
        return f"the checkpoint pools by {pooling_mode!r}, not {spec['pooling']!r}"
    if dim != spec["recipe"]["embedding_dim"]:
        return (
            f"the checkpoint's sentence embedding has {dim} values, not the "
            f"{spec['recipe']['embedding_dim']} the recipe's head takes"
        )
    if spec["prompt_name"]:
        return prefix_refusal(prompts, spec["prompt_name"], spec["prefix"])
    return None
'''

_TRAIN_LOAD = """        model_kwargs={"dtype": torch.float32},
        config_kwargs={"vision_config": None, "audio_config": None},
    )
    st.max_seq_length = recipe["max_seq_length"]
    refusal = prefix_refusal(st.prompts, spec["prompt_name"], spec["prefix"])"""
_ENCODER_LOAD = """        model_kwargs={"dtype": torch.float32},
    )
    st.max_seq_length = recipe["max_seq_length"]
    refusal = modules_refusal(
        [type(module).__name__ for module in st],
        getattr(st[1], "pooling_mode", None) if len(st) > 1 else None,
        st.get_sentence_embedding_dimension(),
        st.prompts,
        spec,
    )"""

# `tune` for an exported family (`embedding_models.EXPORT`): the EmbeddingGemma 2 script -- its
# recipe, loop and outputs -- with the model loaded as the family's own files say and checked
# against them. The texts are given the decider's prefix as text (`spec["prefix"]`), as the
# EmbeddingGemma 2 script gives them; there the prompt check holds the checkpoint's prompt to it.
_ENCODER_TRAIN_SCRIPT = derive_script(
    _EMBED_TRAIN_SCRIPT,
    (
        (
            "Fine-tune google/embeddinggemma-2 for a decision with the measured recipe.",
            "Fine-tune a sentence-transformers encoder for a decision with the embedding recipe.",
        ),
        ('"measured on EmbeddingGemma 2 only"', '"measured on this model at that type only"'),
        (
            "\n\ndef plan(n_rows, batch_size, epochs, warmup_fraction):",
            MODULES_REFUSAL_SOURCE + "\n\ndef plan(n_rows, batch_size, epochs, warmup_fraction):",
        ),
        (_TRAIN_LOAD, _ENCODER_LOAD),
    ),
)


# A picture into the vector the image recipe pools, shared as source by the tuning
# script and `embedding_verify.IMAGE_REFERENCE_SCRIPT`, so the reference embeds
# what tune trained on. Each function is given the modules it uses: the tests run
# them here with numpy and Pillow, and none of them needs torch to be imported.
IMAGE_INPUT_SOURCE = (
    UPRIGHT_SOURCE
    + r'''

def strict_pillow(Image):
    """Past Pillow's pixel limit a picture is refused, not decoded with a warning."""
    import warnings

    warnings.simplefilter("error", Image.DecompressionBombWarning)


def picture_of(Image, ImageOps, data, flipped):
    """The RGB picture the bytes `data` hold, turned upright by its EXIF Orientation as
    LiteRT-LM's embedding engine turns it (`upright`), mirrored left to right when `flipped`."""
    import io

    with Image.open(io.BytesIO(data)) as image:
        picture = upright(image, data).convert("RGB")
    return ImageOps.mirror(picture) if flipped else picture


def image_input(torch, model, processor, picture, image_text, vision_tokens, device):
    """The picture's language-model input, [1, tokens, hidden], and its soft tokens.

    The processor's own input for `image_text` and the picture at a budget of
    `vision_tokens` soft tokens; the vision tower's features take the place of
    the image tokens in the token embeddings. Refused when the tower gives
    another number of features than there are image tokens: scattering them
    would place the first ones and drop the rest without a word.
    """
    enc = processor(
        text=[image_text],
        images=[[picture]],
        return_tensors="pt",
        images_kwargs={"max_soft_tokens": vision_tokens},
    )
    ids = enc["input_ids"].to(device)
    mask = ids == model.config.image_token_id
    embeds = model.get_input_embeddings()(
        torch.where(mask, model.config.text_config.pad_token_id, ids)
    )
    features = model.get_image_features(
        enc["pixel_values"].to(device),
        enc["image_position_ids"].to(device),
        return_dict=True,
    ).pooler_output
    features = torch.cat(features, 0).to(embeds.dtype)
    soft = int(mask.sum())
    if features.shape[0] != soft:
        raise ValueError(
            f"the vision tower gave {features.shape[0]} soft tokens for {soft} image positions"
        )
    return embeds.masked_scatter(mask.unsqueeze(-1).expand_as(embeds), features), soft


def masked_mean(hidden, mask):
    """Per row of `hidden` [rows, tokens, dim], the mean over the tokens `mask` marks."""
    weights = (mask != 0)[..., None] * 1.0
    return (hidden * weights).sum(1) / weights.sum(1)
'''
)


# The image recipe's script, kept beside the checkpoint as the text one is. Its
# helpers above `main` import nothing outside the standard library, so the
# tests run them in this process.
_EMBED_IMAGE_SCRIPT = (
    r'''
"""Fine-tune google/embeddinggemma-2 on images for a decision with the image recipe.

Reads a spec JSON from argv[1]; saves the full HF checkpoint (vision tower
included, no audio tower) and the processor to spec["model_dir"] and writes
metrics JSON to spec["metrics_out"]. A model it refuses is written as
{"refused": <why>} and exits REFUSED_EXIT.

Each picture's language-model input -- its token embeddings with the frozen
vision tower's soft tokens scattered in -- is computed once and cached under
spec["cache_dir"] as the recipe's cache_dtype, with the soft tokens it took;
training and the held-out pass read the cache.
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

REFUSED_EXIT = 3
'''
    + devices.MPS_SCRIPT_SOURCE
    + IMAGE_INPUT_SOURCE
    + PROGRESS_SCRIPT_SOURCE
    + FINITE_LOSS_SOURCE
    + r'''

def model_type_refusal(config, expected):
    """Why a config.json is not the model this recipe is for, or None."""
    kind = config.get("model_type") if isinstance(config, dict) else None
    if kind != expected:
        return (
            f"config.json declares model_type {kind!r}, not {expected!r}; the image recipe is "
            "for EmbeddingGemma 2 only"
        )
    return None


def training_device(torch, given=None):
    """What the parent resolved; without an answer, CUDA if any, else the CPU (never mps)."""
    if given is not None:
        return given
    return "cuda" if torch.cuda.is_available() else "cpu"


def accuracy(predicted, gold):
    return round(sum(p == g for p, g in zip(predicted, gold)) / len(gold), 4)


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def refuse(out, reason):
    Path(out).write_text(json.dumps({"refused": reason}), encoding="utf-8")
    print(reason, file=sys.stderr)
    return REFUSED_EXIT


def swap_map(pairs):
    """{label: its mirrored copy's label} for the swap pairs; a label in no pair keeps its own."""
    out = {}
    for a, b in pairs:
        if a == b or a in out or b in out:
            raise ValueError(f"the mirror swap {a}:{b} repeats a label")
        out[a], out[b] = b, a
    return out


def training_items(rows, mirror, swaps):
    """(sha256, flipped, label) for every row, then every row's mirrored copy when mirroring."""
    items = [(r["sha256"], False, r["label"]) for r in rows]
    if mirror:
        items += [(r["sha256"], True, swaps.get(r["label"], r["label"])) for r in rows]
    return items


def class_counts(targets, k):
    counts = [0] * k
    for t in targets:
        counts[t] += 1
    return counts


def class_weights(targets, k):
    """n / (k * count) per class, n the number of training items, mirrored copies included."""
    counts = class_counts(targets, k)
    if 0 in counts:
        raise ValueError(f"class {counts.index(0)} has no training item")
    return [len(targets) / (k * c) for c in counts]


def plan(n_items, batch_size, epochs):
    """Optimiser steps: every item once an epoch, the last batch possibly short."""
    return epochs * math.ceil(n_items / batch_size)


def epoch_batches(n_items, batch_size, permutation):
    """One epoch's batches of item indices, in the order `permutation(n_items)` gives."""
    order = [int(i) for i in permutation(n_items)]
    if sorted(order) != list(range(n_items)):
        raise ValueError("the permutation does not hold every item once")
    return [order[i : i + batch_size] for i in range(0, n_items, batch_size)]


def run_items(rows, heldout, labels, mirror, swap_pairs):
    """What training and the held-out pass go over, from the rows the parent wrote.

    `items` are every training row, then each one's mirrored copy when
    mirroring; the held-out rows are never mirrored. The class weights are over
    `items`, copies included, and the training accuracy is read over the
    originals. `inputs` is every (sha256, flipped) whose input is computed.
    """
    index = {label: i for i, label in enumerate(labels)}
    items = training_items(rows, mirror, swap_map(swap_pairs))
    heldout_items = training_items(heldout, False, {})
    targets = [index[label] for _, _, label in items]
    return {
        "index": index,
        "items": items,
        "heldout_items": heldout_items,
        "originals": items[: len(rows)],
        "targets": targets,
        "weights": class_weights(targets, len(labels)),
        "paths": {r["sha256"]: r["image"] for r in rows + heldout},
        "inputs": sorted({(sha, flipped) for sha, flipped, _ in items + heldout_items}),
    }


def padded(np, arrays):
    """Inputs of different lengths as one batch: (embeds [n, longest, dim] float32, mask)."""
    width = max(a.shape[0] for a in arrays)
    embeds = np.zeros((len(arrays), width, arrays[0].shape[1]), np.float32)
    mask = np.zeros((len(arrays), width), np.int64)
    for j, a in enumerate(arrays):
        embeds[j, : a.shape[0]] = a
        mask[j, : a.shape[0]] = 1
    return embeds, mask


def cache_fields(spec, device, versions, script_sha256):
    """Everything a picture's cached input depends on: the cache directory is keyed by it.

    A run at another vision-token budget, revision, device, library version,
    litetune version or script computes its inputs anew rather than reuse these.
    """
    return {
        "model": spec["model"],
        "revision": spec["revision"],
        "vision_tokens": spec["vision_tokens"],
        "image_text": spec["image_text"],
        "cache_dtype": spec["recipe"]["cache_dtype"],
        "device": device,
        "versions": versions,
        "litetune": spec["litetune_version"],
        "script_sha256": script_sha256,
    }


def cache_key(fields):
    """The cache directory's name: what the inputs depend on, hashed."""
    text = json.dumps(fields, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def cache_name(sha256, flipped):
    return f"{sha256}-{'mirrored' if flipped else 'original'}.npy"


def _cache_meta(cache, sha256, flipped):
    return Path(cache) / (cache_name(sha256, flipped)[: -len(".npy")] + ".json")


def store_input(np, cache, sha256, flipped, array, soft):
    """Write one picture's input and its soft-token count, each file whole or not at all."""
    target = Path(cache) / cache_name(sha256, flipped)
    partial = target.with_name(target.name + ".partial")
    # Flushed before the rename: a machine powered off mid-run (2026-11-11)
    # otherwise kept the renamed file with no bytes in it.
    with open(partial, "wb") as handle:
        np.save(handle, array)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, target)
    meta = _cache_meta(cache, sha256, flipped)
    meta_partial = meta.with_name(meta.name + ".partial")
    with open(meta_partial, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"soft_tokens": soft, "tokens": int(array.shape[0])}))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(meta_partial, meta)


def cached_input(np, cache, sha256, flipped, hidden, dtype):
    """One picture's cached (input, soft tokens); None when it is not cached; a str
    saying why when it is cached and cannot be used, which the caller recomputes."""
    target = Path(cache) / cache_name(sha256, flipped)
    meta_path = _cache_meta(cache, sha256, flipped)
    if not (target.is_file() and meta_path.is_file()):
        return None
    try:
        array = np.load(target)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, EOFError) as exc:
        # EOFError: numpy's word for a file with no bytes in it.
        return f"unreadable: {type(exc).__name__}: {exc}"
    soft = meta.get("soft_tokens") if isinstance(meta, dict) else None
    tokens = meta.get("tokens") if isinstance(meta, dict) else None
    if not all(isinstance(n, int) and not isinstance(n, bool) for n in (soft, tokens)):
        return f"its record {meta!r} gives no soft-token and token counts"
    if array.ndim != 2 or array.shape != (tokens, hidden):
        return f"shape {tuple(array.shape)}, not ({tokens}, {hidden})"
    if str(array.dtype) != dtype:
        return f"dtype {array.dtype}, not {dtype}"
    if not 0 < soft < tokens:
        return f"{soft} soft tokens of {tokens}"
    if not np.isfinite(array).all():
        return "a value that is not finite"
    return array, soft


class Refusal(Exception):
    """Why the run will not go on with the inputs it was given; written as {"refused": ...}."""


def load_inputs(np, cache, wanted, hidden, dtype, compute, confirm):
    """Every (sha256, flipped) of `wanted` as (inputs, soft tokens, counts).

    From the cache where it holds a usable entry (`cached_input`), once
    `confirm(sha256)` has held the picture's file to its digest (it raises
    `Refusal` otherwise; once per picture); else `compute(sha256, flipped)`
    gives (input, soft tokens), which is stored. An entry that is there and
    cannot be used is computed again, named in `counts["recomputed"]` and
    printed.
    """
    tokens, soft, rejected = {}, {}, []
    computed = reused = 0
    confirmed = set()
    for sha, flipped in wanted:
        found = cached_input(np, cache, sha, flipped, hidden, dtype)
        if isinstance(found, tuple):
            # The cache is keyed by the digest, so a file changed since the
            # split was checked would otherwise train as the picture it was.
            if sha not in confirmed:
                confirm(sha)
                confirmed.add(sha)
            array, n_soft = found
            reused += 1
        else:
            if found is not None:
                rejected.append(f"{cache_name(sha, flipped)}: {found}")
                print(json.dumps({"cache_entry_recomputed": rejected[-1]}), flush=True)
            array, n_soft = compute(sha, flipped)
            store_input(np, cache, sha, flipped, array, n_soft)
            computed += 1
        tokens[(sha, flipped)] = array
        soft[(sha, flipped)] = n_soft
    return tokens, soft, {"computed": computed, "reused": reused, "recomputed": rejected}


def bytes_refusal(data, expected, path):
    """Why the bytes read are not the picture the split names, or None."""
    found = hashlib.sha256(data).hexdigest()
    if found != expected:
        return (
            f"{path} hashes to {found}, not the {expected} its row names; the split changed "
            "after tune checked it"
        )
    return None


def confirm_picture(path, expected):
    """Refuse (`Refusal`) when the file at `path` no longer holds the picture `expected` names."""
    refusal = bytes_refusal(Path(path).read_bytes(), expected, path)
    if refusal is not None:
        raise Refusal(refusal)


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = spec["metrics_out"]
    recipe = spec["recipe"]

    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(spec["model"], "config.json", revision=spec["revision"])
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    refusal = model_type_refusal(config, spec["model_type"])
    if refusal is not None:
        return refuse(out, refusal)
    if recipe["dtype"] != "float32":
        return refuse(out, f"the recipe trains in float32, the spec says {recipe['dtype']!r}")

    import importlib.metadata

    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoConfig, AutoModel, AutoProcessor

    strict_pillow(Image)
    device = training_device(torch, spec.get("device"))
    # The audio tower is not loaded: nothing here uses it, and it is not saved.
    model_config = AutoConfig.from_pretrained(spec["model"], revision=spec["revision"])
    model_config.audio_config = None
    model = AutoModel.from_pretrained(
        spec["model"], revision=spec["revision"], config=model_config, dtype=torch.float32
    ).to(device)
    processor = AutoProcessor.from_pretrained(spec["model"], revision=spec["revision"])
    missing = [
        name
        for name in ("vision_tower", "embed_vision", "language_model")
        if not hasattr(model, name)
    ]
    if missing:
        return refuse(out, f"the loaded model has no {', '.join(missing)}")
    lm = model.language_model
    for module in (model.vision_tower, model.embed_vision, lm.embed_tokens):
        module.requires_grad_(False)
    hidden = model.config.text_config.hidden_size

    versions = {}
    for name in ("torch", "transformers", "sentence-transformers", "pillow", "numpy"):
        versions[name] = importlib.metadata.version(name)

    # -- the inputs, computed once -------------------------------------------
    rows = read_jsonl(spec["train_rows"])
    heldout = read_jsonl(spec["heldout_rows"])
    labels = list(spec["labels"])
    k = len(labels)
    run = run_items(rows, heldout, labels, spec["mirror"], spec["mirror_swap"])
    items, heldout_items, paths = run["items"], run["heldout_items"], run["paths"]
    dtype = recipe["cache_dtype"]

    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    key_fields = cache_fields(spec, device, versions, script_sha256)
    cache = Path(spec["cache_dir"]) / cache_key(key_fields)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "key.json").write_text(json.dumps(key_fields, indent=1), encoding="utf-8")
    def compute(sha, flipped):
        data = Path(paths[sha]).read_bytes()
        refusal = bytes_refusal(data, sha, paths[sha])
        if refusal is not None:
            raise Refusal(refusal)
        picture = picture_of(Image, ImageOps, data, flipped)
        text, budget = spec["image_text"], spec["vision_tokens"]
        embeds, n_soft = image_input(torch, model, processor, picture, text, budget, device)
        array = embeds[0].float().cpu().numpy().astype(dtype)
        if not np.isfinite(array).all():
            raise ValueError(f"{paths[sha]}: its input does not fit in {dtype}")
        return array, n_soft

    def confirm(sha):
        confirm_picture(paths[sha], sha)

    model.eval()
    started = time.time()
    try:
        with torch.no_grad():
            tokens, soft, cache_counts = load_inputs(
                np, cache, run["inputs"], hidden, dtype, compute, confirm
            )
    except Refusal as exc:
        return refuse(out, str(exc))
    precompute_seconds = round(time.time() - started, 1)
    lengths = [a.shape[0] for a in tokens.values()]

    def batch(keys):
        embeds, mask = padded(np, [tokens[key] for key in keys])
        return torch.from_numpy(embeds).to(device), torch.from_numpy(mask).to(device)

    def pooled(embeds, mask):
        state = lm(inputs_embeds=embeds, attention_mask=mask, return_dict=True).last_hidden_state
        return torch.nn.functional.normalize(masked_mean(state, mask), dim=-1)

    # -- training ------------------------------------------------------------
    targets, weights = run["targets"], run["weights"]
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    torch.manual_seed(recipe["seed"])
    head = torch.nn.Linear(recipe["embedding_dim"], k).to(device)
    lm_params = [p for p in lm.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(
        [
            {"params": lm_params, "lr": recipe["learning_rate"]},
            {"params": head.parameters(), "lr": recipe["head_learning_rate"]},
        ],
        weight_decay=recipe["weight_decay"],
    )
    rng = np.random.RandomState(recipe["seed"])
    steps = plan(len(items), recipe["batch_size"], recipe["epochs"])
    log, epoch_losses, step = [], [], 0
    lm.train()
    head.train()
    progress = Progress(spec.get("progress_out"), recipe["epochs"], steps)
    started = time.time()
    for epoch in range(recipe["epochs"]):
        total = 0.0
        seen = 0
        for chosen in epoch_batches(len(items), recipe["batch_size"], rng.permutation):
            vectors = pooled(*batch([items[j][:2] for j in chosen]))
            if vectors.shape[-1] != recipe["embedding_dim"]:
                raise ValueError(
                    f"the pool is {vectors.shape[-1]}-dimensional, the recipe's head takes "
                    f"{recipe['embedding_dim']}"
                )
            gold = torch.tensor([targets[j] for j in chosen], device=device)
            logits = head(vectors) * recipe["logit_scale"]
            loss = torch.nn.functional.cross_entropy(
                logits, gold, weight=weight_tensor, reduction="sum"
            ) / len(chosen)
            finite_loss(loss.item(), epoch + 1, step + 1)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lm_params, recipe["grad_clip"])
            optimiser.step()
            step += 1
            total += loss.item() * len(chosen)
            seen += len(chosen)
            # The epoch's mean loss per item so far, the number it ends on.
            progress.step(epoch + 1, step, total / seen)
            if step % 50 == 0:
                log.append(
                    {
                        "step": step,
                        "epoch": epoch,
                        "loss": round(loss.item(), 4),
                        "seconds": round(time.time() - started, 1),
                    }
                )
                print(json.dumps(log[-1]), flush=True)
        epoch_losses.append(round(total / len(items), 4))
        print(json.dumps({"epoch": epoch, "loss": epoch_losses[-1]}), flush=True)
        progress.epoch_end(epoch + 1, step, epoch_losses[-1])
    train_seconds = round(time.time() - started, 1)

    lm.eval()
    head.eval()

    def predict(chosen_items):
        predicted = []
        with torch.no_grad():
            for i in range(0, len(chosen_items), recipe["eval_batch_size"]):
                part = chosen_items[i : i + recipe["eval_batch_size"]]
                scores = head(pooled(*batch([item[:2] for item in part])))
                predicted += [labels[q] for q in scores.argmax(-1).tolist()]
        return predicted

    originals = run["originals"]
    train_accuracy = accuracy(predict(originals), [label for _, _, label in originals])
    heldout_accuracy = accuracy(
        predict(heldout_items), [label for _, _, label in heldout_items]
    )

    model_dir = Path(spec["model_dir"])
    model.save_pretrained(model_dir, max_shard_size=spec["max_shard_size"])
    processor.save_pretrained(model_dir)
    if not (model_dir / "model.safetensors").is_file():
        raise RuntimeError(
            f"save_pretrained wrote no single model.safetensors into {model_dir}: "
            f"{sorted(p.name for p in model_dir.iterdir())}"
        )
    index = run["index"]
    heldout_counts = class_counts([index[label] for _, _, label in heldout_items], k)
    mirrored = sum(1 for _, flipped, _ in items if flipped)
    Path(out).write_text(
        json.dumps(
            {
                "base_model": spec["model"],
                "base_model_revision": spec["revision"],
                "prefix": spec["prefix"],
                "labels": labels,
                "rows": {"train": len(rows), "heldout": len(heldout)},
                "training_items": len(items),
                # Read off the items trained on, not off the spec.
                "mirror": mirrored > 0,
                "mirrored_items": mirrored,
                "mirror_swap": [list(pair) for pair in spec["mirror_swap"]],
                "vision_tokens": spec["vision_tokens"],
                "class_counts": {
                    "train": dict(zip(labels, class_counts(targets, k))),
                    "heldout": dict(zip(labels, heldout_counts)),
                },
                "class_weights": {label: round(w, 6) for label, w in zip(labels, weights)},
                "input_tokens": {"min": min(lengths), "max": max(lengths)},
                # Per picture, from the processor at the budget: what `verify`'s
                # reference must make of the same picture.
                "soft_tokens_per_image": {
                    sha: n for (sha, flipped), n in sorted(soft.items()) if not flipped
                },
                "soft_tokens": {"min": min(soft.values()), "max": max(soft.values())},
                "cache": {"dir": str(cache), **cache_counts},
                "precompute_seconds": precompute_seconds,
                "steps_done": step,
                "steps_planned": steps,
                "train_seconds": train_seconds,
                "epoch_losses": epoch_losses,
                "device": device,
                "dtype": "float32",
                "torch_threads": torch.get_num_threads(),
                "head_train_accuracy": train_accuracy,
                "head_heldout_accuracy": heldout_accuracy,
                "log": log,
                "versions": versions,
                "mps_environment": environment_seen(),
                "saved_files": sorted(p.name for p in model_dir.iterdir()),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
)


# A separate script keeps the single-question script (and therefore its cache
# key and execution) byte-for-byte unchanged. It reuses all helpers above the
# last `main` and supplies a joint-training main for specs with several tasks.
_MULTITASK_IMAGE_MAIN = r"""
def multitask_items(task_runs):
    # (task index, local item index), all tasks in one shuffled population.
    return [
        (task_index, local_index)
        for task_index, run in enumerate(task_runs)
        for local_index in range(len(run["items"]))
    ]


def multitask_heads(torch, tasks, embedding_dim):
    # One Linear(embedding_dim, K) per task, K its own option count, in task order.
    return torch.nn.ModuleList(
        [torch.nn.Linear(embedding_dim, len(task["labels"])) for task in tasks]
    )


def multitask_weight_tensors(torch, task_runs, device):
    # Each task's class weights, in task order: multitask_loss indexes them by task.
    return [
        torch.tensor(run["weights"], dtype=torch.float32, device=device)
        for _, _, _, run in task_runs
    ]


def multitask_predict(heads, task_index, labels, vectors):
    # The task's own head over pooled vectors, read back as that task's labels.
    return [labels[q] for q in heads[task_index](vectors).argmax(-1).tolist()]


def multitask_loss(torch, task_runs, heads, weight_tensors, vectors, selected, scale):
    # Each task sees only its own rows, head and class weights. CE sums within
    # each task; division by the whole mixed batch gives one batch mean.
    batch_size = len(selected)
    loss = 0
    for task_index in range(len(task_runs)):
        positions = [i for i, (t, _) in enumerate(selected) if t == task_index]
        if not positions:
            continue
        local = [selected[i][1] for i in positions]
        targets = task_runs[task_index][3]["targets"]
        gold = torch.tensor([targets[j] for j in local], device=vectors.device)
        logits = heads[task_index](vectors[positions]) * scale
        loss = loss + torch.nn.functional.cross_entropy(
            logits, gold, weight=weight_tensors[task_index], reduction="sum"
        ) / batch_size
    return loss


def multitask_runs(tasks):
    task_runs, paths, wanted = [], {}, set()
    for task in tasks:
        rows = read_jsonl(task["train_rows"])
        heldout = read_jsonl(task["heldout_rows"])
        run = run_items(
            rows, heldout, task["labels"], task["mirror"], task["mirror_swap"]
        )
        for sha, path in run["paths"].items():
            paths.setdefault(sha, path)
        wanted.update(run["inputs"])
        task_runs.append((task, rows, heldout, run))
    return task_runs, paths, wanted


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = spec["metrics_out"]
    recipe = spec["recipe"]

    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(spec["model"], "config.json", revision=spec["revision"])
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    refusal = model_type_refusal(config, spec["model_type"])
    if refusal is not None:
        return refuse(out, refusal)
    if recipe["dtype"] != "float32":
        return refuse(out, f"the recipe trains in float32, the spec says {recipe['dtype']!r}")

    import importlib.metadata

    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoConfig, AutoModel, AutoProcessor

    strict_pillow(Image)
    device = training_device(torch, spec.get("device"))
    model_config = AutoConfig.from_pretrained(spec["model"], revision=spec["revision"])
    model_config.audio_config = None
    model = AutoModel.from_pretrained(
        spec["model"], revision=spec["revision"], config=model_config, dtype=torch.float32
    ).to(device)
    processor = AutoProcessor.from_pretrained(spec["model"], revision=spec["revision"])
    missing = [
        name
        for name in ("vision_tower", "embed_vision", "language_model")
        if not hasattr(model, name)
    ]
    if missing:
        return refuse(out, f"the loaded model has no {', '.join(missing)}")
    lm = model.language_model
    for module in (model.vision_tower, model.embed_vision, lm.embed_tokens):
        module.requires_grad_(False)
    hidden = model.config.text_config.hidden_size

    versions = {}
    for package in ("torch", "transformers", "sentence-transformers", "pillow", "numpy"):
        versions[package] = importlib.metadata.version(package)

    task_runs, paths, wanted = multitask_runs(spec["tasks"])

    dtype = recipe["cache_dtype"]
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    key_fields = cache_fields(spec, device, versions, script_sha256)
    cache = Path(spec["cache_dir"]) / cache_key(key_fields)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "key.json").write_text(json.dumps(key_fields, indent=1), encoding="utf-8")

    def compute(sha, flipped):
        data = Path(paths[sha]).read_bytes()
        refusal = bytes_refusal(data, sha, paths[sha])
        if refusal is not None:
            raise Refusal(refusal)
        picture = picture_of(Image, ImageOps, data, flipped)
        embeds, n_soft = image_input(
            torch, model, processor, picture, spec["image_text"], spec["vision_tokens"], device
        )
        array = embeds[0].float().cpu().numpy().astype(dtype)
        if not np.isfinite(array).all():
            raise ValueError(f"{paths[sha]}: its input does not fit in {dtype}")
        return array, n_soft

    def confirm(sha):
        confirm_picture(paths[sha], sha)

    model.eval()
    started = time.time()
    try:
        with torch.no_grad():
            tokens, soft, cache_counts = load_inputs(
                np, cache, sorted(wanted), hidden, dtype, compute, confirm
            )
    except Refusal as exc:
        return refuse(out, str(exc))
    precompute_seconds = round(time.time() - started, 1)
    lengths = [array.shape[0] for array in tokens.values()]

    def batch(keys):
        embeds, mask = padded(np, [tokens[key] for key in keys])
        return torch.from_numpy(embeds).to(device), torch.from_numpy(mask).to(device)

    def pooled(embeds, mask):
        state = lm(inputs_embeds=embeds, attention_mask=mask, return_dict=True).last_hidden_state
        return torch.nn.functional.normalize(masked_mean(state, mask), dim=-1)

    torch.manual_seed(recipe["seed"])
    heads = multitask_heads(torch, spec["tasks"], recipe["embedding_dim"]).to(device)
    weight_tensors = multitask_weight_tensors(torch, task_runs, device)
    combined = multitask_items([run for _, _, _, run in task_runs])
    lm_params = [p for p in lm.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(
        [
            {"params": lm_params, "lr": recipe["learning_rate"]},
            {"params": heads.parameters(), "lr": recipe["head_learning_rate"]},
        ],
        weight_decay=recipe["weight_decay"],
    )
    rng = np.random.RandomState(recipe["seed"])
    steps = plan(len(combined), recipe["batch_size"], recipe["epochs"])
    log, epoch_losses, step = [], [], 0
    lm.train()
    heads.train()
    progress = Progress(spec.get("progress_out"), recipe["epochs"], steps)
    started = time.time()
    for epoch in range(recipe["epochs"]):
        total = 0.0
        seen = 0
        for chosen in epoch_batches(len(combined), recipe["batch_size"], rng.permutation):
            selected = [combined[j] for j in chosen]
            keys = [task_runs[t][3]["items"][j][:2] for t, j in selected]
            vectors = pooled(*batch(keys))
            if vectors.shape[-1] != recipe["embedding_dim"]:
                raise ValueError(
                    f"the pool is {vectors.shape[-1]}-dimensional, the recipe's head takes "
                    f"{recipe['embedding_dim']}"
                )
            loss = multitask_loss(
                torch,
                task_runs,
                heads,
                weight_tensors,
                vectors,
                selected,
                recipe["logit_scale"],
            )
            finite_loss(loss.item(), epoch + 1, step + 1)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lm_params, recipe["grad_clip"])
            optimiser.step()
            step += 1
            total += loss.item() * len(chosen)
            seen += len(chosen)
            # The epoch's mean loss per item so far, the number it ends on.
            progress.step(epoch + 1, step, total / seen)
            if step % 50 == 0:
                log.append(
                    {
                        "step": step,
                        "epoch": epoch,
                        "loss": round(loss.item(), 4),
                        "seconds": round(time.time() - started, 1),
                    }
                )
                print(json.dumps(log[-1]), flush=True)
        epoch_losses.append(round(total / len(combined), 4))
        print(json.dumps({"epoch": epoch, "loss": epoch_losses[-1]}), flush=True)
        progress.epoch_end(epoch + 1, step, epoch_losses[-1])
    train_seconds = round(time.time() - started, 1)

    lm.eval()
    heads.eval()

    def predict(task_index, chosen_items):
        labels = spec["tasks"][task_index]["labels"]
        predicted = []
        with torch.no_grad():
            for i in range(0, len(chosen_items), recipe["eval_batch_size"]):
                part = chosen_items[i : i + recipe["eval_batch_size"]]
                vectors = pooled(*batch([item[:2] for item in part]))
                predicted += multitask_predict(heads, task_index, labels, vectors)
        return predicted

    task_metrics = []
    for task_index, (task, rows, heldout, run) in enumerate(task_runs):
        labels = task["labels"]
        originals, heldout_items = run["originals"], run["heldout_items"]
        task_metrics.append(
            {
                "name": task["name"],
                "labels": labels,
                "rows": {"train": len(rows), "heldout": len(heldout)},
                "training_items": len(run["items"]),
                "mirror": any(flipped for _, flipped, _ in run["items"]),
                "mirror_swap": task["mirror_swap"],
                "class_counts": {
                    "train": dict(zip(labels, class_counts(run["targets"], len(labels)))),
                    "heldout": dict(
                        zip(
                            labels,
                            class_counts(
                                [run["index"][label] for _, _, label in heldout_items],
                                len(labels),
                            ),
                        )
                    ),
                },
                "class_weights": dict(zip(labels, run["weights"])),
                "head_train_accuracy": accuracy(
                    predict(task_index, originals), [label for _, _, label in originals]
                ),
                "head_heldout_accuracy": accuracy(
                    predict(task_index, heldout_items),
                    [label for _, _, label in heldout_items],
                ),
            }
        )

    model_dir = Path(spec["model_dir"])
    model.save_pretrained(model_dir, max_shard_size=spec["max_shard_size"])
    processor.save_pretrained(model_dir)
    if not (model_dir / "model.safetensors").is_file():
        raise RuntimeError(f"save_pretrained wrote no single model.safetensors into {model_dir}")
    Path(out).write_text(
        json.dumps(
            {
                "base_model": spec["model"],
                "base_model_revision": spec["revision"],
                "prefix": spec["prefix"],
                "tasks": task_metrics,
                "vision_tokens": spec["vision_tokens"],
                "input_tokens": {"min": min(lengths), "max": max(lengths)},
                "soft_tokens_per_image": {
                    sha: n for (sha, flipped), n in sorted(soft.items()) if not flipped
                },
                "soft_tokens": {"min": min(soft.values()), "max": max(soft.values())},
                "cache": {"dir": str(cache), **cache_counts},
                "precompute_seconds": precompute_seconds,
                "steps_done": step,
                "steps_planned": steps,
                "train_seconds": train_seconds,
                "epoch_losses": epoch_losses,
                "device": device,
                "dtype": "float32",
                "torch_threads": torch.get_num_threads(),
                "log": log,
                "versions": versions,
                "mps_environment": environment_seen(),
                "saved_files": sorted(p.name for p in model_dir.iterdir()),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""

_EMBED_IMAGE_MULTITASK_SCRIPT = (
    _EMBED_IMAGE_SCRIPT.rsplit("\ndef main():", 1)[0] + _MULTITASK_IMAGE_MAIN
)


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelledText:
    """One row as the script embeds it: the state, and the option id it is labelled with."""

    text: str
    label: str

    def as_dict(self) -> dict[str, str]:
        return {"text": self.text, "label": self.label}


def states_of(rows: Sequence[Row], decision: Decision, where: Path) -> list[LabelledText]:
    """Each row's state, cut out of the prompt `Decision.render` wrote, and its answer.

    Refuses a row that is not that decision rendered around a non-empty state,
    or whose completion is not one of its ids: the text embedded would then not
    be what the application asks about.
    """
    suffix = decision.render("")
    out: list[LabelledText] = []
    for row in rows:
        if not row.prompt.endswith(suffix) or len(row.prompt) == len(suffix):
            raise EmbeddingTuneError(
                f"{where}:{row.lineno}: the prompt is not a state rendered with the decision: it "
                "does not end with that decision's question and options. Render the rows with "
                "`prepare --questions` and train on its split"
            )
        problem = rendered_state_problem(row.prompt, decision)
        if problem is not None:
            raise EmbeddingTuneError(f"{where}:{row.lineno}: {problem}")
        if row.completion not in decision.ids:
            raise EmbeddingTuneError(
                f"{where}:{row.lineno}: the completion {row.completion!r} is not one of the "
                "decision's options"
            )
        out.append(LabelledText(row.prompt[: -len(suffix)], row.completion))
    return out


@dataclass(frozen=True)
class LabelledImage:
    """One image row as the script reads it: the file, its digest, and its option id."""

    path: Path
    sha256: str
    label: str
    group: str | None = None

    def as_dict(self) -> dict[str, str]:
        out = {"image": str(self.path), "sha256": self.sha256, "label": self.label}
        if self.group is not None:
            out["group"] = self.group
        return out


class _Labelled(Protocol):
    @property
    def label(self) -> str: ...


_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_CHUNK_BYTES = 1 << 20


def _sha256_hex(path: Path) -> str:
    """The bare hex digest a split row's `image_sha256` holds (`hash_file` prefixes its own)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def split_modality(path: Path, what: str) -> str:
    """The split's modality: `image` when its rows name images, `text` when they carry prompts.

    A split that mixes the two is refused, as `prepare` refuses such a file, and
    so is a row that gives both an image and a prompt, with `prepare`'s reason
    (`prepare.refuse_image_and_prompt`): it would otherwise be a text row with
    its picture dropped.
    """
    if not path.is_file():
        raise EmbeddingTuneError(f"the {what} split {path} does not exist")
    try:
        objects = read_objects(path, images=True)
        refuse_image_and_prompt(path, objects)
        return "image" if rows_are_images(path, objects) else "text"
    except PrepareError as exc:
        raise EmbeddingTuneError(str(exc)) from exc


def read_image_split(path: Path, decision: Decision, what: str) -> list[LabelledImage]:
    """Each image row of a split `prepare` wrote, its file checked against its digest.

    The one reader of an image split, for `tune` and for `verify`. Refused,
    naming the row: a row that is not an image row, an `image` that is not a
    relative path inside the split's directory once every link is resolved (an
    absolute path, a `..` out of it, a symlinked `images` pointing elsewhere), a
    file that is not there, bytes whose sha256 is not the row's `image_sha256`,
    and a completion that is not one of the decision's ids. A split that does
    not exist or has no rows is refused naming `what` it is.
    """
    path = Path(path)
    if not path.is_file():
        raise EmbeddingTuneError(f"the {what} split {path} does not exist")
    refuse_audio_rows(path, what)
    refuse_video_rows(path, what)
    try:
        objects = read_objects(path, images=True)
    except PrepareError as exc:
        raise EmbeddingTuneError(str(exc)) from exc
    root = path.parent.resolve()
    digests: dict[Path, str] = {}
    out: list[LabelledImage] = []
    for lineno, obj in objects:
        where = f"{path}:{lineno}"
        value, expected = obj.get("image"), obj.get("image_sha256")
        if not is_image_row(obj):
            raise EmbeddingTuneError(
                f"{where}: a text row in the {what} split; an image row has an 'image' and no "
                "'prompt'"
            )
        if not isinstance(value, str) or not value:
            raise EmbeddingTuneError(f"{where}: 'image' must be the image's path in the split")
        if not isinstance(expected, str) or not _SHA256_HEX.fullmatch(expected):
            raise EmbeddingTuneError(
                f"{where}: 'image_sha256' is {expected!r}, not a sha256. Train on the split "
                "`prepare` wrote, whose rows carry the digest of their picture"
            )
        relative = PurePosixPath(value)
        # `prepare` writes forward-slash paths relative to the split. A drive, an
        # anchor or a backslash is refused on every host: on Windows `root / "C:\\x"`
        # is "C:\\x", which a POSIX-only absolute check lets through.
        absolute = relative.is_absolute() or bool(PureWindowsPath(value).anchor) or "\\" in value
        file = (root / relative).resolve()
        if absolute or not file.is_relative_to(root):
            raise EmbeddingTuneError(
                f"{where}: the image {value!r} is not inside the split's directory {root}; "
                "`prepare` copies every picture into it"
            )
        if not file.is_file():
            raise EmbeddingTuneError(f"{where}: the image {value!r} does not exist ({file})")
        if file not in digests:
            digests[file] = _sha256_hex(file)
        if digests[file] != expected:
            raise EmbeddingTuneError(
                f"{where}: the image {value!r} hashes to {digests[file]}, not the "
                f"{expected} its row names; the picture changed after `prepare` wrote the "
                "split. Run prepare again"
            )
        completion = obj.get("completion")
        if completion not in decision.ids:
            raise EmbeddingTuneError(
                f"{where}: the completion {completion!r} is not one of the decision's options"
            )
        group = obj.get("group")
        if "group" in obj and not isinstance(group, str):
            raise EmbeddingTuneError(f"{where}: 'group' must be a string")
        out.append(LabelledImage(file, expected, completion, group))
    if not out:
        raise EmbeddingTuneError(f"the {what} split {path} has no rows")
    return out


def pictures_in_both(train: Sequence[LabelledImage], heldout: Sequence[LabelledImage]) -> list[str]:
    """The digests of the pictures both splits hold, sorted: none in a split `prepare` wrote."""
    return sorted({row.sha256 for row in train} & {row.sha256 for row in heldout})


def texts_in_both(train: Sequence[LabelledText], heldout: Sequence[LabelledText]) -> list[str]:
    """The sha256 of each text both splits hold, sorted: the held-out accuracy would score a
    state the model was trained on. Named by digest, as a picture is, so that a refusal carries
    no row's text. Keyed as `prepare` keys duplicates, whitespace collapsed
    (`metrics.collapse_whitespace`)."""
    from litetune.metrics import collapse_whitespace

    both = {collapse_whitespace(r.text) for r in train} & {
        collapse_whitespace(r.text) for r in heldout
    }
    return sorted(hashlib.sha256(text.encode("utf-8")).hexdigest() for text in both)


def groups_in_both(train: Sequence[LabelledImage], heldout: Sequence[LabelledImage]) -> list[str]:
    """The supplied groups both splits hold, sorted: none in a split `prepare` wrote."""
    return sorted(
        {row.group for row in train if row.group is not None}
        & {row.group for row in heldout if row.group is not None}
    )


def refuse_shared_rows(
    train: Sequence[LabelledImage], heldout: Sequence[LabelledImage], where: str
) -> None:
    """Raise when a picture or a supplied group is in both splits: the held-out
    accuracy would score what the model was trained on."""
    if both := pictures_in_both(train, heldout):
        raise EmbeddingTuneError(
            f"{where}: {len(both)} picture(s) are in both training and held-out "
            f"(sha256 {', '.join(both[:3])})"
        )
    if shared := groups_in_both(train, heldout):
        raise EmbeddingTuneError(
            f"{where}: {len(shared)} supplied group(s) are in both training and held-out "
            f"({', '.join(map(repr, shared[:3]))})"
        )


def labels_for(decision: Decision, train: Sequence[_Labelled]) -> tuple[str, ...]:
    """The decision's ids, sorted, once every one of them has a training row."""
    labels = tuple(sorted(decision.ids))
    if len(labels) < 2:
        raise EmbeddingTuneError(
            f"the decision has {len(labels)} option(s); a classifier head needs at least two"
        )
    counts = dict.fromkeys(labels, 0)
    for row in train:
        counts[row.label] += 1
    missing = [label for label, n in counts.items() if n == 0]
    if missing:
        raise EmbeddingTuneError(
            f"{len(missing)} option(s) have no training row: {', '.join(map(repr, missing[:12]))}"
            f"{' and more' if len(missing) > 12 else ''}. The recipe's head has one output per "
            "option, and an option with no row is never taught"
        )
    return labels


# ---------------------------------------------------------------------------
# The request, the record and the result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingTuneRequest:
    """One embedding fine-tune. Everything not here is `RECIPE`."""

    output_dir: Path
    data: Path | None = None
    heldout: Path | None = None
    decision: Path | None = None
    # A JSON object with a `tasks` list. Mutually exclusive with the three
    # single-question paths at the command line.
    tasks: Path | None = None
    model: str = EMBEDDING_MODEL
    # `None` is the pinned revision; any other is refused.
    revision: str | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    env: envs.StageEnv = envs.EMBED_TRAIN
    auto_provision: bool = True
    # Image splits only; a text split given it is refused once its rows are read.
    # Mirrored copies are the question's (`Decision.mirror`), not the run's.
    vision_tokens: int | None = None
    # `tune`'s own flags, each over the recipe's value when given (`overrides`). None is the
    # recipe's. `max_seq_length` is the text recipe's only: an image run is refused it.
    learning_rate: float | None = None
    batch_size: int | None = None
    epochs: int | None = None
    seed: int | None = None
    max_seq_length: int | None = None

    def __post_init__(self) -> None:
        # `True == 1` is not in VISION_TOKENS either.
        if self.vision_tokens is not None and self.vision_tokens not in VISION_TOKENS:
            raise EmbeddingTuneError(
                f"--vision-tokens {self.vision_tokens}: the image recipe takes one of "
                f"{', '.join(map(str, VISION_TOKENS))}"
            )
        for flag, value in (
            ("--epochs", self.epochs),
            ("--batch-size", self.batch_size),
            ("--max-seq-length", self.max_seq_length),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise EmbeddingTuneError(f"{flag} must be a positive whole number, got {value!r}")
        if self.learning_rate is not None:
            if (
                isinstance(self.learning_rate, bool)
                or not isinstance(self.learning_rate, int | float)
                or not (math.isfinite(self.learning_rate) and self.learning_rate > 0)
            ):
                raise EmbeddingTuneError(
                    f"--learning-rate must be a positive number, got {self.learning_rate!r}"
                )
            object.__setattr__(self, "learning_rate", float(self.learning_rate))
        # numpy's RandomState, which the image scripts seed, takes 0 to 2**32 - 1.
        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed <= MAX_SEED
        ):
            raise EmbeddingTuneError(
                f"--seed must be a whole number from 0 to {MAX_SEED}, got {self.seed!r}"
            )
        if self.tasks is not None and self.max_seq_length is not None:
            raise EmbeddingTuneError(_IMAGE_MAX_SEQ_LENGTH)
        if self.tasks is None and (
            self.data is None or self.heldout is None or self.decision is None
        ):
            raise EmbeddingTuneError("an embedding run needs --data, --heldout and --decision")
        if self.tasks is not None and (
            self.data is not None or self.heldout is not None or self.decision is not None
        ):
            raise EmbeddingTuneError("--tasks cannot be mixed with --data, --heldout or --decision")
        family = family_for(self.model)
        cap = family.max_input_tokens
        if self.max_seq_length is not None and cap is not None and self.max_seq_length > cap:
            raise EmbeddingTuneError(
                f"--max-seq-length {self.max_seq_length}: {family.model} has positions for "
                f"{cap} tokens"
            )
        if self.revision is not None and self.revision != family.revision:
            raise EmbeddingTuneError(
                f"revision {self.revision!r} is not {family.revision}, the revision the recipe "
                f"and convert were established on for {family.model}"
            )
        if self.tasks is not None and "image" not in family.modalities:
            raise EmbeddingTuneError(
                f"--tasks trains several image decisions; {family.model} takes "
                f"{' and '.join(family.modalities)} only (its config.json has no vision_config)"
            )
        if self.timeout_s < 1:
            raise EmbeddingTuneError(f"timeout_s must be at least 1, got {self.timeout_s}")
        if self.data is not None:
            object.__setattr__(self, "data", Path(self.data))
        if self.heldout is not None:
            object.__setattr__(self, "heldout", Path(self.heldout))
        if self.decision is not None:
            object.__setattr__(self, "decision", Path(self.decision))
        if self.tasks is not None:
            object.__setattr__(self, "tasks", Path(self.tasks))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))

    @property
    def family(self) -> EmbeddingFamily:
        return family_for(self.model)

    @property
    def pinned_revision(self) -> str:
        return self.family.revision

    @property
    def recipe(self) -> Recipe:
        """The text recipe this request's model trains with (`recipe_for`), with `overrides`."""
        return replace(recipe_for(self.family), **self.overrides)

    @property
    def image_recipe(self) -> ImageRecipe:
        """The image recipe (`MULTITASK_IMAGE_RECIPE` for `--tasks`), with `overrides`."""
        base = MULTITASK_IMAGE_RECIPE if self.tasks is not None else IMAGE_RECIPE
        # `max_seq_length` is not the image recipe's: a run given it is refused once its rows
        # are read, and a report written before that still names the image recipe.
        return replace(base, **{k: v for k, v in self.overrides.items() if k != "max_seq_length"})

    @property
    def overrides(self) -> dict[str, Any]:
        """The recipe values `tune`'s flags gave; nothing when none was given."""
        given = {
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "seed": self.seed,
            "max_seq_length": self.max_seq_length,
        }
        return {name: value for name, value in given.items() if value is not None}

    @property
    def model_dir(self) -> Path:
        """The SentenceTransformer directory: what `convert` is pointed at."""
        return self.output_dir / "model"

    def spec(
        self,
        *,
        labels: Sequence[str],
        train_rows: Path,
        heldout_rows: Path,
        metrics_out: Path,
        device: str | None,
    ) -> dict[str, Any]:
        """What the script reads. `labels` are sorted; the head's output i is labels[i].

        EmbeddingGemma 2's spec is the one written before other families existed; an exported
        family's adds what its own files say the loaded model must be (`MODULES_REFUSAL_SOURCE`).
        """
        family = self.family
        spec: dict[str, Any] = {
            "model": self.model,
            "revision": self.pinned_revision,
            "model_type": family.model_type,
            "prompt_name": family.prompt_name,
            "prefix": DECIDER_PREFIX,
            "labels": list(labels),
            "train_rows": str(train_rows),
            "heldout_rows": str(heldout_rows),
            "recipe": self.recipe.as_dict(),
            "device": device,
            "model_dir": str(self.model_dir),
            "metrics_out": str(metrics_out),
        }
        if family.exported:
            spec |= {
                "modules": ["Transformer", "Pooling"] + (["Normalize"] if family.normalize else []),
                "pooling": family.pooling,
            }
        return spec

    @property
    def text_script(self) -> tuple[str, str]:
        """The text training script's file name and source for this request's model."""
        if self.family.exported:
            return "embed_train_script.py", _ENCODER_TRAIN_SCRIPT
        return "embed_train_script.py", _EMBED_TRAIN_SCRIPT

    @property
    def image_cache_dir(self) -> Path:
        return self.output_dir / IMAGE_CACHE_DIR

    def image_spec(
        self,
        *,
        labels: Sequence[str],
        mirror: bool,
        swaps: Sequence[tuple[str, str]],
        train_rows: Path,
        heldout_rows: Path,
        metrics_out: Path,
        device: str | None,
    ) -> dict[str, Any]:
        """What the image script reads. `labels` are sorted; the head's output i is labels[i]."""
        if self.vision_tokens is None:
            raise EmbeddingTuneError("an image run needs its vision tokens per image")
        return {
            "model": self.model,
            "revision": self.pinned_revision,
            "model_type": EMBEDDING_MODEL_TYPE,
            "prefix": IMAGE_PREFIX,
            "image_text": IMAGE_TOKEN_TEXT,
            "vision_tokens": self.vision_tokens,
            "mirror": mirror,
            "mirror_swap": [list(pair) for pair in swaps],
            "labels": list(labels),
            "train_rows": str(train_rows),
            "heldout_rows": str(heldout_rows),
            "recipe": self.image_recipe.as_dict(),
            "device": device,
            "model_dir": str(self.model_dir),
            "metrics_out": str(metrics_out),
            "cache_dir": str(self.image_cache_dir),
            "max_shard_size": IMAGE_MAX_SHARD_SIZE,
            # Part of the cache key: inputs cached by another litetune are not reused.
            "litetune_version": __version__,
        }

    def multitask_image_spec(
        self,
        *,
        tasks: Sequence[Mapping[str, Any]],
        metrics_out: Path,
        device: str | None,
    ) -> dict[str, Any]:
        """What the joint image script reads; task row files are already validated."""
        if self.vision_tokens is None:
            raise EmbeddingTuneError("a multi-task image run needs its vision tokens per image")
        return {
            "model": self.model,
            "revision": self.pinned_revision,
            "model_type": EMBEDDING_MODEL_TYPE,
            "prefix": IMAGE_PREFIX,
            "image_text": IMAGE_TOKEN_TEXT,
            "vision_tokens": self.vision_tokens,
            "tasks": [dict(task) for task in tasks],
            "recipe": self.image_recipe.as_dict(),
            "device": device,
            "model_dir": str(self.model_dir),
            "metrics_out": str(metrics_out),
            "cache_dir": str(self.image_cache_dir),
            "max_shard_size": IMAGE_MAX_SHARD_SIZE,
            "litetune_version": __version__,
        }

    def as_dict(self, modality: str = DEFAULT_MODALITY) -> dict[str, Any]:
        out: dict[str, Any] = {
            "direction": DIRECTION,
            "model": self.model,
            "revision": self.pinned_revision,
            "data": str(self.data) if self.data is not None else None,
            "heldout": str(self.heldout) if self.heldout is not None else None,
            "decision": str(self.decision) if self.decision is not None else None,
            "tasks": str(self.tasks) if self.tasks is not None else None,
            "output_dir": str(self.output_dir),
            "timeout_s": self.timeout_s,
            "recipe": (self.image_recipe if modality == "image" else self.recipe).as_dict(),
            "environment": {
                "name": self.env.name,
                "identity": self.env.identity,
                "requirements": envs.shown_requirements(self.env.requirements),
            },
        }
        if modality == "image":
            out |= {
                "modality": modality,
                "vision_tokens": self.vision_tokens,
            }
        return out


@dataclass(frozen=True)
class EmbeddingTaskRecord:
    """One classifier head recorded by a multi-task image tune."""

    name: str
    decision: Mapping[str, Any]
    decision_sha256: str
    labels: tuple[str, ...]
    rows: Mapping[str, int]
    train_sha256: str
    head_heldout_accuracy: float
    mirror: bool
    mirror_swap: tuple[tuple[str, str], ...]
    train_pictures_sha256: tuple[str, ...] = ()
    train_groups: tuple[str, ...] | None = None

    def as_dict(self) -> dict[str, Any]:
        out = {
            "name": self.name,
            "decision": dict(self.decision),
            "decision_sha256": self.decision_sha256,
            "labels": list(self.labels),
            "rows": dict(self.rows),
            "train_sha256": self.train_sha256,
            "train_pictures_sha256": list(self.train_pictures_sha256),
            "head_heldout_accuracy": self.head_heldout_accuracy,
            "mirror": self.mirror,
            "mirror_swap": [list(pair) for pair in self.mirror_swap],
        }
        if self.train_groups is not None:
            out["train_groups"] = list(self.train_groups)
        return out

    @classmethod
    def from_dict(cls, data: object, where: str) -> EmbeddingTaskRecord:
        if not isinstance(data, Mapping):
            raise ValueError(f"{where} is not an object")
        kinds: dict[str, type | tuple[type, ...]] = {
            "name": str,
            "decision": dict,
            "decision_sha256": str,
            "labels": list,
            "rows": dict,
            "train_sha256": str,
            "train_pictures_sha256": list,
            "head_heldout_accuracy": (int, float),
            "mirror": bool,
            "mirror_swap": list,
        }
        for key, kind in kinds.items():
            value = data.get(key)
            if not isinstance(value, kind) or (key != "mirror" and isinstance(value, bool)):
                raise ValueError(f"{where}: {key!r} is {value!r}, which is not a {kind}")
        if not data["name"]:
            raise ValueError(f"{where}: 'name' is empty")
        labels = data["labels"]
        if not all(isinstance(label, str) for label in labels) or len(set(labels)) != len(labels):
            raise ValueError(f"{where}: 'labels' must hold distinct strings")
        rows = data["rows"]
        if set(rows) != {"train", "heldout"} or not all(
            isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in rows.values()
        ):
            raise ValueError(f"{where}: 'rows' must give positive train and heldout counts")
        raw_swap = data["mirror_swap"]
        if not all(isinstance(pair, list) and len(pair) == 2 for pair in raw_swap):
            raise ValueError(f"{where}: 'mirror_swap' is not a list of pairs")
        swaps = tuple((pair[0], pair[1]) for pair in raw_swap)
        problem = _mirror_problem("image", data["mirror"], swaps, tuple(labels))
        if problem is not None:
            raise ValueError(f"{where}: {problem}")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", data["decision_sha256"]):
            raise ValueError(f"{where}: 'decision_sha256' is not a storage sha256")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", data["train_sha256"]):
            raise ValueError(f"{where}: 'train_sha256' is not a storage sha256")
        train_pictures = data["train_pictures_sha256"]
        if (
            not all(
                isinstance(digest, str) and _SHA256_HEX.fullmatch(digest)
                for digest in train_pictures
            )
            or len(set(train_pictures)) != len(train_pictures)
            or train_pictures != sorted(train_pictures)
        ):
            raise ValueError(f"{where}: 'train_pictures_sha256' must hold sorted distinct sha256s")
        train_groups = data.get("train_groups")
        if "train_groups" in data and (
            not isinstance(train_groups, list)
            or not train_groups
            or not all(isinstance(group, str) for group in train_groups)
            or len(set(train_groups)) != len(train_groups)
            or train_groups != sorted(train_groups)
        ):
            raise ValueError(f"{where}: 'train_groups' must hold sorted distinct strings")
        try:
            decision = decision_from(dict(data["decision"]), where)
        except DecisionError as exc:
            raise ValueError(str(exc)) from exc
        if decision.digest() != data["decision_sha256"]:
            raise ValueError(f"{where}: the decision digest is not its own")
        if tuple(sorted(decision.ids)) != tuple(labels):
            raise ValueError(f"{where}: 'labels' are not the decision's sorted options")
        return cls(
            name=data["name"],
            decision=dict(data["decision"]),
            decision_sha256=data["decision_sha256"],
            labels=tuple(labels),
            rows=dict(rows),
            train_sha256=data["train_sha256"],
            train_pictures_sha256=tuple(train_pictures),
            train_groups=tuple(train_groups) if isinstance(train_groups, list) else None,
            head_heldout_accuracy=float(data["head_heldout_accuracy"]),
            mirror=data["mirror"],
            mirror_swap=swaps,
        )


def single_decision_problem(
    decision: Mapping[str, Any], digest: str, labels: Sequence[str], where: str
) -> str | None:
    """Why a single-question record's decision cannot be measured, or `None`.

    `verify` refuses such a record before measuring, and `convert` before exporting:
    the decision is parsed, its digest is its own, it is a choice question without a
    `none_option`, and its options are the checkpoint's labels.
    """
    try:
        parsed = decision_from(dict(decision), where)
    except DecisionError as exc:
        return str(exc)
    if digest != parsed.digest():
        return (
            f"{where} records a decision whose digest is not its own: "
            f"{digest} against {parsed.digest()}"
        )
    if parsed.type != "choice" or parsed.none_option is not None:
        return (
            "the embedding decider is measured for a choice question without a none_option; "
            f"this decision is a {parsed.type} question"
            + (f" with none_option {parsed.none_option!r}" if parsed.none_option else "")
        )
    if sorted(labels) != sorted(parsed.ids):
        return f"the checkpoint's labels {list(labels)[:6]} are not the decision's options"
    return None


@dataclass(frozen=True)
class EmbeddingRecord:
    """`litetune.json` beside an embedding checkpoint: what `convert` and `verify` read."""

    base_model: str
    base_model_revision: str
    prompt_name: str
    prefix: str
    steps_done: int
    steps_planned: int
    seconds: float
    device: str
    dtype: str
    recipe: Mapping[str, Any]
    # Single-question fields. A multi-task image record leaves these at their
    # empty defaults and carries each value under `tasks` instead.
    labels: tuple[str, ...] = ()
    rows: Mapping[str, int] = field(default_factory=dict)
    head_heldout_accuracy: float = 0.0
    decision: Mapping[str, Any] = field(default_factory=dict)
    decision_sha256: str = ""
    # `storage.hash_file` of the training split tune read; `None` in a record
    # that does not carry it. `verify` compares it with the split it is given.
    train_sha256: str | None = None
    # `MODALITIES`: "text" for a record that does not carry the field.
    modality: str = DEFAULT_MODALITY
    # One of `VISION_TOKENS` for an image record; `None` for a text one.
    vision_tokens: int | None = None
    # Image records only: whether a flipped copy of every training image was
    # trained on, and the option pairs whose labels the copies exchanged.
    mirror: bool = False
    mirror_swap: tuple[tuple[str, str], ...] = ()
    # Image records only: per picture tuned on (its sha256), the soft tokens the
    # processor made of it within the `vision_tokens` budget. `verify` holds its
    # reference to the same counts.
    soft_tokens: Mapping[str, int] | None = None
    # Image records only: the bare sha256 of each `PROCESSOR_FILES` file `tune`
    # saved beside the checkpoint. `verify` prepares the pictures with the
    # reference's processor and refuses one whose files are not these.
    processor_sha256: Mapping[str, str] | None = None
    # Present only for a `--tasks` image tune. A single-question record keeps
    # the top-level question fields and omits this key.
    tasks: tuple[EmbeddingTaskRecord, ...] = ()

    def __post_init__(self) -> None:
        problem = (
            _modality_problem(self.modality, self.vision_tokens)
            or _mirror_problem(self.modality, self.mirror, self.mirror_swap, self.labels)
            or _soft_tokens_problem(self.modality, self.soft_tokens, self.vision_tokens)
            or _processor_problem(self.modality, self.processor_sha256)
        )
        if problem is not None:
            raise ValueError(problem)
        if self.tasks:
            if self.modality != "image":
                raise ValueError("'tasks' is for an image record")
            if (
                self.labels
                or self.rows
                or self.decision
                or self.decision_sha256
                or self.train_sha256
            ):
                raise ValueError("a multi-task record carries question fields only under 'tasks'")
            if self.mirror or self.mirror_swap:
                raise ValueError("a multi-task record carries mirror settings only under 'tasks'")
            names = [task.name for task in self.tasks]
            digests = [task.decision_sha256 for task in self.tasks]
            if len(set(names)) != len(names):
                raise ValueError(f"'tasks' repeats a name: {names!r}")
            if len(set(digests)) != len(digests):
                raise ValueError("'tasks' repeats a decision sha256")
        elif not self.labels or not self.rows or not self.decision_sha256:
            raise ValueError("a single-question record needs labels, rows and a decision")

    @property
    def is_image(self) -> bool:
        return self.modality == "image"

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "direction": DIRECTION,
            "base_model": self.base_model,
            "base_model_revision": self.base_model_revision,
            "prompt_name": self.prompt_name,
            "prefix": self.prefix,
            "steps_done": self.steps_done,
            "steps_planned": self.steps_planned,
            "seconds": self.seconds,
            "device": self.device,
            "dtype": self.dtype,
            "recipe": dict(self.recipe),
            "modality": self.modality,
            "vision_tokens": self.vision_tokens,
        }
        if self.tasks:
            out["tasks"] = [task.as_dict() for task in self.tasks]
        else:
            # Keep the original single-question key order and shape.
            out = {
                "direction": DIRECTION,
                "base_model": self.base_model,
                "base_model_revision": self.base_model_revision,
                "prompt_name": self.prompt_name,
                "prefix": self.prefix,
                "labels": list(self.labels),
                "rows": dict(self.rows),
                "steps_done": self.steps_done,
                "steps_planned": self.steps_planned,
                "seconds": self.seconds,
                "device": self.device,
                "dtype": self.dtype,
                "head_heldout_accuracy": self.head_heldout_accuracy,
                "recipe": dict(self.recipe),
                "decision": dict(self.decision),
                "decision_sha256": self.decision_sha256,
                "train_sha256": self.train_sha256,
                "modality": self.modality,
                "vision_tokens": self.vision_tokens,
            }
        # A text record is written as it was before images: it has no mirror.
        if self.is_image:
            if not self.tasks:
                out["mirror"] = self.mirror
                out["mirror_swap"] = [list(pair) for pair in self.mirror_swap]
            out["soft_tokens"] = dict(sorted((self.soft_tokens or {}).items()))
            out["processor_sha256"] = dict(sorted((self.processor_sha256 or {}).items()))
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str) -> EmbeddingRecord:
        """The record in `data`. Raises `ValueError` naming the field that is missing or wrong."""
        if data.get("direction") != DIRECTION:
            found = data.get("direction")
            raise ValueError(f"{where}: 'direction' is {found!r}, not {DIRECTION!r}")
        raw_tasks = data.get("tasks")
        multitask = "tasks" in data
        if multitask and (not isinstance(raw_tasks, list) or not raw_tasks):
            raise ValueError(f"{where}: 'tasks' is {raw_tasks!r}, not a non-empty list")
        kinds: dict[str, type | tuple[type, ...]] = {
            "base_model": str,
            "base_model_revision": str,
            "prompt_name": str,
            "prefix": str,
            "steps_done": int,
            "steps_planned": int,
            "seconds": (int, float),
            "device": str,
            "dtype": str,
            "recipe": dict,
        }
        if not multitask:
            kinds |= {
                "labels": list,
                "rows": dict,
                "head_heldout_accuracy": (int, float),
                "decision": dict,
                "decision_sha256": str,
            }
        for key, kind in kinds.items():
            value = data.get(key)
            # `bool` is an `int`; a record saying `true` for a count is not one.
            if not isinstance(value, kind) or isinstance(value, bool):
                raise ValueError(f"{where}: {key!r} is {value!r}, which is not a {kind}")
        labels = data.get("labels", [])
        if not all(isinstance(label, str) for label in labels):
            raise ValueError(f"{where}: 'labels' holds a label that is not a string: {labels!r}")
        if len(set(labels)) != len(labels):
            raise ValueError(f"{where}: 'labels' repeats a label: {labels!r}")
        rows = data.get("rows", {})
        for name, count in rows.items():
            if not isinstance(count, int) or isinstance(count, bool):
                raise ValueError(f"{where}: 'rows' has {name!r}: {count!r}, which is not an int")
        if data["steps_done"] > data["steps_planned"]:
            raise ValueError(
                f"{where}: 'steps_done' {data['steps_done']} is more than 'steps_planned' "
                f"{data['steps_planned']}"
            )
        train_sha256 = data.get("train_sha256")
        if train_sha256 is not None and not isinstance(train_sha256, str):
            raise ValueError(f"{where}: 'train_sha256' is {train_sha256!r}, which is not a str")
        modality = data.get("modality", DEFAULT_MODALITY)
        vision_tokens = data.get("vision_tokens")
        problem = _modality_problem(modality, vision_tokens)
        if problem is not None:
            raise ValueError(f"{where}: {problem}")
        mirror = data.get("mirror", False)
        raw_swap = data.get("mirror_swap", [])
        if not isinstance(raw_swap, list) or not all(
            isinstance(pair, list) and len(pair) == 2 for pair in raw_swap
        ):
            raise ValueError(f"{where}: 'mirror_swap' is {raw_swap!r}, not a list of pairs")
        mirror_swap = tuple((pair[0], pair[1]) for pair in raw_swap)
        problem = _mirror_problem(modality, mirror, mirror_swap, tuple(labels))
        if problem is not None:
            raise ValueError(f"{where}: {problem}")
        soft_tokens = data.get("soft_tokens")
        problem = _soft_tokens_problem(modality, soft_tokens, vision_tokens)
        if problem is not None:
            raise ValueError(f"{where}: {problem}")
        processor_sha256 = data.get("processor_sha256")
        problem = _processor_problem(modality, processor_sha256)
        if problem is not None:
            raise ValueError(f"{where}: {problem}")
        tasks = tuple(
            EmbeddingTaskRecord.from_dict(task, f"{where}: tasks[{i}]")
            for i, task in enumerate(raw_tasks or [])
        )
        return cls(
            base_model=data["base_model"],
            base_model_revision=data["base_model_revision"],
            prompt_name=data["prompt_name"],
            prefix=data["prefix"],
            labels=tuple(labels),
            rows=dict(rows),
            steps_done=data["steps_done"],
            steps_planned=data["steps_planned"],
            seconds=float(data["seconds"]),
            device=data["device"],
            dtype=data["dtype"],
            head_heldout_accuracy=float(data.get("head_heldout_accuracy", 0.0)),
            recipe=dict(data["recipe"]),
            decision=dict(data.get("decision", {})),
            decision_sha256=data.get("decision_sha256", ""),
            train_sha256=train_sha256,
            modality=modality,
            vision_tokens=vision_tokens,
            mirror=mirror,
            mirror_swap=mirror_swap,
            soft_tokens=dict(soft_tokens) if isinstance(soft_tokens, dict) else None,
            processor_sha256=(
                dict(processor_sha256) if isinstance(processor_sha256, dict) else None
            ),
            tasks=tasks,
        )


def _processor_problem(modality: object, processor_sha256: object) -> str | None:
    """Why `processor_sha256` is not a record's, or `None`: one digest per `PROCESSOR_FILES`."""
    if modality != "image":
        if processor_sha256 is not None:
            return (
                f"a {modality} record has no processor files, and this one gives "
                f"{processor_sha256!r}"
            )
        return None
    if not isinstance(processor_sha256, Mapping) or set(processor_sha256) != set(PROCESSOR_FILES):
        return (
            f"'processor_sha256' is {processor_sha256!r}; an image record gives the sha256 of "
            f"each of {', '.join(PROCESSOR_FILES)}"
        )
    for name, digest in processor_sha256.items():
        if not (isinstance(digest, str) and _SHA256_HEX.fullmatch(digest)):
            return f"'processor_sha256' gives {name} {digest!r}, which is not a sha256"
    return None


def processor_digests(model_dir: Path) -> dict[str, str]:
    """The bare sha256 of each `PROCESSOR_FILES` file in `model_dir`, by name."""
    return {name: _sha256_hex(Path(model_dir) / name) for name in PROCESSOR_FILES}


def _soft_tokens_problem(
    modality: object, soft_tokens: object, vision_tokens: object
) -> str | None:
    """Why `soft_tokens` is not a record's, or `None`: per picture a count within the budget."""
    if modality != "image":
        if soft_tokens is not None:
            return f"a {modality} record has no soft tokens, and this one gives {soft_tokens!r}"
        return None
    if not isinstance(soft_tokens, Mapping) or not soft_tokens:
        return f"'soft_tokens' is {soft_tokens!r}; an image record gives them per picture"
    budget = vision_tokens if isinstance(vision_tokens, int) else 0
    for sha, count in soft_tokens.items():
        if not (isinstance(sha, str) and _SHA256_HEX.fullmatch(sha)):
            return f"'soft_tokens' names {sha!r}, which is not a picture's sha256"
        if not isinstance(count, int) or isinstance(count, bool) or not 0 < count <= budget:
            return (
                f"'soft_tokens' gives {sha[:12]}… {count!r} soft tokens, not a count of 1 to the "
                f"budget of {vision_tokens}"
            )
    return None


def _mirror_problem(
    modality: object, mirror: object, mirror_swap: Sequence[tuple[object, object]], labels: object
) -> str | None:
    """Why `mirror` and `mirror_swap` are not a record's, or `None`."""
    if not isinstance(mirror, bool):
        return f"'mirror' is {mirror!r}, not true or false"
    if modality != "image" and (mirror or mirror_swap):
        return f"a {modality} record has no mirror, and this one says mirror {mirror!r}, swap " + (
            f"{[list(p) for p in mirror_swap]!r}"
        )
    if mirror_swap and not mirror:
        return "'mirror_swap' names pairs and 'mirror' is false: there were no copies to swap on"
    seen: list[object] = [label for pair in mirror_swap for label in pair]
    known = labels if isinstance(labels, tuple | list) else ()
    for label in seen:
        if not isinstance(label, str) or label not in known:
            return f"'mirror_swap' names {label!r}, which is not one of the record's labels"
    if len(set(seen)) != len(seen):
        return f"'mirror_swap' names a label twice: {[list(p) for p in mirror_swap]!r}"
    return None


def _modality_problem(modality: object, vision_tokens: object) -> str | None:
    """Why `modality` and `vision_tokens` are not a record's, or `None`."""
    if modality not in MODALITIES:
        return f"'modality' is {modality!r}, not one of {', '.join(MODALITIES)}"
    if modality == "image":
        # `70.0 == 70`, and is no token count. (`True` is an `int`, but neither 70 nor 140.)
        if not isinstance(vision_tokens, int) or vision_tokens not in VISION_TOKENS:
            return (
                f"'vision_tokens' is {vision_tokens!r}; an image record needs one of "
                f"{', '.join(map(str, VISION_TOKENS))}"
            )
    elif vision_tokens is not None:
        return f"'vision_tokens' is {vision_tokens!r} in a {modality} record, which has none"
    return None


def write_embedding_record(model_dir: Path, record: EmbeddingRecord) -> Path:
    path = Path(model_dir) / models.PROVENANCE_NAME
    path.write_text(json.dumps(record.as_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def read_embedding_record(model_dir: Path) -> EmbeddingRecord | None:
    """The embedding record beside `model_dir`; `None` when there is no record, or it is not one.

    "Not one" is a record without `"direction": "embedding"` -- every record an
    LLM `tune` writes. A record that says it is one and is malformed raises
    `ValueError`, and an unreadable one raises as `models.read_training_record`
    does.
    """
    read = models.read_training_record(str(model_dir))
    if read is None:
        return None
    data, sidecar = read
    if data.get("direction") != DIRECTION:
        return None
    return EmbeddingRecord.from_dict(data, str(sidecar))


def model_dir_hint(path: str | Path) -> str:
    """For a refusal naming `path`: the sentence that points at the model
    directory when `path` is `tune`'s output directory, whose `model/` holds the
    record; empty otherwise."""
    try:
        record = read_embedding_record(Path(path) / "model")
    except (OSError, ValueError):
        return ""
    if record is None:
        return ""
    return f"; {Path(path) / 'model'} is the model directory, where `tune` writes it"


@dataclass
class EmbeddingTuneResult:
    """What the run produced. `verified` is a property, and False."""

    request: EmbeddingTuneRequest
    checks: CheckSet
    # The id the output directory was claimed under (`owned.claim`); `None` for
    # a result no run made, whose report is written nowhere in that directory.
    run_id: str | None = field(default=None, kw_only=True)
    # What the split's rows are: "image" runs the image recipe.
    modality: str = DEFAULT_MODALITY
    labels: tuple[str, ...] = ()
    rows: dict[str, int] = field(default_factory=dict)
    trained_decision: Decision | None = None
    tasks: list[dict[str, Any]] = field(default_factory=list)
    record: EmbeddingRecord | None = None
    metrics: dict[str, Any] | None = None
    model_dir: Path | None = None
    device: str | None = None
    device_probe: envs.DeviceProbe | None = None
    host: dict[str, Any] | None = None
    mps_memory: devices.MpsMemory | None = None
    returncode: int | None = None
    seconds: float | None = None
    stderr: str = ""
    stdout_tail: str = ""
    limitations: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def ok(self) -> bool:
        return self.outcome is Outcome.PASSED

    @property
    def verified(self) -> bool:
        return False

    def limitation(self, text: str) -> None:
        if text not in self.limitations:
            self.limitations.append(text)

    def as_dict(self) -> dict[str, Any]:
        out = {
            "schema": EMBEDDING_TUNE_SCHEMA,
            "direction": DIRECTION,
            "verified": False,
            "unverified_reason": NOT_VERIFIED,
            "outcome": self.outcome.value,
            "decision": (
                self.trained_decision.as_dict() if self.trained_decision is not None else None
            ),
            "decision_sha256": (
                self.trained_decision.digest() if self.trained_decision is not None else None
            ),
            "labels": None if self.tasks else list(self.labels),
            "rows": None if self.tasks else dict(self.rows),
            "record": self.record.as_dict() if self.record is not None else None,
            "device": self.device,
            "device_probe": self.device_probe.as_dict() if self.device_probe else None,
            "host": self.host,
            "mps_memory": self.mps_memory.as_dict() if self.mps_memory else None,
            "request": self.request.as_dict(self.modality),
            "metrics": self.metrics,
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "returncode": self.returncode,
            "seconds": round(self.seconds, 3) if self.seconds is not None else None,
            "checks": self.checks.as_dict(),
            "stderr": self.stderr,
            "stdout_tail": self.stdout_tail,
            "limitations": list(self.limitations),
        }
        if self.tasks:
            out["tasks"] = list(self.tasks)
        # A text run's report is the one written before images existed.
        if self.modality == "image":
            out["modality"] = self.modality
            out["vision_tokens"] = self.request.vision_tokens
        return out


def write_report(result: EmbeddingTuneResult, path: Path | None = None) -> Path:
    """`tune.json`, written for a run that did not finish too."""
    # A NaN or infinite number, which `json.dumps` writes as no JSON, as a string.
    text = jsonfile.dumps(result.as_dict(), indent=2, default=str).encode("utf-8")
    return owned.write_report(result.request.output_dir, WRITTEN_NAMES, result.run_id, text, path)


def refuse_audio_rows(path: Path, what: str) -> None:
    """An embedding model hears no clip: a split with a row that gives one is refused, for `tune`
    and for `verify`, text and image splits alike, not embedded as its text or its picture."""
    from litetune.llm_audio import audio_rows_in

    try:
        unheard = audio_rows_in(path)
    except (OSError, UnicodeDecodeError) as exc:
        raise EmbeddingTuneError(f"the {what} split {path} could not be read: {exc}") from exc
    if unheard:
        raise EmbeddingTuneError(
            f"{unheard} row(s) of the {what} split {path} carry an 'audio', and no embedding "
            "model litetune tunes hears a clip; drop the 'audio' from those rows"
        )


def refuse_video_rows(path: Path, what: str) -> None:
    """An embedding model sees no video: a split with a row that gives one is refused, for `tune`
    and for `verify`, as `refuse_audio_rows` refuses a clip, not embedded as its text."""
    from litetune.llm_video import video_rows_in

    try:
        unseen = video_rows_in(path)
    except (OSError, UnicodeDecodeError) as exc:
        raise EmbeddingTuneError(f"the {what} split {path} could not be read: {exc}") from exc
    if unseen:
        raise EmbeddingTuneError(
            f"{unseen} row(s) of the {what} split {path} carry a 'video', and no embedding "
            "model litetune tunes sees a video; drop the 'video' from those rows"
        )


def _read_split(path: Path, decision: Decision, what: str) -> list[LabelledText]:
    if not path.is_file():
        raise EmbeddingTuneError(f"the {what} split {path} does not exist")
    try:
        rows = read_rows(path)
    except PrepareError as exc:
        raise EmbeddingTuneError(str(exc)) from exc
    refuse_audio_rows(path, what)
    refuse_video_rows(path, what)
    states = states_of(rows, decision, path)
    if not states:
        raise EmbeddingTuneError(f"the {what} split {path} has no rows")
    return states


@dataclass(frozen=True)
class _Checked:
    """A request whose decision and rows were read: what the run trains on."""

    decision: Decision
    modality: str
    train: Sequence[LabelledText | LabelledImage]
    heldout: Sequence[LabelledText | LabelledImage]
    labels: tuple[str, ...]
    # The decision's `mirror`: whether the training pictures get mirrored copies,
    # and which options exchange on them.
    mirror: bool = False
    swaps: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class _CheckedTask:
    name: str
    data: Path
    heldout: Path
    decision_path: Path
    checked: _Checked
    mirror: bool


def _check_tasks(request: EmbeddingTuneRequest) -> tuple[_CheckedTask, ...]:
    """Read every task and check it with the single-question checker, then across tasks."""
    assert request.tasks is not None
    try:
        raw = json.loads(request.tasks.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EmbeddingTuneError(f"{request.tasks}: could not read tasks JSON: {exc}") from exc
    if not isinstance(raw, dict) or set(raw) != {"tasks"} or not isinstance(raw["tasks"], list):
        raise EmbeddingTuneError(
            f"{request.tasks}: expected an object containing only a 'tasks' list"
        )
    if len(raw["tasks"]) < 2:
        raise EmbeddingTuneError(
            f"{request.tasks}: 'tasks' names {len(raw['tasks'])} question(s); --tasks trains two "
            "or more into one fine-tune. Train one with --data and --decision, the recipe "
            "measured for one question"
        )
    root = request.tasks.parent
    out: list[_CheckedTask] = []
    names: set[str] = set()
    digests: set[str] = set()
    allowed = {"name", "data", "decision"}
    for i, item in enumerate(raw["tasks"]):
        where = f"{request.tasks}: tasks[{i}]"
        if not isinstance(item, dict):
            raise EmbeddingTuneError(f"{where} is not an object")
        unknown = sorted(set(item) - allowed)
        missing = sorted({"name", "data", "decision"} - set(item))
        if unknown or missing:
            raise EmbeddingTuneError(f"{where}: unknown keys {unknown}, missing keys {missing}")
        if not isinstance(item["name"], str) or not item["name"]:
            raise EmbeddingTuneError(f"{where}: 'name' must be a non-empty string")
        if item["name"] in names:
            raise EmbeddingTuneError(f"{where}: task name {item['name']!r} is repeated")
        for key in ("data", "decision"):
            if not isinstance(item[key], str) or not item[key]:
                raise EmbeddingTuneError(f"{where}: {key!r} must be a non-empty path string")
        data = root / item["data"] if not Path(item["data"]).is_absolute() else Path(item["data"])
        decision_path = (
            root / item["decision"]
            if not Path(item["decision"]).is_absolute()
            else Path(item["decision"])
        )
        # Where prepare writes it, and where verify finds the decision beside it.
        heldout = data.parent / "heldout.jsonl"
        expected_decision = data.parent / "decision.json"
        if decision_path.resolve() != expected_decision.resolve():
            raise EmbeddingTuneError(
                f"{where}: 'decision' must be {expected_decision}, beside the task's data file; "
                "verify reads that path beside the held-out split"
            )
        if split_modality(data, "training") != "image":
            raise EmbeddingTuneError(f"{where}: --tasks accepts image rows only; {data} is text")
        single = replace(
            request,
            data=data,
            heldout=heldout,
            decision=decision_path,
            tasks=None,
        )
        checked = _check_request(single, where)
        digest = checked.decision.digest()
        if digest in digests:
            raise EmbeddingTuneError(
                f"{where}: decision sha256 {digest} is repeated; verify selects a task by it"
            )
        names.add(item["name"])
        digests.add(digest)
        out.append(
            _CheckedTask(item["name"], data, heldout, decision_path, checked, checked.mirror)
        )
    training_pictures = {
        row.sha256 for task in out for row in task.checked.train if isinstance(row, LabelledImage)
    }
    heldout_pictures = {
        row.sha256 for task in out for row in task.checked.heldout if isinstance(row, LabelledImage)
    }
    if leaked := sorted(training_pictures & heldout_pictures):
        raise EmbeddingTuneError(
            f"{request.tasks}: {len(leaked)} picture(s) are training pictures of one task and "
            f"held-out pictures of another (sha256 {', '.join(leaked[:3])})"
        )
    training_groups = {
        row.group
        for task in out
        for row in task.checked.train
        if isinstance(row, LabelledImage) and row.group is not None
    }
    heldout_groups = {
        row.group
        for task in out
        for row in task.checked.heldout
        if isinstance(row, LabelledImage) and row.group is not None
    }
    if leaked_groups := sorted(training_groups & heldout_groups):
        raise EmbeddingTuneError(
            f"{request.tasks}: {len(leaked_groups)} supplied group(s) are in training rows of one "
            f"task and held-out rows of another ({', '.join(map(repr, leaked_groups[:3]))})"
        )
    return tuple(out)


def _refuse_image_flags_for_text(request: EmbeddingTuneRequest) -> None:
    given = [
        flag for flag, value in (("--vision-tokens", request.vision_tokens is not None),) if value
    ]
    if given:
        raise EmbeddingTuneError(
            f"{', '.join(given)}: {request.data} is a text split, and these apply to an image "
            "split only (rows with an 'image')"
        )


def _refuse_heldout_modality(request: EmbeddingTuneRequest, modality: str) -> None:
    """Refuse a held-out split of another modality than training's, or with an image+prompt row.

    `split_modality` runs `prepare`'s image+prompt refusal on the held-out rows
    too: read as text, such a row would be scored with its picture dropped.
    """
    assert request.heldout is not None
    heldout_modality = split_modality(request.heldout, "held-out")
    if heldout_modality != modality:
        raise EmbeddingTuneError(
            f"the training split {request.data} is {modality} rows and the held-out split "
            f"{request.heldout} is {heldout_modality} rows; give the held-out split prepare "
            "wrote beside it"
        )


def _check_request(request: EmbeddingTuneRequest, where: str | None = None) -> _Checked:
    """The decision, both splits' rows and the labels. Raises `EmbeddingTuneError`.

    `where` names the task in a refusal of a picture or group in both splits.
    """
    assert request.decision is not None and request.data is not None and request.heldout is not None
    try:
        decision, _ = read_questions(request.decision)
    except DecisionError as exc:
        raise EmbeddingTuneError(str(exc)) from exc
    if decision.type != "choice":
        raise EmbeddingTuneError(
            f"the decision is a {decision.type} question; the embedding recipes train a choice "
            "question only: the text recipe was measured on that type, the image recipe follows "
            "the same rule, and it is the one flutter_edge_ai's embedding decider answers"
        )
    if decision.none_option is not None:
        raise EmbeddingTuneError(NONE_OPTION_REFUSED.format(none=decision.none_option))
    modality = split_modality(request.data, "training")
    if modality not in request.family.modalities:
        raise EmbeddingTuneError(
            f"{request.data} is {modality} rows, and {request.model} takes "
            f"{' and '.join(request.family.modalities)} only (its config.json at "
            f"{request.pinned_revision[:8]})"
        )
    if modality == "text":
        _refuse_image_flags_for_text(request)
        if decision.mirror is not None:
            raise EmbeddingTuneError(
                f"{request.decision} declares 'mirror', and {request.data} is a text split: a "
                "mirrored copy is a picture's"
            )
        _refuse_heldout_modality(request, modality)
        train = _read_split(request.data, decision, "training")
        heldout = _read_split(request.heldout, decision, "held-out")
        if both := texts_in_both(train, heldout):
            raise EmbeddingTuneError(
                f"{where or request.data}: {len(both)} text(s) are in both the training split "
                f"{request.data} and the held-out split {request.heldout} (sha256 of the text, "
                f"whitespace collapsed: {', '.join(both[:3])}); the held-out accuracy would score "
                "states the model was trained on. Split them with prepare"
            )
        return _Checked(decision, modality, train, heldout, labels_for(decision, train))
    if request.max_seq_length is not None:
        raise EmbeddingTuneError(f"{request.data} is an image split: {_IMAGE_MAX_SEQ_LENGTH}")
    if request.vision_tokens is None:
        raise EmbeddingTuneError(
            f"{request.data} is an image split, and needs --vision-tokens "
            f"({' or '.join(map(str, VISION_TOKENS))}): at most how many vision tokens an image "
            "becomes, the budget the application gives the runtime, flutter_edge_ai's "
            f"{VISION_TOKENS_SETTING.format(n='N')}, which is {APP_VISION_TOKENS} when the "
            "application does not set it. The model is tuned at that budget and embeds "
            "differently at another"
        )
    _refuse_heldout_modality(request, modality)
    images = read_image_split(request.data, decision, "training")
    held = read_image_split(request.heldout, decision, "held-out")
    refuse_shared_rows(images, held, where or str(request.data))
    return _Checked(
        decision,
        modality,
        images,
        held,
        labels_for(decision, images),
        mirror=decision.mirror is not None,
        swaps=decision.mirror or (),
    )


def _write_rows(path: Path, rows: Sequence[LabelledText | LabelledImage]) -> None:
    """The rows into the output directory `path` is in, through `owned`."""
    OWNED["write_owned"](
        path.parent,
        path,
        "".join(json.dumps(row.as_dict(), ensure_ascii=False) + "\n" for row in rows).encode(
            "utf-8"
        ),
    )


def _note_unmeasured_device(result: EmbeddingTuneResult, device: str) -> None:
    """Record as a limitation that `device` is not the one the recipe was measured on."""
    if result.modality == "image":
        if device not in IMAGE_RECIPE_DEVICES:
            result.limitation(
                f"this run trained on {device}; the runs the image recipe comes from trained on "
                f"{' and '.join(IMAGE_RECIPE_DEVICES)} only"
            )
        return
    measured = result.request.family.recipe_device
    if device != measured:
        section = MEASURED_SECTION[result.request.model]
        result.limitation(
            f"the recipe was measured in float32 on {DEVICE_NAMES.get(measured, measured)} only "
            f'(MEASUREMENTS.md, "{section}"); this run trained on '
            f"{device}, a device nothing measured the recipe on"
        )


def _image_checkpoint_problem(model_dir: Path) -> str | None:
    """Why an image run's checkpoint is not what convert and verify read, or `None`."""
    if not (model_dir / BASE_CHECKPOINT_FILE).is_file():
        return (
            f"training exited zero but wrote no {BASE_CHECKPOINT_FILE} into {model_dir}, the one "
            "file convert grafts from"
        )
    missing = [name for name in PROCESSOR_FILES if not (model_dir / name).is_file()]
    if missing:
        return (
            f"training exited zero but saved no {', '.join(missing)} into {model_dir}: the "
            "processor `verify` prepares the pictures with is not all there"
        )
    return None


def _finish(
    result: EmbeddingTuneResult, events: EventStream, check: Check, attempted: bool
) -> EmbeddingTuneResult:
    result.checks.add(check)
    events.check(check)
    events.stage_finished(result.outcome.value, attempted=attempted, direction=DIRECTION)
    return result


# What an embedding run writes at the top of its output directory (`owned`).
WRITTEN_NAMES = (
    "model",
    IMAGE_CACHE_DIR,
    "embed_*.py",
    "embed_*.json",
    "embed_*.jsonl",
    PROGRESS_FILE_NAME,
    "tune.json",
)


def run_embedding_tune(
    request: EmbeddingTuneRequest, events: EventStream | None = None
) -> EmbeddingTuneResult:
    """Fine-tune inside `request.env`. A refused request raises `EmbeddingTuneError`;
    everything that happens once the environment is involved is a check in the result.

    The output directory is claimed first (`owned.claim`): one this run may not write
    into is refused before anything is read. What the run wrote is recorded as it ends.
    """
    run_id, why = owned.claim(request.output_dir, WRITTEN_NAMES)
    if why is not None or run_id is None:
        raise EmbeddingTuneError(f"training was not attempted: {why}")
    try:
        result = _run_embedding_tune(request, events, run_id)
    except BaseException:
        # The run ended without a report: its folder is given back here (`owned.hold`).
        owned.release(request.output_dir, run_id)
        raise
    result.run_id = run_id
    out = request.output_dir
    if os.path.isfile(out / owned.MARKER):
        try:
            owned.record_outputs(out, WRITTEN_NAMES, run_id=run_id)
        except (OSError, ValueError) as exc:
            logger.exception("could not record what the run wrote into %s", out)
            result.limitations.append(
                f"what this run wrote into {out} could not be recorded in {owned.MARKER} "
                f"({type(exc).__name__}: {exc}); the next run there refuses what is unrecorded"
            )
    return result


def _run_embedding_tune(
    request: EmbeddingTuneRequest, events: EventStream | None, run_id: str
) -> EmbeddingTuneResult:
    """`run_embedding_tune`'s run, in a directory claimed under `run_id`."""
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)

    # -- the request and its rows, before the environment is touched --------
    checked_tasks = _check_tasks(request) if request.tasks is not None else ()
    checked = checked_tasks[0].checked if checked_tasks else _check_request(request)
    if not checked_tasks:
        assert (
            request.data is not None
            and request.heldout is not None
            and request.decision is not None
        )
    decision, train, heldout, labels = (
        checked.decision,
        checked.train,
        checked.heldout,
        checked.labels,
    )
    image = checked.modality == "image"
    train_source = checked_tasks[0].data if checked_tasks else request.data
    assert train_source is not None
    train_sha256 = hash_file(train_source)

    events.stage_started("train", model=request.model, direction=DIRECTION)
    result = EmbeddingTuneResult(
        request=request,
        checks=CheckSet(name=f"train:{request.model}:{DIRECTION}"),
        modality=checked.modality,
    )
    if checked_tasks:
        result.tasks = [
            {
                "name": task.name,
                "decision": task.checked.decision.as_dict(),
                "decision_sha256": task.checked.decision.digest(),
                "labels": list(task.checked.labels),
                "rows": {
                    "train": len(task.checked.train),
                    "heldout": len(task.checked.heldout),
                },
            }
            for task in checked_tasks
        ]
    else:
        result.trained_decision = decision
        result.labels = labels
        result.rows = {"train": len(train), "heldout": len(heldout)}
    result.limitation(NOT_VERIFIED)
    if image:
        result.limitation(IMAGE_RECIPE_UNMEASURED)
        if checked_tasks:
            result.limitation(IMAGE_MULTITASK_UNMEASURED)
            mirrored_tasks = checked_tasks
        else:
            assert (
                request.data is not None
                and request.heldout is not None
                and request.decision is not None
            )
            mirrored_tasks = (
                _CheckedTask(
                    "", request.data, request.heldout, request.decision, checked, checked.mirror
                ),
            )
        for task in mirrored_tasks:
            if not task.mirror:
                continue
            pairs = "; ".join(f"{a} and {b}" for a, b in task.checked.swaps)
            swapped = f" (the copies' labels exchanged: {pairs})"
            result.limitation(
                IMAGE_MIRROR_ASSUMES_SYMMETRY.format(swapped=swapped if task.checked.swaps else "")
            )
    if checked_tasks:
        rows_check = Check.passed(
            DATA_CHECK,
            f"{len(checked_tasks)} image tasks, every row and picture matching its decision and "
            "digest",
            observed={
                "modality": "image",
                "tasks": [
                    {
                        "name": task.name,
                        "rows": {
                            "train": len(task.checked.train),
                            "heldout": len(task.checked.heldout),
                        },
                        "labels": len(task.checked.labels),
                        "decision_sha256": task.checked.decision.digest(),
                    }
                    for task in checked_tasks
                ],
            },
        )
    else:
        rows_check = Check.passed(
            DATA_CHECK,
            f"{len(train)} training and {len(heldout)} held-out "
            f"{'image rows, every picture matching its digest,' if image else 'rows'} over "
            f"{len(labels)} options of {decision.question!r}, {decision.digest()[:23]}",
            observed={
                "rows": result.rows,
                "labels": len(labels),
                "sha256": decision.digest(),
            }
            | ({"modality": "image"} if image else {}),
        )
    result.checks.add(rows_check)
    events.check(rows_check)

    try:
        setting = devices.device_setting(os.environ)
    except devices.DeviceSettingError as exc:
        return _finish(
            result,
            events,
            Check.unchecked(DEVICE_CHECK, f"training was not attempted: {exc}"),
            attempted=False,
        )

    # -- the environment ---------------------------------------------------
    with guard(ENV_CHECK) as sink:
        if request.auto_provision:
            request.env.provision(events=events)
        if request.env.ready:
            sink.append(
                Check.passed(
                    ENV_CHECK,
                    f"{request.env.name} ({request.env.identity}) ready at {request.env.path}",
                    observed={
                        "name": request.env.name,
                        "identity": request.env.identity,
                        "requirements": envs.shown_requirements(request.env.requirements),
                    },
                )
            )
        else:
            sink.append(
                Check.unchecked(
                    ENV_CHECK,
                    f"environment {request.env.name!r} {request.env.unready_detail}",
                    observed={"name": request.env.name, "identity": request.env.identity},
                )
            )
    environment = result.checks.add(sink[0])
    events.check(environment)
    if not environment.conclusive:
        result.limitation(f"training was not attempted: {environment.detail}")
        events.stage_finished(result.outcome.value, attempted=False, direction=DIRECTION)
        return result

    # -- the device --------------------------------------------------------
    probe = devices.apply_device_setting(envs.resolve_device(request.env, events=events), setting)
    result.device = probe.device
    result.device_probe = probe
    if not probe.answered:
        result.limitation(
            f"{probe.detail}, so this run's device was not established before it started. The "
            "training script decided for itself and reports what it chose in its metrics"
        )
    elif probe.cuda_build_without_a_device or probe.cpu_on_macos:
        result.limitation(probe.detail)
    if probe.source == devices.DEVICE_VARIABLE:
        result.limitation(probe.detail)
        events.note(probe.detail, device=probe.device, source=probe.source)
    result.host = devices.host_record(probe)
    if probe.answered and probe.device is not None:
        _note_unmeasured_device(result, probe.device)

    child_env: dict[str, str] | None = None
    if probe.device == "mps":
        try:
            result.mps_memory = devices.prepare_mps(probe, os.environ)
        except devices.MpsMemoryRefused as exc:
            result.limitation(f"training was not attempted: {exc}")
            return _finish(
                result,
                events,
                Check.unchecked(
                    DEVICE_CHECK,
                    f"training was not attempted on mps: {exc}",
                    observed={"device": probe.device, "host": result.host},
                ),
                attempted=False,
            )
        child_env = result.mps_memory.child_env
        for text in result.mps_memory.limitations:
            result.limitation(text)
        events.note(
            result.mps_memory.summary(),
            **{k: v for k, v in result.mps_memory.variables.items() if v is not None},
        )

    # -- run it ------------------------------------------------------------
    # Through `owned` alone: no write follows a symlink there, and the
    # directory's record lists what was written.
    workspace = request.output_dir
    OWNED["make_owned_dir"](workspace, workspace)
    try:
        owned.write_marker(workspace, run_id)
    except (OSError, owned.RecordRefused) as exc:
        # Another run's marker, or one that does not read: a refusal, said in a line.
        raise EmbeddingTuneError(f"training was not attempted: {exc}") from None
    # A rerun replaces the model and metrics an earlier run recorded here rather
    # than saving over them file by file; the image cache is kept, keyed by what
    # it holds. Anything unrecorded was refused when the directory was claimed.
    replaced = owned.remove_recorded(
        workspace, WRITTEN_NAMES, ("model", "embed_metrics.json"), run_id=run_id
    )
    if replaced:
        result.limitations.append(
            f"replaced the outputs an earlier run recorded in {workspace} ({len(replaced)} "
            "entries under model/ and embed_metrics.json)"
        )
    if checked_tasks:
        script = workspace / MULTITASK_IMAGE_SCRIPT_NAME
        source = _EMBED_IMAGE_MULTITASK_SCRIPT
    elif image:
        script = workspace / IMAGE_SCRIPT_NAME
        source = _EMBED_IMAGE_SCRIPT
    else:
        name, source = request.text_script
        script = workspace / name
    OWNED["write_owned"](workspace, script, source.encode("utf-8"))
    metrics_out = workspace / "embed_metrics.json"
    spec_path = workspace / "embed_train_spec.json"
    if checked_tasks:
        task_specs = []
        for i, task in enumerate(checked_tasks):
            task_train = workspace / f"embed_task_{i}_train_rows.jsonl"
            task_heldout = workspace / f"embed_task_{i}_heldout_rows.jsonl"
            _write_rows(task_train, task.checked.train)
            _write_rows(task_heldout, task.checked.heldout)
            task_specs.append(
                {
                    "name": task.name,
                    "labels": list(task.checked.labels),
                    "train_rows": str(task_train),
                    "heldout_rows": str(task_heldout),
                    "mirror": task.mirror,
                    "mirror_swap": [list(pair) for pair in task.checked.swaps],
                }
            )
        spec = request.multitask_image_spec(
            tasks=task_specs, metrics_out=metrics_out, device=probe.device
        )
    else:
        train_rows = workspace / "embed_train_rows.jsonl"
        heldout_rows = workspace / "embed_heldout_rows.jsonl"
        _write_rows(train_rows, train)
        _write_rows(heldout_rows, heldout)
    if image and not checked_tasks:
        spec = request.image_spec(
            labels=labels,
            mirror=checked.mirror,
            swaps=checked.swaps,
            train_rows=train_rows,
            heldout_rows=heldout_rows,
            metrics_out=metrics_out,
            device=probe.device,
        )
    elif not checked_tasks:
        spec = request.spec(
            labels=labels,
            train_rows=train_rows,
            heldout_rows=heldout_rows,
            metrics_out=metrics_out,
            device=probe.device,
        )
    # Where the script appends progress while it trains (`litetune.progress`),
    # a previous attempt's records removed; None, and no progress, where they
    # cannot be.
    progress_path = workspace / PROGRESS_FILE_NAME
    progress_out = (
        fresh_progress_file(progress_path)
        if OWNED["link_below"](workspace, progress_path) is None
        else None
    )
    spec = {**spec, "progress_out": str(progress_out) if progress_out is not None else None}
    OWNED["write_owned"](workspace, spec_path, json.dumps(spec, indent=2).encode("utf-8"))
    # A previous attempt's metrics would be read as this one's.
    OWNED["unlink_owned"](workspace, metrics_out)
    # Likewise a previous run's record: if this run fails after the script
    # overwrote the weights, the old record would sit beside weights it does not describe.
    OWNED["unlink_owned"](workspace, request.model_dir / models.PROVENANCE_NAME)
    # The script saves into these; none may hold a link (`save_dir`).
    OWNED["save_dir"](workspace, request.model_dir)
    if image:
        OWNED["make_owned_dir"](workspace, request.output_dir / IMAGE_CACHE_DIR)

    events.note(
        (
            f"training {request.model} on {sum(len(task.checked.train) for task in checked_tasks)} "
            f"rows across {len(checked_tasks)} image tasks at most {request.vision_tokens} vision "
            "tokens each"
            if checked_tasks
            else (
                f"training {request.model} on {len(train)} "
                + (
                    f"image rows at most {request.vision_tokens} vision tokens each"
                    if image
                    else "rows"
                )
                + f", {len(labels)} options"
            )
        ),
        device=probe.device,
        dtype=RECIPE.dtype,
    )
    started = time.perf_counter()
    try:
        with ProgressWatcher(progress_out, events):
            proc = request.env.run(
                ["python", str(script), str(spec_path)], timeout=request.timeout_s, env=child_env
            )
    except subprocess.TimeoutExpired:
        result.seconds = time.perf_counter() - started
        logger.warning("embedding training timed out after %ss", request.timeout_s)
        return _finish(
            result,
            events,
            Check.unchecked(
                TRAINING_CHECK,
                f"no result after {request.timeout_s}s (timeout): the run did not finish, which "
                "says nothing about the recipe or the data",
                observed={"timeout_s": request.timeout_s},
            ),
            attempted=True,
        )
    except OSError as exc:
        logger.exception("could not start the embedding training script")
        result.seconds = time.perf_counter() - started
        return _finish(
            result,
            events,
            Check.unchecked(
                TRAINING_CHECK,
                f"the training script could not be started: {type(exc).__name__}: {exc}",
            ),
            attempted=False,
        )
    result.seconds = time.perf_counter() - started
    result.returncode = proc.returncode
    result.stderr = proc.stderr or ""
    result.stdout_tail = (proc.stdout or "")[-_STDOUT_TAIL:]

    metrics_error = ""
    if metrics_out.is_file():
        try:
            loaded = json.loads(metrics_out.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.exception("the embedding training wrote metrics that could not be read")
            metrics_error = f"{type(exc).__name__}: {exc}"
        else:
            if isinstance(loaded, dict):
                result.metrics = loaded
            else:
                metrics_error = f"{metrics_out} does not hold a JSON object"
    else:
        metrics_error = f"no metrics file at {metrics_out}"

    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        return _finish(
            result,
            events,
            Check.unchecked(
                TRAINING_CHECK,
                f"training was {reading.describe('the recipe or the data')}. "
                f"stderr: {_tail(result.stderr) or 'none'}",
                observed=reading.as_dict() | {"seconds": round(result.seconds, 3)},
            ),
            attempted=True,
        )
    if proc.returncode == REFUSED_EXIT and result.metrics and "refused" in result.metrics:
        return _finish(
            result,
            events,
            Check.failed(
                MODEL_CHECK,
                f"the training script refused the model: {result.metrics['refused']}",
                observed={"model": request.model, "revision": request.pinned_revision},
            ),
            attempted=True,
        )
    gpu_failure = _GPU_FAILURE_RE.search(result.stderr) if proc.returncode != 0 else None
    if gpu_failure is not None:
        return _finish(
            result,
            events,
            Check.unchecked(
                TRAINING_CHECK,
                f"training exited {proc.returncode} on a machine failure "
                f"({gpu_failure.group(0)}), which says nothing about the recipe or the data"
                f"{_mps_advice(result.stderr, result.mps_memory)}: "
                f"{_tail(result.stderr) or 'no stderr'}",
                observed={
                    "returncode": proc.returncode,
                    "matched": gpu_failure.group(0),
                    "device": probe.device,
                },
            ),
            attempted=True,
        )
    if proc.returncode != 0:
        return _finish(
            result,
            events,
            Check.failed(
                TRAINING_CHECK,
                f"training exited {proc.returncode}: {_tail(result.stderr) or 'no stderr'}",
                observed={"returncode": proc.returncode, "stderr_tail": _tail(result.stderr, 2000)},
            ),
            attempted=True,
        )
    if not (request.model_dir.is_dir() and any(request.model_dir.iterdir())):
        return _finish(
            result,
            events,
            Check.failed(
                TRAINING_CHECK,
                f"training exited zero but wrote no checkpoint into {request.model_dir}",
                observed={"model_dir": str(request.model_dir)},
            ),
            attempted=True,
        )
    if result.metrics is None:
        return _finish(
            result,
            events,
            Check.failed(
                TRAINING_CHECK,
                f"training exited zero and wrote a checkpoint, but no readable metrics "
                f"({metrics_error}), so what it trained cannot be recorded beside it",
                observed={"model_dir": str(request.model_dir)},
            ),
            attempted=True,
        )
    if result.mps_memory is not None:
        mismatch = devices.environment_mismatch(
            result.mps_memory, result.metrics.get("mps_environment"), "training script"
        )
        if mismatch is not None:
            result.limitation(mismatch)
    device_reported = result.metrics.get("device")
    if isinstance(device_reported, str):
        _note_unmeasured_device(result, device_reported)
    if (note := max_seq_length_note(request.max_seq_length)) is not None:
        result.limitation(note)
    if request.family.exported and not image:
        # sentence-transformers saved the tokenizer cut at the training length; the checkpoint
        # takes the model's own (`embedding_tokenizer`).
        cap = request.family.max_input_tokens
        assert cap is not None  # an exported family records its position table
        try:
            write_uncut(request.model_dir, request.model_dir, cap)
        except (TokenizerFileError, OSError) as exc:
            logger.exception("could not rewrite the checkpoint's tokenizer files")
            return _finish(
                result,
                events,
                Check.failed(
                    TRAINING_CHECK,
                    f"training saved tokenizer files in {request.model_dir} that could not be "
                    f"written uncut: {exc}",
                ),
                attempted=True,
            )

    if image and (problem := _image_checkpoint_problem(request.model_dir)) is not None:
        return _finish(
            result,
            events,
            Check.failed(
                TRAINING_CHECK,
                problem,
                observed={"saved_files": sorted(p.name for p in request.model_dir.iterdir())},
            ),
            attempted=True,
        )
    image_fields: dict[str, Any] = {}
    record_metrics = result.metrics
    task_record_fields: list[dict[str, Any]] = []
    if checked_tasks:
        raw_task_metrics = result.metrics.get("tasks")
        if not isinstance(raw_task_metrics, list) or len(raw_task_metrics) != len(checked_tasks):
            return _finish(
                result,
                events,
                Check.failed(
                    TRAINING_CHECK,
                    "the training script's metrics do not hold one result for each task",
                ),
                attempted=True,
            )
        for task, metrics in zip(checked_tasks, raw_task_metrics, strict=True):
            if not isinstance(metrics, dict) or metrics.get("name") != task.name:
                return _finish(
                    result,
                    events,
                    Check.failed(
                        TRAINING_CHECK,
                        f"the training script did not report task {task.name!r} in order",
                    ),
                    attempted=True,
                )
            task_record_fields.append(
                {
                    "name": task.name,
                    "decision": task.checked.decision.as_dict(),
                    "decision_sha256": task.checked.decision.digest(),
                    "labels": metrics.get("labels"),
                    "rows": metrics.get("rows"),
                    "train_sha256": hash_file(task.data),
                    "train_pictures_sha256": sorted(
                        {row.sha256 for row in task.checked.train if isinstance(row, LabelledImage)}
                    ),
                    **(
                        {"train_groups": groups}
                        if (
                            groups := sorted(
                                {
                                    row.group
                                    for row in task.checked.train
                                    if isinstance(row, LabelledImage) and row.group is not None
                                }
                            )
                        )
                        else {}
                    ),
                    "head_heldout_accuracy": metrics.get("head_heldout_accuracy"),
                    "mirror": metrics.get("mirror"),
                    "mirror_swap": metrics.get("mirror_swap"),
                }
            )
        first_metrics = raw_task_metrics[0]
        assert isinstance(first_metrics, dict)
        record_metrics = result.metrics | {
            "labels": first_metrics.get("labels"),
            "rows": first_metrics.get("rows"),
            "head_heldout_accuracy": first_metrics.get("head_heldout_accuracy"),
            "mirror": first_metrics.get("mirror"),
            "mirror_swap": first_metrics.get("mirror_swap"),
        }
    if image:
        try:
            processor_sha256 = processor_digests(request.model_dir)
        except OSError as exc:
            logger.exception("could not hash the saved processor files")
            return _finish(
                result,
                events,
                Check.failed(
                    TRAINING_CHECK,
                    f"the processor files saved in {request.model_dir} could not be read: {exc}",
                ),
                attempted=True,
            )
        image_fields = {
            "processor_sha256": processor_sha256,
            "modality": "image",
            "vision_tokens": record_metrics.get("vision_tokens"),
            "soft_tokens": record_metrics.get("soft_tokens_per_image"),
            **({"tasks": task_record_fields} if checked_tasks else {}),
        }
        if not checked_tasks:
            image_fields |= {
                "mirror": record_metrics.get("mirror"),
                "mirror_swap": record_metrics.get("mirror_swap"),
            }
    common_record = {
        "direction": DIRECTION,
        "base_model": request.model,
        "base_model_revision": request.pinned_revision,
        "prompt_name": IMAGE_PROMPT_NAME if image else request.family.prompt_name,
        "prefix": record_metrics.get("prefix"),
        "steps_done": record_metrics.get("steps_done"),
        "steps_planned": record_metrics.get("steps_planned"),
        "seconds": record_metrics.get("train_seconds"),
        "device": record_metrics.get("device"),
        "dtype": record_metrics.get("dtype"),
        "recipe": (request.image_recipe if image else request.recipe).as_dict(),
    }
    single_record = (
        {}
        if checked_tasks
        else {
            "labels": list(record_metrics.get("labels") or ()),
            "rows": record_metrics.get("rows"),
            "head_heldout_accuracy": record_metrics.get("head_heldout_accuracy"),
            "decision": decision.as_dict(),
            "decision_sha256": decision.digest(),
            "train_sha256": train_sha256,
        }
    )
    try:
        record = EmbeddingRecord.from_dict(
            common_record | single_record | image_fields,
            str(metrics_out),
        )
    except ValueError as exc:
        logger.exception("the embedding training's metrics are incomplete")
        return _finish(
            result,
            events,
            Check.failed(TRAINING_CHECK, f"the training script's metrics are incomplete: {exc}"),
            attempted=True,
        )
    prefix = IMAGE_PREFIX if image else DECIDER_PREFIX
    if (not checked_tasks and record.labels != labels) or record.prefix != prefix:
        return _finish(
            result,
            events,
            Check.failed(
                TRAINING_CHECK,
                f"the training script reports labels {list(record.labels)[:6]}… and prefix "
                f"{record.prefix!r}, not the {len(labels)} sorted options and "
                f"{prefix!r} it was given",
            ),
            attempted=True,
        )
    if checked_tasks:
        expected_tasks = [
            (
                task.name,
                task.checked.labels,
                {"train": len(task.checked.train), "heldout": len(task.checked.heldout)},
                task.mirror,
                task.checked.swaps,
            )
            for task in checked_tasks
        ]
        recorded_tasks = [
            (task.name, task.labels, dict(task.rows), task.mirror, task.mirror_swap)
            for task in record.tasks
        ]
        if recorded_tasks != expected_tasks:
            return _finish(
                result,
                events,
                Check.failed(
                    TRAINING_CHECK,
                    "the training script's per-task labels, rows or mirror settings differ from "
                    "the validated task specs",
                ),
                attempted=True,
            )
    # What this compares: the budget and the swaps the script echoes from the
    # spec it read, and whether it trained on mirrored items, which it reads
    # off the items themselves -- so a script that read another spec, or built
    # its items otherwise, does not have its checkpoint recorded as this run's.
    if (
        image
        and not checked_tasks
        and (record.vision_tokens, record.mirror, record.mirror_swap)
        != (
            request.vision_tokens,
            checked.mirror,
            checked.swaps,
        )
    ):
        return _finish(
            result,
            events,
            Check.failed(
                TRAINING_CHECK,
                f"the training script reports a budget of {record.vision_tokens} vision tokens, "
                f"mirrored items {record.mirror}, swaps {[list(p) for p in record.mirror_swap]}, "
                f"not the {request.vision_tokens}, {checked.mirror}, "
                f"{[list(p) for p in checked.swaps]} of the spec it was given",
            ),
            attempted=True,
        )
    if checked_tasks and record.vision_tokens != request.vision_tokens:
        # The per-task mirror settings are compared above; the budget is shared.
        return _finish(
            result,
            events,
            Check.failed(
                TRAINING_CHECK,
                f"the training script reports a budget of {record.vision_tokens} vision tokens, "
                f"not the {request.vision_tokens} of the spec it was given",
            ),
            attempted=True,
        )
    if image and record.soft_tokens is not None:
        all_rows = (
            tuple(
                row
                for task in checked_tasks
                for row in (*task.checked.train, *task.checked.heldout)
            )
            if checked_tasks
            else (*train, *heldout)
        )
        pictures = {row.sha256 for row in all_rows if isinstance(row, LabelledImage)}
        if set(record.soft_tokens) != pictures:
            return _finish(
                result,
                events,
                Check.failed(
                    TRAINING_CHECK,
                    f"the training script reports soft tokens for {len(record.soft_tokens)} "
                    f"pictures, which are not the {len(pictures)} pictures of the two splits; "
                    "`verify` could not hold its reference to them",
                ),
                attempted=True,
            )
    OWNED["write_owned"](
        request.output_dir,
        request.model_dir / models.PROVENANCE_NAME,
        (json.dumps(record.as_dict(), indent=2) + "\n").encode("utf-8"),
    )
    result.record = record
    result.model_dir = request.model_dir
    events.artifact(str(request.model_dir), name="model", verified=False)
    return _finish(
        result,
        events,
        Check.passed(
            TRAINING_CHECK,
            f"{record.steps_done} of {record.steps_planned} steps on {record.device} in "
            f"{record.seconds:.1f}s; "
            + (
                f"{len(record.tasks)} discarded heads scored on their held-out splits"
                if record.tasks
                else f"the discarded head scores {record.head_heldout_accuracy:.4f} on the "
                "held-out split"
            )
            + " — trained, not verified",
            observed={
                "model_dir": str(request.model_dir),
                "head_heldout_accuracy": (
                    {task.name: task.head_heldout_accuracy for task in record.tasks}
                    if record.tasks
                    else record.head_heldout_accuracy
                ),
                "verified": False,
            },
        ),
        attempted=True,
    )


def summarise(result: EmbeddingTuneResult) -> list[str]:
    if result.modality == "image":
        request = result.request
        described = f"on images at most {request.vision_tokens} vision tokens per image"
        if request.tasks is not None:
            described += ", multiple tasks"
        elif result.trained_decision is not None and result.trained_decision.mirror is not None:
            described += ", mirrored"
        lines = [
            f"outcome: {result.outcome.value}",
            f"  embedding fine-tune of {request.model} at {request.pinned_revision[:12]}, "
            + (
                ", ".join(f"{task['name']}={len(task['labels'])} options" for task in result.tasks)
                if result.tasks
                else f"{len(result.labels)} options"
            )
            + f", {described}; the app must give the runtime the "
            f"same budget ({VISION_TOKENS_SETTING.format(n=request.vision_tokens)}; "
            f"{APP_VISION_TOKENS} when it sets none)",
        ]
    else:
        lines = [
            f"outcome: {result.outcome.value}",
            f"  embedding fine-tune of {result.request.model} at "
            f"{result.request.pinned_revision[:12]}, {len(result.labels)} options, prefix "
            f"{DECIDER_PREFIX!r}",
        ]
    if result.record is not None:
        accuracy = (
            ", ".join(
                f"{task.name}={task.head_heldout_accuracy:.4f}" for task in result.record.tasks
            )
            if result.record.tasks
            else f"{result.record.head_heldout_accuracy:.4f}"
        )
        lines.append(
            f"  {result.record.steps_done}/{result.record.steps_planned} steps on "
            f"{result.record.device}; discarded head on held-out: {accuracy}"
        )
    if result.model_dir is not None:
        lines.append(f"  checkpoint {result.model_dir}")
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    return lines
