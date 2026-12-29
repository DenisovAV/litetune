"""Gemma 4 E2B fine-tuned on rows that carry a picture: what every stage shares.

A row is `{"prompt": <text>, "completion": <text>, "image": <path>}`, one user
turn whose content is the picture and then the text -- the order
flutter_edge_ai gives Gemma 4 (`multimodal_order.dart:35-46` at flutter_edge_ai
`503bc612`, images before the text) and the message shape its LiteRT-LM client
builds (`litert_lm_client.dart:2219-2245`: `{"type": "image", "blob":
base64(bytes)}` then `{"type": "text", ...}`, the bytes the caller gave).

**`prepare`** copies each picture into the split byte for byte, named by its
sha256, as it does for EmbeddingGemma 2's image rows (`images`), and writes the
digest into the row.

**`tune`** trains in `envs.TRAIN_VISION`. The prompt is rendered with the
template the converted bundle carries, not the checkpoint's: the checkpoint's
`chat_template.jinja` renders an image part as `<|image|>` and Google's bundle
template as `\\n\\n<|image|>\\n\\n` (a spike outside litetune, 2026-11-05, rendered
both; the runtime renders the bundle's). So `tune` fetches the template the
family's export rule names (`models._gemma4`, `--jinja_chat_template_override`),
trains on it, keeps it beside the checkpoint as `TEMPLATE_FILE`, and `convert`
hands that file to the exporter. The image goes through the checkpoint's own
processor at `VISION_TOKENS` soft tokens. Only the answer is supervised.

**`convert`** exports with litert-torch's `image_text_to_text` task and the
vision encoder (`EXPORT_FLAGS`), in `envs.EXPORT_VISION`, and reads the bundle
back: it must carry `VISION_SECTIONS`, `MAX_NUM_PATCHES`, and the template.

**`verify`** gives the reference the picture through the processor and the
same template, and the runtime the picture's bytes in the app's message shape.
The candidate's vision backend is decided by the vision encoder sections only:
it is given its requested text backend unless their constraints exclude it. A
CPU request is refused when the encoder allows only the GPU, because the GPU
safeguards belong to a GPU verify run. Adapter constraints are recorded and
left to LiteRT-LM.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from litetune import jsonfile, models
from litetune.fast_vlm_export import (
    INTERNVL3_FILE,
    INTERNVL3_SOURCE,
    SMOLVLM2_FILE,
    SMOLVLM2_SOURCE,
)
from litetune.lfm2_vl_export import EXTENSION_FILE, EXTENSION_SOURCE

# The family `models.RULES` calls google/gemma-4-E2B-it, and the one model this
# path trains: the family and size litetune trains on text, and the one the
# spike above ran.
IMAGE_FAMILY = "gemma-4-e2b"
IMAGE_MODEL = "google/gemma-4-E2B-it"

# The families whose rows with a picture are refused by name, as of
# `IMAGE_MODEL`'s family, rather than trained as their text: `IMAGE_FAMILY` alone.
# Nemotron 3.5 Bolt E2B, post-trained from `IMAGE_MODEL`, has a spec of its own
# (`BOLT_E2B`).
IMAGE_FAMILIES = (IMAGE_FAMILY,)

# Soft tokens per picture, at most. `processor_config.json` at
# google/gemma-4-E2B-it 3e22461f gives `max_soft_tokens` 280; Google's bundle
# reports `Max Vision Token Budget: 280` (`litert-lm describe`, MEASUREMENTS.md
# *Gemma 4 E2B without its towers* bundle); and flutter_edge_ai_litertlm sets
# `max_num_images` and no vision-token budget (`litert_lm_client.dart:896-900`),
# so the bundle's applies. litert-torch's own default is 140
# (`model_ext/gemma4/vision_budgets.py`), which the export overrides.
VISION_TOKENS = 280
# Gemma 4 pools 3x3 patches into one soft token (`pooling_kernel_size` 3), and
# the bundle's metadata gives the budget as patches (`max_num_patches`).
PATCHES_PER_SOFT_TOKEN = 9
MAX_NUM_PATCHES = VISION_TOKENS * PATCHES_PER_SOFT_TOKEN

# Kept as source because the three consumers run in envs.RUNTIME, where the
# builder that reads a .litertlm header is installed: generation, the verify
# preflight, and EmbeddingGemma 2 image verification. One reader and one
# decision rule keep those paths from disagreeing about duplicate sections or
# about a CPU text run that would otherwise smuggle in GPU vision.
VISION_BACKEND_SOURCE = r'''
def bundle_vision_constraints(path):
    """Record constraints carried by vision sections, intersecting duplicates by type."""
    import io

    from litert_lm_builder import litertlm_peek

    header = litertlm_peek.read_litertlm_header(path, io.StringIO())
    listed = header.SectionMetadata()
    found = {}
    for index in range(listed.ObjectsLength() if listed else 0):
        section = listed.Objects(index)
        kind = litertlm_peek.get_model_type(section)
        if not kind:
            continue
        kind = str(kind).lower().removeprefix("tf_lite_")
        if kind not in ("vision_encoder", "vision_adapter"):
            continue
        for item_index in range(section.ItemsLength()):
            item = section.Items(item_index)
            if item is None:
                continue
            pair = litertlm_peek.kvp_to_dict(item)
            if pair.get("key") != "backend_constraint" or pair.get("value") is None:
                continue
            allowed = {part.strip().lower() for part in str(pair["value"]).split(",")}
            found[kind] = allowed if kind not in found else found[kind] & allowed
    return {kind: ",".join(sorted(allowed)) for kind, allowed in found.items()}


def choose_vision_backend(requested, constraints):
    """Choose from encoder constraints; report an adapter mismatch without enforcing it."""
    supported = {"cpu", "gpu"}
    common = set(supported)
    encoder = constraints.get("vision_encoder")
    if encoder is not None:
        common &= {part.strip().lower() for part in encoder.split(",")} & supported
    shown = "vision_encoder=%r" % encoder if encoder is not None else "no encoder constraint"
    if requested in common:
        chosen = requested
    elif requested == "cpu" and common == {"gpu"}:
        raise ValueError(
            "--backend cpu is not allowed by the vision encoder constraint %s; the encoder "
            "allows only gpu. Pass --backend gpu so its GPU safeguards apply" % shown
        )
    elif len(common) == 1:
        chosen = next(iter(common))
    else:
        raise ValueError(
            "the vision encoder sections leave no cpu or gpu backend they all allow: %s" % shown
        )

    reasons = []
    if chosen != requested:
        reasons.append(
            "--backend %s is not allowed by the vision encoder constraint %s; %s is the only "
            "cpu/gpu backend every constrained vision encoder section allows"
            % (requested, shown, chosen)
        )
    adapter = constraints.get("vision_adapter")
    if adapter is not None:
        adapter_allowed = {part.strip().lower() for part in adapter.split(",")}
        if chosen not in adapter_allowed:
            reasons.append(
                "the vision adapter constraint vision_adapter=%r excludes the %s vision backend "
                "given to the engine, but adapter constraints are recorded and left to "
                "LiteRT-LM: measured on one Mac with litert-lm 0.18.0: an EmbeddingGemma 2 "
                "file whose vision adapter is constrained to cpu ran with a GPU vision backend; "
                "which device the adapter used was not observed" % (adapter, chosen)
            )
    return chosen, "; ".join(reasons) or None
'''

# The placeholder both templates render for an image part, and the markers the
# processor puts around a picture's soft tokens (`tokenizer_config.json` at
# google/gemma-4-E2B-it 3e22461f: `boi_token "<|image>"`, `eoi_token "<image|>"`),
# which a bundle's Gemma 4 metadata must name as its start and end of image.
IMAGE_TOKEN = "<|image|>"
START_OF_IMAGE = "<|image>"
END_OF_IMAGE = "<image|>"
# The most tokens a picture adds to a row: its soft tokens and the two markers.
PICTURE_TOKENS = VISION_TOKENS + 2

# The sections a bundle that takes pictures carries, as `litert-lm-builder
# unpack` names their `model_type` (`tf_lite_` dropped): what litert-torch's
# vision export wrote in the spike, and what Google's E2B bundle carries.
VISION_SECTIONS = ("vision_encoder", "vision_adapter", "end_of_vision")

# The processor files `tune` records the digests of and `verify` checks: what
# the reference's `AutoProcessor` reads from the checkpoint.
PROCESSOR_FILES = (
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)

# The tensors a LoRA run on the text tower must leave as the base's, by their
# `state_dict` names in transformers 5.16.1's `Gemma4ForConditionalGeneration`:
# the vision and audio towers and their embedders, which sit beside
# `language_model` (`modeling_gemma4.py:2176-2190`), and the token embeddings,
# which hold the rows of the picture markers (`<|image>`, `<image|>`) and the
# audio ones (`llm_audio.START_OF_AUDIO`, `END_OF_AUDIO`) and which litetune
# adapts no projection of. `tune` hashes each before training and after the merge.
FROZEN_PREFIXES = (
    "model.vision_tower.",
    "model.embed_vision.",
    "model.audio_tower.",
    "model.embed_audio.",
    "model.language_model.embed_tokens.",
    "model.language_model.embed_tokens_per_layer.",
)

# The bundle template `tune` trains with, pinned: `chat_template.jinja` of
# litert-community/gemma-4-E2B-it-litert-lm at b3ca0d2f, the revision whose
# `gemma-4-E2B-it.litertlm` the spike and MEASUREMENTS.md read. Its bytes hash to
# `TEMPLATE_SHA256`, as did the file at ec14a837 (`main` on 2026-11-05, which
# litetune's own beans run fetched) and the template inside that bundle. A file
# with another digest is refused rather than trained on.
TEMPLATE_REVISION = "b3ca0d2f076785a8f4b2219ddbd2bdb99954eae1"
TEMPLATE_SHA256 = "02b3091acf53c0b722e3db0c7a1b4980363edcc2d85549dafa339ff5dbfff629"

# The bundle template `tune` trained with, kept beside the checkpoint.
TEMPLATE_FILE = "litetune_bundle_template.jinja"

# `litetune.json`'s key for an image checkpoint.
RECORD_KEY = "images"

# What `convert` adds for an image checkpoint, beside the template override.
EXPORT_FLAGS = (
    "--task=image_text_to_text",
    "--export_vision_encoder=True",
    f"--gemma4_vision_max_soft_tokens={VISION_TOKENS}",
)


# What `convert` adds for a checkpoint of a model that takes audio clips too
# (`PictureSpec.takes_audio`), whether it was trained on pictures or on audio clips: the
# vision and the audio encoder both, at the picture budget, so that the bundle takes
# everything the checkpoint takes (`lora_export.base_media_flags` exports a base with LoRA
# slots so). litert-torch 0.11.1 picks this task itself for a config with an `audio_config`
# (`model_ext/gemma4/extension.py:78-96`).
MULTIMODAL_EXPORT_FLAGS = (
    "--task=multimodal_lm",
    "--export_audio_encoder=True",
    "--export_vision_encoder=True",
    f"--gemma4_vision_max_soft_tokens={VISION_TOKENS}",
)


@dataclass(frozen=True)
class PictureSpec:
    """One model litetune trains on pictures, and what every stage holds it to.

    `GEMMA4_E2B` is the constants above, gathered; `LFM25_VL_450M`, `SMOLVLM2_500M` and
    `INTERNVL3_1B` are the others.
    The training and reference scripts carry Gemma 4 E2B's behaviour as their
    own: `script` holds what they do otherwise for another model, and is empty
    for Gemma 4 E2B, whose scripts' specs stay what they were.
    """

    # The family `models.RULES` calls the model, the model's id, and the name a
    # refusal calls the family by.
    family: str
    model: str
    name: str
    # Soft tokens per picture, at most; patches pooled into one; the placeholder the
    # template renders for an image part and the processor expands; the markers
    # around a picture's soft tokens, which the bundle's metadata must name.
    vision_tokens: int
    patches_per_soft_token: int
    image_token: str
    start_of_image: str
    end_of_image: str
    # The tensors the merge must leave as the base's (`FROZEN_PREFIXES`).
    frozen_prefixes: tuple[str, ...]
    # The bundle template `tune` trains with: `chat_template.jinja` of the repository
    # the family's export rule names (`tune.bundle_template_repo`), at the pinned
    # revision, refused unless its bytes hash to `template_sha256`.
    template_revision: str
    template_sha256: str
    # What `convert` adds for a checkpoint trained on pictures, beside the template.
    export_flags: tuple[str, ...]
    # The families whose rows with a picture are refused by name, as of `model`'s
    # (`IMAGE_FAMILIES`).
    refused_families: tuple[str, ...]
    # The sections a bundle that takes this model's pictures carries (`VISION_SECTIONS`).
    vision_sections: tuple[str, ...] = VISION_SECTIONS
    # The `llm_model_type` case whose image fields `convert` reads back from the bundle.
    bundle_model_type: str = "gemma4"
    # The image fields of that case the bundle must carry besides the markers and
    # `max_num_patches`, by their proto names; empty where none is read.
    bundle_image_fields: Mapping[str, Any] = field(default_factory=dict)
    # The rows the vision encoder must give, which are the adapter's: LiteRT-LM v0.21.0
    # copies only as many rows of the encoder's output as the adapter gives tokens
    # (`lfm2_vl_export`). `None` where `convert` reads no graph shape.
    encoder_rows: int | None = None
    # The litert-torch extension `convert` exports the vision tower with
    # (`lfm2_vl_export.EXTENSION_SOURCE`) and the file it is written to; `None`
    # where the exporter's own is used.
    vision_extension: str | None = None
    vision_extension_file: str | None = None
    # What the scripts do for this model in place of their built-in Gemma 4 E2B
    # behaviour: `processor_settings`, the image processor's attributes to set
    # (Gemma 4 E2B's is `max_soft_tokens`); `picture_size`, `[width, height]` a
    # picture is resized to, bilinear, before the processor; `image_token`, the
    # placeholder counted; `template_image`, what the bundle template renders for an
    # image part, which the processor's text gets `image_token` in place of;
    # `answer_prefix`, what the template puts between the turn's opening and the
    # answer, which the completion is tokenized after; `vision_module`, the attribute
    # of the loaded model that holds the vision tower. The class the checkpoint
    # loads with is its rule's (`models.ModelRules.auto_model`), for text rows as
    # for pictures.
    script: Mapping[str, Any] = field(default_factory=dict)
    # The bundle template's text, where it is no repository's `chat_template.jinja` and
    # `tune` writes it as given (`SMOLVLM2_500M`'s is packaged, the checkpoint's own
    # edited); `None` where `tune` fetches it. `template_source` then names where it is
    # from, for the record, in place of the rule's repository.
    template_text: str | None = None
    template_source: str | None = None
    # Whether the bundle's metadata names the markers and the patch budget
    # (`start_of_image`, `end_of_image`, `max_num_patches`): Gemma 4's and LFM2's types
    # do; `fast_vlm` names neither, and its template writes the markers.
    bundle_markers: bool = True
    # The tokens around a picture's soft tokens, which `picture_tokens` counts.
    marker_tokens: int = 2
    # Whether `convert`'s int4 GPTQ step calibrates the language model on the rows with their
    # picture (`int4_gptq.picture_rows`: the language model given `inputs_embeds`, the picture
    # spliced in by the model's own code, and for Gemma 4 the per-layer inputs its multimodal
    # model computes from the token ids beside them).
    gptq_pictures: bool = False
    # Whether the checkpoint takes audio clips too (its `config.json` has an `audio_config`),
    # and so `tune` trains rows with one and `convert` exports its audio encoder beside the
    # vision one (`llm_audio`): Gemma 4 E2B, E4B and Nemotron 3.5 Bolt E2B and E4B do;
    # Gemma 4 31B, whose `audio_config` is null, and the other picture models do not.
    takes_audio: bool = False

    @property
    def max_num_patches(self) -> int:
        return self.vision_tokens * self.patches_per_soft_token

    @property
    def picture_tokens(self) -> int:
        """The most tokens a picture adds to a row: its soft tokens and the markers."""
        return self.vision_tokens + self.marker_tokens


# Gemma 4 E2B, as this module's constants above describe it.
GEMMA4_E2B = PictureSpec(
    family=IMAGE_FAMILY,
    model=IMAGE_MODEL,
    name="Gemma 4",
    vision_tokens=VISION_TOKENS,
    patches_per_soft_token=PATCHES_PER_SOFT_TOKEN,
    image_token=IMAGE_TOKEN,
    start_of_image=START_OF_IMAGE,
    end_of_image=END_OF_IMAGE,
    frozen_prefixes=FROZEN_PREFIXES,
    template_revision=TEMPLATE_REVISION,
    template_sha256=TEMPLATE_SHA256,
    export_flags=MULTIMODAL_EXPORT_FLAGS,
    refused_families=IMAGE_FAMILIES,
    gptq_pictures=True,
    takes_audio=True,
)

# The other Gemma 4 checkpoints litetune trains on what they take. Their
# `processor_config.json` is Gemma 4 E2B's byte for byte (sha256 32bdf45d..., read at
# google/gemma-4-E4B-it 4ecc2ba6, gemma-4-31B-it 842da379,
# nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 a72c56a6 and -E4B-BF16 45cdd367), and so are the
# picture and audio token ids in `config.json` and the markers in `tokenizer_config.json`:
# the budget, pooling and markers above hold for each. E4B's and both Bolts' `vision_config`
# and `audio_config` are E2B's; only their text towers differ. 31B's `audio_config` is null:
# it takes pictures alone, through a vision tower of its own (hidden 1152, 27 layers), and its
# text tower has no per-layer embeddings, so its frozen tensors are the vision tower, its
# embedder and the token embeddings.
_GEMMA4_31B_FROZEN = (
    "model.vision_tower.",
    "model.embed_vision.",
    "model.language_model.embed_tokens.",
)

# litert-community/gemma-4-E4B-it-litert-lm at f254b5ba: its `chat_template.jinja` hashes to
# `TEMPLATE_SHA256`, as does the template inside its bundle. `TEMPLATE_REVISION` is a revision
# of the E2B repository only, and the E4B repository's `main` since 2026-12-14 carries a
# bundle whose own template is another (LiteRT-LM's `models/gemma4` pbtext, 5cdb725e...).
E4B_TEMPLATE_REVISION = "f254b5ba6e36f7d89cc7892e268e9877bc20f0a0"

# Gemma 4 31B's bundle template is the one its export rule packages
# (`models.GEMMA4_31B_TEMPLATE`): Google's 31B bundle repository publishes no template file.
GEMMA4_31B_TEMPLATE = (
    Path(models.packaged_template(models.GEMMA4_31B_TEMPLATE)).read_bytes().decode("utf-8")
)


def _gemma4_spec(
    family: str,
    model: str,
    name: str,
    template_revision: str,
    takes_audio: bool,
    frozen_prefixes: tuple[str, ...] = FROZEN_PREFIXES,
    template_text: str | None = None,
    template_source: str | None = None,
    template_sha256: str = TEMPLATE_SHA256,
) -> PictureSpec:
    """A Gemma 4 checkpoint other than E2B, with E2B's budget, markers and export flags."""
    return PictureSpec(
        family=family,
        model=model,
        name=name,
        vision_tokens=VISION_TOKENS,
        patches_per_soft_token=PATCHES_PER_SOFT_TOKEN,
        image_token=IMAGE_TOKEN,
        start_of_image=START_OF_IMAGE,
        end_of_image=END_OF_IMAGE,
        frozen_prefixes=frozen_prefixes,
        template_revision=template_revision,
        template_sha256=template_sha256,
        export_flags=MULTIMODAL_EXPORT_FLAGS if takes_audio else EXPORT_FLAGS,
        refused_families=(family,),
        template_text=template_text,
        template_source=template_source,
        gptq_pictures=True,
        takes_audio=takes_audio,
    )


GEMMA4_E4B = _gemma4_spec(
    "gemma-4-e4b", "google/gemma-4-E4B-it", "Gemma 4", E4B_TEMPLATE_REVISION, True
)
# Bolt's bundles carry Google's Gemma 4 template (`models._BOLT_TEMPLATE_LIMITATION`), from
# the repository its export rule names: E2B's for Bolt E2B, E4B's for Bolt E4B.
BOLT_E2B = _gemma4_spec(
    "nemotron-3.5-bolt-e2b",
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
    "Nemotron 3.5 Bolt",
    TEMPLATE_REVISION,
    True,
)
BOLT_E4B = _gemma4_spec(
    "nemotron-3.5-bolt-e4b",
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
    "Nemotron 3.5 Bolt",
    E4B_TEMPLATE_REVISION,
    True,
)
GEMMA4_31B = _gemma4_spec(
    "gemma-4-31b",
    "google/gemma-4-31B-it",
    "Gemma 4",
    # LiteRT-LM's tag v0.20.0, whose models/gemma4 template the packaged file edits
    # (`models.GEMMA4_31B_TEMPLATE`), as for LFM2.5-VL-450M.
    "95df4c2a932b4917ace66fcfef6c154e8d2a6699",
    False,
    frozen_prefixes=_GEMMA4_31B_FROZEN,
    template_text=GEMMA4_31B_TEMPLATE,
    template_source="google-ai-edge/LiteRT-LM",
    template_sha256="23c1b7acc706cf4a3f40b34a3dddf2e7ef0a8a5c8a0573269c6ab6fc3df0314f",
)

# The Gemma 4 checkpoints, E2B first.
GEMMA4_SPECS = (GEMMA4_E2B, GEMMA4_E4B, BOLT_E2B, BOLT_E4B, GEMMA4_31B)

# LiquidAI/LFM2.5-VL-450M at fc6221ca597f3315e4f82fc2df606783267b34ba, `main` since
# 2026-04-08 (the Hub's model API, read 2026-12-23) and the revision Google's
# litert-samples PR #590 builds its bundles from (`build_lfm2_5_vl.py`, `MODELS`).
#
# - One 512 x 512 picture, 1,024 patches of 16 x 16, pooled 2 x 2 into 256 soft
#   tokens: what LiteRT-LM v0.21.0's LFM2 processor gives a bundle whose metadata sets
#   `image_tensor_height`/`width` 512 (`lfm2_data_processor.cc:72-90`: one tile, no
#   splitting, resized straight, `stb_image_preprocessor.cc:443-470`), which `convert`
#   writes (`lfm2_vl_export`). The checkpoint's own processor splits a picture into
#   tiles by default (`processor_config.json`: `do_image_splitting` true), so `tune`
#   and the reference turn that off and resize to 512 x 512 first, as the runtime does.
# - `<image>` is the placeholder the template renders for an image part
#   (`chat_template.jinja`, `parse_content`); `<|image_start|>` and `<|image_end|>` are
#   the markers the processor puts around it (`tokenizer_config.json`), which Google's
#   `_int8_ekv2048` bundle names (notes/lfm25-ekv2048-metadata.pbtext in the spike).
# - The template is `LFM25_VL_TEMPLATE`, the one every LFM2.5-VL-450M bundle carries,
#   text rows' and pictures' alike (`models.LFM2_VL_CANONICAL_TEMPLATE`): LiteRT-LM
#   v0.20.0's LFM2 template with litetune's edits, sha256 below. A row with a picture
#   renders through it, prompt and ending, as it rendered through the checkpoint's own
#   `chat_template.jinja` (tests/fixtures/lfm2.5-vl-450m-fc6221c.chat_template.jinja,
#   sha256 309e586e...), which `tune` trained the pictures with before it
#   (tests/test_lfm_vl.py), so the picture runs measured with that one stand.
#   `convert` reads the bundle's template back as the exporter writes it
#   (`export.as_exporter_writes`), which leaves this one as it is.
# - Frozen: the SigLIP2 vision tower and the projector, which sit beside
#   `language_model` in `Lfm2VlModel` (transformers 5.27.1 `modeling_lfm2_vl.py`),
#   and the token embeddings, which hold the markers' rows.
LFM25_VL_TEMPLATE = models.canonical_template_text(models.LFM2_VL_CANONICAL_TEMPLATE)

LFM25_VL_450M = PictureSpec(
    family="lfm2.5-vl",
    model="LiquidAI/LFM2.5-VL-450M",
    name="LFM2.5-VL",
    vision_tokens=256,
    patches_per_soft_token=4,
    image_token="<image>",
    start_of_image="<|image_start|>",
    end_of_image="<|image_end|>",
    frozen_prefixes=(
        "model.vision_tower.",
        "model.multi_modal_projector.",
        "model.language_model.embed_tokens.",
    ),
    # LiteRT-LM's tag v0.20.0, whose models/lfm2/chat_template.jinja the template edits.
    template_revision="95df4c2a932b4917ace66fcfef6c154e8d2a6699",
    template_sha256="fbb9ec40043d6d8ef9b71e8ed3234881d2ee429386cf26d0d41d06ef8f7c67e2",
    export_flags=("--task=image_text_to_text", "--export_vision_encoder=True"),
    refused_families=("lfm2.5-vl",),
    # litert-torch 0.11.1's `lfm2_vl` extension exports no end-of-image graph
    # (`model_ext/lfm2_vl/extension.py`, `eoi_cls=None`), and Google's bundles carry
    # none (notes/litert-community-files.md in the spike, section 2).
    vision_sections=("vision_encoder", "vision_adapter"),
    bundle_model_type="lfm2",
    # As Google's `_int8_ekv2048` bundle sets them; mean, std and rescale are the
    # checkpoint's `processor_config.json` (`image_mean`, `image_std`, `rescale_factor`).
    bundle_image_fields={
        "patch_width": 16,
        "patch_height": 16,
        "pooling_kernel_size": 2,
        "image_tensor_height": 512,
        "image_tensor_width": 512,
        "normalization_mean": [0.5, 0.5, 0.5],
        "normalization_std": [0.5, 0.5, 0.5],
        "normalization_rescale_factor": 1.0 / 255.0,
    },
    encoder_rows=256,
    vision_extension=EXTENSION_SOURCE,
    vision_extension_file=EXTENSION_FILE,
    script={
        "processor_settings": {"do_image_splitting": False},
        "picture_size": [512, 512],
        "image_token": "<image>",
    },
    gptq_pictures=True,
    template_text=LFM25_VL_TEMPLATE,
    template_source="google-ai-edge/LiteRT-LM",
)

# The checkpoint's own chat template (`chat_template.json` of
# HuggingFaceTB/SmolVLM2-500M-Video-Instruct at 4cde9d20) with an image part written as
# its processor writes a picture around its soft tokens, `<image_soft_token>` where
# LiteRT-LM's FastVLM processor puts them, in place of `<image>`. litert-community's
# `SmolVLM2-500M.litertlm` (0243cfa30742) writes a picture the same way, and its template
# otherwise differs from the checkpoint's: no newline after `<end_of_utterance>`, a space
# before the text after a picture. Packaged as `models.SMOLVLM2_TEMPLATE_FILE`, which the
# family's text bundles carry too, so a text row renders as `tune` trains it.
SMOLVLM2_TEMPLATE = (
    Path(models.packaged_template(models.SMOLVLM2_TEMPLATE_FILE)).read_bytes().decode("utf-8")
)

# HuggingFaceTB/SmolVLM2-500M-Video-Instruct at 4cde9d208e19519c36917aa170fffc7e381aa0ad.
#
# - One 512 x 512 picture, 1,024 patches of 16 x 16, shuffled 4 x 4 into 64 soft tokens of
#   12,288, projected to 960: what litert-community's bundle gives a picture
#   (`fast_vlm` at 512 x 512; notes/litert-community-files.md in the spike) and what
#   `fast_vlm_export` exports. LiteRT-LM v0.21.0's FastVLM processor resizes a picture
#   straight to 512 x 512 (`fastvlm_data_processor.cc:51-67`), so `tune` and the reference
#   resize it so, bilinear as for LFM2.5-VL-450M, and the checkpoint's processor runs with
#   neither splitting nor its own resize (`processor_config.json`: `do_image_splitting`
#   true, `size.longest_edge` 2048, `max_image_size.longest_edge` 512).
# - The bundle template is `SMOLVLM2_TEMPLATE`. It writes an image part as
#   `template_image`; the processor writes the picture `<image>` stands for as the same
#   markers around 64 `<image>` tokens, so `tune` and the reference give it the template's
#   rendering with `template_image` replaced by `<image>`.
# - Its generation prompt ends `Assistant:`, and it writes an answer in a turn as
#   `Assistant: <answer>`: the answer the model is trained to write after the prompt starts
#   with a space (`answer_prefix`).
# - Frozen: the vision tower and the connector, beside `text_model` in `SmolVLMModel`
#   (transformers 5.27.1 `modeling_smolvlm.py`), and the token embeddings.
SMOLVLM2_500M = PictureSpec(
    family="smolvlm2",
    model="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    name="SmolVLM2",
    vision_tokens=64,
    patches_per_soft_token=16,
    image_token="<image>",
    start_of_image="<fake_token_around_image><global-img>",
    end_of_image="<fake_token_around_image>",
    frozen_prefixes=(
        "model.vision_model.",
        "model.connector.",
        "model.text_model.embed_tokens.",
    ),
    template_revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
    template_sha256="14a2ec7e516f1486774641f628062aeee7de7943867ce7858fa8b7027d8bbd00",
    export_flags=("--task=image_text_to_text", "--export_vision_encoder=True"),
    refused_families=("smolvlm2",),
    vision_sections=("vision_encoder", "vision_adapter"),
    bundle_model_type="fast_vlm",
    bundle_image_fields={"image_tensor_height": 512, "image_tensor_width": 512},
    encoder_rows=64,
    vision_extension=SMOLVLM2_SOURCE,
    vision_extension_file=SMOLVLM2_FILE,
    script={
        "processor_settings": {"do_image_splitting": False, "do_resize": False},
        "picture_size": [512, 512],
        "image_token": "<image>",
        "template_image": (
            "<fake_token_around_image><global-img><image_soft_token><fake_token_around_image>"
        ),
        "answer_prefix": " ",
        "vision_module": "vision_model",
    },
    template_text=SMOLVLM2_TEMPLATE,
    template_source="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    bundle_markers=False,
    marker_tokens=3,
    gptq_pictures=True,
)

# The checkpoint's own chat template (`chat_template.jinja` of OpenGVLab/InternVL3-1B-hf at
# 014c0583) with an image part written as its processor writes a picture around its soft
# tokens, `<img><image_soft_token></img>`, `<image_soft_token>` where LiteRT-LM's FastVLM
# processor puts them, in place of `<IMG_CONTEXT>`. litert-community's `InternVL3-1B.litertlm`
# (11ebfbfb7673) writes a picture the same way, and its template otherwise differs from the
# checkpoint's: a default system turn in Chinese and no newline after the picture. Packaged as
# `models.INTERNVL3_TEMPLATE_FILE`, which the family's text bundles carry too.
INTERNVL3_TEMPLATE = (
    Path(models.packaged_template(models.INTERNVL3_TEMPLATE_FILE)).read_bytes().decode("utf-8")
)

# OpenGVLab/InternVL3-1B-hf at 014c0583a0d4bedf29fbe2dbff4f865eb998e171.
#
# - One 448 x 448 picture, 1,024 patches of 14 x 14, shuffled 2 x 2 into 256 soft tokens of
#   4,096, projected to 896: what litert-community's bundle gives a picture (`fast_vlm` at
#   448 x 448; notes/internvl-spike.md in the spike) and what `fast_vlm_export` exports.
#   LiteRT-LM v0.21.0's FastVLM processor resizes a picture straight to 448 x 448, so `tune`
#   and the reference resize it so, bilinear as for the other two, and the checkpoint's
#   processor runs with neither tiling nor its own resize (`preprocessor_config.json`:
#   `crop_to_patches` false, `size` 448 x 448, `resample` 3).
# - The bundle template is `INTERNVL3_TEMPLATE`. It writes an image part as
#   `template_image`; the processor writes the picture `<IMG_CONTEXT>` stands for as the
#   same markers around 256 `<IMG_CONTEXT>` tokens (`processing_internvl.py`), so `tune` and
#   the reference give it the template's rendering with `template_image` replaced by
#   `<IMG_CONTEXT>`.
# - Its generation prompt ends `<|im_start|>assistant\n` and an answer follows it directly.
# - Frozen: the vision tower and the projector, beside `language_model` in `InternVLModel`
#   (transformers 5.27.1 `modeling_internvl.py`), and the token embeddings.
INTERNVL3_1B = PictureSpec(
    family="internvl3",
    model="OpenGVLab/InternVL3-1B-hf",
    name="InternVL3",
    vision_tokens=256,
    patches_per_soft_token=4,
    image_token="<IMG_CONTEXT>",
    start_of_image="<img>",
    end_of_image="</img>",
    frozen_prefixes=(
        "model.vision_tower.",
        "model.multi_modal_projector.",
        "model.language_model.embed_tokens.",
    ),
    template_revision="014c0583a0d4bedf29fbe2dbff4f865eb998e171",
    template_sha256="0adce7294539e07ca41962349b32d5d62a8bac0e6b63878659d84f33995eb60c",
    export_flags=("--task=image_text_to_text", "--export_vision_encoder=True"),
    refused_families=("internvl3",),
    vision_sections=("vision_encoder", "vision_adapter"),
    bundle_model_type="fast_vlm",
    bundle_image_fields={"image_tensor_height": 448, "image_tensor_width": 448},
    encoder_rows=256,
    vision_extension=INTERNVL3_SOURCE,
    vision_extension_file=INTERNVL3_FILE,
    script={
        "processor_settings": {"crop_to_patches": False, "do_resize": False},
        "picture_size": [448, 448],
        "image_token": "<IMG_CONTEXT>",
        "template_image": "<img><image_soft_token></img>",
        "vision_module": "vision_tower",
    },
    template_text=INTERNVL3_TEMPLATE,
    template_source="OpenGVLab/InternVL3-1B-hf",
    bundle_markers=False,
    marker_tokens=2,
    gptq_pictures=True,
)

PICTURE_SPECS = (*GEMMA4_SPECS, LFM25_VL_450M, SMOLVLM2_500M, INTERNVL3_1B)


# `convert` adds no `backend_constraint` to the sections a picture runs
# through. Google's E2B bundle at b3ca0d2f constrains its vision adapter to the
# CPU (its unpacked TOML); litetune does not copy that constraint. litert-torch
# writes none, and the bundle then offers its vision sections to the GPU too.
VISION_CONSTRAINTS: dict[str, str] = {}

# The sampler a picture bundle declares is the exporter's. litert-torch 0.11.1 writes the
# checkpoint's for every model whose `generation_config` samples, and litetune takes it out
# of a text bundle (`ExportRequest.drops_sampler`), which then describes as
# `Sampler Temp 0.00, Top K 0, Top P 0.00`. For Gemma 4 pictures it stays: TOP_P, k 64,
# p 0.95, temperature 1.0
# (`_populate_sampler_params` in `core/litert_lm_builder.py`). An application that passes no sampler
# samples with either: flutter_edge_ai falls back to the bundle's, and for a
# bundle that has none to the Gemma 4 family default of the same values
# (flutter_edge_ai `sampling.dart`). The exporter's one way to make it greedy, a
# top_k of 1, writes GREEDY, which litert-lm 0.18.0 does not run: "UNIMPLEMENTED:
# Sampler type: 3 not implemented yet." on 300 of 300 rows (litetune's beans run,
# 2026-11-05). So litetune leaves the sampler as the exporter writes it.
#
# `verify` then sends this sampler in its place to any bundle whose own would
# sample or would not run (`sampler_replaced`): top_k 1, the one the spike measured with, so the
# comparison with the greedy float reference holds.
CANDIDATE_SAMPLER = {"top_k": 1, "top_p": 1.0, "temperature": 1.0, "seed": 0}


def sampler_note(sampler: Mapping[str, Any]) -> str:
    """What `convert` says about the sampler a bundle declares, as `verify` will treat it."""
    shown = ", ".join(f"{key} {value}" for key, value in sampler.items())
    if sampler.get("type") == UNRUN_GREEDY:
        return (
            f"the bundle declares a greedy sampler ({shown}), which litert-lm 0.18.0's CPU "
            "sampler does not implement: an application that passes no sampler of its own gets "
            "an error, and litetune's verify measures the bundle with top_k 1 in its place"
        )
    if sampler_samples(sampler):
        return (
            f"the bundle declares a sampler ({shown}): an application that passes no sampler of "
            "its own samples with it, and litetune's verify measures it with top_k 1 in its place"
        )
    return (
        f"the bundle declares a sampler ({shown}): an application that passes no sampler of its "
        "own decodes with it, and litetune's verify measures it so"
    )


# The sampler type a bundle may declare that is greedy and that litert-lm 0.18.0's
# CPU sampler does not run ("UNIMPLEMENTED: Sampler type: 3 not implemented yet.").
UNRUN_GREEDY = "GREEDY"


def sampler_replaced(sampler: Mapping[str, Any] | None) -> bool:
    """Whether `verify` sends top_k 1 in place of a bundle's declared sampler.

    It does unless the bundle declares none -- the runtime's own default, which
    litetune's text measurements run on -- or a TOP_P or TOP_K one with k 1,
    which picks the likeliest token: so for one that samples (`sampler_samples`)
    and for GREEDY, which 0.18.0 does not run.
    """
    if sampler is None:
        return False
    return not (sampler.get("type") in ("TOP_P", "TOP_K") and sampler.get("k") == 1)


def sampler_samples(sampler: Mapping[str, Any] | None) -> bool:
    """Whether a bundle's declared sampler samples: one `verify` replaces that is not GREEDY."""
    return sampler_replaced(sampler) and sampler is not None and sampler.get("type") != UNRUN_GREEDY


_SHA256 = re.compile(r"[0-9a-f]{64}")
_CHUNK = 1 << 20


class ImageRowError(ValueError):
    """A split's picture or audio rows cannot be read as the split `prepare` wrote."""


def named_model(model: str | None) -> str | None:
    """The id `model` stands for: the base its `litetune.json` names, else `model` itself.

    An unreadable record is read as none, as `is_image_model` always has.
    """
    if not model:
        return None
    try:
        read = models.read_training_record(str(model))
    except (OSError, ValueError):
        read = None
    named = read[0].get("base_model") if read is not None else model
    return named if isinstance(named, str) else None


def picture_spec_for(model: str | None) -> PictureSpec | None:
    """The `PICTURE_SPECS` entry whose model `model` is, by id or through its record; or `None`.

    The id itself and nothing else of its family: the template, processor and
    budget a spec holds are that checkpoint's, and another name the family's
    patterns match (a base checkpoint, a third party's copy) may have others.
    """
    named = named_model(model)
    if named is None:
        return None
    return spec_named(named)


def spec_named(name: str) -> PictureSpec | None:
    """The `PICTURE_SPECS` entry for the id `name`, read as a name alone (no record, no folder)."""
    return next((s for s in PICTURE_SPECS if name.casefold() == s.model.casefold()), None)


def is_image_model(model: str | None) -> bool:
    """Whether `model` is one litetune trains on pictures (`picture_spec_for`)."""
    return picture_spec_for(model) is not None


def image_family_spec(model: str | None) -> PictureSpec | None:
    """The spec of whose `refused_families` `model` is, by its rule's family; or `None`."""
    if not model:
        return None
    rules = models.identify(model)
    if rules is None:
        return None
    return next((s for s in PICTURE_SPECS if rules.family in s.refused_families), None)


def in_image_family(model: str | None) -> bool:
    """Whether `model` is of a family `is_image_model` takes one id of (`image_family_spec`)."""
    return image_family_spec(model) is not None


def has_image(obj: Mapping[str, Any]) -> bool:
    """Whether a row gives a picture: an `image` that is not null."""
    return obj.get("image") is not None


def sha256_hex(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


# The media a row may carry, as the key that names its file, and what a message says it
# is: a picture, an audio clip (Gemma 4 E2B and E4B, Nemotron 3.5 Bolt E2B and E4B) or a
# video (`llm_video.VIDEO_SPECS`), whose file is the manifest `prepare` wrote for it. A row
# carries one of them or none (`split_media`).
MEDIA = {"image": "picture", "audio": "audio clip", "video": "video"}

# What `split_media` reads unless asked for more: pictures, as it always has.
# Only a split for a model whose spec takes audio clips (Gemma 4 E2B and E4B,
# Nemotron 3.5 Bolt E2B and E4B) is read for audio clips too
# (`llm_audio.split_media_for`), so an `audio` column in any other split is not
# a medium.
PICTURE_MEDIA = ("image",)

# Why a row giving both a picture and an audio clip is refused (`both_media`).
BOTH_MEDIA = (
    "this row gives both a picture and an audio clip. litetune trains a row with one or the "
    "other: the one turn carrying both that litetune's measurements hold, a picture and a tone "
    "sent on phones through LiteRT-LM v0.18.0, was answered for the picture alone, by Google's "
    "own Gemma 4 bundles too (MEASUREMENTS.md, *Towers grafted into an SM8850 NPU bundle*)"
)


def _a(noun: str) -> str:
    return f"an {noun}" if noun[0] in "aeiou" else f"a {noun}"


def both_media(kinds: Sequence[str]) -> str:
    """Why a row giving more than one of `MEDIA` (`kinds`, in the split's order) is refused:
    `BOTH_MEDIA` for a picture and an audio clip, which litetune measured, and otherwise that
    a row is trained with one medium."""
    if set(kinds) == {"image", "audio"}:
        return BOTH_MEDIA
    given = " and ".join(_a(MEDIA[kind]) for kind in kinds)
    return (
        f"this row gives {given}. litetune trains a row with one of them, and has no rule for "
        "a turn that carries more than one; give each in a row of its own"
    )


@dataclass(frozen=True)
class MediaRef:
    """A split row's picture or audio clip: as the row names it, its digest, the file it resolves
    to, and which of `MEDIA` it is."""

    relative: str
    sha256: str
    file: Path
    kind: str = "image"

    def as_dict(self) -> dict[str, Any]:
        return {self.kind: self.relative, f"{self.kind}_sha256": self.sha256}


# What the picture path has always called a row's picture.
ImageRef = MediaRef


def _kinds_of(obj: Mapping[str, Any], media: Sequence[str]) -> list[str]:
    """Which of `media` a row gives: the keys it carries a value under."""
    return [key for key in media if obj.get(key) is not None]


def media_mix_problem(
    objects: Sequence[tuple[int, Mapping[str, Any]]], media: Sequence[str]
) -> tuple[int, str] | None:
    """The first row, by line, that gives more than one of `media` or another kind than the
    first row that gives one, and why; `None` when there is none.

    The one rule for rows of mixed media, for `split_media` and for `prepare`,
    which prefix the line themselves. Rows giving none of `media` are not its
    concern: whether a split may mix them with rows that do is the caller's.
    """
    for lineno, obj in objects:
        if len(kinds := _kinds_of(obj, media)) > 1:
            return lineno, both_media(kinds)
    first: tuple[int, str] | None = None
    for lineno, obj in objects:
        kinds = _kinds_of(obj, media)
        if not kinds:
            continue
        if first is None:
            first = (lineno, kinds[0])
        elif kinds[0] != first[1]:
            return lineno, (
                f"this row gives {_a(MEDIA[kinds[0]])}, and line {first[0]} "
                f"{_a(MEDIA[first[1]])}. A split carries one kind of media, and `prepare` reads "
                "a rows file of one kind; put the rows of each kind in a file of their own"
            )
    return None


def split_media(
    path: Path, limit: int | None = None, media: Sequence[str] = PICTURE_MEDIA
) -> tuple[MediaRef, ...] | None:
    """Each row's picture or audio clip, in row order, checked against its digest; `None` for
    text rows.

    The one reader of a split's media, for `tune` and for `verify`. `media` is
    what is read: pictures unless the caller names more, as it is for Gemma 4
    E2B's family (`llm_audio.split_media_for`); a key it does not name is not
    read at all. Refused, naming the row: what `media_mix_problem` refuses, a
    split mixing rows with and without media, a file that is not a relative
    path inside the split's directory once every link is resolved, a file that
    is not there, bytes whose sha256 is not the row's `<kind>_sha256` -- the
    file changed after `prepare` wrote it -- and a line that is not a JSON
    object. With `limit`, only the first `limit` rows are read, as
    `evaluate.load_split` reads them.
    """
    path = Path(path)
    root = path.parent.resolve()
    objects: list[tuple[int, dict[str, Any]]] = []
    for lineno, line in jsonfile.jsonl_lines(jsonfile.jsonl_text(path)):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ImageRowError(
                f"{path}:{lineno}: not valid JSON: {exc}{jsonfile.bare_return_hint(line)}"
            ) from exc
        if not isinstance(obj, dict):
            raise ImageRowError(f"{path}:{lineno}: not a JSON object")
        objects.append((lineno, obj))
        if limit is not None and len(objects) >= limit:
            break
    mixed = media_mix_problem(objects, media)
    if mixed is not None:
        raise ImageRowError(f"{path}:{mixed[0]}: {mixed[1]}")
    with_media = [(lineno, _kinds_of(obj, media)) for lineno, obj in objects]
    given = [(lineno, kinds[0]) for lineno, kinds in with_media if kinds]
    if not given:
        return None
    first_line, kind = given[0]
    noun = MEDIA[kind]
    if len(given) != len(objects):
        without = next(lineno for lineno, kinds in with_media if not kinds)
        # The words the picture path has always said, for pictures.
        rows = "image rows" if kind == "image" else f"rows with {_a(noun)}"
        raise ImageRowError(
            f"{path}:{without}: this row gives no {noun}, and line {first_line} does. A split "
            f"is all {rows} or all text rows; `prepare` writes one of the two"
        )
    digests: dict[Path, str] = {}
    out: list[MediaRef] = []
    for lineno, obj in objects:
        where = f"{path}:{lineno}"
        digest_key = f"{kind}_sha256"
        value, expected = obj.get(kind), obj.get(digest_key)
        if not isinstance(value, str) or not value:
            raise ImageRowError(f"{where}: '{kind}' must be the {noun}'s path in the split")
        if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
            raise ImageRowError(
                f"{where}: '{digest_key}' is {expected!r}, not a sha256. Use the split `prepare` "
                f"wrote, whose rows carry the digest of their {noun}"
            )
        relative = PurePosixPath(value)
        # `prepare` writes forward-slash paths relative to the split. A drive, an
        # anchor or a backslash is refused on every host, as `embedding_tune` does.
        absolute = relative.is_absolute() or bool(PureWindowsPath(value).anchor) or "\\" in value
        file = (root / relative).resolve()
        if absolute or not file.is_relative_to(root):
            raise ImageRowError(
                f"{where}: the {kind} {value!r} is not inside the split's directory {root}; "
                f"`prepare` copies every {noun} into it"
            )
        if not file.is_file():
            raise ImageRowError(f"{where}: the {kind} {value!r} does not exist ({file})")
        if file not in digests:
            digests[file] = sha256_hex(file)
        if digests[file] != expected:
            raise ImageRowError(
                f"{where}: the {kind} {value!r} hashes to {digests[file]}, not the {expected} its "
                f"row names; the {noun} changed after `prepare` wrote the split. Run prepare again"
            )
        out.append(MediaRef(value, expected, file, kind))
    return tuple(out)


def split_images(path: Path, limit: int | None = None) -> tuple[ImageRef, ...] | None:
    """Each row's picture (`split_media`, pictures alone); `None` for text rows."""
    return split_media(path, limit)


# The one key of `tokenizer_config.json` left out of its digest: `vocab_file`, a
# path `tune` writes for the exporter and `export.vocab_file_repair` repairs, in a
# copy, when the checkpoint has moved. It names where the SentencePiece model is, not
# how the processor reads a picture or a text.
UNHASHED_TOKENIZER_KEY = "vocab_file"


def processor_file_digest(file: Path) -> str:
    """A processor file's sha256; `tokenizer_config.json`'s without `UNHASHED_TOKENIZER_KEY`.

    `tune`'s script computes the same, by the same rule, for the record.
    """
    if file.name != "tokenizer_config.json":
        return sha256_hex(file)
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{file} holds {type(data).__name__} JSON, not an object")
    data.pop(UNHASHED_TOKENIZER_KEY, None)
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def processor_digests(model_dir: Path) -> dict[str, str | None]:
    """The digest of each `PROCESSOR_FILES` file in `model_dir`; `None` for one not there."""
    out: dict[str, str | None] = {}
    for name in PROCESSOR_FILES:
        file = Path(model_dir) / name
        out[name] = processor_file_digest(file) if file.is_file() else None
    return out


def image_record(reference: str | Path, base_model: str | None = None) -> dict[str, Any] | None:
    """The `images` record of a checkpoint `tune` trained on pictures; `None` for any other.

    Held to the spec of the model it is of (`checkpoint_spec`, with `base_model`, which is
    `--base-model`). Raises `ImageRowError` for a record that names one and is not one this
    reads, and lets `models.read_training_record`'s own errors through: an unreadable
    `litetune.json` is not a checkpoint without pictures.
    """
    read = models.read_training_record(str(reference))
    if read is None:
        return None
    record = read[0].get(RECORD_KEY)
    if record is None:
        return None
    base = read[0].get("base_model")
    if isinstance(base, str):
        spec = checkpoint_spec(base)
    else:
        spec = _spec_named(base_model) or GEMMA4_E2B
    problem = record_problem(record, spec)
    if problem is not None:
        if not isinstance(base, str) and _spec_named(base_model) is None:
            # Not `problem`: it is measured against Gemma 4's spec, a fallback for records
            # older than `base_model`, and would quote Gemma's settings to any other model.
            raise ImageRowError(
                f"{read[1]} names no base model, and its picture record is not "
                f"{GEMMA4_E2B.model}'s, the model a record without one is read as. "
                "Pass --base-model with the exact id of the model it was tuned from ("
                + ", ".join(s.model for s in PICTURE_SPECS)
                + ")"
            )
        raise ImageRowError(f"{read[1]}: {problem}")
    return dict(record)


def _spec_named(model: str | None) -> PictureSpec | None:
    """The `PICTURE_SPECS` entry whose model is `model` itself, by id alone."""
    if not model:
        return None
    return next((s for s in PICTURE_SPECS if model.casefold() == s.model.casefold()), None)


def checkpoint_spec(model: str | None, base_model: str | None = None) -> PictureSpec:
    """The spec a checkpoint's picture record is read against: its base's
    (`picture_spec_for`); for a checkpoint whose `litetune.json` names no base,
    the one `base_model` (`--base-model`) names by its exact id; and Gemma 4
    E2B's otherwise -- the one this path read every record against before it
    had a second."""
    spec = picture_spec_for(model)
    if spec is not None:
        return spec
    named = _spec_named(base_model)
    if named is not None and model:
        try:
            read = models.read_training_record(str(model))
        except (OSError, ValueError):
            read = None
        if read is not None and not isinstance(read[0].get("base_model"), str):
            return named
    return GEMMA4_E2B


def pinned_template_sha256(spec: PictureSpec) -> str:
    """The sha256 a record for `spec`'s model must carry.

    Gemma 4 E2B's is `TEMPLATE_SHA256`, read when asked: the audio path
    (`llm_audio.record_problem`) and `lora_export` read that constant, and a
    picture record is held to the same one they are.
    """
    return TEMPLATE_SHA256 if spec is GEMMA4_E2B else spec.template_sha256


def record_problem(record: Any, spec: PictureSpec = GEMMA4_E2B) -> str | None:
    """Why `record` is not an `images` record `tune` writes for `spec`'s model, or `None`."""
    if not isinstance(record, Mapping):
        return f"'{RECORD_KEY}' is {record!r}, not an object"
    if record.get("vision_tokens") != spec.vision_tokens:
        return (
            f"'{RECORD_KEY}.vision_tokens' is {record.get('vision_tokens')!r}; this litetune "
            f"trains and exports pictures at {spec.vision_tokens}"
        )
    template = record.get("template_sha256")
    pinned = pinned_template_sha256(spec)
    if template != pinned:
        return (
            f"'{RECORD_KEY}.template_sha256' is {template!r}; this litetune trains and exports "
            f"pictures with the template whose sha256 is {pinned} only"
        )
    frozen = record.get("frozen")
    problem = frozen_problem(frozen, spec.frozen_prefixes)
    if problem is not None:
        return f"'{RECORD_KEY}.frozen': {problem}"
    digests = record.get("processor_sha256")
    if not isinstance(digests, Mapping) or set(digests) != set(PROCESSOR_FILES):
        return (
            f"'{RECORD_KEY}.processor_sha256' is {digests!r}; it gives the sha256 of each of "
            f"{', '.join(PROCESSOR_FILES)}"
        )
    for name, digest in digests.items():
        if not (digest is None or (isinstance(digest, str) and _SHA256.fullmatch(digest))):
            return f"'{RECORD_KEY}.processor_sha256' gives {name} {digest!r}, not a sha256"
    return None


def frozen_problem(frozen: Any, prefixes: Sequence[str] = FROZEN_PREFIXES) -> str | None:
    """Why `frozen` does not show the merge left every tensor under `prefixes` alone, or `None`.

    `prefixes` are the spec's (`PictureSpec.frozen_prefixes`), Gemma 4 E2B's unless named.

    It must have compared at least one tensor under each prefix, and found none
    changed and none missing: a prefix that matched nothing checked nothing.
    """
    if not isinstance(frozen, Mapping):
        return f"{frozen!r} is no comparison of the frozen tensors"
    checked = frozen.get("checked")
    if not isinstance(checked, int) or checked < 1:
        return f"{checked!r} tensors were compared"
    per_prefix = frozen.get("per_prefix")
    if not isinstance(per_prefix, Mapping) or set(per_prefix) != set(prefixes):
        return f"the comparison gives no count for each of {', '.join(prefixes)}"
    empty = [p for p in prefixes if not isinstance(per_prefix[p], int) or per_prefix[p] < 1]
    if empty:
        return f"no tensor under {', '.join(empty)} was compared"
    # Lists, as `tune` writes them: anything else is no record of what the merge left, and
    # read as one (`list(1)`) it raised past every refusal of a record.
    changed, missing = frozen.get("changed"), frozen.get("missing")
    if not isinstance(changed, list) or not isinstance(missing, list):
        return " and ".join(
            f"'{key}' is {value!r}, not a list of tensors"
            for key, value in (("changed", changed), ("missing", missing))
            if not isinstance(value, list)
        )
    if changed or missing:
        return (
            f"{len(changed)} tensor(s) changed and {len(missing)} went missing in the merge "
            f"(first: {(changed + missing)[0]})"
        )
    return None


def template_file(model_dir: str | Path) -> Path:
    """Where `tune` kept the bundle template it trained with."""
    return Path(model_dir) / TEMPLATE_FILE


def checked_template(
    model_dir: str | Path, record: Mapping[str, Any], media: str = "pictures"
) -> str:
    """The template `tune` trained with, refused unless its bytes are the recorded ones.

    `media` names what the rows carried, "pictures" or "audio clips", for the refusal.
    """
    file = template_file(model_dir)
    if not file.is_file():
        raise ImageRowError(
            f"{file} is not there: `tune` keeps the bundle template it trained the {media} on "
            "beside the checkpoint, and without it nothing says which one the bundle must carry"
        )
    found = sha256_hex(file)
    if found != record["template_sha256"]:
        raise ImageRowError(
            f"{file} hashes to {found}, and the checkpoint records "
            f"{record['template_sha256']}: the template changed after `tune` trained with it"
        )
    return file.read_text(encoding="utf-8")


def processor_mismatch(
    model_dir: str | Path, record: Mapping[str, Any], media: str = "pictures"
) -> str | None:
    """Which processor file differs from the one `tune` recorded, said as a refusal; or `None`.

    `media` names what the rows carried, "pictures" or "audio clips", for the refusal.
    """
    found = processor_digests(Path(model_dir))
    recorded = record["processor_sha256"]
    for name in PROCESSOR_FILES:
        if found[name] != recorded[name]:
            return (
                f"{Path(model_dir) / name} hashes to {found[name]}, and the checkpoint records "
                f"{recorded[name]}: the processor the {media} were trained through is not the "
                "one here"
            )
    return None
