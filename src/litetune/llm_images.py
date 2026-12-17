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
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from litetune import models

# The family `models.RULES` calls google/gemma-4-E2B-it, and the one model this
# path trains: the family and size litetune trains on text, and the one the
# spike above ran.
IMAGE_FAMILY = "gemma-4-e2b"
IMAGE_MODEL = "google/gemma-4-E2B-it"

# The families whose rows with a picture are refused by name, as of
# `IMAGE_MODEL`'s family, rather than trained as their text: `IMAGE_FAMILY` and
# NVIDIA's Nemotron 3.5 Bolt E2B, post-trained from `IMAGE_MODEL`, whose
# config.json is its config.json (MEASUREMENTS.md, *NVIDIA Nemotron 3.5 Bolt E2B
# and E4B*). Neither is trained on pictures but `IMAGE_MODEL` itself.
IMAGE_FAMILIES = (IMAGE_FAMILY, "nemotron-3.5-bolt-e2b")

# Soft tokens per picture, at most. `processor_config.json` at
# google/gemma-4-E2B-it 3e22461f gives `max_soft_tokens` 280; Google's bundle
# reports `Max Vision Token Budget: 280` (`litert-lm describe`, MEASUREMENTS.md
# *Gemma 4 E2B without its towers* bundle); and flutter_edge_ai_litertlm sets
# `max_num_images` and no vision-token budget (`litert_lm_client.dart:896-900`),
# so the bundle's applies. litert-torch's own default is 140
# (`model_ext/gemma4/vision_exportable.py:78, 118`), which the export overrides.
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

# `convert` adds no `backend_constraint` to the sections a picture runs
# through. Google's E2B bundle at b3ca0d2f constrains its vision adapter to the
# CPU (its unpacked TOML); litetune does not copy that constraint. litert-torch
# writes none, and the bundle then offers its vision sections to the GPU too.
VISION_CONSTRAINTS: dict[str, str] = {}

# The sampler a bundle declares is the exporter's, for text and pictures alike.
# litert-torch writes none for `text_generation`, whose `do_sample` it turns off
# (`core/export_lib.py:357-359`); a litetune Gemma 4 text bundle describes as
# `Sampler Temp 0.00, Top K 0, Top P 0.00`. With `image_text_to_text` it keeps
# the checkpoint's `do_sample` and writes TOP_P, k 64, p 0.95, temperature 1.0
# (`core/litert_lm_builder.py:274-301`). An application that passes no sampler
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


def is_image_model(model: str | None) -> bool:
    """Whether `model` is `IMAGE_MODEL`, by id or as a checkpoint whose record names it.

    The id itself and nothing else of its family: the template, processor and
    budget this path assumes are the instruction-tuned checkpoint's, and another
    name the family's patterns match (a base checkpoint, a third party's copy)
    may have others.
    """
    if not model:
        return False
    try:
        read = models.read_training_record(str(model))
    except (OSError, ValueError):
        read = None
    named = read[0].get("base_model") if read is not None else model
    return isinstance(named, str) and named.casefold() == IMAGE_MODEL.casefold()


def in_image_family(model: str | None) -> bool:
    """Whether `model` is of `IMAGE_FAMILIES`, the families `is_image_model` takes one id of."""
    if not model:
        return False
    rules = models.identify(model)
    return rules is not None and rules.family in IMAGE_FAMILIES


def has_image(obj: Mapping[str, Any]) -> bool:
    """Whether a row gives a picture: an `image` that is not null."""
    return obj.get("image") is not None


def sha256_hex(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


# The media a Gemma 4 row may carry, as the key that names its file, and what a
# message says it is. A row carries one of them or none (`split_media`).
MEDIA = {"image": "picture", "audio": "audio clip"}

# What `split_media` reads unless asked for more: pictures, as it always has.
# Only a split for Gemma 4 E2B's family is read for audio clips too
# (`llm_audio.split_media_for`), so an `audio` column in any other split is not
# a medium.
PICTURE_MEDIA = ("image",)

# Why a row giving both a picture and an audio clip is refused.
BOTH_MEDIA = (
    "this row gives both a picture and an audio clip. litetune trains a row with one or the "
    "other: the one turn carrying both that litetune's measurements hold, a picture and a tone "
    "sent on phones through LiteRT-LM v0.18.0, was answered for the picture alone, by Google's "
    "own Gemma 4 bundles too (MEASUREMENTS.md, *Towers grafted into an SM8850 NPU bundle*)"
)


def _a(noun: str) -> str:
    return f"an {noun}" if noun[0] in "aeiou" else f"a {noun}"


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
        if len(_kinds_of(obj, media)) > 1:
            return lineno, BOTH_MEDIA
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
    # Rows end at `\n` alone, as `prepare` and `evaluate.load_split` read them.
    for lineno, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ImageRowError(f"{path}:{lineno}: not valid JSON: {exc}") from exc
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
# path `tune` writes for the exporter and `export.repair_vocab_file` rewrites
# when the checkpoint has moved. It names where the SentencePiece model is, not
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


def image_record(reference: str | Path) -> dict[str, Any] | None:
    """The `images` record of a checkpoint `tune` trained on pictures; `None` for any other.

    Raises `ImageRowError` for a record that names one and is not one this reads,
    and lets `models.read_training_record`'s own errors through: an unreadable
    `litetune.json` is not a checkpoint without pictures.
    """
    read = models.read_training_record(str(reference))
    if read is None:
        return None
    record = read[0].get(RECORD_KEY)
    if record is None:
        return None
    problem = record_problem(record)
    if problem is not None:
        raise ImageRowError(f"{read[1]}: {problem}")
    return dict(record)


def record_problem(record: Any) -> str | None:
    """Why `record` is not an `images` record `tune` writes, or `None`."""
    if not isinstance(record, Mapping):
        return f"'{RECORD_KEY}' is {record!r}, not an object"
    if record.get("vision_tokens") != VISION_TOKENS:
        return (
            f"'{RECORD_KEY}.vision_tokens' is {record.get('vision_tokens')!r}; this litetune "
            f"trains and exports pictures at {VISION_TOKENS}"
        )
    template = record.get("template_sha256")
    if template != TEMPLATE_SHA256:
        return (
            f"'{RECORD_KEY}.template_sha256' is {template!r}; this litetune trains and exports "
            f"pictures with the template whose sha256 is {TEMPLATE_SHA256} only"
        )
    frozen = record.get("frozen")
    problem = frozen_problem(frozen)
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


def frozen_problem(frozen: Any) -> str | None:
    """Why `frozen` does not show the merge left every `FROZEN_PREFIXES` tensor alone, or `None`.

    It must have compared at least one tensor under each prefix, and found none
    changed and none missing: a prefix that matched nothing checked nothing.
    """
    if not isinstance(frozen, Mapping):
        return f"{frozen!r} is no comparison of the frozen tensors"
    checked = frozen.get("checked")
    if not isinstance(checked, int) or checked < 1:
        return f"{checked!r} tensors were compared"
    per_prefix = frozen.get("per_prefix")
    if not isinstance(per_prefix, Mapping) or set(per_prefix) != set(FROZEN_PREFIXES):
        return f"the comparison gives no count for each of {', '.join(FROZEN_PREFIXES)}"
    empty = [p for p in FROZEN_PREFIXES if not isinstance(per_prefix[p], int) or per_prefix[p] < 1]
    if empty:
        return f"no tensor under {', '.join(empty)} was compared"
    changed = list(frozen.get("changed") or [])
    missing = list(frozen.get("missing") or [])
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
