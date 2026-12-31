"""Speech to text (Whisper): what every STT stage shares.

The decode policy, the checkpoints litetune takes, how a split, a tuned checkpoint and a
converted folder are recognised, and how a transcript is scored. Nothing here imports torch or
a runtime: the stages run those in their environments (`stt_tune`, `stt_litert`, `stt_onnx`,
`stt_verify`), and every one of them is handed these constants.

The decode policy is flutter_edge_ai_speech's Whisper profile, the runtime the `.litertlm` is
written for (`packages/flutter_edge_ai_speech/lib/src/model/stt_model_profile.dart`,
`SttModelProfile.whisper()`, and `lib/src/litert/stt_core.dart` `_decodeLoop`, flutter_edge_ai
`a72955357`): a 30 s window of 16 kHz mono audio, zero padded or cut; the prompt
`<|startoftranscript|> <|lang|> <|transcribe|> <|notimestamps|>`; 128 tokens in all, prompt
included; every id above `<|endoftext|>` suppressed, and at the first step also `Ġ` and
`<|endoftext|>`; greedy; the next token read from row `len - 1` of the decoder's output.
`tune` trains on exactly that sequence and `verify` decodes both sides with it.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

DIRECTION: Final = "stt"
SPLIT_KIND: Final = "stt-clips"
SPLIT_SCHEMA: Final = "litetune.stt-split/1"
RECORD_NAME: Final = "litetune.json"
RECORD_SCHEMA: Final = "litetune.stt-checkpoint/1"
CONVERT_RECORD_NAME: Final = "convert.json"
SCORER: Final = "wer"

# The checkpoints litetune tunes, at the revisions it was built and measured on (Hub API,
# 2026-12-24). All three take 80 mel bins, the profile's `nMels`; large-v3 and turbo take 128
# and do not fit it. Apache-2.0 (their model cards).
MODELS: Final[Mapping[str, str]] = {
    "openai/whisper-tiny": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
    "openai/whisper-base": "e37978b90ca9030d5170a5c07aadb050351a65bb",
    "openai/whisper-small": "973afd24965f72e36ca33b3055d56a652f456b4d",
}
MODEL_TYPE: Final = "whisper"
MEL_BINS: Final = 80

SAMPLE_RATE: Final = 16_000
WINDOW_SAMPLES: Final = 30 * SAMPLE_RATE
# The fewest samples a clip may hold: one hop of the feature extractor (160) plus one, as
# `llm_audio.MIN_SAMPLES`; a shorter clip gives the encoder nothing but padding.
MIN_SAMPLES: Final = 161
MAX_TOKENS: Final = 128
PROMPT_TOKENS: Final = (
    "<|startoftranscript|>",
    "<|{language}|>",
    "<|transcribe|>",
    "<|notimestamps|>",
)
END_TOKEN: Final = "<|endoftext|>"
FIRST_STEP_SUPPRESSED: Final = ("Ġ", END_TOKEN)
DEFAULT_LANGUAGE: Final = "en"

# Whisper's language tokens, in id order (`added_tokens.json` of the three checkpoints above,
# ids 50259..50357; identical in all three).
LANGUAGES: Final = tuple(
    "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no "
    "th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw "
    "gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my bo tl "
    "mg as tt haw ln ha ba jw su".split()
)


class SttError(ValueError):
    """An STT request litetune refuses, or a split, checkpoint or folder it cannot read."""


def _json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def is_stt_config(config: Mapping[str, Any]) -> bool:
    """A Whisper's config.json (`MODEL_TYPE`)."""
    return config.get("model_type") == MODEL_TYPE


def is_stt_model(model: str | Path | None) -> bool:
    """A Whisper checkpoint: one of `MODELS` by id, a folder whose `config.json` is a Whisper's,
    or a folder `stt tune` wrote."""
    if model is None:
        return False
    text = str(model)
    if text in MODELS:
        return True
    path = Path(text)
    if not path.is_dir():
        return False
    record = _json(path / RECORD_NAME)
    if record is not None and record.get("direction") == DIRECTION:
        return True
    config = _json(path / "config.json")
    return config is not None and is_stt_config(config)


def is_stt_split(path: str | Path | None) -> bool:
    """A `split.json` `prepare` wrote for STT rows."""
    if path is None:
        return False
    record = _json(Path(path))
    return record is not None and record.get("kind") == SPLIT_KIND


# The file each format's folder holds: `stt_litert` writes `<C>/<precision>/model.litertlm`
# (`convert litertlm`) or `<C>/<precision>/model.tflite` (`convert tflite`), `stt_onnx`
# `<C>/<provider>-<precision>/genai_config.json`, each run's convert.json in `<C>`.
FOLDER_FILES: Final[Mapping[str, str]] = {
    "litertlm": "model.litertlm",
    "tflite": "model.tflite",
    "onnx": "genai_config.json",
}
# The formats `stt_litert` writes, each one LiteRT graph per precision folder.
LITERT_FORMATS: Final = ("litertlm", "tflite")


def folder_record(path: Path, fmt: str) -> dict[str, Any] | None:
    """The convert.json of the run that wrote `path`, one of its precision folders. A folder
    litetune 0.13 wrote holds the bare `model.tflite` under a record of format "litertlm", the
    file's sha256 recorded: it is read as the "tflite" folder it is, the file being its graph."""
    if not (path / FOLDER_FILES[fmt]).is_file():
        return None
    record = _json(path.parent / CONVERT_RECORD_NAME)
    if record is None or record.get("direction") != DIRECTION:
        return None
    if fmt == "tflite" and record.get("format") == "litertlm":
        return _graph_record(path, record)
    if record.get("format") != fmt:
        return None
    return record


def _graph_record(path: Path, record: dict[str, Any]) -> dict[str, Any] | None:
    """A 0.13 record (`folder_record`) as the "tflite" one it describes, or None."""
    if (path / FOLDER_FILES["litertlm"]).exists():
        return None
    files = record.get("files")
    if not isinstance(files, dict):
        return None
    entry = files.get(path.name)
    if not isinstance(entry, dict) or not str(entry.get("path", "")).replace("\\", "/").endswith(
        "/" + FOLDER_FILES["tflite"]
    ):
        return None
    if "graph_sha256" in entry or not isinstance(entry.get("sha256"), str):
        return None
    graph = {**entry, "graph_sha256": entry["sha256"]}
    return {**record, "format": "tflite", "files": {**files, path.name: graph}}


def stt_litert_folder(path: str | Path | None) -> Path | None:
    """The precision folder `path` names: the folder itself, or its `model.litertlm` or
    `model.tflite`, as every other LiteRT file is given to verify, the file being the one its
    run's format writes. None for anything else."""
    if path is None:
        return None
    path = Path(path)
    if path.is_file():
        fmt = next((f for f in LITERT_FORMATS if FOLDER_FILES[f] == path.name), None)
        if fmt is None or folder_record(path.parent, fmt) is None:
            return None
        return path.parent
    return path if any(folder_record(path, f) is not None for f in LITERT_FORMATS) else None


def is_stt_litert_folder(path: str | Path | None) -> bool:
    return stt_litert_folder(path) is not None


def is_stt_onnx_folder(path: str | Path | None) -> bool:
    return path is not None and folder_record(Path(path), "onnx") is not None


def checkpoint_dir(path: Path) -> Path:
    """The merged checkpoint inside a tune output (`<T>/model`), or `path` itself."""
    inner = path / "model"
    return inner if (inner / "config.json").is_file() else path


def checkpoint_digests(path: Path) -> dict[str, str] | None:
    """sha256 of a local checkpoint's weights and `config.json`, by file name: what `convert`
    records and `verify` compares, so that a file is measured only against the checkpoint it
    was converted from. None when `path` is not a folder holding them (a Hub id)."""
    folder = checkpoint_dir(path)
    if not folder.is_dir():
        return None
    names = sorted(
        p.name
        for p in folder.iterdir()
        if p.is_file() and (p.suffix in (".safetensors", ".bin") or p.name == "config.json")
    )
    if not any(n != "config.json" for n in names):
        return None
    return {n: sha256_file(folder / n) for n in names}


def folder_digests(folder: Path) -> dict[str, str]:
    """sha256 of every file under `folder`, by its path relative to it, `/`-separated: what an
    ONNX precision folder holds (graphs, external weights, genai_config.json, tokenizer)."""
    return {
        p.relative_to(folder).as_posix(): sha256_file(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


# Files a user's copy or tool adds beside an ONNX folder's own and nothing loading it reads:
# reports, notes and pictures by suffix, and JSON whose name is no config's or tokenizer's.
# Finder's `.DS_Store` and `._*` files and any other hidden path are passed over too. A
# graph, external data, a config, a tokenizer or a file of another suffix is not.
REPORT_SUFFIXES: Final = (".md", ".log", ".csv", ".html", ".pdf", ".png", ".jpg", ".jpeg", ".svg")
LOADED_JSON_WORDS: Final = ("config", "token", "vocab", "merges", "processor", "template")


def read_when_loaded(name: str) -> bool:
    """Whether the file `name` (`/`-separated, relative to an ONNX folder) could change what
    loading the folder runs: False only for the files `REPORT_SUFFIXES`, `LOADED_JSON_WORDS`
    and hidden paths pass over."""
    parts = name.split("/")
    if any(part.startswith(".") for part in parts):
        return False
    lower = parts[-1].lower()
    if lower.endswith(REPORT_SUFFIXES) or lower.endswith(".jsonl"):
        return False
    if lower.endswith(".json"):
        return any(word in lower for word in LOADED_JSON_WORDS)
    return True


def processor_digests(path: Path) -> dict[str, str]:
    """sha256 of every other file of a local checkpoint, by file name: the feature extractor's
    and the tokenizer's (`preprocessor_config.json`, `tokenizer.json`, `vocab.json`, ...), which
    the int4 training reads beside the weights. Empty for a Hub id."""
    folder = checkpoint_dir(path)
    if not folder.is_dir():
        return {}
    return {
        p.name: sha256_file(p)
        for p in sorted(folder.iterdir())
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix not in (".safetensors", ".bin")
        and p.name != "config.json"
    }


@dataclass(frozen=True)
class Clip:
    """One row of a split: a clip in the split's `audio/` folder and what it says."""

    id: str
    audio: Path
    sha256: str
    samples: int
    text: str
    language: str | None
    group: str | None


@dataclass(frozen=True)
class SttSplit:
    path: Path
    record: dict[str, Any]
    train: tuple[Clip, ...]
    heldout: tuple[Clip, ...]

    @property
    def sha256(self) -> str:
        return sha256_file(self.path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _clips(root: Path, name: str, rows: Any) -> tuple[Clip, ...]:
    if not isinstance(rows, list):
        raise SttError(f"{root / 'split.json'}: '{name}' is not a list")
    out = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise SttError(f"{root / 'split.json'}: {name}[{i}] is not an object")
        try:
            out.append(
                Clip(
                    id=str(row["id"]),
                    audio=root / str(row["audio"]),
                    sha256=str(row["sha256"]),
                    samples=int(row["samples"]),
                    text=str(row["completion"]),
                    language=row.get("language"),
                    group=row.get("group"),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SttError(f"{root / 'split.json'}: {name}[{i}] lacks {exc}") from exc
    return tuple(out)


# How verify decodes a conversion's held-out rows, as its convert.json records it ("decode"): a
# checkpoint `tune` wrote in the language it was tuned for, as an app given it would; any other
# (the Hub's own, say) with each row's own language's prompt, a row without one with the record's.
DECODE_TUNED: Final = "tuned_language"
DECODE_PER_ROW: Final = "row_language"


def decode_policy(record: Mapping[str, Any] | None) -> str:
    """The decode policy (`DECODE_TUNED`, `DECODE_PER_ROW`) for a checkpoint whose tune record is
    `record`, None where it has none."""
    return DECODE_TUNED if record is not None else DECODE_PER_ROW


def recorded_split(record: Mapping[str, Any] | None) -> Path | None:
    """The split tune trained on, as its litetune.json names it; None where it names none.
    Refuses a file there that is no longer that split (a `prepare` run again into its folder):
    its clips would not be the ones tune trained on and held out."""
    split = (record or {}).get("split") or {}
    path = split.get("path")
    if not isinstance(path, str):
        return None
    recorded = split.get("sha256")
    if isinstance(recorded, str) and Path(path).is_file():
        found = sha256_file(Path(path))
        if found != recorded:
            raise SttError(
                f"{path} is not the split tune trained on: its sha256 is {found}, tune recorded "
                f"{recorded}"
            )
    return Path(path)


def read_split(path: str | Path) -> SttSplit:
    """A split `prepare` wrote, its clips resolved against its folder. Refuses one that is not."""
    path = Path(path)
    record = _json(path)
    if record is None or record.get("kind") != SPLIT_KIND:
        raise SttError(f"{path} is not a split prepare wrote for speech rows (kind {SPLIT_KIND!r})")
    root = path.parent
    train = _clips(root, "train", record.get("train"))
    heldout = _clips(root, "heldout", record.get("heldout"))
    seen: set[str] = set()
    for clip in (*train, *heldout):
        if clip.id in seen:
            raise SttError(f"{path}: the clip id {clip.id!r} is listed twice; ids name one row")
        seen.add(clip.id)
    return SttSplit(path=path, record=record, train=train, heldout=heldout)


# --- scoring -----------------------------------------------------------------------------------


def normalize(text: str) -> str:
    """The text both sides are scored on: NFKC, casefolded, every Unicode punctuation or symbol
    character a space, whitespace collapsed. Language-neutral, so one rule serves every language
    Whisper writes; it does not spell out numbers or reconcile spellings."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance: substitutions, insertions and deletions, each 1."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


@dataclass(frozen=True)
class RowScore:
    """One transcript against its target, after `normalize`."""

    word_errors: int
    words: int
    char_errors: int
    chars: int
    exact: bool


def score(target: str, hypothesis: str) -> RowScore:
    t, h = normalize(target), normalize(hypothesis)
    return RowScore(
        word_errors=edit_distance(t.split(), h.split()),
        words=len(t.split()),
        char_errors=edit_distance(list(t), list(h)),
        chars=len(t),
        exact=t == h,
    )


def corpus_wer(scores: Sequence[RowScore]) -> float | None:
    words = sum(s.words for s in scores)
    return sum(s.word_errors for s in scores) / words if words else None


def corpus_cer(scores: Sequence[RowScore]) -> float | None:
    chars = sum(s.chars for s in scores)
    return sum(s.char_errors for s in scores) / chars if chars else None


BOOTSTRAP_RESAMPLES: Final = 10_000
BOOTSTRAP_SEED: Final = 0


@dataclass(frozen=True)
class PairedDifference:
    """Candidate minus reference of a corpus rate over the same rows, with a 95% percentile
    bootstrap interval over rows (`BOOTSTRAP_RESAMPLES` resamples, seed `BOOTSTRAP_SEED`)."""

    reference: float
    candidate: float
    difference: float
    low: float
    high: float
    rows: int
    rows_differing: int

    @property
    def resolved_worse(self) -> bool:
        return self.low > 0

    @property
    def resolved_better(self) -> bool:
        return self.high < 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "candidate": self.candidate,
            "difference": self.difference,
            "interval_95": [self.low, self.high],
            "rows": self.rows,
            "rows_differing": self.rows_differing,
            "method": f"percentile bootstrap over rows, {BOOTSTRAP_RESAMPLES} resamples, seed "
            f"{BOOTSTRAP_SEED}",
        }


def paired_difference(
    errors_reference: Sequence[int], errors_candidate: Sequence[int], units: Sequence[int]
) -> PairedDifference | None:
    """(Σ candidate errors − Σ reference errors) / Σ units, resampling rows together.

    `None` when there are no rows or no units. A pure-Python bootstrap with `random.Random`
    seeded by `BOOTSTRAP_SEED`, so the same rows give the same interval on any host."""
    n = len(units)
    if n == 0 or n != len(errors_reference) or n != len(errors_candidate) or sum(units) == 0:
        return None
    delta = [c - r for r, c in zip(errors_reference, errors_candidate, strict=True)]
    total_units = sum(units)
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        picked = [rng.randrange(n) for _ in range(n)]
        u = sum(units[i] for i in picked)
        draws.append(sum(delta[i] for i in picked) / u if u else 0.0)
    draws.sort()
    low = draws[math.floor(0.025 * (BOOTSTRAP_RESAMPLES - 1))]
    high = draws[math.ceil(0.975 * (BOOTSTRAP_RESAMPLES - 1))]
    return PairedDifference(
        reference=sum(errors_reference) / total_units,
        candidate=sum(errors_candidate) / total_units,
        difference=sum(delta) / total_units,
        low=low,
        high=high,
        rows=n,
        rows_differing=sum(1 for d in delta if d),
    )


# --- clips -------------------------------------------------------------------------------------

# Kept as source because the stage scripts (tune's training script, verify's two sides) run in
# environments that cannot import litetune; `prepare` executes the same source in this process,
# so a clip one of them accepts, the others read. `read_wav` refuses a format other than 16 kHz
# mono 16-bit PCM, a length outside MIN_SAMPLES..WINDOW_SAMPLES, and a file holding fewer sample
# bytes than its header declares (`wave` takes the length from the header). `clip_samples`
# refuses bytes that are not the ones the split names and gives float32 samples, 16-bit PCM over
# 32768, as `llm_audio.clip_samples` does.
CLIP_SOURCE: Final = (
    r"""
CLIP_SAMPLE_RATE = @SAMPLE_RATE@
CLIP_MIN_SAMPLES = @MIN_SAMPLES@
CLIP_MAX_SAMPLES = @MAX_SAMPLES@


def read_wav(source):
    import wave

    with wave.open(source, "rb") as clip:
        found = (clip.getnchannels(), clip.getsampwidth(), clip.getframerate())
        declared = clip.getnframes()
        if found != (1, 2, CLIP_SAMPLE_RATE):
            return found, declared, None, (
                "it is %d channel(s) of %d-bit PCM at %d Hz, where a clip here is mono 16-bit "
                "PCM at %d Hz" % (found[0], 8 * found[1], found[2], CLIP_SAMPLE_RATE)
            )
        if declared < CLIP_MIN_SAMPLES:
            return found, declared, None, "it holds %d samples, fewer than %d" % (
                declared, CLIP_MIN_SAMPLES)
        if declared > CLIP_MAX_SAMPLES:
            return found, declared, None, (
                "it is %.2f s long, over the %d s window a Whisper is given; the app cuts a "
                "longer clip there"
                % (declared / CLIP_SAMPLE_RATE, CLIP_MAX_SAMPLES // CLIP_SAMPLE_RATE)
            )
        frames = clip.readframes(declared)
    if len(frames) != declared * 2:
        return found, declared, frames, (
            "its header declares %d samples and it holds %d bytes of them: the file was cut "
            "short" % (declared, len(frames))
        )
    return found, declared, frames, None


def clip_samples(path, sha256):
    import hashlib
    import io

    import numpy as np

    with open(path, "rb") as handle:
        data = handle.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError("the clip %s hashes to %s, not the %s the split names; it changed "
                         "after prepare wrote the split" % (path, digest, sha256))
    _, _, frames, problem = read_wav(io.BytesIO(data))
    if problem is not None:
        raise ValueError("the clip %s: %s" % (path, problem))
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
""".replace("@SAMPLE_RATE@", repr(SAMPLE_RATE))
    .replace("@MIN_SAMPLES@", repr(MIN_SAMPLES))
    .replace("@MAX_SAMPLES@", repr(WINDOW_SAMPLES))
)

# Kept as source for the two scripts that run an onnxruntime-genai folder: `stt_onnx`'s probe and
# `stt_verify`'s ONNX candidate.
GENERATOR_SOURCE: Final = r"""
def start_generator(og, np, model, features, prompt, max_length, chosen):
    # A generator with the clip's features in and the prompt appended. The encoder of a float16
    # build takes float16 features and onnxruntime-genai 0.20 does not cast them ("Unexpected
    # input data type ... expected: (tensor(float16))"): float32 is tried first, float16 after
    # that refusal, and the type that worked is kept in `chosen` for the next clip.
    for dtype in chosen or [np.float32, np.float16]:
        named = og.NamedTensors()
        named["audio_features"] = np.ascontiguousarray(features.astype(dtype))
        params = og.GeneratorParams(model)
        params.set_search_options(do_sample=False, max_length=max_length, batch_size=1)
        gen = og.Generator(model, params)
        try:
            gen.set_inputs(named)
            gen.append_tokens(np.array([prompt], np.int32))
        except RuntimeError as exc:
            if dtype is np.float32 and not chosen and "tensor(float16)" in str(exc):
                continue
            raise
        chosen[:] = [dtype]
        return gen
    raise RuntimeError("the encoder took neither float32 nor float16 features")
"""
