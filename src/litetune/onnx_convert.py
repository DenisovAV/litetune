"""`convert onnx`: a checkpoint as the folder onnxruntime-genai loads.

onnxruntime-genai's model builder (`python -m onnxruntime_genai.models.builder`, in
`envs.ONNX_EXPORT`) writes one flat folder per recipe: `genai_config.json`, `model.onnx` and
`model.onnx.data`, and the tokenizer files. That folder is what an app hands
`og.Model(folder)`, and the layout flutter_edge_ai's ONNX package reads; no folder has been run
in flutter_edge_ai.

What was measured before this module existed, 2026-12-06, with onnxruntime-genai 0.20.0 and a
script re-implementing verify's float reference, on banking77 with 600 held-out rows:

- **fp32**: the same text as the reference on every row for a gemma-3-270m-it and a
  Qwen2.5-0.5B-Instruct tuned by litetune, and the runtime's own template and tokenizer gave the
  reference's ids on every row;
- **int8** (the builder's `-p int8`): cost -0.0017 (gemma) and +0.0017 (Qwen), both unresolved;
- **int4** (the builder's default, RTN block 32) cost gemma-3-270m-it 0.2583, resolved, and is
  refused here (`REFUSED_RECIPES`).

**Scope** (`SIZES`): the sizes litetune's family rules claim for Gemma 3 text, Qwen 3 and
Qwen 2.5, each checked against the checkpoint's own config.json. Other families are refused
with the reason that applies (`REFUSED_FAMILIES`), as are decision, embedding and
tool-calling checkpoints, LoRA adapters, and a checkpoint trained on prompts other than
runtime-rendered ones: none of them is served by this folder the way it was trained.

**What reaches the folder.** The builder re-saves the tokenizer with `AutoTokenizer.
save_pretrained`, and the `vocab_file` a tuned checkpoint's tokenizer_config.json can carry (a
tuned gemma-3-270m-it did; `export.repair_vocab_file` says why `tune` writes it) survived that
as an absolute path (2026-12-06): it is removed (`scrub_vocab_file`), and every published file,
the report included, is searched for the local paths this run knows (`local_paths`). The
builder writes a `search` block into genai_config.json; it stays, since that is what an app
reads, and the report names the settings in it that verify does not apply.

Each recipe is built into a staging folder beside its destination. When its checks passed, its
convert.json is written into that folder and the folder is moved to its destination in one
rename that refuses an existing destination (`rename_no_replace`), so a destination either is the
finished folder or was never written; where the system has no such rename, an existence check
comes first and the publish check says so. Nothing here says the folder is right:
`litetune verify --model <folder>` measures it.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NoReturn, TypedDict

from litetune import envs, models
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.prompt_mode import RENDERING_SOURCE, PromptMode

if TYPE_CHECKING:
    from litetune.export import Toolchain

logger = logging.getLogger(__name__)

ONNX_SCHEMA: Final = "litetune.convert.onnx/1"
REPORT_NAME: Final = "convert.json"
GENAI_CONFIG: Final = "genai_config.json"
TOKENIZER_CONFIG: Final = "tokenizer_config.json"
BUILDER_MODULE: Final = "onnxruntime_genai.models.builder"
PROBE_SCRIPT_NAME: Final = "onnx_probe.py"
EXECUTION_PROVIDER: Final = "cpu"
# The builder took 5 to 32 s per export of a checkpoint of 1B parameters or fewer on the Mac it
# was first run on (2026-12-06); the budget is for slower machines, and the probe gets its own.
DEFAULT_TIMEOUT_S: Final = 3600
PROBE_TIMEOUT_S: Final = 900

# The recipe names `--recipe` takes, and the builder's `-p` for each.
RECIPES: Final[Mapping[str, str]] = MappingProxyType({"fp32": "fp32", "int8": "int8"})
REFUSED_RECIPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "int4": (
            "int4 is refused: the builder's default int4 (RTN, block 32) cost a tuned "
            "gemma-3-270m-it 0.2583 exact match against its float reference on 600 banking77 "
            "held-out rows, resolved (a research run on 2026-12-06, before this command existed). "
            "Use fp32 or int8"
        ),
    }
)


@dataclass(frozen=True)
class Size:
    """One checkpoint size this path takes: the name litetune's family rule claims it by, and
    what its config.json says."""

    family: str
    name: str
    pattern: str
    model_type: str
    hidden_size: int
    num_hidden_layers: int


# Each claimed by `models.RULES`'s patterns for its family. The shapes are from config.json of:
# google/gemma-3-270m-it (ac82b4e), a gemma-3-1b-it tuned by litetune (the run MEASUREMENTS.md
# reports for Gemma 3 1B), Qwen/Qwen3-0.6B (c1899de), Qwen/Qwen3-1.7B (70d244c),
# Qwen/Qwen2.5-0.5B-Instruct (7ae5576) and Qwen/Qwen2.5-1.5B-Instruct (main, read 2026-12-06).
SIZES: Final[tuple[Size, ...]] = (
    Size("gemma-3-text", "gemma-3-270m", r"gemma-?3-270m", "gemma3_text", 640, 18),
    Size("gemma-3-text", "gemma-3-1b", r"gemma-?3-1b", "gemma3_text", 1152, 26),
    Size("qwen-3", "Qwen3-0.6B", r"qwen-?3-0-6b", "qwen3", 1024, 28),
    Size("qwen-3", "Qwen3-1.7B", r"qwen-?3-1-7b", "qwen3", 2048, 28),
    Size("qwen-2.5", "Qwen2.5-0.5B-Instruct", r"qwen-?2-5-0-5b-instruct", "qwen2", 896, 24),
    Size("qwen-2.5", "Qwen2.5-1.5B-Instruct", r"qwen-?2-5-1-5b-instruct", "qwen2", 1536, 28),
)
ACCEPTED: Final = (
    "gemma-3-270m and gemma-3-1b (Gemma 3 text), Qwen3-0.6B and Qwen3-1.7B, "
    "Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct"
)
# A family named, at a size `SIZES` does not hold.
FAMILY_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "gemma-3-text": r"gemma-?3(?![\d])",
        "qwen-3": r"qwen-?3(?!-?5(?![\d]))(?![\d])",
        "qwen-2.5": r"qwen-?2-5",
    }
)

# What was measured for each family on this path.
FAMILIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "gemma-3-text": (
            "measured through convert onnx and verify (2026-12-06, MEASUREMENTS.md): "
            "a gemma-3-270m-it tuned on banking77, 600 held-out rows, fp32 the same text as the "
            "float reference on every row, int8 cost -0.0033 ±0.0146, unresolved; gemma-3-1b-it "
            "was not measured on this path"
        ),
        "qwen-2.5": (
            "measured through convert onnx and verify (2026-12-06, MEASUREMENTS.md): "
            "a Qwen2.5-0.5B-Instruct tuned on banking77, 600 held-out rows, fp32 the same text "
            "as the float reference on every row, int8 cost -0.0017 ±0.0057, unresolved; the "
            "1.5B was not measured on this path"
        ),
        "qwen-3": (
            "measured with onnxruntime-genai 0.20.0's builder and runtime (2026-12-06): "
            "Qwen3-0.6B built at fp32 and int4, and its template and ids matched transformers on "
            "one prompt; no conversion cost was measured on this path"
        ),
    }
)
REFUSED_FAMILIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "minicpm5": (
            "onnxruntime-genai 0.20.0's tokenizer refuses MiniCPM5's (`Invalid regex: "
            "\\p{N}+`, measured 2026-12-06), and an app tokenizes with it"
        ),
        "functiongemma": (
            "onnxruntime-genai 0.20.0's template engine fails on FunctionGemma's template given "
            "tools (`Trying to access property 'name' on null!`, measured 2026-12-06), so the "
            "tool path cannot be served from this folder"
        ),
        "qwen-3.5": (
            "Qwen 3.5 was built and generated on one smoke prompt only, and its template renders "
            "a later turn with an empty <think> block the first turn's rendering lacks (measured "
            "with onnxruntime-genai 0.20.0, 2026-12-06)"
        ),
        "gemma3-text-unidentified": (
            "config.json says gemma3_text, which FunctionGemma and Gemma 3 share, and nothing "
            "names which this is: pass --base-model"
        ),
    }
)
GEMMA4_REFUSAL: Final = (
    "onnxruntime-genai 0.20.0's builder routes Gemma 4 to a class written for "
    "gemma-4-26B-A4B, text only (its builder.py, read 2026-12-06); no Gemma 4 checkpoint was "
    "built here"
)
UNKNOWN_FAMILY_REFUSAL: Final = (
    f"no rule of litetune's names this checkpoint's family; convert onnx takes {ACCEPTED}"
)

# The one switch for a platform this path is refused on, by `sys.platform`. Empty: every pin of
# both environments has a wheel for win_amd64, linux x86_64 and macOS arm64 (`wheels`); the
# path has been run on macOS arm64 only.
REFUSED_PLATFORMS: frozenset[str] = frozenset()

REQUEST_CHECK: Final = "onnx request"
ENV_CHECK: Final = "onnx environment"
OUTPUT_CHECK: Final = "onnx output folder"
BUILD_CHECK: Final = "onnx build {recipe}"
PROBE_CHECK: Final = "onnx probe {recipe}"
FOLDER_CHECK: Final = "onnx folder {recipe}"
PUBLISH_CHECK: Final = "onnx publish {recipe}"

NOT_VERIFIED: Final = (
    "not verified: a folder the builder wrote and the runtime loaded is not a measured model. "
    "Run `litetune verify --model <folder> --reference <checkpoint> --data <held-out>`"
)
GEMMA3_LATER_TURNS: Final = (
    "a later turn: onnxruntime-genai 0.20.0's apply_chat_template of one Gemma 3 user message "
    "starts with <bos>, which the template's rendering of the whole conversation has only at "
    "its start (measured 2026-12-06), so an app that templates each new message alone and "
    "appends it puts a second <bos> mid-conversation; verify measures single-turn prompts"
)
CPU_ONLY: Final = (
    "built for onnxruntime's CPU execution provider (`-e cpu`); no other provider was built "
    "for or measured"
)
PATH_LEFT_OUT: Final = (
    "a note naming a local path is left out of this file; the convert run's own report "
    "(--json) carries it"
)
PUBLISH_WHERE: Final = (
    "this file carries every check up to the folder check; the publish check, which only "
    "succeeds once this file is in place, is in the convert run's own report (--json)"
)

# What verify's candidate sets on every row, besides max_length: each search setting
# onnxruntime-genai 0.20.0's `set_search_options` accepted (tried 2026-12-06), at the value that
# leaves greedy decoding unchanged. `max_length` is set per row (`onnx_verify`), and
# `past_present_share_buffer` is the KV cache's layout, not a decoding setting.
GREEDY_SEARCH: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "do_sample": False,
        "repetition_penalty": 1.0,
        "num_beams": 1,
        "num_return_sequences": 1,
        "no_repeat_ngram_size": 0,
        "min_length": 0,
        "length_penalty": 1.0,
        "diversity_penalty": 0.0,
        "early_stopping": True,
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 1.0,
    }
)


class OnnxConvertError(ValueError):
    """`convert onnx` was asked for something it does not do. Said before anything
    runs; a statement about the request, never about a model."""


def host_refusal(platform: str = sys.platform) -> str | None:
    """Why this path does not run on `platform`, or None (`REFUSED_PLATFORMS`)."""
    if platform in REFUSED_PLATFORMS:
        return f"convert onnx is not supported on {platform}"
    return None


def recipe_problem(recipes: Sequence[str]) -> str | None:
    """Why `recipes` cannot be built, or None. There is no default recipe."""
    if not recipes:
        return (
            f"convert onnx needs --recipe; there is no default. One or both of "
            f"{', '.join(RECIPES)}"
        )
    for recipe in recipes:
        if recipe in REFUSED_RECIPES:
            return REFUSED_RECIPES[recipe]
        if recipe not in RECIPES:
            return (
                f"convert onnx builds {', '.join(RECIPES)}; {recipe!r} is not one of them "
                "(the .litertlm recipes are not ONNX ones)"
            )
    return None


def settings_not_applied(search: Mapping[str, Any] | None) -> dict[str, Any]:
    """The settings of a genai_config.json `search` block that verify's greedy run sets to
    something else (`GREEDY_SEARCH`): what an app reading the block gets that verify does not
    measure. Shared by convert's report and verify's limitation."""
    if not isinstance(search, Mapping):
        return {}
    return {k: search[k] for k, v in GREEDY_SEARCH.items() if k in search and search[k] != v}


def sampling_limitation(search: Mapping[str, Any] | None) -> str | None:
    """The sentence naming `settings_not_applied`, or None when there are none."""
    left = settings_not_applied(search)
    if not left:
        return None
    shown = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(left.items()))
    return (
        f"genai_config.json's search block holds settings verify does not apply, as the builder "
        f"wrote them: {shown}. An app that reads them does not decode the way verify measures "
        "(greedy, repetition_penalty 1.0)"
    )


def read_search(folder: Path) -> tuple[dict[str, Any] | None, str | None]:
    """genai_config.json's `search` block, and why it could not be read."""
    try:
        config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"{GENAI_CONFIG} could not be read: {type(exc).__name__}"
    search = config.get("search") if isinstance(config, dict) else None
    if not isinstance(search, dict):
        return None, f"{GENAI_CONFIG} has no search block"
    return dict(search), None


def generation_config_differences(
    search: Mapping[str, Any] | None, checkpoint: Path
) -> dict[str, dict[str, Any]]:
    """Where the folder's search block and the checkpoint's generation_config.json disagree, for
    each setting both name: {setting: {"folder": value, "checkpoint": value}}."""
    if not isinstance(search, Mapping):
        return {}
    try:
        generation = json.loads((checkpoint / "generation_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(generation, dict):
        return {}
    return {
        k: {"folder": search[k], "checkpoint": generation[k]}
        for k in sorted(search)
        if k in generation and generation[k] != search[k]
    }


# -- digests --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FileDigest:
    bytes: int
    sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {"bytes": self.bytes, "sha256": self.sha256}


@dataclass(frozen=True)
class FolderDigest(Mapping[str, FileDigest]):
    """Every file of a folder but its report, by relative name."""

    files: Mapping[str, FileDigest]

    def __getitem__(self, name: str) -> FileDigest:
        return self.files[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.files)

    def __len__(self) -> int:
        return len(self.files)

    @property
    def total_bytes(self) -> int:
        return sum(f.bytes for f in self.files.values())

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return {name: self.files[name].as_dict() for name in sorted(self.files)}

    @classmethod
    def parse(cls, value: Any) -> FolderDigest | None:
        """A digest as `as_dict` writes it, or None for anything else."""
        if not isinstance(value, dict):
            return None
        files: dict[str, FileDigest] = {}
        for name, entry in value.items():
            if not (isinstance(name, str) and isinstance(entry, dict)):
                return None
            size, sha = entry.get("bytes"), entry.get("sha256")
            if not (isinstance(size, int) and not isinstance(size, bool) and size >= 0):
                return None
            if not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
                return None
            files[name] = FileDigest(size, sha)
        return cls(MappingProxyType(files))


def local_paths(*paths: str | Path | None) -> list[bytes]:
    """The byte strings a file would carry if it named one of `paths`: each made absolute,
    resolved, as given when it has more than one component, and as JSON writes each (a Windows
    path's backslashes doubled). The home folder is always one of them."""
    found: list[str] = []
    for path in (*paths, Path.home()):
        if path is None or str(path) == "":
            continue
        given = Path(path)
        variants = [str(given.absolute()), str(given.resolve())]
        if len(given.parts) > 1:
            variants.append(str(path))
        for variant in variants:
            for text in (variant, json.dumps(variant)[1:-1]):
                if len(text) > 1 and text not in found:
                    found.append(text)
    return [text.encode("utf-8") for text in found]


_CHUNK = 1 << 20


def digest_and_search(path: Path, needles: Sequence[bytes]) -> tuple[FileDigest, list[bytes]]:
    """The file's digest, and which of `needles` it contains, in one read."""
    digest = hashlib.sha256()
    found: list[bytes] = []
    overlap = max((len(n) for n in needles), default=1) - 1
    tail = b""
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
            size += len(chunk)
            window = tail + chunk
            found.extend(n for n in needles if n not in found and n in window)
            tail = window[-overlap:] if overlap else b""
    return FileDigest(size, digest.hexdigest()), found


def folder_digests(
    folder: Path, needles: Sequence[bytes] = ()
) -> tuple[FolderDigest, dict[str, list[str]]]:
    """Every file under `folder` but its report, and the files holding one of `needles`, with
    the ones they hold."""
    files: dict[str, FileDigest] = {}
    leaks: dict[str, list[str]] = {}
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        name = path.relative_to(folder).as_posix()
        if name == REPORT_NAME:
            continue
        files[name], found = digest_and_search(path, needles)
        if found:
            leaks[name] = [n.decode("utf-8", "replace") for n in found]
    return FolderDigest(MappingProxyType(files)), leaks


# -- what a path may be called in a report --------------------------------------------------------

_HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")


def is_local_path(name: str | None) -> bool:
    """Whether `name` is, or is written as, a local path rather than a Hub id."""
    if not name:
        return False
    return not (_HUB_ID.fullmatch(name) and not Path(name).exists())


def shareable_name(name: str) -> str:
    """`name` as a report may carry it: a Hub id as it is, anything that is or looks like a
    local path as its last component."""
    return Path(name).name or name if is_local_path(name) else name


# -- the request ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class OnnxExportRequest:
    model: str
    output_dir: Path
    recipes: tuple[str, ...]
    base_model: str | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    build_env: envs.StageEnv = envs.ONNX_EXPORT

    def __post_init__(self) -> None:
        cleaned: list[str] = []
        for recipe in self.recipes:
            name = recipe.strip()
            if name not in cleaned:
                cleaned.append(name)
        problem = recipe_problem(cleaned)
        if problem:
            raise OnnxConvertError(problem)
        if not isinstance(self.timeout_s, int) or isinstance(self.timeout_s, bool):
            raise OnnxConvertError(f"--timeout-s must be a whole number, not {self.timeout_s!r}")
        if self.timeout_s <= 0:
            raise OnnxConvertError(f"--timeout-s must be positive, not {self.timeout_s}")
        object.__setattr__(self, "recipes", tuple(cleaned))
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    def dir_for(self, recipe: str) -> Path:
        assert recipe in self.recipes, recipe
        return self.output_dir / recipe

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "output_dir": str(self.output_dir),
            "recipes": list(self.recipes),
            "base_model": self.base_model,
            "timeout_s": self.timeout_s,
            "environment": {"name": self.build_env.name, "identity": self.build_env.identity},
        }


# -- the report a folder carries ------------------------------------------------------------------


@dataclass(frozen=True)
class OnnxFolderReport:
    """The convert.json in a published folder, written by `convert` and read by `verify`."""

    recipe: str
    family: str
    identity: str
    prompt_mode: str | None
    outcome: str
    checks: tuple[Mapping[str, Any], ...]
    request: Mapping[str, Any]
    environment: Mapping[str, Any]
    toolchain: Mapping[str, Any] | None
    files: FolderDigest
    sampling_defaults: Mapping[str, Any] | None
    settings_not_applied: Mapping[str, Any]
    generation_config_differences: Mapping[str, Any]
    scrubbed: Mapping[str, Any]
    probe: Mapping[str, Any]
    limitations: tuple[str, ...]

    @property
    def shipped_bytes(self) -> int:
        return self.files.total_bytes

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": ONNX_SCHEMA,
            "direction": "llm",
            "kind": "onnx",
            "verified": False,
            "unverified_reason": NOT_VERIFIED,
            "outcome": self.outcome,
            "checks": [dict(c) for c in self.checks],
            "checks_note": PUBLISH_WHERE,
            "request": dict(self.request),
            "environment": dict(self.environment),
            "toolchain": dict(self.toolchain) if self.toolchain is not None else None,
            "family": self.family,
            "family_measured": FAMILIES.get(self.family),
            "identity": self.identity,
            "prompt_mode": self.prompt_mode,
            "recipe": self.recipe,
            "builder": {
                "argv": recorded_argv(self.recipe),
                "precision": RECIPES[self.recipe],
                "execution_provider": EXECUTION_PROVIDER,
            },
            "files": self.files.as_dict(),
            "shipped_bytes": self.shipped_bytes,
            "sampling_defaults": (
                dict(self.sampling_defaults) if self.sampling_defaults is not None else None
            ),
            "settings_not_applied": dict(self.settings_not_applied),
            "generation_config_differences": dict(self.generation_config_differences),
            "scrubbed": dict(self.scrubbed),
            "probe": dict(self.probe),
            "limitations": list(self.limitations),
        }

    @classmethod
    def parse(cls, value: Any) -> tuple[OnnxFolderReport | None, str | None]:
        """The report, or why `value` is not one this module wrote."""
        if not isinstance(value, dict) or value.get("schema") != ONNX_SCHEMA:
            return None, f"its {REPORT_NAME} is not one `convert onnx` wrote"
        recipe, family = value.get("recipe"), value.get("family")
        # A string first: a JSON list or object is unhashable, and the tests below would raise.
        if not isinstance(recipe, str) or recipe not in RECIPES:
            return None, f"its {REPORT_NAME} names recipe {recipe!r}, not one of {list(RECIPES)}"
        if not isinstance(family, str) or family not in FAMILIES:
            return None, f"its {REPORT_NAME} names family {family!r}, not one this path builds"
        files = FolderDigest.parse(value.get("files"))
        if files is None:
            return None, f"its {REPORT_NAME} lists no readable file digests"
        problem = _report_field_problem(value)
        if problem is not None:
            return None, f"its {REPORT_NAME} {problem}"

        def mapping(key: str) -> Mapping[str, Any]:
            return MappingProxyType(dict(value[key]))

        return (
            cls(
                recipe=str(recipe),
                family=str(family),
                identity=value["identity"],
                prompt_mode=value["prompt_mode"],
                outcome=value["outcome"],
                checks=tuple(MappingProxyType(dict(c)) for c in value["checks"]),
                request=mapping("request"),
                environment=mapping("environment"),
                toolchain=mapping("toolchain") if value["toolchain"] is not None else None,
                files=files,
                sampling_defaults=(
                    mapping("sampling_defaults") if value["sampling_defaults"] is not None else None
                ),
                settings_not_applied=mapping("settings_not_applied"),
                generation_config_differences=mapping("generation_config_differences"),
                scrubbed=mapping("scrubbed"),
                probe=mapping("probe"),
                limitations=tuple(value["limitations"]),
            ),
            None,
        )


_OBJECTS: Final = (
    "request",
    "environment",
    "settings_not_applied",
    "generation_config_differences",
    "scrubbed",
    "probe",
)
_NULLABLE_OBJECTS: Final = ("toolchain", "sampling_defaults")


def _report_field_problem(value: Mapping[str, Any]) -> str | None:
    """Why one of a report's fields is not what `OnnxFolderReport.as_dict` writes, or None."""
    for key in (*_OBJECTS, *_NULLABLE_OBJECTS, "identity", "prompt_mode", "outcome"):
        if key not in value:
            return f"has no {key}"
    for key in _OBJECTS:
        if not isinstance(value[key], dict):
            return f"has a {type(value[key]).__name__} for {key}, not an object"
    for key in _NULLABLE_OBJECTS:
        if value[key] is not None and not isinstance(value[key], dict):
            return f"has a {type(value[key]).__name__} for {key}, not an object or null"
    if not isinstance(value["identity"], str):
        return f"has a {type(value['identity']).__name__} for identity, not a string"
    if value["prompt_mode"] is not None and (
        not isinstance(value["prompt_mode"], str)
        or value["prompt_mode"] not in {m.value for m in PromptMode}
    ):
        return f"names prompt_mode {value['prompt_mode']!r}, not a prompt mode or null"
    if not isinstance(value["outcome"], str) or value["outcome"] not in {o.value for o in Outcome}:
        return f"names outcome {value['outcome']!r}, not an outcome"
    checks = value.get("checks")
    if not isinstance(checks, list) or not all(
        isinstance(c, dict)
        and all(isinstance(c.get(k), str) for k in ("name", "outcome", "detail"))
        for c in checks
    ):
        return "has checks that are not a list of named checks"
    limitations = value.get("limitations")
    if not isinstance(limitations, list) or not all(isinstance(t, str) for t in limitations):
        return "has limitations that are not a list of strings"
    return None


# -- the result -----------------------------------------------------------------------------------


@dataclass
class OnnxExport:
    """One attempted recipe: its checks, and the folder when it was published."""

    recipe: str
    checks: CheckSet
    folder: Path | None = None
    files: FolderDigest | None = None

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def published(self) -> bool:
        return self.folder is not None

    @property
    def verified(self) -> bool:
        return False

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "outcome": self.outcome.value,
            "published": self.published,
            "folder": str(self.folder) if self.folder is not None else None,
            "shipped_bytes": self.files.total_bytes if self.files is not None else None,
            "files": self.files.as_dict() if self.files is not None else None,
            "checks": self.checks.as_dict(),
            "verified": self.verified,
        }


@dataclass
class OnnxExportResult:
    request: OnnxExportRequest
    # The request's and the environment's checks; each recipe's are on its export.
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="convert:onnx"))
    family: str | None = None
    identity: str | None = None
    prompt_mode: PromptMode | None = None
    toolchain: Toolchain | None = None
    exports: list[OnnxExport] = field(default_factory=list)
    not_attempted: tuple[str, ...] = ()
    limitations: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        every = CheckSet(name="all", checks=list(self.checks.checks))
        for export in self.exports:
            every.checks.extend(export.checks.checks)
        return every.outcome

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": ONNX_SCHEMA,
            "direction": "llm",
            "kind": "onnx",
            "verified": False,
            "outcome": self.outcome.value,
            "family": self.family,
            "family_measured": FAMILIES.get(self.family or ""),
            "identity": self.identity,
            "prompt_mode": self.prompt_mode.value if self.prompt_mode else None,
            "exports": [e.as_dict() for e in self.exports],
            "not_attempted": list(self.not_attempted),
            "request": self.request.as_dict(),
            "toolchain": self.toolchain.as_dict() if self.toolchain is not None else None,
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
        }


def _add(checks: CheckSet, events: EventStream, check: Check) -> Check:
    checks.add(check)
    events.check(check)
    return check


def _refuse(result: OnnxExportResult, events: EventStream, detail: str) -> OnnxExportResult:
    """A refusal of the request: could-not-check, nothing attempted."""
    _add(result.checks, events, Check.unchecked(REQUEST_CHECK, detail))
    result.not_attempted = tuple(result.request.recipes)
    events.stage_finished(result.outcome.value, attempted=0)
    return result


# -- what the checkpoint is -----------------------------------------------------------------------


def record_refusal(model: Path, record: Mapping[str, Any] | None) -> str | None:
    """Why the checkpoint at `model` is not one this path serves as it was trained, or None."""
    from litetune.embedding_tune import DIRECTION as EMBEDDING_DIRECTION

    if (model / "adapter_config.json").exists():
        return (
            "the checkpoint is a LoRA adapter (it has adapter_config.json); convert onnx builds "
            "a whole checkpoint: convert the merged model `tune` wrote"
        )
    if record is None:
        return None
    if record.get("direction") == EMBEDDING_DIRECTION:
        return "the checkpoint is an embedding one; convert onnx builds generation models"
    if record.get("decision") is not None:
        return (
            "the checkpoint records a decision; a decision is measured by option scoring, which "
            "this path has no runtime side for"
        )
    if record.get("delivery") == "adapter":
        return (
            "the checkpoint records that `tune` delivered an adapter; convert onnx builds a "
            "whole checkpoint"
        )
    if record.get("declarations_sha256"):
        return (
            "the checkpoint records tool declarations: onnxruntime-genai 0.20.0's template "
            "engine failed on a template given tools (FunctionGemma's, measured 2026-12-06), and "
            "no tool path is measured on ONNX"
        )
    mode = record.get("prompt_mode")
    if mode is not None and mode != PromptMode.RUNTIME_RENDERED.value:
        return (
            f"the checkpoint was trained on {mode!r} prompts, and onnxruntime-genai renders every "
            "prompt through the folder's chat template, as an app does; verify measures only "
            "runtime_rendered on this path"
        )
    return None


def _normalised(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower())


def size_of(text: str) -> Size | None:
    """The `SIZES` entry whose name `text` carries."""
    normalised = _normalised(text)
    return next((s for s in SIZES if re.search(s.pattern, normalised)), None)


def family_refusal(family: str | None, identity: str) -> str | None:
    """Why a checkpoint of `family`, named `identity`, is not converted to ONNX, or None."""
    shown = shareable_name(identity)
    if family in FAMILIES:
        return None if size_of(identity) is not None else _size_refusal(shown)
    if family is None:
        if any(re.search(p, _normalised(identity)) for p in FAMILY_NAMES.values()):
            return _size_refusal(shown)
        return f"{shown}: {UNKNOWN_FAMILY_REFUSAL}"
    if family in REFUSED_FAMILIES:
        return f"{family}: {REFUSED_FAMILIES[family]}"
    if family.startswith("gemma-4"):
        return f"{family}: {GEMMA4_REFUSAL}"
    return f"{family}: {UNKNOWN_FAMILY_REFUSAL}"


def _size_refusal(shown: str) -> str:
    return f"{shown}: this size is not one litetune's rules claim; convert onnx takes {ACCEPTED}"


def config_refusal(model: Path, size: Size) -> str | None:
    """Why the checkpoint's own config.json is not `size`'s, or None."""
    try:
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"the checkpoint's config.json could not be read: {type(exc).__name__}"
    if not isinstance(config, dict):
        return "the checkpoint's config.json is not an object"
    seen = (config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers"))
    wanted = (size.model_type, size.hidden_size, size.num_hidden_layers)
    if seen != wanted:
        return (
            f"the checkpoint is taken for {size.name}, and its config.json says model_type "
            f"{seen[0]!r}, hidden_size {seen[1]!r}, {seen[2]!r} layers, where {size.name} has "
            f"{wanted[0]!r}, {wanted[1]}, {wanted[2]}: it is not that model"
        )
    return None


def _identify(request: OnnxExportRequest) -> tuple[models.ModelRules | None, str, str | None]:
    """(rules, identity, refusal). The checkpoint's own identity first; `--base-model` only
    where that is ambiguous or agrees with it."""
    recorded = models.recorded_identity(request.model)
    local = models.identify(request.model)
    if not request.base_model:
        return local, recorded or request.model, None
    override = models.identify(request.base_model)
    if recorded and not models.same_family(request.base_model, recorded):
        return (
            None,
            "",
            f"--base-model says {shareable_name(request.base_model)!r} and the checkpoint "
            f"records {shareable_name(recorded)!r}, different families; litetune will not pick "
            "one",
        )
    ambiguous = local is None or local.family == "gemma3-text-unidentified"
    if not ambiguous and (override is None or local is None or override.family != local.family):
        return (
            None,
            "",
            f"--base-model says {shareable_name(request.base_model)!r}, and the checkpoint "
            f"itself is {local.family if local else 'unknown'}; an override is taken only where "
            "the checkpoint does not say what it is",
        )
    return override, request.base_model, None


# -- the run --------------------------------------------------------------------------------------


def run_onnx_export(
    request: OnnxExportRequest, events: EventStream | None = None
) -> OnnxExportResult:
    """Build every requested recipe. Raises nothing about the model: every refusal and failure
    is a check in the result, and only a recipe whose folder was published passed."""
    from litetune.export import resolve_toolchain

    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started("convert-onnx", model=request.model, recipes=list(request.recipes))
    result = OnnxExportResult(request=request)
    env = request.build_env

    problem = host_refusal()
    if problem is None and not env.ready:
        problem = env.refusal()
    if problem:
        return _refuse(result, events, problem)
    model = Path(request.model)
    if not model.is_dir():
        return _refuse(
            result,
            events,
            f"convert onnx reads a local checkpoint directory, and "
            f"{shareable_name(request.model)} is not one (a Hub id is not downloaded here)",
        )
    try:
        read = models.read_training_record(request.model)
    except (OSError, ValueError) as exc:
        return _refuse(result, events, f"its litetune.json cannot be read: {type(exc).__name__}")
    record = read[0] if read else None
    refused = record_refusal(model, record)
    if refused:
        return _refuse(result, events, refused)
    rules, identity, refused = _identify(request)
    if refused:
        return _refuse(result, events, refused)
    result.family = rules.family if rules is not None else None
    result.identity = shareable_name(identity)
    refused = family_refusal(result.family, identity)
    if refused:
        return _refuse(result, events, refused)
    size = size_of(identity)
    assert size is not None
    refused = config_refusal(model, size)
    if refused:
        return _refuse(result, events, refused)
    mode = (record or {}).get("prompt_mode")
    result.prompt_mode = PromptMode(mode) if mode is not None else None
    for recipe in request.recipes:
        target = request.dir_for(recipe)
        if target.exists() or target.is_symlink():
            return _refuse(
                result,
                events,
                f"{target} already exists; nothing is written over it. Use another --output-dir",
            )
    _add(
        result.checks,
        events,
        Check.passed(
            REQUEST_CHECK,
            f"{result.family} ({result.identity}, {size.name}), recipes "
            f"{', '.join(request.recipes)}",
        ),
    )
    broken = models.provenance_error(request.model)
    if broken:
        result.limitations.append(broken)
    result.limitations.append(FAMILIES[result.family or ""])
    if result.prompt_mode is None:
        result.limitations.append(
            "the checkpoint has no litetune.json naming its prompt mode; the folder's runtime "
            "renders every prompt through the chat template, which is right only for a "
            "checkpoint trained on rendered prompts"
        )

    try:
        if request.auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
        logger.exception("provisioning %s failed", env.name)
        return _env_failed(result, events, f"{env.name}: {type(exc).__name__}: {exc}")
    if not env.ready:
        return _env_failed(result, events, f"environment {env.name!r} {env.unready_detail}")
    _add(result.checks, events, Check.passed(ENV_CHECK, f"{env.name} ({env.identity}) ready"))
    result.toolchain = resolve_toolchain(env)
    if not result.toolchain.available:
        result.limitations.append(
            f"which versions the {env.name} environment holds was not read: "
            f"{result.toolchain.unresolved_reason}"
        )
    try:
        request.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.exception("could not make %s", request.output_dir)
        _add(
            result.checks,
            events,
            Check.unchecked(OUTPUT_CHECK, f"{request.output_dir} could not be made: {exc}"),
        )
        result.not_attempted = tuple(request.recipes)
        events.stage_finished(result.outcome.value, attempted=0)
        return result
    for recipe in request.recipes:
        export = OnnxExport(recipe=recipe, checks=CheckSet(name=f"convert:onnx:{recipe}"))
        result.exports.append(export)
        _build_one(request, result, export, events)
    events.stage_finished(result.outcome.value, attempted=len(result.exports))
    return result


def _env_failed(result: OnnxExportResult, events: EventStream, detail: str) -> OnnxExportResult:
    _add(result.checks, events, Check.unchecked(ENV_CHECK, detail))
    result.not_attempted = tuple(result.request.recipes)
    result.limitations.append(f"nothing was built: {detail}")
    events.stage_finished(result.outcome.value, attempted=0)
    return result


class _RecipeStopped(Exception):
    """One recipe's build stopped; its check is already recorded."""


@dataclass(frozen=True)
class _Staging:
    root: Path

    @property
    def out(self) -> Path:
        return self.root / "out"

    @property
    def cache(self) -> Path:
        return self.root / "cache"


def _needles(request: OnnxExportRequest, staging: _Staging) -> list[bytes]:
    """Every local path this run knows of, in the forms `local_paths` gives."""
    recorded = models.recorded_identity(request.model)
    return local_paths(
        request.model,
        staging.root,
        request.output_dir,
        request.base_model if is_local_path(request.base_model) else None,
        recorded if is_local_path(recorded) else None,
    )


def _build_one(
    request: OnnxExportRequest, result: OnnxExportResult, export: OnnxExport, events: EventStream
) -> None:
    """Build, probe, scrub and publish one recipe. Every outcome is a check on `export`."""
    recipe = export.recipe
    staging = _Staging(request.output_dir / f".{recipe}.partial-{os.getpid()}")
    try:
        staging.root.mkdir()
    except OSError as exc:
        _add(
            export.checks,
            events,
            Check.unchecked(
                BUILD_CHECK.format(recipe=recipe), f"the staging folder could not be made: {exc}"
            ),
        )
        return
    try:
        _build(request, export, events, staging)
        scrubbed = _scrub(export, events, staging)
        probe = _probe(request, export, events, staging)
        needles = _needles(request, staging)
        files = _checked_files(export, events, staging, scrubbed, needles)
        report = _folder_report(request, result, export, staging, files, scrubbed, probe, needles)
        _publish(request, export, events, staging, files, report, needles)
    except _RecipeStopped:
        pass
    except Exception as exc:  # noqa: BLE001 -- one recipe's fault must not lose the others'
        logger.exception("building %s stopped", recipe)
        _add(
            export.checks,
            events,
            Check.unchecked(
                FOLDER_CHECK.format(recipe=recipe),
                f"{type(exc).__name__}: {exc}; nothing published",
            ),
        )
    finally:
        _remove_staging(result, staging)


def _remove_staging(result: OnnxExportResult, staging: _Staging) -> None:
    if not staging.root.exists():
        return
    try:
        shutil.rmtree(staging.root)
    except OSError as exc:
        logger.exception("the staging folder %s was not removed", staging.root)
        result.limitations.append(f"the staging folder {staging.root} was not removed: {exc}")


def builder_argv(model: PurePath, out: PurePath, cache: PurePath, recipe: str) -> list[str]:
    """The builder's command line inside the environment."""
    return [
        "python",
        "-m",
        BUILDER_MODULE,
        "-i",
        str(model),
        "-o",
        str(out),
        "-p",
        RECIPES[recipe],
        "-e",
        EXECUTION_PROVIDER,
        "-c",
        str(cache),
    ]


def recorded_argv(recipe: str) -> list[str]:
    """`builder_argv` as the report records it: no local path, and the same text on every system."""
    return builder_argv(
        PurePosixPath("<checkpoint>"),
        PurePosixPath("<output>", recipe),
        PurePosixPath("<cache>"),
        recipe,
    )


def _stop(checks: CheckSet, events: EventStream, check: Check) -> NoReturn:
    _add(checks, events, check)
    raise _RecipeStopped(check.name)


def _build(
    request: OnnxExportRequest, export: OnnxExport, events: EventStream, staging: _Staging
) -> None:
    name = BUILD_CHECK.format(recipe=export.recipe)
    argv = builder_argv(Path(request.model).absolute(), staging.out, staging.cache, export.recipe)
    events.note(f"building {export.recipe} with onnxruntime-genai's builder", recipe=export.recipe)
    try:
        proc = request.build_env.run(argv, timeout=request.timeout_s, env={"HF_HUB_OFFLINE": "1"})
    except subprocess.TimeoutExpired:
        _stop(
            export.checks, events, Check.unchecked(name, f"no result within {request.timeout_s}s")
        )
    except OSError as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the builder could not be started: {type(exc).__name__}: {exc}"),
        )
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"{reading.describe('the builder')}: {said}"),
        )
    if proc.returncode != 0:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the builder exited {proc.returncode}: {said}"),
        )
    missing = [n for n in (GENAI_CONFIG, "model.onnx") if not (staging.out / n).is_file()]
    if missing:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the builder exited 0 and wrote no {', '.join(missing)}"),
        )
    _add(export.checks, events, Check.passed(name, f"-p {RECIPES[export.recipe]} -e cpu"))


def _scrub(export: OnnxExport, events: EventStream, staging: _Staging) -> dict[str, list[str]]:
    try:
        return scrub_vocab_file(staging.out)
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.failed(
                FOLDER_CHECK.format(recipe=export.recipe),
                f"the builder's {TOKENIZER_CONFIG} could not be read: {exc}",
            ),
        )


def scrub_vocab_file(folder: Path) -> dict[str, list[str]]:
    """Remove `vocab_file` from the folder's tokenizer_config.json. Returns what was removed,
    by file and key name; never the value, which is a local path.

    The folder carries no tokenizer.model for it to name, and onnxruntime-genai reads
    tokenizer.json. Raises `ValueError` for a file that is not a JSON object."""
    path = folder / TOKENIZER_CONFIG
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{TOKENIZER_CONFIG} holds {type(data).__name__}, not an object")
    if "vocab_file" not in data:
        return {}
    del data["vocab_file"]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {TOKENIZER_CONFIG: ["vocab_file"]}


def _checked_files(
    export: OnnxExport,
    events: EventStream,
    staging: _Staging,
    scrubbed: dict[str, list[str]],
    needles: Sequence[bytes],
) -> FolderDigest:
    name = FOLDER_CHECK.format(recipe=export.recipe)
    files, leaks = folder_digests(staging.out, needles)
    if leaks:
        # Which file, never which path: the path is what must not travel.
        _stop(
            export.checks,
            events,
            Check.failed(
                name,
                f"{', '.join(sorted(leaks))} name a local path (the checkpoint's, the base "
                "model's, the output folder's or the home folder's); nothing was published",
            ),
        )
    removed = ", ".join(f"{k} from {f}" for f, keys in scrubbed.items() for k in keys)
    _add(
        export.checks,
        events,
        Check.passed(
            name,
            f"{len(files)} files, no local path in any"
            + (f"; removed {removed}" if removed else ""),
        ),
    )
    return files


# -- the probe ------------------------------------------------------------------------------------


class ProbeSpec(TypedDict):
    folder: str
    checkpoint: str
    answer: str


# Where a probe stopped, and which of those are statements about the folder.
PROBE_PHASES: Final = ("import", "hf_tokenizer", "og_load", "og_render", "compare")
FOLDER_PHASES: Final = frozenset({"og_load", "og_render", "compare"})


def _probe(
    request: OnnxExportRequest, export: OnnxExport, events: EventStream, staging: _Staging
) -> dict[str, Any]:
    """Load the folder as an app does, render and encode one message through it, and compare
    that with transformers' rendering of the checkpoint's own tokenizer."""
    name = PROBE_CHECK.format(recipe=export.recipe)
    script = staging.root / PROBE_SCRIPT_NAME
    spec_path, answer = staging.root / "probe_spec.json", staging.root / "probe_answer.json"
    script.write_text(_PROBE_SCRIPT, encoding="utf-8")
    spec: ProbeSpec = {
        "folder": str(staging.out),
        "checkpoint": str(Path(request.model).absolute()),
        "answer": str(answer),
    }
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    try:
        proc = request.build_env.run(
            ["python", str(script), str(spec_path)],
            timeout=PROBE_TIMEOUT_S,
            env={"HF_HUB_OFFLINE": "1"},
        )
    except subprocess.TimeoutExpired:
        _stop(export.checks, events, Check.unchecked(name, f"no result within {PROBE_TIMEOUT_S}s"))
    except OSError as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the probe could not be started: {type(exc).__name__}: {exc}"),
        )
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"{reading.describe('the probe')}: {said}"),
        )
    if proc.returncode != 0:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the probe exited {proc.returncode}: {said}"),
        )
    try:
        got = json.loads(answer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the probe exited 0 with no readable answer ({exc}): {said}"),
        )
    check = probe_verdict(name, got)
    if check.outcome is not Outcome.PASSED:
        _stop(export.checks, events, check)
    _add(export.checks, events, check)
    return {
        "versions": got.get("versions"),
        "sentinel_tokens": len(got["og_ids"]),
        "rendering_matches_transformers": True,
    }


def _ids(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(i, int) and not isinstance(i, bool) for i in value
    )


def probe_verdict(name: str, got: Any) -> Check:
    """The probe's answer as a check: failed only for what the folder did, could-not-check for
    anything the harness did or an answer that is not one."""
    if not isinstance(got, dict):
        return Check.unchecked(name, f"the probe's answer is not an object: {got!r:.200}")
    if got.get("ok") is not True:
        phase = got.get("phase")
        reason = str(got.get("reason"))[-600:]
        if phase in FOLDER_PHASES:
            return Check.failed(
                name, f"onnxruntime-genai stopped at {phase} on the folder: {reason}"
            )
        return Check.unchecked(name, f"the probe stopped at {phase!r}, not at the folder: {reason}")
    same_text, same_ids = got.get("same_text"), got.get("same_ids")
    if not (isinstance(same_text, bool) and isinstance(same_ids, bool)) or not (
        _ids(got.get("og_ids")) and _ids(got.get("hf_ids"))
    ):
        return Check.unchecked(name, "the probe's answer does not say what it compared")
    if same_text is True and same_ids is True:
        versions = got.get("versions")
        version = versions.get("onnxruntime-genai") if isinstance(versions, dict) else None
        return Check.passed(
            name,
            f"onnxruntime-genai {version} loaded the folder and rendered one message as "
            "transformers does, text and ids",
        )
    return Check.failed(
        name,
        "onnxruntime-genai renders one message differently from transformers with the "
        f"checkpoint's tokenizer (text identical: {same_text}, ids identical: {same_ids}); an "
        "app would send the model a prompt it was not trained on",
        observed={k: got.get(k) for k in ("og_tail", "hf_tail", "og_ids", "hf_ids")},
    )


# -- the report and the publish -------------------------------------------------------------------


def _folder_report(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    export: OnnxExport,
    staging: _Staging,
    files: FolderDigest,
    scrubbed: dict[str, list[str]],
    probe: dict[str, Any],
    needles: Sequence[bytes],
) -> OnnxFolderReport:
    """The convert.json written into the folder: the result for this recipe, with no local
    path in it (the folder is the thing that is shared)."""
    search, unread = read_search(staging.out)
    differences = generation_config_differences(search, Path(request.model))

    def local(text: str) -> bool:
        return any(n in text.encode("utf-8") for n in needles)

    shareable = [t for t in result.limitations if not local(t)]
    limitations = [NOT_VERIFIED, CPU_ONLY, *shareable]
    if len(shareable) < len(result.limitations):
        limitations.append(PATH_LEFT_OUT)
    if unread:
        limitations.append(f"which settings an app gets from the folder is not known: {unread}")
    said = sampling_limitation(search)
    if said:
        limitations.append(said)
    if differences:
        shown = ", ".join(
            f"{k} {json.dumps(v['folder'])} (the checkpoint's generation_config.json: "
            f"{json.dumps(v['checkpoint'])})"
            for k, v in differences.items()
        )
        limitations.append(
            f"the builder's search block differs from the checkpoint's generation config: {shown}"
        )
    if result.family == "gemma-3-text":
        limitations.append(GEMMA3_LATER_TURNS)
    checks = [*result.checks.checks, *export.checks.checks]
    so_far = CheckSet(name="so far", checks=list(checks))
    toolchain = result.toolchain
    return OnnxFolderReport(
        recipe=export.recipe,
        family=result.family or "",
        identity=result.identity or "",
        prompt_mode=result.prompt_mode.value if result.prompt_mode else None,
        outcome=so_far.outcome.value,
        checks=tuple(
            c.as_dict() if not local(c.detail) else {**c.as_dict(), "detail": PATH_LEFT_OUT}
            for c in checks
        ),
        request={
            "model": shareable_name(request.model),
            "base_model": shareable_name(request.base_model) if request.base_model else None,
            "recipe": export.recipe,
            "timeout_s": request.timeout_s,
        },
        environment={"name": request.build_env.name, "identity": request.build_env.identity},
        toolchain=dict(toolchain.resolved) if toolchain is not None else None,
        files=files,
        sampling_defaults=search,
        settings_not_applied=settings_not_applied(search),
        generation_config_differences=differences,
        scrubbed=scrubbed,
        probe=probe,
        limitations=tuple(limitations),
    )


RENAME_EXCL_METHOD: Final = "renamex_np(RENAME_EXCL), one rename that does not replace"
RENAME_NOREPLACE_METHOD: Final = "renameat2(RENAME_NOREPLACE), one rename that does not replace"
WINDOWS_METHOD: Final = "os.rename, which on Windows raises FileExistsError for an existing target"
FALLBACK_METHOD: Final = (
    "an existence check and os.rename, since this system has no rename that refuses an existing "
    "target: a folder created between the two would be replaced"
)
# <sys/stdio.h> on macOS; <linux/fs.h> on Linux, with AT_FDCWD from <fcntl.h>.
_RENAME_EXCL: Final = 0x00000004
_RENAME_NOREPLACE: Final = 1
_AT_FDCWD: Final = -100
# What a system without the primitive, or a filesystem that does not take its flag, answers.
_UNSUPPORTED: Final = frozenset({errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP})


def _native_rename_no_replace(src: Path, dst: Path) -> str | None:
    """Rename `src` to `dst` with the system call that refuses an existing `dst`; the method's
    name, or None when this system has no such call. Raises `OSError` from the call."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(src), os.fsencode(dst)
    if sys.platform == "darwin":
        call = getattr(libc, "renamex_np", None)
        if call is None:
            return None
        result = call(old, new, ctypes.c_uint(_RENAME_EXCL))
        return _renamed_or_raise(result, dst, RENAME_EXCL_METHOD)
    if sys.platform.startswith("linux"):
        call = getattr(libc, "renameat2", None)
        if call is None:  # glibc before 2.28
            return None
        result = call(_AT_FDCWD, old, _AT_FDCWD, new, ctypes.c_uint(_RENAME_NOREPLACE))
        return _renamed_or_raise(result, dst, RENAME_NOREPLACE_METHOD)
    return None


def _renamed_or_raise(result: int, dst: Path, method: str) -> str:
    """The method's name when the system call returned 0; otherwise its errno as `OSError`."""
    import ctypes

    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(dst))
    return method


def rename_no_replace(src: Path, dst: Path) -> str:
    """Move the folder `src` to `dst` in one rename that never replaces what is at `dst`
    (`FileExistsError` then). Returns how.

    Windows: `os.rename` raises FileExistsError when `dst` exists (the CPython documentation of
    `os.rename`: "On Windows, if dst exists a FileExistsError is always raised")."""
    if sys.platform == "win32":
        os.rename(src, dst)
        return WINDOWS_METHOD
    try:
        method = _native_rename_no_replace(src, dst)
    except OSError as exc:
        if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(exc.errno, f"{dst} exists", str(dst)) from exc
        if exc.errno not in _UNSUPPORTED:
            raise
        method = None
    if method is not None:
        return method
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, f"{dst} exists", str(dst))
    os.rename(src, dst)
    return FALLBACK_METHOD


def _publish(
    request: OnnxExportRequest,
    export: OnnxExport,
    events: EventStream,
    staging: _Staging,
    files: FolderDigest,
    report: OnnxFolderReport,
    needles: Sequence[bytes],
) -> None:
    name = PUBLISH_CHECK.format(recipe=export.recipe)
    text = json.dumps(report.as_dict(), indent=2, ensure_ascii=False, default=str) + "\n"
    if any(n in text.encode("utf-8") for n in needles):
        # A defect here, not in the model: the report is built from names, not paths.
        _stop(export.checks, events, Check.unchecked(name, "the report would name a local path"))
    target = request.dir_for(export.recipe)
    (staging.out / REPORT_NAME).write_text(text, encoding="utf-8")
    try:
        method = rename_no_replace(staging.out, target)
    except OSError as exc:
        logger.exception("publishing %s failed", target)
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"{target} was not published: {exc}; nothing was published"),
        )
    export.folder, export.files = target, files
    _add(
        export.checks,
        events,
        Check.passed(
            name, f"{target} ({files.total_bytes:,} bytes in {len(files)} files), by {method}"
        ),
    )
    events.artifact(str(target), name=f"onnx {export.recipe}", verified=False)


# -- reading a folder back ------------------------------------------------------------------------


@dataclass(frozen=True)
class OnnxFolder:
    """A folder onnxruntime-genai loads, as `verify` sees it."""

    path: Path
    files: FolderDigest | None
    # The convert.json in it, when it is this module's and describes these files.
    report: OnnxFolderReport | None
    # Why there is no report; None when there is one.
    report_problem: str | None

    @property
    def family(self) -> str | None:
        return self.report.family if self.report is not None else None

    @property
    def recipe(self) -> str | None:
        return self.report.recipe if self.report is not None else None

    @property
    def convert_json_matches(self) -> bool:
        return self.report is not None


def is_onnx_folder(path: Path) -> bool:
    """Whether `path` is a folder onnxruntime-genai would load: it holds genai_config.json."""
    return path.is_dir() and (path / GENAI_CONFIG).is_file()


def onnx_subfolders(path: Path) -> list[str]:
    """The folders inside `path` that are ONNX folders: a convert output root's recipes."""
    if not path.is_dir() or is_onnx_folder(path):
        return []
    try:
        return sorted(p.name for p in path.iterdir() if is_onnx_folder(p))
    except OSError:
        return []


def onnx_folder(path: Path) -> OnnxFolder | None:
    """`path` as an ONNX folder, its files hashed once and its report read; None when it is not
    one (`is_onnx_folder`)."""
    if not is_onnx_folder(path):
        return None
    try:
        files, _ = folder_digests(path)
    except OSError as exc:
        logger.exception("could not read the files of %s", path)
        return OnnxFolder(
            path, None, None, f"its files could not be read ({type(exc).__name__}: {exc})"
        )
    report_path = path / REPORT_NAME
    if not report_path.is_file():
        return OnnxFolder(
            path, files, None, f"it has no {REPORT_NAME}, so what built it is not recorded"
        )
    try:
        loaded = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return OnnxFolder(path, files, None, f"its {REPORT_NAME} cannot be read: {exc}")
    try:
        report, problem = OnnxFolderReport.parse(loaded)
    except Exception as exc:  # noqa: BLE001 -- a report that cannot be read is not trusted
        logger.exception("could not read the report of %s", path)
        return OnnxFolder(
            path, files, None, f"its {REPORT_NAME} cannot be read: {type(exc).__name__}: {exc}"
        )
    if report is None:
        return OnnxFolder(path, files, None, problem)
    if report.files.as_dict() != files.as_dict():
        return OnnxFolder(
            path,
            files,
            None,
            f"its {REPORT_NAME} does not describe the files beside it (names, sizes or sha256 "
            "differ), so what it says about them is not taken",
        )
    return OnnxFolder(path, files, report, None)


def summarise(result: OnnxExportResult) -> list[str]:
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {result.request.model} ({result.family or 'unknown family'}): ONNX for "
        f"onnxruntime-genai, {', '.join(result.request.recipes)}",
    ]
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for export in result.exports:
        if export.files is not None:
            lines.append(f"  {export.recipe}: {export.files.total_bytes:,} bytes — {export.folder}")
        for check in export.checks.checks:
            if check.outcome is not Outcome.PASSED:
                lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    if any(e.published for e in result.exports):
        lines.append(f"  note: {NOT_VERIFIED}")
    return lines


# Runs inside envs.ONNX_EXPORT. Spec: `ProbeSpec`. Writes the answer:
#   {"ok": true, "versions", "same_text", "same_ids", "og_ids", "hf_ids", "og_tail", "hf_tail"}
#   or {"ok": false, "phase": one of PROBE_PHASES, "reason"}; exits 0 once it is written.
_PROBE_SCRIPT = (
    r'''
"""Load an onnxruntime-genai folder as an app does and render one message through it."""
import importlib.metadata
import json
import sys
import traceback

SENTINEL = "litetune onnx probe 5c3e: what is two plus two?"
VERSIONED = ("onnxruntime-genai", "onnxruntime", "transformers", "torch", "onnx", "onnx-ir",
             "onnxscript", "tokenizers", "numpy")


class Stopped(Exception):
    def __init__(self, phase, exc):
        super().__init__(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}")
        self.phase = phase
'''
    + RENDERING_SOURCE
    + r"""

def versions():
    out = {}
    for name in VERSIONED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def phase(name, fn):
    try:
        return fn()
    except Exception as exc:
        raise Stopped(name, exc) from exc


def main(spec):
    og = phase("import", lambda: __import__("onnxruntime_genai"))
    transformers = phase("import", lambda: __import__("transformers"))
    hf = phase("hf_tokenizer",
               lambda: transformers.AutoTokenizer.from_pretrained(spec["checkpoint"]))
    hf_text, add_special = phase("hf_tokenizer", lambda: render_prompt(hf, SENTINEL, True))
    hf_ids = phase("hf_tokenizer", lambda: [
        int(i) for i in hf(hf_text, add_special_tokens=add_special)["input_ids"]])
    tok = phase("og_load", lambda: og.Tokenizer(og.Model(spec["folder"])))
    messages = json.dumps([{"role": "user", "content": SENTINEL}])
    og_text = phase("og_render", lambda: tok.apply_chat_template(
        messages, add_generation_prompt=True))
    og_ids = phase("og_render", lambda: [int(i) for i in tok.encode(og_text)])
    return phase("compare", lambda: {
        "ok": True,
        "versions": versions(),
        "same_text": og_text == hf_text,
        "same_ids": og_ids == hf_ids,
        "og_ids": og_ids,
        "hf_ids": hf_ids,
        "og_tail": og_text[-120:],
        "hf_tail": hf_text[-120:],
    })


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    try:
        answer = main(spec)
    except Stopped as exc:
        answer = {"ok": False, "phase": exc.phase, "reason": str(exc)}
    with open(spec["answer"], "w", encoding="utf-8") as f:
        json.dump(answer, f)
"""
)
