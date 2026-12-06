"""`convert --format onnx`: a checkpoint as the folder onnxruntime-genai loads.

onnxruntime-genai's model builder (`python -m onnxruntime_genai.models.builder`, in
`envs.ONNX_EXPORT`) writes one flat folder per recipe: `genai_config.json`, `model.onnx` and
`model.onnx.data`, and the tokenizer files. That folder is what an app hands
`og.Model(folder)`; flutter_edge_ai's ONNX package loads exactly that layout, on the CPU.

What was measured, 2026-12-06 on an Apple M5 Pro CPU, onnxruntime-genai 0.20.0 (every number
below is from that work, on banking77 with 600 held-out rows, against litetune's float
reference):

- **fp32** reproduced the reference word for word on all 600 rows for a gemma-3-270m-it and a
  Qwen2.5-0.5B-Instruct tuned by litetune, and the runtime's own template and tokenizer gave the
  reference's ids on every row;
- **int8** (the builder's `-p int8`): cost -0.0017 (gemma) and +0.0017 (Qwen), both unresolved;
- **int4** (the builder's default, RTN block 32) cost gemma-3-270m-it 0.2583, resolved, and is
  refused here (`REFUSED_RECIPES`).

**Families** (`FAMILIES`): Gemma 3 text, Qwen 3 and Qwen 2.5. The others are refused with the
reason that applies (`REFUSED_FAMILIES`), as are decision, embedding and tool-calling
checkpoints and LoRA adapters: none of them is served by this folder the way it was trained.

**What reaches the folder.** The builder copies `tokenizer_config.json` from the checkpoint,
and a checkpoint `tune` wrote carries an absolute `vocab_file` there (`export.repair_vocab_file`
says why): it is removed (`scrub_vocab_file`), and the published folder is then searched for
the checkpoint's and the staging folder's absolute paths, which fails the recipe if found. The
builder also copies the checkpoint's sampling defaults into `genai_config.json`'s `search`
block; they stay, since that is what an app reads, and the report names them.

Each recipe is built into a staging folder beside its destination and renamed into place only
when its probe and its checks passed; nothing is written over an existing folder. Nothing here
says the folder is right: `litetune verify --model <folder>` measures it (`onnx_verify`).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from litetune import envs, models
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.prompt_mode import RENDERING_SOURCE

logger = logging.getLogger(__name__)

ONNX_SCHEMA = "litetune.convert.onnx/1"
REPORT_NAME = "convert.json"
GENAI_CONFIG = "genai_config.json"
TOKENIZER_CONFIG = "tokenizer_config.json"
BUILDER_MODULE = "onnxruntime_genai.models.builder"
EXECUTION_PROVIDER = "cpu"
# The builder took 5 to 32 s per export of a checkpoint of 1B parameters or fewer on an Apple
# M5 Pro (2026-12-06); the budget is for slower machines and larger sizes of the same families,
# and the probe gets its own.
DEFAULT_TIMEOUT_S = 3600
PROBE_TIMEOUT_S = 900

# The recipe names `--recipe` takes, and the builder's `-p` for each.
RECIPES: dict[str, str] = {"fp32": "fp32", "int8": "int8"}
REFUSED_RECIPES: dict[str, str] = {
    "int4": (
        "int4 is refused: the builder's default int4 (RTN, block 32) cost a tuned "
        "gemma-3-270m-it 0.2583 exact match against its float reference on 600 banking77 "
        "held-out rows, resolved (measured 2026-12-06). Use fp32 or int8"
    ),
}

# What was measured for each family on this path (2026-12-06, onnxruntime-genai 0.20.0).
FAMILIES: dict[str, str] = {
    "gemma-3-text": (
        "gemma-3-270m-it tuned on banking77, 600 held-out rows: fp32 identical to the float "
        "reference on 600 of 600, int8 cost -0.0017, unresolved; gemma-3-1b-it was not "
        "measured on this path"
    ),
    "qwen-2.5": (
        "Qwen2.5-0.5B-Instruct tuned on banking77, 600 held-out rows: fp32 identical to the "
        "float reference on 600 of 600, int8 cost +0.0017, unresolved; no other size was "
        "measured on this path"
    ),
    "qwen-3": (
        "Qwen3-0.6B: the runtime's template and ids matched transformers on one smoke prompt "
        "(an int4 build); fp32 and int8 were not measured on this path"
    ),
}
REFUSED_FAMILIES: dict[str, str] = {
    "minicpm5": (
        "onnxruntime-genai 0.20.0's tokenizer refuses MiniCPM5's (`Invalid regex: \\p{N}+`, "
        "measured 2026-12-06), and an app tokenizes with it"
    ),
    "functiongemma": (
        "onnxruntime-genai 0.20.0's template engine fails on FunctionGemma's template given "
        "tools (`Trying to access property 'name' on null!`, measured 2026-12-06), so the tool "
        "path cannot be served from this folder"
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
GEMMA4_REFUSAL = (
    "onnxruntime-genai 0.20.0's builder routes Gemma 4 to a class written for "
    "gemma-4-26B-A4B, text only (its builder.py, read 2026-12-06); no Gemma 4 checkpoint was "
    "built here"
)
UNKNOWN_FAMILY_REFUSAL = (
    "litetune has measured this path for Gemma 3 text, Qwen 3 and Qwen 2.5 only, and has no "
    "rules naming this checkpoint's family"
)

# The one switch for a platform this path is refused on, by `sys.platform`. Empty: every pin of
# both environments publishes a win_amd64 wheel (`wheels`), and no platform has been found to
# fail.
REFUSED_PLATFORMS: frozenset[str] = frozenset()

REQUEST_CHECK = "onnx request"
ENV_CHECK = "onnx environment"
BUILD_CHECK = "onnx build {recipe}"
PROBE_CHECK = "onnx probe {recipe}"
FOLDER_CHECK = "onnx folder {recipe}"
PUBLISH_CHECK = "onnx publish {recipe}"

NOT_VERIFIED = (
    "not verified: a folder the builder wrote and the runtime loaded is not a measured model. "
    "Run `litetune verify --model <folder> --reference <checkpoint> --data <held-out>`"
)
GEMMA3_LATER_TURNS = (
    "a later turn: onnxruntime-genai 0.20.0's apply_chat_template of one Gemma 3 user message "
    "starts with <bos>, which the template's rendering of the whole conversation has only at "
    "its start (measured 2026-12-06), so an app that templates each new message alone and "
    "appends it puts a second <bos> mid-conversation; verify measures single-turn prompts"
)
CPU_ONLY = (
    "built for onnxruntime's CPU execution provider (`-e cpu`); no other provider was built "
    "for or measured"
)


class OnnxConvertError(ValueError):
    """`convert --format onnx` was asked for something it does not do. Said before anything
    runs; a statement about the request, never about a model."""


def host_refusal(platform: str = sys.platform) -> str | None:
    """Why this path does not run on `platform`, or None (`REFUSED_PLATFORMS`)."""
    if platform in REFUSED_PLATFORMS:
        return f"convert --format onnx is not supported on {platform}"
    return None


def recipe_problem(recipes: Sequence[str]) -> str | None:
    """Why `recipes` cannot be built, or None. There is no default recipe."""
    if not recipes:
        return (
            f"--format onnx needs --recipe; there is no default. One or both of "
            f"{', '.join(RECIPES)}"
        )
    for recipe in recipes:
        if recipe in REFUSED_RECIPES:
            return REFUSED_RECIPES[recipe]
        if recipe not in RECIPES:
            return (
                f"--format onnx builds {', '.join(RECIPES)}; {recipe!r} is not one of them "
                "(the .litertlm recipes are not ONNX ones)"
            )
    return None


def family_refusal(family: str | None) -> str | None:
    """Why a checkpoint of `family` is not converted to ONNX, or None."""
    if family in FAMILIES:
        return None
    if family is None:
        return UNKNOWN_FAMILY_REFUSAL
    if family in REFUSED_FAMILIES:
        return f"{family}: {REFUSED_FAMILIES[family]}"
    if family.startswith("gemma-4"):
        return f"{family}: {GEMMA4_REFUSAL}"
    return f"{family}: {UNKNOWN_FAMILY_REFUSAL}"


def record_refusal(model: Path, record: Mapping[str, Any] | None) -> str | None:
    """Why the checkpoint at `model` is not one this path serves as it was trained, or None."""
    from litetune.embedding_tune import DIRECTION as EMBEDDING_DIRECTION

    if (model / "adapter_config.json").exists():
        return (
            f"{model} is a LoRA adapter (it has adapter_config.json); --format onnx builds a "
            "whole checkpoint: convert the merged model `tune` wrote"
        )
    if record is None:
        return None
    if record.get("direction") == EMBEDDING_DIRECTION:
        return f"{model} is an embedding checkpoint; --format onnx builds generation models"
    if record.get("decision") is not None:
        return (
            f"{model} records a decision; a decision is measured by option scoring, which this "
            "path has no runtime side for"
        )
    if record.get("delivery") == "adapter":
        return (
            f"{model} records that `tune` delivered an adapter; --format onnx builds a whole "
            "checkpoint"
        )
    if record.get("declarations_sha256"):
        return (
            f"{model} records tool declarations: onnxruntime-genai 0.20.0's template engine "
            "failed on a template given tools (FunctionGemma's, measured 2026-12-06), and no "
            "tool path is measured on ONNX"
        )
    return None


@dataclass(frozen=True)
class OnnxExportRequest:
    model: str
    output_dir: Path
    recipes: Sequence[str]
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
        object.__setattr__(self, "recipes", tuple(cleaned))
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    def dir_for(self, recipe: str) -> Path:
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


@dataclass(frozen=True)
class OnnxExport:
    """One published folder."""

    recipe: str
    folder: Path
    files: dict[str, dict[str, Any]]
    report: dict[str, Any]

    @property
    def shipped_bytes(self) -> int:
        return sum(int(entry["bytes"]) for entry in self.files.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "folder": str(self.folder),
            "shipped_bytes": self.shipped_bytes,
            "files": self.files,
            "verified": False,
        }


@dataclass
class OnnxExportResult:
    request: OnnxExportRequest
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="convert:onnx"))
    family: str | None = None
    identity: str | None = None
    prompt_mode: str | None = None
    toolchain: dict[str, Any] | None = None
    exports: list[OnnxExport] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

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
            "prompt_mode": self.prompt_mode,
            "exports": [e.as_dict() for e in self.exports],
            "request": self.request.as_dict(),
            "toolchain": self.toolchain,
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
        }


def _add(result: OnnxExportResult, events: EventStream, check: Check) -> Check:
    result.checks.add(check)
    events.check(check)
    return check


def _cannot(result: OnnxExportResult, events: EventStream, detail: str) -> OnnxExportResult:
    """A refusal of the request: could-not-check, nothing attempted."""
    _add(result, events, Check.unchecked(REQUEST_CHECK, detail))
    events.stage_finished(result.outcome.value, attempted=0)
    return result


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
        return _cannot(result, events, problem)
    model = Path(request.model)
    if not model.is_dir():
        return _cannot(
            result,
            events,
            f"--format onnx reads a local checkpoint directory, and {request.model} is not one "
            "(a Hub id is not downloaded here)",
        )
    try:
        read = models.read_training_record(request.model)
    except (OSError, ValueError) as exc:
        return _cannot(result, events, f"{request.model}: its litetune.json: {exc}")
    record = read[0] if read else None
    refused = record_refusal(model, record)
    if refused:
        return _cannot(result, events, refused)
    recorded = models.recorded_identity(request.model)
    if request.base_model and recorded and not models.same_family(request.base_model, recorded):
        return _cannot(
            result,
            events,
            f"--base-model says {request.base_model!r} but the checkpoint records {recorded!r}, "
            "and they are different families; litetune will not pick one",
        )
    rules = models.identify(request.base_model or request.model)
    result.family = rules.family if rules is not None else None
    result.identity = request.base_model or recorded or request.model
    refused = family_refusal(result.family)
    if refused:
        return _cannot(result, events, refused)
    mode = (record or {}).get("prompt_mode")
    result.prompt_mode = mode if isinstance(mode, str) else None
    for recipe in request.recipes:
        target = request.dir_for(recipe)
        if target.exists() or target.is_symlink():
            return _cannot(
                result,
                events,
                f"{target} already exists; nothing is written over it. Use another --output-dir",
            )
    _add(
        result,
        events,
        Check.passed(
            REQUEST_CHECK,
            f"{result.family} ({result.identity}), recipes {', '.join(request.recipes)}",
        ),
    )
    broken = models.provenance_error(request.model)
    if broken:
        result.limitations.append(broken)
    result.limitations.append(f"measured on this path before: {FAMILIES[result.family or '']}")
    if result.prompt_mode is None:
        result.limitations.append(
            "the checkpoint has no litetune.json naming its prompt mode; the folder's runtime "
            "renders every prompt through the chat template, which is right only for a "
            "checkpoint trained on rendered prompts"
        )
    elif result.prompt_mode != "runtime_rendered":
        result.limitations.append(
            f"the checkpoint was trained {result.prompt_mode}, and an app renders each prompt "
            "through the folder's chat template; verify refuses to measure it that way"
        )

    try:
        if request.auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
        logger.exception("provisioning %s failed", env.name)
        return _env_failed(result, events, f"{env.name}: {type(exc).__name__}: {exc}")
    if not env.ready:
        return _env_failed(result, events, f"environment {env.name!r} {env.unready_detail}")
    _add(result, events, Check.passed(ENV_CHECK, f"{env.name} ({env.identity}) ready"))
    toolchain = resolve_toolchain(env)
    result.toolchain = toolchain.as_dict()
    if not toolchain.available:
        result.limitations.append(
            f"which versions the {env.name} environment holds was not read: "
            f"{toolchain.unresolved_reason}"
        )

    try:
        request.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.exception("could not make %s", request.output_dir)
        _add(
            result,
            events,
            Check.unchecked(REQUEST_CHECK, f"{request.output_dir} could not be made: {exc}"),
        )
        events.stage_finished(result.outcome.value, attempted=0)
        return result
    attempted = 0
    for recipe in request.recipes:
        attempted += 1
        _build_one(request, result, events, recipe)
    events.stage_finished(result.outcome.value, attempted=attempted)
    return result


def _env_failed(result: OnnxExportResult, events: EventStream, detail: str) -> OnnxExportResult:
    _add(result, events, Check.unchecked(ENV_CHECK, detail))
    result.limitations.append(f"nothing was built: {detail}")
    events.stage_finished(result.outcome.value, attempted=0)
    return result


class _RecipeStopped(Exception):
    """One recipe's build stopped; its check is already recorded."""


@dataclass
class _Staging:
    root: Path

    @property
    def out(self) -> Path:
        return self.root / "out"

    @property
    def cache(self) -> Path:
        return self.root / "cache"


def _build_one(
    request: OnnxExportRequest, result: OnnxExportResult, events: EventStream, recipe: str
) -> None:
    """Build, probe, scrub and publish one recipe. Every outcome is a check in `result`."""
    staging = _Staging(request.output_dir / f".{recipe}.partial-{os.getpid()}")
    try:
        staging.root.mkdir()
    except OSError as exc:
        _add(
            result,
            events,
            Check.unchecked(
                BUILD_CHECK.format(recipe=recipe),
                f"the staging folder {staging.root} could not be made: {exc}",
            ),
        )
        return
    try:
        _build(request, result, events, recipe, staging)
        scrubbed = _scrub(result, events, recipe, staging)
        probe = _probe(request, result, events, recipe, staging)
        files = _checked_files(request, result, events, recipe, staging, scrubbed)
        report = _folder_report(request, result, recipe, staging, files, scrubbed, probe)
        _publish(request, result, events, recipe, staging, files, report)
    except _RecipeStopped:
        pass
    except OSError as exc:
        # A file the run itself writes or reads could not be: nothing about the model.
        logger.exception("building %s stopped", recipe)
        _add(
            result,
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


def builder_argv(model: Path, out: Path, cache: Path, recipe: str) -> list[str]:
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
    """`builder_argv` as the report records it: no local path."""
    return builder_argv(Path("<checkpoint>"), Path(f"<output>/{recipe}"), Path("<cache>"), recipe)


def _build(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    events: EventStream,
    recipe: str,
    staging: _Staging,
) -> None:
    name = BUILD_CHECK.format(recipe=recipe)
    argv = builder_argv(Path(request.model).absolute(), staging.out, staging.cache, recipe)
    events.note(f"building {recipe} with onnxruntime-genai's model builder", recipe=recipe)
    try:
        proc = request.build_env.run(argv, timeout=request.timeout_s, env={"HF_HUB_OFFLINE": "1"})
    except subprocess.TimeoutExpired:
        _stop(result, events, Check.unchecked(name, f"no result within {request.timeout_s}s"))
    except OSError as exc:
        _stop(
            result,
            events,
            Check.unchecked(name, f"the builder could not be started: {type(exc).__name__}: {exc}"),
        )
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _stop(result, events, Check.unchecked(name, f"{reading.describe('the builder')}: {said}"))
    if proc.returncode != 0:
        _stop(result, events, Check.failed(name, f"the builder exited {proc.returncode}: {said}"))
    missing = [n for n in (GENAI_CONFIG, "model.onnx") if not (staging.out / n).is_file()]
    if missing:
        _stop(
            result,
            events,
            Check.failed(name, f"the builder exited 0 and wrote no {', '.join(missing)}"),
        )
    _add(result, events, Check.passed(name, f"-p {RECIPES[recipe]} -e {EXECUTION_PROVIDER}"))


def _stop(result: OnnxExportResult, events: EventStream, check: Check) -> NoReturn:
    _add(result, events, check)
    raise _RecipeStopped(check.name)


def _scrub(
    result: OnnxExportResult, events: EventStream, recipe: str, staging: _Staging
) -> dict[str, list[str]]:
    try:
        return scrub_vocab_file(staging.out)
    except (OSError, ValueError) as exc:
        _stop(
            result,
            events,
            Check.failed(
                FOLDER_CHECK.format(recipe=recipe),
                f"the builder's {TOKENIZER_CONFIG} could not be read: {exc}",
            ),
        )


def scrub_vocab_file(folder: Path) -> dict[str, list[str]]:
    """Remove `vocab_file` from the folder's tokenizer_config.json. Returns what was removed,
    by file and key name; never the value, which is a local path.

    The builder copies the checkpoint's tokenizer_config.json, and `tune` writes an absolute
    `vocab_file` there (`export.repair_vocab_file`); the folder carries no tokenizer.model for
    it to name, and onnxruntime-genai reads tokenizer.json. Raises `ValueError` for a file that
    is not a JSON object."""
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


def local_paths(*paths: Path) -> list[bytes]:
    """The byte strings a file would carry if it named one of `paths`: each as given made
    absolute, resolved, and as JSON writes it (a Windows path's backslashes doubled)."""
    found: list[str] = []
    for path in paths:
        for variant in (str(path.absolute()), str(path.resolve())):
            for text in (variant, json.dumps(variant)[1:-1]):
                if text not in found:
                    found.append(text)
    return [text.encode("utf-8") for text in found]


_CHUNK = 1 << 20


def digest_and_search(path: Path, needles: Sequence[bytes]) -> tuple[str, int, list[bytes]]:
    """The file's sha256 and size, and which of `needles` it contains, in one read."""
    import hashlib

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
    return digest.hexdigest(), size, found


def folder_digests(
    folder: Path, needles: Sequence[bytes] = ()
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Every file under `folder` but its report: {relative name: {bytes, sha256}}, and the
    files holding one of `needles`, with the ones they hold."""
    files: dict[str, dict[str, Any]] = {}
    leaks: dict[str, list[str]] = {}
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        name = path.relative_to(folder).as_posix()
        if name == REPORT_NAME:
            continue
        sha, size, found = digest_and_search(path, needles)
        files[name] = {"bytes": size, "sha256": sha}
        if found:
            leaks[name] = [n.decode("utf-8", "replace") for n in found]
    return files, leaks


def _checked_files(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    events: EventStream,
    recipe: str,
    staging: _Staging,
    scrubbed: dict[str, list[str]],
) -> dict[str, dict[str, Any]]:
    name = FOLDER_CHECK.format(recipe=recipe)
    needles = local_paths(Path(request.model), staging.root, request.output_dir)
    files, leaks = folder_digests(staging.out, needles)
    if leaks:
        # Which file, never which path: the path is what must not travel.
        _stop(
            result,
            events,
            Check.failed(
                name,
                f"{', '.join(sorted(leaks))} name a local path (the checkpoint's or the output "
                "folder's); nothing was published",
            ),
        )
    removed = ", ".join(f"{k} from {f}" for f, keys in scrubbed.items() for k in keys)
    _add(
        result,
        events,
        Check.passed(
            name,
            f"{len(files)} files, no local path in any"
            + (f"; removed {removed}" if removed else ""),
        ),
    )
    return files


def _probe(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    events: EventStream,
    recipe: str,
    staging: _Staging,
) -> dict[str, Any]:
    """Load the folder as an app does, render and encode one message through it, and compare
    that with transformers' rendering of the checkpoint's own tokenizer."""
    name = PROBE_CHECK.format(recipe=recipe)
    script, spec, answer = (
        staging.root / "onnx_probe.py",
        staging.root / "probe_spec.json",
        staging.root / "probe_answer.json",
    )
    script.write_text(_PROBE_SCRIPT, encoding="utf-8")
    spec.write_text(
        json.dumps(
            {
                "folder": str(staging.out),
                "checkpoint": str(Path(request.model).absolute()),
                "answer": str(answer),
            }
        ),
        encoding="utf-8",
    )
    try:
        proc = request.build_env.run(
            ["python", str(script), str(spec)],
            timeout=PROBE_TIMEOUT_S,
            env={"HF_HUB_OFFLINE": "1"},
        )
    except subprocess.TimeoutExpired:
        _stop(result, events, Check.unchecked(name, f"no result within {PROBE_TIMEOUT_S}s"))
    except OSError as exc:
        _stop(
            result,
            events,
            Check.unchecked(name, f"the probe could not be started: {type(exc).__name__}: {exc}"),
        )
    said = (proc.stderr or "").strip()[-600:] or "no stderr"
    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _stop(result, events, Check.unchecked(name, f"{reading.describe('the probe')}: {said}"))
    try:
        got = json.loads(answer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _stop(
            result,
            events,
            Check.unchecked(
                name, f"the probe exited {proc.returncode} with no answer ({exc}): {said}"
            ),
        )
    if not isinstance(got, dict):
        _stop(
            result,
            events,
            Check.unchecked(name, f"the probe's answer is not an object: {got!r:.200}"),
        )
    if not got.get("ok"):
        _stop(
            result,
            events,
            Check.failed(
                name,
                f"onnxruntime-genai could not load or render with the folder: "
                f"{str(got.get('reason'))[-600:]}",
            ),
        )
    if not got.get("same_text") or not got.get("same_ids"):
        _stop(
            result,
            events,
            Check.failed(
                name,
                "onnxruntime-genai renders one message differently from transformers with the "
                f"checkpoint's tokenizer (text identical: {bool(got.get('same_text'))}, ids "
                f"identical: {bool(got.get('same_ids'))}); an app would send the model a prompt "
                "it was not trained on",
                observed={k: got.get(k) for k in ("og_tail", "hf_tail", "og_ids", "hf_ids")},
            ),
        )
    probe = {
        "versions": got.get("versions"),
        "sentinel_tokens": len(got.get("og_ids") or []),
        "rendering_matches_transformers": True,
    }
    _add(
        result,
        events,
        Check.passed(
            name,
            f"onnxruntime-genai {(got.get('versions') or {}).get('onnxruntime-genai')} loaded the "
            "folder and rendered one message as transformers does, text and ids",
        ),
    )
    return probe


def sampling_defaults(folder: Path) -> dict[str, Any] | None:
    """genai_config.json's `search` block: the settings an app reads, as the builder copied
    them from the checkpoint."""
    try:
        config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.exception("could not read %s", folder / GENAI_CONFIG)
        return None
    search = config.get("search") if isinstance(config, dict) else None
    return dict(search) if isinstance(search, dict) else None


def sampling_limitation(search: Mapping[str, Any] | None) -> str | None:
    """What an app gets from the folder's search block that verify does not measure."""
    if not search:
        return None
    applied = {
        k: search[k]
        for k in ("do_sample", "top_k", "top_p", "temperature", "repetition_penalty")
        if k in search
    }
    sampling = search.get("do_sample") is True
    penalty = search.get("repetition_penalty") not in (None, 1.0)
    if not sampling and not penalty:
        return None
    shown = ", ".join(f"{k} {v}" for k, v in applied.items())
    return (
        f"genai_config.json carries the checkpoint's generation settings ({shown}), copied by "
        "the builder and left there because an app reads them: an app that honours them "
        + ("samples" if sampling else "penalises repetition")
        + ", while verify measures greedy decoding with repetition_penalty 1.0"
    )


def _folder_report(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    recipe: str,
    staging: _Staging,
    files: dict[str, dict[str, Any]],
    scrubbed: dict[str, list[str]],
    probe: dict[str, Any],
) -> dict[str, Any]:
    """The convert.json written into the folder: the result for this recipe, with no local
    path in it (the folder is the thing that is shared)."""
    search = sampling_defaults(staging.out)
    needles = local_paths(Path(request.model), staging.root, request.output_dir)
    shareable = [t for t in result.limitations if not any(n in t.encode("utf-8") for n in needles)]
    limitations = [NOT_VERIFIED, CPU_ONLY, *shareable]
    if len(shareable) < len(result.limitations):
        limitations.append(
            "a note naming a local path is left out of this file; the convert run's own report "
            "(--json) carries it"
        )
    said = sampling_limitation(search)
    if said:
        limitations.append(said)
    if result.family == "gemma-3-text":
        limitations.append(GEMMA3_LATER_TURNS)
    recipe_checks = [
        c.as_dict()
        for c in result.checks.checks
        if c.name in (REQUEST_CHECK, ENV_CHECK) or c.name.endswith(f" {recipe}")
    ]
    toolchain = result.toolchain or {}
    return {
        "schema": ONNX_SCHEMA,
        "direction": "llm",
        "kind": "onnx",
        "verified": False,
        "unverified_reason": NOT_VERIFIED,
        "outcome": Outcome.PASSED.value,
        "checks": recipe_checks,
        "request": {
            "model": Path(request.model).name,
            "base_model": request.base_model,
            "recipe": recipe,
            "timeout_s": request.timeout_s,
        },
        "environment": {"name": request.build_env.name, "identity": request.build_env.identity},
        "toolchain": toolchain.get("resolved"),
        "family": result.family,
        "family_measured": FAMILIES.get(result.family or ""),
        "identity": result.identity,
        "prompt_mode": result.prompt_mode,
        "recipe": recipe,
        "builder": {
            "argv": recorded_argv(recipe),
            "precision": RECIPES[recipe],
            "execution_provider": EXECUTION_PROVIDER,
        },
        "files": files,
        "shipped_bytes": sum(int(e["bytes"]) for e in files.values()),
        "sampling_defaults": search,
        "scrubbed": scrubbed,
        "probe": probe,
        "limitations": limitations,
    }


def _publish(
    request: OnnxExportRequest,
    result: OnnxExportResult,
    events: EventStream,
    recipe: str,
    staging: _Staging,
    files: dict[str, dict[str, Any]],
    report: dict[str, Any],
) -> None:
    name = PUBLISH_CHECK.format(recipe=recipe)
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n"
    leaked = [
        n
        for n in local_paths(Path(request.model), staging.root, request.output_dir)
        if n in text.encode("utf-8")
    ]
    if leaked:
        # A defect here, not in the model: the report is built from names, not paths.
        _stop(result, events, Check.unchecked(name, "the report would name a local path"))
    (staging.out / REPORT_NAME).write_text(text, encoding="utf-8")
    target = request.dir_for(recipe)
    try:
        # Atomic on one filesystem, and refused by the OS where `target` is a non-empty
        # folder; checked first because an empty one would be replaced.
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"{target} appeared while the recipe was built")
        os.rename(staging.out, target)
    except OSError as exc:
        logger.exception("publishing %s failed", target)
        _stop(result, events, Check.unchecked(name, f"{type(exc).__name__}: {exc}"))
    export = OnnxExport(recipe=recipe, folder=target, files=files, report=report)
    result.exports.append(export)
    _add(
        result,
        events,
        Check.passed(name, f"{target} ({export.shipped_bytes:,} bytes in {len(files)} files)"),
    )
    events.artifact(str(target), name=f"onnx {recipe}", verified=False)


@dataclass(frozen=True)
class OnnxFolder:
    """A folder onnxruntime-genai loads, as `verify` sees it."""

    path: Path
    # The convert.json in it when it is this module's, else None.
    report: dict[str, Any] | None
    # Why the report is missing or does not describe the files beside it; None when it does.
    report_problem: str | None
    files: dict[str, dict[str, Any]]

    @property
    def family(self) -> str | None:
        value = (self.report or {}).get("family")
        return value if isinstance(value, str) else None

    @property
    def recipe(self) -> str | None:
        value = (self.report or {}).get("recipe")
        return value if isinstance(value, str) else None

    @property
    def convert_json_matches(self) -> bool:
        return self.report is not None and self.report_problem is None


def is_onnx_folder(path: Path) -> bool:
    """Whether `path` is a folder onnxruntime-genai would load: it holds genai_config.json."""
    return path.is_dir() and (path / GENAI_CONFIG).is_file()


def onnx_folder(path: Path) -> OnnxFolder | None:
    """`path` as an ONNX folder, with its files hashed and its report read; None when it is
    not one (`is_onnx_folder`)."""
    if not is_onnx_folder(path):
        return None
    try:
        files, _ = folder_digests(path)
    except OSError as exc:
        logger.exception("could not read the files of %s", path)
        return OnnxFolder(
            path=path,
            report=None,
            report_problem=f"its files could not be read ({type(exc).__name__}: {exc})",
            files={},
        )
    report_path = path / REPORT_NAME
    report: dict[str, Any] | None = None
    problem: str | None = None
    if not report_path.is_file():
        problem = f"{path} has no {REPORT_NAME}, so what built it is not recorded"
    else:
        try:
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            loaded, problem = None, f"its {REPORT_NAME} cannot be read: {exc}"
        if isinstance(loaded, dict) and loaded.get("schema") == ONNX_SCHEMA:
            report = loaded
            if loaded.get("files") != files:
                problem = (
                    f"its {REPORT_NAME} does not describe the files beside it (names, sizes or "
                    "sha256 differ), so what it says about them is not taken"
                )
        elif problem is None:
            problem = f"its {REPORT_NAME} is not one `convert --format onnx` wrote"
    return OnnxFolder(path=path, report=report, report_problem=problem, files=files)


def summarise(result: OnnxExportResult) -> list[str]:
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {result.request.model} ({result.family or 'unknown family'}): ONNX for "
        f"onnxruntime-genai, {', '.join(result.request.recipes)}",
    ]
    for export in result.exports:
        lines.append(f"  {export.recipe}: {export.shipped_bytes:,} bytes — {export.folder}")
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    if result.exports:
        lines.append(f"  note: {NOT_VERIFIED}")
    return lines


# Runs inside envs.ONNX_EXPORT. Spec: {"folder", "checkpoint", "answer"}. Writes the answer:
#   {"ok": true, "versions", "same_text", "same_ids", "og_ids", "hf_ids", "og_tail", "hf_tail"}
#   or {"ok": false, "reason"}; exits 0 either way once the answer is written.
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


def main(spec):
    import onnxruntime_genai as og
    from transformers import AutoTokenizer

    model = og.Model(spec["folder"])
    tok = og.Tokenizer(model)
    messages = [{"role": "user", "content": SENTINEL}]
    og_text = tok.apply_chat_template(json.dumps(messages), add_generation_prompt=True)
    og_ids = [int(i) for i in tok.encode(og_text)]
    hf = AutoTokenizer.from_pretrained(spec["checkpoint"])
    hf_text, add_special = render_prompt(hf, SENTINEL, True)
    hf_ids = [int(i) for i in hf(hf_text, add_special_tokens=add_special)["input_ids"]]
    return {
        "ok": True,
        "versions": versions(),
        "same_text": og_text == hf_text,
        "same_ids": og_ids == hf_ids,
        "og_ids": og_ids,
        "hf_ids": hf_ids,
        "og_tail": og_text[-120:],
        "hf_tail": hf_text[-120:],
    }


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    try:
        answer = main(spec)
    except Exception as exc:
        answer = {"ok": False, "reason": f"{type(exc).__name__}: {exc}\n"
                                         f"{traceback.format_exc()[-1500:]}"}
    with open(spec["answer"], "w", encoding="utf-8") as f:
        json.dump(answer, f)
"""
)
