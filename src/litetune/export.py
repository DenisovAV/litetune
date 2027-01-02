"""`convert`: a checkpoint to `.litertlm`, one artifact per candidate recipe.

Two rules shape this module, and both come from measurement rather than taste.

**The quantization recipe is an output.** On a fully fine-tuned
`functiongemma-270m-it` over 640 held-out examples, float scored 0.9094,
`dynamic_wi8_afp32` 0.8906 and `weight_only_wi8_afp32` 0.9141 — the same bit
width, a file 0.04% larger, and 0.024 more exact match. `dynamic_wi8_afp32` is
the toolchain's own default, and its own docstring says "the model quality may
suffer due to the on-the-fly quantization. If quality is a concern, consider
using weight-only quantization." So this stage sweeps candidates and reports
what each one cost in bytes; nothing here picks a winner, because the axis that
separates those two artifacts is accuracy and that is `verify`'s to measure.

**A produced file is not a successful export.** Exit code zero plus an output
file is the failure mode of this whole toolchain: the export succeeds, the
artifact loads, and the model is wrong on first use. Every result this module
returns therefore carries `verified: False` and says what has not been
established, so a caller physically cannot report success on export alone.
Liveness lives in `litetune.liveness`, quality in `litetune.verify`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Final

from packaging.requirements import InvalidRequirement, Requirement

from litetune import (
    devices,
    envs,
    general_text,
    int4_gptq,
    int4_resume,
    int4_scales,
    int4_tune,
    litertlm_source,
    llm_audio,
    llm_images,
    llm_video,
    metrics,
    models,
    owned,
    template_checks,
    tower_types,
    wheels,
)
from litetune.checks import Check, CheckSet, Outcome, guard
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.owned import output_root
from litetune.prompt_mode import PromptMode
from litetune.recipes import (
    DEFINED_RECIPES,
    RecipeDefinitionError,
    definition_of,
    readback_definition,
    readback_recipe,
    resolve,
    source_of,
    toolchain_argument,
)
from litetune.recipes import head_int8 as recipe_head_int8
from litetune.recipes import tuned as tuned_recipe
from litetune.template_checks import PROBE_TEXT, ConversationCheck

logger = logging.getLogger(__name__)

EXPORT_SCHEMA = "litetune.export/1"

# The toolchain's default, and the one that costs accuracy. Named so that a
# sweep containing only this recipe can be flagged as such rather than reading
# as a deliberate choice.
EXTERNALIZE_FLAG = "--externalize_embedder"
"""The flag litetune passes unless the caller says otherwise.

With it the embedding is a section of its own and a tied table is stored twice, once for the
lookup and once for the output projection: a tuned gemma-3-270m-it at int8 is 284,692,656 bytes
without it and 455,759,152 with, the same replies on 600 rows. Without it the lookup and the
projection read one table, and on a Tesla T4 (Vulkan, LiteRT-LM 0.20.0) prefill ran at 1,026
tokens/s against 3,816 (MEASUREMENTS.md, "One table for the embedding and the head"); so it
stays on.
"""

TOOLCHAIN_DEFAULT_RECIPE = "dynamic_wi8_afp32"

# The flag as a plan carries it when the template is to be composed at export,
# and when it is to be chosen there between the rule's canonical template and
# the composed one.
COMPOSED_TEMPLATE_FLAG = f"{models.TEMPLATE_FLAG}={models.COMPOSED_TEMPLATE}"
CANONICAL_OR_COMPOSED_FLAG = f"{models.TEMPLATE_FLAG}={models.CANONICAL_OR_COMPOSED_TEMPLATE}"
WRITTEN_TEMPLATE_FLAGS = (COMPOSED_TEMPLATE_FLAG, CANONICAL_OR_COMPOSED_FLAG)
# Beside the recipes' directories, named for its content: two converts into one
# directory each get their own file, and one composed the same way is the same
# file. The leading underscore is one `_RECIPE_NAME_RE` cannot produce, so no
# recipe's directory can take the name.
COMPOSED_TEMPLATE_PREFIX = "_litetune-chat-template-"

# Up to 0.8.2 a decision checkpoint was exported with a second prefill
# signature of 8 tokens beside the default 128: on LiteRT-LM 0.18.0 option
# scoring re-prefilled one token per decision (mode `once`), which ran padded to
# 128 without it -- 142 ms against 23 ms per re-prefill, measured 2026-10-16.
# On the 0.19 line the #3561 fix leaves nothing to re-prefill (mode `plain`),
# and with a `prefill_8` signature an Intel Arc B390 under Direct3D 12
# answered wrong (MEASUREMENTS.md, "Why the decision failed on Intel Arc";
# google-ai-edge/LiteRT-LM#4460). So only 128 is named, the
# signature every decision bundle here was measured with; litert-torch 0.11.1's
# own default is 128 and 1024 (`EXPORTER_SETTINGS`).
PREFILL_FLAG = "--prefill_lengths"
DECISION_PREFILL_LENGTHS = "128"

# The exporter's flag that loads a litert-torch `ModelExtension` from a module or a `.py`
# file (litert-torch 0.11.1 `export_hf/export.py:470-472`); `convert` sets it itself for a
# picture checkpoint whose spec names one (`llm_images.PictureSpec.vision_extension`).
EXTENSION_FLAG = "--extension_modules"

EXPORTER_SETTINGS = (
    "--task=text_generation",
    f"{PREFILL_FLAG}={DECISION_PREFILL_LENGTHS}",
    "--cache_length=4096",
    "--llm_metadata_max_num_tokens_override=0",
    "--litert_lm_llm_metadata_override=none",
    "--use_jinja_template=True",
    f"{models.TEMPLATE_FLAG}=",
    "--single_token_embedder=False",
    "--apply_gpu_composites=False",
    "--use_rope_composite=False",
    "--externalize_weights=False",
)
"""What litetune passes for the settings litert-torch 0.11.1 would otherwise choose itself.

Its `export` starts from a target's settings and overlays the model family's
(`export_hf/export.py`, `_CPU_GPU_LLM_KWARGS` and `_resolve_plan`); these are the values
0.10.0.dev20260926 used for every text model. A flag the caller, the family's rule or a
picture or audio checkpoint sets wins over the one here (`ExportRequest.argv`). One is not
here, having no value that turns it off: `sliding_window_ring_buffer_size`, which its Gemma 4
12B extension sets (`model_ext/gemma4_unified/extension.py`), a size litetune has not run.

- `task`: unset, it is the family's, and Gemma 4's is pictures and text.
- `prefill_lengths`, `cache_length`: unset, 128 and 1024, and 32771.
- `llm_metadata_max_num_tokens_override`: unset, 4096 whatever the cache length; 0 leaves the
  cache length in the metadata.
- `litert_lm_llm_metadata_override`: unset, some families' metadata is a file fetched from
  LiteRT-LM's repository, which replaces the template and stop tokens litetune chose.
- `use_jinja_template`: unset beside the line above, off.
- `jinja_chat_template_override`: unset, Gemma 4 E2B's and E4B's is Google's template,
  whatever template the checkpoint carries (`model_ext/gemma4/metadata_builder.py`); empty,
  it is the checkpoint's own.
- `single_token_embedder`: unset, on for Gemma 4. The exporter turns it on itself with a vision
  or audio encoder.
- `apply_gpu_composites`: unset, on.
- `use_rope_composite`: on unless named, whatever `apply_gpu_composites` says.
- `externalize_weights`: unset, on. A Qwen3-0.6B bundle was 616 MB with it and 771 MB
  without, but the builder marks one with it as needing LiteRT-LM 0.19.0 or newer
  (`MIN_RUNTIME_VERSION_FOR_EXTERNAL_WEIGHTS` in litert-lm-builder 0.21.0).

On a Qwen3-0.6B tuned on banking77, at int8 on the CPU, 590 of 600 answers were
0.10.0.dev20260926's with litert-torch's own settings and 600 with these (2026-12-20).
"""

# What the exporter writes into the metadata as the bundle's sampler, when the caller asks.
SAMPLER_FLAGS = ("sampler_top_k", "sampler_top_p", "sampler_temperature")
CHAT_TEMPLATE_CHECK = "chat template"

KNOWN_RECIPES = (
    "dynamic_wi8_afp32",
    "weight_only_wi8_afp32",
    "dynamic_wi4_afp32",
    "weight_only_wi4_afp32",
    # Block-wise 4-bit: both measured on two tuned checkpoints over 600 rows
    # (MEASUREMENTS.md, "What four bits cost"), so neither is a name litetune
    # merely passes through. Leaving them out told a caller their recipe was
    # "not among the ones litetune has measured" while the README tabulated
    # what it cost.
    "dynamic_wi4b32_afp32",
    "dynamic_wi4b32_emb8_afp32",
    # No quantization, and 16-bit float weights (`fp32` and `fp16`): measured
    # 2026-12-08 on a gemma-3-270m-it tuned on banking77 over 600 held-out rows,
    # 0.0000 ±0.0000 and 0.0017 ±0.0033 cost on the CPU and on the GPU.
    "none",
    "weight_only_wf16_afp32",
)

# The two the README's table was produced with: same bit width, opposite ends
# of the accuracy result. A caller that wants a defensible minimum sweep wants
# these; it is offered, never applied by default -- see `ExportRequest.recipes`.
MEASURED_RECIPES = ("dynamic_wi8_afp32", "weight_only_wi8_afp32")

# What the GPU text executor computes activations in, unless the bundle says
# otherwise. Measured 2026-09-05 on one Snapdragon Galaxy S24 (SC-51E) with the
# tuned FunctionGemma bundle, native tool path, 20 rows, greedy:
#
#     activation            <pad> floods   tool name   exact   ms/prompt
#     (unset -> F16), GPU       14/20         3/20      2/20     16763
#     fp32, GPU                  0/20        20/20     15/20      1375
#     fp32_fp16, GPU             0/20        20/20     15/20      1406
#     fp32, CPU (repacked file)  0/20        20/20     14/20      2477
#
# The CPU row is the repacked file; the key is read only by the GPU executor.
# CPU on the unrepacked file scored the same 14/20 in every earlier run.
#
# The engine reports success either way: it loads, every call returns, no
# exception. Only the content betrays it. Google's own Mobile Actions bundle
# does the same (20/20 `<pad>` on GPU) and the Gallery pins it to
# `"accelerators": "cpu"`. LiteRT-LM's `engine_settings.cc` names the default
# -- "Text executor defaults to F16" -- and the override is a string in the
# prefill/decode section's metadata. Google's bundle does not carry it, and
# `export_hf` can only write `fp32_fp16` (via --experimental_use_mixed_precision).
#
# `fp32` rather than `fp32_fp16`: the two gave the same exact-match count
# (15/20) and latency within 2%, and `fp32` changes one metadata string while
# `--experimental_use_mixed_precision` also runs a graph pass. The model
# sections are not re-exported by the repack; the builder regenerates the
# bundle uuid and timestamp, and the size held because section padding
# absorbed the key.
GPU_ACTIVATION = "fp32"
GPU_ACTIVATION_KEY = "prefer_activation_type"


class GpuActivationState(str, Enum):
    """What a bundle's `prefer_activation_type` means for the GPU backend.

    Three states, one place. The value itself stays a free string because it
    is read back out of the bundle; what is closed is how litetune reads it.
    """

    UNSET = "unset"  # no declaration: the runtime's F16 default on the GPU
    SET = "set"  # carries GPU_ACTIVATION, written by litetune or found upstream
    DECLARED_UPSTREAM = "declared_upstream"  # carries something else, left as found

    @classmethod
    def of(cls, value: str | None) -> GpuActivationState:
        if value is None:
            return cls.UNSET
        if value == GPU_ACTIVATION:
            return cls.SET
        return cls.DECLARED_UPSTREAM


def describe_gpu_activation(value: str | None) -> str:
    """The one sentence both the check detail and the console line print."""
    state = GpuActivationState.of(value)
    if state is GpuActivationState.UNSET:
        return "GPU activations not set: an app that passes none gets F16 on the GPU"
    if state is GpuActivationState.SET:
        return f"GPU activations {value}"
    return f"GPU activations {value} (declared upstream, not {GPU_ACTIVATION})"


# For the whole repack (unpack, patch, pack, unpack again): a ceiling for a
# stalled tool, not a budget. A real repack of a 455 MB bundle finishes in
# seconds. Charged against the recipe's export timeout at the call site so a
# `--timeout-s` bound holds for export and repack together.
REPACK_TIMEOUT_S = 300
# The repack reads and writes the whole bundle several times, so its ceiling grows with
# the file: the repack of Qwen3.5-4B's float bundle, about 16 GB, did not finish within
# 300 s (2026-12-22, lora_project/measurements/2026-12-22-qwen35-4b-tools).
REPACK_SECONDS_PER_GIB = 120


def repack_timeout_for(artifact: Path) -> int:
    """The repack's ceiling for `artifact`: `REPACK_TIMEOUT_S`, and more for a larger file."""
    try:
        size = artifact.stat().st_size
    except OSError:
        return REPACK_TIMEOUT_S
    return REPACK_TIMEOUT_S + int(REPACK_SECONDS_PER_GIB * size / 2**30)


# Measured: a 285,577,392-byte artifact in 122 s on CPU for a 270M checkpoint.
# The ceiling is an order of magnitude above that so a larger checkpoint is not
# cut off mid-write, and low enough that a hung export is recorded as a
# non-result the same day rather than occupying a runner overnight.
DEFAULT_TIMEOUT_S = 1800

# What an export is allowed per GB of a local checkpoint's weights when no
# --timeout-s is given, never less than `DEFAULT_TIMEOUT_S`. The flat 1,800 s stopped
# a Qwen3-8B export (16.4 GB of bfloat16 weights) that took 1,935 s, and a Gemma 4
# 31B one (62.5 GB) that took 91 minutes. Measured 2026-12-18 on Xeon machines of 64
# and 96 vCPU, dynamic_wi8_afp32, litert-torch-nightly 0.10.0.dev20260926: 1.7B
# 369-488 s for 3.4 GB (~143 s/GB), 8B 1,727-1,935 s (~118 s/GB), 31B 5,473-5,525 s
# (~88 s/GB); the allowance is about twice the slowest.
EXPORT_SECONDS_PER_WEIGHT_GB = 300

# What a Hub id is allowed: its size is not on disk, and the exporter downloads it
# inside the same limit. Enough for the largest export measured three times over, and
# still the same day for one that hangs.
HUB_EXPORT_TIMEOUT_S = 21600


def default_export_timeout_s(model: str | Path) -> int:
    """The time an export of `model` gets when the caller names none."""
    path = Path(model)
    if not path.is_dir():
        return HUB_EXPORT_TIMEOUT_S
    files = [p for p in path.iterdir() if p.is_file()]
    # One format, as a load reads one: a directory can hold both.
    weights = [p for p in files if p.suffix == ".safetensors"] or [
        p for p in files if p.suffix == ".bin"
    ]
    weight_bytes = sum(p.stat().st_size for p in weights)
    return max(DEFAULT_TIMEOUT_S, int(weight_bytes / 1e9 * EXPORT_SECONDS_PER_WEIGHT_GB))


# `pip show` is metadata collection, not model work; if it has not answered in
# a minute the environment is broken in a way the export itself will surface.
TOOLCHAIN_TIMEOUT_S = 60

# Rendering one template over `template_checks.CONVERSATIONS` is Jinja2 alone,
# no model; the bound is for a stalled interpreter, not for the work.
CONVERSATION_TIMEOUT_S = 120
CONVERSATION_SCRIPT_NAME = "conversation_template.py"

# Export must not require an accelerator: it is a pure format conversion, so
# it has to run on a runner that has no GPU. Unlike training and the float
# reference, which run wherever `envs.resolve_device` finds a device, export's
# own device does not vary with the machine -- every export in this module
# reports `"backend": "cpu"` because every export is given this environment.
# Hiding the devices makes that true by construction rather than by trusting
# the exporter's default device selection -- which is also why the 122 s
# above is a CPU number: `export_recipe` has exactly one call site for the
# export subprocess, this dict is passed there unconditionally, and
# `--backend=gpu` never appears in `argv`, so nothing this module has ever
# exported ran anywhere else.
CPU_ONLY_ENV = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}

NO_ARTIFACT = "no artifact was produced, so there is nothing to verify"

NOT_VERIFIED = (
    "export produced this artifact and nothing has been run against it: liveness is not "
    "established and quality is unmeasured. A file of the right size that loads without "
    "error is the documented shape of a bad conversion, not evidence against one."
)

# Filesystem timestamp granularity is a whole second on some filesystems, so a
# file written immediately after the clock reading can carry an mtime just
# behind it.
_MTIME_SLACK_S = 2.0

# Recipe names reach the filesystem (one output directory each) and the command
# line, so they are constrained to a shape that cannot escape either.
_RECIPE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

_STDOUT_TAIL = 4000
_DETAIL_TAIL = 400


class NoRecipesRequested(ValueError):
    """Raised when a conversion would fall back to the toolchain's default recipe."""


class RecipesConflict(ValueError):
    """A sweep whose recipes one GPTQ run cannot serve together: refused before anything runs."""


def _tail(text: str, limit: int = _DETAIL_TAIL) -> str:
    stripped = (text or "").strip()
    return stripped[-limit:] if stripped else ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cpu_only_environ() -> dict[str, str]:
    """The overrides, not a whole environment.

    `StageEnv.run` builds the base -- the host's minus the variables that let
    it reach past the pins. Returning `dict(os.environ) | ...` from here, as
    this once did, handed `PYTHONPATH` straight back.
    """
    return dict(CPU_ONLY_ENV)


def _produced_files(directory: Path, since: float) -> list[Path]:
    """Files this run wrote, by mtime rather than by existence.

    "The file is there" is not the same claim as "this export wrote it". A
    directory reused between runs still holds the previous artifact, and an
    export that exits zero having written nothing would otherwise inherit it
    and read as a success. mtime also survives the overwrite case, which a
    before/after set difference does not.
    """
    if not directory.is_dir():
        return []
    cutoff = since - _MTIME_SLACK_S
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.stat().st_mtime >= cutoff)


# ---------------------------------------------------------------------------
# Toolchain provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Toolchain:
    """What the environment's pins resolved to, package by package.

    `declared` is the definition and `resolved` is what is installed. They are
    different facts: the definition pins direct requirements only, so the
    transitive set -- which is where a nightly's behaviour actually changed
    between 2026-08-26 and 2026-08-30 -- is recorded here or nowhere.
    """

    declared: tuple[str, ...]
    resolved: dict[str, str] = field(default_factory=dict)
    missing: tuple[str, ...] = ()
    unresolved_reason: str | None = None

    @classmethod
    def unknown(cls, reason: str, declared: Sequence[str] = ()) -> Toolchain:
        return cls(declared=tuple(declared), unresolved_reason=reason)

    @property
    def available(self) -> bool:
        return self.unresolved_reason is None and bool(self.resolved)

    def as_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "available": self.available,
            "declared": envs.shown_requirements(self.declared),
            "resolved": dict(self.resolved),
        }
        if self.missing:
            record["missing"] = list(self.missing)
        if self.unresolved_reason:
            record["reason"] = self.unresolved_reason
        return record


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_names(requirements: Sequence[str]) -> tuple[str, ...]:
    """Distribution names from pinned requirement strings, those that apply here.

    Read as pip reads them (`wheels.applies`): a requirement whose marker is
    false for this interpreter is not installed, so naming it would report a
    phantom "missing" entry.
    """
    names: list[str] = []
    environment = wheels.marker_environment()
    for requirement in requirements:
        if requirement.startswith(("http://", "https://", "file://")):
            # A direct URL carries no reliable distribution name; `pip show`
            # would report nothing for it, so it is left out rather than
            # producing a phantom "missing" entry.
            continue
        if not wheels.applies(requirement, environment):
            continue
        try:
            name = Requirement(requirement).name
        except InvalidRequirement:
            name = re.split(r"[=<>!~\[;@ ]", requirement.strip(), maxsplit=1)[0].strip()
        if name:
            names.append(name)
    return tuple(names)


def parse_pip_show(text: str) -> dict[str, str]:
    """`Name:`/`Version:` pairs out of `pip show`'s record blocks."""
    versions: dict[str, str] = {}
    name: str | None = None
    for line in text.splitlines():
        if line.startswith("Name:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("Version:") and name:
            versions[name] = line.split(":", 1)[1].strip()
            name = None
    return versions


def parse_pip_freeze(text: str) -> dict[str, str]:
    """`name==version` lines out of `pip freeze`.

    Non-version lines -- editable installs, direct URLs, `-e` entries -- are
    kept verbatim under their name so the record stays complete rather than
    silently dropping the packages hardest to reproduce.
    """
    versions: dict[str, str] = {}
    for raw in text.splitlines():
        # A direct URL is kept, and one can carry the credentials of the index
        # it was fetched from; the record is a manifest. Its user information
        # and query go; its fragment stays, since there pip writes the
        # archive's `#sha256=`, which is the provenance this record is for.
        line = envs.redact_text(raw.strip(), keep_fragment=True)
        if not line or line.startswith("#"):
            continue
        if "==" in line:
            name, _, version = line.partition("==")
            versions[name.strip()] = version.strip()
        elif line.startswith("-e ") or " @ " in line:
            name = line.removeprefix("-e ").split("@", 1)[0].strip().rstrip("/").split("/")[-1]
            versions[name or line] = line
    return versions


def resolve_toolchain(env: envs.StageEnv, timeout_s: int = TOOLCHAIN_TIMEOUT_S) -> Toolchain:
    """`pip freeze` inside the stage environment.

    Freeze, not `pip show`: show reports only the packages the environment
    *declares*, and those are already pinned in the definition. The change that
    broke packaging with `AttributeError: pad_token` between 2026-08-26 and
    2026-08-30 happened in the transitive closure, which show never reports. A
    record that cannot contain the thing it exists to catch is decoration.

    Provenance, not a check: this is deliberately never added to the result's
    `CheckSet`. A pip that will not answer says nothing about the artifact, and
    an UNCHECKED item there would turn a perfectly good export into "could not
    check" -- exactly the collapse `litetune.checks` exists to prevent, run in
    reverse.
    """
    declared = tuple(env.requirements)
    names = requirement_names(declared)
    if not names:
        return Toolchain.unknown("the environment declares no named requirements", declared)
    try:
        proc = env.run(["pip", "freeze", "--all"], timeout=timeout_s)
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.exception("could not read toolchain versions from environment %r", env.name)
        return Toolchain.unknown(f"{type(exc).__name__}: {exc}", declared)

    resolved = parse_pip_freeze(proc.stdout or "")
    if not resolved:
        return Toolchain.unknown(
            f"pip freeze exited {proc.returncode} and reported no packages: "
            f"{_tail(envs.redact_text(proc.stderr or '')) or 'no stderr'}",
            declared,
        )
    seen = {_canonical(n) for n in resolved}
    missing = tuple(n for n in names if _canonical(n) not in seen)
    return Toolchain(declared=declared, resolved=resolved, missing=missing)


def installed_version(toolchain: Toolchain, distribution: str) -> str | None:
    """What is actually installed, by canonical distribution name."""
    wanted = _canonical(distribution)
    for name, version in toolchain.resolved.items():
        if _canonical(name) == wanted:
            return version
    return None


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportRequest:
    """One conversion: one checkpoint, several candidate recipes.

    `recipes` has no default and an empty list is refused. Accepting a default
    here would reintroduce the exact configuration this stage exists to
    measure: `dynamic_wi8_afp32` is what the toolchain picks when nobody
    chooses, and it is the recipe that cost 0.024 exact match.
    """

    model: str
    output_dir: Path
    # Normalised to a de-duplicated tuple in __post_init__ so a caller may pass
    # whatever argparse handed it.
    recipes: Sequence[str]
    # Tri-state on purpose. `True`/`False` are the caller's answer; `None` means
    # they did not say and litetune's default applies. Collapsing that to a bool
    # in argparse made a defaulted flag indistinguishable from a typed one, so
    # `report.json` claimed the caller supplied a flag they had never heard of,
    # and the sentence explaining why Gemma 4 cannot export without it was never
    # printed. The default itself lives here and nowhere else: `cli` and `spec`
    # both used to carry their own, and the same job written two ways produced
    # artifacts differing by 171 MB that could not be compared on size at all.
    # What the per-family export rules key on, when `model` cannot serve.
    # After training, `model` is a directory, and a directory carries no
    # identity: `plan_export` matches on the model's *name*, so a local path
    # matches nothing and the family's required flags are silently not applied.
    # That is how a FunctionGemma checkpoint becomes a bundle typed
    # `gemma3`, with no tool-call channel and a template the runtime
    # cannot execute -- while the export succeeds and every check stays green.
    #
    # `config.json` cannot stand in for this: FunctionGemma and plain Gemma 3
    # both declare `model_type: gemma3_text` and need different overrides.
    base_model: str | None = None
    externalize_embedder: bool | None = None
    # Additional exporter flags, verbatim. Whatever `litetune.models` says this
    # family requires is merged in here by `__post_init__`, so no code path --
    # CLI, library or a future composed run -- can build an export that is
    # missing a flag the family cannot export without, or carrying one that is
    # refused.
    extra_flags: Sequence[str] = ()
    timeout_s: int = DEFAULT_TIMEOUT_S
    env: envs.StageEnv = envs.EXPORT
    auto_provision: bool = True
    hash_artifacts: bool = True
    # GPTQ for the block-32 int4 recipes (`int4_gptq`): what `convert litertlm` does for
    # them, for a checkpoint of its own and for a LoRA base. Off for
    # the NPU stage, which exports the recipe as the toolchain rounds it.
    gptq: bool = False
    # The rows GPTQ calibrates on, when the caller names them; otherwise the training split
    # `tune` recorded beside the checkpoint (`int4_gptq.calibration_source`).
    calibration_data: Path | None = None
    # Without either: rows the model writes itself (`int4_gptq.SELF_GENERATED`), for a LoRA
    # base, shared by adapters whose tasks it does not know; False rounds to nearest instead.
    self_calibration: bool = field(default=False, kw_only=True)
    # For a checkpoint `tune` left no record beside, general text before rows the model writes
    # (`general_text`): what `convert` calibrates a base model on. False for a LoRA base
    # (`lora_export`), which calibrates on rows the model writes.
    general_calibration: bool = field(default=True, kw_only=True)
    # The GPTQ step's time limit, and the bundle check's after it; None, the default, is none.
    # Not `timeout_s`: a Gemma 4 E2B checkpoint's GPTQ step did not finish in its 1,800 s on a
    # 24-vCPU machine, and a limit that ends GPTQ ends the recipe (`int4_gptq.GPTQ_UNFINISHED`),
    # so it is one the caller sets (`convert --timeout-s`), not a default that decides for them.
    gptq_timeout_s: int | None = field(default=None, kw_only=True)
    # Where a checkpoint `tune` trained on pictures or on audio exports, with its
    # vision or audio encoder: EXPORT plus torchvision (`envs.EXPORT_VISION`).
    # `__post_init__` puts it in `env` for such a checkpoint; for any other it is
    # unused.
    vision_env: envs.StageEnv = field(default=envs.EXPORT_VISION, kw_only=True)
    # Flags for the exporter wherever nothing above sets their keyword (`argv`).
    exporter_settings: Sequence[str] = field(default=EXPORTER_SETTINGS, kw_only=True)

    def __post_init__(self) -> None:
        cleaned: list[str] = []
        # A name that stands for a recipe already requested under another name
        # (`fp32` and `none`) is exported once, under the name given first:
        # two directories would hold the same export twice.
        kept_for: dict[str, str] = {}
        merged: list[dict[str, str]] = []
        for recipe in self.recipes:
            name = recipe.strip()
            if not _RECIPE_NAME_RE.fullmatch(name):
                raise ValueError(
                    f"{name!r} is not a usable recipe name: it names an output directory and a "
                    "command-line value, so it must be alphanumeric with '_', '-' or '.'"
                )
            # `int4-tuned` and `int4` resolve to one toolchain recipe and make two files.
            resolved = resolve(name)
            key = f"{resolved} (tuned)" if tuned_recipe(name) else resolved
            kept = kept_for.get(key)
            if kept is None:
                kept_for[key] = name
                cleaned.append(name)
            elif kept != name:
                merged.append({"given": name, "kept": kept, "recipe": resolved})
        if not cleaned:
            raise NoRecipesRequested(
                "no quantization recipes were requested. This stage does not fall back to a "
                f"default: {TOOLCHAIN_DEFAULT_RECIPE} is the toolchain's own choice and cost "
                f"0.024 exact match against {MEASURED_RECIPES[1]} on 640 held-out examples. "
                f"Name the candidates to sweep, e.g. {list(MEASURED_RECIPES)}."
            )
        if not self.gptq and any(tuned_recipe(r) for r in cleaned):
            # Tuning starts from GPTQ's integers: without GPTQ the recipe would be exported as
            # the toolchain rounds `int4`, under a name that says it was tuned.
            raise ValueError(
                f"--recipe {int4_tune.RECIPE} tunes GPTQ's int4 weights, and this request runs "
                "no GPTQ (gptq=False); pass gptq=True, as `convert litertlm` does"
            )
        served = [r for r in cleaned if self.gptq and readback_recipe(r) is not None]
        int8_head = [r for r in served if recipe_head_int8(r)]
        if int8_head and len(int8_head) != len(served):
            # One GPTQ run serves every int4 recipe of the sweep, and it either leaves the output
            # projection in float for an int8 rule or puts it on its int4 grid: refused here,
            # before GPTQ, rather than failing one of the recipes after it.
            others = [r for r in served if r not in int8_head]
            raise RecipesConflict(
                f"--recipe {' and '.join(int8_head)} keeps the output projection at int8 and "
                f"--recipe {' and '.join(others)} makes it int4, and one GPTQ run serves every "
                "int4 recipe of a convert: run them separately"
            )
        object.__setattr__(self, "recipes", tuple(cleaned))
        object.__setattr__(self, "_merged_recipes", tuple(merged))
        object.__setattr__(self, "output_dir", output_root(self.output_dir))

        requested = list(self.extra_flags)
        # A checkpoint that records a decision gets the exporter's 128-token
        # default named explicitly unless the caller set the flag. An unreadable
        # record is not read as "no decision": the
        # plan reports it through the base-model identity, as for any record.
        decision = recorded_decision(self.model)
        prefill_source: str | None = None
        if decision is not None:
            # Read by Fire's rules, as the plan reads them: a bare
            # `--noprefill_lengths` sets the keyword too, to False, and a default
            # appended after it would win. Tokens the plan refuses, it refuses.
            try:
                caller_set = models.parse_exporter_flags(self.model, requested)
            except models.FlagRefused:
                caller_set = {}
            if models.flag_key(PREFILL_FLAG) in caller_set:
                prefill_source = "caller"
            else:
                requested.append(f"{PREFILL_FLAG}={DECISION_PREFILL_LENGTHS}")
                prefill_source = "decision checkpoint"
        object.__setattr__(self, "_decision", decision)
        object.__setattr__(self, "_prefill_source", prefill_source)
        # A checkpoint trained on pictures exports with its vision encoder, at
        # the budget it trained at, from the template it trained on, in the
        # environment that has the image processor (`llm_images`). Those flags
        # are litetune's for it: a caller's own setting of one is refused, since
        # the bundle would then not be the model that was trained.
        images, images_problem = _recorded_images(self.model, self.base_model)
        media_flags: dict[str, str] = {}
        picture = (
            llm_images.checkpoint_spec(self.model, self.base_model) if images is not None else None
        )
        object.__setattr__(self, "_picture", picture)
        if images is not None and picture is not None:
            try:
                caller_set = models.parse_exporter_flags(self.model, requested)
            except models.FlagRefused:
                caller_set = {}
            owned = [
                *picture.export_flags,
                models.TEMPLATE_FLAG,
                *([EXTENSION_FLAG] if picture.vision_extension is not None else []),
            ]
            taken = [
                caller_set[models.flag_key(flag.split("=", 1)[0])].token
                for flag in owned
                if models.flag_key(flag.split("=", 1)[0]) in caller_set
            ]
            if taken:
                raise models.FlagRefused(
                    f"{self.model}: litetune refuses {', '.join(taken)}: this checkpoint was "
                    "trained on pictures, and `convert litertlm` sets "
                    f"{', '.join(owned)} for it itself, so that the bundle carries the vision "
                    "encoder, the budget and the template the pictures were trained with"
                )
            template = llm_images.template_file(self.model).absolute()
            ours = f"{models.TEMPLATE_FLAG}={template}"
            requested += [*picture.export_flags, ours]
            media_flags[ours] = (
                "the bundle template this checkpoint was trained on pictures with, kept beside it "
                "by `tune`"
            )
            if (extension := self.vision_extension_file) is not None:
                flag = f"{EXTENSION_FLAG}={extension}"
                requested.append(flag)
                media_flags[flag] = (
                    "litetune's litert-torch extension for this model's vision tower, which "
                    "`convert` writes beside the bundles (`lfm2_vl_export`)"
                )
            object.__setattr__(self, "env", self.vision_env)
        object.__setattr__(self, "_images", images)
        object.__setattr__(self, "_images_problem", images_problem)
        # A checkpoint trained on audio, the same way: its audio encoder, from
        # the template it trained on, in the same environment (`llm_audio`).
        # `llm_audio.audio_record` refuses a checkpoint that records both, so
        # at most one of these two branches adds flags.
        audio, audio_problem = _recorded_audio(self.model)
        if audio is not None:
            try:
                caller_set = models.parse_exporter_flags(self.model, requested)
            except models.FlagRefused:
                caller_set = {}
            owned = [*llm_audio.EXPORT_FLAGS, models.TEMPLATE_FLAG]
            taken = [
                caller_set[models.flag_key(flag.split("=", 1)[0])].token
                for flag in owned
                if models.flag_key(flag.split("=", 1)[0]) in caller_set
            ]
            if taken:
                raise models.FlagRefused(
                    f"{self.model}: litetune refuses {', '.join(taken)}: this checkpoint was "
                    "trained on audio, and `convert litertlm` sets "
                    f"{', '.join(owned)} for it itself, so that the bundle carries the audio "
                    "encoder and the template the audio was trained with"
                )
            template = llm_images.template_file(self.model).absolute()
            ours = f"{models.TEMPLATE_FLAG}={template}"
            requested += [*llm_audio.EXPORT_FLAGS, ours]
            media_flags[ours] = (
                "the bundle template this checkpoint was trained on audio with, kept beside it "
                "by `tune`"
            )
            object.__setattr__(self, "env", self.vision_env)
        object.__setattr__(self, "_audio", audio)
        object.__setattr__(self, "_audio_problem", audio_problem)
        # A checkpoint trained with tool declarations, of a family whose rule names
        # the template that renders them as training did (`ModelRules.tool_path_template`).
        # Not beside pictures or audio, whose own template is set above.
        tool_template = (
            _recorded_tool_template(self.model) if images is None and audio is None else None
        )
        if tool_template is not None:
            try:
                caller_set = models.parse_exporter_flags(self.model, requested)
            except models.FlagRefused:
                caller_set = {}
            setting = caller_set.get(models.flag_key(models.TEMPLATE_FLAG))
            if setting is not None:
                raise models.FlagRefused(
                    f"{self.model}: litetune refuses {setting.token}: this checkpoint was trained "
                    "with tool declarations, and `convert litertlm` sets "
                    f"{models.TEMPLATE_FLAG} for it itself, so that the bundle renders the "
                    "declarations as training rendered them"
                )
            # The exporter writes a metadata override in place of the LlmMetadata it builds,
            # and the template flag set below reaches the bundle only through that metadata
            # (`models._METADATA_OVERRIDE_OWN_REASON`): with one, the bundle would carry the
            # override's template, which no check compares to the packaged one.
            override = caller_set.get(models.flag_key(models.METADATA_OVERRIDE_FLAG))
            if override is not None and models.metadata_override_in_effect(override):
                raise models.FlagRefused(
                    f"{self.model}: litetune refuses {override.token}: this checkpoint was "
                    "trained with tool declarations, and its bundle carries the template "
                    f"`convert litertlm` sets with {models.TEMPLATE_FLAG}, which renders the "
                    "declarations as training rendered them. The exporter puts a metadata "
                    "override in place of the metadata that template is written into, so the "
                    "bundle would carry the override's template instead. Leave the override out"
                )
            ours = f"{models.TEMPLATE_FLAG}={tool_template}"
            requested.append(ours)
            media_flags[ours] = (
                "the template that renders tool declarations as this checkpoint was trained on "
                f"them, packaged with litetune ({Path(tool_template).name})"
            )
        # A checkpoint exported without pictures or audio clips, of a family whose rule names
        # a litert-torch extension module for that (`ModelRules.export_extension`): written
        # into the output directory by `run_export`, and named here. A caller's own module
        # is refused, as beside pictures: it would replace this one.
        text_extension: tuple[Path, str] | None = None
        family_rules = (
            models.identify(self.base_model or self.model)
            if images is None and audio is None
            else None
        )
        if family_rules is not None and family_rules.export_extension is not None:
            try:
                caller_set = models.parse_exporter_flags(self.model, requested)
            except models.FlagRefused:
                caller_set = {}
            setting = caller_set.get(models.flag_key(EXTENSION_FLAG))
            if setting is not None:
                raise models.FlagRefused(
                    f"{self.model}: litetune refuses {setting.token}: `convert litertlm` sets "
                    f"{EXTENSION_FLAG} for {family_rules.family} itself: "
                    f"{family_rules.export_extension_reason}"
                )
            name, source = family_rules.export_extension
            path = (Path(self.output_dir) / name).absolute()
            ours = f"{EXTENSION_FLAG}={path}"
            requested.append(ours)
            media_flags[ours] = (
                f"litetune's litert-torch extension module for {family_rules.family}, which "
                f"`convert` writes beside the bundles: {family_rules.export_extension_reason}"
            )
            text_extension = (path, source)
        object.__setattr__(self, "_text_extension", text_extension)
        # Every bundle of a family whose checkpoint takes video is held to its spec's cache
        # after the export (`_cache_carried`), and `convert litertlm` sets that cache itself
        # (the rule's `--cache_length`). A caller's own setting of any flag that decides it is
        # refused here, before anything runs (`CACHE_FLAGS`): one of another value Fire reads
        # as a string ('4096') wins over the rule's (`models.RequiredFlag.satisfied_by`) and was
        # refused only after the whole export.
        cache_rules = models.identify(self.base_model or self.model)
        video_spec = (
            llm_video.video_spec_of_family(cache_rules.family) if cache_rules is not None else None
        )
        if cache_rules is not None and video_spec is not None:
            try:
                caller_set = models.parse_exporter_flags(self.model, requested)
            except models.FlagRefused:
                caller_set = {}
            setting = next(
                (caller_set[key] for key in map(models.flag_key, CACHE_FLAGS) if key in caller_set),
                None,
            )
            if setting is not None:
                raise models.FlagRefused(
                    f"{self.model}: litetune refuses {setting.token}: `convert litertlm` sets "
                    f"the cache for {cache_rules.family} itself ({CACHE_LENGTH_FLAG}, which "
                    "its graphs and its metadata's max_num_tokens are built for), and every "
                    f"bundle of it is built for {video_spec.cache_length} tokens, since a "
                    f"video of {video_spec.model}'s recipe {video_spec.recipe} (up to "
                    f"{video_spec.max_frames} frames) needs that cache and an application can "
                    f"send any bundle of the family one. Leave {', '.join(CACHE_FLAGS)} out"
                )
        # `convert`'s own option is the caller's setting, so it enters the table
        # the plan reads like any `--flag=`: an opt-out a family cannot export
        # without is then refused by the plan, not overridden by its rule.
        if self.externalize_embedder is True:
            requested.append(EXTERNALIZE_FLAG)
        elif self.externalize_embedder is False:
            requested.append(f"--no{EXTERNALIZE_FLAG.lstrip('-')}")
        # Raises `models.FlagRefused` for a flag that must never be passed for
        # this family, and adds the ones it cannot export without. A plan whose
        # required flags could not be resolved is *kept*, not raised on: it is
        # `could not check`, and `run_export` refuses to attempt the sweep.
        # A checkpoint that records what it came from is consulted even when
        # the caller names something: `--base-model` beating the sidecar in
        # silence is how a stale copy-pasted command line exports the wrong
        # family with a passed check vouching for it.
        # `hint_for` reads the sidecar itself when handed a directory, so the
        # identity is just "the flag, or the path". The recorded value is read
        # here only to notice that the two disagree.
        recorded = models.recorded_identity(self.model)
        identity = self.base_model or self.model
        conflict = (
            None
            if not (self.base_model and recorded) or models.same_family(self.base_model, recorded)
            else (
                f"--base-model says {self.base_model!r} but the checkpoint records "
                f"{recorded!r}, and they are different families. The recorded value came "
                "from the run that produced these weights; the flag came from this command "
                "line. litetune will not pick one"
            )
        )
        if conflict is None and self.base_model and Path(self.model).is_dir():
            # A checkpoint that records nothing: the flag is taken only where config.json
            # allows it (audit 1 #8, audit 2): a gemma3_text checkpoint given another family.
            mismatch = models.config_conflict(self.model, self.base_model)
            if mismatch is not None:
                conflict = f"--base-model {self.base_model!r}: {mismatch}"
        object.__setattr__(self, "_identity_conflict", conflict)
        plan = models.plan_export(identity, requested, self.recipes, litetune_flags=media_flags)
        flags = list(plan.flags)
        # Read off the plan's table, as the exporter will read it: a caller's
        # `--noexternalize_embedder` or `--externalize-embedder=False` is theirs,
        # and the default is added only where nothing set it.
        setting = plan.setting(EXTERNALIZE_FLAG)
        if setting is not None and setting.token in plan.added:
            externalized, source = True, "family rule"
        elif setting is not None:
            externalized = bool(setting.value)
            source = "caller" if externalized else "caller opted out"
        else:
            flags.append(EXTERNALIZE_FLAG)
            externalized, source = True, "litetune default"
        object.__setattr__(self, "extra_flags", tuple(flags))
        object.__setattr__(self, "_externalize_source", source)
        object.__setattr__(self, "_externalized", externalized)
        object.__setattr__(self, "_int4", None)
        object.__setattr__(self, "_int4_tuned", None)
        # A repaired copy of the checkpoint the exporter reads instead (`repaired_checkpoint`),
        # set by `run_export` for its sweep.
        object.__setattr__(self, "_exporter_model", None)
        # recipe -> the staging folder its export is written into, while it runs.
        object.__setattr__(self, "_staging", {})
        object.__setattr__(self, "_plan", plan)

    @property
    def images(self) -> dict[str, Any] | None:
        """The checkpoint's `llm_images` record, when `tune` trained it on pictures."""
        return self._images  # type: ignore[attr-defined]

    @property
    def picture(self) -> llm_images.PictureSpec | None:
        """The pictures' model, for a checkpoint `tune` trained on them; else `None`."""
        return self._picture  # type: ignore[attr-defined]

    @property
    def extension_to_write(self) -> tuple[Path, str] | None:
        """The litert-torch extension module `run_export` writes, as (path, source), or `None`:
        the picture spec's (`vision_extension_file`) or the family rule's for a checkpoint
        exported without pictures (`models.ModelRules.export_extension`)."""
        picture = self.picture
        if (path := self.vision_extension_file) is not None and picture is not None:
            return path, picture.vision_extension or ""
        return self._text_extension  # type: ignore[attr-defined]

    @property
    def vision_extension_file(self) -> Path | None:
        """Where `run_export` writes the picture spec's litert-torch extension, or `None`."""
        picture = self.picture
        if picture is None or picture.vision_extension_file is None:
            return None
        return (Path(self.output_dir) / picture.vision_extension_file).absolute()

    @property
    def images_problem(self) -> str | None:
        """Why the checkpoint's picture record or template cannot be exported from."""
        return self._images_problem  # type: ignore[attr-defined]

    @property
    def audio(self) -> dict[str, Any] | None:
        """The checkpoint's `llm_audio` record, when `tune` trained it on audio."""
        return self._audio  # type: ignore[attr-defined]

    @property
    def audio_problem(self) -> str | None:
        """Why the checkpoint's audio record or template cannot be exported from."""
        return self._audio_problem  # type: ignore[attr-defined]

    def decision_record(self) -> dict[str, Any] | None:
        """The decision the checkpoint records, and the prefill lengths it was exported with."""
        decision = self._decision  # type: ignore[attr-defined]
        if decision is None:
            return None
        setting = self.plan.setting(PREFILL_FLAG)
        return {
            "decision_sha256": decision.get("decision_sha256"),
            "prefill_lengths": setting.token if setting is not None else None,
            "prefill_lengths_source": self._prefill_source,  # type: ignore[attr-defined]
        }

    @property
    def identity_conflict(self) -> str | None:
        """Why `--base-model` and the checkpoint's own record cannot both be right."""
        return self._identity_conflict  # type: ignore[attr-defined]

    @property
    def externalize_source(self) -> str:
        """Who decided `--externalize_embedder`: the caller, the family's rule, or this default."""
        return self._externalize_source  # type: ignore[attr-defined]

    @property
    def plan(self) -> models.ExportPlan:
        """What `litetune.models` said about this model, including added flags."""
        return self._plan  # type: ignore[attr-defined]

    def dir_for(self, recipe: str) -> Path:
        """One output directory per recipe, named as given: the sweep's artifacts must not collide.

        `__post_init__` keeps one name per resolved recipe, so two names for
        one recipe never reach here together. While a recipe exports, the exporter is given
        the staging folder `_export_recipe` made for it instead (`_staging`); its files are
        put in place afterwards (`_install_recipe`).
        """
        staging = self._staging.get(recipe)  # type: ignore[attr-defined]
        return staging if staging is not None else self.output_dir / recipe

    @property
    def merged_recipes(self) -> tuple[dict[str, str], ...]:
        """Names dropped for naming a recipe already requested: given, kept, and the recipe."""
        return self._merged_recipes  # type: ignore[attr-defined]

    def merged_notes(self) -> list[str]:
        """One sentence per dropped name, for the console; the report carries `merged_recipes`."""
        return [
            f"--recipe {m['given']} names {m['recipe']}, as --recipe {m['kept']} does; it is "
            f"exported once, as {m['kept']}"
            for m in self.merged_recipes
        ]

    @property
    def composes_chat_template(self) -> bool:
        """Whether the plan asks for a template `run_export` writes (`models.WRITTEN_AT_EXPORT`)."""
        return any(flag in self.extra_flags for flag in WRITTEN_TEMPLATE_FLAGS)

    @property
    def canonical_template(self) -> str | None:
        """The packaged canonical template the plan lets `compose_chat_template` choose."""
        if CANONICAL_OR_COMPOSED_FLAG not in self.extra_flags:
            return None
        rules = self.plan.rules
        if rules is None or rules.canonical_template is None:
            raise ValueError(
                f"{self.model}: the plan asks for a canonical template and its rule names none"
            )
        return rules.canonical_template

    def composed_template_path(self, composed_sha256: str) -> Path:
        """Where a composed template with this digest is kept.

        Absolute, so that the exporter's argv and the report name the file
        however they are read later. Not for the exporter's sake: `StageEnv.run`
        passes it no working directory (`envs.py` sets no `cwd`) and nothing in
        litert-torch's `export_hf` or the builder calls `chdir`, so a relative
        path would resolve the same way today.
        """
        name = f"{COMPOSED_TEMPLATE_PREFIX}{composed_sha256[:12]}.jinja"
        return (self.output_dir / name).absolute()

    def gptq_applies(self, recipe: str) -> bool:
        """Whether `recipe` is a block-32 int4 recipe this request runs GPTQ for."""
        return self.gptq and readback_recipe(recipe) is not None

    @property
    def unties_head(self) -> bool:
        """Whether GPTQ gives a tied output projection its own copy, for every recipe it serves.

        It keeps one table only where the embedding stays inside the language model and every
        int4 recipe in the sweep reads the lookup back from that table: an int8 lookup
        (`dynamic_wi4b32_emb8_afp32`) has a table of its own, and a GPTQ run shared with it
        would hand the int4 recipe a table its rules then store a second time.
        """
        if self._externalized:  # type: ignore[attr-defined]
            return True
        return any(
            readback_recipe(r, shared_table=True) == readback_recipe(r)
            for r in self.recipes
            if self.gptq_applies(r)
        )

    @property
    def head_int8(self) -> bool:
        """Whether every int4 recipe GPTQ serves keeps the output projection at int8 per channel
        (`recipes.head_int8`): GPTQ then leaves it in float, for the readback rules to round.
        A sweep that also asks for int4 everywhere has the projection GPTQ'd, and the int8-head
        recipe's bundle check fails on it rather than ship a head of neither kind."""
        served = [r for r in self.recipes if self.gptq_applies(r)]
        return bool(served) and all(recipe_head_int8(r) for r in served)

    @property
    def exporter_model(self) -> str:
        """What the exporter and GPTQ load: the checkpoint, or its repaired copy."""
        return self._exporter_model or self.model  # type: ignore[attr-defined]

    def int4_weights(self, events: EventStream | None = None) -> int4_gptq.Int4Weights:
        """The GPTQ step's outcome for this checkpoint, run once and shared by every recipe.

        With `events`, the step's progress, layer by layer."""
        cached = self._int4  # type: ignore[attr-defined]
        if cached is not None:
            return cached
        source = int4_gptq.calibration_source(
            self.model,
            self.calibration_data,
            self_generated=self.self_calibration,
            general=self.general_calibration,
        )
        if source.origin == int4_gptq.GENERAL_TEXT:
            built, said = general_text.ensure(events=events, provision=self.auto_provision)
            if built is None:
                weights = int4_gptq.unfinished(said, source)
                object.__setattr__(self, "_int4", weights)
                return weights
        try:
            record = models.read_training_record(self.model)
        except (OSError, ValueError):
            record = None
        mode = record[0].get("prompt_mode") if record is not None else None
        weights = int4_gptq.run_gptq(
            self.env,
            self.exporter_model,
            source,
            # The step's entry in the store (`int4_resume`), where an earlier attempt with the
            # same inputs may have left its result; or, for a checkpoint that is no folder, a
            # folder of this run's own (`owned.fresh_dir`), and an earlier run's stay as they are.
            None,
            store=int4_resume.Store(self.output_dir),
            rendering=int4_gptq.rendering_of(
                self.model, mode if isinstance(mode, str) else None, self.base_model
            ),
            untie_head=self.unties_head,
            head_int8=self.head_int8,
            timeout=self.gptq_timeout_s,
            environ=_cpu_only_environ(),
            events=events,
            may_generate=self.self_calibration,
            # The records are the checkpoint's, not its repaired copy's; the class it loads with
            # is the family the export is planned for (`--base-model`'s where given).
            record_of=self.model,
            base_model=self.base_model,
        )
        object.__setattr__(self, "_int4", weights)
        return weights

    @property
    def tunes_int4(self) -> bool:
        """Whether the sweep has `int4-tuned` (`int4_tune`), which needs a GPU."""
        return self.gptq and any(tuned_recipe(r) for r in self.recipes)

    def int4_tuned_weights(self, events: EventStream | None = None) -> int4_gptq.Int4Weights:
        """GPTQ's weights tuned on the GPU (`int4_tune.run_tune`), run once for the sweep; GPTQ's
        own outcome where it gave no checkpoint to tune."""
        cached = self._int4_tuned  # type: ignore[attr-defined]
        if cached is not None:
            return cached
        gptq = self.int4_weights(events)
        if not gptq.gptq:
            return gptq
        try:
            record = models.read_training_record(self.model)
        except (OSError, ValueError):
            record = None
        mode = record[0].get("prompt_mode") if record is not None else None
        assert gptq.checkpoint is not None
        weights = int4_tune.run_tune(
            self.env,
            self.exporter_model,
            gptq,
            gptq.checkpoint.parent / int4_tune.WORK_NAME,
            # As GPTQ rendered them (`int4_weights`): `--base-model` names the family whose
            # thinking setting a checkpoint without a record was rendered with.
            rendering=int4_gptq.rendering_of(
                self.model, mode if isinstance(mode, str) else None, self.base_model
            ),
            device_setting=devices.device_setting(os.environ),
            timeout=self.gptq_timeout_s,
            events=events,
            record_of=self.model,
            base_model=self.base_model,
            store=int4_resume.Store(self.output_dir),
        )
        object.__setattr__(self, "_int4_tuned", weights)
        return weights

    def int4_tuned_problem(self) -> str | None:
        """Why the sweep's `int4-tuned` cannot be made here, asked before any recipe runs: an
        output projection that shares the embedding table, or no GPU to tune on."""
        if not self.tunes_int4:
            return None
        if not self._externalized:  # type: ignore[attr-defined]
            return (
                f"--recipe {int4_tune.RECIPE} with --no-externalize-embedder: the output "
                "projection then shares the embedding table, whose every lookup the tuned scales "
                "would change too; leave the embedding a section of its own"
            )
        work = owned.fresh_dir(self.output_dir, int4_gptq.WORK_DIR_NAME, "probe.")
        try:
            return int4_tune.probe(
                self.env,
                self.exporter_model,
                work,
                device_setting=devices.device_setting(os.environ),
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)

    @property
    def exports_encoders(self) -> bool:
        """Whether the bundle carries the checkpoint's vision or audio encoder: the flags a
        picture or audio checkpoint, or a LoRA base that keeps its encoders, exports with
        (`llm_images.EXPORT_FLAGS`, `llm_audio.EXPORT_FLAGS`, `lora_export.base_media_flags`).
        GPTQ leaves the encoders out as for any bundle, and the exporter quantizes them itself;
        the bundle check reads their sections too, to hold that none of their weights was read
        back from a grid GPTQ never wrote (`int4_gptq.check_bundle(encoders=)`)."""
        return bool(self.exported_encoders)

    @property
    def exported_encoders(self) -> frozenset[str]:
        """The flags of the encoders the bundle carries (`tower_types.RECIPE_KEYS`).

        As Fire reads the flag (`models.flag_key`): any spelling of the name, and a bare flag
        or a true value. The last setting of each name wins, as on Fire's command line."""
        set_to: dict[str, bool] = {}
        for flag in self.extra_flags:
            key = models.flag_key(flag.strip())
            if key in tower_types.RECIPE_KEYS:
                value = flag.split("=", 1)[1].strip().lower() if "=" in flag else "true"
                set_to[key] = value in ("true", "1", "t", "yes", "y")
        return frozenset(key for key, on in set_to.items() if on)

    @property
    def encoder_recipes(self) -> dict[str, bool]:
        """Each exported encoder's recipe keyword, and whether litetune sets it for a float
        recipe: False where the caller's own flag does."""
        given = {models.flag_key(flag.strip()) for flag in self.extra_flags}
        return {
            key: key not in given
            for encoder, key in tower_types.RECIPE_KEYS.items()
            if encoder in self.exported_encoders
        }

    def argv(
        self,
        recipe: str,
        chat_template: Path | None = None,
        *,
        model: str | None = None,
        quantization: str | None = None,
    ) -> list[str]:
        """The exporter's command line, with the written template in place of the marker.

        A plan carrying one of `models.WRITTEN_AT_EXPORT` needs `chat_template`,
        the file `compose_chat_template` wrote, and without it this raises: the
        marker is a description, and handed to the exporter it would be looked
        up as a repository. So does a marker in any other shape than the one
        the plan writes, which this would otherwise pass through.
        """
        flags = list(self.extra_flags)
        if self.composes_chat_template:
            if chat_template is None:
                raise ValueError(
                    f"{self.model}: the plan asks for a chat template litetune writes at export, "
                    "and none was given"
                )
            flags = [
                f"{models.TEMPLATE_FLAG}={chat_template}" if f in WRITTEN_TEMPLATE_FLAGS else f
                for f in flags
            ]
        leftover = [f for f in flags if any(m in f for m in models.WRITTEN_AT_EXPORT)]
        if leftover:
            raise ValueError(f"{self.model}: {leftover} would hand the exporter the marker")
        # One argument per keyword, none of them litetune's own three: the plan
        # is built so, and this is where a change that broke it would show.
        table = models.parse_exporter_flags(self.model, flags)
        if len(table) != len(flags):
            raise ValueError(f"{self.model}: {flags} set a keyword more than once")
        flags += [f for f in self.exporter_settings if models.flag_key(f) not in table]
        # The exporter quantizes the encoders to int8 unless told otherwise, so a float
        # recipe names theirs too (`tower_types`).
        flags += tower_types.flags_for(recipe, self.exported_encoders, table)
        return [
            "litert-torch",
            "export_hf",
            f"--model={model if model is not None else self.exporter_model}",
            f"--output_dir={self.dir_for(recipe)}",
            f"--quantization_recipe={quantization or toolchain_argument(recipe)}",
            *flags,
        ]

    @property
    def drops_sampler(self) -> bool:
        """Whether the sampler the exporter writes into the bundle is taken out of it.

        litert-torch 0.11.1 writes the checkpoint's own (`core/litert_lm_builder.py`,
        `_populate_sampler_params`) where 0.10.0.dev20260926 wrote none for a text model, and an
        application that names no sampler would begin to sample. A picture or audio bundle keeps
        the one it always had (`llm_images.CANDIDATE_SAMPLER`), and any bundle the one
        the caller asked the exporter for, by a sampler flag or in a metadata file of their own.
        """
        table = models.parse_exporter_flags(self.model, self.extra_flags)
        task = table.get("task")
        metadata = table.get(models.flag_key(models.METADATA_OVERRIDE_FLAG))
        if metadata is not None and str(metadata.value).lower() != "none":
            return False
        # `auto` is 0.11.1's own value, the checkpoint's type deciding.
        return (task is None or task.value in ("text_generation", "auto")) and not any(
            key in table for key in SAMPLER_FLAGS
        )

    @property
    def unknown_recipes(self) -> tuple[str, ...]:
        """Requested recipes litetune neither defines nor has measured. Not an error."""
        return tuple(
            r
            for r in self.recipes
            if resolve(r) not in KNOWN_RECIPES and resolve(r) not in DEFINED_RECIPES
        )

    def as_dict(self) -> dict[str, Any]:
        shown = {
            "model": self.model,
            "base_model": self.base_model,
            "output_dir": str(self.output_dir),
            "recipes": list(self.recipes),
            # What each name given was handed to the toolchain as, by name.
            "toolchain_recipes": {r: resolve(r) for r in self.recipes},
            "merged_recipes": [dict(m) for m in self.merged_recipes],
            "externalize_embedder": self._externalized,  # type: ignore[attr-defined]
            "externalize_embedder_source": self.externalize_source,
            "flags": list(self.extra_flags),
            "exporter_settings": list(self.exporter_settings),
            "model_rules": self.plan.as_dict(),
            "decision": self.decision_record(),
            "images": self.images,
            "timeout_s": self.timeout_s,
            "environment": {
                "name": self.env.name,
                "identity": self.env.identity,
                "path": str(self.env.path),
                "requirements": envs.shown_requirements(self.env.requirements),
                # What this platform needs: Debian names are recorded on Linux only.
                "system_requirements": list(self.env.system_requirements_on()),
            },
        }
        # Only for an audio checkpoint, so that a text or picture report is the
        # one it was before audio rows existed.
        if self.audio is not None:
            shown["audio"] = self.audio
        return shown


# ---------------------------------------------------------------------------
# One recipe
# ---------------------------------------------------------------------------


def _recorded_images(
    model: str, base_model: str | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    """The checkpoint's picture record, and why it cannot be exported from (`None`: it can).

    The record names the template `tune` trained on; a file that is missing or
    whose bytes are not the recorded ones is a problem `run_export` refuses on,
    since the bundle would carry a template the pictures were not trained with.
    For a model whose GPTQ calibrates on pictures, what else says whether the
    checkpoint was trained on them -- the template kept beside it, the
    `train_config.json` and `tune.json` request that belong to it -- is held to the record first
    (`int4_gptq.picture_evidence_problem`): a bundle planned as text from a
    record that lost its pictures would not take the pictures it was trained on.
    `base_model` is `--base-model`.
    """
    try:
        record = llm_images.image_record(model, base_model)
    except llm_images.ImageRowError as exc:
        return None, str(exc)
    except (OSError, ValueError) as exc:
        # An unreadable `litetune.json` is reported through the identity, as for
        # every record (`models.provenance_error`) -- and refused when the
        # checkpoint keeps a bundle template beside it: `tune` writes that file
        # only for a run on pictures, and exporting such a checkpoint as text
        # would make a bundle that cannot take the pictures it was trained on.
        # So is one whose records beside it (`int4_gptq.picture_evidence`, read
        # only where it may be of pictures) record the pictures it was trained on.
        if llm_images.template_file(model).is_file():
            return None, (
                f"{model} keeps {llm_images.TEMPLATE_FILE}, which `tune` writes for a run on "
                f"pictures or audio, and its litetune.json cannot be read ({exc}), so how it was "
                "trained on them is unknown"
            )
        beside = int4_gptq.picture_evidence(model, base_model).beside_pictures()
        if beside:
            return None, (
                f"the {beside[0].name} beside {model} records the pictures it was "
                f"trained on, and its litetune.json cannot be read ({exc}), so how it was "
                "trained on them is unknown"
            )
        return None, None
    problem = int4_gptq.picture_evidence_problem(
        record, int4_gptq.picture_evidence(model, base_model)
    )
    if problem is not None:
        return None, f"{model}: {problem}"
    if record is None:
        return None, None
    try:
        llm_images.checked_template(model, record)
    except llm_images.ImageRowError as exc:
        return record, str(exc)
    try:
        mismatch = llm_images.processor_mismatch(model, record)
    except (OSError, ValueError) as exc:
        return record, (
            f"{model}: its processor files could not be compared with the ones `tune` recorded "
            f"({type(exc).__name__}: {exc})"
        )
    if mismatch is not None:
        return record, mismatch
    return record, None


def _recorded_audio(model: str) -> tuple[dict[str, Any] | None, str | None]:
    """The checkpoint's audio record, and why it cannot be exported from (`None`: it can).

    As `_recorded_images`, with `llm_audio.audio_record`, which also refuses a
    checkpoint that records both pictures and audio. An unreadable
    `litetune.json` is left to `_recorded_images`, which refuses it when the
    checkpoint keeps the bundle template, and to the identity otherwise: one
    refusal, not two.
    """
    try:
        record = llm_audio.audio_record(model)
    except llm_audio.AudioRowError as exc:
        return None, str(exc)
    except (OSError, ValueError):
        return None, None
    if record is None:
        return None, None
    try:
        llm_images.checked_template(model, record, llm_audio.AUDIO_MEDIA)
    except llm_images.ImageRowError as exc:
        return record, str(exc)
    try:
        mismatch = llm_images.processor_mismatch(model, record, llm_audio.AUDIO_MEDIA)
    except (OSError, ValueError) as exc:
        return record, (
            f"{model}: its processor files could not be compared with the ones `tune` recorded "
            f"({type(exc).__name__}: {exc})"
        )
    if mismatch is not None:
        return record, mismatch
    return record, None


def _recorded_tool_template(model: str) -> str | None:
    """The packaged template a bundle of this checkpoint carries for its tool path, or `None`.

    For a checkpoint whose training record says it was trained `runtime_rendered`
    with tool declarations, of a family whose rule names a `tool_path_template`:
    the template that renders the declarations as the checkpoint's own did in
    training (`ModelRules.tool_path_template` says why each family has one). An
    unreadable `litetune.json` is refused: it is what says which template applies.
    """
    rules = models.identify(model)
    if rules is None or rules.tool_path_template is None:
        return None
    try:
        read = models.read_training_record(model)
    except (OSError, ValueError) as exc:
        # Whether it was trained with declarations decides the template, and the
        # usual one would serve such a checkpoint a prompt it was not trained on.
        raise models.FlagRefused(
            f"{model}: its {models.PROVENANCE_NAME} cannot be read ({exc}), and for "
            f"{rules.family} it says whether the checkpoint was trained with tool declarations, "
            f"which decides the chat template its bundle carries ({rules.tool_path_template} "
            "or the family's usual one). Rewrite the file as `tune` wrote it"
        ) from exc
    if read is None:
        return None
    record = read[0]
    if record.get("prompt_mode") != PromptMode.RUNTIME_RENDERED.value:
        return None
    if not record.get("declarations_sha256"):
        return None
    # The packaged file whose text after its comment is pinned: refused here, not
    # handed to the exporter, when it is not that text.
    try:
        models.canonical_template_text(rules.tool_path_template)
    except ValueError as exc:
        raise models.FlagRefused(f"{model}: {exc}") from exc
    return str(Path(models.packaged_template(rules.tool_path_template)).absolute())


def recorded_decision(model: str) -> dict[str, Any] | None:
    """The checkpoint's training record, when it records a decision; `None` otherwise.

    The decision is parsed as `verify` parses it, so a checkpoint `verify` would
    refuse is refused here, before anything is exported: `ExportRequest` calls it,
    and so does `convert litertlm --lora-slots` before its exporter runs. Raises
    `models.FlagRefused`.
    """
    try:
        read = models.read_training_record(model)
    except (OSError, ValueError):
        return None
    if read is None:
        return None
    return check_recorded_decision(*read)


def check_recorded_decision(record: dict[str, Any], path: Path) -> dict[str, Any] | None:
    """`record` when it records a decision `verify` would accept, `None` when it records none.

    Absent or null is no decision, as `verify` reads it; any other value is parsed,
    and one that is not a decision, or whose digest is not its own, raises
    `models.FlagRefused`. For a record already read: `recorded_decision`'s, and the
    one `lora_export.adapter_record` reads for `--for-base`.
    """
    from litetune.decisions import DecisionError, decision_from

    if record.get("decision") is None:
        return None
    try:
        decision = decision_from(record["decision"], str(path))
    except DecisionError as exc:
        raise models.FlagRefused(str(exc)) from exc
    if record.get("decision_sha256") != decision.digest():
        raise models.FlagRefused(
            f"{path} records a decision whose digest is not its own: "
            f"{record.get('decision_sha256')} against {decision.digest()}"
        )
    return record


@dataclass(frozen=True)
class RecipeExport:
    """What one recipe produced, and what that does and does not establish."""

    recipe: str
    check: Check
    argv: tuple[str, ...] = ()
    # The rules of a recipe litetune defines, exactly as the toolchain received
    # them; None for a toolchain preset, whose rules live in the toolchain.
    recipe_definition: list[dict[str, Any]] | None = None
    artifact: Path | None = None
    # Everything the recipe produced besides the `.litertlm` itself. Measured,
    # this is normally empty: `--externalize_embedder` writes the embedding as
    # its own section *inside* the bundle (285,577,392 bytes without the flag,
    # 455,759,152 with it, one file either way), which is the opposite of what
    # this field was originally documented as existing for.
    #
    # It stays because the unit that ships is the directory: a toolchain that
    # begins emitting a sidecar would otherwise make every recorded size quietly
    # wrong, and here it becomes a named entry instead.
    companions: tuple[str, ...] = ()
    artifact_bytes: int | None = None
    shipped_bytes: int | None = None
    sha256: str | None = None
    seconds: float | None = None
    returncode: int | None = None
    # What the bundle tells the GPU text executor to compute activations in --
    # the bundle's own value, whether litetune wrote it or found it -- or None
    # when it carries no declaration and the toolchain's F16 default stands.
    # `gpu_activation_note` says why that is, when there is something to say.
    # See GPU_ACTIVATION and GpuActivationState.
    gpu_activation: str | None = None
    gpu_activation_note: str | None = None
    # Full, not a tail. A nightly-specific failure has to be diagnosable months
    # later from the record alone, and the interesting line is as often the
    # first traceback frame as the last.
    stderr: str = ""
    stdout_tail: str = ""
    # The chat template the bundle carries, read back after the export, and
    # whether it holds a LiteRT-LM conversation past the first message
    # (`template_checks`), which `run_export` fills in once per template.
    bundle_template: BundleTemplate | None = field(default=None, repr=False)
    conversation: ConversationCheck | None = None
    # A checkpoint trained on pictures: what the bundle was read back to carry
    # for them -- its vision sections, budget, sampler and template digest.
    # `None` for every other bundle.
    vision: dict[str, Any] | None = None
    # The same for a checkpoint trained on audio: its sections, Gemma 4's audio
    # markers, sampler and template digest. `None` for every other bundle.
    audio: dict[str, Any] | None = None
    # A block-32 int4 recipe under `convert litertlm`: how its weights were made (GPTQ or
    # rounded to nearest, and why), and the check that the bundle holds them
    # (`int4_gptq.Int4Weights.as_dict`). `None` for every other export.
    int4: dict[str, Any] | None = None
    # A bundle that carries an encoder: the types its weights are stored in, by section and
    # operator (`tower_types.WeightTypes.as_dict`). `None` for every other bundle.
    weight_types: dict[str, Any] | None = None
    # The rules the toolchain received in the recipe's place: the readback rules when GPTQ
    # wrote the weights.
    toolchain_override: str | None = None

    @property
    def ok(self) -> bool:
        return self.check.outcome is Outcome.PASSED

    @property
    def attempted(self) -> bool:
        return self.returncode is not None

    @property
    def gpu_state(self) -> GpuActivationState:
        return GpuActivationState.of(self.gpu_activation)

    @property
    def recipe_source(self) -> str:
        """`litetune` for a recipe litetune defines, `toolchain` for a name passed as given."""
        return source_of(self.recipe)

    @property
    def toolchain_recipe(self) -> str:
        """The recipe `recipe` names: itself, or the one an alias such as `fp16` stands for;
        the readback rules' file when GPTQ wrote the weights."""
        return self.toolchain_override or resolve(self.recipe)

    @property
    def verified(self) -> bool:
        """Always False. Not a field, so no code path can set it True.

        Export can establish that a file was written. Establishing that the
        model in it is right takes held-out data, and this module does not have
        any.
        """
        return False

    def as_dict(self) -> dict[str, Any]:
        shown = {
            "recipe": self.recipe,
            "toolchain_recipe": self.toolchain_recipe,
            "recipe_source": self.recipe_source,
            "recipe_definition": self.recipe_definition,
            "verified": False,
            "unverified_reason": NOT_VERIFIED,
            "outcome": self.check.outcome.value,
            "check": self.check.as_dict(),
            "argv": list(self.argv),
            "artifact": str(self.artifact) if self.artifact else None,
            "companions": list(self.companions),
            "artifact_bytes": self.artifact_bytes,
            "shipped_bytes": self.shipped_bytes,
            "sha256": self.sha256,
            "gpu_activation": self.gpu_activation,
            "gpu_activation_state": self.gpu_state.value,
            "gpu_activation_note": self.gpu_activation_note,
            "seconds": round(self.seconds, 3) if self.seconds is not None else None,
            "returncode": self.returncode,
            "stderr": self.stderr,
            "stdout_tail": self.stdout_tail,
            "conversation": self.conversation.as_dict() if self.conversation else None,
            "vision": self.vision,
        }
        # Only for an audio bundle: a text or picture record stays as it was.
        if self.audio is not None:
            shown["audio"] = self.audio
        # Only for a block-32 int4 recipe under `convert litertlm`.
        if self.int4 is not None:
            shown["int4"] = self.int4
        # Only for a bundle that carries an encoder.
        if self.weight_types is not None:
            shown["weight_types"] = self.weight_types
        return shown


def check_name(recipe: str) -> str:
    return f"export {recipe}"


def vocab_file_repair(model_dir: Path) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Where `vocab_file` should point, for a checkpoint whose recorded path is not here.
    Returns (ok, what happened, the repaired tokenizer_config.json or None). Writes nothing.

    `ok` is False only when a repair was needed and could not be made -- which
    matters, because the export that follows will then die with the very error
    this exists to prevent.

    `export_lib.export_tokenizer` reads `tokenizer.vocab_file` and opens it
    verbatim -- no resolution against the model directory. That field comes from
    `tokenizer_config.json`, and `tune` writes an absolute path into it so the
    exporter's SentencePiece branch fires at all: transformers 5.x stopped
    writing `tokenizer.model` and the tokenizer classes stopped exposing
    `vocab_file`, so without it every bundle silently gets an HF tokenizer
    section, which through LiteRT-LM 0.20.0 lost FST-constrained decoding (from
    0.21.0 the Gemma readers build the grammar through LLGuidance from either
    tokenizer, `toolpath.grammar_refusal`).

    An absolute path is correct exactly where it was written and wrong
    everywhere else. Train on one machine and convert on another -- or in a
    container with different mounts, or simply move the directory -- and the
    export dies with `FileNotFoundError: /tmp/merged/tokenizer.model`, naming a
    path that never existed here. Reproduced by exporting a checkpoint built on
    a Linux worker from a laptop.

    The repair goes into a copy (`repaired_checkpoint`), never into the checkpoint: its
    `tokenizer_config.json` may be a link into a Hub snapshot or another checkpoint, and an
    edit made through it changes a file outside the folder convert was given.
    """
    config = model_dir / "tokenizer_config.json"
    beside = model_dir / "tokenizer.model"
    if not config.exists():
        return True, None, None
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"could not read {config.name}: {exc}", None
    if not isinstance(data, dict):
        return True, None, None

    declared = data.get("vocab_file")
    if declared and Path(declared).exists():
        return True, None, None
    if not beside.exists():
        # Nothing to point at. Not an error: a BPE tokenizer has no such file,
        # and a stale field with no file is left for the exporter to skip.
        return True, None, None

    data["vocab_file"] = str(beside.resolve())
    return (
        True,
        f"tokenizer_config.json in the checkpoint names a vocab_file that is not on this "
        f"machine ({declared!r}); the exporter is given a copy of the checkpoint's entries, "
        f"linked, with tokenizer_config.json pointing at {beside}. The checkpoint is left as "
        "it is",
        data,
    )


def repaired_checkpoint(model_dir: Path, config: dict[str, Any], work: Path) -> Path:
    """A folder in `work` holding a link to every entry of `model_dir` but tokenizer_config.json,
    which is `config` written as a file of its own. What the exporter is pointed at in the
    checkpoint's place; nothing in `model_dir` is written. The caller removes it."""
    shadow = Path(tempfile.mkdtemp(prefix=".litetune-checkpoint-", dir=work))
    try:
        for entry in model_dir.iterdir():
            if entry.name == "tokenizer_config.json":
                continue
            os.symlink(entry.absolute(), shadow / entry.name, target_is_directory=entry.is_dir())
        (shadow / "tokenizer_config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
    except BaseException:
        shutil.rmtree(shadow, ignore_errors=True)
        raise
    return shadow


# Runs inside envs.EXPORT, beside the exporter's own transformers, and reads the
# template the way the exporter reads it when it is given no override:
# litert-torch's `export_lib.py` loads
# `transformers.AutoTokenizer.from_pretrained(model_path)`, falls
# back to a `chat_template.json` when that tokenizer has no template, and with
# its default `use_jinja_template`, `litert_lm_builder.py` embeds the
# tokenizer's `chat_template` (litert-torch 0.11.1). It
# renders the checkpoint's template through the tokenizer's own
# `apply_chat_template`, which hands the template the messages as given
# (transformers 5.16.1, `chat_template_utils.py` `render_jinja_template`), and
# each candidate for the bundle through `template_checks.RENDERER_SOURCE`, which
# follows it in the script. It imports nothing from litetune, which the export
# environment does not install; the block, the canonical template and the cases
# arrive in the spec.
_COMPOSE_BODY = r'''
"""Write litetune's text-parts block in front of a checkpoint's own chat template.

Reads JSON {model, block, out, canonical, single_turns} from argv[1]. Writes
JSON to argv[2]:
  {"transformers": <str>, "found": <str>, "source": <str>, "fallback": <dict|null>,
   "names": <list|null>, "type": <str|null>, "sha256": <str|null>,
   "characters": <int|null>, "renders": <dict|null>}
`found` is "text" when `out` now holds the block followed by the template, and
otherwise says why it does not: "empty", "blank" (only whitespace),
"carriage_return", "unnamed" (named templates, none of them "default"),
"not_text", or "unreachable" (the chat_template.json lookup itself failed).
`source` is where the template came from, "tokenizer" or "chat_template.json";
`fallback` says what the chat_template.json lookup found, when the tokenizer had
no template. `type` is the template's Python type for
"empty" and "not_text". `sha256` and `characters` describe the template alone,
as UTF-8. For "text", `renders` holds, for each single-turn case:
"reference": the template, through the tokenizer, the content strings;
"candidates": {"composed": block and template, and "canonical" when the spec
gives one: each through the runtime's renderer, {form: rendering} with the
content in each of the case's forms}; and "parts_alone": the template through
the tokenizer, the first case in one part; and "unvouched": for each candidate,
what in it `runtime_render` does not render as LiteRT-LM does. Each case's
"context" -- `enable_thinking`, `tools` -- reaches both sides. A rendering is
{"text": ...} or {"error": ...}, with "environment": true for an error of the
environment's.
"""
import errno
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import transformers


def model_path_type(path_str):
    """`get_model_path_type`, as litert-torch writes it (export_hf/core/utils.py)."""
    if os.path.exists(path_str):
        return "local"
    if path_str.startswith((".", "/", "~")) or "\\" in path_str:
        return "local_not_found"
    if re.match(r"^(?:[\w\-\.]+\/)?[\w\-\.]+$", path_str):
        return "repo_id"
    return "unknown"


def lookup(outcome, where, exc=None):
    error = None if exc is None else f"{type(exc).__name__}: {exc}"
    return {"path": where, "outcome": outcome, "error": error}


def chat_template_json(model):
    """The exporter's fallback (export_lib.py, `load_model`): the Hub file for a repo
    id, `<model>/chat_template.json` for anything else, its "chat_template" key.

    The exporter goes on with no template whatever fails there;
    this tells the failures apart. "absent": no such file -- a Hub 404
    (`RemoteEntryNotFoundError`) or a missing local file. "unreachable": the
    lookup itself failed -- `hf_hub_download` raises `LocalEntryNotFoundError`
    when it cannot reach the Hub, and any other Hub or file-system error is the
    environment's too. "unusable": a file the exporter could not use. "found"
    or "no_key": what it holds."""
    if model_path_type(model) == "repo_id":
        import huggingface_hub
        from huggingface_hub.errors import RemoteEntryNotFoundError

        try:
            where = huggingface_hub.hf_hub_download(model, filename="chat_template.json")
        except RemoteEntryNotFoundError as exc:
            return None, lookup("absent", None, exc)
        except Exception as exc:  # the Hub's or the network's, not the checkpoint's
            return None, lookup("unreachable", None, exc)
    else:
        where = os.path.join(model, "chat_template.json")
    if os.path.isdir(where):
        # Asked, not inferred from the error: on Windows opening a directory
        # raises an OSError other than IsADirectoryError -- the first
        # windows-latest run read it as the machine's, "unreachable" -- and a
        # directory there is the checkpoint's, whatever the platform calls it.
        exc = IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), where)
        return None, lookup("unusable", where, exc)
    try:
        with open(where, "rt") as handle:
            text = handle.read()
    except FileNotFoundError as exc:
        return None, lookup("absent", where, exc)
    except (IsADirectoryError, NotADirectoryError, UnicodeDecodeError) as exc:
        # What the checkpoint holds at that path, not what the machine allows.
        return None, lookup("unusable", where, exc)
    except OSError as exc:
        return None, lookup("unreachable", where, exc)
    try:
        data = json.loads(text)
        found = "chat_template" in data
        template = data["chat_template"] if found else None
    except Exception as exc:  # what the exporter catches and goes on without
        return None, lookup("unusable", where, exc)
    return template, lookup("found" if found else "no_key", where)


def render(tokenizer, template, messages, context=None):
    # `context` is what LiteRT-LM would add: `tools`, which transformers takes
    # as a keyword of its own, and `enable_thinking`, which it hands the
    # template with every other keyword (`render_jinja_template`).
    try:
        text = tokenizer.apply_chat_template(
            messages,
            chat_template=template,
            tokenize=False,
            add_generation_prompt=True,
            **(context or {}),
        )
    except ImportError as exc:
        # transformers raises this for a jinja2 that is missing or older than
        # 3.1.0 (chat_template_utils.py:426-428, :473-476): the environment's.
        return {"error": f"{type(exc).__name__}: {exc}", "environment": True}
    except Exception as exc:  # the template's own failure is a finding, not the script's
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {"text": text}


def exporter_prepends_bos(tokenizer, template):
    """Whether the exporter writes the BOS as the bundle's start token when handed
    `template`: `_tokenizer_prepends_bos` and its caller in litert-torch
    0.11.1 (`generative/export_hf/core/litert_lm_builder.py`),
    restated. The runtime hands the template an empty `bos_token` and prepends the
    start token itself (that function's docstring; `PromptTemplateInput`), so a BOS
    the checkpoint's template prints reaches the runtime's prompt only this way."""
    if not getattr(tokenizer, "bos_token", None):
        return False
    try:
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if bos_id is None and isinstance(tokenizer.bos_token, int):
            bos_id = tokenizer.bos_token
        if bos_id is None:
            return False
        ids = tokenizer("x").input_ids
        if len(ids) > 0 and ids[0] == bos_id:
            return True
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}],
            chat_template=template,
            tokenize=False,
            add_generation_prompt=False,
        )
        ids = tokenizer(rendered, add_special_tokens=False).input_ids
        return len(ids) > 0 and ids[0] == bos_id
    except Exception:  # the exporter's own fallback: trust the declared BOS
        return True


def report(found, **fields):
    """This script's whole result. The exit status says only whether the script
    itself ran; every outcome the parent tells apart is in here."""
    result = {
        "transformers": transformers.__version__,
        "found": found,
        "source": "tokenizer",
        "fallback": None,
        "names": None,
        "type": None,
        "sha256": None,
        "characters": None,
        "renders": None,
    }
    result.update(fields)
    return result


def main(spec):
    model = spec["model"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    template = getattr(tokenizer, "chat_template", None)
    found = {"source": "tokenizer"}
    if not template:
        from_json, fallback = chat_template_json(model)
        found["fallback"] = fallback
        if fallback["outcome"] == "unreachable":
            return report("unreachable", **found)
        if fallback["outcome"] == "found":
            template, found["source"] = from_json, "chat_template.json"
    if isinstance(template, dict) and template:
        # transformers keeps several named templates as a dict and, given no
        # tools, applies the one named "default" (`get_chat_template`).
        found["names"] = sorted(str(name) for name in template)
        if "default" not in template:
            return report("unnamed", **found)
        template = template["default"]
    if not template:
        return report("empty", type=type(template).__name__, **found)
    if not isinstance(template, str):
        return report("not_text", type=type(template).__name__, **found)
    if not template.strip():
        return report("blank", characters=len(template), **found)
    if "\r" in template:
        return report("carriage_return", **found)
    composed = spec["block"] + template
    # Bytes, not text: a text-mode write turns each newline into the platform's.
    Path(spec["out"]).write_bytes(composed.encode("utf-8"))
    cases = spec["single_turns"]

    def trained_context(context):
        # Where the family's rule sets `enable_thinking`, training renders every prompt
        # with it, so the checkpoint's side of a case that sets none renders with it too:
        # a bundle's template rendered with nothing has to render what was trained.
        if spec.get("enable_thinking") is None or "enable_thinking" in context:
            return context
        return {**context, "enable_thinking": spec["enable_thinking"]}

    candidates = {"composed": composed}
    if spec.get("canonical") is not None:
        candidates["canonical"] = spec["canonical"]
    forms = [form for form in cases[0] if form not in ("strings", "context")]
    # The start token each candidate's bundle would carry, which the runtime puts
    # in front of what it renders: the runtime's prompt is that and the rendering.
    start_tokens = {
        name: str(tokenizer.bos_token) if exporter_prepends_bos(tokenizer, text) else None
        for name, text in candidates.items()
    }

    def at_runtime(rendering, start):
        if start is None or "text" not in rendering:
            return rendering
        return {**rendering, "text": start + rendering["text"]}

    return report(
        "text",
        sha256=hashlib.sha256(template.encode("utf-8")).hexdigest(),
        characters=len(template),
        renders={
            "reference": [
                render(tokenizer, template, case["strings"], trained_context(case["context"]))
                for case in cases
            ],
            "candidates": {
                name: [
                    {
                        form: at_runtime(
                            runtime_render(text, case[form], True, **case["context"]),
                            start_tokens[name],
                        )
                        for form in forms
                    }
                    for case in cases
                ]
                for name, text in candidates.items()
            },
            "start_tokens": start_tokens,
            "unvouched": {name: unvouched(text) for name, text in candidates.items()},
            "parts_alone": render(tokenizer, template, cases[0]["one_part"]),
        },
        **found,
    )
'''

_SCRIPT_ENTRY = r"""

if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(sys.argv[2]).write_text(json.dumps(main(spec)), encoding="utf-8")
"""

_COMPOSE_SCRIPT = _COMPOSE_BODY + template_checks.RENDERER_SOURCE + _SCRIPT_ENTRY

# What `_COMPOSE_SCRIPT` may report as `found`; anything else is a script this
# litetune does not know how to read.
_TEMPLATE_FINDINGS = (
    "text",
    "empty",
    "blank",
    "carriage_return",
    "unnamed",
    "not_text",
    "unreachable",
)

# Without a template the exporter writes none: transformers leaves a tokenizer's
# template None (`tokenization_utils_base.py:1078`), `package_model` passes that
# on (`litert_lm_builder.py`) and `build_llm_metadata` writes a template only
# when it has one. LiteRT-LM v0.18.0 then makes its own default for
# the model type (`engine_settings.cc:480-484`), which for qwen3, qwen2p5 and
# generic_model prints each message's text between its `prompt_templates`
# prefix and suffix (`model_type_utils.cc:359-384`) -- empty here, since
# `prompt_templates` is filled only from a template too.
_NO_TEMPLATE_LEFT_ALONE = (
    "Left alone, the exporter would embed no template, and LiteRT-LM 0.18.0 would put its own "
    "default for the model type in its place, which prints the message text without the "
    "checkpoint's role markers"
)


def _fallback_said(fallback: Any) -> str:
    """What the `chat_template.json` lookup found, as a clause."""
    if not isinstance(fallback, dict):
        return ""
    where, outcome, error = fallback.get("path"), fallback.get("outcome"), fallback.get("error")
    if outcome == "absent" and where is None:
        return ", and its repository has no chat_template.json"
    if outcome == "absent":
        return f", and there is no {where}"
    if outcome == "no_key":
        return f", and {where} has no chat_template key"
    if outcome == "unusable":
        return f", and {where} could not be used ({error})"
    if outcome == "found":
        return f", and the chat_template in {where} is null"
    return ""


def _whose(report: dict[str, Any]) -> str:
    """Where the template the script judged came from, as the subject of a sentence."""
    if report.get("source") == "chat_template.json":
        fallback = report.get("fallback")
        where = fallback.get("path") if isinstance(fallback, dict) else None
        return f"the chat_template in {where or 'chat_template.json'}"
    return "the tokenizer's chat template"


def _template_refusal(model: str, report: dict[str, Any]) -> str | None:
    """Why the checkpoint gives the block no template to go in front of.

    None for "text", "unreachable", and any finding not named here: those are
    the environment's, or a script this litetune cannot read, which is `could
    not check`, never a fact about the checkpoint.
    """
    found, names, whose = report.get("found"), report.get("names"), _whose(report)
    from_tokenizer = report.get("source") != "chat_template.json"
    fallback = _fallback_said(report.get("fallback")) if from_tokenizer else ""
    if found == "unnamed":
        return (
            f"{model}: {whose} holds {len(names or ())} named templates "
            f"({', '.join(map(str, names or ()))}) and none named 'default', the one "
            "transformers applies when it is given no tools"
        )
    if found == "empty" and names:
        return f"{model}: {whose} named 'default' is empty"
    if found == "empty" and report.get("type") == "NoneType":
        fallback = _fallback_said(report.get("fallback"))
        return (
            f"{model}: the tokenizer carries no chat template{fallback}. {_NO_TEMPLATE_LEFT_ALONE}"
        )
    if found == "empty":
        return f"{model}: {whose} is empty (a {report.get('type')}){fallback}"
    if found == "blank":
        return (
            f"{model}: {whose} is {report.get('characters')} characters of whitespace, which would "
            "render as itself for every conversation"
        )
    if found == "carriage_return":
        return (
            f"{model}: {whose} contains a carriage return. The exporter reads the composed file in "
            "text mode, which turns each one into a newline, so the bundle would not carry the "
            "checkpoint's template unchanged"
        )
    if found == "not_text":
        return f"{model}: {whose} is a {report.get('type')}, not text"
    return None


def _template_advice() -> str:
    """What a refusal tells the caller to do instead, as `convert` accepts it."""
    return (
        "litetune puts its text-parts block in front of the chat template the checkpoint's own "
        "tokenizer carries, and exports nothing without the block. To choose the template "
        f"yourself, pass --flag={models.TEMPLATE_FLAG}=<file>; it is used as given, so on "
        "LiteRT-LM 0.18.0 it has to read a list of parts itself, which is what the block put in "
        f"front of a template does: {models.packaged_template(models.TEXT_PARTS_BLOCK)}"
    )


def _quoted(text: str, limit: int = 160) -> str:
    return template_checks.quoted(text, limit)


# How the two sides of single-turn identity are rendered, said wherever it is.
_RENDERED_HOW = (
    "the checkpoint's side through transformers' apply_chat_template, as training rendered it, "
    "and the bundle's through the {env} environment's Jinja2 configured as LiteRT-LM's MiniJinja "
    "(`template_checks`), not through LiteRT-LM itself"
)


@dataclass(frozen=True)
class TemplateChoice:
    """Which template the renderings say to hand the exporter, or why none.

    `source` is "canonical" or "composed", None with a `refusal`.
    `canonical_differences` says why a canonical template that was offered was
    not chosen. `parts_alone_same` is whether the checkpoint's template alone
    renders the probe given as parts as it renders it given as a string (None:
    unknown).
    """

    source: str | None
    refusal: str | None = None
    canonical_differences: tuple[str, ...] = ()
    parts_alone_same: bool | None = None
    # Why the composed template's single turns were not checked: it uses what
    # the renderer does not vouch for. `could not check`, never a pass.
    unchecked: str | None = None


def _environment_faults(renders: Any) -> list[str]:
    """The errors a rendering reported as the environment's, not the template's."""
    if not isinstance(renders, dict):
        return []
    reference = renders.get("reference")
    entries = [*(reference if isinstance(reference, list) else []), renders.get("parts_alone")]
    return [
        str(entry.get("error"))
        for entry in entries
        if isinstance(entry, dict) and entry.get("environment") is True
    ]


def _choose_template(
    model: str, renders: Any, canonical: str | None, env_name: str = "export"
) -> TemplateChoice:
    """What `_COMPOSE_SCRIPT`'s renderings say to hand the exporter.

    The checkpoint's own template must render the probe, the first single-turn
    case, and print its text; otherwise nothing can be checked against it and
    the composition is refused. Then `canonical`, the rule's canonical template
    when the plan offers one, is chosen if it renders every single-turn case as
    the checkpoint's template does; then the composed template, under the same
    condition, or a refusal. Raises ValueError for renderings this litetune
    cannot read.
    """
    if not isinstance(renders, dict) or not isinstance(renders.get("candidates"), dict):
        raise ValueError(f"the script reported renders this litetune cannot read: {renders!r}")
    probe = template_checks.references(renders.get("reference"))[0]
    alone = template_checks.Rendering.read(renders.get("parts_alone"))
    if probe.text is None:
        return TemplateChoice(
            None,
            refusal=(
                f"{model}: the template raises on one user message given as a string "
                f"({probe.error}) -- an error of the template's own, not of the environment"
            ),
        )
    alone_same = alone.text == probe.text
    if PROBE_TEXT not in probe.text:
        return TemplateChoice(
            None,
            refusal=(
                f"{model}: the template, given one user message as a string, does not print its "
                f"text: it rendered {_quoted(probe.text)}"
            ),
            parts_alone_same=alone_same,
        )
    candidates = renders["candidates"]
    vouching = renders.get("unvouched")
    if not isinstance(vouching, dict):
        raise ValueError(f"the script reported no unvouched constructs: {vouching!r}")
    total = len(template_checks.SINGLE_TURNS) * len(template_checks.FORMS)
    passed_over: tuple[str, ...] = ()
    if canonical is not None:
        gaps = template_checks.unvouched(vouching.get("canonical"))
        if gaps:
            passed_over = (f"it uses {', '.join(gaps)}, which the renderer does not vouch for",)
        else:
            differences = template_checks.single_turn_differences(
                renders["reference"], candidates.get("canonical")
            )
            if not differences:
                return TemplateChoice("canonical", parts_alone_same=alone_same)
            passed_over = tuple(d.describe() for d in differences)
    gaps = template_checks.unvouched(vouching.get("composed"))
    if gaps:
        return TemplateChoice(
            None,
            unchecked=(
                f"{model}: its chat template uses {', '.join(gaps)}, which litetune's renderer "
                "does not render as LiteRT-LM's MiniJinja does, so whether the bundle would "
                "render single turns as the checkpoint's own template does was not checked"
            ),
            canonical_differences=passed_over,
            parts_alone_same=alone_same,
        )
    differences = template_checks.single_turn_differences(
        renders["reference"], candidates.get("composed")
    )
    if differences:
        refusal = (
            f"{model}: the text-parts block turns a list of text parts into the string a template "
            f"written for a string expects, and this template does not render that way: "
            f"{len(differences)} of {total} single-turn renderings differ, the first "
            f"{differences[0].describe()}. Rendered {_RENDERED_HOW.format(env=env_name)}"
        )
        if passed_over:
            refusal += (
                f". LiteRT-LM's {canonical} does not render them as the checkpoint's does either: "
                f"{len(passed_over)} of {total} differ, the first {passed_over[0]}"
            )
        return TemplateChoice(
            None, refusal=refusal, canonical_differences=passed_over, parts_alone_same=alone_same
        )
    return TemplateChoice(
        "composed", canonical_differences=passed_over, parts_alone_same=alone_same
    )


def _canonical_basis(
    request: ExportRequest, canonical: str, template_sha256: object
) -> tuple[str | None, str | None]:
    """Why the rule's canonical template is offered for this checkpoint, or why it is
    withheld: (offered, withheld), exactly one of them a reason.

    Offered on one of two grounds, and then chosen only if every single-turn
    case renders as the checkpoint's own template renders it.

    The training record. `tune` records how it trained beside the checkpoint
    (`litetune.json`: `prompt_mode`, and `declarations_sha256` for a run with
    tool declarations), and `verify` reads the same record. A
    `runtime_rendered` run without declarations rendered one user message, its
    content a string, with no tools and no `enable_thinking`
    (`prompt_mode.RENDERING_SOURCE`): the first single-turn case, which the
    others go beyond. A `prerendered` run, one with declarations, which the
    record keeps only as a digest, or a record that cannot be read or names no
    mode, is not shown to be covered, and keeps the checkpoint's own template.

    The family's own template, for a checkpoint with no record at all -- one
    litetune did not train, such as the base model converted as published: a
    checkpoint whose chat template is, byte for byte, one the family ships
    (`models.CANONICAL_UPSTREAM`) is in the family's own chat format, which is
    the format LiteRT-LM's canonical template is published for. Any other
    template without a record is withheld. This ground is a compatibility
    heuristic, not training provenance: the bytes say which chat format the
    checkpoint's tokenizer is configured for, and nothing about the prompts its
    weights were trained on. A checkpoint trained elsewhere on another format
    that kept the family's template unchanged is offered the canonical template
    all the same.

    No record means none at all: `models.read_training_record` returns `None`.
    A `litetune.json` that is there and cannot be read -- a directory, a FIFO
    or a device, a link going nowhere, a permission failure, text that is not a
    JSON object -- is a record this cannot read, and withholds, whatever the
    template.
    """
    # Here, not at the top: `verify` imports this module.
    from litetune.verify import declarations_sha256_in, prompt_mode_in

    sidecar = Path(request.model) / models.PROVENANCE_NAME
    try:
        record = models.read_training_record(request.model)
    except (OSError, ValueError) as exc:
        return None, f"{sidecar} could not be read ({type(exc).__name__}: {exc})"
    if record is None:
        upstream = models.CANONICAL_UPSTREAM.get(canonical, {})
        if isinstance(template_sha256, str) and template_sha256 in upstream:
            return (
                f"{request.model} carries no {models.PROVENANCE_NAME}, and its chat template is "
                f"{upstream[template_sha256]}, byte for byte (sha256 {template_sha256[:12]}): "
                "the family's own chat format, which LiteRT-LM publishes this template for"
            ), None
        return None, (
            f"{request.model} carries no {models.PROVENANCE_NAME}, so nothing records that it was "
            "trained on prompts rendered through its chat template, and its chat template "
            f"(sha256 {str(template_sha256)[:12]}) is not one the family ships unchanged"
        )
    try:
        mode = prompt_mode_in(record)
        declarations = declarations_sha256_in(record)
    except ValueError as exc:
        return None, f"{sidecar} could not be read ({type(exc).__name__}: {exc})"
    if mode is None:
        return None, f"{sidecar} records no prompt_mode"
    if mode is PromptMode.PRERENDERED:
        return None, (
            f"{sidecar} records that it was trained prerendered: its training prompts never went "
            "through the chat template"
        )
    if declarations is not None:
        return None, (
            f"{sidecar} records that it was trained with tool declarations (sha256 "
            f"{declarations[:12]}), which litetune keeps as a digest alone, so the single-turn "
            "cases cannot render the prompts it was trained on"
        )
    return f"{sidecar} records that it was trained runtime_rendered without declarations", None


@dataclass(frozen=True)
class ComposedTemplate:
    """The file every recipe's exporter is handed, and what it holds."""

    path: Path
    # What was written, the block and the checkpoint's template or the
    # canonical template; what each bundle's `jinja_prompt_template` is read
    # back against.
    text: str
    # The checkpoint's own template, which the file was checked against.
    template_sha256: str
    composed_sha256: str
    # "composed", or "canonical" for the rule's `canonical_template`; and the
    # rule's canonical template, whether it was offered, chosen or neither.
    source: str = "composed"
    canonical: str | None = None
    # The start token the exporter writes for this file, as `_COMPOSE_SCRIPT`
    # predicted it from the checkpoint's tokenizer, and which the single turns
    # were checked with in front of the runtime's rendering; None for none.
    start_token: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "template_sha256": self.template_sha256,
            "composed_sha256": self.composed_sha256,
            "source": self.source,
            "canonical": self.canonical,
            "start_token": self.start_token,
        }


def compose_chat_template(request: ExportRequest) -> tuple[Check, ComposedTemplate | None]:
    """Write the chat template the plan's marker stands for, checked against the checkpoint's own.

    Returns the check and, when it passed, the file every recipe's exporter is
    handed in place of one of `models.WRITTEN_AT_EXPORT`. The template is read
    in the export environment by `_COMPOSE_SCRIPT`, as the exporter would read
    it, and written after `models.TEXT_PARTS_BLOCK` unchanged to a name of this
    run's own; that file is read back here and must be exactly the block
    followed by the template the script reported. The script renders the
    single-turn cases in `template_checks` through the checkpoint's template and
    through each candidate, and `_choose_template` reads them: the rule's
    canonical template when the plan offers one and it renders every case as
    the checkpoint's does, written over that file; otherwise the composed one,
    which must. Only then is it renamed to its content-addressed name. A
    checkpoint whose template cannot be composed is `failed`, a script that
    could not say is `could not check`, and either way nothing is returned and
    this run's file is gone. A file another run left, under any name, is never
    touched.
    """
    output_dir = request.output_dir.absolute()
    output_dir.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(
        prefix=COMPOSED_TEMPLATE_PREFIX, suffix=".partial", dir=output_dir
    )
    os.close(handle)
    partial = Path(name)
    try:
        return _compose_chat_template(request, partial)
    finally:
        # Renamed away when it was accepted; this run's own name either way.
        partial.unlink(missing_ok=True)


def _compose_chat_template(
    request: ExportRequest, partial: Path
) -> tuple[Check, ComposedTemplate | None]:
    block_path = Path(models.packaged_template(models.TEXT_PARTS_BLOCK))
    block = block_path.read_bytes()
    observed: dict[str, Any] = {
        "model": request.model,
        "block": str(block_path),
        "block_sha256": hashlib.sha256(block).hexdigest(),
    }
    # Read and rendered whenever the rule names one; whether it is offered is
    # decided once the checkpoint's own template is known.
    canonical = request.canonical_template
    canonical_text: str | None = None
    if canonical is not None:
        try:
            canonical_text = models.canonical_template_text(canonical)
        except (OSError, ValueError) as exc:
            logger.exception("could not read the packaged canonical template %s", canonical)
            return Check.unchecked(
                CHAT_TEMPLATE_CHECK,
                f"{request.model}: the packaged canonical template could not be used ({exc})",
                observed=observed | {"canonical": canonical},
            ), None
        observed |= {
            "canonical": canonical,
            "canonical_sha256": hashlib.sha256(canonical_text.encode("utf-8")).hexdigest(),
        }
    # What training rendered every prompt with, where the family's rule sets it.
    rules = models.identify(request.base_model or request.model)
    thinking = models.trained_thinking(request.model, request.base_model)
    if thinking is not None:
        observed["enable_thinking"] = thinking
    with tempfile.TemporaryDirectory(prefix="litetune-template-") as tmp:
        work = Path(tmp)
        script = work / "compose_template.py"
        script.write_text(_COMPOSE_SCRIPT, encoding="utf-8")
        spec = work / "spec.json"
        result = work / "result.json"
        spec.write_text(
            json.dumps(
                {
                    "model": request.model,
                    "block": block.decode("utf-8"),
                    "out": str(partial),
                    "canonical": canonical_text,
                    "single_turns": template_checks.single_turn_spec(),
                    "enable_thinking": thinking,
                }
            ),
            encoding="utf-8",
        )
        try:
            proc = request.env.run(
                ["python", str(script), str(spec), str(result)], timeout=request.timeout_s
            )
        except subprocess.TimeoutExpired:
            return Check.unchecked(
                CHAT_TEMPLATE_CHECK,
                f"the script reading {request.model}'s chat template gave no result after "
                f"{request.timeout_s}s (timeout)",
                observed=observed,
            ), None
        stderr = proc.stderr or ""
        reading = read_returncode(proc.returncode)
        if proc.returncode != 0 or not result.is_file():
            # The script does not catch its own errors, so a failed tokenizer
            # load arrives as a traceback whose last line is the reason.
            last = next((ln for ln in reversed(stderr.splitlines()) if ln.strip()), "no stderr")
            if proc.returncode == 0:
                what = "exited 0 and wrote no result"
            elif reading.conclusive:
                what = reading.describe()
            else:
                what = f"was {reading.describe(f'{request.model} chat template')}"
            logger.warning("chat template script for %s failed:\n%s", request.model, _tail(stderr))
            return Check.unchecked(
                CHAT_TEMPLATE_CHECK,
                f"the script reading {request.model}'s chat template {what}: {last}",
                observed=observed | {"exit": reading.as_dict(), "stderr_tail": _tail(stderr, 2000)},
            ), None
        try:
            report = json.loads(result.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            return Check.unchecked(
                CHAT_TEMPLATE_CHECK,
                f"the script reading {request.model}'s chat template wrote a result that is not "
                f"JSON: {exc}",
                observed=observed,
            ), None
    if not isinstance(report, dict):
        return Check.unchecked(
            CHAT_TEMPLATE_CHECK,
            f"the script reading {request.model}'s chat template wrote {type(report).__name__}, "
            "not a report",
            observed=observed,
        ), None

    observed |= {
        "transformers": report.get("transformers"),
        "template_source": report.get("source"),
        "chat_template_json": report.get("fallback"),
        "template_names": report.get("names"),
        "template_sha256": report.get("sha256"),
        "template_characters": report.get("characters"),
    }
    found = report.get("found")
    if found not in _TEMPLATE_FINDINGS:
        return Check.unchecked(
            CHAT_TEMPLATE_CHECK,
            f"the script reading {request.model}'s chat template reported {found!r}, which is "
            f"not one of {list(_TEMPLATE_FINDINGS)}",
            observed=observed,
        ), None
    if found == "unreachable":
        fallback = report.get("fallback")
        error = fallback.get("error") if isinstance(fallback, dict) else None
        return Check.unchecked(
            CHAT_TEMPLATE_CHECK,
            f"{request.model}: the tokenizer carries no chat template, and the chat_template.json "
            f"the exporter would fall back to could not be looked up ({error}). That is the "
            "Hub's, the network's or the file system's, not a fact about the checkpoint",
            observed=observed,
        ), None
    if found != "text":
        refusal = _template_refusal(request.model, report)
        if refusal is None:
            return Check.unchecked(
                CHAT_TEMPLATE_CHECK,
                f"the script reading {request.model}'s chat template reported {found!r}, which "
                "this litetune does not know how to state",
                observed=observed,
            ), None
        return Check.failed(
            CHAT_TEMPLATE_CHECK, f"{refusal}. {_template_advice()}", observed=observed
        ), None

    written = partial.read_bytes()
    if not written.startswith(block) or (
        hashlib.sha256(written[len(block) :]).hexdigest() != report.get("sha256")
    ):
        return Check.unchecked(
            CHAT_TEMPLATE_CHECK,
            f"{partial} does not hold the text-parts block followed by the template whose "
            f"sha256 the script reported ({report.get('sha256')}); nothing was exported with it",
            observed=observed,
        ), None

    renders = report.get("renders")
    faults = _environment_faults(renders)
    if faults:
        return Check.unchecked(
            CHAT_TEMPLATE_CHECK,
            f"{request.model}: the probe could not render in the {request.env.name} environment "
            f"({faults[0]}). That is the environment's, not a fact about the template",
            observed=observed,
        ), None
    offered: str | None = None
    withheld: str | None = None
    if canonical is not None:
        offered, withheld = _canonical_basis(request, canonical, report.get("sha256"))
        observed |= {"canonical_offered": offered, "canonical_withheld": withheld}
    try:
        choice = _choose_template(
            request.model, renders, canonical if offered else None, request.env.name
        )
    except ValueError as exc:
        return Check.unchecked(CHAT_TEMPLATE_CHECK, str(exc), observed=observed), None
    observed["renders_parts_without_the_block"] = choice.parts_alone_same
    if offered:
        observed["canonical_differences"] = list(choice.canonical_differences)
    if choice.unchecked is not None:
        return Check.unchecked(
            CHAT_TEMPLATE_CHECK, f"{choice.unchecked}. {_template_advice()}", observed=observed
        ), None
    if choice.refusal is not None or choice.source is None:
        return Check.failed(
            CHAT_TEMPLATE_CHECK, f"{choice.refusal}. {_template_advice()}", observed=observed
        ), None

    if choice.source == "canonical":
        if canonical_text is None:
            raise RuntimeError(f"{request.model}: the canonical template was chosen unread")
        # Over this run's own file, which is renamed below as the composed one
        # would have been.
        written = canonical_text.encode("utf-8")
        partial.write_bytes(written)
    composed_sha256 = hashlib.sha256(written).hexdigest()
    final = request.composed_template_path(composed_sha256)
    # Content-addressed, so a regular file already at that name with these very bytes is
    # this template, from an earlier run: ours to replace. Anything else there is not.
    try:
        owned.rename_owned(partial, final, lambda held: _sha256(held) == composed_sha256)
    except owned.NotOurs as exc:
        return Check.unchecked(
            CHAT_TEMPLATE_CHECK,
            f"the composed template was not put in place: {exc}. Nothing was exported with "
            "it; move that away, or pass another --output-dir",
            observed=observed | {"composed_sha256": composed_sha256},
        ), None
    starts = renders.get("start_tokens") if isinstance(renders, dict) else None
    start = starts.get(choice.source) if isinstance(starts, dict) else None
    composed = ComposedTemplate(
        path=final,
        text=written.decode("utf-8"),
        template_sha256=str(report.get("sha256")),
        composed_sha256=composed_sha256,
        source=choice.source,
        canonical=request.canonical_template,
        start_token=start if isinstance(start, str) else None,
    )
    observed |= {
        "composed": str(final),
        "composed_sha256": composed_sha256,
        "chosen": choice.source,
    }
    checkpoints = (
        f"{request.model}'s own chat template (from its {report.get('source')}, sha256 "
        f"{composed.template_sha256[:12]}, {report.get('characters')} characters) as transformers "
        f"{report.get('transformers')} reads it in the {request.env.name} environment"
    )
    cases = len(template_checks.SINGLE_TURNS) * len(template_checks.FORMS)
    rendered = (
        f"each of {cases} single-turn renderings -- with and without a system message, the text "
        "in one part and in two, enable_thinking undefined, true and false, with no tools and "
        "with one -- is the same on both sides, "
        + (
            f"the checkpoint's side rendering enable_thinking undefined as {thinking}, as "
            f"{rules.family}'s rule trains it (models.ModelRules.enable_thinking), "
            if thinking is not None and rules is not None
            else ""
        )
        + _RENDERED_HOW.format(env=request.env.name)
        + "; verify's rendering check is what checks the runtime"
    )
    exported = (
        f"Every recipe exports with {models.TEMPLATE_FLAG}={final}, and each bundle's template "
        "is read back"
    )
    if choice.source == "canonical":
        detail = (
            f"{final}: LiteRT-LM's canonical template {canonical}, offered because {offered}, "
            f"and checked against {checkpoints}: {rendered}. {exported}"
        )
    else:
        detail = (
            f"{final}: litetune's text-parts block, then {checkpoints}. Through the block, "
            f"{rendered}. {exported}"
        )
        if withheld is not None:
            detail += f". LiteRT-LM's canonical template {canonical} was not offered: {withheld}"
        elif choice.canonical_differences:
            detail += (
                f". LiteRT-LM's canonical template {canonical} was not chosen: "
                f"{len(choice.canonical_differences)} of {cases} single-turn renderings differ "
                f"from the checkpoint's, the first {choice.canonical_differences[0]}"
            )
    return Check.passed(CHAT_TEMPLATE_CHECK, detail, observed=observed), composed


# Runs inside envs.EXPORT, where `litert_lm_builder` and `tomllib` live. The
# bundle format is the builder's to define, so every fact about it -- how a
# section is laid out, which keys the rebuild regenerates, what a declaration
# looks like -- is read through the builder's own `unpack`/`pack` and parsed
# with a real TOML parser. A regex over the text would read `[[section]]`
# inside a string value as a section; this cannot.
_REPACK_SCRIPT = r'''
"""Set one metadata key on a bundle's prefill/decode section; verify by round-trip.

Reads JSON {artifact, work, key, value, template_out} from argv[1]. Writes JSON
to argv[2]:
  {"declared": <str|null>, "written": <bool>, "reason": <str|null>,
   "broken": <str|null>}
`declared` is the value the section carries after this script (or before it,
if it was left alone); `written` says whether the file was replaced. `broken`
says why the bundle itself is unsound, found before anything was unpacked.

With `template_out` set, the bundle's LlmMetadata `jinja_prompt_template` is
written there as JSON as soon as the first unpack has it --
  {"sections": <int>, "present": <bool>, "template": <str|null>,
   "start_token": <str|[int]|null>, "max_num_tokens": <int|null>}
-- and a rebuild that would change it is refused, so it describes the file
that is left at `artifact` whatever happens after.

With `model_type` set (`ModelRules.bundle_model_type`), a bundle whose
LlmMetadata says `llm_model_type { generic_model {} }` with no field set is
typed that case instead, an empty message, and a rebuild whose LlmMetadata is
anything but the original with that one field changed is refused. The report's
`model_type` is the case the file left at `artifact` carries.

With `stop_tokens` set (`ModelRules.bundle_stop_tokens`), each one the LlmMetadata does
not name by its text is added as a `stop_tokens { token_str }`, in the same edit as the
type; the report's `stop_tokens` are the ones the file left at `artifact` names by text.

With `drop_sampler` set, the LlmMetadata's `sampler_params` is cleared in that edit too; the
report's `sampler_left` is the sampler the file at `artifact` still declares, where the
rebuild without it was not made.

With `call_config` set (hex of a serialized `ToolCallConfig`,
`ModelRules.bundle_call_config`), a bundle whose LlmMetadata carries no field 15
gets that message as its `tool_call_config`. This builder's proto may have no
such field: its text `unpack` would drop one, and a text it packed could not say
one. So the LlmMetadata is serialized with this proto and the field appended to
the bytes, a tag, a length and the message, and handed to `pack` as a binary
file, which it copies as it is. The check reads the rebuilt bundle's LlmMetadata
section by its header's offsets: its bytes must be the ones written, byte for
byte, and a rebuild whose bytes are not is refused. The report's `call_config`
says whether the file left at `artifact` carries exactly that message as its one
field 15. This is the last rebuild of a bundle `convert` makes; `decision_section`'s,
which `bundle` makes later, carries the field through as bytes too.

With `kv_cache` set, the template's reading carries the prefill_decode graph's KV cache
inputs too, by signature (`kv_caches`), or why they could not be read.
"""
import copy
import inspect
import io
import json
import mmap
import os
import struct
import sys
import tomllib
from pathlib import Path

from litert_lm_builder import litertlm_builder as lb
from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_peek

VOLATILE = {"uuid", "creation_timestamp"}


def load(path):
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def prefill_sections(doc):
    return [
        s
        for s in doc.get("section", [])
        if s.get("section_type") == "TFLiteModel"
        and str(s.get("model_type", "")).lower() == "prefill_decode"
    ]


def declared_in(section, key):
    for entry in section.get("additional_metadata", []) or []:
        if entry.get("key") == key:
            return str(entry.get("value", ""))
    if key in section:
        return str(section[key])
    return None


def comparable(doc):
    """The document with the two regenerated system keys removed and paths by name."""
    sm = doc.get("system_metadata", {})
    entries = [e for e in sm.get("entries", []) if e.get("key") not in VOLATILE]
    sections = copy.deepcopy(doc.get("section", []))
    for s in sections:
        if "data_path" in s:
            s["data_path"] = os.path.basename(s["data_path"])
    return {"system_metadata": {"entries": entries}, "section": sections}


def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    return toml_string(str(v))


def toml_string(text):
    """A TOML basic string. Not json.dumps: that writes a character outside the
    BMP as a UTF-16 surrogate pair (`\\ud83d\\ude80`), which TOML forbids and
    tomllib rejects, so one emoji in any metadata value would sink the pack."""
    out = []
    for ch in text:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif o < 0x20 or o == 0x7F:
            out.append(f"\\u{o:04X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def entry_line(e):
    """One element of an `entries` / `additional_metadata` array. Both arrays
    carry the same {key, value_type, value} shape, so both are written here."""
    return (
        f"  {{ key = {toml_value(e['key'])}, "
        f"value_type = {toml_value(e['value_type'])}, "
        f"value = {toml_value(e['value'])} }},"
    )


def write_toml(doc, path):
    """Emit TOML for the builder to read back. Only the shapes `unpack` writes."""
    lines = ["[system_metadata]", "entries = ["]
    lines += [entry_line(e) for e in doc.get("system_metadata", {}).get("entries", [])]
    lines += ["]", ""]
    for sec in doc.get("section", []):
        lines.append("[[section]]")
        for k, v in sec.items():
            if k == "additional_metadata":
                continue
            lines.append(f"{k} = {toml_value(v)}")
        meta = sec.get("additional_metadata") or []
        if meta:
            lines.append("additional_metadata = [")
            lines += [entry_line(e) for e in meta]
            lines.append("]")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def pack(toml_path, out):
    """The builder's own `pack`, every model's weights left in its graph. From 0.20.0 on the
    builder moves them into sections of their own by default, which needs LiteRT-LM 0.19.0
    (`MIN_RUNTIME_VERSION_FOR_EXTERNAL_WEIGHTS`); earlier builders take no such argument."""
    placement = {}
    if "weights_in_model_graph" in inspect.signature(lb.pack).parameters:
        placement["weights_in_model_graph"] = True
    lb.pack(str(toml_path), str(out), **placement)


def chat_template_in(directory, doc, graphs=False, kv=False):
    """The LlmMetadata section's `jinja_prompt_template`, as `unpack` wrote it:
    text, through the builder's own proto (`litertlm_peek` `_dump_llm_metadata_proto`).
    With `graphs`, the vision sections' input and output shapes too (`vision_graphs`); with
    `kv`, the prefill_decode graph's KV cache inputs (`kv_caches`), or why they were not read."""
    from google.protobuf import text_format
    from litert_lm_builder.runtime.proto import llm_metadata_pb2

    sections = [s for s in doc.get("section", []) if s.get("section_type") == "LlmMetadata"]
    if len(sections) != 1:
        return {"sections": len(sections), "present": False, "template": None}
    text = (Path(directory) / os.path.basename(sections[0]["data_path"])).read_text(
        encoding="utf-8"
    )
    meta = text_format.Parse(text, llm_metadata_pb2.LlmMetadata())
    present = meta.HasField("jinja_prompt_template")
    start = None
    if meta.HasField("start_token"):
        token = meta.start_token
        start = token.token_str if token.HasField("token_str") else list(token.token_ids.ids)
    found = {
        "sections": 1,
        "present": present,
        "template": meta.jinja_prompt_template if present else None,
        "start_token": start,
        # The most tokens the runtime holds a session to, which the exporter writes as the cache
        # length under `--llm_metadata_max_num_tokens_override=0`; `None` where it is not set.
        "max_num_tokens": int(meta.max_num_tokens) if has(meta, "max_num_tokens") else None,
        "vision": vision_in(doc, meta, directory if graphs else None),
        "audio": audio_in(doc, meta),
    }
    # Only where asked, so that every other reading is what it was.
    if kv:
        try:
            found["kv_cache"] = kv_caches(directory, doc)
        except Exception as exc:  # noqa: BLE001 - said as the reading's, not the repack's end
            found["kv_cache_unread"] = f"{type(exc).__name__}: {exc}"
    return found


def readable(reading, dropped):
    """A `chat_template_in` reading less what a rebuild may change: the vision sections'
    constraints, and the sampler where it was `dropped`."""
    audio = reading.get("audio")
    if dropped and audio:
        audio = {k: v for k, v in audio.items() if k != "sampler"}
    return {**reading, "vision": None, "audio": audio}


def has(message, name):
    """Whether `message` sets `name`; a scalar without presence counts when it is not zero."""
    try:
        return message.HasField(name)
    except ValueError:
        return bool(getattr(message, name))


def token_of(message, name):
    if not has(message, name):
        return None
    token = getattr(message, name)
    return token.token_str if token.HasField("token_str") else list(token.token_ids.ids)


def section_type_of(section):
    """A section's model type as `unpack` names it, `tf_lite_` dropped."""
    return str(section.get("model_type", "")).lower().removeprefix("tf_lite_")


def tensor_shapes(path):
    """The inputs' and outputs' shapes of a TFLite graph's first signature, by name, through the
    builder's own schema (`litert_lm_builder.tflite_schema_py_generated`)."""
    from litert_lm_builder import tflite_schema_py_generated as schema

    model = schema.Model.GetRootAs(Path(path).read_bytes(), 0)
    if model.SignatureDefsLength() < 1:
        return None
    signature = model.SignatureDefs(0)
    graph = model.Subgraphs(signature.SubgraphIndex())

    def shapes(count, get):
        out = {}
        for index in range(count):
            item = get(index)
            tensor = graph.Tensors(item.TensorIndex())
            out[item.Name().decode("utf-8")] = (
                [int(d) for d in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []
            )
        return out

    return {
        "inputs": shapes(signature.InputsLength(), signature.Inputs),
        "outputs": shapes(signature.OutputsLength(), signature.Outputs),
    }


def vision_graphs(directory, doc):
    """Each vision section's graph shapes (`tensor_shapes`), by its type; None for one that
    has no file to read."""
    out = {}
    for section in doc.get("section", []):
        kind = section_type_of(section)
        if kind not in ("vision_encoder", "vision_adapter") or "data_path" not in section:
            continue
        out[kind] = tensor_shapes(Path(directory) / os.path.basename(section["data_path"]))
    return out


# litert-torch 0.11.1's names for a graph's KV cache inputs, `kv_cache_k_<n>` and
# `kv_cache_v_<n>` (`export_hf/export.py:935`).
KV_CACHE_PREFIX = "kv_cache_"


def kv_caches(directory, doc):
    """Each prefill_decode graph's KV cache inputs, by signature and name, as their shapes.

    Every signature, not only the first: one is exported per cache length
    (`export_lib.py:1091-1093`). The file is mapped, not read: the graph holds the weights.
    """
    from litert_lm_builder import tflite_schema_py_generated as schema

    out = {}
    for section in prefill_sections(doc):
        if "data_path" not in section:
            continue
        with open(Path(directory) / os.path.basename(section["data_path"]), "rb") as handle:
            buf = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        model = schema.Model.GetRootAs(buf, 0)
        for index in range(model.SignatureDefsLength()):
            signature = model.SignatureDefs(index)
            graph = model.Subgraphs(signature.SubgraphIndex())
            caches = {}
            for at in range(signature.InputsLength()):
                item = signature.Inputs(at)
                name = item.Name().decode("utf-8")
                if not name.startswith(KV_CACHE_PREFIX):
                    continue
                tensor = graph.Tensors(item.TensorIndex())
                caches[name] = (
                    [int(d) for d in tensor.ShapeAsNumpy()] if tensor.ShapeLength() else []
                )
            out[signature.SignatureKey().decode("utf-8")] = caches
    return out


LFM2_IMAGE_FIELDS = (
    "patch_width",
    "patch_height",
    "max_num_patches",
    "pooling_kernel_size",
    "image_tensor_height",
    "image_tensor_width",
)


def vision_in(doc, meta, directory=None):
    """What the bundle carries for pictures: section types, constraints, media fields, sampler;
    with `directory`, the vision sections' graph shapes too."""
    types = sorted({section_type_of(s) for s in doc.get("section", []) if s.get("model_type")})
    constraints = {}
    for section in doc.get("section", []):
        kind = section_type_of(section)
        value = section.get("backend_constraint")
        if kind not in ("vision_encoder", "vision_adapter") or value is None:
            continue
        if kind not in constraints:
            # Preserve one section's exact value so validation can name bad
            # case, spacing and empty entries exactly as the bundle carries it.
            constraints[kind] = value
        elif isinstance(constraints[kind], str) and isinstance(value, str):
            left = set(constraints[kind].split(","))
            constraints[kind] = ",".join(sorted(left & set(value.split(","))))
    gemma4 = None
    if has(meta, "llm_model_type") and has(meta.llm_model_type, "gemma4"):
        g = meta.llm_model_type.gemma4
        gemma4 = {
            "start_of_image_token": token_of(g, "start_of_image_token"),
            "end_of_image_token": token_of(g, "end_of_image_token"),
            "max_num_patches": int(g.max_num_patches) if has(g, "max_num_patches") else None,
        }
    found = {
        "section_types": types,
        "constraints": constraints,
        "gemma4": gemma4,
        "sampler": sampler_in(meta),
    }
    # Read where they are asked for, so that a Gemma 4 bundle's reading is what it was.
    if directory is not None:
        lfm2 = None
        if has(meta, "llm_model_type") and has(meta.llm_model_type, "lfm2"):
            l2 = meta.llm_model_type.lfm2
            lfm2 = {
                "start_of_image_token": token_of(l2, "start_of_image_token"),
                "end_of_image_token": token_of(l2, "end_of_image_token"),
                **{name: int(getattr(l2, name)) for name in LFM2_IMAGE_FIELDS},
                "normalization_mean": [float(v) for v in l2.normalization_mean],
                "normalization_std": [float(v) for v in l2.normalization_std],
                "normalization_rescale_factor": float(l2.normalization_rescale_factor),
            }
        found["lfm2"] = lfm2
        fast_vlm = None
        if has(meta, "llm_model_type") and has(meta.llm_model_type, "fast_vlm"):
            fv = meta.llm_model_type.fast_vlm
            fast_vlm = {
                "image_tensor_height": int(fv.image_tensor_height),
                "image_tensor_width": int(fv.image_tensor_width),
            }
        found["fast_vlm"] = fast_vlm
        found["graphs"] = vision_graphs(directory, doc)
    return found


def audio_in(doc, meta):
    """What the bundle carries for audio: section types, Gemma 4's audio markers, sampler."""
    types = sorted({section_type_of(s) for s in doc.get("section", []) if s.get("model_type")})
    gemma4 = None
    if has(meta, "llm_model_type") and has(meta.llm_model_type, "gemma4"):
        g = meta.llm_model_type.gemma4
        gemma4 = {
            "start_of_audio_token": token_of(g, "start_of_audio_token"),
            "end_of_audio_token": token_of(g, "end_of_audio_token"),
        }
    return {"section_types": types, "gemma4": gemma4, "sampler": sampler_in(meta)}


def sampler_in(meta):
    """The sampler the LlmMetadata declares, or None."""
    sampler = None
    if has(meta, "sampler_params"):
        p = meta.sampler_params
        # The enum's name; a number this proto does not name stays the number,
        # which no check reads as GREEDY.
        kind = p.type
        try:
            kind = p.DESCRIPTOR.fields_by_name["type"].enum_type.values_by_number[p.type].name
        except (AttributeError, KeyError, TypeError):
            pass
        sampler = {
            "type": kind,
            "k": int(p.k),
            "p": float(p.p),
            "temperature": float(p.temperature),
        }
    return sampler


TYPE_NOTE = {}
CONFIG = {}
STOPS = {}
SAMPLER = {}
def stop_strings(meta):
    """The stop tokens `meta` names by their text."""
    return [s.token_str for s in meta.stop_tokens if s.HasField("token_str")]
def with_stops(meta, missing):
    """`meta` with a stop token added by its text for each of `missing`."""
    out = copy.deepcopy(meta)
    for text in missing:
        out.stop_tokens.add(token_str=text)
    return out
def report(declared=None, written=False, reason=None, broken=None, model_type=None):
    """This script's whole result. The exit status says only whether the script
    itself ran; every outcome the parent tells apart is in here. `type_note` says
    why a model type asked for was not written, where it was not; `call_config`
    whether the file at `artifact` carries the config asked for, and
    `call_config_note` why not, where it was asked for."""
    return {
        "declared": declared,
        "written": written,
        "reason": reason,
        "broken": broken,
        "model_type": model_type,
        "type_note": TYPE_NOTE.get("note"),
        "call_config": CONFIG.get("carried"),
        "call_config_note": CONFIG.get("note"),
        "stop_tokens": STOPS.get("carried"),
        "sampler_left": SAMPLER.get("left"),
    }
CALL_CONFIG_FIELD = 15
def without_config(meta):
    """`meta` with no `tool_call_config`, where this builder's proto has that field at all."""
    out = copy.deepcopy(meta)
    if "tool_call_config" in out.DESCRIPTOR.fields_by_name:
        out.ClearField("tool_call_config")
    return out
def read_varint(data, pos):
    shift = value = 0
    while True:
        if pos >= len(data) or shift > 63:
            raise ValueError("a varint runs past the message")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, pos
def field_payloads(data, number):
    """Every top-level occurrence of length-delimited field `number` in a serialized
    message, as bytes; raises on bytes that are not a message."""
    found, pos = [], 0
    while pos < len(data):
        tag, pos = read_varint(data, pos)
        kind = tag & 7
        if kind == 0:
            _, pos = read_varint(data, pos)
        elif kind == 1:
            pos += 8
        elif kind == 5:
            pos += 4
        elif kind == 2:
            size, pos = read_varint(data, pos)
            if tag >> 3 == number:
                found.append(bytes(data[pos:pos + size]))
            pos += size
        else:
            raise ValueError(f"wire type {kind} is not one this reader takes")
        if pos > len(data):
            raise ValueError("a field runs past the message")
    return found
def length_delimited(number, payload):
    def varint(value):
        out = bytearray()
        while True:
            low = value & 0x7F
            value >>= 7
            out.append(low | (0x80 if value else 0))
            if not value:
                return bytes(out)
    return varint((number << 3) | 2) + varint(len(payload)) + payload
def llm_metadata_bytes(path):
    """The bytes of the bundle's one LlmMetadata section, by its header's offsets, or None."""
    header = litertlm_peek.read_litertlm_header(str(path), io.StringIO())
    listed = header.SectionMetadata()
    found = []
    for index in range(listed.ObjectsLength() if listed else 0):
        section = listed.Objects(index)
        try:
            name = litertlm_core.any_section_data_type_to_string(section.DataType())
        except ValueError:
            continue
        if name == "LlmMetadataProto":
            found.append((section.BeginOffset(), section.EndOffset()))
    if len(found) != 1:
        return None
    begin, end = found[0]
    with open(path, "rb") as handle:
        handle.seek(begin)
        return handle.read(end - begin)
def llm_metadata_in(directory, doc):
    """The LlmMetadata section's file and its message, as `unpack` wrote them, or None."""
    from google.protobuf import text_format
    from litert_lm_builder.runtime.proto import llm_metadata_pb2
    sections = [s for s in doc.get("section", []) if s.get("section_type") == "LlmMetadata"]
    if len(sections) != 1:
        return None
    path = Path(directory) / os.path.basename(sections[0]["data_path"])
    return path, text_format.Parse(path.read_text(encoding="utf-8"), llm_metadata_pb2.LlmMetadata())
def type_case(meta):
    """The `llm_model_type` case `meta` sets, or None."""
    if not meta.HasField("llm_model_type"):
        return None
    return meta.llm_model_type.WhichOneof("model_type")
def retyped(meta, wanted):
    """`meta` typed `wanted` where it is `generic_model` with no field set; else None."""
    if type_case(meta) != "generic_model" or meta.llm_model_type.generic_model.ByteSize():
        return None
    out = copy.deepcopy(meta)
    out.llm_model_type.Clear()
    getattr(out.llm_model_type, wanted).SetInParent()
    return out


def past_the_end(path):
    """Why the bundle is not whole, or None.

    `unpack` reads each section with one `read` of its length, which returns
    short at the end of a file and raises nothing (`litertlm_peek.py`), so a cut
    bundle would unpack, repack into a well-formed shorter one, and read back
    whole. So the header is checked first, with the builder's own reader and
    its own layout (`litertlm_core.py`): a file too short to name where its
    header ends, a header that ends past the file, one the reader refuses (a
    wrong magic number, a cut header), and then each section's end."""
    size = os.path.getsize(path)
    with open(path, "rb") as handle:
        handle.seek(litertlm_core.HEADER_END_LOCATION_BYTE_OFFSET)
        raw = handle.read(8)
    if len(raw) < 8:
        return f"the {size:,}-byte file is cut short inside its header"
    header_end = struct.unpack("<Q", raw)[0]
    if header_end > size:
        return f"its header ends at byte {header_end:,}, past the end of the {size:,}-byte file"
    try:
        header = litertlm_peek.read_litertlm_header(path, io.StringIO())
    except OSError:
        raise
    except Exception as exc:  # the builder's own reader refuses it
        return f"its header cannot be read ({type(exc).__name__}: {exc})"
    sections = header.SectionMetadata()
    count = sections.ObjectsLength() if sections else 0
    for index in range(count):
        end = sections.Objects(index).EndOffset()
        if end > size:
            return (
                f"section {index} of {count} ends at byte {end:,}, past the end of the "
                f"{size:,}-byte file"
            )
    return None


def main(spec):
    artifact, work = spec["artifact"], Path(spec["work"])
    key, value = spec["key"], spec["value"]
    entry = {"key": key, "value_type": "String", "value": value}

    cut = past_the_end(artifact)
    if cut is not None:
        return report(reason=cut, broken=cut)

    before_dir = work / "before"
    lb.unpack(artifact, str(before_dir))
    before = load(before_dir / "model.toml")
    template_out = spec.get("template_out")
    graphs = bool(spec.get("vision_graphs"))
    kv = bool(spec.get("kv_cache"))
    if template_out:
        template = chat_template_in(before_dir, before, graphs, kv)
        Path(template_out).write_text(json.dumps(template), encoding="utf-8")
    # The model type, where one is asked for, read before anything can fail:
    # every report then says what the file left at `artifact` is typed.
    wanted_type = spec.get("model_type")
    wanted_stops = list(spec.get("stop_tokens") or [])
    found = (
        llm_metadata_in(before_dir, before)
        if wanted_type or spec.get("call_config") or wanted_stops or spec.get("drop_sampler")
        else None
    )
    case = type_case(found[1]) if found is not None else None
    typed = None
    if wanted_type and found is not None and case != wanted_type:
        typed = retyped(found[1], wanted_type)
    if wanted_type and case != wanted_type and typed is None:
        TYPE_NOTE["note"] = (
            "the bundle has no single LlmMetadata section" if found is None
            else "its LlmMetadata sets no llm_model_type" if case is None
            else "its generic_model carries fields, which are not litetune's to drop"
            if case == "generic_model"
            else f"it is typed {case}, which is not litetune's to replace"
        )
    elif typed is not None:
        TYPE_NOTE["note"] = "not written: the rebuild did not finish"
    # Stop tokens the bundle has to carry by their text, where they are asked for: each
    # missing one added, in the same edit as the type (`typed` is the LlmMetadata written).
    edited_from = typed if typed is not None else (found[1] if found is not None else None)
    missing_stops = (
        [t for t in wanted_stops if t not in stop_strings(edited_from)]
        if edited_from is not None
        else []
    )
    if missing_stops:
        typed = with_stops(edited_from, missing_stops)
    STOPS["carried"] = stop_strings(edited_from) if edited_from is not None else None
    # The exporter's sampler, where it is to go: cleared in the same edit, and reported as
    # left until the rebuild without it is in place.
    sampler = sampler_in(found[1]) if spec.get("drop_sampler") and found is not None else None
    if sampler is not None:
        SAMPLER["left"] = sampler
        typed = copy.deepcopy(typed if typed is not None else found[1])
        typed.ClearField("sampler_params")
    # The tool_call_config, where one is asked for, read off the bundle's own bytes:
    # this builder's text unpack would not show it.
    wanted_config = bytes.fromhex(spec["call_config"]) if spec.get("call_config") else None
    # Whether the rebuild can carry the config: written where the bundle has none, and
    # written again where it has this one, since a rebuild through `unpack` drops it.
    config_writable = False
    if wanted_config is not None:
        raw = llm_metadata_bytes(artifact)
        carried = field_payloads(raw, CALL_CONFIG_FIELD) if raw is not None else None
        CONFIG["carried"] = carried == [wanted_config]
        if raw is None:
            CONFIG["note"] = "the bundle has no single LlmMetadata section"
        elif found is None:
            CONFIG["note"] = "its LlmMetadata section could not be read as unpack wrote it"
        elif carried and carried != [wanted_config]:
            CONFIG["note"] = (
                "it carries another tool_call_config, which is not litetune's to replace"
            )
        else:
            config_writable = True
    targets = prefill_sections(before)
    if len(targets) != 1:
        return report(
            reason=f"found {len(targets)} prefill_decode sections where exactly one was expected",
            model_type=case,
        )
    existing = declared_in(targets[0], key)
    # `backend_constraint` by section type, for a bundle that takes pictures:
    # each section of that type that does not already say it.
    wanted = spec.get("constraints") or {}
    constrain = [
        s
        for s in before.get("section", [])
        if section_type_of(s) in wanted
        and s.get("backend_constraint") != wanted[section_type_of(s)]
    ]
    config_missing = config_writable and not CONFIG["carried"]
    if existing is not None and not constrain and typed is None and not config_missing:
        shown = existing or "(empty)"
        reason = f"the bundle already declares {key} = {shown}; left as written"
        return report(declared=existing, reason=reason, model_type=case)
    if wanted_config is not None and not config_writable:
        # A rebuild through `unpack` would drop the config it carries, or could not
        # be held to the bytes: left as the exporter wrote it.
        return report(
            reason=f"the bundle's tool_call_config cannot be carried through a rebuild: "
            f"{CONFIG.get('note')}",
            model_type=case,
        )
    write_config = config_writable
    if write_config:
        CONFIG["note"] = "not written: the rebuild did not finish"

    # Patch the structure, not the text.
    patched = copy.deepcopy(before)
    sec = prefill_sections(patched)[0]
    if existing is None:
        sec["additional_metadata"] = list(sec.get("additional_metadata") or []) + [entry]
    for s in patched["section"]:
        if section_type_of(s) in wanted:
            s["backend_constraint"] = wanted[section_type_of(s)]
    for s in patched["section"]:
        s["data_path"] = str(before_dir / os.path.basename(s["data_path"]))
    packed = patched
    blob = None
    if write_config:
        # The LlmMetadata as bytes, the config appended, and the section pointed at
        # them; `patched` keeps the path `unpack` gave it, which is what the rebuild's
        # own unpack is compared with.
        base = without_config(typed if typed is not None else found[1])
        blob = base.SerializeToString() + length_delimited(CALL_CONFIG_FIELD, wanted_config)
        binary = work / "llm_metadata_with_call_config.pb"
        binary.write_bytes(blob)
        packed = copy.deepcopy(patched)
        for s in packed["section"]:
            if s.get("section_type") == "LlmMetadata":
                s["data_path"] = str(binary)
    elif typed is not None:
        from google.protobuf import text_format
        found[0].write_text(text_format.MessageToString(typed), encoding="utf-8")
    patched_toml = work / "patched.toml"
    write_toml(packed, patched_toml)
    rebuilt = work / Path(artifact).name
    pack(patched_toml, rebuilt)

    # Verify by round-tripping through the same unpack: the parsed document
    # must be the original plus exactly the one entry -- which is what
    # `patched` already is, so it is the expectation.
    after_dir = work / "after"
    lb.unpack(str(rebuilt), str(after_dir))
    after = load(after_dir / "model.toml")
    if comparable(after) != comparable(patched):
        return report(reason="the rebuild changed the bundle beyond the one key", model_type=case)
    read_back = declared_in(prefill_sections(after)[0], key)
    expected = existing if existing is not None else value
    if read_back != expected:
        return report(
            reason=f"the rebuild wrote {key} = {read_back!r}; {expected!r} was asked",
            model_type=case,
        )
    # Where a type or a config was asked for, the LlmMetadata field for field: the
    # original, or the original typed `wanted_type` and nothing else changed. A
    # config is not among the fields this builder's unpack reads: it is held to the
    # section's bytes below.
    asked = wanted_type or wanted_config is not None or wanted_stops or sampler is not None
    rebuilt_meta = llm_metadata_in(after_dir, after) if asked else None
    if asked:
        expected_meta = typed if typed is not None else (found[1] if found is not None else None)
        # A builder whose proto has the config's field (0.20.1's and 0.21.0's) reads it back
        # here too; the bytes below are what holds it.
        if blob is not None and rebuilt_meta is not None:
            expected_meta = without_config(expected_meta)
            rebuilt_meta = (rebuilt_meta[0], without_config(rebuilt_meta[1]))
        if (rebuilt_meta[1] if rebuilt_meta is not None else None) != expected_meta:
            return report(
                reason="the rebuild changed the bundle's LlmMetadata beyond its model type, "
                "stop tokens and sampler",
                model_type=case,
            )
    if blob is not None:
        # The bytes themselves: the field is where this builder cannot look.
        if llm_metadata_bytes(rebuilt) != blob:
            return report(
                reason="the rebuild's LlmMetadata section is not the bytes written with the "
                "tool_call_config",
                model_type=case,
            )
    rebuilt_reading = chat_template_in(after_dir, after, graphs, kv) if template_out else None
    dropped = sampler is not None
    if template_out and readable(rebuilt_reading, dropped) != readable(template, dropped):
        return report(reason="the rebuild changed the bundle's chat template", model_type=case)
    os.replace(rebuilt, artifact)
    SAMPLER.clear()
    if typed is not None:
        TYPE_NOTE.pop("note", None)
    if wanted_stops and rebuilt_meta is not None:
        STOPS["carried"] = stop_strings(rebuilt_meta[1])
    if blob is not None:
        # The file left at `artifact` is the rebuild whose bytes were read above.
        CONFIG["carried"] = True
        CONFIG.pop("note", None)
    if template_out:
        # What the file left at `artifact` carries now, its constraints included.
        Path(template_out).write_text(json.dumps(rebuilt_reading), encoding="utf-8")
    return report(
        declared=read_back,
        written=True,
        model_type=type_case(rebuilt_meta[1]) if rebuilt_meta is not None else None,
    )


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(sys.argv[2]).write_text(json.dumps(main(spec)))
'''


def set_gpu_activation(
    artifact: Path, env: envs.StageEnv, *, timeout: int = REPACK_TIMEOUT_S
) -> tuple[str | None, str | None]:
    """Write `prefer_activation_type` into the bundle's prefill/decode section.

    Returns (what the bundle now declares, what happened). The first is None
    when the artifact is left as the toolchain wrote it with no declaration --
    a working CPU bundle and a broken GPU one -- so the caller records the
    reason rather than failing the export. It is the bundle's *own* value as
    the builder reads it back, never the requested one: a bundle that already
    declared something is left alone and reported as carrying that, because
    `--flag=--experimental_use_mixed_precision` produces `fp32_fp16` and an
    explicit `fp16` reproduces the fault, and labelling either as `fp32` would
    be the false pass this key exists to end.

    The work is done by `_REPACK_SCRIPT` inside the export environment: the
    builder's own `unpack`, a real TOML parse, one entry appended to the
    section's `additional_metadata`, the builder's own `pack`, and a second
    `unpack` whose parsed document must equal the first plus that one entry
    (the system `uuid` and `creation_timestamp` the builder regenerates are
    excluded). Section bytes are not compared; on the one bundle measured the
    size was unchanged (455,759,152 bytes) because section offsets are
    16 KiB-aligned. The original is replaced only after that comparison.

    The exporter offers no flag for this value, and the one flag it does offer
    (`--experimental_use_mixed_precision`) changes the graph as well.
    """
    repack = repack_bundle(artifact, env, timeout=timeout)
    return repack.declared, repack.note


@dataclass(frozen=True)
class BundleTemplate:
    """A bundle's LlmMetadata `jinja_prompt_template`, as the builder's `unpack` reads it.

    `text` is None when the bundle carries none, and `sections` is how many
    LlmMetadata sections it has; `empty` when the file has no bytes at all.
    `unread` is set when no reading was made, which says nothing about the bundle.
    """

    text: str | None = None
    sections: int = 1
    unread: str | None = None
    empty: bool = False
    # The section's `start_token`: its `token_str`, its ids, or None for none.
    start_token: str | list[int] | None = None
    # The section's `max_num_tokens`, or None where it is not set.
    max_num_tokens: int | None = None
    # What the bundle carries for pictures, as `_REPACK_SCRIPT`'s `vision_in`
    # read it: section types, Gemma 4's media fields, the sampler. `None` when
    # the reading did not say.
    vision: dict[str, Any] | None = None
    # What it carries for audio, as `_REPACK_SCRIPT`'s `audio_in` read it:
    # section types, Gemma 4's audio markers, the sampler.
    audio: dict[str, Any] | None = None
    # The prefill_decode graph's KV cache inputs' shapes, by signature and input name, as
    # `_REPACK_SCRIPT`'s `kv_caches` read them where they were asked for; `None` otherwise.
    kv_cache: dict[str, dict[str, list[int]]] | None = None
    # Why they were asked for and not read, as the script said it.
    kv_cache_unread: str | None = None


@dataclass(frozen=True)
class Repack:
    """What `repack_bundle` did: the GPU key, and what it found on the way."""

    declared: str | None
    note: str | None
    # The bundle's chat template, when it was asked for.
    template: BundleTemplate | None = None
    # Why the bundle is unsound, found before anything was unpacked: it is not
    # handed on, whatever its family.
    broken: str | None = None
    # The `llm_model_type` case the file left at `artifact` carries, as the
    # repack's unpack read it; `None` where no reading was made.
    model_type: str | None = None
    # Why a model type asked for was not written, as the script said it.
    type_note: str | None = None
    # Whether the file left at `artifact` carries the tool_call_config asked for,
    # read off its LlmMetadata section's bytes; `None` where none was asked for or
    # no reading was made.
    call_config: bool | None = None
    # Why a config asked for is not carried, as the script said it.
    call_config_note: str | None = None
    # The stop tokens the file left at `artifact` names by their text, where some were
    # asked for and its LlmMetadata was read; `None` otherwise.
    stop_tokens: tuple[str, ...] | None = None
    # The sampler the file left at `artifact` still declares, where it was to be taken out.
    sampler_left: dict[str, Any] | None = None


def repack_bundle(
    artifact: Path,
    env: envs.StageEnv,
    *,
    timeout: int = REPACK_TIMEOUT_S,
    read_template: bool = False,
    constraints: Mapping[str, str] | None = None,
    model_type: str | None = None,
    call_config: bytes | None = None,
    stop_tokens: Sequence[str] = (),
    drop_sampler: bool = False,
    vision_graphs: bool = False,
    kv_cache: bool = False,
) -> Repack:
    """`set_gpu_activation`, and with `read_template` the bundle's chat template too.

    One unpack serves both. `_REPACK_SCRIPT` writes the template out as soon as
    its first unpack has it, before anything that can fail after, and refuses a
    rebuild that would change it -- so the reading describes the file left at
    `artifact` whether or not the key was written, and survives a repack that
    failed. `template` is None when it was not asked for. A bundle whose
    header places a section past the end of the file is `broken`, and is
    neither unpacked nor read. With `model_type` (`ModelRules.bundle_model_type`)
    a bundle the exporter typed `generic_model` is typed that case in the same
    rebuild; `Repack.model_type` is what the file carries afterwards. With
    `call_config` (a serialized `ToolCallConfig`, `ModelRules.bundle_call_config`)
    a bundle carrying none gets it as its LlmMetadata's `tool_call_config` in the
    same rebuild; `Repack.call_config` says whether the file carries it afterwards.
    With `vision_graphs` the template's reading carries the vision sections' graph
    shapes and the `lfm2` image fields (`_vision_carried`); with `kv_cache`, the
    prefill_decode graph's KV cache inputs (`_cache_carried`).
    """
    # Absolute before anything is derived from it: the script writes `data_path`s
    # into a TOML, and the builder resolves a relative one against the TOML's own
    # directory -- a doubled path.
    # `absolute`, not `resolve`: a symlink stays the file that is replaced.
    artifact = Path(artifact).absolute()
    if artifact.stat().st_size == 0:
        # Nothing to repack, and the sweep's size comparison downstream is
        # what reports a zero-byte export; this must not turn it into 8 bytes.
        empty = BundleTemplate(sections=0, empty=True) if read_template else None
        return Repack(None, "the artifact is empty; nothing to repack", empty)
    work: Path | None = None
    template_out: Path | None = None
    try:
        try:
            # A fresh private directory, never a deterministic name: a stale or
            # planted `.foo-repack` symlink would otherwise have its *target*
            # emptied by cleanup, and two runs on one output dir would delete
            # each other's unpack mid-flight. Same filesystem as the artifact so
            # the script's final `os.replace` is one rename.
            work = Path(tempfile.mkdtemp(prefix=f".{artifact.stem}-repack-", dir=artifact.parent))
            template_out = work / "template.json" if read_template else None
            ran = _run_repack(
                artifact,
                env,
                work,
                timeout,
                template_out,
                constraints,
                model_type,
                call_config,
                stop_tokens,
                drop_sampler,
                vision_graphs,
                kv_cache,
            )
        except subprocess.TimeoutExpired:
            ran = Repack(
                None, f"the repack did not finish within {timeout}s; the original was kept"
            )
        except Exception as exc:  # noqa: BLE001 - a broken repack must not unmake a good export
            # Whatever went wrong here, the toolchain's artifact is intact and is a
            # working CPU bundle. Escaping would let `guard` record the whole
            # recipe as "could not check", which is a smaller truth than the one
            # available: exported, without the GPU key, and here is why. The frame is kept in
            # the log; the note is what the user reads.
            logger.exception("GPU activation repack of %s failed", artifact)
            ran = Repack(None, f"{type(exc).__name__}: {exc}; the original was kept")
        template = _bundle_template(template_out, ran.note) if read_template else None
        return replace(ran, template=template)
    finally:
        if work is not None:
            # A scratch dir the size of two bundles; a leak has to be said,
            # not hidden behind ignore_errors.
            leaked: list[str] = []
            shutil.rmtree(work, onerror=lambda _fn, path, _exc: leaked.append(str(path)))
            if leaked:
                logger.warning(
                    "%d scratch file(s) left under %s after the repack; delete by hand",
                    len(leaked),
                    work,
                )


def _run_repack(
    artifact: Path,
    env: envs.StageEnv,
    work: Path,
    timeout: int,
    template_out: Path | None,
    constraints: Mapping[str, str] | None = None,
    model_type: str | None = None,
    call_config: bytes | None = None,
    stop_tokens: Sequence[str] = (),
    drop_sampler: bool = False,
    vision_graphs: bool = False,
    kv_cache: bool = False,
) -> Repack:
    """Run `_REPACK_SCRIPT` on `artifact` in `work`: everything `Repack` says but the
    template, which the caller reads off `template_out`."""
    script = work / "repack.py"
    script.write_text(_REPACK_SCRIPT, encoding="utf-8")
    spec = work / "spec.json"
    result = work / "result.json"
    spec.write_text(
        json.dumps(
            {
                "artifact": str(artifact),
                "work": str(work),
                "key": GPU_ACTIVATION_KEY,
                "value": GPU_ACTIVATION,
                "template_out": str(template_out) if template_out is not None else None,
                "constraints": dict(constraints or {}),
                "model_type": model_type,
                "call_config": call_config.hex() if call_config is not None else None,
                "stop_tokens": list(stop_tokens),
                "drop_sampler": drop_sampler,
                # Only where asked, so that every other spec is what it was.
                **({"vision_graphs": True} if vision_graphs else {}),
                **({"kv_cache": True} if kv_cache else {}),
            }
        ),
        encoding="utf-8",
    )
    proc = env.run(["python", str(script), str(spec), str(result)], timeout=timeout)
    if proc.returncode != 0 or not result.is_file():
        # The script does not catch its own errors, so a builder failure
        # arrives as a traceback. The last line is the reason; the rest
        # goes to the log where a frame is worth having.
        stderr = proc.stderr or ""
        last = next((ln for ln in reversed(stderr.splitlines()) if ln.strip()), "no stderr")
        logger.warning("GPU activation repack of %s failed:\n%s", artifact, _tail(stderr, 2000))
        note = f"the repack script exited {proc.returncode}: {last}; the original was kept"
        return Repack(None, note)
    report = json.loads(result.read_text(encoding="utf-8"))
    declared = report.get("declared")
    reason = report.get("reason")
    broken = str(report["broken"]) if report.get("broken") else None
    typed = str(report["model_type"]) if report.get("model_type") else None
    type_note = str(report["type_note"]) if report.get("type_note") else None
    carried = bool(report.get("call_config")) if call_config is not None else None
    config_note = str(report["call_config_note"]) if report.get("call_config_note") else None
    stops = report.get("stop_tokens")
    carried_stops = (
        tuple(str(t) for t in stops) if stop_tokens and isinstance(stops, list) else None
    )
    left = report.get("sampler_left")
    sampler_left = left if isinstance(left, dict) else None
    if declared is None:
        return Repack(
            None,
            f"{reason}; the original was kept",
            broken=broken,
            model_type=typed,
            type_note=type_note,
            call_config=carried,
            call_config_note=config_note,
            stop_tokens=carried_stops,
            sampler_left=sampler_left,
        )
    if report.get("written") and reason is not None:
        # The script's contract: a replaced file has no reason to give.
        return Repack(
            None,
            f"the repack reported both a rebuild and a reason ({reason}); refused",
            broken=broken,
            type_note=type_note,
            call_config=False if call_config is not None else None,
            call_config_note=config_note,
        )
    return Repack(
        str(declared),
        reason,
        broken=broken,
        model_type=typed,
        type_note=type_note,
        call_config=carried,
        call_config_note=config_note,
        stop_tokens=carried_stops,
        sampler_left=sampler_left,
    )


def _bundle_template(path: Path | None, note: str | None) -> BundleTemplate:
    """What `_REPACK_SCRIPT` wrote to `template_out`, or why there is nothing."""
    if path is None or not path.is_file():
        return BundleTemplate(unread=f"the repack script took no reading: {note or 'no reason'}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return BundleTemplate(unread=f"the repack script's reading could not be read: {exc}")
    sections = data.get("sections") if isinstance(data, dict) else None
    text = data.get("template") if isinstance(data, dict) else None
    if not isinstance(sections, int) or not (text is None or isinstance(text, str)):
        return BundleTemplate(unread=f"the repack script's reading is not one this reads: {data!r}")
    start = data.get("start_token")
    if not (start is None or isinstance(start, str) or isinstance(start, list)):
        return BundleTemplate(unread=f"the repack script's reading is not one this reads: {data!r}")
    most = data.get("max_num_tokens")
    if not (most is None or (isinstance(most, int) and not isinstance(most, bool))):
        return BundleTemplate(unread=f"the repack script's reading is not one this reads: {data!r}")
    vision = data.get("vision")
    audio = data.get("audio")
    kv = data.get("kv_cache")
    kv_unread = data.get("kv_cache_unread")
    return BundleTemplate(
        text=text if data.get("present") else None,
        sections=sections,
        start_token=start,
        max_num_tokens=most,
        vision=vision if isinstance(vision, dict) else None,
        audio=audio if isinstance(audio, dict) else None,
        kv_cache=kv if isinstance(kv, dict) else None,
        kv_cache_unread=str(kv_unread) if kv_unread is not None else None,
    )


def _sampler_said(repack: Repack) -> str:
    """What a bundle whose sampler was to be taken out says of it: nothing when it has none.

    Read off the file left at the artifact's place, which the repack script reads before
    anything in it can fail, so a repack that died is covered too.
    """
    sampler = repack.sampler_left
    if sampler is None:
        read = repack.template
        if read is not None and read.empty:
            return ""
        if read is None or read.unread is not None or read.vision is None:
            return "; whether the bundle declares a sampler was not read"
        sampler = read.vision.get("sampler")
    return "; " + llm_images.sampler_note(sampler) if sampler else ""


def as_exporter_writes(template: str) -> str:
    """`template` as litert-torch 0.11.1 writes it into a bundle's metadata.

    Its `build_llm_metadata` (`generative/export_hf/core/litert_lm_builder.py`) takes the
    `{% generation %}` tags out and turns `.get("key")` into `["key"]`, whatever template it
    is handed.
    """
    template = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", template)
    return re.sub(r"\.get\(\s*(['\"][^'\"]+['\"])\s*\)", r"[\1]", template)


def _template_carried(
    name: str, artifact: Path, composed: ComposedTemplate, carried: BundleTemplate | None
) -> Check | None:
    """Refuse a bundle whose template is not the composed file's text, as the exporter writes it.

    None when it is. `as_exporter_writes` is the one difference let through: LiteRT-LM's
    MiniJinja does not take `.get()` on a message, so a template that reaches one in a single
    turn is refused before the export, and what is left here is one no checked turn reaches.
    Handing the exporter the file does not settle what the bundle carries:
    `--experimental_transpile_chat_template_for_minijinja` rewrites the template, and a
    metadata override takes the place of the metadata it builds
    (`generative/export_hf/core/litert_lm_builder.py`, litert-torch 0.11.1). Nothing before
    this reads what it embedded.
    """
    observed: dict[str, Any] = {
        "artifact": str(artifact),
        "composed": str(composed.path),
        "composed_sha256": composed.composed_sha256,
    }
    if carried is None or carried.unread is not None:
        why = carried.unread if carried is not None else "it was not read"
        return Check.unchecked(
            name,
            f"{artifact.name}: the chat template it carries could not be read back ({why}), so "
            f"nothing shows it is {composed.path.name}",
            observed=observed,
        )
    if carried.empty:
        return Check.failed(
            name,
            f"{artifact.name} is empty (0 bytes), so it carries no template; it was handed "
            f"{composed.path.name}",
            observed=observed | {"artifact_bytes": 0},
        )
    if carried.sections != 1:
        return Check.failed(
            name,
            f"{artifact.name} has {carried.sections} LlmMetadata sections where one was expected, "
            f"so it does not carry {composed.path.name} as its template",
            observed=observed | {"llm_metadata_sections": carried.sections},
        )
    if carried.text is None:
        return Check.failed(
            name,
            f"{artifact.name} carries no jinja_prompt_template, where it was handed "
            f"{composed.path.name} (sha256 {composed.composed_sha256[:12]})",
            observed=observed | {"bundle_template_sha256": None},
        )
    carried_sha256 = hashlib.sha256(carried.text.encode("utf-8")).hexdigest()
    if carried.text not in (composed.text, as_exporter_writes(composed.text)):
        return Check.failed(
            name,
            f"{artifact.name} carries a jinja_prompt_template with sha256 {carried_sha256[:12]}, "
            f"not {composed.path.name}'s {composed.composed_sha256[:12]} that it was handed",
            observed=observed | {"bundle_template_sha256": carried_sha256},
        )
    # The runtime renders the template with an empty `bos_token` and prepends the
    # start token: the single turns were checked with the one predicted in front.
    if carried.start_token != composed.start_token:
        return Check.failed(
            name,
            f"{artifact.name} carries the start token {carried.start_token!r}, where its single "
            f"turns were checked with {composed.start_token!r} in front of the runtime's "
            "rendering: the runtime's prompt would not begin as training's did",
            observed=observed
            | {"start_token": carried.start_token, "start_token_checked": composed.start_token},
        )
    return None


# The exporter's cache length (`models.SMOLVLM2_CACHE_LENGTH` for SmolVLM2's rule).
CACHE_LENGTH_FLAG: Final = "--cache_length"
# Every flag of litert-torch 0.11.1's that decides a bundle's cache, which a caller may not set
# for a family whose checkpoint takes video. `--cache_lengths`, where set, is what the graphs
# are built for, one KV cache per length, whatever `--cache_length` says
# (`exportable_module_config.py:484-490`, `export_lib.py:1091-1093`); the metadata's
# `max_num_tokens` is the override where it is not 0, and `--cache_length` where it is
# (`litert_lm_builder.py:427` and `:546-550`).
CACHE_FLAGS: Final = (
    CACHE_LENGTH_FLAG,
    "--cache_lengths",
    "--llm_metadata_max_num_tokens_override",
)


def _cache_carried(
    name: str, artifact: Path, carried: BundleTemplate | None, spec: llm_video.VideoSpec
) -> Check | None:
    """Refuse a bundle of a family whose checkpoint takes video (`spec`) whose LlmMetadata
    `max_num_tokens`, or whose prefill_decode graph's KV cache in any signature, is not the
    spec's `cache_length`; None when both are.

    Every bundle of the family, text-only too: an application can send a bundle any input its
    checkpoint takes, and a session the runtime holds to fewer tokens than a video of the
    checkpoint's own recipe needs cannot be given one. The exporter writes the metadata from
    `--cache_length` (`--llm_metadata_max_num_tokens_override=0`, `EXPORTER_SETTINGS`) but
    builds the graphs for `--cache_lengths` where that is set (`CACHE_FLAGS`), so the two are
    read apart: a metadata of 8192 over graphs of 4096 is a bundle this refuses too. A KV
    cache input holds the length at its sequence axis, 2 for a key and 3 for a value in
    litert-torch 0.11.1's layout (`core/cache.py`, `k_ts_idx` and `v_ts_idx`), so a shape
    holds it where either of its last two dimensions is the length.
    """
    observed: dict[str, Any] = {"artifact": str(artifact), "cache_length": spec.cache_length}
    if carried is None or carried.unread is not None:
        why = carried.unread if carried is not None else "it was not read"
        return Check.unchecked(
            name,
            f"{artifact.name}: its LlmMetadata's max_num_tokens could not be read back ({why}), "
            f"so nothing shows it holds the {spec.cache_length} tokens a video of "
            f"{spec.model}'s recipe {spec.recipe} needs",
            observed=observed,
        )
    if carried.max_num_tokens != spec.cache_length:
        return Check.failed(
            name,
            f"{artifact.name} holds a session to max_num_tokens {carried.max_num_tokens}, where "
            f"{spec.model}'s bundles are built for {spec.cache_length}: a video of its recipe "
            f"{spec.recipe} (up to {spec.max_frames} frames) needs that cache, and an "
            "application can send the bundle one",
            observed=observed | {"max_num_tokens": carried.max_num_tokens},
        )
    caches = carried.kv_cache
    if caches is None or carried.kv_cache_unread is not None:
        return Check.unchecked(
            name,
            f"{artifact.name}: its prefill_decode graph's KV cache could not be read back "
            f"({carried.kv_cache_unread or 'it was not read'}), so nothing shows its graphs "
            f"hold the {spec.cache_length} tokens its metadata says",
            observed=observed | {"max_num_tokens": carried.max_num_tokens},
        )
    inputs = [
        (signature, tensor, shape)
        for signature, named in sorted(caches.items())
        if isinstance(named, Mapping)
        for tensor, shape in sorted(named.items())
    ]
    if not inputs:
        return Check.unchecked(
            name,
            f"{artifact.name}: no signature of its prefill_decode graph "
            f"({', '.join(sorted(caches)) or 'none'}) takes a {KV_CACHE_PREFIX}<k|v>_<n> input, "
            f"so nothing shows its graphs hold the {spec.cache_length} tokens its metadata says",
            observed=observed | {"max_num_tokens": carried.max_num_tokens},
        )
    other = [
        (signature, tensor, shape)
        for signature, tensor, shape in inputs
        if not (isinstance(shape, list) and len(shape) == 4 and spec.cache_length in shape[2:])
    ]
    if other:
        said = "; ".join(f"{sig}'s {tensor} is {shape}" for sig, tensor, shape in other[:3])
        more = f", and {len(other) - 3} more" if len(other) > 3 else ""
        return Check.failed(
            name,
            f"{artifact.name}'s graphs hold a KV cache of other than {spec.cache_length} tokens "
            f"({said}{more}) where its metadata says {spec.cache_length}: a video of "
            f"{spec.model}'s recipe {spec.recipe} (up to {spec.max_frames} frames) needs that "
            "cache, and an application can send the bundle one",
            observed=observed
            | {
                "max_num_tokens": carried.max_num_tokens,
                "kv_cache_other": [[sig, tensor, shape] for sig, tensor, shape in other],
            },
        )
    return None


# litert-torch 0.11.1's prefix for a graph's KV cache inputs (`_REPACK_SCRIPT`'s
# `KV_CACHE_PREFIX`).
KV_CACHE_PREFIX: Final = "kv_cache_"


def _graph_rows(graphs: Any) -> dict[str, Any]:
    """The rows the vision encoder gives and the adapter takes and gives, read off the
    graphs' shapes (`vision_graphs` in `_REPACK_SCRIPT`): each the second-to-last
    dimension of the section's one output or input; `None` where it is not one tensor of
    three dimensions."""

    def rows(kind: str, side: str) -> int | None:
        graph = graphs.get(kind) if isinstance(graphs, Mapping) else None
        tensors = graph.get(side) if isinstance(graph, Mapping) else None
        if not isinstance(tensors, Mapping) or len(tensors) != 1:
            return None
        shape = next(iter(tensors.values()))
        if not isinstance(shape, list) or len(shape) != 3:
            return None
        return int(shape[1])

    return {
        "encoder_output_rows": rows("vision_encoder", "outputs"),
        "adapter_input_rows": rows("vision_adapter", "inputs"),
        "adapter_output_rows": rows("vision_adapter", "outputs"),
    }


def _image_fields_problem(spec: llm_images.PictureSpec, carried: Mapping[str, Any]) -> str | None:
    """Which of the spec's `bundle_image_fields` the bundle's metadata sets otherwise, or None."""
    for field_name, wanted in spec.bundle_image_fields.items():
        found = carried.get(field_name)
        if isinstance(wanted, list | tuple):
            same = (
                isinstance(found, list)
                and len(found) == len(wanted)
                and all(
                    math.isclose(a, b, rel_tol=1e-6) for a, b in zip(found, wanted, strict=False)
                )
            )
        elif isinstance(wanted, float):
            same = isinstance(found, int | float) and math.isclose(found, wanted, rel_tol=1e-6)
        else:
            same = found == wanted
        if not same:
            return (
                f"sets {spec.bundle_model_type} {field_name} {found!r}, where {spec.model}'s "
                f"pictures are trained as {wanted!r} gives them"
            )
    return None


def _encoder_rows_problem(
    spec: llm_images.PictureSpec, graphs: Mapping[str, Any] | None
) -> str | None:
    """Why the vision graphs do not hand the adapter every row of a picture, or None."""
    shown = dict(graphs or {})
    if None in shown.values() or not shown:
        return (
            f"has vision graphs whose rows could not be read ({shown}), so nothing shows its "
            f"encoder gives the {spec.encoder_rows} rows the adapter takes"
        )
    if (
        shown["encoder_output_rows"] != shown["adapter_output_rows"]
        or shown["adapter_input_rows"] != shown["encoder_output_rows"]
    ):
        return (
            f"has a vision encoder that gives {shown['encoder_output_rows']} rows and an adapter "
            f"that takes {shown['adapter_input_rows']} and gives {shown['adapter_output_rows']}: "
            "LiteRT-LM v0.21.0 copies only as many of the encoder's rows as the adapter gives "
            "tokens into it (google-ai-edge/LiteRT-LM#3246), so the adapter would see part of "
            "the picture"
        )
    if shown["encoder_output_rows"] != spec.encoder_rows:
        return (
            f"has a vision encoder that gives {shown['encoder_output_rows']} rows, where the "
            f"pictures were trained at {spec.encoder_rows} soft tokens"
        )
    return None


def _kept_template(model: str) -> str | None:
    """The bundle template `tune` kept beside a picture checkpoint, or None where none can be
    read (`run_export` refused such a checkpoint before the sweep)."""
    try:
        return llm_images.template_file(model).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        logger.warning("could not read the kept bundle template of %s", model)
        return None


def _vision_carried(
    name: str,
    artifact: Path,
    record: dict[str, Any],
    carried: BundleTemplate | None,
    spec: llm_images.PictureSpec = llm_images.GEMMA4_E2B,
    trained: str | None = None,
) -> tuple[Check | None, dict[str, Any] | None]:
    """Refuse a bundle that does not take pictures the way its checkpoint was trained on them.

    `(None, facts)` when it does. Read back from the bundle itself: it must
    carry every one of the spec's `vision_sections`, its image markers and its
    `max_num_patches` in its `bundle_model_type` case, and as its template the
    bytes `tune` trained with -- or `trained`, the text of those bytes, as the exporter
    writes it (`as_exporter_writes`, which leaves Gemma 4 E2B's pinned template as it is and
    takes LFM2.5-VL-450M's `{% generation %}` tags out). For a spec that names them, the
    case's other image fields too (`bundle_image_fields`), and a vision encoder that gives
    as many rows as the adapter takes and gives tokens (`encoder_rows`): the shape
    LiteRT-LM v0.21.0 hands the adapter whole (`lfm2_vl_export`). The exporter is
    handed all of these, and nothing before this reads what it wrote.
    """
    observed: dict[str, Any] = {"artifact": str(artifact)}
    # An unread bundle carries no reading of its pictures either.
    if carried is None or carried.vision is None:
        why = carried.unread if carried is not None and carried.unread else "it was not read"
        return (
            Check.unchecked(
                name,
                f"{artifact.name}: what it carries for pictures could not be read back ({why}), "
                "so nothing shows it takes them",
                observed=observed,
            ),
            None,
        )
    vision = carried.vision
    types = list(vision.get("section_types") or [])
    gemma4 = vision.get(spec.bundle_model_type) or {}
    sampler = vision.get("sampler")
    constraints = dict(vision.get("constraints") or {})
    template_sha256 = (
        hashlib.sha256(carried.text.encode("utf-8")).hexdigest() if carried.text else None
    )
    facts = {
        "vision_encoder": "vision_encoder" in types,
        "section_types": types,
        "vision_tokens": record["vision_tokens"],
        "max_num_patches": gemma4.get("max_num_patches"),
        "start_of_image_token": gemma4.get("start_of_image_token"),
        "end_of_image_token": gemma4.get("end_of_image_token"),
        "sampler": sampler,
        "backend_constraints": constraints,
        "template_sha256": template_sha256,
    }
    graphs = _graph_rows(vision.get("graphs")) if spec.encoder_rows is not None else None
    if graphs is not None:
        facts |= {
            **{field: gemma4.get(field) for field in spec.bundle_image_fields},
            **graphs,
        }
    observed |= facts
    missing = [section for section in spec.vision_sections if section not in types]
    problem = None
    invalid_constraint = next(
        (
            (section, value)
            for section, value in sorted(constraints.items())
            if not isinstance(value, str)
            or not (tokens := [part.strip() for part in value.split(",")])
            # litert-lm-builder 0.21.0's complete Backend enum
            # (`litertlm_builder.py`, `Backend`). Keep this
            # explicit so reading a bundle never silently accepts a future
            # value the pinned builder has not defined for this release.
            or any(
                not token or token not in {"cpu", "gpu", "npu", "gpu_artisan"} for token in tokens
            )
        ),
        None,
    )
    if invalid_constraint is not None:
        section, value = invalid_constraint
        problem = (
            f"sets {section} backend_constraint to {value!r}; expected a non-empty, "
            "comma-separated list of lower-case cpu, gpu, npu or gpu_artisan"
        )
    elif missing:
        problem = (
            f"carries no {', '.join(missing)} section, so it cannot take a picture; it has "
            f"{', '.join(types) or 'no sections'}"
        )
    elif spec.bundle_markers and (facts["start_of_image_token"], facts["end_of_image_token"]) != (
        spec.start_of_image,
        spec.end_of_image,
    ):
        problem = (
            f"names {facts['start_of_image_token']!r} and {facts['end_of_image_token']!r} as its "
            f"start and end of image, where the processor puts {spec.start_of_image!r} and "
            f"{spec.end_of_image!r} around a picture"
        )
    elif spec.bundle_markers and facts["max_num_patches"] != spec.max_num_patches:
        problem = (
            f"sets max_num_patches {facts['max_num_patches']!r}, where the pictures were trained "
            f"at {record['vision_tokens']} soft tokens, {spec.max_num_patches} patches"
        )
    elif (field_problem := _image_fields_problem(spec, gemma4)) is not None:
        problem = field_problem
    elif (
        spec.encoder_rows is not None
        and (rows_problem := _encoder_rows_problem(spec, graphs)) is not None
    ):
        problem = rows_problem
    elif template_sha256 != record["template_sha256"] and not (
        trained is not None
        and hashlib.sha256(trained.encode("utf-8")).hexdigest() == record["template_sha256"]
        and carried.text == as_exporter_writes(trained)
    ):
        problem = (
            f"carries a template with sha256 {template_sha256}, not the "
            f"{record['template_sha256']} the pictures were trained with"
        )
    if problem is not None:
        return Check.failed(name, f"{artifact.name} {problem}", observed=observed), None
    return None, facts


def _audio_carried(
    name: str, artifact: Path, record: dict[str, Any], carried: BundleTemplate | None
) -> tuple[Check | None, dict[str, Any] | None]:
    """Refuse a bundle that does not take audio the way its checkpoint was trained on it.

    `(None, facts)` when it does. Read back from the bundle itself: it must
    carry every `llm_audio.AUDIO_SECTIONS`, a Gemma 4 model type, Gemma 4's
    audio markers where it names them, and as its template the bytes `tune`
    trained with.

    The markers are checked only when named. litert-torch's Gemma 4 metadata
    builder writes them from the tokenizer's `boa_token` and `eoa_token` when it
    exports the audio encoder (`model_ext/gemma4/metadata_builder.py` in
    litert-torch 0.11.1), and LiteRT-LM reads them only when
    set (`model_data_processor_factory_common.cc:123-130` at v0.21.0), keeping
    its own `<|audio>` and `<audio|>` otherwise (`gemma4_data_processor_config.h:59-62`),
    which are `llm_audio.START_OF_AUDIO` and `END_OF_AUDIO`. Both are read only
    from a Gemma 4 model type (`model_data_processor_factory_common.cc:108-112`).
    """
    observed: dict[str, Any] = {"artifact": str(artifact)}
    if carried is None or carried.audio is None:
        why = carried.unread if carried is not None and carried.unread else "it was not read"
        return (
            Check.unchecked(
                name,
                f"{artifact.name}: what it carries for audio could not be read back ({why}), "
                "so nothing shows it takes it",
                observed=observed,
            ),
            None,
        )
    audio = carried.audio
    types = list(audio.get("section_types") or [])
    gemma4 = audio.get("gemma4")
    markers = gemma4 if isinstance(gemma4, dict) else {}
    template_sha256 = (
        hashlib.sha256(carried.text.encode("utf-8")).hexdigest() if carried.text else None
    )
    facts = {
        "section_types": types,
        "start_of_audio_token": markers.get("start_of_audio_token"),
        "end_of_audio_token": markers.get("end_of_audio_token"),
        "sampler": audio.get("sampler"),
        "template_sha256": template_sha256,
    }
    observed |= facts
    missing = [section for section in llm_audio.AUDIO_SECTIONS if section not in types]
    named = (facts["start_of_audio_token"], facts["end_of_audio_token"])
    wanted = (llm_audio.START_OF_AUDIO, llm_audio.END_OF_AUDIO)
    problem = None
    if missing:
        problem = (
            f"carries no {', '.join(missing)} section, so it cannot take audio; it has "
            f"{', '.join(types) or 'no sections'}"
        )
    elif not isinstance(gemma4, dict):
        problem = (
            "names no Gemma 4 model type in its LlmMetadata, so LiteRT-LM does not prepare "
            "its audio as Gemma 4's"
        )
    elif any(f is not None and f != w for f, w in zip(named, wanted, strict=True)):
        problem = (
            f"names {named[0]!r} and {named[1]!r} as its start and end of audio, where the "
            f"processor puts {wanted[0]!r} and {wanted[1]!r} around a clip"
        )
    elif template_sha256 != record["template_sha256"]:
        problem = (
            f"carries a template with sha256 {template_sha256}, not the "
            f"{record['template_sha256']} the audio was trained with"
        )
    if problem is not None:
        return Check.failed(name, f"{artifact.name} {problem}", observed=observed), None
    return None, facts


_CONVERSATION_BODY = r'''
"""Render a chat template over the conversations litetune checks, as LiteRT-LM renders.

Reads JSON {template, conversations, contexts} from argv[1]. Writes JSON to
argv[2]:
  {"jinja2": <str>, "unvouched": [<str>, ...],
   "renders": [[{"first", "previous", "next"}, ...one per context], ...one per conversation]}
"first" is the conversation's first message with the generation prompt;
"previous" its history, which ends in an assistant reply, with none; "next" the
history and the user message that follows it, with one. Each context's keys
reach every rendering. A rendering is {"text": ...} or {"error": ...}.
"unvouched" is what in the template `runtime_render`, which follows, does not
render as LiteRT-LM does.
"""
import json
import sys
from pathlib import Path


def main(spec):
    template = spec["template"]
    renders = []
    for case in spec["conversations"]:
        history = case["history"]
        renders.append(
            [
                {
                    "first": runtime_render(template, case["first"], True, **context),
                    "previous": runtime_render(template, history, False, **context),
                    "next": runtime_render(
                        template, history + [case["following"]], True, **context
                    ),
                }
                for context in spec["contexts"]
            ]
        )
    return {"jinja2": jinja2.__version__, "unvouched": unvouched(template), "renders": renders}
'''

_CONVERSATION_SCRIPT = _CONVERSATION_BODY + template_checks.RENDERER_SOURCE + _SCRIPT_ENTRY


def check_conversation(
    template: str, env: envs.StageEnv, timeout: int = CONVERSATION_TIMEOUT_S
) -> ConversationCheck:
    """Whether `template` holds a LiteRT-LM conversation, rendered in `env`.

    `_CONVERSATION_SCRIPT` renders it over `template_checks.CONVERSATIONS` and
    `template_checks.conversation_breaks` reads the result. A script that gives
    no reading is `holds=None`, with the reason, never a verdict either way.
    """
    if template_checks.single_turn_protocol(template):
        return ConversationCheck.not_applicable(template)
    with tempfile.TemporaryDirectory(prefix="litetune-conversation-") as tmp:
        work = Path(tmp)
        script = work / CONVERSATION_SCRIPT_NAME
        script.write_text(_CONVERSATION_SCRIPT, encoding="utf-8")
        spec, result = work / "spec.json", work / "result.json"
        spec.write_text(
            json.dumps({"template": template, **template_checks.conversation_spec()}),
            encoding="utf-8",
        )
        try:
            proc = env.run(["python", str(script), str(spec), str(result)], timeout=timeout)
        except subprocess.TimeoutExpired:
            return ConversationCheck.not_checked(
                f"the script rendering it gave no result after {timeout}s (timeout)", template
            )
        if proc.returncode != 0 or not result.is_file():
            stderr = proc.stderr or ""
            last = next((ln for ln in reversed(stderr.splitlines()) if ln.strip()), "no stderr")
            logger.warning("conversation script failed:\n%s", _tail(stderr, 2000))
            reading = read_returncode(proc.returncode)
            if proc.returncode == 0:
                what = "exited 0 and wrote no result"
            elif reading.conclusive:
                what = reading.describe()
            else:
                what = f"was {reading.describe('the template')}"
            return ConversationCheck.not_checked(
                f"the script rendering it {what}: {last}", template
            )
        try:
            report = json.loads(result.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            return ConversationCheck.not_checked(
                f"the script rendering it wrote a result that is not JSON: {exc}", template
            )
    if not isinstance(report, dict):
        return ConversationCheck.not_checked(f"the script rendering it wrote {report!r}", template)
    try:
        gaps = template_checks.unvouched(report.get("unvouched"))
        breaks, refused = template_checks.conversation_breaks(report.get("renders"))
    except ValueError as exc:
        return ConversationCheck.not_checked(str(exc), template)
    if gaps:
        return ConversationCheck.not_checked(
            f"its chat template uses {', '.join(gaps)}, which litetune's renderer does not render "
            "as LiteRT-LM's MiniJinja does",
            template,
        )
    renderer = (
        f"Jinja2 {report.get('jinja2')} in the {env.name} environment configured as LiteRT-LM's "
        "MiniJinja (`template_checks`), not LiteRT-LM itself"
    )
    return ConversationCheck.of(template, breaks, refused, renderer)


def _no_template_to_render(reading: BundleTemplate | None) -> str | None:
    """Why a bundle's read-back gives no template to render, or None when it gives one."""
    if reading is None:
        return "its chat template was not read back"
    if reading.unread is not None:
        return f"its chat template could not be read back ({reading.unread})"
    if reading.empty:
        return "the bundle is empty"
    if reading.sections != 1:
        return f"it has {reading.sections} LlmMetadata sections where one was expected"
    if reading.text is None:
        return "it carries no jinja_prompt_template, so there is no template of its own to render"
    return None


def _output_problem(request: ExportRequest) -> str | None:
    """Why the output directory, or a recipe's folder in it, cannot be written; None when it
    can. The root and every recipe folder are resolved, since a recipe folder linked into the
    checkpoint would be written through; a recipe folder that is a link is refused wherever it
    points, because what is written there is then not where the report says it is."""
    model_dir = Path(request.model)
    inside = (
        f"is inside the checkpoint {request.model}: what convert writes there changes the "
        "checkpoint it records as the source; pass an --output-dir outside it"
    )
    if model_dir.is_dir() and _inside(request.output_dir, model_dir):
        return f"{request.output_dir} {inside}"
    for recipe in request.recipes:
        folder = request.output_dir / recipe
        if folder.is_symlink():
            return (
                f"{folder} is a link, and convert does not write a recipe's files through "
                "one; remove it or pass another --output-dir"
            )
        if model_dir.is_dir() and _inside(folder, model_dir):
            return f"{folder} {inside}"
    return None


def _inside(path: Path, folder: Path) -> bool:
    """Whether `path` is `folder` or lies under it, links and `..` resolved."""
    try:
        path.resolve().relative_to(folder.resolve())
    except ValueError:
        return False
    return True


def _record_sources(result: ExportResult, request: ExportRequest, events: EventStream) -> None:
    """`source.json` beside each exported `.litertlm`: its sha256 and the checkpoint it was
    converted from (`litertlm_source`), which `verify` reads before it calls a difference
    against a float reference a conversion cost. The checkpoint is digested once, after the
    sweep, so the digest is of the files as they are
    left. A record that could not be written is a limitation, not a failed recipe: the file is
    the same file, and verify then says the relation was not established."""
    exported = [e for e in result.succeeded if e.artifact is not None and e.artifact.is_file()]
    if not exported:
        return
    source = litertlm_source.describe(request.model)
    # The identity convert was given: what `verify` identifies a checkpoint by whose
    # config.json alone cannot say its family (`litertlm_source.recorded_base_model`).
    source["base_model"] = request.base_model
    # For the bundle's contract, which states it of this file whatever `verify` compares it with.
    source[litertlm_source.SPELLING] = models.trained_spelling(request.model)
    if source.get("problem"):
        result.limitations.append(
            f"{request.model}: {source['problem']}. The {litertlm_source.NAME} written beside "
            "each file names the folder without a digest, so verify cannot show that a "
            "reference is the checkpoint it was converted from"
        )
    for export in exported:
        assert export.artifact is not None
        try:
            digest = export.sha256 or _sha256(export.artifact)
            path = litertlm_source.write(export.artifact, digest, source)
        except litertlm_source.NotOurs as exc:
            result.limitations.append(
                f"{litertlm_source.NAME} was not written beside {export.artifact}: {exc}. It was "
                "left as it is; verify does not take it as this file's record and attributes no "
                "conversion cost until it is moved away and convert is run again"
            )
            continue
        except OSError as exc:
            logger.exception("could not write %s beside %s", litertlm_source.NAME, export.artifact)
            result.limitations.append(
                f"{litertlm_source.NAME} could not be written beside {export.artifact} "
                f"({type(exc).__name__}: {exc}); verify will not find what it was converted from"
            )
            continue
        # A note, not an artifact event: the artifacts are the files that ship.
        events.note(f"wrote {path}", recipe=export.recipe)


def _check_conversations(result: ExportResult, request: ExportRequest, events: EventStream) -> None:
    """Fill in each produced bundle's `conversation`, and say which ones answer one message.

    Once per distinct template: the recipes of one sweep normally carry the
    same one. Never a failed or unchecked check -- a bundle that answers one
    message is a working bundle, and `convert` exports it -- but a limitation
    in the report, which `convert` prints, naming the recipes.
    """
    groups: dict[tuple[str, str], list[int]] = {}
    for index, export in enumerate(result.exports):
        if not export.ok or export.artifact is None:
            continue
        reading = export.bundle_template
        why = _no_template_to_render(reading)
        if why is None and reading is not None and reading.text is not None:
            key = ("text", reading.text)
        else:
            key = ("unread", why or "its chat template was not read back")
        groups.setdefault(key, []).append(index)
    for (kind, value), indices in groups.items():
        recipes = [result.exports[i].recipe for i in indices]
        if kind == "unread":
            check = ConversationCheck.not_checked(value)
        else:
            with guard("conversation") as sink:
                check = check_conversation(
                    value, request.env, timeout=min(CONVERSATION_TIMEOUT_S, request.timeout_s)
                )
            if sink:
                logger.error("the conversation check raised: %s", sink[0].detail)
                check = ConversationCheck.not_checked(sink[0].detail, value)
        for index in indices:
            result.exports[index] = replace(result.exports[index], conversation=check)
        if check.holds is False:
            text = template_checks.conversation_limitation(recipes, check)
        elif not check.applicable:
            text = template_checks.not_applicable_limitation(recipes, check.detail)
        elif check.holds is None:
            text = template_checks.unchecked_limitation(recipes, check.detail)
        else:
            continue
        result.limitations.append(text)
        events.note(text, model=request.model, recipes=recipes)


REFUSED_SUFFIX = ".refused"


def _new_aside(artifact: Path) -> Path:
    """A name beside `artifact` ending in `REFUSED_SUFFIX` that nothing holds yet: the plain
    one, else one numbered. litetune keeps no record of the bundles it moved aside, so nothing
    already at such a name -- an earlier refused bundle, a user's file, a link -- is replaced.
    The rename goes through `os.replace` straight after the check; a name taken in between is
    the one window this leaves."""
    for n in range(1000):
        middle = f".{n}" if n else ""
        aside = artifact.with_name(f"{artifact.name}{middle}{REFUSED_SUFFIX}")
        if not os.path.lexists(aside):
            return aside
    raise FileExistsError(f"every name for a refused bundle beside {artifact} is taken")


def _set_aside(check: Check, artifact: Path) -> Check:
    """`check`, with its bundle renamed out of the place a usable one goes.

    A refused bundle left at `<recipe>/model.litertlm` is picked up by anything
    that globs for bundles, or by a person who sees the file and not the exit
    code. Renamed, not deleted: it is what diagnoses the refusal.
    """
    try:
        aside = _new_aside(artifact)
        os.replace(artifact, aside)
    except OSError as exc:
        logger.exception("could not move the refused bundle %s aside", artifact)
        said = (
            f"; it could not be moved aside ({type(exc).__name__}: {exc}) and is still at "
            f"{artifact}"
        )
        moved = None
    else:
        said = f"; the bundle was moved to {aside}"
        moved = str(aside)
    observed = dict(check.observed or {}) | {"refused_bundle": moved}
    return Check(check.name, check.outcome, check.detail + said, observed)


def export_recipe(
    request: ExportRequest,
    recipe: str,
    composed: ComposedTemplate | None = None,
    events: EventStream | None = None,
) -> RecipeExport:
    """Run one export; for a block-32 int4 recipe under `convert`, with GPTQ's weights.

    No int4 file is rounded to nearest in GPTQ's place. GPTQ that does not apply to the
    checkpoint fails the recipe, and says why; so does an export of GPTQ's weights the exporter
    rejects (the readback refused: a weight the rules reached that GPTQ did not put on the
    grid). A GPTQ step that does not finish exports nothing for the recipe: could not check. An
    export that was killed or ran out of memory or disk is could not check too. A bundle whose
    int4 weights are not GPTQ's is failed: that is not a fallback, it is a wrong file.
    """
    if not request.gptq_applies(recipe):
        return _export_recipe(request, recipe, composed)
    if tuned_recipe(recipe):
        return _export_tuned(request, recipe, composed, events)
    weights = request.int4_weights(events)
    if weights.unfinished:
        return RecipeExport(
            recipe=recipe,
            check=Check.unchecked(
                check_name(recipe),
                int4_gptq.unfinished_detail(weights.reason or "no reason given"),
                observed={"recipe": recipe},
            ),
            int4=weights.as_dict(),
        )
    if not weights.gptq:
        return RecipeExport(
            recipe=recipe,
            check=Check.failed(
                check_name(recipe),
                int4_gptq.not_gptq_detail(weights.reason or "no reason given"),
                observed={"recipe": recipe},
            ),
            int4=weights.as_dict(),
        )
    done = _export_recipe(request, recipe, composed, weights)
    if done.int4 is None:
        # An export that never ran to an exit (a timeout, a process that did not start)
        # still says how its weights were made.
        done = replace(done, int4=weights.as_dict())
    if done.returncode is None or done.returncode == 0:
        return done
    if not read_returncode(done.returncode).conclusive:
        # Killed (the out-of-memory killer, a stop from outside; `litetune.exits`): a fact
        # about this run, not the exporter refusing GPTQ's weights, so nothing rounded in its
        # place. `_export_recipe` recorded it as could not check.
        return done
    if int4_gptq.exhausted(done.stderr):
        # Out of memory or disk while exporting GPTQ's weights: the machine's failure, not the
        # exporter refusing them, so nothing rounded in their place either.
        return replace(
            done,
            check=Check.unchecked(
                done.check.name,
                f"the export of GPTQ's weights ran out of memory or disk (exit {done.returncode}); "
                f"nothing was exported for this recipe: {_tail(done.stderr) or 'no stderr'}",
                observed=done.check.observed,
            ),
        )
    # The exporter refused the readback (a weight it changed on the way, an op the rules
    # reached that GPTQ did not put on the grid): failed, not exported again rounded to nearest.
    return replace(
        done,
        check=Check.failed(
            done.check.name,
            int4_gptq.not_gptq_detail(
                f"the export of GPTQ's weights exited {done.returncode}: "
                f"{_tail(done.stderr) or 'no stderr'}"
            ),
            observed=done.check.observed,
        ),
    )


def _export_tuned(
    request: ExportRequest,
    recipe: str,
    composed: ComposedTemplate | None,
    events: EventStream | None,
) -> RecipeExport:
    """`int4-tuned`: GPTQ's weights tuned on the GPU, or nothing. Nothing is rounded or left
    untuned in its place: a file under this name is the tuned one (`int4_tune`)."""
    weights = request.int4_tuned_weights(events)
    tuning = (weights.report or {}).get("tuning")
    if not weights.gptq:
        if weights.unfinished:
            why = weights.reason or "no reason given"
        else:
            why = (
                "GPTQ did not apply to this checkpoint, so there is nothing to tune: "
                f"{weights.reason}"
            )
        return RecipeExport(
            recipe=recipe,
            check=Check.unchecked(
                check_name(recipe),
                int4_tune.tuned_limitation(why),
                observed={"recipe": recipe, "tuning": tuning},
            ),
            int4=weights.as_dict(),
        )
    done = _export_recipe(request, recipe, composed, weights)
    if done.int4 is None:
        done = replace(done, int4=weights.as_dict())
    return done


def _int4_said(weights: int4_gptq.Int4Weights) -> str:
    if weights.gptq:
        report = weights.report or {}
        source = weights.calibration.origin if weights.calibration else None
        generated = report.get("generated")
        if isinstance(generated, dict):
            # The model wrote the rows: in place of no rows, or of a file with too few.
            source = int4_gptq.SELF_GENERATED
            if generated.get("instead_of"):
                source += f", in place of {generated['instead_of']}"
        said = (
            f"int4 weights by GPTQ on {report.get('rows')} calibration rows ({source}), "
            f"{len(report.get('layers_rounded') or [])} layers rounded to nearest"
            + int4_gptq.reused_said(weights)
        )
        if weights.shared_table:
            head = (report.get("head") or {}).get("name")
            said += (
                f"; the output projection {head}, tied to the embedding table, rounded to "
                "nearest with the table, which both read"
            )
        return said
    return f"int4 weights rounded to nearest, GPTQ skipped: {weights.reason}"


# The record of every file `convert litertlm` put into its recipe folders, with its sha256
# (`owned.OwnedRecord`, the record every stage keeps).
CONVERT_MARKER = ".litetune-convert-run"


def _export_recipe(
    request: ExportRequest,
    recipe: str,
    composed: ComposedTemplate | None = None,
    weights: int4_gptq.Int4Weights | None = None,
) -> RecipeExport:
    """Run one export into a staging folder of its own, then put its files in place.

    The exporter writes whatever names it writes; into the recipe folder itself it would
    overwrite, or write through, anything already there under those names. Staged first,
    the files are moved in only where nothing is, or where `CONVERT_MARKER` records the file
    there as this stage's own with those bytes (`_install_recipe`)."""
    request.output_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".litetune-staging-", dir=request.output_dir))
    request._staging[recipe] = staging  # type: ignore[attr-defined]
    try:
        try:
            done = _export_recipe_staged(request, recipe, composed, weights)
        finally:
            request._staging.pop(recipe, None)  # type: ignore[attr-defined]
        return _install_recipe(request, recipe, staging, done)
    finally:
        # This run's own folder; what was not moved in is the run's own too.
        shutil.rmtree(staging, ignore_errors=True)


def _moved(value: Any, renames: Sequence[tuple[str, str]]) -> Any:
    """`value` with every string's staged paths replaced by where they were put."""
    if isinstance(value, str):
        for old, new in renames:
            value = value.replace(old, new)
        return value
    if isinstance(value, dict):
        return {k: _moved(v, renames) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_moved(v, renames) for v in value)
    return value


def _install_recipe(
    request: ExportRequest, recipe: str, staging: Path, done: RecipeExport
) -> RecipeExport:
    """Move what the export staged into the recipe folder, under `CONVERT_MARKER`.

    Each target must be free, or a regular file the record names with its bytes (a convert
    run here before, re-run in place). Anything else there -- a user's file, a link, a folder
    -- refuses the recipe, could-not-check, and is kept; the staged files are discarded. A
    refused bundle (`REFUSED_SUFFIX`) goes to a name nothing holds (`_new_aside`). Each new
    digest is recorded as pending before its file is moved, so a run stopped part way can be
    run again.

    An export that gave no artifact -- it failed, timed out, or wrote no single bundle -- puts
    nothing in place but a refused bundle: whatever else it staged stays in the staging
    folder, which is discarded, so a bundle an earlier run left in the recipe folder keeps its
    bytes and its record."""
    final = request.output_dir / recipe
    staged = sorted(
        p
        for p in staging.rglob("*")
        if p.is_file()
        and not p.is_symlink()
        and (done.artifact is not None or p.name.endswith(REFUSED_SUFFIX))
    )
    renames: list[tuple[str, str]] = []
    places: list[tuple[Path, Path, str]] = []
    foreign: list[str] = []
    try:
        ledger = owned.OwnedRecord.read(request.output_dir, CONVERT_MARKER)
    except owned.RecordRefused as exc:
        ledger = None
        foreign.append(str(exc))
    for path in staged:
        rel = path.relative_to(staging).as_posix()
        aside = rel.endswith(REFUSED_SUFFIX)
        dest = _new_aside(final / rel[: -len(REFUSED_SUFFIX)]) if aside else final / rel
        below = owned.link_below(request.output_dir, dest.parent)
        if below is not None:
            foreign.append(f"{below} (a link, or a file where a folder goes)")
        elif not aside:
            name = f"{recipe}/{rel}"
            if os.path.lexists(dest) and (ledger is None or not ledger.owns(name)):
                what = (
                    "a link"
                    if dest.is_symlink()
                    else "a folder"
                    if dest.is_dir()
                    else "not one convert recorded"
                )
                foreign.append(f"{dest} ({what})")
        places.append((path, dest, dest.relative_to(request.output_dir).as_posix()))
        renames.append((str(path), str(dest)))
    renames.append((str(staging), str(final)))
    if foreign or ledger is None:
        check = Check.unchecked(
            done.check.name,
            f"what the export wrote for {recipe} was not put in place: {', '.join(foreign[:5])}"
            f"; {CONVERT_MARKER} does not record it as convert's own, and it was left as it is. "
            "Move it away, or pass another --output-dir",
            observed={"recipe": recipe, "in_the_way": foreign},
        )
        return replace(_moved_export(done, renames), check=check, artifact=None, sha256=None)
    if places:
        owned.make_owned_dir(request.output_dir, final)
        ledger.expect({name: owned.sha256_of(path) for path, _, name in places})
        for path, dest, _ in places:
            # Again right before the move: no link and no file on the way to it.
            owned.make_owned_dir(request.output_dir, dest.parent)
            owned.check_owned(request.output_dir, dest)
            os.replace(path, dest)
        ledger.settle({name: owned.sha256_of(dest) for _, dest, name in places}, replace_all=False)
    return _moved_export(done, renames)


def _moved_export(done: RecipeExport, renames: Sequence[tuple[str, str]]) -> RecipeExport:
    artifact = Path(_moved(str(done.artifact), renames)) if done.artifact is not None else None
    check = Check(
        done.check.name,
        done.check.outcome,
        _moved(done.check.detail, renames),
        _moved(dict(done.check.observed), renames) if done.check.observed else done.check.observed,
    )
    return replace(done, artifact=artifact, check=check)


def _export_recipe_staged(
    request: ExportRequest,
    recipe: str,
    composed: ComposedTemplate | None = None,
    weights: int4_gptq.Int4Weights | None = None,
) -> RecipeExport:
    """Run one export. A non-zero exit is recorded, not raised.

    `composed` is what `compose_chat_template` wrote, for a plan that asks for
    one. Such a plan given none is recorded as not attempted, since there is no
    command line to give the exporter; given one, the bundle's own template is
    read back and must be its text.
    """
    name = check_name(recipe)
    if request.composes_chat_template and composed is None:
        return RecipeExport(
            recipe=recipe,
            check=Check.unchecked(
                name,
                "the plan asks for the checkpoint's own chat template behind litetune's "
                f"text-parts block, and none was composed; nothing was exported for {recipe}",
                observed={"recipe": recipe},
            ),
        )
    shared = weights is not None and weights.shared_table
    readback = readback_recipe(recipe, shared_table=shared) if weights is not None else None
    argv = tuple(
        request.argv(
            recipe,
            composed.path if composed is not None else None,
            model=str(weights.checkpoint) if weights is not None else None,
            quantization=str(readback) if readback is not None else None,
        )
    )
    try:
        definition = (
            readback_definition(recipe, shared_table=shared)
            if weights is not None
            else definition_of(recipe)
        )
    except RecipeDefinitionError as exc:
        # A fact about this installation, not about the recipe: nothing ran,
        # and no other recipe is exported in its place.
        return RecipeExport(
            recipe=recipe,
            argv=argv,
            check=Check.unchecked(
                name,
                f"{exc}; nothing was exported for {recipe}",
                observed={"recipe": recipe},
            ),
        )
    out_dir = request.dir_for(recipe)
    out_dir.mkdir(parents=True, exist_ok=True)

    started_wall = time.time()
    started = time.perf_counter()
    try:
        proc = request.env.run(list(argv), timeout=request.timeout_s, env=_cpu_only_environ())
    except subprocess.TimeoutExpired:
        seconds = time.perf_counter() - started
        logger.warning("litert-torch timed out after %ss on recipe %s", request.timeout_s, recipe)
        # A hang is a statement about this machine, not about the recipe. From
        # out here it is indistinguishable from a stalled environment, so it is
        # recorded as not performed.
        return RecipeExport(
            recipe=recipe,
            argv=argv,
            recipe_definition=definition,
            seconds=seconds,
            check=Check.unchecked(
                name,
                f"no result after {request.timeout_s}s (timeout): the export did not finish, "
                "which says nothing about the recipe. --timeout-s allows it longer",
                observed={"recipe": recipe, "timeout_s": request.timeout_s},
            ),
        )
    except OSError as exc:
        logger.exception("could not start litert-torch for recipe %s", recipe)
        return RecipeExport(
            recipe=recipe,
            argv=argv,
            recipe_definition=definition,
            seconds=time.perf_counter() - started,
            check=Check.unchecked(
                name,
                f"litert-torch could not be started: {type(exc).__name__}: {exc}",
                observed={"recipe": recipe},
            ),
        )

    seconds = time.perf_counter() - started
    stderr = proc.stderr or ""
    stdout = proc.stdout or ""
    produced = _produced_files(out_dir, started_wall)
    artifacts = [p for p in produced if p.suffix == ".litertlm"]
    observed: dict[str, Any] = {
        "recipe": recipe,
        "returncode": proc.returncode,
        "seconds": round(seconds, 3),
        "files_written": [p.name for p in produced],
        "backend": "cpu",
    }
    base: dict[str, Any] = {
        "recipe": recipe,
        "argv": argv,
        "recipe_definition": definition,
        "seconds": seconds,
        "returncode": proc.returncode,
        "stderr": stderr,
        "stdout_tail": stdout[-_STDOUT_TAIL:],
        "int4": weights.as_dict() if weights is not None else None,
        "toolchain_override": readback.name if readback is not None else None,
    }

    reading = read_returncode(proc.returncode)
    observed["exit"] = reading.as_dict()
    if not reading.conclusive:
        # The export was killed, not failed. This exact case -- a `-9` read as
        # "ran and failed" -- struck Gemma 4 from the catalogue for a reason
        # that had nothing to do with the model: the process had hit a 32 GiB
        # ceiling, and on a larger machine the same command produced a specific,
        # actionable error. See `litetune.exits`.
        logger.warning("litert-torch on recipe %s was %s", recipe, reading.describe())
        return RecipeExport(
            **base,
            check=Check.unchecked(
                name,
                f"litert-torch was {reading.describe('the recipe')}. "
                f"stderr: {_tail(stderr) or 'none'}",
                observed=observed | {"stderr_tail": _tail(stderr, 2000)},
            ),
        )

    if proc.returncode != 0:
        return RecipeExport(
            **base,
            check=Check.failed(
                name,
                f"litert-torch exited {proc.returncode}: {_tail(stderr) or 'no stderr'}",
                observed=observed | {"stderr_tail": _tail(stderr, 2000)},
            ),
        )

    if not artifacts:
        # The whole reason this branch exists: exit zero is not the result. An
        # export that writes nothing, or writes only companion files, has
        # failed however cleanly it returned.
        return RecipeExport(
            **base,
            check=Check.failed(
                name,
                f"litert-torch exited zero but wrote no .litertlm into {out_dir} "
                f"({len(produced)} file(s) written this run)",
                observed=observed,
            ),
        )

    if len(artifacts) > 1:
        return RecipeExport(
            **base,
            check=Check.failed(
                name,
                f"litert-torch wrote {len(artifacts)} .litertlm files into {out_dir} "
                f"({', '.join(p.name for p in artifacts)}): the artifact is ambiguous and "
                "picking one would be a guess",
                observed=observed,
            ),
        )

    artifact = artifacts[0]
    # Repacked before it is hashed or sized: the file that ships is the one
    # that is recorded. A repack that cannot be made is a limitation on a
    # passed check, not a failed one -- the CPU artifact is intact -- except for a
    # family whose bundle needs the type the repack writes (below).
    remaining = max(1, int(request.timeout_s - seconds))
    # The template is read back for every family: whether a bundle holds a
    # conversation is a question about the template it carries, whoever chose it.
    # A family whose bundle needs a model type the exporter does not write has it
    # written in the same rebuild (`ModelRules.bundle_model_type`).
    rules = request.plan.rules
    wanted_type = rules.bundle_model_type if rules is not None else None
    # And a tool_call_config, where the family's bundle reads calls only with one
    # (`ModelRules.bundle_call_config`): written in this rebuild, the last one.
    config_format = rules.bundle_call_config if rules is not None else None
    wanted_config = (
        metrics.tool_call_config_bytes(metrics.call_format(config_format))
        if config_format
        else None
    )
    # And stop tokens by their text, where the exporter's are not the ones the family's
    # turns end at (`ModelRules.bundle_stop_tokens`).
    wanted_stops = rules.bundle_stop_tokens if rules is not None else ()
    video_spec = llm_video.video_spec_of_family(rules.family) if rules is not None else None
    repack = repack_bundle(
        artifact,
        request.env,
        # A type, a config or a stop token the family needs is not cut short by what the
        # export used.
        timeout=(
            repack_timeout_for(artifact)
            if wanted_type or wanted_config is not None or wanted_stops
            else min(repack_timeout_for(artifact), remaining)
        ),
        read_template=True,
        # A picture bundle keeps the vision constraints the exporter wrote.
        # In particular, litetune does not copy the CPU adapter constraint from
        # Google's E2B bundle at llm_images.TEMPLATE_REVISION.
        constraints=llm_images.VISION_CONSTRAINTS if request.images is not None else None,
        model_type=wanted_type,
        call_config=wanted_config,
        stop_tokens=wanted_stops,
        drop_sampler=request.drops_sampler,
        # The graphs' shapes and the image fields, for a spec that holds a bundle to them.
        vision_graphs=request.picture is not None and request.picture.encoder_rows is not None,
        # The KV cache the graphs were built for, for a family held to a video's cache.
        kv_cache=video_spec is not None,
    )
    gpu_activation, gpu_note = repack.declared, repack.note
    if gpu_activation is None:
        logger.warning("recipe %s: GPU activation not set: %s", recipe, gpu_note)
    refused = None
    if repack.broken is not None:
        # The same verdict as an export that exited zero having written no
        # bundle: the exporter's output is not a usable one.
        refused = Check.failed(
            name,
            f"litert-torch exited zero but {artifact.name} is not whole: {repack.broken}",
            observed=observed | {"artifact": str(artifact)},
        )
    elif wanted_type is not None and repack.model_type != wanted_type:
        # Not a limitation, as a missing GPU key is: the bundle would load and
        # answer text, and hand back every call as text.
        refused = Check.failed(
            name,
            f"{artifact.name} is typed {repack.model_type or 'unknown'} where "
            f"{rules.family if rules is not None else 'this family'} needs {wanted_type}: "
            "LiteRT-LM picks the reader of a reply's calls by the bundle's type "
            "(model_data_processor_factory.cc), and litetune writes this one after the export; "
            f"it was not written: {repack.type_note or repack.note or 'the repack gave no reason'}",
            observed=observed | {"artifact": str(artifact), "model_type": repack.model_type},
        )
    elif wanted_config is not None and repack.call_config is not True:
        # As a missing type: the bundle would load and hand back every call as text.
        refused = Check.failed(
            name,
            f"{artifact.name} does not carry the tool_call_config "
            f"{rules.family if rules is not None else 'this family'} needs, LiteRT-LM's own "
            f"({config_format}): its runtime reads a reply's calls only with one "
            "(generic_data_processor.cc), and litetune writes it after the export; it was not "
            f"written: {repack.call_config_note or repack.note or 'the repack gave no reason'}",
            observed=observed | {"artifact": str(artifact), "call_config": repack.call_config},
        )
    elif (
        wanted_config is not None
        and rules is not None
        and repack.model_type != rules.tool_path_model_type
    ):
        # LiteRT-LM reads a tool_call_config only in a bundle typed generic_model
        # (llm_metadata.proto, `tool_call_config`); in another the type's own reader
        # reads the calls, not this config.
        refused = Check.failed(
            name,
            f"{artifact.name} is typed {repack.model_type or 'unknown'} where "
            f"{rules.family} needs {rules.tool_path_model_type}: "
            "LiteRT-LM reads the tool_call_config litetune writes only in a bundle of that type",
            observed=observed | {"artifact": str(artifact), "model_type": repack.model_type},
        )
    elif wanted_stops and not set(wanted_stops) <= set(repack.stop_tokens or ()):
        # A turn that does not stop where the model ends it runs on into what it writes next.
        refused = Check.failed(
            name,
            f"{artifact.name} does not name {', '.join(wanted_stops)} as a stop token, which "
            f"{rules.family if rules is not None else 'this family'} ends a turn with "
            f"({rules.bundle_stop_tokens_reason if rules is not None else ''}); it was not "
            f"written: {repack.note or 'the repack read no stop tokens'}",
            observed=observed | {"artifact": str(artifact), "stop_tokens": repack.stop_tokens},
        )
    if refused is None and composed is not None:
        refused = _template_carried(name, artifact, composed, repack.template)
    if refused is None and video_spec is not None:
        refused = _cache_carried(name, artifact, repack.template, video_spec)
    # The spec of the model a checkpoint trained on pictures or on audio clips is of: a bundle
    # of one that takes both must carry both towers (`llm_images.MULTIMODAL_EXPORT_FLAGS`),
    # whichever it was trained on, and is read back for both.
    media_spec = request.picture
    if media_spec is None and request.audio is not None:
        # The checkpoint's own model, by its record or `--base-model`; one that cannot be
        # named is refused, not read back against another model's towers.
        media_spec = llm_audio.audio_spec_for(request.model) or llm_audio.audio_spec_for(
            request.base_model
        )
        if media_spec is None and refused is None:
            refused = Check.failed(
                name,
                f"{request.model} was trained on audio clips, and neither its litetune.json nor "
                "--base-model names a model litetune trains on audio: its bundle's towers "
                "cannot be read back against that model's",
                observed=observed | {"artifact": str(artifact)},
            )
    vision = None
    audio = None
    media_record = request.audio if request.audio is not None else request.images

    def check_vision() -> None:
        nonlocal refused, vision
        if refused is None and media_spec is not None:
            refused, vision = _vision_carried(
                name,
                artifact,
                request.images
                if request.images is not None
                else {
                    "vision_tokens": media_spec.vision_tokens,
                    "template_sha256": request.audio["template_sha256"],  # type: ignore[index]
                },
                repack.template,
                media_spec,
                _kept_template(request.model),
            )

    def check_audio() -> None:
        nonlocal refused, audio
        if (
            refused is None
            and media_record is not None
            and (request.audio is not None or (media_spec is not None and media_spec.takes_audio))
        ):
            refused, audio = _audio_carried(name, artifact, media_record, repack.template)

    # The tower the checkpoint was trained through is read first, so that a refusal names what
    # it was trained on: an audio checkpoint's template or bundle is refused as audio's.
    for check in (
        (check_audio, check_vision)
        if request.audio is not None
        else (
            check_vision,
            check_audio,
        )
    ):
        check()
    if refused is None and request.exports_encoders:
        held_types = tower_types.read(
            request.env, artifact, recipe, request.encoder_recipes, environ=_cpu_only_environ()
        )
        base["weight_types"] = held_types.as_dict()
        # An int8 or int4 recipe's encoders are the exporter's: recorded, never refused.
        if not held_types.passed and resolve(recipe) in tower_types.FLOAT_RECIPES:
            refused = Check.failed(
                name,
                f"{artifact.name}'s encoders are not {recipe}: {held_types.detail}",
                observed=observed | {"artifact": str(artifact)},
            )
    if refused is None and weights is not None:
        # The file that ships holds GPTQ's integers, or it is not shipped. The comparison has
        # the GPTQ step's limit (none by default), apart from what the export used: a limit
        # that ran out here would set aside a bundle the GPTQ step has already been paid for.
        held = int4_gptq.check_bundle(
            request.env,
            artifact,
            weights,
            # The GPTQ step's own folder (`ExportRequest.int4`), where its checkpoint is.
            weights.checkpoint.parent if weights.checkpoint is not None else Path(),
            timeout=request.gptq_timeout_s,
            environ=_cpu_only_environ(),
            # What the export used, not what GPTQ wrote: the two agree only where the recipe
            # has rules that read the lookup back from the projection's table.
            shared_table=weights.shared_table
            and readback_recipe(recipe, shared_table=True) != readback_recipe(recipe),
            encoders=request.exports_encoders,
        )
        base["int4"] = (base["int4"] or {}) | {
            "bundle_check": {"passed": held.passed, "detail": held.detail} | held.observed
        }
        if not held.passed:
            refused = Check.failed(
                name,
                f"{artifact.name} does not hold the int4 weights GPTQ wrote: {held.detail}",
                observed=observed | {"artifact": str(artifact)},
            )
    mended = None
    if refused is None and readback_recipe(recipe) is not None:
        # A block-32 int4 block stored with a scale of 0 is given a positive one where its codes
        # are all 0, in place: LiteRT-LM 0.20.0's CPU refuses a zero scale (`int4_scales`).
        # It reads every int4 code of the bundle, so its ceiling grows with the file as the
        # repack's does; how long the scan of a large bundle takes is not measured.
        mended = int4_scales.mend(
            request.env,
            artifact,
            timeout=max(int4_scales.TIMEOUT_S, repack_timeout_for(artifact)),
            environ=_cpu_only_environ(),
        )
    if mended is not None and (not mended.passed or mended.blocks or mended.observed.get("unread")):
        # Recorded where there was something to say: a bundle with no zero scale
        # reports what it always did.
        base["int4"] = (base["int4"] or {}) | {
            "zero_scales": {
                "passed": mended.passed,
                "detail": mended.detail,
                "blocks": mended.blocks,
            }
            | mended.observed
        }
    if mended is not None and not mended.passed:
        refused = Check.failed(
            name,
            f"{artifact.name}: {mended.detail}",
            observed=observed | {"artifact": str(artifact)},
        )
    if refused is not None:
        # Not handed on as an artifact, and not left where one would be.
        return RecipeExport(**base, check=_set_aside(refused, artifact))
    if composed is not None:
        observed["chat_template_sha256"] = composed.composed_sha256
    artifact_bytes = artifact.stat().st_size
    companions = tuple(p.name for p in produced if p != artifact)
    shipped_bytes = sum(p.stat().st_size for p in produced)
    digest = _sha256(artifact) if request.hash_artifacts else None
    gpu_text = describe_gpu_activation(gpu_activation)
    if gpu_activation is None and gpu_note:
        gpu_text = f"{gpu_text}: {gpu_note}"
    return RecipeExport(
        **base,
        artifact=artifact,
        companions=companions,
        artifact_bytes=artifact_bytes,
        shipped_bytes=shipped_bytes,
        sha256=digest,
        gpu_activation=gpu_activation,
        gpu_activation_note=gpu_note,
        bundle_template=repack.template,
        vision=vision,
        audio=audio,
        check=Check.passed(
            name,
            f"{artifact.name}: {artifact_bytes:,} bytes in {seconds:.1f}s exported on cpu; "
            f"{gpu_text}"
            + (
                f"; takes pictures at {vision['vision_tokens']} soft tokens; vision section "
                f"constraints: {vision['backend_constraints'] or 'none'}"
                + (
                    "; " + llm_images.sampler_note(vision["sampler"])
                    if vision["sampler"] is not None
                    else ""
                )
                if vision is not None
                else ""
            )
            + (
                "; takes audio"
                + (
                    "; " + llm_images.sampler_note(audio["sampler"])
                    if audio["sampler"] is not None
                    else ""
                )
                if audio is not None
                else ""
            )
            + (_sampler_said(repack) if request.drops_sampler else "")
            + (
                '; the exporter wrote the chat template\'s .get("key") as ["key"], which gives '
                "undefined where .get gives none: a turn that compares one with none can render "
                "otherwise than in training"
                if composed is not None
                and repack.template is not None
                and repack.template.text != composed.text
                else ""
            )
            + (
                f"; {_int4_said(weights)}{int4_tune.tuning_said(weights.report)}"
                if weights is not None
                else ""
            )
            + (
                f"; {mended.detail}"
                if mended is not None and (mended.blocks or mended.observed.get("unread"))
                else ""
            )
            + (
                f"; read back, it holds a session to max_num_tokens "
                f"{repack.template.max_num_tokens} and its graphs a KV cache of as many tokens "
                f"in each signature ({', '.join(sorted(repack.template.kv_cache or {}))}), "
                f"what a video of {video_spec.model}'s recipe "
                f"{video_spec.recipe} (up to {video_spec.max_frames} frames) needs"
                if video_spec is not None and repack.template is not None
                else ""
            )
            + " — produced, not verified",
            observed=observed
            | {
                "artifact": str(artifact),
                "artifact_bytes": artifact_bytes,
                "shipped_bytes": shipped_bytes,
                "sha256": digest,
                "gpu_activation": gpu_activation,
                "gpu_activation_note": gpu_note,
                "vision": vision,
                "verified": False,
            }
            | ({"audio": audio} if audio is not None else {})
            | (
                {
                    "max_num_tokens": repack.template.max_num_tokens,
                    "kv_cache_signatures": sorted(repack.template.kv_cache or {}),
                }
                if video_spec is not None and repack.template is not None
                else {}
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Comparing the sweep
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Uncompared:
    """No comparison was made, and why.

    A single size is not a frontier. Reporting one number from one recipe as
    though it were the outcome of a sweep is how a default gets mistaken for a
    decision.
    """

    reason: str

    @property
    def compared(self) -> bool:
        return False

    def as_dict(self) -> dict[str, Any]:
        return {"compared": False, "reason": self.reason}


@dataclass(frozen=True)
class SizeComparison:
    """The sweep's artifacts, on the one axis this stage can measure.

    Bytes only, and bytes cannot rank recipes: the two wi8 recipes differ by
    0.04% in size and by 0.024 in exact match, with the *larger* file being the
    better model. This exists to show that the artifacts are near-identical on
    every axis available at export time, which is the argument for measuring
    them on held-out data instead.
    """

    sizes: dict[str, int]
    seconds: dict[str, float]

    @property
    def compared(self) -> bool:
        return True

    @property
    def smallest(self) -> str:
        return min(self.sizes, key=lambda r: self.sizes[r])

    @property
    def largest(self) -> str:
        return max(self.sizes, key=lambda r: self.sizes[r])

    @property
    def spread_share(self) -> float:
        low, high = self.sizes[self.smallest], self.sizes[self.largest]
        # `low` cannot be zero: `compare_sizes` returns `Uncompared` for a
        # zero-byte artifact rather than constructing this.
        return (high - low) / low

    def as_dict(self) -> dict[str, Any]:
        return {
            "compared": True,
            "axis": "bytes",
            "sizes": dict(self.sizes),
            "seconds": {k: round(v, 3) for k, v in self.seconds.items()},
            "smallest": self.smallest,
            "largest": self.largest,
            "spread_share": round(self.spread_share, 6),
            "accuracy": {
                "available": False,
                "reason": (
                    "accuracy is not observable at export time; two recipes 0.04% apart in "
                    "bytes were 0.024 apart in exact match. Run `litetune verify` on each "
                    "artifact against held-out data to rank them."
                ),
            },
        }


def compare_sizes(
    requested: Sequence[str], exports: Sequence[RecipeExport]
) -> SizeComparison | Uncompared:
    """Compare the sweep, or state precisely why there is nothing to compare."""
    succeeded = [e for e in exports if e.ok and e.shipped_bytes is not None]
    if len(requested) < 2:
        only = requested[0] if requested else "none"
        return Uncompared(
            f"only one recipe was requested ({only}): no alternative was measured, so this "
            "size is not a comparison and the recipe was not chosen on evidence. Sweeping "
            f"{list(MEASURED_RECIPES)} is what makes the number mean something."
        )
    if len(succeeded) < 2:
        return Uncompared(
            f"{len(succeeded)} of {len(requested)} requested recipes produced an artifact: "
            "there is nothing to compare against"
        )
    empty = [e.recipe for e in succeeded if not e.shipped_bytes]
    if empty:
        # A zero-byte artifact has no size to be a share of. Reporting "0.0%
        # spread" for it would be a measured-looking number for a comparison
        # that cannot be made -- everything else in this module distinguishes
        # those two, and `Uncompared` is what says so.
        return Uncompared(
            f"{', '.join(empty)} produced a zero-byte artifact: a size spread against nothing "
            "is not a comparison"
        )
    return SizeComparison(
        sizes={e.recipe: int(e.shipped_bytes or 0) for e in succeeded},
        seconds={e.recipe: float(e.seconds or 0.0) for e in succeeded},
    )


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


@dataclass
class ExportResult:
    """Every artifact the sweep produced, and what none of them have been shown to be."""

    request: ExportRequest
    checks: CheckSet
    toolchain: Toolchain
    exports: list[RecipeExport] = field(default_factory=list)
    # Recipes that never ran. Distinct from a recipe that failed: one is a
    # statement about the machine, the other about the export.
    not_attempted: tuple[str, ...] = ()
    comparison: SizeComparison | Uncompared = field(
        default_factory=lambda: Uncompared("the sweep did not run")
    )
    limitations: list[str] = field(default_factory=list)
    # Model-family guidance that is not a limitation and not a verdict: a recipe
    # somebody with more information recommends. Surfaced, never substituted --
    # the recipe that was asked for is the recipe that was exported.
    recommendations: list[str] = field(default_factory=list)
    # The file every recipe's exporter was handed in place of
    # `models.COMPOSED_TEMPLATE`, when the plan asked for one and it was made.
    chat_template: ComposedTemplate | None = None

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def succeeded(self) -> list[RecipeExport]:
        return [e for e in self.exports if e.ok]

    @property
    def failed(self) -> list[RecipeExport]:
        return [e for e in self.exports if e.check.outcome is Outcome.FAILED]

    @property
    def artifacts(self) -> list[Path]:
        return [e.artifact for e in self.succeeded if e.artifact is not None]

    @property
    def verified(self) -> bool:
        """Always False, structurally. See `RecipeExport.verified`."""
        return False

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": EXPORT_SCHEMA,
            "verified": False,
            "unverified_reason": NOT_VERIFIED if self.artifacts else NO_ARTIFACT,
            "outcome": self.outcome.value,
            "request": self.request.as_dict(),
            "toolchain": self.toolchain.as_dict(),
            "exports": [e.as_dict() for e in self.exports],
            "not_attempted": list(self.not_attempted),
            "comparison": self.comparison.as_dict(),
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            "recommendations": list(self.recommendations),
            "chat_template": self.chat_template.as_dict() if self.chat_template else None,
            "model_rules": self.request.plan.as_dict(),
        }


def _nothing_attempted(
    result: ExportResult, request: ExportRequest, detail: str, events: EventStream
) -> ExportResult:
    """End a run whose export environment was not usable.

    Nothing was attempted, so nothing failed. Recording these recipes as
    failures would be a verdict about the toolchain drawn from a fact about
    this machine.
    """
    result.not_attempted = tuple(request.recipes)
    result.toolchain = Toolchain.unknown(
        f"the export environment was not usable, so its versions were never read: {detail}",
        request.env.requirements,
    )
    result.comparison = Uncompared(f"no recipe was exported: {detail}")
    result.limitations.append(f"none of {list(request.recipes)} was attempted: {detail}")
    events.stage_finished(result.outcome.value, attempted=0)
    return result


def run_export(request: ExportRequest, events: EventStream | None = None) -> ExportResult:
    """Sweep the requested recipes. Returns a result; failures are recorded, not raised."""
    # This run's own record of which host variables it dropped, so a second
    # run in one process -- a notebook, a service -- says what the first
    # one did instead of inheriting its silence.
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started("export", model=request.model, recipes=list(request.recipes))
    result = ExportResult(
        request=request,
        checks=CheckSet(name=f"export:{request.model}"),
        toolchain=Toolchain.unknown("not read yet", request.env.requirements),
    )
    # -- can this machine build the toolchain at all? -----------------------
    # First: a run that cannot convert here -- Windows, where `litert-converter`
    # publishes no wheel -- is refused before anything is built or installed.
    # `provision` asks the same question again for a caller that reaches it
    # another way.
    if not request.env.ready:
        refusal = request.env.refusal()
        if refusal:
            environment = result.checks.add(
                Check.unchecked(
                    "export environment",
                    refusal,
                    observed={"name": request.env.name, "identity": request.env.identity},
                )
            )
            events.check(environment)
            return _nothing_attempted(result, request, environment.detail, events)

    # An output directory inside a local checkpoint is refused, before anything is
    # written there. The files written into it -- the bundles, and the
    # `source.json` that records the checkpoint by the digest of all its files --
    # change that checkpoint, so the record would be stale the moment it was
    # written and verify could never show the reference is the source. Refused
    # rather than left out of the digest: verify digests the reference folder as
    # it finds it, and does not know which subfolder a convert once wrote.
    nesting = _output_problem(request)
    if nesting is not None:
        nested = result.checks.add(
            Check.unchecked(
                "output directory",
                nesting,
                observed={"model": request.model, "output_dir": str(request.output_dir)},
            )
        )
        events.check(nested)
        result.limitations.append(f"none of {list(request.recipes)} was attempted: {nested.detail}")
        result.not_attempted = tuple(request.recipes)
        events.stage_finished(result.outcome.value, attempted=0)
        return result

    # Two answers to "what is this", and no way to choose. Refused before any
    # work: exporting under either one produces a bundle whose family flags may
    # be wrong, and the check would say `passed` about it.
    if request.identity_conflict:
        result.checks.add(
            Check.unchecked(
                "model identity",
                request.identity_conflict,
                observed={
                    "base_model_flag": request.base_model,
                    "recorded": models.recorded_identity(request.model),
                },
            )
        )
        result.not_attempted = tuple(request.recipes)
        events.stage_finished(result.outcome.value, attempted=0)
        return result

    # A checkpoint trained on pictures whose record or template cannot be read
    # back would export a bundle that does not take pictures as it learned to.
    if request.images_problem:
        result.checks.add(
            Check.failed(
                "pictures",
                f"{request.images_problem}; nothing was exported",
                observed={"model": request.model},
            )
        )
        result.not_attempted = tuple(request.recipes)
        events.stage_finished(result.outcome.value, attempted=0)
        return result

    # The same for a checkpoint trained on audio.
    if request.audio_problem:
        result.checks.add(
            Check.failed(
                "audio",
                f"{request.audio_problem}; nothing was exported",
                observed={"model": request.model},
            )
        )
        result.not_attempted = tuple(request.recipes)
        events.stage_finished(result.outcome.value, attempted=0)
        return result

    # A sidecar that exists and cannot be read is a fault, not an absence: the
    # family was then guessed from the path, which is what the sidecar exists to
    # stop. Said where it will be read, not only recorded in the hint.
    broken_record = models.provenance_error(request.model)
    if broken_record:
        result.limitations.append(
            f"{broken_record}. The family was determined without it, so the export flags "
            "below may be the wrong ones; rewrite the file or pass --base-model"
        )
        events.note(broken_record, model=request.model)

    for text in request.merged_notes():
        events.note(text, model=request.model)
    if request.unknown_recipes:
        result.limitations.append(
            f"recipes {list(request.unknown_recipes)} are not among the ones litetune has "
            f"measured ({list(KNOWN_RECIPES)}); they were passed through to the toolchain as given"
        )
    if tuple(resolve(r) for r in request.recipes) == (TOOLCHAIN_DEFAULT_RECIPE,):
        result.limitations.append(
            f"{TOOLCHAIN_DEFAULT_RECIPE} is the toolchain's own default, and its docstring warns "
            "that quality 'may suffer due to the on-the-fly quantization'. It measured 0.024 "
            f"below {MEASURED_RECIPES[1]} on 640 held-out examples"
        )

    # -- what does this model family require? ------------------------------
    plan = request.plan
    for text in plan.limitations:
        result.limitations.append(text)
    for note in plan.notes:
        events.note(note, model=request.model, family=plan.rules.family if plan.rules else None)
    for text in plan.recommendations:
        result.recommendations.append(text)
        events.note(text, model=request.model, recommendation=True)
    for check in plan.checks:
        result.checks.add(check)
        events.check(check)
    if not plan.usable:
        # A required flag whose value litetune could not determine. Exporting
        # anyway would produce an artifact that fails silently at serving time,
        # which is worse than not exporting: nothing here is a verdict about the
        # recipes, so none of them is recorded as failed.
        result.not_attempted = tuple(request.recipes)
        unresolved = next(c for c in plan.checks if c.outcome is Outcome.UNCHECKED)
        detail = unresolved.detail
        result.toolchain = Toolchain.unknown(
            f"no export was attempted, so no versions were read: {detail}",
            request.env.requirements,
        )
        result.comparison = Uncompared(f"no recipe was exported: {detail}")
        result.limitations.append(f"none of {list(request.recipes)} was attempted: {detail}")
        events.stage_finished(result.outcome.value, attempted=0)
        return result

    # -- can this run at all? ---------------------------------------------
    with guard("export environment") as sink:
        if request.auto_provision:
            request.env.provision(events=events)
        if request.env.ready:
            sink.append(
                Check.passed(
                    "export environment",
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
                    "export environment",
                    f"environment {request.env.name!r} {request.env.unready_detail}",
                    observed={"name": request.env.name, "identity": request.env.identity},
                )
            )
    environment = result.checks.add(sink[0])
    events.check(environment)
    if not environment.conclusive:
        return _nothing_attempted(result, request, environment.detail, events)

    # -- the checkpoint's own `vocab_file` ------------------------------------
    # Once for the sweep, before the toolchain is asked anything: a stale
    # `vocab_file` fails the export outright, after the model has loaded,
    # naming a path that never existed here.
    #
    # Only now, with an environment that works. This writes to the *input*
    # directory, and a run that ends before any export is attempted -- a
    # refusal, a provision that failed, `LITETUNE_ALLOW_MISSING_WHEELS=1` whose
    # pip then found nothing -- must leave the checkpoint as it was handed.
    # Reported and not merely logged: a tool that edits what you handed it must
    # say so where you will see it.
    model_path = Path(request.model)
    vocab_config: dict[str, Any] | None = None
    if model_path.is_dir():
        ok, repaired, vocab_config = vocab_file_repair(model_path)
        if repaired:
            events.note(repaired, model=request.model)
            result.limitations.append(repaired)
        if not ok:
            result.limitations.append(
                "the export below is likely to fail at `export_tokenizer` for the reason above"
            )

    # -- provenance --------------------------------------------------------
    with guard("toolchain versions") as sink:
        result.toolchain = resolve_toolchain(request.env)
    if sink:
        result.toolchain = Toolchain.unknown(sink[0].detail, request.env.requirements)
    if not result.toolchain.available:
        result.limitations.append(
            f"toolchain versions were not resolved ({result.toolchain.unresolved_reason}): the "
            "artifact's provenance is incomplete and a version-specific failure will be harder "
            "to attribute later"
        )

    # -- does the toolchain support this model at all? ----------------------
    if plan.rules is not None and plan.rules.min_transformers:
        version_check = models.transformers_check(
            request.model,
            plan.rules,
            installed_version(result.toolchain, "transformers"),
            f"the {request.env.name} environment",
            unknown_reason=result.toolchain.unresolved_reason or "",
        )
        events.check(version_check)
        if version_check.conclusive:
            result.checks.add(version_check)
        else:
            # Deliberately a limitation and not an UNCHECKED item in the set, for
            # the same reason `resolve_toolchain` is provenance rather than a
            # check: a pip that would not answer says nothing about the artifact,
            # and folding it in would turn a perfectly good export into "could
            # not check". If the version really is too old, the export itself
            # fails loudly at tokenizer load and is recorded there.
            result.limitations.append(version_check.detail)
        if version_check.outcome is Outcome.FAILED:
            # Known too old: the export would die inside a tokenizer load. That
            # is a fact about the environment, so the recipes are recorded as
            # not attempted rather than as failures.
            result.not_attempted = tuple(request.recipes)
            result.comparison = Uncompared(f"no recipe was exported: {version_check.detail}")
            result.limitations.append(
                f"none of {list(request.recipes)} was attempted: {version_check.detail}"
            )
            events.stage_finished(result.outcome.value, attempted=0)
            return result

    # -- the chat template the bundle carries -------------------------------
    # Only when the plan asks for it: a caller's own override satisfies the
    # rule (`RequiredFlag.satisfied_by`) and is passed through as given.
    composed: ComposedTemplate | None = None
    if request.composes_chat_template:
        with guard(CHAT_TEMPLATE_CHECK) as sink:
            check, composed = compose_chat_template(request)
            sink.append(check)
        if composed is None and sink[0].outcome is Outcome.PASSED:
            # A pass with nothing to hand the exporter is not a pass: no recipe
            # can run on it, and a stage with none run must not read as one.
            sink[0] = Check.unchecked(
                CHAT_TEMPLATE_CHECK,
                f"the composition passed and named no file ({sink[0].detail}); nothing was "
                "exported",
            )
        composition = result.checks.add(sink[0])
        events.check(composition)
        # One condition for both: the sweep runs on a passed check that came
        # with a file, which is also what every exporter argv needs.
        if composed is None or composition.outcome is not Outcome.PASSED:
            # Never an export with the marker, which the exporter would look up
            # as a repository, nor one without the block, which is the bundle
            # the rule exists to prevent. Not a verdict about any recipe, so
            # none is recorded as failed.
            result.not_attempted = tuple(request.recipes)
            result.comparison = Uncompared(f"no recipe was exported: {composition.detail}")
            result.limitations.append(
                f"none of {list(request.recipes)} was attempted: {composition.detail}"
            )
            events.stage_finished(result.outcome.value, attempted=0)
            return result
        result.chat_template = composed

    # -- int4-tuned needs a GPU: asked before GPTQ, which it would wait on --------
    with guard(int4_tune.CHECK_NAME) as sink:
        problem = request.int4_tuned_problem()
        if problem is not None:
            sink.append(Check.unchecked(int4_tune.CHECK_NAME, problem))
    if sink:
        refused = result.checks.add(sink[0])
        events.check(refused)
        result.not_attempted = tuple(request.recipes)
        result.comparison = Uncompared(f"no recipe was exported: {refused.detail}")
        result.limitations.append(
            f"none of {list(request.recipes)} was attempted: {refused.detail}"
        )
        events.stage_finished(result.outcome.value, attempted=0)
        return result

    # The litert-torch extension a picture checkpoint's vision tower is exported with,
    # where its spec names one, or the one its family's rule names for a checkpoint
    # exported without pictures, written where the flag above points. A file there that
    # is not this source is not this run's to replace. Written once nothing before
    # the sweep has refused the run, into the folder the exporter writes into.
    if (to_write := request.extension_to_write) is not None:
        extension, source = to_write
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if "," in str(extension):
            # litert-torch 0.11.1 splits a string `extension_modules` on commas
            # (`model_ext/extension.py:1487-1488`), so this path would reach it as two modules
            # that are not there.
            pictures = request.picture is not None
            why = (
                f"the litert-torch extension would be written to {extension}, and the exporter "
                f"reads {EXTENSION_FLAG} as modules separated by commas, so it would not find it "
                "there; give an --output-dir whose path has no comma"
            )
            result.checks.add(
                Check.failed(
                    "pictures" if pictures else "export extension",
                    f"{why}; nothing was exported",
                    observed={"model": request.model},
                )
            )
            result.not_attempted = tuple(request.recipes)
            result.comparison = Uncompared(f"no recipe was exported: {why}")
            events.stage_finished(result.outcome.value, attempted=0)
            return result
        try:
            request.output_dir.mkdir(parents=True, exist_ok=True)
            owned.write_owned_file(extension, source, lambda held: owned.sha256_of(held) == digest)
        except (OSError, owned.NotOurs) as exc:
            logger.exception("could not write the litert-torch extension %s", extension)
            pictures = request.picture is not None
            why = (
                "the litert-torch extension this checkpoint "
                + ("'s vision tower is" if pictures else "is")
                + f" exported with could not be written to {extension} ({exc})"
            )
            result.checks.add(
                Check.failed(
                    "pictures" if pictures else "export extension",
                    f"{why}; nothing was exported",
                    observed={"model": request.model},
                )
            )
            result.not_attempted = tuple(request.recipes)
            result.comparison = Uncompared(f"no recipe was exported: {why}")
            events.stage_finished(result.outcome.value, attempted=0)
            return result

    # -- the sweep ---------------------------------------------------------
    # The exporter and GPTQ read the repaired copy, made only now that a sweep runs.
    shadow: Path | None = None
    if vocab_config is not None:
        request.output_dir.mkdir(parents=True, exist_ok=True)
        shadow = repaired_checkpoint(model_path, vocab_config, request.output_dir)
        object.__setattr__(request, "_exporter_model", str(shadow))
    finished = False
    try:
        for recipe in request.recipes:
            events.note(f"exporting {recipe} on cpu", recipe=recipe, model=request.model)
            with guard(check_name(recipe)) as sink:
                export = export_recipe(request, recipe, composed, events)
            if sink:
                path = composed.path if composed is not None else None
                held = (
                    (
                        request._int4_tuned  # type: ignore[attr-defined]
                        if tuned_recipe(recipe)
                        else None
                    )
                    or request._int4  # type: ignore[attr-defined]
                    if request.gptq_applies(recipe)
                    else None
                )
                export = RecipeExport(
                    recipe=recipe,
                    argv=tuple(request.argv(recipe, path)),
                    check=sink[0],
                    int4=held.as_dict() if held is not None else None,
                )
            result.exports.append(export)
            result.checks.add(export.check)
            events.check(export.check)
            if export.artifact is not None:
                events.artifact(
                    str(export.artifact),
                    recipe=recipe,
                    bytes=export.artifact_bytes,
                    sha256=export.sha256,
                    gpu_activation=export.gpu_activation,
                    verified=False,
                )
                events.metric(f"{recipe} bytes", export.artifact_bytes, recipe=recipe)
        finished = True
    finally:
        # The GPTQ checkpoint is a float copy of the model, removed when the sweep succeeds, and
        # so is what the store kept for a rerun (`int4_resume.settle`); its report stays beside
        # the recipes. A sweep where a recipe GPTQ serves did not pass leaves the store as it is.
        # A sweep GPTQ served no recipe of leaves the store too: it did not succeed at what the
        # store holds, and clearing it would drop what a failed `int4` run left for its rerun.
        held_int4 = [request._int4, request._int4_tuned]  # type: ignore[attr-defined]
        served = [e for e in result.exports if request.gptq_applies(e.recipe)]
        keep = int4_resume.keeps(
            succeeded=finished
            and bool(served)
            and all(
                e.ok or (tuned_recipe(e.recipe) and int4_resume.declined(held_int4[1]))
                for e in served
            )
        )
        for weights in held_int4:
            if not keep or not (weights is not None and weights.kept):
                int4_gptq.discard_checkpoint(weights)
        int4_resume.settle(
            int4_resume.Store(request.output_dir),
            [entry for w in held_int4 if w is not None for entry in w.kept],
            keep=keep,
        )
        if shadow is not None:
            # Links and one file of this run's own; the links are removed, never followed.
            shutil.rmtree(shadow, ignore_errors=True)
            object.__setattr__(request, "_exporter_model", None)

    _check_conversations(result, request, events)
    _record_sources(result, request, events)

    # A recipe whose definition could not be read never ran, and `not_attempted`
    # is where a reader looks for that. Without this it held only the recipes an
    # early return skipped, so a sweep could carry a recipe that was not
    # attempted and not listed as such.
    result.not_attempted = tuple(e.recipe for e in result.exports if not e.attempted)
    produced = [e.recipe for e in result.exports if e.ok]
    if len(produced) < len(request.recipes):
        missing = [r for r in request.recipes if r not in produced]
        result.limitations.append(
            f"{', '.join(missing)} produced no artifact, so any comparison below is over "
            f"{len(produced)} of the {len(request.recipes)} recipes requested"
        )
    result.comparison = compare_sizes(list(request.recipes), result.exports)
    if isinstance(result.comparison, Uncompared):
        result.limitations.append(result.comparison.reason)

    # Said at the top level, not only in the per-recipe record: a bundle left
    # at F16 runs on CPU and floods `<pad>` on GPU, and the two look the same
    # from every check this stage has.
    upstream = GpuActivationState.DECLARED_UPSTREAM
    other = [e for e in result.succeeded if e.gpu_state is upstream]
    if other:
        named = ", ".join(f"{e.recipe} = {e.gpu_activation}" for e in other)
        result.limitations.append(
            f"{GPU_ACTIVATION_KEY} was already declared and left as found: {named}. "
            "`fp16` reproduces the `<pad>` fault on GPU; `fp32_fp16` is what "
            "--experimental_use_mixed_precision writes and it also changes the graph, so the "
            "bundle is no longer the one the CPU figures describe"
        )
    unset = [e for e in result.succeeded if e.gpu_state is GpuActivationState.UNSET]
    if unset:
        named = ", ".join(f"{e.recipe} ({e.gpu_activation_note})" for e in unset)
        result.limitations.append(
            f"{GPU_ACTIVATION_KEY} could not be written into {named}. On the GPU "
            "backend the runtime will compute activations in F16, which measured on a "
            "Snapdragon Galaxy S24 as `<pad>` floods and wrong tool names on litert-lm 0.16.1 "
            "(3/20 vs 20/20 on CPU, n=20) and as 8/20 replies with no text and no call on "
            "0.18.0. An app that loads these bundles without an activation override gets that "
            "default until they are repacked; "
            "`verify --backend gpu` "
            "passes fp32 itself and can still measure them on a GPU"
        )

    if result.artifacts:
        # Said only where there is an artifact for it to be about: a run that
        # refused before exporting, or exported nothing usable, has none.
        result.limitations.insert(0, NOT_VERIFIED)
    events.stage_finished(
        result.outcome.value,
        exported=len(result.succeeded),
        requested=len(request.recipes),
        verified=False,
    )
    return result
