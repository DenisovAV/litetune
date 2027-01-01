"""`bundle`: the deliverable. A model file on its own is not one.

A bundle is **model + declarations + contract + report**, and the four travel
together because three of them are unrecoverable from the first.

**The contract records the prompt-rendering mode.** This is the field the module
exists for. A tool-calling model is trained against either runtime-rendered
declarations -- the serving runtime applies its own chat template and injects the
tool list -- or application-rendered ones, where the application builds the whole
prompt and the runtime is told not to touch it (`--no-template`, which forces the
runtime's tool list to null). Both modes are in the field simultaneously, the two
prompts differ by the entire declaration block, and **a runtime cannot infer
which one a model expects**: it will render the wrong prompt, the model will
answer fluently, and the answer will be wrong. `evaluate.harness_mismatch`
already refuses to *compare* two measurements taken in different modes; this
records which mode the artifact was built for so the question does not arise at
serving time. An unrecorded mode is `MissingRenderingMode`, never a default --
defaulting it is choosing one of two incompatible calling conventions on the
user's behalf and not telling them.

**A mode is established against versions, not in the abstract.** Which template a
runtime applies is a property of that runtime's release, so the contract carries
the pinned versions the mode was established against. An empty set is refused for
the same reason `envs.StageEnv` refuses an unpinned requirement: a claim that
resolves differently over time is not a record.

**A non-passing run still bundles.** The manifest and the report are written for
a failed, inconclusive or unmeasured run exactly as for a passing one, and they
name which of the three measurement points were not taken. A run that produced no
bundle produces no explanation either, and the explanation is the thing someone
needs at the point they find out something is wrong.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Final, Literal

from litetune import envs, jsonfile, llm_video, owned, structured, wheels
from litetune.checks import Check, CheckSet, Outcome
from litetune.decision_section import (
    METHOD_FRESH_ENGINE,
    SECTION_NAME,
    dart_call,
    payload_bytes,
    remove_section,
    write_section,
)
from litetune.declarations import (
    DeclarationsError,
    canonical_text,
    digest_matches,
    read_declarations,
)
from litetune.events import EventStream
from litetune.manifest import RunManifest, RunStatus
from litetune.metrics import Unavailable
from litetune.models import wire_format_for
from litetune.owned import output_root
from litetune.prompt_mode import PromptMode, parse_prompt_mode
from litetune.storage import hash_bytes, hash_file

logger = logging.getLogger(__name__)

BUNDLE_SCHEMA = "litetune.bundle/1"
CONTRACT_SCHEMA = "litetune.contract/1"

# The three points the README reports, and what each one is for. A bundle that
# is missing one says which, because "the fine-tune gained X" and "the conversion
# cost Y" are separate numbers and a single net figure cannot tell you which
# stage to fix.
MEASUREMENT_POINTS: dict[str, str] = {
    "base_float": (
        "the untuned base model in float, which is what a training gain is measured against"
    ),
    "tuned_float": (
        "the fine-tuned checkpoint in float, which is the float twin of the shipped artifact"
    ),
    "tuned_converted": ("the converted artifact itself, which is what actually runs on the device"),
}

# The run statuses whose decision is given its section: a failed gate or a failed
# harness means the decision was not shown to decide like its reference.
SECTION_STATUSES = frozenset({RunStatus.PASSED, RunStatus.INCONCLUSIVE})

CONTRACT_NAME = "contract.json"
REPORT_NAME = "report.json"
MANIFEST_NAME = "manifest.json"
DECLARATIONS_NAME = "declarations.json"
MODEL_DIR_NAME = "model"
ADAPTER_DIR_NAME = "adapter"

# `bundle` also runs with no verify manifest and no training record, the
# contract given as flags; then there is no run record to assemble it from.
NOT_VERIFIED = (
    "this bundle was assembled from the files and records the bundle stage was given; assembling "
    "it establishes nothing about the model. Read `report.json` for which measurements were taken "
    "and which were not."
)

# Said of `manifest.json` alone. Said of the bundle as a whole, as it was up to
# 0.5.0, it denied the measurements `--verify-manifest` puts in `report.json`.
NO_MANIFEST = (
    f"no run manifest was supplied to the bundle stage, so `{MANIFEST_NAME}` lists no stages and "
    "its status is inconclusive: it does not record which stages produced or measured this model. "
    f"The measurements the bundle stage was given are in `{REPORT_NAME}`"
)


class BundleError(ValueError):
    """The bundle could not be described. Not a statement about any model."""


class ContractError(BundleError):
    """The serving contract is incomplete. The message names the field."""


class MissingRenderingMode(ContractError):
    """No prompt-rendering mode was recorded.

    Separate from `ContractError` so that a caller can catch exactly this: it is
    the one field with no defensible default, because guessing it means guessing
    which of two mutually exclusive calling conventions the model was trained
    for, and the wrong guess is a fluent wrong answer rather than an error.
    """


# ---------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------


def versions_from(*stage_envs: envs.StageEnv) -> dict[str, str]:
    """`{name: version}` from pinned requirements, for `established_against`.

    Reads the *declaration*, which is what is available before anything runs.
    `export.resolve_toolchain` reads the resolved closure from a live
    environment and is strictly better; pass that when a run produced one.
    """
    # The pins that apply to this interpreter, read as pip reads them: a marker
    # is neither part of a version nor a second answer for the same name.
    environment = wheels.marker_environment()
    versions: dict[str, str] = {}
    for env in stage_envs:
        for requirement in env.requirements:
            pinned = wheels.pin(requirement)
            if pinned and wheels.applies(requirement, environment):
                versions[pinned[0]] = pinned[1]
    return versions


class WireConvention(str, Enum):
    """The order a tool declaration's properties are rendered in.

    Two conventions are in the field for the same model. `flutter_gemma` renders
    them in declaration order; the jinja template inside the `.litertlm` renders
    them with `dictsort`. They disagree for 100% of `google/mobile-actions` rows,
    so one bundle presents two different prompts depending on which path a
    consumer takes.

    It is not a stylistic choice. Measured on the base checkpoint twice, on
    disjoint samples with different batching: declaration order scores 0.7266
    against dictsort's 0.7625 (n=640, paired -0.0359 +/-0.0219) and 0.7602
    against 0.7789 (n=1280, paired -0.0187 +/-0.0099). Both resolve, both favour
    dictsort, and the failure is not a reordered call -- argument dicts compare
    without regard to key order -- but a *wrong argument*: given a declaration in
    the order it did not learn, the model returns `email` where the target
    wanted `phone_number`.

    `declarations_sha256` cannot carry this. The same declarations rendered two
    ways hash identically, so without this field a bundle has no way to say
    which one it was trained under, and a consumer no way to match it.
    """

    DECLARATION_ORDER = "declaration_order"
    TEMPLATE_DICTSORT = "template_dictsort"


@dataclass(frozen=True)
class Contract:
    """How this model must be called. Not optional, and not inferable at runtime.

    `prompt_mode` is `PromptMode` rather than a new enum on purpose: the same
    value has to mean the same thing in a measurement (`evaluate.MeasurementPoint`)
    and in a shipped artifact, or a bundle can promise a mode nothing was ever
    measured in.
    """

    prompt_mode: PromptMode
    established_against: Mapping[str, str]
    base_model: str
    base_model_revision: str
    declarations_sha256: str | None = None
    context_length: int | None = None
    stop_tokens: Sequence[str] = ()
    # `None` means unrecorded, not "the usual one". A default here would be a
    # guess costing a measured, resolved 0.019-0.036 exact match when wrong.
    wire_convention: WireConvention | None = None
    notes: Sequence[str] = ()
    # A decision model's section: its name, its payload as written into the
    # `.litertlm`, the payload's digest, and the call an app makes. `None` for
    # every other model.
    decision: Mapping[str, Any] | None = None
    # A structured-output model's section (`structured.bundle_section`): the
    # schema an application holds the answers to, its digest, the scorer, and
    # whether a constrained reply was measured. `None` for every other model,
    # whose contract keeps the keys it always had.
    structured_output: Mapping[str, Any] | None = None
    # How a model trained on video is sent one (`video_section`): its recipe, the text between
    # the frames and what the runtime needs. `None` for every other model, whose contract
    # keeps the keys it always had.
    video: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.prompt_mode is None:
            raise MissingRenderingMode(
                "contract.prompt_mode is required. A runtime cannot infer whether this model "
                "expects the tool declarations to be rendered by the runtime "
                f"({PromptMode.RUNTIME_RENDERED.value}) or to arrive already in the prompt "
                f"({PromptMode.PRERENDERED.value}); both modes are in the field, the two prompts "
                "differ by the whole declaration block, and calling a model in the wrong one "
                "produces a fluent wrong answer rather than an error"
            )
        if not isinstance(self.prompt_mode, PromptMode):
            raise MissingRenderingMode(
                f"contract.prompt_mode must be a PromptMode, got {self.prompt_mode!r}. "
                f"Known modes: {[m.value for m in PromptMode]}"
            )
        if not self.established_against:
            raise ContractError(
                "contract.established_against is empty. Which prompt a runtime renders is a "
                "property of that runtime's release, so a mode recorded against no versions is a "
                "claim that resolves differently over time -- the same failure envs.StageEnv "
                "refuses an unpinned requirement for. Use bundle.versions_from(envs.RUNTIME) or "
                "the resolved closure from the run"
            )
        if not self.base_model or not self.base_model_revision:
            raise ContractError(
                "contract.base_model and contract.base_model_revision are required: a bundle "
                "whose starting weights are unrecorded cannot be reproduced or diffed against a "
                "later one"
            )
        if self.structured_output is not None:
            # The schema an application is handed must hash to the digest beside
            # it; one that does not is another contract than the one measured.
            section = self.structured_output
            schema = section.get("schema") if isinstance(section, Mapping) else None
            try:
                structured.check_schema(schema)
            except structured.SchemaError as exc:
                raise ContractError(f"contract.structured_output: {exc}") from exc
            assert isinstance(schema, dict)
            digest = structured.schema_digest(schema)
            if section.get("schema_sha256") != digest:
                raise ContractError(
                    f"contract.structured_output: the schema hashes to {digest}, and the "
                    f"contract records {section.get('schema_sha256')}"
                )
            # Compared as text: the order of `properties` is the order of the answer.
            form = structured.with_app_schema({"schema": schema})
            if "app_schema" in section and (
                "app_schema" not in form
                or json.dumps(section["app_schema"]) != json.dumps(form["app_schema"])
            ):
                raise ContractError(
                    "contract.structured_output: app_schema is not the form of the schema beside "
                    "it that flutter_edge_ai's ResponseFormat.jsonSchema takes"
                )
        object.__setattr__(self, "established_against", dict(self.established_against))
        object.__setattr__(self, "stop_tokens", tuple(self.stop_tokens))
        object.__setattr__(self, "notes", tuple(self.notes))

    @property
    def runtime_renders_declarations(self) -> bool:
        return self.prompt_mode is PromptMode.RUNTIME_RENDERED

    def prompt_mode_meaning(self) -> str:
        """What the prompt mode asks of the serving runtime, for the task this bundle carries.

        A decision or structured-output model declares no tools, and a sentence about
        rendering tool declarations told its reader about a step that does not exist.
        """
        if not self.runtime_renders_declarations:
            if self.declarations_sha256 is None:
                return (
                    "the application renders the whole prompt, control tokens included, and "
                    "the runtime must not apply a template of its own (litert-lm: --no-template)"
                )
            return (
                "the application renders the declarations into the prompt and the runtime "
                "must not apply a template of its own (litert-lm: --no-template)"
            )
        if self.decision is not None:
            turn = (
                "the serving runtime applies its own chat template to one user turn: the input, "
                "then the decision section's question and one option per line"
            )
            payload = self.decision.get("payload") or {}
            if payload.get("method") == METHOD_FRESH_ENGINE:
                return (
                    f"{turn}; the model answers with the option's id, generated as the contract's "
                    "decision.dart does, and no tools are declared"
                )
            return f"{turn}; the decider scores each option, and no tools are declared"
        if self.structured_output is not None:
            return (
                "the serving runtime applies its own chat template to the conversation; no tools "
                "are declared, and the answer is a JSON value the schema describes"
            )
        if self.declarations_sha256 is None:
            return (
                "the serving runtime applies its own chat template to the conversation; this "
                "bundle declares no tools"
            )
        return (
            "the serving runtime applies its own chat template and renders the tool "
            "declarations into the prompt"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": CONTRACT_SCHEMA,
            "prompt_mode": self.prompt_mode.value,
            "prompt_mode_meaning": self.prompt_mode_meaning(),
            "established_against": dict(self.established_against),
            "base_model": self.base_model,
            "base_model_revision": self.base_model_revision,
            "declarations_sha256": self.declarations_sha256,
            "context_length": self.context_length,
            "stop_tokens": list(self.stop_tokens),
            "wire_convention": (
                self.wire_convention.value if self.wire_convention is not None else None
            ),
            "wire_convention_meaning": (
                {
                    WireConvention.DECLARATION_ORDER: "declaration properties are rendered in the "
                    "order they were declared, as flutter_gemma renders them",
                    WireConvention.TEMPLATE_DICTSORT: "declaration properties are rendered "
                    "case-insensitively sorted by name, as the model's jinja template renders "
                    "them",
                }[self.wire_convention]
                if self.wire_convention is not None
                else "unrecorded: this bundle does not say which property order it was built "
                "under, and the two in the field disagree for every declaration with more than "
                "one property"
            ),
            "notes": list(self.notes),
            "decision": dict(self.decision) if self.decision is not None else None,
            **(
                {"structured_output": dict(self.structured_output)}
                if self.structured_output is not None
                else {}
            ),
            **({"video": dict(self.video)} if self.video is not None else {}),
        }

    @classmethod
    def read(cls, data: Mapping[str, Any]) -> Contract:
        """Build from a mapping -- a config file, a manifest, a CLI namespace.

        A missing or unrecognised `prompt_mode` raises rather than defaulting.
        """
        if not isinstance(data, Mapping):
            raise ContractError(f"contract: expected a mapping, got {type(data).__name__}")
        raw = data.get("prompt_mode")
        if raw is None:
            raise MissingRenderingMode(
                "contract.prompt_mode was not recorded. It has no default: a runtime cannot infer "
                "whether declarations are rendered by it or arrive already in the prompt, and the "
                f"wrong choice is silent. Set it to one of {[m.value for m in PromptMode]}"
            )
        try:
            mode = parse_prompt_mode(raw, "contract")
        except ValueError as exc:
            raise MissingRenderingMode(str(exc)) from exc
        return cls(
            prompt_mode=mode,
            established_against=data.get("established_against") or {},
            base_model=str(data.get("base_model") or ""),
            base_model_revision=str(data.get("base_model_revision") or ""),
            declarations_sha256=data.get("declarations_sha256"),
            context_length=data.get("context_length"),
            stop_tokens=data.get("stop_tokens") or (),
            wire_convention=(
                WireConvention(data["wire_convention"]) if data.get("wire_convention") else None
            ),
            notes=data.get("notes") or (),
            decision=_with_decision_calls(data.get("decision")),
            structured_output=data.get("structured_output"),
            video=data.get("video"),
        )


def _decision_calls(payload: Mapping[str, Any]) -> dict[str, str]:
    """The Dart an app runs the decision with, by its keys in the contract.

    `create_decider` is the key litetune 0.13.3 wrote, for every decision. It stays
    where the call is `createDecider`, for a reader of that contract.
    """
    call = dart_call(dict(payload))
    if payload.get("method") == METHOD_FRESH_ENGINE:
        return {"dart": call}
    return {"dart": call, "create_decider": call}


def _with_decision_calls(decision: Any) -> Any:
    """A contract's decision, its calls written from the payload where it records no `dart`.

    litetune 0.13.3 wrote `create_decider` alone, without the question, and wrote it
    for a `fresh_engine` decision too.
    """
    if not isinstance(decision, Mapping) or "create_decider" not in decision or "dart" in decision:
        return decision
    kept = {key: value for key, value in decision.items() if key != "create_decider"}
    try:
        return {**kept, **_decision_calls(kept["payload"])}
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ContractError(
            f"contract.decision.payload is not a decision litetune wrote: {exc!r}"
        ) from exc


# -- a model trained on video -----------------------------------------------------------------

# What the bundled model is, for what its runtime needs of a video: a `.litertlm` for LiteRT-LM,
# an ONNX folder for onnxruntime-genai, or neither (a checkpoint).
VideoRuntime = Literal["litertlm", "onnx"]

# A frame is a picture to every runtime litetune converts for: the turn the model was trained
# on (`llm_video.VIDEO_TURN_SOURCE`'s `video_turn`) is the recipe's text parts with one image
# part a frame between them, then the question.
VIDEO_FRAMES_AS: Final = (
    "each frame is one image part of the user turn, its picture's bytes as any picture this "
    "model takes, in the order the frames were sampled, with the recipe's text parts between "
    "them (parts) and the question after them (order)"
)

# LiteRT-LM 0.21.0 refuses a `{"type": "video"}` content item for every processor that is not
# given a video expander (`multimodal_processor_helper.cc:219-224`); only its Qwen4 processor
# is, and the `fast_vlm` processor of SmolVLM2's bundles is not
# (`fastvlm_data_processor.cc:46-72`).
VIDEO_LITERTLM: Final = (
    "the bundle's LiteRT-LM processor ({processor}) has no video type: litert-lm 0.21.0 refuses a "
    '{{"type": "video"}} content item for it ("Video input is not supported by this model.", '
    "multimodal_processor_helper.cc:219-224), so a video is sent as its frames, as image parts"
)

# `engine_settings.cc` at v0.21.0: a `max_num_tokens` the caller passes is the session's on
# every backend, the bundle's metadata read only when it passes none (:477). With none, a build
# outside Apple platforms takes the metadata on the GPU only up to 4096 (`#if
# !defined(__APPLE__)`) and above it sizes the session from the prompt the engine is given as a
# hint (:459-470), 4096 when it is given none (:477-495). A video of the recipe's most frames is
# more than 4096 tokens (`models._SMOLVLM2_CACHE_REASON`).
VIDEO_MAX_NUM_TOKENS: Final = (
    "an application that passes max_num_tokens to litert-lm 0.21.0 must pass at least {tokens}: "
    "the value it passes is the session's on every backend, in place of the bundle's {tokens} "
    "(engine_settings.cc:477). One that passes none gets the bundle's {tokens}, except on the "
    "GPU outside Apple platforms, where the runtime takes it only up to 4096 and otherwise sizes "
    "the session from the prompt it was given when the engine was created, 4096 for none "
    "(engine_settings.cc:477-495), so there it must pass {tokens}. Fewer is too few for a video "
    "of the recipe's {frames} frames"
)

VIDEO_ONNX: Final = (
    "onnxruntime-genai is given the turn rendered by the folder's template, one image "
    "placeholder a frame, and the frames as that prompt's images in order (og.Images.open), "
    "all through vision.onnx in one run of at most {bound} pictures, the bound the folder's "
    "convert.json records"
)

# What reading a bundle's LlmMetadata is given: a choice, for a read of the file's header and
# one section, and the environment's provisioning is outside it.
MAX_NUM_TOKENS_TIMEOUT_S: Final = 600


class VideoArtifactError(ContractError):
    """The bundled model does not hold what its video record says it was built for."""


def video_runtime(model: Path | None) -> VideoRuntime | None:
    """What `model` is, for what its runtime needs of a video: a `.litertlm`, an ONNX folder,
    or neither."""
    from litetune.onnx_convert import is_onnx_folder

    if model is None:
        return None
    if model.suffix == ".litertlm":
        return "litertlm"
    return "onnx" if is_onnx_folder(model) else None


def bundle_max_num_tokens(
    artifact: Path, env: envs.StageEnv = envs.RUNTIME, auto_provision: bool = True
) -> int | None:
    """The `max_num_tokens` the `.litertlm` at `artifact` declares in its LlmMetadata, read in
    `env` by verify's own reading (`evaluate.BUNDLE_MAX_NUM_TOKENS_SOURCE`); None where it
    declares none. `VideoArtifactError` where it cannot be read."""
    from litetune.evaluate import BUNDLE_MAX_NUM_TOKENS_SOURCE

    if auto_provision:
        try:
            env.provision()
        except (RuntimeError, OSError) as exc:
            logger.exception("could not provision environment %r", env.name)
            raise VideoArtifactError(
                f"{artifact}: its LlmMetadata could not be read, the {env.name} environment "
                f"could not be provisioned: {exc}"
            ) from exc
    with tempfile.TemporaryDirectory(prefix="litetune-bundle-tokens-") as tmp:
        script = Path(tmp) / "max_num_tokens.py"
        answer = Path(tmp) / "max_num_tokens.json"
        script.write_text(
            "import json\nimport sys\n"
            + BUNDLE_MAX_NUM_TOKENS_SOURCE
            + "\n\nwith open(sys.argv[2], 'w', encoding='utf-8') as out:\n"
            "    json.dump({'max_num_tokens': bundle_max_num_tokens(sys.argv[1])}, out)\n",
            encoding="utf-8",
        )
        try:
            proc = env.run(
                ["python", str(script), str(Path(artifact).absolute()), str(answer)],
                timeout=MAX_NUM_TOKENS_TIMEOUT_S,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.exception("could not read the LlmMetadata of %s", artifact)
            raise VideoArtifactError(
                f"{artifact}: its LlmMetadata could not be read: {type(exc).__name__}: {exc}"
            ) from exc
        if proc.returncode != 0 or not answer.is_file():
            last = next(
                (ln for ln in reversed((proc.stderr or "").splitlines()) if ln.strip()),
                "no stderr",
            )
            raise VideoArtifactError(
                f"{artifact}: its LlmMetadata could not be read: the reading exited "
                f"{proc.returncode}: {envs.redact_text(last)}"
            )
        try:
            read = json.loads(answer.read_text(encoding="utf-8")).get("max_num_tokens")
        except (OSError, ValueError, AttributeError) as exc:
            raise VideoArtifactError(
                f"{artifact}: its LlmMetadata's reading could not be read: {exc}"
            ) from exc
    if read is not None and (not isinstance(read, int) or isinstance(read, bool)):
        raise VideoArtifactError(f"{artifact}: its LlmMetadata's reading gave {read!r}")
    return read


def video_section(
    record: Any,
    base_model: str,
    model: Path | None,
    read_max_num_tokens: Callable[[Path], int | None] | None = None,
) -> dict[str, Any] | None:
    """The contract's `video` block for a model `tune` trained on rows with a video, read from
    its training record's `video` (`llm_video.RECORD_KEY`), or None where the record has none.

    Held to the video spec of `base_model` as `convert` and `verify` hold it
    (`llm_video.record_problem`): a record of another recipe, or for a model litetune does not
    train on video, is a `ContractError`, since an application would be told to sample and
    render frames this model was not trained on. `model` is the bundled model
    (`video_runtime`): what LiteRT-LM or onnxruntime-genai needs of a video is said for it, from
    the artifact itself, and nothing for a checkpoint. A `.litertlm` whose LlmMetadata
    `max_num_tokens` (`read_max_num_tokens`, `bundle_max_num_tokens` unless given) is not the
    spec's `cache_length`, and an ONNX folder
    whose convert.json does not record its vision graph taking the spec's `max_frames` in one
    run (`onnx_convert.folder_frames_problem`), are a `VideoArtifactError`: the contract would
    promise a video the artifact cannot hold.
    """
    if record is None:
        return None
    runtime = video_runtime(model)
    spec = llm_video.video_spec_named(base_model)
    if spec is None:
        raise ContractError(
            f"the training record says the model was trained on video, and --base-model "
            f"{base_model} is not {llm_video.video_models()}, the models litetune trains on video"
        )
    problem = llm_video.record_problem(record, spec)
    if problem is not None:
        raise ContractError(f"the training record's video: {problem}")
    grammar = llm_video.PARTS_GRAMMAR[spec.recipe]
    section: dict[str, Any] = {
        "recipe": spec.recipe,
        "revision": spec.revision,
        "sampling": dict(spec.sampling),
        "max_frames": spec.max_frames,
        "order": spec.order,
        "frame_tokens": spec.picture.vision_tokens,
        "frames_as": "image parts",
        "frames_as_meaning": VIDEO_FRAMES_AS,
        "parts": dict(grammar),
        "trained_frames": dict(record["frames"]),
    }
    if runtime == "litertlm" and model is not None:
        tokens = (read_max_num_tokens or bundle_max_num_tokens)(model)
        if tokens != spec.cache_length:
            raise VideoArtifactError(
                f"{model} holds a session to max_num_tokens {tokens} in its LlmMetadata, where "
                f"{spec.model}'s video ({spec.recipe}, up to {spec.max_frames} frames) is built "
                f"for {spec.cache_length}: the contract would promise a video the bundle cannot "
                "hold. Convert the checkpoint again with this litetune"
            )
        section["runtime"] = VIDEO_LITERTLM.format(processor=spec.picture.bundle_model_type)
        section["context_length"] = tokens
        section["max_num_tokens"] = VIDEO_MAX_NUM_TOKENS.format(
            tokens=tokens, frames=spec.max_frames
        )
    elif runtime == "onnx" and model is not None:
        from litetune.onnx_convert import folder_vision_batch, onnx_folder

        folder = onnx_folder(model)
        if folder is None:
            raise VideoArtifactError(f"{model} is not an ONNX folder onnxruntime-genai loads")
        try:
            bound = folder_vision_batch(folder, spec.max_frames)
        except ValueError as exc:
            raise VideoArtifactError(
                f"{model}: {exc}; the contract would promise a video of {spec.max_frames} "
                "frames the folder is not shown to take"
            ) from exc
        section["runtime"] = VIDEO_ONNX.format(bound=bound)
    return section


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BundleRequest:
    """One deliverable.

    `status` is the run's status, carried in rather than derived: bundling is
    the last stage and it cannot re-measure anything, so a bundle that decided
    its own verdict would be deciding it from the fact that files were copied.
    """

    output_dir: Path
    model: Path
    # `None` only for a decision model, which calls no tools.
    declarations: Path | None
    contract: Contract
    # The LoRA weights, when the run produced them. Optional because a full
    # fine-tune has none -- not because they are optional to keep.
    #
    # `merge_and_unload()` is one-way: once the adapter is folded into the base
    # weights there is no way back to it, and the merged checkpoint is what
    # `convert` is pointed at. An adapter that stays in the training output
    # directory is an artifact of a directory someone will delete, so the
    # deliverable carries it or it is gone.
    adapter: Path | None = None
    status: RunStatus = RunStatus.INCONCLUSIVE
    # Point name -> whatever the measurement stage recorded. Absent points are
    # reported by name in the report; see `MEASUREMENT_POINTS`.
    measurements: Mapping[str, Any] = field(default_factory=dict)
    attribution: Mapping[str, Any] = field(default_factory=dict)
    manifest: RunManifest | None = None
    limitations: Sequence[str] = ()
    # A decision model's `litetune.decision` section payload, as `verify` wrote
    # it into its manifest. It is written into the bundled `.litertlm`, in the
    # environment that holds litert-lm-builder.
    decision: Mapping[str, Any] | None = None
    section_env: envs.StageEnv = envs.EXPORT
    auto_provision: bool = True
    # The sha256 of the `.litertlm` `verify` measured, from its manifest. The
    # section goes into that file or into none.
    verified_sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", output_root(self.output_dir))
        object.__setattr__(self, "model", Path(self.model))
        # `getattr`: a test double may stand in for the contract here.
        structured_output = getattr(self.contract, "structured_output", None) is not None
        if self.declarations is None and self.decision is None and not structured_output:
            raise BundleError(
                "a bundle needs the tool declarations its model is called with, or, for a "
                "decision model, the decision section verify measured, or, for a "
                "structured-output model, the schema verify measured against"
            )
        if structured_output and (self.declarations is not None or self.decision is not None):
            raise BundleError(
                "a structured-output model answers with a JSON value its schema describes, so "
                "its bundle carries the schema and no declarations or decision section"
            )
        if self.decision is not None and not self.decision:
            raise BundleError(
                "the decision section is empty; a decision model's bundle carries the payload "
                "verify wrote into its manifest, or nothing"
            )
        if self.declarations is not None and self.decision is not None:
            raise BundleError(
                "a decision model answers with the id of an option and calls no tools, so a "
                "bundle carries a decision section or declarations, not both"
            )
        if self.declarations is not None:
            object.__setattr__(self, "declarations", Path(self.declarations))
        if self.adapter is not None:
            # The one path field that was left out, four lines from its siblings.
            # A `str` reached `build_bundle` and raised `AttributeError` from
            # `.exists()`, breaking the "never raises for a missing input"
            # contract this module states.
            object.__setattr__(self, "adapter", Path(self.adapter))
        object.__setattr__(self, "measurements", dict(self.measurements))
        object.__setattr__(self, "attribution", dict(self.attribution))
        object.__setattr__(self, "limitations", tuple(self.limitations))
        unknown = sorted(set(self.measurements) - set(MEASUREMENT_POINTS))
        if unknown:
            raise BundleError(
                f"unknown measurement point(s) {unknown}; known points are "
                f"{sorted(MEASUREMENT_POINTS)}. A point under a name nothing else uses is a "
                "measurement no report will find"
            )


@dataclass(frozen=True)
class Member:
    """One file in the bundle, identified by its content."""

    name: str
    path: Path
    bytes: int
    content_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "bytes": self.bytes,
            "content_sha256": self.content_sha256,
        }


@dataclass
class BundleResult:
    """What was packaged, and what the package does not establish."""

    request: BundleRequest
    # Packaging only: is every required member in the bundle. Deliberately does
    # not include measurement coverage -- "the run measured two of three points"
    # is a fact about the run, and folding it in here would make an incomplete
    # measurement read as a bundle litetune could not assemble, overwriting a
    # perfectly good `failed_gate` with `failed_harness`.
    checks: CheckSet
    # ... which is recorded here instead, three-valued and reported in full.
    coverage: Check | None = None
    # A decision model's section that verify's status withholds. Also a fact
    # about the run, kept out of `checks` for the same reason: a decision that
    # failed its gate carries that `failed_gate`, not a `failed_harness` that
    # says litetune could not assemble the bundle.
    withheld_section: Check | None = None
    members: list[Member] = field(default_factory=list)
    missing_measurements: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    report_path: Path | None = None
    manifest_path: Path | None = None

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    @property
    def complete(self) -> bool:
        """Whether every required member is present. Not a claim about quality."""
        return self.outcome is Outcome.PASSED

    @property
    def verified(self) -> bool:
        """Always False. A property, not a field: packaging measures nothing."""
        return False

    @property
    def status(self) -> RunStatus:
        """The run's status, downgraded if the bundle itself is incomplete.

        An incomplete bundle is `failed_harness`, not `failed`: litetune could
        not assemble the deliverable, which says nothing about the model in it.
        """
        if self.outcome is Outcome.PASSED:
            return self.request.status
        return RunStatus.FAILED_HARNESS

    def limitation(self, text: str) -> None:
        if text not in self.limitations:
            self.limitations.append(text)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": BUNDLE_SCHEMA,
            "verified": False,
            "unverified_reason": NOT_VERIFIED,
            "status": self.status.value,
            "outcome": self.outcome.value,
            "complete": self.complete,
            "contract": self.request.contract.as_dict(),
            "members": [m.as_dict() for m in self.members],
            "measurements": dict(self.request.measurements),
            "measurements_not_made": [
                {"point": name, "reason": MEASUREMENT_POINTS[name]}
                for name in self.missing_measurements
            ],
            "measurement_coverage": self.coverage.as_dict() if self.coverage else None,
            "withheld_section": (
                self.withheld_section.as_dict() if self.withheld_section else None
            ),
            "attribution": dict(self.request.attribution),
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            # Only once the section is in the file: a model without it is an
            # ordinary chat model, which createDecider refuses.
            "use": (
                {"dart": self.request.contract.decision["dart"]}
                if self.request.contract.decision is not None
                else None
            ),
        }


# ---------------------------------------------------------------------------
# Building it
# ---------------------------------------------------------------------------


def _clear(path: Path) -> None:
    """Remove a scratch path, and say so if anything is left behind.

    `ignore_errors=True` alone was the one place in this package where a failure
    was swallowed with no record -- inside the function that had just been
    rewritten from an invariant, which undercuts the argument the rewrite makes.
    A leftover here is not data loss (the invariant covers that); it is a
    surprise for the *next* run, which is exactly the kind of thing that should
    be in the log when that run fails.
    """
    if path.is_symlink():
        # Before `exists()`, which is False for a dangling one, and before
        # `is_dir()`, which is True for a symlink *to* a directory -- where
        # `rmtree` refuses and leaves the link in place. Removing the link
        # never touches its target.
        path.unlink(missing_ok=True)
    elif not path.exists():
        return
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        # A previous bundle whose model was a single file named `model`.
        path.unlink(missing_ok=True)
    if path.exists():
        logger.warning("could not remove %s; a later bundle in this directory may fail on it", path)


def _replace_directory(source: Path, destination: Path, what: str) -> Path:
    """Put `source` at `destination`, replacing whatever is there. Never loses either.

    Replace, never merge: `dirs_exist_ok=True` over a previous bundle left files
    the new tree no longer has, and `_directory_members` then hashed them and
    reported them as members of this one -- a manifest accurate about content
    that never existed.

    The obvious way to write that replace is to remove the destination and then
    copy, and it deletes the source whenever the two overlap. That has to be
    refused in *both* directions: a first attempt rejected
    `--model ./b/model --output-dir ./b` and still accepted
    `--model ./b --output-dir ./b`, which destroyed `./b/model` just the same.
    Rebuilding a bundle in place is a plausible command; losing the checkpoint
    to it is data loss, not a bad error message.

    The invariant, stated before the code because three attempts at this were
    written to fit a reproduction instead and each one lost data:

      at every moment the tree exists in at least one of `destination`,
      `previous` or `source`, and nothing is removed until a copy is known to
      be somewhere else.

    From that, everything follows: `staging` may be discarded whenever (it is a
    copy of `source`, which still exists); `previous` may be discarded only
    after the swap has succeeded; and the overlap check exists because `source`
    and `destination` being the same directory makes the first clause
    unsatisfiable.

    This is a function and not a paragraph of advice because it was a paragraph
    of advice: `_copy_adapter` was written twelve lines below the comment above
    and did `_clear` then `copytree`, so bundling a LoRA run's own output
    directory deleted the adapter and then reported that it "could not be
    copied". A safe replace has to be the thing you call, not the thing you
    read.
    """
    resolved_source = source.resolve()
    resolved_destination = destination.resolve()
    if (
        resolved_source == resolved_destination
        or resolved_destination in resolved_source.parents
        or resolved_source in resolved_destination.parents
    ):
        raise BundleError(
            f"the {what} at {source} overlaps the bundle directory it would be copied into "
            f"({destination}); name a source outside --output-dir"
        )

    # The pid in the names is not decoration: a fixed staging path is shared
    # state, and a second writer starting mid-copy would remove the first one's
    # tree.
    # Folders of this run's own (`mkdtemp`), so nothing another run or a user left at a
    # fixed scratch name is cleared or written through.
    parent = destination.parent
    incoming = Path(tempfile.mkdtemp(prefix=f".{destination.name}.incoming.", dir=parent))
    aside = Path(tempfile.mkdtemp(prefix=f".{destination.name}.previous.", dir=parent))
    staging = incoming / "tree"
    previous = aside / "tree"
    try:
        shutil.copytree(source, staging)
        _expect(
            {
                destination / path.relative_to(staging): path
                for path in staging.rglob("*")
                if path.is_file()
            }
        )
        moved_aside = False
        if destination.exists():
            destination.rename(previous)
            moved_aside = True
        try:
            staging.rename(destination)
        except OSError:
            if moved_aside:
                try:
                    previous.rename(destination)
                except OSError as restore_failed:
                    # Both renames failed. The tree is still on disk and the
                    # only thing that must not happen now is the operator not
                    # being told where -- so this path returns without touching
                    # `previous`.
                    raise BundleError(
                        f"could not install the new {what} at {destination}, and could not "
                        f"restore the previous one; it is intact at {previous} and must be "
                        "moved back by hand"
                    ) from restore_failed
            raise
        # Only now is the old copy redundant. A `finally` that removed it
        # unconditionally deleted the directory the message above had just told
        # the operator to recover by hand.
        if moved_aside:
            _clear(previous)
        _clear(aside)
    finally:
        _clear(incoming)
    return destination


def _copy_model(
    source: Path, output_dir: Path, prepare: Callable[[Path], None] | None = None
) -> Path:
    """Copy the artifact in, whether it is one `.litertlm` file or a checkpoint.

    The bundle owns its copy. A bundle that points at a path outside itself is
    an artifact whose model can be replaced without changing the bundle, which
    is the location-versus-content confusion `storage.py` exists to prevent.
    """
    if source.is_dir():
        return _replace_directory(source, output_dir / MODEL_DIR_NAME, "model")
    # A single-file artifact keeps its own name, so rebuilding a bundle with a
    # differently-named model left the previous one beside the new one -- in the
    # directory, absent from `report.json`'s member list. The directory branch
    # above replaces; this one has to as well, and it can only know what to
    # replace by reading what the last build recorded.
    destination = output_dir / source.name
    # Copy first, then remove: the same invariant the directory branch above
    # spells out. Removing the recorded model before the copy meant a failure
    # partway -- a full disk, a source that vanished -- left the bundle without
    # the old artifact and without the new one. `prepare` changes the staged copy
    # (a decision section) before it is put in place, so what is recorded as about
    # to be there is what then is.

    def write(staged: Path) -> None:
        shutil.copyfile(source, staged)
        if prepare is not None:
            prepare(staged)

    _replace_member(destination, write)
    return destination


def _replace_member(destination: Path, write: Any) -> None:
    """Put a new file at `destination` by renaming one into place, never writing through it.

    A link at the path -- symbolic or hard, planted or left by a previous
    bundle -- would have a write follow it to a file outside --output-dir;
    `os.replace` swaps the directory entry and leaves whatever it pointed at
    alone. `write` fills the new file, created fresh beside the destination.
    """
    handle, staging = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=destination.suffix
    )
    os.close(handle)
    try:
        write(Path(staging))
        # `mkstemp` makes the file private; a member gets the mode a plain
        # write would have given it, as every bundle before this did.
        mask = os.umask(0)
        os.umask(mask)
        os.chmod(staging, 0o666 & ~mask)
        _expect({destination: Path(staging)})
        os.replace(staging, destination)
    except BaseException:
        Path(staging).unlink(missing_ok=True)
        raise


def _write_member(destination: Path, text: str) -> None:
    # `newline=""` writes the `\n` this text already carries and nothing else.
    # Without it Python translates to `os.linesep` on Windows, and the shipped
    # `declarations.json` then holds CRLF while `contract.declarations_sha256`
    # is the digest of the LF text the contract was built from -- two digests
    # for one file, in a bundle that reports `passed`. Every member here is
    # canonical text whose bytes a reader is invited to hash.
    _replace_member(
        destination,
        lambda staging: staging.write_text(text, encoding="utf-8", newline=""),
    )


def _copy_member(source: Path, destination: Path) -> None:
    _replace_member(destination, lambda staging: shutil.copyfile(source, staging))


# ---------------------------------------------------------------------------
# What in --output-dir is the bundle's own
# ---------------------------------------------------------------------------

# The record of every file the last bundle in a folder wrote, with its sha256, and of the
# files a bundle was putting in place when it stopped (`owned.OwnedRecord`, the record
# every stage keeps).
OWNED_MARKER = ".litetune-bundle-run"

# The record of the build under way, for the functions that put a member in place: each
# records its new digest as pending first (`_expect`).
_LEDGER: contextvars.ContextVar[tuple[owned.OwnedRecord, Path] | None] = contextvars.ContextVar(
    "bundle_ledger", default=None
)


def _expect(files: Mapping[Path, Path]) -> None:
    """Record each staged file's digest as pending for the destination it is about to
    replace, when a build is recording (`_LEDGER`)."""
    active = _LEDGER.get()
    if active is None:
        return
    ledger, root = active
    for destination in files:
        # Right before the move, not only when the folder was claimed: nothing on the way
        # from --output-dir to the destination is a link or a file.
        owned.check_owned(root.absolute(), destination.absolute())
    ledger.expect(
        {
            destination.absolute().relative_to(root.absolute()).as_posix(): (
                owned.sha256_of(staged)
            )
            for destination, staged in files.items()
        }
    )


def _lstat_mode(path: Path) -> int | None:
    try:
        return path.lstat().st_mode
    except FileNotFoundError:
        return None


def _planned_names(request: BundleRequest) -> list[str]:
    """Every name, relative to --output-dir, this bundle writes."""
    names = [CONTRACT_NAME, MANIFEST_NAME, REPORT_NAME]
    if request.declarations is not None:
        names.append(DECLARATIONS_NAME)
    for source, folder in ((request.model, MODEL_DIR_NAME), (request.adapter, ADAPTER_DIR_NAME)):
        if source is None or not source.exists():
            continue
        if source.is_dir():
            names += [
                f"{folder}/{path.relative_to(source).as_posix()}"
                for path in sorted(source.rglob("*"))
                if path.is_file()
            ]
        else:
            names.append(source.name)
    return names


def _foreign(output_dir: Path, ledger: owned.OwnedRecord, names: list[str]) -> list[str]:
    """Each name among `names` and the record's at which something not this bundle's is found,
    with what it is (`OwnedRecord.owns`). A folder the bundle replaces whole (`model/`,
    `adapter/`) must hold nothing else, since replacing it removes what it holds."""
    found: list[str] = []
    for name in sorted(set(names) | ledger.names):
        parts = name.split("/")
        blocked = False
        for depth in range(1, len(parts)):
            ancestor = "/".join(parts[:depth])
            mode = _lstat_mode(output_dir / ancestor)
            if mode is None or stat.S_ISDIR(mode):
                continue
            if not ledger.owns(ancestor):
                found.append(f"{ancestor} ({'a link' if stat.S_ISLNK(mode) else 'not a folder'})")
            blocked = True
            break
        if blocked:
            continue
        mode = _lstat_mode(output_dir / name)
        if mode is None or ledger.owns(name):
            continue
        what = (
            "a link"
            if stat.S_ISLNK(mode)
            else "a folder"
            if stat.S_ISDIR(mode)
            else "not one this bundle recorded"
            if name not in ledger.names
            else "changed since this bundle wrote it"
        )
        found.append(f"{name} ({what})")
    for folder in (MODEL_DIR_NAME, ADAPTER_DIR_NAME):
        root = output_dir / folder
        mode = _lstat_mode(root)
        if mode is None or not stat.S_ISDIR(mode):
            continue
        for path in sorted(root.rglob("*")):
            name = path.relative_to(output_dir).as_posix()
            kind = _lstat_mode(path)
            if kind is not None and stat.S_ISDIR(kind):
                continue
            if not ledger.owns(name):
                found.append(f"{name} ({'a link' if path.is_symlink() else 'not this bundle'})")
    return sorted(set(found))


def _inputs_inside(request: BundleRequest) -> list[str]:
    """The inputs of this build that lie in --output-dir: the model, the adapter or the
    declarations. A rebuild there replaces or removes the bundle's own files, and one of them
    may be the very input it is reading."""
    root = request.output_dir.resolve()
    inside = []
    for flag, source in (
        ("--model", request.model),
        ("--adapter", request.adapter),
        ("--declarations", request.declarations),
    ):
        if source is None:
            continue
        resolved = source.resolve()
        if resolved == root or root in resolved.parents:
            inside.append(f"{flag} {source}")
    return inside


def _claim_output(request: BundleRequest) -> owned.OwnedRecord:
    """The previous bundle's record in --output-dir, after refusing a folder in which this one
    would replace or remove anything that is not its own, or that holds one of its inputs.
    Nothing is written before this."""
    root = request.output_dir
    mode = _lstat_mode(root)
    if mode is not None and not stat.S_ISDIR(mode):
        raise BundleError(f"{root} exists and is not a folder; name a new or existing folder")
    inside = _inputs_inside(request)
    if inside:
        raise BundleError(
            f"{', '.join(inside)} lie(s) inside --output-dir {root}, which a rebuild there could "
            "replace or remove while reading it; bundle into another folder"
        )
    try:
        ledger = owned.OwnedRecord.read(root, OWNED_MARKER)
    except owned.RecordRefused as exc:
        raise BundleError(str(exc)) from exc
    if mode is None:
        return ledger
    found = _foreign(root, ledger, _planned_names(request))
    if found:
        more = f" and {len(found) - 5} more" if len(found) > 5 else ""
        raise BundleError(
            f"{root} holds {', '.join(found[:5])}{more} where this bundle would write or remove a "
            f"file of its own, and {OWNED_MARKER} does not record them as a bundle's. Move them "
            "away, or name another --output-dir"
        )
    return ledger


def _remove_previous(output_dir: Path, ledger: owned.OwnedRecord, kept: set[str]) -> list[str]:
    """Remove the previous bundle's files this one did not write again, while each is still
    its own (`OwnedRecord.owns`), then the folders that leaves empty. Returns what was left
    because it no longer was."""
    left: list[str] = []
    for name in sorted(ledger.names - kept):
        path = output_dir / name
        if _lstat_mode(path) is None:
            continue
        if ledger.owns(name):
            path.unlink()
            parent = path.parent
            while parent != output_dir and parent.is_dir() and not parent.is_symlink():
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
        else:
            left.append(name)
    return left


def _directory_members(name: str, directory: Path) -> list[Member]:
    return [
        Member(
            name=f"{name}/{path.relative_to(directory).as_posix()}",
            path=path,
            bytes=path.stat().st_size,
            content_sha256=hash_file(path),
        )
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    ]


def _member(name: str, path: Path) -> Member:
    return Member(
        name=name,
        path=path,
        bytes=path.stat().st_size,
        content_sha256=hash_file(path),
    )


def _bundle_manifest(request: BundleRequest, result: BundleResult) -> RunManifest:
    """The manifest that ships. Synthesised when the run did not supply one."""
    if request.manifest is not None:
        return request.manifest
    result.limitation(NO_MANIFEST)
    return RunManifest(
        run_id=f"bundle-{request.output_dir.name}",
        spec_hash=Unavailable(NO_MANIFEST),
        scope="stage",
        spec=Unavailable(NO_MANIFEST),
        limitations=[NO_MANIFEST],
    )


def _sorted_keys(value: Any) -> Any:
    """`value` with every mapping's keys sorted, as `sort_keys=True` writes it -- but a schema.

    A structured-output schema, and its `app_schema`, keeps its key order: its `properties` order is
    the order the model writes its answer in, and its digest is taken over that
    order (`structured.schema_digest`). Sorted, the shipped schema would hash to
    another digest than the one beside it, and an application handing it to
    the runtime would constrain the answer to an order it was not trained in.
    """
    if isinstance(value, Mapping):
        return {
            str(k): (
                {
                    kk: vv if kk in ("schema", "app_schema") else _sorted_keys(vv)
                    for kk, vv in sorted(value[k].items())
                }
                if k == "structured_output" and isinstance(value[k], Mapping)
                else _sorted_keys(value[k])
            )
            for k in sorted(value, key=str)
        }
    if isinstance(value, list | tuple):
        return [_sorted_keys(v) for v in value]
    return value


def build_bundle(request: BundleRequest, events: EventStream | None = None) -> BundleResult:
    """Assemble the deliverable. Writes a report and a manifest whatever happened.

    Never raises for a missing input: a model file that is not there is recorded
    as a failed check and the bundle is still written, because the run that went
    wrong is exactly the one whose explanation someone needs.

    It does raise `BundleError` for a request it will not carry out at all -- a
    model path overlapping the output directory, or a swap it could neither
    finish nor undo. Those are refusals rather than findings: there is no
    bundle to describe, and in the second case the message names where the
    checkpoint survived.
    """
    if request.contract.decision is not None:
        # The bundle writes this field itself, from the section it wrote; one
        # supplied on input would be shipped as if it had been.
        raise BundleError(
            "the contract already holds a decision section; the bundle records the section it "
            "writes, so pass the decision payload in the request and leave contract.decision unset"
        )
    events = events or EventStream(echo_json=False)
    events.stage_started(
        "bundle",
        output_dir=str(request.output_dir),
        prompt_mode=request.contract.prompt_mode.value,
    )
    result = BundleResult(
        request=request, checks=CheckSet(name=f"bundle:{request.output_dir.name}")
    )
    result.limitation(NOT_VERIFIED)
    for text in request.limitations:
        result.limitation(text)

    # Before anything is written: a folder holding, where this bundle writes or removes,
    # anything its own record does not name with those bytes is refused, naming the paths.
    ledger = _claim_output(request)
    request.output_dir.mkdir(parents=True, exist_ok=True)
    recording = _LEDGER.set((ledger, request.output_dir))
    try:
        try:
            return _build(request, result, ledger, events)
        except OSError as exc:
            # A write that failed after members may already have been replaced: the
            # folder must not keep the previous build's report, which would describe
            # bytes no longer there (`_written_part_way`).
            return _written_part_way(request, result, ledger, events, exc)
    finally:
        _LEDGER.reset(recording)


# The check a build that stopped writing part way records, so its status is
# `failed_harness`: litetune could not assemble the bundle.
WRITTEN_CHECK = "bundle written"


def _written_part_way(
    request: BundleRequest,
    result: BundleResult,
    ledger: owned.OwnedRecord,
    events: EventStream,
    exc: OSError,
) -> BundleResult:
    """End a build whose writing failed: an honest report in place of the previous one,
    and a record of what of the bundle's own is on disk now, so a rebuild can run.

    The report says the build failed, names the error and lists the members that were
    written before it. When it cannot be written either, a `report.json` that is the
    bundle's own (by its record) is removed rather than left to describe another build.
    """
    logger.exception("writing the bundle into %s failed part way", request.output_dir)
    written = Check.unchecked(
        WRITTEN_CHECK,
        f"writing the bundle into {request.output_dir} failed part way "
        f"({type(exc).__name__}: {exc}); the members listed were written before it, and "
        "anything else there is the previous bundle's or nothing. Fix the cause and bundle "
        "again",
        observed={"output_dir": str(request.output_dir), "error": str(exc)},
    )
    result.checks.add(written)
    events.check(written)
    report_path = request.output_dir / REPORT_NAME
    result.members = [m for m in result.members if m.name != REPORT_NAME]
    try:
        _write_member(
            report_path, json.dumps(_sorted_keys(result.as_dict()), indent=2, default=str)
        )
        result.report_path = report_path
        result.members.append(_member(REPORT_NAME, report_path))
    except OSError:
        logger.exception("could not write the failure report to %s", report_path)
        try:
            if ledger.owns(REPORT_NAME):
                report_path.unlink()
        except OSError:
            logger.exception("could not remove the previous report %s", report_path)
    # What of the bundle's own is on disk now: this build's members with the bytes it
    # wrote, and the previous build's files it did not get to, each still owned.
    this_build = {m.name: m.content_sha256.split(":", 1)[-1] for m in result.members}
    on_disk = {
        name: owned.sha256_of(request.output_dir / name)
        for name in sorted(ledger.names | set(this_build))
        if ledger.owns(name, this_build)
    }
    try:
        ledger.settle(on_disk, replace_all=True)
    except OSError:
        logger.exception("could not record the bundle's files in %s", request.output_dir)
    events.stage_finished(
        result.status.value,
        complete=False,
        members=len(result.members),
        missing_measurements=len(result.missing_measurements),
        verified=False,
    )
    return result


def _build(
    request: BundleRequest,
    result: BundleResult,
    ledger: owned.OwnedRecord,
    events: EventStream,
) -> BundleResult:
    # -- the model ---------------------------------------------------------
    copied: Path | None = None
    model_check: Check
    decided: dict[str, tuple[Check | None, Check | None]] = {}
    if not request.model.exists():
        model_check = Check.failed(
            "model included",
            f"{request.model} does not exist, so the bundle has no model in it",
            observed={"model": str(request.model)},
        )
    else:
        try:
            copied = _copy_model(
                request.model,
                request.output_dir,
                prepare=_section_preparer(request, events, decided)
                if request.decision is not None and request.model.is_file()
                else None,
            )
        except (OSError, shutil.Error) as exc:
            logger.exception("could not copy the model into %s", request.output_dir)
            model_check = Check.failed(
                "model included",
                f"the model at {request.model} could not be copied into the bundle: "
                f"{type(exc).__name__}: {exc}",
                observed={"model": str(request.model)},
            )
    # A decision model's section goes into the bundled copy before the copy is
    # recorded, so the member and the check below name the bytes that ship, in
    # the event stream and in `report.json` alike. Into the copy, never the
    # caller's file: the question, the trained options and the calibration travel
    # inside the `.litertlm`, where flutter_edge_ai's `createDecider` reads
    # them. When verify's status withholds the section, any
    # section the file already carries is taken out instead.
    section_check: Check | None = None
    withheld: Check | None = None
    if request.decision is not None:
        if "model" in decided:
            # Decided on the staged copy, before it was put in place (`_section_preparer`).
            section_check, withheld = decided["model"]
        else:
            section_check = _section_target(request, copied)
    if copied is not None:
        members = (
            _directory_members(MODEL_DIR_NAME, copied)
            if copied.is_dir()
            else [_member(copied.name, copied)]
        )
        result.members.extend(members)
        total = sum(m.bytes for m in members)
        # Only a section that was written is in the file; the words are about
        # the bytes counted here.
        with_section = (
            ", with the decision section"
            if section_check is not None and section_check.outcome is Outcome.PASSED
            else ""
        )
        model_check = Check.passed(
            "model included",
            f"{len(members)} file(s), {total:,} bytes at {copied}{with_section}",
            observed={"files": len(members), "bytes": total},
        )
    result.checks.add(model_check)
    events.check(model_check)

    # -- the adapter, when the run produced one ----------------------------
    # `merge_and_unload()` is one-way. The merged checkpoint is what `convert`
    # is pointed at, and nothing recovers the adapter from it, so a deliverable
    # that leaves the LoRA weights in a training directory is a deliverable that
    # loses them the first time someone cleans up.
    #
    # **After the model copy, not before.** `_copy_model` clears every member the
    # last build recorded except the one it is writing, and the adapter is such a
    # member -- so a rebuild removes the old adapter and this re-copies it. Run
    # the other way round, this would copy an adapter and then delete it.
    # `test_a_rebuild_without_an_adapter_removes_the_previous_one` fails if the
    # two are ever swapped.
    adapter_check = _copy_adapter(request, result)
    if adapter_check is not None:
        result.checks.add(adapter_check)
        events.check(adapter_check)

    # -- a decision model's section ---------------------------------------
    # Written or withheld above, before the model was recorded; reported here.
    if withheld is not None:
        # Recorded and emitted, but kept out of `result.checks`: see `BundleResult`.
        result.withheld_section = withheld
        result.limitation(
            f"the shipped .litertlm carries no {SECTION_NAME} section, because verify's status "
            f"is {request.status.value}: an app sees an ordinary chat model"
        )
        events.check(withheld)
    if section_check is not None:
        if section_check.outcome is Outcome.PASSED and section_check.observed:
            request = replace(
                request,
                contract=replace(request.contract, decision=section_check.observed["contract"]),
            )
            result.request = request
            result.limitation(
                "the shipped .litertlm is the file verify measured with one section added, "
                f"{SECTION_NAME}, which the LLM runtime does not map; its scores were not measured "
                "again on the shipped bytes"
            )
        result.checks.add(section_check)
        events.check(section_check)

    # -- the declarations --------------------------------------------------
    # Shipped with the model because they are half of the calling convention:
    # the same weights against a different tool list are a different model from
    # the caller's point of view, and the contract's prompt mode is only
    # meaningful with respect to a specific set of declarations. A decision
    # model has none: it answers with an option id.
    declarations_check = (
        _copy_declarations(request, result, request.declarations)
        if request.declarations is not None
        else None
    )
    if declarations_check is not None:
        result.checks.add(declarations_check)
        events.check(declarations_check)

    # -- the contract ------------------------------------------------------
    # Which declarations this contract was written against, always. A contract
    # shipped with `declarations_sha256: null` beside a declarations file -- a
    # real bundle, 2026-09-17 -- cannot say which tool list it describes. With no
    # training record the digest is the shipped list's, and the bundle says so:
    # nothing then shows the model learned that list, only that it ships with it.
    # Not when the declarations were refused, because then no list was shipped.
    contract = request.contract
    recorded = contract.declarations_sha256
    if (
        declarations_check is not None
        and declarations_check.outcome is Outcome.PASSED
        and request.declarations is not None
    ):
        shipped = _shipped_digest(
            request.declarations, not contract.runtime_renders_declarations, contract.base_model
        )
        if recorded is None:
            contract = replace(contract, declarations_sha256=shipped)
            result.limitation(NO_TRAINED_DECLARATIONS)
        elif (
            contract.runtime_renders_declarations
            and recorded.rpartition(":")[2].lower() != shipped.split(":", 1)[1]
        ):
            # The check accepted a record of the supplied file's bytes, which is
            # all a contract built before digests named the tool list could
            # carry. The bundle ships that list normalised, so the contract
            # names what ships, or it would not hash to its own contract.
            result.limitation(
                f"the contract recorded {recorded}, the digest of {request.declarations} as a "
                "file; the bundle ships the same tool list normalised, so the contract now names "
                f"that list's digest, {shipped}, which is what the shipped file hashes to"
            )
            contract = replace(contract, declarations_sha256=shipped)
    if contract is not request.contract:
        # The report and the file must describe one contract.
        request = replace(request, contract=contract)
        result.request = request
    contract_path = request.output_dir / CONTRACT_NAME
    _write_member(contract_path, json.dumps(_sorted_keys(contract.as_dict()), indent=2))
    result.members.append(_member(CONTRACT_NAME, contract_path))
    contract_check = Check.passed(
        "contract recorded",
        f"prompt mode {request.contract.prompt_mode.value}, established against "
        + ", ".join(f"{k}=={v}" for k, v in sorted(request.contract.established_against.items())),
        observed=request.contract.as_dict(),
    )
    result.checks.add(contract_check)
    events.check(contract_check)

    # -- which measurements were not made ----------------------------------
    # The untuned base in float is what a training gain is measured against. A
    # decision's verify refuses `--reference-role untuned_base` (decision_verify.py,
    # "a decision checkpoint is measured against itself in float32"), so for a
    # decision bundle that point is not one that was missed.
    points = [
        name
        for name in MEASUREMENT_POINTS
        if not (request.decision is not None and name == "base_float")
    ]
    result.missing_measurements = [name for name in points if name not in request.measurements]
    if result.missing_measurements:
        for name in result.missing_measurements:
            result.limitation(
                f"measurement point {name!r} was not taken: {MEASUREMENT_POINTS[name]}. Without "
                "it the corresponding difference cannot be attributed, and a single net figure "
                "cannot tell you which stage to fix"
            )
        measured = Check.unchecked(
            "measurements present",
            f"{len(request.measurements)} of {len(points)} measurement points are in "
            f"this bundle; missing: {', '.join(result.missing_measurements)}",
            observed={
                "present": sorted(request.measurements),
                "missing": list(result.missing_measurements),
            },
        )
    else:
        measured = Check.passed(
            "measurements present",
            "all three measurement points are recorded, so the training gain and the conversion "
            "cost are separable"
            if len(points) == len(MEASUREMENT_POINTS)
            else f"the {len(points)} measurement points a decision model has are recorded: "
            f"{', '.join(points)}",
            observed={"present": sorted(request.measurements)},
        )
    # Recorded and emitted, but kept out of `result.checks`: see `BundleResult`.
    result.coverage = measured
    events.check(measured)

    # -- the manifest and the report, written whatever the outcome ---------
    manifest = _bundle_manifest(request, result)
    manifest_path = request.output_dir / MANIFEST_NAME
    _write_member(manifest_path, manifest.as_json())
    result.manifest_path = manifest_path
    result.members.append(_member(MANIFEST_NAME, manifest_path))
    events.artifact(str(manifest_path), name=MANIFEST_NAME)

    # The previous bundle's files this one did not write again: removed while they are its
    # own, never by a name `report.json` gives.
    left = _remove_previous(
        request.output_dir, ledger, {m.name for m in result.members} | {REPORT_NAME}
    )
    if left:
        result.limitation(
            f"{', '.join(left[:5])} from the previous bundle in this folder changed since it was "
            "written, and was left in place"
        )

    report_path = request.output_dir / REPORT_NAME
    _write_member(report_path, json.dumps(_sorted_keys(result.as_dict()), indent=2, default=str))
    result.report_path = report_path
    # Added after writing: a file cannot contain its own hash. Recorded in the
    # result so the caller can still identify it.
    result.members.append(_member(REPORT_NAME, report_path))
    events.artifact(str(report_path), name=REPORT_NAME)
    ledger.settle(
        {m.name: m.content_sha256.split(":", 1)[-1] for m in result.members}, replace_all=True
    )

    events.stage_finished(
        result.status.value,
        complete=result.complete,
        members=len(result.members),
        missing_measurements=len(result.missing_measurements),
        verified=False,
    )
    return result


def _section_preparer(
    request: BundleRequest,
    events: EventStream,
    decided: dict[str, tuple[Check | None, Check | None]],
) -> Callable[[Path], None]:
    """What a decision model's staged copy gets before it is put in place: its section
    written, or any earlier one taken out, by verify's status; the checks go into
    `decided["model"]`."""

    def prepare(staged: Path) -> None:
        section_check = _section_target(request, staged)
        withheld = None
        if section_check is None:
            if request.status in SECTION_STATUSES:
                section_check = _write_decision_section(request, staged, events)
            else:
                section_check, withheld = _withhold_decision_section(request, staged, events)
        decided["model"] = (section_check, withheld)

    return prepare


def _section_target(request: BundleRequest, copied: Path | None) -> Check | None:
    """A failed check when the bundled model is missing, not a `.litertlm`, or not the file
    verify measured; else `None`.

    Run before verify's status is looked at: a decision's verdict, whichever it
    is, belongs to that file, and a bundle of another file is one litetune could
    not assemble.
    """
    name = "decision section"
    if copied is None:
        return Check.failed(name, "the model is not in the bundle, so no section was written")
    if copied.is_dir() or copied.suffix != ".litertlm":
        return Check.failed(
            name,
            f"{copied.name} is not a .litertlm; the decision section is part of the "
            "file flutter_edge_ai's createDecider loads, so a decision model is bundled as its "
            "converted file",
        )
    if request.verified_sha256 is None:
        return Check.failed(
            name,
            "the verify manifest records no sha256 for the file it measured, so this file cannot "
            "be matched to it; the decision and its calibration belong to that file",
        )
    on_disk = hash_file(copied).split(":", 1)[-1]
    if on_disk != request.verified_sha256.split(":", 1)[-1]:
        return Check.failed(
            name,
            f"{request.model} is not the file verify measured (sha256 {on_disk[:16]} against "
            f"{request.verified_sha256.split(':', 1)[-1][:16]}); its decision and calibration "
            "belong to that file",
        )
    return None


def _withhold_decision_section(
    request: BundleRequest, copied: Path, events: EventStream
) -> tuple[Check | None, Check | None]:
    """Take any decision section out of the bundled `.litertlm`, for a status that withholds it.

    Returns `(failed packaging check, None)` when the file could not be shown to
    carry none, else `(None, withheld check)`. A file verify measured may already
    carry an earlier bundle's section, which createDecider would decide with.
    """
    name = "decision section"
    status = request.status.value
    removal = remove_section(
        copied, env=request.section_env, auto_provision=request.auto_provision, events=events
    )
    if removal.reason is not None:
        return (
            Check.failed(
                name,
                f"verify's status is {status}, so the bundled file must carry no decision "
                f"section, and it could not be checked for an earlier one: {removal.reason}",
                observed={"verify_status": status, "removal": removal.report},
            ),
            None,
        )
    taken = (
        f"; the {removal.removed} {SECTION_NAME} section(s) the file already carried were "
        "taken out"
        if removal.removed
        else ""
    )
    return None, Check.failed(
        name,
        f"verify's status is {status}; a decision is given its section only when verify passed "
        "or was inconclusive, so createDecider would refuse the file rather than decide like a "
        f"verified one{taken}",
        observed={"verify_status": status, "removed": removal.removed},
    )


def _write_decision_section(request: BundleRequest, copied: Path, events: EventStream) -> Check:
    """Write the decision section into the bundled `.litertlm`, and read it back."""
    name = "decision section"
    payload = dict(request.decision or {})
    written = write_section(
        copied,
        payload,
        env=request.section_env,
        auto_provision=request.auto_provision,
        events=events,
    )
    if not written.written:
        return Check.failed(name, f"the section was not written: {written.reason}")
    data = payload_bytes(payload)
    contract = {
        "section": SECTION_NAME,
        "payload": payload,
        # Of the section's bytes in the file, in the order verify wrote the keys;
        # `payload` above is the same object, written sorted with the contract.
        "section_sha256": hash_bytes(data),
        **_decision_calls(payload),
    }
    report = written.report
    return Check.passed(
        name,
        f"{SECTION_NAME}: {len(data):,} bytes, read back byte for byte; the header ends at byte "
        f"{report.get('header_end')} (it ended at {report.get('header_end_before')})"
        + (
            f", replacing {report['replaced']} earlier section(s)" if report.get("replaced") else ""
        ),
        observed={"contract": contract, "write": report},
    )


def _copy_adapter(request: BundleRequest, result: BundleResult) -> Check | None:
    """Copy the adapter in, or say why there is none. `None` when none was asked for.

    A full fine-tune has no adapter and this is silent for it. An adapter that
    was named and cannot be copied is a failed check rather than a refusal: the
    bundle is still worth writing, and the report is where someone reads what is
    missing from it.
    """
    if request.adapter is None:
        return None
    if not request.adapter.exists():
        return Check.failed(
            "adapter included",
            f"no adapter at {request.adapter}; LoRA weights are unrecoverable from the "
            "merged checkpoint, so a bundle without them cannot be re-merged or re-based",
            observed={"adapter": str(request.adapter)},
        )
    destination = request.output_dir / ADAPTER_DIR_NAME
    try:
        if request.adapter.is_dir():
            # The same guarded replace the checkpoint gets. Bundling a LoRA
            # run's own output directory -- `--adapter out/adapter
            # --output-dir out`, which is exactly where `tune` writes it -- made
            # source and destination the same path, and clearing the
            # destination first deleted the weights this function exists to
            # preserve.
            _replace_directory(request.adapter, destination, "adapter")
            members = _directory_members(ADAPTER_DIR_NAME, destination)
        else:
            destination = request.output_dir / request.adapter.name
            if request.adapter.resolve() == destination.resolve():
                raise BundleError(
                    f"the adapter at {request.adapter} is already inside --output-dir "
                    f"({request.output_dir}); name a source outside it"
                )
            _copy_member(request.adapter, destination)
            members = [_member(destination.name, destination)]
    except BundleError as exc:
        return Check.failed(
            "adapter included",
            str(exc),
            observed={"adapter": str(request.adapter)},
        )
    except (OSError, shutil.Error) as exc:
        logger.exception("could not copy the adapter into %s", request.output_dir)
        return Check.failed(
            "adapter included",
            f"the adapter at {request.adapter} could not be copied into the bundle: "
            f"{type(exc).__name__}: {exc}",
            observed={"adapter": str(request.adapter)},
        )
    result.members.extend(members)
    total = sum(m.bytes for m in members)
    return Check.passed(
        "adapter included",
        f"{len(members)} file(s), {total:,} bytes at {destination}",
        observed={"files": len(members), "bytes": total},
    )


NO_TRAINED_DECLARATIONS = (
    "no training record named the declarations this model learned, so the contract's "
    "declarations_sha256 is the digest of the list this bundle ships -- which says what ships "
    "with the model, not what it was trained against. Pass --train-metrics from a `tune` run "
    "given --declarations to have it checked"
)


def _shipped_digest(source: Path, prerendered: bool, base_model: str) -> str:
    """The digest a contract records for `source`, as `tune` would record it.

    The file's bytes in `prerendered`, where the file ships as given and its
    order is the application's convention; the tool list's otherwise, which is
    what the shipped normalised file hashes to (`declarations.recorded_digest`).
    """
    if prerendered:
        return hash_file(source)
    # Reached only once the declarations check passed, which in
    # `runtime_rendered` means `read_declarations` accepted this file.
    return read_declarations(source, wire_format_for(base_model).name)[1]


def _digest_disagreement(request: BundleRequest, source: Path, name: str) -> Check | None:
    """The contract's digest against the file supplied, when the contract carries one.

    Compared by `declarations.digest_matches` for the contract's mode. Where
    the runtime renders the declarations it names the tool list rather than
    the file: the same list reformatted, or the normalised copy a
    `runtime_rendered` bundle ships, is the list the model learned. In
    `prerendered` it names the file's bytes, because the application renders
    the file as it is and another order is another prompt.
    """
    recorded = request.contract.declarations_sha256
    if recorded is None:
        return None
    prerendered = not request.contract.runtime_renders_declarations
    try:
        digest: str | None = read_declarations(
            source, wire_format_for(request.contract.base_model).name
        )[1]
    except DeclarationsError:
        digest = None
    if digest_matches(recorded, digest, source, prerendered):
        return None
    # The kind of digest the contract records for this mode, so the two
    # printed side by side are comparable -- both kinds where the mode accepts
    # both, since a record of either may be what disagrees.
    as_file = hash_file(source).split(":", 1)[-1]
    if prerendered or digest is None:
        actual, shown = as_file, as_file[:16]
    else:
        actual = digest.split(":", 1)[-1]
        shown = f"{actual[:16]} as a tool list and {as_file[:16]} as a file"
    expected = recorded.split(":", 1)[-1]
    return Check.failed(
        name,
        f"the declarations supplied hash {shown}, but the contract was written against "
        f"{expected[:16]}: the model's calling convention was established against a different "
        "tool list than the one being shipped",
        observed={"actual": actual, "contract": expected},
    )


def _write_declarations_as_trained(
    request: BundleRequest, result: BundleResult, source: Path, destination: Path, name: str
) -> Check:
    """`runtime_rendered`: the declarations in the key order the model learned."""
    try:
        # Read for the family the bundle's contract names, so a Gemma 4 bundle
        # refuses what Gemma 4's template cannot render, with no training record too.
        parsed, digest = read_declarations(
            source, wire_format_for(request.contract.base_model).name
        )
    except DeclarationsError as exc:
        # Copied as given so it can be looked at; the check says it is not usable.
        try:
            _copy_member(source, destination)
            result.members.append(_member(DECLARATIONS_NAME, destination))
        except OSError:
            logger.exception("could not copy refused declarations from %s", source)
        return Check.failed(name, str(exc), observed={"declarations": str(source)})
    disagreement = _digest_disagreement(request, source, name)
    if disagreement is not None:
        return disagreement
    _write_member(destination, canonical_text(parsed))
    result.members.append(_member(DECLARATIONS_NAME, destination))
    return Check.passed(
        name,
        f"{len(parsed)} tool declaration(s) packaged from {source.name}, in the key order "
        "`tune` renders them in",
        observed={
            "declarations": str(destination),
            "entries": len(parsed),
            "sha256": digest,
            "normalised": True,
        },
    )


def _encoding_refusal(source: Path) -> str | None:
    """Why the prerendered declarations at `source` cannot ship as they are, by encoding.

    In `prerendered` the file ships byte for byte, and its digest is of those
    bytes (`_digest_disagreement`), so `bundle` cannot re-encode it the way
    `read_declarations` decodes a file for `prepare`. RFC 8259 section 8.1:
    JSON exchanged between systems "MUST be encoded using UTF-8", and
    implementations "MUST NOT add a byte order mark". A file Windows
    PowerShell 5.1's `>` wrote is UTF-16 with a mark (`jsonfile`), and was
    refused here as "not valid JSON", which named neither.

    `None` for UTF-8 without a mark, and for a file that cannot be read: the
    copy that follows reports that, as it did before.
    """
    try:
        raw = source.read_bytes()
    except OSError:
        return None
    marked = jsonfile.marked_encoding(raw)
    if marked is None:
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            marked = f"not UTF-8 ({exc})"
    if marked is None:
        return None
    return (
        f"the declarations at {source} are {marked}. In prerendered mode the file ships as "
        "given and the application reads its bytes, so save it as UTF-8 without a byte-order mark"
    )


def _copy_declarations(request: BundleRequest, result: BundleResult, source: Path) -> Check:
    """Put the tool declarations in, and check they are readable as declarations.

    **Two modes, and the order in the file means something different in each.**
    In `prerendered` the application renders the declarations itself, and the
    order in the file is the convention `WireConvention` records -- so the file
    ships exactly as given. In `runtime_rendered` the runtime renders them, and
    its constrained decoding enforces the declared property order: an argument
    out of that order is illegal and the call closes without it. Measured
    2026-09-17 on FunctionGemma, declarations in an order other than the one the
    model was trained to write lost `send_email.body` on 110 of 110 rows. So
    there the file is read by `declarations.read_declarations` -- the reader that
    shaped the training prompt, with its refusals -- and shipped in the key order
    the model learned, which is what an application loading its tools from this
    bundle then sends.
    """
    name = "declarations included"
    if not source.is_file():
        return Check.failed(
            name,
            f"{source} is not a file: the bundle would ship weights with no record of the tools "
            "they were trained to call, and the contract's prompt mode has nothing to apply to",
            observed={"declarations": str(source)},
        )
    destination = request.output_dir / DECLARATIONS_NAME
    if destination.exists() and os.path.samefile(source, destination):
        # The shipped copy is written over the destination, so a source already
        # there would be replaced by its normalised copy -- the user's own file
        # rewritten -- or, when copied, fail as the same file. The same file, not
        # the same path: on a case-insensitive filesystem `Declarations.json` is
        # this file, and so is a hard link to it.
        return Check.failed(
            name,
            f"the declarations at {source} are the file this bundle would write its "
            f"declarations to ({destination}); name a source outside --output-dir",
            observed={"declarations": str(source)},
        )
    if destination.is_symlink():
        # Written through, a link would put the file wherever it points,
        # outside --output-dir. Removing the link never touches its target.
        destination.unlink()
    elif destination.is_dir():
        return Check.failed(
            name,
            f"{destination} is a directory, where this bundle writes its declarations; remove it "
            "or name another --output-dir",
            observed={"declarations": str(source)},
        )
    if request.contract.runtime_renders_declarations:
        return _write_declarations_as_trained(request, result, source, destination, name)
    not_as_given = _encoding_refusal(source)
    if not_as_given is not None:
        return Check.failed(name, not_as_given, observed={"declarations": str(source)})
    try:
        _copy_member(source, destination)
        parsed = json.loads(destination.read_text(encoding="utf-8"))
    except (OSError, shutil.Error) as exc:
        logger.exception("could not copy declarations from %s", source)
        return Check.failed(
            name,
            f"the declarations at {source} could not be copied: {type(exc).__name__}: {exc}",
            observed={"declarations": str(source)},
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.exception("declarations at %s are not JSON", source)
        # Copied and then rejected on purpose: the file is in the bundle so it
        # can be looked at, and the check says it is not usable.
        result.members.append(_member(DECLARATIONS_NAME, destination))
        return Check.failed(
            name,
            f"the declarations at {source} are not valid JSON ({exc}); a runtime cannot render a "
            "tool list it cannot parse",
            observed={"declarations": str(source)},
        )

    result.members.append(_member(DECLARATIONS_NAME, destination))
    count = len(parsed) if isinstance(parsed, list | dict) else None
    disagreement = _digest_disagreement(request, source, name)
    if disagreement is not None:
        return disagreement
    return Check.passed(
        name,
        f"{count if count is not None else 'the'} tool declaration(s) packaged from {source.name}",
        observed={"declarations": str(destination), "entries": count},
    )
