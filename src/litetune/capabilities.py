"""What litetune does with one checkpoint, asked of the tables that decide it.

Every answer here comes from a module that a command consults for the same decision:
`models.identify` and a family's `ModelRules`, the picture, audio and video specs
(`llm_images.picture_spec_for`, `llm_audio.audio_spec_for`, `llm_video.video_spec_for` and
`llm_video.VIDEO_NOT_BUILT`), `onnx_convert.family_refusal` and its exporters,
`onnx_own_layout.frames_problem`, `llm_npu.family_problem`, `embedding_models.family_of`,
`stt_dataset.MODELS`, `vla_dataset.POLICY_TYPES` and `vla_npu.request_problem`, and
`prepare.DECISION_MEASURED_ONCE`.
This module holds no table of its own: a fact it reported that no command decides would be one
more copy to drift.

The answer is a grid, every input the checkpoint takes against every stage (`tune` and each
`convert`), so that "litetune converts it to ONNX" cannot be said of a checkpoint whose ONNX
folder drops its pictures. A cell is `accepted`, `refused` (the command turns it away as broken
or wrong) or `not_built` (nothing has been built or measured for it). `holes` lists the cells
the owner's rule requires and the grid does not accept: a model is supported on every input it
takes, on every conversion path, ONNX included (AGENTS.md). An NPU is not a required stage
(owner, 2026-12-26), but where one is built it takes every input the model does.

A checkpoint is named by its Hub id, and `takes` reads its files (`inputs.CheckpointFiles`: its
`config.json`, and for one with a vision tower its processor's files and chat template): what the
checkpoint takes is the checkpoint's own fact, not a rule's.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from litetune import (
    embedding_export,
    embedding_models,
    embedding_npu,
    llm_audio,
    llm_images,
    llm_npu,
    llm_video,
    models,
    onnx_convert,
    onnx_mobius,
    onnx_own_layout,
    prepare,
    recipes,
    stt_dataset,
    stt_litert,
    stt_onnx,
    vla_convert,
    vla_dataset,
    vla_groot,
    vla_groot_onnx,
    vla_litert,
    vla_npu,
    vla_pi05,
    vla_pi05_onnx,
)
from litetune.inputs import (
    AUDIO,
    IMAGES,
    INPUTS,
    ROBOT_STATE,
    TEXT,
    VIDEO,
    CheckpointFiles,
    Input,
    UnknownArchitecture,
    takes,
)
from litetune.npu_intel import INTEL_SOCS
from litetune.verdict import Refusal

__all__ = [
    "AUDIO",
    "IMAGES",
    "INPUTS",
    "ROBOT_STATE",
    "TEXT",
    "VIDEO",
    "CheckpointFiles",
    "Input",
    "UnknownArchitecture",
    "takes",
]

# The schema `as_dict` writes; the site reads the generated JSON by it. /2: `takes` reads the
# processor's files and the chat template besides config.json, so a /1 and a /2 grid of one id
# may differ (video).
SCHEMA: Final = "litetune.capabilities/2"

Stage = Literal[
    "tune",
    "convert.litertlm",
    "convert.onnx",
    "convert.npu.qualcomm",
    "convert.npu.intel",
    "verify.cpu",
    "verify.gpu",
    "verify.npu",
]
TUNE: Final = "tune"
LITERTLM: Final = "convert.litertlm"
ONNX: Final = "convert.onnx"
NPU_QUALCOMM: Final = "convert.npu.qualcomm"
NPU_INTEL: Final = "convert.npu.intel"
NPU_STAGES: Final[tuple[Stage, ...]] = (NPU_QUALCOMM, NPU_INTEL)
# `verify --backend` (`evaluate.CANDIDATE_BACKENDS` and npu).
VERIFY_CPU: Final = "verify.cpu"
VERIFY_GPU: Final = "verify.gpu"
VERIFY_NPU: Final = "verify.npu"
VERIFY_STAGES: Final[tuple[Stage, ...]] = (VERIFY_CPU, VERIFY_GPU, VERIFY_NPU)

Kind = Literal["llm", "embedding", "robot", "stt"]
Status = Literal["accepted", "refused", "not_built"]

# The stages every model must accept on every input it takes, whatever its kind: it is tuned,
# converted to both formats and verified (AGENTS.md). An NPU is not one of them (owner,
# 2026-12-26: a model without one may be published), and `holes` holds a built NPU to every
# input on its own.
REQUIRED: Final[tuple[Stage, ...]] = (TUNE, LITERTLM, ONNX, VERIFY_CPU)

# Which backends `verify` runs a model's files on is decided across the verify paths and has
# no predicate a Hub id can ask yet; until one exists every verify cell says so, and
# `verify.cpu`, which is required, shows as a hole on every model.
VERIFY_NOT_DERIVED: Final = (
    "not derived: no predicate says yet which backends verify runs this model's files on"
)

ConditionKind = Literal["checkpoint", "machine", "request"]


@dataclass(frozen=True)
class Condition:
    """What a run checks that a Hub id cannot answer: of the checkpoint itself, of the machine,
    or of the rest of the request."""

    kind: ConditionKind
    says: str
    # The module and name that decide it.
    source: str
    # The one precision it holds for, where it is not the whole cell's.
    precision: str | None = None

    def as_dict(self) -> dict[str, Any]:
        said: dict[str, Any] = {"kind": self.kind, "says": self.says, "source": self.source}
        if self.precision is not None:
            said["precision"] = self.precision
        return said


@dataclass(frozen=True)
class Cell:
    """One input at one stage."""

    status: Status
    # Why the cell is refused or not built, in the deciding module's words; empty when accepted.
    reason: str = ""
    # The precisions (`--recipe` names) the stage takes, where it is a convert stage.
    precisions: tuple[str, ...] = ()
    # The SoCs an NPU stage compiles for.
    socs: tuple[str, ...] = ()
    conditions: tuple[Condition, ...] = ()
    # What a LoRA file carries ("attention", "mlp"), for `Capabilities.lora_file`.
    targets: tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"

    def as_dict(self) -> dict[str, Any]:
        said: dict[str, Any] = {"status": self.status}
        for key, value in (
            ("reason", self.reason),
            ("precisions", list(self.precisions)),
            ("socs", list(self.socs)),
            ("conditions", [c.as_dict() for c in self.conditions]),
            ("targets", list(self.targets)),
        ):
            if value:
                said[key] = value
        return said


def _accepted(
    precisions: tuple[str, ...] = (),
    socs: tuple[str, ...] = (),
    conditions: tuple[Condition, ...] = (),
) -> Cell:
    return Cell("accepted", precisions=precisions, socs=socs, conditions=conditions)


def _npu(
    socs: tuple[str, ...],
    precisions: tuple[str, ...] = (),
    conditions: tuple[Condition, ...] = (),
) -> Cell:
    """An NPU cell: accepted on `socs`, and not built where no SoC is left."""
    if not socs:
        return _not_built("no SoC takes it")
    return _accepted(precisions, socs, conditions)


def _refused(reason: str) -> Cell:
    return Cell("refused", reason=reason)


def _not_built(reason: str) -> Cell:
    return Cell("not_built", reason=reason)


def _from(refusal: Refusal) -> Cell:
    """The cell a predicate's typed refusal says."""
    return Cell(refusal.kind, reason=refusal.reason)


def _verify_cells() -> dict[Stage, Cell]:
    return {stage: _not_built(VERIFY_NOT_DERIVED) for stage in VERIFY_STAGES}


@dataclass(frozen=True)
class Hole:
    """A cell the owner's rule needs accepted and the grid does not accept."""

    input: Input
    stage: Stage
    cell: Cell


@dataclass(frozen=True)
class Capabilities:
    """The grid for one checkpoint, and the facts beside it that are not per input."""

    hub_id: str
    kind: Kind
    # `ModelRules.family` for a language model; the embedding family's id, the policy type
    # (`vla_dataset.POLICY_TYPES`) or "whisper" otherwise.
    family: str | None
    takes: tuple[Input, ...]
    grid: Mapping[Input, Mapping[Stage, Cell]]
    # A LoRA file on a shared base (`--delivery adapter`), its `targets` what it carries; None
    # where the kind has no such path.
    lora_file: Cell | None = None
    # The call format the runtime's tool path reads (`ModelRules.wire_format`) where the rule
    # claims this checkpoint's tool path; None otherwise.
    tool_calls: str | None = None
    # The checkpoints of this family whose decisions were measured (`DECISION_MEASURED_ONCE`).
    decisions_measured: tuple[str, ...] = field(default_factory=tuple)

    def cell(self, input: Input, stage: Stage) -> Cell | None:
        return self.grid.get(input, {}).get(stage)

    @property
    def stages(self) -> tuple[Stage, ...]:
        seen: list[Stage] = []
        for row in self.grid.values():
            seen.extend(s for s in row if s not in seen)
        return tuple(seen)

    def holes(self) -> list[Hole]:
        """The cells the owner's rule requires that are not accepted.

        Every required stage must accept every input the checkpoint takes. A stage that is not
        required (an NPU, a GPU verify) is held to every input only where it accepts the first
        one (text, or a Whisper's audio): where it is built at all, and on every SoC it is
        built for. An NPU cell accepted on no SoC is not built.
        """
        found: list[Hole] = []
        optional = [stage for stage in self.stages if stage not in REQUIRED]
        built = [s for s in optional if (c := self.cell(self.takes[0], s)) and c.accepted]
        for stage in (*REQUIRED, *built):
            first = self.cell(self.takes[0], stage)
            for input in self.takes:
                got = self.cell(input, stage)
                if got is None:
                    got = _not_built(f"{stage} has no path for {input}")
                if not got.accepted:
                    found.append(Hole(input, stage, got))
                elif first is not None and (missing := set(first.socs) - set(got.socs)):
                    shown = ", ".join(sorted(missing))
                    found.append(Hole(input, stage, _not_built(f"not built for {shown}")))
        return found

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "hub_id": self.hub_id,
            "kind": self.kind,
            "family": self.family,
            "takes": list(self.takes),
            "grid": {
                input: {stage: cell.as_dict() for stage, cell in row.items()}
                for input, row in self.grid.items()
            },
            "lora_file": self.lora_file.as_dict() if self.lora_file is not None else None,
            "tool_calls": self.tool_calls,
            "decisions_measured": list(self.decisions_measured),
        }


# -- the grid, by kind ----------------------------------------------------------------------


def kind_of(hub_id: str, config: Mapping[str, Any]) -> Kind:
    """Which path a checkpoint takes, by the predicates the commands route on and in their
    order (`cli`'s `convert onnx` and `convert litertlm`): a policy config
    (`vla_dataset.is_policy_config`, under `is_vla_policy`), a Whisper config
    (`stt_dataset.is_stt_config`, under `is_stt_model`), an embedding family by id
    (`embedding_models.family_of`), otherwise a language model."""
    if vla_dataset.is_policy_config(config):
        return "robot"
    if stt_dataset.is_stt_config(config):
        return "stt"
    if embedding_models.family_of(hub_id) is not None:
        return "embedding"
    return "llm"


def of(hub_id: str, files: CheckpointFiles) -> Capabilities:
    """The grid for the checkpoint `hub_id`, whose files are `files`."""
    inputs = takes(files)
    config = files.config
    kind = kind_of(hub_id, config)
    if kind == "robot":
        return _robot(hub_id, str(config["type"]), inputs)
    if kind == "stt":
        return _stt(hub_id, inputs)
    if kind == "embedding":
        family = embedding_models.family_of(hub_id)
        assert family is not None
        return _embedding(hub_id, family, inputs)
    return _llm(hub_id, inputs, config)


# A tower `convert litertlm` exports for a spec, by the flag it adds (`PictureSpec.export_flags`).
_TOWER_FLAGS: Final[Mapping[Input, str]] = {
    IMAGES: "--export_vision_encoder=True",
    AUDIO: "--export_audio_encoder=True",
}

# What a tuned int4 recipe (`recipes.TUNED_RECIPES`) needs that a Hub id cannot answer
# (`export.int4_tuned_problem`, `recipes.tuned_int4_problem`).
_TUNED_CONDITIONS: Final = tuple(
    condition
    for tuned in recipes.TUNED_RECIPES
    for condition in (
        Condition("machine", "a GPU to tune on", "int4_tune.probe", tuned),
        Condition(
            "request",
            "the embedder a section of its own (no --no-externalize-embedder)",
            "export.ExportRequest.int4_tuned_problem",
            tuned,
        ),
        Condition(
            "request",
            "a checkpoint of one task, not a LoRA base, and not with --npu",
            "recipes.tuned_int4_problem",
            tuned,
        ),
    )
)


def _llm(hub_id: str, inputs: tuple[Input, ...], config: Mapping[str, Any]) -> Capabilities:
    # By name alone: a Hub id is not read as a local folder of the same name.
    rules = models.identify_name(hub_id)
    if rules is None:
        raise UnknownArchitecture(f"{hub_id}: {models.UNKNOWN_FAMILY}")
    family = rules.family
    picture = llm_images.spec_named(hub_id)
    audio = llm_audio.audio_spec_named(hub_id)
    # `models.plan_export` refuses a family's `unloadable_recipes`, by the recipe a name
    # stands for.
    litertlm_precisions = tuple(
        r for r in recipes.ALIASES if recipes.resolve(r) not in rules.unloadable_recipes
    )
    litertlm_conditions = tuple(c for c in _TUNED_CONDITIONS if c.precision in litertlm_precisions)

    def media(spec: Any, what: str) -> Cell:
        if spec is not None:
            return _accepted()
        return _not_built(f"{_spec_table(what)} has no entry for {hub_id}")

    tune: dict[Input, Cell] = {
        TEXT: _accepted(),
        IMAGES: media(picture, "pictures"),
        AUDIO: media(audio, "audio clips"),
        VIDEO: _video_tune(hub_id, family),
    }

    def exported(input: Input) -> Cell:
        if picture is not None and _TOWER_FLAGS[input] in picture.export_flags:
            return _accepted(litertlm_precisions, conditions=litertlm_conditions)
        if not tune[input].accepted:
            return tune[input]
        assert picture is not None  # a tuned picture or audio input has a spec
        return _not_built(f"{picture.model}'s export_flags carry no {input} tower")

    video = llm_video.video_spec_named(hub_id)

    def exported_video() -> Cell:
        # A video is its frames as pictures of the spec's picture, so its bundle needs that
        # picture's vision tower and a cache that holds the spec's longest video: the family's
        # `--cache_length` (`export._cache_carried` refuses a bundle that carries less).
        if video is None:
            return tune[VIDEO]
        if _TOWER_FLAGS[IMAGES] not in video.picture.export_flags:
            return _not_built(f"{video.picture.model}'s export_flags carry no {IMAGES} tower")
        cache = _cache_length(rules)
        if cache is None or cache < video.cache_length:
            given = "the default cache" if cache is None else f"a cache of {cache} tokens"
            return _not_built(
                f"the {family} rule exports {given} (its --cache_length RequiredFlag), and a "
                f"{video.model} video needs {video.cache_length} (llm_video.VideoSpec)"
            )
        return _accepted(litertlm_precisions, conditions=litertlm_conditions)

    litertlm: dict[Input, Cell] = {
        TEXT: _accepted(litertlm_precisions, conditions=litertlm_conditions),
        IMAGES: exported(IMAGES),
        AUDIO: exported(AUDIO),
        VIDEO: exported_video(),
    }
    onnx = _llm_onnx(hub_id, family, picture, audio, config, video, tune[VIDEO])
    npu = _llm_npu(hub_id, family, inputs)
    grid: dict[Input, dict[Stage, Cell]] = {
        input: {
            TUNE: tune[input],
            LITERTLM: litertlm[input],
            ONNX: onnx[input],
            NPU_QUALCOMM: npu[input],
            **_verify_cells(),
        }
        for input in inputs
    }
    tool_calls = rules.wire_format if rules.claims_tool_path(hub_id) else None
    measured = prepare.DECISION_MEASURED_ONCE.get(family, ())
    return Capabilities(
        hub_id=hub_id,
        kind="llm",
        family=family,
        takes=inputs,
        grid=grid,
        lora_file=_lora_file(rules),
        tool_calls=tool_calls,
        decisions_measured=tuple(measured),
    )


def _video_tune(hub_id: str, family: str) -> Cell:
    """The video cell of `tune`: accepted where a video spec names the checkpoint (`tune` reads
    its split's video rows by `llm_video.split_media_for`), and why not otherwise."""
    if llm_video.video_spec_named(hub_id) is not None:
        return _accepted()
    if family in llm_video.VIDEO_NOT_BUILT:
        return _not_built(llm_video.VIDEO_NOT_BUILT[family])
    return _not_built(f"llm_video.VIDEO_SPECS has no entry for {hub_id}")


def _cache_length(rules: models.ModelRules) -> int | None:
    """The cache length the family's rule requires of its export (a `--cache_length`
    `RequiredFlag`), or None where it requires none."""
    for required in rules.required_flags:
        if required.name == "--cache_length" and required.value is not None:
            return int(required.value)
    return None


def _spec_table(what: str) -> str:
    # Where `tune` looks for the checkpoint's picture or audio spec (`picture_spec_for`,
    # `audio_spec_for`, both by exact id).
    return "llm_audio.AUDIO_SPECS" if what == "audio clips" else "llm_images.PICTURE_SPECS"


def _every(cell: Cell) -> dict[Input, Cell]:
    """The same cell for every input a language model may take."""
    return {TEXT: cell, IMAGES: cell, AUDIO: cell, VIDEO: cell}


def _llm_onnx(
    hub_id: str,
    family: str,
    picture: Any,
    audio: Any,
    config: Mapping[str, Any],
    video_spec: llm_video.VideoSpec | None,
    video_tune: Cell,
) -> dict[Input, Cell]:
    def onnx_video(images: Cell) -> Cell:
        # A video's frames go through the folder's vision graph as pictures, all in one run
        # (`onnx_own_layout.frames_problem`).
        if video_spec is None:
            return video_tune
        if not images.accepted:
            return images
        problem = onnx_own_layout.frames_problem(video_spec)
        return images if problem is None else _not_built(problem)

    verdict = onnx_convert.family_verdict(family, hub_id)
    if verdict is not None:
        return _every(_from(verdict))
    # What `convert onnx` holds the checkpoint's own config.json to before it builds: its
    # shape (`config_refusal`), and for a mobius folder its towers (`_mobius_refusal`).
    size = onnx_convert.size_of(hub_id)
    assert size is not None  # `family_verdict` returned None for a size `SIZES` holds
    exporter = onnx_convert.exporter_for(family)
    wrong = onnx_convert.config_shape_refusal(config, size)
    if wrong is None and isinstance(exporter, onnx_mobius.MobiusPath):
        wrong = onnx_mobius.config_refusal(config, exporter)
    if wrong is not None:
        return _every(_refused(wrong))
    text = _accepted(tuple(onnx_convert.RECIPES))
    if isinstance(exporter, onnx_mobius.MobiusPath):
        images = (
            text
            if picture is not None
            else _not_built(f"{_spec_table('pictures')} has no entry for {hub_id}")
        )
        # `config_refusal` has held an audio_config to `takes_audio` already.
        if audio is None:
            sound = _not_built(f"{_spec_table('audio clips')} has no entry for {hub_id}")
        else:
            sound = text
        return {TEXT: text, IMAGES: images, AUDIO: sound, VIDEO: onnx_video(images)}
    if family not in onnx_convert.PICTURE_SIZES:
        images = _not_built(f"onnx_convert.PICTURE_SIZES has no entry for {family}")
    elif picture is None:
        images = _not_built(f"{_spec_table('pictures')} has no entry for {hub_id}")
    else:
        images = text
    sound = _not_built(f"the {family} builder path is not a MobiusPath; only one takes audio")
    return {TEXT: text, IMAGES: images, AUDIO: sound, VIDEO: onnx_video(images)}


def _llm_npu(hub_id: str, family: str, inputs: tuple[Input, ...]) -> dict[Input, Cell]:
    verdict = llm_npu.family_verdict(family, hub_id)
    if verdict is not None:
        return _every(_from(verdict))
    # The whole checkpoint, as `convert --npu` asks it: a model that takes more than text is
    # turned away on every input (`llm_npu.media_problem`).
    media = llm_npu.media_problem(hub_id, inputs)
    if media is not None:
        return _every(_not_built(media))
    # Judged by name here (`MEASURED_SIZES`); a run holds the checkpoint's own parameter
    # count to `MEASURED_PARAMETERS` (`family_problem`'s `parameters`).
    counted = Condition(
        "checkpoint",
        f"{llm_npu.MEASURED_PARAMETERS[family]:,} parameters, within "
        f"{llm_npu.PARAMETER_BAND:.0%}",
        "llm_npu.MEASURED_PARAMETERS",
    )
    text = _npu(tuple(llm_npu.NPU_SOCS), conditions=(counted,))
    return _every(text)


def _lora_file(rules: models.ModelRules) -> Cell:
    if rules.lora_slots_exporter is None:
        return _not_built(f"{rules.family} has no lora_slots_exporter")
    if rules.lora_mlp_refused:
        return Cell(
            "accepted",
            targets=("attention",),
            conditions=(
                Condition(
                    "checkpoint", rules.lora_mlp_refused, "models.ModelRules.lora_mlp_refused"
                ),
            ),
        )
    return Cell("accepted", targets=("attention", "mlp"))


# `EmbeddingFamily.modalities` names what litetune tunes the family on, in its own words.
_MODALITY: Final[Mapping[str, Input]] = {"text": TEXT, "image": IMAGES}


def _embedding(
    hub_id: str, family: embedding_models.EmbeddingFamily, inputs: tuple[Input, ...]
) -> Capabilities:
    trained = {_MODALITY[m] for m in family.modalities}

    def tune_cell(input: Input) -> Cell:
        if input in trained:
            return _accepted()
        return _not_built(f"{family.model}'s modalities are {', '.join(family.modalities)}")

    onnx_text = _accepted() if family.exported else _refused(onnx_convert.EMBEDDING_RECORD_REFUSAL)
    weights = embedding_npu.NPU_WEIGHTS
    grid: dict[Input, dict[Stage, Cell]] = {}
    for input in inputs:
        tune = tune_cell(input)
        npu: dict[Stage, Cell]
        if family.exported:
            # `--npu` is one of the flags an exported family's convert does not read.
            unread = _not_built(
                f"--npu is not read by {family.model}'s convert "
                "(embedding_models.ENCODER_EXPORT_UNREAD_FLAGS)"
            )
            npu = {NPU_QUALCOMM: unread, NPU_INTEL: unread}
        elif not tune.accepted:
            npu = {NPU_QUALCOMM: tune, NPU_INTEL: tune}
        else:

            def takes_soc(soc: str, input: Input = input) -> bool:
                if embedding_export.npu_request_problem((soc,), weights) is not None:
                    return False
                if input != IMAGES:
                    return True
                return embedding_export.npu_image_soc_problem((soc,), family.model) is None

            npu = {
                NPU_QUALCOMM: _npu(
                    tuple(s for s in embedding_npu.NPU_SOCS if takes_soc(s)), (weights,)
                ),
                NPU_INTEL: _npu(tuple(s for s in INTEL_SOCS if takes_soc(s)), (weights,)),
            }
        if input == TEXT or not family.exported:
            onnx = onnx_text
        else:
            # No exported family takes more than text today (`FAMILIES`).
            onnx = tune if not tune.accepted else _accepted()
        grid[input] = {
            TUNE: tune,
            LITERTLM: tune if not tune.accepted else _accepted(),
            ONNX: onnx,
            **npu,
            **_verify_cells(),
        }
    return Capabilities(
        hub_id=hub_id, kind="embedding", family=family.model, takes=inputs, grid=grid
    )


def _robot(hub_id: str, policy: str, inputs: tuple[Input, ...]) -> Capabilities:
    groot = policy == vla_groot.POLICY_TYPE
    pi05 = policy == vla_pi05.POLICY_TYPE
    if groot:
        onnx_recipes = vla_groot_onnx.RECIPES
    elif pi05:
        onnx_recipes = vla_pi05_onnx.RECIPES
    else:
        onnx_recipes = vla_convert.RECIPES
    problem = vla_npu.request_problem(vla_npu.NPU_SOCS, (vla_npu.PRECISION,), groot, pi05)
    npu = (
        _npu(tuple(vla_npu.NPU_SOCS), (vla_npu.PRECISION,))
        if problem is None
        else _refused(problem)
    )
    # `--recipe int4-tuned` is refused for a policy (`recipes.tuned_int4_problem`).
    tuned_refused = recipes.tuned_int4_problem(policy=True) is not None
    litertlm = tuple(r for r in vla_litert.ALIASES if not (tuned_refused and recipes.tuned(r)))
    grid: dict[Input, dict[Stage, Cell]] = {
        input: {
            TUNE: _accepted(),
            LITERTLM: _accepted(litertlm),
            ONNX: _accepted(tuple(onnx_recipes)),
            NPU_QUALCOMM: npu,
            **_verify_cells(),
        }
        for input in inputs
    }
    return Capabilities(hub_id=hub_id, kind="robot", family=policy, takes=inputs, grid=grid)


def _stt(hub_id: str, inputs: tuple[Input, ...]) -> Capabilities:
    if hub_id not in stt_dataset.MODELS:
        cell = _not_built(f"stt_dataset.MODELS has no entry for {hub_id}")
        grid: dict[Input, dict[Stage, Cell]] = {
            input: {TUNE: cell, LITERTLM: cell, ONNX: cell, **_verify_cells()} for input in inputs
        }
        return Capabilities(
            hub_id=hub_id, kind="stt", family=stt_dataset.MODEL_TYPE, takes=inputs, grid=grid
        )
    grid = {
        input: {
            TUNE: _accepted(),
            LITERTLM: _accepted(tuple(stt_litert.PRECISIONS)),
            ONNX: _accepted(tuple(stt_onnx.PRECISIONS)),
            **_verify_cells(),
        }
        for input in inputs
    }
    return Capabilities(
        hub_id=hub_id, kind="stt", family=stt_dataset.MODEL_TYPE, takes=inputs, grid=grid
    )
