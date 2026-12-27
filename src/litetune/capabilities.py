"""What litetune does with one checkpoint, asked of the tables that decide it.

Every answer here comes from a module that a command consults for the same decision:
`models.identify` and a family's `ModelRules`, the picture and audio specs
(`llm_images.picture_spec_for`, `llm_audio.audio_spec_for`), `onnx_convert.family_refusal` and
its exporters, `llm_npu.family_problem`, `embedding_models.family_of`, `stt_dataset.MODELS`,
`vla_dataset.POLICY_TYPES` and `vla_npu.request_problem`, and `prepare.DECISION_MEASURED_ONCE`.
This module holds no table of its own: a fact it reported that no command decides would be one
more copy to drift.

The answer is a grid, every input the checkpoint takes against every stage (`tune` and each
`convert`), so that "litetune converts it to ONNX" cannot be said of a checkpoint whose ONNX
folder drops its pictures. A cell is `accepted`, `refused` (the command turns it away as broken
or wrong) or `not_built` (nothing has been built or measured for it). `holes` lists the cells
the owner's rule requires and the grid does not accept: a model is supported on every input it
takes, on every conversion path, ONNX included (AGENTS.md). An NPU is not a required stage
(owner, 2026-12-26), but where one is built it takes every input the model does.

A checkpoint is named by its Hub id, and `takes` reads its `config.json`: what the checkpoint
takes is the checkpoint's own fact, not a rule's.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from litetune import (
    embedding_models,
    embedding_npu,
    embedding_vision,
    llm_audio,
    llm_images,
    llm_npu,
    models,
    onnx_convert,
    onnx_mobius,
    prepare,
    stt_dataset,
    stt_litert,
    stt_onnx,
    vla_convert,
    vla_dataset,
    vla_groot,
    vla_groot_onnx,
    vla_litert,
    vla_npu,
)
from litetune.npu_intel import INTEL_SOCS
from litetune.recipes import ALIASES
from litetune.recipes import tuned as recipe_tuned

TEXT: Final = "text"
IMAGES: Final = "images"
AUDIO: Final = "audio"
ROBOT_STATE: Final = "robot_state"
INPUTS: Final = (TEXT, IMAGES, AUDIO, ROBOT_STATE)

TUNE: Final = "tune"
LITERTLM: Final = "convert.litertlm"
ONNX: Final = "convert.onnx"
NPU_QUALCOMM: Final = "convert.npu.qualcomm"
NPU_INTEL: Final = "convert.npu.intel"
NPU_STAGES: Final = (NPU_QUALCOMM, NPU_INTEL)

Kind = Literal["llm", "embedding", "robot", "stt"]
Status = Literal["accepted", "refused", "not_built"]

# The stages a model of each kind must accept on every input it takes. An NPU is not one of
# them (owner, 2026-12-26: a model without one may be published), and `holes` holds a built
# NPU to every input on its own.
REQUIRED: Final[Mapping[Kind, tuple[str, ...]]] = {
    "llm": (TUNE, LITERTLM, ONNX),
    "embedding": (TUNE, LITERTLM, ONNX),
    "robot": (TUNE, LITERTLM, ONNX),
    "stt": (TUNE, LITERTLM, ONNX),
}


class UnknownArchitecture(ValueError):
    """A `config.json` whose inputs `takes` has no rule for."""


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
    # What the command checks on a real run that a Hub id cannot answer, where it is accepted.
    conditions: tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"

    def as_dict(self) -> dict[str, Any]:
        said: dict[str, Any] = {"status": self.status}
        for key, value in (
            ("reason", self.reason),
            ("precisions", list(self.precisions)),
            ("socs", list(self.socs)),
            ("conditions", list(self.conditions)),
        ):
            if value:
                said[key] = value
        return said


def _accepted(
    precisions: tuple[str, ...] = (),
    socs: tuple[str, ...] = (),
    conditions: tuple[str, ...] = (),
) -> Cell:
    return Cell("accepted", precisions=precisions, socs=socs, conditions=conditions)


def _refused(reason: str) -> Cell:
    return Cell("refused", reason=reason)


def _not_built(reason: str) -> Cell:
    return Cell("not_built", reason=reason)


@dataclass(frozen=True)
class Hole:
    """A cell the owner's rule needs accepted and the grid does not accept."""

    input: str
    stage: str
    cell: Cell


@dataclass(frozen=True)
class Capabilities:
    """The grid for one checkpoint, and the facts beside it that are not per input."""

    hub_id: str
    kind: Kind
    # `ModelRules.family` for a language model; the embedding family's id, the policy type
    # (`vla_dataset.POLICY_TYPES`) or "whisper" otherwise; None for a model no rule names.
    family: str | None
    takes: tuple[str, ...]
    grid: Mapping[str, Mapping[str, Cell]]
    # A LoRA file on a shared base (`--delivery adapter`): "attention+mlp", "attention" or
    # "refused"; None where the kind has no such path.
    lora_file: str | None = None
    lora_file_reason: str = ""
    # The call format the runtime's tool path reads (`ModelRules.wire_format`) where the rule
    # claims this checkpoint's tool path; None otherwise.
    tool_calls: str | None = None
    # The checkpoints of this family whose decisions were measured (`DECISION_MEASURED_ONCE`).
    decisions_measured: tuple[str, ...] = field(default_factory=tuple)

    def cell(self, input: str, stage: str) -> Cell | None:
        return self.grid.get(input, {}).get(stage)

    @property
    def stages(self) -> tuple[str, ...]:
        seen: list[str] = []
        for row in self.grid.values():
            seen.extend(s for s in row if s not in seen)
        return tuple(seen)

    def holes(self) -> list[Hole]:
        """The cells the owner's rule requires that are not accepted.

        Every required stage of the kind must accept every input the checkpoint takes. A stage
        that is not required (an NPU) is held to every input only where it accepts the first
        one (text, or a Whisper's audio): where it is built at all.
        """
        found: list[Hole] = []
        required = REQUIRED[self.kind]
        optional = [stage for stage in self.stages if stage not in required]
        built = [s for s in optional if (c := self.cell(self.takes[0], s)) and c.accepted]
        for stage in (*required, *built):
            for input in self.takes:
                got = self.cell(input, stage)
                if got is None:
                    got = _not_built(f"{stage} has no path for {input}")
                if not got.accepted:
                    found.append(Hole(input, stage, got))
        return found

    def as_dict(self) -> dict[str, Any]:
        return {
            "hub_id": self.hub_id,
            "kind": self.kind,
            "family": self.family,
            "takes": list(self.takes),
            "grid": {
                input: {stage: cell.as_dict() for stage, cell in row.items()}
                for input, row in self.grid.items()
            },
            "lora_file": self.lora_file,
            "lora_file_reason": self.lora_file_reason,
            "tool_calls": self.tool_calls,
            "decisions_measured": list(self.decisions_measured),
        }


# -- what the checkpoint takes --------------------------------------------------------------


def takes(config: Mapping[str, Any]) -> tuple[str, ...]:
    """The inputs a checkpoint takes, from its own `config.json`.

    A Whisper takes audio by its architecture and has no `audio_config`; a robot policy
    declares its cameras and state as `input_features` and takes its instruction as text; any
    other model takes text, and pictures and audio where its config carries a `vision_config`
    or an `audio_config`. A config with neither a `model_type` nor a policy `type` is refused
    rather than read as text, and `of` refuses a language model no rule of `models` names: an
    architecture litetune does not know is an error, never "text".
    """
    policy = config.get("type")
    if policy in vla_dataset.POLICY_TYPES:
        features = config.get("input_features")
        if not isinstance(features, Mapping) or not features:
            raise UnknownArchitecture(f"a {policy} policy's config.json declares no input_features")
        kinds = {
            feature.get("type") for feature in features.values() if isinstance(feature, Mapping)
        }
        said = [TEXT]
        if "VISUAL" in kinds:
            said.append(IMAGES)
        if "STATE" in kinds:
            said.append(ROBOT_STATE)
        return tuple(said)
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        raise UnknownArchitecture(
            "the config.json names no model_type and no policy type; litetune will not guess "
            "what it takes"
        )
    if model_type == stt_dataset.MODEL_TYPE:
        return (AUDIO,)
    said = [TEXT]
    if config.get("vision_config") is not None:
        said.append(IMAGES)
    if config.get("audio_config") is not None:
        said.append(AUDIO)
    return tuple(said)


# -- the grid, by kind ----------------------------------------------------------------------


def of(hub_id: str, config: Mapping[str, Any]) -> Capabilities:
    """The grid for the checkpoint `hub_id`, whose `config.json` is `config`."""
    inputs = takes(config)
    if config.get("type") in vla_dataset.POLICY_TYPES:
        return _robot(hub_id, str(config["type"]), inputs)
    if config.get("model_type") == stt_dataset.MODEL_TYPE:
        return _stt(hub_id, inputs)
    family = embedding_models.family_of(hub_id)
    if family is not None:
        return _embedding(hub_id, family, inputs)
    return _llm(hub_id, inputs)


_LITERTLM_PRECISIONS: Final = tuple(ALIASES)
_ONNX_PRECISIONS: Final = (*onnx_convert.RECIPES, onnx_convert.TUNED_RECIPE)


def _llm(hub_id: str, inputs: tuple[str, ...]) -> Capabilities:
    rules = models.identify(hub_id)
    if rules is None:
        raise UnknownArchitecture(f"{hub_id}: {models.UNKNOWN_FAMILY}")
    family = rules.family
    picture = llm_images.picture_spec_for(hub_id)
    audio = llm_audio.audio_spec_for(hub_id)

    def media(spec: Any, what: str) -> Cell:
        if spec is not None:
            return _accepted()
        return _not_built(f"{_spec_table(what)} has no entry for {hub_id}")

    tune: dict[str, Cell] = {
        TEXT: _accepted(),
        IMAGES: media(picture, "pictures"),
        AUDIO: media(audio, "audio clips"),
    }
    litertlm: dict[str, Cell] = {
        TEXT: _accepted(_LITERTLM_PRECISIONS),
        IMAGES: _accepted(_LITERTLM_PRECISIONS) if picture is not None else tune[IMAGES],
        AUDIO: _accepted(_LITERTLM_PRECISIONS) if audio is not None else tune[AUDIO],
    }
    onnx = _llm_onnx(hub_id, family, picture, audio)
    npu = _llm_npu(hub_id, family)
    grid = {
        input: {TUNE: tune[input], LITERTLM: litertlm[input], ONNX: onnx[input], **npu[input]}
        for input in (TEXT, IMAGES, AUDIO)
        if input in inputs
    }
    lora_file, lora_reason = _lora_file(rules)
    tool_calls = rules.wire_format if rules.claims_tool_path(hub_id) else None
    measured = prepare.DECISION_MEASURED_ONCE.get(family, ())
    return Capabilities(
        hub_id=hub_id,
        kind="llm",
        family=family,
        takes=inputs,
        grid=grid,
        lora_file=lora_file,
        lora_file_reason=lora_reason,
        tool_calls=tool_calls,
        decisions_measured=tuple(measured),
    )


def _spec_table(what: str) -> str:
    # Where `tune` looks for the checkpoint's picture or audio spec (`picture_spec_for`,
    # `audio_spec_for`, both by exact id).
    return "llm_audio.AUDIO_SPECS" if what == "audio clips" else "llm_images.PICTURE_SPECS"


def _llm_onnx(hub_id: str, family: str, picture: Any, audio: Any) -> dict[str, Cell]:
    refusal = onnx_convert.family_refusal(family, hub_id)
    if refusal is not None:
        refused = family in onnx_convert.REFUSED_FAMILIES
        cell = _refused(refusal) if refused else _not_built(refusal)
        return {TEXT: cell, IMAGES: cell, AUDIO: cell}
    exporter = onnx_convert.exporter_for(family)
    text = _accepted(_ONNX_PRECISIONS)
    if isinstance(exporter, onnx_mobius.MobiusPath):
        images = (
            text
            if picture is not None
            else _not_built(f"{_spec_table('pictures')} has no entry for {hub_id}")
        )
        if not exporter.takes_audio:
            sound = _not_built(f"the {family} MobiusPath does not take audio (takes_audio)")
        elif audio is None:
            sound = _not_built(f"{_spec_table('audio clips')} has no entry for {hub_id}")
        else:
            sound = text
        return {TEXT: text, IMAGES: images, AUDIO: sound}
    if family not in onnx_convert.PICTURE_SIZES:
        images = _not_built(f"onnx_convert.PICTURE_SIZES has no entry for {family}")
    elif picture is None:
        images = _not_built(f"{_spec_table('pictures')} has no entry for {hub_id}")
    else:
        images = text
    sound = _not_built(f"the {family} builder path is not a MobiusPath; only one takes audio")
    return {TEXT: text, IMAGES: images, AUDIO: sound}


def _llm_npu(hub_id: str, family: str) -> dict[str, dict[str, Cell]]:
    problem = llm_npu.family_problem(family, hub_id)
    if problem is None:
        # Judged by name here (`MEASURED_SIZES`); a run holds the checkpoint's own parameter
        # count to `MEASURED_PARAMETERS` (`family_problem`'s `parameters`).
        text = _accepted(
            socs=tuple(llm_npu.NPU_SOCS),
            conditions=(
                f"parameter count {llm_npu.MEASURED_PARAMETERS[family]:,} "
                f"(llm_npu.MEASURED_PARAMETERS, band {llm_npu.PARAMETER_BAND:.0%})",
            ),
        )
        # `llm_npu` compiles the language model; no picture or audio encoder is compiled.
        media = _not_built("llm_npu compiles no picture or audio encoder")
        return {
            TEXT: {NPU_QUALCOMM: text},
            IMAGES: {NPU_QUALCOMM: media},
            AUDIO: {NPU_QUALCOMM: media},
        }
    cell = _refused(problem) if family in llm_npu.BLOCKED else _not_built(problem)
    return {input: {NPU_QUALCOMM: cell} for input in (TEXT, IMAGES, AUDIO)}


def _lora_file(rules: models.ModelRules) -> tuple[str | None, str]:
    if rules.lora_slots_exporter is None:
        return "refused", f"{rules.family} has no lora_slots_exporter"
    if rules.lora_mlp_refused:
        return "attention", rules.lora_mlp_refused
    return "attention+mlp", ""


def _embedding(
    hub_id: str, family: embedding_models.EmbeddingFamily, inputs: tuple[str, ...]
) -> Capabilities:
    trained = {TEXT: "text", IMAGES: "image"}

    def tune_cell(input: str) -> Cell:
        if trained.get(input) in family.modalities:
            return _accepted()
        return _not_built(f"{family.model}'s modalities are {', '.join(family.modalities)}")

    onnx_text = (
        _accepted()
        if family.exported
        # `onnx_convert.record_refusal`'s words for an embedding record; PR 1b moves them
        # into a predicate this calls.
        else _refused(
            "the checkpoint is an embedding one of a family convert onnx does not export; "
            "this path builds generation models"
        )
    )
    grafted = family.convert == embedding_models.GRAFT
    npu_weights = (embedding_npu.NPU_WEIGHTS,)
    # A picture checkpoint's Qualcomm file is Google's text-vision file for the SoC, pinned in
    # `VISION_NPU_FILES`; an Intel one splices into Google's PTL file or compiles both encoders
    # (`embedding_export`, the `unpinned` check).
    qualcomm = {
        TEXT: tuple(embedding_npu.NPU_SOCS),
        IMAGES: tuple(s for s in embedding_npu.NPU_SOCS if s in embedding_vision.VISION_NPU_FILES),
    }
    grid: dict[str, dict[str, Cell]] = {}
    for input in inputs:
        tune = tune_cell(input)
        if not grafted:
            no_npu = _not_built(f"{family.model} is not a graft; embedding_npu compiles a graft")
            npu = {NPU_QUALCOMM: no_npu, NPU_INTEL: no_npu}
        elif not tune.accepted:
            npu = {NPU_QUALCOMM: tune, NPU_INTEL: tune}
        else:
            npu = {
                NPU_QUALCOMM: _accepted(npu_weights, qualcomm[input]),
                NPU_INTEL: _accepted(npu_weights, tuple(INTEL_SOCS)),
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
        }
    return Capabilities(
        hub_id=hub_id, kind="embedding", family=family.model, takes=inputs, grid=grid
    )


def _robot(hub_id: str, policy: str, inputs: tuple[str, ...]) -> Capabilities:
    groot = policy == vla_groot.POLICY_TYPE
    onnx_recipes = vla_groot_onnx.RECIPES if groot else vla_convert.RECIPES
    problem = vla_npu.request_problem(vla_npu.NPU_SOCS, (vla_npu.PRECISION,), groot)
    npu = (
        _accepted(precisions=(vla_npu.PRECISION,), socs=tuple(vla_npu.NPU_SOCS))
        if problem is None
        else _refused(problem)
    )
    grid = {
        input: {
            TUNE: _accepted(),
            # `--recipe int4-tuned` is refused for a policy (`cli._tuned_int4_problem`).
            LITERTLM: _accepted(tuple(r for r in vla_litert.ALIASES if not recipe_tuned(r))),
            ONNX: _accepted(tuple(onnx_recipes)),
            NPU_QUALCOMM: npu,
        }
        for input in inputs
    }
    return Capabilities(hub_id=hub_id, kind="robot", family=policy, takes=inputs, grid=grid)


def _stt(hub_id: str, inputs: tuple[str, ...]) -> Capabilities:
    if hub_id not in stt_dataset.MODELS:
        cell = _not_built(f"stt_dataset.MODELS has no entry for {hub_id}")
        grid = {input: {TUNE: cell, LITERTLM: cell, ONNX: cell} for input in inputs}
        return Capabilities(
            hub_id=hub_id, kind="stt", family=stt_dataset.MODEL_TYPE, takes=inputs, grid=grid
        )
    grid = {
        input: {
            TUNE: _accepted(),
            LITERTLM: _accepted(tuple(stt_litert.PRECISIONS)),
            ONNX: _accepted(tuple(stt_onnx.PRECISIONS)),
        }
        for input in inputs
    }
    return Capabilities(
        hub_id=hub_id, kind="stt", family=stt_dataset.MODEL_TYPE, takes=inputs, grid=grid
    )
