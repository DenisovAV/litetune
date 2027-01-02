"""GPTQ for `convert litertlm`'s block-32 int4 recipes, and the check that the bundle holds it.

Round-to-nearest block-32 int4 cost a tuned gemma-3-270m-it 0.430 exact match on banking77 and
a tuned Qwen3-0.6B 0.043 (MEASUREMENTS.md, "int4 by GPTQ"). The same files with GPTQ's
integers in place of rounded ones measured within noise of the float twin. So for the block-32
int4 recipes (`dynamic_wi4b32_afp32`, and `dynamic_wi4b32_emb8_afp32`, which `int4` stands for)
`convert` now:

1. picks calibration rows (`calibration_source`): `--calibration-data` when given, else the
   training split `tune` recorded beside the checkpoint (`<output>/tune.json`, `request.data`);
2. runs GPTQ in torch inside the export environment (`GPTQ_SCRIPT`, arithmetic in
   `gptq_core`), layer by layer, on the grid litert-quantizer's blockwise int4 stores, and
   writes a float checkpoint whose fully connected weights are exactly those integers times
   their scales;
3. exports that checkpoint with the readback rules (`recipes.readback_recipe`), which read the
   integers back instead of rounding;
4. reads the shipped `.litertlm` and requires every int4 fully connected weight in it to equal
   one the GPTQ step wrote, value for value (`COMPARE_SCRIPT`); a bundle that does not is
   failed, not shipped.

An output projection tied to the embedding table gets its own copy, GPTQ'd, when the embedding
is a section of its own (litetune's default), and also when a recipe of the sweep keeps the lookup
at int8 (`dynamic_wi4b32_emb8_afp32`): that lookup has a table of its own, so the table is stored
twice whatever GPTQ does (`export.ExportRequest.unties_head`). Otherwise, with
`--no-externalize-embedder`, the lookup and the projection read one table: GPTQ leaves it tied
and rounds it to nearest (min-max); GPTQ'd as the projection, the one table cost a tuned
gemma-3-270m-it 0.0333 exact match more than an int8 table beside a GPTQ'd projection. The
lookup is read back by the rule the projection is, so the table is stored once, and the bundle
check requires that.

A checkpoint `tune` left no record of its own beside (a base model) calibrates on general text
(`GENERAL_TEXT`, `general_text`) where the caller asks for it (`convert` does; LoRA bases do
not). Otherwise, without calibration rows, or with fewer than `MIN_ROWS` usable ones, the model
writes its own where the caller allows it (`SELF_GENERATED`). Where GPTQ cannot apply to the
checkpoint -- one that does not load as a causal language model, a fully connected weight whose
input width is not a multiple of 32, a readback export the exporter refuses, rows the model
could not write -- the recipe fails and nothing is exported for it; the report says why
(`Int4Weights.reason`). Single layers GPTQ has no input statistics for (never reached by the
calibration rows, or outside the decoder layers but inside the module that holds them) are rounded
to nearest on the same grid and named in the report. Fully connected weights outside that module
(encoders beside the language model) are left out of GPTQ and counted in the report: a text
bundle does not hold them, and one that does -- a checkpoint trained on pictures or audio --
holds them as the exporter quantizes them itself.

A GPTQ step that does not run to its answer -- out of time, killed, crashed, not started, out
of memory or disk, its report unreadable, a saved checkpoint missing the weights it wrote -- is
not one of those: rounding to nearest in its place would ship a worse
file than the same command makes on a machine that finishes. Such a step is `GPTQ_UNFINISHED`,
and the recipe is not exported at all (`export.export_recipe`). By default the step has no time
limit (`export.ExportRequest.gptq_timeout_s`); it reports each decoder layer as it finishes
(`GptqProgressWatcher`), so a long one is seen to move. A step an earlier attempt of the same
convert finished, with the same inputs, is not run again (`int4_resume`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from litetune import envs, general_text, int4_resume, models, owned
from litetune.events import EventStream
from litetune.progress import POLL_S, PROGRESS_FILE_NAME, ProgressWatcher, fresh_progress_file
from litetune.prompt_mode import RENDERING_SOURCE, PromptMode

if TYPE_CHECKING:
    from litetune.llm_images import PictureSpec

logger = logging.getLogger(__name__)

GPTQ = "gptq"
ROUND_TO_NEAREST = "round_to_nearest"
# The GPTQ step was to run and did not give its answer (out of time, killed, crashed, not
# started, out of memory or disk, its report unreadable, a saved checkpoint missing the weights
# it wrote): no weights, GPTQ's or rounded, come of it.
GPTQ_UNFINISHED = "gptq_unfinished"
# The output projection's `method` in the step's report where it is left in float for the
# readback rules to round to int8 per channel (`recipes.head_int8`).
HEAD_INT8_METHOD = "quantizer int8 channelwise"

# Beside the recipes' directories in the output directory; the leading underscore is one a
# recipe's directory name cannot start with (`export._RECIPE_NAME_RE`).
WORK_DIR_NAME = "_litetune-int4-gptq"
CHECKPOINT_DIR_NAME = "checkpoint"
REPORT_NAME = "gptq.json"
# Which grid GPTQ puts the weights on. LITERT_GRID: symmetric blocks of `gptq_core.GROUP`, one
# bf16-mantissa scale each, the grid litert-quantizer's blockwise int4 stores. ONNX_GRID: codes
# 0..15 with one float32 scale and one zero point per row and `ONNX_BLOCK` columns, the grid the
# onnxruntime-genai builder's int4 MatMulNBits holds (k_quant: 4 bits, block_size 32, a
# zero_points input; read from a gemma-3-270m-it folder `convert onnx` built, 2026-12-23).
LITERT_GRID = "litert"
ONNX_GRID = "onnx"
ONNX_BLOCK = 32
# ONNX_GRID's result: one safetensors file of `<module>.codes` (uint8), `<module>.scales`
# (float32) and `<module>.zeros` (uint8), for the decoder layers' linear weights only.
CODES_NAME = "codes.safetensors"
CORE_FILE = Path(__file__).with_name("gptq_core.py")

# Calibration: how many rows, drawn how, and the fewest worth calibrating on. 256 rows of
# banking77 (12,752 tokens on gemma-3-270m-it, 12,234 on Qwen3-0.6B) is what was measured.
CALIBRATION_ROWS = 256
MIN_ROWS = 16
SEED = 0
MAX_TOKENS = 512
BATCH = 8

TUNE_REPORT = "tune.json"
TRAIN_CONFIG = "train_config.json"
FROM_FLAG = "--calibration-data"
FROM_TUNE = "tune record"
# Rows the model writes itself (`GPTQ_SCRIPT`'s `generated_rows`): for a checkpoint no rows were
# named for and `tune` recorded none -- a LoRA base, shared by adapters of tasks it has not seen.
SELF_GENERATED = "self-generated"
GENERAL_TEXT = "general text"
GENERATED_NAME = "generated.jsonl"
GENERATE = {
    "temperature": 1.0,
    # top-k, not top-p: nucleus sampling sorts the whole vocabulary at every step (262,144
    # tokens on Gemma 3); top-k selects the k largest without sorting the rest.
    "top_k": 64,
    "max_new_prompt": 64,
    "max_new_completion": 128,
    "batch": 16,
}


@dataclass(frozen=True)
class CalibrationSource:
    """Where the calibration rows come from: a path and how it was found, or why there is none."""

    path: Path | None
    origin: str | None
    detail: str

    def as_dict(self) -> dict[str, Any]:
        digest = None
        if self.path is not None and self.path.is_file():
            digest = "sha256:" + hashlib.sha256(self.path.read_bytes()).hexdigest()
        return {
            "path": str(self.path) if self.path is not None else None,
            "sha256": digest,
            "origin": self.origin,
            "detail": self.detail,
        }


def _recorded_base(model: Path) -> str | None:
    """The base the checkpoint's own `litetune.json` names, or None where it names none or
    cannot be read."""
    try:
        read = models.read_training_record(str(model))
    except (OSError, ValueError):
        return None
    base = read[0].get("base_model") if read is not None else None
    return base if isinstance(base, str) and base else None


def _record_of_another(model: Path, record: Mapping[str, Any]) -> str | None:
    """Why `record`, read beside the checkpoint at `model` (`_tune_records`), is provably of
    another checkpoint, or None: its `model_dir`, an absolute path still on this machine, is
    not this checkpoint, or it and the checkpoint's `litetune.json` name different bases. A
    `model_dir` no longer there proves nothing: a checkpoint moved with the records beside it
    is read from them. Asked of the records read as evidence of pictures
    (`picture_evidence`); the training split is found as before pictures were
    (`_recorded_split`)."""
    model_dir = record.get("model_dir")
    if isinstance(model_dir, str):
        recorded = Path(model_dir)
        if recorded.is_absolute():
            try:
                same = os.path.samefile(recorded, model)
            except OSError:
                # Not there (or not to be looked at): nothing proves it is another checkpoint.
                same = True
            if not same:
                return f"is the record of {model_dir}, which is on this machine and is not {model}"
    trained = record.get("model")
    base = _recorded_base(model)
    if isinstance(trained, str) and trained and base and trained.casefold() != base.casefold():
        return f"is the record of a run on {trained}, and {model}'s litetune.json names {base}"
    return None


def _tune_records(model: Path) -> tuple[list[tuple[Path, dict[str, Any]]], str]:
    """What `tune` wrote beside the checkpoint at `model`: its config and its report's request,
    each with the file it came from, those that belong to this checkpoint; or why there are none.
    """
    if not (model / models.PROVENANCE_NAME).is_file():
        return [], f"{model} has no {models.PROVENANCE_NAME}, so `tune` did not write it"
    found: list[tuple[Path, dict[str, Any]]] = []
    said = []
    for name in (TRAIN_CONFIG, TUNE_REPORT):
        path = model.parent / name
        if not path.is_file():
            said.append(f"no {name} beside the checkpoint")
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except RecursionError:
            # Nested past the interpreter's limit: unreadable, as `models` reads it.
            said.append(f"{path} could not be read: it is nested too deeply")
            continue
        except (OSError, ValueError) as exc:
            said.append(f"{path} could not be read: {exc}")
            continue
        if not isinstance(data, dict):
            said.append(f"{path} holds {type(data).__name__} JSON, not an object")
            continue
        record = data.get("request") if name == TUNE_REPORT else data
        if not isinstance(record, dict):
            said.append(f"{path} records no request")
            continue
        model_dir = record.get("model_dir")
        if isinstance(model_dir, str) and Path(model_dir).name != model.name:
            said.append(f"{path} is the record of {model_dir}, not of {model}")
            continue
        found.append((path, record))
    return found, "; ".join(said)


def _has_own_record(model: Path) -> bool:
    """Whether a record `tune` wrote may be this checkpoint's: one beside it that names it, or
    one that cannot be read to tell. A file beside a checkpoint `tune` did not write (no
    `litetune.json`), or one naming another checkpoint, is no record of this one
    (`_tune_records`)."""
    if not (model / models.PROVENANCE_NAME).is_file():
        return False
    for name in (TRAIN_CONFIG, TUNE_REPORT):
        path = model.parent / name
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return True
        record = data.get("request") if isinstance(data, dict) and name == TUNE_REPORT else data
        if not isinstance(record, dict):
            return True
        model_dir = record.get("model_dir")
        if isinstance(model_dir, str) and Path(model_dir).name != model.name:
            continue
        return True
    return False


def _recorded_split(model: Path) -> tuple[Path | None, str]:
    """The training data `tune` recorded for the checkpoint at `model`, or why there is none.

    An absolute path is taken as recorded; a relative one only beside the record, never
    against the directory `convert` happens to run in.
    """
    records, said = _tune_records(model)
    if not records:
        return None, said
    for path, record in records:
        data = record.get("data")
        if not isinstance(data, str) or not data:
            continue
        candidate = Path(data) if Path(data).is_absolute() else path.parent / data
        if candidate.is_file():
            return candidate, f"the training split {path} records"
        return None, f"{path} records the training split {candidate}, which is not on this machine"
    return None, f"{records[0][0]} records no training data"


def recorded_paths(model: str) -> list[Path]:
    """Every path the records beside `model` could put in a reason: the record files, the
    folder they are in, the checkpoint each names and the training split, found on this
    machine or not, and whether or not the record belongs to this checkpoint.

    A report that says why there are no rows quotes these, so the caller keeps them out of
    anything it publishes.
    """
    folder = Path(model).parent
    named: list[Path] = [folder]
    for name in (TRAIN_CONFIG, TUNE_REPORT):
        path = folder / name
        named.append(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        record = data.get("request") if name == TUNE_REPORT and isinstance(data, dict) else data
        if not isinstance(record, dict):
            continue
        for key in ("model_dir", "data"):
            value = record.get(key)
            if isinstance(value, str) and value:
                named.append(Path(value) if Path(value).is_absolute() else folder / value)
    return named


class PictureRecordError(ValueError):
    """The checkpoint says it was trained on pictures and how cannot be read, or the records
    beside it say otherwise: its int4 is not made, rather than calibrated on text."""


# What a `train_config.json` beside a picture checkpoint may hold under `images` beyond the
# settings the record and the model's spec pin (`checkpoint_pictures`): what `tune` wrote there
# for its own merge and record (`TuneRequest.picture_spec`), which no row is rendered by.
# Anything else is refused: a setting the pinned spec does not give is one the rows would be
# rendered by with nothing to hold it to.
UNPINNED_PICTURE_FIELDS = frozenset({"processor_files", "frozen_prefixes"})


def _picture_spec_of(model: str, base_model: str | None) -> PictureSpec | None:
    """The spec of a model `tune` trains on pictures that `model` is, by its record's base or
    its id, or `base_model` names, by id or family; else None. Gemma 4 E2B's among them."""
    from litetune import llm_images

    for name in (model, base_model):
        if not name:
            continue
        try:
            spec = llm_images.picture_spec_for(name) or llm_images.image_family_spec(name)
        except (OSError, ValueError):
            spec = None
        if spec is not None:
            return spec
    return None


def _gptq_picture_spec(model: str, base_model: str | None) -> PictureSpec | None:
    """`_picture_spec_of`, where it is the spec of a model whose GPTQ calibrates on pictures
    (`PictureSpec.gptq_pictures`); else None."""
    spec = _picture_spec_of(model, base_model)
    return spec if spec is not None and spec.gptq_pictures else None


def _beside_name(path: Path, checkpoint: str = "it") -> str:
    """How a record beside the checkpoint is named where it says something of pictures."""
    request = " (its request)" if path.name == TUNE_REPORT else ""
    return f"the {path.name} beside {checkpoint}{request}"


@dataclass(frozen=True)
class PictureEvidence:
    """What says whether the checkpoint at `model` was trained on pictures, apart from its
    `litetune.json` `images`: the bundle template `tune` keeps beside a picture run's
    checkpoint (`llm_images.template_file`), the `images` of each record beside it that belongs
    to it and is not provably another's (`_tune_records`, `_record_of_another`: the
    `train_config.json`, and the request in `tune.json`, which `tune` writes the same; `None`
    there is a text run, an absent key is nothing said), and
    the spec of a model whose GPTQ calibrates on pictures, where it is one."""

    kept_template: bool
    beside: tuple[tuple[Path, Any], ...]
    spec: PictureSpec | None

    def beside_pictures(self) -> list[Path]:
        """The records beside the checkpoint whose `images` are not null."""
        return [path for path, images in self.beside if images is not None]

    def of_pictures(self) -> list[str]:
        """Each piece of this that says the checkpoint is of a picture run, said."""
        from litetune import llm_images

        said = []
        if self.kept_template:
            said.append(
                f"it keeps {llm_images.TEMPLATE_FILE}, which `tune` writes for a run on "
                "pictures or audio"
            )
        said += [f"{_beside_name(path)} records 'images'" for path in self.beside_pictures()]
        if self.spec is not None:
            said.append(f"it is of {self.spec.model}'s family, which `tune` trains on pictures")
        return said


def _may_be_of_pictures(model: str, base_model: str | None, *, kept: bool) -> bool:
    """Whether the checkpoint at `model` may be of a picture run, so that the records beside it
    are read: it keeps the bundle template; or its `litetune.json` reads and it is of a model
    whose GPTQ calibrates on pictures (`_gptq_picture_spec`); or that file cannot be read and
    it is of a model `tune` trains on pictures (`_picture_spec_of`), or `--base-model`
    (`base_model`) names no family litetune knows, so that which model it is of is unknown."""
    if kept:
        return True
    try:
        models.read_training_record(model)
    except (OSError, ValueError):
        # Unreadable: what is beside it is all there is (export's `_recorded_images`), so a
        # model of a picture family, Gemma 4's included, has its records read.
        if _picture_spec_of(model, base_model) is not None:
            return True
        if not base_model:
            return True
        try:
            return models.identify(base_model) is None
        except (OSError, ValueError):
            return True
    # Readable: only a model whose GPTQ calibrates on pictures has what is beside it weighed
    # (`picture_evidence_problem`); Gemma 4's family, Bolt's among it, is read as on main.
    return _gptq_picture_spec(model, base_model) is not None


def _audio_run(model: str) -> bool:
    """Whether the checkpoint at `model` records an `audio` run in its `litetune.json`
    (`llm_audio.RECORD_KEY`, not null, and no `images`); False where the file is absent or
    cannot be read."""
    from litetune import llm_audio, llm_images

    try:
        read = models.read_training_record(model)
    except (OSError, ValueError):
        return False
    # One that records pictures too is no audio run: `llm_audio.audio_record` refuses it.
    return (
        read is not None
        and read[0].get(llm_audio.RECORD_KEY) is not None
        and read[0].get(llm_images.RECORD_KEY) is None
    )


def checkpoint_audio(model: str, base_model: str | None = None) -> dict[str, Any] | None:
    """The audio spec the checkpoint at `model` was trained with, for a model whose GPTQ
    calibrates on its media (`llm_images.PictureSpec.gptq_pictures`, Gemma 4's audio models);
    None for any other checkpoint, which calibrates on pictures (`checkpoint_pictures`) or text.

    Read where `convert` reads it: the `litetune.json` `audio` record (`llm_audio.audio_record`,
    held to its model's spec), whose template the rows are rendered with, and the settings
    `tune` trained with (`tune.audio_script_spec`). A record that cannot be read is refused."""
    from litetune import llm_audio
    from litetune.tune import audio_script_spec

    try:
        record = llm_audio.audio_record(model)
    except llm_audio.AudioRowError as exc:
        raise PictureRecordError(
            f"{model}: its audio record could not be read ({type(exc).__name__}: {exc})"
        ) from exc
    except (OSError, ValueError) as exc:
        # Unreadable: whether it was trained on clips is unknown. A model of a family that takes
        # them, or one that keeps the template `tune` writes for a run on clips or pictures, is
        # refused rather than calibrated on its rows' text, which would fit GPTQ to inputs it may
        # not have been trained on. A text checkpoint is calibrated on text, as it always was.
        from litetune import llm_images

        spec = _picture_spec_of(model, base_model)
        kept = (Path(model) / llm_images.TEMPLATE_FILE).is_file()
        if (spec is not None and spec.takes_audio) or (spec is None and kept):
            said = (
                f"of {spec.model}'s family, which takes clips"
                if spec is not None
                else f"of no family litetune can name, and it keeps {llm_images.TEMPLATE_FILE}"
            )
            raise PictureRecordError(
                f"{model}: its litetune.json could not be read ({type(exc).__name__}: {exc}), "
                "so whether it was trained on audio clips, and its GPTQ is to calibrate on "
                f"them, is unknown; it is {said}"
            ) from exc
        return None
    if record is None:
        return None
    read = models.read_training_record(model)
    base = read[0].get("base_model") if read is not None else None
    named = base_model or (base if isinstance(base, str) else None)
    spec = llm_audio.audio_spec_for(named)
    if spec is None:
        # Trained on clips, of a model that cannot be named: calibrating it on its rows' text
        # would leave GPTQ fitted to inputs it was not trained on, said nowhere.
        raise PictureRecordError(
            f"{model}: its litetune.json records an audio run, and neither its base_model nor "
            f"--base-model ({named!r}) names a model litetune trains on audio clips, whose "
            "settings its rows would be rendered with"
        )
    if not spec.gptq_pictures:
        return None
    built = audio_script_spec(spec.model)
    if record.get("template_sha256") != built["template_sha256"]:
        raise PictureRecordError(
            f"{model}: its audio record gives template {record.get('template_sha256')!r}, and "
            f"{spec.model}'s spec {built['template_sha256']}"
        )
    built["template_file"] = record.get("template_file") or built["template_file"]
    return built


def audio_rows_problem(model: str, source: CalibrationSource) -> str | None:
    """Why the rows of `source` cannot calibrate the checkpoint at `model`, which `tune` trained
    on audio clips (`checkpoint_audio`), or None: as `picture_rows_problem`, for clips."""
    from litetune import llm_audio, llm_images

    if source.path is None:
        return (
            f"{model} was trained on audio clips, and there are no rows with their clips to "
            f"calibrate it on ({source.detail}); rows the model writes itself are text, which "
            "it was not trained on. Pass the training split with --calibration-data"
        )
    try:
        refs = llm_images.split_media(source.path, media=llm_audio.FAMILY_MEDIA)
    except (OSError, ValueError) as exc:
        return f"the calibration rows' audio clips were refused: {exc}"
    if refs is None or not any(ref.kind == llm_audio.RECORD_KEY for ref in refs):
        return (
            f"{model} was trained on audio clips, and the calibration rows ({source.detail}) "
            "carry none: calibrated on text, its int4 would be fitted to rows it was not "
            "trained on. Pass rows with their clips, such as the training split `tune` recorded"
        )
    return None


def unseen_video_problem(
    model: str, source: CalibrationSource, base_model: str | None = None
) -> str | None:
    """Why the rows of `source` cannot calibrate the checkpoint at `model` where it was not
    trained on pictures (`checkpoint_pictures` is None, so `picture_rows_problem` does not read
    them): any of them carries a video, which a text or audio checkpoint's rows are rendered
    without, so its int4 would be fitted to their text alone. None for rows the model writes
    itself and for rows without one. `base_model` is `--base-model`."""
    from litetune import llm_video

    if source.path is None:
        return None
    try:
        unseen = llm_video.video_rows_in(source.path)
    except (OSError, UnicodeDecodeError) as exc:
        return f"the calibration rows ({source.detail}) could not be read for videos: {exc}"
    if not unseen:
        return None
    return f"the calibration rows ({source.detail}): " + llm_video.unseen_videos(
        base_model or model, unseen, "fit its int4 to"
    )


def decision_rows_problem(model: str, source: CalibrationSource) -> str | None:
    """Why the rows of `source` cannot calibrate the decision checkpoint at `model`, or None.

    A row whose prompt ends with the recorded decision's question and options is checked as
    `tune` checks it (`decisions.rendered_state_problem`). The split `tune` recorded
    (`FROM_TUNE`) is the one it trained the decision on, so there every row is checked; in
    rows given by `--calibration-data` any other row is taken as it is, as is every row of a
    checkpoint that records no decision."""
    from litetune.decisions import DecisionError, decision_from, rendered_state_problem

    if source.path is None or not source.path.is_file():
        return None
    try:
        read = models.read_training_record(model)
    except (OSError, ValueError):
        return None
    if read is None or read[0].get("decision") is None:
        return None
    try:
        decision = decision_from(read[0]["decision"], str(read[1]))
    except DecisionError as exc:
        return str(exc)
    suffix = decision.render("")
    try:
        lines = source.path.read_bytes().decode("utf-8").split("\n")
    except (OSError, UnicodeDecodeError) as exc:
        return f"the calibration rows ({source.detail}) could not be read: {exc}"
    for lineno, line in enumerate(lines, 1):
        try:
            row = json.loads(line) if line.strip() else None
        except ValueError:
            continue
        prompt = row.get("prompt") if isinstance(row, dict) else None
        if not isinstance(prompt, str):
            continue
        if source.origin != FROM_TUNE and not prompt.endswith(suffix):
            continue
        problem = rendered_state_problem(prompt, decision)
        if problem is not None:
            return f"the calibration rows ({source.detail}), line {lineno}: {problem}"
    return None


def picture_evidence(model: str, base_model: str | None = None) -> PictureEvidence:
    """`PictureEvidence` for the checkpoint at `model`; `base_model` is `--base-model`.

    The records beside the checkpoint are read only where it may be of pictures
    (`_may_be_of_pictures`). A text checkpoint of any other model is converted without opening
    them, as before pictures were."""
    from litetune import llm_images

    # The bundle template an audio run keeps beside its checkpoint says nothing of pictures
    # (`_audio_run`): Gemma 4's audio models calibrate on pictures too, and their audio
    # checkpoints would otherwise read as picture runs that lost their record.
    kept = llm_images.template_file(model).is_file() and not _audio_run(model)
    beside: tuple[tuple[Path, Any], ...] = ()
    if _may_be_of_pictures(model, base_model, kept=kept):
        records, _ = _tune_records(Path(model))
        beside = tuple(
            (path, said["images"])
            for path, said in records
            if "images" in said and _record_of_another(Path(model), said) is None
        )
    return PictureEvidence(
        kept_template=kept,
        beside=beside,
        spec=_gptq_picture_spec(model, base_model),
    )


def picture_evidence_problem(
    record: Mapping[str, Any] | None, evidence: PictureEvidence
) -> str | None:
    """Why what is recorded of a checkpoint of a model whose GPTQ calibrates on pictures
    disagrees on whether it was trained on them, or None: its `litetune.json` `images`
    (`record`, read; None for none), the template kept beside it, and the `images` of each
    record beside it that belongs to it, where it says. For any other model, None: a kept
    template there may be an audio run's (`llm_audio`), and its records are read as before."""
    from litetune import llm_images

    if evidence.spec is None:
        return None
    for path, images in evidence.beside:
        if not (images is None or isinstance(images, dict)):
            return (
                f"{_beside_name(path, 'the checkpoint')} records 'images' as "
                f"{images!r}, neither the spec of a run on pictures nor null"
            )
    votes = [
        (
            f"its litetune.json {'records' if record is not None else 'records no'} 'images'",
            record is not None,
        ),
        (
            f"it {'keeps' if evidence.kept_template else 'keeps no'} {llm_images.TEMPLATE_FILE}",
            evidence.kept_template,
        ),
    ]
    for path, images in evidence.beside:
        votes.append(
            (
                f"{_beside_name(path)} records 'images' as "
                + (
                    "the spec of a run on pictures"
                    if images is not None
                    else "null, as `tune` writes for a run on text"
                ),
                images is not None,
            )
        )
    if len({pictures for _, pictures in votes}) == 1:
        return None
    return (
        f"what is recorded of this {evidence.spec.model} checkpoint disagrees on whether it was "
        f"trained on pictures: {'; '.join(said for said, _ in votes)}. Nothing says which to "
        "read it as, so it is read as neither: convert the checkpoint with the records `tune` "
        "wrote beside it"
    )


def checkpoint_pictures(model: str, base_model: str | None = None) -> dict[str, Any] | None:
    """The picture spec the checkpoint at `model` was trained with, for a model whose GPTQ
    calibrates on pictures (`llm_images.PictureSpec.gptq_pictures`); None for any other, which
    calibrates on its rows' text. The GPTQ step and the tuning render rows with a picture by it,
    as training did (`tune.build_image_examples`). `base_model` is `--base-model`, which names
    the model of a checkpoint whose path and records may not.

    Read where `convert` reads it: the checkpoint's own `litetune.json` `images`
    (`llm_images.image_record`, held to its model's spec) and that model's `PictureSpec`
    (`llm_images.checkpoint_spec`), whose `script` settings `tune` trained with
    (`TuneRequest.picture_spec`). Everything else that says whether it was trained on pictures
    is read first (`picture_evidence`), and refused where it disagrees
    (`picture_evidence_problem`, `PictureRecordError`), before text or pictures is chosen. A
    record beside the checkpoint that belongs to it may repeat the settings, and only ones
    that agree; beyond them it may hold `UNPINNED_PICTURE_FIELDS` alone, which are not given to
    the rows. A record that cannot be read is refused, as is a `litetune.json` that cannot be
    read beside any evidence of pictures; with none, the checkpoint is calibrated on text, as
    before pictures were.
    """
    from litetune import llm_images, llm_video

    unreadable: Exception | None = None
    try:
        record = llm_images.image_record(model, base_model)
    except llm_images.ImageRowError as exc:
        raise PictureRecordError(
            f"{model}: its picture record could not be read ({type(exc).__name__}: {exc})"
        ) from exc
    except (OSError, ValueError) as exc:
        record, unreadable = None, exc
    evidence = picture_evidence(model, base_model)
    if unreadable is not None:
        said = evidence.of_pictures()
        if not said:
            # A text checkpoint whose record is unreadable: its rows are calibrated as text
            # rows always were, the record's fault reported where it always was
            # (`models.provenance_error`).
            return None
        raise PictureRecordError(
            f"{model}: its litetune.json could not be read ({type(unreadable).__name__}: "
            f"{unreadable}), and {'; '.join(said)}: whether and how it was trained on pictures "
            "is unknown"
        )
    problem = picture_evidence_problem(record, evidence)
    if problem is not None:
        raise PictureRecordError(f"{model}: {problem}")
    if record is None:
        return None
    spec = llm_images.checkpoint_spec(model, base_model)
    if not spec.gptq_pictures:
        return None
    built: dict[str, Any] = json.loads(
        json.dumps(
            {
                "vision_tokens": record["vision_tokens"],
                "template_repo": record.get("template_repo"),
                "template_revision": record.get("template_revision"),
                "template_file": record.get("template_file") or llm_images.TEMPLATE_FILE,
                "template_sha256": record["template_sha256"],
                **({"template_text": spec.template_text} if spec.template_text is not None else {}),
                **dict(spec.script),
            }
        )
    )
    # A run on rows with a video writes its `video` record beside `images`
    # (`llm_video.video_record`, held to its model's video spec): its rows are rendered with the
    # spec's recipe, as `tune` gave it (`TuneRequest.video_spec`).
    try:
        video = llm_video.video_record(model, base_model)
    except (OSError, ValueError) as exc:
        raise PictureRecordError(
            f"{model}: its video record could not be read ({type(exc).__name__}: {exc})"
        ) from exc
    if video is not None:
        video_spec = llm_video.video_spec_named(spec.model)
        if video_spec is None:
            raise PictureRecordError(
                f"{model}: it records training on video, and {spec.model} has no video spec"
            )
        built["video"] = llm_video.script_spec(video_spec)
    for path, beside in evidence.beside:
        if not isinstance(beside, dict):
            continue
        for key in sorted(set(beside) & set(built)):
            if beside[key] != built[key]:
                raise PictureRecordError(
                    f"{path} records images.{key} {beside[key]!r}, and {model}'s litetune.json "
                    f"and {spec.model}'s picture spec give {built[key]!r}: the records beside "
                    "the checkpoint are not of the run that wrote it"
                )
        unpinned = sorted(set(beside) - set(built) - UNPINNED_PICTURE_FIELDS)
        if unpinned:
            raise PictureRecordError(
                f"{path} records images.{', images.'.join(unpinned)}, which neither {model}'s "
                f"litetune.json nor {spec.model}'s picture spec gives: the rows would be "
                "rendered by settings nothing holds to the run that wrote the checkpoint"
            )
    return built


def calibration_source(
    model: str, given: Path | None, *, self_generated: bool = False, general: bool = False
) -> CalibrationSource:
    """`--calibration-data` when given, else the split `tune` recorded, else -- with `general`,
    for a checkpoint with no `tune` record beside it -- general text (`general_text`), else --
    with `self_generated` -- rows the model writes itself, else none.

    The flag wins because a caller who names a file has a reason; the record is the default
    for the common case, a checkpoint `tune` wrote on the machine that converts it. A
    `general` source names where the rows are kept; the caller has them built
    (`general_text.ensure`) before GPTQ reads them.
    """
    if given is not None:
        return CalibrationSource(given.absolute(), FROM_FLAG, f"{FROM_FLAG} {given}")
    path, detail = _recorded_split(Path(model))
    if path is not None:
        return CalibrationSource(path, FROM_TUNE, detail)
    # General text only for a checkpoint `tune` left no record beside (a base model): one whose
    # record names a split not on this machine, or cannot be read, is told so rather than
    # calibrated on other rows than it was trained on.
    if general and not _has_own_record(Path(model)):
        return CalibrationSource(
            general_text.rows_path(),
            GENERAL_TEXT,
            f"no {FROM_FLAG}, and {detail}: " + general_text.DETAIL,
        )
    if self_generated:
        return CalibrationSource(
            None,
            SELF_GENERATED,
            f"no {FROM_FLAG}, and {detail}: {CALIBRATION_ROWS} rows the model writes itself, "
            "a user turn sampled where its chat template opens one and its reply",
        )
    return CalibrationSource(None, None, f"no {FROM_FLAG}, and {detail}")


def _thinking_of(model: str | Path, base_model: str | None = None) -> dict[str, Any]:
    """The `enable_thinking` the checkpoint's prompts are rendered with, as `tune`
    rendered them (`models.trained_thinking`): absent where nothing sets one, and a
    prompt the template does not render ignores it (`render_prompt`)."""
    thinking = models.trained_thinking(str(model), base_model)
    return {} if thinking is None else {"enable_thinking": thinking}


def rendering_of(
    model: str, prompt_mode: str | None, base_model: str | None = None
) -> dict[str, Any]:
    """How training rendered a row, for the GPTQ step to render its rows the same way.

    From `tune`'s config beside the checkpoint: the prompt mode, the tool declarations the
    template was given and the call probe (`tune.build_examples`). Without it, the mode the
    checkpoint's `litetune.json` records and no declarations; with no mode at all the step
    uses the chat template when the tokenizer has one. `base_model` is `--base-model`, which
    names the size of a checkpoint whose path may not (`models.trained_thinking`).
    """
    records, _ = _tune_records(Path(model))
    config = next((r for p, r in records if p.name == TRAIN_CONFIG), None)
    if config is not None and config.get("prompt_mode") in [m.value for m in PromptMode]:
        return {
            "runtime_rendered": config["prompt_mode"] == PromptMode.RUNTIME_RENDERED.value,
            "tools": config.get("tools"),
            "call_probe": config.get("call_probe"),
            # The checkpoint's own record, not the config beside it, which a copied
            # checkpoint may have outlived (`models.trained_thinking`).
            **_thinking_of(model, base_model),
            "source": TRAIN_CONFIG,
        }
    if prompt_mode in [m.value for m in PromptMode]:
        return {
            "runtime_rendered": prompt_mode == PromptMode.RUNTIME_RENDERED.value,
            "tools": None,
            "call_probe": None,
            **_thinking_of(model, base_model),
            "source": models.PROVENANCE_NAME,
        }
    return {
        "runtime_rendered": None,
        "tools": None,
        "call_probe": None,
        **_thinking_of(model, base_model),
        "source": None,
    }


@dataclass
class Int4Weights:
    """How one convert's block-32 int4 weights were made, shared by every such recipe in it."""

    method: str
    reason: str | None = None
    calibration: CalibrationSource | None = None
    checkpoint: Path | None = None
    report: dict[str, Any] | None = None
    report_path: Path | None = None
    returncode: int | None = None
    stderr_tail: str = ""
    # The store entry the step ran in or was taken from (`int4_resume`), and its key and
    # completion record's sha256 where the result is recorded there; `reused`: taken from an
    # earlier attempt, not run. `kept`: the entries a convert clears when it ends (`settle`).
    resume_key: str | None = None
    resume_record: str | None = None
    reused: bool = False
    kept: tuple[Path, ...] = ()

    @property
    def gptq(self) -> bool:
        return self.method == GPTQ

    @property
    def unfinished(self) -> bool:
        """The GPTQ step did not give its answer: nothing is to be exported in its place."""
        return self.method == GPTQ_UNFINISHED

    @property
    def shared_table(self) -> bool:
        """Whether the GPTQ step put a tied table on the grid, for the lookup and the projection."""
        head = (self.report or {}).get("head")
        return self.gptq and isinstance(head, dict) and head.get("shared_table") is True

    def as_dict(self) -> dict[str, Any]:
        report = dict(self.report or {})
        return {
            "method": self.method,
            "reason": self.reason,
            "calibration": self.calibration.as_dict() if self.calibration else None,
            "rendering": report.get("rendering"),
            "report": str(self.report_path) if self.report_path else None,
            "rows": report.get("rows"),
            "tokens": report.get("tokens"),
            "seconds": report.get("seconds"),
            # Where those seconds went: load, generate (rows the model wrote), capture, layers,
            # head, save, and inside layers and head their `_hessians`, `_solve` and, inside
            # `_solve`, `_error_report` (the report's GPTQ-against-rounded comparison). The
            # nested keys overlap the outer ones: they do not add up to `seconds`.
            "phase_seconds": report.get("phase_seconds"),
            "peak_rss_bytes": report.get("peak_rss_bytes"),
            "layers_gptq": report.get("layers_gptq"),
            "layers_rounded": report.get("layers_rounded"),
            # The module holding the decoder stack, and the fully connected weights outside it
            # (encoders beside the language model) left out of GPTQ.
            "language_model": report.get("language_model"),
            "linears_outside_it": report.get("linears_outside_it"),
            "head": report.get("head"),
            "repaired_blocks": report.get("repaired_blocks"),
            # Rows the model wrote itself: how many were asked and kept, and where they are.
            "generated": report.get("generated"),
            # Rows with a picture: how many, their soft tokens, the template and processor
            # settings they were rendered with (`build_image_examples`). Absent for text.
            "pictures": report.get("pictures"),
            "weighted_error": report.get("weighted_error"),
            # `int4-tuned` (`int4_tune`): what the tuning after GPTQ did, or why it made nothing.
            "tuning": report.get("tuning"),
            "returncode": self.returncode,
            "stderr_tail": self.stderr_tail or None,
            # Where a rerun finds this result (`int4_resume`), and whether it came from an
            # earlier attempt rather than this one.
            "resume": (
                {"key": self.resume_key, "reused": self.reused}
                if self.resume_key is not None
                else None
            ),
        }


def reused_said(weights: Int4Weights) -> str:
    """What a passed check adds where GPTQ's result was taken from an earlier attempt."""
    if not weights.reused or weights.resume_key is None:
        return ""
    return f"; GPTQ's result reused from an earlier attempt (key {weights.resume_key[:12]})"


def rounded_limitation(reason: str) -> str:
    """What a report says when a block-32 int4 recipe's weights were rounded to nearest."""
    return (
        f"int4 weights were rounded to nearest, not computed by GPTQ: {reason}. Rounded "
        "block-32 int4 cost a tuned gemma-3-270m-it 0.430 exact match on banking77 "
        "(MEASUREMENTS.md, int4 by GPTQ)"
    )


def rounded_caveat(reason: str | None) -> str:
    """The caveat a passed check carries for int4 weights rounded to nearest (`Check.caveat`)."""
    return f"int4 weights rounded to nearest, not computed by GPTQ: {reason or 'no reason given'}"


def rounded(reason: str, calibration: CalibrationSource | None = None) -> Int4Weights:
    return Int4Weights(method=ROUND_TO_NEAREST, reason=reason, calibration=calibration)


def unfinished(reason: str, calibration: CalibrationSource | None = None) -> Int4Weights:
    return Int4Weights(method=GPTQ_UNFINISHED, reason=reason, calibration=calibration)


def unfinished_detail(reason: str) -> str:
    """What a report says for a block-32 int4 recipe whose GPTQ step gave no answer."""
    return (
        f"GPTQ did not finish: {reason}. Nothing was exported for this recipe: a bundle rounded "
        "to nearest in its place would be a worse file than the same command makes where GPTQ "
        "finishes (MEASUREMENTS.md, int4 by GPTQ)"
    )


def not_gptq_detail(reason: str) -> str:
    """What a report says for a block-32 int4 recipe whose weights GPTQ could not give."""
    return (
        f"int4 weights could not be computed by GPTQ: {reason}. Nothing was exported for this "
        "recipe: rounded to nearest in GPTQ's place, block-32 int4 cost a tuned gemma-3-270m-it "
        "0.430 exact match on banking77 (MEASUREMENTS.md, int4 by GPTQ)"
    )


def timed_out(timeout: int) -> str:
    return (
        f"the GPTQ step did not finish within --timeout-s ({timeout} s); without --timeout-s "
        "it runs to completion"
    )


# How much of a child's stderr a failure quotes or records (`envs.masked_tail`).
STDERR_QUOTED = 2000


def _last_line(text: str) -> str:
    """The last line a step printed, its credentials masked (`envs.masked_tail`)."""
    line = next((ln for ln in reversed(text.splitlines()) if ln.strip()), "no stderr")
    return envs.masked_tail(line, STDERR_QUOTED)


# A frame of a Python traceback: `  File "<path>", line <n>, in <function>`.
_FRAME = re.compile(r'^\s+File "(?P<path>[^"]+)", line (?P<line>\d+), in (?P<function>.+)$')


def failure_line(stderr: str) -> str:
    """What a step that exited non-zero says of itself, in one line: its last traceback's
    exception and the frame that raised it, named by file without its directory (this
    machine's), line and function -- the exception alone does not find the line, and the
    work directory the traceback was written in may be removed before anyone reads it. Without
    a traceback, the last line of `stderr` (`_last_line`). Masked (`envs.masked_tail`)."""
    lines = stderr.splitlines()
    last_frame = next((i for i in range(len(lines) - 1, -1, -1) if _FRAME.match(lines[i])), None)
    if last_frame is None:
        return _last_line(stderr)
    frame = _FRAME.match(lines[last_frame])
    assert frame is not None
    # The exception follows the frame's source lines (indented) as the first line that is not.
    raised = next(
        (ln for ln in lines[last_frame + 1 :] if ln.strip() and not ln[0].isspace()), None
    )
    if raised is None:
        return _last_line(stderr)
    where = re.split(r"[\\/]", frame["path"])[-1]
    said = f"{raised} ({where} line {frame['line']}, in {frame['function']})"
    return envs.masked_tail(said, STDERR_QUOTED)


# What a process out of memory or disk says (lower case): Python's `MemoryError`, torch's CPU
# allocator ("can't allocate memory"), a CUDA allocator ("out of memory"), C++'s
# `std::bad_alloc`, ENOMEM / ENOSPC / EDQUOT as `OSError` words them on POSIX, and Windows'
# wording of ERROR_NOT_ENOUGH_MEMORY / ERROR_OUTOFMEMORY and ERROR_DISK_FULL. A failure saying
# one of these is the machine's, not the checkpoint's, so it is never a reason to round.
RESOURCE_MARKERS = (
    "memoryerror",
    "out of memory",
    "cannot allocate memory",
    "can't allocate memory",
    "bad_alloc",
    "not enough memory",
    "no space left on device",
    "disk quota exceeded",
    "not enough space on the disk",
)


# ENOMEM, ENOSPC, EDQUOT as an OSError's line names them by number, whatever its words (a
# localised message); and Windows' ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY, ERROR_DISK_FULL.
_RESOURCE_CODES = re.compile(r"\[(?:errno (?:12|28|122)|winerror (?:8|14|112))\]")


def exhausted(stderr: str) -> bool:
    """Whether a process's stderr says it ran out of memory or disk.

    Read where failures are named: from the first traceback on, the unindented lines -- the
    exception of every traceback in a chain ("The above exception was the direct cause...",
    "During handling of the above exception..."), so that a MemoryError or an ENOSPC wrapped in
    another exception is still seen, and whatever was printed after the last, such as a
    shutdown warning; without a traceback, the last line (C++'s `what(): std::bad_alloc`). A
    path or a log line before the first traceback that happens to hold one of the words is not
    a failure, and neither is a frame's source line, which is indented.
    """
    lines = [ln for ln in stderr.splitlines() if ln.strip()]
    starts = [i for i, ln in enumerate(lines) if ln.startswith("Traceback (most recent call")]
    if starts:
        named = [
            ln
            for ln in lines[starts[0] + 1 :]
            # The sentences Python prints between the tracebacks of a chain are unindented
            # too, and name no failure, so they are read harmlessly.
            if not ln[:1].isspace() and not ln.startswith("Traceback (most recent call")
        ]
    else:
        named = lines[-1:]
    lowered = "\n".join(named).lower()
    return any(marker in lowered for marker in RESOURCE_MARKERS) or bool(
        _RESOURCE_CODES.search(lowered)
    )


def gptq_script() -> str:
    """`GPTQ_SCRIPT` with training's own rendering and tokenization pasted in ahead of it: text
    rows (`EXAMPLES_SOURCE`), rows with a picture (`PICTURE_EXAMPLES_SOURCE`) and rows with an
    audio clip (`AUDIO_EXAMPLES_SOURCE`, reading the clip as `tune` does)."""
    from litetune.llm_audio import AUDIO_CLIP_SOURCE
    from litetune.tune import (
        AUDIO_EXAMPLES_SOURCE,
        EXAMPLES_SOURCE,
        PICTURE_EXAMPLES_SOURCE,
    )

    return (
        GPTQ_HEADER
        + f"\nRESOURCE_MARKERS = {RESOURCE_MARKERS!r}\n"
        + "\nIGNORE_INDEX = -100\n"
        + RENDERING_SOURCE
        + EXAMPLES_SOURCE
        + PICTURE_EXAMPLES_SOURCE
        + AUDIO_CLIP_SOURCE
        + AUDIO_EXAMPLES_SOURCE
        + GPTQ_SCRIPT
        + GPTQ_MAIN
    )


def run_gptq(
    env: envs.StageEnv,
    model: str,
    source: CalibrationSource,
    work: Path | None,
    *,
    rendering: dict[str, Any],
    untie_head: bool,
    timeout: int | None,
    environ: dict[str, str] | None = None,
    keep_tied_head: bool = False,
    head_int8: bool = False,
    events: EventStream | None = None,
    may_generate: bool = False,
    grid: str = LITERT_GRID,
    block: int = ONNX_BLOCK,
    dense: tuple[str, ...] = (),
    record_of: str | None = None,
    base_model: str | None = None,
    store: int4_resume.Store | None = None,
) -> Int4Weights:
    """Run the GPTQ script in `env` on `model`; the checkpoint lands in `work/checkpoint`.

    `store`: where a step that can be resumed (`model` a folder) runs instead of `work`, in
    its entry (`int4_resume`); a step an earlier attempt finished there with the same inputs is
    not run again, and its result says so (`Int4Weights.reused`). `work` None: a new folder of
    the store's output folder (`owned.fresh_dir`) where the step cannot be resumed.

    `grid`: `LITERT_GRID`, the on-grid float checkpoint `convert litertlm` exports; or
    `ONNX_GRID`, the decoder layers' codes, scales and zero points in blocks of `block` (the
    builder's `ONNX_BLOCK` unless a caller's graph uses another; `CODES_NAME` in
    `work/checkpoint`) for `convert onnx --recipe int4-tuned` to write into the
    builder's graph, every other weight left in float. `dense`: on `ONNX_GRID`, the endings of
    module names the builder keeps in float, left off the grid (`onnx_convert.FAMILY_DENSE`).

    `timeout` None: no time limit, the step runs to its answer. A step that gives none is
    `GPTQ_UNFINISHED`, never rounded to nearest in its place. With `events`, each decoder layer
    it finishes is a `progress` event.

    `head_int8`: every recipe the step serves keeps the output projection at int8 per channel
    (`recipes.head_int8`): GPTQ leaves its own copy in float, for the readback rules to round.

    `may_generate`: a file of fewer than `MIN_ROWS` usable rows is replaced by rows the model
    writes itself (`SELF_GENERATED`), rather than failing the recipe. Encoders beside the
    language model are left out of GPTQ whatever the bundle carries
    (`gptq_core.language_model_weights`): the exporter quantizes an encoder it keeps itself.

    Whatever it leaves when it does not succeed -- a checkpoint half written, one written
    before the step failed -- is removed: only a GPTQ result carries a checkpoint.

    `record_of`: the checkpoint whose records say how it was trained, where `model` is a
    repaired copy of it (`export.repaired_checkpoint`); `model` itself when not named.
    `base_model`: `--base-model`, which names the family of a checkpoint whose path and records
    may not, for the class it loads with (`loader_fields`). A checkpoint trained on pictures
    (`checkpoint_pictures`) is calibrated on its rows with their pictures or not at all: rows
    without one, or none but the model's own, export nothing rather than calibrate on text.
    """
    if source.path is None and source.origin != SELF_GENERATED:
        return rounded(f"no calibration rows: {source.detail}", source)
    trained = str(record_of or model)
    try:
        pictures = checkpoint_pictures(trained, base_model)
    except PictureRecordError as exc:
        return unfinished(str(exc), source)
    audio = None
    if pictures is None:
        try:
            audio = checkpoint_audio(trained, base_model)
        except PictureRecordError as exc:
            return unfinished(str(exc), source)
    if pictures is not None:
        problem = picture_rows_problem(trained, source)
        if problem is not None:
            return unfinished(problem, source)
        may_generate = False
    if audio is not None:
        problem = audio_rows_problem(trained, source)
        if problem is not None:
            return unfinished(problem, source)
        may_generate = False
    if pictures is None:
        # A checkpoint trained on pictures has its rows' videos read by `picture_rows_problem`;
        # any other renders a row's text alone, so a row with a video is refused, not
        # calibrated on as its text.
        problem = unseen_video_problem(trained, source, base_model)
        if problem is not None:
            return unfinished(problem, source)
    problem = decision_rows_problem(trained, source)
    if problem is not None:
        return unfinished(problem, source)
    fields: dict[str, Any] = {
        "source": source,
        "rendering": rendering,
        "untie_head": untie_head,
        "keep_tied_head": keep_tied_head,
        "head_int8": head_int8,
        "may_generate": may_generate,
        "grid": grid,
        "block": block,
        "dense": dense,
        "pictures": pictures,
        "audio": audio,
        "auto_model": loader_fields(trained, base_model),
    }
    key = None
    try:
        if store is not None and (folder := int4_resume.local_model(model)) is not None:
            # A step that can be resumed runs in its entry of the store, keyed by everything
            # that decides its result; one an earlier attempt finished is taken as it is. Only
            # whole: a resume inside the layer loop would need every calibration row's hidden
            # state after each layer, which each next layer is solved on.
            key = gptq_key(fields, model=folder, rows=source.path, trained=trained, env=env)
            if (record := int4_resume.completed(store, key)) is not None:
                return _reused(store, key, record, source, events)
            work = int4_resume.open_entry(store, key)
        elif work is None:
            if store is None:
                raise ValueError("run_gptq needs a work folder or a store")
            work = owned.fresh_dir(store.root, WORK_DIR_NAME, "run.")
    except OSError as exc:  # owned.OwnedPathError among them: a link is refused, not followed
        return unfinished(f"the GPTQ step could not be set up: {exc}", source)
    checkpoint = work / CHECKPOINT_DIR_NAME
    script = work / "litetune_gptq.py"
    spec = work / "gptq_spec.json"
    result = work / REPORT_NAME
    progress_out = work / PROGRESS_FILE_NAME if events is not None else None
    try:
        # Written in the output directory, where the disk may be full: a setup that fails is a
        # step that did not run, recorded as such.
        progress_out = _set_up(work, checkpoint, script, result, progress_out)
        _write_spec(
            spec,
            model=model,
            work=work,
            checkpoint=checkpoint,
            progress_out=progress_out,
            **fields,
        )
    except OSError as exc:
        return unfinished(f"the GPTQ step could not be set up: {exc}", source)
    weights: Int4Weights | None = None
    try:
        if events is not None:
            limit = "no time limit" if timeout is None else f"at most {timeout} s"
            events.note(
                f"int4: GPTQ computes the weights on the CPU, layer by layer ({limit})",
                model=str(model),
            )
        watcher = (
            GptqProgressWatcher(progress_out, events)
            if events is not None
            else contextlib.nullcontext()
        )
        with watcher:
            weights = _run(env, script, spec, result, checkpoint, source, timeout, environ, grid)
        if store is not None and key is not None:
            weights.kept = (work,)
            if weights.gptq:
                weights = _published(store, key, work, weights)
    finally:
        if (weights is None or not weights.gptq) and checkpoint.exists():
            shutil.rmtree(checkpoint, ignore_errors=True)
    return weights


def gptq_key(
    fields: Mapping[str, Any],
    *,
    model: Path,
    rows: Path | None,
    trained: str,
    env: envs.StageEnv | None = None,
) -> str:
    """The store key of a GPTQ step with `run_gptq`'s spec `fields` (`_spec_dict`): the spec as
    the script reads it, but for the paths of its own folder (named relative to it) and of the
    model (a repaired copy is a new folder each run), whose files' content is hashed instead;
    the pictures and clips the rows name (`media_digests`); and the environment it runs in, by
    name, requirements and the system packages it names (`env`)."""
    spec = _spec_dict(
        model="",
        work=Path("."),
        checkpoint=Path(CHECKPOINT_DIR_NAME),
        progress_out=None,
        **fields,
    )
    del spec["model"]
    return int4_resume.gptq_key(
        spec,
        model=model,
        rows=rows,
        script=gptq_script(),
        core=CORE_FILE,
        trained=trained,
        media=media_digests(rows),
        environment=(
            None
            if env is None
            else {
                "name": env.name,
                "requirements": list(getattr(env, "requirements", ())),
                "system_requirements": list(getattr(env, "system_requirements", ())),
            }
        ),
    )


def media_digests(rows: Path | None) -> dict[str, str]:
    """The sha256 of every picture and clip the rows name, by the path they name it by, as the
    one reader of a split's media finds them (`llm_images.split_media`); empty for text rows.
    Rows it refuses are keyed by what it said, which names the file and, for one that changed,
    its digest."""
    from litetune import llm_audio, llm_images, llm_video

    if rows is None or not rows.is_file():
        return {}
    try:
        refs = llm_images.split_media(rows, media=(*llm_audio.FAMILY_MEDIA, llm_video.RECORD_KEY))
    except (llm_images.ImageRowError, OSError, UnicodeDecodeError) as exc:
        return {"refused": str(exc)}
    return {ref.relative: owned.sha256_of(ref.file) for ref in refs or ()}


def _published(store: int4_resume.Store, key: str, work: Path, weights: Int4Weights) -> Int4Weights:
    """`weights`, with the completion record of its entry written. One that cannot be written
    leaves a result that is not resumed, said in the log: the step's answer stands."""
    names = [CHECKPOINT_DIR_NAME, REPORT_NAME]
    if (work / GENERATED_NAME).is_file():
        names.append(GENERATED_NAME)
    try:
        weights.resume_record = int4_resume.publish(store, key, work, names)
    except OSError:
        logger.exception("GPTQ's result in %s was not recorded for a rerun to reuse", work)
        return weights
    weights.resume_key = key
    return weights


def _reused(
    store: int4_resume.Store,
    key: str,
    record: str,
    source: CalibrationSource,
    events: EventStream | None,
) -> Int4Weights:
    """The result an earlier attempt's GPTQ step left in its entry for `key`."""
    entry = store.entry(key)
    result = entry / REPORT_NAME
    try:
        report = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return unfinished(f"the GPTQ step's report {result} could not be read: {exc}", source)
    if not isinstance(report, dict) or report.get("method") != GPTQ:
        return unfinished(f"the GPTQ step's report {result} is not a GPTQ result", source)
    if events is not None:
        events.note(f"int4: GPTQ's result reused from an earlier attempt (key {key[:12]})")
    return Int4Weights(
        method=GPTQ,
        calibration=source,
        checkpoint=entry / CHECKPOINT_DIR_NAME,
        report=report,
        report_path=result,
        returncode=0,
        resume_key=key,
        resume_record=record,
        reused=True,
        kept=(entry,),
    )


def _set_up(
    work: Path, checkpoint: Path, script: Path, result: Path, progress_out: Path | None
) -> Path | None:
    """The step's work directory, its script and core, no previous checkpoint or report; the
    progress file to watch, or None."""
    work.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        shutil.rmtree(checkpoint)
    shutil.copyfile(CORE_FILE, work / CORE_FILE.name)
    script.write_text(gptq_script(), encoding="utf-8")
    result.unlink(missing_ok=True)
    return fresh_progress_file(progress_out) if progress_out is not None else None


def picture_rows_problem(model: str, source: CalibrationSource) -> str | None:
    """Why the rows of `source` cannot calibrate the checkpoint at `model`, which `tune` trained
    on pictures (`checkpoint_pictures`), or None: they are none but the model's own, they carry
    no picture, or they are not held to what `tune` holds a split to (`llm_images.split_media`:
    every picture a relative path inside the file's directory, there, and with its row's
    sha256). The file may be one `tune` never read (`--calibration-data`), and the script reads
    each row's picture under its directory."""
    from litetune import llm_images, llm_video

    if source.path is None:
        return (
            f"{model} was trained on pictures, and there are no rows with their pictures to "
            f"calibrate it on ({source.detail}); rows the model writes itself are text, which "
            "it was not trained on. Pass the training split with --calibration-data"
        )
    try:
        video = llm_video.video_record(model)
    except (OSError, ValueError) as exc:
        return f"{model}: its video record could not be read: {exc}"
    try:
        # A video row is read wherever it is given, so that one is refused by name for a
        # checkpoint that was not trained on video rather than calibrated as its text.
        refs = llm_images.split_media(source.path, media=llm_video.VIDEO_MEDIA)
    except (OSError, ValueError) as exc:  # ImageRowError, and a file that is not UTF-8
        return f"the calibration rows' pictures were refused: {exc}"
    kinds = {ref.kind for ref in refs or ()}
    if video is None and llm_video.RECORD_KEY in kinds:
        return (
            f"{model} was trained on pictures, and the calibration rows ({source.detail}) carry "
            "videos: it records no video recipe (`llm_video.RECORD_KEY`), so their frames would "
            "be rendered by none. Pass rows with their pictures, such as the training split "
            "`tune` recorded"
        )
    if video is not None and llm_video.RECORD_KEY not in kinds:
        return (
            f"{model} was trained on rows with a video, and the calibration rows "
            f"({source.detail}) carry none: calibrated on "
            f"{'pictures' if kinds else 'text'}, its int4 would be fitted to rows it was not "
            "trained on. Pass rows with their videos, such as the training split `tune` recorded"
        )
    if refs is None:
        return (
            f"{model} was trained on pictures, and the calibration rows ({source.detail}) carry "
            "none: calibrated on text, its int4 would be fitted to rows it was not trained on. "
            "Pass rows with their pictures, such as the training split `tune` recorded"
        )
    return None


def picture_fields(images: dict[str, Any] | None, data: Path | str | None) -> dict[str, Any]:
    """What a script that renders a picture checkpoint's rows needs beyond a text checkpoint's
    spec: the picture spec `tune` trained it with (`checkpoint_pictures`) and the directory the
    rows' `image` paths are relative to (the file's, as `tune` reads a split). Empty for any
    other checkpoint, or with no file of rows, so a text checkpoint's spec is what it was."""
    if images is None or data is None:
        return {}
    return {"images": images, "data_dir": str(Path(data).parent)}


def audio_fields(audio: dict[str, Any] | None, data: Path | str | None) -> dict[str, Any]:
    """`picture_fields` for a checkpoint `tune` trained on audio clips (`checkpoint_audio`)."""
    if audio is None or data is None:
        return {}
    return {"audio": audio, "data_dir": str(Path(data).parent)}


def loader_fields(model: str, base_model: str | None = None) -> dict[str, Any]:
    """The transformers class the family's checkpoint loads with where it is not
    `AutoModelForCausalLM` (`models.ModelRules.auto_model`); empty otherwise. The family is the
    one `convert` plans the export for: `--base-model`'s where it is given, else the
    checkpoint's."""
    rules = models.identify(base_model or model)
    auto_model = rules.auto_model if rules is not None else None
    return {"auto_model": auto_model} if auto_model else {}


def _write_spec(
    spec: Path,
    *,
    model: str,
    source: CalibrationSource,
    work: Path,
    checkpoint: Path,
    rendering: dict[str, Any],
    untie_head: bool,
    keep_tied_head: bool,
    progress_out: Path | None,
    head_int8: bool = False,
    may_generate: bool = False,
    grid: str = LITERT_GRID,
    block: int = ONNX_BLOCK,
    dense: tuple[str, ...] = (),
    pictures: dict[str, Any] | None = None,
    audio: dict[str, Any] | None = None,
    auto_model: dict[str, Any] | None = None,
) -> None:
    spec.write_text(
        json.dumps(
            _spec_dict(
                model=model,
                source=source,
                work=work,
                checkpoint=checkpoint,
                rendering=rendering,
                untie_head=untie_head,
                keep_tied_head=keep_tied_head,
                head_int8=head_int8,
                progress_out=progress_out,
                may_generate=may_generate,
                grid=grid,
                block=block,
                dense=dense,
                pictures=pictures,
                audio=audio,
                auto_model=auto_model,
            )
        ),
        encoding="utf-8",
    )


def _spec_dict(
    *,
    model: str,
    source: CalibrationSource,
    work: Path,
    checkpoint: Path,
    rendering: dict[str, Any],
    untie_head: bool,
    keep_tied_head: bool,
    progress_out: Path | None,
    head_int8: bool = False,
    may_generate: bool = False,
    grid: str = LITERT_GRID,
    block: int = ONNX_BLOCK,
    dense: tuple[str, ...] = (),
    pictures: dict[str, Any] | None = None,
    audio: dict[str, Any] | None = None,
    auto_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "model": str(model),
        "data": str(source.path) if source.path is not None else None,
        "generate": (
            GENERATE | {"out": str(work / GENERATED_NAME)}
            if source.origin == SELF_GENERATED or may_generate
            else None
        ),
        "out": str(checkpoint),
        "rows": CALIBRATION_ROWS,
        "min_rows": MIN_ROWS,
        "seed": SEED,
        "max_tokens": MAX_TOKENS,
        "batch": BATCH,
        # General text is whole paragraphs for a checkpoint whose rows are raw text
        # (`calibration_ids`); rendered through a template, a turn and a reply as any other row.
        "rendering": (
            rendering | {"whole_rows": True} if source.origin == GENERAL_TEXT else rendering
        ),
        # Rows with a picture: the spec they were trained with, and the directory their
        # `image` paths are relative to (the split's, as `tune` reads it). Only for a
        # checkpoint `tune` trained on pictures; a text one's spec is what it was.
        **picture_fields(pictures, source.path),
        # Rows with an audio clip, as for pictures (`checkpoint_audio`).
        **audio_fields(audio, source.path),
        "untie_head": untie_head,
        "keep_tied_head": keep_tied_head,
        "head_int8": head_int8,
        "progress_out": str(progress_out) if progress_out is not None else None,
        "grid": grid,
        "block": block,
        "dense": list(dense),
        **(auto_model if auto_model is not None else loader_fields(str(model))),
    }


def _run(
    env: envs.StageEnv,
    script: Path,
    spec: Path,
    result: Path,
    checkpoint: Path,
    source: CalibrationSource,
    timeout: int | None,
    environ: dict[str, str] | None,
    grid: str = LITERT_GRID,
) -> Int4Weights:
    """The step's answer. Rounded to nearest only where the step itself found GPTQ does not
    apply and said why; every way of not answering is `GPTQ_UNFINISHED`."""
    try:
        proc = env.run(
            ["python", str(script), str(spec), str(result)], timeout=timeout, env=environ
        )
    except subprocess.TimeoutExpired:
        return unfinished(timed_out(timeout or 0), source)
    except OSError as exc:
        return unfinished(f"the GPTQ step could not be started: {exc}", source)
    stderr = proc.stderr or ""
    if proc.returncode != 0 or not result.is_file():
        logger.warning("the GPTQ step failed:\n%s", envs.masked_tail(stderr, STDERR_QUOTED))
        how = (
            f"was killed by signal {-proc.returncode}"
            if proc.returncode < 0
            else f"exited {proc.returncode}"
        )
        weights = unfinished(f"the GPTQ step {how}: {failure_line(stderr)}", source)
        weights.returncode = proc.returncode
        weights.stderr_tail = envs.masked_tail(stderr, STDERR_QUOTED)
        return weights
    try:
        report = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return unfinished(f"the GPTQ step's report {result} could not be read: {exc}", source)
    if not isinstance(report, dict):
        return unfinished(f"the GPTQ step's report {result} is not a JSON object", source)
    if report.get("method") == GPTQ_UNFINISHED:
        # The step's own account of failing on the way (out of memory, a checkpoint it saved
        # without its weights).
        weights = unfinished(str(report.get("reason") or "the GPTQ step gave no reason"), source)
        weights.report, weights.report_path, weights.returncode = report, result, 0
        return weights
    if report.get("method") == ROUND_TO_NEAREST:
        # The step's own finding that GPTQ does not apply to this checkpoint, with its reason.
        weights = rounded(str(report.get("reason") or "the GPTQ step gave no reason"), source)
        weights.report, weights.report_path, weights.returncode = report, result, 0
        return weights
    if report.get("method") != GPTQ:
        return unfinished(
            f"the GPTQ step's report {result} names no method it knows: {report.get('method')!r}",
            source,
        )
    if not (checkpoint / (CODES_NAME if grid == ONNX_GRID else "config.json")).is_file():
        return unfinished(
            f"the GPTQ step reported success and wrote no checkpoint in {checkpoint}", source
        )
    return Int4Weights(
        method=GPTQ,
        calibration=source,
        checkpoint=checkpoint,
        report=report,
        report_path=result,
        returncode=0,
    )


# The stages the GPTQ script reports by name, besides each decoder layer it finishes.
GPTQ_STAGES = ("decoder layers", "output projection", "saving")


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 60 else f"{seconds:.0f} s"


class GptqProgressWatcher(ProgressWatcher):
    """The GPTQ script's records as `progress` events: each decoder layer it finishes, with the
    time the remaining layers would take at the pace so far, and each named stage: the start of
    the decoder layers, the output projection, the save.

    A record is `{"layer": k, "layers": n, "seconds": s}` or `{"stage": name, "seconds": s}`,
    `seconds` since the script started. The pace is measured from the `decoder layers` stage
    record, so the load and the first pass over the rows are not counted as layer time.
    """

    def __init__(self, path: Path | None, events: EventStream, poll_s: float = POLL_S) -> None:
        super().__init__(path, events, poll_s)
        self._layers_from: float | None = None

    def _parse(self, line: str) -> dict[str, Any]:
        data = json.loads(line)  # a JSONDecodeError is a ValueError: counted as malformed
        if not isinstance(data, dict):
            raise ValueError(f"not a JSON object: {type(data).__name__}")
        seconds = data.get("seconds")
        if isinstance(seconds, bool) or not isinstance(seconds, int | float) or seconds < 0:
            raise ValueError(f"seconds is not a non-negative number: {seconds!r}")
        stage = data.get("stage")
        if stage is not None:
            if stage not in GPTQ_STAGES:
                raise ValueError(f"not a stage of the GPTQ step: {stage!r}")
            return {"stage": stage, "seconds": float(seconds)}
        layer, layers = data.get("layer"), data.get("layers")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (layer, layers)):
            raise ValueError(f"not a layer record: {data!r}")
        assert isinstance(layer, int) and isinstance(layers, int)
        if not 0 < layer <= layers:
            raise ValueError(f"layer {layer} of {layers}")
        return {"layer": layer, "layers": layers, "seconds": float(seconds)}

    def _emit(self, record: dict[str, Any]) -> None:
        seconds = record["seconds"]
        stage = record.get("stage")
        if stage is not None:
            if stage == "decoder layers":
                self._layers_from = seconds
            self._events.progress(
                f"GPTQ: {stage}, {_minutes(seconds)} in", stage=stage, seconds=seconds
            )
            return
        layer, layers = record["layer"], record["layers"]
        line = f"GPTQ: decoder layer {layer}/{layers} done, {_minutes(seconds)} in"
        eta = None
        if self._layers_from is not None and layer < layers and seconds > self._layers_from:
            eta = (seconds - self._layers_from) / layer * (layers - layer)
            line += f"; about {_minutes(eta)} more for the layers at this pace"
        self._events.progress(
            line,
            layer=layer,
            layers=layers,
            seconds=seconds,
            eta_seconds=None if eta is None else round(eta, 1),
        )


@dataclass(frozen=True)
class BundleCheck:
    """Whether the shipped bundle's int4 weights are the GPTQ step's, value for value."""

    passed: bool
    detail: str
    observed: dict[str, Any] = field(default_factory=dict)


def _first_named(entry: Mapping[str, Any]) -> str:
    """What a `not_int4_block32` entry is about: its tensor, or the op an entry about an op
    (an output name two ops share, "op_name_not_unique") names instead."""
    if entry.get("tensor") is not None:
        return str(entry["tensor"])
    if entry.get("op") is not None:
        return f"op {entry['op']} (graph {entry.get('subgraph', 0)})"
    return "an entry that names no tensor"


def head_int8_expected(weights: Int4Weights) -> dict[str, Any] | None:
    """The output projection the bundle is to store at int8 per channel, from the GPTQ step's
    report (`HEAD_INT8_METHOD`): its name, the module the exporter names its weight by, and its
    rows. None where GPTQ put it on the int4 grid, or kept it the embedding table."""
    head = (weights.report or {}).get("head")
    if not isinstance(head, dict) or head.get("method") != HEAD_INT8_METHOD:
        return None
    name = str(head.get("name") or "")
    return {"name": name, "module": name.rsplit(".", 1)[-1], "rows": head.get("rows")}


INT8 = 9  # TensorType.INT8 in the flatbuffer schema


def head_is_int8(found: dict[str, Any]) -> bool:
    """A projection or table stored int8 per channel -- one scale per row, along the rows, no
    zero points -- whose integers and scales are the checkpoint's weight rounded so
    (`COMPARE_SCRIPT`'s `per_channel_check`)."""
    return (
        found.get("type") == INT8
        and not found.get("blockwise")
        and found.get("scales") == found.get("rows")
        and found.get("quantized_dimension") == 0
        and not found.get("zero_points")
        and bool((found.get("values") or {}).get("equal"))
    )


def judge(report: dict[str, Any], writer: str = "the GPTQ step") -> BundleCheck:
    """The verdict on `COMPARE_SCRIPT`'s report.

    Passes only when the bundle's fully connected weights and the GPTQ step's are the same
    set: every fully connected weight int4 in blocks of 32, each equal to a different weight
    GPTQ wrote, and every weight GPTQ wrote among them; and, where GPTQ left the output
    projection to the quantizer (`HEAD_INT8_METHOD`), that projection int8 per channel.
    `writer` names who wrote the checkpoint in what the verdict says: the tuning, for
    `int4-tuned`.
    """
    shipped = int(report.get("shipped") or 0)
    equal = int(report.get("equal") or 0)
    unmatched = report.get("unmatched") or []
    absent = report.get("absent") or []
    other = report.get("not_int4_block32") or []
    summary = {k: v for k, v in report.items() if k != "pairs"}
    if shipped == 0:
        return BundleCheck(
            False, "the bundle holds no int4 block-32 fully connected weight to compare", summary
        )
    if other:
        return BundleCheck(
            False,
            f"{len(other)} fully connected weights in the bundle are not int4 in blocks of 32 "
            f"(first: {_first_named(other[0])}), where GPTQ put every one on that grid",
            summary,
        )
    if unmatched:
        first = unmatched[0]
        return BundleCheck(
            False,
            f"{len(unmatched)} of {shipped} int4 fully connected weights in the bundle equal no "
            f"weight {writer} wrote that another has not already matched (first: "
            f"{first.get('tensor')}, closest {first.get('closest')}, max |diff| "
            f"{first.get('max_abs_diff')})",
            summary,
        )
    if absent:
        return BundleCheck(
            False,
            f"{len(absent)} weights {writer} wrote are not in the bundle (first: " f"{absent[0]})",
            summary,
        )
    differ = report.get("readings_differ") or []
    if differ:
        return BundleCheck(
            False,
            f"{len(differ)} fully connected ops read a weight's integers with scales that make "
            f"another weight than the first op reading them (first: {differ[0].get('tensor')})",
            summary,
        )
    stray = report.get("encoder_int4") or []
    if stray:
        return BundleCheck(
            False,
            f"{len(stray)} fully connected weights in the encoders' sections are int4 in blocks "
            f"of 32, which GPTQ did not write: the readback rules reached them (first: "
            f"{stray[0].get('tensor')})",
            summary,
        )
    head = report.get("head_int8")
    if head is not None:
        found = head.get("found") or []
        wrong = [h for h in found if not head_is_int8(h)]
        if not found or wrong:
            return BundleCheck(
                False,
                f"the output projection {(head.get('expected') or {}).get('name')} is to be int8 "
                "per channel, and "
                + (
                    "no fully connected weight of the bundle is it"
                    if not found
                    else f"the bundle stores it otherwise ({wrong[0]})"
                ),
                summary,
            )
    tables8 = report.get("tables_int8")
    if tables8 is not None:
        found = tables8.get("found") or []
        wrong = [t for t in found if not head_is_int8(t)]
        if not found or wrong:
            return BundleCheck(
                False,
                "the embedding table is to be int8 per channel, and "
                + (
                    "the bundle has no embedding lookup in its decoder or its embedder"
                    if not found
                    else f"{len(wrong)} of its {len(found)} lookups read it otherwise ({wrong[0]})"
                ),
                summary,
            )
    tied = report.get("tied")
    if tied is not None and not tied.get("equal"):
        return BundleCheck(
            False, f"the output projection tied to the embedding: {tied.get('detail')}", summary
        )
    said = (
        f"; the output projection is the embedding table {tied.get('key')}, rounded to nearest "
        "(min-max) for both, as the quantizer rounds it"
        if tied is not None
        else ""
    )
    written = int(report.get("written_matched") or equal)
    held = (
        f"the bundle's {equal} int4 fully connected weights are the {equal} {writer} wrote"
        if written == equal
        else f"the bundle's {equal} int4 fully connected weights hold the {written} {writer} "
        f"wrote ({len(report.get('fused') or [])} of them fused by the exporter)"
    )
    scaled = report.get("scaled") or []
    if scaled:
        factors = sorted({round(float(s.get("factor") or 0), 6) for s in scaled})
        shown = ", ".join(str(f) for f in factors[:3]) + (", ..." if len(factors) > 3 else "")
        held += (
            f"; {len(scaled)} of them with GPTQ's integers at scales the converter multiplied by "
            f"a constant ({shown})"
        )
    if head is not None:
        said += f"; the output projection {head['expected'].get('name')} is int8 per channel"
    if tables8 is not None:
        said += f"; its {len(tables8.get('found') or [])} embedding lookups read int8 per channel"
    if not report.get("shared_table_expected") and tied is None:
        return BundleCheck(True, held + said, summary)
    # One table for the lookup and the projection: put on the grid by the GPTQ step (a
    # checkpoint's, `shared_table_expected`), or rounded to nearest by the quantizer (a LoRA
    # base's, `tied`). The values compared are the projection's; a lookup reading the table
    # otherwise -- a table, scales, zero points or blocks of its own -- reads values never
    # compared, and stores the table a second time.
    tables = report.get("lookup_tables") or []
    apart = [t for t in tables if not t.get("shares_projection")]
    if not tables or apart:
        first = apart[0].get("tensor") if apart else None
        return BundleCheck(
            False,
            "the embedding table is tied to the output projection, to be stored once, and "
            + (
                "the bundle's language model has no embedding lookup"
                if not tables
                else f"{len(apart)} of its {len(tables)} embedding lookups read a table of "
                f"their own (first: {first})"
            ),
            summary,
        )
    return BundleCheck(
        True,
        f"{held}{said}; the embedding lookup reads the projection's table ({len(tables)} lookup "
        f"table{'s' if len(tables) != 1 else ''}, stored once)",
        summary,
    )


def check_bundle(
    env: envs.StageEnv,
    artifact: Path,
    weights: Int4Weights,
    work: Path,
    *,
    timeout: int | None,
    environ: dict[str, str] | None = None,
    shared_table: bool = False,
    encoders: bool = False,
) -> BundleCheck:
    """Run `COMPARE_SCRIPT` on `artifact` against the checkpoint `weights` wrote.

    `shared_table`: the export read the lookup back from the projection's table (the rules the
    recipe was exported with), so the check requires the bundle to store it once. `encoders`:
    the bundle carries vision or audio encoders, whose sections are read too: an int4 block-32
    weight there must be GPTQ's (it is none, so any is a readback the rules should not have
    reached); the encoders' own quantization, int8 or other, is not this check's.

    Its own time limit, None for none (as the GPTQ step's); a comparison that does not finish
    or does not start is a failed check, so the bundle is set aside rather than shipped
    unchecked.
    """
    assert weights.checkpoint is not None
    script = work / "litetune_int4_compare.py"
    spec = work / "compare_spec.json"
    result = work / f"compare-{artifact.parent.name}.json"
    try:
        # Written beside a bundle just made, where the disk may be full: a setup that fails is
        # a check that did not pass, so the bundle is set aside like any other.
        work.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CORE_FILE, work / CORE_FILE.name)
        script.write_text(COMPARE_SCRIPT, encoding="utf-8")
        result.unlink(missing_ok=True)
        spec.write_text(
            json.dumps(
                {
                    "bundle": str(artifact),
                    "checkpoint": str(weights.checkpoint),
                    "on_grid": list((weights.report or {}).get("on_grid") or []),
                    "tied_table": (weights.report or {}).get("tied_table"),
                    "shared_table": shared_table,
                    "encoders": encoders,
                    "head_int8": head_int8_expected(weights),
                    # The recipes that keep the head at int8 keep the token table so too
                    # (`recipes.HEAD_INT8_RECIPES`, all `..._emb8_...`).
                    "tables_int8": head_int8_expected(weights) is not None,
                }
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        return BundleCheck(False, f"the comparison could not be set up: {exc}")
    try:
        proc = env.run(
            ["python", str(script), str(spec), str(result)], timeout=timeout, env=environ
        )
    except subprocess.TimeoutExpired:
        return BundleCheck(False, f"the bundle could not be compared within {timeout} s")
    except OSError as exc:
        return BundleCheck(False, f"the comparison could not be started: {exc}")
    if proc.returncode != 0 or not result.is_file():
        return BundleCheck(
            False,
            f"the bundle could not be read back for comparison (exit {proc.returncode}): "
            f"{_last_line(proc.stderr or '')}",
        )
    try:
        report = json.loads(result.read_text(encoding="utf-8"))
        # A report that is not the comparison's object fails in `judge` (AttributeError).
        verdict = judge(
            report,
            "the tuning"
            if ((weights.report or {}).get("tuning") or {}).get("tuned")
            else "the GPTQ step",
        )
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        return BundleCheck(False, f"the comparison's report {result} could not be read: {exc}")
    return BundleCheck(verdict.passed, verdict.detail, verdict.observed | {"report": str(result)})


def discard_checkpoint(weights: Int4Weights | None) -> None:
    """The GPTQ checkpoint is a full float copy of the model: removed once the sweep is done."""
    if weights is not None and weights.checkpoint is not None and weights.checkpoint.is_dir():
        shutil.rmtree(weights.checkpoint, ignore_errors=True)


# ---------------------------------------------------------------------------
# The scripts, run with the export environment's interpreter beside a copy of gptq_core.py.
# ---------------------------------------------------------------------------

GPTQ_HEADER = r'''
"""litetune: GPTQ of a causal LM onto the int4 block-32 grid (`litetune.int4_gptq`).

`render_prompt` and `build_examples` below are training's own (`prompt_mode.RENDERING_SOURCE`,
`tune.EXAMPLES_SOURCE`): the calibration rows are the sequences `tune` trained on.
"""
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import gptq_core as core  # noqa: E402

STARTED = time.time()
HEAD_INT8_METHOD = "quantizer int8 channelwise"  # `int4_gptq.HEAD_INT8_METHOD`
'''

GPTQ_SCRIPT = r"""


def peak_rss_bytes():
    try:
        import resource
    except ImportError:  # Windows
        return None
    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(used) if sys.platform == "darwin" else int(used) * 1024


def finish(path, **fields):
    fields.setdefault("seconds", round(time.time() - STARTED, 3))
    fields.setdefault("peak_rss_bytes", peak_rss_bytes())
    Path(path).write_text(json.dumps(fields, indent=1), encoding="utf-8")
    sys.exit(0)


def resource_failure(exc):
    "Out of memory or disk (`int4_gptq.RESOURCE_MARKERS`), here or in what caused it."
    seen = 0
    while exc is not None and seen < 8:
        if isinstance(exc, OSError):
            # By its code alone: the message carries the file name, which may hold any words.
            # ENOMEM, ENOSPC, EDQUOT (Linux); on Windows ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY,
            # ERROR_DISK_FULL.
            if exc.errno in (12, 28, 122) or getattr(exc, "winerror", None) in (8, 14, 112):
                return True
        elif any(m in f"{type(exc).__name__}: {exc}".lower() for m in RESOURCE_MARKERS):
            return True
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return False


PROGRESS = {"path": None, "broken": False}


def progress(**record):
    "One progress record for the parent (`int4_gptq.GptqProgressWatcher`); never fails the step."
    if PROGRESS["path"] is None or PROGRESS["broken"]:
        return
    try:
        record["seconds"] = round(time.time() - STARTED, 3)
        with open(PROGRESS["path"], "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    except Exception as exc:  # noqa: BLE001 -- progress is commentary
        PROGRESS["broken"] = True
        print(f"progress records stopped: {type(exc).__name__}: {exc}", file=sys.stderr,
              flush=True)


PHASES = {}


def timed(name, since):
    "Add the seconds since `since` to phase `name`; return now."
    now = time.time()
    PHASES[name] = round(PHASES.get(name, 0.0) + now - since, 3)
    return now


class Stop(Exception):
    pass


def rows_of(path):
    "The rows training reads: a prompt and a completion, both text, each row whole (its picture "
    "with it, where it gives one)."
    rows = []
    # On `\n` alone: splitlines() also cuts at U+2028, U+2029 and U+0085,
    # which a row may hold inside a string, and the cut row was passed over.
    for line in Path(path).read_bytes().decode("utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("prompt"), str) and isinstance(
            row.get("completion"), str
        ):
            rows.append(row)
    return rows


def generated_rows(tok, model, torch, gen, rows, out, enable_thinking=None):
    "Rows the model writes itself: a user turn sampled where its chat template opens one, then "
    "its reply to that turn, prompted as training renders it (`enable_thinking`, where the "
    "family's rule sets one). Written to `out` as JSONL, prompt and completion, as training reads."
    context = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    marker = "⁣LITETUNE-CALIBRATION⁣"
    text = tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False)
    if not isinstance(text, str) or text.count(marker) != 1:
        raise ValueError("the chat template does not render a user turn's text exactly once")
    opening, closing = text.split(marker)
    stops = []
    for token in tok(closing, add_special_tokens=False)["input_ids"]:
        if tok.decode([token]).strip():
            stops.append(int(token))
            break
    if tok.eos_token_id is not None:
        stops += [tok.eos_token_id] if isinstance(tok.eos_token_id, int) else list(tok.eos_token_id)
    if not stops:
        raise ValueError("neither the template's end of turn nor the tokenizer's end is a token")
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops[-1]

    def sample(prompts, max_new):
        texts = []
        for i in range(0, len(prompts), gen["batch"]):
            chunk = [tok(p, add_special_tokens=False)["input_ids"]
                     for p in prompts[i : i + gen["batch"]]]
            width = max(len(c) for c in chunk)
            ids = torch.full((len(chunk), width), pad, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for j, c in enumerate(chunk):
                ids[j, width - len(c) :] = torch.tensor(c)
                mask[j, width - len(c) :] = 1
            with torch.no_grad():
                made = model.generate(
                    input_ids=ids, attention_mask=mask, do_sample=True,
                    temperature=gen["temperature"], top_k=gen["top_k"], top_p=1.0,
                    max_new_tokens=max_new, eos_token_id=stops, pad_token_id=pad,
                )
            texts += [tok.decode(m[width:], skip_special_tokens=True).strip() for m in made]
        return texts

    asked = sample([opening] * rows, gen["max_new_prompt"])
    asked = [a for a in asked if a]
    replies = sample(
        [tok.apply_chat_template([{"role": "user", "content": a}], tokenize=False,
                                 add_generation_prompt=True, **context) for a in asked],
        gen["max_new_completion"],
    )
    made = [{"prompt": a, "completion": r} for a, r in zip(asked, replies) if r]
    Path(out).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in made), encoding="utf-8"
    )
    return made


def calibration_ids(tok, rows, rendering, max_tokens):
    "Each row as training tokenized it (`build_examples`), cut to `max_tokens`."
    # General text (`whole_rows`) for a checkpoint whose prompts are not rendered through a chat
    # template (`runtime_rendered` false: its record's prompt mode, or no template) is one
    # paragraph the row halves: joined again by the space it was split at and tokenized once, as
    # the raw text reads, closed by the same terminator. Rendered through a template its halves
    # are a turn and a reply, as training renders them.
    if rendering.get("whole_rows") and not rendering["runtime_rendered"]:
        _, _, _, terminator = build_examples(tok, [], 1 << 30, False)
        ids = [list(tok(row["prompt"] + " " + row["completion"])["input_ids"]) + terminator["ids"]
               for row in rows]
        return [i[:max_tokens] for i in ids], terminator
    examples, _, _, terminator = build_examples(
        tok, rows, 1 << 30, rendering["runtime_rendered"], rendering.get("tools"),
        rendering.get("call_probe"), rendering.get("enable_thinking"),
    )
    return [list(ids)[:max_tokens] for ids, _ in examples], terminator


def picture_template(model_dir, images):
    "The bundle's template the rows with a picture were trained with: the copy `tune` kept beside "
    "the checkpoint (`template_file`), held to the sha256 it trained with; fetched as training "
    "fetched it (`bundle_template`) where there is no copy."
    kept = Path(model_dir) / str(images.get("template_file") or "")
    if images.get("template_file") and kept.is_file():
        raw = kept.read_bytes()
        if sha256_of(raw) != images["template_sha256"]:
            raise RunRefused(
                "%s hashes to %s, not the %s the checkpoint was trained with"
                % (kept, sha256_of(raw), images["template_sha256"])
            )
        return raw.decode("utf-8")
    return bundle_template(images)[0].decode("utf-8")


def has_pictures(spec, rows):
    "Whether `rows` are calibrated with their pictures: rows of a checkpoint `tune` trained on "
    "pictures (the spec names its `images`), at least one of them with a picture, or with a "
    "video where the spec names the images' `video`, whose frames are pictures."
    images = spec.get("images")
    return bool(images) and rows is not None and any(
        row.get("image") is not None
        or (bool(images.get("video")) and row.get("video") is not None)
        for row in rows
    )


def picture_processor(spec):
    "The checkpoint's own processor, set as `tune` set it (`set_processor`)."
    from transformers import AutoProcessor

    images = spec["images"]
    processor = AutoProcessor.from_pretrained(spec["model"])
    set_processor(
        processor, images.get("processor_settings") or {"max_soft_tokens": images["vision_tokens"]}
    )
    return processor


def picture_examples(spec, tok, processor, rows):
    "Rows with a picture as `tune` trained on them (`build_image_examples`): the picture with its "
    "prompt in one user turn of the bundle's template, expanded by the processor, the answer and "
    "the template's terminator after it; each row whole, as a cut inside the picture's soft "
    "tokens would leave them without their picture. (examples, terminator, soft tokens a row)."
    images = spec["images"]
    examples, _, _, terminator, soft = build_image_examples(
        tok, processor, rows, spec["data_dir"], 1 << 30, picture_template(spec["model"], images),
        images["vision_tokens"], images,
    )
    return examples, terminator, soft


def has_clips(spec, rows):
    "Whether `rows` are calibrated with their audio clips: rows of a checkpoint `tune` trained on "
    "audio (the spec names its `audio`), at least one of them with a clip."
    return bool(spec.get("audio")) and rows is not None and any(
        row.get("audio") is not None for row in rows
    )


def audio_examples(spec, tok, processor, rows):
    "Rows with an audio clip as `tune` trained on them (`build_audio_examples`): the prompt and "
    "then the clip in one user turn of the bundle's template, expanded by the checkpoint's own "
    "processor, the answer and the template's terminator after it; each row whole, as for a "
    "picture. (examples, terminator, soft tokens a row)."
    audio = spec["audio"]
    examples, _, _, terminator, soft = build_audio_examples(
        tok, processor, rows, spec["data_dir"], 1 << 30, picture_template(spec["model"], audio),
        audio,
    )
    return examples, terminator, soft


def picture_rows(model, torch, language_model, examples):
    "Each row with a picture as the language model is given it: `inputs_embeds`, the picture's "
    "soft tokens spliced in by the model's own vision tower and projector, taken on the way into "
    "the module that holds the decoder stack. Computed once, in float: GPTQ puts no weight of the "
    "tower or the projector on the grid."
    grab = {}

    def take(mod, args, kwargs):
        grab["embeds"] = kwargs.get("inputs_embeds")
        # Gemma 4's per-layer inputs, which its multimodal model computes from the token ids
        # with the picture's placeholders as padding (`Gemma4Model.forward`, transformers
        # 5.27.1) and hands the language model beside `inputs_embeds`: given `inputs_embeds`
        # alone, it would recover the ids from them, which a spliced picture does not match.
        grab["per_layer"] = kwargs.get("per_layer_inputs")
        raise Stop()

    rows = []
    hook = language_model.register_forward_pre_hook(take, with_kwargs=True)
    try:
        with torch.no_grad():
            for example in examples:
                ids = list(example[0])
                grab.clear()
                try:
                    model(
                        input_ids=torch.tensor([ids]),
                        attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
                        use_cache=False,
                        **image_inputs([example], len(ids), torch, torch.float32),
                    )
                except Stop:
                    pass
                embeds = grab.get("embeds")
                if embeds is None or tuple(embeds.shape[:2]) != (1, len(ids)):
                    raise ValueError(
                        "the language model was not given inputs_embeds for a row with a picture"
                    )
                row = {"ids": ids, "embeds": embeds.detach().float()}
                if grab.get("per_layer") is not None:
                    row["per_layer"] = grab["per_layer"].detach().float()
                rows.append(row)
    finally:
        hook.remove()
    return rows


def row_length(row):
    return len(row["ids"]) if isinstance(row, dict) else len(row)


def model_inputs(torch, chunk, pad):
    "A batch of calibration rows as the model's keyword arguments, and the mask of its tokens. "
    "Text rows (token ids) give `input_ids`, padded with `pad` after each row; rows with a "
    "picture (`picture_rows`) give `inputs_embeds`, padded with zeros. The one place every step "
    "that runs the model on calibration rows takes its inputs from."
    width = max(row_length(c) for c in chunk)
    mask = torch.zeros((len(chunk), width), dtype=torch.long)
    if isinstance(chunk[0], dict):
        hidden = chunk[0]["embeds"].shape[-1]
        embeds = torch.zeros((len(chunk), width, hidden), dtype=chunk[0]["embeds"].dtype)
        for j, c in enumerate(chunk):
            embeds[j, : len(c["ids"])] = c["embeds"][0]
            mask[j, : len(c["ids"])] = 1
        inputs = {"inputs_embeds": embeds, "attention_mask": mask}
        if "per_layer" in chunk[0]:
            # Padded with zeros too, under the same mask (`picture_rows`).
            shape = chunk[0]["per_layer"].shape[2:]
            per_layer = torch.zeros((len(chunk), width, *shape), dtype=chunk[0]["per_layer"].dtype)
            for j, c in enumerate(chunk):
                per_layer[j, : len(c["ids"])] = c["per_layer"][0]
            inputs["per_layer_inputs"] = per_layer
        return inputs, mask
    ids = torch.full((len(chunk), width), pad, dtype=torch.long)
    for j, c in enumerate(chunk):
        ids[j, : len(c)] = torch.tensor(c)
        mask[j, : len(c)] = 1
    return {"input_ids": ids, "attention_mask": mask}, mask


def layer_stacks(modules, torch):
    "Each `ModuleList` of more than one layer among `modules` whose every layer holds a fully "
    "connected weight."
    linear = torch.nn.Linear
    return [
        module
        for module in modules
        if isinstance(module, torch.nn.ModuleList) and len(module) > 1
        and all(any(isinstance(m, linear) for m in child.modules()) for child in module)
    ]


def decoder_layers(model, torch):
    "The decoder stack GPTQ puts on the grid: the longest `ModuleList` of layers that hold fully "
    "connected weights, inside the module transformers' `get_decoder` returns where the model has "
    "one; None where there is none. A vision tower is such a stack too, as deep as the decoder "
    "or deeper: InternVL3-1B's InternViT has 24 layers, as its Qwen2 decoder has, and comes "
    "first; taken, GPTQ put the tower on the grid and left the decoder float (2026-12-23)."
    if hasattr(model, "get_decoder"):
        decoder = model.get_decoder()
        stacks = layer_stacks(decoder.modules(), torch) if decoder is not None else []
    else:
        stacks = layer_stacks(model.modules(), torch)
    if not stacks:
        return None
    return max(stacks, key=len)


def decoder_missed(model, torch):
    "Whether `decoder_layers` found no stack because `get_decoder` gave no module, or one that "
    "holds none where the model holds one elsewhere (a vision tower's): the decoder was not "
    "found, which is no finding that the checkpoint has no stack GPTQ applies to. A model with "
    "no stack anywhere is not this, and is rounded to nearest as it always was."
    if not hasattr(model, "get_decoder"):
        return False
    return model.get_decoder() is None or bool(layer_stacks(model.modules(), torch))


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


# Values a read-back digests at once, about 64 MB of float32.
DIGEST_VALUES = 1 << 24


def saved_digests(path):
    # Each 2-D float tensor of a written safetensors file with its `digest`, the file read one
    # tensor and a block of rows at a time: the model is still held while this runs, and a whole
    # file read back beside it (a fp32 Gemma 4 E2B is 22 GB) was the step's peak. The file is
    # opened again for each tensor so the pages of one tensor are let go before the next.
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as f:
        entries = [(key, f.get_slice(key).get_shape(), f.get_slice(key).get_dtype())
                   for key in f.keys()]
    found = []
    for key, shape, dtype in entries:
        if len(shape) != 2 or dtype not in ("F16", "F32", "F64"):
            continue
        h = hashlib.sha256()
        step = max(1, DIGEST_VALUES // max(int(shape[1]), 1))
        with safe_open(str(path), framework="numpy") as f:
            part = f.get_slice(key)
            for start in range(0, int(shape[0]), step):
                rows = part[start:min(int(shape[0]), start + step)]
                h.update(np.ascontiguousarray(rows, dtype=np.float32).tobytes())
        found.append((key, h.hexdigest()))
    return found


def main(spec_path, result_path):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    PROGRESS["path"] = spec.get("progress_out")

    def rounded(reason):
        finish(result_path, method="round_to_nearest", reason=reason)

    def unfinished(reason):
        # The step failed on the way, not GPTQ found not to apply: the parent exports nothing.
        finish(result_path, method="gptq_unfinished", reason=reason)

    def failed(what, exc):
        "The checkpoint's refusal rounds: a ValueError or KeyError (transformers not taking it) "
        "or a Jinja template error (its chat template refusing a row), unless it says out of "
        "memory or disk. Anything else -- out of memory or disk, the network, a missing package, "
        "a file cut short (a JSONDecodeError is a ValueError) -- is this run's, exports nothing."
        said = f"{what}: {type(exc).__name__}: {exc}"
        template = type(exc).__module__.split(".")[0] == "jinja2"
        refused = isinstance(exc, (ValueError, KeyError)) and not isinstance(
            exc, (json.JSONDecodeError, UnicodeDecodeError)
        )
        if (refused or template) and not resource_failure(exc):
            rounded(said)
        unfinished(said)

    def seam_failed(what, exc):
        "litetune's own picture path failing -- the processor set as `tune` set it, a row "
        "rendered with its picture, the language model given `inputs_embeds` -- is no finding "
        "that GPTQ does not apply to the checkpoint: it exports nothing, never rounds."
        unfinished(f"{what}: {type(exc).__name__}: {exc}")

    rows = None
    instead_of = None
    if spec.get("data") is not None:
        rows = rows_of(spec["data"])
        if len(rows) < spec["min_rows"]:
            said = (
                f"{len(rows)} usable rows (a prompt and a completion) in {spec['data']}, fewer "
                f"than {spec['min_rows']}"
            )
            if not spec.get("generate"):
                rounded(said)
            # Too few to calibrate on: the model writes its own instead, as for no file at all.
            rows, instead_of = None, said
        else:
            random.Random(spec["seed"]).shuffle(rows)
            rows = rows[: spec["rows"]]

    import torch
    import transformers
    from transformers import AutoTokenizer

    torch.manual_seed(spec["seed"])
    # The family's own class where its rule names one (LFM2.5-VL's AutoModelForImageTextToText:
    # transformers 5.27.1 maps `lfm2_vl` to no causal LM); its vision tower and projector are
    # outside the module that holds the decoder stack, so GPTQ leaves them to the exporter.
    loader = getattr(transformers, spec.get("auto_model") or "AutoModelForCausalLM")
    # Rows with a picture, of a checkpoint `tune` trained on pictures: rendered and expanded as
    # training did (`build_image_examples`, with the spec `tune` recorded), by the checkpoint's
    # own processor and its tokenizer.
    images = spec.get("images")
    pictures = has_pictures(spec, rows)
    # Rows with an audio clip, of a checkpoint `tune` trained on audio: the same, by
    # `build_audio_examples` and the checkpoint's own processor as `tune` loaded it.
    audio = spec.get("audio")
    clips = has_clips(spec, rows)
    if audio and not clips:
        unfinished("the checkpoint was trained on audio clips, and its calibration rows carry "
                   "none: calibrated on text, its int4 would be fitted to rows it was not trained "
                   "on")
    if images and not pictures:
        # The parent holds the rows to this before the step runs (`picture_rows_problem`); here
        # for rows it did not see, such as none left to read.
        unfinished("the checkpoint was trained on pictures, and its calibration rows carry none: "
                   "calibrated on text, its int4 would be fitted to rows it was not trained on")
    processor = None
    if pictures:
        try:
            processor = picture_processor(spec)
        except Exception as exc:  # noqa: BLE001 -- the picture path's own
            seam_failed("the checkpoint's processor could not be loaded and set as `tune` set "
                        "it", exc)
    elif clips:
        try:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(spec["model"])
        except Exception as exc:  # noqa: BLE001 -- the audio path's own
            seam_failed("the checkpoint's processor could not be loaded as `tune` loaded it", exc)
    try:
        tok = processor.tokenizer if processor is not None else (
            AutoTokenizer.from_pretrained(spec["model"])
        )
        model = loader.from_pretrained(spec["model"], dtype=torch.float32)
    except Exception as exc:  # noqa: BLE001 -- sorted by `failed`
        failed("the checkpoint did not load as a causal LM", exc)
    model.eval()
    mark = timed("load", STARTED)

    generated = None
    if rows is None:
        gen = spec["generate"]
        try:
            rows = generated_rows(
                tok, model, torch, gen, spec["rows"], gen["out"],
                spec["rendering"].get("enable_thinking"),
            )
        except Exception as exc:  # noqa: BLE001 -- sorted by `failed`
            failed("the model could not write its own calibration rows", exc)
        generated = {"asked": spec["rows"], "kept": len(rows), "file": gen["out"],
                     "temperature": gen["temperature"], "top_k": gen["top_k"],
                     "max_new_tokens": [gen["max_new_prompt"], gen["max_new_completion"]],
                     "seed": spec["seed"], "instead_of": instead_of}
        if len(rows) < spec["min_rows"]:
            rounded(f"the model wrote {len(rows)} usable rows of its own, "
                    f"fewer than {spec['min_rows']}")
        mark = timed("generate", mark)

    rendering = dict(spec["rendering"])
    if rendering.get("runtime_rendered") is None:
        rendering["runtime_rendered"] = bool(getattr(tok, "chat_template", None))
    if generated is not None:
        # The rows the model wrote are bare turns, written through its chat template: they are
        # calibrated as the template renders them, whatever prompt mode the checkpoint records.
        rendering["runtime_rendered"] = True
        rendering["source"] = "chat template (rows the model wrote)"
    soft = examples = None
    if pictures:
        try:
            examples, terminator, soft = picture_examples(spec, tok, processor, rows)
        except Exception as exc:  # noqa: BLE001 -- the picture path's own
            seam_failed("the rows with a picture could not be rendered as training renders "
                        "them", exc)
        rendering["source"] = "bundle template (rows with a picture)"
        rendering["runtime_rendered"] = True
    elif clips:
        try:
            examples, terminator, soft = audio_examples(spec, tok, processor, rows)
        except Exception as exc:  # noqa: BLE001 -- the audio path's own
            seam_failed("the rows with an audio clip could not be rendered as training renders "
                        "them", exc)
        rendering["source"] = "bundle template (rows with an audio clip)"
        rendering["runtime_rendered"] = True
    else:
        try:
            # Training's own: prompt rendered and tokenized, completion tokenized on its own and
            # closed by the template's terminator; no length limit there, rows cut here instead.
            calib, terminator = calibration_ids(tok, rows, rendering, spec["max_tokens"])
        except Exception as exc:  # noqa: BLE001 -- sorted by `failed`
            failed("the calibration rows could not be rendered as training renders them", exc)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    def batches():
        for i in range(0, len(calib), spec["batch"]):
            yield model_inputs(torch, calib[i : i + spec["batch"]], pad)

    layers = decoder_layers(model, torch)
    if layers is None and decoder_missed(model, torch):
        unfinished("no stack of decoder layers was found where the checkpoint's get_decoder() "
                   "points (it gave no module, or one without a stack where the checkpoint holds "
                   "one elsewhere): its decoder was not found")
    if layers is None:
        rounded("no stack of decoder layers was found in the checkpoint")
    head = model.get_output_embeddings()
    # The language model: the module that holds the decoder stack, and the output projection.
    # A checkpoint with encoders beside it (Gemma 4's audio and vision towers): a text bundle
    # does not hold them, and one that does holds them as the exporter quantizes them itself
    # (int8 in Gemma 4 E2B's vision encoder), so their weights are not GPTQ's to put on the grid:
    # put there, the bundle check found every one of them missing (Gemma 4 E2B: 249 of 526).
    owner = next((n for n, m in model.named_modules() if any(c is layers for c in m.children())))
    every = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    kept, report_outside = core.language_model_weights(
        [n for n, _ in every], owner, next((n for n, m in every if m is head), None)
    )
    linears = {n: m for n, m in every if n in kept}
    if pictures or clips:
        # A clip's soft tokens are spliced in by the model's own audio tower and projector, as a
        # picture's are by its vision tower: the same seam, `inputs_embeds` taken on the way in.
        try:
            calib = picture_rows(model, torch, model.get_submodule(owner), examples)
        except Exception as exc:  # noqa: BLE001 -- the media path's own
            seam_failed("the rows with a %s could not be run through the model"
                        % ("picture" if pictures else "audio clip"), exc)
        examples = None
        mark = timed("pictures" if pictures else "audio", mark)
    calib = sorted(calib, key=row_length)
    tokens = sum(row_length(c) for c in calib)
    narrow = [n for n, m in linears.items() if m.in_features % core.GROUP]
    if narrow:
        rounded(
            f"{len(narrow)} fully connected weights have an input width that is not a multiple "
            f"of {core.GROUP} (first: {narrow[0]})"
        )
    embed = model.get_input_embeddings()
    head_name = next((n for n, m in linears.items() if m is head), None)
    tied = (
        head is not None
        and embed is not None
        and head.weight.data_ptr() == embed.weight.data_ptr()
    )
    # The LoRA bases' builder path (`keep_tied_head`) leaves the table in float for the quantizer
    # to round for both readers; `convert`'s own export keeps a tied projection's table when the
    # embedding is exported inside the language model by putting the one table on the grid here,
    # for the lookup and the projection both to read back (`recipes.readback_recipe(...,
    # shared_table=True)`).
    keep_tied = bool(tied and not spec["untie_head"] and spec.get("keep_tied_head"))
    shared_table = bool(tied and not spec["untie_head"] and not keep_tied)

    state = {}
    report = {"method": "gptq", "rows": len(calib), "tokens": tokens,
              "rendering": {"runtime_rendered": rendering["runtime_rendered"],
                            "whole_rows": bool(rendering.get("whole_rows")
                                               and not rendering["runtime_rendered"]),
                            "tools": bool(rendering.get("tools")),
                            "source": rendering.get("source"), "terminator": terminator},
              "torch": torch.__version__, "transformers": transformers.__version__,
              "layers_gptq": 0, "layers_rounded": [], "repaired_blocks": 0,
              "language_model": owner, "linears_outside_it": report_outside,
              "weighted_error": {"gptq": 0.0, "round_to_nearest": 0.0}, "on_grid": []}
    if generated is not None:
        report["generated"] = generated
    if pictures:
        report["pictures"] = {
            "rows": len(calib),
            "soft_tokens": [min(soft), max(soft)],
            "template": images.get("template_file"),
            "template_sha256": images["template_sha256"],
            "picture_size": images.get("picture_size"),
            "processor_settings": images.get("processor_settings"),
            "inputs": "inputs_embeds from the model's own vision tower and projector, in float",
            "cut": "none: rows with a picture are taken whole",
        }
    if clips:
        report["audio"] = {
            "rows": len(calib),
            "soft_tokens": [min(soft), max(soft)],
            "template": audio.get("template_file"),
            "template_sha256": audio["template_sha256"],
            "inputs": "inputs_embeds from the model's own audio tower and projector, in float",
            "cut": "none: rows with an audio clip are taken whole",
        }
    grid = {}  # module name -> digest of the on-grid weight
    onnx_grid = spec.get("grid", "litert") == "onnx"
    codes = {}  # ONNX_GRID: module name -> (codes, scales, zero points)
    if onnx_grid:
        report["grid"] = {"name": "onnx", "block": spec["block"], "zero_points": True}
        # The endings of what the exporter keeps as the float model's, norms among them: the
        # tuning leaves those norms as they are too.
        report["dense_endings"] = list(spec.get("dense", ()))
        narrow = [n for n, m in linears.items() if m.in_features % spec["block"]]
        if narrow:
            rounded(f"{len(narrow)} fully connected weights have an input width that is not a "
                    f"multiple of {spec['block']} (first: {narrow[0]})")

    def put(name, module, q, scales, w):
        q, changed = core.make_recoverable(q, scales, w)
        report["repaired_blocks"] += changed
        values = core.dequantize(q, scales)
        module.weight.data.copy_(torch.from_numpy(values))
        grid[name] = digest(values)

    def hessians(targets, run):
        "2/N X^T X of each target's input over the calibration tokens `run` feeds it."
        started = time.time()
        try:
            return hessians_of(targets, run)
        finally:
            timed(state["section"] + "_hessians", started)

    def hessians_of(targets, run):
        sums = {n: None for n in targets}
        counts = {n: 0 for n in targets}

        def hook_for(name):
            def hook(mod, inputs):
                x = inputs[0].detach()
                keep = state["mask"].reshape(-1).bool()
                x = x.reshape(-1, x.shape[-1])[keep].double()
                part = (x.T @ x)
                sums[name] = part if sums[name] is None else sums[name] + part
                counts[name] += x.shape[0]
            return hook

        hooks = [targets[n].register_forward_pre_hook(hook_for(n)) for n in targets]
        try:
            with torch.no_grad():
                run()
        finally:
            for h in hooks:
                h.remove()
        return {
            n: (None if not counts[n] else (2.0 / counts[n]) * sums[n].numpy())
            for n in targets
        }

    def forward_until(stop_at, only_first=False):
        "The whole model on every batch (or the first), cut after `stop_at` (None: the logits)."
        def run():
            hooks = []
            if stop_at is not None:
                def stop(mod, inputs, output):
                    raise Stop()
                hooks.append(stop_at.register_forward_hook(stop))
            try:
                for inputs, mask in batches():
                    state["mask"] = mask
                    try:
                        model(**inputs, use_cache=False)
                    except Stop:
                        pass
                    if only_first:
                        break
            finally:
                for h in hooks:
                    h.remove()
        return run

    def hidden_of(args, kwargs):
        return args[0] if args else kwargs["hidden_states"]

    def with_hidden(args, kwargs, hidden):
        if args:
            return (hidden, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": hidden}

    def first(output):
        return output[0] if isinstance(output, (tuple, list)) else output

    def capture():
        # Each layer's call on each batch, from one pass with float weights: the layer's own
        # arguments (masks, positions) depend on the inputs alone, so a layer can be run again
        # on the quantised previous layer's output without the layers before it.
        calls = [[] for _ in layers]
        masks = []

        def hook_for(index):
            def hook(mod, args, kwargs):
                kwargs = dict(kwargs)
                # A later layer's input is never read again: the replay gives each layer the
                # previous quantised layer's output in its place (`with_hidden`). Only layer 0's
                # and the first one of layer 1, for the check below, are kept; the rest held every
                # token of every batch of every layer (0.2 MB a token on Gemma 4 E2B).
                if index > 1 or (index == 1 and calls[1]):
                    args, kwargs = with_hidden(args, kwargs, None)
                calls[index].append((args, kwargs))
            return hook

        hooks = [layer.register_forward_pre_hook(hook_for(i), with_kwargs=True)
                 for i, layer in enumerate(layers)]
        def stop(mod, inputs, output):
            raise Stop()
        hooks.append(layers[len(layers) - 1].register_forward_hook(stop))
        try:
            with torch.no_grad():
                for inputs, mask in batches():
                    masks.append(mask)
                    try:
                        model(**inputs, use_cache=False)
                    except Stop:
                        pass
        finally:
            for h in hooks:
                h.remove()
        if any(len(c) != len(masks) for c in calls):
            raise ValueError("a layer was not called once per batch")
        if len(layers) > 1:
            # The replay must give back what the model computed: layer 0 run again on its
            # captured input equals layer 1's captured input.
            with torch.no_grad():
                args, kwargs = calls[0][0]
                again = first(layers[0](*args, **kwargs))
            want = hidden_of(*calls[1][0])
            if not torch.allclose(again, want, rtol=1e-4, atol=1e-5):
                raise ValueError("replaying a layer did not give the next layer's input")
            calls[1][0] = with_hidden(*calls[1][0], None)
        return calls, masks

    def quantise_group(names, h):
        "GPTQ for weights that read one input: one Hessian, one inverse factor, shared."
        started = time.time()
        try:
            solve(names, h)
        finally:
            timed(state["section"] + "_solve", started)

    def solve(names, h):
        hinv = None
        if h is not None and np.any(np.diag(h)):
            hinv = core.inverse_factor(h)
        for name in names:
            module = linears[name]
            dense = spec.get("dense", ())
            if onnx_grid and any(name == d or name.endswith("." + d) for d in dense):
                # The builder keeps it in float: off the grid, and the tuning's student too.
                report.setdefault("dense", []).append(name)
                continue
            w = module.weight.detach().float().numpy().copy()
            if onnx_grid:
                solve_affine(name, module, w, h, hinv)
                continue
            if hinv is None:
                report["layers_rounded"].append(name)
                q, s = core.rtn(w)
            else:
                q, s = core.gptq(w, h, hinv=hinv)
                started = time.time()
                rq, rs = core.rtn(w, clip=False)
                report["layers_gptq"] += 1
                report["weighted_error"]["gptq"] += core.weighted_error(
                    w, core.dequantize(q, s), h)
                report["weighted_error"]["round_to_nearest"] += core.weighted_error(
                    w, core.dequantize(rq, rs), h)
                # Part of the solve's time, and said apart: the report's comparison, not GPTQ.
                timed(state["section"] + "_error_report", started)
            put(name, module, q, s, w)

    def solve_affine(name, module, w, h, hinv):
        "ONNX_GRID: codes, scales and zero points; no readback to make them readable for."
        block = spec["block"]
        rq, rs, rz = core.rtn_affine(w, block)
        if hinv is None:
            report["layers_rounded"].append(name)
            q, s, z = rq, rs, rz
        else:
            q, s, z = core.gptq_affine(w, h, block, hinv=hinv)
            report["layers_gptq"] += 1
            report["weighted_error"]["gptq"] += core.weighted_error(
                w, core.dequantize_affine(q, s, z), h)
            report["weighted_error"]["round_to_nearest"] += core.weighted_error(
                w, core.dequantize_affine(rq, rs, rz), h)
        values = core.dequantize_affine(q, s, z)
        module.weight.data.copy_(torch.from_numpy(values))
        codes[name] = (q, s, z)

    def groups_in(targets, run_first):
        "The layer's weights in the order its forward reaches them, grouped by shared input."
        order, inputs, alive = [], {}, []

        def hook_for(name):
            def hook(mod, args):
                if name not in inputs:
                    order.append(name)
                    # The input tensor itself is kept until the grouping is done: an id (or an
                    # address) of one already freed can be handed to the next.
                    alive.append(args[0])
                    inputs[name] = id(args[0])
            return hook

        hooks = [targets[n].register_forward_pre_hook(hook_for(n)) for n in targets]
        try:
            with torch.no_grad():
                run_first()
        finally:
            for h in hooks:
                h.remove()
        groups = core.in_groups(order, inputs)
        alive.clear()
        return groups, [n for n in targets if n not in inputs]

    in_layers = set()
    state["section"] = "layers"
    mark = time.time()
    try:
        calls, masks = capture()
        report["hessians"] = (
            "each layer replayed on the quantised previous layer's output; within a layer, "
            "each group of weights reading one input quantised before the next is measured"
        )
    except Exception as exc:  # noqa: BLE001 -- any failure means: the slower, general path
        calls = masks = None
        report["hessians"] = (
            f"the whole model run up to each layer, each group of weights reading one input "
            f"quantised before the next is measured (replaying layers failed: "
            f"{type(exc).__name__}: {exc})"
        )
    hidden = [hidden_of(*c) for c in calls[0]] if calls else None
    mark = timed("capture", mark)
    progress(stage="decoder layers")
    for index, layer in enumerate(layers):
        targets = {n: m for n, m in linears.items() if any(m is x for x in layer.modules())}
        in_layers.update(targets)
        if calls is None:
            run_all, run_first = forward_until(layer), forward_until(layer, only_first=True)
        else:
            def replay(index=index, layer=layer, only_first=False):
                for b, (args, kwargs) in enumerate(calls[index]):
                    state["mask"] = masks[b]
                    a, k = with_hidden(args, kwargs, hidden[b])
                    layer(*a, **k)
                    if only_first:
                        break
            run_all = replay
            run_first = lambda replay=replay: replay(only_first=True)  # noqa: E731
        groups, missed = groups_in(targets, run_first)
        core.sequential(
            groups + [[n] for n in missed],
            lambda names, run_all=run_all, targets=targets: hessians(
                {names[0]: targets[names[0]]}, run_all
            )[names[0]],
            quantise_group,
        )
        if calls is not None:
            with torch.no_grad():
                for b, (args, kwargs) in enumerate(calls[index]):
                    a, k = with_hidden(args, kwargs, hidden[b])
                    hidden[b] = first(layer(*a, **k))
        progress(layer=index + 1, layers=len(layers))
    calls = hidden = None

    for name in [n for n in linears if n not in in_layers and n != head_name]:
        if onnx_grid:
            # The builder quantizes what is not a decoder layer's itself, as its int4 does
            # (Gemma 4's `per_layer_model_projection`). Named under a key of their own:
            # `linears_outside_it` is the count of the encoders' weights beside the language
            # model (`core.language_model_weights`), an int.
            report.setdefault("left_to_the_exporter", []).append(name)
            continue
        quantise_group([name], None)
    mark = timed("layers", mark)
    if report["layers_gptq"] == 0:
        # Not one decoder weight got a solve (no calibration activation reached any): what would
        # be saved is rounding to nearest throughout, reported as GPTQ. GPTQ did not apply; a
        # single layer rounded beside solved ones stays as `layers_rounded` lists it.
        rounded(f"no decoder weight received a GPTQ solve: all {len(report['layers_rounded'])} "
                "had no calibration activation (a zero Hessian), and every one would be rounded "
                "to nearest")
    if onnx_grid:
        # The output projection and the table stay the builder's (int8 for k_quant_last); only
        # the decoder layers' codes are written, beside the report.
        from safetensors.numpy import save_file

        progress(stage="saving")
        out = Path(spec["out"])
        out.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for name, (q, s, z) in codes.items():
            tensors[name + ".codes"] = np.ascontiguousarray(q, dtype=np.uint8)
            tensors[name + ".scales"] = np.ascontiguousarray(s, dtype=np.float32)
            tensors[name + ".zeros"] = np.ascontiguousarray(z, dtype=np.uint8)
        save_file(tensors, str(out / "codes.safetensors"))
        report["grid_keys"] = {name: name for name in codes}
        report["head"] = {"name": head_name, "tied": tied, "method": "the builder's"}
        timed("save", mark)
        report["phase_seconds"] = dict(PHASES)
        finish(result_path, **report)

    state["section"] = "head"
    table = None
    if keep_tied:
        # The output projection stays the embedding table, in float: the exporter keeps one
        # table for both, and the quantizer rounds it to nearest for both (min-max), which
        # the bundle check holds it to.
        table = digest(embed.weight.detach().float().numpy())
        report["head"] = {"name": head_name, "tied": True, "untied": False,
                          "rows": int(head.weight.shape[0]), "rounded_by": "quantizer min-max"}
    elif head is not None and head_name is not None:
        progress(stage="output projection")
        if tied and not shared_table:
            config = model.config
            for c in (config, getattr(config, "text_config", None)):
                if c is not None and hasattr(c, "tie_word_embeddings"):
                    c.tie_word_embeddings = False
            if hasattr(model, "_tied_weights_keys"):
                keys = model._tied_weights_keys
                model._tied_weights_keys = {} if isinstance(keys, dict) else None
            head.weight = torch.nn.Parameter(head.weight.detach().clone())
        if shared_table:
            # The table is also every token's embedding. GPTQ'd as the projection, it cost a
            # tuned gemma-3-270m-it 0.033 exact match against a GPTQ projection beside an int8
            # table (MEASUREMENTS.md, "One table for the embedding and the head"). Rounded to
            # nearest with min-max scales, the rule the quantizer applies to a table it is
            # given in float; `put` then sets the smallest integer of a block the quantizer's
            # readback could not read to +-1, as for every GPTQ weight.
            w = head.weight.detach().float().numpy().copy()
            q, s = core.rtn(w, clip=False)
            put(head_name, head, q, s, w)
            report["layers_rounded"].append(head_name)
            method = "round_to_nearest"
        elif spec.get("head_int8"):
            # Every recipe served keeps the projection at int8 per channel (`recipes.head_int8`):
            # left in float, its own copy, for the readback rules to round (min-max), as they
            # round the int8 embedding lookup. The bundle check holds it to int8.
            method = HEAD_INT8_METHOD
        else:
            h = hessians({head_name: head}, forward_until(None))[head_name]
            quantise_group([head_name], h)
            method = "gptq" if head_name not in report["layers_rounded"] else "round_to_nearest"
        report["head"] = {"name": head_name, "tied": tied, "untied": tied and not shared_table,
                          "shared_table": shared_table, "method": method,
                          "rows": int(head.weight.shape[0])}
    mark = timed("head", mark)

    progress(stage="saving")
    out = Path(spec["out"])
    model.save_pretrained(out)
    tok.save_pretrained(out)
    # The names on file are not always the module names (transformers renames some on save):
    # each on-grid weight is found in what was written by its value, and recorded by its key.
    saved = [
        (key, value)
        for path in sorted(out.glob("*.safetensors"))
        for key, value in saved_digests(path)
    ]
    report["on_grid"], missing = core.keys_by_value(grid, saved)
    # Which key each module's weight was saved under, for the tuning step (`int4_tune`), which
    # rewrites those tensors at new scales.
    # Weights with equal values whose names do not tell their keys apart are left out here and
    # listed, and the tuning, which would write each one's own scales, refuses them.
    report["grid_keys"], report["grid_keys_unplaced"] = core.key_of_each(grid, saved)
    if missing:
        shutil.rmtree(out, ignore_errors=True)
        unfinished(
            f"{len(missing)} weights GPTQ wrote are not in the saved checkpoint (first: "
            f"{missing[0]})"
        )
    if table is not None:
        keys = [key for key, value in saved if value == table]
        if not keys:
            shutil.rmtree(out, ignore_errors=True)
            unfinished("the embedding table the output projection shares is not in the saved "
                       "checkpoint")
        report["tied_table"] = keys[0]
    source = Path(spec["model"])
    if not source.is_dir():  # a Hub id: its snapshot in the local cache, as loaded above
        from huggingface_hub import snapshot_download

        source = Path(snapshot_download(spec["model"]))
    for item in source.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and not item.name.endswith(
            ".safetensors.index.json"
        ):
            own = item.name in ("litetune.json", "chat_template.jinja")
            if own or not (out / item.name).exists():
                shutil.copy2(item, out / item.name)
    timed("save", mark)
    report["phase_seconds"] = dict(PHASES)
    finish(result_path, **report)

"""

# `GPTQ_SCRIPT`'s entry point, apart from it: the tuning step's script (`int4_tune`) is built on
# the same helpers and has its own.
GPTQ_MAIN = """

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
"""

COMPARE_SCRIPT = r'''
"""litetune: are the bundle's int4 weights the GPTQ step's? (`litetune.int4_gptq`)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import gptq_core as core  # noqa: E402

INT4 = 17  # TensorType.INT4
BLOCKWISE = 2  # QuantizationDetails.BlockwiseQuantization


# TensorType numbers of the scale tensors the quantizer can write, and how to read them.
SCALE_DTYPES = {1: np.float16, 0: np.float32}  # FLOAT16, FLOAT32


def scales_read(graph, quantization):
    """How a weight's scales are read: their buffer, their tensor's type and shape."""
    t = graph.tensors[quantization.details.scales]
    return int(t.buffer), int(t.type), tuple(int(x) for x in t.shape)


def block_read(graph, quantization):
    """The rest of how blocks are read: zero points (their buffer, type and shape, or None),
    the block shape, and the quantized dimension."""
    details = quantization.details
    index = getattr(details, "zeroPoints", None)
    zero_points = None
    if index is not None and index >= 0:
        t = graph.tensors[index]
        zero_points = (int(t.buffer), int(t.type), tuple(int(x) for x in t.shape))
    shape = getattr(details, "blockShape", None)
    return (
        zero_points,
        tuple(int(x) for x in shape) if shape is not None else None,
        getattr(quantization, "quantizedDimension", None),
    )


def data_of(model, litertlm, section, tensor):
    buffer = model.buffers[tensor.buffer]
    if buffer.data is not None and len(buffer.data):
        return np.asarray(buffer.data, dtype=np.uint8)
    if getattr(buffer, "offset", 0) and buffer.offset > 1:
        raw = litertlm.get_section_buffer(section)
        return np.frombuffer(raw, dtype=np.uint8, offset=buffer.offset, count=buffer.size)
    raise ValueError(f"no data for tensor {tensor.name!r}")


def is_head(head, name, shape):
    """Whether a fully connected weight is the output projection GPTQ left for the int8 rule:
    the module it was named by, as the exporter writes a module into a weight's name
    (`Linear_<module>;`), and the vocabulary's rows."""
    return (
        head is not None
        and f"Linear_{head['module']};" in name
        and int(shape[0]) == int(head["rows"])
    )


def head_reading(graph, tensor, q, name, values=None):
    """How the bundle stores the output projection or a token table: its type, and its scales'
    layout; with `values` (`int8_values`), also whether its integers and scales are the
    checkpoint's weight rounded per channel."""
    scales = getattr(q, "scale", None) if q is not None else None
    zeros = getattr(q, "zeroPoint", None) if q is not None else None
    found = {
        "tensor": name,
        "type": int(tensor.type),
        "blockwise": q is not None and q.detailsType == BLOCKWISE,
        "scales": None if scales is None else int(len(scales)),
        "rows": int(tensor.shape[0]),
        "quantized_dimension": None if q is None else int(q.quantizedDimension),
        "zero_points": None if zeros is None else int(np.count_nonzero(np.asarray(zeros))),
    }
    if values is not None:
        found["values"] = values
    return found


INT8 = 9  # TensorType.INT8


def stored_int8(model, litertlm, section, tensor, q):
    """An int8 per-channel weight's integers (rows x columns) and its scales, as stored; None
    where it is not one."""
    if int(tensor.type) != INT8 or q is None or q.scale is None or tensor.shape is None:
        return None
    rows, cols = (int(x) for x in tensor.shape)
    scales = np.asarray(q.scale, dtype=np.float32)
    if scales.size != rows:
        return None
    raw = data_of(model, litertlm, section, tensor)
    return raw.view(np.int8)[: rows * cols].reshape(rows, cols), scales


def per_channel_check(codes, scales, weight):
    # Whether `codes` at `scales` are `weight` rounded as litert-quantizer 0.12.0 rounds a
    # symmetric int8 per-channel tensor, reproduced in its own float32 arithmetic, so the check
    # needs no tolerance (`algorithms/uniform_quantize/uniform_quantize_tensor.py`): the scale of
    # a row is max(max |w|, 1e-9) / 127 in float32 (:550, :579, :587), each integer
    # np.rint(w / scale) of the float32 quotient (:370, :379), half to even, clipped to
    # -127..127, the narrow range of a symmetric tensor of 8 bits (:330, :72-73). Scales and
    # integers are held to that exactly; a NaN anywhere fails.
    w = np.asarray(weight, dtype=np.float32)
    bound = np.maximum(np.abs(w).max(axis=1), np.float32(1e-9)).astype(np.float32)
    expected = (bound / np.float32(127.0)).astype(np.float32)
    stored = np.asarray(scales, dtype=np.float32).reshape(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale_rel = float(np.max(np.abs(stored.astype(np.float64) - expected) / expected))
        q = np.divide(w, stored[:, None], dtype=np.float32)
        nearest = np.clip(np.rint(q), -127, 127)
    off = int(np.count_nonzero(~(codes.astype(np.float32) == nearest)))
    exact = bool(np.array_equal(stored, expected))
    return {"scale_max_rel": scale_rel, "values_off": off, "equal": exact and off == 0}


# Rows a check reads at once: about 2**24 values, a few hundred MB of float64 at most.
CHECK_VALUES = 1 << 24


def tensor_shapes(path):
    "Each tensor's shape in a safetensors file, from its header, no tensor read."
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as f:
        return {name: tuple(f.get_slice(name).get_shape()) for name in f.keys()}


class Rows:
    "A checkpoint weight read in rows from its safetensors file, as float32."

    def __init__(self, path, name, shape):
        self.path, self.name, self.shape = path, name, tuple(int(x) for x in shape)

    def read(self, start, stop):
        from safetensors import safe_open

        try:
            with safe_open(str(self.path), framework="numpy") as f:
                return np.asarray(f.get_slice(self.name)[start:stop], dtype=np.float32)
        except (TypeError, ValueError):
            # numpy has no bfloat16, and most checkpoints of the Gemma 4 family are saved in it.
            with safe_open(str(self.path), framework="pt") as f:
                return f.get_slice(self.name)[start:stop].float().numpy()


def per_channel_check_rows(codes, scales, weight, step=None):
    """`per_channel_check` of a weight (`Rows`, or an array) a block of rows at a time: the verdict
    is the whole weight's, the memory a block's."""
    rows, cols = weight.shape
    step = step or max(1, CHECK_VALUES // max(cols, 1))
    read = weight.read if hasattr(weight, "read") else (
        lambda start, stop: np.asarray(weight[start:stop], dtype=np.float32))
    scale_rel, off, equal = 0.0, 0, True
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        got = per_channel_check(codes[start:stop], scales[start:stop], read(start, stop))
        # Each block's own verdict: a NaN scale fails its block, where max() would drop it.
        equal = equal and got["equal"]
        rel = got["scale_max_rel"]
        # A NaN, once seen, stays: a later block's finite maximum does not replace it.
        if scale_rel == scale_rel:
            scale_rel = rel if rel != rel else max(scale_rel, rel)
        off += got["values_off"]
    return {"scale_max_rel": scale_rel, "values_off": off, "equal": bool(equal)}


VALUES_READ = {}


def int8_values(model, litertlm, section, tensor, q, candidates):
    """How a stored int8 table or projection compares with the checkpoint's weight it rounds: the
    one of its shape among `candidates` (name -> float array), the weights this operand may be
    (`int8_roles`). None of its shape, or more than one, fails: the operand is held to one weight
    of its own, not to whichever matches. Once per buffer, scales and role: several signatures
    read one table."""
    key = (section, int(tensor.buffer), tuple(q.scale) if q is not None and q.scale is not None
           else None, tuple(sorted(candidates)))
    if key not in VALUES_READ:
        VALUES_READ[key] = _int8_values(model, litertlm, section, tensor, q, candidates)
    return VALUES_READ[key]


def _int8_values(model, litertlm, section, tensor, q, candidates):
    stored = stored_int8(model, litertlm, section, tensor, q)
    if stored is None:
        return {"equal": False, "detail": "not int8 with one scale a row"}
    codes, scales = stored
    shaped = sorted(k for k, w in candidates.items() if w.shape == codes.shape)
    if not shaped:
        return {"equal": False, "detail": f"no checkpoint weight of its shape {list(codes.shape)}"}
    if len(shaped) > 1:
        return {"equal": False,
                "detail": f"{len(shaped)} checkpoint weights of its shape ({', '.join(shaped)}), "
                          "not one it is to round"}
    return dict(per_channel_check_rows(codes, scales, candidates[shaped[0]]), weight=shaped[0])


def int8_roles(weights, head_key):
    """The checkpoint weights the output projection and the embedding tables are each to round
    (`weights`: every two-dimensional embedding weight and the projection, by name). A projection
    the checkpoint holds apart (`head_key`, a weight of its own: tie_word_embeddings false)
    rounds that weight alone, and no table may round it. One it does not hold is tied to the
    token table (transformers saves a tied projection as the table): it rounds a table."""
    tables = {k: w for k, w in weights.items() if k != head_key}
    if head_key is not None and head_key in weights:
        return {head_key: weights[head_key]}, tables
    return tables, tables


def main(spec_path, result_path):
    from litert_quantizer.utils import litertlm_utils, tfl_flatbuffer_utils
    from safetensors import safe_open

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    # The weights GPTQ put on the grid, by the keys they were saved under (the GPTQ step found
    # each by its value in what it wrote: transformers renames some on save). Only those, and
    # the tied table, are read.
    wanted = set(spec["on_grid"])
    table_key = spec.get("tied_table")
    checkpoint, table = {}, None
    for path in sorted(Path(spec["checkpoint"]).glob("*.safetensors")):
        with safe_open(str(path), framework="numpy") as f:
            for name in f.keys():
                if name in wanted:
                    checkpoint[name] = f.get_tensor(name).astype(np.float32)
                if name == table_key:
                    table = f.get_tensor(name).astype(np.float32)
    missing = sorted(wanted - set(checkpoint))
    # The float weights the int8 projection and tables round: every two-dimensional weight that
    # is an embedding table, and the projection GPTQ named, where the checkpoint holds it apart.
    # Named and shaped here, not read: a weight is read in rows, and only where a stored
    # tensor of its shape is compared with it (`int8_values`).
    int8_candidates = {}
    head_spec = spec.get("head_int8") or None
    if head_spec is not None or spec.get("tables_int8"):
        head_key = f"{head_spec['name']}.weight" if head_spec else None
        for path in sorted(Path(spec["checkpoint"]).glob("*.safetensors")):
            for name, shape in tensor_shapes(path).items():
                if len(shape) == 2 and ("embed" in name or name == head_key):
                    int8_candidates[name] = Rows(path, name, shape)
    head_candidates, table_candidates = int8_roles(
        int8_candidates, f"{head_spec['name']}.weight" if head_spec else None)
    bundle = litertlm_utils.LiteRTLMFile(spec["bundle"])
    shipped, other, seen, tied, lookups, fc_tables = [], [], set(), [], {}, set()
    # The output projection GPTQ left in float for the readback rules to round to int8 per
    # channel (`head_int8`): found by the module GPTQ named it by, as the exporter writes a
    # module into a weight's name (`Linear_<name>;`), and by its rows, the vocabulary's.
    head = spec.get("head_int8") or None
    heads = []
    first_reading, differ, encoder_int4 = {}, [], []
    # The decoder's sections; with `encoders`, the vision and audio encoders' and adapters' too.
    # The exporter quantizes those itself (int8, measured on a Gemma 4 E2B picture bundle) and
    # GPTQ leaves their weights alone: there, a weight that is not int4 in blocks of 32 is none of
    # this check's, but one that is must be GPTQ's like any other -- else the readback rules
    # reached it and read back a grid GPTQ never wrote.
    kinds = ("prefill_decode", "vision", "audio") if spec.get("encoders") else ("prefill_decode",)
    # The token tables the recipe stores at int8 per channel (`tables_int8`): every embedding
    # lookup of the language model, in the decoder's sections and in the embedder the exporter
    # writes apart (`tf_lite_embedder`, `tf_lite_per_layer_embedder`), read as it is stored.
    tables_int8 = bool(spec.get("tables_int8"))
    table_readings = []
    if tables_int8:
        kinds = kinds + ("embedder",)
    for section in range(len(bundle.sections)):
        kind = (bundle.get_model_type(section) or "").lower()
        if not any(k in kind for k in kinds):
            continue
        model = bundle.read_model(section)
        if model is None:
            continue
        if "embedder" in kind and "prefill_decode" not in kind:
            for graph in model.subgraphs:
                for op in graph.operators:
                    if tfl_flatbuffer_utils.TFL_OP_CODE_TO_NAME.get(
                        model.operatorCodes[op.opcodeIndex].builtinCode
                    ) == "EMBEDDING_LOOKUP":
                        t = graph.tensors[op.inputs[1]]
                        table_readings.append(head_reading(
                            graph, t, t.quantization, t.name.decode("utf-8", "replace"),
                            int8_values(model, bundle, section, t, t.quantization,
                                        table_candidates)))
            continue
        encoder = "prefill_decode" not in kind
        # The tables an embedding lookup reads: a fully connected weight among them is an output
        # projection the exporter kept tied to the embedding.
        tables = {
            graph.tensors[op.inputs[1]].buffer
            for graph in model.subgraphs
            for op in graph.operators
            if tfl_flatbuffer_utils.TFL_OP_CODE_TO_NAME.get(
                model.operatorCodes[op.opcodeIndex].builtinCode
            ) == "EMBEDDING_LOOKUP"
        }
        for graph in model.subgraphs:
            for op in graph.operators:
                code = model.operatorCodes[op.opcodeIndex].builtinCode
                op_name = tfl_flatbuffer_utils.TFL_OP_CODE_TO_NAME.get(code)
                if op_name == "EMBEDDING_LOOKUP" and encoder:
                    continue  # an encoder's own table: not the language model's lookups
                if op_name == "EMBEDDING_LOOKUP" and tables_int8:
                    t = graph.tensors[op.inputs[1]]
                    table_readings.append(head_reading(
                        graph, t, t.quantization, t.name.decode("utf-8", "replace"),
                        int8_values(model, bundle, section, t, t.quantization,
                                    table_candidates)))
                if op_name == "EMBEDDING_LOOKUP":
                    # The table each lookup reads: its integers' buffer and how its scales are
                    # read (buffer, type, shape). It shares the projection's table when an int4
                    # block-32 fully connected weight of its shape reads both the same way, so
                    # the two dequantise alike (only the output projection has the table's shape).
                    looked = graph.tensors[op.inputs[1]]
                    tq = looked.quantization
                    blockwise = tq is not None and tq.detailsType == BLOCKWISE
                    scales = scales_read(graph, tq) if blockwise else None
                    shape = tuple(int(x) for x in looked.shape)
                    block = int(tq.details.blockSize) if blockwise else None
                    blocks = block_read(graph, tq) if blockwise else None
                    # Keyed by everything it is read as, so that two signatures reading one
                    # buffer differently are two entries, each judged.
                    kind = int(looked.type)
                    read_as = (section, looked.buffer, scales, shape, blocks, kind, block)
                    lookups[read_as] = {
                        "tensor": looked.name.decode("utf-8", "replace"),
                        "type": int(looked.type),
                        "block": block,
                    }
                    continue
                if op_name != "FULLY_CONNECTED":
                    continue
                tensor = graph.tensors[op.inputs[1]]
                name = tensor.name.decode("utf-8", "replace")
                q = tensor.quantization
                # Every op is judged on how it reads its weight, before the one-per-buffer skip
                # below: one signature read right must not hide another read otherwise.
                if encoder:
                    # GPTQ writes no encoder weight: an int4 one in blocks of 32 there is one the
                    # readback rules reached, whatever it equals; any other is the exporter's own.
                    if (
                        tensor.type == INT4
                        and q is not None
                        and q.detailsType == BLOCKWISE
                        and q.details.blockSize == core.GROUP
                        and {"tensor": name} not in encoder_int4
                    ):
                        encoder_int4.append({"tensor": name})
                    continue
                if is_head(head, name, tensor.shape):
                    heads.append(head_reading(
                        graph, tensor, q, name,
                        int8_values(model, bundle, section, tensor, q, head_candidates)))
                    continue
                if tensor.type != INT4 or q is None or q.detailsType != BLOCKWISE:
                    bad = {"tensor": name, "type": int(tensor.type)}
                    if bad not in other:
                        other.append(bad)
                    continue
                if q.details.blockSize != core.GROUP:
                    bad = {"tensor": name, "block": int(q.details.blockSize)}
                    if bad not in other:
                        other.append(bad)
                    continue
                scales_how = scales_read(graph, q)
                if scales_how[1] not in SCALE_DTYPES:
                    bad = {"tensor": name, "scales_type": scales_how[1]}
                    if bad not in other:
                        other.append(bad)
                    continue
                blocks = block_read(graph, q)
                bad = None
                if blocks[0] is not None:
                    # The grid is symmetric: values are the integers times their scales, which
                    # is what is compared below. A weight with zero points is read otherwise.
                    bad = {"tensor": name, "zero_points": True}
                elif blocks[1] is not None or blocks[2] not in (None, 0):
                    # Decoded below as rows of blocks along the input (no block shape at all,
                    # not even an empty one, and quantized dimension 0, as the quantizer writes
                    # them): any other layout is not that.
                    bad = {"tensor": name, "block_shape": blocks[1],
                           "quantized_dimension": blocks[2]}
                if bad is not None:
                    if bad not in other:
                        other.append(bad)
                    continue
                read_as = (section, tensor.buffer, scales_how, tuple(int(x) for x in tensor.shape))
                fc_tables.add(read_as + (blocks,))
                # Each distinct reading of a weight is decoded: the first is matched against
                # what GPTQ wrote, every later one (a signature reading the buffer with other
                # scales) must equal the first, or the bundle computes two weights from one.
                if read_as in seen:
                    continue
                seen.add(read_as)
                rows, cols = (int(x) for x in tensor.shape)
                ints = core.unpack_int4(data_of(model, bundle, section, tensor), rows * cols)
                raw_scales = data_of(model, bundle, section, graph.tensors[q.details.scales])
                scales = np.frombuffer(
                    raw_scales.tobytes(), dtype=SCALE_DTYPES[scales_how[1]]
                ).astype(np.float32)
                if scales.size != rows * (cols // core.GROUP):
                    # Scales that do not give one per row and block: not the int4 grid GPTQ wrote.
                    other.append({"tensor": name, "scales": int(scales.size)})
                    continue
                values = core.dequantize(ints.reshape(rows, cols), scales.reshape(rows, -1))
                first = first_reading.setdefault((section, tensor.buffer), values)
                if table_key is not None and tensor.buffer in tables:
                    # The LoRA bases' tied projection, once per buffer, judged as before; a
                    # later reading of it is held to the first, as any other weight's is.
                    if first is values:
                        tied.append((name, values))
                    elif not np.array_equal(first, values):
                        differ.append({"tensor": name})
                    continue
                if first is not values:
                    if not np.array_equal(first, values):
                        differ.append({"tensor": name})
                    continue
                shipped.append((name, values))
    # The constants the checkpoint's config declares a converter folds into some weights
    # (`core.declared_folds`): the only weights, and the only constants, held to GPTQ's
    # integers at scaled scales; every other weight is held to GPTQ's values exactly.
    config_path = Path(spec["checkpoint"]) / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        config = {}
    folds = core.declared_folds(config if isinstance(config, dict) else {})
    report = core.match_exact(shipped, checkpoint, folds)
    report["folds"] = folds
    if table_key is not None:
        report["tied"] = core.tied_table_report(tied, table, table_key)
    report["absent"] = sorted(set(report["absent"]) | set(missing))
    report["not_int4_block32"] = other
    report["readings_differ"] = differ
    report["encoder_int4"] = encoder_int4
    report["head_int8"] = {"expected": head, "found": heads} if head is not None else None
    report["tables_int8"] = {"found": table_readings} if tables_int8 else None
    report["checkpoint_weights"] = len(checkpoint)
    report["shared_table_expected"] = bool(spec.get("shared_table"))
    report["lookup_tables"] = [
        dict(found, shares_projection=key[:5] in fc_tables and found["block"] == core.GROUP
             and found["type"] == INT4)
        for key, found in sorted(lookups.items(), key=lambda item: str(item[0]))
    ]
    Path(result_path).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
'''
