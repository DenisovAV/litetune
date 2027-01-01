"""`--recipe int4-tuned`: GPTQ's int4, then tuned on a GPU toward the float model's answers.

`int4` (`int4_gptq`) puts every fully connected weight of the language model on the block-32
int4 grid by GPTQ, on the CPU. `int4-tuned` starts from those integers and keeps them: what it
trains is what is not an integer -- one gain on every block's scale, the norms' weights, and the
bias of a layer that has one (a layer without one gets none: the checkpoint the exporter reads
has no place for it). The teacher is the float checkpoint itself, on rows of the training split
GPTQ calibrated on (another draw of them): the loss is KL(float || int4) of the next-token
distribution over the whole vocabulary at each position its row marks (a text row: every token
but the last), so no label is read. The student computes as the CPU does: LiteRT-LM's XNNPACK
int8 inputs (`int8_input`), or onnxruntime's CPU provider's (`int8_blocks`). The steps are those
SmolVLA's tuned int4 was measured with (`vla_int4_tune.TUNING`, 160 at 2e-4, then 240 at 1e-4),
and the step kept is the one whose KL on rows held back from fitting is least; held back from
the tuning, not from GPTQ.

The tuned weights are still on the grid -- the same integers at other scales -- so the export
reads them back and the bundle check holds the bundle's fully connected weights to the tuned
checkpoint value for value, as it does GPTQ's (`int4_gptq.check_bundle`). It does not read the
norms or biases: those are written into the checkpoint the exporter reads, each under the key
whose values and name are its own (`gptq_core.key_of_each`).

It needs a GPU (CUDA, or a Mac's through MPS) with room for the float model's language model,
and the machine room for the whole float model besides (it is loaded on the CPU first): without
a GPU, `int4-tuned` is refused, with the reason, before GPTQ runs (`probe`). Where the tuning
does not bring the held-back KL at least `TUNING["min_gain"]` nearer, nothing is exported for the
recipe, and the report says so: `int4` is that file already. The gate and the KL the record keeps
are measured on the rows that chose the step, so they are the chosen step's own: no row the
choice did not see measures them.

`TUNE_SOURCE` runs inside the export environment, after `int4_gptq.GPTQ_SCRIPT`, whose helpers
(the rows, their rendering, the report) it uses. `tune_int4` in it is the step itself, apart from
the rows and from the file: a caller gives it the rows (`rows`), the weights on the grid
(`weights`) and the norms to tune, and gets back new scales and norm weights; writing a file of
them is the caller's.
"""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

from litetune import envs, int4_gptq, int4_resume
from litetune.events import EventStream
from litetune.progress import POLL_S, PROGRESS_FILE_NAME, ProgressWatcher, fresh_progress_file

logger = logging.getLogger(__name__)

# The recipe name (`recipes.TUNED_RECIPES`), and the check that it can be made on this machine.
RECIPE: Final = "int4-tuned"
CHECK_NAME: Final = "int4-tuned: a GPU to tune on"

TUNED: Final = "tuned"
NOT_TUNED: Final = "not_tuned"
UNFINISHED: Final = "unfinished"

WORK_NAME: Final = "tuned"
CHECKPOINT_NAME: Final = "checkpoint"
REPORT_NAME: Final = "tune.json"
# The ONNX target's result in the tuned work's checkpoint directory (`int4_onnx` reads it).
TUNED_ONNX_NAME: Final = "tuned.safetensors"
PROBE_NAME: Final = "probe.json"

# What the step tunes with. Rows: drawn from the calibration rows (the training split `tune`
# recorded, `int4_gptq.calibration_source`), some to fit on and others, never fitted, to choose
# the step by. The phases are SmolVLA's measured ones (`vla_int4_tune.TUNING`, 4e-4 diverged
# there): each is (steps, learning rate) and starts from the best step so far, on a cosine with
# ten steps of warm-up. A tuning that does not bring the held-back KL `min_gain` nearer is not kept;
# that KL is the one on the rows that chose the step.
TUNING: Final[Mapping[str, Any]] = {
    "fit_rows": 768,
    "choose_rows": 96,
    "min_fit_rows": 64,
    "min_choose_rows": 8,
    "max_tokens": int4_gptq.MAX_TOKENS,
    "batch": 8,
    "phases": [[160, 2e-4], [240, 1e-4]],
    "check_every": 40,
    "min_gain": 0.1,
    "seed": 5,
    # The GPU memory the step asks for beyond the language model's own weights, in bytes: the
    # activations of one row of `max_tokens` and its logits over the vocabulary, several times.
    "headroom_bytes": 6e9,
}


def tuning_spec(device_setting: str | None) -> dict[str, Any]:
    """`TUNING`, with the operator's `LITETUNE_DEVICE` ("cpu" there means no GPU)."""
    return {**TUNING, "device": device_setting}


def tuned_limitation(reason: str) -> str:
    """What a report says when `int4-tuned` made no file."""
    return f"{RECIPE} made no file: {reason}. `--recipe int4` needs no GPU"


# ---------------------------------------------------------------------------
# The host side: run the script, read what it says.
# ---------------------------------------------------------------------------


def tune_script() -> str:
    """The tuning script: GPTQ's helpers, then `TUNE_SOURCE`."""
    from litetune.llm_audio import AUDIO_CLIP_SOURCE
    from litetune.tune import (
        AUDIO_EXAMPLES_SOURCE,
        EXAMPLES_SOURCE,
        PICTURE_EXAMPLES_SOURCE,
    )

    return (
        int4_gptq.GPTQ_HEADER
        + f"\nRESOURCE_MARKERS = {int4_gptq.RESOURCE_MARKERS!r}\n"
        + "\nIGNORE_INDEX = -100\n"
        + int4_gptq.RENDERING_SOURCE
        + EXAMPLES_SOURCE
        + PICTURE_EXAMPLES_SOURCE
        + AUDIO_CLIP_SOURCE
        + AUDIO_EXAMPLES_SOURCE
        + int4_gptq.GPTQ_SCRIPT
        + TUNE_SOURCE
    )


def _write(work: Path, spec: dict[str, Any]) -> tuple[Path, Path]:
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(int4_gptq.CORE_FILE, work / int4_gptq.CORE_FILE.name)
    script = work / "litetune_int4_tune.py"
    script.write_text(tune_script(), encoding="utf-8")
    spec_path = work / f"{spec['mode']}_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    return script, spec_path


def probe(
    env: envs.StageEnv,
    model: str,
    work: Path,
    *,
    device_setting: str | None,
    timeout: int = 600,
) -> str | None:
    """Why `int4-tuned` cannot run on this machine, or None: no GPU in the export environment, or
    one without room for the checkpoint's language model. Asked before GPTQ runs, which takes
    the better part of an hour on a large model and would be for nothing."""
    result = work / PROBE_NAME
    try:
        script, spec = _write(
            work,
            {"mode": "probe", "model": str(model), "settings": tuning_spec(device_setting)},
        )
        result.unlink(missing_ok=True)
    except OSError as exc:
        return f"the GPU check could not be set up: {exc}"
    try:
        proc = env.run(["python", str(script), str(spec), str(result)], timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"the GPU check did not finish within {timeout} s"
    except OSError as exc:
        return f"the GPU check could not be started: {exc}"
    try:
        said = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return (
            f"the GPU check exited {proc.returncode} without an answer: "
            f"{int4_gptq._last_line(proc.stderr or '')}"
        )
    if not isinstance(said, dict):
        return "the GPU check's answer is not a JSON object"
    if said.get("method") == TUNED:
        return None
    return str(said.get("reason") or "the GPU check gave no reason")


class TuneProgressWatcher(ProgressWatcher):
    """The tuning script's records as `progress` events: each check of the held-back rows."""

    def __init__(self, path: Path | None, events: EventStream, poll_s: float = POLL_S) -> None:
        super().__init__(path, events, poll_s)

    def _parse(self, line: str) -> dict[str, Any]:
        data = json.loads(line)
        if not isinstance(data, dict):
            raise ValueError(f"not a JSON object: {type(data).__name__}")
        for key in ("step", "steps"):
            value = data.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} is not a non-negative integer: {value!r}")
        kl = data.get("kl")
        if isinstance(kl, bool) or not isinstance(kl, int | float):
            raise ValueError(f"kl is not a number: {kl!r}")
        return {"step": data["step"], "steps": data["steps"], "kl": float(kl)}

    def _emit(self, record: dict[str, Any]) -> None:
        self._events.progress(
            f"int4-tuned: step {record['step']}/{record['steps']}, held-back KL "
            f"{record['kl']:.5f}",
            **record,
        )


def run_tune(
    env: envs.StageEnv,
    model: str,
    gptq: int4_gptq.Int4Weights,
    work: Path,
    *,
    rendering: dict[str, Any],
    device_setting: str | None,
    timeout: int | None,
    events: EventStream | None = None,
    target: str = int4_gptq.LITERT_GRID,
    record_of: str | None = None,
    base_model: str | None = None,
    store: int4_resume.Store | None = None,
    head8: Mapping[str, Any] | None = None,
) -> int4_gptq.Int4Weights:
    """Tune GPTQ's weights (`gptq`, a GPTQ result with its checkpoint) on the GPU.

    `head8`: on ONNX, the exporter's 8-bit output projection as `int4_onnx.head8` computed it in
    the build environment (`values`, a .npy, and its `digest`): the student reads it as stored.

    `store`: where GPTQ's result is recorded for a rerun (`gptq.resume_record`), the tuning runs
    in an entry of the store in place of `work`, saves its state there at each check, and in a
    rerun continues from the last one saved (`int4_resume`); its record says from which step.

    `target`: the grid GPTQ was run on (`int4_gptq.LITERT_GRID`, or `ONNX_GRID`, whose result is
    one file, `TUNED_ONNX_NAME`, for `int4_onnx` to write into the builder's graph).

    Returns the weights as GPTQ's are returned -- method GPTQ, a checkpoint on the grid, a report
    -- with the tuning's record in the report under "tuning"; or, where no tuned file is to be
    made, `int4_gptq.unfinished` with the reason (not tuned, failed, out of time). The rows are
    drawn from the training split GPTQ calibrated on, by a draw of their own.

    `record_of` and `base_model` are `int4_gptq.run_gptq`'s: the checkpoint whose records say
    how it was trained, where `model` is a repaired copy, and `--base-model`. A checkpoint
    trained on pictures is tuned on rows with their pictures or not at all, as GPTQ was.
    """
    assert gptq.gptq and gptq.checkpoint is not None and gptq.report_path is not None
    report = gptq.report or {}
    data = (
        report.get("generated", {}).get("file")
        if isinstance(report.get("generated"), dict)
        else None
    )
    if data is None and gptq.calibration is not None and gptq.calibration.path is not None:
        data = str(gptq.calibration.path)
    if data is None:
        return int4_gptq.unfinished("no calibration rows to tune on", gptq.calibration)
    trained = str(record_of or model)
    try:
        pictures = int4_gptq.checkpoint_pictures(trained, base_model)
    except int4_gptq.PictureRecordError as exc:
        return int4_gptq.unfinished(str(exc), gptq.calibration)
    audio = None
    if pictures is None:
        try:
            audio = int4_gptq.checkpoint_audio(trained, base_model)
        except int4_gptq.PictureRecordError as exc:
            return int4_gptq.unfinished(str(exc), gptq.calibration)
    rows = int4_gptq.CalibrationSource(
        None if isinstance(report.get("generated"), dict) else Path(data),
        gptq.calibration.origin if gptq.calibration is not None else None,
        f"the rows GPTQ calibrated on, {data}",
    )
    if pictures is not None or audio is not None:
        check = int4_gptq.picture_rows_problem if audio is None else int4_gptq.audio_rows_problem
        problem = check(trained, rows)
        if problem is not None:
            return int4_gptq.unfinished(problem, gptq.calibration)
    if pictures is None:
        # As GPTQ's (`int4_gptq.unseen_video_problem`): rows with a video are not tuned on as
        # their text.
        problem = int4_gptq.unseen_video_problem(trained, rows, base_model)
        if problem is not None:
            return int4_gptq.unfinished(problem, gptq.calibration)
    fields: dict[str, Any] = {
        "mode": "tune",
        "data": data,
        # How training rendered a row (`int4_gptq.rendering_of`), as GPTQ was given it; a
        # file of rows the model wrote is rendered by its chat template, as GPTQ did.
        "rendering": (
            rendering | {"runtime_rendered": True}
            if isinstance(report.get("generated"), dict)
            # General text, as GPTQ was given it (`int4_gptq.calibration_ids`).
            else rendering | {"whole_rows": True}
            if rows.origin == int4_gptq.GENERAL_TEXT
            else rendering
        ),
        "settings": tuning_spec(device_setting),
        "target": target,
        # A checkpoint `tune` trained on pictures: tuned on its rows with the picture, as
        # GPTQ calibrated on them, and loaded with the family's own class.
        **int4_gptq.picture_fields(pictures, data),
        # Likewise for one trained on audio clips (`int4_gptq.checkpoint_audio`).
        **int4_gptq.audio_fields(audio, data),
        **int4_gptq.loader_fields(trained, base_model),
        # Its digest, not where it is, keys a rerun (`int4_resume.tune_key`).
        **(
            {"head8": {k: v for k, v in head8.items() if k != "values"}}
            if head8 is not None
            else {}
        ),
    }
    resume: dict[str, Any] = {}
    kept = gptq.kept
    try:
        if store is not None and gptq.resume_record is not None:
            # GPTQ's result is recorded in the store: the tuning runs in an entry of its own,
            # keyed by that record and its spec, and resumes from the state its last check
            # saved there in an earlier attempt.
            key = int4_resume.tune_key(
                gptq.resume_record, fields, script=tune_script(), core=int4_gptq.CORE_FILE
            )
            work = int4_resume.tune_entry(store, key)
            kept = (*kept, work)
            resume = {"resume_state": str(work / int4_resume.STATE_NAME), "resume_key": key}
            if int4_resume.saved_state(store, work) is not None and events is not None:
                events.note(
                    f"int4-tuned: resuming from the state an earlier attempt saved ({key[:12]})"
                )
        out = work / CHECKPOINT_NAME
        result = work / REPORT_NAME
        progress_out = work / PROGRESS_FILE_NAME if events is not None else None
        if out.exists():
            shutil.rmtree(out)
        progress_out = fresh_progress_file(progress_out) if progress_out is not None else None
        script, spec = _write(
            work,
            {
                **fields,
                "model": str(model),
                "gptq_checkpoint": str(gptq.checkpoint),
                "gptq_report": str(gptq.report_path),
                "out": str(out),
                "progress_out": str(progress_out) if progress_out is not None else None,
                **({"head8_values": str(head8["values"])} if head8 is not None else {}),
                **resume,
            },
        )
        result.unlink(missing_ok=True)
    except OSError as exc:  # owned.OwnedPathError among them: a link is refused, not followed
        failed = int4_gptq.unfinished(
            f"the tuning step could not be set up: {exc}", gptq.calibration
        )
        failed.kept = kept
        return failed
    if events is not None:
        limit = "no time limit" if timeout is None else f"at most {timeout} s"
        events.note(f"int4-tuned: tuning GPTQ's scales and norms on the GPU ({limit})")
    watcher = (
        TuneProgressWatcher(progress_out, events)
        if events is not None
        else contextlib.nullcontext()
    )
    weights: int4_gptq.Int4Weights | None = None
    try:
        with watcher:
            weights = _run(env, script, spec, result, out, gptq, timeout, target)
        weights.kept = kept
    finally:
        if (weights is None or not weights.gptq) and out.exists():
            shutil.rmtree(out, ignore_errors=True)
    return weights


def _run(
    env: envs.StageEnv,
    script: Path,
    spec: Path,
    result: Path,
    out: Path,
    gptq: int4_gptq.Int4Weights,
    timeout: int | None,
    target: str = int4_gptq.LITERT_GRID,
) -> int4_gptq.Int4Weights:
    source = gptq.calibration
    try:
        proc = env.run(["python", str(script), str(spec), str(result)], timeout=timeout)
    except subprocess.TimeoutExpired:
        return int4_gptq.unfinished(
            f"the tuning step did not finish within --timeout-s ({timeout} s)", source
        )
    except OSError as exc:
        return int4_gptq.unfinished(f"the tuning step could not be started: {exc}", source)
    stderr = proc.stderr or ""
    if proc.returncode != 0 or not result.is_file():
        logger.warning(
            "the tuning step failed:\n%s", envs.masked_tail(stderr, int4_gptq.STDERR_QUOTED)
        )
        how = (
            f"was killed by signal {-proc.returncode}"
            if proc.returncode < 0
            else f"exited {proc.returncode}"
        )
        weights = int4_gptq.unfinished(
            f"the tuning step {how}: {int4_gptq.failure_line(stderr)}", source
        )
        weights.returncode = proc.returncode
        weights.stderr_tail = envs.masked_tail(stderr, int4_gptq.STDERR_QUOTED)
        return weights
    try:
        said = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return int4_gptq.unfinished(f"the tuning step's report could not be read: {exc}", source)
    if not isinstance(said, dict):
        return int4_gptq.unfinished("the tuning step's report is not a JSON object", source)
    tuning = said.get("tuning") if isinstance(said.get("tuning"), dict) else {}
    if said.get("method") != TUNED:
        weights = int4_gptq.unfinished(
            str(said.get("reason") or "the tuning step gave no reason"), source
        )
        weights.report = (gptq.report or {}) | {"tuning": tuning}
        weights.report_path = result
        return weights
    wrote = out / (TUNED_ONNX_NAME if target == int4_gptq.ONNX_GRID else "config.json")
    if not wrote.is_file():
        return int4_gptq.unfinished(
            f"the tuning step reported success and wrote no checkpoint in {out}", source
        )
    return replace(
        gptq,
        checkpoint=out,
        report=(gptq.report or {}) | {"tuning": tuning},
        report_path=result,
        returncode=0,
        stderr_tail="",
    )


def tuning_said(report: Mapping[str, Any] | None) -> str:
    """What a passed check adds about the tuning."""
    said = (report or {}).get("tuning")
    if not isinstance(said, dict) or said.get("tuned") is not True:
        return ""
    return (
        f"; tuned on {said.get('device')} for {said.get('steps')} steps on "
        f"{said.get('fit_rows')} rows ({said.get('layers')} weights' block scales, "
        f"{said.get('norms')} norms, {said.get('biases')} biases): KL to the float model on "
        f"the {said.get('choose_rows')} held-back rows that chose the step, "
        f"{said.get('kl_before'):.5f} before, {said.get('kl_after'):.5f} after"
        + (
            f", resumed from step {said['resumed_from_step']} of an earlier attempt"
            if said.get("resumed_from_step") is not None
            else ""
        )
        + (
            f", with {', '.join(said['student_in_float'])} in float as the tuning computed them"
            if said.get("student_in_float")
            else ""
        )
        + (
            f", {', '.join(said['norms_untuned'])} left as the float model's, as the exporter "
            "keeps them"
            if said.get("norms_untuned")
            else ""
        )
    )


# ---------------------------------------------------------------------------
# The script, run with the export environment's interpreter beside a copy of gptq_core.py,
# after GPTQ_SCRIPT's helpers.
# ---------------------------------------------------------------------------

TUNE_SOURCE: Final = r'''


class NotTuned(Exception):
    """Why no tuned file is made on this machine or with these rows."""


def tuning_device(torch, setting, need):
    """(The GPU to tune on, the bytes it needs), or NotTuned: none, or one with less free memory
    than `need()`, which is asked only once there is a GPU (a Hub id's headers are fetched)."""
    if setting == "cpu":
        raise NotTuned("LITETUNE_DEVICE is cpu, and int4-tuned needs a GPU")
    if torch.cuda.is_available():
        device, free = "cuda", torch.cuda.mem_get_info()[0]
    elif torch.backends.mps.is_available():
        # What Metal recommends this process may hold, less what it holds; the export
        # environment has no psutil to ask what the rest of the machine leaves free.
        device = "mps"
        free = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
    else:
        raise NotTuned("int4-tuned tunes on a GPU, and the export environment sees none "
                       "(no CUDA device, no MPS)")
    needed = need()
    if free < needed:
        raise NotTuned(f"int4-tuned needs about {needed / 1e9:.0f} GB of free memory on the GPU "
                       f"for this checkpoint, and this {device} has {free / 1e9:.0f} GB")
    return device, needed


def tables_and_towers(name, shape):
    "Tensors the step keeps off the GPU: embedding tables, and encoders beside the language model."
    lowered = name.lower()
    return "embed" in lowered or any(t in lowered for t in ("vision", "audio", "multi_modal"))


def bytes_needed(model, settings):
    """The GPU memory the step takes for the checkpoint at `model`, from its files' headers: the
    language model's weights in float32, one byte more for each fully connected value (its
    integer), and the headroom."""
    from safetensors import safe_open

    def shapes():
        source = Path(model)
        if not source.is_dir():
            # A Hub id: a snapshot already in the cache is read as a folder is (offline too);
            # otherwise the files' headers only, not the weights.
            from huggingface_hub import get_safetensors_metadata, snapshot_download

            try:
                source = Path(snapshot_download(model, allow_patterns=["*.safetensors*"],
                                                local_files_only=True))
            except (OSError, ValueError):  # LocalEntryNotFoundError: not in the cache
                source = None
            if source is None or not any(source.glob("*.safetensors")):
                for info in get_safetensors_metadata(model).files_metadata.values():
                    for key, t in info.tensors.items():
                        yield key, t.shape
                return
        for path in sorted(source.glob("*.safetensors")):
            with safe_open(str(path), framework="numpy") as f:
                for key in f.keys():
                    yield key, f.get_slice(key).get_shape()

    total = 0
    for key, shape in shapes():
        if tables_and_towers(key, shape):
            continue
        count = 1
        for d in shape:
            count *= int(d)
        total += count * (5 if len(shape) == 2 else 4)
    return total + settings["headroom_bytes"]


def probe_main(spec, result_path):
    import torch

    try:
        device, needed = tuning_device(torch, spec["settings"]["device"],
                                       lambda: bytes_needed(spec["model"], spec["settings"]))
    except NotTuned as exc:
        finish(result_path, method="not_tuned", reason=str(exc))
    finish(result_path, method="tuned", device=device, needed_bytes=needed)


def int8_input(torch, x):
    """LiteRT-LM's CPU (XNNPACK) dynamic int8 of a fully connected input: one asymmetric scale a
    row, 0 inside the range, gradient 1 (`xnn_qd8_asymmetric_quantization_params`)."""
    with torch.no_grad():
        lo = x.amin(-1, keepdim=True).clamp(max=0)
        hi = x.amax(-1, keepdim=True).clamp(min=0)
        s = ((hi - lo) / 255).clamp_min(1e-12)
        zero = torch.round(-128 - lo / s).clamp(-128, 127)
        y = (torch.clamp(torch.round(x / s) + zero, -128, 127) - zero) * s
    return x + (y - x).detach()


def int8_blocks(torch, x, block):
    """MatMulNBits' input on onnxruntime's CPU provider at accuracy_level 4, with zero points:
    int8, one symmetric scale per `block` values along the row, gradient 1. A 7x256 by 256x64
    MatMulNBits of block 32 with zero points gave onnxruntime 1.32.0's CPU output to within 7e-6
    on a Mac, against 0.08 for a float input (2026-12-23; lora_project/measurements/
    2026-12-23-int4-tuned-llm/scripts/int8_blocks_probe.py). The student is the CPU provider's;
    no other provider's arithmetic is modelled."""
    with torch.no_grad():
        shape = x.shape
        b = x.reshape(*shape[:-1], shape[-1] // block, block)
        s = (b.abs().amax(-1, keepdim=True) / 127)
        y = (torch.round(b / torch.where(s == 0, torch.ones_like(s), s)) * s).reshape(shape)
    return x + (y - x).detach()


def grid_function(torch):
    """y = x W^T for W = q * s per block, with W made in the forward and again in the backward,
    never kept: the gradient reaches x and the scales, not the integers."""

    class Grid(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, q, s):
            n, k = q.shape
            w = (q.view(n, s.shape[1], -1).to(x.dtype) * s[:, :, None]).view(n, k)
            ctx.save_for_backward(x, q, s)
            return x @ w.T

        @staticmethod
        def backward(ctx, gy):
            x, q, s = ctx.saved_tensors
            n, k = q.shape
            qf = q.view(n, s.shape[1], -1).to(gy.dtype)
            gx = None
            if ctx.needs_input_grad[0]:
                gx = gy @ (qf * s[:, :, None]).view(n, k)
            gw = gy.reshape(-1, n).T @ x.reshape(-1, k)
            gs = (gw.view(n, s.shape[1], -1) * qf).sum(-1)
            return gx, None, gs

    return Grid


class Mode:
    "Which model the shared modules compute: the float teacher or the int4 student."
    student = False


# The parameters the student reads otherwise than the teacher outside the decoder layers: the
# token table and the output projection as the file stores them (`tune_main`). Each entry is
# (module, attribute, the teacher's Parameter, the student's), swapped in by `set_mode`, so that
# the teacher computes with the checkpoint's own float values.
SWAPS = []


def set_mode(student):
    "Make the shared modules compute the student (True) or the float teacher (False)."
    Mode.student = student
    for module, name, teacher, its in SWAPS:
        setattr(module, name, its if student else teacher)


def head_input_hook(torch, target, block=32):
    """A forward pre-hook for an output projection the file stores at 8 bits: the student's
    input made int8 as the file makes it (`int8_input` on LiteRT, `int8_blocks` of `block` on
    ONNX), the teacher's left as it is."""

    def hook(module, args):
        if not Mode.student:
            return None
        x = args[0]
        y = int8_input(torch, x.float()) if target != "onnx" else int8_blocks(torch, x.float(),
                                                                                block)
        return (y.to(x.dtype), *args[1:])

    return hook


def dual_linear(torch, linear, q, s, target, device, grid, z=None):
    """`linear` as both models: its float weight (the teacher's) and its frozen integers at
    scales `s` times one trained gain each (the student's); a bias it has is trained too.
    `target` "onnx": `q` codes 0..15 and `z` a zero point per block, the integers q - z."""
    nn, F = torch.nn, torch.nn.functional

    class Dual(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features, self.out_features = linear.in_features, linear.out_features
            # The teacher's weight: the module's own where it is on the GPU already, a copy of
            # it where it is not (an output projection tied to a table kept on the CPU).
            self.weight = nn.Parameter(linear.weight.detach().float().to(device),
                                       requires_grad=False)
            self.float_bias = (None if linear.bias is None
                               else linear.bias.detach().float().to(device))
            self.bias = None
            ints = q
            if z is not None:
                block = q.shape[1] // z.shape[1]
                ints = q.astype(np.int16) - np.repeat(z.astype(np.int16), block, axis=1)
                ints = ints.astype(np.int8)
            self.block = ints.shape[1] // s.shape[1]
            self.q = torch.from_numpy(ints).to(device)
            self.scales = torch.from_numpy(s.astype(np.float32)).to(device)
            self.gain = nn.Parameter(torch.zeros_like(self.scales))
            self.shift = None
            if self.float_bias is not None:
                # One unit of the shift moves the bias by its own mean magnitude.
                self.unit = float(self.float_bias.abs().mean().clamp_min(1e-3))
                self.shift = nn.Parameter(torch.zeros_like(self.float_bias))

        def stored(self):
            """The scales as the file stores them (LiteRT: bf16 mantissa, fp16; ONNX: float32,
            as they are), gradient 1."""
            s = self.scales * (1 + self.gain)
            if target != "litert":
                return s
            kept = s.detach().to(torch.bfloat16).to(torch.float16).float()
            return s + (kept - s).detach()

        def tuned_bias(self):
            if self.float_bias is None:
                return None
            return self.float_bias + self.shift * self.unit

        def forward(self, x):
            if not Mode.student:
                return F.linear(x, self.weight, self.float_bias)
            x = x.float()
            if target == "litert":
                x = int8_input(torch, x)
            elif target == "onnx":
                x = int8_blocks(torch, x, self.block)
            y = grid.apply(x, self.q, self.stored())
            b = self.tuned_bias()
            return y if b is None else y + b

    return Dual()


def int8_rows(torch, weight):
    """`weight` as the quantizer stores an int8 per-channel tensor and reads it back: symmetric,
    one scale per row of max |w| / 127, integers rounded to nearest and clamped to -128..127
    (litert-quantizer 0.12.0 `min_max_uniform_quantize`, as `HEAD_INT8_METHOD`'s rule asks)."""
    w = weight.detach().float().cpu()
    # The quantizer's bound is at least 1e-9 before it is divided by 127
    # (`uniform_quantize_tensor.py:550,579`).
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-9) / 127.0
    return (torch.clamp(torch.round(w / scale), -128, 127) * scale).to(weight.dtype)


def blocks_8bit_rows(torch, weight, block=32):
    """`weight` as mobius' embedding graph stores a token table and GatherBlockQuantized reads it
    back (`onnx_mobius.gather_8bit`): symmetric in blocks of `block` along the row, one scale per
    block of max |w| / 127, integers rounded to nearest and clamped to -127..127, a block of zeros
    read as zeros."""
    w = weight.detach().float().cpu()
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // block, block)
    scale = blocks.abs().amax(dim=-1, keepdim=True) / 127.0
    safe = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = torch.clamp(torch.round(blocks / safe), -127, 127)
    return (codes * scale).reshape(rows, cols).to(weight.dtype)


def per_layer_tables(model):
    "The per-layer tables a Gemma 4 or Bolt language model looks up beside its token table."
    return [n for n, _ in model.named_modules() if n.endswith("embed_tokens_per_layer")]


def norm_form(torch, norm, device):
    """How `norm`'s weight scales its output: "plain" (x * w), "offset" (x * (1 + w)), or None
    for a norm this step does not know how to write back."""
    w = norm.weight
    with torch.no_grad():
        x = torch.randn(3, w.shape[-1], device=device)
        saved = w.detach().clone()
        try:
            # A norm called with more than its input (Qwen 3.5's gated norm takes a gate) is
            # one this step does not write back.
            y = norm(x)
            w.zero_()
            y0 = norm(x)
        except TypeError:  # a forward that wants more arguments than the input
            return None
        finally:
            w.copy_(saved)
        if hasattr(norm, "bias") and getattr(norm, "bias") is not None:
            return None
        if float(y0.abs().max()) == 0.0:
            return "plain"
        if torch.allclose(y, y0 * (1 + saved), rtol=1e-4, atol=1e-5):
            return "offset"
    return None


def written_norm(w, gain, form):
    """The weight a norm of `form` is written with so that it computes its output times
    (1 + `gain`): w (1 + g) for x * w, and (1 + w)(1 + g) - 1 for x * (1 + w)."""
    return w * (1 + gain) if form == "plain" else (1 + w) * (1 + gain) - 1


def gained(before, after, min_gain):
    """Whether the KL went from `before` to `after` at least `min_gain` nearer: a KL that is
    not a number, or one that was 0 already, is no gain."""
    import math

    if not (math.isfinite(before) and math.isfinite(after)) or before <= 0:
        return False
    return after <= before * (1 - min_gain)


def save_state(torch, path, state):
    """`state` saved to `path` by `torch.save` into a new file beside it, flushed to disk, then
    renamed over it: a kill leaves the state of the last check or of the one before, whole."""
    import os
    import tempfile

    path = Path(path)
    handle, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=".litetune-")
    try:
        with os.fdopen(handle, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def load_state(torch, resume):
    """The state an earlier attempt saved at `resume["path"]`, or None where there is none. One
    saved for another key is refused: the host keys the folder, so it is not this tuning's."""
    path = Path(resume["path"])
    if not path.is_file():
        return None
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if state.get("key") != resume["key"]:
        raise ValueError("the tuning state at %s was saved for another tuning" % path)
    return state


def tune_int4(torch, np, core, model, rows, weights, norms, settings, target="litert",
              report=None, resume=None):
    """Tune the int4 `weights` of `model` to its own float outputs.

    `model`: the float model, with the language model's modules on the GPU and its embedding
    tables wherever the caller put them. `rows(part)`: the rows of "fit" or "choose", each a dict
    of the model's inputs ("input_ids" or "inputs_embeds", "attention_mask") and "positions", a
    bool mask of where the KL is taken. `weights`: {linear name: (q int8, stored scales)}, GPTQ's.
    `norms`: names of the norm modules to tune. `target`: "litert" (block 32, LiteRT-LM's CPU
    int8 inputs simulated). Returns ({name: (q, new stored scales)}, {norm name: weight},
    {linear name: bias}, record), or raises NotTuned; `report`, where given, is the record,
    filled in as the step goes, so a caller has it either way. `target` "onnx" (blocks of
    `int4_gptq.ONNX_BLOCK` with zero points, MatMulNBits' int8 input simulated): `weights` and
    the scales returned are {name: (codes, scales, zero points)}.

    `resume`, where given, is {"path", "key"}: the state at each check -- the parameters, the
    best step's, the checks, the optimizer's moments, the row order and its generator -- is saved
    there (`save_state`), and a state found there when the tuning starts is continued from, so
    that the result is the one an uninterrupted run gives; the record says from which step
    ("resumed_from_step"). GPTQ's weights and the rows are the caller's, as they were.
    """
    import math

    F = torch.nn.functional
    started = time.time()
    device = settings["device_in_use"]
    grid = grid_function(torch)
    record = report if report is not None else {}
    duals = {}
    for name, w in weights.items():
        linear = model.get_submodule(name)
        duals[name] = dual_linear(torch, linear, w[0], w[1], target, device, grid,
                                  w[2] if len(w) > 2 else None)
        model.set_submodule(name, duals[name])
    forms, skipped = {}, []
    for name in norms:
        m = model.get_submodule(name)
        form = norm_form(torch, m, device)
        if form is None:
            skipped.append(name)
        else:
            forms[name] = form
    gains = {n: torch.nn.Parameter(torch.zeros(model.get_submodule(n).weight.shape[-1],
                                               device=device)) for n in forms}

    def norm_hook(name):
        def hook(module, inputs, output):
            if not Mode.student:
                return output
            return output * (1 + gains[name])
        return hook

    hooks = [model.get_submodule(n).register_forward_hook(norm_hook(n)) for n in forms]
    params = [d.gain for d in duals.values()]
    params += [d.shift for d in duals.values() if d.shift is not None]
    params += list(gains.values())
    fit, choose = rows("fit"), rows("choose")

    def logits(row):
        inputs = {k: v for k, v in row.items() if k not in ("positions", "text_ids", "text_mask")}
        if "text_ids" in row:
            # A row with a picture or a clip: its text positions embedded by the table this
            # model reads -- the float one for the teacher, the file's for the student
            # (`media_row`) -- and the media positions as the tower made them.
            # On the GPU: the row was made on the CPU, and the table, kept on the CPU
            # (`off_gpu`), hands its output to the GPU.
            embeds = inputs["inputs_embeds"].to(device).clone()
            mask = row["text_mask"].to(device)
            text = model.get_input_embeddings()(row["text_ids"]).to(device)
            embeds[mask] = text[mask].to(embeds.dtype)
            inputs["inputs_embeds"] = embeds
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = model(**inputs, use_cache=False).logits[0]
        return out[row["positions"][0].to(device)].float()

    def kl(row, grad):
        set_mode(False)
        with torch.no_grad():
            t = F.log_softmax(logits(row), -1)
        set_mode(True)
        if grad:
            s = F.log_softmax(logits(row), -1)
        else:
            with torch.no_grad():
                s = F.log_softmax(logits(row), -1)
        return (t.exp() * (t - s)).sum(-1).mean()

    checks, best = [], {"kl": math.inf, "step": 0, "params": None}
    total = sum(steps for steps, _ in settings["phases"])

    def check(step):
        with torch.no_grad():
            value = float(sum(float(kl(r, False)) for r in choose) / len(choose))
        checks.append([step, value, round(time.time() - started, 1)])
        progress(step=step, steps=total, kl=value)
        if value < best["kl"]:
            best.update(kl=value, step=step, params=[p.detach().cpu().clone() for p in params])

    def save(phase, i, done, order, generator, optimizer):
        if resume is None:
            return
        save_state(torch, resume["path"], {
            "key": resume["key"], "phase": phase, "i": i, "done": done, "order": list(order),
            "generator": generator.get_state(), "optimizer": optimizer.state_dict(),
            "params": [p.detach().cpu().clone() for p in params],
            "best": dict(best), "checks": checks, "elapsed": time.time() - started,
        })

    saved = load_state(torch, resume) if resume is not None else None
    try:
        if saved is None:
            check(0)
        else:
            checks.extend(saved["checks"])
            best.update(saved["best"])
            started -= saved["elapsed"]
            record["resumed_from_step"] = saved["done"] + saved["i"]
        if best["params"] is None:
            raise NotTuned(f"the KL to the float model on {len(choose)} held-back rows is not a "
                           f"number before tuning ({checks[0][1]})")
        generator = torch.Generator().manual_seed(settings["seed"])
        order, done, stopped = [], 0, None
        start_phase, start_i = 0, 0
        if saved is not None:
            generator.set_state(saved["generator"])
            order, done = list(saved["order"]), saved["done"]
            start_phase, start_i = saved["phase"], saved["i"]
            if start_i == settings["phases"][start_phase][0]:
                # Saved at the check that ended its phase: the next one starts from the best.
                done, start_phase, start_i = done + start_i, start_phase + 1, 0
        for phase, (steps, rate) in enumerate(settings["phases"]):
            if phase < start_phase:
                continue
            mid = saved is not None and phase == start_phase and start_i > 0
            with torch.no_grad():
                for p, v in zip(params, saved["params"] if mid else best["params"]):
                    p.copy_(v.to(device))
            optimizer = torch.optim.AdamW(params, lr=rate, weight_decay=0, betas=(0.9, 0.95))
            if mid:
                optimizer.load_state_dict(saved["optimizer"])
            for i in range(start_i + 1 if mid else 1, steps + 1):
                for group in optimizer.param_groups:
                    cosine = 0.5 * (1 + math.cos(math.pi * i / steps))
                    group["lr"] = rate * (0.05 + 0.95 * cosine) * min(1.0, i / 10)
                if len(order) < settings["batch"]:
                    order = torch.randperm(len(fit), generator=generator).tolist()
                batch, order = order[:settings["batch"]], order[settings["batch"]:]
                for p in params:
                    p.grad = None
                for r in batch:
                    (kl(fit[r], True) / len(batch)).backward()
                size = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                if not math.isfinite(size):
                    stopped = f"the gradient was not finite at step {done + i}"
                    i -= 1  # that step was not taken
                    break
                optimizer.step()
                if i % settings["check_every"] == 0 or i == steps:
                    check(done + i)
                    save(phase, i, done, order, generator, optimizer)
            done += i
            if stopped:
                break
    finally:
        set_mode(False)
        for h in hooks:
            h.remove()
    before, after = checks[0][1], best["kl"]
    record.update({
        "device": device, "steps": done, "best_step": best["step"], "checks": checks,
        "stopped": stopped, "kl_before": before, "kl_after": after,
        "fit_rows": len(fit), "choose_rows": len(choose), "layers": len(duals),
        "kl_rows": "the choose rows: they chose best_step, and kl_after and the min_gain gate "
                   "are measured on them",
        "norms": len(forms), "norms_left": skipped,
        "biases": sum(1 for d in duals.values() if d.shift is not None),
        "loss": "KL(float || int4) of the next-token distribution over the vocabulary, at "
                "each position its row marks (a text row: every token but the last)",
        "phases": settings["phases"], "batch": settings["batch"],
    })
    if not gained(before, after, settings["min_gain"]):
        raise NotTuned(f"tuning moved the KL to the float model on the {len(choose)} held-back "
                       f"rows that chose the step from {before:.5f} to {after:.5f}, less than "
                       f"{settings['min_gain']:.0%} nearer")
    with torch.no_grad():
        for p, v in zip(params, best["params"]):
            p.copy_(v.to(device))
        if target == "litert":
            scales = {n: (weights[n][0], core.stored_scale(d.stored().detach().cpu().numpy()))
                      for n, d in duals.items()}
        else:
            scales = {n: (weights[n][0], d.stored().detach().cpu().numpy().astype(np.float32),
                          weights[n][2]) for n, d in duals.items()}
        biases = {n: d.tuned_bias().detach().cpu().numpy() for n, d in duals.items()
                  if d.shift is not None}
        normed = {n: written_norm(model.get_submodule(n).weight.detach().float(),
                                  gains[n].detach(), form).cpu().numpy()
                  for n, form in forms.items()}
    record.update({"tuned": True, "seconds": round(time.time() - started, 1)})
    return scales, normed, biases, record


def off_gpu(torch, module, device):
    """An embedding table kept on the CPU, read from the GPU: its input there, its output here."""

    def before(mod, args):
        return tuple(a.to("cpu") if torch.is_tensor(a) else a for a in args)

    def after(mod, args, output):
        return output.to(device)

    module.register_forward_pre_hook(before)
    module.register_forward_hook(after)


def place(torch, model, owner, head_name, device):
    """The language model on the GPU, its embedding tables and everything beside it (encoders)
    left on the CPU. The output projection is a dual layer, placed by `dual_linear`."""
    lm = model.get_submodule(owner)
    for name, m in lm.named_modules():
        if isinstance(m, torch.nn.Embedding):
            off_gpu(torch, m, device)
            continue
        for key, p in list(m._parameters.items()):
            if p is not None:
                m._parameters[key] = torch.nn.Parameter(p.data.to(device), requires_grad=False)
        for key, b in list(m._buffers.items()):
            if b is not None:
                m._buffers[key] = b.to(device)
    # Buffers and parameters of the modules around the language model that the forward reads
    # (none hold weights GPTQ wrote): on the GPU too, except the encoders'.
    for name, m in model.named_modules():
        if core.within(name, owner) or tables_and_towers(name, ()):
            continue
        for key, b in list(m._buffers.items()):
            if b is not None:
                m._buffers[key] = b.to(device)


def split_rows(ids, settings):
    """(rows to fit on, rows to choose the step by), apart: of the rows with a token to predict,
    an eighth, at most `choose_rows`, held back. Fewer than the settings' least is NotTuned.
    A row is its token ids or, with a picture, `picture_rows`' (`row_length`)."""
    ids = [i for i in ids if row_length(i) > 1]
    n_choose = min(settings["choose_rows"], len(ids) // 8)
    choose, fit = ids[:n_choose], ids[n_choose:]
    if len(fit) < settings["min_fit_rows"] or len(choose) < settings["min_choose_rows"]:
        raise NotTuned(f"{len(fit)} rows to tune on and {len(choose)} to hold out, fewer than "
                       f"{settings['min_fit_rows']} and {settings['min_choose_rows']}")
    return fit, choose


def rows_for(torch, tok, data, rendering, settings):
    """The rows to fit and choose on: drawn at random from `data` (another draw than GPTQ's, so a
    row held back here may be one GPTQ calibrated on), rendered as training rendered them
    (`calibration_ids`), the KL taken at every token of each but the last."""
    rows = rows_of(data)
    random.Random(settings["seed"]).shuffle(rows)
    if rendering.get("runtime_rendered") is None:
        rendering["runtime_rendered"] = bool(getattr(tok, "chat_template", None))
    wanted = settings["fit_rows"] + settings["choose_rows"]
    ids, _ = calibration_ids(tok, rows[:wanted], rendering, settings["max_tokens"])
    fit, choose = split_rows(ids, settings)
    parts = {"fit": [tuned_row(torch, i) for i in fit],
             "choose": [tuned_row(torch, i) for i in choose]}
    return lambda part: parts[part]


def tuned_row(torch, row, first=0):
    "One row as `tune_int4` takes it: the model's inputs, as GPTQ's are made (`model_inputs`), "
    "and the positions the KL is taken at, from `first` to the last but one (the last token "
    "predicts nothing in the row)."
    inputs, _ = model_inputs(torch, [row], 0)
    positions = torch.zeros((1, row_length(row)), dtype=torch.bool)
    positions[0, first:-1] = True
    return inputs | {"positions": positions}


def media_row(torch, model, row, media_id):
    """`tuned_row` for a row with a picture or a clip, with what the KL needs to embed its text
    positions again by the table each model reads (`tune_int4`'s `logits`): the row's ids and
    the mask of its tokens that are not the media's. Made while the table is the float one, and
    refused unless that table gives exactly the embeddings the language model was handed there:
    another formula (a scale, another table) would make the student's text another model's."""
    first = max(i for i, t in enumerate(row["ids"]) if t == media_id)
    out = tuned_row(torch, row, first)
    ids = torch.tensor([row["ids"]], dtype=torch.long)
    mask = ids != media_id
    with torch.no_grad():
        text = model.get_input_embeddings()(ids)
    given = out["inputs_embeds"][:, : ids.shape[1]]
    # The table's output is where the model computes (`off_gpu`); the row stays where it was made.
    text = text.to(given.device)
    if not torch.allclose(text[mask].to(given.dtype), given[mask], rtol=1e-4, atol=1e-6):
        raise NotTuned("the text embeddings of a row with media are not the token table's own "
                       "(get_input_embeddings), so the student could not read the file's table "
                       "at those positions")
    return out | {"text_ids": ids, "text_mask": mask}


def audio_rows_for(torch, model, owner, tok, processor, spec, settings):
    """`picture_rows_for` for rows with an audio clip (`audio_examples`): the clip spliced in by
    the model's own audio tower and projector, the KL taken from the clip's last soft token on."""
    rows = rows_of(spec["data"])
    random.Random(settings["seed"]).shuffle(rows)
    wanted = settings["fit_rows"] + settings["choose_rows"]
    examples, _, _ = audio_examples(spec, tok, processor, rows[:wanted])
    embedded = picture_rows(model, torch, model.get_submodule(owner), examples)
    fit, choose = split_rows(embedded, settings)
    audio_id = tok.convert_tokens_to_ids(spec["audio"]["audio_token"])

    def as_row(row):
        return media_row(torch, model, row, audio_id)

    parts = {"fit": [as_row(r) for r in fit], "choose": [as_row(r) for r in choose]}
    return lambda part: parts[part]


def picture_rows_for(torch, model, owner, tok, processor, spec, settings):
    """`rows_for` for rows with a picture: drawn as it draws them, rendered as `tune` trained on
    them (`picture_examples`), each given to the language model as `inputs_embeds` with the
    picture spliced in by the model's own vision tower and projector (`picture_rows`, in float,
    once: neither is tuned, and the float model and the int4 one see the same picture). The KL
    is taken from the picture's last soft token on -- the text after the picture, the answer and
    its terminator -- as the picture's own positions predict nothing the runtime uses."""
    rows = rows_of(spec["data"])
    random.Random(settings["seed"]).shuffle(rows)
    wanted = settings["fit_rows"] + settings["choose_rows"]
    examples, _, _ = picture_examples(spec, tok, processor, rows[:wanted])
    embedded = picture_rows(model, torch, model.get_submodule(owner), examples)
    fit, choose = split_rows(embedded, settings)
    # Gemma 4's picture spec names no `image_token` (its processor's own `<|image|>`), as
    # `build_image_examples` reads it.
    image_id = tok.convert_tokens_to_ids(spec["images"].get("image_token", "<|image|>"))

    def as_row(row):
        return media_row(torch, model, row, image_id)

    parts = {"fit": [as_row(r) for r in fit], "choose": [as_row(r) for r in choose]}
    return lambda part: parts[part]


def norms_in(torch, model, owner):
    "The norms of the language model whose weight scales their output."
    return [n for n, m in model.named_modules()
            if core.within(n, owner) and "norm" in type(m).__name__.lower()
            and isinstance(getattr(m, "weight", None), torch.nn.Parameter)
            and m.weight.dim() == 1]


def tune_main(spec, result_path):
    import torch
    import transformers
    from safetensors.numpy import load_file, save_file
    from transformers import AutoTokenizer

    settings = dict(spec["settings"])
    gptq_report = json.loads(Path(spec["gptq_report"]).read_text(encoding="utf-8"))
    record = {"settings": {k: v for k, v in settings.items() if k != "device"}}

    def not_tuned(reason):
        finish(result_path, method="not_tuned", reason=reason, tuning=record | {"tuned": False})

    try:
        device, _ = tuning_device(torch, settings["device"],
                                  lambda: bytes_needed(spec["model"], settings))
    except NotTuned as exc:
        not_tuned(str(exc))
    settings["device_in_use"] = device
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(1.0)
    torch.manual_seed(settings["seed"])
    # A checkpoint `tune` trained on pictures is tuned on its rows with the picture, by its own
    # processor and its family's class (`int4_gptq.picture_fields`, `loader_fields`), as GPTQ was.
    pictures = has_pictures(spec, rows_of(spec["data"]))
    if spec.get("images") and not pictures:
        # The parent never gives such rows (`int4_gptq.picture_rows_problem`); tuned on text,
        # the scales would be fitted to rows the checkpoint was not trained on.
        finish(result_path, method="unfinished",
               reason="the checkpoint was trained on pictures, and the rows to tune on carry none",
               tuning=record)
    clips = has_clips(spec, rows_of(spec["data"]))
    if spec.get("audio") and not clips:
        finish(result_path, method="unfinished",
               reason="the checkpoint was trained on audio clips, and the rows to tune on carry "
                      "none",
               tuning=record)
    if clips:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(spec["model"])
    else:
        processor = picture_processor(spec) if pictures else None
    tok = processor.tokenizer if processor is not None else (
        AutoTokenizer.from_pretrained(spec["model"])
    )
    loader = getattr(transformers, spec.get("auto_model") or "AutoModelForCausalLM")
    model = loader.from_pretrained(spec["model"], dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    owner = gptq_report["language_model"]
    head_name = (gptq_report.get("head") or {}).get("name")
    keys = gptq_report["grid_keys"]
    if gptq_report.get("grid_keys_unplaced"):
        left = gptq_report["grid_keys_unplaced"]
        finish(result_path, method="unfinished",
               reason=f"{len(left)} weights GPTQ wrote hold equal values under keys their names "
                      f"do not tell apart (first: {left[0]}), and their tuned scales would differ",
               tuning=record)
    from safetensors import safe_open

    # Which file holds each key, and each GPTQ weight read one at a time: the whole checkpoint is
    # read only to write the tuned one, once the model is gone (a GPU machine's memory holds the
    # float model on the CPU while it loads).
    on_file = {}
    for path in sorted(Path(spec["gptq_checkpoint"]).glob("*.safetensors")):
        with safe_open(str(path), framework="numpy") as f:
            for key in f.keys():
                on_file[key] = path.name

    def tensor(key):
        with safe_open(str(Path(spec["gptq_checkpoint"]) / on_file[key]), framework="numpy") as f:
            return f.get_tensor(key)

    def slice_shape(key):
        with safe_open(str(Path(spec["gptq_checkpoint"]) / on_file[key]), framework="numpy") as f:
            return f.get_slice(key).get_shape()

    target = spec.get("target", "litert")
    weights = {}
    for name, key in keys.items():
        if target == "onnx":
            weights[name] = tuple(tensor(f"{key}.{part}") for part in ("codes", "scales", "zeros"))
            continue
        value = tensor(key)
        q, s = core.readback(value)
        if not np.array_equal(core.dequantize(q, s), value):
            finish(result_path, method="unfinished",
                   reason=f"{key} in GPTQ's checkpoint is not on the grid", tuning=record)
        weights[name] = (q, s)
    if (gptq_report.get("head") or {}).get("shared_table"):
        not_tuned("the output projection shares the embedding table (--no-externalize-embedder), "
                  "whose lookup the tuned scales would change too")
    norms = norms_in(torch, model, owner)
    # A norm the exporter keeps as the float model's (`dense`: mobius computes Gemma 4's
    # per-layer projection and its norm in the embedding graph, from the float values) is not
    # tuned: the file would not hold the tuned value.
    endings = gptq_report.get("dense_endings") or ()
    record["norms_untuned"] = [n for n in norms if any(n == d or n.endswith("." + d)
                                                      for d in endings)]
    norms = [n for n in norms if n not in record["norms_untuned"]]
    norms_before = {n: model.get_submodule(n).weight.detach().float().numpy().copy()
                    for n in norms}
    biases_before = {n: model.get_submodule(n).bias.detach().float().numpy().copy()
                     for n in weights if model.get_submodule(n).bias is not None}
    try:
        if pictures:
            # Before the language model goes to the GPU: the vision tower stays on the CPU.
            rows = picture_rows_for(torch, model, owner, tok, processor, spec, settings)
            record["rows"] = "with their pictures, the KL from the picture's last soft token on"
        elif clips:
            rows = audio_rows_for(torch, model, owner, tok, processor, spec, settings)
            record["rows"] = "with their audio clips, the KL from the clip's last soft token on"
        place(torch, model, owner, head_name, device)
        head = model.get_output_embeddings()
        table = model.get_input_embeddings()
        # What the student reads otherwise than the float teacher, swapped in by `set_mode`
        # (`SWAPS`): the teacher keeps the checkpoint's own table and projection.
        SWAPS.clear()
        head_int8 = (gptq_report.get("head") or {}).get("method") == HEAD_INT8_METHOD
        tied_table = bool((gptq_report.get("head") or {}).get("tied")) and table is not None
        head8 = spec.get("head8")
        student_table = None
        if target != "onnx" and table is not None:
            # LiteRT: the file's embedding lookup is int8 per channel (`int4-tuned` is
            # `dynamic_wi4b32_emb8_afp32`), rounded as the quantizer rounds it (`int8_rows`).
            student_table = int8_rows(torch, table.weight)
            record["student_table"] = "int8 per channel, as the file stores it"
        head_values = None
        if head is not None and head_name not in weights:
            if target == "onnx":
                # ONNX: the exporter's 8-bit projection, computed in the build environment by
                # onnxruntime's own quantizer (`int4_onnx.head8`) and read back here; the write
                # step holds the CPU folder to the same codes, scales and zero points.
                if not head8:
                    raise NotTuned("the exporter's 8-bit output projection was not given")
                values = torch.from_numpy(np.load(spec["head8_values"]))
                if tuple(values.shape) != tuple(head.weight.shape):
                    raise NotTuned(f"the exporter's 8-bit output projection is {list(values.shape)}"
                                   f", where the model's is {list(head.weight.shape)}")
                head_values = values.to(head.weight.dtype)
                record["student_head"] = {"stored": head8["stored"], "digest": head8["digest"]}
                if tied_table and head8.get("table_reads_head"):
                    student_table = head_values.clone()
                    record["student_table"] = "the output projection's 8 bits, which it reads"
                elif (head8.get("table") == "8 bits in blocks of 32, symmetric"
                      and table is not None):
                    # A table of its own graph's (mobius: `int4_onnx.TABLE_8BIT_BLOCKS`).
                    student_table = blocks_8bit_rows(torch, table.weight)
                    record["student_table"] = ("8 bits in blocks of 32, symmetric, as the "
                                               "embedding graph stores it")
            elif head_int8:
                # LiteRT: an output projection GPTQ left in float for the quantizer
                # (`int4_gptq.HEAD_INT8_METHOD`), int8 per channel as the file stores it.
                head_values = int8_rows(torch, head.weight)
                record["student_head"] = "int8 per channel, as the file stores it"
        if student_table is not None:
            SWAPS.append((table, "weight", table.weight,
                          torch.nn.Parameter(student_table, requires_grad=False)))
        # What the student computes in float that the file stores otherwise: on ONNX a table
        # the projection's 8 bits are not, the per-layer table mobius' embedding graph stores at
        # 8 bits (Gemma 4, Bolt: `onnx_mobius.gather_8bit`), and what GPTQ left off the grid as
        # the exporter keeps it (`dense`). The KL leaves their rounding out.
        record["student_in_float"] = sorted(
            {n for n, m in model.named_modules()
             if n and target == "onnx" and m is table and student_table is None}
            | (set(per_layer_tables(model)) if target == "onnx" and head8 and head8.get("table")
               else set())
            | set(gptq_report.get("dense") or ())
        )
        if head is not None and head_name not in weights:
            # The output projection is not tuned: its own copies on the GPU, the teacher's float
            # and the student's as stored, apart from the table it may share, on the CPU.
            float_head = torch.nn.Parameter(head.weight.detach().to(device), requires_grad=False)
            head.weight = float_head
            if head_values is not None:
                SWAPS.append((head, "weight", float_head,
                              torch.nn.Parameter(head_values.to(device), requires_grad=False)))
                # The file computes the stored projection on an int8 input as it does every
                # other linear (LiteRT: compute_precision INTEGER, `int8_input`; ONNX: the
                # 8-bit MatMulNBits at accuracy_level 4, `int8_blocks`); the student does too.
                head.register_forward_pre_hook(head_input_hook(torch, target))
                record["student_head_input"] = "int8, as the file computes it"
            if head.bias is not None:
                head.bias = torch.nn.Parameter(head.bias.detach().to(device), requires_grad=False)
        set_mode(False)
        if target != "onnx":
            # Every norm the tuning will train and every bias must have a key of its own in
            # GPTQ's checkpoint before the GPU time is spent, not after (`key_of_each` again
            # once the tuning is done, on what it trained).
            trained = [n for n in norms
                       if norm_form(torch, model.get_submodule(n), device) is not None]
            before = {**{n: norms_before[n] for n in trained}, **biases_before}
            one_dim = {k: tensor(k) for k in on_file if len(slice_shape(k)) == 1}
            saved_1d = [(k, digest(v)) for k, v in one_dim.items() if v.dtype.kind == "f"]
            _, left = core.key_of_each({n: digest(v) for n, v in before.items()}, saved_1d)
            if left:
                finish(result_path, method="unfinished",
                       reason=f"{len(left)} norms or biases the tuning would train have no key "
                              f"of their own in GPTQ's checkpoint (first: {left[0]})",
                       tuning=record)
        if not (pictures or clips):
            rows = rows_for(torch, tok, spec["data"], dict(spec["rendering"] or {}), settings)
        # The state an earlier attempt saved at its last check, and where this one saves its
        # own (`int4_resume`): the host names the file only where GPTQ's result is the same.
        resume = ({"path": spec["resume_state"], "key": spec["resume_key"]}
                  if spec.get("resume_state") else None)
        scales, normed, biases, record = tune_int4(
            torch, np, core, model, rows, weights, norms, settings,
            target, record, resume=resume)
    except NotTuned as exc:
        not_tuned(str(exc))
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            finish(result_path, method="unfinished",
                   reason=f"the GPU ran out of memory while tuning: {exc}"[:600], tuning=record)
        raise
    model = None
    if device == "cuda":
        torch.cuda.empty_cache()

    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    if target == "onnx":
        # What the ONNX writer (`int4_onnx`) puts into the builder's graph: each weight's codes,
        # tuned scales and zero points, and each tuned norm and bias with the float model's
        # value beside it, by which the writer finds it in the graph.
        tensors = {}
        for name, (q, s, z) in scales.items():
            tensors[f"weight:{name}.codes"] = np.ascontiguousarray(q, dtype=np.uint8)
            tensors[f"weight:{name}.scales"] = np.ascontiguousarray(s, dtype=np.float32)
            tensors[f"weight:{name}.zeros"] = np.ascontiguousarray(z, dtype=np.uint8)
        both = (("norm", normed, norms_before), ("bias", biases, biases_before))
        for kind, tuned, before in both:
            for name, value in tuned.items():
                tensors[f"{kind}:{name}"] = np.ascontiguousarray(value, dtype=np.float32)
                tensors[f"{kind}_before:{name}"] = np.ascontiguousarray(before[name], np.float32)
        save_file(tensors, str(out / "tuned.safetensors"))
        record["repaired_blocks_after_tuning"] = 0
        finish(result_path, method="tuned", tuning=record)

    # The tuned values written over GPTQ's checkpoint: the same keys, the same files.
    files = {path.name: load_file(str(path))
             for path in sorted(Path(spec["gptq_checkpoint"]).glob("*.safetensors"))}
    saved = [(k, digest(v)) for f in files.values() for k, v in f.items()
             if v.ndim == 1 and v.dtype.kind == "f"]
    repaired = 0
    for name, (q, s) in scales.items():
        q, changed = core.make_recoverable(q, s, None)
        repaired += changed
        key = keys[name]
        files[on_file[key]][key] = core.dequantize(q, s).astype(files[on_file[key]][key].dtype)
    # Each tuned norm and bias found by the values GPTQ's checkpoint holds for it (the float
    # model's: GPTQ changes no norm and no bias), as GPTQ's own weights are (`key_of_each`).
    tuned_1d = {**normed, **biases}
    before_1d = {**norms_before, **biases_before}
    placed, unplaced = core.key_of_each({n: digest(before_1d[n]) for n in tuned_1d}, saved)
    if unplaced:
        finish(result_path, method="unfinished",
               reason=f"{len(unplaced)} tuned norms or biases have no key of their own in GPTQ's "
                      f"checkpoint (first: {unplaced[0]})", tuning=record)
    for name, key in placed.items():
        files[on_file[key]][key] = tuned_1d[name].astype(files[on_file[key]][key].dtype)
    for name, tensors in files.items():
        save_file(tensors, str(out / name), metadata={"format": "pt"})
    for item in Path(spec["gptq_checkpoint"]).iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, out / item.name)
    record["repaired_blocks_after_tuning"] = repaired
    finish(result_path, method="tuned", tuning=record)


if __name__ == "__main__":
    _spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    PROGRESS["path"] = _spec.get("progress_out")
    if _spec["mode"] == "probe":
        probe_main(_spec, sys.argv[2])
    tune_main(_spec, sys.argv[2])
'''
