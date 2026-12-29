"""`convert onnx` for a Whisper checkpoint: the folders onnxruntime-genai runs.

`litetune convert onnx --model T --output-dir C` lands here when `--model` is a Whisper
(`stt_dataset.is_stt_model`). Each folder is onnxruntime-genai 0.20.0's own Whisper build
(`python -m onnxruntime_genai.models.builder`, `builders/whisper.py`, in `envs.ONNX_EXPORT`):
`encoder.onnx`, a decoder with its key-value cache, `genai_config.json` of type `whisper`, the
audio front end's `audio_processor_config.json` and the tokenizer. An app hands the folder to
`og.Model`, gives the processor the clip and the prompt `stt_dataset.PROMPT_TOKENS`, and decodes
with the app's policy (`stt_dataset`).

**One folder per provider and precision**, `C/<provider>-<precision>/`, as `onnx_convert` builds
LLM folders: the builder's `-e` changes the graph. `PROVIDERS` are the builder's CPU, CUDA and
WebGPU targets; `PRECISIONS` its `-p` (int4 is the builder's block-32 int4 with
`algo_config=k_quant_last`, as `onnx_convert.RECIPE_OPTIONS`).

**The probe.** Every CPU folder is loaded in onnxruntime-genai and decodes one clip -- a training
clip of the split `tune` recorded, or one second of silence -- from the mel transformers' feature
extractor gives, with the app's policy; the fp32 folder must give the float checkpoint's tokens
(`PROBE_CHECK`). A folder for another provider is not run here: `verify` runs it where that
provider is.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from litetune import envs, jsonfile, onnx_convert, stt_dataset
from litetune._version import __version__
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.owned import InstallError, NotOurs, OwnedFolder, RecordRefused
from litetune.stt_dataset import SttError
from litetune.stt_litert import _filled, environment_check, tune_record
from litetune.tune import _tail

logger = logging.getLogger(__name__)

SCHEMA: Final = "litetune.convert-stt-onnx/1"
FORMAT: Final = "onnx"
OWNER_MARKER: Final = ".litetune-convert-stt-onnx-run"
BUILDER_MODULE: Final = "onnxruntime_genai.models.builder"
SCRIPT_NAME: Final = "stt_onnx_script.py"
SPEC_NAME: Final = "stt_onnx_spec.json"
RESULT_NAME: Final = "stt_onnx_result.json"
LOG_NAME: Final = "export.log"
DEFAULT_TIMEOUT_S: Final = 4 * 3600
PROVIDERS: Final = ("cpu", "cuda", "webgpu")
PRECISIONS: Final = ("fp32", "fp16", "int8", "int4")
BUILDER_OPTIONS: Final[Mapping[str, tuple[str, ...]]] = {
    "int4": ("--extra_options", "algo_config=k_quant_last"),
}
# Tokens the probe decodes at most.
PROBE_TOKENS: Final = 24

REQUEST_CHECK: Final = "stt onnx request"
BUILD_CHECK: Final = "stt onnx build {variant}"
PROBE_CHECK: Final = "stt onnx probe {variant}"
FOLDER_CHECK: Final = "stt onnx folders"
ACCUMULATION_CHECK: Final = "stt onnx webgpu accumulation {variant}"


class SttOnnxError(SttError):
    """A speech `convert onnx` request that cannot run, with the reason."""


def _export_env() -> envs.StageEnv:
    return envs.ONNX_EXPORT


def variant_name(provider: str, precision: str) -> str:
    return f"{provider}-{precision}"


@dataclass(frozen=True)
class SttOnnxRequest:
    model: str
    output_dir: Path
    recipes: tuple[str, ...] = ()
    providers: tuple[str, ...] = ()
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    env: envs.StageEnv = field(default_factory=_export_env)

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        unknown = [r for r in self.recipes if r not in PRECISIONS]
        if unknown:
            raise SttOnnxError(
                f"--recipe {', '.join(unknown)}: a Whisper is built at {', '.join(PRECISIONS)}"
            )
        if len(set(self.recipes)) != len(self.recipes):
            raise SttOnnxError(f"--recipe names a precision twice: {', '.join(self.recipes)}")
        if self.timeout_s < 1:
            raise SttOnnxError(f"--timeout-s must be at least 1, got {self.timeout_s}")
        if not stt_dataset.is_stt_model(self.model):
            raise SttOnnxError(f"--model {self.model} is not a Whisper checkpoint litetune takes")

    @property
    def variants(self) -> list[tuple[str, str]]:
        return [(p, r) for p in self.providers or PROVIDERS for r in self.recipes or PRECISIONS]


@dataclass
class SttOnnxResult:
    request: SttOnnxRequest
    checks: CheckSet
    checkpoint: str | None = None
    checkpoint_sha256: dict[str, str] | None = None
    language: str | None = None
    folders: dict[str, dict[str, Any]] = field(default_factory=dict)
    script: dict[str, Any] = field(default_factory=dict)
    seconds: float | None = None
    limitations: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "litetune_version": __version__,
            "direction": stt_dataset.DIRECTION,
            "format": FORMAT,
            "outcome": self.outcome.value,
            "model": self.request.model,
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256,
            "language": self.language,
            "folders": self.folders,
            "probe": self.script.get("probe"),
            "versions": self.script.get("versions"),
            "seconds": round(self.seconds, 1) if self.seconds is not None else None,
            "checks": self.checks.as_dict()["checks"],
            "limitations": self.limitations,
        }


def summarise(result: SttOnnxResult) -> list[str]:
    lines = [f"outcome: {result.outcome.value}"]
    for name, entry in result.folders.items():
        lines.append(f"  {name}: {entry['path']} ({entry['bytes'] / 1e6:.1f} MB)")
    for check in result.checks.checks:
        if check.outcome != Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name}: {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    return lines


_ONNX_SOURCE: Final = (
    r"""
import json, os, subprocess, sys, time
from pathlib import Path

WINDOW = @WINDOW@
SAMPLE_RATE = @SAMPLE_RATE@
MAX_TOKENS = @MAX_TOKENS@
PROMPT_TOKENS = @PROMPT_TOKENS@
END_TOKEN = @END_TOKEN@
PROBE_TOKENS = @PROBE_TOKENS@
BUILDER = @BUILDER@
"""
    + stt_dataset.CLIP_SOURCE
    + stt_dataset.GENERATOR_SOURCE
    + r"""

def write(path, record):
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1)
    os.replace(path + ".tmp", path)


def policy_step(np, logits, first, end, space):
    v = np.array(logits, dtype=np.float32).reshape(-1)
    v[end + 1:] = -np.inf
    if first:
        v[space] = -np.inf
        v[end] = -np.inf
    return int(np.argmax(v))


def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    result_path = spec["result_out"]
    out = {"stage": "model", "builds": {}}
    import numpy as np
    import torch
    import transformers
    import onnxruntime_genai as og
    out["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                       "onnxruntime_genai": og.__version__}
    write(result_path, out)
    model_dir = spec["model"]
    if spec.get("revision") is not None or not os.path.isdir(model_dir):
        saved = spec["save_checkpoint"]
        kw = {"revision": spec["revision"]} if spec.get("revision") else {}
        whisper = transformers.WhisperForConditionalGeneration
        whisper.from_pretrained(model_dir, **kw).save_pretrained(saved)
        transformers.WhisperProcessor.from_pretrained(model_dir, **kw).save_pretrained(saved)
        model_dir = saved
    out["checkpoint_dir"] = model_dir

    out["stage"] = "build"
    write(result_path, out)
    for entry in spec["variants"]:
        started = time.time()
        argv = [sys.executable, "-m", BUILDER, "-i", model_dir, "-o", entry["path"],
                "-p", entry["precision"], "-e", entry["provider"], "-c", spec["cache"],
                *entry["options"]]
        proc = subprocess.run(argv, capture_output=True, text=True, errors="replace")
        out["builds"][entry["name"]] = {
            "returncode": proc.returncode,
            "seconds": time.time() - started,
            "tail": (proc.stdout + proc.stderr)[-2000:],
        }
        write(result_path, out)

    out["stage"] = "probe"
    write(result_path, out)
    processor = transformers.WhisperProcessor.from_pretrained(model_dir)
    tok = processor.tokenizer
    model = transformers.WhisperForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32).eval()
    end = tok.convert_tokens_to_ids(END_TOKEN)
    space = tok.convert_tokens_to_ids("Ġ")
    window = np.zeros(WINDOW, np.float32)
    clip = spec.get("probe_clip")
    if clip:
        samples = clip_samples(clip["audio"], clip["sha256"])
        window[: len(samples)] = samples
    mel = processor.feature_extractor(window, sampling_rate=SAMPLE_RATE,
                                      return_tensors="np").input_features.astype(np.float32)
    prompt = [tok.convert_tokens_to_ids(t.replace("{language}", spec["language"]))
              for t in PROMPT_TOKENS]
    ids = list(prompt)
    with torch.no_grad():
        hidden = model.model.encoder(torch.from_numpy(mel)).last_hidden_state
        while len(ids) < min(MAX_TOKENS, len(prompt) + PROBE_TOKENS):
            logits = model(encoder_outputs=(hidden,),
                           decoder_input_ids=torch.tensor([ids])).logits[0, -1].numpy()
            t = policy_step(np, logits, len(ids) == len(prompt), end, space)
            ids.append(t)
            if t == end:
                break
    reference = ids[len(prompt):]
    probe = {"reference": reference, "clip": clip.get("id") if clip else None, "folders": {}}
    for entry in spec["variants"]:
        if entry["provider"] != "cpu" or out["builds"][entry["name"]]["returncode"] != 0:
            continue
        try:
            config = og.Config(entry["path"])
            config.clear_providers()
            gm = og.Model(config)
            gen = start_generator(og, np, gm, mel, prompt, MAX_TOKENS, [])
            got = []
            while len(got) < len(reference) and len(prompt) + len(got) < MAX_TOKENS:
                t = policy_step(np, gen.get_logits(), not got, end, space)
                got.append(t)
                if t == end:
                    break
                gen.append_tokens(np.array([[t]], np.int32))
            probe["folders"][entry["name"]] = {"tokens": got, "same": got == reference}
        except Exception as exc:
            probe["folders"][entry["name"]] = {"error": "%s: %s" % (type(exc).__name__, exc)}
        out["probe"] = probe
        write(result_path, out)
    out["probe"] = probe
    out["stage"] = "done"
    write(result_path, out)


main()
"""
)
_ONNX_SCRIPT: Final = _filled(
    _ONNX_SOURCE,
    {
        "@WINDOW@": stt_dataset.WINDOW_SAMPLES,
        "@SAMPLE_RATE@": stt_dataset.SAMPLE_RATE,
        "@MAX_TOKENS@": stt_dataset.MAX_TOKENS,
        "@PROMPT_TOKENS@": stt_dataset.PROMPT_TOKENS,
        "@END_TOKEN@": stt_dataset.END_TOKEN,
        "@PROBE_TOKENS@": PROBE_TOKENS,
        "@BUILDER@": BUILDER_MODULE,
    },
)


def _add(result: SttOnnxResult, events: EventStream, check: Check) -> Check:
    result.checks.add(check)
    events.check(check)
    return check


def claim_output_dir(output_dir: Path) -> OwnedFolder:
    folders = tuple(variant_name(p, r) for p in PROVIDERS for r in PRECISIONS)
    folder = OwnedFolder.claim(
        output_dir, OWNER_MARKER, files=(stt_dataset.CONVERT_RECORD_NAME, LOG_NAME), folders=folders
    )
    folder.refuse_foreign([stt_dataset.CONVERT_RECORD_NAME, LOG_NAME, *folder.previous])
    return folder


def run_stt_onnx(request: SttOnnxRequest, events: EventStream | None = None) -> SttOnnxResult:
    events = events or EventStream(echo_json=False)
    result = SttOnnxResult(request=request, checks=CheckSet(name=f"convert-onnx:{request.model}"))
    try:
        folder = claim_output_dir(request.output_dir)
    except (RecordRefused, NotOurs, OSError) as exc:
        raise SttOnnxError(f"--output-dir: {exc}") from exc
    events.stage_started("convert-onnx", model=request.model, direction=stt_dataset.DIRECTION)
    try:
        _run(request, events, result, folder)
    finally:
        try:
            staging = folder.stage()
            (staging / stt_dataset.CONVERT_RECORD_NAME).write_text(
                json.dumps(jsonfile.finite(result.as_dict()), indent=2), encoding="utf-8"
            )
            folder.install([stt_dataset.CONVERT_RECORD_NAME])
            folder.record_files(folder.actual())
        except (OSError, RecordRefused, NotOurs, InstallError):
            logger.exception("could not write the convert record in %s", folder.root)
        try:
            folder.discard_staging()
        except OSError:
            logger.exception("could not remove the staging folder in %s", folder.root)
    events.stage_finished(result.outcome.value, direction=stt_dataset.DIRECTION)
    return result


def _run(
    request: SttOnnxRequest, events: EventStream, result: SttOnnxResult, folder: OwnedFolder
) -> None:
    record = tune_record(request.model)
    path = Path(request.model)
    checkpoint = str(stt_dataset.checkpoint_dir(path)) if path.is_dir() else request.model
    revision = None if path.is_dir() else stt_dataset.MODELS.get(request.model)
    result.checkpoint = checkpoint
    result.checkpoint_sha256 = stt_dataset.checkpoint_digests(path) if path.is_dir() else None
    result.language = (record or {}).get("language") or stt_dataset.DEFAULT_LANGUAGE
    if not (record or {}).get("language"):
        result.limitations.append(
            f"{request.model} records no language from tune: the folders are built for "
            f"{result.language!r}, litetune's default"
        )
    probe_clip: dict[str, Any] | None = None
    recorded = ((record or {}).get("split") or {}).get("path")
    if isinstance(recorded, str):
        try:
            first = stt_dataset.read_split(recorded).train[0]
            probe_clip = {"id": first.id, "audio": str(first.audio), "sha256": first.sha256}
        except (OSError, SttError, IndexError):
            result.limitations.append(
                f"the split {recorded} could not be read; the probe decodes silence"
            )
    else:
        result.limitations.append(
            "no split recorded by tune: the probe decodes one second of silence"
        )

    env_check = _add(result, events, environment_check(request.env, request.auto_provision, events))
    if env_check.outcome != Outcome.PASSED:
        return
    staging = folder.stage()
    variants: list[dict[str, Any]] = [
        {
            "name": variant_name(p, r),
            "provider": p,
            "precision": r,
            "options": list(BUILDER_OPTIONS.get(r, ())),
            "path": str(staging / variant_name(p, r)),
        }
        for p, r in request.variants
    ]
    spec = {
        "model": checkpoint,
        "revision": revision,
        "language": result.language,
        "variants": variants,
        "probe_clip": probe_clip,
        "cache": str(staging / "_cache"),
        "save_checkpoint": str(staging / "_checkpoint"),
        "result_out": str(staging / RESULT_NAME),
    }
    (staging / SCRIPT_NAME).write_text(_ONNX_SCRIPT, encoding="utf-8")
    (staging / SPEC_NAME).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    events.note(f"building {len(variants)} onnxruntime-genai folders of {checkpoint}")
    started = time.perf_counter()
    try:
        proc = request.env.run(
            ["python", str(staging / SCRIPT_NAME), str(staging / SPEC_NAME)],
            timeout=request.timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        (staging / LOG_NAME).write_text(_drained(exc), encoding="utf-8")
        _add(
            result,
            events,
            Check.unchecked(
                FOLDER_CHECK,
                f"no result after {request.timeout_s}s (timeout); no folder was kept, the "
                f"builder's output is in {LOG_NAME}",
            ),
        )
        _keep(folder, [LOG_NAME])
        return
    except OSError as exc:
        _add(result, events, Check.unchecked(FOLDER_CHECK, f"the build could not start: {exc}"))
        return
    result.seconds = time.perf_counter() - started
    (staging / LOG_NAME).write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    try:
        loaded = json.loads((staging / RESULT_NAME).read_text(encoding="utf-8"))
        result.script = loaded if isinstance(loaded, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        result.script = {}
    reading = read_returncode(proc.returncode)
    if not reading.conclusive or proc.returncode != 0 or result.script.get("stage") != "done":
        _add(
            result,
            events,
            Check.unchecked(
                FOLDER_CHECK,
                f"the build script ended at its {result.script.get('stage')!r} stage "
                f"({reading.describe('the model')}): {_tail(proc.stderr or '') or 'no stderr'}",
            ),
        )
        _keep(folder, [LOG_NAME])
        return

    builds = result.script.get("builds") or {}
    probe = (result.script.get("probe") or {}).get("folders") or {}
    keep: list[str] = []
    for entry in variants:
        name = entry["name"]
        built = builds.get(name) or {}
        if built.get("returncode") != 0:
            _add(
                result,
                events,
                Check.failed(
                    BUILD_CHECK.format(variant=name),
                    f"the builder exited {built.get('returncode')}: "
                    f"{_tail(built.get('tail') or '')}",
                ),
            )
            continue
        _add(
            result,
            events,
            Check.passed(
                BUILD_CHECK.format(variant=name), f"built in {built.get('seconds', 0):.0f} s"
            ),
        )
        if entry["provider"] == "cpu":
            found = probe.get(name) or {}
            check_name = PROBE_CHECK.format(variant=name)
            if not found:
                _add(
                    result, events, Check.unchecked(check_name, "the probe reports nothing for it")
                )
                continue
            if "error" in found:
                _add(result, events, Check.failed(check_name, f"did not run: {found['error']}"))
                continue
            same = bool(found.get("same"))
            if entry["precision"] == "fp32" and not same:
                _add(
                    result,
                    events,
                    Check.failed(
                        check_name,
                        f"decoded {found.get('tokens')} where the float checkpoint decodes "
                        f"{(result.script.get('probe') or {}).get('reference')}",
                    ),
                )
                continue
            _add(
                result,
                events,
                Check.passed(
                    check_name,
                    f"loaded and decoded {len(found.get('tokens') or [])} tokens, "
                    + ("the float checkpoint's" if same else "not all the float checkpoint's"),
                    observed=found,
                ),
            )
        if onnx_convert.accumulates_in_float32(entry["provider"], entry["precision"]):
            _accumulation(result, events, staging, name)
        base = staging / name
        keep += [f"{name}/{p.name}" for p in sorted(base.iterdir()) if p.is_file()]
    if result.checks.outcome != Outcome.PASSED:
        _keep(folder, [LOG_NAME])
        return
    stale = [k for k in folder.previous if "/" in k and k not in keep]
    try:
        folder.remove_owned(stale)
        folder.install([*keep, LOG_NAME])
        folder.record_files(folder.actual())
    except (OSError, RecordRefused, NotOurs, InstallError) as exc:
        _add(result, events, Check.unchecked(FOLDER_CHECK, f"could not move the folders in: {exc}"))
        return
    for entry in variants:
        target = request.output_dir / entry["name"]
        size = sum(p.stat().st_size for p in target.iterdir() if p.is_file())
        result.folders[entry["name"]] = {"path": str(target), "bytes": size}
        events.artifact(str(target), name=entry["name"])
    not_probed = [e["name"] for e in variants if e["provider"] != "cpu"]
    if not_probed:
        result.limitations.append(
            f"{', '.join(not_probed)} were built and not run here; verify runs them where their "
            "provider is"
        )
    _add(
        result,
        events,
        Check.passed(FOLDER_CHECK, f"{len(variants)} folders in {request.output_dir}"),
    )


def _accumulation(result: SttOnnxResult, events: EventStream, staging: Path, name: str) -> None:
    """A webgpu folder's MatMuls add up in float32 (`onnx_convert.add_webgpu_fp32_accumulation`)."""
    check = ACCUMULATION_CHECK.format(variant=name)
    try:
        written = onnx_convert.add_webgpu_fp32_accumulation(staging / name / "genai_config.json")
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        _add(result, events, Check.failed(check, f"genai_config.json could not be edited: {exc}"))
        return
    _add(result, events, Check.passed(check, onnx_convert.accumulation_detail(written)))


def _drained(exc: subprocess.TimeoutExpired) -> str:
    """What a timed-out script wrote before it was stopped (`envs` drains it into `exc`)."""
    parts = []
    for out in (exc.output, exc.stderr):
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        parts.append(out or "")
    return "".join(parts)


def _keep(folder: OwnedFolder, names: list[str]) -> None:
    try:
        folder.install(names)
    except (OSError, RecordRefused, NotOurs, InstallError):
        logger.exception("could not keep %s", names)
