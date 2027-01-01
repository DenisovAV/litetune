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
WebGPU targets; `PRECISIONS` its `-p` (int4 is built at the builder's block-32 int4 with
`algo_config=k_quant`, which puts every `MatMul` at 4 bits, the output projection included;
`k_quant_last`, `onnx_convert.RECIPE_OPTIONS`' int4, puts that one at 8 bits,
`quantization/quant_config.py:352`).

**After the build** (`stt_onnx_graph`): every decoder is made to hold the token table once
(`share_table`, `TABLE_CHECK`). An int4 folder holds every linear weight of its encoder and
decoder at int4 in blocks of 32, and the output projection, which is the embedding table, at int8
with one scale per row, the lookup reading the same bytes; its convolutions, position tables,
norms and biases float (`WEIGHTS_CHECK`). With calibration clips from the split `tune` recorded,
those are the weights `stt_litert`'s QAT and int4 tuning make (`TUNE_SOURCE`'s `tuned_grids`, run
once for all providers) over the builder's own int4 build (`write_int4`, `INT4_CHECK`); without
them, the builder's 4-bit `MatMulNBits`, the encoder's attention weights rounded to nearest on
int4 (`nearest_int4`) and the table rounded to nearest on the per-row int8 grid for the output
projection (`nearest_head`).

**The probe.** Every CPU folder is loaded in onnxruntime-genai and decodes one clip -- a training
clip of the split `tune` recorded, or one second of silence -- from the mel transformers' feature
extractor gives, with the app's policy; the fp32 folder must give the float checkpoint's tokens
(`PROBE_CHECK`). A folder for another provider is not run here: `verify` runs it where that
provider is.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from litetune import envs, int4_gptq, jsonfile, onnx_convert, stt_dataset
from litetune._version import __version__
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.owned import InstallError, NotOurs, OwnedFolder, RecordRefused
from litetune.stt_dataset import SttError
from litetune.stt_litert import (
    ATTENTION_NEG,
    REFUSED_EXIT,
    TUNE_SOURCE,
    _clip_spec,
    _filled,
    environment_check,
    int4_cache,
    refuse_untrained,
    training_placement,
    tune_record,
    tuning_clips,
    tuning_spec,
    with_detected_language,
)
from litetune.stt_onnx_graph import ATTENTION_TOLERANCE, GRAPH_FILLED, GRAPH_SOURCE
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
# The same training as `stt_litert.DEFAULT_TIMEOUT_S` allows for, then the builder.
DEFAULT_TIMEOUT_S: Final = 8 * 3600
PROVIDERS: Final = ("cpu", "cuda", "webgpu")
PRECISIONS: Final = ("fp32", "fp16", "int8", "int4")
BUILDER_OPTIONS: Final[Mapping[str, tuple[str, ...]]] = {
    "int4": ("--extra_options", "algo_config=k_quant"),
}
# Tokens the probe decodes at most.
PROBE_TOKENS: Final = 24

REQUEST_CHECK: Final = "stt onnx request"
BUILD_CHECK: Final = "stt onnx build {variant}"
PROBE_CHECK: Final = "stt onnx probe {variant}"
FOLDER_CHECK: Final = "stt onnx folders"
ACCUMULATION_CHECK: Final = "stt onnx webgpu accumulation {variant}"
TABLE_CHECK: Final = "stt onnx table {variant}"
INT4_CHECK: Final = "stt onnx int4 {variant}"
ATTENTION_CHECK: Final = "stt onnx encoder attention {variant}"
WEIGHTS_CHECK: Final = "stt onnx weights {variant}"
STORAGE_CHECK: Final = "stt onnx float16 storage {variant}"
# The largest difference a written int4 weight may read back with from its grid: none. The
# check computes a code times its scale, as written, in float64, where the product is exact
# (`read_back`).
READ_BACK_TOLERANCE: Final = 0.0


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
    # How verify decodes the held-out rows (`stt_dataset.decode_policy`).
    decode: str | None = None
    folders: dict[str, dict[str, Any]] = field(default_factory=dict)
    script: dict[str, Any] = field(default_factory=dict)
    seconds: float | None = None
    calibration: dict[str, Any] | None = None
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
            "decode": self.decode,
            "folders": self.folders,
            "probe": self.script.get("probe"),
            "graphs": self.script.get("graphs"),
            "int4": self.script.get("int4"),
            "calibration": self.calibration,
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

# gptq_core.py is staged beside the script; Python puts the script's folder on the path only
# without PYTHONSAFEPATH, so it is put there here, as the LiteRT export script does (a test that
# runs this source in its own namespace has no file).
if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parent))

NEG = @NEG@
WINDOW = @WINDOW@
SAMPLE_RATE = @SAMPLE_RATE@
MAX_TOKENS = @MAX_TOKENS@
PROMPT_TOKENS = @PROMPT_TOKENS@
END_TOKEN = @END_TOKEN@
PROBE_TOKENS = @PROBE_TOKENS@
REFUSED_EXIT = @REFUSED_EXIT@
BUILDER = @BUILDER@
"""
    + stt_dataset.CLIP_SOURCE
    + stt_dataset.GENERATOR_SOURCE
    + TUNE_SOURCE
    + _filled(GRAPH_SOURCE, GRAPH_FILLED)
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


def tune_for_onnx(torch, model_dir, spec, out, result_path):
    # stt_litert's int4 grids for this checkpoint (tuned_grids), with the tuned biases, the
    # checkpoint's unfolded weights (to check each node by) and the encoder's and the decoder's
    # layer counts.
    import transformers
    import gptq_core as core
    processor = transformers.WhisperProcessor.from_pretrained(model_dir)
    model = transformers.WhisperForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32).eval()
    enc, dec = wrappers(model)
    floats = {n: m.weight.detach().float().numpy().copy()
              for n, m in int4_modules(torch, enc, dec).items()}
    info = {}
    out["int4"] = info

    def progress(key, report):
        info[key] = report
        write(result_path, out)

    try:
        linears, int4, grids, found = tuned_grids(
            torch, core, enc, dec, processor, processor.tokenizer, spec["calibration"],
            spec["tuning"], spec["language"], progress, spec.get("int4_cache"),
            spec.get("training_device"), spec.get("training_refused"))
    except TrainingRefused as exc:
        out["training_refused"] = str(exc)
        write(result_path, out)
        sys.exit(REFUSED_EXIT)
    info.update(found)
    biases = {n: linears[n].bias.detach().float().numpy() for n in int4
              if linears[n].bias is not None}
    layers = {"encoder": model.config.encoder_layers, "decoder": model.config.decoder_layers}
    return grids, biases, {n: floats[n] for n in grids}, layers


def rewrite(np, entry, grids, biases, floats, layers):
    # One built folder made to hold one table (share_table); an int8 one its encoder's attention
    # at int8 (int8_attention); an int4 one every linear weight at int4 and the output projection
    # at int8 per row: the tuned grids (write_int4) or, with none, the attention weights rounded
    # to nearest (nearest_int4) and the projection from the table (nearest_head), over the
    # builder's own int4 build; on the CPU, an int8 or int4 folder's other floats stored at
    # float16 (half_floats).
    import onnx
    folder = entry["path"]
    sizes = lambda: sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))
    record = {"bytes_built": sizes()}
    dec_path = os.path.join(folder, "decoder.onnx")
    enc_path = os.path.join(folder, "encoder.onnx")
    int4 = entry["precision"] == "int4"
    quantized = int4 or entry["precision"] == "int8"
    half = quantized and entry["provider"] == "cpu"
    tuned = int4 and grids
    decoder = load(onnx, dec_path)
    encoder = load(onnx, enc_path) if quantized else None
    if tuned:
        record["int4"] = write_int4(np, {"encoder": encoder, "decoder": decoder}, grids, biases,
                                    floats, layers["decoder"], layers["encoder"])
    elif int4:
        record["nearest_int4"] = nearest_int4(np, encoder)
        record["nearest_head"] = nearest_head(np, decoder)
    record["table"] = share_table(np, decoder, written=floats["proj_out"] if tuned else None)
    if quantized and not int4:
        record["encoder_attention"] = int8_attention(np, encoder)
    if half:
        record["float16_storage"] = {"encoder": half_floats(np, encoder),
                                     "decoder": half_floats(np, decoder)}
    if encoder is not None:
        save(onnx, encoder, enc_path)
    save(onnx, decoder, dec_path)
    saved = {"encoder": load(onnx, enc_path), "decoder": load(onnx, dec_path)}
    if tuned:
        record["int4"]["read_back_max_abs"] = read_back(np, saved, grids)
        record["int4"]["head_storage_max_abs"] = head_storage_error(np, saved, grids)
    if int4:
        record["int4_weights"] = {part: int4_inventory(m) for part, m in saved.items()}
    if half:
        record["float16_storage"]["float32_left"] = [
            "%s:%s" % (part, n) for part, m in saved.items() for n in float32_left(m)]
    record["bytes"] = sizes()
    return record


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
        argv = [sys.executable, "-P", "-m", BUILDER, "-i", model_dir, "-o", entry["path"],
                "-p", entry["precision"], "-e", entry["provider"], "-c", spec["cache"],
                *entry["options"]]
        proc = subprocess.run(argv, capture_output=True, text=True, errors="replace")
        out["builds"][entry["name"]] = {
            "returncode": proc.returncode,
            "seconds": time.time() - started,
            "tail": (proc.stdout + proc.stderr)[-2000:],
        }
        write(result_path, out)

    built = [e for e in spec["variants"] if out["builds"][e["name"]]["returncode"] == 0]
    grids = None
    if spec.get("calibration") and any(e["precision"] == "int4" for e in built):
        out["stage"] = "tune int4"
        write(result_path, out)
        grids, biases, floats, layers = tune_for_onnx(torch, model_dir, spec, out, result_path)
    out["graphs"] = {}
    for entry in built:
        out["stage"] = "graph %s" % entry["name"]
        write(result_path, out)
        try:
            out["graphs"][entry["name"]] = rewrite(np, entry, grids, grids and biases,
                                                   grids and floats, grids and layers)
        except (ValueError, KeyError, OSError) as exc:
            out["graphs"][entry["name"]] = {"error": "%s: %s" % (type(exc).__name__, exc)}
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
        "@NEG@": ATTENTION_NEG,
        "@REFUSED_EXIT@": REFUSED_EXIT,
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


def _masked_folders(folders: object) -> object:
    """Each folder's entry with its messages masked (`envs.masked_messages`)."""
    if not isinstance(folders, dict):
        return folders
    return {
        name: envs.masked_messages(entry) if isinstance(entry, dict) else entry
        for name, entry in folders.items()
    }


def _masked_report(report: dict[str, Any]) -> dict[str, Any]:
    """The script's report with its messages masked: its own, and the `error` of each folder
    in `graphs` and in the probe's `folders`, which the checks quote."""
    report = envs.masked_messages(report)
    if "graphs" in report:
        report["graphs"] = _masked_folders(report["graphs"])
    probe = report.get("probe")
    if isinstance(probe, dict) and "folders" in probe:
        report["probe"] = {**probe, "folders": _masked_folders(probe["folders"])}
    return report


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
        folder.release()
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
    result.decode = stt_dataset.decode_policy(record)
    if not (record or {}).get("language"):
        result.limitations.append(
            f"{request.model} records no language from tune: the folders are built for "
            f"{result.language!r}, litetune's default"
        )
    probe_clip: dict[str, Any] | None = None
    recorded = ((record or {}).get("split") or {}).get("path")
    calibration: list[stt_dataset.Clip] = []
    fit: list[stt_dataset.Clip] = []
    choose: list[stt_dataset.Clip] = []
    if any(r == "int4" for _, r in request.variants):
        try:
            split = stt_dataset.recorded_split(record)
        except SttError as exc:
            raise SttError(
                f"calibration clips: {exc}; put back the split tune trained on, or leave int4 "
                "out of --recipe"
            ) from exc
        if split is not None:
            try:
                calibration, fit, choose = tuning_clips(split)
                digest = stt_dataset.sha256_file(split)
            except (OSError, SttError) as exc:
                raise SttError(f"calibration clips from {recorded}: {exc}") from exc
            calibration, fit, choose = (
                with_detected_language(c, record) for c in (calibration, fit, choose)
            )
            result.calibration = {
                "split": recorded,
                "sha256": digest,
                "clips": len(calibration),
                "tuning_clips": {"fit": len(fit), "choose": len(choose)},
            }
        else:
            result.limitations.append(
                "int4: no calibration clips (no split recorded by tune): the int4 folders keep "
                "the builder's own rounding of their MatMulNBits and hold the encoder's attention "
                "weights and the output projection rounded to nearest"
            )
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
    tuning = tuning_spec(fit, choose)
    spec = {
        "model": checkpoint,
        "revision": revision,
        "language": result.language,
        "variants": variants,
        "probe_clip": probe_clip,
        "cache": str(staging / "_cache"),
        "save_checkpoint": str(staging / "_checkpoint"),
        "result_out": str(staging / RESULT_NAME),
        "calibration": [_clip_spec(c) for c in calibration],
        "tuning": tuning,
    }
    cache = int4_cache(
        result.checkpoint_sha256,
        calibration,
        tuning,
        result.language,
        processor=stt_dataset.processor_digests(Path(checkpoint)),
    )
    spec["int4_cache"] = str(cache) if cache and calibration else None
    child_env = None
    if calibration:
        try:
            spec["training_device"], child_env, refusal = training_placement(
                request.env, events, result.limitations
            )
            spec["training_refused"] = refusal
            refuse_untrained(refusal, cache)
        except SttError as exc:
            raise SttOnnxError(str(exc)) from exc
    shutil.copyfile(int4_gptq.CORE_FILE, staging / int4_gptq.CORE_FILE.name)
    (staging / SCRIPT_NAME).write_text(_ONNX_SCRIPT, encoding="utf-8")
    (staging / SPEC_NAME).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    events.note(f"building {len(variants)} onnxruntime-genai folders of {checkpoint}")
    started = time.perf_counter()
    try:
        proc = request.env.run(
            ["python", str(staging / SCRIPT_NAME), str(staging / SPEC_NAME)],
            timeout=request.timeout_s,
            env=child_env,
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
        result.script = _masked_report(loaded) if isinstance(loaded, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        result.script = {}
    if proc.returncode == REFUSED_EXIT and isinstance(result.script.get("training_refused"), str):
        _keep(folder, [LOG_NAME])
        raise SttOnnxError(result.script["training_refused"])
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
    graphs = result.script.get("graphs") or {}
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
        graph = _add(result, events, _table_check(name, graphs.get(name)))
        if graph.outcome != Outcome.PASSED:
            continue
        if entry["precision"] in ("int8", "int4"):
            graph_record = graphs.get(name) or {}
            checks = [_attention_check(name, graph_record, entry["precision"])]
            if entry["precision"] == "int4":
                checks.append(_weights_check(name, graph_record))
            if entry["provider"] == "cpu":
                checks.append(_storage_check(name, graph_record))
            if any(_add(result, events, c).outcome != Outcome.PASSED for c in checks):
                continue
        if entry["precision"] == "int4" and result.calibration is not None:
            tuned = _add(
                result,
                events,
                _int4_check(name, graphs.get(name) or {}, result.script.get("int4") or {}),
            )
            if tuned.outcome != Outcome.PASSED:
                continue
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
        result.folders[entry["name"]] = {
            "path": str(target),
            "bytes": size,
            "files": stt_dataset.folder_digests(target),
        }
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


def _table_check(name: str, graph: Mapping[str, Any] | None) -> Check:
    """The folder's decoder holds one token table, read by the lookup and the projection."""
    check = TABLE_CHECK.format(variant=name)
    if not graph:
        return Check.unchecked(check, "the script reports no rewrite of this folder")
    if "error" in graph:
        return Check.failed(check, f"the table could not be shared: {graph['error']}")
    table = graph.get("table") or {}
    if table.get("kind") not in ("float", "quantized"):
        return Check.failed(check, f"the rewrite reports no shared table: {table}")
    how = (
        "the float projection's weight"
        if table["kind"] == "float"
        else f"the projection's {table.get('bits')}-bit blocks of {table.get('block_size')}, "
        f"{table.get('moved', 0):.3g} from the table"
    )
    return Check.passed(
        check,
        f"the lookup reads {how}; {table.get('table_bytes', 0) / 1e6:.1f} MB of table removed",
        observed={"bytes_built": graph.get("bytes_built"), "bytes": graph.get("bytes")},
    )


def _attention_check(name: str, graph: Mapping[str, Any], precision: str) -> Check:
    """Every attention weight of the folder's encoder is at the folder's precision: int8
    (`int8_attention`) or int4 (`int4_inventory`)."""
    check = ATTENTION_CHECK.format(variant=name)
    if precision == "int4":
        encoder = (graph.get("int4_weights") or {}).get("encoder") or {}
        total, int4 = int(encoder.get("attention") or 0), int(encoder.get("attention_int4") or 0)
        if total == 0 or int4 != total:
            return Check.failed(
                check, f"{int4} of the encoder's {total} attention weights are int4"
            )
        return Check.passed(
            check,
            f"the encoder's {total} attention weights are int4 in blocks of 32",
            observed=dict(encoder),
        )
    att = graph.get("encoder_attention")
    if not att:
        return Check.failed(check, "the script reports no int8 attention for this encoder")
    total, int8 = int(att.get("attention") or 0), int(att.get("int8") or 0)
    if total == 0 or int8 != total:
        return Check.failed(check, f"{int8} of the encoder's {total} attention weights are int8")
    moved = att.get("max_moved")
    if not isinstance(moved, int | float) or moved > ATTENTION_TOLERANCE:
        return Check.failed(
            check,
            f"the int8 attention weights are {moved} from the float ones, over "
            f"{ATTENTION_TOLERANCE}",
        )
    return Check.passed(
        check,
        f"the encoder's {total} attention weights are int8 in blocks of 32, within "
        f"{moved:.2g} of the float ones",
        observed=dict(att),
    )


# What `int4_inventory` counts, and of those the ones held as the int4 folder holds them.
_INT4_KINDS: Final = (
    ("matmul", "matmul_int4", "MatMulNBits", "4-bit in blocks of 32"),
    ("attention", "attention_int4", "attention weights", "int4 in blocks of 32"),
    ("conv", "conv_float", "convolutions", "float"),
)


def _part_problems(part: str, counts: Mapping[str, Any]) -> list[str]:
    """What in one graph's `int4_inventory` is not the int4 folder's: a `MatMulNBits` other
    than 4-bit in blocks of 32, an attention weight not int4, a convolution not float, a float
    `MatMul`, a DequantizeLinear giving anything but an attention weight; in the decoder, an
    output projection other than 8-bit with one block per row, a lookup other than one reading
    its bytes at 8 bits, or the float table left; in the encoder, any output projection or
    lookup."""
    other = [
        f"{int(counts.get(total) or 0) - int(counts.get(held) or 0)} {label} not {how}"
        for total, held, label, how in _INT4_KINDS
        if int(counts.get(held) or 0) != int(counts.get(total) or 0)
    ]
    floats = int(counts.get("float_matmul") or 0)
    if floats:
        other.append(f"{floats} MatMul with a float weight")
    if counts.get("other_dequantize"):
        other.append(f"dequantized weights other than attention {counts['other_dequantize']}")
    if counts.get("float_table"):
        other.append("the float token table")
    head, lookups = counts.get("head"), counts.get("lookups") or []
    if part == "decoder":
        if not (isinstance(head, Mapping) and head.get("bits") == 8 and head.get("blocks") == 1):
            other.append(f"an output projection {head} where it is 8-bit, one block per row")
        if [(x.get("bits"), x.get("reads_head")) for x in lookups] != [(8, True)]:
            other.append(f"token lookups {lookups} where one reads the output projection at 8 bits")
    elif head is not None or lookups:
        other.append(f"an output projection {head} and token lookups {lookups}")
    return other


def _weights_check(name: str, graph: Mapping[str, Any]) -> Check:
    """An int4 folder's encoder and decoder hold their weights as the int4 folder does
    (`int4_inventory`, `_part_problems`): every linear weight int4 in blocks of 32, the output
    projection int8 per row and read by the lookup, the convolutions float."""
    check = WEIGHTS_CHECK.format(variant=name)
    found = graph.get("int4_weights") or {}
    parts = []
    for part in ("encoder", "decoder"):
        counts = found.get(part)
        if not isinstance(counts, Mapping):
            return Check.failed(check, f"the script reports no weights of the {part}")
        other = _part_problems(part, counts)
        if other:
            return Check.failed(
                check, f"the {part} holds weights the int4 folder does not: {', '.join(other)}"
            )
        held = [
            f"{int(counts.get(total) or 0)} {label} {how}"
            for total, _, label, how in _INT4_KINDS
            if counts.get(total)
        ]
        if not held:
            return Check.failed(check, f"the script reports no weights of the {part}")
        if part == "decoder":
            held.append("the output projection int8 per row, read by the token lookup")
        parts.append(f"the {part}'s {', '.join(held)}")
    return Check.passed(check, "; ".join(parts), observed=dict(found))


def _storage_check(name: str, graph: Mapping[str, Any]) -> Check:
    """A CPU int8 or int4 folder stores the floats it does not quantize at float16
    (`half_floats`)."""
    check = STORAGE_CHECK.format(variant=name)
    storage = graph.get("float16_storage")
    if not storage:
        return Check.failed(check, "the script reports no float16 storage for this folder")
    left = storage.get("float32_left")
    if not isinstance(left, list) or left:
        return Check.failed(check, f"float32 tensors left in the folder: {left}")
    parts = [storage.get(p) or {} for p in ("encoder", "decoder")]
    before = sum(int(p.get("bytes_before") or 0) for p in parts)
    after = sum(int(p.get("bytes_after") or 0) for p in parts)
    count = sum(int(p.get("tensors") or 0) for p in parts)
    return Check.passed(
        check,
        f"{count} float tensors stored at float16 and computed at float32, "
        f"{before / 1e6:.1f} MB -> {after / 1e6:.1f} MB",
        observed=dict(storage),
    )


def _int4_check(name: str, graph: Mapping[str, Any], info: Mapping[str, Any]) -> Check:
    """The folder holds the tuned int4 weights `stt_litert`'s tuning made, read back exactly."""
    check = INT4_CHECK.format(variant=name)
    written = graph.get("int4")
    if not written:
        return Check.failed(check, "the tuned int4 weights were not written into this folder")
    expected = int(info.get("weights") or 0)
    count = len(written.get("written") or [])
    if expected == 0 or count != expected:
        return Check.failed(check, f"{count} weights written, where the tuning made {expected}")
    worst = written.get("read_back_max_abs")
    if not isinstance(worst, int | float) or worst > READ_BACK_TOLERANCE:
        return Check.failed(
            check,
            f"the written weights read back {worst} from their grids, over "
            f"{READ_BACK_TOLERANCE}",
        )
    qat = info.get("qat") or {}
    tuning = info.get("tuning") or {}
    heads = sum(1 for n in written.get("written") or [] if n == "proj_out")
    detail = (
        f"{count - heads} weights at int4 blocks of 32 and {heads} output projection at int8 per "
        f"row, read back within {worst:.2g}"
    )
    if qat.get("trained"):
        detail += (
            f"; QAT, held-back KL {qat.get('kl_before', float('nan')):.4g} -> "
            f"{qat.get('kl_kept', float('nan')):.4g}"
        )
    if tuning.get("tuned"):
        detail += (
            f"; tuned, held-back KL {tuning.get('kl_before', float('nan')):.4g} -> "
            f"{tuning.get('kl_kept', float('nan')):.4g}"
        )
    if (qat.get("trained") or tuning.get("tuned")) and (info.get("cache") or {}).get("read"):
        detail += "; trained by an earlier convert of this checkpoint and read back here"
    passed = Check.passed(check, detail, observed=dict(written))
    caveats = []
    if not qat.get("trained"):
        caveats.append(f"int4 not trained by QAT: {qat.get('reason') or 'QAT did not run'}")
    if not tuning.get("tuned"):
        caveats.append(f"int4 not tuned: {tuning.get('reason') or 'the tuning did not run'}")
    head = written.get("head_storage_max_abs")
    if isinstance(head, int | float) and head > 0:
        caveats.append(
            f"the output projection's row scales are stored at this graph's float16: it is up to "
            f"{head:.3g} from the trained int8 grid, which the LiteRT file holds exactly"
        )
    if (
        qat.get("stopped") == "max_steps"
        and qat.get("trained")
        and qat.get("step_kept") == qat.get("steps")
    ):
        caveats.append(
            f"QAT stopped at its {qat.get('max_steps')} steps with the held-back KL still falling "
            "at its last check"
        )
    refused = (info.get("cache") or {}).get("refused")
    if refused:
        caveats.append(f"the int4 cache entry was not read ({refused}); trained again in its place")
    not_written = (info.get("cache") or {}).get("not_written")
    if not_written:
        caveats.append(f"the int4 weights were not kept for the next convert ({not_written})")
    return dataclasses.replace(passed, caveat="; ".join(caveats)) if caveats else passed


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
