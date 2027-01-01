"""`verify` for a converted Whisper: its transcripts against the tuned checkpoint's.

`litetune verify --model C/<precision> --reference T` lands here when `--model` is a folder
`stt_litert` or `stt_onnx` wrote (`stt_dataset.is_stt_litert_folder`, `is_stt_onnx_folder`) or
`--reference` is a Whisper. The rows are the held-out clips of the split `tune` recorded, or
`--data`'s.

**Both sides decode with the app's policy** (`stt_dataset`): the same prompt, the same 128-token
cap, the same suppression, greedy. The reference is transformers'
`WhisperForConditionalGeneration` in float32 on the CPU with its key-value cache (`envs.TRAIN`);
the candidate is the file as its runtime runs it:

- a LiteRT folder: ai-edge-litert's `CompiledModel` on exactly the accelerator `--backend`
  names, no CPU fallback, running the graph section of a `convert litertlm` folder's
  `model.litertlm` (the container read back and judged as `convert` judges it) or a `convert
  tflite` folder's `model.tflite` as it is (read back and judged by `stt_litert._graph_check`);
  the decoder recomputes all 128 positions at each step with the app's mask, as the app does.
  The mel is transformers' feature extractor's, the app's front end (flutter_edge_ai_speech
  computes the same log-mel).
- an ONNX folder: onnxruntime-genai on the provider the folder was built for, with the
  runtime's own audio processor, what an onnxruntime-genai user runs.

**The score** is corpus WER over the rows after `stt_dataset.normalize`, CER beside it. The
conversion cost is the candidate's WER minus the reference's, with a 95 % percentile bootstrap
interval over rows (`stt_dataset.paired_difference`). `--max-conversion-cost` gates on that
interval: failed when it lies wholly above the threshold, passed when wholly at or under it,
inconclusive when it straddles. A cost whose interval lies above zero is reported as resolved
(`metrics.COST_RESOLVED`) whatever the gate. `--with-base` also decodes the untuned checkpoint
`tune` started from, so the report carries what tuning gained.
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from litetune import envs, onnx_verify, stt_dataset, verify_rows
from litetune.checks import Check, Outcome
from litetune.events import EventStream
from litetune.metrics import COST_RESOLVED
from litetune.stt_dataset import SttError
from litetune.stt_litert import (
    CONTAINER_SOURCE,
    FILE_NAME,
    FILE_NAMES,
    GRAPH_NAME,
    _container_check,
    _filled,
    _graph_check,
    environment_check,
    tune_record,
)
from litetune.tune import _tail
from litetune.vla_litert import EMBEDDING_TABLES_SOURCE

logger = logging.getLogger(__name__)

SCORER: Final = stt_dataset.SCORER
MANIFEST_SCHEMA: Final = "litetune.verify/1"
DEFAULT_TIMEOUT_S: Final = 12 * 3600
BACKENDS: Final = ("cpu", "gpu")
ONNX_ENVS: Final[Mapping[str, str]] = {"cpu": "cpu", "cuda": "gpu", "webgpu": "gpu"}
# Below this many held-out clips a run is noted as `verify` notes an LLM's (its
# MIN_HELDOUT_EXAMPLES): the interval is too wide, or empty of width, to read much into.
MIN_HELDOUT_CLIPS: Final = 200
NO_THRESHOLD: Final = (
    "no threshold configured; 'passed' here means WER was measured on both sides, not that the "
    "difference met a bar"
)

ROWS_CHECK: Final = "speech rows"
CANDIDATE_CHECK: Final = "candidate decode"
REFERENCE_CHECK: Final = "reference decode"
GATE_CHECK: Final = "conversion cost"
TWIN_CHECK: Final = "reference is the file's source"
CANDIDATE_ENV_CHECK: Final = "candidate environment"
REFERENCE_ENV_CHECK: Final = "reference environment"


class SttVerifyError(SttError):
    """A speech verify request that cannot run, with the reason."""


@dataclass(frozen=True)
class SttVerifyRequest:
    model: Path
    reference: str | None
    data: Path | None = None
    backend: str = "cpu"
    limit: int | None = None
    max_conversion_cost: float | None = None
    with_base: bool = False
    threads: int | None = None
    dump_rows: Path | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    not_applicable: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.limit is not None and self.limit < 1:
            raise SttVerifyError(f"--limit {self.limit}: give at least one clip")


@dataclass
class SttVerifyRun:
    status: str
    manifest: dict[str, Any]


def special_ids(folder: Path, language: str) -> dict[str, Any]:
    """The prompt's ids, `<|endoftext|>`'s and `Ġ`'s, read from the folder's tokenizer.json."""
    data = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    added = {t["content"]: int(t["id"]) for t in data.get("added_tokens", [])}
    vocab = (data.get("model") or {}).get("vocab") or {}
    prompt = []
    for token in stt_dataset.PROMPT_TOKENS:
        name = token.replace("{language}", language)
        if name not in added:
            raise SttVerifyError(f"{folder / 'tokenizer.json'} has no token {name}")
        prompt.append(added[name])
    end = added.get(stt_dataset.END_TOKEN)
    space = vocab.get("Ġ")
    if end is None or space is None:
        raise SttVerifyError(f"{folder / 'tokenizer.json'} lacks <|endoftext|> or Ġ")
    return {"prompt": prompt, "end": end, "space": int(space)}


_COMMON: Final = (
    r"""
import json, os, sys, time

WINDOW = @WINDOW@
SAMPLE_RATE = @SAMPLE_RATE@
MAX_TOKENS = @MAX_TOKENS@
NEG = -1e9
"""
    + stt_dataset.CLIP_SOURCE
    + stt_dataset.GENERATOR_SOURCE
    + r'''

def write(path, record):
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    os.replace(path + ".tmp", path)


def step(np, logits, first, ids):
    v = np.array(logits, dtype=np.float32).reshape(-1)
    v[ids["end"] + 1:] = -np.inf
    if first:
        v[ids["space"]] = -np.inf
        v[ids["end"]] = -np.inf
    return int(np.argmax(v))


def window_of(np, clip):
    samples = clip_samples(clip["audio"], clip["sha256"])
    w = np.zeros(WINDOW, np.float32)
    w[: len(samples)] = samples
    return w


def decode_loop(np, logits_of, ids):
    """The app's loop: next token from the last fed position, stop at <|endoftext|> or 128."""
    toks = list(ids["prompt"])
    while len(toks) < MAX_TOKENS:
        t = step(np, logits_of(toks), len(toks) == len(ids["prompt"]), ids)
        toks.append(t)
        if t == ids["end"]:
            break
    gen = toks[len(ids["prompt"]):]
    return [t for t in gen if t != ids["end"]], (gen[-1:] != [ids["end"]])
'''
)

_LITERT_SOURCE: Final = (
    _COMMON
    + EMBEDDING_TABLES_SOURCE
    + CONTAINER_SOURCE
    + r"""

def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    import numpy as np
    import transformers
    from ai_edge_litert.compiled_model import CompiledModel
    from ai_edge_litert.hardware_accelerator import HardwareAccelerator
    from ai_edge_litert.options import CpuOptions, GpuOptions, Options

    out = {"stage": "load", "rows": {}}
    if spec.get("container"):
        # The container read back, and its graph section copied out to run, as the app does.
        tokenizer_json = os.path.join(spec["folder"], "tokenizer.json")
        # One read of the file gives the digest and the graph that runs.
        spec["file"] = os.path.join(os.path.dirname(spec["result_out"]), "graph.tflite")
        out["container"] = read_container(spec["container"], None, tokenizer_json, spec["file"])
        out["container"]["stop_token_id"] = stop_token_of(tokenizer_json)
    else:
        # A bare .tflite: the folder's file is the graph that runs, read back as it is.
        spec["file"] = spec["graph"]
        out["graph"] = read_graph(spec["file"])
    write(spec["result_out"], out)
    accelerator = spec["backend"]
    chosen = {"cpu": HardwareAccelerator.CPU, "gpu": HardwareAccelerator.GPU}[accelerator]
    sharing = gpu_sharing(spec["file"], accelerator == "gpu")
    options = Options(hardware_accelerators=chosen,
                      cpu_options=CpuOptions(num_threads=spec["threads"]),
                      gpu_options=GpuOptions(enforce_f32=True, constant_tensor_sharing=sharing))
    try:
        model = CompiledModel.from_file(spec["file"], options=options)
    except Exception as exc:
        out.update(refused="LiteRT could not compile the file for the %s accelerator, with no "
                   "CPU fallback: %s: %s" % (accelerator, type(exc).__name__, exc))
        write(spec["result_out"], out)
        sys.exit(3)
    out["runtime"] = {"name": "ai-edge-litert", "api": "CompiledModel", "accelerator": accelerator,
                      "fully_accelerated": bool(model.is_fully_accelerated()),
                      "gpu_precision": "float32" if accelerator == "gpu" else None,
                      "constant_tensor_sharing": sharing if accelerator == "gpu" else None}
    fe = transformers.WhisperFeatureExtractor.from_pretrained(spec["folder"])
    details = {s: model.get_output_tensor_details(s)["output_0"] for s in ("encode", "decode")}

    def run(signature, feeds):
        buffers = {}
        for name, value in feeds.items():
            b = model.create_input_buffer_by_name(signature, name)
            b.write(np.ascontiguousarray(value))
            buffers[name] = b
        o = {"output_0": model.create_output_buffer_by_name(signature, "output_0")}
        model.run_by_name(signature, buffers, o)
        shape = [int(x) for x in details[signature]["shape"]]
        return o["output_0"].read(int(np.prod(shape)), np.float32).reshape(shape)

    causal = np.triu(np.full((MAX_TOKENS, MAX_TOKENS), NEG, np.float32), 1)
    ids = spec["ids"]
    out["stage"] = "decode"
    for clip in spec["rows"]:
        started = time.time()
        mel = fe(window_of(np, clip), sampling_rate=SAMPLE_RATE,
                 return_tensors="np").input_features.astype(np.float32)
        hidden = run("encode", {"args_0": mel})

        def logits_of(toks):
            n = len(toks)
            x = np.zeros((1, MAX_TOKENS), np.int32)
            x[0, :n] = toks
            m = causal.copy()
            m[:, n:] = NEG
            return run("decode", {"args_0": hidden, "args_1": x, "args_2": m[None, None]})[0, n - 1]

        own = {**ids, "prompt": clip.get("prompt", ids["prompt"])}
        gen, capped = decode_loop(np, logits_of, own)
        out["rows"][clip["id"]] = {"ids": gen, "capped": capped, "s": time.time() - started}
        if len(out["rows"]) % 25 == 0:
            write(spec["result_out"], out)
    out["stage"] = "done"
    write(spec["result_out"], out)


main()
"""
)

_ONNX_SOURCE: Final = (
    _COMMON
    + r"""

def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    import numpy as np
    import onnxruntime_genai as og

    out = {"stage": "load", "rows": {}}
    if spec["provider"] == "webgpu":
        # WebGPU is a plugin library onnxruntime-genai loads only when it is registered.
        try:
            import onnxruntime_ep_webgpu

            og.register_execution_provider_library(
                onnxruntime_ep_webgpu.get_ep_name(), onnxruntime_ep_webgpu.get_library_path())
        except Exception as exc:
            out.update(refused="the WebGPU provider could not be registered: %s: %s"
                       % (type(exc).__name__, exc))
            write(spec["result_out"], out)
            sys.exit(3)
    config = og.Config(spec["folder"])
    if spec["provider"] == "cpu":
        config.clear_providers()
    try:
        model = og.Model(config)
    except Exception as exc:
        out.update(refused="onnxruntime-genai could not load the folder on %s: %s: %s"
                   % (spec["provider"], type(exc).__name__, exc))
        write(spec["result_out"], out)
        sys.exit(3)
    out["runtime"] = {"name": "onnxruntime-genai", "version": og.__version__,
                      "provider": spec["provider"], "front_end": "the runtime's audio processor"}
    processor = model.create_multimodal_processor()
    ids = spec["ids"]
    prompt_text = spec["prompt_text"]
    out["stage"] = "decode"
    chosen = []
    for clip in spec["rows"]:
        started = time.time()
        clip_samples(clip["audio"], clip["sha256"])
        prompt = clip.get("prompt", ids["prompt"])
        inputs = processor(clip.get("prompt_text", prompt_text),
                           audios=og.Audios.open(clip["audio"]))
        gen = start_generator(og, np, model, inputs["audio_features"].as_numpy(), prompt,
                              MAX_TOKENS, chosen)
        got = []
        while len(prompt) + len(got) < MAX_TOKENS:
            t = step(np, gen.get_logits(), not got, ids)
            got.append(t)
            if t == ids["end"]:
                break
            gen.append_tokens(np.array([[t]], np.int32))
        capped = got[-1:] != [ids["end"]]
        out["rows"][clip["id"]] = {"ids": [t for t in got if t != ids["end"]], "capped": capped,
                                   "s": time.time() - started}
        if len(out["rows"]) % 25 == 0:
            write(spec["result_out"], out)
    out["stage"] = "done"
    write(spec["result_out"], out)


main()
"""
)

_REFERENCE_SOURCE: Final = (
    _COMMON
    + r"""

def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    import numpy as np
    import torch
    import transformers

    if spec.get("threads"):
        torch.set_num_threads(spec["threads"])
    out = {"stage": "load", "sides": {}, "versions": {"torch": torch.__version__,
                                                      "transformers": transformers.__version__}}
    tok = transformers.WhisperTokenizer.from_pretrained(spec["tokenizer"])
    fe = transformers.WhisperFeatureExtractor.from_pretrained(spec["tokenizer"])
    ids = spec["ids"]
    for side in spec["sides"]:
        kw = {"revision": side["revision"]} if side.get("revision") else {}
        model = transformers.WhisperForConditionalGeneration.from_pretrained(
            side["model"], dtype=torch.float32, **kw).eval()
        rows = {}
        out["stage"] = "decode " + side["name"]
        for clip in spec["rows"]:
            started = time.time()
            mel = fe(window_of(np, clip), sampling_rate=SAMPLE_RATE,
                     return_tensors="np").input_features.astype(np.float32)
            with torch.no_grad():
                hidden = model.model.encoder(torch.from_numpy(mel)).last_hidden_state

                state = {"fed": 0, "past": None}

                def logits_of(toks):
                    # transformers' own key-value cache: only the tokens not yet fed go in.
                    with torch.no_grad():
                        o = model(encoder_outputs=(hidden,),
                                  decoder_input_ids=torch.tensor([toks[state["fed"]:]]),
                                  past_key_values=state["past"], use_cache=True)
                    state["fed"], state["past"] = len(toks), o.past_key_values
                    return o.logits[0, -1].numpy()

                gen, capped = decode_loop(
                    np, logits_of, {**ids, "prompt": clip.get("prompt", ids["prompt"])})
            rows[clip["id"]] = {"ids": gen, "capped": capped, "s": time.time() - started}
        out["sides"][side["name"]] = rows
        write(spec["result_out"], out)
    out["texts"] = {
        key: tok.decode(value, skip_special_tokens=True).strip()
        for key, value in spec.get("decode", {}).items()
    }
    for name, rows in out["sides"].items():
        for key, row in rows.items():
            row["text"] = tok.decode(row["ids"], skip_special_tokens=True).strip()
    out["stage"] = "done"
    write(spec["result_out"], out)


main()
"""
)

_FILL: Final[Mapping[str, Any]] = {
    "@WINDOW@": stt_dataset.WINDOW_SAMPLES,
    "@SAMPLE_RATE@": stt_dataset.SAMPLE_RATE,
    "@MAX_TOKENS@": stt_dataset.MAX_TOKENS,
}
LITERT_SCRIPT: Final = _filled(_LITERT_SOURCE, _FILL)
ONNX_SCRIPT: Final = _filled(_ONNX_SOURCE, _FILL)
REFERENCE_SCRIPT: Final = _filled(_REFERENCE_SOURCE, _FILL)


# --- the run ------------------------------------------------------------------------------------


def _record(folder: Path) -> dict[str, Any]:
    for fmt in stt_dataset.FOLDER_FILES:
        record = stt_dataset.folder_record(folder, fmt)
        if record is not None:
            return record
    raise SttVerifyError(
        f"{folder} is not a precision folder of a Whisper conversion (a {FILE_NAME}, "
        f"{GRAPH_NAME} or genai_config.json, with the run's convert.json in the folder above)"
    )


def _run_script(
    env: envs.StageEnv,
    work: Path,
    name: str,
    source: str,
    spec: dict[str, Any],
    timeout: int,
    library_path: str | None = None,
) -> tuple[dict[str, Any], subprocess.CompletedProcess[str] | None, str | None]:
    script, spec_path, result_path = (
        work / f"{name}.py",
        work / f"{name}.json",
        work / f"{name}-out.json",
    )
    script.write_text(source, encoding="utf-8")
    spec_path.write_text(json.dumps({**spec, "result_out": str(result_path)}), encoding="utf-8")
    try:
        proc = env.run(
            ["python", str(script), str(spec_path)],
            timeout=timeout,
            env={"LD_LIBRARY_PATH": library_path} if library_path else None,
        )
    except subprocess.TimeoutExpired:
        return {}, None, f"no result after {timeout}s (timeout)"
    except OSError as exc:
        return {}, None, f"could not start: {exc}"
    try:
        loaded = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        loaded = {}
    return (loaded if isinstance(loaded, dict) else {}), proc, None


def gate(
    cost: stt_dataset.PairedDifference, threshold: float | None
) -> tuple[str, Check | None, dict[str, Any]]:
    if threshold is None:
        return (
            "passed",
            None,
            {"name": "conversion_cost", "outcome": "unchecked", "detail": NO_THRESHOLD},
        )
    shown = f"WER {cost.difference:+.4f} [{cost.low:+.4f}, {cost.high:+.4f}]"
    observed = {"threshold": threshold, **cost.as_dict()}
    if cost.low > threshold:
        status, check = (
            "failed_gate",
            Check.failed(GATE_CHECK, f"{shown} is entirely above {threshold:.4f}", observed),
        )
    elif cost.high <= threshold:
        status, check = (
            "passed",
            Check.passed(GATE_CHECK, f"{shown} is within {threshold:.4f}", observed),
        )
    else:
        status, check = (
            "inconclusive",
            Check.unchecked(
                GATE_CHECK,
                f"{shown} straddles the threshold {threshold:.4f}; these rows cannot resolve it",
                observed,
            ),
        )
    return (
        status,
        check,
        {"name": "conversion_cost", "outcome": check.outcome.value, "detail": check.detail}
        | observed,
    )


def _capped_note(per_row: Sequence[Mapping[str, Any]]) -> str | None:
    capped = sum(1 for e in per_row if e["capped"]["reference"] or e["capped"]["candidate"])
    if not capped:
        return None
    return (
        f"{capped} held-out clip(s) ran to the {stt_dataset.MAX_TOKENS}-token cap on one side "
        "or both, so their transcripts are cut short in the scores (--dump-rows marks them)"
    )


def _exit_detail(proc: subprocess.CompletedProcess[str] | None) -> str:
    """What a script's exit says when it wrote nothing to stderr: its return code, or the signal
    that ended it (a negative return code on POSIX)."""
    if proc is None:
        return "no stderr"
    if proc.returncode < 0:
        return f"no stderr; ended by signal {-proc.returncode}"
    return f"no stderr; exit code {proc.returncode}"


def side_metrics(scores: Sequence[stt_dataset.RowScore]) -> dict[str, Any]:
    return {
        "wer": stt_dataset.corpus_wer(scores),
        "cer": stt_dataset.corpus_cer(scores),
        "exact_match": sum(s.exact for s in scores) / len(scores) if scores else None,
        "rows": len(scores),
    }


def run_stt_verify(request: SttVerifyRequest, events: EventStream | None = None) -> SttVerifyRun:
    events = events or EventStream(echo_json=False)
    checks: list[Check] = []
    limitations: list[str] = []
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "direction": stt_dataset.DIRECTION,
        "model": str(request.model),
        "reference": request.reference,
        "backend": request.backend,
        "scorer": {
            "name": SCORER,
            "normalization": "NFKC, casefold, Unicode punctuation and "
            "symbols to spaces, whitespace collapsed",
        },
        "checks": [],
        "limitations": limitations,
    }

    def finish(status: str) -> SttVerifyRun:
        manifest["status"] = status
        manifest["checks"] = [c.as_dict() for c in checks]
        events.stage_finished(status)
        return SttVerifyRun(status=status, manifest=manifest)

    def add(check: Check) -> Check:
        checks.append(check)
        events.check(check)
        return check

    events.stage_started("verify", model=str(request.model), reference=request.reference)
    # Before anything runs: a rows file that exists, or a folder that does not, is refused now
    # rather than after the measurement, and nothing is ever written over a file.
    if request.dump_rows is not None:
        unwritable = verify_rows.destination_refusal(request.dump_rows)
        if unwritable is not None:
            manifest["rows_file"] = verify_rows.not_written(request.dump_rows, unwritable)
            add(Check.failed("request", unwritable))
            return finish("failed_harness")
    for flag in request.not_applicable:
        limitations.append(f"{flag} does not apply to a Whisper run and was not used")

    # A precision folder's model.litertlm or model.tflite names the folder, as every other
    # LiteRT file is given.
    folder = stt_dataset.stt_litert_folder(request.model) or Path(request.model)
    record = _record(folder)
    fmt = record.get("format")
    litert = fmt in stt_dataset.LITERT_FORMATS
    listed = (record.get("files") if litert else record.get("folders")) or {}
    entry = listed.get(folder.name)
    problem = None
    if record.get("outcome") != "passed":
        problem = (
            f"its convert.json records a conversion whose outcome is {record.get('outcome')!r}"
        )
    elif not isinstance(entry, dict):
        problem = f"its convert.json does not list {folder.name!r} among the files it wrote"
    elif litert:
        name = FILE_NAMES[str(fmt)]
        digest = stt_dataset.sha256_file(folder / name)
        manifest["candidate_sha256"] = digest
        if entry.get("sha256") != digest:
            problem = f"its {name} is not the file convert.json records (sha256 differs)"
    elif isinstance(entry.get("files"), dict):
        # Every file the convert wrote, by its sha256; a record from before these were kept
        # names none, and is read as it was then.
        on_disk = stt_dataset.folder_digests(folder)
        manifest["candidate_files"] = len(on_disk)
        changed = sorted(n for n, d in entry["files"].items() if on_disk.get(n) != d)
        # A file added beside them is refused when loading the folder could read it
        # (`read_when_loaded`); a report or Finder's `.DS_Store` is not.
        added = sorted(
            n for n in set(on_disk) - set(entry["files"]) if stt_dataset.read_when_loaded(n)
        )
        if changed or added:
            problem = "its files are not the ones convert.json records: " + ", ".join(
                [
                    *(f"{n} differs or is gone" for n in changed),
                    *(f"{n} was not written by it" for n in added),
                ]
            )
    elif request.max_conversion_cost is not None:
        # Without them the files measured cannot be shown to be the ones converted, and a gate
        # on their cost is not passed.
        add(
            Check.unchecked(
                TWIN_CHECK,
                f"--max-conversion-cost needs {folder}'s files shown to be the ones its convert "
                "wrote; its convert.json records no file digests (a convert from before they "
                "were kept)",
            )
        )
        return finish("failed_harness")
    else:
        limitations.append(
            f"{folder}'s convert.json records no file digests (a convert from before they were "
            "kept): the folder is taken as the one it names"
        )
    if problem is not None:
        add(
            Check.failed(
                TWIN_CHECK,
                f"{folder} cannot be tied to the checkpoint convert.json names: {problem}",
            )
        )
        return finish("failed_harness")
    # A Hub id stays the string it was given: through Path it would read
    # "openai\\whisper-tiny" on Windows, which the Hub does not know.
    reference_text = request.reference or str(record.get("model"))
    tuned = Path(reference_text)
    reference = str(stt_dataset.checkpoint_dir(tuned)) if tuned.is_dir() else reference_text
    language = record.get("language") or stt_dataset.DEFAULT_LANGUAGE
    trecord = tune_record(reference_text)
    manifest.update(format=fmt, language=language, reference=reference_text)

    # -- the rows --------------------------------------------------------------------------------
    data = request.data
    if data is None:
        recorded = ((trecord or {}).get("split") or {}).get("path")
        if not isinstance(recorded, str):
            add(Check.unchecked(ROWS_CHECK, "no --data, and the reference records no split"))
            return finish("failed_harness")
        data = Path(recorded)
    try:
        split = stt_dataset.read_split(data)
    except (OSError, SttError) as exc:
        add(Check.unchecked(ROWS_CHECK, f"--data {data}: {exc}"))
        return finish("failed_harness")
    rows = list(split.heldout[: request.limit] if request.limit else split.heldout)
    if not rows:
        add(Check.unchecked(ROWS_CHECK, f"{data} has no held-out clips"))
        return finish("failed_harness")
    add(Check.passed(ROWS_CHECK, f"{len(rows)} held-out clips of {data}"))
    if len(rows) < MIN_HELDOUT_CLIPS:
        limitations.append(
            f"{len(rows)} held-out clips, below {MIN_HELDOUT_CLIPS}: the interval is wide, or "
            "zero wide when the two sides agree on these few clips; treat a difference as "
            "unresolved unless the interval says otherwise"
        )
    manifest["data"] = {"path": str(data), "sha256": split.sha256, "rows": len(rows)}

    # -- the reference is the file's source ------------------------------------------------------
    # The difference is a conversion cost only against the checkpoint the file was converted
    # from: convert.json records that checkpoint's digests, and the reference's are compared.
    converted_from = record.get("checkpoint_sha256")
    reference_digests = stt_dataset.checkpoint_digests(tuned) if tuned.is_dir() else None
    if isinstance(converted_from, dict) and reference_digests is not None:
        if converted_from != reference_digests:
            manifest["reference_twin"] = "different"
            add(
                Check.failed(
                    TWIN_CHECK,
                    f"{folder} was converted from a checkpoint whose files differ from "
                    f"{tuned}'s; the difference would not be a conversion cost",
                )
            )
            return finish(
                "failed_harness" if request.max_conversion_cost is not None else "unmeasured"
            )
        manifest["reference_twin"] = "same"
        add(Check.passed(TWIN_CHECK, f"{tuned} holds the files {folder} was converted from"))
    else:
        manifest["reference_twin"] = "unknown"
        if request.max_conversion_cost is not None:
            add(
                Check.unchecked(
                    TWIN_CHECK,
                    f"--max-conversion-cost needs the reference shown to be the source of "
                    f"{folder}; convert.json or the reference names no local checkpoint files "
                    "to compare",
                )
            )
            return finish("failed_harness")
        limitations.append(
            f"the reference was not shown to be the source of {folder}: convert.json or the "
            "reference names no local checkpoint files to compare"
        )

    # -- the candidate ---------------------------------------------------------------------------
    candidate_dir = folder
    ids = {**special_ids(candidate_dir, language)}
    clip_rows: list[dict[str, Any]] = [
        {"id": c.id, "audio": str(c.audio), "sha256": c.sha256, "language": c.language or language}
        for c in rows
    ]
    other_language = sorted({c.language for c in rows if c.language and c.language != language})
    # A reference `tune` wrote is decoded in the language it was tuned for, as an app given it
    # would be. One with no tune record (the Hub's own checkpoint, say) was tuned for no language:
    # each row is decoded with its own language's prompt, a row without a language with
    # `language`'s. Which one the conversion's checkpoint was is recorded in its convert.json
    # ("decode"), so a copy of the reference that left its litetune.json behind decodes the same
    # way; a record from before it ("decode" absent) is read by the reference given.
    policy = record.get("decode") or stt_dataset.decode_policy(trecord)
    manifest["decode"] = policy
    if policy == stt_dataset.DECODE_PER_ROW:
        prompts = {lang: special_ids(candidate_dir, lang)["prompt"] for lang in other_language}
        for row in clip_rows:
            if row["language"] in prompts:
                row["prompt"] = prompts[row["language"]]
        manifest["row_languages"] = sorted({row["language"] for row in clip_rows})
    elif other_language:
        limitations.append(
            f"held-out rows in {', '.join(other_language)} are decoded with the prompt of "
            f"{language!r}, the language the checkpoint was tuned for, as an app given it would"
        )
    if litert:
        if request.backend not in BACKENDS:
            raise SttVerifyError(f"--backend {request.backend}: a LiteRT file runs on cpu or gpu")
        env = envs.EXPORT
        source = LITERT_SCRIPT
        # The script reads a "container" and runs its graph section, or runs the "graph".
        spec: dict[str, Any] = {
            ("container" if fmt == "litertlm" else "graph"): str(folder / FILE_NAMES[str(fmt)]),
            "folder": str(folder),
            "backend": request.backend,
            "threads": request.threads or 4,
        }
    elif fmt == "onnx":
        cfg = json.loads((folder / "genai_config.json").read_text(encoding="utf-8"))
        options = ((cfg.get("model") or {}).get("decoder") or {}).get("session_options") or {}
        provider = next(
            (
                next(iter(p))
                for p in options.get("provider_options") or []
                if isinstance(p, dict) and p
            ),
            "cpu",
        )
        if provider not in ONNX_ENVS:
            raise SttVerifyError(f"{folder}: genai_config.json names the provider {provider!r}")
        wanted = ONNX_ENVS.get(provider)
        if wanted != request.backend:
            raise SttVerifyError(
                f"--backend {request.backend}: {folder} is built for {provider}, which runs with "
                f"--backend {wanted}"
            )
        env = {
            "cpu": envs.ONNX_RUNTIME,
            "cuda": envs.ONNX_RUNTIME_CUDA,
            "webgpu": envs.ONNX_RUNTIME_WEBGPU,
        }[provider]
        source = ONNX_SCRIPT
        if provider != "cpu":
            limitations.append(
                f"the folder ran with the {provider} provider its genai_config.json names; "
                "verify does not read which provider each node of the graph ran on"
            )
        if request.threads:
            limitations.append(
                "--threads sets the reference's CPU threads only; onnxruntime-genai chooses "
                "the candidate's"
            )
        tokenizer = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
        names = {int(t["id"]): t["content"] for t in tokenizer.get("added_tokens", [])}
        spec = {
            "folder": str(folder),
            "provider": provider,
            "prompt_text": "".join(names[i] for i in ids["prompt"]),
        }
        for row in clip_rows:
            if "prompt" in row:
                row["prompt_text"] = "".join(names[i] for i in row["prompt"])
    else:
        raise SttVerifyError(f"{folder}: convert.json names format {fmt!r}")
    spec.update(rows=clip_rows, ids=ids)

    work = Path(tempfile.mkdtemp(prefix="litetune-stt-verify-"))
    try:
        env_check = add(environment_check(env, True, events, CANDIDATE_ENV_CHECK))
        if env_check.outcome != Outcome.PASSED:
            return finish("failed_harness")
        events.note(f"decoding {len(rows)} clips with {folder} on {request.backend}")
        started = time.perf_counter()
        # onnxruntime-genai-cuda opens libcublasLt.so.13 by name, from the nvidia-* wheels in its
        # environment only when LD_LIBRARY_PATH names them (`onnx_verify.cuda_library_path`).
        library_path = onnx_verify.cuda_library_path(env) if env is envs.ONNX_RUNTIME_CUDA else None
        cand, proc, failed = _run_script(
            env, work, "candidate", source, spec, request.timeout_s, library_path
        )
        if failed or proc is None or proc.returncode != 0 or cand.get("stage") != "done":
            why = (
                failed
                or cand.get("refused")
                or _tail((proc.stderr if proc else "") or "")
                or _exit_detail(proc)
            )
            add(Check.unchecked(CANDIDATE_CHECK, f"the candidate did not decode the rows: {why}"))
            return finish("failed_harness")
        manifest["runtime"] = cand.get("runtime")
        runtime = cand.get("runtime") or {}
        if fmt == "litertlm":
            # The container itself, under convert's rules; its graph is the one convert wrote.
            found = dict(cand.get("container") or {})
            found["graph_same"] = bool(found.get("graph_sha256")) and found.get("graph_sha256") == (
                entry or {}
            ).get("graph_sha256")
            manifest["container"] = found
            container = _container_check(folder.name, found)
            add(container)
            if container.outcome != Outcome.PASSED:
                return finish("failed_harness")
        elif fmt == "tflite":
            # The bare file under convert's rules; its bytes are the graph convert wrote.
            found = dict(cand.get("graph") or {})
            found["graph_same"] = bool(found.get("graph_sha256")) and found.get("graph_sha256") == (
                entry or {}
            ).get("graph_sha256")
            manifest["graph"] = found
            graph = _graph_check(folder.name, found)
            add(graph)
            if graph.outcome != Outcome.PASSED:
                return finish("failed_harness")
        if litert and request.backend != "cpu" and runtime.get("fully_accelerated") is not True:
            add(
                Check.unchecked(
                    CANDIDATE_CHECK,
                    f"LiteRT compiled {folder} for {request.backend} and reports it not fully "
                    f"accelerated (is_fully_accelerated {runtime.get('fully_accelerated')!r}): "
                    "some of it ran elsewhere, which is not the run asked for",
                )
            )
            return finish("failed_harness")
        add(
            Check.passed(
                CANDIDATE_CHECK,
                f"{len(cand['rows'])} clips in {time.perf_counter() - started:.0f} s",
                observed=cand.get("runtime"),
            )
        )

        sides: list[dict[str, Any]] = [{"name": "reference", "model": reference}]
        if not tuned.is_dir() and isinstance(record.get("revision"), str):
            # A Hub id: decoded at the commit the file was converted from, not today's main.
            sides[0]["revision"] = record["revision"]
        if request.with_base:
            base = (trecord or {}).get("base_model")
            if not isinstance(base, str):
                limitations.append("--with-base: the reference records no base model; not decoded")
            else:
                sides.append(
                    {
                        "name": "base",
                        "model": base,
                        "revision": (trecord or {}).get("base_revision"),
                    }
                )
        ref_env = envs.TRAIN
        env_check = add(environment_check(ref_env, True, events, REFERENCE_ENV_CHECK))
        if env_check.outcome != Outcome.PASSED:
            return finish("failed_harness")
        rspec = {
            "tokenizer": reference,
            "rows": clip_rows,
            "ids": ids,
            "threads": request.threads,
            "sides": sides,
            "decode": {k: v["ids"] for k, v in cand["rows"].items()},
        }
        ref, proc, failed = _run_script(
            ref_env, work, "reference", REFERENCE_SCRIPT, rspec, request.timeout_s
        )
        if failed or proc is None or proc.returncode != 0 or ref.get("stage") != "done":
            why = failed or _tail((proc.stderr if proc else "") or "") or _exit_detail(proc)
            add(Check.unchecked(REFERENCE_CHECK, f"the reference did not decode the rows: {why}"))
            return finish("failed_harness")
        add(Check.passed(REFERENCE_CHECK, f"{len(rows)} clips decoded by {reference} in float32"))
    finally:
        for path in sorted(work.iterdir()):
            path.unlink()
        work.rmdir()

    # -- the score -------------------------------------------------------------------------------
    texts = ref.get("texts") or {}
    missing = [
        c.id
        for c in rows
        if c.id not in texts
        or c.id not in cand["rows"]
        or c.id not in (ref.get("sides") or {}).get("reference", {})
    ]
    if missing:
        add(
            Check.unchecked(
                REFERENCE_CHECK,
                f"{len(missing)} clip(s) came back without a transcription, first {missing[0]!r}",
            )
        )
        return finish("failed_harness")
    per_row = []
    scored: dict[str, list[stt_dataset.RowScore]] = {"reference": [], "candidate": [], "base": []}
    for c in rows:
        r = ref["sides"]["reference"][c.id]
        k = cand["rows"][c.id]
        entry = {
            "id": c.id,
            "target": c.text,
            "reference": r["text"],
            "candidate": texts[c.id],
            "same_ids": r["ids"] == k["ids"],
            "capped": {"reference": r["capped"], "candidate": k["capped"]},
        }
        scored["reference"].append(stt_dataset.score(c.text, r["text"]))
        scored["candidate"].append(stt_dataset.score(c.text, entry["candidate"]))
        if "base" in ref["sides"]:
            b = ref["sides"]["base"][c.id]
            entry["base"] = b["text"]
            scored["base"].append(stt_dataset.score(c.text, b["text"]))
        per_row.append(entry)
    metrics = {name: side_metrics(s) for name, s in scored.items() if s}
    note = _capped_note(per_row)
    if note is not None:
        limitations.append(note)
    metrics["candidate"]["rows_identical_to_reference"] = sum(e["same_ids"] for e in per_row)
    manifest["metrics"] = metrics
    cost = stt_dataset.paired_difference(
        [s.word_errors for s in scored["reference"]],
        [s.word_errors for s in scored["candidate"]],
        [s.words for s in scored["reference"]],
    )
    cer = stt_dataset.paired_difference(
        [s.char_errors for s in scored["reference"]],
        [s.char_errors for s in scored["candidate"]],
        [s.chars for s in scored["reference"]],
    )
    if scored["base"]:
        gain = stt_dataset.paired_difference(
            [s.word_errors for s in scored["base"]],
            [s.word_errors for s in scored["reference"]],
            [s.words for s in scored["reference"]],
        )
        if gain is not None:
            shown = gain.as_dict()
            manifest["tuning_gain"] = {
                "base_wer": shown.pop("reference"),
                "tuned_wer": shown.pop("candidate"),
                **shown,
            }
    if cost is None:
        add(Check.unchecked(GATE_CHECK, "the held-out targets hold no words"))
        return finish("unmeasured")
    manifest["conversion_cost"] = cost.as_dict()
    manifest["conversion_cost_cer"] = cer.as_dict() if cer else None
    if request.dump_rows is not None:
        text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in per_row)
        try:
            # "x": a file (or a link) that appeared at the path while verify ran is not written
            # over.
            with open(request.dump_rows, "x", encoding="utf-8") as f:
                f.write(text)
            manifest["rows_file"] = {
                "written": True,
                "path": str(Path(request.dump_rows).absolute()),
                "rows": len(per_row),
            }
        except OSError as exc:
            # The measurement is done; the file that could not be written is named.
            reason = f"{type(exc).__name__}: {exc}"
            manifest["rows_file"] = verify_rows.not_written(request.dump_rows, reason)
            limitations.append(f"{verify_rows.FLAG}: the rows file was not written: {reason}")
    if cost.resolved_worse:
        limitations.append(
            f"{COST_RESOLVED}: {folder} loses {cost.difference:.4f} WER "
            f"([{cost.low:+.4f}, {cost.high:+.4f}] at 95 %, n={cost.rows}, "
            f"{cost.rows_differing} clips with a different word error count) — not a drop-in "
            "replacement"
        )
    status, check, entry = gate(cost, request.max_conversion_cost)
    manifest["gate"] = entry
    if check is not None:
        add(check)
    return finish(status)


def summarise(manifest: Mapping[str, Any]) -> list[str]:
    from litetune.metrics import warning_lines

    lines = [f"status: {manifest.get('status')}", *warning_lines(manifest.get("limitations"))]
    metrics = manifest.get("metrics") or {}
    fmt = manifest.get("format")
    for name in ("base", "reference", "candidate"):
        m = metrics.get(name)
        if m:
            # The candidate is named by its format: a .litertlm, a bare .tflite or an ONNX folder.
            label = f"{name} ({fmt})" if name == "candidate" and fmt else name
            lines.append(f"  {label}: WER {m['wer']:.4f}, CER {m['cer']:.4f} on {m['rows']} clips")
    cost = manifest.get("conversion_cost")
    if cost:
        low, high = cost["interval_95"]
        identical = (metrics.get("candidate") or {}).get("rows_identical_to_reference")
        shown = (
            f"{cost['rows'] - identical} of {cost['rows']} clips transcribed differently"
            if isinstance(identical, int)
            else f"{cost['rows_differing']} of {cost['rows']} clips with a different error count"
        )
        lines.append(
            f"  conversion cost: WER {cost['difference']:+.4f} [{low:+.4f}, {high:+.4f}], {shown}"
        )
    gain = manifest.get("tuning_gain")
    if gain:
        low, high = gain["interval_95"]
        lines.append(
            f"  tuning: WER {gain['difference']:+.4f} [{low:+.4f}, {high:+.4f}] against the base"
        )
    for c in manifest.get("checks") or []:
        if c.get("outcome") != "passed":
            lines.append(f"  {c.get('outcome')}: {c.get('name')}: {c.get('detail')}")
    for text in manifest.get("limitations") or []:
        if not str(text).startswith(COST_RESOLVED):
            lines.append(f"  note: {text}")
    return lines


def is_stt_run(model: str | Path, reference: str | None) -> bool:
    return (
        stt_dataset.is_stt_litert_folder(model)
        or stt_dataset.is_stt_onnx_folder(model)
        or (reference is not None and stt_dataset.is_stt_model(reference))
    )
