"""`verify` of a folder onnxruntime-genai loads (`onnx_convert`): the candidate side.

The candidate runs where an app runs the folder: onnxruntime-genai 0.20.0's Python runtime on the
CPU (`envs.ONNX_RUNTIME`). Each prompt is rendered and encoded the way an app does it --
`og.Tokenizer.apply_chat_template` over one user message, then `encode` -- and its ids are
appended to a generator set to greedy decoding with `repetition_penalty` 1.0, which is what the
float reference does with the checkpoint's own settings left out (`evaluate.
greedy_generation_config`). Everything else -- the reference, the scorer, liveness, the paired
interval, the gates and the rows file -- is verify's, unchanged.

Three choices, each measured on 2026-12-06 with onnxruntime-genai 0.20.0:

- **max_length.** Gemma 3 refuses a KV capacity below its 512-token sliding window
  (`sliding_window_cache: KV cache capacity (303) must be at least local_window_size (512)`), so
  the generator gets `max(prompt + max_tokens, MIN_MAX_LENGTH, window)` and the token cap is
  enforced in the loop. 600 of 600 rows were identical to the reference on gemma-3-270m-it and
  Qwen2.5-0.5B-Instruct fp32 exports run this way.
- **Decoding the ids.** `og.Tokenizer.decode` drops special tokens: the ids `[236812, 106]` of a
  Gemma 3 reply decode to `4` there, and to `4<end_of_turn>` through transformers with
  `skip_special_tokens=False`, which is how the reference decodes (`evaluate.py`'s generation
  script); `<pad>` comes back as U+FFFD. Liveness reads both the terminator and a leaked pad, so
  the candidate's ids are decoded with `tokenizers` from the folder's own tokenizer.json, special
  tokens kept, which gave transformers' text on the same ids. The text is therefore not what an
  app displays through `og.Tokenizer.decode`; it is the generated ids, spelled the way the
  reference's are.
- **Stopping.** The generator stops at the eos ids in genai_config.json, and the stop token is
  part of the ids decoded, as the reference's `generate` keeps it.
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litetune import envs
from litetune.evaluate import (
    BACKEND_OBSERVED,
    GENERATION_SETTINGS_NOT_APPLIED,
    GREEDY,
    DecodeConfig,
    Generation,
    assemble_generations,
    read_jsonl_results,
    salvage_after_kill,
)
from litetune.events import EventStream
from litetune.onnx_convert import GENAI_CONFIG
from litetune.prompt_mode import PromptMode
from litetune.rendering import (
    _REFERENCE_SCRIPT,
    RenderingComparison,
    RenderingProbe,
    compare_renderings,
)

logger = logging.getLogger(__name__)

ENGINE = "onnxruntime-genai"
SCRIPT_NAME = "onnx_runtime.py"
RUNTIME_VERSION = "0.20.0"
# The generator's KV capacity floor, as the 2026-12-06 measurement ran it (module docstring).
MIN_MAX_LENGTH = 1024
# What the generator is set to on every row, besides max_length.
SEARCH_SET: dict[str, Any] = {"do_sample": False, "repetition_penalty": 1.0}
# Settings in genai_config.json's search block that act only when sampling.
SAMPLING_ONLY = ("top_k", "top_p", "temperature")

BACKEND_REFUSAL = (
    "--backend {backend}: an ONNX folder is measured on onnxruntime-genai's CPU, the one "
    "execution provider `convert --format onnx` builds for; drop --backend"
)
DECISION_REFUSAL = (
    "an ONNX folder is measured by generation: option scoring of a decision checkpoint, "
    "--calibration, --float-twin, --lora-file, --engine-rows and --threads have no ONNX runtime "
    "side here"
)
EMBEDDING_REFUSAL = (
    "--model is an ONNX folder of a generation model; {why}. The embedding path does not read "
    "ONNX"
)
TOOLS_REFUSAL = (
    "an ONNX folder is measured on text: {why}, and onnxruntime-genai 0.20.0's template engine "
    "failed on a template given tools (FunctionGemma's, measured 2026-12-06), so no tool path "
    "is measured on ONNX"
)
PICTURES_REFUSAL = (
    "an ONNX folder is measured on text: the held-out rows carry pictures, and "
    "`convert --format onnx` builds no vision encoder"
)
PROMPT_MODE_REFUSAL = (
    "an ONNX folder renders every prompt through its chat template, as an app's "
    "apply_chat_template does; the prompt mode here is {mode}, which that path does not send"
)


def settings_not_applied(search: Mapping[str, Any] | None) -> dict[str, Any]:
    """The genai_config.json search settings an app would get that this greedy run did not
    apply: those that differ from `SEARCH_SET`, and the sampling ones when it samples."""
    if not isinstance(search, Mapping):
        return {}
    out = {k: search[k] for k, v in SEARCH_SET.items() if k in search and search[k] != v}
    if search.get("do_sample") is True:
        out.update({k: search[k] for k in SAMPLING_ONLY if k in search})
    return out


def _count(rows: Sequence[Mapping[str, Any]], key: str) -> int:
    return sum(int(r.get(key) or 0) for r in rows)


def read_row_stats(path: Path) -> dict[str, Any]:
    """How the rows the script wrote stopped, and how many tokens they held."""
    rows: list[Mapping[str, Any]] = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and "stop" in row:
                rows.append(row)
    stops: dict[str, int] = {}
    for row in rows:
        stops[str(row["stop"])] = stops.get(str(row["stop"]), 0) + 1
    return {
        "rows": len(rows),
        "stops": stops,
        "prompt_tokens": _count(rows, "prompt_tokens"),
        "generated_tokens": _count(rows, "generated_tokens"),
        "per_row": [
            {k: row.get(k) for k in ("index", "stop", "prompt_tokens", "generated_tokens")}
            for row in rows
        ],
    }


@dataclass
class OnnxTextBackend:
    """The candidate: onnxruntime-genai's Python runtime on the folder, one process per split."""

    folder: Path
    decode: DecodeConfig = GREEDY
    env: envs.StageEnv = envs.ONNX_RUNTIME
    auto_provision: bool = True
    # The budget one prompt gets; the split gets the sum, as `LiteRtLmBackend`'s does.
    timeout_s: int = 300
    report: dict[str, Any] | None = field(default=None, init=False)
    stats: dict[str, Any] | None = field(default=None, init=False)

    name = ENGINE
    # Greedy decoding, repetition_penalty 1.0 and the token cap reach the runtime on every row.
    decode_enforced = True
    # The CPU is asked for by building the folder for it; nothing reads a device back.
    backend_observed = False
    scores_structurally = False

    @property
    def prompt_mode(self) -> PromptMode:
        return PromptMode.RUNTIME_RENDERED

    @property
    def model_ref(self) -> str:
        return str(self.folder)

    @property
    def runtime_version(self) -> str | None:
        versions = (self.report or {}).get("versions")
        value = versions.get("onnxruntime-genai") if isinstance(versions, dict) else None
        return value if isinstance(value, str) else None

    def describe(self) -> dict[str, Any]:
        report = self.report or {}
        search = report.get("genai_search")
        return {
            "engine": ENGINE,
            "backend": "cpu",
            BACKEND_OBSERVED: self.backend_observed,
            "backend_vocabulary": "onnxruntime execution provider",
            "runtime_version": self.runtime_version,
            "versions": report.get("versions"),
            "requirements": envs.shown_requirements(self.env.requirements),
            "transport": "onnxruntime_genai python api, one process per split",
            "rendering": "og.Tokenizer.apply_chat_template, then og.Tokenizer.encode",
            "decoder": report.get("decoder"),
            "search_set": {
                **SEARCH_SET,
                "max_length": f"max(prompt + max_tokens, {MIN_MAX_LENGTH}, sliding window)",
            },
            "genai_search": search,
            GENERATION_SETTINGS_NOT_APPLIED: settings_not_applied(search) if report else None,
            "eos_token_id": report.get("eos_token_id"),
            "max_length_floor": report.get("max_length_floor"),
            "stops": (self.stats or {}).get("stops"),
            "prompt_tokens": (self.stats or {}).get("prompt_tokens"),
            "generated_tokens": (self.stats or {}).get("generated_tokens"),
            "per_row": (self.stats or {}).get("per_row"),
            "prompt_mode": self.prompt_mode.value,
            "prompt_mode_declared": True,
            "decode_declared": self.decode.as_dict(),
            "decode_passed_to_runtime": self.decode_enforced,
        }

    def _ensure_env(self, events: EventStream | None) -> str | None:
        if not self.auto_provision:
            return (
                None
                if self.env.ready
                else f"environment {self.env.name!r} {self.env.unready_detail}"
            )
        try:
            self.env.provision(events=events)
        except (RuntimeError, OSError) as exc:
            logger.exception("could not provision environment %r", self.env.name)
            return f"environment {self.env.name!r} unavailable: {exc}"
        return None

    def generate(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> list[Generation]:
        self.report, self.stats = None, None
        blocked = self._ensure_env(events)
        if blocked is not None:
            return [Generation(i, p, harness_error=blocked) for i, p in enumerate(prompts)]
        if not prompts:
            return []
        with tempfile.TemporaryDirectory(prefix="litetune-onnx-") as tmp:
            work = Path(tmp)
            script, spec, results, report = (
                work / SCRIPT_NAME,
                work / "spec.json",
                work / "generations.jsonl",
                work / "report.json",
            )
            script.write_text(RUNTIME_SCRIPT, encoding="utf-8")
            spec.write_text(
                json.dumps(
                    {
                        "mode": "generate",
                        "folder": str(self.folder),
                        "prompts": list(prompts),
                        "max_tokens": self.decode.max_tokens,
                        "min_max_length": MIN_MAX_LENGTH,
                        "search": SEARCH_SET,
                        "out": str(results),
                        "report": str(report),
                    }
                ),
                encoding="utf-8",
            )
            if events:
                events.note(
                    f"{ENGINE}: generating {len(prompts)} completions on the cpu",
                    backend=ENGINE,
                    total=len(prompts),
                )
            budget = self.timeout_s * len(prompts)
            try:
                proc = self.env.run(["python", str(script), str(spec)], timeout=budget)
            except subprocess.TimeoutExpired as expired:
                texts, faults = read_jsonl_results(results)
                self.report, self.stats = _read_report(report), read_row_stats(results)
                killed = expired.stderr or ""
                if isinstance(killed, bytes):
                    killed = killed.decode("utf-8", "surrogateescape")
                reason = f"no result after {budget}s on onnxruntime-genai's cpu (timeout)"
                return salvage_after_kill(prompts, texts, faults, killed[-2000:], reason)
            except OSError as exc:
                logger.exception("could not start the onnxruntime-genai generation script")
                reason = f"{type(exc).__name__}: {exc}"
                return [Generation(i, p, harness_error=reason) for i, p in enumerate(prompts)]
            texts, faults = read_jsonl_results(results)
            self.report, self.stats = _read_report(report), read_row_stats(results)
        return assemble_generations(prompts, texts, proc, faults)


def _read_report(path: Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


@dataclass
class OnnxRenderingProbe(RenderingProbe):
    """The rendering check with onnxruntime-genai as the runtime side: each prompt rendered by
    `og.Tokenizer.apply_chat_template` and encoded by `og.Tokenizer.encode`, which are the ids
    the candidate appends, against the reference's ids from transformers. No prefill count is
    taken: the ids compared are the ones the generator is given, with nothing added after."""

    runtime_env: envs.StageEnv = envs.ONNX_RUNTIME

    def observe(
        self, prompts: Sequence[str], events: EventStream | None = None
    ) -> RenderingComparison:
        runtime_rows, _ = self._run(
            self.runtime_env,
            RUNTIME_SCRIPT,
            {"mode": "render", "folder": str(self.model), "prompts": list(prompts)},
            events,
        )
        reference_rows, _ = self._run(
            self.reference_env,
            _REFERENCE_SCRIPT,
            {"model": self.reference, "prompts": list(prompts), "tools": None},
            events,
        )
        return compare_renderings(prompts, runtime_rows, reference_rows, prefill_sent=0)


def eos_limitation(folder: Path, reference: str) -> str | None:
    """Say so when the folder stops on other ids than the reference's generation config names.

    Read from the two files, both local: genai_config.json's `model.eos_token_id` and the
    reference checkpoint's generation_config.json, which the reference's `generate` keeps
    (`evaluate.KEPT_GENERATION_SETTINGS`)."""

    def ids(value: Any) -> set[int] | None:
        if isinstance(value, int) and not isinstance(value, bool):
            return {value}
        if isinstance(value, list) and all(isinstance(v, int) for v in value):
            return set(value)
        return None

    try:
        config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
        generation = json.loads(
            (Path(reference) / "generation_config.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    ours = (
        ids((config.get("model") or {}).get("eos_token_id")) if isinstance(config, dict) else None
    )
    theirs = ids(generation.get("eos_token_id")) if isinstance(generation, dict) else None
    if ours is None or theirs is None or ours == theirs:
        return None
    return (
        f"the folder stops on eos ids {sorted(ours)} (genai_config.json) and the reference on "
        f"{sorted(theirs)} (its generation_config.json), so a reply can end at a different token "
        "on each side for a reason that is not the conversion"
    )


def limitations(backend: OnnxTextBackend, reference: str) -> list[str]:
    """What an ONNX candidate's number holds that its score does not show."""
    out: list[str] = []
    ran = backend.runtime_version
    if ran is None:
        out.append(
            "the candidate's runtime did not report which onnxruntime-genai it was, so which "
            f"runtime produced these numbers is not recorded; {RUNTIME_VERSION} was pinned"
        )
    elif ran != RUNTIME_VERSION:
        out.append(
            f"the candidate ran on onnxruntime-genai {ran}, not the pinned {RUNTIME_VERSION}, so "
            f"these numbers are {ran}'s"
        )
    left = settings_not_applied((backend.report or {}).get("genai_search"))
    if left:
        shown = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(left.items()))
        out.append(
            "the candidate decoded greedily with repetition_penalty 1.0, not with these "
            f"settings from the folder's genai_config.json, which an app reads: {shown}. An app "
            "that honours them does not get the replies measured here"
        )
    said = eos_limitation(backend.folder, reference)
    if said:
        out.append(said)
    out.append(
        "the candidate's text is its generated ids decoded by `tokenizers` from the folder's "
        "tokenizer.json with special tokens kept, as the reference's are; an app that decodes "
        "with og.Tokenizer.decode does not get the special tokens (measured 2026-12-06: the ids "
        "of `4<end_of_turn>` decode to `4` there)"
    )
    return out


# Runs inside envs.ONNX_RUNTIME. Spec:
#   {"mode": "render", "folder", "prompts", "out"}: writes a JSON list of
#     {"index", "rendered", "ids"} (or "render_error") -- `rendering.compare_renderings` rows;
#   {"mode": "generate", "folder", "prompts", "max_tokens", "min_max_length", "search", "out",
#    "report"}: writes JSONL {"index", "text", "stop", "prompt_tokens", "generated_tokens"} or
#     {"index", "error"}, flushed per row, and the run report.
# Its top level imports the standard library only, so tests run it against a fake
# `onnxruntime_genai` and `tokenizers` on PYTHONPATH.
RUNTIME_SCRIPT = r'''
"""onnxruntime-genai on an ONNX folder: render, or render and generate, each prompt."""
import importlib.metadata
import json
import sys
import traceback
from pathlib import Path

VERSIONED = ("onnxruntime-genai", "onnxruntime", "tokenizers", "numpy")


def versions():
    out = {}
    for name in VERSIONED:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def render(tok, prompt):
    """The app's path: one user message through the folder's template, then encode."""
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(json.dumps(messages), add_generation_prompt=True)
    return text, [int(i) for i in tok.encode(text)]


def eos_ids(config):
    value = (config.get("model") or {}).get("eos_token_id")
    if isinstance(value, int):
        return [value]
    return [int(v) for v in value or []]


def window_of(config):
    window = ((config.get("model") or {}).get("decoder") or {}).get("sliding_window") or {}
    return int(window.get("window_size") or 0)


def max_length(prompt_tokens, max_tokens, floor):
    return max(prompt_tokens + max_tokens, floor)


def stop_of(ids, eos, cap):
    if ids and ids[-1] in eos:
        return "eos"
    if len(ids) >= cap:
        return "max_tokens"
    return "runtime_done"


def write_report(spec, report):
    Path(spec["report"]).write_text(json.dumps(report), encoding="utf-8")


def run_render(spec, og):
    model = og.Model(spec["folder"])
    tok = og.Tokenizer(model)
    rows = []
    for index, prompt in enumerate(spec["prompts"]):
        try:
            text, ids = render(tok, prompt)
            rows.append({"index": index, "rendered": text, "ids": ids})
        except Exception as exc:
            rows.append({"index": index, "rendered": "", "ids": [],
                         "render_error": f"{type(exc).__name__}: {exc}"})
    Path(spec["out"]).write_text(json.dumps(rows), encoding="utf-8")


def run_generate(spec, og):
    import numpy as np
    import tokenizers

    folder = Path(spec["folder"])
    config = json.loads((folder / "genai_config.json").read_text(encoding="utf-8"))
    eos = eos_ids(config)
    floor = max(int(spec["min_max_length"]), window_of(config))
    cap = int(spec["max_tokens"])
    report = {
        "versions": versions(),
        "genai_search": config.get("search"),
        "eos_token_id": eos,
        "max_length_floor": floor,
        "decoder": "tokenizers.Tokenizer.from_file(tokenizer.json).decode("
                   "skip_special_tokens=False)",
    }
    write_report(spec, report)
    model = og.Model(str(folder))
    tok = og.Tokenizer(model)
    decoder = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
    with open(spec["out"], "w", encoding="utf-8") as sink:
        for index, prompt in enumerate(spec["prompts"]):
            try:
                _, ids = render(tok, prompt)
                params = og.GeneratorParams(model)
                params.set_search_options(
                    **spec["search"], max_length=max_length(len(ids), cap, floor), batch_size=1
                )
                generator = og.Generator(model, params)
                generator.append_tokens(np.array(ids, dtype=np.int32))
                out = []
                while not generator.is_done() and len(out) < cap:
                    generator.generate_next_token()
                    out.append(int(generator.get_next_tokens()[0]))
                del generator
                row = {
                    "index": index,
                    "text": decoder.decode(out, skip_special_tokens=False),
                    "stop": stop_of(out, eos, cap),
                    "prompt_tokens": len(ids),
                    "generated_tokens": len(out),
                }
            except Exception as exc:
                row = {"index": index, "error": f"{type(exc).__name__}: {exc}"}
            sink.write(json.dumps(row) + "\n")
            sink.flush()


def main(spec):
    import onnxruntime_genai as og

    if spec["mode"] == "render":
        run_render(spec, og)
    else:
        run_generate(spec, og)
    return 0


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        sys.exit(main(spec))
    except Exception:
        traceback.print_exc()
        sys.exit(3)
'''
