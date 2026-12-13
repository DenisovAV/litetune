"""GPTQ for `convert litertlm`'s block-32 int4 recipes, and the check that the bundle holds it.

Round-to-nearest block-32 int4 cost a tuned gemma-3-270m-it 0.430 exact match on banking77 and
a tuned Qwen3-0.6B 0.043 (MEASUREMENTS.md, "int4 by GPTQ"). The same files with GPTQ's
integers in place of rounded ones measured within noise of the float twin. So for the block-32
int4 recipes (`int4`, which stands for `dynamic_wi4b32_afp32`, and `dynamic_wi4b32_emb8_afp32`)
`convert` now:

1. picks calibration rows (`calibration_source`): `--calibration-data` when given, else the
   training split `tune` recorded beside the checkpoint (`<output>/tune.json`, `request.data`);
2. runs GPTQ in torch inside the export environment (`GPTQ_SCRIPT`, arithmetic in
   `gptq_core`), layer by layer, on the grid ai-edge-quantizer's blockwise int4 stores, and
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

Where GPTQ cannot run the recipe is exported as before, by rounding to nearest, and the report
says why (`Int4Weights.reason`): no calibration rows anywhere; fewer than `MIN_ROWS` usable
ones; a checkpoint trained on pictures or audio, whose encoders the readback rules would also
reach; a checkpoint that does not load as a causal language model; a fully connected weight
whose input width is not a multiple of 32; a GPTQ step that fails; a readback
export that fails. Single layers GPTQ has no input statistics for (never reached by the
calibration rows, or outside the decoder stack) are rounded to nearest on the same grid and
named in the report.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litetune import envs, models
from litetune.prompt_mode import RENDERING_SOURCE, PromptMode

logger = logging.getLogger(__name__)

GPTQ = "gptq"
ROUND_TO_NEAREST = "round_to_nearest"

# Beside the recipes' directories in the output directory; the leading underscore is one a
# recipe's directory name cannot start with (`export._RECIPE_NAME_RE`).
WORK_DIR_NAME = "_litetune-int4-gptq"
CHECKPOINT_DIR_NAME = "checkpoint"
REPORT_NAME = "gptq.json"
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
        except (OSError, ValueError) as exc:
            said.append(f"{path} could not be read: {exc}")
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
        return None, f"{path} records the training split {data}, which is not on this machine"
    return None, f"{records[0][0]} records no training data"


def calibration_source(
    model: str, given: Path | None, *, self_generated: bool = False
) -> CalibrationSource:
    """`--calibration-data` when given, else the split `tune` recorded, else -- with
    `self_generated` -- rows the model writes itself, else none.

    The flag wins because a caller who names a file has a reason; the record is the default
    for the common case, a checkpoint `tune` wrote on the machine that converts it.
    """
    if given is not None:
        return CalibrationSource(given.absolute(), FROM_FLAG, f"{FROM_FLAG} {given}")
    path, detail = _recorded_split(Path(model))
    if path is not None:
        return CalibrationSource(path, FROM_TUNE, detail)
    if self_generated:
        return CalibrationSource(
            None,
            SELF_GENERATED,
            f"no {FROM_FLAG}, and {detail}: {CALIBRATION_ROWS} rows the model writes itself, "
            "a user turn sampled where its chat template opens one and its reply",
        )
    return CalibrationSource(None, None, f"no {FROM_FLAG}, and {detail}")


def rendering_of(model: str, prompt_mode: str | None) -> dict[str, Any]:
    """How training rendered a row, for the GPTQ step to render its rows the same way.

    From `tune`'s config beside the checkpoint: the prompt mode, the tool declarations the
    template was given and the call probe (`tune.build_examples`). Without it, the mode the
    checkpoint's `litetune.json` records and no declarations; with no mode at all the step
    uses the chat template when the tokenizer has one.
    """
    records, _ = _tune_records(Path(model))
    config = next((r for p, r in records if p.name == TRAIN_CONFIG), None)
    if config is not None and config.get("prompt_mode") in [m.value for m in PromptMode]:
        return {
            "runtime_rendered": config["prompt_mode"] == PromptMode.RUNTIME_RENDERED.value,
            "tools": config.get("tools"),
            "call_probe": config.get("call_probe"),
            "source": TRAIN_CONFIG,
        }
    if prompt_mode in [m.value for m in PromptMode]:
        return {
            "runtime_rendered": prompt_mode == PromptMode.RUNTIME_RENDERED.value,
            "tools": None,
            "call_probe": None,
            "source": models.PROVENANCE_NAME,
        }
    return {"runtime_rendered": None, "tools": None, "call_probe": None, "source": None}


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

    @property
    def gptq(self) -> bool:
        return self.method == GPTQ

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
            "peak_rss_bytes": report.get("peak_rss_bytes"),
            "layers_gptq": report.get("layers_gptq"),
            "layers_rounded": report.get("layers_rounded"),
            "head": report.get("head"),
            "repaired_blocks": report.get("repaired_blocks"),
            # Rows the model wrote itself: how many were asked and kept, and where they are.
            "generated": report.get("generated"),
            "weighted_error": report.get("weighted_error"),
            "returncode": self.returncode,
            "stderr_tail": self.stderr_tail or None,
        }


def rounded_limitation(reason: str) -> str:
    """What a report says when a block-32 int4 recipe's weights were rounded to nearest."""
    return (
        f"int4 weights were rounded to nearest, not computed by GPTQ: {reason}. Rounded "
        "block-32 int4 cost a tuned gemma-3-270m-it 0.430 exact match on banking77 "
        "(MEASUREMENTS.md, int4 by GPTQ)"
    )


def rounded(reason: str, calibration: CalibrationSource | None = None) -> Int4Weights:
    return Int4Weights(method=ROUND_TO_NEAREST, reason=reason, calibration=calibration)


def skip_reason(*, images: bool, audio: bool) -> str | None:
    """A checkpoint the GPTQ step is not for, before anything runs."""
    if images or audio:
        media = "pictures" if images else "audio"
        return (
            f"the checkpoint was trained on {media}; its encoder is exported beside the language "
            "model and the readback rules would reach its weights too, which GPTQ did not put "
            "on the grid"
        )
    return None


def _last_line(text: str) -> str:
    return next((ln for ln in reversed(text.splitlines()) if ln.strip()), "no stderr")


def gptq_script() -> str:
    """`GPTQ_SCRIPT` with training's own rendering and tokenization pasted in ahead of it."""
    from litetune.tune import EXAMPLES_SOURCE

    return (
        GPTQ_HEADER + "\nIGNORE_INDEX = -100\n" + RENDERING_SOURCE + EXAMPLES_SOURCE + GPTQ_SCRIPT
    )


def run_gptq(
    env: envs.StageEnv,
    model: str,
    source: CalibrationSource,
    work: Path,
    *,
    rendering: dict[str, Any],
    untie_head: bool,
    timeout: int,
    environ: dict[str, str] | None = None,
    keep_tied_head: bool = False,
) -> Int4Weights:
    """Run the GPTQ script in `env` on `model`; the checkpoint lands in `work/checkpoint`.

    Whatever it leaves when it does not succeed -- a checkpoint half written, one written
    before the step failed -- is removed: only a GPTQ result carries a checkpoint.
    """
    if source.path is None and source.origin != SELF_GENERATED:
        return rounded(f"no calibration rows: {source.detail}", source)
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = work / CHECKPOINT_DIR_NAME
    if checkpoint.exists():
        shutil.rmtree(checkpoint)
    shutil.copyfile(CORE_FILE, work / CORE_FILE.name)
    script = work / "litetune_gptq.py"
    script.write_text(gptq_script(), encoding="utf-8")
    spec = work / "gptq_spec.json"
    result = work / REPORT_NAME
    result.unlink(missing_ok=True)
    spec.write_text(
        json.dumps(
            {
                "model": str(model),
                "data": str(source.path) if source.path is not None else None,
                "generate": (
                    GENERATE | {"out": str(work / GENERATED_NAME)}
                    if source.origin == SELF_GENERATED
                    else None
                ),
                "out": str(checkpoint),
                "rows": CALIBRATION_ROWS,
                "min_rows": MIN_ROWS,
                "seed": SEED,
                "max_tokens": MAX_TOKENS,
                "batch": BATCH,
                "rendering": rendering,
                "untie_head": untie_head,
                "keep_tied_head": keep_tied_head,
            }
        ),
        encoding="utf-8",
    )
    weights: Int4Weights | None = None
    try:
        weights = _run(env, script, spec, result, checkpoint, source, timeout, environ)
    finally:
        if (weights is None or not weights.gptq) and checkpoint.exists():
            shutil.rmtree(checkpoint, ignore_errors=True)
    return weights


def _run(
    env: envs.StageEnv,
    script: Path,
    spec: Path,
    result: Path,
    checkpoint: Path,
    source: CalibrationSource,
    timeout: int,
    environ: dict[str, str] | None,
) -> Int4Weights:
    try:
        proc = env.run(
            ["python", str(script), str(spec), str(result)], timeout=timeout, env=environ
        )
    except subprocess.TimeoutExpired:
        return rounded(f"the GPTQ step did not finish within --timeout-s ({timeout} s)", source)
    except OSError as exc:
        return rounded(f"the GPTQ step could not be started: {exc}", source)
    stderr = proc.stderr or ""
    if proc.returncode != 0 or not result.is_file():
        logger.warning("the GPTQ step failed:\n%s", stderr[-2000:])
        weights = rounded(f"the GPTQ step exited {proc.returncode}: {_last_line(stderr)}", source)
        weights.returncode = proc.returncode
        weights.stderr_tail = stderr[-2000:]
        return weights
    try:
        report = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return rounded(f"the GPTQ step's report {result} could not be read: {exc}", source)
    if not isinstance(report, dict):
        return rounded(f"the GPTQ step's report {result} is not a JSON object", source)
    if report.get("method") != GPTQ:
        weights = rounded(str(report.get("reason") or "the GPTQ step gave no reason"), source)
        weights.report, weights.report_path, weights.returncode = report, result, 0
        return weights
    if not (checkpoint / "config.json").is_file():
        return rounded(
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


@dataclass(frozen=True)
class BundleCheck:
    """Whether the shipped bundle's int4 weights are the GPTQ step's, value for value."""

    passed: bool
    detail: str
    observed: dict[str, Any] = field(default_factory=dict)


def judge(report: dict[str, Any]) -> BundleCheck:
    """The verdict on `COMPARE_SCRIPT`'s report.

    Passes only when the bundle's fully connected weights and the GPTQ step's are the same
    set: every fully connected weight int4 in blocks of 32, each equal to a different weight
    GPTQ wrote, and every weight GPTQ wrote among them.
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
            f"(first: {other[0].get('tensor')}), where GPTQ put every one on that grid",
            summary,
        )
    if unmatched:
        first = unmatched[0]
        return BundleCheck(
            False,
            f"{len(unmatched)} of {shipped} int4 fully connected weights in the bundle equal no "
            f"weight the GPTQ step wrote that another has not already matched (first: "
            f"{first.get('tensor')}, closest {first.get('closest')}, max |diff| "
            f"{first.get('max_abs_diff')})",
            summary,
        )
    if absent:
        return BundleCheck(
            False,
            f"{len(absent)} weights the GPTQ step wrote are not in the bundle (first: "
            f"{absent[0]})",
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
        f"the bundle's {equal} int4 fully connected weights are the {equal} the GPTQ step wrote"
        if written == equal
        else f"the bundle's {equal} int4 fully connected weights hold the {written} the GPTQ "
        f"step wrote ({len(report.get('fused') or [])} of them fused by the exporter)"
    )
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
    timeout: int,
    environ: dict[str, str] | None = None,
    shared_table: bool = False,
) -> BundleCheck:
    """Run `COMPARE_SCRIPT` on `artifact` against the checkpoint `weights` wrote.

    `shared_table`: the export read the lookup back from the projection's table (the rules the
    recipe was exported with), so the check requires the bundle to store it once.

    Its own time limit; a comparison that does not finish or does not start is a failed
    check, so the bundle is set aside rather than shipped unchecked.
    """
    assert weights.checkpoint is not None
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CORE_FILE, work / CORE_FILE.name)
    script = work / "litetune_int4_compare.py"
    script.write_text(COMPARE_SCRIPT, encoding="utf-8")
    spec = work / "compare_spec.json"
    result = work / f"compare-{artifact.parent.name}.json"
    result.unlink(missing_ok=True)
    spec.write_text(
        json.dumps(
            {
                "bundle": str(artifact),
                "checkpoint": str(weights.checkpoint),
                "on_grid": list((weights.report or {}).get("on_grid") or []),
                "tied_table": (weights.report or {}).get("tied_table"),
                "shared_table": shared_table,
            }
        ),
        encoding="utf-8",
    )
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
        verdict = judge(report)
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


class Stop(Exception):
    pass


def rows_of(path):
    "The rows training reads: a prompt and a completion, both text."
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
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


def generated_rows(tok, model, torch, gen, rows, out):
    "Rows the model writes itself: a user turn sampled where its chat template opens one, then "
    "its reply to that turn. Written to `out` as JSONL, prompt and completion, as training reads."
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
                                 add_generation_prompt=True) for a in asked],
        gen["max_new_completion"],
    )
    made = [{"prompt": a, "completion": r} for a, r in zip(asked, replies) if r]
    Path(out).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in made), encoding="utf-8"
    )
    return made


def calibration_ids(tok, rows, rendering, max_tokens):
    "Each row as training tokenized it (`build_examples`), cut to `max_tokens`."
    examples, _, _, terminator = build_examples(
        tok, rows, 1 << 30, rendering["runtime_rendered"], rendering.get("tools"),
        rendering.get("call_probe"),
    )
    return [list(ids)[:max_tokens] for ids, _ in examples], terminator


def decoder_layers(model, torch):
    best = None
    for module in model.modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 1:
            linear = torch.nn.Linear
            if all(any(isinstance(m, linear) for m in child.modules()) for child in module):
                if best is None or len(module) > len(best):
                    best = module
    return best


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def main(spec_path, result_path):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))

    def rounded(reason):
        finish(result_path, method="round_to_nearest", reason=reason)

    rows = None
    if spec.get("data") is not None:
        rows = rows_of(spec["data"])
        if len(rows) < spec["min_rows"]:
            rounded(
                f"{len(rows)} usable rows (a prompt and a completion) in {spec['data']}, fewer "
                f"than {spec['min_rows']}"
            )
        random.Random(spec["seed"]).shuffle(rows)
        rows = rows[: spec["rows"]]

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(spec["seed"])
    try:
        tok = AutoTokenizer.from_pretrained(spec["model"])
        model = AutoModelForCausalLM.from_pretrained(spec["model"], dtype=torch.float32)
    except Exception as exc:  # noqa: BLE001 -- any load failure means: round to nearest
        rounded(f"the checkpoint did not load as a causal LM: {type(exc).__name__}: {exc}")
    model.eval()

    generated = None
    if rows is None:
        gen = spec["generate"]
        try:
            rows = generated_rows(tok, model, torch, gen, spec["rows"], gen["out"])
        except Exception as exc:  # noqa: BLE001 -- no rows of its own means: round to nearest
            rounded(f"the model could not write its own calibration rows: "
                    f"{type(exc).__name__}: {exc}")
        generated = {"asked": spec["rows"], "kept": len(rows), "file": gen["out"],
                     "temperature": gen["temperature"], "top_k": gen["top_k"],
                     "max_new_tokens": [gen["max_new_prompt"], gen["max_new_completion"]],
                     "seed": spec["seed"]}
        if len(rows) < spec["min_rows"]:
            rounded(f"the model wrote {len(rows)} usable rows of its own, "
                    f"fewer than {spec['min_rows']}")

    rendering = dict(spec["rendering"])
    if rendering.get("runtime_rendered") is None:
        rendering["runtime_rendered"] = bool(getattr(tok, "chat_template", None))
    if generated is not None:
        # The rows the model wrote are bare turns, written through its chat template: they are
        # calibrated as the template renders them, whatever prompt mode the checkpoint records.
        rendering["runtime_rendered"] = True
        rendering["source"] = "chat template (rows the model wrote)"
    try:
        # Training's own: prompt rendered and tokenized, completion tokenized on its own and
        # closed by the template's terminator; no length limit there, rows cut here instead.
        calib, terminator = calibration_ids(tok, rows, rendering, spec["max_tokens"])
    except Exception as exc:  # noqa: BLE001 -- rows training could not render either
        rounded(f"the calibration rows could not be rendered as training renders them: {exc}")
    calib = sorted(calib, key=len)
    tokens = sum(len(c) for c in calib)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    def batches():
        for i in range(0, len(calib), spec["batch"]):
            chunk = calib[i : i + spec["batch"]]
            width = max(len(c) for c in chunk)
            ids = torch.full((len(chunk), width), pad, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for j, c in enumerate(chunk):
                ids[j, : len(c)] = torch.tensor(c)
                mask[j, : len(c)] = 1
            yield ids, mask

    linears = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    narrow = [n for n, m in linears.items() if m.in_features % core.GROUP]
    if narrow:
        rounded(
            f"{len(narrow)} fully connected weights have an input width that is not a multiple "
            f"of {core.GROUP} (first: {narrow[0]})"
        )
    head = model.get_output_embeddings()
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
    layers = decoder_layers(model, torch)
    if layers is None:
        rounded("no stack of decoder layers was found in the checkpoint")

    state = {}
    report = {"method": "gptq", "rows": len(calib), "tokens": tokens,
              "rendering": {"runtime_rendered": rendering["runtime_rendered"],
                            "tools": bool(rendering.get("tools")),
                            "source": rendering.get("source"), "terminator": terminator},
              "torch": torch.__version__, "transformers": transformers.__version__,
              "layers_gptq": 0, "layers_rounded": [], "repaired_blocks": 0,
              "weighted_error": {"gptq": 0.0, "round_to_nearest": 0.0}, "on_grid": []}
    if generated is not None:
        report["generated"] = generated
    grid = {}  # module name -> digest of the on-grid weight

    def put(name, module, q, scales, w):
        q, changed = core.make_recoverable(q, scales, w)
        report["repaired_blocks"] += changed
        values = core.dequantize(q, scales)
        module.weight.data.copy_(torch.from_numpy(values))
        grid[name] = digest(values)

    def hessians(targets, run):
        "2/N X^T X of each target's input over the calibration tokens `run` feeds it."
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
                for ids, mask in batches():
                    state["mask"] = mask
                    try:
                        model(input_ids=ids, attention_mask=mask, use_cache=False)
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
                calls[index].append((args, dict(kwargs)))
            return hook

        hooks = [layer.register_forward_pre_hook(hook_for(i), with_kwargs=True)
                 for i, layer in enumerate(layers)]
        def stop(mod, inputs, output):
            raise Stop()
        hooks.append(layers[len(layers) - 1].register_forward_hook(stop))
        try:
            with torch.no_grad():
                for ids, mask in batches():
                    masks.append(mask)
                    try:
                        model(input_ids=ids, attention_mask=mask, use_cache=False)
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
        return calls, masks

    def quantise_group(names, h):
        "GPTQ for weights that read one input: one Hessian, one inverse factor, shared."
        hinv = None
        if h is not None and np.any(np.diag(h)):
            hinv = core.inverse_factor(h)
        for name in names:
            module = linears[name]
            w = module.weight.detach().float().numpy().copy()
            if hinv is None:
                report["layers_rounded"].append(name)
                q, s = core.rtn(w)
            else:
                q, s = core.gptq(w, h, hinv=hinv)
                rq, rs = core.rtn(w, clip=False)
                report["layers_gptq"] += 1
                report["weighted_error"]["gptq"] += core.weighted_error(
                    w, core.dequantize(q, s), h)
                report["weighted_error"]["round_to_nearest"] += core.weighted_error(
                    w, core.dequantize(rq, rs), h)
            put(name, module, q, s, w)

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
        print(f"layer {index} done {time.time() - STARTED:.0f}s", flush=True)
    calls = hidden = None

    for name in [n for n in linears if n not in in_layers and n != head_name]:
        quantise_group([name], None)

    table = None
    if keep_tied:
        # The output projection stays the embedding table, in float: the exporter keeps one
        # table for both, and the quantizer rounds it to nearest for both (min-max), which
        # the bundle check holds it to.
        table = digest(embed.weight.detach().float().numpy())
        report["head"] = {"name": head_name, "tied": True, "untied": False,
                          "rows": int(head.weight.shape[0]), "rounded_by": "quantizer min-max"}
    elif head is not None and head_name is not None:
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
        else:
            h = hessians({head_name: head}, forward_until(None))[head_name]
            quantise_group([head_name], h)
            method = "gptq" if head_name not in report["layers_rounded"] else "round_to_nearest"
        report["head"] = {"name": head_name, "tied": tied, "untied": tied and not shared_table,
                          "shared_table": shared_table, "method": method,
                          "rows": int(head.weight.shape[0])}

    out = Path(spec["out"])
    model.save_pretrained(out)
    tok.save_pretrained(out)
    # The names on file are not always the module names (transformers renames some on save):
    # each on-grid weight is found in what was written by its value, and recorded by its key.
    from safetensors.numpy import load_file

    saved = [
        (key, digest(value))
        for path in sorted(out.glob("*.safetensors"))
        for key, value in load_file(str(path)).items()
        if value.ndim == 2 and value.dtype.kind == "f"
    ]
    report["on_grid"], missing = core.keys_by_value(grid, saved)
    if missing:
        shutil.rmtree(out, ignore_errors=True)
        rounded(
            f"{len(missing)} weights GPTQ wrote are not in the saved checkpoint (first: "
            f"{missing[0]})"
        )
    if table is not None:
        keys = [key for key, value in saved if value == table]
        if not keys:
            shutil.rmtree(out, ignore_errors=True)
            rounded("the embedding table the output projection shares is not in the saved "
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
    finish(result_path, **report)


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


def main(spec_path, result_path):
    from ai_edge_quantizer.utils import litertlm_utils, tfl_flatbuffer_utils
    from safetensors.numpy import load_file

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    # The weights GPTQ put on the grid, by the keys they were saved under (the GPTQ step found
    # each by its value in what it wrote: transformers renames some on save).
    wanted = set(spec["on_grid"])
    table_key = spec.get("tied_table")
    checkpoint, table = {}, None
    for path in sorted(Path(spec["checkpoint"]).glob("*.safetensors")):
        for name, value in load_file(str(path)).items():
            if name in wanted:
                checkpoint[name] = value.astype(np.float32)
            if name == table_key:
                table = value.astype(np.float32)
    missing = sorted(wanted - set(checkpoint))
    bundle = litertlm_utils.LiteRTLMFile(spec["bundle"])
    shipped, other, seen, tied, lookups, fc_tables = [], [], set(), [], {}, set()
    first_reading, differ = {}, []
    for section in range(len(bundle.sections)):
        if "prefill_decode" not in (bundle.get_model_type(section) or "").lower():
            continue
        model = bundle.read_model(section)
        if model is None:
            continue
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
    report = core.match_exact(shipped, checkpoint)
    if table_key is not None:
        report["tied"] = core.tied_table_report(tied, table, table_key)
    report["absent"] = sorted(set(report["absent"]) | set(missing))
    report["not_int4_block32"] = other
    report["readings_differ"] = differ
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
