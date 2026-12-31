"""General text GPTQ calibrates on when a checkpoint names no rows of its own.

`convert` calibrates GPTQ on `--calibration-data` when given, else on the split `tune` recorded
beside the checkpoint (`int4_gptq.calibration_source`). A checkpoint with neither -- a base
model, as published -- is calibrated on these rows: 2000 paragraphs of wikitext-2's training
split and 2000 documents of C4's first English validation shard, each cut at a word boundary
near its middle into a prompt and its completion, no task and no instruction.

Measured 2026-12-30 against rows the model writes itself, the default before, on 1000 emotion
rows (LiteRT-LM 0.21.0, an M5 Pro, block-32 int4): Qwen2.5-1.5B-Instruct's loss against its
float model went from resolved to none resolved on the CPU (0.449 against 0.449) and the GPU,
and LiquidAI/LFM2.5-350M's int4 with an int8 table and head, tuned (`int4-tuned`), cost
+0.0080 [-0.0043, +0.0209] on the CPU.

The rows are built once per machine in `CALIBRATION_TEXT`, from the two files at pinned
revisions, each checked against its sha256, and kept in litetune's cache; the file written is
checked against `ROWS_SHA256`, the file those measurements calibrated on, so a build that does
not reproduce it byte for byte is refused rather than calibrated on.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from litetune import envs

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceFile:
    repo: str
    revision: str
    filename: str
    sha256: str


# The revisions read 2026-12-31 (`/api/datasets/<repo>/revision/main`); each file's sha256 is
# its LFS object id, which the Hub returns as its `x-linked-etag`.
WIKITEXT: Final = SourceFile(
    "Salesforce/wikitext",
    "b08601e04326c79dfdd32d625aee71d232d685c3",
    "wikitext-2-raw-v1/train-00000-of-00001.parquet",
    "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
)
C4: Final = SourceFile(
    "allenai/c4",
    "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
    "en/c4-validation.00000-of-00008.json.gz",
    "1f25b6af12da84115301d4ee93ea5246c8fea5bb4a2008472794d95b917cc97f",
)
PER_SOURCE: Final = 2000
SEED: Final = 0
# The file built from them, as the 2026-12-30 measurements calibrated on it.
ROWS_SHA256: Final = "93978eef61e89c75d882ed8b39c007234866ea229d1bdea66f1250b887d568ab"
ROWS_NAME: Final = f"general-text-{ROWS_SHA256[:12]}.jsonl"
DETAIL: Final = (
    f"general text: {PER_SOURCE} wikitext-2 paragraphs and {PER_SOURCE} C4 documents "
    "(`litetune.general_text`)"
)
BUILD_TIMEOUT_S: Final = 1800

CALIBRATION_TEXT: Final = envs.CALIBRATION_TEXT

BUILD_SCRIPT: Final = r'''
"""litetune: the general-text calibration rows (`litetune.general_text`)."""
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


def fetched(source):
    path = hf_hub_download(source["repo"], source["filename"], revision=source["revision"],
                           repo_type="dataset")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != source["sha256"]:
        raise SystemExit(f"{source['repo']}/{source['filename']} has sha256 {digest}, "
                         f"not {source['sha256']}")
    return path


def split(text):
    words = text.split()
    if len(words) < 40:
        return None
    words = words[:300]
    half = len(words) // 2
    return {"prompt": " ".join(words[:half]), "completion": " ".join(words[half:])}


def main(spec_path, out_path):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    rng = random.Random(spec["seed"])
    wiki = [t.strip() for t in pq.read_table(fetched(spec["wikitext"])).column("text").to_pylist()]
    wiki = [t for t in wiki if t and not t.startswith("=")]
    with gzip.open(fetched(spec["c4"]), "rt", encoding="utf-8") as handle:
        c4 = [json.loads(line)["text"] for line in handle]
    rows = []
    for texts in (wiki, c4):
        rng.shuffle(texts)
        rows += [r for r in map(split, texts) if r][: spec["per_source"]]
    rng.shuffle(rows)
    with open(out_path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
'''


def rows_path() -> Path:
    """Where the rows are kept: litetune's cache, one file per content."""
    return envs.litetune_cache_root() / "calibration" / ROWS_NAME


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Said after every reason the rows could not be had: the way out that needs neither the network
# nor the environment that builds them.
OWN_ROWS: Final = (
    "int4 of a base model is calibrated on them; give rows of your own with --calibration-data "
    "FILE (JSONL, a prompt and a completion a row)"
)


def for_onnx(reason: str) -> str:
    """`reason` with `convert onnx`'s way out in place of `OWN_ROWS`: it reads no
    `--calibration-data`, so it says what to put where for an offline run, or to run again with
    network."""
    if not reason.endswith(OWN_ROWS):
        return reason
    return reason.removesuffix(OWN_ROWS) + (
        f"int4-tuned of a base model is calibrated on them; run convert onnx again with network, "
        f"or copy {ROWS_NAME} (sha256 {ROWS_SHA256}) from litetune's cache on a machine that built "
        f"it to {rows_path()}"
    )


def _without(reason: str) -> tuple[None, str]:
    return None, f"{reason}; {OWN_ROWS}"


def ensure(
    env: envs.StageEnv = CALIBRATION_TEXT, events=None, provision: bool = True
) -> tuple[Path | None, str]:
    """The rows file, built where it is not yet kept; or None and why it could not be had.

    A kept file is taken only with `ROWS_SHA256`, and a built one is kept only with it. Built
    in a folder of this call's own beside the cache, published by one rename: two conversions
    that start on a cold cache each build their own, and neither touches the other's files.
    With `provision` False an environment not yet installed is not installed."""
    path = rows_path()
    try:
        if path.is_file() and _sha256(path) == ROWS_SHA256:
            return path, DETAIL
    except OSError as exc:
        return _without(f"the general-text calibration rows at {path} could not be read: {exc}")
    if provision:
        try:
            env.provision(events=events)
        except (RuntimeError, OSError) as exc:
            return _without(f"environment {env.name!r}, which builds the general-text rows: {exc}")
    elif not env.ready:
        return _without(
            f"environment {env.name!r}, which builds the general-text rows, "
            f"{env.unready_detail}, and --no-provision leaves it so"
        )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f".build-{ROWS_SHA256[:12]}-", dir=path.parent))
    except OSError as exc:
        return _without(f"the general-text calibration rows could not be set up: {exc}")
    try:
        return _build(env, work, path)
    finally:
        # Only what this call made, in the folder only it knows; a file left there is not a
        # failure of the conversion.
        for name in (SCRIPT_NAME, SPEC_NAME, ROWS_NAME):
            with contextlib.suppress(OSError):
                (work / name).unlink()
        with contextlib.suppress(OSError):
            work.rmdir()


SCRIPT_NAME: Final = "litetune_general_text.py"
SPEC_NAME: Final = "spec.json"


def _build(env: envs.StageEnv, work: Path, path: Path) -> tuple[Path | None, str]:
    script, spec, partial = work / SCRIPT_NAME, work / SPEC_NAME, work / ROWS_NAME
    try:
        script.write_text(BUILD_SCRIPT, encoding="utf-8")
        spec.write_text(
            json.dumps(
                {
                    "wikitext": WIKITEXT.__dict__,
                    "c4": C4.__dict__,
                    "per_source": PER_SOURCE,
                    "seed": SEED,
                }
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        return _without(f"the general-text calibration rows could not be set up in {work}: {exc}")
    try:
        proc = env.run(["python", str(script), str(spec), str(partial)], timeout=BUILD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return _without(
            f"the general-text calibration rows were not built within {BUILD_TIMEOUT_S} s"
        )
    except OSError as exc:
        return _without(f"the general-text calibration rows could not be built: {exc}")
    if proc.returncode != 0 or not partial.is_file():
        tail = (proc.stderr or "").strip().splitlines()[-1:] or ["no stderr"]
        return _without(
            f"the general-text calibration rows were not built (exit {proc.returncode}): {tail[0]}"
        )
    try:
        got = _sha256(partial)
        if got != ROWS_SHA256:
            return _without(
                f"the general-text calibration rows built here have sha256 {got}, not "
                f"{ROWS_SHA256}, the rows litetune's int4 was measured with"
            )
        os.replace(partial, path)
    except OSError as exc:
        return _without(f"the general-text calibration rows could not be kept at {path}: {exc}")
    return path, DETAIL
