"""The float reference's generations, kept for reuse (`evaluate.HuggingFaceBackend`).

The reference side of an LLM `verify` does not depend on the candidate: every bundle made from
one checkpoint is compared against the same greedy generations of that checkpoint over the same
rows. A complete reference run is written to `reference_cache_dir()` under a key of everything
the generation script is given or reads (`reference_key_fields`), and a later run with the same
key takes its generations instead of starting the script again. An entry that cannot be read, or
that was written for other key fields, is not used and is replaced by the next complete run.
Nothing in the cache is deleted here.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import platform
import socket
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from litetune import envs
from litetune._version import __version__
from litetune.storage import hash_file

logger = logging.getLogger(__name__)

CACHE_SCHEMA = "litetune.llm.reference/1"
CACHE_FOLDER = "llm-reference"
# Changes when something the key leaves out starts to change what the reference generates.
KEY_VERSION = 1

# Variables a stage process inherits that can change torch's arithmetic or where it runs: the
# thread counts of its CPU math libraries, which GPUs CUDA sees, cuBLAS's workspace, the TF32
# overrides, and the MPS fallback to the CPU. Read in the parent, which passes its environment on
# (`envs.StageEnv.run`).
KEYED_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ATEN_CPU_CAPABILITY",
    "ONEDNN_DEFAULT_FPMATH_MODE",
    "CUDA_VISIBLE_DEVICES",
    "CUBLAS_WORKSPACE_CONFIG",
    "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "PYTORCH_ENABLE_MPS_FALLBACK",
)

# A folder `from_pretrained` reads an adapter from loads its base weights from wherever
# `adapter_config.json` names, which this folder's files do not identify.
ADAPTER_CONFIG = "adapter_config.json"


class NotCacheable(Exception):
    """This reference cannot be keyed, so it is neither looked up nor stored; the message says
    why, for the report."""


def reference_cache_dir() -> Path:
    """Where complete reference runs are kept: `llm-reference` under litetune's cache root
    (`envs.litetune_cache_root`, LITETUNE_CACHE_DIR when set)."""
    return envs.litetune_cache_root() / CACHE_FOLDER


def checkpoint_digests(model: str) -> dict[str, str]:
    """The digest of every file at the top of the checkpoint folder, by name: the folder
    `from_pretrained` reads weights, config, generation config, tokenizer, chat template and
    processor files from. Names starting with a dot are left out. Raises `NotCacheable` for a
    reference that is not a local folder (a hub name resolves to whatever the hub serves that
    day) and for an adapter folder."""
    folder = Path(model)
    if not folder.is_dir():
        raise NotCacheable(
            f"the reference {model!r} is not a local folder, so its weights are not identified"
        )
    if (folder / ADAPTER_CONFIG).is_file():
        raise NotCacheable(
            f"the reference folder holds {ADAPTER_CONFIG}, whose base weights are not in the folder"
        )
    digests = {
        entry.name: hash_file(entry)
        for entry in sorted(folder.iterdir(), key=lambda p: p.name)
        if entry.is_file() and not entry.name.startswith(".")
    }
    if not digests:
        raise NotCacheable(f"the reference folder {model!r} holds no files")
    return digests


def _sha256_json(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def gpu_names(run: Any = subprocess.run) -> list[str] | None:
    """`nvidia-smi`'s name and driver of every GPU, or None when it cannot be asked."""
    try:
        proc = run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if proc.returncode != 0:
        return None
    return [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]


def cpu_identity(cpuinfo: Path = Path("/proc/cpuinfo")) -> dict[str, Any]:
    """The CPU torch computes on in this host: the machine, how many CPUs this process may use,
    and the model -- the distinct `model name` (or ARM implementer and part) lines of
    /proc/cpuinfo on Linux, `platform.processor()` elsewhere (a Mac's chip is in
    `devices.host_record`). What cannot be read is None."""
    # Not on Windows or macOS, which have no `sched_getaffinity`.
    affinity = getattr(os, "sched_getaffinity", None)
    try:
        count = len(affinity(0)) if affinity is not None else os.cpu_count()
    except OSError:
        count = os.cpu_count()
    models: list[str | None] = []
    try:
        text = cpuinfo.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    for block in text.split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            name, _, value = line.partition(":")
            fields.setdefault(name.strip(), value.strip())
        model = fields.get("model name") or (
            f"implementer {fields['CPU implementer']} part {fields['CPU part']}"
            if "CPU implementer" in fields and "CPU part" in fields
            else None
        )
        if model and model not in models:
            models.append(model)
    return {
        "machine": platform.machine() or None,
        "count": count,
        "models": models or [platform.processor() or None],
    }


def reference_key_fields(
    *,
    script: str,
    model_files: Mapping[str, str],
    inputs: Mapping[str, Any],
    env_name: str,
    env_identity: str,
    device: str,
    host: Mapping[str, Any] | None,
    cpu: Mapping[str, Any] | None,
    gpus: Sequence[str] | None,
    hostname: str,
    variables: Mapping[str, str | None],
) -> dict[str, Any]:
    """Everything that decides the reference's generations, as a JSON object.

    The generation script's text (its dtype, greedy decoding and the generation-config handling
    are in it); every file of the checkpoint by digest (weights, `generation_config.json` with
    its repetition penalty, tokenizer and chat template); what the script is given (`inputs`:
    the prompts, max tokens, whether the chat template is applied, the declarations, the
    attention implementation, and for pictures or audio their digests, the template and the
    budgets), by digest; the stage environment's name and identity (`envs.StageEnv.identity`:
    its Python version and pinned requirements, torch and transformers among them); the device
    the probe chose; the host
    (operating system, its version, machine, chip, the CPU model and count, the GPUs and their
    driver, the host name); the variables in `KEYED_VARIABLES`; litetune's version and
    `KEY_VERSION`."""
    return {
        "code": {
            "litetune": __version__,
            "script_sha256": hashlib.sha256(script.encode("utf-8")).hexdigest(),
            "key_version": KEY_VERSION,
        },
        "checkpoint": dict(sorted(model_files.items())),
        "inputs_sha256": _sha256_json(inputs),
        "environment": {"name": env_name, "identity": env_identity},
        "device": device,
        "host": {
            "record": {k: v for k, v in (host or {}).items() if k != "chip_error"},
            "cpu": dict(cpu) if cpu is not None else None,
            "gpus": list(gpus) if gpus is not None else None,
            "hostname": hostname,
        },
        "variables": dict(sorted(variables.items())),
    }


def keyed_variables(environ: Mapping[str, str] | None = None) -> dict[str, str | None]:
    source = os.environ if environ is None else environ
    return {name: source.get(name) for name in KEYED_VARIABLES}


def this_hostname() -> str:
    return socket.gethostname() or platform.node()


def reference_key(fields: Mapping[str, Any]) -> str:
    return _sha256_json(fields)


def reference_cache_path(key: str, root: Path | None = None) -> Path:
    return (root if root is not None else reference_cache_dir()) / f"{key}.json"


def texts_sha256(texts: Sequence[str]) -> str:
    return _sha256_json(list(texts))


def load_reference(
    fields: Mapping[str, Any], prompts: int, root: Path | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    """The cached run for these key fields, or (None, why not): `why` is None for a plain miss
    and a reason for an entry that is there and cannot be used."""
    key = reference_key(fields)
    path = reference_cache_path(key, root)
    if not path.is_file():
        return None, None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return None, f"{path} could not be read ({type(exc).__name__}: {exc})"
    if not isinstance(record, dict) or record.get("schema") != CACHE_SCHEMA:
        return None, f"{path} is not a {CACHE_SCHEMA} record"
    if record.get("key") != key or record.get("fields") != json.loads(json.dumps(fields)):
        return None, f"{path} was written for other key fields"
    texts = record.get("texts")
    if (
        not isinstance(texts, list)
        or len(texts) != prompts
        or not all(isinstance(t, str) for t in texts)
    ):
        return None, f"{path} does not hold one generation for each of the {prompts} prompts"
    if record.get("texts_sha256") != texts_sha256(texts):
        return None, f"{path} holds generations that do not match their digest"
    if not isinstance(record.get("engine"), dict) or not isinstance(record.get("produced"), dict):
        return None, f"{path} does not say how the reference ran"
    limitations = record.get("limitations")
    if not isinstance(limitations, list) or not all(isinstance(t, str) for t in limitations):
        return None, f"{path} does not hold the reference run's limitations"
    return record, None


def store_reference(
    fields: Mapping[str, Any],
    texts: Sequence[str],
    engine: Mapping[str, Any],
    limitations: Sequence[str],
    root: Path | None = None,
) -> tuple[Path | None, str | None]:
    """Write a complete reference run under its key. An entry already there that `load_reference`
    accepts is left as it is; one it refuses is replaced. Returns (the path, None) or (None, why
    it was not written)."""
    key = reference_key(fields)
    path = reference_cache_path(key, root)
    existing, _ = load_reference(fields, len(texts), root)
    if existing is not None:
        return None, f"{path} already holds this key; left as it is"
    record = {
        "schema": CACHE_SCHEMA,
        "key": key,
        "fields": fields,
        "produced": {
            "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "host": this_hostname(),
            "litetune": __version__,
        },
        "engine": dict(engine),
        "limitations": list(limitations),
        "texts_sha256": texts_sha256(texts),
        "texts": list(texts),
    }
    # Unique per writer, so two runs writing one key at once never share a partial file; the
    # rename is atomic, and both write the same generations.
    partial = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.partial")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps(record), encoding="utf-8")
        os.replace(partial, path)
    except OSError as exc:
        logger.exception("could not write the reference cache entry %s", path)
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            logger.exception("could not remove %s", partial)
        return None, f"{path} could not be written: {type(exc).__name__}: {exc}"
    return path, None
