"""The float reference's generations, kept for reuse (`evaluate.HuggingFaceBackend`).

The reference side of an LLM `verify` does not depend on the candidate: every bundle made from
one checkpoint is compared against the same greedy generations of that checkpoint over the same
rows. A complete reference run is written to `reference_cache_dir()` under a key of what the
generation script is given, the files it reads, the environment it runs in and the host it runs
on (`reference_key_fields`), and a later run with the same key takes its generations instead of
starting the script again. An entry that cannot be read, or that was written for other key
fields, is not used; the next complete run replaces it only when it is an entry of this cache
(`_ours`: a JSON object naming `CACHE_SCHEMA`), and leaves any other file at its name as it
is, uncached. A usable entry is never overwritten or deleted here: delete it, or point
LITETUNE_CACHE_DIR elsewhere, to run the reference again.
"""

from __future__ import annotations

import datetime
import errno
import hashlib
import json
import logging
import os
import platform
import socket
import stat
import subprocess
import time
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
# thread counts of its CPU math libraries, the instruction sets oneDNN and MKL may use and MKL's
# reproducibility mode, which GPUs CUDA sees, cuBLAS's workspace, the TF32 overrides, and the MPS
# fallback to the CPU; and the MPS watermark ratios, which `devices.prepare_mps` validates and
# budgets only when the reference runs, so a different setting is a different key and runs it.
# Read in the parent, which passes its environment on
# (`envs.StageEnv.run`).
KEYED_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ATEN_CPU_CAPABILITY",
    "ONEDNN_DEFAULT_FPMATH_MODE",
    "ONEDNN_MAX_CPU_ISA",
    "DNNL_MAX_CPU_ISA",
    "MKL_CBWR",
    "CUDA_VISIBLE_DEVICES",
    "CUBLAS_WORKSPACE_CONFIG",
    "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "PYTORCH_ENABLE_MPS_FALLBACK",
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
    "PYTORCH_MPS_LOW_WATERMARK_RATIO",
)

# Bounds on walking a checkpoint folder (`checkpoint_digests`): its depth, and the files and
# folders met along every path. Past them, through links that multiply paths, the folder is not
# keyed and the run is not cached.
MAX_DEPTH = 32
MAX_ENTRIES = 10_000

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
    """The digest of every file in the checkpoint folder and its subfolders, by its path
    relative to the folder in posix form: what `from_pretrained` reads weights, config,
    generation config, tokenizer, chat templates and processor files from, including a
    subfolder such as `additional_chat_templates/` (transformers 5.16.1 `utils/hub.py`
    `CHAT_TEMPLATE_DIR`). Files and folders whose names start with a dot are left out.

    Symbolic links are followed, to files and to folders, and the digest is of what they point
    at: that is what `from_pretrained` reads (a hub snapshot folder is links into its blobs). A
    folder reached through two paths is hashed under both, since what transformers finds
    depends on the path. A link back to a folder on the way down from the root (a cycle) is
    recorded by its name and not followed. A link that points nowhere raises `OSError`, which
    leaves the run uncached; a folder deeper than `MAX_DEPTH`, or whose paths meet more than
    `MAX_ENTRIES` files and folders, raises `NotCacheable`.

    Raises `NotCacheable` for a reference that is not a local folder (a hub name resolves to
    whatever the hub serves that day) and for an adapter folder."""
    folder = Path(model)
    if not folder.is_dir():
        raise NotCacheable(
            f"the reference {model!r} is not a local folder, so its weights are not identified"
        )
    if (folder / ADAPTER_CONFIG).is_file():
        raise NotCacheable(
            f"the reference folder holds {ADAPTER_CONFIG}, whose base weights are not in the folder"
        )
    digests: dict[str, str] = {}
    visited = [0]

    def walk(directory: Path, prefix: str, ancestors: tuple[str, ...]) -> None:
        if len(ancestors) > MAX_DEPTH:
            raise NotCacheable(f"the reference folder is deeper than {MAX_DEPTH} folders")
        for entry in sorted(directory.iterdir(), key=lambda p: p.name):
            if entry.name.startswith("."):
                continue
            name = f"{prefix}{entry.name}"
            # Every entry counts, folders too: links to folders can multiply the paths of a
            # folder without a cycle and without a file past the bound.
            visited[0] += 1
            if visited[0] > MAX_ENTRIES:
                raise NotCacheable(
                    f"the reference folder has more than {MAX_ENTRIES} entries along its paths"
                )
            if entry.is_dir():
                real = os.path.realpath(entry)
                if real in ancestors:
                    digests[f"{name}/"] = "link to an enclosing folder"
                    continue
                walk(entry, f"{name}/", (*ancestors, real))
            else:
                digests[name] = hash_file(entry)

    walk(folder, "", (os.path.realpath(folder),))
    if not digests:
        raise NotCacheable(f"the reference folder {model!r} holds no files")
    return dict(sorted(digests.items()))


def installed_distributions(env_path: Path) -> list[str]:
    """The distributions installed in a stage environment, as their `.dist-info` folder names
    (name and version, `torch-2.5.1.dist-info`), sorted: what the environment's pins resolved
    to, including what they did not pin (tokenizers, jinja2, safetensors, numpy). Read from its
    `site-packages` (`lib/python*/` on Linux and macOS, `Lib/` on Windows). Raises
    `NotCacheable` when none can be found."""
    found = sorted(
        {
            entry.name
            for site in [
                *env_path.glob("lib/python*/site-packages"),
                env_path / "Lib" / "site-packages",
            ]
            if site.is_dir()
            for entry in site.iterdir()
            if entry.name.endswith(".dist-info")
        }
    )
    if not found:
        raise NotCacheable(
            f"the installed distributions of the environment at {env_path} could not be read"
        )
    return found


def require_host_facts(
    device: str,
    host: Mapping[str, Any] | None,
    cpu: Mapping[str, Any],
    gpus: Sequence[str] | None,
) -> None:
    """Raise `NotCacheable` when a host fact the key needs could not be read: keying on a
    missing fact would let two hosts that differ in it share an entry. The probe's record of
    the operating system and machine; the CPU's model and count; on macOS (as the probe names
    it) the chip; on CUDA, the GPUs."""
    missing = []
    if host is None or not host.get("os") or not host.get("machine"):
        missing.append("the operating system and machine")
    elif host.get("os") == "Darwin" and not host.get("chip"):
        missing.append("this Mac's chip")
    models = cpu.get("models")
    if not cpu.get("count") or not models or any(not m for m in models):
        missing.append("the CPU's model and count")
    if device == "cuda" and not gpus:
        missing.append("the GPUs (nvidia-smi gave no answer)")
    if missing:
        raise NotCacheable(
            f"{' and '.join(missing)} could not be read, so the host is not identified"
        )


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
    distributions: Sequence[str],
    device: str,
    host: Mapping[str, Any] | None,
    cpu: Mapping[str, Any] | None,
    gpus: Sequence[str] | None,
    hostname: str,
    variables: Mapping[str, str | None],
) -> dict[str, Any]:
    """The reference's key fields, as a JSON object.

    The generation script's text (its dtype, greedy decoding and the generation-config handling
    are in it); every file of the checkpoint folder by digest (`checkpoint_digests`: weights,
    `generation_config.json` with its repetition penalty, tokenizer, chat templates); what the
    script is given (`inputs`: the prompts, max tokens, whether the chat template is applied,
    the declarations, the attention implementation, and for pictures or audio their digests,
    the template and the budgets), by digest; the stage environment's name, identity
    (`envs.StageEnv.identity`: its Python version and pinned requirements) and installed
    distributions (`installed_distributions`); the device the probe chose; the host (operating
    system, its version, machine, chip, the CPU model and count, the GPUs and their driver, the
    host name); the variables in `KEYED_VARIABLES`; litetune's version and `KEY_VERSION`.

    These are what litetune hands the script and what the parent can read about where it runs.
    What it cannot read -- a driver's or a math library's own choices on the same hardware and
    versions -- is assumed to give the same generations run to run."""
    return {
        "code": {
            "litetune": __version__,
            "script_sha256": hashlib.sha256(script.encode("utf-8")).hexdigest(),
            "key_version": KEY_VERSION,
        },
        "checkpoint": dict(sorted(model_files.items())),
        "inputs_sha256": _sha256_json(inputs),
        "environment": {
            "name": env_name,
            "identity": env_identity,
            "distributions": list(distributions),
        },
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


def record_sha256(record: Mapping[str, Any]) -> str:
    """The digest of a cache entry: every field but this digest itself, so an edit to the
    generations, the engine description, the limitations or where it was made is found."""
    return _sha256_json({k: v for k, v in record.items() if k != "record_sha256"})


def load_reference(
    fields: Mapping[str, Any], prompts: int, root: Path | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    """The cached run for these key fields, or (None, why not): `why` is None for a plain miss
    and a reason for an entry that is there and cannot be used."""
    return _read_entry(reference_cache_path(reference_key(fields), root), fields, prompts)


def _read_entry(
    path: Path, fields: Mapping[str, Any], prompts: int
) -> tuple[dict[str, Any] | None, str | None]:
    """`load_reference` of the entry at `path`, wherever it is."""
    key = reference_key(fields)
    # `stat`, not `is_file`: `is_file` answers False for a path the system refuses (a name too
    # long for it, a folder it may not read), which would pass for a plain miss.
    try:
        path.stat()
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, f"{path} could not be looked up ({type(exc).__name__}: {exc})"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return None, f"{path} could not be read ({type(exc).__name__}: {exc})"
    if not isinstance(record, dict) or record.get("schema") != CACHE_SCHEMA:
        return None, f"{path} is not a {CACHE_SCHEMA} record"
    if record.get("key") != key or record.get("fields") != json.loads(json.dumps(fields)):
        return None, f"{path} was written for other key fields"
    if record.get("record_sha256") != record_sha256(record):
        return None, f"{path} does not match its digest"
    texts = record.get("texts")
    if (
        not isinstance(texts, list)
        or len(texts) != prompts
        or not all(isinstance(t, str) for t in texts)
    ):
        return None, f"{path} does not hold one generation for each of the {prompts} prompts"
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
    """Write a complete reference run under its key; the first writer of a key wins.

    The entry is written to a partial file and then given its name without overwriting
    (`_publish`), so a run that finds the key taken leaves the entry as it is and its own
    generations stay in its own report. An entry `load_reference` refuses, and only one of
    this cache's own (`_ours`), is first renamed aside under a name of this writer's own; only
    the writer whose rename succeeds removes it, and every writer then publishes without
    overwriting, so of several writers repairing one entry the first to publish wins. Any
    other file at the name is left as it is, and nothing is cached. Returns (the path, None)
    or (None, why it was not written)."""
    key = reference_key(fields)
    path = reference_cache_path(key, root)
    record: dict[str, Any] = {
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
        "texts": list(texts),
    }
    record["record_sha256"] = record_sha256(record)
    # Unique per writer, so two runs writing one key at once never share a partial file.
    partial = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.partial")
    data = json.dumps(record).encode("utf-8")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(data)
        # A refused entry is moved aside and publishing tried again; bounded, so writers that
        # keep finding refused entries give up rather than loop.
        for _ in range(3):
            try:
                _publish(partial, path, data)
                break
            except LostToAnotherWriter:
                return None, f"{path} already holds this key; left as it is"
            except FileExistsError:
                pass
            existing, _ = load_reference(fields, len(texts), root)
            if existing is not None:
                return None, f"{path} already holds this key; left as it is"
            try:
                found = os.lstat(path)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(found.st_mode):
                return None, f"{path} is not a file; left as it is"
            # Where hard links are missing, an entry appears before it is written (`_publish`):
            # a recent one that cannot be read may be another writer's, still being written.
            if time.time() - found.st_mtime < REPAIR_AFTER_S:
                return None, (
                    f"{path} holds an entry that cannot be used and was written less than "
                    f"{REPAIR_AFTER_S // 60} minutes ago, maybe still being written; left as it is"
                )
            # Only an entry of this cache is replaced: a file it cannot read as one may be
            # anything a user put there, and is not renamed or removed.
            if not _ours(path):
                return None, (
                    f"{path} holds a file that is not a {CACHE_SCHEMA} entry; it is not "
                    "litetune's to replace, so it is left as it is and this run is not cached. "
                    "Move it away, or delete it if it is a cache entry cut short, to cache again"
                )
            aside = path.with_name(f".{path.name}.{uuid.uuid4().hex}.refused")
            try:
                os.rename(path, aside)
            except FileNotFoundError:
                continue  # another writer moved it first
            # What was renamed may be another writer's entry published since the read above:
            # a usable one goes back under its name, and this writer loses to it.
            moved, _ = _read_entry(aside, fields, len(texts))
            if moved is not None:
                try:
                    _publish(aside, path, aside.read_bytes())
                except FileExistsError:
                    pass
                aside.unlink(missing_ok=True)
                return None, f"{path} already holds this key; left as it is"
            aside.unlink(missing_ok=True)
        else:
            return None, f"{path} kept holding an entry that cannot be used; left as it is"
    except OSError as exc:
        logger.exception("could not write the reference cache entry %s", path)
        return None, f"{path} could not be written: {type(exc).__name__}: {exc}"
    finally:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            logger.exception("could not remove %s", partial)
    return path, None


# How every entry this cache writes begins: `json.dumps` of a record whose first key is its schema.
ENTRY_PREFIX = json.dumps({"schema": CACHE_SCHEMA})[:-1].encode("utf-8")


def _ours(path: Path) -> bool:
    """Whether `path` is an entry of this cache, usable or not: a regular file, not a link,
    holding a JSON object whose `schema` is `CACHE_SCHEMA` -- or an entry of its own cut short
    where hard links are missing (`_publish`): empty, or beginning as every entry does
    (`ENTRY_PREFIX`). Anything else at an entry's name is not this cache's to rename or remove."""
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            return False
        data = path.read_bytes()
    except OSError:
        return False
    if not data or data.startswith(ENTRY_PREFIX):
        return True
    try:
        record = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return False
    return isinstance(record, dict) and record.get("schema") == CACHE_SCHEMA


# What `os.link` raises on a file system without hard links (FAT and exFAT, some network and
# FUSE mounts), where `_publish` creates the name exclusively instead.
NO_HARD_LINKS = frozenset(
    code
    for code in (
        getattr(errno, name, None)
        for name in ("EPERM", "EOPNOTSUPP", "ENOTSUP", "EXDEV", "ENOSYS", "EMLINK")
    )
    if code is not None
)


# How old an entry that cannot be used must be before a writer replaces it (`store_reference`).
REPAIR_AFTER_S = 600


class LostToAnotherWriter(FileExistsError):
    """The name this writer created exclusively was taken over by another writer's entry."""


def _same_file(path: Path, mine: os.stat_result) -> bool:
    try:
        now = os.stat(path)
    except OSError:
        return False
    return (now.st_dev, now.st_ino) == (mine.st_dev, mine.st_ino)


def _publish(partial: Path, path: Path, data: bytes) -> None:
    """Give the entry the name `path` unless `path` exists (`FileExistsError`).

    `os.rename` on Windows and `os.link` elsewhere, both of which refuse an existing name and
    make the whole entry appear at once. Where hard links are not supported the name is
    created with O_CREAT | O_EXCL and the entry written into it; a reader that meets it half
    written refuses it by its digest (`load_reference`), so it is never reused, and another
    writer leaves it alone while it is recent (`REPAIR_AFTER_S`). The file is this writer's
    only while the name still points at what it opened (device and inode): a write that fails
    removes only that, and a name that points elsewhere once written is `LostToAnotherWriter`."""
    if os.name == "nt":
        os.rename(partial, path)
        return
    try:
        os.link(partial, path)
        return
    except FileExistsError:
        raise
    except OSError as exc:
        if exc.errno not in NO_HARD_LINKS:
            raise
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    mine = os.fstat(fd)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if _same_file(path, mine):
            path.unlink(missing_ok=True)
        raise
    if not _same_file(path, mine):
        raise LostToAnotherWriter(f"{path} was taken by another writer while this one wrote it")
