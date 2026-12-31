"""What the VLA direction recognises, and the split record it is handed between stages.

VLA (vision-language-action) inputs are LeRobot datasets and policies, not JSONL rows and causal
LMs, and no flag selects the direction: each stage looks at what it was given (see
docs/notes/vla.md). Everything here is pure and reads only small JSON files, so the host process
can decide the path before any stage environment exists.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any

SPLIT_KIND = "lerobot-episodes"
SPLIT_SCHEMA = 1
DIRECTION = "vla"
# SmolVLA is the whole VLA path; GR00T N1.7 has `convert litertlm` and `verify` of its LiteRT
# folder (`vla_groot`), and `tune` (`vla_tune`); π0.5 (`pi05`) has `convert litertlm`
# (`vla_pi05`), `convert onnx` (`vla_pi05_onnx`), `verify` of both folders and `tune`.
POLICY_TYPES = ("smolvla", "groot", "pi05")
# The policies whose converted folder is several graphs named in its convert.json interface.
GRAPH_POLICIES = ("groot", "pi05")
RECORD_NAME = "litetune.json"
CONVERT_RECORD_NAME = "convert.json"

# A Hub repo id, `org/name`. The same shape `onnx_convert._HUB_ID` accepts.
_HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")


# Endings of a file someone meant to name, never of a Hub dataset id: a typo'd `data/rows.jsonl`
# must not be taken for one and provision the VLA environment.
_FILE_SUFFIXES = (".jsonl", ".json", ".txt", ".csv")


# Where `split.json` says each episode's tasks were read from (`vla_prepare`'s metadata script).
TASK_SOURCES = ("meta/episodes", "data")
_SHA256 = re.compile(r"[0-9a-f]{64}")

# The dataset digests `split.json` records, as source to embed in a stage script: `prepare`'s
# metadata script computes them with it, and `tune` and `verify` recompute them over the dataset
# LeRobot actually loaded (its `meta.root`) to refuse one that is not the split's. Standard
# library only. `dataset_digests(root: str, task_source: str) -> dict` returns
#   info_sha256          sha256 of meta/info.json's bytes;
#   episodes_meta_sha256 sha256 over meta/episodes/**/*.parquet, sorted, one line per file:
#                        f"{path relative to root, /-separated}\0{sha256 of its bytes}\n";
#   task_source_sha256   the same over meta/tasks.parquet then data/**/*.parquet (sorted) when
#                        task_source is "data"; None when it is "meta/episodes", whose tasks are
#                        in the episode files episodes_meta_sha256 already covers.
DIGEST_SOURCE = r"""
import hashlib as _digest_hashlib
from pathlib import Path as _DigestPath


def _digest_file(path):
    digest = _digest_hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_files(root, files):
    digest = _digest_hashlib.sha256()
    for path in files:
        digest.update(f"{path.relative_to(root).as_posix()}\0{_digest_file(path)}\n".encode())
    return digest.hexdigest()


def dataset_digests(root, task_source):
    root = _DigestPath(root)
    if task_source == "data":
        data = sorted((root / "data").glob("**/*.parquet"))
        tasks = _digest_files(root, [root / "meta" / "tasks.parquet", *data])
    elif task_source == "meta/episodes":
        tasks = None
    else:
        raise ValueError(f"unknown task source {task_source!r}")
    return {
        "info_sha256": _digest_file(root / "meta" / "info.json"),
        "episodes_meta_sha256": _digest_files(
            root, sorted((root / "meta" / "episodes").glob("**/*.parquet"))
        ),
        "task_source_sha256": tasks,
    }
"""

# The check `tune`'s and `verify`'s stage scripts run on the dataset LeRobot loaded, as source to
# embed (it includes `DIGEST_SOURCE`). `check_metadata(meta, data)` takes a loaded
# `LeRobotDatasetMetadata` and the split's dataset block (repo_id, root, revision, task_source and
# the three digests); `check_dataset(spec)` loads `spec["dataset"]`'s metadata the way lerobot-train
# does and checks it. Both return (found, problem): what was hashed where, and None or why the
# dataset is not the split's. When the tasks come from data/ and no root was given, LeRobot falls
# back to the revision's Hub snapshot, which holds meta/ only (lerobot 0.7.1
# `datasets/dataset_metadata.py:303-315`); data/** is then fetched into that same snapshot at the
# loaded revision, the call prepare makes, and `found["data_fetched"]` says so. Nothing is ever
# fetched into a user's root or a copy under HF_LEROBOT_HOME.
DATASET_CHECK_SOURCE = (
    DIGEST_SOURCE
    + r'''
from pathlib import Path as _CheckPath

# What each digest covers (`DIGEST_SOURCE`), for the refusal.
DIGESTS = (
    ("info_sha256", "meta/info.json"),
    ("episodes_meta_sha256", "meta/episodes/**/*.parquet"),
    ("task_source_sha256", "meta/tasks.parquet and data/**/*.parquet"),
)


def dataset_problem(expected, found, root):
    """Why the dataset at `root` is not the split's, or None; names each digest that differs."""
    wrong = [
        f"{key} ({name}) is {found.get(key)} where the split has {expected.get(key)}"
        for key, name in DIGESTS
        if found.get(key) != expected.get(key)
    ]
    if not wrong:
        return None
    return (
        f"LeRobot loads the dataset from {root}, and its {'; '.join(wrong)}. LeRobot 0.7.1 reads "
        "a copy under HF_LEROBOT_HOME/<repo_id> before the pinned revision "
        "(lerobot/datasets/dataset_metadata.py:131-162), so a stale copy there wins; remove it, "
        "or prepare the split again from the dataset as it is"
    )


def check_metadata(meta, data):
    """Hash the dataset LeRobot loaded (`meta`) against the split's `data` block."""
    root = _CheckPath(meta.root)
    fetched = False
    if data["task_source"] == "data" and data["root"] is None:
        from lerobot.utils.constants import HF_LEROBOT_HUB_CACHE

        if root.resolve().is_relative_to(_CheckPath(HF_LEROBOT_HUB_CACHE).resolve()):
            # LeRobot fell back to the revision's snapshot, which holds meta/ only
            # (`dataset_metadata.py:303-315`); its data/ files are what the tasks were read from,
            # fetched into the same snapshot the way prepare fetched them.
            from huggingface_hub import snapshot_download

            snapshot_download(
                data["repo_id"], repo_type="dataset", revision=meta.revision,
                cache_dir=HF_LEROBOT_HUB_CACHE, allow_patterns=["data/**"],
            )
            fetched = True
    found = {"root": str(root), "data_fetched": fetched}
    try:
        found.update(dataset_digests(str(root), data["task_source"]))
    except FileNotFoundError as exc:
        # Prepare hashed this file; the copy LeRobot loads does not have it.
        return found, (
            f"LeRobot loads the dataset from {root}, which has no {exc.filename}, a file the "
            f"split's {data['task_source']!r} digests cover. LeRobot 0.7.1 reads a copy under "
            "HF_LEROBOT_HOME/<repo_id> before the pinned revision "
            "(lerobot/datasets/dataset_metadata.py:131-162); remove a stale copy there, or "
            "prepare the split again from the dataset as it is"
        )
    return found, dataset_problem(data, found, root)


def check_dataset(spec):
    """Load the metadata the way lerobot-train does, and hash what it loaded."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    data = spec["dataset"]
    meta = LeRobotDatasetMetadata(data["repo_id"], root=data["root"], revision=data["revision"])
    return check_metadata(meta, data)
'''
)


class VlaError(ValueError):
    """A VLA input that cannot be used, with the reason."""


def _json_object(path: Path) -> dict[str, Any] | None:
    """`path` parsed as a JSON object, or None when it is missing, unreadable or not an object."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def looks_like_lerobot_dataset(data: str | Path) -> bool:
    """A local LeRobot dataset (a directory with `meta/info.json`) or a Hub dataset id.

    A string of the form `org/name` that is not an existing path is taken as a Hub id; prepare
    resolves it to a commit and fails with the Hub's reason if it is not a LeRobot dataset.
    """
    path = Path(data)
    if path.is_dir():
        return (path / "meta" / "info.json").is_file()
    return hub_dataset_id(data) is not None


def hub_dataset_id(data: str | Path) -> str | None:
    """`data` as a Hub dataset id (`org/name`, `/`-separated), or None when it is not one.

    Not one: an existing path, or a name ending as a file does (`.jsonl`, `.json`, `.txt`,
    `.csv`). A folder here named like the id's owner does not make it a path: `lerobot/libero`
    is the Hub's while `./lerobot/libero` does not exist, even beside a `./lerobot` folder (a
    LeRobot home under the working directory is one). Should the Hub not give it, prepare's
    reason names that folder (`owner_folder_note`). Read through `PurePath(...).as_posix()`,
    since on Windows `str(Path("lerobot/libero"))` is `lerobot\\libero`; the id returned is the
    `/` form the Hub takes.
    """
    text = str(data)
    if Path(text).exists():
        return None
    posix = PurePath(text).as_posix()
    # Not when the path reading changed more than the separator: `./x/y` reads as `x/y`.
    if posix != text.replace("\\", "/"):
        return None
    if _HUB_ID.fullmatch(posix) is None or posix.lower().endswith(_FILE_SUFFIXES):
        return None
    return posix


def owner_folder_note(repo_id: str | None) -> str:
    """For a Hub id whose owner names a folder here, what to say beside the Hub's reason for not
    giving the dataset, since a misspelt local path reads the same way; else empty."""
    owner = owner_folder(repo_id)
    if repo_id is None or owner is None:
        return ""
    name = repo_id.split("/", 1)[1]
    return (
        f"; {repo_id} was read as a Hub dataset id: there is a folder {owner} here, but no "
        f"{name} in it, so a local dataset meant by that path is misspelt"
    )


def owner_folder(repo_id: str | None) -> str | None:
    """The owner of Hub id `repo_id` when a folder of that name is in the working directory,
    else None. Relative, one component: no local path beyond the id's own text."""
    if repo_id is None:
        return None
    owner = repo_id.split("/", 1)[0]
    return owner if Path(owner).is_dir() else None


def owner_folder_read(repo_id: str | None, revision: str | None = None) -> str | None:
    """What a read of Hub id `repo_id` says when a folder named like its owner is here, so the
    dataset read is plain where a local path was meant (`owner_folder`); else None."""
    owner = owner_folder(repo_id)
    if repo_id is None or owner is None:
        return None
    name = repo_id.split("/", 1)[1]
    at = f" at {revision}" if revision else ""
    return (
        f"{repo_id} was read from the Hub{at}, not from the folder {owner} here, which holds no "
        f"{name}; a local dataset meant by that path is misspelt"
    )


def is_vla_split(path: Path) -> bool:
    """A `split.json` written by the VLA prepare path."""
    record = _json_object(path) if path.is_file() else None
    return record is not None and record.get("kind") == SPLIT_KIND


def is_policy_config(config: Mapping[str, Any]) -> bool:
    """A LeRobot policy's config.json of a type litetune serves (`POLICY_TYPES`)."""
    return config.get("type") in POLICY_TYPES


def is_vla_policy(path: Path) -> bool:
    """A VLA checkpoint: litetune's tune output, or a bare LeRobot policy of a supported type."""
    if not path.is_dir():
        return False
    record = _json_object(path / RECORD_NAME)
    if record is not None and record.get("direction") == DIRECTION:
        return True
    config = _json_object(path / "config.json")
    return config is not None and is_policy_config(config)


def is_vla_onnx_folder(path: Path) -> bool:
    """A folder `convert onnx` wrote for a VLA checkpoint: SmolVLA's one `model.onnx`
    (`vla_convert`), or GR00T's or π0.5's graphs, each named in its convert.json interface
    (`vla_groot_onnx`, `vla_pi05_onnx`)."""
    if not path.is_dir():
        return False
    record = _json_object(path / CONVERT_RECORD_NAME)
    if record is None or record.get("direction") != DIRECTION:
        return False
    if (path / "model.onnx").is_file():
        return True
    files = groot_graph_files(record)
    return (
        record.get("policy") in GRAPH_POLICIES
        and record.get("format") == "onnx"
        and bool(files)
        and all((path / name).is_file() for name in files)
    )


def is_vla_litert_folder(path: Path) -> bool:
    """A folder `convert litertlm` wrote for a VLA checkpoint: SmolVLA's one `model.tflite`
    (`vla_litert`), or GR00T's or π0.5's graphs, each named in its convert.json interface
    (`vla_groot`, `vla_pi05`)."""
    if not path.is_dir():
        return False
    record = _json_object(path / CONVERT_RECORD_NAME)
    if record is None or record.get("direction") != DIRECTION or record.get("format") != "litert":
        return False
    if (path / "model.tflite").is_file():
        return True
    return (
        record.get("policy") in GRAPH_POLICIES
        and bool(groot_graph_files(record))
        and all((path / name).is_file() for name in groot_graph_files(record))
    )


def groot_graph_files(record: dict[str, Any]) -> list[str]:
    """The graph files a GR00T or π0.5 convert.json's interface names, in its order; [] when it
    names none or names one that is not a plain file name."""
    interface = record.get("interface")
    graphs = interface.get("graphs") if isinstance(interface, dict) else None
    order = interface.get("order") if isinstance(interface, dict) else None
    if not isinstance(graphs, dict) or not isinstance(order, list) or not order:
        return []
    files = []
    for name in order:
        entry = graphs.get(name) if isinstance(name, str) else None
        file = entry.get("file") if isinstance(entry, dict) else None
        if not isinstance(file, str) or not file or PurePath(file).name != file or "\\" in file:
            return []
        files.append(file)
    return files


# The processor files of a LeRobot policy directory: the two pipeline configs
# `make_pre_post_processors` loads, each step's `state_file` (lerobot 0.7.0
# `processor/pipeline.py:470-482`, a `.safetensors` beside the config) and each step's declared
# `artifacts` (`{config_key: relative path}`, written at `:573-586` and resolved at `:1058-1093`,
# where a missing one is a FileNotFoundError; the tokenizer step declares the directory
# `tokenizer`, `processor/tokenizer_processor.py:298-305`). An artifact that is a directory
# contributes every file under it. Paths are refused as LeRobot refuses them (`:577-579`):
# absolute, or with a `..` component; and further, since a bare policy directory can come from the
# Hub: any `:` (a Windows drive, `C:tok`, which is neither absolute nor `..`), and any listed file
# that is, or is reached through, a symbolic link, or that resolves outside the policy, so that
# nothing outside the policy directory is hashed or copied as part of it. One exception: a policy
# directory that is a snapshot in this machine's Hugging Face Hub cache,
# `<cache>/models--<org>--<name>/snapshots/<40-hex commit>` with `<cache>` the folder
# huggingface_hub uses (`hub_cache_root`, read as huggingface_hub 2.6.0's `constants.py:159-183`
# reads it), holds each file as a link into
# that repo's `blobs/`, and huggingface_hub 2.6.0 links a Xet-stored blob there on into the
# cache-wide store `<cache>/blobs/<2 hex>/<hash>` (`utils/_shared_blobs.py:14-19`). There a link is
# taken when its own target is a regular file in the same repo's `blobs/`, or a link there to a
# regular file in that store; any other link is refused as before. Refusing every `:` is
# deliberate: such a name cannot be written on Windows at all, so a policy carrying one is not
# portable, and the cost is a named refusal, never a file taken that should not be.
# A config is a pipeline config as LeRobot's `_is_processor_config` (`:1572-1590`) has it: an
# object whose `steps` is a list of objects, each holding the key `class` or `registry_name`.
# A step's `artifacts`, when present, must be an object (LeRobot calls `.items()` on it,
# `:1082-1083`).
PROCESSOR_CONFIGS = ("policy_preprocessor.json", "policy_postprocessor.json")
_OUTSIDE = "processor files must be regular files inside the policy"


def _processor_relative(value: Any, where: str) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise VlaError(f"{where} is {value!r}, not a relative path")
    windows, posix = PureWindowsPath(value), PurePosixPath(value)
    if (
        ":" in value
        or windows.drive
        or windows.root
        or posix.is_absolute()
        or ".." in posix.parts
        or ".." in windows.parts
    ):
        raise VlaError(f"{where} is {value!r}: a processor file must be inside the policy")
    return PurePosixPath(windows.as_posix())


def hub_cache_root() -> Path:
    """The folder huggingface_hub keeps its Hub cache in, read from the environment as
    huggingface_hub 2.6.0 reads it (`constants.py:159-183`: HF_HUB_CACHE, else
    HUGGINGFACE_HUB_CACHE, else HF_HOME/hub, HF_HOME defaulting to $XDG_CACHE_HOME/huggingface or
    ~/.cache/huggingface). This process does not import huggingface_hub."""
    home = os.path.expandvars(
        os.path.expanduser(
            os.getenv(
                "HF_HOME",
                os.path.join(
                    os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")),
                    "huggingface",
                ),
            )
        )
    )
    legacy = os.getenv("HUGGINGFACE_HUB_CACHE", os.path.join(home, "hub"))
    return Path(os.path.expandvars(os.path.expanduser(os.getenv("HF_HUB_CACHE", legacy))))


def _commit(name: str) -> bool:
    return len(name) == 40 and all(c in "0123456789abcdef" for c in name)


def hub_cache_repo(policy_dir: Path) -> Path | None:
    """The `models--<org>--<name>` folder, resolved, when `policy_dir` is a snapshot in this
    machine's Hub cache (`<hub_cache_root>/models--<org>--<name>/snapshots/<40-hex commit>`);
    else None."""
    real = policy_dir.resolve()
    repo = real.parent.parent
    if (
        _commit(real.name)
        and real.parent.name == "snapshots"
        and repo.name.startswith("models--")
        and repo.parent == hub_cache_root().resolve()
    ):
        return repo
    return None


def _hop(link: Path) -> Path:
    """Where the link `link` points, one step, as an absolute normalised path."""
    return Path(os.path.normpath(link.parent.resolve() / os.readlink(link)))


def _cache_link(repo: Path | None, path: Path) -> bool:
    """Whether `path` is a link a Hub cache snapshot of `repo` holds: its target a regular file in
    `repo/blobs/`, or a link there to a regular file in the cache-wide store
    `<cache>/blobs/<2 hex>/<hash>`."""
    if repo is None or not path.is_symlink():
        return False
    blob = _hop(path)
    if blob.parent != repo / "blobs":
        return False
    if blob.is_symlink():
        shared = _hop(blob)
        return (
            shared.parent.parent == repo.parent / "blobs"
            and shared.parent.name == shared.name[:2]
            and not shared.is_symlink()
            and shared.is_file()
        )
    return blob.is_file()


def _inside(policy_dir: Path, relative: PurePosixPath, where: str) -> Path:
    """`policy_dir / relative`, refused when a component below `policy_dir` is a symbolic link
    or the path resolves outside it. In a Hub cache snapshot (`hub_cache_repo`) a link into its
    repo's blobs is taken (`_cache_link`)."""
    cache = hub_cache_repo(policy_dir)
    current = policy_dir
    for part in relative.parts:
        current = current / part
        if current.is_symlink() and not _cache_link(cache, current):
            raise VlaError(f"{where}: {relative} is or passes through a symbolic link; {_OUTSIDE}")
    if _cache_link(cache, current):
        return current
    if current.exists() and not current.resolve().is_relative_to(policy_dir.resolve()):
        raise VlaError(f"{where}: {relative} resolves outside the policy; {_OUTSIDE}")
    return current


def _directory_files(policy_dir: Path, target: Path, where: str) -> list[str]:
    """Every file under the artifact directory `target`; any link (but a Hub cache snapshot's
    file links, as `_inside` takes them) or non-regular entry refused."""
    cache = hub_cache_repo(policy_dir)
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(target):
        for name in (*dirnames, *filenames):
            entry = Path(dirpath) / name
            shown = entry.relative_to(policy_dir).as_posix()
            if entry.is_symlink() and not _cache_link(cache, entry):
                raise VlaError(f"{where}: {shown} is a symbolic link; {_OUTSIDE}")
            if name in filenames and not entry.is_file():
                raise VlaError(f"{where}: {shown} is not a regular file; {_OUTSIDE}")
            if name in filenames:
                files.append(shown)
    return files


def processor_files(policy_dir: Path) -> list[str]:
    """Every processor file of `policy_dir` (`PROCESSOR_CONFIGS`, their steps' state files and
    declared artifacts), as sorted `/`-separated paths relative to it. `PROCESSOR_FILES_SOURCE`
    is the same function for a stage script.

    Raises `VlaError` naming the file: a config missing or not a pipeline config, a state file or
    artifact that is missing, outside the policy, a link, or an empty directory."""
    found: set[str] = set()
    for config_name in PROCESSOR_CONFIGS:
        config_path = _inside(policy_dir, PurePosixPath(config_name), config_name)
        if not config_path.is_file():
            raise VlaError(f"{config_name} is missing from the policy")
        config = _json_object(config_path)
        steps = config.get("steps") if config is not None else None
        if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
            raise VlaError(f"{config_name} is not a processor pipeline config (no list of steps)")
        found.add(config_name)
        for index, step in enumerate(steps):
            where = f"{config_name} step {index}"
            if not ("class" in step or "registry_name" in step):
                raise VlaError(f"{where} names neither a class nor a registry_name")
            state = step.get("state_file")
            if state is not None:
                relative = _processor_relative(state, f"{where} state_file")
                if not _inside(policy_dir, relative, where).is_file():
                    raise VlaError(f"{where} names state file {relative}, which is missing")
                found.add(relative.as_posix())
            artifacts = step.get("artifacts", {})
            if not isinstance(artifacts, dict):
                raise VlaError(f"{where} artifacts is not an object")
            for key, value in artifacts.items():
                relative = _processor_relative(value, f"{where} artifact {key!r}")
                target = _inside(policy_dir, relative, where)
                if target.is_file():
                    found.add(relative.as_posix())
                elif target.is_dir():
                    inside = _directory_files(policy_dir, target, where)
                    if not inside:
                        raise VlaError(f"{where} declares artifact {relative}, an empty directory")
                    found.update(inside)
                else:
                    raise VlaError(f"{where} declares artifact {relative}, which is missing")
    return sorted(found)


# `processor_files` as source for a stage script, standard library only; raises ValueError where
# the host function raises VlaError, and returns the same list (tests/test_vla_dataset.py).
PROCESSOR_FILES_SOURCE = r'''
import json as _processor_json
import os as _processor_os
from pathlib import Path as _ProcessorPath
from pathlib import PurePosixPath as _ProcessorPosix, PureWindowsPath as _ProcessorWindows

PROCESSOR_CONFIGS = ("policy_preprocessor.json", "policy_postprocessor.json")
_OUTSIDE = "processor files must be regular files inside the policy"


def _processor_relative(value, where):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where} is {value!r}, not a relative path")
    windows, posix = _ProcessorWindows(value), _ProcessorPosix(value)
    if (
        ":" in value
        or windows.drive
        or windows.root
        or posix.is_absolute()
        or ".." in posix.parts
        or ".." in windows.parts
    ):
        raise ValueError(f"{where} is {value!r}: a processor file must be inside the policy")
    return _ProcessorPosix(windows.as_posix())


def _hub_cache_root():
    expand = _processor_os.path
    home = expand.expandvars(
        expand.expanduser(
            _processor_os.getenv(
                "HF_HOME",
                expand.join(
                    _processor_os.getenv(
                        "XDG_CACHE_HOME", expand.join(expand.expanduser("~"), ".cache")
                    ),
                    "huggingface",
                ),
            )
        )
    )
    legacy = _processor_os.getenv("HUGGINGFACE_HUB_CACHE", expand.join(home, "hub"))
    return _ProcessorPath(
        expand.expandvars(expand.expanduser(_processor_os.getenv("HF_HUB_CACHE", legacy)))
    )


def _hub_cache_repo(policy_dir):
    real = policy_dir.resolve()
    repo = real.parent.parent
    if (
        len(real.name) == 40
        and all(c in "0123456789abcdef" for c in real.name)
        and real.parent.name == "snapshots"
        and repo.name.startswith("models--")
        and repo.parent == _hub_cache_root().resolve()
    ):
        return repo
    return None


def _hop(link):
    return _ProcessorPath(
        _processor_os.path.normpath(link.parent.resolve() / _processor_os.readlink(link))
    )


def _cache_link(repo, path):
    if repo is None or not path.is_symlink():
        return False
    blob = _hop(path)
    if blob.parent != repo / "blobs":
        return False
    if blob.is_symlink():
        shared = _hop(blob)
        return (
            shared.parent.parent == repo.parent / "blobs"
            and shared.parent.name == shared.name[:2]
            and not shared.is_symlink()
            and shared.is_file()
        )
    return blob.is_file()


def _inside(policy_dir, relative, where):
    cache = _hub_cache_repo(policy_dir)
    current = policy_dir
    for part in relative.parts:
        current = current / part
        if current.is_symlink() and not _cache_link(cache, current):
            raise ValueError(
                f"{where}: {relative} is or passes through a symbolic link; {_OUTSIDE}"
            )
    if _cache_link(cache, current):
        return current
    if current.exists() and not current.resolve().is_relative_to(policy_dir.resolve()):
        raise ValueError(f"{where}: {relative} resolves outside the policy; {_OUTSIDE}")
    return current


def _directory_files(policy_dir, target, where):
    cache = _hub_cache_repo(policy_dir)
    files = []
    for dirpath, dirnames, filenames in _processor_os.walk(target):
        for name in (*dirnames, *filenames):
            entry = _ProcessorPath(dirpath) / name
            shown = entry.relative_to(policy_dir).as_posix()
            if entry.is_symlink() and not _cache_link(cache, entry):
                raise ValueError(f"{where}: {shown} is a symbolic link; {_OUTSIDE}")
            if name in filenames and not entry.is_file():
                raise ValueError(f"{where}: {shown} is not a regular file; {_OUTSIDE}")
            if name in filenames:
                files.append(shown)
    return files


def processor_files(policy_dir):
    """Every processor file of `policy_dir`, sorted `/`-separated relative paths."""
    policy_dir = _ProcessorPath(policy_dir)
    found = set()
    for config_name in PROCESSOR_CONFIGS:
        config_path = _inside(policy_dir, _ProcessorPosix(config_name), config_name)
        if not config_path.is_file():
            raise ValueError(f"{config_name} is missing from the policy")
        try:
            config = _processor_json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            config = None
        steps = config.get("steps") if isinstance(config, dict) else None
        if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
            raise ValueError(f"{config_name} is not a processor pipeline config (no list of steps)")
        found.add(config_name)
        for index, step in enumerate(steps):
            where = f"{config_name} step {index}"
            if not ("class" in step or "registry_name" in step):
                raise ValueError(f"{where} names neither a class nor a registry_name")
            state = step.get("state_file")
            if state is not None:
                relative = _processor_relative(state, f"{where} state_file")
                if not _inside(policy_dir, relative, where).is_file():
                    raise ValueError(f"{where} names state file {relative}, which is missing")
                found.add(relative.as_posix())
            artifacts = step.get("artifacts", {})
            if not isinstance(artifacts, dict):
                raise ValueError(f"{where} artifacts is not an object")
            for key, value in artifacts.items():
                relative = _processor_relative(value, f"{where} artifact {key!r}")
                target = _inside(policy_dir, relative, where)
                if target.is_file():
                    found.add(relative.as_posix())
                elif target.is_dir():
                    inside = _directory_files(policy_dir, target, where)
                    if not inside:
                        raise ValueError(
                            f"{where} declares artifact {relative}, an empty directory"
                        )
                    found.update(inside)
                else:
                    raise ValueError(f"{where} declares artifact {relative}, which is missing")
    return sorted(found)
'''


def _episode_list(value: Any, where: str) -> list[int]:
    if not isinstance(value, list) or not all(
        isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in value
    ):
        raise VlaError(f"{where} must be a list of episode indices (non-negative integers)")
    if len(set(value)) != len(value):
        raise VlaError(f"{where} lists an episode more than once")
    return list(value)


@dataclass(frozen=True)
class VlaSplit:
    """The episode-level train/held-out split prepare wrote (`split.json`, schema 1)."""

    path: Path
    seed: int
    dataset: Mapping[str, Any]
    train_episodes: tuple[int, ...]
    heldout_episodes: tuple[int, ...]
    tasks: Mapping[str, Mapping[str, tuple[int, ...]]]
    raw: Mapping[str, Any]

    @property
    def repo_id(self) -> str | None:
        value = self.dataset.get("repo_id")
        return value if isinstance(value, str) else None

    @property
    def revision(self) -> str | None:
        value = self.dataset.get("revision")
        return value if isinstance(value, str) else None

    @property
    def local_path(self) -> str | None:
        value = self.dataset.get("path")
        return value if isinstance(value, str) else None


def split_dataset_spec(split: VlaSplit) -> dict[str, Any]:
    """What a script loads the split's dataset with: LeRobot's repo id, root and revision, and the
    digests prepare recorded, which the script holds the loaded dataset to (`check_metadata`)."""
    root = split.local_path
    repo_id = split.repo_id or f"local/{Path(root).name if root else 'dataset'}"
    # read_split has refused a split without these, so they are present and well formed.
    return {
        "repo_id": repo_id,
        "root": root,
        "revision": split.revision,
        "info_sha256": split.dataset["info_sha256"],
        "episodes_meta_sha256": split.dataset["episodes_meta_sha256"],
        "task_source": split.dataset["task_source"],
        "task_source_sha256": split.dataset.get("task_source_sha256"),
    }


def _check_digests(dataset: Mapping[str, Any], path: Path) -> None:
    """The digests `tune` and `verify` re-check the loaded dataset against (`DIGEST_SOURCE`)."""
    for key in ("info_sha256", "episodes_meta_sha256"):
        if not isinstance(dataset.get(key), str) or not _SHA256.fullmatch(dataset[key]):
            raise VlaError(f"{path}: dataset.{key} {dataset.get(key)!r} is not a sha256")
    source = dataset.get("task_source")
    if source not in TASK_SOURCES:
        raise VlaError(f"{path}: dataset.task_source is {source!r}, not one of {TASK_SOURCES}")
    digest = dataset.get("task_source_sha256")
    if source == "data":
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise VlaError(
                f"{path}: dataset.task_source_sha256 is {digest!r}; tasks read from data/ "
                "need the sha256 of the files they were read from"
            )
    elif digest is not None:
        raise VlaError(
            f"{path}: dataset.task_source_sha256 is {digest!r}; with tasks from meta/episodes "
            "the episode files' digest covers them, and it is null"
        )


def read_split(path: Path) -> VlaSplit:
    """Read and check a VLA `split.json`; any schema problem is a `VlaError` naming the field."""
    record = _json_object(path)
    if record is None:
        raise VlaError(f"{path}: not a readable JSON object")
    if record.get("kind") != SPLIT_KIND:
        raise VlaError(f"{path}: kind is {record.get('kind')!r}, not {SPLIT_KIND!r}")
    if record.get("schema") != SPLIT_SCHEMA:
        raise VlaError(
            f"{path}: schema {record.get('schema')!r}; this litetune reads {SPLIT_SCHEMA}"
        )
    seed = record.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise VlaError(f"{path}: seed must be an integer")
    dataset = record.get("dataset")
    if not isinstance(dataset, dict):
        raise VlaError(f"{path}: dataset must be an object")
    if not (isinstance(dataset.get("repo_id"), str) or isinstance(dataset.get("path"), str)):
        raise VlaError(f"{path}: dataset names neither a repo_id nor a path")
    _check_digests(dataset, path)
    train = _episode_list(record.get("train_episodes"), f"{path}: train_episodes")
    heldout = _episode_list(record.get("heldout_episodes"), f"{path}: heldout_episodes")
    if not train:
        raise VlaError(f"{path}: train_episodes is empty")
    if not heldout:
        raise VlaError(f"{path}: heldout_episodes is empty")
    shared = sorted(set(train) & set(heldout))
    if shared:
        raise VlaError(
            f"{path}: {len(shared)} episode(s) are in both train and held-out "
            f"(first {shared[:5]}); the split is by episode and must not overlap"
        )
    tasks_raw = record.get("tasks")
    if not isinstance(tasks_raw, dict):
        raise VlaError(f"{path}: tasks must be an object")
    tasks: dict[str, dict[str, tuple[int, ...]]] = {}
    for name, sides in tasks_raw.items():
        if not isinstance(sides, dict):
            raise VlaError(f"{path}: tasks[{name!r}] must be an object")
        tasks[name] = {
            side: tuple(_episode_list(sides.get(side, []), f"{path}: tasks[{name!r}].{side}"))
            for side in ("train", "heldout")
        }
    return VlaSplit(
        path=path,
        seed=seed,
        dataset=dataset,
        train_episodes=tuple(train),
        heldout_episodes=tuple(heldout),
        tasks=tasks,
        raw=record,
    )
