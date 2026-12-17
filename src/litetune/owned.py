"""What a `tune` run may write into its output directory, and how.

Every `tune` path -- the LLM one (`tune`), the embedding one
(`embedding_tune`) and the VLA one (`vla_tune`) -- writes only into an output
directory that is new, empty, or one an earlier `tune` marked as its own with
`MARKER`. The marker is a record: the run id, and every directory and every
file, by sha256, a run wrote under the names its path writes. A run overwrites
or removes only an entry the record vouches for, and nothing through a symlink
below the output directory (`OWNED_PATHS_SOURCE`). A leaf module, so any stage
can import it.

What this guards against: a user's mistake -- the wrong `--output-dir`, a
directory reused for something else, a file or a link put beside a run's
outputs -- and files no run wrote. It does not guard against a process that
writes into the directory while a run is going, nor against a record forged
by hand: the checks are made, and made again right before each write or
removal, but what happens between the check and the operation is not.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import stat
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from litetune.storage import hash_file

# The record of an output directory a `tune` run claimed.
MARKER = ".litetune-tune-run"

# How a run writes and deletes under its output directory, and what of it is its
# own. Pasted into the training scripts that write there and run here (`OWNED`). Every file a run
# creates, replaces or removes there goes through these: none follows a symlink
# below the output directory, and none opens an existing path to write it -- a
# new file beside it is written and renamed over it. Uses `os`, `re`, `json`,
# `tempfile` and `Path` from its host.
OWNED_PATHS_SOURCE = r'''

class OwnedPathError(OSError):
    """A path under the output directory a run may not write or remove through."""


def link_below(root, path):
    """The first entry from just below `root` down to `path` that a write must not
    pass through: a symlink anywhere, `path` included, or a parent that exists and
    is not a directory. `None` when there is none. By `lstat`, component by
    component, so nothing on the way is followed."""
    current = Path(root)
    parts = Path(path).relative_to(root).parts
    for index, part in enumerate(parts):
        current = current / part
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(mode):
            return current
        if index < len(parts) - 1 and not stat.S_ISDIR(mode):
            return current
    return None


def check_owned(root, path):
    """Raise `OwnedPathError` when `link_below` finds something on the way to `path`.
    Called right before every write and removal, not only when the run starts."""
    link = link_below(root, path)
    if link is not None:
        raise OwnedPathError(
            "%s is a symlink, or not a directory on the way to %s, and a run writes nothing "
            "through one" % (link, path)
        )


def make_owned_dir(root, path):
    """`path`, a directory under `root`, made if it is not there; never through a link."""
    # As a parent of what is written into it: a file there is refused, not replaced.
    check_owned(root, Path(path) / "entry")
    Path(path).mkdir(parents=True, exist_ok=True)
    check_owned(root, path)


def write_owned(root, path, data):
    """Write the bytes `data` to `path` under `root`: into a new file beside it,
    flushed, then renamed over it -- never by opening what is there."""
    path = Path(path)
    make_owned_dir(root, path.parent)
    check_owned(root, path)
    if os.path.lexists(path) and not path.is_file():
        raise OwnedPathError("%s is not a file, and a run replaces only its own files" % path)
    handle, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=".litetune-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def unlink_owned(root, path):
    """Remove the file at `path` under `root`, if there is one; never through a link."""
    path = Path(path)
    check_owned(root, path)
    if not os.path.lexists(path):
        return
    if not path.is_file():
        raise OwnedPathError("%s is not a file, and a run removes only its own files" % path)
    path.unlink()


def save_dir(root, path):
    """`path` made ready to save a model into: under `root`, no link on the way,
    and none in it -- a save writes into whatever a name there points at."""
    make_owned_dir(root, path)
    linked = [entry for entry in Path(path).iterdir() if entry.is_symlink()]
    if linked:
        raise OwnedPathError("%s is a symlink, and a run writes nothing through one" % linked[0])


# What a run may delete from its checkpoint directory: the snapshots and the
# pointer it wrote, and nothing else.
OWN_SNAPSHOT_NAME = re.compile(r"step-\d{8}")
OWN_SNAPSHOT_FILES = ("weights.pt", "optimiser.pt", "rng.pt", "state.json", "manifest.json")
OWN_POINTER = "LATEST"


def snapshot_run_id(manifest):
    spec = manifest.get("spec") if isinstance(manifest, dict) else None
    return spec.get("run_id") if isinstance(spec, dict) else None


def own_snapshot(path, run_id):
    """Whether `path` is a snapshot this run wrote: a directory, not a link,
    named step-N, holding exactly a snapshot's five files, none a link, and a
    manifest naming `run_id`. An empty or incomplete one is not."""
    if path.is_symlink() or not path.is_dir() or not OWN_SNAPSHOT_NAME.fullmatch(path.name):
        return False
    children = list(path.iterdir())
    if sorted(child.name for child in children) != sorted(OWN_SNAPSHOT_FILES):
        return False
    if any(child.is_symlink() or not child.is_file() for child in children):
        return False
    try:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return snapshot_run_id(manifest) == run_id


def remove_snapshot(path):
    """Remove a snapshot `own_snapshot` vouched for, file by file, then the directory."""
    for name in OWN_SNAPSHOT_FILES:
        (path / name).unlink()
    path.rmdir()


def own_pointer(path):
    """Whether `path` is the pointer a run writes: a file, not a link, naming a step."""
    if path.name != OWN_POINTER or path.is_symlink() or not path.is_file():
        return False
    try:
        return bool(OWN_SNAPSHOT_NAME.fullmatch(path.read_text(encoding="utf-8").strip()))
    except (OSError, ValueError):
        return False


def remove_own_checkpoints(root, run_id, keep=None):
    """Remove the snapshots this run wrote under `root`, but `keep`, and with no
    `keep` the pointer naming one. Returns what was left in place, not the run's."""
    left = []
    for entry in sorted(root.iterdir()):
        if entry.name == keep or (keep is not None and entry.name == OWN_POINTER):
            continue
        if own_snapshot(entry, run_id):
            remove_snapshot(entry)
        elif keep is None and own_pointer(entry):
            entry.unlink()
        else:
            left.append(entry)
    return left
'''


OWNED: dict[str, Any] = {
    "os": os,
    "re": re,
    "json": json,
    "stat": stat,
    "tempfile": tempfile,
    "Path": Path,
}
exec(compile(OWNED_PATHS_SOURCE, "litetune owned paths", "exec"), OWNED)  # noqa: S102
OwnedPathError: type[OSError] = OWNED["OwnedPathError"]


def _matches(name: str, names: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in names)


def written_entries(out: Path, names: Sequence[str]) -> list[Path]:
    """Every entry at the top of `out` whose name matches one of `names` (a glob),
    and everything below it, links included and not followed."""
    found: list[Path] = []
    if not out.is_dir():
        return found
    for top in sorted(out.iterdir()):
        if top.name == MARKER or not _matches(top.name, names):
            continue
        found.append(top)
        if top.is_dir() and not top.is_symlink():
            for parent, dirnames, filenames in os.walk(top):
                found.extend(Path(parent) / n for n in sorted([*dirnames, *filenames]))
    return found


def valid_key(key: object, names: Sequence[str]) -> bool:
    """Whether `key` can name an entry a run wrote: a relative POSIX path, normalised,
    with no `..`, `.` or empty part, under a name the run writes."""
    if not isinstance(key, str) or not key or key.startswith("/") or "\\" in key:
        return False
    parts = key.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    return _matches(parts[0], names) and parts[0] != MARKER


def read_record(out: Path, names: Sequence[str]) -> dict[str, Any]:
    """The record in `MARKER`. Raises `ValueError` when it is not one this code wrote:
    a key that is not `valid_key` for `names` makes the whole record unreadable,
    so a record cannot point a run at anything outside what it writes."""
    data = json.loads((out / MARKER).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{out / MARKER} is not a record")
    files = data.get("files", {})
    dirs = data.get("dirs", [])
    if not isinstance(files, dict) or not isinstance(dirs, list):
        raise ValueError(f"{out / MARKER} is not a record")
    bad = [key for key in [*files, *dirs] if not valid_key(key, names)]
    if bad or not all(isinstance(digest, str) for digest in files.values()):
        raise ValueError(f"{out / MARKER} records {bad[:3] or 'a digest'} it cannot have written")
    return {**data, "files": dict(files), "dirs": list(dirs)}


def write_record(out: Path, record: Mapping[str, Any]) -> None:
    OWNED["write_owned"](out, out / MARKER, json.dumps(record, indent=2).encode("utf-8"))


def write_marker(out: Path, run_id: str) -> None:
    """Write `MARKER` naming `run_id` and recording nothing yet, unless it is there."""
    if os.path.lexists(out / MARKER):
        return
    OWNED["make_owned_dir"](out, out)
    write_record(out, {"run_id": run_id, "written_by": "litetune tune", "dirs": [], "files": {}})


def unrecorded(
    out: Path, names: Sequence[str], also: Callable[[Path], bool] | None = None
) -> list[Path]:
    """The entries under `names` the record does not vouch for: a symlink, a
    directory it does not list, a file it does not list or whose sha256 differs,
    or anything that is neither. `also` vouches for more: what a run that was
    stopped before it could record them leaves, checked by the caller's own rule."""
    record = read_record(out, names)
    files, dirs = record["files"], set(record["dirs"])
    left: list[Path] = []
    for path in written_entries(out, names):
        rel = path.relative_to(out).as_posix()
        if also is not None and not path.is_symlink() and also(path):
            continue
        if path.is_symlink():
            left.append(path)
        elif path.is_dir():
            if rel not in dirs:
                left.append(path)
        elif not path.is_file() or files.get(rel) != hash_file(path):
            left.append(path)
    return left


def record_outputs(out: Path, names: Sequence[str]) -> None:
    """Record in `MARKER` what is under `names` now: what this run wrote, since it
    started only over entries the record vouched for. Links are not recorded."""
    record = read_record(out, names)
    files: dict[str, str] = {}
    dirs: list[str] = []
    for path in written_entries(out, names):
        rel = path.relative_to(out).as_posix()
        if path.is_symlink():
            continue
        if path.is_dir():
            dirs.append(rel)
        elif path.is_file():
            files[rel] = hash_file(path)
    write_record(out, {**record, "dirs": dirs, "files": files})


def remove_recorded(out: Path, names: Sequence[str], tops: Sequence[str]) -> list[Path]:
    """Remove what the record lists under the top-level names `tops`, so a rerun
    replaces an earlier run's outputs rather than mixing with them. Each file is
    checked again right before it goes -- a regular file, no link on the way, the
    recorded sha256 -- and a directory goes only once it is empty. Raises
    `OwnedPathError` at the first entry that fails, with what went before it gone."""
    record = read_record(out, names)
    removed: list[Path] = []
    for rel, digest in sorted(record["files"].items()):
        if rel.split("/")[0] not in tops:
            continue
        path = out / rel
        if not os.path.lexists(path):
            continue
        OWNED["check_owned"](out, path)
        if not path.is_file() or hash_file(path) != digest:
            raise OwnedPathError(f"{path} is not what {MARKER} records; it is not removed")
        path.unlink()
        removed.append(path)
    for rel in sorted(record["dirs"], key=lambda r: r.count("/"), reverse=True):
        if rel.split("/")[0] not in tops:
            continue
        path = out / rel
        if not os.path.lexists(path):
            continue
        OWNED["check_owned"](out, path)
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
            removed.append(path)
    return removed


def write_report(
    out: Path, names: Sequence[str], run_id: str | None, text: bytes, path: Path | None = None
) -> Path:
    """Write a run's report: to `path`, or `out/tune.json`, always through `write_owned`.

    Inside `out` only for a run that claimed it (`run_id`), and recorded there;
    anywhere else, beside the file it replaces and never through a link at it.
    """
    target = Path(path) if path is not None else out / "tune.json"
    inside = os.path.abspath(target).startswith(os.path.abspath(out) + os.sep)
    if inside:
        if run_id is None:
            raise OwnedPathError(f"{out} is not this run's, so its report is not written there")
        write_marker(out, run_id)
        OWNED["write_owned"](out, target, text)
        record_outputs(out, names)
    else:
        OWNED["make_owned_dir"](target.parent, target.parent)
        OWNED["write_owned"](target.parent, target, text)
    return target


def claim(
    out: Path,
    names: Sequence[str],
    resume: bool = False,
    also: Callable[[str], Callable[[Path], bool]] | None = None,
) -> tuple[str | None, str | None]:
    """The run id `out` is this run's under, and `None`; or `None` and why not.

    New or empty: a new id, whose marker is written with the run's first file
    (`write_marker`), so a run refused before that leaves nothing. Marked: the
    marker's id, when the record vouches for every entry under `names`. Anything
    else is not litetune's to write into, and `resume` needs the marker.
    """
    marker = out / MARKER
    try:
        if os.path.lexists(out) and not out.is_dir():
            return None, f"{out} is not a directory"
        entries = sorted(out.iterdir()) if out.is_dir() else []
        if os.path.lexists(marker):
            if marker.is_symlink() or not marker.is_file():
                return None, f"{marker} is not a file litetune wrote"
            try:
                run_id = json.loads(marker.read_text(encoding="utf-8")).get("run_id")
            except (ValueError, AttributeError):
                run_id = None
            if not isinstance(run_id, str) or not run_id:
                return None, f"{marker} names no run id; litetune did not write it"
            left = unrecorded(out, names, also(run_id) if also is not None else None)
            if left:
                shown = ", ".join(str(p) for p in left[:5])
                more = f" and {len(left) - 5} more" if len(left) > 5 else ""
                return None, (
                    f"{shown}{more} in {out} is not what an earlier tune wrote there, as "
                    f"{MARKER} records it -- another file, a changed one, or a symlink -- and a "
                    "run overwrites or removes only what it recorded. Move it out of the output "
                    "directory, or pass a new --output-dir"
                )
            return run_id, None
        if entries and resume:
            return None, (
                f"--resume continues a run in the output directory it claimed, and {out} "
                f"holds no {MARKER}"
            )
        if entries:
            shown = ", ".join(entry.name for entry in entries[:5])
            more = f" and {len(entries) - 5} more" if len(entries) > 5 else ""
            return None, (
                f"{out} holds {shown}{more} and no {MARKER}: a run writes only into an output "
                "directory that is new, empty, or one an earlier tune wrote into. Pass a new or "
                "empty --output-dir"
            )
    except (OSError, ValueError) as exc:
        return None, f"{out} could not be read ({type(exc).__name__}: {exc})"
    return uuid.uuid4().hex, None
