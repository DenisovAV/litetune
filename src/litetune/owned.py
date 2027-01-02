"""What a stage owns in its output folder, and how it writes and removes there.

One rule for `prepare`, `tune`, `convert litertlm` and `bundle`. Each keeps a
record in its output folder, under its own marker (`.litetune-prepare-run`,
`.litetune-tune-run`, `.litetune-convert-run`, `.litetune-bundle-run`), in one
format (`SCHEMA`):

    {"schema": "litetune.owned-folder/1",
     "files": {relative path: sha256 hex},
     "pending": {relative path: sha256 hex},      # only while files move in
     "dirs": [relative path, ...],                # only what `tune` lists
     "run_id": "...", "written_by": "..."}        # only `tune`'s

A path is the stage's own -- to replace, or to remove -- only when the record
lists it, it is a regular file reached through real folders (`lstat` on every
component below the output folder), and its sha256 is the recorded or the
pending one (`OwnedRecord.owns`). A name alone proves nothing. Every key is
checked when the record is read: a relative POSIX path, written plainly, under
a name the stage writes (`plain_key` and the stage's own `accepts`); a record
with any other key is refused whole, so it cannot point a removal outside the
folder. A pending digest is written before a file moves in, and cleared when
every file is in place (`expect`, `settle`), so a run stopped between the two
can run again in place.

Every write goes into a new file beside its destination, created with
`O_CREAT | O_EXCL` (`tempfile.mkstemp`), flushed, then renamed over it with
`os.replace`, never by opening what is there (`OWNED_PATHS_SOURCE`, which the
training scripts carry too, and `write_owned_file`, `rename_owned`).

The output folder itself may be a link (an output folder kept on another disk): every
stage resolves it once, when its request is made (`output_root`), and works under the folder
it points at. Below it, nothing is followed.

What this guards against: a user's mistake -- the wrong `--output-dir`, a
folder reused for something else, a file or a link put beside a run's outputs
-- and files no run wrote. It does not guard against a process that writes into
the folder while a run is going, nor against a record forged by hand: the
checks are made, and made again right before each write or removal, but what
happens between the check and the operation is not.
"""

from __future__ import annotations

import contextlib
import errno
import fnmatch
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA = "litetune.owned-folder/1"

# How a run writes and deletes under its output directory, and what of it is its
# own. Pasted into the training scripts that write there and run here (`OWNED`). Every file a run
# creates, replaces or removes there goes through these: none follows a symlink
# below the output directory, and none opens an existing path to write it -- a
# new file beside it is written and renamed over it. Uses `os`, `re`, `json`,
# `stat`, `tempfile` and `Path` from its host.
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


# The record of an output directory a `tune` run claimed.
OWN_MARKER = ".litetune-tune-run"


def record_saved(root, path):
    """List the directory `path` and its files in `root`'s record, when there is one: a run
    killed later, together with the parent that records what it wrote, can then be resumed."""
    import hashlib

    marker = root / OWN_MARKER
    if marker.is_symlink() or not marker.is_file():
        return
    record = json.loads(marker.read_text(encoding="utf-8"))
    dirs = set(record.get("dirs", []))
    dirs.add(path.relative_to(root).as_posix())
    for entry in sorted(path.rglob("*")):
        name = entry.relative_to(root).as_posix()
        if entry.is_symlink():
            continue
        if entry.is_dir():
            dirs.add(name)
        elif entry.is_file():
            digest = hashlib.sha256()
            with open(entry, "rb") as reader:
                for chunk in iter(lambda: reader.read(1 << 20), b""):
                    digest.update(chunk)
            record["files"][name] = digest.hexdigest()
    record["dirs"] = sorted(dirs)
    write_owned(root, marker, json.dumps(record, indent=1).encode("utf-8"))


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


def fresh_dir(root: Path, parent: str, prefix: str) -> Path:
    """A new folder of this run's own in `root / parent`, which is made if absent and never
    through a link (`make_owned_dir`): created by `tempfile.mkdtemp`, so nothing an earlier
    run or anyone else left there is reused, replaced or removed. What a run writes and
    removes inside it is its own by construction, with no record to keep."""
    where = Path(root) / parent
    make_owned_dir(Path(root), where)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=where))


def output_root(path: Path | str) -> Path:
    """The folder a stage works under for an `--output-dir` of `path`, decided once, when the
    request is made: `path` itself, or, when `path` is a link -- an output folder kept on
    another disk, say -- the folder it points at, resolved. Every write and removal is then
    checked by `lstat` below that folder (`link_below`, `check_owned`), so a link anywhere
    under the output folder is refused, never followed; only the root itself may be one."""
    path = Path(path)
    return Path(os.path.realpath(path)) if path.is_symlink() else path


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
MARKER: str = OWNED["OWN_MARKER"]
link_below: Callable[[Path, Path], Path | None] = OWNED["link_below"]
check_owned: Callable[[Path, Path], None] = OWNED["check_owned"]
make_owned_dir: Callable[[Path, Path], None] = OWNED["make_owned_dir"]
write_owned: Callable[[Path, Path, bytes], None] = OWNED["write_owned"]
unlink_owned: Callable[[Path, Path], None] = OWNED["unlink_owned"]


class RecordRefused(ValueError):
    """A folder's ownership record is there and cannot be trusted; the message says why.

    A `ValueError`, as the record readers it replaces raised, so a caller that
    catches those still does."""


class NotOurs(Exception):
    """Something is where a stage would write or remove, and it cannot be shown to be the
    stage's own, so it is left as it is."""


def _said(exc: BaseException) -> str:
    """An `OSError` without its file names: a staging file's path is this run's, not the
    reader's, and the message names the file it was moving already."""
    if isinstance(exc, OSError) and exc.strerror:
        return f"{type(exc).__name__}: {exc.strerror}"
    return f"{type(exc).__name__}: {exc}"


class ClaimedElsewhere(OSError):
    """A folder claimed without its lock whose record another run created first."""


def create_new(root: Path, path: Path, data: bytes) -> bool:
    """`data` as `path`, only where nothing is there: False when something is. Written beside
    and hard-linked into place, so a run killed while writing leaves nothing; created with
    `O_EXCL` where a disk has no hard links."""
    handle, temporary = tempfile.mkstemp(dir=str(Path(path).parent), prefix=".litetune-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
            return True
        except FileExistsError:
            return False
        except OSError:
            pass
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        return True
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temporary)


class InstallError(OSError):
    """A move into place failed part way: `installed` were moved, `missing` were not."""

    def __init__(self, message: str, installed: list[str], missing: list[str]) -> None:
        super().__init__(message)
        self.installed = installed
        self.missing = missing


def sha256_of(path: Path) -> str:
    """The sha256 of the bytes at `path`, as hex: the digest a record holds."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as reader:
        for chunk in iter(lambda: reader.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lstat_mode(path: Path) -> int | None:
    try:
        return os.lstat(path).st_mode
    except FileNotFoundError:
        return None


def regular_file(path: Path) -> bool:
    """A regular file, by `lstat`: not a link, not a folder."""
    mode = _lstat_mode(path)
    return mode is not None and stat.S_ISREG(mode)


def real_folder(path: Path) -> bool:
    """A folder, by `lstat`: not a link to one."""
    mode = _lstat_mode(path)
    return mode is not None and stat.S_ISDIR(mode)


def plain_key(key: object) -> bool:
    """Whether `key` can name a path inside a folder: a relative POSIX path, written
    plainly -- no `.`, `..` or empty part, no backslash, not absolute."""
    if not isinstance(key, str) or not key or key.startswith("/") or "\\" in key:
        return False
    return all(part not in ("", ".", "..") for part in key.split("/"))


def parents_real(root: Path, relative: str) -> bool:
    """Whether every folder from just below `root` down to `relative`'s parent is a real
    folder, by `lstat`. One that is absent is not; `link_below` lets a write make it."""
    current = Path(root)
    for part in relative.split("/")[:-1]:
        current = current / part
        if not real_folder(current):
            return False
    return True


class ReportNotRecorded(OSError):
    """A report installed in its folder whose record of ownership could not be written."""

    def __init__(self, path: Path, cause: BaseException) -> None:
        super().__init__(f"{path} was written, and its ownership record was not")
        self.path, self.cause = Path(path), cause


def failure_reason(exc: BaseException) -> str:
    """An exception as a report says it: its type and what went wrong, without the paths an
    `OSError` carries (a staging folder's name is this run's, not the reader's)."""
    if isinstance(exc, OSError) and exc.strerror:
        said = exc.strerror
    else:
        said = (str(exc).strip().splitlines() or [""])[0][:300]
    return f"{type(exc).__name__}: {said}" if said else type(exc).__name__


def report_unwritten(path: Path, exc: BaseException) -> str:
    """What a run says of a report it could not write, or wrote and could not record."""
    if isinstance(exc, ReportNotRecorded):
        return (
            f"{path} was written, but the folder's ownership record could not be updated "
            f"({failure_reason(exc.cause)}), so a later run may not take it as this stage's"
        )
    return (
        f"{path.name} could not be written into {path.parent} ({failure_reason(exc)}); "
        "this output is the run's only report"
    )


class OwnedRecord:
    """The record of what a stage wrote in `root`, in `root / marker` (`SCHEMA`).

    `accepts` is the stage's rule for which keys it can have written, on top of
    `plain_key`; `read` refuses a record with any other key. `files` are the
    recorded digests, `pending` the ones about to be put in place (`expect`),
    `dirs` the folders `tune` lists, `run_id` and `written_by` `tune`'s claim.
    """

    def __init__(
        self,
        root: Path,
        marker: str,
        accepts: Callable[[str], bool] | None = None,
    ) -> None:
        self.root = Path(root)
        self.marker = marker
        self.accepts = accepts
        self.files: dict[str, str] = {}
        self.pending: dict[str, str] = {}
        self.dirs: list[str] = []
        self.run_id: str | None = None
        self.written_by: str | None = None
        # Set for a folder claimed with no record in it: the first write creates the record
        # only where there is none, so a second run into the same folder fails, lock or not.
        self.create_only = False
        # The id of a run that could not lock the folder (`hold`), written until that run ends
        # (`release`): every other run refuses a record that still names one (`UnheldRecord`),
        # and only the run it names rewrites or clears it (`_ours_to_write`).
        self.unheld: str | None = None

    @property
    def path(self) -> Path:
        return self.root / self.marker

    def valid_key(self, key: object) -> bool:
        return (
            plain_key(key)
            and isinstance(key, str)
            and key.split("/")[0] != self.marker
            and (self.accepts is None or self.accepts(key))
        )

    @classmethod
    def read(
        cls, root: Path, marker: str, accepts: Callable[[str], bool] | None = None
    ) -> OwnedRecord:
        """The record in `root / marker`; an empty one when there is none. Raises
        `RecordRefused` for one that is not a regular file, not this schema, or that
        records a key this stage cannot have written or a digest that is not text."""
        record = cls(root, marker, accepts)
        path = record.path
        mode = _lstat_mode(path)
        if mode is None:
            return record
        if not stat.S_ISREG(mode):
            raise RecordRefused(f"{path} is not a regular file; move it away")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("schema") != SCHEMA:
                raise ValueError(f"not a {SCHEMA} record")
            files = data["files"]
            pending = data.get("pending", {})
            dirs = data.get("dirs", [])
            run_id = data.get("run_id")
            written_by = data.get("written_by")
            unheld = data.get("unheld")
            if (
                not isinstance(files, dict)
                or not isinstance(pending, dict)
                or not isinstance(dirs, list)
                or not (run_id is None or isinstance(run_id, str))
                or not (written_by is None or isinstance(written_by, str))
                or not (unheld is None or (isinstance(unheld, str) and unheld))
            ):
                raise ValueError(f"not a {SCHEMA} record")
        except (OSError, UnicodeDecodeError, ValueError, KeyError) as exc:
            raise RecordRefused(
                f"{path} cannot be read as a record of this stage's files ({exc}); move it away"
            ) from exc
        bad = [key for key in [*files, *pending, *dirs] if not record.valid_key(key)]
        if bad:
            raise RecordRefused(
                f"{path} records {', '.join(sorted(map(repr, bad))[:3])}, which is not a file "
                "this stage writes; move it away"
            )
        if not all(isinstance(d, str) for d in [*files.values(), *pending.values()]):
            raise RecordRefused(f"{path} records a digest that is not text; move it away")
        record.files = dict(files)
        record.pending = dict(pending)
        record.dirs = list(dirs)
        record.run_id = run_id
        record.written_by = written_by
        record.unheld = unheld
        return record

    @property
    def names(self) -> set[str]:
        """Every file the record lists, recorded or pending."""
        return {*self.files, *self.pending}

    def owns(self, name: str, also: Mapping[str, str] | None = None) -> bool:
        """Whether `name` is this stage's own: listed (or in `also`, digests this run put in
        place), a regular file reached through real folders, with a listed digest."""
        digests = {
            d
            for d in (
                self.files.get(name),
                self.pending.get(name),
                (also or {}).get(name),
            )
            if d is not None
        }
        if not digests or not plain_key(name):
            return False
        path = self.root / name
        if not parents_real(self.root, name) or not regular_file(path):
            return False
        return sha256_of(path) in digests

    def expect(self, entries: Mapping[str, str]) -> None:
        """Record `entries`, relative path to sha256, as about to be put in place.

        A pending digest this replaces whose bytes are still on disk -- a run
        stopped after that file moved in and before `settle` -- is recorded
        first, so a second stop does not disown a file litetune wrote."""
        self._check(entries)
        for key, digest in entries.items():
            earlier = self.pending.get(key)
            if earlier is not None and earlier != digest and self.owns(key):
                path = self.root / key
                if sha256_of(path) == earlier:
                    self.files[key] = earlier
        self.pending.update(entries)
        self.write()

    def settle(self, files: Mapping[str, str], *, replace_all: bool) -> None:
        """Make `files` recorded: the whole set (`replace_all`), clearing every pending
        digest; or added to what is there, clearing only the pending digests of `files`.

        One install settles its own entries and no other's: `convert` installs each
        recipe on its own, and a recipe stopped part way keeps its pending digests,
        so its files stay owned until it runs again, after another recipe settled."""
        self._check(files)
        if replace_all:
            self.files = dict(files)
            self.pending = {}
        else:
            self.files = {**self.files, **files}
            self.pending = {k: d for k, d in self.pending.items() if k not in files}
        self.write()

    def _check(self, entries: Iterable[str]) -> None:
        bad = [key for key in entries if not self.valid_key(key)]
        if bad:
            raise ValueError(f"{self.path} cannot record {bad[:3]}: not a file this stage writes")

    def as_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"schema": SCHEMA}
        if self.run_id is not None:
            body["run_id"] = self.run_id
        if self.written_by is not None:
            body["written_by"] = self.written_by
        if self.unheld:
            body["unheld"] = self.unheld
        if self.dirs:
            body["dirs"] = sorted(self.dirs)
        body["files"] = dict(sorted(self.files.items()))
        if self.pending:
            body["pending"] = dict(sorted(self.pending.items()))
        return body

    def write(self) -> None:
        """The record, through `write_owned`: a new file renamed over the old one; or, the first
        time for a folder claimed with no record (`create_only`), created where there is none."""
        data = json.dumps(self.as_dict(), indent=1).encode("utf-8")
        if not self.create_only:
            _ours_to_write(self.path)
        if self.create_only:
            make_owned_dir(self.root, self.root)
            check_owned(self.root, self.path)
            if not create_new(self.root, self.path, data):
                raise ClaimedElsewhere(
                    f"another litetune run claimed {self.root} while this one ran; pass a new "
                    "--output-dir"
                )
            self.create_only = False
            _mark_unheld(self)
            return
        write_owned(self.root, self.path, data)
        _mark_unheld(self)


# ---------------------------------------------------------------------------
# One destination at a time (`convert litertlm`'s source.json and templates)
# ---------------------------------------------------------------------------


def check_destination(path: Path, owned: Callable[[Path], bool]) -> None:
    """Raise `NotOurs` when `path` is a link, or exists and is not a regular file that
    `owned(path)` says is ours."""
    if Path(path).is_symlink():
        raise NotOurs(f"{path} is a link, and litetune never writes through one")
    if os.path.lexists(path) and not (regular_file(path) and owned(Path(path))):
        raise NotOurs(f"{path} is already there and is not one litetune wrote")


def has_schema(schema: object) -> Callable[[Path], bool]:
    """The `owned` rule of a stage whose file there is a JSON object naming `schema`: a file
    of that schema is the stage's own to replace, and anything else is not."""

    def ours(path: Path) -> bool:
        try:
            found = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return False
        return isinstance(found, dict) and found.get("schema") == schema

    return ours


def write_owned_file(path: Path, text: str, owned: Callable[[Path], bool]) -> None:
    """Write `text`, as UTF-8 bytes, to `path` through `write_owned`, after
    `check_destination`. Raises `OSError` for a write that fails, which leaves no
    temporary file behind."""
    path = Path(path)
    check_destination(path, owned)
    if not path.parent.is_dir():
        # A destination's folder is the caller's to make; this writes no folder.
        raise FileNotFoundError(f"{path.parent} is not a folder to write {path.name} into")
    write_owned(path.parent, path, text.encode("utf-8"))


def rename_owned(source: Path, destination: Path, owned: Callable[[Path], bool]) -> None:
    """Rename `source` onto `destination` with `os.replace`, after `check_destination`."""
    check_destination(destination, owned)
    os.replace(source, destination)


# ---------------------------------------------------------------------------
# A folder installed from a staging folder (`prepare`)
# ---------------------------------------------------------------------------


@dataclass
class OwnedFolder:
    """`root`, under `record`, written from a staging folder of this run's own.

    `files` are the names the stage writes at the top of `root`, `folders` the
    folders it writes files directly into, each relative to `root` (`video/frames`
    for one below another); a record naming anything else is refused (`claim`).
    Each file moves in with `os.replace` after its digest is recorded as pending,
    so a reader sees an old file or a new one, a run stopped part way can run
    again, and a link in the way is replaced rather than followed.
    """

    record: OwnedRecord
    files: tuple[str, ...] = ()
    folders: tuple[str, ...] = ()
    # What the previous run recorded, pending digests included, as claimed.
    previous: dict[str, str] = field(default_factory=dict)
    staging: Path | None = None
    # What this run moved into place, with its digest, and removed.
    moved: dict[str, str] = field(default_factory=dict)
    removed: set[str] = field(default_factory=set)
    # This claim's own id: what `release` gives back, and the mark of a claim without the lock.
    claim_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def root(self) -> Path:
        return self.record.root

    @property
    def marker(self) -> str:
        return self.record.marker

    @classmethod
    def claim(
        cls,
        root: Path,
        marker: str,
        files: Iterable[str] = (),
        folders: Iterable[str] = (),
        guarded: Iterable[str] = (),
    ) -> OwnedFolder:
        """The folder, with its previous run's record; refuses a folder that is someone
        else's. One that does not exist, or is empty, is claimed with no previous run;
        one that holds anything and no readable record is refused (`RecordRefused`).
        `guarded`, with what the previous run recorded, must be this stage's own or absent
        (`refuse_foreign`), checked inside the claim, so a refusal gives the folder back."""
        root = Path(root)
        files, folders = tuple(files), tuple(folders)

        def accepts(key: str) -> bool:
            parts = key.split("/")
            if len(parts) == 1:
                return parts[0] in files
            return "/".join(parts[:-1]) in folders

        root = output_root(root)
        key = _lock_key(root)
        took = key not in _HELD
        unheld = hold(root)
        try:
            folder = cls._claim(root, marker, files, folders, accepts, unheld)
            guarded = tuple(guarded)
            if guarded:
                folder.refuse_foreign([*guarded, *folder.previous])
        except BaseException:
            if took:
                _give_back(key)
            raise
        if took and key in _HELD:
            _OWNER[key] = folder.claim_id
        return folder

    @classmethod
    def _claim(
        cls,
        root: Path,
        marker: str,
        files: tuple[str, ...],
        folders: tuple[str, ...],
        accepts: Callable[[str], bool],
        unheld: str | None = None,
    ) -> OwnedFolder:
        if root.is_symlink() or (os.path.lexists(root) and not real_folder(root)):
            raise RecordRefused(f"{root} exists and is not a folder; name a new or empty folder")
        empty = cls(record=OwnedRecord(root, marker, accepts), files=files, folders=folders)
        # A folder with no record yet is this run's only by a record it creates itself, lock or
        # not: a run that holds the lock may still meet one that could not take it.
        empty.record.create_only = True
        if unheld is not None:
            empty.record.unheld = empty.claim_id
            _MARKS.add(empty.claim_id)
        if not real_folder(root):
            return empty
        held = sorted(entry.name for entry in root.iterdir())
        if not held:
            return empty
        if _marked(root / marker):
            raise UnheldRecord(unheld_record_refusal(root))
        if unheld is not None and os.path.lexists(root / marker):
            raise FolderInUse(unheld_refusal(root, unheld))
        if not regular_file(root / marker):
            more = f" and {len(held) - 5} more" if len(held) > 5 else ""
            raise RecordRefused(
                f"{root} holds {', '.join(held[:5])}{more}, and no record of an earlier run "
                f"({marker}). Name a new or empty folder, or move these away"
            )
        record = OwnedRecord.read(root, marker, accepts)
        if record.unheld:
            raise UnheldRecord(unheld_record_refusal(root))
        return cls(
            record=record,
            files=files,
            folders=folders,
            # A pending key counts only where its file is there: a run stopped
            # before moving it in wrote nothing at that name.
            previous={
                **record.files,
                **{k: d for k, d in record.pending.items() if os.path.lexists(root / k)},
            },
        )

    def release(self) -> None:
        """The folder given back for another process to claim (`release`): when the stage ends."""
        release(self.root, self.claim_id)

    def owned(self, relative: str) -> bool:
        """Whether `relative` is this stage's own: with the bytes this run moved there, or
        else the ones the previous run recorded (`OwnedRecord.owns`). This run's own
        moves count, so a failure handler can replace the report this run installed."""
        path = self.root / relative
        if relative in self.moved:
            return (
                parents_real(self.root, relative)
                and regular_file(path)
                and sha256_of(path) == self.moved[relative]
            )
        return self.record.owns(relative)

    def refuse_foreign(self, targets: Iterable[str]) -> None:
        """Raise `NotOurs` when any path among `targets` is below a link or a file, or
        exists and is not this stage's own file."""
        foreign = []
        for relative in sorted(set(targets)):
            path = self.root / relative
            if link_below(self.root, path.parent) is not None:
                foreign.append(f"{relative} (below a link or a file, not a folder)")
                continue
            if not os.path.lexists(path):
                continue
            if not self.owned(relative):
                kind = (
                    "a symbolic link"
                    if path.is_symlink()
                    else "a folder"
                    if path.is_dir()
                    else "not a regular file"
                    if not regular_file(path)
                    else "not one this stage recorded"
                    if relative not in self.previous and relative not in self.moved
                    else "changed since this stage wrote it"
                )
                foreign.append(f"{relative} ({kind})")
        if foreign:
            more = f" and {len(foreign) - 5} more" if len(foreign) > 5 else ""
            raise NotOurs(
                f"{self.root} holds {', '.join(foreign[:5])}{more}, where this run would write or "
                f"remove a file of its own; {self.marker} does not record them as this stage's. "
                "Move them away, or name another folder"
            )

    def stage(self) -> Path:
        """A staging folder of this run's own inside `root`."""
        make_owned_dir(self.root, self.root)
        if self.staging is None:
            self.staging = Path(tempfile.mkdtemp(prefix=f"{self.marker}-staging-", dir=self.root))
        return self.staging

    def install(self, relatives: Iterable[str]) -> list[str]:
        """Move each staged file to its place under `root`, in order; returns them.

        Each target is checked first (`refuse_foreign`), so nothing is moved when
        one of them is someone else's; each staged file's digest is recorded as
        pending before the first move; and the folders above each target are
        checked again right before it is moved.
        """
        order = list(relatives)
        self.refuse_foreign(order)
        if self.staging is None:
            raise RuntimeError("install() before stage(): there is nothing staged to move")
        staging = self.staging
        digests = {relative: sha256_of(staging / relative) for relative in order}
        installed: list[str] = []
        try:
            self.record.expect(digests)
        except OSError as exc:
            raise InstallError(
                f"recording what moves into {self.root} failed ({_said(exc)}); installed nothing",
                [],
                order,
            ) from exc
        for relative in order:
            target = self.root / relative
            try:
                # Made if absent, and checked by `lstat` from `root` down, right before the move.
                make_owned_dir(self.root, target.parent)
                os.replace(staging / relative, target)
            except OSError as exc:
                missing = order[len(installed) :]
                raise InstallError(
                    f"moving {relative} into {self.root} failed ({_said(exc)}); installed "
                    f"{', '.join(installed) or 'nothing'}, not {', '.join(missing)}",
                    installed,
                    missing,
                ) from exc
            installed.append(relative)
            self.moved[relative] = digests[relative]
            self.removed.discard(relative)
        return installed

    def remove_owned(self, relatives: Iterable[str]) -> tuple[list[str], list[str]]:
        """Remove each path that is still this stage's own; returns (removed, left)."""
        removed, left = [], []
        for relative in sorted(set(relatives)):
            if self.owned(relative):
                (self.root / relative).unlink()
                removed.append(relative)
                self.removed.add(relative)
            elif os.path.lexists(self.root / relative):
                left.append(relative)
        return removed, left

    def actual(self) -> dict[str, str]:
        """What is this stage's on disk now: the previous run's files still unchanged and
        not removed, and what this run moved into place."""
        files = {
            rel: sha256_of(self.root / rel)
            for rel in self.previous
            if rel not in self.moved and self.owned(rel)
        }
        files.update(self.moved)
        return files

    def record_files(self, files: Mapping[str, str]) -> None:
        """Write the record: `files`, relative path to sha256, are this stage's now."""
        make_owned_dir(self.root, self.root)
        self.record.settle(files, replace_all=True)

    def discard_staging(self) -> None:
        """Remove the staging folder this run created, and nothing else."""
        if self.staging is not None and real_folder(self.staging):
            shutil.rmtree(self.staging)
        self.staging = None


# ---------------------------------------------------------------------------
# A folder `tune` claims, and records after each run
# ---------------------------------------------------------------------------


def _matches(name: str, names: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in names)


def _tune_accepts(names: Sequence[str]) -> Callable[[str], bool]:
    return lambda key: _matches(key.split("/")[0], names)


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
    """Whether `key` can name an entry a `tune` run wrote: `plain_key`, under a name
    the run writes, and not the marker."""
    return OwnedRecord(Path("."), MARKER, _tune_accepts(names)).valid_key(key)


def read_record(out: Path, names: Sequence[str]) -> OwnedRecord:
    """`tune`'s record in `out`. Raises `RecordRefused` when it is not one this code
    wrote: a key that is not `valid_key` for `names` makes the whole record
    unreadable, so a record cannot point a run at anything outside what it writes."""
    return OwnedRecord.read(out, MARKER, _tune_accepts(names))


def write_marker(out: Path, run_id: str) -> None:
    """Write `MARKER` naming `run_id` and recording nothing yet, unless it is there.

    Whole or not at all, and by one run only, whether or not two runs share a lock folder
    (`hold`: another `LITETUNE_CACHE_DIR`, a container, a cache it cannot write): written
    beside, then hard-linked into place, which fails when the name exists. A run killed while
    writing leaves no marker. Where a disk has no hard links (exFAT, some network mounts), the
    marker is created exclusively instead (`O_EXCL`). A marker there already is this run's
    (a resumed run), or refused (`_refuse_another_run`)."""
    make_owned_dir(out, out)
    target = out / MARKER
    check_owned(out, target)
    record = OwnedRecord(out, MARKER)
    record.run_id = run_id
    record.written_by = "litetune tune"
    if run_id in _MARKS:
        record.unheld = run_id
    data = json.dumps(record.as_dict(), indent=1).encode("utf-8")
    handle, temporary = tempfile.mkstemp(dir=str(out), prefix=".litetune-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            _refuse_another_run(out, run_id)
        except OSError:
            _create_exclusively(out, target, data, run_id)
        _mark_unheld(record)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temporary)


def _create_exclusively(out: Path, target: Path, data: bytes, run_id: str) -> None:
    """`MARKER` created with `O_EXCL`, for a disk without hard links: still one run only, but
    a run killed between the create and the write leaves a marker that does not read."""
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        _refuse_another_run(out, run_id)
        return
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(target)
        raise


def _refuse_another_run(out: Path, run_id: str) -> None:
    """Nothing when `out`'s marker is `run_id`'s; `OwnedPathError` when it is another run's."""
    try:
        found = OwnedRecord.read(out, MARKER).run_id
    except RecordRefused as exc:
        raise OwnedPathError(f"{out / MARKER} could not be read ({exc})") from None
    if found != run_id:
        raise OwnedPathError(
            f"{out} was claimed by another run ({found}) after this one found it empty; two "
            "runs do not write into one folder. Pass a new --output-dir"
        )


def unrecorded(
    out: Path, names: Sequence[str], also: Callable[[Path], bool] | None = None
) -> list[Path]:
    """The entries under `names` the record does not vouch for: a symlink, a
    directory it does not list, a file it does not own (`OwnedRecord.owns`), or
    anything that is neither. `also` vouches for more: what a run that was
    stopped before it could record them leaves, checked by the caller's own rule."""
    record = read_record(out, names)
    dirs = set(record.dirs)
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
        elif not record.owns(rel):
            left.append(path)
    return left


def record_outputs(out: Path, names: Sequence[str], *, run_id: str) -> None:
    """Record in `MARKER` what is under `names` now: what this run wrote, since it
    started only over entries the record vouched for. Links are not recorded. A marker
    another run wrote (not naming `run_id`) is left as it is, untouched."""
    record = read_record(out, names)
    if record.run_id != run_id:
        return
    files: dict[str, str] = {}
    dirs: list[str] = []
    for path in written_entries(out, names):
        rel = path.relative_to(out).as_posix()
        if path.is_symlink():
            continue
        if path.is_dir():
            dirs.append(rel)
        elif regular_file(path):
            files[rel] = sha256_of(path)
    record.dirs = dirs
    record.settle(files, replace_all=True)


def remove_recorded(
    out: Path, names: Sequence[str], tops: Sequence[str], *, run_id: str
) -> list[Path]:
    """Remove what the record lists under the top-level names `tops`, so a rerun
    replaces an earlier run's outputs rather than mixing with them. Each file is
    checked again right before it goes (`OwnedRecord.owns`), and a directory goes
    only once it is empty. Raises `OwnedPathError` at the first entry that fails,
    with what went before it gone, and at once when the marker names another run than
    `run_id`: nothing of another run's is removed."""
    record = read_record(out, names)
    if record.run_id != run_id:
        raise OwnedPathError(f"{out / MARKER} is another run's; nothing it records is removed")
    removed: list[Path] = []
    for rel in sorted(record.names):
        if rel.split("/")[0] not in tops:
            continue
        path = out / rel
        if not os.path.lexists(path):
            continue
        check_owned(out, path)
        if not record.owns(rel):
            raise OwnedPathError(f"{path} is not what {MARKER} records; it is not removed")
        path.unlink()
        removed.append(path)
    for rel in sorted(record.dirs, key=lambda r: r.count("/"), reverse=True):
        if rel.split("/")[0] not in tops:
            continue
        path = out / rel
        if not os.path.lexists(path):
            continue
        check_owned(out, path)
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
    try:
        return _write_report(out, names, run_id, text, path)
    finally:
        # The report is the run's last write: the folder is given back (`hold`).
        if run_id is not None:
            release(out, run_id)


def _write_report(
    out: Path, names: Sequence[str], run_id: str | None, text: bytes, path: Path | None
) -> Path:
    target = Path(path) if path is not None else out / "tune.json"
    inside = os.path.abspath(target).startswith(os.path.abspath(out) + os.sep)
    if inside:
        if run_id is None:
            raise OwnedPathError(f"{out} is not this run's, so its report is not written there")
        write_marker(out, run_id)
        write_owned(out, target, text)
        try:
            record_outputs(out, names, run_id=run_id)
        except (OSError, RecordRefused, NotOurs) as exc:
            raise ReportNotRecorded(target, exc) from exc
    else:
        make_owned_dir(target.parent, target.parent)
        write_owned(target.parent, target, text)
    return target


def _claim(
    out: Path,
    names: Sequence[str],
    resume: bool = False,
    also: Callable[[str], Callable[[Path], bool]] | None = None,
    unheld: str | None = None,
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
            if _marked(marker):
                return None, unheld_record_refusal(out)
            if unheld is not None:
                # Without the lock, another run's id is never taken: only a marker this run
                # creates (`write_marker`, exclusively) makes the folder its own.
                return None, unheld_refusal(out, unheld)
            if not regular_file(marker):
                return None, f"{marker} is not a file litetune wrote"
            try:
                record = read_record(out, names)
            except RecordRefused as exc:
                return None, f"{out} could not be read ({exc})"
            if record.unheld:
                return None, unheld_record_refusal(out)
            run_id = record.run_id
            if not run_id:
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
    except (OSError, ValueError, RecordRefused) as exc:
        return None, f"{out} could not be read ({type(exc).__name__}: {exc})"
    return uuid.uuid4().hex, None


def claim(
    out: Path,
    names: Sequence[str],
    resume: bool = False,
    also: Callable[[str], Callable[[Path], bool]] | None = None,
) -> tuple[str | None, str | None]:
    """`_claim`, with `out` held for this process until `release(out, run_id)` or its end (`hold`):
    a second process that claims it while this one runs is refused, whether or not this one
    has written its marker yet."""
    key = _lock_key(out)
    took = key not in _HELD
    try:
        unheld = hold(out)
    except FolderInUse as exc:
        return None, str(exc)
    run_id, why = _claim(out, names, resume, also, unheld)
    if run_id is None:
        # Refused: nothing of this claim's to give back but a lock it took itself.
        if took:
            _give_back(key)
    else:
        if took and key in _HELD:
            _OWNER[key] = run_id
        if unheld is not None:
            # This run's id marks what it writes there (`write_marker`) until it ends.
            _MARKS.add(run_id)
    return run_id, why


# ---------------------------------------------------------------------------
# One process at a time in an output folder
# ---------------------------------------------------------------------------
#
# A lock on a file of litetune's cache folder named by the output folder's path, taken
# when a stage claims the folder and given back when the stage ends (`release`) -- or by
# the operating system, whenever the process ends, however it ends: so a run stopped by a
# crash or a kill leaves nothing that keeps the next one out, and `--resume` continues it.
# In the cache folder, not the output folder: a run refused before it writes leaves nothing
# there. Within one process a folder is held once, so a run that claims it again (a resume,
# a report written after the stage) is not refused by itself.

_HELD: dict[str, int] = {}
# The ids of this process's runs that could not lock their folder (`hold`), and the records
# it wrote naming one (`OwnedRecord.unheld`), cleared when it gives the folder back (`release`).
_MARKS: set[str] = set()
_MARKED: dict[str, set[Path]] = {}
# Which claim took each folder's lock: only that claim's `release` gives it back.
_OWNER: dict[str, str] = {}


class UnheldRecord(RecordRefused):
    """A folder whose record says a run that could not lock it has not ended."""


def unheld_record_refusal(root: Path) -> str:
    """Why a run leaves a folder whose record a run without the lock wrote and did not end."""
    return (
        f"{root} holds the record of a litetune run that could not lock it and has not ended: "
        "it may still be writing there, or it was stopped. Pass a new --output-dir"
    )


def _mark_of(path: Path) -> str | None:
    """The run id a record names in `unheld`, or None; a record that does not read has none."""
    try:
        if not regular_file(path):
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    mark = data.get("unheld") if isinstance(data, dict) else None
    return mark if isinstance(mark, str) and mark else None


def _marked(path: Path) -> bool:
    """Whether the record at `path` names a run without the lock that this process did not
    start: that run's, not this one's to take."""
    mark = _mark_of(path)
    return mark is not None and mark not in _MARKS


def _ours_to_write(path: Path) -> None:
    """Raise `ClaimedElsewhere` when the record at `path` names another run's mark: a run
    rewrites a record only when no other run without the lock is writing it."""
    if _marked(path):
        raise ClaimedElsewhere(
            f"{path} is the record of another litetune run that could not lock "
            f"{path.parent}; it is left as it is. Pass a new --output-dir"
        )


def _mark_unheld(record: OwnedRecord) -> None:
    if record.unheld:
        _MARKED.setdefault(record.unheld, set()).add(record.path)


def _clear_unheld(path: Path, mark: str) -> None:
    """`mark`, this run's, taken out of the record at `path` as the run ends; a record naming
    another mark is not touched, and one that cannot be read or rewritten keeps it, and the
    folder is refused as unfinished."""
    try:
        if not regular_file(path):
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("unheld") != mark:
            return
        del data["unheld"]
        write_owned(path.parent, path, json.dumps(data, indent=1).encode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        logger.warning("the record %s still says its run could not lock the folder: %s", path, exc)


class FolderInUse(RecordRefused):
    """An output folder another running litetune process holds."""


def _lock_key(root: Path) -> str:
    # Case folded on macOS: on its case-insensitive disks two spellings are one folder. On a
    # case-sensitive one this holds two folders whose names differ only in case as one, which
    # only refuses.
    key = os.path.normcase(os.path.realpath(os.path.abspath(root)))
    # Windows' `normcase` has lowered it already; Linux disks are case-sensitive.
    return key.casefold() if sys.platform == "darwin" else key


def _lock_dir() -> Path:
    # `envs.litetune_cache_root`, which imports this module.
    override = os.environ.get("LITETUNE_CACHE_DIR")
    if override:
        return Path(override) / "locks"
    home = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(home) / "litetune" / "locks"


# The errors a non-blocking lock gives when another process holds the file: `flock`'s
# EWOULDBLOCK (EAGAIN), and `msvcrt.locking`'s EACCES, or EDEADLOCK once its retries are spent.
_HELD_ELSEWHERE = frozenset(
    {errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES, getattr(errno, "EDEADLOCK", errno.EDEADLK)}
)


def _try_lock(fd: int) -> bool | OSError:
    """An exclusive lock on `fd`'s file, without waiting: True when this process has it,
    False when another does, and the error when the lock could not be asked for (ENOLCK on a
    network disk, say), which does not say whether another run has it."""
    try:
        # `sys.platform`, which the type checker narrows on; `os.name` too, which a test that
        # stands in for another platform's `sys.platform` does not change.
        if sys.platform == "win32":
            if os.name != "nt":
                return OSError(errno.ENOSYS, "no lock for this platform")
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            if os.name == "nt":
                return OSError(errno.ENOSYS, "no lock for this platform")
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        return False if exc.errno in _HELD_ELSEWHERE else exc
    return True


def hold(root: Path) -> str | None:
    """Hold `root` for this process: None when it does (or did already); `FolderInUse` when
    another process holds it. When it cannot be held at all -- a lock file that cannot be made
    (a read-only cache folder), or a lock the disk cannot give -- why, and the run goes on
    unheld: its claim then takes only a folder it creates the record of itself, exclusively,
    and refuses one another run has marked (`unheld_refusal`), whenever that marker came."""
    key = _lock_key(root)
    if key in _HELD:
        return None
    name = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32] + ".lock"
    try:
        folder = _lock_dir()
        folder.mkdir(parents=True, exist_ok=True)
        fd = os.open(folder / name, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        return f"the lock file could not be made in {_lock_dir()} ({exc.strerror or exc})"
    locked = _try_lock(fd)
    if isinstance(locked, OSError):
        os.close(fd)
        return f"the lock could not be taken in {_lock_dir()} ({locked.strerror or locked})"
    if not locked:
        os.close(fd)
        raise FolderInUse(
            f"{root} is in use by another litetune run that is still running; wait for it to "
            "end, or pass a new --output-dir"
        )
    _HELD[key] = fd
    return None


def unheld_refusal(root: Path, why: str) -> str:
    """Why a run that could not hold `root` (`hold`) leaves a folder another run marked."""
    return (
        f"{root} holds an earlier run's record, and whether that run is still writing there "
        f"cannot be told: {why}. Set LITETUNE_CACHE_DIR to a folder litetune can write in, on "
        "a disk that can lock files, or pass a new --output-dir"
    )


def release(root: Path, claimed: str) -> None:
    """What the claim `claimed` (a run id, or `OwnedFolder.claim_id`) took of `root` given
    back as its stage ends: its own mark taken out of the records it wrote (`OwnedRecord.
    unheld`), and the lock, when that claim took it (`hold`). Nothing of another claim's."""
    for path in sorted(_MARKED.pop(claimed, set())):
        _clear_unheld(path, claimed)
    _MARKS.discard(claimed)
    key = _lock_key(root)
    if _OWNER.get(key) == claimed:
        _give_back(key)


def _give_back(key: str) -> None:
    """The lock on a folder closed, and nothing else."""
    _OWNER.pop(key, None)
    fd = _HELD.pop(key, None)
    if fd is not None:
        with contextlib.suppress(OSError):
            os.close(fd)


def release_all() -> None:
    """Every folder this process holds given back: for a test, between runs."""
    for key in list(_HELD):
        with contextlib.suppress(OSError):
            os.close(_HELD.pop(key))
    _MARKS.clear()
    _MARKED.clear()
    _OWNER.clear()


def install_report(folder: OwnedFolder, name: str, text: str) -> None:
    """`text` as `name` in `folder`: staged, installed, and recorded. A failure after the
    install is `ReportNotRecorded`, so the caller does not say a written report was lost."""
    (folder.stage() / name).write_text(text, encoding="utf-8")
    folder.install([name])
    try:
        folder.record_files(folder.actual())
    except (OSError, RecordRefused, NotOurs) as exc:
        raise ReportNotRecorded(folder.root / name, exc) from exc
