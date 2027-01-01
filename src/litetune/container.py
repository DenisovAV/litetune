"""A step this host cannot run, run in a Linux container on it.

Two steps need what a Mac does not have. The Qualcomm compiler is a Linux x86-64 program (it ships
in ai-edge-litert's manylinux x86-64 wheel only), and LIBERO's simulator environment is built on
Linux only. Where a local Docker answers, litetune runs those steps in a Linux container by
itself; where none answers, the stage refuses as it always did. There is no flag.

- **Plan** (`plan`): the platform (`linux/<arch>`), whether this machine emulates it, the Docker
  that answered, and the image. An environment runs natively where it is built on the host's own
  architecture; a step that needs a program built for one architecture names it (`arch`).
- **Image** (`dockerfile`): written by litetune -- `BASE_IMAGE` pinned by its multi-platform
  index digest, the environment's Debian `system_requirements` from the image's own bookworm
  sources, litetune's two dependencies -- and tagged with the hash of its text and platform.
  Built once and found again by that tag; no public image is pulled under its own tag (a
  `--platform` pull of a tag replaces the local image of the other architecture, which other
  containers may be using). The Debian versions installed are read back (`dpkg-query`) and
  recorded.
- **Environments**: litetune's own `StageEnv`, provisioned inside by the same code as on a Linux
  host (`python -m litetune.container provision NAME`), in a named volume per architecture. Its
  identity, readiness and versions are read inside: the host's `StageEnv.identity` hashes the
  host's Python. Nothing with thousands of files is put on a folder shared with the host: Docker on
  macOS keeps every shared file the VM has touched open on the Mac, and an `npm ci` on a shared
  folder used up macOS's vnodes and took a machine down (2026-11-17).
- **Folders**: a step names what it reads (mounted read-only) and what it writes; nothing else is
  mounted, each at its own absolute path, so arguments and spec files need no rewriting.
  A file is mounted as itself, a folder whole. `checked_mounts` refuses `/`, the home folder
  itself, the environment cache and anything holding it, and a path with a comma (`--mount` splits
  on them); a path reached through a link is mounted from where it is, at the path the step was
  given (`/tmp` on macOS is `/private/tmp`). Before each step a probe container reads, in every
  folder the step writes, a nonce litetune wrote there and writes one back, and in every folder
  it only reads finds a name the host found there, writing nothing into it: Docker on macOS sees
  only the folders its VM shares, and a step whose output stayed in the VM would otherwise
  "pass". litetune's own package is mounted read-only from a copy in the work folder
  (`Plan.package_copy`), and no step may write into or above the copies.
- **Docker**: the endpoint `docker context inspect` resolves is checked to be a local socket
  before any daemon is asked anything, and every later command is sent to it (`pinned`).
- **Lifetime**: `docker create` (the id comes back at once; a random name; labels with litetune's
  pid and start time), then `docker start -a`, then `docker rm -f` by id whatever happened. Ending
  the client does not end a container, so litetune also keeps a heartbeat file, its name the
  step's own, in the step's first written folder (a new one under `work_root` for a step that
  writes none), and the entry inside stops the step when it has not changed for
  `HEARTBEAT_STALE_S`: a litetune killed outright still ends its container. Containers a litetune
  that is gone left behind are named before each provisioning (`left_behind`), never removed.
- **Hosts**: containers are started on a Mac only (`HOST_SYSTEMS`): that is where these steps
  have run in one.

Emulated x86-64 (qemu-user) before qemu 7.2 has no priority-inheritance futexes; the Qualcomm
compiler's logger stops on `FUTEX_LOCK_PI` there. The compile step probes for them inside the
container (`PI_PROBE`) and, only where the probe fails, runs the compiler with `NOPI_LIBRARY`
preloaded: a `pthread_mutexattr_setprotocol` that leaves its mutexes ordinary ones. The record
names that workaround (`PI_WORKAROUND`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import platform as _platform
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Final, Protocol

from litetune import envs, wheels

logger = logging.getLogger(__name__)

DOCKER: Final = "docker"
# python:3.12-slim-bookworm's multi-platform index (linux/amd64 and linux/arm64 among its images),
# read 2026-12-28 from `docker image inspect` of a pull on this project's Mac.
BASE_IMAGE: Final = (
    "python:3.12-slim-bookworm@sha256:"
    "632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2"
)
BASE_PYTHON: Final = (3, 12)
# litetune's own dependencies (pyproject.toml), exact in the image.
PYTHON_REQUIREMENTS: Final = ("pyyaml==6.0.3", "packaging==26.3")
IMAGE_REPOSITORY: Final = "litetune-stage"
ENV_ROOT: Final = "/litetune/envs"
HOME: Final = "/litetune/home"
NOPI_LIBRARY: Final = "/opt/litetune/nopi.so"
NOPI_SOURCE: Final = (
    "#include <pthread.h>\n"
    "int pthread_mutexattr_setprotocol(pthread_mutexattr_t *a, int p) "
    "{ (void)a; (void)p; return 0; }\n"
)
PI_WORKAROUND: Final = "pi-mutex-noop"
# FUTEX_LOCK_PI (6) on a word nobody holds: the kernel takes it and answers 0; qemu-user before
# 7.2 answers ENOSYS. SYS_futex is 202 on x86-64 and 98 on aarch64.
PI_PROBE: Final = (
    "import ctypes, os, platform\n"
    "libc = ctypes.CDLL(None, use_errno=True)\n"
    "number = {'x86_64': 202, 'aarch64': 98}[platform.machine()]\n"
    "word = ctypes.c_uint32(0)\n"
    "got = libc.syscall(number, ctypes.byref(word), 6, 0, None, None, 0)\n"
    "print('pi-futex', 'ok' if got == 0 else os.strerror(ctypes.get_errno()))\n"
)
HEARTBEAT_NAME: Final = ".litetune-heartbeat"
# Where a step that writes no folder keeps its heartbeat: under litetune's cache, which a shared
# folder must hold anyway, beside and not inside its environments.
WORK_FOLDER: Final = "container-work"
# Where litetune's own package is mounted: the package alone, so the host's other site-packages
# never shadow the image's.
PACKAGE_ROOT: Final = "/litetune/pkg"
# The systems litetune starts containers on: macOS, where these steps have run in one (2026-12-28).
# A Windows path is no container's, and on Linux the steps run on the host.
HOST_SYSTEMS: Final = ("darwin",)
HEARTBEAT_EVERY_S: Final = 10.0
HEARTBEAT_STALE_S: Final = 90.0
NONCE_PREFIX: Final = ".litetune-nonce-"
LABEL: Final = "litetune.stage"
# The host's variables a step may need, passed by name so their values are not in docker's
# arguments, which `ps` shows: the token among them.
PASSED_VARIABLES: Final = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_HUB_OFFLINE",
    "HF_ENDPOINT",
    "LITETUNE_ALLOW_MISSING_WHEELS",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
)
PROBE_TIMEOUT_S: Final = 30
BUILD_TIMEOUT_S: Final = 3600
# How much longer provisioning gets in an emulated container than `envs.PROVISION_TIMEOUT_S`: on
# 2026-12-28, under qemu-x86_64 7.0 on an M4 Mac mini, building ai-edge-litert-sdk-qualcomm 2.4.1
# alone (QAIRT's 3 GB download and unpacking) took about 35 minutes, past the 30 the host gets.
EMULATED_SLOWDOWN: Final = 4
_MACHINES: Final = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}


# `sh -c SHARED_PROBE sh TOKEN NAME FOLDER MODE ENTRY SHA [FOLDER MODE ENTRY SHA ...]`: a written
# folder ("rw") holds NAME with TOKEN in it and gets NAME.back written back; a folder only read
# ("ro") holds ENTRY, a name the host found in it, and where SHA is not "-" the SHA-256 of
# ENTRY's first `PROBE_BYTES` bytes is SHA: the same file, not one of the same name in another
# tree. Nothing is written into a folder only read: a run killed mid-probe leaves no file in a
# model's folder.
SHARED_PROBE = """token=$1; name=$2; shift 2
while [ $# -gt 3 ]; do
  if [ "$2" = rw ]; then
    [ "$(cat "$1/$name" 2>/dev/null)" = "$token" ] || { printf 'unshared %s\\n' "$1"; exit 3; }
    printf '%s\\n' "$token" > "$1/$name.back" || exit 3
  elif [ "$4" = - ]; then
    { [ -e "$1/$3" ] || [ -L "$1/$3" ]; } || { printf 'unshared %s\\n' "$1"; exit 3; }
  else
    { [ -f "$1/$3" ] && [ -r "$1/$3" ]; } || { printf 'unshared %s\\n' "$1"; exit 3; }
    said=$(head -c 4096 "$1/$3" 2>/dev/null | sha256sum | cut -d' ' -f1)
    [ "$said" = "$4" ] || { printf 'unshared %s\\n' "$1"; exit 3; }
  fi
  shift 4
done"""
# How much of a file the probe of a folder only read compares (`SHARED_PROBE`).
PROBE_BYTES: Final = 4096


# What docker says at `create` of a folder it does not share: Colima (its machine has no such
# path) and Docker Desktop ("Mounts denied: ... is not shared from the host").
_UNSHARED_SAID = ("does not exist", "mounts denied")
NOT_SHARED = (
    "a folder of the step is not shared with docker's machine, so a container would not see it "
    "and its output would stay inside docker's VM. Share it in docker's settings (with Colima, "
    "`mounts` in its colima.yaml), or use a folder under one that is shared"
)


class ContainerError(RuntimeError):
    """Docker did not do what was asked, before the step began; the message carries its words.
    `proc` is the step's `start -a` where docker could not say whether it started the container."""

    def __init__(self, message: str, proc: subprocess.CompletedProcess[str] | None = None):
        super().__init__(message)
        self.proc = proc


def ran_if_reported(exc: ContainerError, report: Path) -> subprocess.CompletedProcess[str]:
    """The step's own exit where docker could not say whether it started the step's container
    and `report`, which the caller removed before the run, is there again: the step ran and
    wrote it. Otherwise `exc` as it was."""
    if exc.proc is not None and os.path.lexists(report):
        return exc.proc
    raise exc


class Runner(Protocol):
    """How docker is called: a short command, and the step itself (`attached`)."""

    def __call__(
        self, argv: Sequence[str], timeout: float | None, stdin: str | None = None
    ) -> subprocess.CompletedProcess[str]: ...


# What a build for another machine than docker's own needs (`Plan._buildx_missing`).
BUILDX_NEEDED: Final = (
    "Install docker's buildx plugin (Homebrew: `brew install docker-buildx`, then list "
    "/opt/homebrew/lib/docker/cli-plugins under cliPluginsExtraDirs in ~/.docker/config.json)."
)


# DOCKER_BUILDKIT values docker reads as false (Go's strconv.ParseBool): its legacy builder.
_BUILDKIT_OFF: Final = ("0", "f", "F", "false", "FALSE", "False")


# What would send a docker command to another daemon than the endpoint a plan checked and
# pinned (`pinned`): never passed on to docker.
_UNPINNED_VARIABLES: Final = ("DOCKER_CONTEXT", "DOCKER_HOST")


def docker_environment() -> dict[str, str]:
    """This process's environment for a pinned docker command: less `_UNPINNED_VARIABLES`, and
    BUILDX_BUILDER=default, the pinned engine's own builder, where a builder chosen in the
    environment or with `docker buildx use` would send a build elsewhere (buildx goes by
    BUILDX_BUILDER under -H). The legacy builder, where the docker command has no buildx,
    does not read it. A variable, not `--builder`: the legacy builder refuses that flag."""
    kept = {k: v for k, v in os.environ.items() if k not in _UNPINNED_VARIABLES}
    return {**kept, "BUILDX_BUILDER": "default"}


def run_docker(
    argv: Sequence[str], timeout: float | None, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    """A short docker command, its output captured. A pinned one (`docker -H`) without
    `_UNPINNED_VARIABLES`; the first, `context inspect`, reads them."""
    argv = list(argv)
    return subprocess.run(
        argv,
        env=docker_environment() if argv[1:2] == ["-H"] else None,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def run_attached(
    argv: Sequence[str], timeout: float | None, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    """The step's `docker start -a`: guarded as every stage process is (`envs._run_guarded`)."""
    return envs._run_guarded(list(argv), timeout)


@dataclass(frozen=True)
class Docker:
    short: Runner = run_docker
    attached: Runner = run_attached


def pinned(docker: Docker, endpoint: str) -> Docker:
    """`docker` with every command sent to `endpoint` (`docker -H`), whatever DOCKER_HOST,
    DOCKER_CONTEXT or the current context say by then: the daemon the local-only check passed
    is the one every later step talks to."""

    def at(runner: Runner) -> Runner:
        def run(
            argv: Sequence[str], timeout: float | None, stdin: str | None = None
        ) -> subprocess.CompletedProcess[str]:
            argv = list(argv)
            return runner([argv[0], "-H", endpoint, *argv[1:]], timeout, stdin)

        return run

    return Docker(short=at(docker.short), attached=at(docker.attached))


@dataclass(frozen=True)
class Runtime:
    """The Docker that answered."""

    version: str
    arch: str  # "amd64" or "arm64", as Docker's platforms name them
    cpus: int
    memory: int
    endpoint: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": "docker",
            "version": self.version,
            "arch": self.arch,
            "cpus": self.cpus,
            "memory_bytes": self.memory,
            # The kind only: the socket's path is this machine's (a report names no local path).
            "endpoint": self.endpoint.split("://", 1)[0],
        }


# How much of the end of what docker said `_tail` masks: a build's output runs to megabytes.
_TAIL_WINDOW: Final = 64 * 1024


def _tail(proc: subprocess.CompletedProcess[str], limit: int = 600) -> str:
    """The end of what docker said, credentials masked (`envs._masked`) before it is cut to
    `limit`: a cut could split a value from its name. First only its last `_TAIL_WINDOW`
    characters, from a line's start: masking goes by lines, so a name and its value are never
    parted there."""
    said = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
    if len(said) > _TAIL_WINDOW:
        said = said[-_TAIL_WINDOW:]
        if "\n" not in said:
            # One line longer than the window: where its credential's name was is cut away.
            return (
                f"exit {proc.returncode}; docker said one line of {_TAIL_WINDOW} characters "
                "or more, not shown"
            )
        said = said.split("\n", 1)[1]
    return envs._masked(said)[-limit:] or f"exit {proc.returncode}"


def _local(endpoint: str) -> bool:
    return endpoint.startswith(("unix://", "npipe://"))


def _host_system() -> str:
    return sys.platform


# Under the work folder: litetune's package, one copy per content (`Plan.package_copy`).
PACKAGE_COPIES: Final = "package"


# A package copy being made, or put aside to be removed: `STAGING_PREFIX<pid>-<random>`.
STAGING_PREFIX: Final = ".copy-"
_STAGING_NAME: Final = re.compile(re.escape(STAGING_PREFIX) + r"([1-9][0-9]{0,9})-[0-9a-f]{8}")
# The largest pid a staging name may carry: a 32-bit pid_t's.
_PID_MAX: Final = 2**31 - 1


def _same_copy(place: Path, wanted: Mapping[str, str]) -> bool:
    """Whether `place` holds `litetune/` with exactly `wanted`'s files (path to SHA-256) and no
    link anywhere, `place` itself included."""
    copy = place / "litetune"
    if os.path.islink(place) or os.path.islink(copy) or not copy.is_dir():
        return False
    found: dict[str, str] = {}
    for top, folders, names in os.walk(copy, followlinks=False):
        for name in folders + names:
            if os.path.islink(os.path.join(top, name)):
                return False
        for name in names:
            path = Path(top, name)
            if not path.is_file():
                return False
            found[path.relative_to(copy).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found == dict(wanted)


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """`path` locked for this process (`flock`) while the block runs: the other runs that ask
    wait. Container steps start on a Mac only (`HOST_SYSTEMS`); elsewhere nothing is locked.
    Opened never through a link (O_NOFOLLOW) and only as a regular file: `ContainerError` for
    anything else at that name."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise ContainerError(f"the package copy's lock {path} could not be opened: {exc}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ContainerError(f"the package copy's lock {path} is not a regular file")
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _reclaim(root: Path) -> None:
    """Remove the staging folders under `root` (`STAGING_PREFIX`) whose process is gone: what a
    run killed while it copied left. Only litetune's own names, and never this process's."""
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        named = _STAGING_NAME.fullmatch(name)
        if named is None:
            continue  # not a name litetune gives: kept
        pid = int(named.group(1))
        if not 0 < pid <= _PID_MAX or pid == os.getpid() or _pid_alive(pid):
            continue
        path = root / name
        if os.path.islink(path):
            with contextlib.suppress(OSError):
                path.unlink()
            continue
        shutil.rmtree(path, ignore_errors=True)


def _package_files(source: Path) -> list[Path]:
    """Every file of the package at `source` but compiled bytecode, sorted."""
    return sorted(
        p
        for p in source.rglob("*")
        if p.is_file() and "__pycache__" not in p.relative_to(source).parts
    )


def _an_entry(folder: str) -> tuple[str, str] | None:
    """A name in `folder` and the SHA-256 of its first `PROBE_BYTES` bytes: the first regular
    file in order that is not empty (an empty file's hash says nothing of which tree it is
    in), else the first name with "-" (its name only). None for an empty folder or one not
    listed."""
    try:
        names = sorted(n for n in os.listdir(folder) if not n.startswith(NONCE_PREFIX))
    except OSError:
        return None
    for name in names:
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or os.path.islink(path):
            continue
        try:
            if os.path.getsize(path) == 0:
                continue
            with open(path, "rb") as handle:
                return name, hashlib.sha256(handle.read(PROBE_BYTES)).hexdigest()
        except OSError:
            continue  # gone, or not readable here: the next one
    return (names[0], "-") if names else None


def work_root() -> Path:
    """Where container steps keep their own work first: beside litetune's environments."""
    return envs.litetune_cache_root() / WORK_FOLDER


def work_roots() -> list[Path]:
    """Where a plan looks for a work folder docker shares (`Plan.work_root`), in order. On a
    Mac, after litetune's cache, the user's own cache folder: Colima shares the home folder
    and Docker Desktop /Users, as they come, where a cache moved to another disk is not."""
    found = [work_root()]
    if _host_system() == "darwin":
        found.append(Path.home() / "Library" / "Caches" / "litetune" / WORK_FOLDER)
    # Absolute: a container's mount destination must be, and a relative LITETUNE_CACHE_DIR is not.
    return list(dict.fromkeys(Path(os.path.abspath(f)) for f in found))


def _signalled(returncode: int) -> int:
    """A container's exit as the host reads one: 128+n, how the entry inside (`main`) and
    `--init` report a child that signal n ended, is -n."""
    if 128 < returncode < 128 + signal.NSIG:
        return 128 - returncode
    return returncode


def probe_runtime(docker: Docker) -> Runtime | str:
    """The local Docker this host has, or why there is none (a clause)."""
    try:
        context = docker.short(
            [DOCKER, "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
            PROBE_TIMEOUT_S,
        )
        # The endpoint the docker command itself resolved, whichever of DOCKER_HOST,
        # DOCKER_CONTEXT and the current context it went by (docker 29.9.1: DOCKER_HOST first,
        # as the `default` context), never one read here. Checked before any daemon is asked
        # anything, and then pinned (`pinned`): every later command goes to it alone.
        endpoint = (context.stdout or "").strip()
        if context.returncode != 0 or not endpoint:
            return f"docker context inspect failed: {_tail(context, 300)}"
        if not _local(endpoint):
            return (
                f"docker's endpoint is {envs._masked(endpoint)!r}, not a local socket: the "
                "folders litetune mounts are this machine's"
            )
        docker = pinned(docker, endpoint)
        fmt = "{{.ServerVersion}}|{{.Architecture}}|{{.NCPU}}|{{.MemTotal}}|{{.OSType}}"
        info = docker.short([DOCKER, "info", "--format", fmt], PROBE_TIMEOUT_S)
    except FileNotFoundError:
        return "there is no docker command"
    except subprocess.TimeoutExpired:
        return f"docker did not answer within {PROBE_TIMEOUT_S}s"
    except OSError as exc:
        return f"docker could not be started: {exc}"
    parts = (info.stdout or "").strip().split("|")
    if info.returncode != 0 or len(parts) != 5:
        return f"docker info failed: {_tail(info, 300)}"
    version, machine, cpus, memory, os_type = (p.strip() for p in parts)
    arch = _MACHINES.get(machine.lower())
    if os_type != "linux" or arch is None:
        return f"docker runs {os_type} {machine} containers, not Linux x86-64 or arm64 ones"
    try:
        return Runtime(version, arch, int(cpus), int(memory), endpoint)
    except ValueError:
        return f"docker info answered {info.stdout.strip()!r}"


def linux_host(arch: str, python: tuple[int, int] = BASE_PYTHON) -> wheels.Host:
    """`BASE_IMAGE`'s interpreter on `arch` as pip sees it: CPython 3.12 on glibc 2.36 (Debian
    bookworm), so every manylinux tag from 2_36 down, and the plain linux one."""
    machine = "x86_64" if arch == "amd64" else "aarch64"
    platforms = [f"manylinux_2_{minor}_{machine}" for minor in range(36, 16, -1)]
    platforms += [f"manylinux2014_{machine}", f"linux_{machine}"]
    return wheels.Host.of(platforms, python)


def builds_on(env: envs.StageEnv, arch: str) -> str | None:
    """Why `env` is not built in a Linux `arch` container, or None: its own rule (`container_on`,
    else `only_on`), its Python floor, then PyPI's file lists."""
    host = linux_host(arch)
    rule = env.container_on or env.only_on
    if rule is not None and not rule[0](host):
        return f"environment {env.name!r} is built on {rule[1]} only"
    if host.python < env.lowest_python:
        return f"environment {env.name!r} needs a newer Python than the image's"
    reason = env.unprovisionable(host)
    return f"environment {env.name!r} {reason}" if reason else None


def dockerfile(packages: Sequence[str], nopi: bool) -> str:
    """The image's text. The same packages give the same text, and the same tag."""
    install = (
        "RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends {pkgs} "
        "&& rm -rf /var/lib/apt/lists/*\n"
    )
    lines = []
    if nopi:
        source = NOPI_SOURCE.replace("\\", "\\\\").replace("\n", "\\n").replace("%", "%%")
        lines += [
            f"FROM {BASE_IMAGE} AS nopi\n",
            install.replace("{pkgs}", "gcc libc6-dev"),
            f"RUN printf '{source}' > /nopi.c && gcc -shared -fPIC -O2 -o /nopi.so /nopi.c\n",
        ]
    lines.append(f"FROM {BASE_IMAGE}\n")
    if packages:
        lines.append(install.replace("{pkgs}", " ".join(sorted(set(packages)))))
    if nopi:
        lines.append(f"COPY --from=nopi /nopi.so {NOPI_LIBRARY}\n")
    lines.append(
        "RUN pip install --no-cache-dir --disable-pip-version-check "
        + " ".join(PYTHON_REQUIREMENTS)
        + f" && mkdir -p {ENV_ROOT} {HOME} && chmod 1777 {ENV_ROOT} {HOME}\n"
    )
    return "".join(lines)


def image_tag(text: str, arch: str) -> str:
    digest = hashlib.sha256(f"linux/{arch}\n{text}".encode()).hexdigest()[:12]
    return f"{IMAGE_REPOSITORY}:{digest}"


def checked_mounts(
    reads: Iterable[str | Path], writes: Iterable[str | Path], home: Path | None = None
) -> list[tuple[str, bool]]:
    """`(path, read_only)` for a step, every path checked, one both read and written mounted
    once, writable; a file is mounted as itself, and a path reached through a link from its real
    path at this one. A written folder that does not exist yet is made. `ValueError` names the
    first path that may not be mounted."""
    home = (home or Path.home()).resolve()
    cache = envs.env_cache_root().resolve()
    found: dict[str, bool] = {}
    for paths, read_only in ((writes, False), (reads, True)):
        for raw in paths:
            given = Path(os.path.abspath(raw))
            if not read_only:
                given.mkdir(parents=True, exist_ok=True)
            elif not given.exists():
                raise ValueError(f"{given} does not exist, and the step reads it")
            # A file is mounted as itself (its folder may be the home folder); a path reached
            # through a link is mounted from where it is (`_create`), at the path the step was
            # given, and checked as both.
            folder = given
            real = folder.resolve()
            if "," in str(folder) or "," in str(real):
                raise ValueError(
                    f"{folder} has a comma in its path, which docker's --mount splits on"
                )
            if folder.is_dir() and any(f == f.parent or f == home for f in (folder, real)):
                raise ValueError(f"{folder} is not mounted whole into a container")
            if any(
                f == cache or cache.is_relative_to(f) or f.is_relative_to(cache)
                for f in (folder, real)
            ):
                raise ValueError(
                    f"{folder} holds litetune's environments ({cache}); they stay out of "
                    "containers, which have their own"
                )
            key = str(folder)
            found[key] = found.get(key, True) and read_only
    return sorted(found.items())


@dataclass
class Plan:
    """Where a step runs: one image on one platform, on this host's Docker."""

    env: envs.StageEnv
    arch: str
    runtime: Runtime
    nopi: bool = False
    docker: Docker = field(default_factory=Docker)
    image: str | None = None
    image_id: str | None = None
    # What `provision` read inside: identity, versions, the Debian packages, `uname -m`.
    inside: dict[str, Any] = field(default_factory=dict)
    workarounds: list[str] = field(default_factory=list)
    preload: str | None = None
    # Whether a step may build the image (`ensure_image`): a stage without auto-provisioning
    # sets it off before its first docker call, the folder probes included.
    build: bool = True
    # The folder of `work_roots` docker shares, once a step asked (`work_root`), and which it is.
    work: Path | None = None
    work_folder: str | None = None
    package: Path | None = None
    _wanted: dict[str, str] | None = field(default=None, repr=False)
    _source: Path | None = field(default=None, repr=False)

    @property
    def platform(self) -> str:
        return f"linux/{self.arch}"

    @property
    def emulated(self) -> bool:
        return self.arch != self.runtime.arch

    @property
    def text(self) -> str:
        return dockerfile(self.env.system_requirements, self.nopi)

    @property
    def name(self) -> str:
        return self.env.name

    @property
    def identity(self) -> str | None:
        return self.inside.get("identity")

    @property
    def user(self) -> str | None:
        if sys.platform == "win32":
            return None
        return f"{os.getuid()}:{os.getgid()}"

    def record(self) -> dict[str, Any]:
        """What a stage's record says about where the step ran."""
        return {
            "platform": self.platform,
            "emulated": self.emulated,
            "machine_inside": self.inside.get("machine"),
            "host_machine": _platform.machine(),
            "runtime": self.runtime.as_dict(),
            "image": self.image,
            "image_id": self.image_id,
            "base_image": BASE_IMAGE,
            "debian_packages": self.inside.get("packages"),
            "environment": {
                "name": self.env.name,
                "identity": self.identity,
                "versions": self.inside.get("versions"),
            },
            "volume": self.volume,
            "user": self.user,
            "workarounds": list(self.workarounds),
            # Which of `work_roots`, never its path: a record is published beside a model.
            "work_folder": self.work_folder,
        }

    def work_root(self, events: Any = None) -> Path:
        """The first of `work_roots` docker shares, probed once (`_check_shared`) when the first
        step asks: provisioning, before any of a stage's long work. Where it is not the first,
        `events` hears which it is. `ContainerError` when docker shares none of them, naming
        each."""
        if self.work is not None:
            return self.work
        tried: list[str] = []
        for index, folder in enumerate(work_roots()):
            try:
                # Written here first: a folder this host cannot write in is the next one's turn.
                _made(folder)
                handle, probe = tempfile.mkstemp(prefix=NONCE_PREFIX, dir=folder)
                os.close(handle)
                os.unlink(probe)
                self._check_shared([(str(folder), False)])
            except OSError as exc:
                tried.append(f"{folder} ({exc})")
                continue
            except ContainerError as exc:
                if NOT_SHARED not in str(exc):
                    raise
                tried.append(str(folder))
                continue
            self.work = folder
            self.work_folder = "litetune-cache" if index == 0 else "user-caches"
            if tried:
                said = (
                    f"docker does not share {', '.join(tried)}; the container steps keep their "
                    f"work in {folder}"
                )
                logger.info("%s", said)
                if events:
                    events.note(said)
            return folder
        raise ContainerError(
            "litetune keeps the work of its container steps in a folder docker shares with its "
            f"machine, and docker shares none of {', '.join(tried)}. Share one in docker's "
            "settings (with Colima, `mounts` in its colima.yaml), or set LITETUNE_CACHE_DIR to a "
            "folder under one that is shared"
        )

    def package_copy(self) -> Path:
        """litetune's own package, copied into the work folder (`work_root`), which docker
        shares: where it is installed (a Homebrew Cellar, a virtual environment) docker may
        not see. One copy per content, keyed by each file's path and bytes, kept for the next
        run. Asked before every mount: the copy is checked each time to hold exactly those
        files and no link, and one that does not is made again. Checking, putting aside and
        publishing happen under one lock per content (`_locked`, beside the copy), so a run
        never removes a copy another run has just made whole. A staging folder an interrupted
        run left (`_reclaim`) goes when its process is gone."""
        source = Path(__file__).resolve().parent
        if self._wanted is None or self._source != source:
            self._source = source
            self._wanted = {
                path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in _package_files(source)
            }
        wanted = self._wanted
        digest = hashlib.sha256()
        for name, sha in sorted(wanted.items()):
            digest.update(f"{name}\0{sha}\n".encode())
        key = digest.hexdigest()[:16]
        root = self.work_root() / PACKAGE_COPIES
        _made(root)
        if os.path.islink(root):
            raise ContainerError(f"litetune's package copies folder {root} is a link")
        _reclaim(root)
        place = root / key
        copy = place / "litetune"
        with _locked(root / f"{key}.lock"):
            if os.path.lexists(place) and not _same_copy(place, wanted):
                # Changed, cut short or a link: put aside by rename, then removed.
                aside = root / f"{STAGING_PREFIX}{os.getpid()}-{secrets.token_hex(4)}"
                os.rename(place, aside)
                if os.path.islink(aside):
                    aside.unlink()
                else:
                    shutil.rmtree(aside, ignore_errors=True)
            if not os.path.lexists(place):
                staging = root / f"{STAGING_PREFIX}{os.getpid()}-{secrets.token_hex(4)}"
                staging.mkdir()
                try:
                    for name in wanted:
                        target = staging / "litetune" / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source / name, target)
                    os.rename(staging, place)
                finally:
                    if staging.exists():
                        shutil.rmtree(staging, ignore_errors=True)
            if not _same_copy(place, wanted):
                raise ContainerError(f"litetune's package copy {copy} changed while it was made")
            if not Path(os.path.realpath(copy)).is_relative_to(os.path.realpath(root)):
                raise ContainerError(f"litetune's package copy {copy} leads out of the work folder")
        self.package = copy
        return copy

    @property
    def volume(self) -> str:
        return f"litetune-envs-{self.arch}"

    @property
    def home_volume(self) -> str:
        return f"litetune-home-{self.arch}"

    # -- docker calls -------------------------------------------------------------------------

    def ensure_image(self, events: Any = None, build: bool | None = None) -> str:
        """The image, built if this Docker does not have it (`build`, else the plan's; without
        it, a `ContainerError` that it is not there)."""
        if self.image is not None:
            return self.image
        build = self.build if build is None else build and self.build
        tag = image_tag(self.text, self.arch)
        inspect = [DOCKER, "image", "inspect", "--format", "{{.Id}} {{.Architecture}}", tag]
        found = self.docker.short(inspect, PROBE_TIMEOUT_S)
        if (found.returncode != 0 or not found.stdout.strip()) and not build:
            raise ContainerError(
                f"the container image {tag} for {self.platform} is not built, and "
                "--no-provision does not build it"
            )
        if found.returncode != 0 or not found.stdout.strip():
            if events:
                events.note(
                    f"building the container image {tag} for {self.platform} once: the "
                    f"{BASE_IMAGE.split('@')[0]} base (about 50 MB) and "
                    f"{', '.join(sorted(self.env.system_requirements)) or 'no Debian packages'}"
                    + (", under emulation" if self.emulated else "")
                )
            if self.emulated:
                missing = self._buildx_missing()
                if missing is not None:
                    raise ContainerError(missing)
            built = self.docker.short(
                [
                    DOCKER,
                    "build",
                    "--platform",
                    self.platform,
                    "--label",
                    f"{LABEL}=image",
                    "-t",
                    tag,
                    "-",
                ],
                BUILD_TIMEOUT_S,
                self.text,
            )
            if built.returncode != 0:
                raise ContainerError(
                    f"docker build of {tag} for {self.platform} failed: {_tail(built)}"
                )
            found = self.docker.short(inspect, PROBE_TIMEOUT_S)
            if found.returncode != 0 or not found.stdout.strip():
                raise ContainerError(f"docker built {tag} and then did not find it: {_tail(found)}")
        image_id, _, arch = found.stdout.strip().partition(" ")
        if arch.strip() != self.arch:
            # Docker's legacy builder (a docker command without buildx) builds for its own
            # machine whatever --platform says (docker 29.9.1, seen on an arm64 Mac).
            missing = self._buildx_missing()
            raise ContainerError(
                f"the container image {tag} is {arch.strip() or 'of no architecture docker '
                'names'}, not {self.arch}: built by a builder that ignored --platform "
                f"{self.platform}. "
                + (f"{missing} Then remove" if missing else "Remove")
                + f" it (docker rmi {tag}) and run again"
            )
        self.image, self.image_id = tag, image_id
        return tag

    def _buildx_missing(self) -> str | None:
        """Why docker build here would build for docker's own machine whatever --platform says,
        or None where its buildx builds the platform asked for: DOCKER_BUILDKIT off (docker's
        legacy builder then, buildx installed or not), a docker command without the buildx
        plugin, or one that did not say whether it has it."""
        cannot = (
            f"docker build does not build {self.platform} images on this "
            f"{self.runtime.arch} machine"
        )
        switched = os.environ.get("DOCKER_BUILDKIT", "")
        if switched in _BUILDKIT_OFF:
            return (
                f"DOCKER_BUILDKIT={switched} turns buildx off, and without it {cannot}. Unset it."
            )
        try:
            said = self.docker.short([DOCKER, "buildx", "version"], PROBE_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return (
                f"docker did not say whether its command has the buildx plugin ({exc}), and "
                f"without it {cannot}. " + BUILDX_NEEDED
            )
        if said.returncode != 0:
            return (
                f"docker's command has no buildx plugin, and without it {cannot}. " + BUILDX_NEEDED
            )
        return None

    def _create(
        self,
        command: Sequence[str],
        mounts: Sequence[tuple[str, bool]],
        variables: Mapping[str, str],
        pass_tokens: bool = True,
        with_package: bool = True,
    ) -> str:
        name = f"litetune-{self.env.name}-{secrets.token_hex(4)}"
        argv = [
            DOCKER,
            "create",
            "--init",
            "--name",
            name,
            "--platform",
            self.platform,
            "--label",
            f"{LABEL}={self.env.name}",
            "--label",
            f"litetune.pid={os.getpid()}",
            "--label",
            f"litetune.started={int(time.time())}",
            "-v",
            f"{self.volume}:{ENV_ROOT}",
            "-v",
            f"{self.home_volume}:{HOME}",
        ]
        if with_package:
            source = os.path.realpath(self.package_copy())
            copies = Path(os.path.realpath(self.work_root() / PACKAGE_COPIES))
            for folder, read_only in mounts:
                # A container that may write where the copies are, above them or inside one,
                # could change the code the next container runs. By resolved paths: a link
                # leads where it leads.
                written = Path(os.path.realpath(folder))
                if not read_only and (
                    copies.is_relative_to(written) or written.is_relative_to(copies)
                ):
                    raise ContainerError(
                        f"{folder} is written by the step and holds, or is inside, litetune's "
                        "package copies; a step writes only folders of its own"
                    )
            argv += ["--mount", f"type=bind,src={source},dst={PACKAGE_ROOT}/litetune,readonly"]
        if self.user:
            argv += ["--user", self.user]
        for folder, read_only in mounts:
            # `--mount`, not `-v`: a source docker's machine does not have is an error, not an
            # empty folder made there.
            source = os.path.realpath(folder)
            spec = f"type=bind,src={source},dst={folder}" + (",readonly" if read_only else "")
            argv += ["--mount", spec]
        fixed = {
            "HOME": HOME,
            "USER": "litetune",
            "LITETUNE_ENV_DIR": ENV_ROOT,
            "PYTHONPATH": PACKAGE_ROOT,
            "PYTHONUNBUFFERED": "1",
            **variables,
        }
        for key, value in fixed.items():
            argv += ["-e", f"{key}={value}"]
        for key in PASSED_VARIABLES if pass_tokens else ():
            if key in os.environ and key not in fixed:
                argv += ["-e", key]
        argv += ["-w", HOME, self.ensure_image(), *command]
        try:
            made = self.docker.short(argv, PROBE_TIMEOUT_S * 4)
        except subprocess.TimeoutExpired:
            # Docker may have made it without saying so: removed by its name, which is ours.
            self._remove(name)
            raise
        if made.returncode != 0 or not made.stdout.strip():
            raise ContainerError(f"docker create on {self.platform} failed: {_tail(made)}")
        return made.stdout.strip().splitlines()[-1]

    def _started(self, container: str) -> bool | None:
        """Whether docker started `container`: False while its start time is still Go's zero
        time, None where docker could not be asked or answered something else. Then a non-zero
        `start -a` is docker's failure, not the step's exit."""
        try:
            said = self.docker.short(
                [DOCKER, "container", "inspect", "--format", "{{.State.StartedAt}}", container],
                PROBE_TIMEOUT_S,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        when = said.stdout.strip() if said.returncode == 0 else ""
        if when.startswith("0001-01-01"):
            return False
        return True if re.fullmatch(r"\d{4}-\d\d-\d\dT\S+", when) else None

    def _remove(self, container: str) -> None:
        try:
            gone = self.docker.short([DOCKER, "rm", "-f", container], PROBE_TIMEOUT_S * 4)
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("container %s was not removed: %s", container, exc)
            return
        if gone.returncode != 0 and "no such container" not in _tail(gone).lower():
            logger.warning("container %s was not removed: %s", container, _tail(gone, 300))

    def run(
        self,
        command: Sequence[str],
        timeout: float | None,
        reads: Iterable[str | Path] = (),
        writes: Iterable[str | Path] = (),
        variables: Mapping[str, str] | None = None,
        check_shared: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """`command` in a new container of this plan. `ContainerError` for anything docker
        refused, or did not answer, before the command began; after that, the command's own
        exit, a signal's as a negative code (`_signalled`)."""
        written: list[str | Path] = list(writes)
        # A step that writes nothing still has a heartbeat: in a folder of its own.
        own = None if written else Path(tempfile.mkdtemp(prefix="beat-", dir=self.work_root()))
        try:
            return self._run(
                command, timeout, reads, written if own is None else [own], variables, check_shared
            )
        finally:
            if own is not None:
                with contextlib.suppress(OSError):
                    own.rmdir()

    def _run(
        self,
        command: Sequence[str],
        timeout: float | None,
        reads: Iterable[str | Path],
        writes: list[Any],
        variables: Mapping[str, str] | None,
        check_shared: bool,
    ) -> subprocess.CompletedProcess[str]:
        beat = Path(os.path.abspath(writes[0])) / f"{HEARTBEAT_NAME}-{secrets.token_hex(6)}"
        extra = {**(variables or {}), "LITETUNE_HEARTBEAT": str(beat)}
        try:
            mounts = self.mounts(reads, writes, check_shared)
            container = self._create(command, mounts, extra)
        except subprocess.TimeoutExpired as exc:
            raise ContainerError(
                f"docker did not answer within {round(exc.timeout)} s before the step began"
            ) from None
        except OSError as exc:
            raise ContainerError(f"docker could not be run before the step began: {exc}") from None
        stop = threading.Event()
        pulse = _Heartbeat(beat, stop)
        try:
            pulse.start()
            try:
                proc = self.docker.attached([DOCKER, "start", "-a", container], timeout)
            except OSError as exc:
                raise ContainerError(
                    f"docker could not be run to start the step's container: {exc}"
                ) from None
            # Only docker saying it started the container is evidence the step began: a start
            # time it could not be asked for is not, though the step's own report may be
            # (`ran_if_reported`).
            started = self._started(container) if proc.returncode != 0 else True
            proc.returncode = _signalled(proc.returncode)
            if started is False:
                raise ContainerError(f"docker did not start the step's container: {_tail(proc)}")
            if started is None:
                raise ContainerError(
                    f"docker did not say whether the container started: {_tail(proc)}", proc
                )
            return proc
        finally:
            stop.set()
            if pulse.is_alive():
                pulse.join(HEARTBEAT_EVERY_S)
            self._remove(container)
            with contextlib.suppress(OSError):
                beat.unlink()

    def mounts(
        self, reads: Iterable[str | Path], writes: Iterable[str | Path], check_shared: bool = True
    ) -> list[tuple[str, bool]]:
        """The step's mounts, checked (`checked_mounts`) and, with `check_shared`, probed
        (`_check_shared`): a `ContainerError` names what cannot be mounted. A stage asks this
        before its long half, so a folder docker cannot see is named before the hours, not after."""
        try:
            mounts = checked_mounts(reads, writes)
        except ValueError as exc:
            raise ContainerError(f"the step's folders cannot be mounted: {exc}") from None
        if check_shared and mounts:
            self._check_shared(mounts)
        return mounts

    def _check_shared(self, mounts: Sequence[tuple[str, bool]]) -> None:
        """Every mounted folder is this machine's own: a nonce written here is read there, and
        one written there in a written folder is read here."""
        token = secrets.token_hex(8)
        name = NONCE_PREFIX + token
        # The folders reach the shell as arguments, never as script text.
        args = [token, name]
        try:
            for folder, read_only in mounts:
                if not Path(folder).is_dir():
                    continue  # a file: `--mount` refuses one docker's machine does not have
                if read_only:
                    found = _an_entry(folder)
                    if found is not None:  # an empty folder: `--mount` checks it is there
                        args += [folder, "ro", *found]
                    continue
                Path(folder, name).write_text(token, encoding="utf-8")
                args += [folder, "rw", name, "-"]
            try:
                container = self._create(
                    ["sh", "-c", SHARED_PROBE, "sh", *args],
                    mounts,
                    {},
                    pass_tokens=False,
                    with_package=False,
                )
            except ContainerError as exc:
                # Colima: a source its machine does not have; Docker Desktop: one it does not share.
                if not any(m in str(exc).lower() for m in _UNSHARED_SAID):
                    raise
                raise ContainerError(f"{NOT_SHARED}: {exc}") from None
            try:
                said = self.docker.short([DOCKER, "start", "-a", container], PROBE_TIMEOUT_S * 4)
            finally:
                self._remove(container)
            for folder, read_only in mounts:
                back = Path(folder, name + ".back")
                if said.returncode != 0 or (not read_only and not back.is_file()):
                    raise ContainerError(f"{folder}: {NOT_SHARED} ({_tail(said, 200)})")
        except OSError as exc:
            raise ContainerError(f"the step's folders could not be probed: {exc}") from None
        except subprocess.TimeoutExpired as exc:
            raise ContainerError(
                f"docker did not answer within {round(exc.timeout)} s while the step's folders "
                "were probed"
            ) from None
        finally:
            for folder, read_only in mounts:
                if read_only or not Path(folder).is_dir():
                    continue
                for leftover in (name, name + ".back"):
                    with contextlib.suppress(OSError):
                        Path(folder, leftover).unlink()

    def entry(
        self,
        args: Sequence[str],
        timeout: float | None,
        reads: Iterable[str | Path] = (),
        writes: Iterable[str | Path] = (),
        variables: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """`python -m litetune.container ARGS` in a container: litetune's own code inside."""
        return self.run(
            ["python", "-m", "litetune.container", *args], timeout, reads, writes, variables
        )

    @property
    def provision_timeout(self) -> int:
        return envs.PROVISION_TIMEOUT_S * (EMULATED_SLOWDOWN if self.emulated else 1)

    def provision(self, events: Any = None, build: bool | None = None) -> None:
        """The image and the environment, built where they are not (`build`, else the plan's;
        without it only asked whether they are there); `inside` read back. Docker or the build
        running out of time is a `ContainerError` too."""
        build = self.build if build is None else build and self.build
        try:
            self._provision(events, build)
        except subprocess.TimeoutExpired as exc:
            raise ContainerError(
                f"environment {self.env.name!r} was not provisioned in its {self.platform} "
                f"container within {round(exc.timeout)} s"
            ) from None

    def _provision(self, events: Any, build: bool) -> None:
        stale = left_behind(self.docker)
        if stale:
            said = (
                f"containers a litetune that is gone left behind are still there: "
                f"{', '.join(stale)}; litetune does not remove them (docker rm -f NAME does)"
            )
            logger.warning("%s", said)
            if events:
                events.note(said)
        self.ensure_image(events, build=build)
        self.work_root(events)
        if events and build:
            events.note(
                f"environment {self.env.name!r} is built in its {self.platform} container"
                + (" under emulation" if self.emulated else "")
                + " once, into docker volume "
                + self.volume
            )
        budget = self.provision_timeout
        args = ["provision", self.env.name, "--timeout", str(budget)]
        # The container's own budget runs out first, so its words come back.
        proc = self.entry([*args, *([] if build else ["--check"])], budget + PROBE_TIMEOUT_S * 10)
        answer = _last_json(proc.stdout)
        if not build and isinstance(answer, dict) and answer.get("ready") is False:
            raise ContainerError(
                f"environment {self.env.name!r} is not provisioned in its {self.platform} "
                "container, and --no-provision does not build it"
            )
        error = answer.get("error") if isinstance(answer, dict) else None
        if (
            proc.returncode != 0
            or not isinstance(answer, dict)
            or answer.get("ready") is not True
            or error
        ):
            raise ContainerError(
                f"environment {self.env.name!r} could not be provisioned in its {self.platform} "
                f"container: "
                f"{envs._masked(error) if isinstance(error, str) and error else _tail(proc, 900)}"
            )
        self.inside = answer

    def gate_pi_mutexes(self) -> None:
        """Probe for priority-inheritance futexes inside; where there are none, name the
        workaround and preload `NOPI_LIBRARY` for the compiler (the image must have it)."""
        try:
            proc = self.entry(["pi-probe"], PROBE_TIMEOUT_S * 4)
        except subprocess.TimeoutExpired:
            raise ContainerError(
                f"the futex probe did not answer within {PROBE_TIMEOUT_S * 4} s in {self.platform}"
            ) from None
        said = (proc.stdout or "").strip().splitlines()
        answer = said[-1] if said else ""
        if proc.returncode != 0 or not answer.startswith("pi-futex "):
            raise ContainerError(f"the futex probe did not run in {self.platform}: {_tail(proc)}")
        if answer == "pi-futex ok":
            return
        if not self.nopi:
            raise ContainerError(
                f"{self.platform} has no priority-inheritance futexes ({answer}), and this image "
                "has no workaround for them"
            )
        if PI_WORKAROUND not in self.workarounds:
            self.workarounds.append(PI_WORKAROUND)
        self.preload = NOPI_LIBRARY


def open_plain(path: str | Path) -> IO[str]:
    """`path` open for reading as text where it is a regular file, else `OSError`: a folder a
    container writes may hold a link or a pipe in its place, which this neither follows nor
    waits on. Binary on Windows (`O_BINARY`), so the text layer alone reads line ends."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{path} is not a regular file")
        return os.fdopen(fd, "r", encoding="utf-8", errors="replace")
    except BaseException:
        os.close(fd)
        raise


def is_plain_file(path: str | Path) -> bool:
    """Whether `path` is a regular file of its own, its link not followed: what a container left
    in a folder it writes is published only so, never a link to, or a second name of, another."""
    try:
        found = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(found.st_mode) and found.st_nlink == 1


def _made(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _last_json(text: str | None) -> Any:
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            with contextlib.suppress(ValueError):
                return json.loads(line)
    return None


def replace_text(path: Path, text: str) -> None:
    """`text` into `path` by a new file renamed over it: the container can write the folder, so
    what is at `path` may be a link it planted, which a rename replaces and an open would follow."""
    fd, temporary = tempfile.mkstemp(prefix=".litetune-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


class _Heartbeat(threading.Thread):
    """Writes a counter into `path` every `HEARTBEAT_EVERY_S` until `stop`."""

    def __init__(self, path: Path, stop: threading.Event) -> None:
        super().__init__(daemon=True, name="litetune-container-heartbeat")
        self.path, self.stop = path, stop

    def run(self) -> None:
        count = 0
        while True:
            count += 1
            with contextlib.suppress(OSError):
                replace_text(self.path, str(count))
            if self.stop.wait(HEARTBEAT_EVERY_S):
                return


_RUNTIMES: dict[int, Runtime | str] = {}


def default_docker() -> Docker:
    """The Docker a stage uses when it is handed none: this machine's `docker` command."""
    return Docker()


def plan(
    env: envs.StageEnv, arch: str | None = None, nopi: bool = False, docker: Docker | None = None
) -> Plan | str:
    """`env` in a container on this host, or why there is none (a clause).

    `arch` names the architecture a step needs (a program built for it); without it the
    container is the host's own architecture, where the environment is built there."""
    if _host_system() not in HOST_SYSTEMS:
        return "litetune starts its Linux containers on a Mac only"
    docker = docker or default_docker()
    key = id(docker.short)
    if key not in _RUNTIMES:
        _RUNTIMES[key] = probe_runtime(docker)
    found = _RUNTIMES[key]
    if isinstance(found, str):
        return found
    target = arch or found.arch
    why = builds_on(env, target)
    if why is not None:
        return f"{why}, in a linux/{target} container too"
    return Plan(env, target, found, nopi, pinned(docker, found.endpoint))


def forget_runtimes() -> None:
    _RUNTIMES.clear()


def left_behind(
    docker: Docker | None = None, alive: Callable[[int], bool] | None = None
) -> list[str]:
    """Containers of litetune whose litetune is gone: reported, never removed."""
    docker = docker or default_docker()
    alive = alive or _pid_alive
    try:
        listed = docker.short(
            [
                DOCKER,
                "ps",
                "-a",
                "--filter",
                f"label={LABEL}",
                "--format",
                '{{.ID}} {{.Label "litetune.pid"}} {{.Names}}',
            ],
            PROBE_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    stale = []
    for line in (listed.stdout or "").splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1].isdigit() and not alive(int(parts[1])):
            stale.append(parts[2])
    return stale


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


# -- inside the container -------------------------------------------------------------------------


def _named(name: str) -> envs.StageEnv:
    for value in vars(envs).values():
        if isinstance(value, envs.StageEnv) and value.name == name:
            return value
    raise SystemExit(f"litetune.container: no environment named {name!r}")


def _watch_heartbeat(path: str, stale_s: float = HEARTBEAT_STALE_S) -> threading.Event:
    """Ends this process (SIGTERM: `envs._run_guarded` then ends its child) once `path` stops
    changing: the litetune that started the container is gone. Set the event to stop watching."""
    import signal

    done = threading.Event()

    def watch() -> None:
        seen, since = None, time.monotonic()
        while not done.wait(min(HEARTBEAT_EVERY_S, stale_s / 3)):
            try:
                now = Path(path).read_text(encoding="utf-8")
            except OSError:
                now = None
            if now != seen:
                seen, since = now, time.monotonic()
            elif time.monotonic() - since > stale_s:
                print(
                    f"litetune.container: {path} has not changed for {stale_s:.0f}s; the "
                    "litetune that started this container is gone, stopping",
                    file=sys.stderr,
                )
                os.kill(os.getpid(), signal.SIGTERM)
                return

    threading.Thread(target=watch, daemon=True, name="litetune-heartbeat-watch").start()
    return done


def _versions(env: envs.StageEnv) -> dict[str, str]:
    probe = (
        "import importlib.metadata as m, json; "
        "print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}))"
    )
    proc = env.run(["python", "-c", probe], timeout=600)
    found = _last_json(proc.stdout)
    return found if isinstance(found, dict) else {}


def _packages(names: Sequence[str]) -> dict[str, str]:
    if not names:
        return {}
    proc = subprocess.run(
        ["dpkg-query", "-W", "-f", "${Package} ${Version}\\n", *names],
        capture_output=True,
        text=True,
        check=False,
    )
    return dict(line.split(" ", 1) for line in proc.stdout.splitlines() if " " in line)


def main(argv: Sequence[str]) -> int:
    """`provision NAME`, `run NAME -- ARGS...`, `pi-probe` inside a container."""
    beat = os.environ.get("LITETUNE_HEARTBEAT")
    if beat:
        _watch_heartbeat(beat)
    if argv[:1] == ["pi-probe"]:
        exec(PI_PROBE, {})  # noqa: S102 -- litetune's own constant
        return 0
    if len(argv) < 2 or argv[0] not in ("provision", "run"):
        print(
            "usage: python -m litetune.container provision NAME | run NAME -- ARGS | pi-probe",
            file=sys.stderr,
        )
        return 2
    env = _named(argv[1])
    if argv[0] == "provision":
        logging.basicConfig(level=logging.INFO, stream=sys.stderr)
        rest = list(argv[2:])
        budget = int(rest[rest.index("--timeout") + 1]) if "--timeout" in rest else None
        error = None
        if "--check" not in rest:
            # Its words go back whole in the answer: the caller otherwise has only the end of
            # a traceback, which a long message is cut short in.
            try:
                if budget:
                    env.provision(timeout=budget)
                else:
                    env.provision()
            except Exception as exc:  # noqa: BLE001 -- answered, and the exit says it
                # Masked here, in the log as in the answer: no traceback, whose frames and
                # message would carry what a build said unmasked.
                error = envs._masked(str(exc))
                logger.error("provisioning %s failed: %s", env.name, error)
        print(
            json.dumps(
                {
                    **({"error": error} if error else {}),
                    "ready": env.ready,
                    "identity": env.identity,
                    "path": str(env.path),
                    "machine": _platform.machine(),
                    "python": _platform.python_version(),
                    "versions": _versions(env) if env.ready else {},
                    "packages": _packages(env.system_requirements),
                }
            )
        )
        # An error is a failure even where the environment is ready after it: another
        # provisioner finished it, or the one there before was put back.
        return 0 if env.ready and not error else 1
    rest = list(argv[2:])
    if rest[:1] == ["--"]:
        rest = rest[1:]
    variables = {k: v for k in ("LITETUNE_PRELOAD",) if (v := os.environ.get(k))}
    proc = env.run(rest, timeout=None, env=variables or None)
    sys.stdout.write(proc.stdout or "")
    sys.stderr.write(proc.stderr or "")
    return proc.returncode if proc.returncode >= 0 else 128 - proc.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
