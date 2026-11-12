"""A Windows machine reached over ssh: what `convert --npu PTL|LNL` and `verify --backend npu`
do there, and nothing else.

`--device ssh:<host>[:<work root>]` names it. `<host>` is what `ssh` and `scp` on this machine
take (an alias from ~/.ssh/config, or user@address); `<work root>` is a directory on the box
under which each run makes a private directory of its own, `litetune-<time>-<random>`, and
removes it at the end. Without a work root the box's `%TEMP%` is used.

Everything runs as the box's ssh user. Commands go to Windows PowerShell as
`-EncodedCommand` (UTF-16LE base64), so no quoting passes through cmd.exe; files go with
`scp`. Each script prints its answer as one JSON line after `ANSWER_MARK`, which is the only
line read back: PowerShell's progress records and anything a tool prints are not parsed.

Nothing is removed on the box but the run's own directory, and only one whose name this
module made under the root it was given (`remove_work`).
"""

from __future__ import annotations

import base64
import json
import logging
import re
import secrets
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

SCHEME = "ssh:"
ANSWER_MARK = "LITETUNE-ANSWER "
# A host as ssh takes it: an alias or user@host. No leading dash, so it cannot be an option.
_HOST = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*")
# A run directory this module made: the only kind `remove_work` removes.
_WORK_LEAF = re.compile(r"litetune-\d{8}-\d{6}-[0-9a-f]{8}")
# A work root: a drive and a path of plain characters. Everything else -- quotes, newlines,
# %, ^, &, parentheses -- could change the meaning of the cmd and PowerShell lines it goes into.
_ROOT = re.compile(r"[A-Za-z]:[\\/][A-Za-z0-9 _.\\/-]*")
# Seconds for one small command on the box; transfers and runs pass their own.
COMMAND_TIMEOUT_S = 120
# The oldest Python the runner (standard library only) is written for; the compile's
# environment needs more (`npu_intel.COMPILE_MIN_PYTHON`).
MIN_PYTHON = (3, 10)


class BoxError(Exception):
    """The box could not do what was asked. `cause` is `refused` for a box that lacks
    something litetune needs (named in the message), `run` for anything else -- ssh, a
    transfer, a command that failed or did not finish."""

    def __init__(self, cause: str, message: str) -> None:
        super().__init__(message)
        self.cause = cause


@dataclass(frozen=True)
class SshTarget:
    host: str
    # The directory on the box under which each run makes its own; None: the box's %TEMP%.
    root: str | None = None

    @property
    def text(self) -> str:
        return f"{SCHEME}{self.host}" + (f":{self.root}" if self.root else "")


def parse_device(text: str) -> SshTarget:
    """`ssh:<host>[:<work root>]`. Raises ValueError naming what is wrong."""
    if not text.startswith(SCHEME):
        raise ValueError(
            f"--device {text}: litetune reaches an Intel NPU box as ssh:<host>[:<work root>]"
        )
    rest = text[len(SCHEME) :]
    host, _, root = rest.partition(":")
    if not _HOST.fullmatch(host):
        raise ValueError(f"--device {text}: {host!r} is not a host ssh takes")
    if root and not _ROOT.fullmatch(root):
        raise ValueError(
            f"--device {text}: the work root {root!r} is not an absolute Windows path "
            "(C:\\dir) of letters, digits, spaces and . _ - only"
        )
    return SshTarget(host=host, root=root.rstrip("\\/") or None)


class Transport(Protocol):
    """How commands and files reach the box: `SshTransport`, or a test's stand-in."""

    def powershell(self, script: str, timeout: float) -> subprocess.CompletedProcess[str]: ...

    def put(self, local: Path, remote: str, timeout: float) -> None: ...

    def get(self, remote: str, local: Path, timeout: float) -> None: ...


def _scp_path(remote: str) -> str:
    return remote.replace("\\", "/")


@dataclass
class SshTransport:
    host: str
    ssh: str = "ssh"
    scp: str = "scp"

    def _ssh_base(self) -> list[str]:
        return [
            self.ssh,
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=30",
            "-o",
            "ServerAliveInterval=30",
            self.host,
        ]

    def powershell(self, script: str, timeout: float) -> subprocess.CompletedProcess[str]:
        prelude = "$ProgressPreference = 'SilentlyContinue'\n"
        encoded = base64.b64encode((prelude + script).encode("utf-16-le")).decode("ascii")
        command = f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"
        return subprocess.run(
            [*self._ssh_base(), command],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )

    def _copy(self, source: str, dest: str, timeout: float) -> None:
        proc = subprocess.run(
            [self.scp, "-q", "-B", "-o", "ConnectTimeout=30", source, dest],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            said = (proc.stderr or "").strip()[-300:] or "no stderr"
            raise BoxError("run", f"scp {source} -> {dest} exited {proc.returncode}: {said}")

    # Local paths go to scp absolute, so a name beginning with "-" cannot read as an option.
    def put(self, local: Path, remote: str, timeout: float) -> None:
        self._copy(str(Path(local).absolute()), f"{self.host}:{_scp_path(remote)}", timeout)

    def get(self, remote: str, local: Path, timeout: float) -> None:
        self._copy(f"{self.host}:{_scp_path(remote)}", str(Path(local).absolute()), timeout)


def ps_quote(text: str) -> str:
    """A PowerShell single-quoted literal of `text`."""
    return "'" + text.replace("'", "''") + "'"


def answer_of(proc: subprocess.CompletedProcess[str], what: str) -> Any:
    """The JSON after the last `ANSWER_MARK` line, or BoxError naming what the box said."""
    found = None
    for line in (proc.stdout or "").splitlines():
        if line.startswith(ANSWER_MARK):
            found = line[len(ANSWER_MARK) :]
    if proc.returncode != 0 or found is None:
        said = _said(proc)
        raise BoxError("run", f"{what} on the box exited {proc.returncode}: {said}")
    try:
        return json.loads(found)
    except ValueError as exc:
        raise BoxError("run", f"{what}: the box's answer is not JSON: {exc}") from None


def _said(proc: subprocess.CompletedProcess[str]) -> str:
    text = (proc.stderr or "").strip()
    # PowerShell serialises progress and errors as CLIXML on stderr; keep the readable part.
    text = re.sub(r"#< CLIXML\s*", "", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"_x000D__x000A_", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return (text[-400:] or (proc.stdout or "").strip()[-400:]) or "no output"


def _answer(expr: str) -> str:
    return f'Write-Output ("{ANSWER_MARK}" + ({expr} | ConvertTo-Json -Compress -Depth 6))'


@dataclass(frozen=True)
class BoxFacts:
    """What `probe` found on the box. Paths are the box's."""

    os: str
    arch: str
    cpu: str
    temp: str
    python: str | None
    python_version: tuple[int, int, int] | None
    psexec: str | None
    # The session of a logged-in desktop (explorer.exe), where PsExec -i runs a process.
    console_session: int | None
    # PCI device ids (upper-case hex) of the box's compute accelerators, from PnP.
    npu_pci_ids: tuple[str, ...]
    npu_names: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "os": self.os,
            "arch": self.arch,
            "cpu": self.cpu,
            "python": self.python,
            "python_version": ".".join(map(str, self.python_version))
            if self.python_version
            else None,
            "psexec": self.psexec,
            "console_session": self.console_session,
            "npu_pci_ids": list(self.npu_pci_ids),
            "npu_names": list(self.npu_names),
        }


_PROBE = r"""
$py = $null; $ver = $null
foreach ($name in @('python.exe', 'py.exe')) {
  $c = Get-Command $name -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($c -and $c.Source -notmatch 'WindowsApps') {
    try {
      $code = 'import sys,json;print(json.dumps([list(sys.version_info[:3]), sys.executable]))'
      $pa = @('-c', $code)
      if ($name -eq 'py.exe') { $pa = @('-3') + $pa }
      $out = & $c.Source @pa 2>$null | Select-Object -Last 1
      $j = $out | ConvertFrom-Json
      $py = $j[1]; $ver = $j[0]; break
    } catch { }
  }
}
$psexec = $null
foreach ($name in @('PsExec64.exe', 'PsExec.exe')) {
  $c = Get-Command $name -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($c) { $psexec = $c.Source; break }
}
$session = $null
$ex = Get-Process -Name explorer -ErrorAction SilentlyContinue | Select-Object -First 1
if ($ex) { $session = $ex.SessionId }
$ids = @(); $names = @()
$acc = Get-PnpDevice -PresentOnly -Class ComputeAccelerator -ErrorAction SilentlyContinue
$acc | ForEach-Object {
  if ($_.InstanceId -match 'DEV_([0-9A-Fa-f]{4})') { $ids += $Matches[1].ToUpper() }
  $names += $_.FriendlyName
}
$o = [ordered]@{
  os = [string](Get-CimInstance Win32_OperatingSystem).Caption
  arch = [string]$env:PROCESSOR_ARCHITECTURE
  cpu = [string](Get-CimInstance Win32_Processor | Select-Object -First 1).Name
  temp = [string]$env:TEMP
  python = $py; python_version = $ver; psexec = $psexec; console_session = $session
  npu_pci_ids = $ids; npu_names = $names
}
"""


@dataclass
class WindowsBox:
    """One Windows machine over `transport`, and the run directory this run made there."""

    target: SshTarget
    transport: Transport
    psexec_override: str | None = None
    work: str | None = None
    facts: BoxFacts | None = None
    # Seconds each step took, by step, for the report.
    timings: dict[str, float] = field(default_factory=dict)

    @classmethod
    def over_ssh(cls, target: SshTarget, psexec: str | None = None) -> WindowsBox:
        if shutil.which("ssh") is None or shutil.which("scp") is None:
            raise BoxError(
                "refused", f"{target.text} needs ssh and scp on this machine; neither is on PATH"
            )
        return cls(target=target, transport=SshTransport(target.host), psexec_override=psexec)

    # -- commands ----------------------------------------------------------------------

    def ps(self, script: str, what: str, timeout: float = COMMAND_TIMEOUT_S) -> Any:
        """Run `script`, which ends by printing its answer (`_answer`); the answer."""
        try:
            proc = self.transport.powershell(script, timeout)
        except subprocess.TimeoutExpired:
            raise BoxError(
                "run", f"{what} on {self.target.host} took over {timeout:.0f} s"
            ) from None
        except OSError as exc:
            raise BoxError("run", f"{what}: ssh could not be started: {exc}") from None
        return answer_of(proc, what)

    def put(self, local: Path, remote: str, timeout: float) -> None:
        started = time.monotonic()
        try:
            self.transport.put(local, remote, timeout)
        except subprocess.TimeoutExpired:
            raise BoxError(
                "run", f"copying {local.name} to the box took over {timeout:.0f} s"
            ) from None
        self.timings[f"put {local.name}"] = round(time.monotonic() - started, 1)

    def get(self, remote: str, local: Path, timeout: float) -> None:
        started = time.monotonic()
        try:
            self.transport.get(remote, local, timeout)
        except subprocess.TimeoutExpired:
            raise BoxError(
                "run", f"copying {remote} from the box took over {timeout:.0f} s"
            ) from None
        self.timings[f"get {Path(remote.replace(chr(92), '/')).name}"] = round(
            time.monotonic() - started, 1
        )

    # -- what the box is -----------------------------------------------------------------

    def probe(self) -> BoxFacts:
        got = self.ps(_PROBE + _answer("$o"), "probing the box")
        if not isinstance(got, dict):
            raise BoxError("run", f"probing the box answered {got!r:.200}")
        version = got.get("python_version")
        psexec = got.get("psexec")
        if self.psexec_override:
            psexec = self._psexec_at(self.psexec_override)
        self.facts = BoxFacts(
            os=str(got.get("os") or ""),
            arch=str(got.get("arch") or ""),
            cpu=str(got.get("cpu") or ""),
            temp=str(got.get("temp") or ""),
            python=got.get("python") or None,
            python_version=tuple(int(x) for x in version[:3])  # type: ignore[arg-type]
            if isinstance(version, list) and len(version) >= 3
            else None,
            psexec=psexec or None,
            console_session=got.get("console_session")
            if isinstance(got.get("console_session"), int)
            else None,
            npu_pci_ids=tuple(str(x) for x in _listed(got.get("npu_pci_ids"))),
            npu_names=tuple(str(x) for x in _listed(got.get("npu_names"))),
        )
        return self.facts

    def _psexec_at(self, path: str) -> str | None:
        got = self.ps(
            f"$p = {ps_quote(path)}\n"
            "$o = [ordered]@{ found = (Test-Path -LiteralPath $p -PathType Leaf) }\n"
            + _answer("$o"),
            "looking for PsExec",
        )
        return path if isinstance(got, dict) and got.get("found") else None

    def python_problem(self, facts: BoxFacts, minimum: tuple[int, int] = MIN_PYTHON) -> str | None:
        if facts.arch.upper() != "AMD64":
            arch = facts.arch or "an unknown architecture"
            return f"{self.target.host} is {arch}, not Windows x86-64"
        want = ".".join(map(str, minimum))
        if facts.python is None or facts.python_version is None:
            return (
                f"{self.target.host} has no Python on the ssh user's PATH (python.exe or py.exe, "
                f"not the Microsoft Store alias); install Python {want} or later for that user"
            )
        if facts.python_version[:2] < minimum:
            got = ".".join(map(str, facts.python_version))
            return (
                f"{self.target.host}'s Python is {got} at {facts.python}; {want} or later is needed"
            )
        return None

    def console_problem(self, facts: BoxFacts) -> str | None:
        if facts.psexec is None:
            where = (
                f"no file at {self.psexec_override}"
                if self.psexec_override
                else "neither PsExec64.exe nor PsExec.exe is on the ssh user's PATH"
            )
            return (
                f"{self.target.host} has no PsExec ({where}): the NPU run goes to the desktop "
                "session through Sysinternals PsExec, as every Intel NPU measurement did. Put "
                "PsExec on the box's PATH or name it with --psexec"
            )
        if facts.console_session is None:
            return (
                f"no one is logged in to a desktop on {self.target.host} (no explorer.exe): the "
                "NPU run goes to that session through PsExec -i"
            )
        return None

    # -- the run directory ---------------------------------------------------------------

    def make_work(self) -> str:
        root = self.target.root or (self.facts.temp if self.facts else "")
        if not root:
            raise BoxError("run", "the box named no %TEMP% and --device gave no work root")
        leaf = f"litetune-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}"
        path = root.rstrip("\\/") + "\\" + leaf
        made = self.ps(
            f"$d = {ps_quote(path)}\n"
            "New-Item -ItemType Directory -Path $d | Out-Null\n"
            "New-Item -ItemType Directory -Path (Join-Path $d 'tmp') | Out-Null\n"
            "$o = [ordered]@{ made = (Test-Path -LiteralPath (Join-Path $d 'tmp')) }\n"
            + _answer("$o"),
            "making the run directory",
        )
        if not (isinstance(made, dict) and made.get("made")):
            raise BoxError("run", f"the box could not make {path}")
        self.work = path
        return path

    def remove_work(self) -> str | None:
        """Remove this run's directory, after stopping any process still running from it.
        Returns why it is left, or None."""
        path = self.work
        if path is None:
            return None
        root = self.target.root or (self.facts.temp if self.facts else "")
        leaf = path.rsplit("\\", 1)[-1]
        if not (root and path.lower().startswith(root.rstrip("\\/").lower() + "\\")) or not (
            _WORK_LEAF.fullmatch(leaf)
        ):
            return f"{path} is not a run directory this run made under {root}; left as it is"
        script = (
            f"$d = {ps_quote(path)}\n"
            "$like = '*' + $d + '*'\n"
            "$ids = @(Get-CimInstance Win32_Process | "
            "Where-Object { $_.CommandLine -like $like } | ForEach-Object { $_.ProcessId })\n"
            "foreach ($p in $ids) { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue }\n"
            "if ($ids.Count) { Wait-Process -Id $ids -Timeout 60 -ErrorAction SilentlyContinue }\n"
            "$left = $null\n"
            "foreach ($i in 1..5) {\n"
            "  try { if (Test-Path -LiteralPath $d) { "
            "Remove-Item -LiteralPath $d -Recurse -Force -ErrorAction Stop }; "
            "$left = $null; break } catch { $left = [string]$_; Start-Sleep -Seconds 3 }\n"
            "}\n"
            "$o = [ordered]@{ left = $left; exists = (Test-Path -LiteralPath $d) }\n"
            + _answer("$o")
        )
        try:
            got = self.ps(script, "removing the run directory", timeout=300)
        except BoxError as exc:
            return f"{path} could not be removed: {exc}"
        if not isinstance(got, dict) or got.get("exists") is not False:
            said = got.get("left") if isinstance(got, dict) else f"the box answered {got!r:.200}"
            return f"{path} is still on the box, or its removal could not be confirmed: {said}"
        self.work = None
        return None

    def remote(self, *parts: str) -> str:
        if self.work is None:
            raise BoxError("run", "no run directory")
        return "\\".join([self.work, *parts])

    # -- files ---------------------------------------------------------------------------

    def fetch(self, url: str, sha256: str, dest: str, timeout: float) -> dict[str, Any]:
        """Download `url` on the box to `dest` and hold it to `sha256`; a mismatch removes it."""
        started = time.monotonic()
        got = self.ps(
            f"$f = {ps_quote(dest)}; $u = {ps_quote(url)}\n"
            "& curl.exe -sSL --fail --retry 3 -o $f $u\n"
            "$code = $LASTEXITCODE\n"
            "$h = $null; $n = $null\n"
            "if ($code -eq 0 -and (Test-Path -LiteralPath $f)) { "
            "$h = (Get-FileHash -Algorithm SHA256 -LiteralPath $f).Hash.ToLower(); "
            "$n = (Get-Item -LiteralPath $f).Length }\n"
            "$o = [ordered]@{ curl = $code; sha256 = $h; bytes = $n }\n" + _answer("$o"),
            f"downloading {url.rsplit('/', 1)[-1]}",
            timeout=timeout,
        )
        if not isinstance(got, dict) or got.get("curl") != 0:
            raise BoxError("run", f"the box could not download {url}: curl answered {got!r:.200}")
        if got.get("sha256") != sha256:
            self.ps(
                f"Remove-Item -LiteralPath {ps_quote(dest)} -Force\n$o = 1\n" + _answer("$o"),
                "removing a download",
            )
            raise BoxError(
                "refused",
                f"{url} downloaded on the box as sha256 {got.get('sha256')}, not the pinned "
                f"{sha256}; removed",
            )
        self.timings[f"fetch {url.rsplit('/', 1)[-1]}"] = round(time.monotonic() - started, 1)
        return {"url": url, "sha256": sha256, "bytes": got.get("bytes")}

    def sha256_of(self, path: str, timeout: float = 600) -> str | None:
        got = self.ps(
            f"$f = {ps_quote(path)}\n"
            "$h = $null; if (Test-Path -LiteralPath $f) { "
            "$h = (Get-FileHash -Algorithm SHA256 -LiteralPath $f).Hash.ToLower() }\n"
            "$o = [ordered]@{ sha256 = $h }\n" + _answer("$o"),
            f"hashing {path}",
            timeout=timeout,
        )
        return got.get("sha256") if isinstance(got, dict) else None

    def untar(self, archive: str, dest: str, timeout: float = 600) -> None:
        got = self.ps(
            f"$a = {ps_quote(archive)}; $d = {ps_quote(dest)}\n"
            "New-Item -ItemType Directory -Force -Path $d | Out-Null\n"
            "& tar.exe -xf $a -C $d\n"
            "$o = [ordered]@{ tar = $LASTEXITCODE }\n" + _answer("$o"),
            f"unpacking {archive}",
            timeout=timeout,
        )
        if not isinstance(got, dict) or got.get("tar") != 0:
            raise BoxError("run", f"tar.exe could not unpack {archive} on the box: {got!r:.200}")

    # -- running -------------------------------------------------------------------------

    def run_plain(self, cmd_file: str, timeout: float, what: str) -> int:
        """`cmd /c cmd_file` in the ssh session; its exit code."""
        started = time.monotonic()
        try:
            got = self.ps(
                f"& cmd.exe /c {ps_quote(cmd_file)} | Out-Null\n"
                "$o = [ordered]@{ code = $LASTEXITCODE }\n" + _answer("$o"),
                what,
                timeout=timeout,
            )
        except BoxError:
            self._stop_strays()
            raise
        self.timings[what] = round(time.monotonic() - started, 1)
        return (
            int(got["code"]) if isinstance(got, dict) and isinstance(got.get("code"), int) else -1
        )

    def run_console(self, cmd_file: str, timeout: float, what: str) -> int:
        """`cmd /c cmd_file` in the desktop session through PsExec -i; the exit code the
        command file wrote to `exit.txt` beside it. A command file that wrote none -- PsExec
        could not start it, or it died -- is a BoxError with what PsExec said."""
        facts = self.facts
        if facts is None or facts.psexec is None or facts.console_session is None:
            raise BoxError("refused", "the box has no PsExec or no desktop session")
        work = cmd_file.rsplit("\\", 1)[0]
        started = time.monotonic()
        try:
            got = self.ps(
                f"$ps = {ps_quote(facts.psexec)}; $w = {ps_quote(work)}\n"
                f"$c = {ps_quote(cmd_file)}\n"
                f"$said = & $ps -accepteula -nobanner -i {int(facts.console_session)} -w $w "
                "cmd.exe /c $c 2>&1 | Out-String\n"
                "$psx = $LASTEXITCODE\n"
                "$e = Join-Path $w 'exit.txt'\n"
                "$code = $null; if (Test-Path -LiteralPath $e) { "
                "$code = [int](([System.IO.File]::ReadAllText($e)).Trim()) }\n"
                "$o = [ordered]@{ psexec = $psx; code = $code; said = [string]$said }\n"
                + _answer("$o"),
                what,
                timeout=timeout,
            )
        except BoxError:
            self._stop_strays()
            raise
        self.timings[what] = round(time.monotonic() - started, 1)
        if not isinstance(got, dict) or not isinstance(got.get("code"), int):
            said = got.get("said") if isinstance(got, dict) else got
            psx = got.get("psexec") if isinstance(got, dict) else None
            text = re.sub(r"\s+", " ", str(said or "")).strip()[-600:] or "nothing"
            raise BoxError(
                "run",
                f"{what}: the command file wrote no exit.txt; PsExec exited {psx} and said: {text}",
            )
        return int(got["code"])

    def _stop_strays(self) -> None:
        """Stop what still runs from this run's directory after a timeout or a lost ssh."""
        if self.work is None:
            return
        try:
            self.ps(
                f"$like = '*' + {ps_quote(self.work)} + '*'\n"
                "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like $like } | "
                "ForEach-Object { "
                "Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }\n"
                "$o = 1\n" + _answer("$o"),
                "stopping the run's processes",
            )
        except BoxError:
            logger.warning("could not stop the processes of %s", self.work)

    def read_text(self, path: str, limit: int = 200_000) -> str | None:
        got = self.ps(
            f"$f = {ps_quote(path)}\n"
            "$t = $null\n"
            "if (Test-Path -LiteralPath $f) { $t = [System.IO.File]::ReadAllText($f) }\n"
            "$o = [ordered]@{ text = $t }\n" + _answer("$o"),
            f"reading {path}",
        )
        text = got.get("text") if isinstance(got, dict) else None
        return text[-limit:] if isinstance(text, str) else None


def _listed(value: object) -> list[Any]:
    if isinstance(value, list):
        return value
    return [] if value is None else [value]
