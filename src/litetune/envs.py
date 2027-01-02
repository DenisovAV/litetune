"""Per-stage Python environments.

Training and conversion cannot share an interpreter. `torch` + `transformers`
against `litert-torch` + `numpy<2.1` conflict irreconcilably, which is why
Google's own FunctionGemma notebooks tell the reader to restart the runtime
between steps, and why one of them opens with "uses ONLY mediapipe (no
ai-edge-torch) to avoid conflicts".

So the user installs one package and litetune provisions the rest: one venv per
stage, created on first use and cached. The same separation the cloud pipeline
achieves with two container images, on a laptop.

Every requirement is pinned. This is not caution for its own sake — the same
unpinned install command produced a working export on 2026-08-26 and
`AttributeError: pad_token` on 2026-08-30. Pinning the environment's *identity*
is useless if its *definition* resolves differently on different days, so
`StageEnv` refuses to build from an unpinned requirement.
"""

from __future__ import annotations

import codecs
import contextlib
import errno
import hashlib
import json
import logging
import os
import re
import selectors
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import venv
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import IO, Any, Protocol, cast

from litetune import wheels
from litetune.exits import read_returncode


class UnpinnedRequirement(ValueError):
    """Raised when an environment definition would float."""


class StageInterrupted(BaseException):
    """A termination signal arrived while a stage subprocess was running.

    `BaseException` rather than `Exception` so it unwinds like the interrupt it
    is instead of being caught as a stage failure -- but not `KeyboardInterrupt`,
    which already means "a person pressed Ctrl-C" to every reader of a log and
    to CPython's own exit status. A run ended by a hangup or by `kill` must not
    be reported as one the operator abandoned.
    """

    def __init__(self, signum: int):
        self.signum = signum
        name = signal.Signals(signum).name if signum in signal.Signals else str(signum)
        super().__init__(f"{name} arrived while a stage subprocess was running")


def env_cache_root() -> Path:
    """Where provisioned environments live. Public because `litetune env` shows it.

    A path a user is told to inspect or clear should have a name in the API, not
    only a shape in a docstring.
    """
    return _cache_root()


def litetune_cache_root() -> Path:
    """Where litetune keeps what it measured and may reuse (not environments, which live under
    `env_cache_root`): `LITETUNE_CACHE_DIR`, else `litetune` under the XDG cache home, the folder
    `env_cache_root` defaults to a subfolder of. Copying this folder to another machine is how a
    measurement made there is reused (`vla_verify`'s closed-loop reference)."""
    override = os.environ.get("LITETUNE_CACHE_DIR")
    if override:
        return Path(override)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "litetune"


def _cache_root() -> Path:
    override = os.environ.get("LITETUNE_ENV_DIR")
    if override:
        return Path(override)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "litetune" / "envs"


# A requirement is pinned if it fixes an exact version. `>=` is not a pin: it
# admits tomorrow's release, which is precisely the failure mode above. Read as
# pip reads it (`wheels.pin`), so a marker is neither part of the version nor a
# pin of its own: `torch>=2.0; python_version == "3.12"` holds an `==` and
# floats, where `sentencepiece==0.2.0; python_version < "3.13"` is a pin.
# The rest of a line after a credential's command-line flag (`--password VALUE`, `--token=`), a
# credential's name and `:` or `=` (`HF_TOKEN=`, `"token": "`, `Authorization: Bearer `), an
# auth scheme (`Bearer VALUE`) or a credential's name and a word (`password VALUE`): quoted,
# unquoted, cut short or escaped, the value is in it. Failing closed, every one of them is masked
# to the end of its line, whatever follows. Linear: every prefix is bounded and nothing after it
# backtracks. Then a Hugging Face token wherever it is, and the token variables' own values.
_CREDENTIAL_WORD = r"(?:token|password|secret|api[_-]?key|authorization)"
_CREDENTIAL_NAME = rf"[\w-]{{0,40}}{_CREDENTIAL_WORD}s?[\"']?"
_CREDENTIAL_IN_TEXT = re.compile(
    rf"(?im)((?<![\w-])--?[\w-]{{0,40}}{_CREDENTIAL_WORD}(?:[ \t]*=[ \t]*|[ \t]+)"
    rf"|{_CREDENTIAL_NAME}[ \t]*[:=][ \t]*"
    rf"|(?:\b(?:bearer|basic)|{_CREDENTIAL_NAME})[ \t]+).*$"
)
# The one exception: a registry's own failure to fetch a pull token, as containerd words it,
# kept only when the whole rest of its line is one of its two shapes, `unexpected status[ from
# GET request to URL]: 401 Unauthorized` or `Get "URL": dial tcp: ...`. Its URLs are already
# `redact_text`-ed, and a word in it that looks like a value is masked all the same.
_REGISTRY_PHRASE = re.compile(r"(?i)\bfailed to fetch (?:anonymous|oauth) token: \Z")
_REGISTRY_TAIL = re.compile(
    r"(?:unexpected status(?: from (?:GET|POST|HEAD) request to [^\s\"]{1,2000})?:? \d{3}"
    r"(?: [A-Za-z]{1,40}){0,5}"
    r"|(?:Get|Post|Head) \"[^\s\"]{1,2000}\": [\w .:/\[\]()<>,-]{0,2000})"
)
_VALUE_LIKE = re.compile(r"[A-Za-z0-9+=_~-]+")


def _value_like(word: str) -> bool:
    """A word a secret could be: 20 characters or more, or 8 and more with a letter and a digit."""
    return len(word) >= 20 or (
        len(word) >= 8 and any(c.isalpha() for c in word) and any(c.isdigit() for c in word)
    )


def _mask_credential(match: re.Match[str]) -> str:
    """The rest of the line masked, unless it is a registry's whole pull-token failure."""
    named = match.end(1)
    if _REGISTRY_PHRASE.search(
        match.string[max(0, named - 60) : named]
    ) and _REGISTRY_TAIL.fullmatch(match.string, match.end(1), match.end()):
        tail = match.group(0)[len(match.group(1)) :]
        return match.group(1) + _VALUE_LIKE.sub(
            lambda w: "***" if _value_like(w.group(0)) else w.group(0), tail
        )
    return match.group(1) + "***"


_HF_TOKEN_IN_TEXT = re.compile(r"\bhf_[A-Za-z0-9]{30,}")
_TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _masked(text: str) -> str:
    """`text` with credentials masked (`_CREDENTIAL_IN_TEXT`) and its URLs `redact_text`-ed."""
    for name in _TOKEN_VARIABLES:
        value = os.environ.get(name, "")
        if len(value) >= 8:
            text = text.replace(value, "***")
    text = _HF_TOKEN_IN_TEXT.sub("hf_***", redact_text(text))
    return _CREDENTIAL_IN_TEXT.sub(_mask_credential, text)


# A credential's name or flag, as `_masked_values` finds it, and what follows it: a count or a
# constant (`literal`), or any other value, which is masked with the rest of its line. Only a
# name with a value: an ordinary line that names a token ("token id 262144 is out of range")
# carries none, and is left as it is.
_VALUE_AFTER_NAME = re.compile(
    rf"(?im)((?<![\w-])--?[\w-]{{0,40}}{_CREDENTIAL_WORD}(?:[^\S\r\n]*=[^\S\r\n]*|[^\S\r\n]+)"
    rf"|{_CREDENTIAL_NAME}[^\S\r\n]*[:=]>?[^\S\r\n]*"
    # `password X`: a name and a space before its value, as a flag takes one. Not a token's name,
    # which ML text uses before words and counts (`_BARE_TOKEN` reads those).
    rf"|(?<![\w-])[\w-]{{0,40}}(?:password|secret|api[_-]?key|authorization)[\"']?"
    r"[^\S\r\n]+)"
    # A count or constant ends at a separator, a closing bracket or quote, whitespace or the end;
    # at "." or ":" only before whitespace or the end, at "/" only before another whole count, so
    # `token=448.S3cret` and `token=12:S3cret` are values, not counts. A quoted one ends at its
    # own closing quote (`pad_token='0'`), so `token="2 words"` is a value too.
    r"""(?:(?P<literal>(?P<quote>["'`])?(?:-?\d+(?:\.\d+)?|true|false|null|None|True|False))"""
    r"""(?(quote)(?=(?P=quote))|(?=[,;}\])\s`'"]|[.:](?:\s|$)|/\d+(?:\.\d+)?(?:[,;}\])\s`'"]|[.:](?:\s|$)|$)|$))|(?=\S))"""
)
# An authorization header's value is its scheme and everything after it (`token X`, `Digest
# username="u", response="X"`): the rest of the line.
_AUTHORIZATION_VALUE = re.compile(
    r"""(?im)((?<![\w-])[\w-]{0,40}authorization["']?[ \t]*[:=][ \t]*)\S.*$"""
)
# `Bearer X` and `Basic X` outside a header: masked when X looks like a value, so "Basic
# usage: ..." and "only basic indexing is supported" are quoted as they are.
_SCHEME_VALUE = re.compile(r"(?i)\b(bearer|basic)([ \t]+)([^\s\"',;]+)")


def _scheme_value(match: re.Match[str]) -> str:
    word = match.group(3)
    looks = _value_like(word) or (
        len(word) >= 8 and any(c.isupper() for c in word) and any(c.islower() for c in word)
    )
    return f"{match.group(1)}{match.group(2)}***" if looks else match.group(0)


def _masked_values(text: str) -> str:
    """`text` with the values of credentials masked, and nothing else: `name=value`,
    `name: value`, `--flag value`, an authorization header, `Bearer value`, a Hugging Face
    token anywhere, URL user information, and the token variables' own values. `_masked` is
    the fail-closed mask for pip's and docker's output, where a value can run to the end of
    its line."""
    for name in _TOKEN_VARIABLES:
        value = os.environ.get(name, "")
        if len(value) >= 8:
            text = text.replace(value, "***")
    text = _HF_TOKEN_IN_TEXT.sub("hf_***", redact_text(text))
    text = _AUTHORIZATION_VALUE.sub(lambda m: f"{m.group(1)}***", text)
    text = _SCHEME_VALUE.sub(_scheme_value, text)
    text = _bare_tokens_masked(text)
    return _values_masked(text)


# A token's name and a space (`token X`, `HF_TOKEN X`, `"token" X`): masked, with the rest of the
# line, when X looks like a value, so "token id 262144 is out of range", "12 tokens of 30 s" and
# "end_of_image_token without a token_str" are quoted as they are.
_BARE_TOKEN = re.compile(r"""(?im)(?<![\w-])(["']?[\w-]{0,40}tokens?["']?[^\S\r\n]+)([^\s:=]\S*)""")


def _bare_tokens_masked(text: str) -> str:
    # One pass: after a word that is not a value the scan goes on right after the name, so a
    # later name on the same line (`token id 5, HF_TOKEN X`) is read too.
    said: list[str] = []
    at = 0
    while (match := _BARE_TOKEN.search(text, at)) is not None:
        said.append(text[at : match.end(1)])
        at = match.end(1)
        if _value_like(match.group(2)):
            end = text.find("\n", at)
            end = len(text) if end < 0 else end
            said.append("***" + ("\r" if text[at:end].endswith("\r") else ""))
            at = end
    said.append(text[at:])
    return "".join(said)


# A token name's value that is a count or a constant, not a secret (`"eos_token":2`,
# `max_tokens=512`, `token=None,`): left as it is, and the pass goes on after it. Not after
# `password` or `secret`, whose value may be all digits.
_TOKEN_NAME = re.compile(r"""(?i)tokens?["']?[ \t]*(?:[:=]>?)?[ \t]*$""")


def _values_masked(text: str) -> str:
    """After every credential's name with a value, the rest of its line masked, in one pass
    from left to right: no value has a boundary to be read wrong, so a neighbouring name, a
    delimiter or a quote cannot let part of it through. A count or a constant after a token
    name is kept, and the pass goes on from its end."""
    said: list[str] = []
    at = 0
    while (match := _VALUE_AFTER_NAME.search(text, at)) is not None:
        if match.group("literal") and _TOKEN_NAME.search(match.group(1)):
            said.append(text[at : match.end()])
            at = match.end()
            continue
        start = match.end(1)
        end = text.find("\n", start)
        end = len(text) if end < 0 else end
        kept = "\r" if text[start:end].endswith("\r") else ""
        said.append(text[at:start] + "***" + kept)
        at = end
    said.append(text[at:])
    return "".join(said)


# The fields of a child's report litetune prints as the child's own words: masked where the
# report is read (`masked_messages`), and nothing else in it, since the rest is data litetune
# reads on (paths, file names, keys).
MESSAGE_FIELDS = (
    "reason",
    "refused",
    "failed",
    "training_refused",
    "error",
    # A Whisper int4 cache's notes (`stt_litert`): "<path>: <error>".
    "not_written",
    "qat_not_written",
)


# How deep a child's report may nest: far past any litetune writes, and short of Python's own
# recursion limit, so a deeper one is refused in one line (`ReportTooDeep`), not a traceback.
REPORT_DEPTH = 64


class ReportTooDeep(ValueError):
    """A child's report nested deeper than `REPORT_DEPTH`: read as a report that does not read."""


# What reading a child's JSON report can raise, for a caller that reads it as unreadable:
# `ReportTooDeep` and `json.JSONDecodeError` are `ValueError`s, and `json.loads` raises
# `RecursionError` on a deep enough document.
UNREADABLE_REPORT = (OSError, UnicodeDecodeError, ValueError, RecursionError)


def masked_messages(report: dict[str, Any]) -> dict[str, Any]:
    """`report` with every text under its `MESSAGE_FIELDS` `_masked_values`-ed, at any depth
    and in any shape a child gave it (a list of lines, a dict of causes), and with each dict
    nested in the rest read the same way. Every other value is as it was: a path such as
    `~/hf_downloads/out.litertlm` is read as the path it is. `ReportTooDeep` past
    `REPORT_DEPTH`."""
    return _masked_report(report, 0)


def _deeper(depth: int) -> int:
    if depth >= REPORT_DEPTH:
        raise ReportTooDeep(f"the report nests deeper than {REPORT_DEPTH} levels")
    return depth + 1


def _masked_report(report: dict[str, Any], depth: int) -> dict[str, Any]:
    depth = _deeper(depth)
    return {
        key: _masked_words(value, depth) if key in MESSAGE_FIELDS else _masked_nested(value, depth)
        for key, value in report.items()
    }


# A dict key that names a credential (`password`, `api_key`, `hf_token`, `Authorization`):
# its value is hidden whole, whatever its type; only a token's key (`max_tokens`) keeps a count
# or a constant, as `_TOKEN_NAME` does in text. A password may be all digits.
_SECRET_KEY = re.compile(rf"(?i)[\w.-]{{0,40}}{_CREDENTIAL_WORD}s?")
_TOKEN_KEY = re.compile(r"(?i)[\w.-]{0,40}tokens?")
_CONSTANT = re.compile(r"-?\d+(?:\.\d+)?|true|false|null|None|True|False")


def _counted_or_constant(value: Any) -> bool:
    if value is None or isinstance(value, bool | int | float):
        return True
    return isinstance(value, str) and _CONSTANT.fullmatch(value) is not None


def _masked_dict(value: dict[Any, Any], depth: int) -> dict[Any, Any]:
    # Keys masked as text; two that come out the same keep both entries, numbered.
    out: dict[Any, Any] = {}
    for key, item in value.items():
        secret = isinstance(key, str) and _SECRET_KEY.fullmatch(key) is not None
        kept = isinstance(key, str) and _TOKEN_KEY.fullmatch(key) and _counted_or_constant(item)
        said = "***" if secret and not kept else _masked_words(item, depth)
        shown = _masked_words(key, depth)
        name, n = shown, 2
        while name in out:
            name, n = f"{shown} ({n})", n + 1
        out[name] = said
    return out


def _masked_words(value: Any, depth: int) -> Any:
    # A message, whatever its shape: every text in it masked, keys included.
    if isinstance(value, str):
        return _masked_values(value)
    if isinstance(value, dict):
        return _masked_dict(value, _deeper(depth))
    if isinstance(value, list | tuple):
        depth = _deeper(depth)
        return type(value)(_masked_words(v, depth) for v in value)
    return value


def _masked_nested(value: Any, depth: int) -> Any:
    # Data, with the messages of the reports nested in it masked (`masked_messages`).
    if isinstance(value, dict):
        return _masked_report(value, depth)
    if isinstance(value, list | tuple):
        depth = _deeper(depth)
        return type(value)(_masked_nested(v, depth) for v in value)
    return value


# How much of the end of a child's output `masked_tail` masks: a build's output runs to megabytes.
TAIL_WINDOW = 64 * 1024


def masked_tail(
    text: str | bytes | None, limit: int, mask: Callable[[str], str] = _masked_values
) -> str:
    """The end of what a child said, credentials masked (`mask`) before it is cut to
    `limit`: a cut could part a value from its name. Only its last `TAIL_WINDOW` characters
    are masked, from a line's start, because masking goes by lines."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    said = (text or "").strip()
    if len(said) > TAIL_WINDOW:
        said = said[-TAIL_WINDOW:]
        if "\n" not in said:
            # One line longer than the window: where its credential's name was is cut away.
            return f"one line of {TAIL_WINDOW} characters or more, not shown"
        said = said.split("\n", 1)[1]
    return mask(said).strip()[-limit:]


def one_line(exc: BaseException, width: int = 300) -> str:
    """An exception as one line of a message: its first line, masked (`_masked`), at most
    `width` characters, or its type when it says nothing."""
    first = (str(exc).strip().splitlines() or [""])[0]
    return _masked_values(first)[:width] or type(exc).__name__


def _build_errors(said: str, limit: int = 10, width: int = 300) -> list[str]:
    """The `ERROR:` lines a build printed (`said`, masked already: `_masked`), each once, in
    order, at most `width` characters. pip `-v` indents a build's output, and only it:
    pip's own `ERROR:` lines start the line. It repeats a build's output when it builds the
    same package for its metadata and its wheel."""
    seen: list[str] = []
    for line in said.splitlines():
        if not line[:1].isspace():
            continue
        line = line.strip()[:width]
        if line.startswith("ERROR:") and line not in seen:
            seen.append(line)
    return seen[:limit]


def _is_pinned(requirement: str) -> bool:
    if requirement.startswith(("http://", "https://", "file://")):
        return True
    return wheels.pin(requirement) is not None


# A pip install of torch is minutes, not seconds; a stalled one is forever.
logger = logging.getLogger(__name__)

PROVISION_TIMEOUT_S = 1800

# Variables that let the host reach inside a stage environment and outrank its
# pins. `PYTHONPATH` is prepended ahead of the venv's own `site-packages`, so a
# directory holding `numpy.py` wins over the `numpy==2.0.2` this module went to
# such lengths to fix: measured 2026-09-09, the same interpreter reporting
# `2.0.2` with the variable unset and a planted module with it set. That is not
# a crash. It is a run recorded under a provenance it did not have -- the
# manifest still names the pin -- and the cache then replays it under the
# pinned identity. `PIP_TARGET` and `PIP_PREFIX` are the same shape one step
# earlier: they redirect the install out of the venv while `.litetune-ready` is
# still written over it.
#
# The line is drawn at *silent structural corruption*, not at everything that
# could change a result, and two cases decided where it falls.
#
# `PIP_INDEX_URL` and its relatives are not here, though they are the sharper
# hole on paper: measured 2026-09-09, pip reports `:env:.index-url` and fetches
# `pyyaml==6.0.2` from whatever host is named, so an environment whose identity
# hashes `numpy==2.0.2` could hold another index's idea of that name. They stay
# because a corporate mirror or an air-gapped installer is exactly how they are
# normally set, and dropping them would break machines that install correctly
# today in order to close a hole that requires an attacker already inside the
# user's environment. `PIP_CONFIG_FILE` settles it: unsetting it does not close
# the channel, it falls back to `/etc/pip.conf` and the user's own config,
# which can set `index-url` just as well. What actually answers this is the
# record, not the strip -- `export.resolve_toolchain` reads the resolved
# closure back with `pip freeze --all`, so what was installed is stated rather
# than assumed.
#
# `PIP_TARGET`, `PIP_PREFIX` and `PIP_ROOT` are a different case and do belong
# here: they do not change what is fetched, they put it somewhere else while
# pip still exits 0 and `.litetune-ready` is still written over a venv that
# now holds nothing. That is the failure this file exists to make impossible.
#
# `PYTHONEXECUTABLE` is here for the workers rather than the stage: it
# overrides `sys.executable`, which `multiprocessing`'s spawn start method --
# the default on macOS, and what a torch `DataLoader` uses -- relaunches
# workers with. The stage would hold its pins while the processes doing the
# work booted off another interpreter.
#
# `LD_PRELOAD` and `DYLD_INSERT_LIBRARIES` inject code under a correctly
# pinned package, which is the same false provenance one layer down. They are
# the least comfortable entries here, because preloading `libgomp` or an
# allocator is a documented torch workaround and stripping one turns a working
# machine into a crashing one. Kept anyway, and the reason is the direction of
# the failure: a dropped preload fails loudly and the warning below names it,
# while an honoured one produces a number nothing can tell apart from a real
# one. This file exists for the second kind.
# `LD_LIBRARY_PATH` and `DYLD_LIBRARY_PATH` are deliberately *not* here: they
# are the same shape, but unlike the rest they have ordinary legitimate uses --
# CUDA and MKL on clusters are routinely reached that way -- so stripping them
# would break working machines to close a hole nobody has been bitten by. The
# line is drawn at injection, not at search paths.
#
# Dropped rather than emptied. `PYTHONPATH=""` is not the same as unset on
# every platform, and an empty entry has meant "the current directory" often
# enough to be worth not relying on.
_HOST_OVERRIDES = (
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONEXECUTABLE",
    "PIP_TARGET",
    "PIP_PREFIX",
    "PIP_ROOT",
    "LD_PRELOAD",
    "DYLD_INSERT_LIBRARIES",
)

# What a stage's text is encoded in, decided here rather than by the machine.
# `_run_guarded` reads the pipes as UTF-8, and these are the child's side of
# that: `PYTHONUTF8=1` puts it in UTF-8 mode, and `PYTHONIOENCODING` is set
# too because it wins over the mode -- measured on 3.12, `PYTHONUTF8=1
# PYTHONIOENCODING=cp1252` gives `sys.stdout.encoding == "cp1252"`. Both are
# overwritten rather than defaulted: a host value would decide what a
# measurement's text looks like, which is the same argument `_HOST_OVERRIDES`
# makes about the pins, and `PYTHONUTF8=0` from a host would leave the child
# on the locale's encoding -- the ANSI code page on Windows.
#
# `utf-8:surrogateescape` and not bare `utf-8`: naming an encoding with no error
# handler sets the child's stdout to `strict`, where UTF-8 mode alone gives
# `surrogateescape` (PEP 540; measured on 3.12). Strict would make a child raise
# on a lone surrogate -- anything that came back through `os.fsdecode`, a path in
# a traceback -- and the runtime CLI catches that, prints "An error occurred" and
# exits zero, which is the failure this pair exists to prevent. The parent reads
# the pipe with `errors="surrogateescape"`, so the two agree: neither side
# raises on text the other could not represent.
_CHILD_TEXT = (("PYTHONUTF8", "1"), ("PYTHONIOENCODING", "utf-8:surrogateescape"))

# transformers 5.26.0 and later depend on `kernels` and, unless this says NO, replace layers of a
# model loaded on an NVIDIA GPU with ones downloaded from the Hub at that moment
# (`modeling_utils.from_pretrained`, `integrations/hub_kernels.py`): code no pin of an environment
# names.
_HUB_KERNELS = "USE_HUB_KERNELS"


# pip's two spellings of "there is no such distribution for this machine", and
# the package name it was looking for. `pip install` prints one of these and
# exits 1 without touching the network again, so the message a user gets for a
# package that exists but is not built for their platform reads the same as one
# for a package that does not exist at all. Names are compared through
# `wheels.canonical`, since pip prints whichever spelling the requirement used.
_canonical = wheels.canonical

_NO_DISTRIBUTION = re.compile(
    r"(?:Could not find a version that satisfies the requirement|"
    r"No matching distribution found for)\s+([A-Za-z0-9._-]+)"
)

# What to say when the missing distribution is the converter, whether
# `wheels` found it missing before pip was asked or pip found it missing
# itself. The first is a list of the files the *pinned* release publishes, so a
# wheel published under a later version changes nothing until the pin moves --
# not a table of platforms that goes on refusing after upstream ships. pip's
# answer is still read, for what that list cannot see: a wheel added to the
# pinned release later, or one on an index other than PyPI.
_CONVERTER_PACKAGES = ("litert-converter",)
_CONVERTER_UNAVAILABLE = (
    "{package} has no distribution for this machine, and `convert litertlm` cannot run without "
    "it: it is the MLIR converter that turns a checkpoint into a `.tflite`. Its releases carry "
    "wheels for manylinux x86_64 and macOS on Apple Silicon and no source distribution, so "
    "Windows, ARM Linux and Intel macOS have nothing to install -- upstream tracks it as "
    "google-ai-edge/litert-torch#968. Besides `convert litertlm`, the environments of GR00T "
    "N1.7 and π0.5 pin it, so their `tune`, `convert` and `verify` need it too; `prepare`, "
    "`tune`, `verify`, `bundle` and `convert onnx` of every other model install everywhere "
    "their own pins do. Convert on a "
    "machine that has it (a Linux box, WSL2, Colab) and bring the `.litertlm` back -- `verify` "
    "takes it with the float checkpoint it came from and asks nothing of this environment"
)


# How long to wait for the pipes after killing a process group. A grandchild
# that called `setsid()` itself escapes the group, and if it still holds the
# inherited stdout it can keep an unbounded read open forever -- which would
# put back the unbounded wait this whole change exists to remove, one level
# out from where the original bug was.
_DRAIN_AFTER_KILL_S = 10

# How long to wait for the child to become reapable once it has been SIGKILLed
# and its pipes are done. Short because by this point the only thing that can
# still delay it is an uninterruptible sleep, which no wait would survive
# either; the alternative is leaving a zombie for the life of the run.
_REAP_AFTER_KILL_S = 5

# One read. The size is CPython's own in `Popen._communicate`, and it is
# copied rather than chosen: nothing here measured a better one, and matching
# the code this stands in for is the cheapest way to be sure the difference
# between them is not the read size. Chunking is not observable in the output
# -- both paths join before decoding -- so this is about syscall count alone.
_READ_CHUNK = 32768

# How many times in a row a read may answer EINTR, per pipe, before that pipe
# is given up on. PEP 475 has `os.read` retry a signal itself unless a Python
# handler raised, so even one is unusual and a run of them means something
# else is wrong. The bound is what stops the drain spinning: measured with a
# read that always raises, 34,862 attempts in 30 ms, because the descriptor
# stays ready and `select` hands it straight back.
_MAX_INTERRUPTED_READS = 8

# How long a stage gets between SIGTERM and SIGKILL. Long enough for torch to
# finish a `save_pretrained` it had started, short enough that a wedged process
# cannot meaningfully extend the timeout it already blew through.
_TERM_GRACE_S = 5

# The two `CreateProcess` flags a stage starts with on Windows, with the values
# and meanings in Microsoft's "Process Creation Flags". `CREATE_SUSPENDED`: "The
# primary thread of the new process is created in a suspended state, and does
# not run until the ResumeThread function is called" -- so the child is in its
# job before it can start anything. `CREATE_NEW_PROCESS_GROUP`: "The new process
# is the root process of a new process group ... The process identifier of the
# new process group is the same as the process identifier", which is the group
# `GenerateConsoleCtrlEvent` addresses. `subprocess` exports the second, on
# Windows only, and never the first; both are spelled out here, which also lets
# the Windows sequence be tested on any host.
_CREATE_SUSPENDED = 0x00000004
_CREATE_NEW_PROCESS_GROUP = 0x00000200

# The exit code `TerminateJobObject` gives every process it ends: the one
# CPython's `Popen.terminate` passes to `TerminateProcess` on Windows, which
# `Popen.kill` is an alias of (`_winapi.TerminateProcess(self._handle, 1)`,
# `Lib/subprocess.py`). A stage litetune kills therefore ends with the same code
# whether the job or `Popen` did it. No such code reaches `exits` from a kill:
# every path that kills a stage ends in a raised exception.
_JOB_KILL_EXIT_CODE = 1

# The longest one wait on a Windows stage blocks before control comes back to
# the interpreter, which is where Python runs a pending signal handler. See
# `_communicate_in_slices`. Copied rather than chosen: it is the 0.25 s `Popen`
# itself gives a child after a KeyboardInterrupt (`_sigint_wait_secs`,
# `Lib/subprocess.py`), and nothing here measured a better one.
_INTERRUPT_POLL_S = 0.25

# Windows has no `SIGKILL`, and reading the attribute unconditionally is enough
# to raise there -- inside the very handler that was reporting a timeout, so
# the timeout would never be reported at all. `None` means "kill through
# `Popen.kill`", which is what `subprocess` does on that platform anyway.
_SIGKILL = getattr(signal, "SIGKILL", None)

# Names already named in a warning during the current run. `run` is called once
# per prompt during evaluation and Colab sets `PYTHONPATH` by default, so a
# per-call warning is hundreds of identical lines through a progress report --
# but "once per process" is the wrong grain for a library, where a notebook or a
# service is one process spanning many independent runs. `forget_reported_drops`
# is what a run boundary calls to get its own record.
_REPORTED_DROPS: set[str] = set()


def forget_reported_drops() -> None:
    """Start a fresh record of which host variables have been reported dropped.

    Called at the top of a run so the second run in one process says what the
    first one did, rather than inheriting its silence.
    """
    _REPORTED_DROPS.clear()


class _StageEnvBuilder(venv.EnvBuilder):
    """`venv.EnvBuilder`, linking the interpreter's own file when it links.

    `venv` links `sys._base_executable` as given. Where that is itself a link, every
    stage environment would hang off it, and recreating it would leave them all
    dangling. The
    resolved file is what a copy would have been taken from: `shutil.copyfile`
    follows links.
    """

    def ensure_directories(self, env_dir):
        context = super().ensure_directories(env_dir)
        if self.symlinks:
            context.executable = os.path.realpath(context.executable)
            # `pyvenv.cfg`'s `home` is written from this.
            context.python_dir = os.path.dirname(context.executable)
        return context


def _interpreter_in(root: Path) -> Path:
    """Where `venv` puts the interpreter inside `root`.

    One function because there were two spellings: `provision` built
    `Scripts/python.exe` on Windows while `StageEnv.python` looked for
    `Scripts/python`, which `venv` never creates there. That cost nothing
    while `ready` read only the marker file; once `ready` also checks the
    interpreter, the mismatch would make every Windows environment read as
    unprovisioned forever -- reinstalling torch on every invocation while
    `litetune env` called each working environment `incomplete`.
    """
    if os.name == "nt":
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def _console_script_in(root: Path, name: str) -> Path | None:
    """The console script `name` inside `root`, or None to fall back to `-m`.

    Windows entry points are `.exe` wrappers, so looking only for the bare name
    there finds nothing and every stage silently takes the `python -m` path --
    which works for `pip` and not for `litert-torch`, whose module is not
    executable that way.
    """
    bindir = root / ("Scripts" if os.name == "nt" else "bin")
    candidates = [bindir / f"{name}.exe", bindir / name] if os.name == "nt" else [bindir / name]
    return next((c for c in candidates if c.exists()), None)


def _group_of(proc: subprocess.Popen) -> int | None:
    """The child's process group, when signalling it is safe and meaningful.

    `None` where there is no `killpg`, where the lookup is refused, or where
    the group turns out to be our own -- `start_new_session=True` means it
    cannot be, but a wrong answer here SIGKILLs the session running litetune,
    so the invariant is checked rather than trusted.
    """
    # `sys.platform` rather than `os.name`: the same answer, and the one the type
    # checker narrows on, so `mypy --platform win32` does not report the calls
    # below as missing there.
    if sys.platform == "win32" or not hasattr(os, "killpg"):
        return None
    # A host that ignores SIGCHLD has the kernel reap children the moment they
    # exit, and `Popen` never learns: `returncode` stays None while the pid --
    # which *is* the group id -- is already free to be handed out again. No
    # check closes that window, because any observation is stale by the time
    # the signal goes out. So the group is not used there at all, and the
    # direct child is what can be reached safely. Losing the sweep on such a
    # host is the price of not signalling a stranger's group on every other.
    sigchld = getattr(signal, "SIGCHLD", None)
    if sigchld is not None and signal.getsignal(sigchld) == signal.SIG_IGN:
        logger.debug("SIGCHLD is ignored, so a stage's descendants cannot be collected safely")
        return None
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        # Not recovered from `proc.pid`. That fallback was added because macOS
        # answers ESRCH for a zombie leader where Linux still reports its
        # group, and it was justified by "we only get here with the child
        # unreaped". `SA_NOCLDWAIT`, set through `sigaction`, breaks that: the
        # kernel reaps, `getsignal` cannot see the flag, `returncode` stays
        # None, and the pid is free -- so the fallback could aim a SIGKILL at
        # whoever holds that number now. The zombie case is solved instead by
        # reading the group at spawn, where the child is certainly alive; see
        # `StageEnv.run`.
        return None
    return None if pgid == os.getpgid(0) else pgid


class Reach(Enum):
    """How far a kill got. A bool had room for two of these four.

    The distinction is `checks.Outcome`'s, one layer down: "the group is gone"
    and "nothing could be signalled" are both *not* "killed", and only one of
    them means something is still running. A caller that logs the difference
    can say what it knows instead of guessing at a rogue grandchild.

    Ordered worst-to-best so `max()` can take the best reach achieved rather
    than the last one attempted -- a SIGTERM that reached the whole group must
    not be reported as "nothing could be signalled" because the SIGKILL after
    it was refused.

    A plain `Enum`, not `str, Enum`: the values are never read.
    """

    NOTHING = 0  # every attempt was refused; it is still out there
    ALREADY_GONE = 1  # nothing to signal, and nothing left running
    CHILD_ONLY = 2  # only the direct child; descendants are not covered
    GROUP = 3  # the whole process group was signalled

    def __lt__(self, other: Reach) -> bool:
        return self.value < other.value


def _signal_tree(proc: subprocess.Popen, pgid: int | None, sig: int | None) -> Reach:
    """Deliver `sig` to the group if there is one, else to the child alone.

    `sig` is `None` where the platform has no such signal -- Windows has no
    `SIGKILL` -- and the child is then killed through `Popen.kill`, which is
    what `subprocess` itself does there.

    A process that has already gone reports `ALREADY_GONE` rather than success:
    between a timeout firing and this call is exactly where a process finishes
    on its own, so it is the ordinary case and not a failure, but it is also
    not evidence that anything was signalled.
    """
    # `pgid` is always None on Windows (`_group_of`); the platform is named as
    # well so the type checker knows `killpg` is not reached there.
    if sys.platform != "win32" and pgid is not None and sig is not None:
        try:
            os.killpg(pgid, sig)
            return Reach.GROUP
        except ProcessLookupError:
            return Reach.ALREADY_GONE
        except OSError:
            # `PermissionError` among them: a setuid child cannot be signalled
            # by its parent. Fall through and try the child directly.
            pass
    try:
        if sig is None:
            proc.kill()
        else:
            proc.send_signal(sig)
    except ProcessLookupError:
        return Reach.ALREADY_GONE
    except (OSError, ValueError):
        # `ValueError` is Windows' answer to a signal it does not support.
        return Reach.NOTHING
    # `Popen.send_signal` polls first and returns silently for a child already
    # reaped, and it swallows `ProcessLookupError` from `os.kill` besides -- so
    # the arm above cannot fire on this path. Read what that poll learned
    # rather than polling again: a second poll of our own would reap on the
    # EPERM fallback, freeing the group id the caller is still holding.
    if proc.returncode is not None:
        return Reach.ALREADY_GONE
    return Reach.CHILD_ONLY


def _kill_tree(
    proc: subprocess.Popen,
    grace: float = _TERM_GRACE_S,
    stop: Callable[[], bool] | None = None,
    pgid: int | _StageJob | _BreakOnly | None = None,
    pump: Callable[[float], None] | None = None,
) -> Reach:
    """End the child and everything it spawned: SIGTERM, then SIGKILL.

    Returns the best reach achieved, so a caller can say "and it could not be
    killed" rather than leaving a leaked process to be diagnosed later as
    somebody else's out-of-memory kill.

    SIGTERM first because this replaced something gentler. Before the child had
    a session of its own, Ctrl-C reached it as SIGINT through the terminal and
    torch got to run its own handlers -- which for `tune` is the difference
    between a checkpoint written and a file truncated mid-`save_pretrained`.
    Going straight to SIGKILL would have been a quiet downgrade of that, so the
    grace is the part that keeps the replacement honest; SIGKILL still follows,
    because a wedged process must not be able to outlast its own timeout.

    On Windows `pgid` carries the stage's job instead (`_StageJob`), or the
    process group it leads without one (`_BreakOnly`), and `_kill_job` and
    `_kill_break_only` do the same thing in that platform's terms.
    """
    if isinstance(pgid, _StageJob):
        # Before the `returncode` check below, because a job is still worth
        # ending after the child has exited: what it started is in there too.
        return _kill_job(proc, pgid, grace, stop, pump)
    if isinstance(pgid, _BreakOnly):
        return _kill_break_only(proc, pgid, grace, stop, pump)
    if proc.returncode is not None:
        return Reach.ALREADY_GONE
    # Read before anything can poll, and `poll()` is deliberately not called
    # here. It reaps, and reaping the leader does two bad things at once: it
    # frees the pid that *is* the group id, and it makes `getpgid` answer
    # ESRCH so the id cannot be recovered. A guard that polled first therefore
    # skipped the group kill in exactly the state this module is written for --
    # the child exited, a grandchild still holds the pipe -- and the descendant
    # survived. Measured as a leak. The auto-reaping hazard that guard was
    # aiming at is handled where it can be handled without reaping, in
    # `_group_of`.
    # A group read at spawn beats one looked up now: by the time a kill runs,
    # the leader may be a zombie whose group macOS will not report.
    pgid = pgid if pgid is not None else _group_of(proc)
    reached = _signal_tree(proc, pgid, signal.SIGTERM)
    if reached is Reach.ALREADY_GONE or proc.returncode is not None:
        # `Popen.send_signal` polls before it signals, so the direct-child leg
        # -- reached whenever `killpg` was refused -- can reap the leader on
        # its way through. Once that happens the group id is no longer ours,
        # and on macOS this is the *ordinary* path: a group whose only member
        # is a zombie answers EPERM, which looks exactly like the setuid case.
        return reached
    if reached is not Reach.NOTHING and grace > 0:
        try:
            still_ours = _wait_without_reaping(proc, pgid, grace, stop, pump)
        except BaseException:
            # The grace is the one part of this function that can be
            # interrupted -- a Ctrl-C during it raises straight through --
            # and every exception there used to take the SIGKILL with it.
            # Measured on a real tree: SIGTERM sent, SIGKILL not, the leader
            # unreaped and the group still alive. That is the leak this
            # module exists to prevent, produced by the keystroke that was
            # asking for the stage to stop sooner rather than to outlive us.
            # Guarded the way the ordinary path at the top of this function
            # is: once the leader has been reaped the group id is no longer
            # ours, and a second termination signal can have reaped it while
            # this grace was being interrupted. Signalling anyway aims
            # SIGKILL at whatever now owns that number.
            #
            # It does skip the `still_ours` check below, and that is the
            # trade rather than an oversight: that check is what the grace
            # returns, and the grace is what just raised.
            #
            # `returncode` is the same evidence the ordinary path at the top
            # of this function uses -- no better, and no worse. It is not
            # proof: `_group_of` spells out that a host using `SA_NOCLDWAIT`
            # has the kernel reap with `returncode` still None and the pid
            # already free, and that neither `Popen` nor `getsignal` can see
            # it. That hole is open on both paths and is not closed here;
            # what this check does close is the ordinary case, where a
            # second termination signal reaped the leader through
            # `send_signal` while this grace was being interrupted.
            #
            # `returncode`, not `poll()`. Polling reaps, and reaping the
            # leader here is the very hazard the top of this function is
            # arranged around -- it would free the number and then aim the
            # SIGKILL at it.
            if proc.returncode is None:
                _signal_tree(proc, pgid, _SIGKILL)
            raise
        # Withheld only where there is a group to mis-target. With no group the
        # final signal goes through `Popen`, which polls first and cannot reach
        # a stranger -- and on Linux `waitid` answers ECHILD for any pid that
        # is not our child, so withholding it there stopped the SIGKILL
        # unconditionally. CI caught that; this machine could not, because
        # CPython has no `os.waitid` on macOS before 3.13.
        if not still_ours and pgid is not None:
            return reached
    # Unconditionally, even where the child exited on the SIGTERM: what it
    # spawned is not covered by its own exit, and this is the signal that
    # collects them. Measured 2026-09-09: a group whose leader has exited but
    # is not yet reaped still exists and still takes a signal, which is what
    # makes this safe -- and why the wait above must not reap.
    return max(reached, _signal_tree(proc, pgid, _SIGKILL))


def _wait_without_reaping(
    proc: subprocess.Popen,
    pgid: int | None,
    grace: float,
    stop: Callable[[], bool] | None = None,
    pump: Callable[[float], None] | None = None,
) -> bool:
    """Wait for the child to exit, leaving it reapable.

    `proc.wait()` would be the obvious call and is the wrong one: it reaps, and
    a process group id *is* the leader's pid, so reaping frees the number this
    function's caller is about to send SIGKILL to. Measured 2026-09-09: with
    the leader reaped and no other member, `killpg` answers `ESRCH` and the id
    is free for reuse; unreaped, the group is still there.

    Two ways to watch without reaping, because neither covers every host.
    `waitid` with `WNOWAIT` reports the exit and leaves the child reapable, but
    it does not exist on macOS -- measured, on the Python this project is
    developed against, where the guard has to stay on `waitid` itself because
    `os.P_PID` and `os.WNOWAIT` are both present there anyway. Failing that,
    signalling the group with 0 asks whether anything in it is still there,
    which is the question this wait is really about: it ends early when the
    whole group is gone, and that is also how a *second* termination signal
    cuts this wait short, since its own hard kill empties the group.

    With neither, the grace is slept out. Slower when the child obeys at once,
    never wrong.

    `pump` is given the waiting interval instead of `time.sleep`, so the
    pipes are emptied while the child shuts down. Without it a stage that
    writes more than a pipe buffer on its way out blocks in `write` and
    spends the whole grace blocked -- see `_PipeDrain`.
    """
    deadline = time.monotonic() + grace
    waitid = getattr(os, "waitid", None)
    while True:
        if stop is not None and stop():
            # A second termination signal has already killed outright, so there
            # is nothing left for this wait to give.
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return True
        # Neither probe exists on Windows, where the grace is slept out; the
        # platform is named so the type checker does not look for them there.
        if sys.platform != "win32" and waitid is not None:
            try:
                if waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                    # Exited, and still reapable: the pid stays pinned, so the
                    # caller's group id is still its own.
                    return True
            except ChildProcessError:
                # Somebody else reaped it: the pid, and so the group id, is
                # free *now*. Reported rather than swallowed, because the
                # caller's next act is a `killpg` on that number.
                return False
            except OSError as exc:
                # We could not observe, which is not the same as "it exited".
                # Sleeping out the rest of the grace is what this function
                # promises; returning here would silently make the grace zero.
                logger.debug("cannot watch pid %d without reaping it: %s", proc.pid, exc)
                waitid = None
        elif sys.platform != "win32" and pgid is not None:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                # Unambiguous: the group is empty.
                return True
            except PermissionError:
                # Ambiguous, and only on one platform. macOS answers EPERM for
                # a group whose sole member is an unreaped zombie -- measured
                # -- so reading it as "nothing live left" is what keeps the
                # grace from being slept out in full there, which matters
                # because `os.waitid` is missing from CPython on macOS before
                # 3.13. On Linux EPERM has only the ordinary meaning: a live
                # group we may not signal, which is a stage that execed a
                # setuid helper -- and returning there would take away the
                # grace from exactly the shutdown it exists to protect.
                if sys.platform == "darwin":
                    return True
                logger.debug("cannot probe process group %d, so waiting out the grace", pgid)
                # Stop probing, not stop waiting: the grace is what the setuid
                # descendant needs, and it is the one thing we can still give.
                pgid = None
            except OSError as exc:
                logger.debug("cannot probe process group %d: %s", pgid, exc)
                pgid = None
        interval = min(0.05, remaining)
        if pump is not None:
            pump(interval)
        else:
            time.sleep(interval)


# ---------------------------------------------------------------------------
# Windows: a job object per stage
# ---------------------------------------------------------------------------
#
# What the session and the process group are on POSIX, a job is on Windows:
# `start_new_session` is ignored there (`_execute_child` takes it as
# `unused_start_new_session`, `Lib/subprocess.py`), and `Popen.kill` is
# `TerminateProcess` on the direct child alone. The kernel32 calls are in
# `litetune.winjob`; the order they are made in, and what each failure means,
# is decided here, behind `_JobApi`, so it runs on any host with a fake in the
# API's place.


class _JobApi(Protocol):
    """The Win32 job calls a stage needs, one per step. Each raises `OSError`."""

    def create_job(self) -> int:
        """A job that ends every process in it when its last handle closes."""
        ...

    def assign(self, job: int, proc: subprocess.Popen) -> None: ...

    def resume(self, proc: subprocess.Popen) -> None:
        """Let a child created with `CREATE_SUSPENDED` run."""
        ...

    def active_processes(self, job: int) -> int: ...

    def process_ids(self, job: int) -> list[int]: ...

    def terminate(self, job: int, exit_code: int) -> None: ...

    def close(self, job: int) -> None: ...

    def send_ctrl_break(self, pid: int) -> None:
        """`CTRL_BREAK_EVENT` to the console process group `pid` leads."""
        ...


@dataclass(eq=False)
class _StageJob:
    """A stage's job object: what `pgid` is on POSIX.

    It travels in the `pgid` parameter of the guard, `_kill_and_drain` and
    `_kill_tree` rather than in a parameter of its own, because existing test
    doubles stand in for those three with exactly `(proc, pgid=...)`.
    `_kill_tree` tells a job, a `_BreakOnly` and a process group id apart by
    type.
    """

    api: _JobApi
    handle: int
    closed: bool = False
    _uncounted: bool = False

    def active_processes(self) -> int | None:
        """How many processes the job holds now, or None if it will not say."""
        try:
            return self.api.active_processes(self.handle)
        except OSError as exc:
            self._unanswered(exc)
            return None

    def process_ids(self) -> list[int] | None:
        """The pids the job holds now, or None if it will not say."""
        try:
            return self.api.process_ids(self.handle)
        except OSError as exc:
            self._unanswered(exc)
            return None

    def _unanswered(self, exc: OSError) -> None:
        if not self._uncounted:
            self._uncounted = True
            logger.debug("cannot count the processes in a stage's job: %s", exc)

    def close(self) -> None:
        """Let go of the job, once.

        Once, because a closed handle's value can be handed out again, and a
        second `CloseHandle` would then close somebody else's.
        """
        if self.closed:
            return
        self.closed = True
        try:
            self.api.close(self.handle)
        except OSError as exc:
            # A warning and not a raise: this runs in a `finally`, and raising
            # would replace whatever the stage itself ended with.
            logger.warning(
                "could not close the job object of a stage (%s): anything still in it runs "
                "until litetune exits, which closes the handle",
                exc,
            )


@dataclass(eq=False)
class _BreakOnly:
    """A stage that leads a console process group of its own and is in no job.

    What is left when the job could not take the child after it was created
    suspended in a group of its own (`_windows_stage`): Ctrl-Break still
    reaches everything in the group, but nothing collects what ignores it.
    """

    api: _JobApi


# Whether the "no job" warning has been given. Per process, not per run: the
# host cannot do it, and that does not change between runs.
_NO_JOB_WARNED = False

# What a stage without a job, started as before jobs, loses: said in the
# warning, because the reader is the one who will find the leftovers.
_WITHOUT_A_JOB = (
    "stages here start as they did before job objects, and stopping one -- a timeout, Ctrl-C, "
    "Ctrl-Break -- ends its own process and not what it started; a forced kill of litetune "
    "ends neither"
)

# And one that already leads a console process group when the job refuses it.
_WITHOUT_ASSIGNMENT = (
    "it leads a console process group of its own, so stopping it still sends Ctrl-Break to "
    "everything it started, but whatever ignores Ctrl-Break is not collected, a forced kill of "
    "litetune ends nothing, and a Ctrl-C typed at the console reaches the stage only through "
    "litetune (CREATE_NEW_PROCESS_GROUP disables Ctrl-C in the group)"
)


def _warn_no_job(what: str, exc: BaseException, lost: str) -> None:
    global _NO_JOB_WARNED
    if _NO_JOB_WARNED:
        logger.debug("no job object for a stage either: %s (%s)", what, exc)
        return
    _NO_JOB_WARNED = True
    logger.warning("%s (%s): %s. Said once per process.", what, exc, lost)


def _windows_job_api() -> _JobApi | None:
    """The job API where a stage runs in a Windows job; None everywhere else.

    The one place the start of a stage reads the platform. Everything after it
    takes the API it is handed, which is what lets the Windows sequence run on
    a POSIX host with a fake in its place.

    `winjob` loads kernel32 through ctypes, and a CPython built without
    `_ctypes` cannot import it: that host is told once and its stages run as
    they did before jobs.
    """
    if sys.platform != "win32":
        return None
    try:
        from litetune import winjob

        return winjob.API
    except (ImportError, AttributeError) as exc:
        _warn_no_job("could not load litetune.winjob", exc, _WITHOUT_A_JOB)
        return None


class _DeferredSignals:
    """SIGINT and SIGBREAK held back while a Windows stage has no owner yet.

    From just before `Popen` until the guard owns the running child there are
    states no `finally` can clean up: a Ctrl-C inside `Popen.__init__` after
    `CreateProcess` returned loses the only handle to a suspended child, and a
    Ctrl-Break with no Python handler ends litetune while the child is
    suspended and in no job yet. So for that stretch both signals are recorded
    instead of acted on (main thread only, where `signal.signal` works; a
    handler that came from C is left alone, since Python could not put it
    back). An ignored signal is recorded like any other and then dropped at
    delivery, because its handler is `SIG_IGN` again by then.

    The hand-over is what keeps that true up to the guard. The recorders stay
    installed until the guard is in place; the guard is given `originals` and
    replaces the recorder with its own handler, keeping the original as the
    one to put back (`_kill_child_if_we_are_told_to_exit`'s `inherited`).
    `hand_to_guard` then puts back what the guard did not take -- SIGINT,
    always -- and `deliver` hands what was recorded to whatever handles it by
    then: the guard's handler for SIGBREAK, `KeyboardInterrupt` for SIGINT,
    the path the signal would have taken had it arrived a moment later. A
    handler that is `SIG_DFL` gets `signal.raise_signal`.
    """

    def __init__(self) -> None:
        self.originals: dict[int, Any] = {}
        self.handed = False
        self._arrived: list[int] = []
        self._delivered = False
        # One bound method, kept: `restore` recognises its own recorder by
        # identity, and every attribute access would make a new one.
        self._recorder = self._record
        for name in ("SIGINT", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is None:
                continue
            try:
                if signal.getsignal(sig) is None:
                    continue
                self.originals[sig] = signal.signal(sig, self._recorder)
            except (ValueError, OSError) as exc:
                # Off the main thread. The guard says so when it cannot install
                # either, and that is the warning that matters.
                logger.debug("cannot hold back %s while a stage starts: %s", name, exc)

    def _record(self, signum: int, _frame: Any) -> None:
        self._arrived.append(signum)

    def restore(self) -> None:
        """Put back each disposition still bound to the recorder; SIGINT last.

        One signal at a time, and each forgotten only once it is back, so an
        interruption part-way leaves the rest for the next call -- the
        `finally` in `_windows_stage` makes one -- rather than a recorder
        nobody reads bound for the life of the process. SIGINT last, because
        until it is back a Ctrl-C is recorded rather than raised in here. A
        signal the guard took over is no longer bound to the recorder, and is
        only forgotten: the guard puts the original back itself.
        """
        for sig in sorted(self.originals, key=lambda s: s == signal.SIGINT):
            if signal.getsignal(sig) is self._recorder:
                signal.signal(sig, self.originals[sig])
            del self.originals[sig]

    def hand_to_guard(self) -> None:
        """The guard owns the child now: give back what it did not take."""
        self.handed = True
        self.restore()

    def deliver(self) -> None:
        self.restore()
        if self._delivered:
            return
        self._delivered = True
        for signum in self._arrived:
            handler = signal.getsignal(signum)
            if callable(handler):
                handler(signum, None)
            elif handler == signal.SIG_DFL:
                signal.raise_signal(signum)


def _spawn_suspended(
    argv: Sequence[str], env: Mapping[str, str] | None, job: bool
) -> subprocess.Popen:
    """`_spawn` with the creation flags a job needs, or none without one."""
    return _spawn(argv, env, _CREATE_SUSPENDED | _CREATE_NEW_PROCESS_GROUP if job else 0)


@contextlib.contextmanager
def _windows_stage(
    argv: Sequence[str], env: Mapping[str, str] | None, api: _JobApi
) -> Iterator[tuple[subprocess.Popen, _StageJob | _BreakOnly | None, _DeferredSignals]]:
    """Start a Windows stage in a job of its own, and own both until the block ends.

    The order is the reason for all of it. The job is created first, so a
    host that cannot create one starts its stage exactly as before jobs -- no
    process group either, since `CREATE_NEW_PROCESS_GROUP` disables Ctrl-C in
    the group ("Process Creation Flags") and only a job's Ctrl-Break makes up
    for that. With a job, the child is created suspended and in a process
    group of its own, assigned, and only then resumed: a child assigned after
    it started has a window in which a grandchild is created outside the job,
    and nothing would ever collect that one. A grandchild then joins by
    default: "After a process is associated with a job, by default any child
    processes it creates using CreateProcess are also associated with the job"
    (Microsoft, "Job Objects").

    A job that will not take the child leaves it in its process group and in
    no job (`_BreakOnly`); a child that cannot be resumed is terminated, never
    handed back or waited on, and an `OSError` names the step. Each of those
    hosts is named once per process.

    Everything this starts is let go of in the one `finally` below, on every
    route: a suspended child terminated; a running one the guard never took
    over stopped without a grace (`_end_unowned`); the job emptied and closed.
    Closing the job is what ends whatever the stage left running, so it
    happens only when the block is done with the stage.

    SIGINT and SIGBREAK are held from before `Popen` until the guard owns the
    child (`_DeferredSignals`, the third value yielded): the caller passes its
    `originals` to the guard, calls `hand_to_guard` as the first thing the
    guard covers, and `deliver` once the first wait has started the pipe
    readers.
    """
    held = _DeferredSignals()
    job: _StageJob | None = None
    proc: subprocess.Popen | None = None
    tree: _StageJob | _BreakOnly | None = None
    suspended = False
    completed = False
    try:
        try:
            job = _StageJob(api, api.create_job())
        except OSError as exc:
            _warn_no_job("could not create a job object for a stage", exc, _WITHOUT_A_JOB)
        proc = _spawn_suspended(argv, env, job is not None)
        suspended = job is not None
        tree = job
        if job is not None:
            try:
                api.assign(job.handle, proc)
            except OSError as exc:
                job.close()
                job = None
                tree = _BreakOnly(api)
                _warn_no_job(
                    f"could not put {_describe(proc)} in a job object", exc, _WITHOUT_ASSIGNMENT
                )
            try:
                api.resume(proc)
            except OSError as exc:
                raise OSError(
                    f"could not resume {_describe(proc)}, which was created suspended so that it "
                    f"could be put in a job first: {exc}"
                ) from exc
            suspended = False
        yield proc, tree, held
        completed = True
    finally:
        try:
            if proc is not None and suspended:
                _abandon_suspended(proc, in_a_job=job is not None)
            elif proc is not None and not held.handed:
                _end_unowned(proc, tree)
        finally:
            try:
                if job is not None:
                    _let_go_of_job(job, proc, completed)
            finally:
                held.deliver()


def _let_go_of_pipes(proc: subprocess.Popen) -> None:
    """Close the two pipe ends `Popen` opened on our side of a stage nobody reads."""
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()


def _abandon_suspended(proc: subprocess.Popen, in_a_job: bool) -> None:
    """End a child that never ran, and let go of what `Popen` opened for it.

    `Popen.kill` is `TerminateProcess` on Windows (`Lib/subprocess.py`), which
    asks nothing of the process, suspended or not. Then the bounded reap, and
    the two pipe ends `Popen` opened on our side, which nothing else is going
    to close. Where it was assigned, closing its job ends it as well, which is
    the caller's next step.
    """
    try:
        proc.kill()
    except OSError as exc:
        logger.warning(
            "could not terminate %s, which was created suspended and never ran (%s): %s",
            _describe(proc),
            exc,
            "closing its job ends it" if in_a_job else "it stays suspended until it is ended",
        )
    finally:
        _reap(proc)
        _let_go_of_pipes(proc)


def _end_unowned(proc: subprocess.Popen, tree: _StageJob | _BreakOnly | None) -> None:
    """Stop a running stage the guard never took over: no grace, then the reap.

    Reached only when control left `_windows_stage` between the resume and the
    guard -- an exception that was not a held signal. Nothing else will stop
    this one: the caller's own kill is inside the guard.

    Through handles only, and no Ctrl-Break. `TerminateJobObject` on the job
    where there is one, `Popen.kill` -- `TerminateProcess` on the handle
    `Popen` keeps -- where there is not. A Ctrl-Break is addressed by pid,
    and `_ctrl_break_reaches_our_child` says what that cannot rule out: the
    child exiting between the check and the send, and its number naming
    another group by then. With no grace to give, that risk buys nothing.
    """
    try:
        if isinstance(tree, _StageJob):
            _terminate_job(proc, tree)
        else:
            _signal_tree(proc, None, None)
    finally:
        _reap(proc)
        _let_go_of_pipes(proc)


def _job_holds_nothing(job: _StageJob, proc: subprocess.Popen) -> bool:
    """Whether every process in the stage's job has exited.

    `ActiveProcesses` at 0 says so. The accounting page says a count is
    decremented "when the terminated process exits and all references to the
    process are released" -- of a process whose association failed a limit --
    and `Popen` keeps its child's handle, a reference, for as long as it lives.
    Measured, the count does reach 0 for an exited child whose handle is still
    open: `test_a_grace_ends_when_the_tree_has_exited`, on windows-latest,
    CPython 3.10.11. That is one host, so the pid list stands behind it: a job
    whose only pid is our child's, once the child has exited, holds nothing
    either.

    The child's exit is established before the list is read, and not after. A
    live child can start a grandchild and exit between the two; read the other
    way round, a list taken while the child was alone would vouch for a job
    that is not empty. Read this way round, the child was already dead when
    the list was taken, and a dead child starts nothing.
    """
    if job.active_processes() == 0:
        return True
    if proc.poll() is None:
        return False
    ids = job.process_ids()
    return ids is not None and set(ids) <= {proc.pid}


def _still_in_job(job: _StageJob, proc: subprocess.Popen) -> int | None:
    """How many processes besides our exited child the job holds; None if unknown.

    The child's exit is read first, for the reason `_job_holds_nothing` gives.
    """
    exited = proc.poll() is not None
    ids = job.process_ids()
    if ids is None:
        return None
    return sum(1 for pid in ids if not (exited and pid == proc.pid))


def _let_go_of_job(job: _StageJob, proc: subprocess.Popen | None, completed: bool) -> None:
    """Empty the job and close it: the end of a stage's life on Windows.

    Closing a kill-on-close job ends what it holds, and asynchronously, so a
    job that still holds processes is terminated and waited on first: the
    caller's next step can be `provision`'s rollback removing the very
    directory those processes run from. A stage that had *finished* with
    processes still running is said out loud, because POSIX does not do this
    -- a process group outlives its leader -- and a stage that left a server
    running behind it would otherwise lose it without a word.
    """
    try:
        if proc is None or job.closed or _job_holds_nothing(job, proc):
            return
        if completed:
            left = _still_in_job(job, proc)
            logger.warning(
                "%s finished with %s process%s it started still running; closing its job ends "
                "them, where a POSIX stage's process group would have outlived it",
                _describe(proc),
                "an unknown number of" if left is None else left,
                "" if left == 1 else "es",
            )
        _terminate_job(proc, job)
    finally:
        job.close()


def _ctrl_break_reaches_our_child(proc: subprocess.Popen) -> bool:
    """Whether `proc.pid` may be handed to `GenerateConsoleCtrlEvent` now.

    Never 0: `GenerateConsoleCtrlEvent` sends a group id of 0 to "all processes
    that share the console of the calling process", litetune among them.

    And only while the child is alive. "The identifier is valid from the time
    the process is created until the process has been terminated" (Microsoft,
    "Process Handles and Identifiers"), and a child created with
    `CREATE_NEW_PROCESS_GROUP` leads the group with its own pid -- so a live
    child is a group id that is ours. `poll()` is how that is asked, and on
    Windows it is safe in a way it is not on POSIX: it is `WaitForSingleObject`
    on the handle `Popen` keeps, and the handle stays open
    (`Popen._internal_poll`, `Lib/subprocess.py`).

    What that sentence does not cover is the interval between this check and
    the send: Microsoft's reference does not say whether a pid can be reused
    while a handle to its terminated process is still open, and this does not
    assume it.
    """
    return proc.pid > 0 and proc.poll() is None


def _send_ctrl_break(proc: subprocess.Popen, api: _JobApi) -> Reach:
    """Ctrl-Break to the stage's process group: GROUP if it went, NOTHING if not.

    Not sent to a child that has exited (its group id is no longer known to be
    ours), and refused by `GenerateConsoleCtrlEvent` when litetune has no
    console -- in either case the caller gives no grace, since there is no
    signal for one to follow.
    """
    if not _ctrl_break_reaches_our_child(proc):
        return Reach.NOTHING
    try:
        api.send_ctrl_break(proc.pid)
    except OSError as exc:
        logger.debug("no Ctrl-Break for %s (%s), so no grace", _describe(proc), exc)
        return Reach.NOTHING
    return Reach.GROUP


def _wait_until(
    done: Callable[[], bool],
    grace: float,
    stop: Callable[[], bool] | None = None,
    pump: Callable[[float], None] | None = None,
) -> bool:
    """Wait up to `grace` for `done()`, pumping between looks. True if it came.

    `stop` is the guard's escalation, as in `_wait_without_reaping`: a second
    signal has already killed outright, so this one stops waiting.
    """
    deadline = time.monotonic() + grace
    while True:
        if stop is not None and stop():
            return False
        if done():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        interval = min(0.05, remaining)
        if pump is not None:
            pump(interval)
        else:
            time.sleep(interval)


def _kill_job(
    proc: subprocess.Popen,
    job: _StageJob,
    grace: float = _TERM_GRACE_S,
    stop: Callable[[], bool] | None = None,
    pump: Callable[[float], None] | None = None,
) -> Reach:
    """`_kill_tree` for a stage in a job: Ctrl-Break, a grace, then the job.

    `CTRL_BREAK_EVENT` to the child's process group is the nearest thing to
    SIGTERM: it reaches every process in the group that shares litetune's
    console, and "all console processes have a default handler function that
    calls the ExitProcess function" while a process that installs its own gets
    to run it (`GenerateConsoleCtrlEvent`). The grace ends as soon as the job
    holds nothing (`_job_holds_nothing`). `pump` is called through it as on
    POSIX, but on Windows it only sleeps -- `select` refuses pipes there -- and
    what keeps the pipes empty is the pair of reader threads the first
    `communicate` slice started (`Popen._communicate`, `Lib/subprocess.py`).
    Then `TerminateJobObject`, which "it is not possible for any of the
    processes associated with the job to postpone or handle".

    A job already closed is ALREADY_GONE: its handle value may belong to
    something else by now. No Ctrl-Break, and so no grace, where
    `_send_ctrl_break` declines -- and none at all with a grace of 0, the
    guard's escalation, where the job's own handle ends everything anyway.
    """
    if job.closed or _job_holds_nothing(job, proc):
        return Reach.ALREADY_GONE
    # No Ctrl-Break where there is no grace to give it: it is addressed by
    # pid (`_ctrl_break_reaches_our_child`), and the hard kill that follows
    # goes through the job's handle anyway.
    reached = _send_ctrl_break(proc, job.api) if grace > 0 else Reach.NOTHING
    if reached is Reach.GROUP and grace > 0:
        try:
            if _wait_until(lambda: _job_holds_nothing(job, proc), grace, stop, pump):
                return Reach.GROUP
        except BaseException:
            # The same rescue as POSIX's: a Ctrl-C during the grace must not
            # take the hard kill with it.
            _terminate_job(proc, job)
            raise
    return max(reached, _terminate_job(proc, job, pump))


def _terminate_job(
    proc: subprocess.Popen, job: _StageJob, pump: Callable[[float], None] | None = None
) -> Reach:
    """`TerminateJobObject` and a bounded wait for it, or `Popen.kill` where refused.

    The wait because termination is asynchronous: `TerminateJobObject` acts
    "as if TerminateProcess were called for each process", and "TerminateProcess
    is asynchronous; it initiates termination and returns immediately".
    """
    try:
        job.api.terminate(job.handle, _JOB_KILL_EXIT_CODE)
    except OSError as exc:
        logger.warning(
            "could not terminate the job of %s (%s): killing its own process instead, and what "
            "it started is left to the job being closed at the end of the stage",
            _describe(proc),
            exc,
        )
        return _signal_tree(proc, None, None)
    if not _wait_until(lambda: _job_holds_nothing(job, proc), _REAP_AFTER_KILL_S, pump=pump):
        logger.warning(
            "the job of %s still holds processes %d s after it was terminated",
            _describe(proc),
            _REAP_AFTER_KILL_S,
        )
    return Reach.GROUP


def _kill_break_only(
    proc: subprocess.Popen,
    tree: _BreakOnly,
    grace: float = _TERM_GRACE_S,
    stop: Callable[[], bool] | None = None,
    pump: Callable[[float], None] | None = None,
) -> Reach:
    """`_kill_tree` for a stage in a process group of its own and in no job.

    Ctrl-Break to the group, a grace that ends when the child exits -- the only
    process there is a handle to -- then `Popen.kill` on the child alone.
    """
    reached = _send_ctrl_break(proc, tree.api) if grace > 0 else Reach.NOTHING
    if reached is Reach.GROUP and grace > 0:
        try:
            if _wait_until(lambda: proc.poll() is not None, grace, stop, pump):
                return Reach.GROUP
        except BaseException:
            _signal_tree(proc, None, None)
            raise
    return max(reached, _signal_tree(proc, None, None))


def _handle_pending_signals() -> None:
    """Run, on the main thread, any signal handler still pending after a slice.

    Coming back to the interpreter is not always enough on Windows. A signal
    arrives there on another thread, and CPython sets the eval breaker for
    whichever thread runs next (`_PyEval_SignalReceived`, bpo-42296, in
    `Python/ceval.c` of 3.10); that thread recomputes it for itself
    (`eval_frame_handle_pending`), and when it is not the main thread the
    breaker comes back cleared, so the main thread runs on without the
    handler. That is read from the source and has not been seen happen: the
    59-second interrupts once put down to it were `_clamp_negative_wait`'s
    unclamped wait, and with the wait clamped, 60 interrupts on Python
    3.10.11 each reached the wait within 0.18 s with this re-install switched
    off, as with it on. It stays, as a guard costing one `signal.signal` a
    slice.

    `signal.signal` checks every pending signal itself before it changes a
    handler (`signal_signal_impl`, `Modules/signalmodule.c`), whatever the
    breaker says, so putting a handler back runs them here. The one put back
    is SIGBREAK's, which the guard owns for the whole wait
    (`_kill_child_if_we_are_told_to_exit`): putting SIGINT's back instead
    would undo whatever a caller's own SIGINT handler had just done to SIGINT,
    since the pending handlers run before the handler is set. Main thread
    only, where `signal.signal` works, and only a Python handler -- the
    guard's: where the guard could not install one, SIGBREAK keeps a
    disposition this does not touch, and its wait is as it was before this.
    """
    sig = getattr(signal, "SIGBREAK", None)
    if sig is None or threading.current_thread() is not threading.main_thread():
        return
    handler = signal.getsignal(sig)
    if callable(handler):
        signal.signal(sig, handler)


def _communicate_in_slices(
    proc: subprocess.Popen,
    timeout: float | None,
    *,
    after_first_wait: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Any, Any]:
    """`proc.communicate(timeout=timeout)`, in waits short enough for a signal to land.

    On Windows `communicate` waits in `Thread.join` on its two reader threads
    (`Popen._communicate`, `Lib/subprocess.py`), and before 3.14 that join
    cannot be interrupted there: "Pressing Ctrl-C while blocked in
    threading.Lock.acquire, threading.RLock.acquire, and threading.Thread.join
    now interrupts the function call and raises a KeyboardInterrupt exception
    on Windows" is gh-125541, new in 3.14.0a2. And on every version a Python
    handler for any other signal runs only once the main thread is back in the
    interpreter: CPython's C-level handler wakes a blocked wait for SIGINT
    alone (`signal_handler` in `Modules/signalmodule.c` sets `sigint_event`
    `if (sig_num == SIGINT)`), so SIGBREAK's handler waits for the join to
    return. Each slice returns within `_INTERRUPT_POLL_S`.

    Nothing is lost between slices: "Catching this exception and retrying
    communication will not lose any output" (`Popen.communicate`, the
    `subprocess` documentation). On Windows the reader threads the first call
    started go on reading into the same buffers. Once the stage's own deadline
    has passed the last slice's `TimeoutExpired` is re-raised, and
    `_run_guarded` builds the one its callers have always had from it.

    `after_first_wait` runs once, after the first slice: by then the reader
    threads exist, so a signal held back while the stage started is acted on
    with its pipes being emptied.

    POSIX keeps the single call: its `communicate` waits in `select`, which a
    signal interrupts, running the handler then (PEP 475).

    `timeout` None is no deadline, as it is to `communicate`: the slices go on
    until the stage ends.
    """
    deadline = clock() + timeout if timeout is not None else float("inf")
    while True:
        wait = min(_INTERRUPT_POLL_S, max(0.0, deadline - clock()))
        try:
            result = proc.communicate(timeout=wait)
        except subprocess.TimeoutExpired:
            _handle_pending_signals()
            if after_first_wait is not None:
                then, after_first_wait = after_first_wait, None
                then()
            if clock() >= deadline:
                raise
        else:
            if after_first_wait is not None:
                after_first_wait()
            return result


def _run_guarded_in_a_job(
    argv: Sequence[str], timeout: float | None, env: Mapping[str, str] | None, jobs: _JobApi
) -> subprocess.CompletedProcess[str]:
    """`_run_guarded` on Windows: the same guard, wait and kill, around a job.

    The body is `_run_guarded`'s, with the job in the place of the process
    group, `_windows_stage` owning the child and the job, and the wait taken
    in slices. Kept beside it rather than folded into it so the POSIX path
    reads as it always has.
    """
    with _windows_stage(argv, env, jobs) as (proc, tree, held):
        # The guard replaces the held SIGBREAK directly, keeping the original as
        # the one to put back; `hand_to_guard` is the first thing it covers.
        with _kill_child_if_we_are_told_to_exit(proc, tree, inherited=held.originals):
            try:
                held.hand_to_guard()
                out, err = _communicate_in_slices(proc, timeout, after_first_wait=held.deliver)
            except subprocess.TimeoutExpired as expired:
                out, err = _kill_and_drain(proc, tree, (expired.output, expired.stderr))
                # With no deadline (None) the slices never give up, so `timeout` is not None
                # here; the fallback only keeps the type whole.
                waited = timeout if timeout is not None else expired.timeout
                raise subprocess.TimeoutExpired(argv, waited, output=out, stderr=err) from None
            except BaseException:
                # As in `_run_guarded`: the discarded drain is not seeded.
                _kill_and_drain(proc, tree, seed=False)
                raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


@contextlib.contextmanager
def _kill_child_if_we_are_told_to_exit(
    proc: subprocess.Popen,
    pgid: int | _StageJob | _BreakOnly | None = None,
    *,
    inherited: Mapping[int, Any] | None = None,
):
    """Take the child down with us on SIGTERM or SIGHUP -- or SIGBREAK on Windows.

    `start_new_session=True` is what lets a timeout kill everything the stage
    spawned, but it also took the child out of the terminal's process group --
    and a hangup on that group, an SSH session dropping or a window closing, is
    how an interactive run used to be cleaned up. Python turns only SIGINT into
    an exception, so the `except BaseException` in `run` cannot stand in for
    these two: without this, `kill <litetune>` or a dropped connection leaves a
    six-hour torch run holding its memory, which is the very thing the process
    group was introduced to prevent.

    A signal the process was already ignoring is left alone. `nohup` sets
    SIGHUP to `SIG_IGN` for exactly one purpose -- to survive the hangup that
    ends the SSH session -- and installing over it would turn the documented
    way to run a six-hour `tune` into the one way to lose it. The same holds
    for a supervisor that ignores SIGTERM on purpose.

    The previous disposition is restored before the signal is re-raised, so the
    process still dies the way it would have. Signals can only be installed on
    the main thread; elsewhere this is a no-op rather than an error, because a
    library that refused to run off the main thread would be worse than one
    that cleans up in fewer cases.

    Windows has no SIGHUP, and `os.kill` with any number but the two CTRL_*
    events is `TerminateProcess` there (`os_kill_impl`,
    `Modules/posixmodule.c`), which runs no handler at all. What reaches a
    console process as a signal is Ctrl-C or Ctrl-Break, typed at the console
    or sent with `GenerateConsoleCtrlEvent` -- "treated as a signal (SIGINT or
    SIGBREAK)" (Microsoft, "CTRL+C and CTRL+BREAK Signals"). So SIGBREAK is
    guarded where it exists, under the same rules. On Windows the handler does
    not re-deliver: see the end of it.

    Closing the console window sends CTRL_CLOSE_EVENT instead, and no Python
    handler is counted on for it. Whether CPython's C runtime passes it on as
    SIGBREAK is not in Microsoft's CRT reference for `signal`; either way a
    console handler that returns for that event has "the system terminates
    the process", within a 5000 ms time-out (`HandlerRoutine`). What covers
    it is the job: the process ending closes litetune's handle, and the job
    was created with kill-on-close.

    `inherited` maps a signal to the disposition it had before something else
    took it over for a moment -- `_DeferredSignals`, holding SIGINT and
    SIGBREAK while a Windows stage starts. That is the disposition this guard
    stands in for: it decides whether the signal was ignored, and it is the
    one put back on the way out, rather than the recorder in its place.
    """
    installed: dict[int, Any] = {}
    handling = False
    # Set by a second termination signal and read by the first invocation's
    # grace. Needed because SIGKILL does not empty a group -- the leader stays
    # an unreaped zombie -- so "the wait notices on its own" holds only where
    # there is a group to watch, and not on the child-only fallback.
    escalated = False

    def take_the_child_with_us(signum, _frame):
        nonlocal handling, escalated
        # Our handler stays installed while it runs, so a second signal
        # re-enters here. Measured: three SIGTERMs a second apart against a
        # child that ignores them took 8.0s to give up instead of 5.0s, because
        # each nested call started its own grace.
        #
        # The second signal means "stop harder", so it skips the grace and
        # kills outright -- and then *returns*, rather than raising. Raising
        # through the first invocation was the earlier attempt and it was
        # worse: the first frame never reached its restore or its re-delivery,
        # so the process died of an uncaught exception instead of the signal,
        # and `run`'s handler then started a fresh grace of its own. Returning
        # leaves the first invocation to finish, and it finishes at once,
        # because emptying the group is exactly what its wait is watching for.
        if handling:
            escalated = True
            _kill_tree(proc, grace=0, pgid=pgid)
            return
        handling = True
        # The same drain the timeout path uses, for the same reason: without
        # something emptying the pipes, a stage that writes more than a pipe
        # buffer while shutting down blocks in `write` and is SIGKILLed part
        # way through its `save_pretrained`. Measured with a stage writing
        # 200,000 bytes on SIGTERM: it never reached the end of its handler.
        # This is the path that matters most for that, because it is the one
        # `kill <litetune>` and a dropped SSH session take.
        #
        # What it reads is dropped. The process is on its way out and no
        # caller reads a stage's output on this path; the point is to unblock
        # the child, not to keep what it says.
        drain = _PipeDrain(proc, seed=False)
        try:
            _kill_tree(proc, stop=lambda: escalated, pgid=pgid, pump=drain.pump)
        finally:
            drain.close()
            # Reset before the re-delivery below, and before `run`'s cleanup
            # runs under this same guard, so a later TERM or HUP re-enters
            # this handler rather than being swallowed.
            #
            # An earlier version never reset it, and a `finally` rather than a
            # plain assignment after the `try` is what this has to be. The
            # grace just above is not the damage either way -- `handling` is
            # set during it in every version, and a second signal there takes
            # the escalation branch at the top of this handler on purpose.
            #
            # The two routes out of the `try` differ in what is left pointing
            # here. When the grace returns, the signal being handled is put
            # back on its previous disposition below, and only the other of
            # TERM and HUP can still reach this handler. When the grace is
            # interrupted -- a Ctrl-C while it waits -- the restore below never
            # runs, and both of them can. A plain reset would be skipped on
            # exactly that second route, which is why it is a `finally`.
            #
            # With `handling` left set, whichever of them arrived took the
            # escalation branch and returned instead of ending litetune, for
            # the whole of `run`'s cleanup -- a grace, the drain and the reap,
            # `_TERM_GRACE_S` plus `_DRAIN_AFTER_KILL_S` plus
            # `_REAP_AFTER_KILL_S`, up to 5 + 10 + 5 = 20 seconds on either
            # route. (SIGKILL always got through, and SIGINT was never this
            # guard's to swallow -- it installs only TERM, HUP and BREAK.)
            handling = False
        if sys.platform == "win32":
            # Not a re-delivery there. `os.kill(os.getpid(), signum)` is
            # `GenerateConsoleCtrlEvent` for CTRL_C_EVENT and CTRL_BREAK_EVENT
            # and `TerminateProcess(handle, signum)` for any other number
            # (`os_kill_impl`, `Modules/posixmodule.c`): SIGBREAK is 21, so
            # litetune would end with exit code 21, past `cli`'s "interrupted"
            # report and its exit 4. The tree is already down, so this raises
            # what the embedded case below raises, and the guard's own
            # `finally` restores the dispositions on the way out.
            raise StageInterrupted(signum)
        # `None` means the handler in place was installed from C and cannot be
        # restored from Python -- `signal.signal(sig, None)` is a `TypeError`.
        # Falling back to the default is what "die the way we would have" means
        # when the previous disposition is not expressible here.
        previous = installed.get(signum)
        signal.signal(signum, signal.SIG_DFL if previous is None else previous)
        os.kill(os.getpid(), signum)
        # Reached only where that disposition returns instead of ending the
        # process -- litetune embedded in a larger application whose own
        # handler carries on. Returning here would resume `communicate()` over
        # a child we just killed and hand the caller a `-9`, which `exits`
        # reports as the out-of-memory killer: our own kill, blamed on the
        # machine. This carries the signal number instead, because
        # `KeyboardInterrupt` already means one specific thing to every reader
        # and to CPython's exit status, and nobody typed Ctrl-C.
        raise StageInterrupted(signum)

    # Installation is inside the `try` whose `finally` restores, not before
    # it. A signal can arrive the moment a handler is in place -- before
    # `signal.signal` has even returned -- and on Windows the handler raises;
    # with the loop outside, that exception skipped the restore and left this
    # handler bound for good, closed over a stage that had ended. For the
    # same reason the disposition being replaced is recorded *before* the
    # call, and taken back out if the call fails.
    try:
        for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is None:
                continue
            try:
                if inherited is not None and sig in inherited:
                    current, taken_over = inherited[sig], True
                else:
                    current, taken_over = signal.getsignal(sig), False
                if current == signal.SIG_IGN:
                    continue
                installed[sig] = current
                replaced = signal.signal(sig, take_the_child_with_us)
                if not taken_over:
                    installed[sig] = replaced
            except (ValueError, OSError) as exc:
                installed.pop(sig, None)
                # Off the main thread, or a platform without this signal -- the
                # message must not pick one. `warning`, not `debug`: the
                # consequence is a six-hour torch run outliving the SIGTERM that
                # was meant to end it, and `cli` leaves the level at WARNING
                # unless asked for more.
                logger.warning(
                    "no %s guard for %s (%s): a termination signal will not reach it",
                    name,
                    _describe(proc),
                    exc,
                )
        yield
    finally:
        for sig, previous in installed.items():
            # `None` is a handler installed from C, which Python cannot express
            # and so cannot restore. Leaving ours in place is the worse of the
            # two: it would outlive this call, closed over a process that no
            # longer exists. The default is at least the platform's own answer.
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, signal.SIG_DFL if previous is None else previous)


class _PipeDrain:
    """Read a child's pipes without reaping it, and keep what was read.

    `communicate()` is the obvious call and cannot do this job, for two
    reasons the module has measured.

    It reaps. A process group id *is* the leader's pid, so a reap before the
    SIGKILL frees the number the kill is aimed at -- the same hazard
    `_wait_without_reaping` exists for, one function further out.

    And it can only run *after* the kill, which left nothing emptying the
    pipes during the grace. A pipe holds 65,536 bytes -- measured on the
    machine this was written on, by writing to one until EAGAIN; a stage that writes
    more than that on its way out -- a torch traceback, a progress bar
    flushing its last frames, `save_pretrained` logging each shard -- blocks
    in `write`, never reaches the end of its shutdown, and is SIGKILLed at the
    end of a grace it spent blocked. The grace helped a quiet stage and not a
    talkative one, which is the wrong way round: the talkative one is the one
    with something to say.

    Reads are raw `os.read` on the file descriptors, the way CPython's own
    `Popen._communicate` does it, and the decode happens once at the end. A
    text-mode pipe is a `TextIOWrapper`; reading one incrementally either
    blocks waiting to complete a multi-byte character or raises when the
    descriptor is non-blocking.
    """

    def __init__(
        self,
        proc: subprocess.Popen,
        already: tuple[str | bytes | None, str | bytes | None] = (None, None),
        *,
        seed: bool = True,
    ) -> None:
        self._out: list[bytes] = []
        self._err: list[bytes] = []
        self._encoding = _encoding_of(proc.stdout)
        self._err_encoding = _encoding_of(proc.stderr)
        # Whatever a `communicate` before us already took off the pipes. Those
        # bytes are gone from the descriptors and this is the only place left
        # that has them, so without picking them up the salvaged output starts
        # at the moment of the timeout and drops everything before it -- which
        # on a stage that died early is all of it.
        #
        # `seed=False` skips it for a caller that says it will throw the text
        # away. This is a `b"".join` over everything the stage has said -- a
        # second full copy of the transcript -- and the callers that do not
        # want it are a signal handler, which builds its drain before its own
        # SIGTERM goes out, and `run`'s interrupt cleanup, which runs after a
        # handler has already signalled on the route that raises
        # `StageInterrupted`. A `MemoryError` there would also escape a
        # constructor that promises not to raise.
        carried_in = (
            (
                (proc.stdout, already[0], self._out, self._encoding),
                (proc.stderr, already[1], self._err, self._err_encoding),
            )
            if seed
            else ()
        )
        for stream, carried, sink, encoding in carried_in:
            recovered = _buffered_by_communicate(proc, stream)
            if recovered is None:
                # No `communicate` ran, or this CPython keeps its partial
                # reads somewhere else. The caller's exception is then the
                # only account of them there is.
                recovered = (
                    carried.encode(encoding, "replace") if isinstance(carried, str) else carried
                )
            if recovered:
                sink.append(recovered)
        self._selector: selectors.BaseSelector | None = None
        # Whether this host can watch pipes at all, which is a different
        # question from whether any are left to watch. Conflating them sent
        # the one case the seeding exists for -- `communicate`'s trailing
        # `wait()`, which only raises after both pipes hit EOF and were
        # closed -- down the fallback branch, where the seed is not used.
        self._can_watch = False
        self._open = 0
        # Per descriptor, not one shared count: with a single counter,
        # interruptions alternating between the two pipes close one of them
        # early, and a steady stream of data on one resets the count for the
        # other so the bound is never reached at all.
        self._interrupted: dict[int, int] = {}
        # Nothing here may raise. This runs while a timeout or an interrupt is
        # already being handled, and an exception would replace the reason the
        # caller is here with a reason about reading pipes. A drain that
        # cannot watch anything still keeps the bytes it was seeded with, and
        # `pump` still spends the grace -- which is what happened before this
        # class existed.
        try:
            selector = selectors.DefaultSelector()
        except OSError as exc:  # pragma: no cover - needs a descriptor to spare
            # `epoll`/`kqueue` each need a descriptor of their own, and the
            # host is out of them.
            logger.debug("no usable selector, so the stage goes unheard: %s", exc)
            return
        refused = 0
        for stream, sink in ((proc.stdout, self._out), (proc.stderr, self._err)):
            if stream is None or stream.closed:
                # Nothing to watch is not the same as being unable to watch.
                # A pipe already at EOF and closed is the ordinary state after
                # `communicate` gave up, and the seed is the account of it;
                # treating that as "this host cannot watch" sent it to the
                # fallback, which has no seed to return.
                continue
            try:
                selector.register(stream, selectors.EVENT_READ, sink)
            except (ValueError, OSError) as exc:
                # A refusal, which is the other thing entirely: `epoll_ctl`
                # out of room, or a descriptor this selector will not take.
                # Measured against the version that set the flag before this
                # loop: with both registrations refused the fallback was
                # skipped and a stage that had a traceback to give returned
                # two empty strings.
                logger.debug("cannot watch a pipe of pid %d: %s", proc.pid, exc)
                refused += 1
                continue
            self._open += 1
        # All or nothing -- for a drain whose text will be read. A drain that
        # watches one pipe and not the other reads the one, and is then
        # overridden by a fallback that replaces its result rather than
        # merging, so what it read is discarded. Measured with stdout
        # registered and stderr refused: `out == ''` for a stage that had
        # spoken on both. Giving up on both instead lets `communicate` read
        # both.
        #
        # That rule costs the grace, and for a drain whose text is thrown away
        # it buys nothing that the fallback does not still provide: the leak
        # warning comes from the fallback reading both streams, and a partial
        # drain reaches the fallback just the same. With nothing watched, nothing empties the pipes
        # while the stage shuts down, and a stage that writes more than a
        # buffer on its way out blocks and is SIGKILLed -- measured: 5.0 s,
        # exit -9, its handler never finished, where a partial watch let it
        # finish in 0.1 s. `seed=False` is exactly the two callers that
        # discard: the signal handler and `run`'s own interrupt cleanup, and
        # the first of those is the `kill <litetune>` path. So they keep
        # whatever did register, and the rule applies only where the output
        # is the point.
        self._can_watch = refused == 0
        if self._open and (self._can_watch or not seed):
            self._selector = selector
        else:
            # Kept truthful rather than load-bearing: with the selector gone
            # nothing reads, whatever this says, but `draining` should not
            # claim a pipe nobody is watching.
            self._open = 0
            selector.close()

    @property
    def encoding(self) -> str:
        """The encoding stdout was opened with."""
        return self._encoding

    @property
    def err_encoding(self) -> str:
        """The encoding stderr was opened with."""
        return self._err_encoding

    @property
    def draining(self) -> bool:
        """Whether a pipe this drain is watching has not reached its end.

        Only about the pipes it watches. A pipe it could not register, or one
        it stopped watching when `select` refused, contributes nothing here --
        not "held" and not "closed", because nothing was read from it. A
        drain in that state is not `watching`, and `_kill_and_drain` then asks
        the fallback instead, which reads both streams.

        A pipe can also be closed without the drain giving up watching, and
        then this reports it done while a writer may still hold it: when a
        read fails -- any `OSError` other than an interruption, or
        `_MAX_INTERRUPTED_READS` interruptions in a row. Both are treated as
        the end of that pipe because reading it again cannot succeed and
        leaving it registered spins the loop. Neither has been seen outside a
        test; PEP 475 has `os.read` retry EINTR itself unless a Python
        handler raised.
        """
        return self._open > 0

    @property
    def watching(self) -> bool:
        """Whether this drain's result can be trusted as the whole account.

        Not "is it reading": a discarding drain that registered one pipe of
        two reads that one while this is False. What False means is that some
        pipe went unwatched -- a registration refused, or `select` refusing
        on a host where it takes sockets only -- so a caller that wants the
        output, or wants to know whether a stray process still holds the
        pipes, has to ask the fallback, which reads both. (`close()` makes it
        False as well, on a drain that watched everything; nothing asks after
        that.)

        Not "is anything left to read" either: a drain whose pipes both
        reached EOF is still watching, and its seed is still the account of
        what the stage said. That distinction is the whole of the
        trailing-`wait()` case.

        Answered only after a read has been attempted, never before one.
        `SelectSelector.register` checks the event mask, the descriptor and
        whether it is registered already -- and not whether `select` on this
        host can do anything with it. Measured: it accepts a pipe and keeps
        the descriptor, so where `select` takes sockets only both pipes
        register happily and the refusal arrives on the first `select`.
        """
        return self._can_watch

    def pump(self, budget: float) -> None:
        """Read whatever is ready, spending exactly `budget` seconds.

        Shaped to drop into a wait loop in place of its `time.sleep`: it
        consumes the whole budget, so the cadence of the loop it replaces
        does not change with how talkative the stage is.

        "Consumes" and not "sleeps through": with a child writing steadily it
        reads for the whole budget without yielding, which is the point --
        the alternative is letting the pipe refill and blocking the child
        again. It sleeps only when there is nothing to read.
        """
        self._read_for(budget, until_eof=False)

    def finish(self, budget: float) -> None:
        """Read to the end of both pipes, or until `budget` runs out.

        Returns as soon as the pipes close, which `pump` deliberately does
        not: measured, spending the whole ten seconds here added ten seconds
        to every timeout the moment the drain started working.
        """
        self._read_for(budget, until_eof=True)

    def _read_for(self, budget: float, until_eof: bool) -> None:
        deadline = time.monotonic() + budget
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if self._selector is None or not self._open:
                if until_eof:
                    return
                time.sleep(remaining)
                return
            try:
                ready = self._selector.select(remaining)
            except OSError as exc:
                # Nothing may escape this. It runs between the SIGTERM and
                # the SIGKILL, and an exception here leaves the group
                # unsignalled, the child unreaped, and the caller holding an
                # errno where its own timeout should be.
                #
                # This is the Windows shape and the reason `watching` cannot
                # be answered before a read: `select` there takes sockets
                # only, so both pipes register and the first `select` refuses
                # them. Giving up on watching leaves the caller free to fall
                # back to `communicate`, which does work there.
                logger.debug("cannot watch the stage's pipes: %s", exc)
                self._unwatch()
                continue
            for key, _ in ready:
                self._read(key)

    def _unwatch(self) -> None:
        """Give up on watching, without touching what has already been read."""
        if self._selector is not None:
            self._selector.close()
            self._selector = None
        self._can_watch = False
        self._open = 0

    def _read(self, key: selectors.SelectorKey) -> None:
        try:
            chunk = os.read(key.fd, _READ_CHUNK)
        except InterruptedError:
            # A signal arrived mid-read. PEP 475 has `os.read` retry this
            # itself unless a Python handler raised, so it is close to
            # unreachable -- but the cost of getting it wrong is not
            # proportionate: the branch below closes the pipe, so one EINTR
            # would drop everything the stage says from then on. Verified by
            # planting one: the read end closed and the next write to the
            # pipe raised `BrokenPipeError`.
            self._interrupted[key.fd] = self._interrupted.get(key.fd, 0) + 1
            if self._interrupted[key.fd] > _MAX_INTERRUPTED_READS:
                logger.debug("giving up on a pipe that answers only EINTR")
                self._close(cast("IO[Any]", key.fileobj))
            return
        except OSError as exc:
            # Treated as end of stream. The descriptor is unreadable, so no
            # amount of further selecting will produce anything, and leaving
            # it registered would spin this loop for the rest of the budget.
            logger.debug("cannot read a pipe of the stage: %s", exc)
            chunk = b""
        self._interrupted.pop(key.fd, None)
        if chunk:
            key.data.append(chunk)
            return
        # Narrowed here because here is where it is known: `SelectorKey`
        # types this as `int | HasFileno`, and the register loop above is
        # what establishes that only the two pipe objects are ever in it.
        self._close(cast("IO[Any]", key.fileobj))

    def _close(self, stream: IO[Any]) -> None:
        # `unregister` is not guarded, and that is the invariant rather than
        # an oversight: it is only ever reached with a key `select` has just
        # handed back, so the registration exists. `_fileobj_lookup` falls
        # back to an identity scan for a stream whose `fileno()` now raises,
        # and the kqueue and epoll implementations swallow `OSError` for a
        # stale descriptor, so only `KeyError` could escape and only for a
        # key that was never registered.
        if self._selector is not None:
            self._selector.unregister(stream)
        self._open -= 1
        with contextlib.suppress(OSError):
            stream.close()

    def close(self) -> None:
        self._unwatch()

    def text(self) -> tuple[str, str]:
        r"""What was read, decoded and newline-translated like `communicate`.

        The translation matters because both paths describe the same child:
        `Popen._translate_newlines` turns `\r\n` and a lone `\r` into `\n`,
        so without it the same stage's output changed shape depending on
        whether it finished or was killed -- a `\r`-heavy progress bar
        rendering as overwrites inside an error report rather than as lines.
        """
        return (
            _translate_newlines(b"".join(self._out), self._encoding),
            _translate_newlines(b"".join(self._err), self._err_encoding),
        )


def _buffered_by_communicate(proc: subprocess.Popen, stream: IO[Any] | None) -> bytes | None:
    """What `communicate` read off `stream` before it gave up, or `None`.

    `Popen.communicate` accumulates into `_fileobj2output` and only assembles
    the result at the end, so a timeout raised from its trailing `wait()`
    carries no output at all while every byte sits in that dict -- and a
    timeout raised from the pipe read carries exactly what is in there. One
    source covers both, which is why this is preferred over the exception.

    It is a private attribute, so this asks for it rather than assuming it:
    a CPython that renames or drops it leaves the caller on the exception,
    which is where this module was before.

    Windows keeps its reads elsewhere; see `_read_on_a_thread`.
    """
    buffered = getattr(proc, "_fileobj2output", None)
    if stream is None:
        return None
    if not isinstance(buffered, dict):
        return _read_on_a_thread(proc, stream)
    chunks = buffered.get(stream)
    if chunks is None:
        return None
    try:
        return b"".join(chunks)
    except TypeError:
        # Text-mode chunks on some other implementation. Not ours to join.
        return None


def _read_on_a_thread(proc: subprocess.Popen, stream: IO[Any]) -> bytes | None:
    """What Windows' `communicate` read off `stream`, once that stream ended.

    On Windows `Popen._communicate` reads each pipe on a thread of its own into
    `_stdout_buff` or `_stderr_buff`, with one `fh.read()` that returns only at
    the end of the stream (`_readerthread`, `Lib/subprocess.py`). Those lists
    are empty until then and hold the whole text after -- and `_communicate`
    closes the stream once both readers are done, even when its trailing
    `wait()` then times out. A stage that closes its pipes and then hangs
    leaves all it said there and nothing on the descriptors, and a drain would
    otherwise hand back two empty strings.

    The text was decoded with the pipe's own encoding and error handler, so it
    is encoded back the same way to sit where bytes off the descriptor would.
    Private attributes, asked for rather than assumed, as `_fileobj2output` is.
    """
    name = (
        "_stdout_buff"
        if stream is proc.stdout
        else "_stderr_buff"
        if stream is proc.stderr
        else None
    )
    chunks = getattr(proc, name, None) if name is not None else None
    if not isinstance(chunks, list) or not chunks:
        return None
    try:
        text = "".join(chunks)
    except TypeError:
        # Bytes on some other implementation. Not ours to join.
        return None
    return text.encode(_encoding_of(stream), "surrogateescape")


def _encoding_of(stream: object) -> str:
    """The encoding a pipe was opened with, or UTF-8 if it will not say.

    Asked once, while the stream is certainly open: a closed `TextIOWrapper`
    still answers, but a stream this module replaced with `None` does not.
    """
    return getattr(stream, "encoding", None) or "utf-8"


def _reap(proc: subprocess.Popen) -> None:
    """Collect the exit status, so a killed stage does not stay a zombie.

    Bounded, and only ever called after `_kill_tree` has returned -- which is
    not the same as after a SIGKILL, since that returns early both when the
    child had already gone and when the group stopped being ours to signal.
    Either way nothing else is going to collect it: `communicate` used to do
    this as a side effect, and dropping it in favour of reading the pipes
    directly would otherwise leave one zombie per timed-out stage for the life
    of the run.
    """
    try:
        proc.wait(timeout=_REAP_AFTER_KILL_S)
    except subprocess.TimeoutExpired:
        logger.debug("%s did not become reapable after being killed", _describe(proc))


def _kill_and_drain(
    proc: subprocess.Popen,
    pgid: int | _StageJob | _BreakOnly | None = None,
    already: tuple[str | bytes | None, str | bytes | None] = (None, None),
    *,
    seed: bool = True,
) -> tuple[str, str]:
    """Kill the group and collect what it wrote -- reading throughout.

    The drain runs *during* the grace as well as after the kill, which is the
    difference between a grace a talkative stage can use and one it spends
    blocked on a full pipe. `_PipeDrain` says why that could not be
    `communicate`.

    `already` is what the caller's own read took off the pipes before it gave
    up; it is carried rather than re-read, because those bytes are gone from
    the descriptors. `_PipeDrain` prefers the `Popen`'s own buffer to it and
    says why.

    Both phases are bounded, because the kill is not guaranteed to have
    reached everything: a grandchild that called `setsid()` is outside the
    group and can hold the inherited stdout open. Giving up on the output is
    the right trade, since the caller is already on its way to reporting a
    timeout or re-raising; hanging instead would reinstate the unbounded wait.
    """
    drain = _PipeDrain(proc, already, seed=seed)
    try:
        reached = _kill_tree(proc, pgid=pgid, pump=drain.pump)
        # `finish` before the decision, not after it. `_kill_tree` returns
        # without pumping on several paths -- an already-exited leader is the
        # one that matters, because a grandchild holding the pipes is exactly
        # what this function is for -- so on those the first read of the whole
        # run happens here, and asking `watching` any earlier asks it before
        # anything has tried.
        #
        # But only for a drain that is still watching. A drain that was
        # partial from its constructor already knows it will hand over to the
        # fallback, and letting it `finish` first made it wait the budget
        # twice when something held its pipe -- measured, 21.4 s where the
        # other shapes took 11.3 s -- for bytes the fallback's own read then
        # replaced. The shape the reorder above exists for still gets here:
        # where `select` takes sockets only, both pipes register, `watching`
        # stays true until the first `select`, and that happens in here.
        if drain.watching:
            drain.finish(_DRAIN_AFTER_KILL_S)
        if drain.watching:
            out, err, still_held = (*drain.text(), drain.draining)
        else:
            # Nothing on this host can be watched: `select` on Windows takes
            # sockets and not pipes, and a POSIX host can run out of the
            # descriptor `epoll` needs. Fall back to the read this replaced.
            # It is safe *here* and was not before, because `communicate`
            # reaps and a reap ahead of the kill frees the group id the kill
            # is aimed at. `_kill_tree` has returned by this line, which is
            # not always the same as "the SIGKILL was sent" -- it returns
            # early when the child had already gone, or when the group
            # stopped being ours -- but on exactly those paths there is no
            # further signal for a reap to spoil.
            #
            # Taken by discarding callers as well, and that is deliberate. An
            # earlier revision skipped it for them, on the argument that the
            # read costs up to `_DRAIN_AFTER_KILL_S` for text nobody reads.
            # The read is not where that time goes. `communicate(timeout=...)`
            # returns once both pipes reach EOF and the child is reapable, and
            # after a SIGKILL those normally come together, so it spends the
            # whole budget in two cases. One is something still holding a pipe
            # -- exactly the case the warning below exists for, and a drain
            # that watched every pipe spends one budget in `finish` then too.
            # The other is a child that does not become reapable: nothing could
            # be signalled and it kept running, or the killed leader is in the
            # uninterruptible sleep `_REAP_AFTER_KILL_S` names. The skip did
            # save that budget without silencing anything, on a stop that had
            # already failed. At most one budget either way: a drain that goes
            # to the fallback does not spend one in `finish` as well.
            #
            # What the skip bought in the first case was silence. On a Windows
            # stage with no job -- a host that refuses one, see
            # `_windows_stage` -- and a `select` that refuses pipes, an
            # interrupt that finds the child alive and its pipes still held
            # reaches only the child, and "only the child was signalled" --
            # true, and the only clue that its descendants are loose -- stopped
            # being printed.
            #
            # One cost comes back with it: `communicate` assembles the whole
            # transcript, so a discarding caller on this path makes the copy
            # `seed=False` spares it in the constructor. That is a host that
            # could not watch its pipes, being interrupted.
            out, err, still_held = _drain_by_communicate(proc, drain)
        if still_held:
            # Said out loud, because a leaked process is otherwise diagnosed
            # hours later as somebody else's out-of-memory kill. The sentence
            # says only what `reached` supports: blaming a stray grandchild
            # when in fact nothing could be signalled would send the reader
            # hunting for the wrong process.
            logger.warning(
                "output pipes for %s are still open: %s",
                _describe(proc),
                {
                    # Not "a descendant left the group": `killpg` returning 0
                    # says the signal was accepted, not that anything died. A
                    # member wedged in an uninterruptible ioctl is unkillable
                    # and still holds the pipe, so naming one cause would send
                    # the reader hunting for the wrong process.
                    Reach.GROUP: (
                        "the group was signalled, so either something outside it is holding "
                        "them or something in it has not died"
                    ),
                    Reach.CHILD_ONLY: (
                        "only the child was signalled, which does not cover what it spawned"
                    ),
                    Reach.NOTHING: (
                        "nothing could be signalled at all, so the child itself may be "
                        "holding them"
                    ),
                    Reach.ALREADY_GONE: (
                        "the child had already exited, so something it spawned holds them"
                    ),
                }[reached],
            )
        # Whatever was read, however far it got. The stage's stderr is the
        # single most useful artifact in a timeout report, so it is worth
        # carrying the partial one rather than returning two empty strings.
        return out, err
    finally:
        # The selector goes back first. `_reap` waits, and a wait is
        # interruptible: with the two the other way round, a signal arriving
        # during the reap skipped the close entirely and leaked a kqueue or
        # epoll descriptor per interrupted stage. Before the reap moved in
        # here, `drain.close()` was the whole `finally` and could not be
        # skipped -- which is the property to keep.
        try:
            drain.close()
        finally:
            # In a `finally` of its own because the kill above can be
            # interrupted, and a child that was killed and never collected
            # is a zombie for the life of the run. Bounded, so an interrupt
            # is not answered by hanging.
            _reap(proc)


def _pipes_open(proc: subprocess.Popen) -> bool:
    """Whether either read end is still open on our side.

    Used only where a read has just timed out, which is what makes it
    evidence: `communicate` closes each stream as it reaches EOF, so a
    timeout with one still open means the end never came and something is
    still holding the write end. On its own the answer would be weaker than
    that -- an unclosed wrapper says only that nobody closed it.

    This is the fallback's counterpart to `_PipeDrain.draining`, which
    answers the same question on the watched path from what the drain saw.
    They answer over different sets: this asks both streams, while
    `draining` speaks only for the pipes the drain watched. `_kill_and_drain`
    uses `draining` only when the drain watched every pipe, which is when the
    two sets are the same.
    """
    return any(stream is not None and not stream.closed for stream in (proc.stdout, proc.stderr))


def _drain_by_communicate(proc: subprocess.Popen, drain: _PipeDrain) -> tuple[str, str, bool]:
    """Read the pipes the old way, for a host where they cannot be watched.

    Kept because the alternative on such a host is not "a slower drain" but
    "no output at all": a stage would time out and say nothing about why.
    What `communicate` returns already includes everything *it* read earlier,
    so it replaces the drain's seed rather than being added to it. It does
    not include what the drain itself took off a pipe with `os.read` -- a
    discarding drain that watched one pipe during the grace -- and that is
    dropped here; it is dropped only on a path whose caller throws the text
    away.

    Returns the third value the caller needs from the drain it is standing in
    for: whether the pipes are still held by something.
    """
    try:
        out, err = proc.communicate(timeout=_DRAIN_AFTER_KILL_S)
    except subprocess.TimeoutExpired as expired:
        out, err = expired.output, expired.stderr
        still_held = _pipes_open(proc)
    except (OSError, ValueError) as exc:
        # No warning from here. The read failed, so nothing was established
        # about who holds what -- our own wrappers being unclosed says only
        # that we did not close them, not that a writer is alive. A warning
        # that fires when nothing is known is the warning that gets ignored
        # when something is.
        logger.debug("could not read the pipes of %s: %s", _describe(proc), exc)
        return (*drain.text(), False)
    else:
        still_held = False
    if out is None and err is None:
        # The trailing `wait()` raised, so this call assembled nothing -- but
        # it did read, and into the same `_fileobj2output` the drain was
        # seeded from. The seed was taken in the drain's constructor, before
        # this read ran, so returning it dropped whatever the read found:
        # measured, `part1` returned while the buffer held `part1` and
        # `part2`. Asking the buffer again is what picks that up; the seed is
        # the account only where there is no buffer to ask.
        out = _buffered_by_communicate(proc, proc.stdout)
        err = _buffered_by_communicate(proc, proc.stderr)
        if out is None and err is None:
            return (*drain.text(), still_held)
    # In the encoding each pipe was opened with, not the default: a stage on a
    # non-UTF-8 host would otherwise have its salvaged stderr come back as
    # mojibake, which is the one artifact this exists to preserve. And
    # newline-translated, for the same reason `_PipeDrain.text` is: on the
    # `TimeoutExpired` exit these are raw, untranslated bytes straight off
    # the pipe. `_translate_newlines` passes an already-translated `str`
    # through unchanged, so the successful exit is unaffected.
    #
    # Not a Windows claim, though this is the path that exists for Windows:
    # `communicate` there reads on threads and its `TimeoutExpired` carries
    # no output at all, so the bytes-on-timeout shape is a POSIX one -- a
    # host that lost its selector, not a host that never had one.
    return (
        _translate_newlines(out, drain.encoding),
        _translate_newlines(err, drain.err_encoding),
        still_held,
    )


def _clamp_negative_wait(proc: Any) -> None:
    """Give one `Popen`'s `_wait` gh-90872's fix, where Python lacks it.

    `communicate` meets a `KeyboardInterrupt` by waiting a moment more for the
    child, `min(_sigint_wait_secs, _remaining_time(endtime))` seconds
    (bpo-25942, `Popen.communicate` in `Lib/subprocess.py`). An interrupt that
    surfaces after the deadline of `_communicate_in_slices`'s short wait makes
    that negative, and before gh-90872 Windows' `_wait` passes
    `int(timeout * 1000)` to `WaitForSingleObject` unclamped, which takes it as
    an unsigned number of milliseconds -- weeks -- so the interrupt reaches the
    wait only when the stage ends. Fixed in 3.11.9 and 3.12.3; 3.10 never got it.
    On 3.10.11 an interrupt sent a second into a 60-second stage reached the
    wait after 58.8 to 59.0 s in 30 of 60 runs, and on 3.12.10 within 0.07 s in
    all 20. A wait of zero or less becomes a poll, as it is with the fix; on a
    Python that has it, this changes nothing.

    On the instance, so that `_spawn` still calls `subprocess.Popen` itself.
    """
    # The class's function and a weak reference, not the bound method: that
    # would make `proc -> clamped -> proc` a cycle, and on Windows the process
    # handle is closed when the `Popen` is finalised, which a cycle puts off
    # until the cyclic collector runs.
    wait = getattr(type(proc), "_wait", None)
    if wait is None:
        return
    owner = weakref.ref(proc)

    def clamped(timeout: float | None) -> Any:
        return wait(owner(), 0 if timeout is not None and timeout <= 0 else timeout)

    proc._wait = clamped


def _spawn(
    argv: Sequence[str], env: Mapping[str, str] | None, creationflags: int = 0
) -> subprocess.Popen:
    """Start a stage subprocess: the one `Popen` call, and why each argument is so.

    `_run_guarded` says what the encoding, the error handler and `env` are
    for; this is where they are passed.
    """
    proc = subprocess.Popen(
        list(argv),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        # The timeout message names a prompt as a cause; this is what stops
        # one from being waited on at all.
        stdin=subprocess.DEVNULL,
        env=_child_env(env),
        # POSIX only; accepted and ignored on Windows, where `_windows_stage`
        # stands in for it. Not overridable: a caller reaching past it with
        # `process_group=` would put the child in *our* group, and
        # `_kill_tree` would then aim SIGKILL at the session that is running
        # litetune. There was a `**kwargs` passthrough here with no user in
        # the package; it is gone.
        start_new_session=True,
        # Windows only: `Popen.__init__` raises `ValueError` for any non-zero
        # value on POSIX (`Lib/subprocess.py`), and 0 is its default.
        creationflags=creationflags,
    )
    if sys.platform == "win32":
        _clamp_negative_wait(proc)
    return proc


def _run_guarded(
    argv: Sequence[str],
    timeout: float | None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess so that whatever ends litetune ends it too.

    Shared by `StageEnv.run` and `StageEnv.provision`, which have the same
    problem and used to have two different answers. `run` grew a session, a
    termination guard and a group kill; `provision` stayed on `subprocess.run`,
    whose only cleanup is `Popen.kill` on its direct child and only on paths
    that raise. A SIGTERM to litetune raises nothing, so a half-hour
    `pip install torch` and every compiler it had spawned carried on against a
    directory nobody was going to keep.

    The session is what makes the group killable, and the group is what makes
    the kill worth anything: killing only the direct child means a six-hour
    `tune` timeout records an honest "not checked", the run continues, and an
    abandoned torch process keeps its memory -- the next stage is then
    SIGKILLed and `exits` reads that as the OOM killer, blaming the machine
    for litetune's own orphan.

    Returns the completed process rather than raising on non-zero: callers
    decide whether a non-zero exit is a failed check or an unperformed one,
    and that distinction is the whole point of litetune.checks.

    `encoding="utf-8"` rather than the locale's: `text=True` alone decodes with
    `locale.getpreferredencoding(False)`, which on Windows is the machine's ANSI
    code page. A stage's stdout is where a generation comes back from the
    runtime (`evaluate.LiteRtLmBackend`), so on a cp1252 host every character
    outside that page is mangled on the way in and the row scores wrong -- a
    conversion cost that measures the console. The child is put in UTF-8 mode
    by `_child_env` for the same reason, and the two have to agree: one without
    the other still loses the text.

    `errors="surrogateescape"` on the decode: `text=True` decodes stdout/stderr
    eagerly, and a stray non-UTF-8 byte -- a CUDA or driver banner ahead of a
    probe's own JSON line, in the same class of weird environment the
    last-non-empty-line rule in `resolve_device` exists to survive -- raised
    `UnicodeDecodeError` there uncaught, which is a `ValueError`, not the
    `OSError` every caller was written to expect. That escaped
    `resolve_device` and both of its callers and ended a `tune` or `verify`
    run with a traceback instead of an unanswered probe.

    `surrogateescape` and not `replace`, which is what it used to be: both
    keep the decode from raising, but `replace` writes U+FFFD, and U+FFFD is
    an ordinary character a model may generate. Erasing the difference means a
    generation that arrived broken cannot be told from one that says so -- and
    `evaluate` must tell them apart, because one is a harness failure and the
    other is an answer. A surrogate in U+DC80-U+DCFF is a byte that was not
    UTF-8 and nothing else.

    `env` is *overrides*, not a whole environment: the base is the host's
    minus `_HOST_OVERRIDES`, so a caller cannot accidentally hand the pins
    back through `PYTHONPATH`, and `PIP_TARGET` cannot redirect an install out
    of the venv it is supposed to fill.

    On Windows the session's part is played by a job object: see
    `_run_guarded_in_a_job`, which this hands a Windows stage to.
    """
    jobs = _windows_job_api()
    if jobs is not None:
        return _run_guarded_in_a_job(argv, timeout, env, jobs)
    proc = _spawn(argv, env)
    # The guard wraps the cleanup as well as the wait, and that is the whole
    # point of where it sits. With the `try` outside it, the context manager
    # restored the default dispositions *before* either handler ran -- and
    # `_kill_and_drain` is a grace, a drain and a reap, so for up to twenty
    # seconds of every timeout and every interrupt litetune was unprotected.
    # Reproduced: a third signal arriving in that window killed litetune
    # mid-kill and the stage outlived its parent, which is precisely what the
    # guard exists to prevent.
    #
    # The group is read here, once, while the child is certainly alive. By the
    # time a kill runs the leader may be a zombie, and macOS will not report
    # the group of one -- which made the group unreachable in exactly the case
    # the sweep exists for. Recovering it from `proc.pid` later was the other
    # way, and it is unsafe: a host using `SA_NOCLDWAIT` has the kernel reap
    # without `Popen` or `getsignal` ever knowing, and the number is then free
    # for somebody else.
    pgid = _group_of(proc)
    with _kill_child_if_we_are_told_to_exit(proc, pgid):
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as expired:
            # Kill first, then drain: reading first would wait on a pipe the
            # group is still holding open. What `communicate` already read is
            # handed over rather than re-read -- those bytes are off the
            # descriptors now, and `_PipeDrain` says where they are found.
            out, err = _kill_and_drain(proc, pgid, (expired.output, expired.stderr))
            # `communicate(timeout=None)` does not raise this, so `timeout` is not None here;
            # the fallback only keeps the type whole.
            waited = timeout if timeout is not None else expired.timeout
            raise subprocess.TimeoutExpired(argv, waited, output=out, stderr=err) from None
        except BaseException:
            # Ctrl-C reaches the group through the terminal only while the
            # child shares it, and `start_new_session=True` is what stopped it
            # doing so. This is that signal's replacement, and it covers every
            # other way out of the `try` as well.
            #
            # `seed=False` for the same reason the handler uses it: this
            # result is discarded -- the exception is on its way out and no
            # caller reads a stage's output on this path -- and seeding means
            # a `b"".join` over the whole transcript, which is the one thing
            # in the drain's constructor that can raise.
            _kill_and_drain(proc, pgid, seed=False)
            raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def _translate_newlines(chunk: str | bytes | None, encoding: str) -> str:
    """Decode, and end lines the way a completed `communicate` would.

    Spelled out rather than borrowed: `Popen._translate_newlines` is private,
    and reaching into it would tie this to a name CPython owes nobody. It is
    two statements there and two operations here, and the pair is checked
    against it by test rather than by assertion.
    """
    return _as_text(chunk, encoding).replace("\r\n", "\n").replace("\r", "\n")


def _as_text(chunk: str | bytes | None, encoding: str = "utf-8") -> str:
    """`TimeoutExpired` carries bytes from a text-mode pipe on some paths.

    `_check_timeout` attaches the raw chunks without decoding even when the
    pipe was opened in text mode, so the decode has to happen here -- in the
    encoding the pipe was actually opened with, or the salvaged stderr this
    exists to preserve comes back as mojibake on a non-UTF-8 host.
    """
    if chunk is None:
        return ""
    return chunk if isinstance(chunk, str) else chunk.decode(encoding, "surrogateescape")


def _describe(proc: subprocess.Popen) -> str:
    """The first word of a subprocess's command line, for a log message.

    Redacted: a command line given as one string is returned whole, and one
    could name an index with its credentials in it.
    """
    args = proc.args
    if isinstance(args, str | bytes | os.PathLike):
        return redact_text(os.fsdecode(args))
    return redact_text(os.fsdecode(next(iter(args), "the stage subprocess")))


def _child_env(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment a stage subprocess runs in: the host's, minus the reach.

    Callers that need their own variables pass them in `overrides`; they are
    applied after the sanitation, so a caller can still set `PYTHONPATH`
    deliberately -- `export`'s repack does not, but the shape leaves the door
    open for one that must, rather than making every caller rebuild this.
    """
    # Only what is actually being taken away: a caller that passes one of these
    # as an override gets it, so naming it as dropped would state the opposite
    # of what happens.
    dropped = [k for k in _HOST_OVERRIDES if k in os.environ and k not in (overrides or {})]
    # Said out loud rather than done quietly -- but once. `run` is called per
    # prompt during evaluation, and Colab sets `PYTHONPATH` by default, so a
    # per-call warning is several hundred identical lines through the middle of
    # a progress report on the platform this tool names as supported.
    unreported = [k for k in dropped if k not in _REPORTED_DROPS]
    if unreported:
        _REPORTED_DROPS.update(unreported)
        logger.warning(
            "not passing %s to the stage subprocess: it would outrank the "
            "environment's own pins, which every measurement is recorded against",
            ", ".join(unreported),
        )
    env = {k: v for k, v in os.environ.items() if k not in _HOST_OVERRIDES}
    # The other half of `_run_guarded`'s `encoding="utf-8"`. A Python child
    # writing to a pipe encodes with the locale's encoding -- the ANSI code
    # page on Windows -- and litert-lm's CLI prints a generation through it. A
    # character the page cannot hold raises inside that CLI, whose own handler
    # prints "An error occurred" and returns zero, so litetune scores the
    # apology as the model's answer. UTF-8 mode also settles the encoding of
    # every file the generated stage scripts read and write, which is the same
    # question one layer down. Applied before `overrides`, so a caller who
    # means to choose something else still can.
    # `k not in overrides` for the same reason the drop above has it: a caller
    # who chose this key gets it, and saying it was not passed would state the
    # opposite of what happens.
    replaced = [
        k
        for k, v in _CHILD_TEXT
        if k in os.environ and k not in (overrides or {}) and os.environ[k] != v
        if k not in _REPORTED_DROPS
    ]
    if replaced:
        _REPORTED_DROPS.update(replaced)
        logger.warning(
            "not passing %s to the stage subprocess: the text a stage hands back is a "
            "measurement, and its encoding is litetune's to fix rather than the machine's",
            ", ".join(sorted(replaced)),
        )
    env.update(_CHILD_TEXT)
    asked = os.environ.get(_HUB_KERNELS)
    if (
        asked is not None
        and asked.upper() in ("1", "Y", "ON", "YES", "TRUE")
        and _HUB_KERNELS not in (overrides or {})
        and _HUB_KERNELS not in _REPORTED_DROPS
    ):
        _REPORTED_DROPS.add(_HUB_KERNELS)
        logger.warning(
            "not passing %s=%s to the stage subprocess: the layers it lets transformers "
            "download are outside the environment's pins",
            _HUB_KERNELS,
            asked,
        )
    env[_HUB_KERNELS] = "NO"
    # An override wins, as every override does -- but the parent's pipe is
    # opened UTF-8 whatever the child is told, so a caller choosing another
    # encoding splits the two sides, and what comes back is mojibake in a
    # scored generation. Nothing in this package does it; a caller that starts
    # hears about it rather than finding out from the numbers.
    # Only a different *codec* splits the two sides. `PYTHONIOENCODING` wins
    # over UTF-8 mode, so an override of `PYTHONUTF8` alone leaves the child's
    # stdout UTF-8 and is nobody's business here; an error handler is a choice
    # about what the child does with text it cannot encode, not about the bytes
    # the parent will read.
    chosen = (overrides or {}).get("PYTHONIOENCODING")
    if chosen is not None and codecs.lookup(chosen.split(":", 1)[0]) != codecs.lookup("utf-8"):
        logger.warning(
            "PYTHONIOENCODING=%s was overridden for this stage: the pipe litetune reads is "
            "decoded as UTF-8 whatever the child writes, so a different encoding on one side "
            "is mojibake in whatever the stage hands back",
            chosen,
        )
    if overrides:
        env.update(overrides)
    return env


# The stage environments are built from the *host* interpreter, so its version
# and its platform are theirs -- and a pin that publishes no wheel for either
# leaves pip to fall back to a source build, which fails after minutes of
# compiler output that never names the version, or to find nothing at all.
#
# One shared ceiling was tried and was wrong: it refused `train` on 3.13 for a
# `numpy==2.0.2` limit that `train` does not have, in a project whose README
# said `tune` works there. A ceiling per environment was the next step, and
# `train`'s 3.13 was then a Linux fact: `torch==2.5.1`, its pin at the time, has a cp313
# wheel for manylinux x86_64 alone. So the limits are not recorded here at all.
# They are read off what each pin that applies publishes, for this platform, in
# `wheels`.
STAGE_PYTHON_MIN = (3, 12)


def _try_lock(handle) -> bool | None:
    """One non-blocking attempt. True taken, False held elsewhere, None no locking here.

    Imported here rather than at module scope: `fcntl` does not exist on
    Windows, and an unconditional import made `import litetune.envs` -- and so
    the whole CLI -- fail there.

    A platform check first rather than a try/except, so the type checker
    narrows: under `--platform win32` it would otherwise report `fcntl` has no
    `flock`, and on a POSIX host that `msvcrt` has no `locking`.
    """
    if sys.platform == "win32":
        try:
            import msvcrt
        except ImportError:
            return None
        return _msvcrt_attempt(handle, msvcrt.locking, msvcrt.LK_NBLCK)
    try:
        import fcntl
    except ImportError:
        return None
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    except OSError:
        # Advisory locking is unavailable on some network filesystems.
        return None


def _msvcrt_attempt(handle, locking: Callable[[int, int, int], None], mode: int) -> bool | None:
    """One `msvcrt.locking` attempt on the first byte, read the way its C runtime says.

    `_locking` sets `errno` to `EACCES` for "Locking violation (file already
    locked or unlocked)", and to `EBADF` or `EINVAL` for a descriptor or an
    argument it cannot use (Microsoft's `_locking` reference,
    learn.microsoft.com/en-us/cpp/c-runtime-library/reference/locking);
    `msvcrt.locking` raises `OSError` from that `errno`. Only the first means a
    holder exists. Reading every `OSError` as one made a lock `_locking` could
    not take at all wait the whole provisioning budget for another process,
    then blame that process -- which did not exist. The rest now say "no
    locking", as `flock` refusing does on a network filesystem: the run goes
    ahead unserialised, and `_provision_lock` says so. Which `errno` a given
    network share answers with is not established here; one that answers
    `EACCES` still reads as held.
    """
    try:
        locking(handle.fileno(), mode, 1)
    except OSError as exc:
        if exc.errno == errno.EACCES:
            return False
        logger.debug("cannot lock %s: %s", getattr(handle, "name", handle), exc)
        return None
    return True


# A URL inside free text: a pip message, an error naming a setting. Its scheme is bounded: an
# unbounded one made a long run of letters with no `://` after it quadratic (27 s for 200,000).
_URL_IN_TEXT = re.compile(r"[A-Za-z][A-Za-z0-9+.-]{0,31}://[^\s'\"<>]+")


def redact_url(url: str, *, keep_fragment: bool = False) -> str:
    """`url` as it may be shown: its user information and query replaced.

    A URL pip prints, or one in a requirement, can carry credentials as user
    information -- `https://user:token@host/simple`, or a token alone in the
    user's place -- and some carry a token in the query. The fragment goes too
    unless `keep_fragment`: in a requirement or a `pip freeze` line it is the
    archive's `#sha256=` or `#subdirectory=`, which is provenance, not a
    credential. A path, with no network location, is shown as it is.
    """
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        # Not even splittable: show nothing past the scheme.
        return f"{url.partition(':')[0]}://***"
    if not parts.netloc:
        return url
    netloc = parts.netloc
    if "@" in netloc:
        netloc = "***@" + netloc.rpartition("@")[2]
    query = "***" if parts.query else ""
    if not parts.fragment:
        fragment = ""
    elif keep_fragment:
        fragment = "&".join(
            item if _PROVENANCE_FRAGMENT.fullmatch(item) else "***"
            for item in parts.fragment.split("&")
        )
    else:
        fragment = "***"
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


# The fragment keys pip reads from a link, kept because they are provenance:
# a hash (`Link.hashes`, `_HASHES_RE` in pip/_internal/models/link.py, pip
# 26.2.1), `subdirectory` and `egg` (`Link.subdirectory_fragment`,
# `Link._egg_fragment`). A hash value is hex and a name or a path is not a
# credential; any other key, or a hash key with a value that is not hex, is
# shown as `***`, because a fragment is free text and can carry a token.
_PROVENANCE_FRAGMENT = re.compile(
    r"(?:(?:sha1|sha224|sha256|sha384|sha512|md5)=[0-9a-fA-F]+|subdirectory=[^&]*|egg=[^&]*)"
)


def redact_text(text: str, *, keep_fragment: bool = False) -> str:
    """`text` with every URL in it `redact_url`-ed."""
    return _URL_IN_TEXT.sub(lambda m: redact_url(m.group(0), keep_fragment=keep_fragment), text)


def shown_requirements(requirements: Iterable[str]) -> list[str]:
    """Requirements as a report or a message shows them.

    The one serializer for every place a requirement is read rather than used:
    a direct URL loses its user information and query and keeps its fragment.
    What is installed, and what an identity hashes, is the string as given.
    """
    return [redact_text(r, keep_fragment=True) for r in requirements]


# The one way to provision past PyPI's file lists: someone installing from
# another index or a wheelhouse that carries a wheel PyPI does not says so.
# Nothing here infers it from pip's settings any more: that inference read
# `PIP_INDEX_URL` and `pip config list`, and every way it could be wrong --
# no pip in litetune's own interpreter, which a uv install has; `PIP_VERBOSE`
# or `PIP_QUIET` changing what `pip config list` prints; a relative path; PyPI
# spelled `pypi.org:443` -- either switched the check off in silence or
# refused a working index.
ALLOW_MISSING_WHEELS = "LITETUNE_ALLOW_MISSING_WHEELS"


def _missing_wheels_allowed() -> bool:
    return os.environ.get(ALLOW_MISSING_WHEELS) == "1"


_OPT_OUT = (
    "That is by PyPI's file lists. Installing from another index or a wheelhouse that has the "
    f"wheel, set {ALLOW_MISSING_WHEELS}=1: this becomes a note, and pip is asked"
)


@dataclass(frozen=True)
class _HostVerdict:
    """Whether this machine can build an environment, and whether that is enforced."""

    # The rest of a sentence about the environment, or None when nothing stops it.
    reason: str | None = None
    # Whether `reason` comes from PyPI's file lists, which the opt-out turns into
    # a note, rather than from the Python floor, which it does not.
    from_wheels: bool = False

    @property
    def refused(self) -> bool:
        return self.reason is not None and not (self.from_wheels and _missing_wheels_allowed())


def _host_verdict(env: StageEnv) -> _HostVerdict:
    """The hosts the environment is for, the Python floor, then PyPI's file lists."""
    host = wheels.current_host()
    if env.only_on is not None and not env.only_on[0](host):
        return _HostVerdict(
            f"is built on {env.only_on[1]} only; this is {_platform_named(host.platform)}"
        )
    floor = env.lowest_python
    if host.python < floor:
        return _HostVerdict(
            f"needs at least python{floor[0]}.{floor[1]}; this is "
            f"python{host.python[0]}.{host.python[1]}"
        )
    reason = env.unprovisionable(host)
    return _HostVerdict(reason, from_wheels=True) if reason else _HostVerdict()


def _refusal_text(env: StageEnv, verdict: _HostVerdict) -> str:
    text = f"environment {env.name!r} {verdict.reason}"
    return f"{text}. {_OPT_OUT}" if verdict.from_wheels else text


def _refuse_unsupported_host(env: StageEnv, events=None) -> None:
    """Say which pin cannot be installed here, before pip spends minutes not saying it.

    Named per environment and per pin, because what stops one differs: on
    Windows `export` stops at `litert-converter`, which `runtime` does not pin;
    on an Intel Mac `train` stops at `torch`, and `runtime` on Python 3.13 at
    `numpy==2.0.2` everywhere. A message naming the
    wrong pin sends the reader to fix the wrong thing.

    With `LITETUNE_ALLOW_MISSING_WHEELS=1` a gap in PyPI's lists is said and
    not enforced, and pip is asked; `_provisioning_failed` reads its answer if
    it has nothing either.
    """
    verdict = _host_verdict(env)
    if verdict.refused:
        raise RuntimeError(_refusal_text(env, verdict))
    if verdict.reason:
        note = (
            f"by PyPI's file lists, environment {env.name!r} {verdict.reason}. Provisioning "
            f"anyway, as {ALLOW_MISSING_WHEELS}=1 asks -- pip says so if what it is pointed at "
            "has nothing either"
        )
        if events:
            events.note(note)
        else:
            logger.warning("%s", note)


def _platform_named(platform: str) -> str:
    """A platform tag, with what it means said where the tag alone misleads.

    `win32` reads as "Windows" and is a 32-bit Python; `win_arm64` is the
    interpreter's build, not the machine's: `sysconfig.get_platform()` answers
    from the build (`Lib/sysconfig.py`), so an x64 Python on an ARM64 machine is
    `win_amd64`, and Windows 11 on Arm runs x64 apps under emulation
    (learn.microsoft.com/en-us/windows/arm/apps-on-arm-x86-emulation).
    """
    if platform == "win32" or platform.endswith("_i686"):
        return f"{platform} (a 32-bit Python; install the 64-bit one)"
    if platform == "win_arm64":
        return (
            f"{platform} (an ARM64 Python; an x64 Python, which Windows 11 on Arm runs under "
            "emulation, installs win_amd64 wheels)"
        )
    return platform


def _pythons_that_work(
    requirements: Sequence[str], host: wheels.Host, floor: tuple[int, int] = STAGE_PYTHON_MIN
) -> list[int]:
    """The Python 3 minors, from the floor up, for which every applying pin has a wheel here.

    Asked of each minor a pinned wheel names, on `host`'s own platforms: a pin
    chosen by a marker can be missing for one Python and present for another,
    so "no wheel for this platform" is not always "no Python works here".
    Called only for a host with a gap, so its own minor never comes back.
    """
    return [
        minor
        for minor in wheels.named_minors()
        if (3, minor) >= floor
        and not wheels.gaps(requirements, wheels.Host.of(host.platforms, (3, minor)))
    ]


def _host_refusal(
    requirements: Sequence[str], host: wheels.Host, floor: tuple[int, int] = STAGE_PYTHON_MIN
) -> str | None:
    """Why `requirements` cannot be installed on `host`; None if nothing says so.

    A pin with no wheel for the platform is said first: no version of it this
    environment asks for would install there. Either way the Pythons that would
    work on this platform are named, where there are any.
    """
    found = wheels.gaps(requirements, host)
    if not found:
        return None
    working = _pythons_that_work(requirements, host, floor)
    elsewhere = (
        ". On this platform every pin has its wheel for "
        + ", ".join(f"python3.{m}" for m in working)
        + " -- run litetune under one of those"
        if working
        else ""
    )
    missing = [gap for gap in found if gap.platform_missing]
    if missing:
        text = (
            f"cannot be provisioned on {_platform_named(host.platform)}: "
            + "; ".join(g.describe() for g in missing)
            + elsewhere
        )
        converter = next(
            (
                g.release.requirement
                for g in missing
                if _canonical(g.release.requirement.partition("==")[0]) in _CONVERTER_PACKAGES
            ),
            None,
        )
        if converter:
            text += ". " + _CONVERTER_UNAVAILABLE.format(package=converter)
        return text
    return (
        f"cannot be provisioned on python{host.python[0]}.{host.python[1]} on "
        f"{_platform_named(host.platform)}: it pins "
        + "; and ".join(g.describe() for g in found)
        + ". Stage environments are built from the interpreter running litetune"
        + elsewhere
    )


@contextlib.contextmanager
def _provision_lock(path: Path, timeout: float = PROVISION_TIMEOUT_S):
    """Serialise provisioning of one environment across processes.

    A file lock rather than a directory sentinel: a sentinel left behind by a
    killed process blocks every later run, while a file lock is released by the
    kernel when the holder dies.

    Where no lock can be taken this proceeds unserialised -- which is what this
    did before the lock existed, and is better than refusing to run -- but says
    so, because "the environments raced" is otherwise indistinguishable from a
    corrupt install.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.parent / f"{path.name}.lock"
    deadline = time.monotonic() + timeout
    with open(lock, "w") as handle:
        while True:
            taken = _try_lock(handle)
            if taken is True:
                break
            if taken is None:
                logger.warning(
                    "no advisory locking for %s; concurrent provisioning of %s is unserialised",
                    lock,
                    path.name,
                )
                break
            if time.monotonic() >= deadline:
                # Bounded, because the first version blocked forever on
                # `LOCK_EX` while the docstring advertised a timeout that only
                # covered pip. A holder that hangs must not hang everyone.
                raise RuntimeError(
                    f"waited {timeout}s for another process to finish provisioning "
                    f"{path.name} (lock: {lock}); it is still holding the lock"
                )
            time.sleep(0.5)
        yield


@dataclass(frozen=True)
class CachedEnv:
    """One directory in the environment cache, and what is known about it."""

    path: Path
    bytes: int
    ready: bool
    # The stage it belongs to, when the name still matches one this version
    # defines. A directory whose identity no longer matches any stage is not
    # junk -- it is what an older litetune, or a different interpreter, built --
    # so it is reported as unclaimed rather than as an error.
    stage: str | None

    @property
    def claimed(self) -> bool:
        return self.stage is not None


def _tree_bytes(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file() and not child.is_symlink():
                total += child.stat().st_size
        except OSError:
            # A file that vanished mid-walk is not a reason to refuse a total;
            # it is a reason for the total to be approximate, which it always is.
            continue
    return total


def cached_environments() -> list[CachedEnv]:
    """Everything in the cache, largest first.

    There is no other way to find out. The path is not in the documentation, the
    sizes differ by an order of magnitude between stages, and a failed provision
    leaves a directory behind that looks exactly like a working one from the
    outside.
    """
    root = _cache_root()
    if not root.is_dir():
        return []
    # Every stage environment this module defines, read from the module itself as
    # scripts/outdated_pins.py reads it: a list kept by hand left NPU_VLA_HOST out, and
    # `litetune env` called its folder one for another Python.
    claimed = {env.path.name: env.name for env in globals().values() if isinstance(env, StageEnv)}
    out = [
        CachedEnv(
            path=child,
            bytes=_tree_bytes(child),
            # The same two-part test `StageEnv.ready` applies, so the listing
            # and the stage cannot disagree about the same directory. Reading
            # only the marker made `litetune env` print `ready` for one holding
            # nothing else, which is where this was first seen.
            ready=(child / ".litetune-ready").is_file() and _interpreter_in(child).exists(),
            stage=claimed.get(child.name),
        )
        for child in sorted(root.iterdir())
        if child.is_dir()
    ]
    return sorted(out, key=lambda e: e.bytes, reverse=True)


def remove_cached(entries: Sequence[CachedEnv]) -> tuple[int, list[str]]:
    """Delete these directories. Returns the bytes freed and what would not go.

    Failures are collected rather than raised: removing four of five caches and
    saying which one resisted is more useful than stopping at the first.
    """
    freed = 0
    failures: list[str] = []
    for entry in entries:
        try:
            shutil.rmtree(entry.path)
            freed += entry.bytes
        except OSError as exc:
            failures.append(f"{entry.path}: {exc}")
    return freed, failures


@dataclass(frozen=True)
class StageEnv:
    """A named, pinned environment that stage commands run inside."""

    name: str
    requirements: tuple[str, ...]
    # System packages this environment needs on Linux that pip cannot provide,
    # as Debian names them -- the only spelling this project has checked.
    # Recorded so a missing one produces a named diagnosis rather than a dlopen
    # error; named only on Linux (`system_requirements_on`).
    system_requirements: tuple[str, ...] = field(default=())
    # What pip is given in place of a pin, `(pin, install spec)`: a pinned name in
    # `requirements` (which the wheel table and the identity read) installed from an
    # exact file whose hash pip checks. Empty for every environment but NPU_QUALCOMM.
    install_as: tuple[tuple[str, str], ...] = field(default=())
    # Options added to this environment's `pip install`.
    pip_options: tuple[str, ...] = field(default=())
    # Variables set for the `pip install` only, `(name, value)`.
    provision_variables: tuple[tuple[str, str], ...] = field(default=())
    # Glob patterns, relative to the environment, that must each match a non-empty file once
    # pip has finished: a package whose own build can fail quietly is not ready without them.
    installed_files: tuple[str, ...] = field(default=())
    # What a missing `installed_files` match usually means, said after pip's own output. Not
    # part of `identity`: it changes no file the environment holds.
    installed_files_why: str = ""
    # The lowest Python this environment is built on, where that is above
    # STAGE_PYTHON_MIN; None for every environment that has no floor of its own.
    # A pin's `requires-python` is not in the wheel table: a `py3-none-any` wheel
    # such as lerobot 0.7.0's (`requires_python >=3.12`, PyPI's JSON API) matches
    # every interpreter there, and pip would refuse it only after resolving.
    # Not part of `identity`: the interpreter's version already is.
    python_floor: tuple[int, int] | None = None
    # The hosts this environment is built on, as a test of the host and the words
    # that name them; None for every environment that builds wherever its wheels
    # install. A rule of litetune's own, so `LITETUNE_ALLOW_MISSING_WHEELS` does
    # not lift it. Not part of `identity`.
    only_on: tuple[Callable[[wheels.Host], bool], str] | None = None
    # The same rule for a Linux container litetune starts (`container.builds_on`), where it is
    # wider than `only_on`; None where it is `only_on`. Not part of `identity`.
    container_on: tuple[Callable[[wheels.Host], bool], str] | None = None

    def __post_init__(self) -> None:
        unpinned = [r for r in self.requirements if not _is_pinned(r)]
        if unpinned:
            raise UnpinnedRequirement(
                f"environment {self.name!r} has unpinned requirements: "
                f"{shown_requirements(unpinned)}. "
                "Pin them with '==': an unchanged definition that resolves "
                "differently over time silently changes pipeline behaviour."
            )

    @property
    def identity(self) -> str:
        """Content hash of the definition, as it applies here. Participates in stage cache keys.

        The requirements pip installs on this interpreter, each without its
        marker: a pin whose marker is false here installs nothing and changes
        nothing, so it changes no identity. An environment whose pins carry no
        markers hashes exactly as it did before markers were read at all --
        which is what keeps `train` on 3.12 the environment it was.
        """
        environment = wheels.marker_environment()
        applied = [
            wheels.without_marker(r) for r in self.requirements if wheels.applies(r, environment)
        ]
        payload = "\n".join((sys.version.split()[0], *sorted(applied)))
        # The install fields join the hash only when set, so every environment that has
        # none keeps the identity (and the cache directory) it had before they existed.
        extra = (self.install_as, self.pip_options, self.provision_variables, self.installed_files)
        if any(extra):
            payload += "\n" + json.dumps(
                [
                    [list(x) for x in self.install_as],
                    list(self.pip_options),
                    [list(x) for x in self.provision_variables],
                    list(self.installed_files),
                ]
            )
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    @property
    def pip_requirements(self) -> list[str]:
        """What `pip install` is given: `requirements`, each replaced by its `install_as`."""
        replaced = dict(self.install_as)
        return [replaced.get(r, r) for r in self.requirements]

    def missing_installed_files(self) -> list[str]:
        """The `installed_files` patterns that match no non-empty regular file here.

        Empty counts as missing: an extraction that died after opening its output leaves a
        file of no bytes, and a library of no bytes loads nothing.
        """
        return [
            p
            for p in self.installed_files
            if not any(m.is_file() and m.stat().st_size > 0 for m in self.path.glob(p))
        ]

    @property
    def path(self) -> Path:
        return _cache_root() / f"{self.name}-{self.identity}"

    @property
    def python(self) -> Path:
        return _interpreter_in(self.path)

    @property
    def ready(self) -> bool:
        """The install finished *and* the tree it finished into is still here.

        The marker alone is not enough. A directory holding nothing but
        `.litetune-ready` was found in a real cache (12 bytes, no `bin/`):
        `provision` short-circuits on it and builds nothing, and `run` then
        reaches a python that does not exist and reports "it could not be
        started" -- which names the wrong cause and sends the reader looking at
        their toolchain instead of at an empty directory.

        Checking `python` rather than the marker's contents is deliberate: the
        path already carries the identity hash, so a marker here cannot belong
        to a different build. What is missing is the tree, not the identity.

        A file, not merely something by that name. `provision` only ever
        writes it with `write_text`, so a directory there was put there by
        something else -- and `.exists()` answered yes for it, which let an
        environment nobody finished read as ready.
        """
        return (
            (self.path / ".litetune-ready").is_file()
            and self.python.exists()
            # A file the install must leave (`installed_files`) removed afterwards makes
            # the environment unready, as a missing interpreter does.
            and not self.missing_installed_files()
        )

    @property
    def unready_detail(self) -> str:
        """Why this environment is not ready, as the rest of a sentence about it.

        An environment's interpreter is a link to the one that built it, outside
        Windows, so removing or upgrading that interpreter leaves a complete
        tree that is not ready. Said as that, rather than as an environment
        nobody provisioned.
        """
        if self.python.is_symlink() and not self.python.exists():
            return (
                f"has an interpreter link {self.python} to {os.readlink(self.python)}, which no "
                "longer exists (the interpreter that built it was removed or upgraded)"
            )
        # With `--no-provision`, "not provisioned" alone sends the reader to drop
        # the flag, and the run after that refuses for this reason instead.
        verdict = _host_verdict(self)
        if verdict.refused:
            opt_out = f". {_OPT_OUT}" if verdict.from_wheels else ""
            return f"is not provisioned at {self.path}, and {verdict.reason}{opt_out}"
        if verdict.reason:
            return (
                f"is not provisioned at {self.path}; by PyPI's file lists it {verdict.reason}, "
                f"though {ALLOW_MISSING_WHEELS}=1 lets pip try"
            )
        return f"is not provisioned at {self.path}"

    def refusal(self) -> str | None:
        """What `provision` refuses to build this environment here with, or None.

        A whole sentence about the environment: the Python floor first, then
        PyPI's file lists -- which `LITETUNE_ALLOW_MISSING_WHEELS=1` turns into
        a note `provision` gives instead. Public so a stage can ask before it
        does anything else.
        """
        verdict = _host_verdict(self)
        return _refusal_text(self, verdict) if verdict.refused else None

    def unprovisionable(self, host: wheels.Host | None = None) -> str | None:
        """Why pip cannot build this environment on `host`, by PyPI's file lists, or None.

        The rest of a sentence about the environment. `host` defaults to the
        interpreter running this, which is what the environment is built from;
        it is a parameter so that a machine nobody has can still be asked about.
        """
        return _host_refusal(
            self.requirements, host or wheels.current_host(), floor=self.lowest_python
        )

    @property
    def lowest_python(self) -> tuple[int, int]:
        """The lowest Python this environment is built on: its own floor, or litetune's."""
        return max(STAGE_PYTHON_MIN, self.python_floor or STAGE_PYTHON_MIN)

    def system_requirements_on(self, platform: str | None = None) -> tuple[str, ...]:
        """The system packages to name on `platform`, a `sys.platform` value (this one by default).

        `system_requirements` are Debian package names, so they are named on
        Linux and nowhere else. Printed on macOS or Windows they read as an
        instruction that cannot be followed, in the message already telling the
        reader their install failed -- and what those platforms need instead is
        not something this project has established.
        """
        return self.system_requirements if (platform or sys.platform).startswith("linux") else ()

    def provision(
        self, events=None, force: bool = False, timeout: int = PROVISION_TIMEOUT_S
    ) -> Path:
        """Create the environment if absent. Idempotent, and safe to race.

        Two invocations sharing one cache directory used to be able to see the
        same unready environment and both proceed -- one `rmtree`-ing the venv
        the other was installing into. The lock makes the second wait and then
        find the first one's work, which is what "idempotent" was already
        claiming.

        `timeout` is not optional in practice: this was the only unbounded
        external call in the package, and a stalled `pip install torch` hung
        forever with no output.
        """
        if self.ready and not force:
            return self.path
        _refuse_unsupported_host(self, events)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # One budget, not two. Passing `timeout` to both the wait and the
        # install let a caller who waited the full 1800s then get another
        # 1800s of pip -- an advertised half-hour limit taking an hour.
        deadline = time.monotonic() + timeout
        with _provision_lock(self.path, timeout):
            # Re-check inside the lock: the holder we waited for may have just
            # built exactly what we came to build.
            if self.ready and not force:
                return self.path
            if events:
                rebuilt = (
                    f"; it {self.unready_detail}, so it is built again"
                    if self.python.is_symlink() and not self.python.exists()
                    else ""
                )
                events.note(
                    f"provisioning environment {self.name!r} ({len(self.requirements)} pinned)"
                    f"{rebuilt}"
                )
            # A virtualenv cannot be built somewhere and moved here. `venv`
            # writes the absolute path of the interpreter *at creation time*
            # into the shebang of every console script it installs, and nothing
            # rewrites them on a rename. Building in `.incoming` and renaming
            # into place therefore produced an environment whose `pip`,
            # `litert-torch` and `litert-lm` all died with `bad interpreter` --
            # naming a path truncated at the kernel's 127-byte shebang limit,
            # so the message pointed at a path that had never existed. Every
            # `convert` and every `verify` failed, and because `StageEnv.run`
            # prefers a console script whenever the file is present, the
            # `python -m` fallback below never got a chance.
            #
            # So the new environment is built at its final path, and it is the
            # *old* one that steps aside. Same invariant, opposite direction:
            # nothing is removed until a replacement exists, and the
            # replacement is born where it will live.
            previous = self.path.parent / f".{self.path.name}.previous"
            moved_aside = False
            if self.path.exists():
                shutil.rmtree(previous, ignore_errors=True)
                self.path.rename(previous)
                moved_aside = True
            elif previous.exists():
                # A provision killed between the two renames left the working
                # environment here. Reclaim it rather than leaving gigabytes
                # nobody looks at; if this build succeeds it is replaced
                # anyway, and if it fails the restore below wants it.
                moved_aside = True
            try:
                # `EnvBuilder.create` spawns `ensurepip` as its own subprocess
                # and takes no timeout, so the budget covers what follows it and
                # not this. Named rather than left as a silent hole.
                #
                # Symlinks outside Windows, as `python -m venv` makes them by
                # default. `EnvBuilder` itself defaults to copying the
                # interpreter, and a copy cannot run where the interpreter finds
                # its libpython by a path relative to itself: the CPython 3.11.14
                # uv 0.10.6 installs on macOS links `@rpath/libpython3.11.dylib`,
                # which the copy looks for in the environment's own `lib/`, so
                # `ensurepip` died in dyld and no environment could be built
                # (python-build-standalone#381). venv falls back to a copy where
                # it cannot make the link, and then the error below says why.
                # Windows keeps
                # copies, as `python -m venv` does there: the `python.exe` it
                # copies is venv's redirector, which starts the base interpreter
                # from that interpreter's own directory.
                try:
                    _StageEnvBuilder(with_pip=True, clear=True, symlinks=os.name != "nt").create(
                        self.path
                    )
                except subprocess.CalledProcessError as exc:
                    # `ensurepip` runs with its output captured, and the reason
                    # -- a dyld line, "No module named ensurepip" -- is only in
                    # `exc.output`, which nothing read. A RuntimeError is also
                    # what every caller of `provision` catches.
                    said = exc.output or b""
                    if isinstance(said, bytes):
                        said = said.decode("utf-8", "replace")
                    # Redacted whole, then cut: ensurepip runs pip, and a cut
                    # first can leave half a URL the pattern no longer finds.
                    said = redact_text(said)
                    raise RuntimeError(
                        f"could not build the virtualenv for environment {self.name!r} from "
                        f"{getattr(sys, '_base_executable', sys.executable)}: {exc}. It said:\n"
                        f"{said[-2000:]}"
                    ) from exc
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        f"provisioning environment {self.name!r} exhausted its {timeout}s "
                        "budget building the virtualenv; nothing was installed, and any "
                        "existing environment is untouched"
                    )
                # The same spelling `ready` and `run` use, from one function:
                # two of them disagreeing on Windows is what made this worth
                # naming at all.
                # `-I`: isolated mode keeps the working directory off
                # `sys.path` -- "-I option can be used to run the script in
                # isolated mode where sys.path contains neither the current
                # directory nor the user's site-packages directory" (`-m`,
                # docs.python.org/3.10/using/cmdline.html). Run as plain `-m`
                # from where litetune was started, a `pip.py` there ran in the
                # environment's own pip's place: measured on uv's CPython
                # 3.10.19, `-m pip` ran a planted one and `-I -m pip` the
                # venv's. pip still runs in the caller's directory, so relative
                # `PIP_FIND_LINKS`, `PIP_CONSTRAINT`, `PIP_CERT` and
                # `PIP_CONFIG_FILE` keep their meaning. `-I` also ignores every
                # `PYTHON*` variable, `_child_env`'s UTF-8 mode among them, so
                # `-X utf8` says it on the command line instead.
                cmd = [
                    str(self.python),
                    "-I",
                    "-X",
                    "utf8",
                    "-m",
                    "pip",
                    "install",
                    # Where the install must leave files (`installed_files`), what a build
                    # prints is the only word of why it left none: ai-edge-litert-sdk-qualcomm's
                    # setup.py prints `ERROR: Failed to download SDK: ...` and builds on, and
                    # pip shows a build's output only from `-v` up. Not a `pip_options` entry, so
                    # it changes no identity.
                    "-v" if self.installed_files else "--quiet",
                    *self.pip_options,
                    *self.pip_requirements,
                ]
                try:
                    # Through the same guard the stages use, and for the same
                    # reason. `subprocess.run` kills its direct child, and
                    # only from an `except`: a SIGTERM to litetune raises
                    # nothing at all, and a timeout reaches pip and not the
                    # compilers pip spawned. Half an hour of `pip install
                    # torch` therefore carried on writing into a directory the
                    # restore below had already decided to throw away.
                    #
                    # `_run_guarded` also puts `PIP_TARGET` and `PIP_PREFIX`
                    # out of reach, which would otherwise install somewhere
                    # other than this venv while `.litetune-ready` was written
                    # over it regardless.
                    proc = _run_guarded(cmd, remaining, dict(self.provision_variables) or None)
                except subprocess.TimeoutExpired:
                    raise RuntimeError(
                        f"provisioning environment {self.name!r} exceeded its {timeout}s budget "
                        "(shared between waiting for another provisioner and the install "
                        "itself); the install may be waiting on the network"
                    ) from None
                if proc.returncode != 0:
                    raise RuntimeError(self._provisioning_failed(proc.stderr))
                missing = self.missing_installed_files()
                if missing:
                    said = _masked((proc.stdout or "") + (proc.stderr or ""))
                    build_errors = _build_errors(said)
                    raise RuntimeError(
                        f"provisioning environment {self.name!r}: pip finished, but "
                        f"{', '.join(missing)} matched no non-empty file under {self.path}, so the "
                        f"environment is not ready. {self.installed_files_why}"
                        f"{' ' if self.installed_files_why else ''}"
                        + (
                            "The build said:\n" + "\n".join(build_errors) + "\n"
                            if build_errors
                            else ""
                        )
                        + f"pip said:\n{said[-2000:]}"
                    )
                # Written last, and the only thing `ready` consults: an
                # environment interrupted anywhere above this line has no
                # marker, so the next run rebuilds it instead of trusting a
                # half-installed tree.
                (self.path / ".litetune-ready").write_text(self.identity, encoding="utf-8")
            except BaseException:
                # Put the working environment back. This covers the timeout and
                # pip-failure paths above, and Ctrl-C, which is why it catches
                # BaseException rather than Exception.
                if moved_aside:
                    shutil.rmtree(self.path, ignore_errors=True)
                    try:
                        previous.rename(self.path)
                    except OSError as restore_failure:
                        raise RuntimeError(
                            f"provisioning environment {self.name!r} failed, and the working "
                            f"environment could not be moved back from {previous}. It is intact "
                            "there; move it into place by hand, or delete it and let the next "
                            f"run rebuild. Restore failed with: {restore_failure}"
                        ) from restore_failure
                raise
            else:
                if moved_aside:
                    shutil.rmtree(previous, ignore_errors=True)
        if events:
            events.note(f"environment {self.name!r} ready at {self.path}")
        return self.path

    def _provisioning_failed(self, stderr: str, platform: str | None = None) -> str:
        """Why the install failed, in the terms the reader can act on.

        A missing distribution is a different fact from a broken install, and
        it is the one this project meets: a pin that exists on PyPI but is not
        built for this machine. pip says so in one line and then prints its
        resolution trace, so without this the reader gets 2000 characters of
        pip and has to find that line themselves.
        """
        platform = platform or sys.platform
        # pip names the index it consulted, and a credential in that URL would
        # otherwise reach the report verbatim. Redacted whole, then cut: a cut
        # first could leave half a URL the pattern no longer recognises.
        # Masked as a missing file's message is (`_masked`): pip -v puts a build's output here.
        stderr = _masked(stderr or "")
        missing = _NO_DISTRIBUTION.search(stderr)
        package = missing.group(1) if missing else None
        detail = (
            f"could not provision environment {self.name!r} on "
            f"{platform}/python{sys.version_info.major}.{sys.version_info.minor}. "
            f"It pins {', '.join(shown_requirements(self.requirements))}"
        )
        debian = self.system_requirements_on(platform)
        if debian:
            # Named as what they are, Debian package names, and only on Linux.
            detail += " and needs the Debian package(s) " + ", ".join(debian)
        for requirement in self.requirements:
            release = wheels.PUBLISHED.get(wheels.canonical_pin(requirement) or "")
            if release is not None and release.source_build:
                # A pin pip builds is the likeliest place for its install to fail, and
                # what its build needs is not in pip's last lines.
                detail += f"; {release.requirement} is built from source: {release.source_build}"
        if package and _canonical(package) in _CONVERTER_PACKAGES:
            return (
                f"{detail}. {_CONVERTER_UNAVAILABLE.format(package=package)}. pip said:\n"
                f"{(stderr or '')[-2000:]}"
            )
        if package:
            return (
                f"{detail}. pip found no distribution of {package} for this machine: a pin can "
                f"exist on PyPI and still publish no wheel for this platform, Python version or "
                f"architecture, and with no source distribution there is nothing to build "
                f"either. pip said:\n{(stderr or '')[-2000:]}"
            )
        return f"{detail}. pip said:\n{(stderr or '')[-2000:]}"

    def run(
        self,
        args: list[str],
        timeout: int | None = 3600,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run a console script or module inside this environment.

        `timeout` None is no time limit: the stage runs until it ends.

        A console script is preferred over `python -m` wherever the file is
        present, because that is what `convert` and `verify` invoke
        `litert-torch` and `litert-lm` as.

        Everything about how the process is started, killed and read is in
        `_run_guarded`, which `provision` shares -- including why the child
        gets a session of its own, what `env` may and may not reach, and why
        the decode replaces bad bytes rather than raising.

        Returns the completed process rather than raising on non-zero:
        callers decide whether a non-zero exit is a failed check or an
        unperformed one, and that distinction is the whole point of
        litetune.checks.
        """
        exe = _console_script_in(self.path, args[0])
        if exe is None:
            argv = [str(self.python), *_SAFE_PATH, "-m", *args]
        elif args[0] in _INTERPRETERS and args[1:2] in (["-c"], ["-m"]):
            argv = [str(exe), *_SAFE_PATH, *args[1:]]
        else:
            argv = [str(exe), *args[1:]]
        return _run_guarded(argv, timeout, env)


# `-P`: "Don't prepend a potentially unsafe path to sys.path" -- for `-c` and `-m` that path
# is the working directory (docs.python.org/3.12/using/cmdline.html#cmdoption-P), so a
# `torch.py` in the folder litetune was started from was imported in torch's place. Only
# for `-c` and `-m`: a staged script keeps its own folder first on `sys.path`, which is how
# it imports the files staged beside it. `-P` is new in 3.11; a stage's interpreter is the
# one litetune runs on (`_StageEnvBuilder` builds from it), and litetune requires 3.12.
_SAFE_PATH = ("-P",)
_INTERPRETERS = frozenset({"python", "python3"})


# Where a stage's subprocess will run is decided here, once, in the parent,
# before the subprocess starts rather than inside it. Both generated scripts
# (`tune._TRAIN_SCRIPT`, `evaluate._HF_GENERATE_SCRIPT`) still carry a
# `torch.cuda.is_available()` fallback, and it is reached only when this could
# not answer or was never asked -- see `training_device` and
# `generation_device`, which take the parent's answer when there is one.
# Asking here is what lets the parent say something about a slow combination
# before a six-hour run instead of reading the device out of a metrics file
# afterwards.
DEVICE_PROBE_TIMEOUT_S = 30

# The devices a probe may answer, in the order it prefers them. The parent acts
# on each differently -- `devices.mps_memory_policy` runs before any child that
# will use "mps" -- so an answer outside this tuple is not a device.
DEVICES = ("cuda", "mps", "cpu")

# Import torch, ask it a handful of questions, print one JSON line: no model,
# no data. Nothing else this package runs inside a stage environment does this
# little, which is what makes asking it *before* the real, expensive
# subprocess worthwhile.
#
# `is_available()` alone cannot tell "this machine has no GPU" from "this
# torch cannot reach the one it has": a CPU-only wheel, a container started
# without `--gpus` and a driver too old for the runtime all answer False. So
# the build's CUDA version and the device count come back too, and
# `DeviceProbe` says which of the two it saw.
#
# CUDA first, then Apple's Metal (MPS), then the CPU, by what this torch can
# reach. MPS has the same two-sided question, so both of torch's answers come
# back: `is_built()` is whether this wheel carries the backend at all, and
# `is_available()` whether it can use it on this machine. The operating
# system comes back from the same interpreter so a report can name where an
# unavailable MPS was asked about: its version is `platform.mac_ver()[0]` on
# macOS, and elsewhere, where that is empty, `platform.release()` -- the
# kernel release on Linux, not a distribution version -- with
# `os_version_source` saying which. `recommended_max_memory()` is Metal's
# working-set size, the figure torch's MPS allocator scales its watermark
# ratios by (torch/include/ATen/mps/MPSAllocator.h, the comments on
# `m_high_watermark_ratio`); it is asked only on an "mps" answer, the one
# answer the memory policy is computed for. It is printed through `int()`
# because `_typed` below keeps only an `int`, and an answer that arrived as a
# float would leave the policy without its denominator.
_DEVICE_PROBE_CODE = (
    "import json, platform, torch; "
    "mps_built = bool(torch.backends.mps.is_built()); "
    "mps_available = bool(torch.backends.mps.is_available()); "
    "device = 'cuda' if torch.cuda.is_available() else 'mps' if mps_available else 'cpu'; "
    "print(json.dumps({"
    "'device': device, "
    "'cuda_build': torch.version.cuda, "
    "'device_count': torch.cuda.device_count(), "
    "'mps_built': mps_built, "
    "'mps_available': mps_available, "
    "'mps_recommended_max_memory': "
    "int(torch.mps.recommended_max_memory()) if device == 'mps' else None, "
    "'os': platform.system(), "
    "'os_version': platform.mac_ver()[0] or platform.release(), "
    "'os_version_source': 'platform.mac_ver()' if platform.mac_ver()[0] "
    "else 'platform.release()', "
    "'machine': platform.machine()}))"
)


# The probe's own MPS settings: both watermark ratios are 0.0 (no limit),
# which torch accepts (run on 2.15.0, 2026-12-21), and fallback is the valid
# default 0. Asking
# `recommended_max_memory()` constructs the MPS allocator, and its
# constructor reads the ratios, while MPS fallback initialization parses its
# variable as an integer. A probe run in the operator's raw environment can
# therefore fail before it identifies the device: a high ratio below torch's
# default low one is invalid, and so is a malformed fallback value. The probe
# allocates nothing and runs no unsupported operation, so neither setting has
# work to do there. The operator's values remain in the host environment for
# `devices.prepare_mps` to validate and for the training and reference
# processes to receive after validation.
_PROBE_ENV = {
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0",
    "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.0",
    "PYTORCH_ENABLE_MPS_FALLBACK": "0",
}


@dataclass(frozen=True)
class DeviceProbe:
    """What one environment's own torch answered about its accelerator.

    `device` is the part a caller acts on: one of `DEVICES`, or `None`. `None`
    is not a device and must not be read as one -- `tune.TrainingMetrics.device`
    defaults to `None` for the same reason ("absent is absent, not 'cpu'").
    `detail` says which `None` it is, because they are different facts: the
    probe was never asked, it could not be started, it was killed, it timed
    out, it exited non-zero, or it answered something unusable.
    """

    device: str | None
    detail: str
    # Whether a probe was run at all. Three states share `device is None` and
    # they are different facts: nobody asked, it was asked and could not
    # answer, and there was nothing to ask. Only the middle one implies a
    # generation script will start and write a run report, and a consumer that
    # has to tell them apart should read this rather than the wording of
    # `detail` -- a sentence built somewhere else is not a protocol.
    attempted: bool = True
    # `torch.version.cuda`: the CUDA version this wheel was built against, or
    # `None` for a CPU-only wheel. Reported so that "cpu" from a CUDA build --
    # torch is there and cannot reach a device -- is distinguishable from "cpu"
    # from a CPU-only build, which is the machine having none.
    cuda_build: str | None = None
    device_count: int | None = None
    # `torch.backends.mps.is_built()` and `.is_available()`, as torch said
    # them. `None` is "not reported" -- a probe that could not answer, or one
    # from before these were asked -- and is not "False".
    mps_built: bool | None = None
    mps_available: bool | None = None
    # `torch.mps.recommended_max_memory()` in bytes, asked only on an "mps"
    # answer. `devices.mps_memory_policy` budgets against it.
    mps_recommended_max_memory: int | None = None
    # Where the probe ran, from the same interpreter: `platform.system()`,
    # the version -- `platform.mac_ver()[0]` on macOS, `platform.release()`
    # elsewhere, with `os_version_source` naming which -- and
    # `platform.machine()`.
    os: str | None = None
    os_version: str | None = None
    os_version_source: str | None = None
    machine: str | None = None
    # Who chose `device`: "probe" when it is this environment's torch's answer,
    # or `devices.DEVICE_VARIABLE` when the operator set it. `None` where no
    # device was chosen at all.
    source: str | None = None

    @property
    def answered(self) -> bool:
        return self.device is not None

    @property
    def cuda_build_without_a_device(self) -> bool:
        """A CUDA build that reports no usable device: torch cannot reach one.

        Only where the probe itself chose the CPU: under `LITETUNE_DEVICE=cpu`
        a CUDA build on a working GPU box answers "cpu" too, and that is the
        operator's choice, not torch failing to reach a device.
        """
        return self.device == "cpu" and bool(self.cuda_build) and self.source == "probe"

    @property
    def cpu_on_macos(self) -> bool:
        """macOS, and the probe answered the CPU: MPS was not built or not available.

        Only where the probe itself chose: a CPU the operator asked for through
        `LITETUNE_DEVICE` needs no explaining.
        """
        return self.device == "cpu" and self.os == "Darwin" and self.source == "probe"

    def as_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "detail": self.detail,
            "source": self.source,
            "cuda_build": self.cuda_build,
            "device_count": self.device_count,
            "mps_built": self.mps_built,
            "mps_available": self.mps_available,
            "mps_recommended_max_memory": self.mps_recommended_max_memory,
            "os": self.os,
            "os_version": self.os_version,
            "os_version_source": self.os_version_source,
            "machine": self.machine,
        }


# What a caller gets when it never ran a probe at all. Distinct from every
# unanswered probe below, because "nobody asked" and "it was asked and could
# not say" are different facts about a run and the report has to carry which.
NOT_PROBED = DeviceProbe(device=None, detail="no device probe was run")


def _unanswered(env: StageEnv, reason: str, events=None) -> DeviceProbe:
    # Every reason is redacted here as well, where it is logged, noted and
    # recorded: some quote what the probe or its exception said.
    detail = redact_text(f"the device probe on environment {env.name!r} could not answer: {reason}")
    logger.warning("%s", detail)
    if events is not None:
        events.note(detail, environment=env.name)
    return DeviceProbe(device=None, detail=detail)


def resolve_device(
    env: StageEnv, timeout: int = DEVICE_PROBE_TIMEOUT_S, events=None
) -> DeviceProbe:
    """Ask this environment's own torch whether it has CUDA, then MPS.

    Not a guess and not a default: if the probe cannot be started, is killed,
    times out, exits non-zero, or answers with anything other than exactly one
    of `DEVICES`, `DeviceProbe.device` is `None` rather than a quiet "cpu",
    and `DeviceProbe.detail` carries which of those happened. A caller that
    gets `None` back still has to run something; the training and generation
    scripts fall back to asking `torch.cuda.is_available()` themselves in that
    case, which is the one situation left where they decide for themselves
    rather than being told.

    `events`, when given, is where an unanswered probe is reported. `logging`
    alone reaches nothing the report can carry, and a `None` device that is
    never explained is indistinguishable from a device nobody asked about.
    """
    try:
        proc = env.run(["python", "-c", _DEVICE_PROBE_CODE], timeout=timeout, env=_PROBE_ENV)
    except subprocess.TimeoutExpired as exc:
        # Distinguished from the start-failure wording below: a hang read as
        # "did not run" looks identical to a process that never started at
        # all, and a reader debugging a wedged environment needs to know this
        # one ran for the full `timeout` seconds before anything gave up on it.
        return _unanswered(
            env, f"it timed out after {timeout}s ({type(exc).__name__}: {exc})", events
        )
    except (OSError, ValueError) as exc:
        # `ValueError` alongside `OSError`: `env.run`'s `text=True` decode
        # raises `UnicodeDecodeError` -- a `ValueError`, not an `OSError` -- on
        # a stray non-UTF-8 byte ahead of the probe's own line, which is
        # exactly the "banner before the answer" case the last-non-empty-line
        # rule below exists to survive. `env.run` now passes `errors="surrogateescape"`
        # so that byte no longer raises there, but this catch is what stops
        # this function's contract -- it never raises -- from depending on
        # every caller of `env.run` getting that right.
        return _unanswered(env, f"it could not be started ({type(exc).__name__}: {exc})", events)

    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        # A killed probe never chose an exit status, so `exited -9` would be a
        # sentence about something that did not happen. See `litetune.exits`.
        return _unanswered(env, reading.describe("this environment"), events)
    if proc.returncode != 0:
        return _unanswered(
            env,
            # Redacted whole, then cut, as `_provisioning_failed` does.
            f"it exited {proc.returncode} "
            f"({redact_text(proc.stderr or '').strip()[-200:] or 'no stderr'})",
            events,
        )

    # The last non-empty line, not the whole of stdout: a stage environment is
    # free to print a banner, a deprecation warning or a loader message ahead
    # of the answer, and the answer is the last thing the probe writes. Reading
    # all of stdout threw away a good answer because something else spoke
    # first.
    lines = [line for line in (proc.stdout or "").splitlines() if line.strip()]
    if not lines:
        return _unanswered(env, "it printed nothing on stdout", events)
    try:
        answer = json.loads(lines[-1])
        device = answer["device"]
        cuda_build = answer["cuda_build"]
        device_count = answer["device_count"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        return _unanswered(
            env,
            f"its last stdout line is not an answer ({exc}): {redact_text(lines[-1])[:200]!r}",
            events,
        )
    if device not in DEVICES:
        return _unanswered(
            env, f"it answered {device!r}, which is not one of {list(DEVICES)}", events
        )

    # The fields after the first three are read with `.get`: an answer without
    # them is still an answer about the device, and what it did not say is
    # recorded as `None` rather than guessed. Each is kept only if it has the
    # type torch returns, so a malformed one cannot reach the memory policy.
    probe = DeviceProbe(
        device=device,
        detail=f"this environment's torch reports {device}",
        cuda_build=cuda_build if isinstance(cuda_build, str) else None,
        device_count=device_count if isinstance(device_count, int) else None,
        mps_built=_typed(answer, "mps_built", bool),
        mps_available=_typed(answer, "mps_available", bool),
        mps_recommended_max_memory=_typed(answer, "mps_recommended_max_memory", int),
        os=_typed(answer, "os", str) or None,
        os_version=_typed(answer, "os_version", str) or None,
        os_version_source=_typed(answer, "os_version_source", str) or None,
        machine=_typed(answer, "machine", str) or None,
        source="probe",
    )
    if probe.cuda_build_without_a_device:
        probe = replace(
            probe,
            detail=(
                f"this environment's torch is a CUDA {probe.cuda_build} build reporting "
                f"{probe.device_count} devices, so it will run on the CPU: torch cannot reach a "
                "GPU here, which is not the same observation as this machine having none"
            ),
        )
        if events is not None:
            events.note(probe.detail, environment=env.name, device=device)
    elif probe.cpu_on_macos:
        # Said rather than left for a reader to wonder why a Mac trained on its
        # CPU. torch's two answers are reported as it gave them and no cause is
        # named: `is_available()` returns a boolean, and which of the reasons
        # it can be False for applied here is not something it says.
        probe = replace(probe, detail=_macos_cpu_detail(probe))
        if events is not None:
            events.note(probe.detail, environment=env.name, device=device)
    return probe


def _typed(answer: Mapping[str, Any], key: str, kind: type) -> Any:
    """`answer[key]` when it is a `kind`, else `None`.

    `bool` is a subclass of `int`, so an `int` field that arrived as `true` is
    refused explicitly rather than read as 1 byte.
    """
    value = answer.get(key)
    if kind is int and isinstance(value, bool):
        return None
    return value if isinstance(value, kind) else None


def _macos_cpu_detail(probe: DeviceProbe) -> str:
    where = " ".join(
        part
        for part in (
            f"macOS {probe.os_version}" if probe.os_version else "macOS",
            f"({probe.machine})" if probe.machine else "",
        )
        if part
    )
    if probe.mps_built is False:
        said = "torch.backends.mps.is_built() is False: this torch was built without MPS"
    elif probe.mps_built and probe.mps_available is False:
        said = (
            "torch.backends.mps.is_built() is True and is_available() is False: this torch "
            "has MPS and cannot use it here, and does not say why"
        )
    else:
        said = (
            "the probe did not report whether this torch has MPS "
            f"(is_built: {probe.mps_built}, is_available: {probe.mps_available})"
        )
    return f"this environment's torch reports cpu on {where}, so it will run on the CPU: {said}"


# ---------------------------------------------------------------------------
# The environments litetune actually uses.
#
# Versions are the ones every measurement in the README was produced with. They
# are part of the result, not maintenance trivia: changing them re-runs the
# suite rather than being a routine bump.
# ---------------------------------------------------------------------------

RUNTIME = StageEnv(
    name="runtime",
    requirements=(
        # 0.21.0, the runtime flutter_edge_ai_litertlm 1.25.0 runs (its CHANGELOG:
        # `litertlm_dart` 0.21.0, LiteRT-LM 0.21.0; litertlm_dart's: `native-v0.21.0`).
        # `verify --lora-file` attaches a text LoRA per session through its Python API
        # (`LoraRankConfig`, `LoraConfig`); that was measured working in the 0.20.0
        # PyPI wheel, while the public source stubs it out at v0.20.0 and at v0.21.0
        # (`runtime/framework/resource_management/resource_manager.cc:685` at v0.21.0,
        # "Lora is not supported."). Runtimes are not
        # assumed to reproduce each other's answers -- 0.17.1 did not reproduce
        # 0.16.1's (MEASUREMENTS.md, "Which runtime a number was taken on") --
        # so every number records the one it ran on.
        "litert-lm==0.21.0",
        "numpy==2.5.5",
    ),
    # litert-lm dlopen()s a native library that links vulkan unconditionally,
    # even for the CPU backend. Without it every invocation -- `--help`
    # included -- dies in under a second.
    system_requirements=("libvulkan1",),
)

# litert-torch 0.11.1 resolves its settings per target and per model family where
# 0.10.0.dev20260926 had one set of defaults, and several of the new values change the
# bundle (its answers, its size, the runtimes that open it), so `export.EXPORTER_SETTINGS`
# names each one litetune relies on.
EXPORT = StageEnv(
    name="export",
    requirements=(
        "litert-torch==0.11.1",
        "litert-lm==0.21.0",
        # Provides `litert-lm-builder` and `litert-lm-peek`, which `export`
        # runs to write the GPU activation type into each bundle and to read
        # the result back. Pinned by name: `litert-lm` happens to require
        # this exact version today and `litert-torch` accepts any from 0.20.1 up, so
        # without this line the builder floats the moment the other two pins move.
        "litert-lm-builder==0.21.0",
        # `litert-torch` bounds these three by range (`ai-edge-litert<2.5.0,>=2.4.1`,
        # `litert-quantizer==0.12.*`, `litert-converter==0.6.*`): up to 0.1.9 the
        # packages behind the pin floated, and one pin could convert with a different
        # quantizer a day later. `convert` records the full `pip freeze`.
        "ai-edge-litert==2.4.1",
        "litert-quantizer==0.12.0",
        "litert-converter==0.6.0",
        # The version `TRAIN` pins, so a checkpoint is exported by the
        # transformers that trained it; unpinned, it resolved to 5.17.0.
        "transformers==5.27.1",
        "numpy==2.5.5",
    ),
    system_requirements=("libvulkan1",),
)

# transformers 5, not the 4.57.3 the reference notebooks pin.
#
# That pin was taken for FunctionGemma reproducibility and quietly became a
# ceiling on which models exist at all: every 4.x release from 4.55.0 to 4.57.6
# crashes loading a Gemma 4 or Qwen3.5 tokenizer, because `extra_special_tokens`
# ships as a list where 4.x calls `.keys()` on it. Fixed in 5.0.0, never
# backported. Each family's `min_transformers` in `models.py` encodes the rule;
# leaving the pin below
# it would have made litetune fail its own check.
#
# Raising it changes the measured baseline, so it was not done on reasoning. A
# six-model probe re-ran the three previously measured families on 5.16.1 —
# gemma3_text, qwen2 and qwen3 all stayed alive on both recipes with
# byte-identical artifacts — and Qwen3.5, which had failed at tokenizer load,
# passed the full LoRA→merge→export→liveness path.
TRAIN = StageEnv(
    name="train",
    requirements=(
        "torch==2.15.0",
        "transformers==5.27.1",
        "peft==0.22.0",
        "sentencepiece==0.2.3",
    ),
)

# TRAIN, plus what loads a base in 4 bits: the environment `tune` trains a LoRA in
# when the base does not fit the GPU in bfloat16 (`quantized_base`). Its own, for the
# reason TRAIN_VISION is: every other text run keeps the environment its baseline was
# trained in. transformers loads bitsandbytes weights through accelerate.
TRAIN_QLORA = StageEnv(
    name="train-qlora",
    requirements=(*TRAIN.requirements, "bitsandbytes==0.51.0", "accelerate==1.16.0"),
)

# TRAIN, plus what Gemma 4's image processor needs: the environment `tune` trains
# Gemma 4 E2B on image rows in, `verify`'s float reference for those rows runs in,
# and `prepare` opens their pictures in. Its own, so that a text run's environment
# -- the one every measured LLM baseline was trained in -- stays the one it was.
#
# torchvision because transformers' `Gemma4ImageProcessor` imports it at the top of
# `image_processing_gemma4.py`, and `processor_config.json` at google/gemma-4-E2B-it
# 3e22461f names that class. A spike outside litetune (2026-11-05, transformers 5.16.1)
# found `AutoProcessor.from_pretrained` raising `ModuleNotFoundError: Could not import
# module 'Gemma4Processor'` with Pillow installed and torchvision not. 0.29.2 requires
# torch>=2.14.0 (https://pypi.org/pypi/torchvision/0.29.2/json) and was published on the day
# torch 2.15.0, TRAIN's pin, was. Pillow at the 12.3.0 that spike trained and measured with:
# Pillow decodes every picture the model is trained on.
#
# num2words because transformers 5.27.1's `SmolVLMProcessor`, the processor
# HuggingFaceTB/SmolVLM2-500M-Video-Instruct names, raises `ImportError: Package
# `num2words` is required to run SmolVLM processor` in its `__init__` without it
# (`processing_smolvlm.py:126-129`). At the version VLA pins.
TRAIN_VISION = StageEnv(
    name="train-vision",
    requirements=(
        *TRAIN.requirements,
        "torchvision==0.29.2",
        "pillow==13.0.0",
        "num2words==0.5.14",
    ),
)

# What builds the general-text rows GPTQ calibrates on by default (`general_text`): pyarrow reads
# wikitext's parquet, which no export environment can, and huggingface-hub fetches both files at
# their pinned revisions. Both pins are VLA's, whose wheels the table has on record.
CALIBRATION_TEXT = StageEnv(
    name="calibration-text",
    requirements=("pyarrow==27.0.0", "huggingface-hub==2.8.0"),
)

# TRAIN_VISION, plus the decoder the checkpoint's own video processor reads a clip with: the
# environment `prepare` turns a row's video into frames in (`llm_video.FRAMES_SCRIPT`). Its own,
# so that TRAIN_VISION stays the environment its measured picture runs trained in.
#
# torchcodec because transformers 5.27.1 decodes a video with it and nothing else installed
# here: `fetch_videos` loads every clip through torchcodec, falling back only to torchvision's
# decoder (`video_utils.py:556-580`), which torchvision 0.29.2 no longer has. 0.17.0 is the
# version VLA pins beside the same torch 2.15.0. It "uses the version of FFmpeg you already
# have installed" (its 0.17.0 description on PyPI): the Debian package `ffmpeg` on Linux, and
# on macOS Homebrew's, whose folder its macOS wheel names as the libraries' search path
# (`LC_RPATH /opt/homebrew/opt/ffmpeg/lib` of each `libtorchcodec_core<N>.dylib`, read with
# `otool -l`).
VIDEO_FRAMES = StageEnv(
    name="video-frames",
    requirements=(*TRAIN_VISION.requirements, "torchcodec==0.17.0"),
    system_requirements=("ffmpeg",),
)

# TRAIN_VISION, plus what loads a base in 4 bits (TRAIN_QLORA's two): the environment
# `tune` trains a picture checkpoint in when its base does not fit the GPU in bfloat16,
# Gemma 4 31B's on one A100 40GB. Its own, so that TRAIN_VISION and TRAIN_QLORA stay the
# environments their measured runs trained in.
TRAIN_VISION_QLORA = StageEnv(
    name="train-vision-qlora",
    requirements=(*TRAIN_VISION.requirements, "bitsandbytes==0.51.0", "accelerate==1.16.0"),
)

# The environment `tune` trains Gemma 4 E2B on rows that carry an audio clip in, `verify`'s
# float reference for those rows runs in. The pins are TRAIN_VISION's: torchvision stays for
# audio rows because `AutoProcessor` builds `Gemma4Processor`, whose image processor imports
# it. Until TRAIN moved to torch 2.15.0 this was torch 2.9.1 beside its 2.5.1: the audio
# tower's `create_bidirectional_mask(..., and_mask_function=...)` requires torch>=2.6.
TRAIN_AUDIO = StageEnv(
    name="train-audio",
    requirements=(
        *TRAIN.requirements,
        "torchvision==0.29.2",
        "pillow==13.0.0",
        "num2words==0.5.14",
    ),
)

# EXPORT, plus torchvision: the environment `convert` exports a Gemma 4 checkpoint
# tuned on images in, with its vision encoder, and one tuned on audio clips in,
# with its audio encoder and its vision encoder (`llm_audio.EXPORT_FLAGS`). A spike outside litetune
# (2026-12-06) exported Gemma 4 E2B's audio encoder with the pins EXPORT had then; plain
# EXPORT, without torchvision, was not tried for audio. litert-torch's `image_text_to_text`
# task loads `transformers.AutoImageProcessor` for the vision export
# (`load_model` in `generative/export_hf/core/export_lib.py`). In the spike above that
# raised `ImportError: AutoImageProcessor requires the Torchvision library but it was not
# found in your environment` in EXPORT as pinned then; with torchvision 0.29.2 added and
# nothing else changed, the same command exported. 0.29.2 requires torch>=2.14.0
# (https://pypi.org/pypi/torchvision/0.29.2/json), which EXPORT leaves to
# litert-torch; that spike's EXPORT resolved torch 2.14.1.
#
# num2words for the GPTQ step of `--recipe int4`, which runs in this environment and renders
# the rows of a checkpoint `tune` trained on pictures with the checkpoint's own processor
# (`int4_gptq.picture_rows`): SmolVLM2's raises the ImportError above without it, as in
# TRAIN_VISION. At TRAIN_VISION's version.
EXPORT_VISION = StageEnv(
    name="export-vision",
    requirements=(*EXPORT.requirements, "torchvision==0.29.2", "num2words==0.5.14"),
    system_requirements=EXPORT.system_requirements,
)

# The environment `tune` fine-tunes google/embeddinggemma-2 in
# (`embedding_tune`). Its own for sentence-transformers and Pillow; torch, torchvision and
# transformers are TRAIN's and TRAIN_VISION's. The fine-tunes in MEASUREMENTS.md,
# "EmbeddingGemma 2: the graft", were trained with torch 2.9.1, torchvision 0.24.1,
# transformers 5.19.0, sentence-transformers 6.1.0 and pillow 12.3.0.
# torchvision is pinned because the measured environment had it and no run without it was made.
#
# The three after pillow are the rest of that freeze that the recipe's code
# loads through (tokenizers, huggingface_hub, safetensors), at the versions the pinned
# transformers resolves to; its other packages (numpy, scikit-learn, scipy, ...) are not pinned.
# numpy is left to the resolver. Their wheels are on record in `wheels` like the first five's.
#
# A floor comes with the pins, readable in `wheels.PUBLISHED`: torch 2.15.0 publishes
# Linux wheels as `manylinux_2_28` only and macOS wheels as `macosx_14_0_arm64` only, so
# this environment, like TRAIN, does not install on Intel macOS, on a macOS older than 14
# or on a glibc older than 2.28.
EMBED_TRAIN = StageEnv(
    name="embed-train",
    requirements=(
        "torch==2.15.0",
        "torchvision==0.29.2",
        "transformers==5.27.1",
        "sentence-transformers==6.3.0",
        "pillow==13.0.0",
        "tokenizers==0.23.3",
        "huggingface-hub==2.8.0",
        "safetensors==0.8.0",
    ),
)

# `convert litertlm --npu` (embedding_npu): LiteRT's AOT compiler with the Qualcomm plugin, on
# Linux x86-64. `apply_plugin_main` ships in ai-edge-litert's Linux x86-64 wheels; from 2.5.0 the
# Qualcomm compiler plugin does not ship in the wheel but in ai-edge-litert-sdk-qualcomm, and
# `ai_edge_litert.aot.core.common.get_resource` finds it there (it looks under the installed
# `ai_edge_litert_sdk_*` packages before the wheel's own `vendors/`).
#
# ai-edge-litert-sdk-qualcomm 2.5.0 is published as a source distribution only. Its setup.py
# downloads two things while it builds: QAIRT 2.53.0.261127 from Qualcomm's software center
# (`QAIRT_URL`) -- the QAIRT 2.53.0 flutter_edge_ai's Qualcomm NPU runs on (litertlm_dart's
# CHANGELOG, `## 0.21.0-dev.20261214`: Maven `qnn-runtime` 2.53.0) -- and the compiler plugin from
# storage.googleapis.com/litert/binaries/2.5.0/litert_prebuilts.zip, each file checked against a
# sha256 the sdist carries (`_LITERT_PREBUILTS_PIN`). The QAIRT download is trusted on TLS alone,
# and when it or its extraction fails the setup.py prints an error and carries on; it is skipped
# whenever SKIP_SDK_DOWNLOAD is non-empty. The plugin download is not checked when
# LITERT_PREBUILTS_URL names another archive and may be skipped when LITERT_PREBUILTS_OPTIONAL is
# set. So the three are cleared for the install, pip keeps no wheel it built from the sdist
# (`--no-cache-dir`; a cached one would be reused without its downloads), and the install is
# followed by a check that the plugin and the four QNN libraries it links are there and not
# empty (`installed_files`): libLiteRtCompilerPlugin_Qualcomm.so's DT_NEEDED, in both the 2.5.0
# and the 2026-12-21 nightly prebuilt (llvm-readelf -d, 2026-12-22), are libQnnHtp.so,
# libQnnIr.so, libQnnLpai.so and libQnnSystem.so. QAIRT 2.53.0.261127 has no separate HTP
# prepare library for x86-64 Linux to load (`lib/x86_64-linux-clang` holds libHtpPrepare.so, the
# same size as libQnnHtp.so, and no libQnnHtpPrepare.so; its zip listing, 2026-12-22), and the
# plugin names no such file.
# The sdist is installed from its exact file, checked against the sha256 PyPI lists for it
# (read 2026-12-22); everything else must come as a wheel (`--only-binary=:all:`).
#
# ai-edge-litert's own `npu-qualcomm` extra asks for the SDK of its own version; the SDK is pinned
# by name here so that its install can be the sdist above. The plugin dlopen()s libc++ and
# libatomic; when one is missing it loads no plugin and says only that.
NPU_SDK_SDIST_SHA256 = "5c1ae8dd930c220e9c696b97a4f5389eb23ab4b68511abfa37df37419247fdd8"
NPU_SDK_SDIST_URL = (
    "https://files.pythonhosted.org/packages/67/cd/"
    "001e84e54b9a1cfaf2c2e3b9a8d76ac79e56f493b805eaa624b8ea520a04/"
    "ai_edge_litert_sdk_qualcomm-2.5.0.tar.gz"
)
# ai-edge-litert-sdk-qualcomm's setup.py: when its download of QAIRT fails it prints the error
# and builds the package without QAIRT (2.4.1's `_download_and_extract`, 2026-12-21; 2.5.0's is
# the same). On a Linux machine one such install finished without QAIRT; the same command run
# again there installed it.
_QAIRT_DOWNLOAD = (
    "ai-edge-litert-sdk-qualcomm downloads Qualcomm's QAIRT (about 3 GB) from Qualcomm's "
    "software center while it builds, and when that download fails it builds without it. Run "
    "the command again; it builds the environment anew."
)
_NPU_SDK_PACKAGE = "lib/python3*/site-packages/ai_edge_litert_sdk_qualcomm"
_NPU_SDK_LIBS = f"{_NPU_SDK_PACKAGE}/data/lib/x86_64-linux-clang"
_NPU_SDK_VARIABLES = (
    ("SKIP_SDK_DOWNLOAD", ""),
    ("LITERT_PREBUILTS_URL", ""),
    ("LITERT_PREBUILTS_OPTIONAL", ""),
)
_NPU_SDK_QNN_FILES = (
    f"{_NPU_SDK_LIBS}/libQnnHtp.so",
    f"{_NPU_SDK_LIBS}/libQnnSystem.so",
)
_NPU_SDK_FILES = (
    *_NPU_SDK_QNN_FILES,
    f"{_NPU_SDK_LIBS}/libQnnIr.so",
    f"{_NPU_SDK_LIBS}/libQnnLpai.so",
    f"{_NPU_SDK_PACKAGE}/vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so",
)
NPU_QUALCOMM = StageEnv(
    name="npu-qualcomm",
    requirements=(
        "ai-edge-litert==2.5.0",
        "ai-edge-litert-sdk-qualcomm==2.5.0",
        "litert-lm-builder==0.21.0",
        "flatbuffers==26.12.11",
    ),
    system_requirements=("libc++1", "libatomic1"),
    install_as=(
        (
            "ai-edge-litert-sdk-qualcomm==2.5.0",
            f"ai-edge-litert-sdk-qualcomm @ {NPU_SDK_SDIST_URL}#sha256={NPU_SDK_SDIST_SHA256}",
        ),
    ),
    pip_options=(
        "--no-cache-dir",
        "--only-binary=:all:",
        "--no-binary=ai-edge-litert-sdk-qualcomm",
    ),
    provision_variables=_NPU_SDK_VARIABLES,
    installed_files=_NPU_SDK_FILES,
    installed_files_why=_QAIRT_DOWNLOAD,
)

# `convert litertlm --npu` of an LLM checkpoint (llm_npu): litert-torch's `npu_export` stage 4,
# the Qualcomm compile; stages 1-3 run in EXPORT. Its own because litert-torch 0.11.1 (EXPORT)
# requires ai-edge-litert `<2.5.0`, whose Qualcomm SDK downloads QAIRT 2.52, and the compiled file
# is for the QAIRT 2.53 of the runtime the app loads (NPU_QUALCOMM). So the compile step is
# litert-torch-nightly's, on ai-edge-litert-nightly and the Qualcomm SDK nightly of the same day:
# that SDK downloads the same QAIRT 2.53.0.261127 as NPU_QUALCOMM's, and the compiler plugin of
# that day's prebuilt archive (`litert_prebuilts_20261221.zip`), checked by sha256 as there. The
# versions are what `uv pip compile` (uv 0.13.1, 2026-12-22) resolved for Python 3.12 on
# manylinux_2_28 x86-64 from those three and the toolchain pins; the SDK is installed from its
# exact sdist. Not `--only-binary=:all:` as NPU_QUALCOMM: the export toolchain's dependency
# closure is not all wheels. Neither litert-lm nor litert-lm-builder is here:
# litert-torch-nightly and litert-quantizer-nightly require litert-lm-builder-nightly
# (`Requires-Dist`), which installs the same top-level `litert_lm_builder/` package, so a
# second builder distribution would overwrite it file by file; and the compile half imports
# litert_torch, ai_edge_litert, litert_lm_builder, transformers, flatbuffers and numpy, not the
# runtime (`_NPU_LLM_SCRIPT`).
NPU_LLM_SDK_SDIST_SHA256 = "3b77d27609d803a5263236dae7e094202d626005237fcd0a787a4dd23a5a3029"
NPU_LLM_SDK_SDIST_URL = (
    "https://files.pythonhosted.org/packages/66/7f/"
    "53b0caf46a8125486623c173c54d58147ac3177224cf331817fd645fcf89/"
    "ai_edge_litert_sdk_qualcomm_nightly-2.6.0.dev20261221.tar.gz"
)
NPU_LLM = StageEnv(
    name="npu-llm",
    requirements=(
        "litert-torch-nightly==0.12.0.dev20261221",
        "litert-lm-builder-nightly==0.22.0.dev20261221",
        "ai-edge-litert-nightly==2.6.0.dev20261221",
        "litert-quantizer-nightly==0.14.0.dev20261222",
        "litert-converter==0.7.0",
        "transformers==5.27.1",
        "numpy==2.5.5",
        "ai-edge-litert-sdk-qualcomm-nightly==2.6.0.dev20261221",
        "flatbuffers==26.12.11",
    ),
    system_requirements=("libvulkan1", "libc++1", "libatomic1"),
    install_as=(
        (
            "ai-edge-litert-sdk-qualcomm-nightly==2.6.0.dev20261221",
            "ai-edge-litert-sdk-qualcomm-nightly @ "
            f"{NPU_LLM_SDK_SDIST_URL}#sha256={NPU_LLM_SDK_SDIST_SHA256}",
        ),
    ),
    pip_options=("--no-cache-dir", "--no-binary=ai-edge-litert-sdk-qualcomm-nightly"),
    provision_variables=_NPU_SDK_VARIABLES,
    installed_files=_NPU_SDK_FILES,
    installed_files_why=_QAIRT_DOWNLOAD,
)

# `convert litertlm --npu QCS8275` of a VLA policy (vla_npu): the compiler of the LiteRT the
# policy's graph is exported with (VLA_LITERT_EXPORT) and a Linux board installs, ai-edge-litert
# 2.4.1. Its Qualcomm SDK downloads QAIRT 2.52.0.261104, the runtime the board then needs. Its own
# because NPU_QUALCOMM and NPU_LLM hold the QAIRT 2.53 of the phone apps, and the board runs
# 2.4.1's runtime. What ran on the board (2026-12-21) was a hand-edited graph; the
# file this environment compiles has not run on it. Installed as NPU_QUALCOMM is: the SDK
# from its exact sdist, checked against the sha256 PyPI lists, everything else a wheel.
NPU_VLA_SDK_SDIST_SHA256 = "de0ad35575240037b3bc1acec620b89de4808e68a64f49450aac22e2df87dbc3"
NPU_VLA_SDK_SDIST_URL = (
    "https://files.pythonhosted.org/packages/6f/2c/"
    "b0f62900e1d7e48426f02ce48210db7308893da693bfbe39ce978272948b/"
    "ai_edge_litert_sdk_qualcomm-2.4.1.tar.gz"
)
NPU_VLA = StageEnv(
    name="npu-vla",
    requirements=(
        "ai-edge-litert==2.4.1",
        "ai-edge-litert-sdk-qualcomm==2.4.1",
        "flatbuffers==25.12.19",
        "numpy==2.2.6",
    ),
    system_requirements=NPU_QUALCOMM.system_requirements,
    install_as=(
        (
            "ai-edge-litert-sdk-qualcomm==2.4.1",
            "ai-edge-litert-sdk-qualcomm @ "
            f"{NPU_VLA_SDK_SDIST_URL}#sha256={NPU_VLA_SDK_SDIST_SHA256}",
        ),
    ),
    pip_options=(
        "--no-cache-dir",
        "--only-binary=:all:",
        "--no-binary=ai-edge-litert-sdk-qualcomm",
    ),
    provision_variables=(("SKIP_SDK_DOWNLOAD", ""),),
    # 2.4.1's compiler plugin ships in ai-edge-litert's wheel, not in its SDK, and what that
    # plugin links was not read here, so only the two QNN libraries are checked.
    installed_files=_NPU_SDK_QNN_FILES,
    installed_files_why=_QAIRT_DOWNLOAD,
)

# The first half of `--npu` for a VLA policy on a host that cannot compile (`vla_npu`, phase
# "prepare"): the graph rewrites, the recipes and their CPU checks, which need ai-edge-litert's
# interpreter and schema and nothing of the Qualcomm SDK. NPU_VLA's pins without the SDK; the
# compile half runs in NPU_VLA in a Linux x86-64 container (`container`).
NPU_VLA_HOST = StageEnv(
    name="npu-vla-host",
    requirements=tuple(r for r in NPU_VLA.requirements if not r.startswith("ai-edge-litert-sdk")),
)

# The environment `convert` writes an EmbeddingGemma 2 file in (`embedding_export`): the graft,
# the towers, Google's file fetched, an image checkpoint's splice, and an Intel NPU compile's
# cut and pack (`npu_intel`). Its own, without EXPORT's litert-torch, because litert-torch
# requires litert-converter, which publishes no Windows wheel (`wheels`), and the Intel compile
# runs on Windows x86-64 (it needs no NPU). Nothing here imports litert-torch: the scripts
# import numpy, huggingface_hub and litert_lm_builder, and the Intel cut ai_edge_litert's
# schema and flatbuffers. The versions are the ones EXPORT resolved to for those packages
# (`pip freeze` of its environment on this project's Mac, 2026-12-04); on one banking77 text
# checkpoint (2026-12-04) the int8 and int4 files written here equalled EXPORT's section by
# section, the headers differing only in the uuid and creation_timestamp litert-lm-builder
# stamps on every pack. litert-lm-builder moved from 0.18.0 to EXPORT's 0.21.0 on 2026-12-20,
# and absl-py, which both builders require (`Requires-Dist`) unbounded, is now pinned: on one
# banking77 checkpoint tuned that day, five of the six sections of the int8 and int4 files were
# byte for byte 0.18.0's, the metadata differing in the min_runtime_version 0.21.0 stamps on a
# bundle with TFLiteWeights sections, and LiteRT-LM 0.20.0 gave bit-identical embeddings of 40
# texts for both (measurements/2026-12-20-llm-stack-update). numpy moved from 2.0.2, which has
# no wheel for Python 3.13 or later, to 2.5.5 on 2026-12-22, which has them for 3.12 to 3.14 and
# none below 3.12 (`wheels`). protobuf
# is pinned because litert_lm_builder serialises the metadata with it. ai-edge-litert 2.3.0
# rather than EXPORT's version: its schema module, which writes the Intel cut, is byte for byte
# the one ai-edge-litert 2.5.0 in the Intel compile environment (`NPU_INTEL`) reads it with
# (`schema_py_generated.py` of both win_amd64 cp312 wheels, compared 2026-12-22).
EMBED_EXPORT = StageEnv(
    name="embed-export",
    requirements=(
        "litert-lm-builder==0.21.0",
        "absl-py==2.5.1",
        "numpy==2.5.5",
        "huggingface-hub==2.8.0",
        "protobuf==7.37.1",
        "flatbuffers==26.12.11",
        "ai-edge-litert==2.3.0",
    ),
)

# `convert litertlm --npu PTL|LNL` (npu_intel): LiteRT's AOT compiler with the Intel OpenVINO
# plugin, on the Windows x86-64 machine litetune runs on. The versions are what `uv pip compile`
# (uv 0.13.1, 2026-12-22) resolved for Python 3.12 on x86_64-pc-windows-msvc from
# ai-edge-litert 2.5.0, ai-edge-litert-sdk-intel 2.5.0 and the other names of the environment
# unpinned; colorama is tqdm's on Windows (its `platform_system == "Windows"` requirement).
# backports-strenum stays at 1.2.8 where uv picked 1.3.1: 1.3.1 declares
# `Requires-Python >=3.8.6,<3.11`, an upper bound uv ignores and pip does not, so pip would find
# no backports-strenum 1.3.1 for Python 3.12 (PyPI, 2026-12-22); 1.2.8 declares <4.0.0.
# openvino is 2026.5.0, not PyPI's later 2026.5.1, because the SDK requires exactly that version
# (`Requires-Dist: openvino==2026.5.0`). numpy 2.5.5 is EMBED_EXPORT's and has no wheel below
# Python 3.12 (`wheels`): the Intel convert, which needs both environments, installs on Python
# 3.12 to 3.14. This environment has not compiled for an Intel NPU yet: the compiles measured in
# MEASUREMENTS.md (2026-11-01) ran on ai-edge-litert 2.3.0, its Intel SDK 2.3.0 and OpenVINO
# 2026.3.1.
#
# ai-edge-litert-sdk-intel 2.5.0 is published as a source distribution only. Its setup.py
# downloads two things while it builds: OpenVINO 2026.5.0.23836's Windows archive
# (storage.openvinotoolkit.org, trusted on TLS alone), from which it copies the two NPU compiler
# DLLs the openvino wheel lacks into its `data` directory, and from 2.5.0 the Intel compiler
# plugin and dispatch library, which ai-edge-litert's Windows wheel no longer carries (2.3.0's
# held vendors/intel_openvino/compiler/LiteRtCompilerPlugin.dll, 2.5.0's no vendors/ file;
# their file lists, 2026-12-22), from
# storage.googleapis.com/litert/binaries/2.5.0/litert_prebuilts.zip, each checked against a
# sha256 the sdist carries (`_LITERT_PREBUILTS_PIN`). `ai_edge_litert.aot.core.common.get_resource`
# finds the plugin under the installed `ai_edge_litert_sdk_*` packages before the wheel's own
# `vendors/`. When the OpenVINO download or its extraction fails the setup.py prints an error and
# builds without the DLLs; it skips that download when SKIP_SDK_DOWNLOAD is set, and takes
# another archive when LITERT_OV_OS_ID names one. The plugin download is not checked when
# LITERT_PREBUILTS_URL names another archive and may be skipped when LITERT_PREBUILTS_OPTIONAL is
# set. So the four are cleared for the install, pip keeps no wheel it built (`--no-cache-dir`),
# the two DLLs, the plugin and the dispatch library must be there and not empty afterwards
# (`installed_files`), and the compile compares the DLLs' sha256 with `npu_intel.NPU_COMPILER_DLLS`
# before it compiles anything. The plugin links openvino.dll and
# openvino_tensorflow_lite_frontend.dll, which the openvino wheel holds (its PE import table,
# 2026-12-22). The sdist is installed from its exact file, checked against the sha256 PyPI lists
# for it (read 2026-12-22); everything else must come as a wheel.
INTEL_SDK_SDIST_SHA256 = "c241df9ebe1079426ea00d8b2c6d12d6cb0f93493e5b6382c552af5237b89d30"
INTEL_SDK_SDIST_URL = (
    "https://files.pythonhosted.org/packages/87/59/"
    "7dd2016505972c024258cecb5fcffa4e54085bd389092005c681715f0dcf/"
    "ai_edge_litert_sdk_intel-2.5.0.tar.gz"
)
_INTEL_SDK_PACKAGE = "Lib/site-packages/ai_edge_litert_sdk_intel"
_INTEL_SDK_DATA = f"{_INTEL_SDK_PACKAGE}/data"
_INTEL_SDK_VENDOR = f"{_INTEL_SDK_PACKAGE}/vendors/intel_openvino"
NPU_INTEL = StageEnv(
    name="npu-intel",
    requirements=(
        "ai-edge-litert==2.5.0",
        "ai-edge-litert-sdk-intel==2.5.0",
        "openvino==2026.5.0",
        "openvino-telemetry==2026.5.1",
        "flatbuffers==26.12.11",
        "numpy==2.5.5",
        "ml-dtypes==0.7.0",
        "protobuf==7.37.1",
        "backports-strenum==1.2.8",
        "tqdm==4.70.2",
        "colorama==0.4.6",
        "typing-extensions==4.16.0",
    ),
    install_as=(
        (
            "ai-edge-litert-sdk-intel==2.5.0",
            f"ai-edge-litert-sdk-intel @ {INTEL_SDK_SDIST_URL}#sha256={INTEL_SDK_SDIST_SHA256}",
        ),
    ),
    pip_options=(
        "--no-cache-dir",
        "--only-binary=:all:",
        "--no-binary=ai-edge-litert-sdk-intel",
    ),
    provision_variables=(
        ("SKIP_SDK_DOWNLOAD", ""),
        ("LITERT_OV_OS_ID", ""),
        ("LITERT_PREBUILTS_URL", ""),
        ("LITERT_PREBUILTS_OPTIONAL", ""),
    ),
    installed_files=(
        f"{_INTEL_SDK_DATA}/openvino_intel_npu_compiler.dll",
        f"{_INTEL_SDK_DATA}/openvino_intel_npu_compiler_loader.dll",
        f"{_INTEL_SDK_VENDOR}/compiler/LiteRtCompilerPlugin_IntelOpenvino.dll",
        f"{_INTEL_SDK_VENDOR}/dispatch/LiteRtDispatch_IntelOpenvino.dll",
    ),
)

# `verify` of a folder `convert onnx` wrote (`onnx_verify`): onnxruntime-genai's
# Python runtime on the CPU. 0.20.0 and onnxruntime 1.32.0 are the versions flutter_edge_ai's
# ONNX package builds against (flutter_edge_ai_onnx's hook/build.dart, read 2026-12-06). The
# generated ids are decoded in TRAIN, by the reference's own call, so nothing here decodes.
# numpy 2.4.6 is what `uv pip compile` resolved for these pins on Python 3.11 (2026-12-06; on
# 3.12 it picks 2.5.5, which has no cp311 wheel), so the environment installs where onnxruntime
# does, by `wheels`.
ONNX_RUNTIME = StageEnv(
    name="onnx-runtime",
    requirements=(
        "onnxruntime-genai==0.20.0",
        "onnxruntime==1.32.0",
        "numpy==2.5.5",
    ),
)

# `verify --backend gpu` of a folder built for onnxruntime's CUDA execution provider
# (`convert onnx`'s `cuda-*` folders). onnxruntime-genai-cuda and onnxruntime-gpu are the CUDA
# builds of the two above; both publish wheels for Linux x86-64 and aarch64 and Windows x86-64,
# none for macOS, and onnxruntime-gpu none for Windows ARM64 either (PyPI, 2026-12-08;
# `wheels`). onnxruntime-gpu 1.32.0 loads CUDA 13 and cuDNN 9 from the nvidia-* wheels its
# `cuda` and `cudnn` extras name; they are pinned here at what
# `pip install "onnxruntime-gpu[cuda,cudnn]==1.32.0"` resolved on Linux x86-64 with an NVIDIA L4
# on 2026-12-08, with nvidia-cublas and nvidia-nvjitlink, which nvidia-cudnn-cu13 and
# nvidia-cufft pull in. On Linux their library folders go on LD_LIBRARY_PATH
# (`onnx_verify.cuda_library_path`): without it the runtime stopped with `libcublasLt.so.13:
# cannot open shared object file` (2026-12-08).
ONNX_RUNTIME_CUDA = StageEnv(
    name="onnx-runtime-cuda",
    requirements=(
        "onnxruntime-genai-cuda==0.20.0",
        "onnxruntime-gpu==1.32.0",
        "numpy==2.5.5",
        "nvidia-cuda-runtime==13.5.76",
        "nvidia-cuda-nvrtc==13.5.79",
        "nvidia-cublas==13.11.0.59",
        "nvidia-cudnn-cu13==9.29.0.40",
        "nvidia-cufft==12.5.0.65",
        "nvidia-curand==10.4.5.76",
        "nvidia-nvjitlink==13.5.79",
    ),
)

# `verify --backend gpu` of a folder built for the WebGPU execution provider (`webgpu-*`).
# onnxruntime 1.32.0's own wheels carry no WebGPU provider ("WebGPU execution provider is not
# supported in this build", macOS, 2026-12-08), and onnxruntime-webgpu stops at 1.27.0, which
# onnxruntime-genai 0.20.0 asks for an API it lacks and whose GroupQueryAttention schema rejects
# the graphs builder 0.20.0 writes (macOS, 2026-12-08, the lora_project tree's
# measurements/2026-12-08-onnx-accel/mac/ort-webgpu-1.27.log). onnxruntime-ep-webgpu is
# the provider as a plugin library, registered at run time
# (`og.register_execution_provider_library`); its README asks for onnxruntime 1.24.4 or later and
# lists Windows x64 and ARM64, Linux x86-64 and aarch64 (which need a system Vulkan loader) and
# macOS arm64. Run with exactly these pins on an M5 Pro Mac and on Linux x86-64 with an NVIDIA
# Tesla T4 through Vulkan (2026-12-08, MEASUREMENTS.md, "ONNX folders per execution provider").
ONNX_RUNTIME_WEBGPU = StageEnv(
    name="onnx-runtime-webgpu",
    requirements=(
        *ONNX_RUNTIME.requirements,
        "onnxruntime-ep-webgpu==0.6.0",
    ),
)

# `convert onnx` (`onnx_convert`): onnxruntime-genai's model builder, and the runtime
# its probe loads the result with. torch, transformers, onnx, onnx-ir and onnxscript at the
# versions the builder was first run with (2026-12-06). Provisioned from exactly these pins, it
# built a gemma-3-270m-it and a Qwen2.5-0.5B-Instruct tuned by litetune at fp32 and int8, and
# Qwen/Qwen3-0.6B at fp32 (2026-12-06).
ONNX_EXPORT = StageEnv(
    name="onnx-export",
    requirements=(
        *ONNX_RUNTIME.requirements,
        "torch==2.16.0",
        "transformers==5.27.1",
        "onnx==1.24.0",
        "onnx-ir==1.2.0",
        "onnxscript==0.7.2",
    ),
)

# `convert onnx` of a family mobius builds (`onnx_convert`, `onnx_mobius`: Gemma 4): Microsoft's
# mobius exporter at its v0.2.0 tag, the runtime the probe and the media check load the folder
# with, onnxruntime's quantizer for int8 and int4, and torchvision and Pillow for transformers'
# Gemma4Processor, which the media check compares the runtime's processor with. Its own, so that
# ONNX_EXPORT stays the environment its measured families were built in. These are the versions
# the folders in MEASUREMENTS.md, *Gemma 4 and Nemotron 3.5 Bolt tuned on pictures and audio
# clips*, were built with: torch 2.15.0 there, not ONNX_EXPORT's
# 2.16.0, which was not run with mobius. mobius-onnx 0.2.0 is not on PyPI (its releases stop at
# 0.1.0, read 2026-12-24): its tag's commit archive is installed, checked by sha256 as the NPU
# source distributions are (`MOBIUS_ARCHIVE_URL`, `MOBIUS_ARCHIVE_SHA256`), and the pin's wheel
# table entry says so (`wheels.OFF_PYPI`). Its requirements (pyproject.toml at that commit) are
# each pinned here: huggingface_hub, ml_dtypes, numpy, onnx_ir, onnx-shape-inference,
# onnxscript, rfc8785, safetensors, torch, tqdm and transformers.
MOBIUS_ARCHIVE_URL = (
    "https://github.com/onnxruntime/mobius/archive/fe7043a1356da535963822fda1a74f6e37046ba6.tar.gz"
)
# sha256 of that archive as GitHub served it on 2026-12-24 (41,442,712 bytes); its
# src/mobius/__init__.py says __version__ "0.2.0".
MOBIUS_ARCHIVE_SHA256 = "e381c8da5c51fbdcce29398171032fa5db69cc22746344bd8759d5e57b762ea9"
ONNX_MOBIUS = StageEnv(
    name="onnx-mobius",
    requirements=(
        *ONNX_RUNTIME.requirements,
        "torch==2.15.0",
        "torchvision==0.29.2",
        "pillow==13.0.0",
        "transformers==5.27.1",
        "onnx==1.24.0",
        "onnx-ir==1.2.0",
        "onnxscript==0.7.2",
        "onnx-shape-inference==0.4.6",
        "ml-dtypes==0.7.0",
        "rfc8785==0.1.4",
        "safetensors==0.8.0",
        "huggingface-hub==2.8.0",
        "tqdm==4.70.2",
        "mobius-onnx==0.2.0",
    ),
    install_as=(
        (
            "mobius-onnx==0.2.0",
            f"mobius-onnx @ {MOBIUS_ARCHIVE_URL}#sha256={MOBIUS_ARCHIVE_SHA256}",
        ),
    ),
)

# The VLA direction (docs/notes/vla.md): LeRobot 0.7.1 with SmolVLA, LoRA and its dataset
# reader, and the ONNX exporter and runtime `convert onnx` and offline `verify` use. Used by
# `prepare` (the dataset's metadata), `tune` (`lerobot-train`), `convert` and offline `verify`.
#
# One resolved set: `uv pip compile` (uv 0.13.1, 2026-12-08) of
# `lerobot[smolvla,peft,dataset]==0.7.0 onnx==1.23.2 onnxscript==0.7.2 onnxruntime==1.32.0
# torch==2.15.0` for Python 3.12 on macOS 14 arm64 and on manylinux_2_28 x86-64. The two
# resolutions agree on every package they share; Linux adds torch's CUDA wheels and triton.
# Pinned here: what litetune's VLA scripts import or hand data through (lerobot, torch,
# torchvision, torchcodec and av for video frames, transformers, tokenizers, safetensors, peft,
# accelerate, num2words, huggingface-hub, datasets, pyarrow, pandas, numpy, draccus for
# `lerobot-train`'s config, pillow, onnx, onnx-ir, onnxscript, onnxruntime), at the versions that
# resolution chose; the rest of the closure is left to pip. The `dataset` extra is what brings
# datasets, pyarrow, pandas and torchcodec (lerobot 0.7.0's `requires_dist`, PyPI's JSON API);
# `smolvla` and `peft` alone do not. torch, transformers, onnx, onnx-ir, onnxscript and
# onnxruntime are the versions the 2026-12-08 SmolVLA export was measured with
# (measurements/2026-12-08-vla-smolvla; the probe environment's dist-info). numpy 2.2.6 is
# the last one lerobot 0.7.0's `numpy<2.3.0` took, not ONNX_RUNTIME's 2.4.6.
#
# Moved on 2026-12-20 to lerobot 0.7.1 and ai-edge-litert 2.4.1, every other pin held: `uv pip
# compile` (uv 0.13.1) for Python 3.12 on macOS 14 arm64 and manylinux_2_28 x86-64, the two
# agreeing on every package they share. Not ai-edge-litert 2.5.0: litert-torch 0.11.1
# (VLA_LITERT_EXPORT) requires `<2.5.0`, and a file is verified by the runtime it was exported with.
#
# lerobot 0.7.1 is `py3-none-any` with `requires_python >=3.12` (PyPI's JSON API), which the
# wheel table cannot see; hence the floor. LeRobot decodes video with torchcodec where it has a
# wheel (`lerobot/datasets/video_utils.py`, 0.7.0), and torchcodec "uses the version of FFmpeg
# you already have installed" (its 0.17.0 description on PyPI): on Linux that is the system's
# ffmpeg.
VLA = StageEnv(
    name="vla",
    requirements=(
        "lerobot[smolvla,peft,dataset]==0.7.1",
        "torch==2.15.0",
        "torchvision==0.29.2",
        "torchcodec==0.17.0",
        "av==15.1.0",
        "transformers==5.22.2",
        "tokenizers==0.23.3",
        "safetensors==0.8.0",
        "peft==0.22.0",
        "accelerate==1.16.0",
        "num2words==0.5.14",
        "huggingface-hub==2.8.0",
        "datasets==5.2.0",
        "pyarrow==27.0.0",
        "pandas==3.1.2",
        "numpy==2.5.5",
        "draccus==0.11.6",
        "pillow==13.0.0",
        "onnx==1.24.0",
        "onnx-ir==1.2.0",
        "onnxscript==0.7.2",
        "onnxruntime==1.32.0",
        # The LiteRT runtime `verify` serves a `convert litertlm` VLA folder with (`vla_verify`).
        # Added to the same `uv pip compile` inputs (uv 0.13.1, 2026-12-09, Python 3.12, macOS 14
        # arm64 and manylinux_2_28 x86-64, and VLA_SIM's on Linux): it
        # co-resolves, moving no pin above and adding only backports-strenum. 2.4.1, the
        # version VLA_LITERT_EXPORT checks the converted policy with (litert-torch 0.11.1
        # requires `>=2.4.1,<2.5.0`): the same inputs compiled again with it (uv 0.13.1,
        # 2026-12-20, Python 3.12, macOS 14 arm64, manylinux_2_28 x86-64, Windows x86-64)
        # moved no other pin.
        "ai-edge-litert==2.4.1",
    ),
    system_requirements=("ffmpeg",),
    python_floor=(3, 12),
)

# `convert litertlm` of a VLA policy (`vla_litert.run_vla_litert_export`): SmolVLA's
# `sample_actions` through litert-torch into one .tflite, quantized by litert-quantizer, and run
# with ai-edge-litert's CompiledModel for parity. Its own environment because of torch: litert-torch
# 0.11.1 requires `ai-edge-litert[model-utils]>=2.4.1,<2.5.0`, whose `xdsl==0.28.0` requires
# `typing-extensions<4.13`, and torch 2.15.0, which VLA pins, requires `>=4.13.0`, so the two do
# not resolve together (uv 0.13.1, 2026-12-20); torch 2.14.1 does. jax and jaxlib are pinned
# because litert-torch requires jax unpinned: with litert-torch 0.10.0 the conversion stopped under
# jax 0.12.1 on `vhlo.fma_v1` (lowered from the exact GELU, 2026-12-09); with 0.11.1 it converts.
# litert-quantizer 0.12.0, litert-converter 0.6.0 and ai-edge-litert 2.4.1 are what
# litert-torch 0.11.1's `==0.12.*`,
# `==0.6.*` and `>=2.4.1,<2.5.0` resolved to; pinned so none floats. Resolved with `uv pip compile`
# (uv 0.13.1, 2026-12-20) of `lerobot[smolvla,dataset]==0.7.0 torch==2.14.1 torchvision==0.29.2
# transformers==5.22.2 huggingface-hub==2.6.0 litert-torch==0.11.1 ai-edge-litert litert-quantizer
# litert-converter jax==0.11.2 jaxlib==0.11.2` for Python 3.12 on macOS 14 arm64 and on
# manylinux_2_28 x86-64: both chose every version pinned below. lerobot 0.7.0 asks for
# `torch>=2.7,<2.16.0`. Pinned here: what the export script imports or hands data through, at
# those versions. On lerobot/smolvla_libero (2026-12-20, this project's Mac) the float graph
# converted with these versions ran within max |Δ| 4.6e-6 of torch, against 8.1e-6 with
# litert-torch 0.10.0, and the int8 graph's quantized constants were the same. litert-converter
# 0.6.0 publishes wheels for macOS arm64 and Linux x86-64 only, and jaxlib 0.12.1 for CPython
# 3.12 and later; `wheels` refuses other hosts by that.
#
# LeRobot's `dataset` extra, for the frames int4's GPTQ step calibrates on (`vla_litert`, "int4
# by GPTQ"): the same inputs compiled again with the extra and with every pin above held (uv
# 0.13.1, 2026-12-13, Python 3.12, macOS 14 arm64 and manylinux_2_28 x86-64) moved none of them
# and chose datasets 5.2.0, pyarrow 26.0.1, pandas 2.3.3, torchcodec 0.17.0 and av 15.1.0 on both,
# the versions VLA pins. torchcodec 0.17 supports torch >= 2.11 (its README's compatibility
# table). The step decodes with PyAV, whose wheel carries its own FFmpeg with AV1 decoders
# (dav1d, libaom), so this environment needs no system FFmpeg.
#
# Then moved to lerobot 0.7.1 and jax and jaxlib 0.12.1: every pin here compiled together (uv,
# 2026-12-21, Python 3.12, the same two hosts).
VLA_LITERT_EXPORT = StageEnv(
    name="vla-litert-export",
    requirements=(
        "lerobot[smolvla,dataset]==0.7.1",
        "torch==2.14.1",
        "torchvision==0.29.2",
        "transformers==5.22.2",
        "tokenizers==0.23.3",
        "safetensors==0.8.0",
        "accelerate==1.16.0",
        "num2words==0.5.14",
        "huggingface-hub==2.8.0",
        "numpy==2.5.5",
        "draccus==0.11.6",
        "pillow==13.0.0",
        "datasets==5.2.0",
        "pyarrow==27.0.0",
        "pandas==3.1.2",
        "torchcodec==0.17.0",
        "av==15.1.0",
        "litert-torch==0.11.1",
        "litert-converter==0.6.0",
        "ai-edge-litert==2.4.1",
        "litert-quantizer==0.12.0",
        "jax==0.12.2",
        "jaxlib==0.12.2",
    ),
    python_floor=(3, 12),
)

# GR00T N1.7 (LeRobot policy `groot`, docs/notes/vla.md "GR00T N1.7"): `convert litertlm`
# (`vla_groot.run_groot_litert_export`), offline `verify` of its LiteRT folder and `tune`. One
# environment for the three because the export needs litert-torch, whose dependencies do not
# resolve with torch 2.15.0 (VLA_LITERT_EXPORT says why), and the reference `verify` compares
# against must be the same LeRobot code.
# Not VLA_LITERT_EXPORT with an extra: lerobot 0.7.0's `groot` extra asks for
# `diffusers>=0.38.0,<0.40.0`, and diffusers 0.38/0.39 require `huggingface-hub<2.0`, where VLA and
# VLA_LITERT_EXPORT pin 2.6.0; adding it there would move SmolVLA's pins. Resolved with
# `uv pip compile` (uv 0.13.1, 2026-12-11) of `lerobot[groot]==0.7.0` and VLA_LITERT_EXPORT's pins
# but huggingface-hub, for Python 3.12 on macOS 14 arm64 and on manylinux_2_28 x86-64: it chose
# huggingface-hub 1.33.0, diffusers 0.39.0 and dm-tree 0.1.10, and VLA_LITERT_EXPORT's versions for
# every other package both pin. Compiled again with litert-torch 0.11.1 and its converter,
# quantizer and runtime unpinned (uv 0.13.1, 2026-12-20, the same two hosts), it chose the
# versions below. Pinned here: what the GR00T scripts import or hand data through
# (lerobot, torch, transformers, diffusers for the action head's attention, dm-tree for
# `GR00TN17.prepare_input`, the dataset reader, the converter, quantizer and runtime). Moved with
# VLA_LITERT_EXPORT on 2026-12-20, to the same versions.
VLA_GROOT = StageEnv(
    name="vla-groot",
    requirements=(
        "lerobot[groot]==0.7.1",
        "torch==2.14.1",
        "torchvision==0.29.2",
        "torchcodec==0.17.0",
        "av==15.1.0",
        "transformers==5.22.2",
        "tokenizers==0.23.3",
        "safetensors==0.8.0",
        "peft==0.22.0",
        "accelerate==1.16.0",
        "huggingface-hub==1.33.0",
        "datasets==5.2.0",
        "pyarrow==27.0.0",
        "pandas==3.1.2",
        "numpy==2.5.5",
        "draccus==0.11.6",
        "pillow==13.0.0",
        "diffusers==0.39.0",
        "dm-tree==0.1.10",
        "litert-torch==0.11.1",
        "litert-converter==0.6.0",
        "ai-edge-litert==2.4.1",
        "litert-quantizer==0.12.0",
        "jax==0.12.2",
        "jaxlib==0.12.2",
        # `convert onnx` of a GR00T policy and `verify` of its ONNX folder (`vla_groot_onnx`):
        # the exporter and runtime at VLA's versions. These requirements with them resolved with
        # every pin above held (2026-12-17, Python 3.12: installed by uv on macOS arm64, where the
        # export ran with torch 2.14.1's dynamo exporter; `uv pip compile` for manylinux_2_28
        # x86-64, for these and for VLA_GROOT_SIM's).
        "onnx==1.24.0",
        "onnx-ir==1.2.0",
        "onnxscript==0.7.2",
        "onnxruntime==1.32.0",
    ),
    system_requirements=("ffmpeg",),
    python_floor=(3, 12),
)

# Closed-loop `verify` in LIBERO: VLA's pins with LeRobot's `libero` extra. Resolved as VLA was,
# with `libero` added to the extras, for Python 3.12 on manylinux_2_28 x86-64 (uv 0.13.1,
# 2026-12-08): the same versions for every package VLA pins, plus hf-libero 0.1.5, mujoco 3.8.1
# and scipy 1.18.1, pinned here. LIBERO is Linux-only (LeRobot's docs/source/libero.mdx:40, and
# `sys_platform == "linux"` on hf-libero in lerobot 0.7.0's `libero` extra). Built on Linux x86-64
# only: hf-libero 0.1.5 requires bddl==1.0.1 exactly, a source distribution only, and `wheels`
# records its source build for Linux x86-64, the platform the closed loop was run on (a cloud VM,
# 2026-12-08). The system packages are a subset of what that VM installed: libgl1 is the one shown
# to be needed (without it the import fails on libGL.so.1), and libosmesa6 is the software
# renderer the closed loop falls back to where EGL cannot open a display (measured there:
# robosuite's "Cannot initialize a EGL device display" with MUJOCO_GL=egl as a non-root user).
#
# Moved on 2026-12-20 to hf-libero 0.1.6, which requires `mujoco<3.4.0`: from MuJoCo 3.4.0 on,
# stored start states settle differently in seven tasks, three of libero_spatial and four of
# libero_10 (measured in huggingface/lerobot#4390, 3.8.1 against 3.3.7). 3.3.7 is the newest it
# takes.
VLA_SIM = StageEnv(
    name="vla-sim",
    requirements=(
        "lerobot[smolvla,peft,dataset,libero]==0.7.1",
        *VLA.requirements[1:],
        "hf-libero==0.1.6",
        "mujoco==3.3.7",
        "scipy==1.18.1",
    ),
    system_requirements=("libegl1", "libgl1", "libosmesa6", "libglib2.0-0", "ffmpeg"),
    python_floor=(3, 12),
    only_on=(wheels.linux_x86_64, "Linux x86-64"),
    # aarch64 in a container only: built in a linux/arm64 container on a Mac on 2026-12-28 with
    # these pins, and one LIBERO episode (libero_spatial task 0) ran there to success.
    container_on=(wheels.linux_x86_64_or_aarch64, "Linux x86-64 or aarch64"),
)

# Closed-loop `verify` of a GR00T LiteRT folder in LIBERO: VLA_GROOT's pins with LeRobot's `libero`
# extra and VLA_SIM's simulator pins. `uv pip compile` (uv 0.13.1, 2026-12-11) of exactly these
# requirements for Python 3.12 on manylinux_2_28 x86-64 resolved (robosuite 1.4.0, bddl 1.0.1).
# Built and run on Linux x86-64 (2026-12-11; docs/notes/vla.md, GR00T N1.7).
VLA_GROOT_SIM = StageEnv(
    name="vla-groot-sim",
    requirements=(
        "lerobot[groot,libero]==0.7.1",
        *VLA_GROOT.requirements[1:],
        "hf-libero==0.1.6",
        "mujoco==3.3.7",
        "scipy==1.18.1",
    ),
    system_requirements=VLA_SIM.system_requirements,
    python_floor=(3, 12),
    only_on=(wheels.linux_x86_64, "Linux x86-64"),
)

# π0.5 (LeRobot policy `pi05`, docs/notes/vla.md "π0.5"): `convert litertlm` (`vla_pi05`),
# `convert onnx` (`vla_pi05_onnx`), offline `verify` of either folder and `tune`. One environment
# for all of them, as VLA_GROOT is, because the export needs litert-torch (torch 2.14.1,
# VLA_LITERT_EXPORT says why) and the reference `verify` compares against must be the same
# LeRobot code. LeRobot 0.7.1's `pi` extra adds transformers, scipy and sentencepiece (its wheel's
# METADATA). Resolved with `uv pip compile` (uv 0.13.1, 2026-12-24) of `lerobot[pi,peft,dataset]
# ==0.7.1`, VLA_LITERT_EXPORT's pins, peft and VLA's ONNX exporter and runtime, for Python 3.12
# on macOS 14 arm64 and on manylinux_2_28 x86-64: the two agree on every package they share
# (Linux adds torch's CUDA wheels and triton), and chose scipy 1.18.1 and sentencepiece 0.2.3,
# pinned here with the rest.
VLA_PI05 = StageEnv(
    name="vla-pi05",
    requirements=(
        "lerobot[pi,peft,dataset]==0.7.1",
        *VLA_LITERT_EXPORT.requirements[1:],
        "peft==0.22.0",
        "scipy==1.18.1",
        "sentencepiece==0.2.3",
        "onnx==1.24.0",
        "onnx-ir==1.2.0",
        "onnxscript==0.7.2",
        "onnxruntime==1.32.0",
        # `verify --backend gpu` of an ONNX folder off Linux: the WebGPU execution provider as
        # a plugin library (ONNX_RUNTIME_WEBGPU), registered by the candidate at run time.
        "onnxruntime-ep-webgpu==0.6.0",
    ),
    system_requirements=("ffmpeg",),
    python_floor=(3, 12),
)


def _on_cuda(requirements: tuple[str, ...]) -> tuple[str, ...]:
    """`requirements` with onnxruntime's CPU wheel swapped for onnxruntime-gpu at the same
    version: the two install the same `onnxruntime` package and cannot share an environment."""
    swapped = tuple(
        "onnxruntime-gpu==1.32.0" if r == "onnxruntime==1.32.0" else r for r in requirements
    )
    if swapped == requirements:
        raise ValueError("no onnxruntime==1.32.0 among the requirements to swap")
    return swapped


# `verify --backend gpu` of a π0.5 ONNX folder on Linux, on onnxruntime's CUDA execution
# provider: VLA_PI05 with onnxruntime-gpu. No nvidia-* pins of its own: torch 2.14.1 pins the
# CUDA 13 and cuDNN 9 wheels (nvidia-cudnn-cu13 9.24.0.43), and ONNX_RUNTIME_CUDA's cuDNN pin
# conflicts with it. `uv pip compile` (uv 0.13.1, 2026-12-26) of exactly these requirements for
# Python 3.12 on manylinux_2_28 x86-64 resolved, and it ran the four recipes on an NVIDIA L4
# (MEASUREMENTS.md, *π0.5 on Linux*).
VLA_PI05_CUDA = StageEnv(
    name="vla-pi05-cuda",
    requirements=_on_cuda(VLA_PI05.requirements),
    system_requirements=VLA_PI05.system_requirements,
    python_floor=(3, 12),
    only_on=(wheels.linux_x86_64, "Linux x86-64"),
)

# Closed-loop `verify` of a π0.5 folder in LIBERO: VLA_PI05's pins with LeRobot's `libero` extra
# and VLA_SIM's simulator pins. `uv pip compile` (uv 0.13.1, 2026-12-24) of these requirements
# for Python 3.12 on manylinux_2_28 x86-64 resolved (robosuite 1.4.0, bddl 1.0.1), and again with
# onnxruntime-ep-webgpu 0.6.0 among them (2026-12-26).
VLA_PI05_SIM = StageEnv(
    name="vla-pi05-sim",
    requirements=(
        "lerobot[pi,peft,dataset,libero]==0.7.1",
        *VLA_PI05.requirements[1:],
        "hf-libero==0.1.6",
        "mujoco==3.3.7",
    ),
    system_requirements=VLA_SIM.system_requirements,
    python_floor=(3, 12),
    only_on=(wheels.linux_x86_64, "Linux x86-64"),
)

# The closed loop of a π0.5 ONNX folder on onnxruntime's CUDA execution provider: VLA_PI05_SIM
# with onnxruntime-gpu, as VLA_PI05_CUDA. `uv pip compile` (uv 0.13.1, 2026-12-26) of exactly
# these requirements for Python 3.12 on manylinux_2_28 x86-64 resolved.
VLA_PI05_SIM_CUDA = StageEnv(
    name="vla-pi05-sim-cuda",
    requirements=_on_cuda(VLA_PI05_SIM.requirements),
    system_requirements=VLA_PI05_SIM.system_requirements,
    python_floor=(3, 12),
    only_on=(wheels.linux_x86_64, "Linux x86-64"),
)
