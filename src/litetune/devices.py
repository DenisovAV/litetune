"""What the parent decides around a stage's device, before the stage starts.

`envs.resolve_device` asks a stage environment's own torch what it can reach:
CUDA, then Apple's GPU through Metal (MPS), then the CPU. This module holds the
three things the parent adds to that answer, each of them before a training or
reference-generation process is started rather than inside it:

- the operator's `LITETUNE_DEVICE`, which can force the CPU and is refused for
  any value it does not know;
- the host facts a report records beside the device: operating system, its
  version, the machine, and on macOS the chip;
- the memory policy for a child that will use MPS, which sets torch's MPS
  allocator watermarks from the memory this Mac has available when the run
  starts.

The script-side fallbacks in `tune._TRAIN_SCRIPT` and
`evaluate._HF_GENERATE_SCRIPT` -- used only when the parent could not probe --
never choose MPS, because the memory policy lives here and a child that chose
MPS for itself would run without it.
"""

from __future__ import annotations

import logging
import platform as platform_module
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from litetune import envs

logger = logging.getLogger(__name__)

# The operator's escape hatch. Unset or "auto" leaves the device to the probe;
# "cpu" puts the run on the CPU whatever the probe says. Anything else is
# refused rather than read as "auto": a misspelt "cpu" that quietly trained on
# the GPU is exactly the run the variable exists to prevent.
DEVICE_VARIABLE = "LITETUNE_DEVICE"
DEVICE_SETTINGS = ("auto", "cpu")


class DeviceSettingError(ValueError):
    """`LITETUNE_DEVICE` holds a value litetune does not accept."""


def device_setting(environ: Mapping[str, str]) -> str:
    """The operator's `LITETUNE_DEVICE`: "auto" when unset. Raises on anything else.

    Exact, not case-folded or stripped: the accepted values are named in the
    refusal, and a value that is almost one of them is still not one.
    """
    value = environ.get(DEVICE_VARIABLE)
    if value is None:
        return "auto"
    if value not in DEVICE_SETTINGS:
        raise DeviceSettingError(
            f"{DEVICE_VARIABLE}={value!r} is not a setting litetune accepts. Accepted: "
            f"{', '.join(DEVICE_SETTINGS)} (or leave it unset, which is auto: CUDA, then MPS, "
            "then the CPU, by what this environment's torch can reach)"
        )
    return value


def apply_device_setting(probe: envs.DeviceProbe, setting: str) -> envs.DeviceProbe:
    """The probe with the operator's setting applied. Records that it was.

    "cpu" replaces whatever the probe answered, including no answer at all --
    the operator has said where the run goes, so a probe that could not say is
    no longer the reason the device is unknown. The probe's own finding stays
    in `detail`, so a Mac forced off a working MPS still says it had one.
    """
    if setting != "cpu":
        return probe
    return replace(
        probe,
        device="cpu",
        source=DEVICE_VARIABLE,
        detail=f"{DEVICE_VARIABLE}=cpu places this run on the CPU; the probe found: {probe.detail}",
    )


# ---------------------------------------------------------------------------
# What the host is
# ---------------------------------------------------------------------------

SYSCTL = "/usr/sbin/sysctl"
SYSCTL_TIMEOUT_S = 10


class HostReadError(RuntimeError):
    """A host fact could not be read."""


def read_sysctl(name: str) -> str:
    """One `sysctl -n` value, stripped. Raises `HostReadError` if there is none."""
    try:
        done = subprocess.run(
            [SYSCTL, "-n", name],
            capture_output=True,
            encoding="utf-8",
            timeout=SYSCTL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError) as exc:
        # A value that is not UTF-8 is a value this could not read, the same
        # as one sysctl did not print.
        raise HostReadError(f"sysctl {name}: {type(exc).__name__}: {exc}") from exc
    if done.returncode != 0:
        raise HostReadError(
            f"sysctl {name} exited {done.returncode}: {(done.stderr or '').strip()[:200]}"
        )
    value = (done.stdout or "").strip()
    if not value:
        raise HostReadError(f"sysctl {name} printed nothing")
    return value


Sysctl = Callable[[str], str]


def host_record(
    probe: envs.DeviceProbe, platform: str | None = None, sysctl: Sysctl | None = None
) -> dict[str, Any]:
    """Operating system, version, machine and chip, for a report.

    The first three are what the probe's interpreter answered, so they are
    `None` where the probe could not answer. The version is macOS's product
    version on a Mac and `platform.release()` elsewhere -- on Linux the
    kernel's release, not the distribution's -- and `os_version_source` says
    which. The chip is read here, in the
    parent, and only on macOS -- `machdep.cpu.brand_string`, the key
    `evaluate.cpu_report` reads for the runtime side. A chip that cannot be
    read is recorded with the reason, not left out: this is a description,
    and a run is not refused for an incomplete one.
    """
    read = sysctl if sysctl is not None else read_sysctl
    platform = platform if platform is not None else sys.platform
    record: dict[str, Any] = {
        "os": probe.os,
        "os_version": probe.os_version,
        "os_version_source": probe.os_version_source,
        "machine": probe.machine,
        "chip": None,
    }
    if platform == "darwin":
        try:
            record["chip"] = read("machdep.cpu.brand_string")
        except HostReadError as exc:
            logger.warning("could not read this Mac's chip: %s", exc)
            record["chip_error"] = str(exc)
    return record


# ---------------------------------------------------------------------------
# LiteRT-LM's CPU threads on a CPU with SME2
# ---------------------------------------------------------------------------
#
# On a Mac whose CPU has SME2, Google's litert-lm 0.18.0 wheel from PyPI gave
# results that depend on the thread count (measured 2026-11-01 on an Apple M5
# Pro; upstream this is XNNPACK #11789). An int8 decision bundle scored at 4
# and at 12 threads agreed with itself run to run, and differed from one
# thread by up to 0.481 nats a token on 12 of 50 rows; one thread gave, bit for
# bit, the scores of the same runs with SME hidden from the process. A float32
# bundle at more than one thread varied by up to 2.5e-5 nats from run to run,
# which broke the #3561 self-check (`decision_scripts`): it reads an exact
# 0.0 gap as "dropped". So on such a host every LiteRT-LM CPU run litetune
# drives gets one thread, and the run records how many were asked for and why.
#
# Read once a process, from `hw.optional.arm.FEAT_SME2`, and only on macOS on
# arm64: an Intel Mac and every other platform have no such key to read, and
# are taken as not having SME2. A Mac whose answer cannot be read is treated as
# one that has it -- one thread is the setting measured repeatable -- and the
# run says the answer was not read.
SME2_SYSCTL = "hw.optional.arm.FEAT_SME2"
SME2_ISSUE = "XNNPACK #11789"
SME2_MEASURED = (
    f"on such a CPU Google's litert-lm 0.18.0 wheel gave results that depend on the thread "
    f"count ({SME2_ISSUE}); one thread was measured repeatable and, on an int8 decision bundle, "
    "equal bit for bit to the result with SME hidden"
)

_sme2_reading: list[bool | None] = []


def read_sme2(
    platform: str | None = None, machine: str | None = None, sysctl: Sysctl | None = None
) -> bool | None:
    """Whether this CPU has SME2: True, False, or None when a Mac's answer could not be read.

    Reads `hw.optional.arm.FEAT_SME2` on macOS on arm64 only; anywhere else
    returns False without reading anything. "1" is True and "0" False; a read
    that fails, or any other value, is None with a warning.
    """
    platform = platform if platform is not None else sys.platform
    machine = machine if machine is not None else platform_module.machine()
    if platform != "darwin" or machine != "arm64":
        return False
    read = sysctl if sysctl is not None else read_sysctl
    try:
        value = read(SME2_SYSCTL)
    except HostReadError as exc:
        logger.warning("could not read whether this CPU has SME2: %s", exc)
        return None
    if value == "1":
        return True
    if value == "0":
        return False
    logger.warning("sysctl %s printed %r, which is neither 0 nor 1", SME2_SYSCTL, value[:80])
    return None


def host_sme2() -> bool | None:
    """`read_sme2()` for this host, read once a process."""
    if not _sme2_reading:
        _sme2_reading.append(read_sme2())
    return _sme2_reading[0]


@dataclass(frozen=True)
class CpuThreads:
    """The threads one LiteRT-LM CPU run used, what was asked for, and why they differ.

    `requested` and `used` are `None` for "the runtime's default count", which
    is what a run that passes no count gets. `reason` is `None` when the run got
    what was asked for.
    """

    used: int | None
    requested: int | None
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"threads": self.used, "requested": self.requested, "reason": self.reason}

    def limitation(self, what: str, text_output: bool = False) -> str | None:
        """What a report says about `what` ran on these threads, or None when nothing changed."""
        if self.reason is None:
            return None
        asked = (
            f"{self.requested} asked for"
            if self.requested is not None
            else "no count asked for, which leaves the runtime's default"
        )
        said = f"{what} ran LiteRT-LM on the CPU on one thread ({asked}): {self.reason}"
        if text_output:
            said += (
                ". One thread is used as on the decision path; its effect on generated text was "
                "not measured"
            )
        return said


def cpu_threads_for(requested: int | None, sme2: bool | None) -> CpuThreads:
    """The threads a LiteRT-LM CPU run uses on a CPU with this SME2 answer. Pure."""
    if sme2 is True:
        reason = f"this CPU has SME2 ({SME2_SYSCTL} = 1); {SME2_MEASURED}"
    elif sme2 is None:
        reason = f"whether this CPU has SME2 could not be read ({SME2_SYSCTL}); {SME2_MEASURED}"
    else:
        return CpuThreads(used=requested, requested=requested)
    return CpuThreads(used=1, requested=requested, reason=reason)


def runtime_cpu_threads(requested: int | None) -> CpuThreads:
    """The threads a LiteRT-LM CPU run on this host uses: one where SME2 is present or unknown.

    `requested` is `None` for a run that passes no count, which off such a host
    keeps the runtime's default.
    """
    return cpu_threads_for(requested, host_sme2())


# ---------------------------------------------------------------------------
# The MPS memory policy
# ---------------------------------------------------------------------------
#
# On Apple silicon the GPU allocates from the same memory as everything else,
# and torch's MPS allocator by default lets a process go past Metal's
# recommended working set: its default high watermark ratio is 1.7 and its
# default low watermark ratio on unified memory 1.4
# (torch/include/ATen/mps/MPSAllocator.h, `default_high_watermark_ratio` and
# `default_low_watermark_ratio`, torch 2.15.0 as `envs.TRAIN` pins it).
# So the parent sets both ratios from the memory the machine has available
# when the run starts, in the child's environment, before the child exists.
# The header describes the low limit as the "low watermark size limit (in
# Bytes) at the time we initialize the allocator"; where the variables are read
# is MPSAllocator.mm, which the wheel does not ship.
#
# budget = min(R, max(available - headroom, floor))
#
# where R is `torch.mps.recommended_max_memory()` from the probe and
# `available` is
#
#   (vm.page_free_count + vm.page_pageable_external_count) * hw.pagesize
#
# free pages and file-backed pages, which need no write to swap to be freed;
# whether the kernel frees them before it compresses or swaps other memory is
# the kernel's choice, and this sum does not predict it. It is litetune's own
# measure, built from two of the counters XNU's jetsam path sums, and not a
# figure macOS reports. In
# osfmk/vm/vm_page.h (apple-oss-distributions/xnu, read 2026-10-02; cited by
# macro name because line numbers move between revisions), the
# `CONFIG_JETSAM` branch of `VM_CHECK_MEMORYSTATUS` sums
# `vm_page_pageable_external_count + vm_page_free_count`, the secluded pages over target, and
# `vm_page_purgeable_count` only when dynamic paging is off; it counts no
# speculative pages. The sum here keeps the two terms that depend on no
# configuration and leaves the two conditional ones out. Jetsam itself is an
# embedded option (XNU config/MASTER: "enable jetsam - used on embedded"), and
# on macOS the kernel reports `AVAILABLE_NON_COMPRESSED_MEMORY` instead (below).
#
# It is not `kern.memorystatus_level`. On macOS
# that is XNU's pressure level: `vm_pressure_response` in vm_pageout.c sets it
# to available pages over total pages, and without jetsam the available count
# is `AVAILABLE_NON_COMPRESSED_MEMORY` -- active + inactive + free +
# speculative (the `AVAILABLE_NON_COMPRESSED_MEMORY` macro and the
# `XNU_TARGET_OS_OSX` branch of `VM_CHECK_MEMORYSTATUS` in vm_page.h). So it counts
# other processes' active memory as available.
#
# `kern.memorystatus_vm_pressure_level` answers 1, 2 or 4 for normal, warn and
# critical -- the values `DISPATCH_MEMORYPRESSURE_NORMAL`, `_WARN` and
# `_CRITICAL` carry in the SDK's dispatch/source.h; that the sysctl reports in
# those values is from XNU's kern_memorystatus_notify.c. A Mac at critical is
# refused outright, whatever the sum says, and so is a level litetune does not
# know.
#
# A Mac at warn starts, and the report says so. Refusing at warn refused MPS
# runs that the budget above would have admitted. litetune has measured no run
# under warn, so it claims nothing about what warn changes in one. The level is
# read once, before the run; nothing watches it while the run goes on. The
# report says the level litetune read, so a reader can set the run apart from
# runs that started at normal.
#
# The headroom is at least 3 GiB when the memory allows it. When it does not
# -- less than 4 GiB available -- the budget is the 1 GiB floor and the
# headroom is whatever is left, down to `MPS_MIN_HEADROOM_BYTES`; under that a
# run litetune sets the limit for is refused. Neither margin has been measured
# on a run: the narrower one is litetune's choice to start more runs, and a run
# started with one says so in its report.
#
# The high ratio is budget / R rounded down to six places (`mps_memory_policy`),
# never above 1 since the budget is at most R.
# The low ratio has to be set as well, and not above the high one: the header
# documents it as a value "between 0 to m_high_watermark_ratio", the 1.4
# default is above any high ratio this policy produces, and libtorch_cpu in
# that wheel carries the message "invalid low watermark ratio".
#
# `PYTORCH_ENABLE_MPS_FALLBACK=0` is torch's own default made explicit:
# libtorch_cpu's message for an operator MPS does not implement says "you can
# set the environment variable `PYTORCH_ENABLE_MPS_FALLBACK=1` to use the CPU
# as a fallback for this op", so unset, it raises. Written out so the record
# says which it was rather than leaving it to the environment.
#
# The operator may set any of the three, and what they set is theirs: passed
# through, never overridden, and recorded as theirs. A high ratio they set is
# the limit, so neither refusal in `_memory_refusal` applies to it; the
# computed budget is still recorded beside it, and a limitation says when
# litetune would have refused the run with a limit of its own. Each value is checked
# before anything starts, and one litetune cannot read is refused as a fact
# about the configuration, not passed on. The ranges are torch 2.15.0's. The
# upper bound of 2.0 on the high ratio is `default_high_watermark_upper_bound`
# in the shipped MPSAllocator.h, and 0.0 meaning "no limit" is that header's
# comment on `m_high_watermark_ratio`. That the low ratio must be within
# [0, high] -- [0, 2.0] when high is 0.0 -- was run on 2.15.0 (2026-12-21). That
# both are read with `strtod` and the fallback with `std::stoi` is from upstream
# source at v2.5.1 as a review read it (aten/src/ATen/mps/MPSAllocator.mm and
# MPSFallback.mm), which the wheel does not ship. `strtod` reads "0.5x" as
# 0.5 and "most" as 0.0 -- no limit at all -- so only a plain decimal is
# accepted here, a form on which `strtod` and Python's `float` agree;
# `std::stoi` likewise reads "1x" as 1 and throws on "x", so only a plain
# integer is.
#
# None of this has been measured on a training run. It bounds what the
# allocator may take; whether a given model then fits is the run's to find out.
GIB = 1024**3
MPS_HEADROOM_BYTES = 3 * GIB
MPS_MIN_BUDGET_BYTES = 1 * GIB
MPS_MIN_HEADROOM_BYTES = 1 * GIB
MPS_LOW_OVER_HIGH = 0.8
HIGH_WATERMARK = "PYTORCH_MPS_HIGH_WATERMARK_RATIO"
LOW_WATERMARK = "PYTORCH_MPS_LOW_WATERMARK_RATIO"
MPS_FALLBACK = "PYTORCH_ENABLE_MPS_FALLBACK"
MPS_VARIABLES = (HIGH_WATERMARK, LOW_WATERMARK, MPS_FALLBACK)
_RATIO_FORMAT = "{:.6f}"
HIGH_RATIO_UPPER_BOUND = 2.0
_DECIMAL = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_INTEGER = re.compile(r"[+-]?[0-9]+")
# `std::stoi` returns an `int`; a value outside a 32-bit one throws.
_INT_MIN, _INT_MAX = -(2**31), 2**31 - 1

PAGE_SIZE = "hw.pagesize"
# The two page counts whose sum is the available memory, in the order above.
AVAILABLE_PAGES = (
    "vm.page_free_count",
    "vm.page_pageable_external_count",
)
PRESSURE_LEVEL = "kern.memorystatus_vm_pressure_level"
PRESSURE_NORMAL = 1
PRESSURE_WARN = 2
PRESSURE_CRITICAL = 4
PRESSURE_NAMES = {PRESSURE_NORMAL: "normal", PRESSURE_WARN: "warn", PRESSURE_CRITICAL: "critical"}
# Every key `read_memory` reads, for a test that asks this Mac's own sysctl.
MEMORY_SYSCTLS = (PAGE_SIZE, *AVAILABLE_PAGES, PRESSURE_LEVEL)


class MpsMemoryRefused(RuntimeError):
    """The memory policy could not be applied, so the run does not start on MPS."""


@dataclass(frozen=True)
class MemoryReading:
    """This Mac's memory as the kernel counted it when the run was about to start."""

    page_size: int
    # Each of `AVAILABLE_PAGES`, by name, in pages.
    pages: Mapping[str, int]
    pressure_level: int

    @property
    def available_bytes(self) -> int:
        return sum(self.pages[name] for name in AVAILABLE_PAGES) * self.page_size

    def as_dict(self) -> dict[str, Any]:
        return {
            PAGE_SIZE: self.page_size,
            **{name: self.pages[name] for name in AVAILABLE_PAGES},
            PRESSURE_LEVEL: self.pressure_level,
        }


def memory_reading(page_size: int, pages: Mapping[str, int], pressure_level: int) -> MemoryReading:
    """A `MemoryReading`, refusing one that names a page count it should not or misses one."""
    if set(pages) != set(AVAILABLE_PAGES):
        raise ValueError(
            f"a memory reading takes exactly {list(AVAILABLE_PAGES)}, got {list(pages)}"
        )
    return MemoryReading(page_size=page_size, pages=dict(pages), pressure_level=pressure_level)


@dataclass(frozen=True)
class MpsMemory:
    """The policy one MPS run started under, and the inputs it was computed from."""

    recommended_max_memory: int
    reading: MemoryReading
    # min(R, max(available - headroom, floor)), computed whoever set the high ratio. When
    # the operator set it, this is what litetune would have set, not the limit.
    budget: int
    # The value of each of `MPS_VARIABLES` that reaches the child. `None` for a
    # low ratio nobody sets: under an operator's high ratio of 0.0 litetune
    # derives none, and torch's own default applies.
    variables: Mapping[str, str | None]
    # Which of them the operator had already set. Those are passed through as
    # they were, never overridden, and recorded as theirs.
    user_set: tuple[str, ...] = ()
    swapusage: str | None = None
    swapusage_error: str | None = None

    @property
    def child_env(self) -> dict[str, str]:
        """What litetune adds to the child's environment: everything not the operator's."""
        return {k: v for k, v in self.variables.items() if k not in self.user_set and v is not None}

    @property
    def budget_source(self) -> str:
        """Who set the limit in force: "user" when the operator set the high ratio."""
        return "user" if HIGH_WATERMARK in self.user_set else "litetune"

    def _ratio(self, name: str) -> float | None:
        value = self.variables.get(name)
        return float(value) if value is not None else None

    @property
    def effective_high(self) -> int | str:
        """The high limit in bytes, ratio x R truncated, or "unlimited" at 0.0."""
        high = self._ratio(HIGH_WATERMARK)
        if high is None:
            # `mps_memory_policy` always sets one; a hand-built record may not.
            raise ValueError(f"this MPS policy carries no {HIGH_WATERMARK}")
        return "unlimited" if high == 0.0 else int(high * self.recommended_max_memory)

    @property
    def effective_low(self) -> int | str:
        """The low limit in bytes; "disabled" at 0.0; torch's default when nobody set one."""
        low = self._ratio(LOW_WATERMARK)
        if low is None:
            return "not set: torch's default low ratio applies"
        # MPSAllocator.h: "setting 0.0 disables adaptive commit and garbage
        # collection".
        return "disabled" if low == 0.0 else int(low * self.recommended_max_memory)

    @property
    def fallback_enabled(self) -> bool:
        return int(self.variables[MPS_FALLBACK] or "0") != 0

    @property
    def limitations(self) -> list[str]:
        """What a report must say about this policy beyond its record."""
        said = []
        if self.effective_high == "unlimited":
            said.append(
                f"{HIGH_WATERMARK}={self.variables[HIGH_WATERMARK]} was set in this environment, "
                "which disables torch's MPS memory limit (MPSAllocator.h: \"disables high "
                'watermark limit (may cause system failure if system-wide OOM occurs)"). '
                "This run's MPS allocations had no upper limit, from litetune or from torch; "
                f"litetune's computed budget, {self.budget / GIB:.2f} GiB, was not applied"
            )
        if self.fallback_enabled:
            said.append(
                f"{MPS_FALLBACK}={self.variables[MPS_FALLBACK]} was set in this environment, so "
                "any operation MPS does not implement ran on the CPU instead of raising (torch's "
                'own message offers the variable "to use the CPU as a fallback for this op"). '
                "`device: mps` does not mean every operation of this run ran on MPS"
            )
        if self.reading.pressure_level == PRESSURE_WARN:
            swap = (
                f"Swap use when it was read: {self.swapusage}"
                if self.swapusage is not None
                else f"Swap use could not be read: {self.swapusage_error}"
            )
            said.append(
                f"{PRESSURE_LEVEL} was {PRESSURE_WARN} ({PRESSURE_NAMES[PRESSURE_WARN]}) when "
                "litetune read this Mac's memory: the kernel reported elevated memory "
                "pressure. It was read once, before the work on MPS, and not watched after. "
                "litetune has measured no run under warn, so the times and memory of the work "
                "on MPS are not to be read as those of one started at "
                f"{PRESSURE_NORMAL} ({PRESSURE_NAMES[PRESSURE_NORMAL]}). {swap}"
            )
        left = self.headroom_left
        if left is not None and left < MPS_HEADROOM_BYTES:
            # Rounded down, so a margin just under 3 GiB never prints as 3.00.
            said.append(
                f"Of the {_gib_floor(self.reading.available_bytes)} GiB available, litetune "
                f"left {_gib_floor(left)} GiB to everything else, under the "
                f"{MPS_HEADROOM_BYTES / GIB:.0f} GiB it leaves when memory allows, to start this "
                f"run with the {MPS_MIN_BUDGET_BYTES / GIB:.0f} GiB minimum budget. Neither "
                "margin has been measured on a run; the narrower one is litetune's choice to "
                "start more runs, and the work on MPS may push other memory into swap"
            )
        if self.budget_source == "user":
            refusal = _memory_refusal(
                self.recommended_max_memory, self.reading.available_bytes, self.budget
            )
            if refusal is not None:
                reason, _ = refusal
                said.append(
                    f"litetune would not have started this run on MPS with a limit of its own -- "
                    f"{reason} -- and did not refuse it because {HIGH_WATERMARK} was set in "
                    "this environment"
                )
        return said

    @property
    def headroom_left(self) -> int | None:
        """What litetune's limit leaves of the available memory; `None` under the operator's."""
        if self.budget_source != "litetune":
            return None
        limit = self.effective_high
        # litetune's high ratio is budget / R rounded down to six places, with
        # 1 GiB <= budget <= R: never 0.0 for a working set under 10^6 GiB, so
        # the limit is bytes and not "unlimited".
        assert isinstance(limit, int)
        return self.reading.available_bytes - limit

    def summary(self) -> str:
        """One line for the event stream, worded by who set the limit."""
        if self.budget_source == "litetune":
            return (
                f"MPS memory budget {self.budget / GIB:.1f} GiB of the "
                f"{self.recommended_max_memory / GIB:.1f} GiB Metal recommends, set by litetune "
                "from the memory available now"
            )
        limit = self.effective_high
        said = "no limit" if isinstance(limit, str) else f"{limit / GIB:.1f} GiB"
        return (
            f"MPS high watermark set in this environment ({HIGH_WATERMARK}="
            f"{self.variables[HIGH_WATERMARK]}): {said}; litetune's computed budget would have "
            f"been {self.budget / GIB:.1f} GiB"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "budget_source": self.budget_source,
            "computed_budget_bytes": self.budget,
            "effective_high_bytes": self.effective_high,
            "effective_low_bytes": self.effective_low,
            "recommended_max_memory_bytes": self.recommended_max_memory,
            "available_bytes": self.reading.available_bytes,
            "available_measure": AVAILABLE_MEASURE,
            "memory_reading": self.reading.as_dict(),
            "pressure_level": self.reading.pressure_level,
            "headroom_bytes": MPS_HEADROOM_BYTES,
            "minimum_headroom_bytes": MPS_MIN_HEADROOM_BYTES,
            "headroom_left_bytes": self.headroom_left,
            "minimum_budget_bytes": MPS_MIN_BUDGET_BYTES,
            "swapusage": self.swapusage,
            "swapusage_error": self.swapusage_error,
            "variables": {
                name: {
                    "value": value,
                    "set_by": (
                        "user"
                        if name in self.user_set
                        else "litetune"
                        if value is not None
                        else None
                    ),
                }
                for name, value in self.variables.items()
            },
        }


# What `available_bytes` is, in the record beside it.
AVAILABLE_MEASURE = f"({' + '.join(AVAILABLE_PAGES)}) * {PAGE_SIZE}"


# How torch says an MPS run could not go on. Out of memory: the allocator's
# own message, whichever limit it hit. A device fact: an operation MPS does not
# implement (two adjacent pieces of one message, joined when it is raised, so
# the phrase is what stderr carries); a watermark ratio the allocator rejected.
# The way forward for each is the CPU, never `PYTORCH_ENABLE_MPS_FALLBACK=1`,
# which torch's own message suggests: litetune writes 0 so that a run recorded
# as mps ran on MPS.
MPS_OOM_RE = re.compile(r"MPS backend out of memory", re.IGNORECASE)
MPS_DEVICE_FACTS = (
    r"is not currently implemented for the MPS device",
    r"invalid high watermark ratio",
    r"invalid low watermark ratio",
)
MPS_DEVICE_FACT_RE = re.compile("|".join(MPS_DEVICE_FACTS), re.IGNORECASE)


def mps_oom_advice(
    memory: MpsMemory | None, *, retried_on_cpu: bool = False, cpu_helps: bool = True
) -> str:
    """What to do about an MPS out-of-memory ending, worded by who set the limit.

    `retried_on_cpu`: litetune has already run it again on the CPU, so the
    advice leaves out setting `LITETUNE_DEVICE=cpu` to do that. `cpu_helps`
    False leaves it out too: a run whose base was held in 4 bits, which on the
    CPU is either refused or a different run on the whole base.
    """
    cpu = f"set {DEVICE_VARIABLE}=cpu to run on the CPU"
    offer = cpu_helps and not retried_on_cpu
    tail = f", or {cpu}" if offer else ""
    if memory is None:
        return cpu if offer else "no MPS memory policy was recorded"
    if memory.budget_source == "litetune":
        return (
            f"torch's MPS allocator ran out of memory under the {memory.budget / GIB:.1f} GiB "
            f"budget litetune set from the memory this Mac had available when the run started; "
            f"torch reports that limit, physical memory running out and fragmentation with the "
            f"same message, so which one it was is not known; quit what is holding memory and "
            f"run again{tail}"
        )
    high = memory.variables[HIGH_WATERMARK]
    if memory.effective_high == "unlimited":
        return (
            f"{HIGH_WATERMARK}={high} was set in this environment, so torch's MPS allocator had "
            f"no upper limit, and it still reported running out of memory; quit what is holding "
            f"memory{tail}"
        )
    return (
        f"torch's MPS allocator ran out of memory under the high watermark ratio set in this "
        f"environment ({HIGH_WATERMARK}={high}), not by litetune, or under physical memory or "
        f"fragmentation, which torch reports with the same message; raise or unset it, quit "
        f"what is holding memory{tail}"
    )


def _decimal(name: str, text: str, upper: float) -> float:
    """`text` as a ratio between 0 and `upper`, or a refusal naming why it is not one."""
    if not _DECIMAL.fullmatch(text):
        raise MpsMemoryRefused(
            f"{name}={text!r} is set in this environment and is not a plain decimal number, so "
            "litetune could not check it before the run. Unset it, or set a number between 0 "
            f"and {upper}"
        )
    # `_DECIMAL` admits no "inf" or "nan"; a decimal too large for a float
    # reads as inf, which the range below refuses.
    value = float(text)
    if not 0.0 <= value <= upper:
        raise MpsMemoryRefused(
            f"{name}={text} is set in this environment and is outside 0 to {upper}, the range "
            "litetune accepts for it. Unset it, or set a number in that range"
        )
    return value


def _fallback(text: str) -> int:
    if not _INTEGER.fullmatch(text) or not _INT_MIN <= int(text) <= _INT_MAX:
        raise MpsMemoryRefused(
            f"{MPS_FALLBACK}={text!r} is set in this environment and is not a plain integer, "
            "so litetune could not tell whether it turns the CPU fallback on. Unset it, or set "
            "0 or 1"
        )
    return int(text)


def _pressure_refusal(level: int) -> str:
    name = PRESSURE_NAMES.get(level)
    said = f"{level} ({name})" if name else f"{level}, which is not a level litetune knows"
    # Quitting what holds memory is advice for a level that says memory is
    # short; for a level litetune does not know, it would be a guess.
    forward = "Quit what is holding memory and run again, or set " if name else "Set "
    return (
        f"{PRESSURE_LEVEL} is {said}: litetune starts an MPS run only at level "
        f"{PRESSURE_NORMAL} ({PRESSURE_NAMES[PRESSURE_NORMAL]}) or {PRESSURE_WARN} "
        f"({PRESSURE_NAMES[PRESSURE_WARN]}). {forward}"
        f"{DEVICE_VARIABLE}=cpu to run on the CPU"
    )


def _gib_floor(size: int) -> str:
    return f"{size * 100 // GIB / 100:.2f}"


def _memory_refusal(
    recommended_max_memory: int, available: int, budget: int
) -> tuple[str, str] | None:
    """Why litetune refuses to set this budget as the limit, and the way forward.

    `None` when it does not refuse. The reason and the way forward are apart
    because a report of a run that went ahead says the reason alone.
    """
    if budget < MPS_MIN_BUDGET_BYTES:
        return (
            f"the MPS memory budget is {budget / GIB:.2f} GiB, under the "
            f"{MPS_MIN_BUDGET_BYTES / GIB:.0f} GiB litetune starts an MPS run with: Metal "
            f"recommends {recommended_max_memory / GIB:.2f} GiB on this Mac",
            f"Set {DEVICE_VARIABLE}=cpu to run on the CPU",
        )
    if available - budget < MPS_MIN_HEADROOM_BYTES:
        return (
            f"this Mac has {available / GIB:.2f} GiB available ({AVAILABLE_MEASURE}): the "
            f"{MPS_MIN_BUDGET_BYTES / GIB:.0f} GiB minimum MPS budget would leave "
            f"{max(available - budget, 0) / GIB:.2f} GiB to everything else, under the "
            f"{MPS_MIN_HEADROOM_BYTES / GIB:.0f} GiB litetune leaves at least",
            f"Quit what is holding memory and run again, or set {DEVICE_VARIABLE}=cpu to run "
            "on the CPU",
        )
    return None


def mps_memory_policy(
    *,
    recommended_max_memory: int,
    reading: MemoryReading,
    environ: Mapping[str, str],
    swapusage: str | None = None,
    swapusage_error: str | None = None,
) -> MpsMemory:
    """The watermark ratios for a child about to use MPS. Pure: every input is passed in.

    Raises `MpsMemoryRefused` when the kernel reports critical memory pressure
    or a level litetune does not know; when litetune sets the limit and the
    budget is under `MPS_MIN_BUDGET_BYTES` or leaves under
    `MPS_MIN_HEADROOM_BYTES` to everything else; when torch reports a working
    set of zero bytes or less; or when a value the operator set is not one
    litetune can check.
    """
    if recommended_max_memory <= 0:
        raise MpsMemoryRefused(
            f"torch reported a recommended MPS working set of {recommended_max_memory} bytes, "
            "which no budget can be a share of"
        )
    if reading.pressure_level not in (PRESSURE_NORMAL, PRESSURE_WARN):
        raise MpsMemoryRefused(_pressure_refusal(reading.pressure_level))
    available = reading.available_bytes
    budget = min(recommended_max_memory, max(available - MPS_HEADROOM_BYTES, MPS_MIN_BUDGET_BYTES))
    user_set = tuple(name for name in MPS_VARIABLES if name in environ)

    # The high ratio first: the low one is checked against it, and is never
    # derived from one that has not been checked.
    if HIGH_WATERMARK in environ:
        high_text = environ[HIGH_WATERMARK]
        high = _decimal(HIGH_WATERMARK, high_text, HIGH_RATIO_UPPER_BOUND)
    else:
        refusal = _memory_refusal(recommended_max_memory, available, budget)
        if refusal is not None:
            reason, forward = refusal
            raise MpsMemoryRefused(f"{reason}. {forward}")
        # Rounded down to the six places written out, so ratio x R, as torch
        # computes the limit (MPSAllocator.mm at v2.5.1, as the review read it),
        # is never above the budget, and what is left to everything else never
        # under what the check above admitted.
        high_text = _RATIO_FORMAT.format(budget * 10**6 // recommended_max_memory / 10**6)
        high = float(high_text)

    low_text: str | None
    if LOW_WATERMARK in environ:
        low_text = environ[LOW_WATERMARK]
        low = _decimal(LOW_WATERMARK, low_text, HIGH_RATIO_UPPER_BOUND)
        ceiling = high if high > 0.0 else HIGH_RATIO_UPPER_BOUND
        if low > ceiling:
            owner = (
                "set in this environment"
                if HIGH_WATERMARK in user_set
                else "which litetune computed from the available memory"
            )
            raise MpsMemoryRefused(
                f"{LOW_WATERMARK}={low_text} is set in this environment and is above the high "
                f"watermark ratio {high_text} ({owner}); litetune accepts a low ratio only "
                f"between 0 and the high one. Unset it, or set it at or below {high_text}"
            )
    elif high == 0.0:
        # No limit to be a share of: whatever litetune derived would be its
        # own choice of a soft limit the operator did not ask for.
        low_text = None
    else:
        low_text = _RATIO_FORMAT.format(high * MPS_LOW_OVER_HIGH)

    fallback_text = environ.get(MPS_FALLBACK, "0")
    _fallback(fallback_text)
    return MpsMemory(
        recommended_max_memory=recommended_max_memory,
        reading=reading,
        budget=budget,
        variables={
            HIGH_WATERMARK: high_text,
            LOW_WATERMARK: low_text,
            MPS_FALLBACK: fallback_text,
        },
        user_set=user_set,
        swapusage=swapusage,
        swapusage_error=swapusage_error,
    )


def _sysctl_int(read: Sysctl, name: str) -> int:
    try:
        text = read(name)
    except HostReadError as exc:
        raise MpsMemoryRefused(
            f"{exc}, so the MPS memory budget could not be computed. Set {DEVICE_VARIABLE}=cpu "
            "to run on the CPU"
        ) from exc
    try:
        return int(text)
    except ValueError:
        raise MpsMemoryRefused(
            f"sysctl {name} printed {text[:80]!r}, not a number, so the MPS memory budget could "
            f"not be computed. Set {DEVICE_VARIABLE}=cpu to run on the CPU"
        ) from None


def read_memory(sysctl: Sysctl | None = None) -> MemoryReading:
    """This Mac's page size, available page counts and pressure level, from sysctl.

    Raises `MpsMemoryRefused` for any key that cannot be read as an integer.
    """
    read = sysctl if sysctl is not None else read_sysctl
    return memory_reading(
        page_size=_sysctl_int(read, PAGE_SIZE),
        pages={name: _sysctl_int(read, name) for name in AVAILABLE_PAGES},
        pressure_level=_sysctl_int(read, PRESSURE_LEVEL),
    )


def prepare_mps(
    probe: envs.DeviceProbe, environ: Mapping[str, str], sysctl: Sysctl | None = None
) -> MpsMemory:
    """Read this Mac's memory and compute the policy for an MPS child.

    Raises `MpsMemoryRefused` rather than starting the child without a policy:
    a budget that could not be computed is not a reason to let the allocator
    take its defaults, which is what the policy exists to replace.
    """
    read = sysctl if sysctl is not None else read_sysctl
    recommended = probe.mps_recommended_max_memory
    if recommended is None:
        raise MpsMemoryRefused(
            "the device probe answered mps without torch.mps.recommended_max_memory(), so the "
            f"MPS memory budget could not be computed. Set {DEVICE_VARIABLE}=cpu to run on the CPU"
        )
    reading = read_memory(read)
    swapusage: str | None = None
    swapusage_error: str | None = None
    try:
        swapusage = read("vm.swapusage")
    except HostReadError as exc:
        # Recorded, not refused: swap use at the start describes the run and
        # takes no part in the budget.
        logger.warning("could not read swap usage: %s", exc)
        swapusage_error = str(exc)
    return mps_memory_policy(
        recommended_max_memory=recommended,
        reading=reading,
        environ=environ,
        swapusage=swapusage,
        swapusage_error=swapusage_error,
    )


# ---------------------------------------------------------------------------
# What the child saw and what it used
# ---------------------------------------------------------------------------
#
# Source concatenated into the scripts that can run on mps --
# `tune._TRAIN_SCRIPT`, `evaluate._HF_GENERATE_SCRIPT` and
# `decision_scripts.REFERENCE_SCRIPT` -- because none may import litetune: each
# runs in a stage environment that has only torch.
#
# `environment_seen` is what the child itself read for the three MPS
# variables, so the parent can compare it with what it sent and what the
# child inherited (`environment_mismatch`) instead of assuming the two agree.
#
# The memory record holds the largest of torch's two MPS counters over the
# samples taken, and names where they were taken: `current_allocated_memory()`
# is what tensors occupy, `driver_allocated_memory()` everything Metal holds
# for the process, cached blocks included. Between samples the counters were
# not read, so this is the largest value seen at those points, not a peak.
MPS_SCRIPT_SOURCE = (
    f"\nMPS_VARIABLES = {MPS_VARIABLES!r}\n"
    + r'''

def environment_seen():
    """The three MPS variables as this process sees them; `None` for an unset one."""
    import os

    return {name: os.environ.get(name) for name in MPS_VARIABLES}


def new_mps_samples(sampled_at):
    return {
        "current_allocated_bytes": 0,
        "driver_allocated_bytes": 0,
        "samples": 0,
        "sampled_at": list(sampled_at),
    }


def sample_mps_memory(torch, record):
    """Fold one reading of torch's two MPS counters into `record`'s maxima."""
    record["current_allocated_bytes"] = max(
        record["current_allocated_bytes"], int(torch.mps.current_allocated_memory())
    )
    record["driver_allocated_bytes"] = max(
        record["driver_allocated_bytes"], int(torch.mps.driver_allocated_memory())
    )
    record["samples"] += 1


def finished_mps_samples(record):
    """The record, or `None` when there is none or nothing was sampled."""
    return record if record is not None and record["samples"] else None
'''
)


def environment_mismatch(memory: MpsMemory, seen: Any, who: str) -> str | None:
    """A limitation when the child did not see the MPS variables the policy records.

    `seen` is the child's own `environment_seen()`. `None` -- no report, from
    a child that stopped before writing one -- is no observation and returns
    `None`; anything else that is not exactly what reached the child by the
    policy's account is a mismatch.
    """
    if seen is None:
        return None
    expected = {name: memory.variables.get(name) for name in MPS_VARIABLES}
    if isinstance(seen, Mapping) and dict(seen) == expected:
        return None
    return (
        f"the {who} did not see the MPS variables litetune sent or the environment passed "
        f"on: expected {expected}, it reported {seen!r}. The memory limit it ran under is not "
        "the one recorded in mps_memory"
    )
