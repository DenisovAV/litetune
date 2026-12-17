"""Three-valued check results.

A check answers `passed`, `failed`, or `could not check` — never the third as
either of the first two.

This is the load-bearing rule of the whole tool, and it is not defensive
programming. During the measurement work behind litetune, ten separate checks
reported a confident result when they had not in fact run. Among them: a binary
missing from the platform, an interactive prompt with no terminal attached, a
download refused for a licence that had not been accepted, a nightly toolchain
that broke overnight, a process killed by the out-of-memory killer and read as a
rejection, a report from a previous run read as the current one. Every one of
them looked exactly like a real answer, and one of them very nearly shipped as a
finding.

If a customer's release gate can only say yes or no, it will sometimes say no
because it could not start — and, more expensively, it will say yes for the same
kind of reason. So `Outcome.UNCHECKED` exists, `Check.failed()` requires you to
state what was observed, and `guard()` converts any exception into UNCHECKED
rather than letting it read as a verdict.
"""

from __future__ import annotations

import traceback
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Outcome(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    UNCHECKED = "could_not_check"


@dataclass(frozen=True)
class Check:
    """One check and what it observed.

    `detail` is mandatory in every constructor: a bare verdict with no observed
    value is what makes a wrong verdict impossible to audit later.
    """

    name: str
    outcome: Outcome
    detail: str
    observed: Any = None
    # A pass that holds with a known cost: the artifact is made and usable, and something about
    # it is worse than the run was asked for (int4 weights rounded to nearest where GPTQ could
    # not apply). Not a failure, so it leaves the set's outcome and the exit code as they are,
    # as a limitation does; but shown with "!", not "✓", and recorded beside the outcome.
    caveat: str | None = None

    @classmethod
    def passed(cls, name: str, detail: str, observed: Any = None) -> Check:
        return cls(name, Outcome.PASSED, detail, observed)

    @classmethod
    def failed(cls, name: str, detail: str, observed: Any = None) -> Check:
        return cls(name, Outcome.FAILED, detail, observed)

    @classmethod
    def unchecked(cls, name: str, detail: str, observed: Any = None) -> Check:
        """The check did not run. This is not a failure of the thing checked."""
        return cls(name, Outcome.UNCHECKED, detail, observed)

    @property
    def conclusive(self) -> bool:
        return self.outcome is not Outcome.UNCHECKED

    def as_dict(self) -> dict:
        shown = {
            "name": self.name,
            "outcome": self.outcome.value,
            "detail": self.detail,
            "observed": self.observed,
        }
        if self.caveat is not None:
            shown["caveat"] = self.caveat
        return shown


def worst(outcomes: Iterable[Outcome]) -> Outcome:
    """The outcome of several results taken together.

    FAILED first: a failure that was observed is an answer about the thing
    checked, and another check that could not run does not take it back. Read
    the other way round, a stage that had measured a failure exited "could not
    check", which says "run it again" where the answer is "fix it". UNCHECKED
    next, never collapsed into FAILED or PASSED: without a failure, a set with
    an item that did not run has not given the answer it was asked for. And
    nothing at all is UNCHECKED, not PASSED: no observation was made.
    """
    seen = set(outcomes)
    if Outcome.FAILED in seen:
        return Outcome.FAILED
    if Outcome.UNCHECKED in seen or not seen:
        return Outcome.UNCHECKED
    return Outcome.PASSED


@dataclass
class CheckSet:
    """An ordered set of checks with an honest aggregate (`worst`).

    The aggregate deliberately does not collapse UNCHECKED into FAILED or
    PASSED. A set with a failed item is failed as a whole; otherwise one with an
    unchecked item is `could not check`, because the caller was promised an
    answer about the model and did not get one.
    """

    name: str
    checks: list[Check] = field(default_factory=list)

    def add(self, check: Check) -> Check:
        self.checks.append(check)
        return check

    @property
    def outcome(self) -> Outcome:
        # An empty set has established nothing: `worst` reads it as UNCHECKED.
        # Reporting PASSED there is the exact mistake this module exists to
        # prevent.
        return worst(c.outcome for c in self.checks)

    @property
    def first_failure(self) -> Check | None:
        return next((c for c in self.checks if c.outcome is Outcome.FAILED), None)

    @property
    def first_unchecked(self) -> Check | None:
        return next((c for c in self.checks if c.outcome is Outcome.UNCHECKED), None)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "outcome": self.outcome.value,
            "checks": [c.as_dict() for c in self.checks],
        }


@contextmanager
def guard(name: str, detail: str = "") -> Iterator[list[Check]]:
    """Run a check body; turn any escaping exception into UNCHECKED.

    Usage:

        with guard("model loads") as out:
            out.append(Check.passed("model loads", f"{n} weights", n))

    An exception here means the check could not be performed. It says nothing
    about the model, so it must not be recorded as though it did.
    """
    sink: list[Check] = []
    try:
        yield sink
    except Exception as exc:  # noqa: BLE001 - converting to a result is the point
        sink.clear()
        sink.append(
            Check.unchecked(
                name,
                detail or f"check raised {type(exc).__name__}: {exc}",
                observed={"traceback": traceback.format_exc(limit=6)},
            )
        )
