"""The calibration of a decision model's option scores: a temperature, and for Choice a threshold.

Pure standard library. The parent process has no numpy, and `verify` fits on
the reference's scores and then measures the engine's at the same values, so
this is the one implementation of both.

**Scores** are one per option, each the sum of the log-probabilities of the
option's shortest unique prefix, or of its whole `<id><end_of_turn>` where that
prefix does not tokenise back to itself (`decision_scripts.py`). The
probabilities are `softmax(scores / T)`.

**The temperature** is fitted by NLL on the in-scope calibration rows: 241
log-spaced points over T in [0.01, 1000], then 60 ternary steps between the
grid point's neighbours. That is the fit the option-scoring measurements of
2026-10-15 and 2026-10-16 used: on the 2026-10-16 run's CLINC151 reference
scores it gave that run's temperature, 1.278985, and threshold, 0.783395
(checked once on 2026-10-16; those scores are not in this repository). A best
temperature at the top of the grid is refused: there the scores carry nothing
about the targets. One at the bottom is not a fault of the model or of the
harness. When every row's target wins by a margin, each `-log p[target]` falls
towards 0 as the temperature does, so the mean NLL has no minimum at any
positive temperature, and more rows from the same model do not give it one.
The fit then takes temperature 1 (`FALLBACK_TEMPERATURE`), the scale the
scores already have, for every kind of question and under both rules, and
says so; when some target does not score above every other option, the note
says that instead, and temperature 1 is taken all the same, a value that reads
no label. The floor temperature itself, or the bottom of a longer grid, would
not do: there the top probabilities saturate at 1.0 in floating point, and
neither rule can order rows that all read 1.0.

**Abstention, Choice only.** A row abstains when its top option is the
`none_option`, or when its top probability is below the threshold. The
threshold comes from one of two rules, out-of-scope rejection measured on
2026-10-15:
- with labelled out-of-scope calibration rows, the rejection target (C2): the
  lowest observed top probability at which at most `n - ceil(0.9 n)` of the
  `n` out-of-scope rows answer;
- without them, the error budget (C1): a threshold certified to keep the error
  on answered in-scope rows at most 5 %, with 95 % confidence. It does not
  reject out-of-scope inputs reliably, and the report says so.

**How the error budget is certified.** The threshold used to be the
lowest top probability at which the answered calibration rows erred at most
5 %, which puts it on the budget's edge: on the measured pools its true error
exceeded 5 % in about half of the calibration draws (MEASUREMENTS.md, "The
abstain threshold, certified"; `scripts/abstain_gate_sim.py`). The certified rule is Learn then Test
(Angelopoulos et al., arXiv 2110.01052) with fixed-sequence testing:
- the in-scope calibration rows are split, by a fixed shuffle that never looks
  at a label, into a share (`TEMPERATURE_SHARE`) the temperature is fitted on
  and the rest, on which the threshold is certified. A temperature fitted on the
  rows that are then tested would make their order depend on their labels;
- on the certification rows, by descending top probability, a candidate
  threshold is each distinct value, answering every row at or above it. Each
  candidate is tested for "its error exceeds 5 %" with the exact binomial tail
  (`_binomial_cdf`; inverting it is the Clopper-Pearson bound);
- the sequence starts at the first candidate that answers at least half the
  certification rows that can answer, those whose top option is not the
  none_option (and at least `min_certifiable_rows`, the fewest rows that
  can show 5 % at all), a start fixed before any label is read, and goes down
  while each test rejects at 0.05. The last one rejected is the threshold.
  For a grid of candidates fixed in advance, fixed-sequence testing makes
  every rejected candidate's error at most 5 % with probability at least 0.95
  (Learn then Test). Here the grid is the certification rows' own top
  probabilities, chosen without reading their labels; the rate at which the
  threshold exceeded the budget was measured, not derived (MEASUREMENTS.md).
When nothing is certified (the first test does not reject, too few rows can
answer, or the temperature cannot be fitted) the fit raises
`NoCertifiedThreshold`; verify fails on it. A share whose NLL is lowest at the
bottom of the temperature grid, no target there losing or winning narrowly,
takes temperature 1 instead (`FALLBACK_TEMPERATURE`), and the threshold is
certified with it.

**When the sequence reaches the bottom.** The lowest observed top probability
is the last candidate the rows give, and it answers every certification row
that can answer. One more candidate follows it, fixed before any label is
read: `ANSWER_EVERY_ROW`, 0.0, which answers every row whose top option is not
the none_option. On the certification rows it answers exactly the rows the
lowest observed value answers, so its test is that same test, on the same
count of rows and errors, and it is rejected exactly when that one is; as the
next member of the fixed sequence it is covered by the same Learn then Test
argument. What it certifies is the error of answering every such row, which is
the quantity that test bounds. Stopping at the lowest observed value certifies
nothing more, and on new rows it refuses every correct answer a little less
confident than the least confident certification row: with an error-free
model at temperature 1 that row's top probability is just under 1, and a
runtime that keeps every top option but is a little less sure abstains where
the reference answers.

Noul and Score never abstain: Jev has no abstention for them.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

T_LOW = 0.01
T_HIGH = 1000.0
T_POINTS = 241
T_REFINEMENTS = 60
NLL_FLOOR = 1e-300

REJECT_TARGET = 0.9
ERROR_BUDGET = 0.05
# The error budget is certified at this level: the threshold's error is at most
# ERROR_BUDGET with probability at least 1 - CERTIFY_DELTA.
CERTIFY_DELTA = 0.05
# The share of in-scope calibration rows the error budget's temperature is
# fitted on; the threshold is certified on the rest. 0.3 is the share
# `scripts/abstain_gate_sim.py` runs with; other shares were not compared.
TEMPERATURE_SHARE = 0.3
# The fixed shuffle that splits them. Any constant does; it never sees a label.
SPLIT_SEED = 0
# A temperature whose NLL is lowest at the bottom of the grid is replaced by 1,
# the scale the scores already have (summed log-probabilities), under any rule.
# Under the error budget it is a value chosen without reading any certification
# row's label, and under the rejection target without reading any out-of-scope
# row, so neither rule's threshold depends on the rows it is read off through
# it. Under the error budget a temperature its share cannot give for another
# reason is replaced by it too, and nothing is then certified.
FALLBACK_TEMPERATURE = 1.0
# The candidate after the lowest observed top probability: answer every row
# whose top option is not the none_option (module docstring, "When the sequence
# reaches the bottom"). 0.0 is also what the rejection target writes for "every
# row may answer".
ANSWER_EVERY_ROW = 0.0

C2 = "reject_target"
C1 = "error_budget"

C1_NOTE = (
    "the calibration rows have no out-of-scope rows, so the threshold caps the error on answered "
    "in-scope rows instead (the error budget, certified at 95 % on the calibration rows the "
    "temperature was not fitted on). It is not a rejection rule: measured on 2026-10-15 on "
    "CLINC150, the error-budget threshold of that time rejected 0.686 of the out-of-scope test rows"
)


class CalibrationError(ValueError):
    """Scores that cannot be calibrated. Says which rows and why."""


class TemperatureAtFloor(CalibrationError):
    """The NLL is lowest at the bottom of the temperature grid: no row's target loses or wins
    narrowly enough to hold the temperature up. `fit` takes `FALLBACK_TEMPERATURE` on it."""


class NoCertifiedThreshold(CalibrationError):
    """No threshold keeps the error budget with the confidence asked. A property of the model and
    of how many calibration rows there are, not of the harness.

    `fit` is the fit without a threshold (`abstain_below` is `None`), for the
    checks verify still runs and the report it writes.
    """

    def __init__(self, message: str, fit: Fit) -> None:
        super().__init__(message)
        self.fit = fit


def softmax(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    """`softmax(scores / temperature)`, with the maximum subtracted first."""
    scaled = [x / temperature for x in scores]
    top = max(scaled)
    exps = [math.exp(x - top) for x in scaled]
    total = math.fsum(exps)
    return [e / total for e in exps]


def argmax(scores: Sequence[float]) -> int:
    """The first maximum, as numpy's `argmax`."""
    best = 0
    for i, x in enumerate(scores):
        if x > scores[best]:
            best = i
    return best


def _check(rows: Sequence[Sequence[float]], where: str) -> None:
    width = len(rows[0]) if rows else 0
    for i, row in enumerate(rows):
        if len(row) != width:
            raise CalibrationError(f"{where}: row {i} has {len(row)} scores, row 0 has {width}")
        if not all(math.isfinite(x) for x in row):
            raise CalibrationError(f"{where}: row {i} has a score that is not finite")


def mean_nll(rows: Sequence[Sequence[float]], targets: Sequence[int], temperature: float) -> float:
    """The mean of `-log p[target]` at `temperature`."""
    if not rows:
        raise CalibrationError("no rows to compute an NLL on")
    losses = []
    for row, target in zip(rows, targets, strict=True):
        p = softmax(row, temperature)[target]
        losses.append(-math.log(max(p, NLL_FLOOR)))
    return math.fsum(losses) / len(losses)


def _separates(row: Sequence[float], target: int) -> bool:
    """Whether the target scores above every other option of the row."""
    return all(x < row[target] for i, x in enumerate(row) if i != target)


def fit_temperature(rows: Sequence[Sequence[float]], targets: Sequence[int]) -> float:
    """The temperature with the lowest mean NLL: a log grid, then a ternary refinement.

    Raises `CalibrationError` when the best grid point is an end of the grid.
    """
    _check(rows, "temperature")
    low, high = math.log(T_LOW), math.log(T_HIGH)
    step = (high - low) / (T_POINTS - 1)
    grid = [math.exp(low + i * step) for i in range(T_POINTS)]
    values = [mean_nll(rows, targets, t) for t in grid]
    best = min(range(len(grid)), key=lambda i: (values[i], i))
    if max(values) == min(values):
        raise CalibrationError(
            f"the NLL of the {len(rows)} in-scope calibration rows is the same at every "
            "temperature: each row scores its options alike, so no temperature can be fitted"
        )
    if best == 0:
        raise TemperatureAtFloor(
            f"the best of the grid's {T_POINTS} temperatures is its bottom, {T_LOW}: the NLL of "
            f"these {len(rows)} in-scope calibration rows is lowest at or below it. Where every "
            "target scores above every other option, it keeps falling as the temperature does, "
            "and there is no best temperature to fit"
        )
    if best == T_POINTS - 1:
        raise CalibrationError(
            f"the best of the grid's {T_POINTS} temperatures is its top, {T_HIGH:g}: the NLL of "
            f"the {len(rows)} in-scope calibration rows is lowest at the edge, where options whose "
            "scores differ by a few nats are about equally likely, so the fit is refused rather "
            "than reported there"
        )
    lo, hi = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    for _ in range(T_REFINEMENTS):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if mean_nll(rows, targets, m1) < mean_nll(rows, targets, m2):
            hi = m2
        else:
            lo = m1
    return (lo + hi) / 2


def max_answered(n: int, reject_target: float = REJECT_TARGET) -> int:
    """How many of `n` out-of-scope rows may answer: `n - ceil(reject_target * n)`, exactly.

    In floating point `100 * (1 - 0.9)` floors to 9, where the rule's budget for
    100 rows at 0.9 is 10; and `0.55 * 100` ceils to 56, not 55.
    """
    return n - math.ceil(Fraction(repr(reject_target)) * n)


def threshold_reject_target(
    top: Sequence[float], forced: Sequence[bool], reject_target: float = REJECT_TARGET
) -> float:
    """The lowest observed top probability at which at most `max_answered` rows answer.

    `top` and `forced` are per out-of-scope calibration row: its top
    probability, and whether its top option is the `none_option`, which
    abstains whatever the threshold. When no observed value is high enough, the
    next float above the highest, so that none answers. When the rows that
    could answer are already few enough, 0.0: every top probability is at or
    above it, so every row may answer -- the measured rule's `-inf`, written as
    a number JSON has. The section is read by a JSON decoder, and `-Infinity`
    is not JSON.
    """
    allowed = max_answered(len(top), reject_target)
    free = sorted(p for p, f in zip(top, forced, strict=True) if not f)
    if len(free) <= allowed:
        return 0.0
    for i, value in enumerate(free):
        if i > 0 and value == free[i - 1]:
            continue
        if len(free) - i <= allowed:
            return value
    return math.nextafter(free[-1], math.inf)


def min_certifiable_rows(target_error: float = ERROR_BUDGET, delta: float = CERTIFY_DELTA) -> int:
    """The fewest answered rows that can show an error of at most `target_error` at all.

    With no error among `n` rows the test rejects when `(1 - target_error) ** n
    <= delta`: 59 rows for 5 % at 0.05. Fewer rows cannot certify any threshold.
    """
    n = 1
    while _binomial_cdf(0, n, target_error) > delta:
        n += 1
    return n


def certification_split(n: int) -> tuple[list[int], list[int]]:
    """(temperature rows, certification rows): indices into `n` in-scope rows, by a fixed shuffle.

    The shuffle never sees a label, so the certification rows' order by top
    probability does not depend on their own labels. Both parts are non-empty
    when `n >= 2`.
    """
    order = list(range(n))
    random.Random(SPLIT_SEED).shuffle(order)
    k = round(TEMPERATURE_SHARE * n)
    k = max(1, min(k, n - 1)) if n >= 2 else n
    return sorted(order[:k]), sorted(order[k:])


@dataclass(frozen=True)
class Certification:
    """What fixed-sequence testing found on the certification rows."""

    # The lowest certified top probability; `None` when nothing was certified.
    threshold: float | None
    # Rows that can answer (top option not the none_option).
    rows: int
    # The first candidate tested: how many rows it answers and how many of them err.
    start_rows: int
    start_errors: int
    # The candidate certified: how many rows it answers and how many of them err.
    answered: int
    errors: int
    # Whether the certified threshold is `ANSWER_EVERY_ROW`: the sequence went
    # past the lowest observed top probability.
    every_row: bool = False


def threshold_certified(
    top: Sequence[float],
    correct: Sequence[bool],
    forced: Sequence[bool],
    target_error: float = ERROR_BUDGET,
    delta: float = CERTIFY_DELTA,
) -> Certification:
    """The lowest top probability certified, by fixed-sequence testing, to err within budget.

    Rows sent to the none_option abstain whatever the threshold and are left
    out. The rest by descending top probability; a candidate is each distinct
    value, answering every row at or above it (rows tied at a value answer
    together: counted one at a time, two rows at 0.9, one right and one wrong,
    once passed a 5 % budget and then answered both). The sequence starts at
    the first candidate answering at least half of these rows and at least
    `min_certifiable_rows`, and goes down while `P(Binomial(answered,
    target_error) <= errors) <= delta`. When the lowest observed value is
    certified, the threshold is `ANSWER_EVERY_ROW` (the module docstring, "When
    the sequence reaches the bottom").
    """
    rows = [(p, ok) for p, ok, f in zip(top, correct, forced, strict=True) if not f]
    rows.sort(key=lambda r: -r[0])
    start = max(math.ceil(len(rows) / 2), min_certifiable_rows(target_error, delta))
    errors = 0
    found: float | None = None
    first: tuple[int, int] | None = None
    last = (0, 0)
    for size, (value, ok) in enumerate(rows, 1):
        errors += not ok
        last_of_its_value = size == len(rows) or rows[size][0] != value
        if not last_of_its_value or size < start:
            continue
        if first is None:
            first = (size, errors)
        if _binomial_cdf(errors, size, target_error) > delta:
            break
        found, last = value, (size, errors)
    start_rows, start_errors = first if first is not None else (len(rows), errors)
    # The candidate after the last observed one answers the same certification
    # rows, so the same test, already passed, is its test.
    every_row = found is not None and last[0] == len(rows)
    return Certification(
        threshold=ANSWER_EVERY_ROW if every_row else found,
        rows=len(rows),
        start_rows=start_rows,
        start_errors=start_errors,
        answered=last[0],
        errors=last[1],
        every_row=every_row,
    )


def threshold_text(value: float) -> str:
    """A threshold with the digits that tell it from its neighbours: four decimals, and as many
    more as it takes to show how far below 1 it is. 0.99995 printed as "1.0000" read as a
    threshold no answer can reach."""
    gap = 1.0 - value
    decimals = 4
    if 0.0 < gap < 1e-4:
        # Two significant digits of the gap to 1.
        decimals = min(17, 1 - math.floor(math.log10(gap)))
    return f"{value:.{decimals}f}"


def answers(top: float, forced: bool, threshold: float | None) -> bool:
    """Whether a row answers rather than abstains."""
    return not forced and threshold is not None and top >= threshold


@dataclass(frozen=True)
class Fit:
    """What `verify` fits on calibration rows, and what the bundle carries."""

    temperature: float
    # Choice only; `None` for Noul and Score.
    rule: str | None
    abstain_below: float | None
    in_scope_rows: int
    out_of_scope_rows: int
    nll: float
    nll_at_1: float
    # How many in-scope rows the temperature was fitted on: all of them, but under
    # the error budget its share, when the other rows can certify a threshold.
    temperature_rows: int | None = None
    # The error budget only: what certified the threshold.
    certification: Certification | None = None
    # Why the temperature is not one fitted on its rows, under any rule and for
    # any kind: the bottom of the grid, or (error budget) a fit refused.
    temperature_note: str | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "temperature": self.temperature,
            "rule": self.rule,
            "abstain_below": self.abstain_below,
            "in_scope_rows": self.in_scope_rows,
            "out_of_scope_rows": self.out_of_scope_rows,
            "temperature_rows": self.temperature_rows,
            "temperature_note": self.temperature_note,
            "nll": self.nll,
            "nll_at_temperature_1": self.nll_at_1,
            # The note calls the threshold certified: only a fit that has one carries it.
            "note": C1_NOTE if self.rule == C1 and self.abstain_below is not None else None,
        }
        if self.certification is not None:
            c = self.certification
            out["certification"] = {
                "method": "fixed-sequence test from the median, exact binomial tail",
                "confidence": 1 - CERTIFY_DELTA,
                "rows": c.rows,
                "start_rows": c.start_rows,
                "start_errors": c.start_errors,
                "answered": c.answered,
                "errors": c.errors,
                "answers_every_row": c.every_row,
                "error_upper_bound_95": upper_bound(c.errors, c.answered) if c.answered else None,
            }
        return out


def fit(
    kind: str,
    scores: Sequence[Sequence[float]],
    targets: Sequence[int],
    none_index: int | None,
) -> Fit:
    """Fit the temperature and, for Choice, the threshold on calibration rows.

    `targets` are option indices; a row whose target is `none_index` is out of
    scope. The temperature is fitted on the in-scope rows alone, as measured.
    """
    _check(scores, "calibration")
    if len(scores) != len(targets):
        raise CalibrationError(f"{len(scores)} calibration rows but {len(targets)} targets")
    in_scope = [i for i, t in enumerate(targets) if t != none_index]
    outside = [i for i, t in enumerate(targets) if t == none_index]
    if not in_scope:
        raise CalibrationError("the calibration rows have no in-scope row to fit a temperature on")
    rule: str | None = None
    if kind == "choice":
        rule = C2 if outside else C1
    # Under the error budget the temperature is fitted on a share of the in-scope
    # rows and the threshold certified on the rest; otherwise on all of them.
    for_threshold: list[int] = []
    for_temperature = in_scope
    can_certify = False
    if rule == C1:
        t_part, c_part = certification_split(len(in_scope))
        for_threshold = [in_scope[j] for j in c_part]
        free = [i for i in for_threshold if argmax(scores[i]) != none_index]
        # With fewer rows that can answer than could show the budget at all,
        # nothing is certified whatever the temperature; it is then fitted on
        # every in-scope row, for the checks verify still runs.
        can_certify = len(free) >= min_certifiable_rows()
        if can_certify:
            for_temperature = [in_scope[j] for j in t_part]
    rows = [scores[i] for i in for_temperature]
    wanted = [targets[i] for i in for_temperature]
    temperature_note: str | None = None
    refusal: str | None = None
    # A temperature the rows cannot give is replaced, never fitted on the rows a
    # threshold is then read off: the certification rows' order, and the
    # out-of-scope rows' top probabilities, must not depend on their labels.
    try:
        temperature = fit_temperature(rows, wanted)
    except TemperatureAtFloor:
        # Under every rule: a model that separates its options on every row is
        # not a fault (module docstring, "The temperature"). The value is chosen
        # without any label either way, so it is taken whatever made the floor
        # the best; the note says which it was.
        temperature = FALLBACK_TEMPERATURE
        unseparated = sum(not _separates(row, t) for row, t in zip(rows, wanted, strict=True))
        why = (
            "every target scores above every other option, so the NLL keeps falling as the "
            "temperature does, no temperature fits best, and more rows like them would not give "
            "one"
            if not unseparated
            else f"{unseparated} of them score another option at or above their target, so "
            "the best temperature, if there is one, lies below the grid"
        )
        temperature_note = (
            f"the NLL of the {len(rows)} in-scope rows the temperature is fitted on is lowest at "
            f"the bottom of the grid, {T_LOW}: {why}. The scores' own scale, temperature "
            f"{FALLBACK_TEMPERATURE:g}, is used instead"
        )
    except CalibrationError as exc:
        if rule != C1:
            raise
        temperature = FALLBACK_TEMPERATURE
        refusal = str(exc)
        if not can_certify:
            # Nothing would be certified anyway; the temperature the checks then
            # use is still not one fitted, and is said to be so.
            temperature_note = (
                f"the temperature could not be fitted on the {len(rows)} in-scope rows ({exc}); "
                f"temperature {FALLBACK_TEMPERATURE:g} is used for the checks that follow"
            )
    nll, nll_at_1 = mean_nll(rows, wanted, temperature), mean_nll(rows, wanted, 1.0)
    threshold: float | None = None
    certified: Certification | None = None

    def signals(indices: Sequence[int]) -> tuple[list[float], list[bool]]:
        probs = [softmax(scores[i], temperature) for i in indices]
        return [max(p) for p in probs], [argmax(scores[i]) == none_index for i in indices]

    if rule == C2:
        top, forced = signals(outside)
        threshold = threshold_reject_target(top, forced)
        if threshold > 1.0:
            saturated = sum(p >= 1.0 and not f for p, f in zip(top, forced, strict=True))
            raise CalibrationError(
                f"no threshold rejects enough out-of-scope calibration rows: {saturated} of "
                f"the {len(outside)} have top probability 1.0 on an in-scope option, and at "
                f"most {max_answered(len(outside))} may answer. The only threshold left is "
                "above 1.0, which abstains on every input"
            )
    elif rule == C1:
        top, forced = signals(for_threshold)
        correct = [argmax(scores[i]) == targets[i] for i in for_threshold]
        if can_certify and refusal is None:
            certified = threshold_certified(top, correct, forced)
        else:
            free_rows = sum(not f for f in forced)
            free_errors = sum(not ok for ok, f in zip(correct, forced, strict=True) if not f)
            certified = Certification(None, free_rows, free_rows, free_errors, 0, 0)
        threshold = certified.threshold
    result = Fit(
        temperature=temperature,
        rule=rule,
        abstain_below=threshold,
        in_scope_rows=len(in_scope),
        out_of_scope_rows=len(outside),
        nll=nll,
        nll_at_1=nll_at_1,
        temperature_rows=len(for_temperature),
        certification=certified,
        temperature_note=temperature_note,
    )
    if certified is not None and threshold is None:
        why = _not_certified(
            certified,
            len(for_threshold),
            len(for_temperature),
            len(in_scope),
            refusal if can_certify else None,
        )
        raise NoCertifiedThreshold(why, result)
    return result


def _not_certified(
    c: Certification,
    certification_rows: int,
    temperature_rows: int,
    in_scope_rows: int,
    refusal: str | None,
) -> str:
    """Why no threshold was certified, and what would help."""
    need = min_certifiable_rows()
    head = (
        f"no certifiable threshold: no abstention threshold could be shown, with "
        f"{1 - CERTIFY_DELTA:.0%} confidence, to keep the error on answered rows within "
        f"{ERROR_BUDGET:.0%}. Certification was tried on {certification_rows} of the "
        f"{in_scope_rows} in-scope calibration rows, of which {c.rows} can answer"
    )
    if refusal is not None:
        why = (
            f"; the temperature could not be fitted on the {temperature_rows} of the "
            f"{in_scope_rows} in-scope calibration rows it is fitted on: {refusal}"
        )
    elif certification_rows == 0:
        why = "; no in-scope calibration row is left to certify on"
    elif c.rows == 0:
        why = "; every one of them has the none_option as its top option"
    elif c.rows < need:
        why = (
            f"; fewer than {need} rows cannot show {ERROR_BUDGET:.0%} at that confidence even "
            "with no error among them"
        )
    else:
        bound = upper_bound(c.start_errors, c.start_rows)
        why = (
            f"; the most confident {c.start_rows} of those, where the test starts, erred "
            f"{c.start_errors} times, and the {1 - CERTIFY_DELTA:.0%} upper bound on that error "
            f"is {bound:.4f}"
        )
    return (
        head
        + why
        + ". More calibration rows narrow the bound: `prepare --calibration-size` sets how many "
        "a decision split keeps"
    )


# ---------------------------------------------------------------------------
# One-sided Clopper-Pearson bounds, for the held-out check
# ---------------------------------------------------------------------------


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    terms = [
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * log_p
        + (n - i) * log_q
        for i in range(k + 1)
    ]
    top = max(terms)
    return min(1.0, math.exp(top) * math.fsum(math.exp(t - top) for t in terms))


def _bisect(f, lo: float, hi: float) -> float:
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def upper_bound(k: int, n: int, alpha: float = 0.05) -> float:
    """The one-sided (1 - alpha) Clopper-Pearson upper bound on a proportion seen `k` of `n`."""
    if n <= 0:
        raise CalibrationError("a bound needs at least one row")
    if k >= n:
        return 1.0
    return _bisect(lambda p: _binomial_cdf(k, n, p) <= alpha, k / n, 1.0)


def lower_bound(k: int, n: int, alpha: float = 0.05) -> float:
    """The one-sided (1 - alpha) Clopper-Pearson lower bound on a proportion seen `k` of `n`."""
    if n <= 0:
        raise CalibrationError("a bound needs at least one row")
    if k <= 0:
        return 0.0
    # P(X >= k) = 1 - P(X <= k - 1) rises with p; the bound is where it reaches alpha.
    return _bisect(lambda p: 1.0 - _binomial_cdf(k - 1, n, p) >= alpha, 0.0, k / n)
