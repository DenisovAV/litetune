"""Temperature, thresholds and bounds for option scores, in pure Python."""

from __future__ import annotations

import math
import random

import pytest

from litetune import calibration as C


def test_softmax_is_shift_invariant_and_sums_to_one():
    p = C.softmax([1000.0, 999.0, 998.0])
    assert math.isclose(sum(p), 1.0)
    assert p == C.softmax([2.0, 1.0, 0.0])


def test_a_higher_temperature_flattens():
    assert max(C.softmax([2.0, 0.0], 2.0)) < max(C.softmax([2.0, 0.0], 1.0))


def test_argmax_takes_the_first_maximum():
    assert C.argmax([1.0, 3.0, 3.0]) == 1


def _rows_at(
    temperature: float, n: int, seed: int = 0, spread: float = 3.0
) -> tuple[list[list[float]], list[int]]:
    """Scores whose targets are drawn from softmax(scores / temperature)."""
    rng = random.Random(seed)
    rows, targets = [], []
    for _ in range(n):
        row = [rng.gauss(0.0, spread) for _ in range(6)]
        p = C.softmax(row, temperature)
        targets.append(rng.choices(range(6), weights=p)[0])
        rows.append(row)
    return rows, targets


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.5])
def test_the_fit_recovers_the_temperature_the_targets_were_drawn_at(temperature):
    rows, targets = _rows_at(temperature, 4000)
    fitted = C.fit_temperature(rows, targets)
    assert abs(math.log(fitted / temperature)) < 0.1


def test_the_fitted_temperature_is_no_worse_than_its_neighbours():
    rows, targets = _rows_at(1.7, 500, seed=3)
    t = C.fit_temperature(rows, targets)
    at = C.mean_nll(rows, targets, t)
    assert at <= C.mean_nll(rows, targets, t * 1.01)
    assert at <= C.mean_nll(rows, targets, t / 1.01)


def test_the_out_of_scope_budget_is_counted_exactly():
    """In floating point 100 * (1 - 0.9) floors to 9; the rule allows 10."""
    assert C.max_answered(100) == 10
    assert C.max_answered(101) == 10
    assert C.max_answered(9) == 0


def test_the_reject_target_threshold_lets_at_most_the_budget_answer():
    top = [i / 100 for i in range(100)]
    threshold = C.threshold_reject_target(top, [False] * 100)
    assert threshold == 0.9
    assert sum(C.answers(p, False, threshold) for p in top) == 10


def test_rows_sent_to_the_none_option_count_as_rejected():
    top = [i / 100 for i in range(100)]
    forced = [i >= 50 for i in range(100)]  # the confident half already abstains
    threshold = C.threshold_reject_target(top, forced)
    assert threshold == 0.4
    assert sum(C.answers(p, f, threshold) for p, f in zip(top, forced, strict=True)) == 10


def test_when_few_enough_could_answer_every_one_may():
    forced = [True] * 95 + [False] * 5
    # 0.0, not -inf: every probability is at or above it, and it is JSON.
    assert C.threshold_reject_target([0.5] * 100, forced) == 0.0


def test_ties_at_the_top_push_the_threshold_past_them():
    top = [0.99] * 20 + [0.1] * 80
    threshold = C.threshold_reject_target(top, [False] * 100)
    assert threshold > 0.99
    assert not any(C.answers(p, False, threshold) for p in top)


def test_59_rows_are_the_fewest_that_can_show_five_percent():
    assert C.min_certifiable_rows() == 59
    assert 0.95**59 <= 0.05 < 0.95**58
    # Two rows, no error, half-way odds: P = 0.25 exactly, which rejects at 0.25.
    assert C.min_certifiable_rows(0.5, 0.25) == 2


def _descending(n: int) -> list[float]:
    return [1 - i / (2 * n) for i in range(n)]


def test_the_sequence_starts_at_the_median_so_an_error_at_the_top_does_not_stop_it():
    # 1 error in 59 rows cannot be certified (P = 0.199); 1 in 100, where a
    # sequence from the median of 200 rows starts, can (P = 0.037).
    top = _descending(200)
    correct = [False] + [True] * 199
    c = C.threshold_certified(top, correct, [False] * 200)
    assert (c.start_rows, c.start_errors) == (100, 1)
    # Every row certified: the candidate after the last answers every row.
    assert c.threshold == C.ANSWER_EVERY_ROW and c.every_row
    assert (c.answered, c.errors) == (200, 1)


def test_the_sequence_stops_at_the_first_candidate_it_cannot_certify():
    # Thirty errors just below the median stop the test; the full 1,000 rows,
    # 30 errors, would pass on their own, and must not be reached.
    top = _descending(1000)
    correct = [True] * 1000
    for i in range(500, 530):
        correct[i] = False
    assert C._binomial_cdf(30, 1000, C.ERROR_BUDGET) <= C.CERTIFY_DELTA
    c = C.threshold_certified(top, correct, [False] * 1000)
    assert c.threshold is not None and 500 <= c.answered < 530
    assert c.threshold == top[c.answered - 1]
    assert C._binomial_cdf(c.errors, c.answered, C.ERROR_BUDGET) <= C.CERTIFY_DELTA
    assert C._binomial_cdf(c.errors + 1, c.answered + 1, C.ERROR_BUDGET) > C.CERTIFY_DELTA


def test_no_threshold_when_the_first_test_fails():
    top = _descending(200)
    correct = [False] * 10 + [True] * 190  # 10 errors in the first 100: P = 0.58
    c = C.threshold_certified(top, correct, [False] * 200)
    assert c.threshold is None
    assert (c.start_rows, c.start_errors) == (100, 10)


def test_fewer_rows_than_can_certify_give_no_threshold_even_without_an_error():
    c = C.threshold_certified(_descending(58), [True] * 58, [False] * 58)
    assert c.threshold is None and c.rows == 58


def test_rows_sent_to_the_none_option_are_left_out_of_the_certification():
    # The none_option row at the top is wrong; left out, 120 correct rows remain.
    top = [0.999] + _descending(120)
    correct = [False] + [True] * 120
    forced = [True] + [False] * 120
    c = C.threshold_certified(top, correct, forced)
    assert c.rows == 120 and c.errors == 0 and c.threshold == C.ANSWER_EVERY_ROW


def test_rows_tied_at_a_value_are_one_candidate():
    # 150 rows tied at 1.0 are the first candidate: it answers at least half.
    top = [1.0] * 150 + [0.9 - i / 1000 for i in range(50)]
    c = C.threshold_certified(top, [True] * 200, [False] * 200)
    assert c.start_rows == 150


def test_a_saturated_softmax_does_not_hide_errors_at_one():
    # 120 rows at 1.0, three of them wrong (P = 0.15 at 120): taken together the
    # candidate fails, though the first 117 alone would pass.
    top = [1.0] * 120 + [0.5] * 10
    correct = [True] * 117 + [False] * 3 + [True] * 10
    assert C.threshold_certified(top, correct, [False] * 130).threshold is None


def test_the_split_is_fixed_disjoint_and_takes_the_temperature_share():
    t, c = C.certification_split(500)
    assert len(t) == 150 and len(c) == 350
    assert sorted(t + c) == list(range(500))
    assert C.certification_split(500) == (t, c)
    t2, c2 = C.certification_split(2)
    assert len(t2) == 1 and len(c2) == 1


def test_a_choice_fit_with_out_of_scope_rows_uses_the_reject_target():
    rows, targets = _rows_at(1.0, 300)
    oos = [[0.0, 0.0, 0.0, 0.0, 0.0, -float(i % 7)] for i in range(40)]
    fit = C.fit("choice", rows + oos, targets + [5] * 40, none_index=5)
    assert fit.rule == C.C2
    assert fit.in_scope_rows == len([t for t in targets if t != 5])
    assert fit.out_of_scope_rows == 40 + targets.count(5)
    assert fit.abstain_below is not None
    assert fit.as_dict()["note"] is None


def test_a_choice_fit_without_them_uses_the_error_budget_and_says_what_it_cannot_do():
    rows, targets = _rows_at(1.0, 300, spread=6.0)
    fit = C.fit("choice", rows, targets, none_index=None)
    assert fit.rule == C.C1
    assert fit.as_dict()["note"] == C.C1_NOTE
    assert fit.temperature_rows == 90
    cert = fit.as_dict()["certification"]
    assert cert["rows"] == 210 and cert["confidence"] == 0.95
    assert cert["error_upper_bound_95"] <= C.ERROR_BUDGET


def test_the_error_budget_fits_its_temperature_on_its_share_alone():
    """The certification rows' labels must not move the temperature: that is what keeps
    their order by top probability independent of them."""
    rows, targets = _rows_at(1.0, 300, spread=6.0)
    t_part, c_part = C.certification_split(len(rows))
    relabelled = list(targets)
    for i in c_part:
        relabelled[i] = (targets[i] + 1) % 6
    a = C.fit_temperature([rows[i] for i in t_part], [targets[i] for i in t_part])
    with pytest.raises(C.NoCertifiedThreshold):
        C.fit("choice", rows, relabelled, none_index=None)
    assert C.fit("choice", rows, targets, none_index=None).temperature == a


def test_the_temperature_without_the_error_budget_uses_every_in_scope_row():
    rows, targets = _rows_at(1.0, 100)
    assert C.fit("score", rows, targets, none_index=None).temperature == C.fit_temperature(
        rows, targets
    )


def test_no_certifiable_threshold_is_its_own_refusal_and_says_what_helps():
    rows, targets = _rows_at(1.0, 300)  # spread 3: not confident enough to certify
    with pytest.raises(C.NoCertifiedThreshold) as raised:
        C.fit("choice", rows, targets, none_index=None)
    message = str(raised.value)
    assert isinstance(raised.value, C.CalibrationError)
    assert message.startswith("no certifiable threshold")
    assert "the most confident 105 of those" in message
    assert "prepare --calibration-size" in message
    fit = raised.value.fit
    assert fit.abstain_below is None and fit.temperature_rows == 90
    cert = fit.as_dict()["certification"]
    assert (cert["start_rows"], cert["rows"]) == (105, 210)


@pytest.mark.parametrize("kind", ["noul", "score"])
def test_noul_and_score_get_a_temperature_and_no_threshold(kind):
    rows, targets = _rows_at(1.0, 100)
    fit = C.fit(kind, rows, targets, none_index=None)
    assert fit.rule is None and fit.abstain_below is None


def test_the_temperature_is_fitted_on_in_scope_rows_alone():
    rows, targets = _rows_at(1.0, 200)
    noise = [[3.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 50
    with_noise = C.fit("choice", rows + noise, targets + [5] * 50, none_index=5)
    in_scope = [i for i, t in enumerate(targets) if t != 5]
    assert with_noise.temperature == C.fit_temperature(
        [rows[i] for i in in_scope], [targets[i] for i in in_scope]
    )


def test_scores_that_are_not_finite_are_refused():
    with pytest.raises(C.CalibrationError, match="not finite"):
        C.fit("choice", [[0.0, math.nan]], [0], None)


def test_rows_of_different_widths_are_refused():
    with pytest.raises(C.CalibrationError, match="row 1 has 3 scores"):
        C.fit("choice", [[0.0, 1.0], [0.0, 1.0, 2.0]], [0, 1], None)


def test_calibration_with_no_in_scope_row_is_refused():
    with pytest.raises(C.CalibrationError, match="no in-scope row"):
        C.fit("choice", [[0.0, 1.0]], [1], none_index=1)


def test_too_few_calibration_rows_can_certify_nothing():
    # Forty rows: 28 to certify on, fewer than the 59 that could show 5 % at all.
    rows, targets = _rows_at(1.0, 40, spread=6.0)
    with pytest.raises(C.NoCertifiedThreshold, match="fewer than 59 rows cannot show 5%"):
        C.fit("choice", rows, targets, none_index=None)


def test_an_error_budget_with_every_row_on_the_none_option_says_so():
    # In scope, every row's target a close second to the none_option (index 1),
    # and a far third that keeps the temperature inside the grid.
    rows = [[2.0, 2.5, -10.0], [1.0, 1.4, -8.0], [3.0, 3.3, -9.0], [0.5, 1.0, -7.0]]
    with pytest.raises(C.NoCertifiedThreshold, match="none_option as its top option") as raised:
        C.fit("choice", rows, [0, 0, 0, 0], none_index=1)
    fit = raised.value.fit
    assert fit.abstain_below is None and fit.rule == C.C1
    # Nothing could be certified, so the temperature is fitted on every in-scope row.
    assert fit.temperature_rows == 4


def test_rows_that_rank_their_targets_first_with_room_to_spare_are_refused():
    # Every target leads by at least 4 nats: the NLL falls all the way to the
    # bottom of the grid, where every answer reads as certain.
    rows = [[4.0 + i, 0.0, 0.0] for i in range(30)]
    with pytest.raises(C.CalibrationError, match="temperatures is its bottom"):
        C.fit_temperature(rows, [0] * 30)


def test_scores_that_say_nothing_about_the_targets_are_refused():
    rows = [[float(i % 3), 0.0, 0.0] for i in range(30)]
    with pytest.raises(C.CalibrationError, match="temperatures is its top"):
        C.fit_temperature(rows, [1 if i % 3 else 2 for i in range(30)])


def test_rows_that_score_every_option_alike_are_refused():
    with pytest.raises(C.CalibrationError, match="same at every temperature"):
        C.fit_temperature([[1.0, 1.0, 1.0]] * 5, [0, 1, 2, 0, 1])


def test_out_of_scope_rows_answered_with_certainty_are_refused_not_given_a_threshold_above_one():
    # Three in-scope rows fit an inside temperature; of five out-of-scope rows
    # none may answer, and one is read as option 0 with a 60-nat lead.
    rows = [[2.0, 0.0, 0.0], [0.0, 1.5, 0.0], [1.0, 0.0, 0.3], [0.2, 1.0, 0.0]]
    outside = [[60.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.5]]
    with pytest.raises(C.CalibrationError, match="above 1.0, which abstains on every input"):
        C.fit("choice", rows + outside, [0, 1, 0, 0] + [2] * 5, none_index=2)


@pytest.mark.parametrize("n", [1, 10, 59, 300])
def test_with_no_successes_the_upper_bound_is_its_closed_form(n):
    assert math.isclose(C.upper_bound(0, n), 1 - 0.05 ** (1 / n), rel_tol=1e-9)


@pytest.mark.parametrize("n", [1, 10, 59, 300])
def test_with_all_successes_the_lower_bound_is_its_closed_form(n):
    assert math.isclose(C.lower_bound(n, n), 0.05 ** (1 / n), rel_tol=1e-9)


@pytest.mark.parametrize(("k", "n"), [(5, 100), (1, 3), (40, 50), (300, 1000)])
def test_each_bound_is_where_the_tail_reaches_alpha(k, n):
    upper, lower = C.upper_bound(k, n), C.lower_bound(k, n)
    assert lower < k / n < upper
    assert math.isclose(C._binomial_cdf(k, n, upper), 0.05, rel_tol=1e-6)
    assert math.isclose(1 - C._binomial_cdf(k - 1, n, lower), 0.05, rel_tol=1e-6)


def test_fifty_nine_clean_rows_are_the_fewest_that_show_a_five_percent_error():
    assert C.upper_bound(0, 59) <= 0.05 < C.upper_bound(0, 58)


def test_the_budget_is_exact_where_floating_point_is_not():
    """0.55 * 100 is 55.00000000000001 in floating point, whose ceiling is 56."""
    assert C.max_answered(100, 0.55) == 45


def test_the_refinement_finds_the_minimum_between_grid_points():
    rows, targets = _rows_at(1.7, 500, seed=3)
    t = C.fit_temperature(rows, targets)
    dense = [t * math.exp(i / 2000 - 0.05) for i in range(201)]
    best = min(C.mean_nll(rows, targets, x) for x in dense)
    assert C.mean_nll(rows, targets, t) <= best + 1e-9


def test_the_split_mixes_a_calibration_file_grouped_by_label():
    # A file of 100 rows per label in label order: taking the first 30 % would
    # fit the temperature on one label alone.
    targets = [t for t in range(3) for _ in range(100)]
    t_part, c_part = C.certification_split(len(targets))
    assert {targets[i] for i in t_part} == {0, 1, 2}
    assert {targets[i] for i in c_part} == {0, 1, 2}


def test_a_tail_exactly_at_delta_is_certified():
    # The test rejects "error above budget" when P(X <= errors) <= delta, equality
    # included. Of 200 rows the first candidate answers 100, one of them wrong.
    top = _descending(200)
    correct = [False] + [True] * 199
    at = C._binomial_cdf(1, 100, C.ERROR_BUDGET)
    assert C.threshold_certified(top, correct, [False] * 200, delta=at).every_row
    below = math.nextafter(at, 0.0)
    assert C.threshold_certified(top, correct, [False] * 200, delta=below).threshold is None


def test_the_split_is_pinned():
    """A change to the shuffle moves every certified threshold: it must be deliberate."""
    assert C.certification_split(10) == ([1, 7, 8], [0, 2, 3, 4, 5, 6, 9])


def test_the_sequence_never_starts_below_59_rows():
    # Half of 100 is 50: the start is the 59 that can show 5 % at all.
    top = _descending(100)
    c = C.threshold_certified(top, [True] * 100, [False] * 100)
    assert c.start_rows == 59 and c.threshold == C.ANSWER_EVERY_ROW


def test_the_median_is_taken_up_and_over_the_rows_that_can_answer():
    top = _descending(201)
    assert C.threshold_certified(top, [True] * 201, [False] * 201).start_rows == 101
    # 120 rows that can answer and one sent to the none_option: the start is 60.
    top = [0.999] + _descending(120)
    forced = [True] + [False] * 120
    assert C.threshold_certified(top, [False] + [True] * 120, forced).start_rows == 60


def _accurate(n: int, wrong: set[int]) -> tuple[list[list[float]], list[int]]:
    """Rows whose target wins by 1 to 6 nats, except the rows in `wrong`, which lose."""
    rows = [[1.0 + (i * 7) % 50 / 10, 0.0, -1.0] for i in range(n)]
    return rows, [1 if i in wrong else 0 for i in range(n)]


def test_an_error_free_temperature_share_takes_temperature_1_and_still_certifies():
    """A very accurate model: no error among the temperature's rows, whose NLL then falls to
    the bottom of the grid. The fit takes temperature 1, says so, and certifies."""
    t_part, c_part = C.certification_split(300)
    rows, targets = _accurate(300, wrong=set(c_part[:3]))
    with pytest.raises(C.TemperatureAtFloor):
        C.fit_temperature([rows[i] for i in t_part], [targets[i] for i in t_part])
    fit = C.fit("choice", rows, targets, none_index=None)
    assert fit.temperature == C.FALLBACK_TEMPERATURE == 1.0
    assert fit.temperature_note is not None and "temperature 1" in fit.temperature_note
    assert fit.as_dict()["temperature_note"] == fit.temperature_note
    assert fit.abstain_below is not None


def test_a_temperature_the_share_cannot_give_otherwise_is_no_certifiable_threshold():
    # Every option scored alike: the NLL is flat, so no temperature can be fitted.
    rows = [[0.0, 0.0, 0.0]] * 300
    with pytest.raises(C.NoCertifiedThreshold) as raised:
        C.fit("choice", rows, [0] * 300, none_index=None)
    message = str(raised.value)
    assert "the temperature could not be fitted on the 90 of the 300" in message
    assert "is the same at every temperature" in message


def test_one_calibration_row_leaves_nothing_to_certify_on():
    with pytest.raises(C.NoCertifiedThreshold, match="no in-scope calibration row is left"):
        C.fit("choice", [[1.0, 0.0]], [0], none_index=None)


# ---------------------------------------------------------------------------
# A model that separates its options on every row (audit 2026-12-17)
# ---------------------------------------------------------------------------


def _separated(n: int, width: int = 3) -> tuple[list[list[float]], list[int]]:
    """Rows whose target, option 0, wins by 4 to 8 nats: the NLL falls to the grid's bottom."""
    return [[0.0] + [-4.0 - (i % 5)] * (width - 1) for i in range(n)], [0] * n


def test_a_bottom_temperature_is_not_a_refusal_under_the_reject_target():
    rows, targets = _separated(40, width=4)
    # Out of scope (target 3, the none_option), each sent to the none_option.
    outside = [[-6.0, -6.0, -6.0, 0.0]] * 10
    fit = C.fit("choice", rows + outside, targets + [3] * 10, none_index=3)
    assert fit.rule == C.C2
    assert fit.temperature == C.FALLBACK_TEMPERATURE
    assert fit.temperature_note is not None and "no temperature fits best" in fit.temperature_note
    assert "every target scores above every other option" in fit.temperature_note
    assert fit.abstain_below == 0.0


@pytest.mark.parametrize("kind", ["noul", "score"])
def test_a_bottom_temperature_is_not_a_refusal_without_a_threshold(kind):
    rows, targets = _separated(30, width=2)
    fit = C.fit(kind, rows, targets, none_index=None)
    assert fit.temperature == C.FALLBACK_TEMPERATURE and fit.temperature_note is not None


def test_the_bottom_temperature_message_does_not_ask_for_more_rows():
    rows, targets = _separated(30)
    with pytest.raises(C.TemperatureAtFloor) as raised:
        C.fit_temperature(rows, targets)
    assert "more calibration rows" not in str(raised.value)
    assert "no best temperature to fit" in str(raised.value)


def test_other_temperatures_the_rows_cannot_give_are_still_refused_under_the_reject_target():
    # Every option scored alike: no temperature at all, which is not the floor.
    rows = [[0.0, 0.0, 0.0]] * 10 + [[0.0, 0.0, 1.0]] * 5
    with pytest.raises(C.CalibrationError, match="same at every temperature"):
        C.fit("choice", rows, [0] * 10 + [2] * 5, none_index=2)


def test_an_error_free_certification_answers_every_row():
    rows, targets = _separated(300)
    fit = C.fit("choice", rows, targets, none_index=None)
    assert fit.rule == C.C1 and fit.temperature == C.FALLBACK_TEMPERATURE
    # Not the least confident certification row's top probability, which is
    # just under 1 and would refuse correct answers a little less sure.
    assert fit.abstain_below == C.ANSWER_EVERY_ROW == 0.0
    assert fit.certification is not None and fit.certification.every_row
    assert fit.as_dict()["certification"]["answers_every_row"] is True
    assert fit.certification.answered == fit.certification.rows


def test_the_candidate_after_the_last_is_tested_on_the_same_rows_as_the_last():
    # One wrong row at the very bottom of 200: 3 errors in 200 pass at 5 %, so
    # the lowest observed value certifies and so does answering every row.
    top = _descending(200)
    correct = [True] * 197 + [False] * 3
    c = C.threshold_certified(top, correct, [False] * 200)
    assert C._binomial_cdf(3, 200, C.ERROR_BUDGET) <= C.CERTIFY_DELTA
    assert c.every_row and c.threshold == 0.0 and (c.answered, c.errors) == (200, 3)
    # Errors enough at the bottom to stop the test there: the bottom is not reached.
    correct = [True] * 185 + [False] * 15
    c = C.threshold_certified(top, correct, [False] * 200)
    assert not c.every_row and c.threshold is not None and c.threshold > 0.0
    assert c.answered < 200


def test_rows_tied_at_the_bottom_are_answered_by_the_candidate_after_them():
    top = [0.99] * 100 + [0.9] * 100
    c = C.threshold_certified(top, [True] * 200, [False] * 200)
    assert c.every_row and c.threshold == 0.0


def test_a_threshold_is_printed_with_the_digits_that_tell_it_from_one():
    assert C.threshold_text(0.9999537417177994) == "0.999954"
    assert C.threshold_text(0.71031) == "0.7103"
    assert C.threshold_text(0.0) == "0.0000"
    assert C.threshold_text(1.0) == "1.0000"
    assert float(C.threshold_text(1 - 1e-9)) < 1.0


def test_a_bottom_row_that_stops_the_sequence_keeps_the_threshold_above_it():
    # 1 error in the 99 most confident of 100 passes; the 100th, also wrong,
    # fails the test: the bottom is not certified, and neither is every row.
    top = _descending(100)
    correct = [True] * 98 + [False] * 2
    c = C.threshold_certified(top, correct, [False] * 100)
    assert not c.every_row and c.threshold == top[98]
    assert (c.answered, c.errors) == (99, 1)


def test_a_certification_that_stops_short_does_not_say_it_answers_every_row():
    top = _descending(100)
    c = C.threshold_certified(top, [True] * 98 + [False] * 2, [False] * 100)
    fit = C.Fit(1.0, C.C1, c.threshold, 100, 0, 0.1, 0.1, 30, c)
    assert fit.as_dict()["certification"]["answers_every_row"] is False


def test_the_reject_target_after_the_fallback_is_read_off_the_out_of_scope_rows_at_1():
    rows, targets = _separated(40, width=4)
    # Ten out-of-scope rows answered with falling confidence; at most one may answer.
    outside = [[-0.1 * i, -3.0, -3.0, -6.0] for i in range(10)]
    fit = C.fit("choice", rows + outside, targets + [3] * 10, none_index=3)
    assert fit.temperature == 1.0
    top = sorted(max(C.softmax(r, 1.0)) for r in outside)
    assert fit.abstain_below == top[-1] and 0.0 < fit.abstain_below < 1.0


def test_a_floor_with_a_target_that_does_not_win_says_so():
    # A target that loses narrowly, among many that win: the best temperature
    # lies below the grid, and the note does not claim every target wins.
    rows = [[0.1, 0.0]] * 100 + [[0.0, 0.001]]
    with pytest.raises(C.TemperatureAtFloor):
        C.fit_temperature(rows, [0] * 101)
    fit = C.fit("noul", rows, [0] * 101, none_index=None)
    assert fit.temperature == 1.0
    assert fit.temperature_note is not None
    assert "1 of them score another option at or above their target" in fit.temperature_note
    assert "every target scores above" not in fit.temperature_note


def test_a_temperature_that_cannot_be_fitted_is_said_even_when_nothing_could_be_certified():
    # Ten rows: too few to certify, and scored alike, so no temperature either.
    with pytest.raises(C.NoCertifiedThreshold) as raised:
        C.fit("choice", [[0.0, 0.0, 0.0]] * 10, [0] * 10, none_index=None)
    note = raised.value.fit.temperature_note
    assert note is not None and "could not be fitted" in note


def test_a_target_tied_for_the_top_is_not_called_a_win():
    rows = [[1.0, 0.0]] * 100 + [[0.0, 0.0]]
    fit = C.fit("noul", rows, [0] * 101, none_index=None)
    assert fit.temperature == 1.0 and fit.temperature_note is not None
    assert "1 of them score another option at or above their target" in fit.temperature_note
