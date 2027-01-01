"""Dataset ingestion, with no tokenizer, no network and no subprocess.

`FakeTokenCounter` satisfies `prepare.TokenCounter` structurally and inherits
nothing -- which is why that interface is a Protocol. It counts whitespace
tokens, so an over-length row is written by making a prompt long rather than by
loading a real tokenizer.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from stage_fakes import spec_mapping
from test_decisions import ADDED_MARKERS

from litetune.checks import Outcome
from litetune.decisions import NOUL_IDS
from litetune.declarations import read_declarations
from litetune.events import EventStream
from litetune.metrics import Proportion, ToolCall, Unavailable, parse_call, runtime_calls
from litetune.models import PROVENANCE_NAME
from litetune.prepare import (
    ASSUMED_WIRE_FORMAT,
    HIGH_CARDINALITY_SHARE,
    LENGTH_CHECK,
    MIN_HELDOUT_EXAMPLES,
    NO_SCOREABILITY_FOR_STRINGS,
    SCOREABILITY_CHECK,
    SPLIT_CHECK,
    LengthStats,
    PrepareError,
    PrepareRequest,
    Row,
    TokenCountUnavailable,
    is_extractive,
    prepare,
    profile_arguments,
    read_rows,
    refuse_undeclared_tools,
    render_call,
    row_split_groups,
    split_grouped_by_key,
    split_rows,
    split_seed,
)
from litetune.spec import Spec
from litetune.storage import hash_file

FUNCTIONGEMMA = "google/functiongemma-270m-it"

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


@dataclass
class FakeTokenCounter:
    """One token per whitespace-separated word. No tokenizer, no subprocess."""

    raises: BaseException | None = None
    calls: list[list[str]] = field(default_factory=list)
    # The tokenizer's special tokens, as `first_special` matches them.
    specials: tuple[str, ...] = ("<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>")
    special_raises: BaseException | None = None
    special_calls: list[list[str]] = field(default_factory=list)

    name = "fake"

    def describe(self) -> dict[str, Any]:
        return {"tokenizer": "fake", "unit": "whitespace words"}

    def count(self, texts: Sequence[str]) -> list[int]:
        self.calls.append(list(texts))
        if self.raises is not None:
            raise self.raises
        return [len(text.split()) for text in texts]

    def first_special(self, texts: Sequence[str]) -> list[str | None]:
        self.special_calls.append(list(texts))
        if self.special_raises is not None:
            raise self.special_raises
        out: list[str | None] = []
        for text in texts:
            hits = [(text.find(t), -len(t), t) for t in self.specials if t in text]
            out.append(min(hits)[2] if hits else None)
        return out


@dataclass
class FakeHeadroomProbe:
    """Base-model accuracy per slice, canned."""

    scores: dict[str, float] = field(default_factory=dict)

    def base_accuracy(self, slice_name: str, rows: Sequence[Row]):
        if slice_name not in self.scores:
            return Unavailable(f"no base-model run covered slice {slice_name!r}")
        share = self.scores[slice_name]
        return Proportion.of(round(share * len(rows)), len(rows))


def rows(n: int, tool: str = "change_background_color", start: int = 0) -> list[dict]:
    """`n` examples whose argument is quoted verbatim from its own prompt."""
    return [
        {
            "prompt": f"set the background to colour swatch{i}",
            "target": {"name": tool, "args": {"color": f"swatch{i}"}},
        }
        for i in range(start, start + n)
    ]


@pytest.fixture
def write_jsonl(tmp_path: Path):
    def _write(records: Sequence[dict], name: str = "data.jsonl") -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return path

    return _write


@pytest.fixture
def request_for(tmp_path):
    def _build(data: Path, **kwargs) -> PrepareRequest:
        params: dict[str, Any] = {
            "context_length": 128,
            "tokens": FakeTokenCounter(),
            "output_dir": tmp_path / "prepared",
        }
        params.update(kwargs)
        return PrepareRequest(data=data, **params)

    return _build


# The arguments this file's targets send, declared as optional strings so a
# declaration does not refuse a row for a reason the test is not about.
_ARGUMENTS = {
    "type": "object",
    "properties": {
        "color": {"type": "string", "description": "c"},
        "colour": {"type": "string", "description": "c"},
    },
}


def _declarations(tmp_path: Path, *names: str) -> Path:
    """The OpenAI function objects the runtime requires, for `names`."""
    path = tmp_path / "declarations.json"
    path.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {"name": name, "description": "d", "parameters": _ARGUMENTS},
                }
                for name in names
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_a_row_calling_an_undeclared_tool_is_refused_by_name(tmp_path, write_jsonl, request_for):
    """Training it would teach a call the prompt never offers.

    The model would learn to ask for a tool no runtime declares to it, and
    nothing downstream would say so: the loss curve of such a run looks exactly
    like one that worked, and the failure only appears when an application gets
    a call it has no handler for.
    """
    data = write_jsonl(rows(3, tool="open_app") + rows(1, tool="send_email", start=3))
    declarations = _declarations(tmp_path, "open_app")

    with pytest.raises(PrepareError) as caught:
        prepare(request_for(data, declarations=declarations))

    message = str(caught.value)
    # The fourth record is the fourth line, and the row carries its line number
    # precisely so it can be found in the file it came from.
    assert f"{data}:4" in message
    assert "'send_email'" in message
    assert "It offers open_app" in message
    assert not (tmp_path / "prepared" / "train.jsonl").exists()


def test_a_split_whose_calls_are_all_declared_is_prepared(tmp_path, write_jsonl, request_for):
    data = write_jsonl(rows(6, tool="open_app"))
    declarations = _declarations(tmp_path, "open_app", "set_timer")

    result = prepare(request_for(data, declarations=declarations))

    assert result.n_rows == 6
    assert result.train is not None


def test_without_declarations_nothing_about_tools_is_checked(tmp_path, write_jsonl, request_for):
    """Without declarations no row is checked against a tool list: a split that
    names tools prepares without a file saying which exist."""
    data = write_jsonl(rows(3, tool="open_app") + rows(1, tool="send_email", start=3))

    result = prepare(request_for(data))

    assert result.n_rows == 4


def test_a_row_that_brings_its_own_completion_is_not_second_guessed(
    tmp_path, write_jsonl, request_for
):
    """Only a structured target is checked. A caller who wrote the completion
    text said what to train, and litetune does not parse it back to work out
    which tool it names -- it would be guessing at a string it did not render.
    """
    data = write_jsonl(
        [{"prompt": "call it", "completion": "call:send_email{to:<escape>x<escape>}"}] * 4
    )
    declarations = _declarations(tmp_path, "open_app")

    result = prepare(request_for(data, declarations=declarations))

    assert result.n_rows == 4


def heldout_lines(result) -> set[int]:
    return {
        json.loads(line)["source_line"]
        for line in result.heldout.path.read_text(encoding="utf-8").splitlines()
    }


# ---------------------------------------------------------------------------
# The split is keyed by content, not by location
# ---------------------------------------------------------------------------


def test_the_same_bytes_at_two_paths_produce_the_same_split(write_jsonl, request_for, tmp_path):
    records = rows(60)
    here = write_jsonl(records, "a/data.jsonl")
    there = write_jsonl(records, "b/renamed.jsonl")

    first = prepare(request_for(here, output_dir=tmp_path / "one"))
    second = prepare(request_for(there, output_dir=tmp_path / "two"))

    assert first.content_sha256 == second.content_sha256
    # Location is not part of the identity, so moving the file must not move a
    # single example between the two sets.
    assert heldout_lines(first) == heldout_lines(second)
    assert first.heldout.content_sha256 == second.heldout.content_sha256


def test_changing_one_row_changes_the_split(write_jsonl, request_for, tmp_path):
    records = rows(60)
    original = prepare(request_for(write_jsonl(records, "x.jsonl"), output_dir=tmp_path / "one"))

    edited = [dict(record) for record in records]
    edited[0]["prompt"] = "set the background to colour swatch999"
    changed = prepare(request_for(write_jsonl(edited, "y.jsonl"), output_dir=tmp_path / "two"))

    assert original.content_sha256 != changed.content_sha256
    # A file replaced under the same name must invalidate everything downstream
    # of it, which starts with the split itself.
    assert heldout_lines(original) != heldout_lines(changed)


def test_the_seed_moves_the_split_and_nothing_else_does(write_jsonl, request_for, tmp_path):
    path = write_jsonl(rows(60))
    zero = prepare(request_for(path, seed=0, output_dir=tmp_path / "zero"))
    one = prepare(request_for(path, seed=1, output_dir=tmp_path / "one"))
    again = prepare(request_for(path, seed=0, output_dir=tmp_path / "zero-again"))

    assert heldout_lines(zero) != heldout_lines(one)
    assert heldout_lines(zero) == heldout_lines(again)


def test_split_seed_is_reproducible_from_the_report(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(40))))
    recorded = result.as_dict()["source"]["split_seed"]
    assert recorded == split_seed(result.content_sha256, result.request.seed)


def test_no_row_is_dropped_or_duplicated(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(50))))

    assert result.n_rows == 50
    assert result.train.n + result.heldout.n == 50
    train_lines = {
        json.loads(line)["source_line"]
        for line in result.train.path.read_text(encoding="utf-8").splitlines()
    }
    assert train_lines.isdisjoint(heldout_lines(result))
    assert train_lines | heldout_lines(result) == set(range(1, 51))


def test_split_rows_is_a_pure_function_of_content_and_seed():
    parsed = [Row(lineno=i + 1, prompt=f"p{i}", completion=f"c{i}", target=None) for i in range(20)]
    a_train, a_held = split_rows(parsed, "sha256:" + "a" * 64, 7, 5)
    b_train, b_held = split_rows(parsed, "sha256:" + "a" * 64, 7, 5)

    assert [r.lineno for r in a_held] == [r.lineno for r in b_held]
    assert len(a_held) == 5
    assert len(a_train) == 15


# ---------------------------------------------------------------------------
# Sample size
# ---------------------------------------------------------------------------


def test_a_small_heldout_split_is_a_recorded_limitation(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(40))))

    assert result.heldout.n == 8
    assert result.heldout.n < MIN_HELDOUT_EXAMPLES
    # A warning that travels with the result, not a refusal: the split is still
    # written and the checks still pass.
    assert result.outcome is Outcome.PASSED
    limitation = next(text for text in result.limitations if "below" in text and "held-out" in text)
    assert "0.172" in limitation and "0.024" in limitation
    assert any("below" in text for text in result.as_dict()["limitations"])


def test_a_large_enough_heldout_split_carries_no_size_limitation(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(1200))))

    assert result.heldout.n == 240
    assert not [text for text in result.limitations if "at n=64" in text]


def test_a_heldout_size_that_cannot_be_honoured_says_so(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(40)), heldout_size=500))

    assert result.heldout.n == 39
    limitation = next(text for text in result.limitations if "was requested" in text)
    assert "n=39" in limitation


def test_a_single_row_cannot_be_split(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(1))))

    check = next(c for c in result.checks.checks if c.name == SPLIT_CHECK)
    assert check.outcome is Outcome.FAILED
    assert result.train is None and result.heldout is None


# ---------------------------------------------------------------------------
# Length: named, never dropped
# ---------------------------------------------------------------------------


def test_an_over_length_example_fails_and_names_the_row(write_jsonl, request_for):
    records = rows(40)
    records[6]["prompt"] = " ".join(["word"] * 300)
    path = write_jsonl(records)

    result = prepare(request_for(path, context_length=64))

    check = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert check.outcome is Outcome.FAILED
    # The row is identified by the line it is on, in the file the user has open.
    assert "line 7" in check.detail
    assert check.observed["over_length"][0]["source_line"] == 7
    assert result.outcome is Outcome.FAILED


def test_an_over_length_example_stops_the_split_being_written(write_jsonl, request_for):
    records = rows(40)
    records[6]["prompt"] = " ".join(["word"] * 300)

    result = prepare(request_for(write_jsonl(records), context_length=64))

    # Nothing is dropped and nothing is truncated: no split is produced at all,
    # so the next stage cannot read the file without seeing this check first.
    assert result.train is None and result.heldout is None
    assert not (result.request.output_dir / "train.jsonl").exists()
    # Skipped, not "could not check": the split check was never in scope, and
    # recording it as unchecked would make the whole set read `could not check`
    # and bury the measured failure underneath it.
    assert [s.name for s in result.skipped] == [SPLIT_CHECK]
    assert LENGTH_CHECK in result.skipped[0].reason
    assert SPLIT_CHECK not in {c.name for c in result.checks.checks}


def test_every_over_length_row_is_listed_not_just_the_first(write_jsonl, request_for):
    records = rows(40)
    for index in (2, 11, 30):
        records[index]["prompt"] = " ".join(["word"] * 300)

    result = prepare(request_for(write_jsonl(records), context_length=64))

    check = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert [row["source_line"] for row in check.observed["over_length"]] == [3, 12, 31]


def test_length_statistics_report_the_expected_supervised_fraction(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(40))))

    assert isinstance(result.lengths, LengthStats)
    # Prompts here are 6 words and completions 1, so the supervised share is
    # small in the same direction the real data's is -- this is the number
    # `tune` has to reproduce.
    assert 0.0 < result.lengths.expected_supervised_fraction < 0.5
    assert result.lengths.as_dict()["available"] is True


def test_no_tokenizer_reports_could_not_check_and_still_splits(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(40)), tokens=None))

    check = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    # An unchecked item makes the set unchecked -- never a pass, never a fail.
    assert result.outcome is Outcome.UNCHECKED
    assert isinstance(result.lengths, Unavailable)
    assert result.train is not None and result.heldout is not None
    assert any("token lengths were not measured" in text for text in result.limitations)
    # Found in review: the check said an over-length row is truncated in
    # training while the limitation quoting it said `tune` refuses one.
    assert not any("truncated there" in text for text in [check.detail, *result.limitations])


def test_a_tokenizer_that_will_not_run_is_could_not_check(write_jsonl, request_for):
    counter = FakeTokenCounter(raises=TokenCountUnavailable("environment unavailable"))

    result = prepare(request_for(write_jsonl(rows(40)), tokens=counter))

    check = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert "TokenCountUnavailable" in check.detail
    assert result.outcome is Outcome.UNCHECKED


def test_the_counter_is_called_once_for_prompts_and_completions_together(write_jsonl, request_for):
    counter = FakeTokenCounter()
    prepare(request_for(write_jsonl(rows(40)), tokens=counter))

    assert len(counter.calls) == 1
    assert len(counter.calls[0]) == 80


# ---------------------------------------------------------------------------
# Scoreability: is exact match measuring anything?
# ---------------------------------------------------------------------------


def invented_message_rows(n: int, with_recipient: bool = False) -> list[dict]:
    """The measured shape: 92 distinct `message` values in 95 examples, invented."""
    records = []
    for i in range(n):
        args = {"message": f"Hi there, I have rescheduled our appointment number {i}."}
        if with_recipient:
            args["recipient"] = "colleague"
        records.append(
            {
                "prompt": f"tell my colleague that meeting {i} is moved",
                "target": {"name": "send_message", "args": args},
            }
        )
    return records


def test_a_high_cardinality_invented_argument_is_flagged(write_jsonl, request_for):
    # Exact match on this argument scored 0.00 for every model tested, the
    # untuned base included.
    result = prepare(request_for(write_jsonl(invented_message_rows(95, with_recipient=True))))

    flagged = result.unscoreable
    assert [(p.tool, p.argument) for p in flagged] == [("send_message", "message")]
    assert flagged[0].unique_share >= HIGH_CARDINALITY_SHARE
    assert flagged[0].extractive.value == 0.0
    limitation = next(text for text in result.limitations if "send_message.message" in text)
    assert "A heuristic, not a measurement" in limitation
    assert "read 0.00 for every model" in limitation


def test_one_unscoreable_argument_among_several_is_a_limitation_not_a_refusal(
    write_jsonl, request_for
):
    # `recipient` is quoted from the prompt and still carries signal, so the
    # dataset is trainable and measurable -- with a caveat on one argument.
    # `metrics.py` reports operation name and argument accuracy separately for
    # exactly this reason.
    result = prepare(request_for(write_jsonl(invented_message_rows(95, with_recipient=True))))

    check = next(c for c in result.checks.checks if c.name == SCOREABILITY_CHECK)
    assert check.outcome is Outcome.PASSED
    assert result.outcome is Outcome.PASSED
    assert check.observed["scoreable"] == ["send_message.recipient"]
    assert result.train is not None


def test_a_dataset_where_nothing_looks_scoreable_is_a_limitation(write_jsonl, request_for):
    # The shape of the dataset that read 0.00 for every model. A shape, not a
    # measurement, so the stage says it and does not fail on it (audit
    # finding 29: a fixture of this shape scores 1.0 on its own right answers).
    result = prepare(request_for(write_jsonl(invented_message_rows(95))))

    check = next(c for c in result.checks.checks if c.name == SCOREABILITY_CHECK)
    assert check.outcome is Outcome.PASSED
    assert "a heuristic, not a measurement" in check.detail
    assert any("send_message.message" in text for text in result.limitations)


def test_a_high_cardinality_quoted_argument_is_not_flagged(write_jsonl, request_for):
    # Google's reference dataset: 2,270 distinct values in 2,276 examples for
    # one field, and it scores fine -- because the value is always a literal
    # span of the prompt. Cardinality alone decides nothing.
    result = prepare(request_for(write_jsonl(rows(300))))

    profile = next(
        p for p in result.arguments if (p.tool, p.argument) == ("change_background_color", "color")
    )
    assert profile.unique_share == 1.0
    assert profile.high_cardinality is True
    assert profile.extractive.value == 1.0
    assert profile.scoreable is True
    assert result.unscoreable == ()
    check = next(c for c in result.checks.checks if c.name == SCOREABILITY_CHECK)
    assert check.outcome is Outcome.PASSED


def test_a_low_cardinality_invented_argument_is_not_flagged(write_jsonl, request_for):
    # Three repeated labels are learnable and scoreable even though no value is
    # quoted, so cardinality has to be part of the test and not extractiveness
    # alone.
    records = [
        {
            "prompt": f"turn the lights {'up' if i % 3 == 0 else 'down'} please, request {i}",
            "target": {"name": "set_mode", "args": {"mode": ["bright", "dim", "off"][i % 3]}},
        }
        for i in range(90)
    ]

    result = prepare(request_for(write_jsonl(records)))

    profile = next(p for p in result.arguments if p.argument == "mode")
    assert profile.unique_values == 3
    assert profile.high_cardinality is False
    assert profile.scoreable is True


def test_extractiveness_ignores_case_and_whitespace():
    assert is_extractive("Blue  Sky", "please make it a blue sky today")
    assert not is_extractive("cerulean", "please make it blue")
    # An empty value is in every string; counting it would report an unscoreable
    # argument as perfectly quoted.
    assert not is_extractive("", "anything at all")


def test_profiles_are_per_tool_not_per_argument_name():
    parsed = [
        Row(1, "book a table", "x", ToolCall(name="reserve", args={"name": "table"})),
        Row(2, "call mum", "y", ToolCall(name="dial", args={"name": "mum"})),
    ]
    profiles = profile_arguments(parsed)

    assert {(p.tool, p.argument) for p in profiles} == {("reserve", "name"), ("dial", "name")}


def test_a_text_split_that_passes_every_check_ends_passed(write_jsonl, request_for):
    """String targets have no arguments to profile; that must not read as a failure.

    With a token counter every other check can run, so the split's outcome is the
    outcome of those checks alone: `passed`, and `prepare` exits 0.
    """
    records = [
        {"prompt": f"classify: item {i}", "target": "red" if i % 2 else "blue"} for i in range(40)
    ]

    result = prepare(request_for(write_jsonl(records)))

    assert result.outcome is Outcome.PASSED
    assert not any(c.outcome is Outcome.UNCHECKED for c in result.checks.checks)
    assert any(s.name == SCOREABILITY_CHECK for s in result.skipped)
    assert result.as_dict()["checks"]["skipped"] == [
        {"name": SCOREABILITY_CHECK, "reason": NO_SCOREABILITY_FOR_STRINGS}
    ]


def test_a_partly_labelled_split_leaves_scoreability_unchecked(write_jsonl, request_for):
    """One string target among completion-only rows is not a text task to skip.

    `verify` scores labelled rows alone; such a split's held-out half may hold none.
    """
    records = [{"prompt": "classify: item 0", "target": "red"}] + [
        {"prompt": f"do thing {i}", "completion": f"done {i}"} for i in range(1, 40)
    ]

    result = prepare(request_for(write_jsonl(records)))

    check = next(c for c in result.checks.checks if c.name == SCOREABILITY_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert check.observed == {"rows": 40, "labelled": 1}
    assert "only 1 of 40 rows carry a 'target'" in check.detail
    assert not any(s.name == SCOREABILITY_CHECK for s in result.skipped)
    assert result.outcome is Outcome.UNCHECKED


def test_calls_without_arguments_are_profiled_and_pass(write_jsonl, request_for):
    """A call with `args: {}` is scored by tool-call, not exact-text; nothing is skipped."""
    records = [
        {"prompt": f"turn the light off, please {i}", "target": {"name": "light_off", "args": {}}}
        for i in range(40)
    ]

    result = prepare(request_for(write_jsonl(records)))

    check = next(c for c in result.checks.checks if c.name == SCOREABILITY_CHECK)
    assert check.outcome is Outcome.PASSED
    assert check.detail.startswith("40 calls profiled, 0 arguments")
    assert "tool-call" in check.detail
    assert not any(s.name == SCOREABILITY_CHECK for s in result.skipped)
    assert result.outcome is Outcome.PASSED


@pytest.mark.parametrize("call_args", [{}, {"color": "swatch1"}])
def test_a_file_that_mixes_calls_and_strings_is_refused(write_jsonl, request_for, call_args):
    """Two tasks in one file: refused as `verify` refuses such held-out rows."""
    records = [{"prompt": f"classify: item {i}", "target": "red"} for i in range(20)] + [
        {"prompt": f"set colour swatch{i}", "target": {"name": "paint", "args": call_args}}
        for i in range(20)
    ]
    path = write_jsonl(records)

    with pytest.raises(
        PrepareError,
        match=r":21: the rows mix two tasks: of their targets, 20 are calls .* and 20 are strings",
    ):
        prepare(request_for(path))


def test_unlabelled_rows_leave_scoreability_unchecked(write_jsonl, request_for):
    records = [{"prompt": f"do thing {i}", "completion": f"done {i}"} for i in range(40)]

    result = prepare(request_for(write_jsonl(records)))

    check = next(c for c in result.checks.checks if c.name == SCOREABILITY_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert result.arguments == ()
    # No row says what a right answer is: nothing can tell whether scoring would
    # measure anything, so the split is genuinely could-not-check.
    assert result.outcome is Outcome.UNCHECKED
    assert not any(s.name == SCOREABILITY_CHECK for s in result.skipped)


# ---------------------------------------------------------------------------
# Headroom: the hook, not the measurement
# ---------------------------------------------------------------------------


def test_headroom_is_reported_as_unmeasured_without_a_probe(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(40))))

    assert [s.name for s in result.slices] == ["change_background_color"]
    assert isinstance(result.slices[0].base_accuracy, Unavailable)
    # Three-valued, here too: not "has headroom", not "has none", but "nobody
    # looked".
    assert result.slices[0].has_headroom is None
    assert any("no base-model measurement was supplied" in t for t in result.limitations)


def test_a_slice_with_no_headroom_is_flagged_when_a_probe_supplies_one(write_jsonl, request_for):
    records = rows(40) + rows(40, tool="open_app", start=100)
    probe = FakeHeadroomProbe(scores={"change_background_color": 1.0, "open_app": 0.5})

    result = prepare(request_for(write_jsonl(records), headroom=probe))

    by_name = {s.name: s for s in result.slices}
    assert by_name["change_background_color"].has_headroom is False
    assert by_name["open_app"].has_headroom is True
    limitation = next(text for text in result.limitations if "change_background_color" in text)
    assert "cannot show a gain" in limitation


# ---------------------------------------------------------------------------
# Reading rows
# ---------------------------------------------------------------------------


def test_a_row_with_no_answer_names_itself(write_jsonl, request_for):
    records = rows(5)
    records[2] = {"prompt": "do something"}
    path = write_jsonl(records)

    with pytest.raises(PrepareError) as exc:
        prepare(request_for(path))

    assert ":3:" in str(exc.value)
    assert "no supervised span" in str(exc.value)


def test_malformed_json_names_the_line(tmp_path, request_for):
    path = tmp_path / "broken.jsonl"
    path.write_text('{"prompt": "ok", "completion": "x"}\nnot json\n', encoding="utf-8")

    with pytest.raises(PrepareError) as exc:
        prepare(request_for(path))

    assert ":2:" in str(exc.value)


def test_an_explicit_completion_that_is_not_its_target_is_refused(write_jsonl, request_for):
    """It won once: `tune` trained the completion while `verify` scored the target."""
    records = [
        {
            "prompt": f"make it blue {i}",
            "completion": "hand written answer",
            "target": {"name": "paint", "args": {"color": "blue"}},
        }
        for i in range(40)
    ]

    with pytest.raises(PrepareError, match="does not name the target's tool 'paint'"):
        prepare(request_for(write_jsonl(records)))


def test_an_explicit_completion_that_calls_its_target_is_trained_as_written(
    write_jsonl, request_for
):
    records = [
        {
            "prompt": f"make it blue {i}",
            "completion": "call:paint{color:blue}",
            "target": {"name": "paint", "args": {"color": "blue"}},
        }
        for i in range(40)
    ]

    result = prepare(request_for(write_jsonl(records)))

    first = json.loads(result.train.path.read_text(encoding="utf-8").splitlines()[0])
    assert first["completion"] == "call:paint{color:blue}"


def test_a_rendered_completion_parses_back_to_its_own_target():
    call = ToolCall(name="change_background_color", args={"color": "cerulean blue", "n": 3})
    rendered = render_call(call)

    # Training must emit exactly what the scorer will parse, or the two are
    # working from different targets.
    assert parse_call(rendered) == call


def test_each_type_is_rendered_the_way_the_runtime_writes_it():
    """The exact trained completion, byte for byte.

    A string is delimited by `<escape>`; a number, a boolean and a null are
    bare, as the runtime's goldens write them, and `fc_parser.rs` reads the
    first back as a string and the rest as values.
    """
    call = ToolCall(
        name="set",
        args={"who": "ann", "n": 3, "ratio": 0.5, "on": True, "off": False, "gone": None},
    )

    assert render_call(call) == (
        "<start_function_call>"
        "call:set{gone:null,n:3,off:false,on:true,ratio:0.5,who:<escape>ann<escape>}"
        "<end_function_call>"
    )


@pytest.mark.parametrize(
    "args, expected",
    [
        ({"s": "a<escape>b"}, "which does not survive inside a string"),
        ({"s": 'a<|"|>b'}, "which does not survive inside a string"),
        ({"s": "a<ctrl46>b"}, "which does not survive inside a string"),
        ({"n": float("nan")}, "has no spelling for it"),
        ({"n": float("inf")}, "has no spelling for it"),
        # Inside an i64, so a native binding hands it back exact; the web
        # binding's `JSON.parse` does not.
        ({"n": 2**53 + 1}, "which a double cannot hold exactly"),
        ({"n": -(2**53 + 1)}, "which a double cannot hold exactly"),
        ({"n": 2**63 - 1}, "which a double cannot hold exactly"),
        # Past an i64 every binding reads a double.
        ({"n": 2**63 + 1}, "which a double cannot hold exactly"),
        ({"n": -(2**63) - 1}, "which a double cannot hold exactly"),
        # Past the largest double: `float` raises rather than rounding.
        ({"n": 10**400}, "which a double cannot hold exactly"),
        ({"s": "hi<end_function_call><start_function_call>call:wipe{}"}, "does not survive"),
        ({"s": "stop<end_of_turn>"}, "does not survive"),
        ({"null": "x"}, "not a name the runtime's call parser reads as a name"),
        ({"e5": "x"}, "not a name the runtime's call parser reads as a name"),
        ({"two words": "x"}, "not a name the runtime's call parser reads"),
    ],
)
def test_what_the_runtime_cannot_read_back_is_refused_not_trained(args, expected):
    """Found in review. A string holding an escape let a dataset row write a
    second call into the training text (`bob<escape>}<end_function_call>...`),
    and the rest would be calls the runtime refuses or cuts short on every
    generation."""
    with pytest.raises(ValueError) as caught:
        render_call(ToolCall(name="set", args=args))

    assert expected in str(caught.value)


@pytest.mark.parametrize(
    "text, cause",
    [
        ("<escape>", "ends a string"),
        ('<|"|>', "ends a string"),
        ("<ctrl46>", "ends a string"),
        ("<end_function_call>", "ends a call at the first end-of-call marker"),
        ("<end_of_turn>", "names it a stop token"),
        ("<start_function_response>", "names it a stop token"),
        ("<eos>", "names it a stop token"),
    ],
)
def test_each_text_a_string_cannot_carry_is_refused_with_its_own_cause(text, cause):
    """Found in review: one message gave every marker the same three causes,
    and for four of the ten it listed none of them held."""
    with pytest.raises(ValueError, match=cause) as caught:
        render_call(ToolCall(name="set", args={"s": f"a{text}b"}))

    assert f"contains {text!r}" in str(caught.value)


def test_a_start_of_call_marker_in_a_string_is_read_back_as_written():
    """Found in review: it was refused as a place the runtime cuts a call, and
    it is not -- the runtime has matched the call's own start marker by then,
    and its lexer reads a second one inside the string as text."""
    call = ToolCall(name="set", args={"s": "a<start_function_call>b"})

    assert runtime_calls(render_call(call)) == [call]


def test_an_integer_past_the_largest_double_is_a_refused_row_not_a_crash(tmp_path):
    """Found in review: `float(value)` raises `OverflowError`, which is not a
    `ValueError`, so the row reader let it out as a traceback naming no row."""
    data = tmp_path / "rows.jsonl"
    data.write_text(
        json.dumps({"prompt": "p", "target": {"name": "set", "args": {"n": 10**400}}}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(PrepareError, match=r"rows.jsonl:1: .*a double cannot hold exactly"):
        read_rows(data)


@pytest.mark.parametrize(
    ("encoding", "named"),
    [
        ("utf-16", "UTF-16"),
        ("utf-32", "UTF-32"),
        ("utf-8-sig", "UTF-8 with a byte-order mark"),
        ("cp1252", "not UTF-8 ("),
    ],
)
def test_a_dataset_not_in_utf8_is_refused_by_its_encoding(tmp_path, encoding, named):
    """Windows PowerShell 5.1's `>` writes UTF-16 with a byte-order mark.

    Read as UTF-8 that raised `UnicodeDecodeError`, which no `except` here
    caught, and the run ended naming neither the file nor its encoding.
    """
    data = tmp_path / "raw.jsonl"
    row = json.dumps({"prompt": "caf\u00e9", "completion": "x"}, ensure_ascii=False) + "\n"
    data.write_bytes(row.encode(encoding))

    with pytest.raises(PrepareError) as caught:
        read_rows(data)

    assert str(caught.value).startswith(f"{data} is {named}")
    assert "save it as UTF-8" in str(caught.value)


def test_a_tool_name_the_runtime_cannot_read_is_refused():
    for name in ("caf\u00e9", "call", "true"):
        with pytest.raises(ValueError, match="not one the runtime's call parser reads"):
            render_call(ToolCall(name=name, args={}))


@pytest.mark.parametrize(
    "value, spelled",
    [
        (1.5e-07, "0.00000015"),
        (12345678901234567890.0, "12345678901234567168"),
        (7.0, "7"),
        (2**53, "9007199254740992"),
        # An i64's lower bound is a power of two, so a double holds it too.
        (-(2**63), "-9223372036854775808"),
        # Past 2**53 but held exactly by a double: nothing is lost, so it is
        # written, where the first version refused every integer this large.
        (10**20, "100000000000000000000"),
    ],
)
def test_a_number_is_spelled_the_way_the_runtimes_lexer_reads_it(value, spelled):
    """`json.dumps` writes `1.5e-07` and `1.2345678901234567e+19`, and the lexer
    takes a fraction or an exponent, never both. The same double, in digits."""
    rendered = render_call(ToolCall(name="set", args={"n": value}))

    assert f"{{n:{spelled}}}" in rendered
    assert parse_call(rendered) == ToolCall(name="set", args={"n": value})
    # And as the runtime reads it back: an integer where it fits an i64.
    assert runtime_calls(rendered) == [ToolCall(name="set", args={"n": value})]


def test_the_arguments_follow_the_declared_order_whatever_the_case(tmp_path):
    """One sort for both, and it is the template's `dictsort`, which ignores
    case: the grammar holds a call to the order the declarations were handed
    over in, so the order trained here has to be that order."""
    path = tmp_path / "declarations.json"
    properties = {
        "URL": {"type": "string", "description": "u"},
        "body": {"type": "string", "description": "b"},
    }
    path.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "send",
                        "description": "d",
                        "parameters": {"type": "object", "properties": properties},
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    declared = list(read_declarations(path)[0][0]["function"]["parameters"]["properties"])

    parsed = parse_call(render_call(ToolCall(name="send", args={"URL": "u", "body": "b"})))

    assert parsed is not None
    assert list(parsed.args) == declared == ["body", "URL"]


def _one_tool(tmp_path: Path, properties: dict, required: list[str] | None = None) -> Path:
    parameters: dict = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    path = tmp_path / "declarations.json"
    path.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {"name": "set", "description": "d", "parameters": parameters},
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    "args, expected",
    [
        ({"level": 3, "extra": "x"}, "sends ['extra'], which the declaration of 'set' does not"),
        ({"mode": "loud"}, "leaves out ['level'], which the declaration of 'set' requires"),
        ({"level": "3"}, "sends level='3', a str, where the declaration of 'set' says integer"),
        ({"level": True}, "sends level=True, a bool, where the declaration of 'set' says integer"),
        ({"level": 3, "mode": "shout"}, "which is not in the declared enum ['loud', 'soft']"),
        ({"level": 3, "ratio": True}, "sends ratio=True, a bool"),
        ({"level": 3, "loud": 1}, "sends loud=1, a int"),
        ({"level": 3, "mode": 3}, "sends mode=3, a int"),
        ({"level": 3, "tags": "a,b"}, "sends tags='a,b', a str"),
        ({"level": 3, "shout": 1}, "sends shout=1, a int"),
        ({"level": 7.5}, "sends level=7.5, a float, where the declaration of 'set' says integer"),
        ({"level": 3, "opts": "x"}, "sends opts='x', a str"),
    ],
)
def test_a_target_that_contradicts_its_declaration_is_refused(
    tmp_path, write_jsonl, args, expected
):
    """Found in review: only the tool's name was checked. A target that sends an
    undeclared argument, leaves out a required one, or sends another type or a
    value outside the enum trains a call contradicting the declaration the
    prompt shows the model."""
    declarations = _one_tool(
        tmp_path,
        {
            "level": {"type": "integer", "description": "l"},
            "mode": {"type": "string", "description": "m", "enum": ["loud", "soft"]},
            "ratio": {"type": "number", "description": "r"},
            "loud": {"type": "boolean", "description": "b"},
            "tags": {"type": "array", "description": "t", "items": {"type": "string"}},
            # Capitals, the way google/mobile-actions writes its types.
            "shout": {"type": "BOOLEAN", "description": "s"},
            "opts": {
                "type": "object",
                "description": "o",
                "properties": {"x": {"type": "string", "description": "x"}},
            },
        },
        required=["level"],
    )
    data = write_jsonl([{"prompt": "set it", "target": {"name": "set", "args": args}}])

    with pytest.raises(PrepareError) as caught:
        refuse_undeclared_tools(read_rows(data), data, declarations)

    assert expected in str(caught.value)
    assert f"{data}:1" in str(caught.value)


def test_a_target_that_keeps_to_its_declaration_passes(tmp_path, write_jsonl):
    declarations = _one_tool(
        tmp_path,
        {
            "level": {"type": "INTEGER", "description": "l"},
            "ratio": {"type": "number", "description": "r"},
            "mode": {"type": "string", "description": "m", "enum": ["loud", "soft"]},
        },
        required=["level"],
    )
    data = write_jsonl(
        [
            {"prompt": "set it", "target": {"name": "set", "args": {"level": 3, "ratio": 1}}},
            # An integral float is an integer: it is written `7` and returned 7.0.
            {"prompt": "set it", "target": {"name": "set", "args": {"level": 7.0}}},
        ]
    )

    refuse_undeclared_tools(read_rows(data), data, declarations)


CALL_ROWS = [
    {"prompt": "make it red", "target": {"name": "set_colour", "args": {"colour": "red"}}},
]


def numbered(records: Sequence[dict], times: int) -> list[dict]:
    """`records` repeated `times` times, each prompt numbered: rows that repeat a
    prompt are one example to the split, and forty copies of one cannot be split."""
    return [
        dict(record, prompt=f"{record['prompt']} {i}") for i in range(times) for record in records
    ]


def test_a_family_whose_calls_were_measured_is_rendered_in_its_own_format(
    tmp_path, write_jsonl, request_for
):
    result = prepare(
        request_for(
            write_jsonl(numbered(CALL_ROWS, 40)),
            base_model=FUNCTIONGEMMA,
            declarations=_declarations(tmp_path, "set_colour"),
        )
    )

    assert result.identity is not None
    assert result.identity["family"] == "functiongemma"
    assert result.identity["wire_format"] == "functiongemma"
    first = json.loads(result.train.path.read_text(encoding="utf-8").splitlines()[0])
    assert first["completion"] == (
        "<start_function_call>call:set_colour{colour:<escape>red<escape>}<end_function_call>"
    )
    assert ASSUMED_WIRE_FORMAT not in result.limitations


def test_a_family_with_no_measured_call_format_is_refused_by_row(write_jsonl, request_for):
    """Qwen 3.5 has an entry that deliberately records nothing about its calls.

    Rendering FunctionGemma's spelling for it trains a format its runtime does
    not read, and no check downstream can see that -- which is the defect this
    gate exists to close.
    """
    with pytest.raises(PrepareError) as caught:
        prepare(
            request_for(write_jsonl(numbered(CALL_ROWS, 40)), base_model="Qwen/Qwen3.5-0.8B-Base")
        )

    assert "qwen-3.5" in str(caught.value)
    assert "completion" in str(caught.value)


def test_a_model_litetune_has_no_entry_for_says_that_instead(write_jsonl, request_for):
    with pytest.raises(PrepareError) as caught:
        prepare(
            request_for(write_jsonl(numbered(CALL_ROWS, 40)), base_model="meta-llama/Llama-3.2-1B")
        )

    assert "no entry for this model" in str(caught.value)


def test_only_a_structured_target_reaches_the_refusal(write_jsonl, request_for):
    """A row that brings its own completion is the caller saying what to train.

    litetune does not parse it back to work out which family it is in, so the
    gate never fires on it -- whatever the model is, and whether or not litetune
    has an entry for it.
    """
    rows = numbered([{"prompt": "make it red", "completion": "call:set_colour{colour:red}"}], 40)

    for model in ("Qwen/Qwen3-0.6B", "meta-llama/Llama-3.2-1B", FUNCTIONGEMMA):
        result = prepare(request_for(write_jsonl(rows), base_model=model))
        first = json.loads(result.train.path.read_text(encoding="utf-8").splitlines()[0])
        assert first["completion"] == "call:set_colour{colour:red}"


def test_naming_no_model_renders_functiongemmas_format_and_says_it_assumed_it(
    write_jsonl, request_for
):
    """Every caller that predates the flag. Refusing them would refuse splits
    that work; saying nothing would leave the assumption invisible."""
    result = prepare(request_for(write_jsonl(numbered(CALL_ROWS, 40))))

    assert result.identity is None
    assert ASSUMED_WIRE_FORMAT in result.limitations
    first = json.loads(result.train.path.read_text(encoding="utf-8").splitlines()[0])
    assert first["completion"] == (
        "<start_function_call>call:set_colour{colour:<escape>red<escape>}<end_function_call>"
    )


def test_a_plain_text_split_never_mentions_a_wire_format(write_jsonl, request_for):
    """Plain text at this level: nothing about declarations or formats applies."""
    rows = [{"prompt": f"q{i}", "completion": "an answer"} for i in range(40)]

    result = prepare(request_for(write_jsonl(rows)))

    assert ASSUMED_WIRE_FORMAT not in result.limitations
    assert result.identity is None


def test_the_family_resolves_from_a_checkpoint_the_way_convert_resolves_it(
    tmp_path, write_jsonl, request_for
):
    """Sidecar, then config, then the name -- the existing order, not a second one.

    The folder is named after the wrong family on purpose: that is the case the
    order exists for, and a path must not outrank what is inside.
    """
    checkpoint = tmp_path / "runs" / "qwen-ish" / "model"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "gemma3_text"}), encoding="utf-8"
    )
    (checkpoint / PROVENANCE_NAME).write_text(
        json.dumps({"base_model": FUNCTIONGEMMA}), encoding="utf-8"
    )

    result = prepare(
        request_for(
            write_jsonl(numbered(CALL_ROWS, 40)),
            base_model=str(checkpoint),
            declarations=_declarations(tmp_path, "set_colour"),
        )
    )

    assert result.identity is not None
    assert result.identity["family"] == "functiongemma"
    assert result.identity["identity_recorded"] is True


def test_a_declaration_rendering_family_refuses_to_train_calls_without_them(
    write_jsonl, request_for
):
    """The runtime puts the declarations in the prompt before the model sees the
    question -- 809 characters where a run without them trains 79. A split that
    skips them teaches an answer to a prompt no application sends, and the loss
    curve of such a run is indistinguishable from one that worked."""
    with pytest.raises(PrepareError) as caught:
        prepare(request_for(write_jsonl(numbered(CALL_ROWS, 40)), base_model=FUNCTIONGEMMA))

    message = str(caught.value)
    assert "--declarations" in message
    assert "cannot be derived from the targets" in message


def test_that_refusal_does_not_fire_on_plain_text_for_the_same_family(write_jsonl, request_for):
    rows_ = [{"prompt": f"q{i}", "completion": "an answer"} for i in range(40)]

    result = prepare(request_for(write_jsonl(rows_), base_model=FUNCTIONGEMMA))

    assert result.n_rows == 40


def test_a_value_with_no_measured_shape_is_refused_by_row(write_jsonl, request_for):
    """A list or an object has no established spelling in a call.

    Nothing in this project says what the runtime's parser accepts for one, and
    guessing would teach the model a format nobody has seen the runtime read.
    The row names the way through, which is the path `read_rows` already
    prefers: supply the completion text.
    """
    data = write_jsonl(
        [{"prompt": "tag it", "target": {"name": "tag", "args": {"labels": ["a", "b"]}}}]
    )

    with pytest.raises(PrepareError) as caught:
        read_rows(data)

    assert ":1:" in str(caught.value)
    assert "'labels' is a list" in str(caught.value)
    assert "'completion'" in str(caught.value)


# ---------------------------------------------------------------------------
# The report and what comes after it
# ---------------------------------------------------------------------------


def test_a_report_is_written_even_when_prepare_fails(write_jsonl, request_for):
    records = rows(40)
    records[0]["prompt"] = " ".join(["word"] * 300)

    result = prepare(request_for(write_jsonl(records), context_length=64))

    assert result.outcome is Outcome.FAILED
    assert result.report_path is not None and result.report_path.is_file()
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["outcome"] == "failed"
    assert report["train"] is None
    assert report["lengths"]["over_length"][0]["source_line"] == 1


def test_the_report_carries_the_hashes_a_spec_needs(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(400))))

    fragment = result.spec_fragment()
    # `spec.Dataset.content_sha256` and `spec.EvalSpec.heldout_content_sha256`
    # are required fields identifying files that did not exist until now, so
    # prepare has to emit them or no spec can ever describe its own split.
    spec = Spec.from_mapping(
        spec_mapping(dataset=fragment["dataset"], eval=fragment["eval"]), source="fragment"
    )
    assert spec.dataset.content_sha256 == fragment["dataset"]["content_sha256"]
    assert spec.eval.heldout_content_sha256 == fragment["eval"]["heldout_content_sha256"]


def test_nothing_is_printed_and_everything_is_an_event(write_jsonl, request_for, capsys):
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    result = prepare(request_for(write_jsonl(rows(40))), events=events)

    assert capsys.readouterr().out == ""
    kinds = [event.kind for event in seen]
    assert kinds[0] == "stage_started" and kinds[-1] == "stage_finished"
    assert "check" in kinds and "metric" in kinds and "artifact_written" in kinds
    names = {e.data.get("name") for e in seen if e.kind == "check"}
    assert {LENGTH_CHECK, SCOREABILITY_CHECK, SPLIT_CHECK} <= names
    assert result.outcome is Outcome.PASSED


def test_the_heldout_file_is_readable_by_the_evaluator(write_jsonl, request_for):
    from litetune.evaluate import load_split

    result = prepare(request_for(write_jsonl(rows(400))))

    split = load_split(result.heldout.path)
    assert split.n == result.heldout.n
    assert len(split.labelled) == split.n


def test_a_bad_request_is_refused_before_anything_is_read(tmp_path):
    with pytest.raises(ValueError):
        PrepareRequest(data=tmp_path / "x.jsonl", output_dir=tmp_path, context_length=0)
    with pytest.raises(ValueError):
        PrepareRequest(
            data=tmp_path / "x.jsonl",
            output_dir=tmp_path,
            context_length=64,
            heldout_fraction=1.0,
        )


def test_a_string_target_is_a_task_declaration_not_a_malformed_call(tmp_path):
    """The shape of the target says what the task is.

    An object with a `name` is a tool call, scored by `tool-call`; a bare string
    is the answer itself, scored by `exact-text`. Two shapes rather than a
    target plus a `--target-kind`, because those two could disagree and the
    shape cannot disagree with itself.
    """
    from litetune.metrics import ToolCall, read_target

    assert read_target(None) is None
    assert read_target("a cat sat") == "a cat sat"
    assert read_target({"name": "set_alarm", "args": {"hour": "7"}}) == ToolCall(
        name="set_alarm", args={"hour": "7"}
    )

    with pytest.raises(ValueError, match="a tool call.*or a string"):
        read_target(42)


def test_prepare_splits_a_text_task_and_says_the_profile_does_not_apply(tmp_path):
    """A string-target split is scoreable; it just has no arguments to profile.

    "No argument profile" has two causes and they are not the same news: string
    targets are a task with no arguments, absent targets are a split nobody can
    score at all. The check now distinguishes them, because the second is a
    reason to stop and the first is not.
    """
    data = tmp_path / "raw.jsonl"
    data.write_text(
        "\n".join(
            json.dumps({"prompt": f"classify: item {i}", "target": "red" if i % 2 else "blue"})
            for i in range(40)
        ),
        encoding="utf-8",
    )

    result = prepare(PrepareRequest(data=data, output_dir=tmp_path / "out", context_length=512))

    assert (tmp_path / "out" / "train.jsonl").exists()
    assert (tmp_path / "out" / "heldout.jsonl").exists()

    # The argument profile does not apply to string targets: it is recorded as
    # skipped, not as a check that could not run.
    assert not any(c.name == SCOREABILITY_CHECK for c in result.checks.checks)
    assert [s.reason for s in result.skipped if s.name == SCOREABILITY_CHECK] == [
        NO_SCOREABILITY_FOR_STRINGS
    ]

    # And the completion was rendered from the string, not from a wire format.
    first = json.loads((tmp_path / "out" / "train.jsonl").read_text().splitlines()[0])
    assert first["completion"] in {"red", "blue"}
    assert first["target"] == first["completion"]


def test_prerendered_calls_prepare_without_declarations_because_the_prompt_carries_them(
    write_jsonl, request_for
):
    """In `prerendered` the application rendered the declarations into the
    prompt already, so there is nothing for `--declarations` to add. The first
    version of this refusal asked only the family, which refused the README's
    own walkthrough."""
    decl = (
        "<start_of_turn>developer\n<start_function_declaration>declaration:set_colour"
        "{description:<escape>d<escape>}<end_function_declaration>\n<end_of_turn>\n"
    )
    rows_ = [
        {
            "prompt": f"{decl}<start_of_turn>user\nmake it red {i}<end_of_turn>\n"
            "<start_of_turn>model\n",
            "target": {"name": "set_colour", "args": {"colour": "red"}},
        }
        for i in range(40)
    ]

    result = prepare(request_for(write_jsonl(rows_), base_model=FUNCTIONGEMMA))

    assert result.n_rows == 40


def test_the_report_records_the_declarations_the_targets_were_checked_against(
    tmp_path, write_jsonl, request_for
):
    """Found in review: `tune` and `verify` record the digest and `prepare` did
    not, so a split could not be traced to the tool list it was checked with.
    Bare prompts, so the runtime adds a declaration turn this stage cannot
    count, and the report says the length check undercounts."""
    declarations = _declarations(tmp_path, "set_colour")
    rows_ = [
        {"prompt": f"make it red {i}", "target": {"name": "set_colour", "args": {"colour": "red"}}}
        for i in range(40)
    ]

    result = prepare(
        request_for(write_jsonl(rows_), base_model=FUNCTIONGEMMA, declarations=declarations)
    )

    record = result.as_dict()
    assert record["declarations_sha256"] == read_declarations(declarations)[1]
    assert record["request"]["declarations"] == str(declarations)
    assert any("without the declaration turn" in text for text in result.limitations)


@pytest.mark.parametrize(
    "extra",
    [
        {"tokens": None},  # no lengths were measured, so none undercount
        # A counter that raised measured nothing either.
        {"tokens": FakeTokenCounter(raises=TokenCountUnavailable("environment unavailable"))},
        # No declaration turn is added for it. Rendered by the application:
        # bare prompts with declarations are refused for it, as `tune` refuses
        # them (`test_tunes_tool_channel_check_runs_in_prepare`).
        {"base_model": "Qwen/Qwen3.5-4B"},
    ],
)
def test_the_length_note_is_said_only_where_it_is_true(tmp_path, write_jsonl, request_for, extra):
    """Found in review: it fired with no tokenizer and for a family whose
    runtime puts no declaration turn in front of the prompt."""
    declarations = _declarations(tmp_path, "set_colour")
    rows_ = [
        {"prompt": f"make it red {i}", "target": {"name": "set_colour", "args": {"colour": "red"}}}
        for i in range(40)
    ]
    params = {"base_model": FUNCTIONGEMMA, "declarations": declarations} | extra
    if params["base_model"] != FUNCTIONGEMMA:
        rows_ = [
            {
                "prompt": f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n",
                "completion": "red",
            }
            for r in rows_
        ]

    result = prepare(request_for(write_jsonl(rows_), **params))

    assert not any("without the declaration turn" in text for text in result.limitations)


def test_an_undeclared_tool_is_a_reason_not_an_exception(tmp_path):
    from litetune.declarations import argument_problem

    parsed = read_declarations(_declarations(tmp_path, "set_colour"))[0]

    assert argument_problem(parsed, "open_app", {}) == "calls 'open_app', which is not declared"


def test_the_arguments_are_written_in_the_order_the_declarations_are_sorted_into():
    """The runtime's grammar enforces the declared property order, and
    `declarations.py` sorts the declarations. Measured 2026-09-17: a model
    trained in the dataset's own argument order lost an argument on 112 of 640
    rows under the grammar -- `send_email` came back as `subject, to`, never
    with `body`, because `body` sorts first and the model wrote it last.
    """
    call = ToolCall(name="send_email", args={"to": "a@b.c", "subject": "hi", "body": "text"})

    assert render_call(call) == (
        "<start_function_call>call:send_email{"
        "body:<escape>text<escape>,subject:<escape>hi<escape>,to:<escape>a@b.c<escape>"
        "}<end_function_call>"
    )


def test_a_prerendered_split_records_the_declarations_bytes_and_no_length_note(
    tmp_path, write_jsonl, request_for
):
    """In `prerendered` the application renders the file as it is: the bytes
    are the record, and the prompts carry the declaration turn already, so the
    lengths measured count it."""
    declarations = _declarations(tmp_path, "set_colour")
    turn = "<start_of_turn>developer\ntools<end_of_turn>\n<start_of_turn>user\n"
    rows_ = [
        {
            "prompt": f"{turn}make it red {i}<end_of_turn>\n<start_of_turn>model\n",
            "target": {"name": "set_colour", "args": {"colour": "red"}},
        }
        for i in range(40)
    ]

    result = prepare(
        request_for(write_jsonl(rows_), base_model=FUNCTIONGEMMA, declarations=declarations)
    )

    assert result.as_dict()["declarations_sha256"] == hash_file(declarations)
    assert hash_file(declarations) != read_declarations(declarations)[1]
    assert not any("without the declaration turn" in text for text in result.limitations)


def test_a_split_has_the_same_digest_on_a_platform_that_rewrites_newlines(
    tmp_path, write_jsonl, request_for, windows_text_writes
):
    """The digest the report publishes is of rows, not of a platform's line ending.

    `_write_split` hashes the file it just wrote, and that digest is what
    `prepare` records as `dataset.content_sha256` and
    `eval.heldout_content_sha256` -- the values a user pastes into a spec, and
    the ones the report calls the thing the split is a function of. A text
    write that turns `\n` into `\r\n` gives identical rows a different digest,
    so a spec written on one machine fails its data check on another.
    """
    data = write_jsonl(rows(6, tool="open_app"))

    result = prepare(request_for(data))

    assert result.train is not None
    for split in (result.train, result.heldout):
        assert (
            b"\r\n" not in split.path.read_bytes()
        ), "the rows are the split's identity; a line ending is the platform's"
    # The digest a spec carries, against the bytes those rows have with no
    # translation anywhere: computed here rather than by a second `prepare`
    # under the same fixture, which would compare a platform with itself.
    for split in (result.train, result.heldout):
        rows_as_written = split.path.read_text(encoding="utf-8").splitlines()
        payload = "".join(line + "\n" for line in rows_as_written).encode("utf-8")
        assert split.content_sha256 == f"sha256:{hashlib.sha256(payload).hexdigest()}"


# ---------------------------------------------------------------------------
# Decision rows
# ---------------------------------------------------------------------------

GEMMA_270M = "google/gemma-3-270m-it"

EMOTIONS = ("sadness", "joy", "anger")


def decision_rows(n_per_option: int = 4, options: Sequence[str] = EMOTIONS) -> list[dict]:
    return [
        {"prompt": f"text {i} about {option}", "label": option}
        for option in options
        for i in range(n_per_option)
    ]


@pytest.fixture(autouse=True)
def _few_calibration_rows(certify_on_few_rows):
    """These tests split a few dozen decision rows; the certification minimum is tested
    on its own (`test_a_choice_split_too_small_to_certify_a_threshold_fails`)."""


@pytest.fixture
def questions(tmp_path):
    def _write(obj: dict[str, Any] | None = None) -> Path:
        path = tmp_path / "questions.json"
        path.write_text(
            json.dumps(
                obj
                or {
                    "type": "choice",
                    "question": "Which emotion does the text express?",
                    "options": [
                        {"id": "sadness"},
                        {"id": "joy", "description": "happy"},
                        {"id": "anger"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        return path

    return _write


def split_records(split) -> list[dict]:
    return [json.loads(line) for line in split.path.read_text(encoding="utf-8").splitlines()]


def all_records(result) -> list[dict]:
    return [r for s in (result.train, result.calibration, result.heldout) for r in split_records(s)]


def test_decision_rows_are_rendered_into_the_contract_with_the_id_as_completion(
    write_jsonl, request_for, questions
):
    result = prepare(
        request_for(write_jsonl(decision_rows()), questions=questions(), base_model=GEMMA_270M)
    )

    assert result.train is not None and result.heldout is not None
    records = all_records(result)
    assert len(records) == 12
    for record in records:
        state, _, rest = record["prompt"].partition("\n\n")
        i, option = (record["source_line"] - 1) % 4, EMOTIONS[(record["source_line"] - 1) // 4]
        assert state == f"text {i} about {option}"
        assert rest == (
            "Question: Which emotion does the text express?\nOptions:\n- sadness\n"
            "- joy: happy\n- anger\nAnswer with the id of one option."
        )
        assert record["completion"] == record["target"] == option


def test_the_decision_is_written_beside_the_split_and_reads_back(
    write_jsonl, request_for, questions
):
    from litetune.decisions import read_questions

    result = prepare(request_for(write_jsonl(decision_rows()), questions=questions()))

    assert result.decision is not None and result.decision.path is not None
    assert result.decision.path == result.train.path.parent / "decision.json"
    decision, _ = read_questions(result.decision.path)
    assert decision == result.decision.decision
    report = json.loads(result.report_path.read_text(encoding="utf-8"))["decision"]
    assert report["source"] == "questions"
    assert report["decision"]["options"][1] == {"id": "joy", "description": "happy"}
    assert report["decision_sha256"] == decision.digest() == hash_file(result.decision.path)
    assert report["questions_sha256"] == hash_file(result.request.questions)
    counts = report["rows_per_option"]
    assert list(counts) == list(EMOTIONS)
    assert all(
        c["all"] == 4 and c["train"] + c["calibration"] + c["heldout"] == 4 for c in counts.values()
    )
    assert report["untrained_options"] == []


def test_the_decision_record_is_written_with_unix_newlines(
    write_jsonl, request_for, questions, windows_text_writes
):
    result = prepare(request_for(write_jsonl(decision_rows()), questions=questions()))

    assert result.decision is not None and result.decision.path is not None
    assert b"\r\n" not in result.decision.path.read_bytes()
    assert hash_file(result.decision.path) == result.decision.decision.digest()


def test_labels_without_answers_are_decisions_under_the_generic_question(write_jsonl, request_for):
    from litetune.decisions import GENERIC_QUESTION
    from litetune.prepare import DECISION_INFERRED

    result = prepare(request_for(write_jsonl(decision_rows())))

    assert result.decision is not None
    assert result.decision.decision.question == GENERIC_QUESTION
    assert result.decision.decision.ids == ("anger", "joy", "sadness")
    assert DECISION_INFERRED.format(question=GENERIC_QUESTION) in result.limitations
    assert json.loads(result.report_path.read_text())["decision"]["source"] == "labels"


def test_a_label_beside_a_completion_is_read_as_it_always_was(write_jsonl, request_for):
    data = [{"prompt": f"p{i}", "completion": "c", "label": "x"} for i in range(6)]

    result = prepare(request_for(write_jsonl(data)))

    assert result.decision is None
    assert {r["prompt"] for r in split_records(result.train)} <= {f"p{i}" for i in range(6)}


def test_a_labelled_row_in_an_ordinary_split_is_named_as_a_decision_row(write_jsonl, request_for):
    data = [{"prompt": "p", "completion": "c"}, {"prompt": "q", "label": "x"}]

    with pytest.raises(PrepareError, match=r"data.jsonl:2: a row with a 'label' and no completion"):
        prepare(request_for(write_jsonl(data)))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"prompt": "no label"}, r":13: no 'label'"),
        ({"prompt": "both", "label": "joy", "completion": "joy"}, r":13: .*\['completion'\]"),
        ({"prompt": "both", "label": "joy", "target": "joy"}, r":13: .*\['target'\]"),
        ({"prompt": "x", "label": 2}, r":13: the label must be an option id"),
        ({"prompt": "x", "label": "love"}, r":13: the label 'love' is not one of the options"),
        ({"prompt": "x", "label": None}, r":13: the label is null"),
        ({"prompt": "", "label": "joy"}, r":13: the prompt is empty"),
        ({"prompt": "x<end_of_turn>", "label": "joy"}, r":13: the prompt contains"),
    ],
)
def test_a_decision_row_that_cannot_be_trained_is_refused_by_line(
    write_jsonl, request_for, questions, extra, message
):
    with pytest.raises(PrepareError, match=message):
        prepare(request_for(write_jsonl([*decision_rows(), extra]), questions=questions()))


@pytest.mark.parametrize("marker", ADDED_MARKERS)
def test_each_familys_structural_marker_in_a_decision_is_refused(
    write_jsonl, request_for, questions, marker
):
    extra = {"prompt": f"x {marker} y", "label": "joy"}
    with pytest.raises(PrepareError, match=rf":13: the prompt contains {re.escape(repr(marker))}"):
        prepare(request_for(write_jsonl([*decision_rows(), extra]), questions=questions()))

    obj = {"question": "Which emotion?", "options": [{"id": e} for e in EMOTIONS]}
    obj["options"][1]["description"] = f"happy {marker}"
    with pytest.raises(PrepareError, match="control token"):
        prepare(request_for(write_jsonl(decision_rows()), questions=questions(obj)))


def test_a_null_label_trains_the_none_option(write_jsonl, request_for, questions):
    path = questions(
        {
            "question": "Which emotion?",
            "options": [{"id": e} for e in EMOTIONS],
            "none_option": "none_of_these",
        }
    )
    data = decision_rows() + [{"prompt": f"weather {i}", "label": None} for i in range(4)]

    result = prepare(request_for(write_jsonl(data), questions=path))

    records = all_records(result)
    outside = [r for r in records if r["prompt"].startswith("weather")]
    assert len(outside) == 4
    assert all(r["completion"] == "none_of_these" for r in outside)
    assert all(
        r["prompt"].endswith("- anger\n- none_of_these\nAnswer with the id of one option.")
        for r in records
    )
    assert result.decision.rows["none_of_these"] == 4


def test_an_option_with_no_training_row_stops_the_split(write_jsonl, request_for, questions):
    from litetune.prepare import OPTIONS_CHECK

    path = questions({"question": "Which?", "options": [{"id": e} for e in (*EMOTIONS, "love")]})

    result = prepare(request_for(write_jsonl(decision_rows()), questions=path))

    check = next(c for c in result.checks.checks if c.name == OPTIONS_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "1 of 4 options have no training row: 'love'" in check.detail
    assert result.outcome is Outcome.FAILED
    assert result.train is None and result.heldout is None
    assert result.decision.path is None
    assert not (result.request.output_dir / "decision.json").exists()
    assert not (result.request.output_dir / "train.jsonl").exists()
    assert any(s.name == SPLIT_CHECK and OPTIONS_CHECK in s.reason for s in result.skipped)
    assert result.decision.untrained == ("love",)


def test_an_option_whose_rows_were_all_held_out_is_untrained(write_jsonl, request_for):
    from litetune.prepare import OPTIONS_CHECK

    data = decision_rows(n_per_option=6) + [{"prompt": "rare", "label": "zzz"}]
    data_path = write_jsonl(data)
    seed = next(
        s
        for s in range(200)
        if any(
            r.completion == "zzz"
            for r in split_rows(
                [Row(i, d["prompt"], d["label"], d["label"]) for i, d in enumerate(data, 1)],
                hash_file(data_path),
                s,
                4,
            )[1]
        )
    )

    result = prepare(request_for(data_path, seed=seed, heldout_size=4))

    check = next(c for c in result.checks.checks if c.name == OPTIONS_CHECK)
    assert check.outcome is Outcome.FAILED
    assert result.decision.untrained == ("zzz",)
    assert result.decision.heldout["zzz"] == 1


def test_every_option_trained_passes_and_names_the_fewest(write_jsonl, request_for, questions):
    from litetune.prepare import OPTIONS_CHECK

    result = prepare(
        request_for(write_jsonl(decision_rows(n_per_option=10)), questions=questions())
    )

    check = next(c for c in result.checks.checks if c.name == OPTIONS_CHECK)
    assert check.outcome is Outcome.PASSED
    assert check.detail.startswith("all 3 options have training rows; the fewest is ")


def test_decision_rows_are_not_profiled_for_exact_match(write_jsonl, request_for, questions):
    from litetune.prepare import NO_SCOREABILITY_FOR_DECISIONS

    result = prepare(
        request_for(write_jsonl(decision_rows(n_per_option=10)), questions=questions())
    )

    assert result.arguments == ()
    assert not any(c.name == SCOREABILITY_CHECK for c in result.checks.checks)
    assert any(
        s.name == SCOREABILITY_CHECK and s.reason == NO_SCOREABILITY_FOR_DECISIONS
        for s in result.skipped
    )
    # With every check that ran passing, so does the stage.
    assert result.outcome is Outcome.PASSED


def test_decision_rows_with_declarations_are_refused(tmp_path, write_jsonl, request_for, questions):
    with pytest.raises(PrepareError, match="never with a tool call"):
        prepare(
            request_for(
                write_jsonl(decision_rows()),
                questions=questions(),
                declarations=_declarations(tmp_path, "open_app"),
            )
        )


def test_a_decision_split_for_a_model_with_no_family_rule_is_refused(
    write_jsonl, request_for, questions
):
    with pytest.raises(PrepareError, match="has no family rule for"):
        prepare(
            request_for(
                write_jsonl(decision_rows()),
                questions=questions(),
                base_model="meta-llama/Llama-3.2-1B",
            )
        )


def test_a_decision_split_for_a_checkpoint_only_its_config_names_is_refused(
    tmp_path, write_jsonl, request_for, questions
):
    checkpoint = tmp_path / "tuned"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_type": "gemma3_text"}', encoding="utf-8")
    with pytest.raises(PrepareError, match="identified only by its config.json"):
        prepare(
            request_for(
                write_jsonl(decision_rows()), questions=questions(), base_model=str(checkpoint)
            )
        )


@pytest.mark.parametrize(
    ("model", "family"),
    [("google/gemma-4-E4B-it", "gemma-4-e4b")],
)
def test_a_decision_split_for_an_unmeasured_family_is_written_with_a_limitation(
    write_jsonl, request_for, questions, model, family
):
    from litetune.prepare import DECISION_FAMILY_UNMEASURED

    result = prepare(
        request_for(write_jsonl(decision_rows()), questions=questions(), base_model=model)
    )

    assert result.decision is not None
    assert DECISION_FAMILY_UNMEASURED.format(model=model, family=family) in result.limitations


@pytest.mark.parametrize(
    ("model", "family", "measured"),
    [
        (FUNCTIONGEMMA, "functiongemma", "google/functiongemma-270m-it"),
        ("google/gemma-4-E2B-it", "gemma-4-e2b", "google/gemma-4-E2B-it"),
        ("Qwen/Qwen3-1.7B", "qwen-3", "Qwen/Qwen3-0.6B and Qwen/Qwen3-1.7B"),
        (
            "Qwen/Qwen2.5-0.5B-Instruct",
            "qwen-2.5",
            "Qwen/Qwen2.5-0.5B-Instruct and Qwen/Qwen2.5-1.5B-Instruct",
        ),
        ("openbmb/MiniCPM5-1B", "minicpm5", "openbmb/MiniCPM5-1B"),
        ("ibm-granite/granite-4.1-3b", "granite-4.1", "ibm-granite/granite-4.1-3b"),
        ("Qwen/Qwen3.5-2B", "qwen-3.5", "Qwen/Qwen3.5-0.8B"),
        ("LiquidAI/LFM2.5-VL-450M", "lfm2.5-vl", "LiquidAI/LFM2.5-VL-450M"),
        (
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            "smolvlm2",
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        ),
        ("OpenGVLab/InternVL3-1B-hf", "internvl3", "OpenGVLab/InternVL3-1B-hf"),
    ],
)
def test_a_decision_split_for_a_family_measured_on_one_task_says_which_models(
    write_jsonl, request_for, questions, model, family, measured
):
    from litetune.prepare import DECISION_FAMILY_MEASURED_ONCE, DECISION_FAMILY_UNMEASURED

    result = prepare(
        request_for(write_jsonl(decision_rows()), questions=questions(), base_model=model)
    )

    assert result.decision is not None
    # The three picture models were measured on 2026-12-24, the others on 2026-10-20.
    day = "2026-12-24" if family in ("lfm2.5-vl", "smolvlm2", "internvl3") else "2026-10-20"
    when = f'{day}; MEASUREMENTS.md, "Every family on emotion"'
    said = DECISION_FAMILY_MEASURED_ONCE.format(
        model=model, family=family, measured=measured, when=when
    )
    assert said in result.limitations
    assert DECISION_FAMILY_UNMEASURED.format(model=model, family=family) not in result.limitations


def test_what_was_and_was_not_measured_is_said_per_model(write_jsonl, request_for, questions):
    from litetune.prepare import DECISION_MODEL_UNMEASURED, DECISION_MODEL_UNNAMED

    def limitations(**kwargs) -> list[str]:
        data = write_jsonl(decision_rows(n_per_option=10))
        return prepare(request_for(data, questions=questions(), **kwargs)).limitations

    assert DECISION_MODEL_UNNAMED in limitations()
    measured = limitations(base_model=GEMMA_270M)
    assert DECISION_MODEL_UNNAMED not in measured
    assert not any("is a Gemma 3 text model" in text for text in measured)
    one_b = "google/gemma-3-1b-it"
    assert DECISION_MODEL_UNMEASURED.format(model=one_b) in limitations(base_model=one_b)


@pytest.mark.parametrize(
    ("kind", "text"),
    [
        (
            "noul",
            "this is a noul question. Option scoring has trained and measured Choice on several "
            "tasks, and noul on two",
        ),
        (
            "score",
            "this is a score question. Option scoring has trained and measured Choice on several "
            "tasks, and score on one only",
        ),
    ],
)
def test_a_question_type_measured_on_fewer_tasks_says_how_many(
    write_jsonl, request_for, questions, kind, text
):
    """Spelled out: MEASUREMENTS.md's decisions section is what this sentence claims."""
    obj: dict[str, Any] = {"type": kind, "question": "Q?"}
    ids = list(NOUL_IDS) if kind == "noul" else ["0", "1"]
    if kind == "score":
        obj["options"] = ["low", "high"]
    data = [{"prompt": f"s{i}", "label": ids[i % 2]} for i in range(20)]

    result = prepare(request_for(write_jsonl(data), questions=questions(obj)))

    assert text in result.limitations
    assert result.decision.decision.ids == tuple(ids)


def test_a_choice_question_carries_no_type_limitation(write_jsonl, request_for, questions):
    from litetune.prepare import DECISION_TYPE_LESS_MEASURED

    result = prepare(
        request_for(write_jsonl(decision_rows(n_per_option=10)), questions=questions())
    )

    # Every wording so far: "Only Choice questions ...", "this is a choice question ...".
    phrase = DECISION_TYPE_LESS_MEASURED.split("{kind}")[1]
    assert phrase.strip()
    assert not any(
        phrase in text or "choice question" in text.lower() for text in result.limitations
    )


def test_the_length_check_counts_the_rendered_prompt(write_jsonl, request_for, questions):
    """The options are part of every prompt, so they are what fills the window."""
    counter = FakeTokenCounter()
    prepare(request_for(write_jsonl(decision_rows()), questions=questions(), tokens=counter))

    counted = counter.calls[0]
    assert len(counted) == 24
    assert all(text.endswith("Answer with the id of one option.") for text in counted[:12])
    assert counted[12:] == [r["label"] for r in decision_rows()]


def test_a_decision_split_sets_a_tenth_aside_for_calibration(write_jsonl, request_for, questions):
    data = write_jsonl(decision_rows(n_per_option=20))

    result = prepare(request_for(data, questions=questions()))

    assert result.calibration is not None
    assert result.calibration.path.name == "calibration.jsonl"
    assert (result.train.n, result.calibration.n, result.heldout.n) == (42, 6, 12)
    lines = [r["source_line"] for r in all_records(result)]
    assert sorted(lines) == list(range(1, 61)), "every row lands in exactly one split"
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["calibration"]["n"] == 6
    assert sum(c["calibration"] for c in report["decision"]["rows_per_option"].values()) == 6


def test_setting_calibration_aside_leaves_the_heldout_rows_where_they_were(
    write_jsonl, request_for, questions
):
    data = write_jsonl(decision_rows(n_per_option=20))
    rows_ = [Row(i, "p", "c", "c") for i in range(1, 61)]
    _, heldout = split_rows(rows_, hash_file(data), 0, 12)

    result = prepare(request_for(data, questions=questions()))

    assert {r["source_line"] for r in split_records(result.heldout)} == {r.lineno for r in heldout}


def test_a_calibration_size_is_honoured_or_the_shortfall_said(write_jsonl, request_for, questions):
    data = write_jsonl(decision_rows(n_per_option=20))

    exact = prepare(request_for(data, questions=questions(), calibration_size=9))
    assert exact.calibration.n == 9
    assert not any("calibration split of" in text for text in exact.limitations)

    # One training row is left, and two options lose theirs, so no split is
    # written; the shortfall is still said.
    short = prepare(request_for(data, questions=questions(), calibration_size=100))
    assert sum(short.decision.calibration.values()) == 47
    assert sum(short.decision.train.values()) == 1
    assert any("calibration split of 100 was requested" in text for text in short.limitations)


def test_supplied_text_groups_never_split_and_report_changed_heldout_size(write_jsonl, request_for):
    records = rows(12)
    for i, record in enumerate(records):
        record["group"] = f"g{i // 3}"
    result = prepare(request_for(write_jsonl(records), heldout_size=2))
    split_of = {}
    for split in (result.train, result.heldout):
        for row in split_records(split):
            group = records[row["source_line"] - 1]["group"]
            assert split_of.setdefault(group, split.path.name) == split.path.name
    assert any(
        "same supplied group" in text and "3 rows were held out" in text and "where 2 and 0" in text
        for text in result.limitations
    )


def test_supplied_text_groups_never_split_with_calibration_and_report_sizes(
    write_jsonl, request_for, questions
):
    records = decision_rows(n_per_option=12)
    for i, record in enumerate(records):
        record["group"] = f"g{i // 2}"
    result = prepare(
        request_for(write_jsonl(records), questions=questions(), heldout_size=7, calibration_size=7)
    )
    split_of = {}
    for split in (result.train, result.calibration, result.heldout):
        assert split is not None
        for row in split_records(split):
            group = records[row["source_line"] - 1]["group"]
            assert split_of.setdefault(group, split.path.name) == split.path.name
    assert any(
        "same supplied group" in text and "where 7 and 7 were asked" in text
        for text in result.limitations
    )


def test_supplied_text_groups_land_on_one_side_in_every_rows_file(
    tmp_path, write_jsonl, request_for, questions
):
    # Two rows files about the same groups, with different content: each shared
    # group is placed by its name and the seed, not by the file it is in.
    side = []
    for name, extra in (("first", ""), ("second", " again")):
        records = decision_rows(n_per_option=12)
        for i, record in enumerate(records):
            record["prompt"] += extra
            record["group"] = f"g{i // 2}"
        result = prepare(
            request_for(
                write_jsonl(records, f"{name}.jsonl"),
                questions=questions(),
                output_dir=tmp_path / name,
            )
        )
        side.append(
            {
                records[row["source_line"] - 1]["group"]: split.path.name
                for split in (result.train, result.calibration, result.heldout)
                for row in split_records(split)
            }
        )
    assert side[0] == side[1]
    assert set(side[0].values()) == {"train.jsonl", "calibration.jsonl", "heldout.jsonl"}


@pytest.mark.parametrize("seed", range(12))
def test_a_key_split_of_two_groups_holds_one_out_and_trains_on_the_other(seed):
    rows = [Row(i + 1, f"p{i}", "c", None, group=f"g{i % 2}") for i in range(4)]
    groups = row_split_groups(rows, pictures=False)
    # Asked for one held-out row of four: whatever the draws, each side gets a group.
    train, calibration, held, _ = split_grouped_by_key(rows, groups, seed, 1, 0)
    assert calibration == []
    assert len({row.group for row in train}) == 1 and len({row.group for row in held}) == 1
    assert {row.group for row in train} != {row.group for row in held}
    # Asked for nearly everything: training still keeps a group.
    train, calibration, held, _ = split_grouped_by_key(rows, groups, seed, 3, 0)
    assert train and held


@pytest.mark.parametrize("seed", range(12))
def test_a_key_split_of_three_groups_fills_every_split_and_names_what_it_moved(seed):
    # 7/7/6 rows: whatever the draws, three groups fill three splits.
    rows = [Row(i + 1, f"p{i}", "c", None, group="abc"[min(i // 7, 2)]) for i in range(20)]
    groups = row_split_groups(rows, pictures=False)
    train, calibration, held, moved = split_grouped_by_key(rows, groups, seed, 4, 2)
    sides = [{row.group for row in part} for part in (train, calibration, held)]
    assert [len(side) for side in sides] == [1, 1, 1]
    keys = {f"group:{group}" for group in "abc"}
    assert set(moved) <= keys
    # A group not moved sits where its own draw puts it: below 4/20 held out,
    # below 6/20 set aside, otherwise trained on.
    for side, part in zip(sides, ("train", "calibration", "held"), strict=True):
        for group in side - {key.removeprefix("group:") for key in moved}:
            payload = f"group:{group}:{seed}".encode()
            draw = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64
            expected = "held" if draw < 4 / 20 else "calibration" if draw < 6 / 20 else "train"
            assert part == expected


def _real_certification_minimum(monkeypatch):
    import litetune.prepare
    from litetune.calibration import min_certifiable_rows

    monkeypatch.setattr(litetune.prepare, "min_certifiable_rows", min_certifiable_rows)


def _calibration_rows_check(result):
    from litetune.prepare import CALIBRATION_ROWS_CHECK

    return next((c for c in result.checks.checks if c.name == CALIBRATION_ROWS_CHECK), None)


def test_two_groups_leave_no_calibration_row_and_the_split_fails(
    write_jsonl, request_for, questions
):
    # The audit's two_groups2.jsonl: two supplied groups, each with both labels.
    records = [
        {"prompt": f"state {i}", "label": "ab"[i % 2], "group": f"g{i // 10}"} for i in range(20)
    ]
    result = prepare(request_for(write_jsonl(records)))

    assert result.outcome is Outcome.FAILED
    check = _calibration_rows_check(result)
    assert check is not None and check.outcome is Outcome.FAILED
    assert check.detail.startswith("no row is left for the calibration split")
    assert result.train is None and result.calibration is None and result.heldout is None
    assert not (result.request.output_dir / "calibration.jsonl").exists()
    assert not (result.request.output_dir / "train.jsonl").exists()


def test_three_groups_always_give_calibration_a_group():
    from litetune.prepare import split_grouped

    # Two small groups and a large one: a held-out split that asks for nearly every
    # row takes whole groups, and must stop short of the one calibration needs.
    for seed in range(24):
        rows = [Row(i + 1, f"p{i}", "c", None, group="ab"[i] if i < 2 else "c") for i in range(12)]
        groups = row_split_groups(rows, pictures=False)
        split = split_grouped(rows, groups, "sha256:x", seed, 10, 1)
        assert split is not None
        train, calibration, held = split
        assert train and calibration and held, seed
        sides = [{row.group for row in part} for part in (train, calibration, held)]
        assert [len(side) for side in sides] == [1, 1, 1]


def test_a_choice_split_too_small_to_certify_a_threshold_fails(
    write_jsonl, request_for, questions, monkeypatch
):
    from litetune.calibration import certification_split, min_certifiable_rows

    _real_certification_minimum(monkeypatch)
    result = prepare(
        request_for(write_jsonl(decision_rows(n_per_option=60)), questions=questions())
    )

    check = _calibration_rows_check(result)
    assert check is not None and check.outcome is Outcome.FAILED
    in_scope = check.observed["in_scope"]
    assert check.observed["certifying"] == len(certification_split(in_scope)[1])
    assert check.observed["needed"] == min_certifiable_rows()
    assert "--calibration-size" in check.detail
    assert result.outcome is Outcome.FAILED and result.calibration is None
    # The size it names is the smallest that can certify.
    enough = int(check.detail.split("at least ")[1].split(" ")[0])
    assert len(certification_split(enough)[1]) == min_certifiable_rows()
    assert len(certification_split(enough - 1)[1]) < min_certifiable_rows()


def test_a_choice_split_too_small_for_any_calibration_size_says_add_rows(
    write_jsonl, request_for, questions, monkeypatch
):
    _real_certification_minimum(monkeypatch)
    result = prepare(
        request_for(write_jsonl(decision_rows(n_per_option=10)), questions=questions())
    )
    check = _calibration_rows_check(result)
    assert check is not None and check.outcome is Outcome.FAILED
    assert "add rows" in check.detail and "--calibration-size" not in check.detail


def test_a_choice_split_large_enough_to_certify_passes(
    write_jsonl, request_for, questions, monkeypatch
):
    from litetune.calibration import certification_split, min_certifiable_rows

    _real_certification_minimum(monkeypatch)
    n = next(n for n in range(1, 500) if len(certification_split(n)[1]) >= min_certifiable_rows())
    data = write_jsonl(decision_rows(n_per_option=60))
    short = prepare(request_for(data, questions=questions(), calibration_size=n - 1))
    assert short.outcome is Outcome.FAILED

    exact = prepare(request_for(data, questions=questions(), calibration_size=n))
    check = _calibration_rows_check(exact)
    assert check is not None and check.outcome is Outcome.PASSED
    assert exact.calibration is not None and exact.calibration.n == n


def test_out_of_scope_calibration_rows_need_no_certification_minimum(
    write_jsonl, request_for, questions, monkeypatch
):
    _real_certification_minimum(monkeypatch)
    data = decision_rows(n_per_option=20) + [
        {"prompt": f"weather {i}", "label": None} for i in range(40)
    ]
    result = prepare(request_for(write_jsonl(data), questions=_none_option_questions(questions)))

    assert result.decision.calibration["other"] > 0
    check = _calibration_rows_check(result)
    assert check is not None and check.outcome is Outcome.PASSED
    assert result.calibration is not None


def test_calibration_rows_all_out_of_scope_fail(write_jsonl, request_for, questions):
    from litetune.prepare import DecisionProfile, _calibration_rows_check

    decision = _none_option_decision(questions)
    profile = DecisionProfile(
        decision, None, None, {}, calibration={**{e: 0 for e in EMOTIONS}, "other": 3}
    )
    check = _calibration_rows_check(profile)
    assert check.outcome is Outcome.FAILED
    assert "every calibration row is labelled 'other'" in check.detail


def test_a_noul_split_needs_no_certification_minimum(
    write_jsonl, request_for, questions, monkeypatch
):
    _real_certification_minimum(monkeypatch)
    data = [{"prompt": f"text {i}", "label": NOUL_IDS[i % 2]} for i in range(60)]
    result = prepare(
        request_for(write_jsonl(data), questions=questions({"type": "noul", "question": "Yes?"}))
    )

    check = _calibration_rows_check(result)
    assert check is not None and check.outcome is Outcome.PASSED
    assert result.calibration is not None and result.calibration.n > 0


@pytest.mark.parametrize("with_decision", [False, True])
def test_a_group_placed_to_fill_a_split_is_a_limitation(
    write_jsonl, request_for, questions, with_decision
):
    records = decision_rows(n_per_option=4) if with_decision else rows(12)
    for i, record in enumerate(records):
        record["group"] = f"g{i // 4}"
    # One row held out (and one set aside): the groups seldom draw that low, so
    # one is moved to fill the split.
    extra = {"questions": questions(), "calibration_size": 1} if with_decision else {}
    result = prepare(request_for(write_jsonl(records), heldout_size=1, **extra))
    assert any(
        "placed so that no requested split is empty" in text and "'group:g" in text
        for text in result.limitations
    )


def test_a_key_split_of_one_group_is_none():
    rows = [Row(i + 1, f"p{i}", "c", None, group="only") for i in range(3)]
    assert split_grouped_by_key(rows, row_split_groups(rows, pictures=False), 0, 1, 1) is None


def test_a_calibration_fraction_is_a_share_of_every_row(write_jsonl, request_for, questions):
    data = write_jsonl(decision_rows(n_per_option=20))

    result = prepare(request_for(data, questions=questions(), calibration_fraction=0.25))

    assert result.calibration.n == 15


@pytest.mark.parametrize("flag", [{"calibration_size": 3}, {"calibration_fraction": 0.1}])
def test_calibration_is_for_decision_rows_only(write_jsonl, request_for, flag):
    with pytest.raises(PrepareError, match="decision rows only"):
        prepare(request_for(write_jsonl(rows(10)), **flag))


def test_an_ordinary_split_writes_no_calibration_file(write_jsonl, request_for):
    result = prepare(request_for(write_jsonl(rows(10))))

    assert result.calibration is None
    assert not (result.request.output_dir / "calibration.jsonl").exists()


def test_a_none_option_with_no_calibration_row_says_the_threshold_falls_back(
    write_jsonl, request_for, questions
):
    path = questions(
        {"question": "Which?", "options": [{"id": e} for e in EMOTIONS], "none_option": "other"}
    )
    data = decision_rows(n_per_option=20) + [{"prompt": "weather", "label": None}]
    data_path = write_jsonl(data)
    from litetune.prepare import split_calibration

    as_rows = [Row(i, d["prompt"], "c", "c") for i, d in enumerate(data, 1)]
    # A seed that leaves the one out-of-scope row in training.
    seed = next(
        s
        for s in range(200)
        if 61 in {r.lineno for r in split_calibration(as_rows, hash_file(data_path), s, 12, 6)[0]}
    )

    result = prepare(request_for(data_path, questions=path, heldout_size=12, seed=seed))

    assert result.decision.calibration["other"] == 0
    assert any("falls back to the error budget" in text for text in result.limitations)


def _none_option_decision(questions):
    from litetune.decisions import read_questions

    return read_questions(_none_option_questions(questions))[0]


def _none_option_questions(questions):
    return questions(
        {"question": "Which?", "options": [{"id": e} for e in EMOTIONS], "none_option": "other"}
    )


def test_a_none_option_with_calibration_rows_does_not_say_the_threshold_falls_back(
    write_jsonl, request_for, questions
):
    data = decision_rows(n_per_option=20) + [
        {"prompt": f"weather {i}", "label": None} for i in range(40)
    ]

    result = prepare(request_for(write_jsonl(data), questions=_none_option_questions(questions)))

    assert result.decision.calibration["other"] > 0
    assert not any("falls back to the error budget" in t for t in result.limitations)


def test_a_thin_out_of_scope_calibration_says_a_single_misread_row_sets_the_threshold(
    write_jsonl, request_for, questions
):
    data = decision_rows(n_per_option=20) + [
        {"prompt": f"weather {i}", "label": None} for i in range(40)
    ]

    thin = prepare(
        request_for(
            write_jsonl(data), questions=_none_option_questions(questions), calibration_size=10
        )
    )

    held = thin.decision.calibration["other"]
    assert 1 <= held < 10
    assert any(
        f"the calibration rows hold {held} out-of-scope row(s); with fewer than 10" in text
        and "Give the calibration split at least 10" in text
        for text in thin.limitations
    )

    enough = prepare(
        request_for(
            write_jsonl(data), questions=_none_option_questions(questions), calibration_size=60
        )
    )
    assert enough.decision.calibration["other"] >= 10
    assert not any("single confidently misread row" in text for text in enough.limitations)


def test_a_decision_without_a_none_option_has_no_thin_calibration_limitation(
    write_jsonl, request_for, questions
):
    result = prepare(
        request_for(write_jsonl(decision_rows(n_per_option=20)), questions=questions())
    )

    assert not any("out-of-scope row(s)" in text for text in result.limitations)


# -- the tokenizer's own special tokens in a decision --------------------------------

# Special in Qwen/Qwen3.5-0.8B's tokenizer_config.json at 2fc0636, and in no
# hand list `decisions.CONTROL_TEXT` holds.
QWEN35_AUDIO = ("<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<tts_pad>")


def _audio_counter(**kwargs) -> FakeTokenCounter:
    return FakeTokenCounter(specials=(*FakeTokenCounter().specials, *QWEN35_AUDIO), **kwargs)


def test_a_state_holding_a_special_token_only_the_tokenizer_knows_is_refused(
    write_jsonl, request_for, questions
):
    from litetune.decisions import state_problem

    data = decision_rows()
    data[5]["prompt"] = "look <|audio_pad|> here"
    assert state_problem(data[5]["prompt"]) is None  # the hand list lets it through

    with pytest.raises(
        PrepareError, match=r"data.jsonl:6: the decision prompt holds '<\|audio_pad\|>'"
    ):
        prepare(request_for(write_jsonl(data), questions=questions(), tokens=_audio_counter()))


def test_an_option_description_holding_a_special_token_is_refused(
    write_jsonl, request_for, questions
):
    obj = {
        "question": "Which emotion?",
        "options": [
            {"id": "sadness"},
            {"id": "joy", "description": "<|audio_start|>happy"},
            {"id": "anger"},
        ],
    }

    with pytest.raises(PrepareError, match=r"holds '<\|audio_start\|>'.*reads as a special"):
        prepare(
            request_for(
                write_jsonl(decision_rows()), questions=questions(obj), tokens=_audio_counter()
            )
        )


def test_the_first_special_token_asked_for_is_of_every_decision_prompt_and_answer(
    write_jsonl, request_for, questions
):
    counter = _audio_counter()

    result = prepare(
        request_for(write_jsonl(decision_rows()), questions=questions(), tokens=counter)
    )

    assert result.decision is not None
    (asked,) = counter.special_calls
    assert len(asked) == 2 * result.n_rows
    assert set(asked[result.n_rows :]) == {"sadness", "joy", "anger"}


def test_a_tokenizer_that_cannot_say_leaves_the_hand_list_and_a_limitation(
    write_jsonl, request_for, questions
):
    from litetune.prepare import SPECIALS_UNCHECKED, TokenCountUnavailable

    counter = _audio_counter(special_raises=TokenCountUnavailable("no tokenizer here"))

    result = prepare(
        request_for(write_jsonl(decision_rows()), questions=questions(), tokens=counter)
    )

    assert SPECIALS_UNCHECKED.format(why="no tokenizer here") in result.limitations


def test_rows_that_are_not_a_decision_are_not_asked_about_special_tokens(write_jsonl, request_for):
    counter = _audio_counter()

    prepare(request_for(write_jsonl(rows(40)), tokens=counter))

    assert counter.special_calls == []


FAKE_TRANSFORMERS_TOKENIZER = """
class _Added:
    def __init__(self, content, special, single_word=False):
        self.content, self.special, self.single_word = content, special, single_word


class _Tokenizer:
    all_special_tokens = ["<|im_end|>", "<|endoftext|>"]
    all_special_ids = [10, 11]
    added_tokens_decoder = {
        1: _Added("<|vision_start|>", True),
        2: _Added("<think>", False),
        3: _Added("<|vision", True),
        4: _Added("assistant", True, single_word=True),
    }

    def _pieces(self):
        pieces = {"<|im_end|>": 10, "<|endoftext|>": 11}
        pieces.update({a.content: i for i, a in self.added_tokens_decoder.items()})
        return pieces

    def __call__(self, text, add_special_tokens=True):
        # A special or added token by longest match -- a single_word one only
        # between non-word characters -- and otherwise one id per run of other
        # non-space characters, as a word.
        pieces, out, i = self._pieces(), [], 0
        while i < len(text):
            if text[i].isspace():
                i += 1
                continue
            hit = None
            for piece in sorted(pieces, key=len, reverse=True):
                if not text.startswith(piece, i):
                    continue
                added = self.added_tokens_decoder.get(pieces[piece])
                end = i + len(piece)
                if added is not None and added.single_word and (
                    (i > 0 and text[i - 1].isalnum()) or (end < len(text) and text[end].isalnum())
                ):
                    continue
                hit = piece
                break
            if hit is not None:
                out.append(pieces[hit])
                i += len(hit)
                continue
            j = i
            while j < len(text) and not text[j].isspace() and not any(
                text.startswith(p, j) for p in pieces if p.startswith("<")
            ):
                j += 1
            out.append(1000 + len(out))
            i = max(j, i + 1)
        return {"input_ids": out}

    def convert_ids_to_tokens(self, token_id):
        return {v: k for k, v in self._pieces().items()}.get(token_id, "?")


class AutoTokenizer:
    @staticmethod
    def from_pretrained(name, **kw):
        return _Tokenizer()
"""


def test_the_token_script_reports_the_first_special_and_added_special_token(tmp_path):
    import os
    import subprocess
    import sys

    from litetune.prepare import _TOKEN_COUNT_SCRIPT

    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "transformers.py").write_text(FAKE_TRANSFORMERS_TOKENIZER, encoding="utf-8")
    script = tmp_path / "count.py"
    script.write_text(_TOKEN_COUNT_SCRIPT, encoding="utf-8")
    out = tmp_path / "out.json"
    texts = [
        "plain",
        "a <think> b",
        "x<|vision_start|>y<|im_end|>",
        "<|endoftext|> then <|vision_start|>",
        "an assistantship",
        "the assistant said",
    ]
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps({"model": "m", "texts": texts, "specials": True, "out": str(out)}),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, str(script), str(spec)],
        env=dict(os.environ, PYTHONPATH=str(fake)),
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, proc.stderr
    # Not `<think>`, an added token not marked special; at one place the longest.
    assert json.loads(out.read_text())["specials"] == [
        None,
        None,
        "<|vision_start|>",
        "<|endoftext|>",
        # `single_word`: the tokenizer emits no special id inside a word.
        None,
        "assistant",
    ]


def test_the_counter_runs_the_script_for_special_tokens_and_for_counts(tmp_path):
    import os
    import subprocess
    import sys

    from litetune.prepare import HuggingFaceTokenCounter

    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "transformers.py").write_text(FAKE_TRANSFORMERS_TOKENIZER, encoding="utf-8")

    class LocalEnv:
        name = "local"
        requirements = ()

        def run(self, argv, timeout=None):
            return subprocess.run(
                [sys.executable, *argv[1:]],
                env=dict(os.environ, PYTHONPATH=str(fake)),
                capture_output=True,
                text=True,
                timeout=timeout,
            )

    counter = HuggingFaceTokenCounter(model="m", env=LocalEnv(), auto_provision=False)

    assert counter.first_special(["a <|vision_start|>", "b"]) == ["<|vision_start|>", None]
    assert counter.count(["one two", "three"]) == [2, 1]


# ---------------------------------------------------------------------------
# The 2026-12-17 CLI audit: findings 6, 7, 12, 13, 20-22, 24, 29, 33-36
# ---------------------------------------------------------------------------


def _split_prompts(result) -> tuple[list[str], list[str]]:
    def read(split) -> list[str]:
        return [
            json.loads(line)["prompt"]
            for line in split.path.read_text(encoding="utf-8").splitlines()
        ]

    return read(result.train), read(result.heldout)


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def test_identical_rows_are_kept_on_one_side_and_counted(write_jsonl, request_for):
    """Finding 6: a row repeated ten times was in training and held out at once."""
    records = [{"prompt": "what is item 0", "target": "label0"}] * 10
    records += [{"prompt": f"what is item {i}", "target": f"label{i}"} for i in range(1, 31)]

    result = prepare(request_for(write_jsonl(records)))

    train, held = _split_prompts(result)
    assert not {_collapsed(p) for p in train} & {_collapsed(p) for p in held}
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["duplicates"]["rows"] == 9
    assert report["duplicates"]["groups"] == 1
    assert report["duplicates"]["contradicting_groups"] == 0


def test_whitespace_variants_are_one_row_for_the_split(write_jsonl, request_for):
    """The exact-text scorer collapses whitespace, so these are one example to it."""
    records = []
    for i in range(20):
        records += [
            {"prompt": f"what is item {i}", "target": f"label{i}"},
            {"prompt": f"what is item {i} ", "target": f" label{i}"},
            {"prompt": f"what  is\titem {i}", "target": f"label{i}\n"},
        ]

    result = prepare(request_for(write_jsonl(records)))

    train, held = _split_prompts(result)
    assert not {_collapsed(p) for p in train} & {_collapsed(p) for p in held}
    assert json.loads(result.report_path.read_text(encoding="utf-8"))["duplicates"]["rows"] == 40


def test_identical_decision_rows_are_kept_on_one_side(write_jsonl, request_for, questions):
    records = decision_rows(n_per_option=10)
    records += [{"prompt": "text 0 about joy", "label": "joy"}] * 5

    result = prepare(request_for(write_jsonl(records), questions=questions()))

    sides = [
        {json.loads(line)["prompt"] for line in split.path.read_text(encoding="utf-8").splitlines()}
        for split in (result.train, result.calibration, result.heldout)
    ]
    assert not (sides[0] & sides[1] or sides[0] & sides[2] or sides[1] & sides[2])


def test_identical_schema_rows_are_kept_on_one_side(write_jsonl, request_for):
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    records = [{"prompt": "weather in paris", "schema": schema, "target": {"city": "paris"}}] * 8
    records += [
        {"prompt": f"weather in city{i}", "schema": schema, "target": {"city": f"city{i}"}}
        for i in range(32)
    ]

    result = prepare(request_for(write_jsonl(records)))

    train, held = _split_prompts(result)
    assert not set(train) & set(held)


def test_identical_rows_under_different_groups_do_not_straddle():
    rows = [Row(i + 1, f"p{i}", "c", f"c{i}", group=f"g{i}") for i in range(10)]
    rows += [Row(11 + i, "same  prompt", "c", "same", group=f"other{i}") for i in range(10)]
    groups = row_split_groups(rows, pictures=False)
    for seed in range(12):
        train, _, held, _ = split_grouped_by_key(rows, groups, seed, 5, 0)
        assert not (
            {_collapsed(r.prompt) for r in train} & {_collapsed(r.prompt) for r in held}
        ), seed


def _conflicting_records() -> list[dict]:
    records = [{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)]
    records += [
        {"prompt": "q0 ", "target": "b0"},
        {"prompt": "q1", "target": "b1"},
        {"prompt": "q1", "target": "b1"},
    ]
    return records


def test_one_prompt_with_two_answers_passes_with_a_limitation_and_keeps_the_rows(
    write_jsonl, request_for
):
    """Owner, 2026-12-17: label noise a real dataset carries (dair-ai/emotion has 51 such
    prompts) is a limitation, not a failure. The rows are kept, each prompt's on one side."""
    result = prepare(request_for(write_jsonl(_conflicting_records())))

    assert result.outcome is Outcome.PASSED
    check = next(c for c in result.checks.checks if c.name == "one answer per prompt")
    assert check.outcome is Outcome.PASSED
    assert "2 of them with different answers" in check.detail and "lines 1, 31" in check.detail
    assert result.train is not None and result.heldout is not None
    assert result.train.n + result.heldout.n == 33
    train, held = _split_prompts(result)
    assert not set(train) & set(held)
    note = next(t for t in result.limitations if "given two or more different answers" in t)
    assert note.startswith("2 prompt(s)")
    assert "caps every model's score on it" in note
    held_lines = {r["source_line"] for r in split_records(result.heldout)}
    conflicting = {1, 31, 2, 32, 33}
    affected = len(held_lines & conflicting)
    if affected:
        assert f"as {affected} of its {result.heldout.n} rows" in note
    else:
        assert note.endswith("None of them is in the held-out split")


def test_the_report_lists_each_conflicting_prompt_by_line_with_its_answers(
    write_jsonl, request_for
):
    result = prepare(request_for(write_jsonl(_conflicting_records())))

    report = json.loads(result.report_path.read_text(encoding="utf-8"))["duplicates"]
    assert report["contradicting_groups"] == 2
    assert report["conflicts"] == [
        {"lines": [1, 31], "answers": [{"answer": "a0", "rows": 1}, {"answer": "b0", "rows": 1}]},
        {
            "lines": [2, 32, 33],
            "answers": [{"answer": "b1", "rows": 2}, {"answer": "a1", "rows": 1}],
        },
    ]


def test_a_held_out_conflict_is_counted_in_held_out_rows(write_jsonl, request_for):
    from litetune.prepare import DuplicateProfile, Row, _conflicting_answers_note

    profile = DuplicateProfile(3, 2, ((1, 31), (2, 32, 33)), ((("a", 1), ("b", 1)),) * 2)
    held = [Row(n, f"p{n}", "c", None) for n in (2, 32, 33, 7)]
    note = _conflicting_answers_note(profile, held)
    assert note.endswith("1 of them are in the held-out split, as 3 of its 4 rows")
    assert "None of them" in _conflicting_answers_note(profile, [Row(7, "p", "c", None)])
    assert not _conflicting_answers_note(profile, None).endswith("split")


def test_the_summary_counts_the_conflicting_prompts(write_jsonl, request_for):
    from litetune.cli import summarise_prepare

    result = prepare(request_for(write_jsonl(_conflicting_records())))

    assert (
        "  prompts given different answers: 2 (kept; listed in the report under "
        "duplicates.conflicts)" in summarise_prepare(result)
    )


def test_a_split_with_conflicting_answers_is_the_same_twice(write_jsonl, request_for, tmp_path):
    data = write_jsonl(_conflicting_records() * 2)

    first = prepare(request_for(data, output_dir=tmp_path / "one"))
    second = prepare(request_for(data, output_dir=tmp_path / "two"))

    assert first.outcome is Outcome.PASSED
    assert first.heldout.content_sha256 == second.heldout.content_sha256
    assert first.train.content_sha256 == second.train.content_sha256
    assert first.duplicates.as_dict() == second.duplicates.as_dict()
    assert first.limitations == second.limitations


def test_contradicting_decision_labels_pass_with_the_limitation(
    write_jsonl, request_for, questions
):
    records = decision_rows(n_per_option=10)
    records.append({"prompt": "text 0 about joy", "label": "anger"})

    result = prepare(request_for(write_jsonl(records), questions=questions()))

    assert result.outcome is Outcome.PASSED
    assert result.train is not None
    assert result.duplicates.as_dict()["conflicts"][0]["answers"] == [
        {"answer": "anger", "rows": 1},
        {"answer": "joy", "rows": 1},
    ]
    assert any("given two or more different answers" in t for t in result.limitations)


def test_a_file_with_duplicates_splits_the_same_way_twice(write_jsonl, request_for, tmp_path):
    records = [{"prompt": f"q{i % 25}", "target": f"a{i % 25}"} for i in range(60)]
    data = write_jsonl(records)

    first = prepare(request_for(data, output_dir=tmp_path / "one"))
    second = prepare(request_for(data, output_dir=tmp_path / "two"))

    assert first.heldout.content_sha256 == second.heldout.content_sha256
    assert first.train.content_sha256 == second.train.content_sha256


@pytest.mark.parametrize(
    "target, completion",
    [("yes", "no"), ("SCORED", "TRAINED")],
)
def test_a_completion_that_is_not_its_string_target_is_refused(
    write_jsonl, request_for, target, completion
):
    """Finding 7: tune trains the completion and verify scores the target."""
    records = [{"prompt": f"q{i}", "target": target, "completion": completion} for i in range(20)]

    with pytest.raises(PrepareError, match=r":1: .*'completion'.*'target'"):
        prepare(request_for(write_jsonl(records)))


def test_a_completion_equal_to_its_target_once_whitespace_is_collapsed_passes(
    write_jsonl, request_for
):
    records = [
        {"prompt": f"q{i}", "target": f"answer {i}", "completion": f" answer  {i}\n"}
        for i in range(20)
    ]

    result = prepare(request_for(write_jsonl(records)))

    assert result.train is not None


def test_a_completion_that_does_not_name_its_call_is_refused(write_jsonl, request_for):
    records = [
        {
            "prompt": f"set alarm {i}",
            "completion": "sure, done",
            "target": {"name": "set_alarm", "args": {"hour": str(i)}},
        }
        for i in range(20)
    ]

    with pytest.raises(PrepareError, match=r":1: .*'set_alarm'"):
        prepare(request_for(write_jsonl(records)))


def test_a_completion_calling_another_tool_is_refused_for_a_known_format(write_jsonl, request_for):
    records = [
        {
            "prompt": f"set an alarm for {i}",
            "target": {"name": "set_alarm", "args": {"hour": str(i)}},
            "completion": "<start_function_call>call:other{}<end_function_call>",
        }
        for i in range(20)
    ]

    with pytest.raises(PrepareError, match=r":1: .*does not train its target's call"):
        prepare(request_for(write_jsonl(records), base_model=FUNCTIONGEMMA))


def test_the_declarations_check_reads_a_completion_only_rows_calls(
    tmp_path, write_jsonl, request_for
):
    """Finding 7: tune trains the completion, so that is what is checked."""
    records = [
        {
            "prompt": f"delete everything {i}",
            "completion": "<start_function_call>call:delete_all{}<end_function_call>",
        }
        for i in range(20)
    ]

    with pytest.raises(PrepareError, match=r":1: .*'delete_all'.*does not declare"):
        prepare(
            request_for(write_jsonl(records), declarations=_declarations(tmp_path, "set_alarm"))
        )


@pytest.mark.parametrize("target", ["", "   ", "\n"])
def test_an_empty_string_target_is_refused_even_with_a_completion(write_jsonl, request_for, target):
    records = [{"prompt": f"q{i}", "target": target, "completion": "yes"} for i in range(20)]

    with pytest.raises(PrepareError, match=r":1: .*empty"):
        prepare(request_for(write_jsonl(records)))


def test_an_empty_completion_beside_a_target_says_what_it_is(write_jsonl, request_for):
    records = [{"prompt": f"q{i}", "target": "yes", "completion": ""} for i in range(20)]

    with pytest.raises(PrepareError) as exc:
        prepare(request_for(write_jsonl(records)))
    assert "needs a 'completion' string or a 'target'" not in str(exc.value)
    assert ":1: " in str(exc.value) and "'completion' is empty" in str(exc.value)


@pytest.mark.parametrize("prompt", [None, 123, ["a", "b"], {"a": 1}, "", "   "])
def test_a_prompt_that_is_not_text_is_refused_with_its_line(write_jsonl, request_for, prompt):
    """Finding 12: str() turned these into "None", "123" and "['a', 'b']"."""
    records = [{"prompt": f"q{i}", "target": f"a{i}"} for i in range(20)]
    records[3]["prompt"] = prompt

    with pytest.raises(PrepareError, match=r"data\.jsonl:4: .*prompt"):
        prepare(request_for(write_jsonl(records)))


@pytest.mark.parametrize("name", [None, 5, ["f"], True])
def test_a_call_name_that_is_not_a_string_is_refused_with_its_line(write_jsonl, request_for, name):
    records = rows(20)
    records[2]["target"]["name"] = name

    with pytest.raises(PrepareError, match=r"data\.jsonl:3: .*'name' must be a string"):
        prepare(request_for(write_jsonl(records)))


def test_a_repeated_key_is_refused_in_any_row(tmp_path, request_for):
    """Finding 13: the last 'target' silently won."""
    data = tmp_path / "data.jsonl"
    lines = [json.dumps({"prompt": f"q{i}", "target": f"a{i}"}) for i in range(20)]
    lines[4] = '{"prompt": "q4", "target": "A", "target": "B"}'
    data.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(PrepareError, match=r"data\.jsonl:5: the key 'target' is given twice"):
        prepare(request_for(data))


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_a_line_separator_inside_a_string_is_text(tmp_path, request_for, separator):
    """Finding 24: JSONL lines end at \\n alone; splitlines() split inside strings."""
    data = tmp_path / "data.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": f"line{i}{separator}next", "target": f"a{i}"}, ensure_ascii=False)
            + "\n"
            for i in range(20)
        ),
        encoding="utf-8",
    )

    result = prepare(request_for(data))

    train, held = _split_prompts(result)
    assert all(separator in prompt for prompt in train + held)


def test_load_split_reads_a_line_separator_inside_a_string(tmp_path):
    from litetune.evaluate import load_split

    data = tmp_path / "heldout.jsonl"
    data.write_text(
        json.dumps({"prompt": "a\u2028b\u0085c", "target": "x"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    split = load_split(data)

    assert split.examples[0].prompt == "a\u2028b\u0085c"


def test_a_bare_carriage_return_file_is_refused_with_a_hint(tmp_path, request_for):
    data = tmp_path / "data.jsonl"
    data.write_text(
        "\r".join(json.dumps({"prompt": f"q{i}", "target": "a"}) for i in range(3)) + "\r",
        encoding="utf-8",
    )

    with pytest.raises(PrepareError, match=r"carriage return"):
        prepare(request_for(data))


@pytest.mark.parametrize("where", ["prompt", "other"])
def test_a_lone_surrogate_is_refused_at_read_time_and_writes_no_split(tmp_path, request_for, where):
    """Finding 35."""
    data = tmp_path / "data.jsonl"
    lines = [json.dumps({"prompt": f"q{i}", "target": f"a{i}"}) for i in range(20)]
    lines[6] = (
        '{"prompt": "q6\\ud800", "target": "a6"}'
        if where == "prompt"
        else '{"prompt": "q6", "target": "a6", "x": "\\udc00"}'
    )
    data.write_text("\n".join(lines) + "\n", encoding="utf-8")
    request = request_for(data)

    with pytest.raises(PrepareError, match=r"data\.jsonl:7: .*surrogate"):
        prepare(request)
    assert not (request.output_dir / "train.jsonl").exists()


def test_a_surrogate_pair_is_one_character_and_passes(tmp_path, request_for):
    data = tmp_path / "data.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": f"q{i} \U0001f600", "target": f"a{i}"}) + "\n" for i in range(20)
        ),
        encoding="utf-8",
    )

    assert prepare(request_for(data)).train is not None


def test_a_split_of_rendered_and_bare_prompts_is_refused_with_tunes_words(write_jsonl, request_for):
    """Finding 21: prepare passed it, and tune refused it on the GPU host."""
    records = [{"prompt": f"q{i}", "target": f"a{i}"} for i in range(20)]
    for i in range(0, 20, 2):
        records[i]["prompt"] = f"<start_of_turn>user\nq{i}<end_of_turn>\n<start_of_turn>model\n"

    with pytest.raises(PrepareError, match="mixes rendered prompts and bare text"):
        prepare(request_for(write_jsonl(records)))


def test_tunes_call_check_runs_in_prepare_for_a_named_model(write_jsonl, request_for):
    """Finding 22: a completion-only call row, which tune refuses before training."""
    records = [
        {
            "prompt": f"delete everything {i}",
            "completion": "<start_function_call>call:delete_all{}<end_function_call>",
        }
        for i in range(20)
    ]

    with pytest.raises(PrepareError, match=r"the row's target is not a call"):
        prepare(request_for(write_jsonl(records), base_model=FUNCTIONGEMMA))


def test_tunes_tool_channel_check_runs_in_prepare(tmp_path, write_jsonl, request_for):
    """Declarations for a family litetune records no tool channel for."""
    records = [{"prompt": f"q{i}", "completion": f"a{i}", "target": f"a{i}"} for i in range(20)]

    with pytest.raises(PrepareError, match="records no tool channel|cannot tell which model"):
        prepare(
            request_for(
                write_jsonl(records),
                base_model="meta-llama/Llama-3.2-1B",
                declarations=_declarations(tmp_path, "set_alarm"),
            )
        )


def test_all_unscoreable_arguments_are_a_limitation_not_a_failure(write_jsonl, request_for):
    """Finding 29: a heuristic is not a measurement of every model."""
    records = [
        {
            "prompt": f"please file ticket number {i}",
            "target": {"name": "file", "args": {"c": f"k{i * 7}x"}},
        }
        for i in range(30)
    ]

    result = prepare(request_for(write_jsonl(records)))

    check = next(c for c in result.checks.checks if c.name == SCOREABILITY_CHECK)
    assert check.outcome is Outcome.PASSED
    assert result.outcome is not Outcome.FAILED
    assert result.unscoreable
    assert any("file.c" in text for text in result.limitations)
    assert not any("will read 0.00 for every model" in text for text in result.limitations)
    assert "will read 0.00 for every model" not in check.detail


def test_extractive_needs_a_word_boundary():
    """Finding 36: '00' was 'quoted' from a ticket number full of digits."""
    assert not is_extractive("00", "[ticket 291400776] please file this")
    assert not is_extractive("art", "please start the party")
    assert is_extractive("swatch1", "set the background to colour swatch1")
    assert is_extractive("$5", "it costs $5 today")
    assert is_extractive("Blue  Sky", "make it a blue sky.")


def test_one_group_is_named_as_the_reason_the_split_failed(write_jsonl, request_for):
    records = [dict(record, group="g") for record in rows(20)]

    result = prepare(request_for(write_jsonl(records)))

    check = next(c for c in result.checks.checks if c.name == SPLIT_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "only one group" in check.detail


def test_no_functiongemma_note_when_nothing_was_rendered(write_jsonl, request_for):
    records = [
        {
            "prompt": f"make it colour{i}",
            "target": {"name": "set_colour", "args": {"colour": f"colour{i}"}},
            "completion": render_call(ToolCall("set_colour", {"colour": f"colour{i}"})),
        }
        for i in range(20)
    ]

    result = prepare(request_for(write_jsonl(records)))

    assert result.train is not None
    assert ASSUMED_WIRE_FORMAT not in result.limitations


def test_a_heldout_size_of_zero_is_a_refusal_not_a_traceback(tmp_path, capsys):
    from litetune.cli import main

    data = tmp_path / "d.jsonl"
    data.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "target": "a"}) + "\n" for i in range(10)),
        encoding="utf-8",
    )

    code = main(
        ["prepare", "--data", str(data), "--output-dir", str(tmp_path / "out"),
         "--context-length", "64", "--heldout-size", "0"]
    )  # fmt: skip

    assert code == 4
    assert "did not run" in capsys.readouterr().err


def test_a_small_training_side_is_a_limitation(write_jsonl, request_for):
    result = prepare(
        request_for(write_jsonl([{"prompt": f"q{i}", "target": "a"} for i in range(4)]))
    )

    assert result.train is not None and result.train.n < 8
    assert any("training split has" in text for text in result.limitations)


def test_a_rounded_heldout_fraction_is_reported(write_jsonl, request_for):
    data = write_jsonl([{"prompt": f"q{i}", "target": "a"} for i in range(3)])

    result = prepare(request_for(data, heldout_fraction=0.1))

    assert result.heldout.n == 1
    assert any("--heldout-fraction 0.1" in text for text in result.limitations)


def _prepare_args(*extra: str):
    from litetune.cli import build_parser

    return build_parser().parse_args(
        ["prepare", "--data", "d.jsonl", "--output-dir", "out", "--context-length", "64", *extra]
    )


def test_a_tokenizer_of_another_model_than_the_base_is_refused():
    """Finding 33: tune trains with the base's tokenizer."""
    from litetune.cli import _token_counter

    with pytest.raises(PrepareError, match="--tokenizer"):
        _token_counter(
            _prepare_args("--tokenizer", "google/gemma-3-270m-it", "--base-model", FUNCTIONGEMMA)
        )


def test_the_base_models_tokenizer_is_taken_when_none_is_named():
    from litetune.cli import _token_counter

    counter = _token_counter(_prepare_args("--base-model", FUNCTIONGEMMA))

    assert counter is not None and counter.model == FUNCTIONGEMMA


@dataclass
class FakeSequenceCounter(FakeTokenCounter):
    """A counter that also measures the sequence tune trains, as the real one does."""

    template: bool = True
    per_row_overhead: int = 8
    jobs: list[dict] = field(default_factory=list)

    def count_sequences(self, records, runtime_rendered, tools=None, call_probe=None):
        self.jobs.append(
            {"records": list(records), "runtime_rendered": runtime_rendered, "tools": tools}
        )
        if not self.template:
            return {"template": False, "counts": None}
        return {
            "template": True,
            "counts": [
                [
                    len(r["prompt"].split()) + self.per_row_overhead - 1,
                    len(r["completion"].split()) + 1,
                ]
                for r in records
            ],
            "terminator": "chat_template",
            "call_ending_note": None,
        }


def test_lengths_are_the_sequence_tune_trains(write_jsonl, request_for):
    """Finding 20: 512 was reported where tune sees 520."""
    records = [{"prompt": " ".join(["w"] * 500), "target": "a b c d e f g h i j"}]
    records += [{"prompt": f"q{i}", "target": "a"} for i in range(30)]
    counter = FakeSequenceCounter()

    result = prepare(request_for(write_jsonl(records), context_length=512, tokens=counter))

    check = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "line 1 (518 tokens)" in check.detail
    assert counter.jobs[0]["runtime_rendered"] is True
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert "chat template" in report["lengths"]["measures"]


FAKE_TRANSFORMERS_WITH_TEMPLATE = """
class _Tokenizer:
    chat_template = "set"
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=True):
        ids = [7 for _ in text.split()]
        return {"input_ids": ([2] if add_special_tokens else []) + ids}

    def decode(self, ids):
        return " ".join("<eot>" if i == 9 else "w" for i in ids)

    def apply_chat_template(
        self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw
    ):
        text = "<bos> <turn> user " + messages[0]["content"] + " <end> "
        if tools:
            names = " ".join(t["function"]["name"] for t in tools)
            text = "<bos> <tools> " + names + " " + text[6:]
        for message in messages[1:]:
            text += "<turn> model " + message["content"] + " <end> "
        if add_generation_prompt:
            text += "<turn> model "
        return text


class AutoTokenizer:
    @staticmethod
    def from_pretrained(model, **kwargs):
        return _Tokenizer()
"""


def test_the_counter_measures_rows_with_tunes_own_build_examples(tmp_path):
    import os
    import subprocess
    import sys

    from litetune.prepare import HuggingFaceTokenCounter

    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "transformers.py").write_text(FAKE_TRANSFORMERS_WITH_TEMPLATE, encoding="utf-8")

    class LocalEnv:
        name = "local"
        requirements = ()

        def run(self, argv, timeout=None):
            return subprocess.run(
                [sys.executable, *argv[1:]],
                env=dict(os.environ, PYTHONPATH=str(fake)),
                capture_output=True,
                text=True,
                timeout=timeout,
            )

    counter = HuggingFaceTokenCounter(model="m", env=LocalEnv(), auto_provision=False)
    records = [{"prompt": "one two three", "completion": "four five", "target": "four five"}]

    rendered = counter.count_sequences(records, runtime_rendered=True)
    bare = counter.count_sequences(records, runtime_rendered=False)
    tools = counter.count_sequences(
        records, runtime_rendered=True, tools=[{"function": {"name": "f"}}]
    )

    # "<bos> <turn> user one two three <end> <turn> model": 9 words, no added BOS.
    # The completion's two words, then the terminator the template writes after
    # an answer, "<end>": one word.
    assert rendered["template"] is True
    assert rendered["counts"] == [[9, 3]]
    # Verbatim with the tokenizer's BOS, closed by its EOS.
    assert bare["counts"] == [[4, 3]]
    assert tools["counts"] == [[11, 3]]


# -- review round 1 -----------------------------------------------------------


def test_a_target_and_an_unlabelled_repeat_with_the_same_text_are_not_two_answers(
    write_jsonl, request_for
):
    records = [{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)]
    records.append({"prompt": "q0", "completion": "a0"})

    result = prepare(request_for(write_jsonl(records)))

    check = next(c for c in result.checks.checks if c.name == "one answer per prompt")
    assert check.outcome is Outcome.PASSED


def test_an_unreadable_call_block_in_a_completion_is_refused_against_declarations(
    tmp_path, write_jsonl, request_for
):
    records = [
        {
            "prompt": f"q{i}",
            "completion": "<start_function_call>call:evil{x:<escape>1<escape>}junk"
            "<end_function_call>",
        }
        for i in range(20)
    ]

    with pytest.raises(PrepareError, match=r":1: the runtime would give no reply"):
        prepare(request_for(write_jsonl(records), declarations=_declarations(tmp_path, "ok")))


def test_no_chat_template_for_bare_prompts_fails_the_length_check(write_jsonl, request_for):
    """`tune` renders a bare prompt through the template and cannot build these rows."""
    records = [{"prompt": f"q{i}", "target": "a"} for i in range(30)]

    result = prepare(
        request_for(
            write_jsonl(records), context_length=64, tokens=FakeSequenceCounter(template=False)
        )
    )

    check = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "no chat template" in check.detail
    assert result.train is None


def test_a_counter_that_does_not_render_is_a_limitation_with_the_margin(write_jsonl, request_for):
    records = [{"prompt": f"q{i}", "target": "a"} for i in range(30)]

    result = prepare(request_for(write_jsonl(records), context_length=64))

    assert any(
        "does not render the chat template" in t and "margin" in t for t in result.limitations
    )


def test_a_template_that_will_not_end_a_call_fails_the_length_check(write_jsonl, request_for):
    class NoCallEnding(FakeSequenceCounter):
        def count_sequences(self, records, runtime_rendered, tools=None, call_probe=None):
            answer = super().count_sequences(records, runtime_rendered, tools, call_probe)
            return answer | {"call_ending_note": "the chat template could not render a tool call"}

    records = [{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)]

    result = prepare(request_for(write_jsonl(records), tokens=NoCallEnding()))

    check = next(c for c in result.checks.checks if c.name == LENGTH_CHECK)
    assert check.outcome is Outcome.FAILED
    assert "`tune` would refuse these rows" in check.detail


def test_the_mixed_prompt_refusal_gives_advice_prepare_can_take(write_jsonl, request_for):
    records = [{"prompt": f"q{i}", "target": f"a{i}"} for i in range(20)]
    for i in range(0, 20, 2):
        records[i]["prompt"] = f"<start_of_turn>user\nq{i}<end_of_turn>\n<start_of_turn>model\n"

    with pytest.raises(PrepareError) as exc:
        prepare(request_for(write_jsonl(records)))
    assert "or pass --prompt-mode to decide" not in str(exc.value)
    assert "takes no --prompt-mode" in str(exc.value)


def test_the_mixed_prompt_refusal_names_the_first_row_of_each_kind(write_jsonl, request_for):
    records = [{"prompt": f"q{i}", "target": f"a{i}"} for i in range(20)]
    records[3]["prompt"] = "<start_of_turn>user\nq3<end_of_turn>\n<start_of_turn>model\n"
    data = write_jsonl(records)

    with pytest.raises(PrepareError) as exc:
        prepare(request_for(data))
    assert f"the first at {data}:4," in str(exc.value)
    assert f"the first at {data}:1." in str(exc.value)


def test_cjk_values_are_quoted_without_spaces():
    assert is_extractive("北京", "我住在北京市")


def test_an_empty_prompt_beside_a_picture_the_model_does_not_read_is_refused(
    write_jsonl, request_for
):
    # The row asks nothing the model reads; the split is refused for its pictures first.
    records = [{"prompt": f"q{i}", "image": "x.png", "completion": f"a{i}"} for i in range(20)]
    records[2]["prompt"] = ""

    with pytest.raises(PrepareError, match=r"20 row\(s\) carry an 'image'"):
        prepare(request_for(write_jsonl(records), base_model="Qwen/Qwen2.5-0.5B-Instruct"))


def test_a_failed_run_in_its_own_folder_says_the_earlier_split_is_not_its_own(
    write_jsonl, request_for
):
    """Decided: an earlier run's files stay, and prepare.json says they are not this run's."""
    good = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)], "good.jsonl")
    assert prepare(request_for(good)).train is not None
    # One prompt, given 30 times: one group, which no split can divide.
    bad = write_jsonl([{"prompt": "q0", "target": "a0"} for _ in range(30)], "bad.jsonl")

    second = prepare(request_for(bad))

    assert second.train is None
    report = json.loads(second.report_path.read_text(encoding="utf-8"))
    assert report["split_written"] is False
    assert set(report["files_from_an_earlier_run"]) == {"train.jsonl", "heldout.jsonl"}


def test_a_refused_run_in_its_own_folder_writes_its_status(write_jsonl, request_for):
    good = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)], "good.jsonl")
    first = prepare(request_for(good))
    bad = write_jsonl([{"prompt": None, "target": "a"}], "bad.jsonl")

    with pytest.raises(PrepareError):
        prepare(request_for(bad))

    report = json.loads((first.request.output_dir / "prepare.json").read_text(encoding="utf-8"))
    assert report["outcome"] == "refused"
    assert "prompt" in report["reason"]
    assert report["split_written"] is False
    assert "train.jsonl" in report["files_from_an_earlier_run"]
    assert (first.request.output_dir / "train.jsonl").is_file()


def test_the_input_under_a_stage_name_in_the_output_folder_is_refused_and_kept(
    write_jsonl, request_for
):
    """Codex P1: `--data DIR/train.jsonl --output-dir DIR` deleted the input. Here DIR is
    prepare's own, so only the name stops it: preparing a split it wrote, in place."""
    first = prepare(
        request_for(write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)]))
    )
    data = first.train.path
    before = data.read_bytes()

    with pytest.raises(PrepareError, match="would overwrite --data"):
        prepare(request_for(data, output_dir=first.request.output_dir))
    assert data.read_bytes() == before


def test_an_unowned_folder_holding_the_input_is_refused_and_kept(tmp_path, request_for):
    out = tmp_path / "out"
    out.mkdir()
    data = out / "train.jsonl"
    data.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "target": "a"}) + "\n" for i in range(20)),
        encoding="utf-8",
    )
    before = data.read_bytes()

    with pytest.raises(PrepareError, match="train.jsonl"):
        prepare(request_for(data, output_dir=out))
    assert data.read_bytes() == before


def test_an_output_path_that_is_the_data_file_is_refused(tmp_path, write_jsonl, request_for):
    data = write_jsonl([{"prompt": f"q{i}", "target": "a"} for i in range(20)])
    before = data.read_bytes()

    with pytest.raises(PrepareError, match="--output-dir"):
        prepare(request_for(data, output_dir=data))
    assert data.read_bytes() == before


def test_the_input_inside_the_images_folder_prepare_replaces_is_refused(
    tmp_path, write_jsonl, request_for
):
    data = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)])
    out = prepare(request_for(data)).request.output_dir
    inside = out / "images" / "rows.jsonl"
    inside.parent.mkdir()
    inside.write_bytes(data.read_bytes())

    with pytest.raises(PrepareError, match="would overwrite --data"):
        prepare(request_for(inside, output_dir=out))


def test_a_folder_prepare_did_not_write_is_refused_before_reading(tmp_path, request_for):
    out = tmp_path / "out"
    out.mkdir()
    (out / "heldout.jsonl").write_text("mine\n", encoding="utf-8")
    (out / "notes.txt").write_text("mine\n", encoding="utf-8")

    with pytest.raises(PrepareError, match="heldout.jsonl, notes.txt"):
        # The data does not exist: the folder is refused before it is read.
        prepare(request_for(tmp_path / "missing.jsonl", output_dir=out))
    assert (out / "heldout.jsonl").read_text(encoding="utf-8") == "mine\n"


def test_a_stage_file_that_is_a_symlink_is_refused_not_followed(tmp_path, write_jsonl, request_for):
    data = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)])
    first = prepare(request_for(data))
    out = first.request.output_dir
    victim = tmp_path / "victim.txt"
    victim.write_text("keep\n", encoding="utf-8")
    (out / "train.jsonl").unlink()
    (out / "train.jsonl").symlink_to(victim)

    with pytest.raises(PrepareError, match=r"train.jsonl \(a symbolic link\)"):
        prepare(request_for(data))

    assert victim.read_text(encoding="utf-8") == "keep\n"
    assert (out / "train.jsonl").is_symlink()


def test_a_split_file_someone_edited_is_refused_and_kept(write_jsonl, request_for):
    """Codex pass 2: a name proves nothing; the recorded digest does."""
    data = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)])
    out = prepare(request_for(data)).request.output_dir
    (out / "heldout.jsonl").write_text("hand-edited\n", encoding="utf-8")

    with pytest.raises(PrepareError, match=r"heldout.jsonl \(changed since this stage wrote it\)"):
        prepare(request_for(data))
    assert (out / "heldout.jsonl").read_text(encoding="utf-8") == "hand-edited\n"


def test_a_folder_where_a_split_file_should_be_is_refused(write_jsonl, request_for):
    data = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)])
    out = prepare(request_for(data)).request.output_dir
    (out / "calibration.jsonl").mkdir()

    with pytest.raises(PrepareError, match=r"calibration.jsonl \(a folder\)"):
        prepare(request_for(data))


def test_a_move_that_fails_part_way_says_which_files_are_this_runs(
    write_jsonl, request_for, monkeypatch
):
    """Codex pass 2: `split_written: false` was written while train.jsonl was replaced."""
    import os as os_module

    from litetune import owned

    data = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)])
    out = prepare(request_for(data)).request.output_dir
    real = os_module.replace

    def replace(source, target):
        if str(target).endswith("heldout.jsonl"):
            raise OSError(28, "No space left on device")
        return real(source, target)

    monkeypatch.setattr(owned.os, "replace", replace)
    other = write_jsonl([{"prompt": f"x{i}", "target": f"b{i}"} for i in range(30)], "o.jsonl")
    with pytest.raises(PrepareError, match="not moved into place whole"):
        prepare(request_for(other))
    monkeypatch.setattr(owned.os, "replace", real)

    report = json.loads((out / "prepare.json").read_text(encoding="utf-8"))
    assert report["split_written"] == "partly"
    assert report["installed"] == ["train.jsonl"]
    assert report["not_installed"] == ["heldout.jsonl"]
    # The folder is still prepare's: the next run, with nothing failing, goes through.
    assert prepare(request_for(other)).train is not None


def test_a_successful_run_drops_its_own_stale_files(tmp_path, write_jsonl, request_for, questions):
    decision = prepare(
        request_for(write_jsonl(decision_rows(n_per_option=10), "d.jsonl"), questions=questions())
    )
    out = decision.request.output_dir
    assert (out / "calibration.jsonl").is_file()

    text = prepare(
        request_for(write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)]))
    )

    assert text.train is not None
    assert not (out / "calibration.jsonl").exists() and not (out / "decision.json").exists()
    report = json.loads(text.report_path.read_text(encoding="utf-8"))
    assert set(report["removed_from_an_earlier_run"]) == {"calibration.jsonl", "decision.json"}


def test_ordinary_fraction_rounding_is_reported(write_jsonl, request_for):
    """Codex P2: 10 rows at 0.25 hold out 2, and nothing said so."""
    data = write_jsonl([{"prompt": f"q{i}", "target": "a"} for i in range(10)])

    result = prepare(request_for(data, heldout_fraction=0.25))

    assert result.heldout.n == 2
    assert any("--heldout-fraction 0.25 of 10 rows" in t for t in result.limitations)


def test_an_exact_fraction_is_not_reported(write_jsonl, request_for):
    data = write_jsonl([{"prompt": f"q{i}", "target": "a"} for i in range(40)])

    result = prepare(request_for(data))

    assert not any("--heldout-fraction" in t for t in result.limitations)


def test_a_failure_after_the_split_is_in_place_leaves_an_honest_report_and_record(
    tmp_path, write_jsonl, request_for, questions, monkeypatch
):
    """Codex pass 3: a failure after install left a success report, and a manifest that
    refused the next run its own files."""
    from litetune.owned import OwnedFolder, sha256_of

    out = prepare(
        request_for(write_jsonl(decision_rows(n_per_option=10), "d.jsonl"), questions=questions())
    ).request.output_dir
    text = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)])

    real_remove = OwnedFolder.remove_owned

    def broken(self, relatives):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(OwnedFolder, "remove_owned", broken)
    with pytest.raises(OSError, match="Input/output error"):
        prepare(request_for(text))
    monkeypatch.setattr(OwnedFolder, "remove_owned", real_remove)

    report = json.loads((out / "prepare.json").read_text(encoding="utf-8"))
    assert report["outcome"] == "error"
    assert report["split_written"] is True
    assert {"train.jsonl", "heldout.jsonl"} <= set(report["installed"])
    recorded = json.loads((out / ".litetune-prepare-run").read_text(encoding="utf-8"))["files"]
    assert recorded["train.jsonl"] == sha256_of(out / "train.jsonl")
    assert recorded["prepare.json"] == sha256_of(out / "prepare.json")
    # The leftovers the failed step did not remove are still recorded as the earlier run's.
    assert recorded["calibration.jsonl"] == sha256_of(out / "calibration.jsonl")
    assert prepare(request_for(text)).train is not None


def test_a_manifest_naming_a_file_outside_the_folder_is_refused(tmp_path, write_jsonl, request_for):
    """Codex pass 3: the stale-file removal deleted a file a manifest key pointed outside to."""
    from litetune.owned import sha256_of

    data = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)])
    out = prepare(request_for(data)).request.output_dir
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"keep")
    manifest = out / ".litetune-prepare-run"
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    recorded["files"]["../outside.txt"] = sha256_of(outside)
    manifest.write_text(json.dumps(recorded), encoding="utf-8")

    with pytest.raises(PrepareError, match="not a file this stage writes"):
        prepare(request_for(data))
    assert outside.read_bytes() == b"keep"


def test_the_split_is_recorded_before_the_report_is_written(write_jsonl, request_for, monkeypatch):
    """The order `_install_split` keeps: whatever happens to the report, the manifest
    already records the split this run moved into place."""
    from litetune import prepare as prepare_module
    from litetune.owned import sha256_of

    data = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)])
    out = prepare(request_for(data)).request.output_dir
    other = write_jsonl([{"prompt": f"x{i}", "target": f"b{i}"} for i in range(30)], "o.jsonl")

    def no_report(folder, result):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(prepare_module, "_install_report", no_report)
    monkeypatch.setattr(prepare_module, "_refusal_report", lambda request, exc, folder: None)
    with pytest.raises(OSError):
        prepare(request_for(other))

    recorded = json.loads((out / ".litetune-prepare-run").read_text(encoding="utf-8"))["files"]
    assert recorded["train.jsonl"] == sha256_of(out / "train.jsonl")


@pytest.mark.parametrize(
    "first, second",
    [
        ({"completion": "yes"}, {"completion": "no"}),
        ({"target": "yes"}, {"completion": "no"}),
    ],
)
def test_one_prompt_trained_toward_two_completions_is_a_conflict(
    write_jsonl, request_for, first, second
):
    """Codex pass 4: completion-only answers were not compared, and both trained."""
    records = [{"prompt": f"q{i}", "completion": f"a{i}"} for i in range(30)]
    records += [{"prompt": "same", **first}, {"prompt": "same ", **second}]

    result = prepare(request_for(write_jsonl(records)))

    check = next(c for c in result.checks.checks if c.name == "one answer per prompt")
    assert "1 of them with different answers" in check.detail
    assert result.duplicates.as_dict()["conflicts"][0]["lines"] == [31, 32]


def test_one_prompt_trained_toward_one_completion_passes(write_jsonl, request_for):
    records = [{"prompt": f"q{i}", "completion": f"a{i}"} for i in range(30)]
    records += [{"prompt": "same", "target": "yes"}, {"prompt": "same", "completion": " yes "}]

    result = prepare(request_for(write_jsonl(records)))

    check = next(c for c in result.checks.checks if c.name == "one answer per prompt")
    assert check.outcome is Outcome.PASSED


def test_a_record_that_fails_after_the_report_ends_with_a_report_that_says_so(
    write_jsonl, request_for, monkeypatch
):
    """Codex pass 4: the error report could not replace the report this run had installed."""
    from litetune.owned import OwnedFolder

    data = write_jsonl([{"prompt": f"q{i}", "target": f"a{i}"} for i in range(30)])
    out = prepare(request_for(data)).request.output_dir
    real = OwnedFolder.record_files
    failed: list[bool] = []

    def record(self, files):
        if "prepare.json" in self.moved and not failed:
            failed.append(True)
            raise OSError(28, "No space left on device")
        return real(self, files)

    monkeypatch.setattr(OwnedFolder, "record_files", record)
    other = write_jsonl([{"prompt": f"x{i}", "target": f"b{i}"} for i in range(30)], "o.jsonl")
    with pytest.raises(OSError, match="No space left"):
        prepare(request_for(other))
    monkeypatch.setattr(OwnedFolder, "record_files", real)

    report = json.loads((out / "prepare.json").read_text(encoding="utf-8"))
    assert report["outcome"] == "error"
    assert prepare(request_for(other)).train is not None


def test_a_linked_output_root_is_written_under_the_folder_it_points_at(
    write_jsonl, request_for, tmp_path
):
    """Owner, 2026-12-17: --output-dir may be a link; resolved once, links below refused."""
    disk = tmp_path / "other-disk"
    disk.mkdir()
    (tmp_path / "prepared").symlink_to(disk, target_is_directory=True)
    result = prepare(request_for(write_jsonl(rows(30))))
    assert result.outcome is Outcome.PASSED
    assert result.request.output_dir == disk.resolve()
    assert (disk / "train.jsonl").is_file() and (disk / "heldout.jsonl").is_file()


def test_a_link_below_the_output_root_is_still_refused(write_jsonl, request_for, tmp_path):
    out = tmp_path / "prepared"
    out.mkdir()
    elsewhere = tmp_path / "elsewhere.jsonl"
    (out / "train.jsonl").symlink_to(elsewhere)
    with pytest.raises(PrepareError, match="train.jsonl"):
        prepare(request_for(write_jsonl(rows(30))))
    assert not elsewhere.exists()
