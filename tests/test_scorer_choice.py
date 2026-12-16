"""`verify` chooses its scorer from what it is given, unless `--scorer` names one.

The shape of a held-out row already declares the task (`docs/data.md`): an object
target with a `name` is a call, a bare string is the answer, a row with a `schema`
is structured output. A default scorer that ignored this scored every row of a text
task as a failed call on both sides, after the whole run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend

from litetune import verify as verify_module
from litetune.cli import main, summarise
from litetune.evaluate import load_split
from litetune.verify import (
    BY_FLAG,
    BY_SCHEMA,
    BackendPair,
    ScorerChoice,
    choose_scorer,
)

CALL = {"name": "set_alarm", "args": {"hour": "7"}}
SCHEMA = {"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"]}


def text_rows(n: int = 10) -> list[dict[str, Any]]:
    return [{"prompt": f"classify {i}", "target": f"label{i % 3}"} for i in range(n)]


def call_rows(n: int = 10) -> list[dict[str, Any]]:
    return [{"prompt": f"alarm {i}", "target": CALL} for i in range(n)]


def schema_rows(n: int = 10) -> list[dict[str, Any]]:
    return [
        {"prompt": f"extract {i}", "schema": SCHEMA, "target": {"kind": "pet"}} for i in range(n)
    ]


# ---------------------------------------------------------------------------
# choose_scorer: the rule itself
# ---------------------------------------------------------------------------


def _choice(write_split, rows, asked=None):
    return choose_scorer(asked, load_split(write_split(rows)))


def test_string_targets_choose_exact_text(write_split):
    choice = _choice(write_split, text_rows())
    assert choice == ScorerChoice("exact-text", verify_module.BY_STRINGS)


def test_call_targets_choose_tool_call(write_split):
    choice = _choice(write_split, call_rows())
    assert choice == ScorerChoice("tool-call", verify_module.BY_CALLS)


def test_schema_rows_choose_json_schema(write_split):
    assert _choice(write_split, schema_rows()) == ScorerChoice("json-schema", BY_SCHEMA)


def test_unlabelled_rows_choose_nothing(write_split):
    choice = _choice(write_split, [{"prompt": f"p{i}"} for i in range(5)])
    assert isinstance(choice, ScorerChoice)
    assert choice.name is None
    assert "no held-out row carries a target" in choice.chosen_by


def test_unlabelled_rows_beside_strings_still_choose_from_the_strings(write_split):
    rows = [*text_rows(4), {"prompt": "unlabelled"}]
    assert _choice(write_split, rows) == ScorerChoice("exact-text", verify_module.BY_STRINGS)


@pytest.mark.parametrize("asked", [None, "tool-call", "exact-text"])
def test_a_split_that_mixes_calls_and_strings_is_refused(write_split, asked):
    refusal = _choice(write_split, [*call_rows(3), *text_rows(2)], asked)
    assert isinstance(refusal, str)
    assert "3 are calls" in refusal
    assert "2 are strings" in refusal


def test_the_flag_that_agrees_with_the_rows_is_recorded_as_the_flag(write_split):
    assert _choice(write_split, call_rows(), "tool-call") == ScorerChoice("tool-call", BY_FLAG)
    assert _choice(write_split, text_rows(), "exact-text") == ScorerChoice("exact-text", BY_FLAG)


def test_tool_call_on_string_targets_is_refused_naming_the_scorer_they_imply(write_split):
    refusal = _choice(write_split, text_rows(), "tool-call")
    assert isinstance(refusal, str)
    assert "--scorer tool-call" in refusal
    assert "strings" in refusal
    assert "exact-text" in refusal


def test_exact_text_on_call_targets_is_refused_naming_the_scorer_they_imply(write_split):
    refusal = _choice(write_split, call_rows(), "exact-text")
    assert isinstance(refusal, str)
    assert "--scorer exact-text" in refusal
    assert "calls" in refusal
    assert "tool-call" in refusal


@pytest.mark.parametrize("asked", ["tool-call", "exact-text"])
def test_a_flag_on_unlabelled_rows_is_kept(write_split, asked):
    choice = _choice(write_split, [{"prompt": "p"}], asked)
    assert choice == ScorerChoice(asked, BY_FLAG)


# ---------------------------------------------------------------------------
# through `litetune verify`
# ---------------------------------------------------------------------------


@pytest.fixture
def backends(monkeypatch):
    def install(candidate, reference):
        def build(request, declarations=None):
            return BackendPair(candidate=candidate, reference=reference)

        monkeypatch.setattr(verify_module, "build_backends", build)

    return install


def _verify(tmp_path, capsys, data: Path, *extra: str) -> tuple[int, dict[str, Any]]:
    code = main(
        [
            "verify",
            "--model",
            str(tmp_path / "model.litertlm"),
            "--reference",
            "org/reference",
            "--data",
            str(data),
            "--json",
            *extra,
        ]
    )
    return code, json.loads(capsys.readouterr().out)


def _labels(rows):
    return [r["target"] for r in rows]


def test_verify_scores_string_targets_as_exact_text_without_a_flag(
    tmp_path, capsys, write_split, backends
):
    rows = text_rows()
    backends(FakeBackend(texts=_labels(rows)), FakeBackend(texts=_labels(rows)))

    _, manifest = _verify(tmp_path, capsys, write_split(rows))

    assert manifest["scorer"]["name"] == "exact-text"
    assert manifest["scorer"]["chosen_by"] == verify_module.BY_STRINGS
    assert manifest["quality"]["candidate"]["exact_match"]["value"] == 1.0


def test_verify_scores_call_targets_as_tool_calls_without_a_flag(
    tmp_path, capsys, write_split, backends
):
    rows = call_rows()
    text = "<start_function_call>call:set_alarm{hour:<escape>7<escape>}<end_function_call>"
    backends(FakeBackend(texts=[text]), FakeBackend(texts=[text]))

    _, manifest = _verify(tmp_path, capsys, write_split(rows))

    assert manifest["scorer"]["name"] == "tool-call"
    assert manifest["scorer"]["chosen_by"] == verify_module.BY_CALLS


def test_verify_records_a_flag_that_agrees_with_the_rows(tmp_path, capsys, write_split, backends):
    rows = text_rows()
    backends(FakeBackend(texts=_labels(rows)), FakeBackend(texts=_labels(rows)))

    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--scorer", "exact-text")

    assert manifest["scorer"] == {
        "name": "exact-text",
        "means": verify_module.SCORERS["exact-text"].describes,
        "chosen_by": BY_FLAG,
    }


@pytest.mark.parametrize(
    ("rows", "flag"),
    [
        (text_rows(), "tool-call"),
        (call_rows(), "exact-text"),
        ([*call_rows(3), *text_rows(3)], None),
        (schema_rows(), "tool-call"),
    ],
    ids=["tool-call-on-strings", "exact-text-on-calls", "mixed", "tool-call-on-schema-rows"],
)
def test_verify_refuses_a_scorer_the_rows_contradict_before_generating(
    tmp_path, capsys, write_split, backends, rows, flag
):
    candidate, reference = FakeBackend(texts=["x"]), FakeBackend(texts=["x"])
    backends(candidate, reference)

    extra = ("--scorer", flag) if flag else ()
    code, manifest = _verify(tmp_path, capsys, write_split(rows), *extra)

    assert manifest["status"] == "failed_harness"
    assert code != 0
    assert candidate.prompts_seen == []
    assert reference.prompts_seen == []


def test_verify_on_unlabelled_rows_chooses_no_scorer(tmp_path, capsys, write_split, backends):
    rows = [{"prompt": f"p{i}"} for i in range(10)]
    backends(FakeBackend(texts=["a"]), FakeBackend(texts=["a"]))

    _, manifest = _verify(tmp_path, capsys, write_split(rows))

    assert manifest["status"] == "unmeasured"
    assert manifest["scorer"]["name"] is None
    assert "no held-out row carries a target" in manifest["scorer"]["chosen_by"]


def test_a_manifest_that_stops_before_the_rows_says_no_scorer_was_chosen(tmp_path, capsys):
    code, manifest = _verify(tmp_path, capsys, tmp_path / "missing.jsonl")

    assert code != 0
    assert manifest["scorer"]["name"] is None
    assert manifest["scorer"]["chosen_by"] == verify_module.NOT_CHOSEN


def test_a_manifest_that_stops_before_the_rows_names_the_flag_it_was_given(tmp_path, capsys):
    code, manifest = _verify(tmp_path, capsys, tmp_path / "missing.jsonl", "--scorer", "exact-text")

    assert code != 0
    assert manifest["scorer"] == {
        "name": "exact-text",
        "means": verify_module.SCORERS["exact-text"].describes,
        "chosen_by": BY_FLAG,
    }


def test_the_vla_summary_says_how_the_scorer_was_chosen():
    manifest = {
        "status": "unmeasured",
        "scorer": {"name": "action", "means": "m", "chosen_by": verify_module.BY_POLICY},
    }
    lines = summarise(manifest)
    assert f"  scorer: action, chosen from the data: {verify_module.BY_POLICY}" in lines


def test_the_summary_says_how_the_scorer_was_chosen():
    manifest = {
        "status": "passed",
        "scorer": {"name": "exact-text", "chosen_by": verify_module.BY_STRINGS},
    }
    lines = summarise(manifest)
    assert f"  scorer: exact-text, chosen from the data: {verify_module.BY_STRINGS}" in lines


def test_the_summary_names_a_scorer_the_flag_chose():
    manifest = {"status": "passed", "scorer": {"name": "tool-call", "chosen_by": BY_FLAG}}
    assert "  scorer: tool-call, chosen by --scorer" in summarise(manifest)


def test_scorer_has_no_default_on_the_command_line():
    from litetune.cli import build_parser

    args = build_parser().parse_args(
        ["verify", "--model", "m", "--reference", "r", "--data", "d.jsonl"]
    )
    assert args.scorer is None
    assert (
        verify_module.VerifyRequest(model=Path("m"), reference="r", data=Path("d")).scorer is None
    )


@pytest.mark.parametrize(
    "scorer",
    [
        {"name": "tool-call", "means": "m"},  # written before verify said how it chose
        {"name": None, "chosen_by": verify_module.NO_TARGETS},
    ],
    ids=["older-manifest", "no-scorer"],
)
def test_the_summary_says_nothing_of_a_choice_it_cannot_name(scorer):
    lines = summarise({"status": "passed", "scorer": scorer})
    assert not any(line.startswith("  scorer:") for line in lines)
