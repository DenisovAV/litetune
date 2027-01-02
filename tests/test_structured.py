"""Structured output: rows that give a JSON Schema and a JSON target.

The task is named by the rows (`schema`), scored by `json-schema`, measured a
second time with the reply constrained to the schema, and shipped with the
schema in the bundle's contract. Each stage is driven here the way a user
drives it, with only the model faked.
"""

from __future__ import annotations

import functools
import hashlib
import json
import random
import re
import sys
import types
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend
from test_lora_bundle import (
    ProvisionedHostEnv,
    bundle,
    bundle_argv,
    generative,
    measured,
    write_manifest,
)

from litetune import lora, lora_export, structured, tune
from litetune import verify as verify_module
from litetune.cli import main
from litetune.evaluate import DataError, Generation, LiteRtLmBackend, _litertlm_script, load_split
from litetune.metrics import ToolCall, read_row_target, score_structured
from litetune.prepare import (
    NO_SCOREABILITY_FOR_SCHEMA,
    SCOREABILITY_CHECK,
    PrepareError,
    PrepareRequest,
    prepare,
    read_rows,
)
from litetune.prompt_mode import PromptMode
from litetune.structured import SchemaError, StructuredTarget, render
from litetune.verify import BackendPair, constrained_token_cap

# An extracted record with a field called `name`: the shape `read_target` reads
# as a tool call, and the reason a row has to say it is structured output.
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer", "minimum": 0},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "kind": {"type": "string", "enum": ["person", "pet"]},
    },
    "required": ["name", "kind"],
    "additionalProperties": False,
}


def row(i: int, schema: dict[str, Any] = SCHEMA, **extra: Any) -> dict[str, Any]:
    target = {"kind": "person", "name": f"N{i}", "age": i}
    return {"prompt": f"who is N{i}, aged {i}?", "schema": schema, "target": target, **extra}


def write_rows(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# the schema subset
# ---------------------------------------------------------------------------


def test_the_supported_subset_is_accepted():
    structured.check_schema(SCHEMA)
    structured.check_schema({"type": ["string", "null"], "maxLength": 3, "title": "t"})
    structured.check_schema({"const": 3, "description": "d", "$schema": "x"})


@pytest.mark.parametrize(
    "schema, said",
    [
        ({"$ref": "#/x"}, "'$ref'"),
        ({"anyOf": [{"type": "string"}]}, "'anyOf'"),
        ({"type": "string", "pattern": "a+"}, "'pattern'"),
        ({"type": "string", "format": "date"}, "'format'"),
        ({"type": "object", "additionalProperties": True}, "takes only false"),
        ({"type": "object", "additionalProperties": {"type": "string"}}, "takes only false"),
        ({"type": "float"}, "a type is one of"),
        ({"type": ["string", "string"]}, "distinct"),
        ({"type": "object", "required": ["x"], "additionalProperties": False}, "no value"),
        ({"type": "array", "minItems": 3, "maxItems": 2}, "minItems"),
        ({"type": "array", "minItems": -1}, "non-negative"),
        ({"type": "integer", "minimum": True}, "must be a number"),
        ({"enum": []}, "non-empty"),
        ({"properties": {"a": {"oneOf": []}}}, "$.properties.a"),
        ("string", "must be an object"),
    ],
)
def test_a_schema_outside_the_subset_is_refused_by_name(schema, said):
    with pytest.raises(SchemaError) as caught:
        structured.check_schema(schema)
    assert said in str(caught.value)


def test_required_outside_properties_is_allowed_when_other_keys_are():
    structured.check_schema({"type": "object", "required": ["x"]})


# ---------------------------------------------------------------------------
# values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        ({"name": "a", "kind": "pet"}, []),
        ({"name": "a", "kind": "pet", "age": 2.0}, []),
        ({"name": "a"}, ["$: missing required property 'kind'"]),
        ({"name": "a", "kind": "cat"}, ['$.kind: "cat" is not one of the enum\'s values']),
        ({"name": "a", "kind": "pet", "x": 1}, ["$: property 'x' is not declared"]),
        ({"name": "a", "kind": "pet", "age": -1}, ["$.age: -1 is below the minimum 0"]),
        ({"name": "a", "kind": "pet", "age": 1.5}, ["$.age: expected integer, got number"]),
        ({"name": "a", "kind": "pet", "age": True}, ["$.age: expected integer, got boolean"]),
        ({"name": 3, "kind": "pet"}, ["$.name: expected string, got integer"]),
        (
            {"name": "a", "kind": "pet", "tags": ["x", 1, "y", "z"]},
            ["$.tags: 4 items, more than 3", "$.tags[1]: expected string, got integer"],
        ),
        ([], ["$: expected object, got array"]),
    ],
)
def test_validate_names_every_way_a_value_breaks_the_schema(value, expected):
    assert structured.validate(value, SCHEMA) == expected


def test_lengths_counts_and_consts_are_checked():
    assert structured.validate("abcd", {"type": "string", "maxLength": 3}) == [
        "$: longer than 3 characters"
    ]
    assert structured.validate("", {"minLength": 1}) == ["$: shorter than 1 characters"]
    assert structured.validate([], {"minItems": 1}) == ["$: 0 items, fewer than 1"]
    assert structured.validate(4, {"maximum": 3}) == ["$: 4 is above the maximum 3"]
    assert structured.validate(1, {"const": 1.0}) == []
    assert structured.validate(2, {"const": 1}) == ["$: expected 1"]
    assert structured.validate(None, {"type": ["string", "null"]}) == []


def test_canonical_forgives_key_order_and_integral_floats_and_nothing_else():
    assert structured.same_json(
        {"a": 1, "b": [1.0, {"y": 2, "x": 3}]}, {"b": [1, {"x": 3, "y": 2}], "a": 1.0}
    )
    assert not structured.same_json({"a": "x "}, {"a": "x"})
    assert not structured.same_json({"a": True}, {"a": 1})
    assert not structured.same_json([1, 2], [2, 1])


def test_the_answer_is_rendered_in_the_schema_s_property_order():
    value = {"extra": 1, "kind": "pet", "name": "Rex", "tags": ["a"]}
    assert structured.render(value, SCHEMA) == (
        '{"name":"Rex","tags":["a"],"kind":"pet","extra":1}'
    )
    nested = {
        "type": "object",
        "properties": {"items": {"type": "array", "items": {"properties": {"b": {}, "a": {}}}}},
    }
    assert structured.render({"items": [{"a": 1, "b": "é"}]}, nested) == (
        '{"items":[{"b":"é","a":1}]}'
    )


def test_the_digest_keeps_property_order():
    reordered = {**SCHEMA, "properties": dict(reversed(list(SCHEMA["properties"].items())))}
    assert structured.schema_digest(SCHEMA) != structured.schema_digest(reordered)
    assert structured.schema_digest(SCHEMA) == structured.schema_digest(
        json.loads(json.dumps(SCHEMA))
    )
    assert structured.schema_digest(SCHEMA).startswith("sha256:")


@pytest.mark.parametrize(
    "text, ok",
    [
        ('{"a": 1}', True),
        ('  {"a": 1}\n', True),
        ("[1, 2]", True),
        ('{"a": 1, "a": 2}', False),
        ('{"a": NaN}', False),
        ("Infinity", False),
        ('{"a": 1} and more', False),
        ('```json\n{"a": 1}\n```', False),
        ("", False),
    ],
)
def test_parse_json_takes_exactly_one_json_value(text, ok):
    assert structured.parse_json(text)[0] is ok


# ---------------------------------------------------------------------------
# reading rows
# ---------------------------------------------------------------------------


def test_a_schema_row_s_object_with_a_name_is_not_a_tool_call():
    target = read_row_target(row(1))
    assert isinstance(target, StructuredTarget)
    assert target.value == {"kind": "person", "name": "N1", "age": 1}
    assert target.schema_sha256 == structured.schema_digest(SCHEMA)
    # Without a schema the same object is a call, as it always was.
    assert isinstance(read_row_target({"prompt": "p", "target": {"name": "x"}}), ToolCall)
    assert read_row_target({"prompt": "p", "schema": SCHEMA}) is None


def test_a_target_the_schema_rejects_is_refused():
    bad = row(1)
    bad["target"]["kind"] = "robot"
    with pytest.raises(ValueError, match="does not conform to the row's schema: \\$.kind"):
        read_row_target(bad)


def test_one_schema_per_split():
    a = read_row_target(row(1))
    other = read_row_target(row(2, schema={**SCHEMA, "title": "other"}))
    assert structured.one_schema([a, None, a]) is a
    assert structured.one_schema([None, "x"]) is None
    with pytest.raises(SchemaError, match="more than one schema"):
        structured.one_schema([a, other])
    with pytest.raises(SchemaError, match="1 row\\(s\\) give no 'schema'"):
        structured.one_schema([a, "x"])


# ---------------------------------------------------------------------------
# the scorer
# ---------------------------------------------------------------------------


def test_the_scorer_reads_what_an_application_reads():
    target = read_row_target(row(3))
    outputs = [
        '{"age": 3.0, "name": "N3", "kind": "person"}<end_of_turn>',  # right, reordered
        '```json\n{"name": "N3", "age": 3, "kind": "person"}\n```',  # fenced: not JSON
        '{"name": "N3", "age": 4, "kind": "person"}',  # conforms, one field wrong
        '{"name": "N3", "age": 3, "kind": "person", "x": 1}',  # every field, and one more
    ]
    metrics = score_structured([target] * 4, outputs)

    assert metrics.correct == (True, False, False, False)
    assert metrics.conforms == (True, False, True, False)
    assert metrics.parse_rate.value == 0.75
    assert metrics.exact_match.value == 0.25
    assert metrics.schema_valid is not None and metrics.schema_valid.value == 0.5
    # 3 fields per target: 3 + 0 + 2 + 3 of 12.
    assert metrics.field_accuracy is not None
    assert (metrics.field_accuracy.value, metrics.field_accuracy.n) == (8 / 12, 12)
    record = metrics.as_dict()
    assert record["schema_valid"]["value"] == 0.5
    assert "every field of every target" in record["field_accuracy_denominator"]
    assert record["name_accuracy"]["available"] is False


def test_a_target_that_is_not_an_object_is_one_field():
    schema = {"type": "array", "items": {"type": "integer"}}
    target = read_row_target({"prompt": "p", "schema": schema, "target": [1, 2]})
    metrics = score_structured([target, target], ["[1, 2]", "[2, 1]"])
    assert metrics.correct == (True, False)
    assert metrics.field_accuracy is not None
    assert (metrics.field_accuracy.value, metrics.field_accuracy.n) == (0.5, 2)


def test_the_scorer_refuses_targets_without_a_schema():
    with pytest.raises(ValueError, match="reads rows that give a 'schema'"):
        score_structured(["text"], ["text"])


def test_other_scorers_keep_their_manifest_shape():
    from litetune.metrics import score_exact_text

    assert "schema_valid" not in score_exact_text(["a"], ["a"]).as_dict()


# ---------------------------------------------------------------------------
# prepare and tune
# ---------------------------------------------------------------------------


def test_a_schema_split_that_passes_every_check_ends_passed(tmp_path):
    """With lengths counted, a schema split's outcome is that of the checks that apply."""
    from test_prepare import FakeTokenCounter

    data = write_rows(tmp_path / "raw.jsonl", [row(i) for i in range(40)])
    result = prepare(
        PrepareRequest(
            data=data, output_dir=tmp_path / "out", context_length=512, tokens=FakeTokenCounter()
        )
    )

    record = result.as_dict()
    assert record["outcome"] == "passed"
    assert {"name": SCOREABILITY_CHECK, "reason": NO_SCOREABILITY_FOR_SCHEMA} in record["checks"][
        "skipped"
    ]


def test_prepare_renders_the_target_and_carries_the_schema_into_the_split(tmp_path):
    data = write_rows(tmp_path / "raw.jsonl", [row(i) for i in range(40)])
    result = prepare(PrepareRequest(data=data, output_dir=tmp_path / "out", context_length=512))
    # No tokenizer was given, so the lengths are unchecked; the split is written.
    assert (tmp_path / "out" / "train.jsonl").exists()

    record = result.as_dict()
    assert record["structured_output"] == {
        "schema_sha256": structured.schema_digest(SCHEMA),
        "spelling": "compact",
        "scorer": "json-schema",
    }
    # The argument profile does not apply to a schema row: skipped, not unchecked.
    assert not any(c["name"] == SCOREABILITY_CHECK for c in record["checks"]["checks"])
    assert {"name": SCOREABILITY_CHECK, "reason": NO_SCOREABILITY_FOR_SCHEMA} in record["checks"][
        "skipped"
    ]

    first = json.loads((tmp_path / "out" / "heldout.jsonl").read_text().splitlines()[0])
    assert first["schema"] == SCHEMA
    assert first["completion"] == structured.render(first["target"], SCHEMA)
    assert list(json.loads(first["completion"])) == ["name", "age", "kind"]

    # `tune` reads the split back through the same reader: the completion
    # prepare wrote is the one spelling a schema row may carry.
    again = read_rows(tmp_path / "out" / "train.jsonl")
    assert all(isinstance(r.target, StructuredTarget) for r in again)
    assert all(r.completion == structured.render(r.target.value, SCHEMA) for r in again)


def test_prepare_says_to_drop_a_spaced_completion_not_to_prepare_again(tmp_path):
    rows = [row(i) for i in range(20)]
    for r in rows:
        r["completion"] = structured.render_spaced(r["target"], r["schema"])
    data = write_rows(tmp_path / "raw.jsonl", rows)
    with pytest.raises(PrepareError, match=":1: the 'completion' is") as refused:
        prepare(PrepareRequest(data=data, output_dir=tmp_path / "out", context_length=512))
    assert "Drop the 'completion'" in str(refused.value)
    assert "Prepare again" not in str(refused.value)
    # The same rows as a split `tune` reads.
    with pytest.raises(PrepareError, match="Prepare again from the raw rows"):
        read_rows(data)


def test_a_completion_that_is_not_the_target_s_spelling_is_refused(tmp_path):
    given = row(1, completion='{"age":1,"name":"N1","kind":"person"}')
    data = write_rows(tmp_path / "raw.jsonl", [given])
    with pytest.raises(PrepareError, match=":1: .*also gives a 'completion'"):
        read_rows(data)


def test_a_schema_row_without_a_target_is_refused(tmp_path):
    data = write_rows(tmp_path / "raw.jsonl", [{"prompt": "p", "schema": SCHEMA}])
    with pytest.raises(PrepareError, match="a 'schema' and no 'target'"):
        read_rows(data)


def test_rows_with_two_schemas_are_refused_by_prepare(tmp_path):
    rows = [row(1), row(2, schema={**SCHEMA, "title": "t"})]
    data = write_rows(tmp_path / "raw.jsonl", rows)
    with pytest.raises(PrepareError, match="more than one schema"):
        read_rows(data)


def test_prepare_refuses_a_tool_list_or_a_label_beside_a_schema(tmp_path):
    data = write_rows(tmp_path / "raw.jsonl", [row(i) for i in range(20)])
    declarations = tmp_path / "d.json"
    declarations.write_text("[]", encoding="utf-8")
    with pytest.raises(PrepareError, match="--declarations was given"):
        prepare(
            PrepareRequest(
                data=data,
                output_dir=tmp_path / "o",
                context_length=512,
                declarations=declarations,
            )
        )
    labelled = write_rows(tmp_path / "l.jsonl", [row(i, label="x") for i in range(20)])
    with pytest.raises(PrepareError, match="read as decisions"):
        prepare(PrepareRequest(data=labelled, output_dir=tmp_path / "o2", context_length=512))


def _is_call_row():
    """`is_call_row` as the training script defines it: the script cannot import litetune."""
    source = re.search(r"\ndef is_call_row\(row\):\n(?:    .*\n|\n)+", tune._TRAIN_SCRIPT)
    assert source is not None
    namespace: dict[str, Any] = {}
    exec(source.group(0), namespace)  # noqa: S102 - the shipped script's own text
    return namespace["is_call_row"]


def test_training_answers_a_schema_row_with_a_name_as_text():
    is_call_row = _is_call_row()
    assert is_call_row({"target": {"name": "x", "args": {}}})
    assert not is_call_row({"schema": SCHEMA, "target": {"name": "N1", "kind": "pet"}})
    assert not is_call_row({"target": "text"})


# ---------------------------------------------------------------------------
# the held-out split
# ---------------------------------------------------------------------------


def test_the_split_id_covers_the_schema(tmp_path, write_split):
    first = load_split(write_split([row(1)], "a.jsonl"))
    titled = load_split(write_split([row(1, schema={**SCHEMA, "title": "t"})], "b.jsonl"))
    assert first.id != titled.id
    assert first.structured_output is not None
    assert first.structured_output.schema == SCHEMA


def test_a_held_out_split_with_two_schemas_is_refused(write_split):
    with pytest.raises(DataError, match="more than one schema"):
        load_split(write_split([row(1), row(2, schema={**SCHEMA, "title": "t"})]))


def test_a_split_without_schemas_keeps_its_id(write_split):
    rows = [{"prompt": "p", "target": "a"}]
    assert load_split(write_split(rows)).structured_output is None


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def _answers(rows: list[dict[str, Any]], wrong: int = 0) -> list[str]:
    out = [json.dumps(r["target"]) for r in rows]
    for i in range(wrong):
        out[i] = '{"name": "x", "kind": "pet"}'
    return out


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


def test_verify_scores_schema_rows_as_json_without_a_flag(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(10)]
    backends(FakeBackend(texts=_answers(rows, wrong=2)), FakeBackend(texts=_answers(rows)))

    _, manifest = _verify(tmp_path, capsys, write_split(rows))

    assert manifest["scorer"]["name"] == "json-schema"
    assert manifest["scorer"]["chosen_by"] == "the held-out rows give a 'schema'"
    assert manifest["structured_output"]["schema"] == SCHEMA
    assert manifest["structured_output"]["schema_sha256"] == structured.schema_digest(SCHEMA)
    candidate = manifest["quality"]["candidate"]
    assert candidate["exact_match"]["value"] == 0.8
    assert candidate["schema_valid"]["value"] == 1.0
    assert manifest["attribution"]["conversion_cost"]["value"] == pytest.approx(0.2)
    # A fake is not LiteRT-LM: there is no conversation to constrain, and the
    # manifest says so instead of leaving the pass out.
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["available"] is False
    assert "through a LiteRT-LM conversation only" in constrained["reason"]


def test_verify_refuses_a_text_scorer_for_schema_rows(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    code, manifest = _verify(tmp_path, capsys, write_split(rows), "--scorer", "exact-text")
    assert manifest["status"] == "failed_harness"
    assert any("drop --scorer" in c["detail"] for c in manifest["checks"])
    assert code != 0


def test_verify_refuses_the_json_scorer_for_rows_without_a_schema(
    tmp_path, capsys, write_split, backends
):
    # Not a value of `--scorer` at all: the rows choose it.
    rows = [{"prompt": "p", "target": "a"}] * 4
    argv = ["verify", "--model", "m", "--reference", "r", "--data", str(write_split(rows))]
    try:
        code = main([*argv, "--scorer", "json-schema"])
    except SystemExit as exc:
        code = exc.code
    assert code != 0
    assert "invalid choice: 'json-schema'" in capsys.readouterr().err
    # Asked of `run_verify` directly, it is refused with the reason.
    from litetune.verify import VerifyRequest, run_verify

    backends(FakeBackend(texts=["a"]), FakeBackend(texts=["a"]))
    result = run_verify(
        VerifyRequest(
            model=tmp_path / "m.litertlm",
            reference="org/r",
            data=write_split(rows),
            scorer="json-schema",
        )
    )
    assert result.manifest["status"] == "failed_harness"
    assert any("no held-out row gives a 'schema'" in c["detail"] for c in result.manifest["checks"])


def test_verify_refuses_declarations_beside_schema_rows(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    declarations = tmp_path / "d.json"
    declarations.write_text("[]", encoding="utf-8")
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--declarations", str(declarations))
    assert manifest["status"] == "failed_harness"
    assert any("never with a tool call" in c["detail"] for c in manifest["checks"])


@dataclass
class _ConstrainableBackend(LiteRtLmBackend):
    """LiteRT-LM as verify sees it: unconstrained answers, and constrained ones when asked."""

    free: tuple[str, ...] = ()
    held: tuple[str, ...] = ()
    seen: list[Any] | None = None

    def generate(self, prompts, events=None):
        if self.seen is not None:
            self.seen.append(self.response_schema)
        texts = self.held if self.response_schema is not None else self.free
        return [Generation(i, p, text=texts[i], returncode=0) for i, p in enumerate(prompts)]

    def describe(self):
        return {"engine": "litert-lm", "backend": "cpu", "runtime_version": "0.20.0"}


def test_verify_measures_the_candidate_again_with_the_reply_constrained(
    tmp_path, capsys, write_split, backends
):
    rows = [row(i) for i in range(10)]
    right = _answers(rows)
    # Unconstrained, three answers come back fenced; constrained, all parse and
    # one value is wrong.
    free = tuple(f"```json\n{t}\n```" if i < 3 else t for i, t in enumerate(right))
    held = tuple(['{"name": "N0", "kind": "pet"}', *right[1:]])
    seen: list[Any] = []
    candidate = _ConstrainableBackend(
        model=tmp_path / "model.litertlm",
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        free=free,
        held=held,
        seen=seen,
    )
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))

    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered")

    assert seen == [None, SCHEMA]
    assert manifest["quality"]["candidate"]["exact_match"]["value"] == 0.7
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["available"] is True
    assert constrained["candidate"]["exact_match"]["value"] == 0.9
    assert constrained["candidate"]["parse_rate"]["value"] == 1.0
    assert constrained["conversion_cost"]["value"] == pytest.approx(0.1)
    assert constrained["constraint_effect"]["value"] == pytest.approx(0.2)
    # Rows 1 and 2: fenced without the constraint, right with it. Row 0 is
    # wrong both ways and carries nothing.
    assert constrained["constraint_effect"]["discordant"] == 2
    assert constrained["engine"]["runtime_version"] == "0.20.0"
    # Gated on a loss against the unconstrained run alone, and here the constraint gains.
    gates = {g["name"]: g for g in manifest["gates"]}
    assert set(gates) == {"conversion_cost", "constraint_effect"}
    assert gates["constraint_effect"]["outcome"] == "passed"
    assert (gates["constraint_effect"]["lost"], gates["constraint_effect"]["gained"]) == (0, 2)


def test_a_resolved_constrained_cost_is_said_loudly(tmp_path, capsys, write_split, backends):
    from litetune.metrics import COST_RESOLVED

    rows = [row(i) for i in range(40)]
    right = _answers(rows)
    # Unconstrained every answer is right; constrained, ten values are wrong.
    held = tuple(
        ['{"name": "N' + str(i) + '", "kind": "pet"}' for i in range(10)] + list(right[10:])
    )
    candidate = _ConstrainableBackend(
        model=tmp_path / "model.litertlm",
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        free=tuple(right),
        held=held,
    )
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered")
    cost = manifest["structured_output"]["constrained"]["conversion_cost"]
    assert cost["resolved"] and cost["value"] == pytest.approx(0.25)
    (loud,) = [t for t in manifest["limitations"] if t.startswith(COST_RESOLVED)]
    assert "constrained to the schema" in loud and "of exact match, constrained" in loud
    assert "10 discordant" in loud


LOSS_CHECK = "no significant loss under the constraint"


def test_constrained_replies_of_nulls_hold_the_schema_and_fail_the_loss_check(
    tmp_path, capsys, write_split, backends
):
    """#233: every constrained reply was all null, which a schema of nullable fields accepts."""
    nullable = {"type": ["string", "null"]}
    schema = {
        "type": "object",
        "properties": {"name": nullable, "city": nullable},
        "required": ["name", "city"],
        "additionalProperties": False,
    }
    rows = [
        {"prompt": f"p{i}", "schema": schema, "target": {"name": f"N{i}", "city": "Lahore"}}
        for i in range(40)
    ]
    right = [structured.render(r["target"], schema) for r in rows]
    candidate = _runtime_candidate(tmp_path, right, ['{"name":null,"city":null}'] * 40)
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))
    code, manifest = _verify(
        tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered"
    )

    constrained = manifest["structured_output"]["constrained"]
    assert constrained["held_all"] is True
    assert constrained["constraint_effect"]["value"] == -1.0
    checks = {c["name"]: c for c in manifest["checks"]}
    assert checks["constrained run held the schema"]["outcome"] == "passed"
    assert checks[LOSS_CHECK]["outcome"] == "failed"
    said = checks[LOSS_CHECK]["detail"]
    assert "loses 1.0000" in said
    assert """row 0: '{"name":null,"city":null}'""" in said
    gates = {g["name"]: g for g in manifest["gates"]}
    assert gates["constraint_effect"]["outcome"] == "failed"
    assert manifest["status"] == "failed_gate" and code != 0
    assert gates["conversion_cost"]["outcome"] == "could_not_check"
    assert "passed" not in gates["conversion_cost"]["detail"]

    from litetune.cli import summarise

    assert "against the same model unconstrained" in str(summarise(manifest))


@pytest.mark.parametrize("wrong_free, wrong_held", [(0, 0), (0, 1), (0, 5), (10, 0)])
def test_no_loss_a_small_one_and_a_gain_pass_the_loss_check(
    tmp_path, capsys, write_split, backends, wrong_free, wrong_held
):
    rows = [row(i) for i in range(40)]
    right = _answers(rows)
    wrong = ['{"name":"x","kind":"pet"}'] * 40
    candidate = _runtime_candidate(
        tmp_path,
        [*wrong[:wrong_free], *right[wrong_free:]],
        [*wrong[:wrong_held], *right[wrong_held:]],
    )
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered")
    (check,) = [c for c in manifest["checks"] if c["name"] == LOSS_CHECK]
    assert check["outcome"] == "passed"
    assert manifest["status"] == "passed"


@pytest.mark.parametrize("n", [40, 400])
@pytest.mark.parametrize("lost, status", [(4, "passed"), (5, "passed"), (6, "failed_gate")])
def test_the_loss_check_fails_from_six_replies_lost_at_any_split_size(
    tmp_path, capsys, write_split, backends, n, lost, status
):
    rows = [row(i) for i in range(n)]
    right = _answers(rows)
    held = ['{"name":"x","kind":"pet"}'] * lost + right[lost:]
    backends(
        _runtime_candidate(tmp_path, right, held),
        FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED),
    )
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered")
    # The normal width calls all three resolved; the gate asks the exact test.
    assert manifest["structured_output"]["constrained"]["constraint_effect"]["resolved"] is True
    (gate,) = [g for g in manifest["gates"] if g["name"] == "constraint_effect"]
    assert (gate["lost"], gate["gained"]) == (lost, 0)
    assert manifest["status"] == status


def test_a_loss_under_the_constraint_outranks_an_inconclusive_cost(
    tmp_path, capsys, write_split, backends
):
    rows = [row(i) for i in range(40)]
    right = _answers(rows)
    wrong = ['{"name":"x","kind":"pet"}'] * 40
    argv = ["--prompt-mode", "runtime_rendered", "--max-conversion-cost", "0.05"]
    statuses = []
    for wrong_held in (2, 10):
        backends(
            _runtime_candidate(
                tmp_path, [*wrong[:2], *right[2:]], [*wrong[:wrong_held], *right[wrong_held:]]
            ),
            FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED),
        )
        _, manifest = _verify(tmp_path, capsys, write_split(rows), *argv)
        statuses.append(manifest["status"])
    assert statuses == ["inconclusive", "failed_gate"]


@pytest.mark.parametrize(
    "lost, extra, status",
    [
        (1, [], "unmeasured"),
        (10, [], "failed_gate"),
        # A threshold with no conversion cost to apply it to is the harness's failure, and
        # stays one beside the failed check.
        (1, ["--max-conversion-cost", "0.05"], "failed_harness"),
        (10, ["--max-conversion-cost", "0.05"], "failed_harness"),
    ],
)
def test_a_loss_under_the_constraint_against_a_reference_not_the_source(
    tmp_path, capsys, write_split, backends, lost, extra, status
):
    from litetune import litertlm_source

    rows = [row(i) for i in range(40)]
    right = _answers(rows)
    candidate = _runtime_candidate(
        tmp_path, right, ['{"name":"x","kind":"pet"}'] * lost + right[lost:]
    )
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"converted from another checkpoint")
    litertlm_source.write(
        model, hashlib.sha256(model.read_bytes()).hexdigest(), litertlm_source.describe("org/base")
    )
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))
    _, manifest = _verify(
        tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered", *extra
    )
    assert manifest["reference"]["twin"]["relation"] == "not_shown"
    (check,) = [c for c in manifest["checks"] if c["name"] == LOSS_CHECK]
    assert check["outcome"] == ("failed" if lost == 10 else "passed")
    assert manifest["status"] == status


def test_a_split_0_13_3_prepared_is_read_by_verify(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(4)]
    spaced = [{**r, "completion": structured.render_spaced(r["target"], r["schema"])} for r in rows]
    assert ': "' in spaced[0]["completion"]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    _, manifest = _verify(tmp_path, capsys, write_split(spaced))
    assert manifest["quality"]["candidate"]["exact_match"]["value"] == 1.0


@pytest.mark.parametrize(
    "record, spelling, said",
    [
        ({"structured_output_spelling": "compact"}, "compact", "no space after a comma"),
        # A checkpoint 0.13.3 trained: the schema's digest and no spelling.
        ({}, "spaced", "json.dumps's default separators"),
    ],
)
def test_the_contract_states_the_spelling_the_model_was_trained_on(
    tmp_path, capsys, write_split, backends, record, spelling, said
):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    reference = _reference_with_record(
        tmp_path, structured_output_sha256=structured.schema_digest(SCHEMA), **record
    )
    _converted_from(tmp_path, reference)
    manifest, answer = _verified_contract(tmp_path, capsys, write_split(rows), reference)
    assert manifest["reference"]["twin"]["relation"] == "same"
    assert manifest["structured_output"]["spelling"] == spelling
    assert said in answer


def _converted_from(tmp_path: Path, checkpoint: Path, **more: Any) -> None:
    """`model.litertlm` with the `source.json` convert writes beside it, `more` added to it."""
    from litetune import litertlm_source

    model = tmp_path / "model.litertlm"
    model.write_bytes(b"converted")
    source = litertlm_source.describe(str(checkpoint)) | more
    litertlm_source.write(model, hashlib.sha256(b"converted").hexdigest(), source)


def _verified_contract(
    tmp_path: Path, capsys, data: Path, reference: Path, *extra: str
) -> tuple[dict[str, Any], str]:
    """The manifest of a verify against `reference`, and its contract's `answer`."""
    _, manifest = _verify(tmp_path, capsys, data, "--reference", str(reference), *extra)
    section = structured.bundle_section(manifest)
    assert section is not None
    return manifest, section["answer"]


SAID = {
    "compact": "no space after a comma",
    "spaced": "json.dumps's default separators",
    None: "in a spelling that is not on record",
}


@pytest.mark.parametrize("role", ["float_twin", "untuned_base"])
@pytest.mark.parametrize(
    "converted, of_reference, expected",
    [
        ({"structured_output_spelling": "compact"}, "spaced", "compact"),
        ({"structured_output_spelling": "spaced"}, "compact", "spaced"),
        # The checkpoint convert read recorded no spelling.
        ({"structured_output_spelling": None}, "compact", None),
        # A `source.json` from before convert recorded the spelling.
        ({}, "compact", None),
    ],
)
def test_the_contract_s_spelling_is_the_candidate_s_and_not_another_checkpoint_s(
    tmp_path, capsys, write_split, backends, role, converted, of_reference, expected
):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    reference = _reference_with_record(
        tmp_path,
        structured_output_sha256=structured.schema_digest(SCHEMA),
        structured_output_spelling=of_reference,
    )
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    _converted_from(tmp_path, source, **converted)
    manifest, answer = _verified_contract(
        tmp_path, capsys, write_split(rows), reference, "--reference-role", role
    )
    assert manifest["structured_output"]["spelling"] == expected
    assert SAID[expected] in answer


@pytest.mark.parametrize("record", ["absent", "of another file"])
def test_the_contract_guesses_no_spelling_for_a_candidate_without_a_record_of_its_source(
    tmp_path, capsys, write_split, backends, record
):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    reference = _reference_with_record(
        tmp_path,
        structured_output_sha256=structured.schema_digest(SCHEMA),
        structured_output_spelling="compact",
    )
    if record == "absent":
        (tmp_path / "model.litertlm").write_bytes(b"converted")
    else:
        _converted_from(tmp_path, reference, structured_output_spelling="compact")
        (tmp_path / "model.litertlm").write_bytes(b"another file put there since")
    manifest, answer = _verified_contract(tmp_path, capsys, write_split(rows), reference)
    assert manifest["structured_output"]["spelling"] is None
    assert SAID[None] in answer


def test_a_lora_file_s_spelling_is_its_twin_s_and_not_the_base_s(tmp_path):
    """With `--lora-file` the base's `source.json` does not describe the tuned model; the
    reference does, which the LoRA checks hold to the adapter the file was written from."""
    from litetune import verify
    from litetune.events import EventStream

    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    _converted_from(tmp_path, base, structured_output_spelling="spaced")
    reference = _reference_with_record(
        tmp_path,
        structured_output_sha256=structured.schema_digest(SCHEMA),
        structured_output_spelling="compact",
    )
    request = verify.VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference=str(reference),
        data=tmp_path / "heldout.jsonl",
        lora_file=tmp_path / "task.lora.tflite",
    )
    run = verify._Run(request=request, events=EventStream(echo_json=False))
    assert verify._candidate_spelling(run, request) == "compact"


def test_a_manifest_from_before_the_spelling_was_recorded_is_the_spaced_one():
    # 0.13.3 and earlier wrote one spelling, and no key for it.
    section = structured.bundle_section(_structured_manifest())
    assert section is not None and "json.dumps's default separators" in section["answer"]


def test_the_contract_says_when_the_spelling_is_not_recorded():
    manifest = _structured_manifest()
    manifest["structured_output"]["spelling"] = None
    section = structured.bundle_section(manifest)
    assert section is not None and SAID[None] in section["answer"]


def test_a_constrained_difference_against_a_reference_not_shown_to_be_the_source_is_no_cost(
    tmp_path, capsys, write_split, backends
):
    """Codex 2026-12-17: the constrained run called its difference a conversion cost before
    the twin check, so a reference that is not the candidate's source got one anyway."""
    from litetune import litertlm_source
    from litetune.metrics import COST_RESOLVED

    model = tmp_path / "model.litertlm"
    model.write_bytes(b"converted from another checkpoint")
    litertlm_source.write(
        model, hashlib.sha256(model.read_bytes()).hexdigest(), litertlm_source.describe("org/base")
    )
    rows = [row(i) for i in range(40)]
    right = _answers(rows)
    held = tuple(
        ['{"name": "N' + str(i) + '", "kind": "pet"}' for i in range(10)] + list(right[10:])
    )
    candidate = _ConstrainableBackend(
        model=model,
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        free=tuple(right),
        held=held,
    )
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))

    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered")

    assert manifest["reference"]["twin"]["relation"] == "not_shown"
    cost = manifest["structured_output"]["constrained"]["conversion_cost"]
    assert cost["available"] is False and "value" not in cost
    assert "not shown to be the checkpoint" in cost["reason"]
    assert not [t for t in manifest["limitations"] if t.startswith(COST_RESOLVED)]
    # The loss under the constraint is against the candidate itself, whatever the reference.
    assert manifest["status"] == "failed_gate"


def test_a_constrained_difference_against_the_untuned_base_is_no_cost(
    tmp_path, capsys, write_split, backends
):
    """Codex 2026-12-17: with `--reference-role untuned_base` the constrained run still reported
    a conversion cost, though the difference includes training."""
    from litetune.metrics import COST_RESOLVED

    rows = [row(i) for i in range(40)]
    right = _answers(rows)
    held = tuple(
        ['{"name": "N' + str(i) + '", "kind": "pet"}' for i in range(10)] + list(right[10:])
    )
    candidate = _ConstrainableBackend(
        model=tmp_path / "model.litertlm",
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        free=tuple(right),
        held=held,
    )
    base = FakeBackend(texts=_answers(rows, wrong=5), prompt_mode=PromptMode.RUNTIME_RENDERED)
    backends(candidate, base)

    _, manifest = _verify(
        tmp_path,
        capsys,
        write_split(rows),
        "--prompt-mode",
        "runtime_rendered",
        "--reference-role",
        "untuned_base",
    )

    cost = manifest["structured_output"]["constrained"]["conversion_cost"]
    assert cost["available"] is False and "value" not in cost
    assert "untuned base" in cost["reason"]
    assert not [t for t in manifest["limitations"] if t.startswith(COST_RESOLVED)]


def test_a_prerendered_candidate_is_not_constrained(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(4)]
    seen: list[Any] = []
    candidate = _ConstrainableBackend(
        model=tmp_path / "model.litertlm",
        auto_provision=False,
        declared_prompt_mode=PromptMode.PRERENDERED,
        free=tuple(_answers(rows)),
        seen=seen,
    )
    backends(candidate, FakeBackend(texts=_answers(rows)))
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "prerendered")
    assert seen == [None]
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["available"] is False
    assert "the prompt mode is prerendered" in constrained["reason"]


def test_a_failed_constrained_generation_is_reported_not_scored(
    tmp_path, capsys, write_split, backends
):
    rows = [row(i) for i in range(4)]

    @dataclass
    class _Failing(_ConstrainableBackend):
        def generate(self, prompts, events=None):
            if self.response_schema is None:
                return super().generate(prompts, events)
            return [
                Generation(i, p, harness_error="RuntimeError: no llguidance")
                for i, p in enumerate(prompts)
            ]

    candidate = _Failing(
        model=tmp_path / "model.litertlm",
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        free=tuple(_answers(rows)),
    )
    backends(candidate, FakeBackend(texts=_answers(rows), prompt_mode=PromptMode.RUNTIME_RENDERED))
    code, manifest = _verify(
        tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered"
    )
    # The run applies here and did not run: reported beside the unconstrained measurement,
    # whose status stands (audit 2).
    assert manifest["status"] == "passed" and code == 0
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["available"] is False and constrained["applicable"] is True
    assert constrained["reason"].startswith("the constrained run failed: exit status")
    failed = [c for c in manifest["checks"] if c["name"] == "constrained run held the schema"]
    assert failed and failed[0]["outcome"] == "could_not_check"
    assert manifest["quality"]["candidate"]["exact_match"]["value"] == 1.0
    assert any(t.startswith("the constrained run did not hold") for t in manifest["limitations"])


def test_a_prerendered_backend_will_not_send_a_schema(tmp_path):
    backend = LiteRtLmBackend(
        model=tmp_path / "m.litertlm",
        auto_provision=False,
        declared_prompt_mode=PromptMode.PRERENDERED,
        response_schema=SCHEMA,
    )
    backend._ensure_env = lambda events=None: None
    generations = backend.generate(["p"])
    assert generations[0].harness_error is not None
    assert "constrained to a schema through a conversation" in generations[0].harness_error


# ---------------------------------------------------------------------------
# the driver script
# ---------------------------------------------------------------------------


class _Runner:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.sent: list[dict[str, Any]] = []
        self.constrained_decoding_config = kwargs.get("constrained_decoding_config")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def send_message_stream(self, prompt, **kwargs):
        # The binding's own check (`conversation.py:536-546` at 0.21.0).
        if kwargs.get("response_format") is not None:
            assert self.constrained_decoding_config.enable is True
        self.sent.append(kwargs)
        return [{"content": [{"type": "text", "text": '{"a": 1}'}], "channels": {}}]


def _fake_constraining_litert_lm(monkeypatch):
    @dataclass(frozen=True)
    class ConstrainedDecodingConfig:
        enable: bool = True
        provider: Any = None

    @dataclass(frozen=True)
    class ResponseFormat:
        schema: Any

        @classmethod
        def json(cls, schema):
            return cls(schema)

    module = types.ModuleType("litert_lm")
    module.ConstrainedDecodingConfig = ConstrainedDecodingConfig
    module.ResponseFormat = ResponseFormat
    module.LiteRtLmConstraintProviderType = types.SimpleNamespace(LL_GUIDANCE="llg")
    module.SamplerConfig = lambda **s: s
    monkeypatch.setitem(sys.modules, "litert_lm", module)
    return module


class _Engine:
    def __init__(self):
        self.runners: list[_Runner] = []

    def create_conversation(self, **kwargs):
        runner = _Runner(kwargs)
        self.runners.append(runner)
        return runner


def test_the_driver_opens_the_provider_without_the_tool_grammar_flag(monkeypatch, tmp_path):
    module = _fake_constraining_litert_lm(monkeypatch)
    script = _litertlm_script()
    engine = _Engine()
    out = (tmp_path / "out.jsonl").open("w", encoding="utf-8")
    script["score_one"](engine, True, 0, "p", out, schema=SCHEMA)
    script["score_one"](engine, True, 1, "q", out)
    out.close()

    constrained, free = engine.runners
    opened = constrained.kwargs["constrained_decoding_config"]
    # The provider, and not the flag that builds the model's tool grammar.
    assert (opened.enable, opened.provider) == (False, "llg")
    assert constrained.constrained_decoding_config == module.ConstrainedDecodingConfig(
        enable=True, provider="llg"
    )
    # The response format, and no cap the parent did not send.
    assert constrained.sent == [{"response_format": module.ResponseFormat(SCHEMA)}]
    assert "max_output_tokens" not in constrained.kwargs
    # Every other row is sent as it always was.
    assert "constrained_decoding_config" not in free.kwargs
    assert free.sent == [{}]
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    # A row is its index and text: nothing claims a token count.
    assert rows == [{"index": 0, "text": '{"a": 1}'}, {"index": 1, "text": '{"a": 1}'}]


def test_the_driver_caps_the_constrained_conversation_it_is_asked_to(monkeypatch, tmp_path):
    _fake_constraining_litert_lm(monkeypatch)
    script = _litertlm_script()
    engine = _Engine()
    out = (tmp_path / "out.jsonl").open("w", encoding="utf-8")
    script["score_one"](engine, True, 0, "p", out, schema=SCHEMA, max_tokens=300)
    out.close()

    (constrained,) = engine.runners
    assert constrained.kwargs["max_output_tokens"] == 300


def test_the_driver_refuses_a_schema_on_a_session(monkeypatch, tmp_path):
    _fake_constraining_litert_lm(monkeypatch)
    out = (tmp_path / "out.jsonl").open("w", encoding="utf-8")
    _litertlm_script()["score_one"](_Engine(), False, 0, "p", out, schema=SCHEMA)
    out.close()
    written = json.loads((tmp_path / "out.jsonl").read_text())
    assert "only a conversation takes" in written["error"]


def test_the_spec_carries_the_schema_only_when_asked(monkeypatch, tmp_path):
    specs: list[dict[str, Any]] = []

    def fake_run(self, args, timeout=3600, **kwargs):
        import subprocess

        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        specs.append(spec)
        Path(spec["out"]).write_text(json.dumps({"index": 0, "text": "x"}) + "\n")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    from litetune import envs

    monkeypatch.setattr(envs.StageEnv, "run", fake_run)
    monkeypatch.setattr(LiteRtLmBackend, "_ensure_env", lambda self, events=None: None)
    for schema, cap in ((None, None), (SCHEMA, 300)):
        backend = LiteRtLmBackend(
            model=tmp_path / "m.litertlm",
            auto_provision=False,
            declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
            response_schema=schema,
            max_output_tokens=cap,
        )
        backend.generate(["p"])
    assert "response_schema" not in specs[0] and "max_output_tokens" not in specs[0]
    assert specs[1]["response_schema"] == SCHEMA
    assert specs[1]["max_output_tokens"] == 300
    # The constrained spec differs from the unconstrained one by the schema and its cap
    # alone.
    per_run = ("response_schema", "max_output_tokens", "out", "report", "cache_dir")
    assert {k: v for k, v in specs[1].items() if k not in per_run} == {
        k: v for k, v in specs[0].items() if k not in per_run
    }


# ---------------------------------------------------------------------------
# bundle
# ---------------------------------------------------------------------------


def _structured_manifest(constrained: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "status": "passed",
        "scorer": {"name": "json-schema"},
        "structured_output": {
            "schema": SCHEMA,
            "schema_sha256": structured.schema_digest(SCHEMA),
            **({"constrained": constrained} if constrained is not None else {}),
        },
    }


def test_the_section_says_what_was_measured_under_the_schema():
    measured_pass = {
        "available": True,
        "candidate": {"exact_match": {"value": 0.9}, "schema_valid": {"value": 1.0}},
        "conversion_cost": {"value": 0.01},
        "engine": {"backend": "cpu", "runtime_version": "0.20.0"},
        "held_all": True,
        "held": "all 8 held",
    }
    section = structured.bundle_section(_structured_manifest(measured_pass))
    assert section is not None
    assert section["schema"] == SCHEMA
    assert section["scorer"] == "json-schema"
    assert section["constrained_decoding"] == {
        "measured": True,
        "backend": "cpu",
        "runtime_version": "0.20.0",
        "exact_match": 0.9,
        "schema_valid": 1.0,
        "conversion_cost": {"value": 0.01},
        "held": True,
        "observed": "all 8 held",
    }
    # A run whose replies did not hold says so in the contract (audit 2): schema-valid
    # replies that failed liveness leave schema_valid at 1.0.
    not_held = structured.bundle_section(
        _structured_manifest({**measured_pass, "held_all": False, "held": "failed liveness"})
    )
    assert not_held is not None
    assert not_held["constrained_decoding"]["held"] is False
    assert not_held["constrained_decoding"]["observed"] == "failed liveness"
    unmeasured = structured.bundle_section(
        _structured_manifest({"available": False, "reason": "why"})
    )
    assert unmeasured is not None
    assert unmeasured["constrained_decoding"] == {"measured": False, "reason": "why"}
    assert structured.bundle_section({"status": "passed"}) is None


def test_a_schema_edited_after_verify_is_refused():
    manifest = _structured_manifest()
    manifest["structured_output"]["schema"] = {**SCHEMA, "title": "edited"}
    with pytest.raises(SchemaError, match="does not match its recorded digest"):
        structured.bundle_section(manifest)


def _bundle_argv(tmp_path: Path, manifest: dict[str, Any], *extra: str) -> list[str]:
    model = tmp_path / "m.litertlm"
    model.write_text("{}", encoding="utf-8")
    measured = {"sha256": hashlib.sha256(model.read_bytes()).hexdigest()}
    path = tmp_path / "verify.json"
    path.write_text(json.dumps({"model": measured, **manifest}), encoding="utf-8")
    return [
        "bundle",
        "--output-dir",
        str(tmp_path / "out"),
        "--model",
        str(tmp_path / "m.litertlm"),
        "--prompt-mode",
        "runtime_rendered",
        "--base-model",
        "g",
        "--base-model-revision",
        "0" * 40,
        "--verify-manifest",
        str(path),
        *extra,
    ]


def test_the_contract_carries_the_schema_and_needs_no_declarations(tmp_path, capsys):
    main(_bundle_argv(tmp_path, _structured_manifest()))
    contract = json.loads((tmp_path / "out" / "contract.json").read_text(encoding="utf-8"))
    assert contract["structured_output"]["schema"] == SCHEMA
    # Its key order too: `properties` is the order the answer is written in,
    # and the digest beside it is taken over that order.
    shipped = contract["structured_output"]["schema"]
    assert list(shipped["properties"]) == ["name", "age", "tags", "kind"]
    assert structured.schema_digest(shipped) == contract["structured_output"]["schema_sha256"]
    # Everything else is written sorted, as before.
    assert list(contract) == sorted(contract)
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    as_reported = report["contract"]["structured_output"]["schema"]
    assert list(as_reported["properties"]) == ["name", "age", "tags", "kind"]
    assert contract["structured_output"]["schema_sha256"] == structured.schema_digest(SCHEMA)
    assert contract["declarations_sha256"] is None


def _manifest_for(schema: dict[str, Any]) -> dict[str, Any]:
    manifest = _structured_manifest()
    manifest["structured_output"] = {
        "schema": schema,
        "schema_sha256": structured.schema_digest(schema),
    }
    return manifest


def _bundled(tmp_path: Path, schema: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    main(_bundle_argv(tmp_path, _manifest_for(schema)))
    out = tmp_path / "out"
    return (
        json.loads((out / "contract.json").read_text(encoding="utf-8")),
        json.loads((out / "report.json").read_text(encoding="utf-8")),
    )


def test_the_contract_adds_the_app_s_form_and_keeps_the_trained_schema(tmp_path, capsys):
    from litetune.bundle import Contract, ContractError

    trained = {"$schema": "https://json-schema.org/x", **SCHEMA}
    contract, report = _bundled(tmp_path, trained)
    section = contract["structured_output"]
    assert structured.schema_digest(section["schema"]) == section["schema_sha256"]
    assert json.dumps(section["schema"]) == json.dumps(trained)
    # Key order too: `properties` is the order the answer is written in.
    assert json.dumps(section["app_schema"]) == json.dumps(SCHEMA)
    assert not any("ResponseFormat" in text for text in report["limitations"])

    assert Contract.read(contract).as_dict()["structured_output"] == section
    section["app_schema"] = {"type": "object"}
    with pytest.raises(ContractError, match="app_schema is not the form"):
        Contract.read(contract)


@pytest.mark.parametrize(
    "schema",
    [SCHEMA, {"type": ["string", "null"]}, {"$comment": "c", **SCHEMA}],
    ids=["taken as it is", "no form", "another form"],
)
def test_a_contract_whose_app_schema_is_null_is_refused(tmp_path, capsys, schema):
    from litetune.bundle import Contract, ContractError

    contract, _ = _bundled(tmp_path, schema)
    contract["structured_output"]["app_schema"] = None
    with pytest.raises(ContractError, match="app_schema is not the form"):
        Contract.read(contract)


def test_a_schema_the_app_takes_as_it_is_leaves_the_section_as_it_was(tmp_path, capsys):
    contract, _ = _bundled(tmp_path, SCHEMA)
    assert contract["structured_output"] == structured.bundle_section(_manifest_for(SCHEMA))


def test_a_bundle_says_when_the_app_has_no_form_of_the_schema(tmp_path, capsys):
    contract, report = _bundled(tmp_path, NULLABLE)
    assert contract["structured_output"]["schema"] == NULLABLE
    assert "app_schema" not in contract["structured_output"]
    assert report["limitations"].count(NULLABLE_NOTE) == 1


def test_a_bundle_of_a_structured_model_refuses_declarations(tmp_path, capsys):
    (tmp_path / "d.json").write_text("[]", encoding="utf-8")
    argv = _bundle_argv(
        tmp_path, _structured_manifest(), "--declarations", str(tmp_path / "d.json")
    )
    assert main(argv) != 0
    assert "calls no tools; drop --declarations" in capsys.readouterr().err


def test_a_contract_without_a_schema_keeps_its_keys(tmp_path, capsys):
    from litetune.bundle import Contract

    contract = Contract.read(
        {
            "prompt_mode": "runtime_rendered",
            "established_against": {"litert-lm": "0.20.0"},
            "base_model": "g",
            "base_model_revision": "r",
        }
    )
    assert "structured_output" not in contract.as_dict()


def test_a_lora_copy_carries_the_schema(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path, "passed")
    manifest = generative(manifest)
    manifest["scorer"] = {"name": "json-schema"}
    manifest["structured_output"] = _structured_manifest()["structured_output"]

    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")

    assert result.artifact is not None, result.checks.as_dict()
    copy = lora.read_adapter(result.artifact)
    assert copy.metadata is not None
    section = copy.metadata["generation"]["structured_output"]
    assert section["schema_sha256"] == structured.schema_digest(SCHEMA)
    assert structured.schema_digest(section["schema"]) == section["schema_sha256"]
    assert section["constrained_decoding"]["measured"] is False


def _lora_copy(tmp_path: Path, schema: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    lora_file, base_artifact, manifest = measured(tmp_path, "passed")
    manifest = generative(manifest)
    manifest["scorer"] = {"name": "json-schema"}
    manifest["structured_output"] = _manifest_for(schema)["structured_output"]
    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")
    assert result.artifact is not None, result.checks.as_dict()
    copy = lora.read_adapter(result.artifact)
    assert copy.metadata is not None
    # The checks a LoRA file is read with, as before.
    assert lora.check_adapter_file(copy, manifest["lora"]["base"]) == []
    return copy.metadata["generation"]["structured_output"], result.record.get("limitations", [])


def test_a_lora_copy_adds_the_app_s_form_and_keeps_the_trained_schema(tmp_path):
    trained = {"$schema": "https://json-schema.org/x", **SCHEMA}
    section, notes = _lora_copy(tmp_path, trained)
    assert json.dumps(section["schema"]) == json.dumps(trained)
    assert section["schema_sha256"] == structured.schema_digest(trained)
    assert json.dumps(section["app_schema"]) == json.dumps(SCHEMA)
    assert notes == []


def test_a_lora_copy_says_what_the_app_takes_where_it_has_no_form(tmp_path):
    section, notes = _lora_copy(tmp_path, NULLABLE)
    assert "app_schema" not in section
    assert notes == [NULLABLE_NOTE]


def test_bundle_lora_file_prints_what_the_app_takes(tmp_path, monkeypatch, capsys):
    lora_file, base_artifact, manifest = measured(tmp_path, "passed")
    manifest = generative(manifest)
    manifest["scorer"] = {"name": "json-schema"}
    manifest["structured_output"] = _manifest_for(NULLABLE)["structured_output"]
    monkeypatch.setattr(
        "litetune.cli.bundle_adapter",
        functools.partial(lora_export.bundle_adapter, env=ProvisionedHostEnv()),
    )
    argv = bundle_argv(tmp_path, manifest=write_manifest(tmp_path, manifest))
    argv.remove("--json")
    argv[argv.index("--lora-file") + 1] = str(lora_file)
    argv[argv.index("--model") + 1] = str(base_artifact)

    assert main(argv) == 0
    assert capsys.readouterr().out.splitlines().count(f"  note: {NULLABLE_NOTE}") == 1


def test_a_lora_copy_with_no_room_for_the_second_text_is_written_without_it(tmp_path, monkeypatch):
    trained = {"$comment": "c", **SCHEMA, "title": "t" * 4000}
    monkeypatch.setattr(lora, "ADAPTER_METADATA_MAX", 8000)
    section, notes = _lora_copy(tmp_path, trained)
    assert section["schema"] == trained
    assert "app_schema" not in section
    assert len(notes) == 1 and "over 8000 bytes" in notes[0]


def test_a_lora_copy_refuses_an_edited_schema(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path, "passed")
    manifest = generative(manifest)
    manifest["structured_output"] = {
        "schema": {**SCHEMA, "title": "edited"},
        "schema_sha256": structured.schema_digest(SCHEMA),
    }
    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")
    assert result.artifact is None
    assert "does not match its recorded digest" in result.checks.checks[0].detail


# ---------------------------------------------------------------------------
# the review's cases: degenerate replies, nulls, mixed splits, records
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        '{"name": "N1", "kind": "person", "age": 1' + "0" * 400 + "}",  # past a double
        "[" * 900 + "]" * 900,  # deeper than MAX_DEPTH, within Python's reader
        '{"name": "N1", "kind": "person", "age": 1e400}',  # overflows to inf
    ],
)
def test_a_degenerate_reply_is_one_wrong_answer(reply):
    target = read_row_target(row(1))
    metrics = score_structured([target, target], [reply, json.dumps(target.value)])
    assert metrics.correct == (False, True)


def test_huge_integers_are_integers_not_overflows():
    assert structured.validate(10**400, {"type": "integer", "minimum": 0}) == []
    structured.check_schema({"minimum": 10**400})
    assert structured.validate(True, {"type": "integer"}) == ["$: expected integer, got boolean"]


def test_a_target_that_is_not_finite_or_too_deep_is_refused():
    with pytest.raises(SchemaError, match="not finite"):
        structured.read_structured({}, float("inf"))
    with pytest.raises(SchemaError, match="nests deeper"):
        structured.read_structured({}, json.loads("[" * 70 + "]" * 70))


# ---------------------------------------------------------------------------
# the form an application's ResponseFormat.jsonSchema takes
# ---------------------------------------------------------------------------


def record_of(sub: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"type": "object", "properties": {"a": sub}, **extra}


@pytest.mark.parametrize(
    ("given", "taken"),
    [
        (SCHEMA, SCHEMA),
        (
            {"$schema": "https://json-schema.org/x", "$comment": "c", "type": "string"},
            {"type": "string"},
        ),
        (
            record_of({"type": "array", "items": {"type": "null", "$comment": "c"}}),
            record_of({"type": "array", "items": {"type": "null"}}),
        ),
        ({"type": ["string"]}, {"type": "string"}),
        ({"type": ["integer", "number"]}, {"type": "number"}),
        ({"enum": ["x", "y", "x"]}, {"type": "string", "enum": ["x", "y"]}),
        ({"enum": [1, 1.0, 2.5]}, {"type": "number", "enum": [1, 2.5]}),
        ({"const": None}, {"type": "null", "const": None}),
        (
            record_of({"type": ["string", "null"], "enum": ["x", None, 3]}),
            record_of({"enum": ["x", None]}),
        ),
        (record_of({"type": [*structured.TYPES]}), record_of({})),
        # No value conforms, and none does in the form either: the type is not dropped.
        (record_of({"type": ["string"], "enum": [3]}), record_of({"type": "string", "enum": [3]})),
        (
            record_of({"type": ["string", "null"], "enum": [3, 3.0]}),
            record_of({"type": "string", "enum": [3]}),
        ),
        (
            record_of({"type": ["string", "null"], "const": 3}),
            record_of({"type": "string", "const": 3}),
        ),
        (
            record_of({"type": ["string", "null"], "const": "x", "enum": [None, "x", 3]}),
            record_of({"type": "string", "const": "x", "enum": [None, "x"]}),
        ),
        ({"const": 1, "enum": ["x", 1]}, {"type": "integer", "const": 1, "enum": ["x", 1]}),
        ({"type": "integer", "maximum": 2**53 - 1}, {"type": "integer", "maximum": 2**53 - 1}),
        # The package reads no number in an annotation; one Dart makes infinite is left out.
        (
            {"type": "integer", "examples": [2**63 + 1]},
            {"type": "integer", "examples": [2**63 + 1]},
        ),
        ({"type": "integer", "examples": [10**400]}, {"type": "integer"}),
        (
            {"type": "object", "required": ["b"]},
            {"type": "object", "required": ["b"], "properties": {"b": {}}},
        ),
    ],
)
def test_a_schema_is_rewritten_into_the_form_the_application_takes(given, taken):
    before = json.dumps(given)
    assert json.dumps(structured.app_schema(given)) == json.dumps(taken)
    assert json.dumps(given) == before, "the row's own schema is left as it was"


def test_a_long_enum_is_read_once_a_value_and_keeps_the_first_of_each(monkeypatch):
    values = [*range(10_000), 3.0, 1.0, "x"]
    calls = 0
    text_of = structured.canonical

    def counted(value):
        nonlocal calls
        calls += 1
        return text_of(value)

    monkeypatch.setattr(structured, "canonical", counted)
    taken = structured.app_schema(record_of({"enum": values}))

    assert taken["properties"]["a"]["enum"] == [*range(10_000), "x"]
    assert all(type(v) is int for v in taken["properties"]["a"]["enum"][:-1])
    assert calls == len(values)


def test_only_the_keywords_go_not_names_or_values_spelled_like_them():
    schema = {
        "type": "object",
        "properties": {
            "$comment": {"type": "string", "$comment": "gone"},
            "$schema": {"const": {"$schema": 1}},
            "e": {"enum": [{"$comment": "kept"}], "examples": [{"$comment": "kept"}]},
        },
        "required": ["$comment"],
    }
    assert structured.app_schema(schema) == {
        "type": "object",
        "properties": {
            "$comment": {"type": "string"},
            "$schema": {"const": {"$schema": 1}},
            "e": {"enum": [{"$comment": "kept"}], "examples": [{"$comment": "kept"}]},
        },
        "required": ["$comment"],
    }


def wrapped(schema: dict[str, Any], levels: int) -> dict[str, Any]:
    for _ in range(levels):
        schema = {"type": "array", "items": schema}
    return schema


def nested(levels: int) -> dict[str, Any]:
    return wrapped({"type": "string"}, levels)


@pytest.mark.parametrize(
    ("schema", "said"),
    [
        (record_of({"type": ["string", "null"]}), r"'type' at \$\.properties\.a is the list"),
        ({"type": ["string", "null"]}, r"'type' at \$ is the list .* name one type$"),
        ({"type": ["string", "null"], "enum": ["x", None]}, r"'type' at \$ is the list"),
        ({"properties": {"a": {"type": "string"}}}, r"root names its 'type', .* none at \$"),
        ({"enum": ["x", None]}, r"none at \$"),
        ({}, r"none at \$"),
        (nested(32), r"up to 32 nested subschemas, .* at \$\.items"),
        ({"const": 2**63 + 1}, r"below 2\^53, and 'const' at \$ carries"),
        ({"enum": [2**63, 2**63 + 1]}, r"below 2\^53, and 'enum' at \$ carries"),
        ({"enum": [10**30, 1e30]}, r"below 2\^53, and 'enum' at \$ carries"),
        (record_of({"const": {"k": [-(2**53)]}}), r"'const' at \$\.properties\.a carries"),
        (record_of({"maximum": 2**53}), r"below 2\^53, and 'maximum' at \$\.properties\.a"),
        (wrapped({"type": "object", "required": ["b"]}, 31), r"deeper, at \$.*\.properties\.b;"),
        (
            {"type": "object", "properties": {"z": {}}, "required": ["b", "z", "a"]},
            r'and at \$ it lists none of \["b", "a"\]; .* in the order the answers give them',
        ),
    ],
)
def test_a_schema_with_no_such_form_says_the_key_and_where(schema, said):
    structured.check_schema(schema)
    with pytest.raises(SchemaError, match=said):
        structured.app_schema(schema)
    note = structured.schema_note(schema)
    assert note is not None and re.search(said, note)
    assert structured.with_app_schema({"schema": schema}) == {"schema": schema}


def test_31_levels_of_items_are_the_deepest_taken():
    assert structured.app_schema(nested(31)) == nested(31)
    required = wrapped({"type": "object", "required": ["b"]}, 30)
    assert structured.schema_note(required) is None


def test_a_note_says_what_the_package_takes_not_that_no_form_exists():
    """`"x"` is the one value this takes, and an app schema for it can be written by hand."""
    note = structured.schema_note({"enum": ["x", 1], "minimum": 2})
    assert note == (
        "flutter_edge_ai's ResponseFormat.jsonSchema takes a schema whose root names its "
        "'type', and this one gives none at $; for an app on flutter_edge_ai, name there the "
        "one type the answers have"
    )


def test_the_rewritten_schema_accepts_exactly_what_the_row_s_does():
    """Generated schemas and values: one verdict under both, for every schema with a form."""
    rng = random.Random(0)
    values = [None, True, 0, 1, 1.0, 2.5, "", "x", "yy", [], [1], ["x", None], {}]
    values += [{"a": 1}, {"a": "x"}, {"a": None, "b": 1}, {"b": "x"}, {"a": [1]}]

    def some(level: int = 0) -> dict[str, Any]:
        schema: dict[str, Any] = {}
        if rng.random() < 0.7:
            kinds = rng.sample(structured.TYPES, rng.choice([1, 1, 2, 3, 7]))
            schema["type"] = kinds if len(kinds) > 1 or rng.random() < 0.5 else kinds[0]
        if rng.random() < 0.3:
            schema["enum"] = rng.choices(values, k=3)
        if rng.random() < 0.1:
            schema["const"] = rng.choice(values)
        if rng.random() < 0.2:
            schema["$comment"] = "c"
        if rng.random() < 0.2:
            schema["minimum"] = 1
        if level < 2 and rng.random() < 0.6:
            schema["properties"] = {n: some(level + 1) for n in "ab" if rng.random() < 0.6}
        if level < 2 and rng.random() < 0.3:
            schema["items"] = some(level + 1)
        if rng.random() < 0.3:
            schema["required"] = ["a"]
        return schema

    compared = 0
    for _ in range(4000):
        schema = some()
        try:
            taken = structured.app_schema(schema)
        except SchemaError:
            continue
        compared += 1
        structured.check_schema(taken)
        assert isinstance(taken["type"], str)
        for value in values:
            ours, theirs = structured.validate(value, schema), structured.validate(value, taken)
            assert bool(ours) == bool(theirs), (schema, taken, value)
    assert compared > 900


NULLABLE: dict[str, Any] = {
    "type": "object",
    "properties": {"name": {"type": ["string", "null"]}},
}
NULLABLE_NOTE = (
    "flutter_edge_ai's ResponseFormat.jsonSchema takes one name as a 'type', and 'type' at "
    '$.properties.name is the list ["string", "null"]; for an app on flutter_edge_ai, name one '
    "type, and leave a property whose value may be absent out of 'required'"
)


def rows_of(schema: dict[str, Any], target: Any = None) -> list[dict[str, Any]]:
    return [{"prompt": f"p{i}", "schema": schema, "target": target} for i in range(40)]


def test_prepare_takes_a_schema_the_engine_takes_and_says_once_what_the_app_would(tmp_path):
    data = write_rows(tmp_path / "raw.jsonl", rows_of(NULLABLE, {"name": None}))
    result = prepare(PrepareRequest(data=data, output_dir=tmp_path / "out", context_length=512))
    assert (tmp_path / "out" / "train.jsonl").exists()
    assert result.limitations.count(NULLABLE_NOTE) == 1


@pytest.mark.parametrize(
    "schema", [{}, {"type": ["object", "null"]}, nested(40), {"maximum": 10**400}]
)
def test_a_schema_the_engine_takes_is_read_for_training(tmp_path, schema):
    target: Any = None
    if "items" in schema:
        target = []
    assert len(read_rows(write_rows(tmp_path / "raw.jsonl", rows_of(schema, target)))) == 40


def test_a_schema_with_an_app_form_gives_prepare_nothing_to_say(tmp_path):
    data = write_rows(
        tmp_path / "raw.jsonl", [row(i, {"$schema": "x", **SCHEMA}) for i in range(40)]
    )
    result = prepare(PrepareRequest(data=data, output_dir=tmp_path / "out", context_length=512))
    assert not any("ResponseFormat" in text for text in result.limitations)


def test_a_number_past_a_double_is_trained_on_and_said(tmp_path, capsys):
    schema = record_of({"type": "integer", "maximum": 10**400})
    data = write_rows(tmp_path / "raw.jsonl", rows_of(schema, {"a": 1}))
    result = prepare(PrepareRequest(data=data, output_dir=tmp_path / "out", context_length=512))
    said = (
        "LiteRT-LM 0.21.0 holds a reply to a schema whose numbers a double can hold, and "
        "'maximum' at $.properties.a carries a larger one"
    )
    assert (tmp_path / "out" / "train.jsonl").exists()
    assert result.limitations.count(said) == 1
    (tmp_path / "b").mkdir()
    contract, report = _bundled(tmp_path / "b", schema)
    assert contract["structured_output"]["schema"] == schema
    assert report["limitations"].count(said) == 1


def test_a_number_past_a_double_is_said_in_an_annotation_too():
    """The runtime reads the whole schema as JSON; the form for the app leaves the key out."""
    schema = record_of({"type": "integer", "examples": [10**400]})
    note = structured.schema_note(schema)
    assert note is not None and "'examples' at $.properties.a carries a larger one" in note
    assert structured.app_schema(schema) == record_of({"type": "integer"})


def test_a_null_target_is_an_answer_not_a_missing_label():
    schema = {"type": ["string", "null"]}
    target = read_row_target({"prompt": "p", "schema": schema, "target": None})
    assert isinstance(target, StructuredTarget) and target.value is None
    assert score_structured([target], ["null"]).correct == (True,)


def test_an_integral_float_target_is_spelled_as_an_integer():
    assert structured.render({"name": "a", "age": 3.0}, SCHEMA) == '{"name":"a","age":3}'
    assert structured.render(3.0, {"type": "number"}) == "3.0"


def test_the_digest_is_derived_from_the_schema():
    assert StructuredTarget(1, SCHEMA).schema_sha256 == structured.schema_digest(SCHEMA)


def test_fields_are_reported_one_by_one():
    target = read_row_target(row(3))
    metrics = score_structured(
        [target, target],
        ['{"name": "N3", "age": 3, "kind": "person"}', '{"name": "x", "age": 3, "kind": "pet"}'],
    )
    fields = dict(metrics.fields)
    assert (fields["name"].value, fields["age"].value, fields["kind"].value) == (0.5, 1.0, 0.5)
    assert set(metrics.as_dict()["fields"]) == {"name", "age", "kind"}


def test_targets_with_no_fields_have_no_field_accuracy():
    target = read_row_target({"prompt": "p", "schema": {"type": "object"}, "target": {}})
    metrics = score_structured([target], ["{}"])
    assert metrics.field_accuracy is not None and not metrics.field_accuracy.available
    assert metrics.correct == (True,)


def test_a_free_text_row_inside_a_schema_split_is_refused(tmp_path):
    data = write_rows(tmp_path / "raw.jsonl", [row(1), {"prompt": "y", "completion": "free"}])
    with pytest.raises(PrepareError, match=":2: no 'schema', beside rows that give one"):
        read_rows(data)


def test_held_out_rows_must_each_give_a_schema_and_a_target(write_split):
    with pytest.raises(DataError, match="a 'schema' and no 'target'"):
        load_split(write_split([row(1), {"prompt": "x", "schema": SCHEMA}]))
    with pytest.raises(DataError, match="no 'schema' and no 'target' beside rows"):
        load_split(write_split([row(1), {"prompt": "x"}]))


def _reference_with_record(tmp_path: Path, **record: Any) -> Path:
    reference = tmp_path / "tuned-model"
    reference.mkdir()
    (reference / "litetune.json").write_text(
        json.dumps({"prompt_mode": "prerendered", **record}), encoding="utf-8"
    )
    return reference


@pytest.mark.parametrize(
    "recorded, rows_schema, said",
    [
        ("sha256:" + "0" * 64, SCHEMA, "was trained on sha256:000"),
        (None, SCHEMA, "trained on rows without one"),
    ],
)
def test_verify_refuses_rows_whose_schema_the_reference_was_not_trained_on(
    tmp_path, capsys, write_split, backends, recorded, rows_schema, said
):
    rows = [row(i, schema=rows_schema) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    reference = _reference_with_record(tmp_path, structured_output_sha256=recorded)
    code = main(
        [
            "verify",
            "--model",
            str(tmp_path / "m.litertlm"),
            "--reference",
            str(reference),
            "--data",
            str(write_split(rows)),
            "--json",
        ]
    )
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["status"] == "failed_harness" and code != 0
    assert any(said in c["detail"] for c in manifest["checks"])


def test_verify_refuses_text_rows_for_a_reference_trained_on_a_schema(
    tmp_path, capsys, write_split, backends
):
    rows = [{"prompt": "p", "target": "a"}] * 4
    backends(FakeBackend(texts=["a"]), FakeBackend(texts=["a"]))
    reference = _reference_with_record(
        tmp_path, structured_output_sha256=structured.schema_digest(SCHEMA)
    )
    main(
        [
            "verify",
            "--model",
            str(tmp_path / "m.litertlm"),
            "--reference",
            str(reference),
            "--data",
            str(write_split(rows)),
            "--scorer",
            "exact-text",
            "--json",
        ]
    )
    manifest = json.loads(capsys.readouterr().out)
    assert any("the held-out rows give none" in c["detail"] for c in manifest["checks"])


def test_a_matching_record_is_measured(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    reference = _reference_with_record(
        tmp_path, structured_output_sha256=structured.schema_digest(SCHEMA)
    )
    main(
        [
            "verify",
            "--model",
            str(tmp_path / "m.litertlm"),
            "--reference",
            str(reference),
            "--data",
            str(write_split(rows)),
            "--json",
        ]
    )
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["quality"]["candidate"]["exact_match"]["value"] == 1.0


def test_a_constrained_run_that_does_not_apply_says_so_and_passes(
    tmp_path, capsys, write_split, backends
):
    from litetune.cli import summarise

    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    code, manifest = _verify(tmp_path, capsys, write_split(rows))
    assert manifest["status"] == "passed" and code == 0
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["applicable"] is False
    assert constrained["reason"].startswith("not applicable: the candidate runs on fake")
    assert not any("constrained" in x for x in manifest["limitations"])
    lines = "\n".join(summarise(manifest))
    assert "schema-valid 1.0" in lines
    assert "constrained to the schema: not applicable — the candidate runs on fake" in lines
    assert "operation" not in lines


def test_the_rows_file_carries_each_constrained_reply_and_compares_values(
    tmp_path, capsys, write_split, backends
):
    from litetune.cli import summarise

    rows = [row(i) for i in range(4)]
    right = _answers(rows)
    candidate = _ConstrainableBackend(
        model=tmp_path / "model.litertlm",
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        # Spaced differently from the reference, keys in another order: the
        # same values.
        free=tuple(json.dumps(json.loads(t), sort_keys=True, indent=1) for t in right),
        held=tuple(['{"name": "x", "kind": "pet"}', *right[1:]]),
    )
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))
    dump = tmp_path / "rows.jsonl"
    _, manifest = _verify(
        tmp_path,
        capsys,
        write_split(rows),
        "--prompt-mode",
        "runtime_rendered",
        "--dump-rows",
        str(dump),
    )
    written = [json.loads(line) for line in dump.read_text().splitlines()]
    body = [r for r in written if "index" in r]
    assert [r["same_answer"] for r in body] == [True] * 4
    assert [r["constrained"]["correct"] for r in body] == [False, True, True, True]
    assert body[0]["constrained"]["conforms"] is True
    assert "constrained to the schema: exact match 0.75" in "\n".join(summarise(manifest))


def test_the_constrained_engine_says_what_it_was_held_to(tmp_path):
    backend = LiteRtLmBackend(
        model=tmp_path / "m.litertlm", auto_provision=False, response_schema=SCHEMA
    )
    assert backend.describe()["constrained_to"] == structured.schema_digest(SCHEMA)
    plain = LiteRtLmBackend(model=tmp_path / "m.litertlm", auto_provision=False)
    assert "constrained_to" not in plain.describe()


def test_a_bundle_says_when_verify_stopped_before_the_constrained_run():
    manifest = _structured_manifest()
    manifest["status"] = "failed_smoke"
    section = structured.bundle_section(manifest)
    assert section is not None
    assert section["constrained_decoding"]["reason"] == (
        "verify ended failed_smoke before the constrained run"
    )


# ---------------------------------------------------------------------------
# what mutation testing found unpinned
# ---------------------------------------------------------------------------


def test_required_naming_a_property_twice_is_refused():
    with pytest.raises(SchemaError, match="names a property twice"):
        structured.check_schema({"type": "object", "properties": {"a": {}}, "required": ["a", "a"]})


def test_a_keyword_outside_the_subset_is_refused_under_items():
    with pytest.raises(SchemaError, match=r"\$\.items uses 'pattern'"):
        structured.check_schema({"type": "array", "items": {"pattern": "a"}})


def test_bounds_are_inclusive():
    assert structured.validate(3, {"maximum": 3}) == []
    assert structured.validate(0, {"minimum": 0}) == []
    assert structured.validate("abc", {"maxLength": 3, "minLength": 3}) == []
    assert structured.validate([1], {"maxItems": 1, "minItems": 1}) == []


def test_a_section_outside_the_subset_is_refused_even_with_a_matching_digest():
    schema = {"type": "string", "pattern": "a"}
    manifest = {
        "structured_output": {"schema": schema, "schema_sha256": structured.schema_digest(schema)}
    }
    with pytest.raises(SchemaError, match="'pattern'"):
        structured.bundle_section(manifest)


@pytest.mark.parametrize("section", [{}, "x", {"schema": "x"}])
def test_a_section_without_a_schema_is_refused(section):
    with pytest.raises(SchemaError, match="carries no schema"):
        structured.bundle_section({"structured_output": section})


def test_targets_under_different_schemas_are_different_answers():
    a = read_row_target(row(1))
    b = read_row_target(row(1, schema={**SCHEMA, "title": "t"}))
    assert a != b and hash(a) != hash(b)
    respelled = read_row_target({**row(1), "target": {"age": 1.0, "name": "N1", "kind": "person"}})
    assert a == respelled and hash(a) == hash(respelled)


def test_the_manifest_carries_the_field_accuracy_value():
    target = read_row_target(row(3))
    record = score_structured([target], ['{"name": "N3", "age": 4, "kind": "person"}']).as_dict()
    assert record["field_accuracy"]["value"] == pytest.approx(2 / 3, abs=1e-6)
    assert record["field_accuracy"]["n"] == 3


def test_prepare_refuses_media_beside_a_schema(tmp_path):
    rows = [row(i, image="x.png") for i in range(20)]
    data = write_rows(tmp_path / "raw.jsonl", rows)
    with pytest.raises(PrepareError, match="'schema' and media"):
        prepare(
            PrepareRequest(
                data=data,
                output_dir=tmp_path / "o",
                context_length=512,
                base_model="google/gemma-4-E2B-it",
            )
        )


def test_verify_refuses_schema_rows_with_media(
    tmp_path, capsys, write_split, backends, monkeypatch
):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    from litetune.evaluate import Split

    monkeypatch.setattr(Split, "images", property(lambda self: ("a picture",)))
    _, manifest = _verify(tmp_path, capsys, write_split(rows))
    assert manifest["status"] == "failed_harness"
    assert any("give a 'schema' and media" in c["detail"] for c in manifest["checks"])


def test_the_constrained_replies_are_scored_without_their_reasoning(
    tmp_path, capsys, write_split, backends
):
    rows = [row(i) for i in range(4)]
    right = _answers(rows)
    candidate = _ConstrainableBackend(
        model=tmp_path / "model.litertlm",
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        free=tuple(right),
        held=tuple(f"<think>thinking</think>{t}" for t in right),
    )
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered")
    held = manifest["structured_output"]["constrained"]["candidate"]
    assert held["exact_match"]["value"] == 1.0


def test_a_bundle_request_for_a_structured_contract_takes_no_declarations(tmp_path):
    from litetune.bundle import BundleError, BundleRequest, Contract

    section = structured.bundle_section(_structured_manifest())
    contract = Contract(
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        established_against={"litert-lm": "0.20.0"},
        base_model="g",
        base_model_revision="r",
        structured_output=section,
    )
    (tmp_path / "d.json").write_text("[]", encoding="utf-8")
    base = {"output_dir": tmp_path / "o", "model": tmp_path / "m", "contract": contract}
    BundleRequest(**base, declarations=None)
    for extra in (
        {"declarations": tmp_path / "d.json"},
        {"declarations": None, "decision": {"name": "x"}},
    ):
        with pytest.raises(BundleError, match="no declarations or decision section"):
            BundleRequest(**base, **extra)
    # And the contract reads back what it wrote.
    assert Contract.read(contract.as_dict()).structured_output == section


def test_the_driver_main_sends_the_spec_schema_with_every_prompt(monkeypatch, tmp_path):
    from test_evaluate import _run_script

    seen: list[Any] = []

    def record(engine, runtime_rendered, index, prompt, out, *args, **kwargs):
        # picture, sampler, clip, lora, schema, thinking
        seen.append(args[4])
        out.write(json.dumps({"index": index, "text": "{}"}) + "\n")

    monkeypatch.setitem(_litertlm_script(), "score_one", record)
    for per_prompt in (False, True):
        seen.clear()
        _run_script(
            tmp_path,
            ["a", "b"],
            monkeypatch=monkeypatch,
            engine_per_prompt=per_prompt,
            extra={"response_schema": SCHEMA},
        )
        assert seen == [SCHEMA, SCHEMA]
    seen.clear()
    _run_script(tmp_path, ["a"], monkeypatch=monkeypatch)
    assert seen == [None]


def test_structured_rows_file_writes_the_plain_target(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows, wrong=1)), FakeBackend(texts=_answers(rows)))
    dump = tmp_path / "rows.jsonl"
    _verify(tmp_path, capsys, write_split(rows), "--dump-rows", str(dump))
    body = [json.loads(x) for x in dump.read_text().splitlines()]
    body = [r for r in body if "index" in r]
    assert body[1]["target"] == rows[1]["target"]
    assert [r["candidate"]["conforms"] for r in body] == [True] * 4
    assert [r["candidate"]["correct"] for r in body] == [False, True, True, True]


def test_a_schema_carrying_a_number_json_cannot_spell_is_refused():
    with pytest.raises(SchemaError, match="not finite"):
        structured.check_schema({"type": "number", "examples": [float("nan")]})


def test_agreement_compares_json_values_for_schema_rows(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(4)]
    right = _answers(rows)
    respaced = [json.dumps(json.loads(t), sort_keys=True, indent=1) for t in right]
    backends(FakeBackend(texts=respaced), FakeBackend(texts=right))
    _, manifest = _verify(tmp_path, capsys, write_split(rows))
    assert manifest["quality"]["agreement_with_reference"]["value"] == 1.0


# ---------------------------------------------------------------------------
# review round 3: the constrained run proves it held, or verify fails
# ---------------------------------------------------------------------------


# The reason verify gives for any constrained reply the schema does not accept,
# up to the first such reply; `k` of the 4 rows `_run_constrained` writes.
NOT_ACCEPTED = (
    "{k} of 4 constrained replies are not a JSON value the schema accepts (unterminated JSON "
    "included: litetune reads no finish reason, so a reply cut short -- at the cap of "
    "256 output tokens or otherwise -- cannot be told apart from one the constraint did not "
    "hold); the first: "
)


def _observed(manifest: dict, k: int) -> dict:
    """The constrained record of a run whose replies did not all hold: measured, k scored wrong,
    the status the unconstrained measurement's, and a failed check that did not decide it."""
    assert manifest["status"] == "passed"
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["available"] is True and constrained["applicable"] is True
    assert constrained["not_accepted"] == {"count": k, "of": 4}
    assert constrained["held_all"] is False
    assert constrained["candidate"]["schema_valid"]["value"] == (4 - k) / 4
    failed = [c for c in manifest["checks"] if c["name"] == "constrained run held the schema"]
    assert failed and failed[0]["outcome"] == "failed"
    return constrained


def _runtime_candidate(tmp_path, free, held, cls=None):
    return (cls or _ConstrainableBackend)(
        model=tmp_path / "model.litertlm",
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        free=tuple(free),
        held=tuple(held),
    )


def _run_constrained(tmp_path, capsys, write_split, backends, held, cls=None):
    rows = [row(i) for i in range(4)]
    right = _answers(rows)
    candidate = _runtime_candidate(tmp_path, right, held(right), cls)
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))
    return _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered")


def test_a_constrained_reply_the_schema_rejects_is_observed(
    tmp_path, capsys, write_split, backends
):
    code, manifest = _run_constrained(
        tmp_path, capsys, write_split, backends, lambda right: ['{"name": "x"}', *right[1:]]
    )
    assert code == 0
    reason = _observed(manifest, 1)["held"]
    assert reason.startswith(NOT_ACCEPTED.format(k=1))
    assert '\'{"name": "x"}\'' in reason


def test_an_empty_constrained_reply_is_observed(tmp_path, capsys, write_split, backends):
    code, manifest = _run_constrained(
        tmp_path, capsys, write_split, backends, lambda right: ["", *right[1:]]
    )
    assert code == 0
    assert _observed(manifest, 1)["held"].startswith(NOT_ACCEPTED.format(k=1))


def test_an_exception_in_the_constrained_run_keeps_its_traceback(
    tmp_path, capsys, write_split, backends
):
    @dataclass
    class _Raising(_ConstrainableBackend):
        def generate(self, prompts, events=None):
            if self.response_schema is not None:
                raise KeyError("llguidance")
            return super().generate(prompts, events)

    code, manifest = _run_constrained(
        tmp_path, capsys, write_split, backends, lambda right: right, cls=_Raising
    )
    assert manifest["status"] == "passed" and code == 0
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["reason"] == ("the constrained run did not complete: KeyError: 'llguidance'")
    assert "KeyError" in constrained["traceback"] and "generate" in constrained["traceback"]


def test_a_held_constrained_run_records_its_proof_and_agreement(
    tmp_path, capsys, write_split, backends
):
    code, manifest = _run_constrained(
        tmp_path,
        capsys,
        write_split,
        backends,
        # Compact, as llguidance leaves Qwen2.5's replies: the same values.
        lambda right: [json.dumps(json.loads(t), separators=(",", ":")) for t in right],
    )
    assert manifest["status"] == "passed" and code == 0
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["held"] == (
        "all 4 constrained replies were live and one JSON value the schema accepts"
    )
    assert constrained["agreement_with_reference"]["value"] == 1.0
    assert constrained["liveness"]["outcome"] == "passed"
    passed = [c for c in manifest["checks"] if c["name"] == "constrained run held the schema"]
    assert passed and passed[0]["outcome"] == "passed"
    assert "as JSON values" in manifest["quality"]["note"]


def test_a_prerendered_candidate_is_not_applicable(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(4)]
    candidate = _ConstrainableBackend(
        model=tmp_path / "model.litertlm",
        auto_provision=False,
        declared_prompt_mode=PromptMode.PRERENDERED,
        free=tuple(_answers(rows)),
    )
    backends(candidate, FakeBackend(texts=_answers(rows)))
    code, manifest = _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "prerendered")
    assert manifest["status"] == "passed"
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["applicable"] is False
    assert constrained["reason"].startswith("not applicable: the prompt mode is prerendered")


def test_a_text_split_keeps_its_agreement_note(tmp_path, capsys, write_split, backends):
    rows = [{"prompt": "p", "target": "a"}] * 4
    backends(FakeBackend(texts=["a"]), FakeBackend(texts=["a"]))
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--scorer", "exact-text")
    assert "comparable_form" in manifest["quality"]["note"]


@pytest.mark.parametrize("reader", ["prepare", "verify"])
def test_a_repeated_key_in_a_schema_row_is_refused(tmp_path, write_split, reader):
    line = '{"prompt": "p", "schema": {"type": "object", "type": "string"}, "target": "x"}'
    path = tmp_path / "rows.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    error = PrepareError if reader == "prepare" else DataError
    with pytest.raises(error, match="the key 'type' is given twice"):
        read_rows(path) if reader == "prepare" else load_split(path)


def test_a_repeated_key_outside_a_schema_row_is_refused_too(tmp_path):
    """It read as the last value, and a row with two targets trained one (CLI audit, 13)."""
    path = tmp_path / "rows.jsonl"
    path.write_text('{"prompt": "p", "target": "a", "target": "b"}\n', encoding="utf-8")
    with pytest.raises(PrepareError, match="the key 'target' is given twice"):
        read_rows(path)


def test_a_schema_field_that_is_not_a_json_schema_says_how_to_keep_it():
    with pytest.raises(ValueError) as caught:
        read_row_target({"prompt": "p", "schema": "CREATE TABLE t (a int)", "target": "x"})
    said = str(caught.value)
    assert "must be an object" in said
    assert "rename the field if it is not a JSON Schema" in said


@pytest.mark.parametrize(
    "contract_schema, said",
    [
        ({**SCHEMA, "title": "other"}, "carries sha256:"),
        (None, "carries none"),
    ],
)
def test_verify_refuses_a_contract_with_another_schema(
    tmp_path, capsys, write_split, backends, contract_schema, said
):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    contract = {
        "prompt_mode": "prerendered",
        "established_against": {"litert-lm": "0.20.0"},
        "base_model": "g",
        "base_model_revision": "r",
    }
    if contract_schema is not None:
        contract["structured_output"] = {
            "schema": contract_schema,
            "schema_sha256": structured.schema_digest(contract_schema),
        }
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(contract), encoding="utf-8")
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--contract", str(path))
    assert manifest["status"] == "failed_harness"
    assert any(said in c["detail"] for c in manifest["checks"])


def test_verify_takes_a_contract_with_the_same_schema(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    path = tmp_path / "contract.json"
    path.write_text(
        json.dumps(
            {
                "prompt_mode": "prerendered",
                "established_against": {"litert-lm": "0.20.0"},
                "base_model": "g",
                "base_model_revision": "r",
                "structured_output": {
                    "schema": SCHEMA,
                    "schema_sha256": structured.schema_digest(SCHEMA),
                },
            }
        ),
        encoding="utf-8",
    )
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--contract", str(path))
    assert manifest["status"] == "passed"


def test_a_contract_whose_schema_does_not_hash_to_its_digest_is_refused():
    from litetune.bundle import Contract, ContractError

    base = {
        "prompt_mode": "runtime_rendered",
        "established_against": {"litert-lm": "0.20.0"},
        "base_model": "g",
        "base_model_revision": "r",
    }
    edited = {
        "schema": {**SCHEMA, "title": "edited"},
        "schema_sha256": structured.schema_digest(SCHEMA),
    }
    with pytest.raises(ContractError, match="the schema hashes to"):
        Contract.read({**base, "structured_output": edited})
    with pytest.raises(ContractError, match="'pattern'"):
        Contract.read(
            {
                **base,
                "structured_output": {
                    "schema": {"pattern": "a"},
                    "schema_sha256": structured.schema_digest({"pattern": "a"}),
                },
            }
        )


def test_the_section_says_whether_the_constrained_run_applied():
    manifest = _structured_manifest(
        {"available": False, "applicable": False, "reason": "not applicable: onnx"}
    )
    section = structured.bundle_section(manifest)
    assert section is not None
    assert section["constrained_decoding"] == {
        "measured": False,
        "applicable": False,
        "reason": "not applicable: onnx",
    }


# ---------------------------------------------------------------------------
# which constrained failure is whose: litetune reads no finish reason (LiteRT-LM 0.20
# reports none; 0.21.0 ends a stream with one, conversation.py:44-67)
# ---------------------------------------------------------------------------


# A reply that runs on inside its value, long and repetitive: what a reply cut
# at the cap can look like, and also what a constraint that let go can write.
_RUNAWAY = '{"name": "N0", "tags": [' + ", ".join(['"again"'] * 400)


@pytest.mark.parametrize(
    "bad",
    [
        '{"name": "N0", "kind": "robot"}',  # complete, the schema rejects it
        "Sure! Here is the JSON",  # not JSON
        '{"name": "N0"',  # unfinished, short
        _RUNAWAY,  # unfinished, long and degenerate
        "",  # empty
    ],
    ids=["rejected", "not-json", "unfinished-short", "unfinished-long", "empty"],
)
def test_a_non_conforming_reply_of_any_length_is_observed(
    tmp_path, capsys, write_split, backends, bad
):
    """Nothing tells how a reply stopped, and either way it is what an application is handed:
    unterminated JSON under a schema constraint is an observed reply, scored as wrong (audit 2)."""
    code, manifest = _run_constrained(
        tmp_path, capsys, write_split, backends, lambda right: [bad, *right[1:]]
    )
    assert code == 0
    constrained = _observed(manifest, 1)
    # A runaway or an empty reply fails liveness too, which the same record says.
    assert constrained["held"].startswith(NOT_ACCEPTED.format(k=1) + repr(bad[:200]))
    assert constrained["candidate"]["exact_match"]["value"] == 0.75


def test_the_reason_counts_every_rejected_reply_and_quotes_the_first(
    tmp_path, capsys, write_split, backends
):
    code, manifest = _run_constrained(
        tmp_path,
        capsys,
        write_split,
        backends,
        lambda right: [right[0], "not json", _RUNAWAY, right[3]],
    )
    assert code == 0
    assert _observed(manifest, 2)["held"].startswith(NOT_ACCEPTED.format(k=2) + repr("not json"))


def test_a_rejected_reply_beside_one_that_fails_liveness_reports_both(
    tmp_path, capsys, write_split, backends
):
    looping = json.dumps({"name": " ".join(["N0"] * 60), "kind": "person", "age": 0})
    code, manifest = _run_constrained(
        tmp_path, capsys, write_split, backends, lambda right: [looping, "", *right[2:]]
    )
    assert code == 0
    held = _observed(manifest, 1)["held"]
    assert held.startswith(NOT_ACCEPTED.format(k=1) + repr(""))
    assert "; the constrained replies failed liveness: " in held


def test_conforming_replies_that_repeat_are_the_model_s_failure(
    tmp_path, capsys, write_split, backends
):
    looping = json.dumps({"name": " ".join(["N0"] * 60), "kind": "person", "age": 0})
    code, manifest = _run_constrained(
        tmp_path, capsys, write_split, backends, lambda right: [looping, *right[1:]]
    )
    # The model's, reported beside the unconstrained measurement; not the status.
    assert manifest["status"] == "passed" and code == 0
    reason = manifest["structured_output"]["constrained"]["held"]
    assert reason.startswith("the constrained replies failed liveness: no degenerate repetition")
    assert "finish reason" not in reason


def test_conforming_clean_replies_pass(tmp_path, capsys, write_split, backends):
    code, manifest = _run_constrained(
        tmp_path, capsys, write_split, backends, lambda right: list(right)
    )
    assert manifest["status"] == "passed" and code == 0
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["available"] is True
    assert constrained["candidate"]["exact_match"]["value"] == 1.0
    passed = [c for c in manifest["checks"] if c["name"] == "constrained run held the schema"]
    assert passed and passed[0]["outcome"] == "passed"


def _exited_after_writing(prompts, texts):
    """What `assemble_generations` makes of a script that wrote every row, then exited 1."""
    import subprocess

    from litetune.evaluate import assemble_generations

    proc = subprocess.CompletedProcess(["driver"], 1, stdout="", stderr="Segmentation fault")
    return assemble_generations(prompts, dict(enumerate(texts)), proc)


def _killed_after_writing(prompts, texts):
    """What `salvage_after_kill` makes of a split killed at its budget after every row."""
    from litetune.evaluate import salvage_after_kill

    return salvage_after_kill(
        prompts, dict(enumerate(texts)), {}, "", "no result after 60s on the cpu backend (timeout)"
    )


@pytest.mark.parametrize(
    "ended, said",
    [
        (_exited_after_writing, "exited 1 after writing them"),
        (_killed_after_writing, "was killed before it ended"),
    ],
    ids=["exited-non-zero", "timed-out"],
)
def test_a_constrained_run_that_did_not_end_cleanly_fails_the_harness(
    tmp_path, capsys, write_split, backends, ended, said
):
    """Every reply written and conforming, and the process still did not end
    cleanly: the run did not complete, whatever its replies say."""

    @dataclass
    class _Unfinished(_ConstrainableBackend):
        def generate(self, prompts, events=None):
            if self.response_schema is None:
                return super().generate(prompts, events)
            return ended(prompts, self.held)

    code, manifest = _run_constrained(
        tmp_path, capsys, write_split, backends, lambda right: list(right), cls=_Unfinished
    )
    assert manifest["status"] == "passed" and code == 0
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["available"] is False and constrained["applicable"] is True
    assert constrained["reason"].startswith(
        f"the constrained run did not complete: 4 of 4 replies came from a process that {said}"
    )
    failed = [c for c in manifest["checks"] if c["name"] == "constrained run held the schema"]
    assert failed and failed[0]["outcome"] == "could_not_check"


@pytest.mark.parametrize(
    "reply, check",
    [
        (
            json.dumps({"name": " ".join(["N0"] * 60), "kind": "person", "age": 0}),
            "no degenerate repetition",
        ),
        (json.dumps({"name": "N0<pad>", "kind": "person", "age": 0}), "no special-token leakage"),
    ],
)
def test_conforming_replies_that_fail_liveness_are_the_model_s_failure(
    tmp_path, capsys, write_split, backends, reply, check
):
    code, manifest = _run_constrained(
        tmp_path, capsys, write_split, backends, lambda right: [reply, *right[1:]]
    )
    assert manifest["status"] == "passed" and code == 0
    constrained = manifest["structured_output"]["constrained"]
    assert constrained["available"] is True
    assert constrained["held"].startswith(f"the constrained replies failed liveness: {check}")
    assert not any(
        c["name"] == "constrained run held the schema" and c["outcome"] == "passed"
        for c in manifest["checks"]
    )


def test_the_rows_file_carries_the_constrained_replies_of_a_failed_run(
    tmp_path, capsys, write_split, backends
):
    rows = [row(i) for i in range(4)]
    right = _answers(rows)
    candidate = _runtime_candidate(tmp_path, right, ['{"name": "N0"}', *right[1:]])
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))
    dump = tmp_path / "rows.jsonl"
    code, _ = _verify(
        tmp_path,
        capsys,
        write_split(rows),
        "--prompt-mode",
        "runtime_rendered",
        "--dump-rows",
        str(dump),
    )
    assert code == 0
    body = [json.loads(x) for x in dump.read_text().splitlines()]
    body = [r for r in body if "index" in r]
    assert body[0]["constrained"]["text"] == '{"name": "N0"}'
    assert body[0]["constrained"]["conforms"] is False


def test_a_repeated_key_is_found_when_the_schema_key_is_escaped(tmp_path):
    line = '{"prompt": "p", "sch\\u0065ma": {"type": "object", "type": "string"}, "target": "x"}'
    path = tmp_path / "rows.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(PrepareError, match="the key 'type' is given twice"):
        read_rows(path)


def test_a_contract_with_a_repeated_key_is_refused(tmp_path, capsys, write_split, backends):
    rows = [row(i) for i in range(4)]
    backends(FakeBackend(texts=_answers(rows)), FakeBackend(texts=_answers(rows)))
    path = tmp_path / "contract.json"
    path.write_text(
        '{"prompt_mode": "prerendered", "prompt_mode": "runtime_rendered", '
        '"established_against": {"litert-lm": "0.20.0"}, "base_model": "g", '
        '"base_model_revision": "r"}',
        encoding="utf-8",
    )
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--contract", str(path))
    assert manifest["status"] == "failed_harness"
    assert any("'prompt_mode' is given twice" in c["detail"] for c in manifest["checks"])


@pytest.mark.parametrize(
    "constrained, said",
    [
        ({"available": False, "applicable": True, "reason": "r"}, "could not check — r"),
        (
            {"available": False, "applicable": False, "reason": "not applicable: r"},
            "not applicable — r",
        ),
        ({"available": False, "reason": "r"}, "not measured — r"),
    ],
)
def test_the_summary_tells_failed_from_not_applicable_from_unrecorded(constrained, said):
    from litetune.cli import summarise

    manifest = {"status": "passed", "structured_output": {"constrained": constrained}}
    assert f"constrained to the schema: {said}" in "\n".join(summarise(manifest))


def test_the_rename_hint_is_given_only_for_a_schema_that_is_not_one():
    with pytest.raises(ValueError) as rejected:
        read_row_target({**row(1), "target": {"name": "N1", "kind": "robot"}})
    assert "rename the field" not in str(rejected.value)
    with pytest.raises(ValueError) as not_a_schema:
        read_row_target({"prompt": "p", "schema": {"tables": []}, "target": "x"})
    assert "rename the field" in str(not_a_schema.value)


def test_a_held_out_schema_row_without_a_target_gets_the_hint(write_split):
    with pytest.raises(DataError, match="rename the field"):
        load_split(write_split([{"prompt": "x", "schema": "CREATE TABLE t (a int)"}]))


def test_verify_refuses_plain_rows_against_a_contract_with_a_schema(
    tmp_path, capsys, write_split, backends
):
    rows = [{"prompt": "p", "target": "a"}] * 4
    backends(FakeBackend(texts=["a"]), FakeBackend(texts=["a"]))
    path = tmp_path / "contract.json"
    path.write_text(
        json.dumps(
            {
                "prompt_mode": "prerendered",
                "established_against": {"litert-lm": "0.20.0"},
                "base_model": "g",
                "base_model_revision": "r",
                "structured_output": {
                    "schema": SCHEMA,
                    "schema_sha256": structured.schema_digest(SCHEMA),
                },
            }
        ),
        encoding="utf-8",
    )
    _, manifest = _verify(
        tmp_path, capsys, write_split(rows), "--contract", str(path), "--scorer", "exact-text"
    )
    assert manifest["status"] == "failed_harness"
    assert any("and the held-out rows give none" in c["detail"] for c in manifest["checks"])


def test_the_constrained_run_is_sent_as_the_unconstrained_one_but_capped(
    tmp_path, capsys, write_split, backends
):
    """The schema and a cap from the data are the only differences (audit 2): a reply held
    to a schema can run on inside a value to the runtime's limit, and no valid reply meets
    the cap."""
    rows = [row(i) for i in range(4)]
    right = _answers(rows)
    runs: list[Any] = []

    @dataclass
    class _Recording(_ConstrainableBackend):
        def generate(self, prompts, events=None):
            runs.append(replace(self, response_schema=None))
            return super().generate(prompts, events)

    candidate = _runtime_candidate(tmp_path, right, right, cls=_Recording)
    backends(candidate, FakeBackend(texts=right, prompt_mode=PromptMode.RUNTIME_RENDERED))
    code, _ = _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered")
    assert code == 0
    unconstrained, constrained = runs
    assert unconstrained.max_output_tokens is None
    cap = constrained.max_output_tokens
    assert constrained == replace(unconstrained, max_output_tokens=cap)
    assert cap == constrained_token_cap(
        [read_row_target(r) for r in rows], [json.dumps(json.loads(t)) for t in right]
    )


SCHEMA_ANY: dict[str, Any] = {"type": "object", "properties": {"name": {"type": "string"}}}


def test_the_constrained_cap_leaves_every_valid_reply_room():
    from litetune.evaluate import DEFAULT_MAX_TOKENS

    short = StructuredTarget({"name": "N"}, SCHEMA_ANY)
    # Never below the reference's own decode limit.
    assert constrained_token_cap([short], ["{}"]) == DEFAULT_MAX_TOKENS
    long_value = StructuredTarget({"name": "N" * 400}, SCHEMA_ANY)
    rendered = render({"name": "N" * 400}, SCHEMA_ANY)
    assert constrained_token_cap([short, long_value], []) == 4 * len(rendered) + 16
    # Bytes, not characters: a token may hold one byte of a character.
    wide = StructuredTarget({"name": "é" * 100}, SCHEMA_ANY)
    assert (
        constrained_token_cap([wide], []) == 4 * len(render(wide.value, SCHEMA_ANY).encode()) + 16
    )
    # A reference reply longer than every target counts too.
    assert constrained_token_cap([short], ["x" * 300]) == 4 * 300 + 16
