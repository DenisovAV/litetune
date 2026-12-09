"""Structured output: rows that give a JSON Schema and a JSON target.

The task is named by the rows (`schema`), scored by `json-schema`, measured a
second time with the reply constrained to the schema, and shipped with the
schema in the bundle's contract. Each stage is driven here the way a user
drives it, with only the model faked.
"""

from __future__ import annotations

import json
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend
from test_lora_bundle import bundle, generative, measured

from litetune import lora, structured, tune
from litetune import verify as verify_module
from litetune.cli import main
from litetune.evaluate import DataError, Generation, LiteRtLmBackend, _litertlm_script, load_split
from litetune.metrics import ToolCall, read_row_target, score_structured
from litetune.prepare import PrepareError, PrepareRequest, prepare, read_rows
from litetune.prompt_mode import PromptMode
from litetune.structured import SchemaError, StructuredTarget
from litetune.verify import BackendPair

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
        '{"name": "Rex", "tags": ["a"], "kind": "pet", "extra": 1}'
    )
    nested = {
        "type": "object",
        "properties": {"items": {"type": "array", "items": {"properties": {"b": {}, "a": {}}}}},
    }
    assert structured.render({"items": [{"a": 1, "b": "é"}]}, nested) == (
        '{"items": [{"b": "é", "a": 1}]}'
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


def test_prepare_renders_the_target_and_carries_the_schema_into_the_split(tmp_path):
    data = write_rows(tmp_path / "raw.jsonl", [row(i) for i in range(40)])
    result = prepare(PrepareRequest(data=data, output_dir=tmp_path / "out", context_length=512))
    # No tokenizer was given, so the lengths are unchecked; the split is written.
    assert (tmp_path / "out" / "train.jsonl").exists()

    record = result.as_dict()
    assert record["structured_output"] == {
        "schema_sha256": structured.schema_digest(SCHEMA),
        "scorer": "json-schema",
    }
    scoreability = [c for c in record["checks"]["checks"] if "score" in c["name"]][0]
    assert "scored whole and field by field" in scoreability["detail"]

    first = json.loads((tmp_path / "out" / "heldout.jsonl").read_text().splitlines()[0])
    assert first["schema"] == SCHEMA
    assert first["completion"] == structured.render(first["target"], SCHEMA)
    assert list(json.loads(first["completion"])) == ["name", "age", "kind"]

    # `tune` reads the split back through the same reader: the completion
    # prepare wrote is the one spelling a schema row may carry.
    again = read_rows(tmp_path / "out" / "train.jsonl")
    assert all(isinstance(r.target, StructuredTarget) for r in again)
    assert all(r.completion == structured.render(r.target.value, SCHEMA) for r in again)


def test_a_completion_that_is_not_the_target_s_spelling_is_refused(tmp_path):
    given = row(1, completion='{"name":"N1","age":1,"kind":"person"}')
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
    rows = [{"prompt": "p", "target": "a"}] * 4
    backends(FakeBackend(texts=["a"]), FakeBackend(texts=["a"]))
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--scorer", "json-schema")
    assert manifest["status"] == "failed_harness"
    assert any("no held-out row gives a 'schema'" in c["detail"] for c in manifest["checks"])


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
    # Never gated: the verdict is the unconstrained one.
    gates = {g["name"]: g for g in manifest.get("gates", [])}
    assert all("constrained" not in name for name in gates)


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
    _, manifest = _verify(tmp_path, capsys, write_split(rows), "--prompt-mode", "runtime_rendered")
    assert manifest["status"] == "passed"
    constrained = manifest["structured_output"]["constrained"]
    assert constrained == {
        "available": False,
        "reason": "4 of 4 constrained generations failed, the first: RuntimeError: no llguidance",
    }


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

    def send_message_async(self, prompt, **kwargs):
        # The binding's own check (`conversation.py:506-516` at 0.20.0).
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
    assert constrained.sent == [{"response_format": module.ResponseFormat(SCHEMA)}]
    # Every other row is sent as it always was.
    assert "constrained_decoding_config" not in free.kwargs
    assert free.sent == [{}]
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [r["text"] for r in rows] == ['{"a": 1}', '{"a": 1}']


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
    for schema in (None, SCHEMA):
        LiteRtLmBackend(
            model=tmp_path / "m.litertlm",
            auto_provision=False,
            declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
            response_schema=schema,
        ).generate(["p"])
    assert "response_schema" not in specs[0]
    assert specs[1]["response_schema"] == SCHEMA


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
    }
    unmeasured = structured.bundle_section(
        _structured_manifest({"available": False, "reason": "why"})
    )
    assert unmeasured is not None
    assert unmeasured["constrained_decoding"] == {"measured": False, "reason": "why"}
    assert structured.bundle_section({"status": "passed"}) is None


def test_a_schema_edited_after_verify_is_refused():
    manifest = _structured_manifest()
    manifest["structured_output"]["schema"] = {**SCHEMA, "title": "edited"}
    with pytest.raises(SchemaError, match="edited after verify wrote it"):
        structured.bundle_section(manifest)


def _bundle_argv(tmp_path: Path, manifest: dict[str, Any], *extra: str) -> list[str]:
    path = tmp_path / "verify.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "m.litertlm").write_text("{}", encoding="utf-8")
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
    assert contract["structured_output"]["schema_sha256"] == structured.schema_digest(SCHEMA)
    assert contract["declarations_sha256"] is None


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
    assert section["constrained_decoding"]["measured"] is False


def test_a_lora_copy_refuses_an_edited_schema(tmp_path):
    lora_file, base_artifact, manifest = measured(tmp_path, "passed")
    manifest = generative(manifest)
    manifest["structured_output"] = {
        "schema": {**SCHEMA, "title": "edited"},
        "schema_sha256": structured.schema_digest(SCHEMA),
    }
    result, _ = bundle(base_artifact, lora_file, manifest, tmp_path / "out")
    assert result.artifact is None
    assert "edited after verify wrote it" in result.checks.checks[0].detail
