"""Structured output: rows whose answer is a JSON value that a JSON Schema describes.

**The task is named by the data.** A row is `{"prompt", "schema", "target"}`:
`schema` is a JSON Schema and `target` a JSON value it accepts. A `target`
object alone could not name this task, because an object with a `name` has
always been a tool call (`metrics.read_target`), and an extracted record may
well have a field called `name`. So the `schema` field is what says "this is
structured output", on every row, and the row carries its contract with it
through `prepare`, the held-out split and `verify`, whichever path `--data`
names.

**One schema per split.** A bundle states one contract for the application to
hold the model to, so rows that give different schemas are refused rather than
merged.

**The subset is the application's.** flutter_edge_ai's `ResponseFormat.jsonSchema`
(2.9.6, lib/src/structured/response_format.dart, `dialect`) takes `type`,
`properties`, `required`, `additionalProperties: false`, `items`, `enum`,
`const`, `minItems`/`maxItems`, `minLength`/`maxLength`, `minimum`/`maximum` and
the annotations `title`, `description` and `examples`, and a model refuses a
session for any other keyword, naming it. litetune takes the same keywords, and
`$schema` and `$comment` beside them, which describe a schema without changing
what it accepts; anything else is refused with the keyword named. `app_schema`
writes the form the package takes them in. The validator below implements that set and
nothing more, which is why litetune does not depend on a general JSON Schema
library.

**One spelling of the answer.** The supervised text is rendered from `target`:
no space after a comma or a colon, UTF-8 left as UTF-8, and every object's keys
in the order its schema's `properties` lists them, then any others in the order
the target gives them. One order for every row, so the model learns one, and it
is the order the schema itself declares. Compact, because LiteRT-LM 0.21 hands
llguidance the vocabulary without mapping ByteLevel's `Ġ` to a space, so on
Qwen2.5, Qwen3 and LFM2.5 no token the constraint sees contains one, and JSON
needs none between its tokens. After `{"name":`, for a field of type
`["string", "null"]`, only a quote or `null` may follow, and a model trained to
write `": "` picks `null` (#233). This settles the separators only: on such a
tokenizer an `enum` or `const` value or a property name that needs a
space still cannot be completed under the constraint. Up to 0.13.3 the
text had `json.dumps`'s default separators (`SPACED`): `prepare` and `tune`
refuse such a completion, and a checkpoint trained on one is still described as
what it is (`answer_rule`).

A leaf module: it imports nothing from litetune, so `metrics`, `prepare` and
`evaluate` can all import it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

SCORER = "json-schema"

TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")

# Keywords that constrain a value, and the ones that only describe it.
_CONSTRAINTS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
    }
)
_ANNOTATIONS = frozenset({"$schema", "$comment", "title", "description", "examples"})
SUPPORTED = (
    "type, properties, required, additionalProperties (false only), items, enum, const, "
    "minItems, maxItems, minLength, maxLength, minimum, maximum, and the annotations "
    "title, description, examples, $schema and $comment"
)
SUBSET_SOURCE = (
    "the keyword set of flutter_edge_ai's ResponseFormat.jsonSchema, which litetune takes"
)
# How deep a value may nest. The validator and the canonical form recurse, and
# Python's reader takes nesting far deeper than its own recursion limit, so a
# degenerate generation could otherwise raise instead of scoring as one wrong
# answer. A bound litetune chose, not one a schema or the runtime states.
MAX_DEPTH = 64


# Said with every refusal of a row's schema: before structured output a
# `schema` column was a field like any other, and a dataset may carry one that
# is not a JSON Schema at all (a text-to-SQL row's `CREATE TABLE ...`).
RESERVED = (
    "A 'schema' field marks a structured-output row since litetune added that task; rename "
    "the field if it is not a JSON Schema"
)


class SchemaError(ValueError):
    """A schema outside the supported subset, or a value it does not accept."""


@dataclass(frozen=True, eq=False)
class StructuredTarget:
    """A held-out answer that is a JSON value, with the schema it was written against.

    `schema_sha256` is derived, never passed, as `metrics.ToolCall.raw` is: one
    supplied beside the schema could disagree with it. `read_structured` is the
    reader that also checks the schema and the value.
    """

    value: Any
    schema: Mapping[str, Any]
    schema_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_sha256", schema_digest(self.schema))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StructuredTarget):
            return NotImplemented
        return self.schema_sha256 == other.schema_sha256 and canonical(self.value) == canonical(
            other.value
        )

    def __hash__(self) -> int:
        return hash((self.schema_sha256, canonical(self.value)))


# ---------------------------------------------------------------------------
# The schema
# ---------------------------------------------------------------------------


def check_schema(schema: Any, where: str = "$") -> None:
    """Refuse a schema outside the supported subset, naming where. Raises `SchemaError`."""
    if not isinstance(schema, dict):
        raise SchemaError(f"the schema at {where} must be an object, got {_short(schema)}")
    if where == "$":
        # Python's reader takes `NaN` and `Infinity`, which JSON has no spelling
        # for (RFC 8259, 6); a schema carrying one has no text to digest or ship.
        try:
            json.dumps(schema, allow_nan=False)
        except ValueError as exc:
            raise SchemaError(f"the schema carries a number that is not finite ({exc})") from exc
        if depth(schema) > MAX_DEPTH:
            raise SchemaError(f"the schema nests deeper than {MAX_DEPTH} levels")
    for key in schema:
        if key not in _CONSTRAINTS and key not in _ANNOTATIONS:
            raise SchemaError(
                f"the schema at {where} uses {key!r}, which is outside {SUBSET_SOURCE}: "
                f"{SUPPORTED}"
            )
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not kinds or any(kind not in TYPES for kind in kinds) or len(set(kinds)) != len(kinds):
            raise SchemaError(
                f"the schema at {where} gives type {json.dumps(schema['type'])}; a type is one "
                f"of {', '.join(TYPES)}, or a list of distinct ones"
            )
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise SchemaError(f"'properties' at {where} must be an object")
    for name, sub in properties.items():
        check_schema(sub, f"{where}.properties.{name}")
    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            raise SchemaError(f"'required' at {where} must be a list of property names")
        if len(set(required)) != len(required):
            raise SchemaError(f"'required' at {where} names a property twice")
        missing = [r for r in required if r not in properties]
        if missing and schema.get("additionalProperties") is False:
            raise SchemaError(
                f"'required' at {where} names {missing}, which 'properties' does not declare "
                "while additionalProperties is false; no value satisfies both"
            )
    if "additionalProperties" in schema and schema["additionalProperties"] is not False:
        raise SchemaError(
            f"'additionalProperties' at {where} is {json.dumps(schema['additionalProperties'])}; "
            f"{SUBSET_SOURCE} takes only false"
        )
    if "items" in schema:
        check_schema(schema["items"], f"{where}.items")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise SchemaError(f"'enum' at {where} must be a non-empty list")
    for key in ("minItems", "maxItems", "minLength", "maxLength"):
        if key in schema and not _count(schema[key]):
            raise SchemaError(f"{key!r} at {where} must be a non-negative integer")
    for key in ("minimum", "maximum"):
        if key in schema and not _number(schema[key]):
            raise SchemaError(f"{key!r} at {where} must be a number")
    for low, high in (("minItems", "maxItems"), ("minLength", "maxLength"), ("minimum", "maximum")):
        if low in schema and high in schema and schema[low] > schema[high]:
            raise SchemaError(f"{low} at {where} is above {high}; no value satisfies both")


# `flutter_edge_ai` 2.9.6's `_maxDepth` (lib/src/structured/response_format.dart): how many
# subschemas deep, the root the first.
_APP_DEPTH = 32
_APP_TAKES = "flutter_edge_ai's ResponseFormat.jsonSchema takes"


def app_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """A schema `ResponseFormat.jsonSchema` takes that accepts exactly the values `schema` does.

    `schema` is one `check_schema` accepted. flutter_edge_ai 2.9.6
    (lib/src/structured/response_format.dart) takes a narrower form of the same keywords:
    `type` one name and given at the root, `required` names among `properties`, `enum` values
    distinct, `$schema` and `$comment` outside its dialect. Each is rewritten where another
    spelling says the same thing; the rest raises `SchemaError`, naming the key, where, and a
    form it takes. Nothing is refused by it: `schema_note` says it.
    """
    return _app_schema(schema, "$", 1)


def schema_note(schema: Mapping[str, Any]) -> str | None:
    """What a runtime or an application takes that `schema` is not; `None` when it has both.

    Said, never refused: the model is trained on the schema as the rows give it.
    """
    if found := _past_double(schema, "$"):
        # LiteRT-LM 0.21.0, sent 10**400 as a maximum, in `examples` or as a title on
        # 2027-01-01: "Failed to create LLGuidance constraint: number out of range".
        return (
            "LiteRT-LM 0.21.0 holds a reply to a schema whose numbers a double can hold, and "
            f"{found} carries a larger one"
        )
    try:
        app_schema(schema)
    except SchemaError as exc:
        return str(exc)
    return None


def with_app_schema(section: Mapping[str, Any]) -> dict[str, Any]:
    """A contract's `structured_output` section, with `app_schema` where it says another text.

    `schema` and `schema_sha256` stay what the model was trained and measured with. A schema
    the application takes as it is, or has no form of, leaves the section as it was.
    """
    out = dict(section)
    try:
        form = app_schema(section["schema"])
    except SchemaError:
        return out
    return (
        out
        if schema_digest(form) == schema_digest(section["schema"])
        else {**out, "app_schema": form}
    )


def _past_double(schema: Mapping[str, Any], where: str) -> str | None:
    """Where `schema` first carries a number past a double's range: the key and its path.

    An annotation counts: the runtime reads the whole schema as JSON.
    """
    for key, value in schema.items():
        if key == "properties":
            for name, sub in value.items():
                if found := _past_double(sub, f"{where}.properties.{name}"):
                    return found
        elif key == "items":
            if found := _past_double(value, f"{where}.items"):
                return found
        elif _beyond_double(value):
            return f"{key!r} at {where}"
    return None


def _app_schema(schema: Mapping[str, Any], where: str, level: int) -> dict[str, Any]:
    if level > _APP_DEPTH:
        raise SchemaError(
            f"{_APP_TAKES} up to {_APP_DEPTH} nested subschemas, and this schema goes deeper, at "
            f"{where}; for an app on flutter_edge_ai, a flatter schema is one it takes"
        )
    for key, value in schema.items():
        if key in _CONSTRAINTS - {"properties", "items"} and _rounded(value):
            raise SchemaError(
                f"flutter_edge_ai's ResponseFormat.jsonSchema compares integers exactly below "
                f"2^53, and {key!r} at {where} carries a larger one; for an app on "
                "flutter_edge_ai, write such a value as a string"
            )
    out = {
        key: value
        for key, value in schema.items()
        if key not in ("$schema", "$comment")
        # The package copies an annotation and reads no number in it, but one past a double's
        # range is not a number it takes.
        and not (key in _ANNOTATIONS and _beyond_double(value))
    }
    # The values a `const` or an `enum` leaves are a finite list, so their type is read off them.
    listed: list[Any] | None = None
    if "const" in schema:
        listed = [schema["const"]]
    if "enum" in schema:
        by_text: dict[str, Any] = {}
        for value in schema["enum"]:
            by_text.setdefault(canonical(value), value)
        distinct = list(by_text.values())
        if isinstance(schema.get("type"), list):
            # Where none is of the types, no value conforms, and all of them beside one of the
            # types say that too.
            distinct = [v for v in distinct if _of_types(v, schema["type"])] or distinct
        out["enum"] = distinct
        listed = distinct if listed is None else listed
    kind = _app_type(schema, listed, where)
    if kind is None:
        out.pop("type", None)
    elif "type" in schema:
        out["type"] = kind
    else:
        out = {"type": kind, **out}
    if "properties" in schema or schema.get("required"):
        properties = {
            name: _app_schema(sub, f"{where}.properties.{name}", level + 1)
            for name, sub in schema.get("properties", {}).items()
        }
        undeclared = [name for name in schema.get("required", ()) if name not in properties]
        if len(undeclared) > 1:
            # The answers give these in each target's own order (`_ordered`); LiteRT-LM 0.21.0
            # holds a reply to the order of `required` (llguidance 1.9.1, `gen_json_object`).
            raise SchemaError(
                f"{_APP_TAKES} 'required' names that 'properties' lists, and at {where} it "
                f"lists none of {json.dumps(undeclared)}; for an app on flutter_edge_ai, list "
                "them there in the order the answers give them"
            )
        for name in undeclared:
            properties[name] = _app_schema({}, f"{where}.properties.{name}", level + 1)
        out["properties"] = properties
    if "items" in schema:
        out["items"] = _app_schema(schema["items"], f"{where}.items", level + 1)
    return out


def _app_type(schema: Mapping[str, Any], listed: list[Any] | None, where: str) -> str | None:
    """The one `type` name that says what `schema`'s type does; `None` where none is needed."""
    given = schema.get("type")
    if isinstance(given, str):
        return given
    if given is None:
        if where != "$":
            return None
        if listed is not None and (kind := _common_type(listed)) is not None:
            return kind
        raise SchemaError(
            f"{_APP_TAKES} a schema whose root names its 'type', and this one gives none at $; "
            "for an app on flutter_edge_ai, name there the one type the answers have"
        )
    # An integer is a number, so the two together are `number`.
    kinds = [kind for kind in given if not (kind == "integer" and "number" in given)]
    if len(kinds) == 1:
        return str(kinds[0])
    if listed is not None:
        if not any(_of_types(value, kinds) for value in listed):
            # No value conforms, whichever of the types is named.
            return str(kinds[0])
        if (kind := _common_type(listed)) is not None:
            return kind
        if where != "$":
            return None
    if where != "$" and set(kinds) >= set(TYPES) - {"integer"}:
        return None
    raise SchemaError(
        f"{_APP_TAKES} one name as a 'type', and 'type' at {where} is the list "
        f"{json.dumps(given)}; for an app on flutter_edge_ai, name one type"
        + (
            ""
            if where == "$"
            else ", and leave a property whose value may be absent out of 'required'"
        )
    )


def _common_type(values: Iterable[Any]) -> str | None:
    """The narrowest type name every value is of, or `None`."""
    found = list(values)
    for kind in ("null", "boolean", "string", "array", "object", "integer", "number"):
        if all(_is_type(value, kind) for value in found):
            return kind
    return None


def _of_types(value: Any, kinds: Iterable[str]) -> bool:
    return any(_is_type(value, kind) for kind in kinds)


def _numbers(value: Any) -> Iterator[int | float]:
    """Every number in a JSON value, booleans not among them."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, int | float) and not isinstance(item, bool):
            yield item


def _beyond_double(value: Any) -> bool:
    """Whether `value` holds an integer past a double's range, which Dart reads as infinite."""
    for number in _numbers(value):
        try:
            float(number)
        except OverflowError:
            return True
    return False


def _rounded(value: Any) -> bool:
    """Whether `value` holds an integral number an application may read as its neighbour.

    Dart's `jsonDecode` gives a double for an integer outside int64, and on the web for every
    one, where 2^53 + 1 reads as 2^53.
    """
    return any(abs(n) >= 2**53 and n == int(n) for n in _numbers(value))


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _number(value: Any) -> bool:
    # An int is never converted: past about 309 digits `float(int)` overflows.
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def schema_digest(schema: Mapping[str, Any]) -> str:
    """The schema's digest, over its text with key order kept.

    Not sorted: the order of `properties` is the order the answer is rendered
    in, so two schemas that differ only there train two different spellings.
    """
    text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def _is_type(value: Any, kind: str) -> bool:
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "null":
        return value is None
    if kind == "integer":
        if isinstance(value, bool):
            return False
        return isinstance(value, int) or (_number(value) and float(value).is_integer())
    return _number(value)  # number


def validate(value: Any, schema: Mapping[str, Any], where: str = "$") -> list[str]:
    """Every way `value` breaks `schema`, each naming the JSON path; empty when it conforms.

    `schema` is one `check_schema` accepted. `1.0` is an integer (JSON Schema
    2020-12, validation 6.1.1), and `enum` and `const` compare numbers by value
    (core 4.2.2).
    """
    errors: list[str] = []
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(value, kind) for kind in kinds):
            return [f"{where}: expected {' or '.join(kinds)}, got {_kind(value)}"]
    if "const" in schema and not same_json(value, schema["const"]):
        errors.append(f"{where}: expected {json.dumps(schema['const'])}")
    if "enum" in schema and not any(same_json(value, option) for option in schema["enum"]):
        errors.append(f"{where}: {_short(value)} is not one of the enum's values")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                errors.append(f"{where}: missing required property {name!r}")
        for name, item in value.items():
            if name in properties:
                errors.extend(validate(item, properties[name], f"{where}.{name}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{where}: property {name!r} is not declared")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{where}: {len(value)} items, fewer than {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{where}: {len(value)} items, more than {schema['maxItems']}")
        if "items" in schema:
            for i, item in enumerate(value):
                errors.extend(validate(item, schema["items"], f"{where}[{i}]"))
    if isinstance(value, str):
        # Code points, as JSON Schema counts a string's length (validation 6.3.1).
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{where}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{where}: longer than {schema['maxLength']} characters")
    if _number(value):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{where}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{where}: {value} is above the maximum {schema['maximum']}")
    return errors


def _kind(value: Any) -> str:
    for kind in ("null", "boolean", "string", "array", "object", "integer", "number"):
        if _is_type(value, kind):
            return kind
    return type(value).__name__


def _short(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 60 else text[:57] + "..."


def _normal(value: Any) -> Any:
    """`value` with every integral float an int, so `1.0` and `1` are one value."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, list):
        return [_normal(v) for v in value]
    if isinstance(value, dict):
        return {k: _normal(v) for k, v in value.items()}
    return value


def canonical(value: Any) -> str:
    """One text per JSON value: keys sorted, integral numbers as integers, no spaces.

    Two answers are the same answer when their canonical texts are equal: key
    order and `1.0` against `1` are spelling, not content. A string's
    whitespace is content.
    """
    return json.dumps(_normal(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def same_json(a: Any, b: Any) -> bool:
    return canonical(a) == canonical(b)


def _ordered(value: Any, schema: Mapping[str, Any] | None) -> Any:
    kinds = (schema or {}).get("type")
    kinds = kinds if isinstance(kinds, list) else [kinds]
    if isinstance(value, float) and value.is_integer() and "integer" in kinds:
        # One spelling: `3.0` and `3` are one integer, and it is written `3`.
        return int(value)
    if isinstance(value, dict):
        properties = (schema or {}).get("properties", {})
        keys = [k for k in properties if k in value] + [k for k in value if k not in properties]
        return {k: _ordered(value[k], properties.get(k)) for k in keys}
    if isinstance(value, list):
        items = (schema or {}).get("items")
        return [_ordered(v, items) for v in value]
    return value


# How a structured-output completion is spelled, as `prepare.json`, `litetune.json` and
# the verify manifest record it.
COMPACT = "compact"
SPACED = "spaced"


def render_spaced(value: Any, schema: Mapping[str, Any]) -> str:
    """`value` as `prepare` wrote it up to 0.13.3, to recognise a split it made."""
    return json.dumps(_ordered(value, schema), ensure_ascii=False)


def render(value: Any, schema: Mapping[str, Any]) -> str:
    """The supervised text for `value`: see the module docstring, "One spelling"."""
    return json.dumps(_ordered(value, schema), ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


class _Repeated(ValueError):
    pass


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise _Repeated(key)
        seen[key] = value
    return seen


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} overflows a double")
    return value


def depth(value: Any) -> int:
    """How deep `value` nests, counted without recursion."""
    deepest, stack = 0, [(value, 1)]
    while stack:
        item, level = stack.pop()
        if isinstance(item, dict | list):
            deepest = max(deepest, level)
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, level + 1) for child in children)
    return deepest


def parse_json(text: str) -> tuple[bool, Any]:
    """`(True, value)` when `text` is exactly one JSON value, else `(False, None)`.

    Strict: surrounding whitespace is the only thing forgiven. A repeated key
    is not one value -- RFC 8259, 4, leaves which one counts to the reader, so
    two applications could read two answers. `NaN`, `Infinity` and a number
    that overflows a double are not JSON numbers (RFC 8259, 6), though Python's
    reader takes them. A value nested deeper than `MAX_DEPTH` is refused too.
    """
    try:
        value = json.loads(
            text,
            object_pairs_hook=_no_repeats,
            parse_constant=_no_constant,
            parse_float=_finite,
        )
    except (ValueError, RecursionError):
        return False, None
    if depth(value) > MAX_DEPTH:
        return False, None
    return True, value


def loads_strict(text: str) -> Any:
    """`json.loads`, refusing a key given twice in one object, at any depth.

    For a file that states a contract (a bundle's `contract.json`): RFC 8259,
    4 leaves which of two values counts to the reader. Raises `ValueError`
    naming the key.
    """
    try:
        return json.loads(text, object_pairs_hook=_no_repeats)
    except _Repeated as exc:
        raise ValueError(
            f"the key {str(exc)!r} is given twice in one object; JSON leaves which one counts "
            "to the reader (RFC 8259, 4)"
        ) from exc


def repeated_key(line: str) -> str | None:
    """A key a structured-output row gives twice in one object, or `None`.

    A row is read with Python's reader, which keeps the last of two values for
    one key; RFC 8259, 4 leaves that to the reader, so a schema or a target
    with a repeated key could be another contract to another reader. Asked of
    every row `prepare` reads, and of a held-out row that names a `schema`.
    """
    try:
        json.loads(line, object_pairs_hook=_no_repeats)
    except _Repeated as exc:
        return str(exc)
    except ValueError:
        return None
    return None


def read_structured(schema: Any, target: Any) -> StructuredTarget:
    """A row's schema and target, checked. Raises `SchemaError`.

    `target` is the row's value, `null` included: `null` is an answer a schema
    may accept. Whether a row gives a target at all is the caller's question.
    """
    check_schema(schema)
    if depth(target) > MAX_DEPTH:
        raise SchemaError(f"the target nests deeper than {MAX_DEPTH} levels")
    try:
        json.dumps(target, allow_nan=False)
    except ValueError as exc:
        raise SchemaError(
            f"the target carries a number that is not finite ({exc}); RFC 8259, 6 has no "
            "spelling for it, and the answer could never be read back"
        ) from exc
    errors = validate(target, schema)
    if errors:
        raise SchemaError(
            "the target does not conform to the row's schema: "
            + "; ".join(errors[:3])
            + (f" (and {len(errors) - 3} more)" if len(errors) > 3 else "")
            + ". A model cannot be trained toward an answer its contract rejects"
        )
    return StructuredTarget(value=target, schema=schema)


def one_schema(targets: Iterable[Any]) -> StructuredTarget | None:
    """The one schema these structured targets share (as a target carrying it), or `None`.

    Raises `SchemaError` when the structured targets name more than one schema,
    or when structured targets sit beside targets of another kind.
    """
    found: StructuredTarget | None = None
    other = 0
    for target in targets:
        if target is None:
            continue
        if not isinstance(target, StructuredTarget):
            other += 1
            continue
        if found is None:
            found = target
        elif target.schema_sha256 != found.schema_sha256:
            raise SchemaError(
                f"the rows give more than one schema ({found.schema_sha256[:19]}... and "
                f"{target.schema_sha256[:19]}...). A split states one contract for the "
                "application to hold the model to; split the rows by schema"
            )
    if found is not None and other:
        raise SchemaError(
            f"{other} row(s) give no 'schema' beside rows that do. A split is one task; every "
            "row of a structured-output split gives the same schema"
        )
    return found


# ---------------------------------------------------------------------------
# The bundle's section
# ---------------------------------------------------------------------------

_SPELLED = {
    COMPACT: "written with no space after a comma or a colon",
    SPACED: "written with json.dumps's default separators",
}


def answer_rule(spelling: object) -> str:
    """What the contract says of the answer's text, for the spelling the model was trained on.

    `spelling` is what `tune` recorded beside the checkpoint the file was converted from;
    anything else is a file whose checkpoint or its spelling is not on record, and the rule
    says so rather than guessing.
    """
    spelled = _SPELLED.get(spelling) if isinstance(spelling, str) else None
    return (
        "the model was trained to answer with one JSON value its schema accepts, "
        f"{spelled or 'in a spelling that is not on record'}, UTF-8 left as UTF-8, each "
        "object's keys in the order its schema's 'properties' lists them; a reply is not "
        "guaranteed to keep that spelling (a reply constrained by the runtime may space it "
        f"differently), so compare by value: {SCORER} compares values after sorting keys and "
        "reading integral numbers as integers"
    )


def bundle_section(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    """The contract's `structured_output` section from a verify manifest; `None` when it has none.

    The schema an application holds the model to, its digest, the scorer and
    the answer's spelling, and what verify measured with the reply constrained
    to the schema, so an application that asks the runtime for the schema
    knows whether that was measured. Raises `SchemaError` for a section whose
    schema does not hash to its recorded digest, or is outside the subset.
    """
    recorded = manifest.get("structured_output")
    if recorded is None:
        return None
    if not isinstance(recorded, Mapping) or not isinstance(recorded.get("schema"), dict):
        raise SchemaError("the verify manifest's structured_output section carries no schema")
    schema = recorded["schema"]
    check_schema(schema)
    digest = schema_digest(schema)
    if recorded.get("schema_sha256") != digest:
        raise SchemaError(
            f"the verify manifest's schema hashes to {digest}, and the manifest records "
            f"{recorded.get('schema_sha256')}: the section does not match its recorded digest"
        )
    constrained = recorded.get("constrained")
    constrained = constrained if isinstance(constrained, Mapping) else {}
    if constrained.get("available"):
        candidate = constrained.get("candidate") or {}
        engine = constrained.get("engine") or {}
        measured: dict[str, Any] = {
            "measured": True,
            "backend": engine.get("backend"),
            "runtime_version": engine.get("runtime_version"),
            "exact_match": (candidate.get("exact_match") or {}).get("value"),
            "schema_valid": (candidate.get("schema_valid") or {}).get("value"),
            "conversion_cost": constrained.get("conversion_cost"),
            # Whether the constraint held on every reply, and what was observed: a
            # measured run whose replies the schema rejected or that failed liveness
            # says so here, not only in the verify manifest.
            "held": constrained.get("held_all"),
            "observed": constrained.get("held"),
        }
    else:
        measured = {
            "measured": False,
            **(
                {"applicable": constrained["applicable"]}
                if isinstance(constrained.get("applicable"), bool)
                else {}
            ),
            "reason": constrained.get("reason")
            or (
                f"verify ended {manifest.get('status')} before the constrained run"
                if "constrained" not in recorded
                else "verify recorded no reason"
            ),
        }
    return {
        "schema": schema,
        "schema_sha256": digest,
        "scorer": SCORER,
        # A manifest without the key is from 0.13.3 or before, when there was one spelling.
        "answer": answer_rule(recorded.get("spelling", SPACED)),
        "constrained_decoding": measured,
    }
