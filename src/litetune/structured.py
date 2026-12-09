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

**The subset is the one an application can enforce.** flutter_gemma's design
for structured output (2.6, `doc/design/structured-output-2-6.md`, "Schema
subset") accepts `type`, `properties`, `required`, `additionalProperties:
false`, `items`, `enum`, `const`, `minItems`/`maxItems`,
`minLength`/`maxLength`, `minimum`/`maximum` and annotations, and refuses
`$ref`, `anyOf`, `oneOf`, `allOf`, `pattern` and `format` when a session is
opened. A schema outside that set would train a contract no application built
on it can ask for, so it is refused here, with the keyword named. The
validator below implements exactly this subset, which is why litetune does not
depend on a general JSON Schema library.

**One spelling of the answer.** The supervised text is rendered from `target`:
`json.dumps`'s default separators, UTF-8 left as UTF-8, and every object's keys
in the order its schema's `properties` lists them, then any others in the order
the target gives them. One order for every row, so the model learns one, and it
is the order the schema itself declares.

A leaf module: it imports nothing from litetune, so `metrics`, `prepare` and
`evaluate` can all import it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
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
_ANNOTATIONS = frozenset(
    {"$schema", "$id", "$comment", "title", "description", "default", "examples"}
)
SUPPORTED = (
    "type, properties, required, additionalProperties (false only), items, enum, const, "
    "minItems, maxItems, minLength, maxLength, minimum, maximum, and the annotations "
    "title, description, default, examples, $schema, $id and $comment"
)
SUBSET_SOURCE = (
    "the subset flutter_gemma's structured output enforces (design 2.6, 'Schema subset')"
)


class SchemaError(ValueError):
    """A schema outside the supported subset, or a value it does not accept."""


@dataclass(frozen=True, eq=False)
class StructuredTarget:
    """A held-out answer that is a JSON value, with the schema it was written against."""

    value: Any
    schema: Mapping[str, Any]
    schema_sha256: str

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StructuredTarget):
            return NotImplemented
        return self.schema_sha256 == other.schema_sha256 and canonical(self.value) == canonical(
            other.value
        )

    def __hash__(self) -> int:
        return hash((self.schema_sha256, canonical(self.value)))

    def as_dict(self) -> dict[str, Any]:
        return {"schema": dict(self.schema), "target": self.value}


# ---------------------------------------------------------------------------
# The schema
# ---------------------------------------------------------------------------


def check_schema(schema: Any, where: str = "$") -> None:
    """Refuse a schema outside the supported subset, naming where. Raises `SchemaError`."""
    if not isinstance(schema, dict):
        raise SchemaError(f"the schema at {where} must be an object, got {json.dumps(schema)}")
    for key in schema:
        if key not in _CONSTRAINTS and key not in _ANNOTATIONS:
            raise SchemaError(
                f"the schema at {where} uses {key!r}, which is outside {SUBSET_SOURCE}: "
                f"{SUPPORTED}. An application could not ask the runtime for it"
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


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def schema_digest(schema: Mapping[str, Any]) -> str:
    """The schema's digest, over its text with key order kept.

    Not sorted: the order of `properties` is the order the answer is rendered
    in, so two schemas that differ only there train two different spellings.
    """
    text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_schema_text(schema: Mapping[str, Any]) -> str:
    """How a bundle writes the schema out: two-space JSON, key order kept."""
    return json.dumps(schema, ensure_ascii=False, indent=2) + "\n"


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
        return _number(value) and float(value).is_integer()
    return _number(value)  # number


def validate(value: Any, schema: Mapping[str, Any], where: str = "$") -> list[str]:
    """Every way `value` breaks `schema`, each naming the JSON path; empty when it conforms.

    `schema` is one `check_schema` accepted. Numbers compare by value, so `1.0`
    is an integer, as JSON Schema says (draft 2020-12, validation, 6.1.1).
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
        # Code points, as JSON Schema counts a string's length.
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
    if isinstance(value, dict):
        properties = (schema or {}).get("properties", {})
        keys = [k for k in properties if k in value] + [k for k in value if k not in properties]
        return {k: _ordered(value[k], properties.get(k)) for k in keys}
    if isinstance(value, list):
        items = (schema or {}).get("items")
        return [_ordered(v, items) for v in value]
    return value


def render(value: Any, schema: Mapping[str, Any]) -> str:
    """The supervised text for `value`: see the module docstring, "One spelling"."""
    return json.dumps(_ordered(value, schema), ensure_ascii=False)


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


def parse_json(text: str) -> tuple[bool, Any]:
    """`(True, value)` when `text` is exactly one JSON value, else `(False, None)`.

    Strict: surrounding whitespace is the only thing forgiven. A repeated key
    is not one value -- RFC 8259, 4, leaves which one counts to the reader, so
    two applications could read two answers -- and `NaN` or `Infinity` are not
    JSON at all, though Python's reader takes them.
    """
    try:
        return True, json.loads(text, object_pairs_hook=_no_repeats, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        return False, None


def read_structured(schema: Any, target: Any) -> StructuredTarget | None:
    """A row's schema and target, checked. `None` for an unlabelled row. Raises `SchemaError`."""
    check_schema(schema)
    digest = schema_digest(schema)
    if target is None:
        return None
    try:
        canonical(target)
    except (TypeError, ValueError) as exc:  # pragma: no cover - json.loads output is serialisable
        raise SchemaError(f"the target is not a JSON value: {exc}") from exc
    errors = validate(target, schema)
    if errors:
        raise SchemaError(
            "the target does not conform to the row's schema: "
            + "; ".join(errors[:3])
            + (f" (and {len(errors) - 3} more)" if len(errors) > 3 else "")
            + ". A model cannot be trained toward an answer its contract rejects"
        )
    return StructuredTarget(value=target, schema=schema, schema_sha256=digest)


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

ANSWER_RULE = (
    "the model answers with one JSON value its schema accepts: json.dumps's default separators, "
    "UTF-8 left as UTF-8, each object's keys in the order its schema's 'properties' lists them; "
    f"verify scored it with {SCORER}, which compares values after sorting keys and reading "
    "integral numbers as integers"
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
            f"{recorded.get('schema_sha256')}; the file was edited after verify wrote it"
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
        }
    else:
        measured = {
            "measured": False,
            "reason": constrained.get("reason") or "verify recorded no constrained pass",
        }
    return {
        "schema": schema,
        "schema_sha256": digest,
        "scorer": SCORER,
        "answer": ANSWER_RULE,
        "constrained_decoding": measured,
    }
