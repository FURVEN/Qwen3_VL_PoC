"""Raw response to candidate fields, and candidate fields to a verdict.

Two separate questions, deliberately never merged (SPEC.md 10):

* ``parsing_success`` - did the response contain a JSON object at all?
* ``schema_validation_success`` - does that object have exactly the schema's
  keys, with the right types?

The parser repairs nothing. It removes a markdown fence and takes the outermost
JSON object, and reports each of those as a warning code. It never coerces a
type, invents a missing key or drops an unexpected one, because the evaluation
needs to see exactly what the model produced.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Final, Mapping, Sequence

from src.config import ROWS_KEY, FieldSpec, SchemaField

__all__ = [
    "WARNING_FENCE_REMOVED",
    "WARNING_SURROUNDING_TEXT_REMOVED",
    "ParseResult",
    "TypeMismatch",
    "ValidationResult",
    "parse_raw_response",
    "validate_candidate",
]

WARNING_FENCE_REMOVED: Final[str] = "markdown_fence_removed"
WARNING_SURROUNDING_TEXT_REMOVED: Final[str] = "surrounding_text_removed"

_ACCEPTED_TYPES: Final[Mapping[str, tuple[type, ...]]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
}


@dataclass(frozen=True)
class ParseResult:
    """The syntactic outcome. ``candidate_fields`` is unmodified model output."""

    parsing_success: bool
    candidate_fields: dict[str, Any] | None
    error: str | None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class TypeMismatch:
    field: str
    expected: str
    actual: str


@dataclass(frozen=True)
class RowError:
    """What is wrong with one row, identified by its position in the array.

    Position is the only identifier available: rows have no key of their own,
    and inventing one would mean deciding which column is the key.
    """

    row: int
    problem: str
    missing_fields: tuple[str, ...] = ()
    unexpected_fields: tuple[str, ...] = ()
    type_errors: tuple[TypeMismatch, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "problem": self.problem,
            "missing_fields": list(self.missing_fields),
            "unexpected_fields": list(self.unexpected_fields),
            "type_errors": [
                {
                    "field": mismatch.field,
                    "expected": mismatch.expected,
                    "actual": mismatch.actual,
                }
                for mismatch in self.type_errors
            ],
        }


@dataclass(frozen=True)
class ValidationResult:
    missing_fields: tuple[str, ...] = ()
    unexpected_fields: tuple[str, ...] = ()
    type_errors: tuple[TypeMismatch, ...] = ()
    row_errors: tuple[RowError, ...] = ()

    @property
    def success(self) -> bool:
        return not (
            self.missing_fields
            or self.unexpected_fields
            or self.type_errors
            or self.row_errors
        )

    def as_dict(self) -> dict[str, Any]:
        """The shape carried in the extraction response (SPEC.md 10)."""
        return {
            "missing_fields": list(self.missing_fields),
            "unexpected_fields": list(self.unexpected_fields),
            "type_errors": [
                {
                    "field": mismatch.field,
                    "expected": mismatch.expected,
                    "actual": mismatch.actual,
                }
                for mismatch in self.type_errors
            ],
            "row_errors": [error.as_dict() for error in self.row_errors],
        }


def parse_raw_response(raw_response: str) -> ParseResult:
    """Find the JSON object in a raw model response.

    Only two cleanups are allowed: stripping a markdown code fence and taking
    the outermost ``{...}`` span. Both are reported as warnings so a response
    that needed cleaning is distinguishable from one that did not.
    """
    warnings: list[str] = []
    text = raw_response.strip()
    if not text:
        return ParseResult(False, None, "the response is empty", ())

    unfenced = _strip_code_fence(text)
    if unfenced != text:
        warnings.append(WARNING_FENCE_REMOVED)
        text = unfenced

    parsed, error = _load_object(text)
    if parsed is not None:
        return ParseResult(True, parsed, None, tuple(warnings))

    span = _outermost_object(text)
    if span is None:
        return ParseResult(False, None, error, tuple(warnings))

    parsed, span_error = _load_object(span)
    if parsed is None:
        return ParseResult(False, None, span_error, tuple(warnings))

    warnings.append(WARNING_SURROUNDING_TEXT_REMOVED)
    return ParseResult(True, parsed, None, tuple(warnings))


def _strip_code_fence(text: str) -> str:
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if len(lines) < 2:
        return text
    closing = None
    for index in range(len(lines) - 1, 0, -1):
        if lines[index].strip().startswith("```"):
            closing = index
            break
    if closing is None:
        return text
    return "\n".join(lines[1:closing]).strip()


def _load_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"the response is not valid JSON ({exc.msg} at position {exc.pos})"
    if not isinstance(decoded, dict):
        return None, (
            f"the response is valid JSON but a {type(decoded).__name__}, not an object"
        )
    return decoded, None


def _outermost_object(text: str) -> str | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    span = text[start : end + 1]
    return span if span != text else None


def validate_candidate(
    candidate: Mapping[str, Any], field_spec: FieldSpec
) -> ValidationResult:
    """Check the candidate against the requested fields without changing it.

    Every requested key must be present; ``null`` is always an acceptable
    value, because ``required`` marks the fields document_accuracy counts, not
    the parser's null policy (SPEC.md 9).
    """
    present = set(candidate)
    expected = set(field_spec.field_names)
    if field_spec.has_rows:
        # Reported by _row_errors instead, with the detail of which row failed.
        expected.add(ROWS_KEY)

    missing = tuple(name for name in field_spec.field_names if name not in present)
    unexpected = tuple(sorted(present - expected))

    mismatches = _type_errors(candidate, field_spec.fields)

    return ValidationResult(
        missing_fields=missing,
        unexpected_fields=unexpected,
        type_errors=mismatches,
        row_errors=_row_errors(candidate, field_spec),
    )


def _type_errors(
    candidate: Mapping[str, Any], schema_fields: Sequence[SchemaField]
) -> tuple[TypeMismatch, ...]:
    """Type mismatches in one object. ``null`` is always acceptable."""
    mismatches: list[TypeMismatch] = []
    for schema_field in schema_fields:
        if schema_field.name not in candidate:
            continue
        value = candidate[schema_field.name]
        if value is None:
            continue
        accepted = _ACCEPTED_TYPES[schema_field.type]
        # bool is a subclass of int, so only a boolean field may hold one.
        if isinstance(value, bool) and schema_field.type != "boolean":
            mismatches.append(
                TypeMismatch(schema_field.name, schema_field.type, "boolean")
            )
        elif not isinstance(value, accepted):
            mismatches.append(
                TypeMismatch(schema_field.name, schema_field.type, type(value).__name__)
            )
    return tuple(mismatches)


def _row_errors(
    candidate: Mapping[str, Any], field_spec: FieldSpec
) -> tuple[RowError, ...]:
    """Check the repeating group, when one was asked for.

    A spec without rows returns nothing here, and a ``rows`` key the spec did
    not ask for is already reported as an unexpected field. Every row is
    checked so one bad row does not hide the rest, and no row is dropped or
    repaired - a row that fails is reported, not removed.
    """
    if not field_spec.has_rows:
        return ()

    value = candidate.get(ROWS_KEY)
    if ROWS_KEY not in candidate:
        return (RowError(row=0, problem="missing"),)
    if not isinstance(value, list):
        return (RowError(row=0, problem=f"not a list but {type(value).__name__}"),)

    errors: list[RowError] = []
    for position, row in enumerate(value, start=1):
        if not isinstance(row, dict):
            errors.append(
                RowError(row=position, problem=f"not an object but {type(row).__name__}")
            )
            continue
        present = set(row)
        expected = set(field_spec.row_names)
        missing = tuple(name for name in field_spec.row_names if name not in present)
        unexpected = tuple(sorted(present - expected))
        mismatches = _type_errors(row, field_spec.rows)
        if missing or unexpected or mismatches:
            errors.append(
                RowError(
                    row=position,
                    problem="fields do not match the requested columns",
                    missing_fields=missing,
                    unexpected_fields=unexpected,
                    type_errors=mismatches,
                )
            )
    return tuple(errors)
