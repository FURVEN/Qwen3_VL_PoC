"""Parser and schema validation tests (SPEC.md 19).

The parser must never make a bad answer look like a good one. Every test here
is really asking the same question: did anything get repaired, coerced,
invented or dropped?
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import config, output_parser

REPO_ROOT = Path(__file__).resolve().parents[1]

VALID_FIELDS = {
    "invoice_no": "TEST-2026-0001",
    "date": "2026-08-26",
    "supplier": "EXAMPLE-SUPPLIER-001",
    "currency": "KRW",
    "total_amount": 120000,
    "reference_note": None,
}


@pytest.fixture(scope="module")
def field_spec() -> config.FieldSpec:
    """The saved schema in its runtime form: the same shape the UI builds."""
    return config.load_schema_config(
        REPO_ROOT / "configs" / "schema.yaml"
    ).to_field_spec()


# --- Parsing ---------------------------------------------------------------


def test_a_bare_json_object_parses_without_warnings() -> None:
    result = output_parser.parse_raw_response(json.dumps(VALID_FIELDS))

    assert result.parsing_success is True
    assert result.candidate_fields == VALID_FIELDS
    assert result.warnings == ()
    assert result.error is None


def test_surrounding_whitespace_is_not_a_warning() -> None:
    result = output_parser.parse_raw_response("\n  {\"a\": 1}  \n")

    assert result.parsing_success is True
    assert result.warnings == ()


@pytest.mark.parametrize("fence", ["```json", "```JSON", "```"])
def test_a_markdown_fence_is_removed_and_reported(fence: str) -> None:
    raw = f'{fence}\n{{"a": 1}}\n```'

    result = output_parser.parse_raw_response(raw)

    assert result.parsing_success is True
    assert result.candidate_fields == {"a": 1}
    assert output_parser.WARNING_FENCE_REMOVED in result.warnings


def test_text_around_the_object_is_removed_and_reported() -> None:
    raw = 'Here is the result:\n{"a": 1}\nLet me know if you need more.'

    result = output_parser.parse_raw_response(raw)

    assert result.parsing_success is True
    assert result.candidate_fields == {"a": 1}
    assert output_parser.WARNING_SURROUNDING_TEXT_REMOVED in result.warnings


def test_a_fenced_object_with_prose_reports_both_cleanups() -> None:
    raw = 'Sure!\n```json\n{"a": 1}\n```\nDone.'

    result = output_parser.parse_raw_response(raw)

    assert result.parsing_success is True
    assert result.candidate_fields == {"a": 1}


def test_invalid_json_fails_without_repair() -> None:
    result = output_parser.parse_raw_response('{"a": 1,}')

    assert result.parsing_success is False
    assert result.candidate_fields is None
    assert "not valid JSON" in (result.error or "")


def test_truncated_json_fails() -> None:
    result = output_parser.parse_raw_response('{"invoice_no": "TEST-2026')

    assert result.parsing_success is False


@pytest.mark.parametrize("raw", ["[1, 2, 3]", "42", '"a string"', "null"])
def test_json_that_is_not_an_object_fails(raw: str) -> None:
    """The schema is a flat object; anything else is not a candidate."""
    result = output_parser.parse_raw_response(raw)

    assert result.parsing_success is False


@pytest.mark.parametrize("raw", ["", "   ", "\n\n"])
def test_an_empty_response_fails(raw: str) -> None:
    result = output_parser.parse_raw_response(raw)

    assert result.parsing_success is False
    assert result.error == "the response is empty"


def test_prose_without_any_object_fails() -> None:
    result = output_parser.parse_raw_response("I cannot read this document.")

    assert result.parsing_success is False


def test_nested_objects_are_preserved_verbatim() -> None:
    """The parser reports what the model produced, even when it is wrong."""
    result = output_parser.parse_raw_response('{"fields": {"a": 1}}')

    assert result.candidate_fields == {"fields": {"a": 1}}


# --- Schema validation -----------------------------------------------------


def test_a_matching_candidate_validates(field_spec: config.FieldSpec) -> None:
    result = output_parser.validate_candidate(VALID_FIELDS, field_spec)

    assert result.success is True
    assert result.as_dict() == {
        "missing_fields": [],
        "unexpected_fields": [],
        "type_errors": [],
        "row_errors": [],
    }


def test_a_missing_key_is_reported(field_spec: config.FieldSpec) -> None:
    candidate = {key: value for key, value in VALID_FIELDS.items() if key != "currency"}

    result = output_parser.validate_candidate(candidate, field_spec)

    assert result.success is False
    assert result.missing_fields == ("currency",)


def test_an_extra_key_is_reported_not_dropped(field_spec: config.FieldSpec) -> None:
    candidate = VALID_FIELDS | {"tax_amount": 100}

    result = output_parser.validate_candidate(candidate, field_spec)

    assert result.success is False
    assert result.unexpected_fields == ("tax_amount",)


def test_a_wrong_type_is_reported_not_coerced(field_spec: config.FieldSpec) -> None:
    candidate = VALID_FIELDS | {"total_amount": "120000"}

    result = output_parser.validate_candidate(candidate, field_spec)

    assert result.success is False
    assert result.type_errors[0].field == "total_amount"
    assert result.type_errors[0].expected == "integer"
    assert result.type_errors[0].actual == "str"


def test_a_boolean_is_not_an_integer(field_spec: config.FieldSpec) -> None:
    candidate = VALID_FIELDS | {"total_amount": True}

    result = output_parser.validate_candidate(candidate, field_spec)

    assert result.type_errors[0].actual == "boolean"


def test_null_is_valid_for_a_required_field(field_spec: config.FieldSpec) -> None:
    """`required` drives document accuracy, not the parser's null policy."""
    candidate = VALID_FIELDS | {"invoice_no": None}

    assert output_parser.validate_candidate(candidate, field_spec).success is True


def test_validation_does_not_modify_the_candidate(field_spec: config.FieldSpec) -> None:
    candidate = VALID_FIELDS | {"tax_amount": 100, "total_amount": "120000"}
    snapshot = dict(candidate)

    output_parser.validate_candidate(candidate, field_spec)

    assert candidate == snapshot


def test_every_problem_is_reported_at_once(field_spec: config.FieldSpec) -> None:
    candidate = {
        "invoice_no": "TEST-2026-0001",
        "date": "2026-08-26",
        "supplier": "EXAMPLE-SUPPLIER-001",
        "total_amount": "120000",
        "tax_amount": 10,
    }

    result = output_parser.validate_candidate(candidate, field_spec)

    assert result.missing_fields == ("currency", "reference_note")
    assert result.unexpected_fields == ("tax_amount",)
    assert [mismatch.field for mismatch in result.type_errors] == ["total_amount"]
