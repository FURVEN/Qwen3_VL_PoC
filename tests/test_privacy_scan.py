"""Privacy pattern scan tests (SPEC.md 19).

Two things matter here: the rules catch what they must, and they do not fire on
the values this project legitimately generates. A false positive would silently
drop good documents from the dataset.
"""

from __future__ import annotations

import pytest

from src import privacy_scan

ALL_RULES = privacy_scan.validate_rule_ids(privacy_scan.RULE_IDS)


def _rule(rule_id: str) -> tuple[privacy_scan.Rule, ...]:
    return privacy_scan.validate_rule_ids([rule_id])


# --- Rule resolution -------------------------------------------------------


def test_unknown_rule_id_is_rejected() -> None:
    """An unimplemented id would scan for nothing and report a clean pass."""
    with pytest.raises(privacy_scan.PrivacyScanError, match="unknown privacy scan rule"):
        privacy_scan.validate_rule_ids(["email", "passport_number"])


def test_empty_rule_list_is_rejected() -> None:
    with pytest.raises(privacy_scan.PrivacyScanError, match="at least one"):
        privacy_scan.validate_rule_ids([])


def test_configured_rule_ids_are_all_implemented() -> None:
    """configs/dataset.yaml must not name a rule the scanner does not have."""
    assert privacy_scan.validate_rule_ids(
        ["email", "kr_phone", "kr_rrn", "account_candidate"]
    )


# --- Detection -------------------------------------------------------------


@pytest.mark.parametrize(
    ("rule_id", "text"),
    [
        ("email", "contact person@example.com now"),
        ("kr_phone", "call 010-1234-5678 today"),
        ("kr_phone", "call 02-123-4567 today"),
        ("kr_rrn", "id 900101-1234567 here"),
        ("account_candidate", "account 123-456789-01 here"),
        ("account_candidate", "account 1234567890123 here"),
    ],
)
def test_rule_detects_its_pattern(rule_id: str, text: str) -> None:
    findings = privacy_scan.scan_text(text, _rule(rule_id), location="value")

    assert [finding.rule_id for finding in findings] == [rule_id]


def test_findings_never_carry_the_matched_text() -> None:
    """A scan report must be safe to read and share (SPEC.md 16)."""
    findings = privacy_scan.scan_text(
        "mail me at person@example.com", ALL_RULES, location="ground_truth.supplier"
    )

    assert findings
    for finding in findings:
        assert "person@example.com" not in str(finding)
        assert finding.location == "ground_truth.supplier"
        assert finding.length > 0


# --- False positives on this project's own values --------------------------


@pytest.mark.parametrize(
    "value",
    [
        "TEST-2026-0001",
        "EXAMPLE-SUPPLIER-786",
        "TEST-NOTE-8025",
        "SYN-000001",
        "2026-08-26",
        "2026/10/23",
        "19-01-2026",
        "KRW",
        "1,399,925",
        "1399925",
        "ITEM-990        2       115,299         230,598",
        "SYNTHETIC TEST DATA",
        "SYN-000001.png",
    ],
)
def test_generated_values_do_not_trip_any_rule(value: str) -> None:
    findings = privacy_scan.scan_text(value, ALL_RULES, location="value")

    assert findings == (), f"{value!r} was flagged as {[f.rule_id for f in findings]}"


def test_a_calendar_date_is_not_an_account_number() -> None:
    """2026-08-26 groups like an account but has only eight digits."""
    assert privacy_scan.scan_text("2026-08-26", _rule("account_candidate"), location="d") == ()


def test_a_long_digit_run_is_an_account_candidate() -> None:
    assert privacy_scan.scan_text("30240012345", _rule("account_candidate"), location="d")


# --- scan_values -----------------------------------------------------------


def test_scan_values_passes_on_clean_input() -> None:
    result = privacy_scan.scan_values(
        {"a": "TEST-2026-0001", "b": 1399925, "c": None},
        rules=ALL_RULES,
        version="1",
    )

    assert result.passed is True
    assert result.findings == ()
    assert result.version == "1"


def test_scan_values_reports_the_failing_key() -> None:
    result = privacy_scan.scan_values(
        {"ground_truth.supplier": "billing@example.com"},
        rules=ALL_RULES,
        version="1",
    )

    assert result.passed is False
    assert result.findings[0].location == "ground_truth.supplier"


def test_scan_values_converts_non_strings() -> None:
    """An integer amount is checked exactly as it will be rendered."""
    result = privacy_scan.scan_values(
        {"ground_truth.total_amount": 1234567890123},
        rules=_rule("account_candidate"),
        version="1",
    )

    assert result.passed is False
