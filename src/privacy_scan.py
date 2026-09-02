"""Pattern scan that keeps accidental personal data out of the dataset.

This is not a legal anonymity test (SPEC.md 15). It is a guard against a
mistake: a template edit or a generator change that starts emitting something
shaped like a real phone number, account number or resident registration
number. Records that trip a rule are excluded from the manifest (SPEC.md 16).

Findings never carry the matched text. Only the rule id, where it was found and
the offset are recorded, so a scan report can be read and shared safely.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Final, Iterable, Mapping

__all__ = [
    "PrivacyScanError",
    "Finding",
    "ScanResult",
    "RULE_IDS",
    "validate_rule_ids",
    "scan_text",
    "scan_values",
]


class PrivacyScanError(Exception):
    """A scan was requested with a rule id that is not implemented."""


@dataclass(frozen=True)
class Rule:
    """One detection pattern.

    ``accept`` narrows a deliberately loose pattern. It exists because digit
    grouping alone cannot separate a bank account from an ordinary date.
    """

    id: str
    pattern: re.Pattern[str]
    accept: Callable[[re.Match[str]], bool] | None = None


def _looks_like_account(match: re.Match[str]) -> bool:
    """Accept only digit runs long enough to be an account number.

    Korean bank accounts carry 10 to 16 digits. A calendar date such as
    ``2026-08-26`` has 8 and an invoice number such as ``TEST-2026-0001`` has 8,
    so both fall below the floor and are not reported.
    """
    digits = sum(character.isdigit() for character in match.group(0))
    return 10 <= digits <= 16


_RULES: Final[tuple[Rule, ...]] = (
    Rule(
        id="email",
        pattern=re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    ),
    Rule(
        id="kr_phone",
        pattern=re.compile(r"(?<!\d)0\d{1,2}[-\s]?\d{3,4}[-\s]?\d{4}(?!\d)"),
    ),
    Rule(
        id="kr_rrn",
        pattern=re.compile(r"(?<!\d)\d{6}[-\s]?[1-4]\d{6}(?!\d)"),
    ),
    Rule(
        id="account_candidate",
        pattern=re.compile(r"(?<![\d\-])\d{2,16}(?:[-\s]\d{2,16}){0,2}(?![\d\-])"),
        accept=_looks_like_account,
    ),
)

_RULES_BY_ID: Final[Mapping[str, Rule]] = {rule.id: rule for rule in _RULES}

RULE_IDS: Final[tuple[str, ...]] = tuple(rule.id for rule in _RULES)


@dataclass(frozen=True)
class Finding:
    """Where a rule fired. Deliberately carries no matched text."""

    rule_id: str
    location: str
    start: int
    length: int


@dataclass(frozen=True)
class ScanResult:
    version: str
    passed: bool
    findings: tuple[Finding, ...]


def validate_rule_ids(rule_ids: Iterable[str]) -> tuple[Rule, ...]:
    """Resolve configured rule ids, refusing any that are not implemented.

    An unknown id would otherwise scan for nothing and report a clean pass.
    """
    resolved: list[Rule] = []
    unknown: list[str] = []
    for rule_id in rule_ids:
        rule = _RULES_BY_ID.get(rule_id)
        if rule is None:
            unknown.append(rule_id)
        else:
            resolved.append(rule)
    if unknown:
        raise PrivacyScanError(
            f"unknown privacy scan rule id(s) {sorted(unknown)}; "
            f"implemented rules are {list(RULE_IDS)}"
        )
    if not resolved:
        raise PrivacyScanError("at least one privacy scan rule id is required")
    return tuple(resolved)


def scan_text(
    text: str, rules: Iterable[Rule], *, location: str
) -> tuple[Finding, ...]:
    """Apply rules to one string and report where each fired."""
    findings: list[Finding] = []
    for rule in rules:
        for match in rule.pattern.finditer(text):
            if rule.accept is not None and not rule.accept(match):
                continue
            findings.append(
                Finding(
                    rule_id=rule.id,
                    location=location,
                    start=match.start(),
                    length=match.end() - match.start(),
                )
            )
    return tuple(findings)


def scan_values(
    values: Mapping[str, Any],
    *,
    rules: Iterable[Rule],
    version: str,
) -> ScanResult:
    """Scan every string in a mapping of source values or rendered lines.

    Non-string values are converted with ``str`` so that an integer amount is
    checked the same way it will appear on the page.
    """
    rule_tuple = tuple(rules)
    findings: list[Finding] = []
    for key in sorted(values):
        value = values[key]
        if value is None:
            continue
        findings.extend(scan_text(str(value), rule_tuple, location=key))
    return ScanResult(
        version=version, passed=not findings, findings=tuple(findings)
    )
