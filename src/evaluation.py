"""Automatic evaluation of a finished run (SPEC.md 12, 15).

Reads only the run directory: the manifest snapshot, the predictions ledger and
the schema and evaluation config snapshots. It never touches the repository's
current configs or the model, which is what lets a run be re-scored after the
source dataset has moved, and lets a Phase 2 adapter run be compared against a
Phase 1 baseline with the same command.

Two deliberate decisions shape every number here:

* Field level metrics score ``candidate_fields``, so a document whose JSON broke
  the schema still earns credit for the values it got right.
* ``document_accuracy`` requires schema validation to have passed, because a
  document is only correct if its structure is correct too.

No pass/fail threshold is produced. The business acceptance criteria have not
been given, so inventing one would be a guess presented as a result.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Sequence

from src import extraction, manifest as manifest_module, run_artifacts
from src.config import (
    EvaluationConfig,
    NormalizationRule,
    load_evaluation_config,
    load_schema_config,
)

__all__ = [
    "EvaluationError",
    "Rate",
    "FieldMetrics",
    "RunMetrics",
    "normalize",
    "evaluate_run",
    "write_artifacts",
]

_CURRENCY_SYMBOLS: Final[str] = "₩$€¥£"
_ISO_CODE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(?:KRW|USD|EUR|JPY|GBP|CNY)\b", re.IGNORECASE
)
_WHITESPACE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\s+")

METRICS_FILENAME: Final[str] = "metrics.json"
FIELD_METRICS_FILENAME: Final[str] = "field_metrics.csv"
EVALUATION_ERRORS_FILENAME: Final[str] = "evaluation_errors.jsonl"
SUMMARY_FILENAME: Final[str] = "summary.md"


class EvaluationError(Exception):
    """The run directory cannot be scored."""


@dataclass(frozen=True)
class Rate:
    """A ratio that always carries its counts, and is null when undefined."""

    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        if self.denominator == 0:
            return None
        return self.numerator / self.denominator

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "numerator": self.numerator,
            "denominator": self.denominator,
        }


@dataclass(frozen=True)
class FieldMetrics:
    name: str
    required: bool
    exact_match: Rate
    missing: Rate
    hallucination: Rate


@dataclass
class RunMetrics:
    run_id: str
    schema_version: str
    evaluation_version: str
    total_document_count: int
    input_error_count: int
    inference_error_count: int
    parse_failed_count: int
    schema_validation_failed_count: int
    ok_count: int
    json_parse_rate: Rate
    schema_validation_rate: Rate
    field_exact_match: Rate
    document_accuracy: Rate
    missing_rate: Rate
    hallucination_rate: Rate
    unexpected_field_count: int
    documents_with_unexpected_fields: Rate
    avg_latency_ms: float | None
    p95_latency_ms: float | None
    peak_vram_mb: int | None
    documents_per_minute: float | None
    estimated_cost_per_document: float | None
    fields: list[FieldMetrics] = field(default_factory=list)
    # Per-field mismatches, kept out of as_dict() because they belong in their
    # own JSONL rather than in metrics.json.
    errors: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "evaluation_version": self.evaluation_version,
            "counts": {
                "total_document_count": self.total_document_count,
                "ok": self.ok_count,
                "input_error": self.input_error_count,
                "inference_error": self.inference_error_count,
                "parse_failed": self.parse_failed_count,
                "schema_validation_failed": self.schema_validation_failed_count,
            },
            "json_parse_rate": self.json_parse_rate.as_dict(),
            "schema_validation_rate": self.schema_validation_rate.as_dict(),
            "field_exact_match": self.field_exact_match.as_dict(),
            "document_accuracy": self.document_accuracy.as_dict(),
            "missing_rate": self.missing_rate.as_dict(),
            "hallucination_rate": self.hallucination_rate.as_dict(),
            "unexpected_field_count": self.unexpected_field_count,
            "documents_with_unexpected_fields_rate": (
                self.documents_with_unexpected_fields.as_dict()
            ),
            "avg_latency_ms": self.avg_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "peak_vram_mb": self.peak_vram_mb,
            "documents_per_minute": self.documents_per_minute,
            "estimated_cost_per_document": self.estimated_cost_per_document,
            "field_metrics": [
                {
                    "field": metric.name,
                    "required": metric.required,
                    "exact_match": metric.exact_match.as_dict(),
                    "missing": metric.missing.as_dict(),
                    "hallucination": metric.hallucination.as_dict(),
                }
                for metric in self.fields
            ],
        }


# --- Normalization ---------------------------------------------------------


def normalize(value: Any, rules: Sequence[NormalizationRule]) -> Any:
    """Apply the configured rules in order to one value.

    The same rules run over the ground truth and the candidate, so a rule can
    only ever bring the two closer in a way the config asked for. A rule that
    cannot apply to a value type leaves it untouched.
    """
    current = value
    for rule in rules:
        current = _apply_rule(current, rule)
    return current


def _apply_rule(value: Any, rule: NormalizationRule) -> Any:
    if value is None:
        return None
    name = rule.name

    if name == "strip":
        return value.strip() if isinstance(value, str) else value
    if name == "collapse_whitespace":
        return _WHITESPACE_PATTERN.sub(" ", value) if isinstance(value, str) else value
    if name == "uppercase":
        return value.upper() if isinstance(value, str) else value
    if name == "strip_currency_symbols":
        if not isinstance(value, str):
            return value
        stripped = value
        for symbol in _CURRENCY_SYMBOLS:
            stripped = stripped.replace(symbol, "")
        return _ISO_CODE_PATTERN.sub("", stripped).strip()
    if name == "remove_group_separators":
        if not isinstance(value, str):
            return value
        return value.replace(",", "").replace(" ", "")
    if name == "to_integer":
        return _to_integer(value, rule)
    if name == "date_to_iso":
        return _to_iso_date(value, rule)
    # Unreachable: config validation rejects unknown rule names before this runs.
    raise EvaluationError(f"normalization rule {name!r} is not implemented")


def _to_integer(value: Any, rule: NormalizationRule) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        # keep_original means a failed conversion is not turned into a missing
        # value; the original still gets its chance at an exact match.
        if rule.on_error == "keep_original":
            return value
        return value


def _to_iso_date(value: Any, rule: NormalizationRule) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    for fmt in rule.input_formats or ():
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return value if rule.on_error == "keep_original" else value


def rules_for(field_name: str, config: EvaluationConfig) -> tuple[NormalizationRule, ...]:
    """Default rules first, then the field's own, in declared order."""
    return tuple(config.default_rules) + tuple(config.field_rules.get(field_name, ()))


# --- Evaluation ------------------------------------------------------------


def evaluate_run(run_path: Path) -> RunMetrics:
    """Score one run directory from its own snapshots."""
    if not run_path.is_dir():
        raise EvaluationError(f"{run_path}: run directory not found")

    metadata = run_artifacts.read_metadata(run_path)
    run_artifacts.verify_snapshots(run_path, metadata)

    schema = load_schema_config(run_path / "schema.yaml")
    evaluation_config = load_evaluation_config(run_path / "evaluation.yaml")
    records = manifest_module.read_manifest(run_path / "manifest.jsonl")
    predictions = run_artifacts.latest_attempts(
        run_artifacts.read_jsonl(run_path / run_artifacts.PREDICTIONS_FILENAME)
    )

    missing_predictions = [
        record.document_id for record in records if record.document_id not in predictions
    ]
    if missing_predictions:
        raise EvaluationError(
            f"{run_path}: {len(missing_predictions)} document(s) have no prediction, "
            f"starting with {missing_predictions[0]}. Finish or resume the run first."
        )

    counts = {status: 0 for status in (
        extraction.STATUS_OK,
        extraction.STATUS_INPUT_ERROR,
        extraction.STATUS_INFERENCE_ERROR,
        extraction.STATUS_PARSE_FAILED,
        extraction.STATUS_SCHEMA_VALIDATION_FAILED,
    )}

    parse_attempted = parse_succeeded = 0
    validation_attempted = validation_succeeded = 0
    documents_with_candidates = documents_with_unexpected = 0
    unexpected_total = 0
    accurate_documents = 0
    latencies: list[float] = []
    peak_vram: list[int] = []
    errors: list[dict[str, Any]] = []

    per_field: dict[str, dict[str, int]] = {
        name: {"match": 0, "total": 0, "missing": 0, "missing_total": 0,
               "hallucination": 0, "hallucination_total": 0}
        for name in schema.field_names
    }

    for record in records:
        prediction = predictions[record.document_id]
        status = prediction.get("status", extraction.STATUS_INFERENCE_ERROR)
        counts[status] = counts.get(status, 0) + 1

        runtime = prediction.get("runtime") or {}
        if isinstance(runtime.get("latency_ms"), (int, float)):
            latencies.append(float(runtime["latency_ms"]))
        if isinstance(runtime.get("peak_vram_mb"), int):
            peak_vram.append(runtime["peak_vram_mb"])

        if prediction.get("parsing_success") is not None:
            parse_attempted += 1
            if prediction["parsing_success"]:
                parse_succeeded += 1
                validation_attempted += 1
                if prediction.get("schema_validation_success"):
                    validation_succeeded += 1

        candidate = prediction.get("candidate_fields")
        if isinstance(candidate, dict):
            documents_with_candidates += 1
            unexpected = sorted(set(candidate) - set(schema.field_names))
            unexpected_total += len(unexpected)
            if unexpected:
                documents_with_unexpected += 1
        else:
            candidate = None

        document_correct = bool(prediction.get("schema_validation_success"))
        for schema_field in schema.fields:
            rules = rules_for(schema_field.name, evaluation_config)
            truth_raw = record.ground_truth.get(schema_field.name)
            candidate_raw = candidate.get(schema_field.name) if candidate else None

            truth = normalize(truth_raw, rules)
            predicted = normalize(candidate_raw, rules)
            stats = per_field[schema_field.name]
            stats["total"] += 1

            matched = candidate is not None and truth == predicted
            if matched:
                stats["match"] += 1
            elif schema_field.required:
                document_correct = False

            if truth_raw is not None:
                stats["missing_total"] += 1
                if candidate is None or candidate_raw is None:
                    stats["missing"] += 1
            else:
                stats["hallucination_total"] += 1
                if candidate is not None and candidate_raw is not None:
                    stats["hallucination"] += 1

            if not matched:
                errors.append(
                    {
                        "document_id": record.document_id,
                        "field": schema_field.name,
                        "status": status,
                        "ground_truth": truth_raw,
                        "candidate": candidate_raw,
                        "ground_truth_normalized": truth,
                        "candidate_normalized": predicted,
                    }
                )

        if document_correct:
            accurate_documents += 1

    field_metrics = [
        FieldMetrics(
            name=name,
            required=bool(schema.field(name) and schema.field(name).required),
            exact_match=Rate(stats["match"], stats["total"]),
            missing=Rate(stats["missing"], stats["missing_total"]),
            hallucination=Rate(stats["hallucination"], stats["hallucination_total"]),
        )
        for name, stats in per_field.items()
    ]

    total_documents = len(records)
    processed = metadata.get("processed_count")
    wall_ms = metadata.get("run_wall_time_ms")
    throughput = None
    if isinstance(processed, int) and isinstance(wall_ms, (int, float)) and wall_ms > 0:
        throughput = processed / (wall_ms / 60000.0)

    metrics = RunMetrics(
        run_id=str(metadata.get("run_id", run_path.name)),
        schema_version=schema.version,
        evaluation_version=evaluation_config.version,
        total_document_count=total_documents,
        input_error_count=counts[extraction.STATUS_INPUT_ERROR],
        inference_error_count=counts[extraction.STATUS_INFERENCE_ERROR],
        parse_failed_count=counts[extraction.STATUS_PARSE_FAILED],
        schema_validation_failed_count=counts[extraction.STATUS_SCHEMA_VALIDATION_FAILED],
        ok_count=counts[extraction.STATUS_OK],
        json_parse_rate=Rate(parse_succeeded, parse_attempted),
        schema_validation_rate=Rate(validation_succeeded, validation_attempted),
        field_exact_match=Rate(
            sum(stats["match"] for stats in per_field.values()),
            sum(stats["total"] for stats in per_field.values()),
        ),
        document_accuracy=Rate(accurate_documents, total_documents),
        missing_rate=Rate(
            sum(stats["missing"] for stats in per_field.values()),
            sum(stats["missing_total"] for stats in per_field.values()),
        ),
        hallucination_rate=Rate(
            sum(stats["hallucination"] for stats in per_field.values()),
            sum(stats["hallucination_total"] for stats in per_field.values()),
        ),
        unexpected_field_count=unexpected_total,
        documents_with_unexpected_fields=Rate(
            documents_with_unexpected, documents_with_candidates
        ),
        avg_latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
        p95_latency_ms=_nearest_rank_p95(latencies),
        peak_vram_mb=max(peak_vram) if peak_vram else None,
        documents_per_minute=throughput,
        estimated_cost_per_document=evaluation_config.estimated_cost_per_document,
        fields=field_metrics,
        errors=errors,
    )
    return metrics


def _nearest_rank_p95(values: Sequence[float]) -> float | None:
    """Nearest-rank p95: the ceil(0.95 * N)-th smallest value (SPEC.md 12)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return ordered[rank - 1]


# --- Artifacts -------------------------------------------------------------


def write_artifacts(run_path: Path, metrics: RunMetrics) -> dict[str, Path]:
    """Write metrics.json, field_metrics.csv, the error list and summary.md."""
    written: dict[str, Path] = {}

    metrics_path = run_path / METRICS_FILENAME
    metrics_path.write_text(
        json.dumps(metrics.as_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    written["metrics"] = metrics_path

    csv_path = run_path / FIELD_METRICS_FILENAME
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "field", "required",
                "exact_match_rate", "exact_match_numerator", "exact_match_denominator",
                "missing_rate", "missing_numerator", "missing_denominator",
                "hallucination_rate", "hallucination_numerator",
                "hallucination_denominator",
            ]
        )
        for metric in metrics.fields:
            writer.writerow(
                [
                    metric.name,
                    metric.required,
                    _csv_rate(metric.exact_match.value),
                    metric.exact_match.numerator,
                    metric.exact_match.denominator,
                    _csv_rate(metric.missing.value),
                    metric.missing.numerator,
                    metric.missing.denominator,
                    _csv_rate(metric.hallucination.value),
                    metric.hallucination.numerator,
                    metric.hallucination.denominator,
                ]
            )
    written["field_metrics"] = csv_path

    errors_path = run_path / EVALUATION_ERRORS_FILENAME
    errors_path.write_text("", encoding="utf-8", newline="\n")
    for entry in metrics.errors:
        run_artifacts.append_jsonl(errors_path, entry)
    written["evaluation_errors"] = errors_path

    summary_path = run_path / SUMMARY_FILENAME
    summary_path.write_text(_summary_markdown(metrics), encoding="utf-8", newline="\n")
    written["summary"] = summary_path
    return written


def _csv_rate(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def _format(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _summary_markdown(metrics: RunMetrics) -> str:
    def row(label: str, rate: Rate) -> str:
        return (
            f"| {label} | {_format(rate.value)} | "
            f"{rate.numerator} / {rate.denominator} |"
        )

    lines = [
        f"# Run {metrics.run_id}",
        "",
        f"Schema `{metrics.schema_version}`, evaluation `{metrics.evaluation_version}`.",
        "",
        "## Outcomes",
        "",
        "| Status | Documents |",
        "|---|---:|",
        f"| ok | {metrics.ok_count} |",
        f"| schema_validation_failed | {metrics.schema_validation_failed_count} |",
        f"| parse_failed | {metrics.parse_failed_count} |",
        f"| inference_error | {metrics.inference_error_count} |",
        f"| input_error | {metrics.input_error_count} |",
        f"| **total** | **{metrics.total_document_count}** |",
        "",
        "## Metrics",
        "",
        "| Metric | Value | Counts |",
        "|---|---:|---:|",
        row("json_parse_rate", metrics.json_parse_rate),
        row("schema_validation_rate", metrics.schema_validation_rate),
        row("field_exact_match", metrics.field_exact_match),
        row("document_accuracy", metrics.document_accuracy),
        row("missing_rate", metrics.missing_rate),
        row("hallucination_rate", metrics.hallucination_rate),
        row("documents_with_unexpected_fields", metrics.documents_with_unexpected_fields),
        "",
        f"Unexpected fields generated: {metrics.unexpected_field_count}",
        "",
        "## Runtime",
        "",
        "| Measure | Value |",
        "|---|---:|",
        f"| avg_latency_ms | {_format(metrics.avg_latency_ms, 1)} |",
        f"| p95_latency_ms (nearest rank) | {_format(metrics.p95_latency_ms, 1)} |",
        f"| peak_vram_mb | {metrics.peak_vram_mb if metrics.peak_vram_mb is not None else 'n/a'} |",
        f"| documents_per_minute | {_format(metrics.documents_per_minute, 2)} |",
    ]
    if metrics.estimated_cost_per_document is not None:
        lines.append(
            f"| estimated_cost_per_document | {metrics.estimated_cost_per_document} |"
        )

    lines += [
        "",
        "## Per field",
        "",
        "| Field | Required | Exact match | Missing | Hallucination |",
        "|---|---|---:|---:|---:|",
    ]
    for metric in metrics.fields:
        lines.append(
            f"| {metric.name} | {metric.required} | "
            f"{_format(metric.exact_match.value)} | "
            f"{_format(metric.missing.value)} | "
            f"{_format(metric.hallucination.value)} |"
        )

    lines += [
        "",
        "No pass or fail verdict is produced: no business acceptance criteria "
        "have been given, and these are synthetic documents, so the numbers say "
        "nothing about accuracy on real ones.",
        "",
    ]
    return "\n".join(lines)
