"""Evaluation tests (SPEC.md 19).

Each metric is checked against a hand-built run directory, so the denominators
and the failure handling are pinned rather than inferred from a live run.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from src import evaluation, extraction, manifest as manifest_module, run_artifacts
from src.config import NormalizationRule, load_evaluation_config

REPO_ROOT = Path(__file__).resolve().parents[1]

TRUTH = {
    "invoice_no": "TEST-2026-0001",
    "date": "2026-08-26",
    "supplier": "EXAMPLE-SUPPLIER-001",
    "currency": "KRW",
    "total_amount": 120000,
    "reference_note": None,
}


# --- Normalization ---------------------------------------------------------


def _rule(name: str, **kwargs: Any) -> NormalizationRule:
    return NormalizationRule(
        name=name,
        input_formats=kwargs.get("input_formats"),
        on_error=kwargs.get("on_error"),
    )


def test_strip_and_collapse_whitespace() -> None:
    rules = [_rule("strip"), _rule("collapse_whitespace")]

    assert evaluation.normalize("  a   b  ", rules) == "a b"


def test_string_rules_leave_other_types_alone() -> None:
    """Ground truth integers go through the same pipeline as candidate strings."""
    rules = [_rule("strip"), _rule("collapse_whitespace"), _rule("uppercase")]

    assert evaluation.normalize(120000, rules) == 120000
    assert evaluation.normalize(None, rules) is None


def test_uppercase_normalizes_a_currency_code() -> None:
    assert evaluation.normalize("krw", [_rule("uppercase")]) == "KRW"


def test_an_amount_written_as_text_normalizes_to_the_integer() -> None:
    """The rule chain that makes a model's "120,000" match the truth 120000."""
    rules = [
        _rule("strip_currency_symbols"),
        _rule("remove_group_separators"),
        _rule("to_integer", on_error="keep_original"),
    ]

    assert evaluation.normalize("KRW 120,000", rules) == 120000
    assert evaluation.normalize("₩120,000", rules) == 120000
    assert evaluation.normalize(120000, rules) == 120000


def test_an_unconvertible_amount_keeps_its_original_value() -> None:
    rules = [_rule("to_integer", on_error="keep_original")]

    assert evaluation.normalize("not a number", rules) == "not a number"


def test_dates_normalize_to_iso() -> None:
    rule = _rule(
        "date_to_iso",
        input_formats=("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y"),
        on_error="keep_original",
    )

    assert evaluation.normalize("2026/08/26", [rule]) == "2026-08-26"
    assert evaluation.normalize("26-08-2026", [rule]) == "2026-08-26"
    assert evaluation.normalize("2026-08-26", [rule]) == "2026-08-26"


def test_an_unparseable_date_keeps_its_original_value() -> None:
    rule = _rule("date_to_iso", input_formats=("%Y-%m-%d",), on_error="keep_original")

    assert evaluation.normalize("August 26", [rule]) == "August 26"


def test_the_committed_rules_make_a_generated_date_match() -> None:
    config = load_evaluation_config(REPO_ROOT / "configs" / "evaluation.yaml")
    rules = evaluation.rules_for("date", config)

    assert evaluation.normalize("2026/10/23", rules) == evaluation.normalize(
        "23-10-2026", rules
    )


# --- Run directory fixture -------------------------------------------------


def _make_run(tmp_path: Path, predictions: list[dict[str, Any]], *, count: int = 2) -> Path:
    """Build a run directory with `count` documents and the given predictions."""
    run_path = tmp_path / "artifacts" / "run-1"
    run_path.mkdir(parents=True)

    shutil.copy(REPO_ROOT / "configs" / "model-8b.yaml", run_path / "model_config.yaml")
    shutil.copy(REPO_ROOT / "configs" / "input.yaml", run_path / "input.yaml")
    shutil.copy(REPO_ROOT / "configs" / "schema.yaml", run_path / "schema.yaml")
    shutil.copy(REPO_ROOT / "configs" / "dataset.yaml", run_path / "dataset.yaml")
    shutil.copy(REPO_ROOT / "configs" / "evaluation.yaml", run_path / "evaluation.yaml")
    shutil.copy(REPO_ROOT / "prompts" / "extraction-v1.txt", run_path / "prompt.txt")
    (run_path / "environment.lock.txt").write_text("pytest==9.1.1\n", encoding="utf-8")

    records = [
        manifest_module.ManifestRecord(
            document_id=f"SYN-{index:06d}",
            image_path=f"images/SYN-{index:06d}.png",
            document_type="synthetic_invoice",
            ground_truth=dict(TRUTH),
            split="test",
            dataset_version="synthetic-invoice-v1",
            template_id="invoice-v1",
            seed=1000 + index,
            generator_version="1",
            pii_scan_version="1",
            image_sha256=hashlib.sha256(str(index).encode()).hexdigest(),
            synthetic=True,
            pii_scan_passed=True,
            generation={"base_seed": 1},
        )
        for index in range(1, count + 1)
    ]
    manifest_module.write_manifest(run_path / "manifest.jsonl", records)

    for prediction in predictions:
        run_artifacts.append_jsonl(run_path / "predictions.jsonl", prediction)

    metadata: dict[str, Any] = {
        "run_id": "run-1",
        "processed_count": count,
        "run_wall_time_ms": 60000,
    }
    metadata.update(run_artifacts.snapshot_hashes(run_path))
    run_artifacts.write_metadata(run_path, metadata)
    return run_path


def _ok(document_id: str, fields: dict[str, Any] | None = None, **overrides) -> dict[str, Any]:
    candidate = dict(TRUTH) if fields is None else fields
    record: dict[str, Any] = {
        "document_id": document_id,
        "request_id": f"req-{document_id}",
        "attempt": 1,
        "status": extraction.STATUS_OK,
        "parsing_success": True,
        "schema_validation_success": True,
        "candidate_fields": candidate,
        "validation": {"missing_fields": [], "unexpected_fields": [], "type_errors": []},
        "prediction": {
            "document_id": document_id,
            "document_type": "synthetic_invoice",
            "fields": candidate,
            "warnings": [],
        },
        "runtime": {
            "latency_ms": 2000,
            "inference_latency_ms": 1900,
            "peak_vram_mb": 17920,
            "peak_vram_reserved_mb": 18432,
        },
        "error": None,
    }
    record.update(overrides)
    return record


def _failed(document_id: str, status: str) -> dict[str, Any]:
    return _ok(
        document_id,
        status=status,
        parsing_success=None if status != extraction.STATUS_PARSE_FAILED else False,
        schema_validation_success=None,
        candidate_fields=None,
        validation=None,
        prediction=None,
        error={"code": "x", "message": "y"},
    )


# --- Counts and rates ------------------------------------------------------


def test_a_perfect_run_scores_one(tmp_path: Path) -> None:
    run_path = _make_run(tmp_path, [_ok("SYN-000001"), _ok("SYN-000002")])

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.ok_count == 2
    assert metrics.json_parse_rate.value == 1.0
    assert metrics.schema_validation_rate.value == 1.0
    assert metrics.field_exact_match.value == 1.0
    assert metrics.document_accuracy.value == 1.0
    assert metrics.missing_rate.value == 0.0
    assert metrics.hallucination_rate.value == 0.0


def test_statuses_are_counted_separately(tmp_path: Path) -> None:
    run_path = _make_run(
        tmp_path,
        [
            _ok("SYN-000001"),
            _failed("SYN-000002", extraction.STATUS_PARSE_FAILED),
            _failed("SYN-000003", extraction.STATUS_INPUT_ERROR),
            _failed("SYN-000004", extraction.STATUS_INFERENCE_ERROR),
        ],
        count=4,
    )

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.ok_count == 1
    assert metrics.parse_failed_count == 1
    assert metrics.input_error_count == 1
    assert metrics.inference_error_count == 1
    assert metrics.total_document_count == 4


def test_parse_rate_only_counts_documents_that_reached_the_parser(
    tmp_path: Path,
) -> None:
    """An input error never produced a response, so it is not a parse failure."""
    run_path = _make_run(
        tmp_path,
        [_ok("SYN-000001"), _failed("SYN-000002", extraction.STATUS_INPUT_ERROR)],
    )

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.json_parse_rate.numerator == 1
    assert metrics.json_parse_rate.denominator == 1


def test_a_rate_with_no_denominator_is_null(tmp_path: Path) -> None:
    run_path = _make_run(
        tmp_path,
        [
            _failed("SYN-000001", extraction.STATUS_INPUT_ERROR),
            _failed("SYN-000002", extraction.STATUS_INPUT_ERROR),
        ],
    )

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.json_parse_rate.value is None
    assert metrics.json_parse_rate.denominator == 0
    assert json.loads(json.dumps(metrics.as_dict()))["json_parse_rate"]["value"] is None


# --- Field level scoring ---------------------------------------------------


def test_a_schema_failure_still_earns_field_credit(tmp_path: Path) -> None:
    """SPEC.md 12: field metrics score candidate_fields, not the prediction."""
    candidate = dict(TRUTH) | {"total_amount": "120,000", "vat": 10}
    run_path = _make_run(
        tmp_path,
        [
            _ok(
                "SYN-000001",
                candidate,
                status=extraction.STATUS_SCHEMA_VALIDATION_FAILED,
                schema_validation_success=False,
                prediction=None,
                validation={
                    "missing_fields": [],
                    "unexpected_fields": ["vat"],
                    "type_errors": [],
                },
            ),
            _ok("SYN-000002"),
        ],
    )

    metrics = evaluation.evaluate_run(run_path)
    by_field = {metric.name: metric for metric in metrics.fields}

    # "120,000" normalizes to 120000 and matches, even though the type was wrong.
    assert by_field["total_amount"].exact_match.value == 1.0
    # But the document is not accurate, because its structure was wrong.
    assert metrics.document_accuracy.numerator == 1
    assert metrics.schema_validation_failed_count == 1


def test_a_pipeline_failure_counts_every_field_as_a_miss(tmp_path: Path) -> None:
    run_path = _make_run(
        tmp_path,
        [_ok("SYN-000001"), _failed("SYN-000002", extraction.STATUS_PARSE_FAILED)],
    )

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.field_exact_match.numerator == 6
    assert metrics.field_exact_match.denominator == 12
    assert metrics.document_accuracy.value == 0.5


def test_missing_counts_only_where_the_truth_had_a_value(tmp_path: Path) -> None:
    candidate = dict(TRUTH) | {"supplier": None}
    run_path = _make_run(tmp_path, [_ok("SYN-000001", candidate), _ok("SYN-000002")])

    metrics = evaluation.evaluate_run(run_path)
    by_field = {metric.name: metric for metric in metrics.fields}

    assert by_field["supplier"].missing.numerator == 1
    assert by_field["supplier"].missing.denominator == 2
    # reference_note is null in the truth, so it is never a missing candidate.
    assert by_field["reference_note"].missing.denominator == 0


def test_hallucination_counts_only_where_the_truth_was_null(tmp_path: Path) -> None:
    candidate = dict(TRUTH) | {"reference_note": "TEST-NOTE-0001"}
    run_path = _make_run(tmp_path, [_ok("SYN-000001", candidate), _ok("SYN-000002")])

    metrics = evaluation.evaluate_run(run_path)
    by_field = {metric.name: metric for metric in metrics.fields}

    assert by_field["reference_note"].hallucination.numerator == 1
    assert by_field["reference_note"].hallucination.denominator == 2
    assert metrics.hallucination_rate.numerator == 1


def test_unexpected_fields_are_counted_apart_from_hallucination(
    tmp_path: Path,
) -> None:
    """SPEC.md 12: a key outside the schema must not enter that denominator."""
    candidate = dict(TRUTH) | {"vat": 10, "tax_code": "A"}
    run_path = _make_run(tmp_path, [_ok("SYN-000001", candidate), _ok("SYN-000002")])

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.unexpected_field_count == 2
    assert metrics.documents_with_unexpected_fields.numerator == 1
    assert metrics.documents_with_unexpected_fields.denominator == 2
    assert metrics.hallucination_rate.numerator == 0


def test_document_accuracy_ignores_optional_fields(tmp_path: Path) -> None:
    """Only required fields decide whether a document is accurate."""
    candidate = dict(TRUTH) | {"reference_note": "TEST-NOTE-0001"}
    run_path = _make_run(tmp_path, [_ok("SYN-000001", candidate), _ok("SYN-000002")])

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.document_accuracy.value == 1.0


def test_a_wrong_required_field_fails_the_document(tmp_path: Path) -> None:
    candidate = dict(TRUTH) | {"invoice_no": "TEST-2026-9999"}
    run_path = _make_run(tmp_path, [_ok("SYN-000001", candidate), _ok("SYN-000002")])

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.document_accuracy.numerator == 1


# --- Runtime ---------------------------------------------------------------


def test_latency_and_vram_come_from_the_ledger(tmp_path: Path) -> None:
    first = _ok("SYN-000001")
    first["runtime"] = {"latency_ms": 1000, "peak_vram_mb": 100}
    second = _ok("SYN-000002")
    second["runtime"] = {"latency_ms": 3000, "peak_vram_mb": 300}
    run_path = _make_run(tmp_path, [first, second])

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.avg_latency_ms == 2000
    assert metrics.peak_vram_mb == 300


def test_p95_uses_the_nearest_rank(tmp_path: Path) -> None:
    values = [float(index) for index in range(1, 21)]

    assert evaluation._nearest_rank_p95(values) == 19.0
    assert evaluation._nearest_rank_p95([5.0]) == 5.0
    assert evaluation._nearest_rank_p95([]) is None


def test_throughput_excludes_documents_skipped_by_resume(tmp_path: Path) -> None:
    run_path = _make_run(tmp_path, [_ok("SYN-000001"), _ok("SYN-000002")])
    metadata = run_artifacts.read_metadata(run_path)
    metadata["processed_count"] = 1
    metadata["run_wall_time_ms"] = 60000
    run_artifacts.write_metadata(run_path, metadata)

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.documents_per_minute == 1.0


def test_cost_is_only_reported_when_configured(tmp_path: Path) -> None:
    run_path = _make_run(tmp_path, [_ok("SYN-000001"), _ok("SYN-000002")])

    assert evaluation.evaluate_run(run_path).estimated_cost_per_document is None


# --- Guard rails -----------------------------------------------------------


def test_an_unfinished_run_is_refused(tmp_path: Path) -> None:
    run_path = _make_run(tmp_path, [_ok("SYN-000001")])

    with pytest.raises(evaluation.EvaluationError, match="have no prediction"):
        evaluation.evaluate_run(run_path)


def test_an_edited_snapshot_is_refused(tmp_path: Path) -> None:
    run_path = _make_run(tmp_path, [_ok("SYN-000001"), _ok("SYN-000002")])
    (run_path / "schema.yaml").write_text("version: tampered\n", encoding="utf-8")

    with pytest.raises(run_artifacts.RunArtifactError, match="no longer match"):
        evaluation.evaluate_run(run_path)


def test_a_missing_run_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(evaluation.EvaluationError, match="run directory not found"):
        evaluation.evaluate_run(tmp_path / "absent")


def test_the_latest_attempt_is_scored(tmp_path: Path) -> None:
    failed = _failed("SYN-000001", extraction.STATUS_INFERENCE_ERROR)
    retried = _ok("SYN-000001")
    retried["attempt"] = 2
    run_path = _make_run(tmp_path, [failed, retried, _ok("SYN-000002")])

    metrics = evaluation.evaluate_run(run_path)

    assert metrics.ok_count == 2
    assert metrics.inference_error_count == 0


# --- Artifacts -------------------------------------------------------------


def test_all_evaluation_artifacts_are_written(tmp_path: Path) -> None:
    run_path = _make_run(tmp_path, [_ok("SYN-000001"), _ok("SYN-000002")])
    metrics = evaluation.evaluate_run(run_path)

    written = evaluation.write_artifacts(run_path, metrics)

    for name in ("metrics", "field_metrics", "evaluation_errors", "summary"):
        assert written[name].is_file(), name
    assert (run_path / "metrics.json").is_file()
    assert (run_path / "field_metrics.csv").is_file()
    assert (run_path / "summary.md").is_file()


def test_field_metrics_csv_has_one_row_per_field(tmp_path: Path) -> None:
    run_path = _make_run(tmp_path, [_ok("SYN-000001"), _ok("SYN-000002")])
    evaluation.write_artifacts(run_path, evaluation.evaluate_run(run_path))

    with (run_path / "field_metrics.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [row["field"] for row in rows] == [
        "invoice_no", "date", "supplier", "currency", "total_amount", "reference_note"
    ]
    assert rows[0]["exact_match_rate"] == "1.000000"


def test_mismatches_are_listed_with_both_forms(tmp_path: Path) -> None:
    candidate = dict(TRUTH) | {"supplier": "EXAMPLE-SUPPLIER-999"}
    run_path = _make_run(tmp_path, [_ok("SYN-000001", candidate), _ok("SYN-000002")])
    evaluation.write_artifacts(run_path, evaluation.evaluate_run(run_path))

    entries = run_artifacts.read_jsonl(run_path / "evaluation_errors.jsonl")

    assert len(entries) == 1
    assert entries[0]["field"] == "supplier"
    assert entries[0]["ground_truth"] == "EXAMPLE-SUPPLIER-001"
    assert entries[0]["candidate"] == "EXAMPLE-SUPPLIER-999"
    assert "ground_truth_normalized" in entries[0]


def test_the_summary_states_no_verdict(tmp_path: Path) -> None:
    """SPEC.md 12: metrics are reported, a pass or fail is not invented."""
    run_path = _make_run(tmp_path, [_ok("SYN-000001"), _ok("SYN-000002")])
    evaluation.write_artifacts(run_path, evaluation.evaluate_run(run_path))

    summary = (run_path / "summary.md").read_text(encoding="utf-8")

    assert "No pass or fail verdict" in summary
    assert "document_accuracy" in summary
    assert "PASS" not in summary and "FAIL" not in summary


def test_metrics_json_is_serialisable_and_carries_counts(tmp_path: Path) -> None:
    run_path = _make_run(tmp_path, [_ok("SYN-000001"), _ok("SYN-000002")])
    evaluation.write_artifacts(run_path, evaluation.evaluate_run(run_path))

    loaded = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))

    assert loaded["counts"]["total_document_count"] == 2
    assert loaded["field_exact_match"]["numerator"] == 12
    assert loaded["field_exact_match"]["denominator"] == 12
    assert len(loaded["field_metrics"]) == 6
