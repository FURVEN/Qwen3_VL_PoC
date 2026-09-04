"""Manifest contract tests (SPEC.md 19).

The manifest is the only source of ground truth, so a malformed record must stop
a run rather than quietly skew every metric.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src import config, manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _record(**overrides: Any) -> manifest.ManifestRecord:
    base: dict[str, Any] = {
        "document_id": "SYN-000001",
        "image_path": "data/synthetic/images/SYN-000001.png",
        "document_type": "synthetic_invoice",
        "ground_truth": {
            "invoice_no": "TEST-2026-0001",
            "date": "2026-08-26",
            "supplier": "EXAMPLE-SUPPLIER-001",
            "currency": "KRW",
            "total_amount": 120000,
            "reference_note": None,
        },
        "split": "test",
        "dataset_version": "synthetic-invoice-v1",
        "template_id": "invoice-v1",
        "seed": 276184511481773,
        "generator_version": "1",
        "pii_scan_version": "1",
        "image_sha256": "a" * 64,
        "synthetic": True,
        "pii_scan_passed": True,
        "generation": {"base_seed": 20260826},
    }
    base.update(overrides)
    return manifest.ManifestRecord(**base)


def _write_raw(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )


def _as_dict(**overrides: Any) -> dict[str, Any]:
    data = manifest.record_to_dict(_record())
    data.update(overrides)
    return data


# --- Round trip ------------------------------------------------------------


def test_write_then_read_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    records = [_record(), _record(document_id="SYN-000002")]

    assert manifest.write_manifest(path, records) == 2
    assert manifest.read_manifest(path) == tuple(records)


def test_written_manifest_uses_lf_endings(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    manifest.write_manifest(path, [_record()])

    assert b"\r" not in path.read_bytes()


def test_field_order_is_stable(tmp_path: Path) -> None:
    """A regenerated manifest should diff cleanly against an older one."""
    path = tmp_path / "manifest.jsonl"
    manifest.write_manifest(path, [_record()])

    keys = list(json.loads(path.read_text(encoding="utf-8")).keys())
    assert keys[:4] == ["document_id", "image_path", "document_type", "ground_truth"]


# --- Structural failures ---------------------------------------------------


def test_duplicate_document_id_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    _write_raw(path, [_as_dict(), _as_dict()])

    with pytest.raises(manifest.ManifestError, match="duplicate document_id"):
        manifest.read_manifest(path)


def test_invalid_json_line_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text("{not json}\n", encoding="utf-8", newline="\n")

    with pytest.raises(manifest.ManifestError, match="invalid JSON"):
        manifest.read_manifest(path)


def test_non_object_line_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text("[1, 2, 3]\n", encoding="utf-8", newline="\n")

    with pytest.raises(manifest.ManifestError, match="must be a JSON object"):
        manifest.read_manifest(path)


def test_missing_field_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    data = _as_dict()
    del data["image_sha256"]
    _write_raw(path, [data])

    with pytest.raises(manifest.ManifestError, match="missing field"):
        manifest.read_manifest(path)


def test_unknown_split_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    _write_raw(path, [_as_dict(split="holdout")])

    with pytest.raises(manifest.ManifestError, match="'split' must be one of"):
        manifest.read_manifest(path)


def test_uppercase_hash_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    _write_raw(path, [_as_dict(image_sha256="A" * 64)])

    with pytest.raises(manifest.ManifestError, match="lowercase hex"):
        manifest.read_manifest(path)


def test_non_synthetic_record_is_rejected(tmp_path: Path) -> None:
    """Only synthetic data may ever appear in a manifest (SPEC.md 4)."""
    path = tmp_path / "manifest.jsonl"
    _write_raw(path, [_as_dict(synthetic=False)])

    with pytest.raises(manifest.ManifestError, match="'synthetic' must be true"):
        manifest.read_manifest(path)


def test_record_that_failed_the_privacy_scan_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    _write_raw(path, [_as_dict(pii_scan_passed=False)])

    with pytest.raises(manifest.ManifestError, match="excluded from the manifest"):
        manifest.read_manifest(path)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(manifest.ManifestError, match="manifest not found"):
        manifest.read_manifest(tmp_path / "absent.jsonl")


def test_empty_manifest_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n\n", encoding="utf-8", newline="\n")

    with pytest.raises(manifest.ManifestError, match="contains no records"):
        manifest.read_manifest(path)


def test_all_bad_lines_are_reported_together(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    _write_raw(
        path,
        [
            _as_dict(document_id="SYN-000001", split="holdout"),
            _as_dict(document_id="SYN-000002", image_sha256="short"),
        ],
    )

    with pytest.raises(manifest.ManifestError) as excinfo:
        manifest.read_manifest(path)

    message = str(excinfo.value)
    assert "'split' must be one of" in message
    assert "lowercase hex" in message


# --- Split selection -------------------------------------------------------


def test_split_filter_selects_only_that_split(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    manifest.write_manifest(
        path,
        [
            _record(document_id="SYN-000001", split="test"),
            _record(document_id="SYN-000002", split="train"),
        ],
    )

    selected = manifest.read_manifest(path, split="test")

    assert [record.document_id for record in selected] == ["SYN-000001"]


def test_empty_split_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    manifest.write_manifest(path, [_record(split="test")])

    with pytest.raises(manifest.ManifestError, match="no records in split"):
        manifest.read_manifest(path, split="train")


def test_unknown_split_argument_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    manifest.write_manifest(path, [_record()])

    with pytest.raises(manifest.ManifestError, match="is not a valid split"):
        manifest.read_manifest(path, split="holdout")


# --- Ground truth against the schema ---------------------------------------


@pytest.fixture
def field_spec() -> config.SchemaConfig:
    """Manifest validation reads the saved file directly, not a runtime spec."""
    return config.load_schema_config(REPO_ROOT / "configs" / "schema.yaml")


def test_valid_ground_truth_passes(field_spec: config.SchemaConfig) -> None:
    manifest.validate_against_schema([_record()], field_spec)


def test_missing_ground_truth_field_is_rejected(field_spec: config.SchemaConfig) -> None:
    truth = dict(_record().ground_truth)
    del truth["currency"]

    with pytest.raises(manifest.ManifestError, match="missing 'currency'"):
        manifest.validate_against_schema([_record(ground_truth=truth)], field_spec)


def test_extra_ground_truth_field_is_rejected(field_spec: config.SchemaConfig) -> None:
    truth = dict(_record().ground_truth) | {"tax_amount": 10}

    with pytest.raises(manifest.ManifestError, match="not in the schema"):
        manifest.validate_against_schema([_record(ground_truth=truth)], field_spec)


def test_wrong_ground_truth_type_is_rejected(field_spec: config.SchemaConfig) -> None:
    truth = dict(_record().ground_truth) | {"total_amount": "120000"}

    with pytest.raises(manifest.ManifestError, match="is str but the schema says"):
        manifest.validate_against_schema([_record(ground_truth=truth)], field_spec)


def test_boolean_is_not_accepted_for_an_integer_field(
    field_spec: config.SchemaConfig,
) -> None:
    truth = dict(_record().ground_truth) | {"total_amount": True}

    with pytest.raises(manifest.ManifestError, match="is a boolean"):
        manifest.validate_against_schema([_record(ground_truth=truth)], field_spec)


def test_null_is_allowed_for_any_field(field_spec: config.SchemaConfig) -> None:
    truth = dict(_record().ground_truth) | {"total_amount": None}

    manifest.validate_against_schema([_record(ground_truth=truth)], field_spec)


def test_document_type_mismatch_is_rejected(field_spec: config.SchemaConfig) -> None:
    with pytest.raises(manifest.ManifestError, match="does not match schema"):
        manifest.validate_against_schema(
            [_record(document_type="synthetic_receipt")], field_spec
        )
