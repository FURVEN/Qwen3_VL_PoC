"""Synthetic dataset generator tests (SPEC.md 19).

The load-bearing property is reproducibility: the same seed, config, font and
Pillow version must produce the same manifest and the same image bytes, because
a baseline run is only comparable against a dataset that can be rebuilt.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pytest

from src import config, manifest, privacy_scan

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG = REPO_ROOT / "configs" / "dataset.yaml"

# The generator is a script, not a package module, so it is loaded by path.
_SPEC = importlib.util.spec_from_file_location(
    "generate_synthetic_dataset", REPO_ROOT / "scripts" / "generate_synthetic_dataset.py"
)
assert _SPEC is not None and _SPEC.loader is not None
generator = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = generator
_SPEC.loader.exec_module(generator)

SEED = 4242
COUNT = 3


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Path]]:
    """Generate the same dataset twice, into two directories."""
    first = tmp_path_factory.mktemp("first")
    second = tmp_path_factory.mktemp("second")
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        for output_dir in (first, second):
            generator.generate(
                dataset_config_path=DATASET_CONFIG,
                count=COUNT,
                seed=SEED,
                output_dir=output_dir,
            )
    finally:
        os.chdir(previous)
    yield first, second


def _records(root: Path) -> tuple[manifest.ManifestRecord, ...]:
    return manifest.read_manifest(root / "manifest.jsonl")


def _comparable(record: manifest.ManifestRecord) -> dict[str, Any]:
    """A record without the fields that legitimately differ per directory."""
    data = manifest.record_to_dict(record)
    del data["image_path"]
    return data


# --- Reproducibility -------------------------------------------------------


def test_same_seed_reproduces_the_manifest(runs: tuple[Path, Path]) -> None:
    first, second = runs

    assert [_comparable(r) for r in _records(first)] == [
        _comparable(r) for r in _records(second)
    ]


def test_same_seed_reproduces_the_image_bytes(runs: tuple[Path, Path]) -> None:
    first, second = runs

    for record in _records(first):
        name = Path(record.image_path).name
        assert (first / "images" / name).read_bytes() == (
            second / "images" / name
        ).read_bytes(), f"{name} differs between two identical runs"


def test_recorded_hash_matches_the_image_file(runs: tuple[Path, Path]) -> None:
    first, _ = runs

    for record in _records(first):
        image = first / "images" / Path(record.image_path).name
        assert record.image_sha256 == hashlib.sha256(image.read_bytes()).hexdigest()


def test_a_different_seed_changes_the_data(tmp_path: Path) -> None:
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        generator.generate(
            dataset_config_path=DATASET_CONFIG, count=COUNT, seed=SEED + 1,
            output_dir=tmp_path,
        )
    finally:
        os.chdir(previous)

    seeds = {record.seed for record in _records(tmp_path)}
    assert seeds != {generator.derive_seed(SEED, index) for index in range(COUNT)}


def test_derived_seed_is_stable_and_json_safe() -> None:
    assert generator.derive_seed(20260826, 0) == generator.derive_seed(20260826, 0)
    assert generator.derive_seed(20260826, 0) != generator.derive_seed(20260826, 1)
    assert 0 <= generator.derive_seed(20260826, 0) < 2**53


# --- Record content --------------------------------------------------------


def test_ground_truth_matches_the_schema(runs: tuple[Path, Path]) -> None:
    first, _ = runs
    schema = config.load_schema_config(REPO_ROOT / "configs" / "schema.yaml")

    manifest.validate_against_schema(_records(first), schema)


def test_total_amount_equals_the_sum_of_the_rendered_rows() -> None:
    """A total the line items do not add up to would be an unreadable document."""
    dataset = config.load_dataset_config(DATASET_CONFIG)
    schema = config.load_schema_config(REPO_ROOT / "configs" / "schema.yaml")

    for index in range(10):
        record = generator.build_source_record(index, SEED, dataset.generator, schema)
        assert record.ground_truth["total_amount"] == sum(
            item.amount for item in record.line_items
        )
        assert record.line_items


def test_dates_use_a_configured_format() -> None:
    """Every generated date must be parseable by the evaluation normalizer."""
    dataset = config.load_dataset_config(DATASET_CONFIG)
    schema = config.load_schema_config(REPO_ROOT / "configs" / "schema.yaml")
    formats = dataset.generator.date_formats

    for index in range(20):
        record = generator.build_source_record(index, SEED, dataset.generator, schema)
        value = record.ground_truth["date"]
        parsed = [fmt for fmt in formats if _parses(value, fmt)]
        assert parsed, f"{value!r} matches none of {formats}"


def _parses(value: str, fmt: str) -> bool:
    try:
        datetime.strptime(value, fmt)
    except ValueError:
        return False
    return True


def test_values_are_test_only_identifiers() -> None:
    dataset = config.load_dataset_config(DATASET_CONFIG)
    schema = config.load_schema_config(REPO_ROOT / "configs" / "schema.yaml")

    for index in range(10):
        truth = generator.build_source_record(
            index, SEED, dataset.generator, schema
        ).ground_truth
        assert truth["invoice_no"].startswith("TEST-")
        assert truth["supplier"].startswith("EXAMPLE-SUPPLIER-")
        assert truth["currency"] in dataset.generator.currencies
        assert truth["reference_note"] is None or truth["reference_note"].startswith("TEST-")


def test_optional_field_is_sometimes_omitted() -> None:
    dataset = config.load_dataset_config(DATASET_CONFIG)
    schema = config.load_schema_config(REPO_ROOT / "configs" / "schema.yaml")

    notes = [
        generator.build_source_record(index, SEED, dataset.generator, schema)
        .ground_truth["reference_note"]
        for index in range(60)
    ]
    assert any(note is None for note in notes)
    assert any(note is not None for note in notes)


# --- Privacy scan integration ----------------------------------------------


def test_scan_report_is_written(runs: tuple[Path, Path]) -> None:
    first, _ = runs
    report = json.loads((first / "privacy_scan_report.json").read_text(encoding="utf-8"))

    assert report["documents_generated"] == COUNT
    assert report["documents_accepted"] == COUNT
    assert report["documents_rejected"] == 0
    assert report["rule_ids"]


def test_generated_documents_pass_the_scan(runs: tuple[Path, Path]) -> None:
    """The generator must not emit values its own scan would reject."""
    first, _ = runs
    rules = privacy_scan.validate_rule_ids(privacy_scan.RULE_IDS)

    for record in _records(first):
        result = privacy_scan.scan_values(
            dict(record.ground_truth), rules=rules, version="1"
        )
        assert result.passed, [f.location for f in result.findings]


def test_a_flagged_record_is_excluded_and_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record that trips a rule must never reach the manifest (SPEC.md 16)."""
    dataset = config.load_dataset_config(DATASET_CONFIG)
    schema = config.load_schema_config(REPO_ROOT / "configs" / "schema.yaml")
    original = generator.build_source_record

    def poisoned(index: int, base_seed: int, settings: Any, schema_arg: Any) -> Any:
        record = original(index, base_seed, settings, schema_arg)
        if index != 1:
            return record
        truth = dict(record.ground_truth)
        truth["supplier"] = "billing@example.com"
        return type(record)(
            document_id=record.document_id,
            seed=record.seed,
            ground_truth=truth,
            line_items=record.line_items,
        )

    monkeypatch.setattr(generator, "build_source_record", poisoned)
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        summary = generator.generate(
            dataset_config_path=DATASET_CONFIG, count=3, seed=SEED, output_dir=tmp_path
        )
    finally:
        os.chdir(previous)

    assert summary["documents_accepted"] == 2
    assert summary["documents_rejected"] == 1
    ids = {record.document_id for record in _records(tmp_path)}
    assert "SYN-000002" not in ids

    report = json.loads((tmp_path / "privacy_scan_report.json").read_text(encoding="utf-8"))
    assert report["rejected"][0]["document_id"] == "SYN-000002"
    assert report["rejected"][0]["findings"][0]["rule_id"] == "email"
    assert "billing@example.com" not in json.dumps(report)


# --- Splits ----------------------------------------------------------------


def test_split_allocation_follows_the_ratios() -> None:
    ratios = config.SplitRatios(train=0.6, validation=0.2, test=0.2)
    assignment = generator.assign_splits(10, ratios)

    assert assignment.count("train") == 6
    assert assignment.count("validation") == 2
    assert assignment.count("test") == 2


def test_split_allocation_covers_every_document() -> None:
    ratios = config.SplitRatios(train=0.34, validation=0.33, test=0.33)
    assignment = generator.assign_splits(7, ratios)

    assert len(assignment) == 7


def test_default_config_puts_everything_in_test(runs: tuple[Path, Path]) -> None:
    first, _ = runs

    assert {record.split for record in _records(first)} == {"test"}


# --- Font glyph coverage ---------------------------------------------------


def test_missing_glyphs_are_detected() -> None:
    """DejaVu Sans has no Hangul, so Korean text must be refused up front."""
    font = generator.load_font(REPO_ROOT / "assets" / "fonts" / "DejaVuSans.ttf", 24)

    assert generator.missing_glyphs(font, "INVOICE 2026") == ()
    assert generator.missing_glyphs(font, "가나") == ("가", "나")


def test_missing_font_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(generator.GeneratorError, match="font cannot be loaded"):
        generator.load_font(tmp_path / "absent.ttf", 24)


# --- CLI -------------------------------------------------------------------


def test_count_override_wins_over_the_config_default(tmp_path: Path) -> None:
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        summary = generator.generate(
            dataset_config_path=DATASET_CONFIG, count=1, seed=SEED, output_dir=tmp_path
        )
    finally:
        os.chdir(previous)

    assert summary["documents_generated"] == 1
    assert len(_records(tmp_path)) == 1


def test_zero_count_is_rejected(tmp_path: Path) -> None:
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        with pytest.raises(generator.GeneratorError, match="count must be at least 1"):
            generator.generate(
                dataset_config_path=DATASET_CONFIG, count=0, seed=SEED,
                output_dir=tmp_path,
            )
    finally:
        os.chdir(previous)
