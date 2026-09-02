"""The manifest record contract (SPEC.md 5).

``manifest.jsonl`` is the single source of truth for image paths, ground truth,
split and generation metadata. There is no separate ``ground_truth.jsonl``.

This module owns the record shape and nothing else: the generator writes
records through it, the baseline runner reads them, and evaluation reads the
run snapshot through it. Keeping one definition here is what stops the three
callers from drifting apart, and it is the contract Phase 2 training data
conversion consumes, so fields may be added but never removed or repurposed.

Note on structure: SPEC.md 14 does not list this module. It exists because the
alternative was duplicating the same validation in three places.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence

from src.config import SPLIT_NAMES, SchemaConfig

__all__ = [
    "ManifestError",
    "ManifestRecord",
    "record_to_dict",
    "record_from_dict",
    "write_manifest",
    "read_manifest",
    "validate_against_schema",
]

_SHA256_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")

# Order is fixed so a regenerated manifest diffs cleanly against an older one.
_FIELD_ORDER: Final[tuple[str, ...]] = (
    "document_id",
    "image_path",
    "document_type",
    "ground_truth",
    "split",
    "dataset_version",
    "template_id",
    "seed",
    "generator_version",
    "pii_scan_version",
    "image_sha256",
    "synthetic",
    "pii_scan_passed",
    "generation",
)

_PYTHON_TYPES: Final[Mapping[str, tuple[type, ...]]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
}


class ManifestError(Exception):
    """A manifest file or record is malformed or internally inconsistent."""


@dataclass(frozen=True)
class ManifestRecord:
    """One synthetic document: its image, its ground truth and its provenance."""

    document_id: str
    image_path: str
    document_type: str
    ground_truth: Mapping[str, Any]
    split: str
    dataset_version: str
    template_id: str
    seed: int
    generator_version: str
    pii_scan_version: str
    image_sha256: str
    synthetic: bool
    pii_scan_passed: bool
    generation: Mapping[str, Any]


def record_to_dict(record: ManifestRecord) -> dict[str, Any]:
    """Serialise a record with the field order fixed by ``_FIELD_ORDER``."""
    return {
        "document_id": record.document_id,
        "image_path": record.image_path,
        "document_type": record.document_type,
        "ground_truth": dict(record.ground_truth),
        "split": record.split,
        "dataset_version": record.dataset_version,
        "template_id": record.template_id,
        "seed": record.seed,
        "generator_version": record.generator_version,
        "pii_scan_version": record.pii_scan_version,
        "image_sha256": record.image_sha256,
        "synthetic": record.synthetic,
        "pii_scan_passed": record.pii_scan_passed,
        "generation": dict(record.generation),
    }


def record_from_dict(data: Mapping[str, Any], *, where: str) -> ManifestRecord:
    """Validate one decoded record. ``where`` identifies it in error messages."""
    errors: list[str] = []

    missing = [key for key in _FIELD_ORDER if key not in data]
    if missing:
        raise ManifestError(f"{where}: missing field(s) {missing}")

    def text(key: str) -> str:
        value = data[key]
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{where}: '{key}' must be a non-empty string")
            return ""
        return value

    document_id = text("document_id")
    image_path = text("image_path")
    document_type = text("document_type")
    dataset_version = text("dataset_version")
    template_id = text("template_id")
    generator_version = text("generator_version")
    pii_scan_version = text("pii_scan_version")

    split = data["split"]
    if split not in SPLIT_NAMES:
        errors.append(f"{where}: 'split' must be one of {list(SPLIT_NAMES)}, got {split!r}")

    seed = data["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        errors.append(f"{where}: 'seed' must be a non-negative integer, got {seed!r}")

    image_sha256 = data["image_sha256"]
    if not isinstance(image_sha256, str) or not _SHA256_PATTERN.match(image_sha256):
        errors.append(f"{where}: 'image_sha256' must be 64 lowercase hex characters")

    ground_truth = data["ground_truth"]
    if not isinstance(ground_truth, dict):
        errors.append(f"{where}: 'ground_truth' must be a mapping")
        ground_truth = {}

    generation = data["generation"]
    if not isinstance(generation, dict):
        errors.append(f"{where}: 'generation' must be a mapping")
        generation = {}

    # These two are assertions about the dataset, not preferences: a record that
    # is not synthetic, or that failed the privacy scan, must never be in a
    # manifest at all (SPEC.md 4, 16).
    if data["synthetic"] is not True:
        errors.append(f"{where}: 'synthetic' must be true")
    if data["pii_scan_passed"] is not True:
        errors.append(
            f"{where}: 'pii_scan_passed' must be true; records that fail the "
            "privacy scan are excluded from the manifest"
        )

    if errors:
        raise ManifestError("\n".join(errors))

    return ManifestRecord(
        document_id=document_id,
        image_path=image_path,
        document_type=document_type,
        ground_truth=ground_truth,
        split=split,
        dataset_version=dataset_version,
        template_id=template_id,
        seed=seed,
        generator_version=generator_version,
        pii_scan_version=pii_scan_version,
        image_sha256=image_sha256,
        synthetic=True,
        pii_scan_passed=True,
        generation=generation,
    )


def write_manifest(path: Path, records: Iterable[ManifestRecord]) -> int:
    """Write records as JSONL with LF endings. Returns the number written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record_to_dict(record), ensure_ascii=False))
            handle.write("\n")
            count += 1
    return count


def read_manifest(
    path: Path, *, split: str | None = None
) -> tuple[ManifestRecord, ...]:
    """Read and validate a manifest, optionally keeping only one split.

    Duplicate ``document_id`` values are an error before anything runs, because
    predictions and metrics are keyed by that id.
    """
    if not path.is_file():
        raise ManifestError(f"{path}: manifest not found")
    if split is not None and split not in SPLIT_NAMES:
        raise ManifestError(f"'{split}' is not a valid split; expected one of {list(SPLIT_NAMES)}")

    records: list[ManifestRecord] = []
    seen: dict[str, int] = {}
    errors: list[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            where = f"{path}:{line_number}"
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{where}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(decoded, dict):
                errors.append(f"{where}: each line must be a JSON object")
                continue
            try:
                record = record_from_dict(decoded, where=where)
            except ManifestError as exc:
                errors.append(str(exc))
                continue
            if record.document_id in seen:
                errors.append(
                    f"{where}: duplicate document_id {record.document_id!r}, "
                    f"first seen on line {seen[record.document_id]}"
                )
                continue
            seen[record.document_id] = line_number
            records.append(record)

    if errors:
        raise ManifestError("\n".join(errors))
    if not records:
        raise ManifestError(f"{path}: contains no records")

    if split is not None:
        selected = tuple(record for record in records if record.split == split)
        if not selected:
            raise ManifestError(f"{path}: no records in split {split!r}")
        return selected
    return tuple(records)


def validate_against_schema(
    records: Sequence[ManifestRecord], schema: SchemaConfig
) -> None:
    """Check every ground truth against the schema keys and types.

    Ground truth that does not match the schema would make every metric
    meaningless, so this runs before a baseline rather than during scoring.
    """
    errors: list[str] = []
    expected = set(schema.field_names)

    for record in records:
        if record.document_type != schema.document_type:
            errors.append(
                f"{record.document_id}: document_type {record.document_type!r} "
                f"does not match schema {schema.document_type!r}"
            )
        present = set(record.ground_truth)
        for name in sorted(expected - present):
            errors.append(f"{record.document_id}: ground_truth is missing {name!r}")
        for name in sorted(present - expected):
            errors.append(
                f"{record.document_id}: ground_truth has {name!r}, which is not in "
                f"the schema"
            )
        for field in schema.fields:
            if field.name not in record.ground_truth:
                continue
            value = record.ground_truth[field.name]
            if value is None:
                continue
            allowed = _PYTHON_TYPES[field.type]
            # bool is a subclass of int; only a boolean field may be a bool.
            if isinstance(value, bool) and field.type != "boolean":
                errors.append(
                    f"{record.document_id}: ground_truth.{field.name} is a boolean "
                    f"but the schema says {field.type!r}"
                )
            elif not isinstance(value, allowed):
                errors.append(
                    f"{record.document_id}: ground_truth.{field.name} is "
                    f"{type(value).__name__} but the schema says {field.type!r}"
                )

    if errors:
        raise ManifestError("\n".join(errors))
