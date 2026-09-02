"""Entry point for synthetic dataset generation (SPEC.md 4, 5, 15).

Produces document images and their ground truth from one source record, runs the
privacy pattern scan, and writes the manifest. It never loads a model.

Determinism: every random draw comes from a generator seeded from the base seed
and the document index, so the same seed, config, font and Pillow version
reproduce the same manifest and the same image bytes. Nothing reads the global
random state.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final, Sequence

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

# Allow `python scripts/generate_synthetic_dataset.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as config_module  # noqa: E402
from src import manifest as manifest_module  # noqa: E402
from src import privacy_scan  # noqa: E402

PAGE_WIDTH: Final[int] = 1000
PAGE_HEIGHT: Final[int] = 1400
PAGE_BACKGROUND: Final[tuple[int, int, int]] = (252, 252, 250)
INK: Final[tuple[int, int, int]] = (24, 24, 28)
MUTED_INK: Final[tuple[int, int, int]] = (90, 90, 98)
WATERMARK_INK: Final[tuple[int, int, int, int]] = (150, 150, 165, 60)

# Rendering a private-use codepoint always produces the font's .notdef box, so
# comparing against it detects a missing glyph without a font parsing library.
_NOTDEF_PROBE: Final[str] = "\uE000"

_MAX_ITEM_UNIT_PRICE: Final[int] = 200_000
_MIN_ITEM_UNIT_PRICE: Final[int] = 100
_MAX_ITEM_QUANTITY: Final[int] = 9

# Every fixed string drawn on the page, glyph-checked together with the
# generated values.
_STATIC_LABELS: Final[str] = (
    "SYNTHETIC INVOICE TEST DOCUMENT - NOT A REAL INVOICE LINE ITEMS "
    "ITEM QTY UNIT AMOUNT Total Amount: TEST SIGNATURE "
    "Invoice No: Date: Supplier: Currency: Reference Note:"
)


class GeneratorError(Exception):
    """Generation cannot proceed: bad font, bad config or an unusable value."""


@dataclass(frozen=True)
class LineItem:
    code: str
    quantity: int
    unit_price: int

    @property
    def amount(self) -> int:
        return self.quantity * self.unit_price


@dataclass(frozen=True)
class SourceRecord:
    """One document's values before rendering. Ground truth comes from here."""

    document_id: str
    seed: int
    ground_truth: dict[str, Any]
    line_items: tuple[LineItem, ...]


@dataclass(frozen=True)
class Variation:
    margin: int
    font_size: int
    rotation: float
    skew: float
    blur: float
    noise_std: float
    jpeg_quality: int
    brightness: float
    contrast: float
    shadow: bool


# --- Font handling ---------------------------------------------------------


def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(str(path), size)
    except OSError as exc:
        raise GeneratorError(f"{path}: font cannot be loaded ({exc})") from exc


def missing_glyphs(font: ImageFont.FreeTypeFont, text: str) -> tuple[str, ...]:
    """Characters the font renders as .notdef, ignoring whitespace."""
    reference = _render_glyph(font, _NOTDEF_PROBE)
    missing: list[str] = []
    for character in sorted(set(text)):
        if character.isspace():
            continue
        if _render_glyph(font, character) == reference:
            missing.append(character)
    return tuple(missing)


def _render_glyph(font: ImageFont.FreeTypeFont, character: str) -> tuple[Any, bytes]:
    mask = font.getmask(character, mode="L")
    return (mask.size, bytes(mask))


# --- Source record generation ----------------------------------------------


def derive_seed(base_seed: int, index: int) -> int:
    """A stable per-document seed. Independent of dict ordering or platform."""
    digest = hashlib.sha256(f"{base_seed}:{index}".encode("utf-8")).digest()
    # 48 bits keeps the value below 2**53, so it survives any JSON reader that
    # stores numbers as doubles, while still being far more entropy than needed.
    return int.from_bytes(digest[:6], "big")


def build_source_record(
    index: int,
    base_seed: int,
    settings: config_module.GeneratorSettings,
    schema: config_module.SchemaConfig,
) -> SourceRecord:
    """Build one record. Every value is a test-only identifier (SPEC.md 4)."""
    seed = derive_seed(base_seed, index)
    rng = random.Random(seed)

    document_id = f"SYN-{index + 1:06d}"
    variations = settings.variations
    row_count = rng.randint(*variations.row_count)

    items = tuple(
        LineItem(
            code=f"ITEM-{rng.randint(1, 999):03d}",
            quantity=rng.randint(1, _MAX_ITEM_QUANTITY),
            unit_price=rng.randint(
                _MIN_ITEM_UNIT_PRICE,
                max(_MIN_ITEM_UNIT_PRICE + 1, _MAX_ITEM_UNIT_PRICE),
            ),
        )
        for _ in range(row_count)
    )
    total_amount = sum(item.amount for item in items)
    low, high = settings.amount_range
    if not low <= total_amount <= high:
        # Keep the rendered rows and the total consistent by scaling the whole
        # invoice rather than silently overriding the total.
        target = rng.randint(low, high)
        scale = target / max(total_amount, 1)
        items = tuple(
            LineItem(
                code=item.code,
                quantity=item.quantity,
                unit_price=max(1, int(item.unit_price * scale)),
            )
            for item in items
        )
        total_amount = sum(item.amount for item in items)

    start = date.fromisoformat(settings.date_range[0])
    end = date.fromisoformat(settings.date_range[1])
    issued = start + timedelta(days=rng.randint(0, (end - start).days))
    date_format = rng.choice(list(settings.date_formats))

    include_note = rng.random() >= variations.optional_field_omit_probability

    ground_truth: dict[str, Any] = {
        "invoice_no": f"TEST-{issued.year}-{index + 1:04d}",
        "date": issued.strftime(date_format),
        "supplier": f"EXAMPLE-SUPPLIER-{rng.randint(1, 999):03d}",
        "currency": rng.choice(list(settings.currencies)),
        "total_amount": total_amount,
        "reference_note": f"TEST-NOTE-{rng.randint(1, 9999):04d}" if include_note else None,
    }

    unexpected = set(ground_truth) ^ set(schema.field_names)
    if unexpected:
        raise GeneratorError(
            f"{document_id}: generated fields do not match the schema; "
            f"differing keys {sorted(unexpected)}"
        )

    return SourceRecord(
        document_id=document_id,
        seed=seed,
        ground_truth=ground_truth,
        line_items=items,
    )


def build_variation(
    rng: random.Random, settings: config_module.GeneratorSettings
) -> Variation:
    ranges = settings.variations
    return Variation(
        margin=rng.randint(*ranges.margin_px),
        font_size=rng.randint(settings.font.min_size, settings.font.max_size),
        rotation=rng.uniform(*ranges.rotation_degrees),
        skew=rng.uniform(*ranges.skew_ratio),
        blur=rng.uniform(*ranges.blur_radius),
        noise_std=rng.uniform(*ranges.gaussian_noise_std),
        jpeg_quality=rng.randint(*ranges.jpeg_quality),
        brightness=rng.uniform(*ranges.brightness_factor),
        contrast=rng.uniform(*ranges.contrast_factor),
        shadow=rng.random() < ranges.shadow_probability,
    )


# --- Rendering -------------------------------------------------------------


def group_digits(value: int) -> str:
    return f"{value:,}"


def document_lines(record: SourceRecord) -> tuple[list[tuple[str, str]], list[str]]:
    """The label/value pairs and the line item rows, as they will be drawn."""
    truth = record.ground_truth
    pairs = [
        ("Invoice No", str(truth["invoice_no"])),
        ("Date", str(truth["date"])),
        ("Supplier", str(truth["supplier"])),
        ("Currency", str(truth["currency"])),
    ]
    if truth["reference_note"] is not None:
        pairs.append(("Reference Note", str(truth["reference_note"])))

    rows = [
        f"{item.code:<12}{item.quantity:>5}{group_digits(item.unit_price):>14}"
        f"{group_digits(item.amount):>16}"
        for item in record.line_items
    ]
    return pairs, rows


def render_document(
    record: SourceRecord,
    variation: Variation,
    font_path: Path,
    watermark: config_module.WatermarkSettings,
    rng: random.Random,
) -> Image.Image:
    """Draw the document, then apply the configured visual degradations."""
    image = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), PAGE_BACKGROUND)
    draw = ImageDraw.Draw(image)

    body = load_font(font_path, variation.font_size)
    title = load_font(font_path, variation.font_size + 14)
    small = load_font(font_path, max(10, variation.font_size - 4))

    margin = variation.margin
    y = margin

    draw.text((margin, y), "SYNTHETIC INVOICE", font=title, fill=INK)
    y += variation.font_size + 34
    draw.text((margin, y), "TEST DOCUMENT - NOT A REAL INVOICE", font=small, fill=MUTED_INK)
    y += variation.font_size + 16
    draw.line([(margin, y), (PAGE_WIDTH - margin, y)], fill=MUTED_INK, width=2)
    y += 26

    pairs, rows = document_lines(record)
    label_x = margin
    value_x = margin + 220
    for label, value in pairs:
        draw.text((label_x, y), f"{label}:", font=body, fill=MUTED_INK)
        draw.text((value_x, y), value, font=body, fill=INK)
        y += variation.font_size + 14

    y += 20
    draw.text((margin, y), "LINE ITEMS", font=body, fill=MUTED_INK)
    y += variation.font_size + 12
    header = f"{'ITEM':<12}{'QTY':>5}{'UNIT':>14}{'AMOUNT':>16}"
    draw.text((margin, y), header, font=small, fill=MUTED_INK)
    y += variation.font_size + 8
    draw.line([(margin, y), (PAGE_WIDTH - margin, y)], fill=MUTED_INK, width=1)
    y += 12
    for row in rows:
        draw.text((margin, y), row, font=small, fill=INK)
        y += variation.font_size + 8

    y += 24
    draw.line([(margin, y), (PAGE_WIDTH - margin, y)], fill=MUTED_INK, width=2)
    y += 20
    draw.text((margin, y), "Total Amount:", font=body, fill=MUTED_INK)
    draw.text(
        (value_x, y),
        group_digits(int(record.ground_truth["total_amount"])),
        font=body,
        fill=INK,
    )

    draw.text((margin, PAGE_HEIGHT - margin - 40), "TEST SIGNATURE", font=small, fill=MUTED_INK)

    if watermark.enabled:
        image = _apply_watermark(image, watermark.text, font_path, variation.font_size)

    return _apply_degradations(image, variation, rng)


def _apply_watermark(
    image: Image.Image, text: str, font_path: Path, font_size: int
) -> Image.Image:
    """Tile the notice diagonally without letting adjacent copies overlap.

    Spacing is derived from the measured text width; a fixed step would make
    long notices collide and render as unreadable glyph soup.
    """
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = load_font(font_path, font_size + 10)
    text_width = int(draw.textlength(text, font=font))
    column_step = text_width + font_size * 6
    row_step = (font_size + 10) * 5
    for row in range(-image.height, image.height * 2, row_step):
        offset = (row // row_step % 2) * (column_step // 2)
        for column in range(-image.width, image.width * 2, column_step):
            draw.text((column + offset, row), text, font=font, fill=WATERMARK_INK)
    layer = layer.rotate(30, resample=Image.Resampling.BICUBIC, expand=False)
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")


def _apply_degradations(
    image: Image.Image, variation: Variation, rng: random.Random
) -> Image.Image:
    if variation.shadow:
        image = _apply_shadow(image, rng)

    image = ImageEnhance.Brightness(image).enhance(variation.brightness)
    image = ImageEnhance.Contrast(image).enhance(variation.contrast)

    if abs(variation.skew) > 1e-6:
        shift = variation.skew * image.height
        image = image.transform(
            image.size,
            Image.Transform.AFFINE,
            (1, variation.skew, -shift / 2, 0, 1, 0),
            resample=Image.Resampling.BICUBIC,
            fillcolor=PAGE_BACKGROUND,
        )

    if abs(variation.rotation) > 1e-6:
        image = image.rotate(
            variation.rotation,
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=PAGE_BACKGROUND,
        )

    if variation.blur > 1e-6:
        image = image.filter(ImageFilter.GaussianBlur(radius=variation.blur))

    if variation.noise_std > 1e-6:
        image = _add_noise(image, variation.noise_std, rng)

    if variation.jpeg_quality < 100:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=variation.jpeg_quality)
        buffer.seek(0)
        image = Image.open(buffer).convert("RGB")

    return image


def _apply_shadow(image: Image.Image, rng: random.Random) -> Image.Image:
    """A soft dark band along one edge, as if the page were lit unevenly."""
    width, height = image.size
    shadow = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(shadow)
    band = rng.randint(width // 6, width // 3)
    if rng.random() < 0.5:
        draw.rectangle([0, 0, band, height], fill=90)
    else:
        draw.rectangle([width - band, 0, width, height], fill=90)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=band / 3))
    dark = Image.new("RGB", (width, height), (0, 0, 0))
    return Image.composite(dark, image, shadow.point(lambda value: value // 2))


def _add_noise(image: Image.Image, std: float, rng: random.Random) -> Image.Image:
    """Add seeded Gaussian noise.

    Pillow's own ``Image.effect_noise`` draws from an unseeded global generator,
    which would make the dataset unreproducible, so the samples are drawn here.
    """
    width, height = image.size
    samples = bytes(
        max(0, min(255, int(rng.gauss(128.0, std)))) for _ in range(width * height)
    )
    noise = Image.frombytes("L", (width, height), samples).convert("RGB")
    # Blending against a mid-grey noise plane keeps the mean brightness stable.
    return Image.blend(image, noise, alpha=0.12)


# --- Split assignment ------------------------------------------------------


def assign_splits(count: int, ratios: config_module.SplitRatios) -> list[str]:
    """Deterministic largest-remainder allocation, in document order."""
    weights = [("train", ratios.train), ("validation", ratios.validation), ("test", ratios.test)]
    exact = [(name, weight * count) for name, weight in weights]
    counts = {name: int(value) for name, value in exact}
    remainder = count - sum(counts.values())
    ordered = sorted(exact, key=lambda item: (item[1] - int(item[1]), item[0]), reverse=True)
    for index in range(remainder):
        counts[ordered[index % len(ordered)][0]] += 1

    assignment: list[str] = []
    for name, _ in weights:
        assignment.extend([name] * counts[name])
    return assignment


# --- Main ------------------------------------------------------------------


def generate(
    *,
    dataset_config_path: Path,
    count: int | None,
    seed: int | None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate the dataset and return a summary of what was written."""
    dataset = config_module.load_dataset_config(dataset_config_path)
    settings = dataset.generator

    schema_path = Path(settings.schema_path)
    if not schema_path.is_absolute():
        schema_path = Path.cwd() / schema_path
    schema = config_module.load_schema_config(schema_path)
    if settings.document_type != schema.document_type:
        raise GeneratorError(
            f"{dataset_config_path}: generator.document_type "
            f"{settings.document_type!r} does not match {schema_path} "
            f"({schema.document_type!r})"
        )

    rules = privacy_scan.validate_rule_ids(dataset.privacy_scan.rule_ids)

    font_path = Path(settings.font.path)
    if not font_path.is_absolute():
        font_path = Path.cwd() / font_path
    if not font_path.is_file():
        raise GeneratorError(f"{font_path}: font file not found")

    base_seed = settings.default_seed if seed is None else seed
    total = settings.default_count if count is None else count
    if total < 1:
        raise GeneratorError(f"count must be at least 1, got {total}")

    root = Path(settings.output_dir) if output_dir is None else output_dir
    if not root.is_absolute():
        root = Path.cwd() / root
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    generation_metadata = {
        "base_seed": base_seed,
        "requested_count": total,
        "font_path": settings.font.path,
        "font_sha256": config_module.sha256_file(font_path),
        "pillow_version": Image.__version__,
        "page_size": [PAGE_WIDTH, PAGE_HEIGHT],
    }

    splits = assign_splits(total, dataset.split)
    records: list[manifest_module.ManifestRecord] = []
    rejected: list[dict[str, Any]] = []

    for index in range(total):
        source = build_source_record(index, base_seed, settings, schema)
        rng = random.Random(source.seed)
        variation = build_variation(rng, settings)

        pairs, rows = document_lines(source)
        rendered_text = (
            [f"{label}: {value}" for label, value in pairs]
            + rows
            + [settings.watermark.text if settings.watermark.enabled else ""]
        )

        scanned: dict[str, Any] = {
            f"ground_truth.{key}": value for key, value in source.ground_truth.items()
        }
        for position, line in enumerate(rendered_text):
            scanned[f"rendered[{position:02d}]"] = line
        scanned["file.name"] = f"{source.document_id}.png"

        result = privacy_scan.scan_values(
            scanned, rules=rules, version=dataset.privacy_scan.version
        )
        if dataset.privacy_scan.enabled and not result.passed:
            rejected.append(
                {
                    "document_id": source.document_id,
                    "findings": [
                        {
                            "rule_id": finding.rule_id,
                            "location": finding.location,
                            "start": finding.start,
                            "length": finding.length,
                        }
                        for finding in result.findings
                    ],
                }
            )
            continue

        all_text = "".join(rendered_text) + _STATIC_LABELS
        body_font = load_font(font_path, variation.font_size)
        missing = missing_glyphs(body_font, all_text)
        if missing:
            raise GeneratorError(
                f"{source.document_id}: font {font_path} has no glyph for "
                f"{missing!r}; pick a font that covers the rendered text"
            )

        image = render_document(source, variation, font_path, settings.watermark, rng)

        image_path = images_dir / f"{source.document_id}.png"
        image.save(image_path, format="PNG", optimize=False)

        records.append(
            manifest_module.ManifestRecord(
                document_id=source.document_id,
                image_path=_relative_path(image_path),
                document_type=schema.document_type,
                ground_truth=source.ground_truth,
                split=splits[index],
                dataset_version=dataset.version,
                template_id=settings.template_id,
                seed=source.seed,
                generator_version=settings.version,
                pii_scan_version=dataset.privacy_scan.version,
                image_sha256=config_module.sha256_file(image_path),
                synthetic=True,
                pii_scan_passed=True,
                generation=generation_metadata,
            )
        )

    manifest_module.validate_against_schema(records, schema)
    manifest_path = root / "manifest.jsonl"
    written = manifest_module.write_manifest(manifest_path, records)

    report_path = root / "privacy_scan_report.json"
    report = {
        "privacy_scan_version": dataset.privacy_scan.version,
        "enabled": dataset.privacy_scan.enabled,
        "rule_ids": list(dataset.privacy_scan.rule_ids),
        "documents_generated": total,
        "documents_accepted": written,
        "documents_rejected": len(rejected),
        "rejected": rejected,
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    return {
        "manifest_path": str(manifest_path),
        "report_path": str(report_path),
        "images_dir": str(images_dir),
        "documents_generated": total,
        "documents_accepted": written,
        "documents_rejected": len(rejected),
        "base_seed": base_seed,
    }


def _relative_path(path: Path) -> str:
    """Manifest paths stay repository-relative with forward slashes."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate the fully synthetic document dataset."
    )
    parser.add_argument("--config", type=Path, required=True, help="dataset config path")
    parser.add_argument("--count", type=int, default=None, help="override generator.default_count")
    parser.add_argument("--seed", type=int, default=None, help="override generator.default_seed")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="override generator.output_dir",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = generate(
            dataset_config_path=args.config,
            count=args.count,
            seed=args.seed,
            output_dir=args.output_dir,
        )
    except (config_module.ConfigError, GeneratorError, manifest_module.ManifestError,
            privacy_scan.PrivacyScanError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    if summary["documents_rejected"]:
        print(
            f"warning: {summary['documents_rejected']} document(s) failed the privacy "
            f"scan and were excluded; see {summary['report_path']}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
