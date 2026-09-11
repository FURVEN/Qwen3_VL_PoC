"""The single extraction entry point (SPEC.md 2.4, 10, 15).

``extract_document`` owns the whole order of operations:

```text
input bytes -> validation -> prompt -> inference -> parsing -> response
```

The CLI, the web UI and the batch runner call it and nothing else. A Phase 3
FastAPI endpoint will call the same function and return the same response body,
which is why the order lives here and not in any caller.

Two rules make that possible and must not be relaxed:

* The arguments are plain Python values - ``bytes``, ``str`` and already loaded
  config objects. No framework object, request object or temporary file path
  ever reaches this module.
* Per-document failures are returned as data in ``status`` and ``error``, never
  raised. Only failures that make the whole process pointless - an unusable
  prompt or schema - raise.
"""

from __future__ import annotations

import io
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any, Callable, Final, Mapping, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError

from src import output_parser
from src.config import (
    INSTRUCTION_PLACEHOLDER,
    PROMPT_PLACEHOLDER,
    ROWS_KEY,
    ROWS_PLACEHOLDER,
    FieldSpec,
    InputConfig,
    PromptFile,
    find_placeholders,
)
from src.inference import InferenceError, InferenceResult, run_inference
from src.model_loader import ModelBundle

__all__ = [
    "CONTRACT_VERSION",
    "STATUS_OK",
    "STATUS_PARSE_FAILED",
    "STATUS_SCHEMA_VALIDATION_FAILED",
    "STATUS_INPUT_ERROR",
    "STATUS_INFERENCE_ERROR",
    "ExtractionError",
    "InputRejected",
    "new_request_id",
    "render_prompt",
    "schema_fields_json",
    "PDF_SUFFIX",
    "WARNING_MERGED_FROM_PAGES",
    "decode_pages",
    "validate_and_decode_image",
    "merge_page_candidates",
    "model_descriptor",
    "input_error_response",
    "unexpected_error_response",
    "extract_document",
]

CONTRACT_VERSION: Final[str] = "1"

STATUS_OK: Final[str] = "ok"
STATUS_PARSE_FAILED: Final[str] = "parse_failed"
STATUS_SCHEMA_VALIDATION_FAILED: Final[str] = "schema_validation_failed"
STATUS_INPUT_ERROR: Final[str] = "input_error"
STATUS_INFERENCE_ERROR: Final[str] = "inference_error"

PDF_SUFFIX: Final[str] = ".pdf"
_PDF_MAGIC: Final[bytes] = b"%PDF-"

# Recorded on a prediction assembled from more than one page, so a merged
# result is never mistaken for a single page's answer.
WARNING_MERGED_FROM_PAGES: Final[str] = "merged_from_multiple_pages"

# Pillow format names that correspond to the supported image extensions.
_FORMAT_BY_EXTENSION: Final[Mapping[str, str]] = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
}


class ExtractionError(Exception):
    """The prompt or schema is unusable, so no document can be processed."""


@dataclass(frozen=True)
class InputRejected(Exception):
    """One input failed validation. Converted to a response, never propagated."""

    code: str
    message: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.code}: {self.message}"


def new_request_id() -> str:
    return f"req-{uuid.uuid4()}"


# --- Prompt ----------------------------------------------------------------


def schema_fields_json(field_spec: FieldSpec) -> str:
    """The requested fields as the prompt shows them: key sorted, name to type.

    ``required`` is deliberately not shown. Every field may come back ``null``
    whatever its flag - the parser accepts that and only a missing *key* is an
    error - so telling the model a field is required would only push it to
    invent a value for something the page does not have. The flag still exists
    for document_accuracy at evaluation time (SPEC.md 9, 12).
    """
    payload = {field.name: field.type for field in field_spec.fields}
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)


def schema_rows_json(field_spec: FieldSpec) -> str:
    """One row of the repeating group, as the prompt shows it.

    Shown as a single object inside a list so the shape the model must produce
    is unambiguous: an array of objects with exactly these keys, one per row on
    the page. Empty when no repeating group was requested.
    """
    if not field_spec.has_rows:
        return "[]"
    payload = [{field.name: field.type for field in field_spec.rows}]
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)


def render_instruction(instruction: str) -> str:
    """The extra-instruction block, or nothing when none was given."""
    text = instruction.strip()
    if not text:
        return ""
    return f"\nAdditional instructions from the requester:\n{text}\n"


def render_prompt(prompt: PromptFile, field_spec: FieldSpec) -> str:
    """Fill the template from the requested fields and the extra instruction.

    A prompt that still contains a placeholder afterwards would be sent to the
    model literally, so this raises rather than degrading quietly. So does an
    instruction with nowhere to go: dropping it silently would mean the model
    never saw what the user asked for.
    """
    occurrences = prompt.text.count(PROMPT_PLACEHOLDER)
    if occurrences != 1:
        raise ExtractionError(
            f"{prompt.path}: expected {PROMPT_PLACEHOLDER} exactly once, "
            f"found {occurrences}"
        )
    if field_spec.instruction.strip() and not prompt.accepts_instruction:
        raise ExtractionError(
            f"{prompt.path}: an extra instruction was given but this template has "
            f"no {INSTRUCTION_PLACEHOLDER} slot, so the instruction would be lost"
        )
    if field_spec.has_rows and not prompt.accepts_rows:
        raise ExtractionError(
            f"{prompt.path}: a [rows] group was requested but this template has no "
            f"{ROWS_PLACEHOLDER} slot, so the model would never be asked for rows"
        )

    rendered = prompt.text.replace(PROMPT_PLACEHOLDER, schema_fields_json(field_spec))
    rendered = rendered.replace(ROWS_PLACEHOLDER, schema_rows_json(field_spec))
    rendered = rendered.replace(
        INSTRUCTION_PLACEHOLDER, render_instruction(field_spec.instruction)
    )
    remaining = sorted(set(find_placeholders(rendered)))
    if remaining:
        raise ExtractionError(
            f"{prompt.path}: unresolved placeholder(s) {remaining} after rendering"
        )
    return rendered


# --- Input validation ------------------------------------------------------


def decode_pages(
    image_bytes: bytes, filename: str, input_config: InputConfig
) -> tuple[Image.Image, ...]:
    """Validate one upload and return its pages as decoded RGB images.

    An image file yields one page; a PDF yields one rendered image per page.
    The extension alone is not trusted: the real container format is checked,
    and pixel dimensions are read from the header and rejected before any
    decode, so an oversized or degenerate file never allocates (SPEC.md 8).
    """
    suffix = PurePath(filename).suffix.lower()
    if suffix not in input_config.allowed_extensions:
        raise InputRejected(
            "unsupported_extension",
            f"{suffix or '(no extension)'} is not one of "
            f"{list(input_config.allowed_extensions)}",
        )

    if not image_bytes:
        raise InputRejected("empty_file", "the file contains no bytes")
    if len(image_bytes) > input_config.max_file_bytes:
        raise InputRejected(
            "file_too_large",
            f"{len(image_bytes)} bytes exceeds the limit of "
            f"{input_config.max_file_bytes} bytes",
        )

    if suffix == PDF_SUFFIX:
        return _render_pdf_pages(image_bytes, input_config)
    return (_decode_image(image_bytes, suffix, input_config),)


def validate_and_decode_image(
    image_bytes: bytes, filename: str, input_config: InputConfig
) -> Image.Image:
    """The first page of an upload. Kept for callers that want one image."""
    return decode_pages(image_bytes, filename, input_config)[0]


def _render_pdf_pages(
    pdf_bytes: bytes, input_config: InputConfig
) -> tuple[Image.Image, ...]:
    """Rasterise every page of a PDF at the configured resolution.

    Scanned documents carry no extractable text layer, so pages are handed to
    the model as images, exactly like a photographed page.
    """
    if not pdf_bytes.startswith(_PDF_MAGIC):
        raise InputRejected(
            "format_mismatch",
            "the file has a .pdf extension but does not start with a PDF header",
        )
    try:
        import pypdfium2
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise InputRejected(
            "pdf_unsupported",
            f"PDF support requires pypdfium2, which is not installed ({exc})",
        )

    scale = input_config.pdf_render_dpi / 72.0
    try:
        document = pypdfium2.PdfDocument(pdf_bytes)
    except Exception as exc:
        raise InputRejected("unreadable_pdf", f"the PDF could not be opened ({exc})")

    try:
        page_count = len(document)
        if page_count < 1:
            raise InputRejected("unreadable_pdf", "the PDF has no pages")
        if page_count > input_config.max_pdf_pages:
            raise InputRejected(
                "too_many_pages",
                f"{page_count} pages exceeds the limit of "
                f"{input_config.max_pdf_pages}",
            )

        pages: list[Image.Image] = []
        for number in range(page_count):
            try:
                rendered = document[number].render(scale=scale).to_pil()
            except Exception as exc:
                raise InputRejected(
                    "unreadable_pdf",
                    f"page {number + 1} could not be rendered ({exc})",
                )
            _check_dimensions(rendered.size, input_config, where=f"page {number + 1}")
            pages.append(rendered.convert("RGB"))
        return tuple(pages)
    finally:
        document.close()


def _check_dimensions(
    size: tuple[int, int], input_config: InputConfig, *, where: str = "the image"
) -> None:
    width, height = size
    if width > input_config.max_width or height > input_config.max_height:
        raise InputRejected(
            "image_too_large",
            f"{where} is {width}x{height}, which exceeds the limit of "
            f"{input_config.max_width}x{input_config.max_height}",
        )
    if width * height > input_config.max_decode_pixels:
        raise InputRejected(
            "image_too_large",
            f"{where} has {width * height} pixels, which exceeds the decode "
            f"limit of {input_config.max_decode_pixels}",
        )


def _decode_image(
    image_bytes: bytes, suffix: str, input_config: InputConfig
) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputRejected("unreadable_image", f"the image could not be opened ({exc})")

    if input_config.verify_actual_format:
        expected = _FORMAT_BY_EXTENSION.get(suffix)
        if image.format != expected:
            raise InputRejected(
                "format_mismatch",
                f"the file is {image.format or 'an unknown format'} but the "
                f"{suffix} extension declares {expected}",
            )

    _check_dimensions(image.size, input_config)

    try:
        if input_config.apply_exif_orientation:
            image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise InputRejected("unreadable_image", f"the image could not be decoded ({exc})")


# --- Response assembly -----------------------------------------------------


def model_descriptor(
    bundle: ModelBundle, prompt: PromptFile, field_spec: FieldSpec
) -> dict[str, Any]:
    """The identity block every response carries, so a result is traceable.

    ``schema_version`` names the field specification, whether it came from a
    saved file or from what a user typed, so two results are only comparable
    when this value matches.
    """
    return {
        "model_id": bundle.model_id,
        "resolved_revision": bundle.resolved_revision,
        "prompt_version": prompt.version,
        "schema_version": field_spec.version,
        "field_spec_sha256": field_spec.sha256,
        "field_spec_source": field_spec.source,
        "instruction_provided": bool(field_spec.instruction.strip()),
        "generation_config": dict(bundle.effective_generation_config),
        "attn_implementation": bundle.attn_implementation,
        "device_map": dict(bundle.device_map),
        "cpu_or_disk_offload": bundle.cpu_or_disk_offload,
    }


def _response(
    *,
    request_id: str,
    filename: str,
    document_id: str | None,
    status: str,
    error: Mapping[str, str] | None,
    model: Mapping[str, Any] | None,
    page_count: int = 0,
    parsing_success: bool | None = None,
    schema_validation_success: bool | None = None,
    candidate_fields: Mapping[str, Any] | None = None,
    validation: Mapping[str, Any] | None = None,
    prediction: Mapping[str, Any] | None = None,
    raw_response: str | None = None,
    pages: Sequence[Mapping[str, Any]] = (),
    field_sources: Mapping[str, int | None] | None = None,
    row_sources: Sequence[int] | None = None,
    runtime: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a response in the fixed field order of the contract."""
    return {
        "contract_version": CONTRACT_VERSION,
        "request_id": request_id,
        "source": {
            "filename": filename,
            "document_id": document_id,
            "page_count": page_count,
        },
        "status": status,
        "error": dict(error) if error is not None else None,
        "parsing_success": parsing_success,
        "schema_validation_success": schema_validation_success,
        "candidate_fields": dict(candidate_fields) if candidate_fields is not None else None,
        "validation": dict(validation) if validation is not None else None,
        "prediction": dict(prediction) if prediction is not None else None,
        "raw_response": raw_response,
        "pages": [dict(page) for page in pages],
        "field_sources": dict(field_sources) if field_sources is not None else None,
        "row_sources": list(row_sources) if row_sources is not None else None,
        "model": dict(model) if model is not None else None,
        "runtime": dict(runtime) if runtime is not None else None,
    }


def merge_page_candidates(
    page_candidates: Sequence[Mapping[str, Any] | None], field_spec: FieldSpec
) -> tuple[dict[str, Any] | None, dict[str, int | None], list[int]]:
    """Combine per-page candidates into one document-level candidate.

    For each schema key the first non-null value wins, reading pages in order,
    which matches how a multi-page document repeats a header field or carries
    it only on the first page. ``field_sources`` records the page each value
    came from so nothing in the merged object is unexplained.

    Rows are different: a table continues across pages rather than repeating,
    so rows are appended in page order and ``row_sources`` records the page
    each row came from. Taking the first non-null row array instead would
    silently drop every page after the first.

    Keys are only present in the merge if some page produced them, and keys
    outside the schema are carried through rather than dropped, so schema
    validation still sees both a missing key and an invented one. Returns
    ``None`` when no page produced a candidate at all - an all-null object
    would otherwise validate and look like a successful extraction.
    """
    if not any(candidate is not None for candidate in page_candidates):
        return None, {}, []

    merged: dict[str, Any] = {}
    sources: dict[str, int | None] = {}
    row_sources: list[int] = []

    for name in field_spec.field_names:
        seen = False
        value: Any = None
        source: int | None = None
        for number, candidate in enumerate(page_candidates, start=1):
            if candidate is None or name not in candidate:
                continue
            seen = True
            if candidate[name] is not None and source is None:
                value = candidate[name]
                source = number
        if seen:
            merged[name] = value
            sources[name] = source

    if field_spec.has_rows:
        rows: list[Any] = []
        seen_rows_key = False
        for number, candidate in enumerate(page_candidates, start=1):
            if candidate is None or ROWS_KEY not in candidate:
                continue
            seen_rows_key = True
            page_rows = candidate[ROWS_KEY]
            if not isinstance(page_rows, list):
                # Not ours to repair. The first page that got the shape wrong
                # is carried through so validation reports it (SPEC.md 10).
                if not rows:
                    merged[ROWS_KEY] = page_rows
                    row_sources.clear()
                    return merged, sources, row_sources
                continue
            rows.extend(page_rows)
            row_sources.extend([number] * len(page_rows))
        if seen_rows_key:
            merged[ROWS_KEY] = rows

    for number, candidate in enumerate(page_candidates, start=1):
        if candidate is None:
            continue
        for key, value in candidate.items():
            if key in field_spec.field_names or key in merged:
                continue
            if field_spec.has_rows and key == ROWS_KEY:
                continue
            merged[key] = value
            sources[key] = number

    return merged, sources, row_sources


def input_error_response(
    *,
    filename: str,
    code: str,
    message: str,
    bundle: ModelBundle | None = None,
    prompt: PromptFile | None = None,
    field_spec: FieldSpec | None = None,
    document_id: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Build an ``input_error`` response for a failure before the service call.

    Callers hit this when the input never becomes bytes at all - a manifest path
    that does not exist, a hash mismatch, an empty upload. They must use this
    rather than assembling a response themselves, so the contract keeps exactly
    one implementation (SPEC.md 2.4).
    """
    model = (
        model_descriptor(bundle, prompt, field_spec)
        if bundle is not None and prompt is not None and field_spec is not None
        else None
    )
    return _response(
        request_id=request_id or new_request_id(),
        filename=filename,
        document_id=document_id,
        status=STATUS_INPUT_ERROR,
        error={"code": code, "message": message},
        model=model,
    )


def unexpected_error_response(
    *,
    filename: str,
    exception: BaseException,
    bundle: ModelBundle | None = None,
    prompt: PromptFile | None = None,
    field_spec: FieldSpec | None = None,
    document_id: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Build an ``inference_error`` response for an exception that escaped.

    ``extract_document`` converts every expected failure into a status, so
    reaching this means something unforeseen happened. A long batch records it
    and carries on instead of ending, and the exception type is preserved so a
    fault that hits every document is visible rather than buried.
    """
    model = (
        model_descriptor(bundle, prompt, field_spec)
        if bundle is not None and prompt is not None and field_spec is not None
        else None
    )
    return _response(
        request_id=request_id or new_request_id(),
        filename=filename,
        document_id=document_id,
        status=STATUS_INFERENCE_ERROR,
        error={
            "code": "unexpected_error",
            "message": f"{type(exception).__name__}: {exception}",
        },
        model=model,
    )


# --- The service function --------------------------------------------------


def extract_document(
    *,
    image_bytes: bytes,
    filename: str,
    bundle: ModelBundle,
    field_spec: FieldSpec,
    prompt: PromptFile,
    input_config: InputConfig,
    document_id: str | None = None,
    request_id: str | None = None,
    run_inference_fn: Callable[[ModelBundle, Any, str], InferenceResult] | None = None,
) -> dict[str, Any]:
    """Extract the schema fields from one document.

    An image is one page; a PDF is as many pages as it has. Every page is
    extracted on its own and the page candidates are merged into one
    document-level result, because the schema describes a document and the
    ground truth has one row per document.

    Returns an extraction response (SPEC.md 10). Never raises for a bad input,
    a failed generation or an unparseable answer; those are reported in
    ``status`` and ``error``.

    ``run_inference_fn`` is a seam for tests, which inject a function returning
    a fixed raw response so the contract can be exercised without a GPU.
    """
    request_id = request_id or new_request_id()
    model = model_descriptor(bundle, prompt, field_spec)
    inference_fn = run_inference_fn or run_inference

    # An unusable prompt is a configuration fault, not a property of this
    # document, so it stops the process instead of failing one record.
    rendered_prompt = render_prompt(prompt, field_spec)

    started = time.perf_counter()

    try:
        images = decode_pages(image_bytes, filename, input_config)
    except InputRejected as rejected:
        return _response(
            request_id=request_id,
            filename=filename,
            document_id=document_id,
            status=STATUS_INPUT_ERROR,
            error={"code": rejected.code, "message": rejected.message},
            model=model,
        )

    pages = [
        _extract_page(number, image, bundle, field_spec, rendered_prompt, inference_fn)
        for number, image in enumerate(images, start=1)
    ]

    merged, field_sources, row_sources = merge_page_candidates(
        [page["candidate_fields"] for page in pages], field_spec
    )
    runtime = _aggregate_runtime(started, pages)
    raw_response = pages[0]["raw_response"] if len(pages) == 1 else None
    parsing_success = any(page["parsing_success"] for page in pages)

    common = {
        "request_id": request_id,
        "filename": filename,
        "document_id": document_id,
        "model": model,
        "page_count": len(pages),
        "pages": pages,
        "raw_response": raw_response,
        "runtime": runtime,
    }

    if all(page["status"] == STATUS_INFERENCE_ERROR for page in pages):
        return _response(
            **common,
            status=STATUS_INFERENCE_ERROR,
            error={
                "code": "inference_failed",
                "message": _page_error_message(pages),
            },
        )

    if merged is None:
        return _response(
            **common,
            status=STATUS_PARSE_FAILED,
            error={"code": "json_not_found", "message": _page_error_message(pages)},
            parsing_success=False,
        )

    validation = output_parser.validate_candidate(merged, field_spec)
    warnings = _collect_warnings(pages)

    if not validation.success:
        return _response(
            **common,
            status=STATUS_SCHEMA_VALIDATION_FAILED,
            error={
                "code": "schema_validation_failed",
                "message": _validation_message(validation),
            },
            parsing_success=parsing_success,
            schema_validation_success=False,
            candidate_fields=merged,
            validation=validation.as_dict(),
            field_sources=field_sources,
            row_sources=row_sources,
        )

    prediction = {
        "document_id": document_id,
        "document_type": field_spec.document_type,
        "fields": {name: merged[name] for name in field_spec.field_names},
        "rows": _prediction_rows(merged, field_spec),
        "warnings": warnings,
    }
    return _response(
        **common,
        status=STATUS_OK,
        error=None,
        parsing_success=parsing_success,
        schema_validation_success=True,
        candidate_fields=merged,
        validation=validation.as_dict(),
        prediction=prediction,
        field_sources=field_sources,
        row_sources=row_sources,
    )


def _prediction_rows(
    merged: Mapping[str, Any], field_spec: FieldSpec
) -> list[dict[str, Any]]:
    """The validated rows, column ordered as requested.

    Only reached once validation succeeded, so every row is an object with
    exactly the requested keys. A spec without a repeating group gets an empty
    list rather than a missing key, so the shape of ``prediction`` does not
    depend on the request.
    """
    if not field_spec.has_rows:
        return []
    return [
        {name: row[name] for name in field_spec.row_names}
        for row in merged.get(ROWS_KEY, [])
    ]


def _extract_page(
    number: int,
    image: Any,
    bundle: ModelBundle,
    field_spec: FieldSpec,
    rendered_prompt: str,
    inference_fn: Callable[[ModelBundle, Any, str], InferenceResult],
) -> dict[str, Any]:
    """Run one page and record its own outcome, whatever it is."""
    page: dict[str, Any] = {
        "page": number,
        "status": STATUS_OK,
        "error": None,
        "parsing_success": None,
        "schema_validation_success": None,
        "candidate_fields": None,
        "validation": None,
        "warnings": [],
        "raw_response": None,
        "runtime": None,
    }

    try:
        result = inference_fn(bundle, image, rendered_prompt)
    except InferenceError as exc:
        page["status"] = STATUS_INFERENCE_ERROR
        page["error"] = {"code": "inference_failed", "message": str(exc)}
        return page

    page["raw_response"] = result.raw_response
    page["runtime"] = {
        "inference_latency_ms": result.inference_latency_ms,
        "peak_vram_mb": result.peak_vram_mb,
        "peak_vram_reserved_mb": result.peak_vram_reserved_mb,
    }

    parsed = output_parser.parse_raw_response(result.raw_response)
    page["parsing_success"] = parsed.parsing_success
    page["warnings"] = list(parsed.warnings)
    if not parsed.parsing_success:
        page["status"] = STATUS_PARSE_FAILED
        page["error"] = {
            "code": "json_not_found",
            "message": parsed.error or "unparseable",
        }
        return page

    page["candidate_fields"] = parsed.candidate_fields
    validation = output_parser.validate_candidate(parsed.candidate_fields, field_spec)
    page["schema_validation_success"] = validation.success
    page["validation"] = validation.as_dict()
    if not validation.success:
        # A page that alone does not satisfy the schema is normal in a
        # multi-page document; the document-level verdict comes from the merge.
        page["status"] = STATUS_SCHEMA_VALIDATION_FAILED
        page["error"] = {
            "code": "schema_validation_failed",
            "message": _validation_message(validation),
        }
    return page


def _collect_warnings(pages: Sequence[Mapping[str, Any]]) -> list[str]:
    """Warning codes from every page, deduplicated, in first-seen order."""
    warnings: list[str] = []
    for page in pages:
        for code in page["warnings"]:
            if code not in warnings:
                warnings.append(code)
    if len(pages) > 1 and WARNING_MERGED_FROM_PAGES not in warnings:
        warnings.append(WARNING_MERGED_FROM_PAGES)
    return warnings


def _page_error_message(pages: Sequence[Mapping[str, Any]]) -> str:
    parts = [
        f"page {page['page']}: {page['error']['message']}"
        for page in pages
        if page["error"] is not None
    ]
    return "; ".join(parts) if parts else "no page produced a usable answer"


def _aggregate_runtime(
    started: float, pages: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Document-level timings. Inference time sums; peak memory is the maximum."""
    latencies = [
        page["runtime"]["inference_latency_ms"]
        for page in pages
        if page["runtime"] is not None
    ]
    allocated = [
        page["runtime"]["peak_vram_mb"]
        for page in pages
        if page["runtime"] is not None and page["runtime"]["peak_vram_mb"] is not None
    ]
    reserved = [
        page["runtime"]["peak_vram_reserved_mb"]
        for page in pages
        if page["runtime"] is not None
        and page["runtime"]["peak_vram_reserved_mb"] is not None
    ]
    return {
        "latency_ms": _elapsed_ms(started),
        "inference_latency_ms": sum(latencies) if latencies else None,
        "peak_vram_mb": max(allocated) if allocated else None,
        "peak_vram_reserved_mb": max(reserved) if reserved else None,
    }


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _validation_message(validation: output_parser.ValidationResult) -> str:
    parts: list[str] = []
    if validation.missing_fields:
        parts.append(f"missing {list(validation.missing_fields)}")
    if validation.unexpected_fields:
        parts.append(f"unexpected {list(validation.unexpected_fields)}")
    if validation.type_errors:
        parts.append(
            "wrong type for "
            + str(
                [
                    f"{mismatch.field} (expected {mismatch.expected}, "
                    f"got {mismatch.actual})"
                    for mismatch in validation.type_errors
                ]
            )
        )
    return "; ".join(parts)
