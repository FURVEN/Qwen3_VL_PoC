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
from typing import Any, Callable, Final, Mapping

from PIL import Image, ImageOps, UnidentifiedImageError

from src import output_parser
from src.config import (
    PROMPT_PLACEHOLDER,
    InputConfig,
    PromptFile,
    SchemaConfig,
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
    "validate_and_decode_image",
    "model_descriptor",
    "input_error_response",
    "extract_document",
]

CONTRACT_VERSION: Final[str] = "1"

STATUS_OK: Final[str] = "ok"
STATUS_PARSE_FAILED: Final[str] = "parse_failed"
STATUS_SCHEMA_VALIDATION_FAILED: Final[str] = "schema_validation_failed"
STATUS_INPUT_ERROR: Final[str] = "input_error"
STATUS_INFERENCE_ERROR: Final[str] = "inference_error"

# Pillow format names that correspond to the supported extensions.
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


def schema_fields_json(schema: SchemaConfig) -> str:
    """The schema as the prompt shows it: key sorted, type and required only."""
    payload = {
        field.name: {"type": field.type, "required": field.required}
        for field in schema.fields
    }
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)


def render_prompt(prompt: PromptFile, schema: SchemaConfig) -> str:
    """Substitute the one supported placeholder exactly once.

    A prompt that still contains a placeholder afterwards would be sent to the
    model literally, so this raises rather than degrading quietly.
    """
    occurrences = prompt.text.count(PROMPT_PLACEHOLDER)
    if occurrences != 1:
        raise ExtractionError(
            f"{prompt.path}: expected {PROMPT_PLACEHOLDER} exactly once, "
            f"found {occurrences}"
        )
    rendered = prompt.text.replace(PROMPT_PLACEHOLDER, schema_fields_json(schema))
    remaining = sorted(set(find_placeholders(rendered)))
    if remaining:
        raise ExtractionError(
            f"{prompt.path}: unresolved placeholder(s) {remaining} after rendering"
        )
    return rendered


# --- Input validation ------------------------------------------------------


def validate_and_decode_image(
    image_bytes: bytes, filename: str, input_config: InputConfig
) -> Image.Image:
    """Validate one upload and return a decoded RGB image.

    The extension alone is not trusted: the real container format is checked,
    and the pixel dimensions are read from the header and rejected before any
    decode, so an oversized or degenerate image never allocates (SPEC.md 8).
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

    width, height = image.size
    if width > input_config.max_width or height > input_config.max_height:
        raise InputRejected(
            "image_too_large",
            f"{width}x{height} exceeds the limit of "
            f"{input_config.max_width}x{input_config.max_height}",
        )
    if width * height > input_config.max_decode_pixels:
        raise InputRejected(
            "image_too_large",
            f"{width * height} pixels exceeds the decode limit of "
            f"{input_config.max_decode_pixels}",
        )

    try:
        if input_config.apply_exif_orientation:
            image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise InputRejected("unreadable_image", f"the image could not be decoded ({exc})")


# --- Response assembly -----------------------------------------------------


def model_descriptor(
    bundle: ModelBundle, prompt: PromptFile, schema: SchemaConfig
) -> dict[str, Any]:
    """The identity block every response carries, so a result is traceable."""
    return {
        "model_id": bundle.model_id,
        "resolved_revision": bundle.resolved_revision,
        "prompt_version": prompt.version,
        "schema_version": schema.version,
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
    parsing_success: bool | None = None,
    schema_validation_success: bool | None = None,
    candidate_fields: Mapping[str, Any] | None = None,
    validation: Mapping[str, Any] | None = None,
    prediction: Mapping[str, Any] | None = None,
    raw_response: str | None = None,
    runtime: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a response in the fixed field order of the contract."""
    return {
        "contract_version": CONTRACT_VERSION,
        "request_id": request_id,
        "source": {"filename": filename, "document_id": document_id},
        "status": status,
        "error": dict(error) if error is not None else None,
        "parsing_success": parsing_success,
        "schema_validation_success": schema_validation_success,
        "candidate_fields": dict(candidate_fields) if candidate_fields is not None else None,
        "validation": dict(validation) if validation is not None else None,
        "prediction": dict(prediction) if prediction is not None else None,
        "raw_response": raw_response,
        "model": dict(model) if model is not None else None,
        "runtime": dict(runtime) if runtime is not None else None,
    }


def input_error_response(
    *,
    filename: str,
    code: str,
    message: str,
    bundle: ModelBundle | None = None,
    prompt: PromptFile | None = None,
    schema: SchemaConfig | None = None,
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
        model_descriptor(bundle, prompt, schema)
        if bundle is not None and prompt is not None and schema is not None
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


# --- The service function --------------------------------------------------


def extract_document(
    *,
    image_bytes: bytes,
    filename: str,
    bundle: ModelBundle,
    schema: SchemaConfig,
    prompt: PromptFile,
    input_config: InputConfig,
    document_id: str | None = None,
    request_id: str | None = None,
    run_inference_fn: Callable[[ModelBundle, Any, str], InferenceResult] | None = None,
) -> dict[str, Any]:
    """Extract the schema fields from one document image.

    Returns an extraction response (SPEC.md 10). Never raises for a bad input,
    a failed generation or an unparseable answer; those are reported in
    ``status`` and ``error``.

    ``run_inference_fn`` is a seam for tests, which inject a function returning
    a fixed raw response so the contract can be exercised without a GPU.
    """
    request_id = request_id or new_request_id()
    model = model_descriptor(bundle, prompt, schema)
    inference_fn = run_inference_fn or run_inference

    # An unusable prompt is a configuration fault, not a property of this
    # document, so it stops the process instead of failing one record.
    rendered_prompt = render_prompt(prompt, schema)

    started = time.perf_counter()

    try:
        image = validate_and_decode_image(image_bytes, filename, input_config)
    except InputRejected as rejected:
        return _response(
            request_id=request_id,
            filename=filename,
            document_id=document_id,
            status=STATUS_INPUT_ERROR,
            error={"code": rejected.code, "message": rejected.message},
            model=model,
        )

    try:
        result = inference_fn(bundle, image, rendered_prompt)
    except InferenceError as exc:
        return _response(
            request_id=request_id,
            filename=filename,
            document_id=document_id,
            status=STATUS_INFERENCE_ERROR,
            error={"code": "inference_failed", "message": str(exc)},
            model=model,
            runtime={
                "latency_ms": _elapsed_ms(started),
                "inference_latency_ms": None,
                "peak_vram_mb": None,
                "peak_vram_reserved_mb": None,
            },
        )

    parsed = output_parser.parse_raw_response(result.raw_response)

    if not parsed.parsing_success:
        return _response(
            request_id=request_id,
            filename=filename,
            document_id=document_id,
            status=STATUS_PARSE_FAILED,
            error={"code": "json_not_found", "message": parsed.error or "unparseable"},
            model=model,
            parsing_success=False,
            raw_response=result.raw_response,
            runtime=_runtime(started, result),
        )

    assert parsed.candidate_fields is not None
    validation = output_parser.validate_candidate(parsed.candidate_fields, schema)

    if not validation.success:
        return _response(
            request_id=request_id,
            filename=filename,
            document_id=document_id,
            status=STATUS_SCHEMA_VALIDATION_FAILED,
            error={
                "code": "schema_validation_failed",
                "message": _validation_message(validation),
            },
            model=model,
            parsing_success=True,
            schema_validation_success=False,
            candidate_fields=parsed.candidate_fields,
            validation=validation.as_dict(),
            raw_response=result.raw_response,
            runtime=_runtime(started, result),
        )

    prediction = {
        "document_id": document_id,
        "document_type": schema.document_type,
        "fields": {
            name: parsed.candidate_fields[name] for name in schema.field_names
        },
        "warnings": list(parsed.warnings),
    }
    return _response(
        request_id=request_id,
        filename=filename,
        document_id=document_id,
        status=STATUS_OK,
        error=None,
        model=model,
        parsing_success=True,
        schema_validation_success=True,
        candidate_fields=parsed.candidate_fields,
        validation=validation.as_dict(),
        prediction=prediction,
        raw_response=result.raw_response,
        runtime=_runtime(started, result),
    )


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _runtime(started: float, result: InferenceResult) -> dict[str, Any]:
    return {
        "latency_ms": _elapsed_ms(started),
        "inference_latency_ms": result.inference_latency_ms,
        "peak_vram_mb": result.peak_vram_mb,
        "peak_vram_reserved_mb": result.peak_vram_reserved_mb,
    }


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
