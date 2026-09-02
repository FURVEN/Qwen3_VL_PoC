"""Extraction service tests (SPEC.md 19).

These pin the response contract Phase 3 will serve over HTTP, so they run
without a GPU by injecting a function that returns a fixed raw response.

The rule being tested throughout is that a per-document failure is data, not an
exception: the caller always receives a complete, JSON-serialisable response.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from src import config, extraction, model_loader
from src.inference import InferenceError, InferenceResult

REPO_ROOT = Path(__file__).resolve().parents[1]

GOOD_FIELDS = {
    "invoice_no": "TEST-2026-0001",
    "date": "2026-08-26",
    "supplier": "EXAMPLE-SUPPLIER-001",
    "currency": "KRW",
    "total_amount": 120000,
    "reference_note": None,
}


# --- Fixtures --------------------------------------------------------------


@pytest.fixture(scope="module")
def schema() -> config.SchemaConfig:
    return config.load_schema_config(REPO_ROOT / "configs" / "schema.yaml")


@pytest.fixture(scope="module")
def prompt() -> config.PromptFile:
    return config.load_prompt(REPO_ROOT / "prompts" / "extraction-v1.txt")


@pytest.fixture(scope="module")
def input_config() -> config.InputConfig:
    return config.load_input_config(REPO_ROOT / "configs" / "input.yaml")


@pytest.fixture(scope="module")
def bundle() -> model_loader.ModelBundle:
    """A bundle with no model in it; only its metadata is read off-GPU."""
    return model_loader.ModelBundle(
        model=None,
        processor=None,
        model_id="Qwen/Qwen3-VL-8B-Instruct",
        requested_revision="main",
        resolved_revision="a" * 40,
        model_class="Qwen3VLForConditionalGeneration",
        processor_class="Qwen3VLProcessor",
        dtype="bfloat16",
        device="cuda",
        device_map={"": "cuda:0"},
        cpu_or_disk_offload=False,
        attn_implementation="sdpa",
        effective_generation_config={"max_new_tokens": 1024, "do_sample": False},
        chat_template_sha256="none",
        load_ms=1000,
    )


def png_bytes(size: tuple[int, int] = (64, 48), colour: str = "white") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return buffer.getvalue()


def responder(raw: str) -> Any:
    """An inference substitute that always answers with ``raw``."""

    def _run(bundle: Any, image: Any, prompt_text: str) -> InferenceResult:
        assert "{{" not in prompt_text, "the prompt reached the model unrendered"
        return InferenceResult(
            raw_response=raw,
            inference_latency_ms=1234,
            peak_vram_mb=17920,
            peak_vram_reserved_mb=18432,
        )

    return _run


def failing_responder(message: str) -> Any:
    def _run(bundle: Any, image: Any, prompt_text: str) -> InferenceResult:
        raise InferenceError(message)

    return _run


def extract(bundle, schema, prompt, input_config, raw=None, **overrides):
    kwargs: dict[str, Any] = {
        "image_bytes": png_bytes(),
        "filename": "SYN-000001.png",
        "bundle": bundle,
        "schema": schema,
        "prompt": prompt,
        "input_config": input_config,
        "document_id": "SYN-000001",
        "run_inference_fn": responder(raw if raw is not None else json.dumps(GOOD_FIELDS)),
    }
    kwargs.update(overrides)
    return extraction.extract_document(**kwargs)


# --- Prompt rendering ------------------------------------------------------


def test_the_placeholder_is_replaced_with_the_sorted_schema(
    prompt: config.PromptFile, schema: config.SchemaConfig
) -> None:
    rendered = extraction.render_prompt(prompt, schema)

    assert config.PROMPT_PLACEHOLDER not in rendered
    payload = json.loads(extraction.schema_fields_json(schema))
    assert list(payload) == sorted(schema.field_names)
    assert payload["total_amount"] == {"type": "integer", "required": True}


def test_a_prompt_without_the_placeholder_stops_the_run(
    tmp_path: Path, schema: config.SchemaConfig
) -> None:
    path = tmp_path / "broken-v1.txt"
    path.write_text("Extract the fields.\n", encoding="utf-8")
    broken = config.PromptFile(path=path, version="broken-v1", sha256="x", text=path.read_text())

    with pytest.raises(extraction.ExtractionError, match="exactly once"):
        extraction.render_prompt(broken, schema)


def test_an_unresolved_placeholder_stops_the_run(
    tmp_path: Path, schema: config.SchemaConfig
) -> None:
    text = f"{config.PROMPT_PLACEHOLDER} and {{{{DOCUMENT_TYPE}}}}"
    path = tmp_path / "broken-v1.txt"
    path.write_text(text, encoding="utf-8")
    broken = config.PromptFile(path=path, version="broken-v1", sha256="x", text=text)

    with pytest.raises(extraction.ExtractionError, match="unresolved placeholder"):
        extraction.render_prompt(broken, schema)


# --- Status: ok ------------------------------------------------------------


def test_a_clean_answer_produces_a_prediction(bundle, schema, prompt, input_config) -> None:
    response = extract(bundle, schema, prompt, input_config)

    assert response["status"] == extraction.STATUS_OK
    assert response["error"] is None
    assert response["parsing_success"] is True
    assert response["schema_validation_success"] is True
    assert response["candidate_fields"] == GOOD_FIELDS
    assert response["prediction"]["fields"] == GOOD_FIELDS
    assert response["prediction"]["document_id"] == "SYN-000001"
    assert response["prediction"]["document_type"] == "synthetic_invoice"


def test_prediction_fields_follow_schema_order(bundle, schema, prompt, input_config) -> None:
    shuffled = dict(reversed(list(GOOD_FIELDS.items())))
    response = extract(bundle, schema, prompt, input_config, raw=json.dumps(shuffled))

    assert list(response["prediction"]["fields"]) == list(schema.field_names)


def test_cleanup_warnings_reach_the_prediction(bundle, schema, prompt, input_config) -> None:
    raw = f"```json\n{json.dumps(GOOD_FIELDS)}\n```"
    response = extract(bundle, schema, prompt, input_config, raw=raw)

    assert response["prediction"]["warnings"] == ["markdown_fence_removed"]


def test_the_response_carries_the_model_identity(bundle, schema, prompt, input_config) -> None:
    response = extract(bundle, schema, prompt, input_config)

    assert response["model"]["model_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert response["model"]["prompt_version"] == "extraction-v1"
    assert response["model"]["schema_version"] == "synthetic-invoice-v1"
    assert response["model"]["cpu_or_disk_offload"] is False


def test_runtime_is_recorded(bundle, schema, prompt, input_config) -> None:
    response = extract(bundle, schema, prompt, input_config)

    assert response["runtime"]["inference_latency_ms"] == 1234
    assert response["runtime"]["peak_vram_mb"] == 17920
    assert response["runtime"]["latency_ms"] >= 0


# --- Status: parse_failed --------------------------------------------------


def test_unparseable_output_keeps_the_raw_response(bundle, schema, prompt, input_config) -> None:
    response = extract(bundle, schema, prompt, input_config, raw="I cannot read it.")

    assert response["status"] == extraction.STATUS_PARSE_FAILED
    assert response["parsing_success"] is False
    assert response["schema_validation_success"] is None
    assert response["candidate_fields"] is None
    assert response["prediction"] is None
    assert response["raw_response"] == "I cannot read it."


# --- Status: schema_validation_failed --------------------------------------


def test_a_wrong_type_keeps_the_candidate_and_drops_the_prediction(
    bundle, schema, prompt, input_config
) -> None:
    raw = json.dumps(GOOD_FIELDS | {"total_amount": "120,000"})
    response = extract(bundle, schema, prompt, input_config, raw=raw)

    assert response["status"] == extraction.STATUS_SCHEMA_VALIDATION_FAILED
    assert response["parsing_success"] is True
    assert response["schema_validation_success"] is False
    assert response["candidate_fields"]["total_amount"] == "120,000"
    assert response["prediction"] is None
    assert response["validation"]["type_errors"][0]["field"] == "total_amount"


def test_a_missing_key_fails_validation(bundle, schema, prompt, input_config) -> None:
    raw = json.dumps({k: v for k, v in GOOD_FIELDS.items() if k != "currency"})
    response = extract(bundle, schema, prompt, input_config, raw=raw)

    assert response["status"] == extraction.STATUS_SCHEMA_VALIDATION_FAILED
    assert response["validation"]["missing_fields"] == ["currency"]


def test_an_invented_key_fails_validation(bundle, schema, prompt, input_config) -> None:
    raw = json.dumps(GOOD_FIELDS | {"vat": 10})
    response = extract(bundle, schema, prompt, input_config, raw=raw)

    assert response["validation"]["unexpected_fields"] == ["vat"]
    assert response["candidate_fields"]["vat"] == 10


# --- Status: inference_error -----------------------------------------------


def test_a_generation_failure_becomes_a_response(bundle, schema, prompt, input_config) -> None:
    response = extraction.extract_document(
        image_bytes=png_bytes(),
        filename="SYN-000001.png",
        bundle=bundle,
        schema=schema,
        prompt=prompt,
        input_config=input_config,
        run_inference_fn=failing_responder("CUDA out of memory"),
    )

    assert response["status"] == extraction.STATUS_INFERENCE_ERROR
    assert response["error"]["code"] == "inference_failed"
    assert "CUDA out of memory" in response["error"]["message"]
    assert response["raw_response"] is None
    assert response["parsing_success"] is None


# --- Status: input_error ---------------------------------------------------


def test_an_unsupported_extension_is_rejected(bundle, schema, prompt, input_config) -> None:
    response = extract(bundle, schema, prompt, input_config, filename="scan.pdf")

    assert response["status"] == extraction.STATUS_INPUT_ERROR
    assert response["error"]["code"] == "unsupported_extension"
    assert response["runtime"] is None


def test_an_empty_file_is_rejected(bundle, schema, prompt, input_config) -> None:
    response = extract(bundle, schema, prompt, input_config, image_bytes=b"")

    assert response["error"]["code"] == "empty_file"


def test_a_file_over_the_size_limit_is_rejected(bundle, schema, prompt, input_config) -> None:
    oversized = b"\x89PNG\r\n\x1a\n" + b"0" * input_config.max_file_bytes

    response = extract(bundle, schema, prompt, input_config, image_bytes=oversized)

    assert response["error"]["code"] == "file_too_large"


def test_a_renamed_file_is_rejected(bundle, schema, prompt, input_config) -> None:
    """The extension is not trusted; the real container format is checked."""
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buffer, format="JPEG")

    response = extract(
        bundle, schema, prompt, input_config,
        image_bytes=buffer.getvalue(), filename="actually-a-jpeg.png",
    )

    assert response["error"]["code"] == "format_mismatch"


def test_a_non_image_is_rejected(bundle, schema, prompt, input_config) -> None:
    response = extract(
        bundle, schema, prompt, input_config, image_bytes=b"not an image at all"
    )

    assert response["error"]["code"] == "unreadable_image"


def test_an_oversized_image_is_rejected_before_decoding(
    bundle, schema, prompt, input_config
) -> None:
    narrow = config.InputConfig(
        path=input_config.path,
        version=input_config.version,
        allowed_extensions=input_config.allowed_extensions,
        max_file_mb=input_config.max_file_mb,
        max_width=32,
        max_height=32,
        max_decode_pixels=input_config.max_decode_pixels,
        verify_actual_format=True,
        apply_exif_orientation=True,
    )

    response = extract(bundle, schema, prompt, input_config=narrow)

    assert response["error"]["code"] == "image_too_large"


def test_input_error_response_matches_the_contract(bundle, schema, prompt) -> None:
    response = extraction.input_error_response(
        filename="missing.png",
        code="unreadable_file",
        message="the file could not be read",
        bundle=bundle,
        prompt=prompt,
        schema=schema,
        document_id="SYN-000009",
    )

    assert response["status"] == extraction.STATUS_INPUT_ERROR
    assert response["source"]["document_id"] == "SYN-000009"
    assert response["parsing_success"] is None
    assert response["prediction"] is None
    assert response["model"]["model_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert response["request_id"].startswith("req-")


# --- Contract shape --------------------------------------------------------


CONTRACT_KEYS = {
    "contract_version",
    "request_id",
    "source",
    "status",
    "error",
    "parsing_success",
    "schema_validation_success",
    "candidate_fields",
    "validation",
    "prediction",
    "raw_response",
    "model",
    "runtime",
}


@pytest.mark.parametrize(
    ("raw", "expected_status"),
    [
        (json.dumps(GOOD_FIELDS), "ok"),
        ("no json here", "parse_failed"),
        (json.dumps(GOOD_FIELDS | {"vat": 1}), "schema_validation_failed"),
    ],
)
def test_every_response_has_the_full_key_set(
    bundle, schema, prompt, input_config, raw: str, expected_status: str
) -> None:
    response = extract(bundle, schema, prompt, input_config, raw=raw)

    assert set(response) == CONTRACT_KEYS
    assert response["status"] == expected_status


@pytest.mark.parametrize(
    "raw", [json.dumps(GOOD_FIELDS), "no json", json.dumps(GOOD_FIELDS | {"vat": 1})]
)
def test_every_response_is_json_serialisable(
    bundle, schema, prompt, input_config, raw: str
) -> None:
    """Phase 3 returns this straight over HTTP, so it must serialise as is."""
    response = extract(bundle, schema, prompt, input_config, raw=raw)

    assert json.loads(json.dumps(response)) == response


def test_the_contract_version_is_reported(bundle, schema, prompt, input_config) -> None:
    assert extract(bundle, schema, prompt, input_config)["contract_version"] == "1"


def test_request_ids_are_unique(bundle, schema, prompt, input_config) -> None:
    first = extract(bundle, schema, prompt, input_config)["request_id"]
    second = extract(bundle, schema, prompt, input_config)["request_id"]

    assert first != second


def test_an_explicit_request_id_is_kept(bundle, schema, prompt, input_config) -> None:
    response = extract(bundle, schema, prompt, input_config, request_id="req-fixed")

    assert response["request_id"] == "req-fixed"


def test_an_upload_without_a_document_id_reports_null(
    bundle, schema, prompt, input_config
) -> None:
    """Web uploads have no manifest id (SPEC.md 10)."""
    response = extract(bundle, schema, prompt, input_config, document_id=None)

    assert response["source"]["document_id"] is None
    assert response["prediction"]["document_id"] is None


# --- Image decoding --------------------------------------------------------


def test_a_generated_dataset_image_decodes(input_config: config.InputConfig) -> None:
    dataset_image = REPO_ROOT / "data" / "synthetic" / "images" / "SYN-000001.png"
    if not dataset_image.is_file():
        pytest.skip("run scripts/generate_synthetic_dataset.py first")

    image = extraction.validate_and_decode_image(
        dataset_image.read_bytes(), dataset_image.name, input_config
    )

    assert image.mode == "RGB"
    assert image.size == (1000, 1400)


def test_a_decoded_image_is_always_rgb(input_config: config.InputConfig) -> None:
    buffer = io.BytesIO()
    Image.new("L", (32, 32), 128).save(buffer, format="PNG")

    image = extraction.validate_and_decode_image(buffer.getvalue(), "grey.png", input_config)

    assert image.mode == "RGB"
