"""Extraction service tests (SPEC.md 19).

These pin the response contract Phase 3 will serve over HTTP, so they run
without a GPU by injecting a function that returns a fixed raw response.

The rule being tested throughout is that a per-document failure is data, not an
exception: the caller always receives a complete, JSON-serialisable response.
"""

from __future__ import annotations

import io
import json
from dataclasses import replace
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
def field_spec() -> config.FieldSpec:
    """The saved schema in its runtime form: the same shape the UI builds."""
    return config.load_schema_config(
        REPO_ROOT / "configs" / "schema.yaml"
    ).to_field_spec()


@pytest.fixture(scope="module")
def prompt() -> config.PromptFile:
    return config.load_prompt(REPO_ROOT / "prompts" / "extraction-v2.txt")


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


def extract(bundle, field_spec, prompt, input_config, raw=None, **overrides):
    kwargs: dict[str, Any] = {
        "image_bytes": png_bytes(),
        "filename": "SYN-000001.png",
        "bundle": bundle,
        "field_spec": field_spec,
        "prompt": prompt,
        "input_config": input_config,
        "document_id": "SYN-000001",
        "run_inference_fn": responder(raw if raw is not None else json.dumps(GOOD_FIELDS)),
    }
    kwargs.update(overrides)
    return extraction.extract_document(**kwargs)


# --- Prompt rendering ------------------------------------------------------


def test_required_is_not_shown_to_the_model(
    prompt: config.PromptFile, field_spec: config.FieldSpec
) -> None:
    """It would push the model to invent a value the page does not have."""
    rendered = extraction.render_prompt(prompt, field_spec)

    assert "required" not in rendered


def test_marking_a_field_optional_does_not_change_the_prompt(
    prompt: config.PromptFile,
) -> None:
    """So a user never has to think about it when listing fields."""
    plain = config.parse_field_spec("invoice_no\nnote")
    marked = config.parse_field_spec("invoice_no\nnote: string, optional")

    assert extraction.render_prompt(prompt, plain) == extraction.render_prompt(
        prompt, marked
    )


def test_a_field_without_a_type_is_a_string(prompt: config.PromptFile) -> None:
    spec = config.parse_field_spec("invoice_no\nsupplier")

    assert [field.type for field in spec.fields] == ["string", "string"]
    assert json.loads(extraction.schema_fields_json(spec)) == {
        "invoice_no": "string",
        "supplier": "string",
    }


def test_a_required_field_may_still_come_back_null(
    bundle, field_spec, prompt, input_config
) -> None:
    """Nothing has to be marked optional for a blank value to be accepted."""
    blanks = {name: None for name in field_spec.field_names}

    response = extract(bundle, field_spec, prompt, input_config, raw=json.dumps(blanks))

    assert response["status"] == extraction.STATUS_OK
    assert response["prediction"]["fields"] == blanks


def test_the_placeholder_is_replaced_with_the_sorted_schema(
    prompt: config.PromptFile, field_spec: config.FieldSpec
) -> None:
    rendered = extraction.render_prompt(prompt, field_spec)

    assert config.PROMPT_PLACEHOLDER not in rendered
    payload = json.loads(extraction.schema_fields_json(field_spec))
    assert list(payload) == sorted(field_spec.field_names)
    assert payload["total_amount"] == "integer"


def test_a_prompt_without_the_placeholder_stops_the_run(
    tmp_path: Path, field_spec: config.FieldSpec
) -> None:
    path = tmp_path / "broken-v1.txt"
    path.write_text("Extract the fields.\n", encoding="utf-8")
    broken = config.PromptFile(
        path=path, version="broken-v1", sha256="x", text=path.read_text(encoding="utf-8")
    )

    with pytest.raises(extraction.ExtractionError, match="exactly once"):
        extraction.render_prompt(broken, field_spec)


def test_an_unresolved_placeholder_stops_the_run(
    tmp_path: Path, field_spec: config.FieldSpec
) -> None:
    text = f"{config.PROMPT_PLACEHOLDER} and {{{{DOCUMENT_TYPE}}}}"
    path = tmp_path / "broken-v1.txt"
    path.write_text(text, encoding="utf-8")
    broken = config.PromptFile(path=path, version="broken-v1", sha256="x", text=text)

    with pytest.raises(extraction.ExtractionError, match="unresolved placeholder"):
        extraction.render_prompt(broken, field_spec)


# --- Status: ok ------------------------------------------------------------


def test_a_clean_answer_produces_a_prediction(bundle, field_spec, prompt, input_config) -> None:
    response = extract(bundle, field_spec, prompt, input_config)

    assert response["status"] == extraction.STATUS_OK
    assert response["error"] is None
    assert response["parsing_success"] is True
    assert response["schema_validation_success"] is True
    assert response["candidate_fields"] == GOOD_FIELDS
    assert response["prediction"]["fields"] == GOOD_FIELDS
    assert response["prediction"]["document_id"] == "SYN-000001"
    assert response["prediction"]["document_type"] == "synthetic_invoice"


def test_prediction_fields_follow_schema_order(bundle, field_spec, prompt, input_config) -> None:
    shuffled = dict(reversed(list(GOOD_FIELDS.items())))
    response = extract(bundle, field_spec, prompt, input_config, raw=json.dumps(shuffled))

    assert list(response["prediction"]["fields"]) == list(field_spec.field_names)


def test_cleanup_warnings_reach_the_prediction(bundle, field_spec, prompt, input_config) -> None:
    raw = f"```json\n{json.dumps(GOOD_FIELDS)}\n```"
    response = extract(bundle, field_spec, prompt, input_config, raw=raw)

    assert response["prediction"]["warnings"] == ["markdown_fence_removed"]


def test_the_response_carries_the_model_identity(bundle, field_spec, prompt, input_config) -> None:
    response = extract(bundle, field_spec, prompt, input_config)

    assert response["model"]["model_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert response["model"]["prompt_version"] == "extraction-v2"
    assert response["model"]["schema_version"] == "synthetic-invoice-v1"
    assert response["model"]["field_spec_source"] == "file:schema.yaml"
    assert response["model"]["instruction_provided"] is False
    assert response["model"]["cpu_or_disk_offload"] is False


def test_runtime_is_recorded(bundle, field_spec, prompt, input_config) -> None:
    response = extract(bundle, field_spec, prompt, input_config)

    assert response["runtime"]["inference_latency_ms"] == 1234
    assert response["runtime"]["peak_vram_mb"] == 17920
    assert response["runtime"]["latency_ms"] >= 0


# --- Status: parse_failed --------------------------------------------------


def test_unparseable_output_keeps_the_raw_response(bundle, field_spec, prompt, input_config) -> None:
    response = extract(bundle, field_spec, prompt, input_config, raw="I cannot read it.")

    assert response["status"] == extraction.STATUS_PARSE_FAILED
    assert response["parsing_success"] is False
    assert response["schema_validation_success"] is None
    assert response["candidate_fields"] is None
    assert response["prediction"] is None
    assert response["raw_response"] == "I cannot read it."


# --- Status: schema_validation_failed --------------------------------------


def test_a_wrong_type_keeps_the_candidate_and_drops_the_prediction(
    bundle, field_spec, prompt, input_config
) -> None:
    raw = json.dumps(GOOD_FIELDS | {"total_amount": "120,000"})
    response = extract(bundle, field_spec, prompt, input_config, raw=raw)

    assert response["status"] == extraction.STATUS_SCHEMA_VALIDATION_FAILED
    assert response["parsing_success"] is True
    assert response["schema_validation_success"] is False
    assert response["candidate_fields"]["total_amount"] == "120,000"
    assert response["prediction"] is None
    assert response["validation"]["type_errors"][0]["field"] == "total_amount"


def test_a_missing_key_fails_validation(bundle, field_spec, prompt, input_config) -> None:
    raw = json.dumps({k: v for k, v in GOOD_FIELDS.items() if k != "currency"})
    response = extract(bundle, field_spec, prompt, input_config, raw=raw)

    assert response["status"] == extraction.STATUS_SCHEMA_VALIDATION_FAILED
    assert response["validation"]["missing_fields"] == ["currency"]


def test_an_invented_key_fails_validation(bundle, field_spec, prompt, input_config) -> None:
    raw = json.dumps(GOOD_FIELDS | {"vat": 10})
    response = extract(bundle, field_spec, prompt, input_config, raw=raw)

    assert response["validation"]["unexpected_fields"] == ["vat"]
    assert response["candidate_fields"]["vat"] == 10


# --- Status: inference_error -----------------------------------------------


def test_a_generation_failure_becomes_a_response(bundle, field_spec, prompt, input_config) -> None:
    response = extraction.extract_document(
        image_bytes=png_bytes(),
        filename="SYN-000001.png",
        bundle=bundle,
        field_spec=field_spec,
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


def test_an_unsupported_extension_is_rejected(bundle, field_spec, prompt, input_config) -> None:
    response = extract(bundle, field_spec, prompt, input_config, filename="scan.tiff")

    assert response["status"] == extraction.STATUS_INPUT_ERROR
    assert response["error"]["code"] == "unsupported_extension"
    assert response["runtime"] is None


def test_an_empty_file_is_rejected(bundle, field_spec, prompt, input_config) -> None:
    response = extract(bundle, field_spec, prompt, input_config, image_bytes=b"")

    assert response["error"]["code"] == "empty_file"


def test_a_file_over_the_size_limit_is_rejected(bundle, field_spec, prompt, input_config) -> None:
    oversized = b"\x89PNG\r\n\x1a\n" + b"0" * input_config.max_file_bytes

    response = extract(bundle, field_spec, prompt, input_config, image_bytes=oversized)

    assert response["error"]["code"] == "file_too_large"


def test_a_renamed_file_is_rejected(bundle, field_spec, prompt, input_config) -> None:
    """The extension is not trusted; the real container format is checked."""
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buffer, format="JPEG")

    response = extract(
        bundle, field_spec, prompt, input_config,
        image_bytes=buffer.getvalue(), filename="actually-a-jpeg.png",
    )

    assert response["error"]["code"] == "format_mismatch"


def test_a_non_image_is_rejected(bundle, field_spec, prompt, input_config) -> None:
    response = extract(
        bundle, field_spec, prompt, input_config, image_bytes=b"not an image at all"
    )

    assert response["error"]["code"] == "unreadable_image"


def test_an_oversized_image_is_rejected_before_decoding(
    bundle, field_spec, prompt, input_config
) -> None:
    narrow = replace(input_config, max_width=32, max_height=32)

    response = extract(bundle, field_spec, prompt, input_config=narrow)

    assert response["error"]["code"] == "image_too_large"


def test_input_error_response_matches_the_contract(bundle, field_spec, prompt) -> None:
    response = extraction.input_error_response(
        filename="missing.png",
        code="unreadable_file",
        message="the file could not be read",
        bundle=bundle,
        prompt=prompt,
        field_spec=field_spec,
        document_id="SYN-000009",
    )

    assert response["status"] == extraction.STATUS_INPUT_ERROR
    assert response["source"]["document_id"] == "SYN-000009"
    assert response["parsing_success"] is None
    assert response["prediction"] is None
    assert response["model"]["model_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert response["request_id"].startswith("req-")


def test_unexpected_error_response_matches_the_contract(bundle, field_spec, prompt) -> None:
    response = extraction.unexpected_error_response(
        filename="SYN-000001.png",
        exception=RuntimeError("boom"),
        bundle=bundle,
        prompt=prompt,
        field_spec=field_spec,
        document_id="SYN-000001",
    )

    assert response["status"] == extraction.STATUS_INFERENCE_ERROR
    assert response["error"]["code"] == "unexpected_error"
    assert response["error"]["message"] == "RuntimeError: boom"
    assert response["prediction"] is None
    assert json.loads(json.dumps(response)) == response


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
    "pages",
    "field_sources",
    "row_sources",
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
    bundle, field_spec, prompt, input_config, raw: str, expected_status: str
) -> None:
    response = extract(bundle, field_spec, prompt, input_config, raw=raw)

    assert set(response) == CONTRACT_KEYS
    assert response["status"] == expected_status


@pytest.mark.parametrize(
    "raw", [json.dumps(GOOD_FIELDS), "no json", json.dumps(GOOD_FIELDS | {"vat": 1})]
)
def test_every_response_is_json_serialisable(
    bundle, field_spec, prompt, input_config, raw: str
) -> None:
    """Phase 3 returns this straight over HTTP, so it must serialise as is."""
    response = extract(bundle, field_spec, prompt, input_config, raw=raw)

    assert json.loads(json.dumps(response)) == response


def test_the_contract_version_is_reported(bundle, field_spec, prompt, input_config) -> None:
    assert extract(bundle, field_spec, prompt, input_config)["contract_version"] == "1"


def test_request_ids_are_unique(bundle, field_spec, prompt, input_config) -> None:
    first = extract(bundle, field_spec, prompt, input_config)["request_id"]
    second = extract(bundle, field_spec, prompt, input_config)["request_id"]

    assert first != second


def test_an_explicit_request_id_is_kept(bundle, field_spec, prompt, input_config) -> None:
    response = extract(bundle, field_spec, prompt, input_config, request_id="req-fixed")

    assert response["request_id"] == "req-fixed"


def test_an_upload_without_a_document_id_reports_null(
    bundle, field_spec, prompt, input_config
) -> None:
    """Web uploads have no manifest id (SPEC.md 10)."""
    response = extract(bundle, field_spec, prompt, input_config, document_id=None)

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


# --- PDF input (SPEC.md 8) -------------------------------------------------


def pdf_bytes(pages: int = 2, size: tuple[int, int] = (300, 400)) -> bytes:
    """A synthetic multi-page PDF. No real document is ever used in a test."""
    images = [
        Image.new("RGB", size, (250 - index * 10, 250, 250)) for index in range(pages)
    ]
    buffer = io.BytesIO()
    images[0].save(
        buffer, format="PDF", save_all=True, append_images=images[1:], resolution=72.0
    )
    return buffer.getvalue()


def paged_responder(answers: list[str]) -> Any:
    """Answer differently per page, in order."""
    state = {"index": 0}

    def _run(bundle: Any, image: Any, prompt_text: str) -> InferenceResult:
        raw = answers[min(state["index"], len(answers) - 1)]
        state["index"] += 1
        return InferenceResult(raw, 1000 + state["index"], 100 + state["index"], 200)

    return _run


def test_a_pdf_is_accepted(input_config: config.InputConfig) -> None:
    pages = extraction.decode_pages(pdf_bytes(2), "invoice.pdf", input_config)

    assert len(pages) == 2
    assert all(page.mode == "RGB" for page in pages)


def test_pdf_pages_are_rendered_at_the_configured_dpi(
    input_config: config.InputConfig,
) -> None:
    """72pt wide at 150 dpi is about 625px; the exact value is pdfium's."""
    pages = extraction.decode_pages(pdf_bytes(1, (300, 400)), "a.pdf", input_config)

    width, height = pages[0].size
    assert width > 300 and height > 400
    assert abs(width / height - 300 / 400) < 0.05


def test_each_pdf_page_is_sent_to_the_model_separately(
    bundle, field_spec, prompt, input_config
) -> None:
    answers = [json.dumps(GOOD_FIELDS), json.dumps(GOOD_FIELDS)]
    response = extraction.extract_document(
        image_bytes=pdf_bytes(2),
        filename="invoice.pdf",
        bundle=bundle,
        field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        run_inference_fn=paged_responder(answers),
    )

    assert response["source"]["page_count"] == 2
    assert [page["page"] for page in response["pages"]] == [1, 2]
    assert all(page["status"] == "ok" for page in response["pages"])


def test_fields_from_later_pages_are_merged_in(
    bundle, field_spec, prompt, input_config
) -> None:
    """A header on page 1 and a note on page 2 make one document."""
    first = json.dumps(GOOD_FIELDS)
    second = json.dumps(
        {key: None for key in GOOD_FIELDS} | {"reference_note": "TEST-NOTE-0042"}
    )
    response = extraction.extract_document(
        image_bytes=pdf_bytes(2),
        filename="invoice.pdf",
        bundle=bundle,
        field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        run_inference_fn=paged_responder([first, second]),
    )

    assert response["status"] == extraction.STATUS_OK
    assert response["candidate_fields"]["invoice_no"] == "TEST-2026-0001"
    assert response["candidate_fields"]["reference_note"] == "TEST-NOTE-0042"
    assert response["field_sources"]["invoice_no"] == 1
    assert response["field_sources"]["reference_note"] == 2


def test_a_merged_prediction_says_so(bundle, field_spec, prompt, input_config) -> None:
    response = extraction.extract_document(
        image_bytes=pdf_bytes(2),
        filename="invoice.pdf",
        bundle=bundle,
        field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        run_inference_fn=paged_responder([json.dumps(GOOD_FIELDS)] * 2),
    )

    assert extraction.WARNING_MERGED_FROM_PAGES in response["prediction"]["warnings"]


def test_a_multi_page_document_has_no_single_raw_response(
    bundle, field_spec, prompt, input_config
) -> None:
    """Each page's raw answer lives on that page, not concatenated."""
    response = extraction.extract_document(
        image_bytes=pdf_bytes(2),
        filename="invoice.pdf",
        bundle=bundle,
        field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        run_inference_fn=paged_responder([json.dumps(GOOD_FIELDS)] * 2),
    )

    assert response["raw_response"] is None
    assert all(page["raw_response"] for page in response["pages"])


def test_a_single_page_pdf_behaves_like_an_image(
    bundle, field_spec, prompt, input_config
) -> None:
    response = extraction.extract_document(
        image_bytes=pdf_bytes(1),
        filename="invoice.pdf",
        bundle=bundle,
        field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        run_inference_fn=paged_responder([json.dumps(GOOD_FIELDS)]),
    )

    assert response["source"]["page_count"] == 1
    assert response["raw_response"] == json.dumps(GOOD_FIELDS)
    assert response["prediction"]["warnings"] == []


def test_one_unreadable_page_does_not_lose_the_others(
    bundle, field_spec, prompt, input_config
) -> None:
    response = extraction.extract_document(
        image_bytes=pdf_bytes(2),
        filename="invoice.pdf",
        bundle=bundle,
        field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        run_inference_fn=paged_responder(["I cannot read this page.", json.dumps(GOOD_FIELDS)]),
    )

    assert response["status"] == extraction.STATUS_OK
    assert response["pages"][0]["status"] == extraction.STATUS_PARSE_FAILED
    assert response["pages"][1]["status"] == extraction.STATUS_OK
    assert response["candidate_fields"] == GOOD_FIELDS


def test_a_pdf_where_no_page_parses_fails(bundle, field_spec, prompt, input_config) -> None:
    response = extraction.extract_document(
        image_bytes=pdf_bytes(2),
        filename="invoice.pdf",
        bundle=bundle,
        field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        run_inference_fn=paged_responder(["no json", "still no json"]),
    )

    assert response["status"] == extraction.STATUS_PARSE_FAILED
    assert response["candidate_fields"] is None
    assert response["prediction"] is None


def test_too_many_pages_is_rejected(bundle, field_spec, prompt, input_config) -> None:
    narrow = replace(input_config, max_pdf_pages=1)

    response = extraction.extract_document(
        image_bytes=pdf_bytes(3),
        filename="invoice.pdf",
        bundle=bundle,
        field_spec=field_spec,
        prompt=prompt,
        input_config=narrow,
        run_inference_fn=responder(json.dumps(GOOD_FIELDS)),
    )

    assert response["status"] == extraction.STATUS_INPUT_ERROR
    assert response["error"]["code"] == "too_many_pages"


def test_a_png_renamed_to_pdf_is_rejected(bundle, field_spec, prompt, input_config) -> None:
    response = extract(
        bundle, field_spec, prompt, input_config,
        image_bytes=png_bytes(), filename="actually-a-png.pdf",
    )

    assert response["error"]["code"] == "format_mismatch"


def test_a_corrupt_pdf_is_rejected(bundle, field_spec, prompt, input_config) -> None:
    response = extract(
        bundle, field_spec, prompt, input_config,
        image_bytes=b"%PDF-1.6\nnot really a pdf", filename="broken.pdf",
    )

    assert response["error"]["code"] == "unreadable_pdf"


# --- Page merging (pure) ---------------------------------------------------


def test_the_first_non_null_value_wins(field_spec: config.FieldSpec) -> None:
    merged, sources, _ = extraction.merge_page_candidates(
        [
            {"invoice_no": None, "supplier": "FROM-PAGE-1"},
            {"invoice_no": "FROM-PAGE-2", "supplier": "FROM-PAGE-2"},
        ],
        field_spec,
    )

    assert merged["invoice_no"] == "FROM-PAGE-2"
    assert merged["supplier"] == "FROM-PAGE-1"
    assert sources == {"invoice_no": 2, "supplier": 1}


def test_a_field_null_on_every_page_stays_null(field_spec: config.FieldSpec) -> None:
    merged, sources, _ = extraction.merge_page_candidates(
        [{"invoice_no": None}, {"invoice_no": None}], field_spec
    )

    assert merged["invoice_no"] is None
    assert sources["invoice_no"] is None


def test_a_key_no_page_produced_stays_absent(field_spec: config.FieldSpec) -> None:
    """So schema validation still reports it as missing."""
    merged, _, _ = extraction.merge_page_candidates([{"invoice_no": "X"}], field_spec)

    assert "currency" not in merged


def test_unexpected_keys_survive_the_merge(field_spec: config.FieldSpec) -> None:
    """Dropping them would hide what the model invented."""
    merged, sources, _ = extraction.merge_page_candidates(
        [{"invoice_no": "X"}, {"vat_amount": 100}], field_spec
    )

    assert merged["vat_amount"] == 100
    assert sources["vat_amount"] == 2


def test_no_candidate_at_all_merges_to_nothing(field_spec: config.FieldSpec) -> None:
    """An all-null object would validate and look like a real extraction."""
    merged, sources, _ = extraction.merge_page_candidates([None, None], field_spec)

    assert merged is None
    assert sources == {}


# --- Repeating rows (SPEC.md 9, 10) ----------------------------------------


ROW_SPEC_TEXT = "\n".join(
    ["invoice_no", "total_usd: number", "[rows]", "line_no", "unit_price: number"]
)


@pytest.fixture(scope="module")
def row_spec() -> config.FieldSpec:
    return config.parse_field_spec(ROW_SPEC_TEXT)


@pytest.fixture(scope="module")
def row_prompt() -> config.PromptFile:
    return config.load_prompt(REPO_ROOT / "prompts" / "extraction-v3.txt")


def page_answer(invoice, total, rows):
    return json.dumps(
        {"invoice_no": invoice, "total_usd": total, "rows": rows}, ensure_ascii=False
    )


def test_rows_from_every_page_are_kept(row_spec, row_prompt, bundle, input_config):
    """The failure that motivated rows: page 2 held the table, page 1 a note."""
    response = extraction.extract_document(
        image_bytes=pdf_bytes(pages=2),
        filename="two-page.pdf",
        bundle=bundle,
        field_spec=row_spec,
        prompt=row_prompt,
        input_config=input_config,
        run_inference_fn=paged_responder(
            [
                page_answer("INV-1", None, []),
                page_answer(
                    None,
                    693.97,
                    [
                        {"line_no": "1.1", "unit_price": 131.95},
                        {"line_no": "2.1", "unit_price": 313.49},
                    ],
                ),
            ]
        ),
    )

    assert response["status"] == extraction.STATUS_OK
    assert response["prediction"]["rows"] == [
        {"line_no": "1.1", "unit_price": 131.95},
        {"line_no": "2.1", "unit_price": 313.49},
    ]
    assert response["prediction"]["fields"] == {"invoice_no": "INV-1", "total_usd": 693.97}


def test_row_sources_say_which_page_each_row_came_from(
    row_spec, row_prompt, bundle, input_config
):
    response = extraction.extract_document(
        image_bytes=pdf_bytes(pages=2),
        filename="two-page.pdf",
        bundle=bundle,
        field_spec=row_spec,
        prompt=row_prompt,
        input_config=input_config,
        run_inference_fn=paged_responder(
            [
                page_answer("INV-1", None, [{"line_no": "1.1", "unit_price": 1.0}]),
                page_answer(
                    None,
                    2.0,
                    [
                        {"line_no": "2.1", "unit_price": 2.0},
                        {"line_no": "3.1", "unit_price": 3.0},
                    ],
                ),
            ]
        ),
    )

    assert response["row_sources"] == [1, 2, 2]


def test_a_row_is_not_merged_field_by_field(
    row_spec, row_prompt, bundle, input_config
):
    """Rows append; taking the first non-null per column would blend pages."""
    merged, _, sources = extraction.merge_page_candidates(
        [
            {"invoice_no": "A", "total_usd": None, "rows": [{"line_no": "1.1"}]},
            {"invoice_no": None, "total_usd": 9.0, "rows": [{"line_no": "2.1"}]},
        ],
        row_spec,
    )

    assert merged["rows"] == [{"line_no": "1.1"}, {"line_no": "2.1"}]
    assert sources == [1, 2]


def test_a_spec_without_rows_still_merges_as_before(field_spec):
    """The existing behaviour is untouched when no repeating group is asked for."""
    merged, sources, row_sources = extraction.merge_page_candidates(
        [{"invoice_no": "A"}, {"invoice_no": "B"}], field_spec
    )

    assert merged["invoice_no"] == "A"
    assert sources["invoice_no"] == 1
    assert row_sources == []


def test_a_bad_row_fails_validation_without_being_repaired(
    row_spec, row_prompt, bundle, input_config
):
    response = extraction.extract_document(
        image_bytes=png_bytes(),
        filename="one.png",
        bundle=bundle,
        field_spec=row_spec,
        prompt=row_prompt,
        input_config=input_config,
        run_inference_fn=responder(
            page_answer("INV-1", 1.0, [{"line_no": "1.1", "unit_price": "비쌈"}])
        ),
    )

    assert response["status"] == extraction.STATUS_SCHEMA_VALIDATION_FAILED
    assert response["prediction"] is None
    assert response["candidate_fields"]["rows"] == [
        {"line_no": "1.1", "unit_price": "비쌈"}
    ]
    errors = response["validation"]["row_errors"]
    assert errors[0]["row"] == 1
    assert errors[0]["type_errors"][0]["field"] == "unit_price"


def test_an_empty_table_is_not_an_error(row_spec, row_prompt, bundle, input_config):
    """A page with no line items is a fact about the page, not a failure."""
    response = extraction.extract_document(
        image_bytes=png_bytes(),
        filename="one.png",
        bundle=bundle,
        field_spec=row_spec,
        prompt=row_prompt,
        input_config=input_config,
        run_inference_fn=responder(page_answer("INV-1", 1.0, [])),
    )

    assert response["status"] == extraction.STATUS_OK
    assert response["prediction"]["rows"] == []


def test_a_prompt_without_a_rows_slot_is_refused(row_spec, prompt):
    """Rendering would silently ask for no rows at all."""
    with pytest.raises(extraction.ExtractionError, match="SCHEMA_ROWS_JSON"):
        extraction.render_prompt(prompt, row_spec)


def test_the_rows_shape_reaches_the_prompt(row_spec, row_prompt):
    rendered = extraction.render_prompt(row_prompt, row_spec)

    assert '"line_no": "string"' in rendered
    assert '"unit_price": "number"' in rendered


def test_a_spec_without_rows_renders_an_empty_array(field_spec, row_prompt):
    rendered = extraction.render_prompt(row_prompt, field_spec)

    assert "[]" in rendered
