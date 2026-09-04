"""Web UI adapter tests (SPEC.md 19).

The UI must stay thin: it converts an upload to bytes, calls the service
function and places the response on the screen. These tests substitute the
service function, so no model is needed, and check that the adapter adds no
logic of its own.
"""

from __future__ import annotations

import io
import json
import logging
import time
from pathlib import Path
from typing import Any

import gradio as gr
import pytest
from PIL import Image

from src import config, extraction, model_loader, web_app
from src.inference import InferenceResult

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
def web_config() -> config.WebConfig:
    return config.load_web_config(REPO_ROOT / "configs" / "web.yaml")


@pytest.fixture(scope="module")
def bundle() -> model_loader.ModelBundle:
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


@pytest.fixture
def upload(tmp_path: Path) -> Path:
    path = tmp_path / "SYN-000001.png"
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(buffer, format="PNG")
    path.write_bytes(buffer.getvalue())
    return path


def _fake_extract(response: dict[str, Any]) -> Any:
    """A service-function substitute that records how it was called."""
    calls: list[dict[str, Any]] = []

    def _extract(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return response

    _extract.calls = calls  # type: ignore[attr-defined]
    return _extract


def _response(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "contract_version": "1",
        "request_id": "req-test",
        "source": {
            "filename": "SYN-000001.png", "document_id": None, "page_count": 1,
        },
        "status": extraction.STATUS_OK,
        "error": None,
        "parsing_success": True,
        "schema_validation_success": True,
        "candidate_fields": dict(GOOD_FIELDS),
        "validation": {"missing_fields": [], "unexpected_fields": [], "type_errors": []},
        "prediction": {
            "document_id": None,
            "document_type": "synthetic_invoice",
            "fields": dict(GOOD_FIELDS),
            "warnings": [],
        },
        "raw_response": json.dumps(GOOD_FIELDS),
        "pages": [
            {
                "page": 1,
                "status": extraction.STATUS_OK,
                "error": None,
                "parsing_success": True,
                "schema_validation_success": True,
                "candidate_fields": dict(GOOD_FIELDS),
                "validation": {
                    "missing_fields": [], "unexpected_fields": [], "type_errors": [],
                },
                "warnings": [],
                "raw_response": json.dumps(GOOD_FIELDS),
                "runtime": {
                    "inference_latency_ms": 2180,
                    "peak_vram_mb": 17920,
                    "peak_vram_reserved_mb": 18432,
                },
            }
        ],
        "field_sources": {key: 1 for key in GOOD_FIELDS},
        "model": {
            "model_id": "Qwen/Qwen3-VL-8B-Instruct",
            "resolved_revision": "a" * 40,
            "prompt_version": "extraction-v1",
            "schema_version": "synthetic-invoice-v1",
            "generation_config": {"max_new_tokens": 1024, "do_sample": False},
            "attn_implementation": "sdpa",
            "device_map": {"": "cuda:0"},
            "cpu_or_disk_offload": False,
        },
        "runtime": {
            "latency_ms": 2310,
            "inference_latency_ms": 2180,
            "peak_vram_mb": 17920,
            "peak_vram_reserved_mb": 18432,
        },
    }
    base.update(overrides)
    return base


FIELDS_TEXT = "\n".join(
    [
        "invoice_no",
        "date",
        "supplier",
        "currency",
        "total_amount: integer",
        "reference_note: string, optional",
    ]
)


def _handle(
    upload_path, bundle, field_spec, prompt, input_config, web_config, extract_fn,
    fields_text: str = FIELDS_TEXT, instruction: str = "",
):
    return web_app.handle_upload(
        str(upload_path) if upload_path is not None else None,
        fields_text,
        instruction,
        bundle=bundle,
        default_field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        web_config=web_config,
        extract_fn=extract_fn,
    )


# --- The adapter calls the service function correctly ----------------------


def test_the_service_function_receives_bytes_and_a_filename(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    """A temporary upload path must never reach the service function."""
    fake = _fake_extract(_response())

    _handle(upload, bundle, field_spec, prompt, input_config, web_config, fake)

    call = fake.calls[0]
    assert call["image_bytes"] == upload.read_bytes()
    assert call["filename"] == "SYN-000001.png"
    assert "file_path" not in call
    assert not any(isinstance(value, Path) for value in call.values())


def test_a_web_upload_has_no_document_id(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    fake = _fake_extract(_response())

    _handle(upload, bundle, field_spec, prompt, input_config, web_config, fake)

    assert fake.calls[0]["document_id"] is None


def test_each_request_gets_its_own_id(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    fake = _fake_extract(_response())

    _handle(upload, bundle, field_spec, prompt, input_config, web_config, fake)
    _handle(upload, bundle, field_spec, prompt, input_config, web_config, fake)

    assert fake.calls[0]["request_id"] != fake.calls[1]["request_id"]


# --- Display of each status ------------------------------------------------


def test_a_successful_extraction_is_displayed(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    display = _handle(
        upload, bundle, field_spec, prompt, input_config, web_config,
        _fake_extract(_response()),
    )

    assert web_app._STATUS_LABELS[extraction.STATUS_OK] in display.summary
    assert display.prediction["fields"] == GOOD_FIELDS
    assert display.raw_response == json.dumps(GOOD_FIELDS)
    assert "17920" in display.runtime


def test_a_parse_failure_is_shown_without_a_prediction(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    response = _response(
        status=extraction.STATUS_PARSE_FAILED,
        error={"code": "json_not_found", "message": "the response is empty"},
        parsing_success=False,
        schema_validation_success=None,
        candidate_fields=None,
        validation=None,
        prediction=None,
        raw_response="I cannot read it.",
    )

    display = _handle(
        upload, bundle, field_spec, prompt, input_config, web_config, _fake_extract(response)
    )

    assert web_app._STATUS_LABELS[extraction.STATUS_PARSE_FAILED] in display.summary
    assert "json_not_found" in display.summary
    assert display.prediction is None
    assert display.raw_response == "I cannot read it."


def test_a_schema_failure_shows_the_untouched_candidate(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    response = _response(
        status=extraction.STATUS_SCHEMA_VALIDATION_FAILED,
        error={"code": "schema_validation_failed", "message": "unexpected ['vat']"},
        schema_validation_success=False,
        candidate_fields=GOOD_FIELDS | {"vat": 10},
        validation={"missing_fields": [], "unexpected_fields": ["vat"], "type_errors": []},
        prediction=None,
    )

    display = _handle(
        upload, bundle, field_spec, prompt, input_config, web_config, _fake_extract(response)
    )

    assert display.prediction is None
    assert display.details["candidate_fields"]["vat"] == 10
    assert display.details["validation"]["unexpected_fields"] == ["vat"]


def test_an_inference_failure_keeps_the_process_alive(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    response = _response(
        status=extraction.STATUS_INFERENCE_ERROR,
        error={"code": "inference_failed", "message": "CUDA out of memory"},
        parsing_success=None,
        schema_validation_success=None,
        candidate_fields=None,
        validation=None,
        prediction=None,
        raw_response=None,
    )

    display = _handle(
        upload, bundle, field_spec, prompt, input_config, web_config, _fake_extract(response)
    )

    assert "CUDA out of memory" in display.summary
    assert display.raw_response == ""


# --- Missing and unreadable uploads ----------------------------------------


def test_a_missing_upload_produces_an_input_error(
    bundle, field_spec, prompt, input_config, web_config
) -> None:
    """The response comes from extraction, not assembled by the UI."""
    fake = _fake_extract(_response())

    display = _handle(None, bundle, field_spec, prompt, input_config, web_config, fake)

    assert fake.calls == []
    assert web_app._STATUS_LABELS[extraction.STATUS_INPUT_ERROR] in display.summary
    assert web_app.NO_UPLOAD_MESSAGE in display.summary
    assert display.prediction is None


def test_an_unreadable_upload_produces_an_input_error(
    tmp_path, bundle, field_spec, prompt, input_config, web_config
) -> None:
    fake = _fake_extract(_response())

    display = _handle(
        tmp_path / "gone.png", bundle, field_spec, prompt, input_config, web_config, fake
    )

    assert fake.calls == []
    assert "unreadable_file" in display.summary


def test_the_real_service_function_rejects_a_bad_extension(
    tmp_path, bundle, field_spec, prompt, input_config, web_config
) -> None:
    """End to end through the real validator, still without a model."""
    path = tmp_path / "notes.txt"
    path.write_bytes(b"hello")

    display = _handle(path, bundle, field_spec, prompt, input_config, web_config, None)

    assert "unsupported_extension" in display.summary


# --- Display options -------------------------------------------------------


def _web_config_with(web_config: config.WebConfig, **overrides: Any) -> config.WebConfig:
    values = {
        "path": web_config.path,
        "host": web_config.host,
        "port": web_config.port,
        "share": web_config.share,
        "event_concurrency": web_config.event_concurrency,
        "show_raw_response": web_config.show_raw_response,
        "show_runtime_metrics": web_config.show_runtime_metrics,
        "synthetic_notice": web_config.synthetic_notice,
        "temp_dir": web_config.temp_dir,
        "cleanup_temp_on_start": web_config.cleanup_temp_on_start,
        "max_temp_age_hours": web_config.max_temp_age_hours,
        "analytics_enabled": web_config.analytics_enabled,
    }
    values.update(overrides)
    return config.WebConfig(**values)


def test_the_raw_response_can_be_hidden(web_config) -> None:
    hidden = _web_config_with(web_config, show_raw_response=False)

    display = web_app.build_display(_response(), hidden)

    assert display.raw_response == ""


def test_runtime_metrics_can_be_hidden(web_config) -> None:
    hidden = _web_config_with(web_config, show_runtime_metrics=False)

    display = web_app.build_display(_response(), hidden)

    assert display.runtime == ""


# --- Logging (SPEC.md 11) --------------------------------------------------


def test_a_multi_page_result_is_shown_per_page(web_config) -> None:
    """A merged answer must show which page each value came from."""
    second = {
        "page": 2,
        "status": extraction.STATUS_OK,
        "error": None,
        "parsing_success": True,
        "schema_validation_success": True,
        "candidate_fields": {"reference_note": "TEST-NOTE-0042"},
        "validation": {"missing_fields": [], "unexpected_fields": [], "type_errors": []},
        "warnings": [],
        "raw_response": '{"reference_note": "TEST-NOTE-0042"}',
        "runtime": {"inference_latency_ms": 900, "peak_vram_mb": 1, "peak_vram_reserved_mb": 2},
    }
    response = _response()
    response["source"] = dict(response["source"]) | {"page_count": 2}
    response["pages"] = [response["pages"][0], second]
    response["raw_response"] = None
    response["field_sources"] = {key: 1 for key in GOOD_FIELDS} | {"reference_note": 2}

    display = web_app.build_display(response, web_config)

    assert "`2`" in display.summary and "병합" in display.summary
    assert display.pages["page_count"] == 2
    assert [page["page"] for page in display.pages["pages"]] == [1, 2]
    assert display.details["field_sources"]["reference_note"] == 2
    assert display.raw_response == ""


def test_a_single_page_result_still_shows_one_page(web_config) -> None:
    display = web_app.build_display(_response(), web_config)

    assert display.pages["page_count"] == 1
    assert "`pages`:" not in display.summary


def test_page_raw_responses_follow_the_display_option(web_config) -> None:
    hidden = _web_config_with(web_config, show_raw_response=False)

    display = web_app.build_display(_response(), hidden)

    assert display.pages["pages"][0]["raw_response"] is None


# --- The field list decides what is asked for ------------------------------


def test_the_typed_field_list_becomes_the_request(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    """What the user typed, not the saved file, decides what is extracted."""
    fake = _fake_extract(_response())

    _handle(
        upload, bundle, field_spec, prompt, input_config, web_config, fake,
        fields_text="invoice_no\ntotal_amount: number",
    )

    sent = fake.calls[0]["field_spec"]
    assert sent.field_names == ("invoice_no", "total_amount")
    assert sent.field("total_amount").type == "number"
    assert sent.source == "request"
    assert sent.version.startswith("request:")


def test_the_instruction_reaches_the_request(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    fake = _fake_extract(_response())

    _handle(
        upload, bundle, field_spec, prompt, input_config, web_config, fake,
        fields_text="invoice_no", instruction="The total is on the last page.",
    )

    assert fake.calls[0]["field_spec"].instruction == "The total is on the last page."


def test_an_unusable_field_list_never_reaches_the_model(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    fake = _fake_extract(_response())

    display = _handle(
        upload, bundle, field_spec, prompt, input_config, web_config, fake,
        fields_text="Invoice No\ntotal: money",
    )

    assert fake.calls == []
    assert "invalid_field_spec" in display.summary
    assert web_app.FIELD_SPEC_ERROR_HEADER in display.summary
    assert "not a usable field name" in display.summary
    assert "not understood" in display.summary


def test_an_empty_field_list_is_refused(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    fake = _fake_extract(_response())

    display = _handle(
        upload, bundle, field_spec, prompt, input_config, web_config, fake,
        fields_text="",
    )

    assert fake.calls == []
    assert "at least one field" in display.summary


def test_the_field_list_is_checked_before_the_upload(
    bundle, field_spec, prompt, input_config, web_config
) -> None:
    """A bad list is worth reporting even when no file was chosen."""
    fake = _fake_extract(_response())

    display = _handle(
        None, bundle, field_spec, prompt, input_config, web_config, fake,
        fields_text="Invoice No",
    )

    assert "invalid_field_spec" in display.summary
    assert web_app.FIELD_SPEC_ERROR_HEADER in display.summary


def test_the_real_service_function_answers_the_typed_fields(
    upload, bundle, field_spec, prompt, input_config, web_config
) -> None:
    """End to end through the real prompt and parser, without a model."""
    display = web_app.handle_upload(
        str(upload),
        "invoice_no\ntotal_amount: number",
        "Totals are on the last page.",
        bundle=bundle,
        default_field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        web_config=web_config,
        extract_fn=lambda **kwargs: extraction.extract_document(
            **kwargs,
            run_inference_fn=lambda _b, _i, _text: InferenceResult(
                json.dumps({"invoice_no": "TEST-2026-0001", "total_amount": 2367.11}),
                10, None, None,
            ),
        ),
    )

    assert display.prediction["fields"] == {
        "invoice_no": "TEST-2026-0001",
        "total_amount": 2367.11,
    }


def test_the_log_line_carries_no_filename_image_or_result(
    upload, bundle, field_spec, prompt, input_config, web_config, caplog
) -> None:
    with caplog.at_level(logging.INFO, logger="qwen3vl.web"):
        _handle(
            upload, bundle, field_spec, prompt, input_config, web_config,
            _fake_extract(_response()),
        )

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "SYN-000001" not in message
    assert "EXAMPLE-SUPPLIER-001" not in message
    assert "120000" not in message
    assert "extension=.png" in message
    assert "status=ok" in message
    assert "bytes=" in message and "duration_ms=" in message


# --- Temp directory policy -------------------------------------------------


def test_the_temp_dir_is_created_and_exported(tmp_path, web_config) -> None:
    isolated = _web_config_with(web_config, temp_dir=str(tmp_path / "gradio-temp"))

    created = web_app.prepare_temp_dir(isolated)

    import os

    assert created.is_dir()
    assert os.environ["GRADIO_TEMP_DIR"] == str(created)


def test_stale_uploads_are_removed(tmp_path, web_config) -> None:
    temp_dir = tmp_path / "gradio-temp"
    temp_dir.mkdir()
    stale = temp_dir / "old.png"
    fresh = temp_dir / "new.png"
    stale.write_bytes(b"x")
    fresh.write_bytes(b"y")
    old = time.time() - 48 * 3600
    import os

    os.utime(stale, (old, old))

    web_app.prepare_temp_dir(
        _web_config_with(
            web_config, temp_dir=str(temp_dir), cleanup_temp_on_start=True,
            max_temp_age_hours=24,
        )
    )

    assert not stale.exists()
    assert fresh.exists()


def test_cleanup_can_be_disabled(tmp_path, web_config) -> None:
    temp_dir = tmp_path / "gradio-temp"
    temp_dir.mkdir()
    stale = temp_dir / "old.png"
    stale.write_bytes(b"x")
    old = time.time() - 48 * 3600
    import os

    os.utime(stale, (old, old))

    web_app.prepare_temp_dir(
        _web_config_with(web_config, temp_dir=str(temp_dir), cleanup_temp_on_start=False)
    )

    assert stale.exists()


# --- Interface construction ------------------------------------------------


def test_the_interface_builds_with_the_safe_settings(
    bundle, field_spec, prompt, input_config, web_config
) -> None:
    demo = web_app.build_interface(
        bundle=bundle,
        default_field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        web_config=web_config,
    )

    assert demo.analytics_enabled is False
    assert web_config.host == "127.0.0.1"
    assert web_config.share is False
    assert web_config.event_concurrency == 1


def test_launch_arguments_exist_in_the_installed_gradio(
    web_config, input_config
) -> None:
    """A dropped keyword would otherwise only surface on the GPU pod.

    Gradio 6 removed `show_api`; this test is what catches the next removal.
    """
    import inspect

    accepted = set(inspect.signature(gr.Blocks.launch).parameters)
    kwargs = web_app.launch_kwargs(web_config, input_config)

    unknown = sorted(set(kwargs) - accepted)
    assert unknown == [], f"gradio {gr.__version__} does not accept {unknown}"


def test_launch_binds_to_loopback_without_sharing(web_config, input_config) -> None:
    kwargs = web_app.launch_kwargs(web_config, input_config)

    assert kwargs["server_name"] == "127.0.0.1"
    assert kwargs["share"] is False
    assert kwargs["inbrowser"] is False
    assert kwargs["max_file_size"] == input_config.max_file_bytes


def test_launch_exposes_no_api_surface(web_config, input_config) -> None:
    """Phase 1 serves a UI and nothing else (SPEC.md 2.3)."""
    kwargs = web_app.launch_kwargs(web_config, input_config)

    assert kwargs["footer_links"] == []
    assert kwargs["mcp_server"] is False
    assert kwargs["enable_monitoring"] is False


def test_gradio_is_imported_only_by_this_module() -> None:
    """Phase 3 deletes web_app.py; nothing else may depend on Gradio."""
    for name in ("config", "manifest", "privacy_scan", "output_parser", "extraction",
                 "inference", "model_loader", "cli"):
        source = (REPO_ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
        assert "import gradio" not in source, f"src/{name}.py imports gradio"
