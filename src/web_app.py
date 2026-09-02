"""Gradio adapter for the extraction service (SPEC.md 11).

This file is deliberately thin. It converts an upload into ``bytes`` plus a
filename, calls :func:`src.extraction.extract_document`, and places the fields
of the response into screen components. It makes no decision about whether a
result is good, repairs nothing, and stores nothing.

It is the only module that imports Gradio. In Phase 3 the FastAPI backend calls
the same service function, and deleting this file plus the ``web`` CLI command
removes the whole Phase 1 UI.

Privacy: uploads and results are never written to ``data/`` or ``artifacts/``,
and the log lines carry only a request id, an extension, a byte count, a
duration and a success flag - never the filename, the image or the extraction.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Final

import gradio as gr

from src import extraction
from src.config import InputConfig, PromptFile, SchemaConfig, WebConfig
from src.model_loader import ModelBundle

__all__ = [
    "Display",
    "NO_UPLOAD_MESSAGE",
    "build_display",
    "handle_upload",
    "prepare_temp_dir",
    "build_interface",
    "launch",
]

logger = logging.getLogger("qwen3vl.web")

NO_UPLOAD_MESSAGE: Final[str] = "Select a document image first."

_STATUS_LABELS: Final[dict[str, str]] = {
    extraction.STATUS_OK: "Extracted",
    extraction.STATUS_PARSE_FAILED: "The model did not return JSON",
    extraction.STATUS_SCHEMA_VALIDATION_FAILED: "The JSON does not match the schema",
    extraction.STATUS_INPUT_ERROR: "The file was rejected",
    extraction.STATUS_INFERENCE_ERROR: "The model failed to answer",
}

SYNTHETIC_NOTICE: Final[str] = (
    "Upload synthetic or approved test documents only. Real customer, employee "
    "or supplier documents must not be uploaded, including masked copies."
)


@dataclass(frozen=True)
class Display:
    """What the screen shows. One field per output component."""

    summary: str
    prediction: dict[str, Any] | None
    details: dict[str, Any] | None
    raw_response: str
    runtime: str


def build_display(response: dict[str, Any], web_config: WebConfig) -> Display:
    """Lay a response out for the screen. No interpretation, no recomputation."""
    status = response["status"]
    label = _STATUS_LABELS.get(status, status)
    error = response.get("error")

    lines = [f"**{label}**", "", f"`status`: `{status}`"]
    if error:
        lines.append(f"`error`: `{error['code']}` - {error['message']}")
    lines.append(f"`parsing_success`: `{response['parsing_success']}`")
    lines.append(
        f"`schema_validation_success`: `{response['schema_validation_success']}`"
    )
    model = response.get("model") or {}
    if model:
        lines += [
            "",
            f"`model`: `{model.get('model_id')}`",
            f"`prompt`: `{model.get('prompt_version')}` "
            f"`schema`: `{model.get('schema_version')}`",
        ]

    details: dict[str, Any] | None = None
    if response["candidate_fields"] is not None or response["validation"] is not None:
        details = {
            "candidate_fields": response["candidate_fields"],
            "validation": response["validation"],
        }

    runtime = ""
    if web_config.show_runtime_metrics and response.get("runtime"):
        metrics = response["runtime"]
        runtime = (
            f"latency {metrics.get('latency_ms')} ms "
            f"(inference {metrics.get('inference_latency_ms')} ms) - "
            f"peak VRAM {metrics.get('peak_vram_mb')} MB "
            f"(reserved {metrics.get('peak_vram_reserved_mb')} MB)"
        )

    raw = ""
    if web_config.show_raw_response and response.get("raw_response"):
        raw = response["raw_response"]

    return Display(
        summary="\n".join(lines),
        prediction=response["prediction"],
        details=details,
        raw_response=raw,
        runtime=runtime,
    )


def handle_upload(
    file_path: str | None,
    *,
    bundle: ModelBundle,
    schema: SchemaConfig,
    prompt: PromptFile,
    input_config: InputConfig,
    web_config: WebConfig,
    extract_fn: Callable[..., dict[str, Any]] | None = None,
) -> Display:
    """Turn one upload into a response, then into screen values.

    Reading the uploaded temporary file is the only filesystem work done here;
    the path itself never reaches the service function.
    """
    extract = extract_fn or extraction.extract_document
    request_id = extraction.new_request_id()
    started = time.perf_counter()

    if not file_path:
        response = extraction.input_error_response(
            filename="",
            code="missing_input",
            message=NO_UPLOAD_MESSAGE,
            bundle=bundle,
            prompt=prompt,
            schema=schema,
            request_id=request_id,
        )
        _log(request_id, "", 0, started, response["status"])
        return build_display(response, web_config)

    source = Path(file_path)
    try:
        image_bytes = source.read_bytes()
    except OSError as exc:
        response = extraction.input_error_response(
            filename=source.name,
            code="unreadable_file",
            message=f"the upload could not be read ({exc.strerror or exc})",
            bundle=bundle,
            prompt=prompt,
            schema=schema,
            request_id=request_id,
        )
        _log(request_id, source.suffix, 0, started, response["status"])
        return build_display(response, web_config)

    response = extract(
        image_bytes=image_bytes,
        filename=source.name,
        bundle=bundle,
        schema=schema,
        prompt=prompt,
        input_config=input_config,
        document_id=None,
        request_id=request_id,
    )
    _log(request_id, source.suffix, len(image_bytes), started, response["status"])
    return build_display(response, web_config)


def _log(
    request_id: str, suffix: str, size: int, started: float, status: str
) -> None:
    """Log only what SPEC.md 11 permits: no filename, no image, no result."""
    logger.info(
        "request_id=%s extension=%s bytes=%d duration_ms=%d status=%s",
        request_id,
        (suffix or "none").lower(),
        size,
        int((time.perf_counter() - started) * 1000),
        status,
    )


def prepare_temp_dir(web_config: WebConfig) -> Path:
    """Isolate Gradio's upload cache and drop anything stale.

    Gradio writes uploads to disk before a handler sees them, so the honest
    guarantee is an isolated directory with a retention policy, not "nothing
    ever touches the disk".
    """
    temp_dir = Path(web_config.temp_dir)
    if not temp_dir.is_absolute():
        temp_dir = Path.cwd() / temp_dir
    temp_dir.mkdir(parents=True, exist_ok=True)

    if web_config.cleanup_temp_on_start:
        cutoff = time.time() - web_config.max_temp_age_hours * 3600
        for path in sorted(temp_dir.rglob("*"), reverse=True):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
                elif path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
            except OSError:  # pragma: no cover - transient filesystem races
                logger.warning("could not remove a stale upload from the temp dir")

    os.environ["GRADIO_TEMP_DIR"] = str(temp_dir)
    return temp_dir


def build_interface(
    *,
    bundle: ModelBundle,
    schema: SchemaConfig,
    prompt: PromptFile,
    input_config: InputConfig,
    web_config: WebConfig,
) -> gr.Blocks:
    """Build the screen. One upload in, one extraction response out."""

    def on_run(file_path: str | None) -> tuple[Any, ...]:
        display = handle_upload(
            file_path,
            bundle=bundle,
            schema=schema,
            prompt=prompt,
            input_config=input_config,
            web_config=web_config,
        )
        return (
            display.summary,
            display.prediction,
            display.details,
            display.raw_response,
            display.runtime,
        )

    with gr.Blocks(
        title="Qwen3-VL document extraction (Phase 1)",
        analytics_enabled=web_config.analytics_enabled,
    ) as demo:
        gr.Markdown("## Qwen3-VL document extraction\nBaseline, no tuning.")
        if web_config.synthetic_notice:
            gr.Markdown(f"> {SYNTHETIC_NOTICE}")

        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.File(
                    label=(
                        "Document image "
                        f"({', '.join(input_config.allowed_extensions)}, "
                        f"max {input_config.max_file_mb} MB)"
                    ),
                    file_count="single",
                    file_types=list(input_config.allowed_extensions),
                    type="filepath",
                )
                run = gr.Button("Extract", variant="primary")
            with gr.Column(scale=2):
                summary = gr.Markdown(label="Result")
                prediction = gr.JSON(label="prediction")
                details = gr.JSON(label="candidate_fields and validation")
                raw = gr.Textbox(
                    label="raw_response",
                    lines=8,
                    visible=web_config.show_raw_response,
                )
                runtime = gr.Markdown(visible=web_config.show_runtime_metrics)

        run.click(
            on_run,
            inputs=[upload],
            outputs=[summary, prediction, details, raw, runtime],
            concurrency_limit=web_config.event_concurrency,
        )

    demo.queue(default_concurrency_limit=web_config.event_concurrency)
    return demo


def launch(
    *,
    bundle: ModelBundle,
    schema: SchemaConfig,
    prompt: PromptFile,
    input_config: InputConfig,
    web_config: WebConfig,
) -> None:  # pragma: no cover - starts a server
    """Serve the UI on the loopback interface only.

    There is no authentication, so the config validator accepts only
    ``127.0.0.1`` and ``share: false``. Reach it over SSH port forwarding.
    """
    prepare_temp_dir(web_config)
    demo = build_interface(
        bundle=bundle,
        schema=schema,
        prompt=prompt,
        input_config=input_config,
        web_config=web_config,
    )
    demo.launch(
        server_name=web_config.host,
        server_port=web_config.port,
        share=web_config.share,
        show_api=False,
        inbrowser=False,
    )
