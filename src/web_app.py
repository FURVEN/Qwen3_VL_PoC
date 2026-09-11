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
from src.config import (
    FieldSpec,
    FieldSpecError,
    InputConfig,
    PromptFile,
    WebConfig,
    field_spec_to_text,
    parse_field_spec,
)
from src.model_loader import ModelBundle

__all__ = [
    "Display",
    "NO_UPLOAD_MESSAGE",
    "build_display",
    "handle_upload",
    "prepare_temp_dir",
    "build_interface",
    "launch_kwargs",
    "launch",
]

logger = logging.getLogger("qwen3vl.web")

NO_UPLOAD_MESSAGE: Final[str] = "문서를 먼저 선택하세요."

FIELDS_PLACEHOLDER: Final[str] = (
    "invoice_no\n"
    "invoice_date\n"
    "supplier\n"
    "total_amount: number\n"
    "\n"
    "[rows]\n"
    "line_no\n"
    "description\n"
    "qty: number\n"
    "unit_price: number"
)

FIELDS_HELP: Final[str] = (
    "한 줄에 필드 하나. 타입을 적지 않으면 문자열입니다. "
    "숫자는 `: number`, 정수는 `: integer`, 참/거짓은 `: boolean`으로 지정합니다. "
    "문서에 없는 값은 비어서(null) 돌아오니 따로 표시하지 않아도 됩니다. "
    "품목표처럼 여러 줄이 반복되는 항목은 `[rows]` 아래에 적습니다. "
    "`[rows]` 위는 문서당 하나, 아래는 행마다 하나입니다. "
    "`#`으로 시작하는 줄과 빈 줄은 무시합니다. "
    "필드 이름은 영문 소문자·숫자·밑줄만 쓸 수 있습니다(JSON 키가 됩니다)."
)

INSTRUCTION_HELP: Final[str] = (
    "이번 요청에만 적용할 안내입니다. 예: 합계는 마지막 페이지에 있습니다. "
    "비워 두면 필드 목록만 전달합니다."
)

INSTRUCTION_UNAVAILABLE: Final[str] = (
    "지금 사용 중인 프롬프트 템플릿에는 추가 지시 자리가 없습니다."
)

FIELD_SPEC_ERROR_HEADER: Final[str] = (
    "필드 목록을 해석하지 못했습니다. 아래를 고친 뒤 다시 실행하세요."
)

# Headlines are Korean because they are read by a person. The `status` and
# `error.code` values under them are contract data and stay as they are.
_STATUS_LABELS: Final[dict[str, str]] = {
    extraction.STATUS_OK: "추출 완료",
    extraction.STATUS_PARSE_FAILED: "모델이 JSON을 반환하지 않았습니다",
    extraction.STATUS_SCHEMA_VALIDATION_FAILED: "JSON이 요청한 필드와 맞지 않습니다",
    extraction.STATUS_INPUT_ERROR: "입력이 거부되었습니다",
    extraction.STATUS_INFERENCE_ERROR: "모델이 응답하지 못했습니다",
}

SYNTHETIC_NOTICE: Final[str] = (
    "업로드한 문서는 모델이 실행 중인 기계로 전송됩니다. 로컬에서 실행 중이 "
    "아니라면 그 기계는 GPU Pod입니다. `data/`나 `artifacts/`에 저장하지 않고 "
    "로그에도 남기지 않지만, 문서 자체는 이 브라우저를 떠납니다. "
    "그곳에서 처리해도 되는 문서만 올리세요."
)


@dataclass(frozen=True)
class Display:
    """What the screen shows. One field per output component."""

    summary: str
    prediction: dict[str, Any] | None
    rows: list[list[Any]]
    row_headers: list[str]
    details: dict[str, Any] | None
    pages: dict[str, Any] | None
    raw_response: str
    runtime: str


def build_display(response: dict[str, Any], web_config: WebConfig) -> Display:
    """Lay a response out for the screen. No interpretation, no recomputation."""
    status = response["status"]
    label = _STATUS_LABELS.get(status, status)
    error = response.get("error")

    lines = [f"**{label}**", "", f"`status`: `{status}`"]
    if error:
        if error["code"] == "invalid_field_spec":
            lines += ["", f"`error`: `{error['code']}`", "", FIELD_SPEC_ERROR_HEADER, ""]
            for detail in error["message"].splitlines():
                lines.append(f"- `{detail}`")
        else:
            lines.append(f"`error`: `{error['code']}` — {error['message']}")
    lines.append(f"JSON 파싱: `{response['parsing_success']}`")
    lines.append(f"필드 검증: `{response['schema_validation_success']}`")
    model = response.get("model") or {}
    if model:
        lines += [
            "",
            f"모델: `{model.get('model_id')}`",
            f"프롬프트: `{model.get('prompt_version')}` · "
            f"요청 명세: `{model.get('schema_version')}`",
        ]

    page_count = (response.get("source") or {}).get("page_count") or 0
    if page_count > 1:
        lines.insert(2, f"페이지 `{page_count}`장 — 페이지별로 추출해 병합했습니다")

    details: dict[str, Any] | None = None
    if response["candidate_fields"] is not None or response["validation"] is not None:
        details = {
            "candidate_fields": response["candidate_fields"],
            "validation": response["validation"],
            "field_sources": response.get("field_sources"),
            "row_sources": response.get("row_sources"),
        }

    pages: dict[str, Any] | None = None
    if response.get("pages"):
        pages = {
            "page_count": page_count,
            "pages": [
                {
                    "page": page["page"],
                    "status": page["status"],
                    "parsing_success": page["parsing_success"],
                    "schema_validation_success": page["schema_validation_success"],
                    "error": (page["error"] or {}).get("message"),
                    "candidate_fields": page["candidate_fields"],
                    "raw_response": (
                        page["raw_response"] if web_config.show_raw_response else None
                    ),
                }
                for page in response["pages"]
            ],
        }

    runtime = ""
    if web_config.show_runtime_metrics and response.get("runtime"):
        metrics = response["runtime"]
        runtime = (
            f"전체 {metrics.get('latency_ms')} ms "
            f"(추론 {metrics.get('inference_latency_ms')} ms) · "
            f"최대 VRAM {metrics.get('peak_vram_mb')} MB "
            f"(예약 {metrics.get('peak_vram_reserved_mb')} MB)"
        )

    raw = ""
    if web_config.show_raw_response and response.get("raw_response"):
        raw = response["raw_response"]

    headers, table = _row_table(response)
    return Display(
        summary="\n".join(lines),
        prediction=response["prediction"],
        rows=table,
        row_headers=headers,
        details=details,
        pages=pages,
        raw_response=raw,
        runtime=runtime,
    )


def _row_table(response: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
    """The repeating group as a table, with the page each row came from.

    Read from the prediction, so only validated rows are shown; a failed
    request shows nothing here and the raw output stays available below.
    Values are passed through untouched - the table is a layout, not a
    second interpretation of the answer.
    """
    prediction = response.get("prediction") or {}
    rows = prediction.get("rows") or []
    if not rows:
        return [], []

    columns = list(rows[0])
    sources = response.get("row_sources") or []
    multi_page = (response.get("source") or {}).get("page_count", 0) > 1

    headers = ["#"] + columns + (["페이지"] if multi_page else [])
    table: list[list[Any]] = []
    for position, row in enumerate(rows, start=1):
        line: list[Any] = [position] + [row.get(name) for name in columns]
        if multi_page:
            line.append(sources[position - 1] if position <= len(sources) else None)
        table.append(line)
    return headers, table


def handle_upload(
    file_path: str | None,
    fields_text: str,
    instruction: str,
    *,
    bundle: ModelBundle,
    default_field_spec: FieldSpec,
    prompt: PromptFile,
    input_config: InputConfig,
    web_config: WebConfig,
    extract_fn: Callable[..., dict[str, Any]] | None = None,
) -> Display:
    """Turn one upload plus a field list into a response, then screen values.

    What to extract is decided here, per request, from what the user typed. The
    list becomes a field specification, the specification renders the prompt,
    and the answer is validated against the same specification, so an ad-hoc
    request is checked exactly as a saved one is.

    Reading the uploaded temporary file is the only filesystem work done here;
    the path itself never reaches the service function.
    """
    extract = extract_fn or extraction.extract_document
    request_id = extraction.new_request_id()
    started = time.perf_counter()

    try:
        field_spec = parse_field_spec(
            fields_text,
            document_type=default_field_spec.document_type,
            instruction=instruction or "",
        )
    except FieldSpecError as exc:
        response = extraction.input_error_response(
            filename="",
            code="invalid_field_spec",
            message=str(exc),
            bundle=bundle,
            prompt=prompt,
            field_spec=default_field_spec,
            request_id=request_id,
        )
        _log(request_id, "", 0, started, response["status"])
        return build_display(response, web_config)

    if not file_path:
        response = extraction.input_error_response(
            filename="",
            code="missing_input",
            message=NO_UPLOAD_MESSAGE,
            bundle=bundle,
            prompt=prompt,
            field_spec=field_spec,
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
            message=f"업로드한 파일을 읽지 못했습니다 ({exc.strerror or exc})",
            bundle=bundle,
            prompt=prompt,
            field_spec=field_spec,
            request_id=request_id,
        )
        _log(request_id, source.suffix, 0, started, response["status"])
        return build_display(response, web_config)

    response = extract(
        image_bytes=image_bytes,
        filename=source.name,
        bundle=bundle,
        field_spec=field_spec,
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
    default_field_spec: FieldSpec,
    prompt: PromptFile,
    input_config: InputConfig,
    web_config: WebConfig,
) -> gr.Blocks:
    """Build the screen. A field list plus one upload in, one response out."""

    def on_run(
        file_path: str | None, fields_text: str, instruction: str
    ) -> tuple[Any, ...]:
        display = handle_upload(
            file_path,
            fields_text,
            instruction,
            bundle=bundle,
            default_field_spec=default_field_spec,
            prompt=prompt,
            input_config=input_config,
            web_config=web_config,
        )
        return (
            display.summary,
            gr.Dataframe(
                value=display.rows,
                headers=display.row_headers or None,
                visible=bool(display.rows),
            ),
            display.prediction,
            display.details,
            display.pages,
            display.raw_response,
            display.runtime,
        )

    with gr.Blocks(
        title="Qwen3-VL document extraction (Phase 1)",
        analytics_enabled=web_config.analytics_enabled,
    ) as demo:
        gr.Markdown(
            "## Qwen3-VL 문서 정보 추출\n"
            "튜닝 없는 Baseline입니다. 추출할 필드를 적고 문서를 올리세요."
        )
        if web_config.synthetic_notice:
            gr.Markdown(f"> {SYNTHETIC_NOTICE}")

        with gr.Row():
            with gr.Column(scale=1):
                fields = gr.Textbox(
                    label="추출할 필드",
                    info=FIELDS_HELP,
                    value=field_spec_to_text(default_field_spec),
                    placeholder=FIELDS_PLACEHOLDER,
                    lines=10,
                )
                instruction = gr.Textbox(
                    label="추가 지시 (선택)",
                    info=(
                        INSTRUCTION_HELP
                        if prompt.accepts_instruction
                        else INSTRUCTION_UNAVAILABLE
                    ),
                    placeholder="합계는 마지막 페이지에 있습니다. 소계가 아니라 총액을 읽으세요.",
                    lines=3,
                    interactive=prompt.accepts_instruction,
                )
                upload = gr.File(
                    label=(
                        "문서 "
                        f"({', '.join(input_config.allowed_extensions)}, "
                        f"최대 {input_config.max_file_mb} MB, "
                        f"PDF는 {input_config.max_pdf_pages}페이지까지)"
                    ),
                    file_count="single",
                    file_types=list(input_config.allowed_extensions),
                    type="filepath",
                )
                run = gr.Button("추출 실행", variant="primary")
            with gr.Column(scale=2):
                summary = gr.Markdown(label="결과")
                rows = gr.Dataframe(
                    label="행 (테이블)",
                    interactive=False,
                    wrap=True,
                    visible=False,
                )
                prediction = gr.JSON(label="추출 결과 (prediction)")
                details = gr.JSON(label="모델 원본 값 · 검증 상세 · 출처 페이지")
                pages = gr.JSON(label="페이지별 결과")
                raw = gr.Textbox(
                    label="모델 원문 응답 (raw_response)",
                    lines=8,
                    visible=web_config.show_raw_response,
                )
                runtime = gr.Markdown(visible=web_config.show_runtime_metrics)

        run.click(
            on_run,
            inputs=[upload, fields, instruction],
            outputs=[summary, rows, prediction, details, pages, raw, runtime],
            concurrency_limit=web_config.event_concurrency,
        )

    demo.queue(default_concurrency_limit=web_config.event_concurrency)
    return demo


def launch_kwargs(
    web_config: WebConfig, input_config: InputConfig
) -> dict[str, Any]:
    """The arguments passed to ``Blocks.launch``.

    Separated from :func:`launch` so a test can check them against the installed
    Gradio signature. Passing a keyword a newer Gradio has dropped raises only
    when the server actually starts, which is on the GPU pod.

    ``max_file_size`` repeats the limit from ``configs/input.yaml`` so an
    oversized upload is refused by the server before it is ever buffered; the
    extraction service still enforces the same limit.
    """
    return {
        "server_name": web_config.host,
        "server_port": web_config.port,
        "share": web_config.share,
        "inbrowser": False,
        "max_file_size": input_config.max_file_bytes,
        "enable_monitoring": False,
        # No footer, which is how Gradio 6 hides the API docs page that the
        # removed `show_api=False` used to hide. Phase 1 exposes no API.
        "footer_links": [],
        # Left at None this reads GRADIO_MCP_SERVER from the environment, so a
        # stray variable could turn an unauthenticated UI into an MCP server.
        "mcp_server": False,
    }


def launch(
    *,
    bundle: ModelBundle,
    default_field_spec: FieldSpec,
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
        default_field_spec=default_field_spec,
        prompt=prompt,
        input_config=input_config,
        web_config=web_config,
    )
    demo.launch(**launch_kwargs(web_config, input_config))
