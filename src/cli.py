"""Command line entry points (SPEC.md 15).

Each command parses arguments, loads configs and combines the responsible
modules. No inference, parsing, scoring or UI logic lives here: ``infer`` hands
the work to :func:`src.extraction.extract_document` and prints what comes back.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from src import extraction
from src.baseline_runner import BaselineError, run_baseline
from src.config import ConfigError, FieldSpecError, load_all, replace_instruction
from src.evaluation import EvaluationError, evaluate_run, write_artifacts
from src.manifest import ManifestError
from src.model_loader import ModelLoadError, load_model
from src.run_artifacts import RunArtifactError

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Qwen3-VL document extraction PoC (Phase 1).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser(
        "infer", help="extract fields from a single local image"
    )
    _add_common_arguments(infer)
    infer.add_argument("--image", type=Path, required=True, help="image to extract")
    # Only infer takes this. A batch reads it from the schema file's
    # `instruction` key so the snapshot records it, and the web UI has its own
    # input box; accepting it there would drop it silently (SPEC.md 9).
    infer.add_argument(
        "--instruction",
        default=None,
        help=(
            "extra instruction for this run, or @path to read it from a file; "
            "requires a prompt template with an {{EXTRA_INSTRUCTION}} slot"
        ),
    )
    infer.set_defaults(handler=cmd_infer)

    baseline = subparsers.add_parser(
        "baseline", help="run the model over a manifest split and store artifacts"
    )
    # Not required here: a resumed run takes every config from its snapshots,
    # and run_baseline itself checks what a new run needs (SPEC.md 13).
    _add_common_arguments(baseline, required=False)
    baseline.add_argument("--dataset-config", type=Path, help="dataset config path")
    baseline.add_argument(
        "--evaluation-config", type=Path, help="evaluation config path"
    )
    baseline.add_argument("--manifest", type=Path, help="source manifest path")
    baseline.add_argument("--split", help="manifest split to run")
    baseline.add_argument(
        "--artifacts-root", type=Path, default=Path("artifacts"), help="run output root"
    )
    baseline.add_argument(
        "--lockfile",
        type=Path,
        default=None,
        help="environment lockfile to snapshot; auto-detected when omitted",
    )
    baseline.add_argument("--run-id", default=None, help="run id, required with --resume")
    baseline.add_argument(
        "--resume", action="store_true", help="continue an existing run"
    )
    baseline.add_argument(
        "--retry-failed",
        action="store_true",
        help="with --resume, re-run documents whose latest attempt failed",
    )
    baseline.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="directory holding the images when the dataset has moved",
    )
    baseline.set_defaults(handler=cmd_baseline)

    evaluate = subparsers.add_parser(
        "evaluate", help="score a finished run from its own snapshots"
    )
    evaluate.add_argument("--run-id", required=True, help="run id under --artifacts-root")
    evaluate.add_argument(
        "--artifacts-root", type=Path, default=Path("artifacts"), help="run output root"
    )
    evaluate.set_defaults(handler=cmd_evaluate)

    web = subparsers.add_parser(
        "web", help="serve the single-image extraction UI on the loopback interface"
    )
    _add_common_arguments(web)
    web.add_argument(
        "--web-config", type=Path, required=True, help="web UI config path"
    )
    web.set_defaults(handler=cmd_web)

    return parser


def _add_common_arguments(
    parser: argparse.ArgumentParser, *, required: bool = True
) -> None:
    """Arguments shared by every command that runs the model."""
    parser.add_argument("--config", type=Path, required=required, help="model config path")
    parser.add_argument("--schema", type=Path, required=required, help="schema path")
    parser.add_argument(
        "--prompt",
        type=Path,
        required=required,
        help="prompt template path; there is no default so the version is explicit",
    )
    parser.add_argument(
        "--input-config", type=Path, required=required, help="input validation config path"
    )


def _read_instruction(value: str | None) -> str:
    """An instruction given inline, or with @path read from a file."""
    if not value:
        return ""
    if value.startswith("@"):
        path = Path(value[1:])
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"{path}: instruction file cannot be read ({exc})")
    return value


def cmd_infer(args: argparse.Namespace) -> int:
    app = load_all(
        model_config_path=args.config,
        input_config_path=args.input_config,
        schema_path=args.schema,
        prompt_path=args.prompt,
    )
    _warn_about_unknown_keys(app.unknown_keys)

    field_spec = app.schema.to_field_spec()
    instruction = _read_instruction(args.instruction)
    if instruction.strip():
        field_spec = replace_instruction(field_spec, instruction)

    bundle = load_model(app.model)

    image_path: Path = args.image
    try:
        image_bytes = image_path.read_bytes()
    except OSError as exc:
        # The file never became bytes, so the service function cannot run. The
        # response still has to come from extraction, not from this caller.
        response = extraction.input_error_response(
            filename=image_path.name,
            code="unreadable_file",
            message=f"the file could not be read ({exc.strerror or exc})",
            bundle=bundle,
            prompt=app.prompt,
            field_spec=field_spec,
        )
        _print_response(response)
        return 1

    response = extraction.extract_document(
        image_bytes=image_bytes,
        filename=image_path.name,
        bundle=bundle,
        field_spec=field_spec,
        prompt=app.prompt,
        input_config=app.input,
    )
    _print_response(response)
    return 0 if response["status"] == extraction.STATUS_OK else 1


def cmd_baseline(args: argparse.Namespace) -> int:
    """Run or resume a batch. Individual document failures do not stop it."""
    summary = run_baseline(
        artifacts_root=args.artifacts_root,
        model_config_path=args.config,
        input_config_path=args.input_config,
        schema_path=args.schema,
        prompt_path=args.prompt,
        dataset_config_path=args.dataset_config,
        evaluation_config_path=args.evaluation_config,
        manifest_path=args.manifest,
        lockfile_path=args.lockfile,
        split=args.split,
        run_id=args.run_id,
        resume=args.resume,
        retry_failed=args.retry_failed,
        image_root=args.image_root,
    )
    print(
        json.dumps(
            {
                "run_id": summary.run_id,
                "run_path": str(summary.run_path),
                "document_count": summary.document_count,
                "processed_count": summary.processed_count,
                "skipped_count": summary.skipped_count,
                "completed_count": summary.completed_count,
                "failed_count": summary.failed_count,
                "retried_count": summary.retried_count,
            },
            indent=2,
        )
    )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Score a run. Reads the run directory only, never the current configs."""
    run_path = args.artifacts_root / args.run_id
    metrics = evaluate_run(run_path)
    written = write_artifacts(run_path, metrics)
    print(json.dumps({name: str(path) for name, path in written.items()}, indent=2))
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    """Load the model once, then serve the UI until interrupted."""
    app = load_all(
        model_config_path=args.config,
        input_config_path=args.input_config,
        schema_path=args.schema,
        prompt_path=args.prompt,
        web_config_path=args.web_config,
    )
    _warn_about_unknown_keys(app.unknown_keys)
    assert app.web is not None

    bundle = load_model(app.model)

    # Imported here so that Gradio is only required by the command that serves
    # the UI, and so no other code path can pull it in (SPEC.md 11).
    from src import web_app

    web_app.launch(
        bundle=bundle,
        default_field_spec=app.schema.to_field_spec(),
        prompt=app.prompt,
        input_config=app.input,
        web_config=app.web,
    )
    return 0


def _print_response(response: dict[str, Any]) -> None:
    print(json.dumps(response, indent=2, ensure_ascii=False))


def _warn_about_unknown_keys(unknown_keys: Sequence[str]) -> None:
    """Surface config keys Phase 1 does not read, without failing the run."""
    for entry in unknown_keys:
        print(f"warning: unused config key {entry}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except (
        ConfigError,
        FieldSpecError,
        ModelLoadError,
        ManifestError,
        BaselineError,
        RunArtifactError,
        EvaluationError,
        extraction.ExtractionError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
