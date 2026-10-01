"""CLI wiring tests (SPEC.md 19).

Only ``evaluate`` runs end to end here, because it is the one command that needs
no model. The others are checked for argument wiring, which is the part the CLI
actually owns.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from src import cli, extraction, manifest as manifest_module, run_artifacts

REPO_ROOT = Path(__file__).resolve().parents[1]

TRUTH = {
    "invoice_no": "TEST-2026-0001",
    "date": "2026-08-26",
    "supplier": "EXAMPLE-SUPPLIER-001",
    "currency": "KRW",
    "total_amount": 120000,
    "reference_note": None,
}

COMMON = [
    "--config", str(REPO_ROOT / "configs" / "model-8b.yaml"),
    "--schema", str(REPO_ROOT / "configs" / "schema.yaml"),
    "--prompt", str(REPO_ROOT / "prompts" / "extraction-v1.txt"),
    "--input-config", str(REPO_ROOT / "configs" / "input.yaml"),
]


# --- Argument wiring -------------------------------------------------------


def test_every_command_is_registered() -> None:
    parser = cli.build_parser()
    subparsers = [
        action for action in parser._actions if hasattr(action, "choices") and action.choices
    ]

    assert set(subparsers[0].choices) == {"infer", "baseline", "evaluate", "web"}


def test_infer_parses_its_arguments() -> None:
    args = cli.build_parser().parse_args(["infer", *COMMON, "--image", "a.png"])

    assert args.handler is cli.cmd_infer
    assert args.image == Path("a.png")


def test_web_parses_its_arguments() -> None:
    args = cli.build_parser().parse_args(
        ["web", *COMMON, "--web-config", "configs/web.yaml"]
    )

    assert args.handler is cli.cmd_web
    assert args.web_config == Path("configs/web.yaml")


def test_baseline_parses_resume_flags() -> None:
    args = cli.build_parser().parse_args(
        ["baseline", *COMMON, "--run-id", "run-1", "--resume", "--retry-failed"]
    )

    assert args.handler is cli.cmd_baseline
    assert args.resume is True
    assert args.retry_failed is True
    assert args.artifacts_root == Path("artifacts")


def test_resume_parses_without_config_arguments() -> None:
    """SPEC.md 21: `baseline --run-id <RUN_ID> --resume` is the whole command."""
    args = cli.build_parser().parse_args(["baseline", "--run-id", "run-1", "--resume"])

    assert args.resume is True
    assert args.config is None
    assert args.prompt is None


@pytest.mark.parametrize(
    "argv",
    [
        ["baseline", *COMMON, "--instruction", "x"],
        ["web", *COMMON, "--web-config", "configs/web.yaml", "--instruction", "x"],
    ],
)
def test_only_infer_accepts_an_instruction(argv: list[str]) -> None:
    """Elsewhere the flag would be parsed and then dropped silently (SPEC.md 9)."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(argv)


def test_the_prompt_has_no_default() -> None:
    """SPEC.md 9: the prompt version must always be explicit."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(
            [
                "infer",
                "--config", "configs/model-8b.yaml",
                "--schema", "configs/schema.yaml",
                "--input-config", "configs/input.yaml",
                "--image", "a.png",
            ]
        )


def test_a_command_is_required() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


# --- evaluate runs for real ------------------------------------------------


@pytest.fixture
def finished_run(tmp_path: Path) -> tuple[Path, str]:
    """A minimal complete run directory, ready to be scored."""
    run_id = "run-1"
    run_path = tmp_path / "artifacts" / run_id
    run_path.mkdir(parents=True)

    for source, name in [
        ("configs/model-8b.yaml", "model_config.yaml"),
        ("configs/input.yaml", "input.yaml"),
        ("configs/schema.yaml", "schema.yaml"),
        ("configs/dataset.yaml", "dataset.yaml"),
        ("configs/evaluation.yaml", "evaluation.yaml"),
        ("prompts/extraction-v1.txt", "prompt.txt"),
    ]:
        shutil.copy(REPO_ROOT / source, run_path / name)
    (run_path / "environment.lock.txt").write_text("pytest==9.1.1\n", encoding="utf-8")

    manifest_module.write_manifest(
        run_path / "manifest.jsonl",
        [
            manifest_module.ManifestRecord(
                document_id="SYN-000001",
                image_path="images/SYN-000001.png",
                document_type="synthetic_invoice",
                ground_truth=dict(TRUTH),
                split="test",
                dataset_version="synthetic-invoice-v1",
                template_id="invoice-v1",
                seed=1,
                generator_version="1",
                pii_scan_version="1",
                image_sha256=hashlib.sha256(b"1").hexdigest(),
                synthetic=True,
                pii_scan_passed=True,
                generation={"base_seed": 1},
            )
        ],
    )
    run_artifacts.append_jsonl(
        run_path / "predictions.jsonl",
        {
            "document_id": "SYN-000001",
            "request_id": "req-1",
            "attempt": 1,
            "status": extraction.STATUS_OK,
            "parsing_success": True,
            "schema_validation_success": True,
            "candidate_fields": dict(TRUTH),
            "validation": {
                "missing_fields": [], "unexpected_fields": [], "type_errors": [],
            },
            "prediction": {
                "document_id": "SYN-000001",
                "document_type": "synthetic_invoice",
                "fields": dict(TRUTH),
                "warnings": [],
            },
            "runtime": {"latency_ms": 2000, "peak_vram_mb": 17920},
            "error": None,
        },
    )
    metadata: dict[str, Any] = {
        "run_id": run_id,
        "processed_count": 1,
        "run_wall_time_ms": 60000,
    }
    metadata.update(run_artifacts.snapshot_hashes(run_path))
    run_artifacts.write_metadata(run_path, metadata)
    return tmp_path / "artifacts", run_id


def test_evaluate_scores_a_run_and_writes_artifacts(
    finished_run: tuple[Path, str], capsys: pytest.CaptureFixture[str]
) -> None:
    artifacts_root, run_id = finished_run

    exit_code = cli.main(
        ["evaluate", "--run-id", run_id, "--artifacts-root", str(artifacts_root)]
    )

    assert exit_code == 0
    written = json.loads(capsys.readouterr().out)
    assert set(written) == {"metrics", "field_metrics", "evaluation_errors", "summary"}
    metrics = json.loads(
        (artifacts_root / run_id / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["document_accuracy"]["value"] == 1.0


def test_evaluate_reports_a_missing_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = cli.main(
        ["evaluate", "--run-id", "absent", "--artifacts-root", str(tmp_path)]
    )

    assert exit_code == 2
    assert "error:" in capsys.readouterr().err


def test_a_bad_config_exits_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A config fault is a clear message and exit code 2, not a traceback."""
    broken = tmp_path / "model.yaml"
    broken.write_text("model: not-a-mapping\n", encoding="utf-8")

    exit_code = cli.main(
        [
            "infer",
            "--config", str(broken),
            "--schema", str(REPO_ROOT / "configs" / "schema.yaml"),
            "--prompt", str(REPO_ROOT / "prompts" / "extraction-v1.txt"),
            "--input-config", str(REPO_ROOT / "configs" / "input.yaml"),
            "--image", "a.png",
        ]
    )

    assert exit_code == 2
    assert "must be a mapping" in capsys.readouterr().err
