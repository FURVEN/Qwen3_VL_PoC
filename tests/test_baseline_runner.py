"""Batch runner and resume tests (SPEC.md 19).

No model is loaded: the runner is given substitutes for model loading and for
the extraction service, so the bookkeeping it actually owns - snapshots,
ledgers, attempts, resume and refusal to resume - is what gets exercised.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

import pytest
from PIL import Image

from src import baseline_runner, extraction, manifest as manifest_module, model_loader
from src import run_artifacts
from src.run_artifacts import RunArtifactError

REPO_ROOT = Path(__file__).resolve().parents[1]

GOOD_FIELDS = {
    "invoice_no": "TEST-2026-0001",
    "date": "2026-08-26",
    "supplier": "EXAMPLE-SUPPLIER-001",
    "currency": "KRW",
    "total_amount": 120000,
    "reference_note": None,
}


# --- Dataset fixtures ------------------------------------------------------


def _png(seed: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), (seed % 255, 200, 100)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Three synthetic documents with a manifest that matches them."""
    images = tmp_path / "images"
    images.mkdir()
    records = []
    for index in range(1, 4):
        document_id = f"SYN-{index:06d}"
        payload = _png(index)
        image_path = images / f"{document_id}.png"
        image_path.write_bytes(payload)
        records.append(
            manifest_module.ManifestRecord(
                document_id=document_id,
                image_path=str(image_path),
                document_type="synthetic_invoice",
                ground_truth=dict(GOOD_FIELDS),
                split="test" if index < 3 else "train",
                dataset_version="synthetic-invoice-v1",
                template_id="invoice-v1",
                seed=1000 + index,
                generator_version="1",
                pii_scan_version="1",
                image_sha256=hashlib.sha256(payload).hexdigest(),
                synthetic=True,
                pii_scan_passed=True,
                generation={"base_seed": 20260826},
            )
        )
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_module.write_manifest(manifest_path, records)
    return manifest_path


@pytest.fixture
def configs(tmp_path: Path) -> dict[str, Path]:
    """Copies of the committed configs, so a test can edit one safely."""
    target = tmp_path / "configs"
    shutil.copytree(REPO_ROOT / "configs", target)
    shutil.copy(REPO_ROOT / "prompts" / "extraction-v1.txt", tmp_path / "prompt.txt")
    lockfile = tmp_path / "requirements-local.lock.txt"
    lockfile.write_text("pytest==9.1.1\n", encoding="utf-8", newline="\n")
    return {
        "model": target / "model-8b.yaml",
        "input": target / "input.yaml",
        "schema": target / "schema.yaml",
        "dataset": target / "dataset.yaml",
        "evaluation": target / "evaluation.yaml",
        "prompt": tmp_path / "prompt.txt",
        "lockfile": lockfile,
    }


def _bundle(**overrides: Any) -> model_loader.ModelBundle:
    defaults: dict[str, Any] = {
        "model": None,
        "processor": None,
        "model_id": "Qwen/Qwen3-VL-8B-Instruct",
        "requested_revision": "main",
        "resolved_revision": "a" * 40,
        "model_class": "Qwen3VLForConditionalGeneration",
        "processor_class": "Qwen3VLProcessor",
        "dtype": "bfloat16",
        "device": "cuda",
        "device_map": {"": "cuda:0"},
        "cpu_or_disk_offload": False,
        "attn_implementation": "sdpa",
        "effective_generation_config": {"max_new_tokens": 1024, "do_sample": False},
        "chat_template_sha256": "none",
        "load_ms": 1234,
    }
    defaults.update(overrides)
    return model_loader.ModelBundle(**defaults)


def _loader(record_calls: list | None = None) -> Callable[..., model_loader.ModelBundle]:
    def _load(config: Any, *, resolved_revision: str | None = None):
        if record_calls is not None:
            record_calls.append(resolved_revision)
        return _bundle()

    return _load


def _extractor(
    outcome_by_id: dict[str, str] | None = None
) -> Callable[..., dict[str, Any]]:
    """Return an ok response, or a failure for the document ids listed."""

    def _extract(**kwargs: Any) -> dict[str, Any]:
        document_id = kwargs["document_id"]
        outcome = (outcome_by_id or {}).get(document_id, "ok")
        request_id = kwargs.get("request_id") or extraction.new_request_id()
        validation = {
            "missing_fields": [],
            "unexpected_fields": [],
            "type_errors": [],
        }
        base: dict[str, Any] = {
            "contract_version": "1",
            "request_id": request_id,
            "source": {
                "filename": kwargs["filename"],
                "document_id": document_id,
                "page_count": 1,
            },
            "status": extraction.STATUS_OK,
            "error": None,
            "parsing_success": True,
            "schema_validation_success": True,
            "candidate_fields": dict(GOOD_FIELDS),
            "validation": dict(validation),
            "prediction": {
                "document_id": document_id,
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
                    "validation": dict(validation),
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
            "model": {"model_id": "Qwen/Qwen3-VL-8B-Instruct"},
            "runtime": {
                "latency_ms": 2310,
                "inference_latency_ms": 2180,
                "peak_vram_mb": 17920,
                "peak_vram_reserved_mb": 18432,
            },
        }
        if outcome == "ok":
            return base
        base.update(
            status=extraction.STATUS_INFERENCE_ERROR,
            error={"code": "inference_failed", "message": "CUDA out of memory"},
            parsing_success=None,
            schema_validation_success=None,
            candidate_fields=None,
            validation=None,
            prediction=None,
            raw_response=None,
            field_sources=None,
            pages=[
                {
                    "page": 1,
                    "status": extraction.STATUS_INFERENCE_ERROR,
                    "error": {"code": "inference_failed", "message": "CUDA out of memory"},
                    "parsing_success": None,
                    "schema_validation_success": None,
                    "candidate_fields": None,
                    "validation": None,
                    "warnings": [],
                    "raw_response": None,
                    "runtime": None,
                }
            ],
        )
        return base

    return _extract


def _run(tmp_path, dataset, configs, **overrides: Any):
    kwargs: dict[str, Any] = {
        "artifacts_root": tmp_path / "artifacts",
        "model_config_path": configs["model"],
        "input_config_path": configs["input"],
        "schema_path": configs["schema"],
        "prompt_path": configs["prompt"],
        "dataset_config_path": configs["dataset"],
        "evaluation_config_path": configs["evaluation"],
        "manifest_path": dataset,
        "lockfile_path": configs["lockfile"],
        "split": "test",
        "repository_root": REPO_ROOT,
        "load_model_fn": _loader(),
        "extract_fn": _extractor(),
    }
    kwargs.update(overrides)
    return baseline_runner.run_baseline(**kwargs)


# --- A complete run --------------------------------------------------------


def test_a_run_produces_every_artifact(tmp_path, dataset, configs) -> None:
    summary = _run(tmp_path, dataset, configs)

    for name in run_artifacts.SNAPSHOT_FILES:
        assert (summary.run_path / name).is_file(), name
    assert (summary.run_path / "run_metadata.json").is_file()
    assert (summary.run_path / "predictions.jsonl").is_file()
    assert (summary.run_path / "raw_responses.jsonl").is_file()


def test_only_the_selected_split_is_run(tmp_path, dataset, configs) -> None:
    """The third document is in train and must not appear anywhere."""
    summary = _run(tmp_path, dataset, configs)

    assert summary.document_count == 2
    snapshot = manifest_module.read_manifest(summary.run_path / "manifest.jsonl")
    assert [record.document_id for record in snapshot] == ["SYN-000001", "SYN-000002"]


def test_predictions_hold_one_record_per_document(tmp_path, dataset, configs) -> None:
    summary = _run(tmp_path, dataset, configs)

    records = run_artifacts.read_jsonl(summary.run_path / "predictions.jsonl")
    assert [record["document_id"] for record in records] == ["SYN-000001", "SYN-000002"]
    assert all(record["attempt"] == 1 for record in records)
    assert all(record["status"] == "ok" for record in records)


def test_raw_responses_are_kept_separately(tmp_path, dataset, configs) -> None:
    summary = _run(tmp_path, dataset, configs)

    raw = run_artifacts.read_jsonl(summary.run_path / "raw_responses.jsonl")
    assert len(raw) == 2
    assert set(raw[0]) == {
        "document_id", "request_id", "attempt", "page", "raw_response",
    }
    predictions = run_artifacts.read_jsonl(summary.run_path / "predictions.jsonl")
    assert "raw_response" not in predictions[0]


def test_every_page_of_a_document_is_recorded(tmp_path, dataset, configs) -> None:
    """A multi-page document must not lose pages 2..N from the ledger."""

    def two_pages(**kwargs: Any) -> dict[str, Any]:
        response = _extractor()(**kwargs)
        second = dict(response["pages"][0])
        second["page"] = 2
        second["raw_response"] = '{"page": 2}'
        response["pages"] = [response["pages"][0], second]
        response["raw_response"] = None
        response["source"]["page_count"] = 2
        return response

    summary = _run(tmp_path, dataset, configs, extract_fn=two_pages)

    raw = run_artifacts.read_jsonl(summary.run_path / "raw_responses.jsonl")
    assert len(raw) == 4
    assert sorted({entry["page"] for entry in raw}) == [1, 2]


def test_metadata_records_the_run(tmp_path, dataset, configs) -> None:
    summary = _run(tmp_path, dataset, configs)
    metadata = run_artifacts.read_metadata(summary.run_path)

    assert metadata["model_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert metadata["resolved_revision"] == "a" * 40
    assert metadata["prompt_version"] == "prompt"
    assert metadata["schema_version"] == "synthetic-invoice-v1"
    assert metadata["split"] == "test"
    assert metadata["document_count"] == 2
    assert metadata["completed_count"] == 2
    assert metadata["failed_count"] == 0
    assert metadata["cpu_or_disk_offload"] is False
    assert metadata["model_load_ms"] == 1234
    assert metadata["completed_at"] is not None
    for key in run_artifacts.SNAPSHOT_FILES.values():
        assert metadata[key], key


def test_the_snapshot_hashes_match_the_files(tmp_path, dataset, configs) -> None:
    summary = _run(tmp_path, dataset, configs)
    metadata = run_artifacts.read_metadata(summary.run_path)

    run_artifacts.verify_snapshots(summary.run_path, metadata)


# --- Failures do not stop the batch ----------------------------------------


def test_one_failure_does_not_stop_the_others(tmp_path, dataset, configs) -> None:
    summary = _run(
        tmp_path, dataset, configs,
        extract_fn=_extractor({"SYN-000001": "fail"}),
    )

    assert summary.processed_count == 2
    assert summary.completed_count == 1
    assert summary.failed_count == 1
    errors = run_artifacts.read_jsonl(summary.run_path / "errors.jsonl")
    assert [entry["document_id"] for entry in errors] == ["SYN-000001"]
    assert errors[0]["error_code"] == "inference_failed"


def test_a_failed_document_writes_no_raw_response(tmp_path, dataset, configs) -> None:
    summary = _run(
        tmp_path, dataset, configs, extract_fn=_extractor({"SYN-000001": "fail"})
    )

    raw = run_artifacts.read_jsonl(summary.run_path / "raw_responses.jsonl")
    assert [entry["document_id"] for entry in raw] == ["SYN-000002"]


def test_an_unexpected_exception_does_not_end_the_batch(
    tmp_path, dataset, configs
) -> None:
    """SPEC.md 15: one document must not cost the rest of a long run."""

    def explode(**kwargs: Any) -> dict[str, Any]:
        if kwargs["document_id"] == "SYN-000001":
            raise RuntimeError("something nobody predicted")
        return _extractor()(**kwargs)

    summary = _run(tmp_path, dataset, configs, extract_fn=explode)

    assert summary.processed_count == 2
    assert summary.completed_count == 1
    predictions = run_artifacts.read_jsonl(summary.run_path / "predictions.jsonl")
    assert predictions[0]["status"] == extraction.STATUS_INFERENCE_ERROR
    assert predictions[0]["error"]["code"] == "unexpected_error"
    assert "RuntimeError" in predictions[0]["error"]["message"]


def test_a_broken_prompt_still_ends_the_batch(tmp_path, dataset, configs) -> None:
    """A configuration fault is wrong for every document, so it must stop."""

    def broken(**kwargs: Any) -> dict[str, Any]:
        raise extraction.ExtractionError("the prompt has no placeholder")

    with pytest.raises(extraction.ExtractionError):
        _run(tmp_path, dataset, configs, extract_fn=broken)


def test_a_missing_image_becomes_an_input_error(tmp_path, dataset, configs) -> None:
    records = manifest_module.read_manifest(dataset)
    Path(records[0].image_path).unlink()

    summary = _run(tmp_path, dataset, configs)

    predictions = run_artifacts.read_jsonl(summary.run_path / "predictions.jsonl")
    assert predictions[0]["status"] == extraction.STATUS_INPUT_ERROR
    assert predictions[0]["error"]["code"] == "unreadable_file"
    assert summary.completed_count == 1


def test_an_image_that_does_not_match_its_hash_is_refused(
    tmp_path, dataset, configs
) -> None:
    """Scoring a different file against these answers would be meaningless."""
    records = manifest_module.read_manifest(dataset)
    Path(records[0].image_path).write_bytes(_png(99))

    summary = _run(tmp_path, dataset, configs)

    predictions = run_artifacts.read_jsonl(summary.run_path / "predictions.jsonl")
    assert predictions[0]["error"]["code"] == "image_hash_mismatch"


# --- Resume ----------------------------------------------------------------


def _resume(tmp_path, run_id: str, **overrides: Any):
    kwargs: dict[str, Any] = {
        "artifacts_root": tmp_path / "artifacts",
        "run_id": run_id,
        "resume": True,
        "load_model_fn": _loader(),
        "extract_fn": _extractor(),
    }
    kwargs.update(overrides)
    return baseline_runner.run_baseline(**kwargs)


def test_resume_skips_finished_documents(tmp_path, dataset, configs) -> None:
    first = _run(tmp_path, dataset, configs)

    second = _resume(tmp_path, first.run_id)

    assert second.processed_count == 0
    assert second.skipped_count == 2
    assert second.completed_count == 2


def test_resume_continues_an_interrupted_run(tmp_path, dataset, configs) -> None:
    first = _run(tmp_path, dataset, configs)
    predictions = first.run_path / "predictions.jsonl"
    lines = predictions.read_text(encoding="utf-8").splitlines()
    predictions.write_text(lines[0] + "\n", encoding="utf-8", newline="\n")

    second = _resume(tmp_path, first.run_id)

    assert second.processed_count == 1
    assert second.completed_count == 2


def test_resume_reuses_the_recorded_revision(tmp_path, dataset, configs) -> None:
    """A mutable revision must not be re-resolved mid-run (SPEC.md 7)."""
    first = _run(tmp_path, dataset, configs)
    seen: list[str | None] = []

    _resume(tmp_path, first.run_id, load_model_fn=_loader(seen))

    assert seen == ["a" * 40]


def test_resume_refuses_an_edited_snapshot(tmp_path, dataset, configs) -> None:
    first = _run(tmp_path, dataset, configs)
    (first.run_path / "schema.yaml").write_text("version: tampered\n", encoding="utf-8")

    with pytest.raises(RunArtifactError, match="no longer match"):
        _resume(tmp_path, first.run_id)


def test_resume_refuses_a_truncated_ledger(tmp_path, dataset, configs) -> None:
    first = _run(tmp_path, dataset, configs)
    predictions = first.run_path / "predictions.jsonl"
    predictions.write_text(
        predictions.read_text(encoding="utf-8")[:-20], encoding="utf-8"
    )

    with pytest.raises(RunArtifactError, match="incomplete or invalid"):
        _resume(tmp_path, first.run_id)


def test_resume_needs_a_run_id(tmp_path) -> None:
    with pytest.raises(baseline_runner.BaselineError, match="requires --run-id"):
        baseline_runner.run_baseline(artifacts_root=tmp_path, resume=True)


def test_resume_refuses_config_arguments(tmp_path) -> None:
    """SPEC.md 13: resume reads its inputs from snapshots, never the CLI."""
    with pytest.raises(baseline_runner.BaselineError, match=r"remove \['--config', '--split'\]"):
        baseline_runner.run_baseline(
            artifacts_root=tmp_path,
            run_id="run-1",
            resume=True,
            model_config_path=Path("configs/model-8b.yaml"),
            split="test",
        )


def test_resume_needs_an_existing_run(tmp_path) -> None:
    with pytest.raises(baseline_runner.BaselineError, match="run directory not found"):
        baseline_runner.run_baseline(
            artifacts_root=tmp_path, run_id="absent", resume=True
        )


# --- Retrying failures -----------------------------------------------------


def test_retry_failed_reruns_only_the_failures(tmp_path, dataset, configs) -> None:
    first = _run(
        tmp_path, dataset, configs, extract_fn=_extractor({"SYN-000001": "fail"})
    )

    second = _resume(tmp_path, first.run_id, retry_failed=True)

    assert second.processed_count == 1
    assert second.retried_count == 1
    assert second.completed_count == 2


def test_retry_preserves_the_earlier_attempt(tmp_path, dataset, configs) -> None:
    """History is kept so a flaky failure stays visible (SPEC.md 13)."""
    first = _run(
        tmp_path, dataset, configs, extract_fn=_extractor({"SYN-000001": "fail"})
    )

    _resume(tmp_path, first.run_id, retry_failed=True)

    records = run_artifacts.read_jsonl(first.run_path / "predictions.jsonl")
    attempts = [
        (record["document_id"], record["attempt"], record["status"])
        for record in records
    ]
    assert ("SYN-000001", 1, "inference_error") in attempts
    assert ("SYN-000001", 2, "ok") in attempts


def test_retry_failed_needs_resume(tmp_path, dataset, configs) -> None:
    with pytest.raises(baseline_runner.BaselineError, match="only applies to a resumed"):
        _run(tmp_path, dataset, configs, retry_failed=True)


# --- Moved dataset ---------------------------------------------------------


def test_a_moved_dataset_can_be_pointed_at(tmp_path, dataset, configs) -> None:
    first = _run(tmp_path, dataset, configs)
    moved = tmp_path / "moved"
    shutil.copytree(tmp_path / "images", moved)
    shutil.rmtree(tmp_path / "images")

    second = _resume(tmp_path, first.run_id, retry_failed=True, image_root=moved)

    assert second.completed_count == 2


def test_a_moved_dataset_with_different_images_is_refused(
    tmp_path, dataset, configs
) -> None:
    first = _run(
        tmp_path, dataset, configs, extract_fn=_extractor({"SYN-000001": "fail"})
    )
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    (wrong / "SYN-000001.png").write_bytes(_png(200))

    second = _resume(tmp_path, first.run_id, retry_failed=True, image_root=wrong)

    latest = run_artifacts.latest_attempts(
        run_artifacts.read_jsonl(first.run_path / "predictions.jsonl")
    )
    assert latest["SYN-000001"]["error"]["code"] == "image_hash_mismatch"
    assert second.completed_count == 1


# --- Argument checking -----------------------------------------------------


def test_a_new_run_needs_every_input(tmp_path, dataset, configs) -> None:
    with pytest.raises(baseline_runner.BaselineError, match="a new baseline needs"):
        baseline_runner.run_baseline(
            artifacts_root=tmp_path / "artifacts",
            model_config_path=configs["model"],
            load_model_fn=_loader(),
            extract_fn=_extractor(),
        )


def test_a_missing_lockfile_is_reported(tmp_path, dataset, configs) -> None:
    with pytest.raises(baseline_runner.BaselineError, match="lockfile not found"):
        _run(tmp_path, dataset, configs, lockfile_path=tmp_path / "absent.txt")


# --- Lockfile selection (CLAUDE.md: the two lockfiles must not be mixed) ----


def test_each_platform_expects_its_own_lockfile() -> None:
    assert baseline_runner.expected_lockfile_name("win32") == "requirements-local.lock.txt"
    assert baseline_runner.expected_lockfile_name("linux") == "requirements-runpod.lock.txt"
    assert baseline_runner.expected_lockfile_name("darwin") == "requirements-runpod.lock.txt"


def test_the_other_platforms_lockfile_is_never_substituted(
    tmp_path: Path, dataset: Path, configs: dict
) -> None:
    """On the pod, snapshotting the Windows lockfile would record a lie."""
    root = tmp_path / "repo"
    root.mkdir()
    wrong = (
        "requirements-runpod.lock.txt"
        if sys.platform.startswith("win")
        else "requirements-local.lock.txt"
    )
    (root / wrong).write_text("torch==2.4.0\n", encoding="utf-8")

    with pytest.raises(baseline_runner.BaselineError) as excinfo:
        _run(
            tmp_path, dataset, configs,
            lockfile_path=None, repository_root=root,
        )

    message = str(excinfo.value)
    assert baseline_runner.expected_lockfile_name() in message
    assert "different platform" in message


def test_this_platforms_lockfile_is_found_automatically(
    tmp_path: Path, dataset: Path, configs: dict
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / baseline_runner.expected_lockfile_name()).write_text(
        "pytest==9.1.1\n", encoding="utf-8"
    )

    summary = _run(
        tmp_path, dataset, configs, lockfile_path=None, repository_root=root
    )

    assert (summary.run_path / "environment.lock.txt").read_text(
        encoding="utf-8"
    ) == "pytest==9.1.1\n"
