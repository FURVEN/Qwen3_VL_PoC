"""Sequential batch inference over a manifest split (SPEC.md 15).

The runner loads the model once, walks the selected split in order, and calls
:func:`src.extraction.extract_document` for each document. It owns no
extraction logic: everything it knows how to do is bookkeeping - snapshots,
ledgers, attempts and resume.

One document failing never stops the batch. Every outcome, including a failure,
is written to ``predictions.jsonl`` before the next document starts, so an
interrupted run resumes exactly where it stopped.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src import extraction, manifest as manifest_module, run_artifacts
from src.config import AppConfig, load_all
from src.model_loader import ModelBundle, load_model

__all__ = [
    "BaselineError",
    "BaselineSummary",
    "expected_lockfile_name",
    "run_baseline",
]


class BaselineError(Exception):
    """The batch cannot start or cannot be resumed as asked."""


@dataclass(frozen=True)
class BaselineSummary:
    run_id: str
    run_path: Path
    document_count: int
    processed_count: int
    skipped_count: int
    completed_count: int
    failed_count: int
    retried_count: int


def run_baseline(
    *,
    artifacts_root: Path,
    model_config_path: Path | None = None,
    input_config_path: Path | None = None,
    schema_path: Path | None = None,
    prompt_path: Path | None = None,
    dataset_config_path: Path | None = None,
    evaluation_config_path: Path | None = None,
    manifest_path: Path | None = None,
    lockfile_path: Path | None = None,
    split: str | None = None,
    run_id: str | None = None,
    resume: bool = False,
    retry_failed: bool = False,
    image_root: Path | None = None,
    repository_root: Path | None = None,
    load_model_fn: Callable[..., ModelBundle] | None = None,
    extract_fn: Callable[..., dict[str, Any]] | None = None,
) -> BaselineSummary:
    """Run, or resume, one baseline over a manifest split.

    A new run takes its inputs from the repository. A resumed run takes them
    from the run directory snapshots and ignores the repository entirely, so a
    config edited since the run started cannot leak in.

    ``load_model_fn`` and ``extract_fn`` are seams for tests.
    """
    if resume:
        if run_id is None:
            raise BaselineError("--resume requires --run-id")
        # A resumed run reads all of these from its snapshots (SPEC.md 13).
        # Refusing them beats ignoring them, which would let a caller believe
        # an edited config had been applied.
        ignored = {
            "--config": model_config_path,
            "--input-config": input_config_path,
            "--schema": schema_path,
            "--prompt": prompt_path,
            "--dataset-config": dataset_config_path,
            "--evaluation-config": evaluation_config_path,
            "--manifest": manifest_path,
            "--lockfile": lockfile_path,
            "--split": split,
        }
        given = sorted(name for name, value in ignored.items() if value is not None)
        if given:
            raise BaselineError(
                f"--resume reads every input from the run snapshots; remove {given}"
            )
        return _resume(
            artifacts_root=artifacts_root,
            run_id=run_id,
            retry_failed=retry_failed,
            image_root=image_root,
            load_model_fn=load_model_fn or load_model,
            extract_fn=extract_fn or extraction.extract_document,
        )

    if retry_failed:
        raise BaselineError("--retry-failed only applies to a resumed run")
    required = {
        "--config": model_config_path,
        "--input-config": input_config_path,
        "--schema": schema_path,
        "--prompt": prompt_path,
        "--dataset-config": dataset_config_path,
        "--evaluation-config": evaluation_config_path,
        "--manifest": manifest_path,
        "--split": split,
    }
    absent = sorted(name for name, value in required.items() if value is None)
    if absent:
        raise BaselineError(f"a new baseline needs {absent}")

    return _start(
        artifacts_root=artifacts_root,
        model_config_path=model_config_path,  # type: ignore[arg-type]
        input_config_path=input_config_path,  # type: ignore[arg-type]
        schema_path=schema_path,  # type: ignore[arg-type]
        prompt_path=prompt_path,  # type: ignore[arg-type]
        dataset_config_path=dataset_config_path,  # type: ignore[arg-type]
        evaluation_config_path=evaluation_config_path,  # type: ignore[arg-type]
        manifest_path=manifest_path,  # type: ignore[arg-type]
        lockfile_path=lockfile_path,
        split=split,  # type: ignore[arg-type]
        run_id=run_id or run_artifacts.new_run_id(),
        image_root=image_root,
        repository_root=repository_root or Path.cwd(),
        load_model_fn=load_model_fn or load_model,
        extract_fn=extract_fn or extraction.extract_document,
    )


# --- New run ---------------------------------------------------------------


def _start(
    *,
    artifacts_root: Path,
    model_config_path: Path,
    input_config_path: Path,
    schema_path: Path,
    prompt_path: Path,
    dataset_config_path: Path,
    evaluation_config_path: Path,
    manifest_path: Path,
    lockfile_path: Path | None,
    split: str,
    run_id: str,
    image_root: Path | None,
    repository_root: Path,
    load_model_fn: Callable[..., ModelBundle],
    extract_fn: Callable[..., dict[str, Any]],
) -> BaselineSummary:
    app = load_all(
        model_config_path=model_config_path,
        input_config_path=input_config_path,
        schema_path=schema_path,
        prompt_path=prompt_path,
        dataset_config_path=dataset_config_path,
        evaluation_config_path=evaluation_config_path,
    )

    records = manifest_module.read_manifest(manifest_path, split=split)
    manifest_module.validate_against_schema(records, app.schema)

    lockfile = _resolve_lockfile(lockfile_path, repository_root)
    run_path = _create_run_directory(
        artifacts_root=artifacts_root,
        run_id=run_id,
        records=records,
        model_config_path=model_config_path,
        input_config_path=input_config_path,
        schema_path=schema_path,
        prompt_path=prompt_path,
        dataset_config_path=dataset_config_path,
        evaluation_config_path=evaluation_config_path,
        lockfile_path=lockfile,
    )

    bundle = load_model_fn(app.model)
    metadata = _initial_metadata(
        run_id=run_id,
        run_path=run_path,
        app=app,
        bundle=bundle,
        records=records,
        split=split,
        manifest_path=manifest_path,
        lockfile_path=lockfile,
        repository_root=repository_root,
    )
    run_artifacts.write_metadata(run_path, metadata)

    return _process(
        run_path=run_path,
        run_id=run_id,
        metadata=metadata,
        app=app,
        bundle=bundle,
        records=records,
        pending={record.document_id: 1 for record in records},
        image_root=image_root,
        extract_fn=extract_fn,
    )


def _create_run_directory(
    *,
    artifacts_root: Path,
    run_id: str,
    records: Sequence[manifest_module.ManifestRecord],
    model_config_path: Path,
    input_config_path: Path,
    schema_path: Path,
    prompt_path: Path,
    dataset_config_path: Path,
    evaluation_config_path: Path,
    lockfile_path: Path,
) -> Path:
    """Snapshot the configs and the selected split's manifest records."""
    with tempfile.TemporaryDirectory() as staging:
        selected = Path(staging) / "manifest.jsonl"
        manifest_module.write_manifest(selected, records)
        return run_artifacts.create_run(
            artifacts_root,
            run_id,
            {
                "manifest.jsonl": selected,
                "model_config.yaml": model_config_path,
                "input.yaml": input_config_path,
                "schema.yaml": schema_path,
                "prompt.txt": prompt_path,
                "dataset.yaml": dataset_config_path,
                "evaluation.yaml": evaluation_config_path,
                "environment.lock.txt": lockfile_path,
            },
        )


def expected_lockfile_name(platform_name: str | None = None) -> str:
    """The lockfile that describes the given platform.

    Windows and the CUDA pod need different pinned builds, and a run that
    snapshots the wrong one records an environment it never used. CLAUDE.md
    forbids mixing them, so this picks one rather than falling back.
    """
    name = sys.platform if platform_name is None else platform_name
    return (
        "requirements-local.lock.txt"
        if name.startswith("win")
        else "requirements-runpod.lock.txt"
    )


def _resolve_lockfile(explicit: Path | None, repository_root: Path) -> Path:
    """Pick this platform's lockfile, unless one was named explicitly."""
    if explicit is not None:
        if not explicit.is_file():
            raise BaselineError(f"{explicit}: lockfile not found")
        return explicit

    expected = expected_lockfile_name()
    path = repository_root / expected
    if path.is_file():
        return path

    other = (
        "requirements-runpod.lock.txt"
        if expected == "requirements-local.lock.txt"
        else "requirements-local.lock.txt"
    )
    hint = ""
    if (repository_root / other).is_file():
        hint = (
            f" {other} exists but describes a different platform and must not be "
            "snapshotted for this run."
        )
    raise BaselineError(
        f"{path} not found; create it from a successful install on this machine "
        f"(pip freeze --exclude-editable > {expected}) or pass --lockfile.{hint}"
    )


def _initial_metadata(
    *,
    run_id: str,
    run_path: Path,
    app: AppConfig,
    bundle: ModelBundle,
    records: Sequence[manifest_module.ManifestRecord],
    split: str,
    manifest_path: Path,
    lockfile_path: Path,
    repository_root: Path,
) -> dict[str, Any]:
    git = run_artifacts.git_state(repository_root)
    hashes = run_artifacts.snapshot_hashes(run_path)
    dataset_version = records[0].dataset_version if records else None

    metadata: dict[str, Any] = {
        "run_id": run_id,
        "started_at": run_artifacts.utc_now(),
        "completed_at": None,
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "model_id": bundle.model_id,
        "requested_revision": bundle.requested_revision,
        "resolved_revision": bundle.resolved_revision,
        "processor_class": bundle.processor_class,
        "model_class": bundle.model_class,
        "dtype": bundle.dtype,
        "prompt_version": app.prompt.version,
        "schema_version": app.schema.version,
        "dataset_version": dataset_version,
        "source_manifest_path": str(manifest_path),
        "run_manifest_path": str(run_path / "manifest.jsonl"),
        "source_lockfile_path": str(lockfile_path),
        "split": split,
        "effective_generation_config": dict(bundle.effective_generation_config),
        "image_config": {
            "min_pixels": app.model.image.min_pixels,
            "max_pixels": app.model.image.max_pixels,
        },
        "input_limits": {
            "allowed_extensions": list(app.input.allowed_extensions),
            "max_file_mb": app.input.max_file_mb,
            "max_width": app.input.max_width,
            "max_height": app.input.max_height,
            "max_decode_pixels": app.input.max_decode_pixels,
        },
        "attn_implementation": bundle.attn_implementation,
        "actual_device_map": dict(bundle.device_map),
        "cpu_or_disk_offload": bundle.cpu_or_disk_offload,
        "chat_template_hash": bundle.chat_template_sha256,
        "document_count": len(records),
        "completed_count": 0,
        "failed_count": 0,
        "retried_count": 0,
        "model_load_ms": bundle.load_ms,
        "run_wall_time_ms": None,
    }
    metadata.update(hashes)
    metadata.update(run_artifacts.collect_environment())
    return metadata


# --- Resume ----------------------------------------------------------------


def _resume(
    *,
    artifacts_root: Path,
    run_id: str,
    retry_failed: bool,
    image_root: Path | None,
    load_model_fn: Callable[..., ModelBundle],
    extract_fn: Callable[..., dict[str, Any]],
) -> BaselineSummary:
    run_path = artifacts_root / run_id
    if not run_path.is_dir():
        raise BaselineError(f"{run_path}: run directory not found")

    metadata = run_artifacts.read_metadata(run_path)
    run_artifacts.verify_snapshots(run_path, metadata)

    # Configs come from the snapshot, never from the repository.
    app = load_all(
        model_config_path=run_path / "model_config.yaml",
        input_config_path=run_path / "input.yaml",
        schema_path=run_path / "schema.yaml",
        prompt_path=run_path / "prompt.txt",
        dataset_config_path=None,
        evaluation_config_path=None,
    )
    records = manifest_module.read_manifest(run_path / "manifest.jsonl")
    manifest_module.validate_against_schema(records, app.schema)

    done = run_artifacts.latest_attempts(
        run_artifacts.read_jsonl(run_path / run_artifacts.PREDICTIONS_FILENAME)
    )
    pending: dict[str, int] = {}
    for record in records:
        previous = done.get(record.document_id)
        if previous is None:
            pending[record.document_id] = 1
        elif retry_failed and previous.get("status") != extraction.STATUS_OK:
            pending[record.document_id] = int(previous.get("attempt", 1)) + 1

    # A mutable revision is never re-resolved; the recorded SHA is reused so a
    # resumed run cannot silently switch weights (SPEC.md 7).
    bundle = load_model_fn(
        app.model, resolved_revision=metadata.get("resolved_revision")
    )

    return _process(
        run_path=run_path,
        run_id=run_id,
        metadata=metadata,
        app=app,
        bundle=bundle,
        records=records,
        pending=pending,
        image_root=image_root,
        extract_fn=extract_fn,
        resumed=True,
    )


# --- Shared processing loop -------------------------------------------------


def _process(
    *,
    run_path: Path,
    run_id: str,
    metadata: dict[str, Any],
    app: AppConfig,
    bundle: ModelBundle,
    records: Sequence[manifest_module.ManifestRecord],
    pending: Mapping[str, int],
    image_root: Path | None,
    extract_fn: Callable[..., dict[str, Any]],
    resumed: bool = False,
) -> BaselineSummary:
    predictions_path = run_path / run_artifacts.PREDICTIONS_FILENAME
    raw_path = run_path / run_artifacts.RAW_RESPONSES_FILENAME
    errors_path = run_path / run_artifacts.ERRORS_FILENAME

    started = run_artifacts.utc_now()
    processed = retried = 0
    clock = time.perf_counter()

    for record in records:
        attempt = pending.get(record.document_id)
        if attempt is None:
            continue
        if attempt > 1:
            retried += 1

        response = _extract_one(
            record=record,
            app=app,
            bundle=bundle,
            image_root=image_root,
            extract_fn=extract_fn,
        )
        _write_ledgers(
            predictions_path=predictions_path,
            raw_path=raw_path,
            errors_path=errors_path,
            record=record,
            attempt=attempt,
            response=response,
        )
        processed += 1

    latest = run_artifacts.latest_attempts(run_artifacts.read_jsonl(predictions_path))
    completed = sum(
        1 for entry in latest.values() if entry.get("status") == extraction.STATUS_OK
    )
    failed = len(latest) - completed

    metadata["completed_at"] = run_artifacts.utc_now()
    # Documents actually inferred in this invocation. Resume skips do not count,
    # so throughput stays honest (SPEC.md 12).
    metadata["processed_count"] = processed
    metadata["completed_count"] = completed
    metadata["failed_count"] = failed
    metadata["retried_count"] = int(metadata.get("retried_count", 0)) + retried
    metadata["run_wall_time_ms"] = int((time.perf_counter() - clock) * 1000)
    if resumed:
        metadata.setdefault("resumed_at", []).append(started)
    run_artifacts.write_metadata(run_path, metadata)

    return BaselineSummary(
        run_id=run_id,
        run_path=run_path,
        document_count=len(records),
        processed_count=processed,
        skipped_count=len(records) - processed,
        completed_count=completed,
        failed_count=failed,
        retried_count=retried,
    )


def _extract_one(
    *,
    record: manifest_module.ManifestRecord,
    app: AppConfig,
    bundle: ModelBundle,
    image_root: Path | None,
    extract_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Read one image and extract from it, turning any input fault into data."""
    image_path = _resolve_image_path(record.image_path, image_root)
    filename = image_path.name

    def rejected(code: str, message: str) -> dict[str, Any]:
        return extraction.input_error_response(
            filename=filename,
            code=code,
            message=message,
            bundle=bundle,
            prompt=app.prompt,
            field_spec=app.schema.to_field_spec(),
            document_id=record.document_id,
        )

    try:
        image_bytes = image_path.read_bytes()
    except OSError as exc:
        return rejected("unreadable_file", f"the image could not be read ({exc.strerror or exc})")

    digest = hashlib.sha256(image_bytes).hexdigest()
    if digest != record.image_sha256:
        # The manifest is the ground truth for this image. A different file
        # would be scored against the wrong answers (SPEC.md 13).
        return rejected(
            "image_hash_mismatch",
            "the image on disk does not match the hash recorded in the manifest",
        )

    try:
        return extract_fn(
            image_bytes=image_bytes,
            filename=filename,
            bundle=bundle,
            field_spec=app.schema.to_field_spec(),
            prompt=app.prompt,
            input_config=app.input,
            document_id=record.document_id,
        )
    except extraction.ExtractionError:
        # An unusable prompt or schema is wrong for every document, so failing
        # the batch is the right outcome rather than logging it a hundred times.
        raise
    except Exception as exc:
        # The service function turns expected failures into a status. Anything
        # that still escapes is unexpected, but losing the rest of a long batch
        # to it is worse than recording it (SPEC.md 15). The exception type is
        # kept in the message so a systematic fault is obvious in errors.jsonl
        # rather than hidden.
        return extraction.unexpected_error_response(
            filename=filename,
            exception=exc,
            bundle=bundle,
            prompt=app.prompt,
            field_spec=app.schema.to_field_spec(),
            document_id=record.document_id,
        )


def _resolve_image_path(image_path: str, image_root: Path | None) -> Path:
    """Locate the image, allowing a moved dataset to be pointed at explicitly."""
    if image_root is not None:
        return image_root / Path(image_path).name
    path = Path(image_path)
    return path if path.is_absolute() else Path.cwd() / path


def _write_ledgers(
    *,
    predictions_path: Path,
    raw_path: Path,
    errors_path: Path,
    record: manifest_module.ManifestRecord,
    attempt: int,
    response: Mapping[str, Any],
) -> None:
    """Split one response across the three ledgers (SPEC.md 13)."""
    run_artifacts.append_jsonl(
        predictions_path,
        {
            "document_id": record.document_id,
            "request_id": response["request_id"],
            "attempt": attempt,
            "status": response["status"],
            "parsing_success": response["parsing_success"],
            "schema_validation_success": response["schema_validation_success"],
            "candidate_fields": response["candidate_fields"],
            "validation": response["validation"],
            "prediction": response["prediction"],
            "runtime": response["runtime"],
            "error": response["error"],
        },
    )

    # One line per page. A multi-page document has no single raw response, so
    # writing only the document-level field would silently lose pages 2..N.
    for page in response.get("pages") or ():
        if page.get("raw_response") is None:
            continue
        run_artifacts.append_jsonl(
            raw_path,
            {
                "document_id": record.document_id,
                "request_id": response["request_id"],
                "attempt": attempt,
                "page": page["page"],
                "raw_response": page["raw_response"],
            },
        )

    if response["status"] != extraction.STATUS_OK:
        error = response.get("error") or {}
        run_artifacts.append_jsonl(
            errors_path,
            {
                "document_id": record.document_id,
                "request_id": response["request_id"],
                "attempt": attempt,
                "status": response["status"],
                "error_code": error.get("code"),
                "error_message": error.get("message"),
            },
        )
