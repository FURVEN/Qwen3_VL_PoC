"""Run directories, config snapshots, JSONL ledgers and metadata (SPEC.md 13).

A run directory is self-contained on purpose. Everything the run used - the
manifest, every config, the prompt and the environment lockfile - is copied in
at the start and hashed, so ``evaluate`` reads the snapshot and never the
repository's current files. That is what makes a run re-scorable after the
source dataset has moved or the configs have changed.

Resume rests on the same property: a run may only be continued when every
snapshot still hashes to what the metadata recorded.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Iterable, Mapping

from src.config import sha256_file

__all__ = [
    "RunArtifactError",
    "SNAPSHOT_FILES",
    "new_run_id",
    "utc_now",
    "create_run",
    "snapshot_hashes",
    "verify_snapshots",
    "write_metadata",
    "read_metadata",
    "append_jsonl",
    "read_jsonl",
    "latest_attempts",
    "collect_environment",
    "git_state",
    "write_text_artifact",
]

# Snapshot name in the run directory -> metadata key holding its hash.
SNAPSHOT_FILES: Final[Mapping[str, str]] = {
    "manifest.jsonl": "manifest_hash",
    "model_config.yaml": "model_config_hash",
    "input.yaml": "input_config_hash",
    "schema.yaml": "schema_hash",
    "prompt.txt": "prompt_hash",
    "dataset.yaml": "dataset_config_hash",
    "evaluation.yaml": "evaluation_config_hash",
    "environment.lock.txt": "lockfile_hash",
}

METADATA_FILENAME: Final[str] = "run_metadata.json"
PREDICTIONS_FILENAME: Final[str] = "predictions.jsonl"
RAW_RESPONSES_FILENAME: Final[str] = "raw_responses.jsonl"
ERRORS_FILENAME: Final[str] = "errors.jsonl"


class RunArtifactError(Exception):
    """A run directory is missing, incomplete or no longer matches its metadata."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_id() -> str:
    """Sortable and unique: a UTC timestamp plus a short random suffix."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def create_run(
    artifacts_root: Path, run_id: str, sources: Mapping[str, Path]
) -> Path:
    """Create the run directory and copy every snapshot into it byte for byte.

    ``sources`` maps a snapshot filename from :data:`SNAPSHOT_FILES` to the file
    it is copied from. Every snapshot is required: a run missing one of them
    could not be re-scored later.
    """
    missing = sorted(set(SNAPSHOT_FILES) - set(sources))
    if missing:
        raise RunArtifactError(f"no source given for snapshot(s) {missing}")
    unexpected = sorted(set(sources) - set(SNAPSHOT_FILES))
    if unexpected:
        raise RunArtifactError(f"unknown snapshot name(s) {unexpected}")

    run_path = artifacts_root / run_id
    if run_path.exists():
        raise RunArtifactError(f"{run_path}: run directory already exists")
    run_path.mkdir(parents=True)

    for name, source in sources.items():
        if not source.is_file():
            raise RunArtifactError(f"{source}: cannot snapshot a file that does not exist")
        shutil.copyfile(source, run_path / name)
    return run_path


def snapshot_hashes(run_path: Path) -> dict[str, str]:
    """Hash every snapshot in a run directory, keyed by its metadata field."""
    hashes: dict[str, str] = {}
    for name, key in SNAPSHOT_FILES.items():
        path = run_path / name
        if not path.is_file():
            raise RunArtifactError(f"{path}: snapshot is missing from the run directory")
        hashes[key] = sha256_file(path)
    return hashes


def verify_snapshots(run_path: Path, metadata: Mapping[str, Any]) -> None:
    """Refuse to continue a run whose snapshots changed after it started.

    Appending to a run whose schema or prompt has been edited would mix two
    experiments in one predictions file (SPEC.md 13).
    """
    current = snapshot_hashes(run_path)
    changed = [
        f"{name} ({key})"
        for name, key in SNAPSHOT_FILES.items()
        if metadata.get(key) != current[key]
    ]
    if changed:
        raise RunArtifactError(
            f"{run_path}: snapshot(s) no longer match run_metadata.json: "
            f"{changed}. The run cannot be resumed; start a new one."
        )


def write_metadata(run_path: Path, metadata: Mapping[str, Any]) -> Path:
    path = run_path / METADATA_FILENAME
    path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def read_metadata(run_path: Path) -> dict[str, Any]:
    path = run_path / METADATA_FILENAME
    if not path.is_file():
        raise RunArtifactError(f"{path}: run metadata not found")
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RunArtifactError(f"{path}: is not valid JSON ({exc.msg})") from exc
    if not isinstance(loaded, dict):
        raise RunArtifactError(f"{path}: must contain a JSON object")
    return loaded


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    """Append one record and flush it.

    Each document is durable before the next one starts, so an interrupted run
    can be resumed from exactly where it stopped.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False))
        handle.write("\n")
        handle.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a ledger, refusing to guess about a truncated final line.

    A half-written line means the process died mid-write. Silently dropping it
    would let a resumed run treat an unfinished document as finished.
    """
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_number, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise RunArtifactError(
                f"{path}:{line_number}: incomplete or invalid record ({exc.msg}). "
                "The previous run did not finish writing; repair or remove this "
                "line before resuming."
            ) from exc
        if not isinstance(decoded, dict):
            raise RunArtifactError(f"{path}:{line_number}: each line must be an object")
        records.append(decoded)
    return records


def latest_attempts(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The highest-numbered attempt per document id (SPEC.md 12)."""
    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        document_id = record.get("document_id")
        if not isinstance(document_id, str):
            continue
        attempt = record.get("attempt", 0)
        current = latest.get(document_id)
        if current is None or attempt >= current.get("attempt", 0):
            latest[document_id] = dict(record)
    return latest


def write_text_artifact(run_path: Path, name: str, content: str) -> Path:
    path = run_path / name
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


# --- Environment capture ---------------------------------------------------


@dataclass(frozen=True)
class GitState:
    commit: str | None
    dirty: bool | None


def git_state(repository: Path) -> GitState:
    """Current commit and whether the tree is dirty.

    A dirty tree does not block a run, but it is recorded so the result is not
    later mistaken for exactly reproducible (SPEC.md 13).
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return GitState(commit=None, dirty=None)
    return GitState(commit=commit or None, dirty=bool(status))


def collect_environment() -> dict[str, Any]:
    """Versions and GPU facts, with ``None`` where a package is absent.

    Never raises: a missing GPU stack is recorded as unknown rather than
    stopping a CPU-only run of the artifact code.
    """
    environment: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "transformers_version": _version("transformers"),
        "torch_version": None,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_count": 0,
        "total_vram_mb": None,
    }
    try:
        import torch
    except ImportError:
        return environment

    environment["torch_version"] = getattr(torch, "__version__", None)
    environment["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
    try:
        if torch.cuda.is_available():
            environment["gpu_count"] = torch.cuda.device_count()
            environment["gpu_name"] = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory
            environment["total_vram_mb"] = int(total // (1024 * 1024))
    except Exception:  # pragma: no cover - driver dependent
        pass
    return environment


def _version(package: str) -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover - Python < 3.8 only
        return None
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def python_executable_info() -> str:
    return sys.executable
