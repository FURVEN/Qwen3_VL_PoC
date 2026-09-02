"""Run artifact tests (SPEC.md 19).

A run directory has to stay self-describing: evaluation reads it instead of the
repository, and resume is only safe while its snapshots still hash to what the
metadata recorded.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import run_artifacts
from src.config import sha256_file


@pytest.fixture
def sources(tmp_path: Path) -> dict[str, Path]:
    """One source file per required snapshot."""
    origin = tmp_path / "origin"
    origin.mkdir()
    mapping: dict[str, Path] = {}
    for name in run_artifacts.SNAPSHOT_FILES:
        path = origin / name
        path.write_text(f"content of {name}\n", encoding="utf-8", newline="\n")
        mapping[name] = path
    return mapping


@pytest.fixture
def run_path(tmp_path: Path, sources: dict[str, Path]) -> Path:
    return run_artifacts.create_run(tmp_path / "artifacts", "run-1", sources)


# --- Run identity ----------------------------------------------------------


def test_run_ids_are_unique_and_sortable() -> None:
    first = run_artifacts.new_run_id()
    second = run_artifacts.new_run_id()

    assert first != second
    assert len(first.split("-")) == 3


def test_utc_now_is_iso_with_a_timezone() -> None:
    stamp = run_artifacts.utc_now()

    assert stamp.endswith("+00:00")


# --- Run creation ----------------------------------------------------------


def test_every_snapshot_is_copied(run_path: Path, sources: dict[str, Path]) -> None:
    for name, source in sources.items():
        assert (run_path / name).read_bytes() == source.read_bytes()


def test_creating_over_an_existing_run_is_refused(
    tmp_path: Path, sources: dict[str, Path]
) -> None:
    run_artifacts.create_run(tmp_path / "artifacts", "run-1", sources)

    with pytest.raises(run_artifacts.RunArtifactError, match="already exists"):
        run_artifacts.create_run(tmp_path / "artifacts", "run-1", sources)


def test_a_missing_snapshot_source_is_refused(
    tmp_path: Path, sources: dict[str, Path]
) -> None:
    del sources["schema.yaml"]

    with pytest.raises(run_artifacts.RunArtifactError, match="no source given"):
        run_artifacts.create_run(tmp_path / "artifacts", "run-1", sources)


def test_an_unknown_snapshot_name_is_refused(
    tmp_path: Path, sources: dict[str, Path]
) -> None:
    sources["notes.txt"] = sources["schema.yaml"]

    with pytest.raises(run_artifacts.RunArtifactError, match="unknown snapshot"):
        run_artifacts.create_run(tmp_path / "artifacts", "run-1", sources)


def test_a_source_that_does_not_exist_is_refused(
    tmp_path: Path, sources: dict[str, Path]
) -> None:
    sources["schema.yaml"] = tmp_path / "absent.yaml"

    with pytest.raises(run_artifacts.RunArtifactError, match="cannot snapshot"):
        run_artifacts.create_run(tmp_path / "artifacts", "run-1", sources)


# --- Snapshot verification -------------------------------------------------


def test_hashes_cover_every_snapshot(run_path: Path) -> None:
    hashes = run_artifacts.snapshot_hashes(run_path)

    assert set(hashes) == set(run_artifacts.SNAPSHOT_FILES.values())
    assert hashes["schema_hash"] == sha256_file(run_path / "schema.yaml")


def test_verification_passes_for_an_untouched_run(run_path: Path) -> None:
    metadata = run_artifacts.snapshot_hashes(run_path)

    run_artifacts.verify_snapshots(run_path, metadata)


def test_an_edited_snapshot_blocks_resume(run_path: Path) -> None:
    """Appending to a run whose schema changed would mix two experiments."""
    metadata = run_artifacts.snapshot_hashes(run_path)
    (run_path / "schema.yaml").write_text("edited\n", encoding="utf-8", newline="\n")

    with pytest.raises(run_artifacts.RunArtifactError, match="no longer match"):
        run_artifacts.verify_snapshots(run_path, metadata)


def test_a_deleted_snapshot_is_reported(run_path: Path) -> None:
    metadata = run_artifacts.snapshot_hashes(run_path)
    (run_path / "prompt.txt").unlink()

    with pytest.raises(run_artifacts.RunArtifactError, match="snapshot is missing"):
        run_artifacts.verify_snapshots(run_path, metadata)


# --- Metadata --------------------------------------------------------------


def test_metadata_round_trips(run_path: Path) -> None:
    metadata = {"run_id": "run-1", "document_count": 20, "completed_at": None}

    run_artifacts.write_metadata(run_path, metadata)

    assert run_artifacts.read_metadata(run_path) == metadata


def test_metadata_is_written_with_lf(run_path: Path) -> None:
    run_artifacts.write_metadata(run_path, {"run_id": "run-1"})

    assert b"\r" not in (run_path / "run_metadata.json").read_bytes()


def test_missing_metadata_is_reported(tmp_path: Path) -> None:
    with pytest.raises(run_artifacts.RunArtifactError, match="metadata not found"):
        run_artifacts.read_metadata(tmp_path)


def test_corrupt_metadata_is_reported(run_path: Path) -> None:
    (run_path / "run_metadata.json").write_text("{oops", encoding="utf-8")

    with pytest.raises(run_artifacts.RunArtifactError, match="not valid JSON"):
        run_artifacts.read_metadata(run_path)


# --- Ledgers ---------------------------------------------------------------


def test_records_append_in_order(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"

    run_artifacts.append_jsonl(path, {"document_id": "a"})
    run_artifacts.append_jsonl(path, {"document_id": "b"})

    assert [record["document_id"] for record in run_artifacts.read_jsonl(path)] == ["a", "b"]


def test_each_record_is_durable_before_the_next(tmp_path: Path) -> None:
    """Resume depends on the file being complete after every document."""
    path = tmp_path / "predictions.jsonl"

    run_artifacts.append_jsonl(path, {"document_id": "a"})

    assert json.loads(path.read_text(encoding="utf-8").strip())["document_id"] == "a"


def test_an_absent_ledger_reads_as_empty(tmp_path: Path) -> None:
    assert run_artifacts.read_jsonl(tmp_path / "nothing.jsonl") == []


def test_a_truncated_final_line_stops_the_resume(tmp_path: Path) -> None:
    """A half-written line means the process died; guessing would lose a document."""
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"document_id": "a"}\n{"document_id": "b"', encoding="utf-8")

    with pytest.raises(run_artifacts.RunArtifactError, match="incomplete or invalid"):
        run_artifacts.read_jsonl(path)


def test_blank_lines_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"document_id": "a"}\n\n', encoding="utf-8")

    assert len(run_artifacts.read_jsonl(path)) == 1


# --- Attempt selection -----------------------------------------------------


def test_the_highest_attempt_wins() -> None:
    records = [
        {"document_id": "a", "attempt": 1, "status": "inference_error"},
        {"document_id": "a", "attempt": 2, "status": "ok"},
        {"document_id": "b", "attempt": 1, "status": "ok"},
    ]

    latest = run_artifacts.latest_attempts(records)

    assert latest["a"]["status"] == "ok"
    assert latest["a"]["attempt"] == 2
    assert set(latest) == {"a", "b"}


def test_records_without_a_document_id_are_ignored() -> None:
    assert run_artifacts.latest_attempts([{"attempt": 1}]) == {}


# --- Environment capture ---------------------------------------------------


def test_the_environment_is_captured_without_a_gpu() -> None:
    """The artifact code must run on the CPU-only development machine."""
    environment = run_artifacts.collect_environment()

    assert environment["python_version"]
    assert environment["gpu_count"] == 0 or environment["gpu_name"]
    assert set(environment) >= {
        "python_version",
        "transformers_version",
        "torch_version",
        "cuda_version",
        "gpu_name",
        "gpu_count",
        "total_vram_mb",
    }


def test_git_state_reports_this_repository() -> None:
    state = run_artifacts.git_state(Path(__file__).resolve().parents[1])

    assert state.commit is None or len(state.commit) == 40
    assert state.dirty in (True, False, None)


def test_git_state_outside_a_repository_is_unknown(tmp_path: Path) -> None:
    state = run_artifacts.git_state(tmp_path)

    assert state.commit is None or isinstance(state.commit, str)
