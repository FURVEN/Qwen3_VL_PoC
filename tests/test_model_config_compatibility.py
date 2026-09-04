"""Model config interchangeability (SPEC.md 18, Step 8).

Swapping ``--config`` must be the only difference between an 8B run and a 4B
run. These tests do that swap for every entry point that takes a model config
and check that nothing else in the pipeline notices.

The comparison model is never actually executed here; that would need a GPU.
What is checked is that the code path is identical.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from src import baseline_runner, config, extraction, manifest as manifest_module
from src import model_loader, run_artifacts, web_app
from src.inference import InferenceResult

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_CONFIGS = {
    "8b": REPO_ROOT / "configs" / "model-8b.yaml",
    "4b": REPO_ROOT / "configs" / "model-4b.yaml",
}

GOOD_FIELDS = {
    "invoice_no": "TEST-2026-0001",
    "date": "2026-08-26",
    "supplier": "EXAMPLE-SUPPLIER-001",
    "currency": "KRW",
    "total_amount": 120000,
    "reference_note": None,
}


@pytest.fixture(scope="module")
def field_spec() -> config.FieldSpec:
    """The saved schema in its runtime form: the same shape the UI builds."""
    return config.load_schema_config(
        REPO_ROOT / "configs" / "schema.yaml"
    ).to_field_spec()


@pytest.fixture(scope="module")
def prompt() -> config.PromptFile:
    return config.load_prompt(REPO_ROOT / "prompts" / "extraction-v1.txt")


@pytest.fixture(scope="module")
def input_config() -> config.InputConfig:
    return config.load_input_config(REPO_ROOT / "configs" / "input.yaml")


def _bundle_for(model_config: config.ModelConfig) -> model_loader.ModelBundle:
    """The bundle a real load would produce, without loading anything."""
    return model_loader.ModelBundle(
        model=None,
        processor=None,
        model_id=model_config.model.id,
        requested_revision=model_config.model.revision,
        resolved_revision="a" * 40,
        model_class="Qwen3VLForConditionalGeneration",
        processor_class="Qwen3VLProcessor",
        dtype=model_config.model.dtype,
        device=model_config.model.device,
        device_map={"": "cuda:0"},
        cpu_or_disk_offload=False,
        attn_implementation=model_config.model.attn_implementation,
        effective_generation_config={
            "max_new_tokens": model_config.generation.max_new_tokens,
            "do_sample": model_config.generation.do_sample,
        },
        chat_template_sha256="none",
        load_ms=1000,
    )


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def _responder(*_: Any, **__: Any) -> InferenceResult:
    return InferenceResult(
        raw_response=json.dumps(GOOD_FIELDS),
        inference_latency_ms=1000,
        peak_vram_mb=100,
        peak_vram_reserved_mb=120,
    )


# --- The configs themselves ------------------------------------------------


def test_only_the_model_id_differs() -> None:
    eight = config.load_model_config(MODEL_CONFIGS["8b"])
    four = config.load_model_config(MODEL_CONFIGS["4b"])

    assert eight.model.id != four.model.id
    for attribute in (
        "revision", "device", "dtype", "device_map", "allow_cpu_offload",
        "attn_implementation", "trust_remote_code", "quantization",
    ):
        assert getattr(eight.model, attribute) == getattr(four.model, attribute)
    assert eight.image == four.image
    assert eight.generation == four.generation


@pytest.mark.parametrize("name", sorted(MODEL_CONFIGS))
def test_each_config_cross_validates_against_the_shared_files(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO_ROOT)

    app = config.load_all(
        model_config_path=MODEL_CONFIGS[name],
        input_config_path=REPO_ROOT / "configs" / "input.yaml",
        schema_path=REPO_ROOT / "configs" / "schema.yaml",
        prompt_path=REPO_ROOT / "prompts" / "extraction-v1.txt",
        dataset_config_path=REPO_ROOT / "configs" / "dataset.yaml",
        evaluation_config_path=REPO_ROOT / "configs" / "evaluation.yaml",
        web_config_path=REPO_ROOT / "configs" / "web.yaml",
    )

    assert app.schema.version == "synthetic-invoice-v1"
    assert app.prompt.version == "extraction-v1"


# --- The extraction service ------------------------------------------------


def test_the_response_differs_only_by_the_model_identity(
    field_spec, prompt, input_config
) -> None:
    responses = {}
    for name, path in MODEL_CONFIGS.items():
        bundle = _bundle_for(config.load_model_config(path))
        responses[name] = extraction.extract_document(
            image_bytes=_png(),
            filename="SYN-000001.png",
            bundle=bundle,
            field_spec=field_spec,
            prompt=prompt,
            input_config=input_config,
            document_id="SYN-000001",
            request_id="req-fixed",
            run_inference_fn=_responder,
        )

    eight, four = responses["8b"], responses["4b"]
    assert eight["model"]["model_id"] != four["model"]["model_id"]
    for response in (eight, four):
        response["model"].pop("model_id")
        response.pop("runtime")
    assert eight == four


def test_the_same_prompt_is_rendered_for_both(field_spec, prompt) -> None:
    """Prompt and schema are shared, so a comparison is like for like."""
    rendered = extraction.render_prompt(prompt, field_spec)

    assert config.PROMPT_PLACEHOLDER not in rendered


# --- The batch runner ------------------------------------------------------


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    images = tmp_path / "images"
    images.mkdir()
    payload = _png()
    (images / "SYN-000001.png").write_bytes(payload)
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_module.write_manifest(
        manifest_path,
        [
            manifest_module.ManifestRecord(
                document_id="SYN-000001",
                image_path=str(images / "SYN-000001.png"),
                document_type="synthetic_invoice",
                ground_truth=dict(GOOD_FIELDS),
                split="test",
                dataset_version="synthetic-invoice-v1",
                template_id="invoice-v1",
                seed=1,
                generator_version="1",
                pii_scan_version="1",
                image_sha256=hashlib.sha256(payload).hexdigest(),
                synthetic=True,
                pii_scan_passed=True,
                generation={"base_seed": 1},
            )
        ],
    )
    return manifest_path


@pytest.mark.parametrize("name", sorted(MODEL_CONFIGS))
def test_a_baseline_runs_with_either_config(
    name: str, tmp_path: Path, dataset: Path
) -> None:
    lockfile = tmp_path / "lock.txt"
    lockfile.write_text("pytest==9.1.1\n", encoding="utf-8", newline="\n")
    model_config_path = MODEL_CONFIGS[name]

    def load(model_config, *, resolved_revision=None):
        return _bundle_for(model_config)

    summary = baseline_runner.run_baseline(
        artifacts_root=tmp_path / "artifacts",
        model_config_path=model_config_path,
        input_config_path=REPO_ROOT / "configs" / "input.yaml",
        schema_path=REPO_ROOT / "configs" / "schema.yaml",
        prompt_path=REPO_ROOT / "prompts" / "extraction-v1.txt",
        dataset_config_path=REPO_ROOT / "configs" / "dataset.yaml",
        evaluation_config_path=REPO_ROOT / "configs" / "evaluation.yaml",
        manifest_path=dataset,
        lockfile_path=lockfile,
        split="test",
        repository_root=REPO_ROOT,
        load_model_fn=load,
        extract_fn=lambda **kwargs: extraction.extract_document(
            **kwargs, run_inference_fn=_responder
        ),
    )

    metadata = run_artifacts.read_metadata(summary.run_path)
    expected_id = config.load_model_config(model_config_path).model.id
    assert metadata["model_id"] == expected_id
    assert summary.completed_count == 1
    for artifact in run_artifacts.SNAPSHOT_FILES:
        assert (summary.run_path / artifact).is_file()


def test_the_same_manifest_and_schema_are_snapshotted_for_both(
    tmp_path: Path, dataset: Path
) -> None:
    """A comparison is only valid if both runs scored the same documents."""
    lockfile = tmp_path / "lock.txt"
    lockfile.write_text("pytest==9.1.1\n", encoding="utf-8", newline="\n")
    hashes = {}

    for name, path in MODEL_CONFIGS.items():
        summary = baseline_runner.run_baseline(
            artifacts_root=tmp_path / name,
            model_config_path=path,
            input_config_path=REPO_ROOT / "configs" / "input.yaml",
            schema_path=REPO_ROOT / "configs" / "schema.yaml",
            prompt_path=REPO_ROOT / "prompts" / "extraction-v1.txt",
            dataset_config_path=REPO_ROOT / "configs" / "dataset.yaml",
            evaluation_config_path=REPO_ROOT / "configs" / "evaluation.yaml",
            manifest_path=dataset,
            lockfile_path=lockfile,
            split="test",
            repository_root=REPO_ROOT,
            load_model_fn=lambda cfg, *, resolved_revision=None: _bundle_for(cfg),
            extract_fn=lambda **kwargs: extraction.extract_document(
                **kwargs, run_inference_fn=_responder
            ),
        )
        snapshot = run_artifacts.snapshot_hashes(summary.run_path)
        hashes[name] = {
            key: snapshot[key]
            for key in ("manifest_hash", "schema_hash", "prompt_hash")
        }

    assert hashes["8b"] == hashes["4b"]


# --- The web UI ------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(MODEL_CONFIGS))
def test_the_ui_builds_with_either_config(
    name: str, field_spec, prompt, input_config
) -> None:
    web_config = config.load_web_config(REPO_ROOT / "configs" / "web.yaml")

    demo = web_app.build_interface(
        bundle=_bundle_for(config.load_model_config(MODEL_CONFIGS[name])),
        default_field_spec=field_spec,
        prompt=prompt,
        input_config=input_config,
        web_config=web_config,
    )

    assert demo is not None
