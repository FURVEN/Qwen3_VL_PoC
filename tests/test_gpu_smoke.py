"""GPU smoke tests (SPEC.md 19).

Deselected by ``pytest -q`` and run explicitly with ``pytest -q -m gpu`` on the
RunPod L40S. They download and load real weights, so they are the only tests
that need a GPU, a network and several minutes.

Together they are the completion evidence for Step 3 and for the GPU half of
Steps 4, 5 and 6: the model loads on CUDA in bfloat16 with nothing offloaded,
one image produces a raw response, the service function returns a contract
response, and the web handler works against the real model.

Run from the repository root, after generating the dataset:

    python scripts/generate_synthetic_dataset.py --config configs/dataset.yaml
    pytest -q -m gpu -s
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src import config, extraction, inference, model_loader, web_app

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = REPO_ROOT / "configs" / "model-8b.yaml"
DATASET_IMAGE = REPO_ROOT / "data" / "synthetic" / "images" / "SYN-000001.png"


@pytest.fixture(scope="module")
def app() -> config.AppConfig:
    return config.load_all(
        model_config_path=MODEL_CONFIG,
        input_config_path=REPO_ROOT / "configs" / "input.yaml",
        schema_path=REPO_ROOT / "configs" / "schema.yaml",
        prompt_path=REPO_ROOT / "prompts" / "extraction-v1.txt",
        web_config_path=REPO_ROOT / "configs" / "web.yaml",
    )


@pytest.fixture(scope="module")
def bundle(app: config.AppConfig) -> model_loader.ModelBundle:
    """Load the model once for the whole module, as a real run does."""
    return model_loader.load_model(app.model)


@pytest.fixture(scope="module")
def image_bytes() -> bytes:
    if not DATASET_IMAGE.is_file():
        pytest.skip(
            "run scripts/generate_synthetic_dataset.py --config configs/dataset.yaml first"
        )
    return DATASET_IMAGE.read_bytes()


# --- Step 3: model loading -------------------------------------------------


def test_cuda_and_bfloat16_are_available() -> None:
    import torch

    assert torch.cuda.is_available(), "no CUDA device; this must run on the GPU pod"
    assert torch.cuda.is_bf16_supported(), "this GPU cannot do bfloat16"
    print(f"\n[gpu] device: {torch.cuda.get_device_name(0)}")
    print(f"[gpu] torch {torch.__version__}, cuda {torch.version.cuda}")


def test_the_model_loads_on_the_gpu(bundle: model_loader.ModelBundle) -> None:
    assert bundle.model_class == "Qwen3VLForConditionalGeneration"
    assert bundle.dtype == "bfloat16"
    assert bundle.resolved_revision and bundle.resolved_revision != "main"
    print(f"[gpu] resolved revision: {bundle.resolved_revision}")
    print(f"[gpu] model load: {bundle.load_ms} ms")


def test_nothing_was_offloaded_to_cpu_or_disk(
    bundle: model_loader.ModelBundle,
) -> None:
    """A baseline that silently offloads is not the baseline asked for."""
    assert bundle.cpu_or_disk_offload is False
    assert model_loader.find_offloaded_modules(bundle.device_map) == ()
    print(f"[gpu] device map entries: {len(bundle.device_map)}")


def test_the_effective_generation_config_is_recorded(
    bundle: model_loader.ModelBundle,
) -> None:
    """Run metadata must show the merged settings, not just the YAML."""
    effective = bundle.effective_generation_config

    assert effective["max_new_tokens"] == 1024
    assert effective["do_sample"] is False
    print(f"[gpu] effective generation config: {json.dumps(dict(effective), default=str)}")


def test_the_chat_template_is_identified(
    bundle: model_loader.ModelBundle, app: config.AppConfig
) -> None:
    """SPEC.md 9: record whether the template injects a system prompt of its own."""
    rendered = extraction.render_prompt(app.prompt, app.schema)
    messages = inference.build_messages(rendered, image=None)
    text = bundle.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    print(f"\n[gpu] chat_template_sha256: {bundle.chat_template_sha256}")
    print(f"[gpu] has system turn: {'system' in text.lower()}")
    print("[gpu] ----- rendered chat template start -----")
    print(text)
    print("[gpu] ----- rendered chat template end -----")
    assert isinstance(text, str) and text


# --- Step 3: single inference ----------------------------------------------


def test_a_single_image_produces_a_raw_response(
    bundle: model_loader.ModelBundle, app: config.AppConfig, image_bytes: bytes
) -> None:
    image = extraction.validate_and_decode_image(
        image_bytes, DATASET_IMAGE.name, app.input
    )
    rendered = extraction.render_prompt(app.prompt, app.schema)

    result = inference.run_inference(bundle, image, rendered)

    assert result.raw_response.strip(), "the model returned nothing"
    assert result.inference_latency_ms > 0
    assert result.peak_vram_mb and result.peak_vram_mb > 0
    print(f"\n[gpu] inference latency: {result.inference_latency_ms} ms")
    print(f"[gpu] peak VRAM allocated: {result.peak_vram_mb} MB")
    print(f"[gpu] peak VRAM reserved: {result.peak_vram_reserved_mb} MB")
    print(f"[gpu] raw response: {result.raw_response[:500]}")


def test_the_prompt_is_not_echoed_into_the_response(
    bundle: model_loader.ModelBundle, app: config.AppConfig, image_bytes: bytes
) -> None:
    """Only generated tokens are decoded, so the schema cannot leak back."""
    image = extraction.validate_and_decode_image(
        image_bytes, DATASET_IMAGE.name, app.input
    )
    rendered = extraction.render_prompt(app.prompt, app.schema)

    result = inference.run_inference(bundle, image, rendered)

    assert "Return every schema key exactly once" not in result.raw_response


# --- Step 4: the extraction service ----------------------------------------


def test_extract_document_returns_a_contract_response(
    bundle: model_loader.ModelBundle, app: config.AppConfig, image_bytes: bytes
) -> None:
    response = extraction.extract_document(
        image_bytes=image_bytes,
        filename=DATASET_IMAGE.name,
        bundle=bundle,
        schema=app.schema,
        prompt=app.prompt,
        input_config=app.input,
        document_id="SYN-000001",
    )

    assert json.loads(json.dumps(response)) == response
    assert response["status"] in {
        extraction.STATUS_OK,
        extraction.STATUS_PARSE_FAILED,
        extraction.STATUS_SCHEMA_VALIDATION_FAILED,
    }
    assert response["model"]["model_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    print(f"\n[gpu] status: {response['status']}")
    print(f"[gpu] candidate_fields: {json.dumps(response['candidate_fields'])}")
    print(f"[gpu] runtime: {json.dumps(response['runtime'])}")


# --- Step 5: the web handler -----------------------------------------------


def test_the_web_handler_works_against_the_real_model(
    bundle: model_loader.ModelBundle, app: config.AppConfig
) -> None:
    if not DATASET_IMAGE.is_file():
        pytest.skip("generate the dataset first")
    assert app.web is not None

    display = web_app.handle_upload(
        str(DATASET_IMAGE),
        bundle=bundle,
        schema=app.schema,
        prompt=app.prompt,
        input_config=app.input,
        web_config=app.web,
    )

    assert display.summary
    assert display.raw_response
    print(f"\n[gpu] web summary:\n{display.summary}")
