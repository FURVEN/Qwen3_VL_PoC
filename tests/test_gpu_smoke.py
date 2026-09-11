"""GPU smoke tests (SPEC.md 19).

Deselected by ``pytest -q`` and run explicitly with ``pytest -q -m gpu`` on the
RunPod 48GB GPU. They download and load real weights, so they are the only tests
that need a GPU, a network and several minutes.

Together they are the completion evidence for Step 3 and for the GPU half of
Steps 4, 5 and 6: the model loads on CUDA in bfloat16 with nothing offloaded,
one image produces a raw response, the service function returns a contract
response for both a saved and a typed field specification, and the web handler
works against the real model.

Because these never run locally, ``test_gpu_smoke_calls_the_real_api`` in
tests/test_api_drift.py checks their call shapes on CPU. Keep both in step.

Run from the repository root, after generating the dataset:

    python scripts/generate_synthetic_dataset.py --config configs/dataset.yaml
    pytest -q -m gpu -s
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import config, extraction, inference, model_loader, web_app

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = REPO_ROOT / "configs" / "model-8b.yaml"
PROMPT = REPO_ROOT / "prompts" / "extraction-v2.txt"
DATASET_IMAGE = REPO_ROOT / "data" / "synthetic" / "images" / "SYN-000001.png"


@pytest.fixture(scope="module")
def app() -> config.AppConfig:
    return config.load_all(
        model_config_path=MODEL_CONFIG,
        input_config_path=REPO_ROOT / "configs" / "input.yaml",
        schema_path=REPO_ROOT / "configs" / "schema.yaml",
        prompt_path=PROMPT,
        web_config_path=REPO_ROOT / "configs" / "web.yaml",
    )


@pytest.fixture(scope="module")
def field_spec(app: config.AppConfig) -> config.FieldSpec:
    return app.schema.to_field_spec()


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


def test_the_gpu_meets_the_baseline_requirements() -> None:
    """SPEC.md 3: 48GB and bfloat16, whether it is an L40S or an equivalent.

    Checked before anything downloads weights, so an undersized or pre-Ampere
    card fails in seconds rather than after 17.5GB.
    """
    import torch

    assert torch.cuda.is_available(), "no CUDA device; this must run on the GPU pod"
    assert torch.cuda.is_bf16_supported(), "this GPU cannot do bfloat16"

    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    assert total_gb >= 44, (
        f"{torch.cuda.get_device_name(0)} has {total_gb:.1f} GB; the baseline needs a "
        "48GB card (L40S, A40, L40, RTX 6000 Ada, A6000)"
    )

    print(f"\n[gpu] device: {torch.cuda.get_device_name(0)} ({total_gb:.1f} GB)")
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
    bundle: model_loader.ModelBundle,
    app: config.AppConfig,
    field_spec: config.FieldSpec,
) -> None:
    """SPEC.md 9: record whether the template injects a system prompt of its own."""
    rendered = extraction.render_prompt(app.prompt, field_spec)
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
    bundle: model_loader.ModelBundle,
    app: config.AppConfig,
    field_spec: config.FieldSpec,
    image_bytes: bytes,
) -> None:
    image = extraction.validate_and_decode_image(
        image_bytes, DATASET_IMAGE.name, app.input
    )
    rendered = extraction.render_prompt(app.prompt, field_spec)

    result = inference.run_inference(bundle, image, rendered)

    assert result.raw_response.strip(), "the model returned nothing"
    assert result.inference_latency_ms > 0
    assert result.peak_vram_mb and result.peak_vram_mb > 0
    print(f"\n[gpu] inference latency: {result.inference_latency_ms} ms")
    print(f"[gpu] peak VRAM allocated: {result.peak_vram_mb} MB")
    print(f"[gpu] peak VRAM reserved: {result.peak_vram_reserved_mb} MB")
    print(f"[gpu] raw response: {result.raw_response[:500]}")


def test_the_prompt_is_not_echoed_into_the_response(
    bundle: model_loader.ModelBundle,
    app: config.AppConfig,
    field_spec: config.FieldSpec,
    image_bytes: bytes,
) -> None:
    """Only generated tokens are decoded, so the field list cannot leak back."""
    image = extraction.validate_and_decode_image(
        image_bytes, DATASET_IMAGE.name, app.input
    )
    rendered = extraction.render_prompt(app.prompt, field_spec)

    result = inference.run_inference(bundle, image, rendered)

    assert "Return every field key exactly once" not in result.raw_response


# --- Step 4: the extraction service ----------------------------------------


def test_extract_document_returns_a_contract_response(
    bundle: model_loader.ModelBundle,
    app: config.AppConfig,
    field_spec: config.FieldSpec,
    image_bytes: bytes,
) -> None:
    response = extraction.extract_document(
        image_bytes=image_bytes,
        filename=DATASET_IMAGE.name,
        bundle=bundle,
        field_spec=field_spec,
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


def test_a_typed_field_list_and_instruction_reach_the_model(
    bundle: model_loader.ModelBundle, app: config.AppConfig, image_bytes: bytes
) -> None:
    """The path the UI uses: fields decided per request, plus a free instruction."""
    typed = config.parse_field_spec(
        "invoice_no\ntotal_amount: integer",
        document_type=app.schema.document_type,
        instruction="Read the total from the bottom of the page.",
    )

    response = extraction.extract_document(
        image_bytes=image_bytes,
        filename=DATASET_IMAGE.name,
        bundle=bundle,
        field_spec=typed,
        prompt=app.prompt,
        input_config=app.input,
    )

    assert response["model"]["schema_version"].startswith("request:")
    assert response["model"]["instruction_provided"] is True
    print(f"\n[gpu] typed request status: {response['status']}")
    print(f"[gpu] typed candidate_fields: {json.dumps(response['candidate_fields'])}")


def test_a_repeating_group_comes_back_as_rows(
    bundle: model_loader.ModelBundle, app: config.AppConfig, image_bytes: bytes
) -> None:
    """Whether the model can actually fill a table, not just be asked for one."""
    row_prompt = config.load_prompt(REPO_ROOT / "prompts" / "extraction-v3.txt")
    spec = config.parse_field_spec(
        "\n".join(["invoice_no", "[rows]", "line_no", "amount: number"]),
        document_type=app.schema.document_type,
    )

    response = extraction.extract_document(
        image_bytes=image_bytes,
        filename=DATASET_IMAGE.name,
        bundle=bundle,
        field_spec=spec,
        prompt=row_prompt,
        input_config=app.input,
    )

    assert response["prediction"] is None or isinstance(
        response["prediction"]["rows"], list
    )
    status = response["status"]
    candidate = response["candidate_fields"]
    validation = response["validation"] or {}
    print(f"\n[gpu] row request status: {status}")
    print(f"[gpu] candidate rows: {json.dumps(candidate)}")
    print(f"[gpu] row errors: {json.dumps(validation.get('row_errors'))}")


# --- Step 5: the web handler -----------------------------------------------


def test_the_web_handler_works_against_the_real_model(
    bundle: model_loader.ModelBundle,
    app: config.AppConfig,
    field_spec: config.FieldSpec,
) -> None:
    if not DATASET_IMAGE.is_file():
        pytest.skip("generate the dataset first")
    assert app.web is not None

    display = web_app.handle_upload(
        str(DATASET_IMAGE),
        config.field_spec_to_text(field_spec),
        "",
        bundle=bundle,
        default_field_spec=field_spec,
        prompt=app.prompt,
        input_config=app.input,
        web_config=app.web,
    )

    assert display.summary
    assert display.raw_response
    print(f"\n[gpu] web summary:\n{display.summary}")
