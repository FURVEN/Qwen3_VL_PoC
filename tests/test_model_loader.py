"""Model loader helper tests (SPEC.md 19).

``load_model`` itself needs a GPU and downloaded weights, so it is covered by
the GPU smoke test. The decisions it makes about offload, generation settings
and template identity are pure functions and are covered here.
"""

from __future__ import annotations

import hashlib

import pytest

from src import model_loader


# --- Offload detection (SPEC.md 3) -----------------------------------------


def test_a_fully_resident_device_map_has_no_offload() -> None:
    assert model_loader.find_offloaded_modules({"": "cuda:0"}) == ()
    assert model_loader.find_offloaded_modules(
        {"model.layers.0": "cuda:0", "model.layers.1": 0}
    ) == ()


@pytest.mark.parametrize("device", ["cpu", "disk", "meta", "CPU"])
def test_offloaded_modules_are_reported(device: str) -> None:
    device_map = {"model.layers.0": "cuda:0", "model.layers.1": device}

    assert model_loader.find_offloaded_modules(device_map) == ("model.layers.1",)


def test_offloaded_modules_are_sorted() -> None:
    device_map = {"b": "cpu", "a": "disk", "c": "cuda:0"}

    assert model_loader.find_offloaded_modules(device_map) == ("a", "b")


# --- Generation config (SPEC.md 7) -----------------------------------------


def test_yaml_overrides_win_over_model_defaults() -> None:
    merged = model_loader.merge_generation_config(
        {"max_new_tokens": 20, "temperature": 0.7, "do_sample": True},
        {"max_new_tokens": 1024, "do_sample": False},
    )

    assert merged["max_new_tokens"] == 1024
    assert merged["do_sample"] is False


def test_model_defaults_this_project_does_not_set_are_preserved() -> None:
    """An unset default still changes the output, so it must be recorded."""
    merged = model_loader.merge_generation_config(
        {"temperature": 0.7, "top_p": 0.8}, {"do_sample": False}
    )

    assert merged["temperature"] == 0.7
    assert merged["top_p"] == 0.8


def test_generation_kwargs_passes_only_the_settings_we_control() -> None:
    bundle = _bundle(
        effective_generation_config={
            "max_new_tokens": 1024,
            "do_sample": False,
            "temperature": 0.7,
        }
    )

    assert model_loader.generation_kwargs(bundle) == {
        "max_new_tokens": 1024,
        "do_sample": False,
    }


# --- Chat template identity (SPEC.md 9) ------------------------------------


def test_chat_template_hash_is_the_sha256_of_the_template() -> None:
    template = "{% for message in messages %}{{ message }}{% endfor %}"

    assert model_loader.chat_template_hash(template) == hashlib.sha256(
        template.encode("utf-8")
    ).hexdigest()


def test_a_processor_without_a_template_is_recorded_as_none() -> None:
    assert model_loader.chat_template_hash(None) == "none"


def test_different_templates_hash_differently() -> None:
    assert model_loader.chat_template_hash("a") != model_loader.chat_template_hash("b")


# --- Helper ----------------------------------------------------------------


def _bundle(**overrides: object) -> model_loader.ModelBundle:
    defaults: dict[str, object] = {
        "model": None,
        "processor": None,
        "model_id": "Qwen/Qwen3-VL-8B-Instruct",
        "requested_revision": "main",
        "resolved_revision": "0" * 40,
        "model_class": "Qwen3VLForConditionalGeneration",
        "processor_class": "Qwen3VLProcessor",
        "dtype": "bfloat16",
        "device": "cuda",
        "device_map": {"": "cuda:0"},
        "cpu_or_disk_offload": False,
        "attn_implementation": "sdpa",
        "effective_generation_config": {"max_new_tokens": 1024, "do_sample": False},
        "chat_template_sha256": "none",
        "load_ms": 1000,
    }
    defaults.update(overrides)
    return model_loader.ModelBundle(**defaults)  # type: ignore[arg-type]
