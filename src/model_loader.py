"""The only place a Qwen3-VL model or processor is loaded (SPEC.md 15).

Every other module receives an already loaded :class:`ModelBundle`. Keeping the
single entry point here is what lets Phase 2 add adapter loading without
touching the CLI, the batch runner or the web UI (SPEC.md 2.4).

``transformers``, ``torch`` and ``huggingface_hub`` are imported inside the
functions that need them so the CPU-only local environment can import this
module, run its pure helpers and stay free of the GPU stack.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Final, Mapping

from src.config import ModelConfig

__all__ = [
    "ModelLoadError",
    "ModelBundle",
    "OFFLOAD_DEVICES",
    "find_offloaded_modules",
    "merge_generation_config",
    "chat_template_hash",
    "load_model",
]

# device_map entries that mean weights left the GPU. A baseline that silently
# offloads is not the baseline that was asked for (SPEC.md 3).
OFFLOAD_DEVICES: Final[frozenset[str]] = frozenset({"cpu", "disk", "meta"})

# Generation settings this project controls. Anything else keeps the model's own
# default and is still recorded, so the effective config is never guesswork.
_GENERATION_KEYS: Final[tuple[str, ...]] = ("max_new_tokens", "do_sample")


class ModelLoadError(Exception):
    """The model or processor could not be loaded as configured."""


@dataclass(frozen=True)
class ModelBundle:
    """A loaded model plus everything run metadata has to record."""

    model: Any
    processor: Any
    model_id: str
    requested_revision: str
    resolved_revision: str
    model_class: str
    processor_class: str
    dtype: str
    device: str
    device_map: Mapping[str, str]
    cpu_or_disk_offload: bool
    attn_implementation: str
    effective_generation_config: Mapping[str, Any]
    chat_template_sha256: str
    load_ms: int


def find_offloaded_modules(device_map: Mapping[str, Any]) -> tuple[str, ...]:
    """Module names placed on CPU, disk or meta rather than an accelerator."""
    offloaded: list[str] = []
    for module, device in device_map.items():
        if isinstance(device, str) and device.split(":")[0].lower() in OFFLOAD_DEVICES:
            offloaded.append(module)
    return tuple(sorted(offloaded))


def merge_generation_config(
    model_defaults: Mapping[str, Any], overrides: Mapping[str, Any]
) -> dict[str, Any]:
    """Combine the model's own generation defaults with the YAML overrides.

    Run metadata records the result rather than the YAML alone, because a value
    this project never sets still changes the output (SPEC.md 7).
    """
    merged = dict(model_defaults)
    merged.update(overrides)
    return merged


def chat_template_sha256_of(template: str | None) -> str:
    """Hash of the processor's chat template, or a marker when it has none.

    The template can inject a system prompt of its own, so its identity belongs
    in run metadata next to the prompt hash (SPEC.md 9, Step 3).
    """
    if template is None:
        return "none"
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


# Kept as an alias because "chat_template_hash" reads better at call sites.
chat_template_hash = chat_template_sha256_of


def resolve_revision(model_id: str, revision: str) -> str:
    """Turn a mutable revision such as ``main`` into a commit SHA.

    Recorded once per run; a resumed run reuses the recorded value instead of
    resolving again, so the dataset cannot shift under a partially finished run
    (SPEC.md 7).
    """
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - GPU environment only
        raise ModelLoadError(
            "huggingface_hub is required to resolve a model revision; "
            "install the 'gpu' dependency group"
        ) from exc
    try:
        info = HfApi().model_info(model_id, revision=revision)
    except Exception as exc:  # pragma: no cover - network dependent
        raise ModelLoadError(
            f"cannot resolve revision {revision!r} of {model_id!r}: {exc}"
        ) from exc
    if not info.sha:
        raise ModelLoadError(f"{model_id!r} returned no commit SHA for {revision!r}")
    return str(info.sha)


def load_model(
    config: ModelConfig, *, resolved_revision: str | None = None
) -> ModelBundle:  # pragma: no cover - requires GPU and model weights
    """Load the processor and model described by a model config.

    ``resolved_revision`` pins an already-resolved commit SHA, which is how a
    resumed run avoids re-resolving a mutable revision.
    """
    try:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except ImportError as exc:
        raise ModelLoadError(
            "transformers and torch are required to load a model; install the "
            "'gpu' dependency group on a machine with CUDA"
        ) from exc

    settings = config.model
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise ModelLoadError(
            "config requests device 'cuda' but no CUDA device is available"
        )

    dtype = getattr(torch, settings.dtype)
    if settings.dtype == "bfloat16" and settings.device == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise ModelLoadError(
                "config requests bfloat16 but this GPU does not support it; "
                "report the GPU and choose a dtype explicitly rather than "
                "silently falling back"
            )

    revision = resolved_revision or resolve_revision(settings.id, settings.revision)

    processor_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": settings.trust_remote_code,
    }
    if config.image.min_pixels is not None:
        processor_kwargs["min_pixels"] = config.image.min_pixels
    if config.image.max_pixels is not None:
        processor_kwargs["max_pixels"] = config.image.max_pixels

    started = time.perf_counter()
    try:
        processor = AutoProcessor.from_pretrained(settings.id, **processor_kwargs)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            settings.id,
            revision=revision,
            dtype=dtype,
            device_map=settings.device_map,
            attn_implementation=settings.attn_implementation,
            trust_remote_code=settings.trust_remote_code,
        )
    except Exception as exc:
        raise ModelLoadError(f"{settings.id!r} could not be loaded: {exc}") from exc
    model.eval()
    load_ms = int((time.perf_counter() - started) * 1000)

    device_map: Mapping[str, Any] = getattr(model, "hf_device_map", None) or {
        "": str(getattr(model, "device", settings.device))
    }
    offloaded = find_offloaded_modules(device_map)
    if offloaded and not settings.allow_cpu_offload:
        raise ModelLoadError(
            f"{len(offloaded)} module(s) were placed on CPU or disk while "
            f"allow_cpu_offload is false: {offloaded[:5]}... "
            "This is not a GPU baseline; free VRAM or change the config "
            "deliberately rather than accepting the offload"
        )

    overrides = {
        "max_new_tokens": config.generation.max_new_tokens,
        "do_sample": config.generation.do_sample,
    }
    defaults = {}
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        defaults = {
            key: value
            for key, value in generation_config.to_dict().items()
            if not key.startswith("_")
        }

    return ModelBundle(
        model=model,
        processor=processor,
        model_id=settings.id,
        requested_revision=settings.revision,
        resolved_revision=revision,
        model_class=type(model).__name__,
        processor_class=type(processor).__name__,
        dtype=settings.dtype,
        device=settings.device,
        device_map={key: str(value) for key, value in device_map.items()},
        cpu_or_disk_offload=bool(offloaded),
        attn_implementation=settings.attn_implementation,
        effective_generation_config=merge_generation_config(defaults, overrides),
        chat_template_sha256=chat_template_sha256_of(
            getattr(processor, "chat_template", None)
        ),
        load_ms=load_ms,
    )


def generation_kwargs(bundle: ModelBundle) -> dict[str, Any]:
    """The subset of the effective config passed to ``generate``."""
    return {
        key: bundle.effective_generation_config[key]
        for key in _GENERATION_KEYS
        if key in bundle.effective_generation_config
    }
