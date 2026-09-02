"""Model inference and runtime measurement (SPEC.md 15).

```text
Image + rendered prompt -> Processor -> generate -> decode
                        -> raw response + runtime metrics
```

No JSON parsing and no ground truth comparison happen here, and nothing in this
module knows whether the weights are a base model or an adapted one.

``torch`` is imported lazily so the CPU-only local environment can import this
module and exercise its pure helpers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Final, Sequence

from src.model_loader import ModelBundle, generation_kwargs

__all__ = [
    "InferenceError",
    "InferenceResult",
    "build_messages",
    "trim_generated_tokens",
    "bytes_to_mb",
    "run_inference",
]

_BYTES_PER_MB: Final[int] = 1024 * 1024


class InferenceError(Exception):
    """Generation failed for one document. Recorded, never silently swallowed."""


@dataclass(frozen=True)
class InferenceResult:
    raw_response: str
    inference_latency_ms: int
    peak_vram_mb: int | None
    peak_vram_reserved_mb: int | None


def build_messages(prompt_text: str, image: Any) -> list[dict[str, Any]]:
    """One user turn holding exactly one image and the rendered prompt.

    This project adds no system prompt of its own (SPEC.md 9). The model's chat
    template may still insert one; its hash is recorded in the bundle.
    """
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]


def trim_generated_tokens(
    prompt_length: int, output_row: Sequence[int]
) -> list[int]:
    """Drop the echoed prompt so only generated tokens reach the raw response.

    Decoding the whole row would put the prompt, and therefore the schema, into
    the text the parser reads (SPEC.md 9).
    """
    if prompt_length < 0:
        raise InferenceError(f"prompt length cannot be negative, got {prompt_length}")
    if prompt_length > len(output_row):
        raise InferenceError(
            f"prompt length {prompt_length} exceeds the generated sequence "
            f"length {len(output_row)}"
        )
    return list(output_row[prompt_length:])


def bytes_to_mb(value: int | None) -> int | None:
    return None if value is None else int(value // _BYTES_PER_MB)


def run_inference(
    bundle: ModelBundle, image: Any, prompt_text: str
) -> InferenceResult:  # pragma: no cover - requires GPU and model weights
    """Run one image through the model and measure it.

    Latency covers preprocessing, generation and decoding. CUDA work is
    synchronised around the timer, otherwise the measurement would only record
    how long it took to queue the kernels.
    """
    try:
        import torch
    except ImportError as exc:
        raise InferenceError(
            "torch is required for inference; install the 'gpu' dependency group"
        ) from exc

    processor = bundle.processor
    model = bundle.model

    try:
        messages = build_messages(prompt_text, image)
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[text], images=[image], return_tensors="pt")
        inputs = inputs.to(model.device)
    except Exception as exc:
        raise InferenceError(f"the processor could not prepare the input: {exc}") from exc

    on_cuda = str(model.device).startswith("cuda")
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    started = time.perf_counter()
    try:
        with torch.inference_mode():
            outputs = model.generate(**inputs, **generation_kwargs(bundle))
    except Exception as exc:
        raise InferenceError(f"generation failed: {exc}") from exc
    if on_cuda:
        torch.cuda.synchronize()
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    try:
        prompt_length = int(inputs["input_ids"].shape[1])
        generated = trim_generated_tokens(prompt_length, outputs[0].tolist())
        raw_response = processor.batch_decode(
            [generated], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
    except InferenceError:
        raise
    except Exception as exc:
        raise InferenceError(f"the generated tokens could not be decoded: {exc}") from exc

    peak_allocated = peak_reserved = None
    if on_cuda:
        peak_allocated = bytes_to_mb(torch.cuda.max_memory_allocated())
        peak_reserved = bytes_to_mb(torch.cuda.max_memory_reserved())

    return InferenceResult(
        raw_response=raw_response,
        inference_latency_ms=elapsed_ms,
        peak_vram_mb=peak_allocated,
        peak_vram_reserved_mb=peak_reserved,
    )
