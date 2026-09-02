"""Inference helper tests (SPEC.md 19).

``run_inference`` needs a GPU and weights and is covered by the GPU smoke test.
The message shape and the token trimming decide what the parser eventually
sees, so they are pinned here.
"""

from __future__ import annotations

import pytest

from src import inference


# --- Message construction (SPEC.md 9) --------------------------------------


def test_messages_are_one_user_turn_with_one_image_and_one_text() -> None:
    messages = inference.build_messages("Extract the fields.", image="<image>")

    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert [part["type"] for part in content] == ["image", "text"]
    assert content[0]["image"] == "<image>"
    assert content[1]["text"] == "Extract the fields."


def test_no_system_turn_is_added() -> None:
    """This project adds no system prompt; only the chat template may."""
    messages = inference.build_messages("prompt", image=object())

    assert all(message["role"] != "system" for message in messages)


# --- Token trimming --------------------------------------------------------


def test_the_echoed_prompt_is_dropped() -> None:
    assert inference.trim_generated_tokens(3, [10, 11, 12, 20, 21]) == [20, 21]


def test_an_empty_generation_trims_to_nothing() -> None:
    assert inference.trim_generated_tokens(3, [10, 11, 12]) == []


def test_a_prompt_longer_than_the_output_is_an_error() -> None:
    """Silently returning the whole row would leak the schema into the response."""
    with pytest.raises(inference.InferenceError, match="exceeds the generated"):
        inference.trim_generated_tokens(5, [1, 2, 3])


def test_a_negative_prompt_length_is_an_error() -> None:
    with pytest.raises(inference.InferenceError, match="cannot be negative"):
        inference.trim_generated_tokens(-1, [1, 2, 3])


# --- Memory conversion -----------------------------------------------------


def test_bytes_convert_to_whole_megabytes() -> None:
    assert inference.bytes_to_mb(18_874_368) == 18
    assert inference.bytes_to_mb(0) == 0


def test_absent_memory_stays_absent() -> None:
    """CPU runs report no VRAM rather than a misleading zero."""
    assert inference.bytes_to_mb(None) is None
