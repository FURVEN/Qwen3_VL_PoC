"""Guard against GPU-only tests drifting from the API (SPEC.md 19).

Tests marked ``gpu`` never run on the development machine, so a signature change
can leave them broken and nobody finds out until GPU time is being spent. This
reads those tests without executing them and checks every call they make into
this project against the real signature.

It catches exactly the failure that motivated it: a keyword-only argument being
renamed, so the call still parses but would raise at run time.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest

from src import config, extraction, inference, model_loader, output_parser, web_app

REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_TESTS = REPO_ROOT / "tests" / "test_gpu_smoke.py"

# Only calls into this project are checked; everything else is somebody's else
# API and not ours to police.
OUR_MODULES: dict[str, Any] = {
    "config": config,
    "extraction": extraction,
    "inference": inference,
    "model_loader": model_loader,
    "output_parser": output_parser,
    "web_app": web_app,
}


def _calls(source: str) -> list[tuple[str, str, list[str], int]]:
    """Every ``module.function(...)`` call, with the keywords it passes."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or not isinstance(func.value, ast.Name):
            continue
        module = func.value.id
        if module not in OUR_MODULES:
            continue
        keywords = [kw.arg for kw in node.keywords if kw.arg is not None]
        found.append((module, func.attr, keywords, node.lineno))
    return found


@pytest.fixture(scope="module")
def gpu_calls() -> list[tuple[str, str, list[str], int]]:
    calls = _calls(GPU_TESTS.read_text(encoding="utf-8"))
    assert calls, "no calls found; has the GPU smoke test moved?"
    return calls


def test_every_function_the_gpu_tests_call_still_exists(gpu_calls) -> None:
    missing = [
        f"{GPU_TESTS.name}:{line} {module}.{name}"
        for module, name, _, line in gpu_calls
        if not hasattr(OUR_MODULES[module], name)
    ]

    assert missing == [], f"the GPU tests call functions that no longer exist: {missing}"


def test_the_gpu_tests_pass_only_keywords_that_exist(gpu_calls) -> None:
    """A renamed keyword would raise on the pod, not here, without this."""
    problems: list[str] = []
    for module, name, keywords, line in gpu_calls:
        target = getattr(OUR_MODULES[module], name, None)
        if target is None or not callable(target):
            continue
        signature = inspect.signature(target)
        accepts_extra = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        if accepts_extra:
            continue
        unknown = [key for key in keywords if key not in signature.parameters]
        if unknown:
            problems.append(
                f"{GPU_TESTS.name}:{line} {module}.{name}() does not accept {unknown}"
            )

    assert problems == [], "\n".join(problems)


def test_the_gpu_tests_supply_every_required_keyword(gpu_calls) -> None:
    """The check that catches a keyword-only argument being renamed."""
    problems: list[str] = []
    for module, name, keywords, line in gpu_calls:
        target = getattr(OUR_MODULES[module], name, None)
        if target is None or not callable(target):
            continue
        required = {
            parameter.name
            for parameter in inspect.signature(target).parameters.values()
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY
            and parameter.default is inspect.Parameter.empty
        }
        absent = sorted(required - set(keywords))
        if absent:
            problems.append(
                f"{GPU_TESTS.name}:{line} {module}.{name}() needs {absent}"
            )

    assert problems == [], "\n".join(problems)


def test_the_gpu_tests_use_a_prompt_that_exists() -> None:
    """A renamed prompt file would only surface on the pod."""
    import re

    source = GPU_TESTS.read_text(encoding="utf-8")
    referenced = sorted(set(re.findall(r"\"(extraction-[\w.-]+\.txt)\"", source)))

    assert referenced, "the GPU tests no longer name a prompt file"
    for name in referenced:
        assert (REPO_ROOT / "prompts" / name).is_file(), f"prompts/{name} is missing"
