"""Config loading and validation tests (SPEC.md 19).

These tests never download model weights and never need a GPU. Each test copies
the real repository configs into a temporary directory and mutates one value, so
the committed configs are exercised as well as the failure paths.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any, Callable

import pytest
import yaml

from src import config

REPO_ROOT = Path(__file__).resolve().parents[1]


# --- Helpers ---------------------------------------------------------------


def _read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _patch_yaml(path: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    data = _read_yaml(path)
    mutate(data)
    _write_yaml(path, data)


def _load_all(root: Path, **overrides: Any) -> config.AppConfig:
    kwargs: dict[str, Any] = {
        "model_config_path": root / "configs" / "model-8b.yaml",
        "input_config_path": root / "configs" / "input.yaml",
        "schema_path": root / "configs" / "schema.yaml",
        "prompt_path": root / "prompts" / "extraction-v1.txt",
        "dataset_config_path": root / "configs" / "dataset.yaml",
        "evaluation_config_path": root / "configs" / "evaluation.yaml",
        "web_config_path": root / "configs" / "web.yaml",
    }
    kwargs.update(overrides)
    return config.load_all(**kwargs)


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A writable copy of the committed configs, with the CWD pointed at it."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    shutil.copytree(REPO_ROOT / "prompts", tmp_path / "prompts")
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --- Committed configs load and cross-validate -----------------------------


def test_committed_configs_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    loaded = _load_all(REPO_ROOT)

    assert loaded.model.model.id == "Qwen/Qwen3-VL-8B-Instruct"
    assert loaded.model.model.dtype == "bfloat16"
    assert loaded.model.model.allow_cpu_offload is False
    assert loaded.model.model.quantization is None
    assert loaded.model.generation.do_sample is False
    assert loaded.input.allowed_extensions == (".png", ".jpg", ".jpeg", ".pdf")
    assert loaded.input.max_pdf_pages == 10
    assert loaded.input.pdf_render_dpi == 150
    assert loaded.schema.document_type == "synthetic_invoice"
    assert loaded.dataset is not None and loaded.dataset.split.test == 1.0
    assert loaded.evaluation is not None and loaded.evaluation.fuzzy_matching is False
    assert loaded.web is not None and loaded.web.host == "127.0.0.1"
    assert loaded.unknown_keys == ()


def test_comparison_model_config_differs_only_by_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SPEC.md 7: a 4B run must differ from 8B only by the model itself."""
    monkeypatch.chdir(REPO_ROOT)
    eight = config.load_model_config(REPO_ROOT / "configs" / "model-8b.yaml")
    four = config.load_model_config(REPO_ROOT / "configs" / "model-4b.yaml")

    assert four.model.id == "Qwen/Qwen3-VL-4B-Instruct"
    assert eight.image == four.image
    assert eight.generation == four.generation


def test_schema_fields_and_required_flags(sandbox: Path) -> None:
    schema = config.load_schema_config(sandbox / "configs" / "schema.yaml")

    assert schema.version == "synthetic-invoice-v1"
    assert schema.field_names == (
        "invoice_no",
        "date",
        "supplier",
        "currency",
        "total_amount",
        "reference_note",
    )
    total_amount = schema.field("total_amount")
    assert total_amount is not None and total_amount.type == "integer"
    reference_note = schema.field("reference_note")
    assert reference_note is not None and reference_note.required is False


def test_load_all_without_optional_configs(sandbox: Path) -> None:
    loaded = _load_all(
        sandbox,
        dataset_config_path=None,
        evaluation_config_path=None,
        web_config_path=None,
    )

    assert loaded.dataset is None
    assert loaded.evaluation is None
    assert loaded.web is None


# --- Prompt identity -------------------------------------------------------


def test_prompt_version_and_hash(sandbox: Path) -> None:
    path = sandbox / "prompts" / "extraction-v1.txt"
    prompt = config.load_prompt(path)

    assert prompt.version == "extraction-v1"
    assert prompt.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert prompt.text.count(config.PROMPT_PLACEHOLDER) == 1


def test_prompt_without_placeholder_is_rejected(sandbox: Path) -> None:
    path = sandbox / "prompts" / "extraction-v1.txt"
    path.write_text("Extract the fields.\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match="exactly once"):
        config.load_prompt(path)


def test_prompt_with_duplicate_placeholder_is_rejected(sandbox: Path) -> None:
    path = sandbox / "prompts" / "extraction-v1.txt"
    path.write_text(
        f"{config.PROMPT_PLACEHOLDER}\n{config.PROMPT_PLACEHOLDER}\n", encoding="utf-8"
    )

    with pytest.raises(config.ConfigError, match="found 2"):
        config.load_prompt(path)


def test_prompt_with_unknown_placeholder_is_rejected(sandbox: Path) -> None:
    path = sandbox / "prompts" / "extraction-v1.txt"
    path.write_text(
        f"{config.PROMPT_PLACEHOLDER} and {{{{DOCUMENT_TYPE}}}}\n", encoding="utf-8"
    )

    with pytest.raises(config.ConfigError, match="unknown placeholder"):
        config.load_prompt(path)


def test_missing_prompt_file_is_rejected(sandbox: Path) -> None:
    with pytest.raises(config.ConfigError, match="prompt file not found"):
        config.load_prompt(sandbox / "prompts" / "missing.txt")


# --- Forward compatibility (SPEC.md 2.4) -----------------------------------


def test_unknown_top_level_section_is_accepted(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    _patch_yaml(path, lambda data: data.update({"training": {"lora_rank": 16}}))

    loaded = config.load_model_config(path)

    assert loaded.model.id == "Qwen/Qwen3-VL-8B-Instruct"
    assert any("training" in entry for entry in loaded.unknown_keys)


def test_unknown_key_inside_known_section_is_accepted(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    _patch_yaml(path, lambda data: data["model"].update({"adapter_path": "x"}))

    loaded = config.load_model_config(path)

    assert any("model.adapter_path" in entry for entry in loaded.unknown_keys)


def test_unknown_keys_are_aggregated_by_load_all(sandbox: Path) -> None:
    _patch_yaml(
        sandbox / "configs" / "model-8b.yaml",
        lambda data: data["model"].update({"adapter_path": "x"}),
    )
    _patch_yaml(
        sandbox / "configs" / "web.yaml",
        lambda data: data["web"].update({"theme": "dark"}),
    )

    loaded = _load_all(sandbox)

    assert any("model.adapter_path" in entry for entry in loaded.unknown_keys)
    assert any("web.theme" in entry for entry in loaded.unknown_keys)


# --- Structural errors -----------------------------------------------------


def test_missing_required_key_is_reported(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    _patch_yaml(path, lambda data: data["model"].pop("dtype"))

    with pytest.raises(config.ConfigError, match="'model.dtype' is required"):
        config.load_model_config(path)


def test_all_errors_are_reported_together(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"

    def mutate(data: dict[str, Any]) -> None:
        data["model"].pop("dtype")
        data["generation"].pop("max_new_tokens")

    _patch_yaml(path, mutate)

    with pytest.raises(config.ConfigError) as excinfo:
        config.load_model_config(path)

    message = str(excinfo.value)
    assert "'model.dtype' is required" in message
    assert "'generation.max_new_tokens' is required" in message


def test_wrong_type_is_reported(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    _patch_yaml(path, lambda data: data["generation"].update({"max_new_tokens": "1024"}))

    with pytest.raises(config.ConfigError, match="must be an integer, got str"):
        config.load_model_config(path)


def test_boolean_is_not_accepted_as_integer(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    _patch_yaml(path, lambda data: data["generation"].update({"max_new_tokens": True}))

    with pytest.raises(config.ConfigError, match="must be an integer, got bool"):
        config.load_model_config(path)


def test_value_outside_choices_is_reported(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    _patch_yaml(path, lambda data: data["model"].update({"dtype": "int4"}))

    with pytest.raises(config.ConfigError, match="must be one of"):
        config.load_model_config(path)


def test_missing_config_file_is_reported(sandbox: Path) -> None:
    with pytest.raises(config.ConfigError, match="config file not found"):
        config.load_model_config(sandbox / "configs" / "model-70b.yaml")


def test_invalid_yaml_is_reported(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    path.write_text("model: [unclosed\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match="is not valid YAML"):
        config.load_model_config(path)


def test_non_mapping_yaml_is_reported(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match="top level must be a mapping"):
        config.load_model_config(path)


def test_empty_yaml_is_reported(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    path.write_text("", encoding="utf-8")

    with pytest.raises(config.ConfigError, match="is empty"):
        config.load_model_config(path)


# --- Model section rules ---------------------------------------------------


def test_quantization_must_be_null_in_phase_1(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    _patch_yaml(path, lambda data: data["model"].update({"quantization": "4bit"}))

    with pytest.raises(config.ConfigError, match="must be null in Phase 1"):
        config.load_model_config(path)


def test_min_pixels_above_max_pixels_is_rejected(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"
    _patch_yaml(path, lambda data: data["image"].update({"min_pixels": 8_388_608}))

    with pytest.raises(config.ConfigError, match="must be <="):
        config.load_model_config(path)


def test_null_pixel_bounds_are_allowed(sandbox: Path) -> None:
    path = sandbox / "configs" / "model-8b.yaml"

    def mutate(data: dict[str, Any]) -> None:
        data["image"]["min_pixels"] = None
        data["image"]["max_pixels"] = None

    _patch_yaml(path, mutate)
    loaded = config.load_model_config(path)

    assert loaded.image.min_pixels is None
    assert loaded.image.max_pixels is None


# --- Input contract --------------------------------------------------------


def test_pdf_page_limit_must_be_positive(sandbox: Path) -> None:
    path = sandbox / "configs" / "input.yaml"
    _patch_yaml(path, lambda data: data["input"].update({"max_pdf_pages": 0}))

    with pytest.raises(config.ConfigError, match="'input.max_pdf_pages' must be >="):
        config.load_input_config(path)


def test_pdf_render_dpi_must_be_sane(sandbox: Path) -> None:
    """A wild dpi would blow past the decode-pixel guard on every page."""
    path = sandbox / "configs" / "input.yaml"
    _patch_yaml(path, lambda data: data["input"].update({"pdf_render_dpi": 5000}))

    with pytest.raises(config.ConfigError, match="'input.pdf_render_dpi' must be <="):
        config.load_input_config(path)


def test_allowed_extensions_must_include_the_dot(sandbox: Path) -> None:
    path = sandbox / "configs" / "input.yaml"
    _patch_yaml(path, lambda data: data["input"].update({"allowed_extensions": ["png"]}))

    with pytest.raises(config.ConfigError, match="must start with"):
        config.load_input_config(path)


def test_allowed_extensions_must_be_lowercase(sandbox: Path) -> None:
    path = sandbox / "configs" / "input.yaml"
    _patch_yaml(
        path, lambda data: data["input"].update({"allowed_extensions": [".PNG"]})
    )

    with pytest.raises(config.ConfigError, match="must be lowercase"):
        config.load_input_config(path)


def test_max_file_bytes_is_derived_from_megabytes(sandbox: Path) -> None:
    loaded = config.load_input_config(sandbox / "configs" / "input.yaml")

    assert loaded.max_file_bytes == 10 * 1024 * 1024


def test_inference_pixel_cap_above_decode_cap_is_rejected(sandbox: Path) -> None:
    """SPEC.md 8: the inference cap can never exceed the decode guard."""
    _patch_yaml(
        sandbox / "configs" / "input.yaml",
        lambda data: data["input"].update({"max_decode_pixels": 1_000_000}),
    )

    with pytest.raises(config.ConfigError, match="max_decode_pixels"):
        _load_all(sandbox)


# --- Web config (SPEC.md 11) -----------------------------------------------


def test_web_host_must_be_loopback(sandbox: Path) -> None:
    path = sandbox / "configs" / "web.yaml"
    _patch_yaml(path, lambda data: data["web"].update({"host": "0.0.0.0"}))

    with pytest.raises(config.ConfigError, match="'web.host' must be"):
        config.load_web_config(path)


def test_web_share_must_be_false(sandbox: Path) -> None:
    path = sandbox / "configs" / "web.yaml"
    _patch_yaml(path, lambda data: data["web"].update({"share": True}))

    with pytest.raises(config.ConfigError, match="'web.share' must be"):
        config.load_web_config(path)


def test_web_event_concurrency_must_be_one(sandbox: Path) -> None:
    path = sandbox / "configs" / "web.yaml"
    _patch_yaml(path, lambda data: data["web"].update({"event_concurrency": 4}))

    with pytest.raises(config.ConfigError, match="'web.event_concurrency' must be"):
        config.load_web_config(path)


def test_web_port_must_be_in_range(sandbox: Path) -> None:
    path = sandbox / "configs" / "web.yaml"
    _patch_yaml(path, lambda data: data["web"].update({"port": 70000}))

    with pytest.raises(config.ConfigError, match="'web.port' must be <="):
        config.load_web_config(path)


# --- Dataset config (SPEC.md 5) --------------------------------------------


def test_split_ratios_must_sum_to_one(sandbox: Path) -> None:
    path = sandbox / "configs" / "dataset.yaml"
    _patch_yaml(path, lambda data: data["split"].update({"test": 0.5}))

    with pytest.raises(config.ConfigError, match="must sum to 1.0"):
        config.load_dataset_config(path)


def test_variation_range_must_be_ordered(sandbox: Path) -> None:
    path = sandbox / "configs" / "dataset.yaml"
    _patch_yaml(
        path,
        lambda data: data["generator"]["variations"].update({"jpeg_quality": [95, 70]}),
    )

    with pytest.raises(config.ConfigError, match=r"must be ordered \[low, high\]"):
        config.load_dataset_config(path)


def test_probability_above_one_is_rejected(sandbox: Path) -> None:
    path = sandbox / "configs" / "dataset.yaml"
    _patch_yaml(
        path,
        lambda data: data["generator"]["variations"].update(
            {"shadow_probability": 1.5}
        ),
    )

    with pytest.raises(config.ConfigError, match="must be <= 1.0"):
        config.load_dataset_config(path)


def test_font_size_range_must_be_ordered(sandbox: Path) -> None:
    path = sandbox / "configs" / "dataset.yaml"
    _patch_yaml(path, lambda data: data["generator"]["font"].update({"min_size": 40}))

    with pytest.raises(config.ConfigError, match="font.min_size"):
        config.load_dataset_config(path)


def test_dataset_document_type_must_match_schema(sandbox: Path) -> None:
    _patch_yaml(
        sandbox / "configs" / "dataset.yaml",
        lambda data: data["generator"].update({"document_type": "synthetic_receipt"}),
    )

    with pytest.raises(config.ConfigError, match="does not match"):
        _load_all(sandbox)


def test_dataset_pointing_at_a_different_schema_is_rejected(sandbox: Path) -> None:
    other = sandbox / "configs" / "schema-other.yaml"
    shutil.copy(sandbox / "configs" / "schema.yaml", other)
    _patch_yaml(other, lambda data: data["fields"].pop("reference_note"))
    _patch_yaml(
        sandbox / "configs" / "dataset.yaml",
        lambda data: data["generator"].update(
            {"schema_path": "configs/schema-other.yaml"}
        ),
    )

    with pytest.raises(config.ConfigError, match="must use one schema"):
        _load_all(sandbox)


def test_an_identical_schema_at_another_path_is_accepted(sandbox: Path) -> None:
    """A copied config tree must still validate (run snapshots, fixtures)."""
    other = sandbox / "configs" / "schema-copy.yaml"
    shutil.copy(sandbox / "configs" / "schema.yaml", other)
    _patch_yaml(
        sandbox / "configs" / "dataset.yaml",
        lambda data: data["generator"].update({"schema_path": "configs/schema-copy.yaml"}),
    )

    assert _load_all(sandbox).dataset is not None


def test_a_schema_path_pointing_nowhere_is_rejected(sandbox: Path) -> None:
    _patch_yaml(
        sandbox / "configs" / "dataset.yaml",
        lambda data: data["generator"].update({"schema_path": "configs/absent.yaml"}),
    )

    with pytest.raises(config.ConfigError, match="does not point at a file"):
        _load_all(sandbox)


# --- Evaluation config (SPEC.md 12) ----------------------------------------


def test_normalization_field_must_exist_in_schema(sandbox: Path) -> None:
    _patch_yaml(
        sandbox / "configs" / "evaluation.yaml",
        lambda data: data["normalization"]["fields"].update(
            {"tax_amount": [{"name": "strip"}]}
        ),
    )

    with pytest.raises(config.ConfigError, match="is not a field in"):
        _load_all(sandbox)


def test_unknown_normalization_rule_is_rejected(sandbox: Path) -> None:
    path = sandbox / "configs" / "evaluation.yaml"
    _patch_yaml(
        path, lambda data: data["normalization"]["default"].append({"name": "titlecase"})
    )

    with pytest.raises(config.ConfigError, match="must be one of"):
        config.load_evaluation_config(path)


def test_to_integer_requires_an_integer_field(sandbox: Path) -> None:
    _patch_yaml(
        sandbox / "configs" / "evaluation.yaml",
        lambda data: data["normalization"]["fields"].update(
            {"supplier": [{"name": "to_integer"}]}
        ),
    )

    with pytest.raises(config.ConfigError, match="declares that field as 'string'"):
        _load_all(sandbox)


def test_date_to_iso_requires_input_formats(sandbox: Path) -> None:
    path = sandbox / "configs" / "evaluation.yaml"
    _patch_yaml(
        path,
        lambda data: data["normalization"]["fields"].update(
            {"date": [{"name": "date_to_iso"}]}
        ),
    )

    with pytest.raises(config.ConfigError, match=r"input_formats' is required"):
        config.load_evaluation_config(path)


def test_on_error_is_rejected_for_rules_that_ignore_it(sandbox: Path) -> None:
    path = sandbox / "configs" / "evaluation.yaml"
    _patch_yaml(
        path,
        lambda data: data["normalization"]["default"].append(
            {"name": "uppercase", "on_error": "keep_original"}
        ),
    )

    with pytest.raises(config.ConfigError, match="is not supported by rule"):
        config.load_evaluation_config(path)


def test_fuzzy_matching_must_stay_disabled(sandbox: Path) -> None:
    path = sandbox / "configs" / "evaluation.yaml"
    _patch_yaml(path, lambda data: data["metrics"].update({"fuzzy_matching": True}))

    with pytest.raises(config.ConfigError, match="must stay disabled"):
        config.load_evaluation_config(path)


def test_unsupported_p95_method_is_rejected(sandbox: Path) -> None:
    path = sandbox / "configs" / "evaluation.yaml"
    _patch_yaml(path, lambda data: data["metrics"].update({"p95_method": "linear"}))

    with pytest.raises(config.ConfigError, match="must be one of"):
        config.load_evaluation_config(path)


def test_cost_per_document_may_be_null_or_a_number(sandbox: Path) -> None:
    path = sandbox / "configs" / "evaluation.yaml"
    assert config.load_evaluation_config(path).estimated_cost_per_document is None

    _patch_yaml(
        path, lambda data: data["metrics"].update({"estimated_cost_per_document": 0.02})
    )
    assert config.load_evaluation_config(path).estimated_cost_per_document == 0.02


def test_normalization_rules_keep_declared_order(sandbox: Path) -> None:
    loaded = config.load_evaluation_config(sandbox / "configs" / "evaluation.yaml")

    assert [rule.name for rule in loaded.default_rules] == [
        "strip",
        "collapse_whitespace",
    ]
    assert [rule.name for rule in loaded.field_rules["total_amount"]] == [
        "strip_currency_symbols",
        "remove_group_separators",
        "to_integer",
    ]


# --- Hashing ---------------------------------------------------------------


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "sample.bin"
    payload = b"synthetic test data"
    path.write_bytes(payload)

    assert config.sha256_file(path) == hashlib.sha256(payload).hexdigest()


def test_prompt_file_has_no_carriage_returns() -> None:
    """The prompt hash is byte based, so CRLF would make it OS dependent.

    .gitattributes forces LF on checkout; this guards the committed bytes.
    """
    raw = (REPO_ROOT / "prompts" / "extraction-v1.txt").read_bytes()

    assert b"\r" not in raw


def test_committed_yaml_configs_have_no_carriage_returns() -> None:
    """Config snapshots are hashed the same way as the prompt (SPEC.md 13)."""
    offenders = [
        path.name
        for path in sorted((REPO_ROOT / "configs").glob("*.yaml"))
        if b"\r" in path.read_bytes()
    ]

    assert offenders == []


# --- Field specification typed at request time -----------------------------


def test_a_bare_name_is_a_required_string() -> None:
    spec = config.parse_field_spec("invoice_no")

    assert [(f.name, f.type, f.required) for f in spec.fields] == [
        ("invoice_no", "string", True)
    ]


def test_types_and_optionality_are_read() -> None:
    spec = config.parse_field_spec(
        "total_amount: number\nline_count: integer\nnote: string, optional\npaid: boolean"
    )

    assert [(f.name, f.type, f.required) for f in spec.fields] == [
        ("total_amount", "number", True),
        ("line_count", "integer", True),
        ("note", "string", False),
        ("paid", "boolean", True),
    ]


def test_blank_lines_and_comments_are_ignored() -> None:
    spec = config.parse_field_spec("# what to pull\n\ninvoice_no\n\n  # trailing\n")

    assert spec.field_names == ("invoice_no",)


def test_an_unusable_field_name_is_rejected() -> None:
    with pytest.raises(config.FieldSpecError, match="not a usable field name"):
        config.parse_field_spec("Invoice No")


def test_a_repeated_field_is_rejected() -> None:
    with pytest.raises(config.FieldSpecError, match="more than once"):
        config.parse_field_spec("invoice_no\ninvoice_no")


def test_an_unknown_type_is_rejected() -> None:
    with pytest.raises(config.FieldSpecError, match="not understood"):
        config.parse_field_spec("total: money")


def test_an_empty_list_is_rejected() -> None:
    with pytest.raises(config.FieldSpecError, match="at least one field"):
        config.parse_field_spec("   \n\n")


def test_every_bad_line_is_reported_at_once() -> None:
    with pytest.raises(config.FieldSpecError) as excinfo:
        config.parse_field_spec("Invoice No\ntotal: money")

    message = str(excinfo.value)
    assert "not a usable field name" in message
    assert "not understood" in message


def test_too_many_fields_is_rejected() -> None:
    listing = "\n".join(f"field_{index}" for index in range(config.MAX_SPEC_FIELDS + 1))

    with pytest.raises(config.FieldSpecError, match="exceeds the limit"):
        config.parse_field_spec(listing)


def test_an_overlong_instruction_is_rejected() -> None:
    with pytest.raises(config.FieldSpecError, match="the limit is"):
        config.parse_field_spec(
            "invoice_no", instruction="x" * (config.MAX_INSTRUCTION_CHARS + 1)
        )


def test_the_same_request_always_gets_the_same_identity() -> None:
    """Two runs are only comparable when this value matches."""
    first = config.parse_field_spec("invoice_no\ntotal_amount: number", instruction="a")
    second = config.parse_field_spec("invoice_no\ntotal_amount: number", instruction="a")

    assert first.version == second.version
    assert first.version.startswith("request:")


def test_a_different_instruction_changes_the_identity() -> None:
    """The model is being asked something else, so the result is not the same."""
    base = config.parse_field_spec("invoice_no", instruction="a")
    other = config.parse_field_spec("invoice_no", instruction="b")

    assert base.version != other.version


def test_a_different_field_list_changes_the_identity() -> None:
    assert (
        config.parse_field_spec("invoice_no").version
        != config.parse_field_spec("invoice_no\ndate").version
    )


def test_a_saved_schema_becomes_the_same_runtime_shape(sandbox: Path) -> None:
    spec = config.load_schema_config(sandbox / "configs" / "schema.yaml").to_field_spec()

    assert spec.version == "synthetic-invoice-v1"
    assert spec.source == "file:schema.yaml"
    assert spec.field_names == (
        "invoice_no", "date", "supplier", "currency", "total_amount", "reference_note",
    )


def test_a_spec_round_trips_through_its_text_form(sandbox: Path) -> None:
    """What the UI prefills must parse back to the same fields."""
    saved = config.load_schema_config(sandbox / "configs" / "schema.yaml").to_field_spec()

    reparsed = config.parse_field_spec(config.field_spec_to_text(saved))

    assert [(f.name, f.type, f.required) for f in reparsed.fields] == [
        (f.name, f.type, f.required) for f in saved.fields
    ]


def test_replacing_the_instruction_keeps_the_fields(sandbox: Path) -> None:
    saved = config.load_schema_config(sandbox / "configs" / "schema.yaml").to_field_spec()

    updated = config.replace_instruction(saved, "The total is on the last page.")

    assert updated.fields == saved.fields
    assert updated.instruction == "The total is on the last page."
    assert updated.version != saved.version


# --- Prompt templates with an instruction slot -----------------------------


def test_the_v2_prompt_accepts_an_instruction() -> None:
    prompt = config.load_prompt(REPO_ROOT / "prompts" / "extraction-v2.txt")

    assert prompt.accepts_instruction is True


def test_the_v1_prompt_has_no_instruction_slot() -> None:
    prompt = config.load_prompt(REPO_ROOT / "prompts" / "extraction-v1.txt")

    assert prompt.accepts_instruction is False


def test_a_repeated_instruction_slot_is_rejected(sandbox: Path) -> None:
    path = sandbox / "prompts" / "extraction-v1.txt"
    path.write_text(
        f"{config.PROMPT_PLACEHOLDER}\n{config.INSTRUCTION_PLACEHOLDER}\n"
        f"{config.INSTRUCTION_PLACEHOLDER}\n",
        encoding="utf-8",
    )

    with pytest.raises(config.ConfigError, match="at most once"):
        config.load_prompt(path)


# --- The [rows] section (SPEC.md 9) ----------------------------------------


def spec_text(*lines: str) -> str:
    return "\n".join(lines)


def test_fields_above_the_section_are_document_fields() -> None:
    spec = config.parse_field_spec(
        spec_text("invoice_no", "total: number", "[rows]", "line_no", "qty: integer")
    )

    assert spec.field_names == ("invoice_no", "total")
    assert spec.row_names == ("line_no", "qty")
    assert spec.has_rows is True


def test_a_spec_without_the_section_has_no_rows() -> None:
    spec = config.parse_field_spec("invoice_no")

    assert spec.rows == ()
    assert spec.has_rows is False


def test_the_same_name_may_appear_in_both_groups() -> None:
    """A document total and a row total are different questions."""
    spec = config.parse_field_spec(spec_text("total: number", "[rows]", "total: number"))

    assert spec.field_names == ("total",)
    assert spec.row_names == ("total",)


def test_moving_a_field_into_rows_changes_the_identity() -> None:
    """Two results are only comparable when the identity matches (SPEC.md 9)."""
    flat = config.parse_field_spec(spec_text("line_no", "qty: number"))
    grouped = config.parse_field_spec(spec_text("[rows]", "line_no", "qty: number"))

    assert flat.sha256 != grouped.sha256


def test_a_field_named_rows_is_refused() -> None:
    """It would collide with the array the model returns."""
    with pytest.raises(config.FieldSpecError, match="reserved"):
        config.parse_field_spec(spec_text("rows", "invoice_no"))


def test_an_empty_section_is_refused() -> None:
    with pytest.raises(config.FieldSpecError, match="no fields under it"):
        config.parse_field_spec(spec_text("invoice_no", "[rows]"))


def test_the_section_may_not_be_repeated() -> None:
    with pytest.raises(config.FieldSpecError, match="given twice"):
        config.parse_field_spec(
            spec_text("invoice_no", "[rows]", "line_no", "[rows]", "qty")
        )


def test_only_row_fields_may_be_given() -> None:
    """A table with no document fields is a legitimate request."""
    spec = config.parse_field_spec(spec_text("[rows]", "line_no"))

    assert spec.fields == ()
    assert spec.row_names == ("line_no",)


def test_too_many_row_fields_are_refused() -> None:
    columns = [f"c{index}" for index in range(config.MAX_SPEC_ROWS + 1)]
    with pytest.raises(config.FieldSpecError, match="row fields exceeds"):
        config.parse_field_spec(spec_text("[rows]", *columns))
