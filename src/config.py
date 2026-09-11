"""YAML config loading, validation and cross-config consistency checks.

Scope (SPEC.md 15, Step 1). This module owns every rule about what a valid
config file looks like. It does not load models, read images, run inference or
touch run artifacts.

Validation policy
-----------------
Required keys are strictly validated: a missing key, a wrong type or an
out-of-range value fails the load. Unknown top-level sections and unknown keys
inside a known section are accepted and ignored, so that Phase 2 can add keys
(for example LoRA adapter settings under ``model``) without breaking Phase 1
loaders (SPEC.md 2.4, SPEC.md 7). Unknown names are still reported through
``AppConfig.unknown_keys`` so a typo stays visible instead of silent.

All problems found in one load are reported together in a single
``ConfigError`` rather than one at a time.

Relative paths inside a config file (for example ``generator.schema_path``)
resolve against the current working directory, which is the repository root for
every command in SPEC.md 21.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import yaml

__all__ = [
    "ConfigError",
    "SchemaField",
    "SchemaConfig",
    "FieldSpec",
    "FieldSpecError",
    "parse_field_spec",
    "field_spec_to_text",
    "replace_instruction",
    "PromptFile",
    "ModelSection",
    "ImageSection",
    "GenerationSection",
    "ModelConfig",
    "InputConfig",
    "FontSettings",
    "WatermarkSettings",
    "VariationRanges",
    "GeneratorSettings",
    "SplitRatios",
    "PrivacyScanSettings",
    "DatasetConfig",
    "NormalizationRule",
    "EvaluationConfig",
    "WebConfig",
    "AppConfig",
    "INSTRUCTION_PLACEHOLDER",
    "ROWS_PLACEHOLDER",
    "ROWS_SECTION",
    "ROWS_KEY",
    "find_placeholders",
    "sha256_file",
    "load_model_config",
    "load_input_config",
    "load_schema_config",
    "load_prompt",
    "load_dataset_config",
    "load_evaluation_config",
    "load_web_config",
    "load_all",
]


# --- Accepted values -------------------------------------------------------
# These sets exist because each value maps to a code path that must be
# implemented. A value outside the set would be silently ignored otherwise.

SCHEMA_FIELD_TYPES: Final[frozenset[str]] = frozenset(
    {"string", "integer", "number", "boolean"}
)
MODEL_DTYPES: Final[frozenset[str]] = frozenset({"bfloat16", "float16", "float32"})
MODEL_DEVICES: Final[frozenset[str]] = frozenset({"cuda", "cpu"})
ATTN_IMPLEMENTATIONS: Final[frozenset[str]] = frozenset(
    {"sdpa", "eager", "flash_attention_2"}
)
SPLIT_NAMES: Final[tuple[str, ...]] = ("train", "validation", "test")

# SPEC.md 12 fixes the initial normalization vocabulary. Step 7 implements each
# of these; an unknown name would normalize nothing and silently inflate scores.
NORMALIZATION_RULES: Final[frozenset[str]] = frozenset(
    {
        "strip",
        "collapse_whitespace",
        "date_to_iso",
        "uppercase",
        "strip_currency_symbols",
        "remove_group_separators",
        "to_integer",
    }
)
RULES_REQUIRING_INPUT_FORMATS: Final[frozenset[str]] = frozenset({"date_to_iso"})
RULES_ACCEPTING_ON_ERROR: Final[frozenset[str]] = frozenset({"date_to_iso", "to_integer"})
ON_ERROR_MODES: Final[frozenset[str]] = frozenset({"keep_original"})
RULES_REQUIRING_INTEGER_FIELD: Final[frozenset[str]] = frozenset({"to_integer"})
P95_METHODS: Final[frozenset[str]] = frozenset({"nearest_rank"})

# SPEC.md 11: the Phase 1 UI has no authentication, so these are the only
# accepted values rather than defaults.
WEB_REQUIRED_HOST: Final[str] = "127.0.0.1"
WEB_REQUIRED_SHARE: Final[bool] = False
WEB_REQUIRED_EVENT_CONCURRENCY: Final[int] = 1

PROMPT_PLACEHOLDER: Final[str] = "{{SCHEMA_FIELDS_JSON}}"
# Optional. Present when the prompt accepts a per-request instruction.
INSTRUCTION_PLACEHOLDER: Final[str] = "{{EXTRA_INSTRUCTION}}"
# Optional. Present when the prompt can ask for a repeating group (SPEC.md 9).
ROWS_PLACEHOLDER: Final[str] = "{{SCHEMA_ROWS_JSON}}"
_PLACEHOLDER_PATTERN: Final[re.Pattern[str]] = re.compile(r"\{\{[^{}]*\}\}")

_SPLIT_SUM_TOLERANCE: Final[float] = 1e-9


class ConfigError(Exception):
    """A config file is missing, malformed or inconsistent with another file."""


# --- Loaded config shapes --------------------------------------------------


@dataclass(frozen=True)
class SchemaField:
    """One extraction field. ``required`` drives document_accuracy only."""

    name: str
    type: str
    required: bool


@dataclass(frozen=True)
class SchemaConfig:
    path: Path
    version: str
    document_type: str
    fields: tuple[SchemaField, ...]
    instruction: str = ""
    unknown_keys: tuple[str, ...] = ()

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(field.name for field in self.fields)

    def field(self, name: str) -> SchemaField | None:
        for candidate in self.fields:
            if candidate.name == name:
                return candidate
        return None

    def to_field_spec(self) -> "FieldSpec":
        """The runtime form, so a saved file and a typed list are the same thing."""
        return FieldSpec(
            fields=self.fields,
            document_type=self.document_type,
            version=self.version,
            instruction=self.instruction,
            sha256=_spec_identity(self.fields, self.document_type, self.instruction),
            source=f"file:{self.path.name}",
        )


class FieldSpecError(Exception):
    """A field specification typed by a user could not be understood."""


@dataclass(frozen=True)
class FieldSpec:
    """What to extract from one document, decided at request time.

    This is the runtime form of the schema. It comes either from a saved YAML
    file or from what a user typed into the UI, and from here down the pipeline
    does not care which: the prompt is rendered from it and the response is
    validated against it.

    ``version`` identifies the spec in the response and in run metadata. A saved
    file supplies its own; a typed spec gets ``request:<hash>`` so two identical
    specs always carry the same id and two different ones never collide.
    """

    fields: tuple[SchemaField, ...]
    document_type: str
    version: str
    instruction: str
    sha256: str
    source: str
    rows: tuple[SchemaField, ...] = ()

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(field.name for field in self.fields)

    @property
    def row_names(self) -> tuple[str, ...]:
        return tuple(field.name for field in self.rows)

    @property
    def has_rows(self) -> bool:
        """Whether the document carries a repeating group, such as line items.

        A document field holds one value; a row field holds one value *per
        row*. They are separate groups because merging differs: a header value
        repeated on every page is taken once, while rows from each page are
        appended (SPEC.md 10).
        """
        return bool(self.rows)

    def field(self, name: str) -> SchemaField | None:
        for candidate in self.fields:
            if candidate.name == name:
                return candidate
        return None

    def row_field(self, name: str) -> SchemaField | None:
        for candidate in self.rows:
            if candidate.name == name:
                return candidate
        return None


_FIELD_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")
_REQUIRED_WORDS: Final[frozenset[str]] = frozenset({"required"})
_OPTIONAL_WORDS: Final[frozenset[str]] = frozenset({"optional"})

DEFAULT_FIELD_TYPE: Final[str] = "string"
MAX_SPEC_FIELDS: Final[int] = 40
MAX_INSTRUCTION_CHARS: Final[int] = 2000
MAX_SPEC_ROWS: Final[int] = 20

# The line that opens the repeating group, and the key the model returns it
# under. A document field may not be called ROWS_KEY or the two would collide
# in the one object the model writes.
ROWS_SECTION: Final[str] = "[rows]"
ROWS_KEY: Final[str] = "rows"
_NEWLINE: Final[str] = chr(10)


def _spec_identity(
    fields: Sequence[SchemaField],
    document_type: str,
    instruction: str,
    rows: Sequence[SchemaField] = (),
) -> str:
    """A stable hash over everything that changes what the model is asked.

    Rows are appended under their own heading rather than mixed in, so moving a
    field between the document group and the row group changes the identity: it
    is a different question even when the names are the same.
    """
    payload = "\n".join(
        f"{field.name}:{field.type}:{field.required}" for field in fields
    )
    material = f"{document_type}\n{payload}\n{instruction.strip()}"
    if rows:
        row_payload = _NEWLINE.join(
            f"{field.name}:{field.type}:{field.required}" for field in rows
        )
        material = f"{material}{_NEWLINE}{ROWS_SECTION}{_NEWLINE}{row_payload}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def parse_field_spec(
    text: str,
    *,
    document_type: str = "document",
    instruction: str = "",
    source: str = "request",
) -> FieldSpec:
    """Turn a typed field list into a spec.

    One field per line. ``#`` starts a comment and blank lines are ignored::

        invoice_no
        invoice_date
        total_amount: number
        sales_order_no: string, optional

    A bare name is a string. ``optional`` and ``required`` are still accepted
    for saved specifications, but they do not change what the model is asked:
    every field may come back ``null`` regardless, and the flag only affects
    document_accuracy at evaluation time.

    Everything is reported at once so a user fixing a list does not have to
    resubmit for each mistake.
    """
    if len(instruction) > MAX_INSTRUCTION_CHARS:
        raise FieldSpecError(
            f"the extra instruction is {len(instruction)} characters; the limit "
            f"is {MAX_INSTRUCTION_CHARS}"
        )

    errors: list[str] = []
    fields: list[SchemaField] = []
    rows: list[SchemaField] = []
    seen: set[str] = set()
    in_rows = False

    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue

        if line.lower() == ROWS_SECTION:
            if in_rows:
                errors.append(f"line {number}: {ROWS_SECTION} is given twice")
            in_rows = True
            seen = set()
            continue

        target = rows if in_rows else fields
        name, _, remainder = line.partition(":")
        name = name.strip()
        parts = [part.strip().lower() for part in remainder.split(",") if part.strip()]

        if not _FIELD_NAME_PATTERN.match(name):
            errors.append(
                f"line {number}: {name!r} is not a usable field name; use lower "
                "case letters, digits and underscores, starting with a letter"
            )
            continue
        if name in seen:
            errors.append(f"line {number}: {name!r} is listed more than once")
            continue
        if not in_rows and name == ROWS_KEY:
            errors.append(
                f"line {number}: {ROWS_KEY!r} is reserved for the repeating group; "
                "rename the field or list it under " + ROWS_SECTION
            )
            continue
        seen.add(name)

        field_type = DEFAULT_FIELD_TYPE
        required = True
        for part in parts:
            if part in SCHEMA_FIELD_TYPES:
                field_type = part
            elif part in _OPTIONAL_WORDS:
                required = False
            elif part in _REQUIRED_WORDS:
                required = True
            else:
                errors.append(
                    f"line {number}: {part!r} is not understood; expected one of "
                    f"{sorted(SCHEMA_FIELD_TYPES)}, 'required' or 'optional'"
                )
        target.append(SchemaField(name=name, type=field_type, required=required))

    if not fields and not rows and not errors:
        errors.append("no fields were given; list at least one field to extract")
    if in_rows and not rows and not errors:
        errors.append(
            ROWS_SECTION + " was given with no fields under it; list the columns "
            "of one row, or remove the section"
        )
    if len(fields) > MAX_SPEC_FIELDS:
        errors.append(
            f"{len(fields)} fields exceeds the limit of {MAX_SPEC_FIELDS}; a very "
            "long list makes every field less reliable"
        )
    if len(rows) > MAX_SPEC_ROWS:
        errors.append(
            f"{len(rows)} row fields exceeds the limit of {MAX_SPEC_ROWS}; a very "
            "wide table makes every column less reliable"
        )
    if errors:
        raise FieldSpecError("\n".join(errors))

    digest = _spec_identity(fields, document_type, instruction, rows)
    return FieldSpec(
        fields=tuple(fields),
        document_type=document_type,
        version=f"request:{digest[:12]}",
        instruction=instruction.strip(),
        sha256=digest,
        source=source,
        rows=tuple(rows),
    )


def replace_instruction(field_spec: FieldSpec, instruction: str) -> FieldSpec:
    """The same fields with a different instruction, and a new identity.

    The identity changes because the model is being asked something different,
    and two runs are only comparable when it matches.
    """
    text = instruction.strip()
    if len(text) > MAX_INSTRUCTION_CHARS:
        raise FieldSpecError(
            f"the extra instruction is {len(text)} characters; the limit is "
            f"{MAX_INSTRUCTION_CHARS}"
        )
    digest = _spec_identity(
        field_spec.fields, field_spec.document_type, text, field_spec.rows
    )
    return FieldSpec(
        fields=field_spec.fields,
        document_type=field_spec.document_type,
        version=f"{field_spec.version}+instruction:{digest[:8]}" if text else field_spec.version,
        instruction=text,
        sha256=digest,
        source=field_spec.source,
        rows=field_spec.rows,
    )


def _field_line(field: SchemaField) -> str:
    suffix = "" if field.type == DEFAULT_FIELD_TYPE else f": {field.type}"
    if not field.required:
        suffix = f"{suffix or ':' + ' ' + DEFAULT_FIELD_TYPE}, optional"
    return f"{field.name}{suffix}"


def field_spec_to_text(field_spec: FieldSpec) -> str:
    """The editable text form of a spec, for prefilling the UI.

    Round-trips through ``parse_field_spec``, including the ``[rows]`` section,
    so what the box shows is exactly what produced the spec.
    """
    lines = [_field_line(field) for field in field_spec.fields]
    if field_spec.rows:
        lines.append("")
        lines.append(ROWS_SECTION)
        lines.extend(_field_line(field) for field in field_spec.rows)
    return _NEWLINE.join(lines) + _NEWLINE


@dataclass(frozen=True)
class PromptFile:
    """A prompt template plus the identity recorded in run metadata."""

    path: Path
    version: str
    sha256: str
    text: str

    @property
    def accepts_instruction(self) -> bool:
        """Whether this template has a slot for a per-request instruction."""
        return INSTRUCTION_PLACEHOLDER in self.text

    @property
    def accepts_rows(self) -> bool:
        """Whether this template can ask the model for a repeating group."""
        return ROWS_PLACEHOLDER in self.text


@dataclass(frozen=True)
class ModelSection:
    id: str
    revision: str
    device: str
    dtype: str
    device_map: str
    allow_cpu_offload: bool
    attn_implementation: str
    trust_remote_code: bool
    quantization: None


@dataclass(frozen=True)
class ImageSection:
    min_pixels: int | None
    max_pixels: int | None


@dataclass(frozen=True)
class GenerationSection:
    max_new_tokens: int
    do_sample: bool


@dataclass(frozen=True)
class ModelConfig:
    path: Path
    model: ModelSection
    image: ImageSection
    generation: GenerationSection
    unknown_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class InputConfig:
    path: Path
    version: str
    allowed_extensions: tuple[str, ...]
    max_file_mb: int
    max_width: int
    max_height: int
    max_decode_pixels: int
    verify_actual_format: bool
    apply_exif_orientation: bool
    max_pdf_pages: int
    pdf_render_dpi: int
    unknown_keys: tuple[str, ...] = ()

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024


@dataclass(frozen=True)
class FontSettings:
    path: str
    min_size: int
    max_size: int


@dataclass(frozen=True)
class WatermarkSettings:
    enabled: bool
    text: str


@dataclass(frozen=True)
class VariationRanges:
    margin_px: tuple[int, int]
    row_count: tuple[int, int]
    rotation_degrees: tuple[float, float]
    skew_ratio: tuple[float, float]
    blur_radius: tuple[float, float]
    gaussian_noise_std: tuple[float, float]
    jpeg_quality: tuple[int, int]
    brightness_factor: tuple[float, float]
    contrast_factor: tuple[float, float]
    shadow_probability: float
    optional_field_omit_probability: float


@dataclass(frozen=True)
class GeneratorSettings:
    version: str
    output_dir: str
    default_count: int
    default_seed: int
    document_type: str
    template_id: str
    schema_path: str
    currencies: tuple[str, ...]
    date_formats: tuple[str, ...]
    date_range: tuple[str, str]
    amount_range: tuple[int, int]
    font: FontSettings
    watermark: WatermarkSettings
    variations: VariationRanges


@dataclass(frozen=True)
class SplitRatios:
    train: float
    validation: float
    test: float


@dataclass(frozen=True)
class PrivacyScanSettings:
    version: str
    enabled: bool
    rule_ids: tuple[str, ...]


@dataclass(frozen=True)
class DatasetConfig:
    path: Path
    version: str
    generator: GeneratorSettings
    split: SplitRatios
    privacy_scan: PrivacyScanSettings
    unknown_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class NormalizationRule:
    name: str
    input_formats: tuple[str, ...] | None
    on_error: str | None


@dataclass(frozen=True)
class EvaluationConfig:
    path: Path
    version: str
    default_rules: tuple[NormalizationRule, ...]
    field_rules: Mapping[str, tuple[NormalizationRule, ...]]
    p95_method: str
    fuzzy_matching: bool
    estimated_cost_per_document: float | None
    unknown_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class WebConfig:
    path: Path
    host: str
    port: int
    share: bool
    event_concurrency: int
    show_raw_response: bool
    show_runtime_metrics: bool
    synthetic_notice: bool
    temp_dir: str
    cleanup_temp_on_start: bool
    max_temp_age_hours: int
    analytics_enabled: bool
    unknown_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class AppConfig:
    """Every config a command needs, already cross-validated."""

    model: ModelConfig
    input: InputConfig
    schema: SchemaConfig
    prompt: PromptFile
    dataset: DatasetConfig | None
    evaluation: EvaluationConfig | None
    web: WebConfig | None
    unknown_keys: tuple[str, ...]


# --- File helpers ----------------------------------------------------------


def find_placeholders(text: str) -> list[str]:
    """Every ``{{NAME}}`` placeholder in a template, in order of appearance."""
    return _PLACEHOLDER_PATTERN.findall(text)


def sha256_file(path: Path) -> str:
    """Lowercase hex SHA-256 of a file's bytes (SPEC.md 5, 13)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"{path}: config file not found")
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"{path}: cannot be read ({exc})") from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path}: is not valid UTF-8 ({exc})") from exc
    try:
        loaded = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: is not valid YAML ({exc})") from exc
    if loaded is None:
        raise ConfigError(f"{path}: is empty")
    if not isinstance(loaded, dict):
        raise ConfigError(
            f"{path}: top level must be a mapping, got {type(loaded).__name__}"
        )
    return loaded


def _raise_if_errors(errors: Sequence[str]) -> None:
    if errors:
        raise ConfigError("\n".join(errors))


# --- Validating reader -----------------------------------------------------


class _Reader:
    """Validating accessor for one YAML mapping.

    Collects messages instead of raising so a single load reports every problem
    at once, and records keys it never looked at as unknown.
    """

    def __init__(
        self,
        source: Path,
        prefix: str,
        data: Mapping[str, Any],
        errors: list[str],
        unknown: list[str],
    ) -> None:
        self._source = source
        self._prefix = prefix
        self._data = data
        self._errors = errors
        self._unknown = unknown
        self._seen: set[str] = set()

    def _key_path(self, key: str) -> str:
        return f"{self._prefix}.{key}" if self._prefix else key

    def _fail(self, key: str, message: str) -> None:
        self._errors.append(f"{self._source}: '{self._key_path(key)}' {message}")

    def _get(self, key: str, *, required: bool) -> Any:
        self._seen.add(key)
        if key not in self._data:
            if required:
                self._fail(key, "is required")
            return None
        return self._data[key]

    def mapping(self, key: str, *, required: bool = True) -> "_Reader | None":
        value = self._get(key, required=required)
        if value is None:
            return None
        if not isinstance(value, dict):
            self._fail(key, f"must be a mapping, got {type(value).__name__}")
            return None
        return _Reader(
            self._source, self._key_path(key), value, self._errors, self._unknown
        )

    def string(
        self, key: str, *, choices: frozenset[str] | None = None
    ) -> str | None:
        value = self._get(key, required=True)
        if value is None:
            return None
        if not isinstance(value, str):
            self._fail(key, f"must be a string, got {type(value).__name__}")
            return None
        if not value.strip():
            self._fail(key, "must not be empty")
            return None
        if choices is not None and value not in choices:
            self._fail(key, f"must be one of {sorted(choices)}, got {value!r}")
            return None
        return value

    def boolean(self, key: str) -> bool | None:
        value = self._get(key, required=True)
        if value is None:
            return None
        if not isinstance(value, bool):
            self._fail(key, f"must be a boolean, got {type(value).__name__}")
            return None
        return value

    def integer(
        self, key: str, *, minimum: int | None = None, maximum: int | None = None
    ) -> int | None:
        value = self._get(key, required=True)
        return self._check_integer(key, value, minimum=minimum, maximum=maximum)

    def optional_integer(
        self, key: str, *, minimum: int | None = None, maximum: int | None = None
    ) -> int | None:
        value = self._get(key, required=True)
        if value is None:
            return None
        return self._check_integer(key, value, minimum=minimum, maximum=maximum)

    def _check_integer(
        self,
        key: str,
        value: Any,
        *,
        minimum: int | None,
        maximum: int | None,
    ) -> int | None:
        if value is None:
            return None
        # bool is a subclass of int; reject it so `true` never becomes 1.
        if isinstance(value, bool) or not isinstance(value, int):
            self._fail(key, f"must be an integer, got {type(value).__name__}")
            return None
        if minimum is not None and value < minimum:
            self._fail(key, f"must be >= {minimum}, got {value}")
            return None
        if maximum is not None and value > maximum:
            self._fail(key, f"must be <= {maximum}, got {value}")
            return None
        return value

    def number(
        self, key: str, *, minimum: float | None = None, maximum: float | None = None
    ) -> float | None:
        value = self._get(key, required=True)
        return self._check_number(key, value, minimum=minimum, maximum=maximum)

    def _check_number(
        self,
        key: str,
        value: Any,
        *,
        minimum: float | None,
        maximum: float | None,
    ) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self._fail(key, f"must be a number, got {type(value).__name__}")
            return None
        number = float(value)
        if minimum is not None and number < minimum:
            self._fail(key, f"must be >= {minimum}, got {number}")
            return None
        if maximum is not None and number > maximum:
            self._fail(key, f"must be <= {maximum}, got {number}")
            return None
        return number

    def optional_number(
        self, key: str, *, minimum: float | None = None
    ) -> float | None:
        value = self._get(key, required=True)
        if value is None:
            return None
        return self._check_number(key, value, minimum=minimum, maximum=None)

    def must_be_none(self, key: str, *, reason: str) -> None:
        value = self._get(key, required=True)
        if value is not None:
            self._fail(key, f"must be null in Phase 1: {reason}")

    def string_list(
        self, key: str, *, unique: bool = True, prefix: str | None = None
    ) -> tuple[str, ...] | None:
        value = self._get(key, required=True)
        if value is None:
            return None
        if not isinstance(value, list):
            self._fail(key, f"must be a list, got {type(value).__name__}")
            return None
        if not value:
            self._fail(key, "must not be empty")
            return None
        items: list[str] = []
        for index, item in enumerate(value):
            if not isinstance(item, str) or not item.strip():
                self._fail(key, f"item {index} must be a non-empty string")
                continue
            if prefix is not None and not item.startswith(prefix):
                self._fail(key, f"item {index} must start with {prefix!r}, got {item!r}")
                continue
            items.append(item)
        if unique and len(set(items)) != len(items):
            self._fail(key, "must not contain duplicates")
            return None
        return tuple(items)

    def integer_range(
        self, key: str, *, minimum: int | None = None, maximum: int | None = None
    ) -> tuple[int, int] | None:
        pair = self._pair(key)
        if pair is None:
            return None
        low = self._check_integer(key, pair[0], minimum=minimum, maximum=maximum)
        high = self._check_integer(key, pair[1], minimum=minimum, maximum=maximum)
        if low is None or high is None:
            return None
        if low > high:
            self._fail(key, f"must be ordered [low, high], got [{low}, {high}]")
            return None
        return (low, high)

    def number_range(
        self, key: str, *, minimum: float | None = None, maximum: float | None = None
    ) -> tuple[float, float] | None:
        pair = self._pair(key)
        if pair is None:
            return None
        low = self._check_number(key, pair[0], minimum=minimum, maximum=maximum)
        high = self._check_number(key, pair[1], minimum=minimum, maximum=maximum)
        if low is None or high is None:
            return None
        if low > high:
            self._fail(key, f"must be ordered [low, high], got [{low}, {high}]")
            return None
        return (low, high)

    def _pair(self, key: str) -> list[Any] | None:
        value = self._get(key, required=True)
        if value is None:
            return None
        if not isinstance(value, list) or len(value) != 2:
            self._fail(key, "must be a list of exactly two entries [low, high]")
            return None
        return value

    def date_range(self, key: str) -> tuple[str, str] | None:
        """An ordered [start, end] pair of ISO-8601 calendar dates."""
        pair = self._pair(key)
        if pair is None:
            return None
        parsed: list[date] = []
        for item in pair:
            if not isinstance(item, str):
                self._fail(key, f"entries must be YYYY-MM-DD strings, got {item!r}")
                return None
            try:
                parsed.append(date.fromisoformat(item))
            except ValueError:
                self._fail(key, f"entries must be YYYY-MM-DD dates, got {item!r}")
                return None
        if parsed[0] > parsed[1]:
            self._fail(key, f"must be ordered [start, end], got {pair}")
            return None
        return (pair[0], pair[1])

    def raw_mapping(self, key: str) -> dict[str, Any] | None:
        value = self._get(key, required=True)
        if value is None:
            return None
        if not isinstance(value, dict):
            self._fail(key, f"must be a mapping, got {type(value).__name__}")
            return None
        return value

    def raw_list(self, key: str) -> list[Any] | None:
        value = self._get(key, required=True)
        if value is None:
            return None
        if not isinstance(value, list):
            self._fail(key, f"must be a list, got {type(value).__name__}")
            return None
        if not value:
            self._fail(key, "must not be empty")
            return None
        return value

    def ignore(self, key: str) -> None:
        """Mark a key as handled so it is not reported as unknown."""
        self._seen.add(key)

    def equals(self, key: str, expected: Any, *, reason: str) -> None:
        self._seen.add(key)
        if key not in self._data:
            self._fail(key, "is required")
            return
        value = self._data[key]
        if value != expected or type(value) is not type(expected):
            self._fail(key, f"must be {expected!r}: {reason} (got {value!r})")

    def finish(self) -> None:
        """Record keys this reader never looked at, for forward compatibility."""
        for key in self._data:
            if key not in self._seen:
                self._unknown.append(f"{self._source}: '{self._key_path(key)}'")


# --- Loaders ---------------------------------------------------------------


def load_model_config(path: Path) -> ModelConfig:
    """Load a model config (SPEC.md 7)."""
    data = _read_yaml_mapping(path)
    errors: list[str] = []
    unknown: list[str] = []
    root = _Reader(path, "", data, errors, unknown)

    model_reader = root.mapping("model")
    model: ModelSection | None = None
    if model_reader is not None:
        model_id = model_reader.string("id")
        revision = model_reader.string("revision")
        device = model_reader.string("device", choices=MODEL_DEVICES)
        dtype = model_reader.string("dtype", choices=MODEL_DTYPES)
        device_map = model_reader.string("device_map")
        allow_cpu_offload = model_reader.boolean("allow_cpu_offload")
        attn = model_reader.string(
            "attn_implementation", choices=ATTN_IMPLEMENTATIONS
        )
        trust_remote_code = model_reader.boolean("trust_remote_code")
        model_reader.must_be_none(
            "quantization",
            reason="quantization is not implemented; see SPEC.md 7 before enabling it",
        )
        model_reader.finish()
        if None not in (
            model_id,
            revision,
            device,
            dtype,
            device_map,
            allow_cpu_offload,
            attn,
            trust_remote_code,
        ):
            model = ModelSection(
                id=model_id,  # type: ignore[arg-type]
                revision=revision,  # type: ignore[arg-type]
                device=device,  # type: ignore[arg-type]
                dtype=dtype,  # type: ignore[arg-type]
                device_map=device_map,  # type: ignore[arg-type]
                allow_cpu_offload=allow_cpu_offload,  # type: ignore[arg-type]
                attn_implementation=attn,  # type: ignore[arg-type]
                trust_remote_code=trust_remote_code,  # type: ignore[arg-type]
                quantization=None,
            )

    image_reader = root.mapping("image")
    image: ImageSection | None = None
    if image_reader is not None:
        min_pixels = image_reader.optional_integer("min_pixels", minimum=1)
        max_pixels = image_reader.optional_integer("max_pixels", minimum=1)
        image_reader.finish()
        if min_pixels is not None and max_pixels is not None and min_pixels > max_pixels:
            errors.append(
                f"{path}: 'image.min_pixels' ({min_pixels}) must be <= "
                f"'image.max_pixels' ({max_pixels})"
            )
        else:
            image = ImageSection(min_pixels=min_pixels, max_pixels=max_pixels)

    generation_reader = root.mapping("generation")
    generation: GenerationSection | None = None
    if generation_reader is not None:
        max_new_tokens = generation_reader.integer("max_new_tokens", minimum=1)
        do_sample = generation_reader.boolean("do_sample")
        generation_reader.finish()
        if max_new_tokens is not None and do_sample is not None:
            generation = GenerationSection(
                max_new_tokens=max_new_tokens, do_sample=do_sample
            )

    root.finish()
    _raise_if_errors(errors)
    assert model is not None and image is not None and generation is not None
    return ModelConfig(
        path=path,
        model=model,
        image=image,
        generation=generation,
        unknown_keys=tuple(unknown),
    )


def load_input_config(path: Path) -> InputConfig:
    """Load the input validation contract (SPEC.md 8)."""
    data = _read_yaml_mapping(path)
    errors: list[str] = []
    unknown: list[str] = []
    root = _Reader(path, "", data, errors, unknown)

    version = root.string("version")
    section = root.mapping("input")
    config: InputConfig | None = None
    if section is not None:
        extensions = section.string_list("allowed_extensions", prefix=".")
        max_file_mb = section.integer("max_file_mb", minimum=1)
        max_width = section.integer("max_width", minimum=1)
        max_height = section.integer("max_height", minimum=1)
        max_decode_pixels = section.integer("max_decode_pixels", minimum=1)
        verify_actual_format = section.boolean("verify_actual_format")
        apply_exif = section.boolean("apply_exif_orientation")
        max_pdf_pages = section.integer("max_pdf_pages", minimum=1)
        pdf_render_dpi = section.integer("pdf_render_dpi", minimum=36, maximum=600)
        section.finish()
        if extensions is not None:
            lowered = tuple(item.lower() for item in extensions)
            if lowered != extensions:
                errors.append(
                    f"{path}: 'input.allowed_extensions' must be lowercase"
                )
        if (
            version is not None
            and extensions is not None
            and max_file_mb is not None
            and max_width is not None
            and max_height is not None
            and max_decode_pixels is not None
            and verify_actual_format is not None
            and apply_exif is not None
            and max_pdf_pages is not None
            and pdf_render_dpi is not None
        ):
            config = InputConfig(
                path=path,
                version=version,
                allowed_extensions=extensions,
                max_file_mb=max_file_mb,
                max_width=max_width,
                max_height=max_height,
                max_decode_pixels=max_decode_pixels,
                verify_actual_format=verify_actual_format,
                apply_exif_orientation=apply_exif,
                max_pdf_pages=max_pdf_pages,
                pdf_render_dpi=pdf_render_dpi,
            )

    root.finish()
    _raise_if_errors(errors)
    assert config is not None
    return replace(config, unknown_keys=tuple(unknown))


def load_schema_config(path: Path) -> SchemaConfig:
    """Load the fixed extraction schema (SPEC.md 9)."""
    data = _read_yaml_mapping(path)
    errors: list[str] = []
    unknown: list[str] = []
    root = _Reader(path, "", data, errors, unknown)

    version = root.string("version")
    document_type = root.string("document_type")
    instruction = ""
    if "instruction" in data:
        instruction = root.string("instruction") or ""
    else:
        root.ignore("instruction")
    raw_fields = root.raw_mapping("fields")

    fields: list[SchemaField] = []
    if raw_fields is not None:
        if not raw_fields:
            errors.append(f"{path}: 'fields' must define at least one field")
        for name, spec in raw_fields.items():
            if not isinstance(name, str) or not name.strip():
                errors.append(f"{path}: 'fields' keys must be non-empty strings")
                continue
            if not isinstance(spec, dict):
                errors.append(
                    f"{path}: 'fields.{name}' must be a mapping, "
                    f"got {type(spec).__name__}"
                )
                continue
            field_reader = _Reader(path, f"fields.{name}", spec, errors, unknown)
            field_type = field_reader.string("type", choices=SCHEMA_FIELD_TYPES)
            required = field_reader.boolean("required")
            field_reader.finish()
            if field_type is not None and required is not None:
                fields.append(
                    SchemaField(name=name, type=field_type, required=required)
                )

    root.finish()
    _raise_if_errors(errors)
    assert version is not None and document_type is not None
    return SchemaConfig(
        path=path,
        version=version,
        document_type=document_type,
        fields=tuple(fields),
        instruction=instruction,
        unknown_keys=tuple(unknown),
    )


def load_prompt(path: Path) -> PromptFile:
    """Load the prompt template and its identity (SPEC.md 9).

    The version is the file stem and the hash covers the raw bytes, so the
    repository must keep prompt files at LF endings (see .gitattributes).
    """
    if not path.is_file():
        raise ConfigError(f"{path}: prompt file not found")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"{path}: cannot be read ({exc})") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path}: is not valid UTF-8 ({exc})") from exc

    errors: list[str] = []
    if not text.strip():
        errors.append(f"{path}: prompt file is empty")

    placeholders = _PLACEHOLDER_PATTERN.findall(text)
    known = {PROMPT_PLACEHOLDER, INSTRUCTION_PLACEHOLDER, ROWS_PLACEHOLDER}
    unexpected = sorted({item for item in placeholders if item not in known})
    if unexpected:
        errors.append(
            f"{path}: unknown placeholder(s) {unexpected}; supported are "
            f"{sorted(known)}"
        )
    occurrences = placeholders.count(PROMPT_PLACEHOLDER)
    if occurrences != 1:
        errors.append(
            f"{path}: must contain {PROMPT_PLACEHOLDER} exactly once, "
            f"found {occurrences}"
        )
    row_slots = placeholders.count(ROWS_PLACEHOLDER)
    if row_slots > 1:
        errors.append(
            f"{path}: {ROWS_PLACEHOLDER} may appear at most once, found {row_slots}"
        )
    instruction_slots = placeholders.count(INSTRUCTION_PLACEHOLDER)
    if instruction_slots > 1:
        errors.append(
            f"{path}: {INSTRUCTION_PLACEHOLDER} may appear at most once, "
            f"found {instruction_slots}"
        )

    _raise_if_errors(errors)
    return PromptFile(
        path=path,
        version=path.stem,
        sha256=hashlib.sha256(raw).hexdigest(),
        text=text,
    )


def load_dataset_config(path: Path) -> DatasetConfig:
    """Load the synthetic dataset contract (SPEC.md 5)."""
    data = _read_yaml_mapping(path)
    errors: list[str] = []
    unknown: list[str] = []
    root = _Reader(path, "", data, errors, unknown)

    version = root.string("version")
    generator = _read_generator(root, path, errors)
    split = _read_split(root, path, errors)
    privacy_scan = _read_privacy_scan(root)

    root.finish()
    _raise_if_errors(errors)
    assert version is not None and generator is not None
    assert split is not None and privacy_scan is not None
    return DatasetConfig(
        path=path,
        version=version,
        generator=generator,
        split=split,
        privacy_scan=privacy_scan,
        unknown_keys=tuple(unknown),
    )


def _read_generator(
    root: _Reader, path: Path, errors: list[str]
) -> GeneratorSettings | None:
    reader = root.mapping("generator")
    if reader is None:
        return None

    version = reader.string("version")
    output_dir = reader.string("output_dir")
    default_count = reader.integer("default_count", minimum=1)
    default_seed = reader.integer("default_seed", minimum=0)
    document_type = reader.string("document_type")
    template_id = reader.string("template_id")
    schema_path = reader.string("schema_path")
    currencies = reader.string_list("currencies")
    date_formats = reader.string_list("date_formats", unique=True)
    date_range = reader.date_range("date_range")
    amount_range = reader.integer_range("amount_range", minimum=0)

    font_reader = reader.mapping("font")
    font: FontSettings | None = None
    if font_reader is not None:
        font_path = font_reader.string("path")
        min_size = font_reader.integer("min_size", minimum=1)
        max_size = font_reader.integer("max_size", minimum=1)
        font_reader.finish()
        if min_size is not None and max_size is not None and min_size > max_size:
            errors.append(
                f"{path}: 'generator.font.min_size' ({min_size}) must be <= "
                f"'generator.font.max_size' ({max_size})"
            )
        elif font_path is not None and min_size is not None and max_size is not None:
            font = FontSettings(path=font_path, min_size=min_size, max_size=max_size)

    watermark_reader = reader.mapping("watermark")
    watermark: WatermarkSettings | None = None
    if watermark_reader is not None:
        enabled = watermark_reader.boolean("enabled")
        text = watermark_reader.string("text")
        watermark_reader.finish()
        if enabled is not None and text is not None:
            watermark = WatermarkSettings(enabled=enabled, text=text)

    variations = _read_variations(reader)
    reader.finish()

    if None in (
        version,
        output_dir,
        default_count,
        default_seed,
        document_type,
        template_id,
        schema_path,
        currencies,
        date_formats,
        date_range,
        amount_range,
    ):
        return None
    if font is None or watermark is None or variations is None:
        return None
    return GeneratorSettings(
        version=version,  # type: ignore[arg-type]
        output_dir=output_dir,  # type: ignore[arg-type]
        default_count=default_count,  # type: ignore[arg-type]
        default_seed=default_seed,  # type: ignore[arg-type]
        document_type=document_type,  # type: ignore[arg-type]
        template_id=template_id,  # type: ignore[arg-type]
        schema_path=schema_path,  # type: ignore[arg-type]
        currencies=currencies,  # type: ignore[arg-type]
        date_formats=date_formats,  # type: ignore[arg-type]
        date_range=date_range,  # type: ignore[arg-type]
        amount_range=amount_range,  # type: ignore[arg-type]
        font=font,
        watermark=watermark,
        variations=variations,
    )


def _read_variations(generator: _Reader) -> VariationRanges | None:
    reader = generator.mapping("variations")
    if reader is None:
        return None
    margin_px = reader.integer_range("margin_px", minimum=0)
    row_count = reader.integer_range("row_count", minimum=1)
    rotation = reader.number_range("rotation_degrees", minimum=-180.0, maximum=180.0)
    skew = reader.number_range("skew_ratio", minimum=-1.0, maximum=1.0)
    blur = reader.number_range("blur_radius", minimum=0.0)
    noise = reader.number_range("gaussian_noise_std", minimum=0.0)
    jpeg = reader.integer_range("jpeg_quality", minimum=1, maximum=100)
    brightness = reader.number_range("brightness_factor", minimum=0.0)
    contrast = reader.number_range("contrast_factor", minimum=0.0)
    shadow = reader.number("shadow_probability", minimum=0.0, maximum=1.0)
    omit = reader.number(
        "optional_field_omit_probability", minimum=0.0, maximum=1.0
    )
    reader.finish()
    values = (
        margin_px,
        row_count,
        rotation,
        skew,
        blur,
        noise,
        jpeg,
        brightness,
        contrast,
        shadow,
        omit,
    )
    if any(value is None for value in values):
        return None
    return VariationRanges(
        margin_px=margin_px,  # type: ignore[arg-type]
        row_count=row_count,  # type: ignore[arg-type]
        rotation_degrees=rotation,  # type: ignore[arg-type]
        skew_ratio=skew,  # type: ignore[arg-type]
        blur_radius=blur,  # type: ignore[arg-type]
        gaussian_noise_std=noise,  # type: ignore[arg-type]
        jpeg_quality=jpeg,  # type: ignore[arg-type]
        brightness_factor=brightness,  # type: ignore[arg-type]
        contrast_factor=contrast,  # type: ignore[arg-type]
        shadow_probability=shadow,  # type: ignore[arg-type]
        optional_field_omit_probability=omit,  # type: ignore[arg-type]
    )


def _read_split(root: _Reader, path: Path, errors: list[str]) -> SplitRatios | None:
    reader = root.mapping("split")
    if reader is None:
        return None
    ratios: dict[str, float] = {}
    for name in SPLIT_NAMES:
        value = reader.number(name, minimum=0.0, maximum=1.0)
        if value is not None:
            ratios[name] = value
    reader.finish()
    if len(ratios) != len(SPLIT_NAMES):
        return None
    total = sum(ratios.values())
    if abs(total - 1.0) > _SPLIT_SUM_TOLERANCE:
        errors.append(f"{path}: 'split' ratios must sum to 1.0, got {total}")
        return None
    return SplitRatios(
        train=ratios["train"],
        validation=ratios["validation"],
        test=ratios["test"],
    )


def _read_privacy_scan(root: _Reader) -> PrivacyScanSettings | None:
    reader = root.mapping("privacy_scan")
    if reader is None:
        return None
    version = reader.string("version")
    enabled = reader.boolean("enabled")
    # Rule ids are resolved against the implemented rule set by privacy_scan.py
    # in Step 2; here only their shape is checked.
    rule_ids = reader.string_list("rule_ids")
    reader.finish()
    if version is None or enabled is None or rule_ids is None:
        return None
    return PrivacyScanSettings(version=version, enabled=enabled, rule_ids=rule_ids)


def load_evaluation_config(path: Path) -> EvaluationConfig:
    """Load the evaluation contract (SPEC.md 12)."""
    data = _read_yaml_mapping(path)
    errors: list[str] = []
    unknown: list[str] = []
    root = _Reader(path, "", data, errors, unknown)

    version = root.string("version")

    normalization = root.mapping("normalization")
    default_rules: tuple[NormalizationRule, ...] = ()
    field_rules: dict[str, tuple[NormalizationRule, ...]] = {}
    if normalization is not None:
        raw_default = normalization.raw_list("default")
        if raw_default is not None:
            default_rules = _read_rules(
                path, "normalization.default", raw_default, errors, unknown
            )
        raw_fields = normalization.raw_mapping("fields")
        if raw_fields is not None:
            for name, rules in raw_fields.items():
                key_path = f"normalization.fields.{name}"
                if not isinstance(name, str) or not name.strip():
                    errors.append(
                        f"{path}: 'normalization.fields' keys must be non-empty strings"
                    )
                    continue
                if not isinstance(rules, list) or not rules:
                    errors.append(f"{path}: '{key_path}' must be a non-empty list")
                    continue
                field_rules[name] = _read_rules(
                    path, key_path, rules, errors, unknown
                )
        normalization.finish()

    metrics = root.mapping("metrics")
    p95_method: str | None = None
    fuzzy_matching: bool | None = None
    cost: float | None = None
    if metrics is not None:
        p95_method = metrics.string("p95_method", choices=P95_METHODS)
        metrics.equals(
            "fuzzy_matching",
            False,
            reason="fuzzy matching is not implemented and must stay disabled",
        )
        fuzzy_matching = False
        cost = metrics.optional_number("estimated_cost_per_document", minimum=0.0)
        metrics.finish()

    root.finish()
    _raise_if_errors(errors)
    assert version is not None and p95_method is not None
    return EvaluationConfig(
        path=path,
        version=version,
        default_rules=default_rules,
        field_rules=field_rules,
        p95_method=p95_method,
        fuzzy_matching=bool(fuzzy_matching),
        estimated_cost_per_document=cost,
        unknown_keys=tuple(unknown),
    )


def _read_rules(
    path: Path,
    key_path: str,
    raw_rules: Sequence[Any],
    errors: list[str],
    unknown: list[str],
) -> tuple[NormalizationRule, ...]:
    rules: list[NormalizationRule] = []
    for index, raw in enumerate(raw_rules):
        item_path = f"{key_path}[{index}]"
        if not isinstance(raw, dict):
            errors.append(
                f"{path}: '{item_path}' must be a mapping, got {type(raw).__name__}"
            )
            continue
        reader = _Reader(path, item_path, raw, errors, unknown)
        name = reader.string("name", choices=NORMALIZATION_RULES)
        input_formats: tuple[str, ...] | None = None
        if name in RULES_REQUIRING_INPUT_FORMATS:
            input_formats = reader.string_list("input_formats", unique=False)
        on_error: str | None = None
        if name in RULES_ACCEPTING_ON_ERROR and "on_error" in raw:
            on_error = reader.string("on_error", choices=ON_ERROR_MODES)
        elif name is not None and "on_error" in raw:
            reader.ignore("on_error")
            errors.append(
                f"{path}: '{item_path}.on_error' is not supported by rule {name!r}"
            )
        reader.finish()
        if name is None:
            continue
        if name in RULES_REQUIRING_INPUT_FORMATS and input_formats is None:
            continue
        rules.append(
            NormalizationRule(
                name=name, input_formats=input_formats, on_error=on_error
            )
        )
    return tuple(rules)


def load_web_config(path: Path) -> WebConfig:
    """Load the web UI config (SPEC.md 11).

    Host, share and event concurrency are fixed values rather than defaults:
    the Phase 1 UI has no authentication.
    """
    data = _read_yaml_mapping(path)
    errors: list[str] = []
    unknown: list[str] = []
    root = _Reader(path, "", data, errors, unknown)

    section = root.mapping("web")
    config: WebConfig | None = None
    if section is not None:
        section.equals(
            "host",
            WEB_REQUIRED_HOST,
            reason="the UI has no authentication and must not be reachable off-host",
        )
        port = section.integer("port", minimum=1, maximum=65535)
        section.equals(
            "share",
            WEB_REQUIRED_SHARE,
            reason="a public share link would expose the UI to the internet",
        )
        section.equals(
            "event_concurrency",
            WEB_REQUIRED_EVENT_CONCURRENCY,
            reason="requests are processed one at a time on a single GPU",
        )
        show_raw_response = section.boolean("show_raw_response")
        show_runtime_metrics = section.boolean("show_runtime_metrics")
        synthetic_notice = section.boolean("synthetic_notice")
        temp_dir = section.string("temp_dir")
        cleanup_temp_on_start = section.boolean("cleanup_temp_on_start")
        max_temp_age_hours = section.integer("max_temp_age_hours", minimum=1)
        analytics_enabled = section.boolean("analytics_enabled")
        section.finish()
        if (
            port is not None
            and show_raw_response is not None
            and show_runtime_metrics is not None
            and synthetic_notice is not None
            and temp_dir is not None
            and cleanup_temp_on_start is not None
            and max_temp_age_hours is not None
            and analytics_enabled is not None
        ):
            config = WebConfig(
                path=path,
                host=WEB_REQUIRED_HOST,
                port=port,
                share=WEB_REQUIRED_SHARE,
                event_concurrency=WEB_REQUIRED_EVENT_CONCURRENCY,
                show_raw_response=show_raw_response,
                show_runtime_metrics=show_runtime_metrics,
                synthetic_notice=synthetic_notice,
                temp_dir=temp_dir,
                cleanup_temp_on_start=cleanup_temp_on_start,
                max_temp_age_hours=max_temp_age_hours,
                analytics_enabled=analytics_enabled,
            )

    root.finish()
    _raise_if_errors(errors)
    assert config is not None
    return replace(config, unknown_keys=tuple(unknown))


# --- Cross-config validation ----------------------------------------------


def _check_image_against_input(
    model: ModelConfig, input_config: InputConfig, errors: list[str]
) -> None:
    max_pixels = model.image.max_pixels
    if max_pixels is not None and max_pixels > input_config.max_decode_pixels:
        errors.append(
            f"{model.path}: 'image.max_pixels' ({max_pixels}) exceeds "
            f"{input_config.path} 'input.max_decode_pixels' "
            f"({input_config.max_decode_pixels}); the inference cap can never be "
            "reached"
        )


def _resolve_referenced_path(reference: str, referrer: Path) -> Path | None:
    """Find a path named inside a config file.

    Tried in order: as given, relative to the working directory, relative to the
    config's own directory, and relative to its parent. The last two let a whole
    config tree be copied elsewhere - a run directory snapshot, a test fixture -
    without every internal reference breaking.
    """
    candidate = Path(reference)
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    anchors = (Path.cwd(), referrer.parent, referrer.parent.parent)
    for anchor in anchors:
        resolved = anchor / candidate
        if resolved.is_file():
            return resolved
    return None


def _check_dataset_against_schema(
    dataset: DatasetConfig, schema: SchemaConfig, errors: list[str]
) -> None:
    """The dataset and the run must describe the same document.

    Identity is compared by version, document type and field set rather than by
    filesystem path, so a copied or snapshotted config tree still validates
    while a genuinely different schema still fails.
    """
    if dataset.generator.document_type != schema.document_type:
        errors.append(
            f"{dataset.path}: 'generator.document_type' "
            f"({dataset.generator.document_type!r}) does not match "
            f"{schema.path} 'document_type' ({schema.document_type!r})"
        )

    referenced = _resolve_referenced_path(dataset.generator.schema_path, dataset.path)
    if referenced is None:
        errors.append(
            f"{dataset.path}: 'generator.schema_path' "
            f"({dataset.generator.schema_path!r}) does not point at a file"
        )
        return
    if referenced.resolve() == schema.path.resolve():
        return

    try:
        other = load_schema_config(referenced)
    except ConfigError as exc:
        errors.append(f"{dataset.path}: 'generator.schema_path' cannot be loaded: {exc}")
        return
    if (
        other.version != schema.version
        or other.document_type != schema.document_type
        or other.field_names != schema.field_names
    ):
        errors.append(
            f"{dataset.path}: 'generator.schema_path' points at {referenced}, which "
            f"describes a different schema than {schema.path}; the dataset and the "
            "run must use one schema"
        )


def _check_evaluation_against_schema(
    evaluation: EvaluationConfig, schema: SchemaConfig, errors: list[str]
) -> None:
    for name, rules in evaluation.field_rules.items():
        field = schema.field(name)
        if field is None:
            errors.append(
                f"{evaluation.path}: 'normalization.fields.{name}' is not a field "
                f"in {schema.path}"
            )
            continue
        for rule in rules:
            if rule.name in RULES_REQUIRING_INTEGER_FIELD and field.type != "integer":
                errors.append(
                    f"{evaluation.path}: 'normalization.fields.{name}' uses "
                    f"{rule.name!r} but {schema.path} declares that field as "
                    f"{field.type!r}"
                )


def _check_dataset_against_evaluation(
    dataset: DatasetConfig, evaluation: EvaluationConfig, errors: list[str]
) -> None:
    """Generated date formats must be parseable by the evaluation rules.

    Otherwise date_to_iso would fall back to keep_original and every generated
    date in a non-ISO format would score as a mismatch.
    """
    accepted: set[str] = set()
    for rules in evaluation.field_rules.values():
        for rule in rules:
            if rule.name == "date_to_iso" and rule.input_formats:
                accepted.update(rule.input_formats)
    for rule in evaluation.default_rules:
        if rule.name == "date_to_iso" and rule.input_formats:
            accepted.update(rule.input_formats)
    if not accepted:
        return
    missing = [fmt for fmt in dataset.generator.date_formats if fmt not in accepted]
    if missing:
        errors.append(
            f"{dataset.path}: 'generator.date_formats' entries {missing} are not "
            f"accepted by any date_to_iso rule in {evaluation.path}"
        )


def load_all(
    *,
    model_config_path: Path,
    input_config_path: Path,
    schema_path: Path,
    prompt_path: Path,
    dataset_config_path: Path | None = None,
    evaluation_config_path: Path | None = None,
    web_config_path: Path | None = None,
) -> AppConfig:
    """Load every config a command needs and cross-validate them.

    Model, input, schema and prompt are always required. Dataset, evaluation
    and web configs are loaded only when a path is given, because ``infer`` does
    not need them.
    """
    model = load_model_config(model_config_path)
    input_config = load_input_config(input_config_path)
    schema = load_schema_config(schema_path)
    prompt = load_prompt(prompt_path)
    dataset = (
        load_dataset_config(dataset_config_path)
        if dataset_config_path is not None
        else None
    )
    evaluation = (
        load_evaluation_config(evaluation_config_path)
        if evaluation_config_path is not None
        else None
    )
    web = load_web_config(web_config_path) if web_config_path is not None else None

    errors: list[str] = []
    _check_image_against_input(model, input_config, errors)
    if dataset is not None:
        _check_dataset_against_schema(dataset, schema, errors)
    if evaluation is not None:
        _check_evaluation_against_schema(evaluation, schema, errors)
    if dataset is not None and evaluation is not None:
        _check_dataset_against_evaluation(dataset, evaluation, errors)
    _raise_if_errors(errors)

    unknown: list[str] = []
    for loaded in (model, input_config, schema, dataset, evaluation, web):
        if loaded is not None:
            unknown.extend(loaded.unknown_keys)

    return AppConfig(
        model=model,
        input=input_config,
        schema=schema,
        prompt=prompt,
        dataset=dataset,
        evaluation=evaluation,
        web=web,
        unknown_keys=tuple(unknown),
    )
