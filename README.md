# Qwen3-VL Document Extraction PoC

Extracts fixed schema fields from document images with `Qwen/Qwen3-VL-8B-Instruct`
and compares the result against synthetic ground truth. `SPEC.md` is the
implementation specification and `CLAUDE.md` holds the working rules.

Synthetic-data results say nothing about accuracy on real business documents.

## Phase and step status

Phase 1 is the current scope: no tuning, upload a document, get structured JSON.
Phase 2 (LoRA SFT) and Phase 3 (FastAPI backend with a separate frontend) are
conditional follow-ups and are not started.

| Step | Scope | Status |
|---|---|---|
| 1 | Project skeleton, configs, config loader | Done |
| 2 | Synthetic dataset generator | Not started |
| 3 | 8B model loading and single inference | Not started |
| 4 | JSON parsing, schema validation, extraction service | Not started |
| 5 | Web UI | Not started |
| 6 | Batch baseline and artifacts | Not started |
| 7 | Automatic evaluation | Not started |
| 8 | 4B config compatibility | Not started |
| 9 | Documentation | Not started |

Only `src/config.py` exists so far. The other modules listed in `SPEC.md` 14
arrive with the step that needs them, so there are no empty stubs.

## Local setup

Verified on Windows 11 with CPython 3.14.7. Python 3.11 or newer is required.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-local.lock.txt
```

Run the unit tests from the repository root:

```bash
.venv/Scripts/python.exe -m pytest -q
```

The local environment is CPU only. It never downloads model weights. GPU smoke
tests run on RunPod and are deselected by default through the `gpu` marker.

## Where tests count as done

| Work | Environment that counts |
|---|---|
| CPU unit tests for steps that need no model | Local, `requirements-local.lock.txt` |
| Model load, inference, peak VRAM, web UI against a real model | RunPod L40S 48GB, `requirements-runpod.lock.txt` |

If the same CPU test disagrees between the two environments, neither result
wins. The cause is resolved first and the step stays open until then.

## Configuration

| File | Purpose |
|---|---|
| `configs/model-8b.yaml` | Default model, dtype, device map, generation settings |
| `configs/model-4b.yaml` | Optional comparison model, identical except `model.id` |
| `configs/input.yaml` | Single source of truth for upload and file validation |
| `configs/schema.yaml` | Fixed extraction schema and its version |
| `configs/dataset.yaml` | Synthetic generator, split ratios, privacy scan settings |
| `configs/evaluation.yaml` | Normalization rules and metric options |
| `configs/web.yaml` | Phase 1 web UI binding and display options |
| `prompts/extraction-v1.txt` | The only prompt template; version is the file stem |

`src/config.py` loads and validates these. Required keys are strict about type
and range. Unknown top-level sections and unknown keys inside a known section
are accepted so Phase 2 can add settings without breaking Phase 1 loaders; they
are reported through `AppConfig.unknown_keys` rather than ignored silently.

Cross-file checks that run today:

- The inference pixel cap cannot exceed the decode-guard pixel cap.
- The dataset `document_type` must equal the schema `document_type`, and the
  dataset must point at the same schema file the run loaded.
- Every normalized field must exist in the schema, and `to_integer` may only be
  applied to an integer field.
- The web UI accepts only host `127.0.0.1`, `share: false` and event
  concurrency 1, because it has no authentication.
- `quantization` must be null, because quantization is not implemented.

Relative paths inside a config resolve against the current working directory,
so run every command from the repository root.

## Dependencies

Ranges live in `pyproject.toml`; exact versions live in the lockfiles.

| Package | Why |
|---|---|
| PyYAML | Every config and the schema are YAML |
| Pillow | Image decode plus format, dimension and pixel checks; synthetic rendering |
| pytest | Unit tests and the GPU smoke marker |
| transformers, torch, torchvision, accelerate | GPU inference, RunPod only |
| gradio | Phase 1 web UI, confined to `src/web_app.py` |

Version checks on 2026-09-02 against PyPI: `transformers` 5.16.1 and `gradio`
6.26.0 both exist and are not yanked. Qwen3-VL needs `transformers` 4.57 or
newer. The 5.16.1 pin is provisional until the RunPod smoke test in Step 3
confirms it against the CUDA build of PyTorch.

## Privacy

Only fully synthetic data is used. Real customer, employee or supplier
documents must not enter this repository or RunPod, including masked copies.
`data/synthetic/` and `artifacts/` are never committed. The full rules are in
`SPEC.md` 4 and `CLAUDE.md`.

## Known limitations

- Nothing has run against a real model yet. There is no evidence about
  extraction quality, latency or VRAM.
- `requirements-runpod.lock.txt` does not exist yet. It is produced in Step 3
  from a successful RunPod install, because the exact CUDA-matched torch build
  cannot be chosen from a Windows machine.
- The local lockfile omits gradio until Step 5 needs it.
- `assets/fonts/` is empty. `configs/dataset.yaml` points at
  `assets/fonts/DejaVuSans.ttf`, which Step 2 adds together with its license.
  Font existence is therefore checked by the generator in Step 2, not by the
  config loader today.
- DejaVu Sans has no Hangul glyphs. The current schema and labels are ASCII, so
  this does not bite yet. Korean text would need Noto Sans CJK KR added to
  `assets/fonts/`.

## Open questions

- `configs/web.yaml` exposes `analytics_enabled`. It is set to false and is
  validated as a boolean, but unlike host and share it is not forced, because
  `SPEC.md` 11 does not list it as a fixed value. Confirm whether it should be
  forced to false.
- The set of accepted normalization rule names is fixed in `src/config.py` from
  `SPEC.md` 12. Adding a rule means adding code, so the list is deliberately not
  configurable. Confirm this reading.
- Whether a 4B comparison run is actually wanted, or whether config
  compatibility alone is enough.
