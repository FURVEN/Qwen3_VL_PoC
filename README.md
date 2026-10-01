# Qwen3-VL Document Extraction PoC

Extracts a fixed set of fields from document images and PDFs with
`Qwen/Qwen3-VL-8B-Instruct` and scores the result against synthetic ground
truth. `SPEC.md` is the implementation specification; `CLAUDE.md` holds the
working rules. This README documents what exists and how to run it.
**`SETUP_GUIDE.md`** is the step-by-step runbook, in Korean, from unpacking
the archive to a working Web UI on RunPod, with the checks at each gate and
the problems already met along the way. **`HANDOVER.md`** is the starting
point for someone taking over the project: reading order, current status with
its evidence, the next tasks and the decisions still open.

**Synthetic-data results say nothing about accuracy on real business
documents.** No pass/fail verdict is produced anywhere in this project.

## Phase and step status

Phase 1 is the current scope: no tuning, upload a document, get structured JSON.
Phase 2 (LoRA SFT) and Phase 3 (FastAPI backend with a separate frontend) are
conditional follow-ups and are not started.

| Step | Scope | Code | Verified |
|---|---|---|---|
| 1 | Project skeleton, configs, config loader | Done | Local CPU tests |
| 2 | Synthetic dataset generator, privacy scan | Done | Local CPU tests |
| 3 | 8B model loading and single inference | Done | **Pending RunPod** |
| 4 | JSON parsing, schema validation, extraction service | Done | Local CPU tests |
| 5 | Web UI | Done | Local CPU tests; real model pending RunPod |
| 6 | Batch baseline and artifacts | Done | Local CPU tests plus a 100-document dry run with an inference substitute |
| 7 | Automatic evaluation | Done | Local CPU tests |
| 8 | 4B config compatibility | Done | Local CPU tests |
| 9 | Documentation | Done | — |

No step that needs the GPU is closed. Commit `cbf5195` records that a real
two-page invoice sent through the web UI exposed the repeating-rows limit, so
the model has run on a pod at least once, but none of the Step 3 evidence was
recorded in the repository: there is no
`requirements-runpod.lock.txt`, no smoke-test output, no peak VRAM figure, and
no batch run. Every metric in this repository still comes from a test
substitute. `HANDOVER.md` lists what Step 3 has to record.

## Layout

```text
configs/     model, input, schema, dataset, evaluation and web configs
prompts/     prompt templates; each filename is its version (see below)
assets/      the rendering font and its licence
src/         the implementation, one module per responsibility
scripts/     the synthetic dataset generator entry point
data/        generated dataset (git-ignored)
artifacts/   run directories (git-ignored)
tests/       CPU unit tests plus the GPU smoke test
```

| Module | Responsibility |
|---|---|
| `src/config.py` | Load and validate every YAML config, cross-check them, and parse field specifications |
| `src/manifest.py` | The manifest record contract: read, write, validate |
| `src/privacy_scan.py` | Pattern scan that keeps stray personal data out |
| `src/model_loader.py` | The only place a model or processor is loaded |
| `src/inference.py` | Generate and measure; no parsing, no scoring |
| `src/output_parser.py` | Raw response to candidate fields, then schema verdict |
| `src/extraction.py` | The single extraction entry point and its response contract |
| `src/baseline_runner.py` | Batch, ledgers, attempts, resume |
| `src/run_artifacts.py` | Run directories, snapshots, hashes, metadata |
| `src/evaluation.py` | Metrics, per-field CSV, error list, summary |
| `src/web_app.py` | The Gradio adapter; the only module importing Gradio |
| `tests/test_api_drift.py` | Checks the GPU-only tests still match the API |
| `src/cli.py` | Argument parsing and module composition |

`src/manifest.py` is not in the `SPEC.md` 14 file list. It exists because the
generator, the batch runner and evaluation all need the same record contract,
and duplicating it three times was the worse option.

### Prompts

A prompt file is hashed byte for byte and its filename is its version, so a
template is never edited in place: a change is a new file.

| File | Slots | Use it for |
|---|---|---|
| `extraction-v1.txt` | fields | The first template, with no instruction slot. Some tests still use it |
| `extraction-v2.txt` | fields, instruction | Batch baselines and any flat field list. The `SPEC.md` 21 commands use it |
| `extraction-v3.txt` | fields, rows, instruction | The web UI, only when the typed field list has a `[rows]` group |

Do not use v3 with a flat field list. v3 tells the model to answer
`"rows": []` when no rows were requested, and the validator, following
`SPEC.md` 9, reports a `rows` key the specification did not ask for as an
unexpected field. A model that follows the prompt therefore ends every
document as `schema_validation_failed`, and a batch would score zero document
accuracy. How to resolve this is an open question below.

## Local setup

Verified on Windows 11 with CPython 3.14.7. Python 3.11 or newer is required.
The local environment is CPU only: it never downloads model weights.

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python.exe -m pip install -r requirements-local.lock.txt
```

Run the tests from the repository root:

```bash
.venv/Scripts/python.exe -m pytest -q
```

GPU smoke tests are deselected by default through the `gpu` marker.

## Where a test counts as done

| Work | Environment that counts |
|---|---|
| CPU unit tests for steps that need no model | Local, `requirements-local.lock.txt` |
| Model load, inference, peak VRAM, UI against a real model | RunPod 48GB GPU, `requirements-runpod.lock.txt` |

If the same CPU test disagrees between the two environments, neither result
wins: the cause is resolved first, and the step stays open until then.

## Generating the dataset

```bash
python scripts/generate_synthetic_dataset.py --config configs/dataset.yaml --count 20 --seed 20260826
```

`--count` and `--seed` override the config defaults, and the values actually
used are recorded in every manifest record. The generator writes
`data/synthetic/images/`, `data/synthetic/manifest.jsonl` and
`data/synthetic/privacy_scan_report.json`.

The same seed, config, font and Pillow version reproduce the same manifest and
the same image bytes. Different operating systems or rendering library versions
are not guaranteed to match byte for byte, which is why the font path, font hash
and Pillow version are recorded in each record's `generation` block.

Records that trip the privacy scan are excluded from the manifest and listed in
the scan report by rule id and offset. The report never contains the matched
text.

## Running on RunPod

The GPU pod is where model weights, inference and the real UI live. The
ordered procedure with expected outputs is in `SETUP_GUIDE.md`; this section
keeps only the rules.

1. Sync the code with `git pull` or VS Code Remote SSH.
2. Install the GPU stack and pin it. `requirements-runpod.lock.txt` does not
   exist yet; it is produced here from a successful install, because the
   CUDA-matched torch build cannot be chosen from a Windows machine. A baseline
   run on Linux requires this file and will not fall back to the Windows
   lockfile, because snapshotting the wrong one would record an environment the
   run never used.

```bash
pip install -e ".[gpu,web,dev]"
```

```bash
pip freeze --exclude-editable > requirements-runpod.lock.txt
```

3. Record `nvidia-smi`, the driver, CUDA and Python versions.
4. Run the GPU smoke test:

```bash
pytest -q -m gpu -s
```

Model weights download from Hugging Face on first use into the standard cache,
`~/.cache/huggingface/hub`, unless `HF_HOME` or `HF_HUB_CACHE` says otherwise.
Point those at the pod's persistent volume so a restart does not re-download
roughly 17.5 GB. Weights and cache are never committed.

Only privacy-scanned synthetic data may be transferred to the pod.

## Commands

### Single image

```bash
python -m src.cli infer --config configs/model-8b.yaml --schema configs/schema.yaml --prompt prompts/extraction-v2.txt --input-config configs/input.yaml --image data/synthetic/images/SYN-000001.png
```

Prints one extraction response as JSON. Exit code 0 when the status is `ok`, 1
otherwise, 2 for a configuration or model fault.

Add `--instruction "..."`, or `--instruction @notes.txt`, to send an extra
instruction with the request. It needs a template with an
`{{EXTRA_INSTRUCTION}}` slot, and it changes the specification identity, so a
run with an instruction is not comparable to one without.

### Batch baseline

```bash
python -m src.cli baseline --config configs/model-8b.yaml --schema configs/schema.yaml --prompt prompts/extraction-v2.txt --input-config configs/input.yaml --dataset-config configs/dataset.yaml --evaluation-config configs/evaluation.yaml --manifest data/synthetic/manifest.jsonl --split test
```

Resume an interrupted run:

```bash
python -m src.cli baseline --run-id RUN_ID --resume
```

Resume and retry the documents whose latest attempt failed:

```bash
python -m src.cli baseline --run-id RUN_ID --resume --retry-failed
```

Resume takes every config, the prompt, the manifest and the split from the run
directory snapshots, so a config edited since the run started cannot leak in.
Passing `--config`, `--split` or any other input argument with `--resume` is
refused rather than ignored.
It refuses to continue if any snapshot no longer hashes to what the metadata
recorded, and it reuses the recorded `resolved_revision` rather than resolving a
mutable revision again. If the dataset has moved, point at the images with
`--image-root`; each file still has to match the hash in the manifest.

### Evaluate

```bash
python -m src.cli evaluate --run-id RUN_ID
```

Reads only the run directory. Works after the source dataset or the repository
configs have changed.

### Web UI

```bash
python -m src.cli web --config configs/model-8b.yaml --schema configs/schema.yaml --prompt prompts/extraction-v2.txt --input-config configs/input.yaml --web-config configs/web.yaml
```

The screen has three inputs and its guidance is in Korean:

1. **추출할 필드** — the field list, one per line. This decides what is
   extracted; the file passed to `--schema` only supplies the starting value.
2. **추가 지시** — an optional free-text instruction for this request. Enabled
   only when the prompt template has an `{{EXTRA_INSTRUCTION}}` slot.
3. **문서** — one image or PDF.

The field list syntax:

```text
invoice_no              # no type given, so a string
invoice_date
total_amount: number    # string, integer, number, boolean
# lines starting with # are ignored

[rows]                  # everything below repeats, once per table row
line_no
description
unit_price: number
```

Fields above `[rows]` hold one value for the document; fields below hold one
value per row, and the rows come back in `prediction.rows`. A repeating group
needs a template with a `{{SCHEMA_ROWS_JSON}}` slot, which
`prompts/extraction-v3.txt` has.

Rows are the one thing merged differently across PDF pages: a table continues
onto the next page rather than repeating, so rows are appended in page order
and `row_sources` records the page each row came from. Document fields still
take the first non-null value.

A field the document does not have comes back as `null`; nothing has to be
marked optional for that. `required` is never shown to the model, because it
would only push it to invent a value for something the page lacks. The flag
still exists in saved specifications, where it decides which fields
`document_accuracy` counts at evaluation time.

A list that cannot be parsed never reaches the model: every bad line is
reported with its line number and the request stops at `input_error` with code
`invalid_field_spec`.

Field names become JSON keys, so they must be lower case letters, digits and
underscores. Everything else on screen is Korean; `status` and `error.code`
stay in English because they are contract values, not prose.

The UI has no authentication, so the config validator accepts only host
`127.0.0.1`, `share: false` and event concurrency 1. Reach a pod-hosted UI by
forwarding the port from your own machine:

```bash
ssh -L 7860:127.0.0.1:7860 RUNPOD_SSH_TARGET
```

Then open `http://127.0.0.1:7860`. Never expose the port publicly.

Uploads and results are never written to `data/`, `artifacts/` or any history.
Gradio does stage uploads on disk before a handler sees them, so they are
confined to `.runtime/gradio-temp` with a retention policy rather than claimed
to never touch the disk. Log lines carry a request id, an extension, a byte
count, a duration and a status, and never the filename, the image or the
extraction.

### Comparing 4B

Swap one argument; everything else stays identical:

```bash
python -m src.cli baseline --config configs/model-4b.yaml --schema configs/schema.yaml --prompt prompts/extraction-v2.txt --input-config configs/input.yaml --dataset-config configs/dataset.yaml --evaluation-config configs/evaluation.yaml --manifest data/synthetic/manifest.jsonl --split test
```

The two model configs differ only by `model.id`. A comparison run snapshots the
same manifest, schema and prompt, so the metrics tables line up.

## The extraction response contract

`extraction.extract_document()` is the only extraction entry point. The CLI, the
web UI and the batch runner call it; a Phase 3 FastAPI endpoint will call the
same function and return the same body. Its arguments are plain Python values —
`image_bytes`, `filename` and already-loaded config objects — so no framework
object ever reaches it.

### What gets extracted

A **field specification** decides it, and it comes from one of two places:

- a saved file (`configs/schema.yaml`), used by batch runs and evaluation;
- what a user typed into the UI, used per request.

Both become the same runtime `FieldSpec`. The prompt is rendered from it and the
answer is validated against it, so an ad-hoc request is checked for missing
keys, invented keys and wrong types exactly as a saved one is.

Every specification has an identity, carried in `model.schema_version`: a saved
file uses its own `version`, a typed one gets `request:<hash>` covering the
field list, the types, the required flags and the instruction. **Two results are
comparable only when this value matches.** The instruction text itself is not
put in the response; only `model.instruction_provided` and the hash.

Per-document failures come back as data, never as exceptions:

| `status` | `raw_response` | `parsing_success` | `schema_validation_success` | `candidate_fields` | `prediction` |
|---|---|---|---|---|---|
| `ok` | string | `true` | `true` | object | object |
| `parse_failed` | string | `false` | `null` | `null` | `null` |
| `schema_validation_failed` | string | `true` | `false` | object | `null` |
| `input_error` | `null` | `null` | `null` | `null` | `null` |
| `inference_error` | `null` | `null` | `null` | `null` | `null` |

`candidate_fields` is the model's JSON object, unmodified. The parser never
coerces a type, invents a missing key or drops an unexpected one, so a schema
failure can still be analysed and still earns field-level credit at evaluation.

### PDFs and multiple pages

A PDF is rasterised at `input.pdf_render_dpi` and **every page is extracted
separately**, because scanned documents carry no text layer and the model has to
read them as images. The page results are then merged into one document-level
answer, since the schema describes a document and the ground truth has one row
per document.

| Field | Meaning |
|---|---|
| `source.page_count` | Pages in the upload; always 1 for an image file |
| `pages[]` | Each page's own status, candidate, validation, raw response and runtime |
| `candidate_fields` | The merge: per schema key, the first non-null value in page order |
| `field_sources` | Which page each merged value came from |
| `raw_response` | The single page's answer, or `null` when there are several |

A key no page produced stays absent from the merge, so schema validation still
reports it missing; keys outside the schema are carried through rather than
dropped. If one page fails to parse, the other pages' values survive. The
document fails only when no page parsed at all, or when the merged object does
not satisfy the schema. A merged prediction carries the
`merged_from_multiple_pages` warning, and `raw_responses.jsonl` gets one line
per page.

`input.max_pdf_pages` bounds how much work one upload can create; each rendered
page is checked against the same dimension and decode-pixel limits as an image.

Callers that fail before the service function can run — a manifest path that
does not exist, a hash mismatch, an empty upload — must use
`extraction.input_error_response()` rather than assembling a response
themselves, so the contract keeps exactly one implementation.

## Run artifacts

Every batch run creates `artifacts/<run_id>/`:

| File | Contents |
|---|---|
| `manifest.jsonl` | The manifest records for the selected split only |
| `model_config.yaml`, `input.yaml`, `schema.yaml`, `prompt.txt`, `dataset.yaml`, `evaluation.yaml` | Byte copies of what the run used |
| `environment.lock.txt` | The lockfile that described the machine |
| `run_metadata.json` | Model identity, snapshot hashes, environment, counts, timings |
| `predictions.jsonl` | One record per attempt: status, candidate, validation, prediction, runtime |
| `raw_responses.jsonl` | Raw model output, kept apart from the parsed result |
| `errors.jsonl` | One line per failed attempt, written by the runner |
| `metrics.json` | Every metric with its numerator and denominator |
| `field_metrics.csv` | Per-field exact match, missing and hallucination |
| `evaluation_errors.jsonl` | Every field mismatch, original and normalized |
| `summary.md` | The same numbers as a readable report |

`SPEC.md` 13 names the runner's ledger `attempt_errors.jsonl`; the code still
writes `errors.jsonl` (see *Open questions*).

## How the metrics are defined

The choices that are not obvious:

- **Field metrics score `candidate_fields`, not `prediction`.** A document whose
  JSON broke the schema still gets credit for the values it read correctly. A
  model that answers `"KRW 120,000"` where the truth is `120000` fails schema
  validation on the type but matches the field after normalization.
- **`document_accuracy` requires `schema_validation_success`.** A document is
  only correct when its structure is correct too, so the document above is not
  accurate even though every value matched.
- **Pipeline failures** (`input_error`, `inference_error`, `parse_failed`) count
  every field as a miss and the document as inaccurate.
- **Schema-external keys are counted apart** from hallucination, so an invented
  `vat` key never enters the hallucination denominator.
- **Every rate carries its counts**, and is `null` rather than `0` when the
  denominator is zero.
- **p95 is nearest-rank**: the ceil(0.95·N)-th smallest latency.
- **`documents_per_minute`** counts only the documents inferred in that
  invocation, so a resumed run does not report inflated throughput.

Normalization runs identically over the ground truth and the candidate, and only
the rules named in `configs/evaluation.yaml` are applied. No fuzzy matching.

## Configuration

| File | Purpose |
|---|---|
| `configs/model-8b.yaml` | Default model, dtype, device map, generation settings |
| `configs/model-4b.yaml` | Comparison model, identical except `model.id` |
| `configs/input.yaml` | Single source of truth for file validation |
| `configs/schema.yaml` | The fixed extraction schema and its version |
| `configs/dataset.yaml` | Generator, split ratios, privacy scan settings |
| `configs/evaluation.yaml` | Normalization rules and metric options |
| `configs/web.yaml` | UI binding, display options, temp directory policy |

Required keys are validated strictly. Unknown top-level sections and unknown
keys inside a known section are accepted, so Phase 2 can add settings without
breaking Phase 1 loaders; they are reported through `AppConfig.unknown_keys`
rather than ignored silently.

Cross-file checks that run before anything else:

- The inference pixel cap cannot exceed the decode-guard pixel cap.
- The dataset `document_type` must equal the schema `document_type`, and the
  schema the dataset names must be the same schema the run loaded, compared by
  version, document type and field set rather than by path.
- Generated date formats must be parseable by a `date_to_iso` rule, otherwise
  every non-ISO date would score as a mismatch.
- Normalized fields must exist in the schema, and `to_integer` may only be
  applied to an integer field.
- The web UI accepts only `127.0.0.1`, `share: false` and concurrency 1.
- `quantization` must be null, because quantization is not implemented.

Relative paths inside a config resolve against the working directory first, then
the config's own directory, so a copied config tree still validates. Run every
command from the repository root.

## Dependencies

Ranges live in `pyproject.toml`; exact versions live in the lockfiles.

| Package | Why |
|---|---|
| PyYAML | Every config and the schema are YAML |
| Pillow | Image decode and validation; synthetic document rendering |
| pypdfium2 | Rasterises PDF pages; scanned documents have no text layer |
| pytest | Unit tests and the GPU marker |
| gradio | The Phase 1 web UI, confined to `src/web_app.py` |
| transformers, torch, torchvision, accelerate | GPU inference, RunPod only |

Checked against PyPI on 2026-09-02: `transformers` 5.16.1 and `gradio` 6.26.0
both exist and are not yanked. Qwen3-VL needs `transformers` 4.57 or newer. The
5.16.1 pin is provisional until the RunPod smoke test confirms it against the
CUDA build of PyTorch.

`assets/fonts/DejaVuSans.ttf` comes from the DejaVu fonts 2.37 release; the
licence is stored beside it.

## Privacy

The dataset, the manifest, batch runs, artifacts and git hold **only synthetic
data**. Real customer, employee or supplier documents must never enter them,
including masked or pseudonymised copies. `data/synthetic/` and `artifacts/`
are never committed.

**Single uploads through the web UI are the one exception**: real business
documents may be processed there. Two things follow from that.

- The upload is sent to whatever machine runs the model. With no local GPU that
  machine is the RunPod pod, so only upload documents you are cleared to send
  there. "It is only local testing" is not true unless the model is genuinely
  running locally.
- Nothing is kept. Uploads and results are never written to `data/`,
  `artifacts/` or any history, and the log line carries only a request id, an
  extension, a byte count, a duration and a status. Gradio does stage uploads on
  disk before a handler sees them; those are confined to `.runtime/gradio-temp`
  with a retention policy.

An uploaded document must never be copied into the synthetic dataset or used as
ground truth. The authoritative rules are in `SPEC.md` 4 and `CLAUDE.md`.

## Known limitations

- **No recorded run against real weights.** There is no evidence in the
  repository about extraction quality, latency or VRAM. Every metric the
  pipeline can produce today comes from a test substitute.
- `requirements-runpod.lock.txt` does not exist yet; Step 3 produces it.
- Step 3 also owes a note here on whether the Qwen3-VL chat template inserts a
  default system prompt, and what it says (`SPEC.md` 18). The hash is already
  recorded as `chat_template_hash`; the rendered text has not been inspected.
- Row fields (`[rows]`) exist only in the web UI's typed field list. A saved
  schema file cannot declare them, so `infer`, batch runs and evaluation stay
  flat, and there is no row-level ground truth or metric.
- DejaVu Sans has no Hangul glyphs. The current schema and labels are ASCII, so
  this does not bite. Korean text would need Noto Sans CJK KR added to
  `assets/fonts/` and selected through `generator.font.path`; the generator
  refuses to render a character the font does not cover.
- Generated invoice totals stay below ten digits. A larger range would start
  tripping the `account_candidate` privacy rule, which treats any 10-to-16-digit
  run as a possible account number.
- The privacy scan is a mistake-catcher, not a legal anonymity test.
- Batch runs read the field list from `--schema`, not from the UI, because
  ground truth is keyed to a fixed field set. Only the UI decides fields per
  request.
- Batch inference is sequential and single-process by design.
- An exception that escapes the service function is recorded as
  `inference_error` and the batch continues. A fault that hits every
  document therefore shows up as 100 identical errors, not a crash.
- PDF pages are merged with a first-non-null rule. A document that repeats a
  field with different values on different pages keeps the earliest one; the
  others are visible in `pages[]` but not in the merge.
- The synthetic dataset is images only. PDF handling is exercised by tests
  and by uploads, not by the generator.

## Open questions

Where the code and `SPEC.md` disagree, the code was left as it is and the
difference is listed here, because `CLAUDE.md` forbids settling it silently.

- **v3 prompt with a flat field list.** See *Prompts* above. Either a new
  template stops asking for `"rows": []` when no rows were requested, or
  `SPEC.md` 9 is changed to accept an empty `rows` key. Until then use v2 for
  flat lists.
- **Runner error ledger name.** The code writes `errors.jsonl`; `SPEC.md` 13
  and 18 call it `attempt_errors.jsonl`. The contents match the SPEC.
- **Resume dataset flag.** The code has `--image-root`; `SPEC.md` 13 and 21
  call it `--dataset-root`. The behaviour matches the SPEC: relative image
  paths are re-based and every image hash is checked again.
- `SPEC.md` 14 lists neither `prompts/extraction-v3.txt` nor
  `src/manifest.py`. Confirm them as additions to the structure.
- `configs/web.yaml` exposes `analytics_enabled`. It is false and validated as a
  boolean, but unlike host and share it is not forced, because `SPEC.md` 11 does
  not list it as a fixed value. Should it be forced?
- The accepted normalization rule names are fixed in `src/config.py` from
  `SPEC.md` 12, because adding a rule means adding code. Confirm that reading.
- Is a real 4B comparison run wanted, or is config compatibility enough?

## Phase 2 and 3 extension points

Phase 1 was written so these do not require reshaping existing code. The full
list is `SPEC.md` 2.4 and 22.

| Phase | Change | What Phase 1 already guarantees |
|---|---|---|
| 2 | Adapter loading | Every model load goes through `model_loader`; nothing else touches Transformers |
| 2 | Training data conversion | The manifest record contract is stable and additive only |
| 2 | Base vs adapter comparison | Evaluation reads run artifacts only, so both runs score identically |
| 3 | FastAPI backend | The extraction order lives only in `extract_document`; the response is already the HTTP body |
| 3 | HTTP error mapping | Failures are already `status` and `error` data, not exceptions |
| 3 | Separate frontend | The response already carries model, prompt and schema identity |
| 3 | Removing the UI | Gradio is imported by `src/web_app.py` alone; a test enforces this |
