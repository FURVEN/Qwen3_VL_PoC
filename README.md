# Qwen3-VL 문서 정보 추출 PoC

`Qwen/Qwen3-VL-8B-Instruct`로 문서 이미지와 PDF에서 정해진 필드를 추출하고, 그
결과를 합성 Ground Truth와 비교해 점수를 매긴다. 구현 명세는 `SPEC.md`, 작업 규칙은
`CLAUDE.md`에 있다. 이 README는 무엇이 구현되어 있고 어떻게 실행하는지를 정리한다.
**`SETUP_GUIDE.md`**는 압축본을 푸는 것부터 RunPod에서 Web UI가 동작하기까지의
단계별 절차서로, 게이트마다 확인할 값과 이미 겪은 문제를 함께 담고 있다.
**`HANDOVER.md`**는 프로젝트를 이어받는 사람의 출발점으로, 읽는 순서, 근거가 붙은
현재 상태, 다음 작업, 아직 열려 있는 결정을 정리한다.

**합성 데이터 결과는 실제 업무 문서에서의 정확도에 대해 아무것도 말해 주지 않는다.**
이 프로젝트 어디에서도 합격/불합격 판정을 내리지 않는다.

## Phase와 Step 상태

현재 범위는 Phase 1이다. 튜닝 없이 문서를 업로드하면 구조화 JSON을 얻는다.
Phase 2(LoRA SFT)와 Phase 3(FastAPI 백엔드와 분리된 Frontend)는 조건부 후속
단계이며 시작하지 않았다.

| Step | 범위 | 코드 | 검증 |
|---|---|---|---|
| 1 | 프로젝트 골격, Config, Config Loader | 완료 | 로컬 CPU 테스트 |
| 2 | 합성 Dataset Generator, Privacy Scan | 완료 | 로컬 CPU 테스트 |
| 3 | 8B 모델 로드와 단건 Inference | 완료 | **RunPod 검증 대기** |
| 4 | JSON Parsing, Schema Validation, Extraction Service | 완료 | 로컬 CPU 테스트 |
| 5 | Web UI | 완료 | 로컬 CPU 테스트. 실제 모델 검증은 RunPod 대기 |
| 6 | Batch Baseline과 Artifact | 완료 | 로컬 CPU 테스트와 Inference 대체물을 이용한 100건 Dry Run |
| 7 | 자동 평가 | 완료 | 로컬 CPU 테스트 |
| 8 | 4B Config 호환성 | 완료 | 로컬 CPU 테스트 |
| 9 | 문서화 | 완료 | — |

GPU가 필요한 Step은 하나도 닫히지 않았다. Commit `cbf5195`에는 실제 2페이지
인보이스를 Web UI로 보냈다가 반복 행(Repeating Rows) 한계가 드러난 기록이 있으므로
모델이 Pod에서 최소 한 번은 실행되었다. 그러나 Step 3의 근거는 저장소에 하나도
기록되지 않았다. `requirements-runpod.lock.txt`도, Smoke Test 출력도, Peak VRAM
수치도, Batch Run도 없다. 이 저장소의 모든 Metric은 여전히 테스트 대체물에서 나온
값이다. Step 3에서 기록해야 할 항목은 `HANDOVER.md`에 있다.

## 디렉터리 구조

```text
configs/     model, input, schema, dataset, evaluation, web Config
prompts/     Prompt Template. 파일명이 곧 Version (아래 참고)
assets/      렌더링용 폰트와 라이선스
src/         구현. 책임 하나당 모듈 하나
scripts/     합성 Dataset Generator Entry Point
data/        생성된 Dataset (git-ignored)
artifacts/   Run Directory (git-ignored)
tests/       CPU Unit Test와 GPU Smoke Test
```

| 모듈 | 책임 |
|---|---|
| `src/config.py` | 모든 YAML Config 로드·검증, 파일 간 교차 검증, Field Specification 파싱 |
| `src/manifest.py` | Manifest Record 계약: 읽기, 쓰기, 검증 |
| `src/privacy_scan.py` | 개인정보가 섞여 들어오지 않도록 하는 패턴 검사 |
| `src/model_loader.py` | Model과 Processor를 로드하는 유일한 위치 |
| `src/inference.py` | 생성과 측정만 담당. Parsing과 채점은 하지 않음 |
| `src/output_parser.py` | Raw Response → Candidate Fields → Schema 판정 |
| `src/extraction.py` | 유일한 추출 진입점과 Response 계약 |
| `src/baseline_runner.py` | Batch, Ledger, Attempt, Resume |
| `src/run_artifacts.py` | Run Directory, Snapshot, Hash, Metadata |
| `src/evaluation.py` | Metric, 필드별 CSV, 오류 목록, Summary |
| `src/web_app.py` | Gradio Adapter. Gradio를 import하는 유일한 모듈 |
| `tests/test_api_drift.py` | GPU 전용 테스트가 현재 API와 맞는지 확인 |
| `src/cli.py` | 인자 파싱과 모듈 조합 |

`src/manifest.py`는 `SPEC.md` 14절의 파일 목록에 없다. Generator, Batch Runner,
Evaluation이 모두 같은 Record 계약을 필요로 하고, 이를 세 곳에 중복하는 쪽이 더
나쁜 선택이었기 때문에 추가했다.

### Prompt

Prompt 파일은 Byte 단위로 Hash를 계산하고 파일명이 곧 Version이다. 따라서 Template을
그 자리에서 수정하지 않는다. 변경은 새 파일로 만든다.

| 파일 | Slot | 용도 |
|---|---|---|
| `extraction-v1.txt` | fields | 추가 지시 Slot이 없는 최초 Template. 일부 테스트가 아직 사용 |
| `extraction-v2.txt` | fields, instruction | Batch Baseline과 모든 평면(Flat) 필드 목록. `SPEC.md` 21절 명령이 사용 |
| `extraction-v3.txt` | fields, rows, instruction | Web UI에서 입력한 필드 목록에 `[rows]` 그룹이 있을 때만 사용 |

평면 필드 목록에는 v3를 쓰지 않는다. v3는 행을 요청하지 않았을 때 `"rows": []`로
답하라고 모델에 지시하는데, Validator는 `SPEC.md` 9절에 따라 명세가 요청하지 않은
`rows` Key를 예상치 못한 필드로 보고한다. 그래서 Prompt를 충실히 따르는 모델은 모든
문서가 `schema_validation_failed`로 끝나고, Batch의 Document Accuracy는 0이 된다.
해결 방법은 아래 미결 사항에 정리했다.

## 로컬 환경 설정

Windows 11, CPython 3.14.7에서 확인했다. Python 3.11 이상이 필요하다.
로컬 환경은 CPU 전용이며 Model Weight를 내려받지 않는다.

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python.exe -m pip install -r requirements-local.lock.txt
```

저장소 루트에서 테스트를 실행한다.

```bash
.venv/Scripts/python.exe -m pytest -q
```

GPU Smoke Test는 `gpu` Marker로 기본 실행에서 제외된다.

## 테스트 완료 근거가 되는 환경

| 작업 | 근거로 인정되는 환경 |
|---|---|
| 모델이 필요 없는 Step의 CPU Unit Test | 로컬, `requirements-local.lock.txt` |
| 모델 로드, Inference, Peak VRAM, 실제 모델을 붙인 UI | RunPod 48GB GPU, `requirements-runpod.lock.txt` |

같은 CPU 테스트가 두 환경에서 다른 결과를 내면 어느 쪽도 우선하지 않는다. 먼저
원인을 해소하고, 그 전까지 해당 Step은 열린 상태로 둔다.

## Dataset 생성

```bash
python scripts/generate_synthetic_dataset.py --config configs/dataset.yaml --count 20 --seed 20260826
```

`--count`와 `--seed`는 Config 기본값을 덮어쓰며, 실제로 사용한 값은 모든 Manifest
Record에 기록된다. Generator는 `data/synthetic/images/`,
`data/synthetic/manifest.jsonl`, `data/synthetic/privacy_scan_report.json`을
생성한다.

Seed, Config, 폰트, Pillow 버전이 같으면 같은 Manifest와 같은 이미지 Byte가
재현된다. 운영체제나 렌더링 라이브러리 버전이 다르면 Byte 단위 일치를 보장하지
않으며, 그래서 각 Record의 `generation` 블록에 폰트 경로, 폰트 Hash, Pillow 버전을
기록한다.

Privacy Scan에 걸린 Record는 Manifest에서 제외되고, Scan Report에 Rule ID와
Offset으로만 기록된다. Report에는 매칭된 텍스트를 절대 남기지 않는다.

## RunPod에서 실행

Model Weight, Inference, 실제 UI는 GPU Pod에서 동작한다. 기대 출력이 포함된 순서별
절차는 `SETUP_GUIDE.md`에 있고, 이 절에는 규칙만 남긴다.

1. `git pull` 또는 VS Code Remote SSH로 코드를 동기화한다.
2. GPU 스택을 설치하고 버전을 고정한다. `requirements-runpod.lock.txt`는 아직 없다.
   CUDA에 맞는 torch 빌드는 Windows에서 고를 수 없으므로, 이 파일은 여기서 설치에
   성공한 뒤 만든다. Linux에서 Baseline을 실행할 때는 이 파일이 반드시 있어야 하며
   Windows Lockfile로 대체하지 않는다. 다른 Lockfile을 Snapshot하면 실제로 쓰지 않은
   환경이 기록되기 때문이다.

```bash
pip install -e ".[gpu,web,dev]"
```

```bash
pip freeze --exclude-editable > requirements-runpod.lock.txt
```

3. `nvidia-smi` 출력과 Driver, CUDA, Python 버전을 기록한다.
4. GPU Smoke Test를 실행한다.

```bash
pytest -q -m gpu -s
```

Model Weight는 처음 사용할 때 Hugging Face에서 표준 캐시인
`~/.cache/huggingface/hub`로 내려받는다. `HF_HOME` 또는 `HF_HUB_CACHE`를 지정하면
그 위치를 따른다. Pod를 재시작해도 약 17.5 GB를 다시 받지 않도록 이 경로를 Pod의
Persistent Volume으로 지정한다. Weight와 캐시는 commit하지 않는다.

Pod로 전송할 수 있는 데이터는 Privacy Scan을 통과한 합성 데이터뿐이다.

## 명령

### 단일 이미지

```bash
python -m src.cli infer --config configs/model-8b.yaml --schema configs/schema.yaml --prompt prompts/extraction-v2.txt --input-config configs/input.yaml --image data/synthetic/images/SYN-000001.png
```

Extraction Response 하나를 JSON으로 출력한다. 종료 코드는 status가 `ok`이면 0,
그 외에는 1, Config 또는 모델 오류이면 2다.

`--instruction "..."` 또는 `--instruction @notes.txt`를 붙이면 요청에 추가 지시를
함께 보낸다. `{{EXTRA_INSTRUCTION}}` Slot이 있는 Template이 필요하며, 명세
식별값(Specification Identity)이 바뀌므로 추가 지시가 있는 실행과 없는 실행은
비교할 수 없다.

### Batch Baseline

```bash
python -m src.cli baseline --config configs/model-8b.yaml --schema configs/schema.yaml --prompt prompts/extraction-v2.txt --input-config configs/input.yaml --dataset-config configs/dataset.yaml --evaluation-config configs/evaluation.yaml --manifest data/synthetic/manifest.jsonl --split test
```

중단된 실행 재개:

```bash
python -m src.cli baseline --run-id RUN_ID --resume
```

재개하면서 마지막 Attempt가 실패한 문서를 재시도:

```bash
python -m src.cli baseline --run-id RUN_ID --resume --retry-failed
```

Resume은 모든 Config, Prompt, Manifest, Split을 Run Directory의 Snapshot에서 가져오므로
실행 시작 후 수정된 Config가 섞여 들어오지 않는다. `--resume`과 함께 `--config`,
`--split` 같은 입력 인자를 넘기면 무시하지 않고 거부한다.
Snapshot 중 하나라도 Metadata에 기록된 Hash와 다르면 계속 진행하지 않으며, 가변
Revision을 다시 resolve하지 않고 기록된 `resolved_revision`을 재사용한다. Dataset
위치가 바뀌었으면 `--image-root`로 이미지 위치를 지정한다. 각 파일은 여전히
Manifest의 Hash와 일치해야 한다.

### 평가

```bash
python -m src.cli evaluate --run-id RUN_ID
```

Run Directory만 읽는다. 원본 Dataset이나 저장소 Config가 바뀐 뒤에도 동작한다.

### Web UI

```bash
python -m src.cli web --config configs/model-8b.yaml --schema configs/schema.yaml --prompt prompts/extraction-v2.txt --input-config configs/input.yaml --web-config configs/web.yaml
```

화면에는 입력이 세 개 있고 안내 문구는 한국어다.

1. **추출할 필드** — 한 줄에 하나씩 쓰는 필드 목록. 무엇을 추출할지는 이 값이
   결정하며, `--schema`로 넘긴 파일은 초기값만 제공한다.
2. **추가 지시** — 이번 요청에만 적용할 선택적 자유 텍스트 지시. Prompt Template에
   `{{EXTRA_INSTRUCTION}}` Slot이 있을 때만 활성화된다.
3. **문서** — 이미지 또는 PDF 한 개.

필드 목록 문법:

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

`[rows]` 위의 필드는 문서당 값 하나, 아래의 필드는 행마다 값 하나를 가지며 행은
`prediction.rows`로 반환된다. 반복 그룹에는 `{{SCHEMA_ROWS_JSON}}` Slot이 있는
Template이 필요하며 `prompts/extraction-v3.txt`가 이를 갖고 있다.

PDF 페이지 간 병합 방식이 다른 것은 행뿐이다. 표는 다음 페이지에서 반복되는 것이
아니라 이어지므로, 행은 페이지 순서대로 이어 붙이고 `row_sources`에 각 행이 나온
페이지를 기록한다. 문서 필드는 여전히 처음 나온 null이 아닌 값을 취한다.

문서에 없는 필드는 `null`로 반환된다. 이를 위해 필드를 선택 항목으로 표시할 필요는
없다. `required`는 모델에 보여 주지 않는다. 보여 주면 페이지에 없는 값을 지어내도록
부추길 뿐이기 때문이다. 이 Flag는 저장된 명세에는 여전히 존재하며, 평가 시
`document_accuracy`가 어떤 필드를 집계할지 결정한다.

파싱할 수 없는 목록은 모델에 전달되지 않는다. 잘못된 줄마다 줄 번호와 함께 보고하고,
요청은 `input_error` 상태와 `invalid_field_spec` 코드로 중단된다.

필드 이름은 JSON Key가 되므로 소문자, 숫자, 밑줄만 쓸 수 있다. 화면의 나머지 문구는
모두 한국어이며, `status`와 `error.code`는 설명 문구가 아니라 계약 값이므로 영어로
유지한다.

UI에는 인증이 없으므로 Config Validator는 host `127.0.0.1`, `share: false`, Event
동시성 1만 허용한다. Pod에서 띄운 UI에는 자신의 PC에서 Port Forwarding으로 접속한다.

```bash
ssh -L 7860:127.0.0.1:7860 RUNPOD_SSH_TARGET
```

그다음 `http://127.0.0.1:7860`을 연다. Port를 외부에 공개하지 않는다.

업로드와 결과는 `data/`, `artifacts/` 또는 어떤 이력에도 저장하지 않는다. 다만
Gradio는 Handler가 받기 전에 업로드를 디스크에 임시로 저장하므로, 디스크에 전혀
닿지 않는다고 주장하는 대신 보존 정책이 적용된 `.runtime/gradio-temp`로 격리한다.
로그에는 Request ID, 확장자, Byte 크기, 처리 시간, 상태만 남기며 파일명, 이미지,
추출 결과는 남기지 않는다.

#### 로컬에서 화면만 확인 (모델 없음)

위 `web` 명령은 모델부터 로드하므로 로컬에서 실행하지 않는다. 화면 배치나 문구만
확인하려면 모델 없는 가짜 Bundle로 `web_app.launch()`를 직접 부른다. 저장소 기능이
아니라 로컬 확인용 스크립트이므로 Git에서 제외되는 `.runtime/ui_preview.py`에 저장한다.

```python
"""Show the web UI locally without loading a model (layout check only)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from src import config, model_loader, web_app

app = config.load_all(
    model_config_path=Path("configs/model-8b.yaml"),
    input_config_path=Path("configs/input.yaml"),
    schema_path=Path("configs/schema.yaml"),
    prompt_path=Path("prompts/extraction-v2.txt"),
    web_config_path=Path("configs/web.yaml"),
)

# A bundle with no model: the screen builds, but an extraction cannot run.
bundle = model_loader.ModelBundle(
    model=None,
    processor=None,
    model_id=app.model.model.id,
    requested_revision="preview",
    resolved_revision="preview-no-model",
    model_class="none",
    processor_class="none",
    dtype="none",
    device="cpu",
    device_map={},
    cpu_or_disk_offload=False,
    attn_implementation="none",
    effective_generation_config={},
    chat_template_sha256="none",
    load_ms=0,
)

if __name__ == "__main__":
    web_app.launch(
        bundle=bundle,
        default_field_spec=app.schema.to_field_spec(),
        prompt=app.prompt,
        input_config=app.input,
        web_config=app.web,
    )
```

저장소 루트에서 실행하고 `http://127.0.0.1:7860`을 연다. 종료는 `Ctrl+C`다.

```bash
.venv/Scripts/python.exe .runtime/ui_preview.py
```

필드 목록 파싱, 업로드 검증(확장자·크기·형식·해상도), Prompt 렌더링까지는 실제로
동작한다. 추출을 실행하면 모델이 없으므로 `inference_error` /
`inference_failed`("torch is required for inference")가 표시되는 것이 정상이다.
`web.yaml`의 `127.0.0.1`, `share: false`, Temp 격리 설정은 그대로 적용된다. 실제
추출 결과 확인은 RunPod에서만 한다.

### 4B 비교

인자 하나만 바꾸고 나머지는 동일하게 유지한다.

```bash
python -m src.cli baseline --config configs/model-4b.yaml --schema configs/schema.yaml --prompt prompts/extraction-v2.txt --input-config configs/input.yaml --dataset-config configs/dataset.yaml --evaluation-config configs/evaluation.yaml --manifest data/synthetic/manifest.jsonl --split test
```

두 모델 Config는 `model.id`만 다르다. 비교 실행은 같은 Manifest, Schema, Prompt를
Snapshot하므로 Metric 표를 그대로 나란히 비교할 수 있다.

## Extraction Response 계약

`extraction.extract_document()`가 유일한 추출 진입점이다. CLI, Web UI, Batch Runner가
이 함수를 호출하며, Phase 3의 FastAPI Endpoint도 같은 함수를 호출해 같은 Body를
반환할 것이다. 인자는 `image_bytes`, `filename`, 이미 로드된 Config 객체 같은 일반
Python 값이므로 Framework 객체가 이 함수에 도달하지 않는다.

### 무엇을 추출하는가

**Field Specification**이 결정하며, 다음 두 곳 중 하나에서 온다.

- 저장된 파일(`configs/schema.yaml`): Batch 실행과 평가에서 사용
- 사용자가 UI에 입력한 값: 요청 단위로 사용

둘 다 같은 Runtime `FieldSpec`이 된다. Prompt는 이것으로부터 렌더링되고 응답도 이것을
기준으로 검증되므로, 즉석 요청도 저장된 명세와 똑같이 누락 Key, 지어낸 Key, 잘못된
Type을 검사받는다.

모든 명세에는 식별값이 있고 `model.schema_version`에 담긴다. 저장된 파일은 자신의
`version`을 쓰고, 입력한 명세는 필드 목록, Type, required Flag, 추가 지시를 포괄하는
`request:<hash>`를 받는다. **이 값이 일치할 때만 두 결과를 비교할 수 있다.** 추가
지시 원문은 Response에 넣지 않고 `model.instruction_provided`와 Hash만 남긴다.

문서 단위 실패는 예외가 아니라 데이터로 반환된다.

| `status` | `raw_response` | `parsing_success` | `schema_validation_success` | `candidate_fields` | `prediction` |
|---|---|---|---|---|---|
| `ok` | string | `true` | `true` | object | object |
| `parse_failed` | string | `false` | `null` | `null` | `null` |
| `schema_validation_failed` | string | `true` | `false` | object | `null` |
| `input_error` | `null` | `null` | `null` | `null` | `null` |
| `inference_error` | `null` | `null` | `null` | `null` | `null` |

`candidate_fields`는 수정하지 않은 모델의 JSON 객체다. Parser는 Type을 강제 변환하거나
누락된 Key를 만들어 넣거나 예상치 못한 Key를 버리지 않는다. 그래서 Schema 실패도
분석할 수 있고, 평가에서 필드 단위 점수도 받을 수 있다.

### PDF와 여러 페이지

PDF는 `input.pdf_render_dpi`로 래스터화하고 **모든 페이지를 따로 추출한다**. 스캔
문서에는 텍스트 레이어가 없어 모델이 이미지로 읽어야 하기 때문이다. 이후 Schema는
문서 하나를 기술하고 Ground Truth도 문서당 한 행이므로, 페이지 결과를 문서 단위
응답 하나로 병합한다.

| 필드 | 의미 |
|---|---|
| `source.page_count` | 업로드의 페이지 수. 이미지 파일은 항상 1 |
| `pages[]` | 페이지별 status, Candidate, Validation, Raw Response, Runtime |
| `candidate_fields` | 병합 결과. Schema Key마다 페이지 순서상 처음 나온 null이 아닌 값 |
| `field_sources` | 병합된 각 값이 나온 페이지 |
| `raw_response` | 단일 페이지면 그 응답, 여러 페이지면 `null` |

어느 페이지도 만들지 않은 Key는 병합 결과에 없으므로 Schema Validation에서 여전히
누락으로 보고된다. Schema 밖의 Key는 버리지 않고 그대로 전달한다. 한 페이지가 Parsing에
실패해도 다른 페이지의 값은 유지된다. 문서는 Parsing에 성공한 페이지가 하나도 없거나
병합 결과가 Schema를 만족하지 못할 때만 실패한다. 병합된 Prediction에는
`merged_from_multiple_pages` 경고가 붙고, `raw_responses.jsonl`에는 페이지마다 한 줄씩
기록된다.

`input.max_pdf_pages`는 업로드 하나가 만들 수 있는 작업량의 상한이다. 렌더링된 각
페이지는 이미지와 같은 Dimension 및 Decode Pixel 제한으로 검사한다.

서비스 함수를 호출하기 전에 실패하는 호출부(존재하지 않는 Manifest 경로, Hash
불일치, 빈 업로드)는 Response를 직접 조립하지 않고 `extraction.input_error_response()`를
사용해야 한다. 그래야 계약의 구현이 정확히 하나로 유지된다.

## Run Artifact

모든 Batch 실행은 `artifacts/<run_id>/`를 만든다.

| 파일 | 내용 |
|---|---|
| `manifest.jsonl` | 선택한 Split의 Manifest Record만 |
| `model_config.yaml`, `input.yaml`, `schema.yaml`, `prompt.txt`, `dataset.yaml`, `evaluation.yaml` | 실행에 사용한 파일의 Byte 복사본 |
| `environment.lock.txt` | 실행 장비를 기술한 Lockfile |
| `run_metadata.json` | 모델 식별 정보, Snapshot Hash, 환경, 건수, 소요 시간 |
| `predictions.jsonl` | Attempt마다 한 Record: status, Candidate, Validation, Prediction, Runtime |
| `raw_responses.jsonl` | Parsing 결과와 분리해 보관하는 모델 원본 출력 |
| `errors.jsonl` | 실패한 Attempt마다 한 줄. Runner가 기록 |
| `metrics.json` | 모든 Metric과 분자·분모 |
| `field_metrics.csv` | 필드별 Exact Match, Missing, Hallucination |
| `evaluation_errors.jsonl` | 모든 필드 불일치. 원본 값과 정규화 값 |
| `summary.md` | 같은 수치를 읽기 쉬운 보고서로 정리 |

`SPEC.md` 13절은 Runner의 Ledger 이름을 `attempt_errors.jsonl`로 정하지만 코드는
아직 `errors.jsonl`을 쓴다(*미결 사항* 참고).

## Metric 정의

자명하지 않은 선택은 다음과 같다.

- **필드 Metric은 `prediction`이 아니라 `candidate_fields`로 채점한다.** JSON이
  Schema를 어긴 문서도 올바르게 읽은 값에 대해서는 점수를 받는다. 정답이 `120000`인데
  `"KRW 120,000"`으로 답한 모델은 Type 때문에 Schema Validation에는 실패하지만,
  정규화 후에는 필드가 일치한다.
- **`document_accuracy`는 `schema_validation_success`를 전제로 한다.** 구조까지
  맞아야 올바른 문서이므로, 위 문서는 모든 값이 일치해도 정확한 문서로 치지 않는다.
- **Pipeline 실패**(`input_error`, `inference_error`, `parse_failed`)는 모든 필드를
  누락으로, 문서를 부정확으로 집계한다.
- **Schema 밖 Key는 Hallucination과 별도로 집계한다.** 그래서 지어낸 `vat` Key는
  Hallucination 분모에 들어가지 않는다.
- **모든 비율에는 건수가 함께 기록되며**, 분모가 0이면 `0`이 아니라 `null`이다.
- **p95는 Nearest-rank 방식이다**: ceil(0.95·N)번째로 작은 Latency.
- **`documents_per_minute`**는 해당 실행에서 추론한 문서만 센다. 그래서 재개한 실행의
  처리량이 부풀려지지 않는다.

정규화는 Ground Truth와 Candidate에 동일하게 적용되며, `configs/evaluation.yaml`에
명시된 규칙만 적용한다. Fuzzy Matching은 하지 않는다.

## Config

| 파일 | 용도 |
|---|---|
| `configs/model-8b.yaml` | 기본 모델, dtype, Device Map, 생성 설정 |
| `configs/model-4b.yaml` | 비교 모델. `model.id` 외에는 동일 |
| `configs/input.yaml` | 파일 검증의 단일 정본 |
| `configs/schema.yaml` | 고정 추출 Schema와 Version |
| `configs/dataset.yaml` | Generator, Split 비율, Privacy Scan 설정 |
| `configs/evaluation.yaml` | 정규화 규칙과 Metric 옵션 |
| `configs/web.yaml` | UI 바인딩, 표시 옵션, Temp 디렉터리 정책 |

필수 Key는 엄격하게 검증한다. 알 수 없는 최상위 섹션과 알려진 섹션 안의 알 수 없는
Key는 허용하므로 Phase 2가 Phase 1 Loader를 깨뜨리지 않고 설정을 추가할 수 있다.
이런 Key는 조용히 무시하지 않고 `AppConfig.unknown_keys`로 보고한다.

다른 어떤 작업보다 먼저 실행되는 파일 간 교차 검증:

- Inference Pixel 상한은 Decode Guard Pixel 상한을 넘을 수 없다.
- Dataset의 `document_type`은 Schema의 `document_type`과 같아야 하며, Dataset이
  지정한 Schema는 실행에 로드된 Schema와 같아야 한다. 경로가 아니라 Version, Document
  Type, 필드 집합으로 비교한다.
- 생성되는 날짜 형식은 `date_to_iso` 규칙으로 파싱 가능해야 한다. 그렇지 않으면 ISO가
  아닌 모든 날짜가 불일치로 채점된다.
- 정규화 대상 필드는 Schema에 있어야 하고, `to_integer`는 integer 필드에만 적용할 수
  있다.
- Web UI는 `127.0.0.1`, `share: false`, 동시성 1만 허용한다.
- Quantization은 구현되어 있지 않으므로 `quantization`은 null이어야 한다.

Config 안의 상대 경로는 먼저 작업 디렉터리, 다음으로 Config 파일 자신의 디렉터리를
기준으로 해석하므로, Config 트리를 복사해도 검증을 통과한다. 모든 명령은 저장소
루트에서 실행한다.

## Dependency

버전 범위는 `pyproject.toml`, 정확한 버전은 Lockfile에 있다.

| 패키지 | 이유 |
|---|---|
| PyYAML | 모든 Config와 Schema가 YAML |
| Pillow | 이미지 Decode와 검증, 합성 문서 렌더링 |
| pypdfium2 | PDF 페이지 래스터화. 스캔 문서에는 텍스트 레이어가 없음 |
| pytest | Unit Test와 GPU Marker |
| gradio | Phase 1 Web UI. `src/web_app.py`에만 한정 |
| transformers, torch, torchvision, accelerate | GPU Inference. RunPod 전용 |

2026-09-02에 PyPI에서 확인했다. `transformers` 5.16.1과 `gradio` 6.26.0은 모두
존재하며 Yank되지 않았다. Qwen3-VL에는 `transformers` 4.57 이상이 필요하다. 5.16.1
Pin은 RunPod Smoke Test에서 CUDA 빌드 PyTorch와의 조합이 확인될 때까지 잠정값이다.

`assets/fonts/DejaVuSans.ttf`는 DejaVu fonts 2.37 릴리스에서 가져왔으며 라이선스는
같은 위치에 있다.

## 개인정보

Dataset, Manifest, Batch Run, Artifact, Git에는 **합성 데이터만** 둔다. 실제 고객,
임직원, 거래처 문서는 마스킹하거나 가명처리한 사본을 포함해 어떤 형태로도 들어가서는
안 된다. `data/synthetic/`와 `artifacts/`는 commit하지 않는다.

**Web UI 단건 업로드만 유일한 예외다.** 여기서는 실제 업무 문서를 처리할 수 있다.
이로부터 두 가지가 따른다.

- 업로드는 모델이 실행되는 기계로 전송된다. 로컬 GPU가 없으면 그 기계는 RunPod Pod이므로
  그곳으로 보내도 되는 문서만 올린다. 모델이 실제로 로컬에서 돌고 있지 않다면 "로컬
  테스트일 뿐"이라는 말은 사실이 아니다.
- 아무것도 보관하지 않는다. 업로드와 결과는 `data/`, `artifacts/` 또는 어떤 이력에도
  저장하지 않고, 로그에는 Request ID, 확장자, Byte 크기, 처리 시간, 상태만 남긴다.
  Gradio는 Handler가 받기 전에 업로드를 디스크에 임시 저장하는데, 이는 보존 정책이
  적용된 `.runtime/gradio-temp`로 격리한다.

업로드한 문서를 합성 Dataset으로 복사하거나 Ground Truth로 사용해서는 안 된다. 정본
규칙은 `SPEC.md` 4절과 `CLAUDE.md`에 있다.

## 알려진 한계 (Known Limitations)

- **실제 Weight로 실행한 기록이 없다.** 추출 품질, Latency, VRAM에 대한 근거가
  저장소에 없다. 현재 Pipeline이 낼 수 있는 모든 Metric은 테스트 대체물에서 나온다.
- `requirements-runpod.lock.txt`는 아직 없다. Step 3에서 만든다.
- Step 3에서는 Qwen3-VL Chat Template이 기본 System Prompt를 삽입하는지와 그 내용도
  여기에 기록해야 한다(`SPEC.md` 18절). Hash는 이미 `chat_template_hash`로 기록되지만
  렌더링된 텍스트는 아직 확인하지 않았다.
- 행 필드(`[rows]`)는 Web UI에서 입력하는 필드 목록에만 존재한다. 저장된 Schema 파일은
  이를 선언할 수 없으므로 `infer`, Batch 실행, 평가는 평면 구조로 유지되며, 행 단위
  Ground Truth와 Metric은 없다.
- DejaVu Sans에는 한글 Glyph가 없다. 현재 Schema와 Label은 ASCII라 문제가 되지 않는다.
  한글 텍스트가 필요하면 Noto Sans CJK KR을 `assets/fonts/`에 추가하고
  `generator.font.path`로 지정해야 한다. Generator는 폰트가 지원하지 않는 문자의
  렌더링을 거부한다.
- 생성되는 인보이스 합계는 10자리 미만으로 유지한다. 범위를 넓히면 10~16자리 숫자열을
  계좌번호 후보로 보는 `account_candidate` Privacy Rule에 걸리기 시작한다.
- Privacy Scan은 실수를 잡기 위한 장치이지 법적 익명성 검사가 아니다.
- Ground Truth가 고정 필드 집합을 기준으로 하므로, Batch 실행은 UI가 아니라
  `--schema`에서 필드 목록을 읽는다. 요청마다 필드를 정하는 것은 UI뿐이다.
- Batch Inference는 설계상 순차 실행, 단일 프로세스다.
- 서비스 함수 밖으로 빠져나온 예외는 `inference_error`로 기록되고 Batch는 계속된다.
  따라서 모든 문서에 영향을 주는 결함은 Crash가 아니라 100건의 동일한 오류로 나타난다.
- PDF 페이지는 처음 나온 null이 아닌 값 규칙으로 병합한다. 같은 필드가 페이지마다 다른
  값으로 반복되는 문서는 가장 앞의 값을 유지하며, 나머지는 `pages[]`에서는 보이지만
  병합 결과에는 없다.
- 합성 Dataset은 이미지뿐이다. PDF 처리는 Generator가 아니라 테스트와 업로드로
  검증한다.

## 미결 사항 (Open Questions)

코드와 `SPEC.md`가 다른 경우 `CLAUDE.md`가 임의로 정리하는 것을 금지하므로, 코드는
그대로 두고 차이를 여기에 기록한다.

- **평면 필드 목록에 v3 Prompt 사용.** 위 *Prompt* 절 참고. 행을 요청하지 않았을 때
  `"rows": []`를 요구하지 않는 새 Template을 만들거나, `SPEC.md` 9절을 바꿔 빈 `rows`
  Key를 허용해야 한다. 그 전까지 평면 목록에는 v2를 쓴다.
- **Runner 오류 Ledger 이름.** 코드는 `errors.jsonl`을 쓰고 `SPEC.md` 13절과 18절은
  `attempt_errors.jsonl`이라고 부른다. 내용은 SPEC과 일치한다.
- **Resume Dataset 플래그.** 코드는 `--image-root`이고 `SPEC.md` 13절과 21절은
  `--dataset-root`라고 부른다. 동작은 SPEC과 일치한다. 상대 이미지 경로를 새 위치로
  바꾸고 모든 이미지 Hash를 다시 검사한다.
- `SPEC.md` 14절에는 `prompts/extraction-v3.txt`와 `src/manifest.py`가 모두 없다.
  구조 추가 항목으로 확정이 필요하다.
- `configs/web.yaml`은 `analytics_enabled`를 노출한다. false이고 boolean으로 검증하지만,
  `SPEC.md` 11절이 고정값으로 명시하지 않았으므로 host나 share처럼 강제하지는 않는다.
  강제해야 하는가?
- 허용되는 정규화 규칙 이름은 `SPEC.md` 12절을 근거로 `src/config.py`에 고정되어 있다.
  규칙을 추가하려면 코드도 추가해야 하기 때문이다. 이 해석이 맞는지 확인이 필요하다.
- 실제 4B 비교 실행이 필요한가, 아니면 Config 호환성만으로 충분한가?

## Phase 2·3 확장 지점

Phase 1은 아래 확장이 기존 코드 구조를 바꾸지 않도록 작성했다. 전체 목록은 `SPEC.md`
2.4절과 22절에 있다.

| Phase | 변경 | Phase 1이 이미 보장하는 것 |
|---|---|---|
| 2 | Adapter 로드 | 모든 모델 로드는 `model_loader`를 거치며, 다른 모듈은 Transformers를 건드리지 않음 |
| 2 | 학습 데이터 변환 | Manifest Record 계약이 안정적이며 추가만 허용 |
| 2 | Base와 Adapter 비교 | 평가는 Run Artifact만 읽으므로 두 실행이 동일하게 채점됨 |
| 3 | FastAPI 백엔드 | 추출 순서는 `extract_document`에만 있고 Response가 이미 HTTP Body |
| 3 | HTTP 오류 매핑 | 실패가 이미 예외가 아니라 `status`와 `error` 데이터 |
| 3 | 분리된 Frontend | Response에 이미 모델, Prompt, Schema 식별 정보가 담김 |
| 3 | UI 제거 | Gradio는 `src/web_app.py`만 import하며, 이를 테스트가 강제함 |
