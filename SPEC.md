# Qwen3-VL Document Extraction Baseline PoC — SPEC.md

## 0. Document Status and Priority

이 문서는 Claude Code에 전달할 현재 구현 명세다.

- 현재 구현 버전: `v0.1 Baseline & Evaluation`
- 현재 구현 범위: 완전 합성 데이터 생성, Qwen3-VL 4B/8B Baseline 실행, 자동 평가, 실행 결과 기록
- 조건부 후속 범위: LoRA 기반 SFT
- 별도 검토 범위: FastAPI/API Serving, RPA·Backend 연계, UI, 운영 배포

구현 중 해석이 충돌하면 다음 우선순위를 따른다.

1. 본 `SPEC.md`의 현재 구현 범위
2. 저장소의 `CLAUDE.md`
3. 기존 코드와 테스트
4. 기타 문서

명세에 없는 기능을 임의로 추가하지 않는다. 범위를 확장해야 하는 경우 구현하지 말고 확인사항으로 남긴다.

---

## 1. Goal

Qwen3-VL 계열 모델을 사용해 문서 이미지에서 지정 필드를 구조화된 JSON으로 추출하고, 완전 합성 데이터의 Ground Truth와 자동 비교하는 재현 가능한 Baseline PoC를 구현한다.

현재 단계의 목표는 높은 정확도 보장이나 서비스 구축이 아니라 다음 흐름을 검증하는 것이다.

```text
Synthetic Document + Ground Truth
→ Prompt
→ Qwen3-VL Inference
→ Raw Response
→ JSON Parsing
→ Prediction JSONL
→ Automatic Evaluation
→ Metrics / Error Report
```

현재 단계의 종료점은 다음 자료를 확보하는 것이다.

- 4B Baseline 실행 결과
- 동일 조건에서 8B로 교체 가능한 실행 구조
- JSON Parse Rate, 필드별 정확도, 문서 정확도, 누락·오생성, 처리시간, Peak VRAM
- 모델·Prompt·Dataset·실행환경 버전이 기록된 Run Metadata
- 반복 오류 유형과 후속 확인사항

---

## 2. Scope

### 2.1 Included — Current Implementation

- Python 기반 CLI
- Hugging Face Transformers 기반 Qwen3-VL 추론
- 기본 모델 `Qwen/Qwen3-VL-4B-Instruct`
- 비교 모델 `Qwen/Qwen3-VL-8B-Instruct`
- CUDA GPU 기반 BF16 inference
- 로컬 PNG/JPG/JPEG 단일 이미지 inference
- JSONL manifest 기반 batch inference
- 고정된 문서별 Extraction Schema
- 중앙화된 Prompt 및 Prompt Version 관리
- Raw Response 보존
- JSON Parsing 성공/실패 처리
- 완전 합성 문서 이미지와 Ground Truth 동시 생성
- 합성 데이터 개인정보 패턴 검사
- Train/Validation/Test manifest 분리
- 자동 Evaluation
- Inference Time 및 Peak GPU Memory 측정
- Run 단위 Prediction, Metrics, Error Report, Metadata 저장
- 같은 프로세스에서 Model/Processor를 한 번만 로드한 반복 inference
- 중단 후 재실행 시 완료 항목을 건너뛸 수 있는 최소 resume 기능

### 2.2 Conditional Follow-up — Do Not Implement Now

다음 항목은 Baseline 결과와 데이터 준비 상태를 검토한 뒤 별도 지시가 있을 때만 구현한다.

- LoRA 기반 SFT
- QLoRA
- 학습 Dataset 변환
- Training loop
- Checkpoint 및 Adapter 관리
- Fine-tuning 전후 비교
- 30B급 모델 검토

현재 코드에 빈 Training Layer, 추상화, Stub 또는 Placeholder를 미리 추가하지 않는다.

### 2.3 Excluded — Do Not Implement

- FastAPI
- REST API
- vLLM/SGLang Serving
- RPA·Backend 연계
- Frontend 또는 튜닝 UI
- Database
- Queue / Worker
- Authentication / Authorization
- Production Deployment
- Kubernetes
- CI/CD Pipeline
- 운영 모니터링 및 SLA
- 실데이터 또는 가명처리 데이터 반입 기능
- PDF 다중 페이지 처리

---

## 3. Environment Separation

### Local Development PC

역할:

- VS Code / Claude Code를 이용한 코드 작성
- Prompt, Schema, 합성 데이터 생성기, Evaluation 코드 개발
- Unit Test 및 작은 CPU 테스트 실행
- Git commit / push

Claude Code는 기본적으로 로컬에 설치해 사용한다. RunPod에는 Claude Code를 필수 설치하지 않는다.

### GitHub or Internal Git

저장 대상:

- Source Code
- Config
- Prompt Template
- Schema
- Tests
- README / SPEC / CLAUDE

저장 금지 대상:

- 개인정보·가명정보·실제 업무 문서
- Hugging Face Token, SSH Key, API Key
- Base Model Weight 및 Hugging Face Cache
- 대용량 Dataset
- Adapter / Checkpoint
- Raw Model Output와 실행 로그 중 민감정보가 포함될 가능성이 있는 파일

### RunPod GPU Pod

역할:

- Qwen3-VL 4B/8B inference
- Batch Baseline
- GPU 디버깅
- Evaluation 실행

운영 원칙:

- GPU가 필요한 시간에만 Pod를 실행한다.
- VS Code Remote SSH 또는 Git pull로 코드를 동기화한다.
- Base Model은 Pod에서 Hugging Face로부터 직접 다운로드한다.
- Run 종료 후 결과와 Metadata를 승인된 외부 저장소에 복사한다.
- 장기 미사용 시 Pod와 Volume 보존 필요성을 별도로 확인한다.

---

## 4. Privacy and Synthetic Dataset Policy

현재 PoC는 실제 개인정보를 사용하지 않는 완전 합성 데이터만 사용한다.

### Prohibited Inputs

- 실제 고객·임직원·거래처 문서
- 실제 문서를 마스킹하거나 이름만 치환한 자료
- 실데이터에서 직접 추출한 이름, 전화번호, 주소, 이메일, 계좌번호, 주민등록번호
- 실제 서명, 도장, 얼굴, 필기, 바코드, QR Code
- 개인정보가 남아 있을 수 있는 PDF OCR Layer, EXIF, 문서 속성 또는 첨부파일
- 실데이터로 학습된 생성 모델이 원문을 재현할 위험이 검토되지 않은 합성 데이터

### Synthetic Dataset Requirements

- 문서 양식은 코드로 생성하거나 승인된 빈 양식을 사용한다.
- 모든 필드 값은 테스트 전용 Generator로 생성한다.
- 실제 사람·회사·계좌와 혼동되지 않는 `SYNTHETIC`, `TEST`, `EXAMPLE` 식별자를 사용한다.
- 문서 이미지에 `SYNTHETIC TEST DATA` 표시를 추가할 수 있어야 한다.
- 이미지와 Ground Truth JSON은 동일한 Source Record에서 동시에 생성한다.
- Seed, Template ID, Generator Version을 manifest에 기록한다.
- 생성에 사용된 Source Record와 렌더링 문자열, 파일 Metadata를 대상으로 개인정보 패턴 검사를 수행한다.
- 개인정보 패턴 검사를 통과하지 못한 파일은 Dataset에 포함하지 않는다.
- RunPod에는 검사 완료된 합성 Dataset만 전송한다.

### Synthetic Variations

Generator는 최소한 다음 변형을 Config로 조절할 수 있어야 한다.

- Font 및 Font Size
- Layout 여백과 필드 위치
- 행 개수
- Rotation / Skew
- Blur / Noise / JPEG Compression
- Brightness / Contrast
- Shadow 또는 배경 변화
- 일부 Optional Field 누락
- 긴 문자열, 큰 금액, 다양한 날짜 형식

초기 구현에서는 실제 서명과 유사한 이미지를 생성하지 않는다. 필요한 경우 단순한 `TEST SIGNATURE` 표시 또는 기하학적 낙서만 사용한다.

---

## 5. Data Contract

현재 회사에 검증용 Dataset이 없다는 전제로, 합성 데이터 생성부터 구현한다.

초기 Dataset은 하나의 합성 문서 유형과 5~10개의 필드로 시작한다. 문서 유형과 필드 구성은 Config로 관리하며 코드에 하드코딩하지 않는다.

### Dataset Structure

```text
data/
├── synthetic/
│   ├── images/
│   └── manifest.jsonl
└── README.md
```

`data/`의 생성 파일은 Git에 commit하지 않는다. 디렉터리 구조를 유지해야 하면 `.gitkeep`만 사용한다.

`manifest.jsonl`을 이미지 경로, Ground Truth, Split 및 생성 Metadata의 단일 정본으로 사용한다. 별도 `ground_truth.jsonl`은 생성하지 않는다.

### Manifest Record

```json
{
  "document_id": "SYN-000001",
  "image_path": "data/synthetic/images/SYN-000001.png",
  "document_type": "synthetic_invoice",
  "ground_truth": {
    "invoice_no": "TEST-2026-000001",
    "date": "2026-08-26",
    "supplier": "EXAMPLE-SUPPLIER-001",
    "currency": "KRW",
    "total_amount": 120000,
    "reference_note": null
  },
  "split": "test",
  "template_id": "invoice-v1",
  "seed": 100001,
  "synthetic": true,
  "pii_scan_passed": true
}
```

### Split Rules

- `train`, `validation`, `test` 값을 지원한다.
- 현재 Baseline은 `test` split을 사용한다.
- 동일 Template Variant와 동일 Source Record가 여러 split에 중복되지 않도록 한다.
- LoRA/SFT가 승인되기 전까지 train split을 학습에 사용하지 않는다.
- Split 비율은 `configs/dataset.yaml`에서 관리하고 Generator가 임의로 결정하지 않는다.

현재 `v0.1` 기본값:

```yaml
split:
  train: 0.0
  validation: 0.0
  test: 1.0
```

---

## 6. Tech Stack

```text
Language          : Python 3.11+
Model Library     : Hugging Face Transformers
Model Class       : Qwen3VLForConditionalGeneration
Processor         : AutoProcessor
Image Library     : Pillow
Runtime           : CUDA GPU
Default Precision : BF16
Config            : YAML
Data / Logging    : JSONL
Report            : JSON + CSV + Markdown summary
CLI               : argparse or equivalent minimal CLI
Testing           : pytest
```

과도한 외부 라이브러리를 추가하지 않는다. 의존성을 추가할 때는 사용 이유를 README에 기록하고 버전을 고정한다.

---

## 7. Model Configuration

### Model Candidates

```text
Default : Qwen/Qwen3-VL-4B-Instruct
Compare : Qwen/Qwen3-VL-8B-Instruct
```

4B로 전체 Pipeline을 먼저 완성한 뒤 같은 Dataset, Prompt, Generation Config로 8B를 비교한다.

### `configs/model-4b.yaml`

```yaml
model:
  id: Qwen/Qwen3-VL-4B-Instruct
  revision: main
  device: cuda
  dtype: bfloat16
  device_map: auto
  trust_remote_code: false
  quantization: null

image:
  min_pixels: null
  max_pixels: null

generation:
  max_new_tokens: 1024
  do_sample: false
```

`configs/model-8b.yaml`은 `model.id`만 `Qwen/Qwen3-VL-8B-Instruct`로 변경하는 것을 기본으로 한다.

### Reproducibility Rules

- Model ID와 Revision을 Run Metadata에 기록한다.
- 첫 성공 실행 후에는 실제 resolve된 Hugging Face commit SHA를 기록하고 필요 시 Config에 pin한다.
- Transformers/PyTorch/CUDA 버전을 Run Metadata에 기록한다.
- 최종 재현 환경은 lockfile 또는 고정된 requirements로 관리한다.
- GPU VRAM 부족 시에만 4-bit Quantization을 별도 Config로 검토한다.
- Quantized 결과와 BF16 결과를 같은 비교군으로 섞지 않는다.
- CPU inference는 모델 Smoke Test의 기본 경로로 사용하지 않는다.

---

## 8. Input Contract

지원 파일 형식:

```text
.png
.jpg
.jpeg
```

### Single Image

```bash
python -m src.cli infer \
  --config configs/model-4b.yaml \
  --schema configs/schema.yaml \
  --image data/synthetic/images/SYN-000001.png
```

### Batch Baseline

```bash
python -m src.cli baseline \
  --config configs/model-4b.yaml \
  --schema configs/schema.yaml \
  --manifest data/synthetic/manifest.jsonl \
  --split test
```

입력 파일이 없거나 읽을 수 없고, 지원 형식이 아니거나 manifest가 유효하지 않은 경우 명확한 오류를 반환한다.

---

## 9. Schema and Prompt Contract

### Fixed Schema per Experiment

Dynamic Schema를 사용하지 않는다. 동일한 Test Set에서 4B와 8B를 자동 비교하려면 실험별 필드 목록이 고정되어야 한다.

Schema는 `configs/schema.yaml`에서 관리한다.

```yaml
document_type: synthetic_invoice
fields:
  invoice_no:
    type: string
    required: true
  date:
    type: string
    required: true
  supplier:
    type: string
    required: true
  currency:
    type: string
    required: true
  total_amount:
    type: integer
    required: true
  reference_note:
    type: string
    required: false
```

업무 필드와 허용오차는 기술 코드가 임의로 결정하지 않는다. Config로 주어진 Schema와 Normalization Rule만 사용한다.

### Prompt Rules

Prompt는 `prompts/`에서 중앙 관리한다.

- 문서에서 확인 가능한 값만 추출한다.
- 존재하지 않거나 확인할 수 없는 값은 `null`로 반환한다.
- 추측하거나 값을 보완하지 않는다.
- Schema에 정의된 Key만 반환한다.
- JSON Object 외의 설명 문장을 출력하지 않는다.
- Prompt Version을 파일명 또는 Metadata로 기록한다.
- Prompt 문자열을 다른 모듈에 분산시키지 않는다.

---

## 10. Output Contract

### Parsed Prediction

```json
{
  "document_id": "SYN-000001",
  "document_type": "synthetic_invoice",
  "fields": {
    "invoice_no": "TEST-2026-000001",
    "date": "2026-08-26",
    "supplier": "EXAMPLE-SUPPLIER-001",
    "currency": "KRW",
    "total_amount": 120000,
    "reference_note": null
  },
  "warnings": []
}
```

규칙:

- Schema에 없는 Field를 임의로 추가하지 않는다.
- 모델이 반환하지 않은 값을 Parser가 생성하지 않는다.
- 확인할 수 없는 값은 `null`을 유지한다.
- Raw Response는 Parsed Prediction과 분리해 Run Artifact에 보존한다.
- 복잡한 JSON Repair를 수행하지 않는다.
- Markdown Code Fence 제거와 JSON Object 범위 추출 정도의 최소 정리만 허용한다.
- Parsing 실패를 정상 결과로 위장하지 않는다.

---

## 11. Evaluation Contract

평가는 Ground Truth와 Prediction을 자동 비교한다.

### Required Metrics

- `json_parse_rate`
- `field_exact_match` — 전체 및 필드별
- `document_accuracy` — 필수 필드 전체가 일치하는 문서 비율
- `missing_rate` — Ground Truth 값이 있으나 Prediction이 `null` 또는 누락된 비율
- `hallucination_rate` — Ground Truth가 `null`인데 값이 생성되거나 Schema 외 값이 생성된 비율
- `avg_latency_ms`
- `p95_latency_ms`
- `peak_vram_mb`
- `documents_per_minute`

비용 정보가 Config로 제공되는 경우에만 `estimated_cost_per_document`를 계산한다. 가격을 코드에 하드코딩하지 않는다.

### Normalization

평가 전 Normalization은 Config로 명시된 항목만 적용한다.

허용 예:

- 문자열 앞뒤 공백 제거
- 연속 공백 단일화
- 날짜 형식 표준화
- 통화 기호와 천 단위 구분자 정규화
- 영문 대소문자 정규화 여부

정답과 예측을 억지로 일치시키는 Fuzzy Matching은 기본으로 사용하지 않는다.

### Pass/Fail Decision

업무 수용 기준이 제공되지 않았으므로 코드가 임의의 합격 기준을 정하지 않는다. Metrics를 계산하고 비교표를 생성하되 최종 Pass/Fail은 출력하지 않는다.

---

## 12. Run Artifacts and Logging

모든 Batch 실행은 고유한 `run_id`를 생성한다.

```text
artifacts/
└── <run_id>/
    ├── manifest.jsonl
    ├── run_metadata.json
    ├── predictions.jsonl
    ├── raw_responses.jsonl
    ├── metrics.json
    ├── field_metrics.csv
    ├── errors.jsonl
    └── summary.md
```

### `run_metadata.json`

최소 기록 항목:

```text
run_id
started_at / completed_at
git_commit
model_id / requested_revision / resolved_revision
processor_class / model_class
prompt_version / prompt_hash
schema_version / schema_hash
dataset_version / manifest_hash
source_manifest_path / run_manifest_path
split
generation_config
image_config
python / transformers / torch / cuda versions
gpu_name / gpu_count / total_vram_mb
document_count
completed_count / failed_count
```

로그에 이미지 Binary, Hugging Face Token, SSH Key 또는 환경변수 전체 값을 저장하지 않는다.

---

## 13. Project Structure

```text
Qwen3_VL_PoC/
├── SPEC.md
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── .gitignore
│
├── configs/
│   ├── model-4b.yaml
│   ├── model-8b.yaml
│   ├── schema.yaml
│   ├── dataset.yaml
│   └── evaluation.yaml
│
├── prompts/
│   └── extraction-v1.txt
│
├── src/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── model_loader.py
│   ├── inference.py
│   ├── output_parser.py
│   ├── baseline_runner.py
│   ├── evaluation.py
│   ├── run_artifacts.py
│   └── privacy_scan.py
│
├── scripts/
│   └── generate_synthetic_dataset.py
│
├── data/
│   ├── README.md
│   └── synthetic/
│
├── artifacts/
└── tests/
    ├── test_config.py
    ├── test_output_parser.py
    ├── test_evaluation.py
    ├── test_manifest.py
    ├── test_privacy_scan.py
    ├── test_run_artifacts.py
    └── test_synthetic_generator.py
```

`data/synthetic/`, `artifacts/`, Hugging Face Cache, Model Weight와 Secret은 `.gitignore`에 포함한다.

Spec에 없는 Layer나 디렉터리를 필요 이상으로 만들지 않는다.

---

## 14. Module Responsibilities

### `src/cli.py`

- `infer`, `baseline`, `evaluate` CLI 명령 제공
- Argument 검증 후 각 책임 모듈을 조합
- Model Inference, Parsing 또는 Evaluation 세부 로직을 직접 구현하지 않음

### `src/config.py`

- YAML Config 로드 및 검증
- 경로와 필수값 확인
- Config 간 일관성 확인

### `src/model_loader.py`

- Processor 및 Qwen3-VL Model 로드
- CUDA, Dtype, Device Map 설정
- 선택적 Quantization 설정
- 실제 Model Revision과 환경정보 수집

Model과 Processor는 프로세스 시작 시 한 번만 로드한다.

### `src/inference.py`

```text
Image + Prompt
→ Processor
→ Model Generate
→ Decode
→ Raw Response + Runtime Metrics
```

JSON Parsing과 Ground Truth 비교는 수행하지 않는다.

### `src/output_parser.py`

- Raw Response에서 JSON Object 추출
- Schema Key 및 Type 검증
- Parsing 성공/실패와 Warning 반환
- Raw Response를 수정하지 않고 별도 보존

### `src/baseline_runner.py`

- Manifest와 Split 로드
- Model Instance 재사용
- Batch를 순차 실행
- Prediction과 Raw Response 즉시 저장
- 완료된 `document_id`를 건너뛰는 Resume 지원
- 개별 실패가 전체 Run을 중단시키지 않도록 오류 기록

초기 구현은 복잡한 DataLoader, Multiprocessing, Queue를 사용하지 않는다.

### `src/evaluation.py`

- Ground Truth와 Prediction 비교
- 필수 Metrics 계산
- Field Metrics, Error List, Summary 생성
- 임의의 합격 기준을 만들지 않음

### `src/run_artifacts.py`

- Run ID 생성
- Run Directory 생성
- Metadata, JSONL, CSV, Markdown Artifact 저장
- Secret과 Binary Image가 로그에 포함되지 않도록 제한

### `src/privacy_scan.py`

- 생성된 Source Record와 렌더링 문자열에 대해 개인정보 패턴 검사
- 전화번호, 이메일, 주민등록번호 형태, 계좌번호 후보 등 Config 기반 검사
- 탐지 결과와 검사 버전 기록

Privacy Scan은 법적 익명성 판정 도구가 아니라 합성 Dataset의 실수 유입 방지 장치다.

### `scripts/generate_synthetic_dataset.py`

- Config와 Seed를 기준으로 합성 Source Record 생성
- 문서 이미지와 Ground Truth 동시 생성
- Visual Variation 적용
- Manifest와 개인정보 검사 결과 저장
- 동일 Seed에서 재현 가능한 결과 생성

이 Script는 합성 Dataset 생성의 Entry Point이며 Model Inference를 수행하지 않는다.

---

## 15. Error Handling

### Input / Manifest Error

- 파일 없음
- 지원하지 않는 확장자
- 이미지 로드 실패
- 잘못된 JSONL
- 중복 `document_id`
- Ground Truth 또는 Schema 누락
- Split 값 오류

### Model Error

- Model / Processor Load 실패
- CUDA 사용 불가
- BF16 미지원
- GPU OOM
- Inference 실패

OOM 발생 시 자동으로 4-bit로 전환하지 않는다. 실패와 당시 Config를 기록하고 종료 또는 해당 항목 실패로 처리한다.

### Parsing Error

- Raw Response 유지
- `parsing_success=false` 기록
- 오류 메시지 기록
- 정상 JSON처럼 보정하지 않음

### Privacy Scan Error

- `pii_scan_passed=false` 기록
- 실패 파일은 기본 Dataset Manifest에서 제외
- 탐지된 원문 전체를 로그에 복사하지 않고 Rule ID와 위치 정보만 기록

---

## 16. Implementation Constraints

- Python으로 구현한다.
- 현재 `v0.1` 범위에 필요한 최소 코드만 작성한다.
- 주요 함수에는 Type Hint를 사용한다.
- 과도한 추상화와 불필요한 Design Pattern을 피한다.
- Model Loading, Inference, Parsing, Evaluation, Artifact 저장 책임을 분리한다.
- Model ID, Prompt, Schema, Normalization Rule과 경로를 코드 여러 곳에 하드코딩하지 않는다.
- 동일 모델 실행 중 Model/Processor를 다시 로드하지 않는다.
- Dataset과 Artifact를 Git에 commit하지 않는다.
- Secret을 코드, Config, 로그에 저장하지 않는다.
- 실제 고객 문서를 Sample로 만들지 않는다.
- FastAPI, RPA, UI, Database를 구현하지 않는다.
- Training, LoRA/SFT, QLoRA 코드를 구현하지 않는다.
- Production Architecture를 추가하지 않는다.
- 모델 또는 Dataset 성능 목표를 임의로 정하지 않는다.
- 범위 밖 기능이 필요해 보이면 구현하지 말고 README의 `Open Questions`에 기록한다.

---

## 17. Implementation Order

한 번에 전체 기능을 구현하지 않는다. 각 Phase가 끝나면 관련 테스트와 실행 예시를 먼저 확인한다.

### Phase 1 — Project Skeleton and Config

완료 조건:

- Project Structure 생성
- Git 저장소와 기본 브랜치 `main` 확인
- Config Loader와 Validation 구현
- `.gitignore`에 Dataset, Artifact, Cache, Secret 제외 규칙 반영
- Unit Test 실행 가능

### Phase 2 — Synthetic Dataset Generator

완료 조건:

- Configurable Synthetic Record 생성
- 이미지와 Ground Truth 동시 생성
- Manifest 및 Seed 기록
- 개인정보 패턴 검사
- 동일 Seed 재현 테스트 통과

초기 Smoke Dataset 기본값은 20건으로 한다. 실제 비교 규모는 Config로 조절한다.

### Phase 3 — 4B Model Loading and Single Inference

완료 조건:

- `Qwen/Qwen3-VL-4B-Instruct` Processor/Model 정상 로드
- CUDA 및 BF16 확인
- 단일 합성 이미지 Raw Response 획득
- Runtime과 Peak VRAM 측정

### Phase 4 — Fixed Schema Parsing

완료 조건:

- Prompt와 Schema 분리
- Parsed Prediction 생성
- Parsing 실패 시 Raw Response 보존
- Parser Unit Test 통과

### Phase 5 — Batch Baseline and Artifacts

완료 조건:

- Manifest의 Test Split 순차 실행
- Model Instance 재사용
- Prediction / Raw Response / Metadata 저장
- 실행에 사용된 Manifest 레코드를 `artifacts/<run_id>/manifest.jsonl`로 Snapshot 저장
- 개별 실패 기록
- Resume 동작 확인

### Phase 6 — Automatic Evaluation

완료 조건:

- 필수 Metrics 계산
- Field Metrics CSV, Error JSONL, Summary Markdown 생성
- 임의 Pass/Fail 미출력

### Phase 7 — 8B Config Compatibility

완료 조건:

- 동일 코드에서 `configs/model-8b.yaml` 선택 가능
- 4B/8B가 동일 Schema, Prompt, Manifest, Metrics를 사용
- 8B 실제 대량 실행은 GPU 자원이 준비된 시점에 수행 가능

### Phase 8 — Documentation

완료 조건:

- Local/RunPod 실행 절차
- Hugging Face 직접 다운로드와 Cache 위치
- CLI 예시
- Artifact 설명
- Known Limitations와 Open Questions

---

## 18. Testing Requirements

기본 Unit Test는 Model Weight를 다운로드하거나 GPU를 요구하지 않아야 한다.

### Required Unit Tests

- Config 정상/오류 케이스
- Manifest Parsing과 중복 ID
- Synthetic Generator Seed 재현성
- 개인정보 패턴 탐지
- 정상 JSON Parsing
- Markdown Fence가 포함된 JSON Parsing
- Parsing 실패
- Schema 외 Field 탐지
- Exact Match, Missing, Hallucination 계산
- `null` 값 비교
- Run Artifact 경로와 Metadata 생성
- Run Manifest Snapshot 생성 및 재평가 입력 확인

### GPU Smoke Test

GPU가 있고 명시적으로 실행한 경우에만 수행한다.

- 4B Model / Processor Load
- 단일 PNG inference
- CUDA Device 사용 확인
- BF16 확인
- Inference Time과 Peak VRAM 기록

GPU Smoke Test는 기본 `pytest` 실행에서 제외할 수 있도록 Marker를 사용한다.

---

## 19. Definition of Done — v0.1

- [ ] Project Structure와 Config 검증 구현
- [ ] 완전 합성 문서 이미지와 Ground Truth 생성
- [ ] Manifest가 Ground Truth와 생성 Metadata의 단일 정본으로 사용됨
- [ ] 동일 Seed 재현 가능
- [ ] 개인정보 패턴 검사 결과 기록
- [ ] 합성 Dataset 생성 파일이 Git에서 제외됨
- [ ] Qwen3-VL 4B Model/Processor 로드
- [ ] CUDA BF16 단일 이미지 inference 성공
- [ ] 고정 Schema 기반 Prompt 적용
- [ ] Raw Response 보존
- [ ] JSON Parsing 성공/실패 구분
- [ ] Manifest 기반 반복 inference
- [ ] 동일 Model Instance 재사용
- [ ] 중단 후 Resume 가능
- [ ] JSON Parse Rate 계산
- [ ] Field Exact Match 계산
- [ ] Document Accuracy 계산
- [ ] Missing / Hallucination Rate 계산
- [ ] 평균/p95 Latency와 Peak VRAM 기록
- [ ] Run Metadata와 결과 Artifact 저장
- [ ] 8B Config로 교체 가능한 구조 확인
- [ ] Unit Test가 Model 다운로드 없이 통과
- [ ] FastAPI/RPA/UI/DB/Training 코드가 포함되지 않음

완료 후 보고 내용은 구현 성공 여부와 측정 결과로 한정한다. 합성 데이터 결과만으로 실제 업무 문서 정확도 또는 운영 가능성을 보장하지 않는다.

---

## 20. Expected Commands

### Generate Synthetic Dataset

```bash
python scripts/generate_synthetic_dataset.py \
  --config configs/dataset.yaml \
  --count 20 \
  --seed 20260826
```

### Single Inference

```bash
python -m src.cli infer \
  --config configs/model-4b.yaml \
  --schema configs/schema.yaml \
  --image data/synthetic/images/SYN-000001.png
```

### Run Baseline

```bash
python -m src.cli baseline \
  --config configs/model-4b.yaml \
  --schema configs/schema.yaml \
  --manifest data/synthetic/manifest.jsonl \
  --split test
```

### Evaluate Existing Run

`evaluate`는 `artifacts/<RUN_ID>/manifest.jsonl` Snapshot을 Ground Truth로 사용한다. 원본 Manifest 경로와 Hash는 `run_metadata.json`에 기록하며, 원본 Dataset이 이동하거나 변경되어도 Run Snapshot으로 재평가할 수 있어야 한다.

```bash
python -m src.cli evaluate --run-id <RUN_ID>
```

### Run Unit Tests

```bash
pytest -q
```

### Run Explicit GPU Smoke Test

```bash
pytest -q -m gpu
```

---

## 21. Future Decision Gate

LoRA 기반 SFT는 다음 조건이 모두 확인된 경우에만 별도 Spec으로 작성한다.

- 실제 또는 승인된 학습 Dataset과 Ground Truth가 준비됨
- 4B/8B Baseline 결과가 동일 Test Set에서 확보됨
- Prompt, Schema, 이미지 품질 문제를 먼저 점검함
- 반복되는 오류 유형이 데이터 학습으로 개선될 가능성이 있음
- GPU, 보안, 데이터 사용 범위가 승인됨
- 학습 수행 주체와 산출물 보관 위치가 별도로 지정됨

FastAPI/API Serving과 RPA·Backend 연계는 LoRA 여부와 관계없이 별도 상세 검토 대상으로 유지한다.
