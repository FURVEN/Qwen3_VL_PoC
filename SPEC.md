# Qwen3-VL Document Extraction PoC — SPEC.md

## 0. Document Status and Priority

이 문서는 Claude Code에 전달할 현재 구현 명세다.

### Project Phases

| Phase | 버전 | 상태 | 내용 |
|---|---|---|---|
| Phase 1 | `v0.1 Baseline & Web UI` | **현재 구현** | 튜닝 없이 `Qwen3-VL-8B-Instruct` Base Model로 문서 업로드 → 구조화 JSON 출력. 완전 합성 데이터 생성, Batch Baseline, 자동 평가, Web UI |
| Phase 2 | `v0.2 LoRA SFT` | 조건부 후속 | SFT 기반 LoRA 학습, Adapter 관리, Fine-tuning 전후 비교. 별도 Spec으로 작성 |
| Phase 3 | `v0.3 API & Frontend` | 조건부 후속 | FastAPI 백엔드와 분리된 Frontend. Phase 1 Web UI를 대체. 별도 Spec으로 작성 |
| 별도 검토 | — | 미정 | RPA·Backend 연계, 운영 배포 |

Phase 2와 Phase 3는 서로 독립이며 순서가 바뀔 수 있다.

용어 구분:

- **Phase**: 프로젝트 단계. 현재는 Phase 1만 구현한다.
- **Step**: Phase 1 내부의 구현 순서. `18. Implementation Order` 참고.

Phase 1은 모델을 학습하거나 튜닝하지 않고, REST API도 만들지 않는다. 다만 Phase 3에서 Frontend와 Backend를 분리할 때 Phase 1 코드를 다시 쓰지 않도록, 추출 로직을 UI에서 완전히 분리한 **단일 서비스 함수**와 **Extraction Response Contract**를 Phase 1에서 고정한다. 상세는 `2.4 Extensibility Principles`와 `10. Output Contract`를 따른다.

구현 중 해석이 충돌하면 다음 우선순위를 따른다.

1. 본 `SPEC.md`의 현재 구현 범위
2. 저장소의 `CLAUDE.md`
3. 기존 코드와 테스트
4. 기타 문서

명세에 없는 기능을 임의로 추가하지 않는다. 범위를 확장해야 하는 경우 구현하지 말고 확인사항으로 남긴다.

---

## 1. Goal

Qwen3-VL 8B 모델을 사용해 문서 이미지에서 지정 필드를 구조화된 JSON으로 추출하고, 완전 합성 데이터의 Ground Truth와 자동 비교하는 재현 가능한 Baseline PoC를 구현한다. 같은 추론 경로를 Web UI로 노출해 문서 업로드와 추출 결과 확인이 가능해야 한다.

현재 단계의 목표는 높은 정확도 보장이나 서비스 구축이 아니라 다음 흐름을 검증하는 것이다.

```text
Document Image (합성 Dataset 또는 Web UI 업로드)
→ extraction.extract_document()          ← 단일 서비스 함수
     Prompt → Qwen3-VL 8B Inference → Raw Response → JSON Parsing
→ Extraction Response (고정 JSON 계약)
   ├─ (CLI infer)  stdout 출력
   ├─ (CLI Batch)  Prediction JSONL → Automatic Evaluation → Metrics / Error Report
   ├─ (Web UI)     Gradio 화면 출력                          ← Phase 1
   └─ (Phase 3)    FastAPI Response → 분리된 Frontend         ← 현재 구현하지 않음
```

현재 단계의 종료점은 다음 자료를 확보하는 것이다.

- 8B Base Model Baseline 실행 결과
- 문서 업로드 → 추출 결과 확인이 가능한 Web UI
- Phase 3 FastAPI가 그대로 반환할 수 있는 Extraction Response Contract와 이를 구현한 서비스 함수
- JSON Parse Rate, 필드별 정확도, 문서 정확도, 누락·오생성, 처리시간, Peak VRAM
- 모델·Prompt·Dataset·실행환경 버전이 기록된 Run Metadata
- 반복 오류 유형과 후속 확인사항
- Phase 2(LoRA SFT) 진행 여부를 판단할 근거

---

## 2. Scope

### 2.1 Included — Phase 1 Current Implementation

- Python 기반 CLI
- Hugging Face Transformers 기반 Qwen3-VL 추론
- 기본 모델 `Qwen/Qwen3-VL-8B-Instruct`
- 선택적 비교 모델 `Qwen/Qwen3-VL-4B-Instruct` (Config 교체만으로 실행 가능하면 충분하며 필수 실행 대상은 아님)
- CUDA GPU 기반 BF16 inference
- 로컬 PNG/JPG/JPEG 단일 이미지 inference
- PDF 입력. 페이지를 이미지로 렌더링해 페이지별로 추출하고 문서 단위로 병합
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
- **단일 서비스 함수** `extraction.extract_document()`: 이미지 1장 → Extraction Response. CLI `infer`, Web UI, Batch Runner가 공통으로 사용
- **Extraction Response Contract**: 프레임워크와 무관한 JSON 직렬화 가능 응답 구조. Phase 3 API 응답 본문으로 그대로 사용
- **Web UI**: 추출할 필드 목록과 선택적 추가 지시를 입력하고 문서를 업로드해 Extraction Response를 화면에 출력. 튜닝 기능 없음

### 2.2 Conditional Follow-up — Do Not Implement Now

#### Phase 2 — LoRA SFT

다음 항목은 Phase 1 Baseline 결과와 데이터 준비 상태를 검토한 뒤 별도 지시가 있을 때만 구현한다.

- SFT 기반 LoRA
- QLoRA
- 학습 Dataset 변환
- Training loop
- Checkpoint 및 Adapter 관리
- Adapter 적용 모델 로드
- Fine-tuning 전후 비교
- Web UI에서 Base/Adapter 모델 선택
- 30B급 모델 검토

#### Phase 3 — API & Frontend

다음 항목은 별도 Spec과 지시가 있을 때만 구현한다.

- FastAPI 백엔드 (`extract_document()`를 HTTP Endpoint로 노출)
- 분리된 Frontend (기술 미정)
- Phase 1 Gradio Web UI 제거 또는 대체
- 요청 검증, 오류 응답 형식, 인증, CORS
- 비동기 처리, Queue, 동시 요청 제어

현재 코드에 빈 Training Layer, API Router, 추상화, Stub 또는 Placeholder를 미리 추가하지 않는다. Phase 2·3 대비는 코드가 아니라 `2.4`의 구조 원칙으로 한다.

### 2.3 Excluded — Do Not Implement

- Phase 3 이전의 REST API 구현
- vLLM/SGLang Serving
- RPA·Backend 연계
- 튜닝 UI, 결과 수정 UI
- Web UI 인증·권한, 사용자 관리, 다중 사용자 동시 처리
- Web UI 결과 이력 저장, Database
- Queue / Worker
- Production Deployment
- Kubernetes
- CI/CD Pipeline
- 운영 모니터링 및 SLA
- 실데이터를 Dataset, Batch Run 또는 Git에 반입하는 기능

### 2.4 Extensibility Principles — Phase 2·3 대비 구조 원칙

Phase 2(LoRA SFT)가 승인되면 학습 데이터 변환, Training Loop, Adapter 저장·로드, Base vs Adapter 비교 평가, Web UI 모델 선택이 추가될 것으로 예상한다. Phase 3(API & Frontend)가 승인되면 FastAPI 백엔드와 분리된 Frontend가 추가되고 Gradio Web UI는 제거된다. Phase 1 코드는 이 확장이 **기존 모듈 수정 최소화 + 신규 모듈 추가**로 가능하도록 다음 원칙을 지킨다.

#### Phase 3 (API & Frontend) 대비

1. **추출 로직은 단일 서비스 함수에만 존재한다**: `src/extraction.py`의 `extract_document()`가 입력 Byte 검증 → Prompt 구성 → `inference` → `output_parser` → Response 조립을 담당한다. CLI `infer`, Web UI Handler, Batch Runner는 이 함수를 호출만 하고 순서를 재구현하지 않는다. Phase 3 FastAPI Endpoint도 이 함수를 호출만 한다.
2. **Extraction Response Contract를 고정한다**: 서비스 함수의 반환값은 `10. Output Contract`의 Extraction Response 구조를 따르며 JSON으로 직렬화 가능해야 한다. Phase 3 API 응답 본문과 Frontend 표시 데이터는 이 구조를 그대로 사용한다. 필드 삭제나 의미 변경을 금지하고 추가만 허용한다.
3. **UI 계층은 얇은 Adapter다**: `web_app.py`는 Gradio 입력을 서비스 함수 인자로 변환하고 Response를 화면 컴포넌트에 배치하는 역할만 한다. 조건 분기, 값 가공, 오류 판단을 UI에 두지 않는다. Gradio 제거 시 삭제되는 코드는 `web_app.py`와 CLI `web` 명령뿐이어야 한다.
4. **오류는 예외가 아니라 데이터로 반환한다**: 서비스 함수는 입력 오류, 추론 실패, Parsing 실패를 Response의 `status`와 `error` 필드로 반환한다. 호출부가 예외 타입을 알아야 하는 구조를 만들지 않는다. 프로세스 자체가 진행 불가한 오류(모델 로드 실패 등)만 예외로 둔다.
5. **서비스 함수는 프레임워크 타입을 모른다**: 입력 이미지는 `image_bytes: bytes`와 `filename: str`로 통일하고, 이미 로드된 Model Bundle, Schema, Prompt 같은 일반 Python 값만 받는다. CLI, Gradio, Phase 3 API Adapter가 파일/업로드 객체를 bytes로 변환한다. Gradio, FastAPI, argparse 객체나 임시 파일 경로를 서비스 함수에 전달하지 않는다.
6. **입력 Byte 검증은 서비스 함수 내부에서 수행한다**: 확장자·파일 크기·실제 이미지 형식·가로/세로·Decode Pixel 수 검증은 `extraction.py`의 공용 검증 함수(예: `validate_image_bytes()`)로 구현하고 `extract_document()`가 추론 전에 항상 호출한다. 검증 규칙은 `configs/input.yaml`의 단일 정본을 사용한다. CLI, Web UI, Batch Runner, Phase 3 API는 이 검증 함수를 별도로 호출하거나 같은 검증을 재구현하지 않는다.
   `image_bytes`를 만들 수 없어 서비스 함수 호출 전에 발생하는 입력 실패(Manifest 경로의 파일 없음, `image_sha256` 불일치, Web UI 업로드 없음, 파일 읽기 실패)는 호출부가 Response를 직접 조립하지 않고 `extraction.py`가 제공하는 `input_error_response()` 공용 함수로 만든다. 이 함수는 `status=input_error`인 완전한 Extraction Response를 반환하며 Contract의 단일 구현 지점을 유지한다.
7. **모델 식별 정보를 Response에 포함한다**: `model_id`, `resolved_revision`, `prompt_version`, `schema_version`을 Response에 넣어 Frontend가 어떤 조건에서 나온 결과인지 표시할 수 있게 한다.

#### Phase 2 (LoRA SFT) 대비

1. **모델 획득 단일 진입점**: 모든 Model/Processor 로드는 `model_loader`의 단일 함수(예: `load_model(config)`)를 통해서만 이루어진다. `cli`, `baseline_runner`, `web_app`은 Transformers 클래스를 직접 호출하지 않는다. Phase 2의 Adapter 적용은 이 함수 내부 확장으로 추가하며 호출부는 바뀌지 않아야 한다.
2. **추론·파싱·평가는 모델 출처를 모른다**: `inference`, `output_parser`, `evaluation`은 Base Model인지 Adapter 적용 모델인지 구분하지 않는다. 모델 식별 정보는 Run Metadata와 Extraction Response의 `model` 필드에만 기록하고, 추론·파싱·평가 로직이 이 값을 읽어 동작을 바꾸지 않는다.
3. **Prompt·Schema 버전 고정**: Prompt와 Schema는 파일과 Version으로 관리한다. Phase 2 학습 데이터 변환은 추론과 동일한 Prompt 파일을 사용해야 하므로 Prompt 문자열을 코드에 분산시키지 않는다.
4. **Manifest는 학습 데이터의 입력 계약**: `manifest.jsonl` 레코드 형식은 Phase 2 학습 데이터 변환의 입력이다. 기존 필드의 삭제나 의미 변경을 금지하고 필드 추가만 허용한다. `split` 값 `train`, `validation`은 Phase 1에서 생성은 가능하되 사용하지 않는다.
5. **Run Metadata에 모델 식별 정보 완전 기록**: `model_id`, `resolved_revision`, `prompt_version`, `schema_version`, `generation_config`를 빠짐없이 기록한다. Phase 2에서 Adapter 정보 필드가 추가되어도 Phase 1 Run과 같은 표로 비교할 수 있어야 한다.
6. **평가는 Run 산출물 Snapshot만 입력으로 받는다**: `evaluate`는 Run Directory의 `predictions.jsonl`, Manifest, Schema, Evaluation Config Snapshot만 읽는다. 저장소의 현재 Config나 모델 상태, Prediction 생성 경로(CLI, Base, Adapter)에 의존하지 않는다.
7. **Web UI는 CLI와 같은 서비스 함수를 호출한다**: `web_app`은 `extract_document()`를 호출하고 UI 전용 추론 로직을 만들지 않는다. 모델 교체는 Config 변경만으로 가능해야 한다.
8. **Config는 YAML 섹션 단위로 확장**: 새 기능은 새 섹션 또는 새 파일(`configs/*.yaml`)로 추가한다. Config 검증은 엄격하게 하되, 섹션 추가가 기존 검증을 깨지 않도록 섹션별로 검증한다.
9. **Phase 2 코드는 별도 패키지로 격리**: Phase 2 Training 코드는 `src/training/` 같은 별도 패키지로 추가할 예정이다. Phase 1 모듈은 이를 import하지 않는다. 현재 이 디렉터리를 만들지 않는다.
10. **Artifact 구조 유지**: `artifacts/<run_id>/` 구조는 Phase 2에서도 그대로 사용한다. Adapter Run은 같은 구조에 Metadata 필드만 추가한다.

---

## 3. Environment Separation

### Local Development PC

역할:

- VS Code / Claude Code를 이용한 코드 작성
- Prompt, Schema, 합성 데이터 생성기, Evaluation, Web UI 코드 개발
- CPU Unit Test Suite(`pytest -q`) 실행. GPU가 필요 없는 Step(1, 2, 4, 5의 Handler Test, 6의 Artifact/Resume Test, 7)의 공식 완료 근거로 사용한다.
- 합성 Dataset 생성(CPU)
- Git commit / push

Claude Code는 기본적으로 로컬에 설치해 사용한다. RunPod에는 Claude Code를 필수 설치하지 않는다. 로컬 PC에서는 Qwen3-VL 8B Weight 다운로드, GPU Smoke Test, Batch Baseline 실행 또는 학습을 하지 않는다.

Step 완료 근거 기준:

| 구분 | 공식 완료 근거 |
|---|---|
| CPU Unit Test (Model 불필요) | 로컬 `requirements-local.lock.txt` 환경의 `pytest -q` 통과 |
| GPU Smoke Test, 단일/Batch Inference, Peak VRAM, Web UI 실제 모델 검증 | RunPod `requirements-runpod.lock.txt` 환경의 실행 결과 |

로컬과 RunPod의 CPU Unit Test 결과가 다르면 어느 한쪽 결과를 우선하지 않는다. 차이 원인을 해소하고 두 환경에서 다시 확인하기 전까지 관련 Step을 완료로 처리하지 않는다. OS 또는 Runtime 특성상 동일 동작이 불가능한 경우에만 사용자 승인을 받은 예외와 근거를 README `Known Limitations`에 기록한다.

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
- Web UI 업로드 파일

### RunPod GPU Pod

역할:

- Qwen3-VL 8B inference
- GPU Step 착수 전 CPU Unit Test Suite 재실행 (환경 차이 확인용)
- Batch Baseline
- Web UI 실행
- GPU 디버깅
- Evaluation 실행
- Phase 2가 별도 승인된 경우에만 LoRA SFT 학습

확정 GPU 기준:

- Phase 1 GPU 환경은 **RunPod NVIDIA L40S 48GB 1장**을 기본으로 한다. L40S는 48GB GDDR6 ECC와 BF16 Tensor 연산을 지원한다.
- L40S를 확보하지 못하면 **BF16을 지원하는 동급 48GB 단일 카드**로 대체할 수 있다. 확인된 대체 후보는 A40, L40, RTX 6000 Ada, A6000이다. 요구 조건은 VRAM 48GB 이상과 `torch.cuda.is_bf16_supported()` 통과 두 가지이며, 이를 만족하지 못하는 T4와 V100은 대체 대상이 아니다.
- 대체 카드 실행 결과 중 **Peak VRAM은 VRAM 용량이 같으므로 L40S 결과와 비교 가능하다.** Inference Latency와 Throughput은 아키텍처가 달라 비교하지 않는다. 실행 장비는 Run Metadata의 GPU 이름으로 구분하며, Step 완료 근거로는 대체 카드 결과도 인정한다.
- 8B BF16 Checkpoint는 약 17.5GB이므로 48GB 카드는 Phase 1 단일 이미지 BF16 Baseline에 합리적인 여유가 있다. 다만 이미지 Pixel 수, Attention 구현, CUDA/PyTorch 버전에 따라 실제 Peak VRAM은 달라지므로 실행 성공이나 처리량을 사전에 보장하지 않는다.
- 실제 Peak VRAM은 Step 3에서 측정해 Run Metadata에 기록한다.
- VRAM 부족 시 자동으로 양자화하지 않고 원인과 선택지를 보고한다.
- `device_map: auto` 사용 시 로드 후 실제 Device Map을 검사한다. `allow_cpu_offload: false`인 Baseline에서 CPU 또는 Disk Offload가 발견되면 성공으로 처리하지 않는다.

운영 원칙:

- GPU가 필요한 시간에만 Pod를 실행한다.
- VS Code Remote SSH 또는 Git pull로 코드를 동기화한다.
- RunPod 작업은 Commit 또는 명시적으로 기록된 Git 상태를 기준으로 시작하고, 실행 전 `nvidia-smi`, Driver, CUDA, Python, `requirements-runpod.lock.txt` 적용 상태를 확인한다.
- GPU가 필요한 Step의 공식 결과는 RunPod Lockfile 환경으로 실행한 결과를 기준으로 한다. GPU Step 착수 전 같은 환경에서 CPU Unit Test를 한 번 재실행해 로컬 결과와 차이가 없는지 확인한다.
- Base Model은 Pod에서 Hugging Face로부터 직접 다운로드한다.
- Web UI는 Pod 내부 `127.0.0.1`에 바인딩하고 SSH Port Forwarding으로만 접근한다. Public Port로 노출하지 않는다.
- Run 종료 후 결과와 Metadata를 승인된 외부 저장소에 복사한다.
- 장기 미사용 시 Pod와 Volume 보존 필요성을 별도로 확인한다.
- Phase 1에서는 Inference/Test만 수행한다. "RunPod에서 학습"은 Phase 2 Spec과 승인이 생긴 이후의 조건부 계획이며 현재 명령이나 Training 코드를 만들지 않는다.

하드웨어 사양 검증 기준일은 2026-09-02이며 [NVIDIA L40S 공식 사양](https://www.nvidia.com/en-gb/data-center/l40s/)을 기준으로 한다. 대체 카드는 48GB VRAM과 BF16 지원 두 조건으로만 판단한다.

---

## 4. Privacy and Synthetic Dataset Policy

Dataset과 Batch 평가는 실제 개인정보를 사용하지 않는 완전 합성 데이터만 사용한다. Web UI 단건 업로드만 실제 업무 문서를 허용하며, 그 결과도 저장하지 않는다.

### Prohibited Inputs

아래는 Dataset, Manifest, Batch Run, Artifact, Git에 대한 금지 목록이다. Web UI 단건 업로드는 `Web UI Upload Rules`를 따르며 이 목록의 적용을 받지 않는다.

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
- Seed, Dataset/Template/Generator/Privacy Scan Version과 Image SHA-256을 manifest에 기록한다.
- 생성에 사용된 Source Record와 렌더링 문자열, 파일 Metadata를 대상으로 개인정보 패턴 검사를 수행한다.
- 개인정보 패턴 검사를 통과하지 못한 파일은 Dataset에 포함하지 않는다.
- RunPod에 Dataset으로 전송하는 것은 검사 완료된 합성 데이터뿐이다. Web UI 업로드는 별개 경로이며 Dataset이 되지 않는다.

### Web UI Upload Rules

- Web UI 단건 업로드는 실제 업무 문서를 허용한다. Dataset, Manifest, Batch Run, Artifact, Git에는 합성 데이터만 들어간다. 이 경계가 실데이터 반입 정책의 전부다.
- 업로드는 모델이 도는 기계로 전송된다. 로컬에 GPU가 없으면 그 기계는 RunPod Pod이므로, 외부 반출이 허용된 문서만 업로드한다.
- 업로드 문서를 합성 Dataset이나 Ground Truth로 복사하지 않는다.
- 업로드 이미지는 요청 처리 중 메모리 또는 Gradio 전용 임시 디렉터리에서만 다루고 `artifacts/`, `data/` 또는 결과 이력에 영구 저장하지 않는다.
- Gradio가 업로드 파일을 임시 Cache에 기록할 수 있음을 전제로 전용 Temp Directory, 시작 시 정리, 최대 보존시간을 Config로 관리한다. "디스크에 전혀 기록되지 않음"을 보장한다고 표현하지 않는다.
- 업로드 이미지 Binary, 추출 결과, 원본 파일명은 로그에 기록하지 않는다. 로그에는 `request_id`, 확장자, Byte 크기, 처리시간, 성공 여부만 남긴다.
- 화면에 "합성·테스트 문서만 업로드" 안내를 표시한다.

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

`manifest.jsonl`을 이미지 경로, Ground Truth, Split 및 생성 Metadata의 단일 정본으로 사용한다. 별도 `ground_truth.jsonl`은 생성하지 않는다. `image_path`는 Manifest 파일이 있는 Directory를 기준으로 한 상대 경로로 저장하며 절대 경로와 현재 작업 Directory 의존 경로를 금지한다. 경로를 정규화하고 Symbolic Link를 해석한 최종 파일이 선택된 Dataset Root 밖으로 나가면 Path Traversal로 간주해 Model Load 전에 Manifest 오류로 종료한다.

### Manifest Record

```json
{
  "document_id": "SYN-000001",
  "image_path": "images/SYN-000001.png",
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
  "dataset_version": "synthetic-invoice-v1",
  "template_id": "invoice-v1",
  "seed": 100001,
  "generator_version": "1",
  "pii_scan_version": "1",
  "image_sha256": "<sha256>",
  "synthetic": true,
  "pii_scan_passed": true
}
```

이 레코드 형식은 Phase 2 학습 데이터 변환의 입력 계약이다. 필드 삭제나 의미 변경은 금지하고 필드 추가만 허용한다.

`dataset_version`, `generator_version`, `pii_scan_version`, `image_sha256`는 필수다. Hash는 파일 Byte 기준 SHA-256 소문자 Hex로 계산한다. 동일 Seed 재현 테스트는 같은 Lockfile, Font 파일, Pillow 버전에서 Manifest 핵심 필드와 Image Hash가 일치하는지를 확인한다. 서로 다른 OS나 Rendering Library 버전에서 Byte 단위 일치를 보장하지 않으며, Font 경로·Font Hash·Pillow 버전을 생성 Metadata에 기록해 차이를 식별한다.

### `configs/dataset.yaml`

```yaml
version: synthetic-invoice-v1
generator:
  version: "1"
  output_dir: data/synthetic
  default_count: 20
  default_seed: 20260826
  document_type: synthetic_invoice
  template_id: invoice-v1
  schema_path: configs/schema.yaml
  font:
    path: assets/fonts/DejaVuSans.ttf
    min_size: 18
    max_size: 28
  watermark:
    enabled: true
    text: SYNTHETIC TEST DATA
  variations:
    margin_px: [40, 80]
    row_count: [1, 5]
    rotation_degrees: [-2.0, 2.0]
    skew_ratio: [-0.01, 0.01]
    blur_radius: [0.0, 1.0]
    gaussian_noise_std: [0.0, 8.0]
    jpeg_quality: [70, 95]
    brightness_factor: [0.85, 1.15]
    contrast_factor: [0.85, 1.15]
    shadow_probability: 0.2
    optional_field_omit_probability: 0.2

split:
  train: 0.0
  validation: 0.0
  test: 1.0

privacy_scan:
  version: "1"
  enabled: true
  rule_ids: [email, kr_phone, kr_rrn, account_candidate]
```

Font 파일은 재배포 가능한 License를 확인한 뒤 Repository Asset으로 고정하고 License 원문을 함께 저장한다. 기본 Font인 DejaVu Sans는 한글 Glyph가 없다. 현재 Schema 값과 문서 Label은 모두 영문·숫자로 렌더링하므로 문제가 없지만, 합성 문서에 한글 Label이나 값을 넣으려면 `assets/fonts/`에 OFL License의 Noto Sans CJK KR을 추가하고 `generator.font.path`로 선택한다. Generator는 렌더링 문자열에 Font가 지원하지 않는 Glyph가 포함되면 실행 전에 실패한다. Font SHA-256은 실행 시 계산해 Manifest 생성 Metadata에 기록한다. CLI `--count`, `--seed`는 Config Default를 명시적으로 Override하며 실제 사용값을 Manifest에 기록한다.

Generator는 전역 난수 상태에 의존하지 않고 전달받은 단일 Seed에서 파생한 RNG만 사용한다. Dataset Config의 `document_type`과 Field 집합은 `configs/schema.yaml`과 일치해야 하며 Config Loader가 실행 전에 검증한다.

### Split Rules

- `train`, `validation`, `test` 값을 지원한다.
- 현재 Baseline은 `test` split을 사용한다.
- 동일 Template Variant와 동일 Source Record가 여러 split에 중복되지 않도록 한다.
- Phase 2(LoRA SFT)가 승인되기 전까지 train split을 학습에 사용하지 않는다.
- Split 비율은 `configs/dataset.yaml`에서 관리하고 Generator가 임의로 결정하지 않는다.

현재 `v0.1` Split 기본값은 위 Config와 같이 Test 100%다.

---

## 6. Tech Stack

```text
Language          : Python 3.11+
Model Library     : Hugging Face Transformers
Model Class       : Qwen3VLForConditionalGeneration
Processor         : AutoProcessor
Image Library     : Pillow
PDF Rasteriser    : pypdfium2
Runtime           : CUDA GPU
Default Precision : BF16
Config            : YAML
Data / Logging    : JSONL
Report            : JSON + CSV + Markdown summary
CLI               : argparse or equivalent minimal CLI
Web UI            : Gradio (버전 고정)
Testing           : pytest
```

호환성 기준:

- Qwen3-VL 공식 최소 요구사항은 `transformers>=4.57`이다. 2026-09-02 Phase 1 초기 Pin은 `transformers==5.16.1`로 하고 RunPod GPU Smoke Test에서 호환성을 확인한다.
- `device_map: auto`를 사용하는 환경은 `accelerate`를 명시적 Dependency로 포함한다.
- PDF 페이지 렌더링은 `pypdfium2`를 사용한다. 시스템 패키지 설치가 필요 없고 Windows/Linux 휠이 제공되며 라이선스가 permissive하다. PyMuPDF는 AGPL, pdf2image는 poppler 별도 설치가 필요해 제외했다.
- PyTorch/Torchvision은 RunPod CUDA Driver와 호환되는 동일 Release 조합을 사용한다.
- `pyproject.toml`에는 공통 Dependency와 `dev`, `gpu`, `web` Group의 허용 범위를 기록한다. Windows Local 개발용 `requirements-local.lock.txt`와 Linux/CUDA RunPod용 `requirements-runpod.lock.txt`를 분리해 exact version으로 고정한다.
- 2026-09-02 Phase 1 초기 Web UI Pin은 `gradio==6.26.0`이다. Pillow, PyYAML, pytest를 포함한 나머지 Dependency도 Lockfile에 exact version을 기록한다.
- Git Branch나 설치 시점에 따라 바뀌는 `git+https://...@main` Dependency는 사용하지 않는다.

Dependency 버전 검증 기준일은 2026-09-02이며 Qwen3-VL 공식 저장소와 PyPI의 Transformers/Gradio Release를 기준으로 한다. 설치 직전 Version 존재 여부와 Yank 여부를 다시 확인하고 결과를 Lockfile과 README에 기록한다.

Web UI에 Gradio를 선택한 이유:

- Python 단일 파일로 업로드·결과 표시 화면을 구성할 수 있어 별도 Frontend Build와 REST API 설계가 필요 없다.
- `extraction.extract_document()`를 그대로 Handler로 연결할 수 있어 CLI와 추출 경로가 동일하다.
- Phase 2에서 모델 선택 Dropdown 정도의 확장이 Config 변경 수준으로 가능하다.
- Phase 3에서 제거할 때 `web_app.py`와 CLI `web` 명령만 삭제하면 된다.

과도한 외부 라이브러리를 추가하지 않는다. 의존성을 추가할 때는 사용 이유를 README에 기록하고 버전을 고정한다.

---

## 7. Model Configuration

### Model Candidates

```text
Default : Qwen/Qwen3-VL-8B-Instruct
Optional: Qwen/Qwen3-VL-4B-Instruct (Config 교체 비교용, 필수 실행 아님)
```

8B Base Model로 전체 Pipeline을 완성한다. 4B는 동일 Dataset, Prompt, Generation Config로 Config만 교체해 실행 가능한 구조를 유지하되, 실제 비교 실행은 필요 시에만 수행한다.

### `configs/model-8b.yaml`

```yaml
model:
  id: Qwen/Qwen3-VL-8B-Instruct
  revision: main
  device: cuda
  dtype: bfloat16
  device_map: auto
  allow_cpu_offload: false
  attn_implementation: sdpa
  trust_remote_code: false
  quantization: null

image:
  min_pixels: 65536
  max_pixels: 4194304

generation:
  max_new_tokens: 1024
  do_sample: false
```

`configs/model-4b.yaml`은 `model.id`만 `Qwen/Qwen3-VL-4B-Instruct`로 변경하는 것을 기본으로 한다.

Phase 2에서는 `model` 섹션에 Adapter 관련 키가 추가될 예정이다. Phase 1에서는 해당 키를 미리 두지 않으며, Config 검증은 섹션별로 분리해 키 추가가 기존 검증을 깨지 않도록 한다.

### Reproducibility Rules

- Model ID와 Revision을 Run Metadata에 기록한다.
- 새 Run은 첫 문서 처리 전에 요청 Revision을 Hugging Face commit SHA로 resolve해 기록한다. Resume은 Config의 가변 Revision(예: `main`)을 다시 resolve하지 않고 `run_metadata.json`의 `resolved_revision`을 사용한다.
- Transformers/PyTorch/CUDA 버전을 Run Metadata에 기록한다.
- 실제 `hf_device_map`, CPU/Disk Offload 여부와 `attn_implementation`을 Run Metadata에 기록한다.
- `generation_config`에는 YAML Override뿐 아니라 모델 기본값과 합쳐진 실제 유효 설정을 기록한다.
- 최종 재현 환경은 Platform별 Lockfile로 관리하고 Run Artifact에는 실제 실행한 RunPod Lockfile을 Snapshot한다.
- GPU VRAM 부족 시에만 4-bit Quantization을 별도 Config로 검토한다.
- Quantized 결과와 BF16 결과를 같은 비교군으로 섞지 않는다.
- CPU inference는 모델 Smoke Test의 기본 경로로 사용하지 않는다.

---

## 8. Input Contract

입력 검증의 단일 정본은 `configs/input.yaml`이다.

```yaml
version: input-v1
input:
  allowed_extensions: [".png", ".jpg", ".jpeg"]
  max_file_mb: 10
  max_width: 10000
  max_height: 10000
  max_decode_pixels: 40000000
  verify_actual_format: true
  apply_exif_orientation: true
  max_pdf_pages: 10
  pdf_render_dpi: 150
```

파일명 확장자만 신뢰하지 않는다. Pillow로 실제 형식을 확인하고 PNG/JPEG만 허용한다. Decode 전에 Pillow의 Decompression Bomb 방어를 활성화하고, Decode 후 가로·세로·총 Pixel 수를 다시 검증한다. EXIF Orientation을 적용한 뒤 RGB로 정규화한다. `image.max_pixels`는 Model Processor에 전달할 추론 해상도 상한이고, `input.max_decode_pixels`는 악성·비정상 압축 이미지 방어 상한이므로 서로 다른 값이다.

지원 파일 형식:

```text
.png
.jpg
.jpeg
.pdf
```

PDF는 `input.pdf_render_dpi`로 페이지를 이미지로 렌더링한다. 스캔 문서는 텍스트 레이어가 없으므로 텍스트를 추출하지 않고 이미지로만 다룬다. 페이지 수가 `input.max_pdf_pages`를 넘으면 `too_many_pages`로 거부한다. 렌더링된 각 페이지도 `max_width`, `max_height`, `max_decode_pixels` 검사를 받는다.

### Single Image (CLI)

```bash
python -m src.cli infer \
  --config configs/model-8b.yaml \
  --schema configs/schema.yaml \
  --prompt prompts/extraction-v2.txt \
  --input-config configs/input.yaml \
  --image data/synthetic/images/SYN-000001.png
```

### Batch Baseline (CLI)

```bash
python -m src.cli baseline \
  --config configs/model-8b.yaml \
  --schema configs/schema.yaml \
  --prompt prompts/extraction-v2.txt \
  --input-config configs/input.yaml \
  --dataset-config configs/dataset.yaml \
  --evaluation-config configs/evaluation.yaml \
  --manifest data/synthetic/manifest.jsonl \
  --split test
```

### Web UI Upload

- 한 번에 이미지 1장만 업로드한다.
- 허용 형식과 크기·해상도 제한은 CLI/Batch와 동일한 `configs/input.yaml`에서 관리한다.
- 업로드 이미지는 CLI `infer`와 동일하게 `extraction.extract_document()`로 처리한다.

입력 파일이 없거나 읽을 수 없고, 지원 형식이 아니거나 manifest가 유효하지 않은 경우 명확한 오류를 반환한다. Web UI에서는 오류를 화면에 표시하고 프로세스를 종료하지 않는다.

---

## 9. Schema and Prompt Contract

### Field Specification

무엇을 추출할지는 **Field Specification**이 정한다. Field Specification은 두 곳에서 온다.

1. **저장된 파일** (`configs/schema.yaml`) — Batch와 재현 가능한 Run이 사용한다.
2. **요청 시 입력** — Web UI의 필드 목록 입력란. 실제 문서에서 무엇을 뽑을지 그때그때 정한다.

둘은 런타임에서 같은 타입(`FieldSpec`)이고, 이후 파이프라인은 출처를 구분하지 않는다. Prompt는 Field Specification에서 렌더링되고, 응답은 같은 Field Specification으로 검증된다. 즉석 요청도 저장된 것과 똑같이 Key/Type 검사를 받는다.

**Field Specification마다 고유 식별자를 갖는다.** 저장된 파일은 자신의 `version`을, 입력된 명세는 `request:<hash>`를 쓴다. Hash는 필드 목록·타입·required·document_type·추가 지시를 모두 반영하므로, 같은 요청은 항상 같은 식별자를, 다른 요청은 다른 식별자를 갖는다. 두 결과는 이 값이 같을 때만 비교 가능하다.

Batch Run과 자동 평가는 저장된 파일만 사용한다. Ground Truth가 고정된 필드 집합을 전제하기 때문이다.

저장된 Field Specification은 `configs/schema.yaml`에서 관리한다.

```yaml
version: synthetic-invoice-v1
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

**반복 행(Repeating Group).** 품목표처럼 한 문서 안에서 여러 줄이 반복되는 항목은 별도 그룹으로 지정한다. 요청 입력에서는 `[rows]` 줄로 구분한다. 위쪽은 문서당 값 하나(Document Field), 아래쪽은 행마다 값 하나(Row Field)다.

```text
invoice_no
total_usd: number

[rows]
line_no
description
unit_price_usd: number
```

- 모델은 행 배열을 `rows` Key에 담아 반환한다. 따라서 Document Field 이름으로 `rows`를 쓸 수 없다.
- 같은 이름이 두 그룹에 동시에 있어도 된다. 문서 합계와 행 합계는 다른 질문이다.
- 필드를 두 그룹 사이로 옮기면 Field Specification 식별자가 바뀐다. 이름이 같아도 다른 질문이기 때문이다.
- 행 Field 수 상한은 20이다.
- `[rows]`를 쓰지 않으면 기존과 완전히 동일하게 동작한다. 행 그룹은 선택 사항이다.
- 저장된 Schema 파일은 Phase 1에서 행 그룹을 선언하지 않는다. Batch와 자동 평가는 행을 다루지 않으며, 행 단위 Metric은 별도 Spec 대상이다.

업무 필드와 허용오차는 기술 코드가 임의로 결정하지 않는다. Config로 주어진 Schema와 Normalization Rule만 사용한다.

저장된 Field Specification 파일은 선택적으로 `instruction` Key를 가질 수 있다. 그 값은 아래 Prompt Rules의 추가 지시로 전달된다.

Schema 규칙:

- `version`은 필수이며 Run Response와 Artifact에 기록한다.
- 모델이 출력해야 하는 JSON은 `fields`에 정의된 Key를 가진 **Flat JSON Object**다. `document_id`, `document_type`, `fields`, `warnings` Wrapper는 모델 출력 대상이 아니다. 행 그룹을 요청한 경우에만 `rows` Key가 추가되고, 그 값은 Object의 배열이다.
- 행 검증은 행마다 독립적으로 한다. 누락 Key, 요청하지 않은 Key, Type 불일치를 행 번호와 함께 `row_errors`로 보고한다. 실패한 행을 삭제하거나 보정하지 않는다.
- 빈 배열은 실패가 아니다. 표가 없는 페이지에 대한 사실이다.
- 모든 Schema Key는 모델 출력 Object에 존재해야 한다. 문서에 없거나 읽을 수 없는 값은 Key를 생략하지 않고 `null`로 출력한다.
- 모든 Field는 `null`을 허용한다. `required`는 Parser의 null 허용 여부가 아니라 `document_accuracy` 계산에 포함할 Field인지 나타낸다.
- 누락 Key, Schema 외 Key, null이 아닌 값의 Type 불일치는 Schema Validation 실패다. Parser는 Type Coercion, 누락값 생성, Schema 외 Key 제거를 하지 않는다.

### Prompt Rules

Prompt는 `prompts/`에서 중앙 관리하고 모든 추론 CLI에 `--prompt`로 명시한다. 숨은 Default Prompt 경로를 코드에 두지 않는다.

Prompt Template은 두 개의 Placeholder를 지원한다.

- `{{SCHEMA_ROWS_JSON}}` — 선택, 최대 한 번. 행 Field 이름과 Type을 담은 Object 하나를 배열에 넣어(`[{"line_no": "string"}]`) 치환한다. 행 그룹이 없으면 `[]`다. 행 그룹을 요청했는데 Template에 이 Placeholder가 없으면 실행을 거부한다. 모델에게 행을 요청하지 않은 채 행을 기다리게 되기 때문이다.
- `{{SCHEMA_FIELDS_JSON}}` — 필수, 정확히 한 번. Field Specification의 Field 이름과 Type을 Key 정렬한 JSON(`{"invoice_no": "string"}`)으로 치환한다. `required`는 넣지 않는다. 모든 Field는 어차피 `null`을 허용하므로, required를 알려주면 문서에 없는 값을 지어내도록 유도할 뿐이다. required는 Evaluation의 `document_accuracy` 계산에만 쓴다.
- `{{EXTRA_INSTRUCTION}}` — 선택, 최대 한 번. 요청자가 입력한 추가 지시를 담는다. 지시가 없으면 빈 문자열로 치환된다.

추가 지시가 주어졌는데 Template에 `{{EXTRA_INSTRUCTION}}`이 없으면 실행 전에 실패한다. 조용히 버리면 모델이 요청자가 지시한 내용을 보지 못한 채 답하게 된다.

`prompts/extraction-v1.txt`는 지시 자리가 없는 초기 Template이고, `prompts/extraction-v2.txt`가 둘 다 갖는다. v1은 다음 단일 Placeholder를 사용한다.

```text
Extract the requested fields from the document image.

Schema fields and types:
{{SCHEMA_FIELDS_JSON}}

Rules:
- Return every schema key exactly once in a flat JSON object.
- Use null when a value is absent or unreadable.
- Do not guess, infer, or add fields.
- Return only the JSON object without markdown or explanation.
```

`extraction.py`는 `{{SCHEMA_FIELDS_JSON}}`을 Field 이름과 Type을 Key 정렬한 JSON으로 정확히 한 번 치환하고, 미치환 또는 알 수 없는 Placeholder가 남으면 실행 전에 실패한다. Processor Message는 User Role의 Image 1개와 렌더링된 Prompt Text 1개로 구성하며 이 프로젝트 코드는 System Prompt를 추가하지 않는다. 모델의 Chat Template이 기본 System Prompt를 자체 삽입하는지는 Step 3에서 렌더링 결과로 확인해 기록하고, 확인 전에는 "System Prompt 없음"이라고 표현하지 않는다. `AutoProcessor.apply_chat_template(..., add_generation_prompt=true)`를 사용하고, Decode 시 입력 Token을 제거한 생성 Token만 Raw Response로 보존한다.

- 문서에서 확인 가능한 값만 추출한다.
- 존재하지 않거나 확인할 수 없는 값은 `null`로 반환한다.
- 추측하거나 값을 보완하지 않는다.
- Schema에 정의된 Key를 모두 포함한 Flat JSON Object만 반환한다.
- JSON Object 외의 설명 문장을 출력하지 않는다.
- Prompt Version은 파일 Stem(예: `extraction-v1`)으로 정하고 파일 Byte 기준 SHA-256과 함께 기록한다.
- Prompt 문자열을 다른 모듈에 분산시키지 않는다.
- CLI와 Web UI는 같은 Prompt 파일을 사용한다.
- Phase 2 학습 데이터 변환은 추론과 동일한 Prompt 파일과 Version을 사용해야 한다.

---

## 10. Output Contract

### Parsed Prediction

모델 Raw Response의 JSON Object를 문법적으로 Parsing한 결과를 `candidate_fields`라고 한다. Schema Validation까지 통과한 경우에만 서비스가 신뢰 가능한 `document_id`, Schema의 `document_type`, `candidate_fields`를 조합해 Parsed Prediction을 만든다. `document_id`와 `document_type`은 모델이 추출한 값이 아니다.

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

행 그룹을 요청하면 `prediction`에 `rows`가 추가된다. 요청하지 않으면 빈 배열이다. Key 자체를 없애지 않는 이유는 `prediction`의 형태가 요청에 따라 달라지지 않게 하기 위해서다.

```json
{
  "document_id": null,
  "document_type": "commercial_invoice",
  "fields": { "invoice_no": "IAHA38857", "total_usd": 693.97 },
  "rows": [
    { "line_no": "1.1", "description": "...", "unit_price_usd": 131.95 },
    { "line_no": "2.1", "description": "...", "unit_price_usd": 313.49 }
  ],
  "warnings": ["merged_from_multiple_pages"]
}
```

규칙:

- Schema에 없는 Field를 임의로 추가하지 않는다.
- Parser는 모델이 반환하지 않은 Field 값을 생성하지 않고, Type을 강제 변환하지 않으며, Schema 외 Field를 삭제하지 않는다.
- 서비스 계층이 추가하는 `document_id`, `document_type`, `warnings` Metadata는 모델 Field 값 생성으로 간주하지 않는다.
- `warnings`는 Parser가 허용된 최소 정리를 수행했음을 알리는 고정 Code 문자열 배열이다. 초기 Code는 `markdown_fence_removed`(Code Fence 제거), `surrounding_text_removed`(JSON Object 앞뒤 설명 문장 제거)다. Raw Response가 순수 JSON Object였으면 빈 배열이다. Field 값 변경, Type 변환, Key 보정은 Warning 대상이 아니라 금지 항목이다.
- 확인할 수 없는 값은 `null`을 유지한다.
- Raw Response는 Parsed Prediction과 분리해 Run Artifact에 보존한다.
- 복잡한 JSON Repair를 수행하지 않는다.
- Markdown Code Fence 제거와 JSON Object 범위 추출 정도의 최소 정리만 허용한다.
- Parsing 실패를 정상 결과로 위장하지 않는다.
- Web UI는 CLI와 동일한 Parsed Prediction 구조를 화면에 표시한다.

### Extraction Response Contract

`extraction.extract_document()`의 반환 구조다. Phase 1 CLI `infer`와 Web UI가 사용하고, Phase 3 FastAPI 응답 본문과 Frontend 표시 데이터로 그대로 사용한다. 필드 삭제나 의미 변경을 금지하고 추가만 허용한다.

```json
{
  "contract_version": "1",
  "request_id": "req-550e8400-e29b-41d4-a716-446655440000",
  "source": {
    "filename": "SYN-000001.png",
    "document_id": "SYN-000001"
  },
  "status": "ok",
  "error": null,
  "parsing_success": true,
  "schema_validation_success": true,
  "candidate_fields": {
    "invoice_no": "TEST-2026-000001",
    "date": "2026-08-26",
    "supplier": "EXAMPLE-SUPPLIER-001",
    "currency": "KRW",
    "total_amount": 120000,
    "reference_note": null
  },
  "validation": {
    "missing_fields": [],
    "unexpected_fields": [],
    "type_errors": [],
    "row_errors": []
  },
  "prediction": {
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
  },
  "raw_response": "{\"invoice_no\":\"TEST-2026-000001\",\"date\":\"2026-08-26\",\"supplier\":\"EXAMPLE-SUPPLIER-001\",\"currency\":\"KRW\",\"total_amount\":120000,\"reference_note\":null}",
  "model": {
    "model_id": "Qwen/Qwen3-VL-8B-Instruct",
    "resolved_revision": "<commit-sha>",
    "prompt_version": "extraction-v1",
    "schema_version": "synthetic-invoice-v1",
    "generation_config": {"max_new_tokens": 1024, "do_sample": false},
    "attn_implementation": "sdpa",
    "device_map": {"": 0},
    "cpu_or_disk_offload": false
  },
  "runtime": {
    "latency_ms": 2310,
    "inference_latency_ms": 2180,
    "peak_vram_mb": 17920,
    "peak_vram_reserved_mb": 18432
  }
}
```

필드 규칙:

- `contract_version`: 응답 구조 버전. 호환되지 않는 변경 시에만 올린다.
- `model.schema_version`: 사용된 Field Specification의 식별자. 저장된 파일이면 그 `version`, 요청 입력이면 `request:<hash>`다. 두 결과는 이 값이 같을 때만 비교 가능하다.
- `model.field_spec_sha256`, `model.field_spec_source`, `model.instruction_provided`: 어떤 명세가 어디서 왔고 추가 지시가 있었는지. 지시 원문은 응답에 담지 않는다.
- `request_id`: `req-<UUIDv4>` 형식의 호출 단위 식별자. Batch에서는 `document_id`와 함께 기록한다.
- `source.document_id`: Manifest 기반 호출에서만 값이 있고 Web UI 업로드에서는 `null`이다.
- `status`: `ok`, `parse_failed`, `schema_validation_failed`, `input_error`, `inference_error` 중 하나.
- `error`: `status`가 `ok`가 아닐 때 `{"code": "...", "message": "..."}`. `ok`이면 `null`. 원문 스택 트레이스와 Secret을 포함하지 않는다.
- `prediction`: `status`가 `ok`일 때 Parsed Prediction. 그 외에는 `null`.
- `parsing_success`: Raw Response에서 Top-level JSON Object를 문법적으로 추출했는지 나타낸다. 추론 전 실패에서는 `null`이다.
- `schema_validation_success`: JSON Parsing 성공 후 Schema Key/Type 검증 결과다. Parsing 이전 실패에서는 `null`이다.
- `candidate_fields`: JSON Parsing에 성공한 원본 Object다. 누락·추가·Type 오류를 수정하지 않으므로 Schema Validation 실패 분석과 Hallucination 계산에 사용할 수 있다. Parsing 실패 전에는 `null`이다.
- `validation`: `missing_fields`, `unexpected_fields`, `type_errors`를 포함하며 JSON Parsing 성공 시 항상 존재한다. 각 항목에는 Field 이름과 기대/실제 Type 같은 비민감 정보만 기록한다.
- `raw_response`: Response 필드 자체는 항상 존재한다. Decode된 모델 응답이 있으면 문자열, 입력 오류나 Decode 전 추론 실패면 `null`이다. 표시 여부는 UI Config로만 제어한다.
- `model`: 모델 로드에 성공한 프로세스에서 항상 존재한다. 모델 로드 실패는 프로세스 수준 예외이므로 Extraction Response를 만들지 않는다.
- `runtime`: `input_error`에서는 `null`, `inference_error`에서는 측정 가능한 부분만 포함할 수 있다.
- `runtime.latency_ms`: 모델 로드와 UI Queue 대기를 제외하고 입력 Decode/검증부터 Parsing/Response 조립까지의 End-to-end 시간이다.
- `runtime.inference_latency_ms`: Processor 전처리, `generate`, Decode 시간이다. CUDA 작업 전후에 `torch.cuda.synchronize()`를 호출해 측정한다.
- `runtime.peak_vram_mb`: 요청 직전 `reset_peak_memory_stats()` 후 측정한 `max_memory_allocated()` 기준이며 현재 상주 Model Weight를 포함한다. Reserved Memory는 `peak_vram_reserved_mb`로 별도 기록한다.

Status별 필드 관계:

| status | raw_response | parsing_success | schema_validation_success | candidate_fields | prediction |
|---|---|---:|---:|---|---|
| `ok` | 문자열 | `true` | `true` | Object | Object |
| `parse_failed` | 문자열 | `false` | `null` | `null` | `null` |
| `schema_validation_failed` | 문자열 | `true` | `false` | Object | `null` |
| `input_error` | `null` | `null` | `null` | `null` | `null` |
| `inference_error` | `null` | `null` | `null` | `null` | `null` |

### Multi-page Documents

입력이 PDF면 페이지마다 독립적으로 추출하고 결과를 문서 단위로 병합한다. Schema는 문서를 기술하고 Ground Truth도 문서당 한 건이기 때문이다.

- `source.page_count`: 페이지 수. 이미지 파일은 1이고, 입력이 거부되어 아무것도 디코딩하지 못한 `input_error`에서는 0이다.
- `pages`: 페이지별 결과 배열. 각 항목은 `page`, `status`, `parsing_success`, `schema_validation_success`, `candidate_fields`, `validation`, `warnings`, `raw_response`, `runtime`, `error`를 가진다. 이미지 입력도 1개짜리 배열을 갖는다.
- 최상위 `candidate_fields`: 페이지 병합 결과다. Schema Field마다 페이지 순서로 처음 나온 non-null 값을 쓴다. 어떤 페이지도 만들지 않은 Key는 병합 결과에도 없어서 Schema Validation이 누락으로 잡는다. Schema 외 Key도 버리지 않고 유지한다.
- `field_sources`: 각 값이 몇 페이지에서 왔는지 기록한다. 값이 null이거나 Key가 없으면 `null`이다.
- **행은 병합 규칙이 다르다.** 표는 페이지마다 반복되는 것이 아니라 페이지를 넘어 이어지므로, `rows`는 페이지 순서대로 **이어붙인다**. Document Field처럼 첫 non-null을 취하면 2페이지 이후의 행이 전부 사라진다.
- `row_sources`: 병합된 행 배열과 같은 길이의 배열로, 각 행이 몇 페이지에서 왔는지 기록한다. 행 그룹을 요청하지 않았으면 빈 배열이다.
- 어떤 페이지가 `rows`를 배열이 아닌 값으로 반환하면 그 값을 그대로 남겨 Schema Validation이 잡게 한다. Parser는 형태를 고치지 않는다.
- 최상위 `raw_response`: 페이지가 1개면 그 페이지의 Raw Response, 2개 이상이면 `null`이다. 여러 Raw Response를 이어붙이면 모델이 낸 응답이 아니게 되므로 `pages[].raw_response`가 정본이다.
- `prediction.warnings`: 병합된 예측에는 `merged_from_multiple_pages`가 붙는다.
- 모든 페이지가 `inference_error`면 문서도 `inference_error`, 어떤 페이지도 파싱되지 않으면 `parse_failed`다. 그 외에는 병합 결과의 Schema Validation이 문서 status를 정한다. 한 페이지가 실패해도 나머지 페이지의 값은 살아남는다.
- `runtime.inference_latency_ms`는 페이지 합, `peak_vram_mb`는 페이지 최댓값이다.

Batch Runner의 `predictions.jsonl`과 `raw_responses.jsonl`은 이 Response에서 필요한 부분을 분리해 기록한다. `raw_responses.jsonl`은 페이지마다 한 줄이며 `page` 필드를 갖는다. 같은 정보를 두 형식으로 따로 계산하지 않는다. 상세 레코드 형식은 `13. Run Artifacts and Logging`을 따른다.

---

## 11. Web UI Contract

Phase 1 Web UI는 튜닝 없이 문서 업로드 → 추출 결과 확인만 제공한다.

### 실행

```bash
python -m src.cli web \
  --config configs/model-8b.yaml \
  --schema configs/schema.yaml \
  --prompt prompts/extraction-v2.txt \
  --input-config configs/input.yaml \
  --web-config configs/web.yaml
```

### `configs/web.yaml`

```yaml
web:
  host: 127.0.0.1
  port: 7860
  share: false
  event_concurrency: 1
  show_raw_response: true
  show_runtime_metrics: true
  synthetic_notice: true
  temp_dir: .runtime/gradio-temp
  cleanup_temp_on_start: true
  max_temp_age_hours: 24
  analytics_enabled: false
```

### 화면 구성

입력:

- **추출할 필드 목록** (필수). 한 줄에 한 필드. 이름만 쓰면 string이고, `: number`·`: integer`·`: boolean`으로 타입을 지정한다. `#`로 시작하는 줄과 빈 줄은 무시한다. 품목표처럼 반복되는 항목은 `[rows]` 줄 아래에 적는다. 화면은 `--schema`로 준 파일의 필드로 미리 채운다.
- **추가 지시** (선택). 이 요청에만 적용되는 안내. Prompt Template에 `{{EXTRA_INSTRUCTION}}`이 없으면 입력란을 비활성화한다.
- 이미지 또는 PDF 업로드 (1건, `configs/input.yaml` 제한 적용)
- 실행 버튼

필드 목록이 해석되지 않으면 모델을 호출하지 않고 `input_error`(`invalid_field_spec`)를 반환한다. 오류는 줄 번호와 함께 한 번에 모두 보고한다.

출력 (모두 Extraction Response의 필드를 그대로 표시한다):

- `prediction.fields`, `prediction.warnings` JSON
- `prediction.rows` 테이블. 행이 없으면 표시하지 않는다. 여러 페이지 문서에서는 각 행의 출처 페이지를 함께 보여준다. 표는 배치일 뿐이며 값을 다시 해석하지 않는다.
- `status`, `parsing_success`, `schema_validation_success`, `validation`, `error.message`
- `raw_response` (`show_raw_response`가 true인 경우)
- `runtime.latency_ms`, `runtime.peak_vram_mb` (`show_runtime_metrics`가 true인 경우)
- `model.model_id`, `model.prompt_version`, `model.schema_version`
- 합성·테스트 문서만 업로드하라는 안내 (`synthetic_notice`가 true인 경우)

### 동작 규칙

- 프로세스 시작 시 `model_loader`로 Model/Processor를 한 번만 로드하고 요청마다 재사용한다.
- 요청 Event 동시성은 1로 고정한다. Gradio 내부 Event Queue는 Framework 동작으로 허용하되 별도 외부 Queue, Worker, 비동기 Job System은 구현하지 않는다.
- Handler는 `extraction.extract_document()`를 호출하고 반환된 Response를 화면 컴포넌트에 배치만 한다. UI 전용 추론·파싱·오류 판단 로직을 두지 않는다.
- Handler는 Gradio 업로드 임시 파일을 bytes와 원본 표시용 파일명으로 변환한 뒤 임시 경로를 서비스 계층에 노출하지 않는다. 업로드가 없거나 임시 파일을 읽지 못하면 `extraction.input_error_response()`로 Response를 만들어 같은 방식으로 표시한다.
- Gradio 관련 코드는 `web_app.py`에만 존재한다. 다른 모듈은 Gradio를 import하지 않는다.
- 업로드 이미지와 결과를 `data/`, `artifacts/` 또는 결과 이력에 영구 저장하지 않는다. Gradio 업로드 Temp/Cache는 `temp_dir`에 격리하고 Config의 정리 정책을 적용한다.
- Flagging/Feedback 저장 기능을 비활성화하고 원본 파일 경로나 업로드 파일을 Output Component로 반환하지 않는다.
- 인증이 없으므로 Config Validator는 `host=127.0.0.1`, `share=false`만 허용한다. RunPod에서는 SSH Port Forwarding으로 접근하고 Public Port 노출을 금지한다.
- 추출할 필드와 추가 지시만 화면에서 정한다. Prompt Template 자체, Model, Generation Config를 화면에서 수정하는 기능은 만들지 않는다.
- 개별 요청 실패는 Response의 `status`와 `error`를 화면에 표시하고 프로세스를 유지한다.

### Phase 2·3 확장 지점

- Phase 2: Base/Adapter 모델 선택은 Config 목록과 `model_loader` 확장으로 추가한다. 서비스 함수 시그니처는 유지한다.
- Phase 3: FastAPI Endpoint가 같은 `extract_document()`를 호출하고 같은 Response를 반환한다. Frontend는 Response 구조에 맞춰 화면을 구성한다. 이 시점에 `web_app.py`와 CLI `web` 명령을 제거해도 다른 모듈에 영향이 없어야 한다.
- 모델 선택 UI, API Endpoint는 각 Phase 승인 전까지 만들지 않는다.

### 테스트

- `extract_document()`는 Gradio 없이 테스트한다. 실제 `inference` 대신 고정 Raw Response를 반환하는 대체 함수를 주입해 Response 구조, `status`별 분기, 오류 데이터화를 검증한다.
- Web UI Handler는 서비스 함수를 대체 함수로 바꿔 Response → 화면 값 배치만 검증한다.
- 확장자·Byte 크기·실제 이미지 형식·Dimension·Decode Pixel·EXIF Orientation 검증 테스트를 포함한다.
- `host`, `share`, Temp Directory, 업로드 크기가 안전한 Launch 인자로 전달되는지 테스트한다.
- Gradio 앱 기동과 실제 모델 추론은 GPU Smoke Test에서만 수행한다.

---

## 12. Evaluation Contract

평가는 Ground Truth와 Prediction을 자동 비교한다.

### Required Metrics

- `total_document_count`, `input_error_count`, `inference_error_count`, `parse_failed_count`, `schema_validation_failed_count`
- `json_parse_rate`
- `schema_validation_rate`
- `field_exact_match` — 전체 및 필드별
- `document_accuracy` — 필수 필드 전체가 일치하는 문서 비율
- `missing_rate` — Ground Truth 값이 있으나 Prediction이 `null` 또는 누락된 비율
- `hallucination_rate` — Schema Field의 Ground Truth가 `null`인데 값이 생성된 비율
- `unexpected_field_count`, `documents_with_unexpected_fields_rate` — Schema 외 Key는 별도 집계
- `avg_latency_ms`
- `p95_latency_ms`
- `peak_vram_mb`
- `documents_per_minute`

비용 정보가 Config로 제공되는 경우에만 `estimated_cost_per_document`를 계산한다. 가격을 코드에 하드코딩하지 않는다.

### Metric Denominators and Failure Handling

- 평가 대상은 Run Manifest Snapshot의 선택된 Split에 속한 고유 `document_id`다. Resume로 여러 Attempt가 있으면 가장 큰 `attempt`의 완전한 레코드 하나만 사용한다.
- 용어: **Pipeline 실패 문서**는 최신 Attempt의 `status`가 `input_error`, `inference_error`, `parse_failed` 중 하나인 문서다. `schema_validation_failed`는 Pipeline 실패가 아니며 아래 규칙을 따른다. **기록된 문서 수**는 `status`와 관계없이 최신 Attempt 레코드가 존재하는 평가 대상 문서 수다.
- Field 단위 Metric(`field_exact_match`, `missing_rate`, `hallucination_rate`)은 `prediction.fields`가 아니라 `candidate_fields`를 Normalization한 값으로 계산한다. 따라서 `schema_validation_failed` 문서도 Field 단위 점수를 받을 수 있다. 예를 들어 `total_amount`가 문자열 `"120000"`으로 반환되면 Schema Validation은 실패하지만 `to_integer` Normalization 후 Field Exact Match는 성공으로 계산한다. Pipeline 실패 문서는 `candidate_fields`가 없으므로 모든 Field가 불일치·Missing으로 계산된다.
- `json_parse_rate` = `parsing_success=true` 문서 수 / `raw_response`가 존재하는 문서 수다. 분모가 0이면 값은 `null`이며 Count를 함께 출력한다.
- `schema_validation_rate` = `schema_validation_success=true` 문서 수 / `parsing_success=true` 문서 수다. 분모가 0이면 `null`이다.
- `field_exact_match` 분모는 평가 대상 전체 문서 × 해당 Schema Field다. Pipeline 실패 또는 Candidate Key 누락은 불일치로 계산한다.
- `document_accuracy`는 `schema_validation_success=true`이고 `required=true`인 모든 Field가 Normalization 후 정확히 일치한 문서 비율이다. 분모는 평가 대상 전체 문서다. Pipeline 실패 문서와 `schema_validation_failed` 문서는 Field 값이 맞더라도 부정확 문서로 계산한다. 문서 단위 정확도는 구조 준수를 포함한다는 의미다.
- `missing_rate` 분모는 Ground Truth가 non-null인 Schema Field Cell 수다. Candidate가 없거나 Key 누락 또는 `null`이면 Missing이다.
- `hallucination_rate` 분모는 Ground Truth가 `null`인 Schema Field Cell 수다. Candidate의 동일 Key가 non-null이면 Hallucination이다. Schema 외 Key는 이 분모에 섞지 않는다.
- `documents_with_unexpected_fields_rate` 분모는 `candidate_fields`가 존재하는 문서 수이며, Schema 외 Key가 하나 이상이면 해당 문서를 1건으로 계산한다.
- 모든 Rate는 분자·분모 Count를 `metrics.json`에 함께 기록한다. 분모가 0이면 Rate는 JSON `null`로 저장한다.
- `avg_latency_ms`, `p95_latency_ms`는 `runtime.latency_ms`가 존재하는 문서만 사용한다. p95는 정렬 후 `ceil(0.95 * N)`번째 값을 사용하는 Nearest-rank 방식이다.
- `peak_vram_mb`는 문서별 `runtime.peak_vram_mb`의 최댓값이다. `started_at`은 Model Load와 Snapshot 생성 완료 후 첫 문서 처리 직전에 기록하고, `completed_at`은 마지막 Ledger Flush 직후 기록한다. `documents_per_minute`는 이번 실행에서 처리한 문서 수(이번 실행에서 새로 기록한 Attempt 수, `status` 무관)를 이 Batch Processing Wall-clock 분으로 나누며 Model Load 시간은 제외하고 `model_load_ms`로 별도 기록한다. Resume Run에서는 건너뛴 문서를 분자에 포함하지 않는다.

### Normalization

평가 전 Normalization은 Config로 명시된 항목만 적용한다.

`configs/evaluation.yaml`은 다음 초기 계약을 사용한다. Rule은 배열 순서대로 적용한다.

```yaml
version: evaluation-v1
normalization:
  default:
    - name: strip
    - name: collapse_whitespace
  fields:
    date:
      - name: date_to_iso
        input_formats: ["%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y"]
        on_error: keep_original
    currency:
      - name: uppercase
    total_amount:
      - name: strip_currency_symbols
      - name: remove_group_separators
      - name: to_integer
        on_error: keep_original

metrics:
  p95_method: nearest_rank
  fuzzy_matching: false
  estimated_cost_per_document: null
```

Normalization은 Ground Truth와 Candidate 양쪽에 동일한 Rule을 적용하고 원본 값도 `evaluation_errors.jsonl`에 보존한다. `on_error: keep_original`은 Normalization 실패를 값 누락으로 바꾸지 않고 원본 값으로 Exact Match를 계속한다는 의미다. 비용 단가가 `null`이면 비용 Metric을 생성하지 않는다.

정답과 예측을 억지로 일치시키는 Fuzzy Matching은 기본으로 사용하지 않는다.

### Pass/Fail Decision

업무 수용 기준이 제공되지 않았으므로 코드가 임의의 합격 기준을 정하지 않는다. Metrics를 계산하고 비교표를 생성하되 최종 Pass/Fail은 출력하지 않는다.

### Phase 2 호환

`evaluate`는 Run Directory의 `predictions.jsonl`, `manifest.jsonl`, `schema.yaml`, `evaluation.yaml` Snapshot만 입력으로 받는다. 저장소의 현재 Config, Prompt 또는 Model을 읽지 않는다. Phase 2에서 Adapter 적용 모델의 Run도 같은 명령으로 평가하고 같은 Metrics 표로 Base와 비교할 수 있어야 한다.

---

## 13. Run Artifacts and Logging

모든 Batch 실행은 고유한 `run_id`를 생성한다.

```text
artifacts/
└── <run_id>/
    ├── manifest.jsonl
    ├── model_config.yaml
    ├── input.yaml
    ├── schema.yaml
    ├── prompt.txt
    ├── evaluation.yaml
    ├── dataset.yaml
    ├── environment.lock.txt
    ├── run_metadata.json
    ├── predictions.jsonl
    ├── raw_responses.jsonl
    ├── metrics.json
    ├── field_metrics.csv
    ├── attempt_errors.jsonl
    ├── evaluation_errors.jsonl
    └── summary.md
```

Web UI 요청은 Run Artifact를 생성하지 않는다.

Snapshot 파일은 실행 시작 시 원본 파일 Byte를 복사해 생성하며 Run 중 덮어쓰지 않는다. Hash는 Snapshot 파일 Byte 기준 SHA-256으로 계산한다. `environment.lock.txt`는 실행 Platform에서 실제 적용한 Lockfile을 복사한 파일이며 원본 Lockfile 이름과 Hash를 `run_metadata.json`에 기록한다. `evaluate`는 저장소의 현재 Config가 아니라 이 Snapshot을 읽는다.

### Batch JSONL Record Contract

`predictions.jsonl`은 Resume와 Evaluation의 기본 Ledger다. 각 줄은 Extraction Response에서 `raw_response`와 중복 Model Metadata를 제외하고 다음 필드를 포함한다.

```json
{
  "document_id": "SYN-000001",
  "request_id": "req-550e8400-e29b-41d4-a716-446655440000",
  "attempt": 1,
  "status": "ok",
  "parsing_success": true,
  "schema_validation_success": true,
  "candidate_fields": {"invoice_no": "TEST-2026-000001"},
  "validation": {"missing_fields": [], "unexpected_fields": [], "type_errors": []},
  "prediction": {"document_id": "SYN-000001", "document_type": "synthetic_invoice", "fields": {"invoice_no": "TEST-2026-000001"}, "warnings": []},
  "runtime": {"latency_ms": 2310, "inference_latency_ms": 2180, "peak_vram_mb": 17920, "peak_vram_reserved_mb": 18432},
  "error": null
}
```

예시의 `candidate_fields`와 `prediction.fields`는 가독성을 위해 일부 Field만 표시한 것이다. 실제 `ok` 레코드는 Schema의 모든 Field를 포함해야 한다.

`raw_responses.jsonl`은 Decode된 응답이 있는 Attempt에 대해서만 다음 구조로 기록한다.

```json
{"document_id":"SYN-000001","request_id":"req-550e8400-e29b-41d4-a716-446655440000","attempt":1,"raw_response":"{...}"}
```

`attempt_errors.jsonl`은 Batch Runner가 non-`ok` Attempt마다 Append하는 실행 오류 Ledger다. 각 줄에는 `document_id`, `request_id`, `attempt`, `status`, `error.code`, 안전한 `error.message`를 기록한다. Stack Trace, 원본 이미지 경로와 파일명, Raw Response 본문, Secret을 넣지 않는다. Evaluation은 동일 `document_id`에서 가장 큰 `attempt`의 완전한 `predictions.jsonl` 레코드를 사용한다.

`evaluation_errors.jsonl`은 `evaluate`가 최신 Attempt 기준으로 새로 생성하는 평가 오류 보고서다. Pipeline 실패, Schema Validation 실패, Field 불일치·Missing·Hallucination·Unexpected Field를 구분하고, Field 오류에는 Field 이름과 원본/정규화 Ground Truth 및 Candidate 값을 기록한다. 이미지 경로·파일명, Raw Response 본문, Secret은 넣지 않는다. 같은 Run을 다시 평가하면 Snapshot 입력으로 결정적으로 재생성하며 `attempt_errors.jsonl`을 수정하지 않는다.

### Resume Contract

- 새 Baseline은 `--run-id` 없이 실행하고 새로운 `run_id`를 생성한다.
- Resume은 `--run-id <RUN_ID> --resume`을 함께 지정한다.
- Resume은 Config, Prompt, Manifest, Split을 모두 Run Directory Snapshot과 `run_metadata.json`에서 읽는다. CLI에 별도 Config나 Split 인자를 받지 않는다. 모델은 Snapshot Config의 가변 `revision`이 아니라 `run_metadata.json`의 `resolved_revision`으로 로드한다.
- Resume 전에 Run Directory의 Model/Input/Schema/Prompt/Evaluation/Dataset/Manifest/Environment Lockfile Snapshot 파일 Hash를 다시 계산해 `run_metadata.json`에 기록된 Hash와 비교한다. 하나라도 다르면 Snapshot이 변조된 것으로 보고 기존 Run에 이어 쓰지 않고 오류로 종료한다.
- 새 Run은 원본 Manifest Directory의 절대 경로를 `source_dataset_root`로 기록한다. Resume은 기본적으로 이 경로를 사용하고, Dataset 위치가 바뀐 경우에만 `--dataset-root <PATH>`를 허용한다. 이 옵션은 Config나 Manifest를 변경하지 않고 상대 `image_path`의 기준 Directory만 바꾸며 모든 대상 이미지의 `image_sha256`을 다시 검증한다.
- Resume 시 선택된 Dataset Root를 기준으로 Manifest Snapshot의 상대 `image_path`를 해석하고 파일 존재 여부와 `image_sha256` 일치를 확인한다. 불일치 문서는 `input_error`로 기록한다.
- 기본 Resume은 구조적으로 완전한 `predictions.jsonl` 레코드가 있는 `document_id`를 status와 관계없이 건너뛰고, 기록이 없는 문서만 계속한다.
- `--retry-failed`를 함께 지정하면 최신 status가 non-`ok`인 문서만 다시 실행하고 `attempt`를 1 증가시킨다. 기존 레코드는 보존한다.
- 각 JSONL 레코드는 문서 처리 직후 한 줄 단위로 Append하고 Flush한다. Resume 시 JSONL 전체를 검증하며 마지막 줄이 불완전하면 자동으로 성공 처리하거나 덮어쓰지 않고 복구가 필요하다는 오류를 반환한다.
- Manifest의 중복 `document_id`는 실행 전 오류이며, 한 Attempt 안에서 같은 `document_id`를 두 번 기록하지 않는다.

### `run_metadata.json`

최소 기록 항목:

```text
run_id
started_at / completed_at (UTC ISO-8601)
git_commit / git_dirty
model_id / requested_revision / resolved_revision
processor_class / model_class
prompt_version / prompt_hash
schema_version / schema_hash
dataset_version / manifest_hash / dataset_config_hash / evaluation_config_hash / input_config_hash
source_manifest_path / run_manifest_path / source_dataset_root
split
effective_generation_config
image_config / input_limits
attn_implementation / actual_device_map / cpu_or_disk_offload
python / transformers / torch / cuda versions
chat_template_hash
source_lockfile_name / lockfile_hash
snapshot_hashes (model_config.yaml, input.yaml, schema.yaml, prompt.txt, evaluation.yaml, dataset.yaml, manifest.jsonl, environment.lock.txt)
gpu_name / gpu_count / total_vram_mb
document_count
completed_count / failed_count / retried_count
model_load_ms / run_wall_time_ms
```

Phase 2에서는 Adapter 식별 정보 필드가 추가될 예정이다. 기존 필드명과 의미는 유지한다.

`git_dirty=true`인 Run은 실행을 금지하지 않지만 완전 재현 가능하다고 표시하지 않는다. 로그에 이미지 Binary, 원본 Web Upload 파일명, Hugging Face Token, SSH Key 또는 환경변수 전체 값을 저장하지 않는다.

---

## 14. Project Structure

```text
Qwen3_VL_PoC/
├── SPEC.md
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── requirements-local.lock.txt
├── requirements-runpod.lock.txt
├── .gitignore
├── .gitattributes
│
├── configs/
│   ├── model-8b.yaml
│   ├── model-4b.yaml
│   ├── input.yaml
│   ├── schema.yaml
│   ├── dataset.yaml
│   ├── evaluation.yaml
│   └── web.yaml
│
├── prompts/
│   ├── extraction-v1.txt
│   └── extraction-v2.txt
│
├── assets/
│   └── fonts/
│       ├── DejaVuSans.ttf
│       └── LICENSE-DejaVu.txt
│
├── src/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── model_loader.py
│   ├── inference.py
│   ├── output_parser.py
│   ├── extraction.py
│   ├── baseline_runner.py
│   ├── evaluation.py
│   ├── run_artifacts.py
│   ├── privacy_scan.py
│   └── web_app.py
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
    ├── test_extraction.py
    ├── test_evaluation.py
    ├── test_manifest.py
    ├── test_privacy_scan.py
    ├── test_run_artifacts.py
    ├── test_synthetic_generator.py
    └── test_web_app.py
```

`data/synthetic/`, `artifacts/`, `.runtime/`, `.claude/settings.local.json`, Hugging Face Cache, Model Weight와 Secret은 `.gitignore`에 포함한다. `.gitattributes`는 Markdown, YAML, JSON, Python 파일의 LF 줄바꿈을 고정해 OS 간 불필요한 Diff를 막는다.

Spec에 없는 Layer나 디렉터리를 필요 이상으로 만들지 않는다. Phase 2용 `src/training/`, Phase 3용 `src/api/`와 Frontend 디렉터리는 승인 전까지 만들지 않는다.

---

## 15. Module Responsibilities

### `src/cli.py`

- `infer`, `baseline`, `evaluate`, `web` CLI 명령 제공
- Argument 검증 후 각 책임 모듈을 조합
- `infer`는 `extraction.extract_document()`를 호출해 Extraction Response를 JSON으로 출력
- Model Inference, Parsing, Evaluation 또는 UI 세부 로직을 직접 구현하지 않음

### `src/config.py`

- YAML Config 로드 및 검증
- 경로와 필수값 확인
- Config 간 일관성 확인
- Model/Image/Input/Web/Dataset/Evaluation Config와 Prompt/Schema Version 검증
- 섹션 단위 검증으로 Phase 2 섹션 추가 시 기존 검증이 깨지지 않도록 함

### `src/model_loader.py`

- Processor 및 Qwen3-VL Model 로드
- CUDA, Dtype, Device Map 설정
- 선택적 Quantization 설정
- 실제 Model Revision과 환경정보 수집
- 모든 모듈이 사용하는 유일한 모델 획득 진입점. Phase 2 Adapter 적용은 이 모듈 내부에서 확장
- `allow_cpu_offload=false`일 때 실제 Device Map에 CPU/Disk가 포함되면 명확히 실패

Model과 Processor는 프로세스 시작 시 한 번만 로드한다.

### `src/inference.py`

```text
Image + Prompt
→ Processor
→ Model Generate
→ Decode
→ Raw Response + Runtime Metrics
```

JSON Parsing과 Ground Truth 비교는 수행하지 않는다. 모델이 Base인지 Adapter 적용인지 구분하지 않는다.

### `src/output_parser.py`

- Raw Response에서 Top-level JSON Object를 `candidate_fields`로 추출
- JSON Parsing 성공과 Schema Validation 성공을 별도 반환
- 누락 Key, Schema 외 Key, Type 오류를 수정하지 않고 구조화해 반환
- Raw Response를 수정하지 않고 별도 보존

### `src/extraction.py`

- `image_bytes`, `filename` 기반 이미지 1장 추출 서비스 함수 `extract_document()` 제공
- `extract_document()`가 내부에서 항상 호출하는 입력 검증(확장자, Byte 크기, 실제 형식, Dimension, Decode Pixel, 이미지 로드) 공용 함수 제공
- 호출부가 서비스 함수 호출 전에 입력 실패를 만났을 때 사용하는 `input_error_response()` 공용 함수 제공
- Prompt 구성 → `inference` → `output_parser` 순서를 한 곳에서 조립
- 결과를 `10. Output Contract`의 Extraction Response 구조로 반환
- 입력 오류, 추론 실패, JSON Parsing 실패, Schema Validation 실패를 `status`와 `error`로 데이터화
- Gradio, FastAPI, argparse 등 프레임워크 타입을 인자로 받지 않음
- 모델 로드, Artifact 저장, 화면 구성을 수행하지 않음

CLI `infer`, Web UI Handler, Batch Runner, Phase 3 FastAPI가 공통으로 호출하는 유일한 추출 진입점이다.

### `src/baseline_runner.py`

- Manifest와 Split 로드
- Model Instance 재사용
- 각 문서에 대해 `extract_document()` 호출
- 파일 없음, `image_sha256` 불일치, 읽기 실패는 `extraction.input_error_response()`로 기록
- Batch를 순차 실행
- Response에서 Prediction과 Raw Response를 분리해 즉시 저장
- Run Snapshot Hash를 확인하고 완료된 `document_id`를 건너뛰는 Resume 및 명시적 실패 재시도 지원
- 개별 실패가 전체 Run을 중단시키지 않도록 오류 기록. 서비스 함수를 빠져나온 예상 밖 예외도 `inference_error`로 기록하고 계속 진행하며, 예외 타입을 메시지에 남긴다. Prompt/Schema 결함인 `ExtractionError`만 전체를 중단시킨다

초기 구현은 복잡한 DataLoader, Multiprocessing, Queue를 사용하지 않는다.

### `src/evaluation.py`

- Ground Truth와 Prediction 비교
- 필수 Metrics 계산
- Field Metrics, Error List, Summary 생성
- 임의의 합격 기준을 만들지 않음
- 입력은 Run Directory의 Prediction, Manifest, Schema, Evaluation Config Snapshot으로 한정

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

### `src/web_app.py`

- `configs/web.yaml` 기반 Gradio 화면 구성
- 프로세스당 한 번 로드한 Model/Processor를 Handler에서 재사용
- Handler는 Gradio 입력을 `extract_document()` 인자로 변환하고 Response를 화면 컴포넌트에 배치
- 업로드 이미지와 결과를 저장하지 않음
- 모델 로드, 입력 검증, 추론, 파싱, 오류 판단 로직을 직접 구현하지 않음
- Gradio를 import하는 유일한 모듈. Phase 3에서 제거 대상

### `scripts/generate_synthetic_dataset.py`

- Config와 Seed를 기준으로 합성 Source Record 생성
- 문서 이미지와 Ground Truth 동시 생성
- Visual Variation 적용
- Manifest와 개인정보 검사 결과 저장
- 동일 Seed에서 재현 가능한 결과 생성

이 Script는 합성 Dataset 생성의 Entry Point이며 Model Inference를 수행하지 않는다.

---

## 16. Error Handling

### Input / Manifest Error

- 파일 없음
- 지원하지 않는 확장자
- 확장자와 실제 이미지 형식 불일치
- 파일 Byte 크기, Dimension 또는 Decode Pixel 제한 초과
- 이미지 로드 실패
- 잘못된 JSONL
- 중복 `document_id`
- Ground Truth 또는 Schema 누락
- Split 값 오류
- Web UI 업로드 크기 초과

### Model Error

- Model / Processor Load 실패
- CUDA 사용 불가
- BF16 미지원
- GPU OOM
- Inference 실패

OOM 발생 시 자동으로 4-bit로 전환하지 않는다. 실패와 당시 Config를 기록하고 종료 또는 해당 항목 실패로 처리한다. Web UI는 가능하면 요청 실패로 표시하되 CUDA Context가 정상인지 Health Check한 뒤에만 다음 요청을 받는다. Context 복구를 보장할 수 없으면 프로세스를 명확히 종료한다.

### Parsing Error

- Raw Response 유지
- `parsing_success=false` 기록
- 오류 메시지 기록
- 정상 JSON처럼 보정하지 않음

### Schema Validation Error

- `parsing_success=true`, `schema_validation_success=false` 기록
- 수정하지 않은 `candidate_fields`와 `validation` 상세 유지
- `prediction=null`, `status=schema_validation_failed` 반환

### Privacy Scan Error

- `pii_scan_passed=false` 기록
- 실패 파일은 기본 Dataset Manifest에서 제외
- 탐지된 원문 전체를 로그에 복사하지 않고 Rule ID와 위치 정보만 기록

---

## 17. Implementation Constraints

- Python으로 구현한다.
- 현재 Phase 1 `v0.1` 범위에 필요한 최소 코드만 작성한다.
- 주요 함수에는 Type Hint를 사용한다.
- 과도한 추상화와 불필요한 Design Pattern을 피한다.
- Model Loading, Inference, Parsing, Evaluation, Artifact 저장, Web UI 책임을 분리한다.
- Model ID, Prompt, Schema, Normalization Rule과 경로를 코드 여러 곳에 하드코딩하지 않는다.
- 동일 모델 실행 중 Model/Processor를 다시 로드하지 않는다.
- Dataset과 Artifact를 Git에 commit하지 않는다.
- Secret을 코드, Config, 로그에 저장하지 않는다.
- 실제 고객 문서를 Sample로 만들지 않는다.
- Phase 3 이전에 REST API, RPA 연계, Database, 인증을 구현하지 않는다.
- Training, LoRA/SFT, QLoRA 코드를 구현하지 않는다.
- 추출 순서(Prompt → Inference → Parsing → Response)를 `extraction.py` 외부에서 재구현하지 않는다.
- `2.4 Extensibility Principles`를 위반하는 지름길을 만들지 않는다.
- Production Architecture를 추가하지 않는다.
- 모델 또는 Dataset 성능 목표를 임의로 정하지 않는다.
- 범위 밖 기능이 필요해 보이면 구현하지 말고 README의 `Open Questions`에 기록한다.

---

## 18. Implementation Order

한 번에 전체 기능을 구현하지 않는다. 각 Step이 끝나면 관련 테스트와 실행 예시를 먼저 확인한다.

### Step 1 — Project Skeleton and Config

완료 조건:

- Project Structure 생성
- Git 저장소와 기본 브랜치 `main` 확인
- Model/Input/Schema/Dataset/Evaluation/Web Config와 중앙 Prompt 파일 생성
- Prompt Path/Version/Hash와 Schema Version을 명시적으로 로드
- Config Loader와 교차 Validation 구현 (섹션 단위 검증)
- `pyproject.toml` Dependency Group과 Windows Local Exact Version Lockfile(`requirements-local.lock.txt`) 생성
- `requirements-runpod.lock.txt`는 Step 1에서 만들지 않는다. Step 3에서 RunPod 설치 성공 후 `pip freeze` 결과로 확정한다.
- `.gitignore`에 Dataset, Artifact, Runtime Temp, Local Settings, Cache, Secret 제외 규칙 반영
- `.gitattributes`에 Text LF 규칙 반영
- Unit Test 실행 가능

### Step 2 — Synthetic Dataset Generator

완료 조건:

- Configurable Synthetic Record 생성
- 이미지와 Ground Truth 동시 생성
- Manifest 및 Seed 기록
- 개인정보 패턴 검사
- 동일 Seed 재현 테스트 통과

초기 Smoke Dataset 기본값은 20건으로 한다. 실제 비교 규모는 Config로 조절한다.

### Step 3 — 8B Model Loading and Single Inference

완료 조건:

- `Qwen/Qwen3-VL-8B-Instruct` Processor/Model 정상 로드
- CUDA 및 BF16 확인
- 중앙 Prompt와 Schema를 사용해 단일 합성 이미지 Raw Response 획득
- Chat Template 적용 후 실제 렌더링된 전체 Prompt Text를 확인하고, Template이 기본 System Prompt를 삽입하는지 여부와 그 내용을 README와 Run Metadata(`chat_template_hash`)에 기록
- 실제 Device Map 확인 및 CPU/Disk Offload 없음 확인
- Runtime과 Peak VRAM 측정 및 GPU 요구사항 확인
- RunPod 설치 성공 환경에서 `requirements-runpod.lock.txt` 확정 및 Commit

### Step 4 — JSON Parsing, Schema Validation and Extraction Service

완료 조건:

- JSON Parsing과 Schema Validation 결과 분리
- Parsed Prediction 생성
- Parsing/Schema Validation 실패 시 Raw Response와 Candidate 보존
- Parser Unit Test 통과
- `extraction.extract_document()` 구현, Extraction Response Contract 준수
- `status`별(`ok`, `parse_failed`, `schema_validation_failed`, `input_error`, `inference_error`) Response 생성 Unit Test 통과
- CLI `infer`가 서비스 함수를 호출해 Response JSON 출력

### Step 5 — Web UI (Upload → Extraction Output)

완료 조건:

- `python -m src.cli web` 로 Gradio 앱 기동
- 이미지 업로드 → Extraction Response 화면 출력
- Handler가 `extract_document()` 호출과 화면 배치만 수행하는지 확인
- Model/Processor 프로세스당 1회 로드 확인
- 업로드·결과 영구 미저장과 Gradio Temp 격리·정리 정책 확인
- Handler Unit Test (모델 없이) 통과
- `127.0.0.1`, `share=false`, Event 동시성 1 강제 확인
- Gradio import가 `web_app.py`에만 존재

### Step 6 — Batch Baseline and Artifacts

완료 조건:

- Manifest의 Test Split 순차 실행
- Model Instance 재사용
- Prediction / Raw Response / Metadata 저장
- 실행에 사용된 Manifest, Model/Input/Schema/Prompt/Evaluation/Dataset Config와 Lockfile Snapshot 저장
- 개별 실패를 `attempt_errors.jsonl`에 기록
- 동일 Snapshot Resume, 불일치 거부, `--retry-failed` Attempt 증가 동작 확인

### Step 7 — Automatic Evaluation

완료 조건:

- 명시된 분모와 실패 처리 규칙으로 필수 Metrics 계산
- Field Metrics CSV, `evaluation_errors.jsonl`, Summary Markdown 생성
- 임의 Pass/Fail 미출력

### Step 8 — Model Config Compatibility

완료 조건:

- 동일 코드에서 `configs/model-4b.yaml` 선택 가능
- 8B/4B가 동일 Schema, Prompt, Manifest, Metrics를 사용
- Web UI도 `--config` 교체만으로 동작
- 4B 실제 실행은 필요 시에만 수행

### Step 9 — Documentation

완료 조건:

- Local/RunPod 실행 절차
- Hugging Face 직접 다운로드와 Cache 위치
- CLI 및 Web UI 실행 예시, SSH Port Forwarding 절차
- Artifact 설명
- Known Limitations와 Open Questions
- Extraction Response Contract 설명
- Phase 2·3 확장 지점 정리 (`2.4` 기준)

---

## 19. Testing Requirements

기본 Unit Test는 Model Weight를 다운로드하거나 GPU를 요구하지 않아야 한다.

### Required Unit Tests

- Model/Input/Schema/Dataset/Evaluation/Web Config 정상/오류 및 교차 불일치 케이스
- Manifest Parsing, 중복 ID, 상대 `image_path` 해석, 절대 경로·Dataset Root 이탈 경로 거부
- Synthetic Generator Seed 재현성
- 개인정보 패턴 탐지
- 정상 JSON Parsing
- Markdown Fence가 포함된 JSON Parsing
- Parsing 실패
- JSON Parsing 성공과 Schema Validation 실패 구분
- 누락 Key, Schema 외 Field, Type 오류 탐지와 Candidate 무수정 확인
- Exact Match, Missing, Hallucination, Unexpected Field 계산 및 분모 0의 `null` 처리
- `null` 값 비교
- p95 Nearest-rank와 Pipeline 실패 문서 Metric 처리
- Run Artifact 경로와 Metadata 생성
- 모든 Config/Prompt/Lockfile Snapshot 생성, `snapshot_hashes` 완전성·Hash 검증 및 저장소 원본 변경 후 재평가 입력 독립성 확인
- Resume Snapshot·Environment Lockfile 불일치 거부, `resolved_revision` 고정 로드, Dataset Root 변경 시 Image Hash 재검증, 실패 재시도 Attempt와 최신 Attempt 선택
- Extraction Service: 고정 Raw Response 주입 시 Response 구조, `status`별 분기, `error` 데이터화, JSON 직렬화 가능 여부, 실제 이미지 형식·크기·Dimension·Decode Pixel 검증, `input_error_response()` 구조 일치
- Parser `warnings` Code: Code Fence 제거와 앞뒤 문장 제거 시 해당 Code 기록, 순수 JSON에서 빈 배열
- Evaluation: `schema_validation_failed` 문서의 Field Metric 산정과 `document_accuracy` 제외, `documents_per_minute` 분자에서 Resume 건너뛴 문서 제외
- Web UI Handler: 서비스 함수 대체 시 Response → 화면 값 배치, Parsing/Schema 실패 표시, 안전한 Launch/Temp 설정 전달

### GPU Smoke Test

GPU가 있고 명시적으로 실행한 경우에만 수행한다.

- 8B Model / Processor Load
- 단일 PNG inference
- CUDA Device 사용 확인
- BF16 확인
- 실제 Device Map에 CPU/Disk Offload 없음 확인
- Inference Time과 Peak VRAM 기록
- Web UI Handler를 실제 모델로 1회 호출

GPU Smoke Test는 기본 `pytest` 실행에서 제외할 수 있도록 Marker를 사용한다.

---

## 20. Definition of Done — Phase 1 v0.1

- [ ] Project Structure와 Config 검증 구현
- [ ] 완전 합성 문서 이미지와 Ground Truth 생성
- [ ] Manifest가 Ground Truth와 생성 Metadata의 단일 정본으로 사용됨
- [ ] 동일 Seed 재현 가능
- [ ] 개인정보 패턴 검사 결과 기록
- [ ] 합성 Dataset 생성 파일이 Git에서 제외됨
- [ ] Qwen3-VL 8B Model/Processor 로드
- [ ] CUDA BF16 단일 이미지 inference 성공
- [ ] 고정 Schema 기반 Prompt 적용
- [ ] Raw Response 보존
- [ ] JSON Parsing과 Schema Validation 성공/실패 구분
- [ ] `extraction.extract_document()`가 Extraction Response Contract를 준수
- [ ] CLI `infer`, Web UI, Batch Runner가 모두 같은 서비스 함수 사용
- [ ] Web UI에서 이미지 업로드 → 추출 결과 출력
- [ ] Gradio import가 `web_app.py`에만 존재
- [ ] Web UI 업로드·결과 영구 미저장, Temp 격리·정리, `127.0.0.1`/`share=false` 강제
- [ ] Manifest 기반 반복 inference
- [ ] 동일 Model Instance 재사용
- [ ] Snapshot 일치 검증 기반 Resume와 명시적 실패 재시도 가능
- [ ] JSON Parse Rate 계산
- [ ] Schema Validation Rate와 Unexpected Field Rate 계산
- [ ] Field Exact Match 계산
- [ ] Document Accuracy 계산
- [ ] Missing / Hallucination Rate 계산
- [ ] 평균/p95 Latency와 Peak VRAM 기록
- [ ] Run Metadata와 결과 Artifact 저장
- [ ] Run Directory의 `predictions.jsonl`, `manifest.jsonl`, `schema.yaml`, `evaluation.yaml` Snapshot만으로 저장소 원본과 독립적인 재평가 가능
- [ ] Config 교체만으로 4B 실행 가능한 구조 확인
- [ ] Unit Test가 Model 다운로드 없이 통과
- [ ] `2.4 Extensibility Principles` 준수 확인 (모델 획득 단일 진입점, 추출 단일 진입점, 평가 입력 독립성)
- [ ] REST API/RPA/DB/Training 코드가 포함되지 않음

완료 후 보고 내용은 구현 성공 여부와 측정 결과로 한정한다. 합성 데이터 결과만으로 실제 업무 문서 정확도 또는 운영 가능성을 보장하지 않는다.

---

## 21. Expected Commands

아래 여러 줄 예시는 RunPod Bash 기준이다. Windows PowerShell에서 Unit Test나 Dataset 생성 명령을 실행할 때는 한 줄로 실행하거나 PowerShell의 Backtick 줄 연속 문법을 사용한다. CPU Unit Test는 로컬 결과, GPU 실행은 RunPod 결과를 공식 근거로 한다.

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
  --config configs/model-8b.yaml \
  --schema configs/schema.yaml \
  --prompt prompts/extraction-v2.txt \
  --input-config configs/input.yaml \
  --image data/synthetic/images/SYN-000001.png
```

### Run Web UI

```bash
python -m src.cli web \
  --config configs/model-8b.yaml \
  --schema configs/schema.yaml \
  --prompt prompts/extraction-v2.txt \
  --input-config configs/input.yaml \
  --web-config configs/web.yaml
```

RunPod에서 실행 시 로컬 PC에서 SSH Port Forwarding으로 접근한다.

```bash
ssh -L 7860:127.0.0.1:7860 <runpod-ssh-target>
```

### Run Baseline

```bash
python -m src.cli baseline \
  --config configs/model-8b.yaml \
  --schema configs/schema.yaml \
  --prompt prompts/extraction-v2.txt \
  --input-config configs/input.yaml \
  --dataset-config configs/dataset.yaml \
  --evaluation-config configs/evaluation.yaml \
  --manifest data/synthetic/manifest.jsonl \
  --split test
```

### Resume Existing Baseline

```bash
python -m src.cli baseline \
  --run-id <RUN_ID> \
  --resume
```

최신 실패 항목만 다시 실행하려면 `--retry-failed`를 추가한다. Dataset 위치가 바뀐 경우에는 `--dataset-root <PATH>`를 추가하고 모든 Image Hash를 재검증한다. 이 경로 외에 기존 Run Snapshot과 다른 Config를 Resume CLI에 주입하는 옵션은 제공하지 않는다.

### Evaluate Existing Run

`evaluate`는 `artifacts/<RUN_ID>/`의 Manifest, Prediction, Schema, Evaluation Config Snapshot을 사용한다. 원본 경로와 Hash는 `run_metadata.json`에 기록하며, 저장소의 원본 Dataset·Schema·Evaluation Config가 이동하거나 변경되어도 Run Snapshot으로 재평가할 수 있어야 한다.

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

## 22. Phase 2·3 Decision Gates

### Phase 2 — LoRA SFT

Phase 2(SFT 기반 LoRA)는 다음 조건이 모두 확인된 경우에만 별도 Spec으로 작성한다.

- 실제 또는 승인된 학습 Dataset과 Ground Truth가 준비됨
- 8B Base Model Baseline 결과가 동일 Test Set에서 확보됨
- Prompt, Schema, 이미지 품질 문제를 먼저 점검함
- 반복되는 오류 유형이 데이터 학습으로 개선될 가능성이 있음
- GPU, 보안, 데이터 사용 범위가 승인됨
- 학습 수행 주체와 산출물 보관 위치가 별도로 지정됨
- 기본 학습 후보 환경은 RunPod L40S 48GB 1장이지만, Batch Size, Sequence/Image Token 수, Gradient Checkpointing, Optimizer 상태를 포함한 실제 VRAM 사전검증이 완료됨

### Phase 2에서 예상되는 확장 지점 (현재 구현하지 않음)

| 영역 | 예상 변경 | Phase 1에서 지켜야 할 것 |
|---|---|---|
| 학습 데이터 | `manifest.jsonl` train split → 학습 포맷 변환 (`src/training/`) | Manifest 레코드 형식 유지, 동일 Prompt 파일 사용 |
| Config | `configs/train-lora.yaml` 추가, `model` 섹션에 Adapter 키 추가 | 섹션 단위 Config 검증 |
| 모델 로드 | `model_loader`에서 Adapter 적용 | 모델 획득 단일 진입점 유지 |
| 추론·파싱 | 변경 없음 | 모델 출처를 모르는 구조 유지 |
| 평가 | 변경 없음, Base vs Adapter 비교표 추가 | 입력을 Artifact로만 한정 |
| Run Metadata | Adapter 식별 필드 추가 | 기존 필드 유지 |
| Web UI | 모델 선택 Dropdown 추가 | 서비스 함수 시그니처와 Config 기반 구조 유지 |

### Phase 3 — API & Frontend

Phase 3(FastAPI 백엔드와 분리된 Frontend)는 다음이 확인된 경우에만 별도 Spec으로 작성한다.

- Phase 1 Web UI로 추출 흐름과 Response 구조가 검증됨
- Frontend 기술, 사용자, 배포 위치가 지정됨
- 인증, 네트워크 노출 범위, 업로드 문서 보관 정책이 승인됨
- 동시 요청 규모와 GPU 자원 계획이 정해짐

#### Phase 3에서 예상되는 확장 지점 (현재 구현하지 않음)

| 영역 | 예상 변경 | Phase 1에서 지켜야 할 것 |
|---|---|---|
| Backend | `src/api/` FastAPI 추가. Endpoint는 `extract_document()` 호출만 | 추출 로직이 `extraction.py`에만 존재 |
| Response | Extraction Response를 HTTP 응답 본문으로 사용, 필드 추가 가능 | Contract 필드 삭제·의미 변경 금지, JSON 직렬화 가능 |
| 오류 처리 | `status`/`error`를 HTTP 상태 코드로 매핑 | 오류를 예외가 아닌 데이터로 반환 |
| 입력 검증 | Upload Endpoint는 bytes 변환 후 `extract_document()` 호출 | 공용 검증은 `extract_document()` 내부에서 항상 수행 |
| Frontend | 별도 디렉터리 또는 저장소. Response 구조 기준으로 화면 구성 | Response에 모델 식별 정보와 Runtime 포함 |
| Web UI | `web_app.py`와 CLI `web` 제거 | Gradio 의존이 `web_app.py`에만 존재 |
| 모델 상주 | API 프로세스 시작 시 1회 로드 | 모델 획득 단일 진입점 유지 |

RPA·Backend 연계는 Phase 2·3 여부와 관계없이 별도 상세 검토 대상으로 유지한다.
