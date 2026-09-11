# Project Instructions

## Project Objective

이 프로젝트는 Qwen3-VL 8B를 이용한 문서 정보 추출 PoC다.

프로젝트 단계:

- **Phase 1 (현재)**: 튜닝 없이 `Qwen3-VL-8B-Instruct` Base Model로 문서 업로드 → 구조화 JSON 출력. Web UI 포함.
- **Phase 2 (조건부 후속)**: SFT 기반 LoRA. 별도 Spec과 지시가 있을 때만 진행.
- **Phase 3 (조건부 후속)**: FastAPI 백엔드와 분리된 Frontend. Phase 1 Web UI를 대체. 별도 Spec과 지시가 있을 때만 진행.

Phase 1 목표는 다음 범위에 한정한다.

- 완전 합성 문서 데이터 생성
- Qwen3-VL 8B Baseline inference
- 동일 코드에서 Config 교체만으로 4B 실행 가능
- 요청 시 지정하는 Field Specification 기반 JSON 추출
- 단일 추출 서비스 함수와 고정 Extraction Response Contract
- 문서 이미지 업로드 → 추출 결과 출력 Web UI
- Ground Truth 자동 비교
- Evaluation 결과와 Run Metadata 저장

서비스 구축이나 실제 업무 적용은 현재 목표가 아니다. Phase 2·3 확장이 기존 구조를 뒤집지 않도록 `SPEC.md` `2.4 Extensibility Principles`를 따른다.

용어: **Phase**는 프로젝트 단계, **Step**은 Phase 1 내부의 구현 순서다.

## Source of Truth

- 구현 작업을 시작하기 전에 `SPEC.md`의 관련 항목을 읽는다.
- 상세 기능, 구조, 출력 형식과 완료 조건은 `SPEC.md`를 따른다.
- `SPEC.md`와 기존 코드가 충돌하면 임의로 결정하지 말고 차이를 보고한다.
- 요청받지 않은 경우 `SPEC.md`와 본 `CLAUDE.md`를 수정하지 않는다.
- 명세에 없는 기능이 필요해 보여도 먼저 구현하지 않는다.

## Current Scope Boundaries

현재 구현한다.

- Synthetic Dataset Generator
- Privacy Pattern Scan
- Qwen3-VL Model Loader
- Single Image Inference
- PDF 입력. 페이지별 추출 후 문서 단위 병합
- Extraction Service (`extraction.py`): 이미지 1장 → Extraction Response. CLI, Web UI, Batch가 공통 사용
- Web UI (Gradio): 추출할 필드 목록과 추가 지시 입력 + 문서 업로드 → Extraction Response 화면 출력
- Manifest 기반 Batch Baseline
- JSON Parser
- Automatic Evaluation
- Run Artifact와 Metadata 저장
- Unit Test와 명시적 GPU Smoke Test

현재 구현하지 않는다.

- REST API, FastAPI, 분리된 Frontend (Phase 3)
- RPA·Backend 연계
- 튜닝 UI, Prompt Template 편집 UI, 결과 수정 UI
- Web UI 인증·권한, 사용자 관리, 결과 이력 저장
- Database
- Queue 또는 Worker
- LoRA, QLoRA, SFT 또는 Training (Phase 2)
- Adapter 로드 및 Base/Adapter 모델 선택 UI (Phase 2)
- vLLM/SGLang Serving
- Production Deployment
- Kubernetes와 CI/CD

범위 밖 기능은 코드, Stub, Placeholder, 빈 디렉터리 형태로도 미리 만들지 않는다. Phase 2·3 대비는 코드가 아니라 아래 `Extensibility Rules`로 한다.

## Model Policy

- 기본 모델: `Qwen/Qwen3-VL-8B-Instruct`
- 선택적 비교 모델: `Qwen/Qwen3-VL-4B-Instruct` (Config 교체로 실행 가능하면 충분, 필수 실행 아님)
- 8B Base Model로 전체 Pipeline을 완성한다. Phase 1에서는 튜닝하지 않는다.
- 4B 비교가 필요하면 동일 Prompt, Schema, Dataset, Generation Config로 실행한다.
- Phase 1 GPU 기준 환경은 RunPod의 NVIDIA L40S 48GB 1장이다. L40S 물량을 확보하지 못하면 BF16을 지원하는 동급 48GB 단일 카드(A40, L40, RTX 6000 Ada, A6000)로 대체할 수 있다. BF16 미지원 카드(T4, V100)와 48GB 미만 카드는 대체 대상이 아니다.
- 대체 카드는 VRAM이 같으므로 Peak VRAM 측정값은 비교 가능하지만 처리 시간과 Throughput은 비교하지 않는다. 실행 장비는 Run Metadata의 GPU 이름으로 구분한다.
- 48GB에서도 이미지 Pixel 상한과 실제 Peak VRAM을 측정하고, 실행 성공이나 처리량을 사전에 보장하지 않는다.
- Model ID와 설정은 YAML에서 관리한다.
- Model ID를 여러 소스 파일에 하드코딩하지 않는다.
- Qwen3-VL 공식 최소 요구사항은 `transformers>=4.57`이며 Phase 1 초기 Pin은 2026-09-02 기준 `transformers==5.16.1`, `gradio==6.26.0`이다. 실제 RunPod 호환 버전은 Smoke Test 후 Lockfile로 고정한다.
- `allow_cpu_offload=false`인 Baseline에서 실제 Device Map에 CPU/Disk가 포함되면 성공으로 처리하지 않는다.
- GPU OOM 발생 시 자동으로 양자화 설정을 변경하지 않는다.
- Quantization 또는 모델 변경이 필요하면 원인과 선택지를 먼저 보고한다.

## Execution Environment

- 로컬 PC: 코드, Config, Prompt, Schema, 합성 데이터 생성기를 개발한다. CPU Unit Test(`pytest -q`)는 로컬 `requirements-local.lock.txt` 환경 결과를 GPU가 필요 없는 Step의 공식 완료 근거로 사용한다.
- RunPod 48GB GPU(L40S 또는 동급): Model 다운로드, 8B BF16 GPU Smoke Test, 단일/Batch Inference, Peak VRAM 측정, Web UI 실제 모델 검증을 수행한다. GPU Step 착수 전 CPU Unit Test를 한 번 재실행해 로컬 결과와 차이를 확인한다. 두 환경의 결과가 다르면 어느 한쪽을 우선하지 않고 원인을 해소한 뒤 다시 확인하며, 그 전에는 관련 Step을 완료로 처리하지 않는다.
- RunPod 작업은 기록된 Git Commit/Dirty 상태와 `requirements-runpod.lock.txt`를 기준으로 환경을 구성하고 Driver, CUDA, Python, Dependency 버전을 Run Metadata에 기록한다. Windows Local Lockfile과 RunPod CUDA Lockfile을 섞지 않는다. RunPod Lockfile은 Step 3에서 설치 성공 후 확정한다.
- Phase 1에서는 학습하지 않는다. RunPod 학습은 Phase 2 LoRA SFT가 별도 승인된 이후에만 수행한다.

## Extensibility Rules

Phase 2(LoRA SFT)가 승인되면 학습 데이터 변환, Training Loop, Adapter 로드, Base/Adapter 비교, Web UI 모델 선택이 추가될 예정이다. Phase 3(API & Frontend)가 승인되면 FastAPI 백엔드와 분리된 Frontend가 추가되고 Gradio Web UI는 제거된다. Phase 1 코드는 다음을 지킨다. 상세는 `SPEC.md` `2.4`를 따른다.

Phase 3 대비:

- 추출 순서(입력 Byte 검증 → Prompt → Inference → Parsing → Response)는 `extraction.py`의 `extract_document()`에만 존재한다. CLI, Web UI, Batch Runner는 호출만 한다.
- `extract_document()` 반환값은 `SPEC.md` `10.`의 Extraction Response Contract를 따르고 JSON 직렬화가 가능해야 한다. 필드 삭제·의미 변경 금지, 추가만 허용.
- 서비스 함수 입력은 `image_bytes: bytes`, `filename: str`, Model Bundle, Schema, Prompt 같은 일반 Python 값으로 통일한다. Gradio/FastAPI/argparse 객체나 임시 파일 경로를 받지 않는다.
- 입력 오류, 추론 실패, JSON Parsing 실패, Schema Validation 실패는 예외가 아니라 Response의 `status`와 `error`로 반환한다.
- `parsing_success`는 JSON 문법 성공, `schema_validation_success`는 Key/Type 검증 성공만 의미한다. 둘을 합치지 않는다.
- Schema Validation 실패 시 수정하지 않은 `candidate_fields`와 Validation 상세를 유지하고 `prediction`은 `null`로 둔다.
- 확장자·Byte 크기·실제 이미지 형식·Dimension·Decode Pixel 검증은 `configs/input.yaml`과 `extraction.py`의 공용 함수로 구현하고 `extract_document()`가 내부에서 항상 호출한다. CLI, Web UI, Batch Runner는 이 함수를 별도로 호출하거나 재구현하지 않는다.
- 무엇을 추출할지는 `FieldSpec` 하나로 표현한다. 저장된 파일에서 오든 요청 입력에서 오든 이후 경로는 동일하다. 요청 입력으로 만든 명세도 저장된 것과 같은 Key/Type 검증을 받는다.
- Prompt는 Field Specification에서 렌더링한다. 필드 목록을 Prompt 파일에 직접 적지 않는다.
- 서비스 함수 호출 전 입력 실패(파일 없음, 업로드 없음, Hash 불일치)는 호출부가 Response를 조립하지 않고 `extraction.input_error_response()`를 사용한다.
- Field 단위 Metric은 `candidate_fields` 기준, `document_accuracy`는 `schema_validation_success=true`를 전제로 계산한다. 상세는 `SPEC.md` `12.`를 따른다.
- `web_app.py`는 입력 변환과 화면 배치만 하는 얇은 Adapter다. Gradio import는 이 파일에만 존재한다.

Phase 2 대비:

- 모든 Model/Processor 로드는 `model_loader`의 단일 함수를 통해서만 한다. 다른 모듈은 Transformers 클래스를 직접 호출하지 않는다.
- `inference`, `output_parser`, `evaluation`은 모델이 Base인지 Adapter 적용인지 구분하지 않는다. 모델 식별 정보는 Run Metadata와 Response `model` 필드에만 기록한다.
- Prompt는 모든 추론 CLI에 명시적 경로로 전달하고 파일 Stem Version과 SHA-256을 기록한다. Schema는 필수 Version을 가진 파일로 관리한다.
- `manifest.jsonl` 레코드는 기존 필드 삭제나 의미 변경을 금지하고 필드 추가만 허용한다.
- Run Metadata에 `model_id`, `resolved_revision`, `prompt_version`, `schema_version`, 실제 유효 `generation_config`, Device Map, Offload 여부를 빠짐없이 기록한다. Resume은 가변 Model Revision을 다시 resolve하지 않고 기록된 `resolved_revision`을 사용한다.
- `evaluate`는 Run Directory의 Prediction, Manifest, Schema, Evaluation Config Snapshot만 읽고 저장소의 현재 Config나 모델을 읽지 않는다.
- Config는 YAML 섹션 단위로 검증하고 확장한다.
- Phase 2 코드는 `src/training/`, Phase 3 코드는 `src/api/`와 별도 Frontend 디렉터리로 격리할 예정이며 지금은 만들지 않는다.

## Data and Privacy Rules

- Dataset, Manifest, Batch Run, Artifact, Git에는 실제 고객·임직원·거래처 문서를 넣지 않는다. 완전 합성 데이터만 사용한다.
- Web UI 단건 업로드만 실제 업무 문서를 허용한다. 이것이 유일한 예외다.
- 실제 개인정보나 가명정보를 Sample로 복사하지 않는다.
- 실제 이름, 전화번호, 이메일, 주소, 계좌번호, 주민등록번호를 만들지 않는다.
- Synthetic Record와 Ground Truth는 동일한 Generator에서 생성한다.
- `manifest.jsonl`을 Ground Truth와 생성 Metadata의 단일 정본으로 사용한다.
- 별도 `ground_truth.jsonl`은 생성하지 않는다.
- Seed, Dataset/Template/Generator/Privacy Scan Version, Image SHA-256을 기록한다.
- 개인정보 패턴 검사에 실패한 데이터는 Dataset에서 제외한다.
- `data/synthetic/`와 `artifacts/`는 Git에 commit하지 않는다.
- Secret, Token, SSH Key, 환경변수 전체 값을 로그에 남기지 않는다.
- RunPod에 Dataset으로 전송하는 것은 개인정보 검사를 통과한 합성 데이터뿐이다. Web UI 업로드는 별개 경로다.
- 업로드 문서를 합성 Dataset이나 Ground Truth로 복사하지 않는다.
- 업로드는 모델이 도는 기계로 전송된다. 로컬 GPU가 없으면 그 기계는 RunPod이므로 외부 반출이 허용된 문서만 올린다.
- Web UI 업로드와 결과를 `data/`, `artifacts/` 또는 결과 이력에 영구 저장하지 않는다. Gradio Temp/Cache는 전용 `.runtime/` 경로에 격리하고 정리 정책을 적용한다.
- Web 로그에 Image Binary, 추출 결과, 원본 파일명을 남기지 않는다. `request_id`, 확장자, Byte 크기, 처리시간, 성공 여부만 허용한다.
- Web UI Config는 `127.0.0.1`, `share=false`, Event 동시성 1만 허용하고 SSH Port Forwarding으로 접근한다. Public Port로 노출하지 않는다.

## Architecture Rules

책임을 다음과 같이 분리한다.

- `cli.py`: CLI 명령과 책임 모듈 조합
- `config.py`: Config 로드와 검증, Field Specification 파싱
- `model_loader.py`: Model과 Processor 로드
- `inference.py`: Model inference와 Runtime 측정
- `output_parser.py`: JSON 추출과 Field Specification 검증을 분리해 Candidate/Validation 결과 반환
- `extraction.py`: 입력 검증, Prompt → Inference → Parsing 조립, Extraction Response 반환. 유일한 추출 진입점
- `baseline_runner.py`: Manifest 반복 실행과 Resume
- `evaluation.py`: Ground Truth 비교와 Metrics 계산
- `run_artifacts.py`: 결과, Config/Prompt/Manifest/Lockfile Snapshot과 Metadata 저장, Resume Hash 검증
- `privacy_scan.py`: 합성 데이터 개인정보 패턴 검사
- `web_app.py`: Gradio 화면 구성과 `extract_document()` 호출. 얇은 Adapter
- `generate_synthetic_dataset.py`: 합성 Dataset 생성 Entry Point

모듈 간 책임을 섞지 않는다.

## Coding Rules

- Python 3.11 이상을 기준으로 한다.
- 주요 함수에 Type Hint를 사용한다.
- 단순하고 명시적인 코드를 우선한다.
- 불필요한 Class, Layer, Factory 또는 Design Pattern을 만들지 않는다.
- Config로 관리할 값을 소스에 하드코딩하지 않는다.
- Model/Input/Schema/Dataset/Evaluation/Web Config 간 교차 일관성을 실행 전에 검증한다.
- Model과 Processor는 프로세스당 한 번만 로드한다.
- Raw Model Response를 수정하거나 정상 JSON으로 위장하지 않는다.
- 개별 문서 실패가 전체 Batch를 불필요하게 중단시키지 않도록 한다.
- Resume은 Environment Lockfile을 포함한 기존 Run Snapshot Hash가 모두 일치할 때만 허용하고, 기록된 `resolved_revision`을 사용한다. Dataset 위치 변경은 경로만 Override한 뒤 모든 Image Hash가 일치할 때만 허용하며 실패 재시도는 Attempt를 증가시켜 기존 기록을 보존한다.
- 새로운 Dependency를 추가하기 전에 필요성을 설명한다.
- 사용자 기존 변경사항을 임의로 되돌리거나 덮어쓰지 않는다.

## Implementation Workflow

작업할 때 다음 순서를 따른다.

1. `SPEC.md`의 현재 Step과 관련 파일을 읽는다.
2. 기존 코드와 테스트 상태를 확인한다.
3. 변경할 파일과 완료 조건을 짧게 정리한다.
4. 한 Step 범위만 구현한다.
5. 관련 Unit Test를 실행한다.
6. 실패 원인이 기존 코드인지 신규 변경인지 구분한다.
7. 변경 파일, 테스트 결과, 남은 확인사항을 보고한다.

한 번에 전체 프로젝트를 구현하거나 다음 Step을 임의로 진행하지 않는다. Phase 2·3 항목은 별도 지시 없이 시작하지 않는다.

## Verification Commands

기본 검증 (로컬, CPU):

```bash
pytest -q
```

GPU Smoke Test는 RunPod 48GB GPU(L40S 또는 동급) 환경에서 명시적으로 요청된 경우에만 실행한다.

```bash
pytest -q -m gpu
```

CPU Unit Test는 로컬 결과를 GPU가 필요 없는 Step의 공식 완료 근거로 사용한다. GPU가 필요한 Step은 RunPod 실행 결과만 완료 근거로 사용한다. 로컬에서 Model Weight 다운로드나 GPU Test를 시도하지 않는다. RunPod에서도 Model Weight 다운로드, 대규모 Batch 실행 또는 장시간 GPU 작업을 자동으로 시작하지 않는다. 학습 명령은 Phase 2 승인 전에는 만들거나 실행하지 않는다.

## Completion Report

작업 완료 시 다음을 보고한다.

- 구현한 Step
- 변경한 파일
- 실행한 테스트와 결과
- 실행하지 못한 테스트와 이유
- GPU, Dataset 또는 외부 승인이 필요한 항목
- 다음 Step으로 넘어가기 전 확인이 필요한 사항
- `Extensibility Rules` 위반 가능성이 있는 변경

합성 데이터 결과만으로 실제 업무 정확도나 운영 가능성을 보장하지 않는다.
