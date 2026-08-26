# Project Instructions

## Project Objective

이 프로젝트는 Qwen3-VL을 이용한 문서 정보 추출 Baseline PoC다.

현재 목표는 다음 범위에 한정한다.

- 완전 합성 문서 데이터 생성
- Qwen3-VL 4B Baseline inference
- 동일 코드에서 8B 모델 교체 가능
- 고정 Schema 기반 JSON 추출
- Ground Truth 자동 비교
- Evaluation 결과와 Run Metadata 저장

서비스 구축이나 실제 업무 적용은 현재 목표가 아니다.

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
- Manifest 기반 Batch Baseline
- JSON Parser
- Automatic Evaluation
- Run Artifact와 Metadata 저장
- Unit Test와 명시적 GPU Smoke Test

현재 구현하지 않는다.

- FastAPI 또는 REST API
- RPA·Backend 연계
- Frontend 또는 튜닝 UI
- Database
- Queue 또는 Worker
- PDF 다중 페이지 처리
- LoRA, QLoRA, SFT 또는 Training
- vLLM/SGLang Serving
- Production Deployment
- Kubernetes와 CI/CD

범위 밖 기능은 코드, Stub, Placeholder, 빈 디렉터리 형태로도 미리 만들지 않는다.

## Model Policy

- 기본 모델: `Qwen/Qwen3-VL-4B-Instruct`
- 비교 모델: `Qwen/Qwen3-VL-8B-Instruct`
- 4B Pipeline을 먼저 완성한다.
- 8B는 동일 Prompt, Schema, Dataset, Generation Config로 비교한다.
- Model ID와 설정은 YAML에서 관리한다.
- Model ID를 여러 소스 파일에 하드코딩하지 않는다.
- GPU OOM 발생 시 자동으로 양자화 설정을 변경하지 않는다.
- Quantization 또는 모델 변경이 필요하면 원인과 선택지를 먼저 보고한다.

## Data and Privacy Rules

- 실제 고객·임직원·거래처 문서를 사용하지 않는다.
- 현재 PoC에는 완전 합성 데이터만 사용한다.
- 실제 개인정보나 가명정보를 Sample로 복사하지 않는다.
- 실제 이름, 전화번호, 이메일, 주소, 계좌번호, 주민등록번호를 만들지 않는다.
- Synthetic Record와 Ground Truth는 동일한 Generator에서 생성한다.
- `manifest.jsonl`을 Ground Truth와 생성 Metadata의 단일 정본으로 사용한다.
- 별도 `ground_truth.jsonl`은 생성하지 않는다.
- Seed, Template ID, Generator Version을 기록한다.
- 개인정보 패턴 검사에 실패한 데이터는 Dataset에서 제외한다.
- `data/synthetic/`와 `artifacts/`는 Git에 commit하지 않는다.
- Secret, Token, SSH Key, 환경변수 전체 값을 로그에 남기지 않는다.
- RunPod에는 개인정보 검사를 통과한 합성 데이터만 전송한다.

## Architecture Rules

책임을 다음과 같이 분리한다.

- `cli.py`: CLI 명령과 책임 모듈 조합
- `config.py`: Config 로드와 검증
- `model_loader.py`: Model과 Processor 로드
- `inference.py`: Model inference와 Runtime 측정
- `output_parser.py`: JSON 추출과 Schema 검증
- `baseline_runner.py`: Manifest 반복 실행과 Resume
- `evaluation.py`: Ground Truth 비교와 Metrics 계산
- `run_artifacts.py`: 결과, Manifest Snapshot과 Metadata 저장
- `privacy_scan.py`: 합성 데이터 개인정보 패턴 검사
- `generate_synthetic_dataset.py`: 합성 Dataset 생성 Entry Point

모듈 간 책임을 섞지 않는다.

## Coding Rules

- Python 3.11 이상을 기준으로 한다.
- 주요 함수에 Type Hint를 사용한다.
- 단순하고 명시적인 코드를 우선한다.
- 불필요한 Class, Layer, Factory 또는 Design Pattern을 만들지 않는다.
- Config로 관리할 값을 소스에 하드코딩하지 않는다.
- Model과 Processor는 프로세스당 한 번만 로드한다.
- Raw Model Response를 수정하거나 정상 JSON으로 위장하지 않는다.
- 개별 문서 실패가 전체 Batch를 불필요하게 중단시키지 않도록 한다.
- 새로운 Dependency를 추가하기 전에 필요성을 설명한다.
- 사용자 기존 변경사항을 임의로 되돌리거나 덮어쓰지 않는다.

## Implementation Workflow

작업할 때 다음 순서를 따른다.

1. `SPEC.md`의 현재 Phase와 관련 파일을 읽는다.
2. 기존 코드와 테스트 상태를 확인한다.
3. 변경할 파일과 완료 조건을 짧게 정리한다.
4. 한 Phase 범위만 구현한다.
5. 관련 Unit Test를 실행한다.
6. 실패 원인이 기존 코드인지 신규 변경인지 구분한다.
7. 변경 파일, 테스트 결과, 남은 확인사항을 보고한다.

한 번에 전체 프로젝트를 구현하거나 다음 Phase를 임의로 진행하지 않는다.

## Verification Commands

기본 검증:

```bash
pytest -q
```

GPU Smoke Test는 GPU 환경에서 명시적으로 요청된 경우에만 실행한다.

```bash
pytest -q -m gpu
```

Model Weight 다운로드, 대규모 Batch 실행 또는 장시간 GPU 작업을 자동으로 시작하지 않는다.

## Completion Report

작업 완료 시 다음을 보고한다.

- 구현한 Phase
- 변경한 파일
- 실행한 테스트와 결과
- 실행하지 못한 테스트와 이유
- GPU, Dataset 또는 외부 승인이 필요한 항목
- 다음 Phase로 넘어가기 전 확인이 필요한 사항

합성 데이터 결과만으로 실제 업무 정확도나 운영 가능성을 보장하지 않는다.
