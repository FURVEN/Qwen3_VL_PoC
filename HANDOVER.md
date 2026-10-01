# 인수인계 — Qwen3-VL 문서 추출 PoC

작성일 2026-09-29. 이 프로젝트를 이어받는 사람이 **가장 먼저 읽는 문서**다. 무엇을 어떤
순서로 읽고, 지금 어디까지 왔고, 다음에 무엇을 하며, 무엇이 아직 결정되지 않았는지를
정리했다. 세부 내용은 각 문서로 연결만 한다.

---

## 1. 한 줄 요약

`Qwen3-VL-8B-Instruct`를 튜닝 없이 써서 문서 이미지·PDF에서 지정한 필드를 JSON으로
뽑고, 합성 Ground Truth와 자동 비교하는 PoC다. **Phase 1 코드는 다 짜여 있고 CPU
테스트는 통과한다. GPU에서 해야 하는 검증(Step 3 이후)은 기록된 결과가 하나도 없다.**
다음 사람의 첫 과제는 RunPod에서 Step 3을 근거와 함께 닫는 것이다.

## 2. 읽는 순서

| 순서 | 문서 | 무엇을 얻나 | 시간 |
|---|---|---|---|
| 1 | 이 문서 | 현재 상태와 할 일 | 15분 |
| 2 | `README.md` | 구조, 명령, Response 계약, Metric 정의, 한계, Open questions | 40분 |
| 3 | `SETUP_GUIDE.md` | 로컬 → RunPod → Web UI까지의 절차와 게이트, 겪었던 문제 | 30분 |
| 4 | `CLAUDE.md` | 작업 규칙. 범위, 개인정보, 확장성 규칙. **반드시 지킬 것** | 20분 |
| 5 | `SPEC.md` | 정본 명세. 처음엔 2.4, 9, 10, 12, 13, 18, 20장만 | 1~2시간 |
| 6 | `SPEC-PHASE2.md` | LoRA SFT 사전 명세. 착수 조건이 충족되기 전엔 참고만 | 나중에 |

해석이 충돌하면 `SPEC.md` → `CLAUDE.md` → 코드·테스트 → 기타 문서 순으로 따른다
(`SPEC.md` 0장). 충돌을 발견하면 임의로 고치지 말고 기록한다.

## 3. 구조 한눈에

```text
          CLI infer ─┐
       Web UI (Gradio)├─► extraction.extract_document(image_bytes, filename, bundle, field_spec, prompt, input_config)
 Batch baseline_runner┘        │
                               ├─ 입력 검증 (configs/input.yaml: 확장자·크기·형식·해상도·디코드 픽셀, PDF 페이지 수)
                               ├─ Prompt 렌더링 (FieldSpec → prompts/extraction-vN.txt)
                               ├─ inference.py  (model_loader가 한 번 올린 모델로 생성·시간·VRAM 측정)
                               ├─ output_parser (JSON 추출 → candidate_fields / Schema 검증 분리)
                               └─ Extraction Response (status, candidate_fields, validation, prediction, runtime, error …)

 baseline_runner ─► artifacts/<run_id>/ (Snapshot, predictions.jsonl, run_metadata.json …)
 evaluate        ─► 같은 Run Directory만 읽어 metrics.json, field_metrics.csv, summary.md
```

꼭 기억할 설계 원칙 다섯 가지. 이유는 `SPEC.md` 2.4에 있다.

1. **추출 진입점은 `extract_document()` 하나.** CLI·UI·Batch는 호출만 한다. Phase 3
   FastAPI도 이 함수를 그대로 부른다.
2. **실패는 예외가 아니라 데이터.** `status`와 `error`로 돌려준다. 문서 하나가 실패해도
   배치는 계속된다.
3. **`parsing_success`와 `schema_validation_success`는 별개.** Schema 실패여도
   `candidate_fields`는 손대지 않고 남기며, Field Metric은 이것으로 계산한다.
4. **모델 로드는 `model_loader` 한 곳.** 다른 모듈은 Transformers를 직접 부르지 않는다.
   Phase 2 Adapter가 여기로 들어온다.
5. **평가는 Run Directory만 읽는다.** 저장소 Config가 바뀌어도 같은 Run은 같은 점수가
   나온다.

## 4. 진행 상황 (2026-09-29)

### Phase

| Phase | 상태 |
|---|---|
| Phase 1 — Base 모델 Baseline + Web UI | 코드 완료. GPU 검증 미완 |
| Phase 2 — LoRA SFT | 사전 명세(`SPEC-PHASE2.md`)만 있음. 착수 조건 미충족, **코드 작성 금지** |
| Phase 3 — FastAPI + Frontend | 명세 없음. 착수 금지 |

### Phase 1 Step별

"근거"는 저장소 안에서 확인할 수 있는 것만 적었다.

| Step | 내용 | 코드 | 근거 | 상태 |
|---|---|---|---|---|
| 1 | Skeleton, Config, Loader | 완료 | CPU 테스트 | **완료** |
| 2 | 합성 Dataset, Privacy Scan | 완료 | CPU 테스트 | **완료** |
| 3 | 8B 로드, 단일 추론 | 완료 | 없음 | **미완 — 다음 과제** |
| 4 | Parsing, Schema 검증, 추출 서비스 | 완료 | CPU 테스트 | **완료** (CPU 범위) |
| 5 | Web UI | 완료 | CPU 테스트 | 실모델 검증 기록 없음 |
| 6 | Batch, Artifact, Resume | 완료 | CPU 테스트 + 대체 추론기로 100건 dry run | 실모델 실행 없음 |
| 7 | 자동 평가 | 완료 | CPU 테스트 | 실모델 결과 없음 |
| 8 | 4B Config 호환 | 완료 | CPU 테스트 | 실행은 선택 사항 |
| 9 | 문서 | 완료 | — | 이번에 정리 |

CPU 테스트: 로컬 Windows 11, CPython 3.14.7, `requirements-local.lock.txt` 환경에서
`407 passed, 11 deselected` (2026-09-29). deselected 11개는 GPU 전용이다.

### GPU 작업에 대해 확인된 것과 확인되지 않은 것

- **확인됨 (커밋 기록):** RunPod에 L40S가 없어 동급 48GB 카드를 허용했다(`a29b101`).
  실제 2페이지 인보이스를 Web UI로 돌려 표 행이 한 줄로 뭉개지는 한계를 발견했고,
  `[rows]` 기능으로 고쳤다(`cbf5195`). `SETUP_GUIDE.md`는 그때 겪은 시행착오를
  반영한 절차다.
- **저장소에 없음:** `requirements-runpod.lock.txt`, GPU smoke test 출력, Peak VRAM,
  모델 로드 시간, Device Map, chat template이 system prompt를 넣는지 여부, Batch Run
  결과. 그래서 Step 3은 공식적으로 열려 있다.
- **문서 간 불일치:** `SPEC-PHASE2.md`(2026-09-15)는 "실제 모델 가중치로는 미실행"이라고
  적었는데, 위 커밋 기록과 맞지 않는다. 어느 쪽이든 Step 3의 근거가 없다는 결론은
  같다. 당시 사용한 Pod, GPU 종류, 설치된 버전이 남아 있는지는 **전임자에게 확인한다.**
  Pod이 살아 있으면 설치된 환경에서 lockfile을 바로 뽑을 수 있다.

## 5. 이번 정리에서 바뀐 것 (2026-09-29)

| 파일 | 변경 |
|---|---|
| `src/cli.py` | **버그 수정.** `baseline`이 `--config` 등을 필수로 받아, 문서에 적힌 `baseline --run-id RUN_ID --resume`이 argparse에서 exit 2로 실패하던 문제. 신규 Run에 필요한 인자는 원래 `run_baseline`이 검사한다. `--instruction`은 실제로 쓰는 `infer`에만 남겼다. `baseline`·`web`에서는 파싱만 되고 버려지고 있었다 |
| `src/baseline_runner.py` | Resume에 `--config`·`--split` 등을 넘기면 무시하지 않고 거부한다(`SPEC.md` 13 "Resume은 CLI에 별도 Config나 Split 인자를 받지 않는다") |
| `tests/test_cli.py`, `tests/test_baseline_runner.py` | 위 두 가지의 회귀 테스트 4개 |
| `README.md` | 상태 문구 정정, 프롬프트 선택표, SPEC-코드 불일치를 Open questions로 정리, 한계 추가 |
| `SETUP_GUIDE.md` | 테스트 기대값 403 → 407, v3 프롬프트 주의, 문제 해결 두 줄 |
| `data/README.md` | 오래된 문구 정리 |
| `HANDOVER.md` | 이 문서 |

## 6. 다음 할 일 (순서대로)

### 6.1 로컬 환경 (첫날)

`SETUP_GUIDE.md` 1단계. `407 passed, 11 deselected`가 나오면 된다. 합성 데이터
20건을 만들어 manifest와 이미지를 직접 열어 본다.

```bash
python scripts/generate_synthetic_dataset.py --config configs/dataset.yaml --count 20 --seed 20260826
```

### 6.2 결정 필요 사항 확인

7장의 표를 리드 또는 전임자와 먼저 정리한다. 특히 **7.1(v3 프롬프트)**은 Web UI 검증
방식에 영향을 준다.

### 6.3 Step 3을 근거와 함께 닫기 (RunPod)

`SETUP_GUIDE.md` 2~11단계를 따른다. Step 3 완료 조건(`SPEC.md` 18)에 맞춰 **다음을 남긴다.**

- [ ] `requirements-runpod.lock.txt`를 만들어 커밋 (`SETUP_GUIDE.md` 8단계)
- [ ] `nvidia-smi` 결과, GPU 이름, Driver, CUDA, Python, torch, transformers 버전
- [ ] Pod에서 CPU 테스트 재실행 결과가 로컬과 같은지 (`SETUP_GUIDE.md` 9단계). 다르면 원인을
      찾기 전에는 진행하지 않는다
- [ ] `pytest -q -m gpu -s`의 전체 출력. 특히 아래 값
  - `[gpu] model load` / `resolved revision` / `device map entries`
  - `cpu_or_disk_offload`가 False였는지 (True면 실패로 처리)
  - `[gpu] peak VRAM allocated` / `reserved`
  - `[gpu] has system turn`과 렌더링된 chat template 전문 → 기본 system prompt 유무와
    내용을 `README.md` Known limitations 항목에 기록
  - `[gpu] raw response` — 모델이 JSON만 내는지
- [ ] 위 결과를 `README.md` Step 표와 이 문서 4장에 반영

**OOM이 나면 양자화로 바꾸지 말고** 로그와 선택지를 먼저 보고한다(`CLAUDE.md` Model Policy).
`pytest -q -m gpu`는 첫 실행에 가중치 17.5GB를 받는다. `HF_HOME`이 `/workspace/hf`인지
먼저 확인한다.

### 6.4 Web UI 실모델 검증 (Step 5 잔여)

`SETUP_GUIDE.md` 12~13단계. 행이 없는 필드 목록은 v2로 띄운다(7.1).
실제 문서는 **외부 반출이 허용된 것만** 올린다. 업로드는 RunPod으로 전송된다.

### 6.5 첫 Baseline (Step 6~7 실모델)

합성 데이터 100건(현재 split은 test 100%), v2 프롬프트, 8B로 돌리고 평가한다.

```bash
python scripts/generate_synthetic_dataset.py --config configs/dataset.yaml --count 100 --seed 20260826
```

```bash
python -m src.cli baseline --config configs/model-8b.yaml --schema configs/schema.yaml --prompt prompts/extraction-v2.txt --input-config configs/input.yaml --dataset-config configs/dataset.yaml --evaluation-config configs/evaluation.yaml --manifest data/synthetic/manifest.jsonl --split test
```

```bash
python -m src.cli evaluate --run-id RUN_ID
```

`artifacts/`는 Git에 올리지 않는다. 결과는 `summary.md`의 수치와 `run_id`, 커밋, GPU
이름을 문서로 옮겨 기록한다. 대규모 배치나 장시간 GPU 작업은 시작 전에 리드와 합의한다.

### 6.6 이후

- 4B 비교는 필요하다고 결정된 경우에만 (`--config configs/model-4b.yaml`만 바꿈).
- Baseline 결과로 오류 유형을 정리하면 Phase 2 착수 판단 자료가 된다(`SPEC.md` 22장).
  Phase 2 코드는 명시적 착수 지시 전엔 만들지 않는다.

## 7. 결정이 필요한 사항

코드는 그대로 두고 기록만 했다. `CLAUDE.md`가 SPEC-코드 충돌을 임의로 정하지 말라고 하기
때문이다. `README.md` Open questions에 같은 내용이 있다.

| # | 항목 | 현재 | SPEC | 제안 |
|---|---|---|---|---|
| 7.1 | **v3 프롬프트 + `[rows]` 없는 필드 목록** | v3가 "행 요청이 없으면 `\"rows\": []`를 반환하라"고 지시 → 검증기는 `rows`를 unexpected로 보고 `schema_validation_failed` | 9장: `rows`는 행 그룹을 요청한 경우에만 추가 | 새 템플릿(v4)에서 그 지시를 빼는 쪽이 계약을 안 바꾼다. 그 전까지 flat 목록은 v2 |
| 7.2 | Batch 오류 Ledger 파일명 | `errors.jsonl` | 13·18장: `attempt_errors.jsonl` | 실모델 Run이 쌓이기 전에 코드를 SPEC 이름으로 맞추는 게 싸다 |
| 7.3 | Resume Dataset 위치 옵션 | `--image-root` | 13·21장: `--dataset-root` | 동작은 SPEC과 같다. 이름만 정하면 된다 |
| 7.4 | SPEC 14장 구조에 없는 파일 | `prompts/extraction-v3.txt`, `src/manifest.py` 존재 | 목록에 없음 | 추가로 승인하고 SPEC에 반영 |
| 7.5 | `web.analytics_enabled` 강제 여부 | false, 강제는 안 함 | 11장에 고정값 목록 없음 | 강제 권장(외부 전송 차단) |
| 7.6 | 정규화 규칙 이름을 코드에 고정 | `src/config.py`에 고정 | 12장 | 해석 확인만 |
| 7.7 | 4B 실제 비교 실행 | Config 호환까지만 | 필요 시에만 | 리드 결정 |

## 8. 함정과 주의

- **프롬프트·Config는 바이트 단위로 해시된다.** 템플릿을 제자리에서 고치지 말고 새 버전
  파일을 만든다. 줄바꿈은 `.gitattributes`가 LF로 고정한다.
- **Lockfile을 섞지 않는다.** Windows는 `requirements-local.lock.txt`, RunPod은
  `requirements-runpod.lock.txt`. Linux Batch는 RunPod lockfile이 없으면 실행을 거부한다.
- **Pod에서는 `git pull`이 안 된다**(비공개 저장소). `SETUP_GUIDE.md` 6단계의 tar 전송을 쓴다.
- **Resume은 `--run-id`와 `--resume`만.** 다른 Config를 넘기면 거부한다. Dataset을
  옮겼으면 `--image-root`만 추가한다.
- **`allow_cpu_offload: false`**인데 Device Map에 CPU/Disk가 보이면 성공이 아니다.
- **개인정보:** Dataset·Manifest·Artifact·Git에는 합성 데이터만. 실제 문서는 Web UI
  단건 업로드만 허용되고, 업로드와 결과는 저장하지 않는다. Web UI는 `127.0.0.1` +
  SSH 포트포워딩으로만 연다. RunPod에 HTTP 포트를 열지 않는다.
- **합성 데이터 수치는 실제 업무 문서 정확도가 아니다.** 보고할 때 항상 이 전제를 붙인다.
- Field Metric은 `candidate_fields` 기준, `document_accuracy`는 Schema 검증 성공이
  전제다. "값은 다 맞았는데 문서 정확도는 0"이 정상일 수 있다(`README.md` Metric 정의).

## 9. Claude Code로 작업할 때

이 저장소는 Claude Code와 함께 개발됐다. `CLAUDE.md`가 자동으로 적용되는 작업 규칙이다.

- Step 하나씩 요청한다. "전체 구현" 같은 요청은 규칙상 거절되거나 쪼개진다.
- 요청하지 않으면 `SPEC.md`와 `CLAUDE.md`를 고치지 않는다. 7장 결정을 반영할 때는
  "SPEC도 수정하라"고 명시한다.
- 새 의존성, 양자화, 모델 변경은 먼저 이유와 선택지를 보고받는다.
- 로컬에서 모델 다운로드나 GPU 테스트를 시키지 않는다.

## 10. 로컬 작업 폴더 상태 (인계 시점)

Git에 들어가지 않는 로컬 파일이다. 저장소를 새로 받았다면 없다.

| 경로 | 내용 |
|---|---|
| `data/synthetic/` | 합성 20건 (seed 20260826), privacy scan 전부 통과 |
| `artifacts/` | 비어 있음 (실행된 Run 없음) |
| `.runtime/gradio-temp/` | 2026-09-04 로컬 UI 테스트 때 남은 합성 더미 PDF(256바이트) 2개. 다음 Web UI 기동 시 보존 정책(24시간)으로 정리된다 |
| `.venv/` | 로컬 CPU 환경 |
