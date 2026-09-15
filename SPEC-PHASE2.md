# Qwen3-VL Document Extraction PoC — SPEC-PHASE2.md (Phase 2 LoRA SFT)

## 0. Document Status and Priority

이 문서는 Phase 2(LoRA SFT)의 구현 명세다. `SPEC.md` 12행의 "별도 Spec으로 작성" 약속에 따라 별도 파일로 작성한다.

- 대상 버전: `v0.2 LoRA SFT`
- 문서 상태: **사전 명세 (Pre-implementation Spec)** — 아래 구현 착수 전제조건이 충족되기 전까지 코드를 작성하지 않는다.
- 관계: 이 문서는 `SPEC.md`를 **대체하지 않고 추가**한다. Phase 1 계약(Extraction Response, Manifest Record, Run Metadata 기존 필드, Evaluation 규칙)은 `SPEC.md`가 계속 정본이며, 본 문서는 필드·섹션·모듈의 **추가만** 정의한다. 기존 필드의 삭제나 의미 변경을 요구하는 조항은 이 문서에 존재하지 않아야 하며, 발견되면 문서 오류로 보고한다.

구현 중 해석이 충돌하면 다음 우선순위를 따른다.

1. Phase 1 기존 동작에 대해서는 `SPEC.md`
2. Phase 2 신규 동작에 대해서는 본 `SPEC-PHASE2.md`
3. 저장소의 `CLAUDE.md`
4. 기존 코드와 테스트

### 구현 착수 전제조건

`SPEC.md` 22장의 Phase 2 Decision Gate 중 이 문서 작성 시점(2026-09-15)에 **미충족 상태로 확인된 항목**:

- [ ] 8B Base Model Baseline 결과가 동일 Test Set에서 확보됨 — 현재 Phase 1 코드는 완성되었으나 실제 모델 가중치로는 미실행 (RunPod 검증 대기)
- [ ] `requirements-runpod.lock.txt` 확정 — Phase 1 Step 3의 RunPod 설치 성공 후 확정 예정
- [ ] Batch Size, Sequence/Image Token 수, Gradient Checkpointing, Optimizer 상태를 포함한 실제 VRAM 사전검증

구현은 다음 세 가지가 모두 갖춰진 후에만 시작한다.

1. Phase 1 Step 3~7의 RunPod 실검증 완료
2. 8B Base Baseline 결과 확보
3. 사용자의 명시적 착수 지시

Baseline 결과에 따라 `6.`의 Hyperparameter 초기값과 `13.`의 VRAM 추정은 개정될 수 있다. 명세에 없는 기능을 임의로 추가하지 않는다. 범위를 확장해야 하는 경우 구현하지 말고 확인사항으로 남긴다.

---

## 1. Goal

Phase 1과 동일한 합성 문서 추출 과제에서, LoRA SFT로 학습한 Adapter가 Base Model 대비 지표를 개선하는지 동일 Test Set에서 검증한다.

검증 질문은 하나다.

```text
동일 Test Set, 동일 Prompt, 동일 Schema, 동일 Evaluation에서
Base 8B와 LoRA Adapter 적용 8B의 Metrics가 어떻게 다른가
```

현재 단계의 종료점은 다음 자료를 확보하는 것이다.

- Checkpoint와 Resume이 동작하는 재현 가능한 LoRA SFT Training Run
- 학습 이력·환경·데이터 버전이 기록된 Training Run Metadata와 Adapter Artifact
- Adapter 적용 모델의 Batch Baseline 실행 결과 (Phase 1과 동일 명령)
- Base vs Adapter 비교표 (동일 Test Set, 동일 Metrics)

높은 정확도 보장이나 운영 적용은 목표가 아니다. 합성 데이터 학습 결과만으로 실제 업무 문서 개선을 보장하지 않는다.

---

## 2. Scope

### 2.1 Included

- transformers `Trainer` + `peft` 기반 LoRA SFT (BF16)
- Train/Validation용 합성 Dataset 신규 생성 (기존 Generator 재사용)
- Manifest train split → 학습 샘플 변환 (추론과 동일 Prompt 사용)
- Trainer Checkpoint 저장과 Resume
- Training Run Artifact, Snapshot, Metadata 기록
- 최종 Adapter 선정과 저장
- Adapter 적용 모델 로드 (`model_loader` 내부 확장)
- Adapter 적용 Batch Baseline (Phase 1 `baseline` 명령 재사용)
- Base vs Adapter 비교표 생성 (`compare` 명령)
- CPU Unit Test와 명시적 GPU Smoke Test

### 2.2 Excluded — Do Not Implement

- QLoRA, 양자화 학습, 양자화 추론
- TRL, Unsloth, DeepSpeed, FSDP, Multi-GPU 학습
- `merge_and_unload` 기반 Adapter 병합 배포
- Vision Tower / Merger 학습 (기본 Freeze)
- 30B급 모델
- Hyperparameter Sweep 자동화
- Web UI에서 학습 트리거
- **Web UI Base/Adapter 선택 Dropdown** — 모델 교체는 `--config` 교체만으로 이미 가능하므로 초기 범위에서 제외한다. 비교 결과 확인 후 별도 지시가 있을 때만 추가한다.
- Phase 3 항목 전부 (FastAPI, 분리된 Frontend)

### 2.3 SPEC.md 2.4 원칙 준수 매핑

`SPEC.md` 2.4의 Phase 2 원칙 10개와 본 문서 결정의 대응:

| # | SPEC.md 2.4 원칙 | 본 문서 결정 |
|---|---|---|
| 1 | 모델 획득 단일 진입점 (`model_loader`) | `7.` 학습 로드, `11.` Adapter 적용 모두 `model_loader` 내부 확장. 호출부 불변 |
| 2 | 추론·파싱·평가는 모델 출처를 모른다 | `11.` Adapter 필드는 Metadata/Response 기록 전용. 동작 분기 금지 명문화 |
| 3 | Prompt·Schema 버전 고정 | `5.` 학습 데이터가 추론과 동일 Prompt 파일·Version 사용. `--prompt` 명시 필수 |
| 4 | Manifest는 학습 데이터의 입력 계약 | `4.`~`5.` 기존 레코드 형식 그대로 소비. 필드 추가·삭제 없음 |
| 5 | Run Metadata 완전 기록 | `8.` 기존 필드 유지 + Training/Adapter 필드 추가 |
| 6 | 평가는 Run Snapshot만 입력 | `12.` `evaluate` 무변경. `compare`도 두 Run의 Artifact만 입력 |
| 7 | Web UI는 동일 서비스 함수 호출 | `2.2` Dropdown 제외. Adapter 사용 시에도 `web_app` 무변경 (`--config` 교체) |
| 8 | Config는 YAML 섹션 단위 확장 | `6.` `train-lora.yaml` 신설, `11.` `model.adapter` 선택 키 추가 |
| 9 | Phase 2 코드는 별도 패키지 격리 | `14.` `src/training/`. Phase 1 모듈은 이를 import하지 않음 |
| 10 | Artifact 구조 유지 | `8.` `artifacts/<run_id>/` 체계 유지, 파일 추가만 |

---

## 3. Environment and Dependencies

### 실행 환경

- 학습·Adapter 추론 GPU 기준 환경은 Phase 1과 동일하다: RunPod 48GB 단일 카드 (L40S 또는 동급 A40, L40, RTX 6000 Ada, A6000). BF16 미지원 카드와 48GB 미만 카드는 대체 대상이 아니다.
- 로컬 PC는 학습 코드·Config·변환 로직 개발과 CPU Unit Test만 수행한다. 로컬에서 Model Weight 다운로드나 학습을 시도하지 않는다.
- Training Run과 Adapter Baseline Run은 같은 GPU 종류에서 수행하는 것을 기본으로 한다. GPU가 다르면 Latency/Throughput은 비교하지 않는다 (`SPEC.md` 3장 규칙 준용).

### Dependencies

- `pyproject.toml`의 `[project.optional-dependencies]`에 `train` 그룹을 신설한다:

```toml
train = [
    "peft>=0.14,<1",
]
```

- 설치는 `pip install -e .[gpu,train]`. `train` 그룹 없이 설치된 환경에서 Phase 1 기능은 지금과 동일하게 동작해야 한다.
- `peft`의 정확한 pin은 RunPod에서 설치 성공 후 `requirements-runpod.lock.txt`에 반영한다. 이 lockfile은 Phase 1 Step 3에서 먼저 확정되어야 하며, Phase 2는 그 lockfile에 `peft`를 추가하는 형태다.
- `[tool.setuptools]`의 `packages`를 `["src", "src.training"]`으로 수정한다.
- 그 외 신규 의존성을 추가하지 않는다. 추가가 필요해 보이면 구현하지 말고 확인사항으로 보고한다.

---

## 4. Training Dataset Contract

학습에는 완전 합성 데이터만 사용한다. `SPEC.md` 4장의 Privacy 규칙 전체가 그대로 적용된다. Web UI 업로드 문서를 학습 데이터로 복사하는 것은 금지다.

### 기존 Test Dataset 불변

`data/synthetic/` (test 100%)는 Base vs Adapter 비교의 기준 Test Set이므로 **수정·재생성하지 않는다**. 학습 데이터는 별도 Dataset으로 생성한다.

### `configs/dataset-train.yaml`

기존 `configs/dataset.yaml`과 같은 구조의 신규 파일. 차이는 다음뿐이다.

```yaml
version: synthetic-invoice-train-v1
output_dir: data/synthetic-train

split:
  train: 0.8
  validation: 0.2
  test: 0.0
```

- `default_seed`는 기존 Test Dataset과 **다른 값**을 사용한다. seed 대역과 `dataset_version`이 다르므로 Test Set과의 문서 중복이 구조적으로 발생하지 않는다.
- Generator, Privacy Scan, Schema는 Phase 1 것을 그대로 재사용한다. `scripts/generate_synthetic_dataset.py`에 config 경로만 전달하며 **Generator 코드를 수정하지 않는다**.
- 생성 결과는 `data/synthetic-train/{images/, manifest.jsonl}`. Git commit 금지, `.gitignore`의 `data/` 규칙이 이미 적용된다.
- Manifest 레코드 형식은 `SPEC.md` 5장과 완전히 동일하다. 필드 추가·삭제 없음.
- RunPod에는 개인정보 패턴 검사를 통과한 이 합성 Dataset만 전송하거나, 같은 config·seed로 Pod에서 재생성한다.

### 규모

초기 학습 Dataset 기본값은 200건(train 160 / validation 40)으로 한다. 실제 규모는 `--count`로 조절하며 코드에 하드코딩하지 않는다.

---

## 5. Training Sample Conversion Contract

Manifest train split의 각 레코드를 하나의 학습 샘플로 변환한다. 입력은 `manifest.read_manifest(path, split="train")`이며, 변환 전에 `manifest.validate_against_schema`를 수행한다. Ground Truth의 Key 집합이 Schema와 다른 레코드가 하나라도 있으면 학습을 시작하지 않고 오류로 종료한다.

### User 턴 — 추론과 동일 경로

- Prompt 문자열은 `extraction.render_prompt(prompt, field_spec)`로 생성한다. 학습 전용 Prompt 조립 코드를 만들지 않는다.
- Message 구조는 `inference.build_messages(prompt_text, image)`와 동일하다: user 턴 1개, 이미지 1개가 텍스트보다 앞.
- 학습 CLI도 `--prompt`를 명시적 경로로 받는다. 숨은 기본 경로를 두지 않는다. 사용한 Prompt의 Version과 SHA-256을 Run Metadata에 기록한다.
- 추론과 동일 Prompt 파일·Version을 사용해야 하며, 이후 Adapter Baseline도 같은 Prompt로 실행해야 비교가 성립한다.

### Assistant 턴 — Target 직렬화

모델이 추론 시 출력해야 하는 형태 그대로를 학습시킨다.

- Target은 Wrapper 없는 **Flat JSON Object 하나**다. Markdown Code Fence, 설명 문장, 개행 들여쓰기를 붙이지 않는다.
- 직렬화 규칙(정본): `json.dumps(target, ensure_ascii=False, sort_keys=True, separators=(", ", ": "))` — 단일 행, Key 정렬, ASCII escape 없음.
- Target의 Key 집합은 Schema `fields`의 전체 Key다. Ground Truth가 `null`인 필드는 **`null` 그대로 유지**한다. "확인할 수 없는 값은 null" 규칙을 학습시키는 것이 목적이므로 생략하지 않는다.
- 동일 입력 레코드는 항상 byte 단위 동일한 Target 문자열을 생성해야 한다 (결정성).

### Label Masking

- 전체 시퀀스는 `processor.apply_chat_template(messages_with_assistant, tokenize=False, add_generation_prompt=False)`로 만든다.
- Prompt 길이는 assistant 턴을 제외하고 `add_generation_prompt=True`로 토크나이즈한 길이로 계산한다.
- `labels`는 `input_ids` 복제 후 Prompt 구간 `[0, prompt_len)`과 Padding을 `-100`으로 마스킹한다.
- Assistant 종료 토큰(`<|im_end|>`)은 labels에 **포함**한다. 종료를 학습해야 추론 시 max_new_tokens 낭비가 줄어든다.
- 두 토크나이즈 결과의 prefix가 일치하지 않으면(Chat Template 변경 감지) 오류로 종료한다.
- 이 계산은 순수 함수로 분리해 GPU와 실제 Tokenizer 없이 CPU Unit Test가 가능해야 한다.

### 이미지 처리

- 추론과 **동일한** model config의 `image.min_pixels` / `max_pixels`를 processor에 적용한다. 학습 전용 Pixel 상한을 두지 않는다. Train/Inference 입력 분포 일치가 목적이다.
- Dataset은 lazy 로드로 구현한다(이미지는 `__getitem__`에서 연다). 변환 시 `image_sha256` 검증을 1회 수행한다.
- Batch Collator가 processor 호출과 Label Masking을 수행한다.

---

## 6. `configs/train-lora.yaml` Contract

학습 Hyperparameter는 이 파일에서만 관리한다. 코드에 하드코딩하지 않는다.

```yaml
version: train-lora-v1

lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj
  freeze_vision: true

training:
  num_epochs: 3
  learning_rate: 1.0e-4
  lr_scheduler_type: cosine
  warmup_ratio: 0.03
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 8
  gradient_checkpointing: true
  max_grad_norm: 1.0
  weight_decay: 0.0
  seed: 20260915
  logging_steps: 10
  save_strategy: epoch
  save_total_limit: 3
  eval_strategy: epoch
  metric_for_best_model: eval_loss
  load_best_model_at_end: true

data:
  manifest: data/synthetic-train/manifest.jsonl
  train_split: train
  validation_split: validation
```

규칙:

- **모델 정체성(`model.id`, `revision`, `dtype`, `image`)은 이 파일에 두지 않는다.** 기존 `configs/model-8b.yaml`이 단일 정본이며, 학습 CLI가 `--model-config`와 `--train-config`를 각각 받는다.
- dtype은 model config의 `bfloat16`을 그대로 사용한다. QLoRA가 범위 외이므로 train config에 dtype 분기를 두지 않는다.
- 검증은 `src/training/config.py`의 전용 Loader가 수행한다. Phase 1 `src/config.py`는 수정하지 않는다 (`11.`의 `model.adapter` 키 제외). `_Reader` 패턴(섹션 단위 검증, 오류 일괄 수집, unknown key 노출)을 따른다.
- 실행 전 실패로 처리할 오류: `target_modules` 빈 목록, `r <= 0`, 비율 값 범위 초과, 존재하지 않는 manifest 경로, `train_split`/`validation_split` 값 오류.
- 위 Hyperparameter 값은 초기 제안값이다. 성능 목표를 임의로 정하지 않으며, 값 변경 실험은 Run 단위 기록으로만 비교한다.

---

## 7. Model Loading for Training

모든 Model/Processor 로드는 `model_loader`를 통한다. `src/training/`은 Transformers 클래스를 직접 호출하지 않는다.

`src/model_loader.py`에 학습용 함수를 **추가**한다 (기존 `load_model()` 무변경):

```text
load_model_for_training(model_config, train_config, *, resolved_revision=None)
```

기존 `load_model()`과의 차이만 정의한다.

- `model.eval()`을 호출하지 않는다. 학습 모드로 반환한다.
- `device_map="auto"` 분산을 사용하지 않는다. 단일 GPU 로드로 하고 배치·이동은 Trainer에 맡긴다.
- `gradient_checkpointing` 사용 시 `use_cache=False`를 설정한다.
- `peft.get_peft_model`로 LoRA를 적용하는 것까지 이 함수의 책임이다. `freeze_vision: true`면 Vision Tower·Merger를 `target_modules`에서 제외하고 Freeze한다.
- BF16 지원 검사, CPU/Disk Offload 금지 검사, `resolve_revision`/`resolved_revision` 재사용 규칙은 기존과 동일하게 적용한다.
- 반환값은 학습용 Bundle이며 최소한 model, processor, `resolved_revision`, `trainable_params`/`total_params`, `chat_template_sha256`를 담아 Metadata 기록에 사용한다.

Base Weight는 `requires_grad=False`, LoRA 파라미터만 학습 대상이어야 한다. `trainable_params`가 0이면 오류로 종료한다.

---

## 8. Training Run Artifacts

Training Run도 Phase 1과 같은 `artifacts/<run_id>/` 체계와 `run_id` 규칙(`YYYYmmdd-HHMMSS-<hex>`)을 사용한다.

```text
artifacts/<train_run_id>/
├── manifest.jsonl            # 학습 Dataset manifest snapshot
├── model_config.yaml         # snapshot
├── train-lora.yaml           # snapshot (신규)
├── schema.yaml               # snapshot
├── prompt.txt                # snapshot
├── dataset.yaml              # dataset-train.yaml snapshot
├── environment.lock.txt      # requirements-runpod.lock.txt snapshot
├── run_metadata.json
├── train_log.jsonl           # Trainer log_history를 step 단위 append
├── checkpoints/
│   └── checkpoint-<step>/    # Trainer 산출 (optimizer/scheduler/RNG/trainer_state 포함)
└── adapter/                  # 최종 선정 Adapter (10.)
```

### Snapshot 집합 확장

현재 `run_artifacts.create_run`은 고정된 8개 Snapshot 파일 집합(`SNAPSHOT_FILES`)을 강제한다. Training Run은 `input.yaml`/`evaluation.yaml`을 읽지 않고 `train-lora.yaml`을 추가로 읽으므로, **Snapshot 집합을 파라미터로 받도록 `create_run`/`snapshot_hashes`/`verify_snapshots`를 확장**한다.

- 기본값은 기존 `SNAPSHOT_FILES`로 하여 Phase 1 호출부와 동작을 완전히 보존한다 (후방 호환).
- Training Snapshot 집합: `{manifest.jsonl, model_config.yaml, train-lora.yaml, schema.yaml, prompt.txt, dataset.yaml, environment.lock.txt}`
- 이것이 본 Spec이 허용하는 **유일한 Phase 1 모듈 시그니처 변경**이며, 기존 테스트 전체 통과를 조건으로 한다 (`15.` 참조).

### `run_metadata.json` — Training Run

Phase 1 필드 체계를 유지하고 다음을 추가한다.

```text
run_type: "train"
train_config_version / train_config_hash
lora: {r, alpha, dropout, target_modules, freeze_vision}
trainable_params / total_params
train_document_count / validation_document_count
num_epochs / total_steps
best_checkpoint / best_eval_loss / final_train_loss
adapter_selection: {policy, checkpoint, eval_loss}
adapter_sha256
resumed_at: [...]              # resume 이력 (Phase 1과 동일 방식)
```

`model_id`, `requested_revision`, `resolved_revision`, `prompt_version`, `prompt_hash`, `schema_version`, `dataset_version`, `git_commit`, 환경 정보(`collect_environment()`), Peak VRAM은 Phase 1과 동일하게 기록한다. Secret, Token, 이미지 Binary를 기록하지 않는다.

---

## 9. Checkpoint and Resume Contract

자체 Checkpoint 포맷을 만들지 않는다. 저장·재개는 transformers Trainer의 `save_strategy` / `resume_from_checkpoint` 체계를 그대로 사용하며, Optimizer·Scheduler·RNG 상태 정합성은 Trainer Checkpoint가 책임진다.

### 새 학습

1. `--run-id` 없이 실행하면 `new_run_id()`로 생성
2. Snapshot 복사 (`8.`의 Training 집합)
3. Revision resolve 후 Metadata 기록
4. 학습 시작. `checkpoints/`에 `save_strategy: epoch` 기준으로 저장

### Resume

`--run-id <id> --resume`으로 실행한다. 순서는 Phase 1 Baseline Resume 계약과 동일한 구조다.

1. `verify_snapshots`로 Snapshot Hash를 재계산한다. 하나라도 불일치하면 Resume을 거부하고 새 Run을 시작하라고 보고한다.
2. Config는 저장소가 아니라 **Run Directory의 Snapshot에서** 로드한다. Resume 시 CLI에 별도 config 인자를 허용하지 않는다.
3. `resolved_revision`은 `run_metadata.json`의 기록값을 재사용한다. 다시 resolve하지 않는다.
4. `checkpoints/` 안의 가장 최신 `checkpoint-<step>`을 `resume_from_checkpoint`로 전달한다.
5. Checkpoint가 하나도 없으면 Resume을 거부한다 (새 Run으로 시작하라는 오류).
6. Metadata의 `resumed_at`에 재개 시각을 append한다. 기존 기록을 덮어쓰지 않는다.

### 최종 Adapter 선정

- 정책은 **best validation loss**다: `eval_strategy: epoch` + `load_best_model_at_end: true` + `metric_for_best_model: eval_loss`.
- 근거: 필드 정확도 기반 선정은 epoch마다 Generation과 Parsing이 필요해 학습 비용을 크게 늘린다. 최종 판단은 어차피 `12.`의 Test Set 비교가 담당한다.
- `save_total_limit`은 best와 last가 함께 보존되도록 설정한다.
- 선정 결과를 `adapter_selection`으로 Metadata에 기록하고, 선정된 Checkpoint의 Adapter를 `adapter/`에 저장한다.

---

## 10. Adapter Artifact Contract

- Adapter의 식별자는 **학습 `run_id`**다. 별도 이름 체계를 만들지 않는다.
- 저장 위치는 `artifacts/<train_run_id>/adapter/`이며, 내용은 peft `save_pretrained` 산출물(`adapter_config.json`, `adapter_model.safetensors`)이다.
- Processor/Tokenizer는 저장하지 않는다. Base Model에서 오며 `chat_template_sha256`으로 동일성만 검증한다.
- `adapter_model.safetensors`의 SHA-256을 `adapter_sha256`으로 Metadata에 기록한다. 추론 Run에서 어느 Adapter였는지 교차 확인하는 근거다.
- **Git 저장 금지**: `SPEC.md` 3장의 저장 금지 대상("Adapter / Checkpoint")이 그대로 적용된다. `artifacts/`는 이미 `.gitignore` 대상이지만 명시적 금지 조항으로 재확인한다.
- 외부 이동: RunPod 종료 전 `artifacts/<train_run_id>/` **디렉터리 전체를 단위로** 승인된 외부 저장소에 복사한다. `adapter/`만 떼어 옮기는 것을 금지한다 — Snapshot·Metadata 없는 Adapter는 재현 불가 산출물이다.
- `checkpoints/`는 용량이 크므로 이동 시점에 보존 여부를 별도 결정한다. 기본은 best/last만 보존 후보로 하고, 삭제한 경우 삭제 내역을 기록한다.

---

## 11. Adapter Inference Contract

### Model Config 확장

`model` 섹션에 **선택 키** `adapter`를 추가한다. 키가 없으면 Base 로드이며, Phase 1 config 파일은 무변경으로 계속 유효하다.

```yaml
model:
  id: Qwen/Qwen3-VL-8B-Instruct
  # ... 기존 키 동일 ...
  adapter:
    path: artifacts/<train_run_id>/adapter
```

`src/config.py`의 `model` 섹션 검증에 `adapter` 키 파싱을 추가한다. 섹션 단위 검증이므로 기존 검증을 깨지 않는다. 이것은 `8.`의 Snapshot 확장과 함께 `15.`의 수정 허용 목록에 포함된다.

### 적용 위치와 방식

- 적용은 `model_loader.load_model()` **내부** 확장이다. `cli`, `baseline_runner`, `web_app` 호출부는 변경하지 않는다.
- Base 로드 후 `PeftModel.from_pretrained(model, path, is_trainable=False)` → `eval()`.
- **병합하지 않는다.** `merge_and_unload`는 수치 오차를 유입시키고 적용 여부의 추적성을 흐리므로, 비병합 적용을 정본으로 한다. Latency 영향은 Run 결과로 기록만 한다.
- 로드 시 검증: `adapter/` 안에 `adapter_config.json`이 존재해야 하고, `base_model_name_or_path`가 `model.id`와 일치해야 한다. 불일치는 오류로 종료한다.
- 인접한 `run_metadata.json`이 있으면 `resolved_revision` 일치를 확인한다. 불일치는 경고와 Metadata 기록으로 처리한다 (오류 아님 — Revision 고정은 config·resolve 체계가 담당).

### 식별 정보 전파

`ModelBundle`에 다음 필드를 **추가**한다 (Base 로드 시 전부 `None`):

```text
adapter_path / adapter_train_run_id / adapter_sha256
lora_summary: {r, alpha, target_modules}
```

- Extraction Response의 `model` 필드와 Baseline `run_metadata.json`에 위 필드를 추가한다. 기존 필드의 삭제·의미 변경은 없다. Base Run에서는 `null`이다.
- `inference`, `output_parser`, `evaluation`은 이 필드를 읽지 않는다. **이 값으로 동작을 분기하는 코드를 금지한다.**

---

## 12. Base vs Adapter Comparison

### 절차 — 기존 명령 재사용

1. Base Baseline: 기존 결과를 사용하거나 Phase 1 `baseline` 명령으로 실행
2. Adapter Baseline: `adapter` 키가 있는 model config로 **동일한** `baseline` 명령 실행 (동일 Test Manifest, 동일 Prompt, 동일 Schema)
3. 각 Run에 **동일한** `evaluate` 명령 실행

`evaluate`는 변경하지 않는다. Run Directory Snapshot만 읽는 규칙이 그대로 적용되며, Adapter Run도 같은 Metrics 표로 산출된다.

### `compare` 명령

`src/training/compare.py`가 비교표를 생성한다.

- 입력: 두 Run Directory의 `metrics.json`과 `run_metadata.json`만. 저장소의 현재 Config나 모델을 읽지 않는다.
- 출력: `comparison-<base_run_id>-<adapter_run_id>.md` — `SPEC.md` 12장의 필수 Metrics를 행으로, Base / Adapter / 차이를 열로 하는 표.
- **비교 가능성 게이트**: 두 Run의 `manifest_hash`, `schema_hash`, `prompt_hash`, `evaluation_config_hash`, Base `model_id`, `resolved_revision`이 **모두 일치**할 때만 표를 생성한다. 하나라도 다르면 무엇이 다른지 보고하고 거부한다 — 같은 질문에 대한 답이 아니기 때문이다.
- 두 Run의 GPU 이름이 다르면 Latency/Throughput/VRAM 행은 비교 불가로 표기한다.
- Pass/Fail은 출력하지 않는다. 업무 수용 기준이 제공되지 않았다는 Phase 1 규칙이 유지된다.

---

## 13. VRAM Budget and OOM Policy

### 추정 (실측으로 대체)

아래는 계획 수립용 추정이며, 실제 값은 GPU Smoke Test와 본 학습의 실측으로 대체한다.

```text
Frozen BF16 8B Weights          ~17.5 GB
LoRA 파라미터·Gradient·AdamW    < 2 GB   (r=16, LLM Linear 전체 기준)
Activations                     수 GB    (batch 1, gradient checkpointing,
                                          max_pixels 4,194,304 기준 시퀀스 ~5–6K)
Allocator/CUDA Overhead         수 GB
--------------------------------------------
예상 Peak                       ~25–32 GB  (48 GB 대비 여유)
```

- 기본값: `gradient_checkpointing: true`, `per_device_train_batch_size: 1`, 유효 Batch는 Gradient Accumulation으로 확보.
- 실측 Peak VRAM을 학습 중 기록해 `run_metadata.json`에 남긴다.

### OOM Policy

Phase 1 원칙을 유지한다: **자동 완화 금지**. OOM 발생 시 실패 시점의 설정·시퀀스 길이·이미지 크기를 기록하고 종료한다.

수동 대응의 우선순위를 고정한다.

1. Gradient Checkpointing과 Batch 설정 재확인
2. `target_modules` 축소 (예: attention projection만)
3. 그래도 불가하면 QLoRA 재검토를 **범위 확장 승인 사항**으로 보고 (임의 구현 금지)

`image.max_pixels` 축소는 금지한다 — 추론과의 입력 분포 불일치를 만든다. 변경하려면 추론 config도 같은 값으로 바꾸고 Base Baseline부터 재실행해야 한다. 어떤 설정 변경이든 Snapshot 불변 원칙에 따라 **새 Run**으로 실행한다.

---

## 14. Project Structure

Phase 2에서 추가되는 것만 표시한다. 기존 구조는 `SPEC.md` 14장 그대로다.

```text
Qwen3_VL_PoC/
├── SPEC-PHASE2.md                    # 본 문서
├── configs/
│   ├── dataset-train.yaml            # 신규
│   └── train-lora.yaml               # 신규
├── src/
│   └── training/                     # 신규 패키지 (Phase 2 승인 후에만 생성)
│       ├── __init__.py
│       ├── config.py                 # train-lora.yaml Loader·검증
│       ├── data.py                   # manifest → 학습 샘플 변환, Collator, Label Masking
│       ├── runner.py                 # Run Directory·Snapshot·Trainer 조립·Resume·Adapter 저장
│       ├── compare.py                # Base vs Adapter 비교표
│       └── cli.py                    # python -m src.training.cli {train, compare}
├── data/
│   └── synthetic-train/              # 신규 (Git 제외)
└── tests/
    ├── test_training_config.py       # 신규
    ├── test_training_data.py         # 신규
    ├── test_training_runner.py       # 신규
    └── test_training_compare.py      # 신규
```

### 의존 방향

- `src/training/*` → `src.config`, `src.manifest`, `src.extraction`(render_prompt), `src.inference`(build_messages), `src.model_loader`, `src.run_artifacts` import **허용**
- Phase 1 모듈 → `src.training` import **금지** (역방향 금지)

### CLI 분리

학습 진입점은 `python -m src.training.cli`다. **Phase 1 `src/cli.py`에 `train` 명령을 추가하지 않는다.** 근거:

1. 추가하면 `cli.py`가 `src.training`을 import하게 되어 격리 원칙을 정면 위반한다.
2. Phase 1 CLI는 `train` extra(peft)가 설치되지 않은 환경에서도 지금처럼 동작해야 한다. Lazy import로 우회하는 것도 금지한다.
3. Phase 3에서 Gradio를 제거할 때와 같은 "삭제 가능한 격리" 구조를 유지한다.

---

## 15. Module Responsibilities

### 신규 모듈

#### `src/training/config.py`

- `train-lora.yaml` 로드와 검증 (frozen dataclass 반환)
- Phase 1 `_Reader` 패턴 준수: 섹션 단위 검증, 오류 일괄 수집, unknown key 노출
- Hyperparameter 값 범위 검증

#### `src/training/data.py`

- Manifest train/validation split → messages 변환 (`render_prompt` + `build_messages` 재사용)
- Target JSON 직렬화 (결정성 보장)
- Label Masking 순수 함수 (CPU 테스트 가능)
- `torch.utils.data.Dataset` (lazy 이미지 로드) + Collator

#### `src/training/runner.py`

- Training Run Directory·Snapshot·Metadata 생성 (`run_artifacts` 재사용)
- `load_model_for_training` 호출, `TrainingArguments`·`Trainer` 조립
- Checkpoint·Resume 오케스트레이션 (`9.` 계약)
- 최종 Adapter 저장과 `adapter_sha256` 기록
- `train_log.jsonl` 기록

#### `src/training/compare.py`

- 두 Run의 `metrics.json`/`run_metadata.json` 로드
- 비교 가능성 게이트 검증
- 비교표 Markdown 생성

#### `src/training/cli.py`

- `train`, `compare` 명령 제공. Argument 검증 후 책임 모듈 조합
- 학습·비교 세부 로직을 직접 구현하지 않음

### 수정이 허용되는 Phase 1 모듈

아래 표의 변경 외에 Phase 1 모듈을 수정하지 않는다. 모든 변경은 기존 테스트 전체 통과를 조건으로 한다.

| 파일 | 허용 변경 | 조건 |
|---|---|---|
| `src/model_loader.py` | `load_model_for_training()` 추가, `load_model()`에 Adapter 적용 분기 추가, `ModelBundle`에 Adapter 필드 추가 | 기존 함수 시그니처 불변, Base 경로 동작 불변 |
| `src/run_artifacts.py` | Snapshot 집합 파라미터화 (기본값 = 기존 집합) | Phase 1 호출부 무변경, 기존 테스트 통과 |
| `src/config.py` | `model` 섹션에 `adapter` 선택 키 파싱 추가 | 키 부재 시 기존 동작과 동일 |
| `pyproject.toml` | `train` extra 신설, `packages` 목록에 `src.training` 추가 | — |
| `tests/test_api_drift.py` | `OUR_MODULES`에 training 모듈 등록 | — |

`extraction.py`, `inference.py`, `output_parser.py`, `evaluation.py`, `baseline_runner.py`, `web_app.py`, `cli.py`, `manifest.py`, `privacy_scan.py`는 **수정하지 않는다**.

---

## 16. Error Handling

### Training Config / Data Error

- `train-lora.yaml` 검증 실패 (섹션·키·값 범위)
- 학습 Manifest 없음, train/validation split 비어 있음
- Ground Truth와 Schema Key 집합 불일치 → 학습 시작 전 오류 종료
- `image_sha256` 불일치
- Chat Template prefix 불일치 (Label Masking 계산 불가)

### Model / Training Error

- Model/Processor Load 실패, CUDA 불가, BF16 미지원 → Phase 1과 동일 처리
- `trainable_params == 0` → 오류 종료
- CPU/Disk Offload 감지 → 오류 종료
- GPU OOM → 자동 완화 없이 실패 기록 후 종료 (`13.`)
- 학습 중 loss가 NaN/Inf → 실패 기록 후 종료. 임의로 lr을 바꿔 재시작하지 않는다

### Resume Error

- Snapshot Hash 불일치 → Resume 거부, 새 Run 안내
- Checkpoint 부재 → Resume 거부
- `resolved_revision` 기록 없음 → Resume 거부

### Compare Error

- 비교 가능성 게이트 불일치 → 어떤 Hash가 다른지 보고하고 거부
- `metrics.json` 부재 → `evaluate` 먼저 실행하라고 안내

모든 오류에서 Secret과 원본 이미지 Binary를 로그에 남기지 않는다.

---

## 17. Implementation Order

Phase 1의 Step과 구분하기 위해 `T` 접두를 사용한다. 한 번에 전체를 구현하지 않으며, 각 Step 종료 시 관련 테스트를 먼저 확인한다.

### Step T1 — Training 패키지 스켈레톤과 Config

- `src/training/` 생성, `configs/train-lora.yaml`·`configs/dataset-train.yaml` 작성
- `src/training/config.py` Loader·검증 구현
- `pyproject.toml`에 `train` extra와 packages 반영
- CPU Unit Test 통과

### Step T2 — 학습 Dataset 생성

- 기존 Generator로 `data/synthetic-train/` 생성 (신규 seed·version)
- 개인정보 패턴 검사 통과 확인, 동일 Seed 재현 테스트 통과

### Step T3 — 학습 샘플 변환

- messages 변환, Target 직렬화, Label Masking, Dataset/Collator 구현
- 변환 결정성·Masking CPU Unit Test 통과

### Step T4 — Phase 1 모듈 확장

- `load_model_for_training()`, `load_model()` Adapter 분기, `ModelBundle` 필드 추가
- `run_artifacts` Snapshot 집합 파라미터화
- `config.py` `model.adapter` 키
- **Phase 1 전체 기존 테스트 회귀 없음 확인**

### Step T5 — Training Runner

- Run Directory·Snapshot·Metadata·Trainer 조립·Checkpoint·Resume·Adapter 저장
- CPU에서 부기 로직(스냅샷·resume 거부 케이스) 테스트 통과

### Step T6 — RunPod 실행

- GPU Smoke 학습 (소량, 1~2 step) → 문제 없으면 본 학습
- `peft` pin을 `requirements-runpod.lock.txt`에 반영
- Adapter 적용 Baseline 실행 (Phase 1 `baseline` 명령)

### Step T7 — 비교와 문서화

- `compare` 구현, Base vs Adapter 비교표 산출
- README에 실행 절차·Known Limitations·Open Questions 기록

---

## 18. Testing Requirements

기본 Unit Test는 Model Weight 다운로드, GPU, `peft` 실행을 요구하지 않아야 한다.

### Required CPU Unit Tests

- Train Config 정상/오류 케이스 (미지 키, 빈 `target_modules`, 값 범위)
- `model.adapter` 키 파싱 정상/오류
- 변환: messages 구조(user 1턴, 이미지 선행, assistant 1턴), Target 직렬화 결정성(byte 동일), Key 정렬, `null` 유지, Schema 전체 Key 포함
- Ground Truth·Schema Key 불일치 거부
- Label Masking 순수 함수: prompt 구간 `-100`, 종료 토큰 포함, prefix 불일치 감지
- Snapshot 집합 파라미터화: **기본 집합 동작 불변(Phase 1 회귀)**, Training 집합 Hash 기록·검증
- Resume 거부 케이스: Snapshot 변조, Checkpoint 부재
- Compare: Hash 불일치 거부, 표 생성, GPU 상이 시 Latency 제외
- `test_api_drift`: training 모듈 등록 후 GPU Smoke 호출 시그니처 검사

### GPU Smoke Test (`pytest -q -m gpu`, RunPod에서 명시적 실행)

- 합성 샘플 2~3건으로 1~2 step 학습: loss 유한, `trainable_params > 0`, Base Weight `requires_grad=False`
- Checkpoint 생성과 Adapter 저장 확인
- 저장된 Adapter를 `load_model()`로 로드해 단일 이미지 추론 → Raw Response 획득, `ModelBundle` Adapter 필드 확인
- Resume 1회: Checkpoint에서 이어서 1 step 진행

---

## 19. Expected Commands

### Generate Training Dataset

```bash
python scripts/generate_synthetic_dataset.py \
  --config configs/dataset-train.yaml \
  --count 200 \
  --seed <신규 seed>
```

### Train

```bash
python -m src.training.cli train \
  --model-config configs/model-8b.yaml \
  --train-config configs/train-lora.yaml \
  --schema configs/schema.yaml \
  --prompt prompts/extraction-v3.txt \
  --artifacts-root artifacts
```

### Resume Training

```bash
python -m src.training.cli train \
  --run-id <TRAIN_RUN_ID> \
  --resume \
  --artifacts-root artifacts
```

### Adapter Baseline (Phase 1 명령 재사용)

```bash
python -m src.cli baseline \
  --config configs/model-8b-adapter.yaml \
  --schema configs/schema.yaml \
  --prompt prompts/extraction-v3.txt \
  --input-config configs/input.yaml \
  --dataset-config configs/dataset.yaml \
  --evaluation-config configs/evaluation.yaml \
  --manifest data/synthetic/manifest.jsonl \
  --split test
```

`configs/model-8b-adapter.yaml`은 `model-8b.yaml`에 `adapter.path`만 추가한 파일이다.

### Evaluate (Phase 1 명령 그대로)

```bash
python -m src.cli evaluate --run-id <RUN_ID>
```

### Compare

```bash
python -m src.training.cli compare \
  --base-run <BASE_RUN_ID> \
  --adapter-run <ADAPTER_RUN_ID> \
  --artifacts-root artifacts
```

### Tests

```bash
pytest -q
pytest -q -m gpu
```

---

## 20. Definition of Done — Phase 2 v0.2

- [ ] 학습 Dataset이 기존 Test Dataset과 분리된 seed·version으로 생성됨
- [ ] 개인정보 패턴 검사 결과가 기록되고 실패 파일이 제외됨
- [ ] 학습 샘플의 Prompt가 추론과 동일 파일·Version·해시로 기록됨
- [ ] Target 직렬화가 결정적이고 `null` 필드가 유지됨
- [ ] Label Masking이 순수 함수로 분리되어 CPU 테스트 통과
- [ ] Training Run이 Snapshot·Metadata·`train_log.jsonl`을 Phase 1 체계로 기록함
- [ ] Checkpoint 저장과 Resume이 Snapshot Hash 검증·`resolved_revision` 재사용 규칙을 지킴
- [ ] 최종 Adapter가 best eval_loss 정책으로 선정되고 `adapter_selection`이 기록됨
- [ ] Adapter가 Git 밖 `artifacts/<run_id>/adapter/`에만 존재함
- [ ] `load_model()` 호출부 무변경으로 Adapter 추론이 동작함 (config `adapter` 키만으로)
- [ ] Extraction Response와 Run Metadata에 Adapter 식별 필드가 추가됨 (Base는 `null`)
- [ ] Base와 Adapter가 동일 Test Set·동일 `evaluate`로 평가됨
- [ ] `compare`가 비교 가능성 게이트를 통과한 경우에만 비교표를 생성함
- [ ] Phase 1 CPU Unit Test 전체가 회귀 없이 통과함
- [ ] Phase 1 모듈이 `src.training`을 import하지 않음 (검사로 확인)
- [ ] `inference`/`output_parser`/`evaluation`에 Adapter 분기 코드가 없음
- [ ] 임의 Pass/Fail 미출력
- [ ] Peak VRAM 실측값이 Training·Baseline Run Metadata에 기록됨

완료 후 보고는 구현 성공 여부와 측정 결과로 한정한다. 합성 데이터 학습 결과만으로 실제 업무 문서 정확도 개선이나 운영 가능성을 보장하지 않는다.
