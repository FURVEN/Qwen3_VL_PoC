# 실행 가이드 — zip을 받은 뒤 화면을 띄울 때까지

이 문서는 저장소 압축본을 받은 개발자가 RunPod에서 모델을 올리고 Web UI로 문서를
추출하기까지 따라가는 절차서다. 무엇이 있고 왜 그런지는 `README.md`, 명세는
`SPEC.md`, 작업 규칙은 `CLAUDE.md`에 있다. 여기서는 순서와 명령, 그리고 각 단계에서
확인할 값만 다룬다.

순서대로 진행하고, **게이트**라고 표시된 곳에서는 기대값이 나올 때까지 다음으로
넘어가지 않는다. 이 문서의 절차는 실제로 한 번 겪은 시행착오를 그대로 반영한 것이다.

---

## 0. 받은 것 확인

압축 파일명에 커밋 해시가 있다(`Qwen3_VL_PoC-<hash>.zip`). `git archive`로 만든
것이라 `.git/`, `.venv/`, 생성 데이터, 캐시가 빠져 있다. 그래서 두 가지가 따라온다.

- **Run Metadata에 커밋이 기록되지 않는다.** `git_state()`가 저장소를 못 찾으면
  `commit: null`로 남긴다. 실행은 되지만 재현 근거가 약해진다. 기록을 남기려면 풀자마자
  아래처럼 초기화한다. 커밋 메시지에 원본 해시를 적어두면 추적이 된다.

  ```bash
  git init && git add -A && git commit -q -m "Imported from <hash>"
  ```

- **`requirements-runpod.lock.txt`가 없을 수 있다.** 이 파일은 Pod에서 설치가
  성공한 뒤에 생성한다(8단계). Windows 로컬 lockfile로 대신하지 못하게 막혀 있다.

## 1. 로컬 준비 (Windows, CPU)

Python 3.11 이상. 모델은 절대 로컬에 받지 않는다. 로컬은 코드와 CPU 테스트용이다.

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python.exe -m pip install -r requirements-local.lock.txt
```

```bash
.venv/Scripts/python.exe -m pytest -q
```

**기대값: `407 passed, 11 deselected`** (2026-09-29 기준). deselected는 GPU 전용 테스트다. 이 숫자를
적어 두고 Pod에서 같은 숫자가 나오는지 9단계에서 비교한다.

## 2. RunPod 계정 준비 — Pod을 만들기 전에

SSH 공개키는 **Pod 생성 시점에 주입**된다. 나중에 등록하면 이미 만든 Pod에는 들어가지
않는다. 그래서 이 단계가 먼저다.

키가 없으면 만든다. passphrase는 비워 둔다(Enter 두 번). PoC Pod 전용이니 회사 키와
섞지 않는다.

```bash
ssh-keygen -t ed25519 -f ~/.ssh/runpod_ed25519 -C runpod-qwen
```

공개키를 복사한다. **`.pub` 붙은 쪽**이다. 확장자 없는 파일은 개인키라 어디에도 올리지
않는다.

```powershell
Get-Content $env:USERPROFILE/.ssh/runpod_ed25519.pub | Set-Clipboard
```

RunPod 콘솔 → **Settings → SSH Public Keys** 에 붙여넣는다.

## 3. Pod 생성

| 항목 | 값 | 비고 |
|---|---|---|
| Template | `Runpod Pytorch 2.8.0` (`cu1281-torch280-ubuntu2404`) | torch가 드라이버에 맞춰 이미 설치됨 |
| GPU | **L40S 48GB**, 없으면 **A40 / L40 / RTX 6000 Ada / A6000** | 48GB + bf16이면 된다. T4·V100·24GB급은 불가 |
| Region | Any region | |
| Pod name | `qwen3vl-8b-phase1` | 4B 비교 Pod은 `qwen3vl-4b-phase1` |

GPU 선택 화면에서 **Filter를 전부 해제**한다. CUDA 버전 필터는 머신 풀만 줄인다.
Secure Cloud와 Community Cloud는 물량이 따로 돌므로 둘 다 본다.

**Set overrides** — 여기가 중요하다.

| 항목 | 값 | 이유 |
|---|---|---|
| Start Jupyter notebook | **해제** | 안 쓰는 공개 HTTP 엔드포인트. 실제 문서가 올라갈 Pod이다 |
| SSH terminal access | **체크** | |
| Container disk | 30 GB | Stop하면 지워진다 |
| Volume disk | 100 GB | 모델 17.5GB + 캐시 |
| Volume mount path | `/workspace` | |
| Exposed HTTP ports | **비움** | 7860을 여기 넣지 않는다. UI에 인증이 없다 |
| Exposed TCP ports | `22` | 없으면 포트포워딩이 안 된다 |
| Exposed UDP ports | **비움** | SSH는 TCP뿐. UDP는 배치 가능 머신만 줄인다 |

**Environment variables**

| Key | Value |
|---|---|
| `HF_HOME` | `/workspace/hf` |

이게 없으면 가중치가 컨테이너 디스크로 떨어지고 Stop할 때 사라진다.

### Volume 종류에 따라 다른 것

Pod 볼륨과 Network Volume 중 어느 쪽이 붙었는지에 따라 Stop/Terminate의 의미가 다르다.
5단계에서 확인한다.

| | Stop | Terminate |
|---|---|---|
| Pod 볼륨 | 유지 | **삭제** |
| Network Volume | 유지 | 유지 (리전에 묶임) |

## 4. SSH 접속

Pod → **Connect** → 두 가지가 보인다.

- `ssh root@<IP> -p <PORT> -i ~/.ssh/...` ← **이것** (SSH over exposed TCP)
- `ssh <id>@ssh.runpod.io` ← 프록시. `-L` 포트포워딩이 안 되므로 쓰지 않는다

첫 번째가 안 보이면 TCP 22가 안 열린 것이다. Pod 생성 후에는 못 바꾸니 다시 만든다.

로컬 `~/.ssh/config`에 추가한다. IP와 PORT는 콘솔 값이다.

```
Host runpod-qwen
  HostName <IP>
  User root
  Port <PORT>
  IdentityFile ~/.ssh/runpod_ed25519
  IdentitiesOnly yes
  ServerAliveInterval 30
  ServerAliveCountMax 6
```

`IdentitiesOnly yes`가 없으면 다른 키까지 내밀어 그 키의 passphrase를 묻는다.
`ServerAlive*`는 긴 배치 중 SSH가 끊기는 것을 막는다.

접속 확인. 암호를 물으면 2단계가 잘못된 것이다.

```bash
ssh runpod-qwen "hostname && echo CONNECTED"
```

VS Code: `Ctrl+Shift+P` → `Remote-SSH: Connect to Host` → `runpod-qwen`. OS를 물으면
**Linux**. 폴더는 `/workspace`.

## 5. 게이트 1 — 아무것도 설치하기 전에

```bash
df -h /workspace && echo "HF_HOME=$HF_HOME"
```

- `/workspace`가 `/`와 **다른 크기**로 보여야 한다. 같으면 볼륨이 안 붙은 것이다.
- Filesystem이 `mfs#...runpod.net`이면 Network Volume이다(3단계 표 참조).
- `HF_HOME=/workspace/hf`. 비어 있으면 아래를 실행한다. RunPod은 이 값을 `~/.bashrc`
  에서만 읽어서 스크립트나 로그인 셸에는 안 보이기 때문이다.

```bash
grep -q rp_environment ~/.profile || echo 'source /etc/rp_environment' >> ~/.profile
```

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```

`46068 MiB`급이어야 한다.

```bash
python -V && python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

**기대값: `2.8.0+cu128 12.8 True True`.** 마지막 `True`(bf16)가 핵심이다.

## 6. 코드 올리기

저장소가 비공개라 Pod에서 `git clone`이 안 된다. 로컬에서 tar로 밀어 넣는다.
**로컬 저장소 루트에서** 실행한다. 반드시 `/workspace` 아래여야 Stop해도 남는다.

```bash
tar czf - --exclude=./.venv --exclude=./.claude --exclude=./data/synthetic/images --exclude=./data/synthetic/manifest.jsonl --exclude=./data/synthetic/privacy_scan_report.json --exclude=./.runtime --exclude=__pycache__ --exclude=.pytest_cache . | ssh runpod-qwen 'mkdir -p /workspace/Qwen3_VL_PoC && tar xzf - --no-same-owner -C /workspace/Qwen3_VL_PoC && echo TRANSFER_OK'
```

`--no-same-owner`가 없으면 Windows 소유자 ID를 복원하려다 경고가 쏟아진다.

전송 검증. 프롬프트 해시는 바이트 기준이라 **로컬과 같아야** 한다.

```bash
ssh runpod-qwen 'cd /workspace/Qwen3_VL_PoC && git log --oneline -1; sha256sum prompts/extraction-v3.txt'
```

```bash
sha256sum prompts/extraction-v3.txt
```

코드를 고친 뒤에는 같은 tar 명령을 다시 실행한다. Pod의 `git pull`은 안 된다.

## 7. 게이트 2 — 설치가 torch를 건드리는지

Ubuntu 24.04는 시스템 Python에 직접 설치를 막는다(PEP 668). `--system-site-packages`
venv로 템플릿의 CUDA torch를 보면서 격리한다. venv를 **일반 방식으로 만들면** torch가
안 보여 PyPI 빌드를 새로 받고, 드라이버와 어긋날 수 있다.

```bash
cd /workspace/Qwen3_VL_PoC && python -m venv --system-site-packages /workspace/venv
```

```bash
/workspace/venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

dry-run으로 설치 목록을 본다.

```bash
cd /workspace/Qwen3_VL_PoC && /workspace/venv/bin/pip install --dry-run -e ".[gpu,web,dev]" 2>&1 | grep "Would install"
```

**`Would install` 목록에 `torch-`가 없어야 한다.** 있으면 멈추고 `pyproject.toml`의
torch 범위를 확인한다. 없으면 설치한다. 네트워크 볼륨이면 몇 분 걸린다.

```bash
cd /workspace/Qwen3_VL_PoC && /workspace/venv/bin/pip install -e ".[gpu,web,dev]"
```

```bash
/workspace/venv/bin/python -c "import torch, transformers, gradio; print('torch', torch.__version__, torch.cuda.is_available()); print('transformers', transformers.__version__); print('gradio', gradio.__version__)"
```

`cuda_available`가 여전히 `True`여야 한다.

## 8. Lockfile 확정

설치 성공 후에만 만든다. 이 파일이 있어야 Linux 배치 실행이 된다.

```bash
cd /workspace/Qwen3_VL_PoC && /workspace/venv/bin/pip freeze --exclude-editable > requirements-runpod.lock.txt && grep -E "^(torch|transformers|gradio)==" requirements-runpod.lock.txt
```

`torch==2.8.0+cu128`이 들어 있어야 한다. 이 파일을 로컬로 가져와 커밋한다.

```bash
scp runpod-qwen:/workspace/Qwen3_VL_PoC/requirements-runpod.lock.txt .
```

## 9. CPU 테스트 재실행

GPU를 쓰기 전에 두 환경이 같은지 확인한다. 1단계 숫자와 같아야 한다.

```bash
ssh runpod-qwen 'cd /workspace/Qwen3_VL_PoC && /workspace/venv/bin/python -m pytest -q 2>&1 | tail -2'
```

`1 skipped`가 나오면 데이터셋이 없어서다. 10단계 뒤에 다시 돌리면 사라진다. 그 외의
차이는 원인을 찾기 전에는 넘어가지 않는다.

## 10. 합성 데이터셋

`data/`는 전송에서 뺐으니 Pod에서 만든다. 폰트가 저장소에 있어 같은 seed면 같은 결과다.

```bash
ssh runpod-qwen 'cd /workspace/Qwen3_VL_PoC && /workspace/venv/bin/python scripts/generate_synthetic_dataset.py --config configs/dataset.yaml --count 100 --seed 20260826 && wc -l data/synthetic/manifest.jsonl'
```

`100`. 적으면 개인정보 스캔에 걸린 것이니 `privacy_scan_report.json`을 본다.

## 11. 게이트 3 — GPU Smoke Test. 여기서 17.5GB를 받는다

첫 실행에 20~40분. 네트워크 볼륨이면 더 걸릴 수 있다. `-s`로 출력을 보면서 돌린다.

```bash
cd /workspace/Qwen3_VL_PoC && /workspace/venv/bin/python -m pytest -q -m gpu -s
```

확인할 것:

- 첫 테스트가 GPU 이름과 용량을 찍고 통과 — VRAM·bf16 게이트
- `cpu_or_disk_offload is False` — **offload가 잡히면 실패다.** 조용히 넘어가지 않는다
- `[gpu] peak VRAM allocated` — 실측값. 배치 계획의 근거
- `[gpu] model load: ... ms` — 네트워크 볼륨의 체감 속도
- `[gpu] raw response` — 모델이 JSON을 내는지

OOM이 나도 자동으로 양자화하지 않는다. 로그를 보고 선택지를 정한다.

## 12. Web UI

Pod 터미널에서 띄운다. **`extraction-v3.txt`**여야 행(`[rows]`)이 동작한다. 첫 실행은
모델 로드 때문에 몇 분 걸린다.

> **주의:** v3로 띄운 화면에서 `[rows]` 없이 필드만 입력하면, 모델이 프롬프트대로
> `"rows": []`를 돌려주고 검증기가 이를 요청하지 않은 필드로 보아
> `schema_validation_failed`가 된다. 답이 맞아도 그렇다. 행이 필요 없는 문서는
> `--prompt prompts/extraction-v2.txt`로 띄운다. 해결 방향은 `README.md` Open
> questions에 있다.

```bash
cd /workspace/Qwen3_VL_PoC && /workspace/venv/bin/python -m src.cli web --config configs/model-8b.yaml --schema configs/schema.yaml --prompt prompts/extraction-v3.txt --input-config configs/input.yaml --web-config configs/web.yaml
```

**로컬 PC의 다른 터미널**에서 포트를 넘겨받는다. 이 창은 켜 둔다.

```bash
ssh -L 7860:127.0.0.1:7860 runpod-qwen
```

로컬 브라우저에서 `http://127.0.0.1:7860`.

## 13. 필드 지정

`[rows]` 위는 문서당 값 하나, 아래는 행마다 하나다. 타입을 안 적으면 문자열이다.

```
invoice_no
invoice_date
shipment_subtotal_usd: number
total_usd: number

[rows]
line_no
description
qty_shipped
unit_price_usd: number
total_amount_usd: number
```

`qty_shipped`를 문자열로 두는 이유는 `1 EA`처럼 단위가 붙어 오기 때문이다. number로
지정하면 타입 불일치로 검증에 걸린다.

**추가 지시**는 문서 고유의 애매한 점만 짧게 적는다. 길수록 필드별 정확도가 떨어진다.

```
합계는 마지막 페이지 하단에만 있습니다.
품목 행은 표 안에서만 읽으세요. 주의사항 블록은 행이 아닙니다.
```

처음엔 필드를 3~4개로 줄여 표가 제대로 읽히는지부터 확인하는 편이 원인 파악이 빠르다.

## 14. 비용

- 가동 중 GPU 시간당 과금. 작업이 끝나면 **Stop**한다.
- Stop 중에도 볼륨 유지비가 나간다(100GB 기준 월 $10 안팎).
- Stop하면 컨테이너 디스크가 지워지므로 `/workspace` 밖에 둔 것은 사라진다. 이 문서의
  절차는 전부 `/workspace` 아래에 두도록 되어 있다.
- 재시작 시 IP와 PORT가 바뀔 수 있다. `~/.ssh/config`를 갱신한다.

## 15. 실제 문서를 올리기 전에

업로드는 모델이 도는 기계, 즉 RunPod으로 전송된다. **외부 반출이 허용된 문서만** 올린다.
업로드본은 `.runtime/gradio-temp/`에 잠시 머물렀다 정리되며, `data/`나 `artifacts/`로
복사되지 않는다. 합성 데이터 결과는 실제 문서 정확도의 근거가 아니다.

---

## 문제 해결

| 증상 | 원인 | 조치 |
|---|---|---|
| Pod 배포 시 "no instances available" | 해당 GPU 물량 없음 | Filter 해제, Secure/Community 둘 다 확인, 동급 48GB 카드로 |
| Connect에 IP 있는 SSH 항목이 없음 | TCP 22 미노출 | Pod 재생성. 생성 후엔 못 바꿈 |
| 접속 시 암호를 물음 | 공개키 미등록, 또는 키 passphrase | Settings에 `.pub` 등록 후 Pod 재생성. 기존 Pod은 Web Terminal로 `~/.ssh/authorized_keys`에 추가 |
| `SSH 키 암호 입력` 프롬프트 | 개인키에 passphrase가 걸림 | 어디에도 저장되지 않음. 모르면 passphrase 없는 키를 새로 만든다 |
| `HF_HOME`이 비어 있음 | `~/.bashrc`만 읽음 | 5단계의 `.profile` 한 줄 |
| `externally-managed-environment` | PEP 668 | 7단계의 `--system-site-packages` venv |
| dry-run에 `torch-2.x`가 뜸 | venv가 시스템 torch를 못 봄 | venv를 지우고 `--system-site-packages`로 다시 |
| `git clone` 실패 | 저장소 비공개 | 6단계 tar 전송 |
| 배치가 lockfile 없다고 거부 | `requirements-runpod.lock.txt` 없음 | 8단계. Windows lockfile로 대체 불가 |
| 첫 CPU 테스트에 `1 skipped` | 데이터셋 없음 | 10단계 후 재실행 |
| `[rows]`를 썼는데 실행 거부 | 프롬프트에 `{{SCHEMA_ROWS_JSON}}` 없음 | `--prompt prompts/extraction-v3.txt` |
| 값은 맞는데 `schema_validation_failed`, `unexpected_fields: ["rows"]` | v3 프롬프트에 `[rows]` 없는 필드 목록 | 12단계 주의. 행이 없으면 v2로 띄운다 |
| `baseline --resume`이 `remove [...]`로 거부 | Resume에 `--config`·`--split` 등을 같이 넘김 | Resume은 Snapshot만 쓴다. `--run-id`와 `--resume`만 준다 |
| 웹 터미널에서 `cat >>`가 다음 명령을 삼킴 | 붙여넣기 실패 후 다음 줄이 입력됨 | `Ctrl+Shift+V` 또는 우클릭으로 붙여넣기. 붙여넣은 뒤 Enter, Ctrl+D |
