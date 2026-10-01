# data/

완전 합성 Dataset을 보관하는 디렉터리다. `synthetic/` 아래 내용은 commit하지 않는다.

## 구조

```text
data/
├── README.md            commit 대상
└── synthetic/           생성물, git-ignored
    ├── images/
    ├── manifest.jsonl
    └── privacy_scan_report.json
```

`synthetic/`의 내용은 `scripts/generate_synthetic_dataset.py`가 생성한다.
새로 clone한 저장소에는 `.gitkeep`만 있으므로 Baseline을 실행하기 전에 Dataset을
먼저 생성한다(루트 `README.md` 참고).

## 규칙

- 완전 합성 데이터만 둔다. 실제 고객·임직원·거래처 문서는 마스킹하거나
  가명처리한 사본을 포함해 어떤 형태로도 이 디렉터리에 두지 않는다.
- `manifest.jsonl`이 이미지 경로, Ground Truth, Split, 생성 Metadata의 단일
  정본이다. 별도 `ground_truth.jsonl`은 없다.
- 이미지와 Ground Truth는 하나의 Source Record에서 함께 생성하며, 레코드마다
  Seed, Dataset Version, Generator Version, Privacy Scan Version, 이미지
  SHA-256을 기록한다.
- 개인정보 패턴 검사에 실패한 파일은 Manifest에서 제외한다.
- 검사를 통과한 Dataset만 RunPod으로 전송한다.

정본 규칙은 `SPEC.md` 4절과 5절을 따른다.
