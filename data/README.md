# data/

Holds the fully synthetic dataset. Nothing in `synthetic/` is committed.

## Layout

```text
data/
├── README.md            committed
└── synthetic/           generated, git-ignored
    ├── images/
    ├── manifest.jsonl
    └── privacy_scan_report.json
```

`scripts/generate_synthetic_dataset.py` creates the contents of `synthetic/`.
A fresh clone holds only a `.gitkeep`; generate the dataset before running a
baseline (see the root `README.md`).

## Rules

- Only fully synthetic data belongs here. Real customer, employee or supplier
  documents must never be placed in this directory, including masked or
  pseudonymised copies.
- `manifest.jsonl` is the single source of truth for image paths, ground truth,
  split and generation metadata. There is no separate `ground_truth.jsonl`.
- Images and ground truth are produced together from one source record, with
  the seed, dataset version, generator version, privacy scan version and image
  SHA-256 recorded per record.
- Files that fail the privacy pattern scan are excluded from the manifest.
- Only a scanned dataset is transferred to RunPod.

The authoritative rules are in `SPEC.md` sections 4 and 5.
