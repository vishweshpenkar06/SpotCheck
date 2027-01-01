# Sprint 0 — Setup, data, EDA — Gate G0 report (2027-01-01)

**Gate verdict: PASS** (`results/gates/g0.json`).

## What was done
- Repo skeleton (src layout, scripts, tests, configs, app, docker, CI workflow), AGPL-3.0 `LICENSE`, `THIRD_PARTY_NOTICES.md`, `DATA_LICENSES.md`, `pyproject.toml`, `requirements.lock` (171 pinned packages), `Makefile` (all targets), `.pre-commit-config.yaml`.
- `.venv` created with uv-managed CPython 3.12.16; dependencies installed including PyTorch 2.16.0+cu132 (CUDA available on RTX 3050 Laptop, 3,770 MiB usable), timm 1.0.32, ultralytics 8.4.271, wildlife-datasets 1.0.9, kornia 0.10.0, fastapi 0.170.9, gradio 6.34.0.
- D1 LeopardID2022 downloaded (8,564,957,581 B tar.gz; Azure blob; 16-connection resumable range download) and extracted (6,795 images + COCO JSON 30.7 MB).
- D2 LeopardID102 downloaded from Hugging Face (814,786,651 B zip) and extracted (865 images).
- `docs/HARDWARE.md`, `docs/DATA_SETUP.md`, `docs/VERIFY_LOG.md`, `docs/DEVIATIONS.md`, `docs/DEPENDENCY_LICENSES.md` (172 packages), `data/manifests/MANIFEST.sha256` (archives + COCO JSON + image index digests).
- `data/interim/leopards.parquet` (7,690 rows; 0 unreadable) with unified schema; crop caches `crops256/` and `crops512/` (7,690 each, 0 failed).
- `results/eda/`: `data_counts.json`, `data_profile.json`, `e0_report.md`, `contamination_audit.json`, `corrupt_files.json`, figures (sample grids, histograms, viewpoint, day/night, D2 time-split, cameras).

## Key numbers (from files)
- D1: 6,795 images / 6,825 annotations / 430 known identities / 19 `"____"` (all on known-annotated frames) / 0 timestamps / viewpoints left 2,283 · right 2,219 · back 1,043 · front 902 · down 200 · null 178 / 30 double-annotated images (11 known–known, 19 known+unknown) / ids ≥3 images: 298 (55 exactly 3); <3: 132; top-10 ids = 39.0% of annotations.
- D2: 865 images = 717 labeled + 148 `No_ID`; 101 labeled folders (paper claims 102); ids ≥3: 72 (62 ≥4); time_split train 555 / test 162 / none 148; 91 camera prefixes.
- Contamination: MegaDescriptor pretraining metadata `combined_all.csv` contains 5,373 D1 rows covering all 430 ids; 0 LeopardID102 rows → D1 contaminated for M1/M3 (D-002).
- Licence conflict D1: LILA page CDLA-Permissive-1.0 vs COCO JSON CC BY-NC-ND 2.0 (D-003) → conservative research-only, no redistribution.

## Deviations added
D-009? see `docs/DEVIATIONS.md` (existing D-001..D-009 from replan v2; no new protocol deviations).

## Not done / limits
- Kaggle / CzechLynx not used (deferred Q4).
- D2 camera count from filename prefix is 91 vs paper's 105 cameras (camera–location naming difference; documented).

## Gate G0 evidence
`results/gates/g0.json` — 10/10 criteria PASS (governance files, hardware docs, parquet, D1/D2 profiles, contamination audit, EDA figures, crop caches, manifest verify, 64 tests pass).
