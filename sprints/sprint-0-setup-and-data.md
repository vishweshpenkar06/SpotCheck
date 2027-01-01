# Sprint 0 — Setup, hardware, data, EDA (indicative 2–3 days; no deadline)
Master ref: §4, §5, §6, §15. Experiments: **E0**. Gate: **G0**.

Outcome: a reproducible repo skeleton, verified environment, D1 + D2 downloaded and counted, unified dataframe, EDA + report, licenses/ledger, evidence that the repo is licence-clean and CI-ready. Nothing trained yet.

## Preconditions
- Owner decisions locked (see `00-analysis-verified-facts.md` §6). Agent proceeds autonomously; no daily human tasks.

## Tasks
### 0.1 Repo skeleton + governance (commit 1)
- `git init -b main` (local only — do NOT add a remote or push without STOP).
- Files: `.gitignore` (data/raw, data/interim, checkpoints, .venv, `*.pt`, `outputs/`, `.env`, runs, secrets), `LICENSE` (**AGPL-3.0** full text — v2 decision), `THIRD_PARTY_NOTICES.md` (wildlife-datasets AGPL-3.0, ultralytics AGPL-3.0, timm Apache-2.0, kornia Apache-2.0, MegaDescriptor CC BY-NC 4.0, DINOv2 licence note, D1 CDLA-Permissive-1.0, D2 CC BY-NC-SA 4.0, PyTorch BSD, FastAPI MIT, Gradio licence [VERIFY], OpenCV Apache-2.0, faiss optional), `pyproject.toml`, `uv.lock` (or `requirements.txt` pinned), `Makefile`, `.pre-commit-config.yaml` (ruff, black, secret scan, fast tests), `.github/workflows/ci.yml` (lint + CPU tests + pip-audit).
- `docs/` stubs: `HARDWARE.md, DATA_SETUP.md, DEVIATIONS.md, EXPERIMENT_LOG.md, VERIFY_LOG.md, PROGRESS.md, DEPENDENCY_LICENSES.md, DATA_LICENSES.md`; `docs/sprint_reports/`; `results/{eda,metrics,figures,logs,demo,gates}/`; `scripts/`; `src/spotcheck/`; `tests/`.
- `Makefile` targets per `01-agent-runbook.md` §10 (skeleton: setup, test, lint, data, eda, gate, verify).

### 0.2 Environment + hardware (commit 2)
- `uv python install 3.12`; `uv venv --python 3.12 .venv`; install PyTorch CUDA wheel compatible with driver 595 (max CUDA 13.2) — `[VERIFY]` correct cuXX index URL at install; install pinned core deps: `torch torchvision timm ultralytics wildlife-datasets huggingface_hub numpy pandas scikit-learn opencv-python pillow matplotlib pyyaml tqdm fastapi uvicorn pydantic gradio pytest ruff black pre-commit kornia` (faiss optional; `python-telegram-bot` deferred).
- `[VERIFY]` `import torch; torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)` and `torch.cuda.get_device_properties(0).total_memory` → record in `docs/HARDWARE.md` with `nvidia-smi` summary (4096 MiB, driver 595.104.02).
- `[VERIFY]` tool availability: `docker --version` + daemon reachable? `ls /dev/video*` webcam present? `ffmpeg`? record in HARDWARE.md; if docker/webcam absent → note in PROGRESS and owner checklist (do not install system packages without STOP).
- `[VERIFY]` library APIs (write outcome to VERIFY_LOG): `wildlife_datasets.__version__` (expect 1.0.9), class imports for LeopardID2022/LeopardID102, split class imports, `timm` version, `ultralytics` version + available model names (yolo11n.pt / yolo26n.pt), kornia LightGlue/LoFTR import.

### 0.3 Data D1 — LeopardID2022 (commit 3)
- `[VERIFY]` loader call: `datasets.LeopardID2022.get_data('data/raw/LeopardID2022')` then `ds = datasets.LeopardID2022('data/raw/LeopardID2022')`; `df = ds.df`.
- Fallback if loader fails: download `https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/leopard.coco.tar.gz` (or GCP/AWS mirrors), extract under `data/raw/LeopardID2022/` so that `leopard.coco/annotations/instances_train2022.json` + `leopard.coco/images/train2022/` exist; document steps in DATA_SETUP.md.
- Verify actual df columns + record in VERIFY_LOG: expected `image_id, identity, path, bbox, date, segmentation, orientation, species` (per loader source). Count: unique `image_id` images (expect 6,795), rows/sightings (expect ~6,805), identities excluding `"unknown"` (expect 430), rows with identity `"unknown"` (count), multi-sighting images (image_id with >1 row), `date` non-null count + sample format/granularity (date-only vs datetime — decides burst logic), `orientation` values, bbox format `[x,y,w,h]`, corrupted/missing files.
- Any mismatch vs dataset page → record deviation D-001, investigate before proceeding.

### 0.4 Data D2 — LeopardID102 (commit 4)
- `datasets.LeopardID102.get_data('data/raw/LeopardID102')` (uses `huggingface_hub.hf_hub_download`; free account token already cached) → load `ds.df`.
- Verify: labeled rows 717 / identities 102 / `"unknown"` rows 148 (`No_ID` folder); total rows (HF shows 866 vs reported 865 — record actual); columns expected `image_id, identity, path, date, species, camera, time_split`; `time_split` value counts; `date` parse coverage; camera count (~105). No bbox/viewpoint (expected).
- HF repo license recorded: CC BY-NC-SA 4.0.

### 0.5 Manifests + licenses (commit 5)
- `data/manifests/MANIFEST.sha256` (committed): sha256 of raw archives + annotation JSONs + sorted image list with sizes; `make data-verify` recomputes and compares.
- Fill `DATA_LICENSES.md` (name, URL, version/date accessed, license text/link, use restrictions, attribution/citation) for D1, D2, MegaDescriptor, DINOv2, YOLO weights, wildlife-datasets; `DEPENDENCY_LICENSES.md` filled from installed `pip list` metadata; `docs/DATA_SETUP.md` exact reproducible commands and disk usage.

### 0.6 Unified dataframe + EDA (commit 6)
- `src/spotcheck/data/loaders.py` + `unify.py`: build `data/interim/leopards.parquet` with columns per `02-architecture-and-layout.md` §3: `image_id, path, identity, viewpoint, bbox, timestamp, source_dataset, is_unlabeled, width, height, day_night_guess, camera` + `row_id`. Nulls where the dataset lacks a field; nothing invented. `is_unlabeled=True` where identity == `"unknown"` (never counted as a known identity, never used as open-set unknown GT).
- Corruption check: try opening every image (header/verify), drop unreadable, list in `results/eda/corrupt_files.json`.
- `scripts/eda.py` → `results/eda/`:
  - `data_counts.json` (per dataset: images, rows, identities, unknown rows, multi-sighting images, date coverage, viewpoint counts, time_split counts, duplicate path/image checks, min/median/max images per identity, #ids with <3 images, day/night heuristic counts).
  - figures: `images_per_individual_hist.png` (log), `resolution_dist.png`, `viewpoint_dist.png` (D1), `day_night_dist.png`, `d2_time_split_dist.png`, `d2_cameras.png`, `sample_grid_d1.png` + `sample_grid_d2.png` (25 random with identity label; D1 also bbox drawn), `degradation_placeholder` not here.
  - `e0_report.md` — numbers copied from JSON, 5 hardest-things observation placeholder for owner.
- Tests (`tests/test_data.py`): unified schema; row counts equal loader counts after corrupt-drop; `is_unlabeled` never labeled identity; no `NaN` identity in labeled rows; manifest verifier handles missing data with skip marker for CI (CPU CI uses tiny synthetic fixtures, not real data).

### 0.7 Optional timeboxed live-plumbing spike (≤1 h, NOT citable) — commit 7
- Only if time remains after G0 criteria: `scripts/live_spike.py` — webcam/video → YOLO-World/YOLOE open-vocab prompt "leopard" (or any pretrained detector) → OpenCV boxes+FPS → save `results/demo/spike_live.mp4`. Purpose: prove capture→GPU→draw plumbing early. Explicitly **not** the detector and **not** reportable as a result; log observation in PROGRESS. Skip if model download or webcam unavailable.

## Gate G0 acceptance (evidence table in `docs/sprint_reports/sprint_0.md` + `results/gates/g0.json`)
| # | Criterion | Evidence |
|---|---|---|
| G0.1 | `make setup && make test && make lint` pass in clean venv | terminal log saved `results/logs/g0_setup.log`; test count |
| G0.2 | GPU/PyTorch verified + hardware recorded | `docs/HARDWARE.md` (nvidia-smi, torch cuda, VRAM, disk, docker/webcam status) |
| G0.3 | D1 verified: counts 6,795 images / 430 ids / unknown rows / columns as expected or deviation logged | `results/eda/data_counts.json`, `VERIFY_LOG.md` |
| G0.4 | D2 verified: 717/102 + 148 unlabeled, time_split present or deviation logged | `results/eda/data_counts.json`, `VERIFY_LOG.md` |
| G0.5 | Unified parquet loads <1 min and validates | `data/interim/leopards.parquet`, `tests/test_data.py` |
| G0.6 | EDA outputs + report exist | `results/eda/*` |
| G0.7 | Licenses + notices + manifest present; AGPL LICENSE committed; no data/checkpoints tracked | `DATA_LICENSES.md`, `DEPENDENCY_LICENSES.md`, `THIRD_PARTY_NOTICES.md`, `LICENSE`, `git ls-files` |

## STOP conditions
- Download requires owner login/ToS/payment → STOP with exact step.
- Counts cannot be reconciled with page → record deviation; if it affects identity data, STOP before Sprint 1 splits.
- `make gate 0` must exit 0 and `git tag gate-g0`.
