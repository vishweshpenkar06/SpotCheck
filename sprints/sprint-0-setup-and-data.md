# Sprint 0 — Setup, hardware, data, EDA (indicative 3–4 days; no deadline)
Master ref: §4, §5, §6, §15. Experiments: **E0**. Gate: **G0**.

Outcome: reproducible repo skeleton, verified environment, D1 + D2 downloaded + counted from raw files, unified parquet, crop cache scaffold, EDA + E0 report, licenses/ledger, E2b contamination audit note. Nothing trained yet.

## Tasks
### 0.1 Repo skeleton + governance (commit 1)
- `git init -b main` (local only — no remote, no push without STOP).
- `.gitignore` (data/raw, data/interim, checkpoints, .venv, `*.pt`, `*.onnx`, outputs/, .env, runs), `LICENSE` (**AGPL-3.0** full text), `THIRD_PARTY_NOTICES.md` (wildlife-datasets AGPL-3.0, ultralytics AGPL-3.0, timm Apache-2.0, kornia Apache-2.0, MegaDescriptor CC BY-NC 4.0, DINOv2 licence `[VERIFY]`, D1 CDLA vs CC BY-NC-ND 2.0 discrepancy, D2 CC BY-NC-SA 4.0, PyTorch BSD, FastAPI MIT, Gradio `[VERIFY]`, OpenCV Apache-2.0), `pyproject.toml`, `uv.lock`, `Makefile`, `.pre-commit-config.yaml` (ruff, black, secret scan gitleaks/detect-secrets, fast tests), `.github/workflows/ci.yml` (lint + CPU tests + pip-audit).
- `docs/` stubs: `HARDWARE.md, DATA_SETUP.md, DEVIATIONS.md, EXPERIMENT_LOG.md, VERIFY_LOG.md, PROGRESS.md, DEPENDENCY_LICENSES.md, DATA_LICENSES.md`; `docs/sprint_reports/`; `results/{eda,metrics,figures,logs,demo,gates,failures}/`; `data/manifests/`; `scripts/`; `src/spotcheck/`; `tests/`.
- `Makefile` target skeleton per `01-agent-runbook.md` §10 (setup, test, lint, data, eda, gate, verify, models).

### 0.2 Environment + hardware (commit 2)
- `uv python install 3.12`; `uv venv --python 3.12 .venv`; PyTorch CUDA wheel compatible with driver 595 (max CUDA 13.2) — `[VERIFY]` correct index URL; core deps: torch, torchvision, timm, ultralytics, wildlife-datasets, huggingface_hub, numpy, pandas, pyarrow, scikit-learn, opencv-python, pillow, matplotlib, pyyaml, tqdm, fastapi, uvicorn, pydantic, gradio, pytest, ruff, black, pre-commit, kornia, imagehash/perceptual hash lib (or implement dHash/pHash with OpenCV), onnxruntime (`[VERIFY]`).
- `[VERIFY]` `torch.cuda.is_available()`, device name, total memory → `docs/HARDWARE.md` with nvidia-smi summary (4096 MiB, driver 595.104.02).
- `[VERIFY]` tool availability: `docker --version` + daemon reachable; `ls /dev/video*`; `ffmpeg`; record in HARDWARE.md (if missing → note + owner checklist; do not install system packages).
- `[VERIFY]` library APIs → VERIFY_LOG: wildlife_datasets version (1.0.9), `LeopardID2022`/`LeopardID102` classes import, split classes import, timm version + MegaDescriptor-T-224 load (embedding dim, `num_classes=0`), DINOv2 `vit_small_patch14_dinov2.lvd142m` (img_size=224 accepted? input size), ultralytics version + model names (yolo11n.pt, yolo26n.pt), kornia LightGlue/LoFTR import + weights availability, onnxruntime providers.

### 0.3 Data D1 — LeopardID2022 (commit 3)
- Download raw archive (`wildlife-datasets` `datasets.LeopardID2022.get_data('data/raw/LeopardID2022')` or direct Azure URL `https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/leopard.coco.tar.gz`; GCP/AWS mirrors as fallback). Extract so `data/raw/LeopardID2022/leopard.coco/annotations/instances_train2022.json` + `leopard.coco/images/train2022/` exist.
- Build catalogue directly from the COCO JSON (source of truth; do not rely on loader's re-indexed `image_id`): parse `images` (6,795), `annotations` (6,825), `categories` (1: leopard), `licenses`; produce per-annotation rows with `path`, COCO `image_id`, `ann_id`, `identity` (`name`), `bbox [x,y,w,h]`, `viewpoint` (`viewpoint`), `date_captured` (expected all `None`), width/height.
- Verify + record in `results/eda/data_profile.json`: images 6,795; annotations 6,825; identities 430 known + `"____"` (19 annotations, all on frames that also have a known animal) → 19 unknown rows dropped from identity splits; multi-annotation images 30 (11 known–known: 10 distinct pairs + 1 same-id duplicate; 19 known+unknown); dates non-null = 0 (expected); viewpoint counts (left 2,283, right 2,219, back 1,043, front 902, down 200, null 178); ≥3-sighting ids 298 (55 exactly 3), <3 ids 132; known annotations 6,806; top-10 ids ≈ 39% of annotations; unreadable/corrupt images list.
- **Licence discrepancy (D-003):** LILA page says CDLA-Permissive-1.0; COCO JSON `licenses` says **CC BY-NC-ND 2.0**. Record both in `DATA_LICENSES.md`; conservative rule: research use only, never redistribute images/crops/degraded copies; no public image hosting.
- Also cross-check with `wildlife-datasets` loader `LeopardID2022(...).df` shape/columns (expected 6,825 rows, columns `image_id, identity, path, bbox, date, segmentation, orientation, species`), log differences (loader image_id is row index; orientation vs viewpoint).

### 0.4 Data D2 — LeopardID102 (commit 4)
- `datasets.LeopardID102.get_data('data/raw/LeopardID102')` (HF `hf_hub_download` of `LeopardID102.zip` 815 MB) → load `ds.df`.
- Verify + record: 865 images = 717 labeled + 148 `No_ID` (→ `"unknown"`); **labeled identity folders: 101 (paper says 102 — record actual vs claim)**; ids ≥3 images: 72 (62 ≥4); total rows vs HF viewer 866 (record); columns expected `image_id, identity, path, date, species, camera, time_split`; time_split counts + ids with zero test rows (expected 34/101); date parse coverage (expected 19 undated, all No_ID); camera count (~105); no bbox / no viewpoint.
- HF repo license CC BY-NC-SA 4.0 + DOI 10.57967/hf/9288 → DATA_LICENSES.

### 0.5 Manifests + licenses + contamination audit (commit 5)
- `data/manifests/MANIFEST.sha256` (committed): sha256 of raw archives + annotation JSON + sorted image index (count, size); `make data-verify` recomputes; missing raw data → test skip marker.
- `DATA_LICENSES.md`: D1 (both license statements, URLs, attribution/citation: Botswana Predator Conservation Trust / WildMe 2022), D2 (CC BY-NC-SA 4.0, DOI), MegaDescriptor (CC BY-NC 4.0), DINOv2 (record actual), YOLO/ultralytics (AGPL-3.0), wildlife-datasets (AGPL-3.0), kornia, etc.; `DEPENDENCY_LICENSES.md` generated from installed packages.
- `results/eda/contamination_audit.json` + note in VERIFY_LOG: record verified facts (combined_all.csv: 5,373 L2022 rows, 430 ids; 0 L102 rows) with source URL + date; implications (D1 contaminated for M1/M3; D2 clean headline; M0/M2 clean on D1) and link to D-002.
- `docs/DATA_SETUP.md`: exact commands, disk usage, fallbacks.

### 0.6 Unified dataframe + crop cache + EDA (commit 6)
- `src/spotcheck/data/loaders.py` + `unify.py` → `data/interim/leopards.parquet` with: `row_id` (unique: dataset + ann_id / image), `image_id` (stable file key: relative path, unique per raw image file; 30 D1 images have 2 rows), `path`, `identity`, `viewpoint` (D1 `viewpoint`; D2 null), `bbox` ([x,y,w,h], D2 null), `timestamp` (D1 null always; D2 parsed date where present), `source_dataset`, `is_unlabeled` (identity == `"unknown"`), `width`, `height`, `day_night_guess`, `camera` (D2 only).
- Corruption check: try opening every image; drop unreadable from identity use and log to `results/eda/corrupt_files.json` (do not delete raw).
- **Crop cache:** `scripts/build_crop_cache.py` → D1 bbox crops (+10% margin) at 256 px (CNN) and 512 px (SIFT/M4) under `data/interim/crops256/` + `crops512/` (paths + manifest JSON); D2 full frames resized 256/512 (animal small). Runtime estimate recorded; avoids decoding 2,400 px JPEGs during training.
- `scripts/eda.py` → `results/eda/`: `data_counts.json`, figures (`images_per_individual_hist.png` log, `resolution_dist.png`, `viewpoint_dist.png`, `day_night_dist.png`, `d2_time_split_dist.png`, `d2_cameras.png`, `sample_grid_d1.png` with bboxes, `sample_grid_d2.png`), `e0_report.md` (numbers copied from JSON).
- Tests (`tests/test_data.py`): unified schema; D1 6,795 unique image_ids / 6,825 rows; 430 known ids; 19 `"____"` rows flagged `is_unlabeled`; all D1 timestamps null; D2 865 images / 717 labeled / 148 unlabeled / 101 labeled folders / 72 ids ≥3; no `No_ID` in labeled set; manifest verify; crop cache spot-check (shape 256).

## Gate G0 acceptance (`docs/sprint_reports/sprint_0.md` + `results/gates/g0.json`, `make gate 0`)
| # | Criterion | Evidence |
|---|---|---|
| G0.1 | `make setup && make test && make lint` pass in clean venv | `results/logs/g0_setup.log`, test count |
| G0.2 | GPU/PyTorch + tools verified; hardware recorded | `docs/HARDWARE.md`, `VERIFY_LOG.md` |
| G0.3 | D1 raw verified: 6,795/6,825/430 known/19 unknown/0 dates/viewpoint counts as expected or deviation (D-003 licence conflict logged) | `results/eda/data_counts.json`, `data_profile.json`, VERIFY_LOG |
| G0.4 | D2 verified: 865 = 717+148, 101 labeled folders (vs 102 claim), 72 ids ≥3, time_split counts or deviation | `results/eda/data_counts.json` |
| G0.5 | Contamination audit recorded | `results/eda/contamination_audit.json` |
| G0.6 | Unified parquet loads <1 min; crop caches built | `data/interim/leopards.parquet`, `crops256/512`, tests |
| G0.7 | EDA outputs + report; licenses, notices, manifest present; no data/checkpoints tracked | `results/eda/*`, `DATA_LICENSES.md`, `THIRD_PARTY_NOTICES.md`, `LICENSE`, `git ls-files` |
| G0.8 | `make gate 0` exits 0; tag `gate-g0` | `results/gates/g0.json` |

## STOP conditions
Download needs owner login/ToS/payment → STOP with exact step. Counts unreconcilable with raw JSON → deviation; if identity data affected, STOP before Sprint 1.
