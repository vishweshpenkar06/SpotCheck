# Fresh-clone reproduction guide

Data, checkpoints and derived embeddings are **not committed** (git-ignored; datasets/weights are never redistributed). This is the exact sequence
that was executed on the build machine (Nobara Linux, RTX 3050 4 GB, Python 3.12 via uv) to run everything from a clean checkout.

## 1. Environment
```bash
uv python install 3.12
make setup                 # uv venv --python 3.12 .venv && uv pip install -e ".[dev]"
make test                  # 64+ CPU/unit tests (real-data tests skip if data absent)
make lint                  # ruff + black --check
```
Pinned environment used for the results: `requirements.lock` (PyTorch 2.16.0+cu132, timm 1.0.32, ultralytics 8.4.271, wildlife-datasets 1.0.9, kornia 0.10.0, gradio 6.34.0, fastapi 0.170.9).

## 2. Data (free sources only)
```bash
make data                  # D1: LILA leopard.coco.tar.gz (~8.56 GB); D2: HF LeopardID102.zip (815 MB) → data/raw/
make data-verify           # data/manifests/MANIFEST.sha256 check
make eda                   # data/interim/leopards.parquet + results/eda/*
make crops                 # data/interim/crops256 + crops512 (D1 bbox crops + D2 full frames)
```

## 3. Splits, degradation, baselines, robustness
```bash
make splits                # data/splits/{D1,D2}_seed{42,43,44}.csv + sha256
make degrade-fig           # results/figures/degradation_examples.png + results/degrade_audit.md
make baselines CONFIG=configs/eval.yaml    # E1/E2 val (M1/M2 embeddings + preds cached)
make audit                 # E2b leakage/contamination audit
make robustness CONFIG=configs/eval.yaml   # E3 grid (resumable cells under results/metrics/E3_cells/)
```

## 4. Fine-tune M3 + calibrate + final eval
```bash
.venv/bin/python scripts/train.py --config configs/train/no_aug.yaml --epochs 8 --seed 42
.venv/bin/python scripts/train.py --config configs/train/degrade_aug.yaml --epochs 8 --seed 42
.venv/bin/python scripts/eval_m3.py --checkpoint checkpoints/m3_degrade_aug_seed42.pt --aug degrade_aug --seed 42 --datasets D1 D2
.venv/bin/python scripts/make_e4e5.py
make calibrate             # E6/E7/E8 on val → configs/calibration*.json
make final-eval CONFIG=configs/eval.yaml   # frozen test eval once + ledger + failures + D2 robustness subset
```
(`--epochs 8` was a session budget choice; configs declare 30 epochs / 3 seeds — see `DEVIATIONS.md` D-012.)

### E13 — train on Hugging Face LeopardID102 (clean) train split only
```bash
python scripts/train_d2.py --epochs 16 --patience 6 --seed 42          # → checkpoints/m3d2_seed42.pt, M3_M3D2_D2_val.json
python scripts/calibrate.py --models M1 M2 M3 M3D2 --datasets D1 D2 --deploy-model M3 --no-write-deploy
python scripts/final_eval_d2trained.py                                  # ledgered one-shot D2 test eval + RESULTS.md
```
HF data provenance and the HF search summary are in `docs/HF_DATASETS.md`.

## 5. Detector, viewpoint, E10, live evidence
```bash
make detector              # YOLO11n on D1 train-partition boxes → checkpoints/detector_v0_best.{pt,onnx} (copy to detector_best.*)
.venv/bin/python scripts/evaluate_pipeline_conditions.py --models M1 M2 --deploy-model <best> --write-deploy-calibration
.venv/bin/python scripts/viewpoint_eval.py --models M1 M2 [--train-classifier]
.venv/bin/python scripts/live_demo.py --http       # annotated clip + frozen result + real HTTP live-screen flow
```

## 6. Product layer
```bash
make api        # uvicorn spotcheck.api:app --host 127.0.0.1 --port 8000  (POST /identify, GET /live, ...)
make live       # same, open http://127.0.0.1:8000/live
make demo       # Gradio upload demo at http://127.0.0.1:7860
.venv/bin/python -m spotcheck.cli identify <image> --json
docker compose -f docker/compose.yaml up --build   # CPU API image; live screen runs natively (webcam)
```

## 7. Docs/report
```bash
make report     # docs/RESULTS.md from results/metrics/*.json
make verify     # numeric traceability + repo hygiene (must exit 0 at G7)
```

## Fresh-clone caveats
- Checkpoints (`checkpoints/detector_best.*`, `checkpoints/m3_*.pt`), `configs/calibration*.json`, `data/interim/` and split CSVs' source data
  are produced by the steps above or copied from the local artifacts (release asset); nothing large is committed.
- `make models` pre-fetches public HF weights (MegaDescriptor, DINOv2) and reports which local checkpoints/calibration files are present.
- A normal webcam cannot show a leopard; use the synthetic clip (`results/demo/synthetic_clip.mp4`, built from D2 `No_ID` stills) for live-screen demos on a file source.
