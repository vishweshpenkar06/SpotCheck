# Sprint 2 — Baselines, contamination/leakage audit, robustness grid, detector v0, protocol freeze (indicative 7–9 days)
Master ref: §7.4, §7.6, §8 (E1–E3). Gate: **G2** — protocol freezes here.
Validation only; no test reads. **Headline clean benchmark = D2 (LeopardID102); D1 is clean for M0/M2 only** (M1/M3 pretrained on D1 → D1 numbers labelled `in-domain (pretraining-contaminated)`).

## Tasks (order matters)
### 2.1 Model interface, gallery search, embedding cache (`models/base.py`, `eval/search.py`)
- Protocol: `embed(list[PIL.Image]) -> np.ndarray [N,D]` L2-normalized; batch inference AMP/no-grad; `score(q, gallery)` for M0.
- Gallery search (NumPy; faiss optional): cosine; per-individual score = **max** over gallery images (+ top-2 mean variant stored in meta); gallery = `train` rows of split CSV; self-match excluded (same `image_id`); rank → top-3 candidates. Tie-break by identity id.
- Embedding cache: `data/interim/embeddings/{model}_{dataset}_{split}.parquet` keyed `row_id`.

### 2.2 M1 — MegaDescriptor-T-224 frozen (`models/frozen.py`)
- `timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", pretrained=True, num_classes=0)` `[VERIFY]` feature dim (expect 768); transforms: `Resize(224), ToTensor(), Normalize(0.5,0.5,0.5)` per model card; note generic-vs-card normalization deviation if any. Batch 32; embed D1 (256 crop cache) + D2 (full frame resized 224? full-frame control) for all rows; record VRAM/time.

### 2.3 M2 — DINOv2 ViT-S/14 frozen (`models/frozen.py`) — **clean D1 comparator**
- `timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True)`; `[VERIFY]` `img_size=224` accepted (fixed 518 config) vs native 518×518; use `timm.data.resolve_model_data_config` transforms; batch 8 if 518; record choice + VRAM. Embed D1 + D2 all rows.

### 2.4 E1/E2 — baseline metrics on validation (D1 + D2)
- Runs: M1, M2 on **D1 val** (crop cache 256) and **D2 val** (full frame, clean headline); closed top1/top5/balanced + open AUROC (top1, margin, softmax-T)/FPR@95TPR; viewpoint-stratified (D1 left/right/other) + per-viewpoint gallery-unrestricted as reference. Store `results/metrics/E1_E2_{model}_{dataset}_val.json` with `contaminated: true/false` meta (D1+M1/M3 → true; D2, M0, M2 → false).
- Interpret honestly: D1 M1 is an upper bound, not a clean score; D2 is what a new deployment-like individual test looks like (small: report n ids/queries + CI).

### 2.5 M0 — SIFT + RANSAC **pre-registered reduced protocol** (`models/sift.py`)
- OpenCV SIFT (nfeatures 2000), Lowe ratio 0.75, homography RANSAC inliers; similarity = normalized inlier count (document formula); 512 crop cache images.
- **Reduced protocol (fixed before running, logged in DEVIATIONS/freeze):** gallery = **one medoid per Known identity** (identity's pHash-medoid image, deterministic); query set = seeded stratified sample of val queries (e.g., up to 300 known + 150 unknown, stratified by identity; exact rule in config). Evaluate E1 M0 closed/open on this reduced protocol on D1 val (+ D2 val reduced if fast). **Never prune M0 candidates with M1 for open-set AUROC** (circular: candidate set from another model); if a pruned rerank variant is reported, label it "M0 rerank within M1 top-K — not a standalone open-set number".
- Cache SIFT descriptors to disk; time-box full run; report n + protocol in meta.

### 2.6 E2b — contamination + leakage audit (required)
- **Leakage inflation:** random `ClosedSetSplit(0.8)` vs grouped closed-set (our groups, known ids) on D1 with M1 and M2 → closed top-1 gap (shows why random split is optimistic; also near-duplicate cluster inspection). Save `E2b_leakage`.
- **Contamination gap:** M1 − M2 top-1 on D1 val vs M1 − M2 top-1 on D2 val (D1 clean for M2 only). Interpret: large M1 lead on D1 + smaller on D2 = pretraining contamination evidence. Save `results/metrics/E2b_audit.json` + short `results/eda/e2b_audit.md`.

### 2.7 E3 — robustness grid (validation; includes open-set AUROC under degradation)
- M1 + M2: D1 val (crop) and **D2 val (clean headline)**, all 9 transforms × severities 1–5 → 180 cells (2 models × 2 datasets × 45); M0 on reduced D1 protocol (45 cells, pruned/slow — if runtime explodes, evaluate M0 robustness on a documented subset: 3 transforms {ir_night, motion_blur, low_res, cctv_preset} × 3 severities). Cell files `results/metrics/E3_cells/{dataset}_{model}_{transform}_s{sev}.json` (resumable); aggregate `E3_robustness_summary.json` + figures `results/figures/robustness_*_val.png` (top-1 and AUROC vs severity, per transform/model/dataset).
- tmux + log; one GPU job at a time; meta records completed/expected cells.

### 2.8 RESULTS.md generator
- `scripts/make_report.py` (`make report`) from `results/metrics/*.json` → `docs/RESULTS.md` (master §17.4 template; missing = `NOT RUN`; validation-only watermark; contamination labels column). 

### 2.9 Protocol freeze
- `configs/degrade.yaml`, `configs/eval.yaml` (metrics defs, signals, threshold rule, calibration list, bootstrap settings, M0 reduced protocol), split CSVs + sha256, `results/metrics_definitions.md`; `docs/PROTOCOL_FREEZE.md` lists hashes; `git tag protocol-freeze-v1`. Post-freeze changes → numbered deviation + owner approval.

### 2.10 Detector v0 + live hitbox-on-file spike ("spike — not citable"; ≤1 day)
- YOLO v0: train `yolo11n.pt` ~15–20 epochs at 640 on **D1 identification `train` partition boxes only** (detector data prep from raw COCO JSON; no val/test images); imgsz 640, auto batch, AMP; val on `val_known` partition (not used for training). Export ONNX `[VERIFY]`.
- Synthetic smoke clip: build `results/demo/synthetic_clip.mp4` from D2 `No_ID` stills (pan/zoom animation, labelled synthetic; license CC BY-NC-SA — local demo only, never redistributed).
- `scripts/live_spike.py`: video file → detector throttled → server-side boxes (rectangle + corner ticks + label + FPS + timestamp) → MJPEG page → freeze → frozen M1 top-3 vs train gallery (placeholder τ). Evidence: `results/demo/spike_live.mp4`, `spike_live.png`, `results/metrics/spike_latency.json` (FPS, peak VRAM, ms/frame).
- Purpose: prove detector training + capture + drawing + MJPEG + freeze-identify + VRAM sharing early. Final detector comparison (YOLO11n vs YOLO26n) + metrics + full live UI = Sprint 5A/6. If overruns 1 day → stop, log, proceed.

## Gate G2 acceptance (`docs/sprint_reports/sprint_2.md`, `results/gates/g2.json`)
| # | Criterion | Evidence |
|---|---|---|
| G2.1 | E1 (M0 reduced) + E2 (M1,M2) validation JSONs for D1 + D2, schema-valid, contamination meta set | `results/metrics/E1_*.json`, `E2_*.json` |
| G2.2 | E2b audit: random-vs-grouped leakage inflation + M1−M2 contamination gap | `results/metrics/E2b_audit.json`, `results/eda/e2b_audit.md` |
| G2.3 | E3 grid complete for M1/M2 on D1+D2 val; M0 documented subset | `E3_cells/*`, `E3_robustness_summary.json`, figures |
| G2.4 | M0 reduced protocol pre-registered & logged | `docs/PROTOCOL_FREEZE.md`, `configs/eval.yaml` |
| G2.5 | First auto-generated RESULTS.md (val only, NOT RUN elsewhere, contamination labels) | `docs/RESULTS.md` |
| G2.6 | Protocol frozen with hashes | `docs/PROTOCOL_FREEZE.md`, tag `protocol-freeze-v1` |
| G2.7 | Detector v0 + synthetic clip + hitbox-on-file spike artifacts (or explicit skip note) | `results/demo/spike_live.*`, `results/metrics/spike_latency.json` |
| G2.8 | `make gate 2` exits 0; tag `gate-g2` | `results/gates/g2.json` |

Deviations logged at freeze: E1/E2/E3 validation-only (test numbers via final-eval later); D-002 contamination/selection policy; D-003 D1 licence conflict.
