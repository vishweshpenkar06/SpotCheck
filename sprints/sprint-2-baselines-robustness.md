# Sprint 2 — Frozen baselines + robustness grid + protocol freeze (indicative 5–6 days)
Master ref: §7.4, §7.6, §8 (E1–E3). Gate: **G2** — protocol freezes here.
Test-set policy: **validation only** in this sprint. Test numbers come later from `make final-eval`.

## Tasks
### 2.1 Model interface + gallery search (`models/base.py`, `eval/search.py`)
- Protocol: `embed(images: list[PIL.Image]) -> np.ndarray [N,D]` L2-normalized; `score(query, gallery)` for M0. Batch inference helper with AMP/no-grad, config batch size.
- Gallery search (NumPy; faiss optional): cosine similarity query × gallery embeddings; per-individual score = **max** over that individual's gallery images (+ mean of top-2 variant computed and stored in meta). Rank individuals → top-3 candidates. Search chooses gallery = `train` partition of the split CSV.

### 2.2 M1 — MegaDescriptor-T-224 frozen (`models/frozen.py`)
- `timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", pretrained=True, num_classes=0)` `[VERIFY]` works / feature dim (expect 768); preprocessing per model card: `Resize(224)`, `ToTensor()`, `Normalize(0.5,0.5,0.5)`; log any deviation from wildlife-tools generic example in DEVIATIONS.
- Extract embeddings for all D1 + D2 rows once → cache `data/interim/embeddings/m1_megadesc_{D1,D2}.parquet` (keyed row_id; batch 32 on 4 GB; one-time ~minutes).

### 2.3 M2 — DINOv2 ViT-S/14 frozen (`models/frozen.py`)
- `timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True)` `[VERIFY]` whether `img_size=224` is accepted (dynamic pos-embed) vs native 518×518; use `timm.data.resolve_model_data_config(model)` preprocessing (ImageNet mean/std); batch 8 if 518 on 4 GB. Record choice + VRAM in VERIFY_LOG/DEVIATIONS. Cache embeddings same as M1.

### 2.4 M0 — SIFT + RANSAC baseline (`models/sift.py`)
- OpenCV `SIFT_create(nfeatures≈2000)`; BFMatcher knn + Lowe ratio 0.75; homography RANSAC; similarity = inlier count normalized (document formula).
- Runtime control: prune candidate gallery images via M1 top-K per query (K=10 identities × top-3 gallery images each, config), cap image max dim 800; if still slow, evaluate M0 on a seeded validation subset and state it in meta (`pruning`, `k`, `subset`). Never silently subsample test; val-only here.
- Implement `score` so M0 can plug into the same harness (embedding-free path).

### 2.5 Experiments on validation
- **E1 (M0):** closed-set top1/top5/balanced + open-set AUROC (3 signals)/FPR@95TPR on D1 val; D2 val if time.
- **E2 (M1, M2):** same metrics on D1 val; D2 val.
- Each run → `results/metrics/E{1,2}_{model}_val.json` (schema §6 runbook). No test reads.

### 2.6 E3 — robustness grid (validation)
- M1/M2 first (fast), then M0 pruned. Every model × 9 transforms × severities 1–5 on D1 val queries (gallery clean). Cell-level resumable JSON: `results/metrics/E3_cells/{model}_{transform}_s{sev}.json`; aggregated `results/metrics/E3_robustness_summary.json` + `results/figures/robustness_*.png` (top-1 vs severity per transform/model; open-set AUROC vs severity).
- Job in tmux with log `results/logs/E3_*.log`; server/GPU single job rule.
- Meta of each cell records expected vs completed cells, pruning notes.

### 2.7 RESULTS.md generator
- `scripts/make_report.py` (`make report`) reads `results/metrics/*.json` → writes `docs/RESULTS.md` using master §17.4 template; missing = `NOT RUN` literal; includes val tables for E1/E2/E3 and notes which numbers are validation-only.

### 2.8 Protocol freeze
- Files frozen: `configs/degrade.yaml`, `configs/eval.yaml` (metric definitions, confidence signals list, bootstrap config), split CSVs + sha256, `results/metrics_definitions.md`; `docs/PROTOCOL_FREEZE.md` lists hashes; `git tag protocol-freeze-v1`. Any later change → numbered deviation + owner approval.

### 2.9 Post-G2 de-risk spike (timebox ≤ 1 day; "spike — not citable")
- Quick detector fine-tune on D1 **train** rows only (grouped split, no val/test image use): `yolo11n.pt` (or `yolo26n.pt` — test both, pick on detector val mAP) 640, ~15–20 epochs; export ONNX `[VERIFY]` CPU/GPU.
- Minimal `scripts/live_spike.py`: video file/webcam → detector on every Nth frame → server-side boxes/label/FPS → MJPEG page; Freeze button → frozen M1 embeddings vs D1 train gallery (placeholder τ) → top-3 display. Evidence: `results/demo/spike_live.mp4`, `results/demo/spike_live.png`, FPS/VRAM in `results/metrics/spike_latency.json`.
- Purpose: prove detector training + capture + MJPEG + freeze-identify + VRAM sharing before Sprints 3–4. Not a reported experiment; final detector/live screen are Sprint 5A/6. If it overruns 1 day → stop, log, proceed.

## Gate G2 acceptance (`docs/sprint_reports/sprint_2.md`, `results/gates/g2.json`)
| # | Criterion | Evidence |
|---|---|---|
| G2.1 | E1 (M0) + E2 (M1,M2) validation JSONs exist for every model, schema-valid | `results/metrics/E1_*.json`, `E2_*.json` |
| G2.2 | E3 robustness grid complete: 3 models × 9 transforms × 5 severities (or documented M0 pruning) | `results/metrics/E3_cells/*.json`, `E3_robustness_summary.json`, figures |
| G2.3 | First auto-generated RESULTS.md (val numbers, NOT RUN for rest) | `docs/RESULTS.md` |
| G2.4 | Protocol frozen with hashes | `docs/PROTOCOL_FREEZE.md`, tag `protocol-freeze-v1` |
| G2.5 | Spike artifacts exist (or explicit skip note with reason) | `results/demo/spike_live.*`, `results/metrics/spike_latency.json` |
| G2.6 | `make gate 2` exits 0; tag `gate-g2` | `results/gates/g2.json` |

Deviation to log: E1/E2 run on validation only (master §8 wording said val/test) — final test numbers produced in Sprint 4 `make final-eval`.
