# SpotCheck — open-set leopard re-identification with calibrated "I don't know" and a live hitbox screen

**SpotCheck** takes an image (or a live frame from a camera you control) of a leopard and proposes the top-3 candidate
individuals with calibrated confidence — or **`UNKNOWN`** when the evidence is not strong enough — together with a
spot-match view and a real-time detection hitbox screen. It is a **research prototype** that assists expert review and is
**not for enforcement decisions** (`docs/ETHICS_AND_LIMITS.md`).

*Research prototype. Assists expert review. Not for enforcement decisions.*

> **Contamination note (important):** MegaDescriptor-T-224 was pretrained on LeopardID2022 (verified: 5,373 rows covering
> all 430 identities). D1 results for M1/M3 are therefore **in-domain (pretraining-contaminated)**; **LeopardID102 (D2) is
> the clean headline benchmark** (717 labelled frames / 101 identity folders — small, so numbers are modest and reported
> with identity-cluster bootstrap CIs). D1 is clean for M0 and M2 (DINOv2). No Mumbai/CCTV data was used for identity
> evaluation; CCTV conditions are simulated with a deterministic degradation module.

## What is new (accurate wording)
Individual animal re-identification methods already exist (HotSpotter, MegaDescriptor, WildFusion, …); we do **not** claim a
new architecture. Contributions: (1) rigorous open-set evaluation with calibrated abstention on leopards, including a
leakage/contamination audit showing random splits inflate top-1 by **+13.1 pts (M1)** and **+24.5 pts (M2)**; (2) a systematic
robustness study under 9 CCTV-like degradations × 5 severities; (3) an explainable spot-match view; (4) a complete, reproducible
open-source pipeline with API, Gradio upload demo and a live CCTV-style screen.

## Quick start
```bash
# 1. env (uv, Python 3.12, CUDA PyTorch)
make setup && make test && make lint

# 2. data (free sources only; ~8.6 GB D1 from LILA + 815 MB D2 from Hugging Face; nothing redistributed)
make data && make data-verify && make eda && make crops && make splits

# 3. models / experiments
make models                                   # pre-fetch MegaDescriptor + DINOv2 HF weights, report local checkpoints
make baselines CONFIG=configs/eval.yaml       # E1/E2 validation
make audit                                    # E2b leakage + contamination audit
make robustness CONFIG=configs/eval.yaml      # E3 validation grid (full grid intended; see DEVIATIONS for budget subset)
python scripts/train.py --config configs/train/no_aug.yaml --epochs 8 --seed 42
python scripts/train.py --config configs/train/degrade_aug.yaml --epochs 8 --seed 42
python scripts/eval_m3.py --checkpoint checkpoints/m3_degrade_aug_seed42.pt --aug degrade_aug --seed 42 --datasets D1 D2
python scripts/eval_m3.py --checkpoint checkpoints/m3_no_aug_seed42.pt --aug no_aug --seed 42 --datasets D1 D2
python scripts/make_e4e5.py
make calibrate                                # E6/E7/E8 on validation → configs/calibration*.json
make final-eval CONFIG=configs/eval.yaml      # frozen test eval ONCE + ledger + failure analysis + D2 robustness subset
make report && make verify

# 4. demos (needs local data/checkpoints/calibration; see docs/FRESH_CLONE.md)
make api      # http://127.0.0.1:8000  (POST /identify, GET /live, GET /health, GET /version)
make live     # live CCTV screen: http://127.0.0.1:8000/live  (webcam / video file / own RTSP stream)
make demo     # Gradio upload demo: http://127.0.0.1:7860
python -m spotcheck.cli identify path/to/image.jpg --json
docker compose -f docker/compose.yaml up --build      # CPU API image (live screen runs natively — needs host camera)
```

## Results (from `results/`; full tables in `docs/RESULTS.md`)

### Validation baselines (seed 42; exact numbers from `results/metrics/E*_val.json`)
| Model | Dataset | Top-1 | Top-5 | Balanced top-1 | Open AUROC (top1_sim) | Contaminated? |
|---|---|---|---|---|---|---|
| M0 SIFT+RANSAC (reduced protocol*) | D1 | 0.020 | 0.185 | 0.020 | 0.543 | no |
| M1 MegaDescriptor-T frozen | D1 | 0.423 | 0.577 | 0.295 | 0.724 | YES (in-domain) |
| M1 MegaDescriptor-T frozen | D2 | 0.164 | 0.356 | 0.176 | 0.574 | no (clean) |
| M2 DINOv2 ViT-S/14 frozen | D1 | 0.423 | 0.547 | 0.313 | 0.705 | no (clean) |
| M2 DINOv2 ViT-S/14 frozen | D2 | 0.137 | 0.315 | 0.181 | 0.627 | no (clean) |
| M3 no-aug (8 epochs, seed 42) | D1 | 0.476 | 0.588 | 0.350 | 0.732 | YES (in-domain) |
| M3 no-aug (8 epochs, seed 42) | D2 | 0.178 | 0.329 | 0.181 | 0.585 | no (clean) |
| M3 degrade-aug (8 epochs, seed 42) | D1 | 0.457 | 0.581 | 0.328 | 0.726 | YES (in-domain) |
| M3 degrade-aug (8 epochs, seed 42) | D2 | 0.178 | 0.329 | 0.181 | 0.574 | no (clean) |

\*M0 uses a pre-registered reduced protocol: one pHash-medoid per known identity + a sampled query set (300 queries), no M1 pruning.
D2 validation numbers are **full camera-trap frames** (no ground-truth boxes exist); with the YOLO detector crop (E10): M3 top-1 = 0.068,
M1 = 0.068, M2 = 0.055 on 191 detected D2 val queries — cropping a tiny animal in a wide camera-trap frame hurt D2 accuracy
(reported honestly; D1 detector crops ≈ GT crops: M1 0.445 vs 0.423, M3 0.445 vs 0.476).

### Trained on the Hugging Face dataset LeopardID102 (E13 — model **M3D2**, clean)
Hugging Face search (`docs/HF_DATASETS.md`): the only clean leopard identity dataset on the Hub is **`WildCAT-Datasets/LeopardID102`**
(717 labelled + 148 `No_ID`; zip sha256 matches our local D2 byte-for-byte); **LeopardID2022** is on HF as a byte-identical mirror of our D1
(archive sha256 `f2a9178c…`; plus a 4.4 GiB CPU subset, 3,845 photos / 431 identities) and was already used to train M3.
`WildlifeReID-10k` on HF contains only a stub README (no data).
**M3D2** = MegaDescriptor-T-224 + ArcFace fine-tuned on **LeopardID102 train split only** (50 identities, 265 rows), 16 epochs
(early stop, best epoch 9), checkpoint selected on D2 validation (`val_known` + `u_val`), D2 test touched once via ledgered
`scripts/final_eval_d2trained.py` (`results/metrics/final_M3D2_D2_test.json`):
- **D2 val**: closed top-1 **0.205** / top-5 0.356 / balanced 0.208; open AUROC **0.581** (M1 frozen: 0.164 / 0.574; M3-D1: 0.178 / 0.585).
- **D2 test (clean, 107 known queries)**: closed top-1 **0.150**, top-5 **0.318**, balanced 0.127, open AUROC **0.596**, ECE 0.122 → 0.099,
  AURC 0.866; at τ=0.774 coverage 3.8% / precision 12.5% (`target_met: false`).
- Compared with D1-trained M3 on D2 test (top-1 0.093 / AUROC 0.587) and frozen M1 (0.103 / 0.596), M2 (0.159 / 0.518): M3D2 improves
  D2 top-1 and AUROC over the D1-trained M3; differences are within small-sample noise (107 known test queries). Metrics artifact:
  `results/metrics/m3d2_seed42_best.json`, `M3_M3D2_D2_val.json`, `final_M3D2_D2_test.json`.

### Final test evaluation (frozen configs, one sanctioned read — `results/metrics/final_*_test.json`)
| Dataset | Model | Closed top-1 | Top-5 | Open AUROC | ECE before → after | AURC | Coverage / precision at τ |
|---|---|---|---|---|---|---|---|
| D1 (contaminated M1/M3) | M1 | 0.434 | 0.609 | 0.645 | 0.426 → 0.145 | 0.864 | 1.9% / 0.735 |
| D1 (contaminated M1/M3) | M2 | 0.446 | 0.570 | 0.751 | 0.440 → 0.201 | 0.830 | 2.2% / 0.846 |
| D1 (contaminated M1/M3) | M3 | 0.446 | 0.628 | 0.614 | 0.438 → 0.135 | 0.863 | 4.1% / 0.389 |
| **D2 (clean)** | M1 | 0.103 | 0.327 | 0.596 | 0.076 → 0.055 | 0.917 | 5.2% / 0.182 |
| **D2 (clean)** | M2 | 0.159 | 0.308 | 0.518 | 0.136 → 0.126 | 0.880 | 13.6% / 0.138 |
| **D2 (clean)** | M3 | 0.093 | 0.308 | 0.587 | 0.066 → 0.050 | 0.914 | 4.2% / 0.222 |
| **D2 (clean)** | **M3D2** (trained on HF LeopardID102 train) | **0.150** | 0.318 | 0.596 | 0.122 → 0.099 | 0.866 | 3.8% / 0.125 |

**Honest reading:** the clean D2 benchmark is hard (tiny animals in wide camera-trap frames, only 107 test known queries); no model
reached the 0.90 accepted-precision abstention target on D2 validation (recorded `target_met: false`, fallback rule in `DEVIATIONS.md` D-011).
On D1 (crops, but contaminated for M1/M3) accuracy is much higher (≈0.43–0.48) and the 0.90 target is met only at ~2–4% coverage.
M3 fine-tuning helped slightly on D1 val but did not clearly beat baselines on clean D2; **no claims beyond these numbers**.

### Robustness (validation D1, M1/M2, severities 1/3/5 — budget subset, D-012; `results/metrics/E3_robustness_summary.json`)
| Transform (D1 val top-1) | M1 s1 → s3 → s5 | M2 s1 → s3 → s5 |
|---|---|---|
| cctv_preset | 0.180 → 0.041 → 0.000 | 0.356 → 0.045 → 0.007 |
| ir_night | 0.277 → 0.060 → 0.019 | 0.378 → 0.270 → 0.037 |
| motion_blur | 0.292 → 0.082 → 0.011 | 0.416 → 0.206 → 0.034 |
| low_light | 0.375 → 0.161 → 0.090 | 0.427 → 0.348 → 0.176 |
| low_res | 0.373 → 0.273 → 0.183 | 0.424 → 0.258 → 0.128 |
| jpeg | 0.410 → 0.372 → 0.322 | 0.422 → 0.363 → 0.313 |

CCTV-like composite, motion blur, IR-night and low-light hurt most (top-1 collapses toward 0–5% at severity 3–5); JPEG is mildest.
Frozen M3 on D2 test robustness subset: top-1 0.14 (low_light s1) down to 0.02–0.04 (cctv_preset / ir_night / motion_blur s5).

### Detector (YOLO11n, v0 — 10 epochs on D1 train-partition boxes at 640, 768 px cached images)
Precision **0.956**, Recall **0.969**, mAP@50 **0.987**, mAP@50-95 **0.736** on 267 held-out val images (268 instances); GPU inference **3.3 ms**/image
(`results/metrics/detector_v0_val.json`). Detector crop availability on D2 val: 98.5% (191/194 queries).
ONNX export `checkpoints/detector_best.onnx` runs on CPU in the serving pipeline (~32 ms median).

### Viewpoint (D1 val, `results/metrics/viewpoint_val.json`)
3-class classifier (left/right/other) val accuracy **0.831**; oracle same-flank gallery restriction **lowers** top-1 (M1 0.423 → 0.371; M2 0.423 → 0.382);
predicted-viewpoint restriction also lowers it (M1 0.386, M2 0.401) → **policy: unrestricted gallery** (reported honestly).

### M4 re-ranking (E9, D2 val, SIFT+RANSAC fallback; `results/metrics/E9_rerank_val.json`)
Recall@10 ceiling 0.425. Blending local match scores with embedding similarity **hurts** (α=0.5 top-1 0.014 vs baseline 0.178; α=1.0 = baseline).
Conclusion: local reranking is kept for the **match-view explanation** only, not for identification (negative result reported).

### Live CCTV screen (owner-requested; `app/templates/live.html`, `src/spotcheck/serve/`)
Webcam / video file / own RTSP stream → server-side hitbox (cyan rectangle + corner ticks + `Leopard 0.xx` pill + timestamp/FPS telemetry;
stale boxes dim/dashed; max 5 boxes) → **Freeze & Identify (F)** → top-3 with calibrated confidence, `UNKNOWN` / `NO_LEOPARD` / `LOW_QUALITY`
banner, match view (*"Supports expert review. Not proof of identity."*), timings, model version, disclaimer → **Resume (R)**, **Snapshot (S)**,
**Record**. Security: loopback only, per-session token for POSTs, opaque source IDs, credentials never logged (masked `rtsp://host`), single shared
capture with HTTP 429 for a second viewer, CSP `default-src 'self'`, `X-Frame-Options: DENY`, `Cache-Control: no-store`, upload size/extension caps,
snapshot/record under `outputs/` only (off by default). Evidence: `results/demo/live_v1.mp4`, `live_v1.png`, `live_v1_frozen.png`, `live_v1_match.png`,
`results/demo/g6/`; pipeline latency median ~311 ms (detect 32 ms, embed 78 ms, match view ~200 ms) on RTX 3050.

## Limitations (must stay in every write-up)
- Public datasets from Botswana (LeopardID2022) and Zimbabwe (LeopardID102), **not Mumbai animals**; performance on SGNP leopards is unknown.
- No public Mumbai CCTV exists; CCTV conditions are **simulated**. Identity accuracy is never claimed on real CCTV clips.
- D1 is **pretraining-contaminated** for MegaDescriptor (M1/M3); D2 is clean but small (107 known test queries) → wide uncertainty.
- Threshold target precision 0.90 was not achievable on D2; the system mostly abstains on clean D2 full frames.
- Budget reductions: M3 8 epochs / 1 seed; detector YOLO11n 10 epochs (YOLO26n not trained); E3 subset (D1, s1/3/5); M0 reduced protocol;
  M4 SIFT fallback; E11 reverse not run — see `docs/DEVIATIONS.md`.
- Weaponised or enforcement use is explicitly out of scope; the system assists human review only.

## Docs
`docs/HOW_IT_WORKS.md` (plain-language + interview Q&A) · `docs/RESULTS.md` (auto-generated from result files) · `docs/MODEL_CARD.md` ·
`docs/ETHICS_AND_LIMITS.md` · `docs/FAILURE_ANALYSIS.md` · `docs/DATA_SETUP.md` · `docs/HARDWARE.md` · `docs/DEVIATIONS.md` ·
`docs/VERIFY_LOG.md` · `docs/EXPERIMENT_LOG.md` · `docs/PROTOCOL_FREEZE.md` · `docs/FRESH_CLONE.md` · `docs/HF_DATASETS.md` · `docs/LAUNCH_PACK.md` ·
`docs/OWNER_MANUAL_CHECKS.md` · `docs/sprint_reports/` · `DATA_LICENSES.md` · `THIRD_PARTY_NOTICES.md`.

## License & citations
Code: **AGPL-3.0-only** (`LICENSE`). Datasets and model weights are **not redistributed**: LeopardID2022 (CDLA-Permissive-1.0 per LILA page /
CC BY-NC-ND 2.0 per COCO JSON — conflict logged D-003), LeopardID102 (CC BY-NC-SA 4.0), MegaDescriptor-T-224 (CC BY-NC 4.0), YOLO /
ultralytics (AGPL-3.0), DINOv2 (Apache-2.0). Citations: WildlifeDatasets (Čermák et al., WACV 2024); Botswana Predator Conservation Trust /
Wild Me (LeopardID2022); Kelebek et al., *Spotted* (arXiv:2607.00804; LeopardID102); MegaDescriptor model cards; Ultralytics YOLO; Kornia /
LightGlue; DINOv2 (Oquab et al., 2023). See `THIRD_PARTY_NOTICES.md`.
