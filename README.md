<div align="center">

# 🐆 SpotCheck

### "Shazam for leopards" — open-set leopard re-identification with calibrated **"I don't know"**, a CCTV-robustness study and a live hitbox screen

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.16](https://img.shields.io/badge/PyTorch-2.16%2Bcu132-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests 65 passing](https://img.shields.io/badge/tests-65%20passing-brightgreen)](tests)
[![Gates G0–G7 PASS](https://img.shields.io/badge/gates-G0%E2%80%93G7%20PASS-brightgreen)](results/gates)
[![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange)](#-limitations--ethics)

**Research prototype. Assists expert review. Not for enforcement decisions.**

<img src="results/demo/g6/live_auto_freeze.png" alt="SpotCheck live screen: a leopard hitbox on a camera-trap frame, frozen with an UNKNOWN banner, top-3 nearest gallery matches with calibrated confidence bars and a SIFT match view" width="900">

*Live screen: auto-playing synthetic clip → server-side YOLO hitbox → **Freeze & Identify** → calibrated abstention (`UNKNOWN`), nearest gallery matches demoted as “not an identification”, and a spot-match view. Caption: “Supports expert review. Not proof of identity.”*

</div>

---

## What is SpotCheck?

In Mumbai, leopards live inside Sanjay Gandhi National Park and its edges. After an attack or a sighting, officials have to work out **which individual** leopard was involved, usually by comparing spot patterns by eye. That is slow, subjective, and a wrong match means the wrong animal is held while the real one stays.

SpotCheck is a decision-support prototype: give it a photo (even a blurry, night-IR, partially visible one) or a live camera frame and it returns

- **the top-3 candidate individuals** with calibrated confidence,
- **`UNKNOWN`** when the evidence is not strong enough (calibrated abstention),
- **`NO_LEOPARD` / `LOW_QUALITY`** instead of a forced guess,
- a **match view** showing which spot regions support the match, so an expert can verify in seconds,
- and a **live CCTV-style screen** with a real-time detection hitbox.

No public dataset of Mumbai leopards or Mumbai CCTV exists, and no CCTV, news or social-media footage was scraped. Identity evaluation uses public camera-trap datasets from Botswana and Zimbabwe, and **CCTV conditions are simulated** with a deterministic degradation module. The project is an honest research prototype: every number below is copied from a result file under `results/` (`make verify` checks that docs trace back to results).

| | |
|---|---|
| **Clean test (LeopardID102, full-frame, 107 known queries)** | best top-1 **0.159** (M2 DINOv2 frozen), best AUROC **0.596** (M1 frozen / M3D2); M3D2 (trained on HF LeopardID102 train) **top-1 0.150, AUROC 0.596, ECE 0.122 → 0.099** |
| **LeopardID2022 validation (crops, contaminated for MegaDescriptor)** | top-1 0.423 → **0.476** after fine-tuning (M3 no-aug); M2 frozen 0.423; M0 SIFT 0.020 |
| **Detector (YOLO11n)** | precision 0.956 · recall 0.969 · mAP@50 0.987 · mAP@50-95 0.736 |
| **Robustness** | under `cctv_preset` severity 3, D1 val top-1 collapses 0.423 → 0.041 (M1) / 0.045 (M2) |

> **No inflated claims.** Individual re-identification methods already exist (HotSpotter, MegaDescriptor, WildFusion, …). We do **not** claim a new architecture. What this project adds: a leak-proof, contamination-aware open-set evaluation on leopards; a systematic 9-degradation × 5-severity robustness study; calibrated abstention; an explainable match view; and a complete, reproducible pipeline with API, Gradio demo, CLI, and a live hitbox screen.

---

## ⚠️ Two findings that shape everything

> ### 1. MegaDescriptor was pretrained on LeopardID2022 (contamination)
> Verified in the WildlifeDatasets training metadata: `combined_all.csv` contains **5,373 LeopardID2022 rows covering all 430 identities** (LeopardID102 rows = 0). So every LeopardID2022 identity was seen during MegaDescriptor pretraining.
> **Consequence:** D1 results for M1/M3 are **in-domain (pretraining-contaminated)** and are never called “zero-shot”. **LeopardID102 (D2) is the clean headline benchmark** (small: 717 labelled frames / 101 identity folders). D1 remains clean for M0 (SIFT) and M2 (DINOv2).

> ### 2. Random splits cheat by +13 to +24 points
> Near-duplicate frames of the same animal leak across train/test. Our audit (`results/metrics/E2b_audit.json`) measured the inflation from a naive random split vs our pHash-cluster split on D1:
> **M1 0.715 → 0.584 top-1 (+13.1 pts)** · **M2 0.665 → 0.420 (+24.5 pts)**.
> Splits are therefore file-atomic, identity-held-out for unknown sets, and near-duplicate groups stay whole.

---

## ✨ What is inside

| Layer | What you get |
|---|---|
| **Detector** | YOLO11n fine-tuned on LeopardID2022 train-partition boxes (GPU 3.3 ms/img), ONNX export, server-side hitbox renderer (cyan live / green MATCH / amber UNKNOWN, corner ticks, label pill, timestamp+FPS, stale/dashed boxes, low-conf and tiny-box styles) |
| **Embedders** | M0 SIFT+RANSAC, M1 MegaDescriptor-T-224 frozen, M2 DINOv2 ViT-S/14 frozen, **M3** MegaDescriptor + ArcFace fine-tuned (D1 train), **M3D2** trained on Hugging Face LeopardID102 train split only, M4 SIFT local re-ranking (used for the match view) |
| **Open-set** | Three confidence signals evaluated; `top1_sim` chosen on validation; per-dataset temperature calibration for `p_known` and `p_correct`; validation-selected abstention threshold τ; selective-prediction (risk–coverage, AURC) |
| **Degradation lab** | 9 deterministic transforms × severity 1–5 (`ir_night`, `motion_blur`, `defocus_blur`, `low_res`, `jpeg`, `low_light`, `occlusion`, `partial_crop`, `cctv_preset`), PSNR/area audit, full robustness grid cells |
| **Explainability** | Match view: query crop ↔ gallery crop with SIFT+RANSAC inlier lines and the baked caption *"Supports expert review. Not proof of identity."* (20 examples in `results/figures/match_examples/`) |
| **Product** | FastAPI (`POST /identify`, `/health`, `/version`), Gradio upload demo with degradation presets, CLI, Docker CPU image, **live CCTV screen** (`/live`, MJPEG, freeze & identify, snapshot, record) |
| **Rigor** | Protocol freeze (`protocol-freeze-v1`), one ledgered test read (`results/test_access_log.jsonl`), rule-based failure analysis (20 cases), `make verify` number-traceability, 65 unit tests, gates G0–G7 evidence in `results/gates/` |

---

## 🖥 Live CCTV screen

| Live detection & hitbox | Frozen review: UNKNOWN + match view |
|---|---|
| <img src="results/demo/g6/live_auto_playing.png" alt="Live screen playing the synthetic leopard clip with cyan hitbox, timestamp and FPS" width="440"> | <img src="results/demo/g6/live_auto_freeze.png" alt="Frozen review panel with UNKNOWN banner, top-3 nearest matches, calibrated bars and match view" width="440"> |

```bash
make live          # → http://127.0.0.1:8000/live
```

Open `/live` and it **auto-plays** the built-in **Demo clip** (a synthetic pan/zoom clip made from LeopardID102 `No_ID` stills — no real leopard CCTV exists here): the clip loops, the server draws the hitbox with timestamp + FPS, then it **freezes automatically**, shows *"Analyzing frame…"*, renders the review panel (top-3 / **UNKNOWN** / `NO_LEOPARD` / `LOW_QUALITY`, calibrated confidence bars, match view, timings, threshold, model version, disclaimer) and resumes — repeating every ~10 s.

**Sources:** `Demo clip` · `Webcam` (server-side `/dev/video0`) · `File` (upload any video) · `Stream URL` (your own RTSP/HTTP camera, masked to `scheme://host` in status & logs).

**Controls:** `Freeze & Identify` (**F**) · `Resume` (**R**) · `Snapshot` (**S**) · `Record` (on-frame REC indicator, off by default) · `Stop`.

**Measured:** pipeline median **311 ms** (detect 32 ms ONNX-CPU, embed 78 ms RTX 3050, search 16 ms, match view ~200 ms) · live annotation loop **~10.4–11.6 FPS** on the demo clip · offline annotated video loop 42.7 fps (`results/metrics/live_v1_latency.json`, `results/metrics/latency.json`).

**Security & privacy (tested in `tests/test_live.py`, `tests/test_api.py`):** binds `127.0.0.1` only; rejects non-loopback `Host` headers; every state-changing POST requires a per-session `X-Live-Token`; opaque source IDs (never raw URLs in query strings/logs; stream credentials masked); one shared capture + single MJPEG viewer (second viewer → `429`); `POST /identify` enforces ≤10 MB and pixel caps with safe decode; CSP `default-src 'self'; img-src 'self' blob: data:`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`; snapshots/recordings written only under `outputs/` on explicit request; no frames stored by default; disclaimer visible on every screen.

> The **UNKNOWN** banner is correct for the demo clip: the animal comes from LeopardID102 `No_ID` (unidentified, not in the D1 gallery) and `p_known` (0.459 threshold) abstains; nearest gallery matches are shown demoted as *"not an identification"*.

---

## 🏗 How it works

```mermaid
flowchart LR
    I[Image / live frame] --> D[YOLO11n detector]
    D -->|no box| NL[NO_LEOPARD]
    D --> C[crop +10% margin + quality gate]
    C -->|tiny / flat| LQ[LOW_QUALITY]
    C --> E[Embedder M3 / M3D2 / M1 / M2]
    E --> S[Gallery search: cosine, max per individual]
    S --> K[Top-3 candidates]
    S --> P[Calibrated p_known]
    P -->|p_known < tau| U[UNKNOWN]
    P -->|p_known >= tau| OK[OK + top-3 + calibrated confidence]
    S --> M[Match view: SIFT + RANSAC inliers]
    OK --> O[API / Gradio / CLI / Live screen]
    U --> O
    M --> O
    LQ --> O
    NL --> O
```

1. **Detect** — YOLO11n finds each leopard; boxes are kept server-side for the live screen.
2. **Crop & quality gate** — box + 10 % margin; tiny (< 32 px side or < 0.5 % of frame) or flat (Laplacian variance < 1.0) crops return `LOW_QUALITY`.
3. **Embed** — L2-normalised embedding (MegaDescriptor-T-224 Swin-T 768-d, or DINOv2 ViT-S/14 384-d, or fine-tuned M3/M3D2).
4. **Search** — cosine similarity against the gallery (`train` partition of the split); per-individual score = max over that individual's gallery images; same-image self-match excluded; top-3 returned.
5. **Decide** — `p_known` (calibrated probability that the animal is in the gallery) compared to a validation-chosen threshold τ. Below τ → `UNKNOWN` with nearest matches demoted.
6. **Explain** — match view with RANSAC-verified keypoint lines.
7. **Serve** — FastAPI / Gradio / CLI / live MJPEG screen.

Full plain-language walkthrough + 10 interview Q&As: [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md).

---

## 📊 Results (every number from `results/`; auto-generated tables in [`docs/RESULTS.md`](docs/RESULTS.md))

### Final test — frozen configs, one sanctioned read (`results/metrics/final_*_test.json`)

| Dataset | Model | Top-1 | Top-5 | Open AUROC | ECE before → after | AURC | Coverage / precision at τ | Source |
|---|---|---|---|---|---|---|---|---|
| D1 (contaminated for M1/M3) | M1 MegaDescriptor-T frozen | 0.434 | 0.609 | 0.645 | 0.426 → 0.145 | 0.864 | 1.9 % / 0.735 | `results/metrics/final_M1_D1_test.json` |
| D1 (contaminated for M1/M3) | M2 DINOv2 frozen | 0.446 | 0.570 | 0.751 | 0.440 → 0.201 | 0.830 | 2.2 % / 0.846 | `results/metrics/final_M2_D1_test.json` |
| D1 (contaminated for M1/M3) | M3 fine-tuned on D1 | 0.446 | 0.628 | 0.614 | 0.438 → 0.135 | 0.863 | 4.1 % / 0.389 | `results/metrics/final_M3_D1_test.json` |
| **D2 (clean)** | M1 frozen | 0.103 | 0.327 | 0.596 | 0.076 → 0.055 | 0.917 | 5.2 % / 0.182 | `results/metrics/final_M1_D2_test.json` |
| **D2 (clean)** | M2 frozen | **0.159** | 0.308 | 0.518 | 0.136 → 0.126 | 0.880 | 13.6 % / 0.138 | `results/metrics/final_M2_D2_test.json` |
| **D2 (clean)** | M3 fine-tuned on D1 | 0.093 | 0.308 | 0.587 | 0.066 → 0.050 | 0.914 | 4.2 % / 0.222 | `results/metrics/final_M3_D2_test.json` |
| **D2 (clean)** | **M3D2 trained on HF LeopardID102** | **0.150** | 0.318 | **0.596** | 0.122 → 0.099 | **0.866** | 3.8 % / 0.125 | `results/metrics/final_M3D2_D2_test.json` |

**Honest reading.** D2 is hard: full camera-trap frames with tiny animals and only 107 known test queries. No model met the 0.90 accepted-precision abstention target on clean D2 (recorded `target_met: false`; fallback rule in `docs/DEVIATIONS.md` D-011). Training M3D2 on the clean Hugging Face dataset LeopardID102 (train split only) improved clean D2 top-1 from 0.093 → **0.150** and AUROC 0.587 → **0.596** versus the D1-trained M3; M2 still has the highest top-1 (0.159) but a much lower AUROC (0.518). With 107 known queries these gaps sit within small-sample noise.

### Validation baselines (seed 42; `results/metrics/E*_val.json`)

| Model | Dataset | Top-1 | Top-5 | Balanced top-1 | Open AUROC | Contaminated? |
|---|---|---|---|---|---|---|
| M0 SIFT+RANSAC (reduced protocol\*) | D1 | 0.020 | 0.185 | 0.020 | 0.543 | no |
| M1 MegaDescriptor-T frozen | D1 | 0.423 | 0.577 | 0.295 | 0.724 | **yes (in-domain)** |
| M1 MegaDescriptor-T frozen | D2 | 0.164 | 0.356 | 0.176 | 0.574 | no (clean) |
| M2 DINOv2 ViT-S/14 frozen | D1 | 0.423 | 0.547 | 0.313 | 0.705 | no (clean) |
| M2 DINOv2 ViT-S/14 frozen | D2 | 0.137 | 0.315 | 0.181 | 0.627 | no (clean) |
| M3 — no_aug (8 epochs, seed 42) | D1 | **0.476** | 0.588 | 0.350 | 0.732 | **yes (in-domain)** |
| M3 — no_aug (8 epochs, seed 42) | D2 | 0.178 | 0.329 | 0.181 | 0.585 | no (clean) |
| M3 — degrade_aug (8 epochs, seed 42) | D1 | 0.457 | 0.581 | 0.328 | 0.726 | **yes (in-domain)** |
| M3 — degrade_aug (8 epochs, seed 42) | D2 | 0.178 | 0.329 | 0.181 | 0.574 | no (clean) |
| **M3D2** — trained on HF LeopardID102 (16 epochs, best 9) | D2 | **0.205** | 0.356 | 0.208 | 0.581 | no (clean) |

\*M0 uses a pre-registered reduced protocol: one pHash-medoid per known identity + 300 sampled queries, no M1 pruning (`results/metrics/E1_M0_D1_val.json`). D1/D2 val baseline files: `E2_M1_D1_val.json`, `E2_M1_D2_val.json`, `E2_M2_D1_val.json`, `E2_M2_D2_val.json`, `M3_no_aug_seed42_D1_val.json`, `M3_degrade_aug_seed42_D1_val.json`, `M3_M3D2_D2_val.json`; ablation tables: `E4_m3_vs_baselines_val.json`, `E5_ablation_val.json`.

**Honest negatives:** `degrade_aug` did not beat `no_aug` on clean validation (D1 −0.019 top-1; D2 tie; n = 1 seed); local SIFT re-ranking **hurts** ID (α = 0.5 top-1 0.014 vs baseline 0.178, `results/metrics/E9_rerank_val.json`), so it is used only for the match view; restricting the gallery by flank viewpoint **hurts** (M1 0.423 → 0.371, M2 0.423 → 0.382; `results/metrics/viewpoint_val.json`), so the shipped policy searches the full gallery.

### Robustness to CCTV-like conditions (validation, D1, M1 / M2 top-1, `results/metrics/E3_robustness_summary.json`)

| Transform | M1: s1 → s3 → s5 | M2: s1 → s3 → s5 |
|---|---|---|
| `cctv_preset` (IR + motion blur + low-res + JPEG) | 0.180 → 0.041 → 0.000 | 0.356 → 0.045 → 0.007 |
| `motion_blur` | 0.292 → 0.082 → 0.011 | 0.416 → 0.206 → 0.034 |
| `ir_night` | 0.277 → 0.060 → 0.019 | 0.378 → 0.270 → 0.037 |
| `low_light` | 0.375 → 0.161 → 0.090 | 0.427 → 0.348 → 0.176 |
| `defocus_blur` | 0.345 → 0.045 → 0.011 | 0.434 → 0.393 → 0.079 |
| `low_res` | 0.375 → 0.232 → 0.037 | 0.427 → 0.397 → 0.277 |
| `occlusion` | 0.367 → 0.154 → 0.243 | 0.408 → 0.307 → 0.247 |
| `partial_crop` | 0.453 → 0.367 → 0.045 | 0.431 → 0.375 → 0.120 |
| `jpeg` | 0.397 → 0.371 → 0.210 | 0.434 → 0.419 → 0.352 |

Grid: 54 cells (D1 val, M1 & M2, severities 1/3/5; budget subset, D-012). Deployed M3 on D2 test subset (`results/metrics/final_robustness_D2_M3.json`): top-1 0.140 (`low_light` s1) down to 0.019–0.037 (`cctv_preset`, `ir_night`, `motion_blur` at s5). Degradation examples: `results/figures/degradation_examples.png`, PSNR audit `results/degrade_audit.md`.

### Detector, crops and viewpoint

- **YOLO11n** (10 epochs @ 640 on D1 train-partition boxes; 4,776 train images / 4,799 boxes; 267 val images / 268 instances): **P 0.956 · R 0.969 · mAP@50 0.987 · mAP@50-95 0.736**; GPU inference 3.31 ms → `results/metrics/detector_v0_val.json`.
- **E10 crop comparison** (`results/metrics/E10_crop_comparison_val.json`): on D1, detector crops ≈ GT crops (M1 0.445 vs 0.423; M2 0.411 vs 0.423; M3 0.445 vs 0.476), while **full frames are much worse** (0.142 / 0.262 / 0.146) — cropping matters. On D2 (no GT boxes; 98.5 % detection availability) detector crops **hurt** vs full-frame (M1 0.068 vs 0.164; M2 0.055 vs 0.137; M3 0.068 vs 0.178): cropping tiny animals in wide camera-trap frames loses context. Reported honestly; deployed pipeline is calibrated in its own condition (M3 + D2 detector-crop val, τ = 0.459, target_met false).
- **Viewpoint classifier** (left/right/other, D1 val acc 0.831) — flank restriction evaluated as above and **not shipped**.

### Failure analysis
20 rule-selected failures (known wrong top-1, per-identity ranked by `p_known`, round-robin across identities; 2 accepted, 18 abstained) with images in `results/failures/`, census and table in [`docs/FAILURE_ANALYSIS.md`](docs/FAILURE_ANALYSIS.md) and `results/failures/failures.json`. On D2 test M3: 107 known / 106 unknown queries, 97 known-wrong, **2 accepted known-wrong**, 5 unknowns accepted as known, 103/107 known queries abstained at τ = 0.734.

---

## 📦 Data — and what Hugging Face has

| | **D1 · LeopardID2022** (LILA BC / Wild Me; Botswana Predator Conservation Trust) | **D2 · LeopardID102** (WildCAT, Hugging Face; Zimbabwe) |
|---|---|---|
| Images | 6,795 photos / 6,825 sightings | 865 = 717 labelled + 148 `No_ID` |
| Identities | 430 known (+ 19 `"____"` rows on known frames, excluded) | 101 labelled folders (paper: 102); 72 identities with ≥ 3 images |
| Boxes / viewpoints | ✅ boxes + viewpoints (left 2,283 · right 2,219 · back 1,043 · front 902 · down 200 · null 178) | ❌ none — full camera-trap frames |
| Timestamps | ❌ all `date_captured = None` → pHash near-duplicate grouping | ✅ in filenames; library time-aware 80/20 split |
| Licence | CDLA-Permissive-1.0 (LILA page) vs CC BY-NC-ND 2.0 (COCO JSON) — conflict logged D-003; **no redistribution** | CC BY-NC-SA 4.0; **no redistribution** |
| Role | training (M3) + clean evaluation for M0/M2; **contaminated for M1/M3** | **clean benchmark** + M3D2 training (train split only) |

**Hugging Face search** (full notes in [`docs/HF_DATASETS.md`](docs/HF_DATASETS.md)):
- **`WildCAT-Datasets/LeopardID102`** — the only clean leopard identity dataset on the Hub; `LeopardID102.zip` sha256 `c50970c3…` **matches our local D2 zip byte-for-byte**.
- **`test-authoring/leopard-spot-reid-cpu-student-from-matcher`** — an unchanged mirror of **LeopardID2022** (8,564,957,581 B archive, sha256 `f2a9178c…` = our local D1 archive) plus a 4.67 GB CPU subset (3,845 photos / 3,874 annotations / 431 identities; subset metadata fetched to `data/raw/hf/leopard_cpu_subset/`). This is the **best dataset overall** (boxes + viewpoints, 430 identities) and is what M3 trains on.
- `WildlifeDatasets/WildlifeReID-10k` on HF contains only a stub README + empty LICENSE (no data) → unusable from the Hub; `SpottedHyenaID109/415` are hyenas, not leopards.

Splits (`data/splits/D{1,2}_seed{42,43,44}.csv` + sha256) — D1 seed 42: train 3,812 rows (208 ids) · val_known 267 (203) · test_known 258 (207) · u_val 756 (45 ids) · u_test 1,495 (45) · 19 unlabeled · 214 excluded (`<3` images, 132 ids) · 4 `excluded_multid`. D2 seed 42: train 265 (50) · val_known 73 (34) · test_known 107 (44) · u_val 121 (11) · u_test 106 (11) · 148 `No_ID` · 45 excluded (`<3`, 29 ids). pHash threshold audited (64-bit pHash, threshold 10 → 0 % cross-identity false positives on the audit sample): `results/eda/phash_threshold_audit.md`.

---

## 🚀 Quick start

```bash
# 0) environment (uv-managed Python 3.12; CUDA PyTorch; Linux/RTX 3050 4 GB tested)
make setup            # uv venv --python 3.12 .venv && uv pip install -e ".[dev]"
make test             # 65 unit tests (CPU fixtures; real-data tests skip without data)
make lint             # ruff + black

# 1) data (free sources only — D1 ~8.6 GB from LILA, D2 815 MB from Hugging Face)
make data             # scripts/download_data.py → data/raw/
make data-verify      # data/manifests/MANIFEST.sha256 check
make eda              # data/interim/leopards.parquet + results/eda/* + figures
make crops            # data/interim/crops256 + crops512 (D1 bbox crops, D2 full frames)
make splits           # data/splits/{D1,D2}_seed{42,43,44}.csv + sha256

# 2) baselines, audits, robustness, detector
make models                                   # pre-fetch MegaDescriptor + DINOv2 HF weights
make baselines CONFIG=configs/eval.yaml       # E1 (M0) + E2 (M1, M2) validation embeddings/preds
make audit                                    # E2b leakage + contamination audit
make robustness CONFIG=configs/eval.yaml      # E3 grid (resumable cells)
python scripts/phash_audit.py                 # pHash threshold audit
python scripts/degrade_fig.py                 # degradation gallery + PSNR audit
python scripts/train_detector.py --model yolo11n.pt --name v0 --epochs 10   # YOLO11n → ONNX

# 3) fine-tune + calibrate + final eval (validation-only selection; test once, ledgered)
python scripts/train.py --config configs/train/no_aug.yaml --epochs 8 --seed 42
python scripts/train.py --config configs/train/degrade_aug.yaml --epochs 8 --seed 42
python scripts/eval_m3.py --checkpoint checkpoints/m3_degrade_aug_seed42.pt --aug degrade_aug --seed 42 --datasets D1 D2
python scripts/eval_m3.py --checkpoint checkpoints/m3_no_aug_seed42.pt --aug no_aug --seed 42 --datasets D1 D2
python scripts/make_e4e5.py
make calibrate                                # E6/E7/E8 → configs/calibration*.json
make final-eval CONFIG=configs/eval.yaml      # frozen one-shot test eval + ledger + failures + D2 robustness subset
make report && make verify                    # docs/RESULTS.md from results/ + number-traceability check

# 4) M3D2 — train on the clean HF dataset LeopardID102 (train split only)
python scripts/train_d2.py --epochs 16 --patience 6 --seed 42
python scripts/calibrate.py --models M1 M2 M3 M3D2 --datasets D1 D2 --deploy-model M3 --no-write-deploy
python scripts/final_eval_d2trained.py        # ledgered one-shot D2 test eval for M3D2

# 5) demos & product layer
make api        # http://127.0.0.1:8000  → POST /identify, GET /live, /health, /version
make live       # live CCTV screen: http://127.0.0.1:8000/live  (auto-plays driven Demo clip)
make demo       # Gradio upload demo: http://127.0.0.1:7860
python -m spotcheck.cli identify path/to/image.jpg --json
docker compose -f docker/compose.yaml up --build     # CPU API image (built: 3.59 GB; live screen runs natively)
```

Full reproduction order (data, checkpoints, calibration are git-ignored and not redistributed): [`docs/FRESH_CLONE.md`](docs/FRESH_CLONE.md).

**Optional extras:** `python scripts/evaluate_pipeline_conditions.py --models M1 M2 M3 --deploy-model auto --write-deploy-calibration` (E10 + deploy calibration), `python scripts/viewpoint_eval.py --models M1 M2 --train-classifier`, `python scripts/run_rerank.py --model M3 --dataset D2` (E9), `python scripts/make_match_examples.py --model M3 --dataset D2`, `python scripts/live_demo.py --http`, `python scripts/product_smoke.py`.

---

## 🗂 Repository map

```text
SpotCheck/
├── src/spotcheck/
│   ├── data/      loaders, unify, splits (pHash/group-aware), dataset helpers
│   ├── models/    base, frozen (M1/M2), sift (M0), rerank (M4)
│   ├── train/     ArcFace loss, P×K sampler, augment, M3 loop
│   ├── eval/      metrics, calibration, harness, report (RESULTS.md generator)
│   ├── detect/    prepare (COCO→YOLO), infer (ONNX/ultralytics), draw (hitbox renderer)
│   ├── explain/   match_view (SIFT lines + caption)
│   ├── serve/     live stream manager, source validation, security helpers
│   ├── pipeline.py (Identifier.identify), api.py (FastAPI), cli.py, schemas.py, degrade.py
│   └── utils/     seed, config, hashing, logging, runmeta, results
├── app/           gradio_app.py, live screen template + static (live.html/css/js)
├── scripts/       data/EDA/splits/train/eval/detector/calibration/final-eval/live-demo/product-smoke/verify
├── configs/       data, degrade, eval, detector, train/{no_aug,degrade_aug}, pipeline, calibration*.json
├── tests/         65 unit/integration tests (splits, metrics, degrade, train, API, live, pipeline, detector data)
├── results/       metrics JSON, figures, failures, demo evidence, gates, test-access ledger, verify report
├── data/splits/   split CSVs + sha256 (committed); raw data/interim git-ignored
├── docs/          HOW_IT_WORKS · RESULTS (generated) · MODEL_CARD · ETHICS_AND_LIMITS · FAILURE_ANALYSIS · HF_DATASETS · FRESH_CLONE · PROTOCOL_FREEZE · DEVIATIONS · EXPERIMENT_LOG · VERIFY_LOG · HARDWARE · DATA_SETUP · LAUNCH_PACK · OWNER_MANUAL_CHECKS · sprint_reports/
├── sprints/       original sprint plan + runbook + architecture (v2)
├── docker/        Dockerfile (CPU API, non-root) + compose.yaml (read-only mounts)
├── LICENSE (AGPL-3.0-only) · DATA_LICENSES.md · THIRD_PARTY_NOTICES.md · Makefile
```

---

## 🧪 Experiments register

| ID | Question | Outcome (val unless noted) | Evidence |
|---|---|---|---|
| E0 | Does the data look right? | D1 6,795 imgs / 6,825 rows / 430 ids / 19 unknown / 0 dates; D2 865 / 717 labelled / 148 `No_ID` / 101 folders; contamination audit recorded | `results/eda/data_counts.json`, `results/eda/e0_report.md` |
| E1 | How hard is classical matching? | M0 SIFT+RANSAC (reduced protocol) D1 top-1 0.020, AUROC 0.543 | `results/metrics/E1_M0_D1_val.json` |
| E2 | How good are frozen deep features? | M1 D1 0.423 / D2 0.164; M2 D1 0.423 / D2 0.137 (clean); AUROC 0.724/0.574/0.705/0.627 | `results/metrics/E2_*.json` |
| E2b | Do random splits leak? Is D1 contaminated? | random-vs-grouped +13.1 pts (M1) / +24.5 pts (M2); M1−M2 D1 0.000, D2 +0.027 | `results/metrics/E2b_audit.json` |
| E3 | How fragile to CCTV-like conditions? | cctv_preset s3 top-1 0.041 (M1) / 0.045 (M2); JPEG mildest; 54 cells (D1 val, s1/3/5) | `results/metrics/E3_robustness_summary.json` |
| E4 | Does fine-tuning help? | M3 no_aug D1 0.476 vs M1 0.423; D2 0.178 vs 0.164 | `results/metrics/E4_m3_vs_baselines_val.json` |
| E5 | Does degradation augmentation help? | clean val: no (D1 −0.019, D2 tie; n=1 seed); degraded-test benefit not measured (D-012) | `results/metrics/E5_ablation_val.json` |
| E6 | Which confidence signal? | `top1_sim` (mean AUROC 0.658 vs 0.557 / 0.562) | `results/metrics/E6_confidence_signals_val.json` |
| E7 | Does calibration help? | temperature scaling chosen; e.g. M3 D2 test ECE 0.066 → 0.050; isotonic reported for comparison | `results/metrics/E7_calibration_val.json` |
| E8 | What does selective prediction buy? | M3 D1 val AURC 0.694, τ 0.700 (4.0 % coverage, 0.902 precision, target met); D2 val target infeasible | `results/metrics/E8_selective_val.json` |
| E9 | Does local re-ranking help? | No — SIFT rerank α=0.5 top-1 0.014 vs 0.178 baseline (recall@10 0.425); match-view only | `results/metrics/E9_rerank_val.json` |
| E10 | Cost of detector crops end-to-end? | D1 detector ≈ GT crops (M1 0.445 vs 0.423), full frame 0.142; D2 detector-crop hurts (0.068 vs 0.164) | `results/metrics/E10_crop_comparison_val.json` |
| E11 | Cross-dataset generalization? | D1→D2 clean test: M1 0.103 / 0.596, M2 0.159 / 0.518, M3 0.093 / 0.587, M3D2 0.150 / 0.596 | `results/metrics/E11_d1_to_d2_val.json` |
| E13 | Train on the clean HF dataset? | **M3D2** (LeopardID102 train split): val 0.205 top-1; test 0.150 top-1 / 0.596 AUROC / ECE 0.099 | `results/metrics/final_M3D2_D2_test.json` |

**Protocol discipline:** `protocol-freeze-v1` tag locks splits, degradation parameters, metric definitions, signal/threshold/calibration rules (`docs/PROTOCOL_FREEZE.md`). Test partitions are read only by allowlisted final scripts with frozen configs; every read is appended to `results/test_access_log.jsonl`. `make verify` (exit 0) checks that docs trace to result files, result metadata is complete, and no data/weights/secrets are tracked (`results/verify_numbers_report.txt`). Gates G0–G7 evidence: `results/gates/g0.json` … `g7.json`.

---

## 📚 Docs

| Doc | What it covers |
|---|---|
| [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) | Plain-language walkthrough (Mermaid), every design decision, honest flags, **10 interview Q&As** |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Auto-generated from `results/metrics/*.json` (`make report`) |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Intended use, data, metrics, robustness, failure modes, licences |
| [`docs/ETHICS_AND_LIMITS.md`](docs/ETHICS_AND_LIMITS.md) | Prototype framing, harms, privacy, live-screen safety, limits |
| [`docs/FAILURE_ANALYSIS.md`](docs/FAILURE_ANALYSIS.md) | Census + 20 rule-selected failures with images |
| [`docs/HF_DATASETS.md`](docs/HF_DATASETS.md) | Hugging Face dataset search, provenance hashes, subset counts |
| [`docs/FRESH_CLONE.md`](docs/FRESH_CLONE.md) | Exact fresh-clone reproduction sequence |
| [`docs/PROTOCOL_FREEZE.md`](docs/PROTOCOL_FREEZE.md) | Frozen protocol hashes + selection rules |
| [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) | D-001 … D-018 with reasons and impact |
| [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) | Every run, command, result path, takeaway |
| [`docs/VERIFY_LOG.md`](docs/VERIFY_LOG.md) | Every `[VERIFY]` claim checked against reality |
| [`docs/LAUNCH_PACK.md`](docs/LAUNCH_PACK.md) | Demo video shot list, blog outline, outreach template, mock interview |
| [`docs/OWNER_MANUAL_CHECKS.md`](docs/OWNER_MANUAL_CHECKS.md) | Webcam/RTSP/record checks only a human on the laptop can do |
| [`DATA_LICENSES.md`](DATA_LICENSES.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | Licences and credits |

---

## ⚖️ Limitations & ethics

- **Not Mumbai data.** Training/evaluation use public datasets from Botswana and Zimbabwe; performance on SGNP leopards is unknown. No public Mumbai CCTV exists; CCTV conditions are **simulated**. Identity accuracy is never claimed on real CCTV clips.
- **D1 is pretraining-contaminated for MegaDescriptor** (M1/M3); D2 is clean but small (107 known test queries) → wide uncertainty; treat small model gaps as noise.
- **The 0.90 accepted-precision abstention target was not achievable on clean D2**; the system abstains on most D2 queries (103/107 known queries abstained at τ = 0.734 for M3). Fallback threshold and achieved precision/coverage are reported everywhere.
- **Imbalanced accuracy** across identities (balanced top-1 0.101–0.365, worst-decile recall 0 on D2): long-tail identities are hard; a single aggregate number hides this.
- **Budget reductions** (documented in `docs/DEVIATIONS.md` D-012): M3 trained 8 epochs / seed 42 (config says 30 / 3 seeds); YOLO11n v0 10 epochs (YOLO26n not compared); E3 robustness is a D1-val severity subset (1/3/5) for M1/M2; M0 reduced protocol; M4 SIFT fallback (LightGlue/LoFTR not evaluated here); E11 reverse not run; ONNX detector runs on CPU in serving (~32 ms/img; GPU YOLO 3.3 ms reported separately).
- **No enforcement use.** SpotCheck assists human experts and must never be a sole basis for trapping, relocating, harming an animal, or blaming a person. No exact animal locations are published. Weights/data are non-commercial and are never redistributed or baked into Docker images.
- **Single-seed small-data training (M3D2 / M3)** and a tiny live demo clip (synthetic, from LeopardID102 `No_ID` stills) limit how far any number generalises.

Details and mitigations: [`docs/ETHICS_AND_LIMITS.md`](docs/ETHICS_AND_LIMITS.md).

---

## 📄 Citation & credits

If you use this code, data loaders or evaluation protocol, please cite the sources this work builds on:

- Čermák, Picek, Adam, Papafitsoros. *WildlifeDatasets: An Open-Source Toolkit for Animal Re-Identification*, WACV 2024. (and `wildlife-tools` / MegaDescriptor model cards, `BVRA/MegaDescriptor-*`).
- Botswana Predator Conservation Trust (2022). *Panthera pardus CSV custom export*, African Carnivore Wildbook 2022-04-28 — LeopardID2022, distributed by LILA BC.
- Kelebek et al. *Spotted: Location-informed Reidentification of Hyenas and Leopards in Camera Trap Surveys*, arXiv:2607.00804 — LeopardID102 (HF `WildCAT-Datasets/LeopardID102`, DOI 10.57967/hf/9288).
- Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*, 2023.
- Ultralytics YOLO11 docs; Lindenberger et al. *LightGlue*; Riba et al. *Kornia*.

SpotCheck code is licensed **AGPL-3.0-only** (`LICENSE`). Datasets and model weights are **not redistributed**: LeopardID2022 (CDLA-Permissive-1.0 on LILA / CC BY-NC-ND 2.0 in the COCO JSON — conflict logged D-003), LeopardID102 (CC BY-NC-SA 4.0), MegaDescriptor (CC BY-NC 4.0), YOLO/ultralytics (AGPL-3.0), DINOv2 (Apache-2.0). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`DATA_LICENSES.md`](DATA_LICENSES.md).

<div align="center">

*Research prototype. Assists expert review. Not for enforcement decisions.*

**"Supports expert review. Not proof of identity."** — on every match view.

</div>
