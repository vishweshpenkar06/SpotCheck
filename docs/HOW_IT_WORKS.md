# How SpotCheck works (plain-language guide, for the owner and interviewers)

*Research prototype. Assists expert review. Not for enforcement decisions.*

## 1. The problem in one paragraph
Sanjay Gandhi National Park sits inside Mumbai and holds dozens of leopards. When an attack or sighting happens, officials try to work
out **which individual** leopard was involved by comparing spot patterns in camera-trap or CCTV images by eye. That is slow, subjective,
and does not scale. A wrong match can mean the wrong animal is trapped while the real one stays. SpotCheck is a decision-support prototype:
given an image it returns the top-3 candidate individuals with a **calibrated** confidence, or says **UNKNOWN** when the evidence is not
strong enough, and shows the spot regions that matched so an expert can verify in seconds.

What is genuinely new here is **not** a new neural architecture. It is the combination of: a leak-proof, contamination-aware evaluation of
open-set re-identification on leopards; a systematic CCTV-degradation robustness study; calibrated abstention (knowing when to say "I don't know");
and a complete, reproducible open-source pipeline with an explainable match view and a live detection screen.

## 2. The pipeline (end to end)
```mermaid
flowchart LR
  I[Image / live frame] --> D[YOLO11n detector]
  D -->|no box| NL[NO_LEOPARD]
  D --> C[crop + 10% margin + low-quality check]
  C --> E[Embedding model M3 / M1 / M2]
  E --> S[Gallery search: cosine, max per individual]
  S --> K[top-3 candidates]
  S --> P[calibrated p_known]
  P -->|p_known < tau| U[UNKNOWN]
  P -->|p_known >= tau| OK[OK + top-3]
  S --> M[Match view: SIFT inliers / RANSAC]
  OK --> O[API / Gradio / CLI / Live screen]
  U --> O
  M --> O
```
1. **Detect:** YOLO11n fine-tuned on LeopardID2022 boxes with the identification-train split (clean: the detector never sees identity test images
   during training). Metrics: precision 0.956 / recall 0.969 / mAP@50 0.987 / mAP@50-95 0.736 on held-out val images.
2. **Crop & quality gate:** crop the box + 10% margin; tiny (<32 px side or <0.5% area) or flat (Laplacian variance <1.0) crops return `LOW_QUALITY`
   instead of a guess.
3. **Embed:** L2-normalised feature vector (MegaDescriptor-T-224 Swin-T; 768-d; or DINOv2 ViT-S/14; 384-d; M3 is MegaDescriptor fine-tuned).
4. **Search gallery:** cosine similarity against gallery embeddings (D1 `train` partition: 208 identities, 3,812 rows); per-individual score =
   max similarity over that individual's gallery rows; self-image excluded. Top-3 returned.
5. **Abstain or identify:** `p_known` (calibrated probability that the animal is in the gallery) is compared to a threshold τ chosen on
   validation. Below τ → `UNKNOWN`; the nearest gallery matches are still shown but demoted as *not an identification*.
6. **Explain:** match view renders query crop and best gallery crop side by side with SIFT/RANSAC inlier lines and the baked caption
   *"Supports expert review. Not proof of identity."*
7. **Serve:** FastAPI (`POST /identify`), Gradio upload demo with degradation presets, CLI, and a live screen (`/live`) that draws detection
   hitboxes server-side and runs `identify()` only on a frozen frame.

## 3. The data (and the two facts that changed the plan)
| | D1 LeopardID2022 (LILA / Wild Me, Botswana) | D2 LeopardID102 (WildCAT HF, Zimbabwe) |
|---|---|---|
| Images | 6,795 images / 6,825 sightings | 865 = 717 labelled + 148 `No_ID` |
| Identities | 430 known (+19 `"____"` rows on known frames) | 101 labelled folders (paper says 102); 72 ids with ≥3 images |
| Boxes / viewpoints | yes / left 2,283 · right 2,219 · back 1,043 · front 902 · down 200 · null 178 | none / none |
| Timestamps | **none** (`date_captured` = None for all) | encoded in filenames |
| Licence | CDLA-Permissive-1.0 (page) vs CC BY-NC-ND 2.0 (COCO JSON) — conflict D-003 | CC BY-NC-SA 4.0 |
| Role | crops for training; **contaminated for MegaDescriptor** | **clean headline benchmark**, small |

**Fact 1 — contamination (D-002).** MegaDescriptor-T-224's training metadata (`combined_all.csv` in WildlifeDatasets/wildlife-tools) contains
**5,373 LeopardID2022 rows covering all 430 identities**; LeopardID102 rows = 0. So every D1 identity was seen during M1 pretraining; D1 numbers
for M1/M3 are *in-domain (pretraining-contaminated)*, never "zero-shot". D2 (absent from pretraining) is the clean benchmark; D1 remains clean
for M0 (SIFT) and M2 (DINOv2, generic unsupervised pretraining).

**Fact 2 — random splits leak.** The same animal appears in near-duplicate bursts. E2b measured the inflation from a naive random row split vs our
pHash-grouped split on D1: **M1 0.715 → 0.584 top-1 (+13.1 pts)**; **M2 0.665 → 0.420 (+24.5 pts)**. That is why splits are group-aware.

## 4. Leak-proof splits (`src/spotcheck/data/splits.py`)
- **Unit of atomicity = the raw image file**; all rows of one image stay in one partition (D1 has 30 double-annotated files).
- **Unknown holds at the identity level**, after dropping identities with <3 labelled rows (298 eligible D1 identities at seed 42 → 45 `U_val`,
  45 `U_test`, 208 Known; D2: 72 eligible → 11/11/50).
- **D1 has no timestamps**, so near-duplicates are found with a 64-bit perceptual hash (pHash 8×8, threshold 10). The threshold was audited on a
  sample (same-identity pairs: 1% ≤ 6 bits, 5% ≤ 14; cross-identity: 0.1% ≤ 18; threshold 10 → 0.000% cross-identity false positives and 2.9% of
  same-identity pairs merged — the closest bursts). Clusters are merged per identity; multi-identity frames go to `train` (known–known) or are
  excluded (`excluded_multid`, known+unknown/U).
- **Known identities** are split by cluster: G≥3 clusters → train / val_known / test_known; G=2 → train/test; G=1 → train only. Every Known id has
  ≥1 train row. D1 seed 42: train 3,812 rows (208 ids) · val_known 267 (203) · test_known 258 (207) · U_val 756 (45) · U_test 1,495 (45).
- **D2** uses the library's time-aware 80/20 `time_split` for Known ids and carves `val_known` from the latest train date-group; U ids are held out
  whole. Seeds 42/43/44 save CSV + sha256; split tests assert no file crosses partitions, U ids never in train, determinism, etc.
- `"____"`/`No_ID` rows are excluded from every identity partition — they are **not** a ground-truth "unknown" test set.

## 5. Models and training
| ID | What | Validation result (seed 42) |
|---|---|---|
| M0 | SIFT keypoints + ratio test + RANSAC homography inliers, **reduced protocol**: one pHash-medoid per Known id gallery + sampled query set (no M1 pruning — pruning by another model would make AUROC circular) | D1 top-1 0.020, AUROC 0.543 (hard baseline) |
| M1 | MegaDescriptor-T-224 frozen (768-d) | D1 0.423 (contaminated) · D2 0.164 |
| M2 | DINOv2 ViT-S/14 frozen (384-d, 224 px) | D1 0.423 · D2 0.137 (AUROC 0.627) |
| M3 | M1 fine-tuned with **ArcFace** (margin 0.3, scale 30), P=8 × K=3 identity sampler (K=3 so ids with exactly 3 images are sampled; replacement when fewer), AdamW backbone 1e-5 / head 1e-3, cosine + 2 warmup epochs, AMP, no horizontal flip, OOM auto-halving, 256 px crop cache | no_aug: D1 0.476 (AUROC 0.732) · D2 0.178; degrade_aug: D1 0.457 · D2 0.178 |
| M4 | SIFT inlier re-ranking of top-10 candidates (LightGlue/LoFTR optional; SIFT used as offline fallback) | **hurts**: α=0.5 top-1 0.014 vs baseline 0.178 on D2 val → explanation only |

Training budget notes: 8 epochs, seed 42 only, batch 24 with grad-accum 2, ~25–30 s/epoch, peak VRAM 2,252 MB (RTX 3050 4 GB); configs declare
30 epochs / 3 seeds — see D-012. The ablation showed **degrade_aug did not beat no_aug on clean validation** (D1 −1.9 pts top-1, D2 equal);
its intended benefit is under degradation and was not measured for M3 within budget. An honest negative result.

**M3D2 — trained on the Hugging Face dataset LeopardID102 (E13).** HF search (`docs/HF_DATASETS.md`) found one clean leopard identity
dataset on the Hub (`WildCAT-Datasets/LeopardID102`, zip sha256 identical to our D2), a byte-identical HF mirror of LeopardID2022 (our D1;
already used to train M3) plus a 4.4 GiB CPU subset (3,845 photos / 431 ids), and an empty WildlifeReID-10k repo. So we fine-tuned the same
MegaDescriptor-T + ArcFace recipe on **LeopardID102 train split only** (50 identities, 265 rows; 16 epochs, early stop at 15, best epoch 9,
~23 s/epoch): **D2 val closed top-1 0.205 / top-5 0.356 / balanced 0.208, open AUROC 0.581** (vs M1 frozen 0.164/0.574, M2 0.137/0.627,
M3-D1 0.178/0.585). Calibration on D2 val: T_known 0.0504, T_correct 0.3034, τ 0.774 (target precision 0.90 still infeasible →
coverage 3.6%, precision 0.429 on val). One ledgered test read (`scripts/final_eval_d2trained.py`): **D2 test top-1 0.150**, top-5 0.318,
balanced 0.127, AUROC 0.596, ECE 0.122 → 0.099, AURC 0.866; at τ coverage 3.8%, precision 0.125. Honest reading: training on the clean HF
dataset improves D2 top-1 over D1-trained M3 (0.093 → 0.150) and AUROC (0.587 → 0.596); M2 still has the highest D2 top-1 (0.159) but a much
lower AUROC (0.518). With 107 known test queries these gaps are within small-sample noise.

## 6. Open-set confidence, calibration, selective prediction (Sprint 4)
- **Signals on validation** (E6): `top1_sim`, `margin` (top1−top2), `softmax` max. `top1_sim` had the highest mean AUROC across D1+D2 val
  (0.658 vs 0.557/0.562) → **chosen signal = top1_sim**.
- **Two confidence targets** are never conflated: `p_known` = P(animal is in the gallery) drives abstention; `p_correct` = P(top-1 identity is
  correct). **Temperature scaling** was chosen for both (isotonic reached ECE 0.0 on its own fitting split but its 5-fold OOF ECE was 0.06–0.11,
  not clearly better than temperature 0.09–0.17, and it creates step/tie artefacts at the threshold → kept in E7 for comparison only).
  Examples: M3_D1 T_known 0.0721 / T_correct 0.0659; M3_D2 (full frame) T_known 0.0504 / T_correct 0.3631; deployed D2 detector-crop T_known 0.0504 / T_correct 1.671.
- **Calibration must be fitted per dataset on its own validation split** (τ and T are never transferred D1↔D2).
  ECE-15 before→after on known queries: M3 D1 test 0.438 → 0.135; M3 D2 test 0.066 → 0.050.
- **Threshold rule:** smallest τ on validation with accepted precision ≥ 0.90 (accepted unknown = wrong). It is met on D1 validation only at tiny
  coverage (M3_D1 τ=0.700, coverage 4.0%, precision 0.902); on clean D2 it is **infeasible** for all baselines (`target_met: false`; fallback =
  best achievable precision, recorded in `configs/calibration_candidates.json`, D-011). Deployed config = M3 on D2 **detector-crop** validation:
  τ=0.459, val coverage 9.4%, precision 0.111, target_met false — honest.
- **Selective prediction (E8):** risk–coverage curves/AURC per model. Example M3 D2 val AURC 0.888; accuracy@coverage 50/70/90% = 0.082/0.074/0.074
  (cohort = known + unknown; accepted unknown counts as wrong → low accepted accuracy because the cohort is ~40% unknowns and accuracy is low).
  A risk–coverage curve tells a wildlife officer: "if you only review the top X% most confident matches, this is the error rate you accept".

## 7. Robustness to CCTV-like conditions
Nine deterministic, seedable transforms (`src/spotcheck/degrade.py`): `ir_night` (grayscale, contrast flatten, sensor noise, vignette),
`motion_blur` (linear kernel 5–41 px, random angle), `defocus_blur` (σ 1–8), `low_res` (downscale 2–8× then bicubic), `jpeg` (q 60→8),
`low_light` (gamma 1.5→3.5 + noise), `occlusion` (rect 10–50% area), `partial_crop` (keep 90–30% of flank), `cctv_preset` (composition).
Quality-proxy audit (`results/degrade_audit.md`) shows mean PSNR decreasing monotonically with severity for the blur/noise/compression/low-res sets
(occlusion/partial_crop use retained-area fraction as the deterministic monotonic proxy). Figure: `results/figures/degradation_examples.png`.
E3 (D1 val, M1/M2, severities 1/3/5): the composite **cctv_preset**, **motion_blur**, **ir_night** and **low_light** hurt most (top-1 from
0.42→0.04–0.08 at severity 3 and ≈0–0.09 at severity 5); **JPEG** is mildest (0.32–0.42). Full numbers: `docs/RESULTS.md`.

## 8. Detector, cropping, viewpoint
Boxes from D1 COCO JSON → YOLO labels; detector train = identification-train images (+ excluded-only extras), val = val_known images, test = test images
(read only in final scripts). YOLO11n 10 epochs at 640 on 768-px cached images: P 0.956 / R 0.969 / mAP@50 0.987 / mAP@50-95 0.736.
E10 (validation): on D1, detector crops ≈ GT crops (M1 0.445 vs 0.423; M2 0.411 vs 0.423; M3 0.445 vs 0.476) and full frames are much worse
(M1 0.142, M2 0.262, M3 0.146). On D2 (wide camera-trap frames, no GT boxes), detector crops gave 98.5% availability but **lower** top-1 than
full-frame (M1 0.068 vs 0.164; M2 0.055 vs 0.137; M3 0.068 vs 0.178) — cropping tiny animals loses context. Detector-based deployment was still
chosen for user photos (close-up crops) and because the deployed threshold was validated in that condition (D-017; tie M3/M1 broken alphabetically).
Viewpoint: 3-class classifier (left/right/other) val acc 0.831; oracle same-flank restriction **hurt** top-1 (M1 0.423→0.371, M2 0.423→0.382);
predicted-policy also hurt (0.386/0.401) → shipped policy is **unrestricted gallery**, reported honestly.

## 9. The live screen, API and product layer
- `Identifier.identify(image) -> list[LeopardResult]`: statuses `OK` / `NO_LEOPARD` / `UNKNOWN` / `LOW_QUALITY`; ≤3 candidates with cosine score and
  calibrated confidence; timings; model version (`M3-fbee1dcb-calib-D2`); disclaimer; match view base64 (optional).
- API (`spotcheck.api:app`): `POST /identify` (≤10 MB, decode validation, pixel cap, no-store, errors `{status,error_code}` only), `/health`, `/version`.
- Gradio upload demo: degradation presets, overlay with hitbox, result markdown, match view, disclaimer.
- **Live screen:** plain HTML/CSS/JS + FastAPI MJPEG (`/live`), source = webcam | uploaded video file | own RTSP/HTTP(S) URL. One shared capture thread
  (latest frame, `CAP_PROP_BUFFERSIZE=1`) + separate inference thread under a ~0.06 s budget → server-side hitbox drawing (cyan live; green+MATCH;
  amber+? for UNKNOWN; dark keyline; corner ticks; label pill; timestamp/FPS pill; stale boxes dim dashed for ≤1.5 s; low-conf dashed "low"; tiny boxes
  brackets "small"; max 5 boxes). **Freeze & Identify (F)** snapshot raw frame + boxes under a lock → `identify()` → frozen PNG + review panel
  (banner, top-3 with bars, match view + caption, timings, threshold, disclaimer). **Resume (R)**, **Snapshot (S)**, **Record** (indicator on-frame).
  Security: binds `127.0.0.1`; rejects non-loopback `Host`; POSTs require per-session `X-Live-Token`; stream URLs go in the POST body, never query
  strings/logs (status shows masked `rtsp://host`); one viewer at a time (429 for a second); CSP `default-src 'self'; img-src 'self' blob: data:`,
  `X-Frame-Options: DENY`, `nosniff`, `Cache-Control: no-store`; upload ext/size caps; snapshots/records only under `outputs/` and off by default.
  Measured: pipeline total median 311 ms (detect 32 ms — ONNX CPU, embed 78 ms — RTX 3050, explain ~200 ms), offline annotated loop 42.7 fps on synthetic
  12 fps clip; HTTP flow verified end-to-end (upload → source → live → freeze → resume → snapshot → stop).
- Failure analysis (D2 test, M3): 107 known / 106 unknown test queries; 97 known-wrong; **2 accepted known-wrong** and 5 unknowns accepted as known;
  103/107 known queries abstained at τ=0.734. Selection rule (fixed): known-wrong queries ranked by p_known per identity, round-robin, top 20
  (2 accepted, 18 abstained). Groups: look-alike identities, low-light/day-night heuristic, tiny animal. Images: `results/failures/`.

## 10. Interview Q&A (short honest answers)
1. **Why identity- and near-duplicate-aware splits? What would random splits do?** Same animal bursts leak across sets; we measured random-split top-1
   inflation of +13.1 pts (M1) and +24.5 pts (M2) on D1 (E2b). Our splits hold out whole identities for unknown sets and keep pHash near-duplicate
   clusters/image files atomic.
2. **Closed-set vs open-set, why matter?** Closed-set assumes every query animal is in the gallery; a real sighting may be an animal never catalogued.
   Open-set asks the system to identify OR reject; we evaluate AUROC/FPR@95TPR and selective risk with an abstention threshold.
3. **ArcFace vs softmax vs triplet?** Softmax pushes classes apart without an explicit angular margin; triplet needs careful triplet mining; ArcFace
   adds a fixed angular margin on the target logit (margin 0.3, scale 30), giving tighter intra-class and wider inter-class angular separation with
   stable training at small batch (P=8×K=3).
4. **How did you choose the abstention threshold and on what data?** On validation only: smallest τ on calibrated `p_known` achieving accepted precision
   ≥0.90 (accepted unknown counts wrong). It was infeasible on clean D2 → recorded `target_met: false` and fallback best-achievable precision;
   never tuned on test. Final test evaluated once, logged in `results/test_access_log.jsonl`.
5. **What does ECE measure, weaknesses?** Weighted average gap between predicted confidence and observed accuracy across confidence bins (ECE-15).
   Weaknesses: depends on binning, can be noisy at small N, ignores within-bin ranking, and is easy to game with step/isotonic fits (val ECE 0 vs OOF
   0.06–0.11). We also report adaptive-bin ECE, Brier and NLL and kept isotonic as comparison only.
6. **Risk-coverage curve for a wildlife officer?** Shows the error rate among accepted matches vs how many cases you accept: e.g. "review only the
   top 10% most confident cases → this is the precision you get"; if the curve stays risky even at low coverage, the tool must be used with care.
7. **Which degradation hurt most and why?** Composite cctv_preset, motion blur, IR-night and low-light; blur destroys spot texture, grayscale removes
   chromatic contrast, noise/vignette hide edges; JPEG is mild. Numbers in E3 table.
8. **Where does it fail, how would Mumbai data help?** Look-alike individuals, night/IR frames, tiny animals in wide camera-trap frames, partial flanks;
   with real permitted SGNP camera-trap data + location/time priors and more identities, calibration and viewpoint handling could be re-fitted properly.
9. **Ethical risks and limits?** Wrong identity → wrong animal trapped; punitive misuse; privacy/surveillance; no Mumbai data; non-commercial weights;
   prototype only. Mitigations: abstention, expert review, match-view evidence, disclaimers, no location disclosure, local live screen with own sources only.
10. **What next with six months?** More seeds/epochs and YOLO26n/LightGlue with GPU time; real permitted Mumbai data through a research collaboration;
    calibration per identity-population; better small-animal crops (context-aware crops); field usability study with wildlife officials.

## 11. Things I am unsure about / flags
- Clean D2 benchmark is small (107 known test queries) → CIs are wide; treat model differences of a few points as noise.
- Threshold target 0.90 is infeasible on D2; the deployed default calibration (D2 detector-crop) has low accepted precision (val 0.111 at 9.4% coverage).
- M3 degrade_aug benefit under degradation was not measured within budget; the clean-val ablation is negative. E3 grid is a severity subset (1/3/5)
  on D1 val only for M1/M2; M0/M3 full grids and D2 E3 grid are not run.
- M4 SIFT local reranking hurts ID accuracy; LightGlue/LoFTR were not evaluated here. M0 reduced protocol results are not comparable to full-gallery results.
- M3D2 trained on only 50 identities / 265 rows (LeopardID102 train split) → small-sample variance; val top-1 fluctuated 0.164–0.205 across epochs; deploy pipeline was left on M3 (not switched to M3D2).
