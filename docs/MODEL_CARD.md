# Model card — SpotCheck (M3 + YOLO11n, research prototype)

## Intended use
Assist a human expert reviewing leopard imagery: propose top-3 candidate individuals with calibrated confidence or `UNKNOWN`; show a
spot-match view for verification; provide a live detection-hitbox screen for cameras the owner controls. **Not** for enforcement,
trapping/relocation decisions, or commercial use.

## Components
| Component | Details | Licence |
|---|---|---|
| Detector | YOLO11n, single class `leopard`, 640 px, fine-tuned on LeopardID2022 train-partition boxes (10 epochs, v0). P 0.956 / R 0.969 / mAP@50 0.987 / mAP@50-95 0.736 (val, 267 images). ONNX exported; CPU ONNX used in serving. | AGPL-3.0 (ultralytics) |
| Embedder (deployed) | M3 = MegaDescriptor-T-224 (Swin-T, 768-d) + ArcFace head, fine-tuned 8 epochs seed 42 on D1 train (208 identities, 3,812 crops), no_aug and degrade_aug runs; deployed = degrade_aug | weights CC BY-NC 4.0; code AGPL-3.0 |
| Gallery | D1 train partition embeddings: 208 identities / 3,812 rows (crop cache 256 px) | dataset CDLA / CC BY-NC-ND conflict (D-003) |
| Calibration (deployed) | Temperature scaling fitted on D2 **detector-crop** validation for M3: T_known 0.0504, T_correct 1.671; τ = 0.459 (target precision 0.90 **not met**: val coverage 9.4%, precision 0.111) | — |
| Match view | SIFT + RANSAC inlier lines, caption *"Supports expert review. Not proof of identity."* | OpenCV Apache-2.0 |

## Data
- D1 LeopardID2022 (LILA / Wild Me, Botswana Predator Conservation Trust): 6,795 images / 6,825 annotations / 430 known identities;
  19 `"____"` rows excluded; 30 double-annotated images; no timestamps; viewpoints LRBFD. Licence conflict D-003; no redistribution.
- D2 LeopardID102 (WildCAT, HF, Zimbabwe; CC BY-NC-SA 4.0): 865 images = 717 labelled + 148 `No_ID`; 101 labelled folders (paper: 102);
  72 ids ≥3 images; library time-aware split; no boxes/viewpoints.
- No Mumbai/SGNP data; no scraped CCTV; CCTV conditions simulated.

## Contamination (critical)
MegaDescriptor-T-224 was pretrained on LeopardID2022 (5,373 rows, all 430 identities; LeopardID102 absent). D1 results for M1/M3 are
**in-domain (pretraining-contaminated)**; D2 is the clean headline benchmark. D1 is clean for M0/M2.

## Metrics (all from `results/metrics/`; see `docs/RESULTS.md`)
- Validation (seed 42): D1 M3 degrade_aug top-1 0.457 / AUROC 0.726 (contaminated); D1 M3 no_aug 0.476 / 0.732; M1 0.423 / 0.724; M2 0.423 / 0.705;
  D2 (clean, full-frame): M3 0.178 / 0.574 (degrade_aug) or 0.585 (no_aug), M1 0.164 / 0.574, M2 0.137 / 0.627.
- Final test (frozen, one read): D2 clean — M3 top-1 0.093 / top-5 0.308 / AUROC 0.587 / ECE 0.066→0.050 / AURC 0.914; M1 0.103/0.596;
  M2 0.159/0.518. D1 (contaminated for M1/M3) — M3 top-1 0.446 / AUROC 0.614; M2 0.446 / 0.751.
- Detector-crop condition (D2 val): M3 0.068, M1 0.068, M2 0.055 — cropping tiny camera-trap animals hurt; full-frame D2 was higher.

## Robustness
- Validation D1 (M1/M2, severities 1/3/5): cctv_preset s3 top-1 0.041 (M1) / 0.045 (M2); motion_blur s3 0.082 / 0.206; ir_night s3 0.060 / 0.270;
  low_light s3 0.161 / 0.348; jpeg s3 0.372 / 0.363. M3 D2 test subset: 0.14 (low_light s1) down to 0.02–0.04 (cctv_preset/ir_night/motion_blur s5).
- Degrade_aug did not improve clean validation accuracy (D1 −1.9 pts top-1 vs no_aug; D2 equal) — honest negative result; benefit under
  degradation was not measured for M3 within budget.

## Known failure modes
Look-alike individuals; low light/night-IR; motion blur; tiny animals in wide frames; partial flanks; viewpoint mismatch (flank restriction did not help);
long-tail identities; few accepted errors on D2 test (2 accepted known-wrong of 97 known-wrong; 103/107 known abstained at τ).

## Ethical & legal
Research prototype; assists expert review; not for enforcement. Weights/data non-commercial and not redistributed. See `docs/ETHICS_AND_LIMITS.md`,
`DATA_LICENSES.md`, `THIRD_PARTY_NOTICES.md`. Code licensed AGPL-3.0-only.

## Variant M3D2 — fine-tuned on HF LeopardID102 (E13)
Same recipe as M3, trained on **LeopardID102 (Hugging Face `WildCAT-Datasets/LeopardID102`) train split only** — 50 identities, 265 rows;
16 epochs (best epoch 9); checkpoint `checkpoints/m3d2_seed42.pt`. D2 validation: top-1 0.205, top-5 0.356, balanced 0.208, AUROC 0.581;
calibration T_known 0.0504 / T_correct 0.3034, τ 0.774 (target 0.90 not met; val coverage 3.6%, precision 0.429). Clean D2 test (one ledgered read,
107 known queries): **top-1 0.150, top-5 0.318, AUROC 0.596, ECE 0.122→0.099, AURC 0.866, coverage 3.8% / precision 0.125 at τ**.
Not deployed in the default pipeline (deploy stays M3 detector-crop); reported as the clean-dataset-trained comparison. No D1 test evaluation was run
for M3D2. Trained on HF data whose licence is CC BY-NC-SA 4.0 (non-commercial, not redistributed).

## Limits of this card
Single training seed, reduced epochs (8 vs 30 configured), detector v0 only (YOLO26n not compared), SIFT fallback for re-ranking, subset robustness grids —
see `docs/DEVIATIONS.md`. Numbers on clean D2 are from 107 known test queries: wide uncertainty.
