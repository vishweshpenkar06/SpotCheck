# Ethics and limits — SpotCheck

SpotCheck is a **research prototype**. It is not a deployed system, not an enforcement tool, and not a substitute for expert
wildlife biologists or forest officials.

## Intended use
- Assist a human expert reviewing an image (camera-trap frame, uploaded photo, or a live frame from a camera they control) by proposing up to three candidate individuals with calibrated confidence, or **UNKNOWN** when the evidence is not strong enough.
- Show *which spot regions* supported a candidate (match view) so the expert can verify in seconds.

## Not intended use
- Any decision to trap, relocate, harm, or blame an animal or a person. A wrong automatic match can lead to the wrong animal being held while the real one stays; that is exactly why the system abstains and why a human must verify.
- Surveillance of people, pets, or any animal location tracking. No exact locations of real animals are published or provided by this repo.
- Enforcement, policing, insurance, or commercial decisions. Model weights (MegaDescriptor, CC BY-NC 4.0) and datasets (non-commercial licences) are for non-commercial research use only.

## Data and place limits
- Training/evaluation uses **public datasets from Botswana (LeopardID2022) and Zimbabwe (LeopardID102)**, not Mumbai/SGNP animals. Performance on Mumbai leopards is **unknown**.
- **No public Mumbai CCTV dataset exists to our knowledge.** No CCTV, news, or social-media footage was scraped. CCTV conditions are *simulated* with the deterministic degradation module (`src/spotcheck/degrade.py`); identity accuracy is never claimed for real CCTV clips, and no identity labels exist for such clips anyway.
- **Contamination:** MegaDescriptor-T-224 was pretrained on LeopardID2022 (all 430 identities). D1 numbers for M1/M3 are therefore *in-domain (pretraining-contaminated)*; D2 is the clean headline benchmark but small (717 labelled frames / 101 identity folders). See `docs/RESULTS.md`.
- D1 licence conflict: LILA page says CDLA-Permissive-1.0; COCO JSON says CC BY-NC-ND 2.0. Conservative handling: no redistribution of images or derived crops; research use only (`DATA_LICENSES.md`).
- D2 has no ground-truth bounding boxes or viewpoints; detector-crop and full-frame conditions are reported separately.

## Failure modes
- Low light / night-IR frames, motion blur, heavy compression, partial views (flank partially out of frame), occlusion.
- Viewpoint mismatch (left vs right flank; back/front/down views) — restricting gallery by flank did not help on validation with the current embeddings (see `results/metrics/viewpoint_val.json`).
- Look-alike individuals and long-tail identities with few training images; label noise in public datasets.
- Detector misses or tiny boxes (`NO_LEOPARD` / `LOW_QUALITY` statuses are returned instead of guessing).
- The calibration/threshold target accepted-precision ≥ 0.90 was **not achievable on D2 validation full-frame** with the baselines; the fallback threshold and achieved precision/coverage are reported honestly in `docs/RESULTS.md` / `configs/calibration*.json` (D-011).

## Privacy and safety of the live screen
- Sources are limited to the owner's webcam, local video files, or a camera stream the owner controls (URL validated, opaque source IDs, credentials never logged).
- No frames are stored by default; snapshots/recording write only when explicitly triggered and only under `outputs/`; recording shows an on-frame REC indicator.
- Server binds to `127.0.0.1`; state-changing endpoints require a per-session token; CSP `default-src 'self'`, `X-Frame-Options: DENY`, `Cache-Control: no-store`; second viewer gets HTTP 429; uploads limited by size/extension and stored in a temp registry.
- The live screen draws **detection boxes only** (not identities). Identification happens only on an explicit Freeze & Identify action, and the result panel always shows the disclaimer and the match-view caption *"Supports expert review. Not proof of identity."*

## Licences and credits
- Repo code: AGPL-3.0-only. `wildlife-datasets` (AGPL-3.0) and `ultralytics` (AGPL-3.0) are compatible; datasets and weights are never committed or baked into Docker images.
- Cite Botswana Predator Conservation Trust / Wild Me (LeopardID2022), WildCAT / "Spotted" (LeopardID102), WildlifeDatasets (Čermák et al., WACV 2024), MegaDescriptor, DINOv2, Ultralytics YOLO, LightGlue / Kornia. See `THIRD_PARTY_NOTICES.md`.

## Disclaimer (shown in API, CLI, demo, live screen)
> Research prototype. Assists expert review. Not for enforcement decisions.
