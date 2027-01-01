# Data & model licences — accessed 2026-12-16

> Not legal advice. Images and weights are **not redistributed** by this repo; they are downloaded
> locally by the user and used for non-commercial research. The owner reads this file once before
> any public release.

## D1 — LeopardID2022 (LILA BC / Wild Me)
- URL: https://lila.science/datasets/leopard-id-2022/
- Download used: `https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/leopard.coco.tar.gz` (~8.56 GB; GCP/AWS mirrors in `docs/DATA_SETUP.md`).
- Attribution: Botswana Predator Conservation Trust (2022). *Panthera pardus CSV custom export.* Retrieved from African Carnivore Wildbook 2022-04-28. Photos 6,795; individuals 430; bounding boxes + viewpoints; COCO JSON; max side 2,400 px.
- **Licence conflict (logged D-003):** LILA dataset page states **Community Data License Agreement – Permissive 1.0 (CDLA-Permissive-1.0)**; the COCO annotation JSON (`licenses` field) states **CC BY-NC-ND 2.0 (Attribution-NonCommercial-NoDerivs)**.
- Conservative handling: research/portfolio use only; **no redistribution of images or derived crops/degraded variants**; cite both statements. No commercial use.

## D2 — LeopardID102 (WildCAT / Hugging Face)
- URL: https://huggingface.co/datasets/WildCAT-Datasets/LeopardID102 (DOI 10.57967/hf/9288)
- Archive `LeopardID102.zip` (814,786,651 bytes). 717 labelled images + 148 unlabelled (`No_ID`); full camera-trap frames; timestamps parsed from filenames; camera ids.
- Licence: **CC BY-NC-SA 4.0**. Non-commercial, share-alike; no redistribution of images.
- Paper: *Spotted: Location-informed Reidentification of Hyenas and Leopards in Camera Trap Surveys*, arXiv:2607.00804.

## Model weights / libraries
| Item | Licence | Notes |
|---|---|---|
| `BVRA/MegaDescriptor-T-224` | CC BY-NC 4.0 | non-commercial; pretrained on LeopardID2022 (5,373 rows / all 430 ids) — contamination recorded D-002 |
| `vit_small_patch14_dinov2.lvd142m` (timm) | Apache-2.0 (original DINOv2); timm HF config tag shows `cc-by-nc-4.0` — resolved at install in `DEPENDENCY_LICENSES.md` | generic pretraining |
| `wildlife-datasets` 1.0.9 | AGPL-3.0 | code |
| `ultralytics` 8.4.x + YOLO weights | AGPL-3.0 | code + weights |
| `kornia` 0.10.0 / LightGlue weights | Apache-2.0 | |
| Repo code | AGPL-3.0-only | decision v2 (owner delegated) |

## Unused / deferred
- WildlifeReID-10k (reference only, not downloaded).
- CzechLynx (optional E12, deferred — needs Kaggle credentials, not available).
