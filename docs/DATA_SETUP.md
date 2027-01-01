# Data setup (reproducible, free sources only)

All data lives under `data/raw/` (git-ignored). Nothing is redistributed.

## D1 — LeopardID2022 (LILA BC / Wild Me) — 8,564,957,581 bytes tar.gz
- Page: https://lila.science/datasets/leopard-id-2022/
- Primary URL used: `https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/leopard.coco.tar.gz`
- Mirrors: `https://storage.googleapis.com/public-datasets-lila/wild-me/leopard.coco.tar.gz` ·
  `http://us-west-2.opendata.source.coop.s3.amazonaws.com/agentmorris/lila-wildlife/wild-me/leopard.coco.tar.gz`
- Commands:
  ```bash
  python scripts/download_data.py --d1     # curl -C - + tar extract into data/raw/LeopardID2022/
  # optional faster: 16-connection range downloader (in /tmp; not committed) to the same path
  ```
- Result: `data/raw/LeopardID2022/leopard.coco/annotations/instances_train2022.json` (30.7 MB) and
  `data/raw/LeopardID2022/leopard.coco/images/train2022/` (6,795 JPGs, max side 2,400 px).
- Verified raw counts: 6,795 images, 6,825 annotations, 430 known identities + 19 `"____"` rows,
  `date_captured` = None for all images, viewpoints left 2,283 / right 2,219 / back 1,043 / front 902 /
  down 200 / null 178, 30 double-annotated images (11 known–known, 19 known+unknown).
- Licence: LILA page CDLA-Permissive-1.0 vs COCO JSON CC BY-NC-ND 2.0 (D-003); research use only, no redistribution.

## D2 — LeopardID102 (WildCAT / Hugging Face) — 814,786,651 bytes zip
- Page: https://huggingface.co/datasets/WildCAT-Datasets/LeopardID102 (DOI 10.57967/hf/9288)
- Command:
  ```bash
  python scripts/download_data.py --d2     # curl the HF resolve URL + unzip into data/raw/LeopardID102/
  ```
- Result: `data/raw/LeopardID102/LeopardID102/<identity>/...` (101 identity folders + `No_ID`).
- Verified: 865 images = 717 labelled + 148 `No_ID` (129 top-level + 19 nested subfolders); 101 labelled
  folders (paper says 102); 72 ids with ≥3 images (62 ≥4); 19 labelled ids with <3; filenames encode
  date/time and camera (`CTS2021_CAM51-..._2021-05-03_23-31-32_...JPG`); full camera-trap frames; no bbox/viewpoint.
- Licence: CC BY-NC-SA 4.0; no redistribution.

## Manifests
- `python scripts/data_verify.py` writes `data/manifests/MANIFEST.sha256` (hashes of archives + COCO JSON +
  index digests over sorted `path|size` lines for both image trees). `--verify` recomputes and compares.
- `make data-verify`.

## Notes / limits
- No public Mumbai/CCTV data exists to our knowledge; CCTV conditions are simulated (`src/spotcheck/degrade.py`).
- `data/interim/leopards.parquet` is built by `scripts/eda.py` (`build_unified`) from the raw files.
- Crop caches: `scripts/build_crop_cache.py` → `data/interim/crops256/` and `crops512/` (D1 bbox crop +10%
  margin; D2 full-frame resize).
