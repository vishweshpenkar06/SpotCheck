# VERIFY log — claims checked in the real environment

| Date | Claim (source) | Check / version | Outcome |
|---|---|---|---|
| 2026-12-16 | Machine: RTX 3050 4096 MiB, driver 595.104.02, 15 GiB RAM, 525 GB free | `nvidia-smi`, `free -h`, `df -h .` | Confirmed (4096 MiB; driver 595.104.02; CUDA 13.2 max) |
| 2026-12-16 | `uv` present; system Python unsuitable | `uv --version` = 0.13.6; `python3 --version` = 3.14.8 | Confirmed; venv uses uv-managed CPython 3.12.16 |
| 2026-12-16 | LeopardID2022 raw counts | partial tar extract + parse of `instances_train2022.json` | 6,795 images / 6,825 annotations / 430 known ids + 19 `"____"`; dates all None; viewpoints LRBFD; 30 double-annotated images; COCO `licenses` = CC BY-NC-ND 2.0 while LILA page = CDLA-Permissive-1.0 (D-003) |
| 2026-12-16 | MegaDescriptor pretraining data | wildlife-tools `combined_all.csv` + `MegaDescriptor-T-224.ipynb` | 5,373 LeopardID2022 rows covering all 430 ids; 0 LeopardID102 rows → D1 contaminated for M1/M3 (D-002) |
| 2026-12-16 | LeopardID102 archive contents | downloaded `LeopardID102.zip` (814,786,651 B) + recursive scan | 865 images: 717 labelled / 148 `No_ID` (129 top + 19 nested); 101 labelled folders (paper claims 102); 72 ids ≥3 (62 ≥4); filenames encode date & camera; `locations.csv` present but not used (no exact animal locations published) |
| 2026-12-16 | `wildlife-datasets` 1.0.9 loader classes/splits | PyPI JSON + GitHub source | `LeopardID2022`, `LeopardID102`, `TimeProportionSplit`, `OpenSetSplit` present; `unknown_name="unknown"`; `LeopardID2022` columns `image_id, identity, path, bbox, date, segmentation, orientation, species` |
| 2026-12-16 | `timm` MegaDescriptor load | PyPI (=1.0.32) + model card | `hf-hub:BVRA/MegaDescriptor-T-224`, Swin-T, norm 0.5/0.5, CC BY-NC 4.0 |
| 2026-12-16 | DINOv2 ViT-S/14 timm id | timm docs/HF | `vit_small_patch14_dinov2.lvd142m`, 384-d, native 518×518 |
| 2026-12-16 | Ultralytics yolo models | PyPI (=8.4.271, AGPL-3.0) + docs | `yolo11n.pt` available; `yolo26n.pt` released Jan 2026 (drop-in); YOLOE / YOLO-World open-vocab available |
| 2026-12-16 | `lightglue` PyPI | PyPI lookup | 404 → use `kornia` (0.10.0, Apache-2.0) LightGlue/LoFTR or git install cvg/LightGlue (Apache-2.0) |
