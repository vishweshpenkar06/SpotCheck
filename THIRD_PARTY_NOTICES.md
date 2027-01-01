# Third-party notices

SpotCheck is licensed under AGPL-3.0-only (`LICENSE`). It builds on the following third-party
software, models and datasets. Datasets and model weights are **not redistributed** in this
repository or in any Docker image.

| Component | Use | Licence | Notes |
|---|---|---|---|
| `wildlife-datasets` 1.0.9 | data loading semantics / split utilities | AGPL-3.0 | https://github.com/WildlifeDatasets/wildlife-datasets |
| `ultralytics` 8.4.x | YOLO detector training/export | AGPL-3.0 | YOLO weights are AGPL-3.0; not committed |
| `timm` 1.0.32 | model loading / transform utilities | Apache-2.0 | https://github.com/huggingface/pytorch-image-models |
| MegaDescriptor-T-224 (`BVRA/MegaDescriptor-T-224`) | embedding backbone (M1), M3 init | CC BY-NC 4.0 | non-commercial research use only; pretrained on LeopardID2022 (see README limits) |
| DINOv2 `vit_small_patch14_dinov2.lvd142m` | frozen baseline (M2) | Apache-2.0 (original DINOv2) / licence tag checked in `docs/DEPENDENCY_LICENSES.md` | generic self-supervised features |
| `kornia` 0.10.0 | LightGlue / LoFTR local matching | Apache-2.0 | weights downloaded at runtime, not redistributed |
| `wildlife-tools` LightGlue (fallback, optional) | local matching | Apache-2.0 | https://github.com/cvg/LightGlue |
| PyTorch / torchvision | deep learning runtime | BSD-3-Clause | |
| OpenCV (`opencv-python`) | SIFT, capture, drawing | Apache-2.0 | |
| FastAPI / Uvicorn / Pydantic | serving | MIT / BSD / MIT | |
| Gradio | upload demo | Apache-2.0 | |
| LeopardID2022 | training/evaluation dataset (D1) | see `DATA_LICENSES.md` — conflicting statements: LILA page CDLA-Permissive-1.0 vs COCO JSON CC BY-NC-ND 2.0 | images never redistributed; research use only |
| LeopardID102 | training/evaluation dataset (D2) | CC BY-NC-SA 4.0 | images never redistributed; research use only |
| `scikit-learn`, `numpy`, `pandas`, `pillow`, `matplotlib`, `pyyaml`, `tqdm`, `imagehash`, `onnxruntime`, `pytest`, `ruff`, `black` | utilities | BSD / Apache-2.0 / MIT family — see `docs/DEPENDENCY_LICENSES.md` | generated from installed metadata |

Citations:
- Čermák, Picek, Adam, Papafitsoros. *WildlifeDatasets: An Open-Source Toolkit for Animal Re-Identification*, WACV 2024 (arXiv:2311.09118).
- Čermák et al. *MegaDescriptor* / `BVRA/MegaDescriptor-T-224` Hugging Face model card.
- Botswana Predator Conservation Trust / Wild Me. *LeopardID2022* (LILA BC, 2022).
- Kelebek et al. *Spotted: Location-informed Reidentification of Hyenas and Leopards in Camera Trap Surveys*, arXiv:2607.00804 — LeopardID102 dataset (DOI 10.57967/hf/9288).
- Ultralytics YOLO documentation (YOLO11 / YOLO26).
- Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*, 2023.
- LightGlue (Lindenberger et al.) and Kornia (Riba et al.).
