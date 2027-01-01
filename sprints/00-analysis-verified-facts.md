# 00 — Analysis + Verified Facts (replan v2, 2026-12-16)

Planning only. Nothing in `SpotCheck/` has been built or downloaded. Folder holds: `Claude chat` (origin context — owner confirmed it is enough, no separate chart files), `SPOTCHECK_AGENT_SPEC.md` (superseded v1), `SPOTCHECK_MASTER_PLAN.md` (source of truth), and this `sprints/` pack.

## 1. Machine (verified live)
| Item | Value | Consequence |
|---|---|---|
| GPU | NVIDIA RTX 3050 Laptop **4096 MiB**, driver 595.104.02, max CUDA 13.2 | ~4 GB budget for everything: detector + embedder + live stream share it |
| CPU / RAM | i7-12700H (20 threads), 15 GiB RAM (11 GiB used, 6.3 GiB swap in use) | `num_workers` 4, not 20; avoid loading dataset into RAM |
| Disk | 525 GB free on `/home` | enough for ~8.5 GB D1 + ~0.8 GB D2 + checkpoints |
| OS | Nobara Linux 44, KDE Wayland | headless scripts (`Agg`), browser UI |
| Python | system 3.14.8 (must NOT use), `uv 0.13.6` present | `uv venv --python 3.12 .venv` |
| Accounts | HF token cache present, **no Kaggle** | D2 via HF works; CzechLynx E12 deferred (needs Kaggle) |

## 2. Data facts (verified from live sources)
### LeopardID2022 — LILA/WildMe, primary (D1)
- Page: 6,795 photos, 430 individuals, **6,805 named sightings** (so some frames hold >1 annotated animal), bounding boxes + **viewpoint**, COCO JSON, **CDLA-Permissive-1.0**, ~8 GB.
- Cloud URLs: GCP `https://storage.googleapis.com/public-datasets-lila/wild-me/leopard.coco.tar.gz`, AWS `http://us-west-2.opendata.source.coop.s3.amazonaws.com/agentmorris/lila-wildlife/wild-me/leopard.coco.tar.gz`, Azure `https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/leopard.coco.tar.gz` (the wildlife-datasets class uses Azure).
- `wildlife-datasets` loader source (verified in GitHub main): class `datasets.LeopardID2022` → `create_catalogue_wildme("leopard", 2022)` → dataframe columns: **`image_id, identity, path, bbox ([x,y,w,h]), date, segmentation, orientation (= viewpoint), species`**. Archive layout: `leopard.coco/annotations/instances_train2022.json`, `leopard.coco/images/train2022/`.
- Unknown identity: raw COCO `"____"` is renamed to **`"unknown"`** by the loader; exclude from train/gallery/eval, count them.
- `date` comes from COCO `date_captured`; `"NA"` becomes NaN. **`[VERIFY]` time granularity** (date-only vs datetime) — decides whether 10-min bursts are possible; fallback = (identity, date) groups + perceptual-hash near-dup clusters.
- **Multi-sighting images:** rows are sightings, not unique images → all rows sharing an `image_id` must stay in the same split partition (leakage test).
- No official split; library preprocessing notes "Unknown animals renamed".

### LeopardID102 — WildCAT / HF, secondary (D2)
- HF `WildCAT-Datasets/LeopardID102`: 717 labeled images / 102 individuals + 148 unlabeled (`No_ID` folder); **license CC BY-NC-SA 4.0**; single file `LeopardID102.zip` 815 MB; HF viewer shows 866 rows (source says 865) → `[VERIFY]` count at download.
- `wildlife-datasets` class `datasets.LeopardID102` (in `spotted.py`, added 14 Jul 2026) downloads via `huggingface_hub.hf_hub_download`, extracts, builds df with **`image_id, identity, path, date, species, camera, time_split`**; `No_ID` → `"unknown"`; `date` parsed from filenames; **no bbox, no viewpoint**; adds library **time-aware 80/20 `time_split`** via `TimeProportionSplit(ratio=0.8, identity_skip="unknown")`.
- Consequence for E11: D2 images are full camera-trap frames (animal small) with no GT boxes → detector-crop is the deployment-realistic condition; no GT-crop condition possible on D2.

### Library APIs verified (wildlife-datasets 1.0.9 on PyPI, AGPL-3.0 code)
- `datasets.LeopardID2022(root).df`, `datasets.LeopardID102(root).df`; `.summary`; `get_data(root)` classmethod.
- `splits.ClosedSetSplit, OpenSetSplit, DisjointSetSplit, FullSplit, TimeProportionSplit, TimeProportionOpenSetSplit, TimeCutoffSplit, RandomProportion, analyze_split`.
- `TimeProportionSplit(ratio=…, identity_skip="unknown")` needs column `date`; splits per identity by unique observation dates, keeps each date together; identities with only one observation date go wholly to train. `OpenSetSplit(ratio_train, n_class_test=…|ratio_class_test=…)`.
- `unknown_name = "unknown"`; `col_path="path"`, `col_label="identity"`.

## 3. Models / libraries (PyPI checked 2026-12-16)
| Package | Latest | License | Notes for plan |
|---|---|---|---|
| timm | 1.0.32 | Apache-2.0 | `timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", pretrained=True)`; model card norm 0.5/0.5; CC BY-NC 4.0 |
| timm DINOv2 | — | timm HF card config shows `cc-by-nc-4.0`, other listings Apache-2.0 → record actual | `vit_small_patch14_dinov2.lvd142m`, 384-d, native input 518×518; create with `img_size=224` or run native — `[VERIFY]` at Sprint 2 |
| ultralytics | 8.4.271 | **AGPL-3.0** | YOLO11n `yolo11n.pt` still available; **YOLO26n** released Jan 2026 (better mAP 40.9 vs 39.5 @640, lower CPU latency, drop-in API) → test both, pick on val mAP + live FPS, log deviation. Also **YOLOE / YOLO-World** open-vocab (`set_classes(["leopard"])`) usable for a timeboxed early live spike |
| kornia | 0.10.0 | Apache-2.0 | provides LightGlue & LoFTR (preferred over `lightglue` PyPI which 404s; cvg/LightGlue repo is Apache-2.0, installable from git as fallback) |
| fastapi | 0.170.9 | MIT (verify) | requires Python ≥3.11 |
| gradio | 6.34.0 | Apache-2.0 (verify) | batch-upload demo; live screen = plain HTML/CSS/JS (UI review says Gradio fights MJPEG/freeze flow) |
| torch | 2.16.0 | BSD | requires Python ≥3.11; pick CUDA wheel matching driver 595 `[VERIFY]` at install |
| faiss-cpu | 1.16.1 | MIT | optional; NumPy search enough for ~6k gallery |
| wildlife-datasets | 1.0.9 | **AGPL-3.0** | isolate or license repo AGPL |

## 4. License decision — REVISED in replan v2
Earlier draft chose MIT for our code + isolated AGPL data-prep. **New verified fact:** `ultralytics` (YOLO detector code *and* its trained weights) is **AGPL-3.0** too, and the detector is part of the shipped demo/API. Isolating two AGPL components buys little and risks non-compliance.
**Decision (owner delegated license choice):** license the repo **AGPL-3.0** (compatible with wildlife-datasets + ultralytics), keep MegaDescriptor weights (CC BY-NC 4.0) and datasets (D1 CDLA, D2 CC BY-NC-SA 4.0) **out of the repo and out of Docker images**, state non-commercial use and attribution in README + `DATA_LICENSES.md` + `MODEL_CARD.md`. This is not legal advice; the owner reads the final `DATA_LICENSES.md` once.

## 5. Live CCTV screen — owner-mandated scope addition
Master plan §2.3 says "no real-time video tracking / no live CCTV integration" out of scope. **Owner override (Q8):** we build a live screen for sources the owner controls (webcam, video file, own RTSP/HTTP stream), local only, free. Real-time **detection** (hitbox + label + FPS + timestamp); **identification** on demand (Freeze & Identify). No public/SGNP CCTV is accessible or used. Full requirements: Sprint 5 task 8 and Sprint 6 live section (incorporates security + UI reviews).

## 6. Owner decisions (locked)
| Q | Decision |
|---|---|
| Q1 | Agent-autonomous: gates = self-verified evidence + sprint report; owner async review |
| Q2 | No deadline; quality first |
| Q3 | License delegated to agent → revised to **AGPL-3.0** (section 4) |
| Q4 | Defer Telegram, CzechLynx E12, Roboflow, M5 priors (stretch only) |
| Q5 | Free resources only; no paid services; Kaggle not available |
| Q6 | Laptop-only (RTX 3050 4 GB); no Colab/Kaggle GPU |
| Q7 | `Claude chat` is enough; no other chart files |
| Q8 | Live CCTV screen with hitbox = mandatory; see section 5 |

## 7. Supporting docs in this pack
- `01-agent-runbook.md` — how the agent executes, verifies, logs and reports each sprint.
- `02-architecture-and-layout.md` — system + live-screen architecture, repo layout, configs, data flow.
- `README.md` — sprint map, rules, cut order, DO-DONE index.
- `sprint-0..6*.md`, `sprint-7-8-docs-launch.md` — the executable sprints.
- `03-risk-register.md` — risks with owner, mitigation, trigger, fallback.
