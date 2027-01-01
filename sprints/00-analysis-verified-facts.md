# 00 — Analysis + Verified Facts (replan v2, 2026-12-16)

Planning only. Nothing in `SpotCheck/` has been built or downloaded. Folder holds: `Claude chat` (origin context — owner confirmed enough, no separate chart files), `SPOTCHECK_AGENT_SPEC.md` (superseded v1), `SPOTCHECK_MASTER_PLAN.md` (source of truth), and this `sprints/` pack.

## 1. Machine (verified live)
| Item | Value | Consequence |
|---|---|---|
| GPU | NVIDIA RTX 3050 Laptop **4096 MiB**, driver 595.104.02, max CUDA 13.2 | ~4 GB shared by detector + embedder + live stream |
| CPU / RAM | i7-12700H (20 threads), 15 GiB RAM (11 GiB used, swap active) | `num_workers` 3–4; pre-crop cache — do not decode 2400 px JPEGs × 4 workers |
| Disk | 525 GB free on `/home` | enough for ~8.5 GB D1 + ~0.8 GB D2 + checkpoints |
| OS | Nobara Linux 44, KDE Wayland | headless scripts (`MPLBACKEND=Agg`), browser UI |
| Python | system 3.14.8 (must NOT use), `uv 0.13.6` | `uv venv --python 3.12 .venv` |
| Accounts | HF token cache present, **no Kaggle** | D2 via HF works; CzechLynx E12 deferred |

## 2. Data facts (verified 2026-12-16 from raw sources)
### ⚠ CRITICAL FINDING — MegaDescriptor was pretrained on LeopardID2022 (D1)
- `wildlife-tools/baselines/training/MegaDescriptor-T-224.ipynb` reads `baselines/data/metadata/combined/combined_all.csv` (verified).
- `combined_all.csv` contains **5,373 LeopardID2022 rows covering all 430 D1 identities**, all split `train`; **LeopardID102 rows = 0** (verified). WACV 2024 WildlifeDatasets paper: MegaDescriptor trained on all 29 public datasets incl. LeopardID2022.
- **Consequence:** D1 is **NOT a clean benchmark for M1 (MegaDescriptor) or M3 (fine-tuned from M1)** — every D1 identity, including any U_val/U_test holdout, was seen in M1's pretraining. D1 stays clean for **M0 (SIFT)** and **M2 (DINOv2)** (generic LVD-142M unsupervised pretraining; no identity labels). **LeopardID102 (D2) is the clean headline benchmark for M1/M3/M4** (small: 717 labeled frames / 101 identity folders).
- **Rules:** never call M1 "zero-shot"; every D1 M1/M3 number labelled `in-domain (pretraining-contaminated)`; add E2b contamination/leakage audit (M1−M2 gap on D1 vs D2; random vs grouped split inflation); model selection for the final deployed embedder uses **D2 validation (clean)** as primary, D1 validation as secondary; report both everywhere. Logged as D-002 in `DEVIATIONS.md`.

### LeopardID2022 — LILA/WildMe (D1), raw COCO JSON verified via partial archive read
- Archive: `leopard.coco.tar.gz` (~8.5 GB), Azure/GCP/AWS URLs (Azure used by loader). Inside: `leopard.coco/annotations/instances_train2022.json` (30.7 MB, extracted and parsed), `leopard.coco/images/train2022/`.
- **Images 6,795; annotations 6,825; categories 1 (`leopard`); identities 431 incl. `"____"` → 430 known identities + 19 `"____"` annotations.**
- **6,795 files / 6,825 annotations:** 30 images carry 2 annotations — 11 known–known (10 distinct identity pairs + 1 same-id duplicate box) and 19 known + `"____"`. All `"____"` rows sit on frames that also have a known animal → **cannot be used as an open-set unknown test set**; drop them from identity splits.
- **`date_captured` is `None` for all 6,795 images** → no timestamps in D1; 10-min bursts impossible on D1 → near-duplicate (pHash) clustering is the primary group unit; `(identity, date)` impossible.
- **Viewpoints (`viewpoint`)**: left 2,283 · right 2,219 · back 1,043 · front 902 · down 200 · null 178. Only left/right define a flank; back/front/down/None are `other`.
- **Bounding boxes** `bbox [x,y,w,h]` in pixels; images max side 2,400 px.
- **Identity counts per identity (known rows 6,806):** 430 known ids; ≥3 sightings: **298 ids** (55 with exactly 3); <3: 132 ids; top-10 ids hold **39%** of all annotations (long tail; min 1, max 411, median 4).
- **License conflict:** LILA page says **CDLA-Permissive-1.0**; the COCO JSON `licenses` field says **CC BY-NC-ND 2.0** (Attribution-NonCommercial-NoDerivs). Conservative handling: research/portfolio use only, **do not redistribute images or derived crops/degraded copies**, cite both + both URLs in `DATA_LICENSES.md`, log D-003. No legal advice.
- `wildlife-datasets` 1.0.9 loader (verified source): `datasets.LeopardID2022` → `create_catalogue_wildme("leopard", 2022)` → columns `image_id, identity, path, bbox [x,y,w,h], date, segmentation, orientation (= viewpoint), species`; `"____"`→`"unknown"`; `date "NA"`→NaN; `path` duplicates for the 30 double-annotation images; `image_id` is a re-indexed row id (not COCO image id) — keep own stable `path`/file key for grouping.

### LeopardID102 — WildCAT / HF (D2), HF page verified (zip directory stats from ML review — re-verify Sprint 0)
- HF `WildCAT-Datasets/LeopardID102`: 717 labeled images of 102 leopards (from the "Spotted" paper, arXiv 2607.00804) + 148 additional unlabeled (`No_ID`) images = 865 images; single file `LeopardID102.zip` 815 MB; **license CC BY-NC-SA 4.0**; DOI 10.57967/hf/9288; HF viewer shows 866 rows vs 865 actual (`[VERIFY]` at download).
- ML review of the zip: **865 images = 717 labeled + 148 `No_ID`; 101 labeled identity folders (paper says 102); 72 ids ≥3 (62 ≥4); 19 undated rows (all `No_ID`); library `time_split` (per-identity date split) leaves 34/101 labeled ids with zero test rows**; full camera-trap frames; no bbox; no viewpoint.
- `wildlife-datasets` 1.0.9 `datasets.LeopardID102` (source verified): downloads via `huggingface_hub.hf_hub_download`, df columns `image_id, identity, path, date, species, camera, time_split`; `No_ID`→`"unknown"`; `date` parsed from filenames; `time_split` added by `TimeProportionSplit(ratio=0.8, identity_skip="unknown")`.
- **Clean-benchmark consequences:** D2 has only 72 ids with ≥3 images → 15/15 holdout leaves ~11 U_val + 11 U_test + 50 known (wide CIs — report them); 34/101 have no test rows under library time split; D2 full-frame vs detector-crop must be reported separately; detector trained on D1 (no D2 boxes) → D2 detection recall reported separately from ID accuracy.

## 3. Models / libraries (PyPI checked 2026-12-16)
| Package | Latest | License | Notes |
|---|---|---|---|
| timm | 1.0.32 | Apache-2.0 | `timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", pretrained=True, num_classes=0)`; norm 0.5/0.5; CC BY-NC 4.0; **contaminated on D1** |
| timm DINOv2 | — | timm HF config shows `cc-by-nc-4.0`, other pages Apache-2.0 → record actual | `vit_small_patch14_dinov2.lvd142m`, 384-d, native 518×518 fixed input; `img_size=224` `[VERIFY]`; ImageNet norm via `resolve_model_data_config`; **clean D1 comparator** |
| ultralytics | 8.4.271 | **AGPL-3.0** | `yolo11n.pt` available; **YOLO26n** (Jan 2026; 40.9 vs 39.5 mAP@50-95 @640, lower CPU latency, drop-in API) → test both; YOLOE / YOLO-World open-vocab (`set_classes(["leopard"])`) |
| kornia | 0.10.0 | Apache-2.0 | LightGlue / LoFTR (preferred; `lightglue` PyPI = 404; cvg/LightGlue repo Apache-2.0 install-from-git fallback) |
| fastapi | 0.170.9 | MIT (verify) | Python ≥3.11 |
| gradio | 6.34.0 | Apache-2.0 (verify) | upload demo only; live screen = plain HTML/CSS/JS |
| torch | 2.16.0 | BSD | Python ≥3.11; CUDA wheel for driver 595 `[VERIFY]` |
| faiss-cpu | 1.16.1 | MIT | optional (NumPy search enough for ~6k gallery) |
| wildlife-datasets | 1.0.9 | **AGPL-3.0** | classes `LeopardID2022`, `LeopardID102`; splits `ClosedSetSplit, OpenSetSplit, DisjointSetSplit, TimeProportionSplit, TimeProportionOpenSetSplit, TimeCutoffSplit, RandomProportion, analyze_split`; `TimeProportionSplit` needs `date`, groups per identity by observation date, single-date ids stay in train; `unknown_name="unknown"` |
| OpenCV | — | Apache-2.0 | SIFT, VideoCapture, drawing |

## 4. License decision — REVISED in replan v2
Verified: `wildlife-datasets` AGPL-3.0 **and** `ultralytics` AGPL-3.0 (code + YOLO weights). **Decision (owner delegated Q3): license the repo AGPL-3.0.** MegaDescriptor weights (CC BY-NC 4.0), YOLO weights (AGPL), datasets (D1 ambiguous CDLA / CC BY-NC-ND 2.0; D2 CC BY-NC-SA 4.0) are **never redistributed or baked into Docker**; non-commercial research framing stated in README, `DATA_LICENSES.md`, `THIRD_PARTY_NOTICES.md`, `MODEL_CARD.md`. Not legal advice; owner reads `DATA_LICENSES.md` once before public release.

## 5. Live CCTV screen — owner-mandated scope addition (Q8)
Master plan §2.3 says no real-time/live CCTV integration; **owner override:** build a live screen for sources the owner controls (webcam, video file, own RTSP/HTTP stream), local only, free. Real-time **detection** (hitbox + label + FPS + timestamp); **identification** on demand (Freeze & Identify). No public/SGNP CCTV is accessible or used. Since no real leopard clips exist, the smoke/test clip is built as a **synthetic pan/zoom clip from D2 `No_ID` stills** (local only, labelled synthetic). Full requirements: Sprint 2 (hitbox-on-file spike), Sprint 5A (headless live v1), Sprint 6 (full UI + security).

## 6. Owner decisions (locked)
| Q | Decision |
|---|---|
| Q1 | Agent-autonomous gates (self-verified evidence + sprint report; owner async review) |
| Q2 | No deadline; quality first |
| Q3 | License delegated → **AGPL-3.0** (section 4) |
| Q4 | Defer Telegram, CzechLynx E12, Roboflow, M5 priors (stretch only after G7, owner OK) |
| Q5 | Free resources only; no paid; no Kaggle |
| Q6 | Laptop-only (RTX 3050 4 GB); no Colab/Kaggle GPU |
| Q7 | `Claude chat` is enough; no other chart files |
| Q8 | Live CCTV screen with hitbox = mandatory (section 5) |

## 7. Supporting docs in this pack
- `01-agent-runbook.md` — execution, verification, evidence, logging, reporting, blocker playbook, make targets.
- `02-architecture-and-layout.md` — system + live architecture, repo layout, data/API contracts, configs, eval protocol notes.
- `03-risk-register.md` — risks + mitigations + fallbacks.
- `README.md` — sprint map, rules summary, v2 changelog, file index.
- `sprint-0..7-8*.md` — executable sprints (5 split into 5A/5B).
