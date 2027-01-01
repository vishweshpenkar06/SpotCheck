# SpotCheck — Sprint Execution Pack

**Status: PLANNING ONLY. Nothing built yet.** Owner decisions locked 2026-12-16 (below); Sprint 0 may start on owner's next "build" go-ahead. No hard deadline — sprint order never changes, dates in sprint files are indicative only.

Source of truth: `../SPOTCHECK_MASTER_PLAN.md` (848 lines, replaces `../SPOTCHECK_AGENT_SPEC.md`).
`SPOTCHECK_AGENT_SPEC.md` is v1 — do not execute it separately; this pack + master plan §7/§8 override it where they differ.

## Product in one line
Open-set leopard re-ID: image → detect → crop → embed → gallery search → top-3 + calibrated confidence, or `UNKNOWN` / `NO_LEOPARD` / `LOW_QUALITY`, with a spot-match view for expert review — plus a **live CCTV-style screen** (webcam/file/stream) drawing a real-time detection hitbox, with freeze-and-identify on demand. Research prototype, not enforcement.

## Owner decisions locked 2026-12-16
| Q | Decision |
|---|---|
| Q1 Execution | **Agent-autonomous**: gates = agent self-verification + evidence; owner reviews async |
| Q2 Deadline | **None.** "Give it your all, build by yourself." Dates indicative; quality > speed |
| Q3 License (agent chose) | **Own code MIT; `wildlife-datasets` (AGPL) isolated to data-prep step only; MegaDescriptor (CC BY-NC) + datasets never redistributed, NC stated in README** |
| Q4 Scope | **Defer all optional**: Telegram, CzechLynx E12, Roboflow, M5 priors = stretch only |
| Q5 Resources | **Free only.** Owner provides free resources; never paid GPU/services. No Kaggle creds → no CzechLynx |
| Q6 Compute | **Laptop only (RTX 3050 4 GB). No Colab/Kaggle GPU.** M3 must fit local VRAM/time; extra seeds only if budget allows |
| Q8 Live screen (added 2026-12-16) | **Owner-requested real-time CCTV screen with live detection hitbox — mandatory in-scope** (overrides master §2.3 out-of-scope). Sources: own webcam / video file / own RTSP stream. See Sprint 5 task 8 + Sprint 6 live section |

## Execution model (differs from master plan §9 — owner-approved)
Master plan assumes owner does daily tasks + pauses at 8 gates. Owner instruction: *"build from start to end yourself, fix the dataset yourself."*
Adopted model:

- **Agent does all [A] + all mechanical [H] work** (setup, downloads, cleaning, code, training, docs, Docker).
- **Gates = agent self-verification with saved evidence** (`results/`, test output, sprint report). Agent proceeds to next sprint on pass; writes report to `docs/sprint_reports/sprint_N.md`.
- **Owner only**: (a) account/ToS clicks only he can do, (b) recording demo video, (c) reading final docs, (d) outreach. Async review — silence after a report = proceed, **except** explicit STOP items below.
- **STOP-and-ask**: pushing public, spending >4h on one blocker, changing eval protocol after freeze, any real-animal/location data, anything paid.

## Non-negotiable rules (master §1)
1. Never invent numbers. Unrun = `NOT RUN`. Every doc number traces to a file in `results/`.
2. `[VERIFY]` items checked against installed lib/docs before use; deviations → `docs/DEVIATIONS.md`.
3. No scraping CCTV/news/social. No redistributing datasets/weights. No exact animal locations.
4. Protocol (§7.2 splits, §7.3 degrade params, §7.8) frozen after Sprint 2 gate. Test set touched only by `make final-eval`.
5. Seeds 42/43/44, pinned deps, config + git hash saved per run.

## Sprint map
| Sprint | Goal | Experiments | Gate |
|---|---|---|---|
| 0 | Repo, env (uv+Py3.12+CUDA), hardware doc, datasets D1+D2 downloaded & verified | E0 | G0 |
| 1 | Leak-proof splits + metrics lib + degradation module | — | G1 |
| 2 | Frozen baselines M0/M1/M2 + robustness grid, protocol freeze | E1,E2,E3 | G2 |
| 3 | Fine-tune M3 (ArcFace, ±degrade_aug ablation) | E4,E5 | G3 |
| 4 | Open-set confidence, calibration, selective prediction, final-eval, failures | E6,E7,E8 | G4 |
| 5 | YOLO11n detector, viewpoint, M4 re-rank, match view, cross-dataset + live-detection smoke clip | E9,E10,E11 | G5 |
| 6 | pipeline.py + FastAPI + Gradio + CLI + Docker + **live CCTV screen (hitbox + freeze-identify)** | — | G6 |
| 7 | Docs (HOW_IT_WORKS/ethics/model card); stretch only if green: E12/Telegram | E12 opt | G7 |
| 8 | Owner launch (video, public repo, post) — agent preps only, no date | — | launch |

Cut order if behind (master §9): E12 → Telegram → M5 priors → E11 → M4. Live screen is owner-mandatory — cut M4/E11 before it, never the live hitbox itself. Never cut: leakage tests, protocol, calibration, failure analysis, limitations.

## Verified facts (checked 2026-12-16, re-check in Sprint 0)
- Machine: RTX 3050 Laptop **4096 MiB confirmed** (`nvidia-smi`), driver 595.104.02 / CUDA 13.2 max, i7-12700H, 15 GiB RAM, **525 GB free disk**. System Python 3.14.8 — must NOT use; `uv 0.13.6` present.
- LeopardID2022 (LILA): 6,795 photos, 430 individuals, **bounding boxes + viewpoints**, COCO JSON, CDLA-permissive, ~8 GB via GCP/AWS/Azure.
- MegaDescriptor-T-224: Swin-T, `hf-hub:BVRA/MegaDescriptor-T-224`, norm 0.5/0.5, **CC BY-NC 4.0**.
- HF cache/token exists locally; **no Kaggle credentials** (`~/.kaggle` absent) → CzechLynx deferred.
- Folder today: only the 2 plans + `Claude chat`. No code, no data, not a git repo. Q7 resolved: owner confirmed `Claude chat` file is sufficient (no separate chart files).

## Per-sprint report (mandatory)
`docs/sprint_reports/sprint_N.md`: done+commit hashes / not-done+why / results (paths+numbers from files) / deviations / risks / owner-review list / [VERIFY] outcomes.
