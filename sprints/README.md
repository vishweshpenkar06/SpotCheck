# SpotCheck — Sprint Plan v2 (replanned 2026-12-16)

**Status: PLANNING ONLY — nothing built or downloaded yet.** Start condition: owner says "build" → Sprint 0.

Source of truth remains `../SPOTCHECK_MASTER_PLAN.md` (848 lines; §7/§8/§15 technical + DoD authority). `../SPOTCHECK_AGENT_SPEC.md` is superseded v1; `../Claude chat` is origin context (owner confirmed it is sufficient — no separate chart files). This pack (`sprints/`) is the executable replan: it overrides the master plan only where listed in §"Overrides vs master plan".

## Product in one line
Open-set leopard re-identification: image (even blurry night CCTV-style) → YOLO detection → crop → embedding → gallery search → top-3 candidates with calibrated confidence, or `UNKNOWN` / `NO_LEOPARD` / `LOW_QUALITY`, with a spot-match view for expert review — **plus a live CCTV-style screen** (own webcam / video file / own RTSP stream) drawing real-time detection hitboxes, with Freeze & Identify on demand. Research prototype; assists experts; never an enforcement tool.

## Owner decisions locked (2026-12-16)
| Q | Decision |
|---|---|
| Q1 Execution | **Agent-autonomous**: gates = self-verified evidence + sprint report; owner async review; silence = proceed |
| Q2 Deadline | **None** — quality first |
| Q3 License | **AGPL-3.0 repo** *(v2 revision: verified ultralytics is AGPL-3.0 too, besides wildlife-datasets; isolates nothing, simplest compliance)*. MegaDescriptor weights CC BY-NC 4.0 and datasets (D1 CDLA, D2 CC BY-NC-SA 4.0) never redistributed/baked into Docker; non-commercial noted |
| Q4 Scope | Defer **Telegram bot, CzechLynx E12, Roboflow fallback, M5 priors** — stretch only after G7 with owner OK |
| Q5 Resources | **Free only**; no paid services; no Kaggle credentials |
| Q6 Compute | **Laptop only** (RTX 3050 Laptop 4 GB); no Colab/Kaggle GPU |
| Q7 Charts | `Claude chat` file is enough; no other chart files |
| Q8 Live screen | **Mandatory**: real-time CCTV screen with detection hitbox — Sprint 5A (headless v1) + Sprint 6 (full UI + security) |

## Overrides vs master plan (everything else follows `SPOTCHECK_MASTER_PLAN.md`)
| Master plan | v2 override | Reason |
|---|---|---|
| §9 dated daily tasks + owner gates | Agent-autonomous gates, no deadline | Owner Q1/Q2 |
| §2.3 live CCTV out of scope | **Live CCTV screen mandatory** (Sprint 2 spike → 5A live v1 → 6 full) | Owner Q8 |
| §4.4 / §16.4 license decision | **Repo AGPL-3.0** | Verified ultralytics AGPL + wildlife-datasets AGPL |
| §8 E1/E2/E3 "val/test" | E1–E3 **validation only**; test via allowlisted `make final-eval` + ledger | Explicit test policy |
| §7.2 D1 time-aware/burst splits; holdout on all ids | D1 has **zero timestamps** → pHash clusters (audited); holdout **after** `<3` filter (45/45/208 D1); D2 library `time_split` + carved val; multi-id file rules | Verified raw COCO JSON + ML review |
| §7.4 M1 as frozen baseline | **D1 contaminated for M1/M3** (MegaDescriptor pretrained on all 430 D1 ids); D2 clean headline; M2 clean D1 comparator; **E2b** audit | Verified combined_all.csv + training notebook |
| §7.7 metrics/bootstrap | Two confidence targets, identity-cluster + paired bootstrap, ECE-15 + adaptive + Brier/NLL, worst-identity tail | ML review |
| §8 register | Added **E2b**; E9/E11 D2 clean headline; M0 pre-registered reduced protocol (no M1-pruned AUROC) | ML review |
| §9 Sprint 5 | Split **5A** (detector/pipeline/live v1/E10) + **5B** (M4/match view/E9/E11); detector v0 + spike in Sprint 2 | Sequencing / de-risk |
| §9 Sprint 6 Telegram optional | Deferred (Q4) | Owner scope |
| §12 docs | Added THIRD_PARTY_NOTICES, DEPENDENCY_LICENSES, OWNER_MANUAL_CHECKS, LAUNCH_PACK, VERIFY_LOG | Licensing/product |
| §17.4 results table | Adds `contaminated` label + clean D2 column | Contamination |

## Non-negotiable rules (full version: `01-agent-runbook.md`)
1. Never invent numbers; unrun = `NOT RUN`; every doc number traces to `results/` (`make verify`).
2. `[VERIFY]` before use → `docs/VERIFY_LOG.md`; deviations → `docs/DEVIATIONS.md` (numbered, with impact).
3. Protocol freeze after G2 (`protocol-freeze-v1`: split hashes, degrade.yaml, eval.yaml, metric definitions). Post-freeze changes need deviation + owner approval.
4. **Test-set policy:** validation only for all tuning/selection (E1–E3, E5–E8 dev, thresholds, calibration). Test partitions read **only** by allowlisted final scripts (`make final-eval`, `--final`), frozen config/checkpoint, appended to `results/test_access_log.jsonl`. E1/E2/E3 run on validation; final test numbers come from `make final-eval` (deviation from master §8 "val/test" wording logged).
5. Reproducibility: seeds 42/43/44, pinned lockfile, config hash + commit + split hash in every result JSON. Commit author = human only (no AI co-author trailer).
6. Licenses/privacy: AGPL-3.0 repo; no data/weights in git or Docker; no scraping CCTV/news/social; no real animal locations; no secrets.
7. **STOP and ask owner** before: paid anything, account/ToS/credential steps only owner can do, deleting/archiving work, pushing/publishing, system package installs, scope changes, >4 h on one blocker.

## Sprint map (order never changes; dates are indicative)
| Sprint | Goal | Experiments | Gate |
|---|---|---|---|
| **0** | Repo, AGPL license + ledgers, uv py3.12 CUDA env, hardware doc, D1+D2 downloaded & verified, unified parquet, EDA | E0 | G0 |
| **1** | Leak-proof splits (group/burst/pHash/image-atomic, D2 time-aware), metrics lib (known-answer tests), degradation module + audit | — | G1 |
| **2** | Baselines M0/M1/M2 (D1 + D2 clean), **E2b contamination/leakage audit**, E3 robustness grid, detector v0 + hitbox-on-file spike, RESULTS.md generator, **protocol freeze** | E1,E2,E2b,E3 | G2 |
| **3** | Fine-tune M3 ArcFace ± degrade_aug (laptop-only, OOM-safe), ablation, per-individual analysis | E4,E5 | G3 |
| **4** | Confidence signal (val) → threshold rule → calibration → selective prediction → `make final-eval` once → failure analysis | E6,E7,E8 | G4 |
| **5A** | Detector (YOLO11n vs YOLO26n) on grouped boxes, viewpoint options, `pipeline.identify` core, **headless live v1 with hitbox + freeze-identify**, E10 crop comparison | E10 | G5A |
| **5B** | M4 local re-ranking (kornia LightGlue/LoFTR), match view (20+ examples), E9, E11 cross-dataset D1→D2 | E9,E11 | G5B |
| **6** | Product hardening: FastAPI, Gradio upload demo, CLI, Docker, latency, fresh-clone, **full live CCTV screen (plain HTML/JS + MJPEG + security + a11y)** | — | G6 |
| **7** | Docs (HOW_IT_WORKS + interview Q&A, ETHICS, MODEL_CARD, README), `make verify` number-trace, launch pack; stretch only if owner OK | — | G7 |
| **8** | Owner launch: demo video, public repo, post, outreach, mock Q&A | — | launch |

**Cut order if behind (master §9):** E12 → Telegram → priors → E11 → M4. **Never cut:** live hitbox screen, leakage tests, protocol freeze, calibration/abstention, failure analysis, honest limitations.

## What changed in replan v2 (and why)
1. **Skills + MCPs + subagent reviews applied** — senior-computer-vision, splitting-datasets, verification-before-completion skills; Context7/web/PyPI/docs verification; 4 specialist subagents (ML engineer, planner, security auditor, UI engineer), whose key findings were independently re-verified (raw COCO JSON via partial archive read, wildlife-tools `combined_all.csv`, PyPI, GitHub).
2. **⚠ CRITICAL: MegaDescriptor was pretrained on LeopardID2022 (D1)** — verified `wildlife-tools` training notebook reads `combined_all.csv` which contains 5,373 L2022 rows covering **all 430 identities**; LeopardID102 rows = 0. → **D1 is contaminated for M1/M3** (never call M1 zero-shot; label D1 M1/M3 numbers `in-domain (pretraining-contaminated)`); **D2 (LeopardID102) becomes the clean headline benchmark**; M2 DINOv2 is the clean D1 comparator; added **E2b** (random-vs-grouped leakage inflation + M1−M2 contamination gap). Model selection/deployed embedder rule: D2 val primary.
3. **Raw D1 COCO JSON verified**: 6,795 images / 6,825 annotations / 430 known ids + 19 `"____"` rows (all on known-annotated frames → unusable as unknown GT); **`date_captured` is None for all images** (no timestamps → 10-min bursts impossible; pHash near-dup clustering becomes the group unit); viewpoints left 2,283 / right 2,219 / back 1,043 / front 902 / down 200 / null 178 (only left/right = flank); 30 double-annotated images (11 known–known, 19 known+unknown); known ids ≥3 images: 298 (55 exactly 3), <3: 132, top-10 ids = 39% of annotations; licence conflict: LILA page CDLA-Permissive-1.0 vs COCO JSON **CC BY-NC-ND 2.0** (conservative handling, D-003).
4. **D2 verified facts**: 865 = 717 labeled + 148 `No_ID`; 101 labeled folders (paper says 102); 72 ids ≥3; 19 undated rows all `No_ID`; library `time_split` leaves 34/101 ids with zero test rows → ~50 known ids after 15/15 holdout (wide CIs; report honestly).
5. **License revised MIT → AGPL-3.0** — verified `ultralytics 8.4.271` is AGPL-3.0 (code + weights) and `wildlife-datasets 1.0.9` is AGPL-3.0. LICENSE + THIRD_PARTY_NOTICES + DEPENDENCY_LICENSES are Sprint 0 deliverables; datasets/weights never redistributed/Dockerized.
6. **Test-set policy made explicit** (no contradiction between Sprint 4 "once" and Sprint 5 test needs): allowlisted final scripts + ledger + frozen configs; E1/E2/E3 val-only with deviation logged.
7. **Split protocol rewritten for the real data**: file-atomic (`image_id` = path) groups, pHash clustering (threshold visually audited on 50 pairs; no model-derived clustering), <3 filter before 15/15 identity holdout (45/45/208 D1; 11/11/50 D2), multi-identity file rules, D2 library `time_split` + carved val_known, 3 seeds, leakage tests.
8. **Metrics hardened**: dual confidence targets (`p_known` vs `p_correct`), identity-cluster bootstrap + paired bootstrap + across-seed std, ECE-15 + adaptive bins + Brier/NLL, worst-identity recall tail, viewpoint-stratified metrics, open-set AUROC under degradation, **M0 pre-registered reduced protocol** (medoid gallery + stratified query sample; no M1-pruned open-set AUROC), no τ/T transfer across datasets (per-dataset val fitting; deployed τ = D2-fitted).
9. **Sprint restructure**: Sprint 2 adds detector v0 + hitbox-on-file spike + E2b (early vertical slice); Sprint 5 split into **5A** (final detector YOLO11n vs YOLO26n, viewpoint with flank classes, `pipeline.identify`, headless live v1, E10 with GT-crop vs detector-crop vs full-frame + D2 detector audit) and **5B** (M4 re-rank + recall@10 ceiling, match view, E9, E11 clean D1→D2); Sprint 6 hardens the full live screen.
10. **Live CCTV screen fully specified** (UI states/colors/hitbox drawing/keyboard/a11y + security H1–L3 + 15-check Gate G6 + pytest security cases) — plain HTML/CSS/JS served by FastAPI, not Gradio; capture thread latest-frame `CAP_PROP_BUFFERSIZE=1` + separate inference thread + MJPEG latest-JPEG; freeze in memory; synthetic test clip from D2 `No_ID` stills.
11. **Training adjusted for 4 GB / real data**: P=8 K=3 batch 24 accum 2 (K=3 covers the 55 ids with exactly 3 images; replacement when n_i<K), OOM auto-halve K then P, crop caches 256/512 to avoid 2,400 px decode with 3 workers, 30 epochs patience 6, min viable = both augs × seed 42 (then 43/44); deployable embedder choice on D2 val.
12. **Runbook + evidence plumbing added**: `PROGRESS.md`, `VERIFY_LOG.md`, `DEVIATIONS.md`, `EXPERIMENT_LOG.md`, result JSON metadata schema, `results/gates/gN.json`, `make gate N`, `make verify`, test-access ledger, commit/tag discipline, blocker playbook.
13. **Deferred items removed from active sprints** (Roboflow auto-fallback, E12, Telegram) — need owner OK. Stale dates/Colab/license lines removed.
14. **Sprint 0 expanded**: Docker/webcam availability checks, dependency license ledger, committed `data/manifests/MANIFEST.sha256`, corruption list, contamination audit file, `is_unlabeled` rule tests.

## Files in this pack
| File | Content |
|---|---|
| `README.md` | this index |
| `00-analysis-verified-facts.md` | everything verified live + licenses + decisions + scope override |
| `01-agent-runbook.md` | how the agent executes/verifies/logs/reports; test policy; blocker playbook; make targets |
| `02-architecture-and-layout.md` | system + live architecture diagrams, repo layout, data contract, API/schema, configs |
| `03-risk-register.md` | risks R1–R16 with mitigation/fallback |
| `sprint-0-setup-and-data.md` | setup, env, D1/D2, EDA, G0 |
| `sprint-1-splits-metrics-degradation.md` | splits, metrics, degradation, G1 |
| `sprint-2-baselines-robustness.md` | M0/M1/M2, E1–E3, freeze, spike, G2 |
| `sprint-3-finetuning.md` | M3 ArcFace ablation, G3 |
| `sprint-4-openset-calibration.md` | E6–E8, final-eval, failures, G4 |
| `sprint-5a-detector-pipeline-live-v1.md` | detector, viewpoint, pipeline, live v1, E10, G5A |
| `sprint-5b-rerank-matchview-crossdataset.md` | M4, match view, E9, E11, G5B |
| `sprint-6-product-hardening.md` | API, Gradio, CLI, Docker, full live screen, G6 |
| `sprint-7-8-docs-launch.md` | docs, verify, launch pack, G7, DoD |

## Verified facts snapshot (full detail: `00-analysis-verified-facts.md`)
- Machine: RTX 3050 **4096 MiB**, driver 595.104.02 / CUDA 13.2, i7-12700H, 15 GiB RAM, 525 GB free, `uv 0.13.6`, system Python 3.14.8 (don't use), HF token cached, no Kaggle.
- **Contamination (verified):** MegaDescriptor training metadata `combined_all.csv` has 5,373 LeopardID2022 rows / all 430 ids; 0 LeopardID102 rows → D1 contaminated for M1/M3; **D2 is the clean headline benchmark**; D1 clean for M0/M2.
- D1 LeopardID2022 raw COCO JSON: 6,795 images / 6,825 annotations / 430 known ids + 19 `"____"` (known-annotated frames only); **0 dates**; viewpoints left 2,283 / right 2,219 / back 1,043 / front 902 / down 200 / null 178; 30 double-annotated images; 298 ids ≥3 (55 exactly 3), 132 <3; top-10 ids 39%; licence conflict LILA CDLA-Permissive-1.0 vs JSON CC BY-NC-ND 2.0.
- D2 LeopardID102: 865 = 717 labeled + 148 `No_ID`; 101 labeled folders (paper 102); 72 ids ≥3; 19 undated (all No_ID); library `time_split` leaves 34/101 with zero test rows; CC BY-NC-SA 4.0; no bbox/viewpoint.
- Models/libs: timm 1.0.32 Apache-2.0; MegaDescriptor-T-224 CC BY-NC 4.0 (Swin-T, norm 0.5, contaminated on D1); DINOv2 `vit_small_patch14_dinov2.lvd142m` (384-d, native 518; licence check at install); ultralytics 8.4.271 AGPL-3.0 (yolo11n.pt + yolo26n.pt, YOLOE/YOLO-World); kornia 0.10.0 Apache-2.0 (LightGlue/LoFTR; `lightglue` PyPI 404); fastapi 0.170.9; gradio 6.34.0; torch 2.16.0; wildlife-datasets 1.0.9 AGPL-3.0.
- Folder currently: only `Claude chat`, `SPOTCHECK_AGENT_SPEC.md`, `SPOTCHECK_MASTER_PLAN.md` + this `sprints/` pack. No code/data/git yet.

## Agents/skills/MCPs used for this replan
- **Skills** (via skill_router): `senior-computer-vision`, `splitting-datasets`, `verification-before-completion`.
- **Subagents:** `ml-engineer` (ML plan review), `general` (plan/runbook review), `security-auditor` (live-screen security), `ui-engineer` (live-screen UX + G6 checklist).
- **MCPs/tools:** Context7 docs router, web search, GitHub API + raw source (wildlife-datasets, LightGlue), PyPI metadata, HF API, LILA page; Basic Memory + agentmemory for persistence.
