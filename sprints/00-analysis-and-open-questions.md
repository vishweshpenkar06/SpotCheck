# 00 — Analysis of everything in this folder + open questions

## What exists (only 3 files, verified by reading all of them)
| File | What it is | Verdict |
|---|---|---|
| `Claude chat` (133 lines) | Origin story: user asked Claude for a CV portfolio idea → "Shazam for leopards" → dataset hunt → asked for spec → asked for full plan | Context only. No technical content beyond the two plans. |
| `SPOTCHECK_AGENT_SPEC.md` (330 lines) | Spec v1: 10 phases, repo layout, rules | Superseded. Master plan §intro says it replaces this. Keep for history, don't execute. |
| `SPOTCHECK_MASTER_PLAN.md` (848 lines) | Complete brief: product, data (§4), arch (§3,7), experiments E0–E12 (§8), dated sprints Dec 17 2026→Feb 14 2027 (§9), gates G0–G7 (§10), testing/docs/risks/licenses, prompt templates | **Source of truth.** Well-formed; load-bearing claims spot-checked true (see README). |

**Not present:** any code, dataset, charts/images, `git` repo, accounts config. "Charts on the cloud" (user msg) — none found locally; master plan contains the architecture/experiment charts as text+mermaid. → Q7.

## What has to be built (end state, master §7/§15)
`spotcheck/` repo: data layer (unified parquet, leak-proof open/closed splits) → degradation module (9 transforms × severity 1–5) → models M0 SIFT / M1 MegaDescriptor frozen / M2 DINOv2 frozen / M3 fine-tuned ArcFace (±degrade_aug) / M4 LightGlue re-rank → open-set abstention + temperature/isotonic calibration → YOLO11n detector + viewpoint handling → match-view explainability → `pipeline.identify()` + FastAPI + Gradio + CLI + Docker → docs (RESULTS auto-generated, HOW_IT_WORKS, ETHICS, MODEL_CARD) → 20-case failure analysis. Experiments E0–E11 (+E12 optional), all numbers from `results/metrics/*.json`.

## Key design decisions already locked by the plan (agent re-derives nothing)
- Primary data D1 LeopardID2022 (bbox+viewpoint+timestamps), secondary D2 LeopardID102 (717 imgs/102 ids + 148 unlabeled — unlabeled ≠ unknown, never used as GT unknowns).
- Splits: identity-level holdout 15% U_val + disjoint 15% U_test; knowns time/group-aware (burst=10 min or near-dup cosine>0.95); ids with <3 images excluded from main exp (counted).
- No horizontal flip in training (flank identity!). Degradation-aug is the ablation that matters.
- Confidence signal (top1 / margin / softmax-T) and threshold τ picked **on validation only**; test run once, frozen.
- No Mumbai/CCTV data exists publicly → CCTV is simulated (§7.3); identity accuracy never claimed on CCTV clips.

## Risks the plan itself flags (master §13) + my additions
1. **4 GB VRAM** (confirmed) → Swin-T@224, AMP, batch 16→accum, auto-halve on OOM; Colab fallback decides Sprint 3. From Sprint 2, frozen-model results exist even if M3 never trains.
2. **LeopardID2022 download** may need manual LILA/GCP steps → Sprint 0 fallback documented; STOP if account/ToS needed (Q5).
3. **Licenses**: wildlife-datasets AGPL-3.0, MegaDescriptor CC BY-NC, LeopardID2022 CDLA → owner decision Q3 before public.
4. **RAM pressure**: 11 GiB already used, 6.3 GiB swap active today → cap `num_workers` 4, avoid loading dataset in RAM.
5. **Owner-explains-project risk** (plan §13): in autonomous mode, mitigate with HOW_IT_WORKS + interview Q&A in Sprint 7, written for owner, agent quizzes him — still owner work, scheduled not daily.

## Open questions for owner (agent recommends a default; answer or say "go with defaults")
See the question prompt sent with this pack. Blocking before Sprint 0: Q1 execution mode, Q2 deadline/exams, Q3 license, Q4 scope cuts, Q5 accounts/dataset access, Q7 charts location.

## Owner decisions (2026-12-16)
- Q1 agent-autonomous gates ✓ · Q2 no deadline, quality first ✓ · Q3 license: agent chose MIT own code + AGPL lib isolated to data-prep, NC weights never redistributed ✓ · Q4 defer all optional ✓ · Q5 free resources only, no paid ✓ · Q6 laptop-only, no Colab/Kaggle GPU ✓
- Q7 charts: owner confirmed A — `Claude chat` file is enough; no separate chart files exist/needed. ✓ CLOSED
- Q8 live screen: owner added real-time CCTV screen with live detection hitbox (2026-12-16). Overrides master §2.3 out-of-scope for *live CCTV integration* — we build a live screen for owner's own webcam/file/RTSP stream; no SGNP/public CCTV is accessible or used. Detection real-time, identification on freeze-frame. In sprints: Sprint 5 task 8 (smoke), Sprint 6 live section (full screen).
