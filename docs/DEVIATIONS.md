# Deviations from `SPOTCHECK_MASTER_PLAN.md` (numbered; owner-approved where noted)

| ID | Date | Plan ref | Change | Why | Impact | Owner approval |
|---|---|---|---|---|---|---|
| D-001 | 2026-12-16 | §9, §10 | Agent-autonomous gates (self-verified evidence + sprint report); no dates/deadline; owner reviews async | Owner Q1/Q2 | Process only | Yes (chat 2026-12-16) |
| D-002 | 2026-12-16 | §7.4, §7.6, §8 | MegaDescriptor-T-224 was pretrained on LeopardID2022 (5,373 rows, all 430 ids) → D1 in-domain (contamination) for M1/M3; D2 is clean headline; M2 clean D1 comparator; E2b audit added; model selection D2-val primary | Verified `wildlife-tools` training metadata + notebook | All D1 M1/M3 numbers labelled contaminated; D2 results are clean but small | Yes (ML review accepted in replan v2) |
| D-002a | 2026-01-01 | §7.2 | D1 has zero timestamps → pHash near-dup clustering is the group unit (no burst/date); holdout after `<3` filter (45/45/208 D1; 11/11/50 D2); multi-identity file rules | Raw COCO JSON verified (date_captured None) | Split protocol implementation | Yes (replan v2) |
| D-003 | 2026-12-16 | §4.4 | D1 licence conflict: LILA page CDLA-Permissive-1.0 vs COCO JSON CC BY-NC-ND 2.0 → conservative research-only, no redistribution of images/crops/degraded copies | Raw JSON `licenses` field | Dataset use restrictions | Yes (replan v2) |
| D-004 | 2026-12-16 | §8, §7.8 | E1–E3 run on validation only; test partitions read only by allowlisted final scripts (`make final-eval`/`--final`) with frozen configs + ledger `results/test_access_log.jsonl`; E1/E2/E3 master wording "val/test" | Test-set hygiene | All dev numbers validation-only; final test tables via final-eval | Yes (replan v2) |
| D-005 | 2026-12-16 | §4.4/§16.4 | Repo licence AGPL-3.0 (whole repo), datasets/weights never redistributed/Dockerised | Verified ultralytics + wildlife-datasets both AGPL-3.0 | Licence file + notices | Yes (owner delegated Q3) |
| D-006 | 2026-12-16 | §2.3 | Live CCTV-style screen with real-time detection hitbox + Freeze & Identify is in scope (owner webcam/video file/own RTSP only) | Owner Q8 | Sprint 5A/6 scope added | Yes (owner) |
| D-007 | 2026-12-16 | §9 | Deferred: Telegram bot, CzechLynx E12, Roboflow fallback, M5 priors (stretch only after G7 with owner OK) | Owner Q4; no Kaggle credentials | Not built in this run | Yes (owner) |
| D-008 | 2026-12-16 | §9 | Sprint 5 split into 5A (detector/pipeline/live v1/E10) + 5B (M4/match view/E9/E11); detector v0 + hitbox spike in Sprint 2; runbook/evidence plumbing added | Sequencing / de-risk (planner + ML reviews) | Sprint structure | Yes (replan v2) |
| D-009 | 2026-01-01 | §17.4 | Results table adds `contaminated` label + clean D2 column | D-002 | Docs | Yes (replan v2) |
