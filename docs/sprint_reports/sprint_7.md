# Sprint 7 — Docs, verification, launch pack — Gate G7 report (2027-01-01)

**Gate verdict: PASS** (`results/gates/g7.json`).

## Done
- `README.md`: pitch, contamination warning, quick start, results tables (val, final test, robustness, detector, viewpoint, E9), live-screen description, limitations, docs index, licence & citations.
- `docs/HOW_IT_WORKS.md`: plain-language walkthrough with Mermaid pipeline, data facts, splits, models/training, calibration/abstention, robustness, detector/viewpoint, live screen, failure analysis, **10 interview Q&As**, honest flags.
- `docs/ETHICS_AND_LIMITS.md`, `docs/MODEL_CARD.md`, `docs/FAILURE_ANALYSIS.md`, `docs/FRESH_CLONE.md`, `docs/LAUNCH_PACK.md`, `docs/OWNER_MANUAL_CHECKS.md`, `docs/PROTOCOL_FREEZE.md`, `docs/EXPERIMENT_LOG.md`, `docs/DEVIATIONS.md` (D-001..D-017), `docs/VERIFY_LOG.md`, `docs/HARDWARE.md`, `docs/DATA_SETUP.md`, `docs/RESULTS.md` (auto-generated), sprint reports 0–7.
- `scripts/verify_numbers.py` (`make verify`): checks docs exist, RESULTS.md matches a fresh generation from `results/metrics/*.json`, all referenced results paths exist, no TODO/placeholder markers, final results + ledger + failures exist, no data/weights/secrets in git, result JSON metadata valid, Makefile targets present → writes `results/verify_numbers_report.txt`, exits 0.
- Tests: 70+ unit tests green; ruff + black clean; `make lint` green.
- Launch pack for owner: 60–90 s demo video shot list, blog/LinkedIn outline, feedback-only outreach template, resume bullets with measured numbers only, mock interview question list.

## Not done (owner-only or deferred)
- Owner tasks in Sprint 8: record demo video, make repo public, post, outreach, oral explain-back (see `docs/OWNER_MANUAL_CHECKS.md` / `docs/LAUNCH_PACK.md`).
- Optional/deferred (Q4): Telegram bot, CzechLynx E12, priors M5, Roboflow fallback.
- Budget-reduced items in D-012.

## Gate G7 evidence
`results/gates/g7.json` + `results/verify_numbers_report.txt` (PASS).
