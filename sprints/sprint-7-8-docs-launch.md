# Sprints 7–8 — Docs, verification, launch prep (no hard deadline)
Master ref: §12, §13, §14, §15, §16.4/16.5. Gates: **G7**, then launch (owner-driven).

## Sprint 7 (agent) — docs + numeric traceability + polish
### 7.1 `docs/HOW_IT_WORKS.md` (owner-facing learning doc)
- Plain-language + Mermaid diagrams: problem, pipeline (incl. live screen), why group-aware/leak-proof splits, closed vs open set, embeddings + ArcFace, calibration & abstention, how to read risk-coverage/AURC, per-experiment findings (E0–E11), what could go wrong.
- **Interview Q&A** (master §12.3, 10 questions) with short honest answers: splits leakage, open vs closed, ArcFace vs softmax/triplet, abstention threshold choice + data used, ECE limits, risk-coverage for a wildlife officer, worst degradation + why, failure modes + Mumbai data, ethics, 6-month next steps.
- Flags anything the agent is unsure about.

### 7.2 Docs set
- `docs/ETHICS_AND_LIMITS.md` (master §17.5 adapted; incl. live screen privacy: own sources only, no storage default, no location disclosure, prototype framing, non-commercial weights).
- `docs/MODEL_CARD.md` (intended use, data, metrics, robustness, failure modes, license, known limits: public Botswana/Zimbabwe datasets ≠ Mumbai; D2 has no GT boxes; calibration val size).
- `README.md`: 2-sentence pitch, demo GIF/screenshot placeholder, quickstart (`make setup`, `make models`, `make data`, `make demo`, `make live`), generated results table (from `results/`), limitations paragraph, ethics link, citations (WildlifeDatasets WACV 2024, MegaDescriptor cards, WildlifeReID-10k, LeopardID2022/WildMe + BPCT, LeopardID102 "Spotted" arXiv 2607.00804, leopard-ID ArcFace arXiv 2411.01962, Ultralytics YOLO, kornia/LightGlue), license (AGPL-3.0) + third-party notices + NC data/weights note.
- `docs/DATA_LICENSES.md`, `THIRD_PARTY_NOTICES.md`, `docs/EXPERIMENT_LOG.md`, `docs/DEVIATIONS.md`, `docs/VERIFY_LOG.md` complete; `docs/OWNER_MANUAL_CHECKS.md` (webcam/RTSP real-device checks, demo video steps).
- `docs/HOW_TO_RUN.md` or README section: live screen sources, security notes, snapshot/record, outputs dir.
- `docs/RESULTS.md` regenerated one last time via `make report`.
- Failure analysis final check (20 rule-selected cases, captions).

### 7.3 Numeric traceability + repo hygiene
- `scripts/verify_numbers.py` (`make verify`): (a) every metric mentioned in README/HOW_IT_WORKS/MODEL_CARD/RESULTS exists in a `results/` JSON within rounding; (b) any unrun claim is `NOT RUN`; (c) no secrets/data/checkpoints tracked (`git ls-files` checks); (d) `DATA_LICENSES`/`THIRD_PARTY_NOTICES`/`LICENSE` exist; (e) links/citations present. Exit 0 + report saved `results/verify_numbers_report.txt`.
- Secret scan clean (gitleaks/pre-commit); `pip-audit` clean or exceptions documented; `make test`, `make lint`, `make gate 7` green; final `ruff`/`black`.

### 7.4 Optional stretch (ONLY if all gates 0–6 passed and owner confirms; Q4 deferred)
- E12 CzechLynx (needs Kaggle creds from owner), Telegram bot (token env-only), M5 priors. Do NOT start unasked.

### 7.5 Owner launch pack (agent drafts, owner executes)
- 60–90 s demo-video shot list & script (master §16.5; open with live CCTV screen hitbox → Freeze & Identify → match view / UNKNOWN → robustness curve → honest limits → repo link).
- Blog/LinkedIn post outline; outreach message template (feedback-only ask, no implied endorsement); resume/LinkedIn bullet template with **real numbers only** (placeholders referencing results files); 3-sentence "what I built / what's new / what's limited".
- Mock interview: 10 Q&A from HOW_IT_WORKS; agent quizzes owner; note gaps.

## Sprint 8 (owner-driven; agent supports on request)
1. Owner: record demo video (live screen + hitbox → freeze-identify → match view + UNKNOWN → robustness curve); make repo public, set About/topics, pin; decide anything left.
2. Agent: tag release, release notes, final CI green, `make report`/`make verify` artifacts.
3. Owner: post/blog, send demo to wildlife researchers/Mumbaikars-for-SGNP/CWS for **feedback**; update resume/LinkedIn with measured results only.
4. Owner: read HOW_IT_WORKS aloud; list sentences he cannot explain; agent rewrites them.

## Gate G7 acceptance (`docs/sprint_reports/sprint_7.md`, `results/gates/g7.json`)
| # | Criterion | Evidence |
|---|---|---|
| G7.1 | All docs exist per master §12 | `docs/*`, `README.md` |
| G7.2 | `make verify` exits 0; every number traces to results; `NOT RUN` honest | `results/verify_numbers_report.txt` |
| G7.3 | Secret scan + pip-audit clean or documented; no data/checkpoints tracked | `results/logs/security_check.log`, `git ls-files` |
| G7.4 | Fresh-clone sequence verified end-to-end (setup→models→test→demo→live on sample clip) | `docs/FRESH_CLONE.md`, logs |
| G7.5 | Owner launch pack drafted; mock Q&A run with owner notes | `docs/LAUNCH_PACK.md` |
| G7.6 | Optional stretch NOT started unless owner approved | note in report |
| G7.7 | `make gate 7` exits 0; tag `gate-g7` | `results/gates/g7.json` |

## Definition of done (master §15 — all must be evidence-linked at G7)
- [ ] Fresh clone `make setup`, `make test` pass; CPU CI green.
- [ ] D1 + D2 verified; licenses recorded.
- [ ] Leakage tests pass; open-set protocol implemented; splits committed with hashes; protocol freeze tag.
- [ ] M0–M4 evaluated; E1–E11 results exist (E12 optional/skipped note).
- [ ] Robustness grid + degradation figure produced.
- [ ] Calibration + abstention evaluated; final test eval once on frozen config; test ledger.
- [ ] Detector evaluated + integrated; E10 end-to-end numbers; live CCTV screen built and verified.
- [ ] Match view with 20+ captioned examples.
- [ ] API, Gradio demo, CLI, live screen work; Docker image builds.
- [ ] Failure analysis written (rule-based selection).
- [ ] README, HOW_IT_WORKS, ETHICS_AND_LIMITS, MODEL_CARD, DATA_LICENSES, THIRD_PARTY_NOTICES, DEVIATIONS, VERIFY_LOG, EXPERIMENT_LOG complete; `make verify` passes.
- [ ] Demo video recorded by owner; owner can explain every component (mock Q&A).
- [ ] No secrets, datasets, checkpoints committed.
