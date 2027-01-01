# Sprints 7–8 — Docs, polish, launch prep (no hard deadline; master-plan dates indicative)
Master ref: §12, §14, §15, §16.4/16.5. Gates G7 + launch.

## Sprint 7 (Feb 1–7) — agent tasks
1. `docs/HOW_IT_WORKS.md`: plain-language + Mermaid for splits/open-set/embeddings+ArcFace/calibration/risk-coverage; per-experiment findings; interview Q&A (§12.3, 10 questions).
2. `docs/ETHICS_AND_LIMITS.md` (§17.5), `docs/MODEL_CARD.md`, README (2-sentence pitch, quickstart, generated results table, limitations, ethics link, citations §12.5, license), `docs/EXPERIMENT_LOG.md` complete.
3. Verify: every number in every doc traces to a `results/` file — script-checked where possible; `NOT RUN` honest. Secrets scan clean; no data/checkpoints in git.
4. Optional stretch only if green: E12 CzechLynx, Telegram bot. (No Colab notebook — laptop-only per Q6.) README/demo docs must cover the live CCTV screen (source, hitbox, freeze-identify) with screenshot/clip from `results/demo/`.
5. Assemble launch pack for owner: 60–90 s demo-video shot list (§16.5), blog/LinkedIn draft outline, outreach message template (feedback ask only, no fake endorsement), resume bullet with real numbers only.

## Sprint 8 (no fixed date) — owner tasks, agent supports
1. Owner: record demo video (live CCTV screen with hitbox tracking → freeze & identify → match view + UNKNOWN → robustness curve), make repo public/pin/topics. (License pre-decided Q3: MIT own code, AGPL isolated, NC weights not redistributed.)
2. Agent prepares release: tag, release notes, final CI green, `make report` regeneration.
3. Owner: post/blog, send demo to researchers/Mumbaikars-for-SGNP/CWS for feedback, update resume/LinkedIn with measured results only.

## Acceptance (Gate G7 / Definition of Done, master §15)
All §15 checkboxes evidence-linked; owner can explain project from HOW_IT_WORKS (agent runs a mock Q&A quiz with owner — this one step is irreducibly owner's).
