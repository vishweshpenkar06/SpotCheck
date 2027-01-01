# 01 — Autonomous Agent Runbook (replan v2)

How the agent runs this project end-to-end with self-verified gates. Owner reviews async; silence after a report = proceed.

## 1. Operating rules (non-negotiable)
1. **Never invent numbers.** Anything not run is `NOT RUN`. Every number in docs/README traces to a file under `results/`; `make verify` must exit 0 at G7.
2. **Verify before use.** Every `[VERIFY]` item is checked against the installed library/doc and the outcome written to `docs/VERIFY_LOG.md` (claim | command/version | date | outcome). If reality differs, follow reality + log a deviation.
3. **Protocol freeze after G2.** Splits (hashes), degradation params, metric definitions, threshold/signal selection rules are frozen in tag `protocol-freeze-v1`. Post-freeze changes need a numbered deviation and owner approval.
4. **Test-set access policy.** Validation is for all tuning/selection (E1–E3, E5–E8 development, threshold, calibration, detector threshold). Test partitions are read only by runs that satisfy all: (a) config/checkpoint frozen (hash recorded), (b) invoked as a final eval (`make final-eval`, or `scripts/*.py --final` allowlisted in `configs/eval.yaml`), (c) appended to `results/test_access_log.jsonl` with timestamp, commit, script, config hash, seed, dataset, partitions read. Any other test read = protocol violation → revert + deviation. E1/E2/E3 run on **validation only** (deviation from master §8's "val/test" wording; final test numbers come from `make final-eval`). **Never transfer τ or T across D1↔D2** — fit per dataset on its own val. D1 results for M1/M3 carry the `in-domain (pretraining-contaminated)` label; D2 is the clean headline benchmark.
5. **Licenses & privacy.** AGPL-3.0 repo; weights/datasets never committed or baked into images; no scraping; no real animal locations; no secrets in git; no AI co-author trailer in commits (human author only).
6. **Ask first (STOP)** before: anything paid, account/ToS/credential steps only the owner can do, deleting/archiving existing work, pushing to remote/publishing, installing system packages, changing scope, or >4 h on one blocker.

## 2. Status + evidence files (created Sprint 0, kept live)
| File | Purpose |
|---|---|
| `docs/PROGRESS.md` | current sprint/task, last commit, running jobs (tmux session/log/PID), next step, blockers. Update after every task and before every long job |
| `docs/VERIFY_LOG.md` | every `[VERIFY]` outcome |
| `docs/DEVIATIONS.md` | numbered `D-001` entries: date, plan ref, change, reason, impact, owner-approval status |
| `docs/EXPERIMENT_LOG.md` | every run: experiment ID, date, config, seed, commit, checkpoint/result path, 2-line takeaway |
| `docs/sprint_reports/sprint_N.md` | gate report (format §8) |
| `results/test_access_log.jsonl` | append-only ledger of any test-partition read |
| `results/gates/gN.json` | machine-readable gate result: `{gate, criteria:[{id, desc, evidence_path, command, status:PASS|FAIL, commit}], passed: bool, timestamp}` |
| `results/metrics/<EXP>_<model>_<split>.json` | metric result files, schema §6 |

## 3. Sprint start checklist
- `git status` clean on `main`; previous gate tag exists (`gate-gN-1`); `make test` green.
- Re-read this sprint's file + master plan refs; restate tasks + `[VERIFY]` list in `PROGRESS.md`.
- Check resources: `df -h .`, `free -h`, `nvidia-smi` (free VRAM), no stray GPU processes.
- `git switch -c sprint-N` (merge/tag at gate).
- List stop conditions/blockers from prior sprint report.

## 4. Task workflow
1. Implement task → run its tests/checks → commit (`sprint-N: <task>`; one task = ≥1 commit).
2. If a choice was made for the owner under delegated authority, log it in `DEVIATIONS.md` with rationale.
3. Update `PROGRESS.md`; append to `EXPERIMENT_LOG.md` for any experiment run.
4. Never leave `main` broken; pre-commit runs ruff + black + secret scan (gitleaks/detect-secrets) + fast tests.

## 5. Long jobs
- Always `tmux` (or background process) with log tee to `results/logs/<job>_<date>.log`; write PID file; make scripts resumable at cell/epoch level (skip completed result JSONs).
- One GPU job at a time (4 GB VRAM); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; `MPLBACKEND=Agg`; `num_workers=4`.
- Eval/robustness jobs: cell-level checkpointing (each model×transform×severity JSON written when done).
- Never wait blindly: record job in `PROGRESS.md`, poll at sensible intervals, continue CPU-side work (docs, tests) meanwhile.

## 6. Result JSON schema (all metrics files)
```json
{
  "run_id": "E1_m1_val_seed42_20261221T101500",
  "experiment": "E1", "model": "M1", "dataset": "D1", "split": "val", "split_hash": "sha256:...",
  "seed": 42, "config_hash": "sha256:...", "commit": "abcdef1", "timestamp": "ISO8601",
  "command": "make baselines CONFIG=configs/eval.yaml",
  "metrics": { "...": 0.0 },
  "meta": { "n_queries": 0, "n_identities": 0, "contaminated": false, "notes": "" }
}
```
Metrics files missing metadata are invalid (schema test in `tests/test_results_schema.py`).

## 7. [VERIFY] handling + deviations
- At sprint start, list `[VERIFY]` items; test each in the real env; write outcome + version to `VERIFY_LOG.md`.
- Deviation entry format: `D-NNN | date | plan ref | what changed | why (evidence) | impact on results/protocol | needs owner approval? (Y/N)`.
- Protocol-affecting deviations (splits/degrade/metrics/threshold) STOP until the owner approves.

## 8. Sprint report (≤ 1 page, `docs/sprint_reports/sprint_N.md`)
1. Gate verdict + criteria table: criterion | evidence path | command | PASS/FAIL | commit.
2. Done (bullets, commit hashes) / Not done + why.
3. Key numbers copied exactly from result files (never rounded up).
4. Deviations added (D-IDs) + [VERIFY] outcomes.
5. Risks/blockers/STOP questions with recommended default.
6. Next sprint first task.
Owner-facing chat summary ≤15 lines: verdict, numbers from files, decisions needed, next step.

## 9. Blocker playbook
| Trigger | Action |
|---|---|
| Dataset download fails/needs account/ToS | try other free official mirror (GCP/AWS/Azure for D1; HF for D2); if still blocked → STOP with exact step for owner |
| Count mismatch vs dataset page | record in DEVIATIONS, don't proceed until explained (e.g. loader filtering) |
| CUDA OOM | auto-halve batch (min 4), then reduce P/K or image size via config, log; else AMP/accum changes; no silent fallbacks |
| M3 training too slow on laptop | drop seeds first (keep seed 42 ×2 augs as minimum viable ablation), reduce epochs on validation evidence only, never test; no Colab/Kaggle |
| Robustness grid too long | prune M0 to M1 top-K candidates (documented), keep M1/M2 full grid; always report pruning |
| No webcam/RTSP in headless env | test live code with sample video files + synthetic frames; webcam/RTSP validation goes to `docs/OWNER_MANUAL_CHECKS.md` |
| >4 h stuck | STOP: describe problem, 2 options, recommended default |
| Any paid service needed | refuse + STOP (free-only) |

## 10. Make targets (final)
`make setup` (uv venv py3.12 + deps) · `make test` · `make lint` · `make data` · `make data-verify` · `make eda` · `make crops` · `make splits` · `make degrade-fig` · `make baselines CONFIG=…` · `make robustness CONFIG=…` · `make audit E2b` · `make train CONFIG=…` · `make calibrate CONFIG=…` · `make final-eval CONFIG=…` · `make detector` · `make live-spike` · `make demo` · `make live` · `make api` · `make docker` · `make report` · `make gate N` · `make verify` · `make clean-temp`.
`make gate N` runs the gate checker for sprint N, writes `results/gates/gN.json`, exits non-zero on any FAIL.

## 11. Memory protocol
- Read Basic Memory note `main/projects/spotcheck-spotcheck-sprints` + agentmemory at sprint start.
- At each gate: save a short note (gate verdict, key numbers, deviations, next step) to agentmemory and update the Basic Memory note (decisions/facts only, no secrets).
