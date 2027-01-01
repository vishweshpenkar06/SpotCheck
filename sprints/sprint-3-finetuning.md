# Sprint 3 — Fine-tune M3 + ablation (laptop-only; indicative 4–6 days incl. background runs)
Master ref: §7.5, §8 (E4, E5). Gate: **G3**. Validation only; never load test partitions.
Reality check: train pool = 208 Known ids (~3,000 crops after split) on D1 `train`; D1 val numbers for M3 are **in-domain (pretraining-contaminated via M1 init)**; D2 val (clean) is the honest signal. M3 losing to M1/M2 is an acceptable, reportable outcome.

## Tasks
### 3.1 Training components (`src/spotcheck/train/`)
- `losses.py`: ArcFace head (margin 0.3, scale 30 start; config; tune on val only) over L2-normalized features; tests: shapes, finite logits, gradients flow, margin hand-check.
- `sampler.py`: P×K identity sampler — config start **P=8, K=3** (24 images), `grad_accum: 2` → effective ≥48 (reduce via config/OOM logic); K=3 so the 55 ids with exactly 3 images are sampled; **sample with replacement when an identity has <K images**; uniform identity sampling; `drop_last=True`; synthetic skew test.
- `loop.py`: data from 256 px crop cache (`crops256/`), no 2,400 px decode; `num_workers: 3`, `pin_memory`; AdamW backbone 1e-5 / head 1e-3, wd 0.05; cosine + 2 warmup epochs; AMP autocast + GradScaler; grad clip 1.0; **OOM auto-halve** (K 3→2, then P 8→4, min 2×1; log `results/logs/oom_events.log`; still OOM → fail clearly); seed everything (`utils/seed.py`); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- `augment.py`:
  - `no_aug`: `RandomResizedCrop(224, scale=(0.8,1.0))` + mild color jitter (±brightness/contrast/saturation small) + tiny rotation ±7°. **No horizontal flip** (flank identity).
  - `degrade_aug`: baseline transforms + 0–2 random transforms from `degrade.py` at severity 1–4. No flip.
- Logging per epoch → `results/logs/m3_<aug>_seed<seed>.jsonl`: loss, lr, val closed top-1/top-5 (D1 val), peak VRAM (`torch.cuda.max_memory_allocated`), sec/epoch, grad-accum, OOM events.
- Early stopping: val closed top-1 (D1 val) patience 6, tie-break val AUROC; save best checkpoint `checkpoints/m3_<aug>_seed<seed>.pt` + manifest `results/metrics/m3_<aug>_seed<seed>_best.json` (path, sha256, config_hash, commit, seed, epoch, val metrics).
- **Test-split guard:** training data loader only accepts `split=="train"` rows; assertion + unit test that val/test/u rows raise.

### 3.2 Runs (laptop-only, no Colab/Kaggle)
1. **Smoke:** 1 epoch `no_aug` seed 42 → record sec/epoch + peak VRAM; adjust epochs/batch if needed (note in EXPERIMENT_LOG); expected 30 epochs, patience 6 (start config; still a tuning choice validated on val).
2. **Full runs at split seed 42:** `no_aug` and `degrade_aug` with training seeds **42, 43, 44** (6 runs; ~0.4–1.2 h each estimate → run in tmux one at a time). Minimum defensible if time is tight: seed 42 × both augs; then 43/44. If only n=1 → E5 says n=1 and uses paired per-query comparisons (no ± std).
3. Optional clean sanity check if time permits: DINOv2-S linear probe / last-stage-only fine-tune (hours) — not required.
4. M3 robustness grid on **D1 val** (crop) for `degrade_aug` and `no_aug` seed 42 (9 transforms × 5 severities) → `E3_m3_*` cells. Also evaluate best M3 on **D2 val (clean)** full-frame + detector-v0 crop (detector from Sprint 2) → `results/metrics/E4_m3_d2val.json`; documents whether M3 generalizes to the clean dataset.

### 3.3 E4/E5 tables + analysis
- E4: M3 vs M1 vs M2 on D1 val (contaminated label for M1/M3) and on D2 val (clean) → `E4_m3_vs_baselines_val.json`.
- E5: `degrade_aug` vs `no_aug` (mean ± std over training seeds if n>1; else n=1) on clean + degraded val (D1 + D2) → `E5_ablation_val.json`; honest negative result allowed & reported.
- Learning curve `results/figures/m3_learning_curve.png`; per-individual accuracy vs images-per-individual `results/figures/m3_per_individual.png` + `results/metrics/m3_per_individual_val.json` (analysis only — no tuning on it).
- Update `docs/RESULTS.md` via `make report`.

### 3.4 Configs committed
`configs/train/{base,no_aug,degrade_aug}.yaml` final values; `configs/models/m3_finetune.yaml`.

## Gate G3 acceptance (`docs/sprint_reports/sprint_3.md`, `results/gates/g3.json`)
| # | Criterion | Evidence |
|---|---|---|
| G3.1 | Training reproducible from config (`make train CONFIG=configs/train/no_aug.yaml`); deterministic CPU fixture; GPU nondeterminism documented | logs, tests |
| G3.2 | ArcFace + sampler + split-guard tests pass | `tests/test_train.py` |
| G3.3 | Both `no_aug` + `degrade_aug` runs complete (≥ seed 42; extra seeds if budget) with manifests | `checkpoints/m3_*.pt`, `results/metrics/m3_*_best.json` |
| G3.4 | E4 + E5 tables on D1 val (contamination labelled) + D2 val clean; n reported honestly | `results/metrics/E4_*.json`, `E5_*.json`, RESULTS.md |
| G3.5 | M3 val robustness grid + learning curve + per-individual analysis + OOM log | `E3_m3_*`, figures, logs |
| G3.6 | `make gate 3` exits 0; tag `gate-g3` | `results/gates/g3.json` |

If M3 underperforms baselines, report it; deployable embedder choice is decided on clean D2 val in Sprint 5A (M1/M2/M3 all candidates).
