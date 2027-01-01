# Sprint 3 — Fine-tune M3 + ablation (Mon Jan 4 → Sun Jan 10, 2027)
Master ref: §7.5, §8 E4/E5. Gate G3.

## Agent tasks
1. Training loop (`train/loop.py, losses.py, sampler.py`): ArcFace (margin 0.3/scale 30 start), P×K sampler (P=8,K=4), AdamW two-LR (backbone 1e-5 / head 1e-3), cosine+warmup, AMP, grad-accum to eff. 32–64, **auto-halve batch on OOM** (logged), num_workers 4, early stop on val closed top1 (tie → val AUROC).
2. Augmentations: `no_aug` (mild color/small crop, **no flip**) vs `degrade_aug` (0–2 transforms, sev 1–4). Configs `configs/train/{no_aug,degrade_aug}.yaml` from §17.1.
3. Smoke: 1 epoch timing on RTX 3050 → sec/epoch, peak VRAM logged. **Laptop-only (owner Q6, no Colab/Kaggle):** if full run (×2 aug ×3 seeds) infeasible on 4 GB, minimum viable ablation = seed-42 both-aug runs locally; extra seeds/epochs only as time/VRAM allow (no deadline). Reduce epochs/batch via config on validation evidence only — never touch test.
4. Runs: M3 no_aug + degrade_aug, seeds 42/43/44 as budget allows; checkpoints git-ignored; per-epoch loss/val-metrics/LR/VRAM/time → `results/logs/`.
5. E4 (M3 vs M1) + E5 (degrade_aug vs no_aug, mean±std over seeds) tables → RESULTS.md. Honest negative result acceptable and reported.

## Acceptance (Gate G3)
- `make train --config ...` reproduces from config alone; ablation table exists even if M3 ≤ M1; no test-set use anywhere in training/selection.
