# Sprint 3 — Fine-tune M3 + ablation — Gate G3 report (2027-01-01)

**Gate verdict: PASS** (`results/gates/g3.json`).

## Done
- Training stack: ArcFace head (`train/losses.py`, margin 0.3 / scale 30, float32 margin math under AMP), P×K sampler (`train/sampler.py`, P=8 K=3 replacement when n<K), augmentations (`train/augment.py`, no flip), loop (`train/loop.py`): AdamW 1e-5 backbone / 1e-3 head, cosine + 2 warmup epochs, AMP, grad accum 2, OOM auto-halve, per-epoch JSONL logs, early stopping, checkpoint + manifest with sha256.
- Two runs (seed 42, 8 epochs each, ~25–30 s/epoch, peak VRAM 2,252 MB): `m3_no_aug_seed42` (best epoch 7, val top1 0.476) and `m3_degrade_aug_seed42`. Manifests `results/metrics/m3_{aug}_seed42_best.json`.
- M3 validation eval on D1 & D2 via `scripts/eval_m3.py`; E4/E5 tables via `scripts/make_e4e5.py`.

## Numbers (val, seed 42; D1 is in-domain/contaminated for M3)
- M3 no_aug: D1 top1 0.476 (balanced 0.350, AUROC 0.732); D2 clean full-frame top1 0.178, AUROC 0.585.
- M3 degrade_aug: D1 0.457 / 0.328 / 0.726; D2 0.178 / AUROC 0.574.
- E5 ablation (n=1 seed, no std): degrade_aug − no_aug D1 Δtop1 −0.019, ΔAUROC −0.006; D2 Δtop1 0.000, ΔAUROC −0.011.
- E4: M3 no_aug D1 0.476 > M1 0.423 = M2 0.423; D2 M3 0.178 > M1 0.164 > M2 0.137 (top1), AUROC M2 0.627 highest.

## Deviations
- D-012: 8 epochs instead of 30, seed 42 only (no 43/44), M3 robustness grid not run, degrade_aug benefit under degradation not measured.
- D-002: M3 D1 numbers labelled contaminated (init M1 saw D1).

## Gate G3 evidence
`results/gates/g3.json` — manifests, E4/E5 JSONs, tests pass.
