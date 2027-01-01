# Protocol freeze v1 (tag `protocol-freeze-v1`) — created 2027-01-01

Frozen at Gate G2. Any post-freeze change to splits, degradation parameters, metric definitions, confidence-signal
selection rule, threshold rule or calibration method requires a numbered deviation + owner approval.

Frozen rules (summary):
- Splits: file-atomic; D1 64-bit pHash clusters threshold 10 (holdout after `<3` filter: 45 U_val / 45 U_test / 208 Known at seed 42); D2 holdout 11/11/50 + library time_split + carved val_known; seeds 42/43/44.
- Degradation: 9 transforms × severities 1–5, parameters in `configs/degrade.yaml`; PSNR proxy for blur/noise/compression/low_res/ir_night/low_light; retained-area fraction for occlusion/partial_crop.
- Metrics: definitions in `results/metrics_definitions.md` (dual targets p_known / p_correct; identity-cluster bootstrap n=1000; paired bootstrap; ECE-15 + adaptive + Brier/NLL).
- M0 protocol: pre-registered reduced protocol (one pHash-medoid per Known identity + seeded stratified query sample; no M1 pruning).
- Signal selection: best mean validation AUROC across D1+D2 (tie → D2). Calibration: temperature scaling for both targets (isotonic kept in E7 for comparison). Threshold: smallest τ on validation with accepted precision ≥ 0.90; fallback = best achievable precision if infeasible (target_met recorded).
- Test policy: test partitions only via allowlisted final scripts (`scripts/final_eval.py`) with ledger `results/test_access_log.jsonl`.

## Hashes (sha256)

- `configs/eval.yaml`: `sha256:ee456970708d38576973e4ff23b291f6cc8483725c1bb8baf360f6888be50bf0`
- `configs/degrade.yaml`: `sha256:3911073224f47f632cc1191966eef5dc8f54d6c5ae5fc6ca9da6956c28855f7b`
- `configs/data.yaml`: `sha256:d7f3c87941f1b47c9f91ace1cd951cbd0433b4c5ab38bd272f75febae74430d6`
- `results/metrics_definitions.md`: `sha256:5ad9e4fa819e132c0a71cd20f4f2f12fc02076088c795662b53acc80c2d41ace`
- `data/splits/D1_seed42.csv`: `sha256:aef62a2f692708fbac62f3d2a48ed8c1e3a9141bc1fd3fb61879e91108868349`
- `data/splits/D1_seed42.csv.sha256`: `sha256:acfa381bf35760b14714874b776ed5bc457eb9e4ca90b5b59dcbb27130c7ecdb`
- `data/splits/D1_seed43.csv`: `sha256:75548f212b59d6e0598a6ed3bd6de24fe10a20f3ed410bc22cf18a4bf23ac02d`
- `data/splits/D1_seed43.csv.sha256`: `sha256:4ca70fb6e0647153964963af2b1219e53f3f97695da2ec9976e16c957ec39e76`
- `data/splits/D1_seed44.csv`: `sha256:e330fa991fbc02062c81a23f4923c293c89ebf1bbfc2c9a03448cb07fd479348`
- `data/splits/D1_seed44.csv.sha256`: `sha256:1a7adea7b98ec9b3a3ef93c226cc3e0fc6bf9389812d1652531e9453f1e7daa3`
- `data/splits/D2_seed42.csv`: `sha256:bf7be9c92bde2a8e964dc4232e16e96f17b4256360dba056883887f395c5a08d`
- `data/splits/D2_seed42.csv.sha256`: `sha256:859a365b653b3284021ee82473a9c8695b16241a7da1304f7ddf08c79b357179`
- `data/splits/D2_seed43.csv`: `sha256:7c55222c0b830a6b43610fe15e574ddd31d1fdca23e01d3be4a43272b9fe99fb`
- `data/splits/D2_seed43.csv.sha256`: `sha256:887b7203255570c02eace4ee170b8938f703f36b3d43e22117d7e660b4d40917`
- `data/splits/D2_seed44.csv`: `sha256:9bee9252c0e7cb830c35b91045061012587c1ae11b3c6e04ff996d597de0268b`
- `data/splits/D2_seed44.csv.sha256`: `sha256:56a79cd95c8c1cca073564f921e075bb368ac27340c76fe6675a230535619c9f`

## Frozen selections recorded in configs/eval.yaml

- confidence_signal: `top1_sim`
- calibration: `temperature`
- threshold_rule: `{'type': 'target_precision', 'value': 0.9, True: 'val', 'per_dataset': True, 'fallback': 'best_achievable_precision_with_at_least_1_accepted'}`

## Calibration candidates (val-fitted, per model × dataset)

```json
{
 "M1_D1": {
  "model": "M1",
  "dataset": "D1",
  "signal": "top1_sim",
  "method": "temperature",
  "T_known": 0.06591901001605353,
  "T_correct": 0.06591901001605353,
  "isotonic_known": null,
  "isotonic_correct": null,
  "tau": 0.803599,
  "target_precision": 0.9,
  "threshold_rule": {
   "tau": 0.803599,
   "precision": 0.918918918918919,
   "coverage": 0.03616813294232649,
   "n_accepted": 37,
   "unknown_rejection": 0.996031746031746,
   "target_met": true
  }
 },
 "M1_D2": {
  "model": "M1",
  "dataset": "D2",
  "signal": "top1_sim",
  "method": "temperature",
  "T_known": 0.05035112183934525,
  "T_correct": 0.30340261474086627,
  "isotonic_known": null,
  "isotonic_correct": null,
  "tau": 0.712264,
  "target_precision": 0.9,
  "threshold_rule": {
   "tau": 0.712264,
   "precision": 0.375,
   "coverage": 0.041237113402061855,
   "n_accepted": 8,
   "unknown_rejection": 0.9669421487603306,
   "target_met": false
  }
 },
 "M2_D1": {
  "model": "M2",
  "dataset": "D1",
  "signal": "top1_sim",
  "method": "temperature",
  "T_known": 0.018750098726928198,
  "T_correct": 0.024547376515781014,
  "isotonic_known": null,
  "isotonic_correct": null,
  "tau": 0.869986,
  "target_precision": 0.9,
  "threshold_rule": {
   "tau": 0.869986,
   "precision": 0.9069767441860465,
   "coverage": 0.042033235581622676,
   "n_accepted": 43,
   "unknown_rejection": 0.9947089947089947,
   "target_met": true
  }
 },
 "M2_D2": {
  "model": "M2",
  "dataset": "D2",
  "signal": "top1_sim",
  "method": "temperature",
  "T_known": 0.024547376515781014,
  "T_correct": 0.08630027937333978,
  "isotonic_known": null,
  "isotonic_correct": null,
  "tau": 0.410777,
  "target_precision": 0.9,
  "threshold_rule": {
   "tau": 0.410777,
   "precision": 0.07407407407407407,
   "coverage": 0.13917525773195877,
   "n_accepted": 27,
   "unknown_rejection": 0.8181818181818182,
   "target_met": false
  }
 },
 "M3_D1": {
  "model": "M3",
  "dataset": "D1",
  "signal": "top1_sim",
  "method": "temperature",
  "T_known": 0.07211260508303252,
  "T_correct": 0.06591901001605353,
  "isotonic_known": null,
  "isotonic_correct": null,
  "tau": 0.700046,
  "target_precision": 0.9,
  "threshold_rule": {
   "tau": 0.700046,
   "precision": 0.9024390243902439,
   "coverage": 0.04007820136852395,
   "n_accepted": 41,
   "unknown_rejection": 0.996031746031746,
   "target_met": true
  }
 },
 "M3_D2": {
  "model": "M3",
  "dataset": "D2",
  "signal": "top1_sim",
  "method": "temperature",
  "T_known": 0.050
```

