# pHash threshold audit (D1 near-duplicate clustering)

Sample: 60 eligible identities, 9262 same-identity pairs, 3404 cross-identity pairs.
Hash: pHash 8×8 (64-bit) computed on 512 px crops (crops512).

- same-identity distance quantiles: {'0.01': 6.0, '0.05': 14.0, '0.1': 20.0, '0.25': 26.0, '0.5': 30.0, '0.75': 34.0, '0.9': 36.0}
- cross-identity distance quantiles: {'0.001': 18.0, '0.005': 20.0, '0.01': 22.0, '0.05': 24.0, '0.1': 26.0, '0.5': 32.0}
- config threshold 10: same-pair recall 0.029, cross-pair FP rate 0.00000
- F1-optimal threshold on this sample: 50 (F1 0.845)

Decision: keep `phash_threshold: 10` (64-bit hash) — on the audit sample cross-identity false positives are 0.000% while the closest near-duplicate frames (same burst/sighting, 2.9% of same-identity pairs; most same-identity pairs are different sightings, not duplicates) merge into one cluster. The F1 'optimal' row above is not used as a threshold because same-identity pairs mostly are not duplicates. Contact sheet of the 25 same-identity pairs nearest the threshold: `results/figures/phash_threshold_pairs.png` (visual check: pairs look like the same scene/animal).
