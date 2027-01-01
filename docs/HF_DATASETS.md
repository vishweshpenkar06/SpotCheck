# Hugging Face dataset search (2027-01-01) — what is actually on the Hub for leopard re-ID

Query: `https://huggingface.co/api/datasets?search=…` for `leopard`, `leopard id`, `LeopardID`, `panthera`,
`wildlife reid`, `animal re-identification`, `wildlife re-identification`, `spotted hyena`.

| HF dataset id | What it is | Size / files | Licence | Verdict |
|---|---|---|---|---|
| `WildCAT-Datasets/LeopardID102` | 102/101 individual leopards from Zimbabwe camera traps: 717 labelled + 148 `No_ID` images (865 total) | `LeopardID102.zip` 814,786,651 B, LFS sha256 `c50970c3…` — **matches our local D2 zip byte-for-byte** | CC BY-NC-SA 4.0 | ✅ **only clean leopard identity dataset on HF** → used as the clean benchmark (D2) and now for **training M3D2** (train split only) |
| `test-authoring/leopard-spot-reid-cpu-student-from-matcher` | Unchanged mirror of LILA **LeopardID2022** (Botswana; 6,795 photos, 430 known ids, boxes + viewpoints) + a CPU-sized subset cut to whole photos under 4.4 GiB | full: `lila-leopard-id-2022/raw/leopard.coco.tar.gz` 8,564,957,581 B, LFS sha256 `f2a9178c…` — **byte-identical to our LILA D1 archive** (verified against `data/manifests/MANIFEST.sha256`). CPU subset: 3 shards `images-00{0,1,2}.tar` = 4.67 GB, 3,845 photos / 3,874 annotations / 431 identities; metadata (`manifest.csv` 382,419 B + `instances_train2022_subset.json` 4,011,458 B) fetched to `data/raw/hf/leopard_cpu_subset/` and counted locally | CDLA-Permissive-1.0 | ✅ **largest / best-quality leopard re-ID dataset** (boxes + viewpoints) → our D1; already used to train M3 (from the identical LILA copy) |
| `WildlifeDatasets/WildlifeReID-10k` | metadata/reference repo for the 140k-image 10k-id dataset | HF repo contains only a 65-byte README and empty LICENSE — **no data on the Hub** | other | ❌ unusable from HF (data lives elsewhere) |
| `WildCAT-Datasets/SpottedHyenaID109`, `SpottedHyenaID415` | spotted hyenas, same survey family as LeopardID102 | — | CC BY-NC-SA 4.0 | ❌ not leopard |
| other `leopard` hits (`wyu1/Leopard-Instruct`, `leopardpanda/*`, etc.) | instruction/vision-language data, not individual-ID re-ID | — | — | ❌ not relevant |

## Conclusion
- **Best leopard dataset overall = LeopardID2022** (6,795 photos, 430 identities, bounding boxes, viewpoints). It is available on HF
  (mirror, CDLA-Permissive-1.0) and our local D1 archive is **byte-identical** to the HF file (sha256 `f2a9178c…`); the same data
  was already used to train **M3** (D1 train split: 208 identities / 3,812 rows at split seed 42). Note D-002: MegaDescriptor was
  pretrained on LeopardID2022, so D2 (LeopardID102) is the clean benchmark.
- **Clean HF dataset = LeopardID102** (WildCAT): now used for **training** as well — new experiment **E13 / model `M3D2`**:
  MegaDescriptor-T-224 + ArcFace fine-tuned on LeopardID102 **train split only** (50 identities, 265 rows), checkpoint selected on
  D2 validation (`val_known` + `u_val`), D2 test evaluated once through the ledgered `scripts/final_eval_d2trained.py`.
  Results: `results/metrics/M3_M3D2_D2_val.json`, `results/metrics/final_M3D2_D2_test.json`, `docs/RESULTS.md`.

## Fetch commands used
```bash
# D1 from HF mirror (or LILA — identical bytes)
curl -L -o data/raw/LeopardID2022/leopard.coco.tar.gz \
  "https://huggingface.co/datasets/test-authoring/leopard-spot-reid-cpu-student-from-matcher/resolve/main/lila-leopard-id-2022/raw/leopard.coco.tar.gz"
# D2 (already downloaded via make data)
curl -L -o data/raw/LeopardID102/LeopardID102.zip \
  "https://huggingface.co/datasets/WildCAT-Datasets/LeopardID102/resolve/main/LeopardID102.zip"
# HF CPU subset metadata (evidence)
curl -L -o data/raw/hf/leopard_cpu_subset/manifest.csv \
  "https://huggingface.co/datasets/test-authoring/leopard-spot-reid-cpu-student-from-matcher/resolve/main/subset/manifest.csv"
curl -L -o data/raw/hf/leopard_cpu_subset/instances_train2022_subset.json \
  "https://huggingface.co/datasets/test-authoring/leopard-spot-reid-cpu-student-from-matcher/resolve/main/subset/annotations/instances_train2022.json"
```
The HF CPU subset only carries photos (no boxes in the manifest; annotation JSON has boxes) and 431 identities (298 with ≥3 photos),
so our full D1 (from LILA, sha256-identical to HF) remains the training data for M3.
