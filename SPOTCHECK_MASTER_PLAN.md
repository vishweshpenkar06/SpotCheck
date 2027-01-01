# SpotCheck Master Plan

**An open-set leopard identification system with calibrated "I don't know", robust to bad CCTV conditions.**

This single file is the complete brief for a coding agent (Claude Code or similar) and for the human owner. It covers what we are building and why, where every dataset comes from and how to fetch it, the environment, the architecture, the exact technical design, every experiment, a dated sprint plan with day-by-day tasks, review gates, risks, documentation, and the prompts to give the agent.

It replaces the earlier, shorter `SPOTCHECK_AGENT_SPEC.md`.

Plan dates assume **Day 1 = Thursday, December 17, 2026** and a launch target of **Sunday, February 14, 2027**. Adjust if college exams intervene (see Section 14).

---

## Table of contents
1. Rules for the agent (read first)
2. What we are building (product, scope, success criteria)
3. Architecture and data flow
4. Data: where it is, how to fetch it, licenses
5. Environment setup on the owner's machine (Nobara Linux)
6. Repository layout (where everything lives)
7. Technical design (data, splits, degradation, models, training, open-set, calibration, metrics, detection, explainability, serving)
8. Experiment register (E0 to E12)
9. Sprint plan with dates and day-by-day tasks
10. Review gates
11. Testing and quality
12. Documentation deliverables
13. Risks and mitigations
14. Parallel track: portfolio, outreach and job search
15. Definition of done
16. Prompts to give the agent
17. Appendices (configs, code snippets, formulas, templates)

---

## 1. Rules for the agent (read first, they override everything else)

1. **Never invent results.** Every number in any README, table, figure or doc must come from a script you ran, with its output saved under `results/`. If something was not run, write `NOT RUN`. Never copy numbers from papers into our result tables, and never round results upward.
2. **Verify before you rely.** This plan names libraries, function names, model IDs, dataset locations and column names. Items marked **[VERIFIED]** were checked against official docs while writing this plan. Everything else is **[VERIFY]**: check it against the installed library (`help()`, source, `pip show`) or the dataset's own page before use. If reality differs, follow reality and log it in `docs/DEVIATIONS.md` with the date and reason.
3. **Licenses and privacy.** Do not scrape CCTV, news or social-media videos. Do not redistribute datasets or model weights. Record each license in `DATA_LICENSES.md`. Never publish the exact location of real animals.
4. **Reproducibility.** Fixed seeds, pinned dependencies, configs saved with every run, git commit hash logged with every result.
5. **One phase, one commit set.** Commit small and often. Tests must pass before every commit. Never leave `main` broken.
6. **Protocol freeze.** Once the evaluation protocol (Sections 7.2 and 7.8) is committed and the first test-set result has been produced, do not change it. If you believe it is wrong, write the concern in `docs/DEVIATIONS.md` and ask the owner.
7. **Touch the test set rarely.** Validation is for tuning, calibration and thresholds. Test results are generated only by `make final-eval` for frozen configurations.
8. **Honest reporting.** If a method loses to the baseline, report that. A truthful negative result is acceptable. A fabricated or cherry-picked positive result is not.
9. **Ask first** before: deleting or archiving anything, pushing to a remote, installing system packages (use `uv` and a virtual environment), spending more than 4 hours on one blocker, or changing scope.
10. **Report after every sprint** in the format of Section 16.3.

---

## 2. What we are building

### 2.1 The problem
Sanjay Gandhi National Park (SGNP) in Mumbai holds dozens of leopards inside a metropolis. After an attack or a sighting, officials work out which leopard was involved partly by comparing spot patterns in camera-trap and CCTV images by eye. A wrong match can mean the wrong animal is trapped while the real one stays. Manual matching is slow, subjective and does not scale, and tools rarely say how sure they are.

### 2.2 The product
**SpotCheck** takes an image of a leopard (including blurry, night, infrared, partial-view frames) and returns:
- whether a leopard was found,
- the **top-3 candidate individuals** with calibrated confidence,
- **UNKNOWN** when the evidence is not strong enough (the animal may not be in the database),
- a **match view** showing which spot regions support each candidate, so an expert can verify in seconds.

It is a **decision-support prototype** that assists a human expert. It is not an enforcement tool, and it is not a deployed system.

### 2.2.1 What is new (state this accurately everywhere)
- Individual animal re-identification methods already exist (HotSpotter, MegaDescriptor, WildFusion, and others). We do **not** claim a new architecture.
- Our contribution:
  1. a rigorous **open-set evaluation with calibrated abstention** for leopards,
  2. a systematic **robustness study under CCTV-like degradations**,
  3. an **explainable** match view designed for expert verification,
  4. a complete, reproducible, open-source **pipeline and demo**.

### 2.3 Scope
**In scope:** leopard detection, viewpoint handling, embedding-based identification, open-set rejection, calibration, degradation robustness, match visualization, REST API, web demo, CLI, Docker, documentation.
**Optional:** Telegram bot; a secondary-species generality test (Eurasian lynx); location/time priors.
**Out of scope:** real-time video tracking, live CCTV integration, any use on real Mumbai animals, enforcement decisions, mobile app.

### 2.4 Success criteria (what "good" means, measured not promised)
We commit to **measuring and reporting**, not to hitting specific numbers in advance. The project succeeds if:
1. Evaluation is leak-free (tests prove it) and covers closed-set, open-set, calibration, selective prediction and robustness.
2. At least four methods are compared fairly (classical, two frozen deep models, one fine-tuned model).
3. The abstention mechanism is shown with a risk-coverage curve and calibration results.
4. The demo works end to end on a laptop.
5. Every claim in the docs traces to a result file.

### 2.5 Glossary
- **Re-identification (re-ID):** deciding which known individual an image shows.
- **Closed-set:** every query animal is in the database.
- **Open-set:** the query may be an animal the database has never seen.
- **Gallery:** the database of labeled reference images (their embeddings).
- **Embedding:** a vector produced by a model so that images of the same animal are close.
- **ArcFace loss:** a metric-learning loss that pulls embeddings of the same identity together with an angular margin.
- **Calibration:** making confidence scores match actual accuracy (a 90 percent score should be right about 90 percent of the time).
- **Risk-coverage curve:** error among accepted predictions as a function of how many predictions you accept.
- **mAP:** mean average precision for detection quality.

---

## 3. Architecture and data flow

```mermaid
flowchart LR
    A[Input image or frame] --> B[Leopard detector YOLO11n]
    B -->|no box| N[Status: NO_LEOPARD]
    B --> C[Crop + viewpoint check]
    C --> D[Embedding model: fine-tuned MegaDescriptor-T]
    D --> E[Gallery search: cosine similarity per individual]
    E --> F[Optional re-rank: local matcher on top-K]
    F --> G[Calibrated confidence + abstention rule]
    G -->|below threshold| U[Status: UNKNOWN]
    G -->|above threshold| R[Top-3 candidates + confidence]
    F --> V[Match visualization]
    R --> O[API / Web demo / CLI / Bot]
    U --> O
    V --> O
```

Training and evaluation flow:

```mermaid
flowchart TD
    S1[Public datasets: LeopardID2022, LeopardID102] --> S2[Unified dataframe + leakage-safe splits]
    S2 --> S3[Degradation module]
    S2 --> S4[Baselines M0, M1, M2]
    S2 --> S5[Fine-tune M3 with robust augmentation]
    S3 --> S6[Robustness grid]
    S4 --> S7[Evaluation harness]
    S5 --> S7
    S6 --> S7
    S7 --> S8[Calibration + abstention threshold on validation]
    S8 --> S9[Final test evaluation, once]
    S9 --> S10[docs/RESULTS.md auto-generated]
```

---

## 4. Data: where it is, how to fetch it, licenses

### 4.1 The honest picture
- **No public dataset of Mumbai leopards or Mumbai CCTV exists to our knowledge.** We do not scrape news or social media. Identity evaluation uses public leopard datasets from other regions, and the README must say so.
- Real CCTV conditions are **simulated** (Section 7.3). Identity labels do not exist for CCTV clips, so identity accuracy cannot be measured on them anyway.

### 4.2 Datasets and exact locations

| ID | Dataset | Location | Role |
|---|---|---|---|
| D1 | **LeopardID2022** | https://lila.science/datasets/leopard-id-2022/ (also loadable through `wildlife-datasets`) | **Primary**: training, validation, test. Day and night photos, widely varying quality, annotated with **viewpoints and bounding boxes** [VERIFIED from the wildlife-datasets overview]. Published by WildMe from Botswana Predator Conservation Trust data. |
| D2 | **LeopardID102** | https://huggingface.co/datasets/WildCAT-Datasets/LeopardID102 | **Secondary**: 717 labeled camera-trap photos of 102 leopards from Zimbabwe plus 148 leopard images with no identity. Full camera-trap frames. No official split from the authors; the library provides a **time-aware 80/20 split** [VERIFIED]. Use as an independent check of the method. |
| D3 | **WildlifeReID-10k** | https://www.kaggle.com/datasets/wildlifedatasets/wildlifereid-10k | **Reference only**: 140k+ images of 10k individuals from 37 datasets [VERIFIED]. Use its leopard portion and its published split conventions to cross-check our split logic. Not required. |
| D4 | **CzechLynx** (optional) | https://www.kaggle.com/datasets/picekl/czechlynx/ | **Optional generality test**: Eurasian lynx, 30k+ camera-trap images with identity labels, geo-aware and time-aware open-set/closed-set protocols [VERIFIED]. Another spotted cat. |
| D5 | Roboflow leopard detection sets | https://universe.roboflow.com (search "leopard") | **Fallback only** for the detector if D1 boxes are insufficient. Check each set's license; one example set shows CC BY 4.0, others unknown. Some have no validation/test split. |

The unlabeled leopard images in D2 (148) are **not** guaranteed to be "unknown" individuals (they simply have no label). Do **not** use them as ground-truth unknowns. Use them only for qualitative demos and detector tests.

### 4.3 How to fetch (step by step)

**Step 1: install the toolkit**
```bash
uv pip install wildlife-datasets
```
`wildlife-datasets` is the official loader package. [VERIFIED: `pip install wildlife-datasets` per its README.] Its README lists LeopardID2022 and LeopardID102 among the supported datasets.

**Step 2: download and load D1 using the library** [VERIFY the exact class behavior]
The documented pattern for any dataset is:
```python
from wildlife_datasets import datasets
datasets.LeopardID2022.get_data('data/raw/LeopardID2022')
ds = datasets.LeopardID2022('data/raw/LeopardID2022')
df = ds.df          # one row per image: identity, path, and dataset-specific columns
print(ds.summary)   # number of individuals, time span, licence info
```
This mirrors the README's MacaqueFaces example [VERIFIED for MacaqueFaces; LeopardID2022 should work the same way]. The library's preprocessing notes say LeopardID2022 had its "unknown animals renamed" [VERIFIED]. Find out how unknown individuals are labeled in `df` (print the unique identity values) and handle them explicitly: exclude them from identity training and evaluation, and record how many there are.

If `get_data` fails or asks for a manual download:
1. Open https://lila.science/datasets/leopard-id-2022/ in a browser.
2. Follow its download instructions (LILA datasets are hosted on cloud storage, often with an archive or per-file listing).
3. Place the files under `data/raw/LeopardID2022/` as the library's docs describe, then run the loader.
4. Record the exact steps in `docs/DATA_SETUP.md` and stop to ask the owner if anything requires an account or terms acceptance.

**Step 3: download D2 from Hugging Face** [VERIFY the CLI command name in the installed `huggingface_hub`]
```bash
uv pip install huggingface_hub
# one of these depending on the installed version:
hf download WildCAT-Datasets/LeopardID102 --repo-type dataset --local-dir data/raw/LeopardID102
# or
huggingface-cli download WildCAT-Datasets/LeopardID102 --repo-type dataset --local-dir data/raw/LeopardID102
```
Then load with `datasets.LeopardID102('data/raw/LeopardID102')` if the library supports it (its changelog says it was added in July 2026 [VERIFIED]).

**Step 4 (optional): D4 CzechLynx from Kaggle**
1. Create a Kaggle account and an API token (Kaggle > Settings > Create New Token). Save as `~/.kaggle/kaggle.json` and run `chmod 600 ~/.kaggle/kaggle.json`.
2. ```bash
   uv pip install kaggle
   kaggle datasets download -d picekl/czechlynx -p data/raw/CzechLynx --unzip
   ```
   [VERIFY the dataset slug from the Kaggle page URL above.]

**Step 5: verify every download**
- Count images and individuals; compare against the dataset page (for D2 expect 717 labeled images and 102 individuals plus 148 unlabeled leopard images [VERIFIED from the docs]).
- Open a random sample of 25 images by eye and confirm they are leopards. Save a grid to `results/eda/sample_grid.png`.
- Compute a SHA256 listing of the raw files into `data/raw/MANIFEST.sha256` so the exact data version is recorded.
- Fill `DATA_LICENSES.md` with: name, URL, license text or link, date accessed, any use restrictions.

### 4.4 License map (record, then respect)
| Item | License or terms | Consequence |
|---|---|---|
| `wildlife-datasets` library | **AGPL-3.0** for the code [VERIFIED]; dataset licenses are separate | If our repo links this library and offers a network service, AGPL obligations may apply. **Decision for the owner** (Section 16.4): license our repo AGPL-3.0-compatible, or keep the library only in an isolated data-preparation step. The agent must flag, not decide. |
| MegaDescriptor weights (`BVRA/MegaDescriptor-*`) | **CC BY-NC 4.0** [VERIFIED on the model card] | Non-commercial only. Fine for a portfolio and research. State it in the README. |
| LeopardID2022 / LeopardID102 | [VERIFY on each dataset page] | Do not redistribute images. Cite the sources properly. |
| Any Roboflow set used | Check per dataset | Record in `DATA_LICENSES.md` before use. |

This is not legal advice. The owner should read each license once before publishing.

---

## 5. Environment setup on the owner's machine

**Machine** (as provided): ASUS TUF Gaming F15 (FX507ZC4), Intel Core i7-12700H (20 threads), 16 GB RAM (about 15.2 GiB usable), Intel Iris Xe + **NVIDIA GeForce RTX 3050 Laptop GPU**, Nobara Linux 44, KDE Plasma 6.7.5 on Wayland, Kernel 7.2.11.

### 5.1 Facts to establish on day 1 (record in `docs/HARDWARE.md`)
- VRAM: run `nvidia-smi`. The RTX 3050 Laptop GPU is commonly **4 GB**, so confirm. All settings below assume about 4 GB.
- NVIDIA driver version and the CUDA version it supports.
- Free disk space on the drive that will hold `data/` (datasets can be many GB).
- Whether the laptop uses hybrid graphics (Iris Xe + NVIDIA). For PyTorch use the NVIDIA GPU; confirm with `torch.cuda.get_device_name(0)`.

### 5.2 Python and packages
Nobara is Fedora-based and may ship a very new system Python that some ML wheels do not support yet. **Do not use the system Python.** Use `uv` to install a managed Python 3.12:
```bash
# install uv (verify the command on https://docs.astral.sh/uv/ before running)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
```
Install PyTorch from the official selector at https://pytorch.org/get-started/locally/ choosing the CUDA build that matches the driver (`nvidia-smi` shows the maximum supported CUDA version). Then verify:
```python
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
```
Core dependencies (pin exact versions in `requirements.txt` after the first working install): `timm`, `wildlife-datasets`, `numpy`, `pandas`, `scikit-learn`, `opencv-python`, `pillow`, `matplotlib`, `pyyaml`, `tqdm`, `ultralytics`, `faiss-cpu` (optional), `fastapi`, `uvicorn`, `gradio`, `pytest`, `ruff`, `black`, `huggingface_hub`. Optional: `kaggle`, `python-telegram-bot`, a LightGlue implementation.

### 5.3 Wayland and headless notes
- Training and evaluation scripts must run **headless**: use `matplotlib.use("Agg")` and never open GUI windows. The Gradio demo runs in the browser, so Wayland does not matter.
- Keep long jobs in `tmux` so they survive a closed terminal.

### 5.4 4 GB VRAM operating rules
- Default image size 224, backbone Swin-T (`MegaDescriptor-T-224`, a Swin-T [VERIFIED]).
- Mixed precision (`torch.autocast`), batch size 16 by default with gradient accumulation to reach an effective 32 or 64.
- On out-of-memory, the training script must halve the batch size automatically (up to a limit) and log it.
- `num_workers` of 4 to 6 (not 20) to save RAM; pin memory on.
- Anything larger (bigger backbones, long sweeps) goes to Colab/Kaggle through the same config files (Section 9, Sprint 3 task list).

---

## 6. Repository layout (where everything lives)

```
spotcheck/
├── README.md
├── SPOTCHECK_MASTER_PLAN.md          # this file
├── DATA_LICENSES.md
├── LICENSE                           # owner decides (Section 16.4)
├── pyproject.toml                    # or requirements.txt + requirements.lock
├── Makefile
├── .gitignore                        # data/raw, checkpoints, .venv, *.pt, secrets
├── .pre-commit-config.yaml
├── .github/workflows/ci.yml          # lint + CPU tests
├── configs/
│   ├── data.yaml
│   ├── degrade.yaml
│   ├── models/{m0_sift,m1_megadesc_frozen,m2_dinov2_frozen,m3_finetune,m4_rerank}.yaml
│   ├── train/{base,degrade_aug,no_aug}.yaml
│   ├── eval.yaml
│   └── detector.yaml
├── data/                             # git-ignored except splits/
│   ├── raw/                          # downloaded datasets
│   ├── interim/                      # unified dataframes, crops
│   └── splits/                       # split CSVs + hashes (committed)
├── checkpoints/                      # git-ignored
├── results/
│   ├── eda/
│   ├── metrics/                      # JSON/CSV, one per run
│   ├── figures/
│   ├── failures/
│   └── logs/
├── docs/
│   ├── HARDWARE.md  DATA_SETUP.md  DEVIATIONS.md  RESULTS.md (generated)
│   ├── HOW_IT_WORKS.md  ETHICS_AND_LIMITS.md  MODEL_CARD.md  EXPERIMENT_LOG.md
│   └── sprint_reports/
├── notebooks/                        # exploration only, never required to reproduce
├── scripts/                          # thin CLI entry points
├── src/spotcheck/
│   ├── data/        {loaders.py, unify.py, splits.py, dataset.py}
│   ├── degrade.py
│   ├── models/      {base.py, sift.py, frozen.py, finetune.py, rerank.py}
│   ├── train/       {loop.py, losses.py, sampler.py}
│   ├── eval/        {metrics.py, openset.py, calibration.py, robustness.py, report.py}
│   ├── detect/      {train_detector.py, infer.py}
│   ├── explain/     {match_view.py}
│   ├── pipeline.py  api.py  cli.py  schemas.py
│   └── utils/       {seed.py, logging.py, config.py, hashing.py}
├── tests/
├── docker/{Dockerfile,compose.yaml}
└── app/             {gradio_app.py, telegram_bot.py}
```

`Makefile` targets (agent creates): `setup`, `data`, `eda`, `splits`, `test`, `lint`, `baselines`, `train`, `calibrate`, `final-eval`, `robustness`, `detector`, `demo`, `api`, `docker`, `report`.

---

## 7. Technical design

### 7.1 Data layer
Create a unified dataframe (`data/interim/leopards.parquet`) with columns:
`image_id, path, identity, viewpoint, bbox, timestamp, source_dataset, is_unlabeled, width, height, day_night_guess`.
- Map each dataset's native columns into these. Columns the dataset lacks are null, never invented. [VERIFY which columns `LeopardID2022.df` actually contains, since the overview says viewpoints and bounding boxes exist.]
- `day_night_guess`: simple heuristic from mean brightness and color saturation (grayscale images are likely IR or night). Document the heuristic and its error; this is for analysis only.
- Drop corrupt or unreadable images and log them.
- Individuals with fewer than 3 images are excluded from the **main** experiment (counted and reported), because they cannot appear in train and test both.

### 7.2 Splits (the most important correctness detail)
Random splits leak near-duplicate frames of the same animal and inflate scores, so we use identity- and group-aware splits.

**Library tools [VERIFIED from the official split docs]:**
```python
from wildlife_datasets import datasets, splits
splitter = splits.ClosedSetSplit(0.8)          # test has no new individuals
splitter = splits.OpenSetSplit(0.8, n_class_test=5)   # some individuals only in test
splitter = splits.DisjointSetSplit(0.2)        # no individual in both sets
splitter = splits.TimeProportionSplit()        # time-based, closed-set
splitter = splits.TimeCutoffSplit(2015)        # time-based, cutoff year
for idx_train, idx_test in splitter.split(df):
    splits.analyze_split(df, idx_train, idx_test)   # prints counts
df_train, df_test = df.loc[idx_train], df.loc[idx_test]
```
The splitters return labels (use `.loc`).

**Our protocol (implement in `src/spotcheck/data/splits.py`):**
1. Seed everything (default seed 42; also generate seeds 43 and 44 for variance).
2. Filter individuals as in 7.1.
3. **Choose unknown individuals at the identity level**: randomly pick 15 percent of individuals as `U_val` and a different 15 percent as `U_test` (disjoint). The rest are `Known`.
4. Split the images of `Known` individuals into `train`, `val_known`, `test_known` with each known individual having at least one training image:
   - If timestamps exist: time-aware (earlier to train, later to val and test; use `TimeProportionSplit` logic).
   - Otherwise: **group-aware** by `(identity, capture burst)`, where a burst is defined as images within 10 minutes if timestamps exist, or else clusters of near-duplicates (embedding cosine > 0.95 or perceptual-hash distance below a threshold) kept together.
5. Final partitions:
   - Gallery for validation = `train`. Gallery for test = `train` (a deployment-style variant also uses `train + val_known`, reported separately).
   - Validation queries = `val_known` ∪ images of `U_val`.
   - Test queries = `test_known` ∪ images of `U_test`.
6. Cross-check by running the library's `OpenSetSplit` and comparing statistics to ours. Save both in `results/split_summary.md`.
7. For **LeopardID102** use the library's provided time-aware 80/20 split as its default [VERIFIED], and also apply our unknown-individual holdout on top for the open-set test.
8. Save each split as CSV in `data/splits/` with a SHA256, and generate `results/split_summary.md` listing counts of images, individuals, known and unknown, day/night mix, viewpoint mix.

**Required tests (`tests/test_splits.py`):**
- No image id appears in two partitions.
- No identity in `U_val` or `U_test` appears in `train` or the gallery.
- `U_val` and `U_test` are disjoint.
- Each known individual has at least one training image.
- No burst or near-duplicate group crosses partitions.
- Splits are identical across two runs with the same seed.

### 7.3 Degradation module (CCTV simulation)
`src/spotcheck/degrade.py`: deterministic given a seed, severity levels 1 to 5, applied to the **cropped animal image** unless noted.

| Transform | Parameters by severity (1 to 5) | Notes |
|---|---|---|
| `ir_night` | grayscale; contrast flatten 0.9→0.5; Gaussian sensor noise σ 0.02→0.12; center-bright vignette strength 0.1→0.6 | Simulates infrared CCTV |
| `motion_blur` | kernel length 5, 9, 15, 25, 41 px; random angle | Linear kernel |
| `defocus_blur` | Gaussian σ 1, 2, 3, 5, 8 | |
| `low_res` | downscale by 2, 3, 4, 6, 8 then upscale | Bicubic |
| `jpeg` | quality 60, 40, 25, 15, 8 | Compression artifacts |
| `low_light` | gamma 1.5→3.5 plus noise | |
| `occlusion` | random rectangles covering 10, 20, 30, 40, 50 percent | |
| `partial_crop` | keep 90, 75, 60, 45, 30 percent of the flank | Random side |
| `cctv_preset` | combination of `ir_night`, `motion_blur`, `low_res`, `jpeg` at matched severity | The headline "realistic CCTV" condition |

Parameter values above are starting points; the agent may adjust them after looking at the examples, but must freeze them (in `configs/degrade.yaml`) before running any reported experiment.

**Tests:** output shape and dtype preserved; same seed gives same output; image-quality proxy (variance of Laplacian or PSNR versus original) decreases monotonically with severity for each transform.
**Figure:** `results/figures/degradation_examples.png`, a grid of each transform at severities 1, 3, 5 on the same two images. The agent must open it and visually confirm it looks plausible before moving on.

### 7.4 Models

All models implement `embed(images) -> np.ndarray` (L2-normalized) or `score(query, gallery)` (for M0).

| ID | Name | Description |
|---|---|---|
| **M0** | Classical local-feature baseline | SIFT keypoints, ratio test, RANSAC geometric verification (OpenCV). A stand-in for HotSpotter. If HotSpotter itself installs within a few hours, add **M0b**. |
| **M1** | MegaDescriptor-T-224, frozen | `timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", pretrained=True)` [VERIFIED]. Preprocessing: resize 224, ToTensor, Normalize mean 0.5 std 0.5 [VERIFIED on the model card]. Use `num_classes=0` to get embeddings [VERIFIED in the wildlife-tools README]. |
| **M2** | DINOv2 ViT-S/14, frozen | Via torch hub or Hugging Face; [VERIFY model ID]. Uses ImageNet normalization. |
| **M3** | M1 fine-tuned | ArcFace-style metric learning on our `train` partition with robustness augmentation (7.5). The main trained model. |
| **M4** | M3 + local re-ranking | Take top-K (K = 10) candidate gallery images from M3, re-rank with local feature matching (LightGlue or LoFTR; [VERIFY availability and license]). Produces the match visualization. |
| **M5** (stretch) | Priors | Location and time priors only if the dataset has usable metadata. Otherwise skip and say so. |

Using `wildlife-tools` is optional [VERIFIED to exist]: its `ImageDataset` and `DeepFeatures` can extract embeddings from a dataframe:
```python
from wildlife_tools.data import ImageDataset
from wildlife_tools.features import DeepFeatures
import timm, torchvision.transforms as T
transform = T.Compose([T.Resize([224, 224]), T.ToTensor(),
                       T.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5))])
dataset = ImageDataset(df_subset, root, transform=transform)
extractor = DeepFeatures(timm.create_model('hf-hub:BVRA/MegaDescriptor-T-224', num_classes=0, pretrained=True))
features = extractor(dataset)
```
[VERIFIED pattern from the wildlife-tools README; the README's generic example uses ImageNet normalization, while the MegaDescriptor model card uses 0.5. Use the model card's values and note this in `docs/DEVIATIONS.md`.] Check `wildlife-tools`' license before adding it as a dependency. If in doubt, write our own thin embedding extractor (it is 20 lines).

### 7.5 Training (M3)
- **Backbone:** MegaDescriptor-T-224, initialized from pretrained weights.
- **Loss:** ArcFace-style (margin and scale from config; start with margin 0.3, scale 30 as a default to tune on validation). Use a maintained implementation (for example `pytorch-metric-learning`, [VERIFY]) or implement it with tests.
- **Sampling:** P identities × K images per batch (for example P=8, K=4) to guarantee positives per batch, important because the label distribution is skewed.
- **Optimizer:** AdamW, cosine schedule with warmup; lower learning rate on the backbone than on the loss head; AMP on.
- **Augmentation (two configurations):**
  - `no_aug`: flip is **not** allowed by default (flipping a flank turns it into the other flank's pattern, which is wrong for identity). Only mild color jitter and small crops.
  - `degrade_aug`: randomly apply 0 to 2 transforms from the degradation module at random severity 1 to 4 during training.
- **Selection:** best checkpoint by validation closed-set top-1, ties by validation known/unknown AUROC.
- **Logging:** per-epoch loss, validation metrics, learning rates, VRAM peak, seconds per epoch to `results/logs/`.
- **Seeds:** run M3 with seeds 42, 43, 44 for both `no_aug` and `degrade_aug` if time allows (the ablation).
- **Colab fallback:** `scripts/train.py --config ...` must run unchanged on Colab with a different `data_root`.

### 7.6 Identification and open-set decision
- **Gallery:** embeddings of all `train` images per individual. Similarity = cosine.
- **Per-individual score:** the maximum similarity over that individual's gallery images (also compute the mean of top-2 as an alternative).
- **Candidates:** rank individuals by score; return top-3.
- **Confidence signals** (evaluate all three, pick one on validation):
  1. top-1 score,
  2. margin between top-1 and top-2,
  3. softmax over individual scores with temperature T.
- **Abstention:** predict `UNKNOWN` when the chosen confidence is below a threshold `τ`. Choose `τ` **on validation only**, to meet a stated target (for example, accepted-prediction precision at least 0.9, or a stated fraction of unknowns rejected). Document the rule in `configs/eval.yaml`.
- **Calibration:** fit temperature scaling and isotonic regression on validation; report test ECE before and after. Choose the method on validation.

### 7.7 Metrics (`src/spotcheck/eval/`), each with unit tests on tiny hand-computed cases
- **Closed-set:** top-1 and top-5 accuracy, balanced accuracy across individuals.
- **Open-set known vs unknown detection:** AUROC and FPR at 95 percent TPR (treat "unknown" as the positive class, define it once and document).
- **Selective prediction:** risk-coverage curve and AURC; accuracy at coverages 50, 70, 90 percent.
- **Calibration:** ECE with 15 equal-width bins (state the bins), plus a reliability diagram.
- **Robustness:** every metric above per degradation and severity.
- **Operational:** latency per image on GPU and CPU (median and p95 over 200 runs after warmup); peak VRAM.
- **Uncertainty:** bootstrap 95 percent confidence intervals over test queries (1000 resamples, resampling queries); mean ± std across seeds for trained models.

Known-answer tests: AUROC of a perfect ranker is 1.0 and of a reversed ranker is 0.0; ECE of perfectly calibrated synthetic data is near 0; risk-coverage area of an oracle is minimal.

### 7.8 Evaluation protocol freeze
The following are fixed after Sprint 2: the splits (CSV hashes), the degradation parameters, the confidence-signal choice rules, the threshold-selection rule, and the metric definitions. Changes require a `DEVIATIONS.md` entry and owner approval.

### 7.9 Detection, cropping and viewpoint
- **Detector:** YOLO11n via Ultralytics [VERIFY package and weight names at install time], single class `leopard`.
- **Training data:** D1 provides bounding boxes [VERIFIED]; convert to YOLO format. Split by individual/burst groups so near-duplicates do not leak. If boxes are insufficient, use a Roboflow set (check license).
- **Metrics:** precision, recall, mAP@50, mAP@50-95 on a held-out grouped split and on degraded images.
- **Crop:** add a margin of 10 percent; record the effect of detector crops versus ground-truth crops on identification accuracy.
- **Viewpoint:** D1 is annotated with viewpoints [VERIFIED]. Identification should compare like with like (same flank). Options, in order: (a) use ground-truth viewpoint in evaluation and report; (b) train a small viewpoint classifier (left, right, front/back/other) and measure its accuracy; (c) at query time, restrict the gallery to the predicted viewpoint when confidence is high, otherwise search all. Report each option's effect honestly.
- **Edge cases:** no box → `NO_LEOPARD`; multiple leopards → process each, return a list; tiny boxes → return `LOW_QUALITY` with a reason.

### 7.10 Explainable match view
For top candidates, render the query crop and the best-matching gallery image side by side with matched keypoints or regions connected. Use M0 (SIFT inliers) or M4 (LightGlue/LoFTR). Save 20 or more examples to `results/figures/match_examples/`. The caption on every figure and in the UI must read: *"Supports expert review. Not proof of identity."*

### 7.11 Serving layer
- **Python API:** `spotcheck.pipeline.identify(image) -> Result` with fields `status` (`OK`, `NO_LEOPARD`, `UNKNOWN`, `LOW_QUALITY`), `candidates` (up to 3: individual id, score, calibrated confidence), `crop`, `match_view`, `timings_ms`, `model_version`.
- **REST (FastAPI):** `POST /identify` (multipart image), `GET /health`, `GET /version`. Limit upload size (10 MB), validate MIME and decode safely, do not store images unless configured.
- **Web demo (Gradio):** upload, preset degradation buttons, detection overlay, top-3, confidence bar, UNKNOWN banner, match view, and the disclaimer *"Research prototype. Assists expert review. Not for enforcement decisions."*
- **CLI:** `python -m spotcheck.cli identify path.jpg`.
- **Docker:** CPU image for the API; compose file.
- **Telegram bot (optional, last):** token from environment variable `TELEGRAM_BOT_TOKEN`, never committed.

**Result JSON schema** (`src/spotcheck/schemas.py`, validated with pydantic):
```json
{
  "status": "OK | NO_LEOPARD | UNKNOWN | LOW_QUALITY",
  "candidates": [{"individual_id": "L-014", "score": 0.83, "confidence": 0.91}],
  "unknown_threshold": 0.62,
  "crop_bbox": [x1, y1, x2, y2],
  "viewpoint": "left | right | other | null",
  "match_view_png_base64": "...",
  "timings_ms": {"detect": 0, "embed": 0, "search": 0, "total": 0},
  "model_version": "m3-<hash>",
  "disclaimer": "Research prototype. Assists expert review. Not for enforcement decisions."
}
```
(Numbers shown in the schema are placeholders for format only.)

---

## 8. Experiment register

Each experiment has an ID, a question, a setup and an output file. Results go to `results/metrics/<ID>_*.json` and are rendered into `docs/RESULTS.md` by `make report`. Fill `docs/EXPERIMENT_LOG.md` with date, config hash, commit, and a two-line takeaway for each run.

| ID | Question | Setup | Output |
|---|---|---|---|
| E0 | Does the data look right? | EDA on D1, D2 | `results/eda/` |
| E1 | How hard is the task for classical matching? | M0 on val/test, closed and open set | metrics JSON |
| E2 | How good are frozen deep features? | M1 and M2, same protocol | metrics JSON |
| E3 | How fragile is each method to CCTV-like conditions? | E1 and E2 across every degradation and severity | robustness grid + curves |
| E4 | Does fine-tuning help? | M3 (`no_aug`) vs M1 | table |
| E5 | Does degradation augmentation help under degraded tests? | M3 `degrade_aug` vs `no_aug`, 3 seeds | ablation table |
| E6 | Which confidence signal separates known from unknown best? | top-1, margin, softmax on validation | AUROC table |
| E7 | Does calibration help, and how much? | temperature vs isotonic, ECE before and after | reliability diagrams |
| E8 | What does selective prediction buy? | risk-coverage curves per model | figure + AURC table |
| E9 | Does local re-ranking help or hurt? | M3 vs M4 | table + match examples |
| E10 | How much does the detector cost end to end? | GT crops vs detector crops; clean vs degraded | table |
| E11 | Does the method generalize across datasets? | Train on D1, test on D2 (and the reverse if feasible) | table |
| E12 (optional) | Does it work on another spotted cat? | Same pipeline on CzechLynx with its geo-aware and time-aware open-set protocols | table |

**Failure analysis (required, after E8):** list the 20 highest-confidence **wrong** predictions on test, chosen by rule (not hand-picked), save images to `results/failures/`, and write `docs/FAILURE_ANALYSIS.md` grouping them (viewpoint mismatch, low light, partial view, look-alike individuals, label noise). Include which failures the abstention rule did or did not catch.

---

## 9. Sprint plan with dates and day-by-day tasks

**Working assumption:** the coding agent does most implementation; the owner spends about **2 to 3 hours per weekday** and a bit more on weekends reviewing, learning and unblocking. If the owner has less time, the agent still progresses, but review gates (Section 10) pause the work until the owner signs off.

Legend: **[A]** agent task, **[H]** human task, **Gate** = review the owner must pass before the next sprint.

### Sprint 0: Setup and data (Thu Dec 17 to Sun Dec 20)
| Day | Tasks |
|---|---|
| Thu Dec 17 | **[H]** Create the GitHub repo (empty, private at first), create Kaggle and Hugging Face accounts, read Sections 1 and 2 of this plan. **[A]** Read this file fully; post a plan summary; set up repo skeleton, `.gitignore`, Makefile, pre-commit, CI skeleton; install `uv` and Python 3.12. |
| Fri Dec 18 | **[A]** `nvidia-smi`, PyTorch CUDA install, `docs/HARDWARE.md`; install dependencies; pin versions. **[H]** Confirm VRAM figure and free disk space. |
| Sat Dec 19 | **[A]** Download D1 and D2 (Section 4.3); create `MANIFEST.sha256`; unified dataframe; EDA figures. **[H]** Look at 50 images yourself and write 5 sentences about what makes identification hard. |
| Sun Dec 20 | **[A]** `DATA_LICENSES.md`, `DATA_SETUP.md`, E0 report. **[H]** **Gate G0.** |

### Sprint 1: Splits, metrics, degradation (Mon Dec 21 to Sun Dec 27)
| Day | Tasks |
|---|---|
| Mon Dec 21 | **[A]** Implement split protocol (7.2) and leakage tests. |
| Tue Dec 22 | **[A]** Generate splits for D1 and D2; `results/split_summary.md`; cross-check with the library's `OpenSetSplit`. **[H]** Read the summary; explain in your own words why random splits leak. |
| Wed Dec 23 | **[A]** Metrics library with known-answer tests (7.7). |
| Thu Dec 24 | **[A]** Degradation module, tests, examples figure (7.3). **[H]** Look at the figure; flag any transform that looks unrealistic. |
| Fri Dec 25 | **[A]** Evaluation harness: given an embedding function and a split, produce all metrics as JSON. Light day. |
| Sat Dec 26 | **[A]** Config system, logging, seed utilities, CI green. **[H]** Start `docs/HOW_IT_WORKS.md` sections on splits and metrics (write in your own words; the agent corrects). |
| Sun Dec 27 | **[H]** **Gate G1.** |

### Sprint 2: Baselines and the robustness grid (Mon Dec 28 to Sun Jan 3)
| Day | Tasks |
|---|---|
| Mon Dec 28 | **[A]** M1 frozen MegaDescriptor-T embeddings with FAISS or NumPy search. |
| Tue Dec 29 | **[A]** M2 frozen DINOv2. |
| Wed Dec 30 | **[A]** M0 SIFT + RANSAC baseline (slowest; cap runtime, use top-K candidate pruning by M1 if needed, and document it). |
| Thu Dec 31 | **[A]** Run E1 and E2 on validation, then freeze configs. |
| Fri Jan 1 | **[A]** Robustness grid E3 (long job in tmux). Light day for the human. |
| Sat Jan 2 | **[A]** Generate first `docs/RESULTS.md`. **[H]** Read results; write 10 lines: which method is best, where does each break? Start outreach list (Section 14). |
| Sun Jan 3 | **[H]** **Gate G2.** Freeze protocol (7.8). |

### Sprint 3: Fine-tuning and ablation (Mon Jan 4 to Sun Jan 10)
| Day | Tasks |
|---|---|
| Mon Jan 5 | **[A]** Training loop, ArcFace loss with tests, P×K sampler, OOM-safe batch handling. |
| Tue Jan 6 | **[A]** First M3 run (`no_aug`), 1 seed; measure seconds per epoch on the laptop; decide what needs Colab. |
| Wed Jan 7 | **[A]** `degrade_aug` run. **[H]** Read the training log; understand what loss and margin do (explain to the agent). |
| Thu Jan 8 | **[A]** Additional seeds (laptop or Colab). |
| Fri Jan 9 | **[A]** E4 and E5 tables. |
| Sat Jan 10 | **[A]** Learning-curve and per-individual analysis. **[H]** Update `HOW_IT_WORKS.md` (metric learning). |
| Sun Jan 11 (Sprint 3 rolls over) | **[H]** **Gate G3.** |

### Sprint 4: Open-set, calibration, selective prediction (Mon Jan 11 to Sun Jan 17)
| Day | Tasks |
|---|---|
| Mon Jan 12 | **[A]** Confidence signals and E6 on validation. |
| Tue Jan 13 | **[A]** Threshold rule and abstention. |
| Wed Jan 14 | **[A]** Calibration (temperature and isotonic), E7. |
| Thu Jan 15 | **[A]** Risk-coverage curves, E8. |
| Fri Jan 16 | **[A]** `make final-eval` for the frozen best configuration, run once; save outputs. |
| Sat Jan 17 | **[A]** Failure analysis. **[H]** Read 20 failure images; write what you observe. |
| Sun Jan 18 | **[H]** **Gate G4.** |

### Sprint 5: Detection, re-ranking, explainability (Mon Jan 18 to Sun Jan 24)
| Day | Tasks |
|---|---|
| Mon Jan 19 | **[A]** Convert D1 boxes to YOLO format with grouped splits. |
| Tue Jan 20 | **[A]** Train YOLO11n; evaluate; E10 preparation. |
| Wed Jan 21 | **[A]** Viewpoint handling options (7.9), measure each. |
| Thu Jan 22 | **[A]** M4 local re-ranking; E9. |
| Fri Jan 23 | **[A]** Match visualization (7.10), 20+ examples. |
| Sat Jan 24 | **[A]** E10 (end-to-end with detector crops), E11 (cross-dataset). **[H]** Review match views; are they understandable? |
| Sun Jan 25 | **[H]** **Gate G5.** |

### Sprint 6: Product layer (Mon Jan 25 to Sun Jan 31)
| Day | Tasks |
|---|---|
| Mon Jan 26 | **[A]** `pipeline.identify`, result schema, CLI. |
| Tue Jan 27 | **[A]** FastAPI service, tests, error handling. |
| Wed Jan 28 | **[A]** Gradio demo with disclaimer and presets. |
| Thu Jan 29 | **[A]** Docker image and compose; fresh-clone smoke test. |
| Fri Jan 30 | **[A]** Optional Telegram bot. **[H]** Use the demo on 20 images; list confusing UI parts. |
| Sat Jan 31 | **[A]** Fix issues; profile latency. |
| Sun Feb 1 | **[H]** **Gate G6.** |

### Sprint 7: Generality, docs, polish (Mon Feb 1 to Sun Feb 7)
| Day | Tasks |
|---|---|
| Mon Feb 2 | **[A]** Optional E12 on CzechLynx (skip if behind). |
| Tue Feb 3 | **[A]** `HOW_IT_WORKS.md` complete draft with Mermaid diagrams and interview Q&A. |
| Wed Feb 4 | **[A]** `ETHICS_AND_LIMITS.md`, `MODEL_CARD.md`, README. |
| Thu Feb 5 | **[A]** Auto-generate final `docs/RESULTS.md`; verify every number traces to a file. |
| Fri Feb 6 | **[H]** Read `HOW_IT_WORKS.md` aloud; list every sentence you cannot explain; the agent rewrites those parts more simply. |
| Sat Feb 7 | **[H]** Mock interview on the project (ask the agent to quiz you using Section 12.3). |
| Sun Feb 8 | **[H]** **Gate G7.** |

### Sprint 8: Launch (Mon Feb 8 to Sun Feb 14)
| Day | Tasks |
|---|---|
| Mon Feb 9 | **[H]** Record a 60 to 90 second demo video (see 16.5 for the script). |
| Tue Feb 10 | **[H]** Decide the license (16.4), make the repo public, set About, topics, pin it. **[A]** Final cleanup, tags, release notes. |
| Wed Feb 11 | **[H]** Write the post and a short blog (outline from the agent). |
| Thu Feb 12 | **[H]** Send the demo to researchers and the park authority for **feedback** (do not ask for data in the first message). |
| Fri Feb 13 | **[H]** Update resume and LinkedIn with real, measured results only. |
| Sat Feb 14 | **Launch.** |

**Buffer rule:** if a sprint slips, cut in this order: E12, Telegram bot, M5 priors, E11, M4 re-ranking. Never cut leakage tests, the evaluation protocol, calibration, the failure analysis, or honest limitation statements.

---

## 10. Review gates (the owner must pass each before the next sprint)

| Gate | Check |
|---|---|
| **G0** | Data present and verified (counts match), licenses recorded, GPU works, `make test` passes. |
| **G1** | Leakage tests pass; split summary read; metric tests pass; degradation figure looks plausible. |
| **G2** | M0, M1, M2 numbers exist for val and test-protocol-ready; robustness grid generated; protocol frozen. |
| **G3** | M3 trains reproducibly from a config; ablation table exists, even if M3 does not beat M1. |
| **G4** | Calibration and abstention evaluated on validation, then one final test evaluation; failure analysis written. |
| **G5** | Detector and end-to-end numbers exist; match views reviewed. |
| **G6** | Fresh clone runs the demo; API tests pass; disclaimer visible. |
| **G7** | Every number in docs traces to `results/`; the owner can explain each decision. |

At each gate the owner asks the agent: "Show me the evidence for every acceptance item", and checks the files himself.

---

## 11. Testing and quality

- **Unit tests:** splits (leakage), degradation (determinism, monotonicity), metrics (known answers), ArcFace loss (shapes, gradient flows), pipeline status handling, API (valid image, corrupt image, no leopard, oversized upload).
- **Integration test:** a tiny synthetic dataset (a few dozen images) that runs the entire pipeline on CPU in under 5 minutes, used by CI.
- **Lint and types:** ruff, black; type hints on public functions.
- **Reproducibility test:** two runs with the same seed and config produce identical metrics (within floating-point tolerance); document any GPU nondeterminism.
- **Security basics:** upload size limit, MIME validation, no path traversal, no secrets in git (add a pre-commit secret scan), no images stored by default.
- **Performance:** record latency and memory per stage in `results/metrics/latency.json`.

---

## 12. Documentation deliverables

### 12.1 README.md (must contain)
What it is in two sentences; a demo GIF placeholder; quick start (clone, `make setup`, `make data`, `make demo`); results table (generated, from real runs); limitations paragraph (public datasets, prototype, not deployed); ethics statement link; citations; license.

### 12.2 `docs/HOW_IT_WORKS.md` (for the owner to learn from)
Plain-language explanation with Mermaid diagrams of: the problem, the pipeline, why group-aware splits, what open-set means, how embeddings and ArcFace work, why calibration matters, how to read a risk-coverage curve, what each experiment found, and what could go wrong. The agent flags anything it is unsure about.

### 12.3 Interview Q&A (inside HOW_IT_WORKS)
Include honest short answers to, at least:
1. Why did you use identity- and burst-aware splits? What would random splits have done?
2. What is the difference between closed-set and open-set, and why does it matter here?
3. How does ArcFace differ from plain softmax and from triplet loss?
4. How did you choose the abstention threshold, and on what data?
5. What does ECE measure and what are its weaknesses?
6. What does the risk-coverage curve tell a wildlife officer?
7. Which degradation hurt most, and why do you think so?
8. Where does your system fail, and how would you improve it with Mumbai data?
9. What are the ethical risks and how do you limit them?
10. What would you do next with six more months?

### 12.4 Other docs
`ETHICS_AND_LIMITS.md` (see 17.5), `MODEL_CARD.md` (intended use, data, metrics, robustness, failure modes, license), `DATA_LICENSES.md`, `DEVIATIONS.md`, `EXPERIMENT_LOG.md`, `HARDWARE.md`, `DATA_SETUP.md`, and one `docs/sprint_reports/sprint_N.md` per sprint.

### 12.5 Citations to include
WildlifeDatasets toolkit (Čermák et al., WACV 2024); MegaDescriptor model cards; WildlifeReID-10k (CVPRW 2025); LeopardID2022 (WildMe and Botswana Predator Conservation Trust); LeopardID102 and the "Spotted" paper (arXiv 2607.00804, as listed on the dataset page); the leopard-ID ArcFace paper (arXiv 2411.01962); YOLO (Ultralytics); any matcher used. Check each reference on its own page before citing.

---

## 13. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| 4 GB VRAM too small for training | Medium | Swin-T at 224, AMP, small batches, gradient accumulation; Colab/Kaggle for sweeps; start with frozen models so results exist early |
| LeopardID2022 download needs manual steps | Medium | Documented fallback (Section 4.3), stop and ask the owner |
| Few images per individual make fine-tuning overfit | High | Strong evaluation by seed, early stopping, compare to frozen baselines honestly, report if M3 does not win |
| Split leakage inflates results | High | Leakage tests, burst grouping, cross-check with library splits |
| Unlabeled images treated as unknowns by mistake | Medium | Explicit rule in 4.2 and a test |
| Library licenses (AGPL, CC BY-NC) restrict use | Medium | Section 4.4, owner decision in 16.4, document in README |
| M0 (SIFT) too slow | Medium | Prune candidates using M1 top-K, cap runtime, document |
| Time runs out | Medium | Buffer rule in Section 9 |
| Overclaiming | High | Rule 1 and 8; limitation text is mandatory |
| Misuse concern (identifying individual wild animals for harmful ends, or punitive decisions) | Low to medium | Ethics doc, disclaimers, no location disclosure, assist-expert framing |
| Owner cannot explain his own project | High (it happened before) | Gates G7, daily "explain it back" tasks, mock interview |

---

## 14. Parallel track: portfolio, outreach and job search

Do not wait for launch day to start. Honest framing at each stage.

| When | Action |
|---|---|
| **Now to Jan 3** | Fix GitHub profile (pin your best repos, replace the decorated README with plain text), tighten the resume to one page, build the outreach tracker (name, company, date, reply). |
| **From Jan 4** | Send 10 outreach messages a day. Say "I'm building an open-source leopard re-identification system; here is the repo and the plan". Do **not** quote results you do not yet have. |
| **From Jan 18** | Add real numbers as they exist (each with its source file). |
| **Feb 10 to Feb 14** | Launch: public repo, demo video, post, send to researchers for feedback. |
| **Continuous** | 30 to 60 minutes of DSA practice on weekdays. |
| **Exams** | If an exam block falls inside a sprint, move that sprint's dates; the order never changes. |

Outreach to wildlife researchers: send the demo and ask for **feedback** only. Do not imply endorsement or collaboration unless it is real.

---

## 15. Definition of done

- [ ] Fresh clone: `make setup`, `make test` pass on the owner's machine (CPU CI also green).
- [ ] D1 and D2 verified; licenses recorded.
- [ ] Leakage tests pass; open-set protocol implemented; splits committed with hashes.
- [ ] M0, M1, M2, M3, M4 evaluated; E1 to E11 results exist (E12 optional).
- [ ] Robustness grid and degradation figure produced.
- [ ] Calibration and abstention evaluated; final test evaluation run once on frozen configuration.
- [ ] Detector evaluated and integrated; end-to-end results exist.
- [ ] Match visualization with 20+ examples.
- [ ] API, web demo, CLI work; Docker image builds.
- [ ] Failure analysis written with rule-based selection.
- [ ] README, HOW_IT_WORKS, ETHICS, MODEL_CARD, DATA_LICENSES, DEVIATIONS complete; every number traces to `results/`.
- [ ] No secrets, datasets, or checkpoints committed.
- [ ] Demo video recorded by the owner; the owner can explain every component.

---

## 16. Prompts to give the agent

### 16.1 Kickoff prompt
> Read `SPOTCHECK_MASTER_PLAN.md` fully. Follow Section 1 strictly. Summarize your plan for Sprint 0 and Sprint 1 in under 300 words. List every item marked [VERIFY] you will check first, and anything blocking. Then start Sprint 0. After each sprint, produce the sprint report in the format of 16.3 and wait for my go-ahead.

### 16.2 Per-sprint prompt
> Start Sprint N from `SPOTCHECK_MASTER_PLAN.md` Section 9. Work through the tasks marked [A] in order. Commit after each task. When finished, run all tests, produce the sprint report, and list what I (the owner) must review for the gate. Do not start Sprint N+1.

### 16.3 Sprint report format (`docs/sprint_reports/sprint_N.md`)
1. What was done (bullets, with commit hashes).
2. What was **not** done and why.
3. Results produced (file paths and key numbers copied from those files).
4. Deviations from the plan (and the `DEVIATIONS.md` entries).
5. Risks and blockers.
6. What the owner must review for the gate, with exact file paths.
7. Items marked [VERIFY] that were checked, with the outcome.

### 16.4 Decisions the owner must make (the agent asks, does not choose)
1. **Repo license.** Because `wildlife-datasets` is AGPL-3.0, choose between licensing our repo AGPL-3.0, or keeping that library only in an isolated data-prep step and licensing our own code permissively. Read the license texts first.
2. Whether to include the optional Telegram bot.
3. Whether to run the optional CzechLynx experiment.
4. Whether to publish the processed splits (they contain image identifiers, not images).
5. Whether to pursue a workshop paper after Gate G7.

### 16.5 Demo video script (owner records; 60 to 90 seconds)
1. (0 to 10 s) The problem: "In Mumbai, leopards live next to the city. After an attack, someone has to work out which leopard it was."
2. (10 to 25 s) Show a blurry night image and the system's top-3, with the match view.
3. (25 to 40 s) Show an image of an animal not in the database; the system says UNKNOWN.
4. (40 to 55 s) Show the robustness curve: what happens as images get worse.
5. (55 to 75 s) State the limits honestly: public datasets, prototype, assists experts.
6. (75 to 90 s) Repo link and what you'd do next with real data.

---

## 17. Appendices

### 17.1 Example config files
`configs/data.yaml`
```yaml
datasets:
  leopardid2022: {root: data/raw/LeopardID2022, enabled: true}
  leopardid102:  {root: data/raw/LeopardID102,  enabled: true}
min_images_per_individual: 3
unknown_fraction_val: 0.15
unknown_fraction_test: 0.15
burst_minutes: 10
near_duplicate_cosine: 0.95
seeds: [42, 43, 44]
```
`configs/train/base.yaml`
```yaml
backbone: hf-hub:BVRA/MegaDescriptor-T-224
image_size: 224
batch_P: 8
batch_K: 4
grad_accum: 2
epochs: 40
optimizer: {name: adamw, lr_backbone: 1.0e-5, lr_head: 1.0e-3, weight_decay: 0.05}
scheduler: {name: cosine, warmup_epochs: 2}
loss: {name: arcface, margin: 0.3, scale: 30}
amp: true
num_workers: 4
early_stopping_patience: 6
augmentation: degrade_aug   # or no_aug
flip: false
```
(All values are starting points to tune on validation; record changes in `EXPERIMENT_LOG.md`.)

`configs/eval.yaml`
```yaml
confidence_signals: [top1, margin, softmax_T]
threshold_rule: {type: target_precision, value: 0.90, on: val}
calibration: [temperature, isotonic]
ece_bins: 15
bootstrap: {n: 1000, ci: 0.95}
robustness:
  transforms: [ir_night, motion_blur, defocus_blur, low_res, jpeg, low_light, occlusion, partial_crop, cctv_preset]
  severities: [1, 2, 3, 4, 5]
```

### 17.2 Metric definitions
- **ECE** = Σ over bins b of (|B_b| / N) · |acc(B_b) − conf(B_b)|, with 15 equal-width bins.
- **AURC** = area under the curve of risk (1 − accuracy among accepted) versus coverage, accepting predictions in decreasing confidence order.
- **FPR@95TPR** = false positive rate when the threshold is set so that 95 percent of positives (unknowns) are detected.
- **Top-k accuracy** = fraction of known-individual queries whose true identity is among the k highest-scoring individuals.

### 17.3 Makefile skeleton (agent fills in)
```make
setup:      ; uv venv --python 3.12 .venv && uv pip install -r requirements.txt
data:       ; python scripts/download_data.py
eda:        ; python scripts/eda.py
splits:     ; python scripts/make_splits.py
test:       ; pytest -q
lint:       ; ruff check . && black --check .
baselines:  ; python scripts/run_baselines.py --config configs/eval.yaml
train:      ; python scripts/train.py --config configs/train/base.yaml
calibrate:  ; python scripts/calibrate.py
final-eval: ; python scripts/final_eval.py   # test set, frozen configs only
robustness: ; python scripts/robustness_grid.py
detector:   ; python scripts/train_detector.py
demo:       ; python app/gradio_app.py
api:        ; uvicorn spotcheck.api:app --host 0.0.0.0 --port 8000
docker:     ; docker compose -f docker/compose.yaml up --build
report:     ; python scripts/make_report.py
```

### 17.4 README results table template (fill only from `results/`)
| Method | Closed-set top-1 | Open-set AUROC | AURC | ECE (calibrated) | CCTV-preset top-1 (severity 3) |
|---|---|---|---|---|---|
| M0 SIFT+RANSAC | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN |
| M1 MegaDescriptor-T frozen | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN |
| M2 DINOv2-S frozen | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN |
| M3 fine-tuned (degrade_aug) | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN |
| M4 M3 + re-rank | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN |

### 17.5 Ethics and limits statement (adapt into `ETHICS_AND_LIMITS.md`)
1. SpotCheck assists human experts and is never a sole basis for decisions about trapping, relocating or harming an animal, or about blaming people.
2. All models are trained and evaluated on public datasets from other regions. Performance on Mumbai animals is unknown.
3. Errors are possible, especially under low light, partial views, unusual poses and look-alike individuals. The system reports uncertainty and may abstain; abstention is a feature.
4. No exact locations of real animals are published. No scraped or private footage is used.
5. Dataset and model licenses are respected; MegaDescriptor weights are non-commercial.
6. The project is a research prototype with no deployment claim.

### 17.6 Quick reference of verified facts used in this plan
- `wildlife-datasets` installs with `pip install wildlife-datasets`; datasets load as `datasets.<Name>.get_data(path)` then `datasets.<Name>(path)` with `.df` and `.summary`; code license AGPL-3.0; it lists 63 datasets and includes LeopardID102 (added July 2026) and LeopardID2022.
- LeopardID2022 is a WildMe dataset from Botswana Predator Conservation Trust data with day and night photos of widely varying quality, annotated with viewpoints and bounding boxes. LeopardID102 has 717 labeled images of 102 leopards (Zimbabwe), 148 additional unlabeled leopard images, no official split, and a library-provided time-aware 80/20 split.
- Split tools: `ClosedSetSplit`, `OpenSetSplit`, `DisjointSetSplit`, `TimeProportionSplit`, `TimeCutoffSplit`, and `analyze_split`.
- MegaDescriptor-T-224 is a Swin-T loadable as `timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", pretrained=True)`; license CC BY-NC 4.0 (checked on the L-224 card); model-card preprocessing is resize 224, normalize mean and std 0.5.
- `wildlife-tools` provides `ImageDataset` and `DeepFeatures`; install from GitHub.
- CzechLynx has 30k+ camera-trap images, 219 individuals, and geo-aware plus time-aware open-set and closed-set protocols.
