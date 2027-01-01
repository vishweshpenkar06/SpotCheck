# SpotCheck: Open-Set Leopard Identification with Calibrated "I Don't Know"

**Audience:** a coding agent (Claude Code or similar) that will build this repository end to end.
**Owner:** a third-year AI/ML student in Navi Mumbai building a portfolio project.
**Status:** specification v1. Read this whole file before writing any code.

---

## 0. Rules for the agent (read first, they override everything else)

1. **Never invent results.** Every number in any README, table, or doc must come from a script you actually ran, saved under `results/`. If something was not run, write "NOT RUN" in its place. Do not estimate, round up, or copy numbers from papers into our results tables.
2. **Verify APIs before using them.** This spec names libraries and loaders from memory. Before relying on any function name, model ID, or dataset loader, read the library's current docs or source in the environment (`pip show`, `help()`, the repo README). If something differs from this spec, follow the real API and note the difference in `docs/DEVIATIONS.md`.
3. **Respect licenses and privacy.** Do not scrape CCTV, news, or social media videos. Do not redistribute any dataset. Do not publish exact locations of real animals. Record every dataset's license in `DATA_LICENSES.md`.
4. **Reproducibility.** Fix seeds, pin dependency versions, log configs and git commit hash with every run.
5. **Small, working steps.** One commit per completed phase, with a clear message. Run the tests before every commit. Never leave the repo broken.
6. **Do not change the evaluation protocol after seeing results.** If you think the protocol is wrong, write the concern in `docs/DEVIATIONS.md` and ask the owner.
7. **Report honestly.** If a method fails or underperforms the baseline, report it. A truthful negative result is acceptable; a fabricated positive one is not.
8. **Ask before** archiving or deleting anything, pushing to GitHub, or installing system-level packages (use a virtual environment).

---

## 1. Project summary

**One-line pitch:** "Shazam for leopards": given an image of a leopard (including blurry, night, partial-view frames), return the top candidate individuals with a calibrated confidence, show which spot regions matched, and say **UNKNOWN** when the animal is not in the database.

**Why it matters:** In Mumbai's Sanjay Gandhi National Park area, officials decide which leopard was responsible for an attack partly by comparing spot patterns by eye. A wrong match can mean the wrong animal is caged. A tool that assists experts, shows its evidence, and admits uncertainty is useful. It must never replace expert judgment.

**What is new (be accurate in all write-ups):**
- Existing methods for animal re-identification already exist (HotSpotter, MegaDescriptor, WildFusion, and others). We do **not** claim a new architecture.
- Our contribution is (a) a rigorous **open-set** evaluation with calibrated abstention, (b) a systematic **robustness study** under CCTV-like degradations, (c) an **explainable** matching view, and (d) a complete, reproducible, open-source pipeline with a demo.

**Hard limitation to state everywhere:** training and evaluation use public leopard datasets (not Mumbai animals). The project is a prototype, not a deployed system.

---

## 2. Hardware and environment

- **Machine:** ASUS TUF Gaming F15, Intel i7-12700H (20 threads), 16 GB RAM, NVIDIA GeForce RTX 3050 Laptop GPU (often 4 GB VRAM, **verify with `nvidia-smi`** and record in `docs/HARDWARE.md`), Intel Iris Xe iGPU.
- **OS:** Nobara Linux (Fedora-based), KDE Plasma on Wayland.
- **Implications:**
  - Use a Python virtual environment (`python -m venv .venv`) or `uv`. Do not use system Python.
  - Install the PyTorch build matching the installed NVIDIA driver; verify with `torch.cuda.is_available()`.
  - Plotting must be headless (use the `Agg` backend); do not depend on a display.
  - With about 4 GB VRAM: use mixed precision (`torch.autocast`), small batches (8 to 16), gradient accumulation, and a small backbone. Detect OOM gracefully and fall back to smaller settings via config.
  - Heavy sweeps or large backbones should be designed to run on free Colab or Kaggle GPUs. Provide a `notebooks/colab_train.ipynb` or a script that runs there with the same config files.
- **Python:** 3.11 or 3.12. Pin versions in `requirements.txt` (or `pyproject.toml` with a lock file).

---

## 3. Data

All data must be public and used within its license. Use the **wildlife-datasets** package (`pip install wildlife-datasets`), which provides downloaders, unified metadata and split utilities for many re-identification datasets.

### 3.1 Identity datasets (for training and evaluating identification)
| Dataset | Use | Notes |
|---|---|---|
| **LeopardID2022** | Primary | Published by WildMe from Botswana Predator Conservation Trust data. Contains day and night photos of widely varying quality. The loader renames "unknown" animals; check how they are labeled and exclude or handle them explicitly. |
| **LeopardID102** | Secondary / robustness cross-check | 102 individuals, 717 labeled images (per its paper). Only use if the loader exists in the installed version of the library. |

- Download via the library's `get_data` helper for each dataset class. Check the library docs for the exact call, and for any Kaggle credentials or terms the dataset needs. If a dataset needs manual download, write `docs/DATA_SETUP.md` with exact steps and stop to ask the owner.
- Store raw data under `data/raw/` (git-ignored). Never commit images.
- Write a loader `src/spotcheck/data/` that returns a unified dataframe: `image_id, path, identity, viewpoint (if available), timestamp (if available), source_dataset, bbox (if available)`.
- First deliverable of data work: `notebooks/01_eda.ipynb` or `scripts/eda.py` producing: images per individual histogram, number of individuals, image resolution distribution, day/night proportion if inferable, viewpoint distribution if available. Save figures under `results/eda/`.

### 3.2 Detector datasets (for finding the leopard in a frame)
- Option A (preferred): if the identity datasets provide bounding boxes or segmentation masks, use them to train/validate the detector.
- Option B: Roboflow Universe leopard detection datasets. Check each dataset's license before use; record it in `DATA_LICENSES.md`. Some sets have no validation or test split, so create your own split and make sure it is grouped so near-duplicates do not leak.
- Detector: YOLO11n (Ultralytics) fine-tuned for a single class "leopard". Verify the Ultralytics package name and model string at install time.

### 3.3 What we do NOT have, and must not fake
- **No public Mumbai leopard CCTV dataset exists to our knowledge.** Do not scrape or download videos from news or social media into the repo.
- Real CCTV conditions are **simulated** (Section 5). Any demo video must use clips the owner has permission to use, and the README must say identity accuracy was measured on the public datasets, not on such clips.

---

## 4. Splits (the most important correctness detail)

Random splits leak near-duplicate images of the same individual from the same camera or moment, inflating scores. Therefore:

1. Use **similarity-aware or group-aware splits**. The wildlife-datasets package includes split utilities and the WildlifeReID-10k work provides similarity-aware splits for closed-set and open-set settings. Read the docs and use them. If they are unavailable for a dataset, implement grouped splitting by (individual, capture day or camera) when metadata exists, otherwise by clustering near-duplicates with embedding similarity and keeping clusters together.
2. Define two protocols and implement both in `src/spotcheck/data/splits.py`:
   - **Closed-set:** every test individual also appears in the gallery/train set (different images).
   - **Open-set:** hold out a fixed fraction of **individuals entirely** (suggested 20 to 30 percent) as "unknown". They appear only in validation-unknown and test-unknown, never in training or the gallery.
3. Create separate **train / val / test** partitions. Validation is used only for hyperparameters, calibration and threshold selection. **Test is touched once per final configuration.**
4. Save every split as a CSV in `data/splits/` with a hash, and write a test (`tests/test_splits.py`) that asserts no image appears in two partitions, no unknown individual appears in train or gallery, and (where metadata allows) no same-day capture leaks across partitions.
5. Document exact split sizes in `results/split_summary.md`, generated by a script.

---

## 5. Degradation (CCTV simulation) module

Implement `src/spotcheck/degrade.py` with deterministic, seedable transforms, each with severity levels 1 to 5:

- **IR / night look:** convert to grayscale, flatten contrast, add sensor noise, simulate a bright center and dark vignette.
- **Motion blur:** linear kernel with increasing length and random angle.
- **Gaussian blur / defocus.**
- **Low resolution:** downscale by a factor then upscale back (factors such as 2, 3, 4, 6, 8).
- **JPEG / video compression artifacts:** decreasing quality.
- **Low light:** gamma and noise.
- **Partial view / occlusion:** random crop of the animal region and random rectangular occlusions (cover 10 to 50 percent).
- **Combined:** a "realistic CCTV" preset mixing IR look, blur, low resolution and compression.

Requirements:
- Every transform has unit tests (shape preserved, deterministic with a seed, severity monotonic in an image-quality proxy such as variance of Laplacian or PSNR vs original).
- Provide `scripts/make_degraded_testset.py` that writes a degraded copy of the test set for each transform and severity as a lookup table (do not duplicate image files unnecessarily; generate on the fly if storage is a concern).
- Include a figure `results/figures/degradation_examples.png` showing each transform at several severities on the same image.

---

## 6. Models

Implement behind a common interface (`src/spotcheck/models/base.py`): `embed(images) -> vectors` or `score(query, gallery) -> similarities`.

| ID | Method | Notes |
|---|---|---|
| **M0** | Classical local-feature baseline (SIFT + ratio test + RANSAC geometric verification via OpenCV) | A stand-in for HotSpotter. If HotSpotter itself can be installed and run easily, add it as M0b. Do not spend more than a few hours fighting its installation. |
| **M1** | MegaDescriptor, **frozen** | Load via the Hugging Face hub as the wildlife-tools docs describe (a model ID of the form `BVRA/MegaDescriptor-...`). **Choose a small variant that fits about 4 GB VRAM** (check the available variants; a Swin-Tiny at 224 resolution is the likely fit). Verify model IDs before use. |
| **M2** | DINOv2, **frozen** | Small variant (ViT-S/14) via torch hub or Hugging Face. |
| **M3** | **Fine-tuned** MegaDescriptor (or the best small backbone) with ArcFace-style metric-learning loss and **robustness augmentations** from Section 5 applied during training | The main trained model. Use AMP, small batch, gradient accumulation. Train only on the train partition. |
| **M4** | M3 embeddings for retrieval, then **local-feature re-ranking** of the top-K with a learned matcher (LightGlue or LoFTR; verify availability) | Produces the match visualization; evaluate whether re-ranking helps. |
| **M5 (stretch)** | Spatio-temporal priors (location/time) | **Only if** the datasets include usable timestamps or locations. Otherwise skip and say so. |

Training details for M3:
- Config-driven (YAML): backbone, image size, batch size, learning rate, epochs, loss margin and scale, augmentation strength, seed.
- Sampling: balanced identity sampling (P identities x K images) if the class distribution is skewed.
- Early stopping on validation closed-set top-1.
- Save checkpoints under `checkpoints/` (git-ignored), and log metrics (TensorBoard or a simple CSV).
- Include an ablation: with vs without degradation augmentation.

---

## 7. Identification, open-set and calibration

### 7.1 Gallery and retrieval
- The gallery holds embeddings for known individuals (from the train/gallery partition). Use cosine similarity. Use FAISS (CPU) if available, or plain NumPy/PyTorch for these dataset sizes.
- Per-individual score = the max (and optionally mean of top-k) similarity over that individual's gallery images.
- Output: ranked candidate individuals with scores.

### 7.2 Open-set decision ("UNKNOWN")
- Primary confidence score: the top-1 individual score (max cosine similarity) and, as alternatives, the margin between top-1 and top-2, and a softmax over individual scores with a temperature.
- **Abstain** (predict UNKNOWN) when confidence is below a threshold chosen **on validation** to meet a stated target (for example, a target precision on accepted predictions). Document the rule.
- **Calibration:** fit temperature scaling or isotonic regression on validation, evaluate on test. Report before and after.

### 7.3 Metrics (implement in `src/spotcheck/eval/`, with tests on tiny synthetic cases)
- **Closed-set:** top-1 and top-5 accuracy; also balanced accuracy across individuals.
- **Open-set known vs unknown detection:** AUROC and FPR at 95 percent TPR.
- **Selective prediction:** the **risk-coverage curve** and area under it (AURC); accuracy of accepted predictions at several coverage levels.
- **Calibration:** Expected Calibration Error (ECE) with the bin count stated, and a reliability diagram.
- **Robustness:** every metric above as a function of degradation type and severity; plot degradation curves per model.
- **Operational:** inference latency per image on the laptop GPU and CPU, and peak VRAM.
- Report mean and a simple uncertainty (for example, bootstrap 95 percent confidence intervals over test images, or multiple seeds for trained models; at least 3 seeds for M3 if time allows).

### 7.4 Required experiment tables (auto-generated into `docs/RESULTS.md` from saved result files)
1. Closed-set accuracy: M0, M1, M2, M3, M4 on clean test.
2. Open-set: AUROC, FPR@95TPR, AURC for each model on clean test.
3. Robustness grid: top-1 vs degradation type and severity for each model.
4. Calibration: ECE before/after calibration; reliability diagram.
5. Ablation: M3 with and without degradation augmentation.
6. Failure analysis: at least 20 error cases per major failure mode with images saved to `results/failures/` and a written summary of patterns (viewpoint mismatch, low light, partial view, similar-looking individuals). Do not cherry-pick: choose cases by a fixed rule (for example, the highest-confidence errors).

---

## 8. Detection and cropping pipeline

- `src/spotcheck/detect/`: YOLO11n fine-tuned for "leopard". Report precision, recall, mAP@50 and mAP@50-95 on a held-out grouped split, and on the degraded test images.
- Crop with a small margin. Record how much end-to-end accuracy changes when using detector crops vs ground-truth crops (if the datasets provide boxes).
- Handle viewpoint: if viewpoint labels exist (left/right flank), note that matching should compare the same flank; implement a flank check or a viewpoint classifier only if the metadata supports it. If not available, document this limitation.
- Handle the no-detection and multi-leopard cases explicitly (return a clear status, never crash).

---

## 9. Explainable matching view

For the top candidates, render a side-by-side image: the query crop and the matched gallery image, with matched keypoints or regions drawn (from M0 or M4). Save examples as `results/figures/match_examples/`. This visualization is part of the demo, and its caption must state that it supports expert review and is not proof of identity.

---

## 10. Product layer

### 10.1 Python API
`src/spotcheck/pipeline.py` exposing `identify(image) -> Result` with: status (OK, NO_LEOPARD, UNKNOWN), top-3 candidates with calibrated confidences, the cropped image, the match visualization, and timings.

### 10.2 REST service
FastAPI app `src/spotcheck/api.py` with:
- `POST /identify` (image upload) returning JSON as above, with the visualization as base64 or a URL.
- `GET /health` and `GET /version` (model checkpoint hash, config, git commit).
- Request size limit and image-type validation. No images are stored unless explicitly configured.

### 10.3 Web demo
A simple Gradio (or Streamlit) app that: uploads an image or a degradation-preset button, shows the detection, top-3 candidates, confidence, UNKNOWN banner when abstaining, and the match visualization. Include a clear on-screen disclaimer: "Research prototype. Assists expert review. Not for enforcement decisions."

### 10.4 Optional Telegram bot
Using `python-telegram-bot`: user sends a photo, bot replies with the result card. The bot token must come from an environment variable (`TELEGRAM_BOT_TOKEN`), never committed. Keep this optional and last.

### 10.5 Packaging
- `docker/Dockerfile` for the API (CPU is fine) and a `docker compose` file.
- A CLI: `python -m spotcheck.cli identify path/to/image.jpg`.

---

## 11. Repository layout

```
spotcheck/
  README.md
  SPOTCHECK_AGENT_SPEC.md          # this file
  DATA_LICENSES.md
  LICENSE                          # ask the owner; MIT or Apache-2.0 for code
  pyproject.toml / requirements.txt
  Makefile                         # setup, data, splits, train, eval, demo, test
  configs/                         # YAML: data, models, train, eval, degrade
  data/                            # git-ignored: raw/, splits/ (splits CSV may be committed)
  checkpoints/                     # git-ignored
  results/                         # metrics JSON/CSV, figures, failures (figures committed, raw data not)
  docs/
    HARDWARE.md
    DATA_SETUP.md
    DEVIATIONS.md
    RESULTS.md                     # generated
    HOW_IT_WORKS.md                # owner-facing explanation (see Section 13)
    ETHICS_AND_LIMITS.md
    MODEL_CARD.md
  notebooks/
  scripts/
  src/spotcheck/
    data/ degrade.py models/ detect/ eval/ pipeline.py api.py cli.py
  tests/
  docker/
```

---

## 12. Phases, tasks and acceptance criteria

Complete in order. Commit after each phase. Do not start a phase until the previous phase's acceptance criteria pass.

### Phase 0: Setup (target: day 1)
- Create the repo, virtual environment, pinned dependencies, Makefile, `.gitignore` (data, checkpoints, `.venv`, secrets), pre-commit (ruff, black) and a minimal CI workflow (lint + tests on CPU).
- Verify GPU: print `nvidia-smi` summary and `torch.cuda.is_available()`; write `docs/HARDWARE.md`.
- **Accept when:** `make setup && make test` passes on a clean checkout; GPU status is recorded.

### Phase 1: Data and EDA (days 2-3)
- Download LeopardID2022 (and LeopardID102 if available) via the library; unify metadata; write the EDA outputs; fill `DATA_LICENSES.md`.
- **Accept when:** `results/eda/` exists, the unified dataframe loads in under a minute, license notes are written, and the "unknown" labeling in LeopardID2022 is documented.

### Phase 2: Splits and metrics (days 3-5)
- Implement closed-set and open-set splits and the leakage tests; implement all metrics with unit tests.
- **Accept when:** split tests pass, `results/split_summary.md` is generated, and metric tests (including known-answer cases for AUROC, ECE, risk-coverage) pass.

### Phase 3: Degradation module (days 5-6)
- Implement and test every transform and the preset; generate the examples figure.
- **Accept when:** tests pass and `degradation_examples.png` exists and looks right (open it and check by eye).

### Phase 4: Baselines M0, M1, M2 (week 2)
- Implement the three baselines; run closed-set and open-set evaluation on val, then test; run the robustness grid.
- **Accept when:** result files exist for each model; a first draft of `docs/RESULTS.md` is auto-generated; runtime fits the laptop GPU.

### Phase 5: Fine-tuning M3 and ablation (weeks 3-4)
- Implement training with robustness augmentation; train with and without it; multiple seeds if time allows; calibration fit on val.
- **Accept when:** training is reproducible from a config, checkpoints and logs are saved, the ablation and calibration tables are generated, and results are reported even if M3 does not beat M1.

### Phase 6: Detection and cropping (week 4)
- Fine-tune YOLO11n, evaluate, integrate crops, measure the end-to-end effect.
- **Accept when:** detector metrics and the crop-vs-ground-truth comparison are saved.

### Phase 7: Re-ranking (M4) and match visualization (week 5)
- Add local-feature re-ranking and the explainable view; evaluate whether it improves results.
- **Accept when:** visualization examples exist for at least 20 queries and M4 metrics are reported honestly.

### Phase 8: Pipeline, API, demo (weeks 5-6)
- Implement `identify`, the FastAPI service, the Gradio demo, the CLI and Docker.
- **Accept when:** `make demo` starts the UI, `curl` against `/identify` returns valid JSON, an image with no leopard returns `NO_LEOPARD`, an unseen individual triggers `UNKNOWN` on at least some examples, and API tests pass.

### Phase 9: Failure analysis and docs (week 6)
- Produce the failure analysis; write `HOW_IT_WORKS.md`, `ETHICS_AND_LIMITS.md`, `MODEL_CARD.md`; write the README.
- **Accept when:** all docs exist, every number in them traces to a file under `results/`, and the README states the limitations from Section 1.

### Phase 10 (optional stretch)
- Telegram bot; spatio-temporal priors if metadata allows; a Colab notebook that reproduces the main result.

---

## 13. Documentation requirements

- **README.md:** what it is, a demo GIF placeholder (the owner records it), quick start, results table (from real runs), the limitations paragraph, citations, and license.
- **docs/HOW_IT_WORKS.md:** written for the **owner to learn from**. Explain in plain language, with small diagrams (Mermaid), each component and design decision: why group-aware splits, what open-set means, how metric learning and ArcFace work, why calibration matters, what the risk-coverage curve shows, and what each experiment found. Include a section "Questions an interviewer might ask, with short honest answers". Flag anything you are unsure about.
- **docs/ETHICS_AND_LIMITS.md:** assists experts and does not replace them; not for enforcement or punishment decisions; public datasets only; possible errors and failure modes; privacy and no location disclosure; dataset licenses and credits; no claim of deployment.
- **docs/MODEL_CARD.md:** intended use, data, metrics, robustness results, known failure cases, license.
- Cite sources properly: MegaDescriptor / WildlifeDatasets, WildlifeReID-10k, LeopardID2022 (WildMe and the Botswana Predator Conservation Trust), YOLO, and any matcher you use.

---

## 14. Quality bar

- Tests: unit tests for data splits, degradations, metrics, pipeline status handling and the API. Target meaningful coverage of the logic, not a vanity number.
- Lint and format clean (ruff, black). Type hints on public functions.
- Config-driven experiments; no magic numbers in scripts.
- Clear logging and helpful error messages. Graceful behavior on corrupt images, empty inputs, CUDA out-of-memory and missing checkpoints.
- Every script has `--help` and a one-line docstring.

---

## 15. Definition of done

- [ ] Fresh clone runs `make setup`, `make test` successfully.
- [ ] Splits are leak-free and tested; open-set protocol implemented.
- [ ] M0 to M4 evaluated; M3 ablation done; calibration reported.
- [ ] Robustness grid and degradation figures produced.
- [ ] Detector evaluated and integrated.
- [ ] API, web demo and CLI work; Docker image builds.
- [ ] All docs written; every reported number traces to `results/`.
- [ ] `DATA_LICENSES.md`, `ETHICS_AND_LIMITS.md` and `DEVIATIONS.md` complete.
- [ ] No secrets, datasets or checkpoints committed.

---

## 16. Tasks only the human owner can do (the agent should list these at the end, not attempt them)

1. Record the 60-90 second demo video (using clips he has permission to use, or the degraded dataset images).
2. Read `docs/HOW_IT_WORKS.md` and be able to explain every decision out loud before applying anywhere.
3. Decide the license, create or confirm the GitHub repo, and pin it with a good About description and topics.
4. Write the short blog post or LinkedIn post (the agent may draft an outline).
5. Contact wildlife researchers or the park authority with the working demo to ask for feedback. Do not ask for data in the first message, and do not claim any endorsement.
6. Decide whether to pursue a workshop paper once results are final.

---

## 17. Suggested first prompt to give the agent

> Read `SPOTCHECK_AGENT_SPEC.md` fully. Start at Phase 0. Before coding, summarize your plan for Phases 0 to 2 in a short message, list anything in the spec you could not verify, and ask me about anything blocking. Follow the rules in Section 0 strictly. After each phase, show me the acceptance-criteria results and wait for my go-ahead.
