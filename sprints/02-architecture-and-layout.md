# 02 — Architecture, repo layout, contracts (replan v2)

## 1. System architecture
```mermaid
flowchart LR
    subgraph Offline[Offline: data + training]
      D1[LeopardID2022 LILA] --> U[unify -> data/interim/leopards.parquet]
      D2[LeopardID102 HF] --> U
      U --> S[leak-proof splits -> data/splits/]
      S --> TR[train M3 ArcFace ± degrade_aug]
      S --> BA[baselines M0 SIFT / M1 Mega / M2 DINOv2]
      S --> DET[YOLO11n/26n detector training]
      DET --> W[detector weights + ONNX]
      TR --> CK[M3 checkpoint]
      TR --> CAL[calibration + threshold fit on val]
    end
    subgraph Online[Online: serving]
      I[Input image] --> DT[Detector] -->|no box| NL[NO_LEOPARD]
      DT --> C[crop +10% margin + viewpoint]
      C --> EM[Embedder M3 / M1]
      EM --> GS[Gallery search: cosine per individual = max]
      GS --> R[optional M4 rerank top-K]
      R --> AB[calibrated confidence + tau]
      AB -->|score < tau| UN[UNKNOWN]
      AB -->|score >= tau| OK[OK + top-3 candidates]
      R --> MV[Match view]
      OK --> OUT[API / Gradio / CLI / Live screen review panel]
      UN --> OUT
      MV --> OUT
    end
    subgraph Live[Live CCTV screen - Sprint 6]
      SRC[webcam / video file / own RTSP] --> CAP[OpenCV capture thread, latest-frame slot]
      CAP --> LOOP[detector every N frames, throttle by time budget]
      LOOP --> BOX[server-side cv2 boxes + label + FPS + timestamp -> JPEG frames]
      BOX --> MJPEG[GET /live.mjpeg - one shared stream, refcount, 429 second viewer]
      BOX --> FRZ[POST /live/freeze - snapshot raw frame + boxes under lock]
      FRZ --> PIPE[pipeline.identify unchanged] --> PANEL[Review panel: top-3 / UNKNOWN + match view]
    end
    CAL --> AB
    CK --> EM
    W --> DT
    W --> LOOP
```

## 2. Repo layout (final)
```
spotcheck/
├── README.md  LICENSE (AGPL-3.0)  DATA_LICENSES.md  pyproject.toml  Makefile  .gitignore  .pre-commit-config.yaml
├── .github/workflows/ci.yml            # lint + CPU tests + secret scan
├── configs/
│   ├── data.yaml  degrade.yaml  eval.yaml  detector.yaml
│   ├── models/{m0_sift,m1_megadesc_frozen,m2_dinov2_frozen,m3_finetune,m4_rerank}.yaml
│   └── train/{base,no_aug,degrade_aug}.yaml
├── data/                               # git-ignored except splits/ CSVs
│   ├── raw/{LeopardID2022,LeopardID102}/  MANIFEST.sha256
│   ├── interim/leopards.parquet  crops/
│   └── splits/*.csv + *.sha256
├── checkpoints/                        # git-ignored
├── results/
│   ├── eda/  metrics/  figures/  figures/match_examples/  failures/  logs/  demo/
├── docs/
│   ├── HARDWARE.md  DATA_SETUP.md  DEVIATIONS.md  EXPERIMENT_LOG.md  RESULTS.md (generated)
│   ├── HOW_IT_WORKS.md  ETHICS_AND_LIMITS.md  MODEL_CARD.md  FAILURE_ANALYSIS.md
│   └── sprint_reports/sprint_N.md
├── scripts/                            # thin CLIs: download_data, eda, make_splits, train, calibrate, final_eval, robustness_grid, train_detector, make_report, live_spike
├── src/spotcheck/
│   ├── data/{loaders,unify,splits,dataset}.py
│   ├── degrade.py
│   ├── models/{base,sift,frozen,finetune,rerank}.py
│   ├── train/{loop,losses,sampler}.py
│   ├── eval/{metrics,openset,calibration,robustness,report}.py
│   ├── detect/{train_detector,infer,draw}.py      # draw.py: shared hitbox renderer (live + match)
│   ├── explain/match_view.py
│   ├── serve/{live.py,sources.py,security.py}     # Sprint 6 live screen (FastAPI)
│   ├── pipeline.py  api.py  cli.py  schemas.py
│   └── utils/{seed,logging,config,hashing,time}.py
├── app/
│   ├── gradio_app.py  live_app.py  templates/live.html  static/live.css  static/live.js
│   └── telegram_bot.py (deferred)
├── tests/  docker/{Dockerfile,compose.yaml}
```

## 3. Data contract
`data/interim/leopards.parquet` columns:
`row_id, image_id, path, identity, viewpoint, bbox, timestamp, source_dataset, is_unlabeled, width, height, day_night_guess, camera` (camera only D2 → nullable everywhere).
- `image_id` = stable **file key** (relative path; unique per raw image file). D1: 6,795 image_ids / 6,825 rows (30 double-annotated images); D2: one row per image (865).
- `row_id` = unique row key (dataset + raw annotation id/image).
- `bbox` = `[x, y, w, h]` in original image pixels (D1), null for D2.
- `viewpoint` = D1 `viewpoint` value (`left, right, back, front, down, null`; collapsed to flank classes `left/right/other` for modelling); null D2.
- `timestamp` = D1 all null (date_captured None); D2 parsed date where present (19 rows undated = all No_ID).
- `is_unlabeled` = true where identity == `"unknown"` (D1 `"____"` 19 rows, all on known-annotated frames; D2 `No_ID` 148). Never a ground-truth "unknown individual" for open-set evaluation; excluded from identity splits.
- All rows of one `image_id` stay in the same split; multi-identity files → train only or excluded (see Sprint 1).
- `day_night_guess`: documented brightness/saturation heuristic, analysis only.

## 3b. Evaluation protocol notes (contamination + clean benchmark)
- **MegaDescriptor (M1) was pretrained on D1 (5,373 rows, all 430 identities).** So D1 is `in-domain (pretraining-contaminated)` for M1 and M3; never call M1 zero-shot on D1.
- **D2 (LeopardID102) is the clean headline benchmark** for M1/M3/M4 (absent from MegaDescriptor pretraining); D2 is small (717 labeled frames / 101 identity folders / 72 ids ≥3) → report n + CI.
- **D1 is clean for M0 and M2**; M2 (DINOv2) is the clean D1 comparator; E2b reports leakage inflation (random vs grouped split) + contamination gap (M1−M2 on D1 vs D2).
- **Selection rules:** signal = best mean val AUROC rank across D1+D2 (tie → D2); calibration + τ fitted per dataset on its own val (never transferred); deployed default τ = D2-fitted; deployable embedder = highest D2-val (detector-crop) closed top-1 (tie → D1 val).
- **Test access:** allowlisted final scripts only, frozen configs, ledger `results/test_access_log.jsonl`; test robustness default on D2 (clean), subset frozen in `configs/eval.yaml`.
- M0 uses a pre-registered reduced protocol (medoid gallery per known identity + stratified query sample); never M1-pruned open-set AUROC.

## 4. Contracts
- **Embedder:** `embed(list[PIL.Image]) -> np.ndarray[N,D]`, L2-normalized; `models/base.py` protocol. M0 exposes `score(query_img, gallery_imgs)`.
- **Split CSV:** `split, image_id, row_id, identity, is_unknown, source_dataset, path`; partitions `train, val_known, test_known, u_val, u_test`.
- **Pipeline result (`schemas.py`, pydantic):**
  `status ∈ {OK, NO_LEOPARD, UNKNOWN, LOW_QUALITY}`, `candidates[≤3]{individual_id, score, confidence}`, `unknown_threshold`, `crop_bbox`, `viewpoint`, `match_view_png_base64`, `timings_ms{detect,embed,search,total}`, `model_version`, `disclaimer`.
- **API:** `POST /identify` (multipart, ≤10 MB, MIME+decode validated), `GET /health`, `GET /version`.
- **Live endpoints:** `GET /live` (page), `POST /live/source` (start source by opaque id), `POST /live/stop`, `GET /live.mjpeg` (annotated stream, single shared capture), `POST /live/freeze` (snapshot + identify), `POST /live/snapshot`, `POST /live/record` (on/off). All state-changing routes POST + per-session token; loopback bind only.
- **Detector:** `detect(frame) -> []|[ {bbox:[x,y,w,h], conf, label} ]`; draw renderer `draw_hitboxes(frame, dets, state)` used by live and saved snippets.

## 5. Configs (starting values, tune on validation only)
- `configs/data.yaml`: roots, `min_images_per_individual: 3`, `unknown_fraction_val: 0.15`, `unknown_fraction_test: 0.15`, `burst_minutes: 10` (fallback `date` grouping when time absent), `near_duplicate_hamming_threshold` (pHash, tune on val EDA), `seeds: [42,43,44]`.
- `configs/degrade.yaml`: 9 transforms × severity 1–5 from master §7.3; frozen after Gate G2.
- `configs/train/base.yaml`: backbone `hf-hub:BVRA/MegaDescriptor-T-224`, 224, P=8,K=4, grad_accum 2 (auto-halve batch on OOM), AdamW backbone lr 1e-5 / head 1e-3, cosine + 2 warmup epochs, ArcFace margin 0.3 / scale 30, AMP, `num_workers: 4`, early stop patience 6, `augmentation: degrade_aug|no_aug`, `flip: false`.
- `configs/eval.yaml`: confidence signals `[top1, margin, softmax_T]`, threshold rule `{type: target_precision, value: 0.90, on: val}`, calibration `[temperature, isotonic]`, `ece_bins: 15`, `bootstrap {n: 1000, ci: 0.95}`, robustness transforms/severities.

## 6. Serving / live architecture decisions
- Live screen = plain HTML/CSS/vanilla JS served by FastAPI (not Gradio) — one `<img src="/live.mjpeg">`, server-side boxes so screenshots/recordings match the screen.
- One server-owned capture per source; reference counted; second viewer gets 429; latest-frame-only bounded slot; detector in worker thread; per-frame time budget (throttle) instead of fixed frame skip only.
- Freeze is atomic under lock: snapshot latest raw frame + detections → `pipeline.identify()` in request; MJPEG stream pauses on browser side meanwhile (server keeps latest frame).
- Source input is an opaque server-side ID (`webcam`, `file:<uuid>`, `stream:<saved-name>`); RTSP/HTTP URL + credentials are sent once to `POST /live/source` in the body, never in query strings/URLs/logs; allowlist schemes `rtsp, rtsps, http, https` only; never pass raw text to OpenCV without validation; timeout + watchdog release.
- Bind `127.0.0.1`; reject non-loopback `Host`; per-session CSRF token for POSTs; CSP `default-src 'self'; img-src 'self' blob:`; `X-Frame-Options: DENY`; `nosniff`; `Cache-Control: no-store`; no wildcard CORS; debug off; generic error JSON (no tracebacks/paths/URLs).
- Snapshot/record: server-generated filenames under `outputs/`, off by default, record indicator on-frame, disk precheck, cleanup of temp uploads in `finally`.
- Docker: CPU API image, non-root user, read-only mounts, no webcam/RTSP exposed by default; live screen runs native (needs host camera).

## 7. Verified API notes (carry into code)
- `wildlife-datasets` 1.0.9: `datasets.LeopardID2022` / `LeopardID102`, `splits.TimeProportionSplit`, `splits.OpenSetSplit`, `analyze_split`; unknown label `"unknown"`.
- MegaDescriptor: `timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", pretrained=True)`; normalize mean/std 0.5. `num_classes=0` for embeddings where supported `[VERIFY]`.
- DINOv2: `timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True)`; native 518×518 `[VERIFY]` best input on 4 GB.
- YOLO: `ultralytics` 8.4.x; `YOLO("yolo11n.pt")` or `YOLO("yolo26n.pt")`; open-vocab `YOLOE` / `YOLOWorld` (`set_classes(["leopard"])`) for early spike only.
- Local matcher: `kornia.feature.LightGlue` / `LoFTR` (verify weights download + license at Sprint 5; fallback git install cvg/LightGlue Apache-2.0).
