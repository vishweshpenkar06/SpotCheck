# Launch pack (owner executes; agent prepared)

## 60–90 second demo video — shot list
1. **(0–10 s) The problem** — title card: *"In Mumbai, leopards live next to the city. After an attack, someone has to work out which leopard it was."*
2. **(10–30 s) Live CCTV screen** — `make live` → open a file source (`results/demo/synthetic_clip.mp4`, labelled synthetic) → show the live feed with cyan hitbox, confidence label, timestamp + FPS → press **Freeze & Identify (F)** → top-3 candidates with calibrated confidence + match view (caption *"Supports expert review. Not proof of identity."*).
3. **(30–45 s) UNKNOWN** — freeze on a frame where confidence is below τ → amber **UNKNOWN — no confident match** banner; nearest matches demoted as non-identification.
4. **(45–60 s) Robustness** — show `results/figures/robustness_*` / degradation grid: accuracy drops as night-IR/blur/compression severity increases; why abstention + honest limits matter.
5. **(60–75 s) Limits** — "Public datasets from Botswana & Zimbabwe, not Mumbai animals. D1 is contaminated for MegaDescriptor (pretrained on it); D2 is the clean, small benchmark. Research prototype; assists expert review; not for enforcement."
6. **(75–90 s) Repo** — github.com/vishweshpenkar06/SpotCheck + what you'd do next with real (permitted) data.

## What to record
- Screen capture of the live page + Gradio upload demo (`make demo`) and CLI (`python -m spotcheck.cli identify ...`).
- No real leopard CCTV clips exist in this project; label the synthetic clip as synthetic.
- Show disclaimer text visibly in frame.

## Blog / LinkedIn outline
1. Hook: Shazam for leopards — why wrong spot matching matters.
2. What I built (detector → embedding → open-set → calibrated abstention → match view → live screen).
3. The science: leak-proof splits, contamination finding, temperature calibration, selective prediction, robustness grid.
4. Honest numbers (link `docs/RESULTS.md`; quote only measured results, with the contamination label).
5. Limits & ethics (public datasets ≠ Mumbai; prototype; assists experts).
6. Repo + demo video link + ask for feedback (not data) from researchers.

## Outreach template (feedback only; no implied endorsement)
> Subject: Student project — open-source leopard re-identification prototype, would value feedback
>
> Hi [name], I'm a third-year AI/ML student in Navi Mumbai. I built an open-source prototype that proposes top-3 leopard identities from an image (or says "unknown"), shows matched spot regions, and has a live-camera screen with a detection hitbox. It is evaluated on public camera-trap datasets (Botswana / Zimbabwe) and simulates CCTV degradations — it is a research prototype, not a deployed tool, and it has not seen Mumbai animals. If you have ten minutes, I would be grateful for feedback on what would make it more useful or more honest. Repo: [link]. No data request — just feedback.
>
> Thanks, Vishwesh

## Resume / LinkedIn bullets (only measured numbers from `docs/RESULTS.md`)
- Built an end-to-end open-set leopard re-identification prototype (YOLO detector, MegaDescriptor fine-tuned with ArcFace, calibrated abstention, SIFT local re-ranking, match-view explainability, FastAPI + Gradio + live MJPEG screen) in Python/PyTorch on a 4 GB laptop GPU.
- Designed leak-proof identity/hash-cluster splits and an E2b audit showing random splits inflate top-1 by +13 to +24 points; uncovered that MegaDescriptor was pretrained on LeopardID2022 and re-framed evaluation around the clean LeopardID102 benchmark.
- Evaluated 5 methods across 9 CCTV-like degradations × 5 severities and reported calibrated confidence, selective prediction and failure analysis (see repo results).

## Mock interview — 10 questions (answers in `docs/HOW_IT_WORKS.md`)
1. Why identity- and near-duplicate-aware splits? What would random splits do?
2. Closed-set vs open-set, and why it matters here?
3. ArcFace vs plain softmax vs triplet loss?
4. How did you choose the abstention threshold, and on what data?
5. What does ECE measure and what are its weaknesses?
6. What does a risk-coverage curve tell a wildlife officer?
7. Which degradation hurt most and why?
8. Where does the system fail, and how would Mumbai data help?
9. Ethical risks and limits?
10. What would you do next with six months?
