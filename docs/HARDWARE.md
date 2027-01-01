# Hardware & environment (verified 2027-01-01)

## Machine
| Item | Verified value |
|---|---|
| Laptop | ASUS TUF Gaming F15 (FX507ZC4) |
| OS | Nobara Linux 44 (Wayland, KDE Plasma) |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU — **4,096 MiB total, 3,770 MiB usable** reported by PyTorch |
| Driver / CUDA | Driver 595.104.02, max CUDA 13.2; PyTorch build **2.16.0+cu132**, `torch.cuda.is_available() == True` |
| CPU | 12th Gen Intel Core i7-12700H (20 threads) |
| RAM | 15 GiB total (≈ 10–11 GiB in use by desktop at start; swap active) |
| Disk | ~434 GB free on `/home` (after D1 8.1 GB + D2 0.8 GB + caches) |
| Python | system Python 3.14.8 (NOT used) · project venv: uv-managed **CPython 3.12.16** in `.venv` |
| Tools | `uv 0.13.6`, git 2.56, Docker 29.8.2 (daemon up), ffmpeg present, webcam devices `/dev/video0`, `/dev/video1` detected |
| Accounts | Hugging Face token cache present; no Kaggle credentials (CzechLynx E12 deferred) |

## Installed library versions (highlights; full lock in `requirements.lock`)
torch 2.16.0+cu132 · torchvision · timm 1.0.32 · ultralytics 8.4.271 · wildlife-datasets 1.0.9 · opencv 5.1.0 ·
numpy 2.x · pandas 2.x · pyarrow · scikit-learn · pillow · matplotlib · pyyaml · tqdm · fastapi 0.170.9 ·
uvicorn 0.58.0 · pydantic · gradio 6.34.0 · kornia 0.10.0 · imagehash · onnxruntime 1.32.0 · httpx · pytest · ruff · black.

## 4 GB VRAM operating rules (as executed)
- Image size 224; Swin-T backbone; AMP (`torch.autocast` + `GradScaler`); `num_workers` 3–4; crop caches (256 / 512 px)
  avoid decoding 2,400 px JPEGs in DataLoader workers.
- Single GPU job at a time; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; `MPLBACKEND=Agg`; headless.
- M3 training starts P=8, K=3, grad_accum=2, with OOM auto-halving (K then P) logged to `results/logs/oom_events.log`.
- Live screen: capture thread (latest-frame only, `CAP_PROP_BUFFERSIZE=1`) + separate inference thread under a time budget (`~0.2 s`);
  MJPEG serves the latest annotated JPEG; freeze snapshots the full-res frame in memory.
