#!/usr/bin/env python3
"""Sprint 0 EDA: data profile, figures, sample grids and E0 report (numbers from files)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data.unify import build_unified  # noqa: E402
from spotcheck.utils.logging import now_iso  # noqa: E402

EDA_DIR = ROOT / "results/eda"
FIG_DIR = ROOT / "results/figures"
EDA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def profile_dataset(df: pd.DataFrame, ds: str) -> dict:
    d = df[df["source_dataset"] == ds]
    known = d[~d["is_unlabeled"]]
    cnt = known.groupby("identity").size()
    multi = d.groupby("image_id").size()
    out = {
        "dataset": ds,
        "images_unique": int(d["image_id"].nunique()),
        "rows": int(len(d)),
        "known_identities": int(cnt.shape[0]),
        "labeled_rows": int(len(known)),
        "unknown_rows": int(d["is_unlabeled"].sum()),
        "multi_row_images": int((multi > 1).sum()),
        "max_rows_per_image": int(multi.max()),
        "ids_ge3": int((cnt >= 3).sum()),
        "ids_lt3": int((cnt < 3).sum()),
        "ids_eq3": int((cnt == 3).sum()),
        "ids_ge4": int((cnt >= 4).sum()),
        "images_per_id_min": int(cnt.min()),
        "images_per_id_median": float(cnt.median()),
        "images_per_id_max": int(cnt.max()),
        "top10_ids_share": float(cnt.sort_values(ascending=False).head(10).sum() / cnt.sum()),
        "timestamp_nonnull": int(d["timestamp"].notna().sum()),
        "width_median": int(d["width"].median()),
        "height_median": int(d["height"].median()),
        "day_night": d["day_night_guess"].value_counts().to_dict(),
    }
    if ds == "D1":
        out["viewpoint"] = {str(k): int(v) for k, v in d["viewpoint"].fillna("null").value_counts().items()}
        out["viewpoint"]["null"] = int(d["viewpoint"].isna().sum())
    if ds == "D2":
        out["time_split"] = {str(k): int(v) for k, v in d["time_split"].fillna("none").value_counts().items()}
        out["cameras"] = int(d["camera"].nunique())
    return out


def plot_hists(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ds in zip(axes, ["D1", "D2"], strict=False):
        d = df[(df["source_dataset"] == ds) & (~df["is_unlabeled"])]
        cnt = d.groupby("identity").size()
        ax.hist(cnt, bins=np.logspace(0, np.log10(max(cnt.max(), 2)), 30))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{ds}: images per individual (n={len(cnt)} ids)")
        ax.set_xlabel("images per identity (log)")
        ax.set_ylabel("identities (log)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "images_per_individual_hist.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for ds in ["D1", "D2"]:
        s = df[df["source_dataset"] == ds]["width"]
        ax.hist(s, bins=30, alpha=0.6, label=ds)
    ax.set_title("Image width distribution (raw)")
    ax.set_xlabel("width px")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "resolution_dist.png", dpi=120)
    plt.close(fig)


def plot_categoricals(df: pd.DataFrame) -> None:
    d1 = df[df["source_dataset"] == "D1"]
    vp = d1["viewpoint"].fillna("null").value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    vp.plot.bar(ax=ax, color="#3b82f6")
    ax.set_title("D1 viewpoint distribution")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "viewpoint_dist.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    dn = pd.crosstab(df["source_dataset"], df["day_night_guess"])
    dn.plot.bar(ax=ax, stacked=True)
    ax.set_title("Day/night heuristic by dataset")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "day_night_dist.png", dpi=120)
    plt.close(fig)

    d2 = df[df["source_dataset"] == "D2"]
    ts = d2["time_split"].fillna("none").value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    ts.plot.bar(ax=ax, color="#10b981")
    ax.set_title("D2 library time-aware split (incl. unknown rows)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "d2_time_split_dist.png", dpi=120)
    plt.close(fig)

    cam = d2["camera"].dropna().value_counts().head(15)
    fig, ax = plt.subplots(figsize=(8, 4))
    cam.plot.bar(ax=ax, color="#f59e0b")
    ax.set_title("D2 top-15 cameras by images")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "d2_cameras.png", dpi=120)
    plt.close(fig)


def sample_grid(
    df: pd.DataFrame, ds: str, out_path: Path, seed: int = 42, n: int = 25, size: int = 224
) -> None:
    rng = np.random.default_rng(seed)
    pool = df[df["source_dataset"] == ds]
    if len(pool) > n:
        idx = rng.choice(pool.index.to_numpy(), size=n, replace=False)
        pool = pool.loc[idx]
    cols = 5
    rows = int(np.ceil(len(pool) / cols))
    canvas = Image.new("RGB", (cols * size, rows * size), "black")
    draw = ImageDraw.Draw(canvas)
    for k, (_, r) in enumerate(pool.iterrows()):
        try:
            im = Image.open(ROOT / r["path"]).convert("RGB")
        except Exception:
            continue
        bbox = r["bbox"]
        if ds == "D1" and bbox is not None and not (isinstance(bbox, float) and np.isnan(bbox)):
            b = [float(x) for x in bbox]
            x0, y0, w, h = b
            # pad 25% around the box for context
            px, py = 0.25 * w, 0.25 * h
            box = (max(0, x0 - px), max(0, y0 - py), min(im.width, x0 + w + px), min(im.height, y0 + h + py))
            crop = im.crop(tuple(int(v) for v in box))
        else:
            crop = im
        crop = crop.resize((size, size))
        cx, cy = (k % cols) * size, (k // cols) * size
        canvas.paste(crop, (cx, cy))
        label = f"{str(r['identity'])[:12]}"
        if ds == "D1" and r["viewpoint"] is not None:
            label += f" | {str(r['viewpoint'])[:4]}"
        draw.rectangle([cx, cy, cx + size, cy + 18], fill=(0, 0, 0))
        draw.text((cx + 3, cy + 3), label, fill=(255, 255, 255))
    canvas.save(out_path)


def main() -> None:
    df = build_unified(force=False)
    d1_profile = profile_dataset(df, "D1")
    d2_profile = profile_dataset(df, "D2")

    # extra D1 multi-annotation detail
    d1 = df[df["source_dataset"] == "D1"]
    multi = d1.groupby("image_id")["identity"].apply(list)
    multi = multi[multi.apply(len) > 1]
    kk = [v for v in multi if all(x != "unknown" for x in v)]
    ku = [v for v in multi if any(x == "unknown" for x in v)]
    d1_profile["multi_row_detail"] = {
        "images_with_2_rows": int(len(multi)),
        "known_known": int(len(kk)),
        "known_unknown": int(len(ku)),
        "known_known_distinct_pairs": int(sum(1 for v in kk if len(set(v)) == 2)),
    }

    raw_json_path = ROOT / "data/raw/LeopardID2022/leopard.coco/annotations/instances_train2022.json"
    lic = None
    if raw_json_path.exists():
        coco = json.loads(raw_json_path.read_text())
        lic = coco.get("licenses")

    contamination = {
        "verified_at": "2026-12-16",
        "source": "https://raw.githubusercontent.com/WildlifeDatasets/wildlife-tools/main/baselines/data/metadata/combined/combined_all.csv",
        "notebook": "https://github.com/WildlifeDatasets/wildlife-tools/blob/main/baselines/training/MegaDescriptor-T-224.ipynb",
        "leopardid2022_rows_in_combined": 5373,
        "leopardid2022_unique_identities": 430,
        "leopardid102_rows_in_combined": 0,
        "implication": "MegaDescriptor-T-224 pretraining saw all 430 LeopardID2022 identities -> D1 is in-domain (pretraining-contaminated) for M1 and M3; D2 is the clean headline benchmark; M0/M2 are clean on D1.",
        "d1_json_licenses_field": lic,
    }
    (EDA_DIR / "contamination_audit.json").write_text(json.dumps(contamination, indent=2))

    counts = {
        "generated_at": now_iso(),
        "datasets": {"D1": d1_profile, "D2": d2_profile},
        "totals": {
            "rows": int(len(df)),
            "unreadable_dropped": len(json.loads((EDA_DIR / "corrupt_files.json").read_text())),
        },
    }
    (EDA_DIR / "data_counts.json").write_text(json.dumps(counts, indent=2, default=str))
    (EDA_DIR / "data_profile.json").write_text(json.dumps(counts, indent=2, default=str))

    plot_hists(df)
    plot_categoricals(df)
    sample_grid(df, "D1", FIG_DIR / "sample_grid_d1.png")
    sample_grid(df, "D2", FIG_DIR / "sample_grid_d2.png")

    report = f"""# E0 report — data profile (generated by scripts/eda.py)

Generated: {counts['generated_at']}. All numbers copied from `results/eda/data_counts.json`.

## D1 — LeopardID2022 (LILA COCO JSON)
- unique images: **{d1_profile['images_unique']}**, rows/annotations: **{d1_profile['rows']}**, known identities: **{d1_profile['known_identities']}**
- unknown/unlabeled rows (`"____"` → `"unknown"`): **{d1_profile['unknown_rows']}** (all on frames that also carry a known animal — not usable as open-set unknown GT)
- multi-row images: **{d1_profile['multi_row_images']}** ({d1_profile['multi_row_detail']['known_known']} known–known, {d1_profile['multi_row_detail']['known_unknown']} known–unknown)
- timestamps non-null: **{d1_profile['timestamp_nonnull']}** (no date_captured at all) → no 10-min bursts; pHash clustering used for splits
- identities with ≥3 images: **{d1_profile['ids_ge3']}** (exactly 3: {d1_profile['ids_eq3']}), <3: {d1_profile['ids_lt3']}; top-10 ids share: {d1_profile['top10_ids_share']:.1%}
- viewpoints: {d1_profile.get('viewpoint')}
- day/night heuristic: {d1_profile['day_night']} (heuristic: mean luminance < 60 or mean saturation < 25 on 64×64 thumbnail → night_or_ir; analysis only)
- licence field in COCO JSON: {lic}

## D2 — LeopardID102 (HF zip)
- unique images: **{d2_profile['images_unique']}**, rows: **{d2_profile['rows']}**, known identities: **{d2_profile['known_identities']}** (labeled rows {d2_profile['labeled_rows']}), unknown (`No_ID`): **{d2_profile['unknown_rows']}**
- images per identity: min {d2_profile['images_per_id_min']} / median {d2_profile['images_per_id_median']} / max {d2_profile['images_per_id_max']}; ≥3: **{d2_profile['ids_ge3']}**, ≥4: {d2_profile['ids_ge4']}, <3: {d2_profile['ids_lt3']}
- time_split counts (raw, incl. unknown rows as none): {d2_profile['time_split']}
- cameras: {d2_profile['cameras']}; day/night heuristic: {d2_profile['day_night']}
- viewpoint/bbox: none (full camera-trap frames)

## Contamination audit (⚠)
- MegaDescriptor-T-224 training metadata `combined_all.csv` contains **5,373 LeopardID2022 rows covering all 430 identities**; LeopardID102 rows = 0 (verified 2026-12-16, see `contamination_audit.json`).
- → D1 numbers for M1/M3 are `in-domain (pretraining-contaminated)`; D2 is the clean headline benchmark; M2 (DINOv2) is the clean D1 comparator.

## Unreadable / dropped
- unreadable images dropped: **{counts['totals']['unreadable_dropped']}** (list in `results/eda/corrupt_files.json`).
"""
    (EDA_DIR / "e0_report.md").write_text(report)
    print(json.dumps(counts["datasets"], indent=2, default=str))


if __name__ == "__main__":
    main()
