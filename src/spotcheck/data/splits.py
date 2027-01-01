"""Leak-proof split protocol (D1 pHash-cluster groups; D2 library time-aware split).

Partitions: train, val_known, test_known, u_val, u_test, unlabeled_excluded, excluded_lt3,
excluded_multid. Unit of atomicity is the raw image file (image_id); all rows of one file are
always in the same partition.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
PARTITIONS = ["train", "val_known", "test_known", "u_val", "u_test"]
EXCLUDED = ["unlabeled_excluded", "excluded_lt3", "excluded_multid"]


@dataclass
class SplitConfig:
    min_images: int = 3
    frac_val: float = 0.15
    frac_test: float = 0.15
    seeds: list[int] = field(default_factory=lambda: [42, 43, 44])
    phash_hash_size: int = 16
    phash_threshold: int = 10
    crops_dir: str = "data/interim/crops512"


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _phash_one(args: tuple[str, str, int]) -> tuple[str, bytes | None]:
    """Compute pHash bits for one image (prefers 512 crop cache)."""
    row_id, crop_path, hash_size = args
    try:
        import imagehash
        from PIL import Image

        with Image.open(crop_path) as im:
            h = imagehash.phash(im.convert("RGB"), hash_size=int(hash_size))
        return row_id, np.packbits(h.hash.flatten()).tobytes()
    except Exception:
        return row_id, None


def compute_phashes(df: pd.DataFrame, cfg: SplitConfig, root: Path = REPO_ROOT) -> dict[str, bytes | None]:
    cache_dir = root / cfg.crops_dir
    tasks = []
    for _, r in df.iterrows():
        p = cache_dir / r["source_dataset"] / f"{r['row_id']}.jpg"
        if not p.exists():
            p = root / r["path"]
        tasks.append((r["row_id"], str(p), int(cfg.phash_hash_size)))
    out: dict[str, bytes | None] = {}
    with ThreadPoolExecutor(8) as ex:
        for rid, bits in ex.map(_phash_one, tasks):
            out[rid] = bits
    return out


def _hamming(a: bytes, b: bytes) -> int:
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


def _assign_known_clusters(clusters: list[list[int]], forced_train: set[int], rng: np.random.Generator) -> dict[int, str]:
    """clusters: list of row-index lists (for one known identity). Returns idx -> train/val_known/test_known.

    Ensures >=1 train cluster. Prefers val+test when possible.
    """
    n = len(clusters)
    train_clusters: set[int] = set(forced_train)
    others = [i for i in range(n) if i not in forced_train]
    others_sorted = sorted(others, key=lambda i: (-len(clusters[i]), i))
    out: dict[int, str] = {i: "train" for i in train_clusters}

    if len(train_clusters) == 0:
        if not others_sorted:
            return out
        if len(others_sorted) == 1:
            out[others_sorted[0]] = "train"
            return out
        if len(others_sorted) == 2:
            out[others_sorted[0]] = "train"
            out[others_sorted[1]] = "test_known"
            return out
        out[others_sorted[0]] = "train"
        val_i, test_i = others_sorted[1], others_sorted[2]
        out[val_i] = "val_known"
        out[test_i] = "test_known"
        for i in others_sorted[3:]:
            out[i] = "train"
        return out

    # train already exists via forced clusters
    if len(others_sorted) == 1:
        out[others_sorted[0]] = "val_known"
    elif len(others_sorted) >= 2:
        out[others_sorted[0]] = "val_known"
        out[others_sorted[1]] = "test_known"
        for i in others_sorted[2:]:
            out[i] = "train"
    return out


def make_d1_splits(df: pd.DataFrame, seed: int, cfg: SplitConfig, phashes: dict[str, bytes | None] | None = None) -> pd.DataFrame:
    """Return a copy of D1 rows with a `split` column for one seed."""
    d = df[df["source_dataset"] == "D1"].copy().reset_index(drop=True)
    d["split"] = None
    d.loc[d["is_unlabeled"], "split"] = "unlabeled_excluded"
    known = d[~d["is_unlabeled"]]
    counts = known.groupby("identity").size()
    eligible_ids = sorted(counts[counts >= cfg.min_images].index.tolist())
    small_ids = sorted(counts[counts < cfg.min_images].index.tolist())
    d.loc[d["identity"].isin(small_ids) & (~d["is_unlabeled"]), "split"] = "excluded_lt3"

    rng = np.random.default_rng(seed)
    ids = np.array(eligible_ids, dtype=object)
    perm = rng.permutation(len(ids))
    ids = ids[perm]
    n_val = int(round(cfg.frac_val * len(ids)))
    n_test = int(round(cfg.frac_test * len(ids)))
    u_val = set(ids[:n_val].tolist())
    u_test = set(ids[n_val : n_val + n_test].tolist())
    known_ids = set(ids[n_val + n_test :].tolist())

    elig = d[d["identity"].isin(eligible_ids)]
    d.loc[elig.index[elig["identity"].isin(u_val)], "split"] = "u_val"
    d.loc[elig.index[elig["identity"].isin(u_test)], "split"] = "u_test"

    # multi-identity images among eligible rows
    force_train_imgs: set[str] = set()
    excl_multi_imgs: set[str] = set()
    for img_id, grp in elig.groupby("image_id"):
        idents = set(grp["identity"])
        if len(idents) <= 1:
            continue
        if idents <= known_ids:
            force_train_imgs.add(img_id)
        elif idents <= u_val or idents <= u_test:
            pass  # same unknown partition: safe
        else:
            excl_multi_imgs.add(img_id)
    if excl_multi_imgs:
        d.loc[d["image_id"].isin(excl_multi_imgs), "split"] = "excluded_multid"

    if phashes is None:
        phashes = compute_phashes(d[d["identity"].isin(known_ids)], cfg)

    # per known identity clustering
    known_rows = d[d["identity"].isin(known_ids) & ~d["split"].isin(EXCLUDED)]
    for ident, grp in known_rows.groupby("identity"):
        idxs = list(grp.index)
        uf = UnionFind(len(idxs))
        bits = [phashes.get(d.at[ix, "row_id"]) for ix in idxs]
        for a in range(len(idxs)):
            if bits[a] is None:
                continue
            for b in range(a + 1, len(idxs)):
                if bits[b] is None:
                    continue
                if _hamming(bits[a], bits[b]) <= cfg.phash_threshold:
                    uf.union(a, b)
        # same-image rows always together
        img_to_first: dict[str, int] = {}
        for a, ix in enumerate(idxs):
            im = d.at[ix, "image_id"]
            if im in img_to_first:
                uf.union(img_to_first[im], a)
            else:
                img_to_first[im] = a
        comp: dict[int, list[int]] = defaultdict(list)
        for a, ix in enumerate(idxs):
            comp[uf.find(a)].append(ix)
        clusters = [comp[k] for k in sorted(comp)]
        forced = {ci for ci, cl in enumerate(clusters) if any(d.at[ix, "image_id"] in force_train_imgs for ix in cl)}
        assign = _assign_known_clusters(clusters, forced, rng)
        for ci, cl in enumerate(clusters):
            for ix in cl:
                d.at[ix, "split"] = assign[ci]
    # safety: any eligible known row still None -> train
    mask_known_none = d["identity"].isin(known_ids) & d["split"].isna()
    d.loc[mask_known_none, "split"] = "train"
    return d


def make_d2_splits(df: pd.DataFrame, seed: int, cfg: SplitConfig) -> pd.DataFrame:
    d = df[df["source_dataset"] == "D2"].copy().reset_index(drop=True)
    d["split"] = None
    d.loc[d["is_unlabeled"], "split"] = "unlabeled_excluded"
    known = d[~d["is_unlabeled"]]
    counts = known.groupby("identity").size()
    eligible_ids = sorted(counts[counts >= cfg.min_images].index.tolist())
    small_ids = sorted(counts[counts < cfg.min_images].index.tolist())
    d.loc[d["identity"].isin(small_ids) & (~d["is_unlabeled"]), "split"] = "excluded_lt3"
    rng = np.random.default_rng(seed)
    ids = np.array(eligible_ids, dtype=object)
    ids = ids[rng.permutation(len(ids))]
    n_val = int(round(cfg.frac_val * len(ids)))
    n_test = int(round(cfg.frac_test * len(ids)))
    u_val = set(ids[:n_val].tolist())
    u_test = set(ids[n_val : n_val + n_test].tolist())
    known_ids = set(ids[n_val + n_test :].tolist())

    elig = d[d["identity"].isin(eligible_ids)]
    d.loc[elig.index[elig["identity"].isin(u_val)], "split"] = "u_val"
    d.loc[elig.index[elig["identity"].isin(u_test)], "split"] = "u_test"

    for ident in sorted(known_ids):
        rows = d[d["identity"] == ident]
        tr = rows[rows["time_split"] == "test"]
        d.loc[tr.index, "split"] = "test_known"
        rest = rows[rows["time_split"] != "test"]
        # carve latest date group from train portion as val_known when >=2 dates exist
        dates = rest["timestamp"].dropna().map(lambda s: str(s)[:10])
        uniq = sorted(dates.unique())
        if len(uniq) >= 2:
            latest = uniq[-1]
            val_idx = rest.index[dates.reindex(rest.index).fillna("").to_numpy() == latest]
            d.loc[val_idx, "split"] = "val_known"
            d.loc[rest.index.difference(val_idx), "split"] = "train"
        else:
            d.loc[rest.index, "split"] = "train"
    d.loc[d["identity"].isin(known_ids) & d["split"].isna(), "split"] = "train"
    return d


def split_hash(split_df: pd.DataFrame) -> str:
    """Deterministic hash of row_id->split assignments."""
    pairs = sorted(zip(split_df["row_id"].tolist(), split_df["split"].astype(str).tolist()))
    h = hashlib.sha256()
    for a, b in pairs:
        h.update(f"{a}\t{b}\n".encode())
    return "sha256:" + h.hexdigest()


def save_split_csv(split_df: pd.DataFrame, dataset: str, seed: int, out_dir: Path) -> tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"{dataset}_seed{seed}.csv"
    cols = ["row_id", "image_id", "identity", "source_dataset", "split"]
    split_df[cols].sort_values("row_id").to_csv(csv, index=False)
    h = hashlib.sha256(csv.read_bytes()).hexdigest()
    (out_dir / f"{dataset}_seed{seed}.csv.sha256").write_text(f"{h}  {csv.name}\n")
    return csv, h


def load_split(dataset: str, seed: int = 42, splits_dir: str | Path | None = None) -> pd.DataFrame:
    base = Path(splits_dir) if splits_dir else REPO_ROOT / "data/splits"
    return pd.read_csv(base / f"{dataset}_seed{seed}.csv")


def summary_stats(split_df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"by_split": {}, "n_rows": int(len(split_df))}
    for sp in PARTITIONS + EXCLUDED:
        s = split_df[split_df["split"] == sp]
        out["by_split"][sp] = {
            "rows": int(len(s)),
            "images": int(s["image_id"].nunique()),
            "identities": int(s.loc[s["split"].isin(PARTITIONS), "identity"].nunique()) if sp in PARTITIONS else int(s["identity"].nunique()),
        }
    return out


def library_openset_reference(df: pd.DataFrame, dataset: str) -> dict[str, Any]:
    """Sanity cross-check with wildlife-datasets OpenSetSplit (different protocol; reference only)."""
    try:
        from wildlife_datasets import splits as wd_splits

        d = df[(df["source_dataset"] == dataset) & (~df["is_unlabeled"])].copy()
        counts = d.groupby("identity").size()
        d = d[d["identity"].isin(counts[counts >= 3].index)].reset_index(drop=True)
        sp = wd_splits.OpenSetSplit(0.8, n_class_test=5, seed=42)
        idx_train, idx_test = sp.split(d)[0]
        return {
            "protocol": "library OpenSetSplit(0.8, n_class_test=5) — reference sanity check only, not our split",
            "train_rows": int(len(idx_train)),
            "test_rows": int(len(idx_test)),
            "train_ids": int(d.loc[idx_train, "identity"].nunique()),
            "test_ids": int(d.loc[idx_test, "identity"].nunique()),
            "test_only_ids": int(len(set(d.loc[idx_test, "identity"]) - set(d.loc[idx_train, "identity"]))),
        }
    except Exception as e:
        return {"error": str(e)}
