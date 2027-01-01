#!/usr/bin/env python3
"""E2b — random-vs-grouped leakage inflation + M1−M2 contamination gap (validation only)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import splits as S  # noqa: E402
from spotcheck.eval import harness as H  # noqa: E402
from spotcheck.eval import metrics as M  # noqa: E402
from spotcheck.models.base import load_embeddings  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402

EMB = ROOT / "data/interim/embeddings"
CROP = {"M1": 256, "M2": 512}
MET = ROOT / "results/metrics"


def closed_top1(
    model: str, dataset: str, gallery_ids: list[str], query_ids: list[str], meta: pd.DataFrame
) -> float | None:
    row_ids, embs = load_embeddings(EMB / f"{model}_{dataset}_crops{CROP[model]}.parquet")
    idx = {r: i for i, r in enumerate(row_ids)}
    g = meta[meta["row_id"].isin(gallery_ids)].reset_index(drop=True)
    q = meta[meta["row_id"].isin(query_ids)].reset_index(drop=True)
    if len(g) == 0 or len(q) == 0:
        return None
    ge = embs[[idx[r] for r in g["row_id"]]]
    qe = embs[[idx[r] for r in q["row_id"]]]
    preds = H.score_queries(
        qe,
        q[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]],
        ge,
        g[["row_id", "image_id", "identity"]],
    )
    return M.closed_set_metrics(preds)["top1"]


def main() -> None:
    df = pd.read_parquet(ROOT / "data/interim/leopards.parquet")
    d1 = df[(df["source_dataset"] == "D1") & (~df["is_unlabeled"])].reset_index(drop=True)
    counts = d1.groupby("identity").size()
    elig = sorted(counts[counts >= 3].index.tolist())
    d1 = d1[d1["identity"].isin(elig)].reset_index(drop=True)
    cfg = S.SplitConfig(seeds=[42])
    ph = S.compute_phashes(d1, cfg)
    rng = np.random.default_rng(42)

    # random split per identity: 80/20 rows
    rand_train, rand_test = [], []
    for _ident, grp in d1.groupby("identity"):
        idx = grp["row_id"].tolist()
        rng.shuffle(idx)
        n_test = max(1, int(round(0.2 * len(idx))))
        n_test = min(n_test, len(idx) - 1)
        rand_test += idx[:n_test]
        rand_train += idx[n_test:]

    # grouped split per identity using pHash clusters
    grp_train, grp_test = [], []
    ids_single_cluster = 0
    for _ident, grp in d1.groupby("identity"):
        rows = grp.reset_index(drop=True)
        idxs = rows["row_id"].tolist()
        bits = [ph.get(r) for r in idxs]
        uf = S.UnionFind(len(idxs))
        for a in range(len(idxs)):
            if bits[a] is None:
                continue
            for b in range(a + 1, len(idxs)):
                if bits[b] is not None and S._hamming(bits[a], bits[b]) <= cfg.phash_threshold:
                    uf.union(a, b)
        comp = defaultdict(list)
        for a, r in enumerate(idxs):
            comp[uf.find(a)].append(r)
        clusters = sorted(comp.values(), key=len, reverse=True)
        if len(clusters) == 1:
            ids_single_cluster += 1
            continue
        n_test = max(1, int(round(0.2 * len(clusters))))
        n_test = min(n_test, len(clusters) - 1)
        test_clusters = clusters[-n_test:]
        test_set = {r for cl in test_clusters for r in cl}
        grp_test += [r for r in idxs if r in test_set]
        grp_train += [r for r in idxs if r not in test_set]

    meta = d1[["row_id", "image_id", "identity", "viewpoint"]].copy()
    meta["is_unknown"] = False
    out: dict = {
        "leakage_inflation": {},
        "audit_meta": {
            "n_ids": len(elig),
            "ids_single_cluster_excluded_from_grouped": int(ids_single_cluster),
            "random_query": len(rand_test),
            "grouped_query": len(grp_test),
            "grouped_gallery": len(grp_train),
        },
    }
    for model in ["M1", "M2"]:
        r = closed_top1(model, "D1", rand_train, rand_test, meta)
        g = closed_top1(model, "D1", grp_train, grp_test, meta)
        out["leakage_inflation"][model] = {
            "random_top1": r,
            "grouped_top1": g,
            "inflation": (r - g) if (r is not None and g is not None) else None,
        }

    # contamination gap from E2 val results (if present)
    gap = {}
    for ds in ["D1", "D2"]:
        p1 = MET / f"E2_M1_{ds}_val.json"
        p2 = MET / f"E2_M2_{ds}_val.json"
        if p1.exists() and p2.exists():
            t1 = json.loads(p1.read_text())["metrics"]["closed"]["top1"]
            t2 = json.loads(p2.read_text())["metrics"]["closed"]["top1"]
            gap[f"M1_minus_M2_{ds}_top1"] = {
                "M1": t1,
                "M2": t2,
                "diff": None if (t1 is None or t2 is None) else t1 - t2,
            }
    out["contamination_gap"] = gap

    m = build_metadata(
        "E2b",
        "ALL",
        "D1",
        "val",
        42,
        ROOT / "configs/eval.yaml",
        split_hash=S.split_hash(S.load_split("D1", 42)),
        command=" ".join(sys.argv),
        extra={"contaminated": False},
    )
    write_result(MET / "E2b_audit.json", {"meta": m, "summary": out, **out})
    lines = [
        "# E2b audit — random-vs-grouped leakage inflation & contamination gap",
        "",
        "Generated by `scripts/run_e2b_audit.py`.",
        "",
        "## Leakage inflation (D1, M1/M2 frozen embeddings)",
        "",
    ]
    for model, v in out["leakage_inflation"].items():
        lines.append(
            f"- {model}: random-split top1={v['random_top1']:.3f} vs grouped-pHash top1={v['grouped_top1']:.3f} → inflation {v['inflation']:+.3f} (random queries {out['audit_meta']['random_query']}, grouped queries {out['audit_meta']['grouped_query']}, grouped gallery {out['audit_meta']['grouped_gallery']}, single-cluster ids excluded {ids_single_cluster})"
        )
    lines += ["", "## Contamination gap (M1 − M2 top1)", ""]
    for k, v in gap.items():
        lines.append(f"- {k}: M1={v['M1']:.3f}, M2={v['M2']:.3f}, diff={v['diff']:+.3f}")
    lines += [
        "",
        "Interpretation: random row-level splits inflate accuracy because near-duplicate frames of the same animal land in gallery and query; pHash-cluster grouping removes that inflation. M1's larger lead on D1 than on D2 is consistent with MegaDescriptor having seen LeopardID2022 during pretraining (D-002).",
    ]
    (ROOT / "results/eda/e2b_audit.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
