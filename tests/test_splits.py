from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spotcheck.data import splits as S

PARQUET = Path(__file__).resolve().parents[1] / "data/interim/leopards.parquet"


def _bits(tag: int) -> bytes:
    return bytes([tag % 256] * 16)


def _synthetic_d1(n_ids: int = 40) -> tuple[pd.DataFrame, dict]:
    rows = []
    phashes = {}
    rid = 0
    for i in range(n_ids):
        ident = f"id{i:03d}"
        n = 3 if i >= 4 else 4  # first two ids have 4 rows (2 clusters)
        for j in range(n):
            rid += 1
            r = f"D1_{rid:05d}"
            img = f"D1:img_{i}_{j}.jpg"
            rows.append(
                {
                    "row_id": r,
                    "image_id": img,
                    "path": f"x/{r}.jpg",
                    "identity": ident,
                    "viewpoint": "left",
                    "bbox": [0, 0, 10, 10],
                    "timestamp": None,
                    "source_dataset": "D1",
                    "is_unlabeled": False,
                    "width": 100,
                    "height": 100,
                    "camera": None,
                }
            )
            # id000: rows 0,1 share a cluster (same phash), rows 2,3 separate
            if i == 0:
                phashes[r] = _bits(1) if j < 2 else _bits(10 + j)
            else:
                phashes[r] = _bits(50 + i * 10 + j)
    df = pd.DataFrame(rows)
    # ids with 2 rows (<3)
    for k in range(2):
        rid += 1
        r = f"D1_{rid:05d}"
        df.loc[len(df)] = {
            "row_id": r,
            "image_id": f"D1:small_{k}.jpg",
            "path": f"x/{r}.jpg",
            "identity": f"small{k}",
            "viewpoint": "left",
            "bbox": [0, 0, 10, 10],
            "timestamp": None,
            "source_dataset": "D1",
            "is_unlabeled": False,
            "width": 100,
            "height": 100,
            "camera": None,
        }
        for j in range(1, 2):
            df.loc[len(df)] = {
                **df.iloc[-1].to_dict(),
                "row_id": f"D1_{rid + j:05d}",
                "image_id": f"D1:small_{k}_{j}.jpg",
                "path": f"x/s{k}_{j}.jpg",
            }
        rid += 1
    # unlabeled row
    rid += 1
    df.loc[len(df)] = {
        "row_id": f"D1_{rid:05d}",
        "image_id": "D1:unlab.jpg",
        "path": "x/unlab.jpg",
        "identity": "unknown",
        "viewpoint": None,
        "bbox": [0, 0, 5, 5],
        "timestamp": None,
        "source_dataset": "D1",
        "is_unlabeled": True,
        "width": 100,
        "height": 100,
        "camera": None,
    }
    return df, phashes


def test_assign_known_clusters_rules():
    rng = np.random.default_rng(0)
    a = S._assign_known_clusters([[1], [2]], set(), rng)
    assert sorted(a.values()) == ["test_known", "train"]
    b = S._assign_known_clusters([[1], [2], [3]], set(), rng)
    assert sorted(b.values()) == ["test_known", "train", "val_known"]
    c = S._assign_known_clusters([[1], [2], [3], [4]], set(), rng)
    assert c[0] == "train" and sorted(c.values()) == ["test_known", "train", "train", "val_known"]
    d = S._assign_known_clusters([[1], [2], [3]], {0}, rng)
    assert d[0] == "train" and sorted(d.values()) == ["test_known", "train", "val_known"]
    e = S._assign_known_clusters([[1], [2], [3]], {0, 1}, rng)
    assert e[0] == "train" and e[1] == "train" and e[2] == "val_known"


def test_d1_split_invariants_synthetic():
    df, phashes = _synthetic_d1()
    cfg = S.SplitConfig(seeds=[42, 43])
    out = S.make_d1_splits(df, 42, cfg, phashes=phashes)
    assert out["split"].notna().all()
    # atomic image
    assert (out.groupby("image_id")["split"].nunique() == 1).all()
    assert (out.loc[out["is_unlabeled"], "split"] == "unlabeled_excluded").all()
    assert set(out.loc[out["identity"].str.startswith("small"), "split"]) == {"excluded_lt3"}
    # holdouts
    uv = set(out.loc[out["split"] == "u_val", "identity"])
    ut = set(out.loc[out["split"] == "u_test", "identity"])
    known = set(out.loc[out["identity"].str.startswith("id"), "identity"]) - uv - ut
    assert uv.isdisjoint(ut) and uv.isdisjoint(known) and ut.isdisjoint(known)
    assert len(uv) > 0 and len(ut) > 0
    # every known id has a train row
    tr_ids = set(out.loc[out["split"] == "train", "identity"])
    assert known <= tr_ids
    # phash cluster of id000 rows j=0,1 stays together
    sub = out[out["row_id"].isin([r for r, b in phashes.items() if b == _bits(1)])]
    assert sub["split"].nunique() == 1
    # determinism + seed variation
    out2 = S.make_d1_splits(df, 42, cfg, phashes=phashes)
    assert out["split"].equals(out2["split"])
    out3 = S.make_d1_splits(df, 43, cfg, phashes=phashes)
    assert set(out3.loc[out3["split"] == "u_val", "identity"]) != uv
    # seed 43: identities with 2 clusters (id000) must still have train
    for seed in [42, 43]:
        o = S.make_d1_splits(df, seed, cfg, phashes=phashes)
        known_o = set(o.loc[o["split"].isin(["train", "val_known", "test_known"]), "identity"])
        for ident in known_o:
            assert "train" in set(o.loc[o["identity"] == ident, "split"]), (seed, ident)


def test_d1_multi_identity_images():
    df, phashes = _synthetic_d1(30)
    cfg = S.SplitConfig(seeds=[42])
    out0 = S.make_d1_splits(df, 42, cfg, phashes=phashes)
    known_ids = sorted(set(out0.loc[out0["split"] == "train", "identity"]) & set(out0["identity"]))[:2]
    u_ids = set(out0.loc[out0["split"] == "u_val", "identity"])
    # (a) known-known shared image -> train for both
    a, b = known_ids[0], known_ids[1]
    f"D1_90{a[-1]}"
    img = "D1:shared_known.jpg"
    df.loc[len(df)] = {
        **df.iloc[0].to_dict(),
        "row_id": "D1_90001",
        "image_id": img,
        "identity": a,
        "path": "x/sh1.jpg",
    }
    df.loc[len(df)] = {
        **df.iloc[0].to_dict(),
        "row_id": "D1_90002",
        "image_id": img,
        "identity": b,
        "path": "x/sh1.jpg",
    }
    phashes["D1_90001"] = _bits(201)
    phashes["D1_90002"] = _bits(202)
    out = S.make_d1_splits(df, 42, cfg, phashes=phashes)
    assert set(out.loc[out["row_id"].isin(["D1_90001", "D1_90002"]), "split"]) == {"train"}
    # (b) known + U shared image -> excluded_multid
    u = sorted(u_ids)[0]
    img2 = "D1:shared_u.jpg"
    df.loc[len(df)] = {
        **df.iloc[0].to_dict(),
        "row_id": "D1_90003",
        "image_id": img2,
        "identity": known_ids[0],
        "path": "x/sh2.jpg",
    }
    df.loc[len(df)] = {
        **df.iloc[0].to_dict(),
        "row_id": "D1_90004",
        "image_id": img2,
        "identity": u,
        "path": "x/sh2.jpg",
    }
    phashes["D1_90003"] = _bits(203)
    phashes["D1_90004"] = _bits(204)
    out = S.make_d1_splits(df, 42, cfg, phashes=phashes)
    assert set(out.loc[out["row_id"].isin(["D1_90003", "D1_90004"]), "split"]) == {"excluded_multid"}


def test_d2_split_synthetic():
    rows = []
    r = 0
    for i in range(20):
        ident = f"Lp{i:04d}"
        for j in range(3):
            r += 1
            rows.append(
                {
                    "row_id": f"D2_{r:05d}",
                    "image_id": f"D2:{ident}/{j}.JPG",
                    "path": f"x/{ident}_{j}.JPG",
                    "identity": ident,
                    "viewpoint": None,
                    "bbox": None,
                    "timestamp": f"2021-05-{10 + j:02d} 10:00:00",
                    "source_dataset": "D2",
                    "is_unlabeled": False,
                    "width": 100,
                    "height": 100,
                    "camera": "CAM1",
                    "time_split": "test" if j == 2 else "train",
                }
            )
    rows.append(
        {
            "row_id": "D2_99001",
            "image_id": "D2:No_ID/x.JPG",
            "path": "x/no.jpg",
            "identity": "unknown",
            "viewpoint": None,
            "bbox": None,
            "timestamp": "2021-05-10 10:00:00",
            "source_dataset": "D2",
            "is_unlabeled": True,
            "width": 100,
            "height": 100,
            "camera": "CAM1",
            "time_split": None,
        }
    )
    df = pd.DataFrame(rows)
    cfg = S.SplitConfig(seeds=[42])
    out = S.make_d2_splits(df, 42, cfg)
    assert out["split"].notna().all()
    assert (out.loc[out["is_unlabeled"], "split"] == "unlabeled_excluded").all()
    assert (out.groupby("image_id")["split"].nunique() == 1).all()
    # known ids keep library test rows as test_known where present, and train where time_split=train
    for ident in sorted(set(out["identity"]) - {"unknown"}):
        sub = out[out["identity"] == ident]
        if "test_known" in set(sub["split"]):
            assert set(out.loc[out["row_id"] == sub["row_id"].iloc[0], "split"]).issubset(S.PARTITIONS)
        # must have at least one train row if known
        if (sub["split"].isin(["train", "val_known", "test_known"])).all():
            assert "train" in set(sub["split"]), ident
    # determinism
    out2 = S.make_d2_splits(df, 42, cfg)
    assert out["split"].equals(out2["split"])


@pytest.mark.realdata
@pytest.mark.skipif(not PARQUET.exists(), reason="real datasets not downloaded")
def test_real_splits_invariants():
    df = pd.read_parquet(PARQUET)
    cfg = S.SplitConfig(seeds=[42, 43, 44])
    for seed in [42, 43, 44]:
        d1 = S.make_d1_splits(df, seed, cfg)
        part = d1[d1["split"].isin(S.PARTITIONS)]
        assert (part.groupby("image_id")["split"].nunique() == 1).all()
        uv = set(d1.loc[d1["split"] == "u_val", "identity"])
        ut = set(d1.loc[d1["split"] == "u_test", "identity"])
        assert uv.isdisjoint(ut)
        known = set(d1.loc[d1["split"] == "train", "identity"])
        assert uv.isdisjoint(known) and ut.isdisjoint(known)
        assert (d1.loc[d1["is_unlabeled"], "split"] == "unlabeled_excluded").all()
        for ident in known:
            assert "train" in set(d1.loc[d1["identity"] == ident, "split"])
        h1 = S.split_hash(d1)
        d1b = S.make_d1_splits(df, seed, cfg)
        assert h1 == S.split_hash(d1b)
        d2 = S.make_d2_splits(df, seed, cfg)
        part2 = d2[d2["split"].isin(S.PARTITIONS)]
        assert (part2.groupby("image_id")["split"].nunique() == 1).all()
        assert (d2.loc[d2["is_unlabeled"], "split"] == "unlabeled_excluded").all()
