import numpy as np
import pandas as pd
import pytest

from spotcheck.eval import calibration as cal
from spotcheck.eval import metrics as M


def test_auroc_known_answers():
    assert M.auroc_unknown_positive(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == pytest.approx(1.0)
    assert M.auroc_unknown_positive(np.array([0.1, 0.2]), np.array([0.9, 0.8])) == pytest.approx(0.0)
    assert M.auroc_unknown_positive(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == pytest.approx(0.5)
    assert M.auroc_unknown_positive(np.array([0.9, 0.2]), np.array([0.8, 0.1])) == pytest.approx(0.75)


def test_fpr_at_95tpr_hand():
    # scores: unknown confidences low, known high; perfect separation -> FPR 0 at 95% TPR
    known = np.array([0.9, 0.8, 0.7, 0.6])
    unknown = np.array([0.1, 0.2, 0.3, 0.4])
    assert M.fpr_at_tpr(known, unknown, 0.95) == 0.0
    # reversed -> FPR 1
    assert M.fpr_at_tpr(unknown, known, 0.95) == 1.0


def test_closed_set_hand():
    df = pd.DataFrame(
        {
            "identity": ["a", "a", "b", "c"],
            "is_unknown": [False, False, False, False],
            "top1": ["a", "b", "b", "c"],
            "top5": [["a", "b"], ["b", "a"], ["b"], ["c"]],
        }
    )
    m = M.closed_set_metrics(df)
    assert m["top1"] == pytest.approx(0.75)
    assert m["top5"] == pytest.approx(1.0)
    # per-id: a=0.5, b=1.0, c=1.0 -> balanced 0.8333
    assert m["balanced_top1"] == pytest.approx(2.5 / 3)


def test_selective_hand_case():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([True, False, True, False])
    rc = M.risk_coverage_curve(conf, correct)
    assert rc["coverage"][-1] == pytest.approx(1.0)
    assert rc["risk"][1] == pytest.approx(0.0)
    assert rc["risk"][2] == pytest.approx(0.5)
    assert M.accuracy_at_coverage(conf, correct, 0.5) == pytest.approx(0.5)
    assert M.accuracy_at_coverage(conf, correct, 1.0) == pytest.approx(0.5)
    a = M.aurc(conf, correct)
    # oracle ranking (all correct first) has lower AURC
    oracle = M.aurc(np.array([0.9, 0.8, 0.1, 0.05]), np.array([True, True, True, False]))
    assert oracle <= a + 1e-12


def test_aurc_monotone_ranking():
    good = M.aurc(np.array([4, 3, 2, 1.0]), np.array([True, True, False, False]))
    bad = M.aurc(np.array([4, 3, 2, 1.0]), np.array([False, False, True, True]))
    assert good < bad


def test_ece_perfect_and_overconfident():
    conf = np.full(100, 0.8)
    correct = np.zeros(100)
    correct[:80] = 1
    assert cal.ece(conf, correct, 15)["ece"] == pytest.approx(0.0, abs=1e-9)
    assert cal.ece(np.full(10, 0.9), np.ones(10), 15)["ece"] == pytest.approx(0.1, abs=1e-9)
    # adaptive bins basic sanity
    e = cal.ece(conf, correct, 10, adaptive=True)["ece"]
    assert 0.0 <= e < 0.2


def test_brier_nll():
    assert cal.brier(np.array([0.8, 0.2]), np.array([1, 0])) == pytest.approx(0.04)
    assert cal.nll(np.array([0.5]), np.array([1])) == pytest.approx(-np.log(0.5), abs=1e-5)


def test_threshold_for_target_precision():
    conf = np.array([0.95, 0.90, 0.85, 0.80, 0.70])
    correct = np.array([True, True, False, True, False])
    is_unknown = np.array([False, False, False, True, True])
    # target 1.0 -> tau 0.90 accepted [0.95,0.90] both correct, cov 0.4
    r = M.threshold_for_target_precision(conf, correct, is_unknown, 1.0)
    assert r["tau"] == pytest.approx(0.90)
    assert r["coverage"] == pytest.approx(0.4)
    # target 2/3 -> accept 3 of 5 at tau 0.85 (2 correct/3 = .667)
    r2 = M.threshold_for_target_precision(conf, correct, is_unknown, 0.66)
    assert r2["tau"] == pytest.approx(0.80)
    assert r2["precision"] == pytest.approx(3 / 4)


def test_cluster_bootstrap_deterministic():
    df = pd.DataFrame(
        {
            "identity": [f"id{i}" for i in range(10) for _ in range(3)],
            "is_unknown": [False] * 30,
            "top1": [f"id{i}" for i in range(10) for _ in range(3)],
        }
    )

    def top1(d):
        return float((d["top1"] == d["identity"]).mean())

    a = M.cluster_bootstrap(df, top1, n_boot=200, seed=7)
    b = M.cluster_bootstrap(df, top1, n_boot=200, seed=7)
    assert a == b
    assert a["ci_low"] <= a["point"] <= a["ci_high"]


def test_paired_bootstrap_diff_sign():
    df = pd.DataFrame({"identity": [f"id{i}" for i in range(10)], "correct": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]})

    def a(d):
        return float(d["correct"].mean())

    def b(d):
        return 0.2

    r = M.paired_bootstrap_diff(df, a, b, n_boot=100, seed=1)
    assert r["diff"] == pytest.approx(0.3)
    assert r["ci_low"] <= r["diff"] <= r["ci_high"]


def test_softmax_temperature():
    s = np.array([0.8, 0.6, 0.5])
    p1 = cal.softmax(s, 1.0)
    p_low = cal.softmax(s, 0.1)
    assert p1.sum() == pytest.approx(1.0)
    assert p_low.max() > p1.max()
    assert cal.max_softmax([0.8, 0.6], 1.0) == pytest.approx(cal.softmax([0.8, 0.6], 1.0).max())
