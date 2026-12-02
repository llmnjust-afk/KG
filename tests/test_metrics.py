import math

import pytest

from kgor.eval.metrics import (
    bootstrap_ci,
    evidence_metrics,
    localisation_mae,
    macro_f1,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from kgor.schema import parse_time


def test_macro_f1_hand_computed():
    truth = ["none", "pos_to_neg", "pos_to_neg", "neg_to_pos"]
    pred = ["none", "pos_to_neg", "none", "neg_to_pos"]
    out = macro_f1(truth, pred)
    # none: p=1 r=0.5 f1=2/3 ; pos_to_neg: p=1 r=0.5 f1=2/3 ; neg_to_pos: 1.0
    assert out["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1.0) / 3)
    assert out["support_none"] == 1
    assert out["support_pos_to_neg"] == 2


def test_recall_and_rr():
    gold = ["a", "b"]
    pred = ["x", "a", "y", "b"]
    assert recall_at_k(gold, pred, 1) == 0.0
    assert recall_at_k(gold, pred, 2) == 0.5
    assert recall_at_k(gold, pred, 5) == 1.0
    assert reciprocal_rank(gold, pred) == pytest.approx(0.5)
    assert recall_at_k([], pred, 5) is None


def test_ndcg_matches_manual_value():
    gold = ["a"]
    pred = ["x", "a"]
    assert ndcg_at_k(gold, pred, 10) == pytest.approx(1 / math.log2(3))


def test_evidence_metrics_ignores_empty_gold():
    gold = {"q1": [], "q2": ["a"]}
    pred = {"q1": ["z"], "q2": ["a"]}
    out = evidence_metrics(gold, pred, (1, 5))
    assert out["relevance_recall@1"] == 1.0
    assert out["n_attribution_queries"] == 1.0


def test_localisation_mae_skips_abstentions():
    g = parse_time("2026-03-01T00:00:00Z")
    p = parse_time("2026-03-04T00:00:00Z")
    out = localisation_mae([g, None, g], [p, p, None])
    assert out["n_localised"] == 1.0
    assert out["localisation_mae_days"] == pytest.approx(3.0)


def test_bootstrap_ci_brackets_mean():
    values = [0.1, 0.4, 0.7, 0.9, 0.5]
    ci = bootstrap_ci(values, n_boot=500, seed=3)
    assert ci["lo"] <= ci["mean"] <= ci["hi"]
    assert ci["lo"] >= 0.1 and ci["hi"] <= 0.9
