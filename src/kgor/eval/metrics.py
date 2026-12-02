"""Evaluation metrics.

Design notes that matter for interpretability of the results:

* `reversal_*` is a 3-way classification over {none, neg_to_pos, pos_to_neg}
  reported as macro-F1 together with per-class support, because the class
  balance in the synthetic corpus is a generator parameter and macro-F1 without
  support hides that.
* `localisation_mae` is computed only over queries where *both* the reference
  and the prediction are non-`none`. Queries where a method abstains are not
  silently scored as 0 error.
* `relevance_*` metrics are computed only over queries with a non-empty
  reference evidence set, and are named "relevance" on purpose: they measure
  whether the ranking surfaces the reference evidence, not whether the evidence
  caused the shift.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

LABELS = ("none", "neg_to_pos", "pos_to_neg")


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS) -> Dict[str, float]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred differ in length")
    support = Counter(y_true)
    f1s = []
    per_class: Dict[str, float] = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[f"f1_{label}"] = f1
        if support.get(label, 0) > 0:
            f1s.append(f1)
    out = {"macro_f1": float(np.mean(f1s)) if f1s else 0.0}
    out.update(per_class)
    for label in labels:
        out[f"support_{label}"] = float(support.get(label, 0))
    out["n"] = float(len(y_true))
    return out


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    return float(sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true))


def confusion(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS) -> Dict[str, Dict[str, int]]:
    table: Dict[str, Dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        table.setdefault(t, {q: 0 for q in labels})
        table[t][p] = table[t].get(p, 0) + 1
    return table


def localisation_mae(
    gold_times: Sequence[Optional[datetime]],
    pred_times: Sequence[Optional[datetime]],
) -> Dict[str, float]:
    errors = []
    for gold, pred in zip(gold_times, pred_times):
        if gold is None or pred is None:
            continue
        errors.append(abs((pred - gold).total_seconds()) / 86400.0)
    if not errors:
        return {"localisation_mae_days": float("nan"), "n_localised": 0.0}
    return {
        "localisation_mae_days": float(np.mean(errors)),
        "localisation_median_days": float(np.median(errors)),
        "n_localised": float(len(errors)),
    }


def recall_at_k(gold_ids: Sequence[str], pred_ids: Sequence[str], k: int) -> Optional[float]:
    if not gold_ids:
        return None
    top = set(pred_ids[:k])
    return len(top.intersection(gold_ids)) / len(set(gold_ids))


def reciprocal_rank(gold_ids: Sequence[str], pred_ids: Sequence[str]) -> Optional[float]:
    if not gold_ids:
        return None
    gold = set(gold_ids)
    for rank, eid in enumerate(pred_ids, start=1):
        if eid in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(gold_ids: Sequence[str], pred_ids: Sequence[str], k: int) -> Optional[float]:
    if not gold_ids:
        return None
    gold = set(gold_ids)
    dcg = 0.0
    for rank, eid in enumerate(pred_ids[:k], start=1):
        if eid in gold:
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def evidence_metrics(
    gold_by_query: Dict[str, List[str]],
    pred_by_query: Dict[str, List[str]],
    k_values: Sequence[int] = (1, 5, 10),
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in k_values:
        values = [
            v
            for qid, gold in gold_by_query.items()
            if (v := recall_at_k(gold, pred_by_query.get(qid, []), k)) is not None
        ]
        out[f"relevance_recall@{k}"] = float(np.mean(values)) if values else float("nan")
    mrrs = [
        v
        for qid, gold in gold_by_query.items()
        if (v := reciprocal_rank(gold, pred_by_query.get(qid, []))) is not None
    ]
    out["mrr"] = float(np.mean(mrrs)) if mrrs else float("nan")
    top_k = max(k_values)
    ndcgs = [
        v
        for qid, gold in gold_by_query.items()
        if (v := ndcg_at_k(gold, pred_by_query.get(qid, []), top_k)) is not None
    ]
    out[f"ndcg@{top_k}"] = float(np.mean(ndcgs)) if ndcgs else float("nan")
    out["n_attribution_queries"] = float(len(mrrs))
    return out


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    arr = np.asarray([v for v in values if not math.isnan(v)], dtype=float)
    if arr.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "lo": float(np.quantile(means, alpha / 2)),
        "hi": float(np.quantile(means, 1 - alpha / 2)),
        "n": float(arr.size),
    }
