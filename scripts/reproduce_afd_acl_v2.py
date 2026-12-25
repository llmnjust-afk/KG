"""Recalculate held-out retrieval scores from pooled judgments and fixed lists.

Run python reproduce.py in the extracted directory with NumPy installed.
No network or repository is required. All item keys are local to one discussion.
"""
from collections import Counter
import json
from math import comb, isclose, log2
from pathlib import Path
from statistics import mean

import numpy as np


BASE = ("A", "C", "D")
METHODS = BASE + tuple(m + "_votes" for m in BASE)
PAIRS = (("C", "A"), ("D", "C"), ("A_votes", "A"), ("C", "A_votes"), ("C_votes", "A_votes"))
MEASURES = ("ndcg_at_10", "direct_precision_at_10", "before_after_coverage_at_10")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dcg(labels):
    return sum((2 ** g - 1) / log2(i + 2) for i, g in enumerate(labels))


def discussion(case):
    items = case["items"]
    grades = [i[0] for i in items]
    ranks = case["rankings"].copy()
    count = case["candidates"]
    require(len(items) <= count and set(ranks) == set(BASE), "Invalid pool")
    require(set().union(*ranks.values()) == set(range(len(items))), "Incomplete judgment union")
    require(all(len(set(r)) == len(r) == min(count, 10) for r in ranks.values()), "Invalid list")
    for g, phase, vote in items:
        require(g in (0, 1, 2) and vote in (0, 1), "Unknown grade or vote code")
        require(phase in {"B", "A", "T", "C"} if g else phase == "-", "Unknown phase code")
    for name in BASE:
        ranks[name + "_votes"] = sorted(ranks[name], key=lambda i: -items[i][2])
    ideal = sorted(grades, reverse=True)
    scores = {}
    for name, rank in ranks.items():
        row = {}
        for k in (10, 5):
            top = [items[i] for i in rank[:k]]
            direct = [phase for g, phase, vote in top if g == 2]
            row[f"ndcg_at_{k}"] = dcg([g for g, phase, vote in top]) / dcg(ideal[:k])
            row[f"direct_precision_at_{k}"] = len(direct) / len(top)
            row[f"before_after_coverage_at_{k}"] = int({"A", "B"} <= set(direct))
        scores[name] = row
    unknown = count - len(items)
    high = dcg(([2] * unknown + ideal)[:10])
    bounds = {}
    for x, y in PAIRS[:2]:
        diff = dcg([grades[i] for i in ranks[x]]) - dcg([grades[i] for i in ranks[y]])
        bounds[x + "-" + y] = sorted([diff / dcg(ideal[:10]), diff / high])
    return scores, bounds


def compare(values, strata):
    rng = np.random.default_rng(13)
    totals = np.zeros(10000)
    for group in sorted(set(strata)):
        sample = np.array([v for v, s in zip(values, strata) if s == group])
        totals += rng.choice(sample, size=(len(totals), len(sample))).sum(axis=1)
    lo, hi = np.quantile(totals / len(values), [0.025, 0.975])
    wins = sum(v > 1e-12 for v in values)
    losses = sum(v < -1e-12 for v in values)
    return dict(delta=mean(values), low95=float(lo), high95=float(hi),
                wins=wins, ties=len(values) - wins - losses, losses=losses)


def exact_direction_p(wins, losses):
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (2 ** n)
    return min(1., 2 * tail)


def compute(cases):
    strata = [c["stratum"] for c in cases]
    rows, endpoints = zip(*(discussion(c) for c in cases))
    items = [item for case in cases for item in case["items"]]
    support = dict(n=len(cases), pool=len(items), unjudged=sum(c["candidates"] for c in cases) - len(items),
                   strata=[Counter(strata)[s] for s in sorted(set(strata))],
                   unjudged_discussions=sum(c["candidates"] > len(c["items"]) for c in cases),
                   direct=sum(g == 2 for g, phase, vote in items),
                   direct_votes=sum(g == 2 and vote for g, phase, vote in items))
    scores = {m: {k: mean(r[m][k] for r in rows) for k in rows[0][m]} for m in METHODS}
    pairs = {a + "-" + b: {k: compare([r[a][k] - r[b][k] for r in rows], strata)
                           for k in MEASURES} for a, b in PAIRS}
    changes = pairs["C-A"]["before_after_coverage_at_10"]
    p = exact_direction_p(changes["wins"], changes["losses"])
    bounds = {key: [mean(e[key][i] for e in endpoints) for i in range(2)] for key in endpoints[0]}
    return dict(support=support, scores=scores, pairs=pairs, coverage_direction_p=p, bounds=bounds)


def check(actual, expected, name="results"):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"Unexpected keys in {name}")
        for key in expected:
            check(actual[key], expected[key], name + "." + key)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"Unexpected length in {name}")
        for i, value in enumerate(expected):
            check(actual[i], value, f"{name}[{i}]")
    else:
        require(isclose(actual, expected, rel_tol=0, abs_tol=1e-9), f"Difference in {name}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    result = compute(json.loads((root / "cases.json").read_bytes()))
    check(result, json.loads((root / "expected.json").read_bytes()))
    print(json.dumps(result, indent=2))
