"""Replay both retrieval studies in the sixth manuscript from local item indices.

Run from the extracted numerical archive with Python 3.10+ and NumPy.
"""
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

import reproduce_afd_acl_v5 as earlier
from reproduce_afd_acl_v2 import check, dcg, exact_direction_p, require
from reproduce_afd_review import agreement

VERSIONS = ("R1", "R2", "R1ai", "R2ai")
ARMS = ("A", "C", "D", "M", "C_votes", "D_votes", "V")
PAIRS = (("V", "D_votes"), ("V", "U"), ("V", "W"), ("W", "U"),
         ("V", "C"), ("V", "C_votes"), ("C", "M"), ("D", "C"), ("C", "A"))


def phase(item, version):
    grade, label = item[version]
    return label if grade == 2 else "-"


def two_speakers(items, phases, ids):
    for side, slot in (("B", -1), ("A", 1)):
        people = {items[i][1] for i in ids if phases[i] == side and items[i][2] == slot}
        if len(people - {0}) < 2:
            return 0
    return 1


def uniform(groups, grades, phases, ideal):
    """Expectation over all eligible votes (U) or the fixed V list (W)."""
    gains = [mean(2**grades[j] - 1 for j in g) for g in groups for _ in g]
    values = {"n10": sum(x/math.log2(i+2) for i, x in enumerate(gains[:10])) / ideal}
    for k in range(1, 11):
        missing = [1., 1., 1.]
        left = k
        for block in groups:
            size = len(block)
            take = min(size, left)
            left -= take
            for j, avoid in enumerate(("B", "A", "BA")):
                eligible = sum(phases[i] not in avoid for i in block)
                missing[j] *= math.comb(eligible, take) / math.comb(size, take)
        probability = 1 - missing[0] - missing[1] + missing[2]
        require(-1e-12 <= probability <= 1+1e-12, "Invalid coverage probability")
        # Disjoint phases cannot both occur in a single item. Clip only roundoff.
        values["b"+str(k)] = 0.0 if k == 1 else min(1.0, max(0.0, probability))
    return values


def evaluate(row, version):
    items, ranks = row["items"], row["ranks"]
    n = len(items)
    grades = [x[version][0] for x in items]
    ideal = sorted(grades, reverse=True)
    phases = [phase(x, version) for x in items]
    voters = sum(x[0] for x in items)
    require(set(ranks) == set(ARMS) and ideal[0] > 0, "Invalid Study 2 discussion")
    require(voters >= 10 or n == row["candidates"], "Incomplete support for U")
    output = {}
    for arm, ids in ranks.items():
        require(len(ids) == len(set(ids)) == 10 and max(ids) < n and min(ids) >= 0, "Bad list")
        values = {}
        for k in range(1, 11):
            top = ids[:k]
            values["b"+str(k)] = int({"B", "A"} <= {phases[i] for i in top})
            if k in (5, 10):
                values["s"+str(k)] = two_speakers(items, phases, top)
                values["p"+str(k)] = mean(int(grades[i] == 2) for i in top)
                values["n"+str(k)] = dcg([grades[i] for i in top]) / dcg(ideal[:k])
        output[arm] = values
    for method, ids in (("U", range(n)), ("W", ranks["V"])):
        groups = [[i for i in ids if items[i][0] == b] for b in (1, 0)]
        require(len(groups[0]) >= min(10, voters), "Vote quota changed")
        output[method] = uniform(groups, grades, phases, dcg(ideal[:10]))
    require(output["W"]["b10"] == output["V"]["b10"], "Reordering changed coverage at ten")
    return output


def diagnostics(rows, scores, version):
    """Count failures, evidence in the judged pool and successes by form agreement."""
    failures, pool = Counter(), Counter()
    for row, score in zip(rows, scores, strict=True):
        items = row["items"]
        phases = [phase(x, version) for x in items]
        pool["both"] += int({"B", "A"} <= set(phases))
        pool["strict"] += two_speakers(items, phases, range(len(items)))
        for j in row["endpoints"]:
            pool["endpoint_direct_transition"] += int(phases[j] == "T")
            pool["endpoint_credited_side"] += int(phases[j] in ("B", "A"))
        if not score["V"]["b5"]:
            counts = Counter(phases[i] for i in row["ranks"]["V"][:5])
            failures["missing earlier"] += int(not counts["B"])
            failures["missing later"] += int(not counts["A"])
            failures["missing both"] += int(not counts["B"] and not counts["A"])
            failures["recover"] += score["V"]["b10"]
            failures["perfect precision"] += int(score["V"]["p5"] == 1)
    subsets = {}
    for name, both in (("joint", True), ("other", False)):
        subset = [s for r, s in zip(rows, scores, strict=True) if all(r["forms"][:2]) == both]
        subsets[name] = [sum(s[arm]["b5"] for s in subset) for arm in ("V", "D_votes")]
    direct = [sum(x[0] == b and x[version][0] == 2 for r in rows for x in r["items"]) for b in (0, 1)]
    selected = {arm: sum(r["items"][j][0] == 0 and r["items"][j][version][0] == 2
                         for r in rows for j in r["ranks"][arm]) for arm in ("C", "D_votes", "V")}
    return dict(subsets=subsets, direct=direct, other_retrieved=selected,
                failure=dict(failures), pool=dict(pool))


def compute(rows):
    require(len(rows) == 55 and sum(len(r["items"]) for r in rows) == 976, "Unexpected support")
    strata = [x["stratum"] for x in rows]
    rng = np.random.default_rng(13)
    ix = np.column_stack([rng.choice(np.flatnonzero(np.array(strata) == s),
                                     (10000, strata.count(s))) for s in sorted(set(strata))])

    def paired(values):
        low, high = np.quantile(np.asarray(values)[ix].mean(axis=1), [.025, .975])
        return [mean(values), float(low), float(high)]

    blocks = [(r["stratum"], [(x[3], x[4]) for x in r["items"]]) for r in rows]
    out = {"agreement": agreement(blocks)}
    for version, label in enumerate(VERSIONS, 3):
        scores = [evaluate(row, version) for row in rows]
        av = {arm: {metric: mean(x[arm][metric] for x in scores) for metric in values}
              for arm, values in scores[0].items()}
        pairs = {a+"-"+b: {m: paired([s[a][m]-s[b][m] for s in scores]) for m in ("b5", "b10", "n10")}
                 for a, b in PAIRS}
        diff = [s["V"]["b5"]-s["D_votes"]["b5"] for s in scores]
        win, lose = diff.count(1), diff.count(-1)
        primary = [win, lose, len(rows)-win-lose, exact_direction_p(win, lose)]
        out[label] = dict(means=av, contrasts=pairs, primary=primary, **diagnostics(rows, scores, version))
    return out


def verify(root):
    earlier.verify(root)
    result = compute(json.loads((root / "validation.json").read_bytes()))
    check(result, json.loads((root / "v6_expected.json").read_bytes()))
    return result


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parent), sort_keys=True, indent=2, allow_nan=False))
