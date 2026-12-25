"""Offline, discussion-level verification of the two AfD ranking pools.

Run with the extracted author archive as the working directory. NumPy is the
only external dependency. The main evaluation always uses the original pool.
"""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import reproduce_afd_acl_v2 as original
from reproduce_afd_acl_v2 import check, compare, dcg, exact_direction_p, require

ARMS = ("A", "C", "D", "M", "V")
PAIRS = (("C", "M"), ("C", "V"), ("C", "A"), ("D", "C"))
METRICS = original.MEASURES
SCENARIOS = ("observed", "direct_to_context", "all_positive_down_one")


def measure(case, extra, scenario="observed"):
    require(scenario in SCENARIOS, "Unknown sensitivity scenario")
    first = case["items"]
    items = first + extra["items"]
    ranks = {**case["rankings"], **extra["rankings"]}
    require(set(ranks) == set(ARMS) and set(extra["rankings"]) == {"M", "V"}, "Missing lists")
    require(set().union(*ranks.values()) == set(range(len(items))), "Wrong judgment support")
    require(len(items) <= case["candidates"], "More judgments than candidates")
    require(extra["returns_time"] in (0, 1), "Invalid indicator")
    if not extra["returns_time"]:
        require(ranks["C"] == ranks["M"], "Midpoint changed a fallback list")
    else:
        require(ranks["C"] == ranks["D"], "Neural policy changed a timed list")
    for grade, phase, vote in items:
        require(grade in (0, 1, 2) and vote in (0, 1), "Unknown grade or vote")
        require(phase in {"B", "A", "T", "C"} if grade else phase == "-", "Unknown phase")
    values = [x[0] for x in items]
    # The counterfactuals change only grades used for nDCG. Never edit input records.
    if scenario != "observed":
        for i in range(len(first), len(items)):
            g = values[i]
            values[i] = min(1, g) if scenario == "direct_to_context" else max(0, g - 1)
    ideal = sorted(values, reverse=True)
    scores = {}
    for m, order in ranks.items():
        require(len(set(order)) == len(order) == min(10, case["candidates"]), "Malformed ranking")
        row = {}
        for k in (5, 10):
            top = order[:k]
            row[f"ndcg_at_{k}"] = dcg([values[i] for i in top]) / dcg(ideal[:k])
            if scenario == "observed":
                direct = [items[i][1] for i in top if values[i] == 2]
                row[f"direct_precision_at_{k}"] = len(direct) / len(top)
                row[f"before_after_coverage_at_{k}"] = int({"A", "B"} <= set(direct))
        scores[m] = row
    return scores


def aggregate(data, extras):
    require(len(data) == len(extras) == 57, "Expected 57 matched discussions")
    rows = [measure(c, e) for c, e in zip(data, extras)]
    strata = [c["stratum"] for c in data]
    full = list(range(len(data)))
    groups = {"returned": [i for i in full if extras[i]["returns_time"]],
              "abstained": [i for i in full if not extras[i]["returns_time"]]}
    require([len(x) for x in groups.values()] == [35, 22], "Unexpected time support")

    def contrast(a, b, metric, idx):
        return compare([rows[i][a][metric] - rows[i][b][metric] for i in idx],
                       [strata[i] for i in idx])

    scores = {m: {k: mean(row[m][k] for row in rows) for k in rows[0][m]} for m in ARMS}
    comparisons = {a + "-" + b: {k: contrast(a, b, k, full) for k in METRICS} for a, b in PAIRS}
    for metrics in comparisons.values():
        cov = metrics["before_after_coverage_at_10"]
        cov["sign_p"] = exact_direction_p(cov["wins"], cov["losses"])
    subsets = {}
    for group, idx in groups.items():
        subset = {"n": len(idx)}
        for method in ("C", "V", "M"):
            subset[method] = dict(ndcg=mean(rows[i][method]["ndcg_at_10"] for i in idx),
                                  both=sum(rows[i][method]["before_after_coverage_at_10"] for i in idx))
        for a, b in (("V", "C"), ("C", "M")):
            diff = contrast(a, b, "ndcg_at_10", idx)
            diff["contribution"] = diff["delta"] * len(idx) / len(full)
            subset[a + "-" + b] = diff
        subsets[group] = subset

    new = [x for e in extras for x in e["items"]]
    pool = [x for c in data for x in c["items"]] + new
    counts = dict(total=len(pool), added=len(new), discussions=sum(bool(e["items"]) for e in extras),
                  unjudged=sum(c["candidates"] for c in data) - len(pool),
                  added_grades=[Counter(x[0] for x in new)[i] for i in range(3)],
                  direct=sum(x[0] == 2 for x in pool), direct_votes=sum(x[2] for x in pool if x[0] == 2),
                  added_votes=sum(x[2] for x in new), added_direct_votes=sum(x[2] for x in new if x[0] == 2))
    for m in ("M", "V"):
        add = [[i for i in e["rankings"][m] if i >= len(c["items"])] for c, e in zip(data, extras)]
        selected = [(c["items"] + e["items"])[i] for c, e in zip(data, extras) for i in e["rankings"][m]]
        counts[m] = dict(added=sum(map(len, add)), discussions=sum(bool(x) for x in add),
                         new_direct=sum(e["items"][i - len(c["items"])][0] == 2
                                        for c, e, ids in zip(data, extras, add) for i in ids),
                         direct=sum(x[0] == 2 for x in selected),
                         direct_nonvote=sum(x[0] == 2 and not x[2] for x in selected))
    sensitivity = {}
    for scenario in SCENARIOS:
        changed = [measure(c, e, scenario) for c, e in zip(data, extras)]
        sensitivity[scenario] = {a + "-" + b: mean(r[a]["ndcg_at_10"] - r[b]["ndcg_at_10"] for r in changed)
                                 for a, b in (("V", "C"), ("C", "M"))}
    return dict(scores=scores, comparisons=comparisons, subsets=subsets, counts=counts,
                sensitivity=sensitivity), rows


def verify(directory):
    def load(name):
        return json.loads((directory / name).read_bytes())

    data = load("cases.json")
    check(original.compute(data), load("expected.json"))
    result, _ = aggregate(data, load("extras.json"))
    check(result, load("expanded_expected.json"))
    return result


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2, allow_nan=False))
