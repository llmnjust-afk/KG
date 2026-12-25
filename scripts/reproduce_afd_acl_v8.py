"""Reproduce both studies and the additional analyses of ranked positions.

Run in the extracted numerical archive with Python 3.10+ and NumPy.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path

from afd_acl_display import Signal, Judgment, display, evaluate, first_both, savings, require
from reproduce_afd_acl_v2 import compare, exact_direction_p, check
import reproduce_afd_acl_v7 as prior

DP = "D_votes"
STRATA = ("proxy_delete_to_keep", "proxy_keep_to_delete", "proxy_no_flip", "sparse_4_9")


def collect(root):
    data = defaultdict(list)
    for study, case, meta, base, assessments, _ in prior.inputs(root):
        items = [prior.Item(*x) for x in meta["items"]]
        signals = [Signal(bool(x.vote), x.time, x.tie_id) for x in items]
        left, right = meta["limits"]
        ranks = {}
        for name, ids in (("V", base["V"]), (DP, base["D"])):
            for variant, suffix in (("original", ""), ("pair", "_pair"), ("alternate", "_alternate")):
                ranks[name+suffix] = display(ids, signals, variant)
        require(ranks["V"] == base["V"], "Invalid V order")
        if study == 2:
            require(sum(x.vote for x in signals) >= 10 or len(items) == case["candidates"], "Missing eligible items")
            ranks["full_alternate"] = display(range(len(items)), signals, "alternate")[:10]
        for reader, grades in assessments.items():
            y = [Judgment(g, p, x.speaker) for (g, p), x in zip(grades, items, strict=True)]
            records = {arm: evaluate(ids, signals, y, left, right) for arm, ids in ranks.items()}
            for arm in ("V", DP):
                for origin in (arm, arm+"_pair"):
                    updated = arm+"_alternate"
                    difference = savings(ranks[origin], ranks[updated], y)
                    require(difference == records[origin]["count"]-records[updated]["count"], "Position check")
                    for key in ("b10", "two10", "feasible5"):
                        require(records[origin][key] == records[updated][key], "Reordering changed feasibility")
            diagnostic = {}
            if study == 2:
                # This rule is conditional on the reference. It never modifies the displayed list.
                reference = [Judgment(2, "B" if x.time < left and x.vote == meta["old"] else
                                      "A" if x.time > right and x.vote == -meta["old"] else "-", x.speaker)
                             for x in items]
                for method, order in ranks.items():
                    if method.endswith("_pair"):
                        continue
                    top = order[:5]
                    observed = records[method]["b5"]
                    proxy = int(first_both(top, reference) is not None)
                    votes = [i for i in top if signals[i].vote]
                    diagnostic[method] = dict(human=observed, given_reference=proxy,
                                              human_only=int(observed > proxy), rule_only=int(observed < proxy),
                                              votes_only=int(first_both(votes, y) is not None))
            data[reader].append((case["stratum"], meta["old"], ranks, records, diagnostic))
    return data


def summarize(root):
    result = {name: {} for name in ("depth", "movement", "strata", "selection", "reference", "main")}
    for reader, observations in collect(root).items():
        strata, direction, ranks, rows, diagnoses = zip(*observations)
        n = len(rows)
        require(n == (55 if reader in ("R1", "R2") else 57), "Unexpected sample")
        for arm, example in rows[0].items():
            scores = {m: sum(r[arm][m] for r in rows) for m in example if m not in ("first", "count")}
            require(sum(scores[k] for k in ("two5", "absent", "quota", "order")) == n, "Partition mismatch")
            result["depth"][reader+"/"+arm] = dict(n=n, **scores)
        for arm in ("V", DP):
            updated = arm+"_alternate"
            for original in (arm, arm+"_pair"):
                differences = [x[original]["count"]-x[updated]["count"] for x in rows]
                stats = compare(differences, strata)
                missing = sum(x[original]["first"] is None for x in rows)
                delta = [x[updated]["b5"]-x[original]["b5"] for x in rows]
                result["movement"][reader+"/"+original] = dict(
                    n=n, sooner=stats["wins"], equal=stats["ties"]-missing, later=stats["losses"], absent=missing,
                    net_positions=sum(differences), mean_saved=stats["delta"], low95=stats["low95"],
                    high95=stats["high95"], gain5=delta.count(1), loss5=delta.count(-1),
                    biggest_delay=max(0, -min(differences)))
            for group, name in enumerate(STRATA):
                ids = [i for i, s in enumerate(strata) if s == group]
                before = [rows[i][arm]["b5"] for i in ids]
                after = [rows[i][updated]["b5"] for i in ids]
                at_ten = sum(rows[i][arm]["b10"] for i in ids)
                result["strata"][reader+"/"+name+"/"+arm] = dict(
                    n=len(ids), directional=len(ids) if group < 2 else 0,
                    aligned=sum(direction[i] == (1, -1, 0, 0)[group] for i in ids),
                    original5=sum(before), alternate5=sum(after), original10=at_ten, delayed=at_ten-sum(before),
                    gains=sum(b < a for b, a in zip(before, after)), losses=sum(b > a for b, a in zip(before, after)))
        if reader not in ("R1", "R2"):
            continue
        pairs = Counter((x["V"]["b5"], x[DP]["b5"]) for x in rows)
        stats = compare([x["V"]["b5"]-x[DP]["b5"] for x in rows], strata)
        result["main"][reader] = dict(n=n, both=pairs[1, 1], only_V=pairs[1, 0], only_D_votes=pairs[0, 1],
                                       neither=pairs[0, 0], p=exact_direction_p(pairs[1, 0], pairs[0, 1]), **stats)
        v, f = "V_alternate", "full_alternate"
        match = {f"same_set{k}": sum(set(o[v][:k]) == set(o[f][:k]) for o in ranks) for k in (2, 5, 10)}
        match.update({f"both{k}_different": sum(x[v][f"b{k}"] != x[f][f"b{k}"] for x in rows) for k in range(2, 6)})
        for key, a, b in (("two5_only_v", v, f), ("two5_only_full", f, v)):
            match[key] = sum(x[a]["two5"] > x[b]["two5"] for x in rows)
        result["selection"][reader] = match
        for method, metrics in diagnoses[0].items():
            result["reference"][reader+"/"+method] = {m: sum(x[method][m] for x in diagnoses) for m in metrics}
    return result


def verify(root):
    previous = prior.verify(root)
    result = summarize(root)
    check(result, json.loads((root / "v8_expected.json").read_bytes()))
    return {**previous, "positions": result}


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2, sort_keys=True, allow_nan=False))
