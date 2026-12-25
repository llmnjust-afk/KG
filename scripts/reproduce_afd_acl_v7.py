"""Replay the two AfD studies, display orders and endpoint sensitivity offline.

Run from the extracted scoring archive using Python 3.10+ and NumPy.
Only local indices and ordinal information are needed for the new analyses.
"""
from collections import Counter, defaultdict
from itertools import groupby
import json
from math import comb
from pathlib import Path
from statistics import mean
from typing import NamedTuple

import reproduce_afd_acl_v6 as previous
from reproduce_afd_acl_v2 import check, compare, dcg, require

DP = "D_votes"
RULES = ("human", "omit", "dual")


class Item(NamedTuple):
    vote: int
    speaker: int
    time: int
    tie_id: int
    score: int


def inputs(root):
    def load(name):
        return json.loads((root / (name + ".json")).read_bytes())

    records = load("ordering")
    first = zip(load("cases"), load("extras"), load("followup"), records[0], strict=True)
    for case, more, follow, meta in first:
        items = case["items"] + more["items"]
        judgments = {"first": [i[:2] for i in items], "second": follow["returned"]}
        yield 1, case, meta, case["rankings"] | more["rankings"], judgments, [i[2] for i in items]
    for case, meta in zip(load("validation"), records[1], strict=True):
        require(case["endpoints"] == meta["endpoints"], "Different Study 2 endpoints")
        labels = {v: [i[k] for i in case["items"]] for k, v in enumerate(("R1", "R2"), 3)}
        yield 2, case, meta, {m: case["ranks"][m] for m in "ACDMV"}, labels, [i[0] for i in case["items"]]


def date_key(x):
    return x.time, x.tie_id


def display(ids, items):
    """Use vote status, posting order and ID order only."""
    out = []
    for flag in (True, False):
        group = sorted((i for i in ids if bool(items[i].vote) == flag), key=lambda i: date_key(items[i]))
        for j in range(len(group)):
            out.append(group[j//2 if j % 2 == 0 else -1-j//2])
    return out


def orders(study, base, items):
    def groups(ids):
        return [[i for i in ids if bool(items[i].vote) == flag] for flag in (True, False)]

    def block(i):
        return items[i].vote == 0, -items[i].score

    all_ids = sorted(range(len(items)), key=lambda i: (*block(i), items[i].tie_id))
    v = base["V"]
    require(all_ids[:10] == v, "Vote-first lexical order changed")
    ranks = {**base, DP: sorted(base["D"], key=lambda i: not items[i].vote)}
    for name in (DP, "V"):
        old = ranks[name]
        new = display(old, items)
        require(sorted(old) == sorted(new), "Fixed membership violated")
        require([bool(items[i].vote) for i in old] == [bool(items[i].vote) for i in new], "Vote quota")
        ranks[name + "_ends"] = new
    promote = list(v)
    for j in range(1, len(v)):
        if items[v[0]].vote * items[v[j]].vote == -1:
            promote.insert(1, promote.pop(j))
            break
    ranks["V_opposite"] = promote
    random = {"W": groups(v)}
    if study == 2:
        ranks["full_ends"] = display(all_ids, items)[:10]
        random["U"] = groups(all_ids)
        random["ties"] = [list(g) for _, g in groupby(all_ids, key=block)]
    return ranks, random, int(len(v) > 5 and block(v[4]) == block(v[5]))


def expectation(blocks, phases, k):
    """Exact Both@k with successive, independently shuffled blocks."""
    def miss(labels):
        left, value = k, 1.
        for block in blocks:
            take = min(len(block), left)
            good = sum(phases[i] not in labels for i in block)
            value *= comb(good, take) / comb(len(block), take)
            left -= take
        return value
    return 1 - miss("B") - miss("A") + miss("BA")


def inspect(items, meta, phases, tie):
    left, right = meta["limits"]
    counts = Counter(endpoint_total=2, ties_cross_five=tie)
    for side, i in zip("BA", meta["endpoints"], strict=True):
        if i < 0:
            continue
        counts["endpoint_judged"] += 1
        counts["endpoint_direct_side"] += int(phases[i] in "BA")
        counts["endpoint_direct_matching"] += int(phases[i] == side)
        counts["endpoint_direct_transition"] += int(phases[i] == "T")
        counts["endpoint_other"] += int(phases[i] == "-")
    for x, p in zip(items, phases, strict=True):
        if not x.vote:
            continue
        guess = ("B" if x.time < left and x.vote == meta["old"] else
                 "A" if x.time > right and x.vote == -meta["old"] else "-")
        actual = p if p in "BA" else "-"
        counts["judged_binary"] += 1
        counts["proxy_side"] += int(guess != "-")
        counts["observed_side"] += int(actual != "-")
        counts["matching_side"] += int(actual != "-" and actual == guess)
        counts["agreement_including_neither"] += int(actual == guess)
    return counts


def credit(phases, items, meta, rule):
    require(rule in RULES, "Unknown rule")
    adjusted = list(phases)
    for side, i, sign in zip("BA", meta["endpoints"], (1, -1), strict=True):
        if i == -1:
            continue
        if rule == "omit" and phases[i] in "BA":
            adjusted[i] = "-"
        if rule == "dual" and phases[i] == "T" and items[i].vote == sign * meta["old"]:
            adjusted[i] = side
    return adjusted


def evaluate(items, meta, ranks, random, grades, phases):
    ideal = dcg(sorted(grades, reverse=True)[:10])
    left, right = meta["limits"]
    rows = {}
    for method, ids in ranks.items():
        out = {"ndcg10": dcg([grades[i] for i in ids])/ideal,
               "endpoints5": len(set(ids[:5]).intersection(meta["endpoints"]))}
        for k in (5, 10):
            top = ids[:k]
            old = {items[i].speaker for i in top if phases[i] == "B" and items[i].time <= left}
            new = {items[i].speaker for i in top if phases[i] == "A" and items[i].time >= right}
            out[f"both{k}"] = int({"B", "A"} <= {phases[i] for i in top})
            out[f"two{k}"] = int(min(len(old-{0}), len(new-{0})) >= 2)
            out[f"precision{k}"] = mean(int(grades[i] == 2) for i in top)
        rows[method] = out
    for arm, blocks in random.items():
        rows[arm] = {f"both{k}": expectation(blocks, phases, k) for k in (5, 10)}
    for arm in ("W", "V_ends", "V_opposite"):
        check(rows[arm]["both10"], rows["V"]["both10"])
    check(rows[DP+"_ends"]["both10"], rows[DP]["both10"])
    return rows


def summarize(data, study, rule):
    strata, rows = zip(*data)
    require(len(rows) == (57 if study == 1 else 55), "Different sample size")
    scores, paired = {}, {}
    for arm, values in rows[0].items():
        scores[arm] = {}
        for metric in values:
            reducer = mean if metric.startswith(("precision", "ndcg")) else sum
            scores[arm][metric] = reducer(r[arm][metric] for r in rows)
    pairs = [("V", DP), ("V", "W"), ("V_ends", "V"), ("V_ends", "W"), ("V_opposite", "V"),
             (DP+"_ends", DP), ("V_ends", DP+"_ends"), ("C", "M")]
    if study == 2:
        pairs += [("V", "U"), ("ties", "V"), ("full_ends", "V"), ("full_ends", "U"),
                  ("full_ends", "V_ends"), ("full_ends", DP)]
    measures = ["both5", "both10"]
    if rule == "human":
        measures += ["two5", "two10", "precision5", "ndcg10"]
    for a, b in pairs:
        for m in measures:
            if m not in scores[a] or m not in scores[b]:
                continue
            stats = compare([r[a][m]-r[b][m] for r in rows], strata)
            if {a, b} & {"W", "U", "ties"}:
                stats = {k: stats[k] for k in ("delta", "low95", "high95")}
            paired[f"{a}-{b}-{m}"] = stats
    return dict(scores=scores, paired=paired)


def compute(root):
    by_group = defaultdict(list)
    counts = defaultdict(Counter)
    figure = []
    for study, case, meta, base, judgments, flags in inputs(root):
        items = [Item(*i) for i in meta["items"]]
        require(sorted(x.tie_id for x in items) == list(range(len(items))), "Invalid ID order")
        require([int(bool(x.vote)) for x in items] == flags, "Different vote indicators")
        left, right = meta["limits"]
        require(left < right and meta["old"] in (1, -1), "Invalid interval")
        for idx, time in zip(meta["endpoints"], meta["limits"], strict=True):
            require(idx == -1 or (0 <= idx < len(items) and items[idx].time == time), "Endpoint mismatch")
        if study == 2:
            require(sum(flags) >= 10 or len(items) == case["candidates"], "Incomplete control support")
            for x, row in zip(items, case["items"], strict=True):
                slot = -1 if x.time <= left else 1 if x.time >= right else 0
                require(row[1:3] == [x.speaker, slot], "Speaker or time mismatch")
        ranks, blocks, tie = orders(study, base, items)
        v = ranks["V"]
        example = []
        for reader, judged in judgments.items():
            name = f"study{study}_{reader}"
            require(len(items) == len(judged), "Incomplete assessment")
            grades = [g for g, _ in judged]
            phases = [p if g == 2 else "-" for g, p in judged]
            counts[name].update(inspect(items, meta, phases, tie))
            if study == 2 and all(items[i].vote for i in v) and "".join(phases[i] for i in v) == "AAAAATBBBB":
                by_time = sorted(v, key=lambda i: date_key(items[i]))
                example.append(["".join({"B": "E", "A": "L", "T": "T"}[phases[i]] for i in order)
                                for order in (by_time, v, ranks["V_ends"])])
            for rule in RULES:
                side = credit(phases, items, meta, rule)
                result = evaluate(items, meta, ranks, blocks, grades, side)
                if study == 2 and rule == "human":
                    for arm in ("V", DP):
                        check(result[arm+"_ends"]["both5"], result[arm]["both10"])
                    check(result["full_ends"]["both5"], result["V_ends"]["both5"])
                by_group[name, study, rule].append((case["stratum"], result))
        if len(example) == 2 and example[0] == example[1]:
            figure.append(example[0])
    require(len(figure) == 1, "Could not identify one matching example")
    output = {key: dict(annotation=dict(value)) for key, value in counts.items()}
    for (name, study, rule), data in by_group.items():
        output[name][rule] = summarize(data, study, rule)
    return output, figure[0]


def verify(root):
    original = previous.verify(root)
    analyses, example = compute(root)
    check(analyses, json.loads((root / "v7_expected.json").read_bytes()))
    return {"validation": original, "display": analyses, "figure1": example}


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parent), sort_keys=True, indent=2, allow_nan=False))
