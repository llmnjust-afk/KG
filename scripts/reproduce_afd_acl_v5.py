"""Reproduce the fifth manuscript's score tables from discussion-local lists.

Run from the extracted numerical archive with Python 3.10+ and NumPy.
"""
import json
from pathlib import Path
from statistics import mean

import reproduce_afd_controls as controls
import reproduce_afd_review as followup
from reproduce_afd_acl_v2 import check, compare, dcg, require


def submitted_extras(extras, grades):
    """Recover the pre-approval supplement while holding parsed votes fixed."""
    recovered, changes = [], []
    for extra, submission in zip(extras, grades, strict=True):
        items = []
        for approved, (g, p) in zip(extra["items"], submission, strict=True):
            if approved[:2] != [g, p]:
                changes.append((g, approved[0]))
            items.append([g, p, approved[2]])
        recovered.append(dict(extra, items=items))
    require(sorted(changes) == [(2, 0), (2, 1)], "Unexpected first-round revisions")
    return recovered


def one_list(items, order, ideal):
    top = [items[i] for i in order]

    def covers(k):
        phases = {p for g, p, _ in top[:k] if g == 2}
        return int("B" in phases and "A" in phases)

    return dict(ndcg10=dcg([g for g, _, _ in top])/ideal, both5=covers(5), both10=covers(10))


def assess(cases, extras, labels, first_batch_second, added_batch_second):
    rows, pooled = [], []
    for case, extra, record in zip(cases, extras, labels, strict=True):
        items = []
        for i, (source, second) in enumerate(zip(case["items"] + extra["items"], record["returned"], strict=True)):
            replace = first_batch_second if i < len(case["items"]) else added_batch_second
            items.append([*second, source[2]] if replace else source)
        pooled.extend(items)
        ranks = case["rankings"] | extra["rankings"]
        for method in ("C", "D"):
            order = ranks[method]
            ranks[method+"_votes"] = [i for vote in (1, 0) for i in order if items[i][2] == vote]
        ideal = dcg(sorted((g for g, _, _ in items), reverse=True)[:10])
        rows.append({key: one_list(items, order, ideal) for key, order in ranks.items()})
    strata = [c["stratum"] for c in cases]
    contrasts = {}
    for pair in ("V-C", "C-M", "V-C_votes", "V-D_votes", "C_votes-C"):
        x, y = pair.split("-")
        contrasts[pair] = compare([r[x]["ndcg10"] - r[y]["ndcg10"] for r in rows], strata)
    groups = {}
    for name, gate in (("time", 1), ("abstain", 0), ("all", None)):
        subset = [r for r, e in zip(rows, extras) if gate is None or e["returns_time"] == gate]
        groups[name] = {
            method: dict(ndcg10=mean(r[method]["ndcg10"] for r in subset),
                         both5=sum(r[method]["both5"] for r in subset),
                         both10=sum(r[method]["both10"] for r in subset))
            for method in rows[0]
        }
    direct = [sum(vote == flag and g == 2 for g, _, vote in pooled) for flag in (0, 1)]
    return dict(scores=groups, contrasts=contrasts, direct_by_vote=direct)


def calculate(cases, extras, labels, submitted):
    require(len(cases) == len(extras) == len(labels) == len(submitted) == 57, "Incorrect sample")
    result = {}
    for version, a, b in (("historical", False, False), ("returned", True, True),
                          ("replace_original", True, False), ("replace_added", False, True)):
        stats = assess(cases, extras, labels, a, b)
        if a != b:
            stats = {p: stats["contrasts"][p] for p in ("V-C", "C-M")}
        result[version] = stats
    raw = submitted_extras(extras, submitted)
    blocks = []
    for c, e, record in zip(cases, raw, labels):
        second = record["returned"][len(c["items"]):]
        blocks.append((c["stratum"], list(zip(e["items"], second, strict=True))))
    raw_scores = [controls.measure(c, e) for c, e in zip(cases, raw)]
    stats = dict(agreement=followup.agreement(blocks))
    for pair in ("V-C", "C-M"):
        x, y = pair.split("-")
        stats[pair] = compare([r[x]["ndcg_at_10"]-r[y]["ndcg_at_10"] for r in raw_scores],
                              [c["stratum"] for c in cases])
    result["as_received"] = stats
    return result


def verify(root):
    def load(key):
        return json.loads((root / (key + ".json")).read_bytes())

    controls.verify(root)
    cases, extras, labels = [load(k) for k in ("cases", "extras", "followup")]
    original, _ = followup.compute(cases, extras, labels)
    check(original, load("followup_expected"))
    result = calculate(cases, extras, labels, load("submitted"))
    check(result, load("v5_expected"))
    return result


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2, allow_nan=False))
