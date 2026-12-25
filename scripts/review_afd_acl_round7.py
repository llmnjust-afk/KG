"""Seventh internal review, post hoc diagnostics only. No changes to ranked or judged records.

Run with --write once to create missing aggregate tables. With no flags, verify the tables.
"""
import argparse
from collections import defaultdict
from itertools import combinations, product
import json
from math import comb
from statistics import mean
from zipfile import ZipFile

import review_afd_acl_round5 as source
from check_afd_acl_v3 import ROOT, checked, csv_bytes, export
from reproduce_afd_acl_v2 import check, compare, require
from afd_acl_display import Signal, Judgment, display, evaluate, first_both, two

OUT = ROOT / "results/afd_acl_review_round7_20261222"
DRAFT = ROOT / "results/afd_acl_revision_v8"
ARCHIVE = ROOT / "data/afd/acl_replication_v8/afd_acl_scores_v8.zip"
DP = "D_votes"
STRATA = ("proxy_delete_to_keep", "proxy_keep_to_delete", "proxy_no_flip", "sparse_4_9")


def uniform(order, signals, labels, left, right):
    """Average over every allowed prefix set at each depth, without a random seed."""
    h = len(order)
    require(0 < h <= 10 and len(set(order)) == h, "Expected one to ten distinct items")
    votes = [i for i in order if signals[i].vote]
    others = [i for i in order if not signals[i].vote]
    take = min(5, h)
    inspection = 0.
    for k in range(h+1):
        nv = min(k, len(votes))
        no = k-nv
        denominator = comb(len(votes), nv)*comb(len(others), no)
        # Inclusion-exclusion. Each eligible unordered prefix has the same chance.
        def miss(sides):
            def available(group):
                return sum(labels[i].grade != 2 or labels[i].phase not in sides for i in group)
            return comb(available(votes), nv)*comb(available(others), no)
        covered = denominator-miss({"B"})-miss({"A"})+miss({"B", "A"})
        require(0 <= covered <= denominator, "Incorrect prefix probability")
        if k < h:
            inspection += (denominator-covered)/denominator
        if k == take:
            pairs = [a+b for a,b in product(combinations(votes, nv), combinations(others, no))]
            require(len(pairs) == denominator, "Incorrect number of prefixes")
            require(covered == sum(first_both(ids, labels) is not None for ids in pairs), "Coverage formula mismatch")
            both5 = covered/denominator
            two5 = sum(two(ids, signals, labels, left, right) for ids in pairs)/denominator
    return dict(inspect=inspection, both5=both5, two5=two5)


def exposed(order, labels, costs):
    """Total archive units through the first complete position, capped at list length."""
    stop = first_both(order, labels) or len(order)
    return sum(costs[i] for i in order[:stop])


def vote_ceiling(ids, signals, labels, left, right):
    """Check every admissible top five when at least five binary votes are available."""
    votes = [i for i in ids if signals[i].vote]
    require(len(votes) == len(set(votes)) >= 5, "The five-vote assumption is not satisfied")
    n = both = speakers = 0
    for prefix in combinations(votes, 5):
        n += 1
        both += first_both(prefix, labels) is not None
        speakers += two(prefix, signals, labels, left, right)
    require(n == comb(len(votes), 5) and 0 <= speakers <= both <= n, "Invalid prefix counts")
    # One representative per phase suffices for Both. At most four suffice for Two.
    # All representatives can coexist in a five-item prefix, padded with other votes.
    require(bool(both) == (first_both(votes, labels) is not None) and
            bool(speakers) == two(votes, signals, labels, left, right), "Invalid coverage bound")
    return n, (int(bool(both)), int(bool(speakers)))


def ceiling():
    """Compare attainable coverage for fixed and full vote-first selection in Study 2."""
    with ZipFile(ARCHIVE) as z:
        rows = json.loads(z.read("validation.json"))
        meta = json.loads(z.read("ordering.json"))[1]
    require(len(rows) == 55, "Different Study 2 denominator")
    result = []
    for reader, column in (("R1", 3), ("R2", 4)):
        cases = []
        counts = []
        for row, aux in zip(rows, meta, strict=True):
            signals = [Signal(bool(v), t, tie) for v, _, t, tie, _ in aux["items"]]
            items = row["items"]
            labels = [Judgment(*x[column], x[1]) for x in items]
            require(all((sig.vote, lab.speaker) == (bool(x[0]), raw[1])
                        for sig, lab, x, raw in zip(signals, labels, items, aux["items"], strict=True)),
                    "Inconsistent judgments")
            left, right = aux["limits"]
            def outcomes(ids):
                return int(first_both(ids, labels) is not None), int(two(ids, signals, labels, left, right))
            fixed = row["ranks"]["V"]
            all_ids = list(range(len(signals)))
            votes = sum(x.vote for x in signals)
            require(sum(signals[i].vote for i in fixed) == min(10, votes), "Unexpected vote quota in V")
            nf, fixed_best = vote_ceiling(fixed, signals, labels, left, right)
            na, all_best = vote_ceiling(all_ids, signals, labels, left, right)
            counts.append((votes, nf, na))
            original = outcomes(fixed[:5])
            alt = outcomes(display(fixed, signals, "alternate")[:5])
            full = outcomes(display(all_ids, signals, "alternate")[:5])
            pool = outcomes(all_ids)
            for k in range(2):
                require(max(original[k], alt[k]) <= fixed_best[k] <= all_best[k] <= pool[k]
                        and full[k] <= all_best[k], "Violated nested feasibility bounds")
            cases.append((original, alt, fixed_best, full, all_best, pool))
        for k, metric in enumerate(("both5", "two5")):
            base, alt, fixed_best, full, all_best, pool = [sum(x[k] for x in part) for part in zip(*cases)]
            result.append(dict(reader=reader, metric=metric, n=len(rows), min_votes=min(x[0] for x in counts),
                               votes=sum(x[0] for x in counts), subsets_V=sum(x[1] for x in counts),
                               subsets_all_votes=sum(x[2] for x in counts), V_original=base, V_alternate=alt,
                               V_ceiling=fixed_best, full_alternate=full, all_votes_ceiling=all_best,
                               judged_pool_without_quota=pool, missed_by_order=fixed_best-alt,
                               missed_by_V_selection=all_best-fixed_best, impossible_with_votes=len(rows)-all_best))
    return result


def records():
    checked(DRAFT/"afd_acl_review_v8.pdf", "68e971c4b4913b62f13b4c03b4d19928e9f42e9936c902afc99e7f9ef2f479c6")
    checked(ARCHIVE, "b475972bfa99a9d84a24369414bde3748a9b30b2acf23aa892935b2d0d7c5410")
    with ZipFile(ARCHIVE) as z:
        meta = json.loads(z.read("ordering.json"))
        strata = [[x["stratum"] for x in json.loads(z.read(n))] for n in ("cases.json","validation.json")]
    offsets = [0, 0]
    with (ROOT/source.sampling.RAW).open("rb") as raw:
        for study, row, _, ranks, keys, assessments in source.sources():
            idx = offsets[study-1]
            offsets[study-1] += 1
            aux, st = meta[study-1][idx], strata[study-1][idx]
            require(STRATA[st] == row["stratum"], "Sampling stratum mismatch")
            raw.seek(row["byte_start"])
            events = {str(e["id"]): e for e in map(json.loads,raw.read(row["byte_end"]-row["byte_start"]).splitlines())
                      if source.sampling.usable(e)}
            require(set(keys) <= events.keys() and len(events) == row["n_events"], "Incomplete text links")
            require(all(str(e["conversation_id"]) == row["discussion_id"] for e in events.values()),
                    "Raw archive points to a different discussion")
            parts = [events[i]["text"].split() for i in keys]
            units = [len(p) for p in parts]
            chars = [sum(map(len, p)) for p in parts]
            index = {key:j for j,key in enumerate(keys)}
            signals = [Signal(bool(v), t, tie) for v, _, t, tie, _ in aux["items"]]
            if study == 2:
                votes = {i for i, e in events.items() if e["meta"]["type"] == "vote" and
                         e["meta"].get("label") in ("keep", "delete")}
                require(votes == {i for i, s in zip(keys, signals, strict=True) if s.vote}
                        and len(votes) == row["n_votes"], "Incomplete binary vote pool")
            require(len(signals) == len(keys) and
                    [keys[i] for i in sorted(range(len(keys)), key=lambda i: signals[i].tie_id)] == sorted(keys),
                    "Wrong local index order")
            left, right = aux["limits"]
            for reader, grades in zip(("first", "second") if study == 1 else ("R1","R2"), assessments, strict=True):
                labels = [Judgment(g, p, x[1]) for (g,p), x in zip(grades, aux["items"], strict=True)]
                for name in ("V", DP):
                    ids = [index[i] for i in ranks["V" if name == "V" else "D"]]
                    options = {k:display(ids, signals, k) for k in ("original","pair","alternate")}
                    result = {"uniform":uniform(ids, signals, labels, left, right)}
                    for k,order in options.items():
                        score = evaluate(order, signals, labels, left, right)
                        result[k] = dict(inspect=score["count"], both5=score["b5"], two5=score["two5"],
                                         units=exposed(order,labels,units), chars=exposed(order,labels,chars))
                    yield (study, reader, name), st, result
    require(offsets == [57,55], "Different discussions")


def analysis():
    grouped = defaultdict(list)
    for key, stratum, row in records():
        grouped[key].append((stratum, row))
    checked_output = json.loads((DRAFT/"v8_checks.json").read_bytes())
    comparisons, means, burden = [], [], []
    for (study,reader,arm), data in grouped.items():
        strata, rows = zip(*data)
        n = len(rows)
        key = dict(study=study,reader=reader,arm=arm,n=n)
        known = checked_output["positions"]
        for policy in ("original","uniform","pair","alternate"):
            avg = {m:mean(x[policy][m] for x in rows) for m in ("inspect","both5","two5")}
            means.append(dict(**key,policy=policy,mean_positions=avg["inspect"],
                              expected_both5=n*avg["both5"],expected_two5=n*avg["two5"]))
            if policy != "uniform":
                label = arm+{"original":"","pair":"_pair","alternate":"_alternate"}[policy]
                reference = known["depth"][reader+"/"+label]
                check(n*avg["both5"],reference["b5"])
                check(n*avg["two5"],reference["two5"])
            elif arm == "V":
                totals = checked_output["display"][f"study{study}_{reader}"]["human"]["scores"]
                check(n*avg["both5"],totals["W"]["both5"])
        for old,new in (("original","alternate"),("original","uniform"),("uniform","alternate"),("pair","alternate")):
            for metric in ("inspect","both5","two5"):
                factor = 1 if metric=="inspect" else -100
                stats = compare([(r[old][metric]-r[new][metric])*factor for r in rows],strata)
                comparisons.append(dict(**key,source=old,target=new,metric=metric,
                                        **{k:stats[k] for k in ("delta","low95","high95")}))
                if metric == "inspect" and new == "alternate" and old in ("original","pair"):
                    reference = known["movement"][reader+"/"+arm+("_pair" if old=="pair" else "")]
                    for k, field in (("delta","mean_saved"),("low95","low95"),("high95","high95")):
                        check(stats[k],reference[field])
        for unit in ("units","chars"):
            changes = [r["original"][unit]-r["alternate"][unit] for r in rows]
            stats = compare(changes,strata)
            burden.append(dict(**key,cost=unit,original=mean(r["original"][unit] for r in rows),
                               alternate=mean(r["alternate"][unit] for r in rows),**stats,
                               fewer_positions_more_text=sum(r["original"]["inspect"] > r["alternate"]["inspect"]
                                                             and r["original"][unit] < r["alternate"][unit] for r in rows)))
    return {"order.csv":means,"comparisons.csv":comparisons,"length.csv":burden,"ceiling.csv":ceiling()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args=p.parse_args()
    for name, rows in analysis().items():
        export(OUT/name,csv_bytes(rows),args.write)
        print(f"Verified {name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
