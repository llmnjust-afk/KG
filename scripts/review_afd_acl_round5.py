"""Post hoc sensitivity checks for the sixth AfD manuscript. No label edits.

Only aggregate CSVs are written, and only with --write into a fresh output.
The display rules use visible timestamps, IDs and binary vote metadata.
"""
import argparse
from collections import Counter, defaultdict, deque
from itertools import groupby
import json
from statistics import mean
from zipfile import ZipFile

import build_afd_formal_annotation as sampling
import check_afd_acl_v3 as audit
import check_afd_acl_v6 as v6
from reproduce_afd_acl_v2 import check, compare, dcg, require
from review_afd_acl_round4 import Entry, expected_both, outcomes

ROOT = audit.ROOT
OUT = ROOT / "results/afd_acl_review_round5_20261222"
ARCHIVE = v6.DATA / "acl_replication_v6/afd_acl_scores_v6.zip"
DIGEST = "244715f3850a7c17ad6bc511673d7459be33801c9cf0f26228ac0224a1df9aec"
PAPER = "0c210218a6c54ea38230bbae8c7416c7c67bda5cace66f6dc34bbcb2af75f3b8"
DP = "D_votes"


def ends(ids, times, binary):
    """Alternate earliest and latest in each group, votes first. No reference data."""
    order = []
    for flagged in (True, False):
        queue = deque(sorted((i for i in ids if (i in binary) == flagged),
                             key=lambda i: (times[i], i)))
        while queue:
            order.append(queue.popleft())
            if queue:
                order.append(queue.pop())
    return order


def opposite(ids, votes):
    """Promote the first opposite label to rank two, preserving the other ranks."""
    if ids and ids[0] in votes:
        for j, i in enumerate(ids[1:], 1):
            if i in votes and votes[i] != votes[ids[0]]:
                return [ids[0], i, *ids[1:j], *ids[j+1:]]
    return list(ids)


def fixed_membership(ids, binary, times):
    alternate = ends(ids, times, binary)
    require(set(ids) == set(alternate) and len(set(ids)) == len(ids), "Membership change")
    require([i in binary for i in ids] == [i in binary for i in alternate], "Changed vote quota")
    return alternate


def coverage_expectation(blocks, pool, k):
    """Uniform sampling without replacement inside each successive block."""
    counts = []
    for block in blocks:
        take = min(k, len(block))
        if take:
            phases = Counter(pool[i].phase for i in block if pool[i].grade == 2)
            counts.append((len(block), take, phases["B"], phases["A"]))
        k -= take
        if k == 0:
            break
    return expected_both(counts)


def endpoint_variant(pool, labels, reference, mode):
    """Alternative coverage credit only. No change to grades or ranked inputs."""
    if mode == "human":
        return pool
    require(mode in {"omit", "dual"}, "Unknown endpoint rule")
    adjusted = dict(pool)
    for i, (phase, stance) in reference.items():
        if i not in pool:
            continue
        e = pool[i]
        if mode == "omit" and e.phase in ("B", "A"):
            adjusted[i] = e._replace(phase="T")
        if mode == "dual" and e.grade == 2 and e.phase == "T" and labels.get(i) == stance:
            adjusted[i] = e._replace(phase=phase)
    return adjusted


def sources():
    """Recover two pairs of assessments and verify their alignment to the source events."""
    audit.checked(v6.RESULTS / "afd_acl_review_v6.pdf", PAPER)
    audit.checked(ARCHIVE, DIGEST)
    with ZipFile(ARCHIVE) as z:
        cases, extra, follow, val = [json.loads(z.read(k+".json")) for k in
                                     ("cases", "extras", "followup", "validation")]
    v6.verify_inputs(val)
    _, frozen, _ = audit.approved()
    old_ids = set()
    old_titles = set()
    for study, folder in enumerate((audit.PREVIOUS, v6.STUDY), 1):
        meta = {x["discussion_id"]: x for x in v6.read(folder / "coordinator/manifest.json")["selected"]}
        titles = {x["normalized_title"] for x in meta.values()}
        require(len(meta) == len(titles) == 200 and old_ids.isdisjoint(meta) and old_titles.isdisjoint(titles),
                "Overlapping samples")
        old_ids.update(meta)
        old_titles.update(titles)
        ref = v6.read(folder / "frozen_labels_v1/located.json")
        if study == 1:
            ranks = frozen["rankings"]
        else:
            ranks = v6.read(folder / "evidence/rankings.json")
            ids = defaultdict(list)
            for r in audit.csv_rows(folder / "pooled_eval/judgments_R1.csv"):
                ids[r["discussion_id"]].append(r["event_id"])
        require(ranks.keys() == ref.keys(), "Retrieval denominator changed")
        for j, d in enumerate(sorted(ranks)):
            order = {a: ranks[d][a] for a in "ACDMV"}
            if study == 1:
                keys = list(dict.fromkeys(i for name in "ACDMV" for i in order[name]))
                index = cases[j]["rankings"] | extra[j]["rankings"]
                require({a: [keys[i] for i in indices] for a, indices in index.items()} == order, "Bad crosswalk")
                first = cases[j]["items"] + extra[j]["items"]
                grades = ([x[:2] for x in first], follow[j]["returned"])
            else:
                keys = sorted(ids[d])
                grades = tuple([x[v] for x in val[j]["items"]] for v in (3, 4))
            require(all(len(v) == len(set(keys)) for v in grades), "Missing judgments")
            yield study, meta[d], ref[d], order, keys, grades


def features(raw, meta):
    from kgor.methods.base import BM25
    raw.seek(meta["byte_start"])
    events = [x for x in map(json.loads, raw.read(meta["byte_end"] - meta["byte_start"]).splitlines())
              if sampling.usable(x)]
    require(len(events) == meta["n_events"] and
            all(str(x["conversation_id"]) == meta["discussion_id"] for x in events), "Wrong source range")
    times, votes, text, speakers = {}, {}, {}, {}
    for x in events:
        i, m = str(x["id"]), x["meta"]
        times[i], text[i] = x["timestamp"], x["text"].strip()
        person = x.get("speaker") or ""
        speakers[i] = "" if person.strip().casefold() in {"", "anon", "[deleted]"} else person
        if m["type"] == "vote" and m.get("label") in {"delete", "keep"}:
            votes[i] = m["label"]
    require(len(votes) == meta["n_votes"], "Wrong binary vote count")
    query = f'Which arguments explain the shift in the deletion discussion about {meta["article_title"]}?'
    scores = BM25(text).scores(query)
    normalized = scores / scores.max() if scores.max() else scores
    return times, votes, speakers, dict(zip(text, normalized, strict=True))


def policies(study, times, votes, score, ranks, keys):
    order = sorted(times, key=lambda i: (i not in votes, -score[i], i))
    require(order[:10] == ranks["V"], "BM25 reconstruction changed V")
    ranks[DP] = sorted(ranks["D"], key=lambda i: i not in votes)
    ranks["V_ends"] = fixed_membership(ranks["V"], votes, times)
    ranks["D_votes_ends"] = fixed_membership(ranks[DP], votes, times)
    ranks["V_opposite"] = opposite(ranks["V"], votes)
    blocks = {"W": [[i for i in ranks["V"] if (i in votes) == b] for b in (True, False)]}
    if study == 2:
        ranks["full_ends"] = ends(times, times, votes)[:10]
        require(set(votes) <= set(keys) and (len(votes) >= 10 or set(times) == set(keys)), "U support")
        blocks["U"] = [[i for i in order if (i in votes) == b] for b in (True, False)]
        blocks["ties"] = [list(g) for _, g in groupby(order, key=lambda i: (i in votes, score[i]))]
    require(all(set(v) <= set(keys) for v in ranks.values()), "Unjudged deterministic item")
    return blocks


def score_lists(ranks, blocks, pool, limits, anchors):
    ideal = dcg(sorted([e.grade for e in pool.values()], reverse=True)[:10])
    result = {}
    for arm, order in ranks.items():
        items = [pool[i] for i in order]
        values = dict(ndcg10=dcg([e.grade for e in items])/ideal, endpoints5=len(set(order[:5]) & anchors))
        for k in (5, 10):
            top = items[:k]
            flag = outcomes(top, *limits)
            values.update({f"both{k}": flag["both"], f"two{k}": flag["two_per_phase"],
                           f"precision{k}": mean(int(e.grade == 2) for e in top)})
        result[arm] = values
    for arm, grouped in blocks.items():
        result[arm] = {f"both{k}": coverage_expectation(grouped, pool, k) for k in (5, 10)}
    for arm in ("V_ends", "W", "V_opposite"):
        check(result[arm]["both10"], result["V"]["both10"])
    check(result["D_votes_ends"]["both10"], result[DP]["both10"])
    return result


def diagnostic(reference, pool, votes, times, limits):
    """Metadata agreement uses the reference and is never an input to a ranking."""
    counts = Counter(endpoint_total=2)
    for i, (side, _) in reference.items():
        if i in pool:
            e = pool[i]
            counts["endpoint_judged"] += 1
            counts["endpoint_direct_side"] += int(e.grade == 2 and e.phase in ("B", "A"))
            counts["endpoint_direct_matching"] += int(e.grade == 2 and e.phase == side)
            counts["endpoint_direct_transition"] += int(e.grade == 2 and e.phase == "T")
            counts["endpoint_other"] += int(e.grade != 2)
    (left, old), (right, new) = list(reference.items())
    require((times[left], times[right]) == limits, "Inverted endpoint order")
    for i in votes.keys() & pool.keys():
        e = pool[i]
        predicted = ("B" if times[i] < limits[0] and votes[i] == old[1] else
                     "A" if times[i] > limits[1] and votes[i] == new[1] else "-")
        observed = e.phase if e.grade == 2 and e.phase in ("B", "A") else "-"
        counts["judged_binary"] += 1
        counts["proxy_side"] += int(predicted != "-")
        counts["observed_side"] += int(observed != "-")
        counts["matching_side"] += int(observed != "-" and predicted == observed)
        counts["agreement_including_neither"] += int(observed == predicted)
    return counts


def evaluate():
    assessments, counts = defaultdict(list), defaultdict(Counter)
    with (ROOT / sampling.RAW).open("rb") as raw:
        for study, meta, ref, ranks, keys, grades in sources():
            times, votes, people, scores = features(raw, meta)
            blocks = policies(study, times, votes, scores, ranks, keys)
            left, right = (ref["interval_"+key+"_event_id"] for key in ("start", "end"))
            old, new = ref["direction"].split("_to_")
            anchors = {left: ("B", old), right: ("A", new)}
            limits = (times[left], times[right])
            require(limits[0] < limits[1], "Bad reference")
            for reader, judged in enumerate(grades, 1):
                label = ("first", "second")[reader-1] if study == 1 else "R"+str(reader)
                pool = {i: Entry(votes.get(i, ""), people[i], times[i], g, p)
                        for i, (g, p) in zip(keys, judged, strict=True)}
                counts[study, label].update(diagnostic(anchors, pool, votes, times, limits))
                counts[study, label]["ties_cross_five"] += int(
                    len(ranks["V"]) > 5 and (ranks["V"][4] in votes) == (ranks["V"][5] in votes)
                    and scores[ranks["V"][4]] == scores[ranks["V"][5]])
                for mode in ("human", "omit", "dual"):
                    variant = endpoint_variant(pool, votes, anchors, mode)
                    result = score_lists(ranks, blocks, variant, limits, anchors.keys())
                    assessments[study, label, mode].append((meta["stratum"], result))
    return assessments, counts


def tables():
    assessed, counts = evaluate()
    diagnostics = [dict(study=s, assessment=r, **values) for (s, r), values in counts.items()]
    summary, paired = [], []
    prior = audit.csv_rows(ROOT / "results/afd_acl_review_round4_20261221/coverage.csv")
    ref = v6.read(v6.RESULTS / "v6_checks.json")
    for (study, reader, mode), data in assessed.items():
        strata, rows = zip(*data)
        n = len(rows)
        require(n == (57 if study == 1 else 55), "Wrong denominator")
        base = dict(study=study, assessment=reader, endpoint_rule=mode, discussions=n)
        for arm in rows[0]:
            scores = {}
            for metric in ("both5", "both10", "two5", "two10", "precision5", "precision10", "ndcg10", "endpoints5"):
                reducer = mean if metric.startswith(("ndcg", "precision")) else sum
                scores[metric] = reducer(r[arm][metric] for r in rows) if metric in rows[0][arm] else ""
            summary.append(dict(**base, method=arm, **scores))
            if mode != "human":
                continue
            if study == 1:
                v = {"first": "historical", "second": "returned"}[reader]
                k = {"W": "V_shuffle"}.get(arm, arm)
                for t in prior:
                    if t["method"] == k and t["version"] == v:
                        for m in ("both5", "both10", "two5", "two10", "ndcg10"):
                            col = m.replace("two", "two_per_phase")
                            if scores[m] != "":
                                check(scores[m], float(t[col]))
            elif arm in ref[reader]["means"]:
                for m, k in (("both5", "b5"), ("both10", "b10"), ("two5", "s5"), ("two10", "s10"),
                             ("precision5", "p5"), ("precision10", "p10"), ("ndcg10", "n10")):
                    if scores[m] != "":
                        check(scores[m], ref[reader]["means"][arm][k]*(n if m.startswith(("both", "two")) else 1))
        pairs = [("V", DP), ("V", "W"), ("V_ends", "V"), ("V_ends", "W"), ("V_opposite", "V"),
                 ("D_votes_ends", DP), ("V_ends", "D_votes_ends"), ("C", "M")]
        if study == 2:
            pairs.extend([("V", "U"), ("ties", "V"), ("full_ends", "V"), ("full_ends", "U"),
                          ("full_ends", "V_ends"), ("full_ends", DP)])
        for a, b in pairs:
            for m in ("both5", "both10", "two5", "two10", "precision5", "ndcg10"):
                if m not in rows[0][a] or m not in rows[0][b] or (mode != "human" and m not in ("both5", "both10")):
                    continue
                diffs = [r[a][m]-r[b][m] for r in rows]
                stats = compare(diffs, strata)
                if {a, b} & {"U", "W", "ties"}:
                    stats.update(wins="", ties="", losses="")
                paired.append(dict(**base, left=a, right=b, metric=m, **stats))
    return {"scores.csv": summary, "paired.csv": paired, "annotation.csv": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create missing aggregates only")
    args = parser.parse_args()
    for name, rows in tables().items():
        audit.export(OUT / name, audit.csv_bytes(rows), args.write)
        print(f"Verified {name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
