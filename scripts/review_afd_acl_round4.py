"""Fourth internal review of the AfD draft. All outputs are post hoc aggregates.

Read the archived lists and the two human assessments. No changes to the
official retrieval results. --write creates missing exports without replacing them.
"""
import argparse
from collections import Counter
from datetime import datetime
import io
import json
from math import comb, log2
from statistics import mean
from typing import NamedTuple
from zipfile import ZipFile

import build_afd_formal_annotation as sampling
import check_afd_acl_v3 as audit
import check_afd_acl_v5 as v5
from reproduce_afd_acl_v2 import check, compare, dcg, require

OUT = audit.ROOT / "results/afd_acl_review_round4_20261221"
SCORES = "a44e7d94cbf88073ad6d4e6c1fb8da6a6ce792ff0881fb95a2b2af12dcf019cb"
MANIFEST = "aca8bcc0d754ead56853cb057e2a909d75a117c50b0d5a8f383029d1a7b1b131"
INTERVALS = "8dcb1091682cbd163b13abc642a032c4e59bf3930fd5e1ec349885fcecbaaaa6"
ORDERED = ("C_votes", "D_votes", "V")


class Entry(NamedTuple):
    label: str
    speaker: str
    time: float
    grade: int
    phase: str


def outcomes(top, left, right):
    early = [x for x in top if x.grade == 2 and x.phase == "B"]
    late = [x for x in top if x.grade == 2 and x.phase == "A"]
    old = {x.speaker for x in early if x.speaker and x.time <= left}
    new = {x.speaker for x in late if x.speaker and x.time >= right}
    return dict(both=int(bool(early and late)),
                timed_pair=int(bool(old and new) and len(old | new) >= 2),
                two_per_phase=int(min(len(old), len(new)) >= 2))


def promote_opposite(ranking):
    """Only parsed labels are visible. Keep the first result and all other relative order."""
    if not ranking or not ranking[0].label:
        return list(ranking)
    for i, entry in enumerate(ranking[1:], 1):
        if entry.label and entry.label != ranking[0].label:
            return [ranking[0], entry, *ranking[1:i], *ranking[i+1:]]
    return list(ranking)


def expected_both(blocks):
    """Each tuple gives population, sample size, direct earlier and direct later counts."""
    none_b = none_a = neither = 1.
    for n, k, b, a in blocks:
        require(0 <= k <= n and min(a, b) >= 0 and a + b <= n, "Bad block counts")
        denominator = comb(n, k)
        none_b *= comb(n-b, k) / denominator
        none_a *= comb(n-a, k) / denominator
        neither *= comb(n-a-b, k) / denominator
    return 1 - none_b - none_a + neither


def groups(entries, k, missing_votes=0, missing_others=0):
    """Split by binary vote status, taking votes before other contributions."""
    result = []
    for flag, unknown in ((True, missing_votes), (False, missing_others)):
        group = [x for x in entries if bool(x.label) == flag]
        direct = Counter(x.phase for x in group if x.grade == 2)
        n = len(group) + unknown
        take = min(k, n)
        result.append((n, take, direct["B"], direct["A"], unknown))
        k -= take
    return result


def coverage_bounds(blocks):
    """No missing direct evidence minimizes coverage. Optimize phase assignments for the upper bound."""
    base = [s[:4] for s in blocks]
    low = expected_both(base)
    active = [i for i, (_, k, _, _, missing) in enumerate(blocks) if k and missing]
    if not active:
        return low, low
    require(len(active) == 1, "A fully judged vote-first top ten leaves at most one active missing group")
    i = active[0]
    n, k, b, a, missing = blocks[i]
    high = low
    for earlier in range(missing + 1):
        base[i] = n, k, b + earlier, a + missing - earlier
        high = max(high, expected_both(base))
    return low, high


def expected_dcg(entries, missing_flag=None, grades=()):
    """Expected discounted gain under uniform permutations within each block."""
    offset, result = 0, 0.
    for flag in (True, False):
        values = [x.grade for x in entries if bool(x.label) == flag]
        if missing_flag == flag:
            values.extend(grades)
        if values and offset < 10:
            stop = min(offset + len(values), 10)
            gain = mean(2**g - 1 for g in values)
            result += gain * sum(1 / log2(i+2) for i in range(offset, stop))
            offset = stop
    return result


def gap_bounds(votes_first, pool, flag, missing):
    """Same denominator for V and expected random order in each completed union."""
    numerator = dcg([x.grade for x in votes_first])
    known = [x.grade for x in pool]
    bounds = []
    for two in range(missing+1):
        for one in range(missing-two+1):
            grades = [2]*two + [1]*one + [0]*(missing-two-one)
            ideal = dcg(sorted(known + grades, reverse=True)[:10])
            bounds.append((numerator - expected_dcg(pool, flag, grades)) / ideal)
    return min(bounds), max(bounds)


def inputs():
    _, lock, _ = audit.approved()
    with ZipFile(io.BytesIO(audit.checked(v5.PRIVATE, SCORES))) as z:
        cases, extras, labels, ref = [json.loads(z.read(k+".json"))
                                      for k in ("cases", "extras", "followup", "v5_expected")]
    info = json.loads(audit.checked(audit.PREVIOUS/"coordinator/manifest.json", MANIFEST))
    intervals = json.loads(audit.checked(audit.PREVIOUS/"frozen_labels_v1/located.json", INTERVALS))
    by_id = {r["discussion_id"]: r for r in info["selected"]}
    require(intervals.keys() == lock["rankings"].keys(), "Changed test subset")
    with (audit.ROOT/sampling.RAW).open("rb") as raw:
        for d, c, e, lab in zip(sorted(intervals), cases, extras, labels, strict=True):
            row = by_id[d]
            raw.seek(row["byte_start"])
            segment = raw.read(row["byte_end"]-row["byte_start"])
            meta = {}
            for x in map(json.loads, segment.splitlines()):
                if not sampling.usable(x):
                    continue
                require(str(x["conversation_id"]) == d, "Wrong discussion")
                vote = x["meta"].get("label") if x["meta"]["type"] == "vote" else None
                speaker = x.get("speaker") or ""
                if speaker.strip().casefold() in {"", "anon", "[deleted]"}:
                    speaker = ""
                meta[str(x["id"])] = (vote if vote in ("keep", "delete") else "", speaker, x["timestamp"])
            require(len(meta) == c["candidates"] == row["n_events"] and
                    sum(bool(m[0]) for m in meta.values()) == row["n_votes"], "Wrong candidate support")
            pos = {}
            ranks = c["rankings"] | e["rankings"]
            for method in "ACDMV":
                indexes = [pos.setdefault(key, len(pos)) for key in lock["rankings"][d][method]]
                require(indexes == ranks[method], "Changed order or item alignment")
            known = [meta[i] for i in pos]
            first = c["items"] + e["items"]
            require([bool(x[0]) for x in known] == [bool(x[2]) for x in first], "Vote flags changed")
            lo, hi = (meta[intervals[d]["interval_"+key+"_event_id"]][2] for key in ("start", "end"))
            require(lo < hi and all(datetime.fromisoformat(intervals[d][k+"_utc"].replace("Z", "+00:00")).timestamp() == t
                                    for k, t in (("start", lo), ("end", hi))), "Reference timestamp mismatch")
            unknown = Counter(bool(v[0]) for i, v in meta.items() if i not in pos)
            for version, grades in (("historical", first), ("returned", lab["returned"])):
                pool = [Entry(*features, g, p) for features, (g, p, *_) in zip(known, grades, strict=True)]
                yield version, c["stratum"], ranks, pool, unknown, lo, hi, ref[version]["scores"]["all"]


def evaluate(ranks, pool, unknown, left, right):
    lists = {name: [pool[i] for i in order] for name, order in ranks.items()}
    for method in "CD":
        lists[method+"_votes"] = sorted(lists[method], key=lambda x: not x.label)
    scores = {}
    ideal = dcg(sorted((e.grade for e in pool), reverse=True)[:10])
    for method in ORDERED:
        lists[method+"_opposite"] = promote_opposite(lists[method])
    for method, entries in lists.items():
        cur = dict(ndcg10=dcg([e.grade for e in entries])/ideal)
        for k in (2, 5, 10):
            cur.update({name+str(k): val for name, val in outcomes(entries[:k], left, right).items()})
        scores[method] = cur
        if method in ORDERED:
            require(entries == sorted(entries, key=lambda x: not x.label), "Unexpected vote order")
            shuffle = dict(ndcg10=expected_dcg(entries)/ideal)
            for k in (2, 5, 10):
                low, high = coverage_bounds(groups(entries, k))
                check(low, high)
                shuffle["both"+str(k)] = low
            check(shuffle["both10"], cur["both10"])
            scores[method+"_shuffle"] = shuffle
    for method in ORDERED:
        check(scores[method]["both10"], scores[method+"_opposite"]["both10"])
    scores["pool"] = outcomes(pool, left, right)
    support = {}
    for k in (5, 10):
        blocks = groups(pool, k, unknown[True], unknown[False])
        low, high = coverage_bounds(blocks)
        missing = [u if take else 0 for n, take, b, a, u in blocks]
        require(not all(missing), "Unjudged votes and other items both needed")
        support[k] = dict(votes=missing[0], others=missing[1], discussions=int(any(missing)),
                          low_both=low, high_both=high)
        if k == 10:
            low, high = gap_bounds(lists["V"], pool, bool(missing[0]), sum(missing))
            support[k].update(low_gap=low, high_gap=high)
    return scores, support


def aggregate():
    by_version = {"historical": [], "returned": []}
    for version, stratum, ranks, pool, missing, left, right, ref in inputs():
        scores, support = evaluate(ranks, pool, missing, left, right)
        by_version[version].append((stratum, scores, support, ref))
    means, paired, bounds, ceiling = [], [], [], []
    for version, group in by_version.items():
        strata, rows, support, ref = zip(*group)
        require(len(rows) == 57, "Expected 57 discussions")
        for method, metrics in rows[0].items():
            summary = {key: (mean if key == "ndcg10" else sum)(r[method][key] for r in rows)
                       for key in metrics}
            if method == "pool":
                ceiling.append(dict(version=version, **summary))
                continue
            if method in ref[0]:
                check({key: summary[key] for key in ref[0][method]}, ref[0][method])
            means.append(dict(version=version, method=method, **{
                k: summary.get(k, "") for k in rows[0]["V"]}))
        pairs = [("V", x) for x in ("C", "C_votes", "D_votes")]
        for name in ORDERED:
            pairs.extend([(name, name+"_shuffle"), (name+"_opposite", name)])
        for a, b in pairs:
            for metric in ("ndcg10", "both2", "both5", "both10", "two_per_phase5", "two_per_phase10"):
                if metric not in rows[0][b]:
                    continue
                result = compare([r[a][metric]-r[b][metric] for r in rows], strata)
                if b.endswith("_shuffle"):
                    for key in ("wins", "ties", "losses"):
                        result[key] = ""
                paired.append(dict(version=version, left=a, right=b, metric=metric, **result))
        for k in (5, 10):
            row = {name: (mean if name.endswith("_gap") else sum)(r[k][name] for r in support)
                   for name in support[0][k]}
            row.setdefault("low_gap", "")
            row.setdefault("high_gap", "")
            bounds.append(dict(version=version, k=k, **row))
    return dict(coverage=means, pairs=paired, full_discussion=bounds, pool_support=ceiling)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, rows in aggregate().items():
        audit.export(OUT / (name+".csv"), audit.csv_bytes(rows), args.write)
    print("Verified two assessments, 57 discussions and the published scores for all seven lists.")
