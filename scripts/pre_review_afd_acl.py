"""Post hoc ACL pre-review checks. Never alter the archived ranks or judgments.

The default checks the versioned aggregate tables. Use --out with a *new*
directory to materialize them. The run is offline and loads no neural models.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np

from audit_afd_endpoint_overlap import PACKET, audit, checked, records
from check_afd_acl_paper import check_forms, discounted, require

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/afd_acl_pre_review_20261220"
METRICS = ("ndcg_at_10", "direct_precision_at_10", "before_after_coverage_at_10",
           "ndcg_at_5", "direct_precision_at_5", "before_after_coverage_at_5")
PAIRS = (("C", "A"), ("D", "C"), ("A_votes", "A"), ("C_votes", "C"),
         ("C", "A_votes"), ("C_votes", "A_votes"), ("D_votes", "C_votes"),
         ("C", "A_fallback_votes"), ("C_fallback_votes", "A_fallback_votes"),
         ("D", "A_votes"))


def put_votes_first(ranking, binary):
    """Stable partition. The relative order within each class is unchanged."""
    return sorted(ranking, key=lambda e: e not in binary)


def ideal(grades):
    return discounted(sorted(grades, reverse=True)[:10])


def fixed_list_bounds(numerator, known, unseen):
    """All candidates eligible, observed top tens fixed, missing grades in 0..2."""
    low_z = ideal(known)
    high_z = ideal([*known, *([2] * unseen)])
    return sorted((numerator / low_z, numerator / high_z))


def new_list_bounds(current, proposed, grade):
    """Sharp bounds on current minus proposed using their expanded judgment pool.

    A proposed top ten can add unseen contributions. For each possible grade
    histogram, the shared ideal denominator is known. Sorting the new grades
    in each direction on just the unknown ranks gives both DCG extrema.
    """
    require(len(set(proposed)) == len(proposed) == len(current) <= 10, "Invalid proposed list")
    numerator = discounted([grade[k] for k in current])
    missing = [k for k in proposed if k not in grade]
    u = len(missing)
    gaps = []
    for high in range(u + 1):
        for middle in range(u - high + 1):
            added = [2] * high + [1] * middle + [0] * (u - high - middle)
            denom = ideal([*grade.values(), *added])
            for order in (added, reversed(added)):
                known = {**grade, **dict(zip(missing, order))}
                gaps.append((numerator - discounted([known[k] for k in proposed])) / denom)
    return min(gaps), max(gaps)


def evaluate(rank, grade, phase):
    values = []
    for cutoff in (10, 5):
        keys = rank[:cutoff]
        z = discounted(sorted(grade.values(), reverse=True)[:cutoff])
        hits = [phase[k] for k in keys if grade[k] == 2]
        values.extend((discounted([grade[k] for k in keys]) / z, len(hits) / len(keys),
                       int({"before", "after"} <= set(hits))))
    return values


def paired(delta, groups):
    """Same discussion-level paired resampling as the test, independently implemented."""
    rng = np.random.default_rng(13)
    draws = np.zeros(10000)
    for s in sorted(set(groups.values())):
        block = np.asarray([delta[d] for d in sorted(groups) if groups[d] == s])
        draws += rng.choice(block, size=(len(draws), len(block))).sum(axis=1)
    lo, hi = np.quantile(draws / len(delta), (0.025, 0.975))
    wins = sum(v > 1e-12 for v in delta.values())
    losses = sum(v < -1e-12 for v in delta.values())
    return [mean(delta.values()), float(lo), float(hi), wins, len(delta) - wins - losses, losses]


def controls(d, meta, source_rows, binary, case, cfg):
    from eval_afd_fallback import anchored
    from eval_afd_formal import build_corpus
    from kgor.methods.base import BM25

    corpus, query = build_corpus(d, meta["article_title"], source_rows)
    text = {e.event_id: e.text for e in corpus.events}
    raw = BM25(text).scores(query.text)
    scores = dict(zip(text, raw / raw.max() if raw.max() > 0 else raw))
    lex = sorted(text, key=lambda e: (-scores[e], e))
    first = put_votes_first(lex, binary)
    for arm, stamp in (("A", case["original"]), ("C", case["sustained"])):
        original = (anchored(corpus, query, cfg, datetime.fromisoformat(stamp.replace("Z", "+00:00")))
                    if stamp else lex[:10])
        require(original == case[arm], f"Failed to reconstruct {arm}")
    # The discussion midpoint uses only visible times, never the annotation interval.
    midpoint = query.window_start + (query.window_end - query.window_start) / 2
    sustained = case["sustained"]
    return {"lexical": lex[:10], "vote_then_lexical": first[:10],
            "gate_without_time": (first if sustained else lex)[:10],
            "gate_midpoint": anchored(corpus, query, cfg, midpoint) if sustained else lex[:10]}


def read_case(fp, meta, candidates):
    fp.seek(meta["byte_start"])
    lines = fp.read(meta["byte_end"] - meta["byte_start"]).splitlines()
    rows = [x for x in map(json.loads, lines) if str(x["id"]) in candidates]
    require({str(x["id"]) for x in rows} == candidates and len(rows) == len(candidates),
            "Raw candidate IDs differ")
    binary = {str(x["id"]) for x in rows if x["meta"]["type"] == "vote"
              and x["meta"].get("label") in ("keep", "delete")}
    require(len(binary) == meta["n_votes"], "Vote count mismatch")
    return rows, binary


def as_csv(items):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(items[0]), lineterminator="\n")
    writer.writeheader()
    for row in items:
        writer.writerow({k: round(x, 9) if isinstance(x, float) else x for k, x in row.items()})
    return out.getvalue().encode("utf-8-sig")


def collect():
    from kgor.config import Config

    audit()
    check_forms()
    official = json.loads((PACKET / "pooled_eval/metrics.json").read_bytes())
    plan = json.loads(checked(PACKET / "coordinator/plan.json", official["plan_sha256"]))
    config, = [name for name in plan["input_sha256"] if name.endswith("/effective_config.json")]
    cfg = Config(json.loads(checked(ROOT / config, plan["input_sha256"][config])))
    hashes = json.loads((PACKET / "commitment.json").read_bytes())["sha256"]
    manifest = json.loads(checked(PACKET / "coordinator/manifest.json", hashes["coordinator/manifest.json"]))
    meta = {r["discussion_id"]: r for r in manifest["selected"]}
    cases = json.loads(checked(PACKET / "coordinator/baselines.json", hashes["coordinator/baselines.json"]))
    neural = json.loads((PACKET / "evidence/bge.json").read_bytes())["rankings"]
    pools = defaultdict(dict)
    for r in records(PACKET / "pooled_eval/judgments_snapshot.csv"):
        require(r["human_confirmation_status"] == "confirmed", "Unconfirmed record")
        pools[r["discussion_id"]][r["event_id"]] = r
    require(len(pools) == 57 and sum(map(len, pools.values())) == 668, "Unexpected packet")
    archived = {(r["discussion_id"], r["method"]): r
                for r in records(PACKET / "pooled_eval/per_discussion.csv")}
    groups = {d: meta[d]["stratum"] for d in pools}
    table, changed, limits, extra = defaultdict(dict), Counter(), defaultdict(list), defaultdict(set)
    mix = Counter()
    filename = "raw/wiki-articles-for-deletion-corpus/utterances.jsonl"
    with (ROOT / filename).open("rb") as f:
        digest = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
        require(digest.hexdigest() == plan["input_sha256"][filename], "Source corpus changed")
        for d, pool in sorted(pools.items()):
            c = cases[d]
            candidates = set(c["candidates"])
            rows, binary = read_case(f, meta[d], candidates)
            grade = {k: int(r["relevance_0_1_2"]) for k, r in pool.items()}
            phase = {k: r["phase"] for k, r in pool.items()}
            mix.update((k in binary, grade[k] == 2) for k in grade)
            ranks = {"A": c["A"], "C": c["C"], "D": c["C"] if c["sustained"] else neural[d]}
            require(set().union(*ranks.values()) == set(pool), "Judgment pool mismatch")
            proposed = controls(d, meta[d], rows, binary, c, cfg)
            for name, r in ranks.items():
                require(len(r) == len(set(r)) == min(len(rows), 10), "Unexpected ranking")
                values = evaluate(r, grade, phase)
                require(all(isclose(x, float(archived[d, name][m]), abs_tol=1e-12)
                            for x, m in zip(values, METRICS)), "Archived result differs")
                table[name][d] = values
                moved = put_votes_first(r, binary)
                changed[name + "_votes"] += int(moved != r)
                updated = evaluate(moved, grade, phase)
                require(updated[1:3] == values[1:3], "Stable partition changed the top-ten set")
                table[name + "_votes"][d] = updated
                abstain = not c["original" if name == "A" else "sustained"]
                changed[name + "_fallback_votes"] += int(abstain and moved != r)
                table[name + "_fallback_votes"][d] = updated if abstain else values
            for left, right in (("C", "A"), ("D", "C")):
                numerator = (discounted([grade[e] for e in ranks[left]])
                             - discounted([grade[e] for e in ranks[right]]))
                u = len(candidates) - len(pool)
                bounds = fixed_list_bounds(numerator, list(grade.values()), u)
                limits[f"{left}-{right}_full_IDCG"].append((u, *bounds))
            for name, r in proposed.items():
                missing = set(r) - set(pool)
                extra[name].update((d, e) for e in missing)
                limits[f"C-{name}"].append((len(missing), *new_list_bounds(ranks["C"], r, grade)))
    return official, table, groups, changed, limits, extra, mix


def outputs():
    official, table, groups, changed, limits, extra, mix = collect()
    scores, pairs, bounds, work = [], [], [], []
    for arm in sorted(table):
        fields = {m: mean(x[i] for x in table[arm].values()) for i, m in enumerate(METRICS)}
        scores.append(dict(arm=arm, n=len(groups), reordered=changed[arm], **fields))
    for left, right in PAIRS:
        for i, metric in enumerate(METRICS[:3]):
            diffs = {d: table[left][d][i] - table[right][d][i] for d in groups}
            avg, lo, hi, win, tie, loss = paired(diffs, groups)
            key = left + "-" + right
            if key in official["comparisons"]:
                ref = official["comparisons"][key][metric]
                require(all(isclose(a, ref[k], abs_tol=1e-12) for a, k in
                            zip((avg, lo, hi), ("mean_difference", "ci_95_lower", "ci_95_upper"))),
                        "Paired analysis differs from official results")
            pairs.append(dict(left=left, right=right, metric=metric, delta=avg, low95=lo,
                              high95=hi, wins=win, ties=tie, losses=loss))
    for label, cases in limits.items():
        missing, low, high = zip(*cases)
        bounds.append(dict(contrast=label, n=len(cases), missing=sum(missing),
                           affected=sum(x > 0 for x in missing), lower=mean(low), upper=mean(high)))
    targeted = extra["gate_midpoint"] | extra["vote_then_lexical"]
    for label, items in [*extra.items(), ("midpoint_and_all_votes_first", targeted),
                         ("union", set().union(*extra.values()))]:
        work.append(dict(control=label, new_items=len(items), discussions=len({d for d, k in items})))
    counts = [dict(binary_vote=int(flag), direct=mix[flag, True], other=mix[flag, False])
              for flag in (True, False)]
    return {k + ".csv": as_csv(v) for k, v in dict(scores=scores, paired=pairs,
            bounds=bounds, workload=work, evidence=counts).items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="Create a new directory. Default checks existing tables.")
    args = p.parse_args()
    tables = outputs()
    if args.out:
        args.out.mkdir(exist_ok=False)
        for filename, content in tables.items():
            (args.out / filename).write_bytes(content)
        print("Created", args.out)
    else:
        for filename, content in tables.items():
            require((OUT / filename).read_bytes() == content, f"{filename} differs")
        print("Verified five pre-review tables, original rankings and paired intervals.")
