"""Post hoc reviewer checks on frozen AfD v4 lists. No retrieval or annotation.

The only reorderings repeat Table 4 within previously returned lists. We score
them in Table 5's expanded pool. Output contains aggregate statistics only.
Default mode verifies exports. --write creates missing files without replacing any.
"""
import argparse
import io
import json
from statistics import mean
from zipfile import ZipFile

import check_afd_acl_v3 as audit
from reproduce_afd_acl_v2 import check, compare, dcg, require
from reproduce_afd_controls import measure
from reproduce_afd_review import compute

SOURCE = audit.DATA / "acl_replication_v4/afd_acl_scores_v4.zip"
DIGEST = "e0d59379cf3fa33b2cb4db761c0dd555cb230218dfbe158873d356be7a1a0596"
OUT = audit.ROOT / "results/afd_acl_review_round3_20261221"
ND = "ndcg_at_10"
COVER = {k: f"before_after_coverage_at_{k}" for k in (5, 10)}
PAIRS = ("V-C", "C-M", "C_votes-C", "V-C_votes", "V-D_votes")


def select_items(case, extra, record, use_second_original, use_second_added):
    """Combine existing assessments batch by batch, preserving every vote flag."""
    old = case["items"] + extra["items"]
    new = [[g, phase, x[2]] for x, (g, phase) in zip(old, record["returned"], strict=True)]
    split = len(case["items"])
    return (new if use_second_original else old)[:split] + (new if use_second_added else old)[split:]


def reorder(order, items):
    """Stable vote partition in a fixed list, using the ideal of the expanded pool."""
    top = [items[i] for i in sorted(order, key=lambda i: -items[i][2])]
    ideal = sorted((g for g, _, _ in items), reverse=True)[:len(top)]
    result = {ND: dcg([g for g, _, _ in top]) / dcg(ideal)}
    for k, metric in COVER.items():
        result[metric] = int({"A", "B"} <= {p for g, p, _ in top[:k] if g == 2})
    return result


def summarize(version, group, rows, scores, pairs):
    common = dict(version=version, group=group, n=len(rows))
    for method in rows[0]:
        scores.append(dict(**common, method=method, ndcg10=mean(r[method][ND] for r in rows),
                           both5=sum(r[method][COVER[5]] for r in rows),
                           both10=sum(r[method][COVER[10]] for r in rows)))
    for pair in PAIRS:
        x, y = pair.split("-")
        entry = dict(**common, pair=pair, ndcg10_delta=mean(r[x][ND]-r[y][ND] for r in rows))
        for k, key in COVER.items():
            differences = [r[x][key]-r[y][key] for r in rows]
            entry[f"both{k}_gained"] = differences.count(1)
            entry[f"both{k}_lost"] = differences.count(-1)
        pairs.append(entry)


def calculate(cases, extras, labels, reference):
    require(len(cases) == len(extras) == len(labels) == 57, "Unmatched discussions")
    strata = [c["stratum"] for c in cases]
    gates = [e["returns_time"] for e in extras]
    scores, pairs, mixtures, composition = [], [], [], []
    for a, b, version in ((0, 0, "historical"), (1, 0, "replace_original"),
                          (0, 1, "replace_added"), (1, 1, "returned")):
        rows, pooled, retrieved = [], [], {"C": [], "V": []}
        for c, e, record in zip(cases, extras, labels, strict=True):
            items = select_items(c, e, record, a, b)
            n = len(c["items"])
            values = measure(dict(c, items=items[:n]), dict(e, items=items[n:]))
            for method in ("C", "D"):
                moved = reorder(c["rankings"][method], items)
                require(moved[COVER[10]] == values[method][COVER[10]], "Changed top-ten coverage")
                values[method + "_votes"] = moved
            rows.append(values)
            pooled.extend(items)
            for method, ranks in (("C", c), ("V", e)):
                retrieved[method].extend(items[i] for i in ranks["rankings"][method])
        for pair in PAIRS if a == b else ("V-C", "C-M"):
            x, y = pair.split("-")
            estimate = compare([r[x][ND] - r[y][ND] for r in rows], strata)
            if a == b and pair in ("V-C", "C-M"):
                check(estimate, reference["contrasts"][version][pair])
            mixtures.append(dict(version=version, pair=pair, **estimate))
        if a != b:
            continue
        for method, original in reference["means"][version].items():
            check(mean(r[method][ND] for r in rows), original[ND])
        for group, gate in (("all", None), ("time", 1), ("abstain", 0)):
            subset = [row for row, h in zip(rows, gates) if gate is None or h == gate]
            summarize(version, group, subset, scores, pairs)
        for source, items in {"pool": pooled, **retrieved}.items():
            for flag in (1, 0):
                grades = [g for g, _, vote in items if vote == flag]
                composition.append(dict(version=version, source=source, binary_vote=flag,
                                        items=len(grades), direct=grades.count(2)))
    return {"scores": scores, "contrasts": pairs, "sensitivity": mixtures, "evidence": composition}


def receipt_sensitivity(cases, extras, labels, expected):
    """Compare the submitted first grades with the approved ones, holding returns fixed."""
    _, lock, approved = audit.approved()
    original = audit.PREVIOUS / "evidence/review_import_audit/original/review_pool_judged(3).csv"
    added = audit.STUDY / "review/review_pool_judged(4).csv"
    audit.checked(original, "f5a5b6ba2917fecb62d7f006e53f397c2d3a24d54b0477690d7bd91552c9e124")
    audit.checked(added, "26490c4c657b36bbcbe7b9fac2081566a3649bd270d92e43d5fd37c997d6fe09")
    first, supplement = audit.csv_rows(original), audit.csv_rows(added)
    rows = {(r["discussion_id"], r["event_id"]): r for r in first + supplement}
    require((len(first), len(supplement)) == (668, 178) and rows.keys() == approved.keys(),
            "Receipts do not match the approved pool")
    # extract verifies original grades, phases, source texts and archived ranks.
    before, _ = audit.extract(lock, rows, cases)
    require(audit.extract(lock, approved, cases)[0] == extras, "Approved supplement differs")
    changes = [(x[0], y[0]) for a, b in zip(before, extras, strict=True)
               for x, y in zip(a["items"], b["items"], strict=True) if x != y]
    require(sorted(changes) == [(2, 0), (2, 1)], "Unexpected supplement edits")
    raw, _ = compute(cases, before, labels)
    check(raw["agreement"]["original"], expected["agreement"]["original"])
    output = []
    for name, result in (("as_received", raw), ("approved", expected)):
        block = result["agreement"]["supplement"]
        kappa = block["estimates"]["linear_weighted_kappa"]
        matches = sum(block["grade_counts"][g][g] for g in range(3))
        for pair, stats in result["pools"]["expanded"]["contrasts"]["historical"].items():
            output.append(dict(first_round=name, added_matches=matches, added_n=block["items"],
                               weighted_kappa=kappa["estimate"], kappa_low95=kappa["ci_95_lower"],
                               kappa_high95=kappa["ci_95_upper"], pair=pair, **stats))
    return sorted(output, key=lambda r: (r["first_round"], r["pair"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check-receipts", action="store_true",
                        help="Also check pre-approval grades against local receipts and corpus")
    args = parser.parse_args()
    with ZipFile(io.BytesIO(audit.checked(SOURCE, DIGEST))) as z:
        cases, extras, labels, expected = (json.loads(z.read(name + ".json"))
                                            for name in ("cases", "extras", "followup", "followup_expected"))
    results = calculate(cases, extras, labels, expected["pools"]["expanded"])
    if args.check_receipts:
        results["first_returns"] = receipt_sensitivity(cases, extras, labels, expected)
    for name, rows in results.items():
        audit.export(OUT / (name + ".csv"), audit.csv_bytes(rows), args.write)
    print(f"Verified both complete rounds, two batch substitutions and {len(results)} aggregate tables.")


if __name__ == "__main__":
    main()
