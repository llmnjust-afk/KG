"""Rebuild the ACL draft's anonymous plot data and verify its post hoc breakdown.

This reads the existing scores and rankings. It never runs a model or edits a
judgment. With --emit, write LaTeX to stdout. By default compare against the
checked-in plot data and show aggregate diagnostics.
"""
import argparse
from collections import Counter, defaultdict
import json
from math import isclose, log2
from pathlib import Path
from statistics import mean

from audit_afd_endpoint_overlap import PACKET, audit, checked, records

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "paper/afd_acl/plotdata.tex"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_forms():
    a, b = [{r["discussion_id"]: r for r in records(PACKET / f"{name}_discussion_labels.csv")}
            for name in "AB"]
    require(len(a) == 200 and a.keys() == b.keys(), "Unexpected annotation support")
    same = [d for d in a if a[d]["direction"] == b[d]["direction"]]
    both = [d for d in a if a[d]["interval_status"] == b[d]["interval_status"] == "located"]
    fields = ("interval_start_event_id", "interval_end_event_id")
    exact = [d for d in both if all(a[d][k] == b[d][k] for k in fields)]
    require((len(same), len(both), len(exact)) == (172, 45, 36)
            and set(both) <= set(same), "Agreement differs from text")


def source_votes(d, entry, raw, candidates):
    raw.seek(entry["byte_start"])
    lines = raw.read(entry["byte_end"] - entry["byte_start"]).splitlines()
    events = {str(x["id"]): x for x in map(json.loads, lines) if str(x["id"]) in candidates}
    require(events.keys() == candidates and
            all(str(x["conversation_id"]) == d for x in events.values()), "Source mismatch")
    return {k for k, x in events.items() if x["meta"]["type"] == "vote"
            and x["meta"].get("label") in ("keep", "delete")}


def discounted(grades):
    return sum((2**g - 1) / log2(i + 2) for i, g in enumerate(grades))


def membership_change(ranks, q, binary, norm):
    """Partition the existing gain by set difference and changes among retained IDs."""
    def terms(arm):
        return {k: (2**q[k][0] - 1) / (norm * log2(i + 2))
                for i, k in enumerate(ranks[arm])}

    old, new = terms("A"), terms("C")
    entered, left = new.keys() - old.keys(), old.keys() - new.keys()
    shared = old.keys() & new.keys()
    return {
        "new": len(entered),
        "left": len(left),
        "direct_in": sum(q[k][0] == 2 for k in entered),
        "binary_direct_in": sum(q[k][0] == 2 and k in binary for k in entered),
        "direct_out": sum(q[k][0] == 2 for k in left),
        "net": sum(new[k] for k in entered) - sum(old[k] for k in left),
        "retained": sum(new[k] - old[k] for k in shared),
    }


def build():
    audit()  # Check the evidence, judgment and ranking hashes and the endpoint overlap.
    check_forms()
    packet = PACKET
    hashes = json.loads((packet / "commitment.json").read_bytes())["sha256"]
    manifest = json.loads(checked(packet / "coordinator/manifest.json", hashes["coordinator/manifest.json"]))
    selected = {x["discussion_id"]: x for x in manifest["selected"]}
    cases = json.loads(checked(packet / "coordinator/baselines.json", hashes["coordinator/baselines.json"]))
    bge = json.loads((packet / "evidence/bge.json").read_bytes())
    pool = defaultdict(dict)
    for r in records(packet / "pooled_eval/judgments_snapshot.csv"):
        pool[r["discussion_id"]][r["event_id"]] = (int(r["relevance_0_1_2"]), r["phase"])
    stored = {(r["discussion_id"], r["method"]): r
              for r in records(packet / "pooled_eval/per_discussion.csv")}
    counts, positions, membership = Counter(), Counter(), Counter()
    components, totals = defaultdict(list), defaultdict(list)
    primary, fallback, examples = [], [], []
    with (ROOT / "raw/wiki-articles-for-deletion-corpus/utterances.jsonl").open("rb") as raw:
        for d, q in sorted(pool.items()):
            case = cases[d]
            binary = source_votes(d, selected[d], raw, set(case["candidates"]))
            require(len(binary) == selected[d]["n_votes"], "Different vote count")
            counts.update((k in binary, grade) for k, (grade, _) in q.items())
            ideal = sorted((g for g, phase in q.values()), reverse=True)
            ranks = {"A": case["A"], "C": case["C"],
                     "D": case["C"] if case["sustained"] else bge["rankings"][d]}
            scores = {}
            for arm, rank in ranks.items():
                require(len(rank) == min(10, len(case["candidates"])), "Unexpected list length")
                ref = stored[d, arm]
                for cutoff in (5, 10):
                    ids = rank[:cutoff]
                    grades = [q[k][0] for k in ids]
                    direct = {q[k][1] for k in ids if q[k][0] == 2}
                    norm = discounted(ideal[:cutoff])
                    metrics = {"ndcg": discounted(grades) / norm,
                               "before_after_coverage": int({"before", "after"} <= direct),
                               "direct_precision": grades.count(2) / len(ids)}
                    for metric, value in metrics.items():
                        name = f"{metric}_at_{cutoff}"
                        require(isclose(value, float(ref[name]), abs_tol=1e-12), f"{arm} {name}")
                        totals[arm, name].append(value)
                scores[arm] = metrics["ndcg"]
                for flag in (True, False):
                    part = [q[k][0] if (k in binary) == flag else 0 for k in rank]
                    components[arm, flag].append(discounted(part) / norm)
                    positions[arm, flag] += part.count(2)
            change = scores["C"] - scores["A"]
            parts = membership_change(ranks, q, binary, discounted(ideal[:10]))
            require(isclose(parts["net"] + parts["retained"], change, abs_tol=1e-12),
                    "Change in membership and retained terms do not add back to the contrast")
            membership.update(parts)
            if case["original"] != case["sustained"]:
                primary.append(change)
            if not case["sustained"]:
                fallback.append(scores["D"] - scores["C"])
            codes = {"before": "B", "after": "A", "transition": "T", "context": "C",
                     "not_applicable": "N"}
            examples.append((change, [(scores[m], [codes[q[k][1]] for k in ranks[m]]) for m in "AC"]))
    require(len(examples) == 57 and len(primary) == 20 and len(fallback) == 22, "Changed subsets")
    require([membership[k] for k in ("new", "left", "direct_in", "binary_direct_in", "direct_out")]
            == [56, 56, 42, 42, 14], "Different top ten membership")
    require([round(membership[k]/57, 4) for k in ("net", "retained")]
            == [0.0346, 0.0142], "Different breakdown of nDCG by membership")
    require(counts[True, 2] == 380 and counts[False, 2] == 11 and
            sum(counts[True, g] for g in range(3)) == 454, "Changed vote breakdown")
    require((positions["A", True], positions["A", False], positions["C", True],
             positions["C", False]) == (318, 10, 347, 9), "Direct votes differ")
    lines = ["% Generated by scripts/check_afd_acl_paper.py from frozen rankings."]
    for label, changes in [("Detector", primary), ("Fallback", fallback)]:
        values = ",".join(f"{x:.8f}" for x in sorted(changes))
        lines.append(r"\def\changes" + label + "{" + values + "}")
    for name, (_, rows) in (("Gain", max(examples)), ("Loss", min(examples))):
        for arm, (score, phases) in zip(("Base", "Sust"), rows):
            require(set(phases) <= set("ABC") and len(phases) == 10, "New example phases")
            lines.append(r"\def\phase" + name + arm + "{" + ",".join(phases) + "}")
            lines.append(r"\def\score" + name + arm + "{" + f"{score:.4f}" + "}")
    for arm, label in zip("ACD", ["Base", "Sust", "Neural"]):
        values = [mean(components[arm, f]) for f in (True, False)]
        ndcg = mean(totals[arm, "ndcg_at_10"])
        require(isclose(ndcg, sum(values)), "The two terms must add back to nDCG")
        row = [f"{v:.4f}".lstrip("0") for v in [*values, ndcg]]
        lines.append(r"\def\parts" + label + "{" + " & ".join(row) + "}")
    return "\n".join(lines) + "\n", totals, components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="Write plot data to stdout")
    args = parser.parse_args()
    data, totals, parts = build()
    if args.emit:
        print(data, end="")
        return
    require(DATA.read_text(encoding="utf-8") == data, "Plot data differs")
    print("Verified both annotation forms, 57 discussions, 171 lists, cutoffs 5 and 10.")
    for arm in "ACD":
        print(arm, {key: round(mean(x), 6) for (m, key), x in totals.items() if m == arm})
    diff = [mean(parts["C", f]) - mean(parts["A", f]) for f in (True, False)]
    print("C minus A by vote type and total:", *(f"{v:+.8f}" for v in [*diff, sum(diff)]))


if __name__ == "__main__":
    main()
