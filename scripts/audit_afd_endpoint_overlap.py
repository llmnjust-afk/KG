"""Describe interval endpoints in the existing top tens. Nothing is reranked.

Print an aggregate CSV to stdout. The per-discussion denominator stays equal to
the actual original list length, including any reference endpoints.
"""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys


PACKET = Path(__file__).resolve().parents[1] / "data/afd/fallback_holdout_v1"


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected contents in {path}")
    return data


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(packet=PACKET):
    results = packet / "pooled_eval"
    metrics = json.loads((results / "metrics.json").read_bytes())
    evidence = packet / "evidence"
    meta = json.loads(checked(evidence / "manifest.json", metrics["evidence_manifest_sha256"]))
    frozen = packet / "frozen_labels_v1"
    refs = json.loads(checked(frozen / "manifest.json", meta["frozen_sha256"]))
    labels = json.loads(checked(frozen / "located.json", refs["located.json"]))
    commit = json.loads(checked(packet / "commitment.json", refs["inputs/commitment.json"]))
    cases = json.loads(checked(packet / "coordinator/baselines.json", commit["sha256"]["coordinator/baselines.json"]))
    bge = json.loads(checked(evidence / "bge.json", meta["hashes"]["bge.json"]))["rankings"]
    snapshot = results / "judgments_snapshot.csv"
    checked(snapshot, metrics["judgments_sha256"])
    judgments = {(r["discussion_id"], r["event_id"]): r for r in records(snapshot)}
    stored = {(r["discussion_id"], r["method"]): r for r in records(results / "per_discussion.csv")}
    if len(judgments) != metrics["pool"] or len(labels) != metrics["n"]:
        raise ValueError("Unexpected holdout support")
    values = {arm: [] for arm in "ACD"}
    for d, label in labels.items():
        endpoints = {label["interval_start_event_id"], label["interval_end_event_id"]}
        case = cases[d]
        ranks = {"A": case["A"], "C": case["C"], "D": case["C"] if case["sustained"] else bge[d]}
        pool = {event for did, event in judgments if did == d}
        if pool != set().union(*ranks.values()) or not endpoints.issubset(case["candidates"]):
            raise ValueError(f"Bad pool or endpoint IDs in {d}")
        for arm, rank in ranks.items():
            n = len(rank)
            direct = {eid: judgments[d, eid]["phase"] for eid in rank
                      if judgments[d, eid]["relevance_0_1_2"] == "2"}
            rest = [phase for eid, phase in direct.items() if eid not in endpoints]
            both = int({"before", "after"}.issubset(direct.values()))
            ref = stored[d, arm]
            if (len(direct) / n != float(ref["direct_precision_at_10"]) or
                    both != float(ref["before_after_coverage_at_10"])):
                raise ValueError(f"Different original score in {d}/{arm}")
            at_end = len(direct) - len(rest)
            values[arm].append(dict(positions=n, direct=len(direct), endpoint_direct=at_end,
                                    other_direct=len(rest), both=both,
                                    both_outside=int({"before", "after"}.issubset(rest)),
                                    macro_precision=len(direct)/n,
                                    macro_endpoint=at_end/n, macro_other=len(rest)/n))
    out = []
    for arm, rows in values.items():
        totals = {}
        for key in rows[0]:
            numbers = [row[key] for row in rows]
            totals[key] = round(mean(numbers), 10) if key.startswith("macro_") else sum(numbers)
        out.append(dict(arm=arm, discussions=len(rows), **totals))
    return out


if __name__ == "__main__":
    table = audit()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
