"""Score frozen AfD pilot rankings against their completed shared relevance pool."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path
from statistics import mean


KEY_COLUMNS = ("discussion_id", "event_id")
GRADE = "relevance_0_1_2"
NOTE = "review_note"
K_VALUES = (5, 10)


def read_csv(content: bytes) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(StringIO(content.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames
    rows = list(reader)
    if not fields or len(set(fields)) != len(fields) or not rows:
        raise ValueError("Expected one CSV header and at least one data row")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("A CSV row does not match the header")
    return fields, rows


def indexed(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    entries = {(row[KEY_COLUMNS[0]], row[KEY_COLUMNS[1]]): row for row in rows}
    if len(entries) != len(rows) or any(not all(key) for key in entries):
        raise ValueError("Empty or repeated discussion/event ID")
    return entries


def checked_grades(original: bytes, judged: bytes) -> dict[str, dict[str, int]]:
    old_header, old_rows = read_csv(original)
    new_header, new_rows = read_csv(judged)
    if old_header != new_header or not {GRADE, NOTE, *KEY_COLUMNS} <= set(old_header):
        raise ValueError("The judged CSV must use the original pool's columns")
    fixed = set(old_header) - {GRADE, NOTE}
    old, new = indexed(old_rows), indexed(new_rows)
    if old.keys() != new.keys():
        raise ValueError("The judged CSV must cover exactly the original pool")
    grades = defaultdict(dict)
    for (did, eid), row in new.items():
        if any(row[field] != old[did, eid][field] for field in fixed):
            raise ValueError(f"Pool metadata or utterance text changed for {did}/{eid}")
        grade = row[GRADE].strip()
        if grade not in {"0", "1", "2"}:
            raise ValueError(f"Missing or invalid relevance grade for {did}/{eid}")
        grades[did][eid] = int(grade)
    return grades


def checked_rankings(
    content: bytes, grades: dict[str, dict[str, int]], methods: set[str]
) -> dict[tuple[str, str], list[str]]:
    _, rows = read_csv(content)
    runs = defaultdict(dict)
    union = defaultdict(set)
    for row in rows:
        did, method, eid = (row[field] for field in ("discussion_id", "method", "event_id"))
        rank = int(row["rank"])
        if eid not in grades.get(did, {}) or method not in methods or rank in runs[did, method]:
            raise ValueError(f"Unexpected or repeated entry in rank list for {did}/{method}/{eid}")
        runs[did, method][rank] = eid
        union[did].add(eid)
    if set(runs) != {(did, method) for did in grades for method in methods}:
        raise ValueError("One or more methods have missing discussions")
    rankings = {}
    for did, case_grades in grades.items():
        if union[did] != case_grades.keys():
            raise ValueError(f"{did}: the grading pool must be the union of the ranked items")
        expected_length = min(max(K_VALUES), len(case_grades))
        for method in methods:
            ranked = runs[did, method]
            if set(ranked) != set(range(1, expected_length + 1)) or len(set(ranked.values())) != len(ranked):
                raise ValueError(f"{did}/{method}: noncontiguous ranks or repeated events")
            rankings[did, method] = [ranked[n] for n in range(1, expected_length + 1)]
    return rankings


def dcg(values: list[int], k: int) -> float:
    return sum((2 ** grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(values[:k], 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--judged", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    judged = args.judged or args.run_dir / "review_pool_judged.csv"
    out = args.out or args.run_dir / "pooled_eval"
    if out.exists():
        parser.error("--out must be a new directory")

    pilot = json.loads((args.run_dir / "metrics.json").read_bytes())
    inputs = {path: path.read_bytes() for path in
              (args.run_dir / "review_pool.csv", judged, args.run_dir / "rankings.csv")}
    grades = checked_grades(inputs[args.run_dir / "review_pool.csv"], inputs[judged])
    methods = list(pilot["scores"])
    rankings = checked_rankings(inputs[args.run_dir / "rankings.csv"], grades, set(methods))
    if len(grades) != pilot["discussions"] or sum(map(len, grades.values())) != pilot["pooled_top_10_events"]:
        raise ValueError("The judged pool does not match the source run counts")

    rows = []
    for d, evidence in grades.items():
        ideal = sorted(evidence.values(), reverse=True)
        ideals = {k: dcg(ideal, k) for k in K_VALUES}
        for method in methods:
            ranked = [evidence[eid] for eid in rankings[d, method]]
            row = {"discussion_id": d, "method": method, "pool_size": len(ideal)}
            for k in K_VALUES:
                row["ndcg_at_" + str(k)] = dcg(ranked, k) / ideals[k] if ideals[k] else None
                row["direct_precision_at_" + str(k)] = ranked[:k].count(2) / len(ranked[:k])
            rows.append(row)
    scores = {}
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        scores[method] = {}
        for metric in (f"{name}_at_{k}" for name in ("ndcg", "direct_precision") for k in K_VALUES):
            values = [row[metric] for row in subset if row[metric] is not None]
            scores[method][metric] = {"mean": mean(values) if values else None, "discussions": len(values)}

    counts = Counter(grade for evidence in grades.values() for grade in evidence.values())
    report = {
        "setup": pilot["setup"], "discussions": len(grades), "judged_pool_size": sum(counts.values()),
        "grade_counts": dict(sorted(counts.items())),
        "gain_function": "2**grade - 1", "averaging": "macro over discussions",
        "scope": "Ideal DCG uses the shared judged top-10 union; events outside this pool are unjudged by this evaluation",
        "source_sha256": {str(path): hashlib.sha256(data).hexdigest() for path, data in inputs.items()},
        "scores": scores,
    }
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (out / "per_discussion.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = ["# AfD given-interval pooled evidence scores", "",
               f"{len(grades)} discussions and {sum(counts.values())} graded events in the shared top-10 pool.", "",
               "| Method | Pooled nDCG@5 | Pooled nDCG@10 | Direct P@5 | Direct P@10 |",
               "|---|---:|---:|---:|---:|"]
    for method, metrics in scores.items():
        columns = [f"{item['mean']:.4f}" if item["mean"] is not None else "n/a" for item in metrics.values()]
        summary.append("| " + " | ".join([method, *columns]) + " |")
    text = "\n".join(summary) + "\n"
    (out / "summary.md").write_text(text)
    print(text, end="")
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
