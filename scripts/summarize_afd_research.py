"""Build aggregate tables from the completed AfD studies without running models.

From the checkout, run with --check to verify the published tables, or use
--out NEW_DIRECTORY to export a separate copy. Requires the local data and cache.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, CACHE = ROOT / "data/afd", ROOT / "cache"
PUBLISHED = ROOT / "results/afd_research_20261220"
FORMAL = DATA / "formal_test_v1"
HOLDOUT = DATA / "fallback_holdout_v1"
TIME = {
    DATA / "time_holdout_v1": CACHE / "afd_time_holdout_v1.BaR0y8/results",
    DATA / "time_holdout_v2": CACHE / "afd_time_holdout_v2.OObAXH/results",
}
RANKING = {
    "formal_6": CACHE / "afd_formal_v1.r3zDsK/results",
    "mechanism_10": CACHE / "afd_graph_mechanism.8cYK3X/results",
    "neural_12": CACHE / "afd_neural.9apfhx/results",
    "fallback_exploration": CACHE / "afd_fallback.0la2ufgx",
    "fallback_holdout": HOLDOUT,
}
METRICS = ("ndcg_at_10", "direct_precision_at_10", "before_after_coverage_at_10")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(path, digest):
    require(sha256(path.read_bytes()).hexdigest() == digest, f"Digest mismatch in {path}")


def csv_bytes(records):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode("utf-8-sig")


def cohorts():
    summaries, strata, ids, titles = [], {}, set(), set()
    for packet in (FORMAL, *TIME, HOLDOUT):
        frozen = packet / "frozen_labels_v1"
        manifest = read(frozen / "manifest.json")
        labels = frozen / "discussion_labels.csv"
        if packet == FORMAL:
            verify(labels, manifest["output_sha256"][labels.name])
            source = frozen / "inputs/data/afd/formal_test_v1"
            selection = source / "coordinator_manifest.json"
            verify(selection, manifest["output_sha256"][selection.relative_to(frozen).as_posix()])
            ab = [source / f"for_{r}/{r}_discussion_labels.csv" for r in "AB"]
        else:
            verify(labels, manifest["labels_sha256"] if packet in TIME else manifest[labels.name])
            selection = packet / "coordinator/manifest.json"
            if packet in TIME:
                archive = read(TIME[packet] / "manifest.json")
                verify(selection, archive.get("prediction_manifest_sha256") or archive["sample_manifest_sha256"])
            else:
                verify(packet / "commitment.json", manifest["inputs/commitment.json"])
                verify(selection, read(packet / "commitment.json")["sha256"]["coordinator/manifest.json"])
            ab = [frozen / f"inputs/{r}_discussion_labels.csv" for r in "AB"]
        for path in ab:
            rel = path.relative_to(frozen).as_posix()
            if packet == FORMAL:
                expected = manifest["output_sha256"][rel]
            elif packet in TIME:
                expected = manifest["input_sha256"][path.name]
            else:
                expected = manifest[rel]
            verify(path, expected)
        sample = read(selection)["selected"]
        by_id = {r["discussion_id"]: r for r in sample}
        names = {r["normalized_title"] for r in sample}
        records = rows(labels)
        require(len(sample) == len(records) == len(by_id) == len(names) == 200, packet.name)
        require({r["discussion_id"] for r in records} == by_id.keys(), "Label support")
        require(ids.isdisjoint(by_id) and titles.isdisjoint(names), "Repeated discussion or title")
        ids.update(by_id)
        titles.update(names)
        left, right = ({r["discussion_id"]: r["direction"] for r in rows(path)} for path in ab)
        require(left.keys() == right.keys() == by_id.keys(), "A/B support")
        n = len(sample)
        agreed = sum(left[d] == right[d] for d in by_id)
        a, b = Counter(left.values()), Counter(right.values())
        chance = sum(a[k] * b[k] for k in a) / n**2
        eligible = [r for r in records if r["direction"] != "insufficient" and r["cross_round_record"] != "1"]
        located = {r["discussion_id"] for r in eligible if r["interval_status"] == "located"}
        strata[packet] = {d: by_id[d]["stratum"] for d in sorted(located)}
        summaries.append(dict(dataset=packet.name, discussions=n, events=sum(s["n_events"] for s in sample),
                              eligible_direction=len(eligible), located=len(located),
                              uncertain=sum(r["interval_status"] == "uncertain" for r in eligible),
                              no_clear_flip=sum(r["direction"] == "no_clear_flip" for r in eligible),
                              direction_agreed=agreed, direction_kappa=round((agreed/n-chance)/(1-chance), 6)))
    return summaries, strata


def time_checks(strata):
    for packet, run in TIME.items():
        archive = read(run / "manifest.json")
        verify(packet / "frozen_labels_v1/manifest.json", archive["label_manifest_sha256"])
        for name in ("metrics.json", "per_discussion.csv"):
            verify(run / name, archive["output_sha256"][name])
        metrics = read(run / "metrics.json")
        selected = [r for r in rows(run / "per_discussion.csv") if r["eval_time"] == "1"]
        require({r["discussion_id"] for r in selected} == strata[packet].keys(), packet.name)
        for method, score in metrics["methods"].items():
            outcomes = Counter(r[method + "_outcome"] for r in selected)
            require(outcomes["hit"] == score.get("hit", score.get("direction_and_interval_hits"))
                    and len(selected) - outcomes["abstain"] == score["returned_times"], method)


def bootstrap_counts(strata):
    # Reuse one matrix of sampling frequencies for the same ordered support.
    rng = np.random.default_rng(13)
    counts = np.zeros((10000, len(strata)), dtype=np.int16)
    for group in sorted(set(strata.values())):
        idx = [i for i, s in enumerate(strata.values()) if s == group]
        sample = rng.choice(idx, size=(len(counts), len(idx)))
        np.add.at(counts, (np.arange(len(counts))[:, None], sample), 1)
    return counts


def summarize_setting(info, directory, key, group, strata, draws):
    name = f"{key}_per_discussion.csv" if "paired_contrasts" in group else "per_discussion.csv"
    records = rows(directory / name)
    lookup = {(r["discussion_id"], r["method"]): r for r in records}
    require(len(lookup) == len(records) and lookup.keys() ==
            {(d, m) for d in strata for m in group["scores"]}, f"Missing or duplicate rows in {directory}")
    n = len(strata)
    sizes = {d: int(lookup[d, next(iter(group["scores"]))]["pool_size"]) for d in strata}
    require(all(int(r["pool_size"]) == sizes[r["discussion_id"]] for r in records), "Pool size varies by arm")
    pool = sum(sizes.values())
    expected = group.get("graded_pool_size", group.get("pool_size", group.get("pool")))
    require(pool == expected, f"Incorrect pool size in {directory}")
    base = dict(**info, setting=key, n=n, pool=pool)
    methods, pairs, values = [], [], {}
    for method, metrics in group["scores"].items():
        result = dict(**base, method=method)
        for metric in METRICS:
            vec = [float(lookup[d, method][metric]) for d in strata]
            require(metrics[metric]["discussions"] == n and abs(mean(vec)-metrics[metric]["mean"]) < 1e-12,
                    f"Aggregate mismatch for {method} {metric} in {directory}")
            result[metric] = round(mean(vec), 8)
            if metric == "ndcg_at_10":
                values[method] = np.asarray(vec)
        methods.append(result)
    contrasts = group.get("paired_contrasts") or group.get("contrasts") or group["comparisons"]
    for label, metrics in contrasts.items():
        left, right = label.split("_minus_" if "_minus_" in label else "-")
        delta = values[left] - values[right]
        saved = metrics["ndcg_at_10"]
        require(saved["stratum_support"] == Counter(strata.values()) and saved["seed"] == 13
                and saved["bootstrap_draws"] == len(draws), label)
        low, high = np.percentile(draws @ delta / n, [2.5, 97.5])
        actual = [delta.mean(), low, high]
        reference = [saved[k] for k in ("mean_difference", "ci_95_lower", "ci_95_upper")]
        require(np.allclose(actual, reference, rtol=0, atol=1e-12), f"Interval mismatch for {label}")
        pairs.append(dict(**base, left=left, right=right, delta=round(float(actual[0]), 8),
                          lower=round(float(low), 8), upper=round(float(high), 8),
                          wins=int(sum(delta > 1e-12)), ties=int(sum(abs(delta) <= 1e-12)),
                          losses=int(sum(delta < -1e-12))))
    return methods, pairs


def check_flat_equivalence(directory):
    for setting in ("given_interval", "predicted_time"):
        path = directory / setting / "rankings.csv"
        verify(path, read(directory / "manifest.json")["output_sha256"][setting+"/rankings.csv"])
        ranks = {"tergra": {}, "tergra_flat_equivalent": {}}
        for r in rows(path):
            if r["method"] in ranks:
                ranks[r["method"]][r["discussion_id"], r["rank"]] = r["event_id"], float(r["score"])
        full, flat = ranks["tergra"], ranks["tergra_flat_equivalent"]
        require(full.keys() == flat.keys() and len({d for d, _ in full}) == 122
                and all(full[i][0] == flat[i][0] for i in full), "Flat rule changed the order")
        # The archived mechanism experiment compares floating point scores with tolerance.
        error = max(abs(full[i][1] - flat[i][1]) for i in full)
        require(error < 1e-12, f"Flat rule changed scores by up to {error}")


def exports():
    samples, strata = cohorts()
    time_checks(strata)
    check_flat_equivalence(RANKING["mechanism_10"])
    draws = {k: bootstrap_counts(strata[k]) for k in (FORMAL, HOLDOUT)}
    methods, pairs, inventory = [], [], []
    reviewed = {}
    for run, directory in RANKING.items():
        dataset = HOLDOUT if directory == HOLDOUT else FORMAL
        output = directory / "pooled_eval"
        report = read(output / "metrics.json")
        info = dict(study=run, dataset=dataset.name)
        if "settings" in report:
            verify(directory / "manifest.json", report["source_run_manifest_sha256"])
            verify(FORMAL / "frozen_labels_v1/manifest.json", report["frozen_labels_manifest_sha256"])
            snapshot, digest = "judgments_snapshot.csv", report["judged_sha256"]
            settings = report["settings"]
        else:
            settings = {"predicted_time": report}
            if directory == HOLDOUT:
                verify(HOLDOUT.with_suffix(".plan.json"), report["plan_sha256"])
                verify(HOLDOUT / "evidence/manifest.json", report["evidence_manifest_sha256"])
                meta = read(HOLDOUT / "evidence/manifest.json")
                verify(HOLDOUT / "frozen_labels_v1/manifest.json", meta["frozen_sha256"])
                snapshot, digest = "judgments_snapshot.csv", report["judgments_sha256"]
            else:
                source = read(directory / "manifest.json")
                neural = RANKING["neural_12"]
                verify(neural / "manifest.json", source["source_manifest_sha256"])
                verify(neural / "pooled_eval/judgments_snapshot.csv", source["prior_judgments_sha256"])
                verify(directory / "cases.json", source["cases_sha256"])
                snapshot, digest = "supplemental_judgments.csv", report["supplemental_judgments_sha256"]
        verify(output / snapshot, digest)
        source_rows = rows(output / snapshot)
        labels = {(r["discussion_id"], r["event_id"]): (r["relevance_0_1_2"], r["phase"])
                  for r in source_rows if r["human_confirmation_status"] == "confirmed"}
        require(len(labels) == len(source_rows), f"Duplicate or unconfirmed records in {run}")
        require(all(d in strata[dataset] for d, _ in labels), f"Unknown discussion in {run}")
        overlap = reviewed.keys() & labels.keys()
        require(all(reviewed[k] == labels[k] for k in overlap), f"Grade or phase changed in {run}")
        if "settings" in report:
            require(reviewed.keys() <= labels.keys(), f"Lost prior judgments in {run}")
        reviewed.update(labels)
        inventory.append(dict(**info, snapshot=snapshot, records=len(labels), reused=len(overlap),
                              new_records=len(labels)-len(overlap), cumulative_unique=len(reviewed),
                              snapshot_sha256=digest))
        for setting, group in settings.items():
            scores, comparisons = summarize_setting(info, output, setting, group, strata[dataset], draws[dataset])
            methods.extend(scores)
            pairs.extend(comparisons)
    require({d for d, _ in reviewed} == strata[FORMAL].keys() | strata[HOLDOUT].keys(), "Review support")
    return {"cohorts.csv": csv_bytes(samples), "review_counts.csv": csv_bytes(inventory),
            "ranking_at_10.csv": csv_bytes(methods), "paired_ndcg_at_10.csv": csv_bytes(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--check", action="store_true", help="Compare with the published CSV files")
    options.add_argument("--out", type=Path, help="Write the four tables in a new directory")
    args = parser.parse_args()
    tables = exports()
    if args.check:
        for name, content in tables.items():
            require((PUBLISHED / name).read_bytes() == content, f"Different published table: {name}")
        print("All four tables match the archived study results.")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, content in tables.items():
            (args.out / name).write_bytes(content)
        print(f"Wrote {len(tables)} tables to {args.out}")


if __name__ == "__main__":
    main()
