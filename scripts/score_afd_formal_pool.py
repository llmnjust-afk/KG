"""Score the two frozen AfD formal ranking settings after human pool review."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np


METHODS = (
    "bm25", "lsa_dense", "tergra", "tergra_no_temporal", "tergra_no_graph",
    "tergra_no_temporal_no_graph",
)
SETTINGS = ("given_interval", "predicted_time")
K_VALUES = (5, 10)
GRADE = "relevance_0_1_2"
EDITABLE = {GRADE, "phase", "review_note", "reviewer_id", "reviewed_at", "human_confirmation_status"}
PHASES = {"before", "after", "transition", "context"}
CONTRASTS = (
    ("tergra_no_temporal", "tergra"),
    ("tergra", "tergra_no_graph"),
    ("tergra_no_temporal", "tergra_no_temporal_no_graph"),
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_csv(content: bytes) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    require(bool(fields) and len(fields) == len(set(fields)), "Invalid CSV header")
    rows = list(reader)
    require(bool(rows), "Expected a nonempty CSV")
    require(all(None not in row and None not in row.values() for row in rows), "Malformed CSV record")
    return fields, rows


def index_rows(rows: list[dict]) -> dict[tuple[str, str], dict]:
    require(all(r.get("discussion_id") and r.get("event_id") for r in rows), "Missing discussion/event ID")
    result = {(r["discussion_id"], r["event_id"]): r for r in rows}
    require(len(result) == len(rows), "Duplicate discussion/event ID")
    return result


def checked_judgments(original: bytes, judged: bytes) -> dict[tuple[str, str], dict]:
    fields, old_rows = read_csv(original)
    new_fields, new_rows = read_csv(judged)
    require(fields == new_fields and EDITABLE <= set(fields), "Judged CSV must preserve the pool's original columns")
    old, new = index_rows(old_rows), index_rows(new_rows)
    require(old.keys() == new.keys(), "Judged CSV must cover exactly the shared cross-setting pool")
    fixed = set(fields) - EDITABLE
    result = {}
    for key, row in new.items():
        require(all(row[f] == old[key][f] for f in fixed), f"{key}: source text or metadata changed")
        grade = row[GRADE].strip()
        require(grade in {"0", "1", "2"}, f"{key}: missing or invalid relevance_0_1_2")
        phase = row["phase"].strip()
        require(phase in PHASES if grade != "0" else phase == "not_applicable", f"{key}: invalid phase for grade {grade}")
        require(row["human_confirmation_status"] == "confirmed", f"{key}: relevance judgment is not confirmed")
        require(bool(row["reviewer_id"].strip()), f"{key}: missing reviewer_id")
        # The confirmation flag alone must not turn an explicitly named model
        # reviewer into a recorded human reviewer. Keep AI drafting provenance
        # separately and identify the person who actually verified the grades.
        # This is a known contradictory value, not an authorship classifier.
        require(row["reviewer_id"].strip().casefold() != "chatgpt",
                f"{key}: reviewer_id names ChatGPT; the actual human reviewer is not recorded")
        require(bool(row["review_note"].strip()), f"{key}: missing review_note")
        try:
            reviewed = date.fromisoformat(row["reviewed_at"])
        except ValueError as exc:
            raise ValueError(f"{key}: missing or invalid reviewed_at date") from exc
        require(reviewed.isoformat() == row["reviewed_at"] and reviewed <= date.today(), f"{key}: invalid review date")
        result[key] = {"grade": int(grade), "phase": phase}
    return result


def checked_setting(
    candidates_content: bytes, rankings_content: bytes, pool_content: bytes,
    judgments: dict, methods: tuple[str, ...], expected_discussions: set[str] | None = None,
) -> dict:
    candidate_fields, candidate_rows = read_csv(candidates_content)
    require({"discussion_id", "event_id"} <= set(candidate_fields), "Candidates lack keys")
    candidates = index_rows(candidate_rows)
    candidates_by_discussion = defaultdict(set)
    for did, eid in candidates:
        candidates_by_discussion[did].add(eid)
    discussions = set(candidates_by_discussion)
    if expected_discussions is not None:
        require(discussions == expected_discussions, "Ranking candidates omit or add reference discussions")
    _, pool_rows = read_csv(pool_content)
    pool = index_rows(pool_rows)
    require(pool.keys() <= candidates.keys() and pool.keys() <= judgments.keys(), "Setting pool contains noncandidate or unjudged events")
    require({d for d, _ in pool} == discussions, "Setting pool does not cover all ranking discussions")
    fields, rows = read_csv(rankings_content)
    require({"discussion_id", "method", "event_id", "rank", "score", "ranking_mode"} <= set(fields), "Ranking columns missing")
    rankings = defaultdict(dict)
    modes = defaultdict(set)
    union = set()
    for row in rows:
        did, method, eid = row["discussion_id"], row["method"], row["event_id"]
        require(method in methods and (did, eid) in candidates, "Unexpected method or noncandidate ranked event")
        try:
            rank = int(row["rank"])
            score = float(row["score"])
        except ValueError as exc:
            raise ValueError("Invalid numeric rank or score") from exc
        require(str(rank) == row["rank"] and rank > 0 and math.isfinite(score), "Invalid rank or nonfinite score")
        require(rank not in rankings[did, method], "Repeated ranking position")
        require(bool(row["ranking_mode"]), "Missing ranking mode")
        rankings[did, method][rank] = eid
        modes[did, method].add(row["ranking_mode"])
        union.add((did, eid))
    require(set(rankings) == {(d, method) for d in discussions for method in methods}, "One or more methods omit discussions (including fallback cases)")
    require(union == pool.keys(), "Setting grading pool must equal the exact six-method top-10 union")
    ordered = {}
    for key, ranked in rankings.items():
        expected_length = min(10, len(candidates_by_discussion[key[0]]))
        require(set(ranked) == set(range(1, expected_length + 1)), f"{key}: noncontiguous or incomplete top-10")
        require(len(set(ranked.values())) == len(ranked), f"{key}: repeated ranked event")
        require(len(modes[key]) == 1, f"{key}: inconsistent ranking mode")
        ordered[key] = [ranked[n] for n in range(1, expected_length + 1)]
    return {"discussions": discussions, "pool": set(pool), "rankings": ordered,
            "candidate_counts": {d: len(ids) for d, ids in candidates_by_discussion.items()},
            "ranking_modes": {key: next(iter(value)) for key, value in modes.items()}}


def dcg(grades: list[int], k: int) -> float:
    return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(grades[:k], 1))


def score_setting(setting: dict, judgments: dict, methods: tuple[str, ...]) -> list[dict]:
    pool_by_discussion = defaultdict(list)
    for did, eid in setting["pool"]:
        pool_by_discussion[did].append(judgments[did, eid]["grade"])
    rows = []
    for did in sorted(setting["discussions"]):
        ideal = sorted(pool_by_discussion[did], reverse=True)
        for method in methods:
            ranked = [judgments[did, eid] for eid in setting["rankings"][did, method]]
            row = {"discussion_id": did, "method": method, "pool_size": len(ideal),
                   "candidate_count": setting["candidate_counts"][did],
                   "ranking_mode": setting["ranking_modes"][did, method]}
            for k in K_VALUES:
                top = ranked[:k]
                ideal_dcg = dcg(ideal, k)
                row[f"ndcg_at_{k}"] = dcg([r["grade"] for r in top], k) / ideal_dcg if ideal_dcg else None
                row[f"direct_precision_at_{k}"] = sum(r["grade"] == 2 for r in top) / len(top)
                direct_phases = {r["phase"] for r in top if r["grade"] == 2}
                row[f"before_after_coverage_at_{k}"] = float({"before", "after"} <= direct_phases)
            rows.append(row)
    return rows


def paired_stratified_bootstrap(
    differences: dict[str, float], strata: dict[str, str], *, seed: int = 13, draws: int = 10000,
) -> dict:
    require(draws > 0, "Bootstrap draws must be positive")
    require(all(d in strata for d in differences), "Missing frozen sampling stratum")
    if not differences:
        return {"mean_difference": None, "ci_95_lower": None, "ci_95_upper": None,
                "discussions": 0, "stratum_support": {}, "bootstrap_draws": draws, "seed": seed}
    groups = defaultdict(list)
    for did in sorted(differences):
        require(math.isfinite(differences[did]), "Nonfinite paired difference")
        groups[strata[did]].append(differences[did])
    rng = np.random.default_rng(seed)
    totals = np.zeros(draws)
    for stratum in sorted(groups):
        values = np.asarray(groups[stratum], dtype=float)
        # A discussion is the resampling unit; one delta retains method pairing.
        totals += values[rng.integers(0, len(values), size=(draws, len(values)))].sum(axis=1)
    replicates = totals / len(differences)
    lower, upper = np.quantile(replicates, [0.025, 0.975])
    return {"mean_difference": mean(differences.values()), "ci_95_lower": float(lower),
            "ci_95_upper": float(upper), "discussions": len(differences),
            "stratum_support": {s: len(v) for s, v in sorted(groups.items())},
            "bootstrap_draws": draws, "seed": seed}


def aggregate(rows: list[dict], methods: tuple[str, ...]) -> dict:
    metrics = [f"{name}_at_{k}" for k in K_VALUES
               for name in ("ndcg", "direct_precision", "before_after_coverage")]
    scores = {}
    for method in methods:
        subset = [r for r in rows if r["method"] == method]
        scores[method] = {}
        for metric in metrics:
            values = [r[metric] for r in subset if r[metric] is not None]
            scores[method][metric] = {"mean": mean(values) if values else None,
                                      "discussions": len(values), "undefined_discussions": len(subset) - len(values)}
    return scores


def report_setting(setting: dict, judgments: dict, methods: tuple[str, ...], manifest: dict) -> tuple[dict, list[dict]]:
    rows = score_setting(setting, judgments, methods)
    indexed = {(r["discussion_id"], r["method"]): r for r in rows}
    metrics = [f"{name}_at_{k}" for k in K_VALUES
               for name in ("ndcg", "direct_precision", "before_after_coverage")]
    contrasts = {}
    for left, right in CONTRASTS:
        details = {}
        for metric in metrics:
            differences = {}
            for did in setting["discussions"]:
                a, b = indexed[did, left][metric], indexed[did, right][metric]
                require((a is None) == (b is None), "Unpaired metric eligibility")
                if a is not None:
                    differences[did] = a - b
            details[metric] = paired_stratified_bootstrap(differences, manifest["strata"], seed=int(manifest["seed"]))
        contrasts[f"{left}_minus_{right}"] = details
    subgroup = {}
    for name, mapping in (("stratum", manifest["strata"]), ("direction", manifest.get("directions", {}))):
        if not mapping:
            continue
        require(setting["discussions"] <= mapping.keys(), f"Missing {name} support labels")
        subgroup[name] = {
            group: {"discussions": sum(mapping[d] == group for d in setting["discussions"]),
                    "scores": aggregate([r for r in rows if mapping[r["discussion_id"]] == group], methods)}
            for group in sorted({mapping[d] for d in setting["discussions"]})
        }
    grade_counts = Counter(judgments[k]["grade"] for k in setting["pool"])
    return {"discussions": len(setting["discussions"]), "graded_pool_size": len(setting["pool"]),
            "grade_counts": dict(sorted(grade_counts.items())), "scores": aggregate(rows, methods),
            "paired_contrasts": contrasts, "subgroups": subgroup,
            "ranking_modes": {method: dict(Counter(setting["ranking_modes"][d, method] for d in setting["discussions"])) for method in methods},
            "scope": "IDCG uses only this setting's six-method shared top-10 union; unpooled candidates remain unjudged.",
            "zero_idcg_policy": "Exclude the case from nDCG for all methods; retain it for precision and phase coverage and report support.",
            "precision_denominator": "min(k, number of available candidates)",
            "phase_coverage": "Fraction of discussions with both grade-2 before and grade-2 after evidence in the top k."}, rows


def load_and_score(run_dir: Path, judged: Path) -> tuple[dict, dict[str, list[dict]]]:
    manifest_content = (run_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_content)
    require(manifest.get("artifact_type") == "afd_formal_run_v1", "Not a formal AfD run manifest")
    require(tuple(manifest.get("methods", [])) == METHODS, "Formal comparison must contain the frozen six methods")
    require(tuple(manifest.get("settings", [])) == SETTINGS, "Expected both formal settings")
    require(manifest.get("seed") == 13, "Formal bootstrap seed differs from frozen seed 13")
    hashes = manifest.get("output_sha256", {})
    required = {"review/review_pool.csv"} | {f"{s}/{name}.csv" for s in SETTINGS for name in ("rankings", "candidates", "review_pool")}
    require(required <= hashes.keys(), "Run manifest lacks required artifact fingerprints")
    payload = {}
    for relative, expected in hashes.items():
        path = run_dir / relative
        require(path.resolve().is_relative_to(run_dir.resolve()), "Artifact path escapes run directory")
        # The editable form may appear in a runner's snapshot manifest, but its
        # content is instead validated against the immutable review_pool.csv.
        if path.resolve() == judged.resolve() and relative not in required:
            continue
        content = path.read_bytes()
        require(hashlib.sha256(content).hexdigest() == expected, f"Frozen artifact changed: {relative}")
        payload[relative] = content
    judged_content = judged.read_bytes()
    judgments = checked_judgments(payload["review/review_pool.csv"], judged_content)
    _, judgment_rows = read_csv(judged_content)
    expected_discussions = set(manifest["ranking_discussion_ids"]) if "ranking_discussion_ids" in manifest else None
    if expected_discussions is not None:
        require(len(expected_discussions) == len(manifest["ranking_discussion_ids"]), "Repeated ranking discussion in manifest")
    settings = {
        name: checked_setting(payload[f"{name}/candidates.csv"], payload[f"{name}/rankings.csv"],
                              payload[f"{name}/review_pool.csv"], judgments, METHODS, expected_discussions)
        for name in SETTINGS
    }
    require(settings[SETTINGS[0]]["discussions"] == settings[SETTINGS[1]]["discussions"], "The two settings must retain the same located reference cohort")
    require(set().union(*(s["pool"] for s in settings.values())) == judgments.keys(), "Shared review form is not exactly the cross-setting pool union")
    require(settings[SETTINGS[0]]["discussions"] <= manifest.get("strata", {}).keys(), "Frozen sampling strata missing")
    reports, per_discussion = {}, {}
    for name in SETTINGS:
        reports[name], per_discussion[name] = report_setting(settings[name], judgments, METHODS, manifest)
    return {"artifact_type": "afd_formal_pooled_scores_v1", "methods": list(METHODS),
            "gain_function": "2**grade - 1", "averaging": "macro over discussions",
            "primary_comparison": "given_interval: tergra_no_temporal minus tergra, pooled nDCG@10",
            "inference": "10000 paired discussion bootstrap resamples within frozen sampling strata; percentile 95% intervals; seed 13",
            "shared_graded_events": len(judgments), "source_run_manifest_sha256": hashlib.sha256(manifest_content).hexdigest(),
            "recorded_reviewers": dict(Counter(r["reviewer_id"].strip() for r in judgment_rows)),
            "recorded_review_dates": dict(Counter(r["reviewed_at"] for r in judgment_rows)),
            "confirmation_basis": "Human confirmation and reviewer identity as recorded in the submitted CSV; the software does not independently observe the review process.",
            "judged_sha256": hashlib.sha256(judged_content).hexdigest(),
            "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "frozen_labels_manifest_sha256": manifest.get("frozen_labels_manifest_sha256"),
            "source_artifact_sha256": {name: hashes[name] for name in sorted(required)},
            "settings": reports}, per_discussion


def render_report(report: dict) -> str:
    def number(value):
        return "n/a" if value is None else f"{value:.4f}"

    lines = ["# AfD formal pooled evidence evaluation", "",
             f"{report['shared_graded_events']} events with human confirmation recorded in the submitted cross-setting pool.", "",
             "Each setting uses its own shared six-method pool for ideal DCG. Scores across settings have different candidate definitions.", ""]
    for setting, result in report["settings"].items():
        lines += [f"## {setting}", "", f"{result['discussions']} discussions; {result['graded_pool_size']} graded pooled events.", "",
                  "| Method | nDCG@5 | nDCG@10 | Direct P@5 | Direct P@10 | Both phases@10 | nDCG support |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for method, scores in result["scores"].items():
            values = [scores[name]["mean"] for name in ("ndcg_at_5", "ndcg_at_10", "direct_precision_at_5", "direct_precision_at_10", "before_after_coverage_at_10")]
            lines.append("| " + method + " | " + " | ".join(map(number, values)) + f" | {scores['ndcg_at_10']['discussions']} |")
        lines += ["", "| Paired contrast | nDCG@10 difference | Stratified 95% CI | Support |", "|---|---:|---|---:|"]
        for name, metrics in result["paired_contrasts"].items():
            item = metrics["ndcg_at_10"]
            lines.append(f"| {name} | {number(item['mean_difference'])} | [{number(item['ci_95_lower'])}, {number(item['ci_95_upper'])}] | {item['discussions']} |")
        lines.append("")
    lines += ["Zero-IDCG discussions are excluded from nDCG for every method and remain in precision/phase-coverage denominators. Full stratum and direction support is recorded in metrics.json.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--judged", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    judged = args.judged or args.run_dir / "review/review_pool_judged.csv"
    out = args.out or args.run_dir / "pooled_eval"
    if out.exists():
        parser.error("--out must be a new directory")
    report, per_discussion = load_and_score(args.run_dir, judged)
    judged_snapshot = judged.read_bytes()
    require(hashlib.sha256(judged_snapshot).hexdigest() == report["judged_sha256"],
            "Judgments changed during scoring; rerun with a stable completed form")
    scorer_snapshot = Path(__file__).read_bytes()
    require(hashlib.sha256(scorer_snapshot).hexdigest() == report["scorer_sha256"],
            "Scorer implementation changed during scoring")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".formal_pool_scores_", dir=out.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        (stage / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        summary = render_report(report)
        (stage / "summary.md").write_text(summary)
        for setting, rows in per_discussion.items():
            with (stage / f"{setting}_per_discussion.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (stage / "judgments_snapshot.csv").write_bytes(judged_snapshot)
        (stage / "score_afd_formal_pool.py").write_bytes(scorer_snapshot)
        require(not out.exists(), "Output appeared during scoring; refusing replacement")
        stage.rename(out)
    print(summary, end="")
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
