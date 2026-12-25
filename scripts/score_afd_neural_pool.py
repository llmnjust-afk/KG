"""Score the fixed twelve-method AfD pool after complete human confirmation.

The two neural baselines extend an already inspected graph-mechanism run.
Comparisons are post-hoc exploratory and use a new shared pool in each setting.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import score_afd_graph_mechanism as mechanism


formal = mechanism.formal
NEURAL_METHODS = ("e5_base_v2", "bge_reranker_v2_m3")
METHODS = mechanism.METHODS + NEURAL_METHODS
SETTINGS = mechanism.SETTINGS
CONTRASTS = (
    ("tergra_seed_only", "e5_base_v2"),
    ("tergra_seed_only", "bge_reranker_v2_m3"),
    ("tergra", "e5_base_v2"),
    ("tergra", "bge_reranker_v2_m3"),
    ("e5_base_v2", "bm25"),
    ("bge_reranker_v2_m3", "bm25"),
)
METRICS = mechanism.METRICS
require = formal.require
read_csv = formal.read_csv
_HELPER_CONTENT = Path(formal.__file__).read_bytes()
_MECHANISM_CONTENT = Path(mechanism.__file__).read_bytes()


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def checked_source_rankings(source_content: bytes, rankings_content: bytes) -> None:
    """Neural additions must not rerank, rescore, or rewrite any original arm."""
    source_fields, source_rows = read_csv(source_content)
    fields, rows = read_csv(rankings_content)
    require(fields == source_fields, "Ranking columns differ from the source mechanism run")
    require(all(row.get("method") in mechanism.METHODS for row in source_rows),
            "Source ranking snapshot contains a non-mechanism method")
    original_rows = [row for row in rows if row.get("method") in mechanism.METHODS]
    require(original_rows == source_rows, "Original ten-method ranking rows changed from the source snapshot")


def checked_neural_invariants(name: str, setting: dict, cohort_content: bytes) -> None:
    """Check all twelve arms while keeping neural baselines independent."""
    fields, rows = read_csv(cohort_content)
    require({"discussion_id", "tergra_bm25_fallback"} <= set(fields), "Cohort lacks fallback metadata")
    cohort = {row["discussion_id"]: row for row in rows}
    require(len(cohort) == len(rows) and set(cohort) == setting["discussions"],
            "Cohort differs from ranking discussions")
    independent = {"bm25", "lsa_dense", *NEURAL_METHODS}
    for did, row in cohort.items():
        require(row["tergra_bm25_fallback"] in {"True", "False"}, f"{did}: invalid fallback flag")
        fallback = row["tergra_bm25_fallback"] == "True"
        require(name == "predicted_time" or not fallback, "Given-interval setting cannot use detector fallback")
        for method in METHODS:
            mode = setting["ranking_modes"][did, method]
            if method in independent:
                require(mode == "independent_baseline", f"{did}/{method}: wrong baseline mode")
            else:
                require(mode == ("bm25_fallback" if fallback else name),
                        f"{did}/{method}: mode disagrees with cohort fallback flag")
                if fallback:
                    require(setting["rankings"][did, method] == setting["rankings"][did, "bm25"],
                            f"{did}/{method}: fallback ranking differs from BM25")
        require(setting["rankings"][did, "tergra_flat_equivalent"] == setting["rankings"][did, "tergra"],
                f"{did}: flat-equivalent ranking differs from TERGRA")


def report_setting(setting: dict, judgments: dict, manifest: dict) -> tuple[dict, list[dict]]:
    rows = formal.score_setting(setting, judgments, METHODS)
    indexed = {(row["discussion_id"], row["method"]): row for row in rows}
    contrasts = {}
    for left, right in CONTRASTS:
        details = {}
        for metric in METRICS:
            differences = {}
            for did in setting["discussions"]:
                a, b = indexed[did, left][metric], indexed[did, right][metric]
                require((a is None) == (b is None), "Unpaired metric eligibility")
                if a is not None:
                    differences[did] = a - b
            details[metric] = formal.paired_stratified_bootstrap(
                differences, manifest["strata"], seed=13, draws=10000)
        contrasts[f"{left}_minus_{right}"] = details
    subgroups = {}
    for name, mapping in (("stratum", manifest["strata"]), ("direction", manifest["directions"])):
        subgroups[name] = {
            group: {
                "discussions": sum(mapping[did] == group for did in setting["discussions"]),
                "scores": formal.aggregate(
                    [row for row in rows if mapping[row["discussion_id"]] == group], METHODS),
            }
            for group in sorted({mapping[did] for did in setting["discussions"]})
        }
    return {
        "discussions": len(setting["discussions"]), "graded_pool_size": len(setting["pool"]),
        "grade_counts": dict(sorted(Counter(judgments[key]["grade"] for key in setting["pool"]).items())),
        "scores": formal.aggregate(rows, METHODS), "paired_contrasts": contrasts,
        "subgroups": subgroups,
        "ranking_modes": {
            method: dict(Counter(setting["ranking_modes"][did, method] for did in setting["discussions"]))
            for method in METHODS
        },
        "scope": "IDCG uses this setting's twelve-method shared top-10 union. Do not compare absolute nDCG against an earlier pool or the other setting.",
        "zero_idcg_policy": "Exclude the case from nDCG for all methods; retain it for precision and phase coverage and report support.",
        "precision_denominator": "min(k, number of available candidates)",
        "phase_coverage": "Fraction of discussions with both grade-2 before and grade-2 after evidence in the top k.",
    }, rows


def checked_helpers() -> None:
    require(Path(formal.__file__).read_bytes() == _HELPER_CONTENT, "Formal scoring helper changed during scoring")
    require(Path(mechanism.__file__).read_bytes() == _MECHANISM_CONTENT, "Mechanism scoring helper changed during scoring")


def load_and_score(run_dir: Path, judged: Path) -> tuple[dict, dict[str, list[dict]]]:
    manifest_content = (run_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_content)
    require(manifest.get("artifact_type") == "afd_neural_run_v1", "Not an AfD neural run")
    require(tuple(manifest.get("methods", [])) == METHODS, "Neural comparison must contain the fixed twelve methods")
    require(tuple(manifest.get("settings", [])) == SETTINGS, "Expected both ranking settings")
    require(manifest.get("seed") == 13, "Neural bootstrap seed must be 13")
    ids = manifest.get("ranking_discussion_ids", [])
    expected_discussions = set(ids)
    require(bool(ids) and len(expected_discussions) == len(ids), "Missing or repeated ranking discussion in manifest")
    require(expected_discussions <= manifest.get("strata", {}).keys(), "Frozen sampling strata missing")
    require(expected_discussions <= manifest.get("directions", {}).keys(), "Frozen directions missing")
    hashes = manifest.get("output_sha256", {})
    required = {"review/review_pool.csv", "inputs/source_manifest.json"} | {
        f"{setting}/{name}.csv" for setting in SETTINGS
        for name in ("rankings", "candidates", "review_pool", "cohort")
    } | {f"inputs/{setting}_source_rankings.csv" for setting in SETTINGS}
    require(required <= hashes.keys(), "Run manifest lacks required artifact fingerprints")
    require("review/review_pool_judged.csv" not in hashes, "Editable judgment form must not be frozen in output_sha256")
    payload = {}
    for relative, expected in hashes.items():
        path = run_dir / relative
        require(path.resolve().is_relative_to(run_dir.resolve()), "Artifact path escapes run directory")
        content = path.read_bytes()
        require(digest(content) == expected, f"Frozen artifact changed: {relative}")
        payload[relative] = content
    source_content = payload["inputs/source_manifest.json"]
    source = json.loads(source_content)
    require(source.get("artifact_type") == "afd_graph_mechanism_run_v1"
            and tuple(source.get("methods", [])) == mechanism.METHODS
            and tuple(source.get("settings", [])) == SETTINGS,
            "Neural source must be the original ten-method graph-mechanism run")
    require(digest(source_content) == manifest.get("source_run_manifest_sha256"),
            "Source manifest fingerprint mismatch")
    for key in ("ranking_discussion_ids", "strata", "directions", "seed", "frozen_labels_manifest_sha256"):
        require(manifest.get(key) == source.get(key), f"Neural {key} differs from the source mechanism run")
    source_hashes = source.get("output_sha256", {})
    for name in SETTINGS:
        for kind in ("candidates", "cohort"):
            relative = f"{name}/{kind}.csv"
            require(hashes[relative] == source_hashes.get(relative),
                    f"Neural {relative} differs from the source mechanism run")
        snapshot = f"inputs/{name}_source_rankings.csv"
        require(hashes[snapshot] == source_hashes.get(f"{name}/rankings.csv"),
                f"{name}: source rankings snapshot fingerprint mismatch")
        checked_source_rankings(payload[snapshot], payload[f"{name}/rankings.csv"])
    judged_content = judged.read_bytes()
    judgments = formal.checked_judgments(payload["review/review_pool.csv"], judged_content)
    _, judgment_rows = read_csv(judged_content)
    settings = {
        name: formal.checked_setting(
            payload[f"{name}/candidates.csv"], payload[f"{name}/rankings.csv"],
            payload[f"{name}/review_pool.csv"], judgments, METHODS, expected_discussions)
        for name in SETTINGS
    }
    require(set().union(*(setting["pool"] for setting in settings.values())) == judgments.keys(),
            "Shared review form is not exactly the cross-setting pool union")
    reports, per_discussion = {}, {}
    for name in SETTINGS:
        checked_neural_invariants(name, settings[name], payload[f"{name}/cohort.csv"])
        reports[name], per_discussion[name] = report_setting(settings[name], judgments, manifest)
    checked_helpers()
    return {
        "artifact_type": "afd_neural_pooled_scores_v1", "methods": list(METHODS),
        "analysis_status": "posthoc_exploratory_on_previously_inspected_formal_test",
        "gain_function": "2**grade - 1", "averaging": "macro over discussions",
        "inference": "10000 paired discussion bootstrap resamples within frozen sampling strata; percentile 95% intervals; seed 13. Exploratory contrasts without multiplicity correction.",
        "flat_equivalence": "Identical event ordering to TERGRA verified for every discussion in both settings; an implementation check, not an effectiveness gain.",
        "baseline_policy": "Both neural methods independently rank every discussion, including detector-fallback cases. Only the original eight TERGRA variants inherit the frozen BM25 fallback.",
        "source_preservation": "Original ten-method ranking rows, candidate files and cohort files match the source mechanism run; scores are recomputed on the expanded pool.",
        "shared_graded_events": len(judgments), "source_run_manifest_sha256": digest(manifest_content),
        "source_mechanism_manifest_sha256": digest(source_content),
        "recorded_reviewers": dict(Counter(row["reviewer_id"].strip() for row in judgment_rows)),
        "recorded_review_dates": dict(Counter(row["reviewed_at"] for row in judgment_rows)),
        "confirmation_basis": "Human confirmation and reviewer identity as recorded in the submitted CSV; software does not independently observe the review process.",
        "judged_sha256": digest(judged_content), "scorer_sha256": digest(Path(__file__).read_bytes()),
        "scoring_helper_sha256": digest(_HELPER_CONTENT),
        "mechanism_helper_sha256": digest(_MECHANISM_CONTENT),
        "frozen_labels_manifest_sha256": manifest.get("frozen_labels_manifest_sha256"),
        "source_artifact_sha256": {name: hashes[name] for name in sorted(required)},
        "settings": reports,
    }, per_discussion


def render_report(report: dict) -> str:
    def number(value):
        return "n/a" if value is None else f"{value:.4f}"

    lines = ["# AfD neural-baseline pooled evidence evaluation", "",
             "Post-hoc exploratory comparisons on the previously inspected formal test set; not an independent confirmatory test.", "",
             f"{report['shared_graded_events']} events with human confirmation recorded in the cross-setting pool.", "",
             "Each setting uses its own expanded twelve-method pool for ideal DCG. Compare methods within the same setting and pool, not against old-pool absolute scores.", ""]
    for setting, result in report["settings"].items():
        lines += [f"## {setting}", "", f"{result['discussions']} discussions; {result['graded_pool_size']} graded pooled events.", "",
                  "| Method | nDCG@5 | nDCG@10 | Direct P@5 | Direct P@10 | Both phases@5 | Both phases@10 | nDCG support |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method, scores in result["scores"].items():
            values = [scores[name]["mean"] for name in (
                "ndcg_at_5", "ndcg_at_10", "direct_precision_at_5", "direct_precision_at_10",
                "before_after_coverage_at_5", "before_after_coverage_at_10")]
            lines.append("| " + method + " | " + " | ".join(map(number, values))
                         + f" | {scores['ndcg_at_10']['discussions']} |")
        lines += ["", "| Exploratory paired contrast | nDCG@10 difference | Stratified 95% CI | Support |",
                  "|---|---:|---|---:|"]
        for name, metrics in result["paired_contrasts"].items():
            item = metrics["ndcg_at_10"]
            lines.append(f"| {name} | {number(item['mean_difference'])} | [{number(item['ci_95_lower'])}, {number(item['ci_95_upper'])}] | {item['discussions']} |")
        lines.append("")
    lines += ["Intervals use 10,000 paired discussion resamples within frozen strata, seed 13, without multiplicity correction. They are exploratory and do not establish a winner on an independent test.", "",
              "All detector fallback cases remain in the denominator. The two neural baselines always rank independently; the eight original TERGRA variants retain their BM25 fallback. Original ten-method rankings are unchanged, and flat-equivalent ranking matches TERGRA exactly.", "",
              "Zero-IDCG cases are omitted only from nDCG for all methods together; precision and phase coverage retain them. Subgroup support and intervals for all six metrics are in metrics.json.", ""]
    return "\n".join(lines)


def write_scores(run_dir: Path, judged: Path, out: Path | None = None) -> dict:
    out = out or run_dir / "pooled_eval"
    require(not out.exists(), "--out must be a new directory")
    report, per_discussion = load_and_score(run_dir, judged)
    judged_snapshot = judged.read_bytes()
    scorer_snapshot = Path(__file__).read_bytes()
    require(digest(judged_snapshot) == report["judged_sha256"], "Judgments changed during scoring")
    require(digest(scorer_snapshot) == report["scorer_sha256"], "Scorer implementation changed during scoring")
    checked_helpers()
    manifest_content = (run_dir / "manifest.json").read_bytes()
    require(digest(manifest_content) == report["source_run_manifest_sha256"], "Run manifest changed during scoring")
    for relative, expected in json.loads(manifest_content)["output_sha256"].items():
        require(digest((run_dir / relative).read_bytes()) == expected, f"Artifact changed during scoring: {relative}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".neural_pool_scores_", dir=out.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        (stage / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "summary.md").write_text(render_report(report), encoding="utf-8")
        for setting, rows in per_discussion.items():
            with (stage / f"{setting}_per_discussion.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (stage / "judgments_snapshot.csv").write_bytes(judged_snapshot)
        (stage / "score_afd_neural_pool.py").write_bytes(scorer_snapshot)
        (stage / "score_afd_graph_mechanism.py").write_bytes(_MECHANISM_CONTENT)
        (stage / "score_afd_formal_pool.py").write_bytes(_HELPER_CONTENT)
        (stage / "source_run_manifest.json").write_bytes(manifest_content)
        require(not out.exists(), "Output appeared during scoring; refusing replacement")
        stage.rename(out)
    return report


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
    report = write_scores(args.run_dir, judged, out)
    print(render_report(report), end="")
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
