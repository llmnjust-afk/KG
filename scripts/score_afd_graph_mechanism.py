"""Score post-hoc AfD graph-mechanism controls after complete pool confirmation.

The original six methods and four fixed mechanism controls share each setting's
expanded top-10 pool. This is exploratory analysis of an already inspected test
set, not an independent confirmatory evaluation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import score_afd_formal_pool as formal


METHODS = formal.METHODS + (
    "tergra_seed_only", "tergra_seed_temporal_neighbor",
    "tergra_seed_actor_neighbor", "tergra_flat_equivalent",
)
SETTINGS = formal.SETTINGS
CONTRASTS = (
    ("tergra", "tergra_seed_only"),
    ("tergra_seed_temporal_neighbor", "tergra_seed_only"),
    ("tergra_seed_actor_neighbor", "tergra_seed_only"),
    ("tergra", "tergra_seed_temporal_neighbor"),
    ("tergra", "tergra_seed_actor_neighbor"),
    ("tergra_flat_equivalent", "tergra"),
)
METRICS = tuple(f"{name}_at_{k}" for k in formal.K_VALUES
                for name in ("ndcg", "direct_precision", "before_after_coverage"))
require = formal.require
read_csv = formal.read_csv
_HELPER_CONTENT = Path(formal.__file__).read_bytes()


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def checked_mechanism_invariants(name: str, setting: dict, cohort_content: bytes) -> None:
    """Keep equivalent controls and every detector fallback in the denominator."""
    fields, rows = read_csv(cohort_content)
    require({"discussion_id", "tergra_bm25_fallback"} <= set(fields), "Cohort lacks fallback metadata")
    cohort = {r["discussion_id"]: r for r in rows}
    require(len(cohort) == len(rows) and set(cohort) == setting["discussions"], "Cohort differs from ranking discussions")
    for did, row in cohort.items():
        require(row["tergra_bm25_fallback"] in {"True", "False"}, f"{did}: invalid fallback flag")
        fallback = row["tergra_bm25_fallback"] == "True"
        require(name == "predicted_time" or not fallback, "Given-interval setting cannot use detector fallback")
        for method in METHODS:
            mode = setting["ranking_modes"][did, method]
            if method in {"bm25", "lsa_dense"}:
                require(mode == "independent_baseline", f"{did}/{method}: wrong baseline mode")
            else:
                expected_mode = "bm25_fallback" if fallback else name
                require(mode == expected_mode, f"{did}/{method}: mode disagrees with cohort fallback flag")
                if fallback:
                    require(setting["rankings"][did, method] == setting["rankings"][did, "bm25"],
                            f"{did}/{method}: fallback ranking differs from BM25")
        require(setting["rankings"][did, "tergra_flat_equivalent"] == setting["rankings"][did, "tergra"],
                f"{did}: flat-equivalent ranking differs from TERGRA")


def report_setting(setting: dict, judgments: dict, manifest: dict) -> tuple[dict, list[dict]]:
    rows = formal.score_setting(setting, judgments, METHODS)
    indexed = {(r["discussion_id"], r["method"]): r for r in rows}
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
            details[metric] = formal.paired_stratified_bootstrap(differences, manifest["strata"], seed=13)
        contrasts[f"{left}_minus_{right}"] = details
    subgroup = {}
    for name, mapping in (("stratum", manifest["strata"]), ("direction", manifest["directions"])):
        require(setting["discussions"] <= mapping.keys(), f"Missing {name} support labels")
        subgroup[name] = {
            group: {"discussions": sum(mapping[d] == group for d in setting["discussions"]),
                    "scores": formal.aggregate([r for r in rows if mapping[r["discussion_id"]] == group], METHODS)}
            for group in sorted({mapping[d] for d in setting["discussions"]})
        }
    return {
        "discussions": len(setting["discussions"]), "graded_pool_size": len(setting["pool"]),
        "grade_counts": dict(sorted(Counter(judgments[k]["grade"] for k in setting["pool"]).items())),
        "scores": formal.aggregate(rows, METHODS), "paired_contrasts": contrasts,
        "subgroups": subgroup,
        "ranking_modes": {method: dict(Counter(setting["ranking_modes"][d, method]
                                               for d in setting["discussions"])) for method in METHODS},
        "scope": "IDCG uses this setting's ten-method shared top-10 union. Do not compare absolute nDCG against an earlier pool or the other setting.",
        "zero_idcg_policy": "Exclude the case from nDCG for all methods; retain it for precision and phase coverage and report support.",
        "precision_denominator": "min(k, number of available candidates)",
        "phase_coverage": "Fraction of discussions with both grade-2 before and grade-2 after evidence in the top k.",
    }, rows


def load_and_score(run_dir: Path, judged: Path) -> tuple[dict, dict[str, list[dict]]]:
    manifest_content = (run_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_content)
    require(manifest.get("artifact_type") == "afd_graph_mechanism_run_v1", "Not an AfD graph-mechanism run")
    require(tuple(manifest.get("methods", [])) == METHODS, "Mechanism comparison must contain the fixed ten methods")
    require(tuple(manifest.get("settings", [])) == SETTINGS, "Expected both ranking settings")
    require(manifest.get("seed") == 13, "Mechanism bootstrap seed must be 13")
    ids = manifest.get("ranking_discussion_ids", [])
    expected_discussions = set(ids)
    require(bool(ids) and len(expected_discussions) == len(ids), "Missing or repeated ranking discussion in manifest")
    require(expected_discussions <= manifest.get("strata", {}).keys(), "Frozen sampling strata missing")
    require(expected_discussions <= manifest.get("directions", {}).keys(), "Frozen directions missing")
    hashes = manifest.get("output_sha256", {})
    required = {"review/review_pool.csv", "inputs/source_manifest.json"} | {
        f"{setting}/{name}.csv" for setting in SETTINGS
        for name in ("rankings", "candidates", "review_pool", "cohort")
    }
    require(required <= hashes.keys(), "Run manifest lacks required artifact fingerprints")
    require("review/review_pool_judged.csv" not in hashes, "Editable judgment form must not be frozen in output_sha256")
    payload = {}
    for relative, expected in hashes.items():
        path = run_dir / relative
        require(path.resolve().is_relative_to(run_dir.resolve()), "Artifact path escapes run directory")
        content = path.read_bytes()
        require(digest(content) == expected, f"Frozen artifact changed: {relative}")
        payload[relative] = content
    source = json.loads(payload["inputs/source_manifest.json"])
    require(source.get("artifact_type") == "afd_formal_run_v1" and tuple(source.get("methods", [])) == formal.METHODS,
            "Mechanism source must be the original six-method formal run")
    require(digest(payload["inputs/source_manifest.json"]) == manifest.get("source_run_manifest_sha256"),
            "Source manifest fingerprint mismatch")
    require(expected_discussions == set(source.get("ranking_discussion_ids", [])), "Mechanism cohort differs from original formal run")
    for key in ("strata", "directions", "seed", "frozen_labels_manifest_sha256"):
        require(manifest.get(key) == source.get(key), f"Mechanism {key} differs from original formal run")
    for name in SETTINGS:
        for kind in ("candidates", "cohort"):
            rel = f"{name}/{kind}.csv"
            require(hashes[rel] == source.get("output_sha256", {}).get(rel), f"Mechanism {rel} differs from original formal run")
    judged_content = judged.read_bytes()
    judgments = formal.checked_judgments(payload["review/review_pool.csv"], judged_content)
    _, judgment_rows = read_csv(judged_content)
    settings = {
        name: formal.checked_setting(payload[f"{name}/candidates.csv"], payload[f"{name}/rankings.csv"],
                                     payload[f"{name}/review_pool.csv"], judgments, METHODS, expected_discussions)
        for name in SETTINGS
    }
    require(set().union(*(s["pool"] for s in settings.values())) == judgments.keys(),
            "Shared review form is not exactly the cross-setting pool union")
    reports, per_discussion = {}, {}
    for name in SETTINGS:
        checked_mechanism_invariants(name, settings[name], payload[f"{name}/cohort.csv"])
        reports[name], per_discussion[name] = report_setting(settings[name], judgments, manifest)
    require(Path(formal.__file__).read_bytes() == _HELPER_CONTENT, "Scoring helper changed during scoring")
    return {
        "artifact_type": "afd_graph_mechanism_pooled_scores_v1", "methods": list(METHODS),
        "analysis_status": "posthoc_exploratory_on_previously_inspected_formal_test",
        "gain_function": "2**grade - 1", "averaging": "macro over discussions",
        "inference": "10000 paired discussion bootstrap resamples within frozen sampling strata; percentile 95% intervals; seed 13. Exploratory contrasts without multiplicity correction.",
        "flat_equivalence": "Identical event ordering to TERGRA verified for every discussion in both settings; an implementation check, not an effectiveness gain.",
        "shared_graded_events": len(judgments), "source_run_manifest_sha256": digest(manifest_content),
        "recorded_reviewers": dict(Counter(r["reviewer_id"].strip() for r in judgment_rows)),
        "recorded_review_dates": dict(Counter(r["reviewed_at"] for r in judgment_rows)),
        "confirmation_basis": "Human confirmation and reviewer identity as recorded in the submitted CSV; software does not independently observe the review process.",
        "judged_sha256": digest(judged_content), "scorer_sha256": digest(Path(__file__).read_bytes()),
        "scoring_helper_sha256": digest(_HELPER_CONTENT),
        "frozen_labels_manifest_sha256": manifest.get("frozen_labels_manifest_sha256"),
        "source_artifact_sha256": {name: hashes[name] for name in sorted(required)},
        "settings": reports,
    }, per_discussion


def render_report(report: dict) -> str:
    def number(value):
        return "n/a" if value is None else f"{value:.4f}"

    lines = ["# AfD graph-mechanism pooled evidence evaluation", "",
             "Post-hoc exploratory controls on the previously inspected formal test set; not an independent confirmatory test.", "",
             f"{report['shared_graded_events']} events with human confirmation recorded in the cross-setting pool.", "",
             "Each setting uses its own expanded ten-method pool for ideal DCG. Compare methods within the same setting and pool, not against old-pool absolute scores.", ""]
    for setting, result in report["settings"].items():
        lines += [f"## {setting}", "", f"{result['discussions']} discussions; {result['graded_pool_size']} graded pooled events.", "",
                  "| Method | nDCG@5 | nDCG@10 | Direct P@5 | Direct P@10 | Both phases@5 | Both phases@10 | nDCG support |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method, scores in result["scores"].items():
            values = [scores[name]["mean"] for name in (
                "ndcg_at_5", "ndcg_at_10", "direct_precision_at_5", "direct_precision_at_10",
                "before_after_coverage_at_5", "before_after_coverage_at_10")]
            lines.append("| " + method + " | " + " | ".join(map(number, values)) + f" | {scores['ndcg_at_10']['discussions']} |")
        lines += ["", "| Exploratory paired contrast | nDCG@10 difference | Stratified 95% CI | Support |",
                  "|---|---:|---|---:|"]
        for name, metrics in result["paired_contrasts"].items():
            item = metrics["ndcg_at_10"]
            lines.append(f"| {name} | {number(item['mean_difference'])} | [{number(item['ci_95_lower'])}, {number(item['ci_95_upper'])}] | {item['discussions']} |")
        lines.append("")
    lines += ["All detector fallback cases remain in the denominator. Flat-equivalent ranking matches TERGRA exactly. Zero-IDCG cases are omitted only from nDCG for all methods together; precision and phase coverage retain them. Subgroup support and all metric intervals are in metrics.json.", ""]
    return "\n".join(lines)


def write_scores(run_dir: Path, judged: Path, out: Path | None = None) -> dict:
    out = out or run_dir / "pooled_eval"
    require(not out.exists(), "--out must be a new directory")
    report, per_discussion = load_and_score(run_dir, judged)
    judged_snapshot = judged.read_bytes()
    scorer_snapshot = Path(__file__).read_bytes()
    require(digest(judged_snapshot) == report["judged_sha256"], "Judgments changed during scoring")
    require(digest(scorer_snapshot) == report["scorer_sha256"], "Scorer implementation changed during scoring")
    require(Path(formal.__file__).read_bytes() == _HELPER_CONTENT, "Scoring helper changed during scoring")
    manifest_content = (run_dir / "manifest.json").read_bytes()
    require(digest(manifest_content) == report["source_run_manifest_sha256"], "Run manifest changed during scoring")
    for relative, expected in json.loads(manifest_content)["output_sha256"].items():
        require(digest((run_dir / relative).read_bytes()) == expected, f"Artifact changed during scoring: {relative}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mechanism_pool_scores_", dir=out.parent) as temporary:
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
        (stage / "score_afd_graph_mechanism.py").write_bytes(scorer_snapshot)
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
