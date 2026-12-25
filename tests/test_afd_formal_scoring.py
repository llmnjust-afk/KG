"""Scientific invariants for formal shared-pool scoring and paired intervals."""

import csv
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path



SPEC = importlib.util.spec_from_file_location(
    "score_afd_formal_pool", Path(__file__).resolve().parents[1] / "scripts/score_afd_formal_pool.py"
)
scorer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scorer)


def csv_bytes(fields, rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def synthetic_run(tmp_path):
    """D1's predicted-only high-grade event must not enter oracle IDCG."""
    fields = ["discussion_id", "event_id", "event_time_utc", "participant_id", "text",
              "relevance_0_1_2", "phase", "review_note", "reviewer_id", "reviewed_at", "human_confirmation_status"]
    keys = [("d1", "a"), ("d1", "b"), ("d1", "c"), ("d2", "x"), ("d2", "y")]
    grade_phase = {("d1", "a"): (1, "context"), ("d1", "b"): (0, "not_applicable"),
                   ("d1", "c"): (2, "before"), ("d2", "x"): (2, "before"), ("d2", "y"): (2, "after")}
    original, judged = [], []
    for did, eid in keys:
        row = dict(discussion_id=did, event_id=eid, event_time_utc="2020-01-01T00:00:00+00:00",
                   participant_id="P01", text=eid, relevance_0_1_2="", phase="", review_note="",
                   reviewer_id="", reviewed_at="", human_confirmation_status="pending")
        original.append(row)
        grade, phase = grade_phase[did, eid]
        judged.append(row | dict(relevance_0_1_2=str(grade), phase=phase, review_note="Synthetic fixture judgment", reviewer_id="reviewer",
                                 reviewed_at="2020-01-02", human_confirmation_status="confirmed"))
    artifacts = {"review/review_pool.csv": csv_bytes(fields, original)}
    ranked_fields = ["discussion_id", "method", "event_id", "rank", "score", "ranking_mode"]
    for setting in scorer.SETTINGS:
        candidates = [(d, e) for d, e in keys if setting == "predicted_time" or e != "c"]
        pool = [dict(discussion_id=d, event_id=e) for d, e in candidates]
        artifacts[f"{setting}/candidates.csv"] = csv_bytes(["discussion_id", "event_id"], pool)
        artifacts[f"{setting}/review_pool.csv"] = csv_bytes(["discussion_id", "event_id"], pool)
        ranked = []
        for did in ["d1", "d2"]:
            for method in scorer.METHODS:
                ids = [e for d, e in candidates if d == did]
                for rank, eid in enumerate(ids, 1):
                    ranked.append(dict(discussion_id=did, method=method, event_id=eid, rank=rank,
                                       score=1 / rank, ranking_mode="bm25_fallback" if setting == "predicted_time" else "given_interval"))
        artifacts[f"{setting}/rankings.csv"] = csv_bytes(ranked_fields, ranked)
    for name, content in artifacts.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    judged_path = tmp_path / "review/review_pool_judged.csv"
    judged_path.write_bytes(csv_bytes(fields, judged))
    manifest = {"artifact_type": "afd_formal_run_v1", "methods": list(scorer.METHODS),
                "settings": list(scorer.SETTINGS), "seed": 13, "ranking_discussion_ids": ["d1", "d2"],
                "strata": {"d1": "s1", "d2": "s2"}, "directions": {"d1": "delete_to_keep", "d2": "keep_to_delete"},
                "output_sha256": {name: hashlib.sha256(value).hexdigest() for name, value in artifacts.items()}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path, judged_path


class FormalScoringTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.run, self.judged = synthetic_run(Path(self.temporary.name))

    def tearDown(self):
        self.temporary.cleanup()

    def test_idcg_is_setting_specific_and_short_lists_use_actual_denominator(self):
        report, rows = scorer.load_and_score(self.run, self.judged)
        given = {r["discussion_id"]: r for r in rows["given_interval"] if r["method"] == "bm25"}
        self.assertEqual(given["d1"]["ndcg_at_10"], 1.0)
        self.assertEqual(given["d1"]["direct_precision_at_5"], 0.0)
        self.assertEqual(given["d2"]["direct_precision_at_5"], 1.0)
        self.assertEqual(given["d2"]["before_after_coverage_at_10"], 1.0)
        self.assertEqual(report["settings"]["given_interval"]["graded_pool_size"], 4)
        self.assertEqual(report["settings"]["predicted_time"]["graded_pool_size"], 5)
        self.assertEqual(report["settings"]["predicted_time"]["ranking_modes"]["tergra"]["bm25_fallback"], 2)

    def test_missing_or_unconfirmed_judgment_is_rejected(self):
        fields, original = scorer.read_csv(self.judged.read_bytes())
        for column, value in [("relevance_0_1_2", ""), ("human_confirmation_status", "pending"),
                              ("reviewer_id", ""), ("review_note", ""), ("phase", "not_applicable")]:
            with self.subTest(column=column):
                rows = [dict(row) for row in original]
                rows[0][column] = value
                self.judged.write_bytes(csv_bytes(fields, rows))
                with self.assertRaises(ValueError):
                    scorer.load_and_score(self.run, self.judged)

    def test_judged_source_text_cannot_change(self):
        fields, rows = scorer.read_csv(self.judged.read_bytes())
        rows[0]["text"] = "changed source"
        self.judged.write_bytes(csv_bytes(fields, rows))
        with self.assertRaisesRegex(ValueError, "source text or metadata changed"):
            scorer.load_and_score(self.run, self.judged)

    def test_chatgpt_reviewer_is_not_recorded_human_confirmation(self):
        fields, original = scorer.read_csv(self.judged.read_bytes())
        for reviewer in ("ChatGPT", "chatgpt", "  CHATGPT  "):
            with self.subTest(reviewer=reviewer):
                rows = [dict(row) for row in original]
                rows[0]["reviewer_id"] = reviewer
                self.judged.write_bytes(csv_bytes(fields, rows))
                with self.assertRaisesRegex(ValueError, "actual human reviewer is not recorded"):
                    scorer.load_and_score(self.run, self.judged)

        # Preserve legitimate recorded confirmation without treating unchanged
        # grades or an AI-drafted rationale as evidence against human review.
        self.judged.write_bytes(csv_bytes(fields, original))
        report, _ = scorer.load_and_score(self.run, self.judged)
        self.assertEqual(report["recorded_reviewers"], {"reviewer": 5})
        self.assertEqual(report["recorded_review_dates"], {"2020-01-02": 5})

    def test_artifact_mutation_and_missing_fallback_discussion_are_rejected(self):
        ranked_path = self.run / "predicted_time/rankings.csv"
        fields, rows = scorer.read_csv(ranked_path.read_bytes())
        rows = [r for r in rows if not (r["discussion_id"] == "d1" and r["method"] == "tergra")]
        ranked_path.write_bytes(csv_bytes(fields, rows))
        with self.assertRaisesRegex(ValueError, "Frozen artifact changed"):
            scorer.load_and_score(self.run, self.judged)
        manifest_path = self.run / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["output_sha256"]["predicted_time/rankings.csv"] = hashlib.sha256(ranked_path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "omit discussions"):
            scorer.load_and_score(self.run, self.judged)

    def test_zero_idcg_keeps_precision_and_phase_coverage(self):
        fields, rows = scorer.read_csv(self.judged.read_bytes())
        for row in rows:
            if row["discussion_id"] == "d1":
                row["relevance_0_1_2"], row["phase"] = "0", "not_applicable"
        self.judged.write_bytes(csv_bytes(fields, rows))
        report, _ = scorer.load_and_score(self.run, self.judged)
        for setting in scorer.SETTINGS:
            for scores in report["settings"][setting]["scores"].values():
                self.assertEqual(scores["ndcg_at_10"]["discussions"], 1)
                self.assertEqual(scores["ndcg_at_10"]["undefined_discussions"], 1)
                self.assertEqual(scores["direct_precision_at_10"]["discussions"], 2)

    def test_stratified_bootstrap_preserves_method_pairs_and_stratum_counts(self):
        differences = {"a": 0.2, "b": 0.2, "c": 0.8}
        result = scorer.paired_stratified_bootstrap(differences, {"a": "large", "b": "large", "c": "small"})
        self.assertAlmostEqual(result["mean_difference"], 0.4)
        self.assertAlmostEqual(result["ci_95_lower"], 0.4)
        self.assertAlmostEqual(result["ci_95_upper"], 0.4)
        self.assertEqual(result["stratum_support"], {"large": 2, "small": 1})
        self.assertEqual(result["bootstrap_draws"], 10000)

    def test_paired_bootstrap_is_reproducible_and_requires_strata(self):
        differences = {"a": -0.2, "b": 0.7, "c": 0.1}
        strata = {"a": "s", "b": "s", "c": "s"}
        self.assertEqual(scorer.paired_stratified_bootstrap(differences, strata),
                         scorer.paired_stratified_bootstrap(differences, strata))
        with self.assertRaisesRegex(ValueError, "Missing frozen sampling stratum"):
            scorer.paired_stratified_bootstrap(differences, {"a": "s"})

    def test_cli_writes_traceable_results_and_refuses_overwrite(self):
        command = [sys.executable, scorer.__file__, "--run-dir", str(self.run)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        output = self.run / "pooled_eval"
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertEqual((output / "judgments_snapshot.csv").read_bytes(), self.judged.read_bytes())
        self.assertEqual(hashlib.sha256((output / "score_afd_formal_pool.py").read_bytes()).hexdigest(), metrics["scorer_sha256"])
        before = (output / "metrics.json").read_bytes()
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--out must be a new directory", result.stderr)
        self.assertEqual((output / "metrics.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
