"""Pool, denominator, and source-preservation checks without model weights."""

import csv
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("score_afd_neural_pool", SCRIPTS / "score_afd_neural_pool.py")
scorer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scorer)


def csv_bytes(fields, rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def fixture(root):
    fields = ["discussion_id", "event_id", "event_time_utc", "participant_id", "text",
              "relevance_0_1_2", "phase", "review_note", "reviewer_id", "reviewed_at", "human_confirmation_status"]
    keys = [("d1", "a"), ("d1", "b"), ("d1", "c"), ("d2", "x"), ("d2", "y")]
    grades = {("d1", "a"): (1, "context"), ("d1", "b"): (0, "not_applicable"),
              ("d1", "c"): (2, "before"), ("d2", "x"): (2, "before"), ("d2", "y"): (2, "after")}
    original, judged = [], []
    for did, eid in keys:
        row = dict(discussion_id=did, event_id=eid, event_time_utc="2020-01-01T00:00:00Z",
                   participant_id="P01", text=eid, relevance_0_1_2="", phase="", review_note="",
                   reviewer_id="", reviewed_at="", human_confirmation_status="pending")
        original.append(row)
        grade, phase = grades[did, eid]
        judged.append(row | dict(relevance_0_1_2=str(grade), phase=phase, review_note="Synthetic human review",
                                 reviewer_id="reviewer", reviewed_at="2020-01-02", human_confirmation_status="confirmed"))
    artifacts = {"review/review_pool.csv": csv_bytes(fields, original)}
    rank_fields = ["discussion_id", "method", "event_id", "rank", "score", "ranking_mode"]
    source_hashes = {}
    for setting in scorer.SETTINGS:
        candidates = [(did, eid) for did, eid in keys if setting == "predicted_time" or eid != "c"]
        pool = [dict(discussion_id=did, event_id=eid) for did, eid in candidates]
        artifacts[f"{setting}/candidates.csv"] = csv_bytes(["discussion_id", "event_id"], pool)
        artifacts[f"{setting}/review_pool.csv"] = csv_bytes(["discussion_id", "event_id"], pool)
        artifacts[f"{setting}/cohort.csv"] = csv_bytes(
            ["discussion_id", "tergra_bm25_fallback"],
            [dict(discussion_id=did, tergra_bm25_fallback=str(setting == "predicted_time" and did == "d1"))
             for did in ["d1", "d2"]])
        old_ranked, neural_ranked = [], []
        for did in ["d1", "d2"]:
            for method in scorer.METHODS:
                fallback = setting == "predicted_time" and did == "d1"
                independent = method in {"bm25", "lsa_dense", *scorer.NEURAL_METHODS}
                mode = "independent_baseline" if independent else "bm25_fallback" if fallback else setting
                order = [eid for d, eid in candidates if d == did]
                if method in scorer.NEURAL_METHODS:
                    order.reverse()
                target = neural_ranked if method in scorer.NEURAL_METHODS else old_ranked
                for rank, eid in enumerate(order, 1):
                    target.append(dict(discussion_id=did, method=method, event_id=eid, rank=rank,
                                       score=1 / rank, ranking_mode=mode))
        artifacts[f"{setting}/rankings.csv"] = csv_bytes(rank_fields, old_ranked + neural_ranked)
        snapshot = f"inputs/{setting}_source_rankings.csv"
        artifacts[snapshot] = csv_bytes(rank_fields, old_ranked)
        source_hashes[f"{setting}/rankings.csv"] = scorer.digest(artifacts[snapshot])
        for kind in ("candidates", "cohort"):
            relative = f"{setting}/{kind}.csv"
            source_hashes[relative] = scorer.digest(artifacts[relative])
    common = dict(seed=13, ranking_discussion_ids=["d1", "d2"], strata={"d1": "s1", "d2": "s2"},
                  directions={"d1": "delete_to_keep", "d2": "keep_to_delete"},
                  frozen_labels_manifest_sha256="fixture-frozen-labels")
    source_manifest = dict(common, artifact_type="afd_graph_mechanism_run_v1",
                           methods=list(scorer.mechanism.METHODS), settings=list(scorer.SETTINGS),
                           output_sha256=source_hashes)
    source_bytes = json.dumps(source_manifest).encode()
    artifacts["inputs/source_manifest.json"] = source_bytes
    for name, content in artifacts.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    judged_path = root / "review/review_pool_judged.csv"
    judged_path.write_bytes(csv_bytes(fields, judged))
    manifest = dict(common, artifact_type="afd_neural_run_v1", methods=list(scorer.METHODS),
                    settings=list(scorer.SETTINGS), source_run_manifest_sha256=scorer.digest(source_bytes),
                    output_sha256={name: scorer.digest(data) for name, data in artifacts.items()})
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root, judged_path


class NeuralScoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run, self.judged = fixture(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def refresh_hash(self, relative):
        path = self.run / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["output_sha256"][relative] = scorer.digest((self.run / relative).read_bytes())
        path.write_text(json.dumps(manifest))

    def checked_setting(self, name):
        judgments = scorer.formal.checked_judgments((self.run / "review/review_pool.csv").read_bytes(),
                                                   self.judged.read_bytes())
        return scorer.formal.checked_setting(
            (self.run / name / "candidates.csv").read_bytes(),
            (self.run / name / "rankings.csv").read_bytes(),
            (self.run / name / "review_pool.csv").read_bytes(), judgments, scorer.METHODS, {"d1", "d2"})

    def test_twelve_methods_full_cohort_independent_neural_fallback_and_paired_inference(self):
        report, rows = scorer.load_and_score(self.run, self.judged)
        self.assertEqual(len(report["methods"]), 12)
        self.assertEqual(report["analysis_status"], "posthoc_exploratory_on_previously_inspected_formal_test")
        predicted = report["settings"]["predicted_time"]
        self.assertEqual(predicted["discussions"], 2)
        self.assertEqual(predicted["ranking_modes"]["tergra_seed_only"]["bm25_fallback"], 1)
        for method in scorer.NEURAL_METHODS:
            self.assertEqual(predicted["ranking_modes"][method], {"independent_baseline": 2})
        for name in scorer.SETTINGS:
            self.assertEqual(len(rows[name]), 24)
            contrasts = report["settings"][name]["paired_contrasts"]
            self.assertEqual(set(contrasts), {f"{left}_minus_{right}" for left, right in scorer.CONTRASTS})
            for metrics in contrasts.values():
                self.assertEqual(set(metrics), set(scorer.METRICS))
                for item in metrics.values():
                    self.assertEqual(item["stratum_support"], {"s1": 1, "s2": 1})
                    self.assertEqual(item["bootstrap_draws"], 10000)
                    self.assertEqual(item["seed"], 13)
                    self.assertAlmostEqual(item["ci_95_lower"], item["mean_difference"])
                    self.assertAlmostEqual(item["ci_95_upper"], item["mean_difference"])
        given = {row["discussion_id"]: row for row in rows["given_interval"] if row["method"] == "tergra"}
        predicted_rows = {row["discussion_id"]: row for row in rows["predicted_time"] if row["method"] == "tergra"}
        self.assertEqual(given["d1"]["ndcg_at_10"], 1.0)
        self.assertLess(predicted_rows["d1"]["ndcg_at_10"], 1.0)
        self.assertEqual(given["d2"]["direct_precision_at_10"], 1.0)
        self.assertEqual(given["d2"]["before_after_coverage_at_10"], 1.0)
        contrast = predicted["paired_contrasts"]["tergra_seed_only_minus_e5_base_v2"]["ndcg_at_10"]
        self.assertLess(contrast["mean_difference"], 0)

    def test_incomplete_confirmation_and_changed_source_judgments_are_rejected(self):
        fields, original = scorer.read_csv(self.judged.read_bytes())
        for column, value in [("relevance_0_1_2", ""), ("relevance_0_1_2", "3"),
                              ("human_confirmation_status", "pending"), ("reviewer_id", ""),
                              ("reviewer_id", "ChatGPT"), ("phase", "unrecognized"), ("text", "altered")]:
            with self.subTest(column=column, value=value):
                rows = [dict(row) for row in original]
                rows[0][column] = value
                self.judged.write_bytes(csv_bytes(fields, rows))
                with self.assertRaises(ValueError):
                    scorer.load_and_score(self.run, self.judged)

    def test_missing_neural_arm_and_hash_mutation_are_rejected(self):
        relative = "predicted_time/rankings.csv"
        path = self.run / relative
        fields, rows = scorer.read_csv(path.read_bytes())
        rows = [row for row in rows if not (row["discussion_id"] == "d1" and row["method"] == "e5_base_v2")]
        path.write_bytes(csv_bytes(fields, rows))
        with self.assertRaisesRegex(ValueError, "Frozen artifact changed"):
            scorer.load_and_score(self.run, self.judged)
        self.refresh_hash(relative)
        with self.assertRaisesRegex(ValueError, "omit discussions"):
            scorer.load_and_score(self.run, self.judged)

    def test_original_ranking_score_cannot_change(self):
        relative = "given_interval/rankings.csv"
        path = self.run / relative
        fields, rows = scorer.read_csv(path.read_bytes())
        rows[0]["score"] = "0.1234"
        path.write_bytes(csv_bytes(fields, rows))
        self.refresh_hash(relative)
        with self.assertRaisesRegex(ValueError, "Original ten-method ranking rows changed"):
            scorer.load_and_score(self.run, self.judged)

    def test_source_ranking_snapshot_is_bound_to_original_manifest(self):
        relative = "inputs/given_interval_source_rankings.csv"
        path = self.run / relative
        fields, rows = scorer.read_csv(path.read_bytes())
        rows[0]["score"] = "0.1234"
        path.write_bytes(csv_bytes(fields, rows))
        self.refresh_hash(relative)
        with self.assertRaisesRegex(ValueError, "source rankings snapshot fingerprint mismatch"):
            scorer.load_and_score(self.run, self.judged)

    def test_neural_cannot_be_labelled_as_bm25_fallback(self):
        relative = "predicted_time/rankings.csv"
        path = self.run / relative
        fields, rows = scorer.read_csv(path.read_bytes())
        for row in rows:
            if row["method"] == "e5_base_v2" and row["discussion_id"] == "d1":
                row["ranking_mode"] = "bm25_fallback"
        path.write_bytes(csv_bytes(fields, rows))
        self.refresh_hash(relative)
        with self.assertRaisesRegex(ValueError, "e5_base_v2: wrong baseline mode"):
            scorer.load_and_score(self.run, self.judged)

    def test_old_fallback_and_flat_equivalence_are_still_checked(self):
        for name, method, message in [
            ("predicted_time", "tergra_seed_only", "fallback ranking differs from BM25"),
            ("given_interval", "tergra_flat_equivalent", "flat-equivalent ranking differs"),
        ]:
            with self.subTest(setting=name):
                setting = self.checked_setting(name)
                setting["rankings"]["d1", method] = list(reversed(setting["rankings"]["d1", method]))
                with self.assertRaisesRegex(ValueError, message):
                    scorer.checked_neural_invariants(name, setting, (self.run / name / "cohort.csv").read_bytes())

    def test_source_cohort_cannot_be_redefined(self):
        relative = "predicted_time/cohort.csv"
        path = self.run / relative
        fields, rows = scorer.read_csv(path.read_bytes())
        rows[0]["tergra_bm25_fallback"] = "False"
        path.write_bytes(csv_bytes(fields, rows))
        self.refresh_hash(relative)
        with self.assertRaisesRegex(ValueError, "cohort.csv differs from the source"):
            scorer.load_and_score(self.run, self.judged)

    def test_frozen_strata_cannot_be_redefined(self):
        path = self.run / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["strata"]["d1"] = "new"
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "strata differs from the source"):
            scorer.load_and_score(self.run, self.judged)

    def test_each_setting_union_is_exact(self):
        relative = "given_interval/review_pool.csv"
        path = self.run / relative
        fields, rows = scorer.read_csv(path.read_bytes())
        path.write_bytes(csv_bytes(fields, [row for row in rows if row["event_id"] != "b"]))
        self.refresh_hash(relative)
        with self.assertRaisesRegex(ValueError, "top-10 union"):
            scorer.load_and_score(self.run, self.judged)

    def test_cross_setting_union_is_exact(self):
        fields, original = scorer.read_csv((self.run / "review/review_pool.csv").read_bytes())
        extra = dict(original[-1], event_id="unused")
        (self.run / "review/review_pool.csv").write_bytes(csv_bytes(fields, original + [extra]))
        self.refresh_hash("review/review_pool.csv")
        _, judged = scorer.read_csv(self.judged.read_bytes())
        self.judged.write_bytes(csv_bytes(fields, judged + [dict(judged[-1], event_id="unused")]))
        with self.assertRaisesRegex(ValueError, "cross-setting pool union"):
            scorer.load_and_score(self.run, self.judged)

    def test_zero_idcg_does_not_remove_case_from_other_metrics(self):
        fields, rows = scorer.read_csv(self.judged.read_bytes())
        for row in rows:
            if row["discussion_id"] == "d1":
                row["relevance_0_1_2"], row["phase"] = "0", "not_applicable"
        self.judged.write_bytes(csv_bytes(fields, rows))
        report, _ = scorer.load_and_score(self.run, self.judged)
        for setting in scorer.SETTINGS:
            for result in report["settings"][setting]["scores"].values():
                self.assertEqual(result["ndcg_at_10"]["discussions"], 1)
                self.assertEqual(result["ndcg_at_10"]["undefined_discussions"], 1)
                self.assertEqual(result["direct_precision_at_10"]["discussions"], 2)

    def test_editable_judgments_are_not_frozen_artifacts(self):
        self.refresh_hash("review/review_pool_judged.csv")
        with self.assertRaisesRegex(ValueError, "Editable judgment form must not be frozen"):
            scorer.load_and_score(self.run, self.judged)

    def test_cli_snapshots_inputs_and_both_helpers_and_refuses_overwrite(self):
        command = [sys.executable, scorer.__file__, "--run-dir", str(self.run)]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        self.assertIn("Post-hoc exploratory", completed.stdout)
        out = self.run / "pooled_eval"
        report = json.loads((out / "metrics.json").read_text())
        self.assertEqual((out / "judgments_snapshot.csv").read_bytes(), self.judged.read_bytes())
        for filename, key in [("score_afd_neural_pool.py", "scorer_sha256"),
                              ("score_afd_formal_pool.py", "scoring_helper_sha256"),
                              ("score_afd_graph_mechanism.py", "mechanism_helper_sha256")]:
            self.assertEqual(scorer.digest((out / filename).read_bytes()), report[key])
        before = (out / "metrics.json").read_bytes()
        failed = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("--out must be a new directory", failed.stderr)
        self.assertEqual((out / "metrics.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
