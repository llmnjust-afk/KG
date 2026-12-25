"""Scientific and provenance invariants for supplemental mechanism scoring."""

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


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("score_afd_graph_mechanism", SCRIPTS / "score_afd_graph_mechanism.py")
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
        judged.append(row | dict(relevance_0_1_2=str(grade), phase=phase, review_note="Synthetic confirmed judgment",
                                 reviewer_id="reviewer", reviewed_at="2020-01-02", human_confirmation_status="confirmed"))
    artifacts = {"review/review_pool.csv": csv_bytes(fields, original)}
    rank_fields = ["discussion_id", "method", "event_id", "rank", "score", "ranking_mode"]
    for setting in scorer.SETTINGS:
        candidates = [(d, e) for d, e in keys if setting == "predicted_time" or e != "c"]
        pool = [dict(discussion_id=d, event_id=e) for d, e in candidates]
        artifacts[f"{setting}/candidates.csv"] = csv_bytes(["discussion_id", "event_id"], pool)
        artifacts[f"{setting}/review_pool.csv"] = csv_bytes(["discussion_id", "event_id"], pool)
        artifacts[f"{setting}/cohort.csv"] = csv_bytes(
            ["discussion_id", "tergra_bm25_fallback"],
            [dict(discussion_id=did, tergra_bm25_fallback=str(setting == "predicted_time" and did == "d1"))
             for did in ["d1", "d2"]])
        ranked = []
        for did in ["d1", "d2"]:
            for method in scorer.METHODS:
                fallback = setting == "predicted_time" and did == "d1"
                mode = "independent_baseline" if method in {"bm25", "lsa_dense"} else "bm25_fallback" if fallback else setting
                for rank, eid in enumerate([e for d, e in candidates if d == did], 1):
                    ranked.append(dict(discussion_id=did, method=method, event_id=eid, rank=rank,
                                       score=1 / rank, ranking_mode=mode))
        artifacts[f"{setting}/rankings.csv"] = csv_bytes(rank_fields, ranked)
    common = dict(seed=13, ranking_discussion_ids=["d1", "d2"], strata={"d1": "s1", "d2": "s2"},
                  directions={"d1": "delete_to_keep", "d2": "keep_to_delete"},
                  frozen_labels_manifest_sha256="fixture-frozen-labels")
    source_manifest = dict(common, artifact_type="afd_formal_run_v1", methods=list(scorer.formal.METHODS),
                           settings=list(scorer.SETTINGS),
                           output_sha256={name: scorer.digest(data) for name, data in artifacts.items()
                                          if name.endswith("/candidates.csv") or name.endswith("/cohort.csv")})
    source_bytes = json.dumps(source_manifest).encode()
    artifacts["inputs/source_manifest.json"] = source_bytes
    for name, content in artifacts.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    judged_path = root / "review/review_pool_judged.csv"
    judged_path.write_bytes(csv_bytes(fields, judged))
    manifest = dict(common, artifact_type="afd_graph_mechanism_run_v1", methods=list(scorer.METHODS),
                    settings=list(scorer.SETTINGS), source_run_manifest_sha256=scorer.digest(source_bytes),
                    output_sha256={name: scorer.digest(data) for name, data in artifacts.items()})
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root, judged_path


class MechanismScoringTests(unittest.TestCase):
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

    def test_setting_specific_idcg_full_cohort_and_equivalent_control(self):
        report, rows = scorer.load_and_score(self.run, self.judged)
        given = {r["discussion_id"]: r for r in rows["given_interval"] if r["method"] == "tergra"}
        predicted = {r["discussion_id"]: r for r in rows["predicted_time"] if r["method"] == "tergra"}
        self.assertEqual(given["d1"]["ndcg_at_10"], 1.0)
        self.assertLess(predicted["d1"]["ndcg_at_10"], 1.0)
        self.assertEqual(given["d2"]["direct_precision_at_10"], 1.0)
        self.assertEqual(given["d2"]["before_after_coverage_at_10"], 1.0)
        self.assertEqual(report["analysis_status"], "posthoc_exploratory_on_previously_inspected_formal_test")
        self.assertEqual(report["settings"]["predicted_time"]["discussions"], 2)
        self.assertEqual(report["settings"]["predicted_time"]["ranking_modes"]["tergra_seed_only"]["bm25_fallback"], 1)
        for setting in scorer.SETTINGS:
            self.assertEqual(len(rows[setting]), 20)
            contrasts = report["settings"][setting]["paired_contrasts"]
            self.assertEqual(len(contrasts), 6)
            for metric in contrasts["tergra_flat_equivalent_minus_tergra"].values():
                self.assertEqual((metric["mean_difference"], metric["ci_95_lower"], metric["ci_95_upper"]), (0, 0, 0))
                self.assertEqual(metric["stratum_support"], {"s1": 1, "s2": 1})

    def test_incomplete_and_changed_source_judgments_are_rejected(self):
        fields, original = scorer.read_csv(self.judged.read_bytes())
        for column, value in [("relevance_0_1_2", ""), ("human_confirmation_status", "pending"),
                              ("reviewer_id", ""), ("reviewer_id", "ChatGPT"), ("text", "altered")]:
            with self.subTest(column=column, value=value):
                rows = [dict(row) for row in original]
                rows[0][column] = value
                self.judged.write_bytes(csv_bytes(fields, rows))
                with self.assertRaises(ValueError):
                    scorer.load_and_score(self.run, self.judged)

    def test_missing_arm_and_hash_mutation_are_rejected(self):
        relative = "predicted_time/rankings.csv"
        path = self.run / relative
        fields, rows = scorer.read_csv(path.read_bytes())
        rows = [r for r in rows if not (r["discussion_id"] == "d1" and r["method"] == "tergra_seed_only")]
        path.write_bytes(csv_bytes(fields, rows))
        with self.assertRaisesRegex(ValueError, "Frozen artifact changed"):
            scorer.load_and_score(self.run, self.judged)
        self.refresh_hash(relative)
        with self.assertRaisesRegex(ValueError, "omit discussions"):
            scorer.load_and_score(self.run, self.judged)

    def test_fallback_rank_order_cannot_change(self):
        relative = "predicted_time/rankings.csv"
        path = self.run / relative
        fields, rows = scorer.read_csv(path.read_bytes())
        selected = [r for r in rows if r["discussion_id"] == "d1" and r["method"] == "tergra_seed_only"]
        selected[0]["event_id"], selected[1]["event_id"] = selected[1]["event_id"], selected[0]["event_id"]
        path.write_bytes(csv_bytes(fields, rows))
        self.refresh_hash(relative)
        with self.assertRaisesRegex(ValueError, "fallback ranking differs from BM25"):
            scorer.load_and_score(self.run, self.judged)

    def test_flat_equivalent_rank_order_cannot_change(self):
        relative = "given_interval/rankings.csv"
        path = self.run / relative
        fields, rows = scorer.read_csv(path.read_bytes())
        selected = [r for r in rows if r["discussion_id"] == "d1" and r["method"] == "tergra_flat_equivalent"]
        selected[0]["event_id"], selected[1]["event_id"] = selected[1]["event_id"], selected[0]["event_id"]
        path.write_bytes(csv_bytes(fields, rows))
        self.refresh_hash(relative)
        with self.assertRaisesRegex(ValueError, "flat-equivalent ranking differs"):
            scorer.load_and_score(self.run, self.judged)

    def test_source_cohort_cannot_be_redefined(self):
        relative = "predicted_time/cohort.csv"
        path = self.run / relative
        fields, rows = scorer.read_csv(path.read_bytes())
        rows[0]["tergra_bm25_fallback"] = "False"
        path.write_bytes(csv_bytes(fields, rows))
        self.refresh_hash(relative)
        with self.assertRaisesRegex(ValueError, "cohort.csv differs from original"):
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

    def test_cli_snapshots_inputs_and_helpers_and_refuses_overwrite(self):
        command = [sys.executable, scorer.__file__, "--run-dir", str(self.run)]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        self.assertIn("Post-hoc exploratory", completed.stdout)
        out = self.run / "pooled_eval"
        report = json.loads((out / "metrics.json").read_text())
        self.assertEqual((out / "judgments_snapshot.csv").read_bytes(), self.judged.read_bytes())
        self.assertEqual(scorer.digest((out / "score_afd_graph_mechanism.py").read_bytes()), report["scorer_sha256"])
        self.assertEqual(scorer.digest((out / "score_afd_formal_pool.py").read_bytes()), report["scoring_helper_sha256"])
        before = (out / "metrics.json").read_bytes()
        failed = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("--out must be a new directory", failed.stderr)
        self.assertEqual((out / "metrics.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
