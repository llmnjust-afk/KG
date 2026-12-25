"""Exercise the supplemental review pipeline only on synthetic data."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_afd_acl_controls as study


def csv_bytes(rows):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.csv"
        study.formal.write_csv(path, study.formal.REVIEW_FIELDS, rows)
        return path.read_bytes()


def item(eid, *, graded=False, **kwargs):
    row = dict.fromkeys(study.formal.REVIEW_FIELDS, "")
    row.update(discussion_id="11", event_id=eid, event_time_utc="2008-01-01T12:00:00Z",
               participant_id="P01", text=f"toy {eid}", human_confirmation_status="pending")
    if graded:
        row.update(relevance_0_1_2="2", phase="before", reviewer_id="synthetic-test",
                   reviewed_at="2018-01-01", review_note="test", human_confirmation_status="confirmed")
    return {**row, **kwargs}


class ControlTests(unittest.TestCase):
    def test_reordered_submission_and_validation(self):
        original = csv_bytes([item("1"), item("2")])
        keys = {("11", "1"), ("11", "2")}
        self.assertEqual(len(study.blank_check(original, keys)), 2)
        done = csv_bytes([item("2", graded=True), item("1", graded=True)])
        self.assertEqual(study.submission(original, done).keys(), keys)
        with self.assertRaises(ValueError):
            study.blank_check(done, keys)
        with self.assertRaisesRegex(ValueError, "2 条"):
            study.submission(original, original)
        for edit in (dict(relevance_0_1_2="0"), dict(phase="not_applicable"), dict(text="edited"),
                     dict(review_note=" "), dict(reviewer_id=""), dict(reviewed_at="2999-10-01"),
                     dict(event_id="1"), dict(event_id="3"), dict(human_confirmation_status="pending")):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                study.submission(original, csv_bytes([item("1", graded=True), item("2", graded=True, **edit)]))

    def test_offline_markers_and_escaping(self):
        md = "## 讨论 11\n\n<title>\n\n**1 · P01**\n\n> <script>demo()</script>\n\n**2 · P02**\n\n> hi"
        raw = {"11": [{"id": i, "timestamp": i} for i in [1, 2]]}
        data = study.offline(study.blocks(md), [item("2")], raw)
        self.assertIn("&lt;script&gt;", data)
        self.assertNotIn("<script>", data)
        self.assertIn('href="#u11-2"', data)
        self.assertNotIn('href="#u11-1"', data)
        with self.assertRaises(ValueError):
            study.offline(study.blocks(md), [item("3")], raw)

    def test_zip_keeps_private_files_out_and_template_unchanged(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            review = folder / "review"
            review.mkdir()
            for name in study.PUBLIC:
                (review / name).write_bytes(csv_bytes([item("2")]))
            (folder / "rankings.json").write_text("private")
            (review / "notes").write_text("private")
            study.archive(folder)
            with ZipFile(folder / study.ARCHIVE) as z:
                self.assertEqual(z.namelist(), list(study.PUBLIC))
                self.assertEqual(z.read(study.TARGET), csv_bytes([item("2")]))
            with TemporaryDirectory() as tmp_ref:
                from shutil import copytree
                ref = Path(tmp_ref) / "reference"
                copytree(folder, ref)
                (review / study.TARGET).write_bytes(csv_bytes([item("2", graded=True)]))
                study.verify_files(folder, ref)
                with ZipFile(folder / study.ARCHIVE, "a") as z:
                    z.writestr("notes", "private")
                with self.assertRaisesRegex(ValueError, "archive"):
                    study.verify_files(folder, ref)

    def test_shared_ideal_and_snapshots(self):
        prev = csv_bytes([item("1", graded=True, relevance_0_1_2="1", phase="context")])
        new = csv_bytes([item("2", graded=True)])
        old = study.submission(csv_bytes([item("1")]), prev)
        added = study.submission(csv_bytes([item("2")]), new)
        ranks = {("11", m): ["2" if m in study.NEW else "1"] for m in study.ARMS}
        setting = dict(discussions={"11"}, pool={("11", "1"), ("11", "2")}, rankings=ranks,
                       ranking_modes=dict.fromkeys(ranks, "test"), candidate_counts={"11": 2})
        lock = dict(strata={"11": "toy"}, bootstrap=dict(draws=20, seed=13), source_metrics_sha256="toy")
        with self.assertRaisesRegex(ValueError, "replaced"):
            study.evaluate(setting, lock, old, old)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            study.evaluate(setting, lock, old, {})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rankings.json").write_bytes(study.base.encode(lock))
            study.score(root, setting, lock, old, prev, added, new)
            out = root / "pooled_eval"
            report = json.loads((out / "metrics.json").read_bytes())
            self.assertEqual(len(study.formal.read_csv(out / "per_discussion.csv")), 5)
            self.assertEqual(len(study.formal.read_csv(out / "judgments_snapshot.csv")), 2)
            self.assertEqual((out / "supplement_snapshot.csv").read_bytes(), new)
            self.assertTrue(report["post_hoc"])
            self.assertEqual(report["pool"], 2)
            denom = study.scoring.dcg([2, 1], 10)
            self.assertAlmostEqual(report["scores"]["C"]["ndcg_at_10"]["mean"], 1 / denom)
            contrast = report["comparisons"]["C-M"]["ndcg_at_10"]
            self.assertAlmostEqual(contrast["mean_difference"], -2 / denom)
            self.assertIn("C-V", (out / "summary.md").read_text())
            with self.assertRaisesRegex(ValueError, "拒绝覆盖"):
                study.score(root, setting, lock, old, prev, added, new)


if __name__ == "__main__":
    unittest.main()
