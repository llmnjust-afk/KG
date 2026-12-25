"""Use synthetic discussions only. No reviewer returns or real material required."""
from datetime import date
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_afd_cross_review as cross
import afd_cross_agreement as stats


def sheet(*rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=cross.formal.REVIEW_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def item(event, role=None, grade=2, **updates):
    r = dict.fromkeys(cross.formal.REVIEW_FIELDS, "")
    r.update(discussion_id="9", event_id=str(event), event_time_utc=f"2005-01-0{event}T10:00:00Z",
             participant_id=f"P0{event}", text="a, b\nquoted", human_confirmation_status="pending")
    if role:
        r.update(relevance_0_1_2=str(grade), phase="after" if grade else "not_applicable",
                 review_note=f"hidden note {event}", reviewer_id=cross.ROLES[role],
                 reviewed_at=date.today().isoformat(), human_confirmation_status="confirmed")
    return dict(r, **updates)


def study():
    entries = {("9", "1"): item(1, "R1"), ("9", "2"): item(2, "R2")}
    blanks = {"R1": sheet(item(2)), "R2": sheet(item(1))}
    raw = {"9": [dict(id=i, timestamp=i) for i in [1, 2]]}
    pages = {"9": "## 讨论 9\n\nTarget\n\n**1 · P01**\n\n> one\n\n**2 · P02**\n\n> two"}
    lock = dict(arms=["C", "M", "V"], strata={"9": "x"}, bootstrap=dict(seed=13, draws=50))
    rankings = {("9", "V"): ["2"], ("9", "C"): ["1"], ("9", "M"): ["2"]}
    setting = dict(discussions={"9"}, pool=set(entries), rankings=rankings,
                   ranking_modes=dict.fromkeys(rankings, "toy"), candidate_counts={"9": 2})
    return cross.Study(entries, setting, lock, blanks, pages, raw)


class CrossReviewTest(unittest.TestCase):
    def setUp(self):
        # Keep synthetic dates independent of the machine's current calendar.
        issued = patch.object(cross, "ISSUED", date.today().isoformat())
        issued.start()
        self.addCleanup(issued.stop)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.study = study()
        self.sheets = cross.release(self.study, self.root, create=True)
        self.returns = {"R1": sheet(item(2, "R1", 0)), "R2": sheet(item(1, "R2", 0))}

    def test_opposite_items_only_without_original_answers(self):
        self.assertEqual(cross.release(self.study, self.root), self.sheets)
        self.assertFalse(list((self.root / "returns").iterdir()))
        for role, target in [("R1", 2), ("R2", 1)]:
            with ZipFile(self.root / f"for_{role}.zip") as z:
                self.assertEqual(z.namelist(), ["README.md", "discussions.html", cross.sheet_name(role)])
                self.assertEqual(z.read(cross.sheet_name(role)), sheet(item(target)))
                page = z.read("discussions.html").decode()
                self.assertIn(f'href="#u9-{target}"', page)
                self.assertNotIn(f'href="#u9-{3-target}"', page)
                for name in z.namelist():
                    for hidden in ("hidden note", "AssessorA", "AssessorB", "补充发言评审"):
                        self.assertNotIn(hidden, z.read(name).decode())

    def test_extra_zip_file_and_modified_plan_block_release(self):
        with ZipFile(self.root / "for_R1.zip", "a") as z:
            z.writestr("private", "x")
        with self.assertRaises(ValueError):
            cross.release(self.study, self.root)
        (self.root / "for_R1.zip").write_bytes(cross.archive(cross.packet(self.study, "R1")))
        (self.root / "plan.json").write_text("{}")
        with self.assertRaises(ValueError):
            cross.release(self.study, self.root)

    def test_bad_returns(self):
        for edit in (dict(reviewer_id="AssessorB"), dict(reviewed_at="1990-01-01"),
                     dict(reviewed_at="2999-12-31"), dict(text="changed"), dict(event_id="1"),
                     dict(review_note=" "), dict(human_confirmation_status="pending"),
                     dict(phase="not_applicable"), dict(relevance_0_1_2="3")):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                cross.validate("R1", self.sheets["R1"], sheet(item(2, "R1", **edit)))
        for invalid in (self.sheets["R1"], sheet(item(2, "R1"), item(2, "R1")), self.returns["R2"]):
            with self.assertRaises(ValueError):
                cross.validate("R1", self.sheets["R1"], invalid)

    def test_missing_or_invalid_second_return_leaves_no_output(self):
        for returns in ({"R1": self.returns["R1"]}, dict(self.returns, R2=self.sheets["R2"])):
            with self.assertRaises(ValueError):
                cross.score(self.study, self.root, self.sheets, returns)
            self.assertFalse((self.root / "paired_eval").exists())

    def test_two_raters_retain_own_old_scores_and_have_opposite_contrasts(self):
        cross.score(self.study, self.root, self.sheets, self.returns)
        out = self.root / "paired_eval"
        report = json.loads((out / "metrics.json").read_bytes())
        self.assertEqual(report["agreement"]["grade_counts"], [[0, 0, 1], [0, 0, 0], [1, 0, 0]])
        self.assertEqual(len(cross.audit.csv_rows(out / "per_discussion.csv")), 6)
        self.assertEqual(len(cross.audit.csv_rows(out / "differences.csv")), 2)
        for role, sign in (("R1", -1), ("R2", 1), ("R1-R2", -2)):
            result = report["comparisons"][role]
            self.assertEqual(result["V-C"]["mean_difference"], sign)
            self.assertEqual(result["C-M"]["mean_difference"], -sign)
            if role in cross.ROLES:
                self.assertEqual((out / f"{role}_submission_snapshot.csv").read_bytes(), self.returns[role])
                full = cross.audit.csv_rows(out / f"{role}_full.csv")
                self.assertEqual({r["reviewer_id"] for r in full}, {cross.ROLES[role]})
                self.assertEqual(len(full), 2)
        with self.assertRaises(ValueError):
            cross.score(self.study, self.root, self.sheets, self.returns)

    def test_person_specific_ideal_and_no_common_eligible_discussions(self):
        valid = {k: dict(grade=1, phase="context") for k in self.study.entries}
        zero = {k: dict(grade=0, phase="not_applicable") for k in valid}
        report, _ = stats.evaluate(self.study.setting, self.study.lock, valid, zero)
        self.assertEqual(report["comparisons"]["R1"]["V-C"]["discussions"], 1)
        self.assertEqual(report["comparisons"]["R1-R2"]["V-C"]["discussions"], 0)
        self.assertIsNone(report["comparisons"]["R2"]["V-C"]["mean_difference"])
        self.assertIsNone(report["agreement"]["estimates"]["direct_kappa"]["estimate"])
        self.assertIn("未定义", stats.summary(report))
        json.dumps(report, allow_nan=False)


class AgreementTest(unittest.TestCase):
    def test_hand_calculated_weights_direct_and_conditional_phases(self):
        keys = [(str(i // 3), i) for i in range(6)]
        a = {k: dict(grade=g, phase="before") for k, g in zip(keys, [0, 0, 1, 2, 2, 2])}
        b = {k: dict(grade=g, phase="after") for k, g in zip(keys, [0, 1, 2, 2, 2, 0])}
        b[keys[3]]["phase"] = "before"
        ag = stats.agreement(a, b, {"0": "x", "1": "y"}, 13, 500)
        expected = dict(linear_weighted_kappa=5 / 17, exact=.5, direct_kappa=1 / 3, direct_exact=2 / 3,
                        direct_positive_agreement=2 / 3, phase_exact_given_both_direct=.5)
        self.assertEqual(ag["grade_counts"], [[1, 1, 0], [0, 0, 1], [1, 0, 2]])
        for name, value in expected.items():
            # One discussion per stratum leaves no resampling variance.
            for field in ("estimate", "ci_95_lower", "ci_95_upper"):
                self.assertAlmostEqual(ag["estimates"][name][field], value)
        self.assertEqual(ag["phase_counts_given_both_direct"][0], [1, 1, 0, 0])

    def test_undefined_draws_are_counted_and_excluded(self):
        a = {("d", 1): dict(grade=2, phase="after"), ("e", 2): dict(grade=0, phase="not_applicable")}
        ag = stats.agreement(a, a, {"d": "x", "e": "x"}, 13, 500)
        self.assertEqual(ag["estimates"]["linear_weighted_kappa"]["estimate"], 1)
        for name in ("linear_weighted_kappa", "phase_exact_given_both_direct", "direct_kappa"):
            self.assertTrue(0 < ag["estimates"][name]["valid_draws"] < 500)
        self.assertEqual(ag["estimates"]["exact"]["valid_draws"], 500)
        with self.assertRaises(ValueError):
            stats.agreement(a, {}, {}, 13, 500)


if __name__ == "__main__":
    unittest.main()
