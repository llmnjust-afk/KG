"""Synthetic checks for the four-assessor amendment. No private fixtures."""
from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_afd_review_sensitivity as review


class SensitivityTest(unittest.TestCase):
    def setUp(self):
        self.r = dict(discussion_id="x", event_id="1", reviewer_id="AssessorC",
                      relevance_0_1_2="1", phase="context", review_note="original")
        self.sheets = {"R2": [self.r]}
        self.new = {("x", "1"): dict(grade=1, phase="context")}
        self.p = dict(role="R2", source_row="2", discussion_id="x", event_id="1",
                      return_reviewer="AssessorC", prior_reviewer="AssessorA",
                      original_grade="1", original_phase="context", original_note="original",
                      ai_grade="2", ai_phase="after", ai_note_en="change", action="等级与阶段")

    def test_revision_is_separate_from_first_return(self):
        updated, log = review.revise(self.sheets, self.new, [self.p])
        self.assertEqual(updated["x", "1"], dict(grade=2, phase="after"))
        self.assertEqual(log["x", "1"], self.p)
        self.assertEqual(self.new["x", "1"], dict(grade=1, phase="context"))
        self.assertEqual(self.r["review_note"], "original")
        self.assertEqual(self.r["reviewer_id"], "AssessorC")

    def test_misalignment_and_duplicate_proposals_fail(self):
        for patch in (dict(original_grade="2"), dict(source_row="1"), dict(prior_reviewer="AssessorB"),
                      dict(return_reviewer="AssessorA"), dict(original_note="different"),
                      dict(ai_phase="not_applicable"), dict(action="仅备注"), dict(event_id="2")):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                review.revise(self.sheets, self.new, [dict(self.p, **patch)])
        with self.assertRaises(ValueError):
            review.revise(self.sheets, self.new, [self.p, self.p])

    def test_note_and_phase_only(self):
        note = dict(self.p, ai_grade="1", ai_phase="context", action="仅备注")
        updates, _ = review.revise(self.sheets, self.new, [note])
        self.assertEqual(updates, self.new)
        phase = dict(note, ai_phase="before", action="仅阶段")
        updates, _ = review.revise(self.sheets, self.new, [phase])
        self.assertEqual(updates["x", "1"], dict(grade=1, phase="before"))

    def test_recompute_ideal_within_each_pool_and_pair_rounds(self):
        rank = {("x", "C"): ["1"], ("x", "A"): ["2"], ("x", "V"): ["3"]}
        setting = dict(rankings=rank, discussions={"x"}, candidate_counts={"x": 3},
                       ranking_modes=dict.fromkeys(rank, "fixed"))
        lock = dict(bootstrap=dict(seed=13, draws=20), strata={"x": "a"})

        def labels(grades):
            return {("x", str(i)): dict(grade=g, phase="after" if g else "not_applicable")
                    for i, g in enumerate(grades, 1)}
        versions = dict(historical=labels([1, 0, 2]), returned=labels([0, 1, 2]), revised=labels([0, 0, 2]))
        report, _ = review.evaluate_pool(setting, lock, versions, ("C", "A"), (("C", "A"),))
        self.assertEqual(report["items"], 2)
        self.assertEqual(report["paired"]["historical"]["C-A"]["mean_difference"], 1)
        self.assertEqual(report["paired"]["returned-historical"]["C-A"]["mean_difference"], -2)
        self.assertIsNone(report["paired"]["revised-returned"]["C-A"]["mean_difference"])
        expanded, _ = review.evaluate_pool(setting, lock, versions, ("A", "C", "V"), (("V", "C"),))
        self.assertEqual(expanded["items"], 3)
        self.assertAlmostEqual(expanded["scores"]["historical"]["C"]["ndcg_at_10"]["mean"],
                               1/(3+1/math.log2(3)))
        self.assertEqual(expanded["paired"]["revised"]["V-C"]["discussions"], 1)


if __name__ == "__main__":
    unittest.main()
