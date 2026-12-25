"""Synthetic tests of the independent numeric checks for the five-list pool."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reproduce_afd_controls as reporting


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(items=[[2, "B", 1]] + [[1, "C", 0] for _ in range(9)],
                         candidates=12, stratum=0,
                         rankings={m: list(range(10)) for m in ("A", "C", "D")})
        self.extra = dict(items=[[2, "A", 1], [1, "C", 0]], returns_time=0,
                          rankings={"M": list(range(10)), "V": [10, 0, 11] + list(range(1, 8))})

    def test_expanded_denominator_and_coverage(self):
        row = reporting.measure(self.case, self.extra)
        self.assertEqual(row["M"], row["C"])
        self.assertLess(row["C"]["ndcg_at_10"], 1)
        self.assertEqual(row["V"]["ndcg_at_10"], 1)
        self.assertEqual(row["V"]["before_after_coverage_at_5"], 1)
        self.assertEqual(row["C"]["before_after_coverage_at_10"], 0)

    def test_hypothetical_grades_leave_sources_intact(self):
        original = deepcopy((self.case, self.extra))
        moved, down = [reporting.measure(self.case, self.extra, s) for s in reporting.SCENARIOS[1:]]
        self.assertEqual(moved["C"]["ndcg_at_10"], 1)
        self.assertLess(down["V"]["ndcg_at_10"], moved["V"]["ndcg_at_10"])
        self.assertEqual((self.case, self.extra), original)

    def test_reject_changed_fallback_and_missing_support(self):
        self.extra["rankings"]["M"].reverse()
        with self.assertRaisesRegex(ValueError, "fallback"):
            reporting.measure(self.case, self.extra)
        self.extra["returns_time"] = 1
        self.extra["rankings"]["V"][0] = 8
        with self.assertRaisesRegex(ValueError, "support"):
            reporting.measure(self.case, self.extra)

    def test_sign_tests_exclude_ties(self):
        self.assertEqual(reporting.exact_direction_p(5, 0), 0.0625)
        self.assertEqual(reporting.exact_direction_p(1, 5), 0.21875)


if __name__ == "__main__":
    unittest.main()
