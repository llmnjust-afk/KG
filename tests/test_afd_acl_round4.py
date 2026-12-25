"""Small exhaustive examples for the fourth-round review. No corpus required."""
from itertools import permutations, product
from pathlib import Path
from statistics import mean
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review_afd_acl_round4 as review
from review_afd_acl_round4 import Entry


class FourthReviewTests(unittest.TestCase):
    def setUp(self):
        self.early = Entry("delete", "one", 2, 2, "B")
        self.late = Entry("keep", "two", 8, 2, "A")
        self.neutral = Entry("", "three", 5, 1, "C")

    def test_analytic_mean_equals_enumerating_both_tiers(self):
        votes = [self.early, self.late, Entry("keep", "one", 4, 1, "C")]
        rest = [self.neutral, self.late._replace(label=""), self.early._replace(label="")]
        orders = [a+b for a in permutations(votes) for b in permutations(rest)]
        scores = [review.dcg([x.grade for x in order]) for order in orders]
        self.assertAlmostEqual(mean(scores), review.expected_dcg(votes + rest))
        for k in (1, 2, 4, 5, 10):
            exact = mean(review.outcomes(row[:k], 2, 8)["both"] for row in orders)
            lo, hi = review.coverage_bounds(review.groups(votes+rest, k))
            self.assertAlmostEqual(exact, lo)
            self.assertAlmostEqual(lo, hi)

    def test_coverage_bounds_for_missing_votes_or_other_contributions(self):
        for k, group, unknown in [(2, "keep", (2, 3)), (4, "", (0, 2))]:
            known = [self.early, self.neutral._replace(label="keep"), self.neutral]
            lo, hi = review.coverage_bounds(review.groups(known, k, *unknown))
            feasible = []
            for labels in product([self.early, self.late, self.neutral], repeat=2):
                complete = known + [x._replace(label=group) for x in labels]
                # Any unjudged nonvotes are unreachable in the first example.
                a = [x for x in complete if x.label]
                b = [x for x in complete if not x.label]
                feasible.append(mean(review.outcomes((u+v)[:k], 2, 8)["both"]
                                     for u in permutations(a) for v in permutations(b)))
            self.assertAlmostEqual(lo, min(feasible))
            self.assertAlmostEqual(hi, max(feasible))

    def test_common_ideal_and_gap_extrema(self):
        known = [self.early, self.neutral._replace(label="keep"), self.neutral]
        v = known[:2]
        # Use ten returned items so the missing votes can genuinely be outside V.
        v = v + [self.late]*8
        full = v + [self.neutral]
        lo, hi = review.gap_bounds(v, full, True, 2)
        possible = []
        for grades in product(range(3), repeat=2):
            union = full + [self.late._replace(grade=g) for g in grades]
            ideal = review.dcg(sorted([x.grade for x in union], reverse=True)[:10])
            # Linearity gives each rank the mean gain of all twelve.
            random_dcg = review.dcg([1]*10)*mean(2**x.grade-1 for x in union if x.label)
            possible.append((review.dcg([x.grade for x in v])-random_dcg)/ideal)
        self.assertAlmostEqual(lo, min(possible))
        self.assertAlmostEqual(hi, max(possible))

    def test_speakers_times_and_phase_are_distinct_constraints(self):
        b, a = self.early, self.late
        self.assertEqual(review.outcomes([b, a], 2, 8), dict(both=1, timed_pair=1, two_per_phase=0))
        self.assertEqual(review.outcomes([b, a._replace(time=7)], 2, 8)["timed_pair"], 0)
        self.assertEqual(review.outcomes([b, a._replace(speaker="one")], 2, 8)["timed_pair"], 0)
        self.assertEqual(review.outcomes([b, a._replace(phase="T")], 2, 8)["both"], 0)
        self.assertEqual(review.outcomes([b, b, a, a], 2, 8)["two_per_phase"], 0)
        self.assertEqual(review.outcomes([b, b._replace(speaker="u"), a, a._replace(speaker="v")],
                                         2, 8)["two_per_phase"], 1)

    def test_opposite_is_selected_by_parsed_label_only(self):
        second = self.late._replace(phase="C", grade=0)
        self.assertEqual(review.promote_opposite([self.early, self.early, second]),
                         [self.early, second, self.early])
        self.assertEqual(review.promote_opposite([self.neutral]), [self.neutral])
        self.assertEqual(review.promote_opposite([self.early, self.neutral]), [self.early, self.neutral])


if __name__ == "__main__":
    unittest.main()
