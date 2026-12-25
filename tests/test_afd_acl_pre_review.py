"""Small cases for the pre-review audit. No access to real discussions is needed."""
from itertools import product
from math import log2
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pre_review_afd_acl as review


def difference(left, right, grade):
    def dcg(scores):
        return sum((2**score - 1) / log2(pos + 2) for pos, score in enumerate(scores))
    a, b = (dcg(grade[key] for key in rank) for rank in [left, right])
    return (a - b) / dcg(sorted(grade.values(), reverse=True)[:10])


class PreReviewTests(unittest.TestCase):
    def test_stable_partition_does_not_change_membership(self):
        order = ["p", "x", "q", "y", "z"]
        moved = review.put_votes_first(order, {"x", "z", "outside"})
        self.assertEqual(moved, ["x", "z", "p", "q", "y"])
        self.assertEqual(order, ["p", "x", "q", "y", "z"])
        self.assertEqual(moved, review.put_votes_first(moved, {"x", "z"}))

    def test_updated_ideal_and_missing_contributions(self):
        left = list(range(10))
        grades = {i: (2 * i + 1) % 3 for i in range(12)}
        for u in range(7):
            right = list(range(11, 1, -1))
            unknown = list(range(20, 20 + u))
            for i, key in enumerate(unknown):
                right[[0, 7, 3, 8, 1, 9][i]] = key
            brute = [difference(left, right, {**grades, **dict(zip(unknown, scores))})
                     for scores in product(range(3), repeat=u)]
            lo, hi = review.new_list_bounds(left, right, grades)
            self.assertAlmostEqual(lo, min(brute))
            self.assertAlmostEqual(hi, max(brute))

    def test_fixed_lists_allow_losses_and_ties(self):
        left = list(range(10))
        grades = dict(enumerate([2] * 3 + [1] * 7))
        for a, b in [(left, left[::-1]), (left[::-1], left), (left, left)]:
            brute = [difference(a, b, {**grades, **dict(enumerate(scores, 10))})
                     for scores in product(range(3), repeat=4)]
            numerator = difference(a, b, grades) * review.ideal(grades.values())
            lo, hi = review.fixed_list_bounds(numerator, list(grades.values()), 4)
            self.assertAlmostEqual(lo, min(brute))
            self.assertAlmostEqual(hi, max(brute))

    def test_bootstrap_keeps_original_stratum_sizes(self):
        groups = {"0": "a", "1": "a", "2": "a", "3": "b"}
        data = {"0": .5, "1": .5, "2": .5, "3": -.5}
        self.assertEqual(review.paired(data, groups), [.25, .25, .25, 3, 0, 1])


if __name__ == "__main__":
    unittest.main()
