"""Checks against enumeration of every order with fixed binary vote counts."""

from itertools import combinations, product
from math import comb
import unittest

from kgor.afd_permutation import exact_scan_p


def enumerated_p(votes, cuts):
    def statistic(order):
        n, total = len(order), sum(order)
        return max((abs(n * sum(order[:k]) - k * total) for k in cuts), default=0)

    observed = statistic(votes)
    tails = []
    for positive_positions in combinations(range(len(votes)), votes.count(1)):
        order = [1 if i in positive_positions else -1 for i in range(len(votes))]
        tails.append(statistic(order) >= observed)
    return sum(tails) / len(tails)


class ExactScanTests(unittest.TestCase):
    def test_every_short_binary_series_and_candidate_subset(self):
        for n in range(2, 7):
            for votes in product((-1, 1), repeat=n):
                for count in range(n):
                    for cuts in combinations(range(1, n), count):
                        self.assertEqual(exact_scan_p(votes, cuts), enumerated_p(votes, cuts),
                                         (votes, cuts))

    def test_inclusive_ties_and_scan_multiplicity(self):
        votes = [1, 1, 1, -1, -1]
        # One of ten orders is as extreme at cut 3. Its reversal also counts
        # if the scan admits cut 2.
        self.assertEqual(exact_scan_p(votes, [3]), 0.1)
        self.assertEqual(exact_scan_p(votes, [2, 3]), 0.2)
        self.assertEqual(exact_scan_p(votes, [3, 2, 3]), 0.2)

    def test_sign_and_time_reversal_symmetry(self):
        votes = [1, -1, 1, 1, -1, -1, 1, -1, -1]
        cuts = [1, 3, 4]
        expected = enumerated_p(votes, cuts)
        self.assertEqual(exact_scan_p([-v for v in votes], cuts), expected)
        self.assertEqual(exact_scan_p(votes[::-1], [len(votes) - k for k in cuts]), expected)

    def test_no_evidence_for_change(self):
        self.assertEqual(exact_scan_p([], []), 1.0)
        self.assertEqual(exact_scan_p([-1, 1], []), 1.0)
        self.assertEqual(exact_scan_p([1, 1, 1], [1, 2]), 1.0)
        self.assertEqual(exact_scan_p([1, -1, -1, 1], [2]), 1.0)

    def test_tiny_tail_is_not_rounded_to_zero(self):
        self.assertEqual(exact_scan_p([1] * 32 + [-1] * 32, range(1, 64)),
                         2 / comb(64, 32))

    def test_invalid_inputs_fail_before_degenerate_shortcuts(self):
        for vote in (0, 2, True, 1.0, "1", None):
            with self.subTest(vote=vote), self.assertRaises(ValueError):
                exact_scan_p([1, vote], [])
        for cut in (-1, 0, 2, 3, 1.0, True, "1", None):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                exact_scan_p([1, 1], [cut])


if __name__ == "__main__":
    unittest.main()
