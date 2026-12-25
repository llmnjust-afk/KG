"""Independent checks of the pair-block scan against labelled permutations."""

from itertools import combinations, permutations, product
from math import comb
import unittest

import numpy as np

from kgor.afd_blocks import exact_pair_block_p


def enumerated_tails(votes, cuts):
    n = len(votes)

    def statistic(order):
        return max((abs(n * sum(order[:k]) - k * sum(order)) for k in cuts), default=0)

    observed = statistic(votes)
    tails = []
    for offset in ((1, 0) if n % 2 else (0,)):
        starts = range(offset, n - 1, 2)
        hits = total = 0
        for order in permutations(starts):
            indices = list(range(offset))
            for i in order:
                indices.extend([i, i + 1])
            if len(indices) < n:
                indices.append(n - 1)
            hits += statistic([votes[i] for i in indices]) >= observed
            total += 1
        tails.append(hits / total)
    return tails


class ExactPairBlockTests(unittest.TestCase):
    def test_every_short_series_and_candidate_subset(self):
        for n in range(2, 8):
            for votes in product((-1, 1), repeat=n):
                for count in range(n):
                    for cuts in combinations(range(1, n), count):
                        expected = max(enumerated_tails(votes, cuts))
                        self.assertEqual(exact_pair_block_p(votes, cuts), expected, (votes, cuts))

    def test_odd_uses_larger_tail_in_either_orientation(self):
        votes = [1, 1, -1, -1, 1]
        cuts = range(1, 5)
        self.assertEqual(enumerated_tails(votes, cuts), [0.5, 1.0])
        self.assertEqual(enumerated_tails(votes[::-1], cuts), [1.0, 0.5])
        self.assertEqual(exact_pair_block_p(votes, cuts), 1.0)
        self.assertEqual(exact_pair_block_p(votes[::-1], cuts), 1.0)

    def test_four_types_with_duplicates_and_irregular_cuts(self):
        votes = [1, 1, 1, -1, 1, 1, -1, 1, -1, -1, -1, -1]
        cuts = [9, 3, 4, 3, 6, 7]
        expected = max(enumerated_tails(votes, cuts))
        self.assertEqual(exact_pair_block_p(votes, cuts), expected)
        self.assertEqual(exact_pair_block_p(-np.array(votes), np.array(cuts)), expected)
        self.assertEqual(exact_pair_block_p(votes[::-1], [len(votes) - k for k in cuts]), expected)

    def test_long_separated_runs(self):
        # Only a perfectly sorted order can attain the full observed peak.
        self.assertEqual(exact_pair_block_p([1] * 22 + [-1] * 22, range(1, 44)), 2 / comb(22, 11))
        self.assertEqual(exact_pair_block_p([1] * 23 + [-1] * 22, range(1, 45)), 1 / comb(22, 11))

    def test_degenerate_series_and_zero_peak(self):
        self.assertEqual(exact_pair_block_p([], []), 1.0)
        self.assertEqual(exact_pair_block_p([-1, 1], []), 1.0)
        self.assertEqual(exact_pair_block_p([1, 1, 1], [1, 2]), 1.0)
        self.assertEqual(exact_pair_block_p([1, -1, -1, 1], [2]), 1.0)
        self.assertEqual(exact_pair_block_p([1, -1] * 5, range(1, 10)), 1.0)

    def test_invalid_inputs_before_degenerate_shortcuts(self):
        for vote in (0, 2, -2, True, 1.0, "1", None):
            with self.subTest(vote=vote), self.assertRaises(ValueError):
                exact_pair_block_p([1, vote], [])
        for cut in (-1, 0, 2, 3, 1.0, True, "1", None):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                exact_pair_block_p([1, 1], [cut])


if __name__ == "__main__":
    unittest.main()
