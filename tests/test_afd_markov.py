"""Cross-check the Markov scan against all binary sequences, both initial signs."""

from fractions import Fraction
from itertools import combinations, product
import unittest

from kgor.afd_markov import exact_markov_p


def enumerated_tails(n, cuts, repeat):
    def score(order):
        return max((abs(n * sum(order[:k]) - k * sum(order)) for k in cuts), default=0)

    scores = {}
    masses = {}
    for order in product((-1, 1), repeat=n):
        mass = Fraction(1, 2)
        for a, b in zip(order, order[1:]):
            mass *= repeat if a == b else 1 - repeat
        peak = scores[order] = score(order)
        masses[peak] = masses.get(peak, 0) + mass
    tails = {x: float(sum(p for y, p in masses.items() if y >= x)) for x in masses}
    return {order: tails[x] for order, x in scores.items()}


class ExactMarkovTests(unittest.TestCase):
    def test_every_short_series_and_cut_subset(self):
        for n in range(2, 7):
            for count in range(n):
                for cuts in combinations(range(1, n), count):
                    for p in (0, Fraction(1, 5), Fraction(1, 2), Fraction(4, 5), 1):
                        for votes, expected in enumerated_tails(n, cuts, p).items():
                            self.assertEqual(exact_markov_p(votes, cuts, repeat=float(p)),
                                             expected, (votes, cuts, p))

    def test_unconditional_ties_and_decimal_boundary(self):
        # Both sign orders contribute, while the constant series do not.
        self.assertEqual(exact_markov_p([1, -1], [1]), 0.2)
        self.assertEqual(exact_markov_p([1, -1], [1], repeat=0.9), 0.1)
        self.assertEqual(exact_markov_p([-1, 1], [1], repeat=0.5), 0.5)

    def test_symmetry_and_duplicate_cuts(self):
        votes = [-1, 1, 1, 1, -1, -1, -1, 1]
        p = exact_markov_p(votes, [1, 2, 4])
        self.assertEqual(exact_markov_p([-v for v in votes], [4, 2, 1, 4]), p)
        self.assertEqual(exact_markov_p(votes[::-1], [4, 6, 7]), p)

    def test_tiny_tail(self):
        # Only two complementary runs of 22 identical votes each reach this peak.
        votes = [1] * 22 + [-1] * 22
        self.assertEqual(exact_markov_p(votes, range(1, 44), repeat=0.1), 9e-43)

    def test_no_evidence_for_change(self):
        for votes, cuts in (([], []), ([1], []), ([-1, 1], []),
                            ([1, 1, 1], [1, 2]), ([1, -1, -1, 1], [2])):
            self.assertEqual(exact_markov_p(votes, cuts), 1.0)

    def test_invalid_inputs_before_shortcuts(self):
        for vote in (0, 2, True, 1.0, "1", None):
            with self.subTest(vote=vote), self.assertRaises(ValueError):
                exact_markov_p([1, vote], [])
        for cut in (-1, 0, 2, 3, 1.0, True, "1", None):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                exact_markov_p([1, 1], [cut])
        for p in (-0.1, 1.1, float("inf"), float("nan"), True, "0.8", None):
            with self.subTest(repeat=p), self.assertRaises(ValueError):
                exact_markov_p([], [], repeat=p)


if __name__ == "__main__":
    unittest.main()
