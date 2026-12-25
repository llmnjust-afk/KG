"""Check the round-seven analysis on synthetic lists, with no archived data."""
from itertools import permutations, product
from pathlib import Path
from statistics import mean
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from review_afd_acl_round7 import Judgment, Signal, exposed, uniform, vote_ceiling


class ReviewSevenTests(unittest.TestCase):
    def test_against_permutations_at_every_vote_quota(self):
        # Exhaust every permitted ordering. Count each prefix independently of the
        # production code's inclusion-exclusion formula and its subset scorer.
        labels = [Judgment(2, p, i + 1) for i, p in enumerate("BBTTAAA")]
        ids = [4, 5, 0, 3, 1, 2, 6]
        for n_votes in range(len(ids) + 1):
            signals = [Signal(i in ids[:n_votes], i, i) for i in range(7)]
            result = uniform(ids, signals, labels, 1, 4)
            stops, coverage, two = [], [], []
            for a, b in product(permutations(ids[:n_votes]), permutations(ids[n_votes:])):
                sequence = a + b
                first = min(sequence.index(i) for i in [0, 1])
                last = min(sequence.index(i) for i in [4, 5, 6])
                stops.append(max(first, last) + 1)
                prefix = set(sequence[:5])
                coverage.append(bool(prefix & {0, 1}) and bool(prefix & {4, 5, 6}))
                two.append({0, 1} <= prefix and len(prefix & {4, 5, 6}) >= 2)
            for key, values in [("inspect", stops), ("both5", coverage), ("two5", two)]:
                self.assertAlmostEqual(result[key], mean(values), msg=(n_votes, key))

    def test_missing_side_costs_whole_list(self):
        x = [Signal(True, i, i) for i in range(3)]
        y = [Judgment(2, "B", 1), Judgment(2, "T", 2), Judgment(1, "A", 3)]
        self.assertEqual(uniform([1, 0, 2], x, y, 0, 2), dict(inspect=3, both5=0, two5=0))
        self.assertEqual(exposed([1, 0, 2], y, [4, 5, 6]), 15)

    def test_short_list_speaker_and_boundary_conditions(self):
        x = [Signal(False, i, i) for i in range(4)]
        y = [Judgment(2, p, i % 2 + 1) for i, p in enumerate("BBAA")]
        self.assertEqual(uniform(range(4), x, y, 1, 2)["two5"], 1)
        self.assertEqual(uniform(range(4), x, y, 0, 2)["two5"], 0)
        for s in (0, 1):
            y[1] = Judgment(2, "B", s)
            result = uniform(range(4), x, y, 1, 2)
            self.assertEqual((result["both5"], result["two5"]), (1, 0))

    def test_fewer_positions_can_expose_more_text(self):
        y = [Judgment(2, p, i + 1) for i, p in enumerate("BTAA")]
        costs = [1, 2, 3, 20]
        self.assertEqual(exposed([0, 1, 2, 3], y, costs), 6)
        self.assertEqual(exposed([0, 3, 2, 1], y, costs), 21)

    def test_success_on_last_rank_still_counts(self):
        x = [Signal(i < 2, i, i) for i in range(3)]
        y = [Judgment(2, p, i + 1) for i, p in enumerate("BBA")]
        self.assertEqual(uniform([0, 1, 2], x, y, 0, 2), dict(inspect=3, both5=1, two5=0))

    def test_invalid_candidate_sets(self):
        x = [Signal(True, i, i) for i in range(11)]
        y = [Judgment(2, "B", i + 1) for i in range(11)]
        for ids in ([], [0, 0], list(range(11))):
            with self.assertRaises(ValueError):
                uniform(ids, x, y, 0, 2)

    def test_changing_membership_can_supply_a_second_speaker(self):
        x = [Signal(i != 6, i, i) for i in range(7)]
        y = [Judgment(2, p, i + 1) for i, p in enumerate("BBTTAAA")]
        self.assertEqual(vote_ceiling([0, 1, 2, 3, 4, 6], x, y, 1, 4), (1, (1, 0)))
        self.assertEqual(vote_ceiling(range(7), x, y, 1, 4), (6, (1, 1)))
        # A non-vote cannot stand in for the missing side when five votes exist.
        y[4] = y[5] = Judgment(2, "T", 5)
        self.assertEqual(vote_ceiling(range(7), x, y, 1, 4), (6, (0, 0)))

    def test_five_vote_bound_rejects_sparse_and_repeated_candidates(self):
        x = [Signal(i < 4, i, i) for i in range(5)]
        y = [Judgment(2, p, i + 1) for i, p in enumerate("BBAAA")]
        for ids in (range(5), [0, 1, 2, 3, 3, 4]):
            with self.assertRaises(ValueError):
                vote_ceiling(ids, x, y, 1, 2)


if __name__ == "__main__":
    unittest.main()
