"""Independent checks of the anonymized scoring example. No corpus needed."""
from itertools import permutations, product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import afd_acl_display as scoring


class PositionTests(unittest.TestCase):
    def test_all_short_phase_sequences(self):
        for length in range(1, 7):
            order = list(range(length))
            for phases in product("BAT", repeat=length):
                labels = [scoring.Judgment(2, p, i+1) for i,p in enumerate(phases)]
                def stopping(indices):
                    return next((k for k in range(1, length+1)
                                 if {"B", "A"} <= {phases[i] for i in indices[:k]}), length)
                self.assertEqual(scoring.savings(order, order[::-1], labels), stopping(order)-stopping(order[::-1]))

    def test_success_at_last_is_distinct_from_absence(self):
        order = [0, 1, 2]
        x = [scoring.Signal(True, i, i) for i in order]
        y = [scoring.Judgment(2, phase, 1) for phase in "BTA"]
        ok = scoring.evaluate(order, x, y, 0, 2)
        y[-1] = scoring.Judgment(1, "A", 1)
        missing = scoring.evaluate(order, x, y, 0, 2)
        self.assertEqual((ok["count"], missing["count"]), (3, 3))
        self.assertEqual((ok["b5"], missing["b5"]), (1, 0))

    def test_two_distinct_speakers_per_side(self):
        x = [scoring.Signal(True, t, t) for t in range(5)]
        y = [scoring.Judgment(2, p, s) for p, s in zip("BBTAA", (1, 2, 3, 1, 2))]
        self.assertTrue(scoring.two(range(5), x, y, 1, 3))
        for s in (0, 1):
            y[-1] = scoring.Judgment(2, "A", s)
            self.assertFalse(scoring.two(range(5), x, y, 1, 3))

    def test_vote_quota_against_permutations(self):
        for nv in range(7):
            x = [scoring.Signal(i < nv, i, i) for i in range(6)]
            y = [scoring.Judgment(2, p, i+1) for i,p in enumerate("BBTTAA")]
            expected = set()
            for ids in permutations(range(6)):
                if any(i >= nv for i in ids[:nv]):
                    continue
                if {0, 1, 4, 5} <= set(ids[:5]):
                    expected.add(tuple(sorted(ids[:5])))
            self.assertEqual(set(scoring.feasible_sets(range(6), x, y, 1, 4)), expected)

    def test_pair_keeps_remaining_order_and_resets(self):
        x = [scoring.Signal(i < 4, 0, i) for i in range(8)]
        ids = [1, 5, 4, 2, 3, 7, 0, 6]
        self.assertEqual(scoring.display(ids, x, "pair"), [0, 3, 1, 2, 4, 7, 5, 6])
        self.assertEqual(scoring.display(ids[::-1], x, "alternate"), [0, 3, 1, 2, 4, 7, 5, 6])
        self.assertEqual(scoring.display(ids[::-1], x, "pair"), [0, 3, 2, 1, 4, 7, 6, 5])

    def test_changed_membership_and_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            scoring.savings([0, 1], [2, 0], [])
        with self.assertRaises(ValueError):
            scoring.display([0, 0], [scoring.Signal(True, 1, 1)], "alternate")


if __name__ == "__main__":
    unittest.main()
