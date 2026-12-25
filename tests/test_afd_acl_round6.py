"""Small synthetic discussions for the sixth internal review. No corpus needed."""
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review_afd_acl_round6 as r
from review_afd_acl_round6 import Cue


class ReviewSixTests(unittest.TestCase):
    def test_display_and_pair_with_ties(self):
        cues = [Cue(v, t, i, 1) for i, (v, t) in enumerate(
            [(1, 5), (-1, 1), (0, 0), (1, 1), (-1, 3), (0, 0), (1, 2)])]
        ids = [6, 1, 4, 3, 0, 5, 2]
        self.assertEqual(r.display(ids, cues), [1, 0, 3, 4, 6, 2, 5])
        self.assertEqual(r.display(ids, cues, "pair"), [1, 0, 6, 4, 3, 2, 5])
        self.assertEqual(r.display([3], cues, "pair"), [3])
        self.assertEqual(r.display([], cues), [])

    def test_depth_and_movement(self):
        self.assertIsNone(r.depth([0, 1, 2, 3], "TBB-"))
        self.assertEqual(r.depth([2, 1, 0], "ATB"), 3)
        self.assertEqual(r.movement(None, None), ("absent", 0))
        self.assertEqual(r.movement(3, 5), ("later", -2))
        self.assertEqual(r.movement(7, 3), ("sooner", 4))
        self.assertEqual(r.movement(5, 5), ("equal", 0))
        with self.assertRaises(ValueError):
            r.movement(None, 5)

    def test_identification_and_time(self):
        cues = [Cue(1, i, i, i%2+1) for i in range(4)]
        self.assertTrue(r.strict(range(4), "BBAA", cues, (1, 2)))
        self.assertFalse(r.strict(range(4), "BBAA", cues, (0, 2)))
        self.assertFalse(r.strict(range(4), "BBAA", cues, (1, 3)))
        for missing in (0, 2):
            cues[0] = cues[0]._replace(speaker=missing)
            self.assertFalse(r.strict(range(4), "BBAA", cues, (1, 2)))

    def test_partition(self):
        # The last speaker can be absent, barred by the vote quota, or displaced by order.
        for last, vote, cause in ((0, 1, "absent"), (6, 0, "quota"), (6, 1, "order")):
            cues = [Cue(1, i, i, i+1) for i in range(6)]
            cues[-1] = Cue(vote, 5, 5, last)
            row = r.score(list(range(6)), "BBTTAA", cues, (1, 4))
            self.assertEqual(row[cause], 1)
            self.assertEqual(sum(row[k] for k in ("absent", "quota", "order", "two5")), 1)

    def test_feasible_against_all_admissible_orders(self):
        for size in (4, 5, 6, 7):
            for quota in range(size+1):
                cues = [Cue(int(i < quota), i, i, i+1) for i in range(size)]
                phases = "BB"+"T"*(size-4)+"AA"
                limits = (1, size-2)
                oracle = any(r.strict(p[:5], phases, cues, limits) for p in permutations(range(size))
                             if all(i < quota for i in p[:quota]))
                self.assertEqual(r.feasible(range(size), phases, cues, limits), oracle)

    def test_reference_diagnostic_uses_open_times(self):
        cues = [Cue(v, t, i, 1) for i, (t, v) in enumerate(
            [(0, 1), (1, 1), (2, -1), (3, -1), (4, 1), (5, 0)])]
        self.assertEqual("".join(r.proxy(cues, {"old": 1, "limits": [1, 2]})), "B--A--")


if __name__ == "__main__":
    unittest.main()
