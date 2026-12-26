"""Offline checks of the study's post hoc controls with invented votes."""
from itertools import combinations, product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import afd_acl_posthoc as p
import verify_afd_diagnostics as v


class PostHocTests(unittest.TestCase):
    def setUp(self):
        self.signals = [p.Signal(True, i, i) for i in range(8)]
        self.order = [6, 5, 4, 7, 3, 1, 2, 0]

    def test_exhaustive_stance_constraint(self):
        for labels in product(("keep", "delete"), repeat=7):
            c = p.controls([3, 1, 6, 2, 4, 5, 0], self.signals[:7], labels)
            good = [s for s in combinations(range(7), 5) if 0 in s and 6 in s
                    and 2 <= sum(labels[i] == "keep" for i in s) <= 3]
            self.assertEqual(c.quota_feasible, bool(good))
            for rule, order in [(c.quota_pair, [0, 6, 3, 1, 2, 4, 5]), (c.quota_alt, [0, 6, 1, 5, 2, 4, 3])]:
                # Maximize the bit mask of retained ranks, from most to least preferred.
                optimal = max(good, key=lambda s: sum(1 << (6-order.index(i)) for i in s)) if good else order[:5]
                self.assertEqual(rule, tuple(i for i in order if i in optimal))

    def test_change_can_be_in_either_direction(self):
        for split, side in ((3, "earlier"), (5, "later")):
            c = p.controls(self.order, self.signals, ["delete"]*split + ["keep"]*(8-split))
            j = [p.Judgment(2, "B" if i < split else "A", i+1) for i in range(8)]
            j[1 if split == 3 else 6] = p.Judgment(1, "T", 0)
            row = p.assess(c, self.signals, j, split-1, split)
            self.assertEqual(row["fifth"], "choice_matters_"+side)
            self.assertEqual((row["two_pairs"], row["alternate"]), (int(split == 5), int(split == 3)))

    def test_four_votes_open_a_new_group(self):
        flags = [p.Signal(i < 4, i, i) for i in range(7)]
        labels = ["keep", "delete"]*2+[None]*3
        c = p.controls([1, 2, 3, 0, 6, 4, 5], flags, labels)
        self.assertEqual(c.pair[-1], 4)
        self.assertEqual(c.two_pairs, c.alternate)
        self.assertEqual(set(c.choices), {4, 5, 6})
        self.assertEqual(c.quota_pair, c.pair)

    def test_ties_and_short_lists(self):
        s = [p.Signal(True, 2, i) for i in range(4)]
        c = p.controls([2, 1, 3, 0], s, ["delete"]*4)
        self.assertEqual(c.alternate, (0, 3, 1, 2))
        self.assertEqual(c.choices, ())
        self.assertFalse(c.quota_feasible)
        self.assertEqual(p.classify(c, s, [p.Judgment(2, "A", i+1) for i in range(4)], 0, 1), "no_completion")

    def test_intersection_preserves_identity_rules(self):
        a = [p.Judgment(2, phase, i+1) for i, phase in enumerate("BBTAA")]
        b = a.copy()
        b[1] = p.Judgment(2, "A", 2)
        b[3] = p.Judgment(1, "A", 4)
        joint = p.intersection(a, b)
        self.assertEqual([x.grade for x in joint], [2, 0, 0, 0, 2])
        self.assertEqual([x.speaker for x in joint], [1, 2, 3, 4, 5])
        b[1] = p.Judgment(2, "A", 3)
        with self.assertRaises(ValueError):
            p.intersection(a, b)

    def test_no_extra_speaker_for_repeated_votes(self):
        c = p.controls(self.order, self.signals, ["keep"]*4+["delete"]*4)
        j = [p.Judgment(2, "B" if i < 4 else "A", i+1) for i in range(8)]
        self.assertEqual(p.classify(c, self.signals, j, 3, 4), "four_sufficient")
        j[:4] = [p.Judgment(2, "B", 1)]*4
        self.assertEqual(p.classify(c, self.signals, j, 3, 4), "no_completion")

    def test_every_remaining_item_works(self):
        labels = ["delete"]*4+["keep"]*2
        signals = self.signals[:6]
        c = p.controls(list(range(6)), signals, labels)
        j = [p.Judgment(2, "B" if i < 4 else "A", i+1) for i in range(6)]
        j[1] = p.Judgment(2, "B", 1)
        self.assertEqual(p.classify(c, signals, j, 3, 4), "all_complete_needs_fifth")

    def test_bad_flags_and_prefixes(self):
        for labels in (["keep"]*7+[None], ["invalid"]*8, []):
            with self.assertRaises(ValueError):
                p.controls(self.order, self.signals, labels)
        with self.assertRaises(ValueError):
            p.quota([0, 1, 1], ["keep", "delete"])

    def test_interpolated_percentiles(self):
        lo, hi = v.limits({-1: 1, 0: 2, 1: 1}, 2, draws=4)
        self.assertAlmostEqual(lo, -46.25)
        self.assertAlmostEqual(hi, 46.25)
        for h in ({0: 3}, {-4: 2, 1: 2}, {1: -1, 0: 5}):
            with self.assertRaises(ValueError):
                v.limits(h, 2, draws=4)

    def test_aggregate_integrity(self):
        values = dict(gain=2, loss=1, both=1, neither=0, n=4, base=2, comparison=3, delta_pp=25)
        self.assertEqual(v.paired(values), (2, 1, 1, 0))
        with self.assertRaises(ValueError):
            v.paired(dict(values, base=3))
        with self.assertRaises(ValueError):
            v.index([values, values], "n")


if __name__ == "__main__":
    unittest.main()
