"""Synthetic checks of the retrospective round-five review. No dataset required."""
from itertools import combinations, permutations, product
from pathlib import Path
from statistics import mean
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review_afd_acl_round5 as review
from review_afd_acl_round5 import Entry


class FifthReviewTests(unittest.TestCase):
    def test_all_groups_and_lengths(self):
        for length in range(1, 12):
            ids = [str(i) for i in range(length)]
            times = {i: int(i) for i in ids}
            for votes in range(length+1):
                # Independently index into an ascending block, with each group starting at its own left.
                want = []
                for block in (ids[:votes], ids[votes:]):
                    want.extend(block[n//2 if n % 2 == 0 else -(n//2)-1] for n in range(len(block)))
                self.assertEqual(review.ends(ids[::-1], times, set(ids[:votes])), want)

    def test_time_ties_and_vote_polarity(self):
        times = {"2": 5, "1": 5, "3": 5, "4": 6, "5": 0}
        for keys in permutations(times):
            self.assertEqual(review.ends(keys, times, {"2": "delete", "1": "keep", "3": "delete"}),
                             ["1", "3", "2", "5", "4"])

    def test_fixed_prefix_and_opposite(self):
        v = {"a": "keep", "b": "keep", "c": "delete"}
        self.assertEqual(review.opposite(list("abcde"), v), list("acbde"))
        self.assertEqual(review.opposite(list("abde"), v), list("abde"))
        with self.assertRaises(ValueError):
            review.fixed_membership(list("adcb"), v, dict(zip("abcd", range(4))))

    def test_exact_expectation_vs_enumeration(self):
        pool = {i: Entry("keep", str(i), i, 2 if i != 4 else 1, p) for i, p in enumerate("ABTBBBACA")}
        for split in range(10):
            groups = [list(range(split)), list(range(split, 9))]
            for k in range(1, 10):
                sizes = [min(k, split), max(0, k-split)]
                samples = product(*(combinations(g, n) for g, n in zip(groups, sizes)))
                actual = mean(int({"B", "A"} <= {pool[j].phase for j in a+b if pool[j].grade == 2})
                              for a, b in samples)
                self.assertAlmostEqual(review.coverage_expectation(groups, pool, k), actual)

    def test_only_aligned_direct_transitions_can_receive_dual_credit(self):
        pool = {1: Entry("delete", "a", 1, 2, "T"), 2: Entry("delete", "b", 2, 2, "T"),
                3: Entry("keep", "c", 3, 1, "T"), 4: Entry("", "d", 4, 2, "A")}
        labels = {i: e.label for i, e in pool.items() if e.label}
        anchors = {1: ("B", "delete"), 2: ("A", "keep"), 3: ("A", "keep"),
                   4: ("A", "keep"), 5: ("A", "keep")}
        alt = review.endpoint_variant(pool, labels, anchors, "dual")
        self.assertEqual([x.phase for x in alt.values()], list("BTTA"))
        omitted = review.endpoint_variant(pool, labels, anchors, "omit")
        self.assertEqual([x.phase for x in omitted.values()], list("TTTT"))
        self.assertEqual([x.phase for x in pool.values()], list("TTTA"))
        self.assertEqual([x.grade for x in alt.values()], [x.grade for x in pool.values()])

    def test_reference_proxy_is_strict(self):
        votes = dict(enumerate(["delete", "delete", "keep", "keep", "keep", "delete"]))
        times = dict(enumerate([1, 2, 3, 3, 4, 5]))
        pool = {i: Entry(votes[i], str(i), times[i], 2, s) for i, s in enumerate("BTTTAA")}
        counts = review.diagnostic({1: ("B", "delete"), 2: ("A", "keep")}, pool, votes, times, (2, 3))
        self.assertEqual(counts["proxy_side"], 2)
        self.assertEqual(counts["matching_side"], 2)
        self.assertEqual(counts["observed_side"], 3)
        self.assertEqual(counts["agreement_including_neither"], 5)


if __name__ == "__main__":
    unittest.main()
