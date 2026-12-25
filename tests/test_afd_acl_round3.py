"""Synthetic checks for the third-round review. No private data required."""
from math import log2
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review_afd_acl_round3 as review


class ReviewTests(unittest.TestCase):
    def test_select_only_requested_batches_and_never_edited_labels(self):
        first, extra = {"items": [[2, "B", 0]]}, {"items": [[1, "C", 1]]}
        new = {"returned": [[1, "C"], [2, "A"]], "revised": [[0, "-"], [0, "-"]]}
        for a in (0, 1):
            for b in (0, 1):
                merged = review.select_items(first, extra, new, a, b)
                self.assertEqual(merged[0], [1, "C", 0] if a else [2, "B", 0])
                self.assertEqual(merged[1], [2, "A", 1] if b else [1, "C", 1])
        with self.assertRaises(ValueError):
            review.select_items(first, extra, {"returned": [[1, "C"]]}, True, True)

    def test_stable_order_and_ideal_include_unretrieved_grades(self):
        order = list(range(10))
        items = [[1, "C", 0], [2, "B", 1], [1, "C", 1]] + [[0, "-", 0]] * 7
        items += [[2, "A", 0]]
        result = review.reorder(order, items)
        ideal = 3 + 3 / log2(3) + 1 / log2(4) + 1 / log2(5)
        self.assertAlmostEqual(result[review.ND], (3 + 1 / log2(3) + 1 / log2(4)) / ideal)
        self.assertEqual(result[review.COVER[10]], 0)
        self.assertEqual(order, list(range(10)))

    def test_only_direct_earlier_and_later_count(self):
        items = [[2, "B", 1], [2, "T", 1], [1, "A", 1], [1, "C", 1], [0, "-", 1], [2, "A", 0]]
        result = review.reorder(list(range(6)), items)
        self.assertEqual(result[review.COVER[5]], 0)
        self.assertEqual(result[review.COVER[10]], 1)

    def test_equal_marginals_can_hide_gains_and_losses(self):
        def example(v, c):
            def score(both):
                return {review.ND: .7, review.COVER[5]: both, review.COVER[10]: 1}
            return {k: score(v if k == "V" else c) for k in ("C", "M", "V", "C_votes", "D_votes")}
        scores, contrasts = [], []
        review.summarize("test", "all", [example(1, 0), example(0, 1)], scores, contrasts)
        pair = next(x for x in contrasts if x["pair"] == "V-C")
        self.assertEqual((pair["both5_gained"], pair["both5_lost"]), (1, 1))
        self.assertEqual((pair["both10_gained"], pair["both10_lost"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
