"""Small synthetic checks for the fifth manuscript's numerical companion."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reproduce_afd_acl_v5 as replication
import check_afd_acl_v5 as manuscript


class FifthDraftTests(unittest.TestCase):
    def test_submitted_preserves_votes_empty_batches_and_approved_items(self):
        extras = [{"items": []}, {"items": [[0, "-", 1], [1, "C", 0]], "returns_time": 1}]
        snapshot = deepcopy(extras)
        before = replication.submitted_extras(extras, [[], [[2, "A"], [2, "B"]]])
        self.assertEqual(before[0]["items"], [])
        self.assertEqual(before[1]["items"], [[2, "A", 1], [2, "B", 0]])
        self.assertEqual(before[1]["returns_time"], 1)
        self.assertEqual(extras, snapshot)
        with self.assertRaises(ValueError):
            replication.submitted_extras(extras, [[], [[2, "A"]]])
        with self.assertRaises(ValueError):
            replication.submitted_extras(extras, [[], [[2, "A"], [1, "C"]]])

    def test_coverage_distinguishes_cutoffs_and_context(self):
        items = [[2, "B", 1], [2, "T", 0], [1, "A", 0], [0, "-", 0], [1, "C", 0], [2, "A", 1]]
        scores = replication.one_list(items, list(range(6)), 25)
        self.assertEqual((scores["both5"], scores["both10"]), (0, 1))
        reordered = replication.one_list(items, [0, 5, 1, 2, 3, 4], 25)
        self.assertEqual((reordered["both5"], reordered["both10"]), (1, 1))
        self.assertGreater(reordered["ndcg10"], scores["ndcg10"])

    def test_table_check_detects_wrong_coverage_despite_identical_ndcg(self):
        row = r"\neural & .9134 & .9411 & $36\to43$ \\"
        values = (r"\neural", ".9134", ".9411", r"$36\to43$")
        manuscript.require_row(row, *values)
        with self.assertRaises(ValueError):
            manuscript.require_row(row.replace("43", "45"), *values)


if __name__ == "__main__":
    unittest.main()
