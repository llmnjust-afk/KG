"""Small synthetic checks for exhaustive weighting and paired AfD timing comparisons."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import stress_afd_time_v2 as stress


class SyntheticTimingTests(unittest.TestCase):
    def test_short_order_masses_and_reference_check(self):
        scores = stress.evaluate_length(6)
        # Only DDDKKK and KKKDDD pass m2. With a fair first vote, the two
        # paths together have mass r**4 * (1-r) under a repeat probability r.
        m2 = scores["cusum_m2"]
        for key, r in (("markov_65", 0.65), ("markov", 0.8), ("markov_90", 0.9)):
            self.assertAlmostEqual(m2[f"fpr_{key}"], r**4 * (1 - r))
        self.assertEqual(m2["strict_hit_rate"], 9**6 / (5 * 10**6))
        old = {"by_length": {"6": stress.short.evaluate_length(6)}}
        self.assertEqual(stress.check_reference({6: scores}, old), 15)
        old["by_length"]["6"]["cusum_m5"]["fpr_stable"] = 1
        with self.assertRaisesRegex(ValueError, "Historical mismatch"):
            stress.check_reference({6: scores}, old)

    def test_paired_success_requires_both_direction_and_cut_or_negative_abstention(self):
        with patch.object(stress.sim, "REPEATS", 3):
            for cut, label in ((3, "neg_to_pos"), (None, "none")):
                rows = []
                for method in stress.METHODS:
                    # Baseline succeeds once, other methods twice on disjoint repeats.
                    for i in range(3):
                        correct = (method == "cusum_m5") == (i == 0)
                        rows.append({"method": method, "repeat": i, "target_label": label,
                                     "pred_label": label if correct else "pos_to_neg",
                                     "pred_cut": cut if correct else 3})
                scores = stress.paired_summary(rows, cut)
                self.assertEqual(scores["context"]["paired"]["cusum_m5"], {"gained": 2, "lost": 1})
                self.assertEqual(scores["context"]["returned"], 3 if cut else 1)
                with self.assertRaisesRegex(ValueError, "Incomplete paired"):
                    stress.paired_summary(rows[1:], cut)

    def test_no_overwrite(self):
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "new directory"):
            stress.run(Path(tmp))


if __name__ == "__main__":
    unittest.main()
