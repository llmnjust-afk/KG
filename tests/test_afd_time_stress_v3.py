"""Offline synthetic tests of vote-only recovery, denominators and paired counts."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import stress_afd_time_v3 as stress


class RecoveryStressTests(unittest.TestCase):
    def test_baseline_mass_and_reference_check(self):
        scores = stress.evaluate_length(6)
        base = scores[stress.BASE]
        self.assertEqual(base["strict_hit_rate"], 9**6 / (5 * 10**6))
        for k, r in (("markov_65", .65), ("markov", .8), ("markov_90", .9)):
            self.assertAlmostEqual(base[f"fpr_{k}"], r**4 * (1 - r))
        self.assertEqual(base, scores[stress.GUARD])
        self.assertEqual(scores[stress.FULL], scores[stress.VOTES])
        extra = scores[stress.VOTES]["vs_base"]
        self.assertEqual(extra["hits_lost"], 0)
        self.assertEqual(extra["returns_lost"], 0)
        self.assertAlmostEqual(scores[stress.VOTES]["fpr_fair"] - base["fpr_fair"],
                               extra["extra_fpr_fair"])
        old = {k: v for k, v in base.items() if k != "vs_base"}
        ref = {"by_length": {"6": {stress.BASE: old}}}
        self.assertEqual(stress.check_reference({6: scores}, {}, ref), 7)
        old["fpr_fair"] = 1
        with self.assertRaisesRegex(ValueError, "Historical baseline mismatch"):
            stress.check_reference({6: scores}, {}, ref)

    def test_new_returns_and_strict_hits_are_distinct(self):
        with patch.object(stress.sim, "REPEATS", 3):
            for cut in (3, None):
                rows = []
                for m in stress.METHODS:
                    for i in range(3):
                        active = m in (stress.FULL, stress.VOTES) or i == 0
                        rows.append({"method": m, "repeat": i, "pred_cut": 3 if active else None,
                                     "target_label": "neg_to_pos" if cut else "none",
                                     "pred_label": ("neg_to_pos" if i < 2 else "pos_to_neg") if active else "none"})
                delta = stress.paired_summary(rows, cut)[stress.VOTES]["vs_base"]
                self.assertEqual(delta["returns_added"], 2)
                if cut:
                    self.assertEqual(delta["hits_gained"], 1)
                    self.assertEqual(delta["hits_among_added_returns"], 1)
                else:
                    self.assertEqual(delta["extra_false_alarms"], 2)

    def test_recovery_cannot_retime_a_baseline_return(self):
        obs = stress.short.series([1] * 4 + [-1] * 4)
        predictions = {m: SimpleNamespace(label="pos_to_neg", time=obs[4].published_at)
                       for m in stress.METHODS}
        for m in (stress.FULL, stress.VOTES):
            predictions[m].time = obs[5].published_at
        with patch.object(stress, "compare_recall_variants", return_value=predictions), \
                self.assertRaisesRegex(ValueError, "changed an existing"):
            stress.predictions(obs)

    def test_existing_output_fails_before_loading_inputs(self):
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "new directory"):
            stress.run(Path(tmp))


if __name__ == "__main__":
    unittest.main()
