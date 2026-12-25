"""Small offline checks for the AfD timing experiment. No real labels required."""

from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_afd_time_dev as dev
from exhaust_afd_time_detector import evaluate_length, series
from kgor.afd_detection import compare_scans


class TimingEvaluationTests(unittest.TestCase):
    def test_exact_tails_inclusive_and_short_series_power(self):
        obs = series((1, 1, 1, -1, -1, -1))
        scans = compare_scans(obs, rng=None)
        for method in ("cusum_m2", "cusum_m2_sustained"):
            self.assertEqual(scans[method].p_value, 2 / 20)
            self.assertEqual(scans[method].time, obs[3].published_at)
        self.assertTrue(all(x["returned_if_change"] == 0 for x in evaluate_length(5).values()))
        report = evaluate_length(6)["cusum_m2_sustained"]
        # Only DDDKKK and KKKDDD pass the exact test. The true cut must be 3.
        self.assertEqual(report["fpr_fair"], 2 / 64)
        self.assertEqual(report["strict_hit_rate"], 9**6 / (5 * 10**6))
        self.assertEqual(report["fpr_markov"], 4**4 / 5**5)

    def test_new_short_cases_do_not_advance_historical_rng(self):
        settings = dev.Settings(3, 4, 0.35, 2, 5, 999, 0.1, 7, 13)
        rng, control = np.random.default_rng(13), np.random.default_rng(13)
        short = series([1] * 4 + [-1] * 4)
        long = series([1] * 6 + [-1] * 6)
        result = dev.replay(short, "12", settings, 0.1, rng)
        self.assertEqual(rng.bit_generator.state, control.bit_generator.state)
        self.assertIsNotNone(result["cusum_m2"].time)
        dev.replay(long, "13", settings, 0.1, rng)
        dev.cusum(long, settings, control)
        self.assertEqual(rng.bit_generator.state, control.bit_generator.state)

    def test_inclusive_endpoints_direction_and_distinct_denominators(self):
        obs = series([1] * 3 + [-1] * 3)
        scan = compare_scans(obs, rng=None)["cusum_m2"]
        times = {o.obs_id: o.published_at for o in obs}

        def row(did, direction, status="located", first="2", last="3", prediction=scan):
            label = {"direction": direction, "interval_status": status,
                     "interval_start_event_id": first, "interval_end_event_id": last}
            return dev.case_row(did, "synthetic", "cusum_m2", obs, prediction, label, times)

        rows = [row("1", "delete_to_keep"), row("2", "delete_to_keep", first="3", last="4"),
                row("3", "keep_to_delete"), row("4", "delete_to_keep", prediction=replace(scan, p_value=1)),
                row("5", "delete_to_keep", status="uncertain"), row("6", "no_clear_flip", status="none")]
        result = dev.summarize(rows)
        self.assertEqual([x["strict_hit"] for x in rows], [True, True, False, False, None, None])
        self.assertEqual(result["n"], 6)
        self.assertEqual(result["located_reference_count"], 4)
        self.assertEqual(result["reachable"], 4)
        self.assertEqual(result["returned_times"], 3)
        self.assertEqual(result["direction_and_interval_hits"], 2)
        self.assertEqual((result["false_alarms"], result["negatives"]), (1, 1))
        self.assertEqual(dev.compare_to_baseline(rows, rows), {"gained": [], "lost": []})
        with self.assertRaises(ValueError):
            row("7", "delete_to_keep", first="4", last="3")

    def test_existing_output_is_never_overwritten(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "new directory"):
                dev.run(Path(tmp))


if __name__ == "__main__":
    unittest.main()
