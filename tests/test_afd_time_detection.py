"""Synthetic tests for AfD scan timing, calibration and author corroboration."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from compare_afd_detectors import Settings, cusum
from kgor.afd_detection import compare_scans
from kgor.schema import Observation


def series(votes, *, minutes=None, authors=None):
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    observations = []
    for i, vote in enumerate(votes):
        dt = start + timedelta(minutes=i if minutes is None else minutes[i])
        observations.append(Observation(
            obs_id=str(i), author_id=f"u{i}" if authors is None else authors[i],
            subject_id="community", object_id="topic", stance={"K": -1, "D": 1}[vote],
            published_at=dt, available_at=dt, event_refs=[str(i)],
        ))
    return observations


def scan(obs, *, alpha=0.1, min_delta=0.35):
    return compare_scans(obs, rng=np.random.default_rng(13), permutations=199,
                         min_delta=min_delta, alpha=alpha)


class ScanTests(unittest.TestCase):
    def test_same_permutations_as_independent_historical_scans(self):
        obs = series("KKKKDDKDDDDDD", minutes=[0, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10])
        results = scan(obs[::-1])
        self.assertEqual(set(results), {"cusum_m1", "cusum_m2", "cusum_m3", "cusum_m5",
                                        "cusum_m2_sustained"})
        for m in (1, 2, 3, 5):
            with self.subTest(m=m):
                settings = Settings(bin_days=3, min_bin_obs=4, min_delta=0.35, penalty=2,
                                    min_segment_votes=m, permutations=199, max_val_fpr=0.1,
                                    tolerance_days=7, seed=13)
                old, p = cusum(obs, settings, np.random.default_rng(13))
                new = results[f"cusum_m{m}"]
                self.assertEqual(new.p_value, p)
                self.assertEqual(new.label, old.label if p <= 0.1 else "none")
                self.assertEqual(new.time, old.time if p <= 0.1 else None)

    def test_peak_ties_skip_simultaneous_votes_and_choose_earliest_cut(self):
        obs = series("DDDDKKKK", minutes=[0, 1, 2, 3, 3, 4, 5, 6])
        results = scan(obs, alpha=1)
        self.assertEqual(results["cusum_m5"].cuts, ())
        self.assertEqual(results["cusum_m3"].cuts, (3, 5))
        found = results["cusum_m2"]
        self.assertEqual(found.cuts, (2, 3, 5, 6))
        self.assertEqual(found.peak_cut, 3)
        self.assertEqual(found.time, obs[3].published_at)
        self.assertEqual(found.label, "pos_to_neg")

    def test_inclusive_null_ties_plus_one_and_alpha(self):
        # Two permutations tie the observed statistic. One has a smaller peak.
        rng = Mock()
        rng.permuted.return_value = np.array([[1, 1, 1, -1, -1, -1],
                                              [-1, -1, -1, 1, 1, 1],
                                              [1, -1, 1, -1, 1, -1]])
        obs = series("DDDKKK")
        found = compare_scans(obs, rng=rng, permutations=3, min_delta=2, alpha=0.75)
        rng.permuted.assert_called_once()
        for name in ("cusum_m1", "cusum_m2", "cusum_m3", "cusum_m2_sustained"):
            self.assertEqual(found[name].p_value, 0.75)
            self.assertEqual(found[name].label, "pos_to_neg")
            self.assertEqual(found[name].time, obs[3].published_at)
        rejected = compare_scans(obs, rng=rng, permutations=3, alpha=0.74)
        for name in ("cusum_m2", "cusum_m2_sustained"):
            self.assertEqual(rejected[name].label, "none")
            self.assertIsNone(rejected[name].time)
            self.assertEqual(rejected[name].reason, "permutation_p_above_alpha")

    def test_degenerate_input_and_minimum_side_lengths(self):
        for obs in ([], series("D"), series("K" * 12), series("DKDK", minutes=[1] * 4)):
            for result in scan(obs, alpha=1).values():
                self.assertIsNone(result.peak_cut)
                self.assertIsNone(result.time)
                self.assertEqual(result.label, "none")
                self.assertEqual(result.p_value, 1)
        short = scan(series("KD"), alpha=1)
        self.assertEqual(short["cusum_m1"].label, "neg_to_pos")
        self.assertEqual(short["cusum_m2"].cuts, ())
        weak = scan(series("KKDK"), alpha=1, min_delta=1.5)["cusum_m2"]
        self.assertEqual(weak.peak_cut, 2)
        self.assertEqual(weak.reason, "delta_below_threshold")
        self.assertEqual(weak.p_value, 1)
        self.assertIsNone(weak.time)

    def test_invalid_votes_rejected_even_for_short_sequences(self):
        for value in (0, -2, True, np.bool_(True), 1.0, -1.0, 1.5, float("nan"), "1", None):
            with self.subTest(vote=value), self.assertRaises(ValueError):
                scan([replace(series("D")[0], stance=value)])

    def test_invalid_settings_rejected_even_for_empty_input(self):
        for settings in ({"permutations": 0}, {"min_delta": 0}, {"min_delta": 2.1},
                         {"alpha": -0.01}, {"alpha": 1.01}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                compare_scans([], rng=np.random.default_rng(13), **settings)


class SustainedTests(unittest.TestCase):
    def test_isolated_vote_and_return_to_previous_direction(self):
        # With alpha=1 we can check the structural rule independently of power.
        for tail, onset in (("KDKKKKK", 12), ("KKDKKKKK", 10), ("KKDDKKKKKK", 14)):
            with self.subTest(tail=tail):
                obs = series("D" * 10 + tail)
                results = scan(obs, alpha=1)
                base, refined = results["cusum_m2"], results["cusum_m2_sustained"]
                self.assertEqual(base.time, obs[10].published_at)
                self.assertEqual(refined.peak_cut, 10)
                self.assertEqual(refined.p_value, base.p_value)
                self.assertEqual(refined.label, "pos_to_neg")
                self.assertEqual(refined.time, obs[onset].published_at)

    def test_abstain_without_opposite_author_majorities_or_a_corroborated_run(self):
        for tail, authors, reason in (
            ("KKDDDKKDDD", None, "no_opposite_author_majorities"),
            ("KKKKKK", ["one"] * 6, "no_opposite_author_majorities"),
            ("KKKKKK", ["one", "anon", "[deleted]", " ", "", "one"], "no_opposite_author_majorities"),
            # The first two authors change their votes, leaving just one K supporter.
            ("KKKDD", ["a", "b", "c", "a", "b"], "no_opposite_author_majorities"),
            # After the reset, the two remaining speakers' final votes are tied.
            ("KKKDDKKD", list("abcuvijj"), "no_opposite_author_majorities_at_onset"),
            ("KDKDKDK", None, "no_sustained_new_run"),
            ("KKDKK", ["a", "a", "b", "c", "c"], "no_sustained_new_run"),
            ("KKDDKKDDK", None, "no_sustained_new_run"),
        ):
            with self.subTest(tail=tail, authors=authors):
                people = None if authors is None else [f"u{i}" for i in range(10)] + authors
                results = scan(series("D" * 10 + tail, authors=people), alpha=1)
                self.assertEqual(results["cusum_m2"].label, "pos_to_neg")
                refined = results["cusum_m2_sustained"]
                self.assertEqual(refined.label, "none")
                self.assertIsNone(refined.time)
                self.assertEqual(refined.reason, reason)

    def test_mixed_timestamp_cannot_manufacture_a_run(self):
        for tail in ("KKDKK", "KDKKK"):
            obs = series("D" * 10 + tail, minutes=list(range(10)) + [10, 11, 11, 12, 13])
            refined = scan(obs, alpha=1)["cusum_m2_sustained"]
            self.assertEqual(refined.peak_cut, 10)
            self.assertEqual(refined.time, obs[13].published_at)


if __name__ == "__main__":
    unittest.main()
