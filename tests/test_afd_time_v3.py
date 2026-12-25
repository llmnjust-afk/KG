"""Vote-recovery invariants and independent probability checks on synthetic sequences."""

from dataclasses import replace
from datetime import timedelta
from itertools import product
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_afd_time_v3 as pilot
import stress_afd_time_comments_v3 as comments
from exhaust_afd_time_detector import series
from kgor.afd_time_v2 import compare_time_variants
from kgor.afd_time_v3 import (BASE, COMBINED, FULL, GUARD, METHODS, RELAXED, ROBUST, VOTES,
                              _by_author, _likelihood, comment_stances, compare_recall_variants)


def make(pattern):
    return series([1 if s == "D" else -1 for s in pattern])


def declaration(name, text, hour=2.5):
    return {"id": name, "conversation_id": "synthetic", "speaker": name, "text": text,
            "meta": {"type": "non-voting comment"},
            "timestamp": make("D")[0].published_at + timedelta(hours=hour)}


class RecoveryTests(unittest.TestCase):
    def test_ratio_matches_direct_probability_for_all_six_vote_orders(self):
        for x in product((-1, 1), repeat=6):
            likelihoods = []
            for start in (1, -1):
                for k in (2, 3, 4):
                    matches = sum(s == (start if i < k else -start) for i, s in enumerate(x))
                    likelihoods.append(.9**matches * .1**(6-matches))
            change = sum(likelihoods) / len(likelihoods)
            iid = 1 / (7 * comb(6, x.count(1)))
            markov = .5
            for a, b in zip(x, x[1:]):
                markov *= .8 if a == b else .2
            ratio, _ = _likelihood(x, [2, 3, 4])
            robust, _ = _likelihood(x, [2, 3, 4], robust=True)
            self.assertAlmostEqual(ratio, change / ((iid + markov) / 2))
            self.assertAlmostEqual(robust, change / max(iid, markov, 1/64))
            self.assertLessEqual(robust, ratio)

    def test_numpy_stances_cannot_overflow_integer_products(self):
        for n in (8, 15):
            obs = make("DD" + "K" * n + "D")
            variant = [replace(o, stance=np.int64(o.stance)) for o in obs]
            with np.errstate(over="raise"):
                self.assertEqual(compare_recall_variants(obs), compare_recall_variants(variant))
        self.assertIsNone(compare_recall_variants(make("DDKKKKKKKKD"))[VOTES].time)

    def test_symmetric_recovery_and_unchanged_parent_p(self):
        for sign in (-1, 1):
            obs = series([sign] * 2 + [-sign] * 6 + [sign, -sign])
            result = compare_recall_variants(obs[::-1])
            pilot.check_pair(result)
            self.assertEqual(tuple(result), METHODS)
            self.assertIsNone(result[BASE].time)
            for key in (VOTES, FULL, ROBUST, COMBINED):
                self.assertEqual(result[key].time, obs[2].published_at)
                self.assertEqual(result[key].label, "pos_to_neg" if sign == 1 else "neg_to_pos")
                self.assertEqual(result[key].scan.p_value, .25)
                self.assertGreaterEqual(result[key].evidence_ratio, 3)

    def test_vote_only_short_series_and_stronger_null(self):
        for s in ("DDKK", "DDKKK"):
            outputs = compare_recall_variants(make(s))
            self.assertIsNotNone(outputs[RELAXED].time)
            self.assertEqual(outputs[VOTES].scan.reason, "too_few_distinct_authors")
        outputs = compare_recall_variants(make("DDKKKK"))
        self.assertEqual(outputs[VOTES].channel, VOTES)
        self.assertEqual(outputs[ROBUST].scan.reason, "insufficient_likelihood_ratio")

    def test_recovery_does_not_override_author_veto_or_ignore_strikes(self):
        obs = make("DDKKKK")
        obs[1] = replace(obs[1], author_id="u0")
        preds = compare_recall_variants(obs)
        self.assertEqual(preds[BASE].scan.reason, "permutation_p_above_alpha")
        self.assertEqual(preds[RELAXED].scan.reason, "no_opposite_author_majorities")
        self.assertTrue(all(p.time is None for p in preds.values()))
        self.assertIsNone(compare_recall_variants(make("DDKKKK"), struck_ids={"0"})[VOTES].time)
        obs = make("DDKKKKKKDK")
        self.assertEqual(compare_recall_variants(obs, struck_ids={"2"})[VOTES].scan.reason,
                         "missing_vote_anchor")

    def test_no_retiming_of_existing_decisions(self):
        obs = make("DDDDDDKKKKKK")
        t = obs[6].published_at
        activity = [(t + timedelta(minutes=2), "u0"), (t + timedelta(minutes=3), "u6")]
        old = compare_time_variants(obs, comments=activity)
        pred = compare_recall_variants(obs, comments=activity)
        self.assertNotEqual(old[BASE].time, old[GUARD].time)
        for key in (BASE, GUARD):
            self.assertEqual(old[key], pred[key].scan)
        self.assertEqual(pred[COMBINED], pred[GUARD])
        self.assertEqual(pred[ROBUST], pred[BASE])
        pilot.check_pair(pred)

    def test_comment_can_corroborate_but_cannot_supply_a_cut(self):
        obs = make("DDKKK")
        extra = comment_stances([declaration("new", "Keep.")])
        pred = compare_recall_variants(obs, explicit=extra)
        self.assertIsNone(pred[VOTES].time)
        self.assertEqual(pred[FULL].time, obs[2].published_at)
        self.assertEqual(pred[FULL].channel, FULL)
        self.assertIsNone(pred[COMBINED].time)
        self.assertIsNone(compare_recall_variants(make("DKKKK"), explicit=extra)[FULL].time)
        self.assertIsNone(compare_recall_variants(obs, explicit=[replace(extra[0], author_id="u0")])[FULL].time)

    def test_distinct_comment_authors_and_mixed_blocks(self):
        obs = make("DDKK")
        rows = [declaration("a", "Delete.", 1.25), declaration("b", "Keep.", 2.5)]
        extra = comment_stances(rows)
        self.assertEqual(compare_recall_variants(obs, explicit=extra)[FULL].time, obs[2].published_at)
        repeat = replace(extra[0], obs_id="more")
        self.assertIsNone(compare_recall_variants(obs, explicit=[extra[0], repeat])[FULL].time)
        self.assertIsNone(compare_recall_variants(obs, explicit=[*extra, replace(repeat, stance=-1)])[FULL].time)
        mixed = replace(extra[1], published_at=extra[0].published_at)
        self.assertEqual(compare_recall_variants(obs, explicit=[extra[0], mixed])[FULL].scan.reason,
                         "mixed_time_block")
        old, last = obs[:2]
        votes, _ = _by_author([old, replace(last, stance=-1, author_id=old.author_id,
                                             published_at=old.published_at)], [], set())
        self.assertEqual(votes, [])

    def test_no_ambiguous_voters_nominations_or_conditional_comments(self):
        rows = [declaration("one", "Keep."), declaration("two", "Keep.") | {"meta": {"type": "nomination"}},
                declaration("one", "-") | {"meta": {"type": "vote", "label": "ambiguous"}},
                declaration("three", "I vote delete, pending new sources."),
                declaration("four", "Keep as a section in another article.")]
        self.assertEqual(comment_stances(rows), [])

    def test_invalid_event_and_output_paths(self):
        obs = make("DDKK")
        for extra in (obs[0], replace(obs[0], obs_id="x", object_id="other"),
                      replace(obs[0], obs_id="x", stance=True)):
            with self.assertRaises(ValueError):
                compare_recall_variants(obs, explicit=[extra])
        with self.assertRaises(ValueError):
            compare_recall_variants(obs, struck_ids={"foreign"})
        with TemporaryDirectory() as tmp:
            for run in (pilot.run, comments.run):
                with self.assertRaises(ValueError):
                    run(Path(tmp))

    def test_synthetic_comment_pairs_are_reproducible(self):
        for name in comments.SCENARIOS:
            target, outcomes = comments.simulation(5, name, 15)
            self.assertEqual(target is not None, name == "change")
            self.assertEqual((target, outcomes), comments.simulation(5, name, 15))


if __name__ == "__main__":
    unittest.main()
