"""Synthetic regressions for the retrospective AfD timing ablations."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import unittest

from kgor.afd_blocks import exact_pair_block_p
from kgor.afd_detection import compare_scans
from kgor.afd_markov import exact_markov_p
from kgor.afd_time_v2 import METHODS, compare_time_variants, struck_vote
from kgor.schema import Observation


def hour(i):
    return datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i)


def series(votes, *, authors=None, times=None):
    observations = []
    for i, vote in enumerate(votes):
        t = hour((times or {}).get(i, i))
        author = (authors or {}).get(i, f"u{i}")
        observations.append(Observation(
            str(i), author, "community", "synthetic", {"K": -1, "D": 1}[vote], t, t, [str(i)]))
    return observations


class TimingAblations(unittest.TestCase):
    def test_old_variants_unchanged_with_context_present(self):
        for votes in ("", "K", "D" * 12, "DDKKKK", "DDDKKK", "K" * 10 + "DKDDDDDD"):
            with self.subTest(votes=votes):
                obs = series(votes)
                old = compare_scans(obs, rng=None)
                new = compare_time_variants(obs[::-1], comments=[(hour(3.5), "u1")],
                                            struck_ids=frozenset({"3"}))
                self.assertEqual(tuple(new), METHODS)
                for name in ("cusum_m5", "cusum_m2", "cusum_m2_sustained"):
                    self.assertEqual(new[name], old[name])
                if old["cusum_m2"].time is None:
                    self.assertTrue(all(s.time is None for name, s in new.items() if name != "cusum_m5"))

    def test_repeated_speaker_cannot_establish_either_majority(self):
        for start in (0, 6):
            authors = {i: "repeat" for i in range(start, start + 6)}
            new = compare_time_variants(series("DDDDDDKKKKKK", authors=authors))
            self.assertEqual(new["cusum_m2"].time, hour(6))
            self.assertEqual(new["author_majority"].reason, "no_opposite_author_majorities")
            for name in METHODS[2:]:
                self.assertIsNone(new[name].time, name)

    def test_sustained_peak_keeps_veto_but_disables_onset_shift(self):
        new = compare_time_variants(series("D" * 10 + "KDKKKKK"))
        peak = new["cusum_m2"]
        self.assertEqual(peak.time, hour(10))
        self.assertEqual(new["author_majority"], peak)
        self.assertEqual(new["sustained_peak"], peak)
        moved = replace(peak, proposed_cut=12, proposed_time=hour(12))
        for name in ("cusum_m2_sustained", "strike_aware", "comment_aware", "context"):
            self.assertEqual(new[name], moved)

        # Two distinct K authors prevail, but each K run has only one author.
        authors = {i: "one" if i < 15 else "two" for i in (12, 13, 14, 16, 17, 18)}
        obs = series("D" * 12 + "KKKDKKK", authors=authors)
        new = compare_time_variants(obs, struck_ids=frozenset({"15"}))
        self.assertEqual(new["author_majority"].time, hour(12))
        for name in ("sustained_peak", "cusum_m2_sustained", "strike_aware", "context"):
            self.assertEqual(new[name].reason, "no_sustained_new_run")


class ContextChecks(unittest.TestCase):
    def test_only_crossed_out_vote_markers_count(self):
        for text in ("<del>VOTE</del>", "<S class='old'>old\nVOTE</s>", "<strike>VOTE!</strike>"):
            self.assertTrue(struck_vote(text), text)
        for text in ("VOTE <s>reason</s>", "<del>VOTER</del>", "<s>VOTE</del>", "<em>VOTE</em>"):
            self.assertFalse(struck_vote(text), text)

    def test_strike_rechecks_the_run_without_rescanning(self):
        obs = series("D" * 10 + "KDKKKKK")
        new = compare_time_variants(obs, struck_ids=frozenset({"11"}))
        self.assertEqual(new["cusum_m2_sustained"].time, hour(12))
        # Removing the isolated old-side vote joins two new-side runs.
        self.assertEqual(new["strike_aware"], new["cusum_m2"])
        self.assertEqual(new["context"].time, hour(10))

        obs = series("DDDDDDKKKKKK")
        new = compare_time_variants(obs, struck_ids=frozenset(str(i) for i in range(6, 11)))
        self.assertEqual(new["comment_aware"].time, hour(6))
        self.assertEqual(new["strike_aware"].reason, "strike_no_opposite_author_majorities")
        self.assertIsNone(new["context"].time)

    def test_delayed_onset_uses_original_indices_after_strike_removal(self):
        obs = series("DDDDDDKKKKKK")
        new = compare_time_variants(obs, struck_ids=frozenset({"1", "6"}),
                                    comments=[(hour(7.5), "u0")])
        peak = new["cusum_m2"]
        self.assertEqual(new["comment_aware"], peak)
        self.assertEqual(new["strike_aware"], replace(peak, proposed_cut=7, proposed_time=hour(7)))
        self.assertEqual(new["context"], replace(peak, proposed_cut=8, proposed_time=hour(8)))

    def test_prior_speaker_between_distinct_supporters_delays_once(self):
        obs = series("KKKKKKDDDDDD", authors={7: "u6"})
        for events in ([(6.5, "u0"), (8.5, "u1")], [(-1, "nominator"), (7.5, "nominator")]):
            comments = ((hour(t), author) for t, author in events)
            new = compare_time_variants(obs, comments=comments)
            peak = new["cusum_m2"]
            self.assertEqual(peak.time, hour(6))
            self.assertEqual(new["strike_aware"], peak)
            delayed = replace(peak, proposed_cut=8, proposed_time=hour(8))
            self.assertEqual(new["comment_aware"], delayed)
            self.assertEqual(new["context"], delayed)

    def test_strangers_supporters_unknown_authors_and_boundary_comments_do_not_delay(self):
        obs = series("DDDDDDKKKKKK")
        for events in ([(6.5, "new")], [(6, "u0")], [(7, "u0")], [(7.5, "u0")],
                       [(-1, "anon"), (6.5, "anon")], [(-1, "u6"), (6.5, "u6")],
                       [(-1, "u7"), (6.5, "u7")]):
            with self.subTest(events=events):
                new = compare_time_variants(obs, comments=[(hour(t), a) for t, a in events])
                self.assertEqual(new["comment_aware"].time, hour(6))
                self.assertEqual(new["context"].time, hour(6))

    def test_delay_cannot_remove_the_required_majority(self):
        obs = series("DDDDDDKKKKKK", authors={i: "same" for i in range(7, 12)})
        new = compare_time_variants(obs, comments=[(hour(6.5), "u0")])
        self.assertEqual(new["context"].time, hour(6))

    def test_comment_after_anonymous_vote_precedes_first_known_supporter(self):
        obs = series("KKKKDDDDD", authors={4: "anon"})
        early = compare_time_variants(obs, comments=[(hour(4.5), "u0")])
        between = compare_time_variants(obs, comments=[(hour(5.5), "u0")])
        for name in ("comment_aware", "context"):
            self.assertEqual(early[name].time, hour(4))
            self.assertEqual(early[name].proposed_cut, 4)
            self.assertEqual(between[name].time, hour(6))


class AdditionalNullTests(unittest.TestCase):
    def test_second_tail_can_only_veto_and_never_move_a_context_prediction(self):
        for votes in ("DDDKKK", "DDDDKKKKKK", "DDDDDDKKKKKK", "DDKKKK"):
            obs = series(votes)
            new = compare_time_variants(obs, comments=[(hour(6.5), "u0")])
            context = new["context"]
            for name, tail in (("context_pairs", exact_pair_block_p), ("context_markov", exact_markov_p)):
                other = tail([o.stance for o in obs], context.cuts)
                checked = new[name]
                self.assertEqual(checked.check_p, other)
                self.assertEqual(checked.parent_reason, context.reason)
                self.assertEqual(checked.p_value, max(context.p_value, other))
                if context.time is None:
                    self.assertEqual(checked.reason, context.reason)
                if other <= context.alpha:
                    self.assertEqual(checked.time, context.time)
                    self.assertEqual(checked.label, context.label)
                else:
                    self.assertIsNone(checked.time)
                    self.assertEqual(checked.label, "none")
        short = compare_time_variants(series("DDDKKK"))
        self.assertEqual(short["context_markov"].time, hour(3))
        self.assertEqual(short["context_pairs"].reason, "pair_block_p_above_alpha")
        asymmetric = compare_time_variants(series("DDDDKKKKKK"))
        self.assertEqual(asymmetric["context"].time, hour(4))
        self.assertEqual(asymmetric["context_markov"].reason, "markov_p_above_alpha")

    def test_ties_are_indivisible_and_mixed_ties_block_pair_permutations(self):
        obs = series("DDDDDDKKKKKK", times={6: 5})
        new = compare_time_variants(obs)
        self.assertEqual(new, compare_time_variants(obs[::-1]))
        self.assertTrue(all(6 not in result.cuts for result in new.values()))
        self.assertEqual(new["context"].time, hour(7))
        self.assertEqual(new["context_pairs"].reason, "ambiguous_pair_order")
        self.assertIsNone(new["context_pairs"].time)

        obs = series("DDDDDDKKKKKK", times={7: 6})
        new = compare_time_variants(obs, comments=[(hour(6.5), "u0")])
        self.assertNotIn(7, new["context"].cuts)
        self.assertEqual(new["context_pairs"].time, hour(6))

    def test_mixed_ties_keep_parent_veto_reason(self):
        obs = series("DDDDDDKKKKKK", times={6: 5}, authors={i: "same" for i in range(6)})
        results = compare_time_variants(obs)
        self.assertEqual(results["context"].reason, "no_opposite_author_majorities")
        self.assertEqual(results["context_pairs"].reason, results["context"].reason)


class GuardedContextTests(unittest.TestCase):
    def test_two_speakers_in_order_and_strictly_between_votes(self):
        obs = series("DDDDDDKKKKKK")
        for activity, expected in (
            ([(6.4, "u0"), (6.6, "u6")], 7),
            ([(6.4, "u0")], 6),
            ([(6.4, "u6"), (6.6, "u0")], 6),
            ([(6.4, "u0"), (6.4, "u6")], 6),
            ([(6.4, "u0"), (6.6, "u7")], 6),
            ([(6.4, "u0"), (7.0, "u6")], 6),
            ([(6.4, "new"), (6.6, "u6")], 6),
        ):
            with self.subTest(activity=activity):
                comments = [(hour(t), author) for t, author in reversed(activity)]
                found = compare_time_variants(obs, comments=comments)
                self.assertEqual(found["guarded_context"].time, hour(expected))

    def test_strikes_may_bridge_an_interruption_but_never_veto_a_prediction(self):
        obs = series("K" * 10 + "DKDDDDD")
        for ids, expected in (({"11"}, 10), ({"10"}, 12), ({"2"}, 12),
                              ({str(i) for i in range(len(obs))}, 12)):
            found = compare_time_variants(obs, struck_ids=frozenset(ids))
            self.assertEqual(found["guarded_context"].time, hour(expected))
            self.assertEqual(found["guarded_context"].label, "neg_to_pos")
        weak = compare_time_variants(series("KKDKDKDD"), struck_ids=frozenset({"3"}))
        self.assertIsNone(weak["guarded_context"].time)


if __name__ == "__main__":
    unittest.main()
