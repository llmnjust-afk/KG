"""Synthetic checks only. Do not read or draw any study discussion."""
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_afd_acl_holdout as study


class NewHoldoutTests(unittest.TestCase):
    def test_selection(self):
        frame = {str(i): study.sample.Candidate(str(i), str(i), str(i), str(i % 4), 5, 5, 0, 0)
                 for i in range(240)}
        expected = dict.fromkeys("0123", 60)
        chosen = study.select(frame, {}, set(), expected)
        self.assertEqual(Counter(x.stratum for x in chosen), dict.fromkeys(expected, 50))
        self.assertEqual(chosen, study.select(dict(reversed(frame.items())), {}, set(), expected))
        self.assertEqual(chosen, sorted(chosen, key=lambda x: study.order(x.discussion_id, "reading")))
        with self.assertRaises(ValueError):
            study.select(frame, {chosen[0].discussion_id}, set(), expected)
        with self.assertRaises(ValueError):
            study.select(frame, {}, {chosen[0].normalized_title}, expected)

    def test_exclusion_before_draw(self):
        titles = {"1": "Alpha_Beta", "2": "alpha beta", "3": "New", "4": "NEW"}
        raw = b"".join((json.dumps(dict(
            conversation_id=d, id=f"{d}{i}", timestamp=i, text="body", meta=dict(type="vote", label="keep")
        ))+"\n").encode() for d in titles for i in range(4))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "test.raw").write_bytes(raw)
            (root / "test.archive").write_bytes(b"fixture")
            history = root / "history"
            history.write_text('{"missing_title_ids": ["0"]}')
            plan = {"expected_frame": {"sparse_4_9": 1}, "input_sha256": {
                "test.raw": study.sha(raw), "test.archive": study.sha(b"fixture")}}
            with (patch.object(study, "ROOT", root), patch.object(study.base, "HISTORY", history),
                  patch.object(study.sample, "titles_from_archive", return_value=titles),
                  patch.object(study.sample, "RAW", "test.raw"), patch.object(study.sample, "ARCHIVE", "test.archive"),
                  patch.object(study, "QUOTA", 1)):
                chosen = study.draw(plan, {"0": "old", "1": "old"})
                self.assertEqual([x.normalized_title for x in chosen], ["new"])
                (root / "test.raw").write_bytes(raw.replace(b"body", b"changed"))
                with self.assertRaisesRegex(ValueError, "Raw source"):
                    study.draw(plan, {"0": "old", "1": "old"})

    def test_full_uniform_support(self):
        candidates = set(range(15))
        self.assertEqual(study.random_support(candidates, set(range(9))), candidates)
        for votes in (10, 11, 15):
            self.assertEqual(study.random_support(candidates, set(range(votes))), set(range(votes)))

    def test_both_and_uniform(self):
        events, labels, judgments, rankings, modes = {}, {}, {}, {}, {}
        for d in ("1", "2"):
            labels[d] = dict(interval_start_event_id="1", interval_end_event_id="6")
            for i in range(1, 7):
                events[d, str(i)] = dict(timestamp=i, speaker=str(i), meta=dict(type="vote", label="keep"))
                judgments[d, str(i)] = dict(grade=2 if i in (1, 6) else 0,
                                            phase={1:"before", 6:"after"}.get(i, "not_applicable"))
            for a in study.ARMS:
                rankings[d, a] = list("162345" if a == "V" and d == "1" else "123456")
                modes[d, a] = "fixture"
        loaded = dict(events=events, labels=labels, sampling=dict(selected=[
            dict(discussion_id=d, stratum="test") for d in labels]))
        setting = dict(pool=set(events), rankings=rankings, ranking_modes=modes, discussions=set(labels),
                       candidate_counts=dict.fromkeys(labels, 6))
        plan = dict(primary="V-D_votes", bootstrap_seed=13, bootstrap_draws=100)
        report, _ = study.evaluate(loaded, setting, judgments, plan)
        primary = report["comparisons"]["V-D_votes"][study.METRIC]
        self.assertEqual((primary["wins"], primary["losses"], primary["ties"]), (1, 0, 1))
        self.assertEqual(primary["mean_difference"], .5)
        self.assertAlmostEqual(report["comparisons"]["V-U"][study.METRIC]["mean_difference"], .5-4/6)


if __name__ == "__main__":
    unittest.main()
