"""Blind v2 preparation checks using only synthetic discussions and metadata."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import afd_time_holdout_v2_metrics as scoring
import prepare_afd_time_holdout_v2 as blind


DID = "100000101"


def records(signs):
    return [{"id": str(400000000 + i), "speaker": str(i), "conversation_id": DID,
             "timestamp": 1577836800 + i * 3600, "text": "VOTE",
             "meta": {"type": "vote", "label": {"D": "delete", "K": "keep"}[s]}}
            for i, s in enumerate(signs)]


class BlindTimingTests(unittest.TestCase):
    def test_preserve_two_different_control_times(self):
        rows = records("DDDDDDKKKKKK")
        for i, speaker in enumerate(("1", "6"), 1):
            rows.append(dict(rows[6], id=f"50000000{i}", speaker=speaker,
                             timestamp=rows[6]["timestamp"] + i * 600,
                             text="Keep.", meta={"type": "non-voting comment"}))
        result = blind.predict(DID, rows[::-1])
        self.assertEqual(tuple(result), scoring.METHODS)
        self.assertEqual(result[blind.BASE], result[blind.ROBUST])
        self.assertEqual(result[blind.GUARD], result[blind.COMBINED])
        self.assertNotEqual(result[blind.BASE]["time"], result[blind.GUARD]["time"])

    def test_identical_added_return_without_labels(self):
        rows = records("DDKKKKKKDK")
        result = blind.predict(DID, rows)
        self.assertIsNone(result[blind.BASE]["time"])
        self.assertEqual(result[blind.ROBUST], result[blind.COMBINED])
        self.assertEqual(result[blind.ROBUST]["time"], "2020-01-01T02:00:00Z")
        for row in rows:
            row["meta"]["outcome"] = "keep"
            row["final_direction"] = "keep_to_delete"
        self.assertEqual(result, blind.predict(DID, rows))
        with self.assertRaises(ValueError):
            blind.check_predictions({**result, blind.COMBINED: result[blind.BASE]},
                                    {"2020-01-01T02:00:00Z"})

    def test_no_duplicate_or_foreign_utterance(self):
        rows = records("DDKK")
        for extra in (rows[1], {**rows[2], "id": "55", "conversation_id": "0"}):
            with self.assertRaises(ValueError):
                blind.predict(DID, rows + [extra])

    def test_balanced_selection_exclusion_and_order(self):
        reps, counts = {}, Counter()
        for group in blind.sample.EXPECTED_FRAME:
            for n_comments in (2, 3):
                for _ in range(30):
                    did = str(100100000 + len(reps))
                    item = blind.sample.Candidate(did, did, did, group, 15, 10, 1, 2)
                    reps[did] = item, n_comments
                    counts[blind.cell(group, n_comments)] += 1
        selected, comments = blind.select(reps, {}, set(), counts)
        self.assertEqual(len(selected), 200)
        self.assertEqual(Counter(blind.cell(r.stratum, comments[r.discussion_id]) for r in selected),
                         dict.fromkeys(counts, 25))
        self.assertEqual((selected, comments), blind.select(dict(reversed(reps.items())), {}, set(), counts))
        did = selected[-1].discussion_id
        for excluded, titles in (({did: "old"}, set()), ({}, {did})):
            with self.assertRaises(ValueError):
                blind.select(reps, excluded, titles, counts)
        with self.assertRaises(ValueError):
            blind.select(reps, {}, set(), {})

    def test_refuse_overwrite_and_drift_before_sampling(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch.object(blind, "plan_inputs", side_effect=AssertionError("opened inputs")), \
                    self.assertRaises(ValueError):
                blind.run(folder)
            with patch.object(blind, "PLAN", folder / "plan.json"), \
                    patch.object(blind, "plan_inputs", return_value=({"version": 1}, {})):
                with patch("builtins.print"):
                    blind.lock_plan()
                with self.assertRaises(ValueError):
                    blind.lock_plan()
                blind.PLAN.write_bytes(b"changed")
                with patch.object(blind, "draw", side_effect=AssertionError("sampled")), \
                        self.assertRaisesRegex(ValueError, "locked"):
                    blind.run(folder / "new")


if __name__ == "__main__":
    unittest.main()
