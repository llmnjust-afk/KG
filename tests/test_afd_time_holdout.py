"""Offline checks of holdout predictions from synthetic raw AfD rows."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import prepare_afd_time_holdout as holdout


DID = "100001200"
BASE = "cusum_m2_sustained"
GUARD = "guarded_context"


def row(index, minute, speaker, vote=None):
    return {
        "id": str(900100000 + 17 * index), "conversation_id": DID,
        "timestamp": 1577836800 + 60 * minute, "speaker": speaker,
        "text": "VOTE" if vote else "A follow-up.",
        "meta": {"type": "vote" if vote else "non-voting comment",
                 "label": {"D": "delete", "K": "keep", None: ""}[vote]},
    }


def votes(pattern):
    return [row(i, i * 60, f"Editor {i}", vote) for i, vote in enumerate(pattern)]


class TimeHoldoutTests(unittest.TestCase):
    def test_same_speakers_across_raw_votes_and_comments(self):
        for earlier, later, expected in (
            ("Editor 1", "Editor 6", "07"),
            ("Editor 6", "Editor 1", "06"),
            ("Editor 1", "Another editor", "06"),
            ("Editor 1", None, "06"),
        ):
            with self.subTest(earlier=earlier, later=later):
                rows = votes("DDDDDDKKKKKK") + [row(20, 375, earlier), row(21, 390, later)]
                result = holdout.predict(DID, rows[::-1])
                self.assertEqual(set(result), {BASE, GUARD})
                for method, hour in ((BASE, "06"), (GUARD, expected)):
                    self.assertEqual(result[method]["direction"], "delete_to_keep")
                    self.assertEqual(result[method]["time"], f"2020-01-01T{hour}:00:00Z")

    def test_crossed_out_vote_links_to_raw_event_id(self):
        rows = votes("K" * 10 + "DKDDDDD")
        rows[11]["text"] = "<del>VOTE</del> Withdrawn."
        result = holdout.predict(DID, rows)
        for method, hour in ((BASE, "12"), (GUARD, "10")):
            self.assertEqual(result[method]["direction"], "keep_to_delete")
            self.assertEqual(result[method]["time"], f"2020-01-01T{hour}:00:00Z")

    def test_unanimous_votes_return_no_time(self):
        result = holdout.predict(DID, votes("D" * 12))
        for method in (BASE, GUARD):
            self.assertEqual(result[method]["direction"], "no_clear_flip")
            self.assertIsNone(result[method]["time"])

    def test_duplicate_and_foreign_event_ids_are_rejected(self):
        rows = votes("DDDDDDKKKKKK")
        extra = row(20, 375, "Editor 1")
        for change in ({"conversation_id": "100001201"}, {"id": rows[0]["id"]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                holdout.predict(DID, rows + [extra | change])

    def test_existing_directory_fails_before_opening_any_input(self):
        with TemporaryDirectory() as tmp:
            with patch("builtins.open", side_effect=AssertionError("unexpected open")), \
                    patch("io.open", side_effect=AssertionError("unexpected Path.open")), \
                    self.assertRaises(ValueError):
                holdout.run(Path(tmp))


if __name__ == "__main__":
    unittest.main()
