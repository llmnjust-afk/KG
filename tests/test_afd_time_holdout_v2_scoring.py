"""Synthetic regression checks for the second timing holdout, without real annotations."""

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import freeze_afd_time_holdout_v2 as lock
import score_afd_time_holdout_v2 as score

DID = "100000001"
T1, T2 = "2020-01-01T01:00:00+00:00", "2020-01-01T02:00:00+00:00"
TIMES = {DID: {"400000002": datetime.fromisoformat(T1), "400000001": datetime.fromisoformat(T2)}}
NONE = ["no_clear_flip", "not_applicable", "", "", "medium", "No stable shift"]
FLIP = ["delete_to_keep", "located", "400000002", "400000001", "low", "P01 changed"]
AUDIT = {"review_ids": [DID]}


def packet(a, b, decision=None):
    def sheet(columns, *data):
        return lock.as_csv([dict(zip(columns, values, strict=True)) for values in data])

    files = {f"{role}_discussion_labels.csv": sheet(lock.blind.HEADER, [DID, role, *values])
             for role, values in zip("AB", (a, b))}
    prefix = [DID, "review"]
    files["discussions.md"] = b"mock"
    files[lock.TEMPLATE] = sheet(lock.DECISIONS, prefix + [""]*6)
    files[lock.CONFIRMED] = sheet(lock.DECISIONS, prefix + (decision or [""]*6))
    if decision is None:
        for key in (lock.TEMPLATE, lock.CONFIRMED):
            files[key] = files[key].splitlines(keepends=True)[0]
    return files


def merge(files, audit=AUDIT):
    with patch.object(lock.blind, "_discussions", return_value=(TIMES, {DID: {"P01"}})):
        return lock.merge(files, audit)[0]


class FreezeTests(unittest.TestCase):
    def test_utc_order_and_separate_confidence(self):
        row = merge(packet(NONE, FLIP, FLIP))
        self.assertEqual((row["start_utc"], row["end_utc"], row["eval_time"]), (T1, T2, 1))
        self.assertEqual((row["core_match"], row["adjudicated_confidence"]), ("B", "low"))
        row = merge(packet(NONE, NONE[:4]+["low", "Other note"]), {"review_ids":[]})
        self.assertEqual((row["A_confidence"], row["B_confidence"]), ("medium", "low"))
        self.assertEqual((row["core_match"], row["adjudication_note"]), ("agreement", ""))

    def test_scope_dispute_without_direction_change(self):
        cross = NONE[:-1]+["cross_round_record multiple rounds"]
        self.assertEqual(merge(packet(NONE, cross, cross))["eval_direction"], 0)
        with self.assertRaises(ValueError):
            merge(packet(NONE, cross), {"review_ids":[]})

    def test_missing_invented_and_invalid_decisions(self):
        for files in [packet(NONE, FLIP), packet(NONE, NONE, FLIP),
                      packet(NONE, FLIP, FLIP[:2]+FLIP[3:1:-1]+FLIP[4:]),
                      packet(NONE, FLIP, FLIP[:-1]+["P02 changed"]),
                      packet(NONE, FLIP, NONE[:-1]+[""])]:
            with self.assertRaises(ValueError):
                merge(files)
        files = packet(NONE, FLIP, FLIP)
        files[lock.CONFIRMED] = files[lock.CONFIRMED].replace(b"review", b"edited")
        with self.assertRaises(ValueError):
            merge(files)

    def test_refuse_overwrite_before_reading(self):
        with TemporaryDirectory() as folder:
            with patch.object(lock, "validated_inputs", side_effect=AssertionError), \
                    patch.object(score, "verify", side_effect=AssertionError):
                for run in (lock.run, score.run):
                    with self.assertRaises(ValueError):
                        run(Path(folder))

    def test_bad_label_lock_blocks_unblinding(self):
        with TemporaryDirectory() as folder, patch.object(score, "FROZEN", Path(folder)), \
                patch.object(score.prep, "verify", side_effect=AssertionError):
            (Path(folder)/"manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                score.verify()


class ScoringTests(unittest.TestCase):
    def test_detail_matches_frozen_metrics_and_preserves_abstention(self):
        m = score.metrics
        raw = merge(packet(NONE, FLIP, FLIP))
        label = {k:str(v) for k,v in raw.items()}
        sample = {"n_votes":8, "n_comments":1}
        pred = {name:{"direction":m.NONE,"time":None} for name in m.METHODS}
        for name in (m.ROBUST, m.COMBINED):
            pred[name] = {"direction":FLIP[0], "time":T2}
        row = score.case(label, sample, pred)
        self.assertIs(row["cross_round_record"], False)
        self.assertNotIn("adjudication_note", row)
        result = score.detail(row)
        self.assertEqual(result["added_return"], 1)
        self.assertEqual(result[m.BASE+"_outcome"], "abstain")
        self.assertEqual(result[m.ROBUST+"_outcome"], "hit")
        report = m.summarize([row])
        self.assertEqual(report["primary"]["gained"], 1)
        self.assertIn("不可估计", score.render(report))
        for bad in ({"cross_round_record":"False"}, {"eval_time":"0"}):
            with self.assertRaises(ValueError):
                score.case(label | bad, sample, pred)
        changed = deepcopy(row)
        changed["predictions"][m.COMBINED]["time"] = T1
        with self.assertRaises(ValueError):
            score.detail(changed)


if __name__ == "__main__":
    unittest.main()
