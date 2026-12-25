"""Offline tests of time holdout adjudication checks and interval scoring."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import freeze_afd_time_holdout as lock
import score_afd_time_holdout as score

DID = "100001000"
DIRECTION = "delete_to_keep"
START, END = "2020-02-01T00:00:00Z", "2020-02-01T01:00:00Z"
LATE = "2020-02-01T01:01:00Z"
TIMES = {"400000002": score.parse_time(START), "400000001": score.parse_time(END)}
ROW = dict(direction=DIRECTION, interval_status="located", interval_start_event_id="400000002",
           interval_end_event_id="400000001", confidence="low", note="P01, 400000001")
LABEL = dict(ROW, discussion_id=DID, eval_direction="1", eval_time="1", start_utc=START, end_utc=END)
SAMPLE = dict(n_comments=3, n_votes=8)


def pair(a, b, direction=DIRECTION):
    return {score.BASE: dict(direction=direction, time=a), score.GUARD: dict(direction=direction, time=b)}


class TimeHoldoutScoringTests(unittest.TestCase):
    def test_adjudication_uses_utc_and_local_references(self):
        lock.validate(DID, ROW, TIMES, {"P01"})
        for changes in (dict(note="P02"), dict(note="400000003"), dict(confidence=""),
                        dict(interval_status="uncertain"), dict(direction="no_clear_flip"),
                        dict(interval_end_event_id="400000002"), dict(interval_end_event_id=""),
                        dict(interval_start_event_id="400000001", interval_end_event_id="400000002")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                lock.validate(DID, ROW | changes, TIMES, {"P01"})

    def test_malformed_submission_and_integrity_checks(self):
        for data in ("discussion_id\n1\n", "\ufeffdiscussion_id\n1\n1\n", "\ufeffdiscussion_id\n1,2\n"):
            with self.assertRaises(ValueError):
                lock.table(data.encode(), ["discussion_id"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "lock"
            path.write_bytes(b"data")
            with self.assertRaises(ValueError):
                score.checked(path, lock.sha(b"changed"))
            for run in (lock.run, score.run):
                with self.assertRaises(ValueError):
                    run(Path(tmp))

    def test_prediction_validation(self):
        score.validate_pair(pair(START, END), [START, END], DID)
        for bad in (pair(None, END), pair(START, LATE), pair(START, START, "no_clear_flip"),
                    pair(START, START) | {score.GUARD: dict(direction="keep_to_delete", time=END)}):
            with self.assertRaises(ValueError):
                score.validate_pair(bad, [START, END], DID)

    def test_closed_interval_abstention_and_direction(self):
        rows = [score.case(LABEL, SAMPLE, p) for p in (
            pair(START, END), pair(END, LATE), pair(None, None, "no_clear_flip"),
            pair(START, END, "keep_to_delete"))]
        report = score.evaluate(rows)
        self.assertEqual(report["paired"]["all"]["lost"], 1)
        self.assertEqual(report["paired"]["all"]["gained"], 0)
        self.assertEqual(report["paired"]["all"]["exact_mcnemar_p"], 1.0)
        self.assertEqual(report["methods"][score.BASE]["groups"]["all"]["hit_rate"], 0.5)
        guard = report["methods"][score.GUARD]["groups"]["3plus"]
        self.assertEqual([guard[k] for k in ("hit", "late", "wrong_direction", "abstain")], [1, 1, 1, 1])

    def test_scope_and_direction_only(self):
        labels = [LABEL, dict(LABEL, eval_direction="0", eval_time="0", direction="insufficient"),
                  dict(LABEL, eval_time="0", interval_status="uncertain"),
                  dict(LABEL, eval_time="0", direction="no_clear_flip", interval_status="not_applicable")]
        report = score.evaluate([score.case(r, SAMPLE, pair(START, START)) for r in labels])
        self.assertEqual((report["n_direction"], report["paired"]["all"]["n"]), (3, 1))
        self.assertEqual((report["n_no_flip"], report["false_alarms"]), (1, 1))
        self.assertEqual(score.band(2), "0to2")


if __name__ == "__main__":
    unittest.main()
