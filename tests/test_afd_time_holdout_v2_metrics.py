"""Hand-built cases for the frozen AfD recovery scoring rules."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from afd_time_holdout_v2_metrics import BASE, ROBUST, GUARD, COMBINED, NONE, summarize


DK, KD = "delete_to_keep", "keep_to_delete"


def utc(hour):
    return f"2020-01-01T{hour:02d}:00:00Z"


def case(i, gold=DK, *, old=None, guard=None, added=None, pred=DK, votes=9,
         uncertain=False, cross=False):
    status = "not_applicable" if gold in (NONE, "insufficient") else "uncertain" if uncertain else "located"

    def output(t):
        return {"direction": NONE if t is None else pred, "time": None if t is None else utc(t)}

    guard = old if guard is None else guard
    return {"discussion_id": str(i), "direction": gold, "interval_status": status,
            "start_utc": utc(4) if status == "located" else "",
            "end_utc": utc(6) if status == "located" else "",
            "cross_round_record": cross, "n_votes": votes, "n_comments": 0,
            "predictions": {BASE: output(old), GUARD: output(guard),
                            ROBUST: output(old if old is not None else added),
                            COMBINED: output(guard if guard is not None else added)}}


class RecoveryMetricsTests(unittest.TestCase):
    def test_all_added_destinations_and_closed_intervals(self):
        rows = [
            case(1, old=3, guard=4), case(2, added=6), case(3, added=3),
            case(4, added=7), case(5, pred=KD, added=7), case(6),
            case(7, NONE, added=5, votes=10), case(8, NONE, old=5, votes=10),
            case(9, uncertain=True, added=5), case(10, KD, uncertain=True, added=5),
            case(11, "insufficient", added=5), case(12, "insufficient", cross=True, added=5),
            case(13, NONE, cross=True),
        ]
        before = deepcopy(rows)
        result = summarize(rows)
        self.assertEqual(rows, before)
        json.dumps(result, allow_nan=False)
        self.assertEqual([result[k] for k in ("n_total", "n_direction", "n_located", "n_no_flip",
                                              "n_uncertain", "n_excluded")], [13, 10, 6, 2, 2, 3])
        self.assertEqual(result["excluded"], {"cross_round_record": 2, "insufficient_only": 1})
        self.assertEqual(result["by_votes"]["4_9"]["n_total"], 11)
        self.assertEqual(result["by_votes"]["10_plus"]["n_total"], 2)
        methods = result["methods"]
        self.assertEqual([methods[m]["hit"] for m in (BASE, ROBUST, GUARD, COMBINED)], [0, 1, 1, 2])
        robust = methods[ROBUST]
        self.assertEqual([robust[k] for k in ("early", "late", "wrong_direction", "abstain")], [2, 1, 1, 1])
        self.assertEqual(robust["coverage"], 5 / 6)
        self.assertEqual(robust["hit_rate"], 1 / 6)
        self.assertEqual(robust["accuracy"], 5 / 10)
        self.assertEqual(robust["false_alarm_rate"], 1)
        for pair in (result["primary"], result["secondary"]):
            self.assertEqual((pair["gained"], pair["lost"], pair["all_added"]), (1, 0, 9))
            self.assertEqual((pair["added_located"], pair["added_hits"], pair["added_hit_rate"]), (4, 1, .25))
            self.assertEqual(pair["added_counts"], dict.fromkeys((
                "hit", "early", "late", "wrong_direction", "false_alarm", "uncertain_correct",
                "uncertain_incorrect", "insufficient", "cross_round_record"), 1))
            self.assertEqual(pair["added_ids_by_outcome"]["hit"], ["2"])
            self.assertEqual(pair["risk"]["rate"], .5)

    def test_macro_f1_uses_supported_classes_and_direction_only_rows(self):
        rows = [case(1, old=5), case(2, NONE), case(3, uncertain=True), case(4, KD, cross=True)]
        self.assertAlmostEqual(summarize(rows)["methods"][BASE]["macro_f1"], 2 / 3)

    def test_one_sided_risk_and_empty_denominators(self):
        def risk(k, n):
            return summarize([case(i, NONE, added=5 if i < k else None)
                              for i in range(n)])["primary"]["risk"]

        empty = summarize([])
        self.assertEqual(empty["primary"]["risk"]["status"], "NA")
        self.assertIsNone(empty["primary"]["risk"]["upper_95"])
        self.assertIsNone(empty["primary"]["added_hit_rate"])
        self.assertIsNone(empty["methods"][BASE]["accuracy"])
        self.assertIsNone(empty["methods"][BASE]["coverage"])
        self.assertIsNone(empty["methods"][BASE]["macro_f1"])
        self.assertEqual(risk(1, 1)["upper_95"], 1)
        self.assertEqual(risk(1, 49)["status"], "observed_exceeds")
        self.assertEqual(risk(1, 50)["status"], "uncertain")
        self.assertEqual(risk(0, 148)["status"], "uncertain")
        self.assertAlmostEqual(risk(0, 149)["upper_95"], 1 - .05**(1 / 149))
        self.assertEqual(risk(0, 149)["status"], "upper_bound_passes")

    def test_reject_changed_returns_and_inconsistent_input_even_if_excluded(self):
        for method in (ROBUST, GUARD, COMBINED):
            row = case(1, old=4, guard=5, cross=True)
            row["predictions"][method]["time"] = utc(7)
            with self.subTest(method=method), self.assertRaises(ValueError):
                summarize([row])
        row = case(1, added=4)
        row["predictions"][COMBINED]["direction"] = KD
        with self.assertRaises(ValueError):
            summarize([row])
        for rows in ([case(1), case(1)], [case(1, votes=3)], [case(1) | {"end_utc": utc(4)}],
                     [case(1) | {"start_utc": utc(4)[:-1]}]):
            with self.assertRaises(ValueError):
                summarize(rows)


if __name__ == "__main__":
    unittest.main()
