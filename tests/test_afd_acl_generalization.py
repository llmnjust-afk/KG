"""Synthetic validation of the new AfD design. Never select a real discussion."""
import csv
import io
import json
from math import comb
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import run_afd_acl_generalization as g
import plan_afd_acl_generalization as design


def change(data, fn):
    original = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    for i, row in enumerate(original):
        fn(i, row)
    return g.freeze.as_csv(original)


def fake(d, votes=10):
    return [dict(conversation_id=str(d), id=str(d*100+i), timestamp=1000+i,
                 meta=dict(type="vote", label="keep" if i >= 3 else "delete"),
                 speaker=f"speaker{i}", text="Example statement.") for i in range(votes)]


class PowerTests(unittest.TestCase):
    def test_conditional_power_via_three_outcome_enumeration(self):
        n, q, delta = 12, .5, .2
        predicted = design.power(n, q, delta)
        expected = 0.
        for m in range(n+1):
            for w in range(m+1):
                if g.previous.exact_direction_p(w, m-w) <= .05:
                    expected += (comb(n, m)*comb(m, w)*((q+delta)/2)**w*
                                 ((q-delta)/2)**(m-w)*(1-q)**(n-m))
        self.assertAlmostEqual(expected, predicted, places=13)
        self.assertAlmostEqual(predicted, design.power(n, q, -delta))
        self.assertEqual(design.power(5, 1, 1), 0)
        self.assertEqual(design.power(6, 1, 1), 1)

    def test_fixed_and_random_eligibility(self):
        self.assertEqual(design.needed(.3, .15)[0], 112)
        self.assertEqual(design.needed(.3, .10)[0], 249)
        self.assertAlmostEqual(design.projected(1, 1, 1, .3, .15)["power"], design.power(200, .3, .15))
        self.assertEqual(design.projected(5, 0, 0, .3, .15)["power"], 0.)
        with self.assertRaises(ValueError):
            design.power(100, .1, .2)

    def test_stratified_forecast_matches_direct_mixture(self):
        with patch.object(design, "LONG", 7), patch.object(design, "SHORT", 3):
            p = design.projected(1, .9, .4, .7, .6)
            expected = sum(prob*mass*design.power(i+j, .7, .6)
                           for i, prob in enumerate(design.draws(7, .9))
                           for j, mass in enumerate(design.draws(3, .4)))
            self.assertAlmostEqual(p["power"], expected)


class GeneralizationTests(unittest.TestCase):
    def test_count_only_census_and_exclusion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            titles = {"1":"Old", "2":"old", "3":"Some_Name", "4":"some name", "5":"New"}
            rows = [x for j in range(1, 6) for x in fake(j, 5 if j == 5 else 10)]
            (root/"title").write_bytes(b"test")
            history = root/"history"
            history.write_text('{"missing_title_ids":["0"]}')
            plan = dict(input_sha256={"title":g.sha(b"test")}, expected_frame=dict.fromkeys(g.QUOTAS, 1),
                        quota_each=dict.fromkeys(g.QUOTAS, 1), blocks=1, total=2)
            with (patch.object(g, "ROOT", root), patch.object(g.base, "HISTORY", history),
                  patch.object(g.sample, "RAW", "test"), patch.object(g.sample, "ARCHIVE", "title"),
                  patch.object(g.sample, "titles_from_archive", return_value=titles),
                  patch.object(g.sample, "proxy_stratum", side_effect=AssertionError("Direction leakage"))):
                def choose():
                    data = b"".join((json.dumps(x)+"\n").encode() for x in rows)
                    (root/"test").write_bytes(data)
                    plan["input_sha256"]["test"] = g.sha(data)
                    excluded = {"0":"lost", "1":"old"}
                    frame, blocked = g.scan(plan, excluded)
                    self.assertEqual(set(frame), {"some name", "new"})
                    self.assertEqual(blocked, {"old"})
                    return [v.discussion_id for v in g.select(frame, blocked, excluded, plan)[0]]
                chosen = choose()
                for row in rows:
                    row["meta"]["label"] = "keep"
                self.assertEqual(chosen, choose())
                (root/"test").write_bytes((root/"test").read_bytes().replace(b"statement", b"changed"))
                with self.assertRaises(ValueError):
                    g.scan(plan, {"0":"lost", "1":"old"})

    def test_endpoint_and_speaker_rules(self):
        raw = fake(100, 6)
        ids = [str(x["id"]) for x in raw]
        d = "100"
        cohort = dict(raw={d:raw}, labels={d:dict(interval_start_event_id=ids[1], interval_end_event_id=ids[3])})
        arms = dict.fromkeys(g.ARMS, ids)
        table = {(d, e):dict(grade=2, phase=phase) for e, phase in
                 zip(ids, ("before","before","transition","after","after","after"))}
        def get():
            return g.case_scores(d, arms, cohort, table)["pair"]
        self.assertEqual((get()["two5"], get()["no_endpoint_credit_two5"]), (1,0))
        for s in ("", "ANON", "[deleted]", raw[0]["speaker"]):
            raw[1]["speaker"] = s
            self.assertEqual((get()["two5"], get()["b5"]), (0,1))
        raw[1]["speaker"] = "other"
        table[d, ids[1]]["phase"] = "transition"
        self.assertEqual(get()["two5"], 0)

    def test_discussion_pairs_and_empty_case(self):
        data = [{"alternate_two5":a, "pair_two5":b} for a, b in [(0,0),(1,1),(1,0),(1,0),(0,1)]]
        self.assertEqual(g.counts(data), dict(n=5, wins=2, losses=1, both=1, neither=1, delta=.2))
        self.assertIsNone(g.counts([])["delta"])
        self.assertIn("无法估计", g.summary(dict(screened=200,n=0)))

    def test_shuffled_frame_and_prior_ids(self):
        frame = {str(i): g.sample.Candidate(str(i), str(i), str(i), g.stratum(10), 10, 10, 0, 0)
                 for i in range(20)}
        plan = dict(expected_frame={"votes_10_plus":20}, quota_each={"votes_10_plus":5},
                    blocks=3, total=15)
        chosen = g.select(frame, set(), {}, plan)
        self.assertEqual(chosen, g.select(dict(reversed(frame.items())), set(), {}, plan))
        self.assertEqual(len({x.discussion_id for b in chosen for x in b}), 15)
        with self.assertRaises(ValueError):
            g.select(frame, {"0"}, {}, plan)
        with self.assertRaises(ValueError):
            g.select(frame, set(), {"0":"old"}, plan)

    def test_end_to_end_batches(self):
        # A complete synthetic study including one empty batch and one adjudication.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            packet = root/"packet"
            raw = root/"synthetic.jsonl"
            frame = {}
            plan = dict(blocks=2, total=400, quota_each=g.QUOTAS,
                        expected_frame={k:2*v for k,v in g.QUOTAS.items()},
                        bootstrap_draws=100, bootstrap_seed=13, metric="two5",
                        primary="alternate-minus-pair", alpha=.05)
            with raw.open("wb") as dst:
                for j in range(100, 500):
                    start = dst.tell()
                    n = 10 if j < 420 else 5
                    for event in fake(j,n):
                        dst.write((json.dumps(event)+"\n").encode())
                    frame[str(j)] = g.sample.Candidate(str(j), str(j), str(j), g.stratum(n),
                                                       n, n, start, dst.tell())
            with (patch.object(g.sample, "RAW", str(raw)), patch.object(g, "PLAN", root/"lock.json"),
                  patch.object(g, "scan", return_value=(frame, set())) as census):
                g.prepare(packet, plan, {})
                g.prepare(packet, plan, {})
                census.assert_called_once()
                selected = g.verify(packet, plan, {})
                d = next(x["discussion_id"] for x in selected[:200] if x["n_votes"] == 10)
                with self.assertRaises(ValueError):
                    g.verify(packet, dict(plan,total=200), {})
                with self.assertRaises(ValueError):
                    g.process_forms(packet,plan,"adjudicate")
                for batch in g.folders(packet, plan):
                    for role in "AB":
                        name = f"{role}_discussion_labels.csv"
                        with ZipFile(batch/f"for_{role}.zip") as z:
                            template = z.read(name)
                        def fill(i,row):
                            row.update(direction="no_clear_flip", interval_status="not_applicable",
                                       confidence="high", note="fixture")
                            if row["discussion_id"] == d and role == "A":
                                row.update(direction="delete_to_keep", interval_status="located",
                                           interval_start_event_id=d+"01", interval_end_event_id=d+"08")
                        (batch/name).write_bytes(change(template, fill))
                g.process_forms(packet,plan,"adjudicate")
                first, second = g.folders(packet,plan)
                self.assertEqual(g.check_adjudication(first)["review_ids"], [d])
                with self.assertRaises(ValueError):
                    g.process_forms(packet,plan,"freeze")
                def decide(i,row):
                    row.update(final_direction="delete_to_keep", final_interval_status="located",
                               final_interval_start_event_id=d+"01",final_interval_end_event_id=d+"08",
                               final_note="synthetic", final_confidence="high")
                final = first/g.freeze.CONFIRMED
                decision = change((first/g.freeze.TEMPLATE).read_bytes(), decide)
                final.write_bytes(decision)
                g.process_forms(packet,plan,"freeze")
                self.assertEqual(g.frozen(second)[0], {})
                final.write_bytes(decision.replace(b"synthetic", b"changed"))
                with self.assertRaises(ValueError):
                    g.rank(packet,plan)
                final.write_bytes(decision)
                g.rank(packet,plan)
                review = packet/"evidence/review"
                template = (review/"review_pool.csv").read_bytes()
                self.assertEqual(len(g.scoring.read_csv(template)[1]),10)
                for role in g.ROLES:
                    with ZipFile(review/f"for_{role}.zip") as z:
                        self.assertNotIn(b"{{FORM}}", z.read("README.md"))
                        self.assertEqual(z.read(f"review_pool_judged_{role}.csv"), template)
                        self.assertEqual(z.read("discussions.md").count("## 讨论 ".encode()), 1)
                        self.assertNotIn("rankings.json",z.namelist())
                def grade(i,row):
                    row.update(reviewer_id="synthetic-one", reviewed_at="2020-01-01",
                               review_note="fixture only", human_confirmation_status="confirmed",
                               relevance_0_1_2="2", phase="before" if i <= 1 else
                               ("after" if i >= 8 else "transition"))
                a = change(template, grade)
                b = a.replace(b"synthetic-one",b"synthetic-two")
                (review/"review_pool_judged_R1.csv").write_bytes(a)
                right = review/"review_pool_judged_R2.csv"
                for invalid in (a, b.replace(b"confirmed",b"pending",1),
                                b.replace(b"Example",b"Edit",1)):
                    right.write_bytes(invalid)
                    with self.assertRaises(ValueError):
                        g.score(packet,plan)
                    self.assertFalse((packet/"pooled_eval").exists())
                right.write_bytes(b)
                g.score(packet,plan)
                record = json.loads((packet/"pooled_eval/metrics.json").read_bytes())
                self.assertEqual((record["screened"],record["n"],record["pool"]),(400,1,10))
                for role in g.ROLES:
                    x = record[role]
                    self.assertEqual((x["contrast"]["wins"],x["contrast"]["exact_p"]),(1,1))
                    self.assertEqual(x["secondary"]["no_endpoint_credit_two5"]["delta"],0)
                with self.assertRaises(ValueError):
                    g.score(packet,plan)


if __name__ == "__main__":
    unittest.main()
