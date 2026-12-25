"""Small synthetic fixtures for the exploratory AfD fallback comparison."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_afd_fallback as fallback


class FallbackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.d = d = "123"
        self.ids = ids = [str(i) for i in range(12)]
        self.rankings = {(d, "bm25"): ids[:10], (d, fallback.BGE): ids[:10][::-1], (d, "tergra"): ids[:10]}
        # The 12-method historical pool also contains one item not ranked by A-D.
        pool = {(d, e) for e in ids if e != "10"}
        candidates = {e: fallback.format_time(int(e)) for e in ids}
        self.source = dict(
            setting=dict(discussions={d}, rankings=self.rankings, pool=pool, candidate_counts={d: 12}),
            candidates={d: candidates}, costs={d: {"inference_seconds": 2.5}},
            cohorts=[{"discussion_id": d, "reference_time": ""}],
            judgments={k: {"grade": int(k[1] == "9") * 2, "phase": "after" if k[1] == "9" else "not_applicable"}
                       for k in pool}, manifest={"seed": 13, "strata": {d: "fixture"}})
        self.case = dict(discussion_id=d, cusum_utc="", sustained_utc="",
                         top10=fallback.routes(d, "", "", [], self.rankings))

    def introduce_event(self):
        self.case["sustained_utc"] = self.source["candidates"][self.d]["2"]
        self.case["top10"] = fallback.routes(self.d, "", self.case["sustained_utc"],
                                              ["10"] + self.ids[1:10], self.rankings)

    def test_same_time_and_changed_time(self):
        old = self.rankings[self.d, "tergra"]
        new = old[::-1]
        self.assertEqual(fallback.routes(self.d, "t", "t", old, self.rankings), dict.fromkeys("ABCD", old))
        with self.assertRaisesRegex(ValueError, "Identical anchors"):
            fallback.routes(self.d, "t", "t", new, self.rankings)
        self.assertEqual(fallback.routes(self.d, "t", "u", new, self.rankings),
                         dict(A=old, B=old, C=new, D=new))
        self.assertEqual(fallback.routes(self.d, "t", "", [], self.rankings),
                         dict(A=old, B=old, C=old, D=new))

    def test_no_time_uses_exact_cached_rankings_and_all_old_pool_items(self):
        self.assertEqual(fallback.prepare(self.run, self.source, {}, [self.case]), 0)
        self.assertFalse((self.run / "review").exists())
        result = fallback.score(self.run, self.source)
        self.assertTrue(result.is_file())
        metrics = json.loads((result.parent / "metrics.json").read_bytes())
        self.assertEqual(metrics["pool_size"], 11)
        self.assertEqual(metrics["usage"]["B"]["archived_bge_inference_seconds"], 2.5)
        self.assertEqual(metrics["usage"]["A"]["bge_discussions"], 0)
        self.assertEqual(metrics["scores"]["B"]["ndcg_at_10"]["mean"], 1.0)
        self.assertGreater(metrics["contrasts"]["D_minus_C"]["ndcg_at_10"]["mean_difference"], 0)
        with self.assertRaisesRegex(ValueError, "already exist"):
            fallback.score(self.run, self.source)

    def test_new_event_already_confirmed_under_other_setting(self):
        self.introduce_event()
        self.source["judgments"][self.d, "10"] = dict(grade=2, phase="before")
        self.assertEqual(fallback.prepare(self.run, self.source, {}, [self.case]), 0)
        result = fallback.score(self.run, self.source)
        metrics = json.loads((result.parent / "metrics.json").read_bytes())
        self.assertEqual(metrics["pool_size"], 12)
        self.assertEqual(metrics["usage"]["D"]["bge_discussions"], 0)
        self.assertEqual(metrics["scores"]["D"]["before_after_coverage_at_10"]["mean"], 1)

    def test_blind_review_limited_to_missing_then_resume(self):
        self.introduce_event()
        d = self.d
        event = dict(id="10", timestamp=10, speaker="test", text="fixture")
        (self.run / "discussions.md").write_text(f"## 讨论 {d}\nfixture\n")
        loaded = dict(labels={d: dict(direction="keep_to_delete", interval_start_event_id="1",
                                      interval_end_event_id="2", note="fixture")},
                      raw={d: [event]}, events={(d, "10"): event}, packet=self.run,
                      sampling={"selected": [dict(discussion_id=d)]})
        self.assertEqual(fallback.prepare(self.run, self.source, loaded, [self.case]), 1)
        path = self.run / "review/review_pool_judged.csv"
        rows = fallback.formal.read_csv(path)
        self.assertEqual([r["event_id"] for r in rows], ["10"])
        self.assertEqual(rows[0]["human_confirmation_status"], "pending")
        with self.assertRaisesRegex(ValueError, "relevance"):
            fallback.score(self.run, self.source)
        self.assertFalse((self.run / "pooled_eval").exists())
        rows[0].update(relevance_0_1_2="2", phase="before", reviewer_id="test_fixture",
                       review_note="Synthetic fixture", reviewed_at="2020-01-01", human_confirmation_status="confirmed")
        fallback.formal.write_csv(path, fallback.formal.REVIEW_FIELDS, rows)
        result = fallback.score(self.run, self.source)
        self.assertEqual((result.parent / "supplemental_judgments.csv").read_bytes(), path.read_bytes())
        self.assertNotIn((d, "10"), self.source["judgments"])
        self.assertEqual(len(fallback.formal.read_csv(result.parent / "per_discussion.csv")), 6)

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            fallback.expanded(self.source, [self.case, self.case])
        with self.assertRaisesRegex(ValueError, "Incomplete cohort"):
            fallback.prepare(self.run, self.source, {}, [])
        self.introduce_event()
        self.case["top10"]["C"][0] = "invalid"
        with self.assertRaisesRegex(ValueError, "foreign rank"):
            fallback.expanded(self.source, [self.case])
        self.case["top10"]["C"][0] = "1"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fallback.expanded(self.source, [self.case])

    def test_changed_ranking_rejected(self):
        fallback.prepare(self.run, self.source, {}, [self.case])
        (self.run / "cases.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "File changed"):
            fallback.score(self.run, self.source)
