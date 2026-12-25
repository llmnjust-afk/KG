"""Offline failure checks and a synthetic, fully isolated three-arm run."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_afd_fallback_holdout as h


class FakeRanker:
    def __init__(self):
        self.metadata = {"synthetic": True}
        self.diagnostics = []

    def score(self, key, query, events):
        assert key == h.fb.BGE
        self.diagnostics.append({"inference_seconds": 0.1})
        return [SimpleNamespace(event_id=e.event_id) for e in reversed(events)]


class TestHoldout(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.packet = root/"packet"
        titles = {}
        histories = ["ddkk", "dddddkkkkk", "kkkkkddddd", "dddddddddd"]
        with (root/"raw.jsonl").open("w") as handle:
            for i in range(200):
                d = str(1000+i)
                titles[d] = f"Test article {i}"
                for j, ch in enumerate(histories[i % 4]):
                    label = "keep" if ch == "k" else "delete"
                    row = dict(conversation_id=d, id=d+f"{j:02d}", speaker=f"speaker{j}", timestamp=1000+120*j,
                               text=f"Test message {j}", meta=dict(type="vote", label=label, raw_label=label))
                    handle.write(json.dumps(row)+"\n")
        config = h.formal.Config.load(overrides=["data.lookback_days=0", "method.top_k=10"])
        (root/"cfg").write_bytes(h.encode(config.to_dict()))
        (root/"history").write_bytes(h.encode({"missing_title_ids": []}))
        (root/"archive").write_bytes(b"fixture")
        (root/"guide").write_bytes(b"Test guide")
        stack.enter_context(patch.multiple(h, ROOT=root, HISTORY=root/"history", CONFIG=root/"cfg", PLAN=root/"plan"))
        stack.enter_context(patch.multiple(h.sample, ROOT=root, RAW="raw.jsonl", ARCHIVE="archive",
                                           titles_from_archive=lambda: titles))
        stack.enter_context(patch.object(h.packets, "GUIDE", "guide"))
        stack.enter_context(redirect_stdout(StringIO()))
        self.plan = dict(expected_frame=dict.fromkeys(h.sample.EXPECTED_FRAME, 50),
                         input_sha256={name: h.digest(root/name) for name in ("archive", "raw.jsonl")},
                         bootstrap_seed=13, bootstrap_draws=100, primary="C-A", secondary="D-C")

    def submit(self, disagreement):
        events, _ = h.blind._packets(self.packet)
        for role in "AB":
            entries = []
            for d, times in events.items():
                if d in ("1000", "1001") and not (disagreement and d == "1000" and role == "B"):
                    entry = ["delete_to_keep", "located", *list(times)[:2], "high", "synthetic example"]
                else:
                    entry = ["no_clear_flip", "not_applicable", "", "", "medium", "synthetic example"]
                entries.append([d, role, *entry])
            (self.packet/f"{role}_discussion_labels.csv").write_bytes(h.sample.blank_csv(h.blind.HEADER, entries))

    def test_end_to_end(self):
        p = self.packet
        h.prepare(p, self.plan, {})
        h.verify(p, self.plan, {})
        with self.assertRaises(ValueError):
            h.prepare(p, self.plan, {})
        self.submit(True)
        h.adjudicate(p)
        with self.assertRaises(ValueError):
            h.freeze_labels(p)
        decisions = h.formal.read_csv(p/h.freeze.TEMPLATE)
        self.assertEqual([r["discussion_id"] for r in decisions], ["1000"])
        decisions[0].update(final_direction="delete_to_keep", final_interval_status="located",
                            final_interval_start_event_id="100000", final_interval_end_event_id="100001",
                            final_confidence="high", final_note="Synthetic test")
        h.formal.write_csv(p/h.freeze.CONFIRMED, h.freeze.DECISIONS, decisions)
        h.freeze_labels(p)
        h.rank(p, FakeRanker())
        judged = p/"evidence/review/review_pool_judged.csv"
        records = h.formal.read_csv(judged)
        self.assertEqual(len(records), 14)
        with self.assertRaises(ValueError):
            h.score(p, self.plan)
        self.assertFalse((p/"pooled_eval").exists())
        for row in records:
            row.update(relevance_0_1_2="2", phase="before" if row["event_id"].endswith("0") else "after",
                       reviewer_id="synthetic_fixture", review_note="Test only", reviewed_at="2020-01-01",
                       human_confirmation_status="confirmed")
        h.formal.write_csv(judged, h.formal.REVIEW_FIELDS, records)
        h.score(p, self.plan)
        report = json.loads((p/"pooled_eval/metrics.json").read_bytes())
        self.assertEqual((report["n"], report["pool"]), (2, 14))
        self.assertEqual(report["modes"]["D"], {"bge": 1, "tergra": 1})
        self.assertEqual(set(report["comparisons"]), {"C-A", "D-C"})
        self.assertEqual(len(h.formal.read_csv(p/"pooled_eval/per_discussion.csv")), 6)
        with self.assertRaises(ValueError):
            h.score(p, self.plan)

    def test_blind_freeze_without_disagreements_and_provenance(self):
        p = self.packet
        h.prepare(p, self.plan, {})
        self.submit(False)
        h.adjudicate(p)
        h.freeze_labels(p)
        self.assertEqual(len(h.frozen(p)[0]), 2)
        (p/"coordinator/baselines.json").write_text("{}")
        h.verify(p, self.plan, {}, public_only=True)
        with self.assertRaises(ValueError):
            h.verify(p, self.plan, {})
        (p/"frozen_labels_v1/located.json").write_text("{}")
        with self.assertRaises(ValueError):
            h.frozen(p)

    def test_no_historical_overlap(self):
        with self.assertRaisesRegex(ValueError, "title census"):
            h.draw(self.plan, {"1000": "old"})
        with self.assertRaisesRegex(ValueError, "Incorrect fallback"):
            h.ranking_setting({"x": {"sustained": ""}}, {"x": {}}, {})
