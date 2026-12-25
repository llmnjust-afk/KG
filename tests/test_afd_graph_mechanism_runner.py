"""Check graph-mechanism controls, inherited visibility, and safe review reuse."""

from copy import deepcopy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_afd_formal as formal
import eval_afd_graph_mechanism as mechanism
from kgor.config import Config
from kgor.graph.builder import build_graph
from kgor.methods.base import ScoredEvent
from kgor.schema import parse_time


def config():
    return Config.from_dict({"seed": 13, "data": {"lookback_days": 0}, "method": {"top_k": 10}})


def utterance(eid, day, actor, *, vote=False, text="Independent sources discuss this observatory."):
    start = parse_time("2020-01-01T00:00:00Z").timestamp()
    return {
        "id": str(eid), "conversation_id": "1000", "timestamp": start + day * 86400,
        "speaker": actor, "text": text,
        "meta": {"type": "vote" if vote else "non-voting comment", "label": "keep" if vote else ""},
    }


def mechanism_fixture():
    # Only day 10 is a vote, hence the unique seed. Day 12 is close in time
    # without being immediately adjacent to the seed. Day 100.9 checks floor
    # day rounding for actor edges; day 101 is just outside that window.
    raw = [utterance("10", 0, "far"), utterance("20", 9, "neighbor"),
           utterance("30", 10, "author", vote=True), utterance("40", 11, "author"),
           utterance("50", 12, "near_but_not_adjacent"),
           utterance("60", 100.9, "author"), utterance("70", 101, "author")]
    corpus, query = formal.build_corpus("1000", "Meridian observatory", raw)
    return raw, corpus, query, parse_time(raw[2]["timestamp"])


def pairs(items):
    return [(r.event_id, r.score) for r in items]


def csv_content(rows):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=formal.REVIEW_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue().encode("utf-8-sig")


def pool_row(eid):
    return dict(zip(formal.REVIEW_FIELDS, [
        "1000", eid, "2020-01-01T00:00:00Z", "P01", "Original source text " + eid,
        "", "", "", "", "", "pending",
    ]))


def confirmed(row, grade="2"):
    result = dict(row)
    result.update(relevance_0_1_2=grade, phase="before" if grade != "0" else "not_applicable",
                  review_note="Human reviewed source context.", reviewer_id="reviewer_1",
                  reviewed_at="2020-01-02", human_confirmation_status="confirmed")
    return result


def source_fixture(root):
    names = {"review/review_pool.csv", "effective_config.json", "marker.txt"} | {
        f"{setting}/{name}.csv" for setting in formal.SETTINGS
        for name in ("rankings", "candidates", "review_pool", "cohort")}
    hashes = {}
    for name in sorted(names):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"immutable source result\n")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"artifact_type": "afd_formal_run_v1", "methods": list(formal.METHODS),
                "settings": list(formal.SETTINGS), "seed": 13, "output_sha256": hashes}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


class MechanismRankingTests(unittest.TestCase):
    def test_flat_components_distinguish_seed_neighbor_and_actor_boundaries(self):
        _, corpus, _, reference = mechanism_fixture()
        components = mechanism.flat_graph_components(corpus.events, corpus.observations, reference)
        self.assertEqual(set(components), set(mechanism.NEW_METHODS))
        expected = {
            "tergra_seed_only": [0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5],
            "tergra_seed_temporal_neighbor": [0.5, 0.625, 1.0, 0.625, 0.5, 0.5, 0.5],
            "tergra_seed_actor_neighbor": [0.5, 0.5, 1.0, 0.625, 0.5, 0.625, 0.5],
            "tergra_flat_equivalent": [0.5, 0.625, 1.0, 0.625, 0.5, 0.625, 0.5],
        }
        for method, values in expected.items():
            np.testing.assert_array_equal(components[method], values)
        # The component vectors retain the caller's event order; chronology is
        # relevant only to deciding adjacency, never to realigning scores.
        reverse = mechanism.flat_graph_components(list(reversed(corpus.events)), corpus.observations, reference)
        for method, values in expected.items():
            np.testing.assert_array_equal(reverse[method], list(reversed(values)))

    def test_seed_window_includes_exactly_seven_days_and_excludes_later_votes(self):
        raw = [utterance("a", 0, "a", vote=True), utterance("b", 14, "b", vote=True),
               utterance("c", 14 + 1 / 86400, "c", vote=True)]
        corpus, _ = formal.build_corpus("1000", "Meridian observatory", raw)
        reference = parse_time(raw[0]["timestamp"] + 7 * 86400)
        components = mechanism.flat_graph_components(corpus.events, corpus.observations, reference)
        np.testing.assert_array_equal(components["tergra_seed_only"], [1.0, 1.0, 0.5])

    def test_empty_seed_case_does_not_keep_common_graph_bonus(self):
        _, corpus, query, _ = mechanism_fixture()
        reference = query.window_end
        components = mechanism.flat_graph_components(corpus.events, corpus.observations, reference)
        for values in components.values():
            np.testing.assert_array_equal(values, np.zeros(len(corpus.events)))

    def test_flat_equivalent_matches_original_tergra_scores_and_order(self):
        _, corpus, query, reference = mechanism_fixture()
        cfg = config()
        prior = cfg.to_dict()
        original = formal.AnchoredTERGRA(cfg, build_graph(corpus), reference).predict(corpus, query).attribution
        controls = mechanism.rank_controls(corpus, query, cfg, reference)
        equivalent = controls["tergra_flat_equivalent"]
        self.assertEqual([r.event_id for r in equivalent], [r.event_id for r in original])
        np.testing.assert_allclose([r.score for r in equivalent], [r.score for r in original], rtol=1e-12, atol=1e-12)
        self.assertEqual(cfg.to_dict(), prior)
        expected_ids = {event.event_id for event in corpus.events}
        for ranking in controls.values():
            self.assertEqual({item.event_id for item in ranking}, expected_ids)

    def test_tied_scores_use_lexicographic_event_id_before_top_ten(self):
        raw = [utterance(str(i), 0, f"actor{i}", vote=True, text="Same observatory evidence.")
               for i in reversed(range(1, 13))]
        # A masked final event preserves a nonempty source window while all
        # visible candidates have exactly the same timestamp and scores.
        corpus, query = formal.build_corpus("1000", "Meridian observatory",
                                            raw + [utterance("900", 1, "masked")], {"900"})
        controls = mechanism.rank_controls(corpus, query, config(), query.window_start)
        expected = sorted(row["id"] for row in raw)[:10]
        for ranking in controls.values():
            self.assertEqual([item.event_id for item in ranking], expected)
            self.assertEqual(len({item.score for item in ranking}), 1)

    def test_endpoint_text_votes_and_author_do_not_leak_into_controls(self):
        raw, _, _, reference = mechanism_fixture()
        masked = {"20", "30"}
        other = deepcopy(raw)
        for row in other:
            if row["id"] in masked:
                row["speaker"] = "hidden replacement participant"
                row["text"] = "hidden endpoint claim " * 30
                row["meta"] = {"type": "vote", "label": "delete"}
        first, query = formal.build_corpus("1000", "Meridian observatory", raw, masked)
        second, query2 = formal.build_corpus("1000", "Meridian observatory", other, masked)
        first_ranks = mechanism.rank_controls(first, query, config(), reference)
        second_ranks = mechanism.rank_controls(second, query2, config(), reference)
        for method in mechanism.NEW_METHODS:
            self.assertEqual(pairs(first_ranks[method]), pairs(second_ranks[method]))
            self.assertFalse(masked & {r.event_id for r in first_ranks[method]})

    def test_missing_time_reuses_bm25_without_reordering_or_mutation(self):
        _, corpus, query, _ = mechanism_fixture()
        fallback = [ScoredEvent(eid, float(8 - i), {"lexical": float(8 - i)})
                    for i, eid in enumerate(["70", "10", "50", "20", "60", "30", "40"])]
        before = deepcopy(fallback)
        controls = mechanism.rank_controls(corpus, query, config(), None, bm25_fallback=fallback)
        self.assertEqual(set(controls), set(mechanism.NEW_METHODS))
        for ranking in controls.values():
            self.assertEqual(ranking, before)
        self.assertEqual(fallback, before)
        with self.assertRaises(ValueError):
            mechanism.rank_controls(corpus, query, config(), None)


class MechanismInputTests(unittest.TestCase):
    def test_reuse_copies_only_verified_judgments_and_leaves_new_rows_pending(self):
        old = [pool_row("a"), pool_row("b")]
        judged = [confirmed(old[0]), confirmed(old[1], grade="0")]
        expanded = old + [pool_row("c")]
        before = deepcopy(expanded)
        reused, counts = mechanism.reuse_judgments(expanded, csv_content(old), csv_content(judged))
        self.assertEqual(counts, {"reused": 2, "pending": 1})
        self.assertEqual(reused[:2], judged)
        self.assertEqual(reused[2], expanded[2])
        self.assertEqual(reused[2]["relevance_0_1_2"], "")
        self.assertEqual(reused[2]["human_confirmation_status"], "pending")
        self.assertEqual(expanded, before)

    def test_reuse_rejects_changed_source_unconfirmed_prior_and_dropped_keys(self):
        old = [pool_row("a"), pool_row("b")]
        judged = [confirmed(row) for row in old]
        changed = deepcopy(old)
        changed[0]["text"] = "Silently substituted source"
        with self.assertRaises(ValueError):
            mechanism.reuse_judgments(changed, csv_content(old), csv_content(judged))
        pending = deepcopy(judged)
        pending[0]["human_confirmation_status"] = "pending"
        with self.assertRaises(ValueError):
            mechanism.reuse_judgments(old, csv_content(old), csv_content(pending))
        with self.assertRaises(ValueError):
            mechanism.reuse_judgments(old[:1], csv_content(old), csv_content(judged))
        with self.assertRaises(ValueError):
            mechanism.reuse_judgments(old + [dict(old[0])], csv_content(old), csv_content(judged))

    def test_source_run_rejects_immutable_mutation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = b"immutable source result\n"
            source_fixture(root)
            loaded = mechanism.load_source_run(root)
            self.assertEqual(loaded["payload"]["marker.txt"], original)
            (root / "marker.txt").write_bytes(b"modified result\n")
            with self.assertRaisesRegex(ValueError, "Source artifact changed: marker.txt"):
                mechanism.load_source_run(root)

    def test_source_run_rejects_paths_outside_the_source_directory(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "run"
            root.mkdir()
            (parent / "outside.txt").write_bytes(b"external")
            for name in ["../outside.txt", str(parent / "outside.txt")]:
                manifest = source_fixture(root)
                manifest["output_sha256"][name] = hashlib.sha256(b"external").hexdigest()
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "Source artifact path escapes run directory"):
                    mechanism.load_source_run(root)


if __name__ == "__main__":
    unittest.main()
