"""Check formal-evaluation leakage boundaries and the frozen comparison arms."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_afd_formal as formal
from compare_afd_detectors import Settings
from kgor.config import Config
from kgor.graph.builder import NODE_OBSERVATION, build_graph
from kgor.methods.retrieval import LSADenseRetriever
from kgor.schema import Gold, parse_time


def utterances(n=12, discussion="1000"):
    start = parse_time("2020-01-01T00:00:00Z").timestamp()
    texts = [
        "Meridian observatory has no independent sources for its telescope.",
        "The astronomer biography is unrelated to this organization.",
        "Observatory historical research requires published references.",
        "Delete promotional claims about the unnamed telescope.",
        "Meridian observatory received detailed coverage in the astronomy journal.",
        "A catalog of scientific institutions provides independent evidence.",
        "Keep this documented observatory; its history is now well sourced.",
        "The sources explain discoveries made by the Meridian telescope.",
        "Regional newspaper interviews discuss the observatory and its founders.",
        "An unrelated musician has no bearing on astronomical notability.",
        "The journal article documents the Meridian observatory research program.",
        "Keep the article after the new publications have been added.",
    ]
    return [
        {
            "id": str(10000 + i), "conversation_id": discussion,
            "timestamp": start + i * 86400, "speaker": f"speaker{i:02d}",
            "text": texts[i % len(texts)],
            "meta": {"type": "vote", "label": "delete" if i < n // 2 else "keep"},
        }
        for i in range(n)
    ]


def config():
    return Config.from_dict({"seed": 13, "data": {"lookback_days": 0}, "method": {"top_k": 10}})


def ranking_pairs(items):
    return [(item.event_id, item.score) for item in items]


class FormalRunnerTests(unittest.TestCase):
    def test_oracle_masks_endpoint_votes_and_graph_nodes(self):
        raw = utterances()
        endpoints = {raw[5]["id"], raw[6]["id"]}
        corpus, query = formal.build_corpus("1000", "Meridian observatory", raw, endpoints)
        expected = {row["id"] for row in raw} - endpoints
        assert {event.event_id for event in corpus.events} == expected
        # Merely clearing endpoint event_refs would leave both vote nodes behind.
        assert len(corpus.observations) == len(expected)
        assert {ref for obs in corpus.observations for ref in obs.event_refs} == expected
        masked_times = {parse_time(raw[i]["timestamp"]) for i in (5, 6)}
        assert all(obs.published_at not in masked_times for obs in corpus.observations)
        graph = build_graph(corpus)
        assert not endpoints & graph.nodes.keys()
        assert len([node for node in graph.nodes.values() if node.node_type == NODE_OBSERVATION]) == len(expected)
        assert "user:speaker05" not in graph.nodes and "user:speaker06" not in graph.nodes
        assert query.window_start == parse_time(raw[0]["timestamp"])
        assert query.window_end == parse_time(raw[-1]["timestamp"])


    def test_oracle_ranking_is_invariant_to_masked_content_and_votes(self):
        cfg = config()
        raw = utterances()
        endpoints = {raw[5]["id"], raw[6]["id"]}
        altered = deepcopy(raw)
        for i in (5, 6):
            altered[i]["text"] = "secret endpoint text " * 20
            altered[i]["speaker"] = "different masked participant"
            altered[i]["meta"]["label"] = "keep" if raw[i]["meta"]["label"] == "delete" else "delete"
        first, query = formal.build_corpus("1000", "Meridian observatory", raw, endpoints)
        second, other_query = formal.build_corpus("1000", "Meridian observatory", altered, endpoints)
        assert first == second
        assert query == other_query
        reference = query.window_start + (query.window_end - query.window_start) / 2
        ranks1 = formal.rank_methods(first, query, cfg, reference)
        ranks2 = formal.rank_methods(second, other_query, cfg, reference)
        for method in formal.METHODS:
            assert ranking_pairs(ranks1[method]) == ranking_pairs(ranks2[method])


    def test_predicted_time_corpus_keeps_all_source_events_and_ignores_gold(self):
        cfg = config()
        raw = utterances()
        corpus, query = formal.build_corpus("1000", "Meridian observatory", raw)
        assert {event.event_id for event in corpus.events} == {row["id"] for row in raw}
        assert len(corpus.observations) == len(raw)
        assert not corpus.gold
        reference = parse_time(raw[6]["timestamp"])
        first = formal.rank_methods(corpus, query, cfg, reference)
        tampered = deepcopy(corpus)
        tampered.gold = {query.query_id: Gold(query.query_id, "neg_to_pos", query.window_start, [raw[0]["id"]])}
        second = formal.rank_methods(tampered, query, cfg, reference)
        for method in formal.METHODS:
            assert ranking_pairs(first[method]) == ranking_pairs(second[method])


    def test_six_arms_share_candidates_and_use_prespecified_weights(self):
        cfg = config()
        raw = utterances(6)
        corpus, query = formal.build_corpus("1000", "Meridian observatory", raw)
        before = cfg.to_dict()
        reference = parse_time(raw[3]["timestamp"])
        rankings = formal.rank_methods(corpus, query, cfg, reference)
        assert set(rankings) == {
            "bm25", "lsa_dense", "tergra", "tergra_no_temporal", "tergra_no_graph",
            "tergra_no_temporal_no_graph",
        }
        assert cfg.to_dict() == before
        candidates = {row["id"] for row in raw}
        for items in rankings.values():
            assert len(items) == len(candidates)
            assert {item.event_id for item in items} == candidates
        weights = {
            "tergra": {"temporal": 1.0, "graph": 0.8, "shift": 0.6, "lexical": 0.3},
            "tergra_no_temporal": {"graph": 0.8, "shift": 0.6, "lexical": 0.3},
            "tergra_no_graph": {"temporal": 1.0, "shift": 0.6, "lexical": 0.3},
            "tergra_no_temporal_no_graph": {"shift": 0.6, "lexical": 0.3},
        }
        for name, active in weights.items():
            items = rankings[name]
            totals = np.array([sum(weight * item.components[component] for component, weight in active.items()) for item in items])
            expected = totals / totals.max() if totals.max() > 0 else totals
            np.testing.assert_allclose([item.score for item in items], expected, rtol=1e-12, atol=1e-12)


    def test_no_time_fallback_keeps_all_methods_and_matches_bm25(self):
        cfg = config()
        corpus, query = formal.build_corpus("1000", "Meridian observatory", utterances())
        rankings = formal.rank_methods(corpus, query, cfg, None, fallback=True)
        assert set(rankings) == set(formal.METHODS)
        bm25 = ranking_pairs(rankings["bm25"])
        assert len(bm25) == 10
        for name in formal.METHODS:
            if name.startswith("tergra"):
                assert ranking_pairs(rankings[name]) == bm25
        # The independent LSA comparison is not replaced by the TERGRA fallback.
        lsa = LSADenseRetriever(cfg, build_graph(corpus))
        lsa.fit(corpus, [])
        expected = lsa.predict(corpus, query).attribution
        assert ranking_pairs(rankings["lsa_dense"]) == ranking_pairs(expected)


    def test_source_only_detection_keeps_abstentions_and_ignores_outcomes(self):
        raw = {"1000": utterances(16, "1000"), "1001": utterances(8, "1001"), "1002": utterances(16, "1002")}
        for row in raw["1002"]:
            row["meta"]["label"] = "keep"
        titles = dict.fromkeys(raw, "Meridian observatory")
        settings = Settings(3, 4, 0.35, 2.0, 5, 999, 0.10, 7.0, 13)
        first = formal.detect_discussions(raw, titles, settings, alpha=0.10, seed=13)
        assert set(first) == set(raw)
        assert first["1000"]["cusum"]["pred_direction"] == "delete_to_keep"
        assert first["1000"]["cusum"]["pred_time"] is not None
        for did in ("1001", "1002"):
            assert first[did]["cusum"]["pred_direction"] == "no_clear_flip"
            assert first[did]["cusum"]["pred_time"] is None
        # Shuffle caller iteration order and attach contradictory outcome metadata.
        altered = {did: deepcopy(raw[did]) for did in reversed(raw)}
        for rows in altered.values():
            for row in rows:
                row["gold_direction"] = "keep_to_delete"
                row["meta"]["closing_outcome"] = "delete"
        second = formal.detect_discussions(altered, titles, settings, alpha=0.10, seed=13)
        assert second == first


if __name__ == "__main__":
    unittest.main()
