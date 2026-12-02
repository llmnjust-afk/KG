"""End-to-end smoke: one corpus, three methods, identical protocol."""

import pytest

from kgor.config import Config
from kgor.data.io import save_corpus
from kgor.data.synth import build_corpus
from kgor.graph.builder import build_graph
from kgor.data.splits import temporal_split
from kgor.run import _measure_cost, evaluate_predictions
from kgor.methods import build_method


@pytest.fixture(scope="module")
def scene():
    cfg = Config.from_dict(
        {
            "seed": 11,
            "synthesis": {
                "n_objects": 6,
                "n_actors_per_object": 14,
                "n_events_per_object": 12,
                "n_days": 140,
            },
        }
    )
    corpus, meta = build_corpus(cfg)
    graph = build_graph(corpus)
    return cfg, corpus, graph, meta


def _predict(cfg, corpus, graph, name):
    method = build_method(name, cfg, graph)
    if getattr(method, "requires_fit", False):
        method.fit(corpus, [q.query_id for q in corpus.queries])
    return {q.query_id: method.predict(corpus, q) for q in corpus.queries}


def test_all_methods_run_and_score(scene):
    cfg, corpus, graph, _ = scene
    ids = [q.query_id for q in corpus.queries]
    for name in ("recent", "bm25", "lsa_dense", "graph_community", "tergra"):
        preds = _predict(cfg, corpus, graph, name)
        assert set(preds) == set(ids)
        for pred in preds.values():
            assert pred.reversal_label in ("none", "neg_to_pos", "pos_to_neg")
            scores = [item.score for item in pred.attribution]
            assert scores == sorted(scores, reverse=True)
            assert pred.attribution, f"{name} returned an empty ranking"
        metrics = evaluate_predictions(corpus, preds, ids)
        assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_tergra_beats_recency_on_evidence(scene):
    cfg, corpus, graph, _ = scene
    ids = [q.query_id for q in corpus.queries]
    tergra = evaluate_predictions(corpus, _predict(cfg, corpus, graph, "tergra"), ids)
    recent = evaluate_predictions(corpus, _predict(cfg, corpus, graph, "recent"), ids)
    assert tergra["mrr"] > recent["mrr"]
    assert tergra["relevance_recall@5"] >= recent["relevance_recall@5"]


def test_tergra_is_deterministic(scene):
    cfg, corpus, graph, _ = scene
    a = _predict(cfg, corpus, graph, "tergra")
    b = _predict(cfg, corpus, graph, "tergra")
    for qid in a:
        assert [e.event_id for e in a[qid].attribution] == [e.event_id for e in b[qid].attribution]
        assert [round(e.score, 9) for e in a[qid].attribution] == [round(e.score, 9) for e in b[qid].attribution]


def test_ablation_changes_ranking(scene):
    """A real ablation must move at least one ranking, otherwise it is a no-op."""
    cfg, corpus, graph, _ = scene
    full = _predict(cfg, corpus, graph, "tergra")
    ablated = _predict(cfg, corpus, graph, "tergra_no_graph")
    changed = any(
        [e.event_id for e in full[q].attribution] != [e.event_id for e in ablated[q].attribution]
        for q in full
    )
    assert changed


def test_corpus_roundtrip(tmp_path, scene):
    _, corpus, _, _ = scene
    save_corpus(corpus, tmp_path)
    from kgor.data.io import load_corpus

    again = load_corpus(tmp_path)
    assert len(again.events) == len(corpus.events)
    assert again.gold[corpus.queries[0].query_id].reversal_label == corpus.gold[corpus.queries[0].query_id].reversal_label


def test_two_way_ablation_moves_ranking(scene):
    """Removing temporal and shift together must be visible, even when each
    leave-one-out ablation alone is within noise. This is the regression guard
    for the misleading "component is dead" reading of one-way ablations."""
    cfg, corpus, graph, _ = scene
    full = _predict(cfg, corpus, graph, "tergra")
    prior = _predict(cfg, corpus, graph, "tergra_no_change_prior")
    assert any(
        [i.event_id for i in full[qid].attribution]
        != [i.event_id for i in prior[qid].attribution]
        for qid in full
    )


def test_cost_measurement_is_recorded(scene):
    cfg, corpus, graph, _ = scene
    method = build_method("tergra", cfg, graph)
    ids = [q.query_id for q in corpus.queries]
    preds = {qid: method.predict(corpus, q) for q in corpus.queries for qid in [q.query_id]}
    cost = _measure_cost(method, corpus, graph, cfg, "tergra", "all", ids, preds,
                         [0.001] * len(ids))
    assert cost["queries"] == len(ids)
    assert cost["candidates_per_query_mean"] > 0
    assert cost["read_tokens_per_query_mean"] >= cost["returned_tokens_per_query_mean"] > 0
    assert all(v == v and v >= 0 for v in cost.values() if isinstance(v, float))
