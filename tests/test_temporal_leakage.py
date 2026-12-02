"""Leakage tests. These are the tests that make the task definition checkable."""

from datetime import timedelta

import pytest

from kgor.config import Config
from kgor.data.synth import build_corpus
from kgor.data.splits import (
    assert_candidate_scope,
    assert_no_future_edges,
    assert_temporal_order,
    temporal_split,
)
from kgor.graph.builder import build_graph, candidate_events
from kgor.methods.base import Attributor
from kgor.schema import Corpus, Entity, Event, Gold, Observation, Query, parse_time


@pytest.fixture(scope="module")
def tiny():
    cfg = Config.from_dict(
        {
            "seed": 5,
            "synthesis": {
                "n_objects": 4,
                "n_actors_per_object": 10,
                "n_events_per_object": 10,
                "n_days": 120,
            },
        }
    )
    corpus, _ = build_corpus(cfg)
    graph = build_graph(corpus)
    return cfg, corpus, graph


def test_candidate_pool_respects_both_bounds(tiny):
    cfg, corpus, graph = tiny
    assert_candidate_scope(graph, corpus, cfg.get("data.lookback_days"))
    for query in corpus.queries:
        for ev in candidate_events(graph, query, cfg.get("data.lookback_days")):
            assert ev.available_at <= query.analysis_time
            assert ev.event_time <= query.window_end
            assert ev.event_time >= query.window_start - timedelta(days=cfg.get("data.lookback_days"))


def test_traversal_never_crosses_future_edges(tiny):
    cfg, corpus, graph = tiny
    assert_no_future_edges(graph, corpus, cfg.get("graph.max_bfs_depth"))


def test_temporal_split_orders_time(tiny):
    _, corpus, _ = tiny
    split = temporal_split(corpus.queries)
    assert_temporal_order(split, corpus)
    by_id = {q.query_id: q for q in corpus.queries}
    assert max(by_id[q].analysis_time for q in split.train) <= min(
        by_id[q].analysis_time for q in split.test
    )


def test_late_arriving_observation_is_invisible():
    """An observation published inside the window but ingested later must vanish."""
    t0 = parse_time("2026-01-01T00:00:00Z")
    query = Query(
        query_id="q",
        subject_id="s",
        object_id="t",
        window_start=t0,
        window_end=t0 + timedelta(days=30),
        analysis_time=t0 + timedelta(days=31),
    )
    late = Observation(
        obs_id="o_late",
        author_id="a",
        subject_id="s",
        object_id="t",
        stance=1,
        published_at=t0 + timedelta(days=20),
        available_at=t0 + timedelta(days=45),
    )
    ok = Observation(
        obs_id="o_ok",
        author_id="a",
        subject_id="s",
        object_id="t",
        stance=1,
        published_at=t0 + timedelta(days=20),
        available_at=t0 + timedelta(days=21),
    )
    from kgor.changepoint import visible_observations

    ids = {o.obs_id for o in visible_observations([late, ok], query)}
    assert ids == {"o_ok"}


def test_leaky_flag_actually_leaks():
    """The `timecut` ablation must return candidates the fair run forbids.

    Built by hand rather than sampled, so the assertion cannot depend on how the
    generator happened to draw ingest lags.
    """
    t0 = parse_time("2026-01-01T00:00:00Z")
    entities = [
        Entity("a", "actor", "creator"),
        Entity("t", "topic", "topic"),
        Entity("s", "sub", "public"),
    ]
    late_event = Event(
        event_id="e_late",
        event_time=t0 + timedelta(days=29),
        published_at=t0 + timedelta(days=29),
        available_at=t0 + timedelta(days=40),
        event_type="announcement",
        text="late arriving event",
        actor_ids=["a"],
        object_ids=["t"],
    )
    query = Query(
        query_id="q",
        subject_id="s",
        object_id="t",
        window_start=t0,
        window_end=t0 + timedelta(days=30),
        analysis_time=t0 + timedelta(days=32),
    )
    corpus = Corpus(
        entities=entities,
        events=[late_event],
        observations=[],
        queries=[query],
        gold={"q": Gold("q", "none", None, [])},
    )
    corpus.validate()
    graph = build_graph(corpus)

    fair = candidate_events(graph, query, 60, respect_timecut=True)
    leaky = candidate_events(graph, query, 60, respect_timecut=False)
    assert fair == []
    assert [ev.event_id for ev in leaky] == ["e_late"]
    assert leaky[0].available_at > query.analysis_time


def test_methods_do_not_read_gold(tiny):
    """Scoring must be unchanged when every gold label is replaced by noise."""
    cfg, corpus, graph = tiny
    from kgor.methods import build_method

    method = build_method("tergra", cfg, graph)
    q = corpus.queries[0]
    first = method.predict(corpus, q)
    tampered = Corpus(
        entities=corpus.entities,
        events=corpus.events,
        observations=corpus.observations,
        queries=corpus.queries,
        gold={
            qid: Gold(qid, "pos_to_neg", q.window_start, [corpus.events[0].event_id])
            for qid in corpus.gold
        },
    )
    second = method.predict(tampered, q)
    assert [e.event_id for e in first.attribution] == [e.event_id for e in second.attribution]
    assert [e.score for e in first.attribution] == [e.score for e in second.attribution]
