from datetime import timedelta

import pytest

from kgor.schema import Corpus, Entity, Event, Gold, Observation, Query, parse_time


def _event(**kw):
    base = dict(
        event_id="e1",
        event_time=parse_time("2026-02-01T00:00:00Z"),
        published_at=parse_time("2026-02-01T01:00:00Z"),
        available_at=parse_time("2026-02-02T00:00:00Z"),
        event_type="announcement",
        text="x announced y",
        actor_ids=["a"],
        object_ids=["t"],
    )
    base.update(kw)
    return Event(**base)


def test_event_rejects_available_before_event():
    with pytest.raises(ValueError):
        _event(available_at=parse_time("2026-01-31T00:00:00Z")).validate()


def test_observation_rejects_bad_stance():
    obs = Observation(
        obs_id="o1",
        author_id="a",
        subject_id="s",
        object_id="t",
        stance=2,
        published_at=parse_time("2026-02-01T00:00:00Z"),
        available_at=parse_time("2026-02-01T00:00:00Z"),
    )
    with pytest.raises(ValueError):
        obs.validate()


def test_corpus_rejects_dangling_reference():
    entities = [Entity("a", "actor", "creator"), Entity("t", "topic", "topic"), Entity("s", "sub", "public")]
    event = _event()
    obs = Observation(
        obs_id="o1",
        author_id="a",
        subject_id="s",
        object_id="t",
        stance=0,
        published_at=parse_time("2026-02-01T00:00:00Z"),
        available_at=parse_time("2026-02-01T00:00:00Z"),
        event_refs=["missing"],
    )
    query = Query(
        query_id="q1",
        subject_id="s",
        object_id="t",
        window_start=parse_time("2026-01-01T00:00:00Z"),
        window_end=parse_time("2026-03-01T00:00:00Z"),
        analysis_time=parse_time("2026-03-02T00:00:00Z"),
    )
    gold = {"q1": Gold("q1", "none", None, [])}
    corpus = Corpus(entities, [event], [obs], [query], gold)
    with pytest.raises(ValueError):
        corpus.validate()


def test_gold_none_must_not_have_time():
    with pytest.raises(ValueError):
        Gold("q", "none", parse_time("2026-01-01T00:00:00Z"), []).validate()
    with pytest.raises(ValueError):
        Gold("q", "pos_to_neg", None, []).validate()
