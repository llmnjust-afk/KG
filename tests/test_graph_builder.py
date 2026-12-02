import pytest

from kgor.config import Config
from kgor.data.synth import build_corpus
from kgor.graph.builder import (
    EDGE_OBJECT,
    EDGE_REFERENCES,
    NODE_ENTITY,
    NODE_EVENT,
    NODE_OBSERVATION,
    build_graph,
    visible_subgraph,
)


@pytest.fixture(scope="module")
def built():
    cfg = Config.from_dict({"seed": 3, "synthesis": {"n_objects": 3, "n_actors_per_object": 6, "n_events_per_object": 8, "n_days": 90}})
    corpus, _ = build_corpus(cfg)
    return corpus, build_graph(corpus)


def test_node_types_present(built):
    corpus, graph = built
    types = {n.node_type for n in graph.nodes.values()}
    assert types == {NODE_EVENT, NODE_ENTITY, NODE_OBSERVATION}
    assert len([n for n in graph.nodes.values() if n.node_type == NODE_EVENT]) == len(corpus.events)


def test_events_link_to_their_object(built):
    corpus, graph = built
    for ev in corpus.events:
        neighbours = graph.adjacency[ev.event_id]
        assert ev.object_ids[0] in neighbours
        assert neighbours[ev.object_ids[0]]["type"] == EDGE_OBJECT


def test_edge_availability_is_max_of_endpoints(built):
    _, graph = built
    for src, neighbours in graph.adjacency.items():
        for dst, meta in neighbours.items():
            assert meta["available_at"] == max(
                graph.nodes[src].available_at, graph.nodes[dst].available_at
            )


def test_reference_edges_follow_observations(built):
    corpus, graph = built
    refs = sum(len(o.event_refs) for o in corpus.observations)
    if refs:
        found = sum(
            1
            for src, neighbours in graph.adjacency.items()
            for meta in neighbours.values()
            if meta["type"] == EDGE_REFERENCES
        )
        assert found > 0


def test_visible_subgraph_respects_cutoff(built):
    corpus, graph = built
    query = corpus.queries[0]
    trig = [ev.event_id for ev in graph.events() if ev.object_ids[0] == query.object_id][:1]
    sub = visible_subgraph(graph, trig, query.analysis_time, max_depth=2)
    for node_id in sub["events"] + sub["observations"]:
        assert graph.nodes[node_id].available_at <= query.analysis_time
