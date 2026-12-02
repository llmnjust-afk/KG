"""Temporal splits and leakage auditing.

The split is by `analysis_time`, never random: a random split would let a test
query be answered using a moment that precedes a training query's analysis
time, which is exactly the hindsight the task forbids.

For a corpus this small the split is a *protocol demonstration*, not a basis for
statistical claims; `docs/EXPERIMENTS.md` says so explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from ..graph.builder import TemporalEventGraph, candidate_events
from ..schema import Corpus, Query


@dataclass
class Split:
    train: List[str]
    val: List[str]
    test: List[str]

    def as_dict(self) -> Dict[str, List[str]]:
        return {"train": list(self.train), "val": list(self.val), "test": list(self.test)}


def temporal_split(
    queries: Sequence[Query],
    fractions: Tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> Split:
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1")
    ordered = sorted(queries, key=lambda q: (q.analysis_time, q.query_id))
    n = len(ordered)
    n_train = max(1, int(round(n * fractions[0])))
    n_val = max(1, int(round(n * fractions[1]))) if n >= 3 else 0
    if n_train + n_val >= n:
        n_val = max(0, n - n_train - 1)
    train = [q.query_id for q in ordered[:n_train]]
    val = [q.query_id for q in ordered[n_train : n_train + n_val]]
    test = [q.query_id for q in ordered[n_train + n_val :]]
    return Split(train=train, val=val, test=test)


def assert_temporal_order(split: Split, corpus: Corpus) -> None:
    """Every train query must be answered before every test query is asked."""
    by_id = {q.query_id: q for q in corpus.queries}
    if split.train and split.test:
        latest_train = max(by_id[qid].analysis_time for qid in split.train)
        earliest_test = min(by_id[qid].analysis_time for qid in split.test)
        if latest_train > earliest_test:
            raise AssertionError(
                "temporal split violated: a training query is analysed after a test query"
            )


def assert_candidate_scope(
    graph: TemporalEventGraph,
    corpus: Corpus,
    lookback_days: float,
) -> Dict[str, int]:
    """Check the candidate pool obeys both the event-time and availability bounds."""
    violations = 0
    checked = 0
    for query in corpus.queries:
        pool = candidate_events(graph, query, lookback_days, respect_timecut=True)
        for ev in pool:
            checked += 1
            if ev.available_at > query.analysis_time:
                violations += 1
            if ev.event_time > query.window_end:
                violations += 1
    if violations:
        raise AssertionError(f"{violations} candidate-scope violations over {checked} candidates")
    return {"queries": len(corpus.queries), "candidates_checked": checked, "violations": 0}


def assert_no_future_edges(
    graph: TemporalEventGraph,
    corpus: Corpus,
    max_depth: int,
) -> Dict[str, int]:
    """Check that availability-bounded traversal never crosses a future edge.

    This does not simply trust `graph.bfs_distance`; it recomputes the bounded
    reachable set with an independent closure loop and compares the two. It also
    reports how many nodes an *unbounded* traversal would additionally reach,
    which is the size of the leak that `ablate.timecut=true` opens up.
    """
    mismatches = 0
    leak_nodes = 0
    edge_visits = 0

    for query in corpus.queries:
        seeds = [query.subject_id, query.object_id]
        bounded = graph.bfs_distance(seeds, max_depth=max_depth, available_by=query.analysis_time)

        # Independent closure (no reuse of bfs_distance).
        seen = {s for s in seeds if s in graph.nodes}
        frontier = set(seen)
        for _ in range(max_depth):
            nxt = set()
            for node_id in frontier:
                for nb, meta in graph.adjacency.get(node_id, {}).items():
                    edge_visits += 1
                    if nb in seen:
                        continue
                    if meta["available_at"] <= query.analysis_time:
                        nxt.add(nb)
            seen |= nxt
            frontier = nxt
            if not frontier:
                break

        if seen != set(bounded):
            mismatches += 1

        for node_id in seen:
            if query.analysis_time < graph.nodes[node_id].available_at:
                mismatches += 1

        unbounded = graph.bfs_distance(seeds, max_depth=max_depth)
        leak_nodes += len(set(unbounded) - seen)

    if mismatches:
        raise AssertionError(f"{mismatches} bounded-traversal inconsistencies")
    return {
        "queries": len(corpus.queries),
        "edge_visits": edge_visits,
        "violations": 0,
        "nodes_only_reachable_if_timecut_disabled": leak_nodes,
    }


def gold_visibility_report(graph: TemporalEventGraph, corpus: Corpus) -> Dict[str, float]:
    """How much of the reference evidence is even visible at `analysis_time`.

    If this number is low, no method can succeed and the task definition is
    unfair rather than the methods being weak. It is reported for every run.
    """
    total = 0
    visible = 0
    per_query: Dict[str, float] = {}
    for query in corpus.queries:
        gold = corpus.gold[query.query_id]
        refs = gold.evidence_event_ids
        if not refs:
            continue
        vis = 0
        for eid in refs:
            node = graph.nodes.get(eid)
            if node is not None and node.available_at <= query.analysis_time:
                vis += 1
        total += len(refs)
        visible += vis
        per_query[query.query_id] = vis / len(refs)
    return {
        "evidence_total": float(total),
        "evidence_visible": float(visible),
        "visible_fraction": float(visible / total) if total else None,
        "queries_with_evidence": float(len(per_query)),
    }
