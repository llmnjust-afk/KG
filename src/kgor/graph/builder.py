"""Temporal event knowledge graph: construction, indexing and traversal.

The graph is deliberately small and explicit rather than a wrapper around a
graph database: a corpus of 10^3--10^5 events fits in memory, and an explicit
adjacency dict makes the edge semantics auditable in a code review.

Node availability is stored on every node so that any traversal can be checked
against a query's `analysis_time`. `TemporalEventGraph.save` round-trips through
pickle together with a schema version; `load` refuses a mismatched version
instead of silently reinterpreting old caches.
"""

from __future__ import annotations

import math
import pickle
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from typing import cast

from ..schema import Corpus, Entity, Event, Observation, Query, parse_time

GRAPH_VERSION = 4

NODE_EVENT = "event"
NODE_ENTITY = "entity"
NODE_OBSERVATION = "observation"

EDGE_ACTOR = "PARTICIPATES_AS_ACTOR"
EDGE_OBJECT = "PARTICIPATES_AS_OBJECT"
EDGE_REFERENCES = "REFERENCES"
EDGE_AUTHORED_BY = "AUTHORED_BY"
EDGE_ABOUT = "ABOUT"
EDGE_PRECEDES = "PRECEDES"
EDGE_SHARES_ACTOR = "SHARES_ACTOR"
EDGE_CITES = "CITES"


@dataclass
class Node:
    node_id: str
    node_type: str
    available_at: datetime
    payload: object


@dataclass
class TemporalEventGraph:
    nodes: Dict[str, Node] = field(default_factory=dict)
    adjacency: Dict[str, Dict[str, Dict[str, Any]]] = field(default_factory=dict)
    event_ids_by_time: List[str] = field(default_factory=list)
    object_to_events: Dict[str, List[str]] = field(default_factory=dict)
    event_to_observations: Dict[str, List[str]] = field(default_factory=dict)

    # -- construction helpers -----------------------------------------
    def add_node(self, node: Node) -> None:
        self.nodes[node.node_id] = node
        self.adjacency.setdefault(node.node_id, {})

    def add_edge(self, src: str, dst: str, edge_type: str, weight: float = 1.0) -> None:
        if src not in self.nodes or dst not in self.nodes:
            raise KeyError(f"edge {src}->{dst} references an unknown node")
        available = max(self.nodes[src].available_at, self.nodes[dst].available_at)
        self.adjacency[src][dst] = {
            "type": edge_type,
            "weight": float(weight),
            "available_at": available,
        }
        self.adjacency[dst].setdefault(src, {
            "type": edge_type,
            "weight": float(weight),
            "available_at": available,
        })

    def finalize(self) -> None:
        events = [
            cast(Event, n.payload)
            for n in self.nodes.values()
            if n.node_type == NODE_EVENT
        ]
        events.sort(key=lambda e: e.event_time)
        self.event_ids_by_time = [e.event_id for e in events]

    # -- accessors -----------------------------------------------------
    def event(self, event_id: str) -> Event:
        node = self.nodes.get(event_id)
        if node is None or node.node_type != NODE_EVENT:
            raise KeyError(f"unknown event {event_id}")
        return node.payload  # type: ignore[return-value]

    def events(self) -> List[Event]:
        return [cast(Event, self.nodes[eid].payload) for eid in self.event_ids_by_time]

    def neighbors(self, node_id: str) -> Dict[str, Dict[str, Any]]:
        return self.adjacency.get(node_id, {})

    def bfs_distance(
        self,
        seeds: Iterable[str],
        max_depth: int,
        available_by: Optional[datetime] = None,
    ) -> Dict[str, int]:
        """Undirected BFS from a seed set, optionally bounded by availability.

        When `available_by` is given, an edge is usable only if its own
        `available_at` (the max of its endpoints') is at or before that time.
        This is what stops a two-hop path from smuggling in a future event.
        """
        dist: Dict[str, int] = {}
        queue: deque[Tuple[str, int]] = deque()
        for seed in seeds:
            if seed in self.nodes:
                dist[seed] = 0
                queue.append((seed, 0))
        while queue:
            node_id, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for nb, meta in self.adjacency.get(node_id, {}).items():
                if nb in dist:
                    continue
                if available_by is not None and meta["available_at"] > available_by:
                    continue
                dist[nb] = depth + 1
                queue.append((nb, depth + 1))
        return dist

    def shortest_path(self, src: str, dst: str, max_depth: int = 4) -> Optional[List[str]]:
        if src not in self.nodes or dst not in self.nodes:
            return None
        prev: Dict[str, Optional[str]] = {src: None}
        queue: deque[Tuple[str, int]] = deque([(src, 0)])
        while queue:
            node_id, depth = queue.popleft()
            if node_id == dst:
                path = []
                cursor: Optional[str] = node_id
                while cursor is not None:
                    path.append(cursor)
                    cursor = prev[cursor]
                return list(reversed(path))
            if depth >= max_depth:
                continue
            for nb in self.adjacency.get(node_id, {}):
                if nb in prev:
                    continue
                prev[nb] = node_id
                queue.append((nb, depth + 1))
        return None

    # -- persistence ----------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(
                {
                    "version": GRAPH_VERSION,
                    "nodes": self.nodes,
                    "adjacency": self.adjacency,
                    "event_ids_by_time": self.event_ids_by_time,
                    "object_to_events": self.object_to_events,
                    "event_to_observations": self.event_to_observations,
                },
                handle,
                protocol=4,
            )

    @classmethod
    def load(cls, path: str | Path) -> "TemporalEventGraph":
        with open(path, "rb") as handle:
            blob = pickle.load(handle)
        if blob.get("version") != GRAPH_VERSION:
            raise ValueError(
                f"graph cache version {blob.get('version')} != {GRAPH_VERSION}; "
                "rebuild it with `python -m kgor.cli build-graph`"
            )
        return cls(
            nodes=blob["nodes"],
            adjacency=blob["adjacency"],
            event_ids_by_time=blob["event_ids_by_time"],
            object_to_events=blob["object_to_events"],
            event_to_observations=blob["event_to_observations"],
        )


def build_graph(
    corpus: Corpus,
    chain_gap_days: float = 10.0,
    share_actor_weight: float = 0.5,
) -> TemporalEventGraph:
    """Construct the TEKG described in docs/TASK_DEFINITION.md S5."""
    graph = TemporalEventGraph()

    # Entities are visible from the beginning of the corpus and carry no
    # stance information themselves.
    origin = min(
        [e.event_time for e in corpus.events]
        + [o.published_at for o in corpus.observations]
        + [q.window_start for q in corpus.queries]
    )

    for ent in corpus.entities:
        graph.add_node(Node(ent.entity_id, NODE_ENTITY, origin, ent))

    for ev in corpus.events:
        graph.add_node(Node(ev.event_id, NODE_EVENT, ev.available_at, ev))
        for aid in ev.actor_ids:
            graph.add_edge(ev.event_id, aid, EDGE_ACTOR, 1.0)
        for oid in ev.object_ids:
            graph.add_edge(ev.event_id, oid, EDGE_OBJECT, 1.0)
            graph.object_to_events.setdefault(oid, []).append(ev.event_id)
        for cited in ev.citations:
            graph.add_edge(ev.event_id, cited, EDGE_CITES, 1.0)

    for obs in corpus.observations:
        graph.add_node(Node(obs.obs_id, NODE_OBSERVATION, obs.available_at, obs))
        graph.add_edge(obs.obs_id, obs.author_id, EDGE_AUTHORED_BY, 1.0)
        graph.add_edge(obs.obs_id, obs.object_id, EDGE_ABOUT, 1.0)
        for ref in obs.event_refs:
            if ref in graph.nodes:
                graph.add_edge(obs.obs_id, ref, EDGE_REFERENCES, 1.0)
                graph.event_to_observations.setdefault(ref, []).append(obs.obs_id)

    # Narrative chains: consecutive events for the same object, ordered in
    # time, plus a weaker co-actor link for non-adjacent pairs.
    gap = timedelta(days=max(chain_gap_days, 1e-6))
    for object_id, event_ids in graph.object_to_events.items():
        ordered = sorted(event_ids, key=lambda eid: graph.event(eid).event_time)
        for left, right in zip(ordered, ordered[1:]):
            dt = graph.event(right).event_time - graph.event(left).event_time
            if dt <= gap:
                weight = math.exp(-dt.total_seconds() / 86400.0 / max(chain_gap_days, 1e-6))
                graph.add_edge(left, right, EDGE_PRECEDES, weight)

        actors_of: Dict[str, List[str]] = {}
        for eid in ordered:
            for aid in graph.event(eid).actor_ids:
                actors_of.setdefault(aid, []).append(eid)
        for aid, eids in actors_of.items():
            for idx in range(len(eids) - 1):
                for jdx in range(idx + 1, len(eids)):
                    a, b = eids[idx], eids[jdx]
                    if b in graph.adjacency.get(a, {}):
                        continue
                    if abs((graph.event(b).event_time - graph.event(a).event_time).days) > 90:
                        continue
                    graph.add_edge(a, b, EDGE_SHARES_ACTOR, share_actor_weight)

    graph.finalize()
    return graph


def candidate_events(
    graph: TemporalEventGraph,
    query: Query,
    lookback_days: float,
    respect_timecut: bool = True,
) -> List[Event]:
    """Candidate pool shared by every method.

    Bound: `window_start - lookback_days <= event_time <= window_end` and, when
    `respect_timecut` is True, `available_at <= analysis_time`. The ablation
    that sets `respect_timecut=False` is a leakage probe, not a baseline.
    """
    lo = query.window_start - timedelta(days=float(lookback_days))
    out: List[Event] = []
    for ev in graph.events():
        if ev.event_time < lo or ev.event_time > query.window_end:
            continue
        if respect_timecut and ev.available_at > query.analysis_time:
            continue
        out.append(ev)
    return out


def visible_subgraph(
    graph: TemporalEventGraph,
    seeds: Iterable[str],
    analysis_time: datetime,
    max_depth: int = 2,
) -> Dict[str, List[str]]:
    """Nodes reachable from seeds without crossing the availability cutoff."""
    seeds = [s for s in seeds if s in graph.nodes]
    dist = graph.bfs_distance(seeds, max_depth=max_depth, available_by=analysis_time)
    nodes = sorted(dist)
    return {
        "events": [n for n in nodes if graph.nodes[n].node_type == NODE_EVENT],
        "entities": [n for n in nodes if graph.nodes[n].node_type == NODE_ENTITY],
        "observations": [
            n for n in nodes if graph.nodes[n].node_type == NODE_OBSERVATION
        ],
    }
