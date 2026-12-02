"""Retrieval baselines.

All four baselines share the candidate pool produced by
`Attributor.candidates`, so any difference in evidence ranking is attributable
to the scoring function, not to a different search space.

* `recent`          -- recency-only floor.
* `bm25`            -- sparse lexical retrieval.
* `lsa_dense`       -- TF-IDF followed by truncated SVD, i.e. a classic dense
                       vector retriever. This stands in for a neural bi-encoder;
                       swapping in one is a `fit()` change, not a protocol change.
* `graph_community` -- static (time-agnostic) community detection plus recency
                       tie-breaking. This is the closest thing to a GraphRAG
                       "community summary" retriever that can be built without
                       an LLM, and it is the ablation that isolates the value of
                       temporal modelling inside TERGRA.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Dict, List, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

import networkx as nx

from ..config import Config
from ..graph.builder import TemporalEventGraph
from ..schema import Corpus, Query
from .base import Attributor, BM25, Prediction, ScoredEvent


def _normalise(values: np.ndarray) -> np.ndarray:
    peak = float(values.max()) if values.size else 0.0
    if peak <= 0:
        return np.zeros_like(values)
    return values / peak


class RecentEvents(Attributor):
    name = "recent"

    def predict(self, corpus: Corpus, query: Query) -> Prediction:
        candidates = self.candidates(query)
        observations = self.observations(corpus, query)
        candidates.sort(key=lambda ev: (-ev.event_time.timestamp(), ev.event_id))
        scored = []
        n = max(len(candidates), 1)
        for rank, ev in enumerate(candidates):
            scored.append(
                ScoredEvent(ev.event_id, float(1.0 - rank / n), {"recency": 1.0 - rank / n})
            )
        top_time = candidates[0].event_time if candidates else None
        label, rev_time, conf = self.posthoc_label(observations, top_time)
        return self.finalize(query, label, rev_time, conf, scored, {"n_candidates": len(candidates)})


class BM25Retriever(Attributor):
    name = "bm25"

    def predict(self, corpus: Corpus, query: Query) -> Prediction:
        candidates = self.candidates(query)
        observations = self.observations(corpus, query)
        if not candidates:
            return self.finalize(query, "none", None, 0.0, [], {"n_candidates": 0})
        index = BM25({ev.event_id: ev.text for ev in candidates})
        raw = index.scores(query.text)
        norm = _normalise(raw)
        scored = [
            ScoredEvent(ev.event_id, float(norm[idx]), {"lexical": float(norm[idx])})
            for idx, ev in enumerate(candidates)
        ]
        best = candidates[int(np.argmax(raw))]
        label, rev_time, conf = self.posthoc_label(observations, best.event_time)
        return self.finalize(query, label, rev_time, conf, scored, {"n_candidates": len(candidates)})


class LSADenseRetriever(Attributor):
    name = "lsa_dense"
    requires_fit = True

    def __init__(self, cfg: Config, graph: TemporalEventGraph):
        super().__init__(cfg, graph)
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.event_ids: List[str] = []
        self.embeddings: np.ndarray | None = None

    def fit(self, corpus: Corpus, train_query_ids: Sequence[str]) -> None:
        self.event_ids = [ev.event_id for ev in corpus.events]
        texts = [ev.text for ev in corpus.events]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        matrix = self.vectorizer.fit_transform(texts)
        n_components = int(min(128, max(2, matrix.shape[1] - 1)))
        self.svd = TruncatedSVD(n_components=n_components, random_state=int(self.cfg.get("seed")))
        self.embeddings = self.svd.fit_transform(matrix)
        self.embeddings = self.embeddings / np.clip(
            np.linalg.norm(self.embeddings, axis=1, keepdims=True), 1e-9, None
        )

    def predict(self, corpus: Corpus, query: Query) -> Prediction:
        if self.vectorizer is None or self.svd is None or self.embeddings is None:
            raise RuntimeError("LSADenseRetriever.fit must be called before predict")
        index = {eid: idx for idx, eid in enumerate(self.event_ids)}
        # A method can only score events it indexed during fit; anything outside
        # the fit vocabulary is invisible to it rather than a crash.
        candidates = [ev for ev in self.candidates(query) if ev.event_id in index]
        observations = self.observations(corpus, query)
        if not candidates:
            return self.finalize(query, "none", None, 0.0, [], {"n_candidates": 0})
        q = self.svd.transform(self.vectorizer.transform([query.text]))
        q = q / np.clip(np.linalg.norm(q), 1e-9, None)
        raw = np.array(
            [float(self.embeddings[index[ev.event_id]] @ q[0]) for ev in candidates]
        )
        norm = _normalise(np.clip(raw, 0, None))
        scored = [
            ScoredEvent(ev.event_id, float(norm[idx]), {"lexical": float(norm[idx])})
            for idx, ev in enumerate(candidates)
        ]
        best = candidates[int(np.argmax(raw))]
        label, rev_time, conf = self.posthoc_label(observations, best.event_time)
        return self.finalize(query, label, rev_time, conf, scored, {"n_candidates": len(candidates)})


class GraphCommunityRetriever(Attributor):
    name = "graph_community"

    def __init__(self, cfg: Config, graph: TemporalEventGraph):
        super().__init__(cfg, graph)
        self.community_of: Dict[str, int] = {}
        self._build_communities()

    def _build_communities(self) -> None:
        g = nx.Graph()
        for node_id in self.graph.nodes:
            g.add_node(node_id)
        for src, neighbours in self.graph.adjacency.items():
            for dst in neighbours:
                if src < dst:
                    g.add_edge(src, dst)
        communities = nx.community.label_propagation_communities(g)
        for idx, members in enumerate(communities):
            for node in members:
                self.community_of[node] = idx

    def predict(self, corpus: Corpus, query: Query) -> Prediction:
        candidates = self.candidates(query)
        observations = self.observations(corpus, query)
        if not candidates:
            return self.finalize(query, "none", None, 0.0, [], {"n_candidates": 0})
        target_comm = self.community_of.get(query.object_id, -1)
        horizon = (query.analysis_time - query.window_start).total_seconds() / 86400.0
        scored = []
        for ev in candidates:
            same = 1.0 if self.community_of.get(ev.event_id, -2) == target_comm else 0.0
            age = (query.analysis_time - ev.event_time).total_seconds() / 86400.0
            recency = float(np.exp(-max(age, 0.0) / max(horizon, 1.0)))
            score = 0.7 * same + 0.3 * recency
            scored.append(ScoredEvent(ev.event_id, score, {"community": same, "recency": recency}))
        best = max(candidates, key=lambda ev: (self.community_of.get(ev.event_id, -2) == target_comm, ev.event_time))
        label, rev_time, conf = self.posthoc_label(observations, best.event_time)
        return self.finalize(
            query, label, rev_time, conf, scored,
            {"n_candidates": len(candidates), "community_size": float(sum(1 for v in self.community_of.values() if v == target_comm))},
        )
