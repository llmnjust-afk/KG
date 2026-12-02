"""Shared method interface and scoring utilities.

Every method answers exactly one query at a time and returns a `Prediction`.
The interface is intentionally narrow so that baselines and the proposed method
go through identical data plumbing: same candidate pool, same visible
observations, same output schema, same evaluator.

`Prediction.attribution` is a **relevance ranking**, never a causal claim. See
docs/TASK_DEFINITION.md S1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..changepoint import ChangePoint, bin_series, detect_changepoint, label_from_delta, visible_observations
from ..config import Config
from ..graph.builder import TemporalEventGraph, candidate_events, visible_subgraph
from ..schema import Corpus, Event, Observation, Query


@dataclass
class ScoredEvent:
    event_id: str
    score: float
    components: Dict[str, float] = field(default_factory=dict)


@dataclass
class Prediction:
    query_id: str
    method: str
    reversal_label: str
    reversal_time: Optional[datetime]
    confidence: float
    attribution: List[ScoredEvent]
    evidence_subgraph: Dict[str, List[str]] = field(default_factory=dict)
    diagnostics: Dict[str, float] = field(default_factory=dict)

    def evidence_ids(self, k: int = 10) -> List[str]:
        return [item.event_id for item in self.attribution[:k]]


class Attributor:
    name = "base"
    requires_fit = False

    def __init__(self, cfg: Config, graph: TemporalEventGraph):
        self.cfg = cfg
        self.graph = graph
        self.top_k = int(cfg.get("method.top_k", 10))
        self.lookback_days = float(cfg.get("data.lookback_days", 14))
        self.bin_days = int(cfg.get("data.bin_days", 3))
        self.cp_min_delta = float(cfg.get("changepoint.min_delta", 0.35))
        self.cp_min_bin_obs = float(cfg.get("changepoint.min_bin_obs", 4))
        self.cp_penalty = float(cfg.get("changepoint.penalty", 2.0))
        self.ablate = dict(cfg.get("method.ablate", {}))

    # -- lifecycle -----------------------------------------------------
    def fit(self, corpus: Corpus, train_query_ids: Sequence[str]) -> None:
        """Fit on training queries only. Must never touch test gold labels."""
        return None

    def predict(self, corpus: Corpus, query: Query) -> Prediction:  # pragma: no cover
        raise NotImplementedError

    # -- shared primitives ---------------------------------------------
    def candidates(self, query: Query) -> List[Event]:
        return candidate_events(
            self.graph,
            query,
            lookback_days=self.lookback_days,
            respect_timecut=not bool(self.ablate.get("timecut", False)),
        )

    def observations(self, corpus: Corpus, query: Query) -> List[Observation]:
        return visible_observations(corpus.observations, query, subject_id=query.subject_id)

    def detect(self, observations: Sequence[Observation], query: Query) -> Optional[ChangePoint]:
        times, means, counts = bin_series(
            observations, self.bin_days, query.window_start, query.window_end
        )
        if len(times) < 4:
            return None
        return detect_changepoint(
            means, counts, times, self.cp_min_delta, self.cp_min_bin_obs, self.cp_penalty
        )

    def label_from_changepoint(self, cp: Optional[ChangePoint]) -> Tuple[str, Optional[datetime], float]:
        if cp is None:
            return "none", None, 0.0
        label = label_from_delta(cp.delta, self.cp_min_delta)
        if label == "none":
            return "none", None, 0.0
        return label, cp.time, float(min(1.0, abs(cp.delta)))

    def posthoc_label(
        self,
        observations: Sequence[Observation],
        reference_time: Optional[datetime],
    ) -> Tuple[str, Optional[datetime], float]:
        """Label implied by the stance gap around a method's own top event.

        Used by retrieval baselines, which have no changepoint model. This keeps
        the reversal head comparable without pretending the baselines can
        localise a change.
        """
        if reference_time is None or not observations:
            return "none", None, 0.0
        window = timedelta(days=7)
        before = [o.stance for o in observations if reference_time - window <= o.published_at < reference_time]
        after = [o.stance for o in observations if reference_time <= o.published_at <= reference_time + window]
        if len(before) < 2 or len(after) < 2:
            return "none", None, 0.0
        delta = float(np.mean(after) - np.mean(before))
        label = label_from_delta(delta, self.cp_min_delta)
        if label == "none":
            return "none", None, 0.0
        return label, reference_time, float(min(1.0, abs(delta)))

    def finalize(
        self,
        query: Query,
        label: str,
        reversal_time: Optional[datetime],
        confidence: float,
        scored: List[ScoredEvent],
        diagnostics: Optional[Dict[str, float]] = None,
    ) -> Prediction:
        scored.sort(key=lambda item: (-item.score, item.event_id))
        scored = scored[: self.top_k]
        seeds = [item.event_id for item in scored[:3]]
        subgraph = visible_subgraph(
            self.graph, seeds, query.analysis_time, max_depth=2
        )
        return Prediction(
            query_id=query.query_id,
            method=self.name,
            reversal_label=label,
            reversal_time=reversal_time,
            confidence=round(float(confidence), 6),
            attribution=scored,
            evidence_subgraph=subgraph,
            diagnostics=diagnostics or {},
        )


# ----------------------------------------------------------------------
# Text utilities shared by the lexical and dense baselines and by TERGRA.
# ----------------------------------------------------------------------

def tokenize(text: str) -> List[str]:
    return [tok for tok in "".join(
        ch.lower() if (ch.isalnum() or ch.isspace()) else " " for ch in text
    ).split() if tok]


class BM25:
    """Small, dependency-free BM25 over a fixed document set."""

    def __init__(self, docs: Dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.doc_ids = list(docs)
        self.tokens = [tokenize(docs[doc_id]) for doc_id in self.doc_ids]
        self.k1 = k1
        self.b = b
        self.doc_len = np.array([len(t) for t in self.tokens], dtype=float)
        self.avg_len = float(self.doc_len.mean()) if len(self.doc_len) else 0.0
        self.tf: List[Dict[str, int]] = []
        df: Dict[str, int] = {}
        for tokens in self.tokens:
            counts: Dict[str, int] = {}
            for tok in tokens:
                counts[tok] = counts.get(tok, 0) + 1
            self.tf.append(counts)
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1
        n = max(len(self.doc_ids), 1)
        self.idf = {tok: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for tok, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q_tokens = set(tokenize(query))
        out = np.zeros(len(self.doc_ids), dtype=float)
        for idx, counts in enumerate(self.tf):
            denom_norm = self.k1 * (
                1.0 - self.b + self.b * (self.doc_len[idx] / max(self.avg_len, 1e-9))
            )
            score = 0.0
            for tok in q_tokens:
                freq = counts.get(tok, 0)
                if freq == 0:
                    continue
                score += self.idf.get(tok, 0.0) * (freq * (self.k1 + 1.0)) / (freq + denom_norm)
            out[idx] = score
        return out
