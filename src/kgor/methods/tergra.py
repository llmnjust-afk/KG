"""TERGRA -- Temporal Event-graph Retrieval for reversal Attribution.

A query is answered in four deterministic steps:

1. **Detect** the changepoint `tau` on the visible stance series (same detector
   that produces the reference labels, so an ablation is a real ablation).
2. **Retrieve** a candidate pool bounded by `event_time` and `available_at`
   (shared with every baseline).
3. **Score** each candidate as a weighted sum of four interpretable components:

   * `temporal` -- `exp(-|t_e - tau| / tau_days)`. Concentrates attention on the
     moment the aggregate stance moved, rather than on "recent".
   * `graph`    -- `1 / (1 + d)`, where `d` is the BFS distance from the events
     the visible posts actually cite, plus a role bonus when the candidate
     participates in the queried object.
   * `shift`    -- the local stance contrast across the event's own timestamp,
     i.e. did the aggregate move right after this event?
   * `lexical`  -- BM25 between the query text and the event text.

4. **Emit** the ranked list plus the availability-bounded evidence subgraph.

No component is learned. Every weight and every ablation is in the config, so
the full method, any leave-one-out variant, and the leaky probe all run through
the same code path.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..changepoint import ChangePoint, bin_series
from ..config import Config
from ..graph.builder import TemporalEventGraph
from ..schema import Corpus, Event, Query
from .base import Attributor, BM25, Prediction, ScoredEvent


class TERGRA(Attributor):
    name = "tergra"

    def __init__(self, cfg: Config, graph: TemporalEventGraph):
        super().__init__(cfg, graph)
        self.weights: Dict[str, float] = dict(cfg.get("method.weights", {}))
        self.tau_days = float(cfg.get("method.temporal.tau_days", 5.0))
        self.max_depth = int(cfg.get("graph.max_bfs_depth", 3))
        self.force_components: Optional[set] = None
        self._label_suffix = ""

    # -- component helpers ---------------------------------------------
    def _active_weights(self) -> Dict[str, float]:
        out = {}
        for name, weight in self.weights.items():
            if self.ablate.get(name, False):
                out[name] = 0.0
            else:
                out[name] = float(weight)
        if self.force_components is not None:
            for name in out:
                if name not in self.force_components:
                    out[name] = 0.0
        return out

    def _reference_time(self, cp: Optional[ChangePoint], query: Query) -> datetime:
        if self.ablate.get("changepoint", False) or cp is None:
            return query.window_end
        return cp.time

    def _temporal(self, events: Sequence[Event], reference: datetime) -> np.ndarray:
        return np.array(
            [
                float(np.exp(-abs((ev.event_time - reference).total_seconds() / 86400.0) / max(self.tau_days, 1e-6)))
                for ev in events
            ]
        )

    def _graph(self, events: Sequence[Event], corpus: Corpus, query: Query, reference: datetime) -> np.ndarray:
        horizon = timedelta(days=7)
        seeds = set()
        for obs in self.observations(corpus, query):
            if abs((obs.published_at - reference).total_seconds()) <= horizon.total_seconds():
                seeds.update(ref for ref in obs.event_refs if ref in self.graph.nodes)
        if not seeds:
            return np.zeros(len(events))
        dist = self.graph.bfs_distance(seeds, max_depth=self.max_depth, available_by=query.analysis_time)
        out = np.zeros(len(events))
        for idx, ev in enumerate(events):
            d = dist.get(ev.event_id)
            proximity = 0.0 if d is None else 1.0 / (1.0 + d)
            role = 1.0 if query.object_id in ev.object_ids else 0.0
            out[idx] = min(1.0, 0.75 * proximity + 0.25 * role)
        return out

    def _shift(self, events: Sequence[Event], observations, query: Query) -> np.ndarray:
        times, means, counts = bin_series(
            observations, self.bin_days, query.window_start, query.window_end
        )
        if len(times) < 3:
            return np.zeros(len(events))
        stamps = np.array([t.timestamp() for t in times])
        out = np.zeros(len(events))
        for idx, ev in enumerate(events):
            pos = int(np.searchsorted(stamps, ev.event_time.timestamp(), side="right"))
            lo = max(pos - 2, 0)
            hi = min(pos + 2, len(means))
            before = means[lo:pos]
            after = means[pos:hi]
            if before.size == 0 or after.size == 0:
                continue
            out[idx] = min(1.0, abs(float(after.mean() - before.mean())) / 2.0)
        return out

    def _lexical(self, events: Sequence[Event], query: Query) -> np.ndarray:
        if not events:
            return np.zeros(0)
        index = BM25({ev.event_id: ev.text for ev in events},
                     k1=1.5, b=0.75)
        raw = index.scores(query.text)
        peak = float(raw.max()) if raw.size else 0.0
        return raw / peak if peak > 0 else np.zeros(len(events))

    # -- main entry point ----------------------------------------------
    def predict(self, corpus: Corpus, query: Query) -> Prediction:
        observations = self.observations(corpus, query)
        cp = self.detect(observations, query)
        reference = self._reference_time(cp, query)
        candidates = self.candidates(query)
        if not candidates:
            return self.finalize(query, "none", None, 0.0, [], {"n_candidates": 0})

        components = {
            "temporal": self._temporal(candidates, reference),
            "graph": self._graph(candidates, corpus, query, reference),
            "shift": self._shift(candidates, observations, query),
            "lexical": self._lexical(candidates, query),
        }
        weights = self._active_weights()
        total = np.zeros(len(candidates))
        for name, values in components.items():
            total += weights.get(name, 0.0) * values
        if total.max() > 0:
            total = total / total.max()

        scored = [
            ScoredEvent(
                candidates[idx].event_id,
                float(total[idx]),
                {name: float(values[idx]) for name, values in components.items()},
            )
            for idx in range(len(candidates))
        ]

        label, rev_time, conf = self.label_from_changepoint(cp)
        diagnostics = {
            "n_candidates": float(len(candidates)),
            "delta": 0.0 if cp is None else float(cp.delta),
            "gain": 0.0 if cp is None else float(cp.gain),
            "reference_time": reference.timestamp(),
        }
        return self.finalize(query, label, rev_time, conf, scored, diagnostics)


class TemporalProximityOnly(TERGRA):
    """Ablation: changepoint detected, but ranking ignores graph, shift, text."""

    name = "changepoint_only"

    def __init__(self, cfg: Config, graph: TemporalEventGraph):
        super().__init__(cfg, graph)
        self.force_components = {"temporal"}
