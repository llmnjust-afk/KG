"""Method registry.

`build_method` is the only place that maps a name from the command line or a
config file to an object, so the set of comparable methods is enumerable and
cannot drift between scripts.
"""

from __future__ import annotations

from typing import Dict, List

from ..config import Config, apply_overrides
from ..graph.builder import TemporalEventGraph
from .base import Attributor
from .retrieval import (
    BM25Retriever,
    GraphCommunityRetriever,
    LSADenseRetriever,
    RecentEvents,
)
from .tergra import TERGRA, TemporalProximityOnly

BASELINES: Dict[str, type] = {
    "recent": RecentEvents,
    "bm25": BM25Retriever,
    "lsa_dense": LSADenseRetriever,
    "graph_community": GraphCommunityRetriever,
    "changepoint_only": TemporalProximityOnly,
}

# name -> list of `method.ablate.*` flags to switch on
ABLATIONS: Dict[str, List[str]] = {
    # Two-way ablation. Each of `temporal` and `shift` is individually
    # dispensable, but removing both collapses MRR (0.90 -> 0.64 on seed 13),
    # so leave-one-out alone would have wrongly certified them as dead.
    "tergra_no_change_prior": ["temporal", "shift"],
    "tergra_no_graph": ["graph"],
    "tergra_no_shift": ["shift"],
    "tergra_no_lexical": ["lexical"],
    "tergra_no_temporal": ["temporal"],
    "tergra_no_changepoint": ["changepoint"],
}

# Methods whose candidate pool is intentionally leaked. Used only by the audit,
# never reported alongside the fair comparison.
LEAKY_PROBES: Dict[str, List[str]] = {
    "tergra_leaky": ["timecut"],
}

ALL_METHODS = ["tergra"] + sorted(ABLATIONS) + sorted(BASELINES)


def build_method(name: str, cfg: Config, graph: TemporalEventGraph) -> Attributor:
    if name == "tergra":
        return TERGRA(cfg, graph)
    if name in ABLATIONS:
        overrides = [f"method.ablate.{flag}=true" for flag in ABLATIONS[name]]
        return TERGRA(Config(apply_overrides(cfg.to_dict(), overrides)), graph)
    if name in LEAKY_PROBES:
        overrides = [f"method.ablate.{flag}=true" for flag in LEAKY_PROBES[name]]
        return TERGRA(Config(apply_overrides(cfg.to_dict(), overrides)), graph)
    if name in BASELINES:
        return BASELINES[name](cfg, graph)
    raise KeyError(f"unknown method {name!r}; known: {', '.join(ALL_METHODS)}")


def expand(selection: str) -> List[str]:
    """Expand `all`, `baselines`, `ablations` or a comma-separated list."""
    if selection == "all":
        return list(ALL_METHODS)
    if selection == "baselines":
        return sorted(BASELINES)
    if selection == "ablations":
        return sorted(ABLATIONS)
    return [part.strip() for part in selection.split(",") if part.strip()]
