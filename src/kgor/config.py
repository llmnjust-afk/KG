"""Configuration loading with defaults, YAML files and CLI overrides.

Nothing in the code base reads environment variables for research settings, so
a run is fully described by the config file plus the command line recorded in
`results/<run>/config.yaml`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

DEFAULTS: Dict[str, Any] = {
    "protocol_version": "0.1.0",
    "seed": 13,
    "paths": {
        "data": "data/synthetic",
        "cache": "cache",
        "results": "results",
    },
    "data": {
        "bin_days": 3,
        "lookback_days": 14,
        "min_obs": 5,
    },
    "changepoint": {
        "min_delta": 0.35,
        "min_bin_obs": 4,
        "penalty": 2.0,
        "max_candidates": 200,
    },
    "graph": {
        "chain_gap_days": 10.0,
        "max_bfs_depth": 3,
    },
    "method": {
        "name": "tergra",
        "top_k": 10,
        "weights": {
            "temporal": 1.0,
            "graph": 0.8,
            "shift": 0.6,
            "lexical": 0.3,
        },
        "temporal": {"tau_days": 5.0},
        "ablate": {
            "timecut": False,
            "changepoint": False,
            "graph": False,
            "shift": False,
            "lexical": False,
        },
    },
    "eval": {
        "k_values": [1, 5, 10],
        "tolerance_days": 7.0,
        "bootstrap": 1000,
        "alpha": 0.05,
    },
    "synthesis": {
        "n_objects": 48,
        "n_subjects": 3,
        "n_actors_per_object": 30,
        "n_events_per_object": 22,
        "n_days": 180,
        "origin": "2026-01-01T00:00:00Z",
        "posts_per_actor_per_week": 2.0,
        "noise": 0.35,
        "reversal_prob": 0.75,
        "trigger_impact": 1.1,
        "ingest_lag_mean_days": 1.0,
        "ingest_lag_max_days": 6.0,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _coerce(text: str) -> Any:
    """Parse a CLI override value as YAML so `true`, `[1,2]`, `0.5` all work."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def apply_overrides(cfg: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Apply `a.b.c=value` overrides to a nested dict."""
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} is not of the form key=value")
        dotted, raw = item.split("=", 1)
        node = out
        parts = dotted.split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = _coerce(raw)
    return out


class Config:
    """Read-only dotted-access view over a nested configuration dict."""

    def __init__(self, data: Dict[str, Any]):
        self._data = data

    # -- construction -------------------------------------------------
    @classmethod
    def load(
        cls,
        path: Optional[str | Path] = None,
        overrides: Optional[Iterable[str]] = None,
    ) -> "Config":
        data = copy.deepcopy(DEFAULTS)
        if path is not None:
            with open(path, "r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"{path}: top level of config must be a mapping")
            data = _deep_merge(data, loaded)
        if overrides:
            data = apply_overrides(data, overrides)
        return cls(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        return cls(_deep_merge(DEFAULTS, data))

    # -- access -------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        sentinel = object()
        value = self.get(dotted, sentinel)
        if value is sentinel:
            raise KeyError(f"missing configuration key {dotted!r}")
        return value

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(self._data, handle, sort_keys=True)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self._data, handle, indent=2, sort_keys=True)

    def resolve(self, dotted: str) -> Path:
        """Resolve a path-valued key relative to the repository root."""
        return Path(str(self.require(dotted))).expanduser()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Config({sorted(self._data)})"
