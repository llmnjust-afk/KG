"""JSONL I/O and corpus validation.

The on-disk format is five JSONL files, one record per line:

    entities.jsonl       Entity
    events.jsonl         Event
    observations.jsonl   Observation
    queries.jsonl        Query
    gold.jsonl           Gold

This flat format is intentionally boring so that a real corpus (RumourEval,
PHEME, a vendor export) can be mapped into it with a 30-line adapter and so
that every intermediate artefact is diffable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

from ..schema import Corpus, Entity, Event, Gold, Observation, Query

FILENAMES = {
    "entities": "entities.jsonl",
    "events": "events.jsonl",
    "observations": "observations.jsonl",
    "queries": "queries.jsonl",
    "gold": "gold.jsonl",
}


def read_jsonl(path: str | Path) -> List[Dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"missing required file: {path}")
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def load_corpus(data_dir: str | Path, validate: bool = True) -> Corpus:
    data_dir = Path(data_dir)
    entities = [Entity.from_dict(r) for r in read_jsonl(data_dir / FILENAMES["entities"])]
    events = [Event.from_dict(r) for r in read_jsonl(data_dir / FILENAMES["events"])]
    observations = [
        Observation.from_dict(r) for r in read_jsonl(data_dir / FILENAMES["observations"])
    ]
    queries = [Query.from_dict(r) for r in read_jsonl(data_dir / FILENAMES["queries"])]
    gold = {r["query_id"]: Gold.from_dict(r) for r in read_jsonl(data_dir / FILENAMES["gold"])}
    corpus = Corpus(
        entities=entities,
        events=events,
        observations=observations,
        queries=queries,
        gold=gold,
    )
    if validate:
        corpus.validate()
    return corpus


def save_corpus(corpus: Corpus, data_dir: str | Path) -> Dict[str, int]:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    counts = {
        "entities": write_jsonl(
            data_dir / FILENAMES["entities"], (e.to_dict() for e in corpus.entities)
        ),
        "events": write_jsonl(
            data_dir / FILENAMES["events"], (e.to_dict() for e in corpus.events)
        ),
        "observations": write_jsonl(
            data_dir / FILENAMES["observations"],
            (o.to_dict() for o in corpus.observations),
        ),
        "queries": write_jsonl(
            data_dir / FILENAMES["queries"], (q.to_dict() for q in corpus.queries)
        ),
        "gold": write_jsonl(
            data_dir / FILENAMES["gold"], (g.to_dict() for g in corpus.gold.values())
        ),
    }
    manifest = {
        "protocol": "kgor-jsonl-v1",
        "counts": counts,
        "frozen": True,
    }
    with open(data_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    return counts


def iter_jsonl(path: str | Path) -> Iterator[Dict]:
    for row in read_jsonl(path):
        yield row
