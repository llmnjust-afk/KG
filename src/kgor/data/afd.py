"""Adapter: Wikipedia Articles-for-Deletion corpus -> kgor corpus.

Source: ConvoKit `wiki-articles-for-deletion-corpus` (CC BY-SA 4.0, Wikipedia
revision history). Each discussion is one query; votes are observations.

Mapping and its assumptions (docs/DATA_FORMAT.md S7):

    object        the deletion discussion (`afd:<conversation_id>`)
    subject       the participating community, because the stance series is an
                  aggregate over voters, not one person
    event         every utterance (nomination, vote, comment) with its text
    observation   one per vote: delete = +1, keep = -1, other/abstain = 0
    citations     utterance -> utterances it cites (real argument structure)
    gold label    derived by an INDEPENDENT rule: sign of the vote balance in the
                  first 30 % vs the last 30 %. Not human annotation.
    gold time     first vote after which the remaining balance keeps the final
                  sign. Also a rule, not a human judgement.
    gold evidence none. The corpus has no annotation of *which* argument changed
                  which voter's mind, so attribution is NOT evaluated on it.

`available_at == published_at == revision timestamp`: Wikipedia makes a revision
visible immediately, so no ingestion lag is modelled. This is an assumption, not
a measurement, and it is the reason the corpus cannot test availability latency.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

from ..schema import Corpus, Entity, Event, Gold, Observation, Query, format_time, parse_time

VOTE_TO_STANCE = {"delete": 1, "keep": -1}


def _slug(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def _conversations(path: Path) -> Iterator[List[Dict]]:
    """Yield one conversation's utterances at a time (the file is grouped)."""
    buffer: List[Dict] = []
    current: Optional[str] = None
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["conversation_id"] != current:
                if buffer:
                    yield buffer
                buffer, current = [], row["conversation_id"]
            buffer.append(row)
    if buffer:
        yield buffer


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def derive_reference(votes: List[Dict], early: float = 0.3, late: float = 0.3):
    """Independent rule producing (label, flip_time). No changepoint fitting."""
    signs = [VOTE_TO_STANCE[v["meta"]["label"]] for v in votes]
    n = len(signs)
    k_early = max(1, int(round(n * early)))
    k_late = max(1, int(round(n * late)))
    early_sign = _sign(sum(signs[:k_early]))
    late_sign = _sign(sum(signs[-k_late:]))
    if early_sign == 0 or late_sign == 0 or early_sign == late_sign:
        return "none", None
    label = "pos_to_neg" if early_sign > 0 else "neg_to_pos"
    flip = None
    for idx in range(1, n):
        if _sign(sum(signs[idx:])) == late_sign:
            flip = parse_time(votes[idx]["timestamp"])
            break
    return label if flip is not None else "none", flip


def convert(
    src: Path,
    out: Path,
    min_votes: int = 10,
    max_discussions: Optional[int] = None,
    max_chars: int = 2000,
    max_span_days: float = 365.0,
    keep_negatives: int = 150,
) -> Dict[str, object]:
    src = Path(src)
    utterances = src / "utterances.jsonl"
    if not utterances.exists():
        raise FileNotFoundError(f"{utterances} not found; unpack the corpus first")

    entities: Dict[str, Entity] = {}
    events: List[Event] = []
    observations: List[Observation] = []
    queries: List[Query] = []
    gold: Dict[str, Gold] = {}

    community = Entity("community", "discussion participants", "subject")
    entities[community.entity_id] = community

    stats = Counter()
    for rows in _conversations(utterances):
        stats["discussions_seen"] += 1
        votes = [
            r for r in rows
            if (r.get("meta") or {}).get("type") == "vote"
            and (r.get("meta") or {}).get("label") in VOTE_TO_STANCE
        ]
        if len(votes) < min_votes:
            stats["skipped_too_few_votes"] += 1
            continue
        votes.sort(key=lambda r: r["timestamp"])
        span_days = (votes[-1]["timestamp"] - votes[0]["timestamp"]) / 86400.0
        if span_days > max_span_days:
            stats["skipped_implausible_span"] += 1
            continue
        label, flip = derive_reference(votes)
        if label == "none" or flip is None:
            # Keep a capped number of discussions with no majority flip so that
            # abstention is scored rather than free (all-positive data makes
            # macro-F1 reward "always predict a reversal").
            if stats["negatives_kept"] >= keep_negatives:
                stats["skipped_no_reversal"] += 1
                continue
            stats["negatives_kept"] += 1
            label, flip = "none", None

        conv = rows[0]["conversation_id"]
        object_id = f"afd:{conv}"
        entities[object_id] = Entity(object_id, f"deletion discussion {conv}", "object")
        stats["discussions_kept"] += 1

        ids = set()
        row_ids = {r["id"] for r in rows}
        for row in rows:
            uid = row["id"]
            text = (row.get("text") or "").strip()
            if not text or uid in ids:
                continue
            ids.add(uid)
            ts = parse_time(row["timestamp"])
            speaker = row.get("speaker") or "anon"
            actor_id = f"user:{_slug(speaker)}"
            entities.setdefault(actor_id, Entity(actor_id, speaker, "actor"))
            m = row.get("meta") or {}
            events.append(Event(
                event_id=uid,
                event_time=ts,
                published_at=ts,
                available_at=ts,
                event_type=str(m.get("type") or "comment").replace(" ", "_"),
                text=text[:max_chars],
                actor_ids=[actor_id],
                object_ids=[object_id],
                citations=[c for c in (m.get("citations") or []) if c in row_ids and c != uid],
            ))
            stats["events"] += 1

        for idx, row in enumerate(votes):
            ts = parse_time(row["timestamp"])
            speaker = row.get("speaker") or "anon"
            actor_id = f"user:{_slug(speaker)}"
            entities.setdefault(actor_id, Entity(actor_id, speaker, "actor"))
            observations.append(Observation(
                obs_id=f"{row['id']}#v{idx}",
                author_id=actor_id,
                subject_id=community.entity_id,
                object_id=object_id,
                stance=VOTE_TO_STANCE[row["meta"]["label"]],
                published_at=ts,
                available_at=ts,
                event_refs=[row["id"]] if row["id"] in ids else [],
            ))
            stats["observations"] += 1

        times = [parse_time(r["timestamp"]) for r in rows]
        qid = f"q:{conv}"
        queries.append(Query(
            query_id=qid,
            subject_id=community.entity_id,
            object_id=object_id,
            analysis_time=max(times) + timedelta(days=1),
            window_start=min(times),
            window_end=max(times) + timedelta(days=1),
            text=f"Which arguments changed the outcome of the deletion discussion {conv}?",
        ))
        gold[qid] = Gold(
            query_id=qid,
            reversal_label=label,
            reversal_time=flip,
            evidence_event_ids=[],
        )
        if max_discussions and stats["discussions_kept"] >= max_discussions:
            break

    corpus = Corpus(
        entities=sorted(entities.values(), key=lambda e: e.entity_id),
        events=events,
        observations=observations,
        queries=queries,
        gold=gold,
    )
    corpus.validate()

    out = Path(out)
    from .io import save_corpus
    counts = save_corpus(corpus, out)
    manifest = {
        "source": "convokit:wiki-articles-for-deletion-corpus",
        "licence": "CC BY-SA 4.0 (Wikipedia revision history)",
        "label_provenance": "rule: early-30%-vs-late-30% vote balance (not human annotation)",
        "evidence_annotation": "absent — attribution is not evaluated on this corpus",
        "available_at_assumption": "equals published_at (revision made visible immediately)",
        "converter": {"min_votes": min_votes, "max_discussions": max_discussions,
                      "max_chars": max_chars, "max_span_days": max_span_days,
                      "keep_negatives": keep_negatives},
        "stats": dict(stats),
        "counts": counts,
        "built_at": format_time(parse_time("2026-12-02T00:00:00Z")),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest
