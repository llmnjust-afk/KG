"""Core data types for temporal event-graph opinion reversal attribution.

Every timestamp is timezone-aware UTC. Three distinct times are kept for each
node (see docs/TASK_DEFINITION.md S4):

    event_time    -- when it happened in the world
    published_at  -- when the describing post was published
    available_at  -- when a system could first have seen it (>= published_at)

`available_at` is the only field used as a retrieval cutoff. `published_at` is
carried for auditing and display.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

STANCE_VALUES = (-1, 0, 1)
LABELS = ("none", "neg_to_pos", "pos_to_neg")


def parse_time(value: Any) -> datetime:
    """Parse an ISO-8601 string or datetime into an aware UTC datetime."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
    elif isinstance(value, (int, float)):
        dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
    else:
        raise TypeError(f"cannot parse timestamp of type {type(value)!r}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_time(value: datetime) -> str:
    """Serialise an aware datetime as a compact UTC ISO-8601 string."""
    return parse_time(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Entity:
    entity_id: str
    name: str
    entity_type: str
    aliases: List[str] = field(default_factory=list)

    def validate(self) -> None:
        _require(bool(self.entity_id), "entity_id must be non-empty")
        _require(bool(self.name), f"entity {self.entity_id}: name must be non-empty")

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "Entity":
        return cls(
            entity_id=row["entity_id"],
            name=row["name"],
            entity_type=row.get("entity_type", "unknown"),
            aliases=list(row.get("aliases", [])),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Event:
    event_id: str
    event_time: datetime
    available_at: datetime
    published_at: datetime
    event_type: str
    text: str
    keywords: List[str] = field(default_factory=list)
    actor_ids: List[str] = field(default_factory=list)
    object_ids: List[str] = field(default_factory=list)
    # Events this event cites (an argument replying to, or quoting, another).
    # Empty for corpora that carry no citation structure.
    citations: List[str] = field(default_factory=list)

    def validate(self) -> None:
        _require(bool(self.event_id), "event_id must be non-empty")
        _require(bool(self.text), f"event {self.event_id}: text must be non-empty")
        _require(
            self.event_time <= self.available_at,
            f"event {self.event_id}: event_time {self.event_time} is after "
            f"available_at {self.available_at}",
        )
        _require(
            self.published_at <= self.available_at,
            f"event {self.event_id}: published_at is after available_at",
        )

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "Event":
        published = row.get("published_at", row.get("available_at"))
        return cls(
            event_id=row["event_id"],
            event_time=parse_time(row["event_time"]),
            available_at=parse_time(row["available_at"]),
            published_at=parse_time(published),
            event_type=row.get("event_type", "unknown"),
            text=row["text"],
            keywords=list(row.get("keywords", [])),
            actor_ids=list(row.get("actor_ids", [])),
            object_ids=list(row.get("object_ids", [])),
            citations=list(row.get("citations", [])),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_time": format_time(self.event_time),
            "available_at": format_time(self.available_at),
            "published_at": format_time(self.published_at),
            "event_type": self.event_type,
            "text": self.text,
            "keywords": list(self.keywords),
            "actor_ids": list(self.actor_ids),
            "object_ids": list(self.object_ids),
            "citations": list(self.citations),
        }

    @classmethod
    def from_observation(cls, **kwargs: Any) -> "Event":
        return cls(**kwargs)


@dataclass(frozen=True)
class Observation:
    obs_id: str
    author_id: str
    subject_id: str
    object_id: str
    stance: int
    published_at: datetime
    available_at: datetime
    event_refs: List[str] = field(default_factory=list)

    def validate(self) -> None:
        _require(bool(self.obs_id), "obs_id must be non-empty")
        _require(
            self.stance in STANCE_VALUES,
            f"observation {self.obs_id}: stance {self.stance} not in {STANCE_VALUES}",
        )
        _require(
            self.published_at <= self.available_at,
            f"observation {self.obs_id}: published_at is after available_at",
        )

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "Observation":
        return cls(
            obs_id=row["obs_id"],
            author_id=row["author_id"],
            subject_id=row.get("subject_id", row["author_id"]),
            object_id=row["object_id"],
            stance=int(row["stance"]),
            published_at=parse_time(row["published_at"]),
            available_at=parse_time(row.get("available_at", row["published_at"])),
            event_refs=list(row.get("event_refs", [])),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "obs_id": self.obs_id,
            "author_id": self.author_id,
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "stance": self.stance,
            "published_at": format_time(self.published_at),
            "available_at": format_time(self.available_at),
            "event_refs": list(self.event_refs),
        }


@dataclass(frozen=True)
class Query:
    query_id: str
    subject_id: str
    object_id: str
    window_start: datetime
    window_end: datetime
    analysis_time: datetime
    text: str = ""

    def validate(self) -> None:
        _require(bool(self.query_id), "query_id must be non-empty")
        _require(
            self.window_start < self.window_end,
            f"query {self.query_id}: empty or inverted window",
        )
        _require(
            self.analysis_time >= self.window_end,
            f"query {self.query_id}: analysis_time precedes window_end",
        )

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "Query":
        return cls(
            query_id=row["query_id"],
            subject_id=row["subject_id"],
            object_id=row["object_id"],
            window_start=parse_time(row["window_start"]),
            window_end=parse_time(row["window_end"]),
            analysis_time=parse_time(row["analysis_time"]),
            text=row.get("text", ""),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "window_start": format_time(self.window_start),
            "window_end": format_time(self.window_end),
            "analysis_time": format_time(self.analysis_time),
            "text": self.text,
        }


@dataclass(frozen=True)
class Gold:
    """Reference label for a query.

    `evidence_event_ids` are *relevance* references (see TASK_DEFINITION S6),
    not causal ground truth.
    """

    query_id: str
    reversal_label: str
    reversal_time: Optional[datetime]
    evidence_event_ids: List[str] = field(default_factory=list)

    def validate(self) -> None:
        _require(
            self.reversal_label in LABELS,
            f"gold {self.query_id}: unknown label {self.reversal_label!r}",
        )
        if self.reversal_label == "none":
            _require(
                self.reversal_time is None,
                f"gold {self.query_id}: 'none' must not carry a reversal_time",
            )
        else:
            _require(
                self.reversal_time is not None,
                f"gold {self.query_id}: reversal label needs a reversal_time",
            )

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "Gold":
        rt = row.get("reversal_time")
        return cls(
            query_id=row["query_id"],
            reversal_label=row["reversal_label"],
            reversal_time=parse_time(rt) if rt else None,
            evidence_event_ids=list(row.get("evidence_event_ids", [])),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "reversal_label": self.reversal_label,
            "reversal_time": (
                format_time(self.reversal_time) if self.reversal_time else None
            ),
            "evidence_event_ids": list(self.evidence_event_ids),
        }


@dataclass
class Corpus:
    entities: List[Entity]
    events: List[Event]
    observations: List[Observation]
    queries: List[Query]
    gold: Dict[str, Gold]

    def validate(self) -> None:
        entity_ids = {e.entity_id for e in self.entities}
        _require(
            len(entity_ids) == len(self.entities),
            "duplicate entity_id in corpus",
        )
        event_ids = {e.event_id for e in self.events}
        _require(len(event_ids) == len(self.events), "duplicate event_id in corpus")
        obs_ids = {o.obs_id for o in self.observations}
        _require(
            len(obs_ids) == len(self.observations), "duplicate obs_id in corpus"
        )

        for entity in self.entities:
            entity.validate()
        for event in self.events:
            event.validate()
            for aid in event.actor_ids + event.object_ids:
                _require(
                    aid in entity_ids,
                    f"event {event.event_id}: dangling entity reference {aid}",
                )
            for cited in event.citations:
                _require(
                    cited in event_ids,
                    f"event {event.event_id}: cites unknown event {cited}",
                )
                _require(
                    cited != event.event_id,
                    f"event {event.event_id}: cites itself",
                )
        for obs in self.observations:
            obs.validate()
            _require(
                obs.author_id in entity_ids,
                f"observation {obs.obs_id}: unknown author {obs.author_id}",
            )
            _require(
                obs.object_id in entity_ids,
                f"observation {obs.obs_id}: unknown object {obs.object_id}",
            )
            _require(
                obs.subject_id in entity_ids,
                f"observation {obs.obs_id}: unknown subject {obs.subject_id}",
            )
            for ref in obs.event_refs:
                _require(
                    ref in event_ids,
                    f"observation {obs.obs_id}: unknown event reference {ref}",
                )

        query_ids = {q.query_id for q in self.queries}
        _require(
            len(query_ids) == len(self.queries), "duplicate query_id in corpus"
        )
        for query in self.queries:
            query.validate()
            _require(
                query.subject_id in entity_ids,
                f"query {query.query_id}: unknown subject {query.subject_id}",
            )
            _require(
                query.object_id in entity_ids,
                f"query {query.query_id}: unknown object {query.object_id}",
            )
            _require(
                query.query_id in self.gold,
                f"query {query.query_id}: missing gold row",
            )
        for gid, gold in self.gold.items():
            _require(gid in query_ids, f"gold row {gid} has no matching query")
            gold.validate()
            for eid in gold.evidence_event_ids:
                _require(
                    eid in event_ids,
                    f"gold {gid}: evidence {eid} is not an event in the corpus",
                )
