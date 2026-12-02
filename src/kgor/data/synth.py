"""Synthetic corpus generator.

WHY THIS EXISTS
---------------
No redistributable real corpus with (a) timestamped stance observations,
(b) an event graph and (c) reference reversal labels is bundled with this
repository. Rather than ship nothing, we ship a generator whose *latent process
is known*, which lets us check that the pipeline recovers a signal that is
actually there. This validates plumbing, metrics and leakage control. It is NOT
evidence that the method works on real opinion data, and every results table
must say so.

WHAT IS PLANTED (and therefore what the numbers can and cannot show)
--------------------------------------------------------------------
* A latent stance trajectory per (subject, object) driven by event impacts with
  exponential decay, observed as ordinal posts plus label noise.
* Optional reversals: one trigger event with a large signed impact.
* `lexical_confounder`: events lexically very similar to the topic but with
  near-zero impact. A pure lexical retriever is expected to be misled.
* `temporal_confounder`: a high-impact event placed *before* the query window,
  i.e. real but out of scope. A method without a temporal kernel is expected to
  be misled.
* Ingest lag: `available_at - published_at` is sampled, so some events become
  visible late and some in-window observations are invisible at `analysis_time`.

Both confounders are switchable so that the claim "the gains come from temporal
and graph structure" can be attacked and re-run.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..changepoint import derive_reversal
from ..config import Config
from ..schema import Corpus, Entity, Event, Gold, Observation, Query, parse_time

OBJECT_KEYWORDS = {
    "ai_generated_art": ["generative art", "training data", "copyright", "style mimicry"],
    "platform_moderation": ["content policy", "appeals", "false positives", "transparency"],
    "open_model_release": ["open weights", "licence", "safety eval", "reproducibility"],
    "campus_chatbot": ["student privacy", "tutoring", "accuracy", "cost"],
    "city_bike_lanes": ["road safety", "commute time", "parking", "construction"],
    "remote_work_policy": ["hybrid schedule", "office lease", "productivity", "attrition"],
}

EVENT_TEMPLATES = {
    "announcement": ["announced", "released", "unveiled", "published"],
    "controversy": ["criticised", "condemned", "disputed", "challenged"],
    "policy": ["restricted", "regulated", "banned", "tightened rules on"],
    "endorsement": ["endorsed", "praised", "publicly supported", "backed"],
    "incident": ["suffered a setback over", "reported an outage affecting", "was audited over"],
}

ACTOR_TYPES = ["organisation", "creator", "journalist", "regulator"]

INFLUENCE_TAU_DAYS = 20.0
LABEL_NOISE = 0.08
WINDOW_HALF_DAYS = 21.0
EVIDENCE_INFLUENCE_THRESHOLD = 0.25
EVIDENCE_MAX_EVENTS = 3
ANALYSIS_MARGIN_DAYS = 2.0


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class SyntheticCorpusBuilder:
    """Deterministic given `cfg.seed`."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        sc = cfg.get("synthesis")
        self.n_objects = int(sc["n_objects"])
        self.n_subjects = int(sc["n_subjects"])
        self.n_actors = int(sc["n_actors_per_object"])
        self.n_events = int(sc["n_events_per_object"])
        self.n_days = int(sc["n_days"])
        self.origin = parse_time(sc["origin"])
        self.posts_per_actor_week = float(sc["posts_per_actor_per_week"])
        self.noise = float(sc["noise"])
        self.reversal_prob = float(sc["reversal_prob"])
        self.trigger_impact = float(sc["trigger_impact"])
        self.lag_mean = float(sc["ingest_lag_mean_days"])
        self.lag_max = float(sc["ingest_lag_max_days"])
        self.gold_from = str(sc.get("gold_from", "planted"))
        self.lexical_confounder = bool(sc.get("lexical_confounder", True))
        self.temporal_confounder = bool(sc.get("temporal_confounder", True))
        self.rng = np.random.default_rng(int(cfg.get("seed")))

    # ------------------------------------------------------------------
    def _lag(self, dt: datetime) -> datetime:
        hours = float(self.rng.exponential(self.lag_mean * 24.0))
        hours = min(hours, self.lag_max * 24.0)
        return dt + timedelta(hours=hours)

    def _make_entities(self):
        entities: List[Entity] = []
        subjects: List[Entity] = []
        for j in range(self.n_subjects):
            ent = Entity(f"sub_{j:02d}", f"public group {j}", "public")
            subjects.append(ent)
            entities.append(ent)

        objects: List[Entity] = []
        names = list(OBJECT_KEYWORDS)
        for i in range(self.n_objects):
            name = names[i % len(names)]
            ent = Entity(f"obj_{i:02d}", f"{name.replace('_', ' ')} #{i}", "topic")
            objects.append(ent)
            entities.append(ent)

        actors: List[List[Entity]] = []
        for i in range(self.n_objects):
            pool: List[Entity] = []
            for k in range(self.n_actors):
                atype = ACTOR_TYPES[k % len(ACTOR_TYPES)]
                ent = Entity(f"act_{i:02d}_{k:03d}", f"{atype} {k} of topic {i}", atype)
                pool.append(ent)
                entities.append(ent)
            actors.append(pool)
        return entities, subjects, objects, actors

    # ------------------------------------------------------------------
    def _choose_triggers(self) -> Dict[int, Optional[datetime]]:
        span = timedelta(days=self.n_days)
        triggers: Dict[int, Optional[datetime]] = {}
        for i in range(self.n_objects):
            if self.rng.random() < self.reversal_prob:
                centre = self.origin + span * float(self.rng.uniform(0.42, 0.62))
                triggers[i] = centre
            else:
                triggers[i] = None
        return triggers

    # ------------------------------------------------------------------
    def _make_events(
        self,
        objects: List[Entity],
        actors: List[List[Entity]],
        triggers: Dict[int, Optional[datetime]],
    ) -> Tuple[List[Event], Dict[str, float]]:
        events: List[Event] = []
        impacts: Dict[str, float] = {}
        span = timedelta(days=self.n_days)

        for i, obj_ent in enumerate(objects):
            name = obj_ent.name.split(" #")[0]
            keywords = OBJECT_KEYWORDS[list(OBJECT_KEYWORDS)[i % len(OBJECT_KEYWORDS)]]
            trigger_time = triggers[i]
            kinds_pool = list(EVENT_TEMPLATES)

            rows: List[Tuple[datetime, float, str, bool]] = []
            for _ in range(self.n_events):
                t = self.origin + timedelta(days=float(self.rng.uniform(0, self.n_days)))
                rows.append(
                    (t, float(self.rng.normal(0.0, 0.22)), str(self.rng.choice(kinds_pool)), False)
                )

            if trigger_time is not None:
                sign = -1.0 if self.rng.random() < 0.5 else 1.0
                rows.append(
                    (
                        trigger_time,
                        sign * self.trigger_impact,
                        "controversy" if sign < 0 else "endorsement",
                        True,
                    )
                )

            anchor = trigger_time if trigger_time is not None else self.origin + span * 0.5

            if self.lexical_confounder:
                rows.append(
                    (
                        anchor + timedelta(days=float(self.rng.uniform(-3, 3))),
                        float(self.rng.normal(0.0, 0.03)),
                        "announcement",
                        False,
                    )
                )
            if self.temporal_confounder:
                rows.append(
                    (
                        anchor - timedelta(days=float(self.rng.uniform(55, 75))),
                        float(self.rng.normal(0.0, 0.9)),
                        "incident",
                        False,
                    )
                )

            rows.sort(key=lambda r: r[0])
            for rank, (t, impact, kind, is_trigger) in enumerate(rows):
                verb = str(self.rng.choice(EVENT_TEMPLATES[kind]))
                actor = actors[i][int(self.rng.integers(0, len(actors[i])))]
                kw = str(self.rng.choice(keywords))
                text = f"{actor.name} {verb} {name} regarding {kw}"
                if self.lexical_confounder and abs(impact) < 0.05 and not is_trigger:
                    text = (
                        f"{name} {kw} {kw} {name} update: "
                        f"{actor.name} {verb} {name} {kw}"
                    )
                published = t + timedelta(hours=float(self.rng.uniform(0.1, 3.0)))
                available = self._lag(published)
                event_id = f"ev_{i:02d}_{rank:03d}"
                impacts[event_id] = impact
                events.append(
                    Event(
                        event_id=event_id,
                        event_time=t,
                        published_at=published,
                        available_at=available,
                        event_type=kind,
                        text=text,
                        keywords=list(keywords),
                        actor_ids=[actor.entity_id],
                        object_ids=[obj_ent.entity_id],
                    )
                )
        return events, impacts

    # ------------------------------------------------------------------
    def _make_observations(
        self,
        objects: List[Entity],
        subjects: List[Entity],
        actors: List[List[Entity]],
        events: List[Event],
        impacts: Dict[str, float],
    ) -> List[Observation]:
        observations: List[Observation] = []
        by_object: Dict[str, List[Event]] = {}
        for ev in events:
            by_object.setdefault(ev.object_ids[0], []).append(ev)

        rate = self.n_actors * self.posts_per_actor_week / 7.0
        counter = 0

        for i, obj_ent in enumerate(objects):
            subject = subjects[i % self.n_subjects]
            pool = actors[i]
            base = float(self.rng.normal(0.0, 0.25))
            local_events = by_object.get(obj_ent.entity_id, [])

            for day in range(self.n_days):
                n_posts = int(self.rng.poisson(rate))
                for _ in range(n_posts):
                    t = self.origin + timedelta(
                        days=day, hours=float(self.rng.uniform(0, 24))
                    )
                    latent = base
                    active: List[Tuple[float, Event]] = []
                    for ev in local_events:
                        dt = (t - ev.event_time).total_seconds() / 86400.0
                        if dt < 0:
                            continue
                        influence = impacts[ev.event_id] * math.exp(
                            -dt / INFLUENCE_TAU_DAYS
                        )
                        latent += influence
                        if abs(influence) > 0.08:
                            active.append((abs(influence), ev))
                    if self.rng.random() < LABEL_NOISE:
                        stance = int(self.rng.choice([-1, 0, 1]))
                    else:
                        stance = int(
                            _clip(round(latent + float(self.rng.normal(0, self.noise))), -1, 1)
                        )
                    refs: List[str] = []
                    if active and self.rng.random() < 0.6:
                        active.sort(key=lambda pair: -pair[0])
                        refs = [active[0][1].event_id]
                        if len(active) > 1 and self.rng.random() < 0.3:
                            refs.append(active[1][1].event_id)
                    author = pool[int(self.rng.integers(0, len(pool)))]
                    observations.append(
                        Observation(
                            obs_id=f"ob_{counter:06d}",
                            author_id=author.entity_id,
                            subject_id=subject.entity_id,
                            object_id=obj_ent.entity_id,
                            stance=stance,
                            published_at=t,
                            available_at=self._lag(t),
                            event_refs=refs,
                        )
                    )
                    counter += 1
        return observations

    # ------------------------------------------------------------------
    def _materialised_delta(
        self,
        observations: Sequence[Observation],
        subject_id: str,
        object_id: str,
        trigger: datetime,
    ) -> Optional[float]:
        """Realised pre/post stance gap in a +/-10 day band around the trigger."""
        window = timedelta(days=10)
        before = [
            o.stance
            for o in observations
            if o.subject_id == subject_id
            and o.object_id == object_id
            and trigger - window <= o.published_at < trigger
        ]
        after = [
            o.stance
            for o in observations
            if o.subject_id == subject_id
            and o.object_id == object_id
            and trigger <= o.published_at <= trigger + window
        ]
        if len(before) < 3 or len(after) < 3:
            return None
        return float(np.mean(after) - np.mean(before))

    def _make_queries(
        self,
        objects: List[Entity],
        subjects: List[Entity],
        events: List[Event],
        observations: List[Observation],
        impacts: Dict[str, float],
        triggers: Dict[int, Optional[datetime]],
    ) -> Tuple[List[Query], Dict[str, Gold], Dict[str, dict]]:
        cp_cfg = self.cfg.get("changepoint")
        data_cfg = self.cfg.get("data")
        lookback = timedelta(days=float(data_cfg["lookback_days"]))
        span = timedelta(days=self.n_days)

        queries: List[Query] = []
        gold: Dict[str, Gold] = {}
        planted: Dict[str, dict] = {}

        for i, obj_ent in enumerate(objects):
            subject = subjects[i % self.n_subjects]
            trigger = triggers[i]
            if trigger is None:
                centre = self.origin + span * float(self.rng.uniform(0.4, 0.6))
            else:
                # The window is *not* centred on the trigger: an analyst does
                # not know when the reversal happened. Jitter is bounded well
                # inside the half-width so the trigger always stays in scope.
                centre = trigger + timedelta(days=float(self.rng.uniform(-12, 12)))
            w_start = centre - timedelta(days=WINDOW_HALF_DAYS)
            w_end = centre + timedelta(days=WINDOW_HALF_DAYS)
            if w_start < self.origin:
                shift = self.origin - w_start
                w_start += shift
                w_end += shift
            if w_end > self.origin + span:
                shift = w_end - (self.origin + span)
                w_start -= shift
                w_end -= shift
            analysis_time = w_end + timedelta(days=ANALYSIS_MARGIN_DAYS)

            qid = f"q_{i:02d}"
            query = Query(
                query_id=qid,
                subject_id=subject.entity_id,
                object_id=obj_ent.entity_id,
                window_start=w_start,
                window_end=w_end,
                analysis_time=analysis_time,
                text=f"Did {subject.name} change stance toward {obj_ent.name}?",
            )

            cp_label, cp_time, cp = derive_reversal(
                observations,
                query,
                bin_days=int(data_cfg["bin_days"]),
                min_delta=float(cp_cfg["min_delta"]),
                min_bin_obs=float(cp_cfg["min_bin_obs"]),
                penalty=float(cp_cfg["penalty"]),
            )

            gold_delta: Optional[float] = None
            label, reversal_time = "none", None
            if self.gold_from == "planted" and triggers[i] is not None:
                gold_delta = self._materialised_delta(
                    observations, subject.entity_id, obj_ent.entity_id, triggers[i]
                )
                if gold_delta is not None and abs(gold_delta) >= float(cp_cfg["min_delta"]):
                    label = "pos_to_neg" if gold_delta < 0 else "neg_to_pos"
                    reversal_time = triggers[i]
            elif self.gold_from == "detector":
                label, reversal_time = cp_label, cp_time

            evidence: List[str] = []
            if label != "none" and reversal_time is not None:
                # Reference evidence = events whose latent influence is still
                # materially present at the moment of the reversal, restricted
                # to the candidate scope so the task stays solvable.
                lo = w_start - lookback
                scored = []
                for ev in events:
                    if ev.object_ids[0] != obj_ent.entity_id:
                        continue
                    if not (lo <= ev.event_time <= w_end):
                        continue
                    dt_days = (reversal_time - ev.event_time).total_seconds() / 86400.0
                    if dt_days < 0:
                        continue
                    influence = impacts[ev.event_id] * math.exp(-dt_days / INFLUENCE_TAU_DAYS)
                    if abs(influence) >= EVIDENCE_INFLUENCE_THRESHOLD:
                        scored.append((abs(influence), ev.event_id))
                scored.sort(key=lambda pair: (-pair[0], pair[1]))
                evidence = [eid for _, eid in scored[:EVIDENCE_MAX_EVENTS]]

            gold[qid] = Gold(
                query_id=qid,
                reversal_label=label,
                reversal_time=reversal_time,
                evidence_event_ids=evidence,
            )
            queries.append(query)
            planted_centre = triggers[i]
            planted[qid] = {
                "planted_reversal": planted_centre is not None,
                "planted_centre": planted_centre.strftime("%Y-%m-%dT%H:%M:%SZ")
                if planted_centre is not None
                else None,
                "gold_label": label,
                "gold_delta": None if gold_delta is None else round(gold_delta, 4),
                "detector_label": cp_label,
                "detected_changepoint": cp.time.strftime("%Y-%m-%dT%H:%M:%SZ") if cp else None,
                "detector_delta": None if cp is None else round(cp.delta, 4),
                "gold_from": self.gold_from,
            }
        return queries, gold, planted

    # ------------------------------------------------------------------
    def build(self) -> Tuple[Corpus, Dict[str, dict]]:
        entities, subjects, objects, actors = self._make_entities()
        triggers = self._choose_triggers()
        events, impacts = self._make_events(objects, actors, triggers)
        observations = self._make_observations(objects, subjects, actors, events, impacts)
        queries, gold, planted = self._make_queries(
            objects, subjects, events, observations, impacts, triggers
        )
        corpus = Corpus(
            entities=entities,
            events=events,
            observations=observations,
            queries=queries,
            gold=gold,
        )
        corpus.validate()
        agreements = sum(
            1
            for row in planted.values()
            if row["gold_label"] == row["detector_label"]
        )
        meta = {
            "generator": "kgor.synthetic.v1",
            "gold_from": self.gold_from,
            "detector_gold_agreement": agreements / max(len(planted), 1),
            "seed": int(self.cfg.get("seed")),
            "impacts": impacts,
            "planted": planted,
        }
        return corpus, meta


def build_corpus(cfg: Config) -> Tuple[Corpus, Dict[str, dict]]:
    return SyntheticCorpusBuilder(cfg).build()
