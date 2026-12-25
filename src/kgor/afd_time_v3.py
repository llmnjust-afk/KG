"""Retrospective AfD timing: audit extra candidates without moving existing predictions.

The exact CUSUM p-value always belongs to the original vote scan. Additional
returns are exploratory, separately tagged decisions, not 10% significance tests.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from math import comb
from numbers import Integral
from typing import Iterable, Sequence

from kgor.afd_detection import Scan, _known_author, compare_scans
from kgor.afd_explicit_stance import explicit_stance
from kgor.afd_time_v2 import _guarded, _without_strikes
from kgor.schema import Observation, parse_time

BASE = "cusum_m2_sustained"
GUARD = "guarded_context"
RELAXED = "relaxed_sustained"
VOTES = "vote_recovery"
FULL = "comment_recovery"
ROBUST = "robust_recovery"
COMBINED = "guarded_recovery"
METHODS = (BASE, GUARD, RELAXED, VOTES, FULL, ROBUST, COMBINED)
MAX_PARENT_P = 1 / 3
MIN_AUTHORS = 6
MIN_RATIO = 3.0


@dataclass(frozen=True)
class Prediction:
    scan: Scan
    channel: str
    evidence_ratio: float | None = None
    n_authors: int | None = None
    n_comment_authors: int = 0

    @property
    def label(self) -> str:
        return self.scan.label

    @property
    def time(self) -> datetime | None:
        return self.scan.time


def comment_stances(utterances: Sequence[dict]) -> list[Observation]:
    """Read only self-declarations by nonvoters, including no nomination or verdict."""
    # A vote with an ambiguous or nonbinary label still makes its author a voter.
    voters = {r.get("speaker") for r in utterances if r["meta"]["type"] == "vote"}
    result = []
    for row in utterances:
        if row["meta"]["type"] != "non-voting comment" or row.get("speaker") in voters:
            continue
        sign = explicit_stance(row.get("text") or "")
        if sign is None:
            continue
        eid = str(row["id"])
        time = parse_time(row["timestamp"])
        obs = Observation(eid, row.get("speaker") or "anon", "community",
                          str(row["conversation_id"]), sign, time, time, [eid])
        if _known_author(obs):
            result.append(obs)
    return result


def _by_author(ordered, explicit, struck_ids):
    # Drop contradictory latest votes instead of using event IDs to break ties.
    voters = {o.author_id for o in ordered}
    by_author = defaultdict(list)
    for o in ordered:
        if _known_author(o) and o.obs_id not in struck_ids:
            by_author[o.author_id].append(o)
    votes = []
    for group in by_author.values():
        last = group[-1]
        if all(o.stance == last.stance for o in group if o.published_at == last.published_at):
            votes.append(last)
    by_author.clear()
    for o in explicit:
        if _known_author(o) and o.author_id not in voters:
            by_author[o.author_id].append(o)
    extras = [min(g, key=lambda o: o.published_at) for g in by_author.values()
              if len({o.stance for o in g}) == 1]
    return votes, extras


def _likelihood(signs, cuts, *, robust=False):
    """Mixture likelihood ratio and best match count, in exact integer arithmetic.

    The change model averages all admissible cuts and both directions. The
    default denominator equally mixes a stationary Bernoulli with a uniform rate
    prior and a symmetric Markov chain with repeat probability 0.8. The stricter
    sensitivity analysis uses the strongest null, including fair independent votes.
    """
    n = len(signs)
    d = signs.count(1)
    repeats = sum(1 for a, b in zip(signs, signs[1:]) if a == b)
    prefix = [0]
    for sign in signs:
        prefix.append(prefix[-1] + int(sign == 1))
    matches = [2 * prefix[k] + n - k - d for k in cuts]
    best = max(max(matches), n - min(matches))
    weight = sum(9**m + 9**(n - m) for m in matches)
    iid_denom = (n + 1) * comb(n, d)
    markov_denom = 2 * 5**(n - 1)
    if robust:
        denom = 2 * len(cuts) * 10**n
        return min(weight * iid_denom / denom, weight * 2**n / denom,
                   weight * markov_denom / (denom * 4**repeats)), best
    ratio = (weight * iid_denom * markov_denom /
             (len(cuts) * 10**n * (markov_denom + iid_denom * 4**repeats)))
    return ratio, best


def _screen(candidate: Scan, votes, extras, *, robust=False) -> Prediction:
    signals = sorted([*votes, *extras], key=lambda o: o.published_at)
    n = len(signals)

    def reject(reason, ratio=None):
        return Prediction(replace(candidate, veto=reason), "abstain", ratio, n, len(extras))

    if n < MIN_AUTHORS:
        return reject("too_few_distinct_authors")
    if any(a.published_at == b.published_at and a.stance != b.stance
           for a, b in zip(signals, signals[1:])):
        return reject("mixed_time_block")
    side = 1 if candidate.label == "neg_to_pos" else -1
    t = candidate.time
    if not (any(o.published_at == t and o.stance == side for o in votes)
            and any(o.published_at < t and o.stance == -side for o in votes)):
        return reject("missing_vote_anchor")
    k = sum(o.published_at < t for o in signals)
    signs = [o.stance for o in signals]
    before = signs[:k].count(-side)
    after = signs[k:].count(side)
    if min(before, after) < 2 or 4 * before < 3 * k or 4 * after < 3 * (n - k):
        return reject("weak_phase_support")
    cuts = [i for i in range(2, n - 1) if signals[i - 1].published_at < signals[i].published_at]
    ratio, best = _likelihood(signs, cuts, robust=robust)
    if before + after < best:
        return reject("better_split_elsewhere", ratio)
    if ratio < MIN_RATIO:
        return reject("insufficient_likelihood_ratio", ratio)
    channel = ROBUST if robust else (FULL if extras else VOTES)
    return Prediction(candidate, channel, ratio, n, len(extras))


def compare_recall_variants(
    observations: Sequence[Observation], *,
    comments: Iterable[tuple[datetime, str]] = (),
    struck_ids: frozenset[str] = frozenset(),
    explicit: Iterable[Observation] = (),
) -> dict[str, Prediction]:
    """Compare frozen controls and recovery rules on one visible discussion.

    comments contains activity times and authors for the v2 timing control.
    explicit contains only directly declared stances from ordinary comments.
    No label, gold interval or outcome is a detector input.
    """
    ordered = sorted(observations, key=lambda o: o.published_at)
    explicit = tuple(explicit)
    all_obs = [*ordered, *explicit]
    if len({o.object_id for o in all_obs}) > 1 or len({o.obs_id for o in all_obs}) != len(all_obs):
        raise ValueError("Foreign discussion or duplicate event ID")
    if not struck_ids <= {o.obs_id for o in ordered}:
        raise ValueError("Unknown struck vote ID")
    if any(not isinstance(o.stance, Integral) or o.stance not in (-1, 1)
           or isinstance(o.stance, bool) for o in explicit):
        raise ValueError("Expected binary comment stances")
    scans = compare_scans(ordered, rng=None)
    parent = scans[BASE]
    base = Prediction(parent, "sustained" if parent.time is not None else "abstain")
    activity = tuple(comments)
    guard = base
    if parent.time is not None and (activity or struck_ids):
        clean, reliable = _without_strikes(scans["cusum_m2"], parent, ordered, struck_ids)
        revised = _guarded(parent, clean, ordered, reliable, struck_ids, activity)
        if revised.label != parent.label or revised.time is None:
            raise ValueError("The v2 timing control changed the return decision")
        guard = Prediction(revised, "guarded_context")
    result = {BASE: base, GUARD: guard, RELAXED: base, VOTES: base, FULL: base,
              ROBUST: base, COMBINED: guard}
    if parent.time is not None:
        return result
    # A failed p test can hide an author or persistence veto in Scan.reason.
    # Reuse Scan.time so all vetoes still apply at the relaxed ceiling.
    candidate = replace(parent, alpha=MAX_PARENT_P)
    if candidate.time is None:
        rejected = Prediction(candidate, "abstain")
        result.update(dict.fromkeys((RELAXED, VOTES, FULL, ROBUST, COMBINED), rejected))
        return result
    result[RELAXED] = Prediction(candidate, "relaxed")
    votes, extras = _by_author(ordered, explicit, struck_ids)
    vote_only = _screen(candidate, votes, [])
    result[VOTES] = vote_only
    result[FULL] = _screen(candidate, votes, extras) if vote_only.time is None and extras else vote_only
    result[ROBUST] = result[COMBINED] = _screen(candidate, votes, [], robust=True)
    return result
