"""Retrospective detection on one visible AfD vote series, without reference labels.

Every scan tests the maximum over its own admissible times. The sustained
variant can veto or refine an accepted m=2 peak, never add a rejection of
the null. Its p-value belongs to the parent scan, not the refined timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from itertools import groupby
from numbers import Integral
from typing import Sequence

import numpy as np

from kgor.afd_permutation import exact_scan_p
from kgor.changepoint import label_from_delta
from kgor.schema import Observation


SIDE_COUNTS = (5, 3, 2, 1)
METHODS = tuple(f"cusum_m{m}" for m in SIDE_COUNTS) + ("cusum_m2_sustained",)


@dataclass(frozen=True)
class Scan:
    """Cuts count votes to the left. Only label/time are accepted predictions."""

    cuts: tuple[int, ...]
    alpha: float
    peak_cut: int | None = None
    delta: float | None = None
    p_value: float = 1.0
    proposed_cut: int | None = None
    proposed_time: datetime | None = None
    proposed_label: str = "none"
    veto: str = ""

    @property
    def reason(self) -> str:
        if self.peak_cut is None or self.proposed_label == "none":
            return self.veto
        if self.p_value > self.alpha:
            return "permutation_p_above_alpha"
        return self.veto or "returned"

    @property
    def label(self) -> str:
        return self.proposed_label if self.reason == "returned" else "none"

    @property
    def time(self) -> datetime | None:
        return self.proposed_time if self.reason == "returned" else None


def _known_author(obs: Observation) -> bool:
    return bool(obs.author_id and obs.author_id.strip().casefold() not in {"", "anon", "[deleted]"})


def _supports(segment: Sequence[Observation], side: int) -> bool:
    """Each identifiable author counts once, using the latest vote in this phase.

    Conflicting votes from the same author at one final timestamp are ambiguous.
    """
    latest = {}
    for obs in segment:
        if not _known_author(obs):
            continue
        previous = latest.get(obs.author_id)
        vote = obs.stance
        if previous and previous[0] == obs.published_at and previous[1] != vote:
            vote = 0
        latest[obs.author_id] = (obs.published_at, vote)
    signs = [sign for _, sign in latest.values()]
    return signs.count(side) >= 2 and signs.count(side) > signs.count(-side)


def _sustained(scan: Scan, ordered: Sequence[Observation]) -> Scan:
    """Look for a corroborated change after the scan peak.

    An isolated opposing vote breaks a run but does not erase an established
    change. A subsequent run of two distinct old-side speakers resets it.
    Mixed timestamp blocks are never ordered internally to manufacture a run.
    """
    k = scan.peak_cut
    if k is None or scan.proposed_label == "none":
        return scan
    side = 1 if scan.proposed_label == "neg_to_pos" else -1
    if not _supports(ordered[:k], -side) or not _supports(ordered[k:], side):
        return replace(scan, veto="no_opposite_author_majorities")
    start, sign, onset = k, 0, None
    authors = set()
    for _, block in groupby(enumerate(ordered[k:], k), key=lambda pair: pair[1].published_at):
        items = list(block)
        signs = {obs.stance for _, obs in items}
        block_sign = next(iter(signs)) if len(signs) == 1 else 0
        if not block_sign or block_sign != sign:
            authors.clear()
            start, sign = items[0][0], block_sign
        if not sign:
            continue
        authors.update(obs.author_id for _, obs in items if _known_author(obs))
        if len(authors) >= 2:
            if sign != side:
                onset = None
            elif onset is None:
                onset = start
    if onset is None:
        return replace(scan, veto="no_sustained_new_run")
    if onset != k and (not _supports(ordered[:onset], -side) or not _supports(ordered[onset:], side)):
        return replace(scan, veto="no_opposite_author_majorities_at_onset")
    return replace(scan, proposed_cut=onset, proposed_time=ordered[onset].published_at)


def compare_scans(observations: Sequence[Observation], *, rng: np.random.Generator | None,
                  permutations: int = 999, min_delta: float = 0.35,
                  alpha: float = 0.10) -> dict[str, Scan]:
    """Compare fixed minimum side lengths with common permutations or exact tails.

    Pass rng=None for an exact conditional test on short binary sequences.
    Otherwise the generator supplies one set of shuffles for all side lengths.
    Input is a complete discussion in the caller's observation window. No
    adjudicated boundaries, direction, evidence labels or closure text enter.
    The timestamp returned is the first vote on the right, even for tied peaks.
    """
    if permutations < 1 or not 0 < min_delta <= 2 or not 0 <= alpha <= 1:
        raise ValueError("Invalid CUSUM settings")
    ordered = sorted(observations, key=lambda obs: obs.published_at)
    if any(isinstance(obs.stance, bool) or not isinstance(obs.stance, Integral)
           or obs.stance not in (-1, 1) for obs in ordered):
        raise ValueError("AfD CUSUM expects binary keep/delete observations")
    votes = np.array([obs.stance for obs in ordered], dtype=np.int64)
    n = len(votes)
    boundaries = tuple(i for i in range(1, n)
                       if ordered[i - 1].published_at < ordered[i].published_at)
    prefix = votes.cumsum()
    total = int(votes.sum())
    shuffled_stats = None
    results = {}
    for m in SIDE_COUNTS:
        key = f"cusum_m{m}"
        cuts = tuple(i for i in boundaries if m <= i <= n - m)
        if not cuts or abs(total) == n:
            results[key] = Scan(cuts, alpha, veto="all_same_vote" if cuts else "no_admissible_cut")
            continue
        # Max returns the earliest maximizing cut, matching the historical scan.
        k = max(cuts, key=lambda i: abs(n * int(prefix[i - 1]) - i * total))
        left = int(prefix[k - 1])
        delta = (total - left) / (n - k) - left / k
        label = label_from_delta(delta, min_delta)
        if label == "none":
            results[key] = Scan(cuts, alpha, k, delta, veto="delta_below_threshold")
            continue
        if rng is None:
            p = exact_scan_p(votes.tolist(), cuts)
        else:
            if shuffled_stats is None:
                matrix = rng.permuted(np.broadcast_to(votes, (permutations, n)), axis=1)
                shuffled_stats = np.abs(n * matrix.cumsum(axis=1) - total * np.arange(1, n + 1))
            null_max = shuffled_stats[:, np.asarray(cuts) - 1].max(axis=1)
            observed = abs(n * left - k * total)
            p = (1 + int(np.count_nonzero(null_max >= observed))) / (permutations + 1)
        results[key] = Scan(cuts, alpha, k, delta, p, k, ordered[k].published_at, label)
    results["cusum_m2_sustained"] = _sustained(results["cusum_m2"], ordered)
    return results
