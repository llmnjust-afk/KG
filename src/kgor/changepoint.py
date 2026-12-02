"""Changepoint detection on binned stance series.

This module is the single source of truth for two things that must not drift
apart:

1. the **reference labels** used by evaluation (`derive_reversal`);
2. the **prediction head** used by TERGRA (`detect_changepoint`).

Both call the same penalised binary-segmentation routine, so an ablation that
replaces the detector is a real ablation rather than a label mismatch.

The criterion is a weighted SSE reduction with a BIC-style complexity penalty:

    gain = SSE(one segment) - [SSE(left) + SSE(right)]
    reject if gain <= penalty * sigma^2 * log(n_obs)

with `sigma^2` estimated from the one-segment residual. This is deliberately
simple and deterministic: it has no free parameters beyond the penalty and the
minimum effect size, so there is nothing to tune on the test split.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Sequence, Tuple

from numpy.typing import ArrayLike

import numpy as np

from .schema import Observation, Query, parse_time


@dataclass(frozen=True)
class ChangePoint:
    index: int          # split index: left = [:index], right = [index:]
    time: datetime      # start of the first bin on the right
    delta: float        # mean(right) - mean(left)
    gain: float
    threshold: float
    n_left: int
    n_right: int

    @property
    def accepted(self) -> bool:
        return self.gain > self.threshold


GLOBAL_EPOCH = datetime(2020, 1, 1, tzinfo=timezone.utc)


def bin_series(
    observations: Sequence[Observation],
    bin_days: int,
    start: datetime,
    end: datetime,
) -> Tuple[List[datetime], np.ndarray, np.ndarray]:
    """Aggregate observations into fixed-width bins on a **global** grid.

    The grid is anchored at `GLOBAL_EPOCH`, not at `start`. Anchoring it at the
    query window would make the bin boundaries a function of the window, and
    since query windows are centred near the true changepoint in the synthetic
    corpus that would hand the detector a suspiciously exact hit. With a global
    grid, the best attainable localisation error is up to one bin width, which
    is the honest resolution.

    Bins with zero observations are dropped rather than imputed, because
    imputing a mean would fabricate signal exactly where the data is silent.
    """
    if bin_days <= 0:
        raise ValueError("bin_days must be positive")
    if end <= start:
        raise ValueError("end must be after start")

    width = timedelta(days=bin_days)
    offset_days = (start - GLOBAL_EPOCH).total_seconds() / 86400.0
    first_index = math.ceil(offset_days / bin_days)
    first = GLOBAL_EPOCH + width * first_index
    n_bins = int(math.floor((end - first).total_seconds() / width.total_seconds())) + 1
    if n_bins <= 0:
        return [], np.zeros(0), np.zeros(0, dtype=int)

    sums = np.zeros(n_bins, dtype=float)
    counts = np.zeros(n_bins, dtype=int)

    for obs in observations:
        if obs.published_at < start or obs.published_at > end:
            continue
        idx = int(math.floor((obs.published_at - first).total_seconds() / width.total_seconds()))
        if idx < 0 or idx >= n_bins:
            continue
        sums[idx] += obs.stance
        counts[idx] += 1

    keep = counts > 0
    bin_starts = [first + width * int(i) for i in np.nonzero(keep)[0]]
    means = sums[keep] / counts[keep]
    return bin_starts, means, counts[keep]


def detect_changepoint(
    means: ArrayLike,
    counts: ArrayLike,
    times: Sequence[datetime],
    min_delta: float,
    min_bin_obs: float,
    penalty: float,
) -> Optional[ChangePoint]:
    """Return the single best penalised changepoint, or None."""
    values = np.asarray(means, dtype=float)
    weights = np.asarray(counts, dtype=float)
    if values.size != weights.size or values.size != len(times):
        raise ValueError("means, counts and times must have equal length")
    n_bins = values.size
    if n_bins < 4:
        return None

    total_w = weights.sum()
    if total_w <= 0:
        return None
    global_mean = float((values * weights).sum() / total_w)
    baseline_sse = float((weights * (values - global_mean) ** 2).sum())
    if baseline_sse <= 1e-12:
        return None

    sigma2 = baseline_sse / max(total_w - 1.0, 1.0)
    threshold = penalty * sigma2 * np.log(max(total_w, 2.0))

    best: Optional[ChangePoint] = None
    for idx in range(1, n_bins):
        w_left = weights[:idx].sum()
        w_right = weights[idx:].sum()
        if w_left < min_bin_obs or w_right < min_bin_obs:
            continue
        mean_left = float((values[:idx] * weights[:idx]).sum() / w_left)
        mean_right = float((values[idx:] * weights[idx:]).sum() / w_right)
        sse = float(
            (weights[:idx] * (values[:idx] - mean_left) ** 2).sum()
            + (weights[idx:] * (values[idx:] - mean_right) ** 2).sum()
        )
        gain = baseline_sse - sse
        delta = mean_right - mean_left
        if abs(delta) < min_delta:
            continue
        candidate = ChangePoint(
            index=idx,
            time=times[idx],
            delta=delta,
            gain=gain,
            threshold=threshold,
            n_left=int(w_left),
            n_right=int(w_right),
        )
        if best is None or candidate.gain > best.gain:
            best = candidate

    if best is None or not best.accepted:
        return None
    return best


def label_from_delta(delta: float, min_delta: float) -> str:
    if delta <= -min_delta:
        return "pos_to_neg"
    if delta >= min_delta:
        return "neg_to_pos"
    return "none"


def derive_reversal(
    observations: Sequence[Observation],
    query: Query,
    bin_days: int,
    min_delta: float,
    min_bin_obs: float,
    penalty: float,
) -> Tuple[str, Optional[datetime], Optional[ChangePoint]]:
    """Reference label derivation.

    Uses the *full* observation series, including posts that arrive after
    `query.analysis_time`. That is intentional: this is the label, not a
    prediction, and it is the only place in the code base that is allowed to
    look past the cutoff.
    """
    relevant = [
        o
        for o in observations
        if o.object_id == query.object_id and o.subject_id == query.subject_id
    ]
    times, means, counts = bin_series(
        relevant, bin_days, query.window_start, query.window_end
    )
    if times:
        cp = detect_changepoint(
            means, counts, times, min_delta, min_bin_obs, penalty
        )
    else:
        cp = None
    if cp is None:
        return "none", None, None
    return label_from_delta(cp.delta, min_delta), cp.time, cp


def visible_observations(
    observations: Sequence[Observation],
    query: Query,
    subject_id: Optional[str] = None,
) -> List[Observation]:
    """Observations a method may use: published inside the window and visible.

    `available_at <= analysis_time` is the hard cutoff. `subject_id=None`
    falls back to the query's own subject, i.e. the aggregate the query asks
    about; passing `"*"` keeps every author (used by audit checks only).
    """
    if subject_id is None:
        subject_id = query.subject_id
    out = []
    for obs in observations:
        if obs.object_id != query.object_id:
            continue
        if subject_id != "*" and obs.subject_id != subject_id:
            continue
        if obs.published_at < query.window_start or obs.published_at > query.window_end:
            continue
        if obs.available_at > query.analysis_time:
            continue
        out.append(obs)
    return out


def days_between(a: datetime, b: datetime) -> float:
    return (parse_time(a) - parse_time(b)).total_seconds() / 86400.0
