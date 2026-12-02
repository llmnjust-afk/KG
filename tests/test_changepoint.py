from datetime import timedelta

import numpy as np
import pytest

from kgor.changepoint import GLOBAL_EPOCH, bin_series, detect_changepoint, label_from_delta
from kgor.schema import Observation, parse_time


def make_obs(step_time, origin="2026-01-01T00:00:00Z", days=60, per_day=4, flip=True):
    origin_dt = parse_time(origin)
    obs = []
    for day in range(days):
        for k in range(per_day):
            t = origin_dt + timedelta(days=day, hours=k * 4)
            stance = -1
            if flip and t >= step_time:
                stance = 1
            obs.append(
                Observation(
                    obs_id=f"o{day}_{k}",
                    author_id="a",
                    subject_id="s",
                    object_id="t",
                    stance=stance,
                    published_at=t,
                    available_at=t,
                    event_refs=[],
                )
            )
    return obs


def test_bins_are_anchored_to_global_grid():
    start = parse_time("2026-01-01T05:00:00Z")
    end = start + timedelta(days=10)
    times, means, counts = bin_series(make_obs(start, days=10), 3, start, end)
    assert times
    for t in times:
        assert (t - GLOBAL_EPOCH).total_seconds() % (3 * 86400) == 0


def test_detects_planted_step():
    origin = parse_time("2026-01-01T00:00:00Z")
    step = origin + timedelta(days=30)
    obs = make_obs(step)
    times, means, counts = bin_series(obs, 3, origin, origin + timedelta(days=60))
    cp = detect_changepoint(means, counts, times, 0.5, 4, 2.0)
    assert cp is not None
    assert cp.delta == pytest.approx(2.0, abs=0.1)
    assert abs((cp.time - step).total_seconds()) <= 3 * 86400
    assert label_from_delta(cp.delta, 0.5) == "neg_to_pos"


def test_flat_series_is_not_a_changepoint():
    origin = parse_time("2026-01-01T00:00:00Z")
    obs = make_obs(origin, flip=False)
    times, means, counts = bin_series(obs, 3, origin, origin + timedelta(days=60))
    assert detect_changepoint(means, counts, times, 0.5, 4, 2.0) is None


def test_small_effect_is_rejected_by_min_delta():
    origin = parse_time("2026-01-01T00:00:00Z")
    times = [origin + timedelta(days=3 * i) for i in range(10)]
    means = np.array([0.0] * 5 + [0.2] * 5)
    counts = np.full(10, 10.0)
    assert detect_changepoint(means, counts, times, 0.5, 4, 0.5) is None


def test_penalty_controls_sensitivity():
    origin = parse_time("2026-01-01T00:00:00Z")
    times = [origin + timedelta(days=3 * i) for i in range(12)]
    rng = np.random.default_rng(0)
    means = np.array([0.0] * 6 + [0.5] * 6) + rng.normal(0, 0.05, 12)
    counts = np.full(12, 8.0)
    assert detect_changepoint(means, counts, times, 0.4, 4, 0.0) is not None
    assert detect_changepoint(means, counts, times, 0.4, 4, 1e6) is None
