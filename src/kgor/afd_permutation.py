"""Exact conditional permutation probabilities for short binary AfD vote series."""

from __future__ import annotations

from math import comb
from numbers import Integral
from typing import Sequence


def exact_scan_p(votes: Sequence[int], cuts: Sequence[int]) -> float:
    """Return P(max CUSUM >= observed) conditional on the two vote counts.

    Each cut is the number of votes on the left. The candidate set must be
    fixed across permutations, e.g. by timestamps and minimum segment sizes.
    A rule that selects cuts from the observed stances violates this assumption.
    """
    n = len(votes)
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v not in (-1, 1)
           for v in votes):
        raise ValueError("votes must be integers in {-1, 1}")
    candidates = set()
    for k in cuts:
        if isinstance(k, bool) or not isinstance(k, Integral) or not 0 < k < n:
            raise ValueError("cuts must be integer positions strictly inside the series")
        candidates.add(int(k))
    positives = sum(1 for v in votes if v == 1)
    negatives = n - positives
    if not candidates or not positives or not negatives:
        return 1.0

    # With j positive votes in a prefix of length k and P in the full series,
    # |n * prefix_sum - k * total_sum| = 2 * |n * j - k * P|.
    # The common factor of two cancels in all comparisons.
    observed = seen = 0
    for k, vote in enumerate(votes, 1):
        if vote == 1:
            seen += 1
        if k in candidates:
            observed = max(observed, abs(n * seen - k * positives))
    if observed == 0:
        return 1.0

    # Count prefixes staying strictly below the observed maximum at every
    # candidate. A path can arrive at j via a negative vote or from j-1 via
    # a positive vote. Prefixes exceeding either available count are impossible.
    below = [1] + [0] * positives
    for k in range(1, n + 1):
        current = [0] * (positives + 1)
        for j in range(max(0, k - negatives), min(k, positives) + 1):
            if k in candidates and abs(n * j - k * positives) >= observed:
                continue
            current[j] = below[j] + (below[j - 1] if j else 0)
        below = current

    total = comb(n, positives)
    # Subtract in integers so even very small tails survive rounding.
    return (total - below[positives]) / total
