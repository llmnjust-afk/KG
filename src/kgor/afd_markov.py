"""Exact CUSUM tail under a symmetric two-state Markov vote model."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from numbers import Integral, Real
from typing import Sequence


def exact_markov_p(votes: Sequence[int], cuts: Sequence[int], *, repeat: float = 0.8) -> float:
    """Return the inclusive scan tail over all binary series of this length.

    The first sign is uniform. Each later vote repeats the preceding sign
    with probability `repeat`. Cuts count votes on the left and must be fixed
    independently of the vote signs. The final vote counts are unrestricted.
    """
    if isinstance(repeat, bool) or not isinstance(repeat, Real) or not 0 <= repeat <= 1:
        raise ValueError("repeat must be a probability in [0, 1]")
    n = len(votes)
    prefix = [0]
    for vote in votes:
        if isinstance(vote, bool) or not isinstance(vote, Integral) or vote not in (-1, 1):
            raise ValueError("votes must be integers in {-1, 1}")
        prefix.append(prefix[-1] + int(vote == 1))
    candidates = set()
    for k in cuts:
        if isinstance(k, bool) or not isinstance(k, Integral) or not 0 < k < n:
            raise ValueError("cuts must be integer positions strictly inside the series")
        candidates.add(int(k))

    # Using positive counts instead of signed sums halves every statistic.
    # All comparisons, including ties, stay exact.
    peak = max((abs(n * prefix[k] - k * prefix[n]) for k in candidates), default=0)
    if peak == 0:
        return 1.0
    return _tail(n, frozenset(candidates), peak, Fraction(str(repeat)))


@lru_cache(maxsize=4096)
def _tail(n: int, cuts: frozenset[int], peak: int, repeat: Fraction) -> float:
    # Sign reversal preserves every absolute score, so we can start at -1
    # and omit the initial factor 1/2. Use integer transition weights.
    same, scale = repeat.numerator, repeat.denominator
    flip = scale - same
    total = scale ** (n - 1)
    below = 0
    for positives in range(n):
        if 1 in cuts and positives >= peak:
            continue
        # Prefix positive count -> weights ending in (-1, +1). Only keep
        # prefixes that can reach this final count and stay below the peak.
        paths = {0: (1, 0)}
        for k in range(2, n + 1):
            current = {}
            for j in range(max(0, positives - (n - k)), min(k - 1, positives) + 1):
                if k in cuts and abs(n * j - k * positives) >= peak:
                    continue
                neg, pos = paths.get(j, (0, 0))
                prev_neg, prev_pos = paths.get(j - 1, (0, 0))
                current[j] = (neg * same + pos * flip, prev_neg * flip + prev_pos * same)
            paths = current
            if not paths:
                break
        below += sum(paths.get(positives, (0, 0)))
    return (total - below) / total
