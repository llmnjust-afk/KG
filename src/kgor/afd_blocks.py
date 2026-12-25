"""Exact CUSUM tails under exchangeability of ordered, adjacent vote pairs."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from math import factorial, prod
from numbers import Integral
from typing import Sequence


_PAIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


@lru_cache(maxsize=8192)
def _tail(counts: tuple[int, ...], first: int, last: int,
          cuts: frozenset[int], observed: int) -> float:
    """Count distinct pair orders staying strictly below the observed peak.

    A zero endpoint denotes no fixed vote. Counts, endpoints, cuts and the
    peak suffice for the distribution, so different input orders can reuse it.
    """
    pairs = sum(counts)
    offset = int(first != 0)
    n = 2 * pairs + offset + int(last != 0)
    total = first + last + 2 * (counts[3] - counts[0])
    if first and 1 in cuts and abs(n * first - total) >= observed:
        return 1.0

    # Each state records how many pairs of each type have been used.
    # All paths reaching it have the same signed prefix sum. Test both
    # positions of the next pair, including a possible cut inside the pair.
    paths = {(0, 0, 0, 0): 1}
    for step in range(pairs):
        k = offset + 2 * step
        inside, after = k + 1 in cuts, k + 2 in cuts
        next_paths = {}
        for used, ways in paths.items():
            prefix = first + 2 * (used[3] - used[0])
            for i, (a, b) in enumerate(_PAIRS):
                if used[i] == counts[i]:
                    continue
                if inside and abs(n * (prefix + a) - (k + 1) * total) >= observed:
                    continue
                if after and abs(n * (prefix + a + b) - (k + 2) * total) >= observed:
                    continue
                key = used[:i] + (used[i] + 1,) + used[i + 1:]
                next_paths[key] = next_paths.get(key, 0) + ways
        paths = next_paths
        if not paths:
            return 1.0

    # Each distinct order has the same multiplicity among labelled permutations.
    orders = factorial(pairs) // prod(factorial(count) for count in counts)
    return (orders - paths[counts]) / orders


def exact_pair_block_p(votes: Sequence[int], cuts: Sequence[int]) -> float:
    """Return the inclusive maximum-CUSUM tail for adjacent pair permutations.

    Cuts count votes on the left and must be fixed independently of stances.
    The null assumes exchangeable pairs conditional on their multiset and
    any fixed endpoint. It preserves within-pair order but does not model
    arbitrary serial dependence or repeated speakers. For odd lengths, take
    the larger tail from fixing the first or last vote. This is conservative
    if at least one alignment satisfies the null.

    For pair counts c_i the DP visits at most prod(c_i + 1) states, each
    with at most four transitions. Only two consecutive layers are retained.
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
    values = tuple(map(int, votes))
    total = sum(values)
    if not candidates or abs(total) == n:
        return 1.0

    observed = prefix = 0
    for k, vote in enumerate(values, 1):
        prefix += vote
        if k in candidates:
            observed = max(observed, abs(n * prefix - k * total))
    if observed == 0:
        return 1.0

    def aligned(middle, first=0, last=0):
        blocks = Counter(zip(middle[::2], middle[1::2]))
        counts = tuple(blocks[pair] for pair in _PAIRS)
        return _tail(counts, first, last, frozenset(candidates), observed)

    if n % 2:
        return max(aligned(values[1:], first=values[0]), aligned(values[:-1], last=values[-1]))
    return aligned(values)
