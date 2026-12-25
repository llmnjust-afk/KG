"""Display orders and evidence availability for a fixed retrieval list.

Python 3.10+, standard library only. Run this file for synthetic examples.
All indices, IDs, times, votes and judgments in the examples are invented.
"""
from itertools import combinations, permutations
from typing import NamedTuple


class Signal(NamedTuple):
    """Public inputs to ordering. tie_id breaks ties within the discussion."""
    vote: bool
    time: int
    tie_id: int


class Judgment(NamedTuple):
    """Inputs to scoring. Speaker zero denotes an unidentified speaker."""
    grade: int
    phase: str
    speaker: int


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def display(indices, signals, rule):
    """Apply binary vote priority and one within-group ordering rule."""
    require(rule in ("original", "pair", "alternate"), "Invalid order")
    indices = list(indices)
    require(len(set(indices)) == len(indices), "Duplicate item")
    require(all(0 <= i < len(signals) for i in indices), "Invalid item")
    require(len({signals[i].tie_id for i in indices}) == len(indices), "Nonunique tie IDs")
    result = []
    for vote in (True, False):
        group = [i for i in indices if signals[i].vote == vote]
        if rule == "original" or len(group) <= 1:
            result.extend(group)
            continue
        by_time = sorted(group, key=lambda i: (signals[i].time, signals[i].tie_id))
        if rule == "pair":
            ends = (by_time[0], by_time[-1])
            result.extend(ends)
            result.extend(i for i in group if i not in ends)
        else:
            for j in range(len(group)):
                result.append(by_time[j//2] if j % 2 == 0 else by_time[-1-j//2])
    return result


def first_both(indices, judgments):
    """Return the first complete rank, or None when a side is absent."""
    seen = set()
    for rank, i in enumerate(indices, 1):
        item = judgments[i]
        if item.grade == 2:
            seen.add(item.phase)
        if {"B", "A"} <= seen:
            return rank
    return None


def two(indices, signals, judgments, left, right):
    """Apply the closed time boundaries separately to each side."""
    require(left < right, "Invalid interval")
    earlier, later = set(), set()
    for i in indices:
        y = judgments[i]
        if y.grade != 2 or y.speaker == 0:
            continue
        if y.phase == "B" and signals[i].time <= left:
            earlier.add(y.speaker)
        if y.phase == "A" and signals[i].time >= right:
            later.add(y.speaker)
    return len(earlier) >= 2 and len(later) >= 2


def feasible_sets(order, signals, judgments, left, right, budget=5):
    """Exhaust all subsets consistent with the number of votes at this depth."""
    require(0 < budget and len(order) <= 10, "Use a positive budget on at most ten items")
    size = min(budget, len(order))
    quota = min(size, sum(signals[i].vote for i in order))
    for subset in combinations(order, size):
        if sum(signals[i].vote for i in subset) == quota and two(subset, signals, judgments, left, right):
            yield subset


def evaluate(order, signals, judgments, left, right):
    """Absent cases exhaust the list. Their failure indicator remains separate."""
    require(0 < len(order) <= 10, "Expected a list of one to ten items")
    require(order == display(order, signals, "original"), "Order violates vote priority")
    first = first_both(order, judgments)
    covered = {f"b{k}": int(first is not None and first <= k) for k in range(2, 11)}
    five = int(two(order[:5], signals, judgments, left, right))
    ten = int(two(order, signals, judgments, left, right))
    feasible = int(any(feasible_sets(order, signals, judgments, left, right)))
    require(five <= feasible <= ten, "Inconsistent coverage")
    return dict(first=first, count=first or len(order), **covered, two5=five, two10=ten,
                feasible5=feasible, absent=1-ten, quota=ten-feasible, order=feasible-five)


def savings(old, new, judgments):
    """Check the rank-sum identity for a permutation of one list."""
    require(sorted(old) == sorted(new), "Different candidates")
    a, b = first_both(old, judgments), first_both(new, judgments)
    h = len(old)
    saved = (a or h) - (b or h)
    area = sum(int(b is not None and b <= k) - int(a is not None and a <= k) for k in range(1, h))
    require(saved == area, "Rank and coverage differences disagree")
    return saved


def demo():
    signals = [Signal(True, i, i) for i in range(8)]
    labels = [Judgment(2, phase, i+1) for i, phase in enumerate("BBBTAAAA")]
    original = [4, 5, 6, 7, 3, 1, 2, 0]
    print("Synthetic example. All eight items have the highest relevance grade.")
    print("order       first  Both@5  Two@5  positions saved")
    for rule, expected in [("original", (6, 0, 0, 0)), ("pair", (2, 1, 0, 4)), ("alternate", (2, 1, 1, 4))]:
        ids = display(original, signals, rule)
        row = evaluate(ids, signals, labels, 2, 4)
        actual = row["first"], row["b5"], row["two5"], savings(original, ids, labels)
        require(expected == actual, "Unexpected example result")
        print(f"{rule:10} {actual[0]:6d} {actual[1]:7d} {actual[2]:6d} {actual[3]:16d}")

    # A fixed list may lack speakers, be blocked by the quota, or have a poor order.
    for cause, vote, speaker in [("absent", True, 0), ("quota", False, 6), ("order", True, 6)]:
        x = [Signal(i < 5 or vote, i, i) for i in range(6)]
        y = [Judgment(2, phase, i+1 if i < 5 else speaker) for i, phase in enumerate("BBTTAA")]
        ids = list(range(6))
        row = evaluate(ids, x, y, 1, 4)
        require(row[cause] == 1 and row["two5"] == 0, "Wrong failure category")
        allowed = {tuple(sorted(p[:5])) for p in permutations(ids)
                   if all(x[p[i]].vote >= x[p[i+1]].vote for i in range(5)) and two(p[:5], x, y, 1, 4)}
        require(set(feasible_sets(ids, x, y, 1, 4)) == allowed, "Subset and permutation discrepancy")
        print(f"{cause:10} {len(allowed)} feasible five-item sets")
    # Short list, anonymous participants, tied times and a transition without a stance.
    x = [Signal(True, 1, 2), Signal(True, 1, 1), Signal(False, 0, 3)]
    y = [Judgment(2, "B", 1), Judgment(2, "T", 0), Judgment(1, "A", 3)]
    ids = display([0, 1, 2], x, "alternate")
    require(ids == [1, 0, 2] and first_both(ids, y) is None, "Tie or credit error")
    require(savings([0, 1, 2], ids, y) == 0, "An absent phase cannot be recovered by reordering")
    print("All synthetic checks passed.")


if __name__ == "__main__":
    demo()
