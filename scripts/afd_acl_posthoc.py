"""Descriptive fixed-list controls. Run with Python 3.10+ for synthetic examples.

Only ordering uses vote direction. Judgments, interval boundaries and speaker
codes enter the evaluation functions. The original study runner is unchanged.
"""
from collections import Counter
from itertools import combinations
from typing import NamedTuple

from afd_acl_display import Judgment, Signal, display, require, two


class Controls(NamedTuple):
    pair: tuple
    alternate: tuple
    two_pairs: tuple
    quota_pair: tuple
    quota_alt: tuple
    quota_feasible: bool
    choices: tuple


def quota(order, labels):
    """Keep ranks 1 and 2, then choose the earliest legal rank tuple.

    Preserve the original number of explicit votes in the first five. Use
    None for a nonvote. An infeasible quota leaves the prefix unchanged.
    """
    order = tuple(order)
    require(1 <= len(order) <= 10 and len(set(order)) == len(order), "Expected a fixed list")
    require(all(labels[i] in ("keep", "delete", None) for i in order), "Unknown vote")
    mask = [labels[i] is not None for i in order]
    require(mask == sorted(mask, reverse=True), "Expected vote priority")
    head, k = order[:2], min(5, len(order))
    for tail in combinations(order[2:], k-len(head)):
        top = head + tail
        counts = Counter(labels[i] for i in top)
        if counts[None] == k-sum(mask[:k]) and min(counts["keep"], counts["delete"]) >= 2:
            return top, True
    return order[:k], False


def controls(order, signals, labels):
    """Construct prefixes without reading any reference or judgment."""
    order = list(order)
    require(1 <= len(order) <= 10, "Expected one to ten candidates")
    require(len(signals) == len(labels), "Inconsistent label and signal lengths")
    require(display(order, signals, "original") == order, "Expected vote priority")
    require(all(signals[i].vote == (labels[i] is not None) for i in order), "Inconsistent vote flag")
    pair = display(order, signals, "pair")
    alt = display(order, signals, "alternate")
    require(pair[:2] == alt[:2], "Opening items disagree")
    resume = []
    for flag in (True, False):
        front = [i for i in alt if signals[i].vote == flag][:4]
        resume.extend(front)
        resume.extend(i for i in order if signals[i].vote == flag and i not in front)
    require(resume[:4] == alt[:4], "Opening four disagree")
    qa, feasible = quota(alt, labels)
    qp, other = quota(pair, labels)
    require(feasible == other, "Quota feasibility changed across orders")
    fifths = tuple(i for i in alt[4:] if signals[i].vote == signals[alt[4]].vote)
    return Controls(tuple(pair[:5]), tuple(alt[:5]), tuple(resume[:5]), qp, qa, feasible, fifths)


def intersection(a, b):
    """Keep only the same direct side on the same item in two aligned arrays."""
    require(len(a) == len(b), "Judgment lengths differ")
    result = []
    for x, y in zip(a, b, strict=True):
        require(x.speaker == y.speaker, "Speaker codes disagree")
        ok = x.grade == y.grade == 2 and x.phase == y.phase and x.phase in ("B", "A")
        result.append(x if ok else Judgment(0, "T", x.speaker))
    return result


def classify(c, signals, judgments, left, right):
    """Classify the choice at five. The first four positions are fixed."""
    front = c.alternate[:4]
    if two(front, signals, judgments, left, right):
        return "four_sufficient"
    valid = [two(front+(i,), signals, judgments, left, right) for i in c.choices]
    if not any(valid):
        return "no_completion"
    if all(valid):
        return "all_complete_needs_fifth"
    before = {judgments[i].speaker for i in front if judgments[i].grade == 2
              and judgments[i].phase == "B" and judgments[i].speaker and signals[i].time <= left}
    return "choice_matters_earlier" if len(before) < 2 else "choice_matters_later"


def assess(c, signals, judgments, left, right):
    """Evaluate each rule with exactly the same original time and identity gates."""
    require(len(signals) == len(judgments), "Wrong number of judgments")
    out = {k: int(two(getattr(c, k), signals, judgments, left, right))
           for k in ("pair", "alternate", "two_pairs", "quota_pair", "quota_alt")}
    out["fifth"] = classify(c, signals, judgments, left, right)
    return out


def example():
    signals = [Signal(True, i, i) for i in range(8)]
    base = [6, 5, 4, 7, 3, 1, 2, 0]
    for split in (3, 5):
        labels = ["delete" if i < split else "keep" for i in range(8)]
        # One deliberately ineligible contribution leaves a single phase short.
        j = [Judgment(2, "B" if i < split else "A", i+1) for i in range(8)]
        j[1 if split == 3 else 6] = Judgment(1, "T", 0)
        c = controls(base, signals, labels)
        result = assess(c, signals, j, split-1, split)
        print("Fifth choice:", result["fifth"])
        for k in ("pair", "alternate", "two_pairs", "quota_pair", "quota_alt"):
            print(f"{k:12s}", [i+1 for i in getattr(c, k)], "Two@5", result[k])
        require(result["alternate"] == int(split == 3), "Unexpected synthetic result")
        require(result["two_pairs"] == int(split == 5), "Unexpected comparison result")


if __name__ == "__main__":
    example()
