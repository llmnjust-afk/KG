"""Retrospective AfD timing variants for short discussions.

Keep the vote-only scan and preselected candidates fixed. Additional evidence
can only refine or remove a sustained prediction. All tail probabilities refer
to the original peak statistic, never to the accuracy of a revised timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from itertools import groupby
import re
from typing import Iterable, Sequence

from kgor.afd_blocks import exact_pair_block_p
from kgor.afd_detection import Scan, _known_author, _supports, _sustained, compare_scans
from kgor.afd_markov import exact_markov_p
from kgor.schema import Observation


METHODS = (
    "cusum_m5", "cusum_m2", "author_majority", "sustained_peak", "cusum_m2_sustained",
    "strike_aware", "comment_aware", "context", "context_pairs", "context_markov", "guarded_context",
)
_STRUCK = re.compile(r"<(del|s|strike)\b[^>]*>(.*?)</\1\s*>", re.I | re.S)


def struck_vote(text: str) -> bool:
    """Recognize uppercase VOTE within simple, non-nested strike markup."""
    return any(re.search(r"\bVOTE\b", match[2]) for match in _STRUCK.finditer(text))


@dataclass(frozen=True, kw_only=True)
class CheckedScan(Scan):
    """Keep separate diagnostics when both the original and a second test must pass."""

    parent_reason: str
    check: str
    check_p: float

    @property
    def reason(self) -> str:
        if self.parent_reason != "returned":
            return self.parent_reason
        return f"{self.check}_p_above_alpha" if self.check_p > self.alpha else "returned"


def _checked(parent, check, check_p):
    combined = replace(parent, p_value=max(parent.p_value, check_p))
    return CheckedScan(**vars(combined), parent_reason=parent.reason, check=check, check_p=check_p)


def _majority(scan, ordered):
    if scan.proposed_label == "none":
        return scan
    k = scan.peak_cut
    side = 1 if scan.proposed_label == "neg_to_pos" else -1
    if _supports(ordered[:k], -side) and _supports(ordered[k:], side):
        return scan
    return replace(scan, veto="no_opposite_author_majorities")


def _without_strikes(base, sustained, ordered, struck_ids):
    """Recheck corroboration around the *same* peak time, without ambiguous votes."""
    reliable = [o for o in ordered if o.obs_id not in struck_ids]
    if sustained.time is None or len(reliable) == len(ordered):
        return sustained, reliable
    k = sum(o.published_at < base.proposed_time for o in reliable)
    # Only the corroboration helper uses indices in the reduced list.
    checked = _sustained(replace(base, peak_cut=k), reliable)
    if checked.veto:
        return replace(sustained, veto="strike_" + checked.veto), reliable
    time = reliable[checked.proposed_cut].published_at
    original_k = sum(o.published_at < time for o in ordered)
    if original_k not in base.cuts:
        return replace(sustained, veto="invalid_revised_cut"), reliable
    return replace(sustained, proposed_cut=original_k, proposed_time=time), reliable


def _after_exchange(scan, ordered, reliable, comments, *, require_response=False):
    """Delay once if an earlier participant intervenes between two supporters.

    Treat non-voting utterances as activity only. Do not infer their stance.
    """
    if scan.time is None or not comments:
        return scan
    onset = scan.time
    side = 1 if scan.label == "neg_to_pos" else -1
    prior = {o.author_id for o in reliable if o.published_at < onset and _known_author(o)}
    prior.update(author for t, author in comments if t < onset)
    prior = {a for a in prior if a and a.strip().casefold() not in {"", "anon", "[deleted]"}}
    speakers = set()
    first_support = None
    later = (o for o in reliable if o.published_at >= onset)
    for t, group in groupby(later, key=lambda o: o.published_at):
        block = list(group)
        if any(o.stance != side for o in block):
            break
        previous = speakers.copy()
        speakers.update(o.author_id for o in block if _known_author(o))
        if speakers and first_support is None:
            first_support = t
        if len(speakers) < 2:
            continue
        intervening = [when for when, a in comments
                       if first_support < when < t and a in prior and a not in speakers]
        if not intervening:
            break
        # Temporal co-participation is observable, while a direct reply or a
        # change of mind cannot be inferred from these timestamps.
        if require_response and not any(min(intervening) < when < t and a in previous
                                        for when, a in comments):
            break
        cut = sum(o.published_at < t for o in ordered)
        left = [o for o in reliable if o.published_at < t]
        if cut in scan.cuts and _supports(left, -side) and _supports(reliable[len(left):], side):
            return replace(scan, proposed_cut=cut, proposed_time=t)
        break
    return scan


def _guarded(sustained, clean, ordered, reliable, struck_ids, comments):
    """Only undo a delay caused by a crossed-out opposing vote.

    A spurious strike elsewhere must not remove the entire prediction. To
    delay a predicted onset require participation by the first supporter too.
    """
    if sustained.time is None:
        return sustained
    side = 1 if sustained.label == "neg_to_pos" else -1
    interrupted = (clean.time is not None and clean.time < sustained.time and any(
        o.obs_id in struck_ids and o.stance == -side and clean.time < o.published_at < sustained.time
        for o in ordered))
    start, visible = (clean, reliable) if interrupted else (sustained, ordered)
    return _after_exchange(start, ordered, visible, comments, require_response=True)


def compare_time_variants(
    observations: Sequence[Observation], *,
    comments: Iterable[tuple[datetime, str]] = (),
    struck_ids: frozenset[str] = frozenset(),
) -> dict[str, Scan]:
    """Evaluate the fixed ablations, with exact tails and no reference labels.

    Comments include nomination times for participant history. Input must be a
    single visible round. Tied vote times cannot be split. A mixed block of
    simultaneous votes has no defined order for pair permutations.
    """
    ordered = sorted(observations, key=lambda o: o.published_at)
    scans = compare_scans(ordered, rng=None)
    base = scans["cusum_m2"]
    sustained = scans["cusum_m2_sustained"]
    majority = _majority(base, ordered)
    peak = replace(sustained, proposed_cut=base.proposed_cut, proposed_time=base.proposed_time)
    clean, reliable = _without_strikes(base, sustained, ordered, struck_ids)
    events = tuple(comments)
    debate = _after_exchange(sustained, ordered, ordered, events)
    context = _after_exchange(clean, ordered, reliable, events)
    guarded = _guarded(sustained, clean, ordered, reliable, struck_ids, events)
    pairs = markov = context
    if base.proposed_label != "none":
        votes = [o.stance for o in ordered]
        mixed = any(a.published_at == b.published_at and a.stance != b.stance
                    for a, b in zip(ordered, ordered[1:]))
        if mixed:
            if context.time is not None:
                pairs = replace(context, veto="ambiguous_pair_order")
        else:
            pairs = _checked(context, "pair_block", exact_pair_block_p(votes, base.cuts))
        markov = _checked(context, "markov", exact_markov_p(votes, base.cuts))
    return dict(zip(METHODS, (scans["cusum_m5"], base, majority, peak, sustained, clean, debate,
                              context, pairs, markov, guarded), strict=True))
