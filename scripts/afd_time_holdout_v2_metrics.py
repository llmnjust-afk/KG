"""Pure scoring for the two frozen AfD recovery comparisons. No data loading."""

from collections import Counter
from datetime import datetime, timedelta

from scipy.special import betaincinv

from kgor.afd_time_v3 import BASE, ROBUST, GUARD, COMBINED
from kgor.eval.metrics import accuracy, macro_f1


METHODS = (BASE, ROBUST, GUARD, COMBINED)
NONE = "no_clear_flip"
FLIPS = ("delete_to_keep", "keep_to_delete")
LABELS = (NONE, *FLIPS)
OUTCOMES = ("hit", "early", "late", "wrong_direction", "abstain")
LIMIT = 0.02


def _utc(value):
    if not isinstance(value, str):
        raise ValueError("Expected a UTC timestamp string")
    dt = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    if dt.utcoffset() != timedelta(0):
        raise ValueError("Expected an explicit UTC timestamp")
    return dt


def _checked(row):
    did, gold, status = row["discussion_id"], row["direction"], row["interval_status"]
    if not isinstance(did, str) or not did.strip() or type(row["cross_round_record"]) is not bool:
        raise ValueError("Invalid discussion ID or round flag")
    for key, lower in (("n_votes", 4), ("n_comments", 0)):
        if type(row[key]) is not int or row[key] < lower:
            raise ValueError(f"{did}: invalid {key}")
    allowed = ("located", "uncertain") if gold in FLIPS else ("not_applicable",)
    if gold not in (*LABELS, "insufficient") or status not in allowed:
        raise ValueError(f"{did}: inconsistent direction and interval")
    start, end = row["start_utc"], row["end_utc"]
    if status == "located":
        start, end = _utc(start), _utc(end)
        if start >= end:
            raise ValueError(f"{did}: non-increasing interval")
    elif (start, end) != ("", ""):
        raise ValueError(f"{did}: unexpected interval endpoints")
    predictions = row["predictions"]
    if set(predictions) != set(METHODS):
        raise ValueError(f"{did}: unexpected method set")
    normalized = {}
    for method, prediction in predictions.items():
        direction, time = prediction["direction"], prediction["time"]
        if direction not in LABELS or (direction == NONE) != (time is None):
            raise ValueError(f"{did}: inconsistent prediction for {method}")
        normalized[method] = (direction, None if time is None else _utc(time))
    base, robust, guard, combined = (normalized[m] for m in METHODS)
    if base[0] != guard[0] or (base[1] is not None and (base != robust or guard != combined)):
        raise ValueError(f"{did}: changed baseline decision or existing return")
    if base[1] is None and robust != combined:
        raise ValueError(f"{did}: inconsistent new returns")
    return {**row, "start_utc": start, "end_utc": end, "predictions": normalized}


def _outcome(row, method):
    """Exclusive destinations for all rows, including excluded extra returns."""
    if row["cross_round_record"]:
        return "cross_round_record"
    if row["direction"] == "insufficient":
        return "insufficient"
    direction, time = row["predictions"][method]
    if row["direction"] == NONE:
        return "false_alarm" if time is not None else "true_negative"
    if row["interval_status"] == "uncertain":
        return "uncertain_correct" if direction == row["direction"] else "uncertain_incorrect"
    if time is None:
        return "abstain"
    if direction != row["direction"]:
        return "wrong_direction"
    if time < row["start_utc"]:
        return "early"
    return "late" if time > row["end_utc"] else "hit"


def _risk(k, n):
    """One-sided 95% Clopper-Pearson upper limit under a binomial working model."""
    rate = k / n if n else None
    upper = None if not n else (1.0 if k == n else float(betaincinv(k + 1, n - k, .95)))
    status = ("NA" if not n else "observed_exceeds" if rate > LIMIT else
              "upper_bound_passes" if upper <= LIMIT else "uncertain")
    return {"extra_false_alarms": k, "n_no_flip": n, "rate": rate, "upper_95": upper,
            "limit": LIMIT, "status": status}


def _group(rows):
    cross = sum(r["cross_round_record"] for r in rows)
    insufficient = sum(r["direction"] == "insufficient" and not r["cross_round_record"] for r in rows)
    eligible = [r for r in rows if not r["cross_round_record"] and r["direction"] != "insufficient"]
    truth = [r["direction"] for r in eligible]
    n = sum(r["interval_status"] == "located" for r in eligible)
    negatives = truth.count(NONE)
    methods, outcomes = {}, {}
    for method in METHODS:
        predicted = [r["predictions"][method][0] for r in eligible]
        outcomes[method] = {r["discussion_id"]: _outcome(r, method) for r in rows}
        counts = Counter(outcomes[method].values())
        returned = n - counts["abstain"]
        methods[method] = {
            "all_returned": sum(r["predictions"][method][1] is not None for r in rows),
            "returned_times": returned, "coverage": returned / n if n else None,
            **{k: counts[k] for k in OUTCOMES}, "hit_rate": counts["hit"] / n if n else None,
            "macro_f1": macro_f1(truth, predicted, LABELS)["macro_f1"] if truth else None,
            "accuracy": accuracy(truth, predicted) if truth else None,
            "false_alarms": counts["false_alarm"],
            "false_alarm_rate": counts["false_alarm"] / negatives if negatives else None,
        }

    def paired(old, new):
        before = {i for i, v in outcomes[old].items() if v == "hit"}
        after = {i for i, v in outcomes[new].items() if v == "hit"}
        added = {}
        for r in rows:
            p, did = r["predictions"], r["discussion_id"]
            if p[old][1] is None and p[new][1] is not None:
                added.setdefault(outcomes[new][did], []).append(did)
        added_located = sum(len(added.get(k, ())) for k in OUTCOMES)
        added_hits = len(added.get("hit", ()))
        return {
            "baseline": old, "candidate": new, "gained": len(after - before),
            "lost": len(before - after), "delta_pp": 100 * (len(after) - len(before)) / n if n else None,
            "all_added": sum(map(len, added.values())), "added_ids_by_outcome": added,
            "added_located": added_located, "added_hits": added_hits,
            "added_hit_rate": added_hits / added_located if added_located else None,
            "added_counts": {k: len(v) for k, v in added.items()},
            "risk": _risk(len(added.get("false_alarm", ())), negatives),
        }

    return {
        "n_total": len(rows), "n_direction": len(truth), "n_no_flip": negatives,
        "n_located": n, "n_uncertain": len(truth) - negatives - n,
        "n_excluded": cross + insufficient,
        "excluded": {"cross_round_record": cross, "insufficient_only": insufficient},
        "support": {k: truth.count(k) for k in LABELS},
        "methods": methods, "primary": paired(BASE, ROBUST), "secondary": paired(GUARD, COMBINED),
    }


def summarize(rows):
    """Use inclusive intervals and count abstentions in the located denominator.

    Coverage and strict hit rates use n_located. Direction Macro-F1 averages
    classes with gold support among n_direction. Missing denominators yield
    None. Added IDs include exclusions, with cross-round taking precedence.
    """
    checked = [_checked(row) for row in rows]
    if len({r["discussion_id"] for r in checked}) != len(checked):
        raise ValueError("Duplicate discussion ID")
    return {**_group(checked), "by_votes": {
        "4_9": _group([r for r in checked if r["n_votes"] < 10]),
        "10_plus": _group([r for r in checked if r["n_votes"] >= 10]),
    }}
