"""Historical paired evidence and exact power scenarios. Never access the new sample."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse
import json

import numpy as np
from scipy.stats import binom

import reproduce_afd_acl_v8 as v8
from check_afd_acl_v3 import ROOT, checked, csv_bytes, export
from afd_acl_display import require

OUT = ROOT / "results/afd_acl_generalization_design_v1"
ARCHIVE = ROOT / "data/afd/acl_replication_v8/afd_acl_scores_v8.zip"
ARCHIVE_SHA = "b475972bfa99a9d84a24369414bde3748a9b30b2acf23aa892935b2d0d7c5410"
OLDER = ROOT / "data/afd/acl_holdout_v1.plan.json"
OLDER_SHA = "2a5bf73a3db99628398c15d455b80cbbd2e74972c5c8e5802f9584990d0401b4"
ALPHA = .05
LONG, SHORT = 160, 40
TARGET_Q, TARGET_DELTA = .30, .15


def historical():
    """Recover paired win/loss counts from the v8 human assessments only."""
    checked(ARCHIVE, ARCHIVE_SHA)
    with TemporaryDirectory() as tmp, ZipFile(ARCHIVE) as z:
        for name in ("cases", "extras", "followup", "validation", "ordering"):
            filename = name + ".json"
            (Path(tmp)/filename).write_bytes(z.read(filename))
        data = v8.collect(Path(tmp))
    summary, rates = [], {}
    prior = json.loads(checked(OLDER, OLDER_SHA))
    # Historical layer counts are used only to project yield, never for selection.
    weights = [prior["expected_frame"][s]-prior["per_stratum"] for s in v8.STRATA]
    for reader, rows in data.items():
        study = 2 if reader.startswith("R") else 1
        counts = Counter(s for s, *_ in rows)
        long = sum(counts[i]*weights[i] for i in range(3))/(50*sum(weights[:3]))
        short = counts[3]/50
        require(rates.setdefault(study, (long, short)) == (long, short), "Reader denominators differ")
        delta = [x["V_alternate"]["two5"]-x["V_pair"]["two5"] for _, _, _, x, _ in rows]
        summary.append(dict(study=study, assessment=reader, located=len(rows),
                            **{s: counts[i] for i, s in enumerate(v8.STRATA)},
                            wins=delta.count(1), losses=delta.count(-1), ties=delta.count(0),
                            discordance=1-delta.count(0)/len(rows), delta=sum(delta)/len(rows),
                            long_rate=long, sparse_rate=short))
    require([len(data[k]) for k in ("first","second","R1","R2")] == [57,57,55,55],
            "Changed cohorts")
    return summary, rates


@lru_cache(maxsize=48)
def reject_given_discordance(n, q, delta):
    """Given m discordant pairs, sum both tails of the exact conditional test."""
    require(n >= 0 and 0 < q <= 1 and abs(delta) <= q, "Invalid matched-pair model")
    m = np.arange(n+1)
    p = (1+delta/q)/2
    cutoff = binom.ppf(ALPHA/2, m, .5).astype(int)
    cutoff -= binom.cdf(cutoff, m, .5) > ALPHA/2
    return binom.cdf(cutoff, m, p) + binom.sf(m-cutoff-1, m, p)


def draws(n, p):
    return binom.pmf(np.arange(n+1), n, p)


def power(n, q, delta):
    return float(draws(n, q) @ reject_given_discordance(n, q, delta))


def needed(q, delta, cap=450):
    # Scan all n, since critical values of an exact test are discrete.
    cond = reject_given_discordance(cap, q, delta)
    for n in range(1, cap+1):
        p = float(draws(n, q) @ cond[:n+1])
        if p >= .8:
            return n, p
    raise ValueError("Planning range is too short")


def projected(blocks, long_rate, sparse_rate, q, delta):
    """Integrate random eligibility and discordance for a fixed screening budget."""
    a, b = LONG*blocks, SHORT*blocks
    require(0 <= min(long_rate, sparse_rate) <= max(long_rate, sparse_rate) <= 1 and blocks > 0,
            "Invalid eligibility model")
    n_pmf = np.convolve(draws(a, long_rate), draws(b, sparse_rate))
    m_pmf = np.convolve(draws(a, long_rate*q), draws(b, sparse_rate*q))
    require(abs(m_pmf.sum()-1) < 1e-10 and abs(n_pmf.sum()-1) < 1e-10, "Wrong distribution")
    lo, hi = np.searchsorted(np.cumsum(n_pmf), [.025, .975])
    return dict(screened=a+b, long=a, sparse=b, expected_located=a*long_rate+b*sparse_rate,
                model_p025=int(lo), model_p975=int(hi), discordance=q, delta=delta,
                power=float(m_pmf @ reject_given_discordance(a+b, q, delta)))


def tables():
    old, rates = historical()
    requirements = []
    for q in (.20, .25, TARGET_Q, .35, .40):
        for d in (.10, TARGET_DELTA, .20):
            n, pw = needed(q, d)
            requirements.append(dict(discordance=q, delta=d, located_for_80pct=n, power=pw))
    forecasts = []
    for scenario, (long_rate, sparse_rate) in (
            ("study1", rates[1]), ("study2", rates[2]), ("low_yield", (.10, .02))):
        for b in (1, 2, 3, 4, 5, 6, 10):
            for q, d in ((TARGET_Q, TARGET_DELTA), (.25,.15), (.35,.15), (.30,.10), (.30,.20)):
                forecasts.append(dict(scenario=scenario, blocks=b, long_rate=long_rate,
                                      sparse_rate=sparse_rate, **projected(b, long_rate, sparse_rate, q, d)))
    return {"historical.csv": old, "sample_size.csv": requirements, "budget.csv": forecasts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="create missing aggregate files without replacing any")
    args = p.parse_args()
    for name, rows in tables().items():
        export(OUT/name, csv_bytes(rows), args.write)
        print(f"核对 {name} 共 {len(rows)} 行")
    print("仅使用既有结果和假设，不访问新样本。")


if __name__ == "__main__":
    main()
