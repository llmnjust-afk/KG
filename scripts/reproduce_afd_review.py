"""Offline verification of the four-reader follow-up in the author archive."""
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

import reproduce_afd_controls as controls
from reproduce_afd_acl_v2 import BASE, check, compare, discussion, require

VERSIONS = ("historical", "returned", "revised")
PHASES = "BATC"


def agreement(blocks):
    """Recompute kappa as one minus observed over chance absolute loss."""
    counts = []
    strata = []
    for stratum, pairs in blocks:
        if not pairs:
            continue
        strata.append(stratum)
        row = [0] * 25
        for (g, p, *_), (v, q, *_) in pairs:
            row[3*g + v] += 1
            if g == v == 2:
                row[9+4*PHASES.index(p)+PHASES.index(q)] += 1
        counts.append(row)
    counts = np.array(counts)
    rng = np.random.default_rng(13)
    weights = np.zeros((10001, len(counts)), dtype=int)
    weights[0] = 1
    for group in sorted(set(strata)):
        indices = [i for i, s in enumerate(strata) if s == group]
        sample = rng.choice(indices, size=(10000, len(indices)))
        for i in indices:
            weights[1:, i] = (sample == i).sum(axis=1)
    combined = weights @ counts
    g = combined[:, :9].reshape(-1, 3, 3)
    p = combined[:, 9:].reshape(-1, 4, 4)
    n = g.sum(axis=(1, 2))
    a = g[:, 2, 2]
    mis = g[:, 2, :2].sum(axis=1) + g[:, :2, 2].sum(axis=1)

    def loss(levels):
        obs, exp = 0, 0
        for i, j in product(range(3), repeat=2):
            cost = abs(levels[i] - levels[j])
            obs += cost * g[:, i, j]
            exp += cost * g[:, i, :].sum(axis=1) * g[:, :, j].sum(axis=1)
        return 1.0 - (obs * n) / exp

    measures = dict(linear_weighted_kappa=loss([0,1,2]), direct_kappa=loss([0,0,1]),
                    exact=g.trace(axis1=1, axis2=2)/n, direct_exact=1-mis/n,
                    direct_positive_agreement=2*a/(2*a+mis),
                    phase_exact_given_both_direct=p.trace(axis1=1, axis2=2)/a)
    stats = {}
    for name, arr in measures.items():
        require(np.isfinite(arr).all(), "This archive expects all draws to be defined")
        lo, hi = np.percentile(arr[1:], [2.5, 97.5])
        stats[name]=dict(estimate=float(arr[0]), ci_95_lower=float(lo), ci_95_upper=float(hi), valid_draws=10000)
    return dict(items=int(n[0]), discussions=len(counts), grade_counts=g[0].tolist(),
                phase_counts_given_both_direct=p[0].tolist(), estimates=stats)


def compute(cases, extras, labels):
    require(len(cases) == len(extras) == len(labels) == 57, "Unmatched discussions")
    strata = [c["stratum"] for c in cases]
    slices = {"original": [], "supplement": []}
    scores = {name: {v: [] for v in VERSIONS} for name in ("original","expanded")}
    for c, e, record in zip(cases, extras, labels):
        old = c["items"] + e["items"]
        n = len(c["items"])
        paired = list(zip(old, record["returned"], strict=True))
        slices["original"].append((c["stratum"],paired[:n]))
        slices["supplement"].append((c["stratum"],paired[n:]))
        for v in VERSIONS:
            items = old if v == "historical" else [[g,p,r[2]] for r,(g,p) in zip(old,record[v],strict=True)]
            new, extra = dict(c,items=items[:n]), dict(e,items=items[n:])
            small = discussion(new)[0]
            scores["original"][v].append({k:small[k] for k in BASE})
            scores["expanded"][v].append(controls.measure(new,extra))
    result = dict(agreement={k:agreement(v) for k,v in slices.items()},pools={})
    for pool, data in scores.items():
        means, contrasts = {}, {}
        for v, rows in data.items():
            means[v]={m:{k:mean(r[m][k] for r in rows) for k in metrics} for m,metrics in rows[0].items()}
        pairs = ("C-A","D-C") if pool=="original" else ("V-C","C-M")
        for pair in pairs:
            x,y=pair.split("-")
            delta={v:[r[x]["ndcg_at_10"]-r[y]["ndcg_at_10"] for r in rows] for v,rows in data.items()}
            for a,b in (("returned","historical"),("revised","returned")):
                delta[a+"-"+b]=[i-j for i,j in zip(delta[a],delta[b])]
            for v, values in delta.items():
                contrasts.setdefault(v,{})[pair]=compare(values,strata)
        result["pools"][pool]=dict(means=means,contrasts=contrasts)
    return result, scores


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    controls.verify(root)
    data=[json.loads((root/name).read_bytes()) for name in ("cases.json","extras.json","followup.json")]
    result,_=compute(*data)
    check(result,json.loads((root/"followup_expected.json").read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
