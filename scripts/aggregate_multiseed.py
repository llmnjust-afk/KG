"""Aggregate per-seed metrics.json files into mean / SD / 95% CI tables.

Reads results/<run>/<scene>/<method>/metrics.json where <run> is seed_<n> or
seed_<n>_test, and writes aggregate.json + aggregate.md next to them.
"""
import argparse
import json
import math
import re
from pathlib import Path

from scipy import stats as sps

METHODS = [
    "tergra", "tergra_no_change_prior", "tergra_no_graph", "tergra_no_changepoint", "tergra_no_shift",
    "tergra_no_temporal", "tergra_no_lexical", "tergra_leaky",
    "graph_community", "lsa_dense", "bm25", "changepoint_only", "recent",
]
METRICS = [
    ("macro_f1", "macro-F1"),
    ("accuracy", "Acc"),
    ("localisation_median_days", "loc-med"),
    ("localisation_mae_days", "loc-MAE"),
    ("relevance_recall@1", "R@1"),
    ("relevance_recall@5", "R@5"),
    ("relevance_recall@10", "R@10"),
    ("mrr", "MRR"),
    ("ndcg@10", "nDCG@10"),
    ("n_localised", "n_loc"),
]


def collect(root: Path, scene: str):
    """{method: {metric: [per-seed values]}} plus seed list."""
    runs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("seed_"))
    data, seeds = {}, []
    for run in runs:
        seed = int(re.search(r"seed_(\d+)", run.name).group(1))
        folder = run / scene
        if not folder.is_dir():
            continue
        seeds.append(seed)
        for method_dir in sorted(folder.iterdir()):
            f = method_dir / "metrics.json"
            if not f.is_file():
                continue
            m = json.loads(f.read_text())
            bucket = data.setdefault(method_dir.name, {})
            for key, _ in METRICS:
                v = m.get(key)
                bucket.setdefault(key, []).append(
                    float("nan") if v is None else float(v))
    return data, seeds


def summary(values):
    vals = [v for v in values if not math.isnan(v)]
    n = len(vals)
    if n == 0:
        return dict(n=0, mean=float("nan"), sd=float("nan"),
                    ci_lo=float("nan"), ci_hi=float("nan"))
    mean = sum(vals) / n
    if n < 2:
        return dict(n=n, mean=mean, sd=0.0, ci_lo=mean, ci_hi=mean)
    sd = statistics_sd(vals)
    sem = sd / math.sqrt(n)
    t = sps.t.ppf(0.975, n - 1)
    return dict(n=n, mean=mean, sd=sd, ci_lo=mean - t * sem, ci_hi=mean + t * sem)


def statistics_sd(vals):
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def fmt(s, digits=2):
    if s["n"] == 0 or math.isnan(s["mean"]):
        return "--"
    return f"{s['mean']:.{digits}f} ± {s['sd']:.{digits}f}"


def build_table(data, seeds, methods):
    rows = []
    for meth in methods:
        if meth not in data:
            continue
        cells = []
        for key, _ in METRICS:
            s = summary(data[meth].get(key, []))
            cells.append(fmt(s, 0) if key == "n_localised" else fmt(s))
        rows.append((meth, cells))
    head = "| method | " + " | ".join(label for _, label in METRICS) + " |"
    sep = "|---" * (len(METRICS) + 1) + "|"
    body = ["| `%s` | %s |" % (m, " | ".join(c)) for m, c in rows]
    return "\n".join([head, sep, *body])


def paired(data, seeds, base="tergra"):
    if base not in data:
        return []
    out = []
    for meth in data:
        if meth == base:
            continue
        deltas = []
        for a, b in zip(data[base]["mrr"], data[meth]["mrr"]):
            if not (math.isnan(a) or math.isnan(b)):
                deltas.append(a - b)
        if not deltas:
            continue
        wins = sum(1 for d in deltas if d > 1e-9)
        mean = sum(deltas) / len(deltas)
        sd = statistics_sd(deltas) if len(deltas) > 1 else 0.0
        t = sps.t.ppf(0.975, len(deltas) - 1) if len(deltas) > 1 else 0.0
        sem = sd / math.sqrt(len(deltas)) if len(deltas) > 1 else 0.0
        out.append(dict(method=meth, n=len(deltas), mean_delta_mrr=mean,
                        ci_lo=mean - t * sem, ci_hi=mean + t * sem, wins=wins))
    return sorted(out, key=lambda r: -r["mean_delta_mrr"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/multiseed", type=Path)
    args = ap.parse_args()
    root = args.root
    (root / "aggregate.md").unlink(missing_ok=True)

    payload, chunks = {}, ["# Multi-seed aggregate (200 queries per seed)\n"]
    for scene, title in (("all", "All queries (200)"), ("test", "Held-out scene (40)")):
        data, seeds = collect(root, scene)
        if not data:
            continue
        methods = [m for m in METHODS if m in data] + sorted(set(data) - set(METHODS))
        payload[scene] = dict(
            seeds=seeds,
            per_method={m: {k: summary(v) for k, v in data[m].items()} for m in methods},
            paired_vs_tergra=paired(data, seeds),
        )
        chunks.append(f"## {title}\n")
        chunks.append(f"Seeds: {', '.join(map(str, seeds))}; "
                      f"cells are mean ± SD across seeds.\n")
        chunks.append(build_table(data, seeds, methods) + "\n")
        p = paired(data, seeds)
        if p:
            chunks.append("Paired MRR difference vs `tergra` (same seed, same corpus):\n")
            chunks.append("| method | ΔMRR | 95% CI | seeds where tergra wins |")
            chunks.append("|---|---|---|---|")
            for r in p:
                chunks.append(f"| `{r['method']}` | {r['mean_delta_mrr']:+.3f} | "
                              f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | "
                              f"{r['wins']}/{r['n']} |")
            chunks.append("")

    (root / "aggregate.json").write_text(json.dumps(payload, indent=1))
    (root / "aggregate.md").write_text("\n".join(chunks))
    print("\n".join(chunks))


if __name__ == "__main__":
    main()
