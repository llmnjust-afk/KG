"""Aggregate cost.json files into a markdown cost table.

Cost is measured during every `kgor run`: wall time per query, candidate-pool
size, the text a method reads and the text it returns. Nothing here is modelled
or priced -- it is what the code actually touched. See docs/EXPERIMENTS.md S5.6.
"""
import argparse
import json
import math
from pathlib import Path

KEYS = [
    ("ms_per_query_mean", "ms/query (mean)"),
    ("ms_per_query_p95", "ms/query (p95)"),
    ("candidates_per_query_mean", "candidates"),
    ("read_tokens_per_query_mean", "text tokens read"),
    ("returned_tokens_per_query_mean", "tokens returned"),
]


def mean_sd(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
    return m, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/multiseed", type=Path)
    ap.add_argument("--scene", default="all")
    args = ap.parse_args()

    per_method = {}
    for path in sorted(args.root.glob(f"seed_*/{args.scene}/*/cost.json")):
        method = path.parent.name
        per_method.setdefault(method, []).append(json.loads(path.read_text()))

    order = ["tergra"] + sorted(m for m in per_method if m != "tergra")
    lines = [f"| method | " + " | ".join(label for _, label in KEYS) + " | q/s |",
             "|---" * (len(KEYS) + 2) + "|"]
    payload = {}
    for method in order:
        runs = per_method[method]
        cells, row = [], {}
        for key, _ in KEYS:
            m, sd = mean_sd([r.get(key) for r in runs])
            row[key] = {"mean": m, "sd": sd}
            if m is None:
                cells.append("--")
            elif key in ("ms_per_query_mean", "ms_per_query_p95"):
                cells.append(f"{m:.0f} ± {sd:.0f}")
            elif key.startswith("candidates"):
                cells.append(f"{m:,.0f} ± {sd:,.0f}")
            else:
                cells.append(f"{m:,.0f} ± {sd:,.0f}")
        qps = 1000.0 / row["ms_per_query_mean"]["mean"] if row["ms_per_query_mean"]["mean"] else 0.0
        cells.append(f"{qps:.1f}")
        payload[method] = row
        lines.append(f"| `{method}` | " + " | ".join(cells) + " |")

    first = next(iter(per_method.values()))[0]
    head = (f"seeds={len(next(iter(per_method.values())))}  "
            f"graph_nodes={first['graph_nodes']:.0f}  "
            f"graph_edges={first['graph_edges']:.0f}  "
            f"graph_pickle_MB={first['graph_pickle_bytes']/1e6:.0f}  "
            f"peak_rss_MB={first['peak_rss_mb']:.0f}")
    md = "\n".join([head, "", *lines]) + "\n"
    (args.root / f"cost_{args.scene}.md").write_text(md)
    (args.root / f"cost_{args.scene}.json").write_text(
        json.dumps({"meta": head, "methods": payload}, indent=1))
    print(md)


if __name__ == "__main__":
    main()
