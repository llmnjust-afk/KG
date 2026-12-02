"""Why do some TERGRA components do nothing?

For a sample of queries, records for every scoring component: its spread across
candidates, its share of the weighted score's spread, its Spearman correlation
with the final score, and how sparse it is. Also reports how much the ranking
changes when the component is dropped. This is the evidence behind the decision
recorded in docs/DESIGN.md S4.7.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from kgor.config import Config
from kgor.methods.tergra import TERGRA
from kgor.run import prepare

COMPONENTS = ("temporal", "graph", "shift", "lexical")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/scale.yaml")
    ap.add_argument("--data", default="data/multiseed/seed_13")
    ap.add_argument("--graph", default="cache/multiseed/seed_13/graph.pkl")
    ap.add_argument("--limit", type=int, default=80)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    corpus, graph, *_ = prepare(cfg, Path(args.data), Path(args.graph), False)
    method = TERGRA(cfg, graph)

    per_query = []
    for query in corpus.queries[: args.limit]:
        obs = method.observations(corpus, query)
        cp = method.detect(obs, query)
        ref = method._reference_time(cp, query)
        cands = method.candidates(query)
        if len(cands) < 3:
            continue
        vec = {
            "temporal": method._temporal(cands, ref),
            "graph": method._graph(cands, corpus, query, ref),
            "shift": method._shift(cands, obs, query),
            "lexical": method._lexical(cands, query),
        }
        w = {k: float(v) for k, v in cfg.get("method.weights", {}).items()}
        total = sum(w.get(k, 0.0) * v for k, v in vec.items())
        spread = float(total.std()) or 1.0
        row = {"query_id": query.query_id, "n_candidates": len(cands)}
        for name in COMPONENTS:
            v = vec[name]
            contrib = w.get(name, 0.0) * v
            rho = spearmanr(v, total).statistic if v.std() > 0 else 0.0
            dropped = total - contrib
            keep = np.argsort(-total)
            alt = np.argsort(-dropped)
            moved = int(np.sum(keep != alt))
            row[name] = {
                "std": float(v.std()),
                "zero_frac": float((v == 0).mean()),
                "share_of_spread": float(contrib.std() / spread),
                "rho_with_total": float(rho),
                "rank_moves_if_dropped": moved,
                "top1_would_change": bool(keep[0] != alt[0]),
            }
        per_query.append(row)

    agg = {}
    for name in COMPONENTS:
        vals = [q[name] for q in per_query]
        agg[name] = {
            "mean_std": float(np.mean([v["std"] for v in vals])),
            "mean_zero_frac": float(np.mean([v["zero_frac"] for v in vals])),
            "mean_share_of_spread": float(np.mean([v["share_of_spread"] for v in vals])),
            "mean_rho_with_total": float(np.mean([v["rho_with_total"] for v in vals])),
            "queries_where_drop_changes_top1": int(sum(v["top1_would_change"] for v in vals)),
            "mean_rank_moves_if_dropped": float(np.mean([v["rank_moves_if_dropped"] for v in vals])),
        }
    out = {"n_queries": len(per_query), "weights": cfg.get("method.weights"), "components": agg}
    print(json.dumps(out, indent=2))
    Path("results").mkdir(exist_ok=True)
    Path("results/component_diagnosis.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
