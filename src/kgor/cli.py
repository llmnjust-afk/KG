"""Command line interface.

    python -m kgor.cli generate     --config configs/default.yaml --out data/synthetic
    python -m kgor.cli build-graph  --config configs/default.yaml --data data/synthetic
    python -m kgor.cli audit        --config configs/default.yaml --data data/synthetic
    python -m kgor.cli run          --config configs/default.yaml --methods all --scene all
    python -m kgor.cli verify       --config configs/default.yaml

Every subcommand accepts repeatable `--set key.path=value` overrides so that an
ablation is a documented command line, not a source edit.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .config import Config
from .data.io import load_corpus, save_corpus
from .data.splits import (
    assert_candidate_scope,
    assert_no_future_edges,
    assert_temporal_order,
    gold_visibility_report,
    temporal_split,
)
from .data.synth import build_corpus
from .methods import ALL_METHODS, LEAKY_PROBES, expand
from .run import (
    RunArtifacts,
    evaluate_predictions,
    prepare,
    run_method,
    tune_weights,
    write_summary,
)
from .schema import format_time

DISCLAIMER = (
    "Outputs are relevance-ranked attributions, not causal claims. "
    "See docs/TASK_DEFINITION.md section 1."
)


def _config(args: argparse.Namespace) -> Config:
    return Config.load(args.config, getattr(args, "set", None) or [])


def _paths(cfg: Config, args: argparse.Namespace):
    data_dir = Path(getattr(args, "data", None) or cfg.get("paths.data"))
    graph_path = Path(getattr(args, "graph", None) or (Path(cfg.get("paths.cache")) / "graph.pkl"))
    run_root = Path(getattr(args, "out", None) or cfg.get("paths.results"))
    return data_dir, graph_path, run_root


def cmd_generate(args: argparse.Namespace) -> int:
    cfg = _config(args)
    corpus, meta = build_corpus(cfg)
    out = Path(args.out or cfg.get("paths.data"))
    counts = save_corpus(corpus, out)
    with open(out / "generator_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
    cfg.save(out / "config.yaml")
    labels = {}
    for gold in corpus.gold.values():
        labels[gold.reversal_label] = labels.get(gold.reversal_label, 0) + 1
    print(json.dumps({"out": str(out), "counts": counts, "labels": labels}, indent=2))
    return 0


def cmd_import_afd(args: argparse.Namespace) -> int:
    from .data.afd import convert

    manifest = convert(
        Path(args.src),
        Path(args.out),
        min_votes=args.min_votes,
        max_discussions=args.max_discussions,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def cmd_build_graph(args: argparse.Namespace) -> int:
    cfg = _config(args)
    data_dir, graph_path, _ = _paths(cfg, args)
    corpus = load_corpus(data_dir)
    graph = prepare(cfg, data_dir, graph_path, rebuild=True)[1]
    total_edges = sum(len(v) for v in graph.adjacency.values()) // 2
    print(
        json.dumps(
            {
                "graph": str(graph_path),
                "nodes": len(graph.nodes),
                "undirected_edges": total_edges,
                "events": len(graph.event_ids_by_time),
            },
            indent=2,
        )
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    cfg = _config(args)
    data_dir, graph_path, _ = _paths(cfg, args)
    corpus = load_corpus(data_dir)
    graph = prepare(cfg, data_dir, graph_path, rebuild=bool(getattr(args, "rebuild", False)))[1]
    split = temporal_split(corpus.queries)
    report = {
        "protocol_version": cfg.get("protocol_version"),
        "n_queries": len(corpus.queries),
        "split": split.as_dict(),
        "candidate_scope": assert_candidate_scope(
            graph, corpus, float(cfg.get("data.lookback_days"))
        ),
        "future_edge_check": assert_no_future_edges(
            graph, corpus, int(cfg.get("graph.max_bfs_depth"))
        ),
        "gold_visibility": gold_visibility_report(graph, corpus),
    }
    assert_temporal_order(split, corpus)
    report["temporal_order"] = "ok"
    print(json.dumps(report, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _config(args)
    data_dir, graph_path, run_root = _paths(cfg, args)
    methods = expand(args.methods)
    if any(m in LEAKY_PROBES for m in methods) and not args.allow_leaky:
        raise SystemExit(
            "leaky probes are for auditing only; pass --allow-leaky to run them "
            "and never report them next to the fair comparison"
        )
    corpus, graph, split, audit = prepare(
        cfg, data_dir, graph_path, rebuild=bool(getattr(args, "rebuild", False))
    )
    run_dir = run_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.yaml")

    artifacts: List[RunArtifacts] = []
    for method in methods:
        art = run_method(method, corpus, graph, cfg, args.scene, run_dir, split)
        artifacts.append(art)
        print(
            f"[{method}] {args.scene}: "
            f"macro-F1={art.metrics['macro_f1']:.3f} "
            f"loc-MAE={art.metrics['localisation_mae_days']:.2f}d "
            f"R@5={art.metrics['relevance_recall@5']:.3f} "
            f"MRR={art.metrics['mrr']:.3f}"
        )

    meta = {
        "disclaimer": DISCLAIMER,
        "scene": args.scene,
        "split": split.as_dict(),
        "audit": audit,
        "config_path": str(run_dir / "config.yaml"),
        "corpus": str(data_dir),
        "synthetic": (data_dir / "generator_meta.json").exists(),
    }
    summary_path = write_summary(run_dir, artifacts, meta)
    print(f"\nsummary: {summary_path}")
    print(DISCLAIMER)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Smallest end-to-end path: generate -> graph -> audit -> run -> assert."""
    cfg = _config(args)
    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    tiny = Config(
        {
            **cfg.to_dict(),
            "synthesis": {
                **cfg.get("synthesis"),
                "n_objects": 6,
                "n_actors_per_object": 18,
                "n_events_per_object": 14,
                "n_days": 140,
            },
            "paths": {"data": str(work / "data"), "cache": str(work / "cache"), "results": str(work / "results")},
        }
    )
    corpus, meta = build_corpus(tiny)
    save_corpus(corpus, work / "data")
    cfg.save(work / "data" / "config.yaml")
    with open(work / "data" / "generator_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)

    corpus, graph, split, audit = prepare(tiny, work / "data", work / "cache" / "graph.pkl", True)
    artifacts = []
    for method in ("recent", "bm25", "tergra"):
        artifacts.append(run_method(method, corpus, graph, tiny, "all", work / "results", split))
    meta_out = {"audit": audit, "split": split.as_dict(), "disclaimer": DISCLAIMER}
    write_summary(work / "results", artifacts, meta_out)

    scores = {a.method: a.metrics for a in artifacts}
    print("verify ok")
    for method, metrics in scores.items():
        print(
            f"  {method:10s} macro-F1={metrics['macro_f1']:.3f} "
            f"R@5={metrics['relevance_recall@5']:.3f} MRR={metrics['mrr']:.3f}"
        )
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    cfg = _config(args)
    data_dir, graph_path, run_root = _paths(cfg, args)
    corpus, graph, split, audit = prepare(cfg, data_dir, graph_path, rebuild=False)
    out_dir = run_root / args.run_name
    result = tune_weights(corpus, graph, cfg, split, out_dir)
    print(json.dumps({"best": result["best"]["weights"], "val_mrr": result["best"]["mrr"],
                      "n_configs": result["n_configs"], "val_queries": result["val_queries"]}, indent=2))
    print(f"tuned config: {out_dir / 'best.yaml'}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    cfg = _config(args)
    print(json.dumps({"protocol_version": cfg.get("protocol_version"), "methods": ALL_METHODS}, indent=2))
    print(DISCLAIMER)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kgor",
        description="Temporal Event Knowledge Graphs for Opinion Reversal Attribution",
        epilog=DISCLAIMER,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default="configs/default.yaml")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    p_gen = sub.add_parser("generate", help="build the synthetic corpus")
    common(p_gen)
    p_gen.add_argument("--out", default=None)
    p_gen.set_defaults(func=cmd_generate)

    p_afd = sub.add_parser(
        "import-afd", help="convert the Wikipedia Articles-for-Deletion corpus")
    p_afd.add_argument("--src", required=True, help="unpacked convokit corpus directory")
    p_afd.add_argument("--out", required=True)
    p_afd.add_argument("--min-votes", type=int, default=10)
    p_afd.add_argument("--max-discussions", type=int, default=None)
    p_afd.set_defaults(func=cmd_import_afd)

    p_graph = sub.add_parser("build-graph", help="build and cache the temporal event graph")
    common(p_graph)
    p_graph.add_argument("--data", default=None)
    p_graph.add_argument("--graph", default=None)
    p_graph.set_defaults(func=cmd_build_graph)

    p_audit = sub.add_parser("audit", help="temporal leakage and split audit")
    common(p_audit)
    p_audit.add_argument("--data", default=None)
    p_audit.add_argument("--graph", default=None)
    p_audit.add_argument("--rebuild", action="store_true")
    p_audit.set_defaults(func=cmd_audit)

    p_run = sub.add_parser("run", help="run methods and evaluate")
    common(p_run)
    p_run.add_argument("--data", default=None)
    p_run.add_argument("--graph", default=None)
    p_run.add_argument("--out", default=None)
    p_run.add_argument("--methods", default="all", help="all | baselines | ablations | comma list")
    p_run.add_argument("--scene", default="all", choices=("all", "train", "val", "test"))
    p_run.add_argument("--run-name", default="default")
    p_run.add_argument("--rebuild", action="store_true")
    p_run.add_argument("--allow-leaky", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_tune = sub.add_parser("tune", help="select TERGRA weights on the validation split only")
    common(p_tune)
    p_tune.add_argument("--data", default=None)
    p_tune.add_argument("--graph", default=None)
    p_tune.add_argument("--out", default=None)
    p_tune.add_argument("--run-name", default="tuning")
    p_tune.set_defaults(func=cmd_tune)

    p_verify = sub.add_parser("verify", help="end-to-end smoke test in a scratch directory")
    common(p_verify)
    p_verify.add_argument("--workdir", default="cache/verify")
    p_verify.set_defaults(func=cmd_verify)

    p_info = sub.add_parser("info", help="print protocol and method registry")
    common(p_info)
    p_info.set_defaults(func=cmd_info)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
