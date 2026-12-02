"""Experiment runner: one code path for baselines, TERGRA and ablations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .changepoint import days_between
from .config import Config
from .data.io import load_corpus
from .data.splits import (
    assert_candidate_scope,
    assert_no_future_edges,
    assert_temporal_order,
    gold_visibility_report,
    temporal_split,
)
from .eval.metrics import (
    accuracy,
    bootstrap_ci,
    confusion,
    evidence_metrics,
    localisation_mae,
    macro_f1,
)
from .graph.builder import TemporalEventGraph, build_graph
from .methods import build_method
from .schema import Corpus, format_time

SCENES = ("all", "train", "val", "test")


@dataclass
class RunArtifacts:
    method: str
    scene: str
    metrics: Dict[str, float]
    predictions_path: Path


def load_or_build_graph(
    corpus: Corpus,
    cfg: Config,
    graph_path: Optional[Path] = None,
    rebuild: bool = False,
) -> TemporalEventGraph:
    if graph_path is not None and Path(graph_path).exists() and not rebuild:
        return TemporalEventGraph.load(graph_path)
    graph = build_graph(
        corpus,
        chain_gap_days=float(cfg.get("graph.chain_gap_days", 10.0)),
        share_actor_weight=0.5,
    )
    if graph_path is not None:
        graph.save(graph_path)
    return graph


def _prediction_to_row(pred) -> Dict:
    from .schema import format_time as fmt

    return {
        "query_id": pred.query_id,
        "method": pred.method,
        "reversal_label": pred.reversal_label,
        "reversal_time": fmt(pred.reversal_time) if pred.reversal_time else None,
        "confidence": pred.confidence,
        "attribution": [
            {"rank": rank, "event_id": item.event_id, "score": item.score, "components": item.components}
            for rank, item in enumerate(pred.attribution, start=1)
        ],
        "evidence_subgraph": pred.evidence_subgraph,
        "diagnostics": pred.diagnostics,
    }


def evaluate_predictions(
    corpus: Corpus,
    predictions: Dict[str, object],
    query_ids: Sequence[str],
    k_values: Sequence[int] = (1, 5, 10),
    tolerance_days: float = 7.0,
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, float]:
    gold_labels, pred_labels = [], []
    gold_times, pred_times = [], []
    gold_evidence: Dict[str, List[str]] = {}
    pred_evidence: Dict[str, List[str]] = {}

    for qid in query_ids:
        gold = corpus.gold[qid]
        pred = predictions[qid]
        gold_labels.append(gold.reversal_label)
        pred_labels.append(pred.reversal_label)
        gold_times.append(gold.reversal_time)
        pred_times.append(pred.reversal_time)
        gold_evidence[qid] = list(gold.evidence_event_ids)
        pred_evidence[qid] = [item.event_id for item in pred.attribution]

    out: Dict[str, float] = {}
    out.update(macro_f1(gold_labels, pred_labels))
    out["accuracy"] = accuracy(gold_labels, pred_labels)

    loc = localisation_mae(gold_times, pred_times)
    out.update(loc)

    within = [
        abs(days_between(p, g)) <= tolerance_days
        for g, p in zip(gold_times, pred_times)
        if g is not None and p is not None
    ]
    out["localisation_within_tolerance"] = float(np.mean(within)) if within else float("nan")
    out["tolerance_days"] = float(tolerance_days)

    out.update(evidence_metrics(gold_evidence, pred_evidence, k_values))

    per_query_recall5 = []
    for qid, gold in gold_evidence.items():
        if not gold:
            continue
        top = set(pred_evidence[qid][:5])
        per_query_recall5.append(len(top.intersection(gold)) / len(set(gold)))
    ci = bootstrap_ci(per_query_recall5, n_boot=n_boot, seed=seed)
    out["recall5_ci_lo"] = ci["lo"]
    out["recall5_ci_hi"] = ci["hi"]
    out["n_eval_queries"] = float(len(query_ids))
    return out


def run_method(
    method_name: str,
    corpus: Corpus,
    graph: TemporalEventGraph,
    cfg: Config,
    scene: str,
    out_dir: Path,
    split,
) -> RunArtifacts:
    method = build_method(method_name, cfg, graph)
    if getattr(method, "requires_fit", False):
        method.fit(corpus, split.train)

    if scene == "all":
        query_ids = [q.query_id for q in corpus.queries]
    else:
        query_ids = getattr(split, scene)

    predictions = {}
    for query in corpus.queries:
        if query.query_id not in query_ids:
            continue
        predictions[query.query_id] = method.predict(corpus, query)

    method_dir = out_dir / scene / method_name
    method_dir.mkdir(parents=True, exist_ok=True)
    rows = [_prediction_to_row(predictions[qid]) for qid in query_ids]
    with open(method_dir / "predictions.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = evaluate_predictions(
        corpus,
        predictions,
        query_ids,
        k_values=list(cfg.get("eval.k_values")),
        tolerance_days=float(cfg.get("eval.tolerance_days")),
        n_boot=int(cfg.get("eval.bootstrap")),
        seed=int(cfg.get("seed")),
    )
    metrics["reversal_confusion"] = confusion(  # type: ignore[assignment]
        [corpus.gold[q].reversal_label for q in query_ids],
        [predictions[q].reversal_label for q in query_ids],
    )
    with open(method_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)

    # Per-query table for error analysis.
    with open(method_dir / "per_query.csv", "w", encoding="utf-8") as handle:
        handle.write("query_id,gold_label,pred_label,gold_time,pred_time,top1_event,recall5\n")
        for qid in query_ids:
            gold = corpus.gold[qid]
            pred = predictions[qid]
            top = set(item.event_id for item in pred.attribution[:5])
            ref = set(gold.evidence_event_ids)
            rec = (len(top & ref) / len(ref)) if ref else float("nan")
            handle.write(
                f"{qid},{gold.reversal_label},{pred.reversal_label},"
                f"{format_time(gold.reversal_time) if gold.reversal_time else ''},"
                f"{format_time(pred.reversal_time) if pred.reversal_time else ''},"
                f"{pred.attribution[0].event_id if pred.attribution else ''},{rec:.4f}\n"
            )

    return RunArtifacts(method_name, scene, metrics, method_dir / "predictions.jsonl")


def write_summary(run_dir: Path, artifacts: List[RunArtifacts], extra: Dict) -> Path:
    summary = {"runs": [], "meta": extra}
    for art in artifacts:
        row = {"method": art.method, "scene": art.scene}
        row.update({k: v for k, v in art.metrics.items() if not isinstance(v, dict)})
        summary["runs"].append(row)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True, default=str)

    columns = [
        ("method", "method"),
        ("scene", "scene"),
        ("macro_f1", "macro-F1"),
        ("accuracy", "acc"),
        ("localisation_mae_days", "loc-MAE(d)"),
        ("relevance_recall@5", "R@5"),
        ("relevance_recall@10", "R@10"),
        ("mrr", "MRR"),
        ("ndcg@10", "nDCG@10"),
    ]
    header = "| " + " | ".join(label for _, label in columns) + " |"
    divider = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, divider]
    for run in summary["runs"]:
        cells = []
        for key, _ in columns:
            value = run.get(key, "")
            if isinstance(value, float):
                cells.append(f"{value:.4f}" if not np.isnan(value) else "n/a")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(md, encoding="utf-8")
    return run_dir / "summary.json"


def prepare(cfg: Config, data_dir: Path, graph_path: Optional[Path], rebuild: bool):
    corpus = load_corpus(data_dir)
    graph = load_or_build_graph(corpus, cfg, graph_path, rebuild)
    split = temporal_split(corpus.queries)
    assert_temporal_order(split, corpus)
    scope = assert_candidate_scope(graph, corpus, float(cfg.get("data.lookback_days")))
    edges = assert_no_future_edges(graph, corpus, int(cfg.get("graph.max_bfs_depth")))
    visibility = gold_visibility_report(graph, corpus)
    return corpus, graph, split, {"candidate_scope": scope, "future_edge_check": edges, "gold_visibility": visibility}


# ----------------------------------------------------------------------
# Validation-only hyper-parameter selection.
# ----------------------------------------------------------------------

DEFAULT_GRID = {
    "temporal": [0.0, 0.5, 1.0],
    "tau_days": [5.0, 15.0, 30.0],
    "graph": [0.0, 0.5, 0.8, 1.0],
    "shift": [0.0, 0.6],
    "lexical": [0.0, 0.3],
}


def tune_weights(
    corpus: Corpus,
    graph: TemporalEventGraph,
    cfg: Config,
    split,
    out_dir: Path,
    grid: Optional[Dict[str, List[float]]] = None,
) -> Dict:
    """Grid-search TERGRA weights on the **validation** queries only.

    The test scene is never touched here. Selection order is (MRR, R@5,
    -loc-MAE), which is stated up front rather than chosen after seeing test
    numbers. The grid is deliberately small: with a handful of validation
    queries, a fine grid would fit noise.
    """
    import itertools

    from .config import apply_overrides
    from .methods.tergra import TERGRA

    grid = grid or DEFAULT_GRID
    by_id = {q.query_id: q for q in corpus.queries}
    val_ids = list(split.val)
    if not val_ids:
        raise ValueError("validation split is empty; cannot tune")

    rows = []
    for tw, tau, gw, sw, lw in itertools.product(
        grid["temporal"], grid["tau_days"], grid["graph"], grid["shift"], grid["lexical"]
    ):
        if tw == 0.0 and tau != grid["tau_days"][0]:
            continue  # tau is inert when the temporal weight is zero
        overrides = [
            f"method.weights.temporal={tw}",
            f"method.temporal.tau_days={tau}",
            f"method.weights.graph={gw}",
            f"method.weights.shift={sw}",
            f"method.weights.lexical={lw}",
        ]
        method = TERGRA(Config(apply_overrides(cfg.to_dict(), overrides)), graph)
        preds = {qid: method.predict(corpus, by_id[qid]) for qid in val_ids}
        metrics = evaluate_predictions(
            corpus, preds, val_ids,
            k_values=list(cfg.get("eval.k_values")),
            tolerance_days=float(cfg.get("eval.tolerance_days")),
            n_boot=200,
            seed=int(cfg.get("seed")),
        )
        rows.append(
            {
                "weights": {"temporal": tw, "tau_days": tau, "graph": gw, "shift": sw, "lexical": lw},
                "mrr": metrics["mrr"],
                "recall@5": metrics["relevance_recall@5"],
                "macro_f1": metrics["macro_f1"],
                "loc_mae": metrics["localisation_mae_days"],
                "overrides": overrides,
            }
        )

    def _key(row: Dict) -> tuple:
        mrr = row["mrr"] if not np.isnan(row["mrr"]) else -1.0
        r5 = row["recall@5"] if not np.isnan(row["recall@5"]) else -1.0
        mae = row["loc_mae"] if not np.isnan(row["loc_mae"]) else 1e9
        return (mrr, r5, -mae)

    rows.sort(key=_key, reverse=True)
    best = rows[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "grid.json", "w", encoding="utf-8") as handle:
        json.dump({"val_queries": val_ids, "rows": rows}, handle, indent=2, sort_keys=True)
    tuned = Config(apply_overrides(cfg.to_dict(), best["overrides"]))
    tuned.save(out_dir / "best.yaml")
    return {"best": best, "n_configs": len(rows), "val_queries": val_ids}
