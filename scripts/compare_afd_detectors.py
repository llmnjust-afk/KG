"""Compare three AfD detection heads on frozen labels and chronological splits."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from kgor.changepoint import (
    GLOBAL_EPOCH,
    bin_series,
    days_between,
    detect_changepoint,
    label_from_delta,
    visible_observations,
)
from kgor.config import Config
from kgor.data.io import load_corpus
from kgor.data.splits import temporal_split
from kgor.eval.metrics import confusion, localisation_mae, macro_f1
from kgor.schema import Corpus, Gold, Observation, Query, format_time


ALPHA_GRID = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3)


@dataclass(frozen=True)
class Detection:
    label: str = "none"
    time: datetime | None = None


@dataclass(frozen=True)
class Settings:
    bin_days: int
    min_bin_obs: float
    min_delta: float
    penalty: float
    min_segment_votes: int
    permutations: int
    max_val_fpr: float
    tolerance_days: float
    seed: int


def bic(
    observations: list[Observation], query: Query, settings: Settings, keep_first_bin: bool
) -> Detection:
    start = query.window_start
    if keep_first_bin:
        # The caller already filtered observations against the original window.
        width = timedelta(days=settings.bin_days)
        start = GLOBAL_EPOCH + ((start - GLOBAL_EPOCH) // width) * width
    times, means, counts = bin_series(observations, settings.bin_days, start, query.window_end)
    point = detect_changepoint(
        means, counts, times, settings.min_delta, settings.min_bin_obs, settings.penalty
    )
    if point is None:
        return Detection()
    return Detection(label_from_delta(point.delta, settings.min_delta), point.time)


def cusum(
    observations: list[Observation], settings: Settings, rng: np.random.Generator
) -> tuple[Detection, float]:
    ordered = sorted(observations, key=lambda obs: obs.published_at)
    votes = np.array([obs.stance for obs in ordered], dtype=np.int64)
    if not np.isin(votes, (-1, 1)).all():
        raise ValueError("AfD CUSUM expects binary keep/delete observations")

    n = len(votes)
    cuts = np.array([
        k for k in range(settings.min_segment_votes, n - settings.min_segment_votes + 1)
        if ordered[k - 1].published_at < ordered[k].published_at
    ], dtype=int)
    if cuts.size == 0 or np.all(votes == votes[0]):
        return Detection(), 1.0

    # Integer-scaled chord deviation keeps ties exact in the observed and shuffled scans.
    total = votes.sum()
    prefix = votes.cumsum()[cuts - 1]
    scores = np.abs(n * prefix - cuts * total)
    best = int(scores.argmax())
    cut = int(cuts[best])
    left = prefix[best]
    delta = (total - left) / (n - cut) - left / cut
    label = label_from_delta(float(delta), settings.min_delta)
    if label == "none":
        return Detection(), 1.0

    # Hold vote counts and timestamps fixed, and shuffle independently within each row.
    repeated = np.broadcast_to(votes, (settings.permutations, n))
    shuffled = rng.permuted(repeated, axis=1)
    shuffled_prefix = shuffled.cumsum(axis=1)[:, cuts - 1]
    shuffled_max = np.abs(n * shuffled_prefix - cuts * total).max(axis=1)
    p_value = (1 + np.count_nonzero(shuffled_max >= scores[best])) / (settings.permutations + 1)
    return Detection(label, ordered[cut].published_at), float(p_value)


def at_threshold(scans: dict[str, tuple[Detection, float]], alpha: float) -> dict[str, Detection]:
    return {qid: detection if p <= alpha else Detection() for qid, (detection, p) in scans.items()}


def run_detectors(corpus: Corpus, ids: list[str], settings: Settings, rng: np.random.Generator):
    queries = {q.query_id: q for q in corpus.queries}
    original, first_bin, scans = {}, {}, {}
    for qid in ids:
        query = queries[qid]
        obs = visible_observations(corpus.observations, query)
        original[qid] = bic(obs, query, settings, keep_first_bin=False)
        first_bin[qid] = bic(obs, query, settings, keep_first_bin=True)
        scans[qid] = cusum(obs, settings, rng)
    return {"bic": original, "bic_keep_first_bin": first_bin}, scans


def measure(
    ids: list[str], gold: dict[str, Gold], predictions: dict[str, Detection], tolerance_days: float
) -> dict:
    refs = [gold[qid] for qid in ids]
    preds = [predictions[qid] for qid in ids]
    truth = [g.reversal_label for g in refs]
    labels = [p.label for p in preds]
    scores = macro_f1(truth, labels)
    positives = sum(label != "none" for label in truth)
    negatives = len(ids) - positives
    false_positives = sum(t == "none" and p != "none" for t, p in zip(truth, labels))
    hits = sum(
        p.label == g.reversal_label and abs(days_between(p.time, g.reversal_time)) <= tolerance_days
        for g, p in zip(refs, preds) if g.reversal_time is not None and p.time is not None
    )
    loc = localisation_mae([g.reversal_time for g in refs], [p.time for p in preds])
    mae = loc["localisation_mae_days"]
    return {
        **scores,
        "confusion": confusion(truth, labels),
        "n_positive": positives,
        "n_negative": negatives,
        "n_localised": int(loc["n_localised"]),
        "false_positives": false_positives,
        "negative_fpr": false_positives / negatives if negatives else None,
        "direction_and_time_hits": hits,
        "loc_mae_days": mae if math.isfinite(mae) else None,
    }


def write_summary(output: Path, report: dict) -> str:
    def number(value: float | None) -> str:
        return f"{value:.4f}" if value is not None else "n/a"

    text = [
        "# AfD detector comparison", "",
        f"CUSUM validation alpha = {report['selected_alpha']}", "",
        "| Split | Detector | Macro-F1 | Positive coverage | Negative false positives | "
        f"Correct direction within {report['settings']['tolerance_days']:g} d | Conditional MAE (d) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split_name, methods in report["scores"].items():
        for name, m in methods.items():
            text.append(
                f"| {split_name} | {name} | {number(m['macro_f1'])} | "
                f"{m['n_localised']}/{m['n_positive']} | {m['false_positives']}/{m['n_negative']} | "
                f"{m['direction_and_time_hits']}/{m['n_positive']} | {number(m['loc_mae_days'])} |"
            )
    rendered = "\n".join(text) + "\n"
    (output / "summary.md").write_text(rendered, encoding="utf-8")
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/afd"))
    parser.add_argument("--config", type=Path, default=Path("results/afd2/config.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--max-val-fpr", type=float, default=0.10)
    args = parser.parse_args()
    if args.permutations < 1 or not 0 <= args.max_val_fpr <= 1:
        parser.error("permutations must be positive and max-val-fpr must be between 0 and 1")

    cfg = Config.load(args.config)
    settings = Settings(
        int(cfg.require("data.bin_days")), float(cfg.require("changepoint.min_bin_obs")),
        float(cfg.require("changepoint.min_delta")), float(cfg.require("changepoint.penalty")),
        5, args.permutations, args.max_val_fpr, float(cfg.require("eval.tolerance_days")),
        int(cfg.require("seed")),
    )
    corpus = load_corpus(args.data)
    split = temporal_split(corpus.queries)
    scenes = {"val": split.val, "test": split.test}
    if not split.test or not any(corpus.gold[q].reversal_label == "none" for q in split.val):
        parser.error("the corpus needs a test split and validation negatives for threshold selection")

    rng = np.random.default_rng(settings.seed)
    val_methods, val_scans = run_detectors(corpus, split.val, settings, rng)
    validation = []
    for alpha in ALPHA_GRID:
        predictions = at_threshold(val_scans, alpha)
        metrics = measure(split.val, corpus.gold, predictions, settings.tolerance_days)
        validation.append({"alpha": alpha, "macro_f1": metrics["macro_f1"],
                           "negative_fpr": metrics["negative_fpr"]})
    eligible = [row for row in validation if row["negative_fpr"] <= settings.max_val_fpr]
    selected = max(eligible, key=lambda row: (row["macro_f1"], -row["alpha"]))["alpha"]
    val_methods["cusum"] = at_threshold(val_scans, selected)

    test_methods, test_scans = run_detectors(corpus, split.test, settings, rng)
    test_methods["cusum"] = at_threshold(test_scans, selected)
    methods_by_scene = {"val": val_methods, "test": test_methods}
    p_values = {qid: p for qid, (_, p) in (val_scans | test_scans).items()}
    report = {
        "data": str(args.data), "config": str(args.config), "settings": asdict(settings),
        "split": split.as_dict(), "validation_grid": validation, "selected_alpha": selected,
        "scores": {
            scene: {name: measure(ids, corpus.gold, preds, settings.tolerance_days)
                    for name, preds in methods_by_scene[scene].items()}
            for scene, ids in scenes.items()
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.out / "per_query.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "query_id", "detector", "gold_label", "gold_time",
                         "pred_label", "pred_time", "cusum_p"])
        for scene, ids in scenes.items():
            for qid in ids:
                gold = corpus.gold[qid]
                for name, preds in methods_by_scene[scene].items():
                    pred = preds[qid]
                    writer.writerow([scene, qid, name, gold.reversal_label,
                                     format_time(gold.reversal_time) if gold.reversal_time else "",
                                     pred.label, format_time(pred.time) if pred.time else "",
                                     p_values[qid] if name == "cusum" else ""])
    print(write_summary(args.out, report))


if __name__ == "__main__":
    main()
