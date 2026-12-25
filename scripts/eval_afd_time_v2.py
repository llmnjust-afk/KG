"""Evaluate exact AfD timing ablations on the historical development pilot only."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import timedelta
import hashlib
from io import StringIO
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

import eval_afd_time_dev as dev
import stress_afd_time_detector as sim
from kgor.afd_time_v2 import METHODS, compare_time_variants, struck_vote


ROOT = dev.ROOT
ARCHIVE = ROOT / "cache/afd_time_dev.f6l2er/pilot/per_discussion.csv"
SUSTAINED = "cusum_m2_sustained"
CONTROLS = ("cusum_m5", "cusum_m2", SUSTAINED)
CUE_METHODS = (SUSTAINED, "strike_aware", "comment_aware", "context", "guarded_context")
SOURCES = [*dev.SOURCES, Path(__file__).resolve(), Path(sim.__file__).resolve(),
           ROOT / "docs/AFD-TIME-V2-PROTOCOL.md",
           *(ROOT / f"src/kgor/{name}.py" for name in ("afd_time_v2", "afd_blocks", "afd_markov"))]


def read_context(utterances, events, observations):
    """Read visible text markup and participation history, never closure or annotation columns."""
    vote_ids = {obs.obs_id for obs in observations}
    comments, struck = [], set()
    for row in utterances:
        eid = row["id"]
        if eid in vote_ids:
            if struck_vote(row.get("text") or ""):
                struck.add(eid)
        elif (row.get("meta") or {}).get("type") in {"nomination", "non-voting comment"}:
            comments.append((events[eid], row.get("speaker") or "anon"))
    return tuple(comments), frozenset(struck)


def outcome(row):
    if row["gold_start"] is None:
        return "no_reference_interval"
    if row["pred_time"] is None:
        return "abstain"
    if row["pred_direction"] != row["gold_direction"]:
        return "wrong_direction"
    if row["pred_time"] < row["gold_start"]:
        return "early"
    if row["pred_time"] > row["gold_end"]:
        return "late"
    return "hit"


def check_replay(row, previous):
    for field in ("n_votes", "gold_start", "gold_end", "gold_direction", "peak_cut", "interval_cuts",
                  "cusum_p", "reason", "pred_direction", "pred_time", "strict_hit", "false_alarm"):
        old = "exact_" + field if "exact_" + field in previous else field
        if dev.as_text(row[field]) != previous[old]:
            raise ValueError(f"Prior exact result changed for {row['discussion_id']}/{row['method']}/{old}")


def evaluate():
    content = ARCHIVE.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    if sha != "4a918408a7fb19d09581e097b48e1ccd63682f4515e4047e86972fe684a39401":
        raise ValueError("First round pilot archive changed")
    reference = {(r["discussion_id"], r["method"]): r for r in csv.DictReader(StringIO(content.decode()))
                 if r["method"] in CONTROLS}
    hashes, ref, _, strata, eligible, labels, votes = dev.load_inputs()
    hashes[str(ARCHIVE.relative_to(ROOT))] = sha
    raw = dev.pilot.read_utterances(ROOT / ref["raw_utterances"], eligible)
    rows = {m: [] for m in METHODS}
    for did, events in eligible.items():
        ordered = sorted(votes[did], key=lambda obs: obs.published_at)
        comments, struck = read_context(raw[did], events, ordered)
        scans = compare_time_variants(ordered, comments=comments, struck_ids=struck)
        for method, scan in scans.items():
            row = dev.case_row(did, strata[did], method, ordered, scan, labels[did], events)
            if method in CONTROLS:
                check_replay(row, reference.pop((did, method)))
            if method in ("context_pairs", "context_markov") and scan.time is not None:
                if (scan.time, scan.label) != (scans["context"].time, scans["context"].label):
                    raise ValueError("Dependence checks must only veto the context prediction")
            row.update(outcome=outcome(row), check_p=getattr(scan, "check_p", None), n_activity_events=len(comments), n_struck=len(struck),
                       parent_p=scans["cusum_m5" if method == "cusum_m5" else "cusum_m2"].p_value,
                       revised_from_sustained=scan.time != scans[SUSTAINED].time)
            rows[method].append(row)
    if reference:
        raise ValueError("Missing historical cases")
    scores = {}
    for method, group in rows.items():
        categories = Counter(r["outcome"] for r in group if r["gold_start"] is not None)
        result = dev.summarize(group)
        if (sum(categories.values()), categories["hit"], result["negatives"], result["n"]) != (
                15, result["direction_and_interval_hits"], 32, 48):
            raise ValueError("Unexpected evaluation denominator or hits")
        scores[method] = {
            **result, "outcomes": dict(categories),
            "vs_sustained": dev.compare_to_baseline(group, rows[SUSTAINED]),
            "vs_context": dev.compare_to_baseline(group, rows["context"]),
        }
    report = {
        "artifact_type": "afd_time_development_v2", "python": platform.python_version(), "numpy": np.__version__,
        "settings": {"test": "exact", "alpha": 0.10, "min_delta": 0.35, "markov_repeat": 0.8},
        "excluded": ref["excluded"], "formal_id_overlap": 0, "input_sha256": hashes,
        "replayed_predictions": len(CONTROLS) * len(eligible), "scores": scores,
    }
    return report, [r for group in rows.values() for r in group]


def nuisance_controls(*, busy=False):
    """Hold 600 change cases fixed and add uninformative cues independently of votes and cut."""
    trace = []
    for index, (scenario, cut) in enumerate(sim.SCENARIOS.items()):
        if cut is None:
            continue
        for repeat in range(sim.REPEATS):
            obs, label = sim.generate(scenario, repeat, np.random.default_rng([sim.SEED, index, repeat, 0]))
            rng = np.random.default_rng([sim.SEED, index, repeat, 3 if busy else 2])
            # Under the sparse control only one comment is possible per gap.
            # In busy discussions several speakers can return by chance.
            comments = []
            for i, o in enumerate(obs[:-1]):
                count = int(rng.poisson(2)) if busy else int(rng.random() < 0.20)
                for j in range(count):
                    time = o.published_at + timedelta(hours=(j + 1) / (count + 1))
                    comments.append((time, obs[int(rng.integers(i + 1))].author_id))
            struck = frozenset(o.obs_id for o in obs if rng.random() < 0.10)
            results = compare_time_variants(obs, comments=comments, struck_ids=struck)
            for method in CUE_METHODS:
                p = results[method]
                trace.append({"scenario": scenario, "repeat": repeat, "method": method, "target_cut": cut,
                              "target_label": label, "n_struck": len(struck), "n_comments": len(comments),
                              "pred_cut": p.proposed_cut if p.time else None, "pred_label": p.label,
                              "strict_hit": p.label == label and p.time == obs[cut].published_at})
    hits = {m: {(r["scenario"], r["repeat"]) for r in trace if r["method"] == m and r["strict_hit"]}
            for m in CUE_METHODS}
    scores = {m: {"hits": len(ids), "gained": len(ids - hits[SUSTAINED]), "lost": len(hits[SUSTAINED] - ids)}
              for m, ids in hits.items()}
    return {"n": len(trace) // len(scores), "seed": sim.SEED,
            "comments_per_gap": "Poisson(2)" if busy else "Bernoulli(0.20)",
            "strike_probability": 0.10, "scores": scores}, trace


def render(report):
    lines = ["# AfD 第二轮变化时间开发实验", "",
             "所有版本采用精确检验。历史对照 3 × 48 个预测与第一轮存档一致。",
             "guarded_context 为查看本轮初步结果后追加的保守修正。",
             "命中要求方向和时间都正确，早晚仅统计方向正确的预测。未返回计入分母。", "",
             "| 方法 | 严格命中 | 返回时间 | 早 | 晚 | 方向错 | 未返回 | 误报 | Macro-F1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method, scores in report["scores"].items():
        counts = Counter(scores["outcomes"])
        lines.append(f"| {method} | {counts['hit']}/15 | {scores['returned_times']}/15 | "
                     f"{counts['early']} | {counts['late']} | {counts['wrong_direction']} | "
                     f"{counts['abstain']} | {scores['false_alarms']}/32 | {scores['macro_f1']:.4f} |")
    lines.extend(["", "## 无关线索的干扰检验", "",
                  "复用第一轮 600 条有变化的合成序列。稀疏组各票间隙以 20% 概率插入一条评论，",
                  "密集组每个间隙的评论数服从均值为 2 的泊松分布，作者从已投票者中均匀抽取。",
                  "两组每票均以 10% 概率附加无关划线标记。保持目标切点不变，测量错误线索的代价。",
                  "所有线索均为合成，与真实发言中线索的准确率无关。", "",
                  "| 评论 | 方法 | 严格命中 | 比持续版新增 | 比持续版损失 |", "|---|---|---:|---:|---:|"])
    for group, nuisance in (("稀疏", report["nuisance"]), ("密集", report["busy"])):
        for method, row in nuisance["scores"].items():
            lines.append(f"| {group} | {method} | {row['hits']}/{nuisance['n']} | "
                         f"{row['gained']} | {row['lost']} |")
    lines.extend(["", "逐场表中 parent_p 为原检验，check_p 为补充检验，双检验的 cusum_p 取两者较大值。",
                  "数据已用于开发。真实误报风险和泛化能力仍需在独立讨论上评估。", ""])
    return "\n".join(lines)


def run(out: Path):
    if out.exists() or out.is_symlink():
        raise ValueError("--out must be a new directory")
    sources = {p: p.read_bytes() for p in SOURCES}
    report, trace = evaluate()
    report["nuisance"], simulated = nuisance_controls()
    report["busy"], busy = nuisance_controls(busy=True)
    summary = render(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".afd_timing_") as temp:
        stage = Path(temp) / "pilot"
        stage.mkdir()
        for name, records in (("per_discussion.csv", trace), ("nuisance.csv", simulated), ("busy.csv", busy)):
            with (stage / name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows({k: dev.as_text(v) for k, v in row.items()} for row in records)
        for path, content in sources.items():
            if content != path.read_bytes():
                raise RuntimeError(f"{path} changed during evaluation")
            dest = stage / "code" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        (stage / "summary.md").write_text(summary, encoding="utf-8")
        (stage / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        hashes = {str(p.relative_to(stage)): dev.digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        (stage / "manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")
        if out.exists() or out.is_symlink():
            raise ValueError("Refusing to replace existing results")
        stage.rename(out)
    print(summary)
    print(f"Results written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
