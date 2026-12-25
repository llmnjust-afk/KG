"""Compare recall variants on synthetic votes only, with no comment or strike cues."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import exhaust_afd_time_detector as short
import stress_afd_time_detector as sim
from kgor.afd_time_v3 import (BASE, COMBINED, FULL, GUARD, METHODS, ROBUST,
                              VOTES, compare_recall_variants)
from kgor.schema import LABELS


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "cache/afd_time_v2.AG53t3/stress/metrics.json"
NULLS = ("fair", "stable", "markov_65", "markov", "markov_90")


def predictions(observations):
    """Index an accepted vote by the number of preceding votes."""
    results = compare_recall_variants(observations)
    if results.keys() != set(METHODS):
        raise ValueError("Incomplete or unexpected method set")
    times = {obs.published_at: i for i, obs in enumerate(observations)}
    found = {}
    for method, p in results.items():
        if p.label not in LABELS or (p.label == "none") != (p.time is None):
            raise ValueError(f"Direction and time disagree for {method}")
        if p.time is not None and not times.get(p.time):
            raise ValueError(f"Invalid first post-cut vote for {method}")
        found[method] = None if p.time is None else (times[p.time], p.label)
    if found[BASE] != found[GUARD] or found[VOTES] != found[FULL] or found[ROBUST] != found[COMBINED]:
        raise ValueError("Comment-free variants disagree")
    if found[BASE] is not None and found[VOTES] != found[BASE]:
        raise ValueError("Recovery changed an existing prediction")
    if found[ROBUST] not in (None, found[VOTES]) or (found[BASE] and found[ROBUST] != found[BASE]):
        raise ValueError("Inconsistent robust recovery")
    return found


def evaluate_length(n):
    totals = Counter()
    accepted = {m: Counter() for m in METHODS}
    extra = {m: Counter() for m in METHODS}
    for votes in product((-1, 1), repeat=n):
        mass, weights = short.masses(votes)
        repeats = sum(a == b for a, b in zip(votes, votes[1:]))
        mass["markov_65"] = 13**repeats * 7**(n - 1 - repeats)
        mass["markov_90"] = 9**repeats
        totals.update(mass)
        found = predictions(short.series(votes))
        base = found[BASE]
        for m, pred in found.items():
            if pred is not None:
                accepted[m].update(mass)
                accepted[m]["strict"] += weights[pred]
                if base is None:
                    extra[m].update(mass)
            if pred != base:
                # Each (cut, direction) is a distinct latent truth for this order.
                extra[m]["hits"] += weights.get(pred, 0)
                extra[m]["lost_hits"] += weights.get(base, 0)
                if pred is None:
                    extra[m]["lost_returns"] += mass["change"]
    if totals != {"fair": 2**n, "stable": 2 * 10**n, "change": 2 * (n - 1) * 10**n,
                  "markov_65": 2 * 20**(n - 1), "markov": 2 * 5**(n - 1),
                  "markov_90": 2 * 10**(n - 1)}:
        raise ValueError(f"Incorrect probability mass at length {n}")
    change = totals["change"]
    return {m: {
        "strict_hit_rate": a["strict"] / change, "returned_if_change": a["change"] / change,
        **{f"fpr_{k}": a[k] / totals[k] for k in NULLS},
        "vs_base": {"hits_gained": extra[m]["hits"] / change,
                    "hits_lost": extra[m]["lost_hits"] / change,
                    "returns_added": extra[m]["change"] / change,
                    "returns_lost": extra[m]["lost_returns"] / change,
                    **{f"extra_fpr_{k}": extra[m][k] / totals[k] for k in NULLS}},
    } for m, a in accepted.items()}


def trace_cases():
    for index, (scenario, cut) in enumerate(sim.SCENARIOS.items()):
        for repeat in range(sim.REPEATS):
            rng = np.random.default_rng([sim.SEED, index, repeat, 0])
            obs, target = sim.generate(scenario, repeat, rng)
            votes = "".join("D" if o.stance == 1 else "K" for o in obs)
            for method, prediction in predictions(obs).items():
                position, label = prediction or (None, "none")
                yield {"scenario": scenario, "repeat": repeat, "votes": votes,
                       "target_cut": cut, "target_label": target, "method": method,
                       "pred_cut": position, "pred_label": label}


def paired_summary(rows, cut):
    scores, returned, hits = {}, {}, {}
    for m in METHODS:
        group = [r for r in rows if r["method"] == m]
        if {r["repeat"] for r in group} != set(range(sim.REPEATS)):
            raise ValueError(f"Incomplete paired sample for {m}")
        scores[m] = sim.summarize(group, cut)
        returned[m] = {r["repeat"] for r in group if r["pred_cut"] is not None}
        hits[m] = {r["repeat"] for r in group if cut is not None and r["pred_cut"] == cut
                   and r["pred_label"] == r["target_label"]}
    for m, row in scores.items():
        added, lost = returned[m] - returned[BASE], returned[BASE] - returned[m]
        paired = {"returns_added": len(added), "returns_lost": len(lost)}
        if cut is None:
            paired.update(extra_false_alarms=len(added), avoided_false_alarms=len(lost))
        else:
            paired.update(hits_gained=len(hits[m] - hits[BASE]), hits_lost=len(hits[BASE] - hits[m]),
                          hits_among_added_returns=len(hits[m] & added))
        row["vs_base"] = paired
    return scores


def check_reference(by_length, scenarios, reference):
    """Compare all original scalar baseline metrics without reading earlier predictions."""
    matched = 0
    for section, results in (("by_length", by_length), ("scenarios", scenarios)):
        for key, scores in results.items():
            old = reference[section][str(key)][BASE]
            expected = {k: v for k, v in old.items() if k != "paired"}
            current = {k: v for k, v in scores[BASE].items() if k != "vs_base"}
            if current != expected:
                raise ValueError(f"Historical baseline mismatch at {section}/{key}")
            matched += len(expected)
    return matched


def render(report):
    lines = ["# AfD 第三轮合成压力检验", "",
             f"所有增失均相对持续版 {BASE}，核对了第二轮的 {report['matched_metrics']} 项基线指标。",
             "每小时一票，每位作者只投一票。未提供评论或撤票标记，无法估计评论带来的收益。",
             "严格命中要求方向和切点同时正确。所有比例的分母均包括未返回时间的序列。", "",
             "## 固定样本配对结果", "",
             f"每组 {sim.REPEATS} 场，每场 {sim.N} 票，表中均为场数。早、中、晚转向发生在第 3、8、13 票后。",
             "正例方向平衡，每票独立噪声 10%。负例为均匀随机、稳定偏向一侧 90%、仅第 8 和 9 票短暂反向且噪声 10%。",
             "负例返回即误报。新增误报与避免误报分别统计。", "",
             "| 场景 | 方法 | 严格命中 | 命中增/失 | 返回 | 返回增/失 | 新增返回中命中 | 误报增/减 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, methods in report["scenarios"].items():
        for method, r in methods.items():
            p = r["vs_base"]
            returns = f"{p['returns_added']}/{p['returns_lost']}"
            hits = f"{p['hits_gained']}/{p['hits_lost']}" if "strict_hits" in r else "—"
            lines.append(f"| {name} | {method} | {r.get('strict_hits', '—')} | {hits} | {r['returned']} | "
                         f"{returns} | {p.get('hits_among_added_returns', '—')} | "
                         f"{returns if 'false_positives' in r else '—'} |")
    lines += ["", "## 按长度穷举", "",
              "转向样本对所有内部分界和两种方向均匀加权，每票独立噪声 10%。每格为总比例与相对持续版的新增比例。",
              "后五列为无外部转向时的返回风险。相关序列首票均匀，后续以固定概率重复前一票。",
              "新增比例只计基线未命中或未返回的部分，不能直接解释为净增量。", "",
              "| 票数 | 方法 | 严格命中 | 正例返回 | 均匀 | 稳定偏向 | 重复 65% | 重复 80% | 重复 90% |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n, methods in report["by_length"].items():
        for method, r in methods.items():
            p = r["vs_base"]
            pairs = [(r["strict_hit_rate"], p["hits_gained"]), (r["returned_if_change"], p["returns_added"])]
            pairs += [(r[f"fpr_{k}"], p[f"extra_fpr_{k}"]) for k in NULLS]
            lines.append(f"| {n} | {method} | " + " | ".join(f"{v:.2%} / {a:.2%}" for v, a in pairs) + " |")
    return "\n".join(lines) + "\n"


def run(out):
    if out.exists() or out.is_symlink():
        raise ValueError("--out must be a new directory")
    history = REFERENCE.read_bytes()
    if hashlib.sha256(history).hexdigest() != "77a9a891380b580e1e9cf71ee8b308aa2233c9af49fefebbdd095bf6557c61bb":
        raise ValueError("Historical stress metrics changed")
    reference = json.loads(history)
    for key, value in (("seed", sim.SEED), ("repeats", sim.REPEATS), ("noise", sim.NOISE),
                       ("n_votes", sim.N), ("scenarios", sim.SCENARIOS)):
        if reference["settings"][key] != value:
            raise ValueError(f"Historical synthetic settings changed: {key}")
    paths = [Path(__file__).resolve(), Path(short.__file__), Path(sim.__file__)]
    paths += [ROOT / "src/kgor" / f"{name}.py" for name in (
        "afd_time_v3", "afd_explicit_stance", "afd_time_v2", "afd_detection", "afd_permutation", "afd_blocks",
        "afd_markov", "changepoint", "schema")]
    paths.append(ROOT / "docs/AFD-TIME-V3-PROTOCOL.md")
    sources = {path: path.read_bytes() for path in paths}
    hashes = {p.name: hashlib.sha256(data).hexdigest() for p, data in sources.items()}
    for path in paths[1:3]:
        if hashes[path.name] != reference["source_sha256"][path.name]:
            raise ValueError(f"Historical synthetic generator changed: {path.name}")
    rows = list(trace_cases())
    scenarios = {name: paired_summary([r for r in rows if r["scenario"] == name], cut)
                 for name, cut in sim.SCENARIOS.items()}
    by_length = {n: evaluate_length(n) for n in range(4, 15)}
    trace = io.StringIO(newline="")
    writer = csv.DictWriter(trace, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    compressed = gzip.compress(trace.getvalue().encode(), mtime=0)
    report = {
        "artifact_type": "afd_time_synthetic_stress_v3",
        "settings": {"methods": METHODS, "baseline": BASE, "seed": sim.SEED, "repeats": sim.REPEATS,
                     "noise": sim.NOISE, "n_votes": sim.N, "scenarios": sim.SCENARIOS,
                     "markov_repeats": [0.65, 0.8, 0.9], "comments": False, "strikes": False},
        "numpy": np.__version__, "sequences": sum(2**n for n in by_length),
        "paired_cases": len(scenarios) * sim.REPEATS, "matched_metrics": check_reference(
            by_length, scenarios, reference),
        "source_sha256": hashes, "reference_sha256": hashlib.sha256(history).hexdigest(),
        "per_case_sha256": hashlib.sha256(compressed).hexdigest(),
        "scenarios": scenarios, "by_length": by_length,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        (stage / "per_case.csv.gz").write_bytes(compressed)
        (stage / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (stage / "summary.md").write_text(render(report), encoding="utf-8")
        for path, data in sources.items():
            if path.read_bytes() != data:
                raise RuntimeError(f"Source changed during stress test: {path}")
            (stage / path.name).write_bytes(data)
        if out.exists() or out.is_symlink():
            raise ValueError("Refusing to overwrite results")
        stage.rename(out)
    print(f"Matched {report['matched_metrics']} baseline metrics. Results in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
