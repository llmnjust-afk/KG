"""Exact AfD timing stress tests on exhaustive short orders and paired synthetic cases."""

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
from kgor.afd_time_v2 import METHODS, compare_time_variants
from kgor.schema import LABELS


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "cache/afd_time_dev.f6l2er"
SUSTAINED = "cusum_m2_sustained"
BASELINES = ("cusum_m5", "cusum_m2", SUSTAINED)
NULLS = ("fair", "stable", "markov_65", "markov", "markov_90")


def predictions(observations):
    scans = compare_time_variants(observations)
    if scans.keys() != set(METHODS):
        raise ValueError("Missing or unexpected timing method")
    for method in ("strike_aware", "comment_aware", "context", "guarded_context"):
        a, b = scans[method], scans[SUSTAINED]
        if (a.label, a.time, a.p_value) != (b.label, b.time, b.p_value):
            raise ValueError(f"{method} changed the prediction without context")
    for method in METHODS:
        scan = scans[method]
        cut = scan.proposed_cut if scan.time is not None else None
        if scan.label not in LABELS or (scan.label == "none") != (scan.time is None):
            raise ValueError(f"Inconsistent direction and time for {method}")
        if scan.time is not None and (not cut or cut not in range(1, len(observations))
                                      or observations[cut].published_at != scan.time):
            raise ValueError(f"Invalid first post-cut vote for {method}")
        yield method, scan.label, cut


def evaluate_length(n):
    totals = Counter()
    accepted = {method: Counter() for method in METHODS}
    for votes in product((-1, 1), repeat=n):
        mass, weights = short.masses(votes)
        # Symmetric Markov chains with uniform first vote and repeat probabilities
        # 13/20, 4/5 (from masses), 9/10. Keep all weights integral until division.
        repeats = sum(a == b for a, b in zip(votes, votes[1:]))
        mass["markov_65"] = 13**repeats * 7**(n - 1 - repeats)
        mass["markov_90"] = 9**repeats
        totals.update(mass)
        for method, label, cut in predictions(short.series(votes)):
            if cut is not None:
                accepted[method].update(mass)
                accepted[method]["strict"] += weights[cut, label]
    if totals != {"fair": 2**n, "stable": 2 * 10**n, "change": 2 * (n - 1) * 10**n,
                  "markov_65": 2 * 20**(n - 1), "markov": 2 * 5**(n - 1),
                  "markov_90": 2 * 10**(n - 1)}:
        raise ValueError(f"Incorrect probability mass at length {n}")
    return {method: {"strict_hit_rate": a["strict"] / totals["change"],
                     "returned_if_change": a["change"] / totals["change"],
                     **{f"fpr_{key}": a[key] / totals[key] for key in NULLS}}
            for method, a in accepted.items()}


def check_reference(results, reference):
    count = 0
    for n, scores in results.items():
        old = reference["by_length"][str(n)]
        for method in BASELINES:
            for key, value in old[method].items():
                if scores[method][key] != value:
                    raise ValueError(f"Historical mismatch at n={n}, {method}, {key}")
                count += 1
    return count


def trace_cases():
    for index, (scenario, cut) in enumerate(sim.SCENARIOS.items()):
        for repeat in range(sim.REPEATS):
            rng = np.random.default_rng([sim.SEED, index, repeat, 0])
            observations, label = sim.generate(scenario, repeat, rng)
            votes = "".join("D" if obs.stance == 1 else "K" for obs in observations)
            for method, direction, predicted in predictions(observations):
                yield {"scenario": scenario, "repeat": repeat, "votes": votes,
                       "target_label": label, "target_cut": cut, "method": method,
                       "pred_label": direction, "pred_cut": predicted}


def case_keys(rows):
    return {(r["scenario"], int(r["repeat"]), r["votes"], r["target_label"],
             int(r["target_cut"]) if r["target_cut"] not in (None, "") else None) for r in rows}


def paired_summary(rows, cut):
    scores, successes = {}, {}
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        if {row["repeat"] for row in group} != set(range(sim.REPEATS)):
            raise ValueError(f"Incomplete paired sample for {method}")
        scores[method] = sim.summarize(group, cut)
        # For negative cases success means abstaining.
        successes[method] = {r["repeat"] for r in group
                             if r["pred_cut"] == cut and r["pred_label"] == r["target_label"]}
    for method, success in successes.items():
        scores[method]["paired"] = {base: {"gained": len(success - successes[base]),
                                           "lost": len(successes[base] - success)}
                                    for base in BASELINES}
    return scores


def render(report):
    lines = ["# AfD 变化时间检测第二轮合成检验", "",
             "全部方法使用精确检验。每小时一票，每人一票，无评论或撤票提示。",
             f"与前一轮核对了 {report['matched_metrics']} 项短序列指标和 "
             f"{report['matched_cases']} 场模拟的投票串、方向与切点。", "",
             "## 固定样本配对比较", "",
             f"每组 {sim.REPEATS} 场，每场 {sim.N} 票。分母包括未返回时间的场次。",
             "早、中、晚转向分别发生在第 3、8、13 票后，方向平衡，独立噪声 10%。",
             "严格命中要求方向与切点都正确，允许相差一票时也要求方向正确。",
             "负例包括独立等概率投票、固定偏向一侧 90%、第 8 和 9 票短暂反向且噪声 10%。",
             "负例的返回率即误报率。配对增失以场为单位，正例看严格命中，负例看是否避免误报。", "",
             "| 场景 | 方法 | 严格命中 | ±1 票命中 | 返回率 | 对五票增/失 | 对两票增/失 | 对持续版增/失 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for scenario, scores in report["scenarios"].items():
        for method, row in scores.items():
            hits = (f"{row['strict_hit_rate']:.1%} | {row['within_one_rate']:.1%}"
                    if "strict_hits" in row else "— | —")
            paired = " | ".join(f"{v['gained']}/{v['lost']}" for v in row["paired"].values())
            lines.append(f"| {scenario} | {method} | {hits} | {row['return_rate']:.1%} | {paired} |")
    lines += ["", "## 短序列穷举", "",
              "穷举 4 至 14 票的全部二元序列。正例按方向与内部分界均匀加权，每票独立噪声 10%。",
              "命中率与返回率以全部正例概率为分母。后五列各以对应无外部转向模型的总概率为分母。",
              "三个相关模型均从等概率首票开始，以固定概率重复上一票。输出率只描述相应假设下的风险。", "",
              "| 票数 | 方法 | 严格命中 | 正例返回 | 均匀误报 | 固定偏向误报 | 重复 65% | 重复 80% | 重复 90% |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n, scores in report["by_length"].items():
        for method, row in scores.items():
            lines.append(f"| {n} | {method} | " + " | ".join(f"{v:.2%}" for v in row.values()) + " |")
    return "\n".join(lines) + "\n"


def run(out, reference=REFERENCE):
    if out.exists() or out.is_symlink():
        raise ValueError("--out must be a new directory")
    paths = [Path(__file__).resolve(), Path(short.__file__), Path(sim.__file__)]
    paths += [ROOT / "src/kgor" / f"{name}.py" for name in
              ("afd_time_v2", "afd_detection", "afd_permutation", "afd_blocks", "afd_markov", "changepoint", "schema")]
    sources = {path: path.read_bytes() for path in paths}
    history = (reference / "short/metrics.json").read_bytes()
    cases = (reference / "stress/per_case.csv").read_bytes()
    rows = list(trace_cases())
    keys = case_keys(rows)
    if len(keys) != sim.REPEATS * len(sim.SCENARIOS) or keys != case_keys(csv.DictReader(
            io.StringIO(cases.decode("utf-8-sig")))):
        raise ValueError("Generated cases do not match the previous synthetic sample")
    scenarios = {name: paired_summary([r for r in rows if r["scenario"] == name], cut)
                 for name, cut in sim.SCENARIOS.items()}
    by_length = {n: evaluate_length(n) for n in range(4, 15)}
    trace = io.StringIO(newline="")
    writer = csv.DictWriter(trace, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    compressed = gzip.compress(trace.getvalue().encode(), mtime=0)
    report = {
        "artifact_type": "afd_time_synthetic_stress_v2",
        "settings": {"test": "exact", "alpha": 0.10, "min_delta": 0.35, "methods": METHODS,
                     "seed": sim.SEED, "repeats": sim.REPEATS, "noise": sim.NOISE, "n_votes": sim.N,
                     "scenarios": sim.SCENARIOS, "markov_repeats": [0.65, 0.80, 0.90],
                     "paired_success": "strict hit on changes, abstention on negatives"},
        "numpy": np.__version__, "sequences": sum(2**n for n in by_length),
        "matched_metrics": check_reference(by_length, json.loads(history)), "matched_cases": len(keys),
        "source_sha256": {p.name: hashlib.sha256(data).hexdigest() for p, data in sources.items()},
        "reference_sha256": {"short/metrics.json": hashlib.sha256(history).hexdigest(),
                             "stress/per_case.csv": hashlib.sha256(cases).hexdigest()},
        "per_case_sha256": hashlib.sha256(compressed).hexdigest(),
        "scenarios": scenarios, "by_length": by_length,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        (stage / "per_case.csv.gz").write_bytes(compressed)
        (stage / "summary.md").write_text(render(report), encoding="utf-8")
        (stage / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        for path, data in sources.items():
            if path.read_bytes() != data:
                raise RuntimeError(f"Source changed during stress test: {path}")
            (stage / path.name).write_bytes(data)
        if out.exists() or out.is_symlink():
            raise ValueError("Refusing to overwrite stress results")
        stage.rename(out)
    print(f"Validated {report['matched_metrics']} metrics and {len(keys)} paired cases. Results in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    run(args.out, args.reference)
