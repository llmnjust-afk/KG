"""Stress-test the fixed AfD scans on synthetic votes only, without fitting."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from kgor import afd_detection, afd_permutation
from kgor.schema import LABELS, Observation


SEED = 20261215
REPEATS = 200
N = 16
NOISE = 0.10
SCAN = {"permutations": 999, "min_delta": 0.35, "alpha": 0.10}
METHODS = ("cusum_m5", "cusum_m3", "cusum_m2", "cusum_m1", "cusum_m2_sustained")
SCENARIOS = {"early": 3, "middle": 8, "late": 13, "fair": None, "stable": None, "pulse": None}
TIMES = tuple(datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i) for i in range(N))


def generate(scenario, repeat, rng):
    """Each non-fair scenario balances latent signs, not the realized vote counts."""
    cut = SCENARIOS[scenario]
    start = 1 if repeat % 2 == 0 else -1
    label = "none"
    if scenario == "fair":
        votes = rng.choice([-1, 1], size=N)
    else:
        votes = np.full(N, start)
        if cut is not None:
            votes[cut:] *= -1
            label = "pos_to_neg" if start == 1 else "neg_to_pos"
        elif scenario == "pulse":
            votes[7:9] *= -1  # Votes 8 and 9 only, then return to the initial tendency.
        votes[rng.random(N) < NOISE] *= -1
    observations = [
        Observation(str(i), f"author-{i}", "community", "synthetic", int(vote), time, time, [str(i)])
        for i, (vote, time) in enumerate(zip(votes, TIMES))
    ]
    return observations, label


def trace_cases():
    for index, (scenario, cut) in enumerate(SCENARIOS.items()):
        for repeat in range(REPEATS):
            # Separate streams keep generated votes independent of scan RNG consumption.
            observations, label = generate(scenario, repeat, np.random.default_rng([SEED, index, repeat, 0]))
            sequence = "".join("D" if obs.stance == 1 else "K" for obs in observations)
            results = afd_detection.compare_scans(
                observations, rng=np.random.default_rng([SEED, index, repeat, 1]), **SCAN)
            if set(results) != set(METHODS):
                raise ValueError("All five fixed methods must be present on every sequence")
            for method in METHODS:
                pred = results[method]
                if pred.label not in LABELS or (pred.label == "none") != (pred.time is None):
                    raise ValueError(f"{method}: inconsistent direction and predicted time")
                if pred.time is not None and pred.time not in TIMES[1:]:
                    raise ValueError(f"{method}: prediction is not a valid first post-cut vote")
                predicted = None if pred.time is None else TIMES.index(pred.time)
                yield {"scenario": scenario, "repeat": repeat, "votes": sequence,
                       "target_label": label, "target_cut": cut, "method": method,
                       "pred_label": pred.label, "pred_cut": predicted}


def summarize(rows, cut):
    n = len(rows)
    if n != REPEATS:
        raise ValueError("Incomplete sequence coverage")
    returned = [row for row in rows if row["pred_cut"] is not None]
    result = {"n": n, "returned": len(returned), "return_rate": len(returned) / n}
    if cut is None:
        result.update(false_positives=len(returned), false_positive_rate=len(returned) / n)
    else:
        errors = [abs(row["pred_cut"] - cut) for row in returned if row["pred_label"] == row["target_label"]]
        exact, near = errors.count(0), sum(err <= 1 for err in errors)
        result.update(strict_hits=exact, strict_hit_rate=exact / n,
                      within_one_hits=near, within_one_rate=near / n)
    return result


def render(report):
    lines = ["# AfD 变化时间检测的合成压力检验", "",
             f"每组 {REPEATS} 场，每场 {N} 位参与者各投一票，间隔一小时。随机种子 {SEED}。",
             "方向平衡的转向序列在前 k 票后改变潜在倾向，每票独立以 10% 概率翻转。",
             "严格命中要求方向正确且定位到第 k+1 票。±1 票也要求方向正确，仅作辅助。",
             "每项的分母均为该组全部序列，包括未返回时间的序列。", "",
             "| 左侧票数 k | 方法 | 严格命中 | ±1 票命中 | 返回时间 |",
             "|---:|---|---:|---:|---:|"]
    for name, cut in SCENARIOS.items():
        if cut is None:
            continue
        for method, row in report["scenarios"][name].items():
            lines.append(f"| {cut} | {method} | {row['strict_hit_rate']:.1%} | "
                         f"{row['within_one_rate']:.1%} | {row['return_rate']:.1%} |")
    lines += ["", "下表以报告持续转向的比例计误报。均匀组各票独立等概率，稳定组始终有 90% 的概率投向同一侧。",
              "短暂波动组只在第 8、9 票反转潜在倾向，仍有 10% 噪声。它检验暂态误判，不代表统计零假设。", "",
              "| 方法 | 均匀随机 | 稳定偏向 | 短暂波动 |", "|---|---:|---:|---:|"]
    for method in METHODS:
        rates = [report["scenarios"][name][method]["false_positive_rate"] for name in ("fair", "stable", "pulse")]
        lines.append(f"| {method} | " + " | ".join(f"{r:.1%}" for r in rates) + " |")
    lines += ["", "这是对固定模拟机制的诊断。真实讨论中的重复作者、改票和文本歧义未在此模拟。", ""]
    return "\n".join(lines)


def run(out: Path):
    if out.exists() or out.is_symlink():
        raise ValueError("--out must be a new directory")
    paths = [Path(__file__).resolve(), Path(afd_detection.__file__).resolve(),
             Path(afd_permutation.__file__).resolve()]
    sources = {path: path.read_bytes() for path in paths}
    rows = list(trace_cases())
    report = {
        "artifact_type": "afd_time_detector_synthetic_stress_v1",
        "protocol": {"seed": SEED, "sequences_per_scenario": REPEATS, "votes_per_sequence": N,
                     "methods": METHODS, "scans": SCAN, "target_cuts": SCENARIOS,
                     "vote_codes": "D = delete (+1), K = keep (-1). Cut k predicts one-based vote k+1.",
                     "rng": "default_rng([seed, scenario index, zero-based repeat, stream]); 0 votes, 1 scans",
                     "noise": NOISE, "fair": "iid equiprobable, no additional noise",
                     "non_fair": "Even repeats start D, odd K. Pulse reverses only on votes 8 and 9.",
                     "timestamps": "Hourly from 2020-01-01T00:00:00Z, one author per vote.",
                     "scoring": "Direction and cut jointly, denominator all sequences. Pulse is a transient negative."},
        "python": platform.python_version(), "numpy": np.__version__,
        "source_sha256": {path.name: hashlib.sha256(content).hexdigest() for path, content in sources.items()},
        "scenarios": {name: {method: summarize(
            [row for row in rows if row["scenario"] == name and row["method"] == method], cut)
            for method in METHODS} for name, cut in SCENARIOS.items()},
    }
    summary = render(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".afd_stress_", dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        trace = stage / "per_case.csv"
        with trace.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report["per_case_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
        (stage / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        (stage / "summary.md").write_text(summary, encoding="utf-8")
        for path, content in sources.items():
            if path.read_bytes() != content:
                raise RuntimeError(f"Source changed during stress test: {path}")
            (stage / path.name).write_bytes(content)
        if out.exists() or out.is_symlink():
            raise ValueError("Refusing to overwrite stress results")
        stage.rename(out)
    print(summary, end="")
    print(f"Results written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
