"""Exact, model-based sensitivity checks for all binary vote orders of length 4 to 14."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from kgor import afd_detection, afd_permutation
from kgor.schema import Observation


def series(votes):
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    result = []
    for i, vote in enumerate(votes):
        t = start + timedelta(hours=i)
        result.append(Observation(str(i), f"u{i}", "community", "synthetic", vote, t, t, [str(i)]))
    return result


def masses(votes):
    """Integer weights. A correct latent vote carries 9 times the weight of an error.

    For a fixed cut both directions are equiprobable, as are all n-1 cuts.
    The homogeneous Markov process has no external change and P(repeat)=4/5.
    """
    n = len(votes)
    repeats = sum(a == b for a, b in zip(votes, votes[1:]))
    keep = votes.count(-1)
    weights = {}
    for k in range(1, n):
        # Count matches with a D-to-K pattern up to k and beyond k.
        matches = votes[:k].count(1) + votes[k:].count(-1)
        weights[k, "pos_to_neg"] = 9**matches
        weights[k, "neg_to_pos"] = 9**(n - matches)
    return {"fair": 1, "stable": 9**keep + 9**(n - keep), "markov": 4**repeats,
            "change": sum(weights.values())}, weights


def evaluate_length(n):
    totals = Counter()
    accepted = {method: Counter() for method in afd_detection.METHODS}
    for votes in product((-1, 1), repeat=n):
        mass, weights = masses(votes)
        totals.update(mass)
        scans = afd_detection.compare_scans(series(votes), rng=None, alpha=0.10, min_delta=0.35)
        for method, scan in scans.items():
            if scan.time is not None:
                accepted[method].update(mass)
                accepted[method]["strict"] += weights[scan.proposed_cut, scan.label]
    if totals != {"fair": 2**n, "stable": 2 * 10**n, "markov": 2 * 5**(n - 1),
                  "change": 2 * (n - 1) * 10**n}:
        raise ValueError("Probability masses do not sum to one")
    return {method: {"strict_hit_rate": a["strict"] / totals["change"],
                     "returned_if_change": a["change"] / totals["change"],
                     **{f"fpr_{key}": a[key] / totals[key] for key in ("fair", "stable", "markov")}}
            for method, a in accepted.items()}


def run(out):
    if out.exists() or out.is_symlink():
        raise ValueError("--out must be a new directory")
    paths = [Path(__file__), Path(afd_detection.__file__), Path(afd_permutation.__file__)]
    sources = {p.name: p.read_bytes() for p in paths}
    results = {n: evaluate_length(n) for n in range(4, 15)}
    report = {"artifact_type": "afd_short_series_sensitivity_v1", "sequences": sum(2**n for n in results),
              "settings": {"alpha": 0.10, "min_delta": 0.35, "test": "exact"},
              "source_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()},
              "by_length": results}
    lines = ["# 短序列补充检验", "",
             "逐一计算 4 至 14 票的全部二元序列，按下列生成假设加权。每小时一票，作者各不相同。",
             "正例在所有内部分界与两种方向上均匀取值，各票独立以 10% 概率偏离潜在立场。",
             "严格命中要求切点与方向均正确，分母包含未返回的正例。各长度单独报告。",
             "三组负例依次为独立等概率、独立固定偏向一方 90%、初票均匀且下一票以 80% 概率重复上一票。",
             "第三组转移概率始终不变，但票序不可交换。其输出率衡量相关性风险，不能当成真实讨论的误报率。", "",
             "| 票数 | 方法 | 严格命中 | 返回时间 | 均匀误报 | 固定偏向误报 | 相关序列输出 |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for n, scores in results.items():
        for method, row in scores.items():
            lines.append(f"| {n} | {method} | " + " | ".join(f"{x:.2%}" for x in row.values()) + " |")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        for name, content in sources.items():
            (stage / name).write_bytes(content)
        (stage / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (stage / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise ValueError("Refusing to overwrite results")
        stage.rename(out)
    print(f"Checked {report['sequences']} vote orders. Results written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
