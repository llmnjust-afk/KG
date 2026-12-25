"""Paired synthetic controls for the optional explicit-comment recovery rule."""

from collections import Counter, defaultdict
import argparse
from datetime import timedelta
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from exhaust_afd_time_detector import series
from kgor.afd_time_v3 import FULL, VOTES, comment_stances, compare_recall_variants

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261216
REPEATS = 200
SCENARIOS = ("change", "stable", "fair", "markov")
CUES = ("aligned", "random", "reversed")


def simulation(n, name, repeat):
    rng = np.random.default_rng([SEED, n, SCENARIOS.index(name), repeat])
    start = (-1, 1)[repeat % 2]
    target = None
    if name == "markov":
        signs = [start]
        for _ in range(n - 1):
            signs.append(signs[-1] * (1 if rng.random() < 0.8 else -1))
        reference = signs
    elif name == "fair":
        signs = rng.choice([-1, 1], size=n).tolist()
        reference = signs
    else:
        cut = int(rng.integers(2, n - 1)) if name == "change" else n
        reference = [start] * cut + [-start] * (n - cut)
        signs = [s if rng.random() >= 0.10 else -s for s in reference]
        if name == "change":
            target = (cut, "pos_to_neg" if start == 1 else "neg_to_pos")
    votes = series(signs)
    # Both timing and commenter identities are fixed across cue conditions.
    gaps = sorted(rng.choice(n - 1, size=2, replace=False).tolist())
    random_signs = rng.choice([-1, 1], size=2).tolist()
    predictions = {}
    for cue in CUES:
        rows = []
        for i, gap in enumerate(gaps):
            stance = {"aligned": reference[gap], "random": random_signs[i],
                      "reversed": -reference[gap]}[cue]
            rows.append({"id": f"c{i}", "conversation_id": "synthetic", "speaker": f"commenter{i}",
                         "timestamp": votes[gap].published_at + timedelta(minutes=30),
                         "text": "I vote to delete." if stance == 1 else "I vote to keep.",
                         "meta": {"type": "non-voting comment"}})
        explicit = comment_stances(rows)
        if len(explicit) != 2:
            raise ValueError("Failed to extract the synthetic declarations")
        pair = compare_recall_variants(votes, explicit=explicit,
                                       comments=[(o.published_at, o.author_id) for o in explicit])
        for method, key in ((VOTES, "votes"), (FULL, cue)):
            pred = pair[method]
            result = (pred.scan.proposed_cut, pred.label) if pred.time is not None else None
            if key in predictions and predictions[key] != result:
                raise ValueError("Vote-only result changed with comments")
            predictions[key] = result
        if predictions["votes"] is not None and predictions[cue] != predictions["votes"]:
            raise ValueError("A comment overrode the vote-only result")
    return target, predictions


def summarize():
    counts = defaultdict(lambda: defaultdict(Counter))
    for n in range(4, 10):
        for name in SCENARIOS:
            for i in range(REPEATS):
                target, predictions = simulation(n, name, i)
                for key, outcome in predictions.items():
                    group = counts[name][key]
                    group["n"] += 1
                    group["returned"] += int(outcome is not None)
                    if target is not None:
                        group["strict_hits"] += int(target == outcome)
    return counts


def run(out):
    if out.exists() or out.is_symlink():
        raise ValueError("Choose a new output directory")
    paths = [Path(__file__).resolve(), ROOT / "scripts/exhaust_afd_time_detector.py",
             ROOT / "docs/AFD-TIME-V3-PROTOCOL.md"]
    paths += [ROOT / "src/kgor" / f"{key}.py" for key in (
        "afd_time_v3", "afd_explicit_stance", "afd_time_v2", "afd_detection", "afd_permutation", "schema")]
    sources = {p: p.read_bytes() for p in paths}
    counts = summarize()
    report = {"seed": SEED, "n_votes": [4, 9], "repeats_per_length": REPEATS, "scenarios": counts,
              "numpy": np.__version__, "source_sha256": {k.name: hashlib.sha256(v).hexdigest()
                                                         for k, v in sources.items()}}
    lines = ["# 明确评论的配对模拟", "",
             "每组 1,200 场，4 至 9 票各 200 场，四种条件使用相同的票序。"
             "从票间空隙中均匀无放回选两个位置，各加一位新作者的明确表态。"
             "转向及稳定组的投票噪声为 10%，同向评论取潜在立场。"
             "独立等概率及相邻重复率 80% 的两组以刚刚投出的票为参照。"
             "随机评论为独立等概率，反向评论与同向条件符号相反。", "",
             "| 场景 | 评论 | 返回 | 严格命中 | 相对仅投票新增返回 |",
             "|---|---|---:|---:|---:|"]
    for scenario, group in counts.items():
        for cue, r in group.items():
            lines.append(f"| {scenario} | {cue} | {r['returned']} | {r.get('strict_hits', '—')} | "
                         f"{r['returned'] - group['votes']['returned']} |")
    lines.extend(["", "无转向场景每次返回都计为误报。人工构造的明确立场不代表真实评论的频率或提取精度。"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "comments"
        stage.mkdir()
        (stage / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (stage / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for path, data in sources.items():
            if data != path.read_bytes():
                raise ValueError("Source changed during simulation")
            (stage / path.name).write_bytes(data)
        if out.exists() or out.is_symlink():
            raise ValueError("Output exists")
        stage.rename(out)
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
