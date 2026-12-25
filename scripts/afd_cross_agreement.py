"""Paired comparisons for the AfD cross-review, before any reconciliation."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

import score_afd_formal_pool as scoring
from score_afd_formal_pool import require

PHASES = ("before", "after", "transition", "context")
PAIRS = (("V", "C"), ("C", "M"))
METRIC = "ndcg_at_10"


def ratio(num, den):
    return np.divide(num, den, where=den > 0, out=np.full(den.shape, np.nan))


def rates(counts):
    """One 3x3 grade matrix and one 4x4 phase matrix per row of counts."""
    g = counts[:, :9].reshape(-1, 3, 3).astype(float)
    p = counts[:, 9:].reshape(-1, 4, 4)
    n = g.sum(axis=(1, 2))
    # Product of marginals, without dividing by n. Distance scaling cancels.
    expected = g.sum(axis=2)[:, :, None] * g.sum(axis=1)[:, None, :]

    def kappa(levels):
        distance = np.abs(np.subtract.outer(levels, levels))
        return 1 - ratio((g * distance).sum(axis=(1, 2)) * n,
                         (expected * distance).sum(axis=(1, 2)))

    both = g[:, 2, 2]
    split = g[:, 2, :2].sum(axis=1) + g[:, :2, 2].sum(axis=1)
    return {
        "linear_weighted_kappa": kappa([0, 1, 2]),
        "exact": ratio(g.trace(axis1=1, axis2=2), n),
        "direct_kappa": kappa([0, 0, 1]),
        "direct_exact": ratio(n - split, n),
        "direct_positive_agreement": ratio(2 * both, 2 * both + split),
        "phase_exact_given_both_direct": ratio(p.trace(axis1=1, axis2=2), both),
    }


def agreement(a, b, strata, seed, draws):
    """Pool utterance counts. Resample whole discussions within their original strata."""
    require(a and a.keys() == b.keys() and draws > 0, "Missing pairs or bootstrap draws")
    by_discussion = defaultdict(lambda: np.zeros(25, dtype=np.int64))
    for key in a:
        row = by_discussion[key[0]]
        x, y = a[key]["grade"], b[key]["grade"]
        require(x in range(3) and y in range(3), "Invalid paired grades")
        row[3 * x + y] += 1
        if x == y == 2:
            row[9 + 4 * PHASES.index(a[key]["phase"]) + PHASES.index(b[key]["phase"])] += 1
    groups = defaultdict(list)
    for d in sorted(by_discussion):
        groups[strata[d]].append(by_discussion[d])
    totals = np.zeros((draws + 1, 25), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for s in sorted(groups):
        group = np.asarray(groups[s])
        totals[0] += group.sum(axis=0)
        indices = rng.integers(0, len(group), size=(draws, len(group)))
        totals[1:] += group[indices].sum(axis=1)
    estimates = {}
    for name, values in rates(totals).items():
        sims = values[1:][np.isfinite(values[1:])]
        defined = np.isfinite(values[0])
        lo, hi = np.quantile(sims, [0.025, 0.975]).tolist() if defined and len(sims) else (None, None)
        estimates[name] = dict(estimate=float(values[0]) if defined else None, ci_95_lower=lo,
                               ci_95_upper=hi, valid_draws=len(sims))
    return dict(items=len(a), discussions=len(by_discussion), estimates=estimates,
                grade_counts=totals[0, :9].reshape(3, 3).tolist(), phase_order=list(PHASES),
                phase_counts_given_both_direct=totals[0, 9:].reshape(4, 4).tolist(),
                stratum_support={k: len(v) for k, v in groups.items()})


def evaluate(setting, lock, a, b):
    """Compute each reviewer's own ideal, then pair contrasts on jointly defined cases."""
    require(a.keys() == b.keys() == setting["pool"], "Incomplete cross-review")
    params = lock["bootstrap"]
    opts = dict(seed=params["seed"], draws=params["draws"])
    strata = lock["strata"]
    arms = tuple(lock["arms"])
    report = dict(bootstrap=params, agreement=agreement(a, b, strata, **opts),
                  scores={}, comparisons={}, metric=METRIC)
    rows = []
    differences = {}
    for role, judgments in (("R1", a), ("R2", b)):
        per = scoring.score_setting(setting, judgments, arms)
        rows.extend(dict(role=role, **r) for r in per)
        report["scores"][role] = scoring.aggregate(per, arms)
        values = {(r["discussion_id"], r["method"]): r[METRIC] for r in per}
        differences[role] = {}
        for x, y in PAIRS:
            delta = {}
            for d in sorted(setting["discussions"]):
                left, right = values[d, x], values[d, y]
                require((left is None) == (right is None), "Unpaired nDCG eligibility")
                if left is not None:
                    delta[d] = left - right
            differences[role][x + "-" + y] = delta
    differences["R1-R2"] = {}
    for name, first in differences["R1"].items():
        second = differences["R2"][name]
        differences["R1-R2"][name] = {d: first[d] - second[d] for d in first if d in second}
    for role, contrasts in differences.items():
        report["comparisons"][role] = {
            k: scoring.paired_stratified_bootstrap(v, strata, **opts) for k, v in contrasts.items()}
    return report, rows


def summary(report):
    def fmt(value):
        return "未定义" if value is None else f"{value:.4f}"

    def interval(item):
        if item["ci_95_lower"] is None:
            return "未定义"
        return f"[{fmt(item['ci_95_lower'])}, {fmt(item['ci_95_upper'])}]"

    ag = report["agreement"]
    g, p = ag["grade_counts"], ag["phase_counts_given_both_direct"]
    names = {"linear_weighted_kappa": "等级线性加权 κ", "exact": "三级完全一致率",
             "direct_kappa": "直接证据二元 κ", "direct_exact": "直接证据二元一致率",
             "direct_positive_agreement": "直接证据正类一致率",
             "phase_exact_given_both_direct": "均判 2 时的阶段一致率"}
    lines = [
        "# 发言交叉复评结果（仲裁前）", "",
        f"共 {ag['discussions']} 场、{ag['items']} 条配对发言。"
        f"双方均判 2 分的发言有 {g[2][2]} 条，其中 {sum(p[i][i] for i in range(4))} 条阶段相同。",
        "", "| 指标 | 估计 | 95% 区间 | 有效重抽次数 |", "|---|---:|---:|---:|"]
    for k, name in names.items():
        v = ag["estimates"][k]
        lines.append(f"| {name} | {fmt(v['estimate'])} | {interval(v)} | {v['valid_draws']} |")
    for title, labels, matrix in (("相关性等级", [0, 1, 2], g), ("双方均判 2 时的阶段", PHASES, p)):
        lines.extend(["", f"## {title}（行 R1，列 R2）", "",
                      "| R1 / R2 | " + " | ".join(map(str, labels)) + " |", "|---|" + "---:|" * len(labels)])
        for label, row in zip(labels, matrix):
            lines.append(f"| {label} | " + " | ".join(map(str, row)) + " |")
    lines.extend(["", "## nDCG@10 配对差", "",
                  "| 评审 | 比较 | 有效场数 | 均值差 | 95% 区间 |", "|---|---|---:|---:|---:|"])
    for role, contrasts in report["comparisons"].items():
        for name, v in contrasts.items():
            lines.append(f"| {role} | {name} | {v['discussions']} | {fmt(v['mean_difference'])} | {interval(v)} |")
    cfg = report["bootstrap"]
    lines.extend(["", "每人使用各自的理想排序。R1-R2 为两人均可计算时逐场的差值之差。",
                  f"区间按原分层整场重抽 {cfg['draws']} 次，种子 {cfg['seed']}。分母为零的估计记为未定义。",
                  "这是同一批讨论上对评审差异的事后检查。两人各自沿用此前经确认的部分判断。"
                  "报告独立性前须核对人员、工具辅助和既往信息接触记录。", ""])
    return "\n".join(lines)
