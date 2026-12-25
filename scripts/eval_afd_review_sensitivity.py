"""Freeze the two new AfD returns, estimate agreement by pair and rescore fixed lists.

The four-person amendment is distinct from the original two-person plan.
The 29 user-approved AI revisions are derivatives used only for sensitivity.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import run_afd_cross_review as cross
from run_afd_cross_review import audit, base, ctl, scoring, stats, require, sha

ROOT = cross.OUT
OUT = ROOT / "four_reviewer_eval_v1"
FIRST = ROOT / "return_audit_v1"
REVIEW = ROOT / "ai_recheck_v1"
PLAN = "0d701a5d2d60d0363b2d4f56adc70a55f0e845dae5773d1fb084cb28902da36f"
RECEIPTS = "ec5f5c765bbf580a3e70f34186e6463d6b6b49080779f52e6cd788b31ed8fbbf"
AI_MANIFEST = "5ffd53841e578361ffb5c33475c4ae0a3f81f60a01a1d63da553f4b25bf5598d"
OLD_PER = "2a4384709d0bfae4b04f8720cb2f480e1b222834e9b000fd84bb2737235d9823"
PAIRS = {"R2": ("AssessorA", "AssessorC", 668), "R1": ("AssessorB", "AssessorD", 178)}
VERSIONS = ("historical", "returned", "revised")
LABELS = {"historical": "历史正式表", "returned": "新评首次回表", "revised": "经授权的修订版",
          "returned-historical": "新评减历史", "revised-returned": "修订减新评"}
POOLS = {"original": (("A", "C", "D"), (("C", "A"), ("D", "C"))),
         "expanded": (ctl.ARMS, stats.PAIRS)}


def key(r):
    return (r["discussion_id"], r["event_id"])


def dump_csv(path, rows):
    require(bool(rows), f"No rows for {path}")
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def checked_files(folder, hashes):
    return {name: audit.checked(folder / name, digest) for name, digest in hashes.items()}


def original_return(raw, normalized, blank, role, previous):
    prior_id, new_id, size = PAIRS[role]
    ratings = ctl.submission(blank, normalized)
    fields, submitted = scoring.read_csv(normalized)
    source = raw.decode("gbk").encode() if role == "R1" else raw
    src_fields, original = scoring.read_csv(source)
    expected = {k for k, row in previous.items() if row["reviewer_id"] == prior_id}
    require(fields == src_fields and len(submitted) == len(original) == size and
            ratings.keys() == expected, "Wrong return or assignment")
    for r, s in zip(original, submitted):
        require(s["reviewer_id"] == new_id and s["reviewed_at"] == "2026-12-21", "Wrong reader/date")
        require(r["reviewed_at"].replace("/", "-") == s["reviewed_at"] and
                all(s[f] == r[f] for f in fields if f not in {"text", "reviewed_at"}),
                "Normalization changed a judgment or ID")
    return submitted, ratings


def revise(sheets, incoming, proposals):
    amended = dict(incoming)
    actions = {}
    for p in proposals:
        role, k = p["role"], key(p)
        require(role in sheets and k not in actions and k in incoming, "Invalid/duplicate amendment key")
        pos = int(p["source_row"]) - 2
        require(0 <= pos < len(sheets[role]), "Invalid return row")
        r = sheets[role][pos]
        require(k == key(r) and r["reviewer_id"] == p["return_reviewer"] == PAIRS[role][1]
                and p["prior_reviewer"] == PAIRS[role][0], "Misaligned reviewer or row")
        old, new = (p["original_grade"], p["original_phase"]), (p["ai_grade"], p["ai_phase"])
        require(old == (r[scoring.GRADE], r["phase"]) and r["review_note"] == p["original_note"]
                and p["ai_note_en"].strip() and p["ai_note_en"] != r["review_note"], "Note or grade mismatch")
        require(new[0] in {"0", "1", "2"} and (new[1] == "not_applicable" if new[0] == "0"
                else new[1] in scoring.PHASES), "Invalid amendment")
        require(old[0] == new[0] or old[1] != new[1], "Unexpected grade-only change")
        action = "等级与阶段" if old[0] != new[0] else "仅阶段" if old[1] != new[1] else "仅备注"
        require(p["action"] == action, "Wrong change type")
        amended[k] = dict(grade=int(new[0]), phase=new[1])
        actions[k] = p
    return amended, actions


def import_data(stage, study):
    audit.checked(ROOT / "plan.json", PLAN)
    blanks = cross.release(study, ROOT)
    first_hashes = json.loads(audit.checked(FIRST / "sha256.json", RECEIPTS))
    receipts = checked_files(FIRST, first_hashes)
    review = json.loads(audit.checked(REVIEW / "manifest.json", AI_MANIFEST))
    approved = checked_files(REVIEW, review["files"])
    require(review["sources"]["first_audit_hashes"] == RECEIPTS and
            review["sources"]["protocol_plan"] == PLAN, "Unmatched AI audit")
    log = json.loads(receipts["checks.json"])
    snapshots = stage / "snapshots"
    snapshots.mkdir(mode=0o700)
    sheets, returned, agreements, row_index = {}, {}, {}, {}
    old = cross.compact(study.entries)
    cfg = study.lock["bootstrap"]
    for role, (prior, current, size) in PAIRS.items():
        name = cross.sheet_name(role)
        raw = audit.checked(ROOT / "returns" / name, first_hashes["raw/" + name])
        normalized = receipts["normalized/" + name]
        sheets[role], ratings = original_return(raw, normalized, blanks[role], role, study.entries)
        require(returned.keys().isdisjoint(ratings), "Double-counted item")
        for n, row in enumerate(sheets[role], 2):
            row_index[key(row)] = role, n, row
        returned.update(ratings)
        (snapshots / f"{role}_raw.csv").write_bytes(raw)
        (snapshots / f"{role}_normalized.csv").write_bytes(normalized)
        # Estimate agreement BEFORE using any AI edits. Rows are earlier official judgments.
        earlier = {k: old[k] for k in ratings}
        ag = stats.agreement(earlier, ratings, study.lock["strata"], cfg["seed"], cfg["draws"])
        require(ag == log["batches"][role]["comparison"], "Initial pair estimates changed")
        agreements[role] = dict(earlier=prior, returned=current, **ag)
    require(returned.keys() == old.keys() == study.setting["pool"], "Incomplete return union")
    proposed = scoring.read_csv(approved["recommendations.csv"])[1]
    revised, actions = revise(sheets, returned, proposed)
    require(len(actions) == 29 and len({d for d, _ in actions}) == 16 and
            Counter(p["action"] for p in proposed) == review["scope"]["actions"] and
            sum(revised[k]["grade"] != returned[k]["grade"] for k in returned) == 13 and
            sum(revised[k]["phase"] != returned[k]["phase"] for k in returned) == 14,
            "Revision scope changed")
    records = []
    for k in study.entries:
        role, n, r = row_index[k]
        change = actions.get(k)
        records.append(dict(discussion_id=k[0], event_id=k[1], role=role, source_row=n,
                            historical_reviewer=study.entries[k]["reviewer_id"], returned_reviewer=r["reviewer_id"],
                            historical_grade=old[k]["grade"], historical_phase=old[k]["phase"],
                            returned_grade=returned[k]["grade"], returned_phase=returned[k]["phase"],
                            returned_note=r["review_note"], revised_grade=revised[k]["grade"],
                            revised_phase=revised[k]["phase"],
                            revised_note=change["ai_note_en"] if change else r["review_note"],
                            revision_source="user_approved_AI" if change else "unchanged"))
    dump_csv(stage / "judgments.csv", records)
    dump_csv(stage / "changes.csv", [dict(p, status="user_approved_AI_sensitivity_only") for p in proposed])
    (snapshots / "format_changes.csv").write_bytes(receipts["format_changes.csv"])
    (snapshots / "recommendations.csv").write_bytes(approved["recommendations.csv"])
    (snapshots / "historical.csv").write_bytes(audit.checked(
        audit.SCORED / "judgments_snapshot.csv", review["sources"]["original_assessments"]))
    assignments = {role: dict(historical=a, returned=b, items=n) for role, (a,b,n) in PAIRS.items()}
    approval = dict(date="2026-12-21", reviewers=assignments, original_plan_sha256=PLAN,
                    first_receipts_manifest_sha256=RECEIPTS, advice_manifest_sha256=AI_MANIFEST,
                    source_metrics_sha256=audit.METRICS, changes=review["scope"]["actions"],
                    personnel="User confirmed four distinct independent human assessors.",
                    deviation="Two new people reviewed disjoint batches. No individual rated all 846 items.",
                    authorization="User approved the 29 AI proposals for a separate sensitivity analysis.",
                    attribution="The changes were not submitted as new judgments by the original assessors.",
                    agreement="Earlier approved assessments against first returns before these 29 edits.",
                    tools_and_prior_exposure="No additional claims about the raters' workflow.")
    (stage / "approval.json").write_bytes(base.encode(approval))
    return dict(historical=old, returned=returned, revised=revised), agreements


def paired_deltas(rows, x, y):
    values = {(r["discussion_id"], r["method"]): r[stats.METRIC] for r in rows}
    out = {}
    for d in sorted({r["discussion_id"] for r in rows}):
        a, b = values[d, x], values[d, y]
        require((a is None) == (b is None), "Unpaired eligibility")
        if a is not None:
            out[d] = a - b
    return out


def evaluate_pool(setting, lock, versions, methods, contrasts):
    keys = {(d, e) for (d, m), es in setting["rankings"].items() if m in methods for e in es}
    require(all(keys <= labels.keys() for labels in versions.values()), "Missing judgments")
    local = dict(setting, pool=keys)
    rows, scores, paired = {}, {}, {}
    for version in VERSIONS:
        rows[version] = scoring.score_setting(local, versions[version], methods)
        scores[version] = scoring.aggregate(rows[version], methods)
    cfg = lock["bootstrap"]
    for x, y in contrasts:
        data = {v: paired_deltas(rows[v], x, y) for v in VERSIONS}
        for a, b in (("returned", "historical"), ("revised", "returned")):
            data[a+"-"+b] = {d: data[a][d] - data[b][d] for d in data[a] if d in data[b]}
        for version, diffs in data.items():
            ci = scoring.paired_stratified_bootstrap(diffs, lock["strata"], seed=cfg["seed"], draws=cfg["draws"])
            ci.update(positive=sum(v > 1e-12 for v in diffs.values()), negative=sum(v < -1e-12 for v in diffs.values()),
                      ties=sum(abs(v) <= 1e-12 for v in diffs.values()))
            paired.setdefault(version, {})[x+"-"+y] = ci
    return dict(items=len(keys), scores=scores, paired=paired), rows


def fmt(x):
    return "未定义" if x is None else f"{x:.4f}"


def interval(item):
    return f"[{fmt(item['ci_95_lower'])}, {fmt(item['ci_95_upper'])}]"


def describe(report):
    lines = ["# AfD 四人复评与修订敏感性实验", "",
             "2026-12-21。57 场，846 条。原方案安排两人交叉补评，实际由另外两名独立评审者分批复评。"
             "人员关系由用户确认。两批有 42 场讨论相同，待评发言互不重叠。",
             "", "## 人工评审一致性", "",
             "矩阵行对应历史正式表，列对应新评首次回表。历史正式表含已批准的早期校订。"
             "新评只规范文件格式和固定正文字符，未纳入本轮 29 条 AI 修订。", ""]
    names = {"linear_weighted_kappa": "线性加权 κ", "exact": "等级完全一致率",
             "direct_kappa": "直接证据二元 κ", "direct_exact": "直接证据一致率",
             "direct_positive_agreement": "直接证据正类一致率",
             "phase_exact_given_both_direct": "同判 2 分时阶段一致率"}
    for role, ag in report["agreement"].items():
        g, p = ag["grade_counts"], ag["phase_counts_given_both_direct"]
        lines += [f"### {ag['earlier']} 与 {ag['returned']}（{ag['items']} 条，{ag['discussions']} 场）", "",
                  f"等级一致 {sum(g[i][i] for i in range(3))}/{ag['items']}。"
                  f"共同直接证据中阶段一致 {sum(p[i][i] for i in range(4))}/{g[2][2]}。", "",
                  "| 指标 | 估计值 | 95% 区间 | 有效重抽次数 |", "|---|---:|---:|---:|"]
        for k, title in names.items():
            val = ag["estimates"][k]
            lines.append(f"| {title} | {fmt(val['estimate'])} | {interval(val)} | {val['valid_draws']} |")
        for labels, matrix in (([0, 1, 2], g), (stats.PHASES, p)):
            lines += ["", "| 历史 / 新评 | "+" | ".join(map(str, labels))+" |", "|---|"+"---:|"*len(labels)]
            for label, row in zip(labels, matrix):
                lines.append(f"| {label} | "+" | ".join(map(str, row))+" |")
        lines.append("")
    lines += ["## 固定排名敏感性分析", "",
              "668 条原池只比较各轮负责这 668 条的评审者。扩展池的每套判断来自两名评审者。",
              "历史正式表使用 01、02 的判断，新评使用 03、04 的首次回表。修订版仅对新评应用用户批准的 29 条 AI 建议。"
              "其中 13 条改等级和阶段，1 条仅改阶段，15 条仅改备注。改动记录见 [changes.csv](changes.csv)。"
              "修订版不作为新增人工评审。", "",
              "A 为原检测器，C 为持续版，均用 BM25 回退。D 改为 BGE 回退，M 将 C 返回的时刻替换为讨论中点，"
              "V 在整场优先排列带删留票型的发言。每套判断均在相同清单上按场重建自身理想排序。", ""]
    for name, result in report["pools"].items():
        lines += [f"### {result['items']} 条共同池", "",
                  "| 版本 | 方法 | nDCG@10 | 直接证据精度@10 | 双阶段覆盖@10 |",
                  "|---|---|---:|---:|---:|"]
        for v, arm_scores in result["scores"].items():
            for method, m in arm_scores.items():
                lines.append(f"| {LABELS[v]} | {method} | "+" | ".join(fmt(m[t]["mean"]) for t in ctl.METRICS)+" |")
        lines += ["", "| 版本 | 比较 | nDCG@10 均值差 | 95% 配对区间 | 有效场数 |", "|---|---|---:|---:|---:|"]
        for version, contrasts in result["paired"].items():
            for title, ci in contrasts.items():
                lines.append(f"| {LABELS[version]} | {title} | {fmt(ci['mean_difference'])} | {interval(ci)} | {ci['discussions']} |")
        lines.append("")
    lines += ["最后两组行先对同一场的两个版本作差，再按讨论等权平均。区间按原分层整场重抽 10,000 次，"
              "种子 13。仅使用双方均可计算的场次。未校正多重比较。",
              "", "两批候选来源和评审者均不同，无法将差异单独归因于个人。修订针对筛选出的异常，"
              "所有等级调整方向均为上调。应优先报告未修订的敏感性结果。原方案的逐人 846 条比较无法实现，"
              "此处改为按两轮完整判断复算。未增加独立讨论，未调整方法配置。", ""]
    return "\n".join(lines)


def build(stage):
    study = cross.frozen_study()
    versions, agreement = import_data(stage, study)
    report = dict(agreement=agreement, bootstrap=study.lock["bootstrap"], metric=stats.METRIC,
                  exploratory=True, pools={})
    per, contrasts, scores = [], [], []
    for pool, (arms, comparisons) in POOLS.items():
        result, rows = evaluate_pool(study.setting, study.lock, versions, arms, comparisons)
        report["pools"][pool] = result
        prior = (audit.PREVIOUS / "pooled_eval" if pool == "original" else audit.SCORED) / "per_discussion.csv"
        if pool == "original":
            audit.checked(prior, OLD_PER)
        require([{k: str(v) if v is not None else "" for k, v in r.items()} for r in rows["historical"]]
                == audit.csv_rows(prior), f"{pool}: historical scores changed")
        for v, records in rows.items():
            per.extend(dict(pool=pool, version=v, **r) for r in records)
            for m, values in result["scores"][v].items():
                scores.append(dict(pool=pool, version=v, method=m, **{k: values[k]["mean"] for k in ctl.METRICS}))
        for v, by_pair in result["paired"].items():
            for pair, values in by_pair.items():
                contrasts.append(dict(pool=pool, version=v, comparison=pair,
                                      **{k: val for k, val in values.items() if k!="stratum_support"}))
    dump_csv(stage / "per_discussion.csv", per)
    dump_csv(stage / "contrasts.csv", contrasts)
    dump_csv(stage / "scores.csv", scores)
    dump_csv(stage / "agreement.csv", [dict(role=role, earlier=ag["earlier"], returned=ag["returned"],
             items=ag["items"], discussions=ag["discussions"], metric=metric, **values)
             for role, ag in agreement.items() for metric, values in ag["estimates"].items()])
    (stage / "metrics.json").write_bytes(base.encode(report))
    (stage / "summary.md").write_text(describe(report), encoding="utf-8")
    hashes = {str(f.relative_to(stage)): sha(f.read_bytes()) for f in stage.rglob("*") if f.is_file()}
    scripts = {p.name: sha(p.read_bytes()) for p in map(Path, (__file__, cross.__file__, stats.__file__, scoring.__file__))}
    (stage / "manifest.json").write_bytes(base.encode(dict(files=hashes, code=scripts)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create the approved immutable result once")
    args = parser.parse_args()
    if args.write:
        with base.new_folder(OUT) as stage:
            build(stage)
    else:
        with TemporaryDirectory() as tmp:
            stage = Path(tmp)
            build(stage)
            for path in stage.rglob("*"):
                if path.is_file():
                    audit.checked(OUT / path.relative_to(stage), sha(path.read_bytes()))
    print("已核验", OUT / "summary.md")
    print("结果清单 SHA-256", sha((OUT / "manifest.json").read_bytes()))


if __name__ == "__main__":
    main()
