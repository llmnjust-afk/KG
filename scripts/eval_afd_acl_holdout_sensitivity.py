"""Rescore only the approved AI variants of ACL holdout v1 on the locked rankings.

Run from the KG root using .venv/bin/python -B. --verify rebuilds in a
temporary directory and compares every file with the published result.
Neither branch writes to the human inputs, pooled_eval, or the study lock.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isclose
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import run_afd_acl_holdout as acl
from run_afd_acl_holdout import METRIC, ROLES, digest, encode, require, scoring

PACK = acl.PACKET
EV = PACK / "evidence"
IMPORT = EV / "human_import_v1"
AI = EV / "ai_recheck_v1"
HUMAN = PACK / "pooled_eval"
OUT = PACK / "ai_sensitivity_v1"
IMPORT_LOCK = "b2e2e911dabe73dc8f72454e25f5cb6887c0ee96facc75df87d9d307833027c9"
METRICS_LOCK = "448ea8f812740624ce6b709f58727d9c7cfec8ff6f4bb636fe094ea2e4fac49e"
D = "D_votes"
PRIMARY = "V-" + D
BOTH10 = "before_after_coverage_at_10"
NDCG = "ndcg_at_10"
MEASURES = (METRIC, BOTH10, NDCG)


def load(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    return scoring.read_csv(path.read_bytes())[1]


def export(folder, name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    acl.formal.write_csv(folder / name, fields, rows)


def key(row):
    return row["discussion_id"], row["event_id"]


def validate_inputs():
    plan, excluded = acl.inputs()
    acl.verify(PACK, plan, excluded)
    require(plan["primary"] == PRIMARY and plan["metric"] == METRIC, "Wrong study")
    require(digest(IMPORT / "sha256.json") == IMPORT_LOCK, "Changed import record")
    for name, expected in load(IMPORT / "sha256.json").items():
        acl.freeze.checked(IMPORT / name, expected)
    approval = load(IMPORT / "approval.json")
    acl.freeze.checked(AI / "manifest.json", approval["ai_manifest_sha256"])
    ai = load(AI / "manifest.json")
    for name, expected in ai["outputs_sha256"].items():
        acl.freeze.checked(AI / name, expected)
    # In the proposal snapshot the two review paths still held the raw returns.
    for name, expected in ai["inputs_sha256"].items():
        path = acl.ROOT / name
        if path.parent == EV / "review" and path.name.startswith("review_pool_judged_"):
            path = IMPORT / "original" / path.name
        acl.freeze.checked(path, expected)
    acl.freeze.checked(HUMAN / "metrics.json", METRICS_LOCK)
    official = load(HUMAN / "metrics.json")
    loaded, cases, frozen = acl.load_cohort(PACK)
    meta = load(EV / "manifest.json")
    require(frozen == meta["frozen_sha256"] == official["frozen_sha256"] == approval["frozen_sha256"]
            and official["plan_sha256"] == approval["plan_sha256"] == digest(acl.PLAN)
            and official["evidence_manifest_sha256"] == approval["evidence_manifest_sha256"]
            == digest(EV / "manifest.json"), "Study inputs changed")
    for name, expected in meta["hashes"].items():
        acl.freeze.checked(EV / name, expected)
    setting = acl.ranking_setting(loaded, cases, load(EV / "bge.json")["rankings"])
    require(acl.rankings_bytes(setting) == (EV / "rankings.json").read_bytes(), "Changed rankings")
    require(official["n"] == len(loaded["labels"]) == 55 and
            official["pool"] == len(setting["pool"]) == 976, "Different support")
    tables, submitted = acl.judgment_tables(EV, (EV / "review/review_pool.csv").read_bytes())
    for role, data in submitted.items():
        name = f"review_pool_judged_{role}.csv"
        original = (IMPORT / "original" / name).read_bytes()
        require(acl.sha(data) == official["judgments_sha256"][role] == approval["official_sha256"][role]
                and data == (HUMAN / f"judgments_{role}.csv").read_bytes()
                == (IMPORT / "normalized" / name).read_bytes()
                == original.replace(b",2026/12/22,confirmed", b",2026-12-22,confirmed"), "Date-only check failed")
    return plan, loaded, setting, official, tables


def variants(out, tables):
    proposals = csv_rows(AI / "recommendations.csv")
    require(len(proposals) == 44 and len(set(map(key, proposals))) == 34 and
            len({p["discussion_id"] for p in proposals}) == 25, "Unexpected proposal scope")
    revisions, counts = {}, {}
    for role in ROLES:
        items = [p for p in proposals if p["轮次"] == role]
        require(items == csv_rows(AI / f"recheck_{role}_AI.csv"), "Role proposals mismatch")
        edits = {key(p): p for p in items}
        require(len(items) == len(edits) and edits.keys() <= tables[role].keys(), "Bad proposal keys")
        revised, rows = {}, []
        tally = Counter()
        human = csv_rows(HUMAN / f"judgments_{role}.csv")
        for n, row in enumerate(human, 2):
            k = key(row)
            old = tables[role][k]
            g, phase, note = old["grade"], old["phase"], row["review_note"]
            p = edits.get(k)
            action = "未列入复核"
            if p is not None:
                require(int(p["原表记录号"]) == n and p["原评审者编号"] == row["reviewer_id"]
                        and p["发言人"] == row["participant_id"]
                        and (int(p["原等级"]), p["原阶段"], p["原备注"]) == (g, phase, note), "Stale proposal")
                g, phase, note = int(p["建议等级"]), p["建议阶段"], p["建议英文备注"]
                require(g in {0, 1, 2} and bool(note.strip()) and
                        (phase in scoring.PHASES if g else phase == "not_applicable"), "Invalid proposal")
                changes = (g != old["grade"], phase != old["phase"], note != row["review_note"])
                action = {(True, True, True): "等级和阶段", (True, False, True): "仅改等级",
                          (False, False, True): "仅改备注", (False, False, False): "维持原判和备注"}.get(changes)
                require(action == p["AI建议变动"], "Mismatched action")
                tally[action] += 1
            revised[k] = {"grade": g, "phase": phase}
            # A derived dataset has no human confirmation column or reviewer signature.
            rows.append(dict(role=role, source_record=n, discussion_id=k[0], event_id=k[1],
                             grade=g, phase=phase, note=note, action=action,
                             version="AI_sensitivity_only"))
        require(revised.keys() == tables[role].keys() and
                tally == load(AI / "manifest.json")["by_role"][role]["proposals"], "Wrong edit set")
        counts[role] = dict(tally)
        export(out, f"derived_{role}.csv", rows)
        revisions[role] = revised
    export(out, "decisions.csv", proposals)
    return revisions, counts


def by_discussion(rows):
    values = {(r["discussion_id"], r["method"]): r for r in rows}
    for row in rows:
        if row["method"] == "V":
            values[row["discussion_id"], "U"] = {m: row["uniform_" + m] for m in MEASURES}
    return values


def analyze(out, plan, loaded, setting, official, tables, derived, counts):
    strata = {row["discussion_id"]: row["stratum"] for row in loaded["sampling"]["selected"]}
    ids = sorted(loaded["labels"])
    summary = dict(edition=plan["edition"], purpose="AI-assisted sensitivity only",
                   plan_sha256=official["plan_sha256"], frozen_sha256=official["frozen_sha256"],
                   judgments_sha256=official["judgments_sha256"], rankings_sha256=digest(EV / "rankings.json"),
                   n=len(ids), pool=official["pool"], primary=PRIMARY, metric=METRIC, decisions=counts)
    cases, contrasts = [], []
    for role in ROLES:
        original, orig_rows = acl.evaluate(loaded, setting, tables[role], plan)
        require(acl.encode(original) == acl.encode(official[role]), f"Official metrics mismatch for {role}")
        source_rows = csv_rows(HUMAN / f"per_discussion_{role}.csv")
        require(len(source_rows) == len(orig_rows) and all(
            all(src[k] == ("" if row.get(k) is None else str(row[k])) for k in src)
            for row, src in zip(orig_rows, source_rows)), "Official per-discussion mismatch")
        revised, new_rows = acl.evaluate(loaded, setting, derived[role], plan)
        export(out, f"per_discussion_{role}.csv", new_rows)
        base, alt = by_discussion(orig_rows), by_discussion(new_rows)
        impact = {}
        for d in ids:
            def val(table, method):
                return int(table[d, method][METRIC])
            v, b, va, ba = val(base, "V"), val(base, D), val(alt, "V"), val(alt, D)
            touched = {eid for did, eid in tables[role] if did == d and
                       tables[role][did, eid] != derived[role][did, eid]}
            def overlap(method):
                return " ".join(eid for eid in setting["rankings"][d, method][:5] if eid in touched)
            cases.append(dict(role=role, discussion_id=d, stratum=strata[d], direction=loaded["labels"][d]["direction"],
                              human_V=v, human_D_votes=b, human_gap=v-b, revised_V=va, revised_D_votes=ba,
                              revised_gap=va-ba, change_in_gap=(va-ba)-(v-b), edited_grades=len(touched),
                              V_top5_edited_ids=overlap("V"), D_votes_top5_edited_ids=overlap(D)))
        for pair, results in original["comparisons"].items():
            left, right = pair.split("-")
            impact[pair] = {}
            for m, raw in results.items():
                diffs = {}
                for d in ids:
                    a, b, x, y = (table[d, arm][m] for table in (base, alt) for arm in (left, right))
                    require(len({v is None for v in (a, b, x, y)}) == 1, "Different metric support")
                    if a is not None:
                        diffs[d] = (x - y) - (a - b)
                shift = scoring.paired_stratified_bootstrap(
                    diffs, strata, seed=plan["bootstrap_seed"], draws=plan["bootstrap_draws"])
                new = revised["comparisons"][pair][m]
                require(isclose(shift["mean_difference"], new["mean_difference"] - raw["mean_difference"],
                                abs_tol=1e-12), "Unpaired difference")
                shift["nonzero_discussions"] = sum(abs(x) > 1e-12 for x in diffs.values())
                impact[pair][m] = shift
                contrasts.append(dict(role=role, contrast=pair, metric=m, n=len(diffs),
                                      human=raw["mean_difference"], human_lo=raw["ci_95_lower"], human_hi=raw["ci_95_upper"],
                                      revised=new["mean_difference"], revised_lo=new["ci_95_lower"], revised_hi=new["ci_95_upper"],
                                      change=shift["mean_difference"], change_lo=shift["ci_95_lower"],
                                      change_hi=shift["ci_95_upper"], modified_discussions=shift["nonzero_discussions"]))
        subset = [row for row in cases if row["role"] == role]
        changed = [row for row in subset if row["change_in_gap"]]
        summary[role] = dict(human=original, revised=revised, revised_minus_human=impact,
                             changed_gap_ids=[row["discussion_id"] for row in changed],
                             changed_V=sum(row["human_V"] != row["revised_V"] for row in subset),
                             changed_D_votes=sum(row["human_D_votes"] != row["revised_D_votes"] for row in subset))
    export(out, "both5_changes.csv", cases)
    export(out, "contrasts.csv", contrasts)
    (out / "metrics.json").write_bytes(acl.encode(summary))
    return summary


def report(out, results):
    lines = [
        "# ACL 独立验证集的标注敏感性分析", "",
        "本次用相同的 55 场可定位讨论、每轮 976 条候选和相同的排名，比较首次人工表与 AI 建议修订版。"
        "预定的主比较为人工 R1 的 V 减 D′，R2 用于稳健性检验。D′ 在程序中记作 D_votes。",
        "两轮修订均来自同一次 AI 复核。修订版用于检查结论是否依赖标注选择，不作为独立人工评审或追加的确证实验。", "",
        "## Both@5 主比较", "",
        "成功表示前五条中同时出现等级为 2 的 before 和 after。差值和区间使用百分点。", "",
        "| 轮次及版本 | V | D′ | V − D′ | 配对 95% 区间 | 胜 / 负 / 平 | 双侧精确 p |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in ROLES:
        for version, label in (("human", "原始人工"), ("revised", "AI 修订")):
            scores = results[r][version]
            c = scores["comparisons"][PRIMARY][METRIC]
            v, b = (scores["scores"][arm][METRIC]["mean"] for arm in ("V", D))
            lines.append(f"| {r} {label} | {round(v*55)}/55 ({v:.2%}) | {round(b*55)}/55 ({b:.2%}) "
                         f"| {c['mean_difference']*100:+.2f} | [{100*c['ci_95_lower']:+.2f}, {100*c['ci_95_upper']:+.2f}] "
                         f"| {c['wins']} / {c['losses']} / {c['ties']} | {c['exact_p']:.4f} |")
    lines += ["", "## 哪些结果随标注变化", ""]
    for r in ROLES:
        row = results[r]
        x = row["revised_minus_human"][PRIMARY][METRIC]
        changed = "、".join(row["changed_gap_ids"]) or "无"
        lines.append(f"- {r} 有 {row['changed_V']} 场 V 的覆盖判断变化，{row['changed_D_votes']} 场 D′ 的覆盖判断变化。"
                     f"修订后 V − D′ 的差值变化 {100*x['mean_difference']:+.2f} 个百分点，"
                     f"配对 95% 区间为 [{100*x['ci_95_lower']:+.2f}, {100*x['ci_95_upper']:+.2f}]。"
                     f"逐场差值有变化的讨论为 {changed}。")
    lines += ["", "主比较的实际价值参考为提高 5 个百分点。区间覆盖零时，不能据此认定两个方法等效。",
              "", "## 辅助比较", "",
              "U 表示在全场先按是否有明确删留票分组，再在组内均匀随机排序的期望值。Both@10 用百分点，nDCG@10 用原始分数。",
              "", "| 轮次及版本 | V − D′ Both@10 | V − D′ nDCG@10 | V − U Both@5 | V − U Both@10 | V − U nDCG@10 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in ROLES:
        for ver, name in (("human", "原始人工"), ("revised", "AI 修订")):
            comp = results[r][ver]["comparisons"]
            vals = []
            for pair, metric in ((PRIMARY, BOTH10), (PRIMARY, NDCG), ("V-U", METRIC), ("V-U", BOTH10), ("V-U", NDCG)):
                effect = comp[pair][metric]["mean_difference"]
                vals.append(f"{effect:+.4f}" if metric == NDCG else f"{100*effect:+.2f}")
            lines.append(f"| {r} {name} | " + " | ".join(vals) + " |")
    lines += ["", "## 计算与复现", "",
              "- 人工表只规范了日期。评分脚本已在冻结数据上复算并比对两轮全部正式指标和逐场分数。",
              "- 复核覆盖 34 条不同发言的 44 项判断，35 项修改等级，其中 34 项也修改阶段。另有 8 项仅修改备注，1 项全部保留。备注不进入计分。",
              "- 按原抽样层以整场为单位配对重抽 10,000 次，种子为 13。变化量先按场计算修订前后的方法差值之差，再分层重抽。精确 p 使用双侧 McNemar 检验。辅助分析不作独立确证。",
              "- [原始评分](../pooled_eval/summary.md) · [复核理由](../evidence/ai_recheck_v1/REPORT.md) · [44 项决定](decisions.csv) · [逐场覆盖变化](both5_changes.csv) · [全部比较和区间](contrasts.csv) · [完整指标](metrics.json)",
              "- 在项目根目录用 `.venv/bin/python -B scripts/eval_afd_acl_holdout_sensitivity.py --verify` 可在临时目录复算核对。"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def hashes(folder):
    return {f.name: digest(f) for f in folder.iterdir() if f.is_file()}


def build(out):
    before = hashes(HUMAN)
    plan, loaded, setting, official, tables = validate_inputs()
    versions, counts = variants(out, tables)
    results = analyze(out, plan, loaded, setting, official, tables, versions, counts)
    report(out, results)
    require(before == hashes(HUMAN) and all(digest(EV / "review" / f"review_pool_judged_{r}.csv")
            == official["judgments_sha256"][r] for r in ROLES), "Human data changed")
    manifest = dict(purpose="sensitivity_only", script_sha256=digest(Path(__file__)),
                    import_lock=IMPORT_LOCK, official_sha256=before, outputs_sha256=hashes(out),
                    recommendations_sha256=digest(AI / "recommendations.csv"), study_lock=digest(acl.PLAN))
    (out / "manifest.json").write_bytes(acl.encode(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.verify:
        with TemporaryDirectory() as temp:
            build(Path(temp))
            require(hashes(OUT) == hashes(Path(temp)), "Published results differ from replay")
        print("复算一致，未更改已有结果。")
    else:
        with acl.new_folder(OUT) as stage:
            build(stage)
        print(f"敏感性分析完成。报告见 {OUT}/summary.md")


if __name__ == "__main__":
    main()
