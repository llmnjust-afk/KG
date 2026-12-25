"""Issue and check two reciprocal AfD review packets. No changes to the original study."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import afd_cross_agreement as stats
import check_afd_acl_v3 as audit
import run_afd_acl_controls as ctl
from run_afd_acl_controls import base, formal, scoring, require, sha

OUT = audit.DATA / "acl_cross_review_v1"
PROTOCOL = audit.ROOT / "docs/AFD-CROSS-REVIEW-V1.md"
ISSUED = "2026-12-21"
ROLES = {"R1": "AssessorA", "R2": "AssessorB"}
CONTEXT = "47aaa11a406e016829f7e01672c0fa095d6c4db4a26e34c0e8f01b6acf96c4a6"
MANIFEST = "aca8bcc0d754ead56853cb057e2a909d75a117c50b0d5a8f383029d1a7b1b131"
BLANKS = {
    "R1": (audit.STUDY / "review/review_pool.csv",
           "628046a25b84705f8e8edd619791592a27441789a5de327bc09b0fce12a8364c"),
    "R2": (audit.PREVIOUS / "evidence/review/review_pool.csv",
           "bd799c435eab794dd6d6afc9aeb66341853539762fc7456f57389b3165eea941"),
}


@dataclass
class Study:
    entries: dict
    setting: dict
    lock: dict
    blanks: dict
    pages: dict
    raw: dict


def compact(rows):
    return {k: dict(grade=int(r[scoring.GRADE]), phase=r["phase"].strip()) for k, r in rows.items()}


def frozen_study():
    report, lock, entries = audit.approved()
    require(tuple(lock["arms"]) == ctl.ARMS and len(lock["rankings"]) == 57 and
            set(lock["rankings"]) == set(lock["strata"]), "Unexpected study scope")
    require(lock["bootstrap"] == dict(unit="discussion", stratified=True, draws=10000, seed=13),
            "Changed bootstrap design")
    rankings = {(d, m): items for d, by_method in lock["rankings"].items() for m, items in by_method.items()}
    require({(d, e) for (d, _), items in rankings.items() for e in items} == set(entries),
            "Ranking union differs from the approved pool")
    per = audit.csv_rows(audit.SCORED / "per_discussion.csv")
    setting = dict(discussions=set(lock["rankings"]), pool=set(entries), rankings=rankings,
                   ranking_modes={(r["discussion_id"], r["method"]): r["ranking_mode"] for r in per},
                   candidate_counts={r["discussion_id"]: int(r["candidate_count"]) for r in per})
    recalculated = scoring.score_setting(setting, compact(entries), ctl.ARMS)
    require([{k: str(v) if v is not None else "" for k, v in r.items()} for r in recalculated] == per,
            "Could not reproduce the approved per-discussion scores")
    blanks = {role: audit.checked(*paths) for role, paths in BLANKS.items()}
    snapshots = {"R1": audit.checked(audit.SCORED / "supplement_snapshot.csv", report["supplement_sha256"]),
                 "R2": audit.checked(audit.PREVIOUS / "pooled_eval/judgments_snapshot.csv", report["original_sha256"])}
    require({r["reviewer_id"] for r in entries.values()} == set(ROLES.values()), "Unexpected original reviewer")
    for role, reviewer in ROLES.items():
        other = {k: r for k, r in entries.items() if r["reviewer_id"] != reviewer}
        require(scoring.checked_judgments(blanks[role], snapshots[role]) == compact(other),
                f"{role} has a mismatch with the original sheet")
    pages = ctl.blocks(audit.checked(audit.PREVIOUS / "evidence/review/discussions.md", CONTEXT).decode())
    require(pages.keys() == setting["discussions"], "Missing reading material")
    manifest = json.loads(audit.checked(audit.PREVIOUS / "coordinator/manifest.json", MANIFEST))
    raw = base.load_events(audit.PREVIOUS, manifest)["raw"]
    return Study(entries, setting, lock, blanks, pages, raw)


def sheet_name(role):
    return f"review_pool_judged_{role}.csv"


def guide(role, discussions, items):
    return f"""# 发言证据评审指南 · {role}

本包有 {discussions} 场讨论，共 {items} 条待评发言。请独立完成，只交回填写后的 {sheet_name(role)}。

## 阅读和填写

1. 解压后离线打开 discussions.html。点击讨论编号，阅读已确认的方向、区间、理由和整场原文。绿色“待评”标记对应 CSV 中的行。用 discussion_id 和 event_id 核对，网页不保存答案。
2. 按 UTF-8 导入 CSV，所有列设为文本，保留时间、换行和引号。请勿改动前五列、列名和列序，勿增删候选。仅填写最后六列，保存为 UTF-8 CSV。
3. 只依据本包独立判断。请勿参照以往的评分表、他人意见或实验结果，勿与他人讨论或上传材料。若已接触过相关评分或结果，请私下告知协调人。材料仅供本次评审使用。

## 评分规则

| 字段 | 填写方式 |
|---|---|
| relevance_0_1_2 | 0 表示不支持解释目标变化。1 表示有帮助的背景、争点或有限线索。2 表示直接支持已确认目标的前阶段、后阶段或变化过程。 |
| phase | 0 分填 not_applicable。1 或 2 分按证据作用选 before 旧倾向、after 新倾向、transition 改票或对比等变化过程、context 辅助背景或反向意见。 |
| review_note | 每行简述理由。涉及条件、划线撤回、重复作者、旧轮记录、第三种处置等情况时请说明如何处理。 |
| reviewer_id | 填写协调人分配给你本人的实际评审者编号。 |
| reviewed_at | 填写本行实际人工复核日期，格式 YYYY-MM-DD。 |
| human_confirmation_status | 本人逐行核验后填 confirmed，尚未核验的行保留 pending。 |

请结合目标变化和不同参与者的发言判断。同一条目下的发言不一定是直接证据。较早的意见可能只起背景作用，末段反向意见也可能有帮助。按证据所支持的阶段判断，不能仅凭发言时间赋值。context 通常为 1 分，若给 2 分请说明直接支持的理由。

来源票型提示可辅助阅读。若只有 VOTE 占位符，须在理由中注明是否依赖票型提示。不要自行改写正文或补入原文没有的投票词。完成全部 {items} 条后，只把 CSV 交给协调人。
""".encode()


def packet(study, role):
    keys = {k for k, r in study.entries.items() if r["reviewer_id"] != ROLES[role]}
    rows = ctl.blank_check(study.blanks[role], keys)
    order = sorted({d for d, _ in keys}, key=lambda d: sha(f"cross-v1/{role}/{d}".encode()))
    position = {d: i for i, d in enumerate(order)}
    rows.sort(key=lambda r: (position[r["discussion_id"]], r["event_time_utc"], r["event_id"]))
    page = ctl.offline({d: study.pages[d] for d in order}, rows, study.raw)
    page = page.replace("补充发言评审 · 讨论原文", "发言评审 · 讨论原文")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=formal.REVIEW_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    blank = buf.getvalue().encode("utf-8-sig")
    require(ctl.blank_check(blank, keys) == rows, "Invalid serialized blank")
    files = {"README.md": guide(role, len(order), len(rows)), "discussions.html": page.encode(),
             sheet_name(role): blank}
    for body in files.values():
        require(not any(word.encode() in body for word in (*ROLES.values(), "补充发言评审", "nDCG@10")),
                "Unblinded packet")
    return files


def archive(files):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as z:
        for name, body in files.items():
            z.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)
    return buffer.getvalue()


def release(study, out, *, create=False):
    """Always reconstruct the packet allowlist and verify the exact files before accepting returns."""
    plan = dict(issued=ISSUED, original_metrics_sha256=audit.METRICS, reading_sha256=CONTEXT,
                original_ranking_sha256=sha(base.encode(study.lock)), bootstrap=study.lock["bootstrap"],
                protocol_sha256=sha(PROTOCOL.read_bytes()),
                analysis_sha256={Path(m.__file__).name: sha(Path(m.__file__).read_bytes())
                                 for m in (stats, scoring)},
                contrasts=stats.PAIRS, metric=stats.METRIC, packets={})
    sheets = {}
    for role, reviewer in ROLES.items():
        files = packet(study, role)
        path = out / f"for_{role}.zip"
        if create:
            with path.open("xb") as dest:
                dest.write(archive(files))
        content = path.read_bytes()
        with ZipFile(io.BytesIO(content)) as z:
            require(z.namelist() == list(files) and all(z.read(n) == v for n, v in files.items()),
                    f"评审包内容有变化 {path.name}")
        sheets[role] = files[sheet_name(role)]
        rows = scoring.read_csv(sheets[role])[1]
        plan["packets"][role] = dict(reviewer_id=reviewer, items=len(rows),
                                     discussions=len({r["discussion_id"] for r in rows}),
                                     archive_sha256=sha(content), members={n: sha(v) for n, v in files.items()})
    plan_data = base.encode(plan)
    if create:
        (out / "returns").mkdir(mode=0o700)
        (out / "protocol.md").write_bytes(PROTOCOL.read_bytes())
        (out / "plan.json").write_bytes(plan_data)
    audit.checked(out / "protocol.md", plan["protocol_sha256"])
    audit.checked(out / "plan.json", sha(plan_data))
    return sheets


def validate(role, blank, content):
    ratings = ctl.submission(blank, content)
    rows = scoring.index_rows(scoring.read_csv(content)[1])
    for key, row in rows.items():
        require(row["reviewer_id"] == ROLES[role], f"{role} {key} 评审者编号与分配不符，请核实实际人员。")
        require(row["reviewed_at"] >= ISSUED, f"{role} {key} 评审日期早于本次发包日期。")
    return rows, ratings


def complete(study, role, blank, content):
    new, ratings = validate(role, blank, content)
    old = {k: r for k, r in study.entries.items() if r["reviewer_id"] == ROLES[role]}
    require(old.keys().isdisjoint(new) and old.keys() | new.keys() == study.setting["pool"],
            f"{role} 重复或缺少评审。")
    return {**old, **new}, {**compact(old), **ratings}


def score(study, out, sheets, returns):
    require(returns.keys() == ROLES.keys(), "需收齐两份人工复评表后才能评分。")
    with base.new_folder(out / "paired_eval") as stage:
        ratings = {}
        for role in ROLES:
            rows, ratings[role] = complete(study, role, sheets[role], returns[role])
            (stage / f"{role}_submission_snapshot.csv").write_bytes(returns[role])
            formal.write_csv(stage / f"{role}_full.csv", formal.REVIEW_FIELDS, [rows[k] for k in sorted(rows)])
        a, b = ratings["R1"], ratings["R2"]
        report, per = stats.evaluate(study.setting, study.lock, a, b)
        report.update(plan_sha256=sha((out / "plan.json").read_bytes()),
                      returns_sha256={r: sha(v) for r, v in returns.items()},
                      reviewers=ROLES, post_hoc=True, before_reconciliation=True)
        formal.write_csv(stage / "per_discussion.csv", list(per[0]), per)
        fields = ["discussion_id", "event_id", "R1_grade", "R1_phase", "R2_grade", "R2_phase"]
        differences = [dict(zip(fields, [*k, a[k]["grade"], a[k]["phase"], b[k]["grade"], b[k]["phase"]]))
                       for k in sorted(a) if a[k] != b[k]]
        formal.write_csv(stage / "differences.csv", fields, differences)
        (stage / "metrics.json").write_bytes(base.encode(report))
        (stage / "summary.md").write_text(stats.summary(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "verify", "check", "score"])
    parser.add_argument("--role", choices=ROLES, help="仅检查一份回表，仅用于 check")
    parser.add_argument("--r1", type=Path, help="R1 回表路径")
    parser.add_argument("--r2", type=Path, help="R2 回表路径")
    args = parser.parse_args()
    if args.role and args.command != "check":
        parser.error("--role 仅用于 check")
    if (args.r1 or args.r2) and args.command not in {"check", "score"}:
        parser.error("回表路径仅用于 check 或 score")
    study = frozen_study()
    if args.command == "prepare":
        with base.new_folder(OUT) as stage:
            sheets = release(study, stage, create=True)
    else:
        sheets = release(study, OUT)
    for role, blank in sheets.items():
        print(f"{role} 由 {ROLES[role]} 评审 {len(scoring.read_csv(blank)[1])} 条，已核验 {OUT / ('for_' + role + '.zip')}")
    if args.command in {"prepare", "verify"}:
        print(f"方案 SHA-256 为 {sha((OUT / 'plan.json').read_bytes())}")
        return
    returns, missing = {}, []
    for role in ROLES:
        if args.role and role != args.role:
            continue
        path = getattr(args, role.lower()) or OUT / "returns" / sheet_name(role)
        if not path.is_file():
            missing.append(str(path))
            continue
        returns[role] = path.read_bytes()
        if args.command == "check":
            rows, _ = complete(study, role, sheets[role], returns[role])
            print(f"{role} 回表结构和确认字段合规，合计覆盖 {len(rows)} 条。文件 SHA-256 为 {sha(returns[role])}")
    require(not missing, "等待人工回表，尚缺以下文件\n" + "\n".join(missing))
    if args.command == "score":
        score(study, OUT, sheets, returns)
        print(f"已按两人各自判断复算，报告见 {OUT / 'paired_eval/summary.md'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(str(exc)) from exc
