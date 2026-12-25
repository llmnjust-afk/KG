"""Prepare a separate blind extension of the AfD holdout, then validate and score.

All new comparisons are exploratory. Only review_178.zip is a reviewer artifact.
This script never changes the original study or generates relevance judgments.
"""
from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import eval_afd_formal as formal
import run_afd_fallback_holdout as base
import score_afd_formal_pool as scoring
from audit_afd_endpoint_overlap import checked
from eval_afd_time_dev import digest
from freeze_afd_formal_labels import require, sha
from pre_review_afd_acl import controls

ROOT = formal.ROOT
SOURCE = base.PACKET
OUT = ROOT / "data/afd/acl_controls_v1"
SOURCE_METRICS = "33a44a859250a62963abd4d5eacfc5b64021ea70d877ac8bc4d8df897426b1a5"
NEW = {"M": "gate_midpoint", "V": "vote_then_lexical"}
ARMS = base.ARMS + tuple(NEW)
PAIRS = (("C", "M"), ("C", "V"), ("C", "A"), ("D", "C"))
TARGET = "review_pool_judged.csv"
BLANK = "review_pool.csv"
PUBLIC = ("README.md", "discussions.md", "discussions.html", BLANK, TARGET)
ARCHIVE = "review_178.zip"
EDIT = scoring.EDITABLE


def original():
    """Follow the original chain of input hashes before reading labels or votes."""
    eval_dir = SOURCE / "pooled_eval"
    stats = json.loads(checked(eval_dir / "metrics.json", SOURCE_METRICS))
    evidence = SOURCE / "evidence"
    meta = json.loads(checked(evidence / "manifest.json", stats["evidence_manifest_sha256"]))
    labels, frozen = base.frozen(SOURCE)
    require(meta["frozen_sha256"] == frozen, "Source label freeze changed")
    hashes = json.loads((SOURCE / "commitment.json").read_bytes())["sha256"]
    for name in ("coordinator/manifest.json", "coordinator/baselines.json", "discussions.md"):
        checked(SOURCE / name, hashes[name])
    plan = json.loads(checked(SOURCE / "coordinator/plan.json", stats["plan_sha256"]))
    cfg = formal.Config(json.loads(checked(base.CONFIG, plan["input_sha256"][str(base.CONFIG.relative_to(ROOT))])))
    require(digest(ROOT / base.sample.RAW) == plan["input_sha256"][base.sample.RAW], "Corpus changed")
    manifest = json.loads((SOURCE / "coordinator/manifest.json").read_bytes())
    loaded = base.load_events(SOURCE, manifest)
    loaded["labels"] = labels
    cases = json.loads((SOURCE / "coordinator/baselines.json").read_bytes())

    def read(name):
        return checked(evidence / name, meta["hashes"][name])

    loaded["prior_reading"] = blocks(read("review/discussions.md").decode("utf-8"))
    neural = json.loads(read("bge.json"))["rankings"]
    setting = base.ranking_setting(cases, labels, neural)
    old_bytes = checked(eval_dir / "judgments_snapshot.csv", stats["judgments_sha256"])
    old = scoring.checked_judgments(read("review/review_pool.csv"), old_bytes)
    require(set(old) == setting["pool"] and len(old) == 668 and len(labels) == 57, "Source pool changed")
    return loaded, cases, cfg, setting, old, old_bytes


def expand(loaded, cases, cfg, setting):
    """Reconstruct the two pre-review controls, preserving all original rankings."""
    strata = {}
    extra = {k: set() for k in NEW}
    old = setting["pool"].copy()
    by_id = {}
    for item in loaded["sampling"]["selected"]:
        d = item["discussion_id"]
        if d not in setting["discussions"]:
            continue
        strata[d] = item["stratum"]
        rows = loaded["raw"][d]
        case = cases[d]
        ids = {str(r["id"]) for r in rows}
        require(ids == set(case["candidates"]) and len(ids) == len(rows), "Candidate set mismatch")
        binary = {str(r["id"]) for r in rows if r["meta"]["type"] == "vote"
                  and r["meta"].get("label") in {"delete", "keep"}}
        require(len(binary) == item["n_votes"], "Vote count mismatch")
        # controls() also checks every archived A and C list against the source.
        lists = controls(d, item, rows, binary, case, cfg)
        for method, key in NEW.items():
            rank = lists[key]
            require(len(set(rank)) == len(rank) == min(10, len(ids)) and set(rank) <= ids,
                    "Invalid proposed top ten")
            if method == "M" and not case["sustained"]:
                require(rank == case["C"], "Midpoint cannot change fallback")
            setting["rankings"][d, method] = rank
            setting["ranking_modes"][d, method] = (
                "bm25" if method == "M" and not case["sustained"] else key)
            extra[method].update((d, e) for e in rank if (d, e) not in old)
        by_id[d] = {m: setting["rankings"][d, m] for m in ARMS}
    fresh = extra["M"] | extra["V"]
    require(set(by_id) == setting["discussions"], "Incomplete controls")
    support = {m: (len(items), len({d for d, _ in items})) for m, items in extra.items()}
    require(support == {"M": (75, 25), "V": (141, 41)} and len(fresh) == 178
            and len({d for d, _ in fresh}) == 42, "Pre-review support changed")
    setting["pool"] = old | fresh
    require(len(setting["pool"]) == 846 and not (fresh & old), "Not a disjoint expansion")
    lock = dict(source_metrics_sha256=SOURCE_METRICS, study="acl_controls_v1", post_hoc=True,
                controls=NEW, support=support, rankings=by_id, strata=strata, original=len(old), added=len(fresh),
                overlap=len(extra["M"] & extra["V"]), arms=ARMS, contrasts=PAIRS,
                bootstrap=dict(unit="discussion", stratified=True, seed=13, draws=10000))
    return fresh, lock


def blocks(text):
    return {m[1]: m[0].rstrip() for m in re.finditer(
        r"(?ms)^## 讨论 (\d+)\n.*?(?=^## 讨论 \d+\n|\Z)", text)}


def blank_check(content, fresh):
    fields, rows = scoring.read_csv(content)
    require(fields == formal.REVIEW_FIELDS and set(scoring.index_rows(rows)) == fresh,
            "Wrong blind pool or columns")
    for row in rows:
        require(row["human_confirmation_status"] == "pending" and
                all(row[f] == "" for f in EDIT - {"human_confirmation_status"}),
                "Review fields must be blank")
    return rows


HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>补充发言评审 · 讨论原文</title><style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f8;color:#182a38;font:16px/1.65 system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:1rem}h1,h2,h3,p{margin:.6rem 0}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:.45rem}
a{color:#095676;text-underline-offset:.2rem}nav a,.jump a{background:#e3ecf1;border-radius:5px;
padding:.25rem .6rem;text-decoration:none}a:hover,a:focus{background:#cce3ed;text-decoration:underline}
section{background:white;border:1px solid #d2dce2;margin-top:2rem;padding:1rem;border-radius:.65rem}
article{padding:1rem 1.1rem;border-top:1px solid #d2dce2}h3{font-size:.94rem;color:#365369}
article.todo{border-left:5px solid #087554;background:#e8f6f0}strong{color:#08573f}
article:target{outline:3px solid #c56b1d;outline-offset:-2px}.jump{display:flex;gap:.4rem;flex-wrap:wrap}
p{white-space:pre-wrap;overflow-wrap:anywhere}section>p{margin-bottom:1rem}small{font-size:.88rem}
</style><main id="index"><h1>补充发言评审 · 讨论原文</h1>"""


def offline(pages, rows, raw):
    """Render the same source as the original guide, with no remote or active content."""
    order = {(r["discussion_id"], r["event_id"]): i for i, r in enumerate(rows, 1)}
    counts = Counter(d for d, _ in order)
    require(set(pages) == set(counts), "Reading and review discussions differ")
    page = [HEADER, f"<p>{len(counts)} 场讨论，共 {len(rows)} 条待评。绿色标有“待评”的发言对应填写表，"
            "序号按表格原始顺序排列。请按发言 ID 核对，结合整场原文判断。在 CSV 中填写并保存。</p><nav>"]
    for d in pages:
        page.append(f'<a href="#d{d}">{d} · {counts[d]} 条</a>')
    page.append("</nav>")
    marked = []
    for d, block in pages.items():
        header, *parts = re.split(r"(?m)^\*\*(\d+) · ([^\n]+?)\*\*$", block)
        require(parts[::3] == [str(r["id"]) for r in sorted(raw[d], key=lambda r: (r["timestamp"], str(r["id"])))],
                f"Reading order or source changed in {d}")
        intro = header.split("\n", 1)[1].strip().replace(chr(96), "")
        page += [f'<section id="d{d}"><a href="#index">返回目录</a><h2>讨论 {d}</h2>',
                 f'<p>{escape(intro)}</p><div class="jump">']
        for eid in parts[::3]:
            if (d, eid) in order:
                page.append(f'<a href="#u{d}-{eid}">待评 {order[d, eid]} · {eid}</a>')
        page.append("</div>")
        for eid, meta, content in zip(parts[::3], parts[1::3], parts[2::3]):
            mark = ""
            if (d, eid) in order:
                marked.append(order[d, eid])
                mark = f"<strong>待评 {order[d, eid]}　</strong>"
            style = ' class="todo"' if mark else ""
            body = re.sub(r"(?m)^> ?", "", content.strip())
            page.append(f'<article id="u{d}-{eid}"{style}><h3>{mark}{eid} · {escape(meta)}</h3>'
                        f'<p lang="en">{escape(body)}</p><small><a href="#d{d}">本场目标与目录</a></small></article>')
        page.append("</section>")
    require(marked == list(range(1, len(order) + 1)), "Missing or shuffled review markers")
    return "\n".join([*page, "</main></html>", ""])


def reference(stage, loaded, fresh, lock):
    formal.create_review(stage, fresh, loaded)
    review = stage / "review"
    blank = (review / BLANK).read_bytes()
    rows = blank_check(blank, fresh)
    require((review / TARGET).read_bytes() == blank, "Nonempty review sheet")
    guide = review / "README.md"
    text = guide.read_text(encoding="utf-8").split("完成全部 ")[0].rstrip()
    text = text.replace("正式证据池评审指南", "补充发言人工评审指南").replace(
        "两种实验设置及全部比较方法的候选已去重混合，跨设置同一发言只判断一次。", "本批候选已去重，各发言只判断一次。")
    text += """

## 阅读与交回

解压后可在浏览器离线打开 [discussions.html](discussions.html)。点击讨论编号，再点击待评发言 ID 即可跳转。
页面序号按原表顺序排列。请按 discussion_id 和 event_id 核对对应关系，结合整场原文判断。网页不保存评分。

用表格软件时，请按 UTF-8 导入，所有列设为文本，保留时间、正文、换行和引号。只填写最后六列。
等级 1 或 2 需填 before、after、transition 或 context，每行都需要填判断依据。
请使用实际人工核验者的编号和核验日期。全部人工复核完成后，只交回填好的 review_pool_judged.csv。
"""
    guide.write_text(text, encoding="utf-8")
    pages = blocks((review / "discussions.md").read_text(encoding="utf-8"))
    require(all(loaded["prior_reading"][k] == v for k, v in pages.items()), "Changed discussion context")
    (review / "discussions.html").write_text(offline(pages, rows, loaded["raw"]), encoding="utf-8")
    (stage / "rankings.json").write_bytes(base.encode(lock))


def archive(stage):
    with ZipFile(stage / ARCHIVE, "x") as z:
        for name in PUBLIC:
            z.writestr(ZipInfo(name), (stage / "review" / name).read_bytes(), compress_type=ZIP_DEFLATED)


def verify_files(folder, ref):
    """Only the working submission may change. ZIP must always contain an empty copy."""
    with ZipFile(folder / ARCHIVE) as z:
        require(z.namelist() == list(PUBLIC) and z.testzip() is None, "Invalid reviewer archive")
        for name in PUBLIC:
            canonical = (ref / "review" / name).read_bytes()
            require(z.read(name) == canonical, f"Reviewer ZIP differs for {name}")
            if name != TARGET:
                checked(folder / "review" / name, sha(canonical))
    checked(folder / "rankings.json", digest(ref / "rankings.json"))
    files = ["rankings.json", ARCHIVE] + ["review/" + n for n in PUBLIC if n != TARGET]
    return {name: digest(folder / name) for name in files}


def prepare(folder, loaded, fresh, lock):
    with base.new_folder(folder) as stage:
        reference(stage, loaded, fresh, lock)
        archive(stage)
        hashes = verify_files(stage, stage)
        (stage / "manifest.json").write_bytes(base.encode(hashes))


def verify(folder, loaded, fresh, lock):
    with TemporaryDirectory() as tmp:
        ref = Path(tmp)
        reference(ref, loaded, fresh, lock)
        hashes = verify_files(folder, ref)
        require(hashes == json.loads((folder / "manifest.json").read_bytes()), "Changed release manifest")
        return (ref / "review" / BLANK).read_bytes()


def submission(blank, judged):
    fields, rows = scoring.read_csv(judged)
    require(fields == formal.REVIEW_FIELDS, "请保留原始 11 列及列序。")
    pending = sum(r["human_confirmation_status"] != "confirmed" for r in rows)
    require(not pending, f"有 {pending} 条尚未标记为人工确认。请逐条复核后再评分。")
    return scoring.checked_judgments(blank, judged)


METRICS = ("ndcg_at_10", "direct_precision_at_10", "before_after_coverage_at_10")


def evaluate(setting, lock, old, added):
    require(not (old.keys() & added.keys()), "Prior judgments must not be replaced")
    judgments = {**old, **added}
    require(judgments.keys() == setting["pool"], "Incomplete expanded pool")
    rows = scoring.score_setting(setting, judgments, ARMS)
    lookup = {(r["discussion_id"], r["method"]): r for r in rows}
    paired = {}
    for x, y in PAIRS:
        paired[x + "-" + y] = {}
        for metric in METRICS:
            delta = {}
            for d in setting["discussions"]:
                a, b = lookup[d, x][metric], lookup[d, y][metric]
                require((a is None) == (b is None), "Unpaired eligibility")
                if a is not None:
                    delta[d] = a - b
            params = lock["bootstrap"]
            paired[x + "-" + y][metric] = scoring.paired_stratified_bootstrap(
                delta, lock["strata"], seed=params["seed"], draws=params["draws"])
    report = dict(n=len(setting["discussions"]), pool=len(judgments), prior=len(old), added=len(added),
                  post_hoc=True, scores=scoring.aggregate(rows, ARMS), comparisons=paired)
    return rows, report


def summary(report):
    def fmt(v):
        return "不可估计" if v is None else f"{v:.4f}"

    output = ["# AfD 补充对照（事后分析）", "",
              f"共 {report['n']} 场。原 {report['prior']} 条和新增 {report['added']} 条组成 "
              f"{report['pool']} 条共同池。五组在同一池内重新计算理想排名，禁止直接与原池的 nDCG 相减。", "",
              "A、C、D 沿用原前十。M 保留 C 的时间返回条件和回退，只将返回的时刻替换成整场时间中点。"
              "V 在全场将带删留票标签的发言排在前面，各组内按 BM25 排序。", "",
              "| 方法 | nDCG@10 | 直接证据精度@10 | 双阶段覆盖@10 |",
              "|---|---:|---:|---:|"]
    for method in ARMS:
        cells = [fmt(report["scores"][method][k]["mean"]) for k in METRICS]
        output.append("| " + " | ".join([method, *cells]) + " |")
    output += ["", "区间按讨论分层配对重采样，未校正多重比较。后两项比较仅供核对扩池影响。", "",
               "| 差值 | nDCG@10 | 配对 95% 区间 | 有效场次 |", "|---|---:|---:|---:|"]
    for label, table in report["comparisons"].items():
        v = table["ndcg_at_10"]
        output.append(f"| {label} | {fmt(v['mean_difference'])} | "
                      f"[{fmt(v['ci_95_lower'])}, {fmt(v['ci_95_upper'])}] | {v['discussions']} |")
    return "\n".join(output) + "\n"


def score(folder, setting, lock, old, old_bytes, added, judged):
    rows, report = evaluate(setting, lock, old, added)
    with base.new_folder(folder / "pooled_eval") as out:
        (out / "supplement_snapshot.csv").write_bytes(judged)
        combined = scoring.read_csv(old_bytes)[1] + scoring.read_csv(judged)[1]
        formal.write_csv(out / "judgments_snapshot.csv", formal.REVIEW_FIELDS, combined)
        formal.write_csv(out / "per_discussion.csv", list(rows[0]), rows)
        report.update(source_metrics_sha256=lock["source_metrics_sha256"], original_sha256=sha(old_bytes),
                      supplement_sha256=sha(judged), judgments_sha256=digest(out / "judgments_snapshot.csv"),
                      rankings_sha256=digest(folder / "rankings.json"), bootstrap=lock["bootstrap"])
        (out / "metrics.json").write_bytes(base.encode(report))
        (out / "summary.md").write_text(summary(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "check", "score"))
    parser.add_argument("--judged", type=Path, help="另存的人工填写表，仅用于 check 或 score")
    args = parser.parse_args()
    if args.judged and args.action not in ("check", "score"):
        parser.error("--judged 仅用于 check 或 score。")
    try:
        loaded, cases, cfg, setting, old, old_bytes = original()
        fresh, lock = expand(loaded, cases, cfg, setting)
        if args.action == "prepare":
            prepare(OUT, loaded, fresh, lock)
            print(f"已生成 42 场讨论的 178 条补评材料。仅向评审者提供 {OUT / ARCHIVE}")
            return
        blank = verify(OUT, loaded, fresh, lock)
        print("已重建排名，核对补评池及原始盲评包。原 668 条与新增 178 条无重叠。")
        if args.action == "verify":
            return
        judged = (args.judged or OUT / "review" / TARGET).read_bytes()
        added = submission(blank, judged)
        print(f"交回表 {len(added)} 条均标记为已人工确认，字段与来源校验通过。")
        if args.action == "score":
            score(OUT, setting, lock, old, old_bytes, added, judged)
            print(f"扩展池评分完成。报告见 {OUT / 'pooled_eval/summary.md'}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"未完成。{exc}\n")


if __name__ == "__main__":
    main()
