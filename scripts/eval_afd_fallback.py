"""Exploratory AfD predicted-time 2x2 comparison, using cached BGE/BM25 rankings.

Run with no arguments to create a new run. If any top-10 entries lack confirmed
judgments, complete only the supplemental review and resume with --score DIR.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory, mkdtemp

import eval_afd_formal as formal
import score_afd_formal_pool as scoring
import score_afd_neural_pool as neural
from freeze_afd_formal_labels import require, sha
from kgor.afd_detection import compare_scans
from kgor.schema import Observation, format_time, parse_time

ROOT = formal.ROOT
SOURCE = ROOT / "cache/afd_neural.9apfhx/results"
LABELS = ROOT / "data/afd/formal_test_v1/frozen_labels_v1"
RAW = ROOT / "raw/wiki-articles-for-deletion-corpus/utterances.jsonl"
SOURCE_SHA = "842e5791e85b5f708e0296f07ac2d55e5913cc22e0afad7bed2a31259c6e4ce5"
JUDGED_SHA = "05347d8166cf255c5cd27d13860a376db9a1d7483a4938988f6c21716663eff2"
TIME_LOCK = "6cc65918c1c09f537b3031ff04a2625e71172d0d53176af9d5c7b1234aea638f"
BGE = "bge_reranker_v2_m3"
ARMS = {"A": "原 CUSUM + BM25", "B": "原 CUSUM + BGE",
        "C": "持续版 + BM25", "D": "持续版 + BGE"}
METHODS = (*ARMS, "bm25", BGE)
CONTRASTS = (("B", "A"), ("D", "C"), ("C", "A"), ("D", "B"), ("B", BGE), ("D", BGE))


def checked(path, digest):
    data = path.read_bytes()
    require(sha(data) == digest, f"File changed: {path}")
    return data


def source_inputs():
    manifest = json.loads(checked(SOURCE / "manifest.json", SOURCE_SHA))
    hashes = manifest["output_sha256"]
    for key, digest in hashes.items():
        if key.startswith("code/") and key.endswith(".py"):
            checked(ROOT / key[5:], digest)
    locked = json.loads(checked(ROOT / "docs/AFD-TIME-HOLDOUT-V2-LOCK.json", TIME_LOCK))
    for name in ("src/kgor/afd_detection.py", "src/kgor/afd_permutation.py"):
        checked(ROOT / name, locked["input_sha256"][name])

    def read(key):
        return checked(SOURCE / key, hashes[key])

    previous = checked(SOURCE / "pooled_eval/judgments_snapshot.csv", JUDGED_SHA)
    judgments = scoring.checked_judgments(read("review/review_pool.csv"), previous)
    ids = manifest["ranking_discussion_ids"]
    require(len(set(ids)) == len(ids) == 122 and len(judgments) == 2334, "Unexpected source cohort")
    columns = {k: read(f"predicted_time/{k}.csv") for k in ("rankings", "cohort", "review_pool", "candidates")}
    setting = scoring.checked_setting(columns["candidates"], columns["rankings"], columns["review_pool"],
                                      judgments, neural.METHODS, set(ids))
    neural.checked_neural_invariants("predicted_time", setting, columns["cohort"])
    cohorts = scoring.read_csv(columns["cohort"])[1]
    require([r["discussion_id"] for r in cohorts] == ids, "Wrong discussion order")
    require(all(not r["masked_endpoint_ids"] and (not r["reference_time"]) ==
                (r["tergra_bm25_fallback"] == "True") for r in cohorts), "Wrong masking or fallback flag")
    candidates = defaultdict(dict)
    for r in scoring.read_csv(columns["candidates"])[1]:
        candidates[r["discussion_id"]][r["event_id"]] = r["event_time_utc"]
    costs = {r["discussion_id"]: r for r in json.loads(read("neural_diagnostics.json"))
             if r["setting"] == "predicted_time" and r["model_key"] == BGE}
    require(set(costs) == set(ids) and all(set(costs[d]["candidate_event_ids"]) == set(candidates[d])
                                          for d in ids), "BGE candidate support changed")
    return dict(manifest=manifest, judgments=judgments, setting=setting, cohorts=cohorts,
                candidates=candidates, costs=costs, config=json.loads(read("effective_config.json")))


def sustained_time(did, raw):
    # Preserve speaker identity exactly as in prepare_afd_time_holdout.predict.
    votes = []
    for row in sorted(raw, key=lambda r: (r["timestamp"], str(r["id"]))):
        require(str(row["conversation_id"]) == did, "Foreign event")
        meta = row["meta"]
        if meta["type"] == "vote" and meta.get("label") in formal.VOTE_TO_STANCE:
            eid, t = str(row["id"]), parse_time(row["timestamp"])
            votes.append(Observation(eid, row.get("speaker") or "anon", "community", did,
                                     formal.VOTE_TO_STANCE[meta["label"]], t, t, [eid]))
    return compare_scans(votes, rng=None)["cusum_m2_sustained"].time


def anchored(corpus, query, cfg, reference):
    graph = formal.build_graph(corpus, chain_gap_days=float(cfg.require("graph.chain_gap_days")))
    model = formal.AnchoredTERGRA(cfg, graph, reference)
    require({e.event_id for e in model.candidates(query)} == {e.event_id for e in corpus.events},
            "TERGRA candidate mismatch")
    ranked = model.predict(corpus, query).attribution
    require(all(math.isfinite(v.score) for v in ranked), "Nonfinite TERGRA score")
    return [v.event_id for v in ranked]


def routes(did, old_time, new_time, active, cached):
    """A fallback substitution can change only discussions without a timestamp."""
    bm25, bge, prior = (cached[did, m] for m in ("bm25", BGE, "tergra"))
    require(bool(new_time) == bool(active), "Inconsistent sustained anchor")
    require(old_time or prior == bm25, "Invalid original fallback")
    if old_time and old_time == new_time:
        require(prior == active, "Identical anchors must produce identical rankings")
    return {"A": prior, "B": prior if old_time else bge,
            "C": active if new_time else bm25, "D": active if new_time else bge}


def build_cases(source, loaded, *, check_only=False):
    require(sha(loaded["freeze_bytes"]) == source["manifest"]["frozen_labels_manifest_sha256"]
            and loaded["cfg"].to_dict() == source["config"], "Frozen labels or TERGRA config changed")
    titles = {r["discussion_id"]: r["article_title"] for r in loaded["sampling"]["selected"]}
    cohort = source["cohorts"]
    if check_only:
        cohort = [next(r for r in cohort if bool(r["reference_time"]) == flag) for flag in (True, False)]
    cases = []
    for row in cohort:
        did = row["discussion_id"]
        raw = loaded["raw"][did]
        corpus, query = formal.build_corpus(did, titles[did], raw)
        require({e.event_id: format_time(e.event_time) for e in corpus.events} == source["candidates"][did],
                f"{did}: different candidates")
        stamp = sustained_time(did, raw)
        active = anchored(corpus, query, loaded["cfg"], stamp) if stamp else []
        old = row["reference_time"]
        if check_only and old:
            require(anchored(corpus, query, loaded["cfg"], parse_time(old)) ==
                    source["setting"]["rankings"][did, "tergra"], "Archived anchor replay mismatch")
        current = format_time(stamp) if stamp else ""
        arms = routes(did, old, current, active, source["setting"]["rankings"])
        cases.append({"discussion_id": did, "cusum_utc": old, "sustained_utc": current, "top10": arms})
    return cases


def expanded(source, cases):
    """Keep the old predicted-time pool and add exactly the new top-10 events."""
    base = source["setting"]
    lookup = {r["discussion_id"]: r["reference_time"] for r in source["cohorts"]}
    discussions = {r["discussion_id"] for r in cases}
    require(len(discussions) == len(cases) and discussions <= base["discussions"],
            "Duplicate or foreign discussion")
    rankings, modes = {}, {}
    pool = {key for key in base["pool"] if key[0] in discussions}
    for row in cases:
        did = row["discussion_id"]
        old, new = row["cusum_utc"], row["sustained_utc"]
        require(old == lookup[did], "Original CUSUM changed")
        candidates = source["candidates"][did]
        require(not new or new in candidates.values(), "Foreign anchor")
        active = row["top10"]["C"] if new else []
        require(routes(did, old, new, active, base["rankings"]) == row["top10"], "Changed arm")
        for arm, ids in row["top10"].items():
            require(len(set(ids)) == len(ids) == min(10, len(candidates)) and set(ids) <= candidates.keys(),
                    f"{did}/{arm}: missing, duplicate or foreign rank")
            rankings[did, arm] = ids
            returned = old if arm in ("A", "B") else new
            modes[did, arm] = "tergra" if returned else ("bm25" if arm in ("A", "C") else BGE)
            pool.update((did, eid) for eid in ids)
        for method in ("bm25", BGE):
            rankings[did, method] = base["rankings"][did, method]
            modes[did, method] = method
    return dict(discussions=discussions, candidate_counts=base["candidate_counts"],
                rankings=rankings, ranking_modes=modes, pool=pool)


def evaluate(source, setting, judgments):
    require(setting["pool"] <= judgments.keys(), "Missing relevance judgments")
    rows = scoring.score_setting(setting, judgments, METHODS)
    scores = scoring.aggregate(rows, METHODS)
    index = {(r["discussion_id"], r["method"]): r for r in rows}
    discussions = sorted(setting["discussions"])
    manifest = source["manifest"]
    deltas = {}
    for left, right in CONTRASTS:
        metrics = {}
        for metric in ("ndcg_at_10", "direct_precision_at_10", "before_after_coverage_at_10"):
            differences = {}
            for d in discussions:
                a, b = index[d, left][metric], index[d, right][metric]
                require((a is None) == (b is None), "Unpaired metric eligibility")
                if a is not None:
                    differences[d] = a - b
            metrics[metric] = scoring.paired_stratified_bootstrap(
                differences, manifest["strata"], seed=int(manifest["seed"]), draws=10000)
        deltas[f"{left}_minus_{right}"] = metrics
    usage = {}
    for method in METHODS:
        active = [d for d in discussions if index[d, method]["ranking_mode"] == BGE]
        usage[method] = {
            "fallback_discussions": sum(index[d, method]["ranking_mode"] != "tergra" for d in discussions)
                                    if method in ARMS else None,
            "bge_discussions": len(active),
            "archived_bge_inference_seconds": sum(source["costs"][d]["inference_seconds"] for d in active),
        }
    return {"analysis": "exploratory_predicted_time_fallback", "discussions": len(discussions),
            "pool_size": len(setting["pool"]), "new_judgments": len(setting["pool"] - source["judgments"].keys()),
            "scores": scores, "contrasts": deltas, "usage": usage}, rows


def summary(report):
    def number(x):
        return "—" if x is None else f"{x:.4f}"

    names = {**ARMS, "bm25": "直接用 BM25", BGE: "直接用 BGE"}
    lines = ["# AfD 预测时间下的证据排序对照", "",
             f"旧正式集的探索性分析，覆盖 {report['discussions']} 场有人工参考区间的讨论，包含未返回时间的场次。"
             f"共享评审池有 {report['pool_size']} 条发言，本次补评 {report['new_judgments']} 条。", "",
             "A 至 D 在检测到时间时使用完整 TERGRA，未检测到时才使用表中的回退方法。"
             "持续版使用 cusum_m2_sustained。最后两行为独立基线。", "",
             "| 方案 | 回退场数 | nDCG@10 | 有效场数 | 直接证据精度@10 | 双阶段覆盖@10 | BGE 场数 | BGE 历史推理秒数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        usage = report["usage"][method]
        scores = report["scores"][method]
        n = scores["ndcg_at_10"]
        label = f"{method} · {names[method]}" if method in ARMS else names[method]
        count = usage["fallback_discussions"] if method in ARMS else "—"
        lines.append(f"| {label} | {count} | {number(n['mean'])} | {n['discussions']} | "
                     f"{number(scores['direct_precision_at_10']['mean'])} | "
                     f"{number(scores['before_after_coverage_at_10']['mean'])} | {usage['bge_discussions']} | "
                     f"{usage['archived_bge_inference_seconds']:.2f} |")
    lines += ["", "## 同一评审池内的配对差值", "",
              "B−A 和 D−C 分别衡量两种检测器下更换回退方法的影响。C−A 和 D−B 分别固定回退方法。", "",
              "| 比较 | nDCG@10 差值 | 分层配对 95% 区间 | 双阶段覆盖@10 差值 |", "|---|---:|---:|---:|"]
    for left, right in CONTRASTS:
        pair = report["contrasts"][f"{left}_minus_{right}"]
        n = pair["ndcg_at_10"]
        label = "BGE" if right == BGE else right
        lines.append(f"| {left} − {label} | {number(n['mean_difference'])} | "
                     f"[{number(n['ci_95_lower'])}, {number(n['ci_95_upper'])}] | "
                     f"{number(pair['before_after_coverage_at_10']['mean_difference'])} |")
    lines += ["", "理想排序使用原预测时间设置下十二种方法与本轮四种方案的前十条并集。"
              "理想 DCG 为零的讨论仅从 nDCG 中排除。直接证据为 2 分发言，双阶段覆盖要求前后各一条直接证据。"
              "评审池扩充后，绝对分数可能与旧报告不同。",
              "", "区间按原抽样层以讨论为单位配对重采样 10,000 次，未校正多重比较。"
              "本次复用缓存排名。表中推理时间按相应场次的历史 BGE 记录估算，不含其他计算。"
              "独立验证需另用未参与方案选择的讨论及盲评证据池。"]
    return "\n".join(lines) + "\n"


def prepare(run, source, loaded, cases):
    setting = expanded(source, cases)
    require(setting["discussions"] == source["setting"]["discussions"], "Incomplete cohort")
    missing = setting["pool"] - source["judgments"].keys()
    formal.write_json(run / "cases.json", cases)
    manifest = {"source_manifest_sha256": SOURCE_SHA, "prior_judgments_sha256": JUDGED_SHA,
                "detector_lock_sha256": TIME_LOCK, "script_sha256": sha(Path(__file__).read_bytes()),
                "cases_sha256": sha((run / "cases.json").read_bytes()), "arms": ARMS,
                "discussions": len(cases), "pool_size": len(setting["pool"]), "pending_at_creation": len(missing)}
    if missing:
        formal.create_review(run, missing, loaded)
        review = run / "review"
        guide = f"""# 补充证据评审

请阅读 discussions.md 的目标方向、参考区间、理由和整场原文，仅填写 review_pool_judged.csv 中的 {len(missing)} 条发言。
保留原有编号、正文、顺序和列名，按 UTF-8 BOM 保存。避免全文替换。

- relevance_0_1_2 填 0 表示无关，1 表示有帮助的背景或有限线索，2 表示直接支持目标转向前、后或变化过程。
- phase 在 0 分时填 not_applicable。其他等级根据证据作用填 before（旧倾向）、after（新倾向）、transition（变化过程）或 context（背景或反向意见）。
- review_note 简述判断依据。遇到 VOTE 占位符、改票、条件或反向意见时，请说明如何结合上下文判断。
- reviewer_id 填实际复核人编号。
- reviewed_at 填实际复核日期，使用 YYYY-MM-DD 格式。
- human_confirmation_status 在该行完成人工复核后填 confirmed，未完成保留 pending。
"""
        (review / "README.md").write_text(guide, encoding="utf-8")
        manifest["review_sha256"] = {name: sha((review / name).read_bytes())
                                     for name in ("review_pool.csv", "discussions.md", "README.md")}
    formal.write_json(run / "manifest.json", manifest)
    return len(missing)


def score(run, source):
    output = run / "pooled_eval"
    require(not output.exists(), f"Results already exist: {output}")
    meta = json.loads((run / "manifest.json").read_bytes())
    require((meta["source_manifest_sha256"], meta["prior_judgments_sha256"], meta["detector_lock_sha256"],
             meta["script_sha256"]) == (SOURCE_SHA, JUDGED_SHA, TIME_LOCK, sha(Path(__file__).read_bytes())),
            "Source or script changed after ranking")
    cases = json.loads(checked(run / "cases.json", meta["cases_sha256"]))
    setting = expanded(source, cases)
    require(setting["discussions"] == source["setting"]["discussions"], "Incomplete cohort")
    judgments = source["judgments"].copy()
    missing = setting["pool"] - judgments.keys()
    require(len(missing) == meta["pending_at_creation"], "Supplemental pool changed")
    if missing:
        review = run / "review"
        for name in ("discussions.md", "README.md"):
            checked(review / name, meta["review_sha256"][name])
        original = checked(review / "review_pool.csv", meta["review_sha256"]["review_pool.csv"])
        extra = (review / "review_pool_judged.csv").read_bytes()
        supplement = scoring.checked_judgments(original, extra)
        require(supplement.keys() == missing, "Supplement must cover exactly the missing events")
        judgments.update(supplement)
    report, rows = evaluate(source, setting, judgments)
    with TemporaryDirectory(dir=run) as tmp:
        stage = Path(tmp) / "pooled_eval"
        formal.write_csv(stage / "per_discussion.csv", list(rows[0]), rows)
        if missing:
            (stage / "supplemental_judgments.csv").write_bytes(extra)
            report["supplemental_judgments_sha256"] = sha(extra)
        formal.write_json(stage / "metrics.json", report)
        (stage / "summary.md").write_text(summary(report), encoding="utf-8")
        stage.rename(output)
    return output / "summary.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-inputs", action="store_true", help="Validate archives and replay two cases only")
    group.add_argument("--score", type=Path, metavar="DIR", help="Resume a run after supplemental review")
    args = parser.parse_args()
    print("正在核对历史排名、人工评审和检测器版本。")
    source = source_inputs()
    if args.score:
        run = args.score.resolve()
    else:
        loaded = formal.load_frozen(LABELS, RAW)
        cases = build_cases(source, loaded, check_only=args.check_inputs)
        if args.check_inputs:
            preview = expanded(source, cases)
            require(len(preview["discussions"]) == 2, "Expected one example per route")
            print(f"预检通过。已核验 {len(source['cohorts'])} 场排名、{len(source['judgments'])} 条已有评审，"
                  f"试算 {len(cases)} 场。未写入结果。")
            return
        run = Path(mkdtemp(prefix="afd_fallback.", dir=ROOT / "cache"))
        print(f"本次实验目录为 {run}")
        pending = prepare(run, source, loaded, cases)
        if pending:
            print(f"还有 {pending} 条发言需要人工补评，评分已暂停。请先阅读 {run}/review/README.md")
            print(f"待填写文件为 {run}/review/review_pool_judged.csv")
            print("补评完成后运行以下命令")
            print(f"cd {shlex.quote(str(ROOT))} && .venv/bin/python -B -u scripts/eval_afd_fallback.py "
                  f"--score {shlex.quote(str(run))}")
            return
    result = score(run, source)
    print(f"评分完成。报告见 {result}")


if __name__ == "__main__":
    main()
