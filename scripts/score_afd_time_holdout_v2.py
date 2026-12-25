"""Score the four committed predictions against the frozen second AfD time holdout."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import afd_time_holdout_v2_metrics as metrics
import freeze_afd_time_holdout_v2 as freeze
import prepare_afd_time_holdout_v2 as prep
from freeze_afd_formal_labels import indexed, packet_events, read_csv, require, sha
from freeze_afd_time_holdout_v2 import FROZEN, PACKET, ROOT, checked
from kgor.schema import format_time, parse_time

LABEL_LOCK = "cbe7c2fc6627e4e03e4b0cb01c8535cab78bc51d9e81451c8ec85f375fccb108"
COMMITMENT = "2a6896ca48822402b890a6008921d826b01d5227770f4077e847ebc67ee17c93"


def verified_labels():
    """Fail before reading the coordinator directory if the adjudication has changed."""
    lock = json.loads(checked(FROZEN / "manifest.json", LABEL_LOCK))
    content = checked(FROZEN / "discussion_labels.csv", lock["labels_sha256"])
    for k, v in lock["code_sha256"].items():
        checked(FROZEN / "code" / k, v)
        checked(ROOT / "scripts" / k, v)
    for k, v in lock["input_sha256"].items():
        checked(FROZEN / "inputs" / k, v)
    files, audit = freeze.validated_inputs()
    require({k: sha(v) for k, v in files.items()} == lock["input_sha256"], "Label inputs changed")
    require(freeze.as_csv(freeze.merge(files, audit)) == content, "Adjudication merge differs")
    return indexed(read_csv(content)), lock


def verify():
    labels, lock = verified_labels()
    commit = json.loads(checked(PACKET / "commitment.json", COMMITMENT))
    plan_bytes = checked(prep.PLAN, lock["plan_sha256"])
    plan, excluded = prep.plan_inputs()
    require(plan_bytes == prep.encoded(plan) and tuple(plan["methods"]) == metrics.METHODS,
            "Locked evaluation plan changed")
    # plan_inputs hashes every current source and historical input except the large raw JSONL.
    raw = ROOT / prep.sample.RAW
    require(prep.digest(raw) == plan["input_sha256"][prep.sample.RAW], "Corpus changed")
    prep.verify(PACKET)
    digests = commit["sha256"]
    meta = json.loads(checked(PACKET / "coordinator/manifest.json", digests["coordinator/manifest.json"]))
    require(meta["excluded_discussions"] == excluded, "Exclusion history changed")
    samples = indexed(meta["selected"])
    require(list(labels) == list(samples) and len(labels) == prep.SIZE, "Sample order or membership changed")
    titles = prep.sample.titles_from_archive()
    prior_titles = {prep.sample.normalize(titles[d]) for d in excluded if d in titles}
    require(sorted(excluded.keys() - titles.keys()) == meta["missing_title_ids"], "Title coverage changed")
    events = packet_events(PACKET, raw, meta)
    votes, comments = defaultdict(list), Counter()
    for (did, eid), event in events.items():
        kind = event["meta"]["type"]
        if kind == "non-voting comment":
            comments[did] += 1
        elif kind == "vote" and event["meta"].get("label") in prep.sample.VOTES:
            votes[did].append((event["timestamp"], eid, prep.sample.VOTES[event["meta"]["label"]]))
    predictions = json.loads(checked(PACKET / "coordinator/predictions.json", digests["coordinator/predictions.json"]))
    require(predictions.keys() == labels.keys(), "Prediction coverage changed")
    for did, sample in samples.items():
        title = prep.sample.normalize(titles[did])
        require(title == sample["normalized_title"] and title not in prior_titles, f"{did}: invalid title")
        require(len(votes[did]) == sample["n_votes"] and comments[did] == sample["n_comments"]
                and prep.sample.proxy_stratum(votes[did]) == sample["stratum"], f"{did}: sample mismatch")
        prep.check_predictions(predictions[did], {format_time(parse_time(t)) for t, _, _ in votes[did]})
    audit = {"label_manifest_sha256": LABEL_LOCK, "labels_sha256": lock["labels_sha256"],
             "commitment_sha256": COMMITMENT, "plan_sha256": lock["plan_sha256"],
             "predictions_sha256": digests["coordinator/predictions.json"],
             "sample_manifest_sha256": digests["coordinator/manifest.json"],
             "verified_input_sha256": plan["input_sha256"], "n_utterances": len(events),
             "n_predictions": sum(map(len, predictions.values())), "n_discussions": len(labels)}
    return [case(label, samples[did], predictions[did]) for did, label in labels.items()], audit


def case(label, sample, predictions):
    require(label["cross_round_record"] in ("0", "1"), "Unknown round flag")
    cross = label["cross_round_record"] == "1"
    eligible = not cross and label["direction"] != "insufficient"
    located = eligible and label["interval_status"] == "located"
    require((label["eval_direction"], label["eval_time"]) == (str(int(eligible)), str(int(located))),
            "Label eligibility flags disagree")
    return {**{k: v for k, v in label.items() if k != "adjudication_note"},
            "cross_round_record": cross, "n_votes": sample["n_votes"], "n_comments": sample["n_comments"],
            "predictions": predictions}


def detail(row):
    item = {k: v for k, v in row.items() if k != "predictions"}
    normalized = metrics._checked(row)
    for method in metrics.METHODS:
        pred = row["predictions"][method]
        item[method + "_direction"] = pred["direction"]
        item[method + "_utc"] = pred["time"] or ""
        item[method + "_outcome"] = metrics._outcome(normalized, method)
    base, new = (row["predictions"][m] for m in (metrics.BASE, metrics.ROBUST))
    item["added_return"] = int(base["time"] is None and new["time"] is not None)
    return item


def render(report):
    def pct(value):
        return f"{value:.2%}" if value is not None else "不可估计"

    def number(value):
        return f"{value:.4f}" if value is not None else "不可估计"

    lines = ["# AfD 第二批独立盲测结果", "",
             f"共 {report['n_total']} 场。方向评估 {report['n_direction']} 场，"
             f"可定位 {report['n_located']} 场，区间不确定 {report['n_uncertain']} 场，"
             f"无明确反转 {report['n_no_flip']} 场，排除 {report['n_excluded']} 场。",
             "严格命中要求方向正确且时间落在人工闭区间内，未返回也计入定位分母。",
             "误报分母为无明确反转讨论。分层样本的比例仅描述该批讨论。", "",
             "| 票数 | 版本 | 严格命中 | 命中率 | 返回时间 | 未返回 | 偏早 | 偏晚 | 方向错且返回 | 误报 | Macro-F1 | 准确率 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups = [("全部", report), ("4–9", report["by_votes"]["4_9"]),
              ("≥10", report["by_votes"]["10_plus"])]
    for title, group in groups:
        for method in metrics.METHODS:
            r = group["methods"][method]
            lines.append(f"| {title} | {method} | {r['hit']}/{group['n_located']} | {pct(r['hit_rate'])} "
                         f"| {r['returned_times']} | {r['abstain']} | {r['early']} | {r['late']} "
                         f"| {r['wrong_direction']} | {r['false_alarms']}/{group['n_no_flip']} "
                         f"| {number(r['macro_f1'])} | {pct(r['accuracy'])} |")
    lines.extend(["", "## 补回的收益和代价", "",
                  "主比较为持续版与严格补回版，次比较为时间修正版及其补回版。两组新增返回相同，只计一次。",
                  "误报增量上限为 2 个百分点。单侧 95% 上界按二项工作模型计算，仅作参考。", "",
                  "| 票数 | 比较 | 新增命中 | 损失 | 净增百分点 | 新增返回 | 其中可定位 | 可定位新增命中率 | 新增误报 | 误报增量 | 单侧上界 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for title, group in groups:
        for key, name in (("primary", "主"), ("secondary", "次")):
            p = group[key]
            risk = p["risk"]
            delta = f"{p['delta_pp']:+.2f}" if p["delta_pp"] is not None else "不可估计"
            lines.append(f"| {title} | {name} | {p['gained']} | {p['lost']} | {delta} | {p['all_added']} "
                         f"| {p['added_located']} | {pct(p['added_hit_rate'])} | {risk['extra_false_alarms']}"
                         f"/{risk['n_no_flip']} | {pct(risk['rate'])} | {pct(risk['upper_95'])} |")
    lines.extend(["", "## 新增返回去向", ""])
    for outcome, ids in report["primary"]["added_ids_by_outcome"].items():
        lines.append(f"- {outcome} 共 {len(ids)} 场（{'、'.join(ids)}）")
    if not report["primary"]["all_added"]:
        lines.append("无新增返回。")
    lines.extend(["", "逐场记录见 [per_discussion.csv](per_discussion.csv)，完整指标见 [metrics.json](metrics.json)。"])
    return "\n".join(lines) + "\n"


def run(out):
    require(not out.exists() and not out.is_symlink(), f"Output already exists: {out}")
    rows, audit = verify()
    report = metrics.summarize(rows)
    details = [detail(r) for r in rows]
    require(sum(r["added_return"] for r in details) == report["primary"]["all_added"]
            and report["primary"]["added_ids_by_outcome"] == report["secondary"]["added_ids_by_outcome"],
            "Inconsistent recovery comparisons")
    summary = render(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        (stage / "per_discussion.csv").write_bytes(freeze.as_csv(details))
        (stage / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "summary.md").write_text(summary, encoding="utf-8")
        for path in (Path(__file__), Path(metrics.__file__), Path(freeze.__file__)):
            (stage / path.name).write_bytes(path.read_bytes())
        audit["output_sha256"] = {path.name: sha(path.read_bytes()) for path in sorted(stage.iterdir())}
        (stage / "manifest.json").write_bytes(prep.encoded(audit))
        require(not out.exists() and not out.is_symlink(), "Refusing to replace results")
        stage.rename(out)
    print(summary)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
