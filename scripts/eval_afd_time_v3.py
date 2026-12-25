"""Compare recovery candidates with two replayed controls on the development pilot."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import eval_afd_time_v2 as v2
from kgor.afd_explicit_stance import explicit_stance
from kgor.afd_time_v3 import (BASE, COMBINED, FULL, GUARD, MAX_PARENT_P, METHODS, MIN_AUTHORS,
                              MIN_RATIO, RELAXED, ROBUST, VOTES, comment_stances, compare_recall_variants)

dev = v2.dev
ROOT = dev.ROOT
ARCHIVE = ROOT / "cache/afd_time_v2.AG53t3/pilot"
SOURCES = [*v2.SOURCES, Path(__file__).resolve(), ROOT / "docs/AFD-TIME-V3-PROTOCOL.md",
           ROOT / "src/kgor/afd_time_v3.py", ROOT / "src/kgor/afd_explicit_stance.py"]


def history():
    manifest = ARCHIVE / "manifest.json"
    if dev.digest(manifest) != "0f5708dd46143929a4f77c8257845a75155af92d6e0659bbe152c1e90e07490f":
        raise ValueError("V2 pilot lock changed")
    hashes = {}
    for key, expected in json.loads(manifest.read_bytes()).items():
        if key.startswith("code/"):
            path = ROOT / key.removeprefix("code/")
        elif key == "per_discussion.csv":
            path = ARCHIVE / key
        else:
            continue
        if dev.digest(path) != expected:
            raise ValueError(f"V2 reference changed: {key}")
        hashes[str(path.relative_to(ROOT))] = expected
    hashes[str(manifest.relative_to(ROOT))] = dev.digest(manifest)
    rows = csv.DictReader(StringIO((ARCHIVE / "per_discussion.csv").read_text(encoding="utf-8")))
    records = {(r["discussion_id"], r["method"]): r for r in rows if r["method"] in (BASE, GUARD)}
    if len(records) != 96:
        raise ValueError("Incomplete v2 controls")
    return hashes, records


def check_pair(predictions):
    if set(predictions) != set(METHODS):
        raise ValueError("Missing method")

    def outcome(method):
        return predictions[method].label, predictions[method].time

    if predictions[BASE].time is not None:
        if any(outcome(m) != outcome(BASE) for m in (RELAXED, VOTES, FULL, ROBUST)):
            raise ValueError("Baseline return was lost or changed")
    if outcome(COMBINED) != outcome(GUARD if predictions[GUARD].time is not None else ROBUST):
        raise ValueError("Guarded recovery changed an existing decision")
    if predictions[ROBUST].time is not None and outcome(ROBUST) != outcome(VOTES):
        raise ValueError("Robust recovery changed a vote-only candidate")
    if predictions[VOTES].time is not None and outcome(FULL) != outcome(VOTES):
        raise ValueError("Comment evidence moved a vote-only return")
    if predictions[FULL].time is not None and outcome(FULL) != outcome(RELAXED):
        raise ValueError("Recovery used an unapproved candidate")


def summarize(group, baseline):
    previous = {r["discussion_id"]: r for r in baseline}
    added = [r for r in group if r["pred_time"] is not None
             and previous[r["discussion_id"]]["pred_time"] is None]
    located = [r for r in group if r["gold_start"] is not None]
    added_timed = [r for r in added if r["gold_start"] is not None]
    result = dev.summarize(group)
    if (len(located), result["negatives"], result["n"]) != (15, 32, 48):
        raise ValueError("Pilot scope changed")
    return {**result, "outcomes": dict(Counter(r["outcome"] for r in located)),
            "paired": {**dev.compare_to_baseline(group, baseline),
                       "added_ids": [r["discussion_id"] for r in added],
                       "added_located": len(added_timed), "added_hits": sum(r["strict_hit"] for r in added_timed),
                       "extra_false_alarms": [r["discussion_id"] for r in added if r["false_alarm"]]},
            "all_returned": sum(r["pred_time"] is not None for r in group),
            "decisions": dict(Counter(r["reason"] for r in group)),
            "channels": dict(Counter(r["channel"] for r in group))}


def evaluate():
    archive_hashes, controls = history()
    inputs, ref, _, strata, eligible, labels, votes = dev.load_inputs()
    raw = dev.pilot.read_utterances(ROOT / ref["raw_utterances"], eligible)
    rows = {m: [] for m in METHODS}
    coverage = Counter()
    for did, events in eligible.items():
        ordered = sorted(votes[did], key=lambda o: o.published_at)
        activity, struck = v2.read_context(raw[did], events, ordered)
        explicit = comment_stances(raw[did])
        comments = [r for r in raw[did] if r["meta"]["type"] == "non-voting comment"]
        voters = {r.get("speaker") for r in raw[did] if r["meta"]["type"] == "vote"}
        nonvoters = [r for r in comments if r.get("speaker") not in voters]
        coverage.update(ordinary_comments=len(comments), nonvoter_comments=len(nonvoters),
                        nonvoter_mentions=sum(bool(re.search(r"\b(keep|delete)\b", r.get("text") or "", re.I))
                                              for r in nonvoters),
                        declarations_before_voter_filter=sum(explicit_stance(r.get("text") or "") is not None
                                                             for r in comments),
                        extracted=len(explicit), discussions_with_declarations=int(bool(explicit)))
        results = compare_recall_variants(ordered, comments=activity, struck_ids=struck, explicit=explicit)
        check_pair(results)
        for method, pred in results.items():
            row = dev.case_row(did, strata[did], method, ordered, pred.scan, labels[did], events)
            if method in (BASE, GUARD):
                old = controls.pop((did, method))
                for key in ("n_votes", "gold_direction", "gold_start", "gold_end", "cusum_p",
                            "pred_direction", "pred_time", "strict_hit", "false_alarm"):
                    if dev.as_text(row[key]) != old[key]:
                        raise ValueError(f"Replay mismatch: {did}/{method}/{key}")
            row.update(outcome=v2.outcome(row), channel=pred.channel, evidence_ratio=pred.evidence_ratio,
                       proposal_veto=results[BASE].scan.veto, parent_reason=results[BASE].scan.reason,
                       relaxed_reason=results[RELAXED].scan.reason,
                       n_authors_screened=pred.n_authors, n_explicit_used=pred.n_comment_authors,
                       explicit_comment_ids=" ".join(o.obs_id for o in explicit), n_struck=len(struck))
            rows[method].append(row)
    if controls:
        raise ValueError("Historical cases left unchecked")
    scores = {m: summarize(rows[m], rows[GUARD if m == COMBINED else BASE]) for m in METHODS}
    for m in (RELAXED, VOTES, FULL, ROBUST, COMBINED):
        scores[m]["paired"]["reference"] = GUARD if m == COMBINED else BASE
        if scores[m]["paired"]["lost"] or len(scores[m]["paired"]["gained"]) != scores[m]["paired"]["added_hits"]:
            raise ValueError("Paired hits do not match newly returned cases")
    report = {
        "artifact_type": "afd_time_development_v3", "input_sha256": {**archive_hashes, **inputs},
        "replayed_predictions": 2 * len(eligible), "excluded": ref["excluded"], "formal_id_overlap": 0,
        "settings": {"alpha": 0.10, "recovery_max_p": MAX_PARENT_P,
                     "min_authors": MIN_AUTHORS, "min_likelihood_ratio": MIN_RATIO},
        "comment_coverage": dict(coverage), "scores": scores,
    }
    return report, [r for group in rows.values() for r in group]


def render(report):
    lines = ["# AfD 第三轮试标开发结果", "",
             "只评估原试标的 48 场讨论。主指标要求方向和时间同时正确，未返回计未命中。"
             "新增返回与其中命中均以有定位区间的讨论统计，误报以无明确转向的讨论统计。",
             f"已复现前两版的 {report['replayed_predictions']} 条历史对照预测。", "",
             "| 方法 | 严格命中 | 时间返回 | 未返回 | 新增返回中命中 | 误报 | 方向 Macro-F1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for m, s in report["scores"].items():
        p = s["paired"]
        gain = f"{p['added_hits']}/{p['added_located']}" if p["added_located"] else "—"
        lines.append(f"| {m} | {s['direction_and_interval_hits']}/15 | {s['returned_times']}/15 | "
                     f"{15 - s['returned_times']}/15 | {gain} | {s['false_alarms']}/32 | {s['macro_f1']:.4f} |")
    c = report["comment_coverage"]
    lines.extend(["", f"共 {c['ordinary_comments']} 条普通评论，提取到 {c['extracted']} 条非投票者的明确表态，"
                  f"涉及 {c['discussions_with_declarations']} 场。表态未经额外人工标注。",
                  "guarded_recovery 以 guarded_context 为对照，其他版本以持续版为对照。"
                  "最后两行是首轮结果可见后追加的探索性比较。",
                  "补回结果按待复核候选统计，不享有原检验的显著性保证。详见 [逐场结果](per_discussion.csv)。"])
    return "\n".join(lines) + "\n"


def run(out: Path):
    if out.exists() or out.is_symlink():
        raise ValueError("--out must be a new directory")
    sources = {path: path.read_bytes() for path in SOURCES}
    report, trace = evaluate()
    summary = render(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "pilot"
        stage.mkdir()
        with (stage / "per_discussion.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(trace[0]))
            writer.writeheader()
            writer.writerows({k: dev.as_text(v) for k, v in r.items()} for r in trace)
        for path, data in sources.items():
            if path.read_bytes() != data:
                raise ValueError(f"Source changed during evaluation: {path}")
            dest = stage / "code" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        (stage / "summary.md").write_text(summary, encoding="utf-8")
        (stage / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        hashes = {str(p.relative_to(stage)): dev.digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        (stage / "manifest.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise ValueError("Refusing to overwrite results")
        stage.rename(out)
    print(summary)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
