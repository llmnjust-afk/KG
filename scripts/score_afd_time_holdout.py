"""Score the two original AfD timing predictions against the locked v1 adjudication."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import prepare_afd_time_holdout as prep
from freeze_afd_formal_labels import indexed, packet_events, read_csv, require, sha
from freeze_afd_time_holdout import FROZEN, PACKET, ROOT
from kgor.schema import format_time, parse_time

LABEL_LOCK = "e7811ebb7fedd0c6b7fdf75c281a55b6cc4e396ec4adf48daa98de478e896348"
PREDICTION_LOCK = "03c600f9d3579761eb2af3cfd972648e817897d9823f5d44ed37bfdd3deb98f5"
BASE, GUARD = METHODS = ("cusum_m2_sustained", "guarded_context")
NONE = "no_clear_flip"
BANDS = ("0to2", "3plus")
pilot = prep.timing.dev.pilot


def checked(path, expected):
    data = path.read_bytes()
    require(sha(data) == expected, f"Checksum mismatch: {path}")
    return data


def verify():
    lock = json.loads(checked(FROZEN / "manifest.json", LABEL_LOCK))
    labels = indexed(read_csv(checked(FROZEN / "discussion_labels.csv", lock["labels_sha256"])))
    checked(FROZEN / "freeze_afd_time_holdout.py", lock["script_sha256"])
    for name, digest in lock["input_sha256"].items():
        checked(PACKET / name, digest)
        if name.endswith((".csv", ".json")):
            checked(FROZEN / "inputs" / name, digest)

    private = PACKET / "coordinator"
    manifest = json.loads(checked(private / "manifest.json", PREDICTION_LOCK))
    require(lock["protocol_sha256"] == manifest["protocol_sha256"], "Inconsistent scoring protocol")
    for key, paths in {
        "protocol": [ROOT / prep.PROTOCOL, private / "protocol.md"],
        "script": [ROOT / "scripts/prepare_afd_time_holdout.py", private / "prepare_afd_time_holdout.py"],
        "guide": [ROOT / prep.GUIDE, PACKET / "README.md"],
        "reading": [PACKET / "discussions.md"],
    }.items():
        for path in paths:
            checked(path, manifest[key + "_sha256"])
    require(manifest["methods"] == list(METHODS) and manifest["seed"] == prep.SEED
            and manifest["per_cell"] == prep.QUOTA, "Unexpected methods or sampling plan")
    excluded, pins = prep.inputs()
    raw = ROOT / prep.sample.RAW
    require(excluded == manifest["excluded_discussions"] and pins == manifest["input_sha256"]
            and prep.timing.dev.digest(raw) == pins[prep.sample.RAW], "Source data or exclusions changed")
    samples = indexed(manifest["selected"])
    require(len(labels) == 200 and list(labels) == list(samples) and not labels.keys() & excluded.keys()
            and len({r["normalized_title"] for r in samples.values()}) == 200, "Sample changed")
    events = packet_events(PACKET, raw, manifest)
    votes, comments = defaultdict(list), Counter()
    for (did, _), r in events.items():
        if r["meta"]["type"] == "non-voting comment":
            comments[did] += 1
        elif r["meta"]["type"] == "vote" and r["meta"].get("label") in prep.sample.VOTES:
            votes[did].append(format_time(parse_time(r["timestamp"])))
    cells = Counter()
    for did, sample in samples.items():
        require(comments[did] == sample["n_comments"] and len(votes[did]) == sample["n_votes"],
                f"{did}: vote or comment count mismatch")
        cells[sample["stratum"] + "_" + band(comments[did]) + "_comments"] += 1
    require(cells == {k: 25 for k in manifest["eligible"]} and len(cells) == 8, "Strata changed")
    predictions = json.loads(checked(private / "predictions.json", manifest["predictions_sha256"]))
    require(predictions.keys() == labels.keys(), "Prediction key mismatch")
    for did, pair in predictions.items():
        validate_pair(pair, votes[did], did)
    return labels, samples, predictions, lock, manifest


def band(n):
    return BANDS[int(n >= 3)]


def validate_pair(pair, votes, did):
    require(set(pair) == set(METHODS), f"{did}: missing method")
    for pred in pair.values():
        require(set(pred) == {"direction", "time"} and pred["direction"] in pilot.DIRECTIONS.values(),
                f"{did}: invalid prediction")
        require((pred["time"] is None) == (pred["direction"] == NONE)
                and (pred["time"] is None or pred["time"] in votes), f"{did}: invalid vote time")
    require(pair[BASE]["direction"] == pair[GUARD]["direction"], f"{did}: direction changed")


def case(label, sample, pair):
    row = {k: v for k, v in label.items() if k != "adjudication_note"}
    row.update(n_votes=sample["n_votes"], n_comments=sample["n_comments"],
               band=band(sample["n_comments"]), pred_direction=pair[BASE]["direction"])
    timed = label["eval_time"] == "1"
    for method in METHODS:
        time = pair[method]["time"]
        row[method + "_utc"] = time or ""
        row[method + "_outcome"] = prep.timing.outcome({
            "gold_direction": row["direction"], "pred_direction": pair[method]["direction"],
            "gold_start": parse_time(row["start_utc"]) if timed else None,
            "gold_end": parse_time(row["end_utc"]) if timed else None,
            "pred_time": parse_time(time) if time else None,
        }) if label["eval_direction"] == "1" else "excluded"
    row["time_changed"] = int(pair[BASE]["time"] != pair[GUARD]["time"])
    row["hit_delta"] = (int(row[GUARD + "_outcome"] == "hit") - int(row[BASE + "_outcome"] == "hit")
                        if timed else "")
    return row


def paired(rows):
    counts = Counter(r["hit_delta"] for r in rows)
    gain, loss = counts[1], counts[-1]
    n = gain + loss
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(gain, loss) + 1)) / 2**n) if n else None
    return {"n": len(rows), "gained": gain, "lost": loss, "unchanged": counts[0],
            "times_changed": sum(r["time_changed"] for r in rows),
            "delta_pp": 100 * (gain - loss) / len(rows) if rows else None, "exact_mcnemar_p": p}


def evaluate(rows):
    eligible = [r for r in rows if r["eval_direction"] == "1"]
    timed = [r for r in eligible if r["eval_time"] == "1"]
    negatives = [r for r in eligible if r["direction"] == NONE]
    groups = {"all": timed}
    for k, values in (("direction", ("delete_to_keep", "keep_to_delete")), ("band", BANDS)):
        groups.update({v: [r for r in timed if r[k] == v] for v in values})
    report = {"n_total": len(rows), "n_direction": len(eligible), "n_no_flip": len(negatives),
              "false_alarms": sum(r["pred_direction"] != NONE for r in negatives),
              "times_changed_all": sum(r["time_changed"] for r in rows),
              "paired": {k: paired(g) for k, g in groups.items()}, "methods": {}}
    for method in METHODS:
        metrics = pilot.score([{
            "gold_direction": r["direction"], "pred_direction": r["pred_direction"],
            "gold_start": parse_time(r["start_utc"]) if r["eval_time"] == "1" else None,
            "gold_end": parse_time(r["end_utc"]) if r["eval_time"] == "1" else None,
            "pred_time": parse_time(r[method + "_utc"]) if r[method + "_utc"] else None,
        } for r in eligible])
        metrics["groups"] = {}
        for name, group in groups.items():
            outcomes = Counter(r[method + "_outcome"] for r in group)
            metrics["groups"][name] = {
                "n": len(group), **{k: outcomes[k] for k in ("hit", "early", "late", "wrong_direction", "abstain")},
                "hit_rate": outcomes["hit"] / len(group) if group else None,
                "abstain_rate": outcomes["abstain"] / len(group) if group else None,
            }
        require(metrics["direction_and_interval_hits"] == metrics["groups"]["all"]["hit"]
                and metrics["located_reference_count"] == len(timed), "Interval scoring mismatch")
        report["methods"][method] = metrics
    return report


def render(report):
    baseline = report["methods"][BASE]
    n = report["paired"]["all"]["n"]
    lines = ["# AfD 变化时间独立验证", "",
             f"共 {report['n_total']} 场，方向评估 {report['n_direction']} 场，定位评估 {n} 场。"
             "命中要求方向正确，且返回时间落入人工闭区间。未返回也计入分母。",
             "", "| 组别 | 版本 | 命中 | 偏早 | 偏晚 | 方向错且有时间 | 未返回 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for key, title in zip(("all", "delete_to_keep", "keep_to_delete", *BANDS),
                          ("全部", "删除转保留", "保留转删除", "普通评论 0–2 条", "普通评论 ≥3 条")):
        for method in METHODS:
            g = report["methods"][method]["groups"][key]
            lines.append(f"| {title} | {method} | {g['hit']}/{g['n']} | {g['early']} | {g['late']} | "
                         f"{g['wrong_direction']} | {g['abstain']} ({g['abstain_rate']:.1%}) |")
    pair = report["paired"]["all"]
    lines.extend(["", f"定位组内时间改变 {pair['times_changed']} 场，新增命中 {pair['gained']} 场，"
                  f"损失 {pair['lost']} 场，净变化 {pair['delta_pp']:+.2f} 个百分点。",
                  f"两版方向和是否返回时间逐场相同。方向 Macro-F1 为 {baseline['macro_f1']:.4f}，"
                  f"无明确转向误报 {report['false_alarms']}/{report['n_no_flip']}。",
                  "", "样本由八个分层各取 25 场，比例仅描述该样本。逐场结果见 [per_discussion.csv](per_discussion.csv)。"])
    return "\n".join(lines) + "\n"


def run(out):
    require(not out.exists() and not out.is_symlink(), f"Output already exists: {out}")
    print("Checking label and prediction locks, raw data, protocol and code", flush=True)
    labels, samples, predictions, lock, manifest = verify()
    rows = [case(r, samples[did], predictions[did]) for did, r in labels.items()]
    report = evaluate(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        with (stage / "per_discussion.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (stage / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "summary.md").write_text(render(report), encoding="utf-8")
        for script in (Path(__file__).resolve(), ROOT / "scripts/freeze_afd_formal_labels.py",
                       ROOT / "scripts/freeze_afd_time_holdout.py"):
            (stage / script.name).write_bytes(script.read_bytes())
        audit = {"label_manifest_sha256": LABEL_LOCK, "prediction_manifest_sha256": PREDICTION_LOCK,
                 "labels_sha256": lock["labels_sha256"], "predictions_sha256": manifest["predictions_sha256"],
                 "protocol_sha256": manifest["protocol_sha256"], "verified_input_sha256": manifest["input_sha256"],
                 "output_sha256": {p.name: sha(p.read_bytes()) for p in sorted(stage.iterdir())}}
        (stage / "manifest.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        require(not out.exists() and not out.is_symlink(), "Output exists")
        stage.rename(out)
    print(render(report))
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
