"""Commit a new AfD timing comparison and create blind packets without reading labels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import prepare_afd_time_holdout as prior
import build_afd_formal_annotation as sample
from check_afd_time_holdout_v2 import check_packets
from eval_afd_time_dev import digest
from freeze_afd_formal_labels import packet_events, require, sha
from kgor.afd_time_v3 import BASE, ROBUST, GUARD, COMBINED, compare_recall_variants
from kgor.schema import Observation, format_time, parse_time


ROOT = prior.ROOT
DEFAULT = ROOT / "data/afd/time_holdout_v2"
PLAN = ROOT / "docs/AFD-TIME-HOLDOUT-V2-LOCK.json"
PROTOCOL = "docs/AFD-TIME-HOLDOUT-V2.md"
HISTORY = "data/afd/time_holdout_v1/coordinator/manifest.json"
DEVELOPMENT = "cache/afd_time_v3.PMNqch/pilot/manifest.json"
METHODS = (BASE, ROBUST, GUARD, COMBINED)
SEED = 20261216
QUOTA = 25
SIZE = 8 * QUOTA
PINS = {
    HISTORY: "03c600f9d3579761eb2af3cfd972648e817897d9823f5d44ed37bfdd3deb98f5",
    DEVELOPMENT: "ec8d405296f3423912afa9f040e0a237236a89a121cda3d619d08ac20f64e095",
    "scripts/prepare_afd_time_holdout.py": "bb8dd97ca6cc5baee32788220ce62f17b2ff9c724c654b9e603672148450db91",
    "scripts/freeze_afd_formal_labels.py": "74eb05416a830c2d1a43eff338376fc1646e870531addeff5c79373ff7c3620e",
    prior.GUIDE: "58e81c07eef3eb89c7bc90bf03da5976f92076568868a5f50878990ac9461c3d",
}
NEW_FILES = (PROTOCOL, "scripts/prepare_afd_time_holdout_v2.py",
             "scripts/afd_time_holdout_v2_metrics.py", "scripts/check_afd_time_holdout_v2.py")
COMMITTED = ("for_A.zip", "for_B.zip", "README.md", "discussions.md",
             "coordinator/manifest.json", "coordinator/predictions.json")


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def cell(stratum, n_comments):
    return stratum + ("_3plus_comments" if n_comments >= 3 else "_0to2_comments")


def order(did, purpose):
    key = f"afd-time-holdout-v2\0{SEED}\0{purpose}\0{did}"
    return sha(key.encode()), int(did)


def plan_inputs():
    for name, expected in PINS.items():
        require(digest(ROOT / name) == expected, f"Prior input changed: {name}")
    excluded, pinned = prior.inputs()
    previous = json.loads((ROOT / HISTORY).read_bytes())
    require(previous["input_sha256"] == pinned and previous["excluded_discussions"] == excluded,
            "First holdout provenance changed")
    old_cells = Counter()
    for row in previous["selected"]:
        did = row["discussion_id"]
        require(did not in excluded, "Overlapping previous samples")
        excluded[did] = "time_holdout_v1"
        old_cells[cell(row["stratum"], row["n_comments"])] += 1
    require(len(excluded) == 858 and len(old_cells) == 8
            and old_cells == dict.fromkeys(previous["eligible"], 25), "First holdout changed")
    expected_cells = {name: size - old_cells[name] for name, size in previous["eligible"].items()}
    require(sum(expected_cells.values()) == 145996, "Unexpected remaining frame")
    pinned.update(PINS)
    archive = json.loads((ROOT / DEVELOPMENT).read_bytes())
    for path, expected in archive.items():
        if path.startswith("code/"):
            name = path.removeprefix("code/")
            require(pinned.get(name, expected) == expected and digest(ROOT / name) == expected
                    and digest((ROOT / DEVELOPMENT).parent / path) == expected,
                    f"Frozen development source changed: {name}")
            pinned[name] = expected
    pinned.update({name: digest(ROOT / name) for name in NEW_FILES})
    plan = {"edition": "time_holdout_v2", "seed": SEED, "per_cell": QUOTA, "n": SIZE,
            "methods": list(METHODS), "primary": [BASE, ROBUST], "secondary": [GUARD, COMBINED],
            "excluded_count": len(excluded), "excluded_sha256": sha(encoded(excluded)),
            "eligible": expected_cells, "input_sha256": pinned}
    return plan, excluded


def lock_plan():
    require(not PLAN.exists() and not PLAN.is_symlink(), "Plan already exists")
    plan, _ = plan_inputs()
    with PLAN.open("xb") as handle:
        handle.write(encoded(plan))
    print(f"Plan locked before sampling. SHA-256 {digest(PLAN)}")


def select(representatives, excluded, old_titles, expected_cells):
    cells = defaultdict(list)
    for item, count in representatives.values():
        cells[cell(item.stratum, count)].append(item)
    counts = {k: len(v) for k, v in cells.items()}
    require(counts == expected_cells and len(cells) == 8 and min(counts.values()) >= QUOTA,
            "Unexpected population in one or more sampling cells")
    selected = [r for group in cells.values()
                for r in sorted(group, key=lambda x: order(x.discussion_id, "sample"))[:QUOTA]]
    selected.sort(key=lambda x: order(x.discussion_id, "reading"))
    ids = {x.discussion_id for x in selected}
    titles = {x.normalized_title for x in selected}
    require(len(ids) == len(titles) == SIZE and not ids.intersection(excluded) and not titles & old_titles,
            "Duplicate title, ID, or overlap with previous data")
    return selected, {r.discussion_id: representatives[r.normalized_title][1] for r in selected}


def draw(plan, excluded):
    titles = sample.titles_from_archive()
    old_titles = {sample.normalize(titles[did]) for did in excluded if did in titles}
    missing = sorted(excluded.keys() - titles.keys())
    require(len(missing) == 5 and all(excluded[d] == "historical" for d in missing),
            "Unknown missing historical titles")
    h = sha256()
    representatives = {}
    seen = set()
    with (ROOT / sample.RAW).open("rb") as handle:
        for did, records in groupby(sample.located_rows(handle, h), lambda x: str(x[2]["conversation_id"])):
            require(did not in seen, "Noncontiguous conversation")
            seen.add(did)
            if did in excluded or did not in titles:
                continue
            title = sample.normalize(titles[did])
            if title in old_titles:
                continue
            block = list(records)
            rows = [r for _, _, r in block if sample.usable(r)]
            if not 4 <= len(rows) <= 45:
                continue
            votes = [(r["timestamp"], str(r["id"]), sample.VOTES[r["meta"]["label"]]) for r in rows
                     if r["meta"]["type"] == "vote" and r["meta"].get("label") in sample.VOTES]
            times = [r["timestamp"] for r in rows]
            if len(votes) < 4 or max(times) - min(times) > 365 * 86400:
                continue
            if title in representatives and sample.ordering_key(did, "title") >= sample.ordering_key(
                    representatives[title][0].discussion_id, "title"):
                continue
            item = sample.Candidate(did, titles[did], title, sample.proxy_stratum(votes),
                                    len(rows), len(votes), block[0][0], block[-1][1])
            representatives[title] = item, sum(r["meta"]["type"] == "non-voting comment" for r in rows)
    require(h.hexdigest() == plan["input_sha256"][sample.RAW], "Raw input changed")
    selected, counts = select(representatives, excluded, old_titles, plan["eligible"])
    return selected, counts, missing


def check_predictions(predictions, vote_times):
    require(set(predictions) == set(METHODS), "Incomplete methods")
    for pred in predictions.values():
        label, time = pred["direction"], pred["time"]
        require(set(pred) == {"direction", "time"} and label in prior.timing.dev.pilot.DIRECTIONS.values()
                and (label == "no_clear_flip") == (time is None)
                and (time is None or time in vote_times), "Invalid prediction")
    baseline, recovered, guarded, combined = (predictions[m] for m in METHODS)
    require(baseline["direction"] == guarded["direction"], "Guard changed a direction")
    if baseline["time"] is not None:
        require(baseline == recovered and guarded == combined, "Recovery changed an existing prediction")
    else:
        require(recovered == combined, "New returns must agree across comparisons")


def predict(did, rows):
    ordered = sorted(rows, key=lambda r: (r["timestamp"], str(r["id"])))
    events, votes = {}, []
    for row in ordered:
        eid = str(row["id"])
        require(str(row["conversation_id"]) == did and eid not in events, "Foreign or duplicate event")
        events[eid] = t = parse_time(row["timestamp"])
        meta = row["meta"]
        if meta["type"] == "vote" and meta.get("label") in sample.VOTES:
            votes.append(Observation(eid, row.get("speaker") or "anon", "community", did,
                                     sample.VOTES[meta["label"]], t, t, [eid]))
    comments, struck = prior.timing.read_context(ordered, events, votes)
    scans = compare_recall_variants(votes, comments=comments, struck_ids=struck)
    predictions = {m: {"direction": prior.timing.dev.pilot.DIRECTIONS[scans[m].label],
                       "time": format_time(scans[m].time) if scans[m].time is not None else None}
                   for m in METHODS}
    check_predictions(predictions, {format_time(o.published_at) for o in votes})
    require(prior.predict(did, rows) == {m: predictions[m] for m in prior.METHODS},
            "Historical controls no longer agree")
    return predictions


def verify(packet):
    """Verify commitments and blind materials without displaying any model output."""
    private = packet / "coordinator"
    commit = json.loads((packet / "commitment.json").read_bytes())
    require(set(commit["sha256"]) == set(COMMITTED) and commit["n_discussions"] == SIZE
            and commit["n_predictions"] == SIZE * len(METHODS), "Incomplete commitment")
    for name, expected in commit["sha256"].items():
        require(digest(packet / name) == expected, f"Packet changed: {name}")
    require(commit["plan_sha256"] == digest(PLAN) == digest(private / "plan.json"), "Plan mismatch")
    plan = json.loads(PLAN.read_bytes())
    manifest = json.loads((private / "manifest.json").read_bytes())
    require(manifest["methods"] == plan["methods"] == list(METHODS)
            and manifest["reading_sha256"] == commit["sha256"]["discussions.md"]
            and manifest["guide_sha256"] == commit["sha256"]["README.md"], "Material mismatch")
    require(manifest["predictions_sha256"] == commit["sha256"]["coordinator/predictions.json"]
            and manifest["plan_sha256"] == commit["plan_sha256"], "Inconsistent commitments")
    require(sha(encoded(manifest["excluded_discussions"])) == plan["excluded_sha256"],
            "Exclusion set changed")
    selected = manifest["selected"]
    ids = [r["discussion_id"] for r in selected]
    reading_ids = re.findall(r"^## 讨论 (\d+)$", (packet / "discussions.md").read_text(encoding="utf-8"), re.M)
    require(ids == reading_ids, "Sample and reading order differ")
    titles = {r["normalized_title"] for r in selected}
    require(len(set(ids)) == len(titles) == len(ids) == SIZE
            and not set(ids).intersection(manifest["excluded_discussions"])
            and ids == sorted(ids, key=lambda d: order(d, "reading")), "Unexpected selected sample")
    require(Counter(cell(r["stratum"], r["n_comments"]) for r in selected)
            == dict.fromkeys(plan["eligible"], QUOTA), "Unbalanced sample")
    for name, expected in plan["input_sha256"].items():
        if name.startswith(("src/", "docs/", "scripts/")):
            require(digest(private / "code" / name) == expected, f"Archived code changed: {name}")
    check_packets(packet)


def run(out):
    require(not out.exists() and not out.is_symlink(), f"Output already exists: {out}")
    locked = PLAN.read_bytes()
    plan, excluded = plan_inputs()
    require(locked == encoded(plan), "Inputs do not match the plan locked before sampling")
    print("Scanning corpus and excluding 858 previous discussions and known titles", flush=True)
    selected, comments, missing = draw(plan, excluded)
    reading, event_counts = sample.render_discussions(selected)
    reading = reading.decode().replace("证据引用只从发言正文复制。", "本轮只填讨论表。", 1)
    reading = reading.replace("AfD 正式标注阅读材料", "AfD 独立盲标阅读材料 · time_holdout_v2", 1).encode()
    guide = (ROOT / prior.GUIDE).read_bytes().replace(
        "独立盲标指南".encode(), "独立盲标指南 · time_holdout_v2".encode(), 1)
    manifest = {
        "plan_sha256": sha(locked), "excluded_discussions": excluded, "missing_title_ids": missing,
        "selected": [{**asdict(x), "n_comments": comments[x.discussion_id]} for x in selected],
        "event_counts": event_counts, "methods": list(METHODS),
        "reading_sha256": sha(reading), "guide_sha256": sha(guide),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".timing_v2_") as tmp:
        stage = Path(tmp) / "packet"
        stage.mkdir()
        private = stage / "coordinator"
        private.mkdir(mode=0o700)
        (private / "plan.json").write_bytes(locked)
        for name, expected in plan["input_sha256"].items():
            if name.startswith(("src/", "docs/", "scripts/")):
                src = (ROOT / name).read_bytes()
                require(sha(src) == expected, f"Source changed: {name}")
                path = private / "code" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(src)
        prior.write_packets(stage, selected, reading, guide)
        check_packets(stage)
        raw = packet_events(stage, ROOT / sample.RAW, manifest)
        by_id = defaultdict(list)
        for (did, _), row in raw.items():
            by_id[did].append(row)
        for item in selected:
            rows = by_id[item.discussion_id]
            require(sum(r["meta"]["type"] == "non-voting comment" for r in rows)
                    == comments[item.discussion_id], "Comment count changed")
            require(sum(r["meta"]["type"] == "vote" and r["meta"].get("label") in sample.VOTES for r in rows)
                    == item.n_votes, "Vote count changed")
        print("Verified both blank packets against raw text and timestamps. Computing blind predictions.", flush=True)
        results = {x.discussion_id: predict(x.discussion_id, by_id[x.discussion_id]) for x in selected}
        require(len(results) == SIZE and sum(map(len, results.values())) == 4 * SIZE, "Incomplete predictions")
        predictions = encoded(results)
        (private / "predictions.json").write_bytes(predictions)
        manifest["predictions_sha256"] = sha(predictions)
        (private / "manifest.json").write_bytes(encoded(manifest))
        commit = {"plan_sha256": sha(locked), "n_discussions": SIZE, "n_predictions": 4 * SIZE,
                  "sha256": {f: digest(stage / f) for f in COMMITTED}}
        (stage / "commitment.json").write_bytes(encoded(commit))
        (stage / "status.txt").write_text(
            "time_holdout_v2 盲预测完成，200 场，4 个预定版本，共 800 条记录（含未返回）。\n"
            "两份盲标材料包已核查，尚未评分。仅向各自标注者分发 for_A.zip 和 for_B.zip。\n"
            "请将完成的 A_discussion_labels.csv、B_discussion_labels.csv 交回本目录，勿覆盖原压缩包。\n"
            "标注与仲裁人员在锁定人工结果前请勿访问 coordinator 目录。\n", encoding="utf-8")
        verify(stage)
        require(not out.exists() and not out.is_symlink(), "Refusing to replace existing results")
        stage.rename(out)
    print(f"Blind predictions complete. {SIZE} discussions, {SIZE * 4} records. Awaiting independent labels.")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lock-plan", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.lock_plan:
        lock_plan()
    elif args.verify:
        verify(args.out)
        print("Verified locked plan, code snapshots, blinded packets and prediction commitments.")
    else:
        run(args.out)
