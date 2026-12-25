"""Prepare independent, blinded AfD timing packets and commit to two predictions per discussion."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import build_afd_formal_annotation as sample
import eval_afd_time_v2 as timing
from freeze_afd_formal_labels import packet_events
from kgor.afd_time_v2 import compare_time_variants
from kgor.schema import Observation, format_time, parse_time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data/afd/time_holdout_v1"
FORMAL = "data/afd/formal_test_v1/coordinator_manifest.json"
LOCK = "cache/afd_time_v2.AG53t3/pilot/manifest.json"
PROTOCOL = "docs/AFD-TIME-HOLDOUT.md"
GUIDE = "docs/AFD-TIME-HOLDOUT-GUIDE.md"
METHODS = ("cusum_m2_sustained", "guarded_context")
SEED = 20261215
QUOTA = 25


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inputs():
    pinned = {
        FORMAL: "8680e62fc49bea1bba48055364228eedd7c43fd6f60447f1876aa232fd33aad9",
        LOCK: "0f5708dd46143929a4f77c8257845a75155af92d6e0659bbe152c1e90e07490f",
        "scripts/build_afd_formal_annotation.py": "95de80637f82df08706f3106accb08b896ee8aae5f0f77b2c76560786dd65974",
    }
    formal = json.loads((ROOT / FORMAL).read_bytes())
    pinned.update({name: formal["input_sha256"][name]
                   for name in (sample.RAW, sample.ARCHIVE, sample.PILOT, sample.HISTORY)})
    pinned.update({k.removeprefix("code/"): v for k, v in json.loads((ROOT / LOCK).read_bytes()).items()
                   if k.startswith(("code/src/", "code/scripts/"))})
    for name, expected in pinned.items():
        if name != sample.RAW and timing.dev.digest(ROOT / name) != expected:
            raise ValueError(f"Source or historical input changed: {name}")
    excluded = sample.exclusions()
    if excluded != formal["excluded_discussions"]:
        raise ValueError("Historical and pilot exclusion lists differ")
    excluded.update({row["discussion_id"]: "formal_v1" for row in formal["selected"]})
    if len(excluded) != 658:
        raise ValueError("Unexpected number of prior discussions")
    return excluded, pinned


def order(did, purpose):
    key = f"afd-time-holdout-v1\0{SEED}\0{purpose}\0{did}"
    return sha(key.encode()), int(did)


def draw(excluded, expected_sha):
    """Rebuild the v1 title frame minus its 200 selected titles. No detector sees this step."""
    titles = sample.titles_from_archive()
    prior_titles = {sample.normalize(titles[did]) for did in excluded if did in titles}
    digest = hashlib.sha256()
    by_title = {}
    with (ROOT / sample.RAW).open("rb") as handle:
        for did, records in groupby(sample.located_rows(handle, digest), lambda x: str(x[2]["conversation_id"])):
            if did in excluded or did not in titles:
                continue
            title = sample.normalize(titles[did])
            if title in prior_titles:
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
            if title in by_title and sample.ordering_key(did, "title") >= sample.ordering_key(
                    by_title[title][0].discussion_id, "title"):
                continue
            item = sample.Candidate(did, titles[did], title, sample.proxy_stratum(votes),
                                    len(rows), len(votes), block[0][0], block[-1][1])
            count = sum(r["meta"]["type"] == "non-voting comment" for r in rows)
            by_title[title] = (item, count)
    if digest.hexdigest() != expected_sha:
        raise ValueError("Raw corpus differs from the historical archive")
    strata = Counter(item.stratum for item, _ in by_title.values())
    if strata != {k: v - sample.PER_STRATUM for k, v in sample.EXPECTED_FRAME.items()}:
        raise ValueError("Unexpected title population after excluding prior samples")
    cells = defaultdict(list)
    for item, count in by_title.values():
        cells[item.stratum + ("_3plus_comments" if count >= 3 else "_0to2_comments")].append(item)
    if len(cells) != 8 or min(map(len, cells.values())) < QUOTA:
        raise ValueError("Insufficient candidates in one or more strata")
    selected = [x for cell in cells.values() for x in sorted(
        cell, key=lambda y: order(y.discussion_id, "sample"))[:QUOTA]]
    selected.sort(key=lambda x: order(x.discussion_id, "reading"))
    if (len({x.discussion_id for x in selected}) != 200 or len({x.normalized_title for x in selected}) != 200
            or any(x.discussion_id in excluded or x.normalized_title in prior_titles for x in selected)):
        raise ValueError("Overlapping samples or duplicate titles")
    return selected, {k: len(v) for k, v in cells.items()}, {x.discussion_id: by_title[x.normalized_title][1]
                                                           for x in selected}


def predict(did, rows):
    """Use raw event and speaker IDs, exactly as in the v2 development pipeline."""
    ordered = sorted(rows, key=lambda row: (row["timestamp"], str(row["id"])))
    events = {}
    observations = []
    for row in ordered:
        eid = str(row["id"])
        if str(row["conversation_id"]) != did or eid in events:
            raise ValueError("Foreign or duplicate event")
        events[eid] = t = parse_time(row["timestamp"])
        meta = row["meta"]
        if meta["type"] == "vote" and meta.get("label") in sample.VOTES:
            observations.append(Observation(eid, row.get("speaker") or "anon", "community", did,
                                            sample.VOTES[meta["label"]], t, t, [eid]))
    comments, struck = timing.read_context(ordered, events, observations)
    scans = compare_time_variants(observations, comments=comments, struck_ids=struck)
    before, after = (scans[m] for m in METHODS)
    if before.label != after.label or (before.time is None) != (after.time is None):
        raise ValueError("Guarded timing changed a return decision or direction")
    return {m: {"direction": timing.dev.pilot.DIRECTIONS[scans[m].label],
                "time": format_time(scans[m].time) if scans[m].time is not None else None}
            for m in METHODS}


def write_packets(stage, selected, reading, guide):
    (stage / "README.md").write_bytes(guide)
    (stage / "discussions.md").write_bytes(reading)
    for role in "AB":
        filename = f"{role}_discussion_labels.csv"
        sheet = sample.blank_csv(sample.DISCUSSION_FIELDS, (
            [item.discussion_id, role, *[""] * 6] for item in selected))
        with ZipFile(stage / f"for_{role}.zip", "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("README.md", guide)
            archive.writestr("discussions.md", reading)
            archive.writestr(filename, sheet)


def run(out: Path):
    if out.exists() or out.is_symlink():
        raise ValueError(f"Output exists. Keeping existing packets and results: {out}")
    print("Checking previous sample and frozen detector code", flush=True)
    excluded, pinned = inputs()
    guide = (ROOT / GUIDE).read_bytes()
    protocol = (ROOT / PROTOCOL).read_bytes()
    script = Path(__file__).resolve().read_bytes()
    print("Scanning the corpus and excluding 658 previous discussions and known titles", flush=True)
    selected, counts, comments = draw(excluded, pinned[sample.RAW])
    reading, event_counts = sample.render_discussions(selected)
    reading = reading.decode().replace("证据引用只从发言正文复制。", "本轮只填讨论表。", 1).encode()
    manifest = {
        "seed": SEED, "per_cell": QUOTA, "eligible": counts, "excluded_discussions": excluded,
        "selected": [{**asdict(x), "n_comments": comments[x.discussion_id]} for x in selected],
        "event_counts": event_counts, "methods": METHODS, "input_sha256": pinned,
        "protocol_sha256": sha(protocol), "script_sha256": sha(script),
        "guide_sha256": sha(guide), "reading_sha256": sha(reading),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".timing_") as tmp:
        stage = Path(tmp) / "packet"
        stage.mkdir()
        write_packets(stage, selected, reading, guide)
        events = packet_events(stage, ROOT / sample.RAW, manifest)
        rows = defaultdict(list)
        for (did, _), event in events.items():
            rows[did].append(event)
        print("Running both frozen timing methods without labels", flush=True)
        results = {x.discussion_id: predict(x.discussion_id, rows[x.discussion_id]) for x in selected}
        if len(results) != 200 or any(set(pair) != set(METHODS) for pair in results.values()):
            raise ValueError("Incomplete predictions")
        if (Path(__file__).resolve().read_bytes() != script or (ROOT / PROTOCOL).read_bytes() != protocol
                or any(timing.dev.digest(ROOT / name) != value for name, value in pinned.items()
                       if name.startswith(("scripts/", "src/")))):
            raise ValueError("Protocol or code changed during the run")
        private = stage / "coordinator"
        private.mkdir(mode=0o700)
        predictions = (json.dumps(results, sort_keys=True, indent=2) + "\n").encode()
        (private / "predictions.json").write_bytes(predictions)
        (private / "protocol.md").write_bytes(protocol)
        (private / Path(__file__).name).write_bytes(script)
        manifest["predictions_sha256"] = sha(predictions)
        (private / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        (stage / "status.txt").write_text(
            "盲预测完成，200 场新讨论，两个固定版本，共 400 条预测记录（含未返回）。\n"
            "仅将 for_A.zip 和 for_B.zip 分别交给 A、B。标注及仲裁完成前请勿查看 coordinator 内的预测。\n"
            "当前没有新人工标签，尚未评分。\n", encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise ValueError(f"Output exists: {out}")
        stage.rename(out)
    print(f"Blind predictions complete. 200 discussions, 400 records. Awaiting human labels.\n{out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    run(parser.parse_args().out)
