"""Lock the audited AfD time holdout v1 submissions without access to model outputs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from build_afd_formal_annotation import DISCUSSION_FIELDS, ROOT
from freeze_afd_formal_labels import CORE, FLIPS, indexed, require, sha

PACKET = ROOT / "data/afd/time_holdout_v1"
FROZEN = PACKET / "frozen_labels_v1"
REVIEW = "adjudication_v1/"
CONFIRMED = REVIEW + "discussion_adjudication_confirmed.csv"
TEMPLATE = REVIEW + "discussion_adjudication.csv"
AUDIT = REVIEW + "audit_metrics.json"
# The audit was regenerated from both original submissions before adjudication was merged.
PINS = {
    AUDIT: "8103cacea192a29ec4b20dc78e99a796891f03c7cba5a7faa6aacd7655b582d4",
    TEMPLATE: "68e8470f438a2736073a4eb62becc9baef0f5b6d5e4d91ef7c09f2bf080820b9",
    REVIEW + "review_cases.md": "d96293606f4d6c0017cf556fc3733a4f955c36d81fa9802cb6a33ed2c9401235",
}
DECISIONS = ["discussion_id", "review_issue", *("final_" + k for k in DISCUSSION_FIELDS[2:])]


def table(data, fields):
    require(data.startswith(b"\xef\xbb\xbf"), "Expected UTF-8 BOM")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    require(reader.fieldnames == fields, "Unexpected columns")
    rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows), "Malformed row")
    return indexed(rows)


def reading(data):
    events, speakers = defaultdict(dict), defaultdict(set)
    for line in data.decode().splitlines():
        if m := re.fullmatch(r"## 讨论 (\d+)", line):
            did = m[1]
        elif m := re.fullmatch(r"\*\*(\d+) · (\S+) · (P\d+) · [^*]+\*\*", line):
            stamp = datetime.fromisoformat(m[2])
            require(stamp.utcoffset() == timedelta(0) and m[1] not in events[did], "Bad event")
            events[did][m[1]] = stamp
            speakers[did].add(m[3])
    return events, speakers


def validate(did, row, times, people):
    direction, status, start, end = (row[k] for k in CORE)
    require(direction in FLIPS | {"no_clear_flip", "insufficient"}, f"{did}: direction")
    allowed = {"located", "uncertain"} if direction in FLIPS else {"not_applicable"}
    require(status in allowed, f"{did}: direction and interval status disagree")
    require(row["confidence"] in {"high", "medium", "low"}, f"{did}: confidence")
    note = row["note"]
    require(note and note == note.strip() and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]", note),
            f"{did}: missing or corrupted note")
    require(set(re.findall(r"(?<!\d)\d{9}(?!\d)", note)) <= times.keys()
            and set(re.findall(r"P\d{2,}", note)) <= people, f"{did}: foreign reference")
    if status == "located":
        require(start in times and end in times and times[start] < times[end], f"{did}: invalid endpoints")
    else:
        require(not start and not end, f"{did}: endpoints must be blank")


def merge(files, audit):
    a, b = [table(files[f"{role}_discussion_labels.csv"], DISCUSSION_FIELDS) for role in "AB"]
    template, final = [table(files[k], DECISIONS) for k in (TEMPLATE, CONFIRMED)]
    events, people = reading(files["discussions.md"])
    require(list(a) == list(b) == list(events) and len(a) == 200, "Reading order or coverage")
    require(list(template) == list(final) == audit["review_ids"], "Missing, extra or reordered decisions")
    rows = []
    for did in a:
        left, right = a[did], b[did]
        agree = all(left[k] == right[k] for k in CORE)
        require(agree == (did not in final), f"{did}: mismatch with original disputes")
        if agree:
            require(("cross_round_record" in left["note"]) == ("cross_round_record" in right["note"]),
                    f"{did}: unresolved round scope")
            chosen = left
            source = "agreement"
        else:
            require(template[did]["review_issue"] == final[did]["review_issue"], f"{did}: issue changed")
            chosen = {k: final[did]["final_" + k] for k in DISCUSSION_FIELDS[2:]}
            source = next((role for role, r in (("A", left), ("B", right))
                           if all(r[k] == chosen[k] for k in CORE)), "new")
        validate(did, chosen, events[did], people[did])
        cross = "cross_round_record" in chosen["note"]
        excluded = cross or chosen["direction"] == "insufficient"
        start, end = (events[did][chosen[k]].isoformat() if chosen[k] else "" for k in CORE[2:])
        rows.append({
            "discussion_id": did, "core_match": source, **{k: chosen[k] for k in CORE},
            "start_utc": start, "end_utc": end, "cross_round_record": int(cross),
            "eval_direction": int(not excluded),
            "eval_time": int(not excluded and chosen["interval_status"] == "located"),
            "A_confidence": left["confidence"], "B_confidence": right["confidence"],
            "adjudicated_confidence": "" if agree else chosen["confidence"],
            "adjudication_note": "" if agree else chosen["note"],
        })
    return rows


def run(out):
    require(not out.exists() and not out.is_symlink(), f"Output already exists: {out}")
    files = {k: (PACKET / k).read_bytes() for k in [*PINS, CONFIRMED]}
    require(all(sha(files[k]) == v for k, v in PINS.items()), "Review materials changed")
    audit = json.loads(files[AUDIT])
    for name, expected in audit["input_sha256"].items():
        files[name] = (PACKET / name).read_bytes()
        require(sha(files[name]) == expected, f"Audited input changed: {name}")
        if name.endswith(".csv"):
            require((PACKET / REVIEW / "original_submissions" / name).read_bytes() == files[name],
                    f"Archived submission changed: {name}")
    rows = merge(files, audit)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    labels = stream.getvalue().encode("utf-8-sig")
    script = Path(__file__).resolve()
    copies = {k: v for k, v in files.items() if k.endswith((".csv", ".json"))}
    manifest = {
        "input_sha256": {k: sha(v) for k, v in files.items()},
        "labels_sha256": sha(labels), "script_sha256": sha(script.read_bytes()),
        "protocol_sha256": sha((ROOT / "docs/AFD-TIME-HOLDOUT.md").read_bytes()),
        "counts": {key: Counter(r[key] for r in rows) for key in
                   ("core_match", "direction", "interval_status", "eval_direction", "eval_time")},
        "excluded_ids": [r["discussion_id"] for r in rows if not r["eval_direction"]],
        "uncertain_ids": [r["discussion_id"] for r in rows if r["interval_status"] == "uncertain"],
    }
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "frozen"
        for name, data in copies.items():
            dest = stage / "inputs" / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(data)
        (stage / "discussion_labels.csv").write_bytes(labels)
        (stage / script.name).write_bytes(script.read_bytes())
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        require(all((PACKET / k).read_bytes() == v for k, v in files.items()), "Input changed during freeze")
        require(not out.exists() and not out.is_symlink(), "Output exists")
        stage.rename(out)
    print(json.dumps(manifest["counts"]))
    print(out, manifest["labels_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FROZEN)
    run(parser.parse_args().out)
