"""Evaluate the historical AfD detectors against confirmed pilot directions and intervals."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from compare_afd_detectors import Detection, Settings, bic, cusum
from kgor.changepoint import days_between
from kgor.data.afd import VOTE_TO_STANCE
from kgor.eval.metrics import accuracy, confusion, macro_f1
from kgor.schema import Observation, Query, format_time, parse_time


PILOT = Path("data/afd/annotation_pilot_v1/independent")
WORKBOOK = "adjudicated_discussion_labels.xlsx"
READING = "discussions_human.md"
XLSX = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
DIRECTIONS = {"none": "no_clear_flip", "pos_to_neg": "delete_to_keep", "neg_to_pos": "keep_to_delete"}
UNKNOWN_TIME = parse_time(-1)


def read_confirmed_rows(path: Path, content: bytes, required: set[str]) -> list[dict[str, str]]:
    """Read text and numeric IDs from the pilot's one-sheet workbook."""
    with ZipFile(BytesIO(content)) as book:
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            for item in ET.fromstring(book.read("xl/sharedStrings.xml")):
                shared.append("".join(node.text or "" for node in item.iter(f"{XLSX}t")))
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall(f"{XLSX}sheetData/{XLSX}row"):
        record = {}
        for cell in row:
            column = cell.attrib["r"].rstrip("0123456789")
            value = cell.findtext(f"{XLSX}v", default="")
            if cell.get("t") == "s":
                value = shared[int(value)]
            elif cell.get("t") == "inlineStr":
                value = "".join(node.text or "" for node in cell.iter(f"{XLSX}t"))
            record[column] = value
        rows.append(record)
    required = required | {"human_confirmation_status"}
    fields = {column: name for column, name in rows[0].items() if name in required}
    if set(fields.values()) != required:
        raise ValueError(f"{path}: missing fields {required - set(fields.values())}")
    records = []
    for row in rows[1:]:
        if not any(row.values()):
            continue
        record = {name: row.get(column, "") for column, name in fields.items()}
        if record["human_confirmation_status"] != "confirmed":
            raise ValueError(f"{path}: unconfirmed discussion {record['discussion_id']}")
        records.append(record)
    return records


def read_confirmed_labels(path: Path, content: bytes) -> dict[str, dict[str, str]]:
    required = {
        "discussion_id", "direction", "source_scope", "source_sha256", "interval_status",
        "interval_start_event_id", "interval_end_event_id",
    }
    records = read_confirmed_rows(path, content, required)
    labels = {r["discussion_id"]: r for r in records}
    if len(labels) != len(records):
        raise ValueError(f"{path}: duplicate discussions")
    return labels


def read_event_times(content: bytes) -> dict[str, dict[str, datetime]]:
    discussions = {}
    for line in content.decode("utf-8").splitlines():
        if heading := re.fullmatch(r"## 讨论 (\d+)", line):
            events = discussions.setdefault(heading[1], {})
        elif header := re.fullmatch(r"\*\*(\d+) · (\S+) · P\d+ · [^\n]+\*\*", line):
            events[header[1]] = parse_time(header[2])
    return discussions


def scoped_event_times(events: dict[str, datetime], scope: str) -> dict[str, datetime]:
    dated = {eid: t for eid, t in events.items() if t != UNKNOWN_TIME}
    if reopened := re.fullmatch(r"reopened_round_(\d{4}-\d{2})_only", scope):
        return {eid: t for eid, t in dated.items() if t.strftime("%Y-%m") == reopened[1]}
    if scope != "single_discussion":
        raise ValueError(f"Unsupported within-round evaluation scope {scope}")
    return dated


def read_utterances(path: Path, discussions: dict[str, dict[str, datetime]]) -> dict[str, list[dict]]:
    expected = {eid: (discussion, time) for discussion, events in discussions.items()
                for eid, time in events.items()}
    utterances = defaultdict(list)
    row_id = re.compile(rb'^\s*\{\s*"id"\s*:\s*"(\d+)"')
    with path.open("rb") as handle:
        for line in handle:
            match = row_id.match(line)
            if not match:
                continue
            eid = match[1].decode("ascii")
            if eid not in expected:
                continue
            discussion, time = expected.pop(eid)
            row = json.loads(line)
            if row["conversation_id"] != discussion or parse_time(row["timestamp"]) != time:
                raise ValueError(f"{eid}: source discussion or timestamp does not match the packet")
            utterances[discussion].append(row)
            if not expected:
                break
    if expected:
        raise ValueError(f"{path}: missing {len(expected)} pilot events, e.g. {next(iter(expected))}")
    return utterances


def read_votes(path: Path, discussions: dict[str, dict[str, datetime]]) -> dict[str, list[Observation]]:
    vote_series = defaultdict(list)
    for discussion, utterances in read_utterances(path, discussions).items():
        for row in utterances:
            eid = row["id"]
            time = discussions[discussion][eid]
            meta = row.get("meta") or {}
            if meta.get("type") == "vote" and meta.get("label") in VOTE_TO_STANCE:
                vote_series[discussion].append(Observation(
                    obs_id=eid, author_id=row.get("speaker") or "anon", subject_id="community",
                    object_id=discussion, stance=VOTE_TO_STANCE[meta["label"]],
                    published_at=time, available_at=time, event_refs=[eid],
                ))
    return vote_series


def score(rows: list[dict]) -> dict:
    labels, predictions = zip(*((r["gold_direction"], r["pred_direction"]) for r in rows))
    classes = list(DIRECTIONS.values())
    located = [r for r in rows if r["gold_start"] is not None]
    returned = [r for r in located if r["pred_time"] is not None]
    distances = [max(0.0, days_between(r["gold_start"], r["pred_time"]),
                     days_between(r["pred_time"], r["gold_end"])) for r in returned]
    hits = sum(error == 0.0 and r["pred_direction"] == r["gold_direction"]
               for r, error in zip(returned, distances))
    return {
        **macro_f1(labels, predictions, classes),
        "accuracy": accuracy(labels, predictions),
        "confusion": confusion(labels, predictions, classes),
        "located_reference_count": len(located),
        "returned_times": len(returned),
        "direction_and_interval_hits": hits,
        "mean_distance_to_interval_days_when_time_returned": float(np.mean(distances)) if distances else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--raw", type=Path, default=Path("raw/wiki-articles-for-deletion-corpus/utterances.jsonl"))
    parser.add_argument("--historical-settings", type=Path, default=Path("cache/afd_compare.iZcTu8/metrics.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")

    workbook = args.pilot / WORKBOOK
    workbook_content = workbook.read_bytes()
    labels = read_confirmed_labels(workbook, workbook_content)
    content = (args.pilot / READING).read_bytes()
    reading_sha = hashlib.sha256(content).hexdigest()
    packet = read_event_times(content)
    if labels.keys() != packet.keys() or {r["source_sha256"] for r in labels.values()} != {reading_sha}:
        raise ValueError("Confirmed labels do not match the reading packet")
    historical = json.loads(args.historical_settings.read_text())
    settings = Settings(**historical["settings"])
    alpha = float(historical["selected_alpha"])
    rng = np.random.default_rng(settings.seed)
    eligible = {}
    excluded = {}
    for discussion, label in labels.items():
        direction, scope = label["direction"], label["source_scope"]
        if direction == "insufficient" or scope == "cross_round_record":
            excluded[discussion] = "insufficient" if direction == "insufficient" else scope
            continue
        if direction not in DIRECTIONS.values():
            raise ValueError(f"{discussion}: unknown direction {direction}")
        eligible[discussion] = scoped_event_times(packet[discussion], scope)

    print(f"Reading normalized keep/delete votes for {len(eligible)} eligible discussions", flush=True)
    votes = read_votes(args.raw, eligible)
    rows_by_method = defaultdict(list)
    for discussion, events in eligible.items():
        start, end = min(events.values()), max(events.values())
        query = Query(discussion, "community", discussion, start, end, end)
        query.validate()
        observations = votes[discussion]
        scan, p = cusum(observations, settings, rng)
        predictions = {
            "always_no_clear_flip": Detection(),
            "bic": bic(observations, query, settings, keep_first_bin=False),
            "bic_keep_first_bin": bic(observations, query, settings, keep_first_bin=True),
            "cusum": scan if p <= alpha else Detection(),
        }
        label = labels[discussion]
        gold_start = gold_end = None
        if label["interval_status"] == "located":
            gold_start = events[label["interval_start_event_id"]]
            gold_end = events[label["interval_end_event_id"]]
            if gold_start >= gold_end:
                raise ValueError(f"{discussion}: reversed reference interval")
        for method, pred in predictions.items():
            rows_by_method[method].append({
                "discussion_id": discussion, "method": method, "n_votes": len(observations),
                "gold_direction": label["direction"], "gold_start": gold_start, "gold_end": gold_end,
                "pred_direction": DIRECTIONS[pred.label], "pred_time": pred.time,
                "cusum_p": p if method == "cusum" else None,
            })

    scores = {method: score(rows) for method, rows in rows_by_method.items()}
    report = {
        "workbook": str(workbook), "workbook_sha256": hashlib.sha256(workbook_content).hexdigest(),
        "reading_sha256": reading_sha, "raw_utterances": str(args.raw),
        "historical_settings": str(args.historical_settings), "settings": historical["settings"],
        "cusum_alpha": alpha, "excluded": excluded, "scores": scores,
    }
    args.out.mkdir(parents=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.out / "per_discussion.csv").open("w", encoding="utf-8", newline="") as out:
        rows = [row for values in rows_by_method.values() for row in values]
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: format_time(v) if isinstance(v, datetime) else v for k, v in row.items()} for row in rows)
    summary = ["# AfD pilot detector evaluation", "",
               f"{len(eligible)} direction cases, {len(excluded)} excluded. Historical CUSUM alpha {alpha:g}.", "",
               "| Method | Macro-F1 | Accuracy | Time returned | Correct direction and interval hit |",
               "|---|---:|---:|---:|---:|"]
    for method, m in scores.items():
        n = m["located_reference_count"]
        summary.append(f"| {method} | {m['macro_f1']:.4f} | {m['accuracy']:.4f} | "
                       f"{m['returned_times']}/{n} | {m['direction_and_interval_hits']}/{n} |")
    text = "\n".join(summary) + "\n"
    (args.out / "summary.md").write_text(text)
    print(text, end="")
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
