"""Read-only validation of the public AfD timing packets and optional A/B submissions."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile


DEFAULT = Path(__file__).resolve().parents[1] / "data/afd/time_holdout_v2"
HEADER = ("discussion_id annotator_id direction interval_status interval_start_event_id "
          "interval_end_event_id confidence note").split()
CROSS = "cross_round_record"
EVENT = re.compile(r"\*\*(\d+) · (\S+) · (P\d+) · [^\n]+\*\*")


def _read(packet, name):
    path = packet / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"缺少常规文件 {name}")
    return path.read_bytes()


def _text(data, name):
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{name} 需要 UTF-8 编码") from None


def _discussions(reading):
    events, speakers, seen = {}, {}, set()
    current = None
    for line in reading.splitlines():
        if heading := re.fullmatch(r"## 讨论 (\d+)", line):
            current = heading[1]
            if current in events:
                raise ValueError("阅读材料中有重复讨论")
            events[current], speakers[current] = {}, set()
        elif match := EVENT.fullmatch(line):
            eid, stamp, author = match.groups()
            try:
                t = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            except ValueError:
                raise ValueError("阅读材料中发言时间格式错误") from None
            if current is None or eid in seen or t.utcoffset() != timedelta(0):
                raise ValueError("阅读材料中发言归属、编号或 UTC 时间错误")
            seen.add(eid)
            events[current][eid] = t
            speakers[current].add(author)
    if len(events) != 200 or not all(events.values()):
        raise ValueError("阅读材料应含 200 场有发言的讨论")
    return events, speakers


def _judgment(fields, events, speakers, location):
    direction, status, start, end, confidence, note = fields
    if direction in ("delete_to_keep", "keep_to_delete"):
        valid = status in ("located", "uncertain")
    else:
        valid = direction in ("no_clear_flip", "insufficient") and status == "not_applicable"
    if not valid:
        raise ValueError(f"{location} 方向或区间状态错误")
    if status == "located":
        if start not in events or end not in events or events[start] >= events[end]:
            raise ValueError(f"{location} 端点应为本场发言，且终点 UTC 时间严格晚于起点")
    elif start or end:
        raise ValueError(f"{location} 非定位记录须留空两个端点")
    if confidence not in ("high", "medium", "low") or not any(c.isalnum() for c in note.replace(CROSS, "")):
        raise ValueError(f"{location} 置信度或备注理由缺失或无效")
    if (set(re.findall(r"(?<!\d)\d{9}(?!\d)", note)) - events.keys()
            or set(re.findall(r"P\d{2,}", note)) - speakers):
        raise ValueError(f"{location} 备注中有无法在本场核对的发言或参与者编号")
    return direction, status, start, end, CROSS in note, confidence


def _sheet(data, role, events, speakers, *, blank):
    if not data.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{role} 表须为带 BOM 的 UTF-8 CSV")
    try:
        rows = list(csv.reader(StringIO(_text(data, role), newline=""), strict=True))
    except csv.Error:
        raise ValueError(f"{role} 表 CSV 格式错误") from None
    if len(rows) != 201 or rows[0] != HEADER:
        raise ValueError(f"{role} 表须保留原表头和 200 行")
    results = []
    for i, did in enumerate(events, 1):
        row = rows[i]
        location = f"{role} 表第 {i + 1} 行"
        if len(row) != len(HEADER) or row[:2] != [did, role]:
            raise ValueError(f"{location} 列数、讨论顺序或标注者错误")
        if blank:
            if any(row[2:]):
                raise ValueError(f"{location} 模板应为空白")
        else:
            results.append(_judgment(row[2:], events[did], speakers[did], location))
    return results


def _packets(packet):
    shared = {name: _read(packet, name) for name in ("README.md", "discussions.md")}
    if not _text(shared["README.md"], "README.md").strip():
        raise ValueError("缺少标注指南内容")
    events, speakers = _discussions(_text(shared["discussions.md"], "discussions.md"))
    for role in "AB":
        filename = f"{role}_discussion_labels.csv"
        try:
            with ZipFile(BytesIO(_read(packet, f"for_{role}.zip"))) as archive:
                if sorted(archive.namelist()) != sorted([*shared, filename]):
                    raise ValueError(f"{role} 包文件清单错误")
                if any(archive.read(name) != data for name, data in shared.items()):
                    raise ValueError(f"{role} 包阅读材料或指南不一致")
                _sheet(archive.read(filename), role, events, speakers, blank=True)
        except (BadZipFile, RuntimeError):
            raise ValueError(f"{role} 包损坏或无法读取") from None
    return events, speakers


def check_packets(packet: Path) -> dict[str, int]:
    """Validate only the two release ZIPs and their shared public materials."""
    events, _ = _packets(packet)
    return {"packets": 2, "discussions": len(events)}


def check_submissions(packet: Path) -> dict[str, int]:
    events, speakers = _packets(packet)
    a, b = [_sheet(_read(packet, f"{role}_discussion_labels.csv"), role, events, speakers, blank=False)
            for role in "AB"]
    pairs = list(zip(a, b, strict=True))
    return {
        "discussions": len(pairs),
        "direction_disagreements": sum(x[0] != y[0] for x, y in pairs),
        "status_disagreements": sum(x[1] != y[1] for x, y in pairs),
        "endpoint_disagreements_when_both_located": sum(
            x[1] == y[1] == "located" and x[2:4] != y[2:4] for x, y in pairs),
        "cross_round_disagreements": sum(x[4] != y[4] for x, y in pairs),
        "confidence_disagreements": sum(x[5] != y[5] for x, y in pairs),
        "discussions_to_review": sum(x[:5] != y[:5] for x, y in pairs),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=DEFAULT)
    parser.add_argument("--packets-only", action="store_true", help="只检查发布包，无需交表")
    args = parser.parse_args()
    try:
        print(json.dumps((check_packets if args.packets_only else check_submissions)(args.packet), indent=2))
    except ValueError as exc:
        parser.error(str(exc))
