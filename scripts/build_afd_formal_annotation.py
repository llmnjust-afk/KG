"""Freeze the AfD v1 test discussions and generate two blank annotation packets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
RAW = "raw/wiki-articles-for-deletion-corpus/utterances.jsonl"
ARCHIVE = "raw/afd.zip"
HISTORY = "data/afd/queries.jsonl"
PILOT = "data/afd/annotation_pilot_v1/coordinator_manifest.json"
PROTOCOL = "docs/AFD-FORMAL-TEST-V1.md"
GUIDE = "docs/AFD-FORMAL-ANNOTATION-GUIDE.md"
SEED = 20261209
PER_STRATUM = 50
EXPECTED_FRAME = {"proxy_delete_to_keep": 3134, "proxy_keep_to_delete": 1002,
                  "proxy_no_flip": 13691, "sparse_4_9": 128569}
KINDS = {"nomination": "提名", "vote": "投票发言", "non-voting comment": "评论"}
VOTES = {"delete": 1, "keep": -1}
TITLE_PATTERN = re.compile(
    rb'"(\d+)"\s*:\s*\{\s*"meta"\s*:\s*\{\s*"article_title"\s*:\s*("(?:[^"\\]|\\.)*"|null)'
)
OPTION = r"(?:(?:very\s+)?weak\s+|strong\s+|speedy\s+|soft\s+|definite\s+)?(?:keep|delete|merge|redirect|userfy|rename|move|neutral|transwiki)"
VOTE_HINT = re.compile(rf"{OPTION}(?:\s*(?:/|\bor\b|\band\b)\s*{OPTION})*[.!,:]?", re.I)
STRUCK_HINT = re.compile(r"<(s|del|strike)>\s*(.*?)\s*</\1>", re.I)
BODY_STRIKE = re.compile(r"<(?:s|del|strike)(?:\s[^>]*)?>", re.I)
DISCUSSION_FIELDS = "discussion_id annotator_id direction interval_status interval_start_event_id interval_end_event_id confidence note".split()
EVIDENCE_FIELDS = "discussion_id annotator_id event_id role strength excerpt reason".split()


@dataclass(frozen=True)
class Candidate:
    discussion_id: str
    article_title: str
    normalized_title: str
    stratum: str
    n_events: int
    n_votes: int
    byte_start: int
    byte_end: int


def ordering_key(discussion: str, purpose: str) -> tuple[bytes, int]:
    key = f"afd-formal-v1\0{SEED}\0{purpose}\0{discussion}".encode("utf-8")
    return hashlib.sha256(key).digest(), int(discussion)


def titles_from_archive() -> dict[str, str]:
    with ZipFile(ROOT / ARCHIVE) as archive:
        content = archive.read("wiki-articles-for-deletion-corpus/conversations.json")
    titles = {}
    for match in TITLE_PATTERN.finditer(content):
        title = json.loads(match[2])
        if isinstance(title, str) and normalize(title):
            titles[match[1].decode("ascii")] = title
    return titles


def normalize(title: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", title).replace("_", " ").casefold().split())


def exclusions() -> dict[str, str]:
    original = {json.loads(line)["object_id"].removeprefix("afd:"): "historical"
                for line in (ROOT / HISTORY).read_text().splitlines() if line.strip()}
    manifest = json.loads((ROOT / PILOT).read_bytes())
    assert len(original) == 400
    for stage, n in (("practice", 8), ("independent", 50)):
        ids = {str(row["discussion_id"]) for row in manifest[stage]}
        if len(ids) != n or original.keys() & ids:
            raise ValueError(f"Unexpected duplicate or count in the {stage} exclusions")
        original.update(dict.fromkeys(ids, stage))
    return original


def usable(row: dict) -> bool:
    time = row.get("timestamp")
    return (isinstance(time, (int, float)) and math.isfinite(time) and time >= 0
            and (row.get("meta") or {}).get("type") in KINDS and bool((row.get("text") or "").strip()))


def proxy_stratum(votes: list[tuple[float, str, int]]) -> str:
    if len(votes) < 10:
        return "sparse_4_9"
    k = max(1, round(0.3 * len(votes)))
    votes.sort()
    left, right = sum(v[2] for v in votes[:k]), sum(v[2] for v in votes[-k:])
    if left > 0 and right < 0:
        return "proxy_delete_to_keep"
    if left < 0 and right > 0:
        return "proxy_keep_to_delete"
    return "proxy_no_flip"


def located_rows(handle, digest):
    offset = 0
    for line in handle:
        digest.update(line)
        end = offset + len(line)
        yield offset, end, json.loads(line)
        offset = end


def scan_sample(titles: dict[str, str], excluded: dict[str, str]) -> tuple[list[Candidate], dict, str]:
    old_titles = {normalize(titles[did]) for did in excluded if did in titles}
    representatives = {}
    digest = hashlib.sha256()
    seen = set()
    with (ROOT / RAW).open("rb") as handle:
        for did, group in groupby(located_rows(handle, digest), key=lambda item: str(item[2]["conversation_id"])):
            if did in seen:
                raise ValueError(f"Raw conversation {did} does not have a contiguous source block")
            seen.add(did)
            title = titles.get(did)
            if did in excluded or title is None or normalize(title) in old_titles:
                continue
            block = list(group)
            kept = [row for _, _, row in block if usable(row)]
            votes = [(row["timestamp"], str(row["id"]), VOTES[row["meta"]["label"]]) for row in kept
                     if row["meta"]["type"] == "vote" and row["meta"].get("label") in VOTES]
            if len(votes) < 4 or len(kept) > 45:
                continue
            times = [row["timestamp"] for row in kept]
            if max(times) - min(times) > 365 * 86400:
                continue
            title_key = normalize(title)
            previous = representatives.get(title_key)
            if previous is None or ordering_key(did, "title") < ordering_key(previous.discussion_id, "title"):
                representatives[title_key] = Candidate(did, title, title_key, proxy_stratum(votes),
                                                       len(kept), len(votes), block[0][0], block[-1][1])
    strata = defaultdict(list)
    for candidate in representatives.values():
        strata[candidate.stratum].append(candidate)
    counts = {name: len(items) for name, items in strata.items()}
    if counts != EXPECTED_FRAME:
        raise ValueError(f"Eligible frame differs from the frozen census: {counts}")
    selected = [row for items in strata.values()
                for row in sorted(items, key=lambda item: ordering_key(item.discussion_id, "sample"))[:PER_STRATUM]]
    selected.sort(key=lambda row: ordering_key(row.discussion_id, "reading"))
    if Counter(row.stratum for row in selected) != dict.fromkeys(EXPECTED_FRAME, PER_STRATUM):
        raise ValueError("Sample does not meet the prespecified quotas")
    if len({row.normalized_title for row in selected}) != len(selected) or any(
        row.discussion_id in excluded or row.normalized_title in old_titles for row in selected
    ):
        raise ValueError("Sample contains a duplicate title or historical overlap")
    return selected, counts, digest.hexdigest()


def vote_hint(meta: dict, body: str) -> str:
    raw = str(meta.get("raw_label") or "").strip()
    if struck := STRUCK_HINT.fullmatch(raw):
        if VOTE_HINT.fullmatch(struck[2]):
            return f"`{struck[2]}`（字段有划线，结合正文核对旧票）"
    if not VOTE_HINT.fullmatch(raw):
        return "待确认（字段含混或不完整）"
    suffix = "（正文有划线，核对旧票与当前表态）" if BODY_STRIKE.search(body) else ""
    return f"`{raw}`{suffix}"


def render_discussions(sample: list[Candidate]) -> tuple[bytes, dict]:
    lines = ["# AfD 正式标注阅读材料（200 场）", "",
             "两位标注者使用同一份材料。每场按 UTC 时间列出发言，参与者编号只在本场有效。", "",
             "先读[标注指南](README.md)。语料提取票型用于辅助理解，证据引用只从发言正文复制。", ""]
    lines.extend(f"- [讨论 {row.discussion_id}](#讨论-{row.discussion_id})" for row in sample)
    lines.append("")
    counts = Counter()
    used_ids = set()
    with (ROOT / RAW).open("rb") as handle:
        for item in sample:
            handle.seek(item.byte_start)
            block = [json.loads(line) for line in handle.read(item.byte_end - item.byte_start).split(b"\n") if line]
            assert all(str(row["conversation_id"]) == item.discussion_id for row in block)
            rows = sorted((row for row in block if usable(row)), key=lambda row: (row["timestamp"], str(row["id"])))
            assert len(rows) == item.n_events
            article = html.escape(" ".join(item.article_title.split()))
            lines.extend([f"## 讨论 {item.discussion_id}", "", f"条目 {article.replace('`', '&#96;')}  ",
                          f"发言数 {item.n_events}", ""])
            participants = {}
            for row in rows:
                event_id = str(row["id"])
                if event_id in used_ids:
                    raise ValueError(f"Repeated event {event_id}")
                used_ids.add(event_id)
                time = datetime.fromtimestamp(row["timestamp"], tz=timezone.utc).isoformat()
                speaker = row.get("speaker") or event_id
                person = participants.setdefault(speaker, f"P{len(participants)+1:02d}")
                meta = row["meta"]
                kind = meta["type"]
                text = row["text"].strip()
                lines.extend([f"**{event_id} · {time} · {person} · {KINDS[kind]}**", ""])
                if kind == "vote":
                    hint = vote_hint(meta, text)
                    lines.extend([f"语料提取票型（辅助） · {hint}", ""])
                    counts["ambiguous_vote_hints"] += hint.startswith("待确认")
                lines.extend(f"> {line}" if line else ">" for line in text.split("\n"))
                lines.append("")
                counts[kind] += 1
    return ("\n".join(lines) + "\n").encode("utf-8"), dict(counts)


def blank_csv(columns: list[str], rows=()) -> bytes:
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(columns)
    writer.writerows(rows)
    return out.getvalue().encode("utf-8-sig")


def write_role_packet(out: Path, role: str, sample: list[Candidate], reading: bytes, guide: bytes) -> str:
    folder = out / f"for_{role}"
    folder.mkdir()
    discussion_csv = f"{role}_discussion_labels.csv"
    evidence_csv = f"{role}_evidence_labels.csv"
    readme = (f"# 标注者 {role} · 200 场 AfD 正式测试\n\n"
              "先读 [README.md](README.md)，再逐场阅读 [discussions.md](discussions.md)。\n\n"
              f"- 每场在 [{discussion_csv}]({discussion_csv}) 填一行判断，共 200 行。\n"
              f"- 每选一条证据，在 [{evidence_csv}]({evidence_csv}) 新增一行，`annotator_id` 填 `{role}`。\n\n"
              "独立完成后，将本人的两张 CSV 交回协调员，保留文件名和原列名。\n").encode()
    files = {
        "START_HERE.md": readme, "README.md": guide, "discussions.md": reading,
        discussion_csv: blank_csv(DISCUSSION_FIELDS, ([row.discussion_id, role, *([""] * 6)] for row in sample)),
        evidence_csv: blank_csv(EVIDENCE_FIELDS),
    }
    (folder / discussion_csv).write_bytes(files[discussion_csv])
    (folder / evidence_csv).write_bytes(files[evidence_csv])
    archive = folder / f"TERGRA_AfD_Formal_Test_{role}.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as outzip:
        for name, payload in files.items():
            outzip.writestr(name, payload)
    return str(archive.relative_to(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/afd/formal_test_v1")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    protocol = (ROOT / PROTOCOL).read_text()
    frozen = dict(re.findall(r"^\| `([^`]+)` \| `([a-f0-9]{64})` \|$", protocol, flags=re.M))
    if not {RAW, ARCHIVE, HISTORY, PILOT, "results/afd2/config.yaml", "cache/afd_compare.iZcTu8/metrics.json"} <= frozen.keys():
        raise ValueError("Missing input fingerprints in the frozen test plan")
    for filename, expected in frozen.items():
        if filename != RAW:
            digest = hashlib.sha256()
            with (ROOT / filename).open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Input changed since the protocol was frozen: {filename}")
    guide = (ROOT / GUIDE).read_bytes()
    excluded = exclusions()
    print("Scanning the raw AfD corpus using the frozen sampling protocol", flush=True)
    sample, counts, raw_hash = scan_sample(titles_from_archive(), excluded)
    if raw_hash != frozen[RAW]:
        raise ValueError("The raw utterance corpus differs from the frozen protocol")
    reading, events = render_discussions(sample)
    manifest = {
        "protocol": PROTOCOL, "protocol_sha256": hashlib.sha256(protocol.encode()).hexdigest(),
        "seed": SEED, "per_stratum": PER_STRATUM, "eligible_title_frame": counts,
        "input_sha256": frozen, "excluded_discussions": excluded, "event_counts": events,
        "reading_sha256": hashlib.sha256(reading).hexdigest(),
        "guide_sha256": hashlib.sha256(guide).hexdigest(),
        "display_order": "Global reading-purpose SHA-256 order",
        "selected": [asdict(row) for row in sample],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".formal_test_", dir=args.out.parent) as stage:
        payload = Path(stage) / "packet"
        payload.mkdir()
        (payload / "README.md").write_bytes(guide)
        (payload / "discussions.md").write_bytes(reading)
        manifest["annotator_zips"] = {role: write_role_packet(payload, role, sample, reading, guide) for role in "AB"}
        (payload / "coordinator_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        payload.rename(args.out)
    print(f"Frozen {len(sample)} discussions and wrote A/B packets to {args.out}")


if __name__ == "__main__":
    main()
