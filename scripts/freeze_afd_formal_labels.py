"""Validate confirmed AfD adjudication CSVs and write a traceable label snapshot.

This exports labels only. It does not run models or convert reference strength
into pooled relevance judgments. Existing output directories are never replaced.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from build_afd_formal_annotation import DISCUSSION_FIELDS, EVIDENCE_FIELDS, usable


ROOT = Path(__file__).resolve().parents[1]
KINDS = ("discussion_adjudication", "evidence_adjudication", "additional_evidence")
CORE = ("direction", "interval_status", "interval_start_event_id", "interval_end_event_id")
FLIPS = {"delete_to_keep", "keep_to_delete"}
ROLES = {"before", "after", "transition", "context"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def read_csv(content: bytes) -> list[dict[str, str]]:
    require(content.startswith(b"\xef\xbb\xbf"), "Expected UTF-8 CSV with BOM")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    require(bool(fields) and len(fields) == len(set(fields)), "Invalid CSV header")
    rows = list(reader)
    require(bool(rows), "Empty submitted table")
    require(all(None not in r and None not in r.values() for r in rows), "Malformed CSV record")
    return rows


def indexed(rows: list[dict], evidence: bool = False) -> dict:
    keys = [(r["discussion_id"], r["event_id"]) if evidence else r["discussion_id"] for r in rows]
    require(len(keys) == len(set(keys)), "Repeated discussion or evidence key")
    return dict(zip(keys, rows))


def confirmed(row: dict) -> None:
    require(row["human_confirmation_status"] == "confirmed", "Unconfirmed adjudication record")
    require(bool(row["adjudicator_id"].strip()), "Missing adjudicator_id")
    reviewed = date.fromisoformat(row["reviewed_at"])
    require(reviewed.isoformat() == row["reviewed_at"] and reviewed <= date.today(), "Invalid review date")


def packet_events(packet: Path, raw: Path, manifest: dict) -> dict:
    bodies, times = {}, {}
    did = eid = None
    body = []

    def flush() -> None:
        if eid is not None:
            require((did, eid) not in bodies, "Repeated event in reading material")
            bodies[did, eid] = "\n".join(body)

    for line in (packet / "discussions.md").read_text().splitlines():
        heading = re.fullmatch(r"## 讨论 (\d+)", line)
        event = re.fullmatch(r"\*\*(\d+) · (\S+) · P\d+ · [^\n]+\*\*", line)
        if heading:
            flush()
            did, eid, body = heading[1], None, []
        elif event:
            flush()
            eid, body = event[1], []
            times[did, eid] = datetime.fromisoformat(event[2]).timestamp()
        elif eid is not None and line.startswith(">"):
            body.append(line[2:] if line.startswith("> ") else line[1:])
    flush()
    events = {}
    with raw.open("rb") as handle:
        for selected in manifest["selected"]:
            handle.seek(selected["byte_start"])
            block = [json.loads(line) for line in handle.read(selected["byte_end"] - selected["byte_start"]).splitlines()]
            require(all(str(r["conversation_id"]) == selected["discussion_id"] for r in block), "Raw discussion mismatch")
            kept = [r for r in block if usable(r)]
            require(len(kept) == selected["n_events"], "Raw event count mismatch")
            for row in kept:
                key = selected["discussion_id"], str(row["id"])
                require(key not in events, "Duplicate raw event")
                events[key] = row
    require(events.keys() == bodies.keys() == times.keys(), "Reading/raw event membership mismatch")
    for key, event in events.items():
        require(event["text"].strip() == bodies[key], f"{key}: source body mismatch")
        require(event["timestamp"] == times[key], f"{key}: source time mismatch")
    return events


def validate(packet: Path, adjudication: Path, raw: Path) -> dict:
    source = {}

    def load(path: Path) -> bytes:
        value = path.read_bytes()
        source[path] = value
        return value

    manifest = json.loads(load(packet / "coordinator_manifest.json"))
    reading_hash = sha(load(packet / "discussions.md"))
    require(reading_hash == manifest["reading_sha256"], "Reading packet changed")
    require(sha(load(packet / "README.md")) == manifest["guide_sha256"], "Annotation guide changed")
    require(sha(load(ROOT / manifest["protocol"])) == manifest["protocol_sha256"], "Frozen protocol changed")
    for name in ("results/afd2/config.yaml", "cache/afd_compare.iZcTu8/metrics.json"):
        require(sha(load(ROOT / name)) == manifest["input_sha256"][name], f"Frozen settings changed: {name}")
    events = packet_events(packet, raw, manifest)
    order = [r["discussion_id"] for r in manifest["selected"]]
    require(len(order) == len(set(order)) == 200, "Expected 200 frozen discussions")
    rows = {kind: read_csv(load(adjudication / f"{kind}_confirmed.csv")) for kind in KINDS}
    drafts = {kind: read_csv(load(adjudication / f"{kind}.csv")) for kind in KINDS}
    indices = {kind: indexed(value, evidence=(kind != KINDS[0])) for kind, value in rows.items()}
    previous = {kind: indexed(value, evidence=(kind != KINDS[0])) for kind, value in drafts.items()}
    for kind in KINDS:
        require(indices[kind].keys() == previous[kind].keys(), f"{kind}: key set changed since adjudication draft")
        for row in rows[kind]:
            confirmed(row)
    discussions = indices[KINDS[0]]
    require(discussions.keys() == set(order), "Discussion coverage differs from frozen packet")

    # Compare source columns against original submissions, not just the draft.
    original_manifest = json.loads(load(adjudication / "source_manifest.json"))
    original = {}
    for who in "AB":
        original[who] = {}
        for kind in ("discussion", "evidence"):
            filename = f"{who}_{kind}_labels.csv"
            path = packet / f"for_{who}" / filename
            content = load(path)
            relative = str(path.relative_to(ROOT))
            require(sha(content) == original_manifest["sha256"][relative], "Original A/B submission changed")
            require(load(adjudication / "original_submissions" / filename) == content, "Original snapshot mismatch")
            original[who][kind] = indexed(read_csv(content), evidence=(kind == "evidence"))
    union = original["A"]["evidence"].keys() | original["B"]["evidence"].keys()
    require(indices[KINDS[1]].keys() == union, "Evidence table differs from original A/B union")
    require(not (indices[KINDS[1]].keys() & indices[KINDS[2]].keys()), "Additional evidence duplicates original union")
    original_disputes, changed_agreements = [], []
    for did, row in discussions.items():
        require(row["final_direction"] in FLIPS | {"no_clear_flip", "insufficient"}, f"{did}: invalid direction")
        require(row["final_confidence"] in {"high", "medium", "low"}, f"{did}: invalid confidence")
        require(bool(row["final_note"].strip()), f"{did}: empty rationale")
        status = row["final_interval_status"]
        require(status in ({"located", "uncertain"} if row["final_direction"] in FLIPS else {"not_applicable"}), f"{did}: direction/status mismatch")
        start, end = row["final_interval_start_event_id"], row["final_interval_end_event_id"]
        if status == "located":
            require((did, start) in events and (did, end) in events, f"{did}: unknown endpoints")
            require(events[did, start]["timestamp"] < events[did, end]["timestamp"], f"{did}: unordered endpoints")
        else:
            require(not start and not end, f"{did}: unexpected endpoints")
        for who in "AB":
            require(all(row[who + "_" + c] == original[who]["discussion"][did][c] for c in DISCUSSION_FIELDS[2:]), f"{did}: original discussion fields edited")
        if any(row["A_" + c] != row["B_" + c] for c in CORE):
            original_disputes.append(did)
        elif any(row["A_" + c] != row["final_" + c] for c in CORE):
            changed_agreements.append(did)

    for kind in KINDS[1:]:
        for key, row in indices[kind].items():
            require(key in events, f"{key}: unknown evidence")
            did, _ = key
            require(row["source_text"] == events[key]["text"].strip(), f"{key}: modified source body")
            require(datetime.fromisoformat(row["event_time_utc"]).timestamp() == events[key]["timestamp"], f"{key}: changed timestamp")
            source, _, anchor = row["source_location"].rpartition("#")
            require(anchor == f"讨论-{did}" and Path(source).is_absolute()
                    and Path(source).resolve() == (packet / "discussions.md").resolve(),
                    f"{key}: invalid reading location")
            require(row["final_include"] in {"include", "exclude"}, f"{key}: invalid inclusion flag")
            require(bool(row["final_reason"].strip()), f"{key}: missing rationale")
            if row["final_include"] == "include":
                require(row["final_role"] in ROLES and row["final_strength"] in {"1", "2"}, f"{key}: invalid evidence label")
                require(bool(row["final_excerpt"].strip()) and row["final_excerpt"] in row["source_text"], f"{key}: excerpt is not continuous original text")
                label = discussions[did]
                if row["final_role"] in {"before", "after"}:
                    require(label["final_direction"] in FLIPS, f"{key}: phase evidence for a non-flip")
                    if label["final_interval_status"] == "located":
                        t = events[key]["timestamp"]
                        s = events[did, label["final_interval_start_event_id"]]["timestamp"]
                        e = events[did, label["final_interval_end_event_id"]]["timestamp"]
                        require(t <= e if row["final_role"] == "before" else t >= s, f"{key}: phase time contradiction")
            else:
                require(not any(row[c] for c in ("final_role", "final_strength", "final_excerpt")), f"{key}: excluded row retains labels")
            if kind == KINDS[1]:
                require(row["selected_by"] == ("AB" if key in original["A"]["evidence"] and key in original["B"]["evidence"] else "A" if key in original["A"]["evidence"] else "B"), f"{key}: changed source selection")
                for who in "AB":
                    expected = original[who]["evidence"].get(key, {})
                    require(all(row[who + "_" + c] == expected.get(c, "") for c in EVIDENCE_FIELDS[3:]), f"{key}: original evidence fields edited")
            else:
                require(row["source_selection"] == "not_in_A_B_union", f"{key}: unexpected added-evidence origin")
    return dict(source=source, sampling_manifest=manifest, reading_hash=reading_hash, events=events,
                rows=rows, previous=previous, order=order, original_disputes=original_disputes,
                changed_agreements=changed_agreements)


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export(packet: Path, adjudication: Path, raw: Path, out: Path) -> dict:
    require(not out.exists(), "--out must be a new directory; existing snapshots are never overwritten")
    checked = validate(packet, adjudication, raw)
    sources, original_rows = checked["source"], checked["rows"]
    provenance = ["adjudicator_id", "reviewed_at", "human_confirmation_status", "proposal_origin",
                  "source_sha256", "source_file", "source_submission_sha256", "source_record_number"]
    discussions, evidence, excluded = [], [], []
    changes = {}
    for kind in KINDS:
        path = adjudication / f"{kind}_confirmed.csv"
        count = Counter()
        for number, row in enumerate(original_rows[kind], 1):
            key = row["discussion_id"] if kind == KINDS[0] else (row["discussion_id"], row["event_id"])
            draft = checked["previous"][kind][key]
            for column in row.keys() & draft.keys():
                if row[column] != draft[column]:
                    count[column] += 1
            # Restore documented proposal origin in the derived artifact only.
            origin = draft.get("proposal_origin", "")
            if not origin and (draft.get("final_note", "") + draft.get("final_reason", "")).startswith("AI复核建议："):
                origin = "AI_review"
            result = {c: row[c] for c in provenance[:3]}
            result.update(proposal_origin=origin or "not_recorded", source_sha256=checked["reading_hash"],
                          source_file=str(path.relative_to(ROOT)), source_submission_sha256=sha(sources[path]),
                          source_record_number=number, discussion_id=row["discussion_id"])
            if kind == KINDS[0]:
                result.update({c: row["final_" + c] for c in DISCUSSION_FIELDS[2:]})
                result["cross_round_record"] = "true" if "cross_round_record" in result["note"] else "false"
                discussions.append(result)
            else:
                result["event_id"] = row["event_id"]
                if row["final_include"] == "include":
                    result.update({c: row["final_" + c] for c in EVIDENCE_FIELDS[3:]})
                    evidence.append(result)
                else:
                    result["exclusion_reason"] = row["final_reason"]
                    excluded.append(result)
        changes[kind] = {"changed_cells_by_column": dict(count),
                         "removed_columns": sorted(set(next(iter(checked["previous"][kind].values()))) - set(original_rows[kind][0]))}
    positions = {did: i for i, did in enumerate(checked["order"])}
    discussions.sort(key=lambda r: positions[r["discussion_id"]])
    evidence.sort(key=lambda r: (positions[r["discussion_id"]], checked["events"][r["discussion_id"], r["event_id"]]["timestamp"], r["event_id"]))
    require(len(indexed(evidence, evidence=True)) == len(evidence), "Merged evidence duplicates")
    eligible = [r for r in discussions if r["direction"] != "insufficient" and r["cross_round_record"] != "true"]
    located = [r for r in eligible if r["interval_status"] == "located"]
    summary = {
        "artifact_type": "frozen_confirmed_reference_labels", "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "structural_validation_errors": 0,
        "counts": {"discussions": len(discussions), "retained_evidence": len(evidence), "excluded_evidence": len(excluded),
                   "direction_eligible_by_recorded_labels": len(eligible), "located_reference_discussions": len(located),
                   "uncertain_reference_discussions": sum(r["interval_status"] == "uncertain" for r in eligible)},
        "direction_counts": dict(Counter(r["direction"] for r in discussions)),
        "reviewers": dict(Counter(r["adjudicator_id"] for values in original_rows.values() for r in values)),
        "review_dates": dict(Counter(r["reviewed_at"] for values in original_rows.values() for r in values)),
        "reading_sha256": checked["reading_hash"], "input_sha256": {str(p.relative_to(ROOT)): sha(v) for p, v in sources.items()},
        "confirmed_vs_draft": changes,
        "original_AB_disagreements": checked["original_disputes"],
        "confirmed_changes_to_AB_agreements": checked["changed_agreements"],
        "provenance": "AI-assisted adjudication with human confirmation recorded in submitted CSVs. Earlier proposals and submitted confirmations are both preserved; A/B authorship independence is not established by file validation.",
        "adjudication_interpretation": "Confirmed notes for multi-phase cases commonly select the last sustained adjacent-phase transition supported by different participants. Exact scope, qualifications, and exceptions remain in each note. This is a record of adjudication, not a retroactive edit of the original guide.",
        "limitations": ["Human review is accepted as recorded; file validation does not independently observe the review process.",
                        "Source validation compares all frozen packet events/text/times to raw byte ranges; it does not rehash the entire raw corpus.",
                        "Reference strength and exclusion are not pooled relevance grades; unselected events remain unjudged.",
                        "This export does not evaluate models or adapt the pilot runners."],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".freeze_labels_", dir=out.parent) as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir()
        write_csv(stage / "discussion_labels.csv", ["discussion_id", *DISCUSSION_FIELDS[2:], "cross_round_record", *provenance], discussions)
        write_csv(stage / "evidence_labels.csv", ["discussion_id", "event_id", *EVIDENCE_FIELDS[3:], *provenance], evidence)
        write_csv(stage / "excluded_evidence.csv", ["discussion_id", "event_id", "exclusion_reason", *provenance], excluded)
        for path, payload in sources.items():
            snapshot_path = stage / "inputs" / path.relative_to(ROOT)
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot_path.write_bytes(payload)
        (stage / "freeze_afd_formal_labels.py").write_bytes(Path(__file__).read_bytes())
        report = f'''# 正式 AfD 标签冻结 v1

三个 confirmed 提交已通过全量结构、确认状态、来源、端点与摘录核验。
全部 {sum(map(len, original_rows.values()))} 条提交记录由 CSV 记载为 luliming 于 2026-12-10 确认。本次接受该确认记录，文件校验不独立观察实际复核过程。

## 可用文件

- [discussion_labels.csv](discussion_labels.csv)：{len(discussions)} 场讨论的最终方向、区间、置信度和理由。
- [evidence_labels.csv](evidence_labels.csv)：{len(evidence)} 条保留参考证据，包括原证据 1,782 条和新增 42 条。
- [excluded_evidence.csv](excluded_evidence.csv)：2 条排除项及其理由。排除不等于相关性 0。
- [manifest.json](manifest.json)：版本、全部输入/输出哈希、确认者、日期、分布及来源链。
- `inputs/`：三份确认表、三份早期草案、A/B 原件与备份、阅读材料、指南和冻结配置的快照。

正式方向评测按现有标签有 {len(eligible)} 场可判断讨论；{len(located)} 场已定位，另有 2 场方向明确但区间 uncertain。跨轮且证据不足的讨论单列报告。

## 来源与仲裁解释

确认版沿用了早期建议的实质标签，补入确认者与日期、改为 confirmed，并删除理由中的“AI复核建议：”前缀。新增证据确认表还删除了 proposal_origin 列。导出表依据保留的旧草案恢复 proposal_origin=AI_review，同时保留实际提交的人工确认信息；这表示 AI 辅助起草、提交记录人工复核，不表示未经 AI 辅助的独立生成。

上一轮 24 场分歧及另外 24 场原 A/B 一致项改动，均已包含在本次提交的确认记录中。多阶段案例的确认理由通常选择最后一段获不同参与者延续的新倾向；具体目标、限定与例外见各行 note。这是对当前仲裁的记录，原始冻结指南未被改写。

source_sha256 绑定完整冻结阅读材料；source_submission_sha256 绑定该行对应的 confirmed CSV。source_file 和 source_record_number 定位其来源，记录序号从 1 开始，不计表头。

## 下一步

1. 实现并验证正式评测入口，读取本目录 CSV 和冻结清单。现有 eval_afd_*_pilot.py 固定面向旧试标，不能直接当作正式入口。
2. 按冻结方案对可判断讨论评估检测；在全部已定位参考讨论上分别运行给定人工区间与预测时间的六版本排序。预测时间未返回时采用固定 BM25 回退，并保留这些案例在分母中。
3. 给定区间设置统一移除端点发言及其图输入；预测设置不按人工端点裁剪。旧 helper 仍保留被遮蔽端点的 Observation，正式适配需明确处理。
4. 生成每个设置六版本共享 Top-10 盲审池，补充 0/1/2 相关性及阶段标签，再计算池化 nDCG、直接证据精度、覆盖和分层配对区间。

当前文件是冻结标签，尚未产生正式模型结果或完整的池化相关性等级。无需重新填写本次已经确认的三张表。
'''
        (stage / "README.md").write_text(report, encoding="utf-8")
        summary["output_sha256"] = {str(p.relative_to(stage)): sha(p.read_bytes()) for p in stage.rglob("*") if p.is_file()}
        (stage / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for path, content in sources.items():
            require(path.read_bytes() == content, f"Input changed during export: {path}")
        require(not out.exists(), "Output appeared during export; refusing replacement")
        stage.rename(out)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=ROOT / "data/afd/formal_test_v1")
    parser.add_argument("--adjudication", type=Path)
    parser.add_argument("--raw", type=Path, default=ROOT / "raw/wiki-articles-for-deletion-corpus/utterances.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "data/afd/formal_test_v1/frozen_labels_v1")
    args = parser.parse_args()
    packet = args.packet.resolve()
    adjudication = (args.adjudication or packet / "adjudication_v1").resolve()
    result = export(packet, adjudication, args.raw.resolve(), args.out.resolve())
    print(json.dumps({"output": str(args.out), "counts": result["counts"], "structural_validation_errors": 0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
