"""Replay the frozen AfD pilot and compare candidate timing rules on development data."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import eval_afd_annotation_pilot as pilot
from compare_afd_detectors import Detection, Settings, cusum
from kgor.afd_detection import METHODS, Scan, compare_scans
from kgor.afd_permutation import exact_scan_p
from kgor.schema import format_time


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "cache/afd_pilot.08nZy8/results"
PILOT = ROOT / pilot.PILOT
SOURCES = [
    Path(__file__).resolve(), ROOT / "docs/AFD-TIME-DEV-PROTOCOL.md",
    ROOT / "scripts/eval_afd_annotation_pilot.py", ROOT / "scripts/compare_afd_detectors.py",
    *(ROOT / "src/kgor" / f"{name}.py" for name in (
        "afd_detection", "afd_permutation", "schema", "changepoint", "eval/metrics", "data/afd")),
]
BASELINE = "cusum_m5"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def load_inputs():
    hashes = {}

    def read(path, expected=None):
        content = path.read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        if expected is not None and sha != expected:
            raise ValueError(f"{path}: input differs from the historical pilot")
        hashes[str(path.relative_to(ROOT))] = sha
        return content

    ref = json.loads(read(BASE / "metrics.json",
                          "5a6f2f4c0e967d71fc81ab885aaceae23b46e2105a561693738c1cd6f7dc0cde"))
    archive = read(BASE / "per_discussion.csv",
                   "6e029976ac0f40e2f3e3572ea66010539678fd69d80375c78b7e8caa0ef49e48")
    old = {r["discussion_id"]: r for r in csv.DictReader(StringIO(archive.decode()))
           if r["method"] == "cusum"}
    wb = PILOT / pilot.WORKBOOK
    labels = pilot.read_confirmed_labels(wb, read(wb, ref["workbook_sha256"]))
    packet = pilot.read_event_times(read(PILOT / pilot.READING, ref["reading_sha256"]))
    cohort = json.loads(read(PILOT.parent / "coordinator_manifest.json"))
    strata = {r["discussion_id"]: r["sample_stratum"] for r in cohort["independent"]}
    # Only compare discussion IDs from the formal sampling manifest. Never load its judgments.
    formal = json.loads(read(ROOT / "data/afd/formal_test_v1/coordinator_manifest.json"))
    formal_ids = {r["discussion_id"] for r in formal["selected"]}
    if len(formal_ids) != 200 or formal_ids.intersection(labels):
        raise ValueError("Unexpected formal sample or overlap with development discussions")
    if (len(labels) != 50 or labels.keys() != packet.keys() or labels.keys() != strata.keys()
            or {row["source_sha256"] for row in labels.values()} != {ref["reading_sha256"]}):
        raise ValueError("Pilot sampling manifest, workbook and discussion packet must match")
    eligible = {did: pilot.scoped_event_times(packet[did], row["source_scope"])
                for did, row in labels.items() if did not in ref["excluded"]}
    if list(eligible) != list(old) or len(eligible) != 48:
        raise ValueError("Pilot population or order changed")
    raw = ROOT / ref["raw_utterances"]
    print("Verifying archived pilot inputs and reading the 48 eligible discussions", flush=True)
    hashes[ref["raw_utterances"]] = digest(raw)
    if hashes[ref["raw_utterances"]] != cohort["source_sha256"]:
        raise ValueError("Pilot source corpus changed")
    return hashes, ref, old, strata, eligible, labels, pilot.read_votes(raw, eligible)


def replay(observations, did, settings, alpha, legacy_rng):
    # Only the historical function advances the historical stream. If it skips
    # permutations, use a dedicated stream so consecutive cases never reuse draws.
    common = copy.deepcopy(legacy_rng)
    historical, p = cusum(observations, settings, legacy_rng)
    if common.bit_generator.state == legacy_rng.bit_generator.state:
        common = np.random.default_rng([settings.seed, int(did)])
    expected = historical if p <= alpha else Detection()
    scans = compare_scans(observations, rng=common, permutations=settings.permutations,
                          min_delta=settings.min_delta, alpha=alpha)
    m5 = scans[BASELINE]
    if (m5.label, m5.time, m5.p_value) != (expected.label, expected.time, p):
        raise ValueError(f"{did}: failed to replicate legacy scan")
    return scans


def as_text(value):
    if isinstance(value, datetime):
        return format_time(value)
    return "" if value is None else str(value)


def case_row(did, stratum, method, observations, scan: Scan, label, events):
    start = end = reachable = hit = interval_cuts = None
    direction = pilot.DIRECTIONS[scan.label]
    if label["interval_status"] == "located":
        start = events[label["interval_start_event_id"]]
        end = events[label["interval_end_event_id"]]
        if start >= end:
            raise ValueError(f"{did}: invalid reference interval")
        candidates = [k for k in scan.cuts if start <= observations[k].published_at <= end]
        interval_cuts = " ".join(map(str, candidates))
        reachable = bool(candidates)
        hit = direction == label["direction"] and scan.time is not None and start <= scan.time <= end
    return {
        "discussion_id": did, "stratum": stratum, "method": method, "n_votes": len(observations),
        "gold_direction": label["direction"], "gold_start": start, "gold_end": end,
        "pred_direction": direction, "pred_time": scan.time, "cusum_p": scan.p_value,
        "n_cuts": len(scan.cuts), "interval_cuts": interval_cuts, "reachable": reachable,
        "peak_cut": scan.peak_cut, "peak_delta": scan.delta, "reason": scan.reason,
        "accepted_cut": scan.proposed_cut if scan.time is not None else None,
        "strict_hit": hit, "false_alarm": scan.time is not None if label["direction"] == "no_clear_flip" else None,
    }


def summarize(rows):
    result = pilot.score(rows)
    located = [r for r in rows if r["gold_start"] is not None]
    negatives = [r for r in rows if r["false_alarm"] is not None]
    fp = sum(r["false_alarm"] for r in negatives)
    if sum(r["strict_hit"] for r in located) != result["direction_and_interval_hits"]:
        raise ValueError("Strict hits disagree with the original pilot evaluator")
    return {
        **result, "reachable": sum(r["reachable"] for r in located),
        "false_alarms": fp, "negatives": len(negatives), "false_alarm_rate": fp / len(negatives),
        "located_decisions": dict(Counter(r["reason"] for r in located)),
    }


def compare_to_baseline(rows, baseline):
    before = {r["discussion_id"]: r["strict_hit"] for r in baseline}
    return {key: [r["discussion_id"] for r in rows if r["strict_hit"] is target
                  and before[r["discussion_id"]] is not target]
            for key, target in (("gained", True), ("lost", False))}


def evaluate():
    hashes, ref, old, strata, eligible, labels, votes = load_inputs()
    settings, alpha = Settings(**ref["settings"]), ref["cusum_alpha"]
    legacy_rng = np.random.default_rng(settings.seed)
    comparisons = {key: {method: [] for method in METHODS} for key in ("monte_carlo", "exact")}
    for did, events in eligible.items():
        ordered = sorted(votes[did], key=lambda x: x.published_at)
        scans = replay(ordered, did, settings, alpha, legacy_rng)
        exact = compare_scans(ordered, rng=None, min_delta=settings.min_delta, alpha=alpha)
        # At any fixed cut, the minimum and maximum possible prefix sums are
        # attained by sorting stances in ascending and descending order.
        ascending = sorted(o.stance for o in ordered)
        floors = {}
        for method, scan in scans.items():
            if scan.cuts not in floors:
                floors[scan.cuts] = min(exact_scan_p(order, scan.cuts)
                                        for order in (ascending, ascending[::-1]))
            for mode, proposal in (("monte_carlo", scan), ("exact", exact[method])):
                row = case_row(did, strata[did], method, ordered, proposal, labels[did], events)
                row["min_possible_exact_p"] = floors[scan.cuts]
                comparisons[mode][method].append(row)
        original = comparisons["monte_carlo"][BASELINE][-1]
        for field, value in old[did].items():
            if field != "method" and as_text(original[field]) != value:
                raise ValueError(f"{did}: archived {field} differs from replay")

    mc, exact_rows = comparisons["monte_carlo"], comparisons["exact"]
    if pilot.score(mc[BASELINE]) != ref["scores"]["cusum"]:
        raise ValueError("Historical aggregate results do not match")
    report = {
        "artifact_type": "afd_time_development_v1", "settings": ref["settings"], "alpha": alpha,
        "python": platform.python_version(), "numpy": np.__version__, "input_sha256": hashes,
        "excluded": ref["excluded"], "formal_id_overlap": 0, "historical_rows_matched": len(old),
    }
    for mode, by_method in comparisons.items():
        report[mode] = {method: {**summarize(rows),
                                "vs_m5": compare_to_baseline(rows, by_method[BASELINE])}
                        for method, rows in by_method.items()}
    trace = []
    for method in METHODS:
        for row, sensitivity in zip(mc[method], exact_rows[method], strict=True):
            trace.append({**row, **{"exact_" + k: sensitivity[k] for k in (
                "cusum_p", "reason", "pred_direction", "pred_time", "strict_hit", "false_alarm")}})
    return report, trace


def render(report):
    lines = ["# AfD 变化时间检测开发结果", "",
             f"历史 CUSUM 逐场复现 {report['historical_rows_matched']} 场。与正式样本 ID 无交集。",
             "严格命中要求方向正确且时间落在人工闭区间内。候选可达只检查原始扫描范围。",
             "方向 Macro-F1 和准确率基于全部可评讨论。两种检验使用相同的 0.10 阈值。", ""]
    for mode, title in (("monte_carlo", "999 次置换"), ("exact", "精确置换敏感性分析")):
        lines.extend([f"## {title}", "",
                      "| 方法 | 候选可达 | 返回时间 | 严格命中 | 无转向误报 | Macro-F1 | 准确率 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for method, scores in report[mode].items():
            n = scores["located_reference_count"]
            lines.append(f"| {method} | {scores['reachable']}/{n} | {scores['returned_times']}/{n} | "
                         f"{scores['direction_and_interval_hits']}/{n} | "
                         f"{scores['false_alarms']}/{scores['negatives']} | "
                         f"{scores['macro_f1']:.4f} | {scores['accuracy']:.4f} |")
        lines.append("")
    lines.extend(["本轮使用已查看过的试标数据，仅供开发。原始扫描未进入检验的场次按历史约定记 p=1。",
                  "持续性版本沿用两票版检验，修正时间不另作显著性推断。", ""])
    return "\n".join(lines)


def run(out: Path):
    if out.exists() or out.is_symlink():
        raise ValueError("--out must be a new directory")
    sources = {path: path.read_bytes() for path in SOURCES}
    report, rows = evaluate()
    summary = render(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".afd_dev_", dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        for path, content in sources.items():
            if path.read_bytes() != content:
                raise RuntimeError(f"Source changed during evaluation: {path}")
            dest = stage / "code" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        with (stage / "per_discussion.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({k: as_text(v) for k, v in row.items()} for row in rows)
        (stage / "summary.md").write_text(summary, encoding="utf-8")
        (stage / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        files = {str(p.relative_to(stage)): digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        (stage / "manifest.json").write_text(json.dumps(files, indent=2) + "\n")
        if out.exists() or out.is_symlink():
            raise ValueError("Refusing to replace existing results")
        stage.rename(out)
    print(summary, end="")
    print(f"Results written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
