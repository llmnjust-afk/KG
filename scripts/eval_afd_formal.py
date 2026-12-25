"""Run the frozen 200-discussion AfD evaluation and prepare a blinded review pool.

No formal label is used to fit, tune or select a detector. Predicted-time ranking
keeps every located reference case, with BM25 fallback for unlocalized TERGRA.
Pooled ranking metrics require subsequent human relevance judgments.
"""

from __future__ import annotations

import argparse
import shlex
import csv
import hashlib
import importlib.metadata
import io
import json
import platform
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

from compare_afd_detectors import Detection, Settings, bic, cusum
from freeze_afd_formal_labels import packet_events, require
from kgor.config import Config, apply_overrides
from kgor.data.afd import VOTE_TO_STANCE
from kgor.eval.metrics import accuracy, confusion, macro_f1
from kgor.graph.builder import build_graph
from kgor.methods.base import ScoredEvent
from kgor.methods.retrieval import BM25Retriever, LSADenseRetriever
from kgor.methods.tergra import TERGRA
from kgor.schema import Corpus, Entity, Event, Observation, Query, format_time, parse_time


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("bm25", "lsa_dense", "tergra", "tergra_no_temporal", "tergra_no_graph", "tergra_no_temporal_no_graph")
SETTINGS = ("given_interval", "predicted_time")
DIRECTIONS = {"none": "no_clear_flip", "neg_to_pos": "keep_to_delete", "pos_to_neg": "delete_to_keep"}
ABLATIONS = {"tergra": (), "tergra_no_temporal": ("temporal",), "tergra_no_graph": ("graph",),
             "tergra_no_temporal_no_graph": ("temporal", "graph")}
REVIEW_FIELDS = ["discussion_id", "event_id", "event_time_utc", "participant_id", "text",
                 "relevance_0_1_2", "phase", "review_note", "reviewer_id", "reviewed_at", "human_confirmation_status"]


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        require(bool(reader.fieldnames) and len(reader.fieldnames) == len(set(reader.fieldnames)), "Invalid CSV header")
    require(all(None not in r and None not in r.values() for r in rows), "Malformed CSV")
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_corpus(did: str, title: str, raw_rows: list[dict],
                 excluded_event_ids=frozenset()) -> tuple[Corpus, Query]:
    """Build source-only inputs; masked events contribute no votes or entities.

    Bounds describe the original source window, including when masking removes
    its first/last event. No close result, reviewer label or evidence role enters.
    """
    ordered = sorted(raw_rows, key=lambda r: (r["timestamp"], str(r["id"])))
    require(bool(ordered), f"{did}: empty discussion")
    require(all(str(r["conversation_id"]) == did for r in ordered), f"{did}: foreign event")
    require(set(excluded_event_ids) <= {str(r["id"]) for r in ordered}, f"{did}: unknown masked event")
    start, end = parse_time(ordered[0]["timestamp"]), parse_time(ordered[-1]["timestamp"])
    entities = {"community": Entity("community", "AfD participants", "group"),
                did: Entity(did, title, "object")}
    events, observations = [], []
    for row in ordered:
        eid = str(row["id"])
        if eid in excluded_event_ids:
            continue
        actor = "user:" + str(row.get("speaker") or eid)
        entities.setdefault(actor, Entity(actor, actor, "actor"))
        time = parse_time(row["timestamp"])
        meta = row.get("meta") or {}
        events.append(Event(eid, time, time, time, str(meta.get("type", "comment")).replace(" ", "_"),
                            row["text"].strip(), actor_ids=[actor], object_ids=[did]))
        if meta.get("type") == "vote" and meta.get("label") in VOTE_TO_STANCE:
            observations.append(Observation(eid + "#vote", actor, "community", did,
                                            VOTE_TO_STANCE[meta["label"]], time, time, [eid]))
    corpus = Corpus(list(entities.values()), events, observations, [], {})
    corpus.validate()
    query = Query(did, "community", did, start, end, end,
                  f"Which arguments explain the shift in the deletion discussion about {title}?")
    query.validate()
    return corpus, query


def detect_discussions(raw_by_discussion: dict[str, list[dict]], titles: dict[str, str],
                       settings: Settings, alpha: float, seed: int) -> dict:
    """Process all source IDs in numeric order, with one gold-independent RNG stream."""
    rng = np.random.default_rng(seed)
    outputs = {}
    for did in sorted(raw_by_discussion, key=int):
        corpus, query = build_corpus(did, titles[did], raw_by_discussion[did])
        scan, p = cusum(corpus.observations, settings, rng)
        predictions = {
            "always_no_clear_flip": Detection(),
            "bic": bic(corpus.observations, query, settings, keep_first_bin=False),
            "bic_keep_first_bin": bic(corpus.observations, query, settings, keep_first_bin=True),
            "cusum": scan if p <= alpha else Detection(),
        }
        outputs[did] = {method: {"pred_direction": DIRECTIONS[pred.label], "pred_time": pred.time,
                                 "cusum_p": p if method == "cusum" else None,
                                 "n_votes": len(corpus.observations)} for method, pred in predictions.items()}
    return outputs


class AnchoredTERGRA(TERGRA):
    def __init__(self, cfg, graph, reference):
        super().__init__(cfg, graph)
        self.reference = reference

    def detect(self, observations, query):
        return None

    def _reference_time(self, cp, query):
        return self.reference


def rank_methods(corpus: Corpus, query: Query, cfg: Config, reference: datetime | None,
                 fallback: bool = False) -> dict[str, list[ScoredEvent]]:
    """Same candidates for all arms; BM25/LSA do not need a detected time."""
    require(fallback or reference is not None, "An anchor is required without fallback")
    require(cfg.get("data.lookback_days") == 0 and cfg.get("method.top_k") == 10, "Formal candidate/top-k configuration mismatch")
    graph = build_graph(corpus, chain_gap_days=float(cfg.require("graph.chain_gap_days")))
    expected = {e.event_id for e in corpus.events}
    require(bool(expected), "No candidates after masking")
    models = {"bm25": BM25Retriever(cfg, graph), "lsa_dense": LSADenseRetriever(cfg, graph)}
    if not fallback:
        for name, components in ABLATIONS.items():
            overrides = [f"method.ablate.{c}=true" for c in components]
            models[name] = AnchoredTERGRA(Config(apply_overrides(cfg.to_dict(), overrides)), graph, reference)
    ranked = {}
    for name, model in models.items():
        require({e.event_id for e in model.candidates(query)} == expected, f"{query.query_id}/{name}: candidate mismatch")
        if model.requires_fit:
            model.fit(corpus, [])
        values = model.predict(corpus, query).attribution
        ids = [v.event_id for v in values]
        require(len(ids) == min(10, len(expected)) and len(set(ids)) == len(ids) and set(ids) <= expected,
                f"{query.query_id}/{name}: incomplete ranking")
        require(all(np.isfinite(v.score) for v in values), "Nonfinite ranking score")
        ranked[name] = values
    if fallback:
        for name in ABLATIONS:
            ranked[name] = list(ranked["bm25"])
    require(set(ranked) == set(METHODS), "Missing comparison arm")
    return ranked


def detector_metrics(rows: list[dict]) -> dict:
    truth = [r["gold_direction"] for r in rows]
    pred = [r["pred_direction"] for r in rows]
    located = [r for r in rows if r["gold_start"] is not None]
    returned = [r for r in located if r["pred_time"] is not None]
    hits = sum(r["pred_direction"] == r["gold_direction"] and r["gold_start"] <= r["pred_time"] <= r["gold_end"] for r in returned)
    negatives = [r for r in rows if r["gold_direction"] == "no_clear_flip"]
    fp = sum(r["pred_direction"] != "no_clear_flip" for r in negatives)
    distances = [max(0.0, (r["gold_start"] - r["pred_time"]).total_seconds(),
                     (r["pred_time"] - r["gold_end"]).total_seconds()) / 86400 for r in returned]
    return {**macro_f1(truth, pred, list(DIRECTIONS.values())), "accuracy": accuracy(truth, pred),
            "confusion": confusion(truth, pred, list(DIRECTIONS.values())), "discussion_count": len(rows),
            "no_flip_count": len(negatives), "false_positives": fp,
            "no_flip_false_positive_rate": fp / len(negatives) if negatives else None,
            "located_reference_count": len(located), "returned_times": len(returned),
            "time_return_coverage": len(returned) / len(located) if located else None,
            "direction_and_interval_hits": hits, "direction_and_interval_hit_rate": hits / len(located) if located else None,
            "mean_distance_to_interval_days_when_time_returned": mean(distances) if distances else None}


def load_frozen(labels_dir: Path, raw_path: Path) -> dict:
    freeze_bytes = (labels_dir / "manifest.json").read_bytes()
    freeze = json.loads(freeze_bytes)
    require(freeze["artifact_type"] == "frozen_confirmed_reference_labels", "Expected frozen formal labels")
    for relative, expected in freeze["output_sha256"].items():
        require(sha((labels_dir / relative).read_bytes()) == expected, f"Frozen artifact changed: {relative}")
    packet = labels_dir / "inputs/data/afd/formal_test_v1"
    sampling = json.loads((packet / "coordinator_manifest.json").read_bytes())
    events = packet_events(packet, raw_path, sampling)
    raw = defaultdict(list)
    for (did, _), row in events.items():
        raw[did].append(row)
    labels_list = read_csv(labels_dir / "discussion_labels.csv")
    labels = {r["discussion_id"]: r for r in labels_list}
    require(len(labels) == len(labels_list) == 200 and labels.keys() == raw.keys(), "Frozen discussion cohort mismatch")
    require(all(r["human_confirmation_status"] == "confirmed" and r["source_sha256"] == freeze["reading_sha256"] for r in labels_list), "Unconfirmed or mismatched labels")
    historical = json.loads((labels_dir / "inputs/cache/afd_compare.iZcTu8/metrics.json").read_bytes())
    settings = Settings(**historical["settings"])
    require((settings.seed, settings.permutations, settings.min_segment_votes, settings.min_delta, historical["selected_alpha"]) == (13, 999, 5, 0.35, 0.1), "Historical CUSUM settings differ from frozen protocol")
    cfg = Config.load(labels_dir / "inputs/results/afd2/config.yaml")
    overrides = ["data.lookback_days=0", "method.top_k=10"]
    require(not any(cfg.get("method.ablate", {}).values()), "Frozen full-model ablation unexpectedly enabled")
    cfg = Config(apply_overrides(cfg.to_dict(), overrides))
    return {"labels": labels, "freeze": freeze, "freeze_bytes": freeze_bytes, "sampling": sampling,
            "events": events, "raw": dict(raw), "packet": packet, "cfg": cfg, "settings": settings,
            "alpha": historical["selected_alpha"], "overrides": overrides}


def create_review(out: Path, keys: set[tuple[str, str]], loaded: dict) -> None:
    labels, raw = loaded["labels"], loaded["raw"]
    ids = [r["discussion_id"] for r in loaded["sampling"]["selected"] if any(k[0] == r["discussion_id"] for k in keys)]
    positions = {d: i for i, d in enumerate(ids)}
    participants = {}
    for did in ids:
        people = {}
        for row in sorted(raw[did], key=lambda r: (r["timestamp"], str(r["id"]))):
            speaker = row.get("speaker") or str(row["id"])
            participants[did, str(row["id"])] = people.setdefault(speaker, f"P{len(people)+1:02d}")
    ordered = sorted(keys, key=lambda k: (positions[k[0]], loaded["events"][k]["timestamp"], k[1]))
    pool = []
    for did, eid in ordered:
        event = loaded["events"][did, eid]
        pool.append({"discussion_id": did, "event_id": eid, "event_time_utc": format_time(parse_time(event["timestamp"])),
                     "participant_id": participants[did, eid], "text": event["text"].strip(),
                     "relevance_0_1_2": "", "phase": "", "review_note": "", "reviewer_id": "",
                     "reviewed_at": "", "human_confirmation_status": "pending"})
    write_csv(out / "review/review_pool.csv", REVIEW_FIELDS, pool)
    write_csv(out / "review/review_pool_judged.csv", REVIEW_FIELDS, pool)
    # Source reading includes the original auxiliary vote hints, never model outputs.
    reading = (loaded["packet"] / "discussions.md").read_text()
    blocks = {m[1]: m[0] for m in re.finditer(r"(?ms)^## 讨论 (\d+)\n.*?(?=^## 讨论 \d+\n|\Z)", reading)}
    text = ["# 正式证据相关性评审阅读材料", "", "本材料不包含系统方法、排名或分数。请结合整场原文和已经确认的目标变化判断证据。", ""]
    text += [f"- [讨论 {d}](#讨论-{d})" for d in ids]
    text.append("")
    for did in ids:
        label = labels[did]
        block = blocks[did]
        heading, rest = block.split("\n", 1)
        text += [heading, "", f"确认目标：`{label['direction']}`；区间端点 `{label['interval_start_event_id']}` → `{label['interval_end_event_id']}`。",
                 "", f"确认理由：{label['note']}", "", rest]
    (out / "review/discussions.md").write_text("\n".join(text), encoding="utf-8")
    guide = f'''# 正式证据池评审指南

本轮共 {len(ids)} 场讨论、{len(pool)} 条候选发言。请填写同目录的 `review_pool_judged.csv`；`review_pool.csv` 是不可改动的原始池。
阅读 [discussions.md](discussions.md) 中每场已确认的目标方向、区间和完整原文，判断候选对该目标变化的支持。两种实验设置及全部比较方法的候选已去重混合，跨设置同一发言只判断一次。

## 填写列

| 字段 | 填写规则 |
|---|---|
| relevance_0_1_2 | 0：不支持解释目标变化；1：有帮助的背景、争点或有限线索；2：直接支持已确认目标的前阶段、后阶段或变化过程。 |
| phase | before：旧倾向；after：新倾向；transition：改票、对比或变化过程；context：辅助背景/反向意见。等级 0 填 not_applicable。 |
| review_note | 简述依据，尤其是条件、划线、重复作者、旧轮记录、VOTE 占位符及第三种处置的处理。 |
| reviewer_id | 实际评审者编号。 |
| reviewed_at | 实际评审日期，YYYY-MM-DD。 |
| human_confirmation_status | 实际完成本行复核后填 confirmed，未完成继续 pending。 |

不要修改其余列或增删候选行。按 UTF-8 BOM 保存 CSV，ID 按文本导入。

证据应解释目标变化，不能只因发言提到了同一条目就给 2。阶段较早或反向发言可能是背景；末段反对意见不自动无关。context 通常为 1；只有能直接支持目标解释时才给 2，并写清理由。不要求孤立摘录独立证明整场群体变化，应结合不同参与者、上下文和已确认目标。

本文保留来源票型提示供辅助阅读；仅有 VOTE 占位符时需注明判断依赖该提示。不要将正文改成不存在的 keep/delete。原参考证据的 strength 和未被选中状态不能自动当作本轮相关性等级；本轮所有等级均留空，等待实际判断。

完成全部 {len(pool)} 行后运行仓库 scripts/score_afd_formal_pool.py。评分分别使用各自设置的共享候选池作为理想排序，不能跨设置直接比较绝对 nDCG。
'''
    (out / "review/README.md").write_text(guide, encoding="utf-8")


def run(labels_dir: Path, raw_path: Path, out: Path) -> None:
    require(not out.exists(), "--out must be a new directory")
    loaded = load_frozen(labels_dir, raw_path)
    selected = loaded["sampling"]["selected"]
    titles = {r["discussion_id"]: r["article_title"] for r in selected}
    strata = {r["discussion_id"]: r["stratum"] for r in selected}
    labels, events = loaded["labels"], loaded["events"]
    # All 200 source discussions enter the detector, before gold cohort filtering.
    print("Running fixed detectors on all 200 source discussions", flush=True)
    predictions = detect_discussions(loaded["raw"], titles, loaded["settings"], loaded["alpha"], loaded["settings"].seed)
    eligible = {d: r for d, r in labels.items() if r["direction"] != "insufficient" and r["cross_round_record"] != "true"}
    located = {d: r for d, r in eligible.items() if r["interval_status"] == "located"}
    require((len(eligible), len(located)) == (199, 122), "Unexpected frozen evaluation cohort")
    out.mkdir(parents=True)
    detection_rows = []
    for did in sorted(labels, key=int):
        label = labels[did]
        start = parse_time(events[did, label["interval_start_event_id"]]["timestamp"]) if did in located else None
        end = parse_time(events[did, label["interval_end_event_id"]]["timestamp"]) if did in located else None
        for method, pred in predictions[did].items():
            detection_rows.append({"discussion_id": did, "method": method, "eligible": did in eligible,
                                   "stratum": strata[did], "gold_direction": label["direction"],
                                   "gold_start": start, "gold_end": end, **pred})
    scores = {m: detector_metrics([r for r in detection_rows if r["eligible"] and r["method"] == m]) for m in predictions[next(iter(predictions))]}
    serial = [{k: format_time(v) if isinstance(v, datetime) else "" if v is None else v for k, v in r.items()} for r in detection_rows]
    write_csv(out / "detection/per_discussion.csv", list(serial[0]), serial)
    detection_report = {"scores": scores, "settings": asdict(loaded["settings"]), "alpha": loaded["alpha"],
                        "excluded": {d: labels[d]["note"] for d in labels if d not in eligible},
                        "by_stratum": {s: {m: detector_metrics([r for r in detection_rows if r["eligible"] and r["stratum"] == s and r["method"] == m]) for m in scores} for s in sorted(set(strata.values()))}}
    write_json(out / "detection/metrics.json", detection_report)
    table = ["# Formal AfD detector evaluation", "", "199 eligible discussions; 122 located references. Frozen CUSUM alpha 0.10.", "",
             "| Method | Macro-F1 | Accuracy | Time returned | Correct direction and interval hit | No-flip false positives |", "|---|---:|---:|---:|---:|---:|"]
    for m, s in scores.items():
        table.append(f"| {m} | {s['macro_f1']:.4f} | {s['accuracy']:.4f} | {s['returned_times']}/122 | {s['direction_and_interval_hits']}/122 | {s['false_positives']}/{s['no_flip_count']} |")
    (out / "detection/summary.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table), flush=True)

    shared_keys = set()
    setting_metrics = {}
    ordered_located = [r["discussion_id"] for r in selected if r["discussion_id"] in located]
    for setting in SETTINGS:
        ranked_rows, candidates, pool_keys, cohorts = [], [], set(), []
        for index, did in enumerate(ordered_located, 1):
            label = located[did]
            if setting == "given_interval":
                excluded = {label["interval_start_event_id"], label["interval_end_event_id"]}
                times = [parse_time(events[did, eid]["timestamp"]) for eid in (label["interval_start_event_id"], label["interval_end_event_id"])]
                reference = times[0] + (times[1] - times[0]) / 2
                fallback = False
            else:
                excluded = set()
                reference = predictions[did]["cusum"]["pred_time"]
                fallback = reference is None
            corpus, query = build_corpus(did, titles[did], loaded["raw"][did], excluded)
            rankings = rank_methods(corpus, query, loaded["cfg"], reference, fallback)
            candidates.extend({"discussion_id": did, "event_id": e.event_id, "event_time_utc": format_time(e.event_time)} for e in corpus.events)
            for method in METHODS:
                mode = "independent_baseline" if method in {"bm25", "lsa_dense"} else "bm25_fallback" if fallback else setting
                for rank, value in enumerate(rankings[method], 1):
                    ranked_rows.append({"discussion_id": did, "method": method, "event_id": value.event_id,
                                        "rank": rank, "score": value.score, "ranking_mode": mode})
                    pool_keys.add((did, value.event_id))
            cohorts.append({"discussion_id": did, "stratum": strata[did], "direction": label["direction"],
                            "candidate_count": len(corpus.events), "reference_time": format_time(reference) if reference else "",
                            "tergra_bm25_fallback": fallback, "masked_endpoint_ids": ";".join(sorted(excluded))})
            if index % 20 == 0 or index == len(ordered_located):
                print(f"{setting}: ranked {index}/{len(ordered_located)} discussions", flush=True)
        write_csv(out / setting / "rankings.csv", list(ranked_rows[0]), ranked_rows)
        write_csv(out / setting / "candidates.csv", ["discussion_id", "event_id", "event_time_utc"], candidates)
        write_csv(out / setting / "review_pool.csv", ["discussion_id", "event_id"],
                  [{"discussion_id": d, "event_id": e} for d, e in sorted(pool_keys)])
        write_csv(out / setting / "cohort.csv", list(cohorts[0]), cohorts)
        setting_metrics[setting] = {"discussions": len(cohorts), "candidates": len(candidates), "pooled_events": len(pool_keys),
                                    "tergra_bm25_fallback_discussions": sum(r["tergra_bm25_fallback"] for r in cohorts),
                                    "ranking_metrics_status": "awaiting_human_pool_judgments"}
        write_json(out / setting / "metrics.json", setting_metrics[setting])
        shared_keys |= pool_keys
    create_review(out, shared_keys, loaded)

    # Freeze implementation and inputs before presenting the ungraded results.
    for path in [Path(__file__), ROOT / "scripts/compare_afd_detectors.py", ROOT / "scripts/freeze_afd_formal_labels.py", ROOT / "scripts/build_afd_formal_annotation.py", *sorted((ROOT / "src/kgor").rglob("*.py"))]:
        dest = out / "code" / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    write_json(out / "effective_config.json", loaded["cfg"].to_dict())
    manifest = {"artifact_type": "afd_formal_run_v1", "state": "awaiting_pool_judgments", "methods": list(METHODS),
                "settings": list(SETTINGS), "seed": 13, "ranking_discussion_ids": ordered_located,
                "directions": {d: labels[d]["direction"] for d in ordered_located}, "strata": strata,
                "frozen_labels": str(labels_dir), "frozen_labels_manifest_sha256": sha(loaded["freeze_bytes"]),
                "frozen_input_sha256": loaded["freeze"]["input_sha256"], "settings_summary": setting_metrics,
                "blinded_union_events": len(shared_keys), "source_discussions": len(predictions),
                "source_validation": "All frozen reading events/text/times matched raw byte ranges; entire raw file not rehashed.",
                "decisions": {"analysis_time": "last retained source timestamp; retrospective full-discussion evaluation",
                              "detector_rng": "single seed-13 stream; numeric discussion IDs over all 200; votes sorted by timestamp,event_id",
                              "oracle_mask": "remove endpoint Event, Observation, and endpoint-only actor inputs; keep original query time bounds",
                              "predicted_candidates": "all source-visible utterances; no human endpoint or human-round filtering",
                              "fallback": "four TERGRA variants use identical BM25 when CUSUM abstains; BM25 and LSA remain independent baselines",
                              "pool": "blind deduplicated union across both settings; all grades initially blank; no conversion from reference strength"},
                "versions": {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn", "networkx", "scipy")}}}
    summary = f'''# 正式 AfD 实验第一轮

检测和两套六版本排序均已完成。尚未计算正式排序 nDCG，因为共享候选池仍待人工相关性判断。

- [检测结果](detection/summary.md)：199 场方向评价，122 场定位参考。
- 给定人工区间：122 场，{setting_metrics['given_interval']['candidates']} 个候选，Top-10 并集 {setting_metrics['given_interval']['pooled_events']} 条。
- 使用预测时间：122 场，{setting_metrics['predicted_time']['candidates']} 个候选，Top-10 并集 {setting_metrics['predicted_time']['pooled_events']} 条；四个 TERGRA 版本在 {setting_metrics['predicted_time']['tergra_bm25_fallback_discussions']} 场使用 BM25 回退。
- [待填写表](review/review_pool_judged.csv)：两设置合并去重，共 {len(shared_keys)} 条。
- [填写指南](review/README.md) 与 [目标及原文](review/discussions.md)。

请把 review/ 目录中的表及阅读材料交给评审。方法、排名、分数和抽样层保存在协调员的其他目录，不应一起交给评审。每行需填写 relevance_0_1_2、phase、review_note、reviewer_id、reviewed_at 和 human_confirmation_status。

完成后运行：

```bash
cd {shlex.quote(str(ROOT))}
.venv/bin/python scripts/score_afd_formal_pool.py --run-dir {shlex.quote(str(out))}
```

方向与区间的评价采用冻结标签；模型参数没有依据正式结果调整。给定区间与预测时间的候选定义不同，分别评分。后者包含 CUSUM 未定位案例，排序分母始终为全部 122 场。
'''
    (out / "summary.md").write_text(summary, encoding="utf-8")
    # The judged copy is intentionally editable. All canonical artifacts are hashed.
    manifest["output_sha256"] = {str(p.relative_to(out)): sha(p.read_bytes()) for p in sorted(out.rglob("*"))
                                 if p.is_file() and p != out / "review/review_pool_judged.csv"}
    write_json(out / "manifest.json", manifest)
    print(f"Completed detection and ranking. Blind union: {len(shared_keys)} events. Results: {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "data/afd/formal_test_v1/frozen_labels_v1")
    parser.add_argument("--raw", type=Path, default=ROOT / "raw/wiki-articles-for-deletion-corpus/utterances.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.labels.resolve(), args.raw.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
