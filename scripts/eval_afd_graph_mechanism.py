"""Run post-hoc AfD graph-mechanism controls with frozen inputs and prior judgments.

The original six rankings, detector anchors, candidates and fallback decisions
are reused exactly. Four flat-feature controls isolate seed and neighbor rewards.
No detector rerun, fitting, parameter selection or automatic relevance labeling.
"""

from __future__ import annotations

import argparse
import shlex
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import eval_afd_formal as formal
import score_afd_formal_pool as scoring
from kgor.changepoint import visible_observations
from kgor.methods.base import ScoredEvent
from kgor.methods.tergra import TERGRA
from kgor.schema import format_time, parse_time


ROOT = Path(__file__).resolve().parents[1]
NEW_METHODS = (
    "tergra_seed_only", "tergra_seed_temporal_neighbor",
    "tergra_seed_actor_neighbor", "tergra_flat_equivalent",
)
METHODS = formal.METHODS + NEW_METHODS
SETTINGS = formal.SETTINGS
require = scoring.require


def flat_graph_components(events, observations, reference, chain_gap_days=10.0):
    """Reconstruct AfD's graph term without constructing or traversing a graph.

The common object makes every nonseed reachable in two hops. Seed membership
is exclusive of neighbor bonuses. Stable chronological order matches builder.py.
"""
    ids = {event.event_id for event in events}
    require(len(ids) == len(events), "Duplicate candidate event")
    require(chain_gap_days > 0, "Expected positive chain gap")
    require(all(not event.citations for event in events), "Flat rules require citation-free AfD inputs")
    objects = {tuple(event.object_ids) for event in events}
    require(len(objects) == 1 and len(next(iter(objects))) == 1, "Expected one shared AfD object")
    require(all(obs.event_refs == [obs.obs_id.removesuffix("#vote")] for obs in observations),
            "Expected AfD votes to reference their own event")
    seeds = {eid for obs in observations
             if abs((obs.published_at - reference).total_seconds()) <= 7 * 86400
             for eid in obs.event_refs if eid in ids}
    temporal, actor = set(), set()
    ordered = sorted(events, key=lambda event: event.event_time)
    for left, right in zip(ordered, ordered[1:]):
        if (right.event_time - left.event_time).total_seconds() <= chain_gap_days * 86400:
            if left.event_id in seeds:
                temporal.add(right.event_id)
            if right.event_id in seeds:
                temporal.add(left.event_id)
    for i, left in enumerate(ordered):
        for right in ordered[i + 1:]:
            if set(left.actor_ids) & set(right.actor_ids) and (right.event_time - left.event_time).days <= 90:
                if left.event_id in seeds:
                    actor.add(right.event_id)
                if right.event_id in seeds:
                    actor.add(left.event_id)
    neighborhoods = (set(), temporal, actor, temporal | actor)
    return {
        name: np.array([0.0 if not seeds else 1.0 if event.event_id in seeds
                        else 0.625 if event.event_id in neighbors else 0.5
                        for event in events], dtype=float)
        for name, neighbors in zip(NEW_METHODS, neighborhoods)
    }


def rank_controls(corpus, query, cfg, reference, *, bm25_fallback=None):
    """Rank four controls directly from event arrays, preserving original ties."""
    if reference is None:
        require(bm25_fallback is not None and bool(bm25_fallback), "Missing frozen BM25 fallback")
        return {name: list(bm25_fallback) for name in NEW_METHODS}
    require(bm25_fallback is None, "Fallback supplied with a detected reference time")
    require(cfg.get("data.lookback_days") == 0 and cfg.get("method.top_k") == 10,
            "Expected frozen all-event candidates and Top-10")
    require(not any(cfg.get("method.ablate", {}).values()), "Control base must be the full model")
    events = sorted(corpus.events, key=lambda event: event.event_time)
    require(bool(events), "No candidates")
    require(all(query.object_id in event.object_ids and event.available_at <= query.analysis_time
                and query.window_start <= event.event_time <= query.window_end for event in events),
            "Unexpected source visibility or candidate bounds")
    observations = visible_observations(corpus.observations, query, subject_id=query.subject_id)
    graph_values = flat_graph_components(events, observations, reference, float(cfg.require("graph.chain_gap_days")))
    # These three component functions use only the supplied arrays/configuration;
    # no graph or Attributor.finalize (which extracts a graph) is invoked.
    component_context = SimpleNamespace(tau_days=float(cfg.get("method.temporal.tau_days", 5.0)),
                                        bin_days=int(cfg.get("data.bin_days", 3)))
    common = {
        "temporal": TERGRA._temporal(component_context, events, reference),
        "shift": TERGRA._shift(component_context, events, observations, query),
        "lexical": TERGRA._lexical(component_context, events, query),
    }
    weights = cfg.require("method.weights")
    require(set(weights) == {"temporal", "graph", "shift", "lexical"}, "Unexpected weight components")
    rankings = {}
    for name in NEW_METHODS:
        # Match full TERGRA's summation order exactly, including common constants.
        components = {"temporal": common["temporal"], "graph": graph_values[name],
                      "shift": common["shift"], "lexical": common["lexical"]}
        total = np.zeros(len(events))
        for component, values in components.items():
            total += float(weights[component]) * values
        if total.max() > 0:
            total = total / total.max()
        require(np.isfinite(total).all(), "Nonfinite control score")
        values = [ScoredEvent(event.event_id, float(total[i]),
                             {component: float(array[i]) for component, array in components.items()})
                  for i, event in enumerate(events)]
        values.sort(key=lambda item: (-item.score, item.event_id))
        rankings[name] = values[:10]
    return rankings


def reuse_judgments(pool_rows, prior_pool_content, prior_judged_content):
    """Reuse confirmed grades only when immutable source fields still match."""
    scoring.checked_judgments(prior_pool_content, prior_judged_content)
    fields, prior_rows = scoring.read_csv(prior_judged_content)
    old, new = scoring.index_rows(prior_rows), scoring.index_rows(pool_rows)
    require(old.keys() <= new.keys(), "Expanded pool lost original reviewed candidates")
    fixed = set(fields) - scoring.EDITABLE
    result, reused = [], 0
    for row in pool_rows:
        item = dict(row)
        key = (row["discussion_id"], row["event_id"])
        require(set(row) == set(fields), "Expanded pool columns differ from source")
        if key in old:
            require(all(row[field] == old[key][field] for field in fixed), f"{key}: source changed during judgment reuse")
            item.update({field: old[key][field] for field in scoring.EDITABLE})
            reused += 1
        else:
            require(all(row[field] == ("pending" if field == "human_confirmation_status" else "")
                        for field in scoring.EDITABLE), "New candidates must start unjudged")
        result.append(item)
    return result, {"reused": reused, "pending": len(result) - reused}


def load_source_run(source_run):
    content = (source_run / "manifest.json").read_bytes()
    manifest = json.loads(content)
    require(manifest.get("artifact_type") == "afd_formal_run_v1", "Expected the original formal run")
    require(tuple(manifest.get("methods", [])) == formal.METHODS, "Source must contain the original six methods")
    require(tuple(manifest.get("settings", [])) == SETTINGS and manifest.get("seed") == 13,
            "Unexpected source settings or seed")
    hashes = manifest.get("output_sha256", {})
    required = {"review/review_pool.csv", "effective_config.json"} | {
        f"{setting}/{name}.csv" for setting in SETTINGS
        for name in ("rankings", "candidates", "review_pool", "cohort")}
    require(required <= hashes.keys(), "Source manifest lacks required artifacts")
    payload = {}
    for relative, expected in hashes.items():
        path = source_run / relative
        require(path.resolve().is_relative_to(source_run.resolve()), "Source artifact path escapes run directory")
        data = path.read_bytes()
        require(formal.sha(data) == expected, f"Source artifact changed: {relative}")
        payload[relative] = data
    return {"manifest": manifest, "manifest_content": content, "payload": payload}


def check_source_code(payload):
    for relative, content in payload.items():
        if relative.startswith("code/") and relative.endswith(".py"):
            current = ROOT / relative.removeprefix("code/")
            require(current.read_bytes() == content, f"Current code differs from frozen source: {current}")


def prepare_inputs(source_run, prior_judged, labels_dir, raw_path):
    print("Validating frozen source rankings, labels and confirmed judgments", flush=True)
    source = load_source_run(source_run)
    check_source_code(source["payload"])
    prior_content = prior_judged.read_bytes()
    judgments = scoring.checked_judgments(source["payload"]["review/review_pool.csv"], prior_content)
    manifest = source["manifest"]
    expected = set(manifest["ranking_discussion_ids"])
    require(len(expected) == len(manifest["ranking_discussion_ids"]) == 122, "Expected all 122 original ranking cases")
    source_settings = {}
    for setting in SETTINGS:
        source_settings[setting] = scoring.checked_setting(
            source["payload"][f"{setting}/candidates.csv"], source["payload"][f"{setting}/rankings.csv"],
            source["payload"][f"{setting}/review_pool.csv"], judgments, formal.METHODS, expected)
    require(set().union(*(setting["pool"] for setting in source_settings.values())) == judgments.keys(),
            "Source shared pool is not the exact cross-setting union")
    loaded = formal.load_frozen(labels_dir, raw_path)
    require(formal.sha(loaded["freeze_bytes"]) == manifest["frozen_labels_manifest_sha256"],
            "Reference labels differ from original experiment")
    require(loaded["cfg"].to_dict() == json.loads(source["payload"]["effective_config.json"]),
            "Effective configuration changed")
    source.update(loaded=loaded, prior_content=prior_content, source_settings=source_settings)
    print(f"Validated {len(expected)} ranking discussions and {len(judgments)} confirmed prior judgments", flush=True)
    return source


def append_controls(setting, source, *, limit=None):
    """Reuse original rows, anchors and candidates, then append the four controls."""
    payload, loaded, manifest = source["payload"], source["loaded"], source["manifest"]
    _, cohorts = scoring.read_csv(payload[f"{setting}/cohort.csv"])
    _, original_rows = scoring.read_csv(payload[f"{setting}/rankings.csv"])
    _, candidate_rows = scoring.read_csv(payload[f"{setting}/candidates.csv"])
    expected_candidates = defaultdict(dict)
    for row in candidate_rows:
        expected_candidates[row["discussion_id"]][row["event_id"]] = row["event_time_utc"]
    source_ranks = defaultdict(list)
    for row in original_rows:
        source_ranks[row["discussion_id"], row["method"]].append(row)
    for rows in source_ranks.values():
        rows.sort(key=lambda row: int(row["rank"]))
    cohort_ids = [row["discussion_id"] for row in cohorts]
    require(cohort_ids == manifest["ranking_discussion_ids"], "Source cohort order changed")
    titles = {row["discussion_id"]: row["article_title"] for row in loaded["sampling"]["selected"]}
    added, checked = [], 0
    if limit is not None:
        # Include at least one active and one fallback case in the smoke check.
        cohorts = sorted(cohorts, key=lambda row: row["tergra_bm25_fallback"])[:limit] + [
            row for row in cohorts if row["tergra_bm25_fallback"] == "True"][:1]
        cohorts = list({row["discussion_id"]: row for row in cohorts}.values())
    for index, row in enumerate(cohorts, 1):
        did = row["discussion_id"]
        require(row["tergra_bm25_fallback"] in {"True", "False"}, "Invalid fallback flag")
        fallback = row["tergra_bm25_fallback"] == "True"
        reference = parse_time(row["reference_time"]) if row["reference_time"] else None
        masked = set(filter(None, row["masked_endpoint_ids"].split(";")))
        require(fallback == (reference is None), "Source anchor/fallback mismatch")
        if setting == "given_interval":
            label = loaded["labels"][did]
            expected_mask = {label["interval_start_event_id"], label["interval_end_event_id"]}
            times = [parse_time(loaded["events"][did, eid]["timestamp"]) for eid in
                     (label["interval_start_event_id"], label["interval_end_event_id"])]
            require(not fallback and masked == expected_mask and reference == times[0] + (times[1] - times[0]) / 2,
                    "Oracle mask or anchor differs from frozen reference")
        else:
            require(not masked, "Predicted-time inputs must not mask gold endpoints")
        corpus, query = formal.build_corpus(did, titles[did], loaded["raw"][did], masked)
        require({event.event_id: format_time(event.event_time) for event in corpus.events} == expected_candidates[did],
                f"{setting}/{did}: candidate mismatch")
        require(len(corpus.events) == int(row["candidate_count"]), "Candidate count changed")
        fallback_values = [ScoredEvent(item["event_id"], float(item["score"]))
                           for item in source_ranks[did, "bm25"]] if fallback else None
        new = rank_controls(corpus, query, loaded["cfg"], reference, bm25_fallback=fallback_values)
        equivalent = new["tergra_flat_equivalent"]
        original_full = source_ranks[did, "tergra"]
        require([item.event_id for item in equivalent] == [item["event_id"] for item in original_full],
                f"{setting}/{did}: flat-equivalent ranking differs from frozen TERGRA")
        require(np.allclose([item.score for item in equivalent], [float(item["score"]) for item in original_full],
                            rtol=1e-12, atol=1e-12), f"{setting}/{did}: flat-equivalent scores differ")
        for method, values in new.items():
            for rank, item in enumerate(values, 1):
                added.append({"discussion_id": did, "method": method, "event_id": item.event_id,
                              "rank": rank, "score": item.score,
                              "ranking_mode": "bm25_fallback" if fallback else setting})
        checked += 1
        if limit is None and (index % 20 == 0 or index == len(cohorts)):
            print(f"{setting}: controls ranked {index}/{len(cohorts)} discussions", flush=True)
    return original_rows + added, checked


def run(source_run, prior_judged, labels_dir, raw_path, out, *, score_if_complete=False):
    require(not out.exists(), "--out must be a new directory")
    source = prepare_inputs(source_run, prior_judged, labels_dir, raw_path)
    loaded, payload, old_manifest = source["loaded"], source["payload"], source["manifest"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".afd_graph_mechanism_", dir=out.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        shared, settings_summary = set(), {}
        for setting in SETTINGS:
            rows, checked = append_controls(setting, source)
            require(checked == 122, "Supplementary ranking dropped discussions")
            pool = {(row["discussion_id"], row["event_id"]) for row in rows}
            formal.write_csv(stage / setting / "rankings.csv", list(rows[0]), rows)
            for name in ("candidates", "cohort"):
                (stage / setting / f"{name}.csv").write_bytes(payload[f"{setting}/{name}.csv"])
            formal.write_csv(stage / setting / "review_pool.csv", ["discussion_id", "event_id"],
                             [{"discussion_id": did, "event_id": eid} for did, eid in sorted(pool)])
            _, cohorts = scoring.read_csv(payload[f"{setting}/cohort.csv"])
            settings_summary[setting] = {"discussions": checked, "pooled_events": len(pool),
                "tergra_bm25_fallback_discussions": sum(row["tergra_bm25_fallback"] == "True" for row in cohorts)}
            shared |= pool
        formal.create_review(stage, shared, loaded)
        pool_rows = formal.read_csv(stage / "review/review_pool.csv")
        reused_rows, reuse = reuse_judgments(pool_rows, payload["review/review_pool.csv"], source["prior_content"])
        formal.write_csv(stage / "review/review_pool_judged.csv", formal.REVIEW_FIELDS, reused_rows)
        # Keep the existing guide's judgment definitions, replace obsolete status
        # and scorer references before hashing this new run's review materials.
        guide = (stage / "review/README.md").read_text()
        guide = guide.replace("# 正式证据池评审指南", "# 图评分机制补充实验：证据池评审指南")
        guide = guide.replace("本轮所有等级均留空，等待实际判断。",
                              f"本轮复用 {reuse['reused']} 条已确认等级，剩余 {reuse['pending']} 条留空等待实际判断。")
        guide = guide.replace("scripts/score_afd_formal_pool.py", "scripts/score_afd_graph_mechanism.py")
        guide += f"\n本轮已确认行无需重填。仅补齐 {reuse['pending']} 行 pending 的等级、阶段、理由和实际复核信息。"
        guide += "所有确认均完成后使用本轮的十方法共享池评分，不能与旧池绝对分数直接比较。\n"
        (stage / "review/README.md").write_text(guide)
        inputs = stage / "inputs"
        inputs.mkdir()
        (inputs / "source_manifest.json").write_bytes(source["manifest_content"])
        (inputs / "prior_review_pool.csv").write_bytes(payload["review/review_pool.csv"])
        (inputs / "prior_judgments.csv").write_bytes(source["prior_content"])
        for src, dest in [(source_run / "pooled_eval/metrics.json", "prior_scoring_metrics.json"),
                          (source_run / "review/human_confirmation_record.json", "human_confirmation_record.json")]:
            if src.exists():
                (inputs / dest).write_bytes(src.read_bytes())
        (stage / "effective_config.json").write_bytes(payload["effective_config.json"])
        code_paths = [Path(__file__), ROOT / "scripts/score_afd_graph_mechanism.py",
                      ROOT / "scripts/score_afd_formal_pool.py"]
        code_paths += [ROOT / rel.removeprefix("code/") for rel in payload if rel.startswith("code/") and rel.endswith(".py")]
        for path in code_paths:
            # Resolve filesystem aliases in __file__ before comparing it with ROOT.
            path = path.resolve()
            dest = stage / "code" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())
        summary = f'''# AfD 图评分机制补充实验

这是基于已公布 v1 正式结果提出的事后机制对照，不是新的未见测试集。

- 原六版本排名、122 场参考、候选、时间参照和回退决定均复用原实验。
- 新增种子、种子加时间邻居、种子加同作者、平面等价规则四个版本；参数没有重新选择。
- 平面等价规则与原 TERGRA 在两设置全部 122 场的 Top-10 和分数一致。
- 共享盲审池共 {len(shared)} 条；复用 {reuse['reused']} 条已确认等级，{reuse['pending']} 条待补充。
- 填写文件：[review/review_pool_judged.csv](review/review_pool_judged.csv)。仅填写 pending 行。
- 指南：[review/README.md](review/README.md)；原文：[review/discussions.md](review/discussions.md)。

完整等级确认后运行：

```bash
cd {shlex.quote(str(ROOT))}
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/score_afd_graph_mechanism.py --run-dir {shlex.quote(str(out))}
```

两设置分别使用自己的十方法共享池重算全部方法的 IDCG。未知等级不按 0 处理。
若启动时指定 --score-if-complete 且没有 pending 行，会自动生成 pooled_eval/summary.md。
'''
        (stage / "summary.md").write_text(summary)
        manifest = {
            "artifact_type": "afd_graph_mechanism_run_v1", "state": "awaiting_pool_judgments" if reuse["pending"] else "judgments_complete",
            "analysis_type": "posthoc_exploratory_mechanism_controls_no_parameter_selection",
            "methods": list(METHODS), "settings": list(SETTINGS), "seed": 13,
            "ranking_discussion_ids": old_manifest["ranking_discussion_ids"],
            "strata": old_manifest["strata"], "directions": old_manifest["directions"],
            "source_run": str(source_run), "source_run_manifest_sha256": formal.sha(source["manifest_content"]),
            "frozen_labels_manifest_sha256": old_manifest["frozen_labels_manifest_sha256"],
            "prior_judged_sha256": formal.sha(source["prior_content"]),
            "judgment_reuse": reuse, "settings_summary": settings_summary,
            "blinded_union_events": len(shared), "flat_equivalence_checked_cases": 244,
            "control_definition": {"seed_window_days": 7, "chain_gap_days": 10, "same_actor_floor_days": 90,
                "graph_values": {"no_seeds": 0, "seed": 1, "nonseed_neighbor": 0.625, "other": 0.5},
                "seed_only": "no neighbor reward", "seed_temporal_neighbor": "consecutive events only",
                "seed_actor_neighbor": "same actor only", "flat_equivalent": "union of both neighbor rules",
                "other_components": "same temporal, shift and lexical scores and frozen full-model weights"},
            "output_sha256": {str(p.relative_to(stage)): formal.sha(p.read_bytes()) for p in sorted(stage.rglob("*"))
                              if p.is_file() and p != stage / "review/review_pool_judged.csv"},
        }
        formal.write_json(stage / "manifest.json", manifest)
        require(prior_judged.read_bytes() == source["prior_content"], "Prior judgments changed during ranking")
        require((source_run / "manifest.json").read_bytes() == source["manifest_content"], "Source manifest changed during ranking")
        check_source_code(payload)
        require(not out.exists(), "Output appeared during ranking; refusing replacement")
        stage.rename(out)
    print(f"Completed four controls in both settings. Pool: {len(shared)}; reused: {reuse['reused']}; pending: {reuse['pending']}", flush=True)
    print(f"Results: {out}\nReview form: {out / 'review/review_pool_judged.csv'}", flush=True)
    if reuse["pending"] == 0 and score_if_complete:
        from score_afd_graph_mechanism import render_report, write_scores
        report = write_scores(out, out / "review/review_pool_judged.csv")
        print(render_report(report), end="", flush=True)
        print(f"Pooled scores: {out / 'pooled_eval/summary.md'}", flush=True)
    elif reuse["pending"]:
        print("Ranking completed successfully. Complete only pending judgments before pooled scoring.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=ROOT / "cache/afd_formal_v1.r3zDsK/results")
    parser.add_argument("--prior-judged", type=Path)
    parser.add_argument("--labels", type=Path, default=ROOT / "data/afd/formal_test_v1/frozen_labels_v1")
    parser.add_argument("--raw", type=Path, default=ROOT / "raw/wiki-articles-for-deletion-corpus/utterances.jsonl")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--score-if-complete", action="store_true", help="Score automatically only if every pooled event has a reused confirmed grade")
    parser.add_argument("--check-inputs", action="store_true", help="Validate all inputs and a small active/fallback ranking sample; do not create output")
    args = parser.parse_args()
    source_run = args.source_run.resolve()
    prior = (args.prior_judged or source_run / "review/review_pool_judged_confirmed.csv").resolve()
    if args.check_inputs:
        if args.out or args.score_if_complete:
            parser.error("--check-inputs does not accept --out or --score-if-complete")
        source = prepare_inputs(source_run, prior, args.labels.resolve(), args.raw.resolve())
        for setting in SETTINGS:
            _, count = append_controls(setting, source, limit=2)
            print(f"{setting}: small-sample equivalence/fallback check passed for {count} cases", flush=True)
        print("Input checks passed; no experiment output was created.")
        return
    if args.out is None:
        parser.error("--out is required for an experiment")
    run(source_run, prior, args.labels.resolve(), args.raw.resolve(), args.out.resolve(), score_if_complete=args.score_if_complete)


if __name__ == "__main__":
    main()
