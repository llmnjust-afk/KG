"""Append pinned E5 retrieval and BGE cross-encoder baselines to frozen AfD rankings.

This is an exploratory comparison on an already inspected test set. No fitting,
prompt selection, detector rerun or automatic relevance labeling is performed.
"""

from __future__ import annotations

import argparse
import shlex
import json
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import eval_afd_formal as formal
import eval_afd_graph_mechanism as mechanism
import score_afd_formal_pool as scoring
import score_afd_graph_mechanism as mechanism_scoring
from afd_neural_models import NeuralRanker, checked_lock, prepare_models
from kgor.schema import format_time, parse_time


ROOT = Path(__file__).resolve().parents[1]
NEURAL_METHODS = ("e5_base_v2", "bge_reranker_v2_m3")
METHODS = mechanism.METHODS + NEURAL_METHODS
SETTINGS = formal.SETTINGS
require = scoring.require


def load_source_run(source_run):
    content = (source_run / "manifest.json").read_bytes()
    manifest = json.loads(content)
    require(manifest.get("artifact_type") == "afd_graph_mechanism_run_v1", "Expected the ten-method mechanism run")
    require(tuple(manifest.get("methods", [])) == mechanism.METHODS, "Source must contain the fixed ten methods")
    require(tuple(manifest.get("settings", [])) == SETTINGS and manifest.get("seed") == 13,
            "Unexpected source settings or seed")
    hashes = manifest.get("output_sha256", {})
    required = {"review/review_pool.csv", "effective_config.json"} | {
        f"{setting}/{name}.csv" for setting in SETTINGS for name in ("rankings", "candidates", "review_pool", "cohort")}
    require(required <= hashes.keys(), "Source manifest lacks required artifacts")
    payload = {}
    for relative, expected in hashes.items():
        path = source_run / relative
        require(path.resolve().is_relative_to(source_run.resolve()), "Source artifact escapes run directory")
        data = path.read_bytes()
        require(formal.sha(data) == expected, f"Source artifact changed: {relative}")
        payload[relative] = data
    return {"manifest": manifest, "manifest_content": content, "payload": payload}


def prepare_inputs(source_run, prior_judged, labels_dir, raw_path):
    print("Validating frozen ten-method rankings and confirmed judgments", flush=True)
    source = load_source_run(source_run)
    payload, manifest = source["payload"], source["manifest"]
    mechanism.check_source_code(payload)
    prior_content = prior_judged.read_bytes()
    judgments = scoring.checked_judgments(payload["review/review_pool.csv"], prior_content)
    expected = set(manifest["ranking_discussion_ids"])
    require(len(expected) == len(manifest["ranking_discussion_ids"]) == 122, "Expected 122 ranking discussions")
    source_settings = {}
    for setting in SETTINGS:
        checked = scoring.checked_setting(
            payload[f"{setting}/candidates.csv"], payload[f"{setting}/rankings.csv"],
            payload[f"{setting}/review_pool.csv"], judgments, mechanism.METHODS, expected)
        mechanism_scoring.checked_mechanism_invariants(setting, checked, payload[f"{setting}/cohort.csv"])
        source_settings[setting] = checked
    require(set().union(*(s["pool"] for s in source_settings.values())) == judgments.keys(),
            "Source shared pool differs from the exact cross-setting union")
    loaded = formal.load_frozen(labels_dir, raw_path)
    require(formal.sha(loaded["freeze_bytes"]) == manifest["frozen_labels_manifest_sha256"], "Frozen labels changed")
    require(loaded["cfg"].to_dict() == json.loads(payload["effective_config.json"]), "Effective configuration changed")
    source.update(loaded=loaded, prior_content=prior_content, source_settings=source_settings)
    print(f"Validated {len(expected)} discussions and {len(judgments)} confirmed prior judgments", flush=True)
    return source


def prepare_cases(source):
    """Reconstruct text-only neural inputs with precisely the existing masks.

    Gold labels are consulted only to validate the established given-interval
    candidate exclusion. Neither labels, phases nor times enter the model query.
    """
    payload, loaded, manifest = source["payload"], source["loaded"], source["manifest"]
    titles = {row["discussion_id"]: row["article_title"] for row in loaded["sampling"]["selected"]}
    cases = {}
    for setting in SETTINGS:
        _, cohorts = scoring.read_csv(payload[f"{setting}/cohort.csv"])
        _, candidate_rows = scoring.read_csv(payload[f"{setting}/candidates.csv"])
        candidates = defaultdict(dict)
        for row in candidate_rows:
            did, eid = row["discussion_id"], row["event_id"]
            require(eid not in candidates[did], "Duplicate source candidate")
            candidates[did][eid] = row["event_time_utc"]
        require([row["discussion_id"] for row in cohorts] == manifest["ranking_discussion_ids"], "Cohort order changed")
        cases[setting] = []
        for row in cohorts:
            did = row["discussion_id"]
            masked = set(filter(None, row["masked_endpoint_ids"].split(";")))
            if setting == "given_interval":
                label = loaded["labels"][did]
                endpoints = (label["interval_start_event_id"], label["interval_end_event_id"])
                times = [parse_time(loaded["events"][did, eid]["timestamp"]) for eid in endpoints]
                require(masked == set(endpoints) and row["tergra_bm25_fallback"] == "False" and
                        parse_time(row["reference_time"]) == times[0] + (times[1] - times[0]) / 2,
                        "Given-interval mask or anchor differs from frozen reference")
            else:
                require(not masked, "Predicted-time candidates must retain gold endpoints")
            corpus, query = formal.build_corpus(did, titles[did], loaded["raw"][did], masked)
            require({event.event_id: format_time(event.event_time) for event in corpus.events} == candidates[did],
                    f"{setting}/{did}: candidate mismatch")
            require(len(corpus.events) == int(row["candidate_count"]), "Candidate count changed")
            cases[setting].append((did, query.text, corpus.events))
    return cases


def append_neural_rankings(source, cases, ranker):
    rankings, all_scores = {}, {}
    for setting in SETTINGS:
        _, rankings[setting] = scoring.read_csv(source["payload"][f"{setting}/rankings.csv"])
        all_scores[setting] = []
    for method in NEURAL_METHODS:
        print(f"Loading pinned model and ranking all candidates: {method}", flush=True)
        for setting in SETTINGS:
            for index, (did, query_text, events) in enumerate(cases[setting], 1):
                values = ranker.score(method, query_text, events)
                expected = {event.event_id for event in events}
                require(len(values) == len(expected) and {value.event_id for value in values} == expected,
                        f"{method}/{setting}/{did}: neural scorer dropped candidates")
                require(all(math.isfinite(value.score) for value in values), "Nonfinite model scores")
                require(values == sorted(values, key=lambda value: (-value.score, value.event_id)),
                        "Neural ranking must break ties by event ID")
                rows = [{"discussion_id": did, "method": method, "event_id": value.event_id,
                         "rank": rank, "score": value.score, "ranking_mode": "independent_baseline"}
                        for rank, value in enumerate(values, 1)]
                rankings[setting].extend(rows[:10])
                all_scores[setting].extend(rows)
                # Runtime diagnostics are keyed explicitly, including events
                # whose numeric event IDs might appear in other discussions.
                ranker.diagnostics[-1].update(setting=setting, discussion_id=did)
                if index == 1 or index % 10 == 0 or index == len(cases[setting]):
                    print(f"{method}/{setting}: {index}/{len(cases[setting])} discussions", flush=True)
    return rankings, all_scores


def run(source_run, prior_judged, labels_dir, raw_path, out, *, model_lock, model_cache,
        device="cpu", batch_size=8, threads=1, local_files_only=False, score_if_complete=False):
    require(not out.exists(), "--out must be a new directory")
    lock_content = model_lock.read_bytes()
    lock = json.loads(lock_content)
    checked_lock(lock)
    new_code = {path.resolve(): path.read_bytes() for path in (
        Path(__file__), ROOT / "scripts/afd_neural_models.py", ROOT / "scripts/score_afd_neural_pool.py")}
    source = prepare_inputs(source_run, prior_judged, labels_dir, raw_path)
    cases = prepare_cases(source)
    payload, loaded, old_manifest = source["payload"], source["loaded"], source["manifest"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".afd_neural_", dir=out.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        print("Preparing both pinned model snapshots before any full-cohort inference", flush=True)
        prepared = prepare_models(lock, model_cache, local_files_only=local_files_only)
        ranker = NeuralRanker(lock, model_cache, device=device, batch_size=batch_size,
                              threads=threads, local_files_only=local_files_only)
        ranker.metadata["models"] = prepared
        try:
            rankings, all_scores = append_neural_rankings(source, cases, ranker)
        finally:
            ranker.close()
        formal.write_json(stage / "neural_runtime.json", ranker.metadata)
        formal.write_json(stage / "neural_diagnostics.json", ranker.diagnostics)
        formal.write_json(stage / "neural_inputs.json", {
            setting: [{"discussion_id": did, "query": query,
                       "candidate_text_sha256": {event.event_id: formal.sha(event.text.encode()) for event in events}}
                      for did, query, events in cases[setting]] for setting in SETTINGS})
        shared, settings_summary = set(), {}
        for setting in SETTINGS:
            rows = rankings[setting]
            pool = {(row["discussion_id"], row["event_id"]) for row in rows}
            require(len(cases[setting]) == 122, "Neural ranking dropped discussions")
            formal.write_csv(stage / setting / "rankings.csv", list(rows[0]), rows)
            formal.write_csv(stage / setting / "neural_all_scores.csv", list(rows[0]), all_scores[setting])
            for name in ("candidates", "cohort"):
                (stage / setting / f"{name}.csv").write_bytes(payload[f"{setting}/{name}.csv"])
            formal.write_csv(stage / setting / "review_pool.csv", ["discussion_id", "event_id"],
                             [{"discussion_id": did, "event_id": eid} for did, eid in sorted(pool)])
            _, cohorts = scoring.read_csv(payload[f"{setting}/cohort.csv"])
            settings_summary[setting] = {"discussions": len(cases[setting]), "pooled_events": len(pool),
                "tergra_bm25_fallback_discussions": sum(row["tergra_bm25_fallback"] == "True" for row in cohorts),
                "neural_independent_ranking_discussions": len(cases[setting])}
            shared |= pool
        formal.create_review(stage, shared, loaded)
        pool_rows = formal.read_csv(stage / "review/review_pool.csv")
        reused, reuse = mechanism.reuse_judgments(pool_rows, payload["review/review_pool.csv"], source["prior_content"])
        formal.write_csv(stage / "review/review_pool_judged.csv", formal.REVIEW_FIELDS, reused)
        guide_path = stage / "review/README.md"
        guide = guide_path.read_text().replace("# 正式证据池评审指南", "# 语义检索与重排序补充实验：证据池评审指南")
        guide = guide.replace("本轮所有等级均留空，等待实际判断。",
                              f"本轮复用 {reuse['reused']} 条已确认等级，剩余 {reuse['pending']} 条待人工判断。")
        guide = guide.replace("scripts/score_afd_formal_pool.py", "scripts/score_afd_neural_pool.py")
        guide += (f"\n仅填写 {reuse['pending']} 行 pending 的等级、阶段、理由及实际复核信息；已确认行无需重复标注。"
                  "完整确认后，在本轮十二方法共享池上重新计算所有方法分数，不与旧池绝对分数直接比较。\n")
        guide_path.write_text(guide)
        inputs = stage / "inputs"
        inputs.mkdir()
        for name, content in {"source_manifest.json": source["manifest_content"],
                              "prior_review_pool.csv": payload["review/review_pool.csv"],
                              "prior_judgments.csv": source["prior_content"],
                              "model_lock.json": lock_content}.items():
            (inputs / name).write_bytes(content)
        for setting in SETTINGS:
            (inputs / f"{setting}_source_rankings.csv").write_bytes(payload[f"{setting}/rankings.csv"])
        for relative, name in (("pooled_eval/metrics.json", "prior_scoring_metrics.json"),
                               ("review/human_confirmation_record.json", "human_confirmation_record.json")):
            path = source_run / relative
            if path.exists():
                (inputs / name).write_bytes(path.read_bytes())
        (stage / "effective_config.json").write_bytes(payload["effective_config.json"])
        code_content = { (ROOT / name.removeprefix("code/")).resolve(): content
                        for name, content in payload.items() if name.startswith("code/") and name.endswith(".py")}
        code_content.update(new_code)
        for path, content in code_content.items():
            require(path.read_bytes() == content, f"Code changed during inference: {path}")
            dest = stage / "code" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        (stage / "summary.md").write_text(f'''# AfD 语义检索与重排序补充实验

在已分析的正式集上追加 E5-base-v2 和 BGE-reranker-v2-m3，属于探索性比较。
两设置各保留 122 场，原十方法排名、候选、时间参照和回退决定不变。
新方法独立处理全部候选；只输入原查询和原文，不输入人工标签、区间或判断理由。
模型版本、输入哈希、全部候选分数和截断统计均已保存。

共享盲审池 {len(shared)} 条；复用 {reuse['reused']} 条已确认标注，新增 {reuse['pending']} 条待判断。
仅填写 [review/review_pool_judged.csv](review/review_pool_judged.csv) 中 pending 行。
规则见 [review/README.md](review/README.md)，原文见 [review/discussions.md](review/discussions.md)。

全部确认后运行：

```bash
cd {shlex.quote(str(ROOT))}
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-neural/bin/python scripts/score_afd_neural_pool.py --run-dir {shlex.quote(str(out))}
```

若没有新增待判断条目且指定 --score-if-complete，会自动写入 pooled_eval/summary.md。
两设置分别用十二方法共享池计算 IDCG；未知等级不当作 0，不能跨池直接比较绝对 nDCG。
''')
        manifest = {
            "artifact_type": "afd_neural_run_v1",
            "state": "awaiting_pool_judgments" if reuse["pending"] else "judgments_complete",
            "analysis_type": "posthoc_exploratory_pretrained_baselines_no_parameter_selection",
            "methods": list(METHODS), "settings": list(SETTINGS), "seed": 13,
            "ranking_discussion_ids": old_manifest["ranking_discussion_ids"],
            "strata": old_manifest["strata"], "directions": old_manifest["directions"],
            "source_run": str(source_run), "source_run_manifest_sha256": formal.sha(source["manifest_content"]),
            "frozen_labels_manifest_sha256": old_manifest["frozen_labels_manifest_sha256"],
            "prior_judged_sha256": formal.sha(source["prior_content"]), "model_lock_sha256": formal.sha(lock_content),
            "judgment_reuse": reuse, "settings_summary": settings_summary, "blinded_union_events": len(shared),
            "neural_protocol": {"top_k": 10, "all_candidates_scored": True, "max_length": 512,
                "query": "unchanged original article-title query", "training": False,
                "neural_detector_fallback": False, "tie_break": "event_id_ascending", "dtype": "float32"},
            "output_sha256": {str(path.relative_to(stage)): formal.sha(path.read_bytes()) for path in sorted(stage.rglob("*"))
                              if path.is_file() and path != stage / "review/review_pool_judged.csv"},
        }
        formal.write_json(stage / "manifest.json", manifest)
        require(prior_judged.read_bytes() == source["prior_content"], "Prior judgments changed during ranking")
        require((source_run / "manifest.json").read_bytes() == source["manifest_content"], "Source manifest changed during ranking")
        require(model_lock.read_bytes() == lock_content, "Model lock changed during ranking")
        mechanism.check_source_code(payload)
        for path, content in new_code.items():
            require(path.read_bytes() == content, f"Code changed during inference: {path}")
        require(not out.exists(), "Output appeared during ranking; refusing replacement")
        stage.rename(out)
    print(f"Neural ranking completed. Pool: {len(shared)}; reused: {reuse['reused']}; pending: {reuse['pending']}", flush=True)
    print(f"Results: {out}\nReview form: {out / 'review/review_pool_judged.csv'}", flush=True)
    if reuse["pending"] == 0 and score_if_complete:
        from score_afd_neural_pool import render_report, write_scores
        report = write_scores(out, out / "review/review_pool_judged.csv")
        print(render_report(report), end="", flush=True)
    elif reuse["pending"]:
        print("Ranking succeeded. Complete only new pending judgments before pooled scoring.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=ROOT / "cache/afd_graph_mechanism.8cYK3X/results")
    parser.add_argument("--prior-judged", type=Path)
    parser.add_argument("--labels", type=Path, default=ROOT / "data/afd/formal_test_v1/frozen_labels_v1")
    parser.add_argument("--raw", type=Path, default=ROOT / "raw/wiki-articles-for-deletion-corpus/utterances.jsonl")
    parser.add_argument("--model-lock", type=Path, default=ROOT / "configs/afd_neural_models_v1.json")
    parser.add_argument("--model-cache", type=Path, default=ROOT / "cache/huggingface")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--score-if-complete", action="store_true")
    parser.add_argument("--check-inputs", action="store_true", help="Check every frozen input and candidate; no model download or output")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source_run = args.source_run.resolve()
    prior = (args.prior_judged or source_run / "review/review_pool_judged.csv").resolve()
    checked_lock(json.loads(args.model_lock.read_bytes()))
    if args.check_inputs:
        if args.out or args.score_if_complete:
            parser.error("--check-inputs does not accept --out or --score-if-complete")
        source = prepare_inputs(source_run, prior, args.labels.resolve(), args.raw.resolve())
        cases = prepare_cases(source)
        print(f"Input checks passed for {sum(map(len, cases.values()))} setting/discussion cases; no model download or output.")
        return
    if args.out is None:
        parser.error("--out is required for an experiment")
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    run(source_run, prior, args.labels.resolve(), args.raw.resolve(), args.out.resolve(),
        model_lock=args.model_lock.resolve(), model_cache=args.model_cache.resolve(), device=args.device,
        batch_size=args.batch_size, threads=args.threads, local_files_only=args.local_files_only,
        score_if_complete=args.score_if_complete)


if __name__ == "__main__":
    main()
