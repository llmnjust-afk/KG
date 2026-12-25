"""Independent AfD evidence validation. Run 'prepare' once, then follow the blind review stages."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import afd_neural_models as models
import build_afd_formal_annotation as sample
import check_afd_time_holdout_v2 as blind
import eval_afd_fallback as fb
import eval_afd_formal as formal
import freeze_afd_time_holdout_v2 as freeze
import prepare_afd_time_holdout as packets
import score_afd_formal_pool as scoring
from eval_afd_time_dev import digest
from freeze_afd_formal_labels import packet_events, require, sha
from kgor.schema import format_time

ROOT = formal.ROOT
PACKET = ROOT / "data/afd/fallback_holdout_v1"
PLAN = PACKET.with_suffix(".plan.json")
PROTOCOL = ROOT / "docs/AFD-FALLBACK-HOLDOUT-V1.md"
HISTORY = ROOT / "data/afd/time_holdout_v2/coordinator/manifest.json"
CONFIG = fb.SOURCE / "effective_config.json"
MODEL = ROOT / "configs/afd_neural_models_v1.json"
SEED, QUOTA = 20261217, 50
ARMS = ("A", "C", "D")
PUBLIC = ("README.md", "discussions.md", "for_A.zip", "for_B.zip")
SHEETS = tuple(f"{role}_discussion_labels.csv" for role in "AB")
LOCKED = ("coordinator/manifest.json", "coordinator/baselines.json", "coordinator/plan.json")
SETTINGS = formal.Settings(bin_days=3, min_bin_obs=4., min_delta=.35, penalty=2.,
                           min_segment_votes=5, permutations=999, max_val_fpr=.1,
                           tolerance_days=7., seed=13)


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


@contextmanager
def new_folder(out):
    require(not out.exists() and not out.is_symlink(), f"保留已有目录，拒绝覆盖 {out}")
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir(mode=0o700)
        yield stage
        require(not out.exists() and not out.is_symlink(), f"目标已存在 {out}")
        stage.rename(out)


def inputs():
    old = json.loads(fb.checked(HISTORY, "f4ca020892c9e574db34c16d2e7a317f7267ca0cc0ed5cba144ab656985c480c"))
    lock = json.loads(fb.checked(ROOT / "docs/AFD-TIME-HOLDOUT-V2-LOCK.json", fb.TIME_LOCK))
    archived = json.loads(fb.checked(fb.SOURCE / "manifest.json", fb.SOURCE_SHA))
    excluded = dict(old["excluded_discussions"])
    require(sha(encode(excluded)) == lock["excluded_sha256"] and old["plan_sha256"] == fb.TIME_LOCK,
            "Historical exclusion lists changed")
    for item in old["selected"]:
        did = item["discussion_id"]
        require(did not in excluded, "Duplicate past discussion")
        excluded[did] = "time_holdout_v2"
    require(len(excluded) == 1058, "Incomplete exclusions")
    pinned = {k[5:]: v for k, v in archived["output_sha256"].items() if k.startswith("code/") and k.endswith(".py")}
    for name in (packets.GUIDE, "scripts/check_afd_time_holdout_v2.py",
                 "src/kgor/afd_detection.py", "src/kgor/afd_permutation.py"):
        pinned[name] = lock["input_sha256"][name]
    pinned[CONFIG.relative_to(ROOT).as_posix()] = archived["output_sha256"]["effective_config.json"]
    pinned[MODEL.relative_to(ROOT).as_posix()] = archived["model_lock_sha256"]
    pinned["scripts/eval_afd_fallback.py"] = "0d34715cdcae89138fddd38fcdfc2123577228ae86f6325f9e8355093bc5bb7d"
    for name, expected in pinned.items():
        require(digest(ROOT / name) == expected, f"Historical method or input changed: {name}")
    for path in (Path(__file__).resolve(), PROTOCOL, HISTORY, Path(freeze.__file__),
                 ROOT / "scripts/freeze_afd_time_holdout.py", Path(packets.__file__)):
        pinned[path.resolve().relative_to(ROOT).as_posix()] = digest(path)
    for name in (sample.RAW, sample.ARCHIVE):
        pinned[name] = lock["input_sha256"][name]
    plan = dict(edition="fallback_holdout_v1", seed=SEED, per_stratum=QUOTA,
                expected_frame={k: n-150 for k, n in sample.EXPECTED_FRAME.items()},
                excluded_sha256=sha(encode(excluded)), excluded_count=len(excluded),
                primary="C-A", secondary="D-C", metric="ndcg_at_10", min_useful_primary_delta=.025,
                bootstrap_draws=10000, bootstrap_seed=13, cusum=asdict(SETTINGS), alpha=.1, input_sha256=pinned)
    return plan, excluded


def order(did, purpose):
    return sha(f"afd-fallback-v1\0{SEED}\0{purpose}\0{did}".encode()), int(did)


def select(by_title, excluded, old_titles, expected):
    strata = defaultdict(list)
    for item in by_title.values():
        strata[item.stratum].append(item)
    require({k: len(rows) for k, rows in strata.items()} == expected, "Unexpected title census")
    chosen = [x for rows in strata.values() for x in
              sorted(rows, key=lambda x: order(x.discussion_id, "sample"))[:QUOTA]]
    ids, names = {x.discussion_id for x in chosen}, {x.normalized_title for x in chosen}
    require(len(ids) == len(names) == len(chosen) == len(expected)*QUOTA and
            not ids.intersection(excluded) and not names.intersection(old_titles), "Overlap or insufficient titles")
    return sorted(chosen, key=lambda x: order(x.discussion_id, "reading"))


def draw(plan, excluded):
    """Rebuild the formal title population after excluding both later holdouts."""
    require(digest(ROOT / sample.ARCHIVE) == plan["input_sha256"][sample.ARCHIVE], "Title archive changed")
    titles = sample.titles_from_archive()
    missing = sorted(excluded.keys() - titles.keys())
    require(missing == json.loads(HISTORY.read_bytes())["missing_title_ids"], "Missing title list changed")
    blocked = {sample.normalize(titles[d]) for d in excluded if d in titles}
    representatives, seen, raw_hash = {}, set(), sha256()
    with (ROOT / sample.RAW).open("rb") as f:
        for did, group in groupby(sample.located_rows(f, raw_hash), lambda t: str(t[2]["conversation_id"])):
            require(did not in seen, "Non-contiguous source")
            seen.add(did)
            if did in excluded or did not in titles:
                continue
            key = sample.normalize(titles[did])
            if key in blocked:
                continue
            block = list(group)
            kept = [r for _, _, r in block if sample.usable(r)]
            if not 4 <= len(kept) <= 45:
                continue
            votes = [(r["timestamp"], str(r["id"]), sample.VOTES[r["meta"]["label"]]) for r in kept
                     if r["meta"]["type"] == "vote" and r["meta"].get("label") in sample.VOTES]
            times = [r["timestamp"] for r in kept]
            if len(votes) < 4 or max(times)-min(times) > 365*86400:
                continue
            previous = representatives.get(key)
            if previous is None or sample.ordering_key(did, "title") < sample.ordering_key(previous.discussion_id, "title"):
                representatives[key] = sample.Candidate(did, titles[did], key, sample.proxy_stratum(votes),
                                                        len(kept), len(votes), block[0][0], block[-1][1])
    require(raw_hash.hexdigest() == plan["input_sha256"][sample.RAW], "Raw source changed")
    return select(representatives, excluded, blocked, plan["expected_frame"])


def load_events(packet, manifest):
    events = packet_events(packet, ROOT / sample.RAW, manifest)
    raw = defaultdict(list)
    for (did, _), event in events.items():
        raw[did].append(event)
    return {"sampling": manifest, "events": events, "raw": raw, "packet": packet}


def timed(fn, *args):
    start = perf_counter()
    value = fn(*args)
    return value, perf_counter()-start


def baseline_cases(loaded):
    cfg = formal.Config(json.loads(CONFIG.read_bytes()))
    rng = np.random.default_rng(SETTINGS.seed)
    out = {}
    for item in sorted(loaded["sampling"]["selected"], key=lambda x: int(x["discussion_id"])):
        did = item["discussion_id"]
        raw = loaded["raw"][did]
        corpus, query = formal.build_corpus(did, item["article_title"], raw)
        require(len(corpus.observations) == item["n_votes"], "Vote count mismatch")
        (scan, p), t1 = timed(formal.cusum, corpus.observations, SETTINGS, rng)
        old = scan.time if p <= .1 else None
        new, t2 = timed(fb.sustained_time, did, raw)
        def rank(anchor):
            if anchor:
                return fb.anchored(corpus, query, cfg, anchor)
            graph = formal.build_graph(corpus, chain_gap_days=float(cfg.require("graph.chain_gap_days")))
            model = formal.BM25Retriever(cfg, graph)
            return [x.event_id for x in model.predict(corpus, query).attribution]
        a, ta = timed(rank, old)
        c, tc = timed(rank, new)
        ids = {e.event_id for e in corpus.events}
        for top in (a, c):
            require(len(set(top)) == len(top) == min(10, len(ids)) and set(top) <= ids, "Invalid top ten")
        require(old != new or a == c, "Equal timestamps must yield the same rankings")
        out[did] = dict(original=format_time(old) if old else "", sustained=format_time(new) if new else "",
                        A=a, C=c, candidates=sorted(ids), seconds=dict(original=t1, sustained=t2, A=ta, C=tc))
    return out


def verify(packet, plan, excluded, *, public_only=False):
    locked = encode(plan)
    require(PLAN.read_bytes() == locked, "Study plan or code changed")
    commit = json.loads((packet / "commitment.json").read_bytes())
    require(commit["plan_sha256"] == sha(locked) and set(commit["sha256"]) == set(PUBLIC+LOCKED),
            "Invalid commitment")
    for key in (PUBLIC if public_only else PUBLIC+LOCKED):
        fb.checked(packet/key, commit["sha256"][key])
    blind.check_packets(packet)
    if public_only:
        return
    require((packet/"coordinator/plan.json").read_bytes() == locked, "Plan copy changed")
    sample_rows = json.loads((packet/"coordinator/manifest.json").read_bytes())["selected"]
    ids = [row["discussion_id"] for row in sample_rows]
    events, _ = blind._discussions((packet/"discussions.md").read_text())
    require(ids == list(events) == sorted(ids, key=lambda d: order(d, "reading")) and not set(ids) & excluded.keys()
            and len({r["normalized_title"] for r in sample_rows}) == len(ids)
            and Counter(r["stratum"] for r in sample_rows) == dict.fromkeys(plan["expected_frame"], QUOTA),
            "Sample order, identity or strata changed")
    cases = json.loads((packet/"coordinator/baselines.json").read_bytes())
    require(set(cases) == set(ids) and all(set(cases[d]["candidates"]) == events[d].keys() for d in ids),
            "Candidate support changed")


def prepare(packet, plan, excluded):
    with new_folder(packet) as stage:
        if not PLAN.exists():
            with PLAN.open("xb") as f:
                f.write(encode(plan))
        require(PLAN.read_bytes() == encode(plan), "Existing study lock differs")
        print("抽样方案已锁定，开始扫描语料并排除历史讨论。")
        selected = draw(plan, excluded)
        text, counts = sample.render_discussions(selected)
        text = text.decode().replace("正式标注阅读材料", "独立盲标阅读材料 · fallback_holdout_v1", 1)
        text = text.replace("证据引用只从发言正文复制。", "本阶段只填讨论表。", 1)
        guide = (ROOT / packets.GUIDE).read_bytes()
        packets.write_packets(stage, selected, text.encode(), guide)
        blind.check_packets(stage)
        manifest = dict(selected=[asdict(row) for row in selected], event_counts=counts,
                        excluded_discussions=excluded)
        loaded = load_events(stage, manifest)
        print("已核对 200 场原文和时间，开始计算两种检测器及 A、C 排名。")
        private = stage/"coordinator"
        private.mkdir(mode=0o700)
        (private/"plan.json").write_bytes(encode(plan))
        (private/"manifest.json").write_bytes(encode(manifest))
        (private/"baselines.json").write_bytes(encode(baseline_cases(loaded)))
        commit = dict(plan_sha256=sha(encode(plan)), sha256={k: digest(stage/k) for k in PUBLIC+LOCKED})
        (stage/"commitment.json").write_bytes(encode(commit))
        verify(stage, plan, excluded)
    print(f"第一阶段完成。只向两位标注者分别交付 {packet}/for_A.zip 和 {packet}/for_B.zip。")
    print(f"收齐两份已填讨论表后放入 {packet}，再运行 adjudicate。")


def decision_files(packet):
    stats = blind.check_submissions(packet)
    files = {name: blind._read(packet, name) for name in (*SHEETS, "discussions.md", "commitment.json")}
    left, right = (freeze.table(files[name], blind.HEADER) for name in SHEETS)
    decisions = []
    details = ["# 讨论分歧核对", "", "请对照上级目录 discussions.md 的完整原文填写仲裁表。"
               "保留前两列，按原标注指南填写 final_ 开头的六列。另存为 discussion_adjudication_confirmed.csv。", ""]
    for did in left:
        a, b = left[did], right[did]
        if freeze.core(a) == freeze.core(b):
            continue
        keys = [*freeze.CORE, blind.CROSS]
        issue = ",".join(k for k, x, y in zip(keys, freeze.core(a), freeze.core(b)) if x != y)
        decisions.append([did, issue, *[""]*6])
        details.append(f"## 讨论 {did}\n")
        for role, row in (("A", a), ("B", b)):
            details.append(f"- {role} " + " · ".join(row[k] or "空" for k in blind.HEADER[2:]))
        details.append("")
    require(len(decisions) == stats["discussions_to_review"], "Inconsistent review count")
    template = sample.blank_csv(freeze.DECISIONS, decisions)
    audit = dict(submissions={k: sha(v) for k, v in files.items()}, stats=stats,
                 review_ids=[row[0] for row in decisions], template_sha256=sha(template))
    return files, audit, template, "\n".join(details)


def adjudicate(packet):
    files, audit, template, details = decision_files(packet)
    with new_folder(packet/"adjudication_v1") as out:
        for name in SHEETS:
            (out/name).write_bytes(files[name])
        (out/"audit.json").write_bytes(encode(audit))
        (out/"discussion_adjudication.csv").write_bytes(template)
        (out/"review_cases.md").write_text(details, encoding="utf-8")
    print(f"交表检查通过。有 {len(audit['review_ids'])} 场需要人工仲裁。")
    if audit["review_ids"]:
        print(f"请查看 {packet}/adjudication_v1/review_cases.md，完成仲裁后执行 freeze。")
    else:
        print("无分歧，可执行 freeze。")


def freeze_labels(packet):
    files, audit, template, _ = decision_files(packet)
    folder = packet/"adjudication_v1"
    require(encode(audit) == (folder/"audit.json").read_bytes(), "A/B submissions changed")
    files[freeze.TEMPLATE] = freeze.checked(packet/freeze.TEMPLATE, sha(template))
    files[freeze.CONFIRMED] = blind._read(packet, freeze.CONFIRMED) if audit["review_ids"] else template
    rows = freeze.merge(files, audit)
    for name in SHEETS:
        freeze.checked(folder/name, sha(files[name]))
    labels = {row["discussion_id"]: row.copy() for row in rows if row["eval_time"]}
    tables = [freeze.table(files[name], blind.HEADER) for name in SHEETS]
    for did, row in labels.items():
        row["note"] = row["adjudication_note"] or "\n\n".join(
            role + " " + table[did]["note"] for role, table in zip("AB", tables))
    with new_folder(packet/"frozen_labels_v1") as out:
        (out/"discussion_labels.csv").write_bytes(freeze.as_csv(rows))
        (out/"located.json").write_bytes(encode(labels))
        for name, content in files.items():
            target = out/"inputs"/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        hashes = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
        (out/"manifest.json").write_bytes(encode(hashes))
    print(f"已冻结 {len(rows)} 场讨论标签，其中 {len(labels)} 场纳入证据排序。")


def frozen(packet):
    folder = packet/"frozen_labels_v1"
    hashes = json.loads((folder/"manifest.json").read_bytes())
    for name, expected in hashes.items():
        freeze.checked(folder/name, expected)
    require(digest(packet/"commitment.json") == hashes["inputs/commitment.json"], "Different sample")
    labels = json.loads(freeze.checked(folder/"located.json", hashes["located.json"]))
    require(labels, "没有可定位参考讨论，无法评证据排序。")
    return labels, digest(folder/"manifest.json")


def ranking_setting(cases, labels, bge):
    require(labels.keys() <= cases.keys(), "Unknown frozen discussion")
    require(bge.keys() == {d for d in labels if not cases[d]["sustained"]}, "Incorrect fallback set")
    ids, pool, rankings, modes, counts = set(labels), set(), {}, {}, {}
    for d in ids:
        case = cases[d]
        candidates = set(case["candidates"])
        counts[d] = len(candidates)
        for arm in ARMS:
            anchor = case["original" if arm == "A" else "sustained"]
            mode = "tergra" if anchor else ("bge" if arm == "D" else "bm25")
            top = bge[d] if mode == "bge" else case["A" if arm == "A" else "C"]
            require(len(set(top)) == len(top) == min(10, len(candidates)) and set(top) <= candidates,
                    f"Invalid ranking {d}/{arm}")
            rankings[d, arm], modes[d, arm] = top, mode
            pool.update((d, e) for e in top)
    return dict(discussions=ids, pool=pool, rankings=rankings, ranking_modes=modes, candidate_counts=counts)


def rank(packet, ranker):
    labels, frozen_sha = frozen(packet)
    cases = json.loads((packet/"coordinator/baselines.json").read_bytes())
    manifest = json.loads((packet/"coordinator/manifest.json").read_bytes())
    loaded = load_events(packet, manifest)
    loaded["labels"] = labels
    bge = {}
    with new_folder(packet/"evidence") as out:
        for item in manifest["selected"]:
            d = item["discussion_id"]
            if d not in labels or cases[d]["sustained"]:
                continue
            corpus, query = formal.build_corpus(d, item["article_title"], loaded["raw"][d])
            scores = ranker.score(fb.BGE, query.text, corpus.events)
            require(len(scores) == len(corpus.events) and
                    {s.event_id for s in scores} == set(cases[d]["candidates"]), "BGE candidate mismatch")
            ranker.diagnostics[-1]["discussion_id"] = d
            bge[d] = [s.event_id for s in scores[:10]]
            if len(bge) % 10 == 0:
                print(f"已完成 {len(bge)} 场 BGE 推理。", flush=True)
        setting = ranking_setting(cases, labels, bge)
        formal.create_review(out, setting["pool"], loaded)
        review = out/"review"
        guide = (review/"README.md").read_text(encoding="utf-8")
        guide = guide.replace("两种实验设置及全部比较方法的候选已去重混合，跨设置同一发言只判断一次。",
                              "各方法的候选均已去重，同一发言只判断一次。")
        guide = guide.split("完成全部 ")[0].rstrip() + "\n\n全部人工确认后交回本目录的填写表。\n"
        (review/"README.md").write_text(guide, encoding="utf-8")
        (out/"bge.json").write_bytes(encode(dict(rankings=bge, runtime=ranker.metadata,
                                                diagnostics=ranker.diagnostics)))
        names = ("bge.json", "review/README.md", "review/discussions.md", "review/review_pool.csv")
        (out/"manifest.json").write_bytes(encode(dict(
            frozen_sha256=frozen_sha, hashes={name: digest(out/name) for name in names})))
    print(f"证据评审池已生成。仅分发 {packet}/evidence/review/，全部核验后运行 score。")


def score(packet, plan):
    labels, frozen_sha = frozen(packet)
    folder = packet/"evidence"
    meta = json.loads((folder/"manifest.json").read_bytes())
    require(meta["frozen_sha256"] == frozen_sha, "Frozen cohort changed")
    def read(name):
        return freeze.checked(folder/name, meta["hashes"][name])
    read("review/README.md")
    read("review/discussions.md")
    judged = blind._read(folder, "review/review_pool_judged.csv")
    judgments = scoring.checked_judgments(read("review/review_pool.csv"), judged)
    manifest = json.loads((packet/"coordinator/manifest.json").read_bytes())
    cases = json.loads((packet/"coordinator/baselines.json").read_bytes())
    neural = json.loads(read("bge.json"))
    setting = ranking_setting(cases, labels, neural["rankings"])
    require(judgments.keys() == setting["pool"], "Evidence pool differs from the three-arm union")
    rows = scoring.score_setting(setting, judgments, ARMS)
    scores = scoring.aggregate(rows, ARMS)
    lookup = {(x["discussion_id"], x["method"]): x for x in rows}
    strata = {r["discussion_id"]: r["stratum"] for r in manifest["selected"]}
    comparisons = {}
    for left, right in (("C", "A"), ("D", "C")):
        paired = {}
        for metric in ("ndcg_at_10", "direct_precision_at_10", "before_after_coverage_at_10"):
            deltas = {}
            for d in labels:
                x, y = lookup[d, left][metric], lookup[d, right][metric]
                require((x is None) == (y is None), "Unpaired eligibility")
                if x is not None:
                    deltas[d] = x - y
            paired[metric] = scoring.paired_stratified_bootstrap(
                deltas, strata, seed=plan["bootstrap_seed"], draws=plan["bootstrap_draws"])
        comparisons[left+"-"+right] = paired
    costs = {k: sum(cases[d]["seconds"][k] for d in labels) for k in ("original", "sustained", "A", "C")}
    costs["bge_inference"] = sum(x["inference_seconds"] for x in neural["diagnostics"])
    costs["D"] = costs["bge_inference"] + sum(cases[d]["seconds"]["C"] for d in labels if cases[d]["sustained"])
    report = dict(n=len(labels), pool=len(judgments), scores=scores, comparisons=comparisons, seconds=costs,
                  modes={a: dict(Counter(setting["ranking_modes"][d, a] for d in labels)) for a in ARMS},
                  judgments_sha256=sha(judged), evidence_manifest_sha256=digest(folder/"manifest.json"),
                  plan_sha256=sha(encode(plan)), primary=plan["primary"], secondary=plan["secondary"])
    def fmt(x):
        return "不可估计" if x is None else f"{x:.4f}"
    lines = ["# AfD 独立证据验证", "", f"有人工参考区间的讨论共 {len(labels)} 场，评审池 {len(judgments)} 条。",
             "A 为原 CUSUM + BM25，C 为持续版 + BM25，D 为持续版 + BGE。", "",
             "| 组别 | nDCG@10 | 有效场次 | 直接证据精度@10 | 双阶段覆盖@10 | 回退场次 |",
             "|---|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        s = scores[a]
        count = len(labels) - report["modes"][a].get("tergra", 0)
        lines.append(f"| {a} | {fmt(s['ndcg_at_10']['mean'])} | {s['ndcg_at_10']['discussions']} | "
                     f"{fmt(s['direct_precision_at_10']['mean'])} | {fmt(s['before_after_coverage_at_10']['mean'])} | {count} |")
    for key, table in comparisons.items():
        x = table["ndcg_at_10"]
        lines += ["", f"{key} 的 nDCG@10 平均差为 {fmt(x['mean_difference'])}，"
                  f"分层配对 95% 区间为 [{fmt(x['ci_95_lower'])}, {fmt(x['ci_95_upper'])}]。"]
    lines += ["", "主比较为 C−A，次比较为 D−C。所有方法共用本轮三组前十条并集计算理想排名。"
              "理想 DCG 为零仅排除该场的 nDCG。不同评审池的分数不能直接比较。", "",
              f"BGE 推理耗时 {costs['bge_inference']:.2f} 秒，不含加载时间。分项耗时见 metrics.json。"]
    with new_folder(packet/"pooled_eval") as out:
        (out/"judgments_snapshot.csv").write_bytes(judged)
        formal.write_csv(out/"per_discussion.csv", list(rows[0]), rows)
        (out/"metrics.json").write_bytes(encode(report))
        (out/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"评分完成。报告见 {packet}/pooled_eval/summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("check", "prepare", "verify", "adjudicate", "freeze", "rank", "score"))
    step = parser.parse_args().step
    plan, excluded = inputs()
    if step == "check":
        for name in (sample.ARCHIVE, sample.RAW):
            require(digest(ROOT/name) == plan["input_sha256"][name], f"Input changed: {name}")
        print("预检通过。已核对历史清单、语料、算法和配置。未抽样、未推理、未生成实验目录。")
    elif step == "prepare":
        prepare(PACKET, plan, excluded)
    else:
        verify(PACKET, plan, excluded, public_only=step in ("adjudicate", "freeze"))
        if step == "verify":
            print("两套盲标包、抽样、候选和排名文件校验通过。")
        elif step == "adjudicate":
            adjudicate(PACKET)
        elif step == "freeze":
            freeze_labels(PACKET)
        elif step == "rank":
            ranker = models.NeuralRanker(json.loads(MODEL.read_bytes()), ROOT/"cache/huggingface",
                                         device="cpu", threads=1, batch_size=8, local_files_only=True)
            try:
                rank(PACKET, ranker)
            finally:
                ranker.close()
        else:
            score(PACKET, plan)


if __name__ == "__main__":
    main()
