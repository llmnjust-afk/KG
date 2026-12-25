"""Prospective, discussion-disjoint AfD comparison of V and D' on Both@5."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import run_afd_fallback_holdout as base
from pre_review_afd_acl import controls, put_votes_first
from reproduce_afd_acl_v2 import exact_direction_p
from review_afd_acl_round4 import Entry, expected_both, expected_dcg, groups, outcomes
from run_afd_fallback_holdout import (ROOT, blind, digest, encode, fb, formal, freeze,
                                      models, new_folder, packets, require, sample, scoring, sha)

PACKET = ROOT / "data/afd/acl_holdout_v1"
PLAN = PACKET.with_suffix(".plan.json")
SEED, QUOTA = 20261221, 50
ARMS = ("A", "C", "D", "M", "C_votes", "D_votes", "V")
METRIC = "before_after_coverage_at_5"
ROLES = ("R1", "R2")
PRIOR_PLAN = "4a649a0c2714eaf69a0981ef862316b3c361932bf45e1dda5389c65cadba219e"
PRIOR_SAMPLE = "aca8bcc0d754ead56853cb057e2a909d75a117c50b0d5a8f383029d1a7b1b131"


def inputs():
    prior, excluded = base.inputs()
    require(fb.checked(base.PLAN, PRIOR_PLAN) == encode(prior), "Historical code or plan changed")
    path = base.PACKET / "coordinator/manifest.json"
    old = json.loads(fb.checked(path, PRIOR_SAMPLE))
    require(old["excluded_discussions"] == excluded, "Historical exclusions changed")
    counts = Counter(r["stratum"] for r in old["selected"])
    require(counts == dict.fromkeys(prior["expected_frame"], 50), "Incomplete prior cohort")
    for row in old["selected"]:
        did = row["discussion_id"]
        require(did not in excluded, "Repeated prior ID")
        excluded[did] = prior["edition"]
    require(len(excluded) == 1258, "Wrong historical exclusion count")
    hashes = dict(prior["input_sha256"])
    for file in (base.PLAN, path, Path(__file__).resolve(), ROOT / "docs/AFD-ACL-HOLDOUT-V1.md",
                 ROOT / "scripts/afd_acl_holdout_v1.sbatch", ROOT / "scripts/pre_review_afd_acl.py",
                 ROOT / "scripts/reproduce_afd_acl_v2.py", ROOT / "scripts/review_afd_acl_round4.py"):
        hashes[file.relative_to(ROOT).as_posix()] = digest(file)
    plan = dict(edition=PACKET.name, seed=SEED, per_stratum=QUOTA, total=200,
                expected_frame={k: n-counts[k] for k, n in prior["expected_frame"].items()},
                excluded_sha256=sha(encode(excluded)), excluded_count=len(excluded),
                input_sha256=hashes, cusum=prior["cusum"], detector_alpha=prior["alpha"],
                arms=list(ARMS), primary="V-D_votes", metric=METRIC, primary_review="R1",
                robustness_review="R2", secondary_control="uniform_within_vote_status_full_support",
                min_useful_primary_delta=.05, test="two_sided_exact_mcnemar", test_alpha=.05,
                bootstrap_seed=13, bootstrap_draws=10000, stopping="single_fixed_sample")
    return plan, excluded


def order(did, purpose):
    return sha(f"afd-acl-holdout-v1\0{SEED}\0{purpose}\0{did}".encode()), int(did)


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
    """Keep the original title representative, then apply the new sampling key."""
    require(digest(ROOT / sample.ARCHIVE) == plan["input_sha256"][sample.ARCHIVE], "Title archive changed")
    titles = sample.titles_from_archive()
    missing = sorted(excluded.keys() - titles.keys())
    require(missing == json.loads(base.HISTORY.read_bytes())["missing_title_ids"], "Missing title list changed")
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


def verify(packet, plan, excluded, *, public_only=False):
    locked = encode(plan)
    require(PLAN.read_bytes() == locked, "Study plan or code changed")
    commit = json.loads((packet / "commitment.json").read_bytes())
    require(commit["plan_sha256"] == sha(locked) and set(commit["sha256"]) == set(base.PUBLIC+base.LOCKED),
            "Invalid commitment")
    for key in (base.PUBLIC if public_only else base.PUBLIC+base.LOCKED):
        fb.checked(packet/key, commit["sha256"][key])
    blind.check_packets(packet)
    if public_only:
        return
    require((packet/"coordinator/plan.json").read_bytes() == locked, "Plan copy changed")
    manifest = json.loads((packet/"coordinator/manifest.json").read_bytes())
    require(manifest["excluded_discussions"] == excluded, "Historical scope changed")
    sample_rows = manifest["selected"]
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
    if packet.exists() or packet.is_symlink():
        verify(packet, plan, excluded)
        print(f"已核验已有的两份盲标包，保留所有文件，不重复抽样。目录为 {packet}")
        return
    with new_folder(packet) as stage:
        if not PLAN.exists():
            with PLAN.open("xb") as f:
                f.write(encode(plan))
        require(PLAN.read_bytes() == encode(plan), "Existing study lock differs")
        print(f"抽样前已锁定方案，SHA-256 为 {sha(encode(plan))}。开始排除 {len(excluded)} 场历史讨论及可匹配标题。")
        selected = draw(plan, excluded)
        print(f"已核对剩余 {sum(plan['expected_frame'].values())} 个标题，四层各抽取 {QUOTA} 场。")
        text, counts = sample.render_discussions(selected)
        text = text.decode().replace("正式标注阅读材料", "独立盲标阅读材料 · acl_holdout_v1", 1)
        text = text.replace("证据引用只从发言正文复制。", "本阶段只填讨论表。", 1)
        guide = (ROOT / packets.GUIDE).read_bytes()
        packets.write_packets(stage, selected, text.encode(), guide)
        blind.check_packets(stage)
        manifest = dict(selected=[asdict(row) for row in selected], event_counts=counts,
                        excluded_discussions=excluded)
        loaded = base.load_events(stage, manifest)
        print("已核对 200 场原文和时间，开始计算两种检测器及 A、C 排名。")
        private = stage/"coordinator"
        private.mkdir(mode=0o700)
        (private/"plan.json").write_bytes(encode(plan))
        (private/"manifest.json").write_bytes(encode(manifest))
        (private/"baselines.json").write_bytes(encode(base.baseline_cases(loaded)))
        commit = dict(plan_sha256=sha(encode(plan)), sha256={k: digest(stage/k) for k in base.PUBLIC+base.LOCKED})
        (stage/"commitment.json").write_bytes(encode(commit))
        verify(stage, plan, excluded)
    print(f"第一阶段完成。只向两位标注者分别交付 {packet}/for_A.zip 和 {packet}/for_B.zip。")
    print(f"收齐两份已填讨论表后放入 {packet}，再运行 adjudicate。")


def load_cohort(packet):
    labels, frozen_sha = base.frozen(packet)
    manifest = json.loads((packet / "coordinator/manifest.json").read_bytes())
    cases = json.loads((packet / "coordinator/baselines.json").read_bytes())
    loaded = base.load_events(packet, manifest)
    loaded["labels"] = labels
    return loaded, cases, frozen_sha


def vote_label(event):
    meta = event["meta"]
    return meta["label"] if meta["type"] == "vote" and meta.get("label") in ("keep", "delete") else ""


def random_support(candidates, binary):
    """Events with nonzero chance of being in the vote-first top ten."""
    return binary if len(binary) >= 10 else candidates


def ranking_setting(loaded, cases, bge):
    setting = base.ranking_setting(cases, loaded["labels"], bge)
    cfg = formal.Config(json.loads(base.CONFIG.read_bytes()))
    rankings = setting["rankings"]
    for item in loaded["sampling"]["selected"]:
        d = item["discussion_id"]
        if d not in loaded["labels"]:
            continue
        raw = loaded["raw"][d]
        candidates = set(cases[d]["candidates"])
        binary = {str(e["id"]) for e in raw if vote_label(e)}
        require(len(binary) == item["n_votes"] and binary <= candidates, "Incorrect vote support")
        lists = controls(d, item, raw, binary, cases[d], cfg)
        extra = {"M": lists["gate_midpoint"], "V": lists["vote_then_lexical"],
                 "C_votes": put_votes_first(rankings[d, "C"], binary),
                 "D_votes": put_votes_first(rankings[d, "D"], binary)}
        for name, top in extra.items():
            require(len(set(top)) == len(top) == min(10, len(candidates)) and set(top) <= candidates,
                    f"Bad ranking {name}/{d}")
            rankings[d, name] = top
            setting["ranking_modes"][d, name] = name
            setting["pool"].update((d, e) for e in top)
        setting["pool"].update((d, e) for e in random_support(candidates, binary))
    return setting


def rankings_bytes(setting):
    return encode({d: {a: setting["rankings"][d, a] for a in ARMS} for d in setting["discussions"]})


def review_packets(out, loaded, setting):
    with TemporaryDirectory(dir=out) as temp:
        formal.create_review(Path(temp), setting["pool"], loaded)
        src = Path(temp) / "review"
        guide = (src / "README.md").read_text(encoding="utf-8").split("完成全部 ")[0].rstrip()
        guide = guide.replace("两种实验设置及全部比较方法的候选已去重混合，跨设置同一发言只判断一次。",
                              "所有候选均已去重，每条发言独立判断一次。")
        discussion = (src / "discussions.md").read_bytes()
        template = (src / "review_pool.csv").read_bytes()
    require(scoring.index_rows(scoring.read_csv(template)[1]).keys() == setting["pool"], "Partial review form")
    dest = out / "review"
    dest.mkdir()
    (dest / "review_pool.csv").write_bytes(template)
    for role in ROLES:
        name = f"review_pool_judged_{role}.csv"
        readme = guide.replace("review_pool_judged.csv", name) + "\n\n请独立完成整表，只交回填写的 CSV 文件。\n"
        files = {"README.md": readme.encode(), "discussions.md": discussion,
                 "review_pool.csv": template, name: template}
        path = dest / f"for_{role}.zip"
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
            for key, value in files.items():
                z.writestr(key, value)
        with ZipFile(path) as z:
            require(set(z.namelist()) == files.keys() and all(z.read(k) == v for k, v in files.items()),
                    "Bad blind packet")


def rank(packet):
    loaded, cases, frozen_sha = load_cohort(packet)
    with new_folder(packet / "evidence") as out:
        ranker = models.NeuralRanker(json.loads(base.MODEL.read_bytes()), ROOT / "cache/huggingface",
                                     device="cpu", threads=1, batch_size=8, local_files_only=True)
        bge = {}
        start = perf_counter()
        try:
            for item in loaded["sampling"]["selected"]:
                d = item["discussion_id"]
                if d not in loaded["labels"] or cases[d]["sustained"]:
                    continue
                corpus, query = formal.build_corpus(d, item["article_title"], loaded["raw"][d])
                scores = ranker.score(fb.BGE, query.text, corpus.events)
                require(len(scores) == len(corpus.events) and
                        {s.event_id for s in scores} == set(cases[d]["candidates"]), "BGE candidate mismatch")
                ranker.diagnostics[-1]["discussion_id"] = d
                bge[d] = [s.event_id for s in scores[:10]]
                if len(bge) % 10 == 0:
                    print(f"已完成 {len(bge)} 场 BGE 推理。", flush=True)
            runtime = dict(bge_wall=perf_counter()-start,
                           bge_inference=sum(r["inference_seconds"] for r in ranker.diagnostics))
            (out / "bge.json").write_bytes(encode(dict(rankings=bge, runtime=ranker.metadata,
                                                        diagnostics=ranker.diagnostics)))
        finally:
            ranker.close()
        setting, runtime["all_controls_and_checks"] = base.timed(ranking_setting, loaded, cases, bge)
        (out / "rankings.json").write_bytes(rankings_bytes(setting))
        review_packets(out, loaded, setting)
        names = ["bge.json", "rankings.json", "review/review_pool.csv", *[f"review/for_{r}.zip" for r in ROLES]]
        meta = dict(frozen_sha256=frozen_sha, seconds=runtime, hashes={k: digest(out / k) for k in names})
        (out / "manifest.json").write_bytes(encode(meta))
    print(f"共 {len(loaded['labels'])} 场、{len(setting['pool'])} 条候选，分别交付 evidence/review/for_R1.zip 和 for_R2.zip。")


def judgment_tables(folder, template):
    people, tables, raw = {}, {}, {}
    for role in ROLES:
        data = blind._read(folder, f"review/review_pool_judged_{role}.csv")
        tables[role] = scoring.checked_judgments(template, data)
        raw[role] = data
        by_discussion = defaultdict(set)
        for row in scoring.read_csv(data)[1]:
            by_discussion[row["discussion_id"]].add(row["reviewer_id"].strip().casefold())
        require(all(len(ids) == 1 for ids in by_discussion.values()), "同一轮的同场讨论应由同一人完整评审")
        people[role] = set.union(*by_discussion.values())
    require(people["R1"].isdisjoint(people["R2"]), "两份评审的人员编号有重复")
    return tables, raw


def entry(event, judgment):
    speaker = event.get("speaker") or ""
    if speaker.strip().casefold() in {"", "anon", "[deleted]"}:
        speaker = ""
    phase = {"before": "B", "after": "A"}.get(judgment["phase"], "")
    return Entry(vote_label(event), speaker, event["timestamp"], judgment["grade"], phase)


def evaluate(loaded, setting, judgments, plan):
    require(judgments.keys() == setting["pool"], "Pool mismatch")
    rows = scoring.score_setting(setting, judgments, ARMS)
    entries = defaultdict(dict)
    for (d, e), val in judgments.items():
        entries[d][e] = entry(loaded["events"][d, e], val)
    by_id = {(row["discussion_id"], row["method"]): row for row in rows}
    for d, pool in entries.items():
        label = loaded["labels"][d]
        lo, hi = (loaded["events"][d, label["interval_"+k+"_event_id"]]["timestamp"] for k in ("start", "end"))
        for arm in ARMS:
            row = by_id[d, arm]
            ranked = [pool[e] for e in setting["rankings"][d, arm]]
            for k in (5, 10):
                result = outcomes(ranked[:k], lo, hi)
                require(result["both"] == row[f"before_after_coverage_at_{k}"], "Both mismatch")
                row[f"two_per_phase_at_{k}"] = result["two_per_phase"]
        # All votes are judged. Any omitted nonvotes have zero probability of entry at both cutoffs.
        values = list(pool.values())
        ideal = scoring.dcg(sorted((v.grade for v in values), reverse=True), 10)
        uniform = {"ndcg_at_10": expected_dcg(values)/ideal if ideal else None}
        for k in (5, 10):
            blocks = [g[:4] for g in groups(values, k)]
            uniform[f"before_after_coverage_at_{k}"] = expected_both(blocks)
        by_id[d, "U"] = uniform
        for key, value in uniform.items():
            by_id[d, "V"]["uniform_"+key] = value
    scores = scoring.aggregate(rows, ARMS)
    for arm in ARMS:
        for k in (5, 10):
            key = f"two_per_phase_at_{k}"
            scores[arm][key] = {"mean": mean(by_id[d, arm][key] for d in entries), "discussions": len(entries)}
    strata = {x["discussion_id"]: x["stratum"] for x in loaded["sampling"]["selected"]}
    comparisons = {}
    for a, b in (("V", "D_votes"), ("V", "U"), ("V", "C"), ("V", "C_votes"), ("C", "M"), ("D", "C")):
        pair = comparisons[f"{a}-{b}"] = {}
        for metric in (METRIC, "before_after_coverage_at_10", "ndcg_at_10"):
            delta = {}
            for d in sorted(entries):
                left, right = by_id[d, a][metric], by_id[d, b][metric]
                require((left is None) == (right is None), "Unpaired eligibility")
                if left is not None:
                    delta[d] = left-right
            pair[metric] = scoring.paired_stratified_bootstrap(
                delta, strata, seed=plan["bootstrap_seed"], draws=plan["bootstrap_draws"])
            if f"{a}-{b}" == plan["primary"] and metric == METRIC:
                wins, losses = sum(x == 1 for x in delta.values()), sum(x == -1 for x in delta.values())
                pair[metric].update(wins=wins, losses=losses, ties=len(delta)-wins-losses,
                                    exact_p=exact_direction_p(wins, losses))
    return dict(scores=scores, comparisons=comparisons), rows


def score(packet, plan):
    loaded, cases, frozen_sha = load_cohort(packet)
    folder = packet / "evidence"
    meta = json.loads((folder / "manifest.json").read_bytes())
    require(meta["frozen_sha256"] == frozen_sha, "Frozen cohort changed")
    for key in meta["hashes"]:
        freeze.checked(folder / key, meta["hashes"][key])
    setting = ranking_setting(loaded, cases, json.loads((folder / "bge.json").read_bytes())["rankings"])
    require(rankings_bytes(setting) == (folder / "rankings.json").read_bytes(), "Ranking changed")
    tables, data = judgment_tables(folder, (folder / "review/review_pool.csv").read_bytes())
    n, size = len(loaded["labels"]), len(setting["pool"])
    report = dict(n=n, pool=size, plan_sha256=sha(encode(plan)), primary=plan["primary"], metric=METRIC,
                  evidence_manifest_sha256=digest(folder / "manifest.json"), frozen_sha256=frozen_sha,
                  seconds=meta["seconds"], judgments_sha256={r: sha(v) for r, v in data.items()})
    report["seconds"]["baseline"] = {key: sum(cases[d]["seconds"][key] for d in loaded["labels"])
                                     for key in ("original", "sustained", "A", "C")}
    report["bge_discussions"] = sum(not cases[d]["sustained"] for d in loaded["labels"])
    lines = ["# AfD 新讨论独立验证", "", f"在 200 场中有 {n} 场可定位，每轮评审 {size} 条发言。",
             f"其中 {report['bge_discussions']} 场需要 BGE 回退。主比较为 R1 的 V 减 D′，R2 只检查稳健性。", ""]
    with new_folder(packet / "pooled_eval") as out:
        for role in ROLES:
            report[role], rows = evaluate(loaded, setting, tables[role], plan)
            (out / f"judgments_{role}.csv").write_bytes(data[role])
            formal.write_csv(out / f"per_discussion_{role}.csv", list(rows[0]) + [
                "uniform_"+m for m in ("ndcg_at_10", METRIC, "before_after_coverage_at_10")], rows)
            x = report[role]["comparisons"][plan["primary"]][METRIC]
            lines += [f"## {role}", "", f"V 的 Both@5 相对 D′ 变化 {x['mean_difference']:+.2%}，"
                      f"分层配对 95% 区间为 [{x['ci_95_lower']:.2%}, {x['ci_95_upper']:.2%}]。",
                      f"胜 {x['wins']} 场，负 {x['losses']} 场，平 {x['ties']} 场，双侧精确 p = {x['exact_p']:.5g}。", "",
                      "| 方法 | Both@5 | Both@10 | 每侧两人@5 | nDCG@10 |",
                      "|---|---:|---:|---:|---:|"]
            for arm, stats in report[role]["scores"].items():
                values = [stats[m]["mean"] for m in (METRIC, "before_after_coverage_at_10",
                                                     "two_per_phase_at_5", "ndcg_at_10")]
                lines.append("| " + arm + " | " + " | ".join("无定义" if v is None else f"{v:.4f}" for v in values) + " |")
            u = report[role]["comparisons"]["V-U"][METRIC]
            lines += ["", f"V 相对全场仅按票型分组、组内均匀随机的期望 Both@5 变化 {u['mean_difference']:+.2%}。", ""]
        lines += ["预设实际价值参考为 5 个百分点。样本规模有限，区间跨零不能说明两种方法等效。",
                  "分项耗时、逐指标有效场数和辅助对照见 metrics.json。"]
        (out / "metrics.json").write_bytes(encode(report))
        (out / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"报告见 {packet}/pooled_eval/summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("check", "prepare", "verify", "adjudicate", "freeze", "rank", "score"))
    step = parser.parse_args().step
    plan, excluded = inputs()
    if PLAN.exists():
        require(PLAN.read_bytes() == encode(plan), "现有计划与当前代码或配置不一致，保留所有文件。")
    if step == "check":
        for key in (sample.RAW, sample.ARCHIVE):
            require(digest(ROOT / key) == plan["input_sha256"][key], f"Source changed: {key}")
        print(f"已核对历史 {len(excluded)} 场、原始语料、配置和方法。未抽样、未建立实验目录。")
    elif step == "prepare":
        prepare(PACKET, plan, excluded)
    else:
        verify(PACKET, plan, excluded)
        if step == "verify":
            print("抽样记录、排名承诺和两份独立盲标包校验通过。")
        elif step == "score":
            score(PACKET, plan)
        else:
            {"adjudicate": base.adjudicate, "freeze": base.freeze_labels, "rank": rank}[step](PACKET)


if __name__ == "__main__":
    main()
