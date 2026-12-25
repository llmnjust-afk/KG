"""Prospective AfD test of Two@5 on unseen discussions. 'check' never draws a sample."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import groupby
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from scipy.stats import binomtest

import afd_acl_display as disp
import run_afd_acl_holdout as previous
from kgor.methods.base import BM25
from run_afd_fallback_holdout import (ROOT, blind, digest, encode, fb, formal, freeze,
                                      new_folder, packets, require, sample, scoring, sha)
import run_afd_fallback_holdout as base

PACKET = ROOT/"data/afd/acl_generalization_v1"
PLAN = PACKET.with_suffix(".plan.json")
PROTOCOL = ROOT/"docs/AFD-ACL-GENERALIZATION-V1.md"
GUIDE = ROOT/"docs/AFD-ACL-GENERALIZATION-EVIDENCE-V1.md"
PRIOR_PLAN = "2a5bf73a3db99628398c15d455b80cbbd2e74972c5c8e5802f9584990d0401b4"
PRIOR_MANIFEST = "b30553971dd1a07fa827a19956a9cabb44f4b8c173f76506e68bb2c5cbd66ad2"
SEED, BLOCKS = 20261223, 5
QUOTAS = {"votes_10_plus": 160, "votes_4_9": 40}
ARMS = ("original", "pair", "alternate")
ROLES = ("R1", "R2")
BASE_FILES = (*base.PUBLIC, "coordinator/manifest.json")
REVIEW_FILES = ("rankings.json", "review/review_pool.csv", "review/for_R1.zip", "review/for_R2.zip")


def inputs():
    old, excluded = previous.inputs()
    require(fb.checked(previous.PLAN, PRIOR_PLAN) == encode(old), "Previous plan changed")
    source = previous.PACKET/"coordinator/manifest.json"
    data = json.loads(fb.checked(source, PRIOR_MANIFEST))
    previous.verify(previous.PACKET, old, excluded)
    require(data["excluded_discussions"] == excluded and len(data["selected"]) == 200, "Unexpected history")
    frame = Counter(old["expected_frame"])
    for row in data["selected"]:
        did = row["discussion_id"]
        require(did not in excluded, "Historical ID overlap")
        excluded[did] = old["edition"]
        frame[row["stratum"]] -= 1
    short = frame["sparse_4_9"]
    counts = {"votes_10_plus": sum(frame.values())-short, "votes_4_9": short}
    require(len(excluded) == 1458 and counts == {"votes_10_plus": 17077, "votes_4_9": 128319},
            "Historical exclusion or census mismatch")
    hashes = dict(old["input_sha256"])
    for path in (previous.PLAN, source, previous.PACKET/"commitment.json", Path(previous.__file__),
                 PROTOCOL, GUIDE, Path(__file__), Path(disp.__file__),
                 ROOT/"scripts/plan_afd_acl_generalization.py", ROOT/"scripts/afd_acl_generalization_v1.sbatch"):
        hashes[path.resolve().relative_to(ROOT).as_posix()] = digest(path)
    plan = dict(edition=PACKET.name, seed=SEED, blocks=BLOCKS, quota_each=QUOTAS, total=200*BLOCKS,
                input_sha256=hashes, excluded_count=len(excluded), excluded_sha256=sha(encode(excluded)),
                expected_frame=counts, strata="binary_vote_count_only", sampling="one_fixed_draw_by_title",
                stopping="all_blocks_once_no_top_up", weighting="equal_per_frozen_located_discussion",
                candidates="vote_first_bm25_top10", arms=list(ARMS), primary="alternate-minus-pair",
                metric="two5", primary_review="R1", robustness_review="R2", alpha=.05,
                test="two_sided_exact_conditional_mcnemar", bootstrap_draws=10000, bootstrap_seed=13,
                planning_discordance=.30, planning_effect=.15, target_power=.80,
                secondary=["b5", "count", "two10", "feasible5", "no_endpoint_credit_two5"],
                endpoints="stance_if_explicit_otherwise_transition_no_dual_credit",
                hash_seed=0)
    return plan, excluded


def order(did, stage):
    return sha(f"afd-acl-generalization-v1\0{SEED}\0{stage}\0{did}".encode()), int(did)


def stratum(n_votes):
    require(n_votes >= 4, "Too few votes")
    return "votes_10_plus" if n_votes >= 10 else "votes_4_9"


def scan(plan, excluded):
    """Read eligibility and count votes, without comparing votes from different periods."""
    require(digest(ROOT/sample.ARCHIVE) == plan["input_sha256"][sample.ARCHIVE], "Title archive changed")
    titles = sample.titles_from_archive()
    missing = sorted(excluded.keys() - titles.keys())
    require(missing == json.loads(base.HISTORY.read_bytes())["missing_title_ids"], "Missing title list changed")
    blocked = {sample.normalize(titles[d]) for d in excluded if d in titles}
    frame, seen, raw_hash = {}, set(), sha256()
    with (ROOT/sample.RAW).open("rb") as f:
        for did, group in groupby(sample.located_rows(f, raw_hash), lambda t: str(t[2]["conversation_id"])):
            require(did not in seen, "Non-contiguous discussion")
            seen.add(did)
            if did in excluded or did not in titles:
                continue
            key = sample.normalize(titles[did])
            if key in blocked:
                continue
            block = list(group)
            kept = [x for _, _, x in block if sample.usable(x)]
            if not 4 <= len(kept) <= 45:
                continue
            n_votes = sum(bool(previous.vote_label(x)) for x in kept)
            times = [x["timestamp"] for x in kept]
            if n_votes < 4 or max(times)-min(times) > 365*86400:
                continue
            # Use the historical representative within a title, independent of the sampling key.
            old = frame.get(key)
            if old is None or sample.ordering_key(did, "title") < sample.ordering_key(old.discussion_id, "title"):
                frame[key] = sample.Candidate(did, titles[did], key, stratum(n_votes), len(kept), n_votes,
                                              block[0][0], block[-1][1])
    require(raw_hash.hexdigest() == plan["input_sha256"][sample.RAW], "Raw source changed")
    require(Counter(x.stratum for x in frame.values()) == plan["expected_frame"], "Unexpected title census")
    return frame, blocked


def select(frame, blocked, excluded, plan):
    groups = defaultdict(list)
    for key, x in frame.items():
        require(key == x.normalized_title and key not in blocked and x.discussion_id not in excluded,
                "Previously used discussion or title")
        require(stratum(x.n_votes) == x.stratum, "Invalid stratum")
        groups[x.stratum].append(x)
    require({k: len(v) for k, v in groups.items()} == plan["expected_frame"], "Unexpected population")
    blocks = [[] for _ in range(plan["blocks"])]
    for group, size in plan["quota_each"].items():
        pool = sorted(groups[group], key=lambda x: order(x.discussion_id, "sample"))
        require(len(pool) >= len(blocks)*size, "Insufficient titles")
        for i, batch in enumerate(blocks):
            batch.extend(pool[i*size:(i+1)*size])
    require(len({x.discussion_id for block in blocks for x in block}) == plan["total"], "Repeated discussion")
    return [sorted(batch, key=lambda x: order(x.discussion_id, "reading")) for batch in blocks]


def folders(packet, plan):
    return [packet/f"batch_{i+1:02d}" for i in range(plan["blocks"])]


def hashes(root, names):
    return {name: digest(root/name) for name in names}


def verify(packet, plan, excluded):
    locked = encode(plan)
    require(blind._read(PLAN.parent, PLAN.name) == locked and blind._read(packet, "plan.json") == locked,
            "Protocol, inputs or software changed")
    commits = {}
    selected = []
    for batch in folders(packet, plan):
        commit = dict(plan_sha256=sha(locked), batch=batch.name, sha256=hashes(batch, BASE_FILES))
        require(blind._read(batch, "commitment.json") == encode(commit), "Batch changed")
        commits[batch.name] = sha(encode(commit))
        blind.check_packets(batch)
        rows = json.loads((batch/"coordinator/manifest.json").read_bytes())["selected"]
        ids = [x["discussion_id"] for x in rows]
        events, _ = blind._discussions((batch/"discussions.md").read_text())
        require(ids == list(events) == sorted(ids, key=lambda d: order(d, "reading")) and
                Counter(x["stratum"] for x in rows) == plan["quota_each"] and
                all(x["stratum"] == stratum(x["n_votes"]) and
                    sample.normalize(x["article_title"]) == x["normalized_title"] for x in rows),
                "Wrong batch order or strata")
        selected.extend(rows)
    require(blind._read(packet, "commitment.json") == encode(commits) and
            blind._read(packet, "excluded.json") == encode(excluded), "Batch set or exclusions changed")
    ids = {x["discussion_id"] for x in selected}
    require(len(ids) == len({x["normalized_title"] for x in selected}) == plan["total"] and
            ids.isdisjoint(excluded), "Overlapping discussions or titles")
    return selected


def prepare(packet, plan, excluded):
    if packet.exists() or packet.is_symlink():
        verify(packet, plan, excluded)
        print("已有盲标包核验通过。未重新抽样。")
        return
    with new_folder(packet) as stage:
        locked = encode(plan)
        if not PLAN.exists():
            with PLAN.open("xb") as f:
                f.write(locked)
        require(blind._read(PLAN.parent, PLAN.name) == locked, "Earlier lock changed")
        print(f"抽样前已锁定本地方案，SHA-256 为 {sha(locked)}。")
        (stage/"plan.json").write_bytes(locked)
        (stage/"excluded.json").write_bytes(encode(excluded))
        frame, blocked = scan(plan, excluded)
        draws = select(frame, blocked, excluded, plan)
        commits = {}
        for batch, selected in zip(folders(stage, plan), draws, strict=True):
            (batch/"coordinator").mkdir(parents=True)
            reading, event_counts = sample.render_discussions(selected)
            reading = reading.decode().replace("正式标注阅读材料", f"独立盲标阅读材料 {batch.name}", 1)
            reading = reading.replace("证据引用只从发言正文复制。", "本阶段只填讨论表。", 1)
            guide = (ROOT/packets.GUIDE).read_bytes()
            packets.write_packets(batch, selected, reading.encode(), guide)
            manifest = dict(selected=[asdict(x) for x in selected], event_counts=event_counts)
            (batch/"coordinator/manifest.json").write_bytes(encode(manifest))
            base.load_events(batch, manifest)
            commit = dict(plan_sha256=sha(locked), batch=batch.name, sha256=hashes(batch, BASE_FILES))
            (batch/"commitment.json").write_bytes(encode(commit))
            commits[batch.name] = sha(encode(commit))
        (stage/"commitment.json").write_bytes(encode(commits))
        verify(stage, plan, excluded)
    print(f"共 {plan['total']} 场。分别交付 {packet}/batch_*/for_A.zip 和各批 for_B.zip，保留批号。")


def check_adjudication(batch):
    files, audit, template, _ = base.decision_files(batch)
    for name in base.SHEETS:
        freeze.checked(batch/"adjudication_v1"/name, sha(files[name]))
    freeze.checked(batch/freeze.TEMPLATE, sha(template))
    freeze.checked(batch/"adjudication_v1/audit.json", sha(encode(audit)))
    return audit


def frozen(batch):
    """Allow zero located shifts in a batch. Recreate both decision inputs and the final merge."""
    folder = batch/"frozen_labels_v1"
    audit = check_adjudication(batch)
    names = (*base.SHEETS, "commitment.json", "discussions.md", freeze.TEMPLATE)
    files = {k: blind._read(batch, k) for k in names}
    files[freeze.CONFIRMED] = (blind._read(batch, freeze.CONFIRMED) if audit["review_ids"]
                               else files[freeze.TEMPLATE])
    manifest = {f"inputs/{k}": sha(v) for k, v in files.items()}
    for k, val in files.items():
        freeze.checked(folder/"inputs"/k, sha(val))
    rows = freeze.merge(files, audit)
    refs = {row["discussion_id"]: row.copy() for row in rows if row["eval_time"]}
    forms = [freeze.table(files[k], blind.HEADER) for k in base.SHEETS]
    for d, row in refs.items():
        row["note"] = row["adjudication_note"] or "\n\n".join(
            role+" "+form[d]["note"] for role, form in zip("AB", forms))
    for k, data in (("located.json", encode(refs)), ("discussion_labels.csv", freeze.as_csv(rows))):
        manifest[k] = sha(data)
        freeze.checked(folder/k, sha(data))
    freeze.checked(folder/"manifest.json", sha(encode(manifest)))
    return refs, sha(encode(manifest))


def process_forms(packet, plan, step):
    batches = folders(packet, plan)
    # Validate all returns before writing the first batch. Retrying a partially finished job is safe.
    for batch in batches:
        if step == "adjudicate":
            base.decision_files(batch)
        else:
            audit = check_adjudication(batch)
            if audit["review_ids"]:
                blind._read(batch, freeze.CONFIRMED)
    for batch in batches:
        print(batch.name)
        if step == "adjudicate":
            if not (batch/"adjudication_v1").exists():
                base.adjudicate(batch)
            print(f"需仲裁 {len(check_adjudication(batch)['review_ids'])} 场。")
        else:
            if not (batch/"frozen_labels_v1").exists():
                base.freeze_labels(batch)
            frozen(batch)


def read_cohort(packet, plan):
    labels, events, raw, selected, locks = {}, {}, {}, [], {}
    for batch in folders(packet, plan):
        refs, locks[batch.name] = frozen(batch)
        manifest = json.loads((batch/"coordinator/manifest.json").read_bytes())
        source = base.load_events(batch, manifest)
        require(refs.keys() <= source["raw"].keys() and labels.keys().isdisjoint(refs), "Foreign labels")
        labels.update(refs)
        events.update(source["events"])
        raw.update(source["raw"])
        selected.extend(manifest["selected"])
    return dict(labels=labels, events=events, raw=raw, sampling=dict(selected=selected)), locks


def signals_for(ids, events):
    # String IDs reproduce the lexical tie rule used in the manuscript.
    tie_ids = {e: i for i, e in enumerate(sorted(ids))}
    return [disp.Signal(bool(previous.vote_label(events[e])), events[e]["timestamp"], tie_ids[e]) for e in ids]


def rankings(item, raw):
    """Use only title and source events. Retain identical V membership for every comparison."""
    d = item["discussion_id"]
    corpus, query = formal.build_corpus(d, item["article_title"], raw)
    text = {e.event_id: e.text for e in corpus.events}
    events = {str(x["id"]): x for x in raw}
    require(len(text) == len(raw) == item["n_events"] and text.keys() == events.keys(), "Candidate mismatch")
    votes = {e for e, x in events.items() if previous.vote_label(x)}
    require(len(votes) == item["n_votes"], "Vote count changed")
    scores = BM25(text).scores(query.text)
    require(np.all(np.isfinite(scores)), "Nonfinite scores")
    score = dict(zip(text, scores/scores.max() if scores.max() > 0 else scores, strict=True))
    ids = sorted(text, key=lambda e: (e not in votes, -score[e], e))[:10]
    signals = signals_for(ids, events)
    result = {a: [ids[i] for i in disp.display(range(len(ids)), signals, a)] for a in ARMS}
    require(result["original"] == ids and all(sorted(x) == sorted(ids) for x in result.values()),
            "Different V candidates")
    return result


def all_ranks(cohort):
    return {d: rankings(x, cohort["raw"][d]) for x in cohort["sampling"]["selected"]
            if (d := x["discussion_id"]) in cohort["labels"]}


def pool_for(ranks):
    return {(d, e) for d, arms in ranks.items() for e in arms["original"]}


def review_packets(out, packet, plan, cohort, pool):
    # Keep the chronological context, with no method labels, rank positions or target metrics.
    review = out/"review"
    review.mkdir()
    with TemporaryDirectory(dir=out) as tmp:
        src = Path(tmp)
        with (src/"discussions.md").open("wb") as f:
            for batch in folders(packet, plan):
                text = blind._read(batch, "discussions.md")
                f.write(text[text.index("## 讨论 ".encode()):]+b"\n")
        formal.create_review(src, pool, dict(cohort, packet=src))
        book = (src/"review/discussions.md").read_bytes()
        template = (src/"review/review_pool.csv").read_bytes()
    require(scoring.index_rows(scoring.read_csv(template)[1]).keys() == pool, "Bad evidence pool")
    (review/"review_pool.csv").write_bytes(template)
    for role in ROLES:
        name = f"review_pool_judged_{role}.csv"
        guide = GUIDE.read_text().replace("{{FORM}}", name).encode()
        files = {"README.md": guide, "discussions.md": book, "review_pool.csv": template, name: template}
        with ZipFile(review/f"for_{role}.zip", "x", compression=ZIP_DEFLATED) as z:
            for k, data in files.items():
                z.writestr(k, data)
        with ZipFile(review/f"for_{role}.zip") as z:
            require(len(z.namelist()) == len(files) and all(z.read(k) == v for k, v in files.items()),
                    "Invalid evidence packet")


def rank(packet, plan):
    cohort, locks = read_cohort(packet, plan)
    ranks = all_ranks(cohort)
    pool = pool_for(ranks)
    if not pool:
        print("全部批次均无可定位转向，跳过发言评审。直接执行 score 记录无法估计。")
        return
    with new_folder(packet/"evidence") as out:
        (out/"rankings.json").write_bytes(encode(ranks))
        review_packets(out, packet, plan, cohort, pool)
        record = dict(plan_sha256=sha(encode(plan)), frozen=locks, sha256=hashes(out, REVIEW_FILES))
        (out/"manifest.json").write_bytes(encode(record))
    print(f"已冻结 {len(ranks)} 场、每人 {len(pool)} 条。分别交付 evidence/review/for_R1.zip 与 for_R2.zip。")


def case_scores(d, arms, cohort, table):
    ids = arms["original"]
    events = {str(x["id"]): x for x in cohort["raw"][d]}
    ref = cohort["labels"][d]
    anchors = [ref["interval_"+k+"_event_id"] for k in ("start", "end")]
    left, right = (events[e]["timestamp"] for e in anchors)
    signals = signals_for(ids, events)
    people, labels = {}, []
    for eid in ids:
        entry = previous.entry(events[eid], table[d, eid])
        speaker = people.setdefault(entry.speaker, len(people)+1) if entry.speaker else 0
        labels.append(disp.Judgment(entry.grade, entry.phase, speaker))
    no_ends = [x if e not in anchors else x._replace(phase="") for e, x in zip(ids, labels)]
    outcomes = {}
    for arm in ARMS:
        require(sorted(arms[arm]) == sorted(ids), "Membership changed")
        order_ids = [ids.index(e) for e in arms[arm]]
        result = disp.evaluate(order_ids, signals, labels, left, right)
        result["no_endpoint_credit_two5"] = int(disp.two(order_ids[:5], signals, no_ends, left, right))
        outcomes[arm] = result
    for k in ("b10", "two10", "feasible5"):
        require(len({x[k] for x in outcomes.values()}) == 1, "Inconsistent membership or speaker scoring")
    return outcomes


def contrast(values, strata, plan):
    x = scoring.paired_stratified_bootstrap(values, strata, seed=plan["bootstrap_seed"],
                                             draws=plan["bootstrap_draws"])
    return dict(delta=x["mean_difference"], low95=x["ci_95_lower"], high95=x["ci_95_upper"])


def counts(rows):
    w = sum(x["alternate_two5"] > x["pair_two5"] for x in rows)
    l = sum(x["alternate_two5"] < x["pair_two5"] for x in rows)
    b = sum(x["alternate_two5"] and x["pair_two5"] for x in rows)
    return dict(n=len(rows), wins=w, losses=l, both=b, neither=len(rows)-w-l-b,
                delta=(w-l)/len(rows) if rows else None)


def evaluate(cohort, ranks, table, plan):
    require(table.keys() == pool_for(ranks) and ranks.keys() == cohort["labels"].keys() and ranks,
            "Missing frozen discussion or incomplete judgment table")
    for key, val in table.items():
        require(val["grade"] != 2 or val["phase"] in {"before", "after", "transition"},
                f"{key}: review guide requires a phase for direct evidence")
    strata = {x["discussion_id"]: x["stratum"] for x in cohort["sampling"]["selected"]}
    metrics = ("two5", "b5", "count", "two10", "feasible5", "no_endpoint_credit_two5")
    rows = []
    for d, arms in ranks.items():
        scores = case_scores(d, arms, cohort, table)
        # Reconstruct old proxy groups only after the full cohort and both returns are fixed.
        votes = [(x["timestamp"], str(x["id"]), sample.VOTES[previous.vote_label(x)])
                 for x in cohort["raw"][d] if previous.vote_label(x)]
        row = dict(discussion_id=d, stratum=strata[d], historical_pattern=sample.proxy_stratum(votes),
                   same_five=int(set(arms["pair"][:5]) == set(arms["alternate"][:5])))
        row.update({a+"_"+m: scores[a][m] for a in ARMS for m in metrics})
        rows.append(row)
    n = len(rows)
    primary = counts(rows)
    m = primary["wins"]+primary["losses"]
    p = float(binomtest(primary["wins"], m, p=.5, alternative="two-sided").pvalue) if m else 1.
    primary.update(discordant=m, exact_p=p, positive_at_alpha=primary["wins"] > primary["losses"] and
                   p <= plan["alpha"])
    diffs = {}
    for metric in ("two5", "b5", "count", "no_endpoint_credit_two5"):
        sign = -1 if metric == "count" else 1
        values = {x["discussion_id"]: sign*(x["alternate_"+metric]-x["pair_"+metric]) for x in rows}
        diffs[metric] = contrast(values, strata, plan)
    require(abs(diffs["two5"]["delta"]-primary["delta"]) < 1e-12, "Wrong direction")
    primary.update(diffs.pop("two5"))
    means = {a: {k: mean(x[a+"_"+k] for x in rows) for k in metrics} for a in ARMS}
    partitions = {}
    for key, names in (("stratum", QUOTAS), ("historical_pattern", sample.EXPECTED_FRAME)):
        partitions[key] = {k: counts([x for x in rows if x[key] == k]) for k in names}
        require(sum(x["n"] for x in partitions[key].values()) == n, "Incomplete strata")
    return dict(contrast=primary, means=means, secondary=diffs,
                same_first_five_sets=sum(x["same_five"] for x in rows), **partitions), rows


def summary(report):
    lines = ["# AfD 独立验证的评分结果", "",
             f"初评 {report['screened']} 场，冻结后可定位 {report['n']} 场。"
             "每场等权。主检验使用 R1 原始人工标注。", ""]
    if not report["n"]:
        return "\n".join(lines+["无可定位讨论，无法估计差值，未执行假设检验。按原计划结束。", ""])
    lines += [f"每轮各评 {report['pool']} 条。两轮评的是相同讨论。", "",
              "| 评审 | 只提前一对 | 持续交替 | Two@5 配对差 [95% 区间] | 仅交替 / 仅一对 | 精确 p |",
              "|---|---:|---:|---:|---:|---:|"]
    for role in ROLES:
        c = report[role]["contrast"]
        lines.append(f"| {role} | {c['both']+c['losses']} | {c['both']+c['wins']} | "
                     f"{c['delta']:+.2%} [{c['low95']:.2%}, {c['high95']:.2%}] | "
                     f"{c['wins']} / {c['losses']} | {c['exact_p']:.6g} |")
    x = report["R1"]["contrast"]
    if x["positive_at_alpha"]:
        verdict = "主检验支持持续交替的正向增量。"
    elif x["exact_p"] <= report["alpha"]:
        verdict = "主检验显示持续交替的表现更差。"
    else:
        verdict = "主检验未确认正向增量，结果不能证明两种顺序等效。"
    lines += ["", verdict+" 15 个百分点是规划情景，不能由显著性直接推定。", "",
              "R2、去端点、各层分析和位置数仅作辅助。两种顺序只比较同一份 V 的候选。"
              "主检验保留同时成功、同时失败和前五条集合相同的讨论。", "",
              "| 抽样层 | 初评 | 可定位 | R1 仅交替 / 仅一对 |", "|---|---:|---:|---:|"]
    for k, s in report["R1"]["stratum"].items():
        lines.append(f"| {k} | {report['screened_by_stratum'][k]} | {s['n']} | {s['wins']} / {s['losses']} |")
    if x["discordant"] < 6 or any(s["n"] < 2 for s in report["R1"]["stratum"].values()):
        lines += ["", "分歧数过少或某层可定位样本不足，分层重抽区间可能退化，不能解释为没有不确定性。"]
    return "\n".join(lines+["", "细分指标、原投票模式和两轮一致性见同目录 metrics.json。", ""])


def score(packet, plan):
    cohort, locks = read_cohort(packet, plan)
    ranks = all_ranks(cohort)
    selected = cohort["sampling"]["selected"]
    report = dict(plan_sha256=sha(encode(plan)), frozen=locks, screened=len(selected),
                  screened_by_stratum=dict(Counter(x["stratum"] for x in selected)),
                  n=len(ranks), pool=len(pool_for(ranks)), alpha=plan["alpha"],
                  metric=plan["metric"], primary_review="R1", comparison=plan["primary"])
    with new_folder(packet/"pooled_eval") as out:
        if ranks:
            folder = packet/"evidence"
            expected = dict(plan_sha256=report["plan_sha256"], frozen=locks, sha256=hashes(folder, REVIEW_FILES))
            require(blind._read(folder, "manifest.json") == encode(expected), "Evidence commitment changed")
            require(blind._read(folder, "rankings.json") == encode(ranks), "V or order changed")
            template = blind._read(folder, "review/review_pool.csv")
            tables, data = previous.judgment_tables(folder, template)
            report.update(evidence_sha256=sha(encode(expected)), returns={k: sha(v) for k, v in data.items()})
            report["grade_agreement"] = sum(tables["R1"][k]["grade"] == tables["R2"][k]["grade"]
                                            for k in tables["R1"])
            for role in ROLES:
                report[role], rows = evaluate(cohort, ranks, tables[role], plan)
                (out/f"judgments_{role}.csv").write_bytes(data[role])
                formal.write_csv(out/f"per_discussion_{role}.csv", list(rows[0]), rows)
        (out/"metrics.json").write_bytes(encode(report))
        (out/"summary.md").write_text(summary(report), encoding="utf-8")
    print(f"评分记录见 {packet}/pooled_eval/summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    step_names = ("check", "prepare", "verify", "adjudicate", "freeze", "rank", "score")
    parser.add_argument("step", choices=step_names)
    args = parser.parse_args()
    os.umask(0o077)
    plan, excluded = inputs()
    if PLAN.exists() or PLAN.is_symlink():
        require(blind._read(PLAN.parent, PLAN.name) == encode(plan), "Existing plan no longer matches")
    if args.step == "check":
        for f in (sample.ARCHIVE, sample.RAW):
            require(digest(ROOT/f) == plan["input_sha256"][f], "Raw input changed")
        print(f"已核对 {len(excluded)} 场历史排除记录与语料。计划初评 {plan['total']} 场。")
        print(f"当前方案 SHA-256 为 {sha(encode(plan))}。本步骤未抽样、未写入锁定文件。")
        return
    require(os.environ.get("PYTHONHASHSEED") == "0", "请使用配套 sbatch 或以 PYTHONHASHSEED=0 启动")
    if args.step == "prepare":
        prepare(PACKET, plan, excluded)
        return
    verify(PACKET, plan, excluded)
    if args.step == "verify":
        print("全部盲标包、承诺记录、批次与配额校验通过。")
    elif args.step in ("adjudicate", "freeze"):
        process_forms(PACKET, plan, args.step)
    elif args.step == "rank":
        rank(PACKET, plan)
    else:
        score(PACKET, plan)


if __name__ == "__main__":
    main()
