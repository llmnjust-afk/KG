"""Compare evidence rankings given a confirmed AfD reversal interval."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from io import StringIO
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from eval_afd_annotation_pilot import (
    PILOT, READING, WORKBOOK, read_confirmed_labels, read_confirmed_rows, read_event_times,
    read_utterances, scoped_event_times,
)
from kgor.config import Config, apply_overrides
from kgor.data.afd import VOTE_TO_STANCE
from kgor.graph.builder import build_graph
from kgor.methods import ABLATIONS
from kgor.methods.retrieval import BM25Retriever, LSADenseRetriever
from kgor.methods.tergra import TERGRA
from kgor.schema import Corpus, Entity, Event, Observation, Query, format_time, parse_time
from score_afd_evidence_pool import GRADE, NOTE, checked_grades, indexed, read_csv


EVIDENCE_WORKBOOK = "adjudicated_evidence_labels.xlsx"
PHASE_ROLES = {"before", "after", "transition"}
K_VALUES = (1, 5, 10)
PILOT_ABLATIONS = ("tergra_no_graph", "tergra_no_temporal")


class AnchoredTERGRA(TERGRA):
    """Use a supplied reference time with the normal TERGRA ranking components."""

    def __init__(self, cfg, graph, reference: datetime):
        super().__init__(cfg, graph)
        self.reference = reference

    def detect(self, observations, query):
        return None

    def _reference_time(self, cp, query):
        return self.reference


def read_titles(path: Path, discussions: set[str]) -> dict[str, str]:
    # Match only the article_title field for the selected IDs. Outcome metadata
    # in the archive is never passed into the rankers.
    ids = b"|".join(re.escape(d.encode("ascii")) for d in sorted(discussions))
    pattern = re.compile(
        rb'"(' + ids + rb')"\s*:\s*\{\s*"meta"\s*:\s*\{\s*"article_title"\s*:\s*'
        rb'("(?:[^"\\]|\\.)*")'
    )
    with ZipFile(path) as archive:
        content = archive.read("wiki-articles-for-deletion-corpus/conversations.json")
    titles = {match[1].decode("ascii"): json.loads(match[2]) for match in pattern.finditer(content)}
    if titles.keys() != discussions or any(not title.strip() for title in titles.values()):
        raise ValueError(f"{path}: could not read all pilot article titles")
    return titles


def discussion_corpus(
    discussion: str, title: str, times: dict[str, datetime], raw: list[dict], endpoints: set[str]
) -> tuple[Corpus, Query]:
    entities = {"community": Entity("community", "AfD discussion participants", "group"),
                discussion: Entity(discussion, title, "object")}
    events, observations = [], []
    for row in sorted(raw, key=lambda r: (times[r["id"]], r["id"])):
        eid = row["id"]
        time = times[eid]
        text = row["text"].strip()
        if not text:
            raise ValueError(f"{eid}: expected a visible utterance with text")
        actor = f"user:{row.get('speaker') or 'anon'}"
        entities.setdefault(actor, Entity(actor, actor, "actor"))
        meta = row.get("meta") or {}
        if eid not in endpoints:
            events.append(Event(
                event_id=eid, event_time=time, published_at=time, available_at=time,
                event_type=str(meta.get("type") or "comment").replace(" ", "_"),
                text=text, actor_ids=[actor], object_ids=[discussion],
            ))
        if meta.get("type") == "vote" and meta.get("label") in VOTE_TO_STANCE:
            observations.append(Observation(
                obs_id=f"{eid}#vote", author_id=actor, subject_id="community", object_id=discussion,
                stance=VOTE_TO_STANCE[meta["label"]], published_at=time, available_at=time,
                event_refs=[eid] if eid not in endpoints else [],
            ))
    # The ranking corpus carries neither relevance judgments nor gold labels.
    corpus = Corpus(list(entities.values()), events, observations, [], {})
    corpus.validate()
    end = max(times.values())
    query = Query(discussion, "community", discussion, min(times.values()), end, end,
                  f"Which arguments explain the shift in the deletion discussion about {title}?")
    query.validate()
    return corpus, query


def rank_discussion(corpus: Corpus, query: Query, midpoint: datetime, cfg: Config,
                    predicted: datetime | None = None, ablate_graph_time: bool = False) -> dict:
    graph = build_graph(corpus, chain_gap_days=float(cfg.require("graph.chain_gap_days")))
    methods = {}
    if ablate_graph_time:
        methods["tergra"] = AnchoredTERGRA(cfg, graph, midpoint)
        for name in PILOT_ABLATIONS:
            flags = [f"method.ablate.{component}=true" for component in ABLATIONS[name]]
            ablated = Config(apply_overrides(cfg.to_dict(), flags))
            methods[name] = AnchoredTERGRA(ablated, graph, midpoint)
    else:
        if predicted is None:
            methods["bm25"] = BM25Retriever(cfg, graph)
            methods["lsa_dense"] = LSADenseRetriever(cfg, graph)
            anchors = {"": midpoint}
        else:
            anchors = {"_confirmed": midpoint, "_cusum": predicted}
        for suffix, reference in anchors.items():
            temporal = AnchoredTERGRA(cfg, graph, reference)
            temporal.force_components = {"temporal"}
            methods[f"temporal_only{suffix}"] = temporal
            methods[f"tergra{suffix}"] = AnchoredTERGRA(cfg, graph, reference)
    expected = {event.event_id for event in corpus.events}
    rankings = {}
    for name, model in methods.items():
        if {event.event_id for event in model.candidates(query)} != expected:
            raise ValueError(f"{query.query_id}: candidate mismatch for {name}")
        if model.requires_fit:
            # LSA indexes only this discussion's visible candidate texts.
            model.fit(corpus, [])
        result = model.predict(corpus, query)
        ids = result.evidence_ids(max(K_VALUES))
        if len(ids) != min(max(K_VALUES), len(expected)) or len(set(ids)) != len(ids) or not set(ids) <= expected:
            raise ValueError(f"{query.query_id}: invalid ranking for {name}")
        rankings[name] = result.attribution
    return rankings


def known_relevance_score(ids: list[str], evidence: dict[str, dict]) -> dict:
    direct = {eid for eid, item in evidence.items() if item["strength"] == "2" and item["role"] in PHASE_ROLES}
    if not direct:
        raise ValueError("No confirmed direct evidence remains after removing interval endpoints")
    return {
        f"known_reference_recall_at_{k}": len(set(ids[:k]) & direct) / len(direct)
        for k in K_VALUES
    } | {
        f"unjudged_fraction_at_{k}": sum(eid not in evidence for eid in ids[:k]) / len(ids[:k])
        for k in K_VALUES
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_cusum_results(run_dir: Path, workbook_hash: str, reading_hash: str) -> tuple[dict, dict]:
    metadata = json.loads((run_dir / "metrics.json").read_bytes())
    if metadata["workbook_sha256"] != workbook_hash or metadata["reading_sha256"] != reading_hash:
        raise ValueError("The detector run used a different workbook or reading packet")
    data = (run_dir / "per_discussion.csv").read_bytes()
    rows = {}
    for row in csv.DictReader(StringIO(data.decode("utf-8-sig"), newline="")):
        if row["method"] != "cusum":
            continue
        did = row["discussion_id"]
        if did in rows:
            raise ValueError(f"{did}: duplicate CUSUM result")
        rows[did] = row
    return rows, {
        "directory": str(run_dir), "per_discussion_sha256": hashlib.sha256(data).hexdigest(),
        "cusum_alpha": metadata["cusum_alpha"],
        "reported_returned_times": metadata["scores"]["cusum"]["returned_times"],
    }


def carry_judgments(paths: list[Path], current: list[dict]) -> tuple[list[dict], dict]:
    prior, sources = {}, {}
    for path in paths:
        judged = path.read_bytes()
        checked_grades(path.with_name("review_pool.csv").read_bytes(), judged)
        sources[str(path)] = hashlib.sha256(judged).hexdigest()
        _, prior_rows = read_csv(judged)
        for key, row in indexed(prior_rows).items():
            old = prior.get(key)
            if old is not None and any(old[field].strip() != row[field].strip() for field in row if field != NOTE):
                raise ValueError(f"Prior pools disagree for {key[0]}/{key[1]}")
            prior.setdefault(key, row)
    merged = []
    for row in current:
        key = row["discussion_id"], row["event_id"]
        previous = prior.get(key)
        if previous is not None:
            if any(row[field] != previous[field] for field in row if field not in {GRADE, NOTE}):
                raise ValueError(f"Prior grade for {key[0]}/{key[1]} refers to different text or context")
            row = row | {GRADE: previous[GRADE].strip(), NOTE: previous[NOTE]}
        merged.append(row)
    reused = sum(bool(row[GRADE]) for row in merged)
    return merged, {"prior_judged_sha256": sources, "reused": reused, "needs_judgment": len(merged) - reused}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--raw", type=Path, default=Path("raw/wiki-articles-for-deletion-corpus/utterances.jsonl"))
    parser.add_argument("--archive", type=Path, default=Path("raw/afd.zip"))
    parser.add_argument("--config", type=Path, default=Path("results/afd2/config.yaml"))
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--detector-run", type=Path, help="Compare confirmed and CUSUM anchors on matched discussions")
    experiment.add_argument("--ablate-graph-time", action="store_true", help="Compare full, no-graph and no-temporal scores at confirmed anchors")
    parser.add_argument("--prior-judged", type=Path, action="append", help="Reuse a previous completed pool (repeatable)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")

    cfg = Config.load(args.config, overrides=["data.lookback_days=0", f"method.top_k={max(K_VALUES)}"])
    if args.ablate_graph_time and any(
        cfg.get(f"method.ablate.{part}", False) or not cfg.require(f"method.weights.{part}")
        for part in ("graph", "temporal")
    ):
        parser.error("Graph and temporal weights must both be active in the full configuration")
    discussion_book, evidence_book = args.pilot / WORKBOOK, args.pilot / EVIDENCE_WORKBOOK
    discussion_data, evidence_data = discussion_book.read_bytes(), evidence_book.read_bytes()
    reading = (args.pilot / READING).read_bytes()
    reading_hash = hashlib.sha256(reading).hexdigest()
    labels = read_confirmed_labels(discussion_book, discussion_data)
    packet = read_event_times(reading)
    if labels.keys() != packet.keys() or {r["source_sha256"] for r in labels.values()} != {reading_hash}:
        raise ValueError("Confirmed discussion workbook does not match the reading packet")
    located = {d: label for d, label in labels.items() if label["interval_status"] == "located"}
    if not located:
        raise ValueError("No confirmed, localized discussions")
    scoped = {d: scoped_event_times(packet[d], label["source_scope"]) for d, label in located.items()}
    all_located = len(located)
    detector_info, predicted_times, cases = {}, {}, []
    if args.detector_run is not None:
        predictions, detector_info = load_cusum_results(
            args.detector_run, hashlib.sha256(discussion_data).hexdigest(), reading_hash,
        )
        for d, label in located.items():
            row = predictions[d]
            times = scoped[d]
            start, end = (times[label[f"interval_{edge}_event_id"]] for edge in ("start", "end"))
            if (parse_time(row["gold_start"]), parse_time(row["gold_end"]), row["gold_direction"]) != (start, end, label["direction"]):
                raise ValueError(f"{d}: detector reference does not match the confirmed interval")
            if row["pred_time"]:
                time = parse_time(row["pred_time"])
                if time not in times.values() or row["pred_direction"] not in {"keep_to_delete", "delete_to_keep"}:
                    raise ValueError(f"{d}: invalid CUSUM reference time or direction")
                if not 0 <= float(row["cusum_p"]) <= detector_info["cusum_alpha"]:
                    raise ValueError(f"{d}: CUSUM time was not accepted at the reported threshold")
                predicted_times[d] = time
            elif row["pred_direction"] != "no_clear_flip":
                raise ValueError(f"{d}: CUSUM direction is present without a reference time")
            cases.append({"discussion_id": d, "confirmed_direction": label["direction"],
                          "confirmed_start": format_time(start), "confirmed_end": format_time(end),
                          "confirmed_midpoint": format_time(start + (end - start) / 2),
                          "cusum_direction": row["pred_direction"], "cusum_time": row["pred_time"],
                          "included_in_paired_ranking": bool(row["pred_time"])})
        if len(predicted_times) != detector_info["reported_returned_times"]:
            raise ValueError("The CUSUM coverage from the predictions differs from the detector summary")
        located = {d: label for d, label in located.items() if d in predicted_times}
        if not located:
            raise ValueError("CUSUM returned no times on the localized reference cohort")
        scoped = {d: scoped[d] for d in located}
        print(f"Ranking on the {len(located)}/{all_located} localized discussions with a CUSUM time", flush=True)
    else:
        print(f"Ranking evidence for {len(located)} discussions using confirmed interval midpoints", flush=True)
    titles = read_titles(args.archive, set(located))
    raw = read_utterances(args.raw, scoped)

    inputs, rankings = {}, {}
    for d, label in located.items():
        start_id, end_id = label["interval_start_event_id"], label["interval_end_event_id"]
        start, end = scoped[d][start_id], scoped[d][end_id]
        if start >= end:
            raise ValueError(f"{d}: confirmation interval is not chronologically ordered")
        corpus, query = discussion_corpus(d, titles[d], scoped[d], raw[d], {start_id, end_id})
        midpoint = start + (end - start) / 2
        predicted = predicted_times.get(d)
        if predicted is not None and predicted not in {obs.published_at for obs in corpus.observations}:
            raise ValueError(f"{d}: CUSUM time is not a visible normalized vote time")
        rankings[d] = rank_discussion(corpus, query, midpoint, cfg, predicted, args.ablate_graph_time)
        inputs[d] = (start, end, {event.event_id: event for event in corpus.events})

    references = defaultdict(dict)
    for row in read_confirmed_rows(evidence_book, evidence_data, {"discussion_id", "event_id", "role", "strength", "source_sha256"}):
        d, eid = row["discussion_id"], row["event_id"]
        if (row["source_sha256"] != reading_hash or d not in packet or eid not in packet[d]
                or eid in references[d] or row["role"] not in PHASE_ROLES | {"context"}
                or row["strength"] not in {"1", "2"}):
            raise ValueError(f"Invalid or duplicate reference evidence {d}/{eid}")
        references[d][eid] = row

    rank_rows, review_rows = [], []
    scores = defaultdict(list)
    counts = Counter()
    for d, methods in rankings.items():
        start, end, events = inputs[d]
        evidence = {eid: ref for eid, ref in references[d].items() if eid in events}
        status = {eid: "direct_reference" if row["strength"] == "2" and row["role"] in PHASE_ROLES else "other_confirmed"
                  for eid, row in evidence.items()}
        counts.update(status.get(eid, "unjudged") for eid in events)
        pool = set()
        for method, ranked in methods.items():
            ids = [s.event_id for s in ranked]
            scores[method].append(known_relevance_score(ids, evidence))
            pool.update(ids)
            for rank, entry in enumerate(ranked, 1):
                rank_rows.append({"discussion_id": d, "method": method, "rank": rank,
                                  "event_id": entry.event_id, "score": entry.score,
                                  "reference_status": status.get(entry.event_id, "unjudged")})
        # Export the pooled text in chronological order, without method or rank.
        for eid in sorted(pool, key=lambda e: (events[e].event_time, e)):
            event = events[eid]
            review_rows.append({"discussion_id": d, "article_title": titles[d], "event_id": eid,
                                "published_at": format_time(event.event_time),
                                "interval_start": format_time(start), "interval_end": format_time(end),
                                "text": event.text, "relevance_0_1_2": "", "review_note": ""})

    means = {method: {metric: mean(row[metric] for row in records) for metric in records[0]}
             for method, records in scores.items()}
    report = {
        "setup": "Retrospective ranking conditional on the confirmed interval midpoint",
        "discussions": len(located), "candidate_counts": dict(counts), "pooled_top_10_events": len(review_rows),
        "excluded_interval_endpoint_events": 2 * len(located),
        "discussion_workbook_sha256": hashlib.sha256(discussion_data).hexdigest(),
        "evidence_workbook_sha256": hashlib.sha256(evidence_data).hexdigest(), "reading_sha256": reading_hash,
        "config": str(args.config), "raw": str(args.raw), "article_title_archive": str(args.archive),
        "reference_evidence": "Confirmed strength-2 before/after/transition events within each candidate set",
        "graph_edges": "Historical AfD event and actor mapping without raw reply-to edges",
        "scoring_scope": "Known references only. Events absent from the confirmed table remain unjudged.",
        "scores": means,
    }
    if detector_info:
        report["setup"] = "Paired ranking with confirmed interval midpoints versus CUSUM predicted times"
        report["detector_run"] = detector_info
        report["cusum_coverage"] = {"returned": len(located), "localized_reference_cases": all_located}
    if args.ablate_graph_time:
        report["setup"] = "Graph and temporal-score ablations at confirmed interval midpoints"
        report["disabled_components"] = {"tergra": [], **{name: ABLATIONS[name] for name in PILOT_ABLATIONS}}
    judged_rows, carry = None, None
    if args.prior_judged is not None:
        judged_rows, carry = carry_judgments(args.prior_judged, review_rows)
        report["reused_judgments"] = carry
    args.out.mkdir(parents=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_csv(args.out / "rankings.csv", rank_rows)
    write_csv(args.out / "review_pool.csv", review_rows)
    if cases:
        write_csv(args.out / "detector_coverage.csv", cases)
    if judged_rows is not None:
        write_csv(args.out / "review_pool_judged.csv", judged_rows)
    heading = "# AfD given-interval evidence ranking pilot"
    if detector_info:
        heading = "# AfD paired evidence ranking pilot"
    elif args.ablate_graph_time:
        heading = "# AfD graph and temporal-score ablation pilot"
    summary = [heading, "",
               f"{len(located)} discussions; {sum(counts.values())} candidates after omitting both interval endpoints.",
               f"{counts['direct_reference']} confirmed direct references; {counts['unjudged']} unjudged candidates.", "",
               "| Method | Known-reference Recall@5 | Known-reference Recall@10 | Unjudged fraction@10 |",
               "|---|---:|---:|---:|"]
    for method, m in means.items():
        summary.append(f"| {method} | {m['known_reference_recall_at_5']:.4f} | "
                       f"{m['known_reference_recall_at_10']:.4f} | {m['unjudged_fraction_at_10']:.4f} |")
    summary += ["", f"The blinded top-10 union contains {len(review_rows)} events in `review_pool.csv`."]
    if detector_info:
        summary += [f"CUSUM coverage: {len(located)}/{all_located} localized reference cases."]
    if carry is not None:
        summary += [f"`review_pool_judged.csv` reuses {carry['reused']} grades; {carry['needs_judgment']} grades are still blank."]
    text = "\n".join(summary) + "\n"
    (args.out / "summary.md").write_text(text)
    print(text, end="")
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
