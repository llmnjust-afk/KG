"""Verify the approved AfD control study and its numerical supplements.

The default is read-only. --write creates missing exports without replacing files.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import reproduce_afd_controls as reproduce
from reproduce_afd_acl_v2 import check, require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/afd"
STUDY = DATA / "acl_controls_v1"
PREVIOUS = DATA / "fallback_holdout_v1"
SCORED = STUDY / "pooled_eval"
IMPORTED = STUDY / "review_import_audit/import_v4"
OUT = ROOT / "results/afd_acl_revision_v3"
PRIVATE = DATA / "acl_replication_v3/afd_acl_scores_v3.zip"
METRICS = "dee92dcde2db6f1f34011b3f6c41659a9c8dd7bce6581f398e949fb132a6b332"
GRADES = "relevance_0_1_2"
PHASE = dict(before="B", after="A", transition="T", context="C", not_applicable="-")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def checked(path, sha):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == sha, f"File changed: {path}")
    return data


def approved():
    report = json.loads(checked(SCORED / "metrics.json", METRICS))
    lock = json.loads(checked(STUDY / "rankings.json", report["rankings_sha256"]))
    require(report["post_hoc"] and report["bootstrap"] == lock["bootstrap"], "Unexpected study")
    checked(PREVIOUS / "pooled_eval/metrics.json", report["source_metrics_sha256"])
    before = PREVIOUS / "pooled_eval/judgments_snapshot.csv"
    checked(before, report["original_sha256"])
    for path in (SCORED / "supplement_snapshot.csv", IMPORTED / "approved_judgments.csv",
                 STUDY / "review/review_pool_judged.csv"):
        checked(path, report["supplement_sha256"])
    checked(SCORED / "judgments_snapshot.csv", report["judgments_sha256"])
    checked(SCORED / "per_discussion.csv", "e99dfce44075620c23c481007176e3454dad67b87c821a6c0af232c9edcc83d7")
    approval = json.loads((IMPORTED / "approval.json").read_bytes())
    source = STUDY / approval["source"]
    checked(source, "26490c4c657b36bbcbe7b9fac2081566a3649bd270d92e43d5fd37c997d6fe09")
    proposals = STUDY / approval["proposals"]
    checked(proposals, "9d5ecd2ab5f6467032876eaf7f9677f5c6147ad6cce57b5f97f92fa49dd985c2")
    entries = csv_rows(source)
    changes = csv_rows(proposals)
    require({int(r["csv_row"]) for r in changes} == {10, 29, 126, 127, 142, 170}, "Unexpected rows")
    for r in changes:
        record = entries[int(r["csv_row"]) - 2]
        require((record["event_id"], record["discussion_id"]) == (r["event_id"], r["discussion_id"]),
                "Incorrect change key")
        for key, column in ((GRADES, "grade"), ("phase", "phase"), ("review_note", "note")):
            require(record[key] == r["original_" + column], "Different original judgment")
            record[key] = r["suggested_" + column]
    require(entries == csv_rows(SCORED / "supplement_snapshot.csv"), "Unapproved changes")
    combined = csv_rows(before) + entries
    require(combined == csv_rows(SCORED / "judgments_snapshot.csv"), "Merged snapshot differs")
    entries = {(r["discussion_id"], r["event_id"]): r for r in combined}
    require(len(combined) == len(entries) == 846 and all(
        r["human_confirmation_status"] == "confirmed" for r in combined), "Invalid pool")
    return report, lock, entries


def extract(lock, judgments, cases):
    ranks = lock["rankings"]
    by_id = sorted(ranks)
    require(len(cases) == len(by_id) == 57, "Unexpected discussion count")
    meta = json.loads((PREVIOUS / "coordinator/manifest.json").read_bytes())
    sampling = {item["discussion_id"]: item for item in meta["selected"]}
    strata = sorted(set(lock["strata"].values()))
    per = {(r["discussion_id"], r["method"]): r for r in csv_rows(SCORED / "per_discussion.csv")}
    require(len(per) == 285, "Expected 285 lists")
    extra = []
    with (ROOT / "raw/wiki-articles-for-deletion-corpus/utterances.jsonl").open("rb") as f:
        for d, case in zip(by_id, cases):
            pos = sampling[d]
            f.seek(pos["byte_start"])
            records = map(json.loads, f.read(pos["byte_end"] - pos["byte_start"]).splitlines())
            source = {str(x["id"]): x for x in records}
            require(case["stratum"] == strata.index(pos["stratum"]) and
                    pos["stratum"] == lock["strata"][d], "Wrong stratum")
            keys, lists = {}, {}
            for m in reproduce.ARMS:
                lists[m] = [keys.setdefault(e, len(keys)) for e in ranks[d][m]]
                if m in case["rankings"]:
                    require(lists[m] == case["rankings"][m], "Original list changed")
            items = []
            for e in keys:
                r, s = judgments[d, e], source[e]
                require(r["text"] == s["text"].strip(), "Source text changed")
                vote = s["meta"]["type"] == "vote" and s["meta"].get("label") in ("keep", "delete")
                items.append([int(r[GRADES]), PHASE[r["phase"]], int(vote)])
            n = len(case["items"])
            require(items[:n] == case["items"], "Original ratings changed")
            extra.append(dict(items=items[n:], returns_time=int(per[d, "C"]["ranking_mode"] == "tergra"),
                              rankings={m: lists[m] for m in ("M", "V")}))
    return extra, per


def compare(report, summary, rows, per, lock):
    for d, row in zip(sorted(lock["rankings"]), rows):
        for m, values in row.items():
            check(values, {k: float(per[d, m][k]) for k in values})
    for m, metrics in summary["scores"].items():
        check(metrics, {k: v["mean"] for k, v in report["scores"][m].items()})
    for pair, table in report["comparisons"].items():
        for metric, stats in table.items():
            comp = summary["comparisons"][pair][metric]
            check([comp["delta"], comp["low95"], comp["high95"]],
                  [stats["mean_difference"], stats["ci_95_lower"], stats["ci_95_upper"]])
    check(summary["counts"], dict(total=846, added=178, discussions=42, unjudged=456,
          added_grades=[3, 44, 131], direct=522, direct_votes=507, added_votes=152,
          added_direct_votes=127, M=dict(added=75, discussions=25, new_direct=47,
          direct=348, direct_nonvote=12), V=dict(added=141, discussions=41, new_direct=119,
          direct=455, direct_nonvote=3)))


def csv_bytes(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(v, 10) if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue().encode("utf-8-sig")


def tables(result):
    scores = [dict(method=m, n=57, **values,
                   both_at_10=round(57 * values["before_after_coverage_at_10"]))
              for m, values in result["scores"].items()]
    pairs = [dict(contrast=p, metric=m, **{k: v[k] for k in ("delta", "low95", "high95", "wins", "ties", "losses")},
                  exact_coverage_p=v.get("sign_p", ""))
             for p, metrics in result["comparisons"].items() for m, v in metrics.items()]
    subsets = [dict(group=k, n=x["n"], method=m, **x[m])
               for k, x in result["subsets"].items() for m in ("C", "M", "V")]
    return {"expanded_scores.csv": csv_bytes(scores), "expanded_pairs.csv": csv_bytes(pairs),
            "by_return.csv": csv_bytes(subsets), "expanded_checks.json": encode(result)}


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def export(path, data, write):
    if write and not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    require(path.read_bytes() == data, f"Export differs: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    report, lock, judgments = approved()
    old = DATA / "acl_replication_v2/afd_acl_scores_v2.zip"
    checked(old, "42771b076a449318a899208b4c906c2cdd269049b58379bd50b0c4de4ea36287")
    with ZipFile(old) as z:
        data = {n: z.read(n) for n in ("cases.json", "expected.json")}
        require(z.read("reproduce.py") == Path(reproduce.original.__file__).read_bytes(), "Base code changed")
        data["reproduce_afd_acl_v2.py"] = z.read("reproduce.py")
        guide = z.read("README.md").decode()
    cases = json.loads(data["cases.json"])
    check(reproduce.original.compute(cases), json.loads(data["expected.json"]))
    extras, per = extract(lock, judgments, cases)
    result, rows = reproduce.aggregate(cases, extras)
    compare(report, result, rows, per, lock)
    for name, content in tables(result).items():
        export(OUT / name, content, write)
    data["README.md"] = (GUIDE + "\n" + guide[guide.index("## Data dictionary"):guide.index("## Scope")]).encode()
    data["reproduce_afd_controls.py"] = Path(reproduce.__file__).read_bytes()
    data["extras.json"] = encode(extras)
    data["expanded_expected.json"] = encode(result)
    if write and not PRIVATE.exists():
        PRIVATE.parent.mkdir(mode=0o700, exist_ok=True)
        with ZipFile(PRIVATE, "x") as z:
            for name, content in data.items():
                z.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    with ZipFile(PRIVATE) as z:
        require(z.namelist() == list(data) and all(z.read(k) == v for k, v in data.items()),
                "Archive differs from the verified sources")
    print("Verified six approved corrections, 846 judgments, 285 lists, 1,710 per-list metrics, "
          "30 means and 12 paired intervals. Both pools and the offline archive match.")


GUIDE = """# Numerical verification for the AfD paper

Author copy. Check permissions and potential linkage before sharing.
From this directory run python reproduce_afd_controls.py using Python 3
and NumPy. The program checks the original pool, then the expanded pool.
Run python reproduce_afd_acl_v2.py to print the original results separately.

The original array in cases.json covers 668 judgments. extras.json follows
the same order. In each discussion append its extra items to the original
items before indexing M and V. A, C and D keep their original indices. M
uses the temporal midpoint of the whole discussion when C returns a time
(returns_time equals one) and uses C's fallback otherwise. V gives binary
votes priority across the whole discussion with BM25 within each group.

The five lists share the expanded ideal ranking within each discussion.
Use 10,000 paired replicates with seed 13 and the original sampling strata.
Differences use left minus right. Coverage sign tests omit ties. The two
hypothetical sensitivity scenarios lower supplemental direct grades to
one, or lower every positive supplemental grade by one. The approved
judgments remain untouched. Only nDCG is recomputed for these scenarios.

Verification is conditional on supplied rankings and relevance judgments.
It cannot reproduce collection, annotation, model inference or runtime.
The two expected files allow comparison with the local reference calculation.
"""

if __name__ == "__main__":
    main()
