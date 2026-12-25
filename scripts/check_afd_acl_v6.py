"""Read-only comparison of the sixth manuscript with the original local scoring files."""
import csv
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import reproduce_afd_acl_v6 as replay
from reproduce_afd_acl_v2 import check, require

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper/afd_acl_v6"
RESULTS = ROOT / "results/afd_acl_revision_v6"
DATA = ROOT / "data/afd"
STUDY = DATA / "acl_holdout_v1"
METRICS = {letter + str(k): name + "_at_" + str(k)
           for letter, name in (("n", "ndcg"), ("p", "direct_precision"),
                                ("b", "before_after_coverage"), ("s", "two_per_phase"))
           for k in (5, 10)}
LABEL = {"C_votes": r"\cpv", "D_votes": r"\dpv"}


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare_files(rows, result):
    official = read(STUDY / "pooled_eval/metrics.json")
    sensitivity = read(STUDY / "ai_sensitivity_v1/metrics.json")
    ref = read(STUDY / "evidence/return_audit_v1/agreement.json")
    check(result["agreement"], {key: ref[key] for key in result["agreement"]})
    ids = sorted(read(STUDY / "evidence/rankings.json"))
    for version, name in enumerate(replay.VERSIONS, 3):
        role, calculated = name[:2], result[name]
        if name == role:
            source, folder = official[role], "pooled_eval"
            require(source == sensitivity[role]["human"], "Initial judgments changed")
        else:
            source, folder = sensitivity[role]["revised"], "ai_sensitivity_v1"
        raw = records(STUDY / folder / f"per_discussion_{role}.csv")
        scores = {did: replay.evaluate(row, version) for did, row in zip(ids, rows, strict=True)}
        expected = {(did, arm) for did in ids for arm in replay.ARMS}
        for r in raw:
            did, arm = r["discussion_id"], r["method"]
            expected.remove((did, arm))
            for metric, col in METRICS.items():
                check(scores[did][arm][metric], float(r[col]), name+" "+arm+" "+col)
                if arm == "V" and r.get("uniform_"+col):
                    check(scores[did]["U"][metric], float(r["uniform_"+col]))
        require(not expected, "Missing discussion scores")
        for arm, values in source["scores"].items():
            for key, col in METRICS.items():
                check(calculated["means"][arm][key], values[col]["mean"])
        for pair, values in source["comparisons"].items():
            for key in ("b5", "b10", "n10"):
                target = values[METRICS[key]]
                check(calculated["contrasts"][pair][key],
                      [target[x] for x in ("mean_difference", "ci_95_lower", "ci_95_upper")], name+" "+pair+" "+key)
                if "exact_p" in target:
                    check(calculated["primary"], [target[x] for x in ("wins", "losses", "ties", "exact_p")])
    print("Verified 1,540 lists at both cutoffs, exact expectations, estimates, intervals and paired tests.")


def verify_inputs(rows):
    """Compare the discussion-local codes with frozen records and the original event stream."""
    by_id = {x["discussion_id"]: x for x in read(STUDY / "coordinator/manifest.json")["selected"]}
    strata = sorted({r["stratum"] for r in by_id.values()})
    labels = read(STUDY / "frozen_labels_v1/located.json")
    ranks = read(STUDY / "evidence/rankings.json")
    reference = {r["discussion_id"]: r for r in records(STUDY / "frozen_labels_v1/discussion_labels.csv")}
    forms = [{r["discussion_id"]: r for r in records(STUDY / f"{name}_discussion_labels.csv")} for name in "AB"]
    require(set(labels) == set(ranks) and len(reference) == 200, "Different frozen study")
    require(sum(a["direction"] == forms[1][d]["direction"] for d, a in forms[0].items()) == 155,
            "Direction agreement changed")
    require([sum(a["interval_status"] == "located" for a in f.values()) for f in forms] == [49, 26],
            "Discussion forms changed")
    require(Counter(tuple(r["forms"]) for r in rows) ==
            {(1, 1, 1): 3, (1, 1, 0): 17, (1, 0, 0): 27, (0, 1, 0): 3, (0, 0, 0): 5},
            "Adjudication subset mismatch")
    require(sum(r["candidates"] for r in rows) == 1333 and sum(x[0] for r in rows for x in r["items"]) == 726,
            "Study 2 candidate support mismatch")
    codes = {"before": "B", "after": "A", "transition": "T", "context": "C", "not_applicable": "-"}
    assessments = []
    for version in replay.VERSIONS:
        path = (f"ai_sensitivity_v1/derived_{version[:2]}.csv" if version.endswith("ai")
                else f"pooled_eval/judgments_{version}.csv")
        source = records(STUDY / path)
        pairs = {(x["discussion_id"], x["event_id"]):
                 [int(x["grade"] if "grade" in x else x["relevance_0_1_2"]), codes[x["phase"]]] for x in source}
        require(len(pairs) == len(source) == 976, "Missing or duplicate items")
        assessments.append(pairs)
    with (ROOT / "raw/wiki-articles-for-deletion-corpus/utterances.jsonl").open("rb") as raw:
        for d, row in zip(sorted(ranks), rows, strict=True):
            m = by_id[d]
            require(strata.index(m["stratum"]) == row["stratum"] and row["candidates"] == m["n_events"],
                    "Discussion metadata mismatch")
            form_flags = [int(f[d]["interval_status"] == "located") for f in forms]
            require(form_flags + [int(reference[d]["core_match"] == "agreement")] == row["forms"],
                    "Wrong discussion subset")
            ids = sorted(j for did, j in assessments[0] if d == did)
            require({k: [ids[i] for i in v] for k, v in row["ranks"].items()} == ranks[d], "Rank mismatch")
            endpoints = [labels[d][f"interval_{side}_event_id"] for side in ("start", "end")]
            require([ids[i] for i in row["endpoints"]] == endpoints, "Endpoint mismatch")
            raw.seek(m["byte_start"])
            events = {str(x["id"]): x for x in map(json.loads, raw.read(m["byte_end"]-m["byte_start"]).splitlines())}
            lo, hi = (events[j]["timestamp"] for j in endpoints)
            speakers = {}
            require(sum(x[0] for x in row["items"]) == m["n_votes"], "Unjudged binary vote")
            for j, x in zip(ids, row["items"], strict=True):
                event = events[j]
                meta = event["meta"]
                vote = int(meta["type"] == "vote" and meta.get("label") in ("keep", "delete"))
                person = event.get("speaker") or ""
                speaker = 0 if person.strip().casefold() in {"", "anon", "[deleted]"} else speakers.setdefault(person, len(speakers)+1)
                slot = -1 if event["timestamp"] <= lo else 1 if event["timestamp"] >= hi else 0
                require(x == [vote, speaker, slot] + [a[d, j] for a in assessments], "Study 2 item mismatch")
    require(any(all(x["items"][j][0] for j in x["ranks"]["V"]) and
                all("".join(replay.phase(x["items"][j], v) for j in x["ranks"]["V"]) == "AAAAATBBBB"
                    for v in (3, 4)) for x in rows), "Figure 2 example absent")


def decimal(x):
    return f"{x:.4f}".removeprefix("0")


def check_row(body, *cells):
    needle = " & ".join(map(str, cells))
    require(needle in {line[:-2].rstrip() for line in body.splitlines() if line.endswith(r"\\")}, "Incorrect manuscript row " + needle)


def verify_tables(root, result):
    source = (PAPER / "results.tex").read_text()
    original = read(root / "expected.json")["scores"]
    expanded = read(root / "v5_expected.json")
    for arm in "ACD":
        values = original[arm]
        check_row(source, arm, 20 if arm == "A" else 35, decimal(values["ndcg_at_10"]),
                  f"{100*values['direct_precision_at_10']:.2f}\\%", round(57*values["before_after_coverage_at_10"]))
    for arm in replay.ARMS[1:]:
        scores = [expanded[v]["scores"]["all"][arm] for v in ("historical", "returned")]
        check_row(source, LABEL.get(arm, arm), *(decimal(x["ndcg10"]) for x in scores), *(x["both5"] for x in scores))
    main = (PAPER / "validation.tex").read_text()
    appendix = (PAPER / "validation_details.tex").read_text()
    for arm in (*replay.ARMS, "U"):
        label = LABEL.get(arm, arm)
        cells, extra = [], []
        for role in ("R1", "R2"):
            x = result[role]["means"][arm]
            if arm == "U":
                cells.extend([f"{55*x['b5']:.2f}", f"{55*x['b10']:.2f}", "---"])
            else:
                cells.extend(round(55*x[m]) for m in ("b5", "b10", "s5"))
            cells.append(decimal(x["n10"]))
        if arm != "U":
            for metric in ("p5", "p10", "s10"):
                for role in ("R1", "R2"):
                    value = result[role]["means"][arm][metric]
                    extra.append(round(55*value) if metric == "s10" else decimal(value))
            check_row(appendix, label, *extra)
        name = next(v.split(" & ")[1] for v in main.splitlines() if v.startswith(label+" & "))
        check_row(main, label, name, *cells)
    for key in replay.VERSIONS:
        r = result[key]
        means, gap = r["means"], r["contrasts"]["V-D_votes"]
        group = {"R1": "Human (primary)", "R2": "Human"}.get(key, "With AI edits")
        val, lo, hi = gap["b5"]
        check_row(appendix, key[:2], group, *(round(55*means[a]["b5"]) for a in ("V", "D_votes")),
                  "/".join(map(str, r["primary"][:3])), "$%+.2f$" % (100*val), "$[%.2f,%.2f]$" % (100*lo, 100*hi),
                  "$%+.2f$" % (100*gap["b10"][0]), "$+" + decimal(gap["n10"][0]) + "$")
    plots = (PAPER / "plotdata.tex").read_text()
    require(plots.startswith((PAPER.parent / "afd_acl_v5/plotdata.tex").read_text()), "Study 1 plot changed")
    for letter, role in (("A", "R1"), ("B", "R2")):
        for symbol, arm in (("V", "V"), ("D", "D_votes"), ("U", "U")):
            coords = re.search(r"\\def\\curve"+symbol+letter+r"\{(.+)\}", plots).group(1)
            points = " ".join(f"({k},{100*result[role]['means'][arm]['b'+str(k)]:.5f})" for k in range(1, 11))
            require(points == coords, "Coverage curve mismatch")
    print("Verified tables 2, 3, 4, 13, 14, both coverage panels, the example and prior plot data.")


def main():
    archive = DATA / "acl_replication_v6/afd_acl_scores_v6.zip"
    with TemporaryDirectory() as temp, ZipFile(archive) as packed:
        root = Path(temp)
        for name in packed.namelist():
            require(Path(name).name == name and name.endswith((".py", ".md", ".json")), "Unknown file")
            (root / name).write_bytes(packed.read(name))
            if name.endswith(".py"):
                require(packed.read(name) == (ROOT / "scripts" / name).read_bytes(), "Script mismatch")
        with ZipFile(DATA / "acl_replication_v5/afd_acl_scores_v5.zip") as old:
            for name in old.namelist():
                if name != "README.md":
                    require(old.read(name) == packed.read(name), "Study 1 input changed")
        rows = read(root / "validation.json")
        verify_inputs(rows)
        result = replay.verify(root)
        check(result, read(RESULTS / "v6_checks.json"))
        compare_files(rows, result)
        verify_tables(root, result)
    with ZipFile(RESULTS / "afd_acl_source_v6.zip") as source:
        files = {f.name: f.read_bytes() for f in PAPER.iterdir() if f.suffix in (".tex", ".bib", ".sty", ".bst")}
        require(files == {n: source.read(n) for n in source.namelist()}, "Source archive differs")
    print("Verified the manuscript source and offline numerical archives.")


if __name__ == "__main__":
    main()
