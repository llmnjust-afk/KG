"""Read-only verification of the seventh manuscript, its source and numerical archive."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json
import re

import review_afd_acl_round5 as audit
import reproduce_afd_acl_v7 as replay
from check_afd_acl_v3 import csv_rows
from check_afd_acl_v6 import LABEL, check_row
from reproduce_afd_acl_v2 import check, require

ROOT = audit.ROOT
PAPER = ROOT / "paper/afd_acl_v7"
RESULTS = ROOT / "results/afd_acl_revision_v7"
ARCHIVE = ROOT / "data/afd/acl_replication_v7/afd_acl_scores_v7.zip"


def local_codes(values):
    return {v: j for j, v in enumerate(sorted(set(values)))}


def ordering():
    """Reduce corpus features to within-discussion comparisons, retaining ties."""
    records = [[], []]
    with (ROOT / audit.sampling.RAW).open("rb") as raw:
        for study, meta, ref, ranks, keys, _ in audit.sources():
            time, vote, person, score = audit.features(raw, meta)
            audit.policies(study, time, vote, score, ranks, keys)
            anchors = [ref[f"interval_{side}_event_id"] for side in ("start", "end")]
            old, new = ref["direction"].split("_to_")
            require({old, new} == {"delete", "keep"}, "Unknown interval direction")
            times = local_codes(time[i] for i in keys + anchors)
            ties = local_codes(keys)
            scores = local_codes(score[i] for i in keys)
            people, items = {}, []
            labels = {"delete": 1, "keep": -1}
            for i in keys:
                speaker = people.setdefault(person[i], len(people)+1) if person[i] else 0
                items.append([labels.get(vote.get(i), 0), speaker, times[time[i]], ties[i], scores[score[i]]])
            index = {v: i for i, v in enumerate(keys)}
            records[study-1].append(dict(items=items, old=labels[old],
                                         limits=[times[time[i]] for i in anchors],
                                         endpoints=[index.get(i, -1) for i in anchors]))
    return records


def aggregate_reference():
    """Index all round-five CSV rows by study, reader, rule, policy or contrast."""
    results = {}
    for name in ("scores", "paired", "annotation"):
        for row in csv_rows(audit.OUT / (name + ".csv")):
            sample = "study" + row.pop("study") + "_" + row.pop("assessment")
            entry = results.setdefault(sample, {})
            if name == "annotation":
                entry["annotation"] = {k: int(v) for k, v in row.items()}
                continue
            rule = entry.setdefault(row.pop("endpoint_rule"), {})
            require(int(row.pop("discussions")) == (57 if sample.startswith("study1") else 55), "Wrong n")
            key = (row.pop("method") if name == "scores"
                   else "-".join(row.pop(k) for k in ("left", "right", "metric")))
            values = rule.setdefault(name, {})
            require(key not in values, "Duplicate supporting CSV row")
            values[key] = {k: float(v) for k, v in row.items() if v != ""}
    return results


def check_inherited(root, result):
    """Verify the original scores and allow changes to surrounding prose and captions."""
    earlier = audit.v6
    rows = earlier.read(root / "validation.json")
    earlier.compare_files(rows, result)
    print("Checking the inherited v6 table numbers before comparing them with v7.")
    earlier.verify_tables(root, result)
    check(result, earlier.read(earlier.RESULTS / "v6_checks.json"))
    for file in ("data", "results", "validation", "validation_details", "appendix"):
        def tables(folder):
            body = (folder / (file + ".tex")).read_text()
            body = re.sub(r"\\textbf\{(\d+)\}", r"\1", body)
            return re.findall(r"\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}", body, flags=re.S)
        require(tables(PAPER) == tables(earlier.PAPER), "Table body changed in " + file)
    for f in ("curves.tex", "deltas.tex", "examples.tex"):
        require((PAPER/f).read_bytes() == (earlier.PAPER/f).read_bytes(), "Plot changed in " + f)
    require((PAPER/"plotdata.tex").read_text().startswith((earlier.PAPER/"plotdata.tex").read_text()),
            "Prior plot inputs changed")
    for arm in ("V", "D_votes"):
        expected = round(55 * result["R1"]["means"][arm]["b5"])
        label = LABEL.get(arm, arm)
        rows = (PAPER/"validation.tex").read_text().splitlines()
        row = next(r for r in rows if r.startswith(label+" & "))
        require(row.split(" & ")[2] == r"\textbf{%d}" % expected, "Incorrect primary emphasis")


def interval(pair):
    return "$%+.2f\\ [%.2f,%.2f]$" % tuple(100*pair[k] for k in ("delta", "low95", "high95"))


def check_revision(result):
    plots = (PAPER/"plotdata.tex").read_text()
    for key, seq in zip(("Time", "Lex", "Alt"), result["figure1"], strict=True):
        require(r"\def\case" + key + "{" + ",".join(seq) + "}" in plots, "Example order changed")
    data = result["display"]
    disclosure = (PAPER/"order.tex").read_text()
    appendix = (PAPER/"sensitivity.tex").read_text()
    for method, label, ordering_name in (
            ("D_votes", r"\dpv{} ten", "Original"), ("D_votes_ends", r"\dpv{} ten", "Alternate"),
            ("V", "V ten", "Original"), ("V_ends", "V ten", "Alternate"),
            ("full_ends", "Full discussion", "Alternate")):
        cells = []
        for role in ("study2_R1", "study2_R2"):
            row = data[role]["human"]["scores"][method]
            cells.extend((row["both5"], row["both10"]-row["both5"], 55-row["both10"], row["two5"]))
        check_row(disclosure, label, ordering_name, *cells)
    for key, values in data.items():
        study, reader = key.split("_")
        title = reader.capitalize() if study == "study1" else reader
        study_id = study[-1]
        scores = values["human"]["scores"]
        pair = values["human"]["paired"]["V_ends-V-both5"]
        changes = "/".join(str(pair[x]) for x in ("wins", "losses", "ties"))
        check_row(appendix, "Study "+study_id, title, scores["V"]["both5"], scores["V_ends"]["both5"],
                  changes, interval(pair), scores["V"]["two5"], scores["V_ends"]["two5"])
        ann = values["annotation"]
        require(ann["endpoint_direct_side"] == ann["endpoint_direct_matching"], "Incorrect endpoint side")
        alternative = values["omit" if study_id == "1" else "dual"]
        alt = alternative["scores"]
        check_row(appendix, study_id, title, ann["endpoint_direct_side"], ann["endpoint_direct_transition"],
                  ann["endpoint_other"], scores["V"]["both5"], scores["D_votes"]["both5"],
                  alt["V"]["both5"], alt["D_votes"]["both5"], interval(alternative["paired"]["V-D_votes-both5"]))
    print("Verified the new figure, reading-depth partitions, fixed lists and endpoint sensitivity tables.")


def main():
    with ZipFile(RESULTS / "afd_acl_source_v7.zip") as source:
        files = {f.name: f.read_bytes() for f in PAPER.iterdir() if f.suffix in (".tex", ".bib", ".sty", ".bst")}
        require(len(source.namelist()) == len(files) and files == {n: source.read(n) for n in source.namelist()},
                "Source archive differs")
    with TemporaryDirectory() as temp, ZipFile(ARCHIVE) as packed, ZipFile(audit.ARCHIVE) as old:
        root = Path(temp)
        extra = {"ordering.json", "v7_expected.json", "reproduce_afd_acl_v7.py"}
        require(set(packed.namelist()) == set(old.namelist()) | extra, "Missing or unexpected materials")
        for name in packed.namelist():
            require(name == Path(name).name, "Invalid member name")
            content = packed.read(name)
            if name == "README.md":
                require(content == (PAPER/"replication.md").read_bytes(), "Readme differs")
            elif name not in extra:
                require(content == old.read(name), "Earlier input changed")
            if name.endswith(".py"):
                require(content == (ROOT / "scripts" / name).read_bytes(), "Replay script differs")
            (root / name).write_bytes(content)
        require(ordering() == json.loads((root/"ordering.json").read_bytes()), "Order metadata differs")
        reference = aggregate_reference()
        check(reference, json.loads((root/"v7_expected.json").read_bytes()))
        output = replay.verify(root)
        require(output == json.loads((RESULTS/"v7_checks.json").read_bytes()), "Offline scores differ")
        check_inherited(root, output["validation"])
        check_revision(output)
    print("Checked both archives and all three aggregate files against 112 source discussions.")


if __name__ == "__main__":
    main()
