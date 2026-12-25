"""Reconcile manuscript nine with the archived tables and the locked third study.

Run from the KG root with the project Python. This is a local, read-only check
unless --export is supplied, which writes two aggregate CSVs to a new directory.
No ranking job or experiment is launched.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import runpy
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper/afd_acl_v9"
OUT = ROOT / "results/afd_acl_revision_v9"
G = ROOT / "data/afd/acl_generalization_v1"
OLD = ROOT / "paper/afd_acl_v8"
R6 = ROOT / "results/afd_acl_review_round6_20261222"
R7 = ROOT / "results/afd_acl_review_round7_20261222"
if not __debug__:
    raise RuntimeError("Run without -O to enable all assertions")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def csv_blob(records):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue().encode()


def tables(root):
    content = "\n".join(p.read_text() for p in root.glob("*.tex"))
    return [re.sub(r"\s+", "", grid) for grid in
            re.findall(r"\\begin\{tabular\*?\}(.*?)\\end\{tabular\*?\}", content, re.S)]


def check_early():
    original, new = tables(OLD), tables(PAPER)
    assert len(original) == 20 and len(new) == 23
    assert len(set(original) & set(new)) == 19
    edited, = set(original) - set(new)
    replacement, = [x for x in new if "Exploration&122" in x]
    assert replacement.replace(r"\midruleStudy1", "Study1").replace(
        r"Study3&112&8&874&6&.282\\", "") == edited
    for name in ("plotdata.tex", "acl.sty", "acl_natbib.bst"):
        assert (PAPER / name).read_bytes() == (OLD / name).read_bytes()
    for name in ("curves", "examples", "example_short", "deltas"):
        assert (PAPER / (name+".tex")).read_text().split(r"\caption")[0] == (
            OLD / (name+".tex")).read_text().split(r"\caption")[0]
    def text_only(p):
        return re.sub(r"\\mbox\{([^}]+)\}", r"\1", (p / "references.bib").read_text().replace(r"\newline ", ""))
    assert text_only(PAPER) == text_only(OLD)
    ceilings = rows(R7 / "ceiling.csv")
    assert [(int(x["V_ceiling"]), int(x["all_votes_ceiling"])) for x in ceilings] == [
        (52, 52), (38, 44), (53, 53), (41, 48)]
    gains = [round(float(r["delta"]), 2) for r in rows(R7/"comparisons.csv")
             if [r[k] for k in ("study", "arm", "source", "target", "metric")] ==
             ["2", "V", "uniform", "alternate", "inspect"]]
    assert gains == [1.75, 1.71]


def check_screening():
    data = rows(G / "adjudication_import_v1/frozen_index_1000.csv")
    labels = [r for f in sorted(G.glob("batch_*/frozen_labels_v1/discussion_labels.csv")) for r in rows(f)]
    assert labels == [{k:v for k, v in r.items() if k != "batch"} for r in data]
    assert len(data) == len({r["discussion_id"] for r in data}) == 1000
    assert Counter(r["direction"] for r in data) == dict(delete_to_keep=101, keep_to_delete=19,
                                                          no_clear_flip=874, insufficient=6)
    assert Counter(r["interval_status"] for r in data) == dict(located=112, uncertain=8, not_applicable=880)
    assert Counter(r["core_match"] for r in data) == dict(agreement=871, A=53, B=59, new=17)
    assert sum(r["core_match"] != "agreement" and r["eval_time"] == "1" for r in data) == 102
    a, b = ({r["discussion_id"]:r for p in G.glob(f"batch_*/frozen_labels_v1/inputs/{role}_discussion_labels.csv")
             for r in rows(p)} for role in ("A", "B"))
    assert a.keys() == b.keys() == {r["discussion_id"] for r in data}
    cross = Counter((a[d]["direction"], b[d]["direction"]) for d in a)
    agree = sum(v for (i, j), v in cross.items() if i == j)
    u, v = (Counter(r["direction"] for r in form.values()) for form in (a, b))
    expected = sum(u[k]*v[k] for k in u)/len(data)
    assert agree == 887 and cross["no_clear_flip", "no_clear_flip"] == 859
    assert round((agree-expected)/(len(data)-expected), 3) == .282
    x, y = ({d for d in z if z[d]["interval_status"] == "located"} for z in (a, b))
    assert (len(x), len(y), len(x & y)) == (67, 73, 23)
    assert sum(all(a[d][k] == b[d][k] for k in ("interval_start_event_id", "interval_end_event_id"))
               for d in x & y) == 10


def count_speakers(z, role):
    """Minimum eligible speaker count across the two phases, top-coded at 2."""
    tab = z["originals"][role]
    trans = Counter()
    for d, arms in z["ranks"].items():
        raw = z["raw"][d]
        left, right = [raw[e]["timestamp"] for e in z["anchors"][d]]
        def count(arm):
            early, late = set(), set()
            for e in arms[arm][:5]:
                person = raw[e]["speaker"] or ""
                if person.strip().casefold() in ("", "anon", "[deleted]"):
                    continue
                time = raw[e]["timestamp"]
                if tab[d,e] == ("2", "before") and time <= left:
                    early.add(person)
                if tab[d,e] == ("2", "after") and time >= right:
                    late.add(person)
            return min(2, len(early), len(late))
        trans[count("pair"), count("alternate")] += 1
    return trans


def aggregate(z):
    paired, voices = [], []
    def emit(study, role, outcome, version, group, counts, p=""):
        gain, loss, both, neither = counts
        total = sum(counts)
        paired.append(dict(study=study, reader=role, outcome=outcome, version=version, group=group,
                           n=total, base=both+loss, comparison=both+gain, gain=gain, loss=loss, both=both,
                           neither=neither, delta_pp=f"{100*(gain-loss)/total:.2f}", exact_p=p))
    for r in rows(R6 / "main.csv"):
        emit(2, r["reader"], "Both@5", "original", "all",
             [int(r[k]) for k in ("only_V", "only_D_votes", "both", "neither")], r["p"])
    chart = (PAPER / "paired.tex").read_text()
    normalized = lambda s: re.sub(r"\s+|\\textbf", "", s).replace("{","").replace("}", "")
    for role in ("R1", "R2"):
        t = count_speakers(z, role)
        for i in range(3):
            for j in range(3):
                voices.append(dict(reader=role, first_pair=i, alternate=j, discussions=t[i,j]))
        main = z["main"][role]
        for version, folder, summary in [("original", G / "pooled_eval", main),
                                         ("revised", G / "label_sensitivity_v1/after_score",
                                          z["revised"]["roles"][role]["revised"])]:
            cases = rows(folder / f"per_discussion_{role}.csv")
            for key, name in (("two5", "Two@5"), ("b5", "Both@5"), ("no_endpoint_credit_two5", "Two@5_no_credit")):
                if version == "revised" and key == "no_endpoint_credit_two5":
                    continue
                m = summary["contrast"] if key == "two5" else summary["secondary"][key]
                for group, code in (("all", None), ("4-9", "votes_4_9"), ("10+", "votes_10_plus")):
                    if code and (key != "two5" or version != "original"):
                        continue
                    q = Counter((r["pair_"+key], r["alternate_"+key]) for r in cases
                                if code is None or r["stratum"] == code)
                    w,l,b,n = q["0","1"],q["1","0"],q["1","1"],q["0","0"]
                    p = m["exact_p"] if key == "two5" and version == "original" and not code else ""
                    emit(3, role, name, version, group, (w,l,b,n), p)
                    if code is None and version == "original":
                        token = f'/{role}/{l+b}/{w+b}/' + "/".join(
                            f'{100*m[k]:.2f}' for k in ("delta", "low95", "high95")) + "/"
                        assert token in normalized(chart), token
    def tabrows(path):
        return [r for r in (PAPER / path).read_text().splitlines() if "&" in r and r.endswith(r"\\")]
    def numbers(line):
        return [int(re.sub(r"\D", "", c)) for c in line.split("&")[1:]]
    for i, row in enumerate(tabrows("voices.tex")[-3:]):
        assert numbers(row) == [r["discussions"] for r in voices if r["first_pair"] == i]
    groups = (("stratum", "votes_10_plus"), ("stratum", "votes_4_9"),
              ("historical_pattern", "proxy_delete_to_keep"), ("historical_pattern", "proxy_keep_to_delete"),
              ("historical_pattern", "proxy_no_flip"), ("contrast", None))
    entries = tabrows("third_details.tex")
    for row, (field, key) in zip(entries[2:8], groups, strict=True):
        parts = [z["main"][r][field][key] if key else z["main"][r][field] for r in ("R1","R2")]
        assert numbers(row) == [parts[0]["n"]] + [q[k] for q in parts for k in ("wins","losses","both","neither")]
    for row,(role, version) in zip(entries[-4:], [(r,v) for r in ("R1","R2") for v in ("original","revised")], strict=True):
        info = z["revised"]["roles"][role]
        m = info[version]["contrast"]
        vals = [m["both"]+m["losses"], m["both"]+m["wins"], m["wins"], m["losses"]]
        for q in ([m,info["change"]] if version == "revised" else [m]):
            vals.extend(round(q[k]*100, 2) for k in ("delta","low95","high95"))
        assert [float(x) for x in re.findall(r"-?\d+\.?\d*", "&".join(row.split("&")[2:]))] == vals
    return {"paired_counts.csv":csv_blob(paired), "speaker_counts.csv":csv_blob(voices)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    check_early()
    check_screening()
    for k,v in json.loads((G/"results_verification_v1/sha256.json").read_bytes()).items():
        assert hashlib.sha256((G/k).read_bytes()).hexdigest() == v
    z = runpy.run_path(str(G/"results_verification_v1/verify_results.py"))
    tables_out = aggregate(z)
    if args.export:
        args.export.mkdir(exist_ok=False)
        for filename, blob in tables_out.items():
            (args.export/filename).write_bytes(blob)
    else:
        demo = {**tables_out, "afd_acl_display.py":(ROOT/"scripts/afd_acl_display.py").read_bytes(),
                "verify_counts.py":(PAPER/"verify_counts.py").read_bytes(), "README.md":(PAPER/"demo.md").read_bytes()}
        sources = {f.name:f.read_bytes() for f in PAPER.iterdir() if f.suffix in {".tex",".bib",".bst",".sty"}}
        for kind, files in [("demo",demo),("source",sources)]:
            with ZipFile(OUT / f"afd_acl_{kind}_v9.zip") as archive:
                assert len(archive.namelist()) == len(files)
                assert {k:archive.read(k) for k in archive.namelist()} == files
    print("Verified the inherited tables and figures, screening and agreement counts, paired estimates and speaker grid.")


if __name__ == "__main__":
    main()
