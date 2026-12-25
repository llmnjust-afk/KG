"""Read-only audit of manuscript eight, both numerical workflows and the synthetic example."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import check_afd_acl_v7 as earlier
import reproduce_afd_acl_v8 as replay
import review_afd_acl_round6 as review
from check_afd_acl_v3 import ROOT, csv_rows, csv_bytes
from check_afd_acl_v6 import check_row
from reproduce_afd_acl_v2 import check, require

PAPER = ROOT/"paper/afd_acl_v8"
RESULTS = ROOT/"results/afd_acl_revision_v8"
ARCHIVE = ROOT/"data/afd/acl_replication_v8/afd_acl_scores_v8.zip"
DEMO = "afd_acl_display.py"


def reference():
    """Index the independently computed numerical exports, with no new assumptions."""
    output = {}
    for name in ("depth", "movement", "strata", "main", "selection", "reference"):
        table = {}
        for row in csv_rows(review.OUT/(name+".csv")):
            fields = [row.pop("reader")]
            if "study" in row:
                require(row.pop("study") == ("2" if fields[0].startswith("R") else "1"), "Invalid study")
            if name == "movement":
                original = row.pop("original")
                require(row.pop("updated") == original.removesuffix("_pair")+"_alternate", "Unknown contrast")
                fields.append(original)
            for key in ("stratum", "method"):
                if key in row:
                    fields.append(row.pop(key))
            label = "/".join(fields)
            require(label not in table, "Duplicate aggregate")
            table[label] = {k: float(v) for k, v in row.items()}
        output[name] = table
    return output


def check_manuscript(output):
    # Compare all inherited numerical tables, including the two marked cells.
    def grids(folder, filename):
        body = (folder/filename).read_text()
        return re.findall(r"\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}", body, re.S)

    original = []
    for f in ("data.tex", "results.tex", "validation.tex", "validation_details.tex", "appendix.tex", "sensitivity.tex"):
        grids7 = grids(earlier.PAPER, f)
        original.extend(grids7)
        require(grids7 == grids(PAPER, f), "Inherited table differs in " + f)
    require(len(original) == 16, "Unexpected inherited table count")
    for name in ("deltas.tex", "examples.tex", "example_short.tex"):
        require((PAPER/name).read_bytes() == (earlier.PAPER/name).read_bytes(), "Inherited figure differs")
    plots = (PAPER/"plotdata.tex").read_text()
    require(plots.startswith((earlier.PAPER/"plotdata.tex").read_text()), "Prior figure inputs changed")
    order = (PAPER/"order.tex").read_text()
    curves = (PAPER/"curves.tex").read_text()
    appendix = (PAPER/"depth.tex").read_text()
    pos = output["positions"]
    depth = pos["depth"]
    for reader, letter in (("R1", "A"), ("R2", "B")):
        x = depth[reader+"/V_alternate"]
        points = " ".join(f"({i},{100*x.get('b'+str(i), 0)/55:.5f})" for i in range(1, 11))
        require(r"\def\curveAlt"+letter+"{"+points+"}" in plots, "New coverage curve differs")
        require("/".join("\\curve"+c+letter for c in ("V", "D", "U", "Alt")) in curves, "Wrong panel")
    for arm, title in (("V", "V top 10"), ("D_votes", r"\dpv{} top 10"), ("full", "Full discussion")):
        for suffix, method in (("", "Original"), ("_pair", "First pair"), ("_alternate", "Alternate")):
            if arm == "full" and suffix != "_alternate":
                continue
            cells = []
            for reader in ("R1", "R2"):
                y = depth[f"{reader}/{arm}{suffix}"]
                cells.extend((y["b5"], y["b10"]-y["b5"], 55-y["b10"], y["two5"]))
            check_row(order, title, method, *cells)
    for reader in ("first", "second", "R1", "R2"):
        study = 2 if reader.startswith("R") else 1
        for arm, title in (("V", "V"), ("D_votes", r"\dpv")):
            pair = pos["movement"][reader+"/"+arm]
            change = "$%.2f\\ [%.2f,%.2f]$" % tuple(pair[k] for k in ("mean_saved", "low95", "high95"))
            check_row(appendix, study, reader.capitalize(), title,
                      *(pair[k] for k in ("sooner", "equal", "later", "absent")), change)
            original, updated = (depth[reader+"/"+arm+s] for s in ("", "_alternate"))
            net = sum(updated[f"b{i}"]-original[f"b{i}"] for i in range(2, 10))
            require(net == pair["net_positions"], "Rank-sum identity")
            if study == 2:
                check_row(appendix, title, reader, *(updated[m] for m in ("two5", "absent", "quota", "order", "feasible5")))
    for index, title in enumerate(("Delete to keep", "Keep to delete", "Other, 10+ votes", "4--9 votes", "All")):
        cells = []
        for reader in ("R1", "R2"):
            keys = replay.STRATA[index:index+1] if index < 4 else replay.STRATA
            data = [pos["strata"][reader+"/"+s+"/V"] for s in keys]
            n, start, late, end, ten = (sum(x[k] for x in data) for k in
                                         ("n", "original5", "delayed", "alternate5", "original10"))
            require(start+late == end, "A late success was missed")
            cells.extend([start, late, end, n-ten])
        check_row(appendix, title, n, *cells)
    print("Verified 16 inherited grids, tables 5 and 18-20, and figure inputs including both new curves.")


def verify_zip(path, expected):
    with ZipFile(path) as src:
        require(len(src.namelist()) == len(expected) and {k: src.read(k) for k in src.namelist()} == expected,
                "Archive mismatch for " + path.name)


def main():
    for name, rows in review.analyze().items():
        require(csv_bytes(rows) == (review.OUT/name).read_bytes(), "Raw checks differ in "+name)
    with ZipFile(earlier.ARCHIVE) as prior, ZipFile(ARCHIVE) as scores, TemporaryDirectory() as tmp:
        root = Path(tmp)
        extras = {DEMO, "v8_expected.json", "reproduce_afd_acl_v8.py"}
        require(set(scores.namelist()) == set(prior.namelist()) | extras, "Unexpected numerical archive")
        for key in scores.namelist():
            require(Path(key).name == key, "Invalid archive entry")
            blob = scores.read(key)
            if key == "README.md":
                require(blob == (PAPER/"replication.md").read_bytes(), "Numerical documentation mismatch")
            elif key not in extras:
                require(prior.read(key) == blob, "Prior record changed")
            if key.endswith(".py"):
                require(blob == (ROOT/"scripts"/key).read_bytes(), "Source mismatch")
            (root/key).write_bytes(blob)
        check(reference(), json.loads((root/"v8_expected.json").read_bytes()))
        output = replay.verify(root)
        require(output == json.loads((RESULTS/"v8_checks.json").read_bytes()), "Stored outputs differ")
        previous = {k:v for k,v in output.items() if k != "positions"}
        require(previous == json.loads((earlier.RESULTS/"v7_checks.json").read_bytes()), "Prior scores differ")
        check_manuscript(output)
    sources = {p.name: p.read_bytes() for p in PAPER.iterdir() if p.suffix in {".tex", ".sty", ".bst", ".bib"}}
    verify_zip(RESULTS/"afd_acl_source_v8.zip", sources)
    verify_zip(RESULTS/"afd_acl_demo_v8.zip",
               {"README.md": (PAPER/"demo.md").read_bytes(), DEMO: (ROOT/"scripts"/DEMO).read_bytes()})
    print("Verified the six aggregate exports, numerical archive, LaTeX sources and synthetic supplement.")


if __name__ == "__main__":
    main()
