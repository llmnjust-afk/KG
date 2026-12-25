"""Verify fifth-draft tables and the author-only replication archive.

Default mode only reads existing files. --write creates missing exports.
"""
import argparse
import io
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import check_afd_acl_v3 as audit
import check_afd_acl_v4 as v4
import review_afd_acl_round3 as review
import reproduce_afd_acl_v5 as offline
from reproduce_afd_acl_v2 import check, require

PAPER = audit.ROOT / "paper/afd_acl_v5"
PRIVATE = audit.DATA / "acl_replication_v5/afd_acl_scores_v5.zip"
OUT = audit.ROOT / "results/afd_acl_revision_v5"
METHODS = {"A": r"\orig", "C": r"\sust", "D": r"\neural", "M": "Midpoint",
           "C_votes": r"\sust{}, reordered", "D_votes": r"\neural{}, reordered", "V": "Votes first"}
ROUNDS = ("historical", "returned")


def archive_inputs():
    with ZipFile(io.BytesIO(audit.checked(v4.PRIVATE, review.DIGEST))) as z:
        data = {name: z.read(name) for name in z.namelist()}
    for name, content in v4.verify().items():
        require(data[name] == content, "Unexpected archive member " + name)
    cases, extras, labels, ref = [json.loads(data[name + ".json"]) for name in
                                  ("cases", "extras", "followup", "followup_expected")]
    # Verify both incoming files and the original 668 grades before recovering the supplement.
    receipts = review.receipt_sensitivity(cases, extras, labels, ref)
    audit.export(review.OUT / "first_returns.csv", audit.csv_bytes(receipts), False)
    _, lock, source = audit.approved()
    original = audit.csv_rows(audit.STUDY / "review/review_pool_judged(4).csv")
    source.update({(r["discussion_id"], r["event_id"]): r for r in original})
    submitted, _ = audit.extract(lock, source, cases)
    grades = [[x[:2] for x in e["items"]] for e in submitted]
    data["submitted.json"] = audit.encode(grades)
    result = offline.calculate(cases, extras, labels, grades)
    verify_review(result, receipts)
    verify_manuscript(result, ref, json.loads(data["expected.json"])["scores"])
    data["v5_expected.json"] = audit.encode(result)
    data["reproduce_afd_acl_v5.py"] = Path(offline.__file__).read_bytes()
    data["README.md"] = (PAPER / "replication.md").read_bytes()
    return data


def verify_review(result, receipts):
    for row in audit.csv_rows(review.OUT / "scores.csv"):
        entry = result[row["version"]]["scores"][row["group"]][row["method"]]
        check(entry, {k: float(row[k]) for k in entry})
    for row in audit.csv_rows(review.OUT / "sensitivity.csv"):
        block = result[row["version"]]
        entry = block.get("contrasts", block)[row["pair"]]
        check(entry, {k: float(row[k]) for k in entry})
    for row in audit.csv_rows(review.OUT / "evidence.csv"):
        if row["source"] == "pool":
            check(result[row["version"]]["direct_by_vote"][int(row["binary_vote"])], int(row["direct"]))
    raw = result["as_received"]
    for row in receipts:
        if row["first_round"] == "as_received":
            check(raw[row["pair"]], {k: row[k] for k in raw[row["pair"]]})
            check(raw["agreement"]["estimates"]["linear_weighted_kappa"]["estimate"], row["weighted_kappa"])


def decimal(value):
    return f"{value:.4f}".removeprefix("0")


def require_row(table, *cells):
    line = " & ".join(map(str, cells)) + " \\\\"
    require(line in table.splitlines(), "Missing or incorrect row " + line)


def verify_manuscript(result, ref, original):
    body = (PAPER / "results.tex").read_text()
    appendix = (PAPER / "appendix.tex").read_text()
    body = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", body)
    require((PAPER / "plotdata.tex").read_bytes() ==
            (PAPER.parent / "afd_acl/plotdata.tex").read_bytes(), "Plot data changed")
    for method in "ACD":
        row = original[method]
        moved = original[method + "_votes"]
        require_row(body, METHODS[method], decimal(row["ndcg_at_10"]), decimal(moved["ndcg_at_10"]),
                    "$" + str(round(57*row["before_after_coverage_at_5"])) + r"\to" +
                    str(round(57*moved["before_after_coverage_at_5"])) + "$")
    for method, label in METHODS.items():
        cells = []
        for version in ROUNDS:
            stats = result[version]["scores"]
            cells.extend(decimal(stats[k][method]["ndcg10"]) for k in ("time", "abstain", "all"))
            cells.extend(stats["all"][method][k] for k in ("both5", "both10"))
        require_row(appendix, label, *cells)
        if method in ("C_votes", "D_votes"):
            continue
        direct = ref["pools"]["expanded"]["means"]["historical"][method]["direct_precision_at_10"]
        require_row(body, label, cells[2], f"{100*direct:.2f}\\%", *cells[3:5])
        if method in "ACD":
            n = 20 if method == "A" else 35
            require_row(body, label, "BGE" if method == "D" else "BM25", n, 57-n,
                        f"{original[method]['ndcg_at_10']:.4f}", f"{100*direct:.2f}\\%", f"{cells[4]}/57")
    for pair, name in (("C-A", "Detector"), ("D-C", "Fallback"), ("V-C", "Votes first"), ("C-M", "Timestamp")):
        pool = "original" if pair in ("C-A", "D-C") else "expanded"
        stats = ref["pools"][pool]["contrasts"]
        require_row(appendix, name, *(decimal(stats[v][pair]["delta"]) for v in (*ROUNDS, "revised")))
    first = ref["agreement"]["original"]
    for added in (ref["agreement"]["supplement"], result["as_received"]["agreement"]):
        both = (first, added)
        require_row(appendix, "Grade matches", *(sum(b["grade_counts"][g][g] for g in range(3)) for b in both))
        kappas = [b["estimates"]["linear_weighted_kappa"] for b in both]
        require_row(appendix, r"Weighted $\kappa$", *(decimal(x["estimate"]) for x in kappas))
        require_row(appendix, r"95\% interval", *(
            f"$[{x['ci_95_lower']:.3f},{x['ci_95_upper']:.3f}]$".replace("0.", ".") for x in kappas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    data = archive_inputs()
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        for name, content in sorted(data.items()):
            z.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    if write and not PRIVATE.exists():
        audit.export(PRIVATE, archive.getvalue(), True)
    with ZipFile(PRIVATE) as z:
        require(z.namelist() == sorted(data) and all(z.read(k) == v for k, v in data.items()),
                "Numerical archive differs")
    audit.export(OUT / "v5_checks.json", data["v5_expected.json"], write)
    print("Verified tables 2, 4, 5, 9, 10 and 11, plot inputs, the new contrasts and the numerical archive.")


if __name__ == "__main__":
    main()
