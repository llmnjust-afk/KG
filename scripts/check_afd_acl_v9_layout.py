"""Rebuild draft nine and measure its paragraph endings in a temporary directory.

This audit follows this draft's one-paragraph-per-source-line convention. It
never edits the manuscript or the delivered PDF. Requires pdfLaTeX, BibTeX and
Poppler. An optional --csv path receives the line-end report.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "paper/afd_acl_v9"
DELIVERY = BASE / "results/afd_acl_revision_v9"
TEX = ("pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", "main.tex")
# Width and list indent must be captured during typesetting. Page and position
# become known only when TeX ships each page, including the deferred floats.
MEASURE = r"""
\makeatletter
\newwrite\endpoints
\immediate\openout\endpoints=markers.dat
\DeclareRobustCommand{\endprobe}[1]{%
  \begingroup
  \edef\recordend{\noexpand\write\endpoints{#1,\noexpand\thepage,%
     \noexpand\the\noexpand\pdflastxpos,\noexpand\the\noexpand\pdflastypos,%
     \number\linewidth,\number\@totalleftmargin,\number\columnwidth}}%
  \pdfsavepos\recordend\endgroup}
\makeatother
"""


def run(path, *args):
    process = subprocess.run(args, cwd=path, capture_output=True)
    if process.returncode:
        raise RuntimeError((process.stdout + process.stderr)[-1100:].decode(errors="replace"))
    return process.stdout


def mark(file, tags):
    lines = file.read_text().splitlines()
    out, frame, display = [], "", False
    for i, original in enumerate(lines, 1):
        line = original.strip()
        bib = file.suffix == ".bbl"
        tag = f"{'bib' if bib else file.stem}-{i}"
        cmd = r"\endprobe{" + tag + "}"
        if re.match(r"\\begin\{(?:table|figure)", line):
            frame = "wide" if "*" in line else "column"
        if re.match(r"\\end\{(?:table|figure)", line):
            frame = ""
        if re.match(r"\\begin\{(?:equation|align)", line):
            display = True
        if re.match(r"\\end\{(?:equation|align)", line):
            display = False
        if bib:
            if line.endswith(".") and i < len(lines) and not lines[i].strip():
                tags[tag] = "bib"
                original += cmd
        elif line.startswith(r"\caption{"):
            assert line.endswith("}") and frame
            tags[tag] = "caption-" + frame
            original = original.rstrip()[:-1] + cmd + "}"
        elif not frame and not display and not line.startswith("Across Stance Shifts"):
            inline = re.match(r"^\\paragraph\{[^}]+\}\s+\S", line)
            if (re.match(r"^[A-Za-z$]", line) or inline or line.startswith((r"\item ", r"\citet", r"\sust"))):
                if line.endswith((".",")","}", "?", "!")):
                    tags[tag] = "prose"
                    original += cmd
        if r"\footnote{" in original:
            # Find the closing brace even if the note contains link commands.
            depth = 1
            for pos in range(original.index(r"\footnote{") + len(r"\footnote{"), len(original)):
                depth += int(original[pos] == "{") - int(original[pos] == "}")
                if depth == 0:
                    tags["foot" + tag] = "foot"
                    original = original[:pos] + r"\endprobe{foot" + tag + "}" + original[pos:]
                    break
        out.append(original)
    text = "\n".join(out) + "\n"
    if file.name == "main.tex":
        text = text.replace(r"\begin{document}", MEASURE + r"\begin{document}")
    file.write_text(text)


def analyze(root):
    for f in SOURCE.iterdir():
        if f.suffix in (".tex", ".sty", ".bib", ".bst"):
            shutil.copyfile(f, root/f.name)
    run(root, *TEX)
    run(root, "bibtex", "main")
    for _ in range(3):
        run(root, *TEX)
    compiled = run(root, "pdftotext", "-layout", "main.pdf", "-")
    assert compiled == run(root, "pdftotext", "-layout", DELIVERY/"afd_acl_review_v9.pdf", "-")
    doc = run(root, "pdftotext", "-bbox-layout", "main.pdf", "-").decode()
    doc = "".join(c for c in doc if ord(c) >= 32 or c == "\n")
    pages = ET.fromstring(doc.replace(' xmlns="http://www.w3.org/1999/xhtml"', "")).findall(".//page")
    tags = {}
    for f in list(root.glob("*.tex")) + [root/"main.bbl"]:
        mark(f, tags)
    run(root, *TEX)
    assert run(root, "pdftotext", "-layout", "main.pdf", "-") == compiled
    assert len(pages) == 24
    report = []
    for record in (root/"markers.dat").read_text().splitlines():
        tag, pg, *vals = record.split(",")
        x, y0, width, indent, col = [float(t) / 65536 * 72 / 72.27 for t in vals]
        page = pages[int(pg)-1]
        y = float(page.get("height")) - y0
        # ACL uses an A4 sheet, 25 mm margins and a 6 mm intercolumn gap.
        kind = tags[tag]
        wide = kind == "caption-wide"
        left = 25 * 72 / 25.4
        side = "wide" if wide else "L"
        if not wide and x > float(page.get("width"))/2:
            left = float(page.get("width")) - left - col
            side = "R"
        left += indent
        ratio = (x-left)/width
        words = []
        for w in page.iter("word"):
            wx, wy, wb = [float(w.get(a)) for a in ("xMin","yMin","yMax")]
            if left-4 <= wx <= x+.8 and abs(.24*wy + .76*wb-y) < 4.8 and wb-wy > 4.5:
                words.append((wx, w.text or ""))
        line = " ".join(s for _,s in sorted(words))
        report.append([pg,side,kind,tag,f"{100*ratio:.2f}",len(line.split()),line])
    assert len(report) == len(tags) == len({r[3] for r in report}) == 232
    return report


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report = analyze(Path(tmp))
    if args.csv:
        with args.csv.open("x",encoding="utf-8-sig",newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["page","position","part","source_or_bbl_line","final_line_pct","tokens","final_line_text"])
            w.writerows(report)
    for part, count in sorted(Counter(r[2] for r in report).items()):
        group = [r for r in report if r[2] == part]
        print(part, count, "minimum width (%)", min(float(r[4]) for r in group), "minimum tokens", min(r[5] for r in group))
    bad = [r for r in report if float(r[4]) < 50 or float(r[4]) > 102 or (r[2] != "bib" and r[5] < 4)]
    if bad:
        raise ValueError(bad)
    print("All measured paragraph endings cover at least half a line.")


if __name__ == "__main__":
    main()
