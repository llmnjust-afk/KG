"""Build a local score-checking archive for the original 57 discussions.

No quoted text, link, real ID, assessor, timestamp, free text, new ranking or
ungraded control is exported. Keep the archive private pending author review.
"""
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import reproduce_afd_acl_v2 as offline
from run_afd_acl_controls import ROOT, base, formal, original, require


FOLDER = ROOT / "data/afd/acl_replication_v2"
ARCHIVE = "afd_acl_scores_v2.zip"
AUDIT = ROOT / "results/afd_acl_pre_review_20261220"
PHASE = dict(before="B", after="A", transition="T", context="C", not_applicable="-")

README = """# Verifying the held-out evidence ranking results

Private working copy for the authors. Review data permissions and possible
linkage to public discussions before distributing any derived records.

With Python 3 and NumPy installed, run python reproduce.py in this directory.
The program prints aggregate JSON after checking it against expected.json.
It requires no network, model, corpus or project checkout. The expected values
are from the earlier independent audit, rounded to nine decimal places.

## Data dictionary

The array in cases.json contains 57 discussions. Keep the array order for the
seeded bootstrap. Each discussion contains four fields.

* stratum is the sampling stratum. Codes 0, 1, 2 and 3 denote the
  delete-to-keep proxy, keep-to-delete proxy, other and sparse strata.
* candidates counts all eligible contributions, including unjudged items.
* items lists the pooled judgments as [grade, phase, vote]. Grades 0, 1 and 2
  denote no support, useful background and direct evidence. B, A, T, C and -
  mean before, after, transition, context and inapplicable, respectively.
  The last flag is one for a parsed keep or delete vote.
* rankings gives the retrieved lists. Indices start at zero, refer to items
  in the current discussion only and are assigned in order of first retrieval.
  A is Base, C is Sustained and D is Sustained with BGE fallback.

## Scope

The script recomputes nDCG, direct precision and both-phase coverage at five
and ten. It checks five contrasts at ten using 10,000 paired within-stratum
resamples of discussions with seed 13. The suffix _votes denotes the post hoc
stable partition of an existing list. The exact sign test concerns the four
discordant coverage pairs for C versus A. Bounds are attainable sample means
under alternative ideal denominators for fixed lists, without sampling error.

These records support numerical verification conditional on the original
rankings and 668 pooled judgments. They cannot reproduce sampling, annotation,
detection, retrieval or timings. No supplemental rankings or judgments appear.
"""


def cases():
    loaded, _, _, setting, judgments, _ = original()
    strata = {s: i for i, s in enumerate(("proxy_delete_to_keep", "proxy_keep_to_delete",
                                         "proxy_no_flip", "sparse_4_9"))}
    data = []
    for item in sorted(loaded["sampling"]["selected"], key=lambda r: r["discussion_id"]):
        d = item["discussion_id"]
        if d not in setting["discussions"]:
            continue
        ids, ranks = {}, {}
        for arm in offline.BASE:
            ranks[arm] = [ids.setdefault(e, len(ids)) for e in setting["rankings"][d, arm]]
        pool = []
        for eid in ids:
            row = judgments[d, eid]
            meta = loaded["events"][d, eid]["meta"]
            binary = meta["type"] == "vote" and meta.get("label") in {"delete", "keep"}
            pool.append([row["grade"], PHASE[row["phase"]], int(binary)])
        data.append(dict(stratum=strata[item["stratum"]], candidates=setting["candidate_counts"][d],
                         items=pool, rankings=ranks))
    return data


def expected():
    support = dict(n=57, pool=668, unjudged=634, strata=[29, 17, 3, 8], unjudged_discussions=49,
                   direct=391, direct_votes=380)
    scores = {r["arm"]: {k: float(v) for k, v in r.items() if "_at_" in k}
              for r in formal.read_csv(AUDIT / "scores.csv") if r["arm"] in offline.METHODS}
    pairs = {}
    for row in formal.read_csv(AUDIT / "paired.csv"):
        a, b = row["left"], row["right"]
        if (a, b) in offline.PAIRS:
            pairs.setdefault(a + "-" + b, {})[row["metric"]] = {
                k: float(row[k]) for k in ("delta", "low95", "high95", "wins", "ties", "losses")}
    bounds = {r["contrast"].split("_")[0]: [float(r["lower"]), float(r["upper"])]
              for r in formal.read_csv(AUDIT / "bounds.csv") if r["contrast"].endswith("_full_IDCG")}
    return dict(support=support, scores=scores, pairs=pairs, coverage_direction_p=0.125, bounds=bounds)


def main():
    data, target = cases(), expected()
    offline.check(offline.compute(data), target)
    files = {"README.md": README.encode(), "reproduce.py": Path(offline.__file__).read_bytes(),
             "cases.json": base.encode(data), "expected.json": base.encode(target)}
    if not FOLDER.exists():
        with base.new_folder(FOLDER) as stage:
            with ZipFile(stage / ARCHIVE, "x") as z:
                for name, value in files.items():
                    z.writestr(ZipInfo(name), value, compress_type=ZIP_DEFLATED)
    with ZipFile(FOLDER / ARCHIVE) as z:
        require(z.namelist() == list(files) and all(z.read(k) == v for k, v in files.items()),
                "Existing bundle differs from the source")
        offline.check(offline.compute(json.loads(z.read("cases.json"))), json.loads(z.read("expected.json")))
    print(f"Checked the original 57 discussions, 668 judgments and 5 contrasts in {FOLDER / ARCHIVE}")


if __name__ == "__main__":
    main()
