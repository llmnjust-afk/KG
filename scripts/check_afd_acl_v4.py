"""Verify all new paper results with independently implemented offline calculations."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import check_afd_acl_v3 as audit
import reproduce_afd_review as offline
from reproduce_afd_acl_v2 import check, require

OUT = audit.ROOT / "results/afd_acl_revision_v4"
PRIVATE = audit.DATA / "acl_replication_v4/afd_acl_scores_v4.zip"
RUN = audit.DATA / "acl_cross_review_v1/four_reviewer_eval_v1"
RUN_HASH = "36e0442e4ac0a9d04b198dd8caf6c80c00b1d120e21a6d13458427031c0a6ac8"
OLD_HASH = "33f13a6ec3d37f1fbb67c04b9441271adc3283143e2e0cfeae7e566378e18041"


def inputs():
    hashes = json.loads(audit.checked(RUN / "manifest.json", RUN_HASH))
    for filename, digest in hashes["files"].items():
        audit.checked(RUN / filename, digest)
    with ZipFile(io.BytesIO(audit.checked(audit.PRIVATE, OLD_HASH))) as z:
        data = {name: z.read(name) for name in z.namelist()}
    _, lock, source = audit.approved()
    cases = json.loads(data["cases.json"])
    extra = json.loads(data["extras.json"])
    rows = audit.csv_rows(RUN / "judgments.csv")
    index = {(r["discussion_id"],r["event_id"]):r for r in rows}
    require(index.keys()==source.keys() and len(rows)==846, "Incorrect pool")
    followup = []
    for d, c, ex in zip(sorted(lock["rankings"]),cases,extra,strict=True):
        rankings = lock["rankings"][d]
        pos = {}
        for method in offline.controls.ARMS:
            ids = [pos.setdefault(e,len(pos)) for e in rankings[method]]
            require(ids==(c["rankings"] | ex["rankings"])[method], "Incorrect ranking")
        item = {}
        for v in offline.VERSIONS:
            ratings = [[int(index[d,e][v+"_grade"]),audit.PHASE[index[d,e][v+"_phase"]]] for e in pos]
            if v=="historical":
                require(ratings==[r[:2] for r in c["items"]+ex["items"]], "Historical grade changed")
            else:
                item[v]=ratings
        followup.append(item)
    data["followup.json"] = audit.encode(followup)
    data["reproduce_afd_review.py"] = Path(offline.__file__).read_bytes()
    data["README.md"] = (b"# Four-assessor sensitivity check (private author copy)\n\n"
        b"Run python reproduce_afd_review.py with Python 3.10+ and NumPy. This checks the prior "
        b"tables first. followup.json uses the same discussion order and item indices as cases.json, "
        b"with extras.json items appended. returned denotes the independent second assessment of each "
        b"batch. revised is the approved AI-assisted sensitivity version. Each item holds a grade "
        b"and a phase. Only the unedited returns enter agreement. No one rated all 846 items. "
        b"Report the 668 and 178 pairs separately. No identifiers, texts or reviewer notes are included. "
        b"Check authorization and linkage risk before sharing.\n\n" + data["README.md"])
    return data,lock,cases,extra,followup


def verify():
    data,lock,cases,extra,followup = inputs()
    computed, per = offline.compute(cases,extra,followup)
    result = json.loads((RUN/"metrics.json").read_bytes())
    for name, role in (("original","R2"),("supplement","R1")):
        expected = result["agreement"][role]
        check(computed["agreement"][name], {k:expected[k] for k in computed["agreement"][name]})
    by_id = sorted(lock["rankings"])
    rows = audit.csv_rows(RUN/"per_discussion.csv")
    reference = {(r["pool"],r["version"],r["discussion_id"],r["method"]): r for r in rows}
    require(len(reference)==len(rows)==1368,"Wrong per-discussion row count")
    for pool, values in computed["pools"].items():
        expected = result["pools"][pool]
        for version, group in values["means"].items():
            for m, vals in group.items():
                for key, x in vals.items():
                    check(x, expected["scores"][version][m][key]["mean"])
                for d, scores in zip(by_id,per[pool][version],strict=True):
                    item=reference[pool,version,d,m]
                    check(scores[m], {k:float(item[k]) for k in scores[m]})
        for version, pairs in values["contrasts"].items():
            for pair, stats in pairs.items():
                v = expected["paired"][version][pair]
                check(stats,dict(delta=v["mean_difference"],low95=v["ci_95_lower"],high95=v["ci_95_upper"],
                                 wins=v["positive"],losses=v["negative"],ties=v["ties"]))
    data["followup_expected.json"]=audit.encode(computed)
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    write=parser.parse_args().write
    data=verify()
    if write and not PRIVATE.exists():
        PRIVATE.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with ZipFile(PRIVATE,"x") as z:
            for name,content in data.items():
                z.writestr(ZipInfo(name),content,compress_type=ZIP_DEFLATED)
    with ZipFile(PRIVATE) as z:
        require(z.namelist()==list(data) and all(z.read(k)==v for k,v in data.items()),"Archive changed")
    audit.export(OUT/"review_checks.json",data["followup_expected.json"],write)
    for name in ("contrasts.csv","scores.csv"):
        audit.export(OUT/("review_"+name),(RUN/name).read_bytes(),write)
    print("Verified two agreement tables, 1,368 discussion-policy rows and 20 paired comparisons.")


if __name__=="__main__":
    main()
