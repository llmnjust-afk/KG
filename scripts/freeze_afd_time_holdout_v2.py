"""Validate and freeze the second timing holdout using only the blind review files."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import check_afd_time_holdout_v2 as blind
from freeze_afd_formal_labels import CORE, ROOT, require, sha
from freeze_afd_time_holdout import DECISIONS, table

PACKET = blind.DEFAULT
FROZEN = PACKET / "frozen_labels_v1"
PLAN = ROOT / "docs/AFD-TIME-HOLDOUT-V2-LOCK.json"
REVIEW = "adjudication_v1/"
AUDIT = REVIEW + "audit_metrics.json"
TEMPLATE = REVIEW + "discussion_adjudication.csv"
CONFIRMED = REVIEW + "discussion_adjudication_confirmed.csv"
# Bind this release to the pre-adjudication audit and the user's verified submission.
AUDIT_SHA = "65ba55b0efc8c91050f0ec453dcce16b666d24e99ffa9315eb129117ac302f4f"
CONFIRMED_SHA = "62effdc8812da7b61026954ad852600dded20980db9a87237aa628e496b6940d"


def checked(path, digest):
    require(path.is_file() and not path.is_symlink(), f"Expected a regular file: {path}")
    data = path.read_bytes()
    require(sha(data) == digest, f"Checksum mismatch: {path}")
    return data


def as_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def core(row):
    return (*(row[k] for k in CORE), blind.CROSS in row["note"])


def merge(files, audit):
    a, b = [table(files[f"{who}_discussion_labels.csv"], blind.HEADER) for who in "AB"]
    template, final = [table(files[k], DECISIONS) for k in (TEMPLATE, CONFIRMED)]
    times, people = blind._discussions(files["discussions.md"].decode("utf-8-sig"))
    require(list(a) == list(b) == list(times), "Submission order or coverage changed")
    require(list(template) == list(final) == audit["review_ids"], "Missing, extra or reordered decisions")
    rows = []
    for did in a:
        left, right = a[did], b[did]
        agree = core(left) == core(right)
        require(agree == (did not in final), f"{did}: unexpected adjudication scope")
        if agree:
            chosen, source = left, "agreement"
        else:
            require(final[did]["review_issue"] == template[did]["review_issue"], f"{did}: issue changed")
            chosen = {k: final[did]["final_" + k] for k in blind.HEADER[2:]}
            source = next((name for name, row in (("A", left), ("B", right))
                           if core(row) == core(chosen)), "new")
        blind._judgment([chosen[k] for k in blind.HEADER[2:]], times[did], people[did], did)
        note = chosen["note"]
        require(note == note.strip() and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]", note),
                f"{did}: malformed note")
        cross = blind.CROSS in note
        eligible = not cross and chosen["direction"] != "insufficient"
        start, end = (times[did][chosen[k]].isoformat() if chosen[k] else "" for k in CORE[2:])
        rows.append({
            "discussion_id": did, "core_match": source, **{k: chosen[k] for k in CORE},
            "start_utc": start, "end_utc": end, "cross_round_record": int(cross),
            "eval_direction": int(eligible), "eval_time": int(eligible and chosen["interval_status"] == "located"),
            "A_confidence": left["confidence"], "B_confidence": right["confidence"],
            "adjudicated_confidence": "" if agree else chosen["confidence"],
            "adjudication_note": "" if agree else note,
        })
    return rows


def validated_inputs():
    files = {AUDIT: checked(PACKET / AUDIT, AUDIT_SHA),
             CONFIRMED: checked(PACKET / CONFIRMED, CONFIRMED_SHA)}
    audit = json.loads(files[AUDIT])
    checked(PLAN, audit["lock_sha256"])
    checked(Path(blind.__file__), audit["checker_sha256"])
    for prefix, key in (("", "input_sha256"), (REVIEW, "output_sha256")):
        for name, digest in audit[key].items():
            files[prefix + name] = checked(PACKET / (prefix + name), digest)
    for role in "AB":
        name = f"{role}_discussion_labels.csv"
        checked(PACKET / REVIEW / "original_submissions" / name, sha(files[name]))
    require(blind.check_submissions(PACKET) == audit["check_submissions"], "Submission audit changed")
    return files, audit


def run(out):
    require(not out.exists() and not out.is_symlink(), f"Output already exists: {out}")
    files, audit = validated_inputs()
    rows = merge(files, audit)
    labels = as_csv(rows)
    sources = {name: (ROOT / "scripts" / name).read_bytes() for name in (
        "freeze_afd_time_holdout_v2.py", "freeze_afd_time_holdout.py",
        "check_afd_time_holdout_v2.py", "freeze_afd_formal_labels.py", "build_afd_formal_annotation.py")}
    manifest = {
        "edition": "time_holdout_v2", "plan_sha256": audit["lock_sha256"],
        "confirmation": "User reported verification of the submitted adjudication on 2026-12-16. "
                        "Individual annotator identities and independence are not established by file checks.",
        "input_sha256": {k: sha(v) for k, v in files.items()},
        "code_sha256": {k: sha(v) for k, v in sources.items()},
        "labels_sha256": sha(labels),
        "counts": {k: Counter(r[k] for r in rows) for k in
                   ("core_match", "direction", "interval_status", "eval_direction", "eval_time")},
        "excluded_ids": [r["discussion_id"] for r in rows if not r["eval_direction"]],
        "uncertain_ids": [r["discussion_id"] for r in rows if r["interval_status"] == "uncertain"],
    }
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        for folder, values in (("inputs", files), ("code", sources)):
            for name, data in values.items():
                dest = stage / folder / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(data)
        (stage / "discussion_labels.csv").write_bytes(labels)
        path = stage / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        digest = sha(path.read_bytes())
        require(all((PACKET / k).read_bytes() == data for k, data in files.items()), "Input changed")
        require(not out.exists() and not out.is_symlink(), "Refusing to replace a snapshot")
        stage.rename(out)
    print(out, manifest["counts"])
    print("Label SHA-256", manifest["labels_sha256"])
    print("Manifest SHA-256", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FROZEN)
    run(parser.parse_args().out)
