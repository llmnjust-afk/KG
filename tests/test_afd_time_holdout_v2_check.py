"""Only synthetic packets. No corpus, predictions or actual submissions."""

import csv
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from check_afd_time_holdout_v2 import check_packets, check_submissions


def sheet(role, changes=None, *, blank=False):
    handle = StringIO(newline="")
    writer = csv.writer(handle)
    writer.writerow("discussion_id annotator_id direction interval_status interval_start_event_id "
                    "interval_end_event_id confidence note".split())
    for i in range(200):
        row = [str(100000000 + i), role, *([""] * 6 if blank else [
            "no_clear_flip", "not_applicable", "", "", "high", 'P01 的意见稳定，含 "引号",\n没有反转'])]
        for col, value in (changes or {}).get(i, {}).items():
            row[col] = value
        writer.writerow(row)
    return handle.getvalue().encode("utf-8-sig")


class PacketChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        reading = "".join(
            f"## 讨论 {100000000+i}\n" + "".join(
                f"**{400000003+3*i-j} · 2020-01-01T0{h}:00:00+00:00 · P0{j+1} · 评论**\n> synthetic\n"
                for j, h in enumerate((1, 1, 2))) for i in range(200))
        self.shared = {"README.md": b"Guide", "discussions.md": reading.encode()}
        for name, content in self.shared.items():
            (self.root / name).write_bytes(content)
        self.package("A")
        self.package("B")

    def package(self, role, changes=None):
        files = {**self.shared, f"{role}_discussion_labels.csv": sheet(role, blank=True), **(changes or {})}
        with ZipFile(self.root / f"for_{role}.zip", "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)

    def submit(self, role, changes=None):
        (self.root / f"{role}_discussion_labels.csv").write_bytes(sheet(role, changes))

    def test_packet_mode_needs_no_submissions_and_does_not_write_or_print_content(self):
        before = {f.name: f.read_bytes() for f in self.root.iterdir()}
        self.assertEqual(check_packets(self.root)["discussions"], 200)
        with self.assertRaises(ValueError):
            check_submissions(self.root)
        proc = subprocess.run([sys.executable, "-B", str(SCRIPTS / "check_afd_time_holdout_v2.py"),
                               "--packet", str(self.root), "--packets-only"],
                              check=True, capture_output=True, text=True)
        self.assertNotIn("100000000", proc.stdout + proc.stderr)
        self.assertNotIn("synthetic", proc.stdout + proc.stderr)
        self.assertEqual(before, {f.name: f.read_bytes() for f in self.root.iterdir()})

    def test_template_integrity(self):
        name = "B_discussion_labels.csv"
        valid = sheet("B", blank=True)
        for changes in ({"extra.csv": b""}, {"README.md": b"Other"}, {"discussions.md": b"Other"},
                        {name: valid[3:]}, {name: valid + b"\xff"}, {name: sheet("A", blank=True)},
                        {name: valid.replace(b"direction", b"unknown")}, {name: sheet("B")},
                        {name: valid.replace(b"100000000", b"100000001")},
                        {name: b"\n".join(valid.splitlines()[:-1])}):
            self.package("B", changes)
            with self.assertRaises(ValueError):
                check_packets(self.root)

    def test_invalid_utc_in_both_copies(self):
        reading = self.shared["discussions.md"].replace(b"+00:00", b"+01:00", 1)
        (self.root / "discussions.md").write_bytes(reading)
        for role in "AB":
            self.package(role, {"discussions.md": reading})
        with self.assertRaisesRegex(ValueError, "UTC"):
            check_packets(self.root)

    def test_counts_use_unique_cases_and_include_cross_round_not_confidence(self):
        located = {2: "keep_to_delete", 3: "located", 4: "400000003", 5: "400000001"}
        self.submit("A", {0: located, 1: {2: "insufficient"}, 2: {6: "medium"}})
        self.submit("B", {0: {**located, 4: "400000002"},
                          1: {2: "insufficient", 7: "cross_round_record 无法识别轮次"},
                          3: {2: "delete_to_keep", 3: "uncertain"}})
        result = check_submissions(self.root)
        self.assertEqual(result["discussions_to_review"], 3)
        for key in ("direction_disagreements", "status_disagreements", "cross_round_disagreements",
                    "endpoint_disagreements_when_both_located", "confidence_disagreements"):
            self.assertEqual(result[key], 1)

    def test_reject_bad_values_without_echoing_identifiers(self):
        self.submit("B")
        start = {2: "delete_to_keep", 3: "located", 4: "400000003"}
        for bad in ({0: "100000001"}, {1: "B"}, {2: "unknown"}, {3: "uncertain"},
                    {4: "400000003"}, {6: "invalid"}, {7: "  "}, {7: "cross_round_record"},
                    {7: "P99 表态"}, {7: "依据 400000006"}, start, {**start, 5: "400000002"},
                    {**start, 5: "400000006"}, {**start, 4: "400000001", 5: "400000003"}):
            self.submit("A", {0: bad})
            with self.subTest(bad=bad), self.assertRaises(ValueError) as caught:
                check_submissions(self.root)
            self.assertNotRegex(str(caught.exception), r"\d{9}|P99")


if __name__ == "__main__":
    unittest.main()
