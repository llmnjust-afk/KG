"""Offline checks for the stand-alone AfD example and aggregate verifier."""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import afd_acl_display as display
import verify_afd_counts as counts


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def example_rows():
    # Invented outcomes at the fixed study sizes. Every candidate order ties.
    summaries, grids = [], []
    for reader in ("R1", "R2"):
        for study, version, outcome, group, n in [
            (2, "original", "Both@5", "all", 55),
            (3, "original", "Two@5", "all", 112),
            (3, "original", "Two@5", "4-9", 32),
            (3, "original", "Two@5", "10+", 80),
            (3, "original", "Both@5", "all", 112),
            (3, "original", "Two@5_no_credit", "all", 112),
            (3, "revised", "Two@5", "all", 112),
            (3, "revised", "Both@5", "all", 112),
        ]:
            reported = study == 2 or (outcome, version, group) == ("Two@5", "original", "all")
            summaries.append(dict(study=study, reader=reader, outcome=outcome, version=version,
                                  group=group, n=n, base=0, comparison=0, gain=0, loss=0,
                                  both=0, neither=n, delta_pp="0.00", exact_p="1" if reported else ""))
        for i in range(3):
            for j in range(3):
                grids.append(dict(reader=reader, first_pair=i, alternate=j,
                                  discussions=112 if i == j == 0 else 0))
    return summaries, grids


class PublicTests(unittest.TestCase):
    def test_display_example(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            display.demo()
        self.assertIn("All synthetic checks passed.", out.getvalue())

    def test_paired_probability(self):
        self.assertEqual(counts.mcnemar(0, 0), 1.0)
        self.assertEqual(counts.mcnemar(1, 5), 14 / 64)
        self.assertEqual(counts.mcnemar(5, 1), 14 / 64)

    def test_aggregate_checks(self):
        rows, grid = example_rows()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            write_csv(root / "paired_counts.csv", rows)
            write_csv(root / "speaker_counts.csv", grid)
            counts.check(root)
            write_csv(root / "speaker_counts.csv", grid + [grid[0]])
            with self.assertRaisesRegex(ValueError, "grids"):
                counts.check(root)
            write_csv(root / "speaker_counts.csv", grid)
            rows[1]["exact_p"] = ""
            write_csv(root / "paired_counts.csv", rows)
            with self.assertRaisesRegex(ValueError, "Missing exact"):
                counts.check(root)
