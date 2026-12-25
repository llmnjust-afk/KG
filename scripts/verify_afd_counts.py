"""Validate the two aggregate CSV files exported by check_afd_acl_v9.py."""
import argparse
import csv
from math import comb
from pathlib import Path


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def mcnemar(gain, loss):
    n = gain + loss
    tail = sum(comb(n, i) for i in range(min(gain, loss) + 1))
    return min(1.0, 2 * tail / 2**n)


def check(directory):
    rows = read(directory / "paired_counts.csv")
    keys = set()
    for r in rows:
        key = (r["study"], r["reader"], r["outcome"], r["version"], r["group"])
        require(key not in keys, "Repeated row")
        keys.add(key)
        vals = [int(r[x]) for x in ("gain", "loss", "both", "neither")]
        gain, loss, both, neither = vals
        n = sum(vals)
        require(n > 0 and min(vals) >= 0 and n == int(r["n"]), "Invalid counts")
        require((both + loss, both + gain) == (int(r["base"]), int(r["comparison"])), "Wrong totals")
        diff = 100 * (gain - loss) / n
        require(f'{diff:.2f}' == r["delta_pp"], "Inconsistent paired difference")
        primary = r["study"] == "2" or (r["outcome"], r["version"], r["group"]) == ("Two@5", "original", "all")
        if primary:
            require(bool(r["exact_p"]), "Missing exact p-value")
        if r["group"] == "all":
            require(n == (55 if r["study"] == "2" else 112), "Wrong study denominator")
        if r["exact_p"]:
            p = mcnemar(gain, loss)
            require(abs(p - float(r["exact_p"])) < 1e-12, "Inconsistent p-value")
            print(f'Study {r["study"]}, {r["reader"]} {r["outcome"]}: '
                  f'{both+loss} to {both+gain} of {n}, {diff:+.2f} pp, p={p:.8g}')
        if r["study"] == "3" and r["group"] == "all" and r["outcome"] == "Two@5" and r["version"] == "original":
            parts = [a for a in rows if all(a[k] == r[k] for k in ("study", "reader", "outcome", "version"))
                     and a["group"] in ("4-9", "10+")]
            require(len(parts) == 2, "Missing stratum")
            for field in ("gain", "loss", "both", "neither"):
                require(sum(int(a[field]) for a in parts) == int(r[field]), "Stratum mismatch")
    expected = {
        ("2", "Both@5", "original", "all"),
        ("3", "Two@5", "original", "all"),
        ("3", "Two@5", "original", "4-9"),
        ("3", "Two@5", "original", "10+"),
        ("3", "Two@5_no_credit", "original", "all"),
        ("3", "Both@5", "original", "all"),
        ("3", "Two@5", "revised", "all"),
        ("3", "Both@5", "revised", "all"),
    }
    require(keys == {(study, reader, outcome, version, group)
                     for study, outcome, version, group in expected
                     for reader in ("R1", "R2")}, "Unexpected paired summaries")
    speaker = read(directory / "speaker_counts.csv")
    require(len(speaker) == 18, "Expected two 3x3 speaker grids")
    for role in ("R1", "R2"):
        a = {(int(r["first_pair"]), int(r["alternate"])): int(r["discussions"])
             for r in speaker if r["reader"] == role}
        require(set(a) == {(i, j) for i in range(3) for j in range(3)}, "Incomplete grid")
        require(min(a.values()) >= 0, "Invalid speaker grid")
        summary, = [r for r in rows if r["study"] == "3" and r["reader"] == role and
                    r["outcome"] == "Two@5" and r["version"] == "original" and r["group"] == "all"]
        require(sum(a.values()) == int(summary["n"]) == 112, "Invalid speaker total")
        for ok1, ok2, field in [(False, True, "gain"), (True, False, "loss"),
                                (True, True, "both"), (False, False, "neither")]:
            count = sum(v for (i, j), v in a.items() if (i == 2) == ok1 and (j == 2) == ok2)
            require(count == int(summary[field]), "Speaker grid and main counts disagree")
        print(f'{role}: {a[1, 2]} of {summary["gain"]} gains start at one qualifying speaker on the weaker side.')
    print("All aggregate checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with paired_counts.csv and speaker_counts.csv")
    check(parser.parse_args().directory)
