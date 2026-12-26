"""Verify a complete aggregate export without loading any individual judgments."""
import argparse
import csv
from collections import Counter
from math import floor, isclose
from pathlib import Path

CELLS = ("gain", "loss", "both", "neither")
ROLES = ("R1", "R2")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def index(rows, *keys):
    data = {tuple(row[k] for k in keys): row for row in rows}
    require(len(data) == len(rows) > 0, "Missing or duplicate observations")
    return data


def paired(row):
    cells = tuple(int(row[k]) for k in CELLS)
    g, l, b, _ = cells
    n = sum(cells)
    require(n == int(row["n"]) > 0 and min(cells) >= 0, "Invalid paired cells")
    require(float(row["base"]) == b+l and float(row["comparison"]) == b+g, "Paired margins")
    require(abs(float(row["delta_pp"])-100*(g-l)/n) <= .005001, "Incorrect net gain")
    return cells


def limits(histogram, n, draws=10000):
    """Linear percentile interpolation, with no expansion of the draws."""
    require(all(type(k) is int and -n <= k <= n and type(v) is int and v > 0
                for k, v in histogram.items()), "Invalid bootstrap support")
    require(sum(histogram.values()) == draws and n > 0, "Incorrect number of draws")

    def at(i):
        cumulative = 0
        for x in sorted(histogram):
            cumulative += histogram[x]
            if i < cumulative:
                return x
        raise ValueError("Out of range")

    result = []
    for q in (.025, .975):
        x = (draws-1)*q
        k = floor(x)
        result.append(100*(at(k)+(x-k)*(at(min(k+1, draws-1))-at(k)))/n)
    return tuple(result)


def check_fifth(rows, reference, total):
    parts = ("four_sufficient", "all_complete_needs_fifth", "no_completion",
             "choice_matters_earlier", "choice_matters_later")
    require(set(rows) == {"all", *parts}, "Incomplete set of fifth-position cases")
    full = rows["all"]
    require(int(full["n"]) == total, "Unexpected sample size")
    keys = ("n", "two_pairs", "lex_fifth", "alternate", "late_fifth", "any_fifth", "gain", "loss")
    for key in keys + ("fifth_uniform",):
        require(isclose(sum(float(rows[k][key]) for k in parts), float(full[key]), abs_tol=3e-6),
                "Fifth-position subtotals")
    for key, row in rows.items():
        n, first, lex, alt, late, best, g, l = (int(row[v]) for v in keys)
        require(0 <= best <= n and all(0 <= v <= best for v in (first, lex, alt, late, float(row["fifth_uniform"]))),
                "Invalid completion count")
        require(0 <= l <= first and 0 <= g <= alt and first-l == alt-g and first+g <= n,
                "Inconsistent wins or losses")
        if key in parts[:3]:
            value = 0 if key == "no_completion" else n
            require(first == lex == alt == late == best == float(row["fifth_uniform"]) == value and not g+l,
                    "A fixed outcome changed")
        elif key != "all":
            require(best == n, "Missing feasible choice")
    require(all(int(full[x]) == float(reference[y]) for x, y in
                (("two_pairs", "base"), ("alternate", "comparison"), ("gain", "gain"), ("loss", "loss"))),
            "Fifth-position contrast mismatch")


def check(folder):
    source = index(read(folder, "diagnostics"), "reader", "baseline", "metric")
    first = index(read(folder, "opening"), "reader", "group")
    five = index(read(folder, "fifth"), "reader", "group")
    agreement = index(read(folder, "agreement"), "reader")
    effects = index(read(folder, "sensitivity"), "reader", "group", "baseline", "comparator")
    paired_data = index(read(folder, "paired_counts"), "study", "reader", "outcome", "version", "group")
    hist = index(read(folder, "bootstrap_counts"), "reader", "net_gain")
    require(len(agreement) == 4 and len(first) == 12 and len(effects) == 18, "Missing contrasts")
    for table in (first, five, effects, hist):
        require({k[0] for k in table} == set(ROLES), "Unexpected assessor")
    shared = agreement["both_lists",]
    common = agreement["same_item",]
    for row in (shared, common):
        paired(row)
    for role in ROLES:
        ref = agreement[role,]
        main = paired(ref)
        n = int(ref["n"])
        require(all(n == int(row["n"]) for row in (shared, common)), "Agreement denominator")
        for field in ("base", "comparison"):
            require(float(common[field]) <= float(shared[field]) <= float(ref[field]), "Intersection bound")
        for name in ("opposed_votes", "both2", "one_speaker_each2"):
            values = [paired(first[role, name+"_"+s]) for s in ("0", "1")]
            require(tuple(map(sum, zip(*values))) == main, "Opening groups disagree with totals")
        check_fifth({g: r for (who, g), r in five.items() if who == role}, source[role, "two_pairs", "people2"], n)
        for group, version, metric in [("original", "original", "Two@5"), ("no_ends", "original", "Two@5_no_credit"),
                                        ("revised", "revised", "Two@5")]:
            standard = effects[role, group, "pair", "alternate"]
            quota = effects[role, group, "quota_pair", "quota_alt"]
            cross = effects[role, group, "quota_pair", "alternate"]
            reference = paired_data["3", role, metric, version, "all"]
            require(paired(standard) == paired(reference), "Original and diagnostic contrasts differ")
            paired(quota)
            paired(cross)
            require(all(int(x["n"]) == n for x in (standard, quota, cross)), "Wrong denominator")
            require(float(quota["base"]) == float(cross["base"]) and
                    float(cross["comparison"]) == float(standard["comparison"]), "Inconsistent shared arms")
        trial = effects[role, "original", "pair", "alternate"]
        require(main == paired(trial), "Original totals")
        frequencies = Counter()
        for (who, k), row in hist.items():
            if who == role:
                require(int(k) not in frequencies, "Repeated net gain")
                frequencies[int(k)] = int(row["frequency"])
        lo, hi = limits(frequencies, n)
        require(abs(lo-float(ref["low_pp"])) < .000051 and abs(hi-float(ref["high_pp"])) < .000051,
                "Reported and simulated intervals differ")
        print(f"{role} bootstrap interval [{lo:.2f}, {hi:.2f}] pp")
    print("Additional aggregate checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the aggregate CSV export")
    check(parser.parse_args().directory)
