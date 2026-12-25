"""Post hoc reviewer checks of the seventh AfD draft, with aggregate exports only.

With no flags this validates existing review outputs. --write creates missing
files only. There is no regrading, resampling of new discussions or model fitting.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from statistics import mean
from typing import NamedTuple
from zipfile import ZipFile

import build_afd_formal_annotation as sampling
from check_afd_acl_v3 import ROOT, checked, csv_bytes, csv_rows, export
from reproduce_afd_acl_v2 import check, compare, exact_direction_p, require

OUT = ROOT / "results/afd_acl_review_round6_20261222"
DRAFT = ROOT / "results/afd_acl_revision_v7"
DATA = ROOT / "data/afd/acl_holdout_v1"
ARCHIVE = ROOT / "data/afd/acl_replication_v7/afd_acl_scores_v7.zip"
DP = "D_votes"
PHASE = {"before": "B", "after": "A", "transition": "T", "context": "C", "not_applicable": "-"}


class Cue(NamedTuple):
    vote: int
    time: int
    order: int
    speaker: int


def display(ids, cues, variant="alternate"):
    """Rank using only time, ID tie order, original order and binary vote status."""
    require(variant in {"original", "alternate", "pair"}, "Unexpected display rule")
    result = []
    for flag in (True, False):
        group = [i for i in ids if bool(cues[i].vote) == flag]
        chronological = sorted(group, key=lambda i: (cues[i].time, cues[i].order))
        if variant == "original":
            result.extend(group)
        elif variant == "pair":
            result.extend(dict.fromkeys(chronological[:1] + chronological[-1:] + group))
        else:
            while chronological:
                result.append(chronological.pop(0))
                if chronological:
                    result.append(chronological.pop())
    require(sorted(result) == sorted(ids) and len(set(result)) == len(ids), "Membership changed")
    return result


def depth(ids, phases):
    seen = set()
    for k, i in enumerate(ids, 1):
        seen.add(phases[i])
        if "B" in seen and "A" in seen:
            return k
    return None


def strict(ids, phases, cues, limits):
    old = {cues[i].speaker for i in ids if phases[i] == "B" and cues[i].time <= limits[0]}
    new = {cues[i].speaker for i in ids if phases[i] == "A" and cues[i].time >= limits[1]}
    return min(len(old-{0}), len(new-{0})) >= 2


def feasible(ids, phases, cues, limits):
    """Oracle diagnostic. Can any vote-prioritized prefix of this list satisfy Two@5?"""
    k = min(5, len(ids))
    q = min(k, sum(bool(cues[i].vote) for i in ids))
    return any(sum(bool(cues[i].vote) for i in subset) == q and strict(subset, phases, cues, limits)
               for subset in combinations(ids, k))


def proxy(cues, meta):
    """Reference-dependent Appendix K diagnostic, never passed to display()."""
    left, right = meta["limits"]
    return ["B" if x.vote == meta["old"] and x.time < left else
            "A" if x.vote == -meta["old"] and x.time > right else "-" for x in cues]


def original_forms():
    """Cross-check every human grade/phase pair before and after date normalization."""
    versions = []
    for reader in ("R1", "R2"):
        original = DATA / f"evidence/human_import_v1/original/review_pool_judged_{reader}.csv"
        official = DATA / f"pooled_eval/judgments_{reader}.csv"

        def form(path):
            rows = csv_rows(path)
            result = {(r["discussion_id"], r["event_id"]): [int(r["relevance_0_1_2"]), PHASE[r["phase"]]]
                      for r in rows if r["human_confirmation_status"] == "confirmed"}
            require(len(result) == len(rows) == 976, "Missing human assessment")
            return result

        raw = form(original)
        require(raw == form(official), "Judgment mismatch after import")
        versions.append(raw)
    require(versions[0].keys() == versions[1].keys(), "Different evidence sets")
    return versions


def inputs():
    checked(DRAFT/"afd_acl_review_v7.pdf", "b92200d339f30bafd9ccb4b2ae4e1b65aa8a7a626a6abb2cf3011cad561fdb0b")
    checked(DRAFT/"v7_checks.json", "7103ea60db23996ef05fb370bb95aaaade13d316c470832fe5a9a86478444477")
    plan = json.loads((DATA/"coordinator/plan.json").read_bytes())
    require([plan[k] for k in ("primary", "primary_review", "metric", "test", "stopping", "total")] ==
            ["V-D_votes", "R1", "before_after_coverage_at_5", "two_sided_exact_mcnemar",
             "single_fixed_sample", 200], "Changed primary analysis")
    checked(ARCHIVE, "cd77879add9aa5575a290a45a64309110d2128a003163c55b0dbb4653eca2f1b")
    with ZipFile(ARCHIVE) as archive:
        cases, more, follow, validation, metadata = (
            json.loads(archive.read(name + ".json")) for name in
            ("cases", "extras", "followup", "validation", "ordering"))
    for case, extra, later, meta in zip(cases, more, follow, metadata[0], strict=True):
        labels = {"first": [x[:2] for x in case["items"] + extra["items"]], "second": later["returned"]}
        cues = [Cue(v, t, j, p) for v, p, t, j, _ in meta["items"]]
        ranks = {"V": extra["rankings"]["V"], DP: display(case["rankings"]["D"], cues, "original")}
        yield 1, case["stratum"], cues, ranks, labels, meta

    forms = original_forms()
    ranks = json.loads((DATA/"evidence/rankings.json").read_bytes())
    manifest = json.loads((DATA/"coordinator/manifest.json").read_bytes())
    by_id = {m["discussion_id"]: m for m in manifest["selected"]}
    strata = sorted({m["stratum"] for m in by_id.values()})
    with (ROOT/sampling.RAW).open("rb") as f:
        for d, val, meta in zip(sorted(ranks), validation, metadata[1], strict=True):
            m = by_id[d]
            f.seek(m["byte_start"])
            events = {str(e["id"]): e for e in map(json.loads, f.read(m["byte_end"]-m["byte_start"]).splitlines())
                      if sampling.usable(e)}
            keys = sorted(i for did, i in forms[0] if did == d)
            index = {i: j for j, i in enumerate(keys)}
            groups = {i: {"keep": -1, "delete": 1}.get(e["meta"].get("label"), 0)
                      if e["meta"]["type"] == "vote" else 0 for i, e in events.items()}
            eligible = {i for i, v in groups.items() if v}
            require(eligible <= set(keys) and (len(eligible) >= 10 or set(keys) == set(events)), "Incomplete U")
            original_votes = [(events[i]["timestamp"], i, groups[i]) for i in eligible]
            require(sampling.proxy_stratum(original_votes) == m["stratum"], "Wrong sampling profile")
            cues = [Cue(v, t, j, p) for v, p, t, j, _ in meta["items"]]
            require([x.vote for x in cues] == [groups[i] for i in keys], "Vote labels changed")
            labels = {"R"+str(z): [form[d, i] for i in keys] for z, form in enumerate(forms, 1)}
            for slot, judged in enumerate(labels.values(), 3):
                require(judged == [x[slot] for x in val["items"]], "Judgments differ from the archive")
            base = {arm: [index[i] for i in ranks[d][arm]] for arm in ("V", DP)}
            full = display(list(range(len(cues))), cues)[:10]
            # Independently recover all three time orders from actual timestamps and raw IDs.
            for arm, ids in (("V", ranks[d]["V"]), (DP, ranks[d][DP]), ("full", list(events))):
                rebuilt = []
                for flag in (True, False):
                    block = sorted((i for i in ids if bool(groups[i]) == flag), key=lambda i: (events[i]["timestamp"], i))
                    rebuilt += [block[j//2 if j % 2 == 0 else -1-j//2] for j in range(len(block))]
                expected = full if arm == "full" else display(base[arm], cues)
                require([keys[i] for i in expected] == rebuilt[:10], "Time order mismatch")
            require(strata.index(m["stratum"]) == val["stratum"], "Stratum mismatch")
            yield 2, val["stratum"], cues, base, labels, meta


def score(ids, phases, cues, limits):
    first = depth(ids, phases)
    s5, s10 = (int(strict(ids[:k], phases, cues, limits)) for k in (5, 10))
    possible = int(feasible(ids, phases, cues, limits))
    require(s5 <= possible <= s10, "Inconsistent ceiling")
    return dict(**{f"b{k}": int(first is not None and first <= k) for k in range(2, 11)},
                two5=s5, two10=s10, feasible5=possible,
                absent=1-s10, quota=s10-possible, order=possible-s5)


def movement(old, new):
    """Use exactly the same items. Savings are zero if both lists exhaust their candidates."""
    require((old is None) == (new is None), "Coverage at end changed")
    if old is None:
        return "absent", 0
    return ("sooner" if old > new else "later" if old < new else "equal"), old-new


def analyze():
    totals, changes, controls, raw = [], [], [], []
    strata_rows = []
    by_reader = defaultdict(list)
    for study, stratum, cues, base, labels, meta in inputs():
        lists = {}
        for name, ids in base.items():
            require(ids == display(ids, cues, "original"), "Vote priority violated")
            lists[name] = ids
            for order in ("pair", "alternate"):
                lists[name+"_"+order] = display(ids, cues, order)
        if study == 2:
            lists["full_alternate"] = display(list(range(len(cues))), cues)[:10]
        for reader, judged in labels.items():
            phases = [p if grade == 2 else "-" for grade, p in judged]
            row = {arm: score(ids, phases, cues, meta["limits"]) for arm, ids in lists.items()}
            first = {arm: depth(ids, phases) for arm, ids in lists.items()}
            by_reader[study, reader].append((stratum, row, first))
            name = sorted(sampling.EXPECTED_FRAME)[stratum]
            direction = {"proxy_delete_to_keep": 1, "proxy_keep_to_delete": -1}.get(name)
            for method in ("V", DP):
                original, alternate = row[method], row[method+"_alternate"]
                strata_rows.append(dict(study=study, reader=reader, stratum=name, method=method, n=1,
                                        directional=int(direction is not None), aligned=int(direction == meta["old"]),
                                        original5=original["b5"], alternate5=alternate["b5"], original10=original["b10"],
                                        delayed=original["b10"]-original["b5"],
                                        gains=max(0, alternate["b5"]-original["b5"]),
                                        losses=max(0, original["b5"]-alternate["b5"])))
            if study != 2:
                continue
            v, f = lists["V_alternate"], lists["full_alternate"]
            matching = {f"same_set{k}": int(set(v[:k]) == set(f[:k])) for k in (2, 5, 10)}
            for k in (2, 3, 4, 5):
                matching[f"both{k}_different"] = int(row["V_alternate"][f"b{k}"] != row["full_alternate"][f"b{k}"])
            a, b = row["V_alternate"]["two5"], row["full_alternate"]["two5"]
            controls.append(dict(reader=reader, **matching, two5_only_v=a*(1-b), two5_only_full=b*(1-a)))
            alternative = proxy(cues, meta)
            for method, ids in lists.items():
                if method.endswith("_pair"):
                    continue
                top = ids[:5]
                actual = row[method]["b5"]
                other = int(depth(top, alternative) is not None)
                only_votes = int(depth([i for i in top if cues[i].vote], phases) is not None)
                raw.append(dict(reader=reader, method=method, human=actual, given_reference=other,
                                human_only=actual*(1-other), rule_only=other*(1-actual), votes_only=only_votes))

    official = json.loads((DRAFT/"v7_checks.json").read_bytes())
    main = []
    for (study, reader), data in by_reader.items():
        strata, rows, depths = zip(*data)
        n = len(data)
        require(n == (57 if study == 1 else 55), "Wrong denominator")
        keys = dict(study=study, reader=reader, n=n)
        known = official["display"][f"study{study}_{reader}"]["human"]["scores"]
        for arm in rows[0]:
            scores = {m: sum(r[arm][m] for r in rows) for m in rows[0][arm]}
            if not arm.endswith("_pair"):
                reference = known[arm.replace("_alternate", "_ends")]
                for metric in ("b5", "b10", "two5", "two10"):
                    check(scores[metric], reference[metric.replace("b", "both")])
            totals.append(dict(**keys, method=arm, **scores))
        for base in ("V", DP):
            new = base+"_alternate"
            for original in (base, base+"_pair"):
                results = [movement(d[original], d[new]) for d in depths]
                status, delta = zip(*results)
                ci = compare(delta, strata)
                counts = {key: status.count(key) for key in ("sooner", "equal", "later", "absent")}
                diffs = [r[new]["b5"]-r[original]["b5"] for r in rows]
                changes.append(dict(**keys, original=original, updated=new, **counts,
                                    net_positions=sum(delta), mean_saved=ci["delta"], low95=ci["low95"],
                                    high95=ci["high95"], gain5=diffs.count(1), loss5=diffs.count(-1),
                                    biggest_delay=max(0, -min(delta))))
        if study == 2:
            pairs = [(r["V"]["b5"], r[DP]["b5"]) for r in rows]
            win, lose = pairs.count((1, 0)), pairs.count((0, 1))
            ci = compare([a-b for a, b in pairs], strata)
            p = exact_direction_p(win, lose)
            check([win, lose, n-win-lose, p], official["validation"][reader]["primary"])
            check([ci[k] for k in ("delta", "low95", "high95")],
                  official["validation"][reader]["contrasts"]["V-D_votes"]["b5"])
            main.append(dict(**keys, both=pairs.count((1, 1)), only_V=win, only_D_votes=lose,
                             neither=pairs.count((0, 0)), p=p, **ci))

    def grouped(rows, fields):
        summed = {}
        for row in rows:
            out = summed.setdefault(tuple(row[k] for k in fields), {k: row[k] for k in fields})
            for k, v in row.items():
                if k not in fields:
                    out[k] = out.get(k, 0)+v
        return list(summed.values())
    return {"depth.csv": totals, "movement.csv": changes, "main.csv": main,
            "strata.csv": grouped(strata_rows, ["study", "reader", "stratum", "method"]),
            "selection.csv": grouped(controls, ["reader"]), "reference.csv": grouped(raw, ["reader", "method"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create only missing aggregate CSVs")
    args = parser.parse_args()
    for name, rows in analyze().items():
        export(OUT / name, csv_bytes(rows), args.write)
        print(f"Verified {name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
