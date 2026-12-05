"""M-0b: the scale curve and the G1b verdict (docs/orders/m0b-scale-order.md §1.5).
  python scripts/m0b_gate.py <root> [--name m1] [--out <dir>]
Reads <root>/<family>-n<N>-s<seed>/m0b.<name>.json of every instance under <root> (the files m0b_run.py methods writes) and writes
<out>/scale_curve.json, <out>/scale_curve.csv and <out>/g1b.json (default <out> = <root>), and prints the table.

headroom of an instance = BK - B*: the best assignment known (CP-SAT with 8 workers, hinted with the best of everything, and every
method's own result) minus the best valid result a baseline gives within its budget (0.1 s per run, one thread; the min-kill greedy
H, the swap search, PathFinder, random orders, CP-SAT with one worker are among them). G1b holds at a scale when the one-sided
95 % lower bound of the mean headroom over that scale's instances is above 0 and the mean is at least max(1 run, 1 % of the runs).
The bound is a bootstrap over the instances: 10,000 resamples with replacement, random.Random(20260925), the mean of each, the
sorted means' element 500 (5 %). With one or two instances the bound is the smallest value: the power at that scale is weak, and
the report says so."""
import csv
import json
import os
import random
import re
import sys

SEED = 20260925
DRAWS = 10000
METHODS = ["queue", "rand", "mk", "mrv", "mkw", "hrest", "swap", "pf", "colgen", "cp1", "cp8"]


def bootstrap_lower(values, draws=DRAWS, seed=SEED):
    """The 5 % element of the sorted bootstrap means of `values` (instances as units)."""
    rnd = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rnd.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return means[int(0.05 * draws)]


def verdict(headrooms, runs):
    """(passes, mean, lower bound, required mean) of G1b for one scale. headrooms, runs: one entry per instance."""
    n = len(headrooms)
    mean = sum(headrooms) / n
    need = max(1.0, 0.01 * (sum(runs) / n))
    lb = bootstrap_lower(headrooms)
    return bool(lb > 0 and mean >= need), mean, lb, need


def instance_row(path, name):
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    inst = os.path.basename(os.path.dirname(path))
    m = re.match(r"^(f\d+)-n(\d+)-s(\d+)$", inst)
    fam, scale, seed = (m.group(1), int(m.group(2)), int(m.group(3))) if m else (None, None, None)
    return r, {"instance": inst, "family": fam, "scale": scale, "seed": seed, "runs": r["runs"], "cands": r["cands"],
               "conflicts": r["conflicts"], "fill_rows": r["fill_rows"], "bk": r["bk"]["routed"], "bk_method": r["bk"]["method"],
               "proved": r["bk"]["proved_optimal"], "b_star": r["b_star"]["routed"], "b_star_method": r["b_star"]["method"],
               "headroom": r["headroom"], "h": r["h_best"], "headroom_h": r["bk"]["routed"] - r["h_best"],
               "budget_s": r["budget_s"], "bound": r["bk"]["bound"]}


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    root = a[0]
    rest = a[1:]
    name = "m1"
    out = root
    while rest:
        if rest[0] == "--name" and len(rest) > 1:
            name = rest[1]
            rest = rest[2:]
        elif rest[0] == "--out" and len(rest) > 1:
            out = rest[1]
            rest = rest[2:]
        else:
            sys.exit(__doc__)
    rows, curve, csv_rows = [], [], []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d, "m0b.%s.json" % name)
        if not os.path.isfile(p):
            continue
        r, row = instance_row(p, name)
        rows.append(row)
        meths = {}
        for mname in METHODS:
            m = r["methods"].get(mname)
            if not m or "routed" not in m:
                continue
            meths[mname] = {"routed": m["routed"], "cost": m["cost"], "valid": m["valid"], "wall": m["wall"],
                            "over_budget": m["over_budget"], "trace": m.get("trace"), "status": m.get("status")}
            csv_rows.append([row["instance"], row["family"], row["scale"], row["seed"], row["runs"], mname, m["routed"], m["valid"],
                             m["wall"], m["over_budget"], row["bk"], row["h"]])
        curve.append(dict(row, methods=meths))
    scales = sorted({r["scale"] for r in rows if r["scale"] is not None})
    g1b = {}
    print("%-6s %3s  %6s  %6s  %6s  %6s  %-8s  %-8s  %s" % ("scale", "n", "mean_h", "lower", "need", "H_gap", "proved", "verdict", "headroom per instance"))
    for s in scales:
        rs = [r for r in rows if r["scale"] == s]
        ok, mean, lb, need = verdict([r["headroom"] for r in rs], [r["runs"] for r in rs])
        h_gap = sum(r["headroom_h"] for r in rs) / len(rs)
        g1b[str(s)] = {"instances": len(rs), "mean_headroom": mean, "lower_bound": lb, "required_mean": need, "passes": ok,
                       "mean_gap_to_h": h_gap, "proved": sum(1 for r in rs if r["proved"]), "headroom": [r["headroom"] for r in rs],
                       "weak_power": len(rs) < 3}
        print("%-6d %3d  %6.2f  %6.2f  %6.2f  %6.2f  %2d/%-5d  %-8s  %s%s" % (
            s, len(rs), mean, lb, need, h_gap, g1b[str(s)]["proved"], len(rs), "PASS" if ok else "fail",
            " ".join(str(r["headroom"]) for r in rs), "  (fewer than 3 instances)" if len(rs) < 3 else ""))
    any_pass = any(v["passes"] for v in g1b.values())
    print("G1b: %s" % ("holds at scale %s -> M-2 may start" % ", ".join(k for k, v in g1b.items() if v["passes"]) if any_pass
                       else "holds at no scale -> M-2 is cancelled"))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "scale_curve.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"name": name, "instances": curve}, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    with open(os.path.join(out, "g1b.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"seed": SEED, "draws": DRAWS, "scales": g1b, "m2_may_start": any_pass}, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out, "scale_curve.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["instance", "family", "scale", "seed", "runs", "method", "routed", "valid", "wall_s", "over_budget", "bk", "h"])
        w.writerows(csv_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
