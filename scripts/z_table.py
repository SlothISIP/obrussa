"""Z-D table A (docs/demo-table.md; measurement/report tool, no tests): the per-scale baseline table of M-0b, read from build/m0b/scale_curve.csv
(written by scripts/m0b_gate.py from the official m0b.m1.json of every cell). One row per scale, the mean routed count over the instances of the
scale for each method, the budget flags, and the best known (BK) with the gap of every method. Prints markdown.
  python scripts/z_table.py [build/m0b/scale_curve.csv]"""
import collections
import csv
import statistics as st
import sys

COLS = [("queue", "Greedy (queue order)"), ("rand", "Random order"), ("H", "H (fewest kills)"), ("pf", "PathFinder"),
        ("colgen", "Column generation"), ("swap", "swap"), ("cp1", "CP-SAT 1 thread"), ("bk", "BK")]


def main(path):
    sys.stdout.reconfigure(encoding="utf-8")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    meta = {}
    for r in rows:
        sc = int(r["scale"])
        by[sc][r["method"]][r["instance"]] = (int(r["routed"]), r["over_budget"] == "True", r["valid"] == "True")
        meta[(sc, r["instance"])] = (int(r["bk"]), int(r["h"]), int(r["runs"]))
    print("| Runs | Cells | " + " | ".join(n for _, n in COLS) + " | Over budget | Invalid |")
    print("|---|---|" + "---|" * (len(COLS) + 2))
    for sc in sorted(by):
        insts = sorted({i for m in by[sc].values() for i in m})
        bk = st.mean(meta[(sc, i)][0] for i in insts)
        cells = []
        for key, _ in COLS:
            if key == "bk":
                cells.append("**%.2f**" % bk)
            elif key == "H":
                v = st.mean(meta[(sc, i)][1] for i in insts)
                cells.append("%.2f (%.1f %%)" % (v, 100 * (bk - v) / bk))
            else:
                d = by[sc].get(key)
                if not d:
                    cells.append("—")
                    continue
                v = st.mean(x[0] for x in d.values())
                cells.append("%.2f (%.1f %%)%s" % (v, 100 * (bk - v) / bk, "" if len(d) == len(insts) else " [%d/%d cells]" % (len(d), len(insts))))
        over = sum(x[1] for k, m in by[sc].items() if k != "cp8" for x in m.values())
        bad = sum(not x[2] for m in by[sc].values() for x in m.values())
        print("| %d | %d | %s | %d | %d |" % (sc, len(insts), " | ".join(cells), over, bad))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build/m0b/scale_curve.csv")
