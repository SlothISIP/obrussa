"""The waste candidates of a ship pool, measured (docs/orders/s1b-w1-order.md).
  python scripts/s1b_waste.py <ship> <pool-tag> [--spec-slope 0.02]
Reads build/ship/<ship>/pool.<pool-tag>.json and the scene file; no kernel call. For every candidate of a waste run pair:
  - legs, length, and whether each leg falls (a level leg at least the spec's fall and at most tan 5 degrees, a vertical leg down);
  - the largest fall of a level leg (a rack must be at least that plus 40 mm deep, P-1d) against the depth of the rack it rides;
  - the margin of its vertices to the faces of the waste rack that holds them in plan, and how many vertices leave less than the
    pipe's radius: the pipe's centre is 20 mm inside the rack (P-1d's margin), so its outer surface can stand 25 mm out of an
    OD 90 pipe's rack. The verifier does not look at that; the number is here to be quoted as a limit.
Per pair: how many candidates there are. Totals: the share of waste pairs the planner could not grade is the pairs with no
candidate (the pool names them PN_WASTE_SLOPE), taken from the pool's own pair entries.
Exit 1 if a leg does not fall."""
import json
import math
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench", "ship"))
import ship_run  # noqa: E402

TAN5 = math.tan(math.radians(5.0))


def main():
    a = sys.argv[1:]
    need = 0.02
    if "--spec-slope" in a:
        i = a.index("--spec-slope")
        need = float(a[i + 1])
        del a[i:i + 2]
    if len(a) != 2:
        sys.exit(__doc__)
    ship, tag = a
    d = os.path.join(ship_run.SHIP, ship)
    with open(os.path.join(d, "pool.%s.json" % tag), encoding="utf-8") as f:
        pool = json.load(f)
    with open(os.path.join(d, ship + ".scene.json"), encoding="utf-8") as f:
        scene = json.load(f)
    sidecar = ship_run.load_sidecar(ship)
    od = {s["name"]: s["od_mm"] for s in scene["specs"]}
    radius = od["WW"] / 2
    racks = [b for b in scene["boxes"] if b.get("tray") and b.get("net") == "waste"]
    waste = {i for i, e in enumerate(sidecar) if e["tag"].startswith("WW")}
    pairs = {e["pair"]: e for e in pool["pairs"]}
    ungraded = [sidecar[i]["tag"] for i in sorted(waste) if pairs[i].get("n_ok", 0) == 0]
    print("waste run pairs %d, without a candidate %d %s" % (len(waste), len(ungraded), ungraded))
    n_bad = n_leg = n_cand = n_vert = n_tight = 0
    worst_fall, worst_need_over = 0.0, 0.0
    margins = []
    per_pair = Counter()
    for c in pool["cands"]:
        if c["pair"] not in waste:
            continue
        n_cand += 1
        per_pair[sidecar[c["pair"]]["tag"]] += 1
        for s in c["segs"]:
            n_leg += 1
            dv = [s["b"][k] - s["a"][k] for k in range(3)]
            h = math.hypot(dv[0], dv[1])
            if h < 1e-6:
                bad = not dv[2] < 0
            else:
                slope = -dv[2] / h
                bad = slope < need - 1e-9 or slope > TAN5 + 1e-9
                worst_fall = max(worst_fall, -dv[2])
            if bad:
                n_bad += 1
                print("  NO FALL: candidate %s leg %s -> %s" % (c["id"], s["a"], s["b"]))
        pts = [c["segs"][0]["a"]] + [s["b"] for s in c["segs"]]
        for p in pts[1:-1]:
            # the rack whose plan footprint holds the vertex and whose z range does too (a vertex in a drop or a stack)
            best = None
            for r in racks:
                if all(r["at"][k] - 1e-6 <= p[k] <= r["at"][k] + r["size"][k] + 1e-6 for k in range(3)):
                    m = min(p[2] - r["at"][2], r["at"][2] + r["size"][2] - p[2])
                    best = m if best is None else max(best, m)
            if best is None:
                continue
            n_vert += 1
            margins.append(best)
            if best < radius - 1e-6:
                n_tight += 1
    print("waste candidates %d (per pair %s), legs %d, legs that do not fall %d" % (
        n_cand, dict(sorted(per_pair.items())), n_leg, n_bad))
    deepest = max((r["size"][2] for r in racks if r["name"].startswith("WC_")), default=0.0)
    print("largest fall of a level leg %.0f mm; a rack needs fall + 40 = %.0f mm, the collectors are %.0f deep" % (
        worst_fall, worst_fall + 40, deepest))
    if margins:
        print("vertices inside a waste rack %d, smallest margin to a rack face %.1f mm, vertices with less than the pipe radius "
              "(%.0f mm) %d" % (n_vert, min(margins), radius, n_tight))
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
