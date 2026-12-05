"""M-3f headroom measurement (docs/orders/m3f-scale-order.md section 4; measurement tool, no tests).
B2 and B4 (frozen rl/data/m3e/config.json) on the 1000-run design cell f5-n1000-s20, seeds 1 2 3, each run once to CPU time T (default 500 s)
with the harness of scripts/m3e_pot.py (clock-free in iterations, cut at the CPU seconds the iterations used). The start solution (mk) is
kept in build/m3f-es. Writes build/m3f-es/<name>.json; `report` prints the section 4 values from it.
  python scripts/m3f_headroom.py run <name> [--T 500] [--workers 3] [--arms B2 B4] [--seeds 1 2 3]
  python scripts/m3f_headroom.py report <name>"""
import concurrent.futures as cf
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m3e_pot as P

ROOT, CELL = "build/m3f", "f5-n1000-s20"
OUT = os.path.join(P.REPO, "build", "m3f-es")
CHECK = (10, 25, 50, 100, 200, 500)


def load():
    """(inst, prep, start) of the cell into m3e_pot's process cache, the start solution kept in build/m3f-es."""
    import as1
    import assign_lns as L
    import assign_scale as S
    key = (ROOT, CELL)
    if key not in P._CACHE:
        inst, _, _ = as1.load_cell(os.path.join(P.REPO, ROOT) if not os.path.isabs(ROOT) else ROOT, CELL)
        prep = L.prepare(inst)
        p = os.path.join(OUT, "start-%s.json" % CELL)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                start = json.load(f)
        else:
            t0 = time.perf_counter()
            start, _ = S.min_kill(inst, "mk")
            os.makedirs(OUT, exist_ok=True)
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(list(start), f)
            os.replace(p + ".tmp", p)
            print("start solution %d runs in %.1f s" % (len(start), time.perf_counter() - t0), flush=True)
        P._CACHE.clear()
        P._CACHE[key] = (inst, prep, start)
    return P._CACHE[key]


def run_arm(arm, seed, T):
    load()
    w = None if arm == "B2" else [0.0, 0.0, 1.0, 0.0, 0.0]
    r = P.run_one(ROOT, CELL, w, 4.0, seed, T)
    r["arm"] = arm
    return r


def at(curve, t):
    return P.routed_at(curve, t)


def cmd_run(a):
    name = a[0]
    rest = list(a[1:])
    T = P.opt(rest, "--T", 500.0, float)
    workers = P.opt(rest, "--workers", 3)
    arms, seeds = ["B2", "B4"], [1, 2, 3]
    if "--arms" in rest:
        i = rest.index("--arms")
        arms = rest[i + 1:i + 3] if rest[i + 2:i + 3] and rest[i + 2] in ("B2", "B4") else rest[i + 1:i + 2]
        del rest[i:i + 1 + len(arms)]
    if "--seeds" in rest:
        i = rest.index("--seeds")
        seeds = [int(x) for x in rest[i + 1:]]
        del rest[i:]
    final = os.path.join(OUT, name + ".json")
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    jobs = [(arm, seed, T) for arm in arms for seed in seeds]
    t0 = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(run_arm, *zip(*jobs)))
    os.makedirs(OUT, exist_ok=True)
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"name": name, "cell": CELL, "T": T, "runs": runs}, f, sort_keys=True)
        f.write("\n")
    print("%s: %.0f s wall" % (name, time.perf_counter() - t0), flush=True)
    return cmd_report([name])


def cmd_report(a):
    with open(os.path.join(OUT, a[0] + ".json"), encoding="utf-8") as f:
        d = json.load(f)
    by = {}
    for r in d["runs"]:
        by.setdefault(r["arm"], []).append(r)
    stats = {}
    for arm in sorted(by):
        rs = by[arm]
        row = []
        for t in CHECK:
            v = [at(r["curve"], t) for r in rs if r["curve"] and r["curve"][-1][0] >= t]
            row.append("T%d %.2f" % (t, st.mean(v)) if v else "T%d -" % t)
        print("%s  start %d  its %.0f  %s" % (arm, rs[0]["start"], st.mean(r["iters"] for r in rs), "  ".join(row)))
        lo = [at(r["curve"], 100) for r in rs]
        hi = [at(r["curve"], 500) for r in rs if r["curve"][-1][0] >= 500]
        if hi and len(hi) == len(lo):
            stats[arm] = (st.mean(h - l for h, l in zip(hi, lo)), st.mean(lo))
            print("    per seed @100 %s  @500 %s" % (lo, hi))
    for arm, (h, lo) in stats.items():
        print("H%s = %+.2f" % (arm[1], h))
    if "B2" in stats and "B4" in stats:
        print("B4 - B2 @100: %+.2f" % (stats["B4"][1] - stats["B2"][1]))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "report"):
        sys.exit(__doc__)
    sys.exit({"run": cmd_run, "report": cmd_report}[sys.argv[1]](sys.argv[2:]))
