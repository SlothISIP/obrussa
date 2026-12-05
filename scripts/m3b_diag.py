"""M-3b diagnostics (docs/m3b-prep.md; not an order, no test): why does a neighbourhood selector have so little room?

Reads spent cells only (fit, dev seeds 9 and 10); never a sealed cell. Same LNS as rl/assign_lns.py (called, not copied).

  python scripts/m3b_diag.py anatomy OUT.jsonl STATE_DIR ROOT:CELL [ROOT:CELL ...] --k 60 --seeds 1,2 [--budget-per-run 0.1]
      plain rand-k LNS with one record per iteration (time, sub-solve wall, gain, freed unrouted runs, candidates in the
      sub-model, connected components of its conflict graph, status) and the final picks saved as STATE_DIR/<cell>.s<seed>.json
  python scripts/m3b_diag.py sweep OUT.jsonl STATE_JSON ROOT:CELL [--radius 1] [--det 20] [--wall 30]
      from a saved final state, for every unrouted run u the exact re-solve of the ball around u (u, the runs of the picks that
      conflict with u's candidates; radius 2 adds the runs whose picks conflict with those): gain, size, time
"""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rl"))
sys.path.insert(0, HERE)
import as1  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_scale as S  # noqa: E402


def components(inst, free, fixed_set):
    """Connected components (by conflict edges and same-run) of the candidates of the freed runs that no fixed pick blocks.
    C-FILL rows are not followed, so this is a lower bound of the real coupling."""
    cand = [c for r in sorted(free) for c in inst.by_run[r] if inst.conf[c].isdisjoint(fixed_set)]
    cs = set(cand)
    parent = {c: c for c in cand}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for r in free:
        lst = [c for c in inst.by_run[r] if c in cs]
        for c in lst[1:]:
            union(lst[0], c)
    for a in cand:
        for b in inst.conf[a] & cs:
            union(a, b)
    sizes = {}
    for c in cand:
        sizes[find(c)] = sizes.get(find(c), 0) + 1
    return len(cand), len(sizes), (max(sizes.values()) if sizes else 0)


def coverage(inst, cur, free):
    """Cheap predictors of a hit: for the unrouted runs u in `free`, can some candidate of u be placed if the picks of the freed
    runs are taken out ("cov": every pick that blocks it is a freed run's), how few picks block u's best candidate ("u1": <= 1,
    "u2": <= 2 blockers), and how many freed routed runs block some candidate of a freed unrouted run ("blk_in"). C-FILL ignored."""
    cs = set(cur)
    pick_run = {c: inst.run_of[c] for c in cur}
    routed = set(pick_run.values())
    cov = u1 = u2 = 0
    blockers_in = set()
    for u in free:
        if u in routed:
            continue
        best = None
        covered = False
        for c in inst.by_run[u]:
            bl = inst.conf[c] & cs
            n = len(bl)
            if best is None or n < best:
                best = n
            if all(pick_run[b] in free for b in bl):
                covered = True
            for b in bl:
                if pick_run[b] in free:
                    blockers_in.add(pick_run[b])
        cov += covered
        if best is not None:
            u1 += best <= 1
            u2 += best <= 2
    return {"cov": cov, "u1": u1, "u2": u2, "blk_in": len(blockers_in)}


def anatomy_run(inst, prep, budget, k, seed, sub_det=2.0, sub_wall=20.0):
    rng = random.Random(seed)
    start, _ = S.min_kill(inst, "mk")
    cur = list(inst.legalize(list(start)))
    n_start = len(cur)
    n_all = len(inst.runs)
    t0 = time.perf_counter()
    recs = []
    it = 0
    aside = 0.0                            # time spent on the instrumentation, not charged to the search
    while len(cur) < n_all:
        left = budget - (time.perf_counter() - t0 - aside)
        if left <= 0:
            break
        free = L.neighbourhood(inst, cur, "rand", k, rng, it)
        routed = set(inst.run_of[c] for c in cur)
        n_unr = sum(1 for r in free if r not in routed)
        fixed = set(c for c in cur if inst.run_of[c] not in free)
        ta = time.perf_counter()
        ncand, ncomp, maxcomp = components(inst, free, fixed)
        feat = coverage(inst, cur, free)
        aside += time.perf_counter() - ta
        ts = time.perf_counter() - t0 - aside
        new, name, nc2, det, cut = L.subsolve(inst, prep, cur, free, sub_det, min(sub_wall, max(0.3, left)), seed * 1000003 + it)
        dt = time.perf_counter() - t0 - aside - ts
        g = 0
        if not cut and new is not None and len(new) - len(cur) >= 0:
            g = len(new) - len(cur)
            cur = new
        recs.append({"it": it, "t": round(ts, 4), "dt": round(dt, 4), "gain": g, "n_unr": n_unr, "ncand": ncand,
                     "ncomp": ncomp, "maxcomp": maxcomp, "det": round(det, 4), "status": name, "cut": bool(cut),
                     "routed": len(cur), "free": sorted(free), **feat})
        it += 1
    sol = inst.legalize(cur)
    return sol, recs, n_start


def ball(inst, cur, u, radius):
    """u and, for `radius` steps, the runs of the picks that conflict with the candidates of the runs reached so far."""
    pick_run = {c: inst.run_of[c] for c in cur}
    cs = set(cur)
    free = {u}
    frontier = {u}
    for _ in range(radius):
        nxt = set()
        for r in frontier:
            for c in inst.by_run[r]:
                for b in inst.conf[c] & cs:
                    nxt.add(pick_run[b])
        free |= nxt
        frontier = nxt
    return free


def cmd_anatomy(a):
    out, state_dir, rest = a[0], a[1], a[2:]

    def opt(name, default):
        if name in rest:
            i = rest.index(name)
            v = rest[i + 1]
            del rest[i:i + 2]
            return v
        return default
    k = int(opt("--k", "60"))
    seeds = [int(x) for x in opt("--seeds", "1").split(",")]
    per_run = float(opt("--budget-per-run", "0.1"))
    cells = [x.rsplit(":", 1) for x in rest]
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    os.makedirs(state_dir, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for root, cell in cells:
            inst, pool, tab = as1.load_cell(root, cell)
            n = len(inst.runs)
            prep = L.prepare(inst)
            for seed in seeds:
                sol, recs, n_start = anatomy_run(inst, prep, per_run * n, k, seed)
                ev = inst.evaluate(sol)
                with open(os.path.join(state_dir, "%s.s%d.json" % (cell, seed)), "w", encoding="utf-8") as g:
                    json.dump({"cell": cell, "root": root, "seed": seed, "k": k, "picks": sorted(sol)}, g)
                f.write(json.dumps({"cell": cell, "root": root, "runs": n, "seed": seed, "k": k, "start": n_start,
                                    "routed": ev["routed"], "valid": ev["valid"], "iters": recs}, sort_keys=True) + "\n")
                f.flush()
                gains = sum(r["gain"] for r in recs)
                print("%-14s seed %d routed %4d (start %4d, +%3d) iters %5d" % (cell, seed, ev["routed"], n_start, gains, len(recs)), flush=True)
    return 0


def cmd_sweep(a):
    out, state_json, spec = a[0], a[1], a[2]
    rest = a[3:]

    def opt(name, default):
        if name in rest:
            i = rest.index(name)
            v = rest[i + 1]
            del rest[i:i + 2]
            return v
        return default
    radius = int(opt("--radius", "1"))
    det = float(opt("--det", "20"))
    wall = float(opt("--wall", "30"))
    root, cell = spec.rsplit(":", 1)
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    inst, pool, tab = as1.load_cell(root, cell)
    prep = L.prepare(inst)
    st = json.load(open(state_json, encoding="utf-8"))
    cur = list(st["picks"])
    routed = set(inst.run_of[c] for c in cur)
    unr = [r for r in inst.runs if r not in routed]
    print("%s: %d routed, %d unrouted" % (cell, len(cur), len(unr)), flush=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for u in unr:
            free = ball(inst, cur, u, radius)
            t1 = time.perf_counter()
            new, name, ncand, dtm, cut = L.subsolve(inst, prep, cur, free, det, wall, 7)
            dt = time.perf_counter() - t1
            g = (len(new) - len(cur)) if (new is not None and not cut) else None
            f.write(json.dumps({"cell": cell, "u": u, "radius": radius, "n_free": len(free), "ncand": ncand, "gain": g,
                                "status": name, "cut": bool(cut), "dt": round(dt, 4)}, sort_keys=True) + "\n")
            f.flush()
    return 0


def main():
    a = sys.argv[1:]
    if len(a) < 3 or a[0] not in ("anatomy", "sweep"):
        sys.exit(__doc__)
    return cmd_anatomy(a[1:]) if a[0] == "anatomy" else cmd_sweep(a[1:])


if __name__ == "__main__":
    sys.exit(main())
