"""M-0a driver: the assignment baselines on a K-1 pool (docs/orders/m0a-baselines-order.md).
  python scripts/m0a_run.py methods <pool> <pairs> <name> [--repeat 3] [--orders 1000] [--seed 1]
      All five methods on the whole instance. Writes build/er/m0a.<name>.json (every number) and
      build/er/assigns.m0a-<name>.json (one assignment per method: {"c": candidate} in run order, the input of
      `python scripts/k1_run.py assign <pool> m0a-<name> build/er/assigns.m0a-<name>.json`).
  python scripts/m0a_run.py verify <pool> <name>
      Reads build/er/assign.m0a-<name>.jsonl (the kernel's real ingest and whole-document recheck of those
      assignments) and compares it with the methods' claims. Exits 1 on any difference.
  python scripts/m0a_run.py diag <pool> <pairs> <name>
      Why the optimum is what it is: hard run pairs (every candidate pair conflicts), the independence number of that
      run graph, the optimum with each run forced, the runs in some / in no optimum. -> build/er/m0a.<name>.diag.json
  python scripts/m0a_run.py subsets <pool> <pairs> <name> [--n-list 5,10,15,20,25] [--reps 20] [--seed 20260930]
      Random subsets of the runs at each size: the optimum, greedy in queue order, best of 100 random orders,
      PathFinder, the LP dive. -> build/er/m0a.<name>.json
  python scripts/m0a_run.py nest <pool_small> <pool_big>
      Every candidate of the small pool is in the big one with the same segments, score, fill data. Exits 1 if not.
  python scripts/m0a_run.py selftest
      Hand-built toy pools with known answers (no kernel, no files): the methods against them. Exits 1 on any miss.
Never overwrites an output file. Single thread; one solver at a time."""
import collections
import itertools
import json
import os
import random
import statistics
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "rl"))
import assign_methods as M  # noqa: E402

ER = os.path.join(REPO, "build", "er")


def opt_arg(rest, name, default, cast=int):
    if name not in rest:
        return default
    i = rest.index(name)
    if i + 1 >= len(rest):
        sys.exit(__doc__)
    v = cast(rest[i + 1])
    del rest[i:i + 2]
    return v


def out_path(name, suffix=""):
    p = os.path.join(ER, "m0a.%s%s.json" % (name, suffix))
    if os.path.exists(p):
        sys.exit("exists: %s. Keep it and pick another name." % p)
    return p


def timed(fn, repeat, key=lambda r: r):
    """Result of the first call, the wall seconds of every call, and whether every call gave the same answer
    (key(result) equal). The methods are deterministic; a False here is a defect, not noise."""
    walls, first, same = [], None, True
    for k in range(repeat):
        t0 = time.perf_counter()
        r = fn()
        walls.append(time.perf_counter() - t0)
        if k == 0:
            first = r
        elif key(r) != key(first):
            same = False
    return first, walls, same


def describe(inst, sol):
    d = inst.evaluate(sol)
    d["run_set"] = sorted(inst.run_of[c] for c in sol)
    d["candidates"] = sorted(sol, key=lambda c: inst.run_of[c])
    return d


def methods(pool, pairs, name, rest):
    repeat = opt_arg(rest, "--repeat", 3)
    n_orders = opt_arg(rest, "--orders", 1000)
    seed = opt_arg(rest, "--seed", 1)
    if rest:
        sys.exit(__doc__)
    dst = out_path(name)
    asg = os.path.join(ER, "assigns.m0a-%s.json" % name)
    if os.path.exists(asg):
        sys.exit("exists: %s" % asg)
    t0 = time.perf_counter()
    inst = M.load_instance(pool, pairs, ER)
    res = {"pool": pool, "pairs": pairs, "seed": seed,
           "instance": {"candidates": len(inst.ids), "runs": len(inst.runs), "conflict_pairs": inst.n_conflicts,
                        "fill_rows": len(inst.fill_rows), "tray_fill_max": inst.pool.get("tray_fill_max"),
                        "load_s": time.perf_counter() - t0},
           "methods": {}}
    assignments = {}

    def record(key, sol, walls, same, extra=None):
        d = describe(inst, sol)
        d["wall_s"] = walls
        d["repeats_same"] = same
        if extra:
            d.update(extra)
        res["methods"][key] = d
        assignments[key] = [{"c": c} for c in d["candidates"]]
        print("%-16s routed %2d  valid %s  cost %.1f  wall %s  repeats %s" % (
            key, d["routed"], d["valid"], d["cost"], ["%.3f" % w for w in walls], "same" if same else "DIFFER"))

    sol, walls, same = timed(lambda: M.greedy(inst, inst.runs), repeat)
    record("greedy_queue", sol, walls, same)

    def rnd():
        return M.random_orders(inst, n_orders, seed)

    sols, walls, same = timed(rnd, repeat)
    hist = collections.Counter(len(s) for s in sols)
    best = max(sols, key=lambda s: (len(s), -sum(inst.score[c] for c in s)))
    routed = [len(s) for s in sols]
    record("random_best", best, walls, same, {"orders": n_orders, "hist": sorted(hist.items()),
                                        "mean": statistics.mean(routed), "median": statistics.median(routed),
                                        "min": min(routed), "max": max(routed)})

    (sol, info), walls, same = timed(lambda: M.pathfinder(inst), repeat, key=lambda r: (r[0], r[1]))
    record("pathfinder", sol, walls, same, info)
    sweep = []
    for pf0, growth, gain in itertools.product((0.1, 0.5, 2.0), (1.1, 1.3, 1.6), (0.1, 0.2, 0.5)):
        s, i = M.pathfinder(inst, pf0=pf0, pf_growth=growth, hist_gain=gain)
        sweep.append({"pf0": pf0, "growth": growth, "gain": gain, "routed": len(s), "best_iteration": i["best_iteration"]})
    res["pathfinder_sweep"] = sweep
    print("pathfinder sweep: routed min %d max %d over %d settings" % (min(x["routed"] for x in sweep),
                                                                       max(x["routed"] for x in sweep), len(sweep)))

    (sol, info), walls, same = timed(lambda: M.cpsat(inst, time_limit=600.0), repeat, key=lambda r: r[0])
    record("cpsat", sol, walls, same, info)

    (sol, info), walls, same = timed(lambda: M.colgen(inst), repeat, key=lambda r: r[0])
    record("colgen", sol, walls, same, info)

    with open(dst, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(asg, "w", encoding="utf-8") as f:
        json.dump([assignments[k] for k in assignments], f)
    res["order"] = list(assignments)
    with open(os.path.join(ER, "m0a.%s.order.json" % name), "w", encoding="utf-8") as f:
        json.dump(list(assignments), f)
    print("wrote %s and %s" % (dst, asg))
    return 0


def verify(pool, name):
    with open(os.path.join(ER, "m0a.%s.json" % name), encoding="utf-8") as f:
        res = json.load(f)
    with open(os.path.join(ER, "m0a.%s.order.json" % name), encoding="utf-8") as f:
        order = json.load(f)
    rows = []
    with open(os.path.join(ER, "assign.m0a-%s.jsonl" % name), encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    bad = 0
    for row, key in zip(rows, order):
        m = res["methods"][key]
        acc = sum(1 for it in row["items"] if it["ok"])
        rc = sum(1 for x in row["recheck"] if x["ok"])
        good = (acc == m["routed"] and rc == m["routed"] and len(row["recheck"]) == m["routed"] and m["valid"]
                and m.get("repeats_same", True))
        bad += 0 if good else 1
        print("%-16s claimed %2d  kernel accepted %2d  recheck ok %2d of %2d  %s"
              % (key, m["routed"], acc, rc, len(row["recheck"]), "SAME" if good else "DIFF"))
    return 1 if bad or len(rows) != len(order) else 0


def nest(small, big):
    """Pools of one scene are nested: a candidate is (port pair, sequence, slot) and its geometry does not depend on
    k or lanes. Then the optimum can only grow along a chain of nested pools; anything else is a defect."""
    def load(n):
        with open(os.path.join(ER, "pool.%s.json" % n), encoding="utf-8") as f:
            p = json.load(f)
        return {(c["pair"], c["seq"], c["slot"]): c for c in p["cands"]}
    a, b = load(small), load(big)
    fields = ("segs", "S", "L", "B", "h", "fill")
    miss = [k for k in a if k not in b]
    diff = [k for k in a if k in b and any(a[k].get(f) != b[k].get(f) for f in fields)]
    print("nest %s (%d) in %s (%d): missing %d, differing %d" % (small, len(a), big, len(b), len(miss), len(diff)))
    return 1 if miss or diff else 0


def diag(pool, pairs, name):
    from ortools.sat.python import cp_model
    dst = out_path(name, ".diag")
    inst = M.load_instance(pool, pairs, ER)
    runs = inst.runs
    blocks = {}
    for r, s in itertools.combinations(runs, 2):
        n = sum(1 for a in inst.by_run[r] for b in inst.by_run[s] if b in inst.conf[a])
        tot = len(inst.by_run[r]) * len(inst.by_run[s])
        blocks[(r, s)] = (n, tot)
    hard = [k for k, (n, tot) in blocks.items() if n == tot]
    free = [k for k, (n, tot) in blocks.items() if n == 0]
    dens = sorted(n / tot for n, tot in blocks.values())

    def solve(force=None, edges=None):
        m = cp_model.CpModel()
        if edges is not None:
            y = {r: m.NewBoolVar("y%d" % r) for r in runs}
            for r, s in edges:
                m.AddBoolOr([y[r].Not(), y[s].Not()])
            m.Maximize(sum(y.values()))
        else:
            x = {c: m.NewBoolVar("x%d" % c) for c in inst.ids}
            for r in runs:
                m.Add(sum(x[c] for c in inst.by_run[r]) <= 1)
            for a in inst.ids:
                for b in inst.conf[a]:
                    if a < b:
                        m.AddBoolOr([x[a].Not(), x[b].Not()])
            for (j, tray, own, terms, cap, closed) in inst.fill_rows:
                if closed:
                    m.Add(x[j] == 0)
            if force is not None:
                m.Add(sum(x[c] for c in inst.by_run[force]) == 1)
            m.Maximize(sum(x.values()))
        s = cp_model.CpSolver()
        s.parameters.num_workers = 1
        s.parameters.random_seed = 1
        st = s.Solve(m)
        return int(round(s.ObjectiveValue())) if st == cp_model.OPTIMAL else None

    out = {"pool": pool, "runs": len(runs), "run_pairs": len(blocks), "hard_run_pairs": [list(k) for k in hard],
           "free_run_pairs": len(free), "density_quantiles": [dens[int(q * (len(dens) - 1))] for q in
                                                             (0, .1, .25, .5, .75, .9, 1)],
           "alpha_hard_graph": solve(edges=hard)}
    print("run pairs %d, hard %d, conflict-free %d, alpha(hard graph) %s" % (len(blocks), len(hard), len(free),
                                                                            out["alpha_hard_graph"]))
    # An optimum that ignores the fill rows is an upper bound; with fill rows the forced-run solve below is exact
    # only for the pair conflicts. The fill rows are pool dependent: the exact optimum is the cpsat method's.
    out["optimum_pairs_only"] = solve()
    out["forced_optimum"] = {str(r): solve(force=r) for r in runs}
    o = out["optimum_pairs_only"]
    out["in_some_optimum"] = [r for r in runs if out["forced_optimum"][str(r)] == o]
    out["in_no_optimum"] = [r for r in runs if out["forced_optimum"][str(r)] != o]
    print("optimum (pair conflicts) %s; runs in no optimum %s" % (o, out["in_no_optimum"]))
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return 0


def subsets(pool, pairs, name, rest):
    n_list = [int(x) for x in str(opt_arg(rest, "--n-list", "5,10,15,20,25", str)).split(",")]
    reps = opt_arg(rest, "--reps", 20)
    seed = opt_arg(rest, "--seed", 20260930)
    if rest:
        sys.exit(__doc__)
    dst = out_path(name)
    full = M.load_instance(pool, pairs, ER)
    rnd = random.Random(seed)
    rows = []
    for n in n_list:
        for rep in range(1 if n >= len(full.runs) else reps):
            runs = sorted(rnd.sample(full.runs, n)) if n < len(full.runs) else list(full.runs)
            inst = M.Instance(full.pool, full.pairs, runs)
            row = {"n": n, "rep": rep, "runs": runs, "cands": len(inst.ids), "conflicts": inst.n_conflicts}
            g = M.greedy(inst, inst.runs)
            row["greedy"] = len(g)
            rs = M.random_orders(inst, 100, seed)
            row["random_best"] = max(len(s) for s in rs)
            row["random_mean"] = statistics.mean(len(s) for s in rs)
            pf, _ = M.pathfinder(inst)
            row["pathfinder"] = len(pf)
            t0 = time.perf_counter()
            sol, info = M.cpsat(inst, time_limit=600.0, cost_pass=False)
            row["cpsat"] = len(sol)
            row["cpsat_status"] = info["pass1_count"]["status"]
            row["cpsat_wall"] = time.perf_counter() - t0
            cg, cgi = M.colgen(inst)
            row["colgen"] = len(cg)
            row["lp_bound"] = cgi["lp_bound"]
            rows.append(row)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump({"pool": pool, "seed": seed, "reps": reps, "rows": rows}, f, indent=1)
    print("n   inst  optimum  greedy  random-best(100)  pathfinder  colgen   gap(opt-greedy) mean  gap>0   "
          "cp-sat wall (max)  all OPTIMAL")
    for n in n_list:
        rs = [r for r in rows if r["n"] == n]
        gaps = [r["cpsat"] - r["greedy"] for r in rs]
        print("%2d  %4d  %7.2f  %6.2f  %16.2f  %10.2f  %6.2f   %18.2f  %2d/%-2d   %9.3f s        %s" % (
            n, len(rs), statistics.mean(r["cpsat"] for r in rs), statistics.mean(r["greedy"] for r in rs),
            statistics.mean(r["random_best"] for r in rs), statistics.mean(r["pathfinder"] for r in rs),
            statistics.mean(r["colgen"] for r in rs), statistics.mean(gaps), sum(1 for g in gaps if g > 0), len(rs),
            max(r["cpsat_wall"] for r in rs), all(r["cpsat_status"] == "OPTIMAL" for r in rs)))
    return 0


# -- selftest -----------------------------------------------------------------------------------------------------
def toy_pool(cands, ports, specs, eps=0.05):
    """cands: [(id, run, S, tray_or_None, holds)] with tray_or_None the corridor the run enters (checked by its own
    C-FILL) and holds the corridors its centreline samples at the step (what other runs count it in)."""
    out = []
    for (cid, run, score, own_tray, holds) in cands:
        own = [] if own_tray is None else [{"c": own_tray, "A": 1000.0, "closed": False}]
        out.append({"id": cid, "pair": run, "S": score, "L": score, "B": 1, "seq": 0, "slot": 0,
                    "fill": {"own": own, "mem": {"1.0": list(holds)}}})
    return {"cands": out, "pairs": [{"spec": ports[r]} for r in sorted(ports)],
            "specs": specs, "eps": eps, "trays": {"T": 1000}, "tray_fill_max": 0.4}


def toy_pairs(ids, conflicts):
    """The pair table of a pool whose conflicting pairs are `conflicts` (unordered): every other pair passes."""
    bad = {tuple(sorted(c)) for c in conflicts}
    return {(a, b): (tuple(sorted((a, b))) not in bad, 4, "" if tuple(sorted((a, b))) not in bad else "C-CLASH")
            for a in ids for b in ids if a != b}


def selftest():
    fails = []

    def check(cond, what):
        if not cond:
            fails.append(what)
        print("%-4s %s" % ("ok" if cond else "MISS", what))

    spec = {"area": 100.0, "ds": "1.0", "limit": 0.1}
    # 1. Pair conflicts only. Run 0's cheap candidate (0) blocks both candidates of run 1. Queue-order greedy takes
    #    it and routes 3 of 4 runs; the optimum takes candidate 1 and routes all 4.
    cands = [(0, 0, 1, None, []), (1, 0, 2, None, []), (2, 1, 1, None, []), (3, 1, 2, None, []),
             (4, 2, 1, None, []), (5, 2, 2, None, []), (6, 3, 1, None, []), (7, 3, 2, None, [])]
    pool = toy_pool(cands, {0: "s", 1: "s", 2: "s", 3: "s"}, {"s": spec})
    inst = M.Instance(pool, toy_pairs(range(8), [(0, 2), (0, 3)]))
    g = M.greedy(inst, inst.runs)
    check(len(g) == 3 and inst.evaluate(g)["valid"], "greedy in queue order routes 3 of 4 (the cheap candidate blocks run 1)")
    rs = M.random_orders(inst, 200, 1)
    check(max(len(x) for x in rs) == 4 and min(len(x) for x in rs) == 3, "random orders reach 4 and never fall under 3")
    sol, info = M.cpsat(inst)
    check(len(sol) == 4 and info["pass1_count"]["status"] == "OPTIMAL" and inst.independent(sol), "CP-SAT: optimum 4, proven, conflict-free")
    check(sum(inst.score[c] for c in sol) == 5, "CP-SAT second pass: the cheapest optimum costs 2+1+1+1 = 5")
    pf, _ = M.pathfinder(inst)
    check(len(pf) == 4 and inst.evaluate(pf)["valid"], "PathFinder negotiates run 0 off the blocking candidate: 4")
    pf, _ = M.pathfinder(inst, hist_gain=0.0)
    check(len(pf) == 4, "PathFinder with present congestion only (no history) still gets 4")
    pf, _ = M.pathfinder(inst, pf0=0.0)
    check(len(pf) == 4, "PathFinder with history only (no present congestion) still gets 4")
    cg, cgi = M.colgen(inst)
    check(len(cg) == 4 and cgi["lp_bound"] >= 4 - 1e-9, "column generation: LP bound >= 4, dive finds 4")
    # 2. C-FILL. Two runs of area 100 in a tray of 1000 mm2 with edge 0.1 + 0.05 hold one each (0.10) but not both
    #    (0.20). Run 0 has a candidate that avoids the tray.
    cands = [(0, 0, 1, "T", ["T"]), (1, 0, 5, None, []), (2, 1, 1, "T", ["T"])]
    pool = toy_pool(cands, {0: "s", 1: "s"}, {"s": spec})
    inst = M.Instance(pool, toy_pairs(range(3), []))
    check(len(inst.fill_rows) == 2, "fill rows: one per (candidate, own tray) that can bind")
    g = M.greedy(inst, inst.runs)
    check(len(g) == 1, "greedy: the second run cannot share the tray (C-FILL 0.20 > 0.15)")
    sol, info = M.cpsat(inst)
    check(len(sol) == 2 and sorted(sol) == [1, 2] and inst.evaluate(sol)["valid"], "CP-SAT: candidate 1 avoids the tray, both routed")
    pf, _ = M.pathfinder(inst)
    check(inst.evaluate(pf)["valid"], "PathFinder's answer is legal under C-FILL")
    cg, _ = M.colgen(inst)
    check(inst.evaluate(cg)["valid"], "the LP dive's answer is legal under C-FILL")
    # 3. Recheck asymmetry (K-1 section 10.3). Run 1's centreline samples the tray (mem) but it does not check it
    #    (no own tray), so sequential acceptance takes both and the whole-document recheck fails run 0.
    cands = [(0, 0, 1, "T", ["T"]), (1, 1, 1, None, ["T"])]
    pool = toy_pool(cands, {0: "s", 1: "s"}, {"s": spec})
    inst = M.Instance(pool, toy_pairs(range(2), []))
    check(inst.sur.check(1, [0])[0] and not inst.recheck_ok([0, 1])[0], "accept(1 | 0) passes, recheck(0 | {0, 1}) fails")
    g = M.greedy(inst, inst.runs)
    check(g == [1] and inst.evaluate(g)["valid"], "the legalizer drops the failing run: one left, legal")
    sol, _ = M.cpsat(inst)
    check(len(sol) == 1 and inst.evaluate(sol)["valid"], "CP-SAT never picks the pair the recheck rejects")
    print("selftest: %d misses" % len(fails))
    return 1 if fails else 0


def main():
    a = sys.argv[1:]
    if a == ["selftest"]:
        return selftest()
    if len(a) < 3:
        sys.exit(__doc__)
    cmd = a[0]
    if cmd == "methods" and len(a) >= 4:
        return methods(a[1], a[2], a[3], a[4:])
    if cmd == "verify" and len(a) == 3:
        return verify(a[1], a[2])
    if cmd == "nest" and len(a) == 3:
        return nest(a[1], a[2])
    if cmd == "diag" and len(a) == 4:
        return diag(a[1], a[2], a[3])
    if cmd == "subsets" and len(a) >= 4:
        return subsets(a[1], a[2], a[3], a[4:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
