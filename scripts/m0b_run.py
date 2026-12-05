"""M-0b driver: the assignment baselines on a ship's near-table instance (docs/orders/m0b-scale-order.md).
  python scripts/m0b_run.py methods <ship> <pool-tag> <tab-tag> <name> [--budget-per-run 0.1] [--bk-time T] [--seed 1]
        [--colgen-max-runs 60] [--verify K] [--skip-bk]
  python scripts/m0b_run.py headroom <report.json>...      per-instance headroom lines (BK - best same-budget baseline)
  python scripts/m0b_run.py verify <ship> <pool-tag> <tab-tag> <name> [--random K] [--seed 1]
        the kernel's AssignCheck on the BK and B* assignments of m0b.<name>.json (and K random ones) -> m0b.<name>.verify.json
Works in build/ship/<ship>/ (or $SHIP_ROOT/<ship>/); writes m0b.<name>.json there and never overwrites.
One thread, one method at a time (the budgets are wall seconds: run it on an idle machine). Every method is given the same
budget b = budget_per_run * runs seconds, its own preprocessing included (the instance is already loaded: the load, the
pool and the table are separate columns). Methods: queue, rand (best of random orders), mk / mrv / mkw (the three min-kill
variants H), hrest (min-kill restarts), swap (iterated (1,2)-swap search from the best H), pf (PathFinder), colgen (only up to
--colgen-max-runs runs: it has no time cut), cp1 (CP-SAT, one worker, hinted with the best H). B* is the best valid result of
these within budget. BK: CP-SAT with 8 workers for --bk-time seconds (default 0.5 s per run, at least 60), hinted with the best of all,
then the best of everything. headroom = BK - B*. --verify K sends the BK and B* assignments and K random ones to the kernel's
AssignCheck and compares the kernel's verdicts with the sparse surrogate's (0 disagreements is what the sparse table has to give)."""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import ship_run  # noqa: E402
import assign_methods as M  # noqa: E402
import assign_scale as S  # noqa: E402
import assign_sparse  # noqa: E402

METHODS = ["queue", "rand", "mk", "mrv", "mkw", "hrest", "swap", "pf", "colgen", "cp1"]


def degree_stats(inst):
    deg = sorted(len(inst.conf[c]) for c in inst.ids)
    n = len(deg)
    return {"min": deg[0], "median": deg[n // 2], "max": deg[-1], "mean": round(sum(deg) / n, 2)}


def run_methods(inst, b, seed, bk_time, colgen_max, skip_bk):
    out = {}
    walls = {}

    def record(name, sol, info, wall, extra=None):
        ev = inst.evaluate(sol)
        row = {"routed": ev["routed"], "cost": round(ev["cost"], 3), "valid": ev["valid"], "wall": round(wall, 3),
               "over_budget": wall > 1.25 * b, "work": info.get("work"), "sol": sorted(sol)}
        if extra:
            row.update(extra)
        out[name] = row
        print("  %-7s routed %4d cost %12.1f valid %s wall %8.2f s%s %s" % (
            name, row["routed"], row["cost"], row["valid"], wall, "  OVER BUDGET" if row["over_budget"] else "",
            json.dumps(info.get("work") or {}, sort_keys=True)), flush=True)

    t0 = time.perf_counter()
    sol, info = S.queue_greedy(inst)
    record("queue", sol, info, time.perf_counter() - t0)

    t0 = time.perf_counter()
    best, work, k, trace = [], {"orders": 0, "accepts": 0}, 0, []
    while True:
        s, i = S.random_orders(inst, 10, seed * 1000 + k)
        k += 1
        work["orders"] += 10
        work["accepts"] += i["work"].get("accepts", 0)
        if len(s) > len(best):
            best = s
            trace.append([round(time.perf_counter() - t0, 3), len(best)])
        if time.perf_counter() - t0 >= b:
            break
    record("rand", best, {"work": work}, time.perf_counter() - t0, {"trace": trace})

    h = {}
    for v in ("mk", "mrv", "mkw"):
        t0 = time.perf_counter()
        sol, info = S.min_kill(inst, v)
        walls[v] = time.perf_counter() - t0
        h[v] = sol
        record(v, sol, info, walls[v])
    start_name = max(("mk", "mrv", "mkw"), key=lambda v: (out[v]["routed"] if out[v]["valid"] else -1, -walls[v]))
    start = h[start_name]

    t0 = time.perf_counter()
    best, work, k, trace = [], {"edges": 0, "accepts": 0, "restarts": 0}, 0, []
    while True:
        s, i = S.h_restarts(inst, 5, seed * 1000 + k)
        k += 1
        work["restarts"] += 5
        work["edges"] += i["work"]["edges"]
        if len(s) > len(best):
            best = s
            trace.append([round(time.perf_counter() - t0, 3), len(best)])
        if time.perf_counter() - t0 >= b:
            break
    record("hrest", best, {"work": work}, time.perf_counter() - t0, {"trace": trace})

    t0 = time.perf_counter()
    deadline = t0 + max(0.0, b - walls[start_name])
    cur, work, k = start, {"edges": 0, "swaps": 0, "iters": 0, "perturb": 0}, 0
    trace = [[round(walls[start_name], 3), len(start)]]
    while time.perf_counter() < deadline:
        cur, i = S.swap_search(inst, cur, 50, seed * 1000 + k, deadline)
        k += 1
        for key in work:
            work[key] += i["work"][key]
        if len(cur) > trace[-1][1]:
            trace.append([round(time.perf_counter() - t0 + walls[start_name], 3), len(cur)])
    record("swap", cur, {"work": work}, time.perf_counter() - t0 + walls[start_name], {"start": start_name, "trace": trace})

    t0 = time.perf_counter()
    sol, info = S.pathfinder(inst, iters=100, deadline=t0 + b)
    record("pf", sol, info, time.perf_counter() - t0, {"iterations": info["iterations"]})

    if len(inst.runs) <= colgen_max:
        t0 = time.perf_counter()
        sol, info = M.colgen(inst)
        record("colgen", sol, {"work": {"pricing_iterations": info["pricing_iterations"], "cliques": info["cliques"]}},
               time.perf_counter() - t0, {"lp_bound": round(info["lp_bound"], 4)})
    else:
        out["colgen"] = {"skipped": "no time cut; runs %d > %d" % (len(inst.runs), colgen_max)}
        print("  colgen  skipped (no time cut, %d runs)" % len(inst.runs), flush=True)

    t0 = time.perf_counter()
    sol, info = S.cpsat(inst, b, workers=1, seed=seed, hint=h[start_name])
    record("cp1", sol, {"work": info["work"]}, time.perf_counter() - t0,
           {"status": info["status"], "bound": info["bound"], "trace": info["trace"]})

    ok = [n for n in METHODS if n in out and "routed" in out[n] and out[n]["valid"] and not out[n]["over_budget"]]
    bstar_name = max(ok, key=lambda n: (out[n]["routed"], -out[n]["cost"]))
    res = {"methods": out, "b_star": {"method": bstar_name, "routed": out[bstar_name]["routed"], "cost": out[bstar_name]["cost"]},
           "h_best": max(out[v]["routed"] for v in ("mk", "mrv", "mkw"))}
    allbest = max((n for n in out if "routed" in out[n] and out[n]["valid"]), key=lambda n: (out[n]["routed"], -out[n]["cost"]))
    if not skip_bk:
        t0 = time.perf_counter()
        sol, info = S.cpsat(inst, bk_time, workers=8, seed=seed, hint=out[allbest]["sol"])
        record("cp8", sol, {"work": info["work"]}, time.perf_counter() - t0,
               {"status": info["status"], "bound": info["bound"], "trace": info["trace"]})
        names = [n for n in out if "routed" in out[n] and out[n]["valid"]]
        allbest = max(names, key=lambda n: (out[n]["routed"], -out[n]["cost"]))
    bk = out[allbest]
    proved = (not skip_bk) and out["cp8"]["status"] == "OPTIMAL" or out["cp1"]["status"] == "OPTIMAL"
    res["bk"] = {"method": allbest, "routed": bk["routed"], "cost": bk["cost"], "proved_optimal": bool(proved),
                 "bound": min([x["bound"] for x in (out.get("cp8"), out.get("cp1")) if x and x.get("bound") is not None] or [None])}
    res["headroom"] = res["bk"]["routed"] - res["b_star"]["routed"]
    return res


def verify(ship, pool_f, pool, inst, res, k, seed):
    """BK, B* and k random assignments through the kernel's AssignCheck; the kernel's verdicts against the sparse surrogate's."""
    import p1c_prove as base
    d = os.path.join(ship_run.SHIP, ship)
    g_of_pair = ship_run.pair_groups(ship)

    def item(c):
        return {"c": c, "g": g_of_pair.get(inst.run_of[c], "")}

    rnd = random.Random(seed)
    assigns, kinds = [], []
    for name, sol in (("bk", res["methods"][res["bk"]["method"]]["sol"]), ("b_star", res["methods"][res["b_star"]["method"]]["sol"])):
        order = sorted(sol, key=lambda c: (inst.run_of[c], c))
        assigns.append([item(c) for c in order])
        kinds.append(name)
    for i in range(k):
        runs = list(inst.runs)
        rnd.shuffle(runs)
        acc, items = [], []
        for r in runs:
            opts = list(inst.by_run[r])
            rnd.shuffle(opts)
            pick = opts[0]
            if i % 2 == 1:                                    # greedy on the surrogate
                for c in opts:
                    if inst.sur.check(c, acc)[0]:
                        pick = c
                        break
            items.append(item(pick))
            if inst.sur.check(pick, acc)[0]:
                acc.append(pick)
        assigns.append(items)
        kinds.append("random" if i % 2 == 0 else "greedy")
    tag = "m0b-v%d" % int(time.time())
    af = os.path.join(d, "assigns.%s.json" % tag)
    with open(af, "w", encoding="utf-8") as f:
        json.dump(assigns, f)
    out = os.path.join(d, "assign.%s.jsonl" % tag)
    t0 = time.perf_counter()
    ship_run.kernel("AssignCheck", {"path": ship_run.fwd(os.path.join(d, ship + ".obrussa")), "pool": ship_run.fwd(pool_f),
                                    "out": ship_run.fwd(out), "assigns_file": ship_run.fwd(af)})
    wall = time.perf_counter() - t0
    with open(out, encoding="utf-8") as f:
        real = [json.loads(line) for line in f if line.strip()]
    dis = base.compare(assigns, real, inst.sur)
    kernel_ok = [all(it["ok"] for it in r["items"]) and all(x["ok"] for x in r["recheck"]) for r in real]
    return {"assignments": len(assigns), "kinds": kinds, "disagreements": dis, "kernel_clean": kernel_ok, "wall_s": round(wall, 1),
            "files": [os.path.basename(af), os.path.basename(out)]}


def cmd_verify(a):
    if len(a) < 4:
        sys.exit(__doc__)
    ship, pool_tag, tab_tag, name = a[:4]
    rest = a[4:]
    k = ship_run.opt(rest, "--random", 0)
    seed = ship_run.opt(rest, "--seed", 1)
    if rest:
        sys.exit(__doc__)
    d = os.path.join(ship_run.SHIP, ship)
    final = os.path.join(d, "m0b.%s.verify.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    with open(os.path.join(d, "m0b.%s.json" % name), encoding="utf-8") as f:
        res = json.load(f)
    pool_f = os.path.join(d, "pool.%s.json" % pool_tag)
    inst, pool, tab = assign_sparse.load_near(pool_f, os.path.join(d, "table.%s.json" % tab_tag))
    if tab["pool_sha"] != res["pool_sha"]:
        sys.exit("the report was made from another pool")
    v = verify(ship, pool_f, pool, inst, res, k, seed)
    v.update({"ship": ship, "name": name, "runs": len(inst.runs)})
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump(v, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({k2: x for k2, x in v.items() if k2 != "files"}, sort_keys=True))
    return 0


def cmd_methods(a):
    if len(a) < 4:
        sys.exit(__doc__)
    ship, pool_tag, tab_tag, name = a[:4]
    rest = a[4:]
    per_run = ship_run.opt(rest, "--budget-per-run", 0.1, float)
    seed = ship_run.opt(rest, "--seed", 1)
    colgen_max = ship_run.opt(rest, "--colgen-max-runs", 60)
    verify_k = ship_run.opt(rest, "--verify", 0)
    bk_time = ship_run.opt(rest, "--bk-time", None, float)
    skip_bk = "--skip-bk" in rest
    if skip_bk:
        rest.remove("--skip-bk")
    if rest:
        sys.exit(__doc__)
    d = os.path.join(ship_run.SHIP, ship)
    final = os.path.join(d, "m0b.%s.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    pool_f = os.path.join(d, "pool.%s.json" % pool_tag)
    t0 = time.perf_counter()
    inst, pool, tab = assign_sparse.load_near(pool_f, os.path.join(d, "table.%s.json" % tab_tag))
    t_load = time.perf_counter() - t0
    n = len(inst.runs)
    b = per_run * n
    if bk_time is None:
        bk_time = max(60.0, 0.5 * n)
    print("%s: %d runs, %d candidates, %d conflicts, fill rows %d, load %.1f s, budget %.1f s, BK %.0f s" % (
        ship, n, len(inst.ids), inst.n_conflicts, len(inst.fill_rows), t_load, b, bk_time), flush=True)
    res = run_methods(inst, b, seed, bk_time, colgen_max, skip_bk)
    res.update({"ship": ship, "pool": pool_tag, "table": tab_tag, "name": name, "runs": n, "cands": len(inst.ids),
                "conflicts": inst.n_conflicts, "fill_rows": len(inst.fill_rows), "degree": degree_stats(inst),
                "budget_s": b, "bk_time_s": bk_time, "t_load_s": round(t_load, 2), "seed": seed,
                "table_rows": tab["rows"], "table_fail_rows": len(tab["fail"]), "pool_sha": tab["pool_sha"]})
    if verify_k:
        res["verify"] = verify(ship, pool_f, pool, inst, res, verify_k, seed)
        print("  verify: %s" % json.dumps({k: v for k, v in res["verify"].items() if k != "files"}), flush=True)
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    print("%s: B* %d (%s)  BK %d (%s%s)  headroom %d  H %d  -> %s" % (
        ship, res["b_star"]["routed"], res["b_star"]["method"], res["bk"]["routed"], res["bk"]["method"],
        ", proved" if res["bk"]["proved_optimal"] else "", res["headroom"], res["h_best"], final))
    return 0


def cmd_headroom(a):
    for p in a:
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        print("%-24s runs %4d  B* %4d (%s)  BK %4d%s  headroom %3d  H %4d" % (
            r["ship"], r["runs"], r["b_star"]["routed"], r["b_star"]["method"], r["bk"]["routed"],
            " proved" if r["bk"]["proved_optimal"] else "       ", r["headroom"], r["h_best"]))
    return 0


def main():
    a = sys.argv[1:]
    if a and a[0] == "methods":
        return cmd_methods(a[1:])
    if a and a[0] == "headroom":
        return cmd_headroom(a[1:])
    if a and a[0] == "verify":
        return cmd_verify(a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
