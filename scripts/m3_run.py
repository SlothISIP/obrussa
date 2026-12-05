"""M-3a driver: the large-neighbourhood search as a baseline of the assignment (docs/orders/m3a-lns-order.md).
  python scripts/m3_run.py tune <out.jsonl> <root>:<cell> ... [--modes rand,blk,mix] [--ks 20,40] [--seeds 1,2] [--budget-per-run 0.1]
        every cell x mode x k x seed, one LNS run each, one line per run in <out.jsonl> (never overwritten)
  python scripts/m3_run.py select <out.jsonl>       the mean routed of every (mode, k) over the cells and seeds of the file, and the
        configuration the order's rule picks: the highest mean, then the smaller k, then rand < mix < blk
  python scripts/m3_run.py read <root> <cell> <name> --mode M --k K [--seed 1] [--repeats 1] [--budget-per-run 0.1] [--long 10] [--out <dir>]
        the frozen configuration on one cell -> <out or root>/<cell>/m3.<name>.json: `repeats` runs of budget 0.1 s x runs (seeds seed,
        seed+1, ..), a replay of the first one (iterations and cut indices replayed, no clock) that must give the same solution, and
        with --long X one run of X times the budget (the best known assignment's candidate, not a baseline)
  python scripts/m3_run.py bk2 <root> <cell> <name> --time T [--workers 8] [--out <dir>]
        CP-SAT with 8 workers for T seconds, hinted with the better of the LNS runs -> <out or root>/<cell>/m3.<name>.bk2.json
  python scripts/m3_run.py verify <root> <cell> <name> [--out <dir>]
        the kernel's AssignCheck on the LNS and long-LNS assignments of m3.<name>.json -> m3.<name>.verify.json (SHIP_ROOT must be <root>;
        the kernel's own files go into the cell's directory under <root>, so only a cell that may be written to)
  python scripts/m3_run.py check <root>:<cell> ...
        the integrity of built cells: runs, runs with a candidate, the pool's failure codes, the table's audit and timeouts
  python scripts/m3_run.py gate <out.json> --set <label> <root> <label-file name> <m3 root> <m3 name> [--set ...]
        G1b restated with LNS among the baselines (B*') and in the best known assignment (BK'), per set and scale; the labels are read
        from <root>/<cell>/m0b.<label-file name>.json and the LNS files from <m3 root>/<cell>/m3.<m3 name>.json
Cells are loaded through rl/as1.load_cell, which refuses a sealed test cell. One thread, one run at a time: the budgets are wall
seconds (run it on an idle machine). A run's budget includes its own preprocessing and the min-kill start; the instance is
loaded before the clock starts, as for the other baselines. Nothing here draws a path or makes a coordinate."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import as1  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_scale as S  # noqa: E402
import m0b_gate  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402,F401  (imported before any clock starts)

SUB_DET = 2.0
SUB_WALL = 20.0
RANK = {"rand": 0, "mix": 1, "blk": 2}


def opt(rest, name, default, cast=int):
    if name not in rest:
        return default
    i = rest.index(name)
    if i + 1 >= len(rest):
        sys.exit(__doc__)
    v = cast(rest[i + 1])
    del rest[i:i + 2]
    return v


def run_once(inst, prep, mode, k, seed, budget, start=None, max_iters=None, skip=()):
    """One LNS run: the record (routed, cost, valid, wall, over_budget, the run's info, the solution)."""
    t0 = time.perf_counter()
    sol, info = L.lns(inst, budget, k, mode, seed, start=start, sub_det=SUB_DET, sub_wall=SUB_WALL, max_iters=max_iters,
                      skip_iters=skip, prep=prep)
    wall = time.perf_counter() - t0
    ev = inst.evaluate(sol)
    info = dict(info)
    info.pop("wall", None)
    return {"routed": ev["routed"], "cost": round(ev["cost"], 3), "valid": ev["valid"], "wall": round(wall, 3),
            "over_budget": wall > 1.25 * budget, "info": info, "sol": sorted(sol)}


def cell_runs(inst):
    return len(inst.runs)


def cmd_tune(a):
    if len(a) < 2:
        sys.exit(__doc__)
    out, rest = a[0], a[1:]
    modes = opt(rest, "--modes", "rand,blk,mix", str).split(",")
    ks = [int(x) for x in opt(rest, "--ks", "20,40", str).split(",")]
    seeds = [int(x) for x in opt(rest, "--seeds", "1", str).split(",")]
    per_run = opt(rest, "--budget-per-run", 0.1, float)
    cells = [x.rsplit(":", 1) for x in rest]
    if not cells or any(len(c) != 2 for c in cells):
        sys.exit(__doc__)
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for root, cell in cells:
            inst, pool, tab = as1.load_cell(root, cell)
            n = cell_runs(inst)
            b = per_run * n
            for mode in modes:
                for k in ks:
                    for seed in seeds:
                        r = run_once(inst, None, mode, k, seed, b)
                        line = {"cell": cell, "runs": n, "mode": mode, "k": k, "seed": seed, "budget_s": b, "routed": r["routed"],
                                "valid": r["valid"], "wall": r["wall"], "over_budget": r["over_budget"], "start": r["info"]["start"],
                                "iters": r["info"]["iters"], "gain": r["info"]["gain"], "time_cut": r["info"]["time_cut"],
                                "legalized": r["info"]["legalized"], "neg": r["info"]["neg"]}
                        f.write(json.dumps(line, sort_keys=True) + "\n")
                        f.flush()
                        print("%-14s %-4s k %3d seed %d  routed %4d (start %4d) valid %s wall %6.2f iters %5d" % (
                            cell, mode, k, seed, r["routed"], r["info"]["start"], r["valid"], r["wall"], r["info"]["iters"]), flush=True)
    return 0


def select_rows(rows):
    """{(mode, k): [routed...]} over the valid, within-budget rows -> the table and the pick."""
    by = {}
    for r in rows:
        if r["valid"] and not r["over_budget"]:
            by.setdefault((r["mode"], r["k"]), []).append(r["routed"])
    table = sorted(((sum(v) / len(v), len(v), mode, k) for (mode, k), v in by.items()), key=lambda t: (-t[0], t[3], RANK[t[2]]))
    return table, (table[0][2], table[0][3]) if table else None


EXPECTED_RUNS = {"f1-n250": 241, "f2-n250": 241, "f3-n250": 248, "f4-n250": 259, "f5-n250": 255,
                 "f1-n500": 479, "f3-n500": 493, "f5-n500": 507}      # the runs of the M-0b cells (the planner's, not the seed's)


def check_cell(root, cell):
    """What the order asks of a built cell: at most 5 % of the runs without a candidate (stop S5 of M-0b), the pool's failure codes,
    the audit of 200 omitted pairs without a failure, no timeouts."""
    as1.refuse(os.path.join(root, cell))
    d = os.path.join(root, cell)
    with open(os.path.join(d, "pool.%s.json" % as1.POOL_TAG), encoding="utf-8") as f:
        pool = json.load(f)
    with open(os.path.join(d, "table.%s.json" % as1.TABLE_TAG), encoding="utf-8") as f:
        tab = json.load(f)
    fails = {}
    for pr in pool["pairs"]:
        for code, n in pr.get("fail", {}).items():
            fails[code] = fails.get(code, 0) + n
    n_run = len(pool["pairs"])
    with_cand = len({c["pair"] for c in pool["cands"]})
    fam, runs, seed = as1.parse(cell)
    want = EXPECTED_RUNS.get("%s-n%d" % (fam, runs))
    audit = tab["audit"]
    row = {"cell": cell, "runs": n_run, "runs_expected": want, "runs_with_cand": with_cand, "runs_without_cand": n_run - with_cand,
           "cands": len(pool["cands"]),
           "fail_codes": dict(sorted(fails.items())), "table_rows": tab["rows"], "table_fail_rows": len(tab["fail"]),
           "rows_digest": tab["rows_digest"], "n_timeout": tab["n_timeout"], "audit_asked": audit["asked"], "audit_n_fail": audit["n_fail"],
           "audit_n_timeout": audit["n_timeout"]}
    row["other_fail_codes"] = sorted(c for c in fails if c != "illegal:C-STRAIGHT")
    row["ok"] = bool(n_run - with_cand <= 0.05 * n_run and (want is None or n_run == want) and tab["n_timeout"] == 0 and audit["n_fail"] == 0
                     and audit["n_timeout"] == 0 and audit["asked"] >= 200)
    return row


def cmd_check(a):
    if not a:
        sys.exit(__doc__)
    bad = 0
    for x in a:
        root, cell = x.rsplit(":", 1)
        r = check_cell(root, cell)
        bad += not r["ok"]
        print("%-14s %s  runs %d (expected %s) with candidate %d  cands %d  table rows %d fail %d  timeout %d  audit %d/%d fail %d timeout %d  codes %s" % (
            cell, "ok " if r["ok"] else "BAD", r["runs"], r["runs_expected"], r["runs_with_cand"], r["cands"], r["table_rows"],
            r["table_fail_rows"], r["n_timeout"], r["audit_asked"], 200, r["audit_n_fail"], r["audit_n_timeout"], json.dumps(r["fail_codes"], sort_keys=True)))
    return 1 if bad else 0


def cmd_select(a):
    if len(a) != 1:
        sys.exit(__doc__)
    with open(a[0], encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    table, pick = select_rows(rows)
    cells = sorted({r["cell"] for r in rows})
    print("%d cells, %d runs of the file" % (len(cells), len(rows)))
    for mean, n, mode, k in table:
        print("  %-4s k %3d  mean routed %8.3f  (%d runs)%s" % (mode, k, mean, n, "   <- pick" if (mode, k) == pick else ""))
    print("pick: %s" % (json.dumps({"mode": pick[0], "k": pick[1]}) if pick else "none"))
    return 0


def write_new(path, obj):
    if os.path.exists(path):
        sys.exit("exists: %s" % path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")


def cmd_read(a):
    if len(a) < 3:
        sys.exit(__doc__)
    root, cell, name = a[:3]
    rest = a[3:]
    mode = opt(rest, "--mode", None, str)
    k = opt(rest, "--k", None)
    seed = opt(rest, "--seed", 1)
    repeats = opt(rest, "--repeats", 1)
    per_run = opt(rest, "--budget-per-run", 0.1, float)
    long = opt(rest, "--long", 0, float)
    out = opt(rest, "--out", root, str)
    if rest or mode is None or k is None:
        sys.exit(__doc__)
    final = os.path.join(out, cell, "m3.%s.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    inst, pool, tab = as1.load_cell(root, cell)
    n = cell_runs(inst)
    b = per_run * n
    print("%s: %d runs, %d candidates, budget %.1f s, %s k %d seed %d" % (cell, n, len(inst.ids), b, mode, k, seed), flush=True)
    runs = []
    for i in range(repeats):
        r = run_once(inst, None, mode, k, seed + i, b)
        if i > 0:
            r["sol"] = None                 # the assignment of the first repeat is the baseline's; the others are counts
        runs.append(r)
        print("  repeat %d  routed %4d (start %4d)  valid %s  wall %6.2f s%s  iters %d  gain %d  time_cut %d  legalized %d" % (
            i, r["routed"], r["info"]["start"], r["valid"], r["wall"], "  OVER BUDGET" if r["over_budget"] else "",
            r["info"]["iters"], r["info"]["gain"], r["info"]["time_cut"], r["info"]["legalized"]), flush=True)
    t0 = time.perf_counter()
    first = runs[0]
    rp = run_once(inst, None, mode, k, seed, float("inf"), max_iters=first["info"]["iters"], skip=first["info"]["cut_iters"])
    replay = {"equal": rp["sol"] == first["sol"], "routed": rp["routed"], "wall": round(time.perf_counter() - t0, 3)}
    print("  replay %s (routed %d)" % ("equal" if replay["equal"] else "DIFFERENT", rp["routed"]), flush=True)
    res = {"cell": cell, "runs": n, "mode": mode, "k": k, "seed": seed, "sub_det": SUB_DET, "sub_wall": SUB_WALL, "budget_s": b,
           "lns": runs, "replay": replay}
    if long > 0:
        res["long_factor"] = long
        res["lns_long"] = run_once(inst, None, mode, k, seed, long * b)
        r = res["lns_long"]
        print("  long x%g  routed %4d  valid %s  wall %7.2f s  iters %d  gain %d  time_cut %d" % (
            long, r["routed"], r["valid"], r["wall"], r["info"]["iters"], r["info"]["gain"], r["info"]["time_cut"]), flush=True)
    write_new(final, res)
    return 0


def cmd_bk2(a):
    if len(a) < 3:
        sys.exit(__doc__)
    root, cell, name = a[:3]
    rest = a[3:]
    t = opt(rest, "--time", None, float)
    workers = opt(rest, "--workers", 8)
    out = opt(rest, "--out", root, str)
    if rest or t is None:
        sys.exit(__doc__)
    final = os.path.join(out, cell, "m3.%s.bk2.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    with open(os.path.join(out, cell, "m3.%s.json" % name), encoding="utf-8") as f:
        m3 = json.load(f)
    inst, pool, tab = as1.load_cell(root, cell)
    hints = {"lns": m3["lns"][0]["sol"]}
    if m3.get("lns_long"):
        hints["lns_long"] = m3["lns_long"]["sol"]
    best = max(hints, key=lambda h: len(hints[h]))
    t0 = time.perf_counter()
    sol, info = S.cpsat(inst, t, workers=workers, seed=1, hint=hints[best])
    ev = inst.evaluate(sol)
    res = {"cell": cell, "runs": len(inst.runs), "hint": best, "hint_routed": len(hints[best]), "time_s": t, "workers": workers,
           "routed": ev["routed"], "valid": ev["valid"], "status": info["status"], "bound": info["bound"],
           "wall": round(time.perf_counter() - t0, 1), "trace": info["trace"], "sol": sorted(sol)}
    write_new(final, res)
    print("%s: cp%d %.0f s hinted with %s (%d): routed %d, %s, bound %s" % (cell, workers, t, best, len(hints[best]), ev["routed"],
                                                                         info["status"], info["bound"]), flush=True)
    return 0


def cmd_verify(a):
    if len(a) < 3:
        sys.exit(__doc__)
    root, cell, name = a[:3]
    rest = a[3:]
    out = opt(rest, "--out", root, str)
    if rest:
        sys.exit(__doc__)
    import m0b_run
    import ship_run
    if os.path.abspath(ship_run.SHIP) != os.path.abspath(root):
        sys.exit("set SHIP_ROOT=%s (ship_run.SHIP is %s)" % (root, ship_run.SHIP))
    final = os.path.join(out, cell, "m3.%s.verify.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    with open(os.path.join(out, cell, "m3.%s.json" % name), encoding="utf-8") as f:
        m3 = json.load(f)
    inst, pool, tab = as1.load_cell(root, cell)
    meths = {"lns": {"sol": m3["lns"][0]["sol"]}}
    if m3.get("lns_long"):
        meths["lns_long"] = {"sol": m3["lns_long"]["sol"]}
    res = {"methods": meths, "bk": {"method": "lns_long" if "lns_long" in meths else "lns"}, "b_star": {"method": "lns"}}
    d = os.path.join(root, cell)
    v = m0b_run.verify(cell, os.path.join(d, "pool.%s.json" % as1.POOL_TAG), pool, inst, res, 0, 1)
    v.update({"cell": cell, "name": name, "runs": len(inst.runs), "routed": {k: len(x["sol"]) for k, x in meths.items()}})
    write_new(final, v)
    print(json.dumps({k: x for k, x in v.items() if k != "files"}, sort_keys=True))
    return 0


def usable(rec):
    return bool(rec) and rec["valid"] and not rec["over_budget"]


def cell_row(label, m3, bk2):
    """The G1b numbers of one cell with and without LNS: B*, BK, B*' = best of B* and the LNS run (valid, in budget), BK' = best
    of BK, the long LNS run and the hinted CP-SAT (valid)."""
    b_star, bk = label["b_star"]["routed"], label["bk"]["routed"]
    lns = m3["lns"]
    lns0 = lns[0]["routed"] if usable(lns[0]) else None
    reps = [r["routed"] for r in lns if usable(r)]
    bp = max(b_star, lns0 if lns0 is not None else -1)
    long_ = m3.get("lns_long")
    cands = {"bk": bk}
    if long_ and long_["valid"]:
        cands["lns_long"] = long_["routed"]
    if bk2 and bk2["valid"]:
        cands["bk2"] = bk2["routed"]
    bkp = max(cands.values())
    bound = min([x for x in (label["bk"].get("bound"), bk2["bound"] if bk2 else None) if x is not None] or [None])
    return {"runs": label["runs"], "b_star": b_star, "bk": bk, "headroom": bk - b_star, "lns": lns0, "b_star_p": bp,
            "bk_p": bkp, "bk_p_source": max(cands, key=lambda c: (cands[c], c == "bk")), "headroom_p": bkp - bp,
            "lns_reps": reps, "headroom_p_mean": bkp - max(b_star, sum(reps) / len(reps) if reps else -1),
            "headroom_to_bound": None if bound is None else bound - bp, "bound": bound,
            "proved": bool(label["bk"].get("proved_optimal")), "replay_equal": m3["replay"]["equal"], "legalized": lns[0]["info"]["legalized"],
            "time_cut": lns[0]["info"]["time_cut"], "lns_wall": lns[0]["wall"], "budget_s": m3["budget_s"]}


def gate_sets(sets):
    """sets: [(label, root, label-file name, m3 root, m3 name)] -> {label: {scale: {...}}} with the verdict of G1b' per scale."""
    out = {}
    for label, root, lname, mroot, mname in sets:
        for d in sorted(os.listdir(root)):
            lp = os.path.join(root, d, "m0b.%s.json" % lname)
            mp = os.path.join(mroot, d, "m3.%s.json" % mname)
            if not (os.path.isfile(lp) and os.path.isfile(mp)):
                continue
            as1.refuse(os.path.join(root, d))
            with open(lp, encoding="utf-8") as f:
                lab = json.load(f)
            with open(mp, encoding="utf-8") as f:
                m3 = json.load(f)
            b2p = os.path.join(mroot, d, "m3.%s.bk2.json" % mname)
            bk2 = None
            if os.path.isfile(b2p):
                with open(b2p, encoding="utf-8") as f:
                    bk2 = json.load(f)
            row = cell_row(lab, m3, bk2)
            row["cell"] = d
            out.setdefault(label, {}).setdefault(str(as1.parse(d)[1]), []).append(row)     # the scale of the name (n250), as m0b_gate groups
    res = {}
    for label, scales in out.items():
        res[label] = {}
        for s, rows in sorted(scales.items(), key=lambda t: int(t[0])):
            runs = [r["runs"] for r in rows]
            ok, mean, lb, need = m0b_gate.verdict([r["headroom_p"] for r in rows], runs)
            ok0, mean0, lb0, need0 = m0b_gate.verdict([r["headroom"] for r in rows], runs)
            okm, meanm, lbm, _ = m0b_gate.verdict([r["headroom_p_mean"] for r in rows], runs)
            res[label][s] = {"cells": len(rows), "passes": ok, "mean": mean, "lower": lb, "need": need,
                             "passes_without_lns": ok0, "mean_without_lns": mean0, "lower_without_lns": lb0,
                             "passes_mean_of_repeats": okm, "mean_of_repeats": meanm, "lower_of_repeats": lbm,
                             "rows": rows, "weak_power": len(rows) < 3}
    return res


def cmd_gate(a):
    if len(a) < 2:
        sys.exit(__doc__)
    out, rest = a[0], a[1:]
    sets = []
    while rest:
        if rest[0] != "--set" or len(rest) < 6:
            sys.exit(__doc__)
        sets.append(tuple(rest[1:6]))
        rest = rest[6:]
    res = gate_sets(sets)
    for label, scales in res.items():
        for s, g in scales.items():
            rows = g["rows"]
            print("%-8s scale %-4s %2d cells  B*' headroom mean %6.2f lower %6.2f need %5.2f -> %-4s | without LNS mean %6.2f lower %6.2f -> %-4s | "
                  "mean of repeats %6.2f %-4s%s" % (
                      label, s, g["cells"], g["mean"], g["lower"], g["need"], "PASS" if g["passes"] else "fail", g["mean_without_lns"],
                      g["lower_without_lns"], "PASS" if g["passes_without_lns"] else "fail", g["mean_of_repeats"],
                      "PASS" if g["passes_mean_of_repeats"] else "fail", "  (fewer than 3 cells)" if g["weak_power"] else ""))
            print("            headroom' per cell: %s" % " ".join(str(r["headroom_p"]) for r in rows))
    write_new(out, {"seed": m0b_gate.SEED, "draws": m0b_gate.DRAWS, "sets": res})
    return 0


def main():
    a = sys.argv[1:]
    cmds = {"tune": cmd_tune, "select": cmd_select, "check": cmd_check, "read": cmd_read, "bk2": cmd_bk2, "verify": cmd_verify, "gate": cmd_gate}
    if a and a[0] in cmds:
        return cmds[a[0]](a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
