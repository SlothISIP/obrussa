"""M-3b prototype (docs/m3b-prep.md; not an order, no test): how much could a perfect neighbourhood selector add to LNS?

A learned selector scores N candidate neighbourhoods and the search sub-solves only the best one. The ceiling of that is an
oracle that sub-solves all N candidates, keeps the one with the best gain and is charged only for the winner's sub-solve
(the N-1 losers are free). Same single thread, same wall budget (0.1 s x runs), same start (min-kill), same sub-model and
sub-solve limits as the M-3a baseline (rl/assign_lns.py); only spent cells (fit, dev seed 9) are read.

  python scripts/m3b_oracle_pilot.py OUT.jsonl ROOT:CELL [ROOT:CELL ...] --variants rand:8,mixed:8 --k 60 --seeds 1,2
  variants: "plain" (the baseline: lns() of M-3a), "plainx<M>" (the baseline with M times the budget),
            "<mode>:<N>" (oracle over N candidate neighbourhoods; mode rand, blk, mixed = alternating rand and blk, randk = rand with k/2, k or 2k)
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
from ortools.sat.python import cp_model  # noqa: E402,F401

SUB_DET = 2.0
SUB_WALL = 20.0


def oracle_lns(inst, prep, budget, k, mode, n_cand, seed):
    """Oracle neighbourhood selection. Returns (solution, info); `charged` is the time the search is billed for."""
    rng = random.Random(seed)
    start, _ = S.min_kill(inst, "mk")
    cur = list(inst.legalize(list(start)))
    n_start = len(cur)
    n_all = len(inst.runs)
    t0 = time.perf_counter()
    saved = 0.0
    it = 0
    gains = []
    trace = [[0.0, len(cur)]]
    while len(cur) < n_all:
        charged = time.perf_counter() - t0 - saved
        if charged >= budget:
            break
        res = []
        for j in range(n_cand):
            m = mode
            if mode == "mixed":
                m = "blk" if j % 2 else "rand"
            kj = k
            if mode == "randk":
                m, kj = "rand", rng.choice([max(4, k // 2), k, 2 * k])
            free = L.neighbourhood(inst, cur, m, kj, rng, it)
            t1 = time.perf_counter()
            new, name, ncand, det, cut = L.subsolve(inst, prep, cur, free, SUB_DET, min(SUB_WALL, max(0.3, budget - charged)),
                                                    seed * 1000003 + it * 64 + j)
            dt = time.perf_counter() - t1
            if cut or new is None:
                res.append((-1, j, dt, None))
            else:
                res.append((len(new) - len(cur), j, dt, new))
        best = max(res, key=lambda t: (t[0], -t[1]))
        saved += sum(t[2] for t in res if t is not best)
        gains.append(best[0])
        if best[3] is not None and best[0] >= 0:
            cur = best[3]
            if best[0] > 0:
                trace.append([round(time.perf_counter() - t0 - saved, 3), len(cur)])
        it += 1
    sol = inst.legalize(cur)
    wall = time.perf_counter() - t0
    return sol, {"start": n_start, "iters": it, "charged": round(wall - saved, 3), "real": round(wall, 3),
                 "gain_iters": sum(1 for g in gains if g > 0), "trace": trace}


def main():
    a = sys.argv[1:]
    if len(a) < 3:
        sys.exit(__doc__)
    out = a[0]
    rest = a[1:]
    def opt(name, default):
        if name in rest:
            i = rest.index(name)
            v = rest[i + 1]
            del rest[i:i + 2]
            return v
        return default
    variants = opt("--variants", "plain,rand:8").split(",")
    k = int(opt("--k", "60"))
    seeds = [int(x) for x in opt("--seeds", "1").split(",")]
    per_run = float(opt("--budget-per-run", "0.1"))
    cells = [x.rsplit(":", 1) for x in rest]
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for root, cell in cells:
            inst, pool, tab = as1.load_cell(root, cell)
            n = len(inst.runs)
            b = per_run * n
            prep = L.prepare(inst)
            for seed in seeds:
                for v in variants:
                    t0 = time.perf_counter()
                    if v == "plain" or v.startswith("plainx"):
                        mult = 1.0 if v == "plain" else float(v[6:])
                        sol, info = L.lns(inst, b * mult, k, "rand", seed, sub_det=SUB_DET, sub_wall=SUB_WALL, prep=prep)
                        ev = inst.evaluate(sol)
                        rec = {"iters": info["iters"], "charged": round(info["wall"], 3), "real": round(info["wall"], 3),
                               "gain_iters": info["gain"], "start": info["start"]}
                    else:
                        mode, nc = v.split(":")
                        sol, rec = oracle_lns(inst, prep, b, k, mode, int(nc), seed)
                        ev = inst.evaluate(sol)
                    line = dict(rec, cell=cell, runs=n, variant=v, k=k, seed=seed, budget_s=b, routed=ev["routed"], valid=ev["valid"])
                    line.pop("trace", None)
                    f.write(json.dumps(line, sort_keys=True) + "\n")
                    f.flush()
                    print("%-14s %-9s seed %d routed %4d (start %4d) valid %s iters %5d charged %7.1f real %7.1f" % (
                        cell, v, seed, ev["routed"], rec["start"], ev["valid"], rec["iters"], rec["charged"], rec["real"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
