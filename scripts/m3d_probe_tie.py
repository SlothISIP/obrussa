"""Probe (post-hoc, docs/orders/m3d-screen-order.md section 10.11): does a secondary objective that steers the plateau moves of B2 help?
In B2 most iterations end with an equal-count solution that the sub-solver picks arbitrarily (hint-biased). Here the sub-model maximises
W * (routed runs) - kill, with W larger than any total kill, so the count is still maximised exactly and, among the optimal sub-solutions,
the one whose chosen candidates block the fewest candidates of the runs that stay unrouted (outside the neighbourhood) wins.
  python scripts/m3d_probe_tie.py <root> <cell> --out <dir> [--iters 500] [--seeds 1 2 3]
Spent cells only; writes <dir>/<cell>.json in the format of scripts/m3d_diag.py run with the arm name TIE (a clock-free run per seed)."""
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import as1  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import m3b_run as B  # noqa: E402
import m3d_run as R  # noqa: E402


def tie_subsolve(inst, prep, cur, free, det_limit, wall_limit, seed):
    """assign_lns2.fast_subsolve with the objective W * count - kill (see the module text); same arguments and return value."""
    from ortools.sat.python import cp_model
    wsum = cp_model.LinearExpr.weighted_sum
    rows, rev = prep
    fixed = [c for c in cur if inst.run_of[c] not in free]
    fset = set(fixed)
    cand = [c for r in sorted(free) for c in inst.by_run[r] if inst.conf[c].isdisjoint(fset)]
    cs = set(cand)
    m = cp_model.CpModel()
    x = {c: m.NewBoolVar("") for c in cand}
    for r in sorted(free):
        v = [x[c] for c in inst.by_run[r] if c in x]
        if len(v) > 1:
            m.AddAtMostOne(v)
    for a in cand:
        for b in sorted(inst.conf[a] & cs):
            if a < b:
                m.AddBoolOr([x[a].Not(), x[b].Not()])
    for j in cand:
        for own, terms, cap, closed in rows.get(j, ()):
            if closed:
                m.Add(x[j] == 0)
                continue
            fl = sum([terms[i] for i in terms.keys() & fset])
            fr = [(i, terms[i]) for i in sorted(terms.keys() & cs)]
            if own + fl + sum([a for _, a in fr]) <= cap:
                continue
            if own + fl > cap:
                m.Add(x[j] == 0)
                continue
            m.Add(wsum([x[i] for i, _ in fr], [L._units(a) for _, a in fr]) + L._units(own + fl) <= int(cap * 1000 + 1e-6)).OnlyEnforceIf(x[j])
    touched = set()
    for i in cand:
        for (j, ri) in rev.get(i, ()):
            if j in fset:
                touched.add((j, ri))
    for (j, ri) in sorted(touched):
        own, terms, cap, closed = rows[j][ri]
        if closed:
            continue
        fl = sum([terms[i] for i in terms.keys() & fset])
        fr = [(i, terms[i]) for i in sorted(terms.keys() & cs)]
        m.Add(wsum([x[i] for i, _ in fr], [L._units(a) for _, a in fr]) + L._units(own + fl) <= int(cap * 1000 + 1e-6))
    routed = {inst.run_of[c] for c in cur}
    outside = set()
    for r in inst.runs:
        if r not in routed and r not in free:
            outside.update(inst.by_run[r])
    kill = {c: len(inst.conf[c] & outside) for c in cand}
    big = 1 + sum(kill.values())
    m.Maximize(big * sum(x.values()) - sum(kill[c] * x[c] for c in cand if kill[c]))
    hs = set(c for c in cur if c in x)
    for c in cand:
        m.AddHint(x[c], 1 if c in hs else 0)
    s = cp_model.CpSolver()
    s.parameters.max_deterministic_time = det_limit
    s.parameters.max_time_in_seconds = wall_limit
    s.parameters.num_workers = 1
    s.parameters.random_seed = seed
    st = s.Solve(m)
    name = s.StatusName(st)
    cut = st != cp_model.OPTIMAL and s.WallTime() >= wall_limit - 0.05
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, name, len(cand), s.deterministic_time, cut
    return fixed + [c for c in cand if s.Value(x[c])], name, len(cand), s.deterministic_time, cut


def opt(rest, name, default, cast=int):
    if name in rest:
        i = rest.index(name)
        v = cast(rest[i + 1])
        del rest[i:i + 2]
        return v
    return default


def main(a):
    if len(a) < 2:
        sys.exit(__doc__)
    root, cell = a[:2]
    rest = list(a[2:])
    out = opt(rest, "--out", None, str)
    iters = opt(rest, "--iters", 500)
    seeds = [1, 2, 3]
    if "--seeds" in rest:
        i = rest.index("--seeds")
        seeds = [int(x) for x in rest[i + 1:]]
        del rest[i:]
    if rest or out is None:
        sys.exit(__doc__)
    if cell in R.JUDGING or (root, cell) not in R.SPENT:
        sys.exit("%s:%s is not a spent cell" % (root, cell))
    final = os.path.join(out, cell + ".json")
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    cfg, _ = R.load_frozen()
    inst, pool, tab = as1.load_cell(root, cell)
    prep = L.prepare(inst)
    runs = []
    for seed in seeds:
        curve = []

        def on_iter(d):
            curve.append([round(d["t"], 4), len(d["cur"]), int(d["gain"]), bool(d["changed"])])
        t0 = time.perf_counter()
        sol, info = L2.lns2(inst, float("inf"), cfg["k"], cfg["n_draw"], L2.Cover(inst), seed, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL,
                            max_iters=iters, on_iter=on_iter, prep=prep, sub=tie_subsolve)
        runs.append({"arm": "TIE", "seed": seed, "start": info["start"], "curve": curve,
                     "info": {k: info[k] for k in ("iters", "gain", "plateau", "neg", "time_cut", "raw", "legalized")}})
        print("%s seed %d TIE: start %d -> %d after %d iterations, %.1f s, cut %d, legalized %d" % (
            cell, seed, info["start"], curve[-1][1], len(curve), time.perf_counter() - t0, info["time_cut"], info["legalized"]), flush=True)
    os.makedirs(out, exist_ok=True)
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cell": cell, "root": root, "iters": iters, "seeds": seeds, "runs": runs}, f, sort_keys=True)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
