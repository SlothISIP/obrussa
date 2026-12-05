"""M-3b prototype (docs/m3b-prep.md; not an order, no test yet): the sub-model of rl/assign_lns.subsolve built faster.

93 % of an LNS iteration is Python model building, 8 % is CP-SAT. The C-FILL rows are the cost: a row's `terms` holds about
1400 candidates (the whole tray), and subsolve walks every one of them twice per row with a generator. Here the two walks are
a set intersection in C (`terms.keys() & fixed` and `terms.keys() & cand`), which touches only the smaller side. The model is
the same constraints in the same order; the only difference is the order of the float sum `fl` (dict order there, set order
here), which can move the last bit and so can only matter at an exact tie with the capacity.

  python scripts/m3b_fast.py check ROOT:CELL [--n 60] [--k 60]   differential check against rl/assign_lns.subsolve
"""
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rl"))
import assign_lns as L  # noqa: E402

_units = L._units


def _wsum():
    from ortools.sat.python import cp_model
    return cp_model.LinearExpr.weighted_sum


wsum = _wsum()


def fast_subsolve(inst, prep, cur, free, det_limit, wall_limit, seed):
    from ortools.sat.python import cp_model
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
            m.Add(wsum([x[i] for i, _ in fr], [_units(a) for _, a in fr]) + _units(own + fl) <= int(cap * 1000 + 1e-6)).OnlyEnforceIf(x[j])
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
        m.Add(wsum([x[i] for i, _ in fr], [_units(a) for _, a in fr]) + _units(own + fl) <= int(cap * 1000 + 1e-6))
    m.Maximize(sum(x.values()))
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


def check(a):
    sys.path.insert(0, HERE)
    import as1
    import assign_scale as S
    spec = a[0]
    rest = a[1:]

    def opt(name, default):
        if name in rest:
            i = rest.index(name)
            v = rest[i + 1]
            del rest[i:i + 2]
            return v
        return default
    n = int(opt("--n", "60"))
    k = int(opt("--k", "60"))
    state = opt("--state", None)
    root, cell = spec.rsplit(":", 1)
    inst, pool, tab = as1.load_cell(root, cell)
    prep = L.prepare(inst)
    if state:
        import json
        cur = list(json.load(open(state, encoding="utf-8"))["picks"])
    else:
        start, _ = S.min_kill(inst, "mk")
        cur = list(inst.legalize(list(start)))
    rng = random.Random(5)
    frees = [L.neighbourhood(inst, cur, "rand", k, rng, i) for i in range(n)]
    t_old = t_new = 0.0
    same = diff = 0
    for i, f in enumerate(frees):
        t0 = time.perf_counter()
        o = L.subsolve(inst, prep, cur, f, 2.0, 20.0, i)
        t1 = time.perf_counter()
        w = fast_subsolve(inst, prep, cur, f, 2.0, 20.0, i)
        t2 = time.perf_counter()
        t_old += t1 - t0
        t_new += t2 - t1
        if (o[0] is None) == (w[0] is None) and (o[0] is None or set(o[0]) == set(w[0])) and o[1] == w[1]:
            same += 1
        else:
            diff += 1
            print("DIFF it %d old %s new %s" % (i, None if o[0] is None else len(o[0]), None if w[0] is None else len(w[0])))
    print("%s: %d neighbourhoods, identical result %d, different %d; old %.2f s (%.3f/it), fast %.2f s (%.3f/it), x%.2f" % (
        cell, n, same, diff, t_old, t_old / n, t_new, t_new / n, t_old / max(t_new, 1e-9)))
    return 0 if diff == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "check":
        sys.exit(__doc__)
    sys.exit(check(sys.argv[2:]))
