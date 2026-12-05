"""Probe (not pre-registered, no tests): the potential of scripts/m3e_pot.py as a lexicographic two-phase sub-solve. Phase 1 maximises the
count alone (the B2 sub-model, same limits); if it is OPTIMAL, phase 2 fixes that count and minimises sum phi x within PH2_DET
deterministic seconds from the phase-1 solution. Same solutions as the combined objective W*count - sum phi x when phase 2 finishes."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m3e_pot import *  # noqa
from m3e_pot import features
PH2_DET = 1.0


def make_sub(w, scale):
    """The sub-solver (the signature of assign_lns2.fast_subsolve) for the weights w: a copy of it with the potential as objective."""
    def sub(inst, prep, cur, free, det_limit, wall_limit, seed):
        import assign_lns as L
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
        ft = features(inst, cur, free, cand, fset)
        phi = {c: int(round(scale * sum(wi * fi for wi, fi in zip(w, ft[c])))) for c in cand}
        hs = set(c for c in cur if c in x)
        for c in cand:
            m.AddHint(x[c], 1 if c in hs else 0)
        m.Maximize(sum(x.values()))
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
        sol1 = [c for c in cand if s.Value(x[c])]
        det = s.deterministic_time
        if st == cp_model.OPTIMAL and any(phi[c] for c in cand):
            opt = len(sol1)
            m.Add(sum(x.values()) == opt)
            m.Minimize(sum(phi[c] * x[c] for c in cand if phi[c]))
            s1 = set(sol1)
            m.ClearHints()
            for c in cand:
                m.AddHint(x[c], 1 if c in s1 else 0)
            s2 = cp_model.CpSolver()
            s2.parameters.max_deterministic_time = PH2_DET
            s2.parameters.max_time_in_seconds = wall_limit
            s2.parameters.num_workers = 1
            s2.parameters.random_seed = seed
            st2 = s2.Solve(m)
            det += s2.deterministic_time
            if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                sol1 = [c for c in cand if s2.Value(x[c])]
        return fixed + sol1, name, len(cand), det, cut
    return sub




def _main(argv):
    import concurrent.futures as cf2
    import json as js
    import time as tm
    name = argv[0]
    which = argv[1] if len(argv) > 1 else "design"
    workers = int(argv[2]) if len(argv) > 2 else 6
    out = os.path.join(REPO, "build", "m3f-es")
    final = os.path.join(out, name + ".json")
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    w = (0.0, 0.0, 1.0, 0.0, 0.0)
    jobs = [(root, cell, w, 4.0, seed, 40.0, make_sub) for (root, cell) in cells_of("design") for seed in (1, 2, 3)]
    t0 = tm.perf_counter()
    with cf2.ProcessPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(run_one, *zip(*jobs)))
    os.makedirs(out, exist_ok=True)
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        js.dump({"name": name, "w": list(w), "scale": 4.0, "T": 40.0, "seeds": [1, 2, 3], "ph2_det": PH2_DET, "runs": runs}, f, sort_keys=True)
        f.write("\n")
    print("%s: %.0f s wall; %s" % (name, tm.perf_counter() - t0, summary(runs)), flush=True)


if __name__ == "__main__":
    _main(sys.argv[1:])
