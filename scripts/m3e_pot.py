"""Parametrised potential for the plateau moves of B2 (docs/orders/m3e-potential-order.md section 4).
B2 solves each neighbourhood exactly and, among the optimal sub-solutions, takes whichever CP-SAT returns. The potential makes the
sub-model maximise  W * (routed runs) - sum_c phi(c) x_c  with  W = 1 + sum |phi|  so that the count stays exactly maximal and phi only
chooses between sub-solutions of the same count. phi(c) = round(SCALE * w . f(c)) for five features of a candidate c in the state of
the sub-solve (O: the candidates of the runs that are unrouted and outside the neighbourhood; L: the members of O that no fixed pick
blocks, i.e. that the neighbourhood alone keeps from being routable):
    kill   |conf(c) & O|                          the hand potential of M-3d section 10.11 (w = (1, 0, 0, 0, 0))
    live   |conf(c) & L|                          the same, only for the candidates a move of the neighbourhood could still free
    frag   sum over u in conf(c) & L of 1 / (live candidates of u's run)    blocking a run's last live options counts most
    churn  |conf(c) & current picks of the neighbourhood's runs|                     how much c disturbs the picks it replaces
    deg    |conf(c)|                                     how much room c takes in the whole instance
With w = (1, 0, 0, 0, 0) and SCALE 1 the sub-model is that of scripts/m3d_probe_tie.py.

  python scripts/m3e_pot.py eval <name> --out <dir> [--w w1 .. w5 | --b2] [--scale 4] [--T 40] [--seeds 1 2 3] [--cells design|screen] [--workers 5]
      one run (clock-free in iterations, limited by the CPU time of the iterations: --T seconds) per cell and seed; writes <dir>/<name>.json
  python scripts/m3e_pot.py cmp <dir> <a> <b> [T ...]       paired difference b - a of the routed count at CPU time T per cell (design cells)
Design and screen cells only; the fresh cells of build/m3e (seeds 16-19) are not offered here."""
import concurrent.futures as cf
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

NAMES = ("kill", "live", "frag", "churn", "deg")
CHECK_T = (10, 15, 20, 30, 40, 50)
_CACHE = {}


class _Stop(Exception):
    pass


def features(inst, cur, free, cand, fset):
    """{c: (kill, live, frag, churn, deg)} for the candidates `cand` of the sub-solve of neighbourhood `free` at picks `cur`."""
    routed = {inst.run_of[c] for c in cur}
    outside = set()
    for r in inst.runs:
        if r not in routed and r not in free:
            outside.update(inst.by_run[r])
    live = {u for u in outside if inst.conf[u].isdisjoint(fset)}
    n_live = {}
    for u in live:
        r = inst.run_of[u]
        n_live[r] = n_live.get(r, 0) + 1
    mine = {c for c in cur if inst.run_of[c] in free}
    out = {}
    for c in cand:
        cf_ = inst.conf[c]
        lv = cf_ & live
        out[c] = (len(cf_ & outside), len(lv), sum(1.0 / n_live[inst.run_of[u]] for u in lv), len(cf_ & mine), len(cf_))
    return out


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
        if w is None:
            m.Maximize(sum(x.values()))
        else:
            ft = features(inst, cur, free, cand, fset)
            phi = {c: int(round(scale * sum(wi * fi for wi, fi in zip(w, ft[c])))) for c in cand}
            big = 1 + sum(abs(v) for v in phi.values())
            m.Maximize(big * sum(x.values()) - sum(phi[c] * x[c] for c in cand if phi[c]))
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
    return sub


def _cell(root, cell):
    """(inst, prep, start) of a cell, cached in the process; the start solution (deterministic, 8 s) is kept on disk."""
    import as1
    import assign_lns as L
    import assign_scale as S
    key = (root, cell)
    if key not in _CACHE:
        inst, _, _ = as1.load_cell(root, cell)
        prep = L.prepare(inst)
        p = os.path.join(REPO, "build", "m3e-es", "start-%s-%s.json" % (root.replace("/", "_"), cell))
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                start = json.load(f)
        else:
            start, _ = S.min_kill(inst, "mk")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(list(start), f)
            os.replace(p + ".tmp", p)
        _CACHE[key] = (inst, prep, start)
        while len(_CACHE) > 1:                                        # one cell is ~2.7 GB in a worker; four of them in five workers filled the machine
            _CACHE.pop(next(iter(_CACHE)))
    return _CACHE[key]


def run_one(root, cell, w, scale, seed, T, make=None):
    """One run: B2 (w None) or the potential w, from the cell's start solution, until the iterations have used T CPU seconds.
    `make` builds the sub-solver of w (default: make_sub; scripts/m3e_pot2.py passes its eight-feature one).
    Returns {cell, seed, start, curve [[cpu, routed, gain, changed], ...], iters}."""
    import assign_lns2 as L2
    import m3b_run as B
    import m3d_run as R
    cfg, _ = R.load_frozen()
    inst, prep, start = _cell(root, cell)
    curve = []
    c0 = time.process_time()

    def on_iter(d):
        cpu = time.process_time() - c0
        curve.append([round(cpu, 4), len(d["cur"]), int(d["gain"]), bool(d["changed"])])
        if cpu >= T:
            raise _Stop()
    sub = None if w is None else (make or make_sub)(w, scale)
    try:
        L2.lns2(inst, float("inf"), cfg["k"], cfg["n_draw"], L2.Cover(inst), seed, start=start, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL,
                prep=prep, sub=sub, on_iter=on_iter)
    except _Stop:
        pass
    return {"cell": cell, "root": root, "seed": seed, "start": len(start), "curve": curve, "iters": len(curve)}


def cells_of(which):
    """design: the twelve spent cells of M-3c section 4.3; screen: the twelve cells of seeds 12-15 (read once by M-3d, spent)."""
    import m3d_run as R
    if which == "design":
        return list(R.SPENT)
    if which == "screen":
        return [("build/m3c", c) for c in R.JUDGING]
    sys.exit("cells %r are not available here" % which)


def routed_at(curve, T):
    """The routed count after the last iteration that ended within T CPU seconds (the start count before the first)."""
    r = None
    for cpu, n, _, _ in curve:
        if cpu > T:
            break
        r = n
    return r


def opt(rest, name, default, cast=int):
    if name in rest:
        i = rest.index(name)
        v = cast(rest[i + 1])
        del rest[i:i + 2]
        return v
    return default


def cmd_eval(a):
    if not a:
        sys.exit(__doc__)
    name, rest = a[0], list(a[1:])
    out = opt(rest, "--out", None, str)
    scale = opt(rest, "--scale", 4, float)
    T = opt(rest, "--T", 40.0, float)
    workers = opt(rest, "--workers", 5)
    which = opt(rest, "--cells", "design", str)
    b2 = "--b2" in rest
    if b2:
        rest.remove("--b2")
    w = None
    if "--w" in rest:
        i = rest.index("--w")
        w = [float(x) for x in rest[i + 1:i + 1 + len(NAMES)]]
        del rest[i:i + 1 + len(NAMES)]
    seeds = [1, 2, 3]
    if "--seeds" in rest:
        i = rest.index("--seeds")
        seeds = [int(x) for x in rest[i + 1:]]
        del rest[i:]
    if rest or out is None or (b2 == (w is not None)):
        sys.exit(__doc__)
    final = os.path.join(out, name + ".json")
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    cells = cells_of(which)
    t0 = time.perf_counter()
    jobs = [(root, cell, w, scale, seed, T) for (root, cell) in cells for seed in seeds]
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(run_one, *zip(*jobs)))
    os.makedirs(out, exist_ok=True)
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"name": name, "w": w, "scale": scale, "T": T, "seeds": seeds, "runs": runs}, f, sort_keys=True)
        f.write("\n")
    table = summary(runs)
    print("%s: %.0f s wall; %s" % (name, time.perf_counter() - t0, table), flush=True)
    return 0


def summary(runs, ts=CHECK_T):
    import statistics as st
    parts = []
    for T in ts:
        v = [routed_at(r["curve"], T) for r in runs if r["curve"] and r["curve"][-1][0] >= T]
        if v:
            parts.append("T%d %.2f" % (T, st.mean(v)))
    parts.append("its %.0f" % st.mean(r["iters"] for r in runs))
    return "  ".join(parts)


def load(out, name):
    with open(os.path.join(out, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def cmd_cmp(a):
    import statistics as st
    import m3d_diag as D
    if len(a) < 3:
        sys.exit(__doc__)
    out, na, nb = a[:3]
    ts = [float(x) for x in a[3:]] or [15, 30, 40]
    A, Bn = load(out, na), load(out, nb)
    for T in ts:
        per = {}
        for r in A["runs"]:
            per.setdefault(r["cell"], [None, None])[0] = (r["seed"], routed_at(r["curve"], T))
        da, db = {}, {}
        for tag, d in ((0, da), (1, db)):
            for r in (A, Bn)[tag]["runs"]:
                v = routed_at(r["curve"], T)
                if v is not None and r["curve"][-1][0] >= T:
                    d.setdefault(r["cell"], []).append(v)
        cells = sorted(set(da) & set(db))
        dif = [st.mean(db[c]) - st.mean(da[c]) for c in cells]
        lo, hi = D.bootstrap_interval(dif)
        fam = {}
        for c, x in zip(cells, dif):
            fam.setdefault(c.split("-")[0], []).append(x)
        print("T%-3g %s %.2f -> %s %.2f   diff %+.2f [%+.2f, %+.2f]  up/same/down %d/%d/%d   %s" % (
            T, na, st.mean(st.mean(da[c]) for c in cells), nb, st.mean(st.mean(db[c]) for c in cells), st.mean(dif), lo, hi,
            sum(1 for x in dif if x > 1e-9), sum(1 for x in dif if abs(x) <= 1e-9), sum(1 for x in dif if x < -1e-9),
            " ".join("%s %+.2f" % (f, st.mean(v)) for f, v in sorted(fam.items()))), flush=True)
    return 0


def main(a):
    if a[:1] == ["eval"]:
        return cmd_eval(a[1:])
    if a[:1] == ["cmp"]:
        return cmd_cmp(a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
