"""SB: the OM master's relaxations tightened one at a time (docs/orders/sb-tighten500-order.md).

RW, RZ and SA kept an oracle room of about 17 runs (1.2 %) over the best of six non-learned planners on the three
500-run cells, and RX put it in the structure share: under the u1 truth for every pair it asks (table TA), X100 and
X30E only reach the best of the six L arms. SA's post-hoc readings point at three relaxations of gen_omplan.master:

  h   every master after the first is hinted with the planner's current solution (sol, the environment's routed
      state) instead of the previous plan's candidates (gen_omplan.gen_om_x, `hint = chosen`). RZ's later X100
      masters returned fewer runs than the state 51 times in 56.
  f   an unmade candidate gets its C-FILL rows from its u1 data, and every candidate's rows count the unmade
      candidates' loads too. gen_omplan.master has the rows of the made candidates over made holders only.
  p   every true failing pair (the u1 table) with an unmade candidate in it is a clause. gen_omplan.master asks only
      the pairs whose parents conflict, and the table's verdict on those (N-3's geometric verdict first where the two
      paths are known: n4_learn.q_learn).

PLANNERS composes them on X100 (det 100, the cap, det2 30; gen_omcost.ARMS): X100 (none: gen_omplan.gen_om_x
itself), X100h, X100hf and X100hfp. f and p read the u1 truth and so run on the TA table only; with both the master
is the u1 pool's model of the planner's candidates (the ALL* model) with the budget cap and the price. With f the
C-FILL rows are written as one load sum per tray (sum_encoding: the same rows in integers, two terms a row); without
it they are gen_omplan's (loads_encoding), so X100h's master is gen_omplan's model with another hint. What changes is
only the model a master solves and the hint of a later master: the candidates, the prices, the det, the seed, the
order a plan is made in, the stop rule and the environment are gen_omplan's. Nothing here learns.
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_omcost as C
import gen_omplan as P

E, G, L = P.E, P.G, P.L
TAU, SDET = P.TAU, P.SDET
X100 = C.ARMS["X100"]
PLANNERS = {"X100": "", "X100h": "h", "X100hf": "hf", "X100hfp": "hfp"}
TRUTH = "fp"                          # the tightenings that read the u1 truth


class Truth:
    """What f and p read, in environment ids: a present slot's u1 candidate and its u1 failing pairs. n counts the
    reads (a row's guard: a planner with f or p read it)."""

    def __init__(self, cands, adj, run_of):
        """cands: environment id -> its u1 candidate, the slots with one; adj: the u1 table's failing pairs by u1 id,
        either way round (n1_arms.adjacency); run_of: environment id -> run."""
        self._cands, self._adj, self.run_of = cands, adj, run_of
        self.uid = {c: x["id"] for c, x in cands.items()}
        back = defaultdict(list)
        for c in sorted(self.uid):
            back[self.uid[c]].append(c)
        self.back = dict(back)
        self.n = Counter()

    @classmethod
    def of_env(cls, env):
        """The u1 backend's truth for an environment's slots (gen_env; the slots with no u1 candidate are left out)."""
        b = env.backend
        return cls({c: b.at[k] for c, k in enumerate(env.dc.keys) if k in b.at}, b.adj, env.dc.run_of)

    def data(self, c):
        self.n["data"] += 1
        return self._cands[c]

    def fails(self, c):
        """The present candidates of other runs with a failing u1 row with c (either direction), increasing."""
        self.n["fails"] += 1
        out = set()
        for ue in self._adj.get(self.uid[c], ()):
            for e in self.back.get(ue, ()):
                if self.run_of[e] != self.run_of[c]:
                    out.add(e)
        return sorted(out)


def spec_fn(pool):
    """spec_of(c) of assign_surrogate.Surrogate for a pool's header (its pairs' specs)."""
    specs, ports = pool["specs"], pool["pairs"]
    return lambda run: specs[ports[run]["spec"]]


def fill_rows(ids, data_of, spec_of, run_of, eps):
    """assign_sparse.SparseInstance._fill_rows over the candidates `ids` (increasing), with each row's holders grouped
    by run instead of listed one by one: (rows, groups). A row is (j, tray, j's area, key, cap, closed) and
    groups[key] = [(run, its holders increasing), ...] in run order, key = (j's sample step, tray). data_of(c): the
    candidate's data (its fill); spec_of(run): the run's spec."""
    holders = {}
    for i in ids:
        area = spec_of(run_of[i])["area"]
        for ds, mem in data_of(i)["fill"]["mem"].items():
            for tray in mem:
                hs = holders.setdefault((ds, tray), [])
                if not hs or hs[-1][0] != i:
                    hs.append((i, area))
    per_run_max = {}
    for key, hs in holders.items():
        m = {}
        for i, a in hs:
            r = run_of[i]
            if a > m.get(r, 0.0):
                m[r] = a
        per_run_max[key] = (m, sum(m.values()))
    rows, used = [], set()
    for j in ids:
        sj = spec_of(run_of[j])
        edge = sj["limit"] + eps
        for en in data_of(j)["fill"]["own"]:
            cap = edge * en["A"]
            key = (sj["ds"], en["c"])
            m, total = per_run_max.get(key, ({}, 0.0))
            worst = sj["area"] + (total - m.get(run_of[j], 0.0))
            if not en["closed"] and abs(worst - cap) < 1e-6 * max(1.0, cap):
                worst = sj["area"] + sum(a for r, a in m.items() if r != run_of[j])   # the dense sum, order and all
            if en["closed"] or worst > cap:
                rows.append((j, en["c"], sj["area"], key, cap, bool(en["closed"])))
                used.add(key)
    groups = {}
    for key in used:
        by = defaultdict(list)
        for i, _a in holders.get(key, ()):
            by[run_of[i]].append(i)
        groups[key] = [(r, by[r]) for r in sorted(by)]
    return rows, groups


def build(k, tau, hint, pen, cap=None, truth=None, fill=False, pairs=False):
    """gen_omplan.master's model with f (fill) and p (pairs) read from truth: (model, every, y, price, stats). With
    both off it is gen_omplan.master's model in gen_omplan.master's order (a test compares the protos)."""
    from ortools.sat.python import cp_model
    if (fill or pairs) and truth is None:
        raise RuntimeError("a tightening that reads the u1 truth without it")
    made = sorted(k.made)
    unmade = [c for c in k.X if c not in k.made and k.P[c] is not None]   # a candidate without a parent has no prior
    m = cp_model.CpModel()
    x = {c: m.NewBoolVar("x%d" % c) for c in made}
    y = {c: m.NewBoolVar("y%d" % c) for c in unmade}
    every = dict(x)
    every.update(y)
    by_run = defaultdict(list)
    for c in sorted(every):
        by_run[k.run_of[c]].append(every[c])
    for r in sorted(by_run):
        m.AddAtMostOne(by_run[r])
    stats = dict(clauses=0, fill_rows=0, fill_terms=0, closed=0)
    for a in made:
        for b in sorted(k.conf(a)):
            if a < b:
                m.AddBoolOr([x[a].Not(), x[b].Not()])
                stats["clauses"] += 1
    if pairs:
        for c in unmade:
            for e in truth.fails(c):
                if e not in every or (e in y and e < c):
                    continue          # a candidate the planner does not have; a pair of unmade ones once
                m.AddBoolOr([y[c].Not(), every[e].Not()])
                stats["clauses"] += 1
    else:
        kids = defaultdict(list)      # a candidate of B -> the candidates with it as parent (itself included)
        for c in sorted(every):
            if k.P[c] is not None:
                kids[k.P[c]].append(c)
        for c in unmade:
            for pe in sorted(k.conf(k.P[c])):
                if k.K[pe]:
                    continue
                for e in kids.get(pe, ()):
                    if e in y and e < c:
                        continue      # a pair of unmade candidates is added once, from the smaller id
                    if G.q_of(k, c, e) >= tau:
                        m.AddBoolOr([y[c].Not(), every[e].Not()])
                        stats["clauses"] += 1
    if fill:
        pool = k._cell.union
        spec_of = spec_fn(pool)
        pub = pool["cands"]
        rows, groups = fill_rows(sorted(every), lambda c: pub[c] if c in k.made else truth.data(c), spec_of,
                                 k.run_of, pool["eps"])
    else:
        inst, old, _new = k.instance()
        pool = inst.pool
        spec_of = spec_fn(pool)
        rows, groups = fill_rows(inst.ids, lambda c: pool["cands"][c], spec_of, inst.run_of, pool["eps"])
        rows = [(old[j], tray, own, key, capa, closed) for (j, tray, own, key, capa, closed) in rows]
        groups = {key: [(r, [old[i] for i in cs]) for r, cs in g] for key, g in groups.items()}
    (sum_encoding if fill else loads_encoding)(m, rows, groups, every, k.run_of, spec_of, stats)
    price = {c: int(round(10 * (1.0 + pen.get(c, 0.0)))) for c in unmade}
    top = defaultdict(int)            # a solution uses one unmade candidate per run at most: big outweighs any price
    for c in unmade:
        top[k.run_of[c]] = max(top[k.run_of[c]], price[c])
    big = 1 + sum(top.values())
    if cap is not None:
        m.Add(sum(y.values()) <= cap)
    m.Maximize(big * sum(every.values()) - sum(price[c] * y[c] for c in unmade))
    hs = set(hint)
    for c in sorted(every):
        m.AddHint(every[c], 1 if c in hs else 0)
    return m, every, y, price, stats


def loads_encoding(m, rows, groups, every, run_of, spec_of, stats):
    """gen_omplan.master's C-FILL rows (assign_sparse.SparseInstance's): a 0/1 load per (run, tray, sample step) and
    one row per (j, tray): j's area plus the other runs' loads within the cap, enforced by j."""
    loads = {}
    for (j, tray, own, key, capa, closed) in rows:
        if closed:
            m.Add(every[j] == 0)
            stats["closed"] += 1
            continue
        ds = key[0]
        rj = run_of[j]
        expr = []
        for r, cs in groups[key]:
            if r == rj:
                continue
            if (r, tray, ds) not in loads:
                u = m.NewBoolVar("u")
                m.Add(u == sum(every[i] for i in cs))
                loads[(r, tray, ds)] = u
            expr.append(int(round(spec_of(r)["area"] * 1000)) * loads[(r, tray, ds)])
        m.Add(int(round(own * 1000)) + sum(expr) <= int(capa * 1000 + 1e-6)).OnlyEnforceIf(every[j])
        stats["fill_rows"] += 1
        stats["fill_terms"] += len(expr)
    stats["loads"] = len(loads)


def sum_encoding(m, rows, groups, every, run_of, spec_of, stats):
    """The same rows with one load sum per (sample step, tray): t = the holders' areas they route, and a row of j is
    t <= cap (j a holder) or t <= cap - j's area (j not one), enforced by j. With one candidate per run at most (the
    AtMostOne rows) j routes its run, so the other runs' loads are t less j's own share: the rows of loads_encoding,
    in integers. A row has two terms instead of one per run holding the tray (f's rows on f5-n500-s9: 6.4 M terms)."""
    tot = {}
    for (j, tray, own, key, capa, closed) in rows:
        if closed:
            m.Add(every[j] == 0)
            stats["closed"] += 1
            continue
        if key not in tot:
            hold = [i for _r, cs in groups[key] for i in cs]
            terms = [(int(round(spec_of(run_of[i])["area"] * 1000)), every[i]) for i in hold]
            t = m.NewIntVar(0, sum(a for a, _v in terms), "t")
            m.Add(t == sum(a * v for a, v in terms))
            tot[key] = (t, set(hold))
            stats["fill_terms"] += len(terms)
        t, hold = tot[key]
        m.Add(t <= int(capa * 1000 + 1e-6) - (0 if j in hold else int(round(own * 1000)))).OnlyEnforceIf(every[j])
        stats["fill_rows"] += 1
    stats["loads"] = len(tot)


def master(k, tau, hint, det, pen, cap=None, det2=0., truth=None, fill=False, pairs=False):
    """gen_omplan.master on build()'s model: (made used, unmade used, runs routed, status, clauses, info); info adds
    the model's size and the seconds it took to build."""
    from ortools.sat.python import cp_model
    t = time.perf_counter()
    m, every, y, price, stats = build(k, tau, hint, pen, cap, truth, fill, pairs)
    build_s = time.perf_counter() - t
    x = {c: v for c, v in every.items() if c not in y}
    made, unmade = list(x), list(y)                   # gen_omplan.master's orders: made increasing, unmade as in k.X
    s = cp_model.CpSolver()
    s.parameters.max_deterministic_time = det
    s.parameters.num_workers = 1
    s.parameters.random_seed = G.SEED
    st = s.Solve(m)
    ok = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    ux = [c for c in made if ok and s.Value(x[c])]
    uy = [c for c in unmade if ok and s.Value(y[c])]
    info = dict(status1=s.StatusName(st), runs1=len(ux) + len(uy), used1=len(uy), status2=None, used2=None)
    status = s.StatusName(st)
    if det2 and ok and uy:
        v1 = len(ux) + len(uy)
        m.Add(sum(every.values()) >= v1)
        m.ClearObjective()
        m2 = 1 + sum(price.values())          # the count first, then the price
        m.Minimize(sum((m2 + price[c]) * y[c] for c in unmade))
        m.ClearHints()
        first = set(ux) | set(uy)
        for c in sorted(every):
            m.AddHint(every[c], 1 if c in first else 0)
        s2 = cp_model.CpSolver()
        s2.parameters.max_deterministic_time = det2
        s2.parameters.num_workers = 1
        s2.parameters.random_seed = G.SEED
        st2 = s2.Solve(m)
        info["status2"] = s2.StatusName(st2)
        if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            ux = [c for c in made if s2.Value(x[c])]
            uy = [c for c in unmade if s2.Value(y[c])]
            info["used2"] = len(uy)
    info.update(build_s=round(build_s, 2), fill_rows=stats["fill_rows"], fill_terms=stats["fill_terms"],
                loads=stats["loads"], closed=stats["closed"])
    return ux, uy, len(ux) + len(uy), status, stats["clauses"], info


def gen_om_t(k, L_, tau, det, sdet, cap, det2, tight, truth=None, path=None):
    """gen_omplan.gen_om_x with the tightenings `tight` (letters of h, f, p): every master is master() above, and
    with h the master after a plan is hinted with the current solution. Returns (the first L_ it made, its path)."""
    if set(tight) - set("hfp"):
        raise KeyError(f"no tightening {tight}")
    sol, hint = list(k.sol_b), list(k.sol_b)
    path = [] if path is None else path
    while len(k.order) < L_:
        bp = G.by_parent(k, sol)
        pen = {c: -G.exp_block(k, c, bp)[0] for c in k.X if c not in k.made and k.P[c] is not None}
        left = L_ - len(k.order)
        t = time.perf_counter()
        ux, uy, val, st, clauses, info = master(k, tau, hint, det, pen, left if cap else None, det2, truth,
                                                "f" in tight, "p" in tight)
        rec = dict(made=len(k.order), left=left, master=val, used=len(uy), master_status=st,
                   master_s=round(time.perf_counter() - t, 2), hint_n=len(hint), **info)
        path.append(rec)
        if not uy:
            rec["routed"] = len(sol)
            break
        chosen = ux + uy
        cbp = G.by_parent(k, chosen)
        uy.sort(key=lambda c: (-G.exp_block(k, c, cbp)[0], c))
        for c in uy:
            k.make(c)
        s, sinfo = k.solve(sdet, sol)
        if len(s) >= len(sol):
            sol = s
        hint = list(sol) if "h" in tight else chosen
        rec.update(routed=len(sol), status=sinfo["status"], clauses=clauses, legalized=sinfo["legalized"])
    return k.order[:L_], path


def plan_run(env, meta, qtab, planner, drop=(), truth=None):
    """A planner of PLANNERS on the table qtab with the slots `drop` left out of the master (RX's TA drops the slots
    with no u1 candidate): (the last state, the path). X100 is gen_omplan.gen_om_x itself (RV's, RZ's and RX's
    rows); the others are gen_om_t. truth (a Truth) is required by f and p."""
    tight = PLANNERS[planner]
    if set(tight) & set(TRUTH) and truth is None:
        raise RuntimeError(f"{planner} reads the u1 truth")
    k = E.Known(env, meta, qtab)
    for c in drop:
        if c in k.X:
            k.X.remove(c)
            extra = k.extras_of.get(k.run_of[c])
            if extra and c in extra:
                extra.remove(c)
    path = []
    try:
        with L.learned():
            if not tight:
                P.gen_om_x(k, env.budget, TAU, X100["det"], SDET, X100["cap"], X100["det2"], path=path)
            else:
                gen_om_t(k, env.budget, TAU, X100["det"], SDET, X100["cap"], X100["det2"], tight, truth, path=path)
    except E.BudgetDone:
        pass
    return k.state, path


def cost(path):
    """The master's deterministic time a path was given (gen_omcost.spec_cost of X100)."""
    return sum(C.spec_cost(X100, x) for x in path)
