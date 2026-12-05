"""RT: stronger non-learned OM planners in the RJ environment (docs/orders/rt-omplan-order.md).

OM (scripts/n2_gen.py gen_om) plans with its optimistic master and makes every unmade candidate of the plan before it
plans again. RS found every master solve FEASIBLE at det 30 on the 250-run cells, with plans larger than the budget
left. The planners here change only how the plan is made; what OM knows (the table, the made rows) is unchanged:

  det   the master's deterministic time (one worker, so the solve is the same on any machine and any load)
  cap   the plan may use at most the budget left (L - attempts so far) of unmade candidates
  det2  a second stage: keep the first stage's runs and use the fewest unmade candidates, then the least price

master() with cap off and det2 0 builds OM's model in OM's order and solves it with OM's parameters, so gen_om_x with
BASE is gen_om (a guard of the official run: the base arms equal RS's rows). Nothing here learns.
"""
from collections import defaultdict
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_env as E
import gen_oracle as O

A, G, L = E.A, E.G, E.L
TAU, SDET = O.OM_ARGS["tau"], O.OM_ARGS["sdet"]
BASE = dict(det=O.OM_ARGS["det"], cap=False, det2=0.)
PLANNERS = {"base": BASE,
            "S": dict(det=300., cap=False, det2=0.),          # ten times the master's time
            "C": dict(det=30., cap=True, det2=0.),            # the plan fits the budget left
            "F": dict(det=30., cap=False, det2=30.),          # runs first, then the fewest new candidates
            "X": dict(det=300., cap=True, det2=30.)}          # all three


def master(k, tau, hint, det, pen, cap=None, det2=0.):
    """n2_gen.om_master with cap and det2 (module doc): (made used, unmade used, runs routed, status, clauses, info).
    info: the first stage's status and runs, the second stage's status and unmade used (None when it did not run)."""
    from ortools.sat.python import cp_model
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
    clauses = 0
    for a in made:
        for b in sorted(k.conf(a)):
            if a < b:
                m.AddBoolOr([x[a].Not(), x[b].Not()])
                clauses += 1
    kids = defaultdict(list)          # a candidate of B -> the candidates with it as parent (itself included)
    for c in sorted(every):
        if k.P[c] is not None:
            kids[k.P[c]].append(c)
    for c in unmade:
        for pe in sorted(k.conf(k.P[c])):
            if k.K[pe]:
                continue
            for e in kids.get(pe, ()):
                if e in y and e < c:
                    continue          # a pair of unmade candidates is added once, from the smaller id
                if G.q_of(k, c, e) >= tau:
                    m.AddBoolOr([y[c].Not(), every[e].Not()])
                    clauses += 1
    inst, old, new_of = k.instance()
    loads = {}
    for (j, tray, own, terms, capa, closed) in inst.fill_rows:
        if closed:
            m.Add(x[old[j]] == 0)
            continue
        ds = inst.sur.spec_of(j)["ds"]
        by = {}
        for i in sorted(terms):
            by.setdefault(inst.run_of[i], []).append(i)
        expr = []
        for r, cs in sorted(by.items()):
            if (r, tray, ds) not in loads:
                u = m.NewBoolVar("u")
                m.Add(u == sum(x[old[i]] for i in cs))
                loads[(r, tray, ds)] = u
            expr.append(int(round(terms[cs[0]] * 1000)) * loads[(r, tray, ds)])
        m.Add(int(round(own * 1000)) + sum(expr) <= int(capa * 1000 + 1e-6)).OnlyEnforceIf(x[old[j]])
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
    return ux, uy, len(ux) + len(uy), status, clauses, info


def gen_om_x(k, L_, tau, det, sdet, cap=False, det2=0., path=None):
    """n2_gen.gen_om with master() above (module doc). Returns (the first L_ it made, its path). The path is appended
    to `path` when given, so a caller keeps it when the environment ends the plan midway (gen_env.BudgetDone)."""
    sol, hint = list(k.sol_b), list(k.sol_b)
    path = [] if path is None else path
    while len(k.order) < L_:
        bp = G.by_parent(k, sol)
        pen = {c: -G.exp_block(k, c, bp)[0] for c in k.X if c not in k.made and k.P[c] is not None}
        left = L_ - len(k.order)
        t = time.perf_counter()
        ux, uy, val, st, clauses, info = master(k, tau, hint, det, pen, left if cap else None, det2)
        rec = dict(made=len(k.order), left=left, master=val, used=len(uy), master_status=st,
                   master_s=round(time.perf_counter() - t, 2), **info)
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
        hint = chosen
        rec.update(routed=len(sol), status=sinfo["status"], clauses=clauses, legalized=sinfo["legalized"])
    return k.order[:L_], path


class NoLearned:
    """The learned table of an arm that must never need it (OM-TA: the slots without a u1 candidate are dropped)."""

    def get(self, key):
        raise RuntimeError("an arm with the true table asked the learned one")


def plan_run(env, meta, qtab, planner, drop=()):
    """gen_oracle.om_run with gen_om_x and a planner of PLANNERS: (the last state, the planner's path). The last path
    entry is the plan the budget ended (its routed is missing)."""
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
            gen_om_x(k, env.budget, TAU, sdet=SDET, path=path, **PLANNERS[planner])
    except E.BudgetDone:
        pass
    return k.state, path
