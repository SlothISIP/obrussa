"""Assignment baselines over a K-1 candidate pool (docs/orders/m0a-baselines-order.md).
Standard library, ortools (CP-SAT), scipy (HiGHS) and networkx-free.

An instance is a pool (CandidatePool) and its pair table (PairwiseCandidates --all). A solution F is a set of
candidates, at most one per run (port pair). F is valid when every run of F passes recheck(r | F) of the exact
surrogate (rl/assign_surrogate.py, G2-checked against the verifier): the whole-document verdict. Value: the
number of runs (routed), then the sum of the solver's own path score S (cost). Every method reads the same pool.

  greedy(inst, order)        queue order first fit: for each run in `order` the lowest-S candidate accepted by the
                             surrogate given those accepted before. The legalizer then drops runs that fail the
                             recheck (only possible when C-FILL binds).
  random_orders(inst, n, s)  n seeded random run orders through greedy.
  pathfinder(inst, ...)      negotiated congestion over the pool: every iteration each run re-picks its cheapest
                             candidate under (S/S0) * (1 + history) * (1 + pf * conflicts with the others' choices);
                             the best legal solution any iteration reached is kept (after the legalizer).
  cpsat(inst, ...)           exact: maximize routed, then minimize cost, one worker, fixed seed.
  colgen(inst, ...)          Dantzig-Wolfe over the fixed pool: LP master with run rows and a clique cover of the
                             conflict graph, columns priced in by reduced cost, then an LP dive. Reports the LP bound.

Nothing here draws a path or makes a coordinate: a candidate is an id in the pool."""
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assign_surrogate import Surrogate, load_pairs, load_pool  # noqa: E402


class Instance:
    def __init__(self, pool, pairs, subset=None):
        """pool, pairs: parsed files. subset: an iterable of run (port pair) indices to keep, or None for all."""
        self.pool = pool
        self.pairs = pairs
        self.sur = Surrogate(pool, pairs)
        cands = pool["cands"]
        keep = None if subset is None else set(subset)
        self.ids = [c["id"] for c in cands if keep is None or c["pair"] in keep]
        self.run_of = {c["id"]: c["pair"] for c in cands}
        self.score = {c["id"]: c["S"] for c in cands}
        self.length = {c["id"]: c["L"] for c in cands}
        self.bends = {c["id"]: c["B"] for c in cands}
        self.runs = sorted({self.run_of[i] for i in self.ids})
        self.by_run = {r: [i for i in self.ids if self.run_of[i] == r] for r in self.runs}
        for r in self.runs:
            self.by_run[r].sort(key=lambda c: (self.score[c], c))
        idset = set(self.ids)
        self.conf = {i: set() for i in self.ids}
        for a in self.ids:
            for b in self.ids:
                if a < b and self.run_of[a] != self.run_of[b]:
                    if not (pairs[(a, b)][0] and pairs[(b, a)][0]):
                        self.conf[a].add(b)
                        self.conf[b].add(a)
        self.n_conflicts = sum(len(v) for v in self.conf.values()) // 2
        self.fill_rows = self._fill_rows(idset)

    # -- C-FILL -------------------------------------------------------------------------------------------------
    def _fill_rows(self, idset):
        """Linear rows of the C-FILL recheck that can bind at all. One row per (candidate j, tray t of j): the sum of
        the areas on t (j's own plus every other run's candidate whose members at j's step hold t) may not exceed
        (limit_j + eps) * A_t when j is chosen. A row whose worst case (the largest area of each other run)
        stays under the edge is dropped: it can never bind."""
        sur = self.sur
        holders = {}  # (ds key, tray) -> [(candidate, area)] the candidates whose members at that step hold the tray
        for i in self.ids:
            area = sur.spec_of(i)["area"]
            for ds, mem in sur.cands[i]["fill"]["mem"].items():
                for tray in mem:
                    holders.setdefault((ds, tray), []).append((i, area))
        rows = []
        for j in self.ids:
            sj = sur.spec_of(j)
            edge = sj["limit"] + sur.eps
            for en in sur.cands[j]["fill"]["own"]:
                cap = edge * en["A"]
                terms = {i: a for i, a in holders.get((sj["ds"], en["c"]), []) if self.run_of[i] != self.run_of[j]}
                per_run = {}
                for i, a in terms.items():
                    per_run[self.run_of[i]] = max(per_run.get(self.run_of[i], 0.0), a)
                worst = sj["area"] + sum(per_run.values())
                if en["closed"] or worst > cap:
                    rows.append((j, en["c"], sj["area"], terms, cap, bool(en["closed"])))
        return rows

    # -- evaluation ---------------------------------------------------------------------------------------------
    def recheck_ok(self, final):
        res = self.sur.recheck(final)
        return {c: ok for c, (ok, _why) in res.items()}

    def legalize(self, final):
        """Drop runs that fail the whole-document recheck, worst first, until every remaining run passes. A set without pair
        failures rests on C-FILL alone and is kept as running sums (FillLedger); any other set is rechecked per dropped run."""
        led = self.sur.fill_ledger(final)
        if led is None:
            return self._legalize_by_recheck(final)
        while True:
            bad = [c for c in led.kept if led.fails(c)]
            if not bad:
                return list(led.kept)
            # the run with the largest score first: it is the one a re-route would have to give up last
            bad.sort(key=lambda c: (-self.score[c], c))
            led.drop(bad[0])

    def _legalize_by_recheck(self, final):
        final = list(final)
        while True:
            ok = self.recheck_ok(final)
            bad = [c for c in final if not ok[c]]
            if not bad:
                return final
            # the run with the largest score first: it is the one a re-route would have to give up last
            bad.sort(key=lambda c: (-self.score[c], c))
            final.remove(bad[0])

    def evaluate(self, final):
        """{routed, cost, length, bends, valid} of a solution. Valid = every run passes recheck(r | F)."""
        final = list(final)
        assert len({self.run_of[c] for c in final}) == len(final), "two candidates of one run"
        ok = self.recheck_ok(final) if final else {}
        return {"routed": len(final), "cost": sum(self.score[c] for c in final),
                "length": sum(self.length[c] for c in final), "bends": sum(self.bends[c] for c in final),
                "valid": all(ok.values())}

    def independent(self, final):
        f = list(final)
        return all(b not in self.conf[a] for a, b in itertools.combinations(f, 2))


# -- greedy -----------------------------------------------------------------------------------------------------
def greedy(inst, order):
    acc = []
    for r in order:
        if r not in inst.by_run:
            continue
        for c in inst.by_run[r]:
            if inst.sur.check(c, acc)[0]:
                acc.append(c)
                break
    return inst.legalize(acc)


def random_orders(inst, n, seed):
    import random
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        order = list(inst.runs)
        rnd.shuffle(order)
        out.append(greedy(inst, order))
    return out


# -- PathFinder -------------------------------------------------------------------------------------------------
def pathfinder(inst, iters=100, pf0=0.5, pf_growth=1.3, hist_gain=0.2, seed=None):
    """Negotiated congestion (McMurchie and Ebeling) over the pool. Deterministic. Runs are rerouted in queue
    order each iteration. A candidate's conflict count is measured against the other runs' current picks. After
    each iteration the picks are legalized (drop the most conflicted run until independent, then first-fit the
    dropped runs back) and the best legal solution is kept."""
    s0 = sum(inst.score[c] for c in inst.ids) / max(1, len(inst.ids))
    hist = {c: 0.0 for c in inst.ids}
    pick = {r: inst.by_run[r][0] for r in inst.runs}
    best = []
    best_it = -1
    for it in range(iters):
        pf = pf0 * pf_growth ** it
        for r in inst.runs:
            others = [pick[q] for q in inst.runs if q != r]
            oset = set(others)
            bestc, bestcost = None, None
            for c in inst.by_run[r]:
                k = len(inst.conf[c] & oset)
                cost = (inst.score[c] / s0) * (1.0 + hist[c]) * (1.0 + pf * k)
                if bestcost is None or cost < bestcost - 1e-12:
                    bestc, bestcost = c, cost
            pick[r] = bestc
        chosen = [pick[r] for r in inst.runs]
        cset = set(chosen)
        clash = {c: len(inst.conf[c] & cset) for c in chosen}
        for c in chosen:
            hist[c] += hist_gain * clash[c]
        legal = _legalize_picks(inst, chosen, clash)
        if len(legal) > len(best):
            best, best_it = legal, it
        if not any(clash.values()):
            break
    return inst.legalize(best), {"iterations": it + 1, "best_iteration": best_it}


def _legalize_picks(inst, chosen, clash):
    keep = list(chosen)
    while True:
        cs = set(keep)
        worst = None
        for c in keep:
            k = len(inst.conf[c] & cs)
            if k and (worst is None or (k, inst.score[c], c) > worst[0]):
                worst = ((k, inst.score[c], c), c)
        if worst is None:
            break
        keep.remove(worst[1])
    # first fit the dropped runs back, in queue order
    have = {inst.run_of[c] for c in keep}
    for r in inst.runs:
        if r in have:
            continue
        for c in inst.by_run[r]:
            if inst.sur.check(c, keep)[0]:
                keep.append(c)
                have.add(r)
                break
    return keep


# -- CP-SAT -----------------------------------------------------------------------------------------------------
def cpsat(inst, time_limit=600.0, seed=1, workers=1, cost_pass=True):
    """Two passes: (1) maximize the number of routed runs; (2) with that number fixed, minimize the summed score.
    Returns (solution, info). info carries status, bound, wall and deterministic time per pass (pass1_count, pass2_cost)."""
    from ortools.sat.python import cp_model

    def build(fix_count=None):
        m = cp_model.CpModel()
        x = {c: m.NewBoolVar("x%d" % c) for c in inst.ids}
        for r in inst.runs:
            m.Add(sum(x[c] for c in inst.by_run[r]) <= 1)
        for a in inst.ids:
            for b in inst.conf[a]:
                if a < b:
                    m.AddBoolOr([x[a].Not(), x[b].Not()])
        # C-FILL. The area of a run does not depend on its candidate, and at most one candidate of a run is chosen,
        # so the load run r puts on tray t at step d is a_r * U[r, t, d] with U the 0/1 sum of that run's candidates
        # whose members at step d hold t. One shared U per (r, t, d); a row has one term per run, not per candidate.
        U = {}

        def load_var(r, tray, ds, cs):
            key = (r, tray, ds)
            if key not in U:
                u = m.NewBoolVar("u%d_%s_%s" % (r, tray[-6:], ds))
                m.Add(u == sum(x[i] for i in cs))
                U[key] = u
            return U[key]

        for (j, tray, own, terms, cap, closed) in inst.fill_rows:
            if closed:
                m.Add(x[j] == 0)
                continue
            ds = inst.sur.spec_of(j)["ds"]
            by = {}
            for i in terms:
                by.setdefault(inst.run_of[i], []).append(i)
            expr = []
            for r, cs in by.items():
                areas = {round(terms[i], 6) for i in cs}
                assert len(areas) == 1, "one run, two areas"
                expr.append(int(round(terms[cs[0]] * 1000)) * load_var(r, tray, ds, cs))
            # scaled to 1e-3 mm^2 integers; the cap is rounded down (the verdict's margin is far wider, see G2 closest)
            m.Add(int(round(own * 1000)) + sum(expr) <= int(cap * 1000 + 1e-6)).OnlyEnforceIf(x[j])
        if fix_count is not None:
            m.Add(sum(x.values()) == fix_count)
        return m, x

    def solve(m, x, objective):
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = time_limit
        s.parameters.num_workers = workers
        s.parameters.random_seed = seed
        t0 = time.perf_counter()
        if objective == "count":
            m.Maximize(sum(x.values()))
        else:
            m.Minimize(sum(int(round(inst.score[c])) * x[c] for c in inst.ids))
        st = s.Solve(m)
        wall = time.perf_counter() - t0
        sol = [c for c in inst.ids if s.Value(x[c])] if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else []
        return s, st, sol, wall

    info = {}
    m, x = build()
    s, st, sol, wall = solve(m, x, "count")
    info["pass1_count"] = {"status": s.StatusName(st), "objective": s.ObjectiveValue(), "bound": s.BestObjectiveBound(),
                     "wall": wall, "det_time": s.deterministic_time, "conflicts": s.num_conflicts}
    if cost_pass and st == cp_model.OPTIMAL:
        m2, x2 = build(fix_count=len(sol))
        s2, st2, sol2, wall2 = solve(m2, x2, "cost")
        info["pass2_cost"] = {"status": s2.StatusName(st2), "objective": s2.ObjectiveValue(), "bound": s2.BestObjectiveBound(),
                        "wall": wall2, "det_time": s2.deterministic_time}
        if st2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            sol = sol2
    return sol, info


# -- column generation over the fixed pool -----------------------------------------------------------------------
def clique_cover(inst):
    """A clique cover of the conflict edges: every conflicting pair lies in some returned clique. Greedy: grow a
    clique from the first uncovered edge by the common neighbour of most uncovered edges."""
    uncovered = {(a, b) for a in inst.ids for b in inst.conf[a] if a < b}
    cliques = []
    while uncovered:
        a, b = min(uncovered)
        clique = [a, b]
        cand = (inst.conf[a] & inst.conf[b])
        while cand:
            # the neighbour that covers the most uncovered edges to the clique, ties by id
            def gain(v):
                return sum((min(v, u), max(v, u)) in uncovered for u in clique)
            v = max(sorted(cand), key=gain)
            clique.append(v)
            cand = cand & inst.conf[v]
        for u, v in itertools.combinations(clique, 2):
            uncovered.discard((min(u, v), max(u, v)))
        cliques.append(sorted(clique))
    return cliques


def colgen(inst, max_iter=200):
    """LP master (max sum lambda) with run rows and clique rows, columns generated by reduced cost. C-FILL rows
    are added as knapsack rows on the LP as well. Returns (integer solution from an LP dive, info with the LP
    bound). The bound is the full-pool LP optimum: column generation converges to it."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix

    cliques = clique_cover(inst)
    idx = {c: k for k, c in enumerate(inst.ids)}
    rows_run = list(inst.runs)
    n = len(inst.ids)
    m_rows = len(rows_run) + len(cliques) + len(inst.fill_rows)
    A = lil_matrix((m_rows, n))
    b = np.zeros(m_rows)
    for ri, r in enumerate(rows_run):
        for c in inst.by_run[r]:
            A[ri, idx[c]] = 1.0
        b[ri] = 1.0
    for ci, cl in enumerate(cliques):
        for c in cl:
            A[len(rows_run) + ci, idx[c]] = 1.0
        b[len(rows_run) + ci] = 1.0
    for fi, (j, _t, own, terms, cap, closed) in enumerate(inst.fill_rows):
        row = len(rows_run) + len(cliques) + fi
        big = own + sum(terms.values())
        if closed:
            A[row, idx[j]] = 1.0
            b[row] = 0.0
            continue
        # own*x_j + sum a_i x_i <= cap + big*(1 - x_j)   ->   (own + big) x_j + sum a_i x_i <= cap + big
        A[row, idx[j]] = own + big
        for i, a in terms.items():
            A[row, idx[i]] = a
        b[row] = cap + big
    A = A.tocsr()
    t0 = time.perf_counter()
    active = {inst.by_run[r][0] for r in inst.runs}  # restricted master: the best candidate of each run
    it = 0
    lp = None
    while True:
        it += 1
        cols = sorted(active, key=lambda c: idx[c])
        sub = A[:, [idx[c] for c in cols]]
        lp = linprog(-np.ones(len(cols)), A_ub=sub, b_ub=b, bounds=(0, 1), method="highs")
        y = -lp.ineqlin.marginals  # duals of the <= rows, >= 0
        red = A.T @ y
        add = [c for c in inst.ids if c not in active and 1.0 - red[idx[c]] > 1e-9]
        if not add or it >= max_iter:
            break
        active.update(add)
    bound = -lp.fun
    t_lp = time.perf_counter() - t0
    # LP dive over the whole pool: fix the largest fractional column to 1, drop its conflicts, re-solve
    fixed, dead = [], set()
    while True:
        free = [c for c in inst.ids if c not in dead and c not in fixed
                and inst.run_of[c] not in {inst.run_of[f] for f in fixed}]
        if not free:
            break
        cols = free
        sub = A[:, [idx[c] for c in cols]]
        rhs = b - A[:, [idx[f] for f in fixed]].sum(axis=1).A1 if fixed else b
        if (rhs < -1e-9).any():
            break
        lp2 = linprog(-np.ones(len(cols)), A_ub=sub, b_ub=rhs, bounds=(0, 1), method="highs")
        if lp2.status != 0 or -lp2.fun < 1e-9:
            break
        v = lp2.x
        k = int(np.argmax(v))
        if v[k] < 1e-9:
            break
        pick = cols[k]
        fixed.append(pick)
        dead |= inst.conf[pick]
    sol = inst.legalize(fixed)
    return sol, {"lp_bound": bound, "cliques": len(cliques), "pricing_iterations": it, "columns": len(active),
                 "t_lp": t_lp, "wall": time.perf_counter() - t0}


def load_instance(pool_name, pairs_name, er_dir, subset=None):
    p = load_pool(os.path.join(er_dir, "pool.%s.json" % pool_name))
    t, _ = load_pairs(os.path.join(er_dir, "pairs.%s.json" % pairs_name))
    return Instance(p, t, subset)
