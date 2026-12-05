"""Assignment baselines that scale (docs/orders/m0b-scale-order.md): the methods of rl/assign_methods.py rewritten so that
a step costs what it touches (the edges of the conflict graph it uses), and the ones M-0a did not have.
Standard library, ortools (CP-SAT). They read a SparseInstance (rl/assign_sparse.py) or an Instance, both give the same answers.

An instance is a set of runs, each with candidates (ids), and the conflict graph between candidates of different runs
(`inst.conf`). A solution takes at most one candidate per run and no two that conflict; the verdict on a solution is
the exact surrogate's whole-document recheck (`inst.evaluate`, `inst.legalize`): C-FILL is the only way a conflict-free
choice can still be rejected, and then the run that the recheck blames is dropped. The value is the number of runs routed,
then the sum of the solver's own score S. Every method returns (solution, info) with info["work"], counts that do not
depend on the machine: `accepts` calls (candidate looked at), `edges` (conflict edges followed), `iters`.

  queue_greedy(inst)                runs in queue order, the lowest-S candidate the chosen ones leave open
  random_orders(inst, n, seed)      best of n random run orders through the same first fit
  min_kill(inst, variant)           H: repeatedly take the candidate that kills the fewest still-open candidates of other
                                    runs. variants: "mk" (plain count), "mrv" (the run with the fewest open candidates
                                    first), "mkw" (plain count, the 8 best rescored by kills weighted 1/open candidates of the killed run)
  h_restarts(inst, n, seed)         n restarts of "mk" with a seeded noise on the counts, the best one
  swap_search(inst, start, iters, seed)   Andrade-Resende-Werneck iterated local search on the conflict graph:
                                    (1,2)-swaps, seeded perturbation, plateau moves
  pathfinder(inst, iters)           assign_methods.pathfinder with incremental conflict counts (the same answers, checked)
  cpsat(...)                        assign_methods.cpsat on the same instance
Nothing here draws a path or makes a coordinate: a candidate is an id in the pool."""
import heapq
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assign_methods as M  # noqa: E402


def _fill_active(inst):
    return bool(inst.fill_rows)


def _accepts(inst, c, acc_set, acc_list, work):
    """ok of the surrogate's sequential check of candidate c against the accepted ones."""
    work["accepts"] = work.get("accepts", 0) + 1
    if not inst.conf[c].isdisjoint(acc_set):
        return False
    if _fill_active(inst):
        return inst.sur.check(c, acc_list)[0]
    return True


def first_fit(inst, order, work):
    acc_set, acc = set(), []
    for r in order:
        if r not in inst.by_run:
            continue
        for c in inst.by_run[r]:
            if _accepts(inst, c, acc_set, acc, work):
                acc.append(c)
                acc_set.add(c)
                break
    return acc


def queue_greedy(inst):
    work = {}
    return inst.legalize(first_fit(inst, inst.runs, work)), {"work": work}


def random_orders(inst, n, seed):
    rnd = random.Random(seed)
    work = {"orders": n}
    best = []
    for _ in range(n):
        order = list(inst.runs)
        rnd.shuffle(order)
        sol = first_fit(inst, order, work)
        if len(sol) > len(best):
            best = sol
    return inst.legalize(best), {"work": work}


# -- min-kill ---------------------------------------------------------------------------------------------------
def min_kill(inst, variant="mk", noise=0.0, rnd=None):
    """H. See the module docstring. noise > 0 adds noise * U(0,1) to a candidate's count (restarts)."""
    work = {"edges": 0, "accepts": 0}
    alive = set(inst.ids)
    deg = {c: len(inst.conf[c]) for c in inst.ids}
    open_of = {r: len(inst.by_run[r]) for r in inst.runs}
    jitter = {c: (noise * rnd.random() if noise > 0 else 0.0) for c in inst.ids}
    score = inst.score
    heap = [(deg[c] + jitter[c], score[c], c) for c in inst.ids]
    heapq.heapify(heap)
    chosen, acc_set = [], set()
    routed = set()

    def remove(x):
        """x leaves the open set; its open conflicts lose one count."""
        alive.discard(x)
        r = inst.run_of[x]
        open_of[r] -= 1
        for y in inst.conf[x]:
            work["edges"] += 1
            if y in alive:
                deg[y] -= 1
                heapq.heappush(heap, (deg[y] + jitter[y], score[y], y))

    def take(c):
        r = inst.run_of[c]
        routed.add(r)
        chosen.append(c)
        acc_set.add(c)
        for y in list(inst.conf[c]):
            if y in alive:
                remove(y)
        for y in inst.by_run[r]:
            if y in alive:
                remove(y)

    if variant == "mrv":
        left = set(inst.runs)
        while left:
            live = [r for r in left if open_of[r] > 0]
            for r in left - set(live):
                left.discard(r)
            if not live:
                break
            r = min(live, key=lambda q: (open_of[q], q))
            c = min((y for y in inst.by_run[r] if y in alive), key=lambda y: (deg[y] + jitter[y], score[y], y))
            take(c)
            left.discard(r)
    else:
        while heap:
            d, s, c = heapq.heappop(heap)
            if c not in alive or d != deg[c] + jitter[c]:
                continue
            if variant == "mkw":
                top = [(d, s, c)]
                while heap and len(top) < 8:
                    e = heapq.heappop(heap)
                    if e[2] in alive and e[0] == deg[e[2]] + jitter[e[2]]:
                        top.append(e)
                best = None
                for e in top:
                    y = e[2]
                    w = sum(1.0 / max(1, open_of[inst.run_of[z]]) for z in inst.conf[y] if z in alive)
                    work["edges"] += len(inst.conf[y])
                    key = (w, e[1], y)
                    if best is None or key < best[0]:
                        best = (key, e)
                for e in top:
                    if e is not best[1]:
                        heapq.heappush(heap, e)
                c = best[1][2]
            take(c)
    work["iters"] = len(chosen)
    return inst.legalize(chosen), {"work": work}


def h_restarts(inst, n, seed, noise=2.0):
    rnd = random.Random(seed)
    best, work = [], {"edges": 0, "accepts": 0, "restarts": n}
    for _ in range(n):
        sol, info = min_kill(inst, "mk", noise=noise, rnd=rnd)
        work["edges"] += info["work"]["edges"]
        if len(sol) > len(best):
            best = sol
    return best, {"work": work}


# -- iterated local search (ARW) --------------------------------------------------------------------------------
def swap_search(inst, start, iters, seed, deadline=None):
    """(1,2)-swap local search with seeded perturbation on the conflict graph, from `start` (a legal solution). A run
    holds at most one candidate; a candidate's `tight` is the number of chosen candidates it conflicts with, plus one when
    a sibling is chosen. The answer is never smaller than `start`."""
    rnd = random.Random(seed)
    work = {"edges": 0, "swaps": 0, "iters": 0, "perturb": 0}
    conf, run_of, by_run, score = inst.conf, inst.run_of, inst.by_run, inst.score
    sol = set(start)
    tight = {c: 0 for c in inst.ids}
    sib = {}   # run -> chosen candidate

    def add(c):
        sol.add(c)
        sib[run_of[c]] = c
        for y in conf[c]:
            tight[y] += 1
        for y in by_run[run_of[c]]:
            if y != c:
                tight[y] += 1
        work["edges"] += len(conf[c])

    def drop(c):
        sol.discard(c)
        sib.pop(run_of[c], None)
        for y in conf[c]:
            tight[y] -= 1
        for y in by_run[run_of[c]]:
            if y != c:
                tight[y] -= 1
        work["edges"] += len(conf[c])

    for c in sorted(start):
        add(c)

    def free_fill():
        """(0,1): add every candidate nothing blocks, lowest S first, until none."""
        changed = True
        while changed:
            changed = False
            for r in inst.runs:
                if r in sib:
                    continue
                for c in by_run[r]:
                    if tight[c] == 0:
                        add(c)
                        changed = True
                        break

    def blockers(c):
        """The chosen candidates that make c tight."""
        b = [y for y in conf[c] if y in sol]
        s = sib.get(run_of[c])
        if s is not None and s != c:
            b.append(s)
        return b

    def two_improve():
        """One (1,2)-swap if there is one: True when done."""
        for x in sorted(sol):
            one = []
            # 1-tight candidates whose only blocker is x: x's conflicts and x's siblings
            for y in list(conf[x]) + [z for z in by_run[run_of[x]] if z != x]:
                if tight[y] == 1:
                    one.append(y)
            work["edges"] += len(conf[x])
            if len(one) < 2:
                continue
            one.sort(key=lambda y: (score[y], y))
            for i in range(len(one)):
                u = one[i]
                cu = conf[u]
                for j in range(i + 1, len(one)):
                    w = one[j]
                    if run_of[w] != run_of[u] and w not in cu:
                        drop(x)
                        add(u)
                        add(w)
                        work["swaps"] += 1
                        return True
        return False

    free_fill()
    while two_improve():
        free_fill()
    best = set(sol)
    runs = inst.runs
    for _ in range(iters):
        if deadline is not None and time.perf_counter() > deadline:
            break
        work["iters"] += 1
        # perturb: force one random candidate (of a random run, not in the solution) in, dropping its blockers
        r = runs[rnd.randrange(len(runs))]
        c = by_run[r][rnd.randrange(len(by_run[r]))]
        if c in sol:
            continue
        work["perturb"] += 1
        prev = set(sol)
        for y in blockers(c):
            drop(y)
        add(c)
        free_fill()
        while two_improve():
            free_fill()
        if len(sol) > len(best):
            best = set(sol)
        elif len(sol) < len(prev) and rnd.random() > 1.0 / (1 + (len(prev) - len(sol)) * (len(best) - len(sol))):
            for y in list(sol):
                drop(y)
            for y in sorted(prev):
                add(y)
    out = inst.legalize(sorted(best))
    if len(out) < len(start):          # the search sees the conflict graph, the recheck also sees C-FILL: never end below the start
        out = list(start)
    return out, {"work": work}


# -- PathFinder with incremental conflict counts -----------------------------------------------------------------
def pathfinder(inst, iters=100, pf0=0.5, pf_growth=1.3, hist_gain=0.2, deadline=None):
    """The answers of assign_methods.pathfinder (same costs, same tie rule), with the conflict count of a candidate kept
    as a running count over the picked candidates."""
    work = {"edges": 0, "iters": 0}
    conf = inst.conf
    s0 = sum(inst.score[c] for c in inst.ids) / max(1, len(inst.ids))
    hist = {c: 0.0 for c in inst.ids}
    pick = {r: inst.by_run[r][0] for r in inst.runs}
    cnt = {c: 0 for c in inst.ids}
    for r in inst.runs:
        for y in conf[pick[r]]:
            cnt[y] += 1
    best, best_it = [], -1
    for it in range(iters):
        if deadline is not None and it > 0 and time.perf_counter() > deadline:
            it -= 1
            break
        work["iters"] += 1
        pf = pf0 * pf_growth ** it
        for r in inst.runs:
            cur = pick[r]
            for y in conf[cur]:
                cnt[y] -= 1
            bestc, bestcost = None, None
            for c in inst.by_run[r]:
                cost = (inst.score[c] / s0) * (1.0 + hist[c]) * (1.0 + pf * cnt[c])
                if bestcost is None or cost < bestcost - 1e-12:
                    bestc, bestcost = c, cost
            pick[r] = bestc
            for y in conf[bestc]:
                cnt[y] += 1
            work["edges"] += len(conf[cur]) + len(conf[bestc])
        chosen = [pick[r] for r in inst.runs]
        cset = set(chosen)
        clash = {c: len(conf[c] & cset) for c in chosen}
        for c in chosen:
            hist[c] += hist_gain * clash[c]
        legal = M._legalize_picks(inst, chosen, clash)
        if len(legal) > len(best):
            best, best_it = legal, it
        if not any(clash.values()):
            break
    return inst.legalize(best), {"iterations": it + 1, "best_iteration": best_it, "work": work}


# -- CP-SAT -----------------------------------------------------------------------------------------------------
def cpsat(inst, time_limit, workers=1, seed=1, hint=None):
    """Maximize the number of routed runs (one pass; the cost is not minimized here). The model of assign_methods.cpsat
    (one candidate per run, one clause per conflict edge, the C-FILL rows) with an optional hint (a solution to start from).
    Returns (solution, info): status OPTIMAL (a proof), FEASIBLE, bound, wall, deterministic time."""
    from ortools.sat.python import cp_model
    t_enter = time.perf_counter()
    m = cp_model.CpModel()
    x = {c: m.NewBoolVar("x%d" % c) for c in inst.ids}
    for r in inst.runs:
        m.AddAtMostOne([x[c] for c in inst.by_run[r]])
    for a in inst.ids:
        for b in inst.conf[a]:
            if a < b:
                m.AddBoolOr([x[a].Not(), x[b].Not()])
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
        expr = [int(round(terms[cs[0]] * 1000)) * load_var(r, tray, ds, cs) for r, cs in by.items()]
        m.Add(int(round(own * 1000)) + sum(expr) <= int(cap * 1000 + 1e-6)).OnlyEnforceIf(x[j])
    m.Maximize(sum(x.values()))
    if hint:
        hs = set(hint)
        for c in inst.ids:
            m.AddHint(x[c], 1 if c in hs else 0)
    s = cp_model.CpSolver()
    t_build = time.perf_counter() - t_enter       # the model's own construction counts against the budget
    s.parameters.max_time_in_seconds = max(0.5, time_limit - t_build)
    s.parameters.num_workers = workers
    s.parameters.random_seed = seed

    class Trace(cp_model.CpSolverSolutionCallback):
        """(seconds into the solve, routed runs) of every improving solution the solver reports."""

        def __init__(self):
            super().__init__()
            self.rows = []

        def on_solution_callback(self):
            self.rows.append([round(time.perf_counter() - t0, 3), int(round(self.ObjectiveValue()))])

    cb = Trace()
    t0 = time.perf_counter()
    st = s.Solve(m, cb)
    wall = time.perf_counter() - t0
    sol = [c for c in inst.ids if s.Value(x[c])] if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else []
    return inst.legalize(sol), {"status": s.StatusName(st), "objective": s.ObjectiveValue() if sol else None,
                                "bound": s.BestObjectiveBound(), "wall": wall, "det_time": s.deterministic_time,
                                "conflicts": s.num_conflicts, "build": t_build, "trace": cb.rows,
                                "work": {"det_time": s.deterministic_time}}
