"""Large-neighbourhood search for the assignment (docs/orders/m3a-lns-order.md): the baseline that the methods of
rl/assign_scale.py lacked. Standard library, ortools (CP-SAT). It reads a SparseInstance (rl/assign_sparse.py) and writes
candidate ids only; nothing here draws a path or makes a coordinate.

  lns(inst, budget_s, k, mode, seed)
      start from the min-kill greedy "mk" (or `start`), then repeat: free k runs (their picks are taken out), solve the
      sub-problem "which candidates of the freed runs can be added to the fixed picks" exactly with CP-SAT (one worker,
      hinted with the current picks), keep the result when it does not lose. The final solution goes through
      `inst.legalize`; with an exact sub-model that removes nothing, and the count is reported (`legalized`).
  neighbourhood(...)  `rand`: k runs drawn at random; `blk`: an unrouted run, the runs of the picks that block its candidates
      most, then the same for more unrouted runs, up to k; `mix`: `blk` in every MIX_PERIOD-th iteration, `rand` otherwise.

The sub-model is the model of assign_scale.cpsat restricted to the freed runs: one candidate per freed run, a clause per
conflict edge between freed candidates, the candidates that conflict with a fixed pick are dropped, and the C-FILL rows: a
row of a freed candidate j (enforced when j is chosen) with the fixed picks' load as a constant, and a row of every FIXED
pick that a freed candidate loads (enforced always: the new choice may not overfill a tray that a fixed pick already needs).
Leaving out the second kind lost 17 and 11 runs in the recheck of two 250-run cells (docs/m3-lns-prep.md §3).

Determinism: a sub-solve is limited by CP-SAT's deterministic time (`sub_det`), not by the wall clock; the wall limit is a
safety (`sub_wall`) and the budget's remainder. A sub-solve that the wall clock stopped is discarded (counted in
`time_cut`, their indices in `cut_iters`; the neighbourhood is still drawn, so the random stream goes on), so the solution
is a function of (instance, start, k, mode, seed, sub_det, the number of iterations, the cut indices): run again with
`max_iters` = info["iters"], `skip_iters` = info["cut_iters"] and an unlimited budget and the same solution comes back."""
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assign_scale as S  # noqa: E402

MIX_PERIOD = 8
MODES = ("rand", "blk", "mix")


def prepare(inst):
    """rows[j]: the C-FILL rows of candidate j as (own, terms, cap, closed); rev[i]: [(j, index into rows[j])] of the rows
    that candidate i appears in as a term."""
    rows, rev = {}, {}
    for (j, tray, own, terms, cap, closed) in inst.fill_rows:
        lst = rows.setdefault(j, [])
        lst.append((own, terms, cap, closed))
        for i in sorted(terms):
            rev.setdefault(i, []).append((j, len(lst) - 1))
    return rows, rev


def _units(v):
    return int(round(v * 1000))


def subsolve(inst, prep, cur, free, det_limit, wall_limit, seed):
    """Re-solve the runs `free` (a set of runs) against the picks of `cur` that are not in them, exactly.
    Returns (solution or None, status name, candidates in the model, deterministic time, wall cut)."""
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
            fl = sum(a for i, a in terms.items() if i in fset)
            fr = [(i, a) for i, a in sorted(terms.items()) if i in x]
            if own + fl + sum(a for _, a in fr) <= cap:
                continue
            if own + fl > cap:
                m.Add(x[j] == 0)
                continue
            m.Add(_units(own + fl) + sum(_units(a) * x[i] for i, a in fr) <= int(cap * 1000 + 1e-6)).OnlyEnforceIf(x[j])
    touched = set()
    for i in cand:
        for (j, ri) in rev.get(i, ()):
            if j in fset:
                touched.add((j, ri))
    for (j, ri) in sorted(touched):
        own, terms, cap, closed = rows[j][ri]
        if closed:
            continue
        fl = sum(a for i, a in terms.items() if i in fset)
        fr = [(i, a) for i, a in sorted(terms.items()) if i in x]
        m.Add(_units(own + fl) + sum(_units(a) * x[i] for i, a in fr) <= int(cap * 1000 + 1e-6))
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


def neighbourhood(inst, cur, mode, k, rng, it=0):
    """The set of runs to free in iteration `it`."""
    runs = inst.runs
    k = min(k, len(runs))
    if mode == "mix":
        mode = "blk" if it % MIX_PERIOD == MIX_PERIOD - 1 else "rand"
    if mode == "rand":
        return set(rng.sample(runs, k))
    pick_run = {c: inst.run_of[c] for c in cur}
    routed = set(pick_run.values())
    unrouted = [r for r in runs if r not in routed]
    if not unrouted:
        return set(rng.sample(runs, k))
    cs = set(cur)
    u = rng.choice(unrouted)
    free = {u}
    cnt = {}
    for c in inst.by_run[u]:
        for b in sorted(inst.conf[c] & cs):
            cnt[b] = cnt.get(b, 0) + 1
    for b, _ in sorted(cnt.items(), key=lambda t: (-t[1], t[0])):
        free.add(pick_run[b])
        if len(free) >= max(1, k // 2):
            break
    for _ in range(4 * k):
        if len(free) >= k:
            break
        u2 = rng.choice(unrouted)
        free.add(u2)
        for c in inst.by_run[u2]:
            for b in sorted(inst.conf[c] & cs)[:3]:
                if len(free) < k:
                    free.add(pick_run[b])
    if len(free) < k:                      # too few unrouted runs and blockers to reach k: fill up at random
        rest = [r for r in runs if r not in free]
        free |= set(rng.sample(rest, k - len(free)))
    return free


def lns(inst, budget_s, k, mode, seed, start=None, sub_det=2.0, sub_wall=20.0, max_iters=None, skip_iters=(), prep=None):
    """Large-neighbourhood search; returns (solution, info). budget_s is wall seconds from the call (the start, when it is
    computed here, is part of it) and may be float('inf') together with max_iters."""
    if mode not in MODES:
        raise ValueError("mode %r" % (mode,))
    t0 = time.perf_counter()
    prep = prep or prepare(inst)
    if start is None:
        start, _ = S.min_kill(inst, "mk")
    cur = list(inst.legalize(list(start)))
    n_start = len(cur)
    rng = random.Random(seed)
    trace = [[round(time.perf_counter() - t0, 3), len(cur)]]
    st = {"opt": 0, "feas": 0, "none": 0}
    work = {"iters": 0, "sub_cands": 0, "det_time": 0.0}
    n_gain = n_equal = n_neg = 0
    cut_iters, skip = [], set(skip_iters)
    n_all = len(inst.runs)
    while len(cur) < n_all:
        left = budget_s - (time.perf_counter() - t0)
        if left <= 0 or (max_iters is not None and work["iters"] >= max_iters):
            break
        free = neighbourhood(inst, cur, mode, k, rng, work["iters"])
        if work["iters"] in skip:
            work["iters"] += 1
            cut_iters.append(work["iters"] - 1)
            continue
        new, name, ncand, det, cut = subsolve(inst, prep, cur, free, sub_det, min(sub_wall, max(0.3, left)),
                                              seed * 1000003 + work["iters"])
        work["iters"] += 1
        work["sub_cands"] += ncand
        work["det_time"] += det
        st["opt" if name == "OPTIMAL" else "feas" if name == "FEASIBLE" else "none"] += 1
        if cut:
            cut_iters.append(work["iters"] - 1)   # the wall clock stopped it: the result is not a function of the inputs
            continue
        if new is None:
            continue
        g = len(new) - len(cur)
        if g < 0:
            n_neg += 1
            continue
        if g > 0:
            n_gain += 1
            trace.append([round(time.perf_counter() - t0, 3), len(new)])
        elif set(new) != set(cur):
            n_equal += 1
        cur = new
    raw = len(cur)
    sol = inst.legalize(cur)
    info = {"start": n_start, "raw": raw, "legalized": raw - len(sol), "iters": work["iters"], "gain": n_gain,
            "plateau": n_equal, "neg": n_neg, "time_cut": len(cut_iters), "cut_iters": cut_iters, "status": st, "trace": trace,
            "wall": time.perf_counter() - t0, "work": work, "k": k, "mode": mode, "seed": seed, "sub_det": sub_det}
    return sol, info
