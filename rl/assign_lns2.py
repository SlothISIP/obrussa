"""The faster, selecting large-neighbourhood search of M-3b (docs/orders/m3b-ladder-order.md): the ladder B1, B2 and L over the exact
LNS of rl/assign_lns.py (M-3a, frozen). Standard library, ortools (CP-SAT). It reads a SparseInstance and writes candidate ids only.

  fast_subsolve(...)  the sub-model of assign_lns.subsolve built faster (B1). 92 % of an LNS iteration was Python model building, and
      the C-FILL rows are the cost: a row's `terms` holds about 1400 candidates (the whole tray) and subsolve walked every one of them
      twice per row. Here the two walks are a set intersection in C and the linear sum is `LinearExpr.weighted_sum`. The constraints
      are the same, in the same order, with the same variables: the sub-problem has the same solution set (tests/test_assign_lns2.py
      compares the two on every toy neighbourhood). The one difference is the order of the float sum `fl` (dict order there, set order
      here), which can move its last bit and so can only matter at an exact tie with a tray's capacity (the units are rounded to 1/1000).
  Cover(inst)         the coverage score of a neighbourhood (B2): the number of unrouted runs in it that have a candidate whose
      blocking picks all belong to runs of the neighbourhood, i.e. that would fit if the freed picks were taken out (C-FILL ignored).
      Bit masks of the blocking runs of every candidate of every unrouted run are rebuilt whenever the set of picks changes.
  lns2(inst, budget_s, k, n_draw, scorer, seed, ...)
      the loop of assign_lns.lns in mode `rand`, except that each iteration draws `n_draw` neighbourhoods from the same random stream,
      scores each (`scorer.score(free)`; the first of equal scores wins) and solves only the best. n_draw 1 with no scorer draws and
      solves exactly what assign_lns.lns does, so with the same sub-solver B1 and B0 walk the same trajectory (B1 is B0 on a faster
      clock). The score and the rebuild are part of the wall budget: nothing is solved or scored for free.

A scorer is an object with `rebuild(cur)` (called once at the start and whenever the set of picks changes) and `score(free) -> number`
(a pure function of the picks of the last rebuild and of `free`), and optionally `score_many(frees) -> [numbers]` (the same scores for
a list of neighbourhoods at once, which the loop uses when it exists). `Cover` is one; rl/ls_model.py has the learned one.

Determinism is that of assign_lns.lns: a sub-solve is limited by CP-SAT's deterministic time, the wall limit is a safety, a sub-solve
the wall clock stopped is discarded and its index is reported in `cut_iters`; the neighbourhoods are drawn and scored in every
iteration, a skipped one included, so run again with `max_iters` = info["iters"], `skip_iters` = info["cut_iters"] and an unlimited
budget and the same solution comes back."""
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assign_lns as L  # noqa: E402
import assign_scale as S  # noqa: E402

_units = L._units


def fast_subsolve(inst, prep, cur, free, det_limit, wall_limit, seed):
    """assign_lns.subsolve with the model built faster; same arguments, same return value."""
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


class Cover:
    """Coverage score. For each unrouted run u: masks[u], for each candidate of u the bit mask of the runs of the picks it conflicts
    with, and blk[u], the same runs as lists (the learned scorer's block edges and features are made from them)."""

    def __init__(self, inst):
        self.inst = inst
        self.bit = {r: 1 << i for i, r in enumerate(inst.runs)}
        self.masks = {}
        self.blk = {}

    def rebuild(self, cur):
        inst = self.inst
        cs = set(cur)
        pick_run = {c: inst.run_of[c] for c in cur}
        routed = set(pick_run.values())
        bit = self.bit
        self.masks = {}
        self.blk = {}
        for u in inst.runs:
            if u in routed:
                continue
            ms, bls = [], []
            for c in inst.by_run[u]:
                m = 0
                bl = [pick_run[b] for b in inst.conf[c] & cs]
                for r in bl:
                    m |= bit[r]
                ms.append(m)
                bls.append(bl)
            self.masks[u] = ms
            self.blk[u] = bls

    def score(self, free):
        bit = self.bit
        fm = 0
        for r in free:
            fm |= bit[r]
        nf = ~fm
        cov = 0
        masks = self.masks
        for r in free:
            ms = masks.get(r)
            if ms:
                for m in ms:
                    if not (m & nf):
                        cov += 1
                        break
        return cov


def lns2(inst, budget_s, k, n_draw, scorer, seed, start=None, sub_det=2.0, sub_wall=20.0, max_iters=None, skip_iters=(), prep=None,
         sub=None, on_iter=None):
    """Large-neighbourhood search with n_draw neighbourhoods per iteration; returns (solution, info). scorer: None (only with
    n_draw 1), "cover", or an object with rebuild(cur) and score(free). sub: the sub-solver (default fast_subsolve). on_iter, when
    given, is called after every iteration with a dict (it, t, free, gain, version, changed, cut, cur); its time is part of the wall
    budget, `cur` is the live list and must be copied if kept."""
    if n_draw < 1:
        raise ValueError("n_draw %r" % (n_draw,))
    if scorer == "cover":
        scorer = Cover(inst)
    if n_draw > 1 and scorer is None:
        raise ValueError("n_draw %d needs a scorer" % n_draw)
    sub = sub or fast_subsolve
    t0 = time.perf_counter()
    prep = prep or L.prepare(inst)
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
    version = 0
    score_s = rebuild_s = 0.0
    n_rebuild = 0
    score_sum = 0.0
    scored = 0
    if scorer is not None:
        ts = time.perf_counter()
        scorer.rebuild(cur)
        rebuild_s += time.perf_counter() - ts
        n_rebuild += 1
    while len(cur) < n_all:
        left = budget_s - (time.perf_counter() - t0)
        if left <= 0 or (max_iters is not None and work["iters"] >= max_iters):
            break
        it = work["iters"]
        if n_draw == 1:
            free = L.neighbourhood(inst, cur, "rand", k, rng, it)
        else:
            ts = time.perf_counter()
            frees = [L.neighbourhood(inst, cur, "rand", k, rng, it) for _ in range(n_draw)]
            if hasattr(scorer, "score_many"):
                sc = scorer.score_many(frees)
            else:
                sc = [scorer.score(f) for f in frees]
            best, free = None, None
            for f, s in zip(frees, sc):
                if best is None or s > best:
                    best, free = s, f
            score_s += time.perf_counter() - ts
            score_sum += best
            scored += 1
        if it in skip:
            work["iters"] += 1
            cut_iters.append(it)
            continue
        new, name, ncand, det, cut = sub(inst, prep, cur, free, sub_det, min(sub_wall, max(0.3, left)), seed * 1000003 + it)
        work["iters"] += 1
        work["sub_cands"] += ncand
        work["det_time"] += det
        st["opt" if name == "OPTIMAL" else "feas" if name == "FEASIBLE" else "none"] += 1
        gain = 0
        changed = False
        if cut:
            cut_iters.append(it)               # the wall clock stopped it: the result is not a function of the inputs
        elif new is not None:
            g = len(new) - len(cur)
            if g < 0:
                n_neg += 1
            else:
                if g > 0:
                    n_gain += 1
                    trace.append([round(time.perf_counter() - t0, 3), len(new)])
                    gain = g
                elif set(new) != set(cur):
                    n_equal += 1
                if set(new) != set(cur):
                    changed = True
                cur = new
        if changed:
            version += 1
            if scorer is not None:
                ts = time.perf_counter()
                scorer.rebuild(cur)
                rebuild_s += time.perf_counter() - ts
                n_rebuild += 1
        if on_iter is not None:
            on_iter({"it": it, "t": time.perf_counter() - t0, "free": free, "gain": gain, "version": version, "changed": changed,
                     "cut": bool(cut), "cur": cur})
    raw = len(cur)
    sol = inst.legalize(cur)
    info = {"start": n_start, "raw": raw, "legalized": raw - len(sol), "iters": work["iters"], "gain": n_gain,
            "plateau": n_equal, "neg": n_neg, "time_cut": len(cut_iters), "cut_iters": cut_iters, "status": st, "trace": trace,
            "wall": time.perf_counter() - t0, "work": work, "k": k, "n_draw": n_draw, "seed": seed, "sub_det": sub_det,
            "version": version, "score_s": round(score_s, 4), "rebuild_s": round(rebuild_s, 4), "rebuilds": n_rebuild,
            "mean_score": round(score_sum / scored, 4) if scored else None,
            "scorer": None if scorer is None else type(scorer).__name__}
    return sol, info
