"""M-3 pilot (docs/m3-lns-prep.md): large-neighbourhood search on an assignment instance. Start from min-kill (mk), free k
runs, solve the sub-problem exactly with CP-SAT (one worker; the model of assign_scale.cpsat restricted to the freed runs, the
fixed picks' C-FILL rows included), keep the result if it does not lose, until the wall budget is spent; the final solution
goes through inst.legalize like every other method. One thread, one cell, one seed, no random restarts: a PILOT, not a gated
tool (no tests yet). It reads a cell through as1.load_cell, which refuses a sealed test cell.
  python scripts/m3_lns_pilot.py <root> <cell> <mode: rand|blk> <k> <budget_s> [sub_time_limit_s=2.0] [seed=1]
rand: k runs at random. blk: an unrouted run, the runs of the picks that block its candidates most, then more unrouted runs and
their blockers, up to k runs. Prints one JSON line: mk, raw (before legalize), final (after), valid, iterations, the share of
sub-solves that gained, the mean sub-solve seconds, wall seconds (the mk start and the final legalize included, the load not)."""
import json
import os
import random
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO + "/rl")
sys.path.insert(0, REPO + "/scripts")
import as1  # noqa: E402
import assign_scale as S  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402


def prep_rows(inst):
    rows = {}
    rev = {}
    for (j, tray, own, terms, cap, closed) in inst.fill_rows:
        lst = rows.setdefault(j, [])
        lst.append((own, terms, cap, closed))
        for i in terms:
            rev.setdefault(i, []).append((j, len(lst) - 1))
    return rows, rev


def subsolve(inst, prep, cur, free, tl, seed):
    rows, rev = prep
    fixed = [c for c in cur if inst.run_of[c] not in free]
    fset = set(fixed)
    cand = []
    for r in free:
        for c in inst.by_run[r]:
            if inst.conf[c].isdisjoint(fset):
                cand.append(c)
    cs = set(cand)
    m = cp_model.CpModel()
    x = {c: m.NewBoolVar("") for c in cand}
    for r in free:
        v = [x[c] for c in inst.by_run[r] if c in x]
        if len(v) > 1:
            m.AddAtMostOne(v)
    for a in cand:
        for b in inst.conf[a] & cs:
            if a < b:
                m.AddBoolOr([x[a].Not(), x[b].Not()])
    for j in cand:
        for own, terms, cap, closed in rows.get(j, ()):
            if closed:
                m.Add(x[j] == 0)
                continue
            fl = sum(a for i, a in terms.items() if i in fset)
            fr = [(i, a) for i, a in terms.items() if i in x]
            if own + fl + sum(a for _, a in fr) <= cap:
                continue
            if own + fl > cap:
                m.Add(x[j] == 0)
                continue
            m.Add(int(round((own + fl) * 1000)) + sum(int(round(a * 1000)) * x[i] for i, a in fr) <= int(cap * 1000 + 1e-6)).OnlyEnforceIf(x[j])
    touched = set()
    for i in cand:
        for (j, ri) in rev.get(i, ()):
            if j in fset:
                touched.add((j, ri))
    for (j, ri) in touched:
        own, terms, cap, closed = rows[j][ri]
        if closed:
            continue
        fl = sum(a for i, a in terms.items() if i in fset)
        fr = [(i, a) for i, a in terms.items() if i in x]
        m.Add(int(round((own + fl) * 1000)) + sum(int(round(a * 1000)) * x[i] for i, a in fr) <= int(cap * 1000 + 1e-6))
    m.Maximize(sum(x.values()))
    hs = set(c for c in cur if c in x)
    for c in cand:
        m.AddHint(x[c], 1 if c in hs else 0)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = tl
    s.parameters.num_workers = 1
    s.parameters.random_seed = seed
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, s.StatusName(st), len(cand)
    return fixed + [c for c in cand if s.Value(x[c])], s.StatusName(st), len(cand)


def neighbourhood(inst, cur, mode, k, rng):
    runs = inst.runs
    if mode == "rand":
        return set(rng.sample(runs, min(k, len(runs))))
    pick_of = {inst.run_of[c]: c for c in cur}
    pick_run = {c: inst.run_of[c] for c in cur}
    unrouted = [r for r in runs if r not in pick_of]
    if not unrouted:
        return set(rng.sample(runs, min(k, len(runs))))
    u = rng.choice(unrouted)
    free = {u}
    cs = set(cur)
    # blockers of u's candidates, most blocked first
    cnt = {}
    for c in inst.by_run[u]:
        for b in inst.conf[c] & cs:
            cnt[b] = cnt.get(b, 0) + 1
    for b, _ in sorted(cnt.items(), key=lambda t: (-t[1], t[0])):
        free.add(pick_run[b])
        if len(free) >= k // 2:
            break
    # fill up with the blockers of the other unrouted runs near it, then random
    while len(free) < k:
        u2 = rng.choice(unrouted)
        free.add(u2)
        for c in inst.by_run[u2]:
            for b in list(inst.conf[c] & cs)[:3]:
                if len(free) < k:
                    free.add(pick_run[b])
    return free


def main():
    root, cell, mode, k, budget = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
    sub_tl = float(sys.argv[6]) if len(sys.argv) > 6 else 2.0
    seed = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    inst, pool, tab = as1.load_cell(root, cell)
    rows = prep_rows(inst)
    rng = random.Random(seed)
    t0 = time.perf_counter()
    cur, _ = S.min_kill(inst, "mk")
    cur = list(cur)
    start = len(cur)
    trace = [[round(time.perf_counter() - t0, 2), len(cur)]]
    gains, walls, it = [], [], 0
    while time.perf_counter() - t0 < budget:
        left = budget - (time.perf_counter() - t0)
        free = neighbourhood(inst, cur, mode, k, rng)
        t1 = time.perf_counter()
        new, st, ncand = subsolve(inst, rows, cur, free, min(sub_tl, max(0.3, left)), seed + it)
        walls.append(time.perf_counter() - t1)
        it += 1
        if new is None:
            gains.append(None)
            continue
        g = len(new) - len(cur)
        gains.append(g)
        if g >= 0:
            if g > 0:
                trace.append([round(time.perf_counter() - t0, 2), len(new)])
            cur = new
    t2 = time.perf_counter()
    fin = inst.legalize(cur)
    leg = time.perf_counter() - t2
    wall = time.perf_counter() - t0
    ev = inst.evaluate(fin)
    gs = [g for g in gains if g is not None]
    print(json.dumps({"cell": cell, "mode": mode, "k": k, "budget": budget, "runs": len(inst.runs), "mk": start, "raw": len(cur), "final": len(fin), "legalize_s": round(leg, 2),
                      "valid": ev["valid"], "iters": it, "pos_frac": round(sum(1 for g in gs if g > 0) / max(1, len(gs)), 3),
                      "neg": sum(1 for g in gs if g < 0), "mean_sub_s": round(sum(walls) / max(1, len(walls)), 3), "wall": round(wall, 1),
                      "trace": trace[-6:]}))


if __name__ == "__main__":
    main()
