"""RQ: measurement-only oracles in the RJ environment (docs/orders/rq-oracle-order.md). None of them is a policy: each
reads the u1 pool or table, which the environment never shows a policy.

  Truth    the u1 table's verdict for a pair of existing candidates (1.0 fails, 0.0 free); N-4's learned value where
           a slot has no u1 candidate (no truth exists there)
  om_run   OM (n2_gen.gen_om with OM-L's arguments) in the RJ environment with a given table, optionally told which
           slots have no u1 candidate (they are left out of the master, so it never spends an attempt on them)
  fewest   the fewest new candidates that route ALL* (N-1's b*): CP-SAT on the whole u1 pool and table
  follow   make given slots in order in the environment
  visible_best  a longer solve of the instance the environment's finish solves (a reading: what a better finish
           would route with the same candidates made)
"""
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_env as E

A, G, L = E.A, E.G, E.L
OM_ARGS = dict(tau=.75, det=30., sdet=.05)          # gen_env.baseline's OM-L arguments
FEWEST = dict(tl=600., workers=8, seed=1)           # N-1's ceiling solves (n1_arms ceil/tgen)


class Truth:
    """A table with get(c * n + e) like N-4's learned one, answering from the u1 table."""

    def __init__(self, env, learned):
        b = env.backend
        self.uid = {c: b.at[k]["id"] for c, k in enumerate(env.dc.keys) if k in b.at}
        self.fail, self.nn, self.learned = b.fail, env.dc.n, learned
        self.n = Counter()

    def verdict(self, c, e):
        """1.0 / 0.0 for two existing candidates (either direction of the row), None when one has no u1 candidate."""
        a, b = self.uid.get(c), self.uid.get(e)
        if a is None or b is None:
            return None
        return 1.0 if (a, b) in self.fail or (b, a) in self.fail else 0.0

    def get(self, key):
        c, e = divmod(key, self.nn)
        v = self.verdict(c, e)
        if v is None:
            self.n["learned"] += 1
            return self.learned.get(key)
        self.n["truth"] += 1
        self.n["fail" if v else "free"] += 1
        return v


def absent(env):
    """The slots with no u1 candidate (the environment refuses them)."""
    return [c for c in env.slots if env.dc.keys[c] not in env.backend.at]


def om_run(env, meta, qtab, drop=()):
    """gen_env.baseline's OM-L branch with qtab, the slots `drop` left out of the master. Returns the last state."""
    k = E.Known(env, meta, qtab)
    for c in drop:
        if c in k.X:
            k.X.remove(c)
            extra = k.extras_of.get(k.run_of[c])
            if extra and c in extra:
                extra.remove(c)
    try:
        with L.learned():
            G.gen_om(k, env.budget, **OM_ARGS)
    except E.BudgetDone:
        pass
    return k.state


def fewest(env, all_star, hint_u1, args=FEWEST):
    """(the new candidates, in environment ids and increasing order, of a solution of the whole u1 pool that routes
    all_star with as few new candidates as can be; info)."""
    b = env.backend
    pool = b.pool
    dc_of = {k: c for c, k in enumerate(env.dc.keys)}
    ids = [c["id"] for c in pool["cands"]]
    new_u = [u for u in ids if dc_of[A.key(pool["cands"][u])] not in env.base_set]
    inst, old, new_of = A.sub_instance(pool, b.fail, ids)
    t = time.perf_counter()
    sol, info = A.solve(inst, hint=[new_of[u] for u in hint_u1], fewest=([new_of[u] for u in new_u], all_star), **args)
    nu = set(new_u)
    made = sorted(dc_of[A.key(pool["cands"][old[c]])] for c in sol if old[c] in nu)
    chosen = sorted(dc_of[A.key(pool["cands"][old[c]])] for c in sol)
    return made, dict(info, routed=len(sol), new=len(made), sol=chosen, wall_s=time.perf_counter() - t)


def visible_best(env, state, hint=None, args=FEWEST):
    """(routed, info): CP-SAT on exactly the instance env.finish solves (the visible candidates and their revealed
    rows) with N-1's eight workers and wall limit, hinted with `hint` (environment ids) or the state's solution. The
    value is at least the hinted solution's when that is feasible."""
    inst, old, new = A.sub_instance(env.public_pool(state), env.rows(state), env.visible(state))
    h = state.sol if hint is None else hint
    t = time.perf_counter()
    sol, info = A.solve(inst, hint=[new[c] for c in h if c in new], **args)
    routed = max(len(sol), len(state.sol))
    return routed, dict(info, routed=routed, wall_s=time.perf_counter() - t)


def follow(env, order):
    """Make the slots of order one by one until the budget ends. Returns the last state."""
    st = env.initial
    for c in order:
        if env.terminal(st):
            break
        st = env.step(st, c)
    return st


def truth_agrees(env, state, truth):
    """(pairs checked, disagreements): every pair of visible candidates of different runs with an accepted end, its
    revealed row against the truth."""
    rows = env.rows(state)
    vis = sorted(env.visible(state))
    acc = set(state.accepted)
    n = bad = 0
    for i, a in enumerate(vis):
        for c in vis[i + 1:]:
            if (a in acc or c in acc) and env.dc.run_of[a] != env.dc.run_of[c]:
                n += 1
                bad += int(((a, c) in rows or (c, a) in rows) != (truth.verdict(a, c) == 1.0))
    return n, bad
