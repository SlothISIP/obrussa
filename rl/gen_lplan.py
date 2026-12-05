"""RP: OM-L's optimistic plan as the public slot features of RO's policy.

The plan of a cell is the first optimistic master of N-4's OM-L: RO's plan (rl/gen_plan.initial_plan) with N-4's
frozen pair-verdict table qtab in the place of N-2's prior (E.D.q_table, the table E.baseline gives OM-L). With
qtab None it is RO's OM-G plan, bit for bit. It reads only what the environment's Known view reads and the
frozen table, so it is a pure function of the cell.

The policy, its features (in_plan, plan_rank), the plan scale and the hand rule F are RO's (rl/gen_plan) unchanged:
only the plan in the order argument differs. RP draws its own search directions.
"""
import numpy as np
import gen_env as E
import gen_es as GE
import gen_plan as P

G, L = E.G, E.L
DIM, NPLAN, PLAN_SCALE, FOLLOW = P.DIM, P.NPLAN, P.PLAN_SCALE, P.FOLLOW
features, split, join, scores, act, follow = P.features, P.split, P.join, P.scores, P.act, P.follow
SEED_BASE = 20261120          # RP's own direction draws (RN 20261118, RO 20261119)


def initial_plan(env, meta, qtab):
    """OM's first master on env.initial with the pair table qtab (None: N-2's prior, RO's OM-G plan):
    the unmade slots it uses, in OM's making order."""
    k = E.Known(env, meta, qtab)
    with L.learned():
        sol = list(k.sol_b)
        bp = G.by_parent(k, sol)
        pen = {c: -G.exp_block(k, c, bp)[0] for c in k.X if c not in k.made and k.P[c] is not None}
        ux, uy, val, status, clauses = G.om_master(k, P.TAU, sol, P.DET, pen)
        cbp = G.by_parent(k, ux + uy)
        uy.sort(key=lambda c: (-G.exp_block(k, c, cbp)[0], c))
    return dict(order=[int(c) for c in uy], made_used=len(ux), master=int(val), status=status, clauses=int(clauses),
                sol_b_is_start=sorted(k.sol_b) == sorted(env.initial.sol))


def directions(seed, generation, pairs=GE.PAIRS):
    return np.random.default_rng([SEED_BASE, int(seed), int(generation)]).standard_normal((pairs, DIM))


def control(seed, start, final):
    """A random direction (RP's own seeded draw) from the start with the length of the search's move."""
    start, final = np.asarray(start, np.float64), np.asarray(final, np.float64)
    n = float(np.linalg.norm(final - start))
    if n == 0:
        return start.copy()
    d = np.random.default_rng([SEED_BASE, int(seed), GE.CONTROL_GENERATION]).standard_normal(DIM)
    return start + d * (n / float(np.linalg.norm(d)))
