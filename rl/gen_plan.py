"""RO: OM-G's optimistic plan as public slot features for RN's searched policy.

The plan of a cell is the first optimistic master of N-3's OM-G (n2_gen.gen_om with the
geometric verdict, N-2's prior elsewhere; tau .75, deterministic limit 30, one worker),
solved once on the cell's start state inside the RJ environment, its unmade slots sorted
in OM-G's own making order. It reads only what the environment's Known view reads: the
public slot facts, the start (BK) assignment and the rows and paths of the made (B)
candidates. It is a pure function of the cell.

The policy scores live slot i as

    score_i = q_i + std(q[live]) * (x_i . theta + PLAN_SCALE * z_i . phi)

z_i = (1, 1 - r/m) for the r-th of the m plan slots while it is untried, else (0, 0).
phi = 0 returns RN's policy (bit for bit), so the search starts exactly at RN's S.
"""
import numpy as np
import gen_env as E
import gen_es as GE

G, L = E.G, E.L
TAU, DET = .75, 30.           # OM-G's master as RJ/RN ran it (n2_gen.OM_ARGS tau/det)
PLAN = ("in_plan", "plan_rank")
NPLAN = len(PLAN)
PLAN_SCALE = 10.              # one search step (sigma .1) on phi moves a plan slot by one live spread
DIM = GE.DIM + NPLAN
FOLLOW = 1e6                  # phi of the hand rule F: the plan in OM-G's order, then the policy
SEED_BASE = 20261119          # RO's own direction draws (RN used 20261118)


def initial_plan(env, meta):
    """OM-G's first master on env.initial: the unmade slots it uses, in OM-G's making order."""
    k = E.Known(env, meta, None)
    with L.learned():
        sol = list(k.sol_b)
        bp = G.by_parent(k, sol)
        pen = {c: -G.exp_block(k, c, bp)[0] for c in k.X if c not in k.made and k.P[c] is not None}
        ux, uy, val, status, clauses = G.om_master(k, TAU, sol, DET, pen)
        cbp = G.by_parent(k, ux + uy)
        uy.sort(key=lambda c: (-G.exp_block(k, c, cbp)[0], c))
    return dict(order=[int(c) for c in uy], made_used=len(ux), master=int(val), status=status, clauses=int(clauses),
                sol_b_is_start=sorted(k.sol_b) == sorted(env.initial.sol))


def features(n, order, tried):
    z = np.zeros((n, NPLAN), np.float64)
    m = len(order)
    for r, c in enumerate(order):
        if c not in tried:
            z[c] = 1., 1. - r / m
    return z


def split(center):
    center = np.asarray(center, np.float64)
    if center.shape != (DIM,):
        raise ValueError("a policy vector has %d entries" % DIM)
    return center[:GE.DIM], center[GE.DIM:]


def join(theta, phi):
    return np.concatenate([np.asarray(theta, np.float64), np.asarray(phi, np.float64)])


def scores(obs, q, center, order, tried):
    theta, phi = split(center)
    base = GE.scores(obs, q, theta)
    if not np.any(phi):
        return base
    live = obs["mask"]
    if not live.any():
        return base
    s = float(np.std(np.asarray(q, np.float64)[live]))
    z = features(len(q), order, tried)
    return np.asarray(base, np.float64) + s * PLAN_SCALE * (z @ phi)


def act(obs, q, center, order, tried):
    return E.select(obs, scores(obs, q, center, order, tried))


def directions(seed, generation, pairs=GE.PAIRS):
    return np.random.default_rng([SEED_BASE, int(seed), int(generation)]).standard_normal((pairs, DIM))


def control(seed, start, final):
    """A random direction (its own seeded draw) from the start with the length of the search's move."""
    start, final = np.asarray(start, np.float64), np.asarray(final, np.float64)
    n = float(np.linalg.norm(final - start))
    if n == 0:
        return start.copy()
    d = np.random.default_rng([SEED_BASE, int(seed), GE.CONTROL_GENERATION]).standard_normal(DIM)
    return start + d * (n / float(np.linalg.norm(d)))


def follow(theta):
    """The hand rule F: OM-G's plan in its order, then the policy theta."""
    return join(theta, [0., FOLLOW])
