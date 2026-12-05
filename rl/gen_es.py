"""RN: episode-level policy search over a linear correction to a frozen generation GNN.

The searched policy scores live slot i as

    score_i = q_i + std(q[live]) * (x_i . theta)

where q is the frozen GNN's score and x the public slot features (gen_env.FEATURES).
theta = 0 returns q itself (bit for bit), so the search starts exactly at the frozen
policy. Nothing here reads a per-decision label: the only signal is the deterministic
episode total of a whole candidate theta. Every function is deterministic given its
arguments.
"""
import numpy as np
import gen_env as E

# The features that can differ between live slots of one state. Left out because they
# are constant over live slots by construction: 15 selected, 18 attempted, 19 refused
# (always 0 on an untried slot), 23 budget_left and 24 gain (one value per state),
# 28 parent_proxy (always 1: an untried slot is never visible).
LIVE = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 20, 21, 22, 25, 26, 27, 29)
DIM = len(LIVE)
SIGMA = .1          # search scale, from the FIT-only pilot (order section 1)
PAIRS = 5           # antithetic pairs per generation: lambda = 10
MU = 5              # parents in the weighted recombination
GENERATIONS = 12
SEED_BASE = 20261118
CONTROL_GENERATION = 999   # the matched-norm random control's own draw


def expand(theta):
    full = np.zeros(len(E.FEATURES), np.float64)
    full[list(LIVE)] = np.asarray(theta, np.float64)
    return full


def scores(obs, q, theta):
    theta = np.asarray(theta, np.float64)
    if not np.any(theta):
        return q
    live = obs["mask"]
    if not live.any():
        return q
    q64 = np.asarray(q, np.float64)
    return q64 + float(np.std(q64[live])) * (np.asarray(obs["x"], np.float64) @ expand(theta))


def act(obs, q, theta):
    return E.select(obs, scores(obs, q, theta))


def directions(seed, generation, pairs=PAIRS, dim=DIM):
    return np.random.default_rng([SEED_BASE, int(seed), int(generation)]).standard_normal((pairs, dim))


def candidates(center, eps, sigma=SIGMA):
    """Antithetic order: +e1, -e1, +e2, -e2, ..."""
    center = np.asarray(center, np.float64)
    out = []
    for e in eps:
        out += [center + sigma * e, center - sigma * e]
    return np.asarray(out)


def weights(mu=MU):
    w = np.log(mu + .5) - np.log(np.arange(1, mu + 1))
    return w / w.sum()


def rank_weights(fitness, mu=MU):
    """Recombination weight of each candidate. Equal fitness shares the mean weight of its
    rank positions, so ties never favour a lower index and an all-equal generation keeps
    the antithetic center."""
    f = np.asarray(fitness, float)
    lam = len(f)
    pos = np.zeros(lam)
    pos[:mu] = weights(mu)
    order = np.argsort(-f, kind="stable")
    w = np.zeros(lam)
    i = 0
    while i < lam:
        j = i
        while j + 1 < lam and f[order[j + 1]] == f[order[i]]:
            j += 1
        w[order[i:j + 1]] = pos[i:j + 1].mean()
        i = j + 1
    return w


def recombine(cands, fitness, mu=MU):
    return rank_weights(fitness, mu) @ np.asarray(cands, np.float64)


def control(seed, theta):
    """A random direction (its own seeded draw) with the norm of theta: displacement
    of the same size without selection."""
    theta = np.asarray(theta, np.float64)
    n = float(np.linalg.norm(theta))
    if n == 0:
        return np.zeros(DIM)
    d = np.random.default_rng([SEED_BASE, int(seed), CONTROL_GENERATION]).standard_normal(DIM)
    return d * (n / float(np.linalg.norm(d)))
