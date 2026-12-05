"""RY: a planning policy for RU's X100 planner, searched by ES at 500 runs (docs/orders/ry-policy500-order.md).

X100 (gen_omcost.ARMS["X100"]: gen_omplan.gen_om_x with det 100, the plan capped at the budget left and a det 30
second stage) prices an unmade candidate c at round(10 * (1 + pen(c))), pen(c) = -log P(c is free of the chosen
candidates) under the learned table. The master routes the most runs first (big outweighs any price), so the price
picks among plans of equal runs, and RX found those plans many and nearly disjoint at 500 runs: the price decides
which candidates X100 makes. The policy adds a linear term to pen:

    pen_theta(c) = max(PEN_MIN, pen(c) + theta . phi(c))

phi(c) are FEATS, public at the call (the made candidates and their revealed rows, the state's solution, the learned
table), each standardised over the call's unmade candidates:
    conf   the expected conflicts of c with the chosen candidates under the table (n2_gen.exp_block's second value)
    tight  minus the smaller of the C-FILL slacks (own, reverse) of c's parent under the state's solution
    deg    the parent's conflicts in the base pool / 100 (gen_env's parent_degree)
    layer  1 for a layer slot (the Z bit)
theta = 0 is X100: the same pen, the same model, the same solve (a guard of the official run).

theta is searched by ES (one generation, antithetic, fixed directions): DIRS are the four axes and the four rows of
the 4 x 4 Hadamard matrix / 2; the samples are +SIGMA d and -SIGMA d; es_step moves SIGMA along
sum_i (F(+i) - F(-i)) d_i. Nothing here reads the u1 truth.
"""
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_env as E
import gen_omcost as C
import gen_omplan as P

A, G, L = E.A, E.G, E.L
FEATS = ("conf", "tight", "deg", "layer")
PEN_MIN = -0.9                                  # price >= round(10 * 0.1) = 1
SIGMA = 1.0
SPEC = C.ARMS["X100"]
_H = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))
DIRS = tuple(tuple(1.0 if j == i else 0.0 for j in range(4)) for i in range(4)) + tuple(
    tuple(v / 2.0 for v in h) for h in _H)
SAMPLES = tuple(n for i in range(1, len(DIRS) + 1) for n in (f"p{i}", f"m{i}"))
ZERO = "t0"


def theta_of(name, sigma=SIGMA):
    """The theta of a sample name: t0 (zero), p<i> (+sigma d_i), m<i> (-sigma d_i)."""
    if name == ZERO:
        return (0.0,) * len(FEATS)
    s = {"p": 1.0, "m": -1.0}[name[0]]
    return tuple(s * sigma * v for v in DIRS[int(name[1:]) - 1])


def es_step(fit, sigma=SIGMA):
    """One ES move from theta 0: sigma along g = sum_i (F(p_i) - F(m_i)) d_i, normalised; zero when g is."""
    g = np.zeros(len(FEATS))
    for i, d in enumerate(DIRS, 1):
        g += (fit[f"p{i}"] - fit[f"m{i}"]) * np.asarray(d)
    n = float(np.linalg.norm(g))
    if n == 0.0:
        return (0.0,) * len(FEATS)
    return tuple(float(sigma * v / n) for v in g)


def standardise(col):
    col = np.asarray(col, np.float64)
    if not len(col):
        return col
    sd = float(col.std())
    return (col - col.mean()) / sd if sd > 1e-12 else np.zeros_like(col)


def features(k, unmade, bp):
    """(pen, phi, raw): pen {c: -lp} as gen_om_x computes it, phi (len(unmade), len(FEATS)) standardised, raw the
    unstandardised columns' means and sds (a reading)."""
    env = k.env
    slack = env._slacks(k.state)
    pen, conf, tight, deg, layer = {}, [], [], [], []
    for c in unmade:
        lp, ek = G.exp_block(k, c, bp)
        pen[c] = -lp
        p = k.P[c]
        conf.append(ek)
        tight.append(-min(float(slack[p, 0]), float(slack[p, 2])))
        deg.append(float(env._static[c, 11]))
        layer.append(float(env._static[c, 5]))
    cols = (conf, tight, deg, layer)
    phi = np.stack([standardise(x) for x in cols], axis=1) if unmade else np.zeros((0, len(FEATS)))
    raw = {f: dict(mean=float(np.mean(x)) if x else 0.0, sd=float(np.std(x)) if x else 0.0)
           for f, x in zip(FEATS, cols)}
    return pen, phi, raw


def priced(pen, phi, unmade, theta):
    """pen_theta and the number of candidates the floor PEN_MIN clamped."""
    th = np.asarray(theta, np.float64)
    term = phi @ th if len(unmade) else np.zeros(0)
    out, clamped = {}, 0
    for i, c in enumerate(unmade):
        v = pen[c] + float(term[i])
        if v < PEN_MIN:
            v, clamped = PEN_MIN, clamped + 1
        out[c] = v
    return out, clamped, (float(np.abs(term).mean()) if len(term) else 0.0)


def gen_om_p(k, L_, tau, det, sdet, cap, det2, theta, path=None):
    """gen_omplan.gen_om_x with pen_theta in place of pen (module doc); the rest of the loop is gen_om_x's."""
    sol, hint = list(k.sol_b), list(k.sol_b)
    path = [] if path is None else path
    while len(k.order) < L_:
        bp = G.by_parent(k, sol)
        unmade = [c for c in k.X if c not in k.made and k.P[c] is not None]
        t = time.perf_counter()
        pen0, phi, raw = features(k, unmade, bp)
        pen, clamped, term = priced(pen0, phi, unmade, theta)
        feat_s = time.perf_counter() - t
        left = L_ - len(k.order)
        t = time.perf_counter()
        ux, uy, val, st, clauses, info = P.master(k, tau, hint, det, pen, left if cap else None, det2)
        rec = dict(made=len(k.order), left=left, master=val, used=len(uy), master_status=st,
                   master_s=round(time.perf_counter() - t, 2), **info)
        rec.update(unmade=len(unmade), clamped=clamped, term=term, feat_s=round(feat_s, 2), raw=raw)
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


def plan_run(env, meta, qtab, theta):
    """X100 with the policy theta in RJ's environment (gen_omcost.plan_run's X100 branch with gen_om_p):
    (the last state, the path)."""
    k = E.Known(env, meta, qtab)
    path = []
    try:
        with L.learned():
            gen_om_p(k, env.budget, C.TAU, SPEC["det"], C.SDET, SPEC["cap"], SPEC["det2"], theta, path=path)
    except E.BudgetDone:
        pass
    return k.state, path


def cost(path):
    """The master's deterministic time the path was given (gen_omcost.spec_cost of X100)."""
    return sum(C.spec_cost(SPEC, x) for x in path)


assert len(DIRS) == 8 and all(math.isclose(sum(v * v for v in d), 1.0) for d in DIRS)
