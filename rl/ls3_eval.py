"""M-3d offline evaluation (docs/orders/m3d-screen-order.md sections 4.5 and 4.6): the replay files of `scripts/m3d_groups.py replay`, the proxy
gain of the cascade arms, the cost-normalised gain rate and the fit of H3. numpy and scipy only; no torch.

A replay file (one spent cell, `<root>.<cell>.npz`, written by rl/ls2_eval.save) holds S states, each with G = 64 random neighbourhoods that were
solved exactly in M-3c, the same states and neighbourhoods rebuilt by replaying B2:
  seed, t, w, routed   (S,)        as in the group file of M-3c
  gain                 (S, G)      the exact gain of M-3c (-1: stopped by the clock or nothing found)
  hand                 (S, G, 9)   float32, the nine hand features
  ggain                (S, G)      int16, g_gain of rl/ls3_model.py
  t_greedy             (S, G)      float64, CPU seconds of g_gain of each neighbourhood
  t_feat               (S,)        float64, CPU seconds of group_features of the 16 coverage survivors of the state
  t_rebuild, t_rebuild_cover (S,)  float64, CPU seconds of the cascade scorer's rebuild and of the coverage score's rebuild
  t_sub                (S, 4)      float64, CPU seconds of the exact sub-solve of the first four neighbourhoods
  meta_json                        the cell, the root, k, G, the seeds, the sample iterations, the replay mismatches

Proxy gain of an arm on a state: the exact gain of the neighbourhood the arm sends to the sub-solve, averaged over twenty fixed random draw
orders (section 4.6; the same orders for every arm = a paired comparison). Only the neighbourhoods with gain >= 0 are eligible, as in rl/ls2_eval.
The cascade keeps the m eligible ones with the largest coverage score (ties: the draw order), and takes the first maximum of the stage-2 score
among them in the draw order. Cell value PG = the weighted mean over the states (rl/ls2_eval.weighted)."""
import random

import numpy as np
from scipy.optimize import minimize

import ls2_eval as EV
import ls3_model as M3

PERM_SEED = 20261022
N_PERM = 20
BOOT_DRAWS = 10000
BOOT_SEED = 20260925
C0_EXTRA_S = 0.022                                   # the score (8 ms) and the rebuild (14 ms) of B2, in the cost of one iteration
L2_PENALTY = 1e-2


def bootstrap_lower(values, draws=BOOT_DRAWS, seed=BOOT_SEED):
    """The 5 % element of the sorted bootstrap means of `values` (cells as units); the statistic of scripts/m0b_gate.py."""
    rnd = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rnd.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return means[int(0.05 * draws)]


# ---------------------------------------------------------------------------------------------------------------------- arms and draw orders
def perms(cell_index, n_states, group):
    """(S, N_PERM, G): the draw orders of a cell, state by state, from RandomState(PERM_SEED + cell_index)."""
    rs = np.random.RandomState(PERM_SEED + cell_index)
    return np.stack([np.stack([rs.permutation(group) for _ in range(N_PERM)]) for _ in range(n_states)])


def features(d):
    """(S, G, 10): the nine hand features and g_gain, float64."""
    return np.concatenate([np.asarray(d["hand"], dtype=np.float64), np.asarray(d["ggain"], dtype=np.float64)[:, :, None]], axis=2)


def scores_hand_rule(d):
    """The B3 stage-2 score of rl/ls3_model.CascadeScorer: g_gain, then the coverage."""
    return np.asarray(d["ggain"], dtype=np.float64) * M3.HAND_SCALE + np.asarray(d["hand"][:, :, 0], dtype=np.float64)


def scores_h3(model, d):
    return np.stack([model.score_group(f) for f in features(d)])


def survivors(perm, gain_s, cov_s, m):
    """The eligible neighbourhoods (gain >= 0) of the draw order `perm`, cut to the m with the largest coverage score (the draw order among equals),
    in the draw order. m None: no cut."""
    el = perm[gain_s[perm] >= 0]
    if m is None or m >= len(el):
        return el
    return el[np.sort(np.argsort(-cov_s[el], kind="stable")[:m])]


def pick(perm, gain_s, cov_s, score_s, m):
    """The neighbourhood the cascade sends to the sub-solve for one draw order, or None when nothing is eligible."""
    sur = survivors(perm, gain_s, cov_s, m)
    if len(sur) == 0:
        return None
    return int(sur[int(np.argmax(score_s[sur]))])


def state_values(d, perms_c, score, m):
    """One value per state: the exact gain of the pick, averaged over the draw orders; None when the state has no eligible neighbourhood."""
    out = []
    for s in range(len(d["gain"])):
        g, cov = d["gain"][s], d["hand"][s][:, 0].astype(np.float64)
        picks = [pick(p, g, cov, score[s], m) for p in perms_c[s]]
        out.append(None if picks[0] is None else float(np.mean([g[b] for b in picks])))
    return out


def cell_pg(d, perms_c, score, m):
    return EV.weighted(state_values(d, perms_c, score, m), d["w"])


def cell_pg_cover(d, perms_c):
    """B2: the neighbourhood with the largest coverage score (the cascade with m = 1)."""
    return cell_pg(d, perms_c, np.zeros(d["gain"].shape), 1)


def cell_pg_oracle_in_cascade(d, perms_c, m):
    """The best exact gain among the coverage survivors (the most a stage-2 score could take out of the cascade), averaged like the arms."""
    out = []
    for s in range(len(d["gain"])):
        g, cov = d["gain"][s], d["hand"][s][:, 0].astype(np.float64)
        vals = []
        for p in perms_c[s]:
            sur = survivors(p, g, cov, m)
            vals.append(None if len(sur) == 0 else float(g[sur].max()))
        out.append(None if vals[0] is None else float(np.mean(vals)))
    return EV.weighted(out, d["w"])


# ---------------------------------------------------------------------------------------------------------------------- cost
def costs(d, m=M3.M_CASCADE):
    """The per-iteration costs of a cell in CPU seconds: t_sub (the exact sub-solve), c0 = t_sub + 22 ms (B2's iteration), t_greedy (one packing),
    t_feat (group_features of the m survivors) and s = m t_greedy + t_feat (what the cascade adds)."""
    t_sub = float(np.mean(d["t_sub"]))
    t_greedy = float(np.mean(d["t_greedy"]))
    t_feat = float(np.mean(d["t_feat"]))
    return {"t_sub": t_sub, "c0": t_sub + C0_EXTRA_S, "t_greedy": t_greedy, "t_feat": t_feat, "s": m * t_greedy + t_feat}


def pgr(pg, c0, s):
    """The gain rate: the proxy gain scaled by the share of the time of an iteration that the sub-solve keeps."""
    return pg * c0 / (c0 + s)


# ---------------------------------------------------------------------------------------------------------------------- H3
def fit_linear(ds, cols, l2=L2_PENALTY):
    """The linear group-softmax scorer over the feature columns `cols` of features(d), trained on the cells `ds` (section 4.5): for every state
    with a positive (gain > 0) the loss is -log of the softmax mass the eligible neighbourhoods put on the positives, the states weigh w, the
    mean is over the weights of the states used, plus l2 |theta|^2 on the standardised features. Standardised by the mean and the standard
    deviation of the eligible rows (a constant column: 1). scipy L-BFGS-B from zero, default tolerances. (mean, std, w, info)."""
    cols = list(cols)
    X = np.concatenate([features(d)[:, :, cols] for d in ds])
    g = np.concatenate([np.asarray(d["gain"]) for d in ds])
    w = np.concatenate([np.asarray(d["w"], dtype=np.float64) for d in ds])
    ok = g >= 0
    pos = g > 0
    flat = X[ok]
    mean = flat.mean(0)
    std = flat.std(0)
    std[std < 1e-12] = 1.0
    keep = pos.any(1)
    Z = (X[keep] - mean) / std
    pos, ok, w = pos[keep], ok[keep], w[keep]
    total = float(w.sum())

    def f(theta):
        s = np.where(ok, Z @ theta, -np.inf)
        e = np.exp(s - s.max(1, keepdims=True))
        den = e.sum(1)
        num = (e * pos).sum(1)
        loss = (w * (np.log(den) - np.log(num))).sum() / total + l2 * float(theta @ theta)
        grad = ((w[:, None] * (e / den[:, None] - e * pos / num[:, None]))[:, :, None] * Z).sum((0, 1)) / total + 2 * l2 * theta
        return loss, grad
    r = minimize(f, np.zeros(len(cols)), jac=True, method="L-BFGS-B")
    return mean, std, r.x, {"loss": float(r.fun), "iterations": int(r.nit), "success": bool(r.success), "states_used": int(keep.sum()),
                            "constant_columns": [int(c) for c, s in zip(cols, flat.std(0)) if s < 1e-12]}


def fit_h3(ds, l2=L2_PENALTY):
    """(tensors {mean, std, w} of the weight file, info) of H3 trained on the cells `ds`."""
    mean, std, w, info = fit_linear(ds, range(M3.N_H3), l2)
    return {"mean": mean, "std": std, "w": w}, info


def scores_linear(d, cols, mean, std, w):
    return np.stack([((f[:, list(cols)] - mean) / std) @ w for f in features(d)])


def loco(ds, l2=L2_PENALTY):
    """One H3 per cell, trained on the others: [(tensors, info)]."""
    return [fit_h3(ds[:i] + ds[i + 1:], l2) for i in range(len(ds))]
