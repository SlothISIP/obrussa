"""M-3c offline evaluation (docs/orders/m3c-learning-order.md sections 4.3 and 4.6): the group files of `scripts/m3c_groups.py collect` and the
proxy gain of a scorer on them. numpy only; no torch, no scipy.

A group file (one cell, `<root>.<cell>.npz`) holds S states, each with G random neighbourhoods of k runs that were all solved exactly:
  seed, t, w   (S,)       the B2 seed of the trajectory, the iterations done, the weight of the state (4 for t <= 100, 20 after; they sum to 400 per seed)
  routed       (S,)       the number of routed runs of the state
  Xagg         (S, n, 24) float64, the node inputs of rl/ls_model.py (T = 1) of the state
  idx          (S, G, k)  int16, the run indices of each neighbourhood
  hand         (S, G, 9)  float32, the nine hand features of rl/ls2_model.py
  gain         (S, G)     int16, the exact gain of the neighbourhood, -1 when the sub-solve was stopped by the clock or found nothing
  meta_json               the cell, the root, k, G, the seeds, the sample iterations

The proxy gain of a scorer on a state is the expected gain of the neighbourhood it ranks first (ties averaged, as the loop takes the first of
exchangeable draws); the proxy gain of a cell, PG, is the weighted mean of that over the states (the weights are the iterations a state stands
for, so 400 * PG is the gain of 400 iterations that each took the first-ranked of G draws, ignoring that a run uses the hits up)."""
import json

import numpy as np

A_STEP, A_END, B_STEP, B_END = 4, 100, 20, 400
SAMPLE_T = [t for t in range(A_STEP, A_END + 1, A_STEP)] + [t for t in range(A_END + B_STEP, B_END + 1, B_STEP)]
WEIGHT = {t: (A_STEP if t <= A_END else B_STEP) for t in SAMPLE_T}


def save(path, arrays, meta):
    np.savez(path, meta_json=np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8), **arrays)


def load(path):
    """(arrays, meta)."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(bytes(arrays.pop("meta_json")).decode("utf-8"))
    return arrays, meta


def top1(gain, score):
    """The expected gain of the neighbourhood with the highest score; ties are averaged; the excluded (gain < 0) are left out; None when
    nothing is left."""
    gain = np.asarray(gain)
    ok = gain >= 0
    if not ok.any():
        return None
    g, s = gain[ok].astype(np.float64), np.asarray(score)[ok]
    return float(g[s == s.max()].mean())


def top1_hit(gain, score):
    """The same with the hit (gain > 0) in place of the gain."""
    gain = np.asarray(gain)
    ok = gain >= 0
    if not ok.any():
        return None
    g, s = gain[ok], np.asarray(score)[ok]
    return float((g[s == s.max()] > 0).mean())


def oracle(gain):
    gain = np.asarray(gain)
    ok = gain >= 0
    return float(gain[ok].max()) if ok.any() else None


def mean_gain(gain):
    gain = np.asarray(gain)
    ok = gain >= 0
    return float(gain[ok].mean()) if ok.any() else None


def weighted(values, w):
    """sum(w v) / sum(w) over the states whose value is not None; None when there are none."""
    num = den = 0.0
    for v, x in zip(values, w):
        if v is not None:
            num += float(x) * v
            den += float(x)
    return num / den if den else None


def state_values(data, scores, fn=top1):
    """fn(gain, score) per state; scores (S, G)."""
    return [fn(data["gain"][s], scores[s]) for s in range(len(data["gain"]))]


def cell_pg(data, scores):
    """PG of a scorer (scores (S, G)) on a cell."""
    return weighted(state_values(data, scores), data["w"])


def cell_pg_oracle(data):
    return weighted([oracle(g) for g in data["gain"]], data["w"])


def cell_pg_random(data):
    return weighted([mean_gain(g) for g in data["gain"]], data["w"])


def scores_cov(data):
    return data["hand"][:, :, 0].astype(np.float64)


def scores_l2(model, data):
    return np.stack([model.score_group(data["Xagg"][s], data["idx"][s].astype(np.int64), data["hand"][s].astype(np.float64))
                     for s in range(len(data["gain"]))])


def scores_h2(model, data):
    return np.stack([model.score_group(data["hand"][s].astype(np.float64)) for s in range(len(data["gain"]))])


def counts(data):
    """Positives and states by band (A: t <= 100, B: after) and the excluded neighbourhoods."""
    gain, t = data["gain"], data["t"]
    out = {}
    for name, sel in (("A", t <= A_END), ("B", t > A_END)):
        g = gain[sel]
        out[name] = {"states": int(sel.sum()), "draws": int((g >= 0).sum()), "positives": int((g > 0).sum()),
                     "states_with_positive": int(((g > 0).any(axis=1)).sum()) if g.size else 0}
    out["excluded"] = int((gain < 0).sum())
    out["total"] = int(gain.size)
    return out
