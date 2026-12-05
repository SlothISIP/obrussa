"""M-3d prototype (docs/orders/m3d-screen-order.md section 3; not an order, no test): a leave-one-cell-out linear group-softmax scorer over the
nine hand features of M-3c plus the greedy packing gain, on the six design cells, against the hand rules.

  python scripts/m3d_pilot_linear.py [PILOT_DIR] [GROUPS_DIR]      defaults build/m3d-pilot2 and build/m3c-groups (files of scripts/m3d_pilot.py replay)

Features: the nine `hand` columns of the M-3c group file (cov, min1, min2, blocker, unr, p0..p3), column 11 of the pilot features = greedy gain
(greedy packed - routed runs of the neighbourhood). Loss: the group softmax over the 64 draws with every positive (gain > 0) as a target, state
weights w, L2 1e-2 on the standardised weights, L-BFGS-B from zero. Cascade: the top-M draws by the coverage score (ties by a fixed random
permutation), then the best of the stage-2 score among them. Prints the PG of the full group (M = 64) and of M = 8, 16, 32."""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
import ls2_eval as EV  # noqa: E402


def load_cells(pilot_dir, groups_dir):
    cells = {}
    for p in sorted(glob.glob(os.path.join(pilot_dir, "*.npz"))):
        d, meta = EV.load(p)
        ref, _ = EV.load(os.path.join(groups_dir, os.path.basename(p)))
        st = d["state"]
        hand = ref["hand"][st].astype(np.float64)
        F = d["feat"]
        extra = np.stack([F[:, :, 0], F[:, :, 2], F[:, :, 5] - F[:, :, 1], F[:, :, 5]], axis=2)    # n_cand, dead, greedy gain, greedy packed
        cells[meta["cell"]] = dict(X=np.concatenate([hand, extra], axis=2), g=d["gain"], w=d["w"].astype(np.float64), cov=d["cover"])
    return cells


def fit(cells, trains, cols, l2=1e-2):
    Xs = np.concatenate([cells[c]["X"][:, :, cols] for c in trains])
    g = np.concatenate([cells[c]["g"] for c in trains])
    w = np.concatenate([cells[c]["w"] for c in trains])
    mu = Xs.reshape(-1, len(cols)).mean(0)
    sd = Xs.reshape(-1, len(cols)).std(0) + 1e-9
    Z = (Xs - mu) / sd
    pos = g > 0
    keep = pos.any(1)
    Z, pos, w = Z[keep], pos[keep], w[keep]

    def f(theta):
        s = Z @ theta
        s = s - s.max(1, keepdims=True)
        e = np.exp(s)
        loss = (w * (np.log(e.sum(1)) - np.log((e * pos).sum(1) + 1e-300))).sum() / w.sum() + l2 * (theta ** 2).sum()
        p_all = e / e.sum(1, keepdims=True)
        p_pos = (e * pos) / ((e * pos).sum(1, keepdims=True) + 1e-300)
        grad = (w[:, None, None] * (p_all - p_pos)[:, :, None] * Z).sum((0, 1)) / w.sum() + 2 * l2 * theta
        return loss, grad
    r = minimize(f, np.zeros(len(cols)), jac=True, method="L-BFGS-B")
    return r.x, mu, sd


def casc(cells, c, sc, m, reps=10):
    cd = cells[c]
    rng = np.random.RandomState(3)
    g, cov = cd["g"], cd["cov"]
    vals = []
    for s in range(len(g)):
        ok = np.nonzero(g[s] >= 0)[0]
        if len(ok) == 0:
            vals.append(None)
            continue
        acc = 0.0
        for _ in range(reps):
            o = ok[np.lexsort((rng.rand(len(ok)), -cov[s][ok]))][:m]
            b = o[np.lexsort((rng.rand(len(o)), -sc[s][o]))[0]]
            acc += g[s][b]
        vals.append(acc / reps)
    return EV.weighted(vals, cd["w"])


def main():
    pilot_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "build", "m3d-pilot2")
    groups_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "build", "m3c-groups")
    cells = load_cells(pilot_dir, groups_dir)
    names = sorted(cells)
    print(names)
    sets = {"hand9": list(range(9)), "hand9+gg": list(range(9)) + [11], "hand9+gg+packed": list(range(9)) + [11, 12], "cover+gg": [0, 11]}
    for lbl, cols in sets.items():
        res = []
        for c in names:
            th, mu, sd = fit(cells, [x for x in names if x != c], cols)
            sc = ((cells[c]["X"][:, :, cols] - mu) / sd) @ th
            res.append([EV.cell_pg({"gain": cells[c]["g"], "w": cells[c]["w"]}, sc)] + [casc(cells, c, sc, m) for m in (8, 16, 32)])
        print("%-16s PG full %.4f  cascade M8 %.4f M16 %.4f M32 %.4f" % ((lbl,) + tuple(np.array(res).mean(0))))
    hand = {"cover": lambda c: cells[c]["cov"], "greedy_gain": lambda c: cells[c]["X"][:, :, 11] + 0.0,
            "greedy+cover": lambda c: cells[c]["X"][:, :, 11] * 1000 + cells[c]["cov"]}
    for lbl, fn in hand.items():
        arr = np.array([[EV.cell_pg({"gain": cells[c]["g"], "w": cells[c]["w"]}, fn(c))] + [casc(cells, c, fn(c), m) for m in (8, 16, 32)] for c in names])
        print("%-16s PG full %.4f  cascade M8 %.4f M16 %.4f M32 %.4f" % ((lbl,) + tuple(arr.mean(0))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
