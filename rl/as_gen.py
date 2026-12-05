"""Graph files and the teacher's games for the assignment agent (docs/orders/m2-agent-order.md). numpy and scipy only; no torch.

  python rl/as_gen.py prep  --root build/as1 --cell NAME --labels rl/data/as1/labels.json --out DIR
        DIR/NAME.npz: the static features, the conflict graph (CSR), the run of every candidate, the membership of the cell's
        best known assignment (BK) in every candidate (when the label file has the cell)
  python rl/as_gen.py teach --root build/as1 --cell NAME --games G --sims S --seed N --out FILE.npz
                            [--weights W.json] [--lam 0.5] [--k 8] [--anchor]
        G games of the teacher: PUCT with S simulations per decision whose leaf value is the routed fraction of the min-kill
        rollout (round 0: the H prior, no network) or lam * network value + (1 - lam) * rollout (the weights of the last round).
        With --anchor the min-kill choice is always one of the K actions. FILE.npz holds one sample per decision with at least two
        actions (rl/as_learn.py reads it); FILE.json the games.

A sealed (test) cell is refused by rl/as1.py load_cell; nothing here opens one."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import as1  # noqa: E402
import as_env as E  # noqa: E402


def graph_arrays(graph, bk=None):
    g = graph
    d = {"X": g.X.astype(np.float32), "indptr": g.indptr, "indices": g.indices, "runk": g.runk, "ids": g.ids}
    if bk is not None:
        sol = set(bk)
        d["y"] = np.array([1.0 if int(c) in sol else 0.0 for c in g.ids], dtype=np.float32)
    return d


def cmd_prep(a):
    inst, _pool, _tab = as1.load_cell(a.root, a.cell)
    g = E.Graph(inst)
    bk = None
    if a.labels:
        with open(a.labels, encoding="utf-8") as f:
            lab = json.load(f)["cells"].get(a.cell)
        bk = lab["bk"]["sol"] if lab else None
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, a.cell + ".npz"), **graph_arrays(g, bk))


def pack(rows, n, K):
    """The sample file of a teacher: the rows of E.play (each with its game result z) as arrays, the actions padded with -1."""
    n_s = len(rows)
    acts = np.full((n_s, K), -1, dtype=np.int64)
    probs = np.zeros((n_s, K))
    dyn = np.zeros((n_s, K, E.F_DYN))
    for i, s in enumerate(rows):
        m = len(s["acts"])
        acts[i, :m], probs[i, :m], dyn[i, :m] = s["acts"], s["probs"], s["dyn"]
    return {"alive": np.stack([s["alive"] for s in rows]) if rows else np.zeros((0, (n + 7) // 8), np.uint8), "acts": acts, "probs": probs, "dyn": dyn,
            "glob": np.stack([s["glob"] for s in rows]) if rows else np.zeros((0, E.F_GLOB)),
            "z": np.array([s["z"] for s in rows]), "q": np.array([s["q"] for s in rows])}


def cmd_teach(a):
    inst, _pool, _tab = as1.load_cell(a.root, a.cell)
    game = E.Game(inst, capacity_mask=getattr(a, "capacity_mask", False))
    pol = E.NetNP(E.load_weights(a.weights)) if a.weights else E.HPolicy()
    lam = a.lam if a.weights else 0.0
    ctx = pol.prep(game)
    rng = np.random.default_rng((E.fnv64(a.cell.encode()) ^ (a.seed * 0x9E3779B97F4A7C15)) & 0x7FFFFFFFFFFFFFFF)
    nr = game.g.nr
    K = a.k
    rows, games = [], []
    t0 = time.perf_counter()
    for gi in range(a.games):
        sol, smp, work = E.play(game, pol, ctx, a.sims, K=K, teacher=True, lam=lam, rng=rng, sample_moves=10, anchor=a.anchor,
                               proposal=getattr(a, "proposal", "policy"), visit_once=getattr(a, "visit_once", False))
        z = len(sol) / nr
        games.append({"game": gi, "routed": len(sol), "decisions": work["decisions"], "samples": len(smp)})
        for s in smp:
            s["z"] = z
            rows.append(s)
    width = 2 * K + 64 if getattr(a, "proposal", "policy") == "diverse" else K
    np.savez(a.out, cell=np.array(a.cell), **pack(rows, game.g.n, width))
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump({"cell": a.cell, "sims": a.sims, "games": games, "lam": lam, "weights": a.weights, "seed": a.seed, "anchor": a.anchor,
                   "proposal": getattr(a, "proposal", "policy"), "visit_once": getattr(a, "visit_once", False),
                   "capacity_mask": getattr(a, "capacity_mask", False), "sample_width": width,
                   "wall_s": round(time.perf_counter() - t0, 2)}, f)


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--root", required=True)
    p.add_argument("--cell", required=True)
    p.add_argument("--labels")
    p.add_argument("--out", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--root", required=True)
    t.add_argument("--cell", required=True)
    t.add_argument("--games", type=int, required=True)
    t.add_argument("--sims", type=int, default=48)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--weights")
    t.add_argument("--lam", type=float, default=0.5)
    t.add_argument("--k", type=int, default=E.K_ACTIONS)
    t.add_argument("--anchor", action="store_true")
    t.add_argument("--proposal", choices=("policy", "diverse"), default="policy")
    t.add_argument("--visit-once", action="store_true")
    t.add_argument("--capacity-mask", action="store_true")
    t.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"prep": cmd_prep, "teach": cmd_teach}[a.cmd](a)


if __name__ == "__main__":
    main(sys.argv[1:])
