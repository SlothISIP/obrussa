"""M-3c prototype (docs/orders/m3c-learning-order.md; not an order, no test): can a scorer tell, inside ONE state, which of several random
neighbourhoods will gain? The learned scorer of M-3b was trained on single neighbourhoods drawn from states of other runs (N = 1), so its
pooled AUC (0.84) mixes the difference between states with the difference between neighbourhoods of one state; only the second one
matters when N = 128 neighbourhoods of one state are ranked. This measures the second one.

  python scripts/m3c_pilot_groups.py collect OUT.json ROOT:CELL --seeds 1,2 --iters 400 --every 10 --group 16 [--k 90 --n-draw 128]
  python scripts/m3c_pilot_groups.py analyse OUT.json [OUT.json ...]

collect runs B2 (coverage score, k 90, N 128) without a clock for `iters` iterations on a SPENT cell and, after every `every`-th
iteration, takes the state, draws `group` random neighbourhoods of it, sub-solves every one exactly (the sub-solver of B1/B2/L) and keeps
(gain of each, coverage score of each, frozen M-3b learned score of each). The frozen model was trained on the seed-9 and seed-10 cells
only, so its numbers on the seed-8 and seed-11 cells (the M-3b judging cells, spent now) are out-of-sample. Nothing is sealed."""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import as1  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import ls_model as LS  # noqa: E402

SUB_DET = 2.0
SUB_WALL = 20.0
WEIGHTS = os.path.join(REPO, "rl", "data", "m3b", "ls-caa9b57be50ab482.json")


def opt(rest, name, default, cast=int):
    if name in rest:
        i = rest.index(name)
        v = cast(rest[i + 1])
        del rest[i:i + 2]
        return v
    return default


def collect(out, root, cell, seeds, iters, every, group, k, n_draw):
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    inst, _, _ = as1.load_cell(root, cell)
    prep = L.prepare(inst)
    model = LS.LsModel.load(WEIGHTS)
    res = {"cell": cell, "root": root, "k": k, "n_draw": n_draw, "group": group, "every": every, "iters": iters, "groups": []}
    for seed in seeds:
        t0 = time.perf_counter()
        cov = L2.Cover(inst)
        ls = LS.LsScorer(inst, model)

        def cb(d, seed=seed, cov=cov, ls=ls):
            it = d["it"]
            if it % every != every - 1:
                return
            cur = list(d["cur"])
            rng = random.Random(seed * 7919 + it)
            frees = [L.neighbourhood(inst, cur, "rand", k, rng, it) for _ in range(group)]
            cov.rebuild(cur)
            ls.rebuild(cur)
            cs = [cov.score(f) for f in frees]
            ss = [float(x) for x in ls.score_many(frees)]
            gains = []
            for j, f in enumerate(frees):
                new, name, ncand, det, cut = L2.fast_subsolve(inst, prep, cur, f, SUB_DET, SUB_WALL, seed * 1000003 + it * 64 + j)
                gains.append(None if (cut or new is None) else len(new) - len(cur))
            res["groups"].append({"seed": seed, "it": it, "routed": len(cur), "gain": gains, "cov": cs, "ls": ss})

        sol, info = L2.lns2(inst, float("inf"), k, n_draw, L2.Cover(inst), seed, sub_det=SUB_DET, sub_wall=SUB_WALL, max_iters=iters,
                            prep=prep, on_iter=cb)
        print("%s seed %d: routed %d after %d iterations, %d groups, %.0f s" % (cell, seed, len(sol), info["iters"], len(res["groups"]),
                                                                              time.perf_counter() - t0), flush=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f)
    return 0


# ---------------------------------------------------------------------------------------------------------------- analysis
def tie_top1(gains, scores):
    """Expected gain and expected hit of the top-1 by `scores` when ties are broken uniformly (the loop takes the first, which is
    uniform for exchangeable draws)."""
    best = max(scores)
    idx = [i for i, s in enumerate(scores) if s == best]
    g = sum(gains[i] for i in idx) / len(idx)
    h = sum(1 for i in idx if gains[i] > 0) / len(idx)
    return g, h


def group_auc(gains, scores):
    pos = [s for g, s in zip(gains, scores) if g > 0]
    neg = [s for g, s in zip(gains, scores) if g <= 0]
    if not pos or not neg:
        return None
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else 0.5 if p == n else 0.0
    return w / (len(pos) * len(neg))


def analyse(paths):
    groups = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        for g in d["groups"]:
            ok = [i for i, x in enumerate(g["gain"]) if x is not None]
            if len(ok) < 4:
                continue
            groups.append({"cell": d["cell"], "seed": g["seed"], "it": g["it"], "routed": g["routed"],
                           "gain": [g["gain"][i] for i in ok], "cov": [g["cov"][i] for i in ok], "ls": [g["ls"][i] for i in ok]})
    print("groups %d from %d files" % (len(groups), len(paths)))
    bands = [("all", 0, 10 ** 9), ("it < 100", 0, 100), ("100 <= it < 250", 100, 250), ("it >= 250", 250, 10 ** 9)]
    for name, lo, hi in bands:
        gs = [g for g in groups if lo <= g["it"] < hi]
        if not gs:
            continue
        n = len(gs)
        base_hit = sum(sum(1 for x in g["gain"] if x > 0) / len(g["gain"]) for g in gs) / n
        base_gain = sum(sum(g["gain"]) / len(g["gain"]) for g in gs) / n
        has_hit = sum(1 for g in gs if any(x > 0 for x in g["gain"])) / n
        best_gain = sum(max(g["gain"]) for g in gs) / n
        line = "%-16s groups %3d  hit/draw %.3f  gain/draw %.3f | oracle: group has a hit %.3f, best gain %.3f" % (
            name, n, base_hit, base_gain, has_hit, best_gain)
        print(line)
        for sc in ("cov", "ls"):
            t = [tie_top1(g["gain"], g[sc]) for g in gs]
            a = [group_auc(g["gain"], g[sc]) for g in gs]
            a = [x for x in a if x is not None]
            print("    %-4s top-1: hit %.3f  gain %.3f   (random %.3f / %.3f)   within-group AUC %.3f over %d groups" % (
                sc, sum(h for _, h in t) / n, sum(g_ for g_, _ in t) / n, base_hit, base_gain, sum(a) / len(a) if a else float("nan"), len(a)))
    return 0


def main():
    a = sys.argv[1:]
    if a[:1] == ["collect"] and len(a) >= 4:
        rest = a[2:]
        seeds = [int(x) for x in rest[rest.index("--seeds") + 1].split(",")] if "--seeds" in rest else [1, 2]
        for flag in ("--seeds",):
            if flag in rest:
                i = rest.index(flag)
                del rest[i:i + 2]
        iters = opt(rest, "--iters", 400)
        every = opt(rest, "--every", 10)
        group = opt(rest, "--group", 16)
        k = opt(rest, "--k", 90)
        n_draw = opt(rest, "--n-draw", 128)
        root, cell = rest[0].rsplit(":", 1)
        return collect(a[1], root, cell, seeds, iters, every, group, k, n_draw)
    if a[:1] == ["analyse"] and len(a) >= 2:
        return analyse(a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
