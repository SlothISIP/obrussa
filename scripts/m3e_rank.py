"""Third learning attempt of M-3e (docs/orders/m3e-potential-order.md section 5.6): a ranking model of where a run ends up, used as the potential.
The two earlier attempts searched the weights by the noisy J (36 runs, +-0.6). This one learns them from dense labels instead: along B4 (frag)
trajectories on the design cells, at snapshot states, for the runs of a neighbourhood drawn as the solver draws it, which of the run's candidates
is its pick in the final solution of the same trajectory. A group is one run in one neighbourhood in one state; only the groups whose final pick
differs from the current pick count (the pick to move to), the candidates are the non-current ones. A conditional logit over the eight features
of scripts/m3e_pot2.py (standardised) ranks them; the potential prefers what the ranking prefers: phi = -score, raw w_j = -beta_j / sd_j.
  python scripts/m3e_rank.py gen <out> [--workers 5]                    B4 trajectories (12 design cells x seeds 1-3, 200 CPU s) with snapshots
  python scripts/m3e_rank.py fit <gen dir> <fit.json>                   the conditional logit, the leave-one-cell-out report, the direction
  python scripts/m3e_rank.py run <out> --fit <fit.json> [--workers 5]   J of the mixes of frag and the direction, confirmation, weights file
The J of the run is that of scripts/m3e_train2.py (routed runs at 40 CPU seconds on the 12 design cells). Design cells only."""
import concurrent.futures as cf
import hashlib
import json
import os
import random
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import m3e_pot as P  # noqa: E402
import m3e_pot2 as P2  # noqa: E402
import m3e_train as T1  # noqa: E402
import m3e_train2 as T2  # noqa: E402

GEN_SEEDS = (1, 2, 3)
GEN_T = 200.0
SNAPS = (15.0, 30.0, 60.0, 100.0)
NHOOD = 4
L2_PENALTY = 0.01
LAMBDAS = (0.25, 0.5, 1.0)
B4_W = (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
WEIGHTS = os.path.join(REPO, "rl", "data", "m3e", "p3-weights.json")


# ------------------------------------------------------------------------------------------------------------------------------ data
def gen_one(root, cell, seed, out):
    """B4 on one cell for GEN_T CPU seconds; at the snapshot times NHOOD neighbourhoods are drawn like the solver draws them and the eight
    features of all candidates of their runs are written with the final pick of every run. Skips a run whose file exists."""
    path = os.path.join(out, "gen-%s-%s-s%d.json" % (root.replace("/", "_"), cell, seed))
    if os.path.exists(path):
        return path
    import assign_lns as L
    import assign_lns2 as L2
    import m3b_run as B
    import m3d_run as R
    cfg, _ = R.load_frozen()
    inst, prep, start = P._cell(root, cell)
    rng = random.Random(seed * 7919 + 17)
    sub = P2.make_sub(list(B4_W), T2.SCALE)
    todo = list(SNAPS)
    rows = []
    last = {}
    c0 = time.process_time()

    def on_iter(d):
        cpu = time.process_time() - c0
        last["cur"] = list(d["cur"])
        if todo and cpu >= todo[0]:
            todo.pop(0)
            snap = len(SNAPS) - len(todo) - 1
            cur = list(d["cur"])
            pick = {inst.run_of[c]: c for c in cur}
            for h in range(NHOOD):
                free = L.neighbourhood(inst, cur, "rand", cfg["k"], rng, d["it"])
                fset = set(c for c in cur if inst.run_of[c] not in free)
                cand = [c for r in sorted(free) for c in inst.by_run[r] if inst.conf[c].isdisjoint(fset)]
                f5 = P.features(inst, cur, free, cand, fset)
                f3 = P2.extras(inst, prep, cur, free, cand, fset)
                for c in cand:
                    rows.append([snap, h, inst.run_of[c], c, list(f5[c]) + list(f3[c]), int(pick.get(inst.run_of[c]) == c)])
        if cpu >= GEN_T:
            raise P._Stop()
    try:
        L2.lns2(inst, float("inf"), cfg["k"], cfg["n_draw"], L2.Cover(inst), seed, start=start, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL,
                prep=prep, sub=sub, on_iter=on_iter)
    except P._Stop:
        pass
    final = {str(inst.run_of[c]): c for c in last["cur"]}
    os.makedirs(out, exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"root": root, "cell": cell, "seed": seed, "final_n": len(last["cur"]), "final": final, "rows": rows}, f)
    os.replace(path + ".tmp", path)
    return path


def move_groups(rows, final, cell):
    """[(cell, X, y)]: X the features of the non-current candidates of a (state, neighbourhood, run) group, y the index of the run's final pick.
    A group counts when the run has a final pick, that pick is a candidate of the group and not the current pick, and there are two or more
    non-current candidates."""
    groups = {}
    for snap, h, r, c, f, iscur in rows:
        groups.setdefault((snap, h, r), []).append((c, f, iscur))
    out = []
    for (snap, h, r), lst in sorted(groups.items()):
        fin = final.get(str(r))
        if fin is None:
            continue
        non = [(c, f) for c, f, ic in lst if not ic]
        if len(non) < 2 or fin not in [c for c, _ in non]:
            continue
        out.append((cell, np.array([f for _, f in non], float), [c for c, _ in non].index(fin)))
    return out


def load_groups(gen_dir):
    out = []
    for name in sorted(os.listdir(gen_dir)):
        if name.startswith("gen-") and name.endswith(".json"):
            with open(os.path.join(gen_dir, name), encoding="utf-8") as f:
                d = json.load(f)
            out += move_groups(d["rows"], d["final"], d["root"].replace("/", "_") + "/" + d["cell"])
    return out


# ------------------------------------------------------------------------------------------------------------------------------ model
def standardiser(groups):
    X = np.concatenate([g[1] for g in groups])
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def nll(beta, groups, mu, sd, l2=L2_PENALTY):
    """Mean negative log-likelihood of the final picks under a softmax of the scores, plus l2 * |beta|^2, and its gradient."""
    tot = 0.0
    grad = np.zeros_like(beta)
    for _, X, y in groups:
        Z = (X - mu) / sd
        s = Z @ beta
        s = s - s.max()
        p = np.exp(s)
        p /= p.sum()
        tot -= np.log(p[y] + 1e-12)
        grad -= Z[y] - p @ Z
    return tot / len(groups) + l2 * float(beta @ beta), grad / len(groups) + 2.0 * l2 * beta


def fit_logit(groups, l2=L2_PENALTY):
    from scipy.optimize import minimize
    mu, sd = standardiser(groups)
    res = minimize(lambda b: nll(b, groups, mu, sd, l2), np.zeros(len(mu)), jac=True, method="L-BFGS-B")
    return {"beta": [float(x) for x in res.x], "mu": [float(x) for x in mu], "sd": [float(x) for x in sd], "nll": float(res.fun), "n_groups": len(groups)}


def top1(model, groups):
    beta, mu, sd = np.array(model["beta"]), np.array(model["mu"]), np.array(model["sd"])
    return float(np.mean([int(np.argmax(((X - mu) / sd) @ beta)) == y for _, X, y in groups]))


def loco(groups, l2=L2_PENALTY):
    """Leave one cell out: [(cell, n groups, top-1 of the model fitted on the other cells, top-1 of a random pick)]."""
    out = []
    for cell in sorted({g[0] for g in groups}):
        tr = [g for g in groups if g[0] != cell]
        te = [g for g in groups if g[0] == cell]
        if tr and te:
            out.append((cell, len(te), top1(fit_logit(tr, l2), te), float(np.mean([1.0 / len(g[1]) for g in te]))))
    return out


def direction(model, rel):
    """The potential the ranking asks for, in normalised units (max |z| = 1): raw w_j = -beta_j / sd_j (a high score is a low potential), z = w / rel."""
    z = [-b / s / r for b, s, r in zip(model["beta"], model["sd"], rel)]
    if not any(z):
        raise ValueError("the fitted model has no direction")
    return T1.norm(z)


def mixes(d, lambdas=LAMBDAS):
    """{lambda: z}: (1 - lambda) * frag + lambda * d, normalised."""
    e = [0.0] * len(d)
    e[T2.FRAG] = 1.0
    return {lam: T1.norm([(1.0 - lam) * a + lam * b for a, b in zip(e, d)]) for lam in lambdas}


# ------------------------------------------------------------------------------------------------------------------------------ commands
def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cmd_gen(a):
    out = a[0]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 5
    os.makedirs(out, exist_ok=True)
    jobs = [(root, cell, seed, out) for (root, cell) in P.cells_of("design") for seed in GEN_SEEDS]
    t0 = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for path in ex.map(gen_one, *zip(*jobs)):
            print("%s (%d s)" % (os.path.basename(path), time.perf_counter() - t0), flush=True)
    return 0


def cmd_fit(a):
    gen_dir, out = a[0], a[1]
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    groups = load_groups(gen_dir)
    rel = T2.load_rel()
    model = fit_logit(groups)
    rep = loco(groups)
    d = direction(model, rel)
    print("move groups %d over %d cells; mean candidates %.2f; random top-1 %.3f" % (
        len(groups), len({g[0] for g in groups}), np.mean([len(g[1]) for g in groups]), np.mean([1.0 / len(g[1]) for g in groups])))
    for cell, n, acc, rnd in rep:
        print("  held out %-28s n %4d  top-1 %.3f  random %.3f" % (cell, n, acc, rnd))
    print("leave-one-cell-out mean top-1 %.3f (random %.3f)" % (np.mean([r[2] for r in rep]), np.mean([r[3] for r in rep])))
    for nm, b, s, z in zip(P2.NAMES, model["beta"], model["sd"], d):
        print("  %-6s beta %+.3f  sd %.4g  z %+.4f" % (nm, b, s, z))
    res = {"names": list(P2.NAMES), "l2": L2_PENALTY, "model": model, "z_dir": list(d), "mixes": {repr(k): list(v) for k, v in mixes(d).items()},
           "loco": [list(r) for r in rep], "gen_files": sorted(n for n in os.listdir(gen_dir) if n.startswith("gen-"))}
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", out, "sha256", sha256_file(out))
    return 0


def cmd_run(a):
    out = a[0]
    fit_path = a[a.index("--fit") + 1]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 5
    if os.path.exists(WEIGHTS):                                    # before hours of evaluations, not after them
        sys.exit("exists: %s" % WEIGHTS)
    with open(fit_path, encoding="utf-8") as f:
        fit = json.load(f)
    if fit["names"] != list(P2.NAMES):
        sys.exit("the fit is not of these features: %s" % fit_path)
    rel = T2.load_rel()
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "evals.jsonl")
    ev = T2.load_evals(path)
    cells = P.cells_of("design")

    def J(z, seeds=T2.SEEDS, tag=""):
        key = (None if z is None else tuple(z), tuple(seeds))
        if key not in ev:
            t0 = time.perf_counter()
            res, runs = T2.evaluate(z, rel, seeds, workers, cells)
            rec = dict(res, z=None if z is None else list(z), seeds=list(seeds), tag=tag, wall_s=round(time.perf_counter() - t0))
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
            with open(os.path.join(out, "runs-%s.json" % hashlib.sha256(repr(key).encode()).hexdigest()[:12]), "w", encoding="utf-8") as f:
                json.dump({"z": None if z is None else list(z), "seeds": list(seeds), "runs": runs}, f)
            ev[key] = rec
            print("%-14s z=%s J %.3f (n %d, its %.0f, %d s)" % (tag, None if z is None else list(z), rec["J"], rec["n"], rec["its"], rec["wall_s"]), flush=True)
        return ev[key]["J"]

    z0 = T2.start_point()
    j0 = J(z0, tag="start")
    cand = []
    for lam, z in mixes(fit["z_dir"]).items():
        cand.append({"lambda": lam, "z": list(z), "J": J(z, tag="mix %.2f" % lam)})
    best = max(cand, key=lambda c: c["J"])
    cur, j_cur = z0, j0
    accepted = best["J"] >= j0 + T2.MIN_GAIN
    if accepted:
        cur, j_cur = tuple(best["z"]), best["J"]
    print("best mix %.2f J %.3f (start %.3f) -> %s" % (best["lambda"], best["J"], j0, "accepted" if accepted else "not accepted"), flush=True)
    conf = {"B2": J(None, T2.CONFIRM_SEEDS, "confirm B2"), "start": J(z0, T2.CONFIRM_SEEDS, "confirm start"), "final": J(cur, T2.CONFIRM_SEEDS, "confirm final")}
    go = bool(accepted and conf["final"] - conf["start"] >= T2.MIN_GAIN)
    print("confirmation (seeds 4-6): B2 %.3f  start(frag) %.3f  final %.3f  -> %s" % (conf["B2"], conf["start"], conf["final"],
                                                                                    "to the screen" if go else "not to the screen"), flush=True)
    res = {"names": list(P2.NAMES), "rel": rel, "scale": T2.SCALE, "T": T2.T, "z": list(cur), "w": T2.raw(cur, rel), "accepted": accepted, "go_screen": go,
           "J_train": j_cur, "J_start_train": j0, "confirm": conf, "candidates": cand, "fit_sha256": sha256_file(fit_path),
           "n_evals": len(ev), "evals": sorted(({"z": d["z"], "seeds": d["seeds"], "J": d["J"], "tag": d["tag"]} for d in ev.values()),
                                               key=lambda d: (d["seeds"], -d["J"]))}
    with open(WEIGHTS, "x", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", WEIGHTS, "sha256", sha256_file(WEIGHTS), flush=True)
    return 0


def main(a):
    if a[:1] == ["gen"] and len(a) >= 2:
        return cmd_gen(a[1:])
    if a[:1] == ["fit"] and len(a) == 3:
        return cmd_fit(a[1:])
    if a[:1] == ["run"] and len(a) >= 4 and "--fit" in a:
        return cmd_run(a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
