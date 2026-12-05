"""Second training of the learned potential (docs/orders/m3e-potential-order.md section 5.5): a response-surface search of the eight
weights of scripts/m3e_pot2.py on the design cells. Every evaluation is the J of scripts/m3e_pot.py (routed runs at 40 CPU seconds, 12 design
cells x seeds 1-3) and is written to <out>/evals.jsonl at once, so a killed process continues where it stopped.
  python scripts/m3e_train2.py run <out> [--workers 5]       the search, the confirmation on seeds 4-6, and the weights file
The weights are searched in normalised units z (frag fixed at 1, the other seven in [-1, 1]; raw w = z * rel with rel of
rl/data/m3e/feature-scale2.json, rel[frag] = 1, so z = (0, 0, 1, 0, 0, 0, 0, 0) is exactly the hand potential frag).
Steps: (A) 40 points drawn around the start, z_i ~ N(0, 0.35^2) clipped to [-1, 1] (seeded); (fit) J = a + sum g_i d_i + sum h_i d_i^2 + b [earlier
batch] by least squares over the 40 points, the start and the 16 proposals of the first search (batch column), d = z - start; (B) the fitted
optimum, a coordinate moving only when |g_i| > 1 standard error, h_i < 0 -> -g_i / (2 h_i), else the box edge 0.7, and the half way to it;
accept the better of the two when J >= J(start) + 0.3; (C) confirmation on seeds 4-6 against the start and B2."""
import concurrent.futures as cf
import hashlib
import json
import os
import random
import statistics as st
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import m3e_pot as P  # noqa: E402
import m3e_pot2 as P2  # noqa: E402
import m3e_train as T1  # noqa: E402

T = 40.0
SCALE = 4.0
SEEDS = (1, 2, 3)
CONFIRM_SEEDS = (4, 5, 6)
N_SAMPLES = 40
SD = 0.35
BOUND = 0.7
SIG = 1.0
MIN_GAIN = 0.3
MIN_SLOPE = 1e-6          # a slope under this is rounding noise of the fit (a perfectly flat J), never a direction
RNG_SEED = 20261027
DIM = len(P2.NAMES)
FRAG = P2.NAMES.index("frag")
FIRST_EVALS = os.path.join(REPO, "build", "m3e-es", "train", "evals.jsonl")
SCALE_FILE = os.path.join(REPO, "rl", "data", "m3e", "feature-scale2.json")
WEIGHTS = os.path.join(REPO, "rl", "data", "m3e", "p2-weights.json")


def start_point():
    z = [0.0] * DIM
    z[FRAG] = 1.0
    return tuple(z)


def sample_points(n=N_SAMPLES, seed=RNG_SEED, sd=SD):
    """n distinct points: frag 1, every other coordinate a clipped Gaussian rounded to four places."""
    rnd = random.Random(seed)
    pts = []
    while len(pts) < n:
        z = [0.0] * DIM
        for i in range(DIM):
            z[i] = 1.0 if i == FRAG else max(-1.0, min(1.0, round(rnd.gauss(0.0, sd), 4)))
        z = tuple(x + 0.0 for x in z)
        if z not in pts and z != start_point():
            pts.append(z)
    return pts


def widen(z5):
    """A weight point of the first search (five coordinates) as an eight-coordinate point (the new features at 0)."""
    return tuple(list(z5) + [0.0] * (DIM - len(z5)))


def fit_quadratic(zs, js, batch):
    """Least squares of J on [1, d, d^2, batch] over the seven free coordinates, d = z - start. Returns the coefficients, their standard errors,
    and the fit's residual standard deviation."""
    import numpy as np
    z0 = start_point()
    free = [i for i in range(DIM) if i != FRAG]
    X = np.array([[1.0] + [z[i] - z0[i] for i in free] + [(z[i] - z0[i]) ** 2 for i in free] + [float(b)] for z, b in zip(zs, batch)])
    y = np.array(js, dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = max(1, len(y) - X.shape[1])
    s2 = float(res @ res) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    k = len(free)
    return {"free": free, "a": float(beta[0]), "g": [float(x) for x in beta[1:1 + k]], "h": [float(x) for x in beta[1 + k:1 + 2 * k]],
            "batch": float(beta[-1]), "se_g": [float(x) for x in se[1:1 + k]], "se_h": [float(x) for x in se[1 + k:1 + 2 * k]], "se_batch": float(se[-1]),
            "sd": s2 ** 0.5, "n": len(y), "dof": dof}


def propose(fit, bound=BOUND, sig=SIG):
    """The fitted optimum as a point z (frag 1): coordinates whose linear coefficient is under `sig` standard errors stay at the start."""
    z = list(start_point())
    for i, g, h, se in zip(fit["free"], fit["g"], fit["h"], fit["se_g"]):
        if abs(g) <= max(sig * se, MIN_SLOPE):
            continue
        d = -g / (2.0 * h) if h < 0 else (bound if g > 0 else -bound)
        z[i] = round(max(-bound, min(bound, d)), 4) + 0.0
    return tuple(z)


def halfway(z):
    z0 = start_point()
    return tuple(round(a + 0.5 * (b - a), 4) + 0.0 for a, b in zip(z0, z))


def load_rel():
    with open(SCALE_FILE, encoding="utf-8") as f:
        fs = json.load(f)
    if list(fs["names"]) != list(P2.NAMES) or fs["rel"][FRAG] != 1.0:
        sys.exit("the scale file is not the one of the eight features: %s" % SCALE_FILE)
    return fs["rel"]


def raw(z, rel):
    return [x * r for x, r in zip(z, rel)]


def evaluate(z, rel, seeds, workers, cells):
    """J of the weights z (None: B2, no potential) on the cells and seeds."""
    jobs = [(root, cell, None if z is None else raw(z, rel), SCALE, seed, T) for (root, cell) in cells for seed in seeds]
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(P2.run_one, *zip(*jobs)))
    v = [P.routed_at(r["curve"], T) for r in runs if r["curve"] and r["curve"][-1][0] >= T]
    return {"J": round(st.mean(v), 4), "n": len(v), "its": round(st.mean(r["iters"] for r in runs), 1)}, runs


def load_evals(path):
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                out[(None if d["z"] is None else tuple(d["z"]), tuple(d["seeds"]))] = d
    return out


def first_search_points():
    """(points, J) of the first search (m3e_train.py, seeds 1-3), widened to eight coordinates."""
    out = []
    for key, d in T1.load_evals(FIRST_EVALS).items():
        if tuple(d["seeds"]) == SEEDS:
            out.append((T1.norm(widen(d["z"])), d["J"]))
    return out


def cmd_run(a):
    out = a[0]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 5
    rel = load_rel()
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "evals.jsonl")
    ev = load_evals(path)
    cells = P.cells_of("design")

    def J(z, seeds=SEEDS, tag=""):
        key = (None if z is None else tuple(z), tuple(seeds))
        if key not in ev:
            t0 = time.perf_counter()
            res, runs = evaluate(z, rel, seeds, workers, cells)
            rec = dict(res, z=None if z is None else list(z), seeds=list(seeds), tag=tag, wall_s=round(time.perf_counter() - t0))
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
            with open(os.path.join(out, "runs-%s.json" % hashlib.sha256(repr(key).encode()).hexdigest()[:12]), "w", encoding="utf-8") as f:
                json.dump({"z": None if z is None else list(z), "seeds": list(seeds), "runs": runs}, f)
            ev[key] = rec
            print("%-14s z=%s J %.3f (n %d, its %.0f, %d s)" % (tag, None if z is None else list(z), rec["J"], rec["n"], rec["its"], rec["wall_s"]), flush=True)
        return ev[key]["J"]

    z0 = start_point()
    j0 = J(z0, tag="start")
    pts = sample_points()
    for z in pts:
        J(z, tag="A")
    zs = [z0] + pts
    js = [j0] + [J(z) for z in pts]
    batch = [0] * len(zs)
    for z, j in first_search_points():
        zs.append(z)
        js.append(j)
        batch.append(1)
    fit = fit_quadratic(zs, js, batch)
    print("fit: n %d, residual sd %.3f, batch %+.3f (se %.3f)" % (fit["n"], fit["sd"], fit["batch"], fit["se_batch"]), flush=True)
    for i, g, h, sg, sh in zip(fit["free"], fit["g"], fit["h"], fit["se_g"], fit["se_h"]):
        print("  %-6s g %+7.3f (se %.3f)   h %+7.3f (se %.3f)" % (P2.NAMES[i], g, sg, h, sh), flush=True)
    zfull = T1.norm(propose(fit))
    zhalf = T1.norm(halfway(zfull))
    props = [z for z in (zfull, zhalf) if z != z0]
    scored = [(J(z, tag="B"), z) for z in props]
    history = [{"fit": fit, "full": list(zfull), "half": list(zhalf)}]
    cur, j_cur, accepted = z0, j0, False
    if scored:
        j_best, z_best = max(scored)
        print("best of the fitted steps %s J %.3f (start %.3f)" % (list(z_best), j_best, j0), flush=True)
        if j_best >= j0 + MIN_GAIN:
            cur, j_cur, accepted = z_best, j_best, True
    conf = {"B2": J(None, CONFIRM_SEEDS, "confirm B2"), "start": J(z0, CONFIRM_SEEDS, "confirm start"), "final": J(cur, CONFIRM_SEEDS, "confirm final")}
    go = bool(accepted and conf["final"] - conf["start"] >= MIN_GAIN)
    print("confirmation (seeds 4-6): B2 %.3f  start(frag) %.3f  final %.3f  -> %s" % (conf["B2"], conf["start"], conf["final"],
                                                                                    "to the screen" if go else "not to the screen"), flush=True)
    res = {"names": list(P2.NAMES), "rel": rel, "scale": SCALE, "T": T, "z": list(cur), "w": raw(cur, rel), "accepted": accepted, "go_screen": go,
           "J_train": j_cur, "J_start_train": j0, "confirm": conf, "history": history, "n_evals": len(ev),
           "evals": sorted(({"z": d["z"], "seeds": d["seeds"], "J": d["J"], "tag": d["tag"]} for d in ev.values()),
                           key=lambda d: (d["seeds"], -d["J"]))}
    if os.path.exists(WEIGHTS):
        sys.exit("exists: %s" % WEIGHTS)
    with open(WEIGHTS, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", WEIGHTS, "sha256", hashlib.sha256(open(WEIGHTS, "rb").read()).hexdigest(), flush=True)
    return 0


def main(a):
    if a[:1] == ["run"] and len(a) >= 2:
        return cmd_run(a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
