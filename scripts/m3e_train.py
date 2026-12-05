"""Training of the learned potential P (docs/orders/m3e-potential-order.md section 5.2): direct coordinate search of the five weights on the
design cells. Every evaluation is the J of scripts/m3e_pot.py (routed runs at 40 CPU seconds, 12 design cells x seeds 1-3) and is written
to <out>/evals.jsonl at once, so a killed process continues where it stopped (an evaluated point is never evaluated again).
  python scripts/m3e_train.py run <out> [--workers 5]       the search, the confirmation on seeds 4-6, and the frozen weights file
The weights are searched in normalised units z (max |z| = 1); the raw weights are w = z * REL (REL equalises the feature magnitudes so that
a step of 0.5 means about the same on every feature; REL[frag] = 1, so z = (0, 0, 1, 0, 0) is exactly the hand potential B4b)."""
import concurrent.futures as cf
import hashlib
import json
import os
import statistics as st
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import m3e_pot as P  # noqa: E402

REL = None          # set below from rl/data/m3e/feature-scale.json when it exists, else the constants of the order
T = 40.0
SCALE = 4.0
SEEDS = (1, 2, 3)
CONFIRM_SEEDS = (4, 5, 6)
STEP0 = 0.5
MIN_GAIN = 0.3
MAX_ROUNDS = 4


def norm(z):
    m = max(abs(x) for x in z)
    return tuple(round(x / m, 4) + 0.0 for x in z)


def raw(z, rel):
    return [x * r for x, r in zip(z, rel)]


def evaluate(z, rel, seeds, workers, cells):
    jobs = [(root, cell, raw(z, rel), SCALE, seed, T) for (root, cell) in cells for seed in seeds]
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(P.run_one, *zip(*jobs)))
    v = [P.routed_at(r["curve"], T) for r in runs if r["curve"] and r["curve"][-1][0] >= T]
    return {"J": round(st.mean(v), 4), "n": len(v), "its": round(st.mean(r["iters"] for r in runs), 1)}, runs


def load_evals(path):
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                out[(tuple(d["z"]), tuple(d["seeds"]))] = d
    return out


def cmd_run(a):
    out = a[0]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 5
    with open(os.path.join(REPO, "rl", "data", "m3e", "feature-scale.json"), encoding="utf-8") as f:
        fs = json.load(f)
    rel = fs["rel"]
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "evals.jsonl")
    ev = load_evals(path)
    cells = P.cells_of("design")

    def J(z, seeds=SEEDS, tag=""):
        key = (tuple(z), tuple(seeds))
        if key not in ev:
            t0 = time.perf_counter()
            res, runs = evaluate(z, rel, seeds, workers, cells)
            rec = dict(res, z=list(z), seeds=list(seeds), tag=tag, wall_s=round(time.perf_counter() - t0))
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
            with open(os.path.join(out, "runs-%s.json" % hashlib.sha256(repr(key).encode()).hexdigest()[:12]), "w", encoding="utf-8") as f:
                json.dump({"z": list(z), "seeds": list(seeds), "runs": runs}, f)
            ev[key] = rec
            print("%-14s z=%s J %.3f (n %d, its %.0f, %d s)" % (tag, list(z), rec["J"], rec["n"], rec["its"], rec["wall_s"]), flush=True)
        return ev[key]["J"]

    cur = norm((0, 0, 1, 0, 0))
    j_cur = J(cur, tag="start")
    delta, rounds = STEP0, 0
    history = []
    while rounds < MAX_ROUNDS:
        rounds += 1
        props = []
        for i in range(5):
            for sgn in (1, -1):
                z = list(cur)
                z[i] += sgn * delta
                z = norm(z)
                if z != cur and z not in props:
                    props.append(z)
        scored = [(J(z, tag="r%d d%.2f" % (rounds, delta)), z) for z in props]
        j_best, z_best = max(scored)
        history.append({"round": rounds, "delta": delta, "from": list(cur), "j_from": j_cur, "best": list(z_best), "j_best": j_best})
        print("round %d delta %.2f: best %s J %.3f (current %.3f)" % (rounds, delta, list(z_best), j_best, j_cur), flush=True)
        if j_best >= j_cur + MIN_GAIN:
            cur, j_cur = z_best, j_best
        elif delta == STEP0:
            delta = STEP0 / 2
        else:
            break
    z0 = norm((0, 0, 1, 0, 0))
    conf = {"B2": None, "start": J(z0, CONFIRM_SEEDS, "confirm start"), "final": J(cur, CONFIRM_SEEDS, "confirm final")}
    # B2 on the confirmation seeds (no potential)
    jobs = [(root, cell, None, SCALE, seed, T) for (root, cell) in cells for seed in CONFIRM_SEEDS]
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(P.run_one, *zip(*jobs)))
    conf["B2"] = round(st.mean(P.routed_at(r["curve"], T) for r in runs if r["curve"][-1][0] >= T), 4)
    print("confirmation (seeds 4-6): B2 %.3f  start(frag) %.3f  final %.3f" % (conf["B2"], conf["start"], conf["final"]), flush=True)
    res = {"names": list(P.NAMES), "rel": rel, "scale": SCALE, "T": T, "z": list(cur), "w": raw(cur, rel), "J_train": j_cur,
           "J_start_train": J(z0), "confirm": conf, "history": history, "n_evals": len(ev),
           "evals": sorted(({"z": d["z"], "seeds": d["seeds"], "J": d["J"], "tag": d["tag"]} for d in ev.values()), key=lambda d: (d["seeds"], -d["J"]))}
    dst = os.path.join(REPO, "rl", "data", "m3e")
    os.makedirs(dst, exist_ok=True)
    p = os.path.join(dst, "p-weights.json")
    if os.path.exists(p):
        sys.exit("exists: %s" % p)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", p, "sha256", hashlib.sha256(open(p, "rb").read()).hexdigest(), flush=True)
    return 0


def main(a):
    if a[:1] == ["run"] and len(a) >= 2:
        return cmd_run(a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
