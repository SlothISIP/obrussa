"""M-3c data collection (docs/orders/m3c-learning-order.md section 4.3): groups of neighbourhoods of ONE state, all solved exactly.

  python scripts/m3c_groups.py collect OUT_DIR ROOT:CELL [ROOT:CELL ...] [--seeds 21,22] [--iters 400] [--group 64] [--k 90] [--n-draw 128]
        per cell one file OUT_DIR/<root>.<cell>.npz (rl/ls2_eval.py); refuses an existing file
  python scripts/m3c_groups.py manifest OUT_DIR OUT.json     the sha256 and the counts of every group file of OUT_DIR; refuses an existing file
  python scripts/m3c_groups.py analyse OUT_DIR|FILE.npz ...  the positives by band and the proxy gain of the random, coverage and oracle references

For a cell and a B2 seed: B2 (k, N, coverage score, no clock) runs `iters` iterations; after the iterations t of rl/ls2_eval.SAMPLE_T the state is
kept, `group` random neighbourhoods of it are drawn (the sampler and the size of B2's draws, a random stream of their own so that the trajectory
is the one of an unobserved B2 run), and every one is solved exactly by the sub-solver of B1/B2/L. What is kept per state is in rl/ls2_eval.py.
Nothing here reads a sealed cell (as1.load_cell refuses them) and nothing writes outside OUT_DIR."""
import glob
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RL = os.environ.get("M3_RL") or os.path.join(REPO, "rl")
sys.path.insert(0, HERE)
sys.path.insert(0, RL)
import numpy as np  # noqa: E402
import as1  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import ls2_eval as EV  # noqa: E402
import ls2_model as M2  # noqa: E402

SUB_DET = 2.0
SUB_WALL = 20.0


def opt(rest, name, default, cast=int):
    if name in rest:
        i = rest.index(name)
        v = cast(rest[i + 1])
        del rest[i:i + 2]
        return v
    return default


def group_path(out_dir, root, cell):
    return os.path.join(out_dir, "%s.%s.npz" % (os.path.basename(os.path.normpath(root)), cell))


def collect_arrays(inst, seeds, iters, group, k, n_draw, sample=None, log=None):
    """The arrays and the meta of one cell, plus the final solutions of the trajectories (the B2 runs that were observed)."""
    sample = EV.WEIGHT if sample is None else sample
    prep = L.prepare(inst)
    sc = M2.Ls2Scorer(inst)
    rows = {"seed": [], "t": [], "w": [], "routed": [], "Xagg": [], "idx": [], "hand": [], "gain": []}
    finals = {}
    for seed in seeds:
        t0 = time.perf_counter()

        def cb(d, seed=seed):
            t = d["it"] + 1
            if t not in sample:
                return
            cur = list(d["cur"])
            rng = random.Random(seed * 7919 + t)
            frees = [L.neighbourhood(inst, cur, "rand", k, rng, t) for _ in range(group)]
            sc.rebuild(cur)
            idx, hand = sc.group_features(frees)
            gains = []
            for j, f in enumerate(frees):
                new, name, ncand, det, cut = L2.fast_subsolve(inst, prep, cur, f, SUB_DET, SUB_WALL, seed * 1000003 + t * 64 + j)
                g = -1 if (cut or new is None) else len(new) - len(cur)
                gains.append(g if g >= 0 else -1)
            rows["seed"].append(seed)
            rows["t"].append(t)
            rows["w"].append(sample[t])
            rows["routed"].append(len(cur))
            rows["Xagg"].append(sc.Xagg.copy())
            rows["idx"].append(idx.astype(np.int16))
            rows["hand"].append(hand.astype(np.float32))
            rows["gain"].append(np.array(gains, dtype=np.int16))

        sol, info = L2.lns2(inst, float("inf"), k, n_draw, L2.Cover(inst), seed, sub_det=SUB_DET, sub_wall=SUB_WALL, max_iters=iters, prep=prep,
                            on_iter=cb)
        finals[seed] = sorted(sol)
        if log:
            log("  seed %d: routed %d after %d iterations, %d states so far, %.0f s" % (seed, len(sol), info["iters"], len(rows["t"]),
                                                                                   time.perf_counter() - t0))
    arrays = {"seed": np.array(rows["seed"], dtype=np.int16), "t": np.array(rows["t"], dtype=np.int16), "w": np.array(rows["w"], dtype=np.float32),
              "routed": np.array(rows["routed"], dtype=np.int16), "Xagg": np.stack(rows["Xagg"]).astype(np.float64),
              "idx": np.stack(rows["idx"]), "hand": np.stack(rows["hand"]), "gain": np.stack(rows["gain"])}
    meta = {"k": k, "group": group, "n_draw": n_draw, "seeds": list(seeds), "iters": iters, "sub_det": SUB_DET, "sub_wall": SUB_WALL,
            "runs": len(inst.runs), "sample_t": sorted(sample)}
    return arrays, meta, finals


def cmd_collect(a):
    if len(a) < 2:
        sys.exit(__doc__)
    out_dir, rest = a[0], list(a[1:])
    seeds = [int(x) for x in rest[rest.index("--seeds") + 1].split(",")] if "--seeds" in rest else [21, 22]
    if "--seeds" in rest:
        i = rest.index("--seeds")
        del rest[i:i + 2]
    iters = opt(rest, "--iters", 400)
    group = opt(rest, "--group", 64)
    k = opt(rest, "--k", 90)
    n_draw = opt(rest, "--n-draw", 128)
    cells = [x.rsplit(":", 1) for x in rest]
    if not cells or any(len(c) != 2 for c in cells):
        sys.exit(__doc__)
    os.makedirs(out_dir, exist_ok=True)
    for root, cell in cells:
        path = group_path(out_dir, root, cell)
        if os.path.exists(path):
            sys.exit("exists: %s" % path)
        t0 = time.perf_counter()
        print("== %s:%s" % (root, cell), flush=True)
        inst = as1.load_cell(root, cell)[0]
        arrays, meta, finals = collect_arrays(inst, seeds, iters, group, k, n_draw, log=lambda s: print(s, flush=True))
        meta.update({"root": root, "cell": cell})
        tmp = path + ".part.npz"
        EV.save(tmp, arrays, meta)
        os.replace(tmp, path)
        c = EV.counts({"gain": arrays["gain"], "t": arrays["t"]})
        print("   states %d  draws %d  positives A %d B %d  excluded %d  %.0f s" % (len(arrays["t"]), c["A"]["draws"] + c["B"]["draws"],
                                                                                  c["A"]["positives"], c["B"]["positives"], c["excluded"],
                                                                                  time.perf_counter() - t0), flush=True)
    return 0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_of(items):
    out = []
    for it in items:
        out += sorted(glob.glob(os.path.join(it, "*.npz"))) if os.path.isdir(it) else [it]
    return out


def cmd_manifest(a):
    if len(a) != 2:
        sys.exit(__doc__)
    out_dir, out = a
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    cells = {}
    tot = {"states": 0, "draws": 0, "positives_A": 0, "positives_B": 0, "excluded": 0}
    for p in files_of([out_dir]):
        data, meta = EV.load(p)
        c = EV.counts(data)
        cells["%s.%s" % (os.path.basename(meta["root"]), meta["cell"])] = {
            "file": os.path.basename(p), "sha256": sha256_file(p), "states": int(len(data["t"])), "counts": c, "meta": meta}
        tot["states"] += int(len(data["t"]))
        tot["draws"] += c["A"]["draws"] + c["B"]["draws"]
        tot["positives_A"] += c["A"]["positives"]
        tot["positives_B"] += c["B"]["positives"]
        tot["excluded"] += c["excluded"]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cells": cells, "total": tot}, f, indent=1, sort_keys=True)
    print("%d cells  %s" % (len(cells), tot))
    return 0


def cmd_analyse(a):
    files = files_of(a)
    if not files:
        sys.exit(__doc__)
    rows = []
    for p in files:
        data, meta = EV.load(p)
        c = EV.counts(data)
        pg = {"random": EV.cell_pg_random(data), "cover": EV.cell_pg(data, EV.scores_cov(data)), "oracle": EV.cell_pg_oracle(data)}
        rows.append((meta["cell"], c, pg))
        print("%-26s A: %d states %d positives (%d states with one)  B: %d states %d positives (%d)  excluded %d  PG random %.4f cover %.4f oracle %.4f" % (
            "%s:%s" % (os.path.basename(meta["root"]), meta["cell"]), c["A"]["states"], c["A"]["positives"], c["A"]["states_with_positive"],
            c["B"]["states"], c["B"]["positives"], c["B"]["states_with_positive"], c["excluded"], pg["random"], pg["cover"], pg["oracle"]))
    n = len(rows)
    print("mean over %d cells: PG random %.4f cover %.4f oracle %.4f  (x400: %.1f %.1f %.1f)" % (
        n, sum(r[2]["random"] for r in rows) / n, sum(r[2]["cover"] for r in rows) / n, sum(r[2]["oracle"] for r in rows) / n,
        400 * sum(r[2]["random"] for r in rows) / n, 400 * sum(r[2]["cover"] for r in rows) / n, 400 * sum(r[2]["oracle"] for r in rows) / n))
    return 0


def main():
    a = sys.argv[1:]
    if a[:1] == ["collect"]:
        return cmd_collect(a[1:])
    if a[:1] == ["manifest"]:
        return cmd_manifest(a[1:])
    if a[:1] == ["analyse"]:
        return cmd_analyse(a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
