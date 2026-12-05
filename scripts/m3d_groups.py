"""M-3d data replay (docs/orders/m3d-screen-order.md section 4.5): the states and neighbourhoods of the M-3c group files, rebuilt, with the greedy packing
gain and the CPU times of the cascade.

  python scripts/m3d_groups.py replay OUT_DIR GROUPS_DIR ROOT:CELL [ROOT:CELL ...] [--seeds 21,22] [--iters 400] [--only-t 40,200] [--no-sub]
        per cell one file OUT_DIR/<root>.<cell>.npz (rl/ls3_eval.py); refuses an existing file. Exit 1 when the replay is not the M-3c data (S3)
  python scripts/m3d_groups.py manifest OUT_DIR OUT.json
        the sha256, the counts, the replay mismatches and the mean times of every replay file; refuses an existing file; exit 1 when a cell fails D2
  python scripts/m3d_groups.py determinism OUT_DIR GROUPS_DIR ROOT:CELL --only-t 40,200
        replays two states of a cell again (no sub-solves) and compares hand and g_gain with the file in OUT_DIR; exit 1 when they differ

For a cell and a B2 seed (k, N, coverage score, no clock) the trajectory runs `iters` iterations; after the iterations t of rl/ls2_eval.SAMPLE_T the
`group` neighbourhoods of M-3c are drawn again from the same stream (random.Random(seed * 7919 + t)). The nine hand features and the run indices
must equal the group file of M-3c (they do not: S3). What is added per neighbourhood is g_gain and its CPU time (time.process_time); per state the
CPU time of the cascade scorer's rebuild and of group_features of the 16 coverage survivors, and the CPU time of the exact sub-solve of the first four
neighbourhoods (its gain must equal the M-3c gain; a difference is counted, not fatal). The exact gains are those of the M-3c file.
Nothing here reads a sealed cell (as1.load_cell refuses them) and nothing writes outside OUT_DIR."""
import os
import random
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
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
import ls3_model as M3  # noqa: E402
import m3c_groups as G3C  # noqa: E402

SUB_DET = G3C.SUB_DET
SUB_WALL = G3C.SUB_WALL
N_TIMED_SUB = 4
group_path = G3C.group_path
sha256_file = G3C.sha256_file
files_of = G3C.files_of
opt = G3C.opt


def replay_arrays(inst, ref, seeds, iters, k, n_draw, sample=None, only=None, sub=True, log=None):
    """(arrays, meta) of one cell. ref: the arrays of the M-3c group file (ls2_eval.load); only: a set of iterations to keep (the trajectory still
    runs through all of them); sub: also time the exact sub-solve of the first four neighbourhoods of every state."""
    sample = EV.WEIGHT if sample is None else sample
    group = int(ref["gain"].shape[1])
    prep = L.prepare(inst)
    sc = M3.CascadeScorer(inst)
    rows = {"state": [], "hand": [], "ggain": [], "t_greedy": [], "t_feat": [], "t_rebuild": [], "t_rebuild_cover": [], "t_sub": []}
    bad = {"idx": 0, "hand": 0, "routed": 0, "gain": 0, "missing": 0}
    for seed in seeds:
        t0 = time.perf_counter()

        def cb(d, seed=seed):
            t = d["it"] + 1
            if t not in sample or (only is not None and t not in only):
                return
            hit = np.nonzero((ref["seed"] == seed) & (ref["t"] == t))[0]
            if len(hit) != 1:
                bad["missing"] += 1
                return
            s = int(hit[0])
            cur = list(d["cur"])
            rng = random.Random(seed * 7919 + t)
            frees = [L.neighbourhood(inst, cur, "rand", k, rng, t) for _ in range(group)]
            c0 = time.process_time()
            L2.Cover(inst).rebuild(cur)
            c1 = time.process_time()
            sc.rebuild(cur)
            c2 = time.process_time()
            idx, hand = sc.group_features(frees)
            bad["idx"] += int(not np.array_equal(ref["idx"][s], idx.astype(np.int16)))
            bad["hand"] += int(not np.array_equal(ref["hand"][s], hand.astype(np.float32)))
            bad["routed"] += int(int(ref["routed"][s]) != len(cur))
            gg, tg = [], []
            for f in frees:
                a = time.process_time()
                g = M3.g_gain(inst, cur, f)
                tg.append(time.process_time() - a)
                gg.append(g)
            kept = [frees[i] for i in sc.survivors(frees)]
            a = time.process_time()
            sc.group_features(kept)
            t_feat = time.process_time() - a
            ts = np.zeros(N_TIMED_SUB)
            if sub:
                for j in range(N_TIMED_SUB):
                    a = time.process_time()
                    new, name, ncand, det, cut = L2.fast_subsolve(inst, prep, cur, frees[j], SUB_DET, SUB_WALL, seed * 1000003 + t * 64 + j)
                    ts[j] = time.process_time() - a
                    g = -1 if (cut or new is None) else len(new) - len(cur)
                    bad["gain"] += int((g if g >= 0 else -1) != int(ref["gain"][s][j]))
            rows["state"].append(s)
            rows["hand"].append(hand.astype(np.float32))
            rows["ggain"].append(np.array(gg, dtype=np.int16))
            rows["t_greedy"].append(np.array(tg, dtype=np.float64))
            rows["t_feat"].append(t_feat)
            rows["t_rebuild"].append(c2 - c1)
            rows["t_rebuild_cover"].append(c1 - c0)
            rows["t_sub"].append(ts)

        L2.lns2(inst, float("inf"), k, n_draw, L2.Cover(inst), seed, sub_det=SUB_DET, sub_wall=SUB_WALL, max_iters=iters, prep=prep, on_iter=cb)
        if log:
            log("  seed %d: %d states so far, mismatches %s, %.0f s" % (seed, len(rows["state"]), bad, time.perf_counter() - t0))
    st = np.array(rows["state"], dtype=np.int64)

    def stack(name, shape, dtype):
        return np.stack(rows[name]) if rows[name] else np.zeros(shape, dtype=dtype)           # no state kept: empty arrays, not a crash
    arrays = {"seed": ref["seed"][st], "t": ref["t"][st], "w": ref["w"][st], "routed": ref["routed"][st], "gain": ref["gain"][st],
              "hand": stack("hand", (0, group, 9), np.float32), "ggain": stack("ggain", (0, group), np.int16),
              "t_greedy": stack("t_greedy", (0, group), np.float64), "t_feat": np.array(rows["t_feat"], dtype=np.float64),
              "t_rebuild": np.array(rows["t_rebuild"], dtype=np.float64), "t_rebuild_cover": np.array(rows["t_rebuild_cover"], dtype=np.float64),
              "t_sub": stack("t_sub", (0, N_TIMED_SUB), np.float64)}
    meta = {"k": k, "group": group, "n_draw": n_draw, "seeds": list(seeds), "iters": iters, "runs": len(inst.runs), "sample_t": sorted(sample),
            "only_t": None if only is None else sorted(only), "sub": bool(sub), "mismatch": bad, "m": M3.M_CASCADE}
    return arrays, meta


def cmd_replay(a):
    rest = list(a)
    seeds = [21, 22]
    only = None
    sub = True
    if "--no-sub" in rest:
        rest.remove("--no-sub")
        sub = False
    for name in ("--seeds", "--only-t"):
        if name in rest:
            i = rest.index(name)
            v = [int(x) for x in rest[i + 1].split(",")]
            del rest[i:i + 2]
            if name == "--seeds":
                seeds = v
            else:
                only = set(v)
    iters = opt(rest, "--iters", 400)
    if len(rest) < 3:
        sys.exit(__doc__)
    out_dir, gdir = rest[0], rest[1]
    cells = [x.rsplit(":", 1) for x in rest[2:]]
    if any(len(c) != 2 for c in cells):
        sys.exit(__doc__)
    os.makedirs(out_dir, exist_ok=True)
    worst = 0
    for root, cell in cells:
        path = group_path(out_dir, root, cell)
        if os.path.exists(path):
            sys.exit("exists: %s" % path)
        ref_path = group_path(gdir, root, cell)
        t0 = time.perf_counter()
        print("== %s:%s" % (root, cell), flush=True)
        ref, rmeta = EV.load(ref_path)
        inst = as1.load_cell(root, cell)[0]
        arrays, meta = replay_arrays(inst, ref, seeds, iters, rmeta["k"], rmeta["n_draw"], only=only, sub=sub, log=lambda s: print(s, flush=True))
        meta.update({"root": root, "cell": cell, "ref_sha256": sha256_file(ref_path)})
        tmp = path + ".part.npz"
        EV.save(tmp, arrays, meta)
        os.replace(tmp, path)
        m = meta["mismatch"]
        fatal = m["idx"] + m["hand"] + m["routed"] + m["missing"]
        worst = max(worst, 1 if fatal else 0)
        print("   states %d  g_gain>0 on %d of %d draws  mismatches %s  %.0f s" % (
            len(arrays["t"]), int((arrays["ggain"] > 0).sum()), arrays["ggain"].size, m, time.perf_counter() - t0), flush=True)
    return worst


def cell_summary(p):
    data, meta = EV.load(p)
    m = meta["mismatch"]
    S, Gn = data["ggain"].shape
    full = meta.get("only_t") is None and meta.get("sub", True)
    ok = (m["idx"] + m["hand"] + m["routed"] + m["missing"] == 0 and full and S == 80 and Gn == 64
          and bool(np.isfinite(data["t_greedy"]).all()) and bool((data["t_greedy"] >= 0).all()) and data["t_greedy"].shape == data["ggain"].shape
          and bool((data["t_feat"] >= 0).all()) and data["t_sub"].shape == (S, N_TIMED_SUB) and bool((data["t_sub"] >= 0).all()))
    return data, meta, ok


def cmd_manifest(a):
    if len(a) != 2:
        sys.exit(__doc__)
    import json
    out_dir, out = a
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    cells, bad = {}, []
    for p in files_of([out_dir]):
        if p.endswith(".part.npz"):
            continue
        data, meta, ok = cell_summary(p)
        name = "%s.%s" % (os.path.basename(meta["root"]), meta["cell"])
        cells[name] = {"file": os.path.basename(p), "sha256": sha256_file(p), "ref_sha256": meta["ref_sha256"], "states": int(len(data["t"])),
                       "draws": int(data["ggain"].size), "g_gain_positive": int((data["ggain"] > 0).sum()), "mismatch": meta["mismatch"],
                       "mean_ms": {"greedy": 1e3 * float(data["t_greedy"].mean()), "feat16": 1e3 * float(data["t_feat"].mean()),
                                   "rebuild": 1e3 * float(data["t_rebuild"].mean()), "rebuild_cover": 1e3 * float(data["t_rebuild_cover"].mean()),
                                   "sub": 1e3 * float(data["t_sub"].mean())}, "d2_ok": bool(ok), "meta": meta}
        if not ok:
            bad.append(name)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cells": cells, "bad": bad}, f, indent=1, sort_keys=True)
    print("%d cells  bad %s" % (len(cells), bad or "none"))
    return 1 if bad or not cells else 0


def cmd_determinism(a):
    rest = list(a)
    only = None
    if "--only-t" in rest:
        i = rest.index("--only-t")
        only = set(int(x) for x in rest[i + 1].split(","))
        del rest[i:i + 2]
    if len(rest) != 3 or not only:
        sys.exit(__doc__)
    out_dir, gdir, spec = rest
    root, cell = spec.rsplit(":", 1)
    data, meta = EV.load(group_path(out_dir, root, cell))
    ref, rmeta = EV.load(group_path(gdir, root, cell))
    inst = as1.load_cell(root, cell)[0]
    arrays, m2 = replay_arrays(inst, ref, meta["seeds"], max(only), rmeta["k"], rmeta["n_draw"], only=only, sub=False, log=lambda s: print(s, flush=True))
    n = diff = 0
    for i in range(len(arrays["t"])):
        j = np.nonzero((data["seed"] == arrays["seed"][i]) & (data["t"] == arrays["t"][i]))[0]
        assert len(j) == 1
        n += 1
        diff += int(not (np.array_equal(data["ggain"][j[0]], arrays["ggain"][i]) and np.array_equal(data["hand"][j[0]], arrays["hand"][i])))
    print("%s:%s  %d states replayed again, %d differ" % (root, cell, n, diff))
    return 1 if diff or n == 0 else 0


def main():
    a = sys.argv[1:]
    if a[:1] == ["replay"]:
        return cmd_replay(a[1:])
    if a[:1] == ["manifest"]:
        return cmd_manifest(a[1:])
    if a[:1] == ["determinism"]:
        return cmd_determinism(a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
