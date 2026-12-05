"""M-3b driver: the baseline ladder B0-B2 and the learned neighbourhood scorer L (docs/orders/m3b-ladder-order.md).
  python scripts/m3b_run.py check <root>:<cell> ...
        the integrity of built cells (the M-3a check: runs, runs with a candidate, failure codes, audit, timeouts)
  python scripts/m3b_run.py d2 <out.json> <root>:<cell> ... [--hoods 60] [--iters 300] [--k 60] [--state-budget 10]
        D2: B1 is B0 with a faster sub-model. On four states per cell (the start and three states of old-model runs) and --hoods
        neighbourhoods each, the new sub-solve has the old one's solution set and status; on the first two cells lns2 (N = 1) and lns
        (rand) give the same solution after --iters iterations, no clock; and the speed over all cells
  python scripts/m3b_run.py logs <root>:<cell> ... [--seeds 11-34] [--parallel 4] [--out build/m3b-samples] [--budget-per-run 0.1]
        the training logs: B1 (one neighbourhood per iteration, k 60) on every spent cell and seed; one npz per (cell, seed) with the
        neighbourhood, the clock, the gain and the picks of every iteration; resumes (a file that exists is kept); writes manifest.json
        with the sha256 of every file once all of them exist
  python scripts/m3b_run.py prep <root>:<cell> ... [--samples build/m3b-samples] [--seeds 11-34]
        the trainer's data: ds.<cell>.npz (all positives, a fixed share of the negatives) and prep.json; exit 3 (stop S9) when the tail
        positives are fewer than 300
  python scripts/m3b_run.py cvselect <cv.json> [--out <sel.json>]
        the model the order's rule picks from the table rl/ls_train.py cv writes: per grid point the mean over the folds of the tail AUC
        after every epoch, its best epoch, then the highest of those over the grid, ties to the smaller d and then the smaller T
  python scripts/m3b_run.py tune <out.jsonl> <root>:<cell> ... [--ks 60,90] [--ns 8,32,128,512] [--seeds 1,2] [--budget-per-run 0.1]
        B2 on every cell x k x N x seed, one line per run (never overwritten)
  python scripts/m3b_run.py select <out.jsonl>
        the (k, N) the order's rule picks: the highest mean routed over the valid, in-budget lines, then the smaller N, then the smaller k
  python scripts/m3b_run.py read <root> <cell> <name> [--config rl/data/m3b/config.json] [--out <dir>] [--budget-per-run 0.1]
        the four methods on one cell, seeds 1, 2, 3, B0 B1 B2 L in this order, then a replay (no clock) of the seed-1 run of each
        -> <out or root>/<cell>/m3b.<name>.json. Refuses unless rl/data/m3b is committed and unchanged; refuses a second read of a cell.
  python scripts/m3b_run.py gate <out.json> --root <root> --reads <dir> --name <name>
        G3b'' (L - B2 over the cells, bootstrap lower bound > 0 and mean >= 1.0 run), the ladder table, the sensitivities
  python scripts/m3b_run.py verify <root> <cell> <name> [--seed 1] [--out <dir>]
        the kernel's AssignCheck on the B2 and L assignments of one read (SHIP_ROOT must be <root>)
Cells are loaded through rl/as1.load_cell, which refuses a sealed test cell. One thread, one run at a time: the budgets are wall seconds
(run the official stages on an idle machine). A run's budget covers its preprocessing, the scorer's construction and the min-kill
start; the instance and the weights are loaded before the clock starts, as for the other baselines. Nothing here draws a path or makes
a coordinate."""
import hashlib
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import numpy as np  # noqa: E402
import as1  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import assign_scale as S  # noqa: E402
import ls_model as LS  # noqa: E402
import m0b_gate  # noqa: E402
import m3_run as M3  # noqa: E402

SUB_DET = M3.SUB_DET
SUB_WALL = M3.SUB_WALL
OVER = 1.25                                  # a run is over budget when its wall clock exceeds this many budgets
TAIL_S = 10.0                                # the validation subset: iterations from this second on
NEG_KEEP = 0.25                              # the share of the negatives the trainer's data keeps (every positive is kept)
MIN_TAIL_POS = 300                           # stop S9
LOG_K = 60
METHODS = ("B0", "B1", "B2", "L")
READ_SEEDS = (1, 2, 3)
PASS_MEAN = 1.0
CONFIG = os.path.join(REPO, "rl", "data", "m3b", "config.json")
M3A_CONFIG = os.path.join(REPO, "rl", "data", "m3a", "config.json")
SAMPLES = os.path.join(REPO, "build", "m3b-samples")
LADDER = (("B1", "B0"), ("B2", "B1"), ("B2", "B0"), ("L", "B1"), ("L", "B0"))


def opt(rest, name, default, cast=int):
    return M3.opt(rest, name, default, cast)


def parse_seeds(text):
    """'11-34' or '1,2,5-7' -> a sorted list of distinct ints."""
    out = set()
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def cell_args(items):
    cells = [x.rsplit(":", 1) for x in items]
    if not cells or any(len(c) != 2 for c in cells):
        sys.exit(__doc__)
    return cells


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------------------- one run
def run_method(inst, name, cfg, seed, budget, model=None, max_iters=None, skip=(), on_iter=None, start=None):
    """One run of B0, B1, B2 or L: the record (routed, cost, valid, wall, over_budget, the run's info, the solution). cfg: b0_k (B0
    and B1), k and n_draw (B2 and L). The wall clock covers everything from here to the return, the scorer's construction included."""
    t0 = time.perf_counter()
    if name == "B0":
        k, n = cfg["b0_k"], 1
        sol, info = L.lns(inst, budget, k, "rand", seed, start=start, sub_det=SUB_DET, sub_wall=SUB_WALL, max_iters=max_iters,
                          skip_iters=skip)
    elif name in ("B1", "B2", "L"):
        if name == "B1":
            k, n, scorer = cfg["b0_k"], 1, None
        elif name == "B2":
            k, n, scorer = cfg["k"], cfg["n_draw"], L2.Cover(inst)
        else:
            k, n, scorer = cfg["k"], cfg["n_draw"], LS.LsScorer(inst, model)
        left = budget - (time.perf_counter() - t0)
        sol, info = L2.lns2(inst, left, k, n, scorer, seed, start=start, sub_det=SUB_DET, sub_wall=SUB_WALL, max_iters=max_iters,
                            skip_iters=skip, on_iter=on_iter)
    else:
        raise ValueError("method %r" % (name,))
    wall = time.perf_counter() - t0
    ev = inst.evaluate(sol)
    info = dict(info)
    info.pop("wall", None)
    return {"method": name, "seed": seed, "k": k, "n_draw": n, "routed": ev["routed"], "cost": round(ev["cost"], 3),
            "valid": bool(ev["valid"]), "wall": round(wall, 3), "over_budget": bool(wall > OVER * budget), "info": info,
            "sol": sorted(sol)}


# --------------------------------------------------------------------------------------------------------------------------- D2
def compare_subsolves(inst, prep, cur, frees):
    """The old and the new sub-solve on the same neighbourhoods, alternating: (identical, different, seconds old, seconds new, the
    indices that differ). Identical = both infeasible or the same solution set, and the same status name."""
    same, diffs, t_old, t_new = 0, [], 0.0, 0.0
    for i, f in enumerate(frees):
        t0 = time.perf_counter()
        o = L.subsolve(inst, prep, cur, f, SUB_DET, SUB_WALL, i)
        t1 = time.perf_counter()
        w = L2.fast_subsolve(inst, prep, cur, f, SUB_DET, SUB_WALL, i)
        t2 = time.perf_counter()
        t_old += t1 - t0
        t_new += t2 - t1
        if (o[0] is None) == (w[0] is None) and (o[0] is None or set(o[0]) == set(w[0])) and o[1] == w[1]:
            same += 1
        else:
            diffs.append(i)
    return same, len(diffs), t_old, t_new, diffs


def cmd_d2(a):
    if len(a) < 2:
        sys.exit(__doc__)
    out, rest = a[0], list(a[1:])
    hoods = opt(rest, "--hoods", 60)
    iters = opt(rest, "--iters", 300)
    k = opt(rest, "--k", LOG_K)
    state_budget = opt(rest, "--state-budget", 10.0, float)
    cells = cell_args(rest)
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    res = {"hoods": hoods, "iters": iters, "k": k, "cells": {}}
    for ci, (root, cell) in enumerate(cells):
        inst, pool, tab = as1.load_cell(root, cell)
        prep = L.prepare(inst)
        start, _ = S.min_kill(inst, "mk")
        states = [("start", list(inst.legalize(list(start))))]
        for seed in (101, 102, 103):                                   # final states of runs of the old model, so the check is not circular
            sol, _ = L.lns(inst, state_budget, k, "rand", seed, sub_det=SUB_DET, sub_wall=SUB_WALL, prep=prep)
            states.append(("final%d" % seed, list(sol)))
        row = {"states": {}, "same": 0, "different": 0, "t_old": 0.0, "t_new": 0.0}
        for name, cur in states:
            rng = random.Random(5)
            frees = [L.neighbourhood(inst, cur, "rand", k, rng, i) for i in range(hoods)]
            same, diff, t_old, t_new, diffs = compare_subsolves(inst, prep, cur, frees)
            row["states"][name] = {"routed": len(cur), "same": same, "different": diff, "t_old": round(t_old, 3), "t_new": round(t_new, 3),
                                   "differ_at": diffs}
            row["same"] += same
            row["different"] += diff
            row["t_old"] += t_old
            row["t_new"] += t_new
        row["speedup"] = row["t_old"] / max(row["t_new"], 1e-9)
        if ci < 2:                                                     # the loops: the same solution after `iters` iterations
            s_old, i_old = L.lns(inst, float("inf"), k, "rand", 1, sub_det=SUB_DET, sub_wall=SUB_WALL, max_iters=iters)
            s_new, i_new = L2.lns2(inst, float("inf"), k, 1, None, 1, sub_det=SUB_DET, sub_wall=SUB_WALL, max_iters=iters)
            row["loop"] = {"iters": [i_old["iters"], i_new["iters"]], "equal": sorted(s_old) == sorted(s_new), "routed": [len(s_old), len(s_new)],
                           "time_cut": [i_old["time_cut"], i_new["time_cut"]]}
        res["cells"][cell] = row
        print("%-14s identical %d of %d  speed x%.2f  (old %.1f s, new %.1f s)%s" % (
            cell, row["same"], row["same"] + row["different"], row["speedup"], row["t_old"], row["t_new"],
            "" if "loop" not in row else "  loop %s (%d iterations, routed %d / %d)" % ("equal" if row["loop"]["equal"] else "DIFFERENT", i_new["iters"],
                                                                                    len(s_old), len(s_new))), flush=True)
    sp = [r["speedup"] for r in res["cells"].values()]
    res["mean_speedup"] = sum(sp) / len(sp)
    res["all_identical"] = all(r["different"] == 0 for r in res["cells"].values())
    res["loops_equal"] = all(r["loop"]["equal"] for r in res["cells"].values() if "loop" in r)
    res["ok"] = bool(res["all_identical"] and res["loops_equal"] and res["mean_speedup"] >= 1.8)
    print("D2: identical %s, loops equal %s, mean speed x%.2f (>= 1.8) -> %s" % (res["all_identical"], res["loops_equal"], res["mean_speedup"],
                                                                              "ok" if res["ok"] else "FAILS"))
    M3.write_new(out, res)
    return 0 if res["ok"] else 1


# ------------------------------------------------------------------------------------------------------------------------- the logs
def collect_run(inst, seed, budget, k=None):
    """B1 with N = 1 on one instance, recording every iteration: the neighbourhood (run ids), the clock since the start of the run,
    the gain, the version of the picks before the iteration, whether the clock cut the sub-solve; and the picks of every version
    (version 0 = the start). Returns (arrays, meta)."""
    k = LOG_K if k is None else k
    t_pre = time.perf_counter()
    start, _ = S.min_kill(inst, "mk")
    cur0 = list(inst.legalize(list(start)))
    off = time.perf_counter() - t_pre
    rec = {"free": [], "t": [], "gain": [], "ver": [], "cut": []}
    picks = [sorted(cur0)]

    def on_iter(d):
        rec["free"].append(sorted(d["free"]))
        rec["t"].append(off + d["t"])
        rec["gain"].append(d["gain"])
        rec["ver"].append(d["version"] - (1 if d["changed"] else 0))
        rec["cut"].append(d["cut"])
        if d["changed"]:
            picks.append(sorted(d["cur"]))

    sol, info = L2.lns2(inst, budget - off, k, 1, None, seed, start=cur0, sub_det=SUB_DET, sub_wall=SUB_WALL, on_iter=on_iter)
    wall = time.perf_counter() - t_pre
    ev = inst.evaluate(sol)
    if len(picks) != info["version"] + 1 or len(rec["t"]) != info["iters"]:
        raise RuntimeError("the recorder lost an iteration (%d picks for version %d, %d records for %d iterations)" % (
            len(picks), info["version"], len(rec["t"]), info["iters"]))
    lens = np.array([len(p) for p in picks], dtype=np.int64)
    arrays = {"free": np.array(rec["free"], dtype=np.int32).reshape(len(rec["t"]), k), "t": np.array(rec["t"], dtype=np.float64),
              "gain": np.array(rec["gain"], dtype=np.int16), "ver": np.array(rec["ver"], dtype=np.int32),
              "cut": np.array(rec["cut"], dtype=bool), "picks": np.array([c for p in picks for c in p], dtype=np.int32),
              "picks_off": np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)}
    meta = {"seed": seed, "k": k, "budget_s": round(budget, 3), "routed": ev["routed"], "valid": bool(ev["valid"]),
            "legalized": info["legalized"], "iters": info["iters"], "gain": info["gain"], "plateau": info["plateau"],
            "neg": info["neg"], "time_cut": info["time_cut"], "start": info["start"], "versions": info["version"] + 1,
            "wall": round(wall, 3), "mk_s": round(off, 3), "positives": int((arrays["gain"] > 0).sum()),
            "tail_positives": int(((arrays["gain"] > 0) & (arrays["t"] >= TAIL_S)).sum())}
    return arrays, meta


def sample_path(out, cell, seed):
    return os.path.join(out, "%s.s%d.npz" % (cell, seed))


def save_samples(path, arrays, meta):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    os.replace(tmp, path)


def load_samples(path):
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    return arrays, meta


def cmd_logs_cell(a):
    if len(a) < 3:
        sys.exit(__doc__)
    out, root, cell = a[:3]
    rest = a[3:]
    seeds = parse_seeds(opt(rest, "--seeds", "11-34", str))
    per_run = opt(rest, "--budget-per-run", 0.1, float)
    if rest:
        sys.exit(__doc__)
    os.makedirs(out, exist_ok=True)
    todo = [s for s in seeds if not os.path.exists(sample_path(out, cell, s))]
    if not todo:
        print("%s: all %d files exist" % (cell, len(seeds)), flush=True)
        return 0
    inst, pool, tab = as1.load_cell(root, cell)
    b = per_run * len(inst.runs)
    for seed in todo:
        arrays, meta = collect_run(inst, seed, b)
        meta["cell"] = cell
        save_samples(sample_path(out, cell, seed), arrays, meta)
        print("%-14s seed %2d  routed %4d (start %4d) valid %s legalized %d  iters %4d  positives %3d tail %3d  wall %6.2f" % (
            cell, seed, meta["routed"], meta["start"], meta["valid"], meta["legalized"], meta["iters"], meta["positives"],
            meta["tail_positives"], meta["wall"]), flush=True)
    return 0


def write_manifest(out, cells, seeds):
    """manifest.json of the sample files (sha256, counts) once every file exists; the totals the order reports."""
    path = os.path.join(out, "manifest.json")
    if os.path.exists(path):
        sys.exit("exists: %s" % path)
    files, tot = {}, {"runs": 0, "iterations": 0, "positives": 0, "tail_positives": 0, "all_valid": True, "max_legalized": 0}
    for cell in cells:
        for s in seeds:
            p = sample_path(out, cell, s)
            if not os.path.isfile(p):
                sys.exit("missing: %s" % p)
            _, meta = load_samples(p)
            files[os.path.basename(p)] = {"sha256": sha256_file(p), "routed": meta["routed"], "valid": meta["valid"],
                                          "legalized": meta["legalized"], "iters": meta["iters"], "positives": meta["positives"],
                                          "tail_positives": meta["tail_positives"], "wall": meta["wall"]}
            tot["runs"] += 1
            tot["iterations"] += meta["iters"]
            tot["positives"] += meta["positives"]
            tot["tail_positives"] += meta["tail_positives"]
            tot["all_valid"] = tot["all_valid"] and meta["valid"]
            tot["max_legalized"] = max(tot["max_legalized"], meta["legalized"])
    obj = {"cells": cells, "seeds": seeds, "totals": tot, "files": files}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    return obj


def cmd_logs(a):
    if not a:
        sys.exit(__doc__)
    rest = list(a)
    seeds_text = opt(rest, "--seeds", "11-34", str)
    parallel = opt(rest, "--parallel", 4)
    out = opt(rest, "--out", SAMPLES, str)
    per_run = opt(rest, "--budget-per-run", 0.1, float)
    cells = cell_args(rest)
    seeds = parse_seeds(seeds_text)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "manifest.json")):
        sys.exit("exists: %s" % os.path.join(out, "manifest.json"))
    queue = list(cells)
    running = []
    failed = 0
    while queue or running:
        while queue and len(running) < parallel:
            root, cell = queue.pop(0)
            logf = open(os.path.join(out, "%s.log" % cell), "a", encoding="utf-8")
            cmd = [sys.executable, "-u", "-W", "ignore", os.path.abspath(__file__), "logs-cell", out, root, cell, "--seeds", seeds_text,
                   "--budget-per-run", str(per_run)]
            running.append((cell, subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT), logf))
            print("started %s" % cell, flush=True)
        time.sleep(5)
        for item in list(running):
            cell, proc, logf = item
            if proc.poll() is not None:
                logf.close()
                running.remove(item)
                failed += proc.returncode != 0
                print("%s: exit %d" % (cell, proc.returncode), flush=True)
    if failed:
        sys.exit("%d workers failed" % failed)
    obj = write_manifest(out, [c for _, c in cells], seeds)
    t = obj["totals"]
    print("LOGS DONE: %d runs, %d iterations, %d positives, %d tail positives, all valid %s, max legalized %d" % (
        t["runs"], t["iterations"], t["positives"], t["tail_positives"], t["all_valid"], t["max_legalized"]), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------------------------------- the data
def dataset_of(inst, sc, arrays, rng_seed):
    """The trainer's rows of one logged run: every positive and a NEG_KEEP share of the negatives (a fixed generator), not the iterations
    the clock cut; in iteration order. sc: an LsScorer without a model, shared over the runs of a cell."""
    gain, ver, t, cut, free = arrays["gain"], arrays["ver"], arrays["t"], arrays["cut"], arrays["free"]
    n_it = len(t)
    y = gain > 0
    keep = (~cut) & (y | (np.random.default_rng(rng_seed).random(n_it) < NEG_KEEP))
    idx = np.nonzero(keep)[0]
    k = free.shape[1]
    if len(idx) == 0:
        return None
    X = np.zeros((len(idx), k, LS.in_dim(sc.T)), dtype=np.float32)
    covn = np.zeros(len(idx))
    frac = np.zeros(len(idx))
    hand = np.zeros((len(idx), 5))
    pos = {int(i): j for j, i in enumerate(idx)}
    off, flat = arrays["picks_off"], arrays["picks"]
    for v in np.unique(ver[idx]):
        sel = idx[ver[idx] == v]
        sc.rebuild(flat[off[v]:off[v + 1]].tolist())
        x, c, f, h = sc.sample_inputs([set(free[i].tolist()) for i in sel])
        for j, i in enumerate(sel):
            p = pos[int(i)]
            X[p], covn[p], frac[p], hand[p] = x[j], c[j], f[j], h[j]
    return {"X": X, "covn": covn, "frac": frac, "hand": hand, "y": y[idx].astype(np.float64), "t": t[idx]}


def cmd_prep(a):
    if not a:
        sys.exit(__doc__)
    rest = list(a)
    samples = opt(rest, "--samples", SAMPLES, str)
    seeds = parse_seeds(opt(rest, "--seeds", "11-34", str))
    cells = cell_args(rest)
    summary, pos_tail = {}, 0
    for ci, (root, cell) in enumerate(cells):
        final = os.path.join(samples, "ds.%s.npz" % cell)
        if os.path.exists(final):
            sys.exit("exists: %s" % final)
        inst, pool, tab = as1.load_cell(root, cell)
        sc = LS.LsScorer(inst, None, 2)
        parts = []
        for s in seeds:
            arrays, meta = load_samples(sample_path(samples, cell, s))
            d = dataset_of(inst, sc, arrays, 1000 * ci + s)
            if d is not None:
                d["seed"] = np.full(len(d["y"]), s, dtype=np.int32)
                parts.append(d)
        ds = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        with open(final + ".tmp", "wb") as f:
            np.savez_compressed(f, **ds)
        os.replace(final + ".tmp", final)
        n_pos = int(ds["y"].sum())
        n_tail = int(((ds["y"] > 0) & (ds["t"] >= TAIL_S)).sum())
        pos_tail += n_tail
        summary[cell] = {"rows": int(len(ds["y"])), "positives": n_pos, "tail_positives": n_tail, "file": os.path.basename(final),
                         "sha256": sha256_file(final)}
        print("%-14s rows %6d  positives %5d  tail positives %5d" % (cell, len(ds["y"]), n_pos, n_tail), flush=True)
    path = os.path.join(samples, "prep.json")
    if os.path.exists(path):
        sys.exit("exists: %s" % path)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"neg_keep": NEG_KEEP, "tail_s": TAIL_S, "cells": summary, "tail_positives": pos_tail}, f, indent=1, sort_keys=True)
        f.write("\n")
    if pos_tail < MIN_TAIL_POS:
        print("S9: %d tail positives, fewer than %d" % (pos_tail, MIN_TAIL_POS))
        return 3
    return 0


# ------------------------------------------------------------------------------------------------------------------------- the tuning
def select_rows(rows):
    """Lines of the tuning file -> (table, pick): the mean routed of every (k, N) over the valid in-budget lines; the highest mean wins,
    then the smaller N, then the smaller k."""
    by = {}
    for r in rows:
        if r["valid"] and not r["over_budget"]:
            by.setdefault((r["k"], r["n_draw"]), []).append(r["routed"])
    table = sorted(((sum(v) / len(v), len(v), k, n) for (k, n), v in by.items()), key=lambda t: (-t[0], t[3], t[2]))
    return table, ((table[0][2], table[0][3]) if table else None)


def cmd_tune(a):
    if len(a) < 2:
        sys.exit(__doc__)
    out, rest = a[0], list(a[1:])
    ks = [int(x) for x in opt(rest, "--ks", "60,90", str).split(",")]
    ns = [int(x) for x in opt(rest, "--ns", "8,32,128,512", str).split(",")]
    seeds = [int(x) for x in opt(rest, "--seeds", "1,2", str).split(",")]
    per_run = opt(rest, "--budget-per-run", 0.1, float)
    cells = cell_args(rest)
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for root, cell in cells:
            inst, pool, tab = as1.load_cell(root, cell)
            b = per_run * len(inst.runs)
            for k in ks:
                for n in ns:
                    for seed in seeds:
                        r = run_method(inst, "B2", {"b0_k": LOG_K, "k": k, "n_draw": n}, seed, b)
                        i = r["info"]
                        line = {"cell": cell, "runs": len(inst.runs), "k": k, "n_draw": n, "seed": seed, "budget_s": b,
                                "routed": r["routed"], "valid": r["valid"], "wall": r["wall"], "over_budget": r["over_budget"],
                                "start": i["start"], "iters": i["iters"], "gain": i["gain"], "plateau": i["plateau"],
                                "time_cut": i["time_cut"], "legalized": i["legalized"], "score_s": i["score_s"],
                                "rebuild_s": i["rebuild_s"], "rebuilds": i["rebuilds"]}
                        f.write(json.dumps(line, sort_keys=True) + "\n")
                        f.flush()
                        print("%-14s k %3d N %3d seed %d  routed %4d (start %4d) valid %s wall %6.2f iters %5d" % (
                            cell, k, n, seed, r["routed"], i["start"], r["valid"], r["wall"], i["iters"]), flush=True)
    return 0


def cmd_select(a):
    if len(a) != 1:
        sys.exit(__doc__)
    with open(a[0], encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    table, pick = select_rows(rows)
    cells = sorted({r["cell"] for r in rows})
    print("%d cells, %d lines in the file, %d valid and in budget" % (len(cells), len(rows), sum(1 for r in rows if r["valid"] and not r["over_budget"])))
    for mean, n, k, nd in table:
        print("  k %3d  N %3d  mean routed %8.3f  (%d lines)%s" % (k, nd, mean, n, "   <- pick" if (k, nd) == pick else ""))
    print("pick: %s" % (json.dumps({"k": pick[0], "n_draw": pick[1]}) if pick else "none"))
    return 0


# ------------------------------------------------------------------------------------------------------------------ the model choice
def cv_pick(cv):
    """cv: the table of rl/ls_train.py cv -> the pick and the table. A grid point's score is the best epoch of the mean (over the folds)
    tail AUC curve; the highest score wins, ties to the smaller d, then the smaller T."""
    folds = cv["folds"]
    rows = []
    for g in cv["grid"]:
        curves = [g["tail"][c] for c in folds]
        if any(len(x) != len(curves[0]) for x in curves) or not curves[0]:
            raise ValueError("fold curves of unequal length")
        if any(v != v for x in curves for v in x):
            raise ValueError("a fold has no tail positives or no tail negatives (NaN AUC)")
        mean = [sum(x[e] for x in curves) / len(curves) for e in range(len(curves[0]))]
        best = max(range(len(mean)), key=lambda e: (mean[e], -e))
        rows.append({"d": g["d"], "T": g["T"], "epochs": best + 1, "mean_auc": mean[best],
                     "per_fold": {c: g["tail"][c][best] for c in folds}, "mean_by_epoch": mean})
    top = min(rows, key=lambda r: (-r["mean_auc"], r["d"], r["T"]))
    ref = {name: sum(cv["reference"][name][c][0] for c in folds) / len(folds) for name in ("cover", "logistic")}
    return {"d": top["d"], "T": top["T"], "epochs": top["epochs"], "cv_mean_auc": top["mean_auc"], "table": rows,
            "reference_mean_tail_auc": ref, "folds": folds}


def cmd_cvselect(a):
    if not a:
        sys.exit(__doc__)
    rest = list(a[1:])
    out = opt(rest, "--out", None, str)
    if rest:
        sys.exit(__doc__)
    with open(a[0], encoding="utf-8") as f:
        cv = json.load(f)
    sel = cv_pick(cv)
    print("%d folds: %s" % (len(sel["folds"]), " ".join(sel["folds"])))
    for r in sel["table"]:
        print("  d %2d T %d  best epoch %2d  mean tail AUC %.4f   per fold %s%s" % (
            r["d"], r["T"], r["epochs"], r["mean_auc"], " ".join("%.3f" % v for v in r["per_fold"].values()),
            "   <- pick" if (r["d"], r["T"]) == (sel["d"], sel["T"]) else ""))
    print("  references (mean tail AUC over the same folds): coverage score %.4f, logistic on the five hand-made features %.4f" % (
        sel["reference_mean_tail_auc"]["cover"], sel["reference_mean_tail_auc"]["logistic"]))
    print("pick: %s" % json.dumps({"d": sel["d"], "T": sel["T"], "epochs": sel["epochs"], "cv_mean_auc": sel["cv_mean_auc"]}))
    if out:
        M3.write_new(out, sel)
    return 0


# ----------------------------------------------------------------------------------------------------------------------- the read
def frozen_ok(path, repo=REPO):
    """The frozen directory (the one that holds the config) is committed and unchanged."""
    d = os.path.dirname(os.path.abspath(path))
    st = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", d], capture_output=True, text=True)
    tr = subprocess.run(["git", "-C", repo, "ls-files", "--error-unmatch", os.path.abspath(path)], capture_output=True, text=True)
    return st.returncode == 0 and st.stdout.strip() == "" and tr.returncode == 0


def load_frozen(config_path=None, m3a_path=None, check_git=True):
    """(cfg, model): the frozen configuration and the weights it names (sha256 and id checked)."""
    config_path = config_path or CONFIG
    m3a_path = m3a_path or M3A_CONFIG
    with open(config_path, encoding="utf-8") as f:
        c = json.load(f)
    with open(m3a_path, encoding="utf-8") as f:
        b0 = json.load(f)["500"]
    if b0["mode"] != "rand":
        sys.exit("the M-3a configuration of 500 runs is not rand: %s" % (b0,))
    wp = os.path.join(os.path.dirname(os.path.abspath(config_path)), c["model_id"] + ".json")
    if sha256_file(wp) != c["weights_sha256"]:
        sys.exit("the weights file does not match the frozen sha256: %s" % wp)
    model = LS.LsModel.load(wp)
    if model.id != c["model_id"]:
        sys.exit("the weights file has the id %s, the configuration names %s" % (model.id, c["model_id"]))
    if check_git and not frozen_ok(config_path):
        sys.exit("%s is not committed and unchanged: freeze before reading (D6)" % os.path.dirname(config_path))
    cfg = {"b0_k": b0["k"], "k": c["k"], "n_draw": c["n_draw"], "model_id": c["model_id"], "hparams": c.get("hparams")}
    return cfg, model


def read_cell(inst, cell, cfg, model, per_run=0.1, seeds=READ_SEEDS, log=print):
    """The four methods on one instance: seeds in order, B0 B1 B2 L within a seed; then the replay of the first seed of each method."""
    n = len(inst.runs)
    b = per_run * n
    res = {"cell": cell, "runs": n, "budget_s": b, "sub_det": SUB_DET, "sub_wall": SUB_WALL, "seeds": list(seeds),
           "config": {k: cfg[k] for k in ("b0_k", "k", "n_draw", "model_id")}, "methods": {m: [] for m in METHODS}, "replay": {}}
    for seed in seeds:
        for m in METHODS:
            r = run_method(inst, m, cfg, seed, b, model)
            res["methods"][m].append(r)
            i = r["info"]
            log("  seed %d %-2s  routed %4d (start %4d)  valid %s  wall %6.2f s%s  iters %5d  gain %3d  time_cut %d  legalized %d" % (
                seed, m, r["routed"], i["start"], r["valid"], r["wall"], "  OVER BUDGET" if r["over_budget"] else "", i["iters"],
                i["gain"], i["time_cut"], i["legalized"]))
    for m in METHODS:
        first = res["methods"][m][0]
        t0 = time.perf_counter()
        rp = run_method(inst, m, cfg, seeds[0], float("inf"), model, max_iters=first["info"]["iters"], skip=first["info"]["cut_iters"])
        res["replay"][m] = {"equal": rp["sol"] == first["sol"], "routed": rp["routed"], "wall": round(time.perf_counter() - t0, 3)}
        log("  replay %-2s %s (routed %d)" % (m, "equal" if res["replay"][m]["equal"] else "DIFFERENT", rp["routed"]))
    return res


def head_commit():
    r = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def cmd_read(a):
    if len(a) < 3:
        sys.exit(__doc__)
    root, cell, name = a[:3]
    rest = list(a[3:])
    config = opt(rest, "--config", CONFIG, str)
    out = opt(rest, "--out", root, str)
    per_run = opt(rest, "--budget-per-run", 0.1, float)
    if rest:
        sys.exit(__doc__)
    final = os.path.join(out, cell, "m3b.%s.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    cfg, model = load_frozen(config)
    inst, pool, tab = as1.load_cell(root, cell)
    print("%s: %d runs, %d candidates, budget %.1f s, B0/B1 k %d, B2/L k %d N %d, model %s" % (
        cell, len(inst.runs), len(inst.ids), per_run * len(inst.runs), cfg["b0_k"], cfg["k"], cfg["n_draw"], cfg["model_id"]), flush=True)
    res = read_cell(inst, cell, cfg, model, per_run, log=lambda s: print(s, flush=True))
    res["head"] = head_commit()
    M3.write_new(final, res)
    return 0


# ---------------------------------------------------------------------------------------------------------------------- the gate
def classify(mean, lower):
    """G3b'': pass when the lower bound is above 0 and the mean is at least one run; a borderline when only one of the two holds."""
    if lower > 0 and mean >= PASS_MEAN:
        return "pass"
    if lower > 0 or mean >= PASS_MEAN:
        return "borderline"
    return "fail"


def stat(values):
    return {"mean": sum(values) / len(values), "lower": m0b_gate.bootstrap_lower(values), "values": list(values)}


def run_ok(r):
    return bool(r["valid"] and not r["over_budget"] and r["info"]["legalized"] == 0)


def gate_reads(reads):
    """reads: {cell: the read file}. The G3b'' verdict (L - B2 over the cells), the ladder, the sensitivities, the integrity of the 72 runs."""
    cells = sorted(reads)
    seeds = reads[cells[0]]["seeds"]
    bad = []
    for c in cells:
        rd = reads[c]
        for m in METHODS:
            runs = rd["methods"][m]
            if len(runs) != len(seeds):
                bad.append("%s %s has %d runs" % (c, m, len(runs)))
            for r in runs:
                if not run_ok(r):
                    bad.append("%s %s seed %d: valid %s over_budget %s legalized %d" % (c, m, r["seed"], r["valid"], r["over_budget"], r["info"]["legalized"]))
            if not rd["replay"][m]["equal"]:
                bad.append("%s %s: the replay differs" % (c, m))
        if rd["config"]["b0_k"] != reads[cells[0]]["config"]["b0_k"] or rd["config"]["model_id"] != reads[cells[0]]["config"]["model_id"]:
            bad.append("%s: another configuration" % c)
    V = {m: [sum(r["routed"] for r in reads[c]["methods"][m]) / len(seeds) for c in cells] for m in METHODS}

    def diff(a, b):
        return [x - y for x, y in zip(V[a], V[b])]

    main = stat(diff("L", "B2"))
    main["verdict"] = classify(main["mean"], main["lower"])
    ladder = {}
    for a, b in LADDER:
        s = stat(diff(a, b))
        s["all_positive"] = all(v > 0 for v in s["values"])
        ladder["%s-%s" % (a, b)] = s
    # (a) the cell x seed units; (b) the cells of one seed; (c) the pairs where L gave B2's assignment
    units = [reads[c]["methods"]["L"][i]["routed"] - reads[c]["methods"]["B2"][i]["routed"] for c in cells for i in range(len(seeds))]
    same = sum(1 for c in cells for i in range(len(seeds)) if reads[c]["methods"]["L"][i]["sol"] == reads[c]["methods"]["B2"][i]["sol"])
    by_seed = {}
    for c, d in zip(cells, main["values"]):
        by_seed.setdefault(as1.parse(c)[2], []).append(d)
    return {"cells": cells, "seeds": seeds, "seed": m0b_gate.SEED, "draws": m0b_gate.DRAWS, "pass_mean": PASS_MEAN,
            "weak_power": len(cells) < 10, "ok": not bad, "problems": bad, "values": V, "g3bpp": main, "ladder": ladder,
            "adopt_b2": ladder["B2-B1"]["lower"] > 0, "adopt_b1": True,
            "sens_units": dict(stat(units), n=len(units)), "sens_by_seed": {str(s): sum(v) / len(v) for s, v in sorted(by_seed.items())},
            "sens_same_solution": {"pairs": same, "of": len(cells) * len(seeds)}}


def cmd_gate(a):
    if len(a) < 1:
        sys.exit(__doc__)
    out, rest = a[0], list(a[1:])
    root = opt(rest, "--root", None, str)
    reads_dir = opt(rest, "--reads", None, str)
    name = opt(rest, "--name", "m3b", str)
    if rest or root is None or reads_dir is None:
        sys.exit(__doc__)
    reads = {}
    for d in sorted(os.listdir(root)):
        p = os.path.join(reads_dir, d, "m3b.%s.json" % name)
        if os.path.isfile(p):
            as1.refuse(os.path.join(root, d))
            with open(p, encoding="utf-8") as f:
                reads[d] = json.load(f)
    if not reads:
        sys.exit("no reads under %s" % reads_dir)
    g = gate_reads(reads)
    print("cells: %s" % " ".join(g["cells"]))
    for m in METHODS:
        print("  V(%-2s) %s" % (m, " ".join("%7.2f" % v for v in g["values"][m])))
    print("G3b'' L - B2:  mean %6.2f  lower %6.2f  -> %s%s" % (g["g3bpp"]["mean"], g["g3bpp"]["lower"], g["g3bpp"]["verdict"].upper(),
                                                                 "   (weak power: fewer than 10 cells)" if g["weak_power"] else ""))
    print("  d_c: %s" % " ".join("%6.2f" % v for v in g["g3bpp"]["values"]))
    for k, s in g["ladder"].items():
        print("  %-6s mean %6.2f  lower %6.2f  all cells positive %-5s  %s" % (k, s["mean"], s["lower"], s["all_positive"],
                                                                              " ".join("%6.2f" % v for v in s["values"])))
    print("  adopt B2: %s  (B2 - B1 lower bound %.2f)" % (g["adopt_b2"], g["ladder"]["B2-B1"]["lower"]))
    print("  (a) cell x seed units (%d): mean %.2f lower %.2f   (b) by seed: %s   (c) L = B2 in %d of %d pairs" % (
        g["sens_units"]["n"], g["sens_units"]["mean"], g["sens_units"]["lower"], g["sens_by_seed"], g["sens_same_solution"]["pairs"],
        g["sens_same_solution"]["of"]))
    if not g["ok"]:
        print("PROBLEMS (stop S6): %s" % "; ".join(g["problems"]))
    M3.write_new(out, g)
    return 0 if g["ok"] else 1


# --------------------------------------------------------------------------------------------------------------------- the kernel
def verify_sols(cell, pool_f, inst, named):
    """The assignments (name -> solution) through the kernel's AssignCheck; the kernel's verdicts against the sparse surrogate's.
    Equal solutions are sent once."""
    import p1c_prove as base
    import ship_run
    d = os.path.join(ship_run.SHIP, cell)
    g_of_pair = ship_run.pair_groups(cell)
    seen, assigns, kinds = [], [], []
    for nm, sol in named:
        key = sorted(sol)
        if key in seen:
            kinds[seen.index(key)] += "+" + nm
            continue
        seen.append(key)
        order = sorted(sol, key=lambda c: (inst.run_of[c], c))
        assigns.append([{"c": c, "g": g_of_pair.get(inst.run_of[c], "")} for c in order])
        kinds.append(nm)
    tag = "m3b-v%d" % int(time.time())
    af = os.path.join(d, "assigns.%s.json" % tag)
    with open(af, "w", encoding="utf-8") as f:
        json.dump(assigns, f)
    out = os.path.join(d, "assign.%s.jsonl" % tag)
    t0 = time.perf_counter()
    ship_run.kernel("AssignCheck", {"path": ship_run.fwd(os.path.join(d, cell + ".obrussa")), "pool": ship_run.fwd(pool_f),
                                    "out": ship_run.fwd(out), "assigns_file": ship_run.fwd(af)})
    wall = time.perf_counter() - t0
    with open(out, encoding="utf-8") as f:
        real = [json.loads(line) for line in f if line.strip()]
    dis = base.compare(assigns, real, inst.sur)
    kernel_ok = [all(it["ok"] for it in r["items"]) and all(x["ok"] for x in r["recheck"]) for r in real]
    return {"assignments": len(assigns), "kinds": kinds, "items": [len(x) for x in assigns], "disagreements": dis,
            "kernel_clean": kernel_ok, "wall_s": round(wall, 1), "files": [os.path.basename(af), os.path.basename(out)]}


def cmd_verify(a):
    if len(a) < 3:
        sys.exit(__doc__)
    root, cell, name = a[:3]
    rest = list(a[3:])
    seed = opt(rest, "--seed", 1)
    out = opt(rest, "--out", root, str)
    if rest:
        sys.exit(__doc__)
    import ship_run
    if os.path.abspath(ship_run.SHIP) != os.path.abspath(root):
        sys.exit("set SHIP_ROOT=%s (ship_run.SHIP is %s)" % (root, ship_run.SHIP))
    final = os.path.join(out, cell, "m3b.%s.verify.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    with open(os.path.join(out, cell, "m3b.%s.json" % name), encoding="utf-8") as f:
        rd = json.load(f)
    named = []
    for m in ("B2", "L"):
        runs = [r for r in rd["methods"][m] if r["seed"] == seed]
        if len(runs) != 1:
            sys.exit("no %s run of seed %d in the read" % (m, seed))
        named.append((m.lower(), runs[0]["sol"]))
    inst, pool, tab = as1.load_cell(root, cell)
    pool_f = os.path.join(root, cell, "pool.%s.json" % as1.POOL_TAG)
    v = verify_sols(cell, pool_f, inst, named)
    v.update({"cell": cell, "name": name, "seed": seed, "runs": len(inst.runs), "routed": {m.lower(): next(r["routed"] for r in rd["methods"][m] if r["seed"] == seed) for m in ("B2", "L")}})
    M3.write_new(final, v)
    print(json.dumps({k: x for k, x in v.items() if k != "files"}, sort_keys=True))
    return 0


def main():
    a = sys.argv[1:]
    cmds = {"check": M3.cmd_check, "d2": cmd_d2, "logs": cmd_logs, "logs-cell": cmd_logs_cell, "prep": cmd_prep, "tune": cmd_tune, "select": cmd_select, "cvselect": cmd_cvselect,
            "read": cmd_read, "gate": cmd_gate, "verify": cmd_verify}
    if a and a[0] in cmds:
        return cmds[a[0]](a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
