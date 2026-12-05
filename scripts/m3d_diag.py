"""M-3d post-hoc diagnostic (docs/orders/m3d-screen-order.md section 10.9). Not pre-registered: it makes no gate and no claim, it only looks
at why the offline proxy gain of B3 (+53 % over B2) became a clock result of -0.36 runs.
  python scripts/m3d_diag.py run <root> <cell> --out <dir> [--iters 500] [--seeds 1 2 3]
        B2 and B3 (the frozen configuration of rl/data/m3d) on one SPENT cell, no clock: each run stops after --iters iterations, and every
        iteration is recorded as [seconds since the loop began, routed, gain, changed]. -> <dir>/<cell>.json (refuses an existing file).
        Judging cells are refused: they were read once, as registered.
  python scripts/m3d_diag.py table --out <dir>
        the iteration-indexed comparison of the runs of <dir>: routed at checkpoints, gain per iteration in windows, the share of improving and
        of plateau iterations, seconds per iteration
  python scripts/m3d_diag.py offline --groups <replay dir> --manifest <replay manifest.json>
        the offline proxy gain of B2 and B3 per window of the iteration index of the replay states, the same windows as `table`
  python scripts/m3d_diag.py hits --groups <replay dir> --manifest <replay manifest.json>
        per window of the replay states: how many have a neighbourhood that gains (a hit), the chance that the B2 and the B3 pick is a hit, and how
        much of the offline B3 - B2 sum (weights included) each window and, in the late windows, the few states that carry it
  python scripts/m3d_diag.py project --out <dir> [--iters 393 322]
        what the clock-free runs of <dir> predict for a clock read: B3 after the iterations it gets in the budget against B2 after its own (the
        default counts are those of the M-3d judging reads), B3 as if it cost nothing, and the two arms at the same count
One thread per run. Nothing here draws a path or makes a coordinate."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rl"))

WINDOWS = ((0, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 500))
CHECKPOINTS = (1, 2, 4, 8, 16, 50, 100, 200, 300, 400, 500)
BOOT_DRAWS = 10000
BOOT_SEED = 20261026
ARMS = ("B2", "B3")


def family(cell):
    return cell.split("-", 1)[0]


# ------------------------------------------------------------------------------------------------------------------------------- statistics
def routed_at(curve, start, n):
    """The routed count after n iterations of a run (the start count for n = 0, the last one when the run is shorter)."""
    if n <= 0:
        return start
    return curve[min(n, len(curve)) - 1][1]


def window_stats(curve, start, lo, hi):
    """Over the iterations lo .. hi - 1 of a run (curve[i] = [t, routed, gain, changed] after iteration i): the routed gained, the iterations
    done, the iterations that gained, the iterations that changed the picks without a gain (plateau) and the seconds. None when the run does
    not reach lo."""
    if len(curve) <= lo:
        return None
    part = curve[lo:min(hi, len(curve))]
    before = routed_at(curve, start, lo)
    t0 = curve[lo - 1][0] if lo > 0 else 0.0
    return {"gain": part[-1][1] - before, "iters": len(part), "gains": sum(1 for p in part if p[2] > 0),
            "plateau": sum(1 for p in part if p[2] == 0 and p[3]), "seconds": part[-1][0] - t0}


def pooled(runs, lo, hi):
    """The sums of window_stats over the runs that reach the window, and how many did."""
    acc = {"gain": 0, "iters": 0, "gains": 0, "plateau": 0, "seconds": 0.0}
    n = 0
    for r in runs:
        w = window_stats(r["curve"], r["start"], lo, hi)
        if w is None:
            continue
        n += 1
        for k in acc:
            acc[k] += w[k]
    return acc, n


def bootstrap_interval(values, draws=BOOT_DRAWS, seed=BOOT_SEED):
    """(5 %, 95 %) elements of the sorted bootstrap means of `values` (cells as units); descriptive, no gate reads it."""
    import random
    rnd = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rnd.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return means[int(0.05 * draws)], means[int(0.95 * draws)]


def cell_means(runs_by_cell, arm, f):
    """{cell: the mean over the seeds of f(run)} for one arm."""
    return {c: sum(f(r) for r in rs[arm]) / len(rs[arm]) for c, rs in runs_by_cell.items()}


# --------------------------------------------------------------------------------------------------------------------------------- run
def opt(rest, name, default, cast=int):
    if name in rest:
        i = rest.index(name)
        v = cast(rest[i + 1])
        del rest[i:i + 2]
        return v
    return default


def cmd_run(a):
    import as1
    import assign_lns2 as L2
    import ls3_model as LS3
    import m3b_run as B
    import m3d_run as R
    if len(a) < 2:
        sys.exit(__doc__)
    root, cell = a[:2]
    rest = list(a[2:])
    out = opt(rest, "--out", None, str)
    iters = opt(rest, "--iters", 500)
    seeds = [1, 2, 3]
    if "--seeds" in rest:
        i = rest.index("--seeds")
        seeds = [int(x) for x in rest[i + 1:]]
        del rest[i:]
    if rest or out is None:
        sys.exit(__doc__)
    if cell in R.JUDGING:
        sys.exit("%s is a judging cell: read once, as registered" % cell)
    if (root, cell) not in R.SPENT:
        sys.exit("%s:%s is not a spent cell" % (root, cell))
    final = os.path.join(out, cell + ".json")
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    cfg, _ = R.load_frozen()
    inst, pool, tab = as1.load_cell(root, cell)
    runs = []
    for seed in seeds:
        for arm in ARMS:
            t0 = time.perf_counter()
            scorer = L2.Cover(inst) if arm == "B2" else LS3.CascadeScorer(inst, None, cfg["M"])
            build = time.perf_counter() - t0
            curve = []

            def on_iter(d):
                curve.append([round(d["t"], 4), len(d["cur"]), int(d["gain"]), bool(d["changed"])])
            sol, info = L2.lns2(inst, float("inf"), cfg["k"], cfg["n_draw"], scorer, seed, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL,
                                max_iters=iters, on_iter=on_iter)
            runs.append({"arm": arm, "seed": seed, "build_s": round(build, 4), "start": info["start"], "curve": curve,
                         "info": {k: info[k] for k in ("iters", "gain", "plateau", "neg", "time_cut", "raw", "score_s", "rebuild_s")}})
            print("%s seed %d %s: start %d -> %d after %d iterations, %.1f s (build %.2f s)" % (
                cell, seed, arm, info["start"], curve[-1][1], len(curve), time.perf_counter() - t0, build), flush=True)
    os.makedirs(out, exist_ok=True)
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cell": cell, "root": root, "iters": iters, "seeds": seeds, "k": cfg["k"], "n_draw": cfg["n_draw"], "M": cfg["M"],
                   "runs": runs}, f, sort_keys=True)
        f.write("\n")
    return 0


# ------------------------------------------------------------------------------------------------------------------------------- table
def load_out(out):
    """{cell: {arm: [run]}}, every cell file of <out>."""
    res = {}
    for name in sorted(os.listdir(out)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(out, name), encoding="utf-8") as f:
            d = json.load(f)
        by = {a: [] for a in ARMS}
        for r in d["runs"]:
            by[r["arm"]].append(r)
        res[d["cell"]] = by
    return res


def cmd_table(a):
    rest = list(a)
    out = opt(rest, "--out", None, str)
    if rest or out is None:
        sys.exit(__doc__)
    runs = load_out(out)
    cells = sorted(runs)
    print("%d cells: %s" % (len(cells), " ".join(cells)))
    print("\nrouted after n iterations, mean over the cells (each the mean of its seeds); B3 - B2 with the cells above / equal / below")
    print("  n     B2       B3     B3-B2  [5 %, 95 %]        up eq dn   f1      f3      f5")
    for n in CHECKPOINTS:
        v = {arm: cell_means(runs, arm, lambda r, n=n: routed_at(r["curve"], r["start"], n)) for arm in ARMS}
        d = {c: v["B3"][c] - v["B2"][c] for c in cells}
        fam = {f: [d[c] for c in cells if family(c) == f] for f in ("f1", "f3", "f5")}
        lo, hi = bootstrap_interval([d[c] for c in cells])
        print("%4d %8.2f %8.2f %+7.2f  [%+6.2f, %+6.2f]   %2d %2d %2d  %s" % (
            n, sum(v["B2"].values()) / len(cells), sum(v["B3"].values()) / len(cells), sum(d.values()) / len(cells), lo, hi,
            sum(1 for x in d.values() if x > 0), sum(1 for x in d.values() if x == 0), sum(1 for x in d.values() if x < 0),
            "  ".join(("%+6.2f" % (sum(xs) / len(xs))) if xs else "   n/a" for xs in fam.values())))
    print("\nper window of the iteration index, pooled over cells and seeds: gain per iteration, share of iterations that gained / plateau, seconds per iteration")
    print("  window       B2 gain/it  B3 gain/it  ratio  |  gains % B2  B3   |  plateau % B2  B3  |  s/it B2   B3")
    for lo, hi in WINDOWS:
        p = {arm: pooled([r for c in cells for r in runs[c][arm]], lo, hi) for arm in ARMS}
        if p["B2"][1] == 0 or p["B3"][1] == 0:
            continue
        g2, g3 = p["B2"][0], p["B3"][0]
        print("  %3d-%3d   %10.4f  %10.4f  %5.2f  |  %9.2f %5.2f   |  %10.2f %5.2f |  %6.3f %6.3f" % (
            lo, hi, g2["gain"] / g2["iters"], g3["gain"] / g3["iters"], (g3["gain"] / g3["iters"]) / (g2["gain"] / g2["iters"]),
            100 * g2["gains"] / g2["iters"], 100 * g3["gains"] / g3["iters"], 100 * g2["plateau"] / g2["iters"], 100 * g3["plateau"] / g3["iters"],
            g2["seconds"] / g2["iters"], g3["seconds"] / g3["iters"]))
    print("\nthe whole run:")
    for arm in ARMS:
        allr = [r for c in cells for r in runs[c][arm]]
        print("  %s: build %.2f s  iterations %.1f  start %.1f  final %.1f  seconds/iteration %.3f  score share %.3f" % (
            arm, sum(r["build_s"] for r in allr) / len(allr), sum(len(r["curve"]) for r in allr) / len(allr),
            sum(r["start"] for r in allr) / len(allr), sum(r["curve"][-1][1] for r in allr) / len(allr),
            sum(r["curve"][-1][0] for r in allr) / sum(len(r["curve"]) for r in allr),
            sum(r["info"]["score_s"] for r in allr) / sum(r["curve"][-1][0] for r in allr)))
    return 0


# --------------------------------------------------------------------------------------------------------------------------------- offline
def offline_windows(d, perms_c, m, windows=WINDOWS, n_draws=None):
    """Per window of the iteration index t of the replay states: the weighted proxy gain of B2 (coverage pick) and of B3 (cascade with the hand
    rule), per iteration. Returns [(lo, hi, pg_b2, pg_b3)]; a window with no state is left out. n_draws: use only the first n of the 64 draws."""
    import numpy as np
    import ls2_eval as EV
    import ls3_eval as E3
    g = len(d["gain"][0]) if n_draws is None else n_draws
    cover = {}
    for name, score, mm in (("b2", np.zeros(d["gain"].shape), 1), ("b3", E3.scores_hand_rule(d), m)):
        vals = []
        for s in range(len(d["gain"])):
            gain_s, cov = d["gain"][s], d["hand"][s][:, 0].astype(np.float64)
            picks = [E3.pick(p[p < g], gain_s, cov, score[s], mm) for p in perms_c[s]]
            vals.append(None if picks[0] is None else float(np.mean([gain_s[b] for b in picks])))
        cover[name] = vals
    out = []
    t = np.asarray(d["t"])
    for lo, hi in windows:
        idx = [i for i in range(len(t)) if lo < t[i] <= hi]
        if not idx:
            continue
        w = [d["w"][i] for i in idx]
        out.append((lo, hi, EV.weighted([cover["b2"][i] for i in idx], w), EV.weighted([cover["b3"][i] for i in idx], w)))
    return out


def state_rows(d, perms_c, m):
    """One tuple per replay state that has an eligible neighbourhood: (t, weight, hits in the state, chance that the B2 pick is a hit, the same for
    B3, proxy gain of B2, proxy gain of B3); the chances and the gains are averages over the draw orders."""
    import numpy as np
    import ls3_eval as E3
    sc3 = E3.scores_hand_rule(d)
    rows = []
    for s in range(len(d["gain"])):
        g, cov = d["gain"][s], d["hand"][s][:, 0].astype(np.float64)
        p2 = [E3.pick(p, g, cov, np.zeros(len(g)), 1) for p in perms_c[s]]
        if p2[0] is None:
            continue
        p3 = [E3.pick(p, g, cov, sc3[s], m) for p in perms_c[s]]
        rows.append((int(d["t"][s]), float(d["w"][s]), int((g > 0).sum()), float(np.mean([g[b] > 0 for b in p2])),
                     float(np.mean([g[b] > 0 for b in p3])), float(np.mean([g[b] for b in p2])), float(np.mean([g[b] for b in p3]))))
    return rows


HIT_WINDOWS = ((0, 50), (50, 100), (100, 200), (200, 400))


def hit_summary(rows, windows=HIT_WINDOWS):
    """Per window of t: the states, the states with a hit, the mean hits per state, the weighted chance that the B2 and the B3 pick is a hit, the
    weighted proxy gain of both, and the sum of weight * (B3 - B2) over the window. rows: state_rows of all cells."""
    out = []
    for lo, hi in windows:
        r = [x for x in rows if lo < x[0] <= hi]
        if not r:
            continue
        w = sum(x[1] for x in r)
        out.append({"lo": lo, "hi": hi, "states": len(r), "with_hit": sum(1 for x in r if x[2] > 0), "hits_per_state": sum(x[2] for x in r) / len(r),
                    "p_b2": sum(x[1] * x[3] for x in r) / w, "p_b3": sum(x[1] * x[4] for x in r) / w, "gain_b2": sum(x[1] * x[5] for x in r) / w,
                    "gain_b3": sum(x[1] * x[6] for x in r) / w, "wdiff": sum(x[1] * (x[6] - x[5]) for x in r)})
    return out


def late_concentration(rows, after=100, top=10):
    """The states after t = `after`: their number, the sum of weight * (B3 - B2), the share of it in the `top` largest terms, and the numbers of
    states where B3 is above, below and equal to B2."""
    d = sorted((x[1] * (x[6] - x[5]) for x in rows if x[0] > after), key=abs, reverse=True)
    return {"states": len(d), "sum": sum(d), "top_sum": sum(d[:top]), "above": sum(1 for x in d if x > 1e-9),
            "below": sum(1 for x in d if x < -1e-9), "equal": sum(1 for x in d if abs(x) <= 1e-9)}


def cmd_hits(a):
    import json as _json
    import ls3_eval as E3
    import m3d_run as R
    rest = list(a)
    groups = opt(rest, "--groups", None, str)
    manifest = opt(rest, "--manifest", None, str)
    if rest or groups is None or manifest is None:
        sys.exit(__doc__)
    with open(manifest, encoding="utf-8") as f:
        man = _json.load(f)
    names, data = R.load_replays(groups, man)
    rows, trajectories = [], 0
    for i, d in enumerate(data):
        rows += state_rows(d, E3.perms(i, *d["gain"].shape), R.M_CASCADE)
        trajectories += len(set(d["seed"].tolist()))
    print("replay states of %d cells, %d trajectories; neighbourhoods with gain < 0: %d" % (
        len(names), trajectories, sum(int((d["gain"] < 0).sum()) for d in data)))
    print("  window        states with hit  hits/state | P(pick is a hit) B2    B3 | proxy gain B2      B3 | sum w*(B3-B2)  per trajectory")
    for h in hit_summary(rows):
        print("  (%3d,%3d]   %6d %9d  %9.2f | %16.3f %5.3f | %15.4f %7.4f | %+13.1f  %+9.2f" % (
            h["lo"], h["hi"], h["states"], h["with_hit"], h["hits_per_state"], h["p_b2"], h["p_b3"], h["gain_b2"], h["gain_b3"], h["wdiff"],
            h["wdiff"] / trajectories))
    c = late_concentration(rows)
    print("states after t = 100: %d, sum of w*(B3-B2) %+.1f (%+.2f per trajectory); the 10 largest terms carry %+.1f; B3 above B2 in %d, below in %d, equal in %d" % (
        c["states"], c["sum"], c["sum"] / trajectories, c["top_sum"], c["above"], c["below"], c["equal"]))
    return 0


def project(runs, n_b2, n_b3):
    """{label: (mean, 5 %, 95 %, cells up, equal, down)} of B3 after a count of iterations against B2 after another, over the cells of `runs` (each the
    mean of its seeds): the clock-equivalent counts, B3 for free (both at n_b2) and both at n_b3."""
    import numpy as np
    out = {}
    for label, a, b in (("clock-equivalent (B3 at %d, B2 at %d)" % (n_b3, n_b2), n_b3, n_b2), ("B3 free (both at %d)" % n_b2, n_b2, n_b2),
                        ("same count (both at %d)" % n_b3, n_b3, n_b3)):
        d = [float(np.mean([routed_at(r["curve"], r["start"], a) for r in runs[c]["B3"]])) -
             float(np.mean([routed_at(r["curve"], r["start"], b) for r in runs[c]["B2"]])) for c in sorted(runs)]
        lo, hi = bootstrap_interval(d)
        out[label] = (sum(d) / len(d), lo, hi, sum(1 for x in d if x > 0), sum(1 for x in d if x == 0), sum(1 for x in d if x < 0))
    return out


def cmd_project(a):
    rest = list(a)
    out = opt(rest, "--out", None, str)
    counts = (393, 322)
    if "--iters" in rest:
        i = rest.index("--iters")
        counts = (int(rest[i + 1]), int(rest[i + 2]))
        del rest[i:i + 3]
    if rest or out is None:
        sys.exit(__doc__)
    runs = load_out(out)
    print("%d cells; B3 - B2 in routed runs, mean [5 %%, 95 %%], cells up / equal / down" % len(runs))
    for label, (m, lo, hi, u, e, dn) in project(runs, *counts).items():
        print("  %-48s %+6.2f [%+6.2f, %+6.2f]   %d %d %d" % (label, m, lo, hi, u, e, dn))
    return 0


def cmd_offline(a):
    import numpy as np
    import json as _json
    import ls3_eval as E3
    import m3d_run as R
    rest = list(a)
    groups = opt(rest, "--groups", None, str)
    manifest = opt(rest, "--manifest", None, str)
    if rest or groups is None or manifest is None:
        sys.exit(__doc__)
    with open(manifest, encoding="utf-8") as f:
        man = _json.load(f)
    names, data = R.load_replays(groups, man)
    perms = [E3.perms(i, *data[i]["gain"].shape) for i in range(len(names))]
    rows = [offline_windows(data[i], perms[i], R.M_CASCADE) for i in range(len(names))]
    print("offline proxy gain per iteration by window of t (replay states), mean over the %d cells" % len(names))
    print("  window     B2        B3      ratio")
    for k, (lo, hi) in enumerate(WINDOWS):
        cols = [r[k] for r in rows if k < len(r) and r[k][0] == lo]
        if not cols:
            continue
        b2 = float(np.mean([c[2] for c in cols]))
        b3 = float(np.mean([c[3] for c in cols]))
        print("  %3d-%3d  %.5f  %.5f  %5.2f" % (lo, hi, b2, b3, b3 / b2 if b2 else float("nan")))
    return 0


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd, a = sys.argv[1], sys.argv[2:]
    fn = {"run": cmd_run, "table": cmd_table, "offline": cmd_offline, "hits": cmd_hits, "project": cmd_project}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    return fn(a)


if __name__ == "__main__":
    sys.exit(main())
