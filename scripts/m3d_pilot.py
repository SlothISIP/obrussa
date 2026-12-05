"""M-3d prototype (docs/orders/m3d-partial-order.md; not an order, no test): does a cheap PARTIAL solve of a neighbourhood's sub-problem tell,
inside ONE state, which of 64 random neighbourhoods will gain, beyond the coverage score?

The sub-problem of (cur, free) is: choose at most one candidate for every run of `free` among the candidates that do not conflict with the fixed
picks (the picks of the runs outside `free`), no two chosen candidates in conflict, plus the C-FILL capacity rows. The exact sub-solve
(rl/assign_lns2.fast_subsolve) spends 92 % of its time building the C-FILL rows. Two cheap partial solves leave the rows out:

  lite   the exact optimum of the conflict-only problem (CP-SAT, no C-FILL rows): an UPPER bound of the exact sub-solve, so `lite - routed_in_F <= 0`
         certifies gain 0 (never a false zero)
  greedy a constructive packing (fewest compatible candidates first): a LOWER bound of the conflict-only problem

The states are the ones of scripts/m3c_groups.py: B2 (coverage, k 90, N 128, no clock) on a spent cell, seeds 21 and 22, the states after the
iterations of rl/ls2_eval.SAMPLE_T, 64 random neighbourhoods per state drawn from the stream random.Random(seed * 7919 + t). The group files of
M-3c hold the exact gains; this replays the trajectory (deterministic without a clock), checks that the redrawn neighbourhoods are the stored
ones (idx) and that the coverage feature equals the stored one, and adds the partial-solve values.

  python scripts/m3d_pilot.py replay OUT.npz ROOT:CELL GROUPS_DIR [--seeds 21,22] [--iters 400] [--only-t 20,60]
  python scripts/m3d_pilot.py analyse OUT.npz [OUT.npz ...]

Nothing here reads a sealed cell (as1.load_cell refuses them)."""
import json
import os
import random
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
import ls2_eval as EV  # noqa: E402
import ls2_model as M2  # noqa: E402

NAMES = ["n_cand", "routed_f", "dead", "lite_ub", "lite_opt", "greedy_lb", "t_lite", "t_greedy", "cf_viol", "t_cf", "t_sub"]


def sub_parts(inst, cur, free):
    pick_run = {c: inst.run_of[c] for c in cur}
    fixed = [c for c in cur if pick_run[c] not in free]
    fset = set(fixed)
    cand = {r: [c for c in inst.by_run[r] if inst.conf[c].isdisjoint(fset)] for r in sorted(free)}
    routed_f = sum(1 for c in cur if pick_run[c] in free)
    return cand, routed_f


def lite(inst, cand, cur, det_limit=1.0):
    """(optimum of the conflict-only problem, status name)."""
    from ortools.sat.python import cp_model
    allc = [c for r in cand for c in cand[r]]
    cs = set(allc)
    m = cp_model.CpModel()
    x = {c: m.NewBoolVar("") for c in allc}
    for r, cl in cand.items():
        if len(cl) > 1:
            m.AddAtMostOne([x[c] for c in cl])
    for a in allc:
        for b in inst.conf[a] & cs:
            if a < b and inst.run_of[a] != inst.run_of[b]:
                m.AddBoolOr([x[a].Not(), x[b].Not()])
    m.Maximize(sum(x.values()))
    hs = set(cur)
    for c in allc:
        m.AddHint(x[c], 1 if c in hs else 0)
    s = cp_model.CpSolver()
    s.parameters.max_deterministic_time = det_limit
    s.parameters.num_workers = 1
    s.parameters.random_seed = 1
    st = s.Solve(m)
    if st == cp_model.OPTIMAL:
        return int(round(s.ObjectiveValue())), "OPTIMAL"
    return int(round(s.BestObjectiveBound())), s.StatusName(st)


def greedy(inst, cand):
    """Constructive packing of the conflict-only problem: the run with the fewest compatible candidates first, its candidate with the fewest
    conflicts with the candidates of the runs not yet decided; returns the number of runs packed."""
    live = {r: list(cl) for r, cl in cand.items() if cl}
    chosen = []
    packed = 0
    while live:
        r = min(live, key=lambda q: (len(live[q]), q))
        cl = live.pop(r)
        rest = set(c for q in live for c in live[q])
        c = min(cl, key=lambda a: (len(inst.conf[a] & rest), a))
        chosen.append(c)
        packed += 1
        dead = inst.conf[c]
        for q in list(live):
            nl = [a for a in live[q] if a not in dead]
            if nl:
                live[q] = nl
            else:
                del live[q]
    return packed, chosen


def cfill_violations(inst, prep, cur, free, chosen):
    """The number of C-FILL rows that the solution `fixed + chosen` violates (the rows of the model of rl/assign_lns2.fast_subsolve: those of the
    chosen candidates and the rows of fixed picks that a chosen candidate appears in); 0 means the packing is a feasible solution of the full
    sub-problem."""
    rows, rev = prep
    fixed = [c for c in cur if inst.run_of[c] not in free]
    fset = set(fixed)
    ch = set(chosen)
    viol = 0
    for j in chosen:
        for own, terms, cap, closed in rows.get(j, ()):
            if closed:
                viol += 1
                continue
            fl = sum([terms[i] for i in terms.keys() & fset])
            if own + fl > cap:
                viol += 1
                continue
            if L._units(own + fl) + sum([L._units(terms[i]) for i in terms.keys() & ch]) > int(cap * 1000 + 1e-6):
                viol += 1
    touched = set()
    for i in chosen:
        for (j, ri) in rev.get(i, ()):
            if j in fset:
                touched.add((j, ri))
    for (j, ri) in sorted(touched):
        own, terms, cap, closed = rows[j][ri]
        if closed:
            continue
        fl = sum([terms[i] for i in terms.keys() & fset])
        if L._units(own + fl) + sum([L._units(terms[i]) for i in terms.keys() & ch]) > int(cap * 1000 + 1e-6):
            viol += 1
    return viol


def features(inst, prep, cur, free, det_limit=1.0, time_sub=False, seed=0):
    cand, routed_f = sub_parts(inst, cur, free)
    n_cand = sum(len(v) for v in cand.values())
    dead = sum(1 for v in cand.values() if not v)
    t0 = time.process_time()
    ub, st = lite(inst, cand, cur, det_limit)
    t1 = time.process_time()
    g, chosen = greedy(inst, cand)
    t2 = time.process_time()
    viol = cfill_violations(inst, prep, cur, free, chosen)
    t3 = time.process_time()
    ts = 0.0
    if time_sub:
        ts = time.process_time()
        L2.fast_subsolve(inst, prep, cur, free, 2.0, 20.0, seed)
        ts = time.process_time() - ts
    return [n_cand, routed_f, dead, ub, 1 if st == "OPTIMAL" else 0, g, t1 - t0, t2 - t1, viol, t3 - t2, ts]


def cmd_replay(a):
    rest = list(a)
    seeds, iters, only = [21, 22], 400, None
    for name in ("--seeds", "--iters", "--only-t"):
        if name in rest:
            i = rest.index(name)
            v = rest[i + 1]
            del rest[i:i + 2]
            if name == "--seeds":
                seeds = [int(x) for x in v.split(",")]
            elif name == "--iters":
                iters = int(v)
            else:
                only = set(int(x) for x in v.split(","))
    out, spec, gdir = rest
    root, cell = spec.rsplit(":", 1)
    ref, meta = EV.load(os.path.join(gdir, "%s.%s.npz" % (os.path.basename(os.path.normpath(root)), cell)))
    inst = as1.load_cell(root, cell)[0]
    prep = L.prepare(inst)
    sc = M2.Ls2Scorer(inst)
    k, group, n_draw = meta["k"], meta["group"], meta["n_draw"]
    sample = EV.WEIGHT
    rows = {"state": [], "feat": [], "cover": []}
    bad = [0, 0]
    for seed in seeds:
        t00 = time.perf_counter()

        def cb(d, seed=seed):
            t = d["it"] + 1
            if t not in sample or (only is not None and t not in only):
                return
            cur = list(d["cur"])
            rng = random.Random(seed * 7919 + t)
            frees = [L.neighbourhood(inst, cur, "rand", k, rng, t) for _ in range(group)]
            sc.rebuild(cur)
            idx, hand = sc.group_features(frees)
            s = int(np.nonzero((ref["seed"] == seed) & (ref["t"] == t))[0][0])
            bad[0] += int(not np.array_equal(ref["idx"][s], idx.astype(np.int16)))
            bad[1] += int(not np.array_equal(ref["hand"][s], hand.astype(np.float32)))
            rows["state"].append(s)
            rows["feat"].append(np.array([features(inst, prep, cur, f, time_sub=(j < 4), seed=seed * 1000003 + t * 64 + j)
                                          for j, f in enumerate(frees)], dtype=np.float64))
            rows["cover"].append(hand[:, 0].astype(np.float64))

        L2.lns2(inst, float("inf"), k, n_draw, L2.Cover(inst), seed, sub_det=2.0, sub_wall=20.0, max_iters=iters, prep=prep, on_iter=cb)
        print("  seed %d: %d states so far, replay mismatches idx %d hand %d, %.0f s" % (seed, len(rows["state"]), bad[0], bad[1],
                                                                                        time.perf_counter() - t00), flush=True)
    st = np.array(rows["state"], dtype=np.int64)
    arrays = {"state": st, "feat": np.stack(rows["feat"]), "cover": np.stack(rows["cover"]), "gain": ref["gain"][st],
              "w": ref["w"][st], "t": ref["t"][st], "seed": ref["seed"][st], "routed": ref["routed"][st]}
    EV.save(out, arrays, {"root": root, "cell": cell, "names": NAMES, "mismatch_idx": bad[0], "mismatch_hand": bad[1]})
    return 0 if bad == [0, 0] else 1


def auc(score, gain):
    pos, neg = score[gain > 0], score[gain == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(sum((neg < p).sum() + 0.5 * (neg == p).sum() for p in pos) / (len(pos) * len(neg)))


def cmd_analyse(a):
    tot = {}
    for p in a:
        d, meta = EV.load(p)
        F, g = d["feat"], d["gain"]
        n_cand, routed_f, dead, ub, opt, gr, tl, tg, cfv, tcf, tsub = [F[:, :, i] for i in range(11)]
        lite_gain = ub - routed_f
        greedy_gain = gr - routed_f
        cov = d["cover"]
        ok = g >= 0
        print("== %s:%s  states %d  mismatches idx %d hand %d" % (meta["root"], meta["cell"], len(g), meta["mismatch_idx"], meta["mismatch_hand"]))
        print("   lite optimal on %.1f %% of draws; t_lite mean %.1f ms, t_greedy mean %.2f ms" % (100 * opt.mean(), 1e3 * tl.mean(), 1e3 * tg.mean()))
        pos = (g > 0)
        print("   draws %d positives %d | lite_gain>0 on %d draws (%.1f %%), positives with lite_gain>0 %d (must be all), positives with greedy_gain>0 %d" % (
            ok.sum(), pos.sum(), (lite_gain > 0)[ok].sum(), 100 * (lite_gain > 0)[ok].mean(), (pos & (lite_gain > 0)).sum(), (pos & (greedy_gain > 0)).sum()))
        sel = ok & (lite_gain > 0)
        print("   gain<lite_gain (C-FILL or the cut) on %d of the %d draws with lite_gain>0; mean exact gain %.3f, mean lite_gain %.3f there" % (
            (sel & (g < lite_gain)).sum(), sel.sum(), g[sel].mean() if sel.any() else 0, lite_gain[sel].mean() if sel.any() else 0))
        scores = {"random": None, "cover": cov, "lite_gain": lite_gain + 0.0, "lite+cover": lite_gain * 1000 + cov, "greedy_gain": greedy_gain + 0.0,
                  "greedy+cover": greedy_gain * 1000 + cov, "lite_gain_then_greedy": lite_gain * 1000 + greedy_gain}
        res = {}
        for name, sc in scores.items():
            if sc is None:
                v = EV.cell_pg_random(d)
            else:
                v = EV.cell_pg(d, sc)
            res[name] = v
            tot.setdefault(name, []).append(v)
        res["oracle"] = EV.cell_pg_oracle(d)
        tot.setdefault("oracle", []).append(res["oracle"])
        print("   PG  " + "  ".join("%s %.4f" % (k, v) for k, v in res.items()))
        ms = [1, 2, 4, 8, 16, 32, 64]
        cl = cascade(d, ms)
        cg = cascade(d, ms, stage2="greedy")
        for m in ms:
            tot.setdefault("casc_lite_%d" % m, []).append(cl[m])
            tot.setdefault("casc_greedy_%d" % m, []).append(cg[m])
        tot.setdefault("t_lite", []).append(float(tl.mean()))
        tot.setdefault("t_greedy", []).append(float(tg.mean()))
        print("   cascade (top-M by cover, then best lite):   " + "  ".join("M%d %.4f" % (m, cl[m]) for m in ms))
        print("   cascade (top-M by cover, then best greedy): " + "  ".join("M%d %.4f" % (m, cg[m]) for m in ms))
        cert = ((greedy_gain > 0) & (cfv == 0)).astype(np.float64)
        sel = ok & (cert > 0)
        print("   certified draws (greedy_gain>0 and C-FILL-feasible): %d, exact gain >= greedy_gain on %d (must be all); positives certified %d of %d; "
              "t_greedy %.2f ms, t_cf %.2f ms, t_sub (full sub-solve) %.0f ms" % (sel.sum(), (sel & (g >= greedy_gain)).sum(), (pos & (cert > 0)).sum(),
                                                                              pos.sum(), 1e3 * tg.mean(), 1e3 * tcf.mean(), 1e3 * tsub[:, :4].mean()))
        s_cert = cert * 1000 + greedy_gain * 10 + cov / 100.0
        cc = cascade_score(d, ms, s_cert)
        for m in ms:
            tot.setdefault("casc_cert_%d" % m, []).append(cc[m])
        print("   cascade (top-M by cover, then certified/greedy): " + "  ".join("M%d %.4f" % (m, cc[m]) for m in ms))
        tot.setdefault("t_cf", []).append(float(tcf.mean()))
        tot.setdefault("t_sub", []).append(float(tsub[:, :4].mean()))
        for name in ("cover", "lite_gain", "greedy_gain"):
            aucs = [auc(scores[name][s], g[s]) for s in range(len(g))]
            aucs = [x for x in aucs if x is not None]
            print("   within-state AUC %-12s %.3f over %d states" % (name, np.mean(aucs), len(aucs)))
    print("== mean over %d cells:" % len(a))
    print("   PG  " + "  ".join("%s %.4f" % (k, float(np.mean(v))) for k, v in tot.items()))
    return 0


def cascade_score(d, ms, s2, rng_seed=7, reps=20):
    """The cascade of `cascade` with an arbitrary stage-2 score s2 (S, G)."""
    g, cov, w = d["gain"], d["cover"], d["w"]
    rng = np.random.RandomState(rng_seed)
    out = {}
    for m in ms:
        vals = []
        for s in range(len(g)):
            ok = np.nonzero(g[s] >= 0)[0]
            if len(ok) == 0:
                vals.append(None)
                continue
            acc = 0.0
            for _ in range(reps):
                o = ok[np.lexsort((rng.rand(len(ok)), -cov[s][ok]))][:m]
                best = o[np.lexsort((rng.rand(len(o)), -s2[s][o]))[0]]
                acc += g[s][best]
            vals.append(acc / reps)
        out[m] = EV.weighted(vals, w)
    return out


def cascade(d, ms, rng_seed=7, reps=20, stage2="lite"):
    """PG of the cascade: the top-M of the 64 draws by the coverage score (ties broken at random), then the best `stage2` value among them
    (ties at random), expectation over the tie breaks (reps draws) and the weighted mean over the states. Returns {M: PG}."""
    F, g, cov, w = d["feat"], d["gain"], d["cover"], d["w"]
    rng = np.random.RandomState(rng_seed)
    out = {}
    s2 = (F[:, :, 3] - F[:, :, 1]) if stage2 == "lite" else (F[:, :, 5] - F[:, :, 1])
    for m in ms:
        vals = []
        for s in range(len(g)):
            ok = np.nonzero(g[s] >= 0)[0]
            if len(ok) == 0:
                vals.append(None)
                continue
            acc = 0.0
            for _ in range(reps):
                o = ok[np.lexsort((rng.rand(len(ok)), -cov[s][ok]))][:m]
                best = o[np.lexsort((rng.rand(len(o)), -s2[s][o]))[0]]
                acc += g[s][best]
            vals.append(acc / reps)
        out[m] = EV.weighted(vals, w)
    return out


def cmd_cost(a):
    spec = a[0]
    iters = int(a[1]) if len(a) > 1 else 120
    root, cell = spec.rsplit(":", 1)
    inst = as1.load_cell(root, cell)[0]
    prep = L.prepare(inst)
    t0 = time.process_time()
    sol, info = L2.lns2(inst, float("inf"), 90, 128, L2.Cover(inst), 21, sub_det=2.0, sub_wall=20.0, max_iters=iters, prep=prep)
    cpu = time.process_time() - t0
    n = info["iters"]
    print("%s: %d iterations, wall %.1f s (%.1f ms/it), cpu %.1f s; scoring %.1f ms/it, rebuild %.1f ms/it, sub-solve and rest %.1f ms/it; gain %d" % (
        cell, n, info["wall"], 1e3 * info["wall"] / n, cpu, 1e3 * info["score_s"] / n, 1e3 * info["rebuild_s"] / n,
        1e3 * (info["wall"] - info["score_s"] - info["rebuild_s"]) / n, info["gain"]))
    return 0


def main():
    a = sys.argv[1:]
    if a[:1] == ["cost"]:
        return cmd_cost(a[1:])
    if a[:1] == ["replay"]:
        return cmd_replay(a[1:])
    if a[:1] == ["analyse"]:
        return cmd_analyse(a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
