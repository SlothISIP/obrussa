"""RZ: the planning noise floor at 500 runs (docs/orders/rz-noise500-order.md).

RY's one ES generation over a price on X100 (rl/gen_pprice.py) found F300 spreads of 3.9-4.7 runs per cell between its
16 samples, cell orders that did not agree and a held-out pick equal to X100. This driver measures, on the same three
open 500-run cells (RV500) and with nothing learned, how far the F300 count moves when nothing that a planner computes
changes, only the arbitrary choices of its CP-SAT solves (rl/gen_pnoise.py):
  M     X100 with the master's seeds 2-9 and X30E with seeds 2-5 on the three cells, and both at seed 1 on GUARD_CELL
        (the guard rows). A task plans in RV's environment (rl_scale500.env_of) on RV's L table (sha256-checked),
        finishes the end state with the environment's finish (det 3, the row's own) and with F300 at finish seed 1
        (gen_pnoise.finish with env.final_det 300: one CP-SAT worker, the state's solution as hint; RW's finish).
  F     RV's 21 end states (the six L arms and OC on each cell) replayed from their attempts (gen_oracle.follow), the
        environment's finish (RV's solution again) and F300 at finish seeds 2 and 3.
  gate  S, the sd of X100's three-cell F300 sum over its nine plan seeds (the root of the sum of the cells' sample
        variances), and K* = max(1, ceil(2 (Z_ONE S / theta)^2)), the plans per cell each side of a gate at theta needs
        (rows single / mean / cells); Rr_mu, the oracle's room over the best of the six arms per cell read by means
        (rows room-holds / room-thin); the readings.
Seed 1 of a plan and of a finish is RV's and RW's; the guard rows reproduce both on GUARD_CELL. Guards on each row as it
ends: legal, in budget, no repeat, RV's start, a capped plan within the budget left, a second stage keeps the runs, the
cost is the calls', F3 is the row's own finish (an F row's: RV's solution from RW's replay), every finish legal and at
least the state. Nothing learns and nothing reads the u1 truth.
"""
import argparse
from collections import Counter
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]

import numpy as np

import rl_finish500 as F
import gen_pnoise as Z
import gen_pprice as Y

S = F.S
E, O, R, RS, T, U, V = S.E, S.O, S.R, S.RS, S.T, S.U, S.V

RV_OUT = F.RV_OUT
RV_FILES = F.RV_FILES + tuple(f"q/{c}.npz" for c in S.RV500)
RW_OUT = ROOT / "build/rw-finish500"
RW_FILES = ("finish.json", "gate.json", "run.json", "inputs.json")
RX_OUT = ROOT / "build/rx-info500"
RY_OUT = ROOT / "build/ry-policy500"
RY_FILES = ("rows.json", "es.json", "gate.json", "run.json", "inputs.json")
RT_OUT = U.RT_OUT                                              # RT's L tables of RU's 250-run cells (the smoke)
RV500 = S.RV500
CELLS = ("f3-n500-s9", "f5-n500-s9", "f1-n500-s9")             # RV's longest X100 and X30E tasks first
assert sorted(CELLS) == sorted(RV500)
GUARD_CELL = "f1-n500-s9"                                      # the cell whose seed-1 rows are re-run
HEAVY_CELL, MAX_HEAVY = "f5-n500-s9", 2                        # its plans peak at 12-19 GB: two in flight at most
PLANNER = {"L/X100": "X100", "L/X30E": "X30E"}                 # the arms whose plan noise RZ measures
NOISE = tuple(PLANNER)
assert tuple(PLANNER.values()) == Z.ARMS
SEEDS = {"L/X100": tuple(range(1, 10)), "L/X30E": tuple(range(1, 6))}   # the master's seeds; 1 is RV's
FINISH_SEEDS = (1, 2, 3)                                       # the finish's seeds; 1 is RW's
L_ARMS = S.ARMS                                                # RV's six arms
ROWS = F.ROWS                                                  # RV's six arms and OC (RW's 21 rows)
BASE_DET, PRIMARY = F.BASE_DET, F.PRIMARY                      # 3 (the row's own finish), 300 (the decision's)
ARM_WORKERS = 4
LIMIT_S = 26 * 3600                                            # S3: twice the upper estimate (13 h)
TH = S.TH
Z_ONE = 1.645                                                  # the one-sided 95 % normal quantile
K_MAX = 5                                                      # past it an RY-sized generation (15.15 h x K) outlasts a
                                                               # build of three new 500-run cells (RV's 85.25 h)
FOUND = S.FOUND
STATUSES = F.STATUSES
PRESERVE = F.PRESERVE + (RW_OUT, RX_OUT, RY_OUT)
ENVS = {"rv": S.env_of, "ru": RS.env_of}                       # RV's 500-run cells; RU's 250-run cells (the smoke)
Q_DIRS = {"rv": RV_OUT, "ru": RT_OUT}
KS_CELLS = (3, 6, 9, 12)                                       # the cell counts of the K* reading


def read(path):
    return RS.read(path)


def rel(p):
    return S.rel(p)


def pin_paths():
    files = (S.pin_paths() + [RV_OUT / n for n in RV_FILES] + [RW_OUT / n for n in RW_FILES]
             + [RY_OUT / n for n in RY_FILES])
    files += [ROOT / "scripts/rl_finish500.py", ROOT / "scripts/rl_policy500.py", ROOT / "scripts/rl_noise500.py",
              ROOT / "rl/gen_pnoise.py", ROOT / "rl/gen_pprice.py"]
    return list(dict.fromkeys(files))


def pins():
    return {rel(p): R.sha(p) for p in pin_paths()}


def tasks(cells=CELLS, guard=GUARD_CELL):
    """("plan", cell, arm, seed) and ("finish", cell, row, seeds): the two guard rows first, then the plans with the
    cells in turns (X100's seeds before X30E's), then RV's 21 end states with the finish's new seeds."""
    out = [("plan", guard, a, 1) for a in NOISE]
    for a in NOISE:
        out += [("plan", c, a, s) for s in SEEDS[a][1:] for c in cells]
    out += [("finish", c, a, FINISH_SEEDS[1:]) for c in cells for a in ROWS]
    return out


def key(t):
    """A task's or a row's identity: (kind, cell, arm, seed) of a plan, (kind, cell, row) of a finish."""
    if isinstance(t, dict):
        return (t["type"], t["cell"], t["arm"], t["seed"]) if t["type"] == "plan" else (t["type"], t["cell"], t["arm"])
    return tuple(t) if t[0] == "plan" else tuple(t[:3])


def heavy(t):
    return t[0] == "plan" and t[1] == HEAVY_CELL


def next_task(queue, inflight, max_heavy=MAX_HEAVY):
    """Pops the first task of the queue that keeps at most max_heavy heavy tasks in flight; None if none does."""
    n = sum(heavy(t) for t in inflight.values())
    for i, t in enumerate(queue):
        if not heavy(t) or n < max_heavy:
            return queue.pop(i)
    return None


# ---------------------------------------------------------------- worker
def _task(task, info, source="rv", final=PRIMARY):
    try:
        return (_plan_body if task[0] == "plan" else _finish_body)(task, info, source, final)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {key(task)}: {e}") from None


def rung(d, fin, info):
    return dict(det=d, routed=len(fin.sol), status=info["status"], solver_routed=info["routed"], bound=info["bound"],
                wall=info["wall"], total_s=info["total_s"], legalized=info["legalized"],
                sol=[int(c) for c in fin.sol])


def _env(source, cell):
    env = ENVS[source](cell)
    if env.final_det != BASE_DET:
        raise RuntimeError(f"the environment's finish is not det {BASE_DET} on {cell}")
    return env


def _plan_body(task, q_info, source="rv", final=PRIMARY):
    _, cell, arm, seed = task
    t0 = time.perf_counter()
    env = _env(source, cell)
    meta = E.D.N3.Meta(env.dc)
    qtab = T.read_q(Q_DIRS[source] / "q" / f"{cell}.npz", q_info["sha256"])
    env.work = Counter()
    t = time.perf_counter()
    st, path = Z.plan_run(env, meta, qtab, PLANNER[arm], seed)
    plan_s = time.perf_counter() - t
    fin3, info3 = env.finish(st)
    row = dict(R.summary(env, st, fin3, info3, time.perf_counter() - t), type="plan", cell=cell, arm=arm,
               planner=PLANNER[arm], seed=seed)
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    row["path"] = path
    row["cost"] = Z.cost(PLANNER[arm], path)
    row["plan_s"] = plan_s
    row["state_runs"] = len(st.sol)
    row["visible_n"] = len(env.visible(st))
    row["f3"] = rung(BASE_DET, fin3, info3)
    env.final_det = float(final)
    fin, info = Z.finish(env, st, FINISH_SEEDS[0])
    env.final_det = float(BASE_DET)
    row["f300"] = {str(FINISH_SEEDS[0]): rung(final, fin, info)}
    row["task_s"] = time.perf_counter() - t0
    row["peak_mb"] = S.peak_mb()
    return row


def _finish_body(task, x, source="rv", final=PRIMARY):
    _, cell, arm, seeds = task
    t0 = time.perf_counter()
    env = _env(source, cell)
    st = O.follow(env, x["attempts"])
    replay = dict(attempts_same=[int(c) for c in st.attempted] == x["attempts"], accepted=len(st.accepted),
                  refused=len(st.refused), visible=len(env.visible(st)), state_runs=len(st.sol),
                  replay_s=time.perf_counter() - t0)
    fin3, info3 = env.finish(st)
    env.final_det = float(final)
    f300 = {}
    for s in seeds:
        fin, info = Z.finish(env, st, s)
        f300[str(s)] = rung(final, fin, info)
    env.final_det = float(BASE_DET)
    return dict(type="finish", cell=cell, arm=arm, seeds=list(seeds), runs=len(env.dc.runs), budget=env.budget,
                start=len(env.initial.sol), rv=dict(routed=x["routed"], status=x["status"], before=x["before"]),
                replay=replay, state_runs=len(st.sol), f3=rung(BASE_DET, fin3, info3),
                same_rv=[int(c) for c in fin3.sol] == x["sol"], f300=f300, task_s=time.perf_counter() - t0,
                peak_mb=S.peak_mb())


# ---------------------------------------------------------------- guards
def _finishes(r, n, what):
    for k, y in [("3", r["f3"])] + sorted(r["f300"].items()):
        if y["legalized"] or y["status"] not in STATUSES:
            raise RuntimeError(f"an illegal finish {k} on {what}")
        if y["routed"] < r["state_runs"]:
            raise RuntimeError(f"a finish routed fewer runs than its state ({k}) on {what}")
        n["finishes"] += 1


def check_plan(r, rv, rw, guard=GUARD_CELL):
    """The guards of a plan row (rv, rw: RV's rows and RW's finish rows by (cell, arm)); raises on the first failure
    and returns what each guard covered."""
    n = Counter()
    c, a, s = r["cell"], r["arm"], r["seed"]
    what = f"{a} seed {s} on {c}"
    if a not in NOISE or s not in SEEDS[a] or (s == SEEDS[a][0] and c != guard) or r["planner"] != PLANNER[a]:
        raise RuntimeError(f"no plan task is {what}")
    if not RS.mechanical_ok(r):
        raise RuntimeError(f"an illegal or over-budget row: {what}")
    n["mechanical"] += 1
    if r["start_ids"] != rv[(c, "L/base")]["start_ids"]:
        raise RuntimeError(f"RV's start is not {what}'s")
    n["start"] += 1
    if set(r["refusal_hist"]) - {FOUND}:
        raise RuntimeError(f"an unknown refusal: {what}")
    for x in r["path"]:
        if x["used"] > x["left"]:
            raise RuntimeError(f"a capped plan used more than the budget left: {what}")
        n["capped_plans"] += 1
        if x["status2"] is not None and x["used2"] is not None and x["master"] < x["runs1"]:
            raise RuntimeError(f"a second stage routed fewer runs than its first: {what}")
        n["second_stage"] += x["status2"] is not None
    if r["cost"] != Z.cost(r["planner"], r["path"]):
        raise RuntimeError(f"the cost is not the calls': {what}")
    if r["f3"]["sol"] != r["sol"] or r["f3"]["routed"] != r["routed"]:
        raise RuntimeError(f"F{BASE_DET} is not the row's own finish: {what}")
    if sorted(r["f300"]) != [str(FINISH_SEEDS[0])]:
        raise RuntimeError(f"a plan row's F{PRIMARY} is not at finish seed {FINISH_SEEDS[0]}: {what}")
    _finishes(r, n, what)
    if s == SEEDS[a][0]:
        if not RS.same_run(r, rv[(c, a)]):
            raise RuntimeError(f"the guard row does not reproduce RV's row: {what}")
        n["same_rv"] += 1
        z = rw[(c, a)]["rungs"]
        for mine, d in ((r["f3"], BASE_DET), (r["f300"][str(FINISH_SEEDS[0])], PRIMARY)):
            if (mine["sol"], mine["routed"]) != (z[str(d)]["sol"], z[str(d)]["routed"]):
                raise RuntimeError(f"the guard row's F{d} is not RW's: {what}")
        n["same_rw"] += 1
    return n


def check_finish(r, xs, rw):
    """The guards of a finish row (xs: RV's replay data by (cell, row), F.replay_of; rw: RW's finish rows)."""
    n = Counter()
    c, a = r["cell"], r["arm"]
    what = f"the finish of {a} on {c}"
    if a not in ROWS or tuple(r["seeds"]) != FINISH_SEEDS[1:] or sorted(r["f300"]) != [str(s) for s in FINISH_SEEDS[1:]]:
        raise RuntimeError(f"no finish task is {what}")
    if not r["replay"]["attempts_same"]:
        raise RuntimeError(f"the replay did not make RV's attempts: {what}")
    if not r["same_rv"] or r["f3"]["routed"] != xs[(c, a)]["routed"]:
        raise RuntimeError(f"F{BASE_DET} is not RV's solution: {what}")
    n["same_rv"] += 1
    w = rw[(c, a)]["replay"]
    if (r["replay"]["state_runs"], r["replay"]["visible"]) != (w["state_runs"], w["visible"]):
        raise RuntimeError(f"the replay is not RW's: {what}")
    n["same_rw"] += 1
    _finishes(r, n, what)
    return n


def maps(rv_rows, oc_rows, rw_frows):
    return ({(x["cell"], x["arm"]): x for x in rv_rows}, F.replay_of(rv_rows, oc_rows),
            {(x["cell"], x["arm"]): x for x in rw_frows})


def check_row(r, rv_rows, oc_rows, rw_frows, guard=GUARD_CELL):
    rv, xs, rw = maps(rv_rows, oc_rows, rw_frows)
    return check_plan(r, rv, rw, guard) if r["type"] == "plan" else check_finish(r, xs, rw)


def check_rows(rows, rv_rows, oc_rows, rw_frows, cells=RV500, guard=GUARD_CELL):
    """Every row's guards and the set of rows (one per task); raises on the first failure."""
    n = Counter()
    got = Counter(key(r) for r in rows)
    if set(got) != {key(t) for t in tasks(cells, guard)} or set(got.values()) != {1}:
        raise RuntimeError("a row is missing or repeated")
    rv, xs, rw = maps(rv_rows, oc_rows, rw_frows)
    for r in rows:
        n.update(check_plan(r, rv, rw, guard) if r["type"] == "plan" else check_finish(r, xs, rw))
        n[f"{r['type']}_rows"] += 1
    n["rows"] = len(rows)
    return dict(n)


# ---------------------------------------------------------------- the draws
def draws(rows, rw_frows, cells=RV500):
    """(plan, fin): plan[(cell, arm)] = {master seed: F300 at finish seed 1} of the noise arms, fin[(cell, row)] =
    {finish seed: F300 of the seed-1 plan} of RW's 21 rows. Seed 1 is RW's (the guard rows equal it)."""
    p1, d = str(FINISH_SEEDS[0]), str(PRIMARY)
    fin = {(r["cell"], r["arm"]): {FINISH_SEEDS[0]: r["rungs"][d]["routed"]} for r in rw_frows if r["cell"] in cells}
    plan = {(c, a): {SEEDS[a][0]: fin[(c, a)][FINISH_SEEDS[0]]} for c in cells for a in NOISE}
    for r in rows:
        if r["cell"] not in cells:
            continue
        if r["type"] == "plan" and r["seed"] != SEEDS[r["arm"]][0]:
            plan[(r["cell"], r["arm"])][r["seed"]] = r["f300"][p1]["routed"]
        elif r["type"] == "finish":
            fin[(r["cell"], r["arm"])].update({int(s): y["routed"] for s, y in r["f300"].items()})
    return plan, fin


def sd(v):
    v = list(v)
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def k_star(s_sum, theta):
    """The plans per cell each side needs so that Z_ONE sds of the difference of two K-means of the sum stay within
    theta: max(1, ceil(2 (Z_ONE S / theta)^2))."""
    return max(1, math.ceil(2 * (Z_ONE * s_sum / theta) ** 2))


def noise_row(k):
    return "single" if k <= 1 else "mean" if k <= K_MAX else "cells"


def means(plan, fin, cells=RV500):
    """by[(cell, column)]: a noise arm's mean over its plan seeds, every other row's mean over the finish seeds, and
    Best6 (the largest of the six arms' means)."""
    by = {}
    for c in cells:
        for a in ROWS:
            by[(c, a)] = float(np.mean(list((plan if a in NOISE else fin)[(c, a)].values())))
        by[(c, "Best6")] = max(by[(c, a)] for a in L_ARMS)
    return by


def single(fin, cells=RV500, seed=FINISH_SEEDS[0]):
    """by[(cell, column)] of the single draws (every row's seed-1 plan at one finish seed): RW's at seed 1."""
    by = {}
    for c in cells:
        for a in ROWS:
            by[(c, a)] = fin[(c, a)][seed]
        by[(c, "Best6")] = max(by[(c, a)] for a in L_ARMS)
    return by


def best_of(values, k):
    """E[the largest of k draws without replacement from values] (k <= len(values))."""
    y = sorted(values)
    n = len(y)
    return sum(y[i - 1] * math.comb(i - 1, k - 1) for i in range(k, n + 1)) / math.comb(n, k)


def e_max(n):
    """E[the largest of n independent standard normals] (numerical integral)."""
    from scipy import integrate, stats
    f = lambda x: x * n * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1)
    return float(integrate.quad(f, -12, 12, limit=200)[0])


def s_interval(s_cells, n_cells, level=.90):
    """The Satterthwaite interval of S (sqrt of the sum of the cells' variances, n_cells[c] draws each) and its df."""
    from scipy import stats
    v = [s_cells[c] ** 2 for c in s_cells]
    if sum(v) == 0:
        return dict(lo=0., hi=0., df=None)
    df = sum(v) ** 2 / sum(x * x / (n_cells[c] - 1) for x, c in zip(v, s_cells))
    s2 = sum(v)
    lo = math.sqrt(s2 * df / stats.chi2.ppf(1 - (1 - level) / 2, df))
    hi = math.sqrt(s2 * df / stats.chi2.ppf((1 - level) / 2, df))
    return dict(lo=lo, hi=hi, df=df)


# ---------------------------------------------------------------- gate
def gate(rows, rv_rows, oc_rows, rw_frows, rw_gate, ry_rows, ry_gate, cells=RV500):
    runs = {r["cell"]: r["runs"] for r in rw_frows}
    theta = TH * sum(runs[c] for c in cells)
    plan, fin = draws(rows, rw_frows, cells)
    s = {c: sd(plan[(c, "L/X100")].values()) for c in cells}
    s_sum = math.sqrt(sum(v * v for v in s.values()))
    k = k_star(s_sum, theta)
    by = means(plan, fin, cells)
    dd = T._diffs(by, runs, cells, {"Rr_mu": ("OC", "Best6")})
    rr = dd["Rr_mu"]
    room = "room-holds" if rr["rel"] >= TH and rr["lower"] > 0 else "room-thin"
    one = T._diffs(single(fin, cells), runs, cells, {"Rr": ("OC", "Best6")})["Rr"]
    if one["cells"] != rw_gate["rungs"][str(PRIMARY)]["diffs"]["Rr"]["cells"]:
        raise RuntimeError("the single draws do not give RW's Rr")
    out = {"threshold": TH, "theta": theta, "primary": PRIMARY, "decision": noise_row(k), "room": room,
           "S": s_sum, "K_star": k, "s_cells": s, "Rr_mu": rr, "Rr_1": one,
           "best6_arm": {c: max(L_ARMS, key=lambda a: by[(c, a)]) for c in cells},
           "checks": {"single": k <= 1, "mean": 1 < k <= K_MAX, "room": room == "room-holds"},
           "cells": {c: {a: by[(c, a)] for a in ROWS + ("Best6",)} for c in cells},
           "sums": {a: sum(by[(c, a)] for c in cells) for a in ROWS + ("Best6",)}}
    out["readings"] = readings(rows, rv_rows, oc_rows, rw_frows, rw_gate, ry_rows, ry_gate, plan, fin, by, s, s_sum,
                               runs, theta, cells)
    return out


def readings(rows, rv_rows, oc_rows, rw_frows, rw_gate, ry_rows, ry_gate, plan, fin, by, s, s_sum, runs, theta, cells):
    """Not gates: each arm's draws; plan and finish variance; seed 1's place; S's interval; RY's spread and training
    gains against the noise; the best-of-k curve; K* for more cells; Rr by finish means only; the plans' changes; the
    rows' time and memory."""
    n_plan = {c: len(plan[(c, "L/X100")]) for c in cells}
    out = {"draws": {c: {a: dict(plan=plan.get((c, a)), finish=fin[(c, a)]) for a in ROWS} for c in cells}}
    stats = {}
    for c in cells:
        for a in ROWS:
            x = dict(finish_mean=float(np.mean(list(fin[(c, a)].values()))), finish_sd=sd(fin[(c, a)].values()))
            if a in NOISE:
                v = list(plan[(c, a)].values())
                one = plan[(c, a)][SEEDS[a][0]]
                x.update(plan_n=len(v), plan_mean=float(np.mean(v)), plan_sd=sd(v), plan_min=min(v), plan_max=max(v),
                         seed1=one, seed1_above=sum(y > one for y in v), seed1_below=sum(y < one for y in v))
            stats[f"{c} {a}"] = x
    out["stats"] = stats
    split = {}
    for c in cells:
        sf2 = float(np.mean([sd(fin[(c, a)].values()) ** 2 for a in ROWS]))
        split[c] = dict(finish_var=sf2, x100_var=s[c] ** 2, x100_plan_var=s[c] ** 2 - sf2,
                        x30e_var=sd(plan[(c, "L/X30E")].values()) ** 2)
    out["split"] = dict(cells=split, finish_var=float(np.mean([split[c]["finish_var"] for c in cells])),
                        x100_var=float(np.mean([split[c]["x100_var"] for c in cells])))
    out["seed1"] = {a: dict(sum=sum(plan[(c, a)][SEEDS[a][0]] for c in cells),
                            mean_sum=sum(float(np.mean(list(plan[(c, a)].values()))) for c in cells)) for a in NOISE}
    iv = s_interval(s, n_plan)
    out["S_interval"] = dict(iv, K_lo=k_star(iv["lo"], theta), K_hi=k_star(iv["hi"], theta))
    out["ry"] = ry_reading(ry_rows, ry_gate, s, plan, cells)
    out["best_of"] = best_of_reading(rows, rv_rows, plan, by, rw_gate, cells)
    s_rms = math.sqrt(float(np.mean([s[c] ** 2 for c in cells])))
    r_bar = float(np.mean([runs[c] for c in cells]))
    out["cells_needed"] = dict(s_rms=s_rms, theta_cell=TH * r_bar,
                               K={str(m): k_star(math.sqrt(m) * s_rms, TH * m * r_bar) for m in KS_CELLS},
                               single_cells=next(m for m in range(1, 10 ** 6)
                                                 if k_star(math.sqrt(m) * s_rms, TH * m * r_bar) == 1))
    fm = {}
    for c in cells:
        for a in ROWS:
            fm[(c, a)] = float(np.mean(list(fin[(c, a)].values())))
        fm[(c, "Best6")] = max(fm[(c, a)] for a in L_ARMS)
    out["Rr_finish_means"] = T._diffs(fm, runs, cells, {"Rr": ("OC", "Best6")})["Rr"]
    rv_made = {(r["cell"], r["arm"]): set(r["attempts"]) for r in rv_rows}
    oc_made = {r["cell"]: set(r["attempts"]) for r in oc_rows}
    pl = {}
    for r in rows:
        if r["type"] != "plan":
            continue
        made = set(r["attempts"])
        pl[f"{r['cell']} {r['arm']} {r['seed']}"] = dict(
            made=len(made), with_seed1=len(made & rv_made[(r["cell"], r["arm"])]), with_oc=len(made & oc_made[r["cell"]]),
            f3=r["f3"]["routed"], f300=r["f300"][str(FINISH_SEEDS[0])]["routed"],
            f300_status=r["f300"][str(FINISH_SEEDS[0])]["status"], state=r["state_runs"], cost=r["cost"],
            calls=len(r["path"]), status=[x["master_status"] for x in r["path"]],
            status2=[x["status2"] for x in r["path"]], plan_s=r["plan_s"], task_s=r["task_s"], peak_mb=r["peak_mb"])
    out["plans"] = pl
    out["time"] = {k: dict(rows=sum(r["type"] == k for r in rows), task_s=sum(r["task_s"] for r in rows if r["type"] == k),
                           task_s_max=max((r["task_s"] for r in rows if r["type"] == k), default=0),
                           peak_mb_max=max(((r.get("peak_mb") or 0) for r in rows if r["type"] == k), default=0),
                           f300_wall=sum(y["wall"] for r in rows if r["type"] == k for y in r["f300"].values()),
                           f300_status=dict(Counter(y["status"] for r in rows if r["type"] == k
                                                    for y in r["f300"].values())))
                   for k in ("plan", "finish")}
    return out


def ry_reading(ry_rows, ry_gate, s, plan, cells):
    """RY's 16 samples per cell against X100's plan noise: their sd, lambda = their variance / X100's (per cell and
    pooled, with the F test's 95 % point), their mean against X100's, and each fold's training gain against the gain
    the largest of its candidates' two-cell sums would show under noise alone (e_max(n) times the pair's sd)."""
    from scipy import stats
    d = str(PRIMARY)
    ys = {c: [r["rungs"][d]["routed"] for r in ry_rows if r["cell"] == c and r["name"] in Y.SAMPLES] for c in cells}
    out = {"cells": {}}
    for c in cells:
        v = sd(ys[c]) ** 2
        out["cells"][c] = dict(n=len(ys[c]), mean=float(np.mean(ys[c])), sd=sd(ys[c]), x100_sd=s[c],
                               x100_mean=float(np.mean(list(plan[(c, "L/X100")].values()))),
                               lam=v / s[c] ** 2 if s[c] > 0 else None)
    df1 = sum(len(ys[c]) - 1 for c in cells)
    df2 = sum(len(plan[(c, "L/X100")]) - 1 for c in cells)
    v1 = sum((len(ys[c]) - 1) * sd(ys[c]) ** 2 for c in cells) / df1
    v2 = sum((len(plan[(c, "L/X100")]) - 1) * s[c] ** 2 for c in cells) / df2
    out["pooled"] = dict(lam=v1 / v2 if v2 > 0 else None, df=[df1, df2], f95=float(stats.f.ppf(.95, df1, df2)),
                         f05=float(stats.f.ppf(.05, df1, df2)))
    out["mean_sum"] = dict(ry=sum(out["cells"][c]["mean"] for c in cells),
                           x100=sum(out["cells"][c]["x100_mean"] for c in cells))
    folds = {}
    for h, f in ry_gate["folds"].items():
        n = len(f["F"])
        pair = math.sqrt(sum(s[c] ** 2 for c in f["train"]))
        folds[h] = dict(train=f["train"], candidates=n, train_gain=f["train_gain"], noise_gain=e_max(n) * pair,
                        heldout_gain=f["heldout"] - f["heldout_t0"])
    out["folds"] = folds
    return out


def best_of_reading(rows, rv_rows, plan, by, rw_gate, cells):
    """E[the largest of k plans] summed over the cells for each noise arm and k, against RW's Best6 and OC (single
    draws) and the means' Best6, with its cost: k plans (the arm's mean master time per cell) and k F300 finishes."""
    sums = rw_gate["rungs"][str(PRIMARY)]["sums"]
    cost = {}
    for a in NOISE:
        per = {c: [r["cost"] for r in rows if r["type"] == "plan" and r["arm"] == a and r["cell"] == c and
                   r["seed"] != SEEDS[a][0]] + [x["cost"] for x in rv_rows if x["arm"] == a and x["cell"] == c]
               for c in cells}
        cost[a] = sum(float(np.mean(per[c])) for c in cells)
    out = {}
    best6_mu = sum(by[(c, "Best6")] for c in cells)
    for a in NOISE:
        curve = {}
        for k in range(1, len(SEEDS[a]) + 1):
            v = sum(best_of(list(plan[(c, a)].values()), k) for c in cells)
            curve[str(k)] = dict(runs=v, minus_best6=v - sums["Best6"], minus_oc=v - sums["OC"],
                                 minus_best6_mu=v - best6_mu, cost=k * (cost[a] + PRIMARY * len(cells)))
        out[a] = dict(plan_cost=cost[a], curve=curve)
    out["refs"] = dict(Best6=sums["Best6"], OC=sums["OC"], Best6_mu=best6_mu)
    return out


# ---------------------------------------------------------------- the run
def run_tasks(out, q_infos, rv_rows, oc_rows, rw_frows, workers=ARM_WORKERS, limit_s=LIMIT_S, cells=CELLS,
              guard=GUARD_CELL, source="rv", task_fn=None, pool=None, poll=2., max_heavy=MAX_HEAVY):
    """Every task in one pool of `workers` processes (at most max_heavy of HEAVY_CELL's plans in flight); each row's
    guards as it ends. task_fn and pool are the tests' (a pool with apply_async, terminate and the context manager)."""
    if max_heavy < 1:
        raise ValueError("at least one heavy task must be allowed in flight")
    task_fn = task_fn or _task
    t0 = time.perf_counter()
    queue = tasks(cells, guard)
    total = len(queue)
    xs = F.replay_of(rv_rows, oc_rows)
    rv, _, rw = maps(rv_rows, oc_rows, rw_frows)
    rows, inflight = [], {}
    with (pool or mp.get_context("spawn").Pool(workers, maxtasksperchild=1)) as pool:
        while queue or inflight:
            while queue and len(inflight) < workers:
                t = next_task(queue, inflight, max_heavy)
                if t is None:
                    break
                info = q_infos[t[1]] if t[0] == "plan" else xs[(t[1], t[2])]
                inflight[pool.apply_async(task_fn, (t, info, source))] = t
            for h in [h for h in inflight if h.ready()]:
                t = inflight.pop(h)
                try:
                    r = h.get()
                    rows.append(r)
                    check_plan(r, rv, rw, guard) if r["type"] == "plan" else check_finish(r, xs, rw)
                except BaseException:
                    R.write(out / "rows.partial.json", rows)
                    pool.terminate()
                    raise
                if r["type"] == "plan":
                    y = r["f300"][str(FINISH_SEEDS[0])]
                    print(f"ROW plan {r['cell']} {r['arm']} seed {r['seed']}: F3 {r['f3']['routed']} "
                          f"F{PRIMARY} {y['routed']}/{y['status'][0]} attempts {len(r['attempts'])}/{r['budget']} "
                          f"calls {len(r['path'])} cost {r['cost']:.0f} plan {r['plan_s']:.0f}s task {r['task_s']:.0f}s "
                          f"peak {r['peak_mb']} MB ({len(rows)}/{total}) elapsed={time.perf_counter() - t0:.0f}s",
                          flush=True)
                else:
                    ys = " ".join(f"s{k} {y['routed']}/{y['status'][0]}" for k, y in sorted(r["f300"].items()))
                    print(f"ROW finish {r['cell']} {r['arm']}: F3 {r['f3']['routed']} F{PRIMARY} {ys} "
                          f"task {r['task_s']:.0f}s peak {r['peak_mb']} MB ({len(rows)}/{total}) "
                          f"elapsed={time.perf_counter() - t0:.0f}s", flush=True)
            if (queue or inflight) and time.perf_counter() - t0 > limit_s:
                R.write(out / "rows.partial.json", rows)
                pool.terminate()
                raise RuntimeError(f"S3: the run passed {limit_s / 3600:.0f} h with {len(queue) + len(inflight)} "
                                   f"tasks left")
            time.sleep(poll)
    order = {key(t): i for i, t in enumerate(tasks(cells, guard))}
    rows.sort(key=lambda r: order[key(r)])
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/rz-noise500")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    E.D.model_files()  # N-4's frozen OM-L files must hold before any stage (sys.exit otherwise)
    out.mkdir(exist_ok=False)
    before = pins()
    preserved = {rel(q): R.sha(q) for d in PRESERVE for q in d.rglob("*") if q.is_file()}
    R.write(out / "inputs.json", before)
    R.write(out / "preserved.json", preserved)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "changed": [], "preserved_changed": [], "stages": {}, "guards": {}}
    try:
        rv_rows, rw_frows = read(RV_OUT / "rows.json"), read(RW_OUT / "finish.json")
        oc_rows, q_infos = read(RV_OUT / "rows.oracle.json"), read(RV_OUT / "q.json")
        rw_gate, ry_rows, ry_gate = read(RW_OUT / "gate.json"), read(RY_OUT / "rows.json"), read(RY_OUT / "gate.json")
        t = time.perf_counter()
        rows = run_tasks(out, q_infos, rv_rows, oc_rows, rw_frows)
        status["stages"]["tasks_s"] = time.perf_counter() - t
        R.write(out / "rows.json", rows)
        status["guards"]["rows"] = check_rows(rows, rv_rows, oc_rows, rw_frows)
        print("ROWS DONE " + json.dumps(status["guards"]["rows"]), flush=True)
        g = gate(rows, rv_rows, oc_rows, rw_frows, rw_gate, ry_rows, ry_gate)
        g["guards"] = status["guards"]
        R.write(out / "gate.json", g)
        print("GATE DONE", g["decision"], g["room"], json.dumps(g["checks"]), flush=True)
    except BaseException:
        status["failure"] = traceback.format_exc()
        raise
    finally:
        status["changed"] = [q for q, d in before.items() if R.sha(ROOT / q) != d]
        status["preserved_changed"] = [q for q, d in preserved.items() if R.sha(ROOT / q) != d]
        if status["changed"] or status["preserved_changed"]:
            status["failure"] = (status["failure"] or "") + "\nPRESERVATION GUARD FAILED"
        status["wall_s"] = time.perf_counter() - start
        R.write(out / "run.json", status)
        if status["changed"] or status["preserved_changed"]:
            raise RuntimeError("preservation guard failed")


if __name__ == "__main__":
    main()
