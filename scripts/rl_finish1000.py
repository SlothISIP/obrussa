"""SA: the finish's strength and noise at 500 runs (docs/orders/sa-finish1000-order.md).

RZ (scripts/rl_noise500.py) found on the three open 500-run cells (RV500) that the F300 count of one end state moves
with the finish's seed about as much as X100's count moves with the master's (pooled finish variance 20.3 against
X100's 18.9), and that F300 cuts the oracle's end states more than the arms' (OC's finish mean 20.00 under V, the best
L rows' 8.67). This driver measures what a stronger finish changes, with nothing learned and nothing planned: every end
state RZ read is replayed from its attempts (gen_oracle.follow) and finished with F1000, gen_pnoise.finish with
env.final_det 1000 (one CP-SAT worker, the state's solution as hint: RW's finish with a longer deterministic limit).
  rv    RV's 21 end states (the six L arms and OC on each cell) at finish seeds 1, 2 and 3: a task per state and seed.
  rz    RZ's plan end states (X100 at master seeds 2-9 and X30E at master seeds 2-5 on each cell) at finish seed 1.
  gate  S_1000, the sd of X100's three-cell F1000 sum over its nine plan seeds, and K*_1000 (rows single / mean /
        cells); the next gate's finish, the cheaper of K* reads at det 1000 and at det 300 (rows f1000 / f300); Rr_mu
        at det 1000, RZ's reading of the oracle's room by means (rows room-holds / room-thin); the readings (each det's
        finish noise and gap to V, Rr by one finish seed, by the finish means and by the largest of three, F1000
        against F300 on every state).
The det-300 values are RW's (finish seed 1) and RZ's (finish seeds 2 and 3, and its plan rows); the gate reproduces
RZ's S, K*, Rr_mu, Rr_1 and Rr by the finish means from them before it reads det 1000. Guards on each row as it ends:
the replay makes the row's attempts, its F3 is the row's (RV's solution; the RZ plan row's F3), its state and visible
set are RW's or RZ's, the finish is legal, at det 1000 and the task's seed, and routes at least the state; the
prototype's four end states give its F1000 exactly. Nothing learns, nothing plans and nothing reads the u1 truth.
"""
import argparse
from collections import Counter
import hashlib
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

import rl_noise500 as N

F, S, Z = N.F, N.S, N.Z
E, O, R, RS, T = N.E, N.O, N.R, N.RS, N.T

RV_OUT, RW_OUT = N.RV_OUT, N.RW_OUT
RZ_OUT = ROOT / "build/rz-noise500"
RZ_FILES = ("rows.json", "gate.json", "run.json", "inputs.json")
RV500 = N.RV500
CELLS = ("f5-n500-s9", "f3-n500-s9", "f1-n500-s9")             # the longest finishes first (RW's and RZ's walls)
assert sorted(CELLS) == sorted(RV500)
HEAVY_CELL, MAX_HEAVY = "f5-n500-s9", 3                        # its finishes peak at 7.9 GB at det 1000: three at most
NOISE, L_ARMS, ROWS = N.NOISE, N.L_ARMS, N.ROWS                # X100 and X30E; RV's six arms; and OC (RW's 21 rows)
PLAN_SEEDS = N.SEEDS                                           # RZ's master seeds; seed 1 is RV's row (an rv task)
FINISH_SEEDS = N.FINISH_SEEDS                                  # (1, 2, 3): 1 is RW's, 2 and 3 are RZ's
BASE_DET, PRIMARY = N.BASE_DET, N.PRIMARY                      # 3 (the row's own finish), 300 (RW's and RZ's)
FINAL = 1000                                                   # this round's finish
DETS = (PRIMARY, FINAL)
ARM_WORKERS = 6
LIMIT_S = 28 * 3600                                            # S3: twice the upper estimate (14 h)
TH, Z_ONE, K_MAX = N.TH, N.Z_ONE, N.K_MAX
STATUSES = N.STATUSES
PRESERVE = N.PRESERVE + (RZ_OUT,)
ENVS = {"rv": S.env_of, "ru": RS.env_of}                       # RV's 500-run cells; RU's 250-run cells (the smoke)
KS_CELLS = N.KS_CELLS
# The prototype (§1.4): its four end states at det 1000, one process each with four together. (routed, digest of sol)
PROTO = {("rv", "f5-n500-s9", "OC", 1): (330, "440dee1b8cd4b3da"),
         ("rv", "f1-n500-s9", "L/X100", 1): (339, "4f469773ba26fd96"),
         ("rz", "f1-n500-s9", "L/X100", 3): (350, "507f9bda9a0d6fd2"),
         ("rv", "f3-n500-s9", "OC", 1): (365, "60094b603b45c159")}


def read(path):
    return RS.read(path)


def rel(p):
    return S.rel(p)


def pin_paths():
    files = N.pin_paths() + [RZ_OUT / n for n in RZ_FILES]
    files += [ROOT / "scripts/rl_noise500.py", ROOT / "scripts/rl_finish1000.py"]
    return list(dict.fromkeys(files))


def pins():
    return {rel(p): R.sha(p) for p in pin_paths()}


def tasks(cells=CELLS, proto=PROTO):
    """("rv", cell, row, finish seed) and ("rz", cell, arm, master seed): the prototype's end states first, then the
    cells in CELLS's order, each with RV's 21 end states at the finish seeds (seed 1 first) and then RZ's plan end
    states (X100's before X30E's)."""
    out = [t for t in proto if t[1] in cells]
    for c in cells:
        out += [("rv", c, a, s) for s in FINISH_SEEDS for a in ROWS]
        out += [("rz", c, a, p) for a in NOISE for p in PLAN_SEEDS[a][1:]]
    return list(dict.fromkeys(out))


def key(t):
    """A task's or a row's identity: (kind, cell, arm, finish seed of an rv row or master seed of an rz row)."""
    if isinstance(t, dict):
        return (t["type"], t["cell"], t["arm"], t["seed"] if t["type"] == "rv" else t["plan_seed"])
    return tuple(t)


def heavy(t):
    return t[1] == HEAVY_CELL


def next_task(queue, inflight, max_heavy=MAX_HEAVY):
    """Pops the first task of the queue that keeps at most max_heavy heavy tasks in flight; None if none does."""
    n = sum(heavy(t) for t in inflight.values())
    for i, t in enumerate(queue):
        if not heavy(t) or n < max_heavy:
            return queue.pop(i)
    return None


def digest(sol):
    return hashlib.sha256(",".join(str(int(c)) for c in sol).encode("ascii")).hexdigest()[:16]


def sources(rv_rows, oc_rows, rw_frows, rz_rows):
    """x[task]: what a task replays and what its replay must give back: the attempts, F3's solution and count, the
    state's runs and visible set. rv: RV's row (F.replay_of) and RW's replay of it; rz: RZ's plan row."""
    xs = F.replay_of(rv_rows, oc_rows)
    rw = {(r["cell"], r["arm"]): r["replay"] for r in rw_frows}
    out = {}
    for (c, a), x in xs.items():
        for s in FINISH_SEEDS:
            out[("rv", c, a, s)] = dict(attempts=list(x["attempts"]), sol=list(x["sol"]), routed=x["routed"],
                                        state_runs=rw[(c, a)]["state_runs"], visible=rw[(c, a)]["visible"])
    for r in rz_rows:
        if r["type"] == "plan" and r["seed"] != PLAN_SEEDS[r["arm"]][0]:
            out[("rz", r["cell"], r["arm"], r["seed"])] = dict(
                attempts=[int(c) for c in r["attempts"]], sol=list(r["f3"]["sol"]), routed=r["f3"]["routed"],
                state_runs=r["state_runs"], visible=r["visible_n"])
    return out


# ---------------------------------------------------------------- worker
def _task(task, x, source="rv", final=FINAL):
    try:
        return _body(task, x, source, final)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {key(task)}: {e}") from None


def _env(source, cell):
    env = ENVS[source](cell)
    if env.final_det != BASE_DET:
        raise RuntimeError(f"the environment's finish is not det {BASE_DET} on {cell}")
    return env


def _body(task, x, source="rv", final=FINAL):
    kind, cell, arm, s = task
    seed = s if kind == "rv" else FINISH_SEEDS[0]
    t0 = time.perf_counter()
    env = _env(source, cell)
    st = O.follow(env, x["attempts"])
    replay = dict(attempts_same=[int(c) for c in st.attempted] == list(x["attempts"]), accepted=len(st.accepted),
                  refused=len(st.refused), visible=len(env.visible(st)), state_runs=len(st.sol),
                  replay_s=time.perf_counter() - t0)
    fin3, info3 = env.finish(st)
    env.final_det = float(final)
    t = time.perf_counter()
    fin, info = Z.finish(env, st, seed)
    finish_s = time.perf_counter() - t
    env.final_det = float(BASE_DET)
    return dict(type=kind, cell=cell, arm=arm, seed=seed, plan_seed=1 if kind == "rv" else s, runs=len(env.dc.runs),
                budget=env.budget, start=len(env.initial.sol), replay=replay, state_runs=len(st.sol),
                f3=N.rung(BASE_DET, fin3, info3), same_f3=[int(c) for c in fin3.sol] == list(x["sol"]),
                f1000=N.rung(final, fin, info), finish_s=finish_s, task_s=time.perf_counter() - t0,
                peak_mb=S.peak_mb())


# ---------------------------------------------------------------- guards
def check_row(r, xs, final=FINAL, proto=PROTO, task=None):
    """The guards of a row (xs: sources(); task: the task the pool sent for it); raises on the first failure and
    returns what each guard covered."""
    n = Counter()
    k = key(r)
    kind, c, a, s = k
    what = f"{kind} {a} {s} on {c}"
    if task is not None and k != tuple(task):
        raise RuntimeError(f"the row {what} is not its task's {tuple(task)}")
    if (k not in xs or a not in ROWS or (kind == "rv" and s not in FINISH_SEEDS)
            or (kind == "rz" and (a not in NOISE or s not in PLAN_SEEDS[a][1:])) or kind not in ("rv", "rz")):
        raise RuntimeError(f"no task is {what}")
    if r["seed"] != (s if kind == "rv" else FINISH_SEEDS[0]):
        raise RuntimeError(f"the finish's seed is not the task's: {what}")
    x = xs[k]
    if not r["replay"]["attempts_same"]:
        raise RuntimeError(f"the replay did not make the row's attempts: {what}")
    n["attempts"] += 1
    if not r["same_f3"] or r["f3"]["routed"] != x["routed"]:
        raise RuntimeError(f"F{BASE_DET} is not the row's solution: {what}")
    n["same_f3"] += 1
    if ((r["replay"]["state_runs"], r["replay"]["visible"]) != (x["state_runs"], x["visible"])
            or r["state_runs"] != x["state_runs"]):
        raise RuntimeError(f"the replay's state is not {'RW' if kind == 'rv' else 'RZ'}'s: {what}")
    n["same_state"] += 1
    if r["f3"]["det"] != BASE_DET or r["f1000"]["det"] != final:
        raise RuntimeError(f"a finish is not at its det: {what}")
    for name, y in (("F3", r["f3"]), (f"F{final}", r["f1000"])):
        if y["legalized"] or y["status"] not in STATUSES:
            raise RuntimeError(f"an illegal {name} on {what}")
        if y["routed"] < r["state_runs"]:
            raise RuntimeError(f"{name} routed fewer runs than its state on {what}")
        n["finishes"] += 1
    if k in proto:
        if (r["f1000"]["routed"], digest(r["f1000"]["sol"])) != tuple(proto[k]):
            raise RuntimeError(f"the prototype's F{final} is not reproduced: {what}")
        n["prototype"] += 1
    return n


def check_rows(rows, xs, cells=CELLS, final=FINAL, proto=PROTO):
    """Every row's guards and the set of rows (one per task); raises on the first failure."""
    got = Counter(key(r) for r in rows)
    if set(got) != set(tasks(cells, proto)) or set(got.values()) != {1}:
        raise RuntimeError("a row is missing or repeated")
    n = Counter()
    for r in rows:
        n.update(check_row(r, xs, final, proto))
        n[f"{r['type']}_rows"] += 1
    n["rows"] = len(rows)
    return dict(n)


# ---------------------------------------------------------------- the draws
def draws(rows, cells=RV500):
    """(plan, fin) at det 1000 in RZ's form (rl_noise500.draws): fin[(cell, row)] = {finish seed: F1000} of RV's 21 end
    states; plan[(cell, arm)] = {master seed: F1000 at finish seed 1} of the noise arms, seed 1 the rv state's."""
    fin, plan = {}, {}
    for r in rows:
        if r["cell"] not in cells:
            continue
        if r["type"] == "rv":
            fin.setdefault((r["cell"], r["arm"]), {})[r["seed"]] = r["f1000"]["routed"]
        else:
            plan.setdefault((r["cell"], r["arm"]), {})[r["plan_seed"]] = r["f1000"]["routed"]
    fin = {k: dict(sorted(v.items())) for k, v in fin.items()}
    for c in cells:
        for a in NOISE:
            plan[(c, a)] = dict(sorted({PLAN_SEEDS[a][0]: fin[(c, a)][FINISH_SEEDS[0]], **plan.get((c, a), {})}.items()))
    return plan, fin


def rowwise(fin, cells, f):
    """by[(cell, column)]: f over a row's finish seeds for each of the 21 rows, and Best6 (the largest arm's)."""
    by = {}
    for c in cells:
        for a in ROWS:
            by[(c, a)] = float(f(list(fin[(c, a)].values())))
        by[(c, "Best6")] = max(by[(c, a)] for a in L_ARMS)
    return by


def best_l(by, c):
    """The first of L_ARMS with the largest value on cell c."""
    return max(L_ARMS, key=lambda a: (by[(c, a)], -L_ARMS.index(a)))


def per_det(plan, fin, runs, theta, vis, cells=RV500):
    """One finish's readings: S and K* (X100's plan noise), Rr_mu (RZ's: the noise arms by plan means, the rows by
    finish means), Rr by one finish seed, by the finish means and by the largest of three, the finish noise and the
    gap to V (RV's 8-worker 600 s re-solve of each end state)."""
    rr = {"Rr": ("OC", "Best6")}
    s = {c: N.sd(plan[(c, "L/X100")].values()) for c in cells}
    s_sum = math.sqrt(sum(v * v for v in s.values()))
    k = N.k_star(s_sum, theta)
    by = N.means(plan, fin, cells)
    fm, mx = rowwise(fin, cells, np.mean), rowwise(fin, cells, max)
    n_plan = {c: len(plan[(c, "L/X100")]) for c in cells}
    iv = N.s_interval(s, n_plan)
    noise = {}
    for c in cells:
        fv = float(np.mean([N.sd(fin[(c, a)].values()) ** 2 for a in ROWS]))
        noise[c] = dict(finish_var=fv, x100_var=s[c] ** 2, x100_plan_var=s[c] ** 2 - fv,
                        x30e_var=N.sd(plan[(c, "L/X30E")].values()) ** 2,
                        row_sd={a: N.sd(fin[(c, a)].values()) for a in ROWS})
    v = {(c, a): vis[c]["visible"][a]["V"] for c in cells for a in ROWS}
    for c in cells:
        v[(c, "Best6")] = max(v[(c, a)] for a in L_ARMS)
    best = {c: best_l(fm, c) for c in cells}
    gap = dict(mean={a: sum(v[(c, a)] - fm[(c, a)] for c in cells) for a in ROWS},
               max={a: sum(v[(c, a)] - mx[(c, a)] for c in cells) for a in ROWS},
               oc={c: v[(c, "OC")] - fm[(c, "OC")] for c in cells},
               best_l={c: v[(c, best[c])] - fm[(c, best[c])] for c in cells}, best_l_arm=best,
               reach=sorted([c, a] for c in cells for a in ROWS if mx[(c, a)] >= v[(c, a)]),
               above=sorted([c, a] for c in cells for a in ROWS if mx[(c, a)] > v[(c, a)]))
    gap["total_mean"] = sum(gap["mean"].values())
    gap["total_max"] = sum(gap["max"].values())
    gap["oc_sum"], gap["best_l_sum"] = sum(gap["oc"].values()), sum(gap["best_l"].values())
    gap["room"] = {c: v[(c, "OC")] - v[(c, "Best6")] for c in cells}          # RV's room on V (the same at each det)
    gap["room_sum"] = sum(gap["room"].values())
    return dict(S=s_sum, K_star=k, s_cells=s, S_interval=dict(iv, K_lo=N.k_star(iv["lo"], theta),
                                                                K_hi=N.k_star(iv["hi"], theta)),
                Rr_mu=T._diffs(by, runs, cells, rr)["Rr"],
                Rr_seed={str(x): T._diffs(N.single(fin, cells, x), runs, cells, rr)["Rr"] for x in FINISH_SEEDS},
                Rr_f=T._diffs(fm, runs, cells, rr)["Rr"], Rr_max=T._diffs(mx, runs, cells, rr)["Rr"],
                best6_arm={c: max(L_ARMS, key=lambda a: by[(c, a)]) for c in cells},
                cells={c: {a: by[(c, a)] for a in ROWS + ("Best6",)} for c in cells},
                sums={a: sum(by[(c, a)] for c in cells) for a in ROWS + ("Best6",)},
                finish_means={c: {a: fm[(c, a)] for a in ROWS + ("Best6",)} for c in cells},
                finish_max={c: {a: mx[(c, a)] for a in ROWS + ("Best6",)} for c in cells},
                noise=dict(cells=noise, finish_var=float(np.mean([noise[c]["finish_var"] for c in cells])),
                           x100_var=float(np.mean([noise[c]["x100_var"] for c in cells]))),
                V=gap)


def noise_row(k):
    return N.noise_row(k)


# ---------------------------------------------------------------- gate
def gate(rows, rw_frows, rz_rows, rz_gate, vis, cells=RV500):
    runs = {r["cell"]: r["runs"] for r in rw_frows}
    theta = TH * sum(runs[c] for c in cells)
    p300, f300 = N.draws(rz_rows, rw_frows, cells)
    p1k, f1k = draws(rows, cells)
    d = {str(PRIMARY): per_det(p300, f300, runs, theta, vis, cells), str(FINAL): per_det(p1k, f1k, runs, theta, vis,
                                                                                         cells)}
    a, b = d[str(PRIMARY)], d[str(FINAL)]
    if ((a["S"], a["K_star"], a["Rr_mu"]["cells"], a["Rr_seed"][str(FINISH_SEEDS[0])]["cells"], a["Rr_f"]["cells"])
            != (rz_gate["S"], rz_gate["K_star"], rz_gate["Rr_mu"]["cells"], rz_gate["Rr_1"]["cells"],
                rz_gate["readings"]["Rr_finish_means"]["cells"])):
        raise RuntimeError("the det-300 draws do not give RZ's gate")
    plan_cost = rz_gate["readings"]["best_of"]["L/X100"]["plan_cost"]
    plan_costs = {a: rz_gate["readings"]["best_of"][a]["plan_cost"] for a in NOISE}
    cost = {str(x): d[str(x)]["K_star"] * (plan_cost + len(cells) * x) for x in DETS}
    finish = "f1000" if cost[str(FINAL)] <= cost[str(PRIMARY)] else "f300"
    rr = b["Rr_mu"]
    room = "room-holds" if rr["rel"] >= TH and rr["lower"] > 0 else "room-thin"
    out = {"threshold": TH, "theta": theta, "final": FINAL, "primary": PRIMARY, "decision": noise_row(b["K_star"]),
           "finish": finish, "room": room, "S": b["S"], "K_star": b["K_star"], "Rr_mu": rr, "cost": cost,
           "plan_cost": plan_cost, "plan_costs": plan_costs,
           "checks": {"single": b["K_star"] <= 1, "mean": 1 < b["K_star"] <= K_MAX, "f1000": finish == "f1000",
                      "room": room == "room-holds"},
           "dets": d}
    out["readings"] = readings(rows, rw_frows, rz_rows, p300, f300, p1k, f1k, runs, theta, plan_costs, cells)
    return out


def pairs(rows, rw_frows, rz_rows, cells=RV500):
    """[(row, F300 rung, F1000 rung)] of every end state and finish seed this round solved: the rv rows' F300 is RW's
    (seed 1) or RZ's finish row's (seeds 2 and 3), the rz rows' is RZ's plan row's (finish seed 1)."""
    p = str(PRIMARY)
    rw = {(r["cell"], r["arm"]): r["rungs"][p] for r in rw_frows}
    zf = {(r["cell"], r["arm"]): r["f300"] for r in rz_rows if r["type"] == "finish"}
    zp = {(r["cell"], r["arm"], r["seed"]): r["f300"][str(FINISH_SEEDS[0])] for r in rz_rows if r["type"] == "plan"}
    out = []
    for r in rows:
        if r["cell"] not in cells:
            continue
        c, a = r["cell"], r["arm"]
        if r["type"] == "rv":
            y = rw[(c, a)] if r["seed"] == FINISH_SEEDS[0] else zf[(c, a)][str(r["seed"])]
        else:
            y = zp[(c, a, r["plan_seed"])]
        out.append((r, y, r["f1000"]))
    return out


def readings(rows, rw_frows, rz_rows, p300, f300, p1k, f1k, runs, theta, plan_costs, cells=RV500):
    """Not gates: F1000 against F300 on every state and seed (the gain, the states it moved, the states whose F1000 kept
    F300's solution, the walls); the draws; the best-of-k curve at det 1000 (each arm at its own plan cost, RZ's); K* for
    more cells; the rows' time and memory."""
    ps = pairs(rows, rw_frows, rz_rows, cells)
    gain = [z["routed"] - y["routed"] for _, y, z in ps]
    out = {"pairs": dict(n=len(ps), up=sum(g > 0 for g in gain), same=sum(g == 0 for g in gain),
                         down=sum(g < 0 for g in gain), gain=sum(gain), gain_max=max(gain), gain_min=min(gain),
                         same_sol=sum(digest(z["sol"]) == digest(y["sol"]) for _, y, z in ps),
                         down_rows=sorted([r["type"], r["cell"], r["arm"], r["seed"], r["plan_seed"]]
                                          for (r, y, z) in ps if z["routed"] < y["routed"]),
                         by_cell={c: dict(n=sum(r["cell"] == c for r, _, _ in ps),
                                          gain=sum(z["routed"] - y["routed"] for r, y, z in ps if r["cell"] == c),
                                          up=sum(z["routed"] > y["routed"] for r, y, z in ps if r["cell"] == c))
                                  for c in cells},
                         by_kind={k: dict(n=sum(r["type"] == k for r, _, _ in ps),
                                          gain=sum(z["routed"] - y["routed"] for r, y, z in ps if r["type"] == k))
                                  for k in ("rv", "rz")},
                         wall_ratio=sorted(z["wall"] / y["wall"] for _, y, z in ps if y["wall"] > 0),
                         status=dict(Counter(z["status"] for _, _, z in ps)),
                         status300=dict(Counter(y["status"] for _, y, _ in ps)))}
    wr = out["pairs"]["wall_ratio"]
    out["pairs"]["wall_ratio_median"] = float(np.median(wr)) if wr else None
    out["draws"] = {c: {a: {str(x): dict(plan=(p.get((c, a)) if a in NOISE else None), finish=f[(c, a)])
                            for x, p, f in ((PRIMARY, p300, f300), (FINAL, p1k, f1k))} for a in ROWS} for c in cells}
    curve = {}
    for a in NOISE:
        cv = {}
        for k in range(1, len(PLAN_SEEDS[a]) + 1):
            x = sum(N.best_of(list(p1k[(c, a)].values()), k) for c in cells)
            cv[str(k)] = dict(runs=x, cost=k * (plan_costs[a] + len(cells) * FINAL))
        curve[a] = cv
    out["best_of"] = curve
    s = {c: N.sd(p1k[(c, "L/X100")].values()) for c in cells}
    s_rms = math.sqrt(float(np.mean([s[c] ** 2 for c in cells])))
    r_bar = float(np.mean([runs[c] for c in cells]))
    out["cells_needed"] = dict(s_rms=s_rms, theta_cell=TH * r_bar,
                               K={str(m): N.k_star(math.sqrt(m) * s_rms, TH * m * r_bar) for m in KS_CELLS},
                               single_cells=next(m for m in range(1, 10 ** 6)
                                                 if N.k_star(math.sqrt(m) * s_rms, TH * m * r_bar) == 1))
    out["time"] = {k: dict(rows=sum(r["type"] == k for r in rows), task_s=sum(r["task_s"] for r in rows if r["type"] == k),
                           task_s_max=max((r["task_s"] for r in rows if r["type"] == k), default=0),
                           finish_s=sum(r["finish_s"] for r in rows if r["type"] == k),
                           peak_mb_max=max(((r.get("peak_mb") or 0) for r in rows if r["type"] == k), default=0),
                           peak_mb_cell={c: max(((r.get("peak_mb") or 0) for r in rows if r["type"] == k
                                                 and r["cell"] == c), default=0) for c in cells})
                   for k in ("rv", "rz")}
    return out


# ---------------------------------------------------------------- the run
def run_tasks(out, xs, workers=ARM_WORKERS, limit_s=LIMIT_S, cells=CELLS, source="rv", final=FINAL, proto=PROTO,
              task_fn=None, pool=None, poll=2., max_heavy=MAX_HEAVY):
    """Every task in one pool of `workers` processes (at most max_heavy of HEAVY_CELL's in flight); each row's guards
    as it ends. task_fn and pool are the tests' (a pool with apply_async, terminate and the context manager)."""
    if max_heavy < 1:
        raise ValueError("at least one heavy task must be allowed in flight")
    task_fn = task_fn or _task
    t0 = time.perf_counter()
    queue = tasks(cells, proto)
    total = len(queue)
    rows, inflight = [], {}
    with (pool or mp.get_context("spawn").Pool(workers, maxtasksperchild=1)) as pool:
        while queue or inflight:
            while queue and len(inflight) < workers:
                t = next_task(queue, inflight, max_heavy)
                if t is None:
                    break
                inflight[pool.apply_async(task_fn, (t, xs[t], source, final))] = t
            for h in [h for h in inflight if h.ready()]:
                t = inflight.pop(h)
                try:
                    r = h.get()
                    rows.append(r)
                    check_row(r, xs, final, proto, task=t)
                except BaseException:
                    R.write(out / "rows.partial.json", rows)
                    pool.terminate()
                    raise
                y = r["f1000"]
                print(f"ROW {r['type']} {r['cell']} {r['arm']} seed {r['seed']} plan {r['plan_seed']}: "
                      f"state {r['state_runs']} F3 {r['f3']['routed']} F{final} {y['routed']}/{y['status'][0]} "
                      f"wall {y['wall']:.0f}s task {r['task_s']:.0f}s peak {r['peak_mb']} MB ({len(rows)}/{total}) "
                      f"elapsed={time.perf_counter() - t0:.0f}s", flush=True)
            if (queue or inflight) and time.perf_counter() - t0 > limit_s:
                R.write(out / "rows.partial.json", rows)
                pool.terminate()
                raise RuntimeError(f"S3: the run passed {limit_s / 3600:.0f} h with {len(queue) + len(inflight)} "
                                   f"tasks left")
            time.sleep(poll)
    order = {key(t): i for i, t in enumerate(tasks(cells, proto))}
    rows.sort(key=lambda r: order[key(r)])
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/sa-finish1000")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    if any(v[0] is None for v in PROTO.values()):
        raise RuntimeError("the prototype's values are not set")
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
        rv_rows, oc_rows = read(RV_OUT / "rows.json"), read(RV_OUT / "rows.oracle.json")
        rw_frows, vis = read(RW_OUT / "finish.json"), read(RV_OUT / "visible.json")
        rz_rows, rz_gate = read(RZ_OUT / "rows.json"), read(RZ_OUT / "gate.json")
        xs = sources(rv_rows, oc_rows, rw_frows, rz_rows)
        t = time.perf_counter()
        rows = run_tasks(out, xs)
        status["stages"]["tasks_s"] = time.perf_counter() - t
        R.write(out / "rows.json", rows)
        status["guards"]["rows"] = check_rows(rows, xs)
        print("ROWS DONE " + json.dumps(status["guards"]["rows"]), flush=True)
        g = gate(rows, rw_frows, rz_rows, rz_gate, vis)
        g["guards"] = status["guards"]
        R.write(out / "gate.json", g)
        print("GATE DONE", g["decision"], g["finish"], g["room"], json.dumps(g["checks"]), flush=True)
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
