"""RY: a planning policy's first gate at 500 runs, one cell left out (docs/orders/ry-policy500-order.md).

RX found the oracle +18 runs over the best of RV's six non-learned planners per cell (Best6) at F300 on the three open
500-run cells (RV500), all of it structure. This driver asks whether a planning policy searched on two of the cells
lifts X100 on the third. The policy (rl/gen_pprice.py) adds theta . phi(c) to X100's price of an unmade candidate,
which picks among X100's plans of equal runs; theta is searched by one antithetic ES generation:
  A     ARM_WORKERS processes over the 16 samples (+-SIGMA d_i) on the three cells and the guard row t0 on GUARD_CELL.
        A task runs X100 with theta in RV's environment (rl_scale500.env_of) on RV's L table (sha256-checked), the
        environment's finish (det 3, the row's own) and the F300 finish on the same end state (env.final_det = 300:
        one CP-SAT worker, seed 1, the state's solution as hint; RW's finish).
  B     per fold (the left-out cell h; the other two train): F_h(name) = the sum of the F300 runs on the training
        cells; es_step on F_h gives theta1(h), whose task runs on the three cells (a theta two folds share runs once).
        A fold's B tasks go first in the queue as soon as its training cells' A rows are in.
  pick  per fold the argmax of F_h over t0 (RV's L/X100, RW's F300), theta1(h) and the 16 samples, ties in that
        order; P'(h) is the pick's F300 on h. The pick reads the training cells' values only.
  gate  D = sum(P' - Best6'), Dx = sum(P' - X100') at F300 with RW's six L arms; the decision row (policy / lifts /
        none) and the readings.
Guards on each row as it ends: legal, in budget, no repeat, RV's start, a capped plan within the budget left, a second
stage keeps the runs, the cost is the calls', the theta is the name's; F3 is the row's own finish; F300 is legal and at
least the state; t0 on GUARD_CELL is RV's L/X100 row and RW's F3 and F300. The policy reads RV's learned table and
public state only (N-6's real information boundary); nothing reads the u1 truth.
"""
import argparse
from collections import Counter
import json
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
import gen_pprice as Y

S = F.S
E, R, RS, T, U, V = S.E, S.R, S.RS, S.T, S.U, S.V

RV_OUT = F.RV_OUT
RV_FILES = F.RV_FILES + tuple(f"q/{c}.npz" for c in S.RV500)
RW_OUT = ROOT / "build/rw-finish500"
RW_FILES = ("finish.json", "gate.json", "run.json", "inputs.json")
RX_OUT = ROOT / "build/rx-info500"
RT_OUT = U.RT_OUT                                              # RT's L tables of RU's 250-run cells (the smoke)
RV500 = S.RV500
CELLS = ("f3-n500-s9", "f5-n500-s9", "f1-n500-s9")             # RV's longest L/X100 tasks first
assert sorted(CELLS) == sorted(RV500)
GUARD_CELL = "f1-n500-s9"                                      # the cell whose L/X100 row is re-run as t0
SKELETON = "L/X100"
L_ARMS = S.ARMS                                                # RV's six arms (RW's rows)
BASE_DET, PRIMARY = F.BASE_DET, F.PRIMARY                      # 3 (the row's own finish), 300 (the decision's)
ARM_WORKERS = 4
LIMIT_S = 30 * 3600                                            # S3
TH = S.TH
FOUND = S.FOUND
STATUSES = F.STATUSES
PRESERVE = F.PRESERVE + (RW_OUT, RX_OUT)
ENVS = {"rv": S.env_of, "ru": RS.env_of}                       # RV's 500-run cells; RU's 250-run cells (the smoke)
Q_DIRS = {"rv": RV_OUT, "ru": RT_OUT}
DIFFS = {"D": ("P", "Best6"), "Dx": ("P", SKELETON), "Ceil": ("Ceil", "Best6"), "OC-P": ("OC", "P"),
         "Ceil-X": ("Ceil", SKELETON)}
COLS = L_ARMS + ("OC", "ALL*", "Best6", "P", "Ceil")


def read(path):
    return RS.read(path)


def rel(p):
    return S.rel(p)


def pin_paths():
    files = S.pin_paths() + [RV_OUT / n for n in RV_FILES] + [RW_OUT / n for n in RW_FILES]
    files += [ROOT / "scripts/rl_finish500.py", ROOT / "scripts/rl_policy500.py", ROOT / "rl/gen_pprice.py"]
    return list(dict.fromkeys(files))


def pins():
    return {rel(p): R.sha(p) for p in pin_paths()}


def folds(cells=RV500):
    """{left-out cell: its training cells (the other two, in RV500's order)}."""
    return {h: tuple(c for c in cells if c != h) for h in cells}


def tasks_a(cells=CELLS, guard=GUARD_CELL):
    """(cell, name, theta): the guard row t0 first, then the 16 samples of the first two cells in turns (f5's tasks
    peak at 12-13 GB: about two of them in flight, not four) and the last cell's 16."""
    head, tail = cells[:2], cells[2:]
    return ([(guard, Y.ZERO, Y.theta_of(Y.ZERO))] + [(c, n, Y.theta_of(n)) for n in Y.SAMPLES for c in head]
            + [(c, n, Y.theta_of(n)) for c in tail for n in Y.SAMPLES])


def es_name(h):
    return f"es:{h}"


# ---------------------------------------------------------------- worker
def _task(task, q_info, source="rv", final=PRIMARY):
    try:
        return _task_body(task, q_info, source, final)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {task[:2]}: {e}") from None


def rung(d, fin, info):
    return dict(det=d, routed=len(fin.sol), status=info["status"], solver_routed=info["routed"], bound=info["bound"],
                wall=info["wall"], total_s=info["total_s"], legalized=info["legalized"],
                sol=[int(c) for c in fin.sol])


def _task_body(task, q_info, source="rv", final=PRIMARY):
    cell, name, theta = task
    t0 = time.perf_counter()
    env = ENVS[source](cell)
    if env.final_det != BASE_DET:
        raise RuntimeError(f"the environment's finish is not det {BASE_DET} on {cell}")
    meta = E.D.N3.Meta(env.dc)
    qtab = T.read_q(Q_DIRS[source] / "q" / f"{cell}.npz", q_info["sha256"])
    env.work = Counter()
    t = time.perf_counter()
    st, path = Y.plan_run(env, meta, qtab, theta)
    plan_s = time.perf_counter() - t
    fin3, info3 = env.finish(st)
    row = dict(R.summary(env, st, fin3, info3, time.perf_counter() - t), type="policy", cell=cell, name=name,
               theta=[float(v) for v in theta])
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    row["path"] = path
    row["cost"] = Y.cost(path)
    row["plan_s"] = plan_s
    row["state_runs"] = len(st.sol)
    row["visible_n"] = len(env.visible(st))
    rungs = {str(BASE_DET): rung(BASE_DET, fin3, info3)}
    env.final_det = float(final)
    fin, info = env.finish(st)
    rungs[str(final)] = rung(final, fin, info)
    env.final_det = float(BASE_DET)
    row["rungs"] = rungs
    row["task_s"] = time.perf_counter() - t0
    row["peak_mb"] = S.peak_mb()
    return row


# ---------------------------------------------------------------- guards
def check_row(r, rv_rows, rw_frows, final=PRIMARY, guard=GUARD_CELL):
    """The guards of one row; raises on the first failure and returns what each guard covered."""
    n = Counter()
    c, a = r["cell"], r["name"]
    rv = {(x["cell"], x["arm"]): x for x in rv_rows}
    rw = {(x["cell"], x["arm"]): x for x in rw_frows}
    if not RS.mechanical_ok(r):
        raise RuntimeError(f"an illegal or over-budget {a} row on {c}")
    n["mechanical"] += 1
    if r["start_ids"] != rv[(c, "L/base")]["start_ids"]:
        raise RuntimeError(f"{a} does not share RV's start on {c}")
    n["start"] += 1
    if set(r["refusal_hist"]) - {FOUND}:
        raise RuntimeError(f"an unknown refusal on {c}")
    if not a.startswith("es:") and list(r["theta"]) != list(Y.theta_of(a)):
        raise RuntimeError(f"{a}'s theta is not its name's on {c}")
    for x in r["path"]:
        if x["used"] > x["left"]:
            raise RuntimeError(f"a capped plan used more than the budget left on {c}")
        n["capped_plans"] += 1
        if x["status2"] is not None and x["used2"] is not None and x["master"] < x["runs1"]:
            raise RuntimeError(f"a second stage routed fewer runs than its first on {c}")
        n["second_stage"] += x["status2"] is not None
    if r["cost"] != Y.cost(r["path"]):
        raise RuntimeError(f"{a}'s cost is not its calls' on {c}")
    if sorted(r["rungs"]) != sorted([str(BASE_DET), str(final)]):
        raise RuntimeError(f"a rung is missing on {c} {a}")
    own = r["rungs"][str(BASE_DET)]
    if own["sol"] != r["sol"] or own["routed"] != r["routed"]:
        raise RuntimeError(f"F{BASE_DET} is not {a}'s own finish on {c}")
    for k, y in r["rungs"].items():
        if y["legalized"] or y["status"] not in STATUSES:
            raise RuntimeError(f"an illegal finish at det {k} on {c} {a}")
        if y["routed"] < r["state_runs"]:
            raise RuntimeError(f"a finish routed fewer runs than its state at det {k} on {c} {a}")
        n["finishes"] += 1
    if a == Y.ZERO:
        if c != guard:
            raise RuntimeError(f"t0 runs on {guard} only, not on {c}")
        ref = rv[(c, SKELETON)]
        if not RS.same_run(r, ref):
            raise RuntimeError(f"t0 does not reproduce RV's {SKELETON} row on {c}")
        n["same_rv"] += 1
        for k, y in r["rungs"].items():
            z = rw[(c, SKELETON)]["rungs"][k]
            if y["sol"] != z["sol"] or y["routed"] != z["routed"]:
                raise RuntimeError(f"t0's F{k} is not RW's {SKELETON} on {c}")
        n["same_rw"] += 1
    return n


def check_rows(rows, rv_rows, rw_frows, plan, cells=RV500, guard=GUARD_CELL, final=PRIMARY):
    """Every row's guards and the set of rows (A's 49 and B's per distinct theta1); raises on the first failure."""
    n = Counter()
    want = {(t[0], t[1]) for t in tasks_a(cells, guard)}
    for h, x in plan.items():
        if x["run"]:
            want |= {(c, x["name"]) for c in cells}
    got = Counter((r["cell"], r["name"]) for r in rows)
    if set(got) != want or set(got.values()) != {1}:
        raise RuntimeError("a row is missing or repeated")
    for r in rows:
        n.update(check_row(r, rv_rows, rw_frows, final, guard))
        if r["name"].startswith("es:"):
            th = next(x["theta"] for x in plan.values() if x["name"] == r["name"])
            if list(r["theta"]) != list(th):
                raise RuntimeError(f"{r['name']}'s theta is not the ES step's on {r['cell']}")
            n["es_rows"] += 1
    n["rows"] = len(rows)
    return dict(n)


# ---------------------------------------------------------------- the search
def value_table(rows, rw_frows, d=PRIMARY):
    """val[(cell, name)] at rung d: this round's rows, and t0 as RW's L/X100 on every cell."""
    val = {(r["cell"], Y.ZERO): r["rungs"][str(d)]["routed"] for r in rw_frows if r["arm"] == SKELETON}
    for r in rows:
        if r["name"] != Y.ZERO:
            val[(r["cell"], r["name"])] = r["rungs"][str(d)]["routed"]
    return val


def fitness(val, train, names):
    """F(name) = the sum over the training cells (only those are read)."""
    return {n: sum(val[(c, n)] for c in train) for n in names}


def es_plan(val, cells=RV500, done=None, prior=None):
    """{h: dict(train, theta, name, run, fit)} for every fold not in prior whose training cells' samples are all in val
    (done: the cells whose A rows are in; None: every cell). A theta1 equal to a planned fold's (prior's, then the
    folds before it in RV500's order) reuses its rows; a zero theta1 is t0 and runs nothing."""
    prior = prior or {}
    out, seen = {}, {tuple(x["theta"]): x["name"] for x in prior.values() if x["run"]}
    for h, train in folds(cells).items():
        if h in prior or (done is not None and not set(train) <= set(done)):
            continue
        fit = fitness(val, train, Y.SAMPLES)
        th = Y.es_step(fit)
        key = tuple(th)
        if not any(th):
            out[h] = dict(train=list(train), theta=list(th), name=Y.ZERO, run=False, fit=fit)
        elif key in seen:
            out[h] = dict(train=list(train), theta=list(th), name=seen[key], run=False, fit=fit)
        else:
            seen[key] = es_name(h)
            out[h] = dict(train=list(train), theta=list(th), name=es_name(h), run=True, fit=fit)
    return out


def pick(val, train, es):
    """The argmax of F over t0, the fold's ES step and the 16 samples (ties in that order), reading the training cells only:
    (name, F)."""
    names = [Y.ZERO] + ([es] if es != Y.ZERO else []) + list(Y.SAMPLES)
    fit = fitness(val, train, names)
    best = max(fit.values())
    return next(n for n in names if fit[n] == best), fit


def search(rows, rw_frows, plan, cells=RV500, d=PRIMARY):
    """{h: the fold's pick and its values} at rung d (the ES step is F300's at every rung)."""
    val = value_table(rows, rw_frows, d)
    out = {}
    for h, train in folds(cells).items():
        es = plan[h]["name"]
        name, fit = pick(val, train, es)
        out[h] = dict(train=list(train), es=es, es_theta=plan[h]["theta"], pick=name,
                      theta=list(Y.theta_of(name)) if not name.startswith("es:") else plan[h]["theta"],
                      F=fit, train_gain=fit[name] - fit[Y.ZERO], heldout=val[(h, name)],
                      heldout_t0=val[(h, Y.ZERO)])
    return out


# ---------------------------------------------------------------- gate
def values(rows, rw_frows, ceils, plan, d=PRIMARY, cells=RV500):
    """by[(cell, column)] at rung d: RW's six L arms and OC, ALL*, Best6, the policy's P' and the class ceiling."""
    by = {}
    for r in rw_frows:
        by[(r["cell"], r["arm"])] = r["rungs"][str(d)]["routed"]
    val = value_table(rows, rw_frows, d)
    picks = search(rows, rw_frows, plan, cells, d)
    for c in cells:
        by[(c, "ALL*")] = ceils[c]["ALL"]
        by[(c, "Best6")] = max(by[(c, a)] for a in L_ARMS)
        by[(c, "P")] = picks[c]["heldout"]
        by[(c, "Ceil")] = max(v for (x, _), v in val.items() if x == c)
    return by, picks, val


def decide(dd):
    pol = dd["D"]["rel"] >= TH and dd["D"]["lower"] > 0
    lifts = dd["Dx"]["rel"] >= TH and dd["Dx"]["lower"] > 0
    return ("policy" if pol else "lifts" if lifts else "none"), {"policy": pol, "lifts": lifts}


def gate(rows, rw_frows, ceils, plan, oc_rows, rv_rows, cells=RV500, rungs=(BASE_DET, PRIMARY), primary=PRIMARY):
    runs = {r["cell"]: r["runs"] for r in rw_frows}
    out_r = {}
    for d in rungs:
        by, picks, val = values(rows, rw_frows, ceils, plan, d, cells)
        dd = T._diffs(by, runs, cells, DIFFS)
        row, checks = decide(dd)
        out_r[str(d)] = dict(runs=sum(runs[c] for c in cells), sums={a: sum(by[(c, a)] for c in cells) for a in COLS},
                             diffs=dd, decision=row, checks=checks,
                             cells={c: {a: by[(c, a)] for a in COLS} for c in cells}, folds=picks,
                             table={c: {n: v for (x, n), v in sorted(val.items()) if x == c} for c in cells})
    p = out_r[str(primary)]
    out = {"threshold": TH, "primary": primary, "decision": p["decision"], "checks": p["checks"],
           "sets": {"RV500": {k: p[k] for k in ("runs", "sums", "diffs")}}, "cells": p["cells"], "folds": p["folds"],
           "es": plan, "rungs": out_r}
    out["readings"] = readings(rows, rw_frows, oc_rows, rv_rows, p, cells)
    return out


def ranks(v):
    """Average ranks (1 = the smallest) of a list."""
    order = sorted(range(len(v)), key=lambda i: v[i])
    rk = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for m in range(i, j + 1):
            rk[order[m]] = (i + j) / 2 + 1
        i = j + 1
    return rk


def spearman(a, b):
    ra, rb = np.asarray(ranks(a)), np.asarray(ranks(b))
    sa, sb = ra.std(), rb.std()
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb)) if sa > 0 and sb > 0 else None


def readings(rows, rw_frows, oc_rows, rv_rows, p, cells):
    """Not gates: the samples' spread per cell, the agreement of the cells' orders over the 17 shared policies, the made
    sets' overlap with t0's (RV's L/X100) and OC's, the made candidates the F300 solution uses, the master's statistics
    and the rows' wall and memory."""
    table = p["table"]
    shared = [Y.ZERO] + list(Y.SAMPLES)
    spread = {c: dict(min=min(table[c][n] for n in shared), max=max(table[c][n] for n in shared),
                      t0=table[c][Y.ZERO], above_t0=sum(table[c][n] > table[c][Y.ZERO] for n in Y.SAMPLES),
                      below_t0=sum(table[c][n] < table[c][Y.ZERO] for n in Y.SAMPLES)) for c in cells}
    agree = {f"{a} {b}": spearman([table[a][n] for n in shared], [table[b][n] for n in shared])
             for i, a in enumerate(cells) for b in cells[i + 1:]}
    t0_made = {r["cell"]: set(r["attempts"]) for r in rv_rows if r["arm"] == SKELETON}
    oc_made = {r["cell"]: set(r["attempts"]) for r in oc_rows}
    over = {}
    for r in rows:
        made = set(r["attempts"])
        over[f"{r['cell']} {r['name']}"] = dict(made=len(made), with_t0=len(made & t0_made[r["cell"]]),
                                               with_oc=len(made & oc_made[r["cell"]]),
                                               used300=len(made & set(r["rungs"][str(PRIMARY)]["sol"])),
                                               f300=r["rungs"][str(PRIMARY)]["routed"], cost=r["cost"],
                                               calls=len(r["path"]), plan_s=r["plan_s"], task_s=r["task_s"],
                                               peak_mb=r["peak_mb"])
    calls = [x for r in rows for x in r["path"]]
    master = dict(calls=len(calls), status=dict(Counter(x["master_status"] for x in calls)),
                  status2=dict(Counter(x["status2"] for x in calls if x["status2"] is not None)),
                  clamped=sum(x.get("clamped", 0) for x in calls), master_s=sum(x["master_s"] for x in calls),
                  feat_s=sum(x.get("feat_s", 0) for x in calls), cost=sum(r["cost"] for r in rows),
                  task_s=sum(r["task_s"] for r in rows), task_s_max=max(r["task_s"] for r in rows),
                  peak_mb_max=max((r.get("peak_mb") or 0) for r in rows),
                  f300_wall=sum(r["rungs"][str(PRIMARY)]["wall"] for r in rows),
                  f300_status=dict(Counter(r["rungs"][str(PRIMARY)]["status"] for r in rows)))
    return dict(spread=spread, agree=agree, overlap=over, master=master)


# ---------------------------------------------------------------- the run
def run_tasks(out, q_infos, rv_rows, rw_frows, workers=ARM_WORKERS, limit_s=LIMIT_S, cells=CELLS, guard=GUARD_CELL,
              source="rv", final=PRIMARY, task_fn=None, pool=None, poll=2.):
    """A and B in one pool of `workers` processes (at most `workers` tasks in flight); a fold's B tasks jump the queue
    when its training cells' A rows are in. Returns (rows, plan). task_fn and pool are the tests' (a pool with
    apply_async, terminate and the context manager)."""
    task_fn = task_fn or _task
    t0 = time.perf_counter()
    queue = tasks_a(cells, guard)
    total = len(queue)
    rows, plan, inflight = [], {}, {}
    done_a = Counter()
    rv500 = tuple(sorted(cells, key=RV500.index)) if set(cells) <= set(RV500) else tuple(cells)
    with (pool or mp.get_context("spawn").Pool(workers, maxtasksperchild=1)) as pool:
        while queue or inflight:
            while queue and len(inflight) < workers:
                t = queue.pop(0)
                inflight[pool.apply_async(task_fn, (t, q_infos[t[0]], source, final))] = t
            for h in [h for h in inflight if h.ready()]:
                t = inflight.pop(h)
                try:
                    r = h.get()
                except BaseException:
                    R.write(out / "rows.partial.json", rows)
                    pool.terminate()
                    raise
                rows.append(r)
                try:
                    check_row(r, rv_rows, rw_frows, final, guard)
                except RuntimeError:
                    R.write(out / "rows.partial.json", rows)
                    pool.terminate()
                    raise
                if r["name"] in Y.SAMPLES:
                    done_a[r["cell"]] += 1
                print(f"ROW {r['cell']} {r['name']} theta {[round(v, 3) for v in r['theta']]}: "
                      f"F3 {r['rungs'][str(BASE_DET)]['routed']} F{final} {r['rungs'][str(final)]['routed']}/"
                      f"{r['rungs'][str(final)]['status'][0]} attempts {len(r['attempts'])}/{r['budget']} "
                      f"calls {len(r['path'])} cost {r['cost']:.0f} plan {r['plan_s']:.0f}s task {r['task_s']:.0f}s "
                      f"peak {r['peak_mb']} MB ({len(rows)}/{total}) elapsed={time.perf_counter() - t0:.0f}s",
                      flush=True)
                full = [c for c in rv500 if done_a[c] == len(Y.SAMPLES)]
                new = es_plan(value_table(rows, rw_frows, final), rv500, full, plan)
                b = []
                for h, x in new.items():
                    plan[h] = x
                    print(f"ES {h}: train {x['train']} theta1 {[round(v, 3) for v in x['theta']]} -> {x['name']}"
                          f"{' (runs)' if x['run'] else ''}", flush=True)
                    if x["run"]:
                        b += [(c, x["name"], tuple(x["theta"])) for c in x["train"] + [h]]
                queue[:0] = b
                total += len(b)
            if (queue or inflight) and time.perf_counter() - t0 > limit_s:
                R.write(out / "rows.partial.json", rows)
                pool.terminate()
                raise RuntimeError(f"S3: the run passed {limit_s / 3600:.0f} h with {len(queue) + len(inflight)} "
                                   f"tasks left")
            time.sleep(poll)
    if set(plan) != set(rv500):
        raise RuntimeError("a fold has no ES step")
    order = {t[:2]: i for i, t in enumerate(tasks_a(cells, guard))}
    rows.sort(key=lambda r: (order.get((r["cell"], r["name"]), len(order)), r["name"], RV500.index(r["cell"])
                             if r["cell"] in RV500 else 0))
    return rows, plan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/ry-policy500")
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
        oc_rows, ceils, q_infos = read(RV_OUT / "rows.oracle.json"), read(RV_OUT / "ceiling.json"), read(RV_OUT / "q.json")
        t = time.perf_counter()
        rows, plan = run_tasks(out, q_infos, rv_rows, rw_frows)
        status["stages"]["tasks_s"] = time.perf_counter() - t
        R.write(out / "rows.json", rows)
        R.write(out / "es.json", plan)
        status["guards"]["rows"] = check_rows(rows, rv_rows, rw_frows, plan)
        print("ROWS DONE " + json.dumps(status["guards"]["rows"]), flush=True)
        g = gate(rows, rw_frows, ceils, plan, oc_rows, rv_rows)
        g["guards"] = status["guards"]
        R.write(out / "gate.json", g)
        print("GATE DONE", g["decision"], json.dumps(g["checks"]), flush=True)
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
