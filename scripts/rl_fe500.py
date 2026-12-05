"""SE: L/X100fe at plan seeds 3 and 4 on the three open 500-run cells (docs/orders/se-fe500-order.md).

SC (docs/orders/sc-fill500-order.md §10) put a public fill estimate on RV's L table. Its public arm without h, L/X100fe,
routed 1,027.50 runs over master seeds 1 and 2 (F300 at finish seed 1) on RV500, 11.50 under OC_mu: below theta =
14.79, on two seeds. SC §10.10's first candidate, which the user took, reads the same arm at master seeds 3 and 4 and
asks whether the oracle's room over it holds theta.
  tasks  L/X100fe at master seeds 3 and 4 on the three cells (six rows) with SC's worker (rl_fill500._task: RV's
         environment and L table, gen_pfill.plan_run in Z.seeded(seed), F3 and F300 at finish seed 1), after one guard
         row: SC's L/X100fe at seed 1 on GUARD (its attempts, solution, plans, F3, F300 and reads); the heavy cell's
         rows go first among the new ones.
  gate   D-room, Rfe@4 = sum_c (OC_mu - mu@4(L/X100fe)): room-holds with 1 % and a positive lower bound (RZ's room
         rule), room-thin otherwise. mu@4 is the mean of SC's draws at seeds 1 and 2 and this round's at 3 and 4; OC_mu,
         Best7_mu, Best9_mu, L/X100's mu and ALL* are SC's gate's cells (SC checked its means against RZ's and SB's),
         and SC's rows must give SC's L/X100fe means, RW's runs SC's theta and the Best7 cells SC's bar. The readings.
Guards on each row as it ends: one of the tasks; SC's row guards (rl_fill500.check_plan without SC's guard rows or
prototype, on a copy at SC's seed 1: its task check knows SC's seeds only, and no other guard of it reads the seed):
legal, in budget, no repeat, RV's start, no other refusal, a capped plan within the budget left, a second stage keeps
the runs, the cost is the calls', F3 the row's own finish, every finish legal and at least the state, f's hints without
h, a first plan that made nothing ends the row at the start, the estimate's reads and no truth, no TA lookups; the guard
row is SC's row. Across the rows once all have ended: one row per task, and the first master of every new row has RZ's
L/X100's clauses at its seed unless it made nothing. Nothing learns: the planner reads the L table and its public pool,
never the u1 truth.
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

import rl_fill500 as SC

R, RS, T = SC.R, SC.RS, SC.T
RV_OUT, RW_OUT, RX_OUT, RZ_OUT, SB_OUT = SC.RV_OUT, SC.RW_OUT, SC.RX_OUT, SC.RZ_OUT, SC.SB_OUT
SC_OUT = ROOT / "build/sc-fill500"
SC_FILES = ("rows.json", "gate.json", "run.json", "inputs.json")
SC_HEAD = "d70ec86"                                            # SC's order and driver: the head of SC's run.json
RV500, CELLS = SC.RV500, SC.CELLS                              # CELLS: f1, f5, f3
HEAVY_CELL, MAX_HEAVY = SC.HEAVY_CELL, SC.MAX_HEAVY            # f5: SC's L/X100fe there peaked at 10.6 GB
ARM = "L/X100fe"
OLD_SEEDS, SEEDS = SC.SEEDS, (3, 4)                            # SC's master seeds of ARM, this round's
GUARD = "f3-n500-s9"                                           # SC's shortest L/X100fe task (seed 1, 1,319 s)
GUARDS = (("plan", GUARD, ARM, 1),)
FINISH_SEED, BASE_DET, PRIMARY = SC.FINISH_SEED, SC.BASE_DET, SC.PRIMARY
WORKERS = 6
LIMIT_S = 4 * 3600                                             # S3: twice the upper estimate
TH = SC.TH
PRESERVE = SC.PRESERVE + (SC_OUT,)
SC_COLS = ("L/X100", "Best7", "Best9", "OC", "ALL*", ARM)       # SC's gate's cells (ARM: seeds 1 and 2)
TWO, FOUR = ARM + "@34", ARM + "@4"                            # seeds 3 and 4, seeds 1-4
COLS = SC_COLS + (TWO, FOUR, "Best8")
DIFFS = {"Rfe@4": ("OC", FOUR)}
READ_DIFFS = {"Rfe@2": ("OC", ARM), "Rfe34": ("OC", TWO), "D34": (TWO, ARM), "Db_fe@4": (FOUR, "Best7"),
              "Dfe@4": (FOUR, "L/X100"), "Rr7": ("OC", "Best7"), "Rr8": ("OC", "Best8"),
              "Best8-Best7": ("Best8", "Best7")}


def read(path):
    return SC.read(path)


def rel(p):
    return SC.rel(p)


def pin_paths():
    files = SC.pin_paths() + [SC_OUT / n for n in SC_FILES] + [ROOT / "scripts/rl_fe500.py"]
    return list(dict.fromkeys(files))


def pins():
    return {rel(p): R.sha(p) for p in pin_paths()}


def key(t):
    return SC.key(t)


def heavy(t):
    return t[1] == HEAVY_CELL


def tasks(cells=CELLS, guards=GUARDS):
    """("plan", cell, ARM, seed): the guard row, then the new rows (the seeds in turn, the cells in CELLS's order), the
    heavy cell's first."""
    rest = [("plan", c, ARM, s) for s in SEEDS for c in cells]
    out = [t for t in guards if t[1] in cells] + [t for t in rest if heavy(t)] + [t for t in rest if not heavy(t)]
    return list(dict.fromkeys(out))


def next_task(queue, inflight, max_heavy=MAX_HEAVY):
    """Pops the first task of the queue that keeps at most max_heavy heavy tasks in flight; None if none does."""
    n = sum(heavy(t) for t in inflight.values())
    for i, t in enumerate(queue):
        if not heavy(t) or n < max_heavy:
            return queue.pop(i)
    return None


# ---------------------------------------------------------------- guards
def refs(rv_rows, rw_frows, rz_rows, rx_rows, sb_rows, sc_rows):
    """SC's refs (rl_fill500.refs: RV's, RW's, RZ's, RX's and SB's rows) and SC's rows by (cell, arm, seed)."""
    ref = SC.refs(rv_rows, rw_frows, rz_rows, rx_rows, sb_rows)
    ref["sc"] = {(x["cell"], x["arm"], x["seed"]): x for x in sc_rows}
    return ref


def check_plan(r, ref, guards=GUARDS):
    """The guards of a row (ref: refs()); raises on the first failure and returns what each guard covered."""
    k = key(r)
    _, c, a, s = k
    what = f"{a} seed {s} on {c}"
    if k not in tasks(RV500, guards):
        raise RuntimeError(f"no task is {what}")
    try:
        n = Counter(SC.check_plan(dict(r, seed=OLD_SEEDS[0]), ref, guards=(), proto={}, proto_first={}))
    except RuntimeError as e:
        raise RuntimeError(f"{e} (SC's guard on a copy at seed {OLD_SEEDS[0]}; the row is {what})") from None
    if k in guards:
        x = ref["sc"].get((c, a, s))
        if x is None:
            raise RuntimeError(f"no SC row for the guard {what}")
        if not RS.same_run(r, x) or r["routed"] != x["routed"]:
            raise RuntimeError(f"the guard row is not SC's row: {what}")
        if len(r["path"]) != len(x["path"]) or not all(SC.same_plan(p, q) for p, q in zip(r["path"], x["path"])):
            raise RuntimeError(f"the guard row's plans are not SC's: {what}")
        y, z = r["f300"][str(FINISH_SEED)], x["f300"][str(FINISH_SEED)]    # F3 is the row's own (SC's guard)
        if (y["sol"], y["routed"]) != (z["sol"], z["routed"]):
            raise RuntimeError(f"the guard row's F{PRIMARY} is not SC's: {what}")
        if (r["est_reads"], r["truth_reads"]) != (x["est_reads"], x["truth_reads"]):
            raise RuntimeError(f"the guard row's reads are not SC's: {what}")
        n["guards"] += 1
    return n


def check_across(rows, ref, cells=RV500, guards=GUARDS):
    """The first master's clauses of every new row are RZ's L/X100's at its seed (RZ has seeds 2-9) unless it made
    nothing (rl_fill500.clauses_ok). Raises on the first failure."""
    n = Counter()
    for r in rows:
        if key(r) in guards or r["cell"] not in cells:
            continue
        c, s = r["cell"], r["seed"]
        z = ref["rz"].get((c, "L/X100", s))
        if z is None or z["path"][0].get("clauses") is None:
            raise RuntimeError(f"no first plan of RZ's L/X100 at seed {s} on {c}")
        n[SC.clauses_ok(r["path"][0], z["path"][0]["clauses"],
                        f"{ARM}'s first master's clauses are not RZ's L/X100's at seed {s} on {c}")] += 1
    return dict(n)


def check_rows(rows, ref, cells=RV500, guards=GUARDS):
    """Every row's guards, the set of rows (one per task) and the guards across rows; raises on the first failure."""
    got = Counter(key(r) for r in rows)
    if set(got) != set(tasks(cells, guards)) or set(got.values()) != {1}:
        raise RuntimeError("a row is missing or repeated")
    n = Counter()
    for r in rows:
        n.update(check_plan(r, ref, guards))
        n[f"{r['table']}_rows"] += 1
    n.update(check_across(rows, ref, cells, guards))
    n["rows"] = len(rows)
    return dict(n)


# ---------------------------------------------------------------- the draws
def draws(rows, sc_rows, cells=RV500, guards=GUARDS):
    """{(cell, ARM): {seed: F300}}: SC's rows of ARM at SC's seeds and this round's new rows. The guard row gives SC's
    value (guarded) and is not read again."""
    plan = {(c, ARM): {} for c in cells}
    for x in sc_rows:
        if x["cell"] in cells and x["arm"] == ARM and x["seed"] in OLD_SEEDS:
            plan[(x["cell"], ARM)][x["seed"]] = x["f300"][str(FINISH_SEED)]["routed"]
    for r in rows:
        if r["cell"] in cells and key(r) not in guards:
            plan[(r["cell"], ARM)][r["seed"]] = r["f300"][str(FINISH_SEED)]["routed"]
    return {k: dict(sorted(v.items())) for k, v in plan.items()}


def seeds_of(plan, c, seeds):
    """ARM's draws on c at these seeds, in order; raises unless c has exactly SC's seeds and this round's."""
    got = plan.get((c, ARM), {})
    if sorted(got) != sorted(OLD_SEEDS + SEEDS):
        raise RuntimeError(f"{ARM} on {c} has seeds {sorted(got)}, not {sorted(OLD_SEEDS + SEEDS)}")
    return [got[s] for s in seeds]


def means(plan, sc_gate, cells=RV500):
    """by[(cell, column)]: SC's gate's cells for SC_COLS (ARM's must be the mean of SC's draws at seeds 1 and 2), ARM
    over seeds 3 and 4 (@34) and over seeds 1-4 (@4), and Best8 = max(Best7, ARM@4)."""
    by = {}
    for c in cells:
        for a in SC_COLS:
            by[(c, a)] = sc_gate["cells"][c][a]
        if float(np.mean(seeds_of(plan, c, OLD_SEEDS))) != by[(c, ARM)]:
            raise RuntimeError(f"SC's rows do not give SC's {ARM} on {c}")
        by[(c, TWO)] = float(np.mean(seeds_of(plan, c, SEEDS)))
        by[(c, FOUR)] = float(np.mean(seeds_of(plan, c, OLD_SEEDS + SEEDS)))
        by[(c, "Best8")] = max(by[(c, "Best7")], by[(c, FOUR)])
    return by


# ---------------------------------------------------------------- gate
def decide(d):
    one, low = d["Rfe@4"]["rel"] >= TH, d["Rfe@4"]["lower"] > 0
    return ("room-holds" if one and low else "room-thin"), {"room": one and low, "one_percent": one,
                                                            "lower_positive": low}


def gate(rows, sc_rows, sc_gate, rw_frows, ceils, cells=RV500, guards=GUARDS):
    runs = {r["cell"]: r["runs"] for r in rw_frows}
    theta = TH * sum(runs[c] for c in cells)
    if theta != sc_gate["theta"]:
        raise RuntimeError("RW's runs do not give SC's theta")
    plan = draws(rows, sc_rows, cells, guards)
    by = means(plan, sc_gate, cells)
    sums = {a: sum(by[(c, a)] for c in cells) for a in COLS}
    if sums["Best7"] + theta != sc_gate["bar"]:
        raise RuntimeError("SC's Best7 cells do not give SC's bar")
    d = T._diffs(by, runs, cells, DIFFS)
    dec, checks = decide(d)
    out = {"threshold": TH, "theta": theta, "primary": PRIMARY, "seeds": list(OLD_SEEDS + SEEDS), "decision": dec,
           "checks": checks, "diffs": d, "sums": sums, "bar7": sums["Best7"] + theta, "bar8": sums["Best8"] + theta,
           "cells": {c: {a: by[(c, a)] for a in COLS} for c in cells},
           "draws": {c: plan[(c, ARM)] for c in cells}}
    out["readings"] = readings(rows, plan, by, runs, ceils, cells)
    return out


def readings(rows, plan, by, runs, ceils, cells=RV500):
    """Not gates: the other differences; each row's masters (rl_fill500.masters_of); ARM's four draws per cell (sd,
    the means of seeds 1-2 and 3-4); the rows' reads, time and memory."""
    out = {"diffs": T._diffs(by, runs, cells, READ_DIFFS)}
    mine = [r for r in rows if r["cell"] in cells]
    out["masters"] = {f"{r['cell']} {r['arm']} {r['seed']}": SC.masters_of(r, ceils[r["cell"]]["ALL"],
                                                                            r["f300"][str(FINISH_SEED)]["routed"])
                      for r in mine}
    noise = {}
    for c in cells:
        v = seeds_of(plan, c, OLD_SEEDS + SEEDS)
        noise[c] = dict(draws=v, sd=float(np.std(v, ddof=1)), mean12=float(np.mean(v[:2])),
                        mean34=float(np.mean(v[2:])))
    out["noise"] = noise
    out["reads"] = dict(est=sum(r["est_reads"].get("est", 0) for r in mine),
                        truth=sum(r["truth_reads"].get("data", 0) for r in mine))
    out["time"] = dict(rows=len(mine), task_s=sum(r["task_s"] for r in mine),
                       task_s_max=max((r["task_s"] for r in mine), default=0),
                       peak_mb_max=max(((r.get("peak_mb") or 0) for r in mine), default=0),
                       f300_wall=sum(r["f300"][str(FINISH_SEED)]["wall"] for r in mine),
                       f300_status=dict(Counter(r["f300"][str(FINISH_SEED)]["status"] for r in mine)))
    return out


# ---------------------------------------------------------------- the run
def run_tasks(out, q_infos, ref, workers=WORKERS, limit_s=LIMIT_S, cells=CELLS, guards=GUARDS, source="rv",
              task_fn=None, pool=None, poll=2., max_heavy=MAX_HEAVY):
    """Every task in one pool of `workers` processes (at most max_heavy of HEAVY_CELL's in flight); each row's guards
    as it ends. task_fn and pool are the tests' (a pool with apply_async, terminate and the context manager)."""
    if max_heavy < 1:
        raise ValueError("at least one heavy task must be allowed in flight")
    task_fn = task_fn or SC._task
    t0 = time.perf_counter()
    queue = tasks(cells, guards)
    total = len(queue)
    rows, inflight = [], {}
    with (pool or mp.get_context("spawn").Pool(workers, maxtasksperchild=1)) as pool:
        while queue or inflight:
            while queue and len(inflight) < workers:
                t = next_task(queue, inflight, max_heavy)
                if t is None:
                    break
                inflight[pool.apply_async(task_fn, (t, q_infos[t[1]], source))] = t
            for h in [h for h in inflight if h.ready()]:
                t = inflight.pop(h)
                try:
                    r = h.get()
                    rows.append(r)
                    if key(r) != tuple(t):
                        raise RuntimeError(f"the row {key(r)} is not its task's {tuple(t)}")
                    check_plan(r, ref, guards)
                except BaseException:
                    R.write(out / "rows.partial.json", rows)
                    pool.terminate()
                    raise
                y = r["f300"][str(FINISH_SEED)]
                print(f"ROW {r['cell']} {r['arm']} seed {r['seed']}: state {r['state_runs']} F3 {r['f3']['routed']} "
                      f"F{PRIMARY} {y['routed']}/{y['status'][0]} attempts {len(r['attempts'])}/{r['budget']} "
                      f"calls {len(r['path'])} cost {r['cost']:.0f} est {r['est_reads'].get('est', 0)} "
                      f"plan {r['plan_s']:.0f}s task {r['task_s']:.0f}s peak {r['peak_mb']} MB ({len(rows)}/{total}) "
                      f"elapsed={time.perf_counter() - t0:.0f}s", flush=True)
            if (queue or inflight) and time.perf_counter() - t0 > limit_s:
                R.write(out / "rows.partial.json", rows)
                pool.terminate()
                raise RuntimeError(f"S3: the run passed {limit_s / 3600:.0f} h with {len(queue) + len(inflight)} "
                                   f"tasks left")
            time.sleep(poll)
    order = {key(t): i for i, t in enumerate(tasks(cells, guards))}
    rows.sort(key=lambda r: order[key(r)])
    return rows


def sc_official(sc_run):
    """build/sc-fill500 is SC's official run: SC's head, no failure, no changed input or preserved file."""
    return (sc_run["head"].startswith(SC_HEAD) and sc_run["failure"] is None and not sc_run["changed"]
            and not sc_run["preserved_changed"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/se-fe500")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    SC.E.D.model_files()  # N-4's frozen OM-L files must hold before any stage (sys.exit otherwise)
    out.mkdir(exist_ok=False)
    before = pins()
    preserved = {rel(q): R.sha(q) for d in PRESERVE for q in d.rglob("*") if q.is_file()}
    R.write(out / "inputs.json", before)
    R.write(out / "preserved.json", preserved)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "changed": [], "preserved_changed": [], "stages": {}, "guards": {}}
    try:
        if not sc_official(read(SC_OUT / "run.json")):
            raise RuntimeError("build/sc-fill500 is not SC's official run")
        rv_rows, rw_frows = read(RV_OUT / "rows.json"), read(RW_OUT / "finish.json")
        rz_rows, rx_rows, sb_rows = read(RZ_OUT / "rows.json"), read(RX_OUT / "rows.json"), read(SB_OUT / "rows.json")
        ceils, q_infos = read(RV_OUT / "ceiling.json"), read(RV_OUT / "q.json")
        sc_rows, sc_gate = read(SC_OUT / "rows.json"), read(SC_OUT / "gate.json")
        ref = refs(rv_rows, rw_frows, rz_rows, rx_rows, sb_rows, sc_rows)
        t = time.perf_counter()
        rows = run_tasks(out, q_infos, ref)
        status["stages"]["tasks_s"] = time.perf_counter() - t
        R.write(out / "rows.json", rows)
        status["guards"]["rows"] = check_rows(rows, ref)
        print("ROWS DONE " + json.dumps(status["guards"]["rows"]), flush=True)
        g = gate(rows, sc_rows, sc_gate, rw_frows, ceils)
        g["guards"] = status["guards"]
        R.write(out / "gate.json", g)
        print("GATE DONE " + json.dumps(g["decision"]) + " " + json.dumps(g["checks"]), flush=True)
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
