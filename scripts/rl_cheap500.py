"""SF: goal round 1/4 - the non-learned planners under the planning line at 500 runs (docs/orders/sf-cheap500-order.md).

The RL goal (docs/rl-order.md §17, set on 2026-12-02) holds one claim: on new 500-run cells, with
planning compute held to about a fifth of X100's, an RL-trained plan proposer lays at least 1 % more runs than the best
non-learned planner at that budget (a positive lower bound). This is the goal's one measurement round: it fixes that
opponent and asks whether X100 stands at least 1 % above it.
  tasks  the six arms of rl/gen_pbudget.py (S30, X30, S70, C70, S70fe, C70fe) under LINE = 70 det a cell, at master
         seeds 1 and 2 on the three open 500-run cells (36 rows), each with SC's worker steps (RV's environment and L
         table, the plan in Z.seeded(seed), F3, F300 at finish seed 1): the guard rows first (GUARDS, five rows the line
         does not bind: RV's rows and RW's finishes; PREFIX, one row it binds: RV's first two plans; RZ_GUARDS, L/X30
         at seed 2, whose first master is RZ's L/X30E's at seed 2), the heavy cell's first, then the heavy cell's
         other rows, then the rest, the arms in ORDER.
  gate   D-room, G = sum_c (X100_mu - Best): room with 1 % and a positive lower bound, no-room otherwise. X100_mu is RZ's
         nine-seed mean of L/X100 (RW's F300 of RV's row at seed 1, RZ's rows at seeds 2-9: they must give RZ's gate
         cells); Best is, per cell, the best of the six arms' means over the two seeds (the opponent). The readings.
Guards on each row as it ends: one of the tasks; legal, in budget, no repeat; RV's start; no other refusal; the
arm's det on every master, its cost gen_omcost's, the line spent in order and never past the line, each master started
with its largest charge inside what was left; a capped plan within the budget left; a second stage keeps the runs and
runs only with det2; a plan that ends complete fits the budget left; the stop is the path's; the clauses are the
model's; F3 is the row's own finish, F300 at finish seed 1 only, every finish legal and at least the state; f's hints
(the start, then each plan's runs) and none without f; the estimate's reads with f and none without; a first plan that
made nothing ends the row at the start, whose finishes are RV's and RW's L/X30's (the start's); a guard row is RV's
row and RW's finishes; the prefix row RV's first two plans and attempts; a seed-2 L/X30 row's first plan RZ's
L/X30E's at seed 2, and the whole row RZ's when RZ's row ended with that plan. Across the rows once all have ended: one row
per task, and every first master has RV's L/X100's clauses on its cell (the model does not depend on the det, the cap,
f, the hint or the seed). Nothing learns: the planners read the L table and their public pool, never the u1 truth.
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

import gen_pbudget as B
import rl_fe500 as SE

SC = SE.SC
C = B.C
E, N, O, R, RS, S, T, V, Z = SC.E, SC.N, SC.O, SC.R, SC.RS, SC.S, SC.T, SC.V, SC.Z
RV_OUT, RW_OUT, RZ_OUT, SC_OUT = SC.RV_OUT, SC.RW_OUT, SC.RZ_OUT, SE.SC_OUT
SE_OUT = ROOT / "build/se-fe500"
SE_FILES = ("rows.json", "gate.json", "run.json", "inputs.json")
SE_HEAD = "d1cb09d"                                            # SE's order and driver: the head of SE's run.json
HEADS = {RV_OUT: "884fb41", RW_OUT: "4268b8b", RZ_OUT: "d52b0e1", SC_OUT: SE.SC_HEAD, SE_OUT: SE_HEAD}   # official runs
RV500, CELLS = SC.RV500, SC.CELLS                              # CELLS: f1, f5, f3
HEAVY_CELL, MAX_HEAVY = SC.HEAVY_CELL, SC.MAX_HEAVY            # f5: two in flight at most
PLANNERS = tuple(B.ARMS)
ARMS = tuple(f"L/{p}" for p in PLANNERS)
ORDER = ("L/C70fe", "L/S70fe", "L/C70", "L/S70", "L/S30", "L/X30")   # the longest first: the fill rows, then det 70
SEEDS = (1, 2)                                                 # K = 2 master seeds (RZ's K*)
GUARDS = {("plan", "f5-n500-s9", "L/S30", 1): "L/base", ("plan", "f5-n500-s9", "L/X30", 1): "L/X30",
          ("plan", "f3-n500-s9", "L/S30", 1): "L/base", ("plan", "f3-n500-s9", "L/X30", 1): "L/X30",
          ("plan", "f1-n500-s9", "L/X30", 1): "L/X30"}         # rows the line does not bind: RV's arm
PREFIX = {("plan", "f1-n500-s9", "L/S30", 1): ("L/base", 2)}   # the line binds: RV's arm's first plans
RZ_GUARDS = {("plan", c, "L/X30", 2): "L/X30E" for c in RV500}   # X30E's first master is X30's: RZ's at seed 2
STUCK_REF = "L/X30"                                            # RV's arm that made nothing on every cell
REF_CLAUSES = "L/X100"                                         # RV's arm whose first master gives the model's clauses
FINISH_SEED, BASE_DET, PRIMARY = SC.FINISH_SEED, SC.BASE_DET, SC.PRIMARY
WORKERS = 4                                                    # RZ's: its L/X100 rows peaked at 13.0/10.7/8.1 GB
LIMIT_S = 10 * 3600                                            # S3: twice the upper estimate (5 h)
TH, FOUND, STATUSES = SC.TH, SC.FOUND, SC.STATUSES
PRESERVE = SE.PRESERVE + (SE_OUT,)
LOADED = ("rl/assign_lns.py", "rl/assign_lns2.py", "rl/assign_methods.py", "rl/assign_near.py", "rl/assign_scale.py",
          "rl/assign_sparse.py", "rl/assign_surrogate.py", "rl/gen_es.py", "rl/gen_lplan.py", "rl/gen_model.py",
          "rl/gen_plan.py", "rl/gen_search.py", "scripts/m0b_table.py", "scripts/n5_heldout.py", "scripts/n7_room.py",
          "scripts/rl_lplan.py", "scripts/rl_oracle250.py", "scripts/rl_plan.py", "scripts/ship_run.py")
                                                               # the imports load them; no earlier round pinned them
X100_SEEDS = tuple(range(1, 10))                               # RZ's master seeds of L/X100 (1: RW's F300 of RV's row)
REF = "X100"
COLS = ARMS + ("Best", REF, "X100@12", "OC", "X100fe@4", "RV:L/base", "RV:L/X30")
DIFFS = {"G": (REF, "Best")}
READ_DIFFS = dict({"G_OC": ("OC", "Best"), "G_12": ("X100@12", "Best"), "G_fe": ("X100fe@4", "Best"),
                   "Best-RV:L/base": ("Best", "RV:L/base"), "Best-RV:L/X30": ("Best", "RV:L/X30")},
                  **{f"G_{p}": (REF, f"L/{p}") for p in PLANNERS})


def read(path):
    return SC.read(path)


def rel(p):
    return SC.rel(p)


def pin_paths():
    files = SE.pin_paths() + [SE_OUT / n for n in SE_FILES]
    files += [ROOT / "rl/gen_pbudget.py", ROOT / "scripts/rl_cheap500.py"] + [ROOT / q for q in LOADED]
    return list(dict.fromkeys(files))


def pins():
    return {rel(p): R.sha(p) for p in pin_paths()}


def key(t):
    return SC.key(t)


def heavy(t):
    return t[1] == HEAVY_CELL


def tasks(cells=CELLS):
    """("plan", cell, arm, seed): the guard and prefix rows (the heavy cell's first), then the heavy cell's other rows,
    then the rest; the arms in ORDER, the seeds in turn, the cells in CELLS's order."""
    first = [t for t in list(GUARDS) + list(PREFIX) + list(RZ_GUARDS) if t[1] in cells]
    rest = [t for t in (("plan", c, a, s) for a in ORDER for s in SEEDS for c in cells) if t not in first]
    return ([t for t in first if heavy(t)] + [t for t in first if not heavy(t)]
            + [t for t in rest if heavy(t)] + [t for t in rest if not heavy(t)])


def next_task(queue, inflight, max_heavy=MAX_HEAVY):
    """Pops the first task of the queue that keeps at most max_heavy heavy tasks in flight; None if none does."""
    n = sum(heavy(t) for t in inflight.values())
    for i, t in enumerate(queue):
        if not heavy(t) or n < max_heavy:
            return queue.pop(i)
    return None


# ---------------------------------------------------------------- worker
def _task(task, q_info, source="rv", final=PRIMARY):
    try:
        return _body(task, q_info, source, final)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {key(task)}: {e}") from None


def _body(task, q_info, source="rv", final=PRIMARY):
    _, cell, arm, seed = task
    table, planner = arm.split("/")
    if table != "L" or planner not in B.ARMS:
        raise RuntimeError(f"no arm {arm}")
    t0 = time.perf_counter()
    env = SC._env(source, cell)
    meta = E.D.N3.Meta(env.dc)
    gone = O.absent(env)
    qtab = T.read_q(SC.Q_DIRS[source] / "q" / f"{cell}.npz", q_info["sha256"])
    env.work = Counter()
    t = time.perf_counter()
    with Z.seeded(seed):
        st, path, est, stop = B.plan_run(env, meta, qtab, planner)
    plan_s = time.perf_counter() - t
    fin3, info3 = env.finish(st)
    row = dict(R.summary(env, st, fin3, info3, time.perf_counter() - t), type="plan", cell=cell, arm=arm,
               table=table, planner=planner, seed=seed)
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    row["path"] = path
    row["cost"] = B.cost(path)
    row["line"] = B.LINE
    row["stop"] = stop
    row["plan_s"] = plan_s
    row["state_runs"] = len(st.sol)
    row["visible_n"] = len(env.visible(st))
    row["f3"] = N.rung(BASE_DET, fin3, info3)
    env.final_det = float(final)
    fin, info = Z.finish(env, st, FINISH_SEED)
    env.final_det = float(BASE_DET)
    row["f300"] = {str(FINISH_SEED): N.rung(final, fin, info)}
    row["absent"] = len(gone)
    row["absent_tried"] = len(set(st.attempted) & set(gone))
    row["est_reads"] = dict(est)
    row["task_s"] = time.perf_counter() - t0
    row["peak_mb"] = S.peak_mb()
    return row


# ---------------------------------------------------------------- guards
def refs(rv_rows, rw_frows, rz_rows):
    """RV's rows by (cell, arm), RW's finish rungs by (cell, arm) and RZ's plan rows by (cell, arm, seed)."""
    return {"rv": {(x["cell"], x["arm"]): x for x in rv_rows},
            "rw": {(x["cell"], x["arm"]): x["rungs"] for x in rw_frows},
            "rz": {(x["cell"], x["arm"], x["seed"]): x for x in rz_rows if x.get("type") == "plan"}}


def same_finish(mine, y):
    return (mine["sol"], mine["routed"]) == (y["sol"], y["routed"])


def stop_ok(r, spec):
    """The stop is the path's: no-new after a plan that used no unmade candidate; line when the next master would
    not fit; attempts when the budget is made (the last plan may end midway)."""
    p, n = r["path"], len(r["attempts"])
    used = [x["used"] for x in p]
    if not all(u > 0 for u in used[:-1]) or not all("routed" in x for x in p[:-1]):
        return False
    if r["stop"] == "no-new":
        return used[-1] == 0 and "routed" in p[-1] and n == sum(used)
    if r["stop"] == "line":
        return (used[-1] > 0 and "routed" in p[-1] and n == sum(used) and n < r["budget"]
                and B.charge(spec) > B.LINE - p[-1]["spent"])
    if r["stop"] == "attempts":
        return used[-1] > 0 and n == r["budget"] and sum(used[:-1]) < n <= sum(used)
    return False


def check_plan(r, ref):
    """The guards of a row (ref: refs()); raises on the first failure and returns what each guard covered."""
    n = Counter()
    k = key(r)
    _, c, a, s = k
    what = f"{a} seed {s} on {c}"
    table, planner = a.split("/")
    if (r["type"] != "plan" or k not in tasks(RV500) or (r["table"], r["planner"]) != (table, planner)
            or planner not in B.ARMS):
        raise RuntimeError(f"no task is {what}")
    spec = B.ARMS[planner]
    if not RS.mechanical_ok(r):
        raise RuntimeError(f"an illegal or over-budget row: {what}")
    n["mechanical"] += 1
    if r["start_ids"] != ref["rv"][(c, "L/base")]["start_ids"]:
        raise RuntimeError(f"RV's start is not {what}'s")
    n["start"] += 1
    if set(r["refusal_hist"]) - {FOUND}:
        raise RuntimeError(f"an unknown refusal: {what}")
    p = r["path"]
    if not p:
        raise RuntimeError(f"no master: {what}")
    if r["line"] != B.LINE:
        raise RuntimeError(f"the line is not {B.LINE}: {what}")
    spent = 0.
    for x in p:
        if x["det"] != spec["det"] or x["cost"] != C.cost(spec["det"], spec["det2"], x):
            raise RuntimeError(f"a master's det or cost is not its arm's: {what}")
        if spent + B.charge(spec) > B.LINE:
            raise RuntimeError(f"a master started past the line: {what}")
        spent += x["cost"]
        if x["spent"] != spent:
            raise RuntimeError(f"the line spent is not the costs': {what}")
        if (spec["cap"] or "routed" in x) and x["used"] > x["left"]:
            raise RuntimeError(f"a plan used more than the budget left: {what}")
        n["capped_plans"] += spec["cap"]
        if x["status2"] is not None and (not spec["det2"] or (x["used2"] is not None and x["master"] < x["runs1"])):
            raise RuntimeError(f"a second stage ran without det2 or routed fewer runs than its first: {what}")
        n["second_stage"] += x["status2"] is not None
        if "clauses" in x and x["clauses"] != x["model_clauses"]:
            raise RuntimeError(f"a plan's clauses are not its model's: {what}")
    if r["cost"] != spent or r["cost"] != B.cost(p):
        raise RuntimeError(f"the cost is not the calls': {what}")
    n["masters"] += len(p)
    if not stop_ok(r, spec):
        raise RuntimeError(f"the stop {r['stop']} is not the path's: {what}")
    n["stop_" + r["stop"]] += 1
    if r["f3"]["sol"] != r["sol"] or r["f3"]["routed"] != r["routed"]:
        raise RuntimeError(f"F{BASE_DET} is not the row's own finish: {what}")
    if sorted(r["f300"]) != [str(FINISH_SEED)]:
        raise RuntimeError(f"F{PRIMARY} is not at finish seed {FINISH_SEED}: {what}")
    for name, y in (("F3", r["f3"]), (f"F{PRIMARY}", r["f300"][str(FINISH_SEED)])):
        if y["legalized"] or y["status"] not in STATUSES:
            raise RuntimeError(f"an illegal {name} on {what}")
        if y["routed"] < r["state_runs"]:
            raise RuntimeError(f"{name} routed fewer runs than its state on {what}")
        n["finishes"] += 1
    hints = [r["start"]] + [x["master"] for x in p[:-1]] if spec["f"] else [None] * len(p)
    if [x.get("hint_n") for x in p] != hints:
        raise RuntimeError(f"a plan's hint is not its planner's: {what}")
    n["hints"] += len(p)
    est = r["est_reads"]
    if set(est) - {"est"} or (est.get("est", 0) > 0) != spec["f"] or "truth_reads" in r or "lookups" in r:
        raise RuntimeError(f"the reads are not the planner's ({est}): {what}")
    n["est_reads"] += spec["f"]
    if p[0]["used"] == 0:
        if len(p) != 1 or r["attempts"] or r["state_runs"] != r["start"]:
            raise RuntimeError(f"a first plan made nothing but the row made something: {what}")
        x, rungs = ref["rv"][(c, STUCK_REF)], ref["rw"][(c, STUCK_REF)]
        if not (RS.same_run(r, x) and r["routed"] == x["routed"]
                and same_finish(r["f300"][str(FINISH_SEED)], rungs[str(PRIMARY)])):
            raise RuntimeError(f"a stuck row's finishes are not the start's ({STUCK_REF}'s): {what}")
        n["stuck"] += 1
    if k in GUARDS:
        x, rungs = ref["rv"][(c, GUARDS[k])], ref["rw"][(c, GUARDS[k])]
        if not RS.same_run(r, x) or r["routed"] != x["routed"]:
            raise RuntimeError(f"the guard row is not RV's row: {what}")
        if len(p) != len(x["path"]) or not all(SC.same_plan(q, y) for q, y in zip(p, x["path"])):
            raise RuntimeError(f"the guard row's plans are not RV's: {what}")
        if not same_finish(r["f300"][str(FINISH_SEED)], rungs[str(PRIMARY)]):
            raise RuntimeError(f"the guard row's F{PRIMARY} is not RW's: {what}")
        if r["cost"] != x["cost"]:
            raise RuntimeError(f"the guard row's cost is not RV's: {what}")
        n["guards"] += 1
    if k in PREFIX:
        arm, m = PREFIX[k]
        x = ref["rv"][(c, arm)]
        if (len(p) != m or len(x["path"]) <= m or r["stop"] != "line"
                or not all(SC.same_plan(q, y) for q, y in zip(p, x["path"][:m]))):
            raise RuntimeError(f"the prefix row's plans are not RV's first {m}: {what}")
        if r["attempts"] != x["attempts"][:len(r["attempts"])]:
            raise RuntimeError(f"the prefix row's attempts are not RV's first: {what}")
        n["prefix"] += 1
    if k in RZ_GUARDS:
        x = ref["rz"].get((c, RZ_GUARDS[k], s))
        if x is None or not SC.same_plan(p[0], x["path"][0]):
            raise RuntimeError(f"the first plan is not RZ's {RZ_GUARDS[k]}'s at seed {s}: {what}")
        if len(x["path"]) == 1 and not (len(p) == 1 and RS.same_run(r, x) and r["routed"] == x["routed"]
                                        and same_finish(r["f300"][str(FINISH_SEED)], x["f300"][str(FINISH_SEED)])
                                        and r["cost"] == x["cost"]):
            raise RuntimeError(f"the row is not RZ's {RZ_GUARDS[k]} row at seed {s}: {what}")
        n["rz_guards"] += 1
    return n


def check_across(rows, ref, cells=RV500):
    """Every first master has RV's L/X100's clauses on its cell (its model does not depend on the det, the cap, f, the
    hint or the seed). Raises on the first failure."""
    n = Counter()
    for r in rows:
        if r["cell"] not in cells:
            continue
        base = ref["rv"][(r["cell"], REF_CLAUSES)]["path"][0].get("clauses")
        if base is None or r["path"][0]["model_clauses"] != base:
            raise RuntimeError(f"{r['arm']} seed {r['seed']}'s first master's clauses are not RV's {REF_CLAUSES}'s "
                               f"on {r['cell']}")
        n["clauses"] += 1
    return dict(n)


def check_rows(rows, ref, cells=RV500):
    """Every row's guards, the set of rows (one per task) and the guards across rows; raises on the first failure."""
    got = Counter(key(r) for r in rows)
    if set(got) != set(tasks(cells)) or set(got.values()) != {1}:
        raise RuntimeError("a row is missing or repeated")
    n = Counter()
    for r in rows:
        n.update(check_plan(r, ref))
    n.update(check_across(rows, ref, cells))
    n["rows"] = len(rows)
    return dict(n)


# ---------------------------------------------------------------- the means
def x100_draws(rw_frows, rz_rows, cells=RV500):
    """{cell: {seed: F300}} of L/X100 at RZ's seeds: RW's F300 of RV's row at seed 1 (RZ's seed-1 row, where it has
    one, must give it), RZ's rows at seeds 2-9."""
    d = {c: {} for c in cells}
    for x in rw_frows:
        if x["cell"] in cells and x["arm"] == "L/X100":
            d[x["cell"]][1] = x["rungs"][str(PRIMARY)]["routed"]
    for x in rz_rows:
        if x.get("type") != "plan" or x["cell"] not in cells or x["arm"] != "L/X100":
            continue
        v = x["f300"][str(FINISH_SEED)]["routed"]
        if x["seed"] == 1:
            if d[x["cell"]].get(1) != v:
                raise RuntimeError(f"RZ's seed-1 L/X100 row is not RW's on {x['cell']}")
            continue
        d[x["cell"]][x["seed"]] = v
    for c in cells:
        if sorted(d[c]) != list(X100_SEEDS):
            raise RuntimeError(f"L/X100 on {c} has seeds {sorted(d[c])}, not {list(X100_SEEDS)}")
    return {c: dict(sorted(v.items())) for c, v in d.items()}


def arm_draws(rows, cells=RV500):
    """{(cell, arm): {seed: F300}} of this round's rows; raises unless every arm has exactly SEEDS on every cell."""
    d = {(c, a): {} for c in cells for a in ARMS}
    for r in rows:
        if r["cell"] in cells:
            d[(r["cell"], r["arm"])][r["seed"]] = r["f300"][str(FINISH_SEED)]["routed"]
    for (c, a), v in d.items():
        if sorted(v) != list(SEEDS):
            raise RuntimeError(f"{a} on {c} has seeds {sorted(v)}, not {list(SEEDS)}")
    return {k: dict(sorted(v.items())) for k, v in d.items()}


def means(rows, rw_frows, rz_rows, rz_gate, se_gate, cells=RV500):
    """(by[(cell, column)], the arms' draws, X100's draws): each arm over SEEDS; Best the best arm's; X100 RZ's gate
    cell (the nine draws must give it); X100@12 over seeds 1 and 2; OC, RV:L/base and RV:L/X30 RZ's gate cells;
    X100fe@4 SE's."""
    plan, x100 = arm_draws(rows, cells), x100_draws(rw_frows, rz_rows, cells)
    by, best = {}, {}
    for c in cells:
        mu = float(np.mean([x100[c][s] for s in X100_SEEDS]))
        if abs(mu - rz_gate["cells"][c]["L/X100"]) > 1e-9:
            raise RuntimeError(f"RW's and RZ's rows do not give RZ's L/X100 on {c}")
        by[(c, REF)] = rz_gate["cells"][c]["L/X100"]
        by[(c, "X100@12")] = float(np.mean([x100[c][s] for s in (1, 2)]))
        for a in ARMS:
            by[(c, a)] = float(np.mean([plan[(c, a)][s] for s in SEEDS]))
        best[c] = max(ARMS, key=lambda a: (by[(c, a)], -ARMS.index(a)))
        by[(c, "Best")] = by[(c, best[c])]
        by[(c, "OC")] = rz_gate["cells"][c]["OC"]
        by[(c, "RV:L/base")] = rz_gate["cells"][c]["L/base"]
        by[(c, "RV:L/X30")] = rz_gate["cells"][c]["L/X30"]
        by[(c, "X100fe@4")] = se_gate["cells"][c]["L/X100fe@4"]
    return by, best, plan, x100


# ---------------------------------------------------------------- gate
def decide(d):
    one, low = d["G"]["rel"] >= TH, d["G"]["lower"] > 0
    return ("room" if one and low else "no-room"), {"room": one and low, "one_percent": one, "lower_positive": low}


def gate(rows, rw_frows, rz_rows, rz_gate, se_gate, ceils, cells=RV500):
    runs = {r["cell"]: r["runs"] for r in rw_frows}
    theta = TH * sum(runs[c] for c in cells)
    if theta != rz_gate["theta"]:
        raise RuntimeError("RW's runs do not give RZ's theta")
    by, best, plan, x100 = means(rows, rw_frows, rz_rows, rz_gate, se_gate, cells)
    d = T._diffs(by, runs, cells, DIFFS)
    dec, checks = decide(d)
    sums = {a: sum(by[(c, a)] for c in cells) for a in COLS}
    out = {"threshold": TH, "theta": theta, "primary": PRIMARY, "line": B.LINE, "seeds": list(SEEDS),
           "decision": dec, "checks": checks, "diffs": d, "sums": sums, "bar": sums["Best"] + theta,
           "cells": {c: {a: by[(c, a)] for a in COLS} for c in cells}, "best_arm": best,
           "draws": {c: {a: plan[(c, a)] for a in ARMS} for c in cells}, "x100_draws": x100,
           "opponent": {"arms": list(ARMS), "line": B.LINE, "seeds": list(SEEDS), "finish_det": PRIMARY,
                        "finish_seed": FINISH_SEED, "rule": "per cell, the best of the arms' means over the seeds"}}
    out["readings"] = readings(rows, by, runs, ceils, cells)
    return out


def readings(rows, by, runs, ceils, cells=RV500):
    """Not gates: the other differences; each row's masters (rl_fill500.masters_of) and stop; per arm the stops, the
    line spent, the attempts, the master's seconds per det; the reads, time and memory."""
    out = {"diffs": T._diffs(by, runs, cells, READ_DIFFS)}
    mine = [r for r in rows if r["cell"] in cells]
    out["masters"] = {f"{r['cell']} {r['arm']} {r['seed']}": dict(
        SC.masters_of(r, ceils[r["cell"]]["ALL"], r["f300"][str(FINISH_SEED)]["routed"]), stop=r["stop"],
        used=[x["used"] for x in r["path"]], spent=r["cost"]) for r in mine}
    arms = {}
    for a in ARMS:
        rs = [r for r in mine if r["arm"] == a]
        cost, master_s = sum(r["cost"] for r in rs), sum(x["master_s"] for r in rs for x in r["path"])
        arms[a] = dict(rows=len(rs), stops=dict(Counter(r["stop"] for r in rs)),
                       stuck=sum(r["path"][0]["used"] == 0 for r in rs), cost=cost, masters=sum(len(r["path"]) for r in rs),
                       attempts=sum(len(r["attempts"]) for r in rs), master_s=master_s,
                       s_per_det=master_s / cost if cost else None,
                       build_s=sum(x.get("build_s", 0.) for r in rs for x in r["path"]))
    out["arms"] = arms
    out["reads"] = dict(est=sum(r["est_reads"].get("est", 0) for r in mine))
    out["time"] = dict(rows=len(mine), task_s=sum(r["task_s"] for r in mine),
                       task_s_max=max((r["task_s"] for r in mine), default=0),
                       plan_s=sum(r["plan_s"] for r in mine),
                       peak_mb_max=max(((r.get("peak_mb") or 0) for r in mine), default=0),
                       f300_wall=sum(r["f300"][str(FINISH_SEED)]["wall"] for r in mine),
                       f300_status=dict(Counter(r["f300"][str(FINISH_SEED)]["status"] for r in mine)))
    return out


# ---------------------------------------------------------------- the run
def run_tasks(out, q_infos, ref, workers=WORKERS, limit_s=LIMIT_S, cells=CELLS, source="rv", task_fn=None, pool=None,
              poll=2., max_heavy=MAX_HEAVY):
    """Every task in one pool of `workers` processes (at most max_heavy of HEAVY_CELL's in flight); each row's guards
    as it ends. task_fn and pool are the tests' (a pool with apply_async, terminate and the context manager)."""
    if max_heavy < 1:
        raise ValueError("at least one heavy task must be allowed in flight")
    task_fn = task_fn or _task
    t0 = time.perf_counter()
    queue = tasks(cells)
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
                    check_plan(r, ref)
                except BaseException:
                    R.write(out / "rows.partial.json", rows)
                    pool.terminate()
                    raise
                y = r["f300"][str(FINISH_SEED)]
                print(f"ROW {r['cell']} {r['arm']} seed {r['seed']}: stop {r['stop']} cost {r['cost']:.0f} "
                      f"used {[x['used'] for x in r['path']]} attempts {len(r['attempts'])}/{r['budget']} "
                      f"state {r['state_runs']} F3 {r['f3']['routed']} F{PRIMARY} {y['routed']}/{y['status'][0]} "
                      f"est {r['est_reads'].get('est', 0)} plan {r['plan_s']:.0f}s task {r['task_s']:.0f}s "
                      f"peak {r['peak_mb']} MB ({len(rows)}/{total}) elapsed={time.perf_counter() - t0:.0f}s",
                      flush=True)
            if (queue or inflight) and time.perf_counter() - t0 > limit_s:
                R.write(out / "rows.partial.json", rows)
                pool.terminate()
                raise RuntimeError(f"S3: the run passed {limit_s / 3600:.0f} h with {len(queue) + len(inflight)} "
                                   f"tasks left")
            time.sleep(poll)
    order = {key(t): i for i, t in enumerate(tasks(cells))}
    rows.sort(key=lambda r: order[key(r)])
    return rows


def official(run, head):
    """An earlier round's official run: its head, no failure, no changed input or preserved file."""
    return (run["head"].startswith(head) and run["failure"] is None and not run["changed"]
            and not run["preserved_changed"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/sf-cheap500")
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
        for d, head in HEADS.items():
            if not official(read(d / "run.json"), head):
                raise RuntimeError(f"{rel(d)} is not its round's official run")
        rv_rows, rw_frows, rz_rows = read(RV_OUT / "rows.json"), read(RW_OUT / "finish.json"), read(RZ_OUT / "rows.json")
        rz_gate, se_gate = read(RZ_OUT / "gate.json"), read(SE_OUT / "gate.json")
        ceils, q_infos = read(RV_OUT / "ceiling.json"), read(RV_OUT / "q.json")
        ref = refs(rv_rows, rw_frows, rz_rows)
        t = time.perf_counter()
        rows = run_tasks(out, q_infos, ref)
        status["stages"]["tasks_s"] = time.perf_counter() - t
        R.write(out / "rows.json", rows)
        status["guards"]["rows"] = check_rows(rows, ref)
        print("ROWS DONE " + json.dumps(status["guards"]["rows"]), flush=True)
        g = gate(rows, rw_frows, rz_rows, rz_gate, se_gate, ceils)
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
