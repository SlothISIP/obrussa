"""SB: the OM master's relaxations tightened one at a time at 500 runs (docs/orders/sb-tighten500-order.md).

RZ and SA kept the oracle's room over the best of six non-learned planners at about 17 runs (1.2 %) read by means on
the three open 500-run cells (RV500), and RX put it in the structure share on single reads: under the u1 truth (table
TA) X100 reaches only the best of the six L arms. This driver tightens gen_omplan.master's relaxations one at a time on
the X100 skeleton (rl/gen_ptight.py) and reads each planner as RZ and SA read X100: K = 2 master seeds per cell, F300 at
finish seed 1.
  tasks  L/X100h (h: every later master hinted with the current solution) on RV's L table; TA/X100 (RX's planner, at
         master seed 2), TA/X100h, TA/X100hf (h, and the unmade candidates' C-FILL rows) and TA/X100hfp (h, f and every
         true failing pair of an unmade candidate) on table TA, each at master seeds 1 and 2 on the three cells; three
         guard rows first (TA/X100 at seed 1 on GUARD_TA: RX's row and rungs; L/X100 at seeds 1 and 2 on GUARD_L: RV's
         and RZ's rows, RW's F3 and F300), then the prototype's rows, then the rest. A task plans in RV's environment
         (rl_scale500.env_of), finishes the end state with the environment's finish (det 3) and with F300 at finish
         seed 1 (gen_pnoise.finish with env.final_det 300: one CP-SAT worker, the state's solution as hint).
  gate   D-i, Dh = mu(L/X100h) - mu(L/X100) (RZ's nine seeds): lifts with 1 % and a positive lower bound, no-lift
         otherwise; D-room, Rr7 = OC_mu - Best7_mu (RZ's means, Best7 the per-cell best of the six L arms and L/X100h):
         room-holds / room-thin; D-struct, S0 = OC_mu - mu(TA/X100) (no-structure unless 1 % and a positive lower bound)
         and St = OC_mu - mu(TA/X100hfp) (relaxation under 1 %, beyond otherwise); the readings.
Guards on each row as it ends: legal, in budget, no repeat, RV's start, a capped plan within the budget left, a second
stage keeps the runs, the cost is the calls', F3 is the row's own finish, every finish legal and at least the state; a
TA row never tries an absent slot, reads the truth only and agrees with every revealed row; an h row's hints are the
start and then each plan's solution; f and p read the u1 truth and nothing else does; a guard row is its round's row
(attempts, solution, path, F3 and F300); a prototype row gives the prototype's F300 exactly. Across the rows once all
have ended: an h row's first plan is its untightened arm's (the same table and seed), hf's first master has TA/X100's
clauses and hfp's has them plus PQ, the prototype's count of true failing pairs the table's clauses miss less the ones
they add. Nothing learns. The TA rows read the u1 pool and table (measurement only, as RQ to RX).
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

import rl_finish1000 as SA
import gen_ptight as W

N = SA.N
F, S, Z = N.F, N.S, N.Z
E, O, R, RS, T, V = N.E, N.O, N.R, N.RS, N.T, N.V
P = W.P

RV_OUT, RW_OUT, RX_OUT, RZ_OUT = N.RV_OUT, N.RW_OUT, N.RX_OUT, SA.RZ_OUT
RX_FILES = ("rows.json", "gate.json", "run.json", "inputs.json")
SA_OUT = ROOT / "build/sa-finish1000"
RV500 = N.RV500
CELLS = ("f1-n500-s9", "f5-n500-s9", "f3-n500-s9")             # RX's longest TA tasks first
assert sorted(CELLS) == sorted(RV500)
HEAVY_CELL, MAX_HEAVY = "f5-n500-s9", 2                        # RX's TA/X100 there peaked at 12.6 GB: two at most
ARMS = ("L/X100h", "TA/X100", "TA/X100h", "TA/X100hf", "TA/X100hfp")
TA_ARMS = tuple(a for a in ARMS if a.startswith("TA/"))
UNTIGHT = {"L/X100h": "L/X100", "TA/X100h": "TA/X100"}         # an h arm's first plan is this arm's (same seed)
SEEDS = (1, 2)                                                 # K* of RZ and SA: the master's seeds of every arm
OLD = (("TA/X100", 1),)                                        # RX's row: read, re-run on GUARD_TA only
GUARD_L, GUARD_TA = "f1-n500-s9", "f3-n500-s9"                 # RV's cheapest L/X100 row; RX's cheapest TA/X100 row
GUARDS = (("plan", GUARD_TA, "TA/X100", 1), ("plan", GUARD_L, "L/X100", 1), ("plan", GUARD_L, "L/X100", 2))
FINISH_SEED = N.FINISH_SEEDS[0]                                # 1: RW's
BASE_DET, PRIMARY = N.BASE_DET, N.PRIMARY                      # 3 (the row's own finish), 300 (the decision's)
ARM_WORKERS = 5
LIMIT_S = 24 * 3600                                            # S3: twice the upper estimate (12 h)
TH = N.TH
FOUND = N.FOUND
STATUSES = N.STATUSES
PRESERVE = SA.PRESERVE + (SA_OUT,)
ENVS, Q_DIRS = N.ENVS, N.Q_DIRS
L_ARMS, ROWS = N.L_ARMS, N.ROWS                                # RV's six arms; and OC
# hfp's first master's clauses less hf's (the prototype, §1.3): the u1 table's failing pairs with an unmade candidate
# that the table's clauses miss (parents free) less the clauses whose pair is free in the u1 table (N-3's verdict).
PQ = {"f1-n500-s9": 27, "f3-n500-s9": 226, "f5-n500-s9": -2}
# The prototype (§1.4): its whole rows, one process each with three or four together: (F300 routed, digest of its
# solution); and its first masters alone: (runs, new candidates used). The h rows' first masters are RV's and RX's.
PROTO = {("plan", "f1-n500-s9", "L/X100h", 1): (350, "2c161182ca88c828"),
         ("plan", "f1-n500-s9", "TA/X100h", 1): (341, "1f93916855860226"),
         ("plan", "f5-n500-s9", "TA/X100hfp", 1): (322, "6c30aea65dd42ab7"),
         ("plan", "f3-n500-s9", "TA/X100hfp", 1): (359, "a333a6460d8f3a35")}
PROTO_FIRST = {("plan", "f1-n500-s9", "TA/X100hfp", 1): (349, 121), ("plan", "f3-n500-s9", "TA/X100hfp", 1): (350, 145),
               ("plan", "f5-n500-s9", "TA/X100hfp", 1): (317, 134), ("plan", "f3-n500-s9", "TA/X100hf", 1): (354, 103),
               ("plan", "f5-n500-s9", "TA/X100hf", 1): (314, 112)}
DIFFS = {"Dh": ("L/X100h", "L/X100"), "Rr7": ("OC", "Best7"), "S0": ("OC", "TA/X100"), "St": ("OC", "TA/X100hfp")}
READ_DIFFS = {"Rr": ("OC", "Best6"), "Best7-Best6": ("Best7", "Best6"), "Dh_TA": ("TA/X100h", "TA/X100"),
              "Df": ("TA/X100hf", "TA/X100h"), "Dp": ("TA/X100hfp", "TA/X100hf"), "Dt": ("TA/X100hfp", "TA/X100"),
              "I0": ("TA/X100", "L/X100"), "Ih": ("TA/X100h", "L/X100h"), "S_h": ("OC", "TA/X100h"),
              "S_hf": ("OC", "TA/X100hf"), "S_best": ("OC", "TA4"), "ALL*-TA/X100hfp": ("ALL*", "TA/X100hfp")}
COLS = ROWS + ARMS + ("Best6", "Best7", "TA4", "ALL*")


def read(path):
    return RS.read(path)


def rel(p):
    return S.rel(p)


def pin_paths():
    files = SA.pin_paths() + [RX_OUT / n for n in RX_FILES]
    files += [ROOT / "scripts/rl_info500.py", ROOT / "scripts/rl_finish1000.py", ROOT / "scripts/rl_tighten500.py",
              ROOT / "rl/gen_ptight.py"]
    return list(dict.fromkeys(files))


def pins():
    return {rel(p): R.sha(p) for p in pin_paths()}


def tasks(cells=CELLS, guards=GUARDS, proto=PROTO):
    """("plan", cell, arm, seed): the guard rows, the prototype's rows, then every other new row with the arms in turn
    (the most tightened first), the seeds in turn and the cells in CELLS's order."""
    out = [t for t in guards if t[1] in cells] + [t for t in proto if t[1] in cells]
    for a in reversed(ARMS):
        for s in SEEDS:
            if (a, s) not in OLD:
                out += [("plan", c, a, s) for c in cells]
    return list(dict.fromkeys(out))


def key(t):
    """A task's or a row's identity: ("plan", cell, arm, master seed)."""
    if isinstance(t, dict):
        return (t["type"], t["cell"], t["arm"], t["seed"])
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
    return SA.digest(sol)


# ---------------------------------------------------------------- worker
def _task(task, q_info, source="rv", final=PRIMARY):
    try:
        return _body(task, q_info, source, final)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {key(task)}: {e}") from None


def _env(source, cell):
    env = ENVS[source](cell)
    if env.final_det != BASE_DET:
        raise RuntimeError(f"the environment's finish is not det {BASE_DET} on {cell}")
    return env


def _body(task, q_info, source="rv", final=PRIMARY):
    _, cell, arm, seed = task
    table, planner = arm.split("/")
    t0 = time.perf_counter()
    env = _env(source, cell)
    meta = E.D.N3.Meta(env.dc)
    gone = O.absent(env)
    truth = None
    if table == "L":
        qtab, drop = T.read_q(Q_DIRS[source] / "q" / f"{cell}.npz", q_info["sha256"]), ()
    elif table == "TA":
        qtab, drop = O.Truth(env, P.NoLearned()), gone
        if set(W.PLANNERS[planner]) & set(W.TRUTH):
            truth = W.Truth.of_env(env)
    else:
        raise RuntimeError(f"no table {table}")
    env.work = Counter()
    t = time.perf_counter()
    with Z.seeded(seed):
        st, path = W.plan_run(env, meta, qtab, planner, drop, truth)
    plan_s = time.perf_counter() - t
    fin3, info3 = env.finish(st)
    row = dict(R.summary(env, st, fin3, info3, time.perf_counter() - t), type="plan", cell=cell, arm=arm,
               table=table, planner=planner, seed=seed)
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    row["path"] = path
    row["cost"] = W.cost(path)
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
    row["truth_reads"] = dict(truth.n) if truth is not None else {}
    if table == "TA":
        row["lookups"] = dict(qtab.n)
        row["agree_pairs"], row["agree_bad"] = O.truth_agrees(env, st, qtab)
    row["task_s"] = time.perf_counter() - t0
    row["peak_mb"] = S.peak_mb()
    return row


# ---------------------------------------------------------------- guards
def refs(rv_rows, rw_frows, rz_rows, rx_rows):
    """The earlier rounds' rows by identity: RV's and RW's by (cell, arm), RZ's plan rows by (cell, arm, seed), RX's
    by (cell, arm)."""
    return dict(rv={(x["cell"], x["arm"]): x for x in rv_rows}, rw={(x["cell"], x["arm"]): x for x in rw_frows},
                rz={(x["cell"], x["arm"], x["seed"]): x for x in rz_rows if x["type"] == "plan"},
                rx={(x["cell"], x["arm"]): x for x in rx_rows})


def old_row(ref, c, a, s):
    """(the row, its F3, its F300 at finish seed 1) of an earlier round for L/X100 at seed 1 (RV's, RW's finishes) or
    seed 2 (RZ's), or TA/X100 at seed 1 (RX's); None for any other."""
    if (a, s) == ("L/X100", 1) and (c, a) in ref["rv"]:
        z = ref["rw"][(c, a)]["rungs"]
        return ref["rv"][(c, a)], z[str(BASE_DET)], z[str(PRIMARY)]
    if (a, s) == ("L/X100", 2) and (c, a, s) in ref["rz"]:
        x = ref["rz"][(c, a, s)]
        return x, x["f3"], x["f300"][str(FINISH_SEED)]
    if (a, s) == ("TA/X100", 1) and (c, a) in ref["rx"]:
        x = ref["rx"][(c, a)]
        return x, x["rungs"][str(BASE_DET)], x["rungs"][str(PRIMARY)]
    return None


def same_plan(x, y):
    """A plan's record x is y's on every key y has but the master's seconds."""
    return all(x.get(k) == v for k, v in y.items() if k != "master_s")


def check_plan(r, ref, guards=GUARDS, proto=PROTO, proto_first=PROTO_FIRST):
    """The guards of a row (ref: refs()); raises on the first failure and returns what each guard covered."""
    n = Counter()
    k = key(r)
    _, c, a, s = k
    what = f"{a} seed {s} on {c}"
    new = a in ARMS and s in SEEDS and (a, s) not in OLD
    table, planner = a.split("/")
    if r["type"] != "plan" or not (new or k in guards) or (r["table"], r["planner"]) != (table, planner):
        raise RuntimeError(f"no task is {what}")
    if not RS.mechanical_ok(r):
        raise RuntimeError(f"an illegal or over-budget row: {what}")
    n["mechanical"] += 1
    if r["start_ids"] != ref["rv"][(c, "L/base")]["start_ids"]:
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
    if r["cost"] != W.cost(r["path"]):
        raise RuntimeError(f"the cost is not the calls': {what}")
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
    tight = W.PLANNERS[planner]
    if "h" in tight:
        hints = [x.get("hint_n") for x in r["path"]]
        if hints != [r["start"]] + [x["routed"] for x in r["path"][:-1]]:
            raise RuntimeError(f"an h plan's hint is not the start and then each plan's solution: {what}")
        n["h_hints"] += len(hints)
    reads = r["truth_reads"]
    if bool(reads.get("data")) != ("f" in tight) or bool(reads.get("fails")) != ("p" in tight) or set(reads) - {
            "data", "fails"}:
        raise RuntimeError(f"the u1 truth's reads are not the planner's ({reads}): {what}")
    n["truth_reads"] += bool(reads)
    if table == "TA":
        if r["absent_tried"] or r["refused"]:
            raise RuntimeError(f"a TA row tried a slot with no u1 candidate: {what}")
        if r["agree_bad"] or not r["agree_pairs"] or not r["lookups"].get("truth") or r["lookups"].get("learned"):
            raise RuntimeError(f"a TA row's truth disagrees with revealed rows or was not read: {what}")
        n["truth_pairs"] += r["agree_pairs"]
        n["ta"] += 1
    elif reads or "lookups" in r:
        raise RuntimeError(f"an L row read the u1 truth: {what}")
    if k in guards:
        old = old_row(ref, c, a, s)
        if old is None:
            raise RuntimeError(f"no earlier row for the guard {what}")
        x, f3, f300 = old
        if not RS.same_run(r, x) or r["routed"] != x["routed"]:
            raise RuntimeError(f"the guard row is not its round's row: {what}")
        if len(r["path"]) != len(x["path"]) or not all(same_plan(p, q) for p, q in zip(r["path"], x["path"])):
            raise RuntimeError(f"the guard row's plans are not its round's: {what}")
        for mine, y, d in ((r["f3"], f3, BASE_DET), (r["f300"][str(FINISH_SEED)], f300, PRIMARY)):
            if (mine["sol"], mine["routed"]) != (y["sol"], y["routed"]):
                raise RuntimeError(f"the guard row's F{d} is not its round's: {what}")
        n["guards"] += 1
    if k in proto:
        y = r["f300"][str(FINISH_SEED)]
        if (y["routed"], digest(y["sol"])) != tuple(proto[k]):
            raise RuntimeError(f"the prototype's F{PRIMARY} is not reproduced: {what}")
        n["prototype"] += 1
    if k in proto_first:
        x = r["path"][0]
        if (x["master"], x["used"]) != tuple(proto_first[k]):
            raise RuntimeError(f"the prototype's first master is not reproduced: {what}")
        n["prototype_first"] += 1
    return n


def first_plan(rows, ref, c, a, s):
    """The first plan's record of arm a at seed s on cell c: this round's row, else the earlier round's."""
    for r in rows:
        if key(r) == ("plan", c, a, s):
            return r["path"][0]
    old = old_row(ref, c, a, s)
    if old is None:
        raise RuntimeError(f"no row of {a} seed {s} on {c}")
    return old[0]["path"][0]


def check_across(rows, ref, cells=RV500, pq=PQ):
    """The guards across rows: an h arm's first plan is its untightened arm's, hf's first master has TA/X100's
    clauses and hfp's those plus pq[cell]. Raises on the first failure."""
    n = Counter()
    for c in cells:
        base = first_plan(rows, ref, c, "TA/X100", 1).get("clauses")
        if base is None:
            raise RuntimeError(f"TA/X100's first plan made nothing on {c}")
        for s in SEEDS:
            for a, u in UNTIGHT.items():
                if not same_plan(first_plan(rows, ref, c, a, s), first_plan(rows, ref, c, u, s)):
                    raise RuntimeError(f"{a}'s first plan is not {u}'s at seed {s} on {c}")
                n["same_first"] += 1
            for a, extra in (("TA/X100hf", 0), ("TA/X100hfp", pq[c])):
                if first_plan(rows, ref, c, a, s).get("clauses") != base + extra:
                    raise RuntimeError(f"{a}'s first master's clauses are not TA/X100's {'+ PQ ' if extra else ''}"
                                       f"at seed {s} on {c}")
                n["clauses"] += 1
    return dict(n)


def check_rows(rows, ref, cells=RV500, guards=GUARDS, proto=PROTO, pq=PQ, proto_first=PROTO_FIRST):
    """Every row's guards, the set of rows (one per task) and the guards across rows; raises on the first failure."""
    got = Counter(key(r) for r in rows)
    if set(got) != set(tasks(cells, guards, proto)) or set(got.values()) != {1}:
        raise RuntimeError("a row is missing or repeated")
    n = Counter()
    for r in rows:
        n.update(check_plan(r, ref, guards, proto, proto_first))
        n[f"{r['table']}_rows"] += 1
    n.update(check_across(rows, ref, cells, pq))
    n["rows"] = len(rows)
    return dict(n)


# ---------------------------------------------------------------- the draws
def draws(rows, rx_rows, rz_rows, rw_frows, cells=RV500):
    """(plan, fin) in RZ's form: plan[(cell, arm)] = {master seed: F300 at finish seed 1} of L/X100 and L/X30E
    (rl_noise500.draws: seed 1 RW's, the rest RZ's) and of this round's arms (TA/X100's seed 1 RX's); fin RZ's finish
    draws of RW's 21 rows. The guard rows give their rounds' values (guarded) and are not read."""
    plan, fin = N.draws(rz_rows, rw_frows, cells)
    for r in rx_rows:
        if r["arm"] == "TA/X100" and r["cell"] in cells:
            plan.setdefault((r["cell"], "TA/X100"), {})[1] = r["rungs"][str(PRIMARY)]["routed"]
    for r in rows:
        if r["cell"] in cells and r["arm"] in ARMS and (r["arm"], r["seed"]) not in OLD:
            plan.setdefault((r["cell"], r["arm"]), {})[r["seed"]] = r["f300"][str(FINISH_SEED)]["routed"]
    return {k: dict(sorted(v.items())) for k, v in plan.items()}, fin


def means(plan, fin, ceils, cells=RV500):
    """by[(cell, column)]: RZ's means (rl_noise500.means: the noise arms over their plan seeds, the rest over the
    finish seeds, Best6), this round's arms over their seeds, Best7 (Best6 and L/X100h), TA4 (the best of the four TA
    arms, a reading) and ALL* (RV's ceiling)."""
    by = N.means(plan, fin, cells)
    for c in cells:
        for a in ARMS:
            by[(c, a)] = float(np.mean(list(plan[(c, a)].values())))
        by[(c, "Best7")] = max(by[(c, "Best6")], by[(c, "L/X100h")])
        by[(c, "TA4")] = max(by[(c, a)] for a in TA_ARMS)
        by[(c, "ALL*")] = ceils[c]["ALL"]
    return by


# ---------------------------------------------------------------- gate
def decide(d):
    lifts = d["Dh"]["rel"] >= TH and d["Dh"]["lower"] > 0
    room = d["Rr7"]["rel"] >= TH and d["Rr7"]["lower"] > 0
    struct = d["S0"]["rel"] >= TH and d["S0"]["lower"] > 0
    closes = d["St"]["rel"] < TH
    rows = dict(i="lifts" if lifts else "no-lift", room="room-holds" if room else "room-thin",
                struct="no-structure" if not struct else "relaxation" if closes else "beyond")
    return rows, {"lifts": lifts, "room": room, "structure": struct, "closes": closes}


def gate(rows, rx_rows, rz_rows, rz_gate, rw_frows, ceils, rv_rows=(), cells=RV500):
    runs = {r["cell"]: r["runs"] for r in rw_frows}
    theta = TH * sum(runs[c] for c in cells)
    plan, fin = draws(rows, rx_rows, rz_rows, rw_frows, cells)
    by = means(plan, fin, ceils, cells)
    if any(by[(c, a)] != rz_gate["cells"][c][a] for c in cells for a in ROWS + ("Best6",)):
        raise RuntimeError("the means do not give RZ's")
    d = T._diffs(by, runs, cells, DIFFS)
    dec, checks = decide(d)
    out = {"threshold": TH, "theta": theta, "primary": PRIMARY, "seeds": list(SEEDS), "decision": dec,
           "checks": checks, "diffs": d, "sums": {a: sum(by[(c, a)] for c in cells) for a in COLS},
           "cells": {c: {a: by[(c, a)] for a in COLS} for c in cells},
           "draws": {c: {a: plan[(c, a)] for a in ARMS + ("L/X100",)} for c in cells}}
    out["readings"] = readings(rows, rx_rows, rz_rows, plan, by, runs, ceils, cells, rv_rows)
    return out


def calls_of(rows, rx_rows, rz_rows, rv_rows, cells):
    """[(cell, arm, seed, row)] of every plan the gate reads: this round's new rows, RX's TA/X100 at seed 1, RV's
    L/X100 at seed 1 and RZ's at seeds 2-9."""
    out = [(r["cell"], r["arm"], r["seed"], r) for r in rows
           if r["cell"] in cells and r["arm"] in ARMS and (r["arm"], r["seed"]) not in OLD]
    out += [(r["cell"], "TA/X100", 1, r) for r in rx_rows if r["arm"] == "TA/X100" and r["cell"] in cells]
    out += [(r["cell"], "L/X100", 1, r) for r in rv_rows if r["arm"] == "L/X100" and r["cell"] in cells]
    out += [(r["cell"], "L/X100", r["seed"], r) for r in rz_rows
            if r["type"] == "plan" and r["arm"] == "L/X100" and r["cell"] in cells and r["seed"] != 1]
    return out


def readings(rows, rx_rows, rz_rows, plan, by, runs, ceils, cells, rv_rows=()):
    """Not gates: the other differences; each arm's masters (the first against ALL*, the later ones against the state,
    statuses, det cost, seconds, sizes, the budget spent and the plans that stopped with budget left); the made sets of
    an h arm against its untightened arm's; the truth's reads; the rows' time and memory."""
    out = {"diffs": T._diffs(by, runs, cells, READ_DIFFS)}
    ms = {}
    for c, a, s, r in calls_of(rows, rx_rows, rz_rows, rv_rows, cells):
        p = r["path"]
        state = [r["start"]] + [x.get("routed") for x in p[:-1]]
        later = [(x["master"], st_) for x, st_ in zip(p[1:], state[1:])]
        ms[f"{c} {a} {s}"] = dict(
            calls=len(p), first=p[0]["master"], first_used=p[0]["used"], all_star=ceils[c]["ALL"],
            first_above_all=p[0]["master"] > ceils[c]["ALL"], later_below=sum(m < q for m, q in later),
            later_same=sum(m == q for m, q in later), later_above=sum(m > q for m, q in later),
            status=[x["master_status"] for x in p], status2=[x["status2"] for x in p], cost=r["cost"],
            master_s=sum(x["master_s"] for x in p), build_s=sum(x.get("build_s", 0.) for x in p),
            fill_rows=p[0].get("fill_rows"), fill_terms=p[0].get("fill_terms"), clauses=p[0].get("clauses"),
            attempts=len(r["attempts"]), budget=r["budget"], stopped_left=len(r["attempts"]) < r["budget"],
            state=r.get("state_runs", r.get("before_final_read")), f3=r["routed"], f300=plan[(c, a)][s],
            plan_s=r.get("plan_s"), task_s=r.get("task_s"), peak_mb=r.get("peak_mb"),
            truth_reads=r.get("truth_reads"))
    out["masters"] = ms
    mine = {key(r): r for r in rows}
    made = {}
    for c in cells:
        for s in SEEDS:
            for a in ("TA/X100hf", "TA/X100hfp"):
                if ("plan", c, a, s) in mine and ("plan", c, "TA/X100h", s) in mine:
                    x, y = set(mine[("plan", c, a, s)]["attempts"]), set(mine[("plan", c, "TA/X100h", s)]["attempts"])
                    made[f"{c} {a} {s} vs TA/X100h"] = dict(n=len(x), with_=len(x & y))
    out["made"] = made
    out["arms"] = {a: dict(sum=sum(by[(c, a)] for c in cells), cells={c: by[(c, a)] for c in cells},
                           draws={c: plan[(c, a)] for c in cells}) for a in ARMS + ("L/X100",)}
    out["time"] = {a: dict(rows=sum(r["arm"] == a for r in rows), task_s=sum(r["task_s"] for r in rows if r["arm"] == a),
                           task_s_max=max((r["task_s"] for r in rows if r["arm"] == a), default=0),
                           peak_mb_max=max(((r.get("peak_mb") or 0) for r in rows if r["arm"] == a), default=0),
                           f300_wall=sum(r["f300"][str(FINISH_SEED)]["wall"] for r in rows if r["arm"] == a),
                           f300_status=dict(Counter(r["f300"][str(FINISH_SEED)]["status"] for r in rows
                                                    if r["arm"] == a)))
                   for a in ARMS + ("L/X100",)}
    return out


# ---------------------------------------------------------------- the run
def run_tasks(out, q_infos, ref, workers=ARM_WORKERS, limit_s=LIMIT_S, cells=CELLS, guards=GUARDS, proto=PROTO,
              source="rv", task_fn=None, pool=None, poll=2., max_heavy=MAX_HEAVY, proto_first=PROTO_FIRST):
    """Every task in one pool of `workers` processes (at most max_heavy of HEAVY_CELL's in flight); each row's guards
    as it ends. task_fn and pool are the tests' (a pool with apply_async, terminate and the context manager)."""
    if max_heavy < 1:
        raise ValueError("at least one heavy task must be allowed in flight")
    task_fn = task_fn or _task
    t0 = time.perf_counter()
    queue = tasks(cells, guards, proto)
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
                    check_plan(r, ref, guards, proto, proto_first)
                except BaseException:
                    R.write(out / "rows.partial.json", rows)
                    pool.terminate()
                    raise
                y = r["f300"][str(FINISH_SEED)]
                print(f"ROW {r['cell']} {r['arm']} seed {r['seed']}: state {r['state_runs']} F3 {r['f3']['routed']} "
                      f"F{PRIMARY} {y['routed']}/{y['status'][0]} attempts {len(r['attempts'])}/{r['budget']} "
                      f"calls {len(r['path'])} cost {r['cost']:.0f} plan {r['plan_s']:.0f}s task {r['task_s']:.0f}s "
                      f"peak {r['peak_mb']} MB ({len(rows)}/{total}) elapsed={time.perf_counter() - t0:.0f}s",
                      flush=True)
            if (queue or inflight) and time.perf_counter() - t0 > limit_s:
                R.write(out / "rows.partial.json", rows)
                pool.terminate()
                raise RuntimeError(f"S3: the run passed {limit_s / 3600:.0f} h with {len(queue) + len(inflight)} "
                                   f"tasks left")
            time.sleep(poll)
    order = {key(t): i for i, t in enumerate(tasks(cells, guards, proto))}
    rows.sort(key=lambda r: order[key(r)])
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/sb-tighten500")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    if any(v[0] is None or v[1] is None for v in PROTO.values()):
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
        rv_rows, rw_frows = read(RV_OUT / "rows.json"), read(RW_OUT / "finish.json")
        rz_rows, rz_gate = read(RZ_OUT / "rows.json"), read(RZ_OUT / "gate.json")
        rx_rows, ceils, q_infos = read(RX_OUT / "rows.json"), read(RV_OUT / "ceiling.json"), read(RV_OUT / "q.json")
        ref = refs(rv_rows, rw_frows, rz_rows, rx_rows)
        t = time.perf_counter()
        rows = run_tasks(out, q_infos, ref)
        status["stages"]["tasks_s"] = time.perf_counter() - t
        R.write(out / "rows.json", rows)
        status["guards"]["rows"] = check_rows(rows, ref)
        print("ROWS DONE " + json.dumps(status["guards"]["rows"]), flush=True)
        g = gate(rows, rx_rows, rz_rows, rz_gate, rw_frows, ceils, rv_rows)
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
