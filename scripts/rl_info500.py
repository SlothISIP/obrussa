"""RX: the information and the structure of the oracle's room at 500 runs (docs/orders/rx-info500-order.md).

RW found the oracle OC +18 runs over the best of RV's six non-learned planners per cell once the environment's finish
is CP-SAT det 300 (F300). OC knows the u1 truth and plans the fewest new candidates for ALL*. This driver splits that
room on the same three cells (RV500) by giving RU's planners X100 and X30E the truth (RT's table TA: the u1 verdict
for a pair of existing candidates, the slots without a u1 candidate dropped; a learned lookup raises):
  arms   ARM_WORKERS processes over 8 tasks: TA/X100 and TA/X30E on the three cells, and the guard rows L/X100 and
         L/X30E on GUARD_CELL (RV's L table from RV's q stage, sha256-checked). A task runs the planner in RV's
         environment (rl_scale500.env_of), the environment's finish (det 3, RV's), and then RW's ladder on the same end
         state (env.final_det = d for d in LADDER: one CP-SAT worker, seed 1, the state's solution as hint).
         Guards on each row as it ends: legal, in budget, no repeat, RV's start, a capped plan within the budget left, a
         second stage keeps the runs, the cost is the calls'; F3 is the run's own finish; every finish is legal and at
         least the state; a TA row never tries an absent slot, reads the truth only and its truth agrees with every
         revealed row; a guard row is RV's row (attempts and solution) and RW's finish on every rung.
  gate   on the primary rung F300, with RW's rows for the six L arms and OC: the information share I' = T2' - L2' and
         the structure share S' = OC' - T2', where L2 / T2 are the per-cell best of {X100, X30E} on table L / TA;
         the decision row (both / info / structure / thin) and the readings on every rung.
Nothing here learns. The TA arms and OC read the u1 pool and table (measurement only, as RQ, RS and RT).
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

import rl_finish500 as F

S = F.S
E, O, R, RS, T, U, C, P, V = S.E, S.O, S.R, S.RS, S.T, S.U, S.C, S.P, S.V

RV_OUT = F.RV_OUT
RV_FILES = F.RV_FILES + tuple(f"q/{c}.npz" for c in S.RV500)
RW_OUT = ROOT / "build/rw-finish500"
RW_FILES = ("finish.json", "gate.json", "run.json", "inputs.json")
RT_OUT = U.RT_OUT                                              # RT's L tables of RU's 250-run cells (the smoke)
RV500 = S.RV500
CELLS = ("f3-n500-s9", "f5-n500-s9", "f1-n500-s9")             # RV's longest L/X100 and L/X30E tasks first
assert sorted(CELLS) == sorted(RV500)
PLANNERS = ("X100", "X30E")
TA_ARMS = tuple(f"TA/{p}" for p in PLANNERS)
L_PAIR = tuple(f"L/{p}" for p in PLANNERS)
L_ARMS = S.ARMS                                                # RV's six arms (RW's rows)
GUARD_CELL = "f1-n500-s9"                                      # the cell whose L/X100 and L/X30E rows are re-run
LADDER, BASE_DET, PRIMARY = F.LADDER, F.BASE_DET, F.PRIMARY
ARM_WORKERS = 4
ARMS_LIMIT_S = 16 * 3600                                       # S3
TH = S.TH
FOUND = S.FOUND
STATUSES = F.STATUSES
PRESERVE = F.PRESERVE + (RW_OUT,)
ENVS = {"rv": S.env_of, "ru": RS.env_of}                       # RV's 500-run cells; RU's 250-run cells (the smoke)
Q_DIRS = {"rv": RV_OUT, "ru": RT_OUT}
DIFFS = {"I": ("T2", "L2"), "S": ("OC", "T2"), "R2": ("OC", "L2"),
         **{f"I_{p}": (f"TA/{p}", f"L/{p}") for p in PLANNERS}, **{f"S_{p}": ("OC", f"TA/{p}") for p in PLANNERS},
         "Rr": ("OC", "Best6"), "T2-Best6": ("T2", "Best6"), "OC-Best8": ("OC", "Best8"), "ALL*-T2": ("ALL*", "T2")}
COLS = L_ARMS + TA_ARMS + ("OC", "ALL*", "Best6", "L2", "T2", "Best8")


def read(path):
    return RS.read(path)


def rel(p):
    return S.rel(p)


def pin_paths():
    files = S.pin_paths() + [RV_OUT / n for n in RV_FILES] + [RW_OUT / n for n in RW_FILES]
    files += [ROOT / "scripts/rl_finish500.py", ROOT / "scripts/rl_info500.py"]
    return list(dict.fromkeys(files))


def pins():
    return {rel(p): R.sha(p) for p in pin_paths()}


def tasks(cells=CELLS, guard=GUARD_CELL):
    """(cell, arm): the TA arms of the first cell (RV's longest tasks), the two guard rows, then the TA arms of the
    other cells in CELLS's order."""
    first, rest = cells[:1], cells[1:]
    return ([(c, a) for c in first for a in TA_ARMS] + [(guard, a) for a in L_PAIR]
            + [(c, a) for c in rest for a in TA_ARMS])


# ---------------------------------------------------------------- the planner
def plan_run(env, meta, qtab, planner, drop=()):
    """gen_omcost.plan_run with the slots `drop` left out of the master, as gen_omplan.plan_run drops them (RT's TA):
    (the last state, the path)."""
    spec = C.ARMS[planner]
    k = C.E.Known(env, meta, qtab)
    for c in drop:
        if c in k.X:
            k.X.remove(c)
            extra = k.extras_of.get(k.run_of[c])
            if extra and c in extra:
                extra.remove(c)
    path = []
    try:
        with C.L.learned():
            if spec["rule"] is None:
                P.gen_om_x(k, env.budget, C.TAU, spec["det"], C.SDET, spec["cap"], spec["det2"], path=path)
            else:
                C.gen_om_r(k, env.budget, C.TAU, spec["det"], C.SDET, spec["cap"], spec["det2"], spec["rule"],
                           path=path)
    except C.E.BudgetDone:
        pass
    return k.state, path


# ---------------------------------------------------------------- worker
def _arm(task, q_info, ladder=LADDER, source="rv"):
    try:
        return _arm_body(task, q_info, ladder, source)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {task}: {e}") from None


def _arm_body(task, q_info, ladder=LADDER, source="rv"):
    cell, arm = task
    table, planner = arm.split("/")
    t0 = time.perf_counter()
    env = ENVS[source](cell)
    if env.final_det != BASE_DET:
        raise RuntimeError(f"the environment's finish is not det {BASE_DET} on {cell}")
    meta = E.D.N3.Meta(env.dc)
    gone = O.absent(env)
    if table == "L":
        qtab, drop = T.read_q(Q_DIRS[source] / "q" / f"{cell}.npz", q_info["sha256"]), ()
    elif table == "TA":
        qtab, drop = O.Truth(env, P.NoLearned()), gone
    else:
        raise RuntimeError(f"no table {table}")
    env.work = Counter()
    t = time.perf_counter()
    st, path = plan_run(env, meta, qtab, planner, drop)
    plan_s = time.perf_counter() - t
    final, read_ = env.finish(st)
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="planner", cell=cell, arm=arm,
               table=table, planner=planner)
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    row["path"] = path
    row["cost"] = S.path_cost(planner, path)
    row["plan_s"] = plan_s
    row["absent"] = len(gone)
    row["absent_tried"] = len(set(st.attempted) & set(gone))
    if table == "TA":
        row["lookups"] = dict(qtab.n)
        row["agree_pairs"], row["agree_bad"] = O.truth_agrees(env, st, qtab)
    row["state_runs"] = len(st.sol)
    row["visible_n"] = len(env.visible(st))
    rungs = {}
    for d in ladder:
        env.final_det = float(d)
        fin, info = env.finish(st)
        rungs[str(d)] = dict(det=d, routed=len(fin.sol), status=info["status"], solver_routed=info["routed"],
                             bound=info["bound"], wall=info["wall"], total_s=info["total_s"],
                             legalized=info["legalized"], sol=[int(c) for c in fin.sol])
    env.final_det = float(BASE_DET)
    row["rungs"] = rungs
    row["same_f3"] = (rungs[str(BASE_DET)]["sol"] == [int(c) for c in final.sol]
                      and rungs[str(BASE_DET)]["routed"] == row["routed"])
    row["task_s"] = time.perf_counter() - t0
    row["peak_mb"] = S.peak_mb()
    return row


# ---------------------------------------------------------------- guards
def check_row(r, rv_rows, rw_frows, ladder=LADDER):
    """The guards of one row; raises on the first failure and returns what each guard covered."""
    n = Counter()
    c, a = r["cell"], r["arm"]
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
    capped = S.spec(r["planner"])["cap"]
    for x in r["path"]:
        if capped and x.get("retry") != C.RELAX:
            if x["used"] > x["left"]:
                raise RuntimeError(f"a capped plan used more than the budget left on {c}")
            n["capped_plans"] += 1
        if x["status2"] is not None and x["used2"] is not None and x["master"] < x["runs1"]:
            raise RuntimeError(f"a second stage routed fewer runs than its first on {c}")
        n["second_stage"] += x["status2"] is not None
    if r["cost"] != S.path_cost(r["planner"], r["path"]):
        raise RuntimeError(f"{a}'s cost is not its calls' on {c}")
    if not r["same_f3"]:
        raise RuntimeError(f"the ladder's det {BASE_DET} is not {a}'s own finish on {c}")
    n["same_f3"] += 1
    if sorted(int(k) for k in r["rungs"]) != sorted(ladder):
        raise RuntimeError(f"a rung is missing on {c} {a}")
    for k, y in r["rungs"].items():
        if y["legalized"] or y["status"] not in STATUSES:
            raise RuntimeError(f"an illegal finish at det {k} on {c} {a}")
        if y["routed"] < r["state_runs"]:
            raise RuntimeError(f"a finish routed fewer runs than its state at det {k} on {c} {a}")
        n["finishes"] += 1
    vals = [r["rungs"][str(d)]["routed"] for d in sorted(ladder)]
    n["monotone"] += all(p <= q for p, q in zip(vals, vals[1:]))
    if r["table"] == "TA":
        if r["absent_tried"] or r["refused"]:
            raise RuntimeError(f"{a} tried a slot with no u1 candidate on {c}")
        if r["agree_bad"] or not r["agree_pairs"] or not r["lookups"].get("truth") or r["lookups"].get("learned"):
            raise RuntimeError(f"{a}'s truth disagrees with revealed rows or was not read on {c}")
        n["truth_pairs"] += r["agree_pairs"]
        n["ta"] += 1
    else:
        ref = rv[(c, a)]
        if not RS.same_run(r, ref) or r["routed"] != ref["routed"]:
            raise RuntimeError(f"{a} does not reproduce RV's row on {c}")
        n["same_rv"] += 1
        if any(r["rungs"][k]["sol"] != y["sol"] or r["rungs"][k]["routed"] != y["routed"]
               for k, y in rw[(c, a)]["rungs"].items()) or set(r["rungs"]) != set(rw[(c, a)]["rungs"]):
            raise RuntimeError(f"{a}'s ladder is not RW's on {c}")
        n["same_rw"] += 1
    return n


def check_arms(rows, rv_rows, rw_frows, cells=RV500, guard=GUARD_CELL, ladder=LADDER):
    """Every row's guards, the set of rows and the escalated first plans; raises on the first failure."""
    n = Counter()
    want = {(c, a) for c in cells for a in TA_ARMS} | {(guard, a) for a in L_PAIR}
    got = Counter((r["cell"], r["arm"]) for r in rows)
    if set(got) != want or set(got.values()) != {1}:
        raise RuntimeError("a row is missing or repeated")
    for r in rows:
        n.update(check_row(r, rv_rows, rw_frows, ladder))
    mine = {(r["cell"], r["arm"]): r for r in rows}
    for c in cells:
        first = mine[(c, "TA/X100")]["path"][0]
        for x in mine[(c, "TA/X30E")]["path"]:
            if x["made"] == 0 and x.get("det") == C.ARMS["X100"]["det"]:
                if not U._same(x, first):
                    raise RuntimeError(f"TA/X30E's first plan at det 100 is not TA/X100's first plan on {c}")
                n["escalated_first"] += 1
    n["rows"] = len(rows)
    return dict(n)


def mechanical(rows, cells=RV500, guard=GUARD_CELL):
    want = sorted([(c, a) for c in cells for a in TA_ARMS] + [(guard, a) for a in L_PAIR])
    ta = [r for r in rows if r["table"] == "TA"]
    return {"every_row": sorted((r["cell"], r["arm"]) for r in rows) == want,
            "legal_budget_no_repeat": all(RS.mechanical_ok(r) for r in rows),
            "same_f3": all(r["same_f3"] for r in rows),
            "legal": all(not y["legalized"] for r in rows for y in r["rungs"].values()),
            "at_least_state": all(y["routed"] >= r["state_runs"] for r in rows for y in r["rungs"].values()),
            "truth_only": all(not r["absent_tried"] and not r["refused"] and not r["agree_bad"]
                              and not r["lookups"].get("learned") for r in ta)}


# ---------------------------------------------------------------- gate
def values(rows, rw_frows, ceils, d, cells=RV500):
    """by[(cell, column)] at rung d: RW's six L arms and OC, this round's TA arms, ALL* and the per-cell bests."""
    by = {}
    for r in rw_frows:
        by[(r["cell"], r["arm"])] = r["rungs"][str(d)]["routed"]
    for r in rows:
        if r["table"] == "TA":
            by[(r["cell"], r["arm"])] = r["rungs"][str(d)]["routed"]
    for c in cells:
        by[(c, "ALL*")] = ceils[c]["ALL"]
        by[(c, "Best6")] = max(by[(c, a)] for a in L_ARMS)
        by[(c, "L2")] = max(by[(c, a)] for a in L_PAIR)
        by[(c, "T2")] = max(by[(c, a)] for a in TA_ARMS)
        by[(c, "Best8")] = max(by[(c, "Best6")], by[(c, "T2")])
    return by


def decide(d):
    info = d["I"]["rel"] >= TH and d["I"]["lower"] > 0
    struct = d["S"]["rel"] >= TH and d["S"]["lower"] > 0
    row = "both" if info and struct else "info" if info else "structure" if struct else "thin"
    return row, {"info": info, "structure": struct}


def gate(rows, rw_frows, ceils, rv_gate, ladder=LADDER, primary=PRIMARY, cells=RV500):
    runs = {r["cell"]: r["runs"] for r in rw_frows}
    rungs = {}
    for d in ladder:
        by = values(rows, rw_frows, ceils, d, cells)
        diffs = T._diffs(by, runs, cells, DIFFS)
        row, checks = decide(diffs)
        rungs[str(d)] = dict(runs=sum(runs[c] for c in cells), sums={a: sum(by[(c, a)] for c in cells) for a in COLS},
                             diffs=diffs, decision=row, checks=checks,
                             cells={c: {a: by[(c, a)] for a in COLS} for c in cells},
                             readings=rung_readings(rows, by, d, cells))
    p = rungs[str(primary)]
    out = {"threshold": TH, "primary": primary, "ladder": list(ladder), "decision": p["decision"],
           "checks": p["checks"], "sets": {"RV500": {k: p[k] for k in ("runs", "sums", "diffs")}},
           "cells": p["cells"], "rungs": rungs}
    out["readings"] = readings(rows, rw_frows, rungs, rv_gate, ladder, primary, cells)
    return out


def rung_readings(rows, by, d, cells):
    """Not gates, on one rung: the TA rows' statuses and wall, the per-cell bests' arms, the TA rows above OC and above
    ALL*."""
    k = str(d)
    ta = [r for r in rows if r["table"] == "TA" and r["cell"] in cells]
    return dict(status=dict(Counter(r["rungs"][k]["status"] for r in ta)),
                wall_s=sum(r["rungs"][k]["wall"] for r in ta), wall_max=max(r["rungs"][k]["wall"] for r in ta),
                above_oc=sorted([r["cell"], r["arm"]] for r in ta if r["rungs"][k]["routed"] > by[(r["cell"], "OC")]),
                above_all=sorted([r["cell"], r["arm"]] for r in ta
                                 if r["rungs"][k]["routed"] > by[(r["cell"], "ALL*")]),
                t2_from={c: [a for a in TA_ARMS if by[(c, a)] == by[(c, "T2")]] for c in cells},
                l2_from={c: [a for a in L_PAIR if by[(c, a)] == by[(c, "L2")]] for c in cells},
                best8_from={c: [a for a in L_ARMS + TA_ARMS if by[(c, a)] == by[(c, "Best8")]] for c in cells})


def readings(rows, rw_frows, rungs, rv_gate, ladder, primary, cells):
    """Not gates: the TA planners' master statistics and costs beside RV's L costs, the truth's lookups, the absent
    slots, the attempted kinds, monotonicity over the ladder, the guard rows' wall beside RV's, the decision by rung."""
    m = {}
    for a in TA_ARMS:
        rs_ = [r for r in rows if r["arm"] == a and r["cell"] in cells]
        calls = [x for r in rs_ for x in r["path"]]
        m[a] = dict(cost=sum(r["cost"] for r in rs_), cost_L=sum(rv_gate["cell_costs"][c][a.replace("TA/", "L/")]
                                                                  for c in cells),
                    cell_cost={r["cell"]: r["cost"] for r in rs_},
                    master_s=sum(x["master_s"] for x in calls), plan_s=sum(r["plan_s"] for r in rs_),
                    task_s=sum(r["task_s"] for r in rs_), task_s_max=max(r["task_s"] for r in rs_),
                    peak_mb_max=max((r.get("peak_mb") or 0) for r in rs_), calls=len(calls),
                    retries=dict(Counter(x["retry"] for x in calls if x.get("retry"))),
                    status=dict(Counter(x["master_status"] for x in calls)),
                    status2=dict(Counter(x["status2"] for x in calls if x["status2"] is not None)),
                    attempts=sum(len(r["attempts"]) for r in rs_), unspent=sum(r["budget"] - len(r["attempts"]) for r in rs_),
                    stopped_left=sum(len(r["attempts"]) < r["budget"] for r in rs_),
                    lookups=dict(sum((Counter(r["lookups"]) for r in rs_), Counter())),
                    truth_pairs=sum(r["agree_pairs"] for r in rs_),
                    kinds=dict(sum((Counter(r["kinds"]) for r in rs_), Counter())))
    mono = [[r["cell"], r["arm"]] for r in rows
            if any(r["rungs"][str(a)]["routed"] > r["rungs"][str(b)]["routed"] for a, b in zip(ladder, ladder[1:]))]
    return dict(master=m, not_monotone=sorted(mono),
                absent={c: next(r["absent"] for r in rows if r["cell"] == c) for c in cells},
                sizes={f"{r['cell']} {r['arm']}": dict(attempts=len(r["attempts"]), visible=r["visible_n"],
                                                       state_runs=r["state_runs"], plan_s=r["plan_s"],
                                                       task_s=r["task_s"], peak_mb=r["peak_mb"]) for r in rows},
                decisions={k: y["decision"] for k, y in rungs.items()})


# ---------------------------------------------------------------- stages
def stage_arms(out, cells, q_infos, rv_rows, rw_frows, workers=ARM_WORKERS, limit_s=ARMS_LIMIT_S, ladder=LADDER,
               guard=GUARD_CELL, source="rv"):
    t0 = time.perf_counter()
    rows = []
    todo = tasks(cells, guard)
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        hs = {pool.apply_async(_arm, (t, q_infos.get(t[0]), ladder, source)): t for t in todo}
        pending = dict(hs)
        while pending:
            for h in [h for h in pending if h.ready()]:
                t = pending.pop(h)
                r = h.get()
                rows.append(r)
                try:
                    check_row(r, rv_rows, rw_frows, ladder)
                except RuntimeError:
                    R.write(out / "rows.partial.json", rows)
                    pool.terminate()
                    raise
                print(f"ARM {t[0]} {r['arm']}: " + " ".join(f"{k}:{y['routed']}/{y['status'][0]}/{y['wall']:.0f}s"
                                                         for k, y in r["rungs"].items())
                      + f" attempts {len(r['attempts'])}/{r['budget']} calls {len(r['path'])} cost {r['cost']:.0f} "
                        f"plan {r['plan_s']:.0f}s task {r['task_s']:.0f}s peak {r['peak_mb']} MB "
                        f"({len(rows)}/{len(todo)}) elapsed={time.perf_counter() - t0:.0f}s", flush=True)
            if pending and time.perf_counter() - t0 > limit_s:
                R.write(out / "rows.partial.json", rows)
                pool.terminate()
                raise RuntimeError(f"S3: the arms stage passed {limit_s / 3600:.0f} h with {len(pending)} tasks left")
            time.sleep(2)
    order = [(c, a) for c in RV500 for a in L_PAIR + TA_ARMS]
    rows.sort(key=lambda r: order.index((r["cell"], r["arm"])))
    R.write(out / "rows.json", rows)
    counts = check_arms(rows, rv_rows, rw_frows, tuple(c for c in RV500 if c in cells), guard, ladder)
    print("ARMS DONE " + json.dumps(counts), flush=True)
    return rows, counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/rx-info500")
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
        ceils, rv_gate, q_infos = read(RV_OUT / "ceiling.json"), read(RV_OUT / "gate.json"), read(RV_OUT / "q.json")
        t = time.perf_counter()
        rows, status["guards"]["arms"] = stage_arms(out, CELLS, q_infos, rv_rows, rw_frows)
        status["stages"]["arms_s"] = time.perf_counter() - t
        g = gate(rows, rw_frows, ceils, rv_gate)
        g["checks_mechanical"] = mechanical(rows)
        g["guards"] = status["guards"]
        R.write(out / "gate.json", g)
        if not all(g["checks_mechanical"].values()):
            raise RuntimeError("mechanical check failed: " + json.dumps(g["checks_mechanical"]))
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
