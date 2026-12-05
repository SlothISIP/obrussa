"""RW: the environment's finish on RV's 21 end states at 500 runs (docs/orders/rw-finish500-order.md).

RV's finish (CP-SAT det 3, one worker, the state's solution as hint) ended UNKNOWN on all 21 rows of RV, so each row's
runs are the repaired trajectory's state. One official command runs every registered stage:
  finish  FINISH_WORKERS processes over the 21 (cell, row) tasks (RV's 18 arm rows and 3 OC rows): replay the row's
          attempts in RV's environment (rl_scale500.env_of), check that RV's finish gives the row's solution again,
          then finish the same state on every rung of the ladder (env.finish with final_det = d and nothing else
          changed: one CP-SAT worker, seed 1, the state's solution as hint, the visible candidates and revealed rows).
  gate    on the primary rung F300: Rr' = OC' - Best6' and D'_a = a' - L/X' with RV's planner costs, RV's decision
          table (room / cheap / steep) and the readings (every rung, the closure of V - runs, V and ALL*).
Nothing here learns and no arm is re-run: the finish runs once at an episode's end and no planner calls it, so a
replayed state is the end state of the same arm in the environment with another finish.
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

import rl_scale500 as S

E, O, R, RS, T, U = S.E, S.O, S.R, S.RS, S.T, S.U

RV_OUT = ROOT / "build/rv-scale500"
RV_FILES = ("rows.json", "rows.oracle.json", "visible.json", "ceiling.json", "gate.json", "run.json", "q.json")
RV500 = S.RV500
CELLS = S.CELLS                                                # largest l2 table first
ARMS = S.ARMS
ROWS = ARMS + ("OC",)
REF = S.REF
LADDER = (3, 10, 30, 100, 300)                                 # final_det of each rung
BASE_DET = 3                                                   # RV's finish (gen_env.Environment's default)
PRIMARY = 300                                                  # the rung of the decision
FINISH_WORKERS = 4                                             # one CP-SAT worker each
FINISH_LIMIT_S = 12 * 3600                                     # S3
TH, RHO = S.TH, S.RHO
PRESERVE = S.PRESERVE + (RV_OUT,)
STATUSES = ("OPTIMAL", "FEASIBLE", "UNKNOWN")
ENVS = {"rv": S.env_of, "ru": RS.env_of}                       # RV's 500-run cells; RU's 250-run cells (the smoke)


def read(path):
    return RS.read(path)


def rel(p):
    return S.rel(p)


def pin_paths():
    files = S.pin_paths() + [RV_OUT / n for n in RV_FILES] + [ROOT / "scripts/rl_finish500.py"]
    return list(dict.fromkeys(files))


def pins():
    return {rel(p): R.sha(p) for p in pin_paths()}


def tasks(cells=CELLS):
    """(cell, row): the cells in CELLS's order (largest first), then RV's arms and OC."""
    return [(c, a) for c in cells for a in ROWS]


def replay_of(rows, oc_rows):
    """What a task needs of RV's row: its attempts, its solution, the finish's status and its routed count."""
    out = {}
    for r in rows + oc_rows:
        out[(r["cell"], r["arm"])] = dict(attempts=[int(c) for c in r["attempts"]], sol=[int(c) for c in r["sol"]],
                                          status=r["final_read"]["status"], routed=r["routed"],
                                          before=r["before_final_read"], budget=r["budget"], runs=r["runs"])
    return out


# ---------------------------------------------------------------- worker
def _finish(task, x, ladder=LADDER, source="rv"):
    try:
        return _finish_body(task, x, ladder, source)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {task}: {e}") from None


def _finish_body(task, x, ladder=LADDER, source="rv"):
    cell, arm = task
    t0 = time.perf_counter()
    env = ENVS[source](cell)
    if env.final_det != BASE_DET:
        raise RuntimeError(f"the environment's finish is not det {BASE_DET} on {cell}")
    st = O.follow(env, x["attempts"])
    replay = dict(attempts_same=[int(c) for c in st.attempted] == x["attempts"], accepted=len(st.accepted),
                  refused=len(st.refused), visible=len(env.visible(st)), state_runs=len(st.sol),
                  replay_s=time.perf_counter() - t0)
    rungs = {}
    for d in ladder:
        env.final_det = float(d)
        final, info = env.finish(st)
        rungs[str(d)] = dict(det=d, routed=len(final.sol), status=info["status"], solver_routed=info["routed"],
                             bound=info["bound"], wall=info["wall"], total_s=info["total_s"],
                             legalized=info["legalized"], sol=[int(c) for c in final.sol])
    env.final_det = float(BASE_DET)
    return dict(cell=cell, arm=arm, runs=len(env.dc.runs), budget=env.budget, start=len(env.initial.sol),
                rv=dict(routed=x["routed"], status=x["status"], before=x["before"]),
                same_rv=rungs[str(BASE_DET)]["sol"] == x["sol"], replay=replay, rungs=rungs,
                task_s=time.perf_counter() - t0, peak_mb=S.peak_mb())


# ---------------------------------------------------------------- guards
def check_finish(frows, ladder=LADDER, cells=RV500):
    """The finish stage's guards; raises on the first failure and returns what each guard covered."""
    n = Counter()
    got = Counter((r["cell"], r["arm"]) for r in frows)
    if set(got) != {(c, a) for c in cells for a in ROWS} or set(got.values()) != {1}:
        raise RuntimeError("a row is missing or repeated")
    for r in frows:
        c, a = r["cell"], r["arm"]
        if not r["replay"]["attempts_same"]:
            raise RuntimeError(f"replaying {a}'s attempts did not give them again on {c}")
        n["replayed"] += 1
        if not r["same_rv"] or r["rungs"][str(BASE_DET)]["routed"] != r["rv"]["routed"]:
            raise RuntimeError(f"RV's finish does not give {a}'s solution again on {c}")
        n["same_rv"] += 1
        if sorted(int(k) for k in r["rungs"]) != sorted(ladder):
            raise RuntimeError(f"a rung is missing on {c} {a}")
        for k, y in r["rungs"].items():
            if y["legalized"] or y["status"] not in STATUSES:
                raise RuntimeError(f"an illegal finish at det {k} on {c} {a}")
            if y["routed"] < r["replay"]["state_runs"]:
                raise RuntimeError(f"a finish routed fewer runs than its state at det {k} on {c} {a}")
            n["finishes"] += 1
        vals = [r["rungs"][str(d)]["routed"] for d in sorted(ladder)]
        n["monotone"] += all(p <= q for p, q in zip(vals, vals[1:]))
        n["rows"] += 1
    return dict(n)


def mechanical(frows, cells=RV500):
    return {"every_row": sorted((r["cell"], r["arm"]) for r in frows) == sorted((c, a) for c in cells for a in ROWS),
            "replayed": all(r["replay"]["attempts_same"] for r in frows),
            "same_rv": all(r["same_rv"] for r in frows),
            "legal": all(not y["legalized"] for r in frows for y in r["rungs"].values()),
            "at_least_state": all(y["routed"] >= r["replay"]["state_runs"] for r in frows for y in r["rungs"].values())}


# ---------------------------------------------------------------- gate
def values(frows, ceils, d):
    """by[(cell, row)] = the runs at rung d, with Best6 and ALL*."""
    by = {}
    for r in frows:
        by[(r["cell"], r["arm"])] = r["rungs"][str(d)]["routed"]
    for c in {r["cell"] for r in frows}:
        by[(c, "ALL*")] = ceils[c]["ALL"]
        by[(c, "Best6")] = max(by[(c, a)] for a in ARMS)
    return by


def curve(by, runs, cost, cells):
    """RV's set values on one rung: sums, rho (RV's planner costs, unchanged), Rr and D_a with their lower bounds."""
    cols = ARMS + ("Best6", "OC", "ALL*")
    costs = {a: sum(cost[c][a] for c in cells) for a in ARMS}
    return dict(runs=sum(runs[c] for c in cells), sums={a: sum(by[(c, a)] for c in cells) for a in cols}, costs=costs,
                rho={a: costs[a] / costs[REF] for a in ARMS},
                diffs=T._diffs(by, runs, cells, {"Rr": ("OC", "Best6"),
                                                 **{f"{a}-{REF}": (a, REF) for a in ARMS if a != REF}}))


def decide(s):
    d = s["diffs"]
    room = d["Rr"]["rel"] >= TH and d["Rr"]["lower"] > 0
    cheap = [a for a in ARMS if a != REF and s["rho"][a] <= RHO and -d[f"{a}-{REF}"]["rel"] < TH]
    return ("room" if room else "cheap" if cheap else "steep"), {"room": room, "cheap": cheap}


def gate(frows, ceils, vis, rv_gate, ladder=LADDER, primary=PRIMARY, cells=RV500):
    runs = {r["cell"]: r["runs"] for r in frows}
    cost = rv_gate["cell_costs"]
    rungs = {}
    for d in ladder:
        by = values(frows, ceils, d)
        s = curve(by, runs, cost, cells)
        row, checks = decide(s)
        rungs[str(d)] = dict(s, decision=row, checks=checks, cells={c: {a: by[(c, a)] for a in ARMS + (
            "Best6", "OC", "ALL*")} for c in cells}, readings=rung_readings(frows, by, vis, runs, d, cells))
    p = rungs[str(primary)]
    out = {"threshold": TH, "rho": RHO, "primary": primary, "ladder": list(ladder), "decision": p["decision"],
           "checks": p["checks"], "sets": {"RV500": {k: p[k] for k in ("runs", "sums", "costs", "rho", "diffs")}},
           "cells": p["cells"], "rungs": rungs}
    out["readings"] = readings(frows, rungs, vis, runs, ladder, primary, cells)
    return out


def rung_readings(frows, by, vis, runs, d, cells):
    """Not gates, on one rung: the oracle's room over L/X, ALL*'s room, the gain over RV's finish, the closure of
    V - runs, V - runs left, the finish's statuses and wall, rows above V and above ALL*."""
    k = str(d)
    v = {(c, a): vis[c]["visible"][a]["V"] for c in cells for a in ROWS}
    base = {(r["cell"], r["arm"]): r["rungs"][str(BASE_DET)]["routed"] for r in frows}
    gap = sum(v[x] - base[x] for x in base)
    gain = {a: sum(by[(c, a)] - base[(c, a)] for c in cells) for a in ROWS}
    rows = [r for r in frows if r["cell"] in cells]
    return dict(diffs=T._diffs(by, runs, cells, {"Rx": ("OC", REF), "ALL*-Best6": ("ALL*", "Best6"),
                                                 "ALL*-OC": ("ALL*", "OC")}),
                gain=gain, gain_total=sum(gain.values()), gap=gap,
                closure=(sum(gain.values()) / gap) if gap else None,
                closure_arm={a: (gain[a] / g) if (g := sum(v[(c, a)] - base[(c, a)] for c in cells)) else None
                             for a in ROWS},
                left={a: sum(v[(c, a)] - by[(c, a)] for c in cells) for a in ROWS},
                status=dict(Counter(r["rungs"][k]["status"] for r in rows)),
                wall_s=sum(r["rungs"][k]["wall"] for r in rows), wall_max=max(r["rungs"][k]["wall"] for r in rows),
                above_V=sorted([r["cell"], r["arm"]] for r in rows if r["rungs"][k]["routed"] > v[(r["cell"], r["arm"])]),
                above_all=sorted([r["cell"], r["arm"]] for r in rows if r["rungs"][k]["routed"] > by[(r["cell"], "ALL*")]),
                best6_from={c: [a for a in ARMS if by[(c, a)] == by[(c, "Best6")]] for c in cells})


def readings(frows, rungs, vis, runs, ladder, primary, cells):
    """Not gates: V's sums and differences (RV's), the frontier on the primary rung, monotonicity over the ladder and
    the replay's sizes."""
    v = {(c, a): vis[c]["visible"][a]["V"] for c in cells for a in ROWS}
    for c in cells:
        v[(c, "Best6")] = max(v[(c, a)] for a in ARMS)
    p = rungs[str(primary)]
    mono = [[r["cell"], r["arm"]] for r in frows
            if any(r["rungs"][str(a)]["routed"] > r["rungs"][str(b)]["routed"] for a, b in zip(ladder, ladder[1:]))]
    return dict(visible=dict(sums={a: sum(v[(c, a)] for c in cells) for a in ROWS + ("Best6",)},
                             diffs=T._diffs(v, runs, cells, {"Rr": ("OC", "Best6"), "Rx": ("OC", REF)})),
                frontier=U.frontier({a: (p["costs"][a], p["sums"][a]) for a in ARMS}),
                not_monotone=sorted(mono),
                sizes={f"{r['cell']} {r['arm']}": dict(visible=r["replay"]["visible"], accepted=r["replay"]["accepted"],
                                                       task_s=r["task_s"], peak_mb=r["peak_mb"]) for r in frows})


# ---------------------------------------------------------------- stages
def stage_finish(out, cells, replay, workers=FINISH_WORKERS, limit_s=FINISH_LIMIT_S, ladder=LADDER):
    t0 = time.perf_counter()
    frows = []
    todo = tasks(cells)
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        hs = {pool.apply_async(_finish, (t, replay[t], ladder)): t for t in todo}
        pending = dict(hs)
        while pending:
            for h in [h for h in pending if h.ready()]:
                t = pending.pop(h)
                r = h.get()
                frows.append(r)
                print(f"FINISH {t[0]} {t[1]}: " + " ".join(f"{k}:{y['routed']}/{y['status'][0]}/{y['wall']:.0f}s"
                                                          for k, y in r["rungs"].items())
                      + f" peak {r['peak_mb']} MB ({len(frows)}/{len(todo)}) elapsed={time.perf_counter() - t0:.0f}s",
                      flush=True)
            if pending and time.perf_counter() - t0 > limit_s:
                R.write(out / "finish.partial.json", frows)
                pool.terminate()
                raise RuntimeError(f"S3: the finish stage passed {limit_s / 3600:.0f} h with {len(pending)} tasks left")
            time.sleep(2)
    frows.sort(key=lambda r: (RV500.index(r["cell"]), ROWS.index(r["arm"])))
    R.write(out / "finish.json", frows)
    counts = check_finish(frows, ladder, cells=tuple(c for c in RV500 if c in cells))
    print("FINISH DONE " + json.dumps(counts), flush=True)
    return frows, counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/rw-finish500")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    out.mkdir(exist_ok=False)
    before = pins()
    preserved = {rel(q): R.sha(q) for d in PRESERVE for q in d.rglob("*") if q.is_file()}
    R.write(out / "inputs.json", before)
    R.write(out / "preserved.json", preserved)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "changed": [], "preserved_changed": [], "stages": {}, "guards": {}}
    try:
        rows, oc_rows = read(RV_OUT / "rows.json"), read(RV_OUT / "rows.oracle.json")
        ceils, vis, rv_gate = read(RV_OUT / "ceiling.json"), read(RV_OUT / "visible.json"), read(RV_OUT / "gate.json")
        t = time.perf_counter()
        frows, status["guards"]["finish"] = stage_finish(out, CELLS, replay_of(rows, oc_rows))
        status["stages"]["finish_s"] = time.perf_counter() - t
        g = gate(frows, ceils, vis, rv_gate)
        g["checks_mechanical"] = mechanical(frows)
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
