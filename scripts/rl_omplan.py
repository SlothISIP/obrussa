"""RT: stronger non-learned OM planners on N-7's five open 250-run cells in RJ's environment
(docs/orders/rt-omplan-order.md).

One official command runs every registered stage:
  q      one process per cell: N-4's frozen table over U (n6_demand.q_table, as RS), written once to out/q/<cell>.npz
         so that every OM-L arm of the cell reads the same table.
  arms   ARM_WORKERS processes over the 50 (cell, table, planner) tasks, the longest planners first. A task runs OM in
         the environment with rl/gen_omplan.plan_run, the environment's finish, then the visible-set reading.
         Tables: L (N-4's, loaded from q) and TA (the u1 truth, the slots without a u1 candidate dropped; a learned
         lookup raises). Guards: both base arms equal RS's rows; every arm shares the start; TA never tries an absent
         slot and its truth agrees with every revealed row; a capped plan never uses more than the budget left.
  gate   G, Rx, Mx, Ix on D250 against RS's OC and ALL* (pinned), the decision row and the readings.
None of the planners learns. OM-TA's arms read the u1 table (measurement only, as RQ and RS).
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

import gen_env as E
import gen_div as V
import gen_omplan as P
import gen_oracle as O
import rl_generation as R
import rl_oracle250 as S
import rl_search as RS

RS_OUT = ROOT / "build/rs-oracle250-1120"
RS_FILES = ("rows.prepare.json", "rows.ceiling.json", "ceiling.json", "prepare.json", "gate.json", "run.json")
PRESERVE = S.PRESERVE + (RS_OUT,)
D250, CELLS = S.D250, S.CELLS
TABLES = ("L", "TA")
PLANNERS = ("base", "S", "C", "F", "X")
ARMS = tuple(f"{t}/{p}" for t in TABLES for p in PLANNERS)
NAME = {"L": "OM-L", "TA": "OM-TA"}
WEIGHT = {"X": 4, "S": 3, "F": 2, "C": 1, "base": 0}       # the longest tasks first
Q_WORKERS = 5
ARM_WORKERS = 10
TH = S.TH
DIFFS = {"G": ("L/X", "L/base"), "Rx": ("OC", "L/X"), "Mx": ("OC", "TA/X"), "Ix": ("TA/X", "L/X")}
FOUND = "U1_ABSENT_OR_DUP"


def read(path):
    return RS.read(path)


def pins():
    files = dict(S.pins())
    for n in RS_FILES:
        p = RS_OUT / n
        files[str(p.relative_to(ROOT)).replace("\\", "/")] = R.sha(p)
    return files


def tasks(cells=CELLS):
    """(cell, table, planner), the longest planners first, then the cells in CELLS's order (largest table first)."""
    out = [(c, t, p) for p in PLANNERS for c in cells for t in TABLES]
    return sorted(out, key=lambda x: (-WEIGHT[x[2]], cells.index(x[0]), TABLES.index(x[1])))


# ---------------------------------------------------------------- the q table
def q_path(out, cell):
    return out / "q" / f"{cell}.npz"


def write_q(path, qtab):
    keys = np.fromiter(qtab.keys(), np.int64, len(qtab))
    vals = np.fromiter(qtab.values(), np.float64, len(qtab))
    with open(path, "xb") as f:
        np.savez(f, keys=keys, vals=vals)
    return R.sha(path)


def read_q(path, digest):
    if R.sha(path) != digest:
        raise RuntimeError(f"the q table {path.name} is not the one the q stage wrote")
    z = np.load(path)
    return dict(zip(z["keys"].tolist(), z["vals"].tolist()))


def _q(cell, out):
    try:
        t0 = time.perf_counter()
        env = RS.env_of(cell)
        meta = E.D.N3.Meta(env.dc)
        qtab, info = E.D.q_table(env.dc, meta)
        digest = write_q(q_path(out, cell), qtab)
        return dict(cell=cell, sha256=digest, model=info["model"]["id"], U=info["U"], n=len(qtab),
                    wall_s=time.perf_counter() - t0)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {cell}: {e}") from None


# ---------------------------------------------------------------- an arm
def _arm(task, q_info, out):
    try:
        return _arm_body(task, q_info, out)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {task}: {e}") from None


def _arm_body(task, q_info, out):
    cell, table, planner = task
    t0 = time.perf_counter()
    env = RS.env_of(cell)
    meta = E.D.N3.Meta(env.dc)
    gone = O.absent(env)
    if table == "L":
        qtab, drop = read_q(q_path(out, cell), q_info["sha256"]), ()
    else:
        qtab, drop = O.Truth(env, P.NoLearned()), gone
    env.work = Counter()
    t = time.perf_counter()
    st, path = P.plan_run(env, meta, qtab, planner, drop)
    final, read_ = env.finish(st)
    arm = f"{table}/{planner}"
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="planner", cell=cell, arm=arm,
               table=table, planner=planner)
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    row["path"] = path
    row["absent_tried"] = len(set(st.attempted) & set(gone))
    if table == "TA":
        row["lookups"] = dict(qtab.n)
        row["agree_pairs"], row["agree_bad"] = O.truth_agrees(env, st, qtab)
    if read_["status"] == "OPTIMAL":
        row["visible"] = dict(V=len(final.sol), by="finish")
    else:
        v, vi = O.visible_best(env, final)
        row["visible"] = dict(V=v, by=vi["status"], legalized=vi["legalized"], wall_s=vi["wall_s"])
    row["task_s"] = time.perf_counter() - t0
    return row


# ---------------------------------------------------------------- guards
def check_q(q_infos, rs_prepare):
    n = Counter()
    for c, x in q_infos.items():
        if x["model"] != rs_prepare[c]["q_model"] or x["U"] != rs_prepare[c]["q_U"] or not 0 < x["n"] <= x["U"]:
            raise RuntimeError(f"the q table of {c} is not RS's")
        n["q"] += 1
    return dict(n)


def check_arms(rows, rs_rows):
    """The arms' guards; raises on the first failure and returns what each guard covered."""
    n = Counter()
    rs = {(r["cell"], r["arm"]): r for r in rs_rows}
    for r in rows:
        c = r["cell"]
        if not RS.mechanical_ok(r):
            raise RuntimeError(f"an illegal or over-budget {r['arm']} row on {c}")
        n["mechanical"] += 1
        ref = rs[(c, NAME[r["table"]])]
        if r["start_ids"] != ref["start_ids"]:
            raise RuntimeError(f"{r['arm']} does not share RS's start on {c}")
        n["start"] += 1
        if r["planner"] == "base":
            if not RS.same_run(r, ref):
                raise RuntimeError(f"{r['arm']} does not reproduce RS's {NAME[r['table']]} row on {c}")
            n["base_rs"] += 1
        if r["table"] == "TA":
            if r["absent_tried"] or r["refused"]:
                raise RuntimeError(f"{r['arm']} tried a slot with no u1 candidate on {c}")
            if r["agree_bad"] or not r["agree_pairs"] or not r["lookups"].get("truth") or r["lookups"].get("learned"):
                raise RuntimeError(f"{r['arm']}'s truth disagrees with revealed rows or was not read on {c}")
            n["truth_pairs"] += r["agree_pairs"]
        if set(r["refusal_hist"]) - {FOUND}:
            raise RuntimeError(f"an unknown refusal on {c}")
        for x in r["path"]:
            if P.PLANNERS[r["planner"]]["cap"]:
                if x["used"] > x["left"]:
                    raise RuntimeError(f"a capped plan used more than the budget left on {c}")
                n["capped_plans"] += 1
            if x["status2"] is not None and x["used2"] is not None and x["master"] < x["runs1"]:
                raise RuntimeError(f"a second stage routed fewer runs than its first on {c}")
            n["second_stage"] += x["status2"] is not None
        if r["visible"].get("legalized"):
            raise RuntimeError(f"a visible-set solve failed surrogate legality on {c}")
        if r["visible"]["V"] < r["routed"]:
            raise RuntimeError(f"a visible-set optimum below the routed solution on {c}")
        n["visible"] += 1
    got = Counter(r["arm"] for r in rows)
    if set(got) != set(ARMS) or len(set(got.values())) != 1:
        raise RuntimeError("an arm is missing on a cell")
    return dict(n)


# ---------------------------------------------------------------- gate
def values(rows, rs_ceil_rows, rs_ceil):
    by = {(r["cell"], r["arm"]): r["routed"] for r in rows}
    vis = {(r["cell"], r["arm"]): r["visible"]["V"] for r in rows}
    for r in rs_ceil_rows:
        by[(r["cell"], "OC")] = r["routed"]
    for c, x in rs_ceil.items():
        by[(c, "ALL*")] = vis[(c, "ALL*")] = x["ALL"]
        vis[(c, "OC")] = x["visible"]["OC"]["V"]
    return by, vis


def _diffs(val, runs, cells, diffs=DIFFS):
    n = [runs[c] for c in cells]
    out = {}
    for key, (hi, lo) in diffs.items():
        g = [val[(c, hi)] - val[(c, lo)] for c in cells]
        out[key] = dict(sum=sum(g), rel=sum(g) / sum(n), lower=E.A.lower(g, n), cells=g)
    return out


def gate(rows, rs_ceil_rows, rs_ceil, cells=D250):
    by, vis = values(rows, rs_ceil_rows, rs_ceil)
    runs = {r["cell"]: r["runs"] for r in rows}
    cols = ARMS + ("OC", "ALL*")
    s = dict(runs=sum(runs[c] for c in cells), sums={a: sum(by[(c, a)] for c in cells) for a in cols},
             diffs=_diffs(by, runs, cells))
    d = s["diffs"]
    out = {"threshold": TH, "sets": {"D250": s}}
    c = {"reaches": d["Rx"]["rel"] < TH, "lifts": d["G"]["rel"] >= TH and d["G"]["lower"] > 0}
    out["checks"] = c
    out["decision"] = "reaches" if c["reaches"] else "lifts" if c["lifts"] else "stuck"
    out["cells"] = {x: {a: by[(x, a)] for a in cols} for x in cells}
    out["readings"] = readings(by, vis, runs, rows, cells)
    return out


def readings(by, vis, runs, rows, cells):
    """Not gates: each planner's gain over its table's base, the model share, V and the finish shortfall, the
    master's statistics."""
    gains = {f"{t}/{p}": (f"{t}/{p}", f"{t}/base") for t in TABLES for p in PLANNERS if p != "base"}
    above = {f"OC-{a}": ("OC", a) for a in ARMS}
    mx = sum(by[(c, "OC")] - by[(c, "TA/X")] for c in cells)
    out = dict(gains=_diffs(by, runs, cells, gains), room=_diffs(by, runs, cells, above),
               model_share=dict(Mx=mx, Mx_below_theta=mx / sum(runs[c] for c in cells) < TH))
    out["visible"] = dict(sums={a: sum(vis[(c, a)] for c in cells) for a in ARMS + ("OC", "ALL*")},
                          diffs=_diffs(vis, runs, cells), gains=_diffs(vis, runs, cells, gains),
                          shortfall={a: sum(vis[(c, a)] - by[(c, a)] for c in cells) for a in ARMS + ("OC",)})
    m = {}
    for a in ARMS:
        rs_ = [r for r in rows if r["arm"] == a and r["cell"] in cells]
        calls = [x for r in rs_ for x in r["path"]]
        m[a] = dict(calls=len(calls), status=dict(Counter(x["master_status"] for x in calls)),
                    status2=dict(Counter(x["status2"] for x in calls if x["status2"] is not None)),
                    over_left=sum(x["used"] > x["left"] for x in calls),
                    attempts=sum(len(r["attempts"]) for r in rs_), refused=sum(len(r["refused"]) for r in rs_),
                    master_s=sum(x["master_s"] for x in calls), task_s=sum(r["task_s"] for r in rs_),
                    reached_all=sum(r["routed"] == by[(r["cell"], "ALL*")] for r in rs_))
    out["master"] = m
    return out


# ---------------------------------------------------------------- stages
def stage_q(out, cells, workers=Q_WORKERS):
    (out / "q").mkdir()
    t0 = time.perf_counter()
    infos = {}
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        hs = [(c, pool.apply_async(_q, (c, out))) for c in cells]
        for i, (c, h) in enumerate(hs):
            infos[c] = h.get()
            print(f"Q {c}: U {infos[c]['U']} {infos[c]['wall_s']:.0f}s ({i + 1}/{len(cells)}) "
                  f"elapsed={time.perf_counter() - t0:.0f}s", flush=True)
    R.write(out / "q.json", infos)
    counts = check_q(infos, read(RS_OUT / "prepare.json"))
    print("Q DONE " + json.dumps(counts), flush=True)
    return infos, counts


def stage_arms(out, cells, q_infos, workers=ARM_WORKERS):
    t0 = time.perf_counter()
    rows = []
    todo = tasks(cells)
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        hs = {pool.apply_async(_arm, (t, q_infos.get(t[0]), out)): t for t in todo}
        pending = dict(hs)
        while pending:
            for h in [h for h in pending if h.ready()]:
                t = pending.pop(h)
                r = h.get()
                rows.append(r)
                print(f"ARM {t[0]} {r['arm']}: {r['routed']} (V {r['visible']['V']}) attempts "
                      f"{len(r['attempts'])}/{r['budget']} calls {len(r['path'])} {r['task_s']:.0f}s "
                      f"({len(rows)}/{len(todo)}) elapsed={time.perf_counter() - t0:.0f}s", flush=True)
            time.sleep(2)
    rows.sort(key=lambda r: (cells.index(r["cell"]), ARMS.index(r["arm"])))
    R.write(out / "rows.json", rows)
    counts = check_arms(rows, read(RS_OUT / "rows.prepare.json"))
    print("ARMS DONE " + json.dumps(counts), flush=True)
    return rows, counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/rt-omplan-1120")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    E.D.model_files()  # N-4's frozen OM-L files must hold before any stage (sys.exit otherwise)
    out.mkdir(exist_ok=False)
    before = pins()
    preserved = {str(q.relative_to(ROOT)).replace("\\", "/"): R.sha(q)
                 for d in PRESERVE for q in d.rglob("*") if q.is_file()}
    R.write(out / "inputs.json", before)
    R.write(out / "preserved.json", preserved)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "changed": [], "preserved_changed": [], "stages": {}, "guards": {}}
    try:
        t = time.perf_counter(); q_infos, status["guards"]["q"] = stage_q(out, CELLS)
        status["stages"]["q_s"] = time.perf_counter() - t
        t = time.perf_counter(); rows, status["guards"]["arms"] = stage_arms(out, CELLS, q_infos)
        status["stages"]["arms_s"] = time.perf_counter() - t
        rs_ceil_rows, rs_ceil = read(RS_OUT / "rows.ceiling.json"), read(RS_OUT / "ceiling.json")
        g = gate(rows, rs_ceil_rows, rs_ceil, cells=tuple(c for c in D250 if c in CELLS))
        g["checks_mechanical"] = {
            "legal_budget_no_repeat": all(RS.mechanical_ok(r) for r in rows),
            "every_arm": sorted(Counter(r["arm"] for r in rows).items()) == sorted((x, len(CELLS)) for x in ARMS),
            "below_ceiling": all(r["routed"] <= rs_ceil[r["cell"]]["ALL"] for r in rows),
            "visible_below_ceiling": all(r["visible"]["V"] <= rs_ceil[r["cell"]]["ALL"] for r in rows)}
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
