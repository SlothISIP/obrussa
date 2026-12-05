"""RU: the cost curve of RT's stronger non-learned OM planner on N-7's five open 250-run cells in RJ's environment
(docs/orders/ru-omcost-order.md).

One official command runs every registered stage:
  arms   ARM_WORKERS processes over the 25 (cell, planner) tasks on the L table (RT's q files, sha256-checked), the
         longest planners first. A task runs OM in the environment (L/base with gen_omplan.plan_run as RT, the new
         arms with gen_omcost.plan_run), the environment's finish, then the visible-set reading.
         Guards: L/base equals RT's row on every cell; every arm shares the start; a capped plan never uses more than
         the budget left; a second stage keeps the runs; the stop rules change nothing before the first plan that
         uses no unmade candidate (their prefix is X30's), and an escalated first plan is X100's or RT's L/X's.
  gate   each new arm against RT's L/X on D250 (runs, and the master's cost: the deterministic time its calls were
         given), the decision row and the readings (the curve with RT's L arms, OC and ALL* pinned from RS).
Nothing here learns, and the L table is N-4's (inside N-6's real information boundary).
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

import gen_env as E
import gen_div as V
import gen_omcost as C
import gen_omplan as P
import gen_oracle as O
import rl_generation as R
import rl_omplan as T
import rl_search as RS

RT_OUT = ROOT / "build/rt-omplan-1120"
RS_OUT = T.RS_OUT
D250, CELLS = T.D250, T.CELLS
RT_FILES = ("rows.json", "q.json", "gate.json", "run.json") + tuple(f"q/{c}.npz" for c in CELLS)
PRESERVE = T.PRESERVE + (RT_OUT,)
PLANNERS = ("base",) + tuple(C.ARMS)
ARMS = tuple(f"L/{p}" for p in PLANNERS)
RT_ARMS = ("L/S", "L/C", "L/F", "L/X")                        # RT's L rows on the curve (its L/base is re-run)
CURVE = ARMS + RT_ARMS
REF = "L/X"
WEIGHT = {"X30E": 4, "X100": 3, "X30H": 2, "X30": 1, "base": 0}     # the longest tasks first
ARM_WORKERS = 10
TH = T.TH
RHO = 1 / 5                                                     # the cost limit RT section 10.9 set for a proposer
FOUND = T.FOUND
SAME = ("made", "left", "master", "used", "master_status", "status1", "runs1", "used1", "status2", "used2")


def read(path):
    return RS.read(path)


def pins():
    files = dict(T.pins())
    for n in RT_FILES:
        p = RT_OUT / n
        files[str(p.relative_to(ROOT)).replace("\\", "/")] = R.sha(p)
    return files


def tasks(cells=CELLS):
    """(cell, planner), the longest planners first, then the cells in CELLS's order (largest table first)."""
    return sorted([(c, p) for p in PLANNERS for c in cells], key=lambda x: (-WEIGHT[x[1]], cells.index(x[0])))


def spec(planner):
    return P.PLANNERS[planner] if planner in P.PLANNERS else C.ARMS[planner]


def path_cost(planner, path):
    return sum(C.spec_cost(spec(planner), x) for x in path)


# ---------------------------------------------------------------- an arm
def _arm(task, q_sha):
    try:
        return _arm_body(task, q_sha)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {task}: {e}") from None


def _arm_body(task, q_sha):
    cell, planner = task
    t0 = time.perf_counter()
    env = RS.env_of(cell)
    meta = E.D.N3.Meta(env.dc)
    qtab = T.read_q(RT_OUT / "q" / f"{cell}.npz", q_sha)
    env.work = Counter()
    t = time.perf_counter()
    if planner == "base":
        st, path = P.plan_run(env, meta, qtab, "base")
    else:
        st, path = C.plan_run(env, meta, qtab, planner)
    final, read_ = env.finish(st)
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="planner", cell=cell,
               arm=f"L/{planner}", table="L", planner=planner)
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    row["path"] = path
    row["cost"] = path_cost(planner, path)
    if read_["status"] == "OPTIMAL":
        row["visible"] = dict(V=len(final.sol), by="finish")
    else:
        v, vi = O.visible_best(env, final)
        row["visible"] = dict(V=v, by=vi["status"], legalized=vi["legalized"], wall_s=vi["wall_s"])
    row["task_s"] = time.perf_counter() - t0
    return row


# ---------------------------------------------------------------- guards
def _same(a, b):
    return all(a.get(k) == b.get(k) for k in SAME)


def check_arms(rows, rt_rows):
    """The arms' guards; raises on the first failure and returns what each guard covered."""
    n = Counter()
    rt = {(r["cell"], r["arm"]): r for r in rt_rows if r["table"] == "L"}
    mine = {(r["cell"], r["arm"]): r for r in rows}
    for r in rows:
        c = r["cell"]
        if not RS.mechanical_ok(r):
            raise RuntimeError(f"an illegal or over-budget {r['arm']} row on {c}")
        n["mechanical"] += 1
        if r["start_ids"] != rt[(c, "L/base")]["start_ids"]:
            raise RuntimeError(f"{r['arm']} does not share RT's start on {c}")
        n["start"] += 1
        if r["planner"] == "base":
            if not RS.same_run(r, rt[(c, "L/base")]):
                raise RuntimeError(f"L/base does not reproduce RT's row on {c}")
            n["base_rt"] += 1
        if set(r["refusal_hist"]) - {FOUND}:
            raise RuntimeError(f"an unknown refusal on {c}")
        capped = spec(r["planner"])["cap"]
        for x in r["path"]:
            if capped and x.get("retry") != C.RELAX:
                if x["used"] > x["left"]:
                    raise RuntimeError(f"a capped plan used more than the budget left on {c}")
                n["capped_plans"] += 1
            if x["status2"] is not None and x["used2"] is not None and x["master"] < x["runs1"]:
                raise RuntimeError(f"a second stage routed fewer runs than its first on {c}")
            n["second_stage"] += x["status2"] is not None
        if r["cost"] != path_cost(r["planner"], r["path"]):
            raise RuntimeError(f"{r['arm']}'s cost is not its calls' on {c}")
        if r["visible"].get("legalized"):
            raise RuntimeError(f"a visible-set solve failed surrogate legality on {c}")
        if r["visible"]["V"] < r["routed"]:
            raise RuntimeError(f"a visible-set optimum below the routed solution on {c}")
        n["visible"] += 1
    got = Counter(r["arm"] for r in rows)
    if set(got) != set(ARMS) or len(set(got.values())) != 1:
        raise RuntimeError("an arm is missing on a cell")
    for c in sorted({r["cell"] for r in rows}):
        n.update(_determinism(c, mine, rt))
    return dict(n)


def _determinism(c, mine, rt):
    """Plans that are the same master call must be the same plan (one worker, a fixed seed, deterministic time)."""
    n = Counter()
    x30, x100 = mine[(c, "L/X30")], mine[(c, "L/X100")]
    first, lc = x30["path"][0], rt[(c, "L/C")]["path"][0]
    if (first["runs1"], first["used1"], first["status1"]) != (lc["master"], lc["used"], lc["master_status"]):
        raise RuntimeError(f"X30's first stage is not RT's L/C first plan on {c}")
    n["first_is_lc"] += 1
    for arm in ("L/X30E", "L/X30H"):
        r = mine[(c, arm)]
        k = len(x30["path"])
        if len(r["path"]) < k or not all(_same(a, b) for a, b in zip(x30["path"], r["path"][:k])):
            raise RuntimeError(f"{arm} does not share X30's plans before its first retry on {c}")
        if r["attempts"][:len(x30["attempts"])] != x30["attempts"]:
            raise RuntimeError(f"{arm} does not share X30's attempts on {c}")
        if "routed" in x30["path"][-1] and x30["path"][-1]["used"] == 0:
            if len(r["path"]) == k or r["path"][k].get("retry") is None:
                raise RuntimeError(f"{arm} did not retry where X30 stopped on {c}")
            n["retried"] += 1
        elif not RS.same_run(r, x30):
            raise RuntimeError(f"{arm} differs from X30 where X30 never stopped on {c}")
        n["prefix"] += 1
    refs = {C.ARMS["X100"]["det"]: x100["path"][0], P.PLANNERS["X"]["det"]: rt[(c, "L/X")]["path"][0]}
    for x in mine[(c, "L/X30E")]["path"]:
        if x["made"] == 0 and x.get("det") in refs:
            if not _same(x, refs[x["det"]]):
                raise RuntimeError(f"X30E's first plan at det {x['det']} is not that planner's first plan on {c}")
            n["escalated_first"] += 1
    base = mine[(c, "L/base")]["path"][0]
    for x in mine[(c, "L/X30H")]["path"]:
        if x["made"] == 0 and x.get("retry") == C.RELAX:
            if not _same(x, base):
                raise RuntimeError(f"X30H's first uncapped stage is not L/base's first plan on {c}")
            n["relaxed_first"] += 1
    return n


# ---------------------------------------------------------------- gate
def values(rows, rt_rows, rs_ceil_rows, rs_ceil):
    by, vis, cost, ms = {}, {}, {}, {}
    for r in rows + [r for r in rt_rows if r["table"] == "L" and r["arm"] in RT_ARMS]:
        k = (r["cell"], r["arm"])
        by[k], vis[k] = r["routed"], r["visible"]["V"]
        cost[k] = path_cost(r["planner"], r["path"])
        ms[k] = sum(x["master_s"] for x in r["path"])
    for r in rs_ceil_rows:
        by[(r["cell"], "OC")] = r["routed"]
    for c, x in rs_ceil.items():
        by[(c, "ALL*")] = vis[(c, "ALL*")] = x["ALL"]
        vis[(c, "OC")] = x["visible"]["OC"]["V"]
    return by, vis, cost, ms


def gate(rows, rt_rows, rs_ceil_rows, rs_ceil, cells=D250):
    by, vis, cost, ms = values(rows, rt_rows, rs_ceil_rows, rs_ceil)
    runs = {r["cell"]: r["runs"] for r in rows}
    n = sum(runs[c] for c in cells)
    cols = CURVE + ("OC", "ALL*")
    costs = {a: sum(cost[(c, a)] for c in cells) for a in CURVE}
    s = dict(runs=n, sums={a: sum(by[(c, a)] for c in cells) for a in cols}, costs=costs,
             rho={a: costs[a] / costs[REF] for a in CURVE},
             diffs=T._diffs(by, runs, cells, {f"{a}-{REF}": (a, REF) for a in ARMS[1:]}))
    d = s["diffs"]
    above = [a for a in ARMS[1:] if d[f"{a}-{REF}"]["rel"] >= TH and d[f"{a}-{REF}"]["lower"] > 0]
    cheap = [a for a in ARMS[1:] if s["rho"][a] <= RHO and -d[f"{a}-{REF}"]["rel"] < TH]
    out = {"threshold": TH, "rho": RHO, "sets": {"D250": s}, "checks": {"above": above, "cheap": cheap}}
    out["decision"] = "above" if above else "cheap" if cheap else "steep"
    out["cells"] = {x: {a: by[(x, a)] for a in cols} for x in cells}
    out["cell_costs"] = {x: {a: cost[(x, a)] for a in CURVE} for x in cells}
    out["readings"] = readings(by, vis, cost, ms, runs, rows, rt_rows, cells)
    return out


def frontier(points):
    """The arms no other arm beats on both axes: cost no higher and runs no lower, one of them strictly."""
    return sorted((a for a, (k, v) in points.items()
                   if not any(k2 <= k and v2 >= v and (k2, v2) != (k, v) for k2, v2 in points.values())),
                  key=lambda a: points[a])


def readings(by, vis, cost, ms, runs, rows, rt_rows, cells):
    """Not gates: the curve (runs, cost, master wall time, calls, retries, the budget left unspent), each arm over
    L/base and under OC, V and the finish's shortfall, and the cost-runs frontier."""
    every = rows + [r for r in rt_rows if r["table"] == "L" and r["arm"] in RT_ARMS]
    out = dict(gains=T._diffs(by, runs, cells, {a: (a, "L/base") for a in CURVE if a != "L/base"}),
               room=T._diffs(by, runs, cells, {f"OC-{a}": ("OC", a) for a in CURVE}))
    out["visible"] = dict(sums={a: sum(vis[(c, a)] for c in cells) for a in CURVE + ("OC", "ALL*")},
                          diffs=T._diffs(vis, runs, cells, {f"{a}-{REF}": (a, REF) for a in ARMS[1:]}),
                          shortfall={a: sum(vis[(c, a)] - by[(c, a)] for c in cells) for a in CURVE + ("OC",)})
    m = {}
    for a in CURVE:
        rs_ = [r for r in every if r["arm"] == a and r["cell"] in cells]
        calls = [x for r in rs_ for x in r["path"]]
        m[a] = dict(cost=sum(cost[(r["cell"], a)] for r in rs_), master_s=sum(ms[(r["cell"], a)] for r in rs_),
                    task_s=sum(r["task_s"] for r in rs_), calls=len(calls),
                    plans=sum(x.get("retry") != C.RELAX for x in calls),
                    retries=dict(Counter(x["retry"] for x in calls if x.get("retry"))),
                    status=dict(Counter(x["master_status"] for x in calls)),
                    status2=dict(Counter(x["status2"] for x in calls if x["status2"] is not None)),
                    over_left=sum(x["used"] > x["left"] for x in calls if x.get("retry") != C.RELAX),
                    attempts=sum(len(r["attempts"]) for r in rs_), refused=sum(len(r["refused"]) for r in rs_),
                    unspent=sum(r["budget"] - len(r["attempts"]) for r in rs_),
                    stopped_left=sum(len(r["attempts"]) < r["budget"] for r in rs_),
                    reached_all=sum(r["routed"] == by[(r["cell"], "ALL*")] for r in rs_))
    out["master"] = m
    out["frontier"] = frontier({a: (m[a]["cost"], sum(by[(c, a)] for c in cells)) for a in CURVE})
    out["frontier_wall"] = frontier({a: (m[a]["master_s"], sum(by[(c, a)] for c in cells)) for a in CURVE})
    return out


# ---------------------------------------------------------------- stages
def stage_arms(out, cells, workers=ARM_WORKERS):
    t0 = time.perf_counter()
    q = read(RT_OUT / "q.json")
    rows = []
    todo = tasks(cells)
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        hs = {pool.apply_async(_arm, (t, q[t[0]]["sha256"])): t for t in todo}
        pending = dict(hs)
        while pending:
            for h in [h for h in pending if h.ready()]:
                t = pending.pop(h)
                r = h.get()
                rows.append(r)
                print(f"ARM {t[0]} {r['arm']}: {r['routed']} (V {r['visible']['V']}) attempts "
                      f"{len(r['attempts'])}/{r['budget']} calls {len(r['path'])} cost {r['cost']:.0f} "
                      f"{r['task_s']:.0f}s ({len(rows)}/{len(todo)}) elapsed={time.perf_counter() - t0:.0f}s",
                      flush=True)
            time.sleep(2)
    rows.sort(key=lambda r: (cells.index(r["cell"]), ARMS.index(r["arm"])))
    R.write(out / "rows.json", rows)
    counts = check_arms(rows, read(RT_OUT / "rows.json"))
    print("ARMS DONE " + json.dumps(counts), flush=True)
    return rows, counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/ru-omcost-1120")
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
        t = time.perf_counter(); rows, status["guards"]["arms"] = stage_arms(out, CELLS)
        status["stages"]["arms_s"] = time.perf_counter() - t
        rt_rows = read(RT_OUT / "rows.json")
        rs_ceil_rows, rs_ceil = read(RS_OUT / "rows.ceiling.json"), read(RS_OUT / "ceiling.json")
        g = gate(rows, rt_rows, rs_ceil_rows, rs_ceil, cells=tuple(c for c in D250 if c in CELLS))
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
