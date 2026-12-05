"""RV: the non-learned planning curve and the oracle on M-0b's three open 500-run dev cells in RJ's environment
(docs/orders/rv-scale500-order.md).

One official command runs every registered stage, after scripts/rv_ladder.sh built u1/v1 and ran N-1's check and ceil:
  q        one process at a time: N-4's frozen table over U (n6_demand.q_table, as RT), written once to out/q/<cell>.npz.
  arms     ARM_WORKERS processes over the 18 (cell, planner) tasks on the L table (sha256-checked), the longest planners
           first: RU's curve (L/base, L/X30, L/X30H, L/X30E, L/X100 and RT's L/X) unchanged, the environment's finish.
           Guards: legal, in budget, no repeat, the same start; a capped plan never uses more than the budget left; a
           second stage keeps the runs; the stop rules share X30's plans before their first retry, an escalated first
           plan is X100's or L/X's, X30H's first uncapped stage is L/base's first plan (one worker, a fixed seed).
  oracle   one cell at a time, eight CP-SAT workers: the fewest new candidates that route ALL* (n1.ceil's ALL), OC
           makes them in the environment's id order until the budget ends.
  visible  one cell at a time, eight CP-SAT workers: V of the six arms (their attempts replayed, rl_oracle.visible_of)
           and of OC (its attempts replayed, hinted with the fewest solution, as RS).
  gate     Rr = OC - Best6 and D_a = a - L/X with rho_a on RV500, the decision row (room / cheap / steep) and the
           readings, with the same values of RU, RT and RS on the 250-run cells of the same families beside them.
Nothing here learns. The planners read N-4's table only (inside N-6's real information boundary); OC and ALL* read the
u1 pool and table (measurement only, as RQ and RS).
"""
import argparse
from collections import Counter
import ctypes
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
import rl_omcost as U
import rl_omplan as T
import rl_oracle as Q
import rl_search as RS

M0B = ROOT / "build/m0b"
UNION = ROOT / "build/rv/n1"
RU_OUT = ROOT / "build/ru-omcost-1120"
RU_FILES = ("rows.json", "gate.json", "run.json")
RV500 = ("f1-n500-s9", "f3-n500-s9", "f5-n500-s9")             # M-0b's open 500-run dev cells, all of them
CELLS = ("f5-n500-s9", "f3-n500-s9", "f1-n500-s9")             # largest l2 table first
assert sorted(CELLS) == sorted(RV500)
DIRS = {c: (M0B / c, UNION / c) for c in RV500}                # (M-0b base directory, the round's union directory)
SAME250 = ("f1-n250-s9", "f3-n250-s9", "f5-n250-s9")           # the 250-run cells of the same families (RU's)
PRESERVE = U.PRESERVE + (RU_OUT,) + tuple(M0B / c for c in RV500) + (UNION,)
PLANNERS = ("base", "X30", "X30H", "X30E", "X100", "X")
ARMS = tuple(f"L/{p}" for p in PLANNERS)
REF = "L/X"
WEIGHT = {"X": 5, "X30E": 4, "X100": 3, "X30H": 2, "X30": 1, "base": 0}    # the longest tasks first
MODEL = "pq-d246dac3f9fb9b33"                                  # N-4's frozen pair-verdict model
ARM_WORKERS = 4
ARMS_LIMIT_S = 72 * 3600                                       # S7
TH = U.TH
RHO = U.RHO
FOUND = U.FOUND
CODE = ("rl/gen_env.py", "rl/gen_div.py", "rl/gen_omcost.py", "rl/gen_omplan.py", "rl/gen_oracle.py",
        "scripts/n1_arms.py", "scripts/n2_gen.py", "scripts/n3_geo.py", "scripts/n4_learn.py", "scripts/n6_demand.py",
        "scripts/m0b_run.py", "scripts/rl_generation.py", "scripts/rl_omcost.py", "scripts/rl_omplan.py",
        "scripts/rl_oracle.py", "scripts/rl_search.py", "scripts/rl_scale500.py")
BASE_FILES = ("pool.l2.json", "table.n1.json", "m0b.m1.json", "{c}.scene.json", "{c}.obrussa.pairs.json",
              "{c}.groups.json")
UNION_FILES = ("pool.u1.json", "table.v1.json", "n1.check.u1.json", "n1.ceil.u1.json")


def read(path):
    return RS.read(path)


def rel(p):
    return str(Path(p).relative_to(ROOT)).replace("\\", "/")


def env_of(cell):
    """RJ's environment on a cell of this round (rl_search.env_of's construction with this round's directories)."""
    base, union = DIRS[cell]
    D = E.D
    return E.Environment(cell, dc=D.DemandCell(cell, "real", D.U1Backend(cell, str(union)), base_dir=str(base)))


def pin_paths(cells=RV500):
    files = []
    for cell in cells:
        base, union = DIRS[cell]
        files += [base / n.format(c=cell) for n in BASE_FILES] + [union / n for n in UNION_FILES]
        scene = json.loads((base / (cell + ".scene.json")).read_text(encoding="utf-8"))
        files.append(Path(E.D.N3.PACKS) / (scene["pack"] + ".json"))
    files += [ROOT / "rl/data/n4" / n for n in ("model.json", "kind.json", "freeze.json", "goff.json")]
    files += [RU_OUT / n for n in RU_FILES] + [ROOT / n for n in CODE]
    return list(dict.fromkeys(files))


def pins(cells=RV500):
    return {rel(p): R.sha(p) for p in pin_paths(cells)}


def tasks(cells=CELLS):
    """(cell, planner), the longest planners first, then the cells in CELLS's order (largest table first)."""
    return sorted([(c, p) for p in PLANNERS for c in cells], key=lambda x: (-WEIGHT[x[1]], cells.index(x[0])))


def spec(planner):
    return U.spec(planner)


def path_cost(planner, path):
    return U.path_cost(planner, path)


def peak_mb():
    """This process's peak working set in MB (Windows), None elsewhere."""
    if os.name != "nt":
        return None

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2 ** 20) if ok else None


# ---------------------------------------------------------------- workers
def _q(cell, out):
    try:
        t0 = time.perf_counter()
        env = env_of(cell)
        meta = E.D.N3.Meta(env.dc)
        qtab, info = E.D.q_table(env.dc, meta)
        digest = T.write_q(out / "q" / f"{cell}.npz", qtab)
        return dict(cell=cell, sha256=digest, model=info["model"]["id"], U=info["U"], n=len(qtab),
                    feat_s=info["feat_s"], pred_s=info["pred_s"], q=info["q"], wall_s=time.perf_counter() - t0,
                    peak_mb=peak_mb())
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {cell}: {e}") from None


def _arm(task, q_sha, out):
    try:
        return _arm_body(task, q_sha, out)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {task}: {e}") from None


def _arm_body(task, q_sha, out):
    cell, planner = task
    t0 = time.perf_counter()
    env = env_of(cell)
    meta = E.D.N3.Meta(env.dc)
    qtab = T.read_q(out / "q" / f"{cell}.npz", q_sha)
    env.work = Counter()
    t = time.perf_counter()
    if planner in P.PLANNERS:
        st, path = P.plan_run(env, meta, qtab, planner)
    else:
        st, path = C.plan_run(env, meta, qtab, planner)
    final, read_ = env.finish(st)
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="planner", cell=cell,
               arm=f"L/{planner}", table="L", planner=planner)
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    row["path"] = path
    row["cost"] = path_cost(planner, path)
    row["task_s"] = time.perf_counter() - t0
    row["peak_mb"] = peak_mb()
    return row


def _oracle(cell):
    try:
        return _oracle_body(cell)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {cell}: {e}") from None


def _oracle_body(cell):
    """RS's OC (its _ceil_body without the visible readings) with this round's union directory."""
    t0 = time.perf_counter()
    env = env_of(cell)
    ceil = read(DIRS[cell][1] / "n1.ceil.u1.json")
    a = ceil["arms"]["ALL"]
    made, info = O.fewest(env, a["routed"], ceil["sol_all"])
    env.work = Counter()
    t = time.perf_counter()
    st = O.follow(env, made)
    final, read_ = env.finish(st)
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="oracle", cell=cell, arm="OC")
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[x]) for x in st.attempted))
    row["task_s"] = time.perf_counter() - t0
    row["peak_mb"] = peak_mb()
    sub = {k: dict(routed=x["routed"], status=x["status"], bound=x["bound"], wall=x["wall"], hint=x["hint"],
                   legalized=x["legalized"], cands=x["cands"], rows=x["rows"]) for k, x in ceil["arms"].items()}
    return dict(cell=cell, budget=env.budget, runs=len(env.dc.runs), bk=len(env.initial.sol), fewest=info, made=made,
                truncated=len(made) > env.budget, ALL=a["routed"], ALL_status=a["status"], ALL_bound=a["bound"],
                arms=sub), row


def _visible(cell, replay, oc, hint):
    try:
        return _visible_body(cell, replay, oc, hint)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {cell}: {e}") from None


def _visible_body(cell, replay, oc, hint):
    """V of every arm of a cell (rl_oracle.visible_of) and of OC: its attempts replayed (they must give its solution
    again unless its finish proved it) and solved longer, hinted with the fewest solution (RS)."""
    t0 = time.perf_counter()
    env = env_of(cell)
    vis = {a: Q.visible_of(env, x) for a, x in replay.items()}
    if oc["status"] == "OPTIMAL":
        vis["OC"] = dict(V=oc["routed"], by="finish", replay_same=None)
    else:
        st = O.follow(env, oc["attempts"])
        final, _ = env.finish(st)
        same = list(st.attempted) == oc["attempts"] and [int(c) for c in final.sol] == oc["sol"]
        v, vi = O.visible_best(env, final, hint)
        vis["OC"] = dict(V=v, by=vi["status"], legalized=vi["legalized"], wall_s=vi["wall_s"], replay_same=same)
    return dict(cell=cell, visible=vis, wall_s=time.perf_counter() - t0, peak_mb=peak_mb())


# ---------------------------------------------------------------- guards
def check_q(q_infos):
    n = Counter()
    for c, x in q_infos.items():
        if x["model"] != MODEL or not 0 < x["n"] <= x["U"]:
            raise RuntimeError(f"the q table of {c} is not N-4's model over U")
        n["q"] += 1
    return dict(n)


def check_arms(rows):
    """The arms' guards; raises on the first failure and returns what each guard covered."""
    n = Counter()
    mine = {(r["cell"], r["arm"]): r for r in rows}
    for r in rows:
        c = r["cell"]
        if not RS.mechanical_ok(r):
            raise RuntimeError(f"an illegal or over-budget {r['arm']} row on {c}")
        n["mechanical"] += 1
        if r["start_ids"] != mine[(c, "L/base")]["start_ids"]:
            raise RuntimeError(f"{r['arm']} does not share L/base's start on {c}")
        n["start"] += 1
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
    got = Counter(r["arm"] for r in rows)
    if set(got) != set(ARMS) or len(set(got.values())) != 1:
        raise RuntimeError("an arm is missing on a cell")
    for c in sorted({r["cell"] for r in rows}):
        n.update(determinism(c, mine))
    return dict(n)


def determinism(c, mine):
    """RU's determinism guards with this round's L/X in place of RT's (RT's L/C is not on these cells)."""
    n = Counter()
    x30, x100, lx = mine[(c, "L/X30")], mine[(c, "L/X100")], mine[(c, "L/X")]
    for arm in ("L/X30E", "L/X30H"):
        r = mine[(c, arm)]
        k = len(x30["path"])
        if len(r["path"]) < k or not all(U._same(a, b) for a, b in zip(x30["path"], r["path"][:k])):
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
    refs = {C.ARMS["X100"]["det"]: x100["path"][0], P.PLANNERS["X"]["det"]: lx["path"][0]}
    for x in mine[(c, "L/X30E")]["path"]:
        if x["made"] == 0 and x.get("det") in refs:
            if not U._same(x, refs[x["det"]]):
                raise RuntimeError(f"X30E's first plan at det {x['det']} is not that planner's first plan on {c}")
            n["escalated_first"] += 1
    base = mine[(c, "L/base")]["path"][0]
    for x in mine[(c, "L/X30H")]["path"]:
        if x["made"] == 0 and x.get("retry") == C.RELAX:
            if not U._same(x, base):
                raise RuntimeError(f"X30H's first uncapped stage is not L/base's first plan on {c}")
            n["relaxed_first"] += 1
    return n


def check_oracle(ceils, oc_rows):
    """OC's guards. ALL* need not be proven at 500 runs and the fewest solution may need more than the budget: both are
    readings here (docs/orders/rv-scale500-order.md section 7.1), not stops."""
    n = Counter()
    for r in oc_rows:
        if not RS.mechanical_ok(r):
            raise RuntimeError(f"an illegal or over-budget OC row on {r['cell']}")
        n["mechanical"] += 1
        if set(r["refusal_hist"]) - {FOUND}:
            raise RuntimeError(f"an unknown refusal on {r['cell']}")
    for c, x in ceils.items():
        f = x["fewest"]
        if f["routed"] < x["ALL"]:
            raise RuntimeError(f"the fewest solve does not route ALL* on {c}")
        n["fewest_routes_all"] += 1
        n["all_optimal"] += x["ALL_status"] == "OPTIMAL"
        n["fewest_optimal"] += f["status"] == "OPTIMAL"
        n["truncated"] += x["truncated"]
    return dict(n)


def check_visible(vis, rows, oc_rows, ceils):
    n = Counter()
    by = {(r["cell"], r["arm"]): r for r in rows + oc_rows}
    for c, x in vis.items():
        for a, v in x["visible"].items():
            r = by[(c, a)]
            if v["replay_same"] is False:
                raise RuntimeError(f"replaying {a}'s attempts did not give its solution again on {c}")
            if v.get("legalized"):
                raise RuntimeError(f"a visible-set solve failed surrogate legality on {c}")
            if v["V"] < r["routed"]:
                raise RuntimeError(f"{a}'s visible-set optimum is below its routed solution on {c}")
            if ceils[c]["ALL_status"] == "OPTIMAL" and v["V"] > ceils[c]["ALL"]:
                raise RuntimeError(f"{a}'s visible-set optimum is above a proven ALL* on {c}")
            n["replayed"] += v["replay_same"] is True
            n["above_all"] += v["V"] > ceils[c]["ALL"]
            n["visible"] += 1
        oc = by[(c, "OC")]
        if not oc["refused"] and len(ceils[c]["made"]) == len(oc["attempts"]):
            if x["visible"]["OC"]["V"] < ceils[c]["ALL"]:
                raise RuntimeError(f"the environment's rows do not hold the fewest solution on {c}")
            n["oc_visible_all"] += 1
    return dict(n)


def mechanical(rows, oc_rows, ceils, cells):
    every = rows + oc_rows
    proven = [r for r in every if ceils[r["cell"]]["ALL_status"] == "OPTIMAL"]
    return {"legal_budget_no_repeat": all(RS.mechanical_ok(r) for r in every),
            "same_starts": all(len({tuple(r["start_ids"]) for r in every if r["cell"] == c}) == 1 for c in cells),
            "every_arm": sorted(Counter(r["arm"] for r in rows).items()) == sorted((x, len(cells)) for x in ARMS),
            "oc_every_cell": sorted(r["cell"] for r in oc_rows) == sorted(cells),
            "below_proven_ceiling": all(r["routed"] <= ceils[r["cell"]]["ALL"] for r in proven)}


# ---------------------------------------------------------------- gate
def values(rows, oc_rows, ceils, vis):
    by, v, cost, ms = {}, {}, {}, {}
    for r in rows:
        k = (r["cell"], r["arm"])
        by[k] = r["routed"]
        cost[k] = path_cost(r["planner"], r["path"])
        ms[k] = sum(x["master_s"] for x in r["path"])
    for r in oc_rows:
        by[(r["cell"], "OC")] = r["routed"]
    for c, x in ceils.items():
        by[(c, "ALL*")] = v[(c, "ALL*")] = x["ALL"]
        by[(c, "Best6")] = max(by[(c, a)] for a in ARMS)
    for c, x in vis.items():
        for a, y in x["visible"].items():
            v[(c, a)] = y["V"]
    return by, v, cost, ms


def gate(rows, oc_rows, ceils, vis, ru_rows, ru_gate, cells=RV500):
    by, v, cost, ms = values(rows, oc_rows, ceils, vis)
    runs = {r["cell"]: r["runs"] for r in rows}
    cols = ARMS + ("Best6", "OC", "ALL*")
    costs = {a: sum(cost[(c, a)] for c in cells) for a in ARMS}
    s = dict(runs=sum(runs[c] for c in cells), sums={a: sum(by[(c, a)] for c in cells) for a in cols}, costs=costs,
             rho={a: costs[a] / costs[REF] for a in ARMS},
             diffs=T._diffs(by, runs, cells, {"Rr": ("OC", "Best6"),
                                              **{f"{a}-{REF}": (a, REF) for a in ARMS if a != REF}}))
    d = s["diffs"]
    room = d["Rr"]["rel"] >= TH and d["Rr"]["lower"] > 0
    cheap = [a for a in ARMS if a != REF and s["rho"][a] <= RHO and -d[f"{a}-{REF}"]["rel"] < TH]
    above = [a for a in ARMS if a != REF and d[f"{a}-{REF}"]["rel"] >= TH and d[f"{a}-{REF}"]["lower"] > 0]
    out = {"threshold": TH, "rho": RHO, "sets": {"RV500": s}, "checks": {"room": room, "cheap": cheap}}
    out["decision"] = "room" if room else "cheap" if cheap else "steep"
    out["cells"] = {x: {a: by[(x, a)] for a in cols} for x in cells}
    out["cell_costs"] = {x: {a: cost[(x, a)] for a in ARMS} for x in cells}
    out["readings"] = readings(by, v, cost, ms, runs, rows, oc_rows, ceils, cells)
    out["readings"]["above"] = above
    out["scale"] = scale(s, ru_rows, ru_gate)
    return out


def readings(by, v, cost, ms, runs, rows, oc_rows, ceils, cells):
    """Not gates: the curve, the frontier, the oracle's room over each arm and over L/X, ALL*'s room, V and the finish's
    shortfall, and the ceiling's and the fewest solve's numbers."""
    pairs = {"Rx": ("OC", REF), "ALL*-Best6": ("ALL*", "Best6"), "ALL*-OC": ("ALL*", "OC")}
    out = dict(diffs=T._diffs(by, runs, cells, pairs),
               gains=T._diffs(by, runs, cells, {a: (a, "L/base") for a in ARMS if a != "L/base"}),
               room=T._diffs(by, runs, cells, {f"OC-{a}": ("OC", a) for a in ARMS}))
    if all((c, a) in v for c in cells for a in ARMS + ("OC",)):
        out["visible"] = dict(sums={a: sum(v[(c, a)] for c in cells) for a in ARMS + ("OC", "ALL*")},
                              diffs=T._diffs(v, runs, cells, {"Rx": ("OC", REF),
                                                               **{f"{a}-{REF}": (a, REF) for a in ARMS if a != REF}}),
                              shortfall={a: sum(v[(c, a)] - by[(c, a)] for c in cells) for a in ARMS + ("OC",)},
                              shortfall_rows=sum(v[(c, a)] > by[(c, a)] for c in cells for a in ARMS))
    m = {}
    for a in ARMS:
        rs_ = [r for r in rows if r["arm"] == a and r["cell"] in cells]
        calls = [x for r in rs_ for x in r["path"]]
        m[a] = dict(cost=sum(cost[(r["cell"], a)] for r in rs_), master_s=sum(ms[(r["cell"], a)] for r in rs_),
                    task_s=sum(r["task_s"] for r in rs_), task_s_max=max(r["task_s"] for r in rs_),
                    peak_mb_max=max((r.get("peak_mb") or 0) for r in rs_), calls=len(calls),
                    plans=sum(x.get("retry") != C.RELAX for x in calls),
                    retries=dict(Counter(x["retry"] for x in calls if x.get("retry"))),
                    status=dict(Counter(x["master_status"] for x in calls)),
                    status2=dict(Counter(x["status2"] for x in calls if x["status2"] is not None)),
                    over_left=sum(x["used"] > x["left"] for x in calls if x.get("retry") != C.RELAX),
                    attempts=sum(len(r["attempts"]) for r in rs_), refused=sum(len(r["refused"]) for r in rs_),
                    unspent=sum(r["budget"] - len(r["attempts"]) for r in rs_),
                    stopped_left=sum(len(r["attempts"]) < r["budget"] for r in rs_),
                    finish=dict(Counter(r["final_read"]["status"] for r in rs_)),
                    reached_all=sum(r["routed"] >= by[(r["cell"], "ALL*")] for r in rs_))
    out["master"] = m
    out["frontier"] = U.frontier({a: (m[a]["cost"], sum(by[(c, a)] for c in cells)) for a in ARMS})
    out["frontier_wall"] = U.frontier({a: (m[a]["master_s"], sum(by[(c, a)] for c in cells)) for a in ARMS})
    out["best6_from"] = {c: [a for a in ARMS if by[(c, a)] == by[(c, "Best6")]] for c in cells}
    out["above_all"] = sorted((r["cell"], r["arm"]) for r in rows + oc_rows
                              if r["cell"] in cells and r["routed"] > by[(r["cell"], "ALL*")])
    out["oracle"] = {c: dict(ALL=ceils[c]["ALL"], ALL_status=ceils[c]["ALL_status"], ALL_bound=ceils[c]["ALL_bound"],
                             arms=ceils[c]["arms"], bk=ceils[c]["bk"], budget=ceils[c]["budget"],
                             fewest=dict(status=ceils[c]["fewest"]["status"], new=ceils[c]["fewest"]["new"],
                                         routed=ceils[c]["fewest"]["routed"], wall_s=ceils[c]["fewest"]["wall_s"]),
                             truncated=ceils[c]["truncated"],
                             oc=next(dict(attempts=len(r["attempts"]), refused=len(r["refused"]),
                                          finish=r["final_read"]["status"]) for r in oc_rows if r["cell"] == c))
                     for c in cells}
    return out


def scale(s500, ru_rows, ru_gate, same=SAME250):
    """Not a gate: the same values on RU's 250-run cells (all five, and the three of the same families) beside RV500."""
    runs = {r["cell"]: r["runs"] for r in ru_rows}
    cells_all = tuple(ru_gate["cells"])
    out = {"RV500": dict(runs=s500["runs"], rel={k: x["rel"] for k, x in s500["diffs"].items()},
                         sums=s500["sums"], rho=s500["rho"])}
    for name, cells in (("D250", cells_all), ("SAME250", same)):
        by = {}
        for c in cells:
            v = ru_gate["cells"][c]
            for a in ARMS + ("OC", "ALL*"):
                by[(c, a)] = v[a]
            by[(c, "Best6")] = max(v[a] for a in ARMS)
        costs = {a: sum(ru_gate["cell_costs"][c][a] for c in cells) for a in ARMS}
        d = T._diffs(by, runs, cells, {"Rr": ("OC", "Best6"), "Rx": ("OC", REF), "ALL*-Best6": ("ALL*", "Best6"),
                                       "ALL*-OC": ("ALL*", "OC"),
                                       **{f"{a}-{REF}": (a, REF) for a in ARMS if a != REF}})
        out[name] = dict(cells=list(cells), runs=sum(runs[c] for c in cells),
                         sums={a: sum(by[(c, a)] for c in cells) for a in ARMS + ("Best6", "OC", "ALL*")},
                         rho={a: costs[a] / costs[REF] for a in ARMS},
                         rel={k: x["rel"] for k, x in d.items()}, diffs=d)
    return out


# ---------------------------------------------------------------- stages
def stage_q(out, cells):
    t0 = time.perf_counter()
    (out / "q").mkdir()
    infos = {}
    ctx = mp.get_context("spawn")
    for c in cells:                                            # one at a time: the features of a 500-run U are large
        with ctx.Pool(1, maxtasksperchild=1) as pool:
            infos[c] = pool.apply_async(_q, (c, out)).get()
        x = infos[c]
        print(f"Q {c}: U {x['U']} n {x['n']} peak {x['peak_mb']} MB {x['wall_s']:.0f}s "
              f"elapsed={time.perf_counter() - t0:.0f}s", flush=True)
    R.write(out / "q.json", infos)
    counts = check_q(infos)
    print("Q DONE " + json.dumps(counts), flush=True)
    return infos, counts


def stage_arms(out, cells, q_infos, workers=ARM_WORKERS, limit_s=ARMS_LIMIT_S):
    t0 = time.perf_counter()
    rows = []
    todo = tasks(cells)
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        hs = {pool.apply_async(_arm, (t, q_infos[t[0]]["sha256"], out)): t for t in todo}
        pending = dict(hs)
        while pending:
            for h in [h for h in pending if h.ready()]:
                t = pending.pop(h)
                r = h.get()
                rows.append(r)
                print(f"ARM {t[0]} {r['arm']}: {r['routed']} attempts {len(r['attempts'])}/{r['budget']} "
                      f"calls {len(r['path'])} cost {r['cost']:.0f} {r['task_s']:.0f}s peak {r['peak_mb']} MB "
                      f"({len(rows)}/{len(todo)}) elapsed={time.perf_counter() - t0:.0f}s", flush=True)
            if pending and time.perf_counter() - t0 > limit_s:
                R.write(out / "rows.partial.json", rows)
                pool.terminate()
                raise RuntimeError(f"S7: the arms stage passed {limit_s / 3600:.0f} h with {len(pending)} tasks left")
            time.sleep(2)
    rows.sort(key=lambda r: (RV500.index(r["cell"]), ARMS.index(r["arm"])))
    R.write(out / "rows.json", rows)
    counts = check_arms(rows)
    print("ARMS DONE " + json.dumps(counts), flush=True)
    return rows, counts


def stage_oracle(out, cells):
    t0 = time.perf_counter()
    ceils, oc_rows = {}, []
    ctx = mp.get_context("spawn")
    for c in cells:                                            # one at a time: eight CP-SAT workers each
        with ctx.Pool(1, maxtasksperchild=1) as pool:
            ceils[c], row = pool.apply_async(_oracle, (c,)).get()
        oc_rows.append(row)
        f = ceils[c]["fewest"]
        print(f"ORACLE {c}: ALL* {ceils[c]['ALL']} ({ceils[c]['ALL_status']}, bound {ceils[c]['ALL_bound']}) fewest "
              f"{f['status']} new {f['new']} budget {ceils[c]['budget']} routed {f['routed']} OC {row['routed']} "
              f"peak {row['peak_mb']} MB elapsed={time.perf_counter() - t0:.0f}s", flush=True)
    R.write(out / "ceiling.json", ceils)
    R.write(out / "rows.oracle.json", oc_rows)
    counts = check_oracle(ceils, oc_rows)
    print("ORACLE DONE " + json.dumps(counts), flush=True)
    return ceils, oc_rows, counts


def oc_replay(r):
    return dict(attempts=[int(c) for c in r["attempts"]], sol=[int(c) for c in r["sol"]],
                status=r["final_read"]["status"], routed=r["routed"])


def stage_visible(out, cells, rows, oc_rows, ceils):
    t0 = time.perf_counter()
    vis = {}
    ctx = mp.get_context("spawn")
    for c in cells:
        replay = Q.replay_of([r for r in rows if r["cell"] == c])
        oc = oc_replay(next(r for r in oc_rows if r["cell"] == c))
        with ctx.Pool(1, maxtasksperchild=1) as pool:
            vis[c] = pool.apply_async(_visible, (c, replay, oc, ceils[c]["fewest"]["sol"])).get()
        print(f"VISIBLE {c}: {({a: x['V'] for a, x in vis[c]['visible'].items()})} {vis[c]['wall_s']:.0f}s "
              f"peak {vis[c]['peak_mb']} MB elapsed={time.perf_counter() - t0:.0f}s", flush=True)
    R.write(out / "visible.json", vis)
    counts = check_visible(vis, rows, oc_rows, ceils)
    print("VISIBLE DONE " + json.dumps(counts), flush=True)
    return vis, counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/rv-scale500")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    E.D.model_files()  # N-4's frozen OM-L files must hold before any stage (sys.exit otherwise)
    out.mkdir(exist_ok=False)
    before = pins(CELLS)
    preserved = {rel(q): R.sha(q) for d in PRESERVE for q in d.rglob("*") if q.is_file()}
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
        t = time.perf_counter(); ceils, oc_rows, status["guards"]["oracle"] = stage_oracle(out, CELLS)
        status["stages"]["oracle_s"] = time.perf_counter() - t
        t = time.perf_counter(); vis, status["guards"]["visible"] = stage_visible(out, CELLS, rows, oc_rows, ceils)
        status["stages"]["visible_s"] = time.perf_counter() - t
        cells = tuple(c for c in RV500 if c in CELLS)
        g = gate(rows, oc_rows, ceils, vis, read(RU_OUT / "rows.json"), read(RU_OUT / "gate.json"), cells=cells)
        g["checks_mechanical"] = mechanical(rows, oc_rows, ceils, cells)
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
