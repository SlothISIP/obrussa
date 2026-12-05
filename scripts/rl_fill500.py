"""SC: a public fill estimate on the L table at 500 runs (docs/orders/sc-fill500-order.md).

SB tightened gen_omplan.master's relaxations one at a time on the X100 skeleton and found the structure share in f:
with an unmade candidate's C-FILL rows taken from its u1 data, TA/X100hf rose 39.50 runs over TA/X100h (two master
seeds on the three open 500-run cells, RV500) to within 3.50 runs of OC_mu, while h on the L table lifted X100 only
3.61 runs. f read the u1 truth, so it ran on table TA only. This driver gives the L table's X100 the same f with the
data of an unmade slot estimated from public information, its parent's data (rl/gen_pfill.py), and reads each planner
as RZ, SA and SB read X100: K = 2 master seeds per cell, F300 at finish seed 1.
  tasks  L/X100fe (f from the estimate), L/X100hfe (h and f from the estimate: the decision's public arm) and
         L/X100hf (h and f from the u1 data of a slot with a u1 candidate and the estimate of one with none: the
         estimate's control on the same table) on RV's L table, and TA/X100f (f without h on table TA: does h take f's
         share?), each at master seeds 1 and 2 on the three cells; TA/X100 and TA/X100hf at master seeds 3 and 4 (the
         readings of the plan noise under S0: SB's S0 leaned on TA/X100's seed 2); two guard rows first (SB's
         TA/X100hf at seed 1 on GUARD_TA and L/X100h at seed 1 on GUARD_L: rows, plans, finishes and the truth's
         reads), then the prototype's rows, then the heavy cell's rows, then the rest; and EXTRA, L/X100hf at master
         seed 3 on f3, where its seed 1's first plan made nothing (the prototype: the master at det 100 stayed at the
         start's 330 runs). A task plans in RV's environment (rl_scale500.env_of), finishes the end state with the
         environment's finish (det 3) and with F300 at finish seed 1 (gen_pnoise.finish with env.final_det 300: one
         CP-SAT worker, the state's solution as hint).
  gate   D-bar, Db = mu(L/X100hfe) - Best7_mu (SB's means): above-bar with 1 % and a positive lower bound (L/X100hfe at
         or over SB's bar Best7 + theta = 1,038.46), below-bar otherwise; D-est, E = mu_m(L/X100hf) - mu_m(L/X100hfe):
         estimate-gap with 1 % and a positive lower bound, no-gap otherwise; the readings. The means are explicit
         seeds: SC's arms over master seeds 1 and 2, SB's columns over SB's seeds (they must give SB's gate cells, and
         RZ's must give RZ's), TA/X100@4 and TA/X100hf@4 over seeds 1-4 (readings only). mu_m (the columns @m) reads
         E's two arms over their first two master seeds whose first plan made something: a first plan that made
         nothing ends the row at the start (gen_ptight.gen_om_t stops on a plan with no new candidate), a stalled
         search and not the fill data E splits; the row is kept and read in E12, the same difference on seeds 1 and 2.
Guards on each row as it ends: legal, in budget, no repeat, RV's start, no other refusal, a capped plan within the
budget left, a second stage keeps the runs, the cost is the calls', F3 is the row's own finish, every finish legal and
at least the state, a first plan that made nothing ends the row with nothing made; an h row's hints are the start and
then each plan's solution, an f row without h the start and then each plan's runs, a row without either has none; the
reads are the planner's: a public planner reads the estimate and never the u1 truth, a u1 planner reads the truth's data
and the estimate only where the L table keeps a slot with no u1 candidate, a planner without f reads neither; a TA row
never tries an absent slot, reads its table only and agrees with every revealed row; an L row has no lookups; a guard
row is SB's row (attempts, solution, plans, F3, F300 and the truth's reads); a prototype row gives the prototype's F300
exactly, a prototype's first master its runs and new candidates. Across the rows once all have ended: L/X100hfe's first
plan is L/X100fe's and TA/X100f's is SB's TA/X100hf's (the same seed: h changes only the later hints); the first master
of every L arm with f has L/X100's clauses (RV's at seed 1, RZ's at seed 2, EXTRA's RZ's at its seed) and of every new
TA row TA/X100's (RX's), unless it made nothing (gen_om_t records no clauses then). Nothing learns. The TA rows and
L/X100hf read the u1 pool and table (measurement only, as RQ to SB); the public arms read the planner's public pool.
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

import rl_tighten500 as SB
import gen_pfill as PF

SA, N, W = SB.SA, SB.N, SB.W
S, Z = N.S, N.Z
E, O, R, RS, T, V = N.E, N.O, N.R, N.RS, N.T, N.V
P = W.P

RV_OUT, RW_OUT, RX_OUT, RZ_OUT, SA_OUT = SB.RV_OUT, SB.RW_OUT, SB.RX_OUT, SB.RZ_OUT, SB.SA_OUT
SB_OUT = ROOT / "build/sb-tighten500"
SB_FILES = ("rows.json", "gate.json", "run.json", "inputs.json")
RV500 = SB.RV500
CELLS = SB.CELLS                                               # f1, f5, f3
HEAVY_CELL, MAX_HEAVY = SB.HEAVY_CELL, SB.MAX_HEAVY           # f5: SB's L/X100h there peaked at 24.6 GB
ARMS = ("L/X100hfe", "L/X100fe", "L/X100hf", "TA/X100f")       # at SEEDS
PUBLIC = ("L/X100hfe", "L/X100fe")                             # the arms that never read the u1 truth
DECISION_ARM = "L/X100hfe"
READ_ARMS = ("TA/X100", "TA/X100hf")                           # at READ_SEEDS (their seeds 1 and 2 are RX's and SB's)
SEEDS, READ_SEEDS = SB.SEEDS, (3, 4)
SAME_FIRST = {"L/X100hfe": "L/X100fe", "TA/X100f": "TA/X100hf"}  # an arm's first plan is this arm's (same seed)
L_F = ("L/X100hfe", "L/X100fe", "L/X100hf")                    # L arms with f: L/X100's clauses
GUARD_L, GUARD_TA = SB.GUARD_L, SB.GUARD_TA
GUARDS = (("plan", GUARD_TA, "TA/X100hf", 1), ("plan", GUARD_L, "L/X100h", 1))   # SB's rows
FINISH_SEED, BASE_DET, PRIMARY = SB.FINISH_SEED, SB.BASE_DET, SB.PRIMARY
ARM_WORKERS = 5
LIMIT_S = 24 * 3600                                            # S3: about twice the upper estimate
TH, FOUND, STATUSES = SB.TH, SB.FOUND, SB.STATUSES
PRESERVE = SB.PRESERVE + (SB_OUT,)
ENVS, Q_DIRS = SB.ENVS, SB.Q_DIRS
L_ARMS, ROWS, SB_ARMS = SB.L_ARMS, SB.ROWS, SB.ARMS
SKIP = ("master_s", "build_s")                                 # the seconds are not the plan
# The prototype (§1.4): its whole rows, one process each beside other probes: (F300 routed, digest of its solution);
# and its first masters alone: (runs, new candidates used).
PROTO = {("plan", "f1-n500-s9", "L/X100hfe", 1): (350, "72c4b4ab6fa9224a"),
         ("plan", "f5-n500-s9", "L/X100hfe", 1): (314, "1a7fe1b171e9092c"),
         ("plan", "f3-n500-s9", "L/X100hf", 1): (330, "ce38580fc31f34c5")}
PROTO_FIRST = {("plan", "f1-n500-s9", "L/X100fe", 1): (350, 111), ("plan", "f3-n500-s9", "L/X100fe", 1): (355, 132),
               ("plan", "f5-n500-s9", "L/X100fe", 1): (324, 130), ("plan", "f1-n500-s9", "L/X100fe", 2): (344, 112),
               ("plan", "f3-n500-s9", "L/X100fe", 2): (354, 136), ("plan", "f5-n500-s9", "L/X100fe", 2): (321, 118),
               ("plan", "f1-n500-s9", "L/X100hf", 1): (352, 118), ("plan", "f3-n500-s9", "L/X100hf", 1): (330, 0),
               ("plan", "f5-n500-s9", "L/X100hf", 1): (318, 135), ("plan", "f1-n500-s9", "L/X100hf", 2): (352, 110),
               ("plan", "f3-n500-s9", "L/X100hf", 2): (357, 144), ("plan", "f5-n500-s9", "L/X100hf", 2): (313, 122),
               ("plan", "f3-n500-s9", "L/X100hf", 3): (359, 124)}
# The next seed of an arm whose first plan made nothing at a seed of SEEDS (the prototype, §1.4): E reads it instead.
EXTRA = (("plan", "f3-n500-s9", "L/X100hf", 3),)
E_ARMS = ("L/X100hf", "L/X100hfe")                             # read by E over the seeds whose first plan made something
MADE = tuple(a + "@m" for a in E_ARMS)
DIFFS = {"Db": ("L/X100hfe", "Best7"), "E": ("L/X100hf@m", "L/X100hfe@m")}
READ_DIFFS = {"E12": ("L/X100hf", "L/X100hfe"), "Db_fe": ("L/X100fe", "Best7"), "Dl": ("L/X100hfe", "L/X100"),
              "Dfe": ("L/X100fe", "L/X100"), "Du": ("L/X100hf@m", "L/X100"), "Dhe": ("L/X100hfe", "L/X100fe"),
              "Dfe_h": ("L/X100hfe", "L/X100h"), "Df_L": ("L/X100hf@m", "L/X100h"), "Rp": ("OC", "L/X100hfe"),
              "Rr7": ("OC", "Best7"), "Rr9": ("OC", "Best9"), "Best9-Best7": ("Best9", "Best7"),
              "I_hf": ("TA/X100hf", "L/X100hf@m"),
              "Df_TA": ("TA/X100f", "TA/X100"), "Dh_TA_f": ("TA/X100hf", "TA/X100f"), "S_f": ("OC", "TA/X100f"),
              "S0@4": ("OC", "TA/X100@4"), "S_hf@4": ("OC", "TA/X100hf@4"), "Dt@4": ("TA/X100hf@4", "TA/X100@4")}
FOUR = tuple(a + "@4" for a in READ_ARMS)
COLS = SB.COLS + ARMS + ("Best9",) + MADE + FOUR


def read(path):
    return SB.read(path)


def rel(p):
    return SB.rel(p)


def pin_paths():
    files = SB.pin_paths() + [SB_OUT / n for n in SB_FILES]
    files += [ROOT / "scripts/rl_tighten500.py", ROOT / "scripts/rl_fill500.py", ROOT / "rl/gen_pfill.py"]
    return list(dict.fromkeys(files))


def pins():
    return {rel(p): R.sha(p) for p in pin_paths()}


def tasks(cells=CELLS, guards=GUARDS, proto=PROTO):
    """("plan", cell, arm, seed): the guard rows, the prototype's rows, then every other new row: the heavy cell's
    first (its two lanes are the longest), each group with the arms in turn, the seeds in turn and the cells in CELLS's
    order, EXTRA after the arms, the readings last."""
    out = [t for t in guards if t[1] in cells] + [t for t in proto if t[1] in cells]
    rest = [("plan", c, a, s) for a in ARMS for s in SEEDS for c in cells]
    rest += [t for t in EXTRA if t[1] in cells]
    rest += [("plan", c, a, s) for a in READ_ARMS for s in READ_SEEDS for c in cells]
    out += [t for t in rest if heavy(t)] + [t for t in rest if not heavy(t)]
    return list(dict.fromkeys(out))


def key(t):
    return SB.key(t)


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
    return SB.digest(sol)


def is_new(t):
    """A task of this round's: an arm at SEEDS, a reading at READ_SEEDS or EXTRA."""
    _, c, a, s = t
    return (a in ARMS and s in SEEDS) or (a in READ_ARMS and s in READ_SEEDS) or tuple(t) in EXTRA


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
    tight, src = PF.PLANNERS[planner]
    t0 = time.perf_counter()
    env = _env(source, cell)
    meta = E.D.N3.Meta(env.dc)
    gone = O.absent(env)
    if table == "L":
        qtab, drop = T.read_q(Q_DIRS[source] / "q" / f"{cell}.npz", q_info["sha256"]), ()
    elif table == "TA":
        qtab, drop = O.Truth(env, P.NoLearned()), gone
    else:
        raise RuntimeError(f"no table {table}")
    truth = W.Truth.of_env(env) if src == "u1" else None
    env.work = Counter()
    t = time.perf_counter()
    with Z.seeded(seed):
        st, path, est = PF.plan_run(env, meta, qtab, planner, drop, truth)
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
    row["est_reads"] = dict(est)
    if table == "TA":
        row["lookups"] = dict(qtab.n)
        row["agree_pairs"], row["agree_bad"] = O.truth_agrees(env, st, qtab)
    row["task_s"] = time.perf_counter() - t0
    row["peak_mb"] = S.peak_mb()
    return row


# ---------------------------------------------------------------- guards
def refs(rv_rows, rw_frows, rz_rows, rx_rows, sb_rows):
    """SB's refs (RV's and RW's rows by (cell, arm), RZ's plan rows by (cell, arm, seed), RX's by (cell, arm)) and SB's
    rows by (cell, arm, seed)."""
    ref = SB.refs(rv_rows, rw_frows, rz_rows, rx_rows)
    ref["sb"] = {(x["cell"], x["arm"], x["seed"]): x for x in sb_rows}
    return ref


def old_row(ref, c, a, s):
    """(the row, its F3, its F300 at finish seed 1) of an earlier round: RV's L/X100 at seed 1, RZ's at seed 2, RX's
    TA/X100 at seed 1 (SB's old_row), else SB's row of arm a at seed s; None if no round has it."""
    x = SB.old_row(ref, c, a, s)
    if x is not None:
        return x
    y = ref["sb"].get((c, a, s))
    if y is None:
        return None
    return y, y["f3"], y["f300"][str(FINISH_SEED)]


def same_plan(x, y):
    """A plan's record x is y's on every key y has but the seconds."""
    return all(x.get(k) == v for k, v in y.items() if k not in SKIP)


def hints_of(path, start, tight):
    """The hints gen_ptight.gen_om_t records: the start and then each plan's solution (h) or each plan's runs (its
    candidates, without h); gen_omplan.gen_om_x (no tightening) records none."""
    if not tight:
        return [None] * len(path)
    return [start] + [x["routed"] if "h" in tight else x["master"] for x in path[:-1]]


def reads_ok(r, table, tight, src):
    """The truth's and the estimate's reads are the planner's."""
    reads, est = r["truth_reads"], r["est_reads"]
    if set(reads) - {"data"} or set(est) - {"est"}:
        return False
    if "f" not in tight:
        return not reads and not est
    if src == "est":
        return not reads and est.get("est", 0) > 0
    return reads.get("data", 0) > 0 and (est.get("est", 0) > 0) == (table == "L")


def check_plan(r, ref, guards=GUARDS, proto=PROTO, proto_first=PROTO_FIRST):
    """The guards of a row (ref: refs()); raises on the first failure and returns what each guard covered."""
    n = Counter()
    k = key(r)
    _, c, a, s = k
    what = f"{a} seed {s} on {c}"
    table, planner = a.split("/")
    if (r["type"] != "plan" or not (is_new(k) or k in guards) or (r["table"], r["planner"]) != (table, planner)
            or planner not in PF.PLANNERS):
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
    tight, src = PF.PLANNERS[planner]
    if [x.get("hint_n") for x in r["path"]] != hints_of(r["path"], r["start"], tight):
        raise RuntimeError(f"a plan's hint is not its planner's: {what}")
    n["hints"] += len(r["path"])
    if r["path"][0]["used"] == 0:
        if len(r["path"]) != 1 or r["attempts"] or r["state_runs"] != r["start"]:
            raise RuntimeError(f"a first plan made nothing but the row made something: {what}")
        n["stuck"] += 1
    if not reads_ok(r, table, tight, src):
        raise RuntimeError(f"the reads are not the planner's (truth {r['truth_reads']}, estimate {r['est_reads']}): "
                           f"{what}")
    n["truth_reads"] += bool(r["truth_reads"])
    n["est_reads"] += bool(r["est_reads"])
    if table == "TA":
        if r["absent_tried"] or r["refused"]:
            raise RuntimeError(f"a TA row tried a slot with no u1 candidate: {what}")
        if r["agree_bad"] or not r["agree_pairs"] or not r["lookups"].get("truth") or r["lookups"].get("learned"):
            raise RuntimeError(f"a TA row's truth disagrees with revealed rows or was not read: {what}")
        n["truth_pairs"] += r["agree_pairs"]
        n["ta"] += 1
    elif "lookups" in r:
        raise RuntimeError(f"an L row has the TA table's lookups: {what}")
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
        if r["truth_reads"] != x.get("truth_reads", {}):
            raise RuntimeError(f"the guard row's truth reads are not its round's: {what}")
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


def check_across(rows, ref, cells=RV500):
    """The guards across rows: SAME_FIRST's first plans, and the first master's clauses of every L arm with f
    (L/X100's at the same seed) and of every new TA row (TA/X100's at seed 1). Raises on the first failure."""
    n = Counter()
    for c in cells:
        ta = first_plan(rows, ref, c, "TA/X100", 1).get("clauses")
        lx = {s: first_plan(rows, ref, c, "L/X100", s).get("clauses") for s in SEEDS}
        if ta is None or None in lx.values():
            raise RuntimeError(f"TA/X100's or L/X100's first plan made nothing on {c}")
        for s in SEEDS:
            for a, u in SAME_FIRST.items():
                if not same_plan(first_plan(rows, ref, c, a, s), first_plan(rows, ref, c, u, s)):
                    raise RuntimeError(f"{a}'s first plan is not {u}'s at seed {s} on {c}")
                n["same_first"] += 1
            for a, base in [(a, lx[s]) for a in L_F] + [("TA/X100f", ta)]:
                n[clauses_ok(first_plan(rows, ref, c, a, s), base,
                             f"{a}'s first master's clauses are not its table's X100's at seed {s} on {c}")] += 1
        for s in READ_SEEDS:
            for a in READ_ARMS:
                n[clauses_ok(first_plan(rows, ref, c, a, s), ta,
                             f"{a}'s first master's clauses are not TA/X100's at seed {s} on {c}")] += 1
        for _, x, a, s in EXTRA:
            z = ref["rz"].get((c, "L/X100", s)) if x == c else None
            if x == c and (not a.startswith("L/") or z is None or z["path"][0].get("clauses") is None):
                raise RuntimeError(f"no first plan of RZ's L/X100 at seed {s} on {c} for {a}")
            if x == c:
                n[clauses_ok(first_plan(rows, ref, c, a, s), z["path"][0]["clauses"],
                             f"{a}'s first master's clauses are not its table's X100's at seed {s} on {c}")] += 1
    return dict(n)


def clauses_ok(x, base, what):
    """The counter's key for a first plan whose clauses are base ("clauses") or that made nothing and so recorded none
    ("no_clauses"); raises `what` otherwise."""
    if x["used"] == 0 and "clauses" not in x:
        return "no_clauses"
    if x.get("clauses") != base:
        raise RuntimeError(what)
    return "clauses"


def check_rows(rows, ref, cells=RV500, guards=GUARDS, proto=PROTO, proto_first=PROTO_FIRST):
    """Every row's guards, the set of rows (one per task) and the guards across rows; raises on the first failure."""
    got = Counter(key(r) for r in rows)
    if set(got) != set(tasks(cells, guards, proto)) or set(got.values()) != {1}:
        raise RuntimeError("a row is missing or repeated")
    n = Counter()
    for r in rows:
        n.update(check_plan(r, ref, guards, proto, proto_first))
        n[f"{r['table']}_rows"] += 1
    n.update(check_across(rows, ref, cells))
    n["rows"] = len(rows)
    return dict(n)


# ---------------------------------------------------------------- the draws
def draws(rows, sb_rows, rx_rows, rz_rows, rw_frows, cells=RV500, guards=GUARDS):
    """(plan, fin) in RZ's form: SB's (rl_tighten500.draws: L/X100 and L/X30E from RV, RW and RZ, SB's arms at their
    seeds with TA/X100's seed 1 RX's; fin RZ's finish draws of RW's 21 rows) and this round's new rows (SC's arms at
    seeds 1 and 2, EXTRA, TA/X100 and TA/X100hf at seeds 3 and 4). The guard rows give SB's values (guarded) and are
    not read again."""
    plan, fin = SB.draws(sb_rows, rx_rows, rz_rows, rw_frows, cells)
    for r in rows:
        if r["cell"] in cells and key(r) not in guards and is_new(key(r)):
            plan.setdefault((r["cell"], r["arm"]), {})[r["seed"]] = r["f300"][str(FINISH_SEED)]["routed"]
    return {k: dict(sorted(v.items())) for k, v in plan.items()}, fin


def seeds_of(plan, c, a, seeds):
    """plan[(c, a)]'s draws at exactly these seeds, in order (raises if it has others or misses one)."""
    got = plan.get((c, a), {})
    if sorted(got) != sorted(seeds):
        raise RuntimeError(f"{a} on {c} has seeds {sorted(got)}, not {sorted(seeds)}")
    return [got[s] for s in seeds]


def stuck_of(rows):
    """(cell, arm, seed) of the rows whose first plan made nothing (the row is then the start's: check_plan)."""
    return {(r["cell"], r["arm"], r["seed"]) for r in rows if r["path"][0]["used"] == 0}


def made_seeds(plan, stuck, c, a, k=len(SEEDS)):
    """The first k master seeds of arm a on c whose first plan made something (E's reads); raises if fewer have."""
    m = [s for s in sorted(plan.get((c, a), {})) if (c, a, s) not in stuck][:k]
    if len(m) < k:
        raise RuntimeError(f"{a} on {c} has {len(m)} seeds whose first plan made something, not {k}")
    return m


def means(plan, fin, ceils, cells=RV500, stuck=frozenset()):
    """by[(cell, column)]: SB's columns from SB's draws alone (its arms at seeds 1 and 2: rl_tighten500.means), SC's
    arms over seeds 1 and 2 (an arm with EXTRA's seed must have it too), Best9 (Best7 and the public arms), E's arms
    over their first two seeds whose first plan made something (@m; stuck: stuck_of), TA/X100@4 and TA/X100hf@4 over
    seeds 1-4."""
    sb = {}
    for (c, a), d in plan.items():
        sb[(c, a)] = {s: v for s, v in d.items() if s in SEEDS} if a in SB_ARMS else d
    by = SB.means(sb, fin, ceils, cells)
    for c in cells:
        for a in SB_ARMS:
            seeds_of(sb, c, a, SEEDS)
        for a in ARMS:
            have = SEEDS + tuple(t[3] for t in EXTRA if t[1:3] == (c, a))
            by[(c, a)] = float(np.mean(seeds_of(plan, c, a, have)[:len(SEEDS)]))
        by[(c, "Best9")] = max([by[(c, "Best7")]] + [by[(c, a)] for a in PUBLIC])
        for a in E_ARMS:
            by[(c, a + "@m")] = float(np.mean([plan[(c, a)][s] for s in made_seeds(plan, stuck, c, a)]))
        for a in READ_ARMS:
            by[(c, a + "@4")] = float(np.mean(seeds_of(plan, c, a, SEEDS + READ_SEEDS)))
    return by


# ---------------------------------------------------------------- gate
def decide(d):
    above = d["Db"]["rel"] >= TH and d["Db"]["lower"] > 0
    gap = d["E"]["rel"] >= TH and d["E"]["lower"] > 0
    return (dict(bar="above-bar" if above else "below-bar", est="estimate-gap" if gap else "no-gap"),
            {"above_bar": above, "estimate_gap": gap})


def gate(rows, sb_rows, sb_gate, rx_rows, rz_rows, rz_gate, rw_frows, ceils, rv_rows=(), cells=RV500):
    runs = {r["cell"]: r["runs"] for r in rw_frows}
    theta = TH * sum(runs[c] for c in cells)
    plan, fin = draws(rows, sb_rows, rx_rows, rz_rows, rw_frows, cells)
    stuck = stuck_of(rows)
    by = means(plan, fin, ceils, cells, stuck)
    if any(by[(c, a)] != rz_gate["cells"][c][a] for c in cells for a in ROWS + ("Best6",)):
        raise RuntimeError("the means do not give RZ's")
    if any(by[(c, a)] != sb_gate["cells"][c][a] for c in cells for a in SB.COLS):
        raise RuntimeError("the means do not give SB's")
    d = T._diffs(by, runs, cells, DIFFS)
    dec, checks = decide(d)
    out = {"threshold": TH, "theta": theta, "primary": PRIMARY, "seeds": list(SEEDS), "read_seeds": list(READ_SEEDS),
           "bar": sum(by[(c, "Best7")] for c in cells) + theta, "decision": dec, "checks": checks, "diffs": d,
           "sums": {a: sum(by[(c, a)] for c in cells) for a in COLS},
           "cells": {c: {a: by[(c, a)] for a in COLS} for c in cells},
           "draws": {c: {a: plan[(c, a)] for a in ARMS + READ_ARMS + ("L/X100h", "L/X100")} for c in cells},
           "stuck": sorted(f"{c} {a} {s}" for c, a, s in stuck),
           "made_seeds": {c: {a: made_seeds(plan, stuck, c, a) for a in E_ARMS} for c in cells}}
    out["readings"] = readings(rows, sb_rows, plan, by, runs, ceils, cells)
    return out


def masters_of(r, ceil, f300):
    """One row's masters (SB's readings): the first against ALL*, the later ones against the state before them."""
    p = r["path"]
    state = [r["start"]] + [x.get("routed") for x in p[:-1]]
    later = [(x["master"], q) for x, q in zip(p[1:], state[1:])]
    return dict(
        calls=len(p), first=p[0]["master"], first_used=p[0]["used"], all_star=ceil,
        first_above_all=p[0]["master"] > ceil, first_minus_state=p[0]["master"] - r["state_runs"],
        later_below=sum(m < q for m, q in later), later_same=sum(m == q for m, q in later),
        later_above=sum(m > q for m, q in later), status=[x["master_status"] for x in p],
        status2=[x["status2"] for x in p], cost=r["cost"], master_s=sum(x["master_s"] for x in p),
        build_s=sum(x.get("build_s", 0.) for x in p), fill_rows=p[0].get("fill_rows"),
        fill_terms=p[0].get("fill_terms"), loads=p[0].get("loads"), clauses=p[0].get("clauses"),
        attempts=len(r["attempts"]), budget=r["budget"], stopped_left=len(r["attempts"]) < r["budget"],
        refused=len(r["refused"]), state=r["state_runs"], f3=r["routed"], f300=f300, plan_s=r.get("plan_s"),
        task_s=r.get("task_s"), peak_mb=r.get("peak_mb"), truth_reads=r.get("truth_reads"),
        est_reads=r.get("est_reads"))


def readings(rows, sb_rows, plan, by, runs, ceils, cells=RV500):
    """Not gates: the other differences; each new row's masters; the made sets of the public arms against the u1
    control, against each other and against SB's L/X100h, and of TA/X100f against SB's TA/X100hf; the four-seed
    draws of TA/X100 and TA/X100hf (per-cell sd, the means of seeds 3 and 4); the reads; the rows' time and memory."""
    out = {"diffs": T._diffs(by, runs, cells, READ_DIFFS)}
    out["masters"] = {f"{r['cell']} {r['arm']} {r['seed']}": masters_of(r, ceils[r["cell"]]["ALL"],
                                                                         r["f300"][str(FINISH_SEED)]["routed"])
                      for r in rows if r["cell"] in cells}
    mine = {key(r): r for r in rows}
    sb = {key(r): r for r in sb_rows}
    made = {}
    for c in cells:
        for s in SEEDS:
            for a, b, where in (("L/X100hfe", "L/X100hf", mine), ("L/X100hfe", "L/X100fe", mine),
                                ("L/X100hfe", "L/X100h", sb), ("L/X100fe", "L/X100h", sb),
                                ("TA/X100f", "TA/X100hf", sb)):
                x, y = mine.get(("plan", c, a, s)), where.get(("plan", c, b, s))
                if x is not None and y is not None:
                    u, v = set(x["attempts"]), set(y["attempts"])
                    made[f"{c} {a} {s} vs {b}"] = dict(n=len(u), other=len(v), with_=len(u & v))
    out["made"] = made
    noise = {}
    for c in cells:
        for a in READ_ARMS:
            v = [plan[(c, a)][s] for s in SEEDS + READ_SEEDS]
            noise[f"{c} {a}"] = dict(draws=v, sd=float(np.std(v, ddof=1)), mean12=float(np.mean(v[:2])),
                                     mean34=float(np.mean(v[2:])))
    out["noise"] = noise
    out["arms"] = {a: dict(sum=sum(by[(c, a)] for c in cells), cells={c: by[(c, a)] for c in cells},
                           draws={c: plan[(c, a)] for c in cells}) for a in ARMS + READ_ARMS + ("L/X100h", "L/X100")}
    out["reads"] = {a: dict(est=sum(r["est_reads"].get("est", 0) for r in rows if r["arm"] == a),
                            truth=sum(r["truth_reads"].get("data", 0) for r in rows if r["arm"] == a))
                    for a in ARMS + READ_ARMS}
    out["time"] = {a: dict(rows=sum(r["arm"] == a for r in rows), task_s=sum(r["task_s"] for r in rows if r["arm"] == a),
                           task_s_max=max((r["task_s"] for r in rows if r["arm"] == a), default=0),
                           peak_mb_max=max(((r.get("peak_mb") or 0) for r in rows if r["arm"] == a), default=0),
                           f300_wall=sum(r["f300"][str(FINISH_SEED)]["wall"] for r in rows if r["arm"] == a),
                           f300_status=dict(Counter(r["f300"][str(FINISH_SEED)]["status"] for r in rows
                                                    if r["arm"] == a)))
                   for a in ARMS + READ_ARMS + ("L/X100h",)}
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
                      f"calls {len(r['path'])} cost {r['cost']:.0f} est {r['est_reads'].get('est', 0)} "
                      f"truth {r['truth_reads'].get('data', 0)} plan {r['plan_s']:.0f}s task {r['task_s']:.0f}s "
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
    p.add_argument("--out", default="build/sc-fill500")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    if not PROTO or not PROTO_FIRST or any(None in v for v in list(PROTO.values()) + list(PROTO_FIRST.values())):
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
        sb_rows, sb_gate = read(SB_OUT / "rows.json"), read(SB_OUT / "gate.json")
        ref = refs(rv_rows, rw_frows, rz_rows, rx_rows, sb_rows)
        t = time.perf_counter()
        rows = run_tasks(out, q_infos, ref)
        status["stages"]["tasks_s"] = time.perf_counter() - t
        R.write(out / "rows.json", rows)
        status["guards"]["rows"] = check_rows(rows, ref)
        print("ROWS DONE " + json.dumps(status["guards"]["rows"]), flush=True)
        g = gate(rows, sb_rows, sb_gate, rx_rows, rz_rows, rz_gate, rw_frows, ceils, rv_rows)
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
