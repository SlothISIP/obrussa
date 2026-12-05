"""SB: the driver of the tightened masters at 500 runs (scripts/rl_tighten500.py): its constants, tasks, pins and
preserve set, the heavy limit, the worker, the guards on a row and across the rows, the draws and means, the gate's
three rows and its readings, and the pool. The tightened masters are rl/gen_ptight.py's (tests/test_gen_ptight.py);
the environment, X100, the finish and RZ's draws and means are RJ's, RU's, RW's and RZ's (tests/test_rl_noise500.py and
the ones it names).
  python tests/test_rl_tighten500.py"""
from collections import Counter
import contextlib
import copy
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
import frozen
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import rl_tighten500 as X

N, SA, W = X.N, X.SA, X.W
CELLS = X.RV500
F1, F3, F5 = CELLS
RUNS = {c: 100 for c in CELLS}                                  # theta = 3 runs
START = 40
L6 = {"L/base": 60, "L/X30": 55, "L/X30H": 62, "L/X30E": 64, "L/X100": 63, "L/X": 65, "OC": 70}   # RZ's (flat) means
VAL = {"L/X100h": 63, "TA/X100": 66, "TA/X100h": 67, "TA/X100hf": 68, "TA/X100hfp": 69}           # a new row's F300
ALL = 80
BASE_CLAUSES = {F1: 2000, F3: 3000, F5: 5000}                   # TA/X100's first master's clauses


# ---------------------------------------------------------------- rows
def rung(det, v, status=None):
    return dict(det=det, routed=v, status=status or ("UNKNOWN" if det == X.BASE_DET else "FEASIBLE"), solver_routed=v,
                bound=None, wall=float(det), total_s=det + 5., legalized=0, sol=list(range(v)))


def rec(made, left, master, used, routed, clauses=None, hint=None):
    """A plan's record as gen_omplan.gen_om_x writes it; with a hint, gen_ptight.gen_om_t's (hint_n and the model's
    size added). A plan that uses no new candidate is a stop."""
    x = dict(made=made, left=left, master=master, used=used, master_status="FEASIBLE", master_s=2., status1="FEASIBLE",
             runs1=master, used1=used, status2="FEASIBLE" if used else None, used2=used if used else None,
             routed=routed)
    if used:
        x.update(status="RJ_COMMON_REPAIR", clauses=clauses, legalized=0)
    if hint is not None:
        x.update(hint_n=hint, build_s=1., fill_rows=0, fill_terms=0, loads=0, closed=0)
    return x


def path_of(cell, arm, seed):
    """Two plans and a stop. The first plan is its untightened arm's on the same table and seed (f changes it), its
    clauses TA/X100's (and PQ with p); an h arm hints the later masters with the routed runs, gen_om_x with the plan's
    candidates (hint_n only in gen_om_t's records)."""
    table, planner = arm.split("/")
    tight = W.PLANNERS[planner]
    base = BASE_CLAUSES[cell] if table == "TA" else 1000 + seed
    clauses = base + (X.PQ[cell] if "p" in tight else 0)
    m0, u0 = (68 + seed, 2) if "f" in tight else (70 + seed, 3)
    h = "h" in tight

    def hint(routed, master):
        return None if not tight else routed if h else master
    p0 = rec(0, 5, m0, u0, START + 2, clauses, hint(START, START))
    p1 = rec(u0, 5 - u0, START + 4, 1, START + 3, clauses + 1, hint(START + 2, m0))
    p2 = rec(u0 + 1, 4 - u0, START + 3, 0, START + 3, None, hint(START + 3, START + 4))
    return [p0, p1, p2]


def prow(cell, arm, seed, f300=None, f3=None, path=None):
    """A new row: F300 VAL's unless given, F3 two less; its attempts the plans' new candidates."""
    table, planner = arm.split("/")
    tight = W.PLANNERS[planner]
    f300 = VAL[arm] if f300 is None else f300
    f3 = f300 - 2 if f3 is None else f3
    path = path_of(cell, arm, seed) if path is None else path
    n = sum(x["used"] for x in path)
    attempts = list(range(10, 10 + n))
    r = dict(type="plan", cell=cell, arm=arm, table=table, planner=planner, seed=seed, runs=RUNS[cell], budget=5,
             start=START, start_ids=[0, 1], attempts=attempts, accepted=list(attempts), refused=[],
             refusal_hist={X.FOUND: 0}, before_final_read=f3, routed=f3, sol=list(range(f3)), valid=True,
             final_read=dict(status="UNKNOWN", legalized=0), kinds={"Z": n}, path=path, cost=W.cost(path), plan_s=7.,
             state_runs=f3, visible_n=900, f3=rung(X.BASE_DET, f3), f300={"1": rung(X.PRIMARY, f300)}, absent=4,
             absent_tried=0, truth_reads={}, task_s=20., peak_mb=100)
    if "f" in tight:
        r["truth_reads"]["data"] = 5
    if "p" in tight:
        r["truth_reads"]["fails"] = 3
    if table == "TA":
        r.update(lookups={"truth": 10, "fail": 2}, agree_pairs=7, agree_bad=0)
    return r


def rv_rows():
    """RV's rows: L/X100's path is path_of's at seed 1, the other arms' a stop; RW's F3 is the routed runs."""
    out = []
    for c in CELLS:
        for a in X.L_ARMS:
            v = L6[a] - 2
            path = path_of(c, "L/X100", 1) if a == "L/X100" else [rec(0, 5, v, 0, v)]
            n = sum(x["used"] for x in path)
            out.append(dict(cell=c, arm=a, start=START, start_ids=[0, 1], attempts=list(range(1, 1 + n)),
                            sol=list(range(v)), routed=v, before_final_read=v,
                            final_read=dict(status="UNKNOWN", legalized=0), budget=5, runs=RUNS[c], cost=W.cost(path),
                            path=path, task_s=30., peak_mb=200))
    return out


def rw_frows():
    return [dict(cell=c, arm=a, runs=RUNS[c], rungs={str(X.BASE_DET): rung(X.BASE_DET, L6[a] - 2),
                                                     str(X.PRIMARY): rung(X.PRIMARY, L6[a])},
                 replay=dict(state_runs=L6[a] - 2, visible=900)) for c in CELLS for a in X.ROWS]


def zrow(c, a, s, v):
    path = path_of(c, "L/X100", s) if a == "L/X100" else [rec(0, 5, v - 2, 0, v - 2)]
    n = sum(x["used"] for x in path)
    return dict(type="plan", cell=c, arm=a, planner=N.PLANNER[a], seed=s, runs=RUNS[c], budget=5, start=START,
                start_ids=[0, 1], attempts=list(range(20, 20 + n)), accepted=list(range(20, 20 + n)), refused=[],
                refusal_hist={X.FOUND: 0}, before_final_read=v - 2, routed=v - 2, sol=list(range(v - 2)), valid=True,
                final_read=dict(status="UNKNOWN", legalized=0), kinds={}, path=path, cost=W.cost(path), plan_s=7.,
                state_runs=v - 2, visible_n=900, f3=rung(X.BASE_DET, v - 2), f300={"1": rung(X.PRIMARY, v)},
                task_s=40., peak_mb=300)


def rz_rows():
    """RZ's rows: the plans of X100 (seeds 2-9) and X30E (2-5), RW's 21 rows at finish seeds 2 and 3; flat."""
    out = [zrow(c, a, s, L6[a]) for c in CELLS for a in N.NOISE for s in N.SEEDS[a][1:]]
    out += [dict(type="finish", cell=c, arm=a, seeds=[2, 3], f300={"2": rung(X.PRIMARY, L6[a]),
                                                                    "3": rung(X.PRIMARY, L6[a])})
            for c in CELLS for a in X.ROWS]
    return out


def rz_gate():
    return {"cells": {c: dict(L6, Best6=65) for c in CELLS}}


def rx_rows(v=None):
    """RX's TA/X100 rows (path_of's at seed 1; F300 VAL's unless v(cell)) and its L/X100 guard row on f1."""
    out = []
    for c in CELLS:
        val = VAL["TA/X100"] if v is None else v(c)
        path = path_of(c, "TA/X100", 1)
        n = sum(x["used"] for x in path)
        out.append(dict(cell=c, arm="TA/X100", table="TA", planner="X100", start=START, attempts=list(range(30, 30 + n)),
                        sol=list(range(val - 2)), routed=val - 2, budget=5, path=path, cost=W.cost(path),
                        state_runs=val - 2, plan_s=9., task_s=50., peak_mb=400,
                        rungs={str(d): rung(d, val - 2 if d == X.BASE_DET else val) for d in (3, 10, 30, 100, 300)}))
    out.append(dict(cell=F1, arm="L/X100", table="L", planner="X100", attempts=[99], sol=[0], routed=1, path=[],
                    rungs={}))
    return out


def ceils():
    return {c: {"ALL": ALL} for c in CELLS}


def ref_of(rx=None):
    return X.refs(rv_rows(), rw_frows(), rz_rows(), rx or rx_rows())


def guard_row(ref, cell, arm, seed):
    """A guard row: its round's row (attempts, solution, plans, F3 and F300)."""
    x, f3, f300 = X.old_row(ref, cell, arm, seed)
    r = prow(cell, arm, seed, f300=f300["routed"], f3=f3["routed"], path=copy.deepcopy(x["path"]))
    r["attempts"], r["accepted"], r["sol"] = list(x["attempts"]), list(x["attempts"]), list(x["sol"])
    r["f3"]["sol"], r["f300"]["1"]["sol"] = list(f3["sol"]), list(f300["sol"])
    return r


def rows_of(v=None, ref=None):
    """Every task's row: a guard row is its round's, a new row's F300 v(cell, arm, seed) (VAL's unless given)."""
    ref = ref or ref_of()
    out = []
    for t in X.tasks():
        _, c, a, s = t
        out.append(guard_row(ref, c, a, s) if t in X.GUARDS else prow(c, a, s, None if v is None else v(c, a, s)))
    return out


def gate_of(v=None, rx=None, gate=None):
    rows = rows_of(v)
    return X.gate(rows, rx or rx_rows(), rz_rows(), gate or rz_gate(), rw_frows(), ceils(), rv_rows())


def cells(f1, f3, f5):
    """v(cell, arm, seed) giving one arm's value per cell (the others VAL's)."""
    by = {F1: f1, F3: f3, F5: f5}
    return lambda c, a, s: by[c]


def only(arm, v):
    """v(cell, arm, seed) with v(cell, seed) for arm and VAL's for the rest."""
    return lambda c, a, s: v(c, s) if a == arm else VAL[a]


# ---------------------------------------------------------------- driver
class Driver(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(X.CELLS, ("f1-n500-s9", "f5-n500-s9", "f3-n500-s9"))
        self.assertEqual(X.RV500, ("f1-n500-s9", "f3-n500-s9", "f5-n500-s9"))
        self.assertEqual((X.HEAVY_CELL, X.MAX_HEAVY), ("f5-n500-s9", 2))
        self.assertEqual(X.ARMS, ("L/X100h", "TA/X100", "TA/X100h", "TA/X100hf", "TA/X100hfp"))
        self.assertEqual(X.TA_ARMS, X.ARMS[1:])
        self.assertEqual(X.UNTIGHT, {"L/X100h": "L/X100", "TA/X100h": "TA/X100"})
        self.assertEqual((X.SEEDS, X.OLD), ((1, 2), (("TA/X100", 1),)))
        self.assertEqual((X.GUARD_L, X.GUARD_TA), ("f1-n500-s9", "f3-n500-s9"))
        self.assertEqual(X.GUARDS, (("plan", F3, "TA/X100", 1), ("plan", F1, "L/X100", 1), ("plan", F1, "L/X100", 2)))
        self.assertEqual((X.FINISH_SEED, X.BASE_DET, X.PRIMARY), (1, 3, 300))
        self.assertEqual((X.ARM_WORKERS, X.LIMIT_S, X.TH), (5, 24 * 3600, .01))
        self.assertEqual(X.PQ, {F1: 27, F3: 226, F5: -2})
        self.assertEqual(X.DIFFS, {"Dh": ("L/X100h", "L/X100"), "Rr7": ("OC", "Best7"), "S0": ("OC", "TA/X100"),
                                   "St": ("OC", "TA/X100hfp")})
        self.assertEqual(X.READ_DIFFS, {
            "Rr": ("OC", "Best6"), "Best7-Best6": ("Best7", "Best6"), "Dh_TA": ("TA/X100h", "TA/X100"),
            "Df": ("TA/X100hf", "TA/X100h"), "Dp": ("TA/X100hfp", "TA/X100hf"), "Dt": ("TA/X100hfp", "TA/X100"),
            "I0": ("TA/X100", "L/X100"), "Ih": ("TA/X100h", "L/X100h"), "S_h": ("OC", "TA/X100h"),
            "S_hf": ("OC", "TA/X100hf"), "S_best": ("OC", "TA4"), "ALL*-TA/X100hfp": ("ALL*", "TA/X100hfp")})
        self.assertEqual(X.COLS, X.ROWS + X.ARMS + ("Best6", "Best7", "TA4", "ALL*"))
        self.assertEqual(X.FOUND, "U1_ABSENT_OR_DUP")
        self.assertEqual(X.STATUSES, ("OPTIMAL", "FEASIBLE", "UNKNOWN"))
        self.assertEqual((X.RV_OUT, X.RW_OUT, X.RX_OUT, X.RZ_OUT, X.SA_OUT),
                         tuple(ROOT / d for d in ("build/rv-scale500", "build/rw-finish500", "build/rx-info500",
                                                  "build/rz-noise500", "build/sa-finish1000")))
        self.assertEqual(X.ENVS, N.ENVS)
        self.assertEqual(X.Q_DIRS, N.Q_DIRS)

    def test_the_prototype_is_four_set_rows_and_five_first_masters(self):
        self.assertEqual(list(X.PROTO), [("plan", F1, "L/X100h", 1), ("plan", F1, "TA/X100h", 1),
                                         ("plan", F5, "TA/X100hfp", 1), ("plan", F3, "TA/X100hfp", 1)])
        for routed, d in X.PROTO.values():
            self.assertIsInstance(routed, int)
            self.assertRegex(d, r"^[0-9a-f]{16}$")
        self.assertEqual(list(X.PROTO.values()), [(350, "2c161182ca88c828"), (341, "1f93916855860226"),
                                                  (322, "6c30aea65dd42ab7"), (359, "a333a6460d8f3a35")])
        self.assertEqual(X.PROTO_FIRST, {("plan", F1, "TA/X100hfp", 1): (349, 121),
                                         ("plan", F3, "TA/X100hfp", 1): (350, 145),
                                         ("plan", F5, "TA/X100hfp", 1): (317, 134),
                                         ("plan", F3, "TA/X100hf", 1): (354, 103),
                                         ("plan", F5, "TA/X100hf", 1): (314, 112)})

    def test_every_planner_is_x100_and_its_tightenings(self):
        self.assertEqual({a.split("/")[1] for a in X.ARMS}, set(W.PLANNERS))
        self.assertEqual({a.split("/")[1] for a in X.TA_ARMS}, set(W.PLANNERS))
        self.assertEqual(set(X.PROTO) | set(X.PROTO_FIRST) <= set(X.tasks()), True)
        self.assertTrue(all(k[2] in X.ARMS and (k[2], k[3]) not in X.OLD for k in set(X.PROTO) | set(X.PROTO_FIRST)))

    def test_tasks_put_the_guards_then_the_prototypes_then_the_arms_in_turns(self):
        ts = X.tasks()
        self.assertEqual(len(ts), 30)
        self.assertEqual(ts[:3], list(X.GUARDS))
        self.assertEqual(ts[3:7], list(X.PROTO))
        new = {("plan", c, a, s) for a in X.ARMS for s in X.SEEDS for c in CELLS if (a, s) not in X.OLD}
        self.assertEqual(len(new), 27)
        self.assertEqual(set(ts), new | set(X.GUARDS))
        rest = [t for t in ts[7:]]
        order = [("plan", c, a, s) for a in reversed(X.ARMS) for s in X.SEEDS for c in X.CELLS
                 if (a, s) not in X.OLD and ("plan", c, a, s) not in X.PROTO]
        self.assertEqual(rest, order)
        self.assertEqual(len(set(ts)), 30)
        self.assertEqual(X.tasks(cells=(F3,), proto={})[:1], [X.GUARDS[0]])

    def test_a_rows_key_is_its_tasks(self):
        self.assertEqual(X.key(prow(F3, "TA/X100hf", 2)), ("plan", F3, "TA/X100hf", 2))
        self.assertEqual(X.key(("plan", F3, "TA/X100hf", 2)), ("plan", F3, "TA/X100hf", 2))

    @frozen.needs("m0b")
    def test_pins_hold_rxs_outputs_sas_pins_and_the_code(self):
        names = [X.rel(p) for p in X.pin_paths()]
        for p in SA.pin_paths():
            self.assertIn(X.rel(p), names)
        for n in ("rows.json", "gate.json", "run.json", "inputs.json"):
            self.assertIn(f"build/rx-info500/{n}", names)
            self.assertIn(f"build/rz-noise500/{n}", names)
        for n in ("scripts/rl_tighten500.py", "rl/gen_ptight.py", "scripts/rl_info500.py", "scripts/rl_finish1000.py",
                  "scripts/rl_noise500.py", "rl/gen_omplan.py", "rl/gen_omcost.py", "rl/gen_pnoise.py",
                  "rl/gen_oracle.py", "rl/gen_env.py"):
            self.assertIn(n, names)
        self.assertEqual(len(names), len(set(names)))

    def test_preserve_holds_the_earlier_rounds_outputs(self):
        self.assertTrue(set(SA.PRESERVE) < set(X.PRESERVE))
        for d in ("build/rv-scale500", "build/rw-finish500", "build/rx-info500", "build/rz-noise500",
                  "build/sa-finish1000"):
            self.assertIn(ROOT / d, X.PRESERVE)
        self.assertNotIn(ROOT / "build/as1", X.PRESERVE)
        self.assertNotIn(ROOT / "build/sb-tighten500", X.PRESERVE)

    def test_the_digest_is_sas(self):
        self.assertEqual(X.digest([3, 1, 2]), SA.digest([3, 1, 2]))
        self.assertEqual(len(X.digest(range(5))), 16)


class Heavy(unittest.TestCase):
    def test_a_heavy_task_waits_while_two_are_in_flight(self):
        q = [("plan", F5, "TA/X100h", 2), ("plan", F1, "TA/X100h", 2), ("plan", F3, "TA/X100h", 2)]
        two = {1: ("plan", F5, "TA/X100", 2), 2: ("plan", F5, "L/X100h", 2)}
        self.assertEqual(X.next_task(q, two), ("plan", F1, "TA/X100h", 2))
        self.assertEqual(X.next_task(q, two), ("plan", F3, "TA/X100h", 2))
        self.assertIsNone(X.next_task(q, two))
        self.assertEqual(q, [("plan", F5, "TA/X100h", 2)])
        self.assertEqual(X.next_task(q, {1: two[1]}), ("plan", F5, "TA/X100h", 2))

    def test_the_queues_order_holds_under_the_limit(self):
        q = [("plan", F5, "TA/X100", 2), ("plan", F3, "TA/X100", 2)]
        self.assertEqual(X.next_task(q, {}), ("plan", F5, "TA/X100", 2))

    def test_every_arm_on_the_heavy_cell_is_heavy(self):
        self.assertTrue(all(X.heavy(("plan", F5, a, s)) for a in X.ARMS for s in X.SEEDS))
        self.assertFalse(any(X.heavy(("plan", c, a, 1)) for c in (F1, F3) for a in X.ARMS))


# ---------------------------------------------------------------- worker
class St:
    def __init__(self, attempted=(), sol=(0, 1)):
        self.attempted, self.accepted, self.refused, self.sol = tuple(attempted), tuple(attempted), (), tuple(sol)


class FakeEnv:
    """A cell whose own finish (F3) routes one run more than the state."""
    def __init__(self, cell, start_det=3.):
        self.cell, self.final_det, self.budget = cell, start_det, 5
        self.initial = St()
        self.dc = types.SimpleNamespace(runs=list(range(9)), keys=list(range(20)), K={c: c for c in range(20)})
        self.seen = []
        self.work = Counter()

    def visible(self, st):
        return set(st.sol)

    def finish(self, st):
        self.seen.append(("env", self.final_det))
        fin = St(st.attempted, st.sol + (100,))
        return fin, dict(status="FEASIBLE", routed=len(fin.sol), bound=None, wall=self.final_det, legalized=0,
                         total_s=self.final_det + 1)


class Worker(unittest.TestCase):
    def setUp(self):
        self.envs, self.plans, self.reads, self.tables, self.seed = [], [], [], [], [1]
        old_envs, old_q = dict(X.ENVS), dict(X.Q_DIRS)
        self.addCleanup(lambda: (X.ENVS.clear(), X.ENVS.update(old_envs), X.Q_DIRS.clear(), X.Q_DIRS.update(old_q)))

        def make(cell):
            e = FakeEnv(cell)
            self.envs.append(e)
            return e
        X.ENVS["fake"] = make
        X.Q_DIRS["fake"] = Path("qdir")

        @contextlib.contextmanager
        def seeded(seed):
            self.seed.append(seed)
            try:
                yield
            finally:
                self.seed.append(1)

        class Truth:                                            # the u1 truth of gen_ptight (f and p read it)
            def __init__(self, env):
                self.env, self.n = env, Counter(data=3, fails=2)

        class Table:                                            # table TA (gen_oracle.Truth with NoLearned)
            def __init__(me, env, nl):
                self.tables.append((env.cell, nl))
                env.work["table"] += 1
                me.n = Counter(truth=4)

        def absent(env):                                        # gen_oracle.absent: not the plan's work
            env.work["absent"] += 1
            return [7, 8, 9]

        def fake_plan(env, meta, qtab, planner, drop=(), truth=None):
            self.plans.append((meta, qtab, planner, list(drop), truth, self.seed[-1]))
            env.work["plan"] += 1
            return St((5, 6, 7), (0, 1, 5, 6)), [rec(0, 5, 9, 2, 4), rec(2, 3, 8, 0, 4)]

        def fake_finish(env, st, seed):
            env.seen.append(("z", env.final_det, seed))
            extra = int(env.final_det) // 10 + seed
            fin = St(st.attempted, st.sol + tuple(200 + i for i in range(extra)))
            return fin, dict(status="FEASIBLE", routed=len(fin.sol), bound=None, wall=env.final_det, legalized=0,
                             total_s=env.final_det + 2)

        def read_q(path, digest):
            self.reads.append((path, digest))
            return "LTAB"
        fake_w = types.SimpleNamespace(plan_run=fake_plan, cost=W.cost, PLANNERS=W.PLANNERS, TRUTH=W.TRUTH,
                                       Truth=types.SimpleNamespace(of_env=Truth))
        fake_o = types.SimpleNamespace(Truth=Table, absent=absent,
                                       truth_agrees=lambda env, st, q: (11, 0))
        fake_e = types.SimpleNamespace(D=types.SimpleNamespace(N3=types.SimpleNamespace(Meta=lambda dc: "meta")))
        for name, new in (("W", fake_w), ("O", fake_o), ("E", fake_e), ("P", types.SimpleNamespace(NoLearned=lambda: "NL")),
                          ("Z", types.SimpleNamespace(seeded=seeded, finish=fake_finish)),
                          ("T", types.SimpleNamespace(read_q=read_q)),
                          ("V", types.SimpleNamespace(kind_name=lambda bits: f"k{bits % 2}"))):
            p = mock.patch.object(X, name, new)
            p.start()
            self.addCleanup(p.stop)

    def test_an_l_row_reads_rvs_q_table_plans_with_its_seed_and_finishes_twice(self):
        r = X._body(("plan", "c", "L/X100h", 2), {"sha256": "abc"}, source="fake")
        self.assertEqual(self.reads, [(Path("qdir") / "q" / "c.npz", "abc")])
        self.assertEqual(self.plans, [("meta", "LTAB", "X100h", [], None, 2)])
        self.assertEqual(self.tables, [])
        self.assertEqual(self.envs[0].seen, [("env", 3.), ("z", 300., 1)])
        self.assertEqual(self.envs[0].final_det, 3.)
        self.assertEqual((r["type"], r["arm"], r["table"], r["planner"], r["seed"]), ("plan", "L/X100h", "L", "X100h", 2))
        self.assertEqual((r["f3"]["routed"], r["f3"]["status"], r["f3"]["det"]), (5, "FEASIBLE", 3))
        self.assertEqual((r["f3"]["sol"], r["routed"]), (r["sol"], 5))
        self.assertEqual(sorted(r["f300"]), ["1"])
        self.assertEqual((r["f300"]["1"]["routed"], r["f300"]["1"]["det"]), (4 + 31, 300))
        self.assertEqual(r["f300"]["1"]["sol"], [0, 1, 5, 6] + list(range(200, 231)))
        self.assertEqual((r["state_runs"], r["visible_n"], r["absent"], r["absent_tried"]), (4, 4, 3, 1))
        self.assertEqual((r["truth_reads"], r["cost"]), ({}, W.cost(r["path"])))
        self.assertEqual(r["kinds"], {"k1": 2, "k0": 1})
        self.assertNotIn("lookups", r)
        self.assertEqual(self.seed, [1, 2, 1])
        self.assertEqual(r["work"], {"plan": 1})                     # the plan's and F3's, not absent()'s

    def test_a_ta_row_plans_on_the_truth_without_the_absent_slots(self):
        r = X._body(("plan", "c", "TA/X100h", 1), {"sha256": "abc"}, source="fake")
        self.assertEqual(self.reads, [])
        self.assertEqual(self.tables, [("c", "NL")])
        (meta, qtab, planner, drop, truth, seed), = self.plans
        self.assertEqual((meta, planner, drop, truth, seed), ("meta", "X100h", [7, 8, 9], None, 1))
        self.assertEqual((r["lookups"], r["agree_pairs"], r["agree_bad"], r["truth_reads"]), ({"truth": 4}, 11, 0, {}))
        self.assertEqual(r["work"], {"plan": 1})                     # not the table's or absent()'s

    def test_f_and_p_get_the_u1_truth_and_their_reads_are_kept(self):
        for planner in ("X100hf", "X100hfp"):
            self.plans.clear()
            r = X._body(("plan", "c", f"TA/{planner}", 2), {"sha256": "abc"}, source="fake")
            (_m, _q, got, drop, truth, seed), = self.plans
            self.assertEqual((got, drop, seed), (planner, [7, 8, 9], 2))
            self.assertIs(truth.env, self.envs[-1])
            self.assertEqual(r["truth_reads"], {"data": 3, "fails": 2})
        r = X._body(("plan", "c", "TA/X100", 2), {"sha256": "abc"}, source="fake")
        self.assertIsNone(self.plans[-1][4])

    def test_an_unknown_table_or_finish_stops(self):
        with self.assertRaisesRegex(RuntimeError, "no table"):
            X._body(("plan", "c", "Q/X100", 1), {"sha256": "abc"}, source="fake")
        X.ENVS["fake"] = lambda cell: FakeEnv(cell, start_det=10.)
        with self.assertRaisesRegex(RuntimeError, "not det 3"):
            X._body(("plan", "c", "L/X100h", 1), {"sha256": "abc"}, source="fake")

    def test_plan_s_is_the_plans_seconds(self):
        fast = X.W.plan_run

        def slow(*a, **kw):
            time.sleep(.05)
            return fast(*a, **kw)
        X.W.plan_run = slow
        r = X._body(("plan", "c", "L/X100h", 1), {"sha256": "abc"}, source="fake")
        self.assertGreaterEqual(r["plan_s"], .05)
        self.assertLessEqual(r["plan_s"], r["task_s"])

    def test_the_final_det_is_the_tasks(self):
        r = X._body(("plan", "c", "L/X100h", 1), {"sha256": "abc"}, source="fake", final=100)
        self.assertEqual(self.envs[0].seen, [("env", 3.), ("z", 100., 1)])
        self.assertEqual(r["f300"]["1"]["det"], 100)

    def test_the_wrapper_turns_a_worker_exit_into_an_error(self):
        def leave(*a):
            raise SystemExit(3)
        with mock.patch.object(X, "_body", leave):
            with self.assertRaisesRegex(RuntimeError, "worker exit"):
                X._task(("plan", "c", "L/X100h", 1), {"sha256": "abc"}, "fake")


# ---------------------------------------------------------------- guards
class Guards(unittest.TestCase):
    def setUp(self):
        self.ref = ref_of()

    def check(self, r, **kw):
        kw.setdefault("proto", {})
        kw.setdefault("proto_first", {})
        return X.check_plan(r, self.ref, **kw)

    def bad(self, r, pattern, **kw):
        with self.assertRaisesRegex(RuntimeError, pattern):
            self.check(r, **kw)

    def test_a_good_row_passes_and_counts(self):
        n = self.check(prow(F1, "TA/X100hfp", 2))
        self.assertEqual((n["mechanical"], n["start"], n["capped_plans"], n["second_stage"], n["finishes"]),
                         (1, 1, 3, 2, 2))
        self.assertEqual((n["h_hints"], n["truth_reads"], n["ta"], n["truth_pairs"]), (3, 1, 1, 7))
        n = self.check(prow(F1, "L/X100h", 1))
        self.assertEqual((n["h_hints"], n["truth_reads"], n["ta"]), (3, 0, 0))
        n = self.check(prow(F1, "TA/X100", 2))
        self.assertEqual((n["h_hints"], n["ta"]), (0, 1))

    def test_a_row_of_no_task_stops(self):
        self.bad(prow(F1, "TA/X100", 1), "no task")                     # RX's row, off the guard cell
        self.bad(prow(F1, "TA/X100h", 3), "no task")
        r = prow(F1, "TA/X100h", 1)
        r["planner"] = "X100hf"
        self.bad(r, "no task")
        r = prow(F1, "TA/X100h", 1)
        r["type"] = "finish"
        self.bad(r, "no task")

    def test_an_illegal_or_over_budget_row_stops(self):
        for hurt in (lambda r: r.update(valid=False), lambda r: r["final_read"].update(legalized=1),
                     lambda r: r.update(attempts=list(range(10, 16))), lambda r: r.update(attempts=[10, 10, 11, 12])):
            r = prow(F1, "TA/X100h", 2)
            hurt(r)
            self.bad(r, "illegal or over-budget")

    def test_another_start_or_refusal_stops(self):
        r = prow(F1, "TA/X100h", 2)
        r["start_ids"] = [0, 2]
        self.bad(r, "start")
        r = prow(F1, "L/X100h", 2)
        r["refusal_hist"] = {X.FOUND: 0, "OTHER": 1}
        self.bad(r, "refusal")

    def test_a_capped_plan_over_the_budget_left_or_a_second_stage_below_its_first_stops(self):
        r = prow(F1, "TA/X100hf", 2)
        r["path"][1]["used"] = 4
        self.bad(r, "budget left")
        r = prow(F1, "TA/X100hf", 2)
        r["path"][0]["runs1"] = r["path"][0]["master"] + 1
        self.bad(r, "second stage")
        r = prow(F1, "TA/X100hf", 2)
        r["path"][0].update(status2=None, used2=None, runs1=r["path"][0]["master"] + 1)
        r["cost"] = W.cost(r["path"])
        self.check(r)                                                    # no second stage: nothing to compare
        r = prow(F1, "TA/X100hf", 2)
        r["path"][1]["used"] = r["path"][1]["left"]                      # the whole budget left: RV's f1 L/X100
        self.check(r)

    def test_a_cost_that_is_not_the_calls_stops(self):
        r = prow(F1, "TA/X100hf", 2)
        r["cost"] += 30.
        self.bad(r, "cost")

    def test_a_missing_illegal_or_low_finish_or_another_own_finish_stops(self):
        for hurt, pattern in ((lambda r: r["f3"].update(sol=r["sol"][:-1]), "own finish"),
                              (lambda r: r["f3"].update(routed=r["routed"] + 1), "own finish"),
                              (lambda r: r["f300"].update({"2": r["f300"]["1"]}), "finish seed"),
                              (lambda r: r["f300"].update({"2": r["f300"].pop("1")}), "finish seed"),
                              (lambda r: r["f300"]["1"].update(legalized=1), "illegal F300"),
                              (lambda r: r["f3"].update(status="MODEL_INVALID"), "illegal F3"),
                              (lambda r: r.update(state_runs=r["f300"]["1"]["routed"] + 1), "fewer runs")):
            r = prow(F3, "TA/X100hfp", 2)
            hurt(r)
            self.bad(r, pattern)

    def test_an_h_rows_hints_are_the_start_and_each_plans_solution(self):
        for a in ("L/X100h", "TA/X100h", "TA/X100hf", "TA/X100hfp"):
            r = prow(F5, a, 2)
            r["path"][1]["hint_n"] = r["path"][0]["master"]                # gen_om_x's hint: the plan's candidates
            self.bad(r, "hint")
            r = prow(F5, a, 2)
            r["path"][0]["hint_n"] += 1
            self.bad(r, "hint")
            r = prow(F5, a, 2)
            del r["path"][2]["hint_n"]
            self.bad(r, "hint")

    def test_the_truths_reads_are_the_planners(self):
        for a, reads in (("TA/X100hf", {"data": 5, "fails": 1}), ("TA/X100hf", {}), ("TA/X100hfp", {"data": 5}),
                         ("TA/X100hfp", {"fails": 3}), ("TA/X100h", {"data": 1}), ("TA/X100", {"fails": 1}),
                         ("L/X100h", {"data": 1}), ("TA/X100hfp", {"data": 5, "fails": 3, "other": 1}),
                         ("TA/X100hf", {"data": 0})):
            r = prow(F1, a, 2)
            r["truth_reads"] = reads
            self.bad(r, "truth's reads")

    def test_a_ta_row_tries_no_absent_slot_and_agrees_with_the_truth(self):
        for hurt, pattern in ((lambda r: r.update(absent_tried=1), "no u1 candidate"),
                              (lambda r: r.update(refused=[3]), "no u1 candidate"),
                              (lambda r: r.update(agree_bad=1), "disagrees"),
                              (lambda r: r.update(agree_pairs=0), "disagrees"),
                              (lambda r: r["lookups"].update(truth=0), "disagrees"),
                              (lambda r: r["lookups"].update(learned=2), "disagrees")):
            r = prow(F5, "TA/X100hf", 1)
            hurt(r)
            self.bad(r, pattern)

    def test_an_l_row_reads_no_truth(self):
        r = prow(F5, "L/X100h", 1)
        r["lookups"] = {"truth": 1}
        self.bad(r, "L row")
        r = prow(F5, "L/X100h", 1)
        r["truth_reads"] = {"data": 0}                                  # a truth handed to an L row and not read
        self.bad(r, "L row")

    def test_the_guard_rows_must_be_their_rounds_rows(self):
        for g in X.GUARDS:
            self.check(guard_row(self.ref, *g[1:]))
        for g in X.GUARDS:
            for hurt, pattern in ((lambda r: r.update(attempts=r["attempts"][::-1]), "round's row"),
                                  (lambda r: r.update(sol=r["sol"][:-1], routed=r["routed"] - 1,
                                                      state_runs=r["state_runs"] - 1,
                                                      f3=dict(r["f3"], sol=r["sol"][:-1], routed=r["routed"] - 1)),
                                   "round's row"),
                                  (lambda r: r.update(routed=r["routed"] - 1, state_runs=r["state_runs"] - 1,
                                                      f3=dict(r["f3"], routed=r["routed"] - 1)), "round's row"),
                                  (lambda r: r["path"][1].update(master=r["path"][1]["master"] + 1), "plans"),
                                  (lambda r: r["path"].pop(), "plans"),
                                  (lambda r: r["f300"]["1"].update(routed=r["f300"]["1"]["routed"] + 1), "F300"),
                                  (lambda r: r["f300"]["1"].update(sol=r["f300"]["1"]["sol"][::-1]), "F300")):
                r = guard_row(self.ref, *g[1:])
                hurt(r)
                if r["path"] and len(r["path"]) < 3:
                    r["cost"] = W.cost(r["path"])
                self.bad(r, pattern)
        r = guard_row(self.ref, *X.GUARDS[0][1:])
        r["path"][0]["master_s"] = 999.                                  # the seconds are not the plan
        self.check(r)

    def test_the_earlier_rows_are_rvs_and_rws_rzs_and_rxs(self):
        x, f3, f300 = X.old_row(self.ref, F1, "L/X100", 1)
        self.assertIs(x, self.ref["rv"][(F1, "L/X100")])
        z = self.ref["rw"][(F1, "L/X100")]["rungs"]
        self.assertEqual((f3, f300), (z["3"], z["300"]))
        self.assertEqual((f3["det"], f300["det"]), (3, 300))
        x, f3, f300 = X.old_row(self.ref, F5, "L/X100", 2)
        self.assertIs(x, self.ref["rz"][(F5, "L/X100", 2)])
        self.assertEqual((f3, f300), (x["f3"], x["f300"]["1"]))
        x, f3, f300 = X.old_row(self.ref, F3, "TA/X100", 1)
        self.assertIs(x, self.ref["rx"][(F3, "TA/X100")])
        self.assertEqual((f3, f300), (x["rungs"]["3"], x["rungs"]["300"]))
        for c, a, s in ((F1, "L/X100", 3), (F1, "TA/X100", 2), (F1, "TA/X100h", 1), (F1, "L/X30E", 1)):
            self.assertIsNone(X.old_row(self.ref, c, a, s))

    def test_a_guard_with_no_earlier_row_stops(self):
        r = guard_row(self.ref, F1, "L/X100", 1)
        del self.ref["rv"][(F1, "L/X100")]
        self.bad(r, "no earlier row")

    def test_the_prototypes_finish_and_first_master_must_be_reproduced(self):
        k = ("plan", F3, "TA/X100hfp", 1)
        r = prow(F3, "TA/X100hfp", 1)
        n = self.check(r, proto={k: (69, X.digest(range(69)))}, proto_first={k: (69, 2)})
        self.assertEqual((n["prototype"], n["prototype_first"]), (1, 1))
        self.bad(r, "prototype's F300", proto={k: (70, X.digest(range(69)))})
        self.bad(r, "prototype's F300", proto={k: (69, X.digest(range(68)))})
        self.bad(r, "prototype's first master", proto_first={k: (69, 3)})
        self.bad(r, "prototype's first master", proto_first={k: (70, 2)})

    def test_the_module_prototype_is_the_default(self):
        k = ("plan", F1, "L/X100h", 1)
        self.assertIn(k, X.PROTO)
        with self.assertRaisesRegex(RuntimeError, "prototype"):
            X.check_plan(prow(F1, "L/X100h", 1), self.ref)


class Across(unittest.TestCase):
    def setUp(self):
        self.ref = ref_of()
        self.rows = rows_of(ref=self.ref)

    def test_good_rows_pass_and_count(self):
        n = X.check_across(self.rows, self.ref)
        self.assertEqual((n["same_first"], n["clauses"]), (12, 12))
        n = X.check_rows(self.rows, self.ref, proto={}, proto_first={})
        self.assertEqual((n["rows"], n["guards"], n["L_rows"], n["TA_rows"]), (30, 3, 8, 22))
        self.assertEqual((n["same_first"], n["clauses"], n["finishes"]), (12, 12, 60))

    def test_an_h_arms_first_plan_must_be_its_untightened_arms(self):
        for c, a, s in ((F1, "L/X100h", 1), (F3, "L/X100h", 2), (F5, "TA/X100h", 1), (F1, "TA/X100h", 2)):
            rows = copy.deepcopy(self.rows)
            r = next(r for r in rows if X.key(r) == ("plan", c, a, s))
            r["path"][0]["routed"] += 1
            with self.assertRaisesRegex(RuntimeError, "first plan"):
                X.check_across(rows, self.ref)
        rows = copy.deepcopy(self.rows)
        r = next(r for r in rows if X.key(r) == ("plan", F5, "TA/X100", 2))  # the untightened side moves
        r["path"][0]["used"] += 1
        with self.assertRaisesRegex(RuntimeError, "first plan"):
            X.check_across(rows, self.ref)

    def test_hfs_and_hfps_first_clauses_are_ta_x100s_and_pq(self):
        for c, a, s, d in ((F1, "TA/X100hf", 1, 1), (F5, "TA/X100hf", 2, -1), (F3, "TA/X100hfp", 1, -X.PQ[F3]),
                           (F5, "TA/X100hfp", 2, 1)):
            rows = copy.deepcopy(self.rows)
            r = next(r for r in rows if X.key(r) == ("plan", c, a, s))
            r["path"][0]["clauses"] += d
            with self.assertRaisesRegex(RuntimeError, "clauses"):
                X.check_across(rows, self.ref)
        with self.assertRaisesRegex(RuntimeError, "clauses"):
            X.check_across(self.rows, self.ref, pq={F1: 0, F3: 226, F5: -2})
        rx = rx_rows()
        rx[2]["path"][0]["clauses"] += 1                                  # f5's TA/X100 seed 1 is RX's row: read
        ref = ref_of(rx)
        with self.assertRaisesRegex(RuntimeError, "at seed 1 on f5-n500-s9"):
            X.check_across(rows_of(ref=ref), ref)

    def test_a_first_plan_that_made_nothing_stops(self):
        rows = copy.deepcopy(self.rows)
        r = next(r for r in rows if X.key(r) == ("plan", F3, "TA/X100", 1))
        del r["path"][0]["clauses"]
        with self.assertRaisesRegex(RuntimeError, "made nothing"):
            X.check_across(rows, self.ref)

    def test_a_missing_or_repeated_row_stops(self):
        with self.assertRaisesRegex(RuntimeError, "missing or repeated"):
            X.check_rows(self.rows[:-1], self.ref, proto={}, proto_first={})
        with self.assertRaisesRegex(RuntimeError, "missing or repeated"):
            X.check_rows(self.rows + self.rows[-1:], self.ref, proto={}, proto_first={})

    def test_rows_check_each_rows_guards(self):
        rows = copy.deepcopy(self.rows)
        rows[-1]["valid"] = False
        with self.assertRaisesRegex(RuntimeError, "illegal"):
            X.check_rows(rows, self.ref, proto={}, proto_first={})
        with self.assertRaisesRegex(RuntimeError, "first master"):
            X.check_rows(self.rows, self.ref, proto={}, proto_first={("plan", F3, "TA/X100hfp", 1): (0, 0)})

    def test_rows_check_the_guards_across_rows(self):
        rows = copy.deepcopy(self.rows)
        r = next(r for r in rows if X.key(r) == ("plan", F5, "TA/X100hf", 2))
        r["path"][0]["clauses"] += 1
        with self.assertRaisesRegex(RuntimeError, "clauses"):
            X.check_rows(rows, self.ref, proto={}, proto_first={})


# ---------------------------------------------------------------- draws and gate
class Draws(unittest.TestCase):
    def test_draws_take_l_x100_from_rz_ta_x100_seed_1_from_rx_and_the_arms_from_the_rows(self):
        rx = rx_rows(lambda c: 50)
        rows = rows_of(lambda c, a, s: 60 + s + X.ARMS.index(a))
        plan, fin = X.draws(rows, rx, rz_rows(), rw_frows())
        for c in CELLS:
            self.assertEqual(plan[(c, "L/X100")], {s: 63 for s in range(1, 10)})
            self.assertEqual(plan[(c, "TA/X100")], {1: 50, 2: 63})
            self.assertEqual(plan[(c, "TA/X100hfp")], {1: 65, 2: 66})
            self.assertEqual(plan[(c, "L/X100h")], {1: 61, 2: 62})
            self.assertEqual(fin[(c, "OC")], {1: 70, 2: 70, 3: 70})

    def test_the_guard_rows_values_are_their_rounds(self):
        rows = rows_of()
        g = next(r for r in rows if X.key(r) == X.GUARDS[1])
        g["f300"]["1"]["routed"] = 1
        plan, _ = X.draws(rows, rx_rows(), rz_rows(), rw_frows())
        self.assertEqual(plan[(F1, "L/X100")][1], 63)

    def test_means_add_the_arms_best7_ta4_and_all_star(self):
        rows = rows_of(only("L/X100h", lambda c, s: 66 + s if c == F1 else 60))
        by = X.means(*X.draws(rows, rx_rows(), rz_rows(), rw_frows()), ceils())
        self.assertEqual((by[(F1, "L/X100h")], by[(F1, "Best6")], by[(F1, "Best7")]), (67.5, 65., 67.5))
        self.assertEqual((by[(F3, "L/X100h")], by[(F3, "Best7")]), (60., 65.))
        self.assertEqual((by[(F3, "TA/X100")], by[(F3, "TA4")], by[(F3, "ALL*")], by[(F3, "OC")]), (66., 69., 80, 70.))
        rows = rows_of(only("TA/X100hf", lambda c, s: 75 if c == F3 else 60))
        by = X.means(*X.draws(rows, rx_rows(), rz_rows(), rw_frows()), ceils())
        self.assertEqual((by[(F3, "TA4")], by[(F3, "TA/X100hfp")], by[(F1, "TA4")]), (75., 69., 69.))


class Gate(unittest.TestCase):
    def test_flat_rows_are_no_lift_room_holds_and_beyond_at_one_percent(self):
        g = gate_of()
        self.assertEqual(g["decision"], {"i": "no-lift", "room": "room-holds", "struct": "beyond"})
        d = g["diffs"]
        self.assertEqual((d["Dh"]["sum"], d["Rr7"]["sum"], d["S0"]["sum"], d["St"]["sum"]), (0., 15., 12., 3.))
        self.assertEqual(d["St"]["rel"], .01)
        self.assertEqual((g["theta"], g["seeds"]), (3., [1, 2]))
        self.assertEqual(g["sums"]["TA/X100hfp"], 207.)

    def test_a_tightened_planner_within_theta_is_relaxation(self):
        g = gate_of(only("TA/X100hfp", lambda c, s: 68 + s))
        self.assertEqual(g["decision"]["struct"], "relaxation")
        self.assertEqual(g["diffs"]["St"]["sum"], 1.5)
        g = gate_of(only("TA/X100hfp", lambda c, s: 75))             # above OC
        self.assertEqual(g["decision"]["struct"], "relaxation")

    def test_no_structure_needs_one_percent_and_a_positive_lower_bound(self):
        g = gate_of(only("TA/X100", lambda c, s: 70), rx=rx_rows(lambda c: 69))
        self.assertEqual(g["diffs"]["S0"]["sum"], 1.5)
        self.assertEqual(g["decision"]["struct"], "no-structure")
        g = gate_of(only("TA/X100", lambda c, s: 58 if c == F1 else 71), rx=rx_rows(lambda c: 58 if c == F1 else 71))
        self.assertEqual(g["diffs"]["S0"]["sum"], 10.)
        self.assertLessEqual(g["diffs"]["S0"]["lower"], 0)
        self.assertEqual(g["decision"]["struct"], "no-structure")
        g = gate_of(lambda c, a, s: 75 if a == "TA/X100hfp" else 70 if a == "TA/X100" else VAL[a],
                    rx=rx_rows(lambda c: 70))
        self.assertEqual(g["decision"]["struct"], "no-structure")    # closes, but nothing was open

    def test_lifts_needs_one_percent_and_a_positive_lower_bound(self):
        g = gate_of(only("L/X100h", lambda c, s: 67))
        self.assertEqual(g["decision"]["i"], "lifts")
        self.assertEqual((g["diffs"]["Dh"]["sum"], g["diffs"]["Rr7"]["sum"]), (12., 9.))
        self.assertEqual(g["decision"]["room"], "room-holds")
        g = gate_of(only("L/X100h", lambda c, s: 75 if c == F1 else 60))
        self.assertEqual(g["diffs"]["Dh"]["sum"], 6.)
        self.assertEqual(g["decision"]["i"], "no-lift")
        g = gate_of(only("L/X100h", lambda c, s: 63 + (s == 1)))
        self.assertEqual(g["diffs"]["Dh"]["sum"], 1.5)
        self.assertGreater(g["diffs"]["Dh"]["lower"], 0)
        self.assertEqual(g["decision"]["i"], "no-lift")              # every cell up, but 0.5 %

    def test_room_is_read_above_best7(self):
        g = gate_of(only("L/X100h", lambda c, s: 69))
        self.assertEqual((g["diffs"]["Rr7"]["sum"], g["decision"]["room"]), (3., "room-holds"))
        g = gate_of(only("L/X100h", lambda c, s: 68 + s))
        self.assertEqual((g["diffs"]["Rr7"]["sum"], g["decision"]["room"]), (1.5, "room-thin"))
        g = gate_of(only("L/X100h", lambda c, s: 75 if c == F1 else 50))
        self.assertEqual(g["diffs"]["Rr7"]["sum"], 5.)
        self.assertEqual(g["decision"]["room"], "room-thin")         # 1.67 %, but f1's -5 drags the lower bound
        self.assertEqual(g["readings"]["diffs"]["Rr"]["sum"], 15.)

    def test_the_means_must_give_rzs(self):
        gz = rz_gate()
        gz["cells"][F5]["OC"] = 71
        with self.assertRaisesRegex(RuntimeError, "RZ's"):
            gate_of(gate=gz)
        gz = rz_gate()
        gz["cells"][F1]["Best6"] = 64
        with self.assertRaisesRegex(RuntimeError, "RZ's"):
            gate_of(gate=gz)

    def test_the_gate_writes_as_json(self):
        g = gate_of()
        self.assertEqual(json.loads(json.dumps(g))["decision"], g["decision"])
        self.assertEqual(set(g["cells"][F1]), set(X.COLS))
        self.assertEqual(g["draws"][F1]["TA/X100"], {1: 66, 2: 66})
        self.assertEqual(g["draws"][F3]["L/X100"], {s: 63 for s in range(1, 10)})
        self.assertEqual(set(g["draws"][F5]), set(X.ARMS) | {"L/X100"})


class Readings(unittest.TestCase):
    def test_each_plans_masters(self):
        r = gate_of()["readings"]
        ms = r["masters"]
        self.assertEqual(len(ms), 27 + 3 + 3 + 3 * 8)                # new rows, RX's TA/X100, RV's and RZ's X100
        m = ms[f"{F1} TA/X100h 1"]
        self.assertEqual((m["calls"], m["first"], m["first_used"], m["all_star"], m["first_above_all"]),
                         (3, 71, 3, ALL, False))
        self.assertEqual((m["later_below"], m["later_same"], m["later_above"]), (0, 1, 1))
        self.assertEqual((m["stopped_left"], m["attempts"], m["budget"], m["f300"], m["cost"]), (True, 4, 5, 67, 360.))
        self.assertEqual(ms[f"{F5} TA/X100 1"]["f300"], 66)          # RX's
        self.assertEqual(ms[f"{F3} L/X100 1"]["f300"], 63)           # RW's
        self.assertEqual(ms[f"{F3} L/X100 7"]["calls"], 3)           # RZ's
        self.assertEqual(ms[f"{F1} TA/X100hfp 2"]["clauses"], BASE_CLAUSES[F1] + X.PQ[F1])

    def test_a_later_master_is_read_against_the_state_before_it(self):
        rows = rows_of()
        for r in rows:
            if (r["cell"], r["arm"], r["seed"]) == (F3, "TA/X100hf", 2):
                r["path"] = [rec(0, 5, 71, 3, 42), rec(3, 2, 42, 1, 45), rec(4, 1, 44, 0, 45)]
        g = X.gate(rows, rx_rows(), rz_rows(), rz_gate(), rw_frows(), ceils(), rv_rows())
        m = g["readings"]["masters"][f"{F3} TA/X100hf 2"]
        self.assertEqual((m["later_below"], m["later_same"], m["later_above"]), (1, 1, 0))   # 42 = 42; 44 < 45

    def test_a_masters_f300_seconds_and_ceiling_are_its_own(self):
        ms = gate_of(only("TA/X100h", lambda c, s: 60 + s))["readings"]["masters"]
        self.assertEqual((ms[f"{F1} TA/X100h 1"]["f300"], ms[f"{F1} TA/X100h 2"]["f300"]), (61, 62))
        self.assertEqual((ms[f"{F1} TA/X100h 1"]["build_s"], ms[f"{F1} TA/X100 2"]["build_s"]), (3., 0.))
        g = X.gate(rows_of(), rx_rows(), rz_rows(), rz_gate(), rw_frows(), {c: {"ALL": 69} for c in CELLS}, rv_rows())
        ms = g["readings"]["masters"]
        self.assertEqual((ms[f"{F1} TA/X100h 1"]["first_above_all"], ms[f"{F1} TA/X100hf 1"]["first_above_all"]),
                         (True, False))                                 # 71 above 69; 69 not above 69

    def test_the_masters_read_rvs_seed_1_and_rzs_seeds_2_to_9(self):
        rz = rz_rows() + [dict(zrow(F3, "L/X100", 1, 63), path=[rec(0, 5, 61, 0, 61)])]
        got = [(c, s, r) for c, a, s, r in X.calls_of(rows_of(), rx_rows(), rz, rv_rows(), CELLS) if a == "L/X100"]
        self.assertEqual(sorted((c, s) for c, s, _r in got), sorted((c, s) for c in CELLS for s in range(1, 10)))
        self.assertEqual([r for _c, s, r in got if s == 1], [x for x in rv_rows() if x["arm"] == "L/X100"])

    def test_the_shares_and_sums(self):
        r = gate_of()["readings"]
        d = r["diffs"]
        self.assertEqual((d["Dh_TA"]["sum"], d["Df"]["sum"], d["Dp"]["sum"], d["Dt"]["sum"]), (3., 3., 3., 9.))
        self.assertEqual((d["I0"]["sum"], d["Ih"]["sum"], d["S_best"]["sum"]), (9., 12., 3.))
        self.assertEqual(d["ALL*-TA/X100hfp"]["sum"], 33.)
        self.assertEqual(r["arms"]["TA/X100"]["draws"][F1], {1: 66, 2: 66})
        self.assertEqual(r["arms"]["L/X100"]["sum"], 189.)

    def test_the_made_sets_and_the_time(self):
        rows = rows_of()
        for r in rows:
            if r["arm"] == "TA/X100hf" and r["cell"] == F3 and r["seed"] == 2:
                r["attempts"] = [10, 11, 50]
        g = X.gate(rows, rx_rows(), rz_rows(), rz_gate(), rw_frows(), ceils(), rv_rows())
        made = g["readings"]["made"]
        self.assertEqual(made[f"{F3} TA/X100hf 2 vs TA/X100h"], {"n": 3, "with_": 2})
        self.assertEqual(made[f"{F1} TA/X100hfp 1 vs TA/X100h"], {"n": 3, "with_": 3})
        t = g["readings"]["time"]
        self.assertEqual((t["TA/X100hf"]["rows"], t["TA/X100hf"]["task_s"], t["TA/X100"]["rows"]), (6, 120., 4))
        self.assertEqual(t["L/X100"]["rows"], 2)
        self.assertEqual((t["TA/X100hf"]["f300_wall"], t["L/X100"]["f300_wall"]), (1800., 600.))
        self.assertEqual(t["TA/X100hfp"]["f300_status"], {"FEASIBLE": 6})


# ---------------------------------------------------------------- pool
class Done:
    """A task that ends at its lag + 1st ready()."""
    def __init__(self, fn, args, pool, lag=0):
        self.fn, self.args, self.pool, self.lag = fn, args, pool, lag

    def ready(self):
        self.lag -= 1
        return self.lag < 0

    def get(self):
        self.pool.flight.remove(self.args[0])
        return self.fn(*self.args)


class FakePool:
    """Heavy tasks end at their lag + 1st ready(), the rest at the first; most_heavy is the most heavy tasks in flight."""
    def __init__(self, lag=0):
        self.sent, self.flight, self.terminated, self.lag, self.most_heavy, self.most = [], [], False, lag, 0, 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def apply_async(self, fn, args):
        if len(self.sent) >= 60:                                # 30 at most; a runaway queue fails, not hangs
            raise RuntimeError("runaway queue")
        self.sent.append(args[0])
        self.flight.append(args[0])
        self.most_heavy = max(self.most_heavy, sum(X.heavy(t) for t in self.flight))
        self.most = max(self.most, len(self.flight))
        return Done(fn, args, self, self.lag if X.heavy(args[0]) else 0)

    def terminate(self):
        self.terminated = True


class Pool(unittest.TestCase):
    def run_pool(self, workers=5, limit_s=X.LIMIT_S, hurt=None, lag=0, max_heavy=X.MAX_HEAVY, source="rv",
                 proto=None):
        self.infos, sleeps = [], []
        self.ref = ref_of()

        def sleep(s):                                           # a queue that never empties fails, not hangs
            sleeps.append(s)
            if len(sleeps) > 5000:
                raise RuntimeError("runaway loop")

        def task(t, info, source):
            self.infos.append((t, info, source))
            _, c, a, s = t
            r = guard_row(self.ref, c, a, s) if t in X.GUARDS else prow(c, a, s)
            if hurt:
                hurt(r)
            return r
        proto = {k: (VAL[k[2]], X.digest(range(VAL[k[2]]))) for k in X.PROTO} if proto is None else proto
        self.pool = FakePool(lag)
        self.out = Path(tempfile.mkdtemp())
        q = {c: {"sha256": c} for c in CELLS}
        with mock.patch("builtins.print"), mock.patch.object(X.time, "sleep", sleep):
            return X.run_tasks(self.out, q, self.ref, workers=workers, limit_s=limit_s, source=source, task_fn=task,
                               pool=self.pool, poll=0., max_heavy=max_heavy, proto=proto, proto_first={})

    def test_the_pool_sends_the_queue_in_order_and_sorts_the_rows(self):
        rows = self.run_pool()
        self.assertEqual(self.pool.sent, X.tasks())
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])
        self.assertEqual(X.check_rows(rows, self.ref, proto={}, proto_first={})["rows"], 30)

    def test_a_task_gets_its_cells_q_and_the_source(self):
        self.run_pool()
        t, info, source = self.infos[0]
        self.assertEqual((t, info, source), (X.GUARDS[0], {"sha256": F3}, "rv"))
        self.run_pool(source="ru")
        self.assertEqual({x[2] for x in self.infos}, {"ru"})

    def test_no_more_than_two_heavy_tasks_are_in_flight(self):
        rows = self.run_pool(lag=10)
        self.assertEqual(self.pool.most_heavy, 2)
        self.assertEqual(sorted(self.pool.sent), sorted(X.tasks()))
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])
        self.run_pool(lag=10, max_heavy=4)
        self.assertGreater(self.pool.most_heavy, 2)
        self.run_pool(lag=10, max_heavy=1)
        self.assertEqual(self.pool.most_heavy, 1)
        with self.assertRaises(ValueError):
            self.run_pool(max_heavy=0)

    def test_no_more_than_the_workers_are_in_flight(self):
        for workers in (1, 3, 5):
            self.run_pool(lag=10, workers=workers)
            self.assertEqual(self.pool.most, workers)

    def test_one_worker_keeps_the_same_rows(self):
        self.assertEqual(self.run_pool(workers=1), self.run_pool())

    def test_a_bad_row_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if X.key(r) == ("plan", F1, "TA/X100hf", 2):
                r["valid"] = False
        with self.assertRaises(RuntimeError):
            self.run_pool(hurt=hurt, workers=1)
        self.assertTrue(self.pool.terminated)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(X.key(part[-1]), ("plan", F1, "TA/X100hf", 2))

    def test_a_bad_guard_row_stops_first(self):
        def hurt(r):
            if X.key(r) == X.GUARDS[0]:
                r["attempts"] = r["attempts"][::-1]
        with self.assertRaisesRegex(RuntimeError, "round's row"):
            self.run_pool(hurt=hurt)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), 1)

    def test_a_prototype_that_is_not_reproduced_stops(self):
        proto = {k: (VAL[k[2]] + 1, X.digest(range(VAL[k[2]]))) for k in X.PROTO}
        with self.assertRaisesRegex(RuntimeError, "prototype"):
            self.run_pool(proto=proto, workers=1)

    def test_a_row_that_is_not_its_tasks_stops(self):
        def hurt(r):
            if X.key(r) == ("plan", F5, "TA/X100h", 2):
                r["seed"] = 1
        with self.assertRaisesRegex(RuntimeError, "not its task's"):
            self.run_pool(hurt=hurt)

    def test_a_worker_error_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if X.key(r) == ("plan", F3, "TA/X100hfp", 2):
                raise RuntimeError("worker")
        with self.assertRaisesRegex(RuntimeError, "worker"):
            self.run_pool(hurt=hurt, workers=1)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        ts = X.tasks()
        self.assertEqual(len(part), ts.index(("plan", F3, "TA/X100hfp", 2)))

    def test_s3_stops_past_the_limit(self):
        with self.assertRaisesRegex(RuntimeError, "S3"):
            self.run_pool(limit_s=-1.)
        self.assertTrue((self.out / "rows.partial.json").exists())


if __name__ == "__main__":
    unittest.main()
