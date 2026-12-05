"""SF: the driver of the non-learned planners under the line at 500 runs (scripts/rl_cheap500.py): its constants,
tasks, pins and preserve set, the heavy limit, the worker, the guards on a row (the line, the stop, the hints and the
reads, a stuck row, the guard and prefix rows) and across the rows, the earlier rounds' official runs, the draws and
means, the gate's row and its readings, and the pool. The planners under the line are rl/gen_pbudget.py's
(tests/test_gen_pbudget.py). The fixtures: RV's rows (L/base's paths: the line binds on f1 after two plans, not on f3,
where the attempts end the first plan midway, nor on f5, whose second plan uses no new candidate; L/X30 stuck; L/X100's
first clauses), RW's finishes (L/base 57/56/54, L/X30 45, L/X100 RZ's seed 1), RZ's L/X100 draws (63 at every seed
unless given) and L/X30E rows at seed 2 (X30's first plan, then one more), RZ's gate cells (OC 70, L/base 58, L/X30
45), SE's L/X100fe@4 66; a new row's F300 55 unless given; theta 3.
  python tests/test_rl_cheap500.py"""
from collections import Counter
import contextlib
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
import frozen
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import rl_cheap500 as X
import test_rl_tighten500 as TB

B, C, SC, SE = X.B, X.C, X.SC, X.SE
CELLS = X.RV500
F1, F3, F5 = CELLS
RUNS = {c: 100 for c in CELLS}                                  # theta = 3 runs
START, BUDGET = 40, 5
CL = {F1: 2000, F3: 3000, F5: 5000}                             # RV's L/X100's first master's clauses
ALL = 80
X100, OC, BASE, X30, FE4 = 63, 70, 58, 45, 66                   # RZ's L/X100 draws, OC, L/base; RW's L/X30; SE's
VAL = 55                                                        # a new row's F300
RV_BASE = {F1: [(43, 1, 41), (44, 1, 42), (44, 1, 42), (50, 4, None)],   # the line binds after two plans
           F3: [(47, 7, None)],                                 # the attempts end the first plan midway
           F5: [(44, 2, 42), (43, 0, 42)]}                      # the second plan uses no new candidate
RV_F3 = {F1: 44, F3: 46, F5: 43}                                # RV's L/base's F3
RW_BASE = {F1: 57, F3: 56, F5: 54}                              # RW's F300 of RV's L/base
STUCK = [(41, 0, START)]                                        # a first plan that uses no new candidate
PLANS = {"S30": RV_BASE[F1][:2], "X30": [(45, 2, 42)], "S70": [(46, 3, 43)], "C70": [(46, 3, 43)],
         "S70fe": [(47, 3, 44)], "C70fe": [(47, 3, 44)]}       # each stops at the line
MINE = ("det", "cost", "spent", "model_clauses")


# ---------------------------------------------------------------- rows
def path(cell, planner, plans, budget=BUDGET, start=START):
    """gen_pbudget.gen_om_b's records of planner's plans [(master, used, routed)] on the cell (routed None: the
    attempts ended the plan midway); the clauses the cell's, one more each later plan."""
    spec = B.ARMS[planner]
    out, made, spent, hint = [], 0, 0., start
    for i, (master, used, routed) in enumerate(plans):
        x = dict(made=made, left=budget - made, master=master, used=used, master_status="FEASIBLE", master_s=2.,
                 status1="FEASIBLE", runs1=master, used1=used, status2=None, used2=None)
        if spec["det2"] and used:
            x.update(status2="FEASIBLE", used2=used)
        if spec["f"]:
            x.update(hint_n=hint, build_s=1., fill_rows=4, fill_terms=9, loads=2, closed=0)
        cost = C.cost(spec["det"], spec["det2"], x)
        spent += cost
        x.update(det=spec["det"], cost=cost, spent=spent, model_clauses=CL[cell] + i)
        if routed is not None:
            x["routed"] = routed
            if used:
                x.update(status="RJ_COMMON_REPAIR", clauses=CL[cell] + i, legalized=0)
        out.append(x)
        made, hint = made + used, master
    return out


def stop_of(p, budget=BUDGET):
    if "routed" not in p[-1]:
        return "attempts"
    if p[-1]["used"] == 0:
        return "no-new"
    return "attempts" if sum(x["used"] for x in p) == budget else "line"


def row(cell, arm, seed, plans=None, f300=VAL, f3=None, state=None, budget=BUDGET):
    """A row as the worker writes it: its plans PLANS's unless given, its attempts the plans' new candidates (the
    budget when the attempts ended the last plan midway), its state the last routed runs, F3 one more."""
    planner = arm.split("/")[1]
    p = path(cell, planner, PLANS[planner] if plans is None else plans, budget)
    n = budget if "routed" not in p[-1] else sum(x["used"] for x in p)
    state = max([START] + [x["routed"] for x in p if "routed" in x]) if state is None else state
    f3 = state + 1 if f3 is None else f3
    attempts = list(range(10, 10 + n))
    return dict(type="plan", cell=cell, arm=arm, table="L", planner=planner, seed=seed, runs=RUNS[cell],
                budget=budget, start=START, start_ids=[0, 1], attempts=attempts, accepted=list(attempts), refused=[],
                refusal_hist={X.FOUND: 0}, before_final_read=f3, routed=f3, sol=list(range(f3)), valid=True,
                final_read=dict(status="UNKNOWN", legalized=0), kinds={"Z": n}, path=p, cost=B.cost(p),
                line=B.LINE, stop=stop_of(p, budget), plan_s=7., state_runs=state, visible_n=900,
                f3=TB.rung(X.BASE_DET, f3), f300={"1": TB.rung(X.PRIMARY, f300)}, absent=4, absent_tried=0,
                est_reads={"est": 6} if B.ARMS[planner]["f"] else {}, task_s=20., peak_mb=100)


def stuck_row(cell, arm, seed):
    """A row whose first plan used no new candidate: the start, its finishes RV's and RW's L/X30's."""
    return row(cell, arm, seed, STUCK, f300=X30, f3=START)


def guard_row(t):
    _, c, a, s = t
    if X.GUARDS[t] == "L/X30":
        return stuck_row(c, a, s)
    return row(c, a, s, RV_BASE[c], f300=RW_BASE[c], f3=RV_F3[c])


def rows_of(v=None, stuck=()):
    """Every task's row: a guard row RV's, a stuck task's (cell, arm, seed) stuck_row's, a new row's F300
    v(cell, arm, seed) (VAL unless given)."""
    out = []
    for t in X.tasks():
        _, c, a, s = t
        out.append(guard_row(t) if t in X.GUARDS else stuck_row(c, a, s) if (c, a, s) in stuck
                   else row(c, a, s, f300=VAL if v is None else v(c, a, s)))
    return out


def rv_row(cell, arm, planner, plans, f3):
    r = row(cell, "L/" + planner, 1, plans, f3=f3)
    return dict(type="planner", cell=cell, arm=arm, table="L", planner=planner, start=START, start_ids=[0, 1],
                attempts=r["attempts"], sol=r["sol"], routed=f3, before_final_read=f3,
                final_read=dict(status="UNKNOWN", legalized=0), budget=BUDGET, runs=RUNS[cell], cost=r["cost"],
                path=[{k: v for k, v in x.items() if k not in MINE} for x in r["path"]], task_s=30., peak_mb=200)


def rv_rows():
    """RV's rows: L/base (RV_BASE), L/X30 (stuck) and L/X100 (only its first clauses are read)."""
    out = []
    for c in CELLS:
        out += [rv_row(c, "L/base", "S30", RV_BASE[c], RV_F3[c]), rv_row(c, "L/X30", "X30", STUCK, START),
                rv_row(c, "L/X100", "X30", [(50, 3, 45), (51, 2, 46)], 47)]
    return out


def x100_of(x100):
    return x100 or (lambda c, s: X100)


def rw_frows(x100=None):
    v = x100_of(x100)
    return [dict(cell=c, arm=a, runs=RUNS[c], rungs={"3": TB.rung(3, f3), "300": TB.rung(300, f300)})
            for c in CELLS for a, f3, f300 in (("L/base", RV_F3[c], RW_BASE[c]), ("L/X30", START, X30),
                                               ("L/X100", 47, v(c, 1)))]


def rz_x30e(cell, plans=None, f300=99):
    """RZ's L/X30E row at seed 2: X30's plans (PLANS's unless given), then one more plan unless the first made the
    budget; its records carry gen_omcost's retry."""
    r = row(cell, "L/X30", 2, plans, f300=f300)
    p = [dict(x, retry=None) for x in r["path"]]
    if r["stop"] != "attempts":
        p.append(dict(p[-1], made=p[-1]["made"] + p[-1]["used"], retry="E", det=100.))
    return dict(r, arm="L/X30E", planner="X30E", path=p)


def rz_rows(x100=None, one=(F1,)):
    """RZ's L/X100 rows at seeds 2-9 (and seed 1, RW's, on the cells in one), L/X30E's at seed 2 and a finish row
    (not read)."""
    v = x100_of(x100)
    out = [dict(type="plan", cell=c, arm="L/X100", seed=s, f300={"1": TB.rung(300, v(c, s))})
           for c in CELLS for s in X.X100_SEEDS if s > 1 or c in one]
    out += [rz_x30e(c) for c in CELLS]
    out += [dict(type="finish", cell=c, arm="L/X100", seeds=[2, 3], f300={"2": TB.rung(300, 99)}) for c in CELLS]
    return out


def rz_gate(x100=None):
    v = x100_of(x100)
    return {"theta": 3.0, "cells": {c: {"L/X100": sum(v(c, s) for s in X.X100_SEEDS) / 9, "OC": OC, "L/base": BASE,
                                        "L/X30": X30, "L/X30E": 61} for c in CELLS}}


def se_gate():
    return {"cells": {c: {"L/X100fe@4": FE4, "OC": OC} for c in CELLS}}


def ceils():
    return {c: {"ALL": ALL} for c in CELLS}


def ref_of(rv=None, rz=None):
    return X.refs(rv or rv_rows(), rw_frows(), rz or rz_rows())


def gate_of(v=None, rows=None, x100=None, rzg=None, rz=None, rw=None):
    return X.gate(rows or rows_of(v), rw or rw_frows(x100), rz or rz_rows(x100), rzg or rz_gate(x100), se_gate(),
                  ceils())


def find(rows, c, a, s):
    return next(r for r in rows if X.key(r) == ("plan", c, a, s))


# ---------------------------------------------------------------- driver
class Driver(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(X.PLANNERS, ("S30", "X30", "S70", "C70", "S70fe", "C70fe"))
        self.assertEqual(X.ARMS, ("L/S30", "L/X30", "L/S70", "L/C70", "L/S70fe", "L/C70fe"))
        self.assertEqual(X.ORDER, ("L/C70fe", "L/S70fe", "L/C70", "L/S70", "L/S30", "L/X30"))
        self.assertEqual(sorted(X.ORDER), sorted(X.ARMS))
        self.assertEqual(X.SEEDS, (1, 2))
        self.assertEqual(X.GUARDS, {("plan", F5, "L/S30", 1): "L/base", ("plan", F5, "L/X30", 1): "L/X30",
                                    ("plan", F3, "L/S30", 1): "L/base", ("plan", F3, "L/X30", 1): "L/X30",
                                    ("plan", F1, "L/X30", 1): "L/X30"})
        self.assertEqual(X.PREFIX, {("plan", F1, "L/S30", 1): ("L/base", 2)})
        self.assertEqual(X.RZ_GUARDS, {("plan", F1, "L/X30", 2): "L/X30E", ("plan", F3, "L/X30", 2): "L/X30E",
                                       ("plan", F5, "L/X30", 2): "L/X30E"})
        self.assertEqual((X.STUCK_REF, X.REF_CLAUSES), ("L/X30", "L/X100"))
        self.assertEqual((X.HEAVY_CELL, X.MAX_HEAVY), ("f5-n500-s9", 2))
        self.assertEqual((X.WORKERS, X.LIMIT_S), (4, 10 * 3600))
        self.assertEqual((X.FINISH_SEED, X.BASE_DET, X.PRIMARY, X.TH), (1, 3, 300, 0.01))
        self.assertEqual((X.RV500, X.CELLS), (SC.RV500, SC.CELLS))
        self.assertEqual(X.CELLS, ("f1-n500-s9", "f5-n500-s9", "f3-n500-s9"))
        self.assertEqual(X.X100_SEEDS, tuple(range(1, 10)))
        self.assertEqual(X.REF, "X100")
        self.assertEqual(X.COLS, X.ARMS + ("Best", "X100", "X100@12", "OC", "X100fe@4", "RV:L/base", "RV:L/X30"))
        self.assertEqual(X.DIFFS, {"G": ("X100", "Best")})
        self.assertEqual(X.READ_DIFFS, {
            "G_OC": ("OC", "Best"), "G_12": ("X100@12", "Best"), "G_fe": ("X100fe@4", "Best"),
            "Best-RV:L/base": ("Best", "RV:L/base"), "Best-RV:L/X30": ("Best", "RV:L/X30"),
            "G_S30": ("X100", "L/S30"), "G_X30": ("X100", "L/X30"), "G_S70": ("X100", "L/S70"),
            "G_C70": ("X100", "L/C70"), "G_S70fe": ("X100", "L/S70fe"), "G_C70fe": ("X100", "L/C70fe")})
        self.assertEqual((X.SE_HEAD, X.SE_OUT, X.SE_FILES),
                         ("d1cb09d", ROOT / "build/se-fe500", ("rows.json", "gate.json", "run.json", "inputs.json")))
        self.assertEqual(X.HEADS, {ROOT / "build/rv-scale500": "884fb41", ROOT / "build/rw-finish500": "4268b8b",
                                   ROOT / "build/rz-noise500": "d52b0e1", ROOT / "build/sc-fill500": "d70ec86",
                                   ROOT / "build/se-fe500": "d1cb09d"})
        self.assertEqual((X.RV_OUT, X.RW_OUT, X.RZ_OUT, X.SC_OUT), (SC.RV_OUT, SC.RW_OUT, SC.RZ_OUT, SE.SC_OUT))

    def test_the_guards_are_rvs_rows_the_line_does_not_bind(self):
        for (_p, c, a, s), old in X.GUARDS.items():
            spec = B.ARMS[a.split("/")[1]]
            self.assertEqual(s, 1)
            self.assertEqual(spec, dict(B.P.PLANNERS["base"], f=False) if old == "L/base" else
                             dict({k: C.ARMS["X30"][k] for k in ("det", "cap", "det2")}, f=False))

    def test_tasks_put_the_guards_then_the_heavy_cell(self):
        t = X.tasks()
        self.assertEqual(len(t), 36)
        self.assertEqual(len(set(t)), 36)
        self.assertEqual(set(t), {("plan", c, a, s) for c in CELLS for a in X.ARMS for s in X.SEEDS})
        self.assertEqual(t[:9], [("plan", F5, "L/S30", 1), ("plan", F5, "L/X30", 1), ("plan", F5, "L/X30", 2),
                                 ("plan", F3, "L/S30", 1), ("plan", F3, "L/X30", 1), ("plan", F1, "L/X30", 1),
                                 ("plan", F1, "L/S30", 1), ("plan", F1, "L/X30", 2), ("plan", F3, "L/X30", 2)])
        self.assertEqual(t[9:18], [("plan", F5, a, s) for a in X.ORDER for s in X.SEEDS
                                   if a != "L/X30" and (s == 2 or a != "L/S30")])
        self.assertTrue(all(c != F5 for _p, c, _a, _s in t[18:]))
        self.assertEqual(t[18:22], [("plan", F1, "L/C70fe", 1), ("plan", F3, "L/C70fe", 1), ("plan", F1, "L/C70fe", 2),
                                    ("plan", F3, "L/C70fe", 2)])
        self.assertEqual(t[-2:], [("plan", F1, "L/S30", 2), ("plan", F3, "L/S30", 2)])
        self.assertEqual(X.tasks((F1,))[:3], [("plan", F1, "L/X30", 1), ("plan", F1, "L/S30", 1),
                                               ("plan", F1, "L/X30", 2)])
        self.assertEqual(len(X.tasks((F1,))), 12)

    def test_a_rows_key_is_its_tasks(self):
        r = row(F1, "L/C70", 2)
        self.assertEqual(X.key(r), ("plan", F1, "L/C70", 2))
        self.assertEqual(X.key(("plan", F1, "L/C70", 2)), ("plan", F1, "L/C70", 2))

    @frozen.needs("m0b")
    def test_pins_hold_ses_pins_ses_outputs_the_planners_and_the_driver(self):
        p = X.pin_paths()
        self.assertEqual(p, SE.pin_paths() + [ROOT / "build/se-fe500" / n for n in X.SE_FILES]
                         + [ROOT / "rl/gen_pbudget.py", ROOT / "scripts/rl_cheap500.py"]
                         + [ROOT / q for q in X.LOADED])
        self.assertEqual((len(p), len(set(p)), len(X.LOADED)), (127, 127, 19))
        self.assertFalse(set(SE.pin_paths()) & {ROOT / q for q in X.LOADED})
        for q in ("scripts/rl_fe500.py", "scripts/rl_fill500.py", "rl/gen_pfill.py", "rl/gen_omcost.py",
                  "rl/gen_omplan.py", "build/rv-scale500/rows.json", "build/rw-finish500/finish.json",
                  "build/rz-noise500/rows.json", "build/rz-noise500/gate.json", "build/se-fe500/gate.json"):
            self.assertIn(ROOT / q, p, q)
        with mock.patch.object(X.R, "sha", lambda q: q.name):
            got = X.pins()
        self.assertEqual(got[X.rel(ROOT / "scripts/rl_cheap500.py")], "rl_cheap500.py")
        self.assertEqual(len(got), len(p))

    @frozen.needs("m0b")
    def test_every_module_the_driver_loads_is_pinned(self):
        code = ("import sys; from pathlib import Path; sys.path[:0] = ['rl', 'scripts']; import rl_cheap500 as X; "
                "R = X.ROOT.resolve(); P = {p.resolve() for p in X.pin_paths()}; "
                "F = [Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, '__file__', None)]; "
                "print(sum(f.is_relative_to(R) for f in F), sorted(str(f.relative_to(R)) for f in F "
                "if f.is_relative_to(R) and f not in P))")
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        n, rest = out.stdout.strip().split(" ", 1)
        self.assertEqual(rest, "[]")
        self.assertGreater(int(n), len(X.LOADED))

    def test_preserve_holds_ses_and_ses_output(self):
        self.assertEqual(X.PRESERVE, SE.PRESERVE + (ROOT / "build/se-fe500",))
        for d in ("rv-scale500", "rw-finish500", "rz-noise500", "sc-fill500", "se-fe500"):
            self.assertIn(ROOT / "build" / d, X.PRESERVE)

    def test_read_and_rel_are_scs(self):
        self.assertEqual(X.rel(ROOT / "scripts/rl_cheap500.py"), SC.rel(ROOT / "scripts/rl_cheap500.py"))
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "x.json"
            q.write_text('{"a": 1}', encoding="utf-8")
            self.assertEqual(X.read(q), {"a": 1})


class Heavy(unittest.TestCase):
    def test_every_task_on_the_heavy_cell_is_heavy(self):
        self.assertEqual({t for t in X.tasks() if X.heavy(t)}, {t for t in X.tasks() if t[1] == F5})
        self.assertEqual(sum(X.heavy(t) for t in X.tasks()), 12)

    def test_a_heavy_task_waits_while_max_heavy_are_in_flight(self):
        q = [("plan", F5, "L/C70", 1), ("plan", F1, "L/C70", 1)]
        self.assertEqual(X.next_task(list(q), {1: ("plan", F5, "L/S70", 1)}), q[0])
        self.assertEqual(X.next_task(list(q), {1: ("plan", F5, "L/S70", 1)}, max_heavy=1), q[1])
        self.assertIsNone(X.next_task([q[0]], {1: ("plan", F5, "L/S70", 1), 2: ("plan", F5, "L/S70", 2)}))
        self.assertEqual(X.next_task([q[0]], {1: ("plan", F1, "L/S70", 1), 2: ("plan", F3, "L/S70", 1)}), q[0])


# ---------------------------------------------------------------- worker
class Worker(unittest.TestCase):
    def setUp(self):
        self.envs, self.plans, self.reads, self.seed = [], [], [], [1]
        old_envs, old_q = dict(SC.ENVS), dict(SC.Q_DIRS)
        self.addCleanup(lambda: (SC.ENVS.clear(), SC.ENVS.update(old_envs), SC.Q_DIRS.clear(),
                                 SC.Q_DIRS.update(old_q)))

        def make(cell):
            e = TB.FakeEnv(cell)
            self.envs.append(e)
            return e
        SC.ENVS["fake"] = make
        SC.Q_DIRS["fake"] = Path("qdir")

        @contextlib.contextmanager
        def seeded(seed):
            self.seed.append(seed)
            try:
                yield
            finally:
                self.seed.append(1)

        def absent(env):                                        # gen_oracle.absent: not the plan's work
            env.work["absent"] += 1
            return [7, 8, 9]

        def fake_plan(env, meta, qtab, planner, line=B.LINE):
            self.plans.append((meta, qtab, planner, line, self.seed[-1]))
            env.work["plan"] += 1
            p = path(env.cell if env.cell in CL else F1, planner, PLANS[planner])
            est = {"est": 6} if B.ARMS[planner]["f"] else {}
            return TB.St((5, 6, 7), (0, 1, 5, 6)), p, est, "line"

        def fake_finish(env, st, seed):
            env.seen.append(("z", env.final_det, seed))
            extra = int(env.final_det) // 10 + seed
            fin = TB.St(st.attempted, st.sol + tuple(200 + i for i in range(extra)))
            return fin, dict(status="FEASIBLE", routed=len(fin.sol), bound=None, wall=env.final_det, legalized=0,
                             total_s=env.final_det + 2)

        def read_q(path_, digest):
            self.reads.append((path_, digest))
            return "LTAB"
        for name, new in (("O", types.SimpleNamespace(absent=absent)),
                          ("E", types.SimpleNamespace(D=types.SimpleNamespace(
                              N3=types.SimpleNamespace(Meta=lambda dc: "meta")))),
                          ("Z", types.SimpleNamespace(seeded=seeded, finish=fake_finish)),
                          ("T", types.SimpleNamespace(read_q=read_q)),
                          ("V", types.SimpleNamespace(kind_name=lambda bits: f"k{bits % 2}")),
                          ("S", types.SimpleNamespace(peak_mb=lambda: 4321))):
            p = mock.patch.object(X, name, new)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(X.B, "plan_run", fake_plan)
        p.start()
        self.addCleanup(p.stop)

    def test_a_row_reads_rvs_q_table_and_plans_its_arm_under_the_line_with_its_seed(self):
        for planner in X.PLANNERS:
            self.plans.clear()
            self.reads.clear()
            r = X._body(("plan", F1, f"L/{planner}", 2), {"sha256": "abc"}, source="fake")
            self.assertEqual(self.reads, [(Path("qdir") / "q" / f"{F1}.npz", "abc")])
            self.assertEqual(self.plans, [("meta", "LTAB", planner, B.LINE, 2)])
            self.assertEqual(r["est_reads"], {"est": 6} if "fe" in planner else {})
            self.assertEqual((r["type"], r["arm"], r["table"], r["planner"], r["seed"]),
                             ("plan", f"L/{planner}", "L", planner, 2))
            self.assertEqual((r["cost"], r["line"], r["stop"]), (B.cost(r["path"]), 70., "line"))
            self.assertNotIn("truth_reads", r)
            self.assertNotIn("lookups", r)
        e = self.envs[-1]
        self.assertEqual(e.seen, [("env", 3.), ("z", 300., 1)])
        self.assertEqual(e.final_det, 3.)
        self.assertEqual((r["f3"]["routed"], r["f3"]["status"], r["f3"]["det"]), (5, "FEASIBLE", 3))
        self.assertEqual((r["f3"]["sol"], r["routed"]), (r["sol"], 5))
        self.assertEqual(sorted(r["f300"]), ["1"])
        self.assertEqual((r["f300"]["1"]["routed"], r["f300"]["1"]["det"]), (4 + 31, 300))
        self.assertEqual((r["state_runs"], r["visible_n"], r["absent"], r["absent_tried"]), (4, 4, 3, 1))
        self.assertEqual(r["kinds"], {"k1": 2, "k0": 1})
        self.assertEqual(self.seed[-3:], [1, 2, 1])
        self.assertEqual(r["work"], {"plan": 1})                     # the plan's and F3's, not absent()'s
        self.assertEqual(r["peak_mb"], 4321)                         # the process's peak (S.peak_mb)

    def test_an_unknown_arm_or_finish_stops(self):
        with self.assertRaisesRegex(RuntimeError, "no arm"):
            X._body(("plan", F1, "L/X100", 1), {"sha256": "abc"}, source="fake")
        with self.assertRaisesRegex(RuntimeError, "no arm"):
            X._body(("plan", F1, "TA/S30", 1), {"sha256": "abc"}, source="fake")
        SC.ENVS["fake"] = lambda cell: TB.FakeEnv(cell, start_det=10.)
        with self.assertRaisesRegex(RuntimeError, "not det 3"):
            X._body(("plan", F1, "L/S30", 1), {"sha256": "abc"}, source="fake")
        self.assertEqual(self.plans, [])

    def test_plan_s_is_the_plans_seconds(self):
        fast = X.B.plan_run

        def slow(*a, **kw):
            time.sleep(.05)
            return fast(*a, **kw)
        with mock.patch.object(X.B, "plan_run", slow):
            r = X._body(("plan", F1, "L/C70", 1), {"sha256": "abc"}, source="fake")
        self.assertGreaterEqual(r["plan_s"], .05)
        self.assertLessEqual(r["plan_s"], r["task_s"])

    def test_the_final_det_is_the_tasks(self):
        r = X._body(("plan", F1, "L/C70", 1), {"sha256": "abc"}, source="fake", final=100)
        self.assertEqual(self.envs[0].seen, [("env", 3.), ("z", 100., 1)])
        self.assertEqual(r["f300"]["1"]["det"], 100)

    def test_the_wrapper_turns_a_worker_exit_into_an_error(self):
        def leave(*a):
            raise SystemExit(3)
        with mock.patch.object(X, "_body", leave):
            with self.assertRaisesRegex(RuntimeError, "worker exit"):
                X._task(("plan", F1, "L/C70", 1), {"sha256": "abc"}, "fake")


# ---------------------------------------------------------------- guards
class Guards(unittest.TestCase):
    def setUp(self):
        self.ref = ref_of()

    def bad(self, r, msg, ref=None):
        with self.assertRaisesRegex(RuntimeError, msg):
            X.check_plan(r, ref or self.ref)

    def test_good_rows_pass_and_count(self):
        for r in rows_of():
            k = X.key(r)
            n = X.check_plan(r, self.ref)
            spec = B.ARMS[r["planner"]]
            self.assertEqual((n["mechanical"], n["start"], n["finishes"]), (1, 1, 2))
            self.assertEqual((n["masters"], n["hints"]), (len(r["path"]), len(r["path"])))
            self.assertEqual(n["capped_plans"], len(r["path"]) * spec["cap"])
            self.assertEqual(n["est_reads"], int(spec["f"]))
            self.assertEqual(n["stop_" + r["stop"]], 1)
            self.assertEqual(n["guards"], int(k in X.GUARDS))
            self.assertEqual(n["prefix"], int(k in X.PREFIX))
            self.assertEqual(n["rz_guards"], int(k in X.RZ_GUARDS))
            self.assertEqual(n["stuck"], int(r["path"][0]["used"] == 0))
        self.assertEqual(Counter(r["stop"] for r in rows_of()), {"line": 31, "no-new": 4, "attempts": 1})

    def test_a_row_of_no_task_stops(self):
        r = row(F1, "L/C70", 2)
        for k, v in (("type", "planner"), ("seed", 3), ("table", "TA"), ("planner", "C70fe")):
            self.bad(dict(r, **{k: v}), "no task")
        self.bad(dict(r, arm="L/X100", planner="X100"), "no task")

    def test_an_illegal_or_over_budget_row_stops(self):
        r = row(F1, "L/C70", 2)
        for k, v in (("valid", False), ("attempts", [10, 10, 11]), ("attempts", list(range(10, 16))),
                     ("final_read", dict(status="UNKNOWN", legalized=1))):
            self.bad(dict(r, **{k: v}), "illegal or over-budget")

    def test_another_start_or_refusal_stops(self):
        r = row(F1, "L/C70", 2)
        self.bad(dict(r, start_ids=[0, 2]), "RV's start")
        self.bad(dict(r, refusal_hist={X.FOUND: 1, "OTHER": 1}), "unknown refusal")
        X.check_plan(dict(r, refusal_hist={X.FOUND: 3}), self.ref)

    def test_the_line_and_the_charges(self):
        r = row(F1, "L/C70", 2)
        self.bad(dict(r, path=[]), "no master")
        self.bad(dict(r, line=60.), "line is not 70")
        for k, v in (("det", 30.), ("cost", 60.)):
            q = copy.deepcopy(r)
            q["path"][0][k] = v
            self.bad(q, "det or cost")
        q = copy.deepcopy(r)
        q["path"][0]["spent"] = 0.
        self.bad(q, "line spent")
        q = row(F1, "L/S30", 2, [(43, 1, 41), (44, 1, 42), (45, 1, 43)])     # a third master past the line
        self.assertEqual(q["path"][-1]["spent"], 90.)
        self.bad(q, "past the line")
        q = row(F1, "L/X30", 2, [(45, 2, 42), (46, 1, 43)])
        self.bad(q, "past the line")
        q = row(F1, "L/X30", 2, [(41, 0, START), (46, 1, 43)])                 # a stuck X30 costs 30 only
        self.assertEqual([x["cost"] for x in q["path"]], [30., 60.])
        self.assertEqual(q["cost"], 90.)
        self.bad(q, "past the line")
        self.bad(dict(r, cost=0.), "cost is not the calls'")

    def test_a_plan_within_the_budget_left_and_the_second_stage(self):
        q = row(F1, "L/C70", 2, [(46, 6, 43)], budget=6)
        q["path"][0]["left"] = 5
        self.bad(q, "more than the budget left")
        q = row(F1, "L/S70", 2, [(46, 6, 43)], budget=6)                       # complete: within, capped or not
        q["path"][0]["left"] = 5
        self.bad(q, "more than the budget left")
        X.check_plan(row(F3, "L/S30", 1, RV_BASE[F3], f300=RW_BASE[F3], f3=RV_F3[F3]), self.ref)   # ended midway
        self.bad(row(F1, "L/C70", 2, [(46, 6, None)]), "more than the budget left")   # capped, ended midway
        X.check_plan(row(F1, "L/S70", 2, [(46, 6, None)]), self.ref)                 # uncapped, ended midway
        q = row(F1, "L/S70", 2)
        q["path"][0].update(status2="FEASIBLE", used2=3)
        self.bad(q, "second stage ran without det2")
        q = row(F1, "L/X30", 2)
        q["path"][0]["master"] = q["path"][0]["runs1"] - 1
        self.bad(q, "second stage")
        q = row(F1, "L/X30", 2)
        q["path"][0]["clauses"] += 1
        self.bad(q, "clauses are not its model's")

    def test_the_stop_is_the_paths(self):
        r = row(F1, "L/C70", 2)
        for s in ("no-new", "attempts", "done"):
            self.bad(dict(r, stop=s), f"stop {s} is not")
        q = row(F1, "L/S30", 2, [(43, 1, 41)])                                 # another master would fit
        self.assertEqual(q["stop"], "line")
        self.bad(q, "stop line is not")
        q = row(F1, "L/C70", 2, [(46, 5, 43)])                                 # the budget made: attempts
        self.assertEqual(q["stop"], "attempts")
        X.check_plan(q, self.ref)
        self.bad(dict(q, stop="line"), "stop line is not")
        q = row(F1, "L/C70", 2, [(46, 3, 43)])
        self.bad(dict(q, attempts=q["attempts"][:2]), "stop line is not")      # attempts are the plans' candidates
        q = row(F1, "L/S30", 2, [(43, 0, 41), (44, 1, 42)])                    # a stop is the last plan only
        self.bad(q, "stop line is not")
        q = row(F3, "L/S30", 1, RV_BASE[F3], f300=RW_BASE[F3], f3=RV_F3[F3])
        self.bad(dict(q, attempts=q["attempts"][:4]), "stop attempts is not")
        q = row(F5, "L/S30", 1, RV_BASE[F5], f300=RW_BASE[F5], f3=RV_F3[F5])
        self.assertEqual(q["stop"], "no-new")
        self.bad(dict(q, attempts=q["attempts"][:1]), "stop no-new is not")
        q = row(F1, "L/S30", 2, [(43, 2, None), (44, 1, 42)])                 # an earlier plan ended midway
        self.assertEqual(q["stop"], "line")
        self.bad(q, "stop line is not")
        q = row(F1, "L/C70", 2, [(41, 0, None)])                               # no runs after the plan
        self.bad(dict(q, stop="no-new", attempts=[]), "stop no-new is not")
        q = row(F1, "L/C70", 2, [(46, 3, None)])
        self.assertEqual((q["stop"], len(q["attempts"])), ("attempts", BUDGET))
        self.bad(dict(q, stop="line", attempts=q["attempts"][:3]), "stop line is not")   # no runs after it
        self.bad(q, "stop attempts is not")                                    # more attempts than it used
        q = row(F1, "L/S30", 2, [(43, 5, 41), (44, 1, None)])                  # the budget made before it
        self.assertEqual(q["stop"], "attempts")
        self.bad(q, "stop attempts is not")

    def test_the_finishes(self):
        r = row(F1, "L/C70", 2)
        q = copy.deepcopy(r)
        q["f3"]["sol"] = q["f3"]["sol"][:-1]
        self.bad(q, "F3 is not the row's own")
        q = copy.deepcopy(r)
        q["f300"] = {"2": q["f300"]["1"]}
        self.bad(q, "F300 is not at finish seed 1")
        q = copy.deepcopy(r)
        q["f300"]["1"]["legalized"] = 1
        self.bad(q, "illegal F300")
        q = copy.deepcopy(r)
        q["f3"]["status"] = "MODEL_INVALID"
        self.bad(q, "illegal F3")
        self.bad(dict(r, state_runs=VAL + 1), "F3 routed fewer runs than its state")
        q = copy.deepcopy(r)
        q["f300"]["2"] = q["f300"]["1"]                                        # another seed beside seed 1
        self.bad(q, "F300 is not at finish seed 1")
        self.bad(dict(r, state_runs=r["f3"]["routed"] + 1), "F3 routed fewer runs than its state")   # by one
        self.assertEqual(r["state_runs"], 43)
        self.bad(row(F1, "L/C70", 2, f300=42), "F300 routed fewer runs than its state")
        X.check_plan(row(F1, "L/C70", 2, f300=43), self.ref)                    # the state itself

    def test_the_hints_are_the_planners(self):
        q = row(F1, "L/C70fe", 2)
        self.assertEqual([x["hint_n"] for x in q["path"]], [START])
        q["path"][0]["hint_n"] = START + 1
        self.bad(q, "hint")
        q = row(F1, "L/C70fe", 2)
        del q["path"][0]["hint_n"]
        self.bad(q, "hint")
        q = row(F1, "L/C70", 2)
        q["path"][0]["hint_n"] = START
        self.bad(q, "hint")

    def test_the_reads_are_the_planners(self):
        q = row(F1, "L/S70fe", 2)
        self.bad(dict(q, est_reads={}), "reads")
        self.bad(dict(q, est_reads={"est": 6, "data": 1}), "reads")
        q = row(F1, "L/S70", 2)
        self.bad(dict(q, est_reads={"est": 1}), "reads")
        self.bad(dict(q, truth_reads={}), "reads")
        self.bad(dict(q, lookups={"truth": 1}), "reads")

    def test_a_stuck_row_is_the_start(self):
        q = stuck_row(F5, "L/C70", 2)
        n = X.check_plan(q, self.ref)
        self.assertEqual((n["stuck"], n["stop_no-new"]), (1, 1))
        self.bad(dict(q, state_runs=START - 1), "a first plan made nothing")
        q2 = copy.deepcopy(q)
        q2["f300"]["1"] = TB.rung(X.PRIMARY, X30 + 1)
        self.bad(q2, "stuck row's finishes")
        q2 = row(F5, "L/C70", 2, STUCK, f300=X30, f3=START + 1, state=START)   # its own F3, not the start's
        self.bad(q2, "stuck row's finishes")
        q2 = row(F5, "L/S30", 2, [(41, 0, START), (43, 1, 41)])                 # a stuck plan is the last
        self.bad(q2, "stop")
        q2 = copy.deepcopy(q)                                                  # the start's count, other runs
        q2["sol"] = q2["f3"]["sol"] = [x + 100 for x in q2["sol"]]
        self.bad(q2, "stuck row's finishes")

    def test_a_guard_row_is_rvs_row_and_rws_finish(self):
        t = ("plan", F5, "L/S30", 1)
        g = guard_row(t)
        X.check_plan(g, self.ref)
        self.bad(dict(g, attempts=g["attempts"][::-1]), "not RV's row")
        q = copy.deepcopy(g)
        q["path"][0]["master"] += 1
        self.bad(q, "plans are not RV's")
        q = copy.deepcopy(g)
        q["f300"]["1"] = TB.rung(X.PRIMARY, VAL)
        self.bad(q, "F300 is not RW's")
        rv = rv_rows()
        next(x for x in rv if (x["cell"], x["arm"]) == (F5, "L/base"))["cost"] = 90.
        self.bad(g, "cost is not RV's", ref_of(rv))
        q = copy.deepcopy(g)                                                   # RV's runs, not RV's count
        q["routed"] += 1
        q["f3"]["routed"] += 1
        self.bad(q, "not RV's row")
        q = copy.deepcopy(g)                                                   # RW's count, not RW's runs
        q["f300"]["1"]["sol"] = [x + 100 for x in q["f300"]["1"]["sol"]]
        self.bad(q, "F300 is not RW's")
        rv = rv_rows()                                                         # RV's row has one more plan
        x = next(x for x in rv if (x["cell"], x["arm"]) == (F5, "L/base"))
        x["path"].append(dict(x["path"][-1]))
        self.bad(g, "plans are not RV's", ref_of(rv))
        q = row(F5, "L/S30", 1, f300=VAL)                                      # a new row in the guard's place
        self.bad(q, "not RV's")
        for t in X.GUARDS:
            self.assertEqual(X.check_plan(guard_row(t), self.ref)["guards"], 1)

    def test_the_prefix_row_is_rvs_first_two_plans(self):
        t = ("plan", F1, "L/S30", 1)
        q = row(F1, "L/S30", 1)
        n = X.check_plan(q, self.ref)
        self.assertEqual((n["prefix"], q["stop"], q["cost"], len(q["attempts"])), (1, "line", 60., 2))
        q2 = copy.deepcopy(q)
        q2["path"][1]["master"] += 1
        self.bad(q2, "prefix row's plans")
        self.bad(dict(q, attempts=[11, 10]), "prefix row's attempts")
        rv = rv_rows()
        x = next(x for x in rv if (x["cell"], x["arm"]) == (F1, "L/base"))
        x["path"] = x["path"][:2]                                              # RV's row: the line would not bind
        self.bad(q, "prefix row's plans", ref_of(rv))
        self.assertIn(t, X.PREFIX)
        with mock.patch.dict(X.PREFIX, {t: ("L/base", 1)}):                    # exactly the first m plans
            self.bad(q, "prefix row's plans")
        q = row(F1, "L/S30", 1, RV_BASE[F1][:2], budget=2)                     # the budget made, not the line
        self.assertEqual((q["stop"], q["attempts"]), ("attempts", [10, 11]))
        rv = rv_rows()
        x = next(x for x in rv if (x["cell"], x["arm"]) == (F1, "L/base"))
        x["path"] = [{k: v for k, v in y.items() if k not in MINE} for y in path(F1, "S30", RV_BASE[F1], 2)]
        self.bad(q, "prefix row's plans", ref_of(rv))

    def test_a_seed_2_x30_row_is_rzs_x30e_first_plan(self):
        rows = rows_of()
        for t in X.RZ_GUARDS:                                                  # RZ's F300 (99) is not read
            self.assertEqual(X.check_plan(find(rows, *t[1:]), self.ref)["rz_guards"], 1)
        q = find(rows, F3, "L/X30", 2)
        q2 = copy.deepcopy(q)
        q2["path"][0]["master"] += 1
        self.bad(q2, "first plan is not RZ's L/X30E's at seed 2")
        rz = [x for x in rz_rows() if (x["cell"], x["arm"]) != (F3, "L/X30E")]
        self.bad(q, "first plan is not RZ's", ref_of(rz=rz))
        rz = rz_rows()
        next(x for x in rz if (x["cell"], x["arm"]) == (F3, "L/X30E"))["path"][0]["retry"] = "E"
        self.bad(q, "first plan is not RZ's", ref_of(rz=rz))
        full = [(45, BUDGET, 42)]                                              # RZ's first plan made the budget
        rz = [x for x in rz_rows() if (x["cell"], x["arm"]) != (F1, "L/X30E")] + [rz_x30e(F1, full, f300=VAL)]
        q = row(F1, "L/X30", 2, full)
        self.assertEqual((q["stop"], q["cost"], len(rz[-1]["path"])), ("attempts", 60., 1))
        self.assertEqual(X.check_plan(q, ref_of(rz=rz))["rz_guards"], 1)
        q2 = copy.deepcopy(q)
        q2["f300"]["1"] = TB.rung(X.PRIMARY, VAL + 1)
        self.bad(q2, "not RZ's L/X30E row at seed 2", ref_of(rz=rz))
        self.bad(dict(q, attempts=q["attempts"][::-1]), "not RZ's L/X30E row", ref_of(rz=rz))
        q2 = copy.deepcopy(q)                                                  # RZ's runs, not RZ's count
        q2["routed"] += 1
        q2["f3"]["routed"] += 1
        self.bad(q2, "not RZ's L/X30E row", ref_of(rz=rz))
        rz[-1]["cost"] = 90.
        self.bad(q, "not RZ's L/X30E row", ref_of(rz=rz))


class Refs(unittest.TestCase):
    def test_the_references_keep_every_row(self):
        rv, rw, rz = rv_rows(), rw_frows(), rz_rows()
        ref = X.refs(rv, rw, rz)
        self.assertEqual(ref["rv"], {(x["cell"], x["arm"]): x for x in rv})
        self.assertEqual(ref["rw"], {(x["cell"], x["arm"]): x["rungs"] for x in rw})
        self.assertEqual(ref["rz"], {(x["cell"], x["arm"], x["seed"]): x for x in rz if x["type"] == "plan"})
        self.assertEqual((len(ref["rv"]), len(ref["rw"]), len(ref["rz"])), (9, 9, 28))


class Across(unittest.TestCase):
    def setUp(self):
        self.ref = ref_of()

    def test_good_rows_pass_and_count(self):
        n = X.check_rows(rows_of(), self.ref)
        self.assertEqual((n["rows"], n["clauses"], n["guards"], n["prefix"], n["stuck"], n["rz_guards"]),
                         (36, 36, 5, 1, 3, 3))
        self.assertEqual((n["finishes"], n["est_reads"]), (72, 12))
        self.assertEqual(n["masters"], sum(len(r["path"]) for r in rows_of()))

    def test_every_first_master_has_rvs_x100_clauses(self):
        rows = rows_of()
        rows[20]["path"][0]["model_clauses"] += 1
        with self.assertRaisesRegex(RuntimeError, "clauses are not RV's L/X100's"):
            X.check_across(rows, self.ref)
        rv = rv_rows()
        del next(x for x in rv if (x["cell"], x["arm"]) == (F3, "L/X100"))["path"][0]["clauses"]
        with self.assertRaisesRegex(RuntimeError, "clauses are not RV's L/X100's"):
            X.check_across(rows_of(), ref_of(rv))
        self.assertEqual(X.check_across(rows_of(), self.ref), {"clauses": 36})
        self.assertEqual(X.check_across(rows_of(), self.ref, cells=(F1,)), {"clauses": 12})

    def test_one_row_per_task(self):
        rows = rows_of()
        for bad in (rows[1:], rows + [rows[3]], rows[:-1] + [row(F3, "L/S70", 3)]):
            with self.assertRaisesRegex(RuntimeError, "missing or repeated"):
                X.check_rows(bad, self.ref)

    def test_a_bad_row_stops_the_rows(self):
        rows = rows_of()
        rows[30]["valid"] = False
        with self.assertRaisesRegex(RuntimeError, "illegal"):
            X.check_rows(rows, self.ref)


class Official(unittest.TestCase):
    def test_an_earlier_rounds_official_run(self):
        good = {"head": "d1cb09d0123456789abcdef", "failure": None, "changed": [], "preserved_changed": []}
        self.assertTrue(X.official(good, "d1cb09d"))
        self.assertFalse(X.official(good, "d70ec86"))
        for k, v in (("failure", "Traceback"), ("changed", ["x"]), ("preserved_changed", ["y"])):
            self.assertFalse(X.official(dict(good, **{k: v}), "d1cb09d"), k)


# ---------------------------------------------------------------- draws and means
class Draws(unittest.TestCase):
    def test_x100s_draws_are_rws_seed_1_and_rzs_seeds_2_to_9(self):
        v = lambda c, s: 60 + s
        d = X.x100_draws(rw_frows(v), rz_rows(v))
        self.assertEqual(d, {c: {s: 60 + s for s in range(1, 10)} for c in CELLS})
        self.assertEqual(list(d[F1]), list(range(1, 10)))
        d = X.x100_draws(rw_frows(v)[::-1], rz_rows(v)[::-1])                   # the seeds in order, whatever the rows'
        self.assertEqual(list(d[F3]), list(range(1, 10)))

    def test_rzs_seed_1_row_must_be_rws(self):
        rz = rz_rows()
        next(x for x in rz if (x["cell"], x["seed"], x["arm"]) == (F1, 1, "L/X100"))["f300"]["1"]["routed"] += 1
        with self.assertRaisesRegex(RuntimeError, "seed-1 L/X100 row is not RW's"):
            X.x100_draws(rw_frows(), rz)
        X.x100_draws(rw_frows(), rz_rows(one=CELLS))
        X.x100_draws(rw_frows(), rz_rows(one=()))

    def test_x100_needs_exactly_nine_seeds(self):
        rz = [x for x in rz_rows() if (x["cell"], x.get("seed")) != (F3, 5)]
        with self.assertRaisesRegex(RuntimeError, "L/X100 on f3-n500-s9 has seeds"):
            X.x100_draws(rw_frows(), rz)
        rz = rz_rows() + [dict(type="plan", cell=F5, arm="L/X100", seed=10, f300={"1": TB.rung(300, 63)})]
        with self.assertRaisesRegex(RuntimeError, "L/X100 on f5-n500-s9 has seeds"):
            X.x100_draws(rw_frows(), rz)
        rw = [x for x in rw_frows() if (x["cell"], x["arm"]) != (F5, "L/X100")]
        with self.assertRaisesRegex(RuntimeError, "L/X100 on f5-n500-s9 has seeds"):
            X.x100_draws(rw, rz_rows())

    def test_the_arms_draws_are_the_two_seeds(self):
        d = X.arm_draws(rows_of(lambda c, a, s: 50 + s))
        self.assertEqual(d[(F1, "L/C70")], {1: 51, 2: 52})
        self.assertEqual(d[(F5, "L/S30")], {1: RW_BASE[F5], 2: 52})
        self.assertEqual(d[(F3, "L/X30")], {1: X30, 2: 52})
        self.assertEqual(list(X.arm_draws(rows_of()[::-1])[(F1, "L/C70")]), [1, 2])
        rows = rows_of()
        with self.assertRaisesRegex(RuntimeError, "has seeds"):
            X.arm_draws(rows[:-1])
        with self.assertRaisesRegex(RuntimeError, "has seeds"):
            X.arm_draws(rows + [row(F1, "L/C70", 3)])

    def test_rzs_x100_must_be_the_nine_draws(self):
        rzg = rz_gate()
        rzg["cells"][F3]["L/X100"] += 1e-6
        with self.assertRaisesRegex(RuntimeError, "do not give RZ's L/X100 on f3-n500-s9"):
            gate_of(rzg=rzg)


class Gate(unittest.TestCase):
    def test_room_holds_with_one_percent_and_a_positive_lower_bound(self):
        g = gate_of()
        self.assertEqual(g["decision"], "room")
        self.assertEqual(g["checks"], {"room": True, "one_percent": True, "lower_positive": True})
        d = g["diffs"]["G"]
        self.assertEqual((d["sum"], d["cells"]), (23.5, [8.0, 7.5, 8.0]))
        self.assertAlmostEqual(d["rel"], 23.5 / 300)
        self.assertAlmostEqual(d["lower"], 23 / 300)                         # all f3 is 1/27 < 5 %: two f3 and one other
        self.assertEqual(g["best_arm"], {F1: "L/S30", F3: "L/S30", F5: "L/S70"})

    def test_exactly_one_percent_holds_and_less_does_not(self):
        g = gate_of(lambda c, a, s: 62)                                        # Best 62: G = 3 = theta
        self.assertEqual(g["diffs"]["G"]["sum"], 3.0)
        self.assertEqual(g["decision"], "room")
        g = gate_of(lambda c, a, s: 62 + (s == 1))                             # Best 62.5: G = 1.5
        self.assertEqual(g["diffs"]["G"]["sum"], 1.5)
        self.assertEqual(g["decision"], "no-room")
        self.assertEqual(g["checks"], {"room": False, "one_percent": False, "lower_positive": True})

    def test_no_room_without_a_positive_lower_bound(self):
        g = gate_of(lambda c, a, s: 43 if c == F1 else 64)                     # f1: the stuck X30 seed 1 (45) is best
        self.assertEqual(g["best_arm"][F1], "L/X30")
        self.assertEqual(g["diffs"]["G"]["cells"], [19.0, -1.0, -1.0])
        self.assertEqual(g["decision"], "no-room")
        self.assertEqual(g["checks"], {"room": False, "one_percent": True, "lower_positive": False})
        g = gate_of(lambda c, a, s: 63)                                        # Best = X100
        self.assertEqual((g["decision"], g["diffs"]["G"]["sum"]), ("no-room", 0.0))
        self.assertEqual(g["checks"]["lower_positive"], False)

    def test_the_best_is_per_cell_the_best_arms_mean(self):
        g = gate_of(lambda c, a, s: {(F1, "L/C70fe"): 60, (F3, "L/X30"): 61, (F5, "L/S70"): 58 + s}.get((c, a), 50))
        self.assertEqual(g["best_arm"], {F1: "L/C70fe", F3: "L/S30", F5: "L/S70"})
        self.assertEqual(g["cells"][F3]["L/X30"], (X30 + 61) / 2)
        self.assertEqual(g["cells"][F3]["L/S30"], (RW_BASE[F3] + 50) / 2)
        self.assertEqual([g["cells"][c]["Best"] for c in CELLS], [60., 53., 59.5])
        g = gate_of(lambda c, a, s: 51 - (a == "L/S30"))                        # f1: four arms tie at 51
        self.assertEqual(g["best_arm"], {F1: "L/S70", F3: "L/S30", F5: "L/S30"})   # ties go to ARMS's order
        self.assertEqual([g["cells"][c]["Best"] for c in CELLS], [51., 53., 52.])

    def test_the_gate_checks_rzs_theta(self):
        rzg = rz_gate()
        rzg["theta"] += 1
        with self.assertRaisesRegex(RuntimeError, "theta"):
            gate_of(rzg=rzg)

    def test_sums_bar_cells_and_draws(self):
        v = lambda c, s: 60 + s
        g = gate_of(lambda c, a, s: 50 + s, x100=v)
        self.assertEqual((g["theta"], g["threshold"], g["primary"], g["line"], g["seeds"]),
                         (3.0, 0.01, 300, 70., [1, 2]))
        self.assertEqual(g["sums"], {"L/S30": (51 + 52) / 2 + (RW_BASE[F3] + 52) / 2 + (RW_BASE[F5] + 52) / 2,
                                     "L/X30": 3 * (X30 + 52) / 2, "L/S70": 154.5, "L/C70": 154.5, "L/S70fe": 154.5,
                                     "L/C70fe": 154.5, "Best": 51.5 + 54 + 53, "X100": 3 * 65, "X100@12": 3 * 61.5,
                                     "OC": 210, "X100fe@4": 198, "RV:L/base": 174, "RV:L/X30": 135})
        self.assertEqual(g["bar"], g["sums"]["Best"] + 3.0)
        self.assertEqual(g["cells"][F5]["L/S30"], (RW_BASE[F5] + 52) / 2)
        self.assertEqual(g["draws"][F3]["L/C70"], {1: 51, 2: 52})
        self.assertEqual(g["x100_draws"][F1], {s: 60 + s for s in range(1, 10)})
        self.assertEqual(g["opponent"], {"arms": list(X.ARMS), "line": 70., "seeds": [1, 2], "finish_det": 300,
                                         "finish_seed": 1,
                                         "rule": "per cell, the best of the arms' means over the seeds"})

    def test_the_gate_writes_as_json(self):
        g = gate_of()
        with tempfile.TemporaryDirectory() as d:
            X.R.write(Path(d) / "gate.json", g)
            back = json.loads((Path(d) / "gate.json").read_text(encoding="utf-8"))
        self.assertEqual(back["decision"], "room")
        self.assertEqual(back["draws"][F1]["L/S30"], {"1": VAL, "2": VAL})


class Readings(unittest.TestCase):
    def test_the_differences(self):
        d = gate_of()["readings"]["diffs"]
        self.assertEqual(set(d), set(X.READ_DIFFS))
        want = {"G_OC": 44.5, "G_12": 23.5, "G_fe": 32.5, "Best-RV:L/base": -8.5, "Best-RV:L/X30": 30.5,
                "G_S30": 24.0, "G_X30": 39.0, "G_S70": 24.0, "G_C70": 24.0, "G_S70fe": 24.0, "G_C70fe": 24.0}
        self.assertEqual({k: v["sum"] for k, v in d.items()}, want)
        self.assertEqual(d["G_S30"]["cells"], [8.0, 7.5, 8.5])

    def test_each_rows_masters(self):
        rows = rows_of()
        m = gate_of(rows=rows)["readings"]["masters"]
        self.assertEqual(set(m), {f"{r['cell']} {r['arm']} {r['seed']}" for r in rows})
        r = find(rows, F5, "L/S30", 1)
        self.assertEqual(m[f"{F5} L/S30 1"], dict(SC.masters_of(r, ALL, RW_BASE[F5]), stop="no-new", used=[2, 0],
                                                  spent=60.))
        self.assertEqual(m[f"{F3} L/S30 1"]["stop"], "attempts")
        self.assertEqual(m[f"{F1} L/X30 1"]["used"], [0])

    def test_the_arms(self):
        a = gate_of()["readings"]["arms"]
        self.assertEqual(set(a), set(X.ARMS))
        self.assertEqual(a["L/S30"], dict(rows=6, stops={"no-new": 1, "attempts": 1, "line": 4}, stuck=0,
                                          cost=330., masters=11, attempts=15, master_s=22., s_per_det=22. / 330.,
                                          build_s=0.))
        self.assertEqual(a["L/X30"], dict(rows=6, stops={"no-new": 3, "line": 3}, stuck=3, cost=270., masters=6,
                                          attempts=6, master_s=12., s_per_det=12. / 270., build_s=0.))
        self.assertEqual(a["L/C70fe"], dict(rows=6, stops={"line": 6}, stuck=0, cost=420., masters=6, attempts=18,
                                            master_s=12., s_per_det=12. / 420., build_s=6.))

    def test_the_reads_time_and_memory(self):
        rows = rows_of()
        rows[2]["task_s"], rows[4]["peak_mb"] = 99., 700
        rows[5]["f300"]["1"]["status"] = "OPTIMAL"
        r = gate_of(rows=rows)["readings"]
        self.assertEqual(r["reads"], {"est": 72})
        self.assertEqual(r["time"], {"rows": 36, "task_s": 35 * 20. + 99., "task_s_max": 99., "plan_s": 36 * 7.,
                                     "peak_mb_max": 700, "f300_wall": 36 * 300.,
                                     "f300_status": {"FEASIBLE": 35, "OPTIMAL": 1}})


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
    """Heavy tasks (f5's) end at their lag + 1st ready(), the rest at the first; most_heavy is the most heavy tasks in
    flight."""
    def __init__(self, lag=0):
        self.sent, self.flight, self.terminated, self.lag, self.most_heavy, self.most = [], [], False, lag, 0, 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def apply_async(self, fn, args):
        if len(self.sent) >= 80:                                # 36 at most; a runaway queue fails, not hangs
            raise RuntimeError("runaway queue")
        self.sent.append(args[0])
        self.flight.append(args[0])
        self.most_heavy = max(self.most_heavy, sum(t[1] == F5 for t in self.flight))
        self.most = max(self.most, len(self.flight))
        return Done(fn, args, self, self.lag if args[0][1] == F5 else 0)

    def terminate(self):
        self.terminated = True


def task_row(t):
    _, c, a, s = t
    return guard_row(t) if t in X.GUARDS else row(c, a, s)


class Pool(unittest.TestCase):
    def run_pool(self, workers=X.WORKERS, limit_s=X.LIMIT_S, hurt=None, lag=0, max_heavy=X.MAX_HEAVY, source="rv"):
        self.infos, sleeps = [], []
        self.ref = ref_of()

        def sleep(s):                                           # a queue that never empties fails, not hangs
            sleeps.append(s)
            if len(sleeps) > 5000:
                raise RuntimeError("runaway loop")

        def task(t, info, source):
            self.infos.append((t, info, source))
            r = task_row(t)
            if hurt:
                hurt(r)
            return r
        self.pool = FakePool(lag)
        self.out = Path(tempfile.mkdtemp())
        q = {c: {"sha256": c} for c in CELLS}
        with mock.patch("builtins.print"), mock.patch.object(X.time, "sleep", sleep):
            return X.run_tasks(self.out, q, self.ref, workers=workers, limit_s=limit_s, source=source, task_fn=task,
                               pool=self.pool, poll=0., max_heavy=max_heavy)

    def test_the_pool_sends_the_queue_in_order_and_sorts_the_rows(self):
        rows = self.run_pool(workers=1)
        self.assertEqual(self.pool.sent, X.tasks())
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])
        self.assertEqual(X.check_rows(rows, self.ref)["rows"], 36)
        rows = self.run_pool()                                  # the heavy wait reorders the sends, not the rows
        self.assertNotEqual(self.pool.sent, X.tasks())
        self.assertEqual(sorted(self.pool.sent), sorted(X.tasks()))
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])
        rows = self.run_pool(lag=10, max_heavy=1)
        self.assertNotEqual(self.pool.sent, X.tasks())
        self.assertEqual(sorted(self.pool.sent), sorted(X.tasks()))
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])

    def test_a_task_gets_its_cells_q_and_the_source(self):
        self.run_pool()
        self.assertEqual(self.infos[0], (X.tasks()[0], {"sha256": F5}, "rv"))
        self.assertEqual({(t[1], i["sha256"]) for t, i, _s in self.infos}, {(t[1], t[1]) for t in X.tasks()})
        self.run_pool(source="ru")
        self.assertEqual({x[2] for x in self.infos}, {"ru"})

    def test_the_default_worker_is_this_drivers(self):
        seen = []

        class Pool1(FakePool):
            def apply_async(self, fn, args):
                seen.append(fn)
                return super().apply_async(lambda t, i, s: task_row(t), args)
        with mock.patch("builtins.print"), mock.patch.object(X.time, "sleep", lambda s: None):
            X.run_tasks(Path(tempfile.mkdtemp()), {c: {} for c in CELLS}, ref_of(), pool=Pool1(), poll=0.)
        self.assertEqual(set(seen), {X._task})

    def test_no_more_than_max_heavy_tasks_are_in_flight(self):
        self.run_pool(lag=10)
        self.assertEqual(self.pool.most_heavy, 2)
        self.run_pool(lag=10, max_heavy=1)
        self.assertEqual(self.pool.most_heavy, 1)
        with self.assertRaises(ValueError):
            self.run_pool(max_heavy=0)

    def test_no_more_than_the_workers_are_in_flight(self):
        for workers in (1, 3, 4):
            self.run_pool(lag=10, workers=workers, max_heavy=1)
            self.assertEqual(self.pool.most, workers)
        self.run_pool(lag=10, workers=7)
        self.assertEqual(self.pool.most, 7)

    def test_one_worker_keeps_the_same_rows(self):
        self.assertEqual(self.run_pool(workers=1), self.run_pool())

    def test_a_bad_row_stops_and_keeps_the_rows_so_far(self):
        t = X.tasks()[10]

        def hurt(r):
            if X.key(r) == t:
                r["valid"] = False
        with self.assertRaisesRegex(RuntimeError, "illegal"):
            self.run_pool(hurt=hurt, workers=1)
        self.assertTrue(self.pool.terminated)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual([X.key(x) for x in part], [X.key(t) for t in X.tasks()[:11]])

    def test_a_bad_guard_row_stops_first(self):
        def hurt(r):
            if X.key(r) == X.tasks()[0]:
                r["attempts"] = r["attempts"][::-1]
        with self.assertRaisesRegex(RuntimeError, "not RV's row"):
            self.run_pool(hurt=hurt)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), 1)

    def test_a_row_that_is_not_its_tasks_stops(self):
        def hurt(r):
            if X.key(r) == ("plan", F5, "L/C70", 2):
                r["seed"] = 1
        with self.assertRaisesRegex(RuntimeError, "not its task's"):
            self.run_pool(hurt=hurt)

    def test_a_worker_error_stops_and_keeps_the_rows_so_far(self):
        t = ("plan", F3, "L/S70", 2)

        def hurt(r):
            if X.key(r) == t:
                raise RuntimeError("worker")
        with self.assertRaisesRegex(RuntimeError, "worker"):
            self.run_pool(hurt=hurt, workers=1)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), X.tasks().index(t))

    def test_s3_counts_the_tasks_in_flight(self):
        with self.assertRaisesRegex(RuntimeError, "S3"):                      # the queue sent, f5's running
            self.run_pool(limit_s=-1., lag=10, workers=40, max_heavy=40)
        self.assertEqual(len(self.pool.sent), 36)

    def test_s3_is_the_limit(self):
        for now, stops in ((1.5, True), (.5, False)):
            calls = []

            def clock():
                calls.append(1)
                return 0. if len(calls) == 1 else now
            with mock.patch.object(X.time, "perf_counter", clock):
                if stops:
                    with self.assertRaisesRegex(RuntimeError, "S3"):
                        self.run_pool(limit_s=1., lag=10)
                else:
                    self.assertEqual(len(self.run_pool(limit_s=1., lag=10)), 36)

    def test_s3_stops_past_the_limit(self):
        with self.assertRaisesRegex(RuntimeError, "S3"):
            self.run_pool(limit_s=-1.)
        self.assertTrue((self.out / "rows.partial.json").exists())
        self.assertTrue(self.pool.terminated)


if __name__ == "__main__":
    unittest.main()
