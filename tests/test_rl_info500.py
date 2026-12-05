"""RX: the driver that splits the oracle's room at 500 runs into information and structure (scripts/rl_info500.py): its
constants, tasks, pins and preserve set, the planner wrapper, the worker's plan and ladder, the guards, and the gate's
rows and readings. The environment, the planners, the truth table and the finish are RJ's, RU's, RT's and RW's
(tests/test_rl_finish500.py, tests/test_rl_scale500.py and the ones they name)."""
from collections import Counter
from contextlib import contextmanager
import copy
import inspect
from pathlib import Path
import sys
import types
import unittest
import frozen
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import rl_info500 as X

S, E, C, F = X.S, X.E, X.C, X.F
CELLS = X.RV500
F1, F3, F5 = CELLS
RUNS = {c: 100 for c in CELLS}


# ---------------------------------------------------------------- rows
def rungs_of(routed, ladder=X.LADDER, status="FEASIBLE"):
    """routed maps a rung to its runs (an int gives every rung the same runs)."""
    if isinstance(routed, int):
        routed = {d: routed for d in ladder}
    return {str(d): dict(det=d, routed=routed[d], status="UNKNOWN" if d == X.BASE_DET else status,
                         solver_routed=routed[d], bound=None, wall=float(d), total_s=d + 5., legalized=0,
                         sol=list(range(routed[d]))) for d in ladder}


def plan(made=0, left=50, used=5, master=60, det=None, retry=None, status2=None):
    x = dict(made=made, left=left, master=master, used=used, master_status="FEASIBLE", master_s=2., status1="FEASIBLE",
             runs1=master, used1=used, status2=status2, used2=None, retry=retry)
    if det is not None:
        x.update(det=det, cost=det)
    return x


def path_of(arm):
    if arm.endswith("X30E"):
        return [plan(det=30.), plan(made=5, left=45, used=4, det=30.)]
    return [plan(), plan(made=5, left=45, used=4)]


def row(cell, arm, routed, attempts=(1, 2, 3), state=None):
    table, planner = arm.split("/")
    rungs = rungs_of(routed)
    state = rungs[str(X.BASE_DET)]["routed"] if state is None else state
    path = path_of(arm)
    r = dict(cell=cell, arm=arm, table=table, planner=planner, runs=RUNS[cell], budget=5, start=40,
             start_ids=[0, 1], attempts=list(attempts), accepted=list(attempts), refused=[],
             refusal_hist={X.FOUND: 0}, before_final_read=state, routed=rungs[str(X.BASE_DET)]["routed"],
             sol=list(rungs[str(X.BASE_DET)]["sol"]), valid=True, final_read=dict(status="UNKNOWN", legalized=0),
             kinds={"cable": len(attempts)}, path=path, cost=S.path_cost(planner, path), plan_s=7., absent=4,
             absent_tried=0, state_runs=state, visible_n=900, rungs=rungs, same_f3=True, task_s=20., peak_mb=100)
    if table == "TA":
        r.update(lookups={"truth": 50, "fail": 20, "free": 30}, agree_pairs=40, agree_bad=0)
    return r


L6 = {"L/base": 60, "L/X30": 55, "L/X30H": 62, "L/X30E": 64, "L/X100": 63, "L/X": 65, "OC": 70}
STRUCT = {"TA/X100": 64, "TA/X30E": 64}
INFO = {"TA/X100": 66, "TA/X30E": 70}
BOTH = {"TA/X100": 66, "TA/X30E": 67}


def val(v, c):
    return v[c] if isinstance(v, dict) else v


def rw_rows(l6=L6):
    return [dict(cell=c, arm=a, runs=RUNS[c], rungs=rungs_of(val(l6[a], c))) for c in CELLS for a in X.L_ARMS + ("OC",)]


def rv_rows():
    out = []
    for c in CELLS:
        out.append(dict(cell=c, arm="L/base", start_ids=[0, 1], attempts=[9], sol=[0, 1], routed=2))
    for a in X.L_PAIR:
        out.append(dict(cell=X.GUARD_CELL, arm=a, start_ids=[0, 1], attempts=[1, 2, 3],
                        sol=list(range(L6[a])), routed=L6[a]))
    return out


def rows_of(ta, l6=L6):
    out = [row(X.GUARD_CELL, a, l6[a]) for a in X.L_PAIR]
    out += [row(c, a, val(ta[a], c)) for c in CELLS for a in X.TA_ARMS]
    return out


def ceils(all_star=90):
    return {c: dict(ALL=all_star, ALL_status="FEASIBLE") for c in CELLS}


def rv_gate():
    costs = {"L/base": 10, "L/X30": 5, "L/X30H": 40, "L/X30E": 50, "L/X100": 60, "L/X": 100}
    return {"cell_costs": {c: dict(costs) for c in CELLS}}


# ---------------------------------------------------------------- driver
class Driver(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(X.PLANNERS, ("X100", "X30E"))
        self.assertEqual(X.TA_ARMS, ("TA/X100", "TA/X30E"))
        self.assertEqual(X.L_PAIR, ("L/X100", "L/X30E"))
        self.assertEqual(X.L_ARMS, ("L/base", "L/X30", "L/X30H", "L/X30E", "L/X100", "L/X"))
        self.assertEqual((X.LADDER, X.BASE_DET, X.PRIMARY), ((3, 10, 30, 100, 300), 3, 300))
        self.assertEqual((X.ARM_WORKERS, X.ARMS_LIMIT_S, X.TH), (4, 16 * 3600, .01))
        self.assertEqual(X.GUARD_CELL, "f1-n500-s9")
        self.assertEqual(X.CELLS, ("f3-n500-s9", "f5-n500-s9", "f1-n500-s9"))
        self.assertEqual(X.RV500, ("f1-n500-s9", "f3-n500-s9", "f5-n500-s9"))
        self.assertEqual((X.RV_OUT, X.RW_OUT, X.RT_OUT), (ROOT / "build/rv-scale500", ROOT / "build/rw-finish500",
                                                         ROOT / "build/rt-omplan-1120"))
        self.assertEqual(X.ENVS, {"rv": S.env_of, "ru": S.RS.env_of})
        self.assertEqual(X.Q_DIRS, {"rv": X.RV_OUT, "ru": X.RT_OUT})
        self.assertEqual(X.FOUND, "U1_ABSENT_OR_DUP")
        self.assertEqual(X.STATUSES, ("OPTIMAL", "FEASIBLE", "UNKNOWN"))

    def test_the_planners_are_rus(self):
        self.assertEqual(C.ARMS["X100"], dict(det=100., cap=True, det2=30., rule=None))
        self.assertEqual(C.ARMS["X30E"], dict(det=30., cap=True, det2=30., rule="E"))
        self.assertEqual(inspect.signature(E.Environment.__init__).parameters["final_det"].default, X.BASE_DET)

    def test_diffs(self):
        self.assertEqual(X.DIFFS["I"], ("T2", "L2"))
        self.assertEqual(X.DIFFS["S"], ("OC", "T2"))
        self.assertEqual(X.DIFFS["R2"], ("OC", "L2"))
        self.assertEqual(X.DIFFS["I_X100"], ("TA/X100", "L/X100"))
        self.assertEqual(X.DIFFS["S_X30E"], ("OC", "TA/X30E"))
        self.assertEqual(X.DIFFS["Rr"], ("OC", "Best6"))

    def test_tasks_cover_every_row_once_guards_in_the_first_wave(self):
        ts = X.tasks()
        self.assertEqual(len(ts), 8)
        self.assertEqual(len(set(ts)), 8)
        self.assertEqual(ts[:4], [(F3, "TA/X100"), (F3, "TA/X30E"), (F1, "L/X100"), (F1, "L/X30E")])
        self.assertEqual(ts[4:], [(F5, "TA/X100"), (F5, "TA/X30E"), (F1, "TA/X100"), (F1, "TA/X30E")])

    @frozen.needs("m0b")
    def test_pins_hold_rvs_and_rws_outputs_and_both_drivers(self):
        names = [X.rel(p) for p in X.pin_paths()]
        for p in S.pin_paths():
            self.assertIn(X.rel(p), names)
        for n in ("rows.json", "rows.oracle.json", "visible.json", "ceiling.json", "gate.json", "run.json", "q.json",
                  "q/f1-n500-s9.npz", "q/f3-n500-s9.npz", "q/f5-n500-s9.npz"):
            self.assertIn(f"build/rv-scale500/{n}", names)
        for n in ("finish.json", "gate.json", "run.json", "inputs.json"):
            self.assertIn(f"build/rw-finish500/{n}", names)
        for n in ("scripts/rl_info500.py", "scripts/rl_finish500.py", "scripts/rl_scale500.py"):
            self.assertIn(n, names)
        self.assertEqual(len(names), len(set(names)))

    def test_preserve_holds_rws_set_and_rws_output(self):
        self.assertTrue(set(F.PRESERVE) < set(X.PRESERVE))
        self.assertIn(ROOT / "build/rw-finish500", X.PRESERVE)
        self.assertIn(ROOT / "build/rv-scale500", X.PRESERVE)
        self.assertNotIn(ROOT / "build/as1", X.PRESERVE)


# ---------------------------------------------------------------- the planner wrapper
class FakeKnown:
    def __init__(self, env, meta, qtab):
        self.state, self.qtab = "end", qtab
        self.X = [1, 2, 3, 4]
        self.run_of = {1: "a", 2: "a", 3: "b", 4: "b"}
        self.extras_of = {"a": [2], "b": []}


class PlanRun(unittest.TestCase):
    def setUp(self):
        self.calls = []
        env = types.SimpleNamespace(budget=7)
        self.env = env

        def gx(k, L_, tau, det, sdet, cap, det2, path=None):
            self.calls.append(("x", list(k.X), dict(k.extras_of), L_, tau, det, sdet, cap, det2))
            path.append("p")

        def gr(k, L_, tau, det, sdet, cap, det2, rule, path=None):
            self.calls.append(("r", list(k.X), dict(k.extras_of), L_, tau, det, sdet, cap, det2, rule))
            path.append("q")
            raise C.E.BudgetDone()

        for target, name, new in ((C.E, "Known", FakeKnown), (X.P, "gen_om_x", gx), (C, "gen_om_r", gr)):
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)

    def test_x100_runs_gen_om_x_with_rus_arguments(self):
        st, path = X.plan_run(self.env, None, "Q", "X100")
        self.assertEqual((st, path), ("end", ["p"]))
        self.assertEqual(self.calls, [("x", [1, 2, 3, 4], {"a": [2], "b": []}, 7, C.TAU, 100., C.SDET, True, 30.)])

    def test_x30e_runs_gen_om_r_and_the_budget_ends_it(self):
        st, path = X.plan_run(self.env, None, "Q", "X30E")
        self.assertEqual((st, path), ("end", ["q"]))
        self.assertEqual(self.calls, [("r", [1, 2, 3, 4], {"a": [2], "b": []}, 7, C.TAU, 30., C.SDET, True, 30., "E")])

    def test_drop_leaves_the_slots_out_of_the_master_and_its_extras(self):
        X.plan_run(self.env, None, "Q", "X100", drop=(2, 3, 9))
        self.assertEqual(self.calls[0][1], [1, 4])
        self.assertEqual(self.calls[0][2], {"a": [], "b": []})


# ---------------------------------------------------------------- worker
class St:
    def __init__(self, attempted=(), sol=(0, 1)):
        self.attempted, self.accepted, self.refused, self.sol = tuple(attempted), tuple(attempted), (), tuple(sol)


class FakeEnv:
    """A cell whose finish at det d routes the state's runs + d // 10."""
    def __init__(self, cell, start_det=3.):
        self.cell, self.final_det, self.budget = cell, start_det, 5
        self.initial = St()
        self.dc = types.SimpleNamespace(runs=list(range(9)), keys=list(range(20)), K={c: c for c in range(20)})
        self.slots = list(range(20))
        self.seen = []
        self.work = Counter()

    def visible(self, st):
        return set(st.sol)

    def finish(self, st):
        self.seen.append(self.final_det)
        extra = int(self.final_det) // 10
        fin = St(st.attempted, st.sol + tuple(100 + i for i in range(extra)))
        return fin, dict(status="UNKNOWN" if extra == 0 else "FEASIBLE", routed=len(fin.sol) if extra else 0,
                         bound=None, wall=self.final_det, legalized=0, total_s=self.final_det + 1)


class Truth:
    def __init__(self, env, learned):
        self.learned = learned
        self.n = Counter(truth=5, fail=2, free=3)


class Worker(unittest.TestCase):
    def setUp(self):
        self.envs, self.plans, self.reads = [], [], []
        old = dict(X.ENVS)
        self.addCleanup(lambda: (X.ENVS.clear(), X.ENVS.update(old)))

        def make(cell):
            e = FakeEnv(cell)
            self.envs.append(e)
            return e
        X.ENVS["fake"] = make
        X.Q_DIRS["fake"] = Path("qdir")
        self.addCleanup(lambda: X.Q_DIRS.pop("fake", None))

        def fake_plan(env, meta, qtab, planner, drop=()):
            self.plans.append((qtab, planner, tuple(drop)))
            return St((5, 6), (0, 1, 5, 6)), [plan(det=30.) if planner == "X30E" else plan()]

        def read_q(path, digest):
            self.reads.append((path, digest))
            return "LTAB"
        fake_o = types.SimpleNamespace(absent=lambda env: [7, 8], Truth=Truth, truth_agrees=lambda env, st, t: (12, 0))
        fake_e = types.SimpleNamespace(D=types.SimpleNamespace(N3=types.SimpleNamespace(Meta=lambda dc: "meta")))
        for name, new in (("plan_run", fake_plan), ("O", fake_o), ("E", fake_e),
                          ("T", types.SimpleNamespace(read_q=read_q)),
                          ("V", types.SimpleNamespace(kind_name=lambda bits: f"k{bits % 2}"))):
            p = mock.patch.object(X, name, new)
            p.start()
            self.addCleanup(p.stop)

    def test_a_ta_row_reads_the_truth_and_drops_the_absent_slots(self):
        r = X._arm_body(("c", "TA/X100"), None, source="fake")
        qtab, planner, drop = self.plans[0]
        self.assertIsInstance(qtab, Truth)
        self.assertIsInstance(qtab.learned, X.P.NoLearned)
        self.assertEqual((planner, drop), ("X100", (7, 8)))
        self.assertEqual(self.reads, [])
        self.assertEqual((r["table"], r["planner"], r["arm"]), ("TA", "X100", "TA/X100"))
        self.assertEqual(r["lookups"], {"truth": 5, "fail": 2, "free": 3})
        self.assertEqual((r["agree_pairs"], r["agree_bad"]), (12, 0))
        self.assertEqual((r["absent"], r["absent_tried"]), (2, 0))
        self.assertEqual(r["kinds"], {"k1": 1, "k0": 1})

    def test_an_l_row_reads_rvs_q_table_and_drops_nothing(self):
        r = X._arm_body(("c", "L/X30E"), {"sha256": "abc"}, source="fake")
        self.assertEqual(self.reads, [(Path("qdir") / "q" / "c.npz", "abc")])
        self.assertEqual(self.plans[0], ("LTAB", "X30E", ()))
        self.assertNotIn("lookups", r)
        self.assertEqual(r["cost"], 30.)

    def test_every_rung_finishes_the_same_state_after_the_runs_own_finish(self):
        r = X._arm_body(("c", "TA/X30E"), None, source="fake")
        self.assertEqual(self.envs[0].seen, [3., 3., 10., 30., 100., 300.])
        self.assertEqual(self.envs[0].final_det, 3.)
        self.assertEqual({k: y["routed"] for k, y in r["rungs"].items()},
                         {"3": 4, "10": 5, "30": 7, "100": 14, "300": 34})
        self.assertEqual(r["rungs"]["300"]["sol"], [0, 1, 5, 6] + list(range(100, 130)))
        self.assertTrue(r["same_f3"])
        self.assertEqual((r["routed"], r["state_runs"], r["visible_n"]), (4, 4, 4))
        self.assertEqual((r["attempts"], r["sol"]), ([5, 6], [0, 1, 5, 6]))
        self.assertEqual((r["runs"], r["budget"], r["start"]), (9, 5, 2))

    def test_a_det_3_rung_with_another_solution_is_not_the_runs_finish(self):
        def make(cell):
            e = FakeEnv(cell)
            calls = []
            base = e.finish

            def finish(st):
                fin, info = base(st)
                calls.append(1)
                if len(calls) == 2:
                    fin = St(fin.attempted, fin.sol[:-1] + (99,))
                return fin, info
            e.finish = finish
            return e
        X.ENVS["fake"] = make
        r = X._arm_body(("c", "TA/X100"), None, source="fake")
        self.assertEqual(r["rungs"]["3"]["routed"], r["routed"])
        self.assertFalse(r["same_f3"])

    def test_an_attempted_absent_slot_is_counted(self):
        def plan_absent(env, meta, qtab, planner, drop=()):
            return St((5, 7), (0, 1, 5)), [plan()]
        with mock.patch.object(X, "plan_run", plan_absent):
            r = X._arm_body(("c", "TA/X100"), None, source="fake")
        self.assertEqual(r["absent_tried"], 1)

    def test_an_environment_whose_finish_is_not_det_3_stops(self):
        X.ENVS["fake"] = lambda cell: FakeEnv(cell, start_det=10.)
        with self.assertRaises(RuntimeError):
            X._arm_body(("c", "TA/X100"), None, source="fake")

    def test_an_unknown_table_stops(self):
        with self.assertRaises(RuntimeError):
            X._arm_body(("c", "Z/X100"), None, source="fake")

    def test_the_wrapper_turns_a_worker_exit_into_an_error(self):
        def die(cell):
            raise SystemExit(3)
        X.ENVS["fake"] = die
        with self.assertRaises(RuntimeError):
            X._arm(("c", "TA/X100"), None, source="fake")


# ---------------------------------------------------------------- guards
class Guards(unittest.TestCase):
    def good(self):
        return rows_of(STRUCT)

    def check(self, rows):
        return X.check_arms(rows, rv_rows(), rw_rows())

    def test_a_good_stage_passes_and_counts(self):
        n = self.check(self.good())
        self.assertEqual(n, {"mechanical": 8, "start": 8, "capped_plans": 16, "second_stage": 0, "same_f3": 8,
                             "finishes": 40, "monotone": 8, "truth_pairs": 240, "ta": 6, "same_rv": 2, "same_rw": 2,
                             "rows": 8})

    def test_a_missing_or_repeated_row_stops(self):
        with self.assertRaises(RuntimeError):
            self.check(self.good()[1:])
        with self.assertRaises(RuntimeError):
            self.check(self.good() + self.good()[:1])

    def test_an_illegal_or_over_budget_row_stops(self):
        for hurt in (lambda r: r.update(valid=False), lambda r: r.update(attempts=[1, 2, 3, 4, 5, 6]),
                     lambda r: r.update(attempts=[1, 1]), lambda r: r["final_read"].update(legalized=1)):
            rows = self.good()
            hurt(rows[3])
            with self.assertRaises(RuntimeError):
                self.check(rows)

    def test_another_start_or_refusal_stops(self):
        rows = self.good()
        rows[4]["start_ids"] = [0, 2]
        with self.assertRaises(RuntimeError):
            self.check(rows)
        rows = self.good()
        rows[4]["refusal_hist"] = {"OTHER": 1}
        with self.assertRaises(RuntimeError):
            self.check(rows)

    def test_a_capped_plan_over_the_budget_left_stops_but_a_relaxed_stage_is_free(self):
        rows = self.good()
        rows[5]["path"][1]["used"] = 46
        with self.assertRaises(RuntimeError):
            self.check(rows)
        rows = self.good()
        rows[5]["path"].append(plan(made=9, left=3, used=8, retry=C.RELAX))
        rows[5]["cost"] = S.path_cost(rows[5]["planner"], rows[5]["path"])
        self.assertEqual(self.check(rows)["capped_plans"], 16)

    def test_a_second_stage_below_its_first_stops(self):
        rows = self.good()
        rows[6]["path"][0].update(status2="FEASIBLE", used2=3, master=59, runs1=60)
        rows[6]["cost"] = S.path_cost(rows[6]["planner"], rows[6]["path"])
        with self.assertRaises(RuntimeError):
            self.check(rows)
        rows[6]["path"][0].update(master=60)
        self.assertEqual(self.check(rows)["second_stage"], 1)

    def test_a_cost_that_is_not_the_calls_stops(self):
        rows = self.good()
        rows[2]["cost"] += 1
        with self.assertRaises(RuntimeError):
            self.check(rows)

    def test_the_ladders_det_3_must_be_the_rows_own_finish(self):
        rows = self.good()
        rows[2]["same_f3"] = False
        with self.assertRaises(RuntimeError):
            self.check(rows)

    def test_a_missing_illegal_or_low_rung_stops(self):
        for hurt in (lambda r: r["rungs"].pop("100"), lambda r: r["rungs"]["30"].update(legalized=1),
                     lambda r: r["rungs"]["30"].update(status="MODEL_INVALID"),
                     lambda r: r["rungs"]["300"].update(routed=r["state_runs"] - 1)):
            rows = self.good()
            hurt(rows[7])
            with self.assertRaises(RuntimeError):
                self.check(rows)

    def test_a_non_monotone_row_is_counted_not_stopped(self):
        rows = self.good()
        rows[3]["rungs"]["100"]["routed"] = rows[3]["rungs"]["300"]["routed"] + 1
        self.assertEqual(self.check(rows)["monotone"], 7)

    def test_a_ta_row_that_tried_an_absent_slot_or_asked_the_learned_table_stops(self):
        for hurt in (lambda r: r.update(absent_tried=1), lambda r: r.update(refused=[4]),
                     lambda r: r.update(agree_bad=1), lambda r: r.update(agree_pairs=0),
                     lambda r: r.update(lookups={"truth": 0}), lambda r: r["lookups"].update(learned=1)):
            rows = self.good()
            hurt(rows[2])
            self.assertEqual(rows[2]["table"], "TA")
            with self.assertRaises(RuntimeError):
                self.check(rows)

    def test_a_guard_row_must_be_rvs_row_and_rws_ladder(self):
        for hurt in (lambda r: r.update(attempts=[1, 3, 2]), lambda r: r.update(sol=r["sol"][:-1]),
                     lambda r: r.update(routed=r["routed"] + 1),
                     lambda r: r["rungs"]["300"].update(sol=list(range(1, 64))),
                     lambda r: r["rungs"]["30"].update(routed=r["rungs"]["30"]["routed"] + 1)):
            rows = self.good()
            hurt(rows[0])
            self.assertEqual(rows[0]["table"], "L")
            with self.assertRaises(RuntimeError):
                self.check(rows)

    def test_a_guard_ladder_with_another_rung_set_than_rws_stops(self):
        rws = rw_rows()
        for r in rws:
            r["rungs"].pop("10")
        with self.assertRaises(RuntimeError):
            X.check_arms(self.good(), rv_rows(), rws)

    def test_x30es_escalated_first_plan_must_be_x100s_first_plan(self):
        rows = self.good()
        x30e = next(r for r in rows if r["cell"] == F3 and r["arm"] == "TA/X30E")
        x100 = next(r for r in rows if r["cell"] == F3 and r["arm"] == "TA/X100")
        x30e["path"].insert(1, dict(x100["path"][0], det=100., cost=100., retry="E"))
        x30e["cost"] = S.path_cost("X30E", x30e["path"])
        self.assertEqual(self.check(rows)["escalated_first"], 1)
        x30e["path"][1]["master"] += 1
        with self.assertRaises(RuntimeError):
            self.check(rows)

    def test_mechanical(self):
        self.assertEqual(X.mechanical(self.good()), dict.fromkeys(
            ("every_row", "legal_budget_no_repeat", "same_f3", "legal", "at_least_state", "truth_only"), True))
        for key, hurt in (("every_row", lambda r: r.pop()), ("legal_budget_no_repeat", lambda r: r[0].update(valid=False)),
                          ("same_f3", lambda r: r[0].update(same_f3=False)),
                          ("legal", lambda r: r[0]["rungs"]["10"].update(legalized=2)),
                          ("at_least_state", lambda r: r[0]["rungs"]["10"].update(routed=0)),
                          ("truth_only", lambda r: r[3].update(absent_tried=2)),
                          ("truth_only", lambda r: r[3].update(refused=[1])),
                          ("truth_only", lambda r: r[3].update(agree_bad=1)),
                          ("truth_only", lambda r: r[3]["lookups"].update(learned=1))):
            rows = self.good()
            hurt(rows)
            m = X.mechanical(rows)
            self.assertFalse(m[key], key)
            self.assertEqual(sum(not x for x in m.values()), 1, key)


# ---------------------------------------------------------------- gate
class Gate(unittest.TestCase):
    def run_gate(self, ta, l6=L6, all_star=90):
        return X.gate(rows_of(ta, l6), rw_rows(l6), ceils(all_star), rv_gate())

    def test_values_and_the_per_cell_bests(self):
        by = X.values(rows_of(INFO), rw_rows(), ceils(), 300)
        self.assertEqual({k: by[(F1, k)] for k in ("Best6", "L2", "T2", "Best8", "OC", "ALL*")},
                         {"Best6": 65, "L2": 64, "T2": 70, "Best8": 70, "OC": 70, "ALL*": 90})
        by = X.values(rows_of(STRUCT), rw_rows(), ceils(), 300)
        self.assertEqual((by[(F3, "T2")], by[(F3, "Best8")]), (64, 65))

    def test_structure(self):
        g = self.run_gate(STRUCT)
        self.assertEqual(g["decision"], "structure")
        d = g["sets"]["RV500"]["diffs"]
        self.assertEqual((d["I"]["sum"], d["S"]["sum"], d["R2"]["sum"], d["Rr"]["sum"]), (0, 18, 18, 15))
        self.assertEqual(g["checks"], {"info": False, "structure": True})

    def test_info(self):
        g = self.run_gate(INFO)
        self.assertEqual(g["decision"], "info")
        d = g["sets"]["RV500"]["diffs"]
        self.assertEqual((d["I"]["sum"], d["S"]["sum"], d["I"]["cells"]), (18, 0, [6, 6, 6]))
        self.assertEqual((d["I_X100"]["sum"], d["I_X30E"]["sum"], d["S_X100"]["sum"]), (9, 18, 12))
        self.assertEqual((d["T2-Best6"]["sum"], d["OC-Best8"]["sum"], d["ALL*-T2"]["sum"]), (15, 0, 60))

    def test_both(self):
        g = self.run_gate(BOTH)
        self.assertEqual(g["decision"], "both")
        d = g["sets"]["RV500"]["diffs"]
        self.assertEqual((d["I"]["sum"], d["S"]["sum"]), (9, 9))

    def test_thin_and_the_one_percent(self):
        l6 = dict(L6, OC={F1: 65, F3: 64, F5: 65})
        g = self.run_gate(STRUCT, l6)
        self.assertEqual(g["sets"]["RV500"]["diffs"]["S"]["sum"], 2)
        self.assertEqual(g["decision"], "thin")
        l6 = dict(L6, OC={F1: 65, F3: 65, F5: 65})
        self.assertEqual(self.run_gate(STRUCT, l6)["decision"], "structure")
        ta = dict(STRUCT, **{"TA/X30E": {F1: 65, F3: 64, F5: 64}})
        g = self.run_gate(ta, l6)
        self.assertEqual((g["sets"]["RV500"]["diffs"]["I"]["sum"], g["decision"]), (1, "thin"))
        ta = dict(STRUCT, **{"TA/X30E": {F1: 65, F3: 65, F5: 65}})
        self.assertEqual(self.run_gate(ta, dict(L6, OC=65))["decision"], "info")

    def test_info_needs_a_lower_bound_above_zero(self):
        ta = {a: {F1: 73, F3: 62, F5: 62} for a in X.TA_ARMS}
        g = self.run_gate(ta)
        d = g["sets"]["RV500"]["diffs"]["I"]
        self.assertEqual(d["cells"], [9, -2, -2])
        self.assertGreaterEqual(d["rel"], .01)
        self.assertLessEqual(d["lower"], 0)
        self.assertFalse(g["checks"]["info"])
        self.assertEqual(g["decision"], "structure")

    def test_structure_needs_a_lower_bound_above_zero(self):
        l6 = dict(L6, OC={F1: 75, F3: 62, F5: 62})
        g = self.run_gate(STRUCT, l6)
        d = g["sets"]["RV500"]["diffs"]["S"]
        self.assertEqual(d["cells"], [11, -2, -2])
        self.assertGreaterEqual(d["rel"], .01)
        self.assertLessEqual(d["lower"], 0)
        self.assertEqual(g["decision"], "thin")

    def test_the_decision_is_the_primary_rungs_and_every_rung_is_read(self):
        rows = rows_of(STRUCT)
        for r in rows:
            if r["table"] == "TA":
                r["rungs"]["3"]["routed"] = r["rungs"]["10"]["routed"] = 70
        g = X.gate(rows, rw_rows(), ceils(), rv_gate())
        self.assertEqual(g["rungs"]["10"]["decision"], "info")
        self.assertEqual(g["decision"], "structure")
        self.assertEqual(g["checks"], {"info": False, "structure": True})
        self.assertEqual(g["primary"], 300)
        self.assertEqual(set(g["rungs"]), {"3", "10", "30", "100", "300"})
        self.assertEqual(g["readings"]["decisions"], {"3": "info", "10": "info", "30": "structure",
                                                      "100": "structure", "300": "structure"})

    def test_the_l_arms_and_oc_are_rws_rows_not_the_guard_rows(self):
        rows = rows_of(STRUCT)
        for r in rows:
            if r["table"] == "L":
                r["rungs"]["300"]["routed"] = 99
        g = X.gate(rows, rw_rows(), ceils(), rv_gate())
        self.assertEqual(g["cells"][F1]["L/X100"], 63)
        self.assertEqual(g["sets"]["RV500"]["sums"]["L2"], 192)

    def test_rws_rows_are_read_on_each_rung(self):
        l6 = {a: {d: v - (300 - d) // 30 for d in X.LADDER} for a, v in L6.items()}
        rws = [dict(cell=c, arm=a, runs=RUNS[c], rungs=rungs_of(l6[a])) for c in CELLS for a in X.L_ARMS + ("OC",)]
        g = X.gate(rows_of(STRUCT), rws, ceils(), rv_gate())
        self.assertEqual(g["rungs"]["300"]["sums"]["OC"], 210)
        self.assertEqual(g["rungs"]["3"]["sums"]["OC"], 3 * (70 - 9))
        self.assertEqual(g["rungs"]["100"]["sums"]["L2"], 3 * (64 - 6))

    def test_sums_and_columns(self):
        g = self.run_gate(STRUCT)
        s = g["sets"]["RV500"]["sums"]
        self.assertEqual((s["OC"], s["Best6"], s["L2"], s["T2"], s["Best8"], s["ALL*"]), (210, 195, 192, 192, 195, 270))
        self.assertEqual(g["sets"]["RV500"]["runs"], 300)
        self.assertEqual(set(g["cells"][F1]), set(X.COLS))

    def test_rung_readings(self):
        ta = dict(STRUCT, **{"TA/X30E": {F1: 71, F3: 70, F5: 91}})
        g = self.run_gate(ta)
        rd = g["rungs"]["300"]["readings"]
        self.assertEqual(rd["above_oc"], [[F1, "TA/X30E"], [F5, "TA/X30E"]])
        self.assertEqual(rd["above_all"], [[F5, "TA/X30E"]])
        self.assertEqual(rd["t2_from"], {c: ["TA/X30E"] for c in CELLS})
        self.assertEqual(rd["l2_from"], {c: ["L/X30E"] for c in CELLS})
        self.assertEqual(rd["best8_from"][F3], ["TA/X30E"])
        g = self.run_gate(STRUCT)
        self.assertEqual(g["rungs"]["300"]["readings"]["t2_from"][F3], ["TA/X100", "TA/X30E"])
        self.assertEqual(g["rungs"]["300"]["readings"]["best8_from"][F3], ["L/X"])
        self.assertEqual(rd["status"], {"FEASIBLE": 6})
        self.assertEqual(g["rungs"]["3"]["readings"]["status"], {"UNKNOWN": 6})
        self.assertEqual((rd["wall_s"], rd["wall_max"]), (1800., 300.))

    def test_readings(self):
        rows = rows_of(STRUCT)
        rows[3]["rungs"]["30"]["routed"] = 99
        for i, d in enumerate(X.LADDER):
            rows[4]["rungs"][str(d)]["routed"] = 60 + i
        g = X.gate(rows, rw_rows(), ceils(), rv_gate())
        r = g["readings"]
        self.assertEqual(r["not_monotone"], [[rows[3]["cell"], rows[3]["arm"]]])
        m = r["master"]["TA/X30E"]
        self.assertEqual((m["cost"], m["cost_L"], m["calls"], m["attempts"], m["unspent"]), (180., 150, 6, 9, 6))
        self.assertEqual(m["lookups"], {"truth": 150, "fail": 60, "free": 90})
        self.assertEqual((m["truth_pairs"], m["stopped_left"], m["status"]), (120, 3, {"FEASIBLE": 6}))
        self.assertEqual(r["master"]["TA/X100"]["cost_L"], 180)
        self.assertEqual(r["absent"], {c: 4 for c in CELLS})
        self.assertEqual(len(r["sizes"]), 8)


if __name__ == "__main__":
    unittest.main()
