"""RY: the driver of the planning policy's first gate at 500 runs (scripts/rl_policy500.py): its constants, folds, tasks,
pins and preserve set, the worker's plan and two finishes, the guards, the ES step per fold, the pick, the pool's
queue, and the gate's rows and readings. The policy is rl/gen_pprice.py's (tests/test_gen_pprice.py); the
environment, X100 and the finish are RJ's, RU's and RW's (tests/test_rl_info500.py and the ones it names)."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
import frozen
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import rl_policy500 as X

S, E, F, Y = X.S, X.E, X.F, X.Y
C = Y.C
CELLS = X.RV500
F1, F3, F5 = CELLS
RUNS = {c: 100 for c in CELLS}
L6 = {"L/base": 60, "L/X30": 55, "L/X30H": 62, "L/X30E": 64, "L/X100": 63, "L/X": 65, "OC": 70}


# ---------------------------------------------------------------- rows
def rungs_of(f3, f300):
    return {str(d): dict(det=d, routed=v, status="UNKNOWN" if d == X.BASE_DET else "FEASIBLE", solver_routed=v,
                         bound=None, wall=float(d), total_s=d + 5., legalized=0, sol=list(range(v)))
            for d, v in ((X.BASE_DET, f3), (X.PRIMARY, f300))}


def plan(made=0, left=50, used=5, master=60, status2=None):
    return dict(made=made, left=left, master=master, used=used, master_status="FEASIBLE", master_s=2.,
                status1="FEASIBLE", runs1=master, used1=used, status2=status2, used2=None, unmade=40, clamped=1,
                term=.5, feat_s=.25, raw={})


def row(cell, name, f300, f3=None, theta=None, attempts=(1, 2, 3)):
    f3 = f300 - 2 if f3 is None else f3
    rungs = rungs_of(f3, f300)
    path = [plan(), plan(made=5, left=45, used=4)]
    theta = Y.theta_of(name) if theta is None else theta
    return dict(type="policy", cell=cell, name=name, theta=[float(v) for v in theta], runs=RUNS[cell], budget=5,
                start=40, start_ids=[0, 1], attempts=list(attempts), accepted=list(attempts), refused=[],
                refusal_hist={X.FOUND: 0}, before_final_read=f3, routed=f3, sol=list(range(f3)), valid=True,
                final_read=dict(status="UNKNOWN", legalized=0), kinds={"cable": len(attempts)}, path=path,
                cost=Y.cost(path), plan_s=7., state_runs=f3, visible_n=900, rungs=rungs, task_s=20., peak_mb=100)


def rw_rows(l6=L6):
    return [dict(cell=c, arm=a, runs=RUNS[c], rungs=rungs_of(l6[a] - 2, l6[a])) for c in CELLS for a in X.L_ARMS + ("OC",)]


def rv_rows():
    out = [dict(cell=c, arm="L/base", start_ids=[0, 1], attempts=[9], sol=[0, 1], routed=2) for c in CELLS]
    out += [dict(cell=c, arm=X.SKELETON, start_ids=[0, 1], attempts=[1, 2, 3] if c == X.GUARD_CELL else [2, 3, 9],
                 sol=list(range(L6[X.SKELETON] - 2)), routed=L6[X.SKELETON] - 2) for c in CELLS]
    return out


def oc_rows():
    return [dict(cell=c, attempts=[3, 4, 5]) for c in CELLS]


def ceils(all_star=90):
    return {c: dict(ALL=all_star, ALL_status="FEASIBLE") for c in CELLS}


def value(table, cell, name):
    v = table.get(name, table.get("*", L6[X.SKELETON]))
    return v[cell] if isinstance(v, dict) else v


def rows_of(table, plan_=None):
    """A's 49 rows (t0 on the guard cell) and B's rows of plan_ (es_plan of A's values when None)."""
    rows = [row(X.GUARD_CELL, Y.ZERO, L6[X.SKELETON])]
    rows += [row(c, n, value(table, c, n), attempts=(1, 2, 3, 69)) for c in CELLS for n in Y.SAMPLES]
    plan_ = X.es_plan(X.value_table(rows, rw_rows())) if plan_ is None else plan_
    for x in plan_.values():
        if x["run"]:
            rows += [row(c, x["name"], value(table, c, "es"), theta=x["theta"]) for c in CELLS]
    return rows, plan_


FLAT = {}                                                       # every policy is L/X100
POLICY = {"p1": 68, "es": 67}                                   # one direction lifts every cell by 5
LIFTS = {"p1": 65, "es": 64}                                    # by 2: over X100, level with Best6
OVERFIT = {"p1": {F1: 58, F3: 70, F5: 70}, "es": 63}            # fold f1 picks p1 on f3 and f5 and loses on f1


# ---------------------------------------------------------------- driver
class Driver(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(X.CELLS, ("f3-n500-s9", "f5-n500-s9", "f1-n500-s9"))
        self.assertEqual(X.RV500, ("f1-n500-s9", "f3-n500-s9", "f5-n500-s9"))
        self.assertEqual((X.GUARD_CELL, X.SKELETON), ("f1-n500-s9", "L/X100"))
        self.assertEqual(X.L_ARMS, ("L/base", "L/X30", "L/X30H", "L/X30E", "L/X100", "L/X"))
        self.assertEqual((X.BASE_DET, X.PRIMARY, X.ARM_WORKERS, X.LIMIT_S, X.TH), (3, 300, 4, 30 * 3600, .01))
        self.assertEqual(X.FOUND, "U1_ABSENT_OR_DUP")
        self.assertEqual(X.STATUSES, ("OPTIMAL", "FEASIBLE", "UNKNOWN"))
        self.assertEqual((X.RV_OUT, X.RW_OUT, X.RX_OUT), (ROOT / "build/rv-scale500", ROOT / "build/rw-finish500",
                                                         ROOT / "build/rx-info500"))
        self.assertEqual(X.ENVS, {"rv": S.env_of, "ru": S.RS.env_of})
        self.assertEqual(X.Q_DIRS, {"rv": X.RV_OUT, "ru": X.RT_OUT})

    def test_diffs(self):
        self.assertEqual(X.DIFFS, {"D": ("P", "Best6"), "Dx": ("P", "L/X100"), "Ceil": ("Ceil", "Best6"),
                                   "OC-P": ("OC", "P"), "Ceil-X": ("Ceil", "L/X100")})

    def test_the_policy_is_x100s(self):
        self.assertEqual(Y.SPEC, C.ARMS["X100"])
        self.assertEqual(Y.SPEC, dict(det=100., cap=True, det2=30., rule=None))

    def test_folds_leave_each_cell_out_once(self):
        self.assertEqual(X.folds(), {F1: (F3, F5), F3: (F1, F5), F5: (F1, F3)})

    def test_tasks_a_put_the_guard_first_then_f3_and_f5_in_turns_then_f1(self):
        ts = X.tasks_a()
        self.assertEqual(len(ts), 49)
        self.assertEqual(ts[0], (X.GUARD_CELL, "t0", (0., 0., 0., 0.)))
        self.assertEqual([t[:2] for t in ts[1:5]], [(F3, "p1"), (F5, "p1"), (F3, "m1"), (F5, "m1")])
        self.assertEqual([t[:2] for t in ts[1:33]], [(c, n) for n in Y.SAMPLES for c in (F3, F5)])
        self.assertEqual([t[:2] for t in ts[33:]], [(F1, n) for n in Y.SAMPLES])
        self.assertEqual(ts[1][2], Y.theta_of("p1"))
        self.assertEqual(len({t[:2] for t in ts}), 49)

    @frozen.needs("m0b")
    def test_pins_hold_rvs_and_rws_outputs_the_policy_and_both_drivers(self):
        names = [X.rel(p) for p in X.pin_paths()]
        for p in S.pin_paths():
            self.assertIn(X.rel(p), names)
        for n in ("rows.json", "rows.oracle.json", "ceiling.json", "gate.json", "q.json", "q/f1-n500-s9.npz",
                  "q/f3-n500-s9.npz", "q/f5-n500-s9.npz"):
            self.assertIn(f"build/rv-scale500/{n}", names)
        for n in ("finish.json", "gate.json", "run.json", "inputs.json"):
            self.assertIn(f"build/rw-finish500/{n}", names)
        for n in ("scripts/rl_policy500.py", "scripts/rl_finish500.py", "scripts/rl_scale500.py", "rl/gen_pprice.py",
                  "rl/gen_omplan.py", "rl/gen_omcost.py", "rl/gen_env.py"):
            self.assertIn(n, names)
        self.assertEqual(len(names), len(set(names)))

    def test_preserve_holds_rvs_rws_and_rxs_outputs(self):
        self.assertTrue(set(F.PRESERVE) < set(X.PRESERVE))
        for d in ("build/rv-scale500", "build/rw-finish500", "build/rx-info500"):
            self.assertIn(ROOT / d, X.PRESERVE)
        self.assertNotIn(ROOT / "build/as1", X.PRESERVE)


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

        def fake_plan(env, meta, qtab, theta):
            self.plans.append((meta, qtab, tuple(theta)))
            return St((5, 6), (0, 1, 5, 6)), [plan(), plan(made=2, left=3, used=1, status2="FEASIBLE")]

        def read_q(path, digest):
            self.reads.append((path, digest))
            return "LTAB"
        fake_e = types.SimpleNamespace(D=types.SimpleNamespace(N3=types.SimpleNamespace(Meta=lambda dc: "meta")))
        for target, name, new in ((X.Y, "plan_run", fake_plan), (X, "E", fake_e),
                                  (X, "T", types.SimpleNamespace(read_q=read_q)),
                                  (X, "V", types.SimpleNamespace(kind_name=lambda bits: f"k{bits % 2}"))):
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)

    def test_a_row_reads_rvs_q_table_plans_with_its_theta_and_finishes_twice(self):
        r = X._task_body(("c", "p6", Y.theta_of("p6")), {"sha256": "abc"}, source="fake")
        self.assertEqual(self.reads, [(Path("qdir") / "q" / "c.npz", "abc")])
        self.assertEqual(self.plans, [("meta", "LTAB", (.5, -.5, .5, -.5))])
        self.assertEqual(self.envs[0].seen, [3., 300.])
        self.assertEqual(self.envs[0].final_det, 3.)
        self.assertEqual((r["name"], r["theta"], r["type"]), ("p6", [.5, -.5, .5, -.5], "policy"))
        self.assertEqual({k: y["routed"] for k, y in r["rungs"].items()}, {"3": 4, "300": 34})
        self.assertEqual(r["rungs"]["3"]["sol"], r["sol"])
        self.assertEqual(r["rungs"]["300"]["sol"], [0, 1, 5, 6] + list(range(100, 130)))
        self.assertEqual((r["routed"], r["state_runs"], r["visible_n"]), (4, 4, 4))
        self.assertEqual((r["attempts"], r["sol"]), ([5, 6], [0, 1, 5, 6]))
        self.assertEqual((r["runs"], r["budget"], r["start"]), (9, 5, 2))
        self.assertEqual(r["kinds"], {"k1": 1, "k0": 1})
        self.assertEqual(r["cost"], 100. + 130.)

    def test_an_es_row_keeps_the_steps_theta(self):
        r = X._task_body(("c", "es:c", (.1, .2, .3, .4)), {"sha256": "abc"}, source="fake")
        self.assertEqual(self.plans[0][2], (.1, .2, .3, .4))
        self.assertEqual((r["name"], r["theta"]), ("es:c", [.1, .2, .3, .4]))

    def test_the_final_rung_is_the_tasks(self):
        r = X._task_body(("c", "t0", Y.theta_of("t0")), {"sha256": "abc"}, source="fake", final=30)
        self.assertEqual(self.envs[0].seen, [3., 30.])
        self.assertEqual(sorted(r["rungs"]), ["3", "30"])

    def test_an_environment_whose_finish_is_not_det_3_stops(self):
        X.ENVS["fake"] = lambda cell: FakeEnv(cell, start_det=10.)
        with self.assertRaises(RuntimeError):
            X._task_body(("c", "t0", Y.theta_of("t0")), {"sha256": "abc"}, source="fake")
        self.assertEqual(self.plans, [])

    def test_the_wrapper_turns_a_worker_exit_into_an_error(self):
        def die(cell):
            raise SystemExit(3)
        X.ENVS["fake"] = die
        with self.assertRaises(RuntimeError):
            X._task(("c", "t0", Y.theta_of("t0")), {"sha256": "abc"}, source="fake")


# ---------------------------------------------------------------- guards
class Guards(unittest.TestCase):
    def good(self):
        return rows_of(POLICY)

    def check(self, rows, plan_):
        return X.check_rows(rows, rv_rows(), rw_rows(), plan_)

    def test_a_good_run_passes_and_counts(self):
        rows, plan_ = self.good()
        self.assertEqual(len(rows), 52)
        n = self.check(rows, plan_)
        self.assertEqual(n, {"mechanical": 52, "start": 52, "capped_plans": 104, "second_stage": 0, "finishes": 104,
                             "same_rv": 1, "same_rw": 1, "es_rows": 3, "rows": 52})

    def test_a_zero_es_step_runs_no_b_row(self):
        rows, plan_ = rows_of(FLAT)
        self.assertEqual([x["name"] for x in plan_.values()], ["t0"] * 3)
        self.assertEqual(len(rows), 49)
        self.assertEqual(self.check(rows, plan_)["rows"], 49)

    def test_a_missing_or_repeated_row_stops(self):
        rows, plan_ = self.good()
        with self.assertRaises(RuntimeError):
            self.check(rows[1:], plan_)
        with self.assertRaises(RuntimeError):
            self.check(rows + rows[5:6], plan_)
        with self.assertRaises(RuntimeError):
            self.check([r for r in rows if r["name"] != "es:f1-n500-s9" or r["cell"] != F5], plan_)

    def test_an_illegal_or_over_budget_row_stops(self):
        for hurt in (lambda r: r.update(valid=False), lambda r: r.update(attempts=[1, 2, 3, 4, 5, 6]),
                     lambda r: r.update(attempts=[1, 1]), lambda r: r["final_read"].update(legalized=1)):
            rows, plan_ = self.good()
            hurt(rows[3])
            with self.assertRaises(RuntimeError):
                self.check(rows, plan_)

    def test_another_start_refusal_or_theta_stops(self):
        for hurt in (lambda r: r.update(start_ids=[0, 2]), lambda r: r.update(refusal_hist={"OTHER": 1}),
                     lambda r: r.update(theta=[0., 1., 0., 0.])):
            rows, plan_ = self.good()
            hurt(rows[4])
            self.assertEqual(rows[4]["name"], "m2")
            with self.assertRaises(RuntimeError):
                self.check(rows, plan_)

    def test_an_es_row_with_another_theta_than_its_steps_stops(self):
        rows, plan_ = self.good()
        es = next(r for r in rows if r["name"].startswith("es:"))
        es["theta"] = [0., 0., 0., 1.]
        with self.assertRaises(RuntimeError):
            self.check(rows, plan_)

    def test_a_capped_plan_over_the_budget_left_or_a_second_stage_below_its_first_stops(self):
        rows, plan_ = self.good()
        rows[5]["path"][1]["used"] = 46
        with self.assertRaises(RuntimeError):
            self.check(rows, plan_)
        rows, plan_ = self.good()
        rows[6]["path"][0].update(status2="FEASIBLE", used2=3, master=59, runs1=60)
        rows[6]["cost"] = Y.cost(rows[6]["path"])
        with self.assertRaises(RuntimeError):
            self.check(rows, plan_)
        rows[6]["path"][0].update(master=60)
        self.assertEqual(self.check(rows, plan_)["second_stage"], 1)

    def test_a_cost_that_is_not_the_calls_stops(self):
        rows, plan_ = self.good()
        rows[2]["cost"] += 1
        with self.assertRaises(RuntimeError):
            self.check(rows, plan_)

    def test_a_missing_illegal_or_low_rung_or_another_own_finish_stops(self):
        for hurt in (lambda r: r["rungs"].pop("300"), lambda r: r["rungs"]["300"].update(legalized=1),
                     lambda r: r["rungs"]["300"].update(status="MODEL_INVALID"),
                     lambda r: r["rungs"]["300"].update(routed=r["state_runs"] - 1),
                     lambda r: r["rungs"]["3"].update(sol=[7]), lambda r: r["rungs"].update({"100": r["rungs"]["3"]})):
            rows, plan_ = self.good()
            hurt(rows[7])
            with self.assertRaises(RuntimeError):
                self.check(rows, plan_)

    def test_the_guard_row_must_be_rvs_l_x100_row_and_rws_finishes(self):
        for hurt in (lambda r: r.update(attempts=[1, 3, 2]), lambda r: r.update(sol=r["sol"][:-1]),
                     lambda r: r.update(routed=r["routed"] + 1),
                     lambda r: r["rungs"]["300"].update(sol=list(range(1, 64))),
                     lambda r: r["rungs"]["300"].update(routed=64)):
            rows, plan_ = self.good()
            hurt(rows[0])
            self.assertEqual((rows[0]["cell"], rows[0]["name"]), (X.GUARD_CELL, "t0"))
            with self.assertRaises(RuntimeError):
                self.check(rows, plan_)

    def test_t0_off_the_guard_cell_stops_even_when_it_reproduces_rv_and_rw(self):
        r = row(F3, Y.ZERO, L6[X.SKELETON], attempts=(2, 3, 9))
        with self.assertRaisesRegex(RuntimeError, "t0 runs on"):
            X.check_row(r, rv_rows(), rw_rows())

    def test_t0_off_the_guard_cell_stops(self):
        rows, plan_ = self.good()
        rows[0]["cell"] = F3
        with self.assertRaises(RuntimeError):
            X.check_row(rows[0], rv_rows(), rw_rows())


# ---------------------------------------------------------------- the search
class Search(unittest.TestCase):
    def test_value_table_takes_t0_from_rw_on_every_cell(self):
        rows, _ = rows_of(POLICY)
        val = X.value_table(rows, rw_rows())
        self.assertEqual({c: val[(c, "t0")] for c in CELLS}, dict.fromkeys(CELLS, 63))
        self.assertEqual(val[(F3, "p1")], 68)
        self.assertEqual(X.value_table(rows, rw_rows(), 3)[(F3, "p1")], 66)

    def test_value_table_reads_t0_from_rw_not_from_its_own_row(self):
        rows = [row(X.GUARD_CELL, Y.ZERO, 50)]
        self.assertEqual(X.value_table(rows, rw_rows())[(X.GUARD_CELL, Y.ZERO)], 63)
        self.assertEqual(X.value_table(rows, rw_rows(), X.BASE_DET)[(X.GUARD_CELL, Y.ZERO)], 61)

    def test_fitness_sums_the_training_cells_only(self):
        val = {(F1, "a"): 1, (F3, "a"): 10, (F5, "a"): 100}
        self.assertEqual(X.fitness(val, (F3, F5), ["a"]), {"a": 110})

    def test_es_plan_is_the_es_step_of_the_training_cells(self):
        rows, plan_ = rows_of(OVERFIT)
        self.assertEqual(plan_[F1]["train"], [F3, F5])
        self.assertEqual(plan_[F1]["fit"]["p1"], 140)
        self.assertEqual(tuple(plan_[F1]["theta"]), Y.es_step(plan_[F1]["fit"]))
        self.assertEqual(plan_[F1]["theta"], [1., 0., 0., 0.])
        self.assertEqual((plan_[F1]["name"], plan_[F1]["run"]), ("es:f1-n500-s9", True))
        self.assertEqual(plan_[F3]["theta"], [1., 0., 0., 0.])
        self.assertEqual((plan_[F3]["name"], plan_[F3]["run"]), ("es:f1-n500-s9", False))
        self.assertEqual((plan_[F5]["name"], plan_[F5]["run"]), ("es:f1-n500-s9", False))

    def test_es_plan_waits_for_the_training_cells_and_keeps_the_planned_folds(self):
        rows, _ = rows_of(POLICY)
        val = X.value_table(rows, rw_rows())
        first = X.es_plan(val, done=[F3, F5])
        self.assertEqual(list(first), [F1])
        rest = X.es_plan(val, done=CELLS, prior=first)
        self.assertEqual(list(rest), [F3, F5])
        self.assertEqual([x["name"] for x in rest.values()], ["es:f1-n500-s9"] * 2)
        self.assertFalse(any(x["run"] for x in rest.values()))
        self.assertEqual(X.es_plan(val, done=[F1]), {})

    def test_es_plan_of_two_steps_runs_both(self):
        table = {"p1": {F1: 64, F3: 64, F5: 64}, "p2": {F1: 70, F3: 63, F5: 63}}
        rows, plan_ = rows_of(table)
        self.assertEqual(plan_[F1]["theta"], [1., 0., 0., 0.])
        self.assertEqual(plan_[F1]["name"], "es:f1-n500-s9")
        self.assertTrue(plan_[F3]["run"])
        self.assertEqual(plan_[F3]["name"], "es:f3-n500-s9")
        self.assertEqual(plan_[F5]["name"], "es:f3-n500-s9")

    def test_pick_breaks_ties_in_order_and_reads_the_training_cells_only(self):
        val = {(c, n): 63 for c in CELLS for n in ("t0", "es") + Y.SAMPLES}
        self.assertEqual(X.pick(val, (F3, F5), "es")[0], "t0")
        val[(F3, "m2")] = val[(F3, "p4")] = 64
        self.assertEqual(X.pick(val, (F3, F5), "es")[0], "m2")
        val[(F3, "es")] = 64
        self.assertEqual(X.pick(val, (F3, F5), "es")[0], "es")
        val[(F1, "p8")] = 99
        self.assertEqual(X.pick(val, (F3, F5), "es")[0], "es")
        name, fit = X.pick(val, (F3, F5), "t0")
        self.assertNotIn("es", fit)
        self.assertEqual(name, "m2")

    def test_a_sample_pick_keeps_the_samples_theta(self):
        rows, plan_ = rows_of({"m2": 66, "p1": 64})
        s = X.search(rows, rw_rows(), plan_)
        self.assertEqual(s[F1]["pick"], "m2")
        self.assertEqual(s[F1]["theta"], [0., -1., 0., 0.])
        self.assertNotEqual(s[F1]["es_theta"], s[F1]["theta"])

    def test_search_reads_the_left_out_cell_only_for_the_picks_value(self):
        rows, plan_ = rows_of(OVERFIT)
        s = X.search(rows, rw_rows(), plan_)
        self.assertEqual((s[F1]["pick"], s[F1]["heldout"], s[F1]["heldout_t0"]), ("p1", 58, 63))
        self.assertEqual(s[F1]["train_gain"], 140 - 126)
        self.assertEqual((s[F3]["pick"], s[F3]["heldout"]), ("p1", 70))
        self.assertEqual(s[F3]["theta"], [1., 0., 0., 0.])


# ---------------------------------------------------------------- gate
class Gate(unittest.TestCase):
    def run_gate(self, table):
        rows, plan_ = rows_of(table)
        return X.gate(rows, rw_rows(), ceils(), plan_, oc_rows(), rv_rows())

    def test_policy(self):
        g = self.run_gate(POLICY)
        self.assertEqual(g["decision"], "policy")
        self.assertEqual(g["checks"], {"policy": True, "lifts": True})
        d = g["sets"]["RV500"]["diffs"]
        self.assertEqual((d["D"]["sum"], d["Dx"]["sum"], d["Ceil"]["sum"], d["OC-P"]["sum"]), (9, 15, 9, 6))
        self.assertEqual(d["D"]["cells"], [3, 3, 3])
        self.assertEqual({h: x["pick"] for h, x in g["folds"].items()}, dict.fromkeys(CELLS, "p1"))
        self.assertEqual(g["sets"]["RV500"]["sums"]["P"], 204)
        self.assertEqual(g["sets"]["RV500"]["sums"]["ALL*"], 270)
        self.assertEqual(g["sets"]["RV500"]["sums"]["Best6"], 195)

    def test_lifts(self):
        g = self.run_gate(LIFTS)
        self.assertEqual(g["decision"], "lifts")
        self.assertEqual(g["checks"], {"policy": False, "lifts": True})
        d = g["sets"]["RV500"]["diffs"]
        self.assertEqual((d["D"]["sum"], d["Dx"]["sum"]), (0, 6))

    def test_none_when_every_policy_is_x100(self):
        g = self.run_gate(FLAT)
        self.assertEqual(g["decision"], "none")
        d = g["sets"]["RV500"]["diffs"]
        self.assertEqual((d["D"]["sum"], d["Dx"]["sum"], d["Ceil-X"]["sum"]), (-6, 0, 0))
        self.assertEqual({h: x["pick"] for h, x in g["folds"].items()}, dict.fromkeys(CELLS, "t0"))

    def test_an_overfit_pick_loses_on_the_left_out_cell(self):
        g = self.run_gate(OVERFIT)
        d = g["sets"]["RV500"]["diffs"]
        self.assertEqual(d["Dx"]["cells"], [-5, 7, 7])
        self.assertEqual(d["Ceil"]["cells"], [-2, 5, 5])
        self.assertGreaterEqual(d["Dx"]["rel"], .01)
        self.assertLess(d["Dx"]["lower"], 0)
        self.assertEqual(g["decision"], "none")

    def test_the_f3_rung_is_read_with_the_same_es_step(self):
        g = self.run_gate(POLICY)
        self.assertEqual(sorted(g["rungs"]), ["3", "300"])
        self.assertEqual(g["rungs"]["3"]["sums"]["P"], 198)
        self.assertEqual(g["rungs"]["3"]["sums"]["Best6"], 189)
        self.assertEqual(g["rungs"]["3"]["decision"], "policy")
        self.assertEqual(g["primary"], 300)
        rows, plan_ = rows_of(POLICY)
        self.assertEqual(X.gate(rows, rw_rows(), ceils(), plan_, oc_rows(), rv_rows())["es"], plan_)

    def test_d_at_one_percent_is_policy(self):
        g = self.run_gate({"p1": 66, "es": 63})
        d = g["sets"]["RV500"]["diffs"]
        self.assertEqual((d["D"]["cells"], d["D"]["rel"]), ([1, 1, 1], .01))
        self.assertEqual(g["decision"], "policy")

    def test_one_percent_is_in(self):
        g = self.run_gate({"p1": 64, "es": 63})
        d = g["sets"]["RV500"]["diffs"]
        self.assertEqual((d["Dx"]["cells"], d["Dx"]["rel"]), ([1, 1, 1], .01))
        self.assertGreater(d["Dx"]["lower"], 0)
        self.assertEqual(g["decision"], "lifts")
        g = self.run_gate({"p1": {F1: 64, F3: 64, F5: 63}, "es": 63})
        d = g["sets"]["RV500"]["diffs"]
        self.assertEqual(d["Dx"]["cells"], [1, 1, 0])
        self.assertEqual(g["decision"], "none")

    def test_the_gate_writes_as_json(self):
        g = self.run_gate(OVERFIT)
        json.dumps(g, allow_nan=False)


class Readings(unittest.TestCase):
    def test_ranks_and_spearman(self):
        self.assertEqual(X.ranks([5, 5, 1]), [2.5, 2.5, 1.])
        self.assertEqual(X.ranks([3, 1, 2]), [3., 1., 2.])
        self.assertAlmostEqual(X.spearman([1, 2, 3], [10, 20, 30]), 1.)
        self.assertAlmostEqual(X.spearman([1, 2, 3], [3, 2, 1]), -1.)
        self.assertIsNone(X.spearman([1, 1, 1], [1, 2, 3]))
        self.assertAlmostEqual(X.spearman([1, 2, 3], [1, 1, 3]), 1.5 / (2 ** .5 * 1.5 ** .5))

    def test_a_sample_level_with_t0_is_neither_above_nor_below_it(self):
        rows, plan_ = rows_of({"p1": 63, "*": 62, "es": 62})
        g = X.gate(rows, rw_rows(), ceils(), plan_, oc_rows(), rv_rows())
        self.assertEqual(g["readings"]["spread"][F1], dict(min=62, max=63, t0=63, above_t0=0, below_t0=15))

    def test_readings(self):
        rows, plan_ = rows_of({"p1": {F1: 58, F3: 70, F5: 70}, "*": 62, "es": 63})
        g = X.gate(rows, rw_rows(), ceils(), plan_, oc_rows(), rv_rows())
        r = g["readings"]
        self.assertEqual(r["spread"][F1], dict(min=58, max=63, t0=63, above_t0=0, below_t0=16))
        self.assertEqual(r["spread"][F3], dict(min=62, max=70, t0=63, above_t0=1, below_t0=15))
        self.assertEqual(sorted(r["agree"]), [f"{F1} {F3}", f"{F1} {F5}", f"{F3} {F5}"])
        self.assertAlmostEqual(r["agree"][f"{F3} {F5}"], 1.)
        o = r["overlap"][f"{F3} p1"]
        self.assertEqual((o["made"], o["with_t0"], o["with_oc"], o["used300"], o["f300"]), (4, 2, 1, 4, 70))
        o = r["overlap"][f"{F1} t0"]
        self.assertEqual((o["made"], o["with_t0"], o["with_oc"], o["used300"]), (3, 3, 1, 3))
        m = r["master"]
        self.assertEqual((m["calls"], m["status"], m["clamped"], m["status2"]), (104, {"FEASIBLE": 104}, 104, {}))
        self.assertEqual(m["f300_status"], {"FEASIBLE": 52})


# ---------------------------------------------------------------- the pool
class Done:
    def __init__(self, fn, args):
        self.fn, self.args = fn, args

    def ready(self):
        return True

    def get(self):
        return self.fn(*self.args)


class FakePool:
    def __init__(self):
        self.sent, self.terminated = [], False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def apply_async(self, fn, args):
        if len(self.sent) >= 100:                               # 58 at most; a runaway queue fails, not hangs
            raise RuntimeError("runaway queue")
        self.sent.append(args[0][:2])
        return Done(fn, args)

    def terminate(self):
        self.terminated = True


class Pool(unittest.TestCase):
    def run_pool(self, table, workers=4, limit_s=X.LIMIT_S, hurt=None, f3=None):
        def task(t, q, source, final):
            cell, name, theta = t
            key = "es" if name.startswith("es:") else name
            r = row(cell, name, value(table, cell, key), f3=(f3 or {}).get(key), theta=theta)
            if hurt:
                hurt(r)
            return r
        self.pool = FakePool()
        self.out = Path(tempfile.mkdtemp())
        q = {c: {"sha256": c} for c in CELLS}
        with mock.patch("builtins.print"):
            return X.run_tasks(self.out, q, rv_rows(), rw_rows(), workers=workers, limit_s=limit_s, task_fn=task,
                               pool=self.pool, poll=0.)

    def test_b_jumps_the_queue_when_its_folds_cells_are_in(self):
        rows, plan_ = self.run_pool(POLICY)
        sent = self.pool.sent
        self.assertEqual(len(sent), 52)
        a = [t[:2] for t in X.tasks_a()]
        self.assertEqual(sent[:36], a[:36])
        self.assertEqual(sent[36:39], [(F3, "es:f1-n500-s9"), (F5, "es:f1-n500-s9"), (F1, "es:f1-n500-s9")])
        self.assertEqual(sent[39:], a[36:])
        self.assertEqual([x["name"] for x in plan_.values()], ["es:f1-n500-s9"] * 3)
        self.assertEqual([x["run"] for x in (plan_[F1], plan_[F3], plan_[F5])], [True, False, False])
        self.assertEqual(X.check_rows(rows, rv_rows(), rw_rows(), plan_)["rows"], 52)
        self.assertEqual([r["name"] for r in rows[:49]], [t[1] for t in X.tasks_a()])

    def test_the_es_step_reads_the_final_rung(self):
        rows, plan_ = self.run_pool(POLICY, f3={"p1": 50, "m1": 62})
        self.assertEqual([plan_[c]["theta"] for c in CELLS], [[1., 0., 0., 0.]] * 3)
        self.assertEqual(X.es_plan(X.value_table(rows, rw_rows(), X.BASE_DET))[F1]["theta"], [-1., 0., 0., 0.])

    def test_a_fold_without_an_es_step_stops_the_run(self):
        real = X.es_plan

        def es_plan(val, cells=X.RV500, done=None, prior=None):
            new = real(val, cells, done, prior)
            new.pop(F5, None)
            return new
        with mock.patch.object(X, "es_plan", es_plan):
            with self.assertRaisesRegex(RuntimeError, "a fold has no ES step"):
                self.run_pool(POLICY)

    def test_two_steps_queue_the_later_folds_together_in_order(self):
        table = {"p1": {F1: 64, F3: 64, F5: 64}, "p2": {F1: 70, F3: 63, F5: 63}}
        rows, plan_ = self.run_pool(table)
        sent = self.pool.sent
        self.assertEqual(len(sent), 55)
        self.assertEqual(sent[-3:], [(F1, "es:f3-n500-s9"), (F5, "es:f3-n500-s9"), (F3, "es:f3-n500-s9")])
        self.assertEqual(X.check_rows(rows, rv_rows(), rw_rows(), plan_)["es_rows"], 6)

    def test_one_worker_keeps_the_same_rows(self):
        rows4, plan4 = self.run_pool(POLICY)
        rows1, plan1 = self.run_pool(POLICY, workers=1)
        self.assertEqual(rows1, rows4)
        self.assertEqual(plan1, plan4)
        self.assertEqual(self.pool.sent[33:36], [(F3, "es:f1-n500-s9"), (F5, "es:f1-n500-s9"), (F1, "es:f1-n500-s9")])

    def test_a_bad_row_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if r["cell"] == F5 and r["name"] == "p3":
                r["valid"] = False
        with self.assertRaises(RuntimeError):
            self.run_pool(POLICY, hurt=hurt)
        self.assertTrue(self.pool.terminated)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual((part[-1]["cell"], part[-1]["name"]), (F5, "p3"))

    def test_a_worker_error_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if r["cell"] == F3 and r["name"] == "m4":
                raise RuntimeError("worker")
        with self.assertRaises(RuntimeError):
            self.run_pool(POLICY, hurt=hurt)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), 15)
        self.assertEqual((part[-1]["cell"], part[-1]["name"]), (F5, "p4"))

    def test_s3_stops_past_the_limit(self):
        with self.assertRaisesRegex(RuntimeError, "S3"):
            self.run_pool(POLICY, limit_s=-1.)
        self.assertTrue((self.out / "rows.partial.json").exists())


if __name__ == "__main__":
    unittest.main()
