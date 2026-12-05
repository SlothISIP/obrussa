"""RZ: the driver of the planning noise floor at 500 runs (scripts/rl_noise500.py): its constants, tasks, pins and
preserve set, the heavy limit, the worker's plan and finish tasks, the guards, the draws, the gate's two rows and its
readings, and the pool. The seeded plan and finish are rl/gen_pnoise.py's (tests/test_gen_pnoise.py); the environment,
X100, X30E and the finish are RJ's, RU's and RW's (tests/test_rl_policy500.py and the ones it names)."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
import frozen
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import rl_noise500 as X

S, E, F, Y, Z = X.S, X.E, X.F, X.Y, X.Z
CELLS = X.RV500
F1, F3, F5 = CELLS
RUNS = {c: 100 for c in CELLS}                                  # theta = 3 runs
L6 = {"L/base": 60, "L/X30": 55, "L/X30H": 62, "L/X30E": 64, "L/X100": 63, "L/X": 65, "OC": 70}


# ---------------------------------------------------------------- rows
def rung(det, v, status=None):
    return dict(det=det, routed=v, status=status or ("UNKNOWN" if det == X.BASE_DET else "FEASIBLE"), solver_routed=v,
                bound=None, wall=float(det), total_s=det + 5., legalized=0, sol=list(range(v)))


def plan(made=0, left=50, used=5, master=60, status2=None):
    return dict(made=made, left=left, master=master, used=used, master_status="FEASIBLE", master_s=2.,
                status1="FEASIBLE", runs1=master, used1=used, status2=status2, used2=None)


def guard_attempts(cell, arm):
    return [1, 2, 3] if (cell, arm) == (X.GUARD_CELL, "L/X100") else [1, 2, 4] if cell == X.GUARD_CELL else [2, 3, 9]


def rv_rows(l6=L6):
    return [dict(cell=c, arm=a, start_ids=[0, 1], attempts=guard_attempts(c, a), sol=list(range(l6[a] - 2)),
                 routed=l6[a] - 2, before_final_read=l6[a] - 2, final_read=dict(status="UNKNOWN", legalized=0),
                 budget=5, runs=RUNS[c], cost=200.) for c in CELLS for a in X.L_ARMS]


def oc_rows(l6=L6):
    return [dict(cell=c, arm="OC", attempts=[3, 4, 5], sol=list(range(l6["OC"] - 2)), routed=l6["OC"] - 2,
                 before_final_read=l6["OC"] - 2, final_read=dict(status="UNKNOWN", legalized=0), budget=5,
                 runs=RUNS[c]) for c in CELLS]


def rw_rows(l6=L6):
    return [dict(cell=c, arm=a, runs=RUNS[c], rungs={str(X.BASE_DET): rung(X.BASE_DET, l6[a] - 2),
                                                     str(X.PRIMARY): rung(X.PRIMARY, l6[a])},
                 replay=dict(state_runs=l6[a] - 2, visible=900)) for c in CELLS for a in X.ROWS]


def rw_gate(cells=(5, 5, 5), best6=195, oc=210):
    return {"rungs": {str(X.PRIMARY): {"diffs": {"Rr": {"cells": list(cells)}}, "sums": {"Best6": best6, "OC": oc}}}}


def prow(cell, arm, seed, f300, f3=None, attempts=None, path=None):
    """A plan row: F3 is f300 - 2 unless given; the guard rows' attempts are RV's."""
    f3 = f300 - 2 if f3 is None else f3
    path = [plan(), plan(made=5, left=45, used=4)] if path is None else path
    attempts = (guard_attempts(cell, arm) if seed == 1 else [1, 2, 3, 60 + seed]) if attempts is None else attempts
    return dict(type="plan", cell=cell, arm=arm, planner=X.PLANNER[arm], seed=seed, runs=RUNS[cell], budget=5,
                start=40, start_ids=[0, 1], attempts=list(attempts), accepted=list(attempts), refused=[],
                refusal_hist={X.FOUND: 0}, before_final_read=f3, routed=f3, sol=list(range(f3)), valid=True,
                final_read=dict(status="UNKNOWN", legalized=0), kinds={"cable": len(attempts)}, path=path,
                cost=Z.cost(X.PLANNER[arm], path), plan_s=7., state_runs=f3, visible_n=900,
                f3=rung(X.BASE_DET, f3), f300={"1": rung(X.PRIMARY, f300)}, task_s=20., peak_mb=100)


def frow(cell, arm, f2=None, f3s=None, l6=L6):
    v = l6[arm]
    return dict(type="finish", cell=cell, arm=arm, seeds=[2, 3], runs=RUNS[cell], budget=5, start=40,
                rv=dict(routed=v - 2, status="UNKNOWN", before=v - 2),
                replay=dict(attempts_same=True, accepted=3, refused=0, visible=900, state_runs=v - 2, replay_s=1.),
                state_runs=v - 2, f3=rung(X.BASE_DET, v - 2), same_rv=True,
                f300={"2": rung(X.PRIMARY, v if f2 is None else f2), "3": rung(X.PRIMARY, v if f3s is None else f3s)},
                task_s=10., peak_mb=50)


def flat(cell, arm, seed):
    return L6[arm]


def rows_of(pv=flat, fv=None):
    """Every task's row: pv(cell, arm, seed) is a plan's F300 (seed 1 must be RW's), fv(cell, row) = (s2, s3)."""
    rows = []
    for t in X.tasks():
        if t[0] == "plan":
            _, c, a, s = t
            rows.append(prow(c, a, s, L6[a] if s == 1 else pv(c, a, s)))
        else:
            _, c, a, _ = t
            rows.append(frow(c, a, *((fv or (lambda c, a: (None, None)))(c, a))))
    return rows


def ry_rows(spread=lambda c, i: 0):
    out = [dict(cell=X.GUARD_CELL, name=Y.ZERO, rungs={"300": dict(routed=63)})]
    for c in CELLS:
        out += [dict(cell=c, name=n, rungs={"300": dict(routed=63 + spread(c, i))}) for i, n in enumerate(Y.SAMPLES)]
    return out


def ry_gate():
    return {"folds": {F1: dict(train=[F3, F5], F={str(i): 0 for i in range(18)}, train_gain=13, heldout=344,
                               heldout_t0=339),
                      F3: dict(train=[F1, F5], F={str(i): 0 for i in range(18)}, train_gain=28, heldout=346,
                               heldout_t0=356),
                      F5: dict(train=[F1, F3], F={str(i): 0 for i in range(18)}, train_gain=11, heldout=315,
                               heldout_t0=310)}}


ALT = (63, 65, 63, 65, 63, 65, 63, 65, 64)                     # X100's seeds 1-9: mean 64, sd 1


def alt(cell, arm, seed):
    return ALT[seed - 1] if arm == "L/X100" else L6[arm]


X30E_NOISE = (64, 66, 64, 66, 64)                              # X30E's seeds 1-5: mean 64.8, variance 1.2


def noisy(cell, arm, seed):
    return ALT[seed - 1] if arm == "L/X100" else X30E_NOISE[seed - 1] if arm == "L/X30E" else L6[arm]


def wide(cell, arm, seed):
    return (63, 70, 56, 70, 56, 70, 56, 70, 56)[seed - 1] if arm == "L/X100" else L6[arm]   # sd 7


# ---------------------------------------------------------------- driver
class Driver(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(X.CELLS, ("f3-n500-s9", "f5-n500-s9", "f1-n500-s9"))
        self.assertEqual(X.RV500, ("f1-n500-s9", "f3-n500-s9", "f5-n500-s9"))
        self.assertEqual((X.GUARD_CELL, X.HEAVY_CELL, X.MAX_HEAVY), ("f1-n500-s9", "f5-n500-s9", 2))
        self.assertEqual(X.PLANNER, {"L/X100": "X100", "L/X30E": "X30E"})
        self.assertEqual(X.NOISE, ("L/X100", "L/X30E"))
        self.assertEqual(X.SEEDS, {"L/X100": tuple(range(1, 10)), "L/X30E": (1, 2, 3, 4, 5)})
        self.assertEqual(X.FINISH_SEEDS, (1, 2, 3))
        self.assertEqual(X.L_ARMS, ("L/base", "L/X30", "L/X30H", "L/X30E", "L/X100", "L/X"))
        self.assertEqual(X.ROWS, X.L_ARMS + ("OC",))
        self.assertEqual((X.BASE_DET, X.PRIMARY, X.ARM_WORKERS, X.LIMIT_S, X.TH), (3, 300, 4, 26 * 3600, .01))
        self.assertEqual((X.Z_ONE, X.K_MAX, X.KS_CELLS), (1.645, 5, (3, 6, 9, 12)))
        self.assertEqual(X.FOUND, "U1_ABSENT_OR_DUP")
        self.assertEqual(X.STATUSES, ("OPTIMAL", "FEASIBLE", "UNKNOWN"))
        self.assertEqual((X.RV_OUT, X.RW_OUT, X.RX_OUT, X.RY_OUT),
                         tuple(ROOT / d for d in ("build/rv-scale500", "build/rw-finish500", "build/rx-info500",
                                                  "build/ry-policy500")))
        self.assertEqual(X.ENVS, {"rv": S.env_of, "ru": S.RS.env_of})
        self.assertEqual(X.Q_DIRS, {"rv": X.RV_OUT, "ru": X.RT_OUT})

    def test_seed_1_is_the_base_seed(self):
        self.assertEqual((X.SEEDS["L/X100"][0], X.SEEDS["L/X30E"][0], X.FINISH_SEEDS[0]), (Z.BASE_SEED,) * 3)

    def test_tasks_put_the_two_guards_first_then_the_plans_in_turns_then_the_finishes(self):
        ts = X.tasks()
        self.assertEqual(len(ts), 59)
        self.assertEqual(ts[:2], [("plan", F1, "L/X100", 1), ("plan", F1, "L/X30E", 1)])
        self.assertEqual(ts[2:5], [("plan", F3, "L/X100", 2), ("plan", F5, "L/X100", 2), ("plan", F1, "L/X100", 2)])
        self.assertEqual(ts[2:26], [("plan", c, "L/X100", s) for s in range(2, 10) for c in X.CELLS])
        self.assertEqual(ts[26:38], [("plan", c, "L/X30E", s) for s in range(2, 6) for c in X.CELLS])
        self.assertEqual(ts[38:], [("finish", c, a, (2, 3)) for c in X.CELLS for a in X.ROWS])
        self.assertEqual(len({X.key(t) for t in ts}), 59)

    def test_a_rows_key_is_its_tasks(self):
        self.assertEqual(X.key(prow(F3, "L/X100", 4, 60)), X.key(("plan", F3, "L/X100", 4)))
        self.assertEqual(X.key(frow(F5, "OC")), X.key(("finish", F5, "OC", (2, 3))))
        self.assertNotEqual(X.key(prow(F3, "L/X100", 4, 60)), X.key(("plan", F3, "L/X100", 5)))

    @frozen.needs("m0b")
    def test_pins_hold_rvs_rws_and_rys_outputs_and_the_code(self):
        names = [X.rel(p) for p in X.pin_paths()]
        for p in S.pin_paths():
            self.assertIn(X.rel(p), names)
        for n in ("rows.json", "rows.oracle.json", "gate.json", "q.json", "q/f1-n500-s9.npz", "q/f3-n500-s9.npz",
                  "q/f5-n500-s9.npz"):
            self.assertIn(f"build/rv-scale500/{n}", names)
        for n in ("finish.json", "gate.json", "run.json", "inputs.json"):
            self.assertIn(f"build/rw-finish500/{n}", names)
        for n in ("rows.json", "es.json", "gate.json", "run.json", "inputs.json"):
            self.assertIn(f"build/ry-policy500/{n}", names)
        for n in ("scripts/rl_noise500.py", "scripts/rl_finish500.py", "scripts/rl_policy500.py", "rl/gen_pnoise.py",
                  "rl/gen_pprice.py", "rl/gen_omplan.py", "rl/gen_omcost.py", "rl/gen_env.py"):
            self.assertIn(n, names)
        self.assertEqual(len(names), len(set(names)))

    def test_preserve_holds_rvs_rws_rxs_and_rys_outputs(self):
        self.assertTrue(set(F.PRESERVE) < set(X.PRESERVE))
        for d in ("build/rv-scale500", "build/rw-finish500", "build/rx-info500", "build/ry-policy500"):
            self.assertIn(ROOT / d, X.PRESERVE)
        self.assertNotIn(ROOT / "build/as1", X.PRESERVE)


class Heavy(unittest.TestCase):
    def test_a_heavy_task_waits_while_two_are_in_flight(self):
        q = [("plan", F5, "L/X100", 3), ("plan", F1, "L/X100", 3), ("finish", F5, "OC", (2, 3))]
        two = {1: ("plan", F5, "L/X100", 2), 2: ("plan", F5, "L/X30E", 2)}
        self.assertEqual(X.next_task(q, two), ("plan", F1, "L/X100", 3))
        self.assertEqual(X.next_task(q, two), ("finish", F5, "OC", (2, 3)))
        self.assertIsNone(X.next_task(q, two))
        self.assertEqual(q, [("plan", F5, "L/X100", 3)])
        self.assertEqual(X.next_task(q, {1: two[1]}), ("plan", F5, "L/X100", 3))

    def test_the_queues_order_holds_under_the_limit(self):
        q = [("plan", F3, "L/X100", 2), ("plan", F5, "L/X100", 2)]
        self.assertEqual(X.next_task(q, {}), ("plan", F3, "L/X100", 2))

    def test_a_finish_on_the_heavy_cell_is_not_heavy(self):
        self.assertFalse(X.heavy(("finish", F5, "OC", (2, 3))))
        self.assertTrue(X.heavy(("plan", F5, "L/X30E", 4)))
        self.assertFalse(X.heavy(("plan", F3, "L/X30E", 4)))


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
        self.envs, self.plans, self.reads, self.follows = [], [], [], []
        old = dict(X.ENVS)
        self.addCleanup(lambda: (X.ENVS.clear(), X.ENVS.update(old)))

        def make(cell):
            e = FakeEnv(cell)
            self.envs.append(e)
            return e
        X.ENVS["fake"] = make
        X.Q_DIRS["fake"] = Path("qdir")
        self.addCleanup(lambda: X.Q_DIRS.pop("fake", None))

        def fake_plan(env, meta, qtab, arm, seed):
            self.plans.append((meta, qtab, arm, seed))
            return St((5, 6), (0, 1, 5, 6)), [plan(), plan(made=2, left=3, used=1, status2="FEASIBLE")]

        def fake_finish(env, st, seed):
            env.seen.append(("z", env.final_det, seed))
            if seed == 3:                                       # the solve finds nothing: the state's solution stays
                return St(st.attempted, st.sol), dict(status="UNKNOWN", routed=0, bound=None, wall=env.final_det,
                                                      legalized=0, total_s=env.final_det + 2)
            extra = int(env.final_det) // 10 + seed
            fin = St(st.attempted, st.sol + tuple(200 + i for i in range(extra)))
            return fin, dict(status="FEASIBLE", routed=len(fin.sol), bound=None, wall=env.final_det, legalized=0,
                             total_s=env.final_det + 2)

        def follow(env, order):
            self.follows.append(list(order))
            return St(order, (0, 1, 7))

        def read_q(path, digest):
            self.reads.append((path, digest))
            return "LTAB"
        fake_e = types.SimpleNamespace(D=types.SimpleNamespace(N3=types.SimpleNamespace(Meta=lambda dc: "meta")))
        fake_z = types.SimpleNamespace(plan_run=fake_plan, finish=fake_finish, cost=Z.cost)
        for target, name, new in ((X, "Z", fake_z), (X, "E", fake_e), (X, "T", types.SimpleNamespace(read_q=read_q)),
                                  (X, "O", types.SimpleNamespace(follow=follow)),
                                  (X, "V", types.SimpleNamespace(kind_name=lambda bits: f"k{bits % 2}"))):
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)

    def test_a_plan_row_reads_rvs_q_table_plans_with_its_seed_and_finishes_twice(self):
        r = X._plan_body(("plan", "c", "L/X30E", 4), {"sha256": "abc"}, source="fake")
        self.assertEqual(self.reads, [(Path("qdir") / "q" / "c.npz", "abc")])
        self.assertEqual(self.plans, [("meta", "LTAB", "X30E", 4)])
        self.assertEqual(self.envs[0].seen, [("env", 3.), ("z", 300., 1)])
        self.assertEqual(self.envs[0].final_det, 3.)
        self.assertEqual((r["type"], r["arm"], r["planner"], r["seed"]), ("plan", "L/X30E", "X30E", 4))
        self.assertEqual((r["f3"]["routed"], r["f3"]["status"], r["f3"]["det"]), (5, "FEASIBLE", 3))
        self.assertEqual(r["f3"]["sol"], r["sol"])
        self.assertEqual(sorted(r["f300"]), ["1"])
        self.assertEqual((r["f300"]["1"]["routed"], r["f300"]["1"]["det"]), (4 + 31, 300))
        self.assertEqual(r["f300"]["1"]["sol"], [0, 1, 5, 6] + list(range(200, 231)))
        self.assertEqual((r["routed"], r["before_final_read"], r["state_runs"], r["visible_n"]), (5, 4, 4, 4))
        self.assertEqual((r["attempts"], r["sol"]), ([5, 6], [0, 1, 5, 6, 100]))
        self.assertEqual((r["runs"], r["budget"], r["start"]), (9, 5, 2))
        self.assertEqual(r["kinds"], {"k1": 1, "k0": 1})
        self.assertEqual(r["cost"], Z.cost("X30E", r["path"]))
        self.assertEqual(self.follows, [])

    def test_a_finish_row_replays_rvs_attempts_and_finishes_at_the_new_seeds(self):
        x = dict(attempts=[5, 6, 7], sol=[0, 1, 7, 100], routed=4, status="UNKNOWN", before=3)
        r = X._finish_body(("finish", "c", "OC", (2, 3)), x, source="fake")
        self.assertEqual(self.follows, [[5, 6, 7]])
        self.assertEqual(self.plans, [])
        self.assertEqual(self.envs[0].seen, [("env", 3.), ("z", 300., 2), ("z", 300., 3)])
        self.assertEqual(self.envs[0].final_det, 3.)
        self.assertEqual((r["type"], r["arm"], r["seeds"]), ("finish", "OC", [2, 3]))
        self.assertTrue(r["replay"]["attempts_same"])
        self.assertTrue(r["same_rv"])
        self.assertEqual((r["f3"]["routed"], r["f3"]["sol"]), (4, [0, 1, 7, 100]))
        self.assertEqual((r["state_runs"], r["replay"]["state_runs"], r["replay"]["visible"]), (3, 3, 3))
        self.assertEqual({k: (y["routed"], y["status"], y["solver_routed"], y["det"]) for k, y in r["f300"].items()},
                         {"2": (3 + 32, "FEASIBLE", 3 + 32, 300), "3": (3, "UNKNOWN", 0, 300)})
        self.assertEqual(r["f300"]["3"]["sol"], [0, 1, 7])
        self.assertEqual(r["rv"], dict(routed=4, status="UNKNOWN", before=3))
        self.assertEqual((r["runs"], r["budget"], r["start"]), (9, 5, 2))

    def test_a_replay_that_makes_other_attempts_or_another_solution_is_marked(self):
        x = dict(attempts=[5, 6, 7], sol=[0, 1], routed=2, status="UNKNOWN", before=2)
        r = X._finish_body(("finish", "c", "OC", (2, 3)), x, source="fake")
        self.assertFalse(r["same_rv"])
        with mock.patch.object(X.O, "follow", lambda env, order: St((5, 7), (0, 1, 7))):
            r = X._finish_body(("finish", "c", "OC", (2, 3)), dict(x, sol=[0, 1, 7, 100]), source="fake")
        self.assertFalse(r["replay"]["attempts_same"])
        self.assertTrue(r["same_rv"])

    def test_the_final_det_is_the_tasks(self):
        r = X._plan_body(("plan", "c", "L/X100", 1), {"sha256": "abc"}, source="fake", final=10)
        self.assertEqual(self.envs[0].seen, [("env", 3.), ("z", 10., 1)])
        self.assertEqual(r["f300"]["1"]["det"], 10)
        x = dict(attempts=[5], sol=[0, 1, 7], routed=3, status="UNKNOWN", before=3)
        r = X._finish_body(("finish", "c", "L/X", (2, 3)), x, source="fake", final=30)
        self.assertEqual(self.envs[1].seen, [("env", 3.), ("z", 30., 2), ("z", 30., 3)])

    def test_an_environment_whose_finish_is_not_det_3_stops(self):
        X.ENVS["fake"] = lambda cell: FakeEnv(cell, start_det=10.)
        with self.assertRaises(RuntimeError):
            X._plan_body(("plan", "c", "L/X100", 2), {"sha256": "abc"}, source="fake")
        with self.assertRaises(RuntimeError):
            X._finish_body(("finish", "c", "OC", (2, 3)), dict(attempts=[5]), source="fake")
        self.assertEqual((self.plans, self.follows), ([], []))

    def test_the_wrapper_dispatches_and_turns_a_worker_exit_into_an_error(self):
        r = X._task(("plan", "c", "L/X100", 2), {"sha256": "abc"}, "fake")
        self.assertEqual((r["type"], r["f300"]["1"]["det"]), ("plan", 300))
        r = X._task(("plan", "c", "L/X100", 2), {"sha256": "abc"}, "fake", 10)
        self.assertEqual(r["f300"]["1"]["det"], 10)
        r = X._task(("finish", "c", "OC", (2, 3)), dict(attempts=[5], sol=[0, 1, 7], routed=3, status="U", before=3),
                    "fake")
        self.assertEqual(r["type"], "finish")

        def die(cell):
            raise SystemExit(3)
        X.ENVS["fake"] = die
        with self.assertRaises(RuntimeError):
            X._task(("plan", "c", "L/X100", 2), {"sha256": "abc"}, "fake")


# ---------------------------------------------------------------- guards
class Guards(unittest.TestCase):
    def check(self, rows):
        return X.check_rows(rows, rv_rows(), oc_rows(), rw_rows())

    def test_a_good_run_passes_and_counts(self):
        rows = rows_of(alt)
        self.assertEqual(len(rows), 59)
        n = self.check(rows)
        self.assertEqual(n, {"mechanical": 38, "start": 38, "capped_plans": 76, "second_stage": 0, "finishes": 76 + 63,
                             "same_rv": 2 + 21, "same_rw": 2 + 21, "plan_rows": 38, "finish_rows": 21, "rows": 59})

    def test_a_missing_or_repeated_row_stops(self):
        rows = rows_of()
        for bad in (rows[1:], rows + rows[5:6], rows[:-1], [r for r in rows if r.get("seed") != 9]):
            with self.assertRaises(RuntimeError):
                self.check(bad)

    def test_an_illegal_or_over_budget_plan_stops(self):
        for hurt in (lambda r: r.update(valid=False), lambda r: r.update(attempts=[1, 2, 3, 4, 5, 6]),
                     lambda r: r.update(attempts=[1, 1]), lambda r: r["final_read"].update(legalized=1)):
            rows = rows_of()
            hurt(rows[3])
            with self.assertRaises(RuntimeError):
                self.check(rows)

    def test_another_start_refusal_planner_seed_or_cell_stops(self):
        for hurt in (lambda r: r.update(start_ids=[0, 2]), lambda r: r.update(refusal_hist={"OTHER": 1}),
                     lambda r: r.update(planner="X100"), lambda r: r.update(seed=6), lambda r: r.update(arm="L/X")):
            rows = rows_of()
            self.assertEqual((rows[30]["arm"], rows[30]["seed"]), ("L/X30E", 3))
            hurt(rows[30])
            with self.assertRaises(RuntimeError):
                self.check(rows)

    def test_seed_1_off_the_guard_cell_stops(self):
        r = prow(F3, "L/X100", 1, L6["L/X100"])
        with self.assertRaises(RuntimeError):
            X.check_plan(r, *self.maps())

    def maps(self):
        rv, _, rw = X.maps(rv_rows(), oc_rows(), rw_rows())
        return rv, rw

    def test_a_seed_or_planner_outside_the_arm_stops(self):
        rv, rw = self.maps()
        self.assertEqual(X.check_plan(prow(F3, "L/X30E", 3, 64), rv, rw)["mechanical"], 1)
        for hurt in (lambda r: r.update(seed=6), lambda r: r.update(planner="X100", cost=Z.cost("X100", r["path"]))):
            r = prow(F3, "L/X30E", 3, 64)
            hurt(r)
            with self.assertRaises(RuntimeError):
                X.check_plan(r, rv, rw)

    def test_a_capped_plan_over_the_budget_left_or_a_second_stage_below_its_first_stops(self):
        rows = rows_of()
        rows[5]["path"][1]["used"] = 46
        with self.assertRaises(RuntimeError):
            self.check(rows)
        rows = rows_of()
        rows[6]["path"][0].update(status2="FEASIBLE", used2=3, master=59, runs1=60)
        rows[6]["cost"] = Z.cost(rows[6]["planner"], rows[6]["path"])
        with self.assertRaises(RuntimeError):
            self.check(rows)
        rows[6]["path"][0].update(master=60)
        self.assertEqual(self.check(rows)["second_stage"], 1)

    def test_a_cost_that_is_not_the_calls_stops(self):
        rows = rows_of()
        rows[2]["cost"] += 1
        with self.assertRaises(RuntimeError):
            self.check(rows)
        rows = rows_of()
        rows[28]["path"][0]["cost"] = 99.
        with self.assertRaises(RuntimeError):
            self.check(rows)

    def test_a_missing_illegal_or_low_finish_or_another_own_finish_stops(self):
        for hurt in (lambda r: r.update(f300={}), lambda r: r["f300"].update({"2": r["f300"]["1"]}),
                     lambda r: r["f300"]["1"].update(legalized=1), lambda r: r["f300"]["1"].update(status="MODEL_INVALID"),
                     lambda r: r["f300"]["1"].update(routed=r["state_runs"] - 1), lambda r: r["f3"].update(sol=[7]),
                     lambda r: r["f3"].update(routed=r["routed"] + 1), lambda r: r["f3"].update(legalized=1),
                     lambda r: r["f3"].update(routed=r["state_runs"] - 1, sol=r["sol"][:-1]) or
                     r.update(routed=r["state_runs"] - 1, sol=r["sol"][:-1])):
            rows = rows_of()
            hurt(rows[7])
            with self.assertRaises(RuntimeError):
                self.check(rows)

    def test_the_guard_rows_must_be_rvs_rows_and_rws_finishes(self):
        for i in (0, 1):
            for hurt in (lambda r: r.update(attempts=r["attempts"][::-1]), lambda r: r.update(sol=r["sol"][:-1]),
                         lambda r: r["f300"]["1"].update(sol=list(range(1, 64))),
                         lambda r: r["f300"]["1"].update(routed=r["f300"]["1"]["routed"] + 1),
                         lambda r: r["f3"].update(sol=r["sol"] + [99])):
                rows = rows_of()
                hurt(rows[i])
                with self.assertRaises(RuntimeError):
                    self.check(rows)

    def test_a_finish_row_must_replay_rvs_and_rws_state(self):
        for hurt in (lambda r: r["replay"].update(attempts_same=False), lambda r: r.update(same_rv=False),
                     lambda r: r["f3"].update(routed=r["f3"]["routed"] + 1),
                     lambda r: r["replay"].update(state_runs=r["replay"]["state_runs"] + 1),
                     lambda r: r["replay"].update(visible=901), lambda r: r.update(seeds=[2, 4]),
                     lambda r: r["f300"].pop("3"), lambda r: r["f300"]["2"].update(legalized=1),
                     lambda r: r["f300"]["3"].update(status="MODEL_INVALID"),
                     lambda r: r["f300"]["3"].update(routed=r["state_runs"] - 1), lambda r: r.update(arm="L/X200")):
            rows = rows_of()
            self.assertEqual(rows[45]["type"], "finish")
            hurt(rows[45])
            with self.assertRaises(RuntimeError):
                self.check(rows)


# ---------------------------------------------------------------- draws and gate
class Draws(unittest.TestCase):
    def test_draws_take_seed_1_from_rw_and_the_rest_from_the_rows(self):
        rows = rows_of(alt, lambda c, a: (L6[a] + 1, L6[a] - 3))
        plan, fin = X.draws(rows, rw_rows())
        self.assertEqual(plan[(F3, "L/X100")], {s: v for s, v in enumerate(ALT, 1)})
        self.assertEqual(plan[(F5, "L/X30E")], {1: 64, 2: 64, 3: 64, 4: 64, 5: 64})
        self.assertEqual(fin[(F1, "OC")], {1: 70, 2: 71, 3: 67})
        self.assertEqual(fin[(F1, "L/X100")], {1: 63, 2: 64, 3: 60})
        self.assertEqual(sorted(plan), sorted((c, a) for c in CELLS for a in X.NOISE))
        self.assertEqual(sorted(fin), sorted((c, a) for c in CELLS for a in X.ROWS))

    def test_the_guard_rows_value_is_rws_not_its_own(self):
        rows = rows_of()
        rows[0]["f300"]["1"]["routed"] = 99
        plan, _ = X.draws(rows, rw_rows())
        self.assertEqual(plan[(F1, "L/X100")][1], 63)

    def test_means_average_plans_for_the_noise_arms_and_finishes_for_the_rest(self):
        rows = rows_of(alt, lambda c, a: (L6[a] + 3, L6[a] + 3))
        by = X.means(*X.draws(rows, rw_rows()))
        self.assertEqual(by[(F1, "L/X100")], 64.)
        self.assertEqual(by[(F1, "L/X30E")], 64.)
        self.assertEqual(by[(F1, "L/X")], 67.)
        self.assertEqual(by[(F1, "OC")], 72.)
        self.assertEqual(by[(F1, "Best6")], 67.)
        self.assertEqual(X.single(X.draws(rows, rw_rows())[1])[(F1, "Best6")], 65)

    def test_sd_k_star_and_rows(self):
        self.assertEqual(X.sd([3]), 0.)
        self.assertAlmostEqual(X.sd(ALT), 1.)
        for s, k in ((0., 1), (1.28, 1), (1.30, 2), (2.88, 5), (2.89, 6)):
            self.assertEqual(X.k_star(s, 3.), k, s)
        self.assertEqual([X.noise_row(k) for k in (1, 2, 5, 6, 40)], ["single", "mean", "mean", "cells", "cells"])

    def test_best_of_and_e_max(self):
        self.assertEqual(X.best_of([1, 2, 3], 1), 2.)
        self.assertAlmostEqual(X.best_of([3, 1, 2], 2), 8 / 3)
        self.assertEqual(X.best_of([1, 2, 3], 3), 3.)
        self.assertAlmostEqual(X.best_of([5, 5, 9, 1], 2), (5 * 1 + 5 * 2 + 9 * 3) / 6)
        self.assertAlmostEqual(X.e_max(1), 0., places=6)
        self.assertAlmostEqual(X.e_max(2), 1 / math.sqrt(math.pi), places=6)
        self.assertAlmostEqual(X.e_max(3), 1.5 / math.sqrt(math.pi), places=6)

    def test_s_interval(self):
        iv = X.s_interval({F1: 1., F3: 1., F5: 1.}, {F1: 9, F3: 9, F5: 9})
        self.assertAlmostEqual(iv["df"], 24.)
        self.assertAlmostEqual(iv["lo"], 1.40613, places=4)
        self.assertAlmostEqual(iv["hi"], 2.28020, places=4)
        iv = X.s_interval({F1: 2., F3: 0., F5: 0.}, {F1: 9, F3: 9, F5: 9})
        self.assertAlmostEqual(iv["df"], 8.)
        self.assertEqual(X.s_interval({F1: 0.}, {F1: 9}), dict(lo=0., hi=0., df=None))


class Gate(unittest.TestCase):
    def run_gate(self, pv=flat, fv=None, gate_cells=(5, 5, 5), spread=lambda c, i: 0):
        rows = rows_of(pv, fv)
        return X.gate(rows, rv_rows(), oc_rows(), rw_rows(), rw_gate(gate_cells), ry_rows(spread), ry_gate())

    def test_no_plan_noise_is_single(self):
        g = self.run_gate()
        self.assertEqual((g["decision"], g["K_star"], g["S"], g["theta"]), ("single", 1, 0., 3.))
        self.assertEqual(g["checks"], {"single": True, "mean": False, "room": True})

    def test_sd_1_on_each_cell_is_mean_with_k_2(self):
        g = self.run_gate(alt)
        self.assertAlmostEqual(g["S"], math.sqrt(3))
        for c in CELLS:
            self.assertAlmostEqual(g["s_cells"][c], 1.)
        self.assertEqual((g["decision"], g["K_star"]), ("mean", 2))
        self.assertEqual(g["checks"], {"single": False, "mean": True, "room": True})
        self.assertEqual((g["sums"]["L/X100"], g["sums"]["L/X"], g["sums"]["Best6"], g["sums"]["OC"]),
                         (192., 195., 195., 210.))

    def test_sd_7_is_cells(self):
        g = self.run_gate(wide)
        self.assertAlmostEqual(g["S"], 7 * math.sqrt(3))
        self.assertEqual((g["decision"], g["K_star"]), ("cells", 89))
        self.assertEqual(g["checks"], {"single": False, "mean": False, "room": True})

    def test_x30es_noise_does_not_move_the_decision(self):
        def x30e(cell, arm, seed):
            return (64, 50, 78, 50, 78)[seed - 1] if arm == "L/X30E" else L6[arm]
        g = self.run_gate(x30e)
        self.assertEqual((g["decision"], g["K_star"]), ("single", 1))
        self.assertEqual(g["cells"][F1]["L/X30E"], 64.)

    def test_room_holds_and_thin_by_means(self):
        g = self.run_gate(alt)
        self.assertEqual(g["room"], "room-holds")
        self.assertEqual(g["Rr_mu"]["cells"], [5., 5., 5.])
        self.assertEqual(g["best6_arm"], {c: "L/X" for c in CELLS})
        self.assertEqual(g["Rr_1"]["cells"], [5, 5, 5])
        g = self.run_gate(alt, lambda c, a: (63, 64) if a == "OC" else (None, None))
        self.assertAlmostEqual(g["cells"][F1]["OC"], 197 / 3)
        self.assertEqual(g["room"], "room-thin")
        self.assertFalse(g["checks"]["room"])

    def test_room_needs_one_percent_and_a_positive_lower_bound(self):
        g = self.run_gate(alt, lambda c, a: (64, 64) if a == "OC" else (None, None))
        self.assertEqual(g["Rr_mu"]["sum"], 3.)
        self.assertEqual(g["room"], "room-holds")
        g = self.run_gate(alt, lambda c, a: ((59, 60) if c == F5 else (67, 67)) if a == "OC" else (None, None))
        self.assertEqual(g["Rr_mu"]["cells"], [3., 3., -2.])
        self.assertGreaterEqual(g["Rr_mu"]["rel"], X.TH)
        self.assertLess(g["Rr_mu"]["lower"], 0)
        self.assertEqual(g["room"], "room-thin")

    def test_a_noise_arm_above_the_rest_by_its_mean_is_best6(self):
        g = self.run_gate(lambda c, a, s: 70 if a == "L/X100" else L6[a])
        self.assertAlmostEqual(g["cells"][F1]["Best6"], (63 + 8 * 70) / 9)
        self.assertEqual(g["best6_arm"][F1], "L/X100")
        self.assertEqual(g["readings"]["Rr_finish_means"]["cells"], [5., 5., 5.])

    def test_the_single_draws_must_give_rws_rr(self):
        with self.assertRaises(RuntimeError):
            self.run_gate(gate_cells=(5, 5, 6))

    def test_the_gate_writes_as_json(self):
        g = self.run_gate(alt)
        json.dumps(g)


class Readings(unittest.TestCase):
    def setUp(self):
        rows = rows_of(noisy, lambda c, a: (L6[a] + 2, L6[a] - 2) if a != "L/X100" else (None, None))
        self.g = X.gate(rows, rv_rows(), oc_rows(), rw_rows(), rw_gate(), ry_rows(lambda c, i: 3 * (i % 2)), ry_gate())
        self.r = self.g["readings"]

    def test_stats_of_each_arm(self):
        x = self.r["stats"][f"{F3} L/X100"]
        self.assertEqual((x["plan_n"], x["plan_mean"], x["plan_min"], x["plan_max"]), (9, 64., 63, 65))
        self.assertAlmostEqual(x["plan_sd"], 1.)
        self.assertEqual((x["seed1"], x["seed1_above"], x["seed1_below"]), (63, 5, 0))
        y = self.r["stats"][f"{F3} OC"]
        self.assertEqual((y["finish_mean"], y["finish_sd"]), (70., 2.))
        self.assertNotIn("plan_n", y)

    def test_the_variance_split(self):
        c = self.r["split"]["cells"][F3]
        self.assertAlmostEqual(c["finish_var"], 4 * 6 / 7)
        self.assertAlmostEqual(c["x100_var"], 1.)
        self.assertAlmostEqual(c["x100_plan_var"], 1. - 4 * 6 / 7)
        self.assertAlmostEqual(c["x30e_var"], 1.2)

    def test_seed_1s_place_and_the_interval(self):
        self.assertEqual(self.r["seed1"]["L/X100"], dict(sum=189, mean_sum=192.))
        self.assertEqual(self.r["seed1"]["L/X30E"]["sum"], 192)
        self.assertAlmostEqual(self.r["seed1"]["L/X30E"]["mean_sum"], 3 * 64.8)
        iv = self.r["S_interval"]
        self.assertAlmostEqual(iv["df"], 24.)
        self.assertEqual((iv["K_lo"], iv["K_hi"]), (X.k_star(iv["lo"], 3.), X.k_star(iv["hi"], 3.)))

    def test_rys_spread_against_the_noise(self):
        ry = self.r["ry"]
        c = ry["cells"][F1]
        self.assertEqual((c["n"], c["mean"]), (16, 64.5))
        self.assertAlmostEqual(c["sd"], math.sqrt(2.4))
        self.assertAlmostEqual(c["lam"], 2.4)
        self.assertAlmostEqual(ry["pooled"]["lam"], 2.4)
        self.assertEqual(ry["pooled"]["df"], [45, 24])
        self.assertAlmostEqual(ry["pooled"]["f95"], 1.876, places=3)
        self.assertEqual(ry["mean_sum"], dict(ry=193.5, x100=192.))
        f = ry["folds"][F3]
        self.assertEqual((f["candidates"], f["train_gain"], f["heldout_gain"]), (18, 28, -10))
        self.assertAlmostEqual(f["noise_gain"], X.e_max(18) * math.sqrt(2))

    def test_the_best_of_k_curve(self):
        b = self.r["best_of"]
        x = b["L/X100"]["curve"]
        self.assertEqual(sorted(x, key=int), [str(k) for k in range(1, 10)])
        self.assertAlmostEqual(x["1"]["runs"], 192.)
        self.assertEqual(x["9"]["runs"], 195)
        self.assertAlmostEqual(x["1"]["minus_best6"], 192. - 195)
        self.assertEqual(x["9"]["minus_oc"], 195 - 210)
        self.assertEqual(b["L/X100"]["plan_cost"], 3 * 200.)
        self.assertEqual(b["L/X30E"]["plan_cost"], 3 * (4 * 60. + 200.) / 5)
        self.assertEqual(x["2"]["cost"], 2 * (3 * 200. + 300 * 3))
        y = b["L/X30E"]["curve"]
        self.assertEqual(sorted(y, key=int), [str(k) for k in range(1, 6)])
        self.assertAlmostEqual(y["1"]["runs"], 3 * 64.8)
        self.assertEqual(y["5"]["runs"], 3 * 66)
        self.assertEqual(b["refs"], dict(Best6=195, OC=210, Best6_mu=195.))

    def test_cells_needed(self):
        n = self.r["cells_needed"]
        self.assertAlmostEqual(n["s_rms"], 1.)
        self.assertEqual(n["theta_cell"], 1.)
        self.assertEqual(n["K"], {"3": 2, "6": 1, "9": 1, "12": 1})
        self.assertEqual(n["single_cells"], 6)

    def test_rr_by_finish_means_and_the_plans(self):
        self.assertEqual(self.r["Rr_finish_means"]["cells"], [5., 5., 5.])
        p = self.r["plans"][f"{F5} L/X100 4"]
        self.assertEqual((p["made"], p["with_seed1"], p["with_oc"], p["f300"], p["calls"]), (4, 2, 1, 65, 2))
        self.assertEqual(self.r["plans"][f"{F1} L/X100 1"]["with_seed1"], 3)
        t = self.r["time"]
        self.assertEqual((t["plan"]["rows"], t["finish"]["rows"]), (38, 21))
        self.assertEqual(t["finish"]["f300_status"], {"FEASIBLE": 42})


# ---------------------------------------------------------------- the pool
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
        if len(self.sent) >= 100:                               # 59 at most; a runaway queue fails, not hangs
            raise RuntimeError("runaway queue")
        self.sent.append(args[0])
        self.flight.append(args[0])
        self.most_heavy = max(self.most_heavy, sum(X.heavy(t) for t in self.flight))
        self.most = max(self.most, len(self.flight))
        return Done(fn, args, self, self.lag if X.heavy(args[0]) else 0)

    def terminate(self):
        self.terminated = True


class Pool(unittest.TestCase):
    def run_pool(self, pv=alt, workers=4, limit_s=X.LIMIT_S, hurt=None, lag=0, max_heavy=X.MAX_HEAVY, source="rv"):
        self.infos, sleeps = [], []

        def sleep(s):                                           # a queue that never empties fails, not hangs
            sleeps.append(s)
            if len(sleeps) > 5000:
                raise RuntimeError("runaway loop")

        def task(t, info, source):
            self.infos.append((t, info, source))
            if t[0] == "plan":
                _, c, a, s = t
                r = prow(c, a, s, L6[a] if s == 1 else pv(c, a, s))
            else:
                r = frow(t[1], t[2])
            if hurt:
                hurt(r)
            return r
        self.pool = FakePool(lag)
        self.out = Path(tempfile.mkdtemp())
        q = {c: {"sha256": c} for c in CELLS}
        with mock.patch("builtins.print"), mock.patch.object(X.time, "sleep", sleep):
            return X.run_tasks(self.out, q, rv_rows(), oc_rows(), rw_rows(), workers=workers, limit_s=limit_s,
                               source=source, task_fn=task, pool=self.pool, poll=0., max_heavy=max_heavy)

    def test_the_pool_sends_the_queue_in_order_and_sorts_the_rows(self):
        rows = self.run_pool()
        self.assertEqual(self.pool.sent, X.tasks())
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])
        self.assertEqual(X.check_rows(rows, rv_rows(), oc_rows(), rw_rows())["rows"], 59)

    def test_a_plan_gets_its_cells_q_and_a_finish_gets_rvs_row(self):
        self.run_pool()
        t, info, source = self.infos[2]
        self.assertEqual((t, info, source), (("plan", F3, "L/X100", 2), {"sha256": F3}, "rv"))
        t, info, source = next(x for x in self.infos if x[0] == ("finish", F5, "OC", (2, 3)))
        self.assertEqual((info["attempts"], info["routed"]), ([3, 4, 5], 68))
        t, info, source = next(x for x in self.infos if x[0] == ("finish", F3, "L/X30", (2, 3)))
        self.assertEqual((info["attempts"], info["routed"]), ([2, 3, 9], 53))
        self.run_pool(source="ru")
        self.assertEqual({x[2] for x in self.infos}, {"ru"})

    def test_no_more_than_two_heavy_plans_are_in_flight(self):
        rows = self.run_pool(lag=10)
        self.assertEqual(self.pool.most_heavy, 2)
        self.assertEqual(sorted(X.key(t) for t in self.pool.sent), sorted(X.key(t) for t in X.tasks()))
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])
        self.run_pool(lag=10, max_heavy=4)
        self.assertGreater(self.pool.most_heavy, 2)
        self.run_pool(lag=10, max_heavy=1)
        self.assertEqual(self.pool.most_heavy, 1)
        with self.assertRaises(ValueError):
            self.run_pool(max_heavy=0)

    def test_no_more_than_the_workers_are_in_flight(self):
        for workers in (1, 3, 4):
            self.run_pool(lag=10, workers=workers)
            self.assertEqual(self.pool.most, workers)

    def test_one_worker_keeps_the_same_rows(self):
        self.assertEqual(self.run_pool(workers=1), self.run_pool())

    def test_a_bad_row_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if r["type"] == "plan" and r["cell"] == F5 and r["seed"] == 3:
                r["valid"] = False
        with self.assertRaises(RuntimeError):
            self.run_pool(hurt=hurt)
        self.assertTrue(self.pool.terminated)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual((part[-1]["cell"], part[-1]["seed"]), (F5, 3))

    def test_a_bad_guard_row_stops_first(self):
        def hurt(r):
            if r["type"] == "plan" and r["seed"] == 1:
                r["attempts"] = r["attempts"][::-1]
        with self.assertRaises(RuntimeError):
            self.run_pool(hurt=hurt)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), 1)

    def test_a_worker_error_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if r["type"] == "finish" and r["cell"] == F3 and r["arm"] == "L/X30":
                raise RuntimeError("worker")
        with self.assertRaises(RuntimeError):
            self.run_pool(hurt=hurt)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), 39)
        self.assertEqual((part[-1]["type"], part[-1]["arm"]), ("finish", "L/base"))

    def test_s3_stops_past_the_limit(self):
        with self.assertRaisesRegex(RuntimeError, "S3"):
            self.run_pool(limit_s=-1.)
        self.assertTrue((self.out / "rows.partial.json").exists())


if __name__ == "__main__":
    unittest.main()
