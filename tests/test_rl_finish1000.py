"""SA: the driver of the finish's strength and noise at 500 runs (scripts/rl_finish1000.py): its constants, tasks, pins
and preserve set, the heavy limit, the worker, the guards, the draws, the gate's three rows and its reproduction of RZ,
the readings, and the pool. The seeded finish is rl/gen_pnoise.py's (tests/test_gen_pnoise.py); RZ's draws, means and
statistics are scripts/rl_noise500.py's (tests/test_rl_noise500.py)."""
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
import rl_finish1000 as X

N, S, T = X.N, X.S, X.T
CELLS = X.RV500
F1, F3, F5 = CELLS
RUNS = {c: 100 for c in CELLS}                                  # theta = 3 runs
L6 = {"L/base": 60, "L/X30": 55, "L/X30H": 62, "L/X30E": 64, "L/X100": 63, "L/X": 65, "OC": 70}   # F300 at seed 1
ALT = (63, 65, 63, 65, 63, 65, 63, 65, 64)                     # X100's det-300 plan seeds 1-9: sd 1 (RZ's K* 2)


# ---------------------------------------------------------------- inputs (RV, RW, RZ)
def rung(det, v, sol=None, status=None):
    return dict(det=det, routed=v, status=status or ("UNKNOWN" if det == X.BASE_DET else "FEASIBLE"),
                solver_routed=v, bound=None, wall=float(det), total_s=det + 5., legalized=0,
                sol=list(range(v)) if sol is None else list(sol))


def att(cell, arm):
    return [1, 2, 3] if arm == "OC" else [2, 3, 9] if cell == F3 else [1, 2, 4]


def rv_rows():
    return [dict(cell=c, arm=a, start_ids=[0, 1], attempts=att(c, a), sol=list(range(L6[a] - 2)), routed=L6[a] - 2,
                 before_final_read=L6[a] - 2, final_read=dict(status="UNKNOWN", legalized=0), budget=5, runs=RUNS[c],
                 cost=200.) for c in CELLS for a in X.L_ARMS]


def oc_rows():
    return [dict(cell=c, arm="OC", attempts=att(c, "OC"), sol=list(range(L6["OC"] - 2)), routed=L6["OC"] - 2,
                 before_final_read=L6["OC"] - 2, final_read=dict(status="UNKNOWN", legalized=0), budget=5,
                 runs=RUNS[c]) for c in CELLS]


def rw_rows():
    return [dict(cell=c, arm=a, runs=RUNS[c], rungs={"3": rung(3, L6[a] - 2), "300": rung(300, L6[a])},
                 replay=dict(state_runs=L6[a] - 3, visible=900, attempts_same=True)) for c in CELLS for a in X.ROWS]


def z300(cell, arm, p):
    """RZ's F300 of a plan state (finish seed 1)."""
    return ALT[p - 1] if arm == "L/X100" else L6[arm]


def rz_rows(f2=lambda c, a: L6[a], f3=lambda c, a: L6[a]):
    out = [dict(type="plan", cell=F1, arm=a, seed=1, attempts=att(F1, a), state_runs=L6[a] - 2, visible_n=900,
                f3=rung(3, L6[a] - 2), f300={"1": rung(300, L6[a])}) for a in X.NOISE]
    for a in X.NOISE:
        out += [dict(type="plan", cell=c, arm=a, seed=p, attempts=[1, 2, 3, 60 + p], state_runs=50 + p,
                     visible_n=800 + p, f3=rung(3, 52 + p, sol=range(100, 152 + p)), f300={"1": rung(300, z300(c, a, p))})
                for p in X.PLAN_SEEDS[a][1:] for c in CELLS]
    out += [dict(type="finish", cell=c, arm=a, f300={"2": rung(300, f2(c, a)), "3": rung(300, f3(c, a))})
            for c in CELLS for a in X.ROWS]
    return out


def rz_gate_of(zr=None, plan_cost=1230.):
    """RZ's gate fields the SA gate reproduces, computed the way rl_noise500.gate does."""
    zr = rz_rows() if zr is None else zr
    plan, fin = N.draws(zr, rw_rows())
    s = {c: N.sd(plan[(c, "L/X100")].values()) for c in CELLS}
    s_sum = math.sqrt(sum(v * v for v in s.values()))
    by = N.means(plan, fin)
    fm = X.rowwise(fin, CELLS, X.np.mean)
    rr = {"Rr": ("OC", "Best6")}
    return {"S": s_sum, "K_star": N.k_star(s_sum, 3.), "Rr_mu": T._diffs(by, RUNS, CELLS, rr)["Rr"],
            "Rr_1": T._diffs(N.single(fin), RUNS, CELLS, rr)["Rr"],
            "readings": {"Rr_finish_means": T._diffs(fm, RUNS, CELLS, rr)["Rr"],
                         "best_of": {"L/X100": {"plan_cost": plan_cost}, "L/X30E": {"plan_cost": 1374.}}}}


def vis(extra=4):
    return {c: {"visible": {a: {"V": L6[a] + extra, "by": "FEASIBLE"} for a in X.ROWS}} for c in CELLS}


XS = X.sources(rv_rows(), oc_rows(), rw_rows(), rz_rows())


# ---------------------------------------------------------------- this round's rows
def flat(k):
    """F1000 of a task: two runs over RW's / RZ's F300 of the same state."""
    kind, c, a, s = k
    return (L6[a] if kind == "rv" else z300(c, a, s)) + 2


def srow(k, v=None):
    kind, c, a, s = k
    x = XS[k]
    v = flat(k) if v is None else v
    return dict(type=kind, cell=c, arm=a, seed=s if kind == "rv" else 1, plan_seed=1 if kind == "rv" else s,
                runs=RUNS[c], budget=5, start=40,
                replay=dict(attempts_same=True, accepted=3, refused=0, visible=x["visible"],
                            state_runs=x["state_runs"], replay_s=1.),
                state_runs=x["state_runs"], f3=rung(3, x["routed"], sol=x["sol"]), same_f3=True,
                f1000=rung(1000, v), finish_s=1000., task_s=1010., peak_mb=100)


def proto(val=flat):
    return {k: (val(k), X.digest(range(val(k)))) for k in X.PROTO}


def rows_of(val=flat):
    return [srow(k, val(k)) for k in X.tasks(proto=proto(val))]


def x100(seq):
    """F1000 values: X100's plan seeds 1-9 from seq (seed 1 is the rv state at finish seed 1), the rest flat."""
    def val(k):
        kind, c, a, s = k
        if a == "L/X100" and (kind == "rz" or s == 1):
            return seq[(s if kind == "rz" else 1) - 1]
        return flat(k)
    return val


# ---------------------------------------------------------------- driver
class Driver(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(X.CELLS, ("f5-n500-s9", "f3-n500-s9", "f1-n500-s9"))
        self.assertEqual(X.RV500, ("f1-n500-s9", "f3-n500-s9", "f5-n500-s9"))
        self.assertEqual((X.HEAVY_CELL, X.MAX_HEAVY, X.ARM_WORKERS), ("f5-n500-s9", 3, 6))
        self.assertEqual(X.PLAN_SEEDS, {"L/X100": tuple(range(1, 10)), "L/X30E": (1, 2, 3, 4, 5)})
        self.assertEqual(X.FINISH_SEEDS, (1, 2, 3))
        self.assertEqual(X.NOISE, ("L/X100", "L/X30E"))
        self.assertEqual(X.L_ARMS, ("L/base", "L/X30", "L/X30H", "L/X30E", "L/X100", "L/X"))
        self.assertEqual(X.ROWS, X.L_ARMS + ("OC",))
        self.assertEqual((X.BASE_DET, X.PRIMARY, X.FINAL, X.DETS), (3, 300, 1000, (300, 1000)))
        self.assertEqual((X.LIMIT_S, X.TH, X.Z_ONE, X.K_MAX), (28 * 3600, .01, 1.645, 5))
        self.assertEqual(X.STATUSES, ("OPTIMAL", "FEASIBLE", "UNKNOWN"))
        self.assertEqual((X.RV_OUT, X.RW_OUT, X.RZ_OUT),
                         tuple(ROOT / d for d in ("build/rv-scale500", "build/rw-finish500", "build/rz-noise500")))
        self.assertEqual(X.RZ_FILES, ("rows.json", "gate.json", "run.json", "inputs.json"))
        self.assertEqual(X.ENVS, {"rv": S.env_of, "ru": S.RS.env_of})
        self.assertEqual(X.KS_CELLS, (3, 6, 9, 12))

    def test_the_prototype_is_four_set_end_states(self):
        self.assertEqual(list(X.PROTO), [("rv", F5, "OC", 1), ("rv", F1, "L/X100", 1), ("rz", F1, "L/X100", 3),
                                         ("rv", F3, "OC", 1)])
        for routed, d in X.PROTO.values():
            self.assertIsInstance(routed, int)
            self.assertRegex(d, r"^[0-9a-f]{16}$")
        self.assertEqual(list(X.PROTO.values()), [(330, "440dee1b8cd4b3da"), (339, "4f469773ba26fd96"),
                                                  (350, "507f9bda9a0d6fd2"), (365, "60094b603b45c159")])

    def test_tasks_put_the_prototype_first_then_each_cell(self):
        ts = X.tasks()
        self.assertEqual(len(ts), 99)
        self.assertEqual(len(set(ts)), 99)
        self.assertEqual(ts[:4], list(X.PROTO))
        self.assertEqual(ts[4:10], [("rv", F5, a, 1) for a in X.ROWS if a != "OC"])
        self.assertEqual(ts[10:24], [("rv", F5, a, s) for s in (2, 3) for a in X.ROWS])
        self.assertEqual(ts[24:36], [("rz", F5, "L/X100", p) for p in range(2, 10)]
                         + [("rz", F5, "L/X30E", p) for p in range(2, 6)])
        self.assertEqual(ts[36], ("rv", F3, "L/base", 1))
        self.assertEqual(ts[68:], [("rv", F1, a, s) for s in (1, 2, 3) for a in X.ROWS if (a, s) != ("L/X100", 1)]
                         + [("rz", F1, "L/X100", p) for p in (2, 4, 5, 6, 7, 8, 9)]
                         + [("rz", F1, "L/X30E", p) for p in range(2, 6)])
        self.assertEqual(sum(t[0] == "rv" for t in ts), 63)
        self.assertEqual(sum(t[0] == "rz" for t in ts), 36)
        self.assertEqual(X.tasks(cells=(F3,), proto={}), [("rv", F3, a, s) for s in (1, 2, 3) for a in X.ROWS]
                         + [("rz", F3, a, p) for a in X.NOISE for p in X.PLAN_SEEDS[a][1:]])
        self.assertEqual(X.tasks(cells=(F3,))[0], ("rv", F3, "OC", 1))

    def test_a_rows_key_is_its_tasks(self):
        self.assertEqual(X.key(srow(("rv", F3, "OC", 2))), ("rv", F3, "OC", 2))
        self.assertEqual(X.key(srow(("rz", F5, "L/X30E", 4))), ("rz", F5, "L/X30E", 4))
        self.assertEqual(srow(("rz", F5, "L/X30E", 4))["seed"], 1)

    @frozen.needs("m0b")
    def test_pins_hold_rzs_outputs_and_the_code(self):
        names = [X.rel(p) for p in X.pin_paths()]
        for p in N.pin_paths():
            self.assertIn(X.rel(p), names)
        for n in ("rows.json", "gate.json", "run.json", "inputs.json"):
            self.assertIn(f"build/rz-noise500/{n}", names)
        for n in ("build/rv-scale500/visible.json", "build/rw-finish500/finish.json", "scripts/rl_noise500.py",
                  "scripts/rl_finish1000.py", "rl/gen_pnoise.py", "rl/gen_env.py"):
            self.assertIn(n, names)
        self.assertEqual(len(names), len(set(names)))

    def test_preserve_holds_rzs_output(self):
        self.assertTrue(set(N.PRESERVE) < set(X.PRESERVE))
        self.assertIn(ROOT / "build/rz-noise500", X.PRESERVE)
        self.assertNotIn(ROOT / "build/as1", X.PRESERVE)

    def test_sources_take_rvs_rows_rws_replays_and_rzs_plan_rows(self):
        self.assertEqual(set(XS), set(X.tasks()))
        x = XS[("rv", F3, "L/X30", 2)]
        self.assertEqual(x, dict(attempts=[2, 3, 9], sol=list(range(53)), routed=53, state_runs=52, visible=900))
        self.assertEqual(XS[("rv", F5, "OC", 1)]["attempts"], [1, 2, 3])
        x = XS[("rz", F5, "L/X100", 7)]
        self.assertEqual(x, dict(attempts=[1, 2, 3, 67], sol=list(range(100, 159)), routed=59, state_runs=57,
                                 visible=807))
        self.assertNotIn(("rz", F1, "L/X100", 1), XS)

    def test_digest(self):
        self.assertEqual(X.digest([3, 1, 2]), X.hashlib.sha256(b"3,1,2").hexdigest()[:16])
        self.assertNotEqual(X.digest([1, 2, 3]), X.digest([3, 2, 1]))


class Heavy(unittest.TestCase):
    def test_every_task_on_the_heavy_cell_is_heavy(self):
        self.assertTrue(X.heavy(("rv", F5, "OC", 2)))
        self.assertTrue(X.heavy(("rz", F5, "L/X30E", 4)))
        self.assertFalse(X.heavy(("rv", F3, "OC", 2)))

    def test_a_heavy_task_waits_while_three_are_in_flight(self):
        q = [("rv", F5, "L/X", 2), ("rv", F1, "L/X", 2), ("rz", F5, "L/X100", 2)]
        three = {1: ("rv", F5, "OC", 1), 2: ("rv", F5, "OC", 2), 3: ("rz", F5, "L/X30E", 3)}
        self.assertEqual(X.next_task(q, three), ("rv", F1, "L/X", 2))
        self.assertIsNone(X.next_task(q, three))
        self.assertEqual(X.next_task(q, {1: three[1], 2: three[2]}), ("rv", F5, "L/X", 2))
        self.assertEqual(q, [("rz", F5, "L/X100", 2)])


# ---------------------------------------------------------------- worker
class St:
    def __init__(self, attempted=(), sol=(0, 1)):
        self.attempted, self.accepted, self.refused, self.sol = tuple(attempted), tuple(attempted), (), tuple(sol)


class FakeEnv:
    """A cell whose own finish (F3) routes one run more than the state."""
    def __init__(self, cell, start_det=3.):
        self.cell, self.final_det, self.budget = cell, start_det, 5
        self.initial = St()
        self.dc = types.SimpleNamespace(runs=list(range(9)))
        self.seen = []

    def visible(self, st):
        return set(st.sol) | {50}

    def finish(self, st):
        self.seen.append(("env", self.final_det))
        fin = St(st.attempted, st.sol + (100,))
        return fin, dict(status="FEASIBLE", routed=len(fin.sol), bound=None, wall=self.final_det, legalized=0,
                         total_s=self.final_det + 1)


class Worker(unittest.TestCase):
    def setUp(self):
        self.envs, self.follows = [], []
        old = dict(X.ENVS)
        self.addCleanup(lambda: (X.ENVS.clear(), X.ENVS.update(old)))

        def make(cell):
            e = FakeEnv(cell)
            self.envs.append(e)
            return e
        X.ENVS["fake"] = make

        def fake_finish(env, st, seed):
            env.seen.append(("z", env.final_det, seed))
            if seed == 3:                                       # the solve finds nothing: the state's solution stays
                return St(st.attempted, st.sol), dict(status="UNKNOWN", routed=0, bound=None, wall=env.final_det,
                                                      legalized=0, total_s=env.final_det + 2)
            extra = int(env.final_det) // 100 + seed
            fin = St(st.attempted, st.sol + tuple(200 + i for i in range(extra)))
            return fin, dict(status="FEASIBLE", routed=len(fin.sol), bound=None, wall=env.final_det, legalized=0,
                             total_s=env.final_det + 2)

        def follow(env, order):
            self.follows.append(list(order))
            return St(order, (0, 1, 7))
        for name, new in (("Z", types.SimpleNamespace(finish=fake_finish)),
                          ("O", types.SimpleNamespace(follow=follow))):
            p = mock.patch.object(X, name, new)
            p.start()
            self.addCleanup(p.stop)

    def test_an_rv_row_replays_and_finishes_at_its_seed_and_det_1000(self):
        x = dict(attempts=[5, 6, 7], sol=[0, 1, 7, 100], routed=4)
        r = X._body(("rv", "c", "OC", 2), x, source="fake")
        self.assertEqual(self.follows, [[5, 6, 7]])
        self.assertEqual(self.envs[0].seen, [("env", 3.), ("z", 1000., 2)])
        self.assertEqual(self.envs[0].final_det, 3.)
        self.assertEqual((r["type"], r["cell"], r["arm"], r["seed"], r["plan_seed"]), ("rv", "c", "OC", 2, 1))
        self.assertTrue(r["replay"]["attempts_same"])
        self.assertTrue(r["same_f3"])
        self.assertEqual((r["f3"]["routed"], r["f3"]["det"], r["f3"]["sol"]), (4, 3, [0, 1, 7, 100]))
        self.assertEqual((r["state_runs"], r["replay"]["state_runs"], r["replay"]["visible"]), (3, 3, 4))
        self.assertEqual((r["f1000"]["routed"], r["f1000"]["det"], r["f1000"]["status"]), (3 + 12, 1000, "FEASIBLE"))
        self.assertEqual(r["f1000"]["sol"], [0, 1, 7] + list(range(200, 212)))
        self.assertEqual((r["runs"], r["budget"], r["start"]), (9, 5, 2))
        self.assertIn("finish_s", r)
        self.assertIn("peak_mb", r)

    def test_an_rz_row_finishes_at_seed_1_and_keeps_its_master_seed(self):
        x = dict(attempts=[5, 9], sol=[0, 1, 7, 100], routed=4)
        r = X._body(("rz", "c", "L/X30E", 4), x, source="fake")
        self.assertEqual(self.envs[0].seen, [("env", 3.), ("z", 1000., 1)])
        self.assertEqual((r["type"], r["seed"], r["plan_seed"]), ("rz", 1, 4))
        self.assertEqual(r["f1000"]["routed"], 3 + 11)
        self.assertTrue(r["replay"]["attempts_same"])

    def test_a_replay_that_does_not_make_the_attempts_is_marked(self):
        def short(env, order):
            return St(list(order)[:-1], (0, 1, 7))
        with mock.patch.object(X, "O", types.SimpleNamespace(follow=short)):
            r = X._body(("rv", "c", "OC", 1), dict(attempts=[5, 6, 7], sol=[0, 1, 7, 100], routed=4), source="fake")
        self.assertFalse(r["replay"]["attempts_same"])
        with self.assertRaises(RuntimeError):
            X.check_row(dict(r, cell=F3), XS, proto={})

    def test_a_finish_that_finds_nothing_keeps_the_state(self):
        r = X._body(("rv", "c", "L/X", 3), dict(attempts=[5, 6, 7], sol=[0, 1, 7, 100], routed=4), source="fake")
        self.assertEqual((r["f1000"]["routed"], r["f1000"]["solver_routed"], r["f1000"]["status"]), (3, 0, "UNKNOWN"))
        self.assertEqual(r["f1000"]["sol"], [0, 1, 7])

    def test_another_solution_is_marked_and_the_det_is_the_tasks(self):
        r = X._body(("rv", "c", "L/X", 1), dict(attempts=[5, 6, 7], sol=[0, 1], routed=2), source="fake", final=10)
        self.assertFalse(r["same_f3"])
        self.assertEqual(self.envs[0].seen, [("env", 3.), ("z", 10., 1)])
        self.assertEqual((r["f1000"]["det"], r["f1000"]["routed"]), (10, 4))

    def test_an_environment_whose_finish_is_not_det_3_stops(self):
        X.ENVS["fake"] = lambda cell: FakeEnv(cell, start_det=10.)
        with self.assertRaises(RuntimeError):
            X._body(("rv", "c", "OC", 1), dict(attempts=[5]), source="fake")
        self.assertEqual(self.follows, [])

    def test_the_wrapper_turns_a_worker_exit_into_an_error(self):
        r = X._task(("rv", "c", "OC", 1), dict(attempts=[5], sol=[0, 1, 7, 100], routed=4), "fake")
        self.assertEqual((r["type"], r["f1000"]["det"]), ("rv", 1000))
        r = X._task(("rv", "c", "OC", 1), dict(attempts=[5], sol=[0, 1, 7, 100], routed=4), "fake", 30)
        self.assertEqual(r["f1000"]["det"], 30)

        def die(cell):
            raise SystemExit(3)
        X.ENVS["fake"] = die
        with self.assertRaises(RuntimeError):
            X._task(("rv", "c", "OC", 1), dict(attempts=[5]), "fake")


# ---------------------------------------------------------------- guards
class Guards(unittest.TestCase):
    def check(self, rows, val=flat):
        return X.check_rows(rows, XS, proto=proto(val))

    def test_a_good_run_passes_and_counts(self):
        n = self.check(rows_of())
        self.assertEqual(n, {"attempts": 99, "same_f3": 99, "same_state": 99, "finishes": 198, "prototype": 4,
                             "rv_rows": 63, "rz_rows": 36, "rows": 99})

    def test_a_missing_repeated_or_extra_row_stops(self):
        rows = rows_of()
        extra = srow(("rv", F3, "OC", 3))
        extra["seed"] = 4
        for bad in (rows[1:], rows + rows[5:6], rows[:-1], rows[:-1] + rows[:1]):
            with self.assertRaises(RuntimeError):
                self.check(bad)
        with self.assertRaises(RuntimeError):
            X.check_row(extra, XS, proto={})

    def test_each_guard_stops_its_row(self):
        hurts = (lambda r: r["replay"].update(attempts_same=False), lambda r: r.update(same_f3=False),
                 lambda r: r["f3"].update(routed=r["f3"]["routed"] + 1),
                 lambda r: r["replay"].update(state_runs=r["replay"]["state_runs"] + 1),
                 lambda r: r.update(state_runs=r["state_runs"] + 1), lambda r: r["replay"].update(visible=1),
                 lambda r: r["f3"].update(det=10), lambda r: r["f1000"].update(det=300),
                 lambda r: r["f1000"].update(legalized=1), lambda r: r["f3"].update(legalized=1),
                 lambda r: r["f1000"].update(status="MODEL_INVALID"), lambda r: r["f3"].update(status="INFEASIBLE"),
                 lambda r: r["f1000"].update(routed=r["state_runs"] - 1),
                 lambda r: r["f3"].update(routed=r["state_runs"] - 1), lambda r: r.update(seed=2),
                 lambda r: r.update(arm="L/X200"), lambda r: r.update(type="plan"))
        for i in (40, 30):                                      # an rv row of f3, an rz row of f5
            for j, hurt in enumerate(hurts):
                rows = rows_of()
                self.assertEqual(rows[i]["type"], "rv" if i == 40 else "rz")
                self.assertEqual(self.check(rows)["rows"], 99)
                t = X.key(rows[i])
                self.assertEqual(X.check_row(rows[i], XS, proto=proto(), task=t)["attempts"], 1)
                hurt(rows[i])
                with self.assertRaises(RuntimeError, msg=(i, j)):
                    X.check_row(rows[i], XS, proto=proto(), task=t)

    def test_a_row_that_is_not_its_task_stops(self):
        r = srow(("rv", F3, "OC", 2))
        self.assertEqual(X.check_row(r, XS, proto={}, task=("rv", F3, "OC", 2))["attempts"], 1)
        for t in (("rv", F3, "OC", 3), ("rv", F1, "OC", 2), ("rz", F3, "OC", 2), ("rv", F3, "L/X", 2)):
            with self.assertRaises(RuntimeError, msg=t):
                X.check_row(r, XS, proto={}, task=t)

    def test_an_rz_row_at_another_finish_seed_or_master_seed_stops(self):
        r = srow(("rz", F5, "L/X30E", 4))
        self.assertEqual(X.check_row(r, XS, proto={})["attempts"], 1)
        for hurt in (lambda r: r.update(seed=2), lambda r: r.update(plan_seed=6), lambda r: r.update(plan_seed=1),
                     lambda r: r.update(arm="L/X")):
            r = srow(("rz", F5, "L/X30E", 4))
            hurt(r)
            with self.assertRaises(RuntimeError):
                X.check_row(r, XS, proto={})

    def test_a_row_outside_the_rounds_tasks_stops_even_if_the_sources_hold_it(self):
        xs = dict(XS)
        for k, like in ((("rv", F3, "L/X30", 4), ("rv", F3, "L/X30", 2)), (("rz", F1, "L/X100", 1), ("rz", F1, "L/X100", 2)),
                        (("rz", F1, "L/X30E", 6), ("rz", F1, "L/X30E", 2))):
            xs[k] = XS[like]
            r = srow(like)
            r.update(seed=k[3]) if k[0] == "rv" else r.update(plan_seed=k[3])
            self.assertEqual(X.key(r), k)
            with self.assertRaisesRegex(RuntimeError, "no task is", msg=k):
                X.check_row(r, xs, proto={})

    def test_the_prototype_must_be_reproduced(self):
        rows = rows_of()
        self.assertEqual(rows[0]["arm"], "OC")
        rows[0]["f1000"]["sol"] = list(range(1, flat(X.key(rows[0])) + 1))
        with self.assertRaises(RuntimeError):
            self.check(rows)
        rows = rows_of()
        rows[2]["f1000"].update(routed=rows[2]["f1000"]["routed"] + 1)
        with self.assertRaises(RuntimeError):
            self.check(rows)
        self.assertEqual(self.check(rows_of(), val=flat)["prototype"], 4)
        self.assertEqual(X.check_rows(rows_of(), XS, proto={})["rows"], 99)

    def test_another_final_det_needs_its_own_rows(self):
        rows = rows_of()
        with self.assertRaises(RuntimeError):
            X.check_rows(rows, XS, final=300, proto=proto())
        for r in rows:
            r["f1000"]["det"] = 300
        self.assertEqual(X.check_rows(rows, XS, final=300, proto=proto())["rows"], 99)


# ---------------------------------------------------------------- draws, gate and readings
class Draws(unittest.TestCase):
    def test_draws_take_seed_1_of_the_noise_arms_from_the_rv_state(self):
        rows = rows_of(x100((70, 71, 72, 73, 74, 75, 76, 77, 78)))
        plan, fin = X.draws(rows)
        self.assertEqual(plan[(F3, "L/X100")], {s: 69 + s for s in range(1, 10)})
        self.assertEqual(plan[(F5, "L/X30E")], {1: 66, 2: 66, 3: 66, 4: 66, 5: 66})
        self.assertEqual(fin[(F1, "OC")], {1: 72, 2: 72, 3: 72})
        self.assertEqual(fin[(F1, "L/X100")], {1: 70, 2: 65, 3: 65})
        self.assertEqual(sorted(plan), sorted((c, a) for c in CELLS for a in X.NOISE))
        self.assertEqual(sorted(fin), sorted((c, a) for c in CELLS for a in X.ROWS))
        self.assertEqual(list(plan[(F1, "L/X100")]), list(range(1, 10)))

    def test_draws_keep_only_the_cells_asked(self):
        plan, fin = X.draws(rows_of(), cells=(F1,))
        self.assertEqual({k[0] for k in plan} | {k[0] for k in fin}, {F1})
        self.assertEqual((len(plan), len(fin)), (len(X.NOISE), len(X.ROWS)))

    def test_rowwise_and_best_l(self):
        fin = {(c, a): {1: L6[a], 2: L6[a] + 3, 3: L6[a] - 3} for c in CELLS for a in X.ROWS}
        fm, mx = X.rowwise(fin, CELLS, X.np.mean), X.rowwise(fin, CELLS, max)
        self.assertEqual((fm[(F1, "OC")], mx[(F1, "OC")], fm[(F1, "Best6")], mx[(F1, "Best6")]), (70., 73., 65., 68.))
        by = {(F1, a): 5. for a in X.L_ARMS}
        self.assertEqual(X.best_l(by, F1), "L/base")
        by[(F1, "L/X100")] = by[(F1, "L/X30E")] = 6.
        self.assertEqual(X.best_l(by, F1), "L/X30E")


class Gate(unittest.TestCase):
    def run_gate(self, val=flat, zr=None, plan_cost=1230., v=None, gate=None):
        zr = rz_rows() if zr is None else zr
        return X.gate(rows_of(val), rw_rows(), zr, gate or rz_gate_of(zr, plan_cost), v or vis())

    def test_det_300_reproduces_rz_and_det_1000_reads_the_new_rows(self):
        g = self.run_gate()
        a, b = g["dets"]["300"], g["dets"]["1000"]
        self.assertAlmostEqual(a["S"], math.sqrt(3))
        self.assertEqual((a["K_star"], b["K_star"], b["S"]), (2, 2, a["S"]))
        self.assertEqual(a["Rr_mu"]["cells"], [5., 5., 5.])
        self.assertEqual(b["Rr_mu"]["cells"], [5., 5., 5.])
        self.assertEqual(b["sums"]["L/X"], 3 * 67.)
        self.assertEqual(b["sums"]["OC"], 3 * 72.)
        self.assertEqual((g["theta"], g["final"], g["primary"]), (3., 1000, 300))

    def test_a_det_300_that_is_not_rzs_stops(self):
        for key, hurt in (("S", lambda x: x.update(S=x["S"] + 1e-9)), ("K", lambda x: x.update(K_star=3)),
                          ("Rr", lambda x: x["Rr_mu"].update(cells=[5., 5., 6.])),
                          ("Rr_1", lambda x: x["Rr_1"].update(cells=[5, 5, 4])),
                          ("Rr_f", lambda x: x["readings"]["Rr_finish_means"].update(cells=[5., 5., 4.]))):
            gate = rz_gate_of()
            hurt(gate)
            with self.assertRaises(RuntimeError, msg=key):
                self.run_gate(gate=gate)

    def test_little_plan_noise_at_det_1000_is_single_and_picks_f1000(self):
        g = self.run_gate(x100((65, 65, 66, 65, 66, 65, 66, 65, 66)))
        self.assertEqual((g["decision"], g["K_star"], g["finish"], g["room"]), ("single", 1, "f1000", "room-holds"))
        self.assertAlmostEqual(g["S"], X.N.sd((65, 65, 66, 65, 66, 65, 66, 65, 66)) * math.sqrt(3))
        self.assertEqual(g["cost"], {"300": 2 * (1230. + 900), "1000": 1230. + 3000})
        self.assertEqual(g["checks"], {"single": True, "mean": False, "f1000": True, "room": True})

    def test_a_cheap_plan_makes_det_300_twice_cheaper(self):
        g = self.run_gate(x100((65, 65, 66, 65, 66, 65, 66, 65, 66)), plan_cost=1000.)
        self.assertEqual((g["K_star"], g["finish"]), (1, "f300"))
        self.assertEqual(g["cost"], {"300": 3800., "1000": 4000.})
        g = self.run_gate(x100((65, 65, 66, 65, 66, 65, 66, 65, 66)), plan_cost=1200.)
        self.assertEqual((g["cost"], g["finish"]), ({"300": 4200., "1000": 4200.}, "f1000"))

    def test_rzs_noise_at_det_1000_is_mean_and_picks_f300(self):
        g = self.run_gate(x100(tuple(v + 2 for v in ALT)))
        self.assertAlmostEqual(g["S"], math.sqrt(3))
        self.assertEqual((g["decision"], g["K_star"], g["finish"]), ("mean", 2, "f300"))
        self.assertAlmostEqual(g["dets"]["1000"]["S_interval"]["df"], 24.)
        self.assertEqual(g["checks"], {"single": False, "mean": True, "f1000": False, "room": True})

    def test_wide_noise_is_cells(self):
        seq = (65, 72, 58, 72, 58, 72, 58, 72, 58)
        g = self.run_gate(x100(seq))
        self.assertEqual((g["decision"], g["finish"]), ("cells", "f300"))
        self.assertGreater(g["K_star"], X.K_MAX)
        self.assertAlmostEqual(g["readings"]["cells_needed"]["s_rms"], X.N.sd(seq))

    def test_the_room_at_det_1000(self):
        def oc_at(v):
            return lambda k: v if k[2] == "OC" else flat(k)
        g = self.run_gate(oc_at(67))
        self.assertEqual((g["room"], g["Rr_mu"]["cells"]), ("room-thin", [0., 0., 0.]))
        self.assertFalse(g["checks"]["room"])
        g = self.run_gate(oc_at(68))
        self.assertEqual((g["room"], g["Rr_mu"]["sum"], g["Rr_mu"]["rel"]), ("room-holds", 3., .01))
        g = self.run_gate(lambda k: 75 if (k[2], k[1]) == ("OC", F1) else 62 if k[2] == "OC" else flat(k))
        self.assertEqual(g["Rr_mu"]["cells"], [8., -5., -5.])
        self.assertEqual(g["room"], "room-thin")
        g = self.run_gate(lambda k: 76 if (k[2], k[1]) == ("OC", F1) else 67 if k[2] == "OC" else flat(k))
        self.assertEqual((g["Rr_mu"]["cells"], g["Rr_mu"]["lower"], g["room"]), ([9., 0., 0.], 0., "room-thin"))

    def test_best6_reads_the_noise_arms_by_their_plan_means(self):
        g = self.run_gate(x100((70, 60, 60, 60, 60, 60, 60, 60, 60)))
        b = g["dets"]["1000"]
        self.assertAlmostEqual(b["cells"][F1]["L/X100"], 550 / 9)
        self.assertEqual(b["cells"][F1]["Best6"], 67.)
        self.assertEqual(b["Rr_seed"]["1"]["cells"], [2, 2, 2])
        self.assertEqual(b["Rr_f"]["cells"], [5., 5., 5.])
        self.assertEqual(b["best6_arm"], {c: "L/X" for c in CELLS})

    def test_rr_by_the_finish_means_reads_the_noise_arms_by_their_finish_seeds(self):
        def val(k):
            kind, c, a, s = k
            if (kind, c, a) == ("rv", F1, "L/X100") and s in (2, 3):
                return 80
            return flat(k)
        b = self.run_gate(val)["dets"]["1000"]
        self.assertEqual(b["finish_means"][F1]["L/X100"], 75.)
        self.assertEqual(b["cells"][F1]["L/X100"], 66.)
        self.assertEqual(b["Rr_f"]["cells"], [72 - 75., 5., 5.])
        self.assertEqual(b["Rr_mu"]["cells"], [5., 5., 5.])
        self.assertEqual(b["Rr_max"]["cells"], [72 - 80., 5., 5.])
        self.assertEqual(b["V"]["best_l_arm"], {F1: "L/X100", F3: "L/X", F5: "L/X"})
        self.assertEqual(b["V"]["best_l"], {F1: 63 + 4 - 75., F3: 2., F5: 2.})


class Readings(unittest.TestCase):
    def setUp(self):
        def val(k):
            kind, c, a, s = k
            if (c, a, kind, s) == (F5, "OC", "rv", 3):
                return 74                                       # reaches V (70 + 4)
            if (c, a, kind) == (F3, "L/X30", "rv") and s == 2:
                return 53                                       # under its F300 (55): a down pair
            if (c, a, kind, s) == (F1, "L/X30E", "rz", 2):
                return 64                                       # its F300: a pair that does not move
            return flat(k)
        self.g = X.gate(rows_of(val), rw_rows(), rz_rows(), rz_gate_of(), vis())
        self.r = self.g["readings"]

    def test_pairs_of_f1000_against_f300(self):
        p = self.r["pairs"]
        self.assertEqual((p["n"], p["up"], p["same"], p["down"]), (99, 97, 1, 1))
        self.assertEqual(p["down_rows"], [["rv", F3, "L/X30", 2, 1]])
        self.assertEqual(p["gain"], 2 * 96 + 4 - 2)
        self.assertEqual((p["gain_max"], p["gain_min"]), (4, -2))
        self.assertEqual(p["by_kind"], {"rv": dict(n=63, gain=2 * 61 + 4 - 2), "rz": dict(n=36, gain=70)})
        self.assertEqual(p["by_cell"][F5], dict(n=33, gain=2 * 32 + 4, up=33))
        self.assertEqual(p["by_cell"][F1], dict(n=33, gain=2 * 32, up=32))
        self.assertEqual(p["wall_ratio_median"], 1000 / 300)
        self.assertEqual(p["status"], {"FEASIBLE": 99})

    def test_pairs_count_the_states_whose_f1000_kept_f300s_solution(self):
        self.assertEqual(self.r["pairs"]["same_sol"], 1)
        def val(k):
            kind, c, a, s = k
            return 64 if (c, a, kind, s) == (F1, "L/X30E", "rz", 2) else flat(k)
        rows = rows_of(val)
        for r in rows:
            if X.key(r) == ("rz", F1, "L/X30E", 2):
                r["f1000"]["sol"] = list(range(1, 65))           # the same count, another solution
        p = X.gate(rows, rw_rows(), rz_rows(), rz_gate_of(), vis())["readings"]["pairs"]
        self.assertEqual((p["same"], p["same_sol"]), (1, 0))

    def test_the_gap_to_v(self):
        v = self.g["dets"]["1000"]["V"]
        self.assertEqual(v["reach"], [[F5, "OC"]])
        self.assertEqual(v["above"], [])
        self.assertEqual(sorted(v["oc"]), sorted(CELLS))
        self.assertEqual((v["oc"][F1], v["oc"][F3]), (2., 2.))
        self.assertAlmostEqual(v["oc"][F5], 2 - 2 / 3)
        self.assertEqual(v["best_l"], {c: 2. for c in CELLS})
        self.assertEqual(v["best_l_arm"], {c: "L/X" for c in CELLS})
        self.assertAlmostEqual(v["total_mean"], 2 * 21 - 2 / 3 + 4 / 3)
        self.assertEqual(v["total_max"], 2 * 21 - 2)
        self.assertAlmostEqual(v["oc_sum"], 6 - 2 / 3)
        self.assertEqual(v["best_l_sum"], 6.)
        self.assertAlmostEqual(v["mean"]["L/X30"], 6 + 4 / 3)
        self.assertEqual(v["max"]["OC"], 4.)
        self.assertEqual((v["room"], v["room_sum"]), ({c: 5 for c in CELLS}, 15))
        a = self.g["dets"]["300"]["V"]
        self.assertEqual((a["total_mean"], a["oc_sum"], a["reach"]), (4. * 21, 12., []))

    def test_rr_by_one_seed_by_the_finish_means_and_by_the_largest(self):
        b = self.g["dets"]["1000"]
        self.assertEqual([b["Rr_seed"][s]["cells"] for s in "123"], [[5, 5, 5], [5, 5, 5], [5, 5, 7]])
        self.assertEqual(b["Rr_max"]["cells"], [5., 5., 7.])
        self.assertEqual(b["Rr_f"]["cells"][:2], [5., 5.])
        self.assertAlmostEqual(b["Rr_f"]["cells"][2], 5 + 2 / 3)
        self.assertAlmostEqual(b["Rr_mu"]["cells"][2], 5 + 2 / 3)
        self.assertAlmostEqual(b["cells"][F1]["L/X30E"], 65.6)
        self.assertEqual(self.g["dets"]["300"]["Rr_seed"]["3"]["cells"], [5, 5, 5])

    def test_pairs_take_each_seeds_det_300(self):
        zr = rz_rows(f2=lambda c, a: L6[a] - 1, f3=lambda c, a: L6[a] + 1)
        ps = {X.key(r): (y["routed"], z["routed"]) for r, y, z in X.pairs(rows_of(), rw_rows(), zr)}
        self.assertEqual(len(ps), 99)
        self.assertEqual([ps[("rv", F3, "OC", s)] for s in (1, 2, 3)], [(70, 72), (69, 72), (71, 72)])
        self.assertEqual(ps[("rz", F5, "L/X100", 4)], (ALT[3], ALT[3] + 2))
        self.assertEqual(ps[("rz", F1, "L/X30E", 2)], (64, 66))

    def test_the_finish_noise(self):
        nz = self.g["dets"]["1000"]["noise"]["cells"]
        self.assertAlmostEqual(nz[F5]["row_sd"]["OC"], X.N.sd((72, 72, 74)))
        self.assertAlmostEqual(nz[F5]["finish_var"], X.N.sd((72, 72, 74)) ** 2 / 7)
        self.assertAlmostEqual(nz[F3]["finish_var"], X.N.sd((57, 53, 57)) ** 2 / 7)
        self.assertEqual(nz[F1]["finish_var"], 0.)
        self.assertAlmostEqual(nz[F1]["x100_var"], 1.)
        self.assertAlmostEqual(nz[F5]["x100_plan_var"], 1 - X.N.sd((72, 72, 74)) ** 2 / 7)

    def test_best_of_cells_needed_and_time(self):
        b = self.r["best_of"]["L/X100"]
        self.assertEqual(sorted(b, key=int), [str(k) for k in range(1, 10)])
        self.assertEqual(b["9"]["runs"], 3 * 67)
        self.assertEqual(b["1"]["cost"], 1230. + 3000)
        self.assertEqual(sorted(self.r["best_of"]["L/X30E"], key=int), [str(k) for k in range(1, 6)])
        self.assertEqual([self.r["best_of"]["L/X30E"][k]["cost"] for k in "15"], [1374. + 3000, 5 * (1374. + 3000)])
        self.assertEqual(self.r["cells_needed"]["K"]["3"], 2)
        t = self.r["time"]
        self.assertEqual((t["rv"]["rows"], t["rz"]["rows"], t["rv"]["peak_mb_max"]), (63, 36, 100))
        self.assertEqual((t["rv"]["finish_s"], t["rz"]["task_s"]), (63 * 1000., 36 * 1010.))

    def test_the_draws_carry_both_dets(self):
        d = self.r["draws"][F5]
        self.assertEqual(d["OC"]["1000"]["finish"], {1: 72, 2: 72, 3: 74})
        self.assertEqual(d["OC"]["300"]["finish"], {1: 70, 2: 70, 3: 70})
        self.assertEqual(d["L/X100"]["300"]["plan"], {s: v for s, v in enumerate(ALT, 1)})
        self.assertIsNone(d["OC"]["1000"]["plan"])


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
        if len(self.sent) >= 150:                               # 99 at most; a runaway queue fails, not hangs
            raise RuntimeError("runaway queue")
        self.sent.append(args[0])
        self.flight.append(args[0])
        self.most_heavy = max(self.most_heavy, sum(X.heavy(t) for t in self.flight))
        self.most = max(self.most, len(self.flight))
        return Done(fn, args, self, self.lag if X.heavy(args[0]) else 0)

    def terminate(self):
        self.terminated = True


class Pool(unittest.TestCase):
    def run_pool(self, workers=6, limit_s=X.LIMIT_S, hurt=None, lag=0, max_heavy=X.MAX_HEAVY, source="rv", final=1000):
        self.infos, sleeps = [], []

        def sleep(s):                                           # a queue that never empties fails, not hangs
            sleeps.append(s)
            if len(sleeps) > 5000:
                raise RuntimeError("runaway loop")

        def task(t, x, source, final):
            self.infos.append((t, x, source, final))
            r = srow(t)
            r["f1000"]["det"] = final
            if hurt:
                hurt(r)
            return r
        self.pool = FakePool(lag)
        self.out = Path(tempfile.mkdtemp())
        with mock.patch("builtins.print"), mock.patch.object(X.time, "sleep", sleep):
            return X.run_tasks(self.out, XS, workers=workers, limit_s=limit_s, source=source, final=final,
                               proto=proto(), task_fn=task, pool=self.pool, poll=0., max_heavy=max_heavy)

    def test_the_pool_sends_the_queue_in_order_and_sorts_the_rows(self):
        rows = self.run_pool()
        ts = X.tasks(proto=proto())
        self.assertEqual(sorted(self.pool.sent), sorted(ts))
        self.assertEqual(self.pool.sent[:12], ts[:9] + ts[36:39])  # f5's 4th waits while three are in flight
        self.assertEqual([X.key(r) for r in rows], ts)
        self.assertEqual(X.check_rows(rows, XS, proto=proto())["rows"], 99)
        self.run_pool(workers=1)
        self.assertEqual(self.pool.sent, ts)

    def test_a_task_gets_its_source_its_det_and_the_cell(self):
        self.run_pool()
        t, x, source, final = self.infos[0]
        self.assertEqual((t, x["attempts"], x["routed"], source, final), (("rv", F5, "OC", 1), [1, 2, 3], 68, "rv", 1000))
        t, x, source, final = next(i for i in self.infos if i[0] == ("rz", F3, "L/X100", 5))
        self.assertEqual((x["attempts"], x["state_runs"]), ([1, 2, 3, 65], 55))
        self.run_pool(source="ru", final=10)
        self.assertEqual({(i[2], i[3]) for i in self.infos}, {("ru", 10)})

    def test_no_more_than_three_heavy_tasks_are_in_flight(self):
        rows = self.run_pool(lag=10)
        self.assertEqual(self.pool.most_heavy, 3)
        self.assertEqual(sorted(self.pool.sent), sorted(X.tasks(proto=proto())))
        self.assertEqual([X.key(r) for r in rows], X.tasks(proto=proto()))
        self.run_pool(lag=10, max_heavy=5)
        self.assertGreater(self.pool.most_heavy, 3)
        self.run_pool(lag=10, max_heavy=1)
        self.assertEqual(self.pool.most_heavy, 1)
        with self.assertRaises(ValueError):
            self.run_pool(max_heavy=0)

    def test_no_more_than_the_workers_are_in_flight(self):
        for workers in (1, 4, 6):
            self.run_pool(lag=10, workers=workers)
            self.assertEqual(self.pool.most, workers)

    def test_one_worker_keeps_the_same_rows(self):
        self.assertEqual(self.run_pool(workers=1), self.run_pool())

    def test_a_bad_row_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if (r["type"], r["cell"], r["arm"], r["plan_seed"]) == ("rz", F3, "L/X100", 4):
                r["f1000"]["legalized"] = 1
        with self.assertRaises(RuntimeError):
            self.run_pool(hurt=hurt)
        self.assertTrue(self.pool.terminated)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual((part[-1]["type"], part[-1]["cell"], part[-1]["plan_seed"]), ("rz", F3, 4))

    def test_a_row_that_comes_back_as_another_task_stops(self):
        def hurt(r):
            if X.key(r) == ("rv", F3, "L/X30", 2):
                r["seed"] = 3
        with self.assertRaisesRegex(RuntimeError, "not its task"):
            self.run_pool(hurt=hurt)
        self.assertTrue(self.pool.terminated)

    def test_a_bad_prototype_row_stops_first(self):
        def hurt(r):
            if X.key(r) == ("rv", F5, "OC", 1):
                r["f1000"]["routed"] += 1
        with self.assertRaises(RuntimeError):
            self.run_pool(hurt=hurt)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), 1)

    def test_a_worker_error_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if (r["type"], r["cell"], r["arm"], r["seed"]) == ("rv", F3, "L/X30", 2):
                raise RuntimeError("worker")
        with self.assertRaises(RuntimeError):
            self.run_pool(hurt=hurt)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(X.key(part[-1]), ("rv", F3, "L/base", 2))

    def test_s3_stops_past_the_limit(self):
        with self.assertRaisesRegex(RuntimeError, "S3"):
            self.run_pool(limit_s=-1.)
        self.assertTrue((self.out / "rows.partial.json").exists())


if __name__ == "__main__":
    unittest.main()
