"""RW: the driver of the finish ladder on RV's end states (scripts/rl_finish500.py): its constants, tasks, pins and
preserve set, the worker's ladder on a replayed state, the finish stage's guards, and the gate's rows and readings.
The environment, the replay and the planners are RJ's, RV's and RU's (tests/test_rl_scale500.py and the ones it names)."""
from collections import Counter
import inspect
from pathlib import Path
import sys
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import rl_finish500 as F

S, E = F.S, F.E
CELLS = F.RV500
RUNS = {c: 100 for c in CELLS}


def frow(cell, arm, routed, state=None, rv=None, status="FEASIBLE", ladder=F.LADDER):
    """A finish row: routed maps a rung to its runs (an int gives every rung the same runs)."""
    if isinstance(routed, int):
        routed = {d: routed for d in ladder}
    state = routed[F.BASE_DET] if state is None else state
    rv = routed[F.BASE_DET] if rv is None else rv
    rungs = {str(d): dict(det=d, routed=routed[d], status="UNKNOWN" if d == F.BASE_DET else status,
                          solver_routed=routed[d], bound=None, wall=float(d), total_s=d + 5., legalized=0,
                          sol=list(range(routed[d]))) for d in ladder}
    return dict(cell=cell, arm=arm, runs=RUNS[cell], budget=50, start=40, rv=dict(routed=rv, status="UNKNOWN", before=rv),
                same_rv=True, replay=dict(attempts_same=True, accepted=30, refused=1, visible=900, state_runs=state,
                                          replay_s=1.), rungs=rungs, task_s=10., peak_mb=100)


def table(base, top):
    """Rows on every cell: base[arm] are the runs at det 3 (RV's), top[arm] the runs at every higher rung."""
    out = []
    for c in CELLS:
        for a in F.ROWS:
            b = base[a][c] if isinstance(base[a], dict) else base[a]
            t = top[a][c] if isinstance(top[a], dict) else top[a]
            out.append(frow(c, a, {d: (b if d == F.BASE_DET else t) for d in F.LADDER}))
    return out


def ceils(all_star=90):
    return {c: dict(ALL=all_star, ALL_status="FEASIBLE") for c in CELLS}


def vis(v):
    return {c: dict(visible={a: dict(V=(v[a][c] if isinstance(v[a], dict) else v[a])) for a in F.ROWS}) for c in CELLS}


def rv_gate(costs=None):
    costs = costs or {"L/base": 10, "L/X30": 5, "L/X30H": 40, "L/X30E": 50, "L/X100": 60, "L/X": 100}
    return {"cell_costs": {c: dict(costs) for c in CELLS}}


BASE = {"L/base": 60, "L/X30": 55, "L/X30H": 62, "L/X30E": 64, "L/X100": 64, "L/X": 64, "OC": 65}
STEEP = {"L/base": 66, "L/X30": 55, "L/X30H": 70, "L/X30E": 72, "L/X100": 72, "L/X": 72, "OC": 72}
ROOM = {"L/base": 66, "L/X30": 55, "L/X30H": 70, "L/X30E": 72, "L/X100": 72, "L/X": 72, "OC": 76}
V = {"L/base": 70, "L/X30": 55, "L/X30H": 75, "L/X30E": 74, "L/X100": 74, "L/X": 74, "OC": 80}


class Driver(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(F.LADDER, (3, 10, 30, 100, 300))
        self.assertEqual((F.BASE_DET, F.PRIMARY, F.FINISH_WORKERS, F.FINISH_LIMIT_S), (3, 300, 4, 12 * 3600))
        self.assertEqual(F.ROWS, ("L/base", "L/X30", "L/X30H", "L/X30E", "L/X100", "L/X", "OC"))
        self.assertEqual((F.REF, F.TH, F.RHO), ("L/X", .01, .2))
        self.assertEqual(F.RV500, ("f1-n500-s9", "f3-n500-s9", "f5-n500-s9"))
        self.assertEqual(F.RV_OUT, ROOT / "build/rv-scale500")
        self.assertEqual(F.ENVS, {"rv": S.env_of, "ru": S.RS.env_of})

    def test_rvs_finish_is_the_environments_default(self):
        self.assertEqual(inspect.signature(E.Environment.__init__).parameters["final_det"].default, F.BASE_DET)
        self.assertIn(F.BASE_DET, F.LADDER)
        self.assertEqual(F.PRIMARY, max(F.LADDER))
        self.assertEqual(list(F.LADDER), sorted(F.LADDER))

    def test_tasks_cover_every_row_once_largest_cell_first(self):
        ts = F.tasks()
        self.assertEqual(len(ts), 21)
        self.assertEqual(len(set(ts)), 21)
        self.assertEqual(Counter(a for _, a in ts), Counter({a: 3 for a in F.ROWS}))
        self.assertEqual([c for c, _ in ts[:7]], ["f5-n500-s9"] * 7)
        self.assertEqual([c for c, _ in ts[-7:]], ["f1-n500-s9"] * 7)

    @frozen.needs("m0b")
    def test_pins_hold_rvs_inputs_rvs_output_and_this_driver(self):
        names = [F.rel(p) for p in F.pin_paths()]
        for p in S.pin_paths():
            self.assertIn(F.rel(p), names)
        for n in ("rows.json", "rows.oracle.json", "visible.json", "ceiling.json", "gate.json", "run.json", "q.json"):
            self.assertIn(f"build/rv-scale500/{n}", names)
        self.assertIn("scripts/rl_finish500.py", names)
        self.assertIn("scripts/rl_scale500.py", names)
        self.assertEqual(len(names), len(set(names)))

    def test_preserve_holds_rvs_set_and_rvs_output(self):
        self.assertTrue(set(S.PRESERVE) < set(F.PRESERVE))
        self.assertIn(ROOT / "build/rv-scale500", F.PRESERVE)
        self.assertIn(ROOT / "build/rv/n1", F.PRESERVE)
        self.assertNotIn(ROOT / "build/as1", F.PRESERVE)

    def test_replay_of_takes_attempts_solution_and_status(self):
        r = dict(cell="c", arm="L/X", attempts=[3, 1], sol=[5, 7], final_read={"status": "UNKNOWN"}, routed=2,
                 before_final_read=1, budget=4, runs=9)
        oc = dict(r, arm="OC", attempts=[2])
        got = F.replay_of([r], [oc])
        self.assertEqual(got[("c", "L/X")], dict(attempts=[3, 1], sol=[5, 7], status="UNKNOWN", routed=2, before=1,
                                                 budget=4, runs=9))
        self.assertEqual(got[("c", "OC")]["attempts"], [2])


class St:
    def __init__(self, attempted=(), sol=(0, 1)):
        self.attempted, self.accepted, self.refused, self.sol = tuple(attempted), tuple(attempted), (), tuple(sol)


class FakeEnv:
    """A cell whose state is the attempts, whose finish at det d routes the state's runs + d // 10."""
    def __init__(self, cell, start_det=3.):
        self.cell, self.final_det, self.budget = cell, start_det, 5
        self.initial = St()
        self.dc = type("DC", (), {"runs": list(range(9))})()
        self.seen = []

    def terminal(self, st):
        return len(st.attempted) >= self.budget

    def step(self, st, c):
        return St(st.attempted + (c,), st.sol + (c,))

    def visible(self, st):
        return set(st.sol)

    def finish(self, st):
        self.seen.append(self.final_det)
        extra = int(self.final_det) // 10
        fin = St(st.attempted, st.sol + tuple(100 + i for i in range(extra)))
        return fin, dict(status="UNKNOWN" if extra == 0 else "FEASIBLE", routed=len(fin.sol) if extra else 0,
                         bound=None, wall=self.final_det, legalized=0, total_s=self.final_det + 1)


class Worker(unittest.TestCase):
    """The worker on a fake cell, with the real replay (gen_oracle.follow)."""
    def setUp(self):
        self.envs = []
        old = dict(F.ENVS)
        self.addCleanup(lambda: (F.ENVS.clear(), F.ENVS.update(old)))

        def make(cell):
            e = FakeEnv(cell)
            self.envs.append(e)
            return e
        F.ENVS["fake"] = make

    def test_every_rung_finishes_the_same_state_and_det_3_comes_back(self):
        x = dict(attempts=[7, 8], sol=[0, 1, 7, 8], status="UNKNOWN", routed=4, before=4, budget=5, runs=9)
        r = F._finish_body(("c", "L/X"), x, source="fake")
        self.assertEqual(self.envs[0].seen, [3., 10., 30., 100., 300.])
        self.assertEqual(self.envs[0].final_det, 3.)
        self.assertEqual({k: y["routed"] for k, y in r["rungs"].items()},
                         {"3": 4, "10": 5, "30": 7, "100": 14, "300": 34})
        self.assertEqual(r["rungs"]["300"]["sol"], [0, 1, 7, 8] + list(range(100, 130)))
        self.assertTrue(r["same_rv"])
        self.assertTrue(r["replay"]["attempts_same"])
        self.assertEqual((r["replay"]["state_runs"], r["replay"]["visible"], r["replay"]["accepted"]), (4, 4, 2))
        self.assertEqual((r["runs"], r["budget"], r["start"]), (9, 5, 2))
        self.assertEqual(r["rv"], dict(routed=4, status="UNKNOWN", before=4))

    def test_a_different_solution_at_det_3_is_not_rvs(self):
        x = dict(attempts=[7, 8], sol=[0, 1, 7], status="UNKNOWN", routed=3, before=3, budget=5, runs=9)
        self.assertFalse(F._finish_body(("c", "L/X"), x, source="fake")["same_rv"])

    def test_attempts_cut_by_the_budget_are_not_the_rows(self):
        x = dict(attempts=[1, 2, 3, 4, 5, 6], sol=[0, 1, 2, 3, 4, 5], status="UNKNOWN", routed=6, before=6,
                 budget=5, runs=9)
        r = F._finish_body(("c", "L/X"), x, source="fake")
        self.assertFalse(r["replay"]["attempts_same"])
        self.assertFalse(r["same_rv"])

    def test_an_environment_whose_finish_is_not_det_3_stops(self):
        F.ENVS["fake"] = lambda cell: FakeEnv(cell, start_det=10.)
        x = dict(attempts=[], sol=[0, 1], status="UNKNOWN", routed=2, before=2, budget=5, runs=9)
        with self.assertRaises(RuntimeError):
            F._finish_body(("c", "L/X"), x, source="fake")

    def test_the_wrapper_turns_a_worker_exit_into_an_error(self):
        def die(cell):
            raise SystemExit(3)
        F.ENVS["fake"] = die
        with self.assertRaises(RuntimeError):
            F._finish(("c", "L/X"), dict(attempts=[]), source="fake")


class Guards(unittest.TestCase):
    def good(self):
        return table(BASE, STEEP)

    def test_a_good_stage_passes_and_counts(self):
        n = F.check_finish(self.good())
        self.assertEqual(n, {"replayed": 21, "same_rv": 21, "finishes": 105, "monotone": 21, "rows": 21})

    def test_a_missing_or_repeated_row_stops(self):
        with self.assertRaises(RuntimeError):
            F.check_finish(self.good()[1:])
        with self.assertRaises(RuntimeError):
            F.check_finish(self.good() + self.good()[:1])

    def test_a_replay_that_differs_stops(self):
        rows = self.good()
        rows[4]["replay"]["attempts_same"] = False
        with self.assertRaises(RuntimeError):
            F.check_finish(rows)

    def test_det_3_must_give_rvs_solution_and_runs(self):
        rows = self.good()
        rows[2]["same_rv"] = False
        with self.assertRaises(RuntimeError):
            F.check_finish(rows)
        rows = self.good()
        rows[2]["rv"]["routed"] += 1
        with self.assertRaises(RuntimeError):
            F.check_finish(rows)

    def test_a_missing_rung_stops(self):
        rows = self.good()
        del rows[0]["rungs"]["100"]
        with self.assertRaises(RuntimeError):
            F.check_finish(rows)

    def test_an_illegal_or_unknown_status_finish_stops(self):
        rows = self.good()
        rows[5]["rungs"]["30"]["legalized"] = 1
        with self.assertRaises(RuntimeError):
            F.check_finish(rows)
        rows = self.good()
        rows[5]["rungs"]["30"]["status"] = "MODEL_INVALID"
        with self.assertRaises(RuntimeError):
            F.check_finish(rows)

    def test_a_finish_below_its_state_stops(self):
        rows = self.good()
        rows[6]["rungs"]["300"]["routed"] = rows[6]["replay"]["state_runs"] - 1
        with self.assertRaises(RuntimeError):
            F.check_finish(rows)

    def test_a_non_monotone_row_is_counted_not_stopped(self):
        rows = self.good()
        rows[3]["rungs"]["100"]["routed"] = rows[3]["rungs"]["300"]["routed"] + 1
        n = F.check_finish(rows)
        self.assertEqual(n["monotone"], 20)

    def test_mechanical(self):
        self.assertEqual(F.mechanical(self.good()), dict.fromkeys(
            ("every_row", "replayed", "same_rv", "legal", "at_least_state"), True))
        for key, hurt in (("every_row", lambda r: r.pop()), ("replayed", lambda r: r[0]["replay"].update(attempts_same=False)),
                          ("same_rv", lambda r: r[0].update(same_rv=False)),
                          ("legal", lambda r: r[0]["rungs"]["10"].update(legalized=2)),
                          ("at_least_state", lambda r: r[0]["rungs"]["10"].update(routed=0))):
            rows = self.good()
            hurt(rows)
            m = F.mechanical(rows)
            self.assertFalse(m[key], key)
            self.assertEqual(sum(not x for x in m.values()), 1, key)


class Gate(unittest.TestCase):
    def run_gate(self, base, top, v=V, costs=None, all_star=90):
        return F.gate(table(base, top), ceils(all_star), vis(v), rv_gate(costs))

    def test_room_on_the_primary_rung(self):
        g = self.run_gate(BASE, ROOM)
        self.assertEqual(g["decision"], "room")
        d = g["sets"]["RV500"]["diffs"]["Rr"]
        self.assertEqual((d["sum"], d["cells"]), (12, [4, 4, 4]))
        self.assertGreater(d["lower"], 0)
        self.assertEqual(g["sets"]["RV500"]["sums"]["Best6"], 216)
        self.assertEqual(g["primary"], 300)

    def test_room_needs_one_percent(self):
        top = dict(ROOM, OC={"f1-n500-s9": 73, "f3-n500-s9": 73, "f5-n500-s9": 73})
        g = self.run_gate(BASE, top)
        self.assertEqual(g["sets"]["RV500"]["diffs"]["Rr"]["sum"], 3)
        self.assertEqual(g["decision"], "room")
        top = dict(ROOM, OC={"f1-n500-s9": 73, "f3-n500-s9": 73, "f5-n500-s9": 72})
        self.assertEqual(self.run_gate(BASE, top)["decision"], "steep")

    def test_room_needs_a_lower_bound_above_zero(self):
        top = dict(ROOM, OC={"f1-n500-s9": 90, "f3-n500-s9": 70, "f5-n500-s9": 70})
        g = self.run_gate(BASE, top)
        d = g["sets"]["RV500"]["diffs"]["Rr"]
        self.assertGreaterEqual(d["rel"], .01)
        self.assertLessEqual(d["lower"], 0)
        self.assertEqual(g["decision"], "steep")

    def test_best6_is_the_six_arms_not_oc(self):
        top = dict(STEEP, **{"L/X30H": {"f1-n500-s9": 80, "f3-n500-s9": 70, "f5-n500-s9": 70}})
        g = self.run_gate(BASE, top)
        self.assertEqual(g["cells"]["f1-n500-s9"]["Best6"], 80)
        self.assertEqual(g["rungs"]["300"]["readings"]["best6_from"]["f1-n500-s9"], ["L/X30H"])
        self.assertEqual(g["sets"]["RV500"]["diffs"]["Rr"]["cells"], [-8, 0, 0])
        rd = g["rungs"]["300"]["readings"]["diffs"]
        self.assertEqual((rd["Rx"]["sum"], rd["ALL*-Best6"]["sum"], rd["ALL*-OC"]["sum"]), (0, 46, 54))

    def test_cheap_needs_a_fifth_of_the_cost_and_one_percent(self):
        top = dict(STEEP, **{"L/base": 72})
        g = self.run_gate(BASE, top)
        self.assertEqual(g["decision"], "cheap")
        self.assertEqual(g["checks"]["cheap"], ["L/base"])
        self.assertAlmostEqual(g["sets"]["RV500"]["rho"]["L/base"], .1)
        g = self.run_gate(BASE, top, costs={"L/base": 30, "L/X30": 5, "L/X30H": 40, "L/X30E": 50, "L/X100": 60,
                                            "L/X": 100})
        self.assertEqual(g["decision"], "steep")
        top = dict(STEEP, **{"L/base": 71})
        self.assertEqual(self.run_gate(BASE, top)["decision"], "steep")

    def test_room_comes_before_cheap(self):
        self.assertEqual(self.run_gate(BASE, dict(ROOM, **{"L/base": 72}))["decision"], "room")

    def test_the_decision_is_the_primary_rungs(self):
        rows = table(BASE, STEEP)
        for r in rows:
            if r["arm"] == "OC":
                r["rungs"]["10"]["routed"] = 90
        g = F.gate(rows, ceils(), vis(V), rv_gate())
        self.assertEqual(g["rungs"]["10"]["decision"], "room")
        self.assertEqual(g["decision"], "steep")
        self.assertEqual(g["rungs"]["3"]["sums"]["OC"], 195)

    def test_rvs_rung_gives_rvs_values(self):
        g = self.run_gate(BASE, STEEP)
        self.assertEqual(g["rungs"]["3"]["sums"]["L/X"], 192)
        self.assertEqual(g["rungs"]["3"]["sums"]["OC"], 195)
        self.assertEqual(g["rungs"]["3"]["diffs"]["Rr"]["sum"], 3)

    def test_closure_left_and_the_gain_over_rvs_finish(self):
        g = self.run_gate(BASE, STEEP)
        rd = g["rungs"]["300"]["readings"]
        gap = sum(V[a] - BASE[a] for a in F.ROWS) * 3
        gain = sum(STEEP[a] - BASE[a] for a in F.ROWS) * 3
        self.assertEqual((rd["gap"], rd["gain_total"]), (gap, gain))
        self.assertAlmostEqual(rd["closure"], gain / gap)
        self.assertEqual(rd["gain"]["OC"], 21)
        self.assertEqual(rd["left"]["OC"], 24)
        self.assertIsNone(rd["closure_arm"]["L/X30"])
        self.assertAlmostEqual(rd["closure_arm"]["L/X"], 8 / 10)
        self.assertEqual(g["rungs"]["3"]["readings"]["closure"], 0)

    def test_above_v_and_above_all_are_counted(self):
        top = dict(STEEP, **{"L/X": 75})
        g = self.run_gate(BASE, top, all_star=74)
        rd = g["rungs"]["300"]["readings"]
        self.assertEqual(rd["above_V"], sorted([c, "L/X"] for c in CELLS))
        self.assertEqual(rd["above_all"], sorted([c, "L/X"] for c in CELLS))

    def test_rho_is_rvs_planner_cost(self):
        g = self.run_gate(BASE, STEEP)
        self.assertEqual(g["sets"]["RV500"]["costs"]["L/X"], 300)
        self.assertAlmostEqual(g["sets"]["RV500"]["rho"]["L/X100"], .6)

    def test_visible_readings_and_statuses(self):
        g = self.run_gate(BASE, STEEP)
        r = g["readings"]["visible"]
        self.assertEqual(r["sums"]["OC"], 240)
        self.assertEqual(r["sums"]["Best6"], 225)
        self.assertEqual(r["diffs"]["Rr"]["sum"], 15)
        self.assertEqual(r["diffs"]["Rx"]["sum"], 18)
        self.assertEqual(g["rungs"]["300"]["readings"]["status"], {"FEASIBLE": 21})
        self.assertEqual(g["rungs"]["3"]["readings"]["status"], {"UNKNOWN": 21})
        self.assertEqual(g["rungs"]["300"]["readings"]["wall_s"], 300. * 21)

    def test_not_monotone_and_frontier(self):
        rows = table(BASE, STEEP)
        rows[0]["rungs"]["30"]["routed"] = 99
        g = F.gate(rows, ceils(), vis(V), rv_gate())
        self.assertEqual(g["readings"]["not_monotone"], [[rows[0]["cell"], rows[0]["arm"]]])
        self.assertEqual(g["readings"]["frontier"], ["L/X30", "L/base", "L/X30H", "L/X30E"])


if __name__ == "__main__":
    unittest.main()
