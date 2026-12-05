"""RV: the driver of the 500-run curve and oracle (scripts/rl_scale500.py): its cells, tasks, pins and preserve set, the
arms' guards (RU's with this round's L/X), the oracle's and the visible readings' guards, the gate's rows and the
250-run comparison. The planners themselves are RU's and RT's (tests/test_rl_omcost.py, tests/test_rl_omplan.py)."""
from collections import Counter
import copy
from pathlib import Path
import sys
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import gen_omcost as C
import rl_scale500 as S

E = S.E


class Driver(unittest.TestCase):
    def test_cells_arms_and_constants(self):
        self.assertEqual(S.RV500, ("f1-n500-s9", "f3-n500-s9", "f5-n500-s9"))
        self.assertEqual(sorted(S.CELLS), sorted(S.RV500))
        self.assertEqual(S.CELLS[0], "f5-n500-s9")
        self.assertEqual(S.ARMS, ("L/base", "L/X30", "L/X30H", "L/X30E", "L/X100", "L/X"))
        self.assertEqual((S.REF, S.TH, S.RHO, S.MODEL), ("L/X", .01, .2, "pq-d246dac3f9fb9b33"))
        self.assertEqual(S.SAME250, ("f1-n250-s9", "f3-n250-s9", "f5-n250-s9"))
        self.assertEqual(S.ARMS_LIMIT_S, 72 * 3600)
        for c in S.RV500:
            self.assertEqual(S.DIRS[c], (ROOT / "build/m0b" / c, ROOT / "build/rv/n1" / c))

    def test_preserve_holds_rus_set_rus_output_the_cells_and_the_union(self):
        self.assertTrue(set(S.U.PRESERVE) < set(S.PRESERVE))
        self.assertIn(ROOT / "build/ru-omcost-1120", S.PRESERVE)
        self.assertIn(ROOT / "build/rv/n1", S.PRESERVE)
        for c in S.RV500:
            self.assertIn(ROOT / "build/m0b" / c, S.PRESERVE)
        self.assertNotIn(ROOT / "build/as1", S.PRESERVE)

    def test_tasks_cover_every_arm_and_put_the_longest_first(self):
        ts = S.tasks()
        self.assertEqual(len(ts), 18)
        self.assertEqual(len(set(ts)), 18)
        self.assertEqual(Counter(p for _, p in ts), Counter({p: 3 for p in S.PLANNERS}))
        self.assertEqual(ts[:3], [("f5-n500-s9", "X"), ("f3-n500-s9", "X"), ("f1-n500-s9", "X")])
        self.assertEqual([p for _, p in ts[3:6]], ["X30E"] * 3)
        self.assertEqual([p for _, p in ts[-3:]], ["base"] * 3)
        w = [S.WEIGHT[p] for _, p in ts]
        self.assertEqual(w, sorted(w, reverse=True))

    @frozen.needs("m0b")
    def test_pin_paths(self):
        names = [S.rel(p) for p in S.pin_paths()]
        for c in S.RV500:
            for n in ("pool.l2.json", "table.n1.json", "m0b.m1.json", f"{c}.scene.json", f"{c}.obrussa.pairs.json",
                      f"{c}.groups.json"):
                self.assertIn(f"build/m0b/{c}/{n}", names)
            for n in ("pool.u1.json", "table.v1.json", "n1.check.u1.json", "n1.ceil.u1.json"):
                self.assertIn(f"build/rv/n1/{c}/{n}", names)
        for n in ("rows.json", "gate.json", "run.json"):
            self.assertIn(f"build/ru-omcost-1120/{n}", names)
        for n in ("model.json", "kind.json", "freeze.json", "goff.json"):
            self.assertIn(f"rl/data/n4/{n}", names)
        for n in ("rl/gen_omcost.py", "rl/gen_omplan.py", "rl/gen_oracle.py", "rl/gen_env.py", "scripts/rl_scale500.py"):
            self.assertIn(n, names)
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse([n for n in names if "as1" in n or "n500-s10" in n])

    def test_path_cost_and_spec_are_rus(self):
        x = dict(status2="FEASIBLE")
        self.assertEqual(S.path_cost("X", [x, dict(status2=None)]), 630.)
        self.assertEqual(S.path_cost("base", [dict(status2=None)] * 3), 90.)
        self.assertEqual(S.path_cost("X100", [x]), 130.)
        self.assertEqual(S.path_cost("X30E", [dict(x, cost=130.), dict(status2=None, cost=300.)]), 430.)
        self.assertEqual(S.spec("X"), S.P.PLANNERS["X"])
        self.assertEqual(S.spec("X30H"), C.ARMS["X30H"])

    def test_peak_mb(self):
        v = S.peak_mb()
        self.assertTrue(v is None or v > 0)


# ---------------------------------------------------------------- arm rows
CELLS2 = ("c1", "c2")


def rec(made=0, left=4, master=12, used=2, runs1=None, used1=None, status2=None, used2=None, routed=None, **kw):
    x = dict(made=made, left=left, master=master, used=used, master_status="FEASIBLE", master_s=1.0,
             status1="FEASIBLE", runs1=master if runs1 is None else runs1, used1=used if used1 is None else used1,
             status2=status2, used2=used2)
    if routed is not None:
        x["routed"] = routed
    x.update(kw)
    return x


STUCK = dict(master=10, used=0, routed=10)
LX1 = dict(master=12, used=2, status2="FEASIBLE", used2=2)              # L/X's first plan
LB1 = dict(master=13, used=5)                                           # L/base's first plan


def arm_row(cell, arm, routed=10, **kw):
    p = arm[2:]
    paths = {"base": ([rec(**LB1)], [5, 6]),
             "X30": ([rec(**STUCK)], []),
             "X100": ([rec(**STUCK)], []),
             "X": ([rec(**LX1), rec(made=2, left=2, master=12, used=2, status2="FEASIBLE", used2=1)], [7, 8, 9]),
             "X30E": ([rec(**STUCK, det=30., cost=30., retry=None), rec(**STUCK, det=100., cost=100., retry="E"),
                       rec(**LX1, det=300., cost=330., retry="E", routed=11)], [7, 8]),
             "X30H": ([rec(**STUCK, det=30., cost=30., retry=None), rec(**LB1, det=30., cost=30., retry=C.RELAX,
                                                                         routed=10),
                       rec(master=12, used=2, status2="FEASIBLE", used2=2, det=30., cost=60., retry="H")], [7, 8])}
    path, att = paths[p]
    r = dict(cell=cell, arm=arm, table="L", planner=p, routed=routed, runs=500, start_ids=[1, 2], budget=4,
             attempts=att, sol=[1, 2, 5] if p == "base" else [1, 2], refused=[], refusal_hist={S.FOUND: 0},
             valid=True, final_read=dict(legalized=0, status="FEASIBLE"), task_s=1.0, path=path, peak_mb=100)
    r.update(kw)
    r["cost"] = S.path_cost(p, r["path"]) if "cost" not in kw else kw["cost"]
    return r


def all_rows(over=None):
    over = over or {}
    return [arm_row(c, a, **over.get((c, a), {})) for c in CELLS2 for a in S.ARMS]


class Guards(unittest.TestCase):
    def test_good_rows_pass_and_count(self):
        n = S.check_arms(all_rows())
        self.assertEqual(n["mechanical"], 12)
        self.assertEqual(n["start"], 12)
        self.assertEqual(n["capped_plans"], 2 * (1 + 1 + 3 + 2 + 2))
        self.assertEqual(n["second_stage"], 2 * (1 + 1 + 2))
        self.assertEqual(n["prefix"], 4)
        self.assertEqual(n["retried"], 4)
        self.assertEqual(n["escalated_first"], 4)
        self.assertEqual(n["relaxed_first"], 2)

    def bad(self, cell, arm, **kw):
        with self.assertRaises(RuntimeError):
            S.check_arms(all_rows({(cell, arm): kw}))

    def path(self, arm, i, **kw):
        p = copy.deepcopy(arm_row("c1", arm)["path"])
        p[i].update(kw)
        return p

    def test_each_guard_fails(self):
        self.bad("c1", "L/base", attempts=[5, 5])
        self.bad("c1", "L/X100", start_ids=[1, 3])
        self.bad("c1", "L/X", attempts=[1, 2, 3, 4, 5])
        self.bad("c1", "L/X30E", valid=False)
        self.bad("c1", "L/X30H", final_read=dict(legalized=1))
        self.bad("c2", "L/X30", refusal_hist={S.FOUND: 1, "PN_OTHER": 1})
        self.bad("c1", "L/X30H", path=self.path("L/X30H", 2, used=5, used1=5))
        self.bad("c1", "L/X", path=self.path("L/X", 1, used=3, used1=3))
        self.bad("c1", "L/X30H", path=self.path("L/X30H", 2, master=11))     # a second stage below its first
        self.bad("c1", "L/X30E", cost=1.)

    def test_the_uncapped_stage_of_x30h_may_exceed_the_budget_left(self):
        p = self.path("L/X30H", 1, used=9, used1=9)
        rows = all_rows({("c1", "L/X30H"): dict(path=p), ("c1", "L/base"): dict(path=[rec(master=13, used=9)])})
        S.check_arms(rows)

    def test_determinism_guards_fail(self):
        self.bad("c1", "L/X30E", path=self.path("L/X30E", 0, master=9, runs1=9))           # not X30's prefix
        self.bad("c1", "L/X30E", path=self.path("L/X30E", 1, retry=None))                  # no retry where X30 stopped
        self.bad("c1", "L/X30E", path=self.path("L/X30E", 1, master=11, runs1=11))         # not X100's first plan
        self.bad("c1", "L/X30E", path=self.path("L/X30E", 2, used2=1))                     # not L/X's first plan
        self.bad("c1", "L/X", path=self.path("L/X", 0, master=13, runs1=13))               # the same, from L/X's side
        self.bad("c1", "L/X100", path=self.path("L/X100", 0, master=11, runs1=11))
        self.bad("c1", "L/X30H", path=self.path("L/X30H", 1, master=14, runs1=14))         # not L/base's first plan
        self.bad("c1", "L/X30E", path=arm_row("c1", "L/X30E")["path"][:1])                 # stopped with X30
        over = {("c2", "L/X30"): dict(attempts=[7]), ("c2", "L/X30E"): dict(attempts=[7, 8]),
                ("c2", "L/X30H"): dict(attempts=[8, 7])}
        with self.assertRaises(RuntimeError):                                               # not X30's attempts
            S.check_arms(all_rows(over))
        del over[("c2", "L/X30H")]
        S.check_arms(all_rows(over))

    def test_where_x30_never_stopped_the_rules_are_x30(self):
        x30 = [rec(master=10, used=0, used1=0)]                    # no routed key: the budget ended the plan
        over = {(c, "L/X30"): dict(path=x30, attempts=[7, 8]) for c in CELLS2}
        same = dict(path=[dict(x, det=30., cost=30., retry=None) for x in x30], attempts=[7, 8], sol=[1, 2])
        for c in CELLS2:
            over[(c, "L/X30E")] = dict(same)
            over[(c, "L/X30H")] = dict(same)
        n = S.check_arms(all_rows(over))
        self.assertEqual((n["prefix"], n.get("retried", 0), n.get("escalated_first", 0)), (4, 0, 0))
        over[("c2", "L/X30H")] = dict(same, sol=[1, 2, 7])
        with self.assertRaises(RuntimeError):
            S.check_arms(all_rows(over))

    def test_a_missing_arm_fails(self):
        rows = [r for r in all_rows() if not (r["cell"] == "c2" and r["arm"] == "L/X")]
        with self.assertRaises(RuntimeError):
            S.check_arms(rows)
        rows = all_rows()
        with self.assertRaises(RuntimeError):                     # an arm twice on a cell
            S.check_arms(rows + [dict(next(r for r in rows if r["cell"] == "c1" and r["arm"] == "L/X30"))])

    def test_check_q(self):
        good = {"a": dict(model=S.MODEL, n=5, U=6), "b": dict(model=S.MODEL, n=6, U=6)}
        self.assertEqual(S.check_q(good), {"q": 2})
        for bad in (dict(model="pq-other", n=5, U=6), dict(model=S.MODEL, n=0, U=6), dict(model=S.MODEL, n=7, U=6)):
            with self.assertRaises(RuntimeError):
                S.check_q({"a": bad})


# ---------------------------------------------------------------- the oracle and V
def ceil(c, ALL=20, status="FEASIBLE", new=3, budget=4, routed=None, fstatus="FEASIBLE", made=None):
    made = list(range(7, 7 + new)) if made is None else made
    return dict(cell=c, budget=budget, runs=500, bk=15, ALL=ALL, ALL_status=status, ALL_bound=ALL + 3,
                fewest=dict(status=fstatus, new=new, routed=ALL if routed is None else routed, wall_s=1.0,
                            sol=[1, 2, 7]),
                made=made, truncated=len(made) > budget, arms={"ALL": dict(routed=ALL, status=status)})


def oc_row(c, routed=19, attempts=(7, 8, 9), refused=(), **kw):
    r = dict(cell=c, arm="OC", routed=routed, runs=500, start_ids=[1, 2], budget=4, attempts=list(attempts),
             sol=[1, 2], refused=list(refused), refusal_hist={S.FOUND: len(refused)}, valid=True,
             final_read=dict(legalized=0, status="FEASIBLE"))
    r.update(kw)
    return r


def vis_of(c, v=None, **over):
    out = {a: dict(V=12, by="FEASIBLE", legalized=0, replay_same=True) for a in S.ARMS}
    out["OC"] = dict(V=20, by="FEASIBLE", legalized=0, replay_same=True)
    for a, x in (v or {}).items():
        out[a] = dict(out[a], **x)
    return dict(cell=c, visible=out, wall_s=1.0, peak_mb=1)


class Oracle(unittest.TestCase):
    def test_good_and_unproven_pass(self):
        ceils = {c: ceil(c) for c in CELLS2}
        n = S.check_oracle(ceils, [oc_row(c) for c in CELLS2])
        self.assertEqual((n["mechanical"], n["fewest_routes_all"], n["all_optimal"], n["truncated"]), (2, 2, 0, 0))

    def test_a_fewest_solution_over_the_budget_is_a_reading(self):
        ceils = {"c1": ceil("c1", new=6, budget=4), "c2": ceil("c2", status="OPTIMAL")}
        n = S.check_oracle(ceils, [oc_row(c, attempts=(7, 8, 9, 10)) for c in CELLS2])
        self.assertEqual((n["truncated"], n["all_optimal"]), (1, 1))
        self.assertTrue(ceils["c1"]["truncated"])

    def test_oracle_guards_fail(self):
        with self.assertRaises(RuntimeError):
            S.check_oracle({"c1": ceil("c1", routed=19)}, [oc_row("c1")])
        with self.assertRaises(RuntimeError):
            S.check_oracle({"c1": ceil("c1")}, [oc_row("c1", valid=False)])
        with self.assertRaises(RuntimeError):
            S.check_oracle({"c1": ceil("c1")}, [oc_row("c1", attempts=(7, 7))])
        with self.assertRaises(RuntimeError):
            S.check_oracle({"c1": ceil("c1")}, [oc_row("c1", refusal_hist={"PN_OTHER": 1})])


class Visible(unittest.TestCase):
    def setUp(self):
        self.rows = all_rows()
        self.oc = [oc_row(c) for c in CELLS2]
        self.ceils = {c: ceil(c) for c in CELLS2}

    def check(self, vis, ceils=None):
        return S.check_visible(vis, self.rows, self.oc, ceils or self.ceils)

    def test_good_rows_pass_and_count(self):
        n = self.check({c: vis_of(c) for c in CELLS2})
        self.assertEqual((n["visible"], n["replayed"], n["oc_visible_all"], n.get("above_all", 0)), (14, 14, 2, 0))

    def test_above_an_unproven_ceiling_is_counted_not_stopped(self):
        n = self.check({"c1": vis_of("c1", {"L/X": dict(V=21)}), "c2": vis_of("c2")})
        self.assertEqual(n["above_all"], 1)
        with self.assertRaises(RuntimeError):
            self.check({"c1": vis_of("c1", {"L/X": dict(V=21)}), "c2": vis_of("c2")},
                       {"c1": ceil("c1", status="OPTIMAL"), "c2": ceil("c2")})

    def test_visible_guards_fail(self):
        for v in ({"L/X30": dict(replay_same=False)}, {"L/X100": dict(legalized=1)}, {"L/base": dict(V=9)},
                  {"OC": dict(V=18)}, {"OC": dict(V=19, replay_same=False)},
                  {"OC": dict(V=19)}):                                 # OC made all of fewest's, V(OC) under ALL*
            with self.assertRaises(RuntimeError, msg=v):
                self.check({"c1": vis_of("c1", v), "c2": vis_of("c2")})

    def test_a_truncated_or_refused_oc_need_not_reach_all(self):
        self.oc = [oc_row("c1", attempts=(7, 8)), oc_row("c2", refused=(9,))]
        n = self.check({c: vis_of(c, {"OC": dict(V=19)}) for c in CELLS2})
        self.assertEqual(n.get("oc_visible_all", 0), 0)

    def test_mechanical(self):
        m = S.mechanical(self.rows, self.oc, self.ceils, CELLS2)
        self.assertTrue(all(m.values()), m)
        m = S.mechanical(self.rows, [oc_row("c1", start_ids=[1, 3]), oc_row("c2")], self.ceils, CELLS2)
        self.assertFalse(m["same_starts"])
        m = S.mechanical(self.rows, self.oc[:1], self.ceils, CELLS2)
        self.assertFalse(m["oc_every_cell"])
        m = S.mechanical(self.rows[1:], self.oc, self.ceils, CELLS2)
        self.assertFalse(m["every_arm"])
        hi = [oc_row("c1", routed=21), oc_row("c2")]
        self.assertTrue(S.mechanical(self.rows, hi, self.ceils, CELLS2)["below_proven_ceiling"])
        proven = dict(self.ceils, c1=ceil("c1", status="OPTIMAL"))
        self.assertFalse(S.mechanical(self.rows, hi, proven, CELLS2)["below_proven_ceiling"])


# ---------------------------------------------------------------- gate
def gate_inputs(vals, costs=None, runs=None):
    """vals: cell -> {arm: routed} for the six arms (missing ones as L/base), OC and ALL*; costs: arm -> the cost of
    each of its rows (a one-call path whose cost key is that)."""
    costs = costs or {}
    rows, oc_rows, ceils, vis = [], [], {}, {}
    for c, v in vals.items():
        n = (runs or {}).get(c, 500)
        for a in S.ARMS:
            r = v.get(a, v["L/base"])
            rows.append(dict(cell=c, arm=a, table="L", planner=a[2:], routed=r, runs=n, budget=5, attempts=[1, 2],
                             refused=[], task_s=1.0, peak_mb=10, final_read=dict(status="FEASIBLE"),
                             path=[dict(used=1, left=2, master_status="FEASIBLE", status2=None, master_s=2.0,
                                        cost=costs.get(a, 10.))]))
        oc_rows.append(dict(cell=c, arm="OC", routed=v["OC"], runs=n, attempts=[1], refused=[],
                            final_read=dict(status="FEASIBLE")))
        ceils[c] = ceil(c, ALL=v.get("ALL*", v["OC"] + 5))
        vis[c] = dict(cell=c, visible={**{a: dict(V=v.get(a, v["L/base"]) + 2) for a in S.ARMS},
                                       "OC": dict(V=v["OC"] + 1)})
    return rows, oc_rows, ceils, vis


def ru_inputs():
    cells = ("f1-n250-s9", "f2-n250-s9", "f3-n250-s9", "f4-n250-s9", "f5-n250-s9")
    ru_rows = [dict(cell=c, runs=250) for c in cells]
    g = dict(cells={}, cell_costs={})
    for i, c in enumerate(cells):
        g["cells"][c] = {"L/base": 180, "L/X30": 160, "L/X30H": 180, "L/X30E": 185, "L/X100": 186 + (i == 0),
                         "L/X": 186, "L/S": 1, "OC": 190, "ALL*": 200}
        g["cell_costs"][c] = {"L/base": 60., "L/X30": 80., "L/X30H": 200., "L/X30E": 300., "L/X100": 400.,
                              "L/X": 1000., "L/S": 5.}
    return ru_rows, g


class Gate(unittest.TestCase):
    CELLS = ("a", "b", "c")

    def run_gate(self, arm_vals, lx=300, costs=None, lb=290, oc=305, runs=None):
        vals = {}
        for i, c in enumerate(self.CELLS):
            v = {"L/base": lb, "L/X": lx, "OC": oc}
            v.update({a: x[i] for a, x in arm_vals.items()})
            vals[c] = v
        return S.gate(*gate_inputs(vals, costs, runs), *ru_inputs(), cells=self.CELLS)

    def test_room_needs_one_percent_over_best6_and_a_positive_lower_bound(self):
        g = self.run_gate({})                                         # OC - Best6 = +5 x 3 = 15 of 1500 = 1 %
        self.assertEqual((g["decision"], g["checks"]["room"]), ("room", True))
        self.assertEqual(g["sets"]["RV500"]["diffs"]["Rr"]["sum"], 15)
        g = self.run_gate({}, oc=304)                                 # +12 < 1 %
        self.assertNotEqual(g["decision"], "room")
        g = self.run_gate({"L/X100": [301, 301, 301]})                # Best6 is the cellwise max, not L/X
        self.assertEqual(g["sets"]["RV500"]["diffs"]["Rr"]["sum"], 12)
        self.assertNotEqual(g["decision"], "room")
        g = self.run_gate({"L/X30E": [310, 270, 270], "L/X": [300, 300, 300]}, oc=305)   # one cell carries it
        self.assertEqual(g["sets"]["RV500"]["sums"]["Best6"], 910)
        self.assertEqual(g["cells"]["a"]["Best6"], 310)

    def test_room_needs_the_lower_bound_above_zero(self):
        vals = {"a": {"L/base": 290, "L/X": 300, "OC": 330}, "b": {"L/base": 290, "L/X": 300, "OC": 300},
                "c": {"L/base": 290, "L/X": 300, "OC": 299}}
        g = S.gate(*gate_inputs(vals), *ru_inputs(), cells=self.CELLS)
        d = g["sets"]["RV500"]["diffs"]["Rr"]
        self.assertEqual(d["sum"], 29)
        self.assertLessEqual(d["lower"], 0)
        self.assertNotEqual(g["decision"], "room")

    def test_cheap_needs_a_fifth_of_l_xs_cost_and_runs_within_one_percent(self):
        costs = {"L/X": 100., "L/X30": 20., "L/X100": 50., "L/X30E": 21., "L/X30H": 30., "L/base": 25.}
        g = self.run_gate({"L/X30": [295, 296, 296]}, costs=costs, oc=300)      # -13 of 1500 at rho 0.2
        self.assertEqual((g["decision"], g["checks"]["cheap"]), ("cheap", ["L/X30"]))
        self.assertEqual(g["sets"]["RV500"]["rho"]["L/X30"], .2)
        g = self.run_gate({"L/X30": [295] * 3}, costs=costs, oc=300)            # -15 = 1 %: not within
        self.assertEqual(g["decision"], "steep")
        g = self.run_gate({"L/X30E": [300] * 3, "L/X30": [250] * 3}, costs=costs, oc=300)   # equal runs at rho 0.21
        self.assertEqual(g["decision"], "steep")

    def test_l_base_is_a_candidate_for_cheap(self):
        costs = {"L/X": 100., "L/base": 10., "L/X30": 50., "L/X100": 50., "L/X30E": 50., "L/X30H": 50.}
        g = self.run_gate({}, lb=299, costs=costs, oc=300)
        self.assertEqual((g["decision"], g["checks"]["cheap"]), ("cheap", ["L/base"]))

    def test_room_comes_before_cheap(self):
        costs = {"L/X": 100., "L/base": 10., "L/X30": 50., "L/X100": 50., "L/X30E": 50., "L/X30H": 50.}
        g = self.run_gate({}, lb=299, costs=costs, oc=320)
        self.assertEqual(g["decision"], "room")
        self.assertEqual(g["checks"]["cheap"], ["L/base"])

    def test_the_lower_bound_weighs_the_cells_by_their_runs(self):
        runs = dict(a=479, b=493, c=507)
        vals = {"a": {"L/base": 290, "L/X": 300, "OC": 310}, "b": {"L/base": 290, "L/X": 300, "OC": 302},
                "c": {"L/base": 290, "L/X": 300, "OC": 306}}
        g = S.gate(*gate_inputs(vals, runs=runs), *ru_inputs(), cells=self.CELLS)
        d = g["sets"]["RV500"]["diffs"]["Rr"]
        self.assertEqual(d["lower"], E.A.lower([10, 2, 6], [479, 493, 507]))
        self.assertNotEqual(d["lower"], E.A.lower([10, 2, 6], [1, 1, 1]))
        self.assertEqual((d["sum"], d["rel"], g["sets"]["RV500"]["runs"]), (18, 18 / 1479, 1479))

    def test_readings(self):
        costs = {"L/base": 3., "L/X": 100., "L/X30": 20., "L/X100": 50., "L/X30E": 30., "L/X30H": 25.}
        g = self.run_gate({"L/X30": [260] * 3, "L/X100": [299] * 3, "L/X30E": [298] * 3, "L/X30H": [280] * 3},
                          costs=costs)
        r = g["readings"]
        self.assertEqual(r["master"]["L/X"]["cost"], 300.)
        self.assertEqual(g["sets"]["RV500"]["costs"]["L/X30E"], 90.)
        self.assertEqual(g["sets"]["RV500"]["rho"]["L/X30E"], .3)
        self.assertEqual(r["frontier"], ["L/base", "L/X30E", "L/X100", "L/X"])       # L/base beats X30 and X30H
        self.assertEqual(r["gains"]["L/X30E"]["sum"], 24)
        self.assertEqual(r["room"]["OC-L/X100"]["sum"], 18)
        self.assertEqual(r["diffs"]["Rx"]["sum"], 15)
        self.assertEqual(r["diffs"]["ALL*-OC"]["sum"], 15)
        self.assertEqual(r["diffs"]["ALL*-Best6"]["sum"], 30)
        self.assertEqual(r["visible"]["shortfall"]["L/X30"], 6)
        self.assertEqual(r["visible"]["shortfall"]["OC"], 3)
        self.assertEqual(r["visible"]["shortfall_rows"], 18)
        self.assertEqual(r["visible"]["diffs"]["L/X30E-L/X"]["sum"], -6)
        self.assertEqual(r["visible"]["diffs"]["Rx"]["sum"], 12)
        self.assertEqual(r["master"]["L/X30"]["master_s"], 6.)
        self.assertEqual((r["master"]["L/X30"]["unspent"], r["master"]["L/X30"]["stopped_left"]), (9, 3))
        self.assertEqual(r["best6_from"]["a"], ["L/X"])
        self.assertEqual(r["above"], [])
        self.assertEqual(r["above_all"], [])
        self.assertEqual(r["oracle"]["a"]["fewest"]["new"], 3)
        self.assertEqual(g["cells"]["a"]["ALL*"], 310)
        self.assertEqual(g["cell_costs"]["a"]["L/X30E"], 30.)
        self.assertEqual(g["sets"]["RV500"]["sums"]["OC"], 915)
        r = self.run_gate({"L/X100": [302] * 3}, costs=costs)["readings"]   # Best6 is not L/X: Rx is OC - L/X
        self.assertEqual((r["diffs"]["Rx"]["sum"], r["diffs"]["ALL*-Best6"]["sum"]), (15, 24))

    def test_above_and_above_all(self):
        g = self.run_gate({"L/X30E": [306] * 3})
        self.assertEqual(g["readings"]["above"], ["L/X30E"])
        vals = {c: {"L/base": 290, "L/X": 300, "OC": 305, "ALL*": 302} for c in self.CELLS}
        g = S.gate(*gate_inputs(vals), *ru_inputs(), cells=self.CELLS)
        self.assertEqual(g["readings"]["above_all"], [(c, "OC") for c in self.CELLS])

    def test_scale_reads_rus_cells_of_the_same_families(self):
        g = self.run_gate({})
        s = g["scale"]
        self.assertEqual(s["SAME250"]["cells"], ["f1-n250-s9", "f3-n250-s9", "f5-n250-s9"])
        self.assertEqual(s["SAME250"]["runs"], 750)
        self.assertEqual(s["SAME250"]["sums"]["Best6"], 187 + 186 + 186)
        self.assertEqual(s["SAME250"]["diffs"]["Rr"]["sum"], 3 + 4 + 4)
        self.assertEqual(s["SAME250"]["rel"]["Rr"], 11 / 750)
        self.assertEqual(s["D250"]["runs"], 1250)
        self.assertEqual(s["D250"]["rho"]["L/X100"], .4)
        self.assertEqual(s["D250"]["rel"]["L/X30-L/X"], -130 / 1250)
        self.assertNotIn("L/S", s["D250"]["sums"])
        self.assertEqual(s["RV500"]["rel"]["Rr"], g["sets"]["RV500"]["diffs"]["Rr"]["rel"])


if __name__ == "__main__":
    unittest.main()
