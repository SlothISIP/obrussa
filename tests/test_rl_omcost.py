"""RU: the stop rules (rl/gen_omcost.py) against gen_omplan.gen_om_x on toys and with a master that is forced to plan
no unmade candidate, X30 on a real cell against RT's L/C, and the driver's tasks, pins, guards and gate
(scripts/rl_omcost.py)."""
from collections import Counter
import copy
from pathlib import Path
import sys
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import gen_omcost as C
import gen_omplan as P
import rl_omcost as T
import test_n2_gen as T2

G = P.G
toy = T2.toy
EXTRA = ("master_s", "det", "cost", "retry")


def strip(path):
    return [{k: v for k, v in x.items() if k not in EXTRA} for x in path]


class Forced:
    """P.master, except that the calls `stuck` picks return the made-only plan (no unmade candidate)."""

    def __init__(self, stuck):
        self.stuck, self.calls, self.orig = stuck, [], P.master

    def __call__(self, k, tau, hint, det, pen, cap=None, det2=0.):
        self.calls.append(dict(made=len(k.order), hint=list(hint), det=det, cap=cap, det2=det2))
        ux, uy, val, st, clauses, info = self.orig(k, tau, hint, det, pen, cap, det2)
        if self.stuck(len(self.calls) - 1, self.calls[-1]):
            info = dict(info, used1=0, runs1=len(ux), status2=None, used2=None)
            return ux, [], len(ux), st, clauses, info
        return ux, uy, val, st, clauses, info

    def __enter__(self):
        P.master = self
        return self

    def __exit__(self, *a):
        P.master = self.orig


class ArmTable(unittest.TestCase):
    def test_the_arms_are_rts_x_at_a_smaller_det_with_a_stop_rule(self):
        self.assertEqual(C.LADDER, (30., 100., 300.))
        self.assertEqual(C.ARMS, {"X30": dict(det=30., cap=True, det2=30., rule=None),
                                  "X100": dict(det=100., cap=True, det2=30., rule=None),
                                  "X30E": dict(det=30., cap=True, det2=30., rule="E"),
                                  "X30H": dict(det=30., cap=True, det2=30., rule="H")})
        self.assertEqual(P.PLANNERS["X"], dict(det=300., cap=True, det2=30.))
        self.assertEqual(C.LADDER[-1], P.PLANNERS["X"]["det"])
        self.assertEqual((C.TAU, C.SDET), (P.TAU, P.SDET))

    def test_escalate_and_cost(self):
        self.assertEqual([C.escalate(d) for d in (30., 50., 100., 300., 400.)], [100., 100., 300., None, None])
        self.assertEqual(C.cost(30., 30., dict(status2="FEASIBLE")), 60.)
        self.assertEqual(C.cost(30., 30., dict(status2=None)), 30.)
        self.assertEqual(C.cost(300., 0., dict(status2=None)), 300.)
        self.assertEqual(C.spec_cost(P.PLANNERS["X"], dict(status2="OPTIMAL")), 330.)
        self.assertEqual(C.spec_cost(P.PLANNERS["S"], dict(status2=None)), 300.)
        self.assertEqual(C.spec_cost(P.PLANNERS["X"], dict(status2=None, cost=7.)), 7.)


class RuleNone(unittest.TestCase):
    def test_gen_om_r_without_a_rule_is_gen_om_x(self):
        for seed in (16, 17):
            base, union, fails = T2.hard(seed)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                for cap, det2 in ((True, 30.), (False, 0.), (True, 0.), (False, 30.)):
                    o1, p1 = P.gen_om_x(G.Known(c), 8, .75, 30., 5., cap, det2)
                    o2, p2 = C.gen_om_r(G.Known(c), 8, .75, 30., 5., cap, det2)
                    self.assertEqual(o2, o1, (seed, cap, det2))
                    self.assertTrue(o1)
                    self.assertEqual(strip(p2), strip(p1))
                    self.assertEqual([x["retry"] for x in p2], [None] * len(p2))
                    self.assertEqual([x["cost"] for x in p2], [C.cost(30., det2, x) for x in p2])

    def test_without_a_rule_a_plan_of_no_unmade_candidate_stops(self):
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            with Forced(lambda i, x: True) as f:
                o, p = C.gen_om_r(G.Known(G.Cell(t.cell)), 8, .75, 30., 5., True, 30.)
            self.assertEqual((o, len(p), len(f.calls)), ([], 1, 1))
            self.assertEqual(p[0]["routed"], len(p[0]["routed"] * [0]))


class Escalate(unittest.TestCase):
    def test_a_stuck_plan_climbs_the_ladder_with_the_same_hint_and_drops_back(self):
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            with Forced(lambda i, x: i in (0, 1)) as f:
                o, p = C.gen_om_r(G.Known(c), 8, .75, 30., 5., True, 30., "E")
            self.assertEqual([x["det"] for x in p][:4], [30., 100., 300., 30.])
            self.assertEqual([x["retry"] for x in p][:4], [None, "E", "E", None])
            self.assertEqual([x["det"] for x in f.calls][:4], [30., 100., 300., 30.])
            self.assertEqual(f.calls[0]["hint"], f.calls[1]["hint"])
            self.assertEqual(f.calls[1]["hint"], f.calls[2]["hint"])
            self.assertEqual([x["made"] for x in p][:3], [0, 0, 0])
            self.assertGreater(p[3]["made"], 0)
            self.assertEqual([x["cap"] for x in f.calls][:3], [8, 8, 8])
            self.assertEqual([x["used"] for x in p][:2], [0, 0])
            self.assertTrue(p[2]["used"] > 0 and o)
            self.assertEqual([x["cost"] for x in p][:2], [30., 100.])

    def test_the_top_of_the_ladder_stops(self):
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            with Forced(lambda i, x: True) as f:
                o, p = C.gen_om_r(G.Known(G.Cell(t.cell)), 8, .75, 30., 5., True, 30., "E")
            self.assertEqual(o, [])
            self.assertEqual([x["det"] for x in p], [30., 100., 300.])
            self.assertTrue(all("routed" in x for x in p))

    def test_a_later_stuck_plan_climbs_again(self):
        base, union, fails = T2.hard(17)
        with toy(base, union, fails) as t:
            with Forced(lambda i, x: x["made"] > 0 and x["det"] == 30.) as f:
                o, p = C.gen_om_r(G.Known(G.Cell(t.cell)), 8, .75, 30., 5., True, 30., "E")
            later = [x for x in p if x["made"] > 0]
            self.assertEqual([x["det"] for x in later][:2], [30., 100.])
            self.assertEqual(later[1]["retry"], "E")
            i = p.index(later[0])
            self.assertEqual(len(f.calls), len(p))
            self.assertEqual(f.calls[i]["hint"], f.calls[i + 1]["hint"])           # the same hint one rung up
            self.assertNotEqual(sorted(f.calls[i]["hint"]), sorted(f.calls[0]["hint"]))   # the last plan, not the start


class Hint(unittest.TestCase):
    def test_a_stuck_plan_asks_the_uncapped_stage_and_takes_its_plan_as_the_hint(self):
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            with Forced(lambda i, x: i == 0) as f:
                o, p = C.gen_om_r(G.Known(c), 8, .75, 30., 5., True, 30., "H")
            self.assertEqual([x["retry"] for x in p][:3], [None, C.RELAX, "H"])
            self.assertEqual([(x["cap"], x["det"], x["det2"]) for x in f.calls][:3],
                             [(8, 30., 30.), (None, 30., 0.), (8, 30., 30.)])
            self.assertEqual(f.calls[1]["hint"], f.calls[0]["hint"])
            k = G.Known(c)
            ux, uy, *_ = P.master(k, .75, f.calls[1]["hint"], 30., {x: -G.exp_block(k, x, G.by_parent(k, list(k.sol_b)))[0]
                                                                    for x in k.X if x not in k.made and k.P[x] is not None})
            self.assertEqual(f.calls[2]["hint"], ux + uy)
            self.assertEqual((p[1]["cost"], p[1]["status2"]), (30., None))
            self.assertEqual((p[0]["routed"], p[1]["routed"]), (len(G.Known(c).sol_b), len(G.Known(c).sol_b)))
            self.assertEqual(p[1]["used"], len(uy))
            self.assertTrue(o)

    def test_it_stops_when_the_uncapped_stage_or_the_retry_plans_none(self):
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            with Forced(lambda i, x: i in (0, 1)):
                o, p = C.gen_om_r(G.Known(c), 8, .75, 30., 5., True, 30., "H")
            self.assertEqual((o, [x["retry"] for x in p]), ([], [None, C.RELAX]))
            with Forced(lambda i, x: i in (0, 2)):
                o, p = C.gen_om_r(G.Known(c), 8, .75, 30., 5., True, 30., "H")
            self.assertEqual((o, [x["retry"] for x in p]), ([], [None, C.RELAX, "H"]))

    def test_each_stuck_step_retries_once(self):
        base, union, fails = T2.hard(17)
        with toy(base, union, fails) as t:
            with Forced(lambda i, x: x["cap"] is not None and x["made"] in (0, 2)) as f:
                o, p = C.gen_om_r(G.Known(G.Cell(t.cell)), 8, .75, 30., 5., True, 30., "H")
            self.assertEqual(Counter(x["retry"] for x in p)[C.RELAX], Counter(x["made"] for x in p
                                                                             if x["retry"] == C.RELAX).total())
            self.assertGreaterEqual(Counter(x["retry"] for x in p)[C.RELAX], 1)
            self.assertLessEqual(max(Counter(x["made"] for x in p if x["retry"] == C.RELAX).values()), 1)


class PlanRun(unittest.TestCase):
    def test_plan_run_sends_x30_and_x100_to_gen_om_x(self):
        got = []
        orig_x, orig_r = P.gen_om_x, C.gen_om_r

        class K:
            state = "the state"

            def __init__(self, *a):
                pass

        def fake_x(k, L_, tau, det, sdet, cap=False, det2=0., path=None):
            got.append(("x", L_, tau, det, sdet, cap, det2))
            return [], path

        def fake_r(k, L_, tau, det, sdet, cap=False, det2=0., rule=None, path=None):
            got.append(("r", L_, tau, det, sdet, cap, det2, rule))
            return [], path

        class Env:
            budget = 9

        orig_k = C.E.Known
        P.gen_om_x, C.gen_om_r, C.E.Known = fake_x, fake_r, K
        try:
            for a in C.ARMS:
                self.assertEqual(C.plan_run(Env(), None, None, a), ("the state", []))
        finally:
            P.gen_om_x, C.gen_om_r, C.E.Known = orig_x, orig_r, orig_k
        self.assertEqual(got, [("x", 9, .75, 30., .05, True, 30.), ("x", 9, .75, 100., .05, True, 30.),
                               ("r", 9, .75, 30., .05, True, 30., "E"), ("r", 9, .75, 30., .05, True, 30., "H")])


class RealCell(unittest.TestCase):
    @frozen.needs("rt-omplan-1120")
    def test_x30_on_f1_is_rts_l_c_first_plan(self):
        import rl_search as RS
        cell = "f1-n250-s9"
        rt = {r["arm"]: r for r in RS.read(T.RT_OUT / "rows.json") if r["cell"] == cell}
        env = RS.env_of(cell)
        meta = P.E.D.N3.Meta(env.dc)
        q = RS.read(T.RT_OUT / "q.json")
        qtab = T.T.read_q(T.RT_OUT / "q" / f"{cell}.npz", q[cell]["sha256"])
        st, path = C.plan_run(env, meta, qtab, "X30")
        lc = rt["L/C"]["path"][0]
        self.assertEqual((path[0]["runs1"], path[0]["used1"], path[0]["status1"]),
                         (lc["master"], lc["used"], lc["master_status"]))
        self.assertEqual((len(path), list(st.attempted), path[0]["used"]), (1, [], 0))   # RT 10.4: stuck at the start
        self.assertEqual(rt["L/C"]["attempts"], [])


# ---------------------------------------------------------------- the driver
class Driver(unittest.TestCase):
    def test_cells_arms_and_preserve(self):
        self.assertEqual(T.CELLS, T.T.CELLS)
        self.assertEqual(T.D250, T.T.D250)
        self.assertEqual(T.ARMS, ("L/base", "L/X30", "L/X100", "L/X30E", "L/X30H"))
        self.assertEqual(T.RT_ARMS, ("L/S", "L/C", "L/F", "L/X"))
        self.assertEqual((T.REF, T.TH, T.RHO), ("L/X", .01, .2))
        self.assertIn(T.RT_OUT, T.PRESERVE)
        self.assertTrue(set(T.T.PRESERVE) < set(T.PRESERVE))

    def test_tasks_cover_every_arm_and_put_the_longest_first(self):
        ts = T.tasks()
        self.assertEqual(len(ts), 25)
        self.assertEqual(len(set(ts)), 25)
        self.assertEqual(Counter(p for _, p in ts), Counter({p: 5 for p in T.PLANNERS}))
        self.assertEqual([p for _, p in ts[:5]], ["X30E"] * 5)
        self.assertEqual(ts[0], ("f5-n250-s9", "X30E"))
        self.assertEqual([p for _, p in ts[-5:]], ["base"] * 5)
        w = [T.WEIGHT[p] for _, p in ts]
        self.assertEqual(w, sorted(w, reverse=True))

    @frozen.needs("m0b")
    def test_pins_hold_rt_outputs_and_rts_pins(self):
        p = T.pins()
        for n in ("rows.json", "q.json", "gate.json", "run.json") + tuple(f"q/{c}.npz" for c in T.CELLS):
            self.assertIn(f"build/rt-omplan-1120/{n}", p)
        self.assertTrue(set(T.T.pins()) <= set(p))
        self.assertEqual(len(p), len(T.T.pins()) + 9)

    def test_path_cost(self):
        x = dict(status2="FEASIBLE")
        self.assertEqual(T.path_cost("X", [x, dict(status2=None)]), 630.)
        self.assertEqual(T.path_cost("base", [dict(status2=None)] * 3), 90.)
        self.assertEqual(T.path_cost("X30", [x, x]), 120.)
        self.assertEqual(T.path_cost("X30E", [dict(x, cost=130.), dict(status2=None, cost=300.)]), 430.)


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
LX1 = dict(master=12, used=2, status2="FEASIBLE", used2=2)              # RT L/X's first plan
LB1 = dict(master=13, used=5)                                           # L/base's first plan


def rt_rows():
    out = []
    for c in CELLS2:
        for a, path, att in (("L/base", [rec(**LB1)], [5, 6]), ("L/S", [rec(master=13, used=5)], [5, 6]),
                             ("L/C", [rec(**STUCK)], []), ("L/F", [rec(status2="FEASIBLE", used2=2)], [7, 8]),
                             ("L/X", [rec(**LX1), rec(made=2, left=2, master=12, used=2, status2="FEASIBLE",
                                                       used2=1)], [7, 8, 9])):
            out.append(dict(cell=c, arm=a, table="L", planner=a[2:], routed=11, runs=100, start_ids=[1, 2], budget=4,
                            attempts=att, sol=[1, 2, 5], visible=dict(V=12), path=path, task_s=1.0, refused=[]))
    return out


def arm_row(cell, arm, routed=10, **kw):
    p = arm[2:]
    paths = {"base": ([rec(**LB1)], [5, 6]),
             "X30": ([rec(**STUCK)], []),
             "X100": ([rec(**STUCK)], []),
             "X30E": ([rec(**STUCK, det=30., cost=30., retry=None), rec(**STUCK, det=100., cost=100., retry="E"),
                       rec(**LX1, det=300., cost=330., retry="E", routed=11)], [7, 8]),
             "X30H": ([rec(**STUCK, det=30., cost=30., retry=None), rec(**LB1, det=30., cost=30., retry=C.RELAX,
                                                                         routed=10),
                       rec(master=12, used=2, status2="FEASIBLE", used2=2, det=30., cost=60., retry="H")], [7, 8])}
    path, att = paths[p]
    r = dict(cell=cell, arm=arm, table="L", planner=p, routed=routed, runs=100, start_ids=[1, 2], budget=4,
             attempts=att, sol=[1, 2, 5] if p == "base" else [1, 2], refused=[], refusal_hist={T.FOUND: 0},
             valid=True, final_read=dict(legalized=0, status="FEASIBLE"),
             visible=dict(V=routed + 1, by="OPTIMAL", legalized=0), task_s=1.0, path=path)
    r.update(kw)
    r["cost"] = T.path_cost(p, r["path"]) if "cost" not in kw else kw["cost"]
    return r


def all_rows(over=None):
    over = over or {}
    return [arm_row(c, a, **over.get((c, a), {})) for c in CELLS2 for a in T.ARMS]


class Guards(unittest.TestCase):
    def test_good_rows_pass_and_count(self):
        n = T.check_arms(all_rows(), rt_rows())
        self.assertEqual(n["mechanical"], 10)
        self.assertEqual(n["base_rt"], 2)
        self.assertEqual(n["start"], 10)
        self.assertEqual(n["capped_plans"], 2 * (1 + 1 + 3 + 2))
        self.assertEqual(n["second_stage"], 4)
        self.assertEqual(n["visible"], 10)
        self.assertEqual(n["first_is_lc"], 2)
        self.assertEqual(n["prefix"], 4)
        self.assertEqual(n["retried"], 4)
        self.assertEqual(n["escalated_first"], 4)
        self.assertEqual(n["relaxed_first"], 2)

    def bad(self, cell, arm, **kw):
        with self.assertRaises(RuntimeError):
            T.check_arms(all_rows({(cell, arm): kw}), rt_rows())

    def path(self, arm, i, **kw):
        p = copy.deepcopy(arm_row("c1", arm)["path"])
        p[i].update(kw)
        return p

    def test_each_guard_fails(self):
        self.bad("c1", "L/base", attempts=[5, 7])
        self.bad("c2", "L/base", sol=[1, 2])
        self.bad("c1", "L/X100", start_ids=[1, 3])
        self.bad("c1", "L/X30E", attempts=[7, 7])
        self.bad("c1", "L/X30E", attempts=[1, 2, 3, 4, 5])
        self.bad("c1", "L/X30E", valid=False)
        self.bad("c1", "L/X30H", final_read=dict(legalized=1))
        self.bad("c2", "L/X30", refusal_hist={T.FOUND: 1, "PN_OTHER": 1})
        self.bad("c1", "L/X30H", path=self.path("L/X30H", 2, used=5, used1=5))
        self.bad("c1", "L/X30H", path=self.path("L/X30H", 2, master=11))     # a second stage below its first
        self.bad("c1", "L/X30E", cost=1.)
        self.bad("c1", "L/X100", visible=dict(V=9, by="OPTIMAL"))
        self.bad("c1", "L/X100", visible=dict(V=12, by="OPTIMAL", legalized=1))

    def test_the_uncapped_stage_of_x30h_may_exceed_the_budget_left(self):
        p = self.path("L/X30H", 1, used=9, used1=9)
        rows = all_rows({("c1", "L/X30H"): dict(path=p), ("c1", "L/base"): dict(path=[rec(master=13, used=9)])})
        T.check_arms(rows, rt_rows())

    def test_determinism_guards_fail(self):
        rt = rt_rows()
        next(r for r in rt if r["cell"] == "c1" and r["arm"] == "L/C")["path"][0]["master"] = 9
        with self.assertRaises(RuntimeError):                                              # not RT's L/C first stage
            T.check_arms(all_rows(), rt)
        self.bad("c1", "L/X30E", path=self.path("L/X30E", 0, master=9, runs1=9))           # not X30's prefix
        self.bad("c1", "L/X30E", path=self.path("L/X30E", 1, used=1, used1=1, routed=None))
        self.bad("c1", "L/X30E", path=self.path("L/X30E", 1, retry=None))                  # no retry where X30 stopped
        self.bad("c1", "L/X30E", path=self.path("L/X30E", 1, master=11, runs1=11))         # not X100's first plan
        self.bad("c1", "L/X30E", path=self.path("L/X30E", 2, used2=1))                     # not RT L/X's first plan
        self.bad("c1", "L/X30H", path=self.path("L/X30H", 1, master=14, runs1=14))         # not L/base's first plan
        short = arm_row("c1", "L/X30E")["path"][:1]
        self.bad("c1", "L/X30E", path=short)                                               # stopped with X30

    def test_where_x30_never_stopped_the_rules_are_x30(self):
        x30 = [rec(master=10, used=0, used1=0)]                    # no routed key: the budget ended the plan
        lc = [rec(**STUCK)]
        over = {(c, "L/X30"): dict(path=x30, attempts=[7, 8]) for c in CELLS2}
        same = dict(path=[dict(x, det=30., cost=30., retry=None) for x in x30], attempts=[7, 8], sol=[1, 2])
        for c in CELLS2:
            over[(c, "L/X30E")] = dict(same)
            over[(c, "L/X30H")] = dict(same)
        n = T.check_arms(all_rows(over), rt_rows())
        self.assertEqual((n["prefix"], n.get("retried", 0)), (4, 0))
        del lc
        over[("c2", "L/X30H")] = dict(same, sol=[1, 2, 7])
        with self.assertRaises(RuntimeError):
            T.check_arms(all_rows(over), rt_rows())

    def test_the_rules_share_x30s_attempts_before_their_first_retry(self):
        rt = rt_rows()
        for r in rt:
            if r["arm"] == "L/C":
                r["path"] = [rec(master=12, used=2)]                  # here RT's L/C made one plan before it stopped
        x30 = [rec(master=12, used=2, routed=11), rec(made=2, left=2, **STUCK)]
        over = {}
        for c in CELLS2:
            over[(c, "L/X30")] = dict(path=x30, attempts=[7, 8])
            over[(c, "L/X30E")] = dict(path=x30 + [rec(made=2, left=2, **STUCK, det=100., retry="E")],
                                       attempts=[7, 8])
            over[(c, "L/X30H")] = dict(path=x30 + [rec(made=2, left=2, **STUCK, det=30., retry=C.RELAX)],
                                       attempts=[7, 8])
        n = T.check_arms(all_rows(over), rt)
        self.assertEqual((n["prefix"], n["retried"], n.get("escalated_first", 0)), (4, 4, 0))
        for arm, att in (("L/X30H", [8, 7]), ("L/X30E", [7])):
            bad = dict(over)
            bad[("c2", arm)] = dict(over[("c2", arm)], attempts=att)
            with self.assertRaises(RuntimeError):
                T.check_arms(all_rows(bad), rt)

    def test_a_missing_arm_fails(self):
        rows = [r for r in all_rows() if not (r["cell"] == "c2" and r["arm"] == "L/X30H")]
        with self.assertRaises(RuntimeError):
            T.check_arms(rows, rt_rows())


def gate_rows(vals, costs=None, runs=None):
    """vals: cell -> {arm: routed} for the five arms and RT's four (missing ones as L/base) and OC; costs: arm -> the
    cost of each of its rows (a one-call path whose cost key is that)."""
    costs = costs or {}
    rows, rt, ceil_rows, ceil = [], [], [], {}
    for c, v in vals.items():
        n = (runs or {}).get(c, 100)
        for a in T.ARMS + T.RT_ARMS:
            r = v.get(a, v["L/base"])
            p = a[2:]
            k = costs.get(a, 10.)
            row = dict(cell=c, arm=a, table="L", planner=p, routed=r, runs=n, budget=5, attempts=[1, 2], refused=[],
                       task_s=1.0, visible=dict(V=r + 2),
                       path=[dict(used=1, left=2, master_status="FEASIBLE", status2=None, master_s=2.0, cost=k)])
            (rows if a in T.ARMS else rt).append(row)
        ceil_rows.append(dict(cell=c, arm="OC", routed=v["OC"]))
        ceil[c] = dict(ALL=v["OC"] + 5, visible={"OC": dict(V=v["OC"] + 5)})
    return rows, rt, ceil_rows, ceil


class Gate(unittest.TestCase):
    CELLS = ("a", "b", "c", "d", "e")

    def run_gate(self, arm_vals, lx=60, costs=None, lb=50, oc=62):
        vals = {}
        for i, c in enumerate(self.CELLS):
            v = {"L/base": lb, "L/X": lx, "OC": oc}
            v.update({a: x[i] for a, x in arm_vals.items()})
            vals[c] = v
        return T.gate(*gate_rows(vals, costs), cells=self.CELLS)

    def test_above_needs_one_percent_over_l_x_and_a_positive_lower_bound(self):
        g = self.run_gate({"L/X30E": [61] * 5})                     # +5 of 500 = 1 %
        self.assertEqual((g["decision"], g["checks"]["above"]), ("above", ["L/X30E"]))
        g = self.run_gate({"L/X30E": [61, 61, 61, 61, 60]})         # +4 < 1 %
        self.assertNotEqual(g["decision"], "above")
        g = self.run_gate({"L/X30E": [55, 55, 55, 55, 85]})         # +5 but one cell carries it
        self.assertLessEqual(g["sets"]["D250"]["diffs"]["L/X30E-L/X"]["lower"], 0)
        self.assertNotEqual(g["decision"], "above")

    def test_cheap_needs_a_fifth_of_l_xs_cost_and_runs_within_one_percent(self):
        costs = {"L/X": 100., "L/X30": 20., "L/X100": 50., "L/X30E": 21., "L/X30H": 30.}
        g = self.run_gate({"L/X30": [59, 59, 59, 59, 60]}, costs=costs)       # -4 of 500, rho 0.2
        self.assertEqual((g["decision"], g["checks"]["cheap"]), ("cheap", ["L/X30"]))
        self.assertEqual(g["sets"]["D250"]["rho"]["L/X30"], .2)
        g = self.run_gate({"L/X30": [59] * 5}, costs=costs)                   # -5 = 1 %: not within
        self.assertEqual(g["decision"], "steep")
        g = self.run_gate({"L/X30E": [60] * 5, "L/X30": [50] * 5}, costs=costs)      # equal runs at rho 0.21
        self.assertEqual(g["decision"], "steep")
        g = self.run_gate({"L/X100": [60] * 5, "L/X30": [50] * 5}, costs=costs)      # equal runs at rho 0.5
        self.assertEqual(g["decision"], "steep")

    def test_above_comes_before_cheap(self):
        costs = {"L/X": 100., "L/X30": 10.}
        g = self.run_gate({"L/X30": [61] * 5}, costs=costs)
        self.assertEqual(g["decision"], "above")
        self.assertEqual(g["checks"]["cheap"], ["L/X30"])

    def test_the_lower_bound_weighs_the_cells_by_their_runs(self):
        x, runs = [62, 61, 63, 66, 61], dict(a=80, b=120, c=100, d=300, e=150)
        vals = {c: {"L/base": 50, "L/X": 60, "OC": 62, "L/X30E": x[i]} for i, c in enumerate(self.CELLS)}
        g = T.gate(*gate_rows(vals, runs=runs), cells=self.CELLS)
        d = g["sets"]["D250"]["diffs"]["L/X30E-L/X"]
        n = [runs[c] for c in self.CELLS]
        self.assertEqual(d["lower"], P.E.A.lower([v - 60 for v in x], n))
        self.assertNotEqual(d["lower"], P.E.A.lower([v - 60 for v in x], [1] * 5))
        self.assertEqual((d["sum"], d["rel"]), (13, 13 / 750))
        self.assertEqual(g["sets"]["D250"]["runs"], 750)

    def test_readings_and_the_frontier(self):
        costs = {"L/base": 3., "L/X": 100., "L/X30": 20., "L/X100": 50., "L/X30E": 30., "L/X30H": 25., "L/S": 90.,
                 "L/C": 4., "L/F": 5.}
        g = self.run_gate({"L/X30": [52] * 5, "L/X100": [58] * 5, "L/X30E": [59] * 5, "L/X30H": [51] * 5,
                           "L/S": [49] * 5, "L/C": [50] * 5, "L/F": [48] * 5}, costs=costs)
        r = g["readings"]
        self.assertEqual(r["master"]["L/X"]["cost"], 500.)
        self.assertEqual(g["sets"]["D250"]["costs"]["L/X30E"], 150.)
        self.assertEqual(g["sets"]["D250"]["rho"]["L/X30E"], .3)
        self.assertEqual(r["frontier"], ["L/base", "L/X30", "L/X30E", "L/X"])
        self.assertEqual(r["gains"]["L/X30E"]["sum"], 45)
        self.assertEqual(r["room"]["OC-L/X100"]["sum"], 20)
        self.assertEqual(r["visible"]["shortfall"]["L/X30"], 10)
        self.assertEqual(r["visible"]["shortfall"]["OC"], 25)
        self.assertEqual(r["visible"]["diffs"]["L/X30E-L/X"]["sum"], -5)
        self.assertEqual(r["master"]["L/X30"]["master_s"], 10.)
        self.assertEqual((r["master"]["L/X30"]["unspent"], r["master"]["L/X30"]["stopped_left"]), (15, 5))
        self.assertEqual(g["cells"]["a"]["ALL*"], 67)
        self.assertEqual(g["cell_costs"]["a"]["L/X30E"], 30.)
        self.assertEqual(g["sets"]["D250"]["sums"]["OC"], 310)

    def test_frontier(self):
        self.assertEqual(T.frontier({"a": (1, 5), "b": (2, 5), "c": (2, 6), "d": (3, 6), "e": (0, 1)}), ["e", "a", "c"])
        self.assertEqual(T.frontier({"a": (1, 5), "b": (1, 5)}), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
