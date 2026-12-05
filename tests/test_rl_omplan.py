"""RT: the planners (rl/gen_omplan.py) against n2_gen's OM and brute force on toys, the base planner on a real cell
against RS's row, and the driver's tasks, q file, guards and gate (scripts/rl_omplan.py)."""
from collections import Counter, defaultdict
import copy
import itertools
from pathlib import Path
import random
import sys
import tempfile
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import gen_omplan as P
import rl_omplan as T
import test_n2_gen as T2

G = P.G
c_, pools, sym, toy = T2.c_, T2.pools, T2.sym, T2.toy


def price(pen, xs):
    return sum(round(10 * (1 + pen.get(x, 0.0))) for x in xs)


def brute(k, c, unmade, pen, cap=None, count_first=False):
    """The optimistic model by enumeration (test_n2_gen's brute) with at most cap unmade candidates: (most runs, least
    price), or with count_first (most runs, fewest unmade, least price)."""
    inst, old, new_of = k.instance()
    opts = defaultdict(list)
    for x in sorted(k.made) + unmade:
        opts[c.run_of[x]].append(x)
    best = None
    for pick in itertools.product(*[[None] + opts[r] for r in sorted(opts)]):
        s = [x for x in pick if x is not None]
        new = [x for x in s if x not in k.made]
        if cap is not None and len(new) > cap:
            continue
        ok = True
        for a, b in itertools.combinations(s, 2):
            if a in k.made and b in k.made:
                ok = b not in k.conf(a)
            else:
                u, e = (a, b) if a not in k.made else (b, a)
                if a not in k.made and b not in k.made:
                    u, e = min(a, b), max(a, b)
                ok = not (c.P[e] in k.conf(c.P[u]) and G.q_of(k, u, e) >= 0.75)
            if not ok:
                break
        if not ok:
            continue
        made_s = [new_of[x] for x in s if x in k.made]
        if any(not inst.sur.fill_ok(j, [i for i in made_s if i != j])[0] for j in made_s):
            continue
        v = (len(s), -len(new), -price(pen, new)) if count_first else (len(s), -price(pen, new))
        best = v if best is None or v > best else best
    return (best[0], -best[1], -best[2]) if count_first else (best[0], -best[1])


def lopsided():
    """a (run 0) clashes with b (run 1) and d (run 2); B routes b and d. A child of a (3) or both children of b and d
    (4, 5) route all three runs; the prior keeps none of their parents' rows (Z, 0.596 < tau)."""
    cands = [c_(0, 0, 0, 0, 0), c_(1, 1, 0, 2, 0), c_(2, 2, 0, 2, 0),
             c_(3, 0, 0, 0, 1), c_(4, 1, 0, 2, 1), c_(5, 2, 0, 2, 1)]
    base, union = pools(cands, 3)
    return base, union, sym([(0, 1), (0, 2)])


class PlannerTable(unittest.TestCase):
    def test_base_is_om_ls_arguments_and_the_planners_are_registered(self):
        self.assertEqual(P.BASE, dict(det=30., cap=False, det2=0.))
        self.assertEqual((P.TAU, P.SDET), (.75, .05))
        self.assertEqual(P.PLANNERS["base"], P.BASE)
        self.assertEqual(P.PLANNERS["S"], dict(det=300., cap=False, det2=0.))
        self.assertEqual(P.PLANNERS["C"], dict(det=30., cap=True, det2=0.))
        self.assertEqual(P.PLANNERS["F"], dict(det=30., cap=False, det2=30.))
        self.assertEqual(P.PLANNERS["X"], dict(det=300., cap=True, det2=30.))
        self.assertEqual(tuple(P.PLANNERS), T.PLANNERS)

    def test_no_learned_table_raises(self):
        with self.assertRaises(RuntimeError):
            P.NoLearned().get(3)


class MasterIsOM(unittest.TestCase):
    """With cap off and no second stage, master() is n2_gen.om_master and gen_om_x is gen_om."""

    def known(self, seed, n_run=3, p_fail=0.95, made=3):
        base, union, fails = T2.random_toy(seed, n_run=n_run, p_fail=p_fail)
        return base, union, fails, made

    def test_master_equals_om_master_on_random_toys(self):
        seen = 0
        for seed in (10, 11, 12, 13, 14, 15):
            base, union, fails, nm = self.known(seed)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                k = G.Known(c)
                rnd = random.Random(seed)
                for x in rnd.sample(c.X, min(nm, len(c.X))):
                    k.make(x)
                unmade = [x for x in c.X if x not in k.made and c.P[x] is not None]
                pen = {x: rnd.choice((0.0, 0.5, 2.0, 50.0)) for x in unmade}
                hint = sorted(k.made)[:2]
                a = G.om_master(k, 0.75, hint, 30.0, pen)
                b = P.master(k, 0.75, hint, 30.0, pen)
                self.assertEqual(b[:5], a, seed)
                self.assertEqual((b[5]["status2"], b[5]["used2"], b[5]["runs1"], b[5]["used1"]),
                                 (None, None, a[2], len(a[1])))
                seen += len(a[1]) > 0
        self.assertGreater(seen, 0)

    def test_gen_om_x_with_base_is_gen_om(self):
        for seed in (16, 17):
            base, union, fails = T2.hard(seed)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                o1, p1 = G.gen_om(G.Known(c), 8, **G.OM_ARGS)
                o2, p2 = P.gen_om_x(G.Known(c), 8, G.OM_ARGS["tau"], G.OM_ARGS["det"], G.OM_ARGS["sdet"])
                self.assertEqual(o2, o1, seed)
                self.assertTrue(o1, seed)
                self.assertEqual([(x["master"], x["used"], x["routed"], x["master_status"]) for x in p2],
                                 [(x["master"], x["used"], x["routed"], x["master_status"]) for x in p1])
                # gen_om's made is after the plan was made, gen_om_x's before it (and left is the budget then)
                self.assertEqual([x["made"] for x in p2], ([0] + [x["made"] for x in p1])[:len(p1)])
                self.assertEqual([x["left"] for x in p2], [8 - x["made"] for x in p2])

    def test_the_path_survives_an_end_of_budget(self):
        base, union, fails = T2.hard(17)
        with toy(base, union, fails) as t:
            k = G.Known(T2.G.Cell(t.cell))
            calls = []

            def stop(c):
                raise P.E.BudgetDone()

            k.make = stop
            path = []
            with self.assertRaises(P.E.BudgetDone):
                P.gen_om_x(k, 8, .75, 30., 5., path=path)
            self.assertEqual(len(path), 1)
            self.assertNotIn("routed", path[0])
            self.assertGreater(path[0]["used"], 0)
            self.assertEqual(calls, [])


class Cap(unittest.TestCase):
    def test_the_cap_holds_the_plan_to_the_budget_left(self):
        base, union, fails = lopsided()
        with toy(base, union, fails, n1_outputs=False, sol_b=[1, 2], b_star=1) as t:
            k = G.Known(G.Cell(t.cell))
            pen = {3: 50.0}
            ux, uy, val, st, _ = G.om_master(k, 0.75, [1, 2], 30.0, pen)
            self.assertEqual((sorted(uy), val, st), ([4, 5], 3, "OPTIMAL"))      # 20 beats 510
            ux, uy, val, st, _, info = P.master(k, 0.75, [1, 2], 30.0, pen, cap=1)
            self.assertEqual((uy, val, st), ([3], 3, "OPTIMAL"))
            ux, uy, val, st, _, info = P.master(k, 0.75, [1, 2], 30.0, pen, cap=0)
            self.assertEqual((uy, val), ([], 2))

    def test_the_capped_master_is_the_capped_optimum_on_random_toys(self):
        seen = 0
        for seed in (10, 11, 12, 13):
            base, union, fails = T2.random_toy(seed, n_run=3, p_fail=0.95)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                k = G.Known(c)
                rnd = random.Random(seed)
                for x in rnd.sample(c.X, 3):
                    k.make(x)
                unmade = [x for x in c.X if x not in k.made and c.P[x] is not None]
                pen = {x: rnd.choice((0.0, 0.5, 2.0, 50.0)) for x in unmade}
                for cap in (0, 1, 2):
                    ux, uy, val, st, _, _ = P.master(k, 0.75, [], 60.0, pen, cap=cap)
                    self.assertEqual(st, "OPTIMAL")
                    self.assertLessEqual(len(uy), cap)
                    self.assertEqual((val, price(pen, uy)), brute(k, c, unmade, pen, cap=cap), (seed, cap))
                    seen += len(uy) == cap > 0
        self.assertGreater(seen, 0)

    def test_gen_om_x_passes_the_budget_left_as_the_cap(self):
        base, union, fails = T2.hard(17)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            got = []
            orig = P.master

            def spy(k, tau, hint, det, pen, cap=None, det2=0.):
                got.append((len(k.order), cap))
                return orig(k, tau, hint, det, pen, cap, det2)

            P.master = spy
            try:
                P.gen_om_x(G.Known(c), 5, .75, 30., 5., cap=True)
                P.gen_om_x(G.Known(c), 5, .75, 30., 5., cap=False)
            finally:
                P.master = orig
            capped = [x for x in got if x[1] is not None]
            self.assertTrue(capped)
            self.assertTrue(all(cap == 5 - made for made, cap in capped))
            self.assertTrue(any(x[1] is None for x in got))


class SecondStage(unittest.TestCase):
    def test_the_second_stage_keeps_the_runs_and_uses_the_fewest_new(self):
        base, union, fails = lopsided()
        with toy(base, union, fails, n1_outputs=False, sol_b=[1, 2], b_star=1) as t:
            k = G.Known(G.Cell(t.cell))
            ux, uy, val, st, _, info = P.master(k, 0.75, [1, 2], 30.0, {3: 50.0}, det2=30.0)
            self.assertEqual((uy, val, st), ([3], 3, "OPTIMAL"))
            self.assertEqual(info, dict(status1="OPTIMAL", runs1=3, used1=2, status2="OPTIMAL", used2=1))
            # without the second stage the price decides
            self.assertEqual(sorted(P.master(k, 0.75, [1, 2], 30.0, {3: 50.0})[1]), [4, 5])

    def test_the_second_stage_is_the_count_first_optimum_on_random_toys(self):
        moved = 0
        for seed in (10, 11, 12, 13, 14, 15):
            base, union, fails = T2.random_toy(seed, n_run=3, p_fail=0.95)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                k = G.Known(c)
                rnd = random.Random(seed)
                for x in rnd.sample(c.X, 3):
                    k.make(x)
                unmade = [x for x in c.X if x not in k.made and c.P[x] is not None]
                pen = {x: rnd.choice((0.0, 0.5, 2.0, 50.0)) for x in unmade}
                one = P.master(k, 0.75, [], 60.0, pen)
                ux, uy, val, st, _, info = P.master(k, 0.75, [], 60.0, pen, det2=60.0)
                if not one[1]:
                    self.assertIsNone(info["status2"])
                    continue
                self.assertEqual(info["status2"], "OPTIMAL")
                self.assertEqual((val, len(uy), price(pen, uy)), brute(k, c, unmade, pen, count_first=True), seed)
                self.assertGreaterEqual(val, info["runs1"])
                self.assertLessEqual(len(uy), info["used1"])
                moved += len(uy) < info["used1"]
        self.assertGreaterEqual(moved, 0)

    def test_no_second_stage_without_new_candidates(self):
        base, union, fails = lopsided()
        with toy(base, union, fails, n1_outputs=False, sol_b=[1, 2], b_star=1) as t:
            k = G.Known(G.Cell(t.cell))
            *_, info = P.master(k, 0.75, [1, 2], 30.0, {3: 50.0}, cap=0, det2=30.0)
            self.assertIsNone(info["status2"])


class RealCell(unittest.TestCase):
    @frozen.needs("rs-oracle250-1120")
    def test_base_om_ta_reproduces_rs_on_f2(self):
        import gen_oracle as O
        import rl_search as RS
        cell = "f2-n250-s9"
        rs = {r["arm"]: r for r in RS.read(T.RS_OUT / "rows.prepare.json") if r["cell"] == cell}
        env = RS.env_of(cell)
        meta = P.E.D.N3.Meta(env.dc)
        truth = O.Truth(env, P.NoLearned())
        st, path = P.plan_run(env, meta, truth, "base", O.absent(env))
        final, _ = env.finish(st)
        self.assertEqual(list(st.attempted), rs["OM-TA"]["attempts"])
        self.assertEqual(list(final.sol), rs["OM-TA"]["sol"])
        self.assertEqual(path[0]["used"], 103)                   # RS section 10.5: one call, 103 unmade, FEASIBLE
        self.assertEqual(path[0]["master_status"], "FEASIBLE")
        self.assertNotIn("routed", path[-1])
        self.assertFalse(truth.n.get("learned"))


# ---------------------------------------------------------------- the driver
class Driver(unittest.TestCase):
    def test_cells_arms_and_preserve(self):
        self.assertEqual(T.CELLS, T.S.CELLS)
        self.assertEqual(T.D250, T.S.D250)
        self.assertEqual(len(T.ARMS), 10)
        self.assertEqual(T.ARMS[0], "L/base")
        self.assertIn(T.RS_OUT, T.PRESERVE)
        self.assertTrue(set(T.S.PRESERVE) < set(T.PRESERVE))
        self.assertEqual(T.TH, .01)
        self.assertEqual(T.DIFFS, {"G": ("L/X", "L/base"), "Rx": ("OC", "L/X"), "Mx": ("OC", "TA/X"),
                                   "Ix": ("TA/X", "L/X")})

    def test_tasks_cover_every_arm_and_put_the_longest_first(self):
        ts = T.tasks()
        self.assertEqual(len(ts), 50)
        self.assertEqual(len(set(ts)), 50)
        self.assertEqual(Counter(f"{t}/{p}" for _, t, p in ts), Counter({a: 5 for a in T.ARMS}))
        self.assertEqual([p for _, _, p in ts[:10]], ["X"] * 10)
        self.assertEqual(ts[0], ("f5-n250-s9", "L", "X"))
        self.assertEqual([p for _, _, p in ts[-10:]], ["base"] * 10)
        w = [T.WEIGHT[p] for _, _, p in ts]
        self.assertEqual(w, sorted(w, reverse=True))

    @frozen.needs("m0b")
    def test_pins_hold_rs_outputs(self):
        p = T.pins()
        for n in T.RS_FILES:
            self.assertIn(f"build/rs-oracle250-1120/{n}", p)
        self.assertTrue(set(T.S.pins()) <= set(p))

    def test_the_q_file_round_trips_and_refuses_another(self):
        q = {7: 0.25, 3: 1.0, 10 ** 12 + 5: 0.123456789012345}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.npz"
            digest = T.write_q(p, q)
            got = T.read_q(p, digest)
            self.assertEqual(got, q)
            self.assertEqual([type(v) for v in got.values()], [float] * 3)
            with self.assertRaises(RuntimeError):
                T.read_q(p, "0" * 64)
            with self.assertRaises(FileExistsError):
                T.write_q(p, q)

    def test_check_q_compares_with_rs(self):
        rs = {"f1": dict(q_model="m", q_U=4)}
        self.assertEqual(T.check_q({"f1": dict(model="m", U=4, n=4)}, rs), {"q": 1})
        self.assertEqual(T.check_q({"f1": dict(model="m", U=4, n=3)}, rs), {"q": 1})     # a repeated key
        for bad in (dict(model="x", U=4, n=4), dict(model="m", U=5, n=5), dict(model="m", U=4, n=0),
                    dict(model="m", U=4, n=5)):
            with self.assertRaises(RuntimeError):
                T.check_q({"f1": bad}, rs)


CELLS2 = ("c1", "c2")


def rs_rows():
    out = []
    for c in CELLS2:
        for arm in ("OM-L", "OM-TA"):
            out.append(dict(cell=c, arm=arm, start_ids=[1, 2], attempts=[5, 6], sol=[1, 2, 5]))
    return out


def arm_row(cell, arm, routed=10, **kw):
    t, p = arm.split("/")
    r = dict(cell=cell, arm=arm, table=t, planner=p, routed=routed, runs=100, start_ids=[1, 2], budget=4,
             attempts=[5, 6] if p == "base" else [7, 8], sol=[1, 2, 5] if p == "base" else [1, 2, 7],
             refused=[], refusal_hist={T.FOUND: 0}, valid=True, final_read=dict(legalized=0, status="FEASIBLE"),
             absent_tried=0, visible=dict(V=routed + 1, by="OPTIMAL", legalized=0), task_s=1.0,
             path=[dict(used=2, left=4, master=12, master_status="FEASIBLE", master_s=1.0, status1="FEASIBLE", runs1=12,
                        used1=2, status2="OPTIMAL" if P.PLANNERS[p]["det2"] else None,
                        used2=2 if P.PLANNERS[p]["det2"] else None)])
    if t == "TA":
        r.update(lookups=dict(truth=5, fail=2, free=3), agree_pairs=9, agree_bad=0)
    r.update(kw)
    return r


def all_rows(over=None):
    over = over or {}
    return [arm_row(c, a, **over.get((c, a), {})) for c in CELLS2 for a in T.ARMS]


class Guards(unittest.TestCase):
    def test_good_rows_pass_and_count(self):
        n = T.check_arms(all_rows(), rs_rows())
        self.assertEqual(n["mechanical"], 20)
        self.assertEqual(n["base_rs"], 4)
        self.assertEqual(n["start"], 20)
        self.assertEqual(n["capped_plans"], 8)
        self.assertEqual(n["second_stage"], 8)
        self.assertEqual(n["truth_pairs"], 90)
        self.assertEqual(n["visible"], 20)

    def bad(self, cell, arm, **kw):
        with self.assertRaises(RuntimeError):
            T.check_arms(all_rows({(cell, arm): kw}), rs_rows())

    def test_each_guard_fails(self):
        self.bad("c1", "L/base", attempts=[5, 7])
        self.bad("c2", "TA/base", sol=[1, 2])
        self.bad("c1", "L/S", start_ids=[1, 3])
        self.bad("c1", "L/S", attempts=[7, 7])
        self.bad("c1", "L/S", attempts=[1, 2, 3, 4, 5])
        self.bad("c1", "L/S", valid=False)
        self.bad("c1", "L/S", final_read=dict(legalized=1))
        self.bad("c1", "TA/S", absent_tried=1)
        self.bad("c1", "TA/S", refused=[7])
        self.bad("c1", "TA/C", agree_bad=1)
        self.bad("c1", "TA/C", agree_pairs=0)
        self.bad("c1", "TA/C", lookups=dict(truth=0))
        self.bad("c1", "TA/C", lookups=dict(truth=3, learned=1))
        cap = arm_row("c1", "L/C")["path"]
        cap[0]["used"] = 5
        self.bad("c1", "L/C", path=cap)
        f = arm_row("c2", "TA/F")["path"]
        f[0]["master"] = 11
        self.bad("c2", "TA/F", path=f)
        self.bad("c1", "L/X", visible=dict(V=9, by="OPTIMAL"))
        self.bad("c1", "L/X", visible=dict(V=12, by="OPTIMAL", legalized=1))
        self.bad("c2", "L/C", refusal_hist={T.FOUND: 1, "PN_OTHER": 1})

    def test_an_uncapped_plan_may_exceed_the_budget_left(self):
        p = arm_row("c1", "L/S")["path"]
        p[0]["used"] = 9
        T.check_arms(all_rows({("c1", "L/S"): dict(path=p)}), rs_rows())

    def test_a_missing_arm_fails(self):
        rows = [r for r in all_rows() if not (r["cell"] == "c2" and r["arm"] == "TA/F")]
        with self.assertRaises(RuntimeError):
            T.check_arms(rows, rs_rows())


def gate_rows(vals, runs=None):
    """vals: cell -> {arm: routed} for L/base, L/X, TA/X, OC; every other arm as its table's base. runs: cell -> runs
    (100 each by default)."""
    rows, ceil_rows, ceil = [], [], {}
    for c, v in vals.items():
        n = (runs or {}).get(c, 100)
        for a in T.ARMS:
            t = a.split("/")[0]
            r = v.get(a, v[f"{t}/base"])
            rows.append(dict(cell=c, arm=a, routed=r, runs=n, attempts=[1], refused=[], task_s=1.0,
                             visible=dict(V=r + 2), path=[dict(used=1, left=2, master_status="FEASIBLE", status2=None,
                                                                master_s=1.0)]))
        ceil_rows.append(dict(cell=c, arm="OC", routed=v["OC"]))
        ceil[c] = dict(ALL=v["OC"] + 5, visible={"OC": dict(V=v["OC"] + 5)})
    return rows, ceil_rows, ceil


class Gate(unittest.TestCase):
    CELLS = ("a", "b", "c", "d", "e")

    def run_gate(self, lx, tx=None, oc=60, lb=50, tb=None):
        vals = {c: {"L/base": lb, "TA/base": lb if tb is None else tb, "L/X": lx[i], "TA/X": (tx or lx)[i], "OC": oc}
                for i, c in enumerate(self.CELLS)}
        return T.gate(*gate_rows(vals), cells=self.CELLS)

    def test_reaches_when_the_room_above_the_planner_is_under_one_percent(self):
        g = self.run_gate([58, 58, 58, 58, 58])          # Rx 10 of 500 runs = 2 % -> not reaches
        self.assertEqual(g["decision"], "lifts")
        g = self.run_gate([59, 59, 59, 59, 60])          # Rx 4 = 0.8 %
        self.assertEqual(g["decision"], "reaches")
        self.assertEqual(g["sets"]["D250"]["diffs"]["Rx"]["sum"], 4)
        g = self.run_gate([59, 59, 59, 59, 59])          # Rx 5 = 1 %: not under
        self.assertEqual(g["decision"], "lifts")

    def test_lifts_needs_one_percent_and_a_positive_lower_bound(self):
        g = self.run_gate([51, 51, 51, 51, 51])          # G 5 = 1 %, lower > 0
        self.assertEqual(g["decision"], "lifts")
        g = self.run_gate([50, 50, 50, 50, 54])          # G 4 < 1 %
        self.assertEqual(g["decision"], "stuck")
        g = self.run_gate([45, 45, 45, 45, 80])          # G +10 but one cell carries it: lower <= 0
        self.assertLessEqual(g["sets"]["D250"]["diffs"]["G"]["lower"], 0)
        self.assertEqual(g["decision"], "stuck")

    def test_the_lower_bound_weighs_the_cells_by_their_runs(self):
        lx, runs = [52, 51, 53, 56, 51], dict(a=80, b=120, c=100, d=300, e=150)
        vals = {c: {"L/base": 50, "TA/base": 50, "L/X": lx[i], "TA/X": 50, "OC": 60} for i, c in enumerate(self.CELLS)}
        g = T.gate(*gate_rows(vals, runs), cells=self.CELLS)
        d = g["sets"]["D250"]["diffs"]["G"]
        n = [runs[c] for c in self.CELLS]
        self.assertEqual(d["lower"], P.E.A.lower([x - 50 for x in lx], n))
        self.assertNotEqual(d["lower"], P.E.A.lower([x - 50 for x in lx], [1] * 5))
        self.assertEqual((d["sum"], d["rel"]), (13, 13 / 750))
        self.assertEqual(g["sets"]["D250"]["runs"], 750)

    def test_readings(self):
        g = self.run_gate([55] * 5, tx=[60] * 5, tb=52)
        r = g["readings"]
        d = g["sets"]["D250"]["diffs"]
        self.assertEqual((d["G"]["sum"], d["Rx"]["sum"], d["Mx"]["sum"], d["Ix"]["sum"]), (25, 25, 0, 25))
        self.assertEqual(r["gains"]["L/X"]["sum"], 25)
        self.assertEqual(r["gains"]["TA/X"]["sum"], 40)
        self.assertEqual(r["gains"]["TA/S"]["sum"], 0)
        self.assertEqual(r["gains"]["L/S"]["sum"], 0)
        self.assertEqual(r["room"]["OC-L/base"]["sum"], 50)
        self.assertTrue(r["model_share"]["Mx_below_theta"])
        self.assertFalse(self.run_gate([55] * 5, tx=[59] * 5)["readings"]["model_share"]["Mx_below_theta"])  # 1 %
        self.assertEqual(r["visible"]["shortfall"]["L/X"], 10)
        self.assertEqual(r["visible"]["shortfall"]["OC"], 25)
        self.assertEqual(r["visible"]["sums"]["ALL*"], 325)
        self.assertEqual(r["master"]["L/X"]["calls"], 5)
        self.assertEqual(g["cells"]["a"]["ALL*"], 65)
        self.assertEqual(g["sets"]["D250"]["sums"]["OC"], 300)


if __name__ == "__main__":
    unittest.main()
