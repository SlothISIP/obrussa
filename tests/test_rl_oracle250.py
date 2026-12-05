"""RS: RQ's oracles on the five 250-run cells: the cells and files, the b* guard where N-7 did not prove b*, the
OM-G reproduction guard against RO, the one-set gate and its readings."""
from pathlib import Path
import copy
import sys
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_env as E
import rl_generation as R
import rl_oracle as Q
import rl_oracle250 as S
import rl_search as RS

F4 = "f4-n250-s9"


class CellTests(unittest.TestCase):
    def test_cells_are_n7s_five_250_run_cells(self):
        self.assertEqual(sorted(S.CELLS), sorted(R.CELLS))
        self.assertEqual(S.D250, R.CELLS)
        self.assertEqual(len(set(S.CELLS)), 5)
        self.assertTrue(all("-n250-s9" in c for c in S.CELLS))
        self.assertEqual(S.CELLS[0], "f5-n250-s9")

    def test_arms_threshold_and_differences_are_rqs(self):
        self.assertEqual(S.ARMS, ("OM-L", "OM-T", "OM-TA", "OC"))
        self.assertEqual(S.TH, .01)
        self.assertIs(S.DIFFS, Q.DIFFS)

    def test_preserve_adds_rqs_output(self):
        self.assertIn(S.RQ_OUT, S.PRESERVE)
        self.assertTrue(set(Q.PRESERVE) < set(S.PRESERVE))
        self.assertEqual(len(S.PRESERVE), 7)

    def test_union_directories_are_n7s(self):
        for c in S.CELLS:
            self.assertEqual(S.union_of(c), ROOT / "build/n7/n1" / c)
            self.assertEqual(RS.cell_dirs(c)[0], ROOT / "build/m0b" / c)

    @frozen.needs("ro-plan-1119")
    def test_ceilings_are_proven_and_the_budget_covers_n7s_b_star(self):
        ro = {r["cell"]: r for r in RS.read(S.RO_OUT / "baselines.json") if r["arm"] == "OM-G" and r["cell"] in S.D250}
        self.assertEqual(sorted(ro), ["f4-n250-s9", "f5-n250-s9"])
        proven = []
        for c in S.CELLS:
            ceil = RS.read(S.union_of(c) / "n1.ceil.u1.json")
            tg = RS.read(S.union_of(c) / "n1.tgen.u1.json")
            self.assertEqual(ceil["arms"]["ALL"]["status"], "OPTIMAL", c)
            self.assertEqual(len(ceil["sol_all"]), ceil["arms"]["ALL"]["routed"], c)
            budget = tg["runs"] - ceil["arms"]["B"]["routed"]                   # runs - BK, BK = B's optimum
            self.assertLessEqual(tg["b_star"], budget, c)
            if c in ro:
                self.assertEqual(ro[c]["budget"], budget, c)
            proven += [c] * (tg["b_star_status"] == "OPTIMAL")
        self.assertEqual(proven, ["f2-n250-s9"])

    @frozen.needs("m0b")
    def test_pins_cover_every_cell(self):
        p = S.pins()
        for c in S.CELLS:
            for n in ("pool.u1.json", "table.v1.json", "n1.ceil.u1.json", "n1.tgen.u1.json"):
                self.assertIn(f"build/n7/n1/{c}/{n}", p)
            self.assertIn(f"build/m0b/{c}/table.n1.json", p)
        self.assertIn("rl/data/n4/model.json", p)


def row(cell, arm, routed, runs=250, start=(1, 2), attempts=(5, 6), sol=None, **kw):
    r = dict(cell=cell, arm=arm, routed=routed, runs=runs, start_ids=list(start), attempts=list(attempts),
             sol=list(sol if sol is not None else range(routed)), budget=10, valid=True,
             final_read=dict(legalized=0))
    r.update(kw)
    return r


def table(gains, runs=250):
    """rows, ceilings and OM-G rows with OM-L 170 on every cell and per cell (I, Rr) gains; OM-G 160."""
    rows, ceils, omg = [], {}, []
    for c in S.D250:
        i, rr = gains(c)
        rows += [row(c, "OM-L", 170, runs), row(c, "OM-T", 170 + i, runs), row(c, "OM-TA", 170 + i, runs),
                 row(c, "OC", 170 + i + rr, runs)]
        ceils[c] = dict(ALL=170 + i + rr)
        omg.append(row(c, "OM-G", 160, runs))
    return rows, ceils, omg


RQG = {"sets": {n: {"diffs": {k: dict(rel=x / 100) for k, x in zip(Q.DIFFS, (1, 2, 3, 4, 5))}} for n in ("T100", "H12")}}


class GateTests(unittest.TestCase):
    def gate(self, rows, ceils, omg, **kw):
        return S.gate(rows, ceils, omg, RQG, **kw)

    def test_info_when_the_true_table_is_well_above_om_l(self):
        g = self.gate(*table(lambda c: (3, 0)))
        self.assertEqual(g["decision"], "info")
        d = g["sets"]["D250"]
        self.assertEqual((d["runs"], d["diffs"]["I"]["sum"]), (1250, 15))
        self.assertAlmostEqual(d["diffs"]["I"]["rel"], .012)
        self.assertAlmostEqual(d["diffs"]["I"]["lower"], .012)                   # every resample is 15 of 1,250

    def test_ceiling_only_when_the_rest_is_above(self):
        self.assertEqual(self.gate(*table(lambda c: (0, 3)))["decision"], "ceiling-only")

    def test_close_when_both_are_small(self):
        g = self.gate(*table(lambda c: (2, 0)))                                  # 10 of 1,250 is 0.8 %
        self.assertEqual(g["decision"], "close")
        self.assertEqual(g["checks"], {"I": False, "Rr": False, "close": True})

    def test_threshold_is_inclusive_and_relative_to_runs(self):
        self.assertEqual(self.gate(*table(lambda c: (2, 0), runs=200))["decision"], "info")   # 10 of 1,000

    def test_mixed_when_the_room_is_large_but_on_one_cell(self):
        g = self.gate(*table(lambda c: (15, 0) if c == "f1-n250-s9" else (0, 0)))
        self.assertGreaterEqual(g["sets"]["D250"]["diffs"]["I"]["rel"], S.TH)
        self.assertEqual(g["sets"]["D250"]["diffs"]["I"]["lower"], 0)
        self.assertEqual(g["checks"], {"I": False, "Rr": False, "close": False})
        self.assertEqual(g["decision"], "mixed")

    def test_close_needs_the_ceiling_room_small_too(self):
        g = self.gate(*table(lambda c: (0, 15) if c == "f1-n250-s9" else (0, 0)))
        self.assertEqual(g["sets"]["D250"]["diffs"]["Rr"]["lower"], 0)
        self.assertEqual(g["checks"], {"I": False, "Rr": False, "close": False})
        self.assertEqual(g["decision"], "mixed")

    def test_differences_cells_and_sums(self):
        rows, ceils, omg = table(lambda c: (1, 2))
        for r in rows:
            if r["arm"] == "OM-TA":
                r["routed"] += 1
        for c in S.D250:
            ceils[c]["ALL"] += 1
        g = self.gate(rows, ceils, omg)
        d = g["sets"]["D250"]["diffs"]
        self.assertEqual((d["I"]["sum"], d["Rr"]["sum"], d["R"]["sum"], d["TA"]["sum"], d["ALL"]["sum"]),
                         (5, 10, 15, 5, 20))
        self.assertEqual(g["sets"]["D250"]["sums"]["ALL*"], 5 * 174)
        self.assertEqual(g["cells"]["f3-n250-s9"], {"OM-L": 170, "OM-T": 171, "OM-TA": 172, "OC": 173, "ALL*": 174})
        self.assertEqual(sorted(g["cells"]), sorted(S.D250))

    def test_a_subset_of_cells(self):
        cells = ("f2-n250-s9",)
        rows, ceils, omg = table(lambda c: (3, 0))
        g = self.gate(rows, ceils, omg, cells=cells)
        self.assertEqual(g["sets"]["D250"]["runs"], 250)
        self.assertEqual(list(g["cells"]), list(cells))
        self.assertEqual(g["decision"], "info")

    def test_scale_reading_puts_rqs_sets_beside_d250(self):
        g = self.gate(*table(lambda c: (3, 1)))
        self.assertEqual(g["scale"]["T100"]["I"], .01)
        self.assertEqual(g["scale"]["H12"]["ALL"], .05)
        self.assertAlmostEqual(g["scale"]["D250"]["I"], .012)
        self.assertAlmostEqual(g["scale"]["D250"]["R"], .016)
        self.assertEqual(sorted(g["scale"]), ["D250", "H12", "T100"])

    def test_omg_reading_is_the_learned_tables_share(self):
        g = self.gate(*table(lambda c: (2, 0)))                                  # OM-G 160, OM-L 170, OM-T 172
        o = g["omg"]
        self.assertEqual((o["sum"], o["to_oml"], o["to_omt"]), (800, 50, 60))
        self.assertAlmostEqual(o["learned_share"], 50 / 60)
        rows, ceils, omg = table(lambda c: (0, 0))
        for r in omg:
            r["routed"] = 170
        self.assertIsNone(self.gate(rows, ceils, omg)["omg"]["learned_share"])

    def test_visible_reading_when_the_ceilings_carry_it(self):
        rows, ceils, omg = table(lambda c: (1, 1))
        self.assertNotIn("visible", self.gate(rows, ceils, omg))
        for c in S.D250:
            ceils[c]["visible"] = {a: dict(V=172) for a in S.ARMS}
        g = self.gate(rows, ceils, omg)
        v = g["visible"]
        self.assertEqual(v["sums"]["OM-L"], 5 * 172)
        self.assertEqual(v["shortfall"], {"OM-L": 10, "OM-T": 5, "OM-TA": 5, "OC": 0})
        self.assertEqual((v["diffs"]["I"]["sum"], v["diffs"]["ALL"]["sum"]), (0, 0))
        self.assertEqual(g["decision"], "close")                                   # V never enters the decision


class PrepareGuardTests(unittest.TestCase):
    def setUp(self):
        look = dict(lookups_t=dict(truth=9, learned=2), lookups_ta=dict(truth=7), t_absent_tried=2, ta_absent_tried=0)
        self.infos = {F4: dict(look, agree_pairs=5, agree_bad=0), "f1-n250-s9": dict(look, agree_pairs=3, agree_bad=0)}
        self.rows = [row(c, a, 170) for c in (F4, "f1-n250-s9") for a in ("OM-L", "OM-T", "OM-TA")]
        self.omg = [row(F4, "OM-G", 165, attempts=(7, 8)), row("f1-n250-s9", "OM-G", 160, attempts=(9,))]
        self.ro = [row(F4, "OM-G", 165, attempts=(7, 8)), row("f1-n100-s21", "OM-G", 70, attempts=(1,))]

    def test_passes_and_compares_only_ros_250_run_cells(self):
        self.assertEqual(S.check_prepare(self.infos, self.rows, self.omg, self.ro),
                         dict(mechanical=8, omg_ro=1, truth_pairs=8, start=2))

    def test_breaks(self):
        breaks = [
            lambda i, r, g, p: g[0].update(attempts=[7, 9]),
            lambda i, r, g, p: g[0].update(sol=[1]),
            lambda i, r, g, p: p.clear(),
            lambda i, r, g, p: p.pop(0),
            lambda i, r, g, p: i[F4].update(agree_bad=1),
            lambda i, r, g, p: i[F4].update(agree_pairs=0),
            lambda i, r, g, p: r[1].update(start_ids=[1, 3]),
            lambda i, r, g, p: g[1].update(start_ids=[1, 3]),
            lambda i, r, g, p: r[2].update(valid=False),
            lambda i, r, g, p: g[1].update(final_read=dict(legalized=1)),
            lambda i, r, g, p: r[2].update(attempts=list(range(11))),
            lambda i, r, g, p: r[2].update(attempts=[5, 5]),
            lambda i, r, g, p: i[F4].update(ta_absent_tried=1),
            lambda i, r, g, p: i[F4].update(lookups_t=dict(learned=11)),
            lambda i, r, g, p: i[F4].update(lookups_ta={}),
        ]
        for k, b in enumerate(breaks):
            i, r, g, p = (copy.deepcopy(x) for x in (self.infos, self.rows, self.omg, self.ro))
            b(i, r, g, p)
            with self.assertRaises(RuntimeError, msg=k):
                S.check_prepare(i, r, g, p)

    def test_the_full_set_must_compare_every_ro_cell(self):
        cells = S.D250
        infos = {c: dict(agree_pairs=1, agree_bad=0, lookups_t=dict(truth=1), lookups_ta=dict(truth=1),
                         ta_absent_tried=0) for c in cells}
        rows = [row(c, a, 170) for c in cells for a in ("OM-L", "OM-T", "OM-TA")]
        omg = [row(c, "OM-G", 165) for c in cells]
        ro = [row(c, "OM-G", 165) for c in ("f4-n250-s9", "f5-n250-s9")]
        self.assertEqual(S.check_prepare(infos, rows, omg, ro)["omg_ro"], 2)
        omg[S.D250.index("f5-n250-s9")]["cell"] = "f5-n250-sX"                 # f5's row missing from the full set
        with self.assertRaises(RuntimeError):
            S.check_prepare(infos, rows, omg, ro)


class CeilingGuardTests(unittest.TestCase):
    def setUp(self):
        vis = {"OM-L": dict(V=185, by="OPTIMAL", legalized=0, replay_same=True),
               "OC": dict(V=188, by="finish", replay_same=None)}
        self.ok = {"c": dict(fewest=dict(status="OPTIMAL", new=35, routed=188), b_star=35, b_star_status="OPTIMAL",
                             ALL=188, ALL_status="OPTIMAL", budget=90, made=list(range(35)), visible=vis)}
        self.oc = [row("c", "OC", 188, attempts=range(35), refused=[], budget=90)]
        self.base = dict(mechanical=1, optimal=1, new_eq_bstar=1, new_lt_bstar=0, new_gt_bstar=0, replayed=1,
                         visible=2, oc_visible_all=1)

    def check(self, f, oc=None):
        x = copy.deepcopy(self.ok)
        f(x["c"])
        return S.check_ceiling(x, oc or copy.deepcopy(self.oc))

    def test_passes(self):
        self.assertEqual(S.check_ceiling(self.ok, self.oc), self.base)

    def test_an_optimal_solve_may_beat_an_unproven_b_star(self):
        def f(x):
            x.update(b_star=38, b_star_status="FEASIBLE")
        self.assertEqual(self.check(f), dict(self.base, new_eq_bstar=0, new_lt_bstar=1))

    def test_a_feasible_solve_may_use_more_than_b_star(self):
        def f(x):
            x["fewest"].update(status="FEASIBLE", new=40)
            x["made"] = list(range(40))
        oc = [row("c", "OC", 188, attempts=range(40), refused=[], budget=90)]
        n = self.check(f, oc)
        self.assertEqual(n, dict(mechanical=1, not_optimal=1, new_eq_bstar=0, new_lt_bstar=0, new_gt_bstar=1,
                                 replayed=1, visible=2, oc_visible_all=1))

    def test_breaks(self):
        breaks = [
            lambda x: x.update(b_star_status="FEASIBLE", b_star=34),             # OPTIMAL above an unproven b*
            lambda x: x["fewest"].update(new=34),                                # OPTIMAL below a proven b*
            lambda x: x["fewest"].update(routed=187),
            lambda x: x["fewest"].update(status="FEASIBLE", routed=187),
            lambda x: x.update(budget=34),
            lambda x: x.update(ALL_status="FEASIBLE"),
            lambda x: x["visible"]["OM-L"].update(replay_same=False),
            lambda x: x["visible"]["OM-L"].update(legalized=1),
            lambda x: x["visible"]["OM-L"].update(V=189),
            lambda x: x["visible"]["OC"].update(V=187),
        ]
        for k, b in enumerate(breaks):
            with self.assertRaises(RuntimeError, msg=k):
                self.check(b)
        with self.assertRaises(RuntimeError):
            S.check_ceiling(self.ok, [row("c", "OC", 188, attempts=range(35), refused=[], budget=90, valid=False)])

    def test_a_refused_oc_attempt_makes_no_claim_on_v_oc(self):
        oc = [row("c", "OC", 187, attempts=range(35), refused=[3], budget=90)]
        n = self.check(lambda x: x["visible"]["OC"].update(V=187), oc)
        self.assertNotIn("oc_visible_all", n)


class RealCellTests(unittest.TestCase):
    """RO's OM-G row on one 250-run cell, from RS's worker function in RJ's environment."""

    @frozen.needs("n7")
    def test_omg_reproduces_ros_row(self):
        env = RS.env_of(F4)
        r = S._omg(env, E.D.N3.Meta(env.dc))
        ro = next(x for x in RS.read(S.RO_OUT / "baselines.json") if x["arm"] == "OM-G" and x["cell"] == F4)
        self.assertTrue(RS.same_run(r, ro))
        self.assertEqual((r["routed"], r["budget"], r["arm"], r["cell"]), (ro["routed"], 90, "OM-G", F4))
        self.assertTrue(RS.mechanical_ok(r))


if __name__ == "__main__":
    unittest.main()
