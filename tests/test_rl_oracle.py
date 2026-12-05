"""RQ: the measurement-only oracles (true pair table, slot absence, the fewest-new ceiling), the guards and the
decision table."""
from pathlib import Path
from types import SimpleNamespace
import copy
import dataclasses
import sys
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_env as E
import gen_oracle as O
import rl_lplan as RP
import rl_oracle as Q
import rl_search as RS


def fake_env():
    keys = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0), (1, 0, 1, 0), (1, 0, 2, 0)]
    at = {keys[0]: {"id": 10}, keys[1]: {"id": 11}, keys[2]: {"id": 12}, keys[3]: {"id": 13}}   # keys[4] has none
    backend = SimpleNamespace(at=at, fail={(10, 11): "C-CLASH", (13, 12): "C-SEG"})
    return SimpleNamespace(backend=backend, dc=SimpleNamespace(keys=keys, n=len(keys)), slots=(2, 3, 4))


class TruthTests(unittest.TestCase):
    def test_verdict_reads_both_directions(self):
        t = O.Truth(fake_env(), {})
        self.assertEqual(t.verdict(0, 1), 1.0)
        self.assertEqual(t.verdict(1, 0), 1.0)
        self.assertEqual(t.verdict(2, 3), 1.0)
        self.assertEqual(t.verdict(3, 2), 1.0)
        self.assertEqual(t.verdict(0, 3), 0.0)
        self.assertEqual(t.verdict(1, 2), 0.0)

    def test_absent_slot_has_no_truth_and_falls_back_to_the_learned_value(self):
        t = O.Truth(fake_env(), {4 * 5 + 1: .3})
        self.assertIsNone(t.verdict(4, 1))
        self.assertIsNone(t.verdict(1, 4))
        self.assertEqual(t.get(4 * 5 + 1), .3)
        self.assertIsNone(t.get(1 * 5 + 4))        # outside the learned table: q_learn then uses the prior
        self.assertEqual(t.n["learned"], 2)
        self.assertEqual(t.n["truth"], 0)

    def test_get_decodes_the_learned_tables_key(self):
        t = O.Truth(fake_env(), {})
        self.assertEqual(t.get(0 * 5 + 1), 1.0)
        self.assertEqual(t.get(3 * 5 + 2), 1.0)
        self.assertEqual(t.get(0 * 5 + 3), 0.0)
        self.assertEqual(dict(t.n), {"truth": 3, "fail": 2, "free": 1})

    def test_absent_lists_slots_without_a_u1_candidate(self):
        self.assertEqual(O.absent(fake_env()), [4])

    def test_oracle_arguments_are_om_ls(self):
        self.assertEqual(O.OM_ARGS, dict(tau=.75, det=30., sdet=.05))
        self.assertEqual(O.OM_ARGS["tau"], E.G.OM_ARGS["tau"])
        self.assertEqual(O.FEWEST, dict(tl=600., workers=8, seed=1))


class CellTests(unittest.TestCase):
    def test_cells_are_rps(self):
        self.assertEqual(Q.T100, RS.T100)
        self.assertEqual(Q.H12, RP.H12)
        self.assertEqual(Q.CELLS, RP.H12 + RS.T100)
        self.assertEqual(len(set(Q.CELLS)), 22)
        self.assertEqual(Q.ARMS, ("OM-L", "OM-T", "OM-TA", "OC"))
        self.assertEqual(Q.TH, .01)
        self.assertIn(Q.RP_OUT, Q.PRESERVE)
        self.assertEqual(len(Q.PRESERVE), 6)

    @frozen.needs("rp-lplan-1119")
    def test_ceiling_files_exist_and_n1_never_saw_a_budget_below_b_star(self):
        rp = {r["cell"]: r for r in RS.read(Q.RP_OUT / "baselines.json") if r["arm"] == "OM-L"}
        for c in Q.CELLS:
            for n in ("n1.ceil.u1.json", "n1.tgen.u1.json"):
                self.assertTrue((Q.union_of(c) / n).is_file(), (c, n))
            tg = RS.read(Q.union_of(c) / "n1.tgen.u1.json")
            self.assertEqual(tg["b_star_status"], "OPTIMAL", c)
            self.assertLessEqual(tg["b_star"], rp[c]["budget"], c)


def row(cell, arm, routed, runs=100, start=(1, 2), attempts=(5, 6), sol=None, **kw):
    r = dict(cell=cell, arm=arm, routed=routed, runs=runs, start_ids=list(start), attempts=list(attempts),
             sol=list(sol if sol is not None else range(routed)), budget=10, valid=True,
             final_read=dict(legalized=0))
    r.update(kw)
    return r


def table(gains):
    """rows and ceilings with OM-L 70 on every cell and per cell (I, Rr) gains."""
    rows, ceils = [], {}
    for c in Q.CELLS:
        i, rr = gains(c)
        rows += [row(c, "OM-L", 70), row(c, "OM-T", 70 + i), row(c, "OM-TA", 70 + i), row(c, "OC", 70 + i + rr)]
        ceils[c] = dict(ALL=70 + i + rr)
    return rows, ceils


class GateTests(unittest.TestCase):
    def test_info_when_the_true_table_is_well_above_om_l_on_both_sets(self):
        g = Q.gate(*table(lambda c: (2, 0)))
        self.assertEqual(g["decision"], "info")
        self.assertEqual(g["sets"]["T100"]["diffs"]["I"]["sum"], 20)
        self.assertEqual(g["sets"]["H12"]["diffs"]["I"]["sum"], 24)
        self.assertAlmostEqual(g["sets"]["H12"]["diffs"]["I"]["rel"], .02)

    def test_ceiling_only_when_the_rest_is_above(self):
        self.assertEqual(Q.gate(*table(lambda c: (0, 2)))["decision"], "ceiling-only")

    def test_close_when_both_are_small(self):
        g = Q.gate(*table(lambda c: (0, 0)))
        self.assertEqual(g["decision"], "close")
        self.assertTrue(g["checks"]["close"])

    def test_mixed_when_the_sets_disagree(self):
        g = Q.gate(*table(lambda c: (2, 0) if c in Q.T100 else (0, 0)))
        self.assertEqual(g["decision"], "mixed")
        self.assertFalse(g["checks"]["I"])

    def test_threshold_is_inclusive_and_relative_to_runs(self):
        # one run per cell on 100-run cells is exactly 1 %
        self.assertEqual(Q.gate(*table(lambda c: (1, 0)))["decision"], "info")

    def test_relative_is_to_the_set_runs_not_the_cell_count(self):
        rows, ceils = table(lambda c: (1, 0))
        for r in rows:
            if r["cell"] in Q.T100:
                r["runs"] = 200                                                  # 10 runs over 2,000 is 0.5 %
        g = Q.gate(rows, ceils)
        self.assertAlmostEqual(g["sets"]["T100"]["diffs"]["I"]["rel"], .005)
        self.assertEqual(g["sets"]["T100"]["runs"], 2000)
        self.assertEqual(g["decision"], "mixed")

    def test_close_needs_the_ceiling_room_small_too(self):
        # I is 0 everywhere; Rr is 2 % on T100 only, so ceiling-only fails on H12 and close fails on T100
        g = Q.gate(*table(lambda c: (0, 2) if c in Q.T100 else (0, 0)))
        self.assertEqual(g["checks"], {"I": False, "Rr": False, "close": False})
        self.assertEqual(g["decision"], "mixed")

    def test_lower_bound_must_be_positive(self):
        # all the gain on one cell of each set: the mean passes, the 5th percentile is 0
        g = Q.gate(*table(lambda c: (12, 0) if c in (Q.T100[0], Q.H12[0]) else (0, 0)))
        self.assertGreaterEqual(g["sets"]["T100"]["diffs"]["I"]["rel"], Q.TH)
        self.assertEqual(g["sets"]["T100"]["diffs"]["I"]["lower"], 0)
        self.assertEqual(g["decision"], "mixed")

    def test_differences_and_families(self):
        rows, ceils = table(lambda c: (1, 2))
        for r in rows:
            if r["arm"] == "OM-TA":
                r["routed"] += 1
        for c in Q.CELLS:
            ceils[c]["ALL"] += 1
        g = Q.gate(rows, ceils)
        d = g["sets"]["H12"]["diffs"]
        self.assertEqual((d["I"]["sum"], d["Rr"]["sum"], d["R"]["sum"], d["TA"]["sum"], d["ALL"]["sum"]),
                         (12, 24, 36, 12, 48))
        self.assertEqual(g["sets"]["T100"]["sums"]["ALL*"], 10 * 74)
        for f in ("f6", "f7", "f8"):
            self.assertEqual(g["families"][f], dict(I=4, Rr=8, R=12, TA=4, ALL=16), f)
        self.assertEqual(sorted(g["families"]), ["f6", "f7", "f8"])

    def test_visible_reading_when_the_ceilings_carry_it(self):
        rows, ceils = table(lambda c: (1, 1))
        self.assertNotIn("visible", Q.gate(rows, ceils))
        for c in Q.CELLS:
            ceils[c]["visible"] = {a: dict(V=72) for a in Q.ARMS}
        g = Q.gate(rows, ceils)
        h = g["visible"]["H12"]
        self.assertEqual(h["sums"]["OM-L"], 12 * 72)
        self.assertEqual(h["shortfall"], {"OM-L": 24, "OM-T": 12, "OM-TA": 12, "OC": 0})
        self.assertEqual((h["diffs"]["I"]["sum"], h["diffs"]["ALL"]["sum"]), (0, 0))
        self.assertEqual(g["decision"], "info")                                   # V never enters the decision


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.infos = {"f1-n100-s21": dict(agree_pairs=5, agree_bad=0)}
        self.rows = [row("f1-n100-s21", a, 70) for a in ("OM-L", "OM-T", "OM-TA")]
        self.rp = [row("f1-n100-s21", "OM-L", 70)]

    def test_passes(self):
        n = Q.check_prepare(self.infos, self.rows, self.rp)
        self.assertEqual(n, dict(mechanical=3, oml_rp=1, truth_pairs=5, start=1))

    def test_breaks(self):
        breaks = [
            lambda i, r, p: r[0].update(attempts=[5, 7]),
            lambda i, r, p: r[0].update(sol=[1]),
            lambda i, r, p: i["f1-n100-s21"].update(agree_bad=1),
            lambda i, r, p: i["f1-n100-s21"].update(agree_pairs=0),
            lambda i, r, p: r[1].update(start_ids=[1, 3]),
            lambda i, r, p: r[2].update(valid=False),
            lambda i, r, p: r[2].update(final_read=dict(legalized=1)),
            lambda i, r, p: r[2].update(attempts=list(range(11))),
            lambda i, r, p: r[2].update(attempts=[5, 5]),
        ]
        for k, b in enumerate(breaks):
            i, r, p = copy.deepcopy(self.infos), copy.deepcopy(self.rows), copy.deepcopy(self.rp)
            b(i, r, p)
            with self.assertRaises(RuntimeError, msg=k):
                Q.check_prepare(i, r, p)

    def test_ceiling_guard(self):
        fin = dict(V=86, by="finish", replay_same=None)
        vis = {"OM-L": dict(V=85, by="OPTIMAL", legalized=0, replay_same=True), "OC": dict(fin)}
        ok = {"c": dict(fewest=dict(status="OPTIMAL", new=2, routed=86), b_star=2, ALL=86, made=[5, 6], visible=vis)}
        self.assertEqual(Q.check_ceiling(ok, [row("c", "OC", 86, refused=[])]),
                         dict(mechanical=1, optimal_equal=1, replayed=1, visible=2, oc_visible_all=1))
        loose = copy.deepcopy(ok)
        loose["c"]["fewest"].update(status="FEASIBLE", new=3)
        self.assertEqual(Q.check_ceiling(loose, [row("c", "OC", 86, refused=[])]),
                         dict(mechanical=1, not_optimal=1, replayed=1, visible=2, oc_visible_all=1))
        breaks = [
            lambda x, r: x["c"]["fewest"].update(new=3),
            lambda x, r: x["c"]["fewest"].update(routed=85),
            lambda x, r: r[0].update(valid=False),
            lambda x, r: x["c"]["visible"]["OM-L"].update(replay_same=False),
            lambda x, r: x["c"]["visible"]["OM-L"].update(legalized=1),
            lambda x, r: x["c"]["visible"]["OM-L"].update(V=87),
            lambda x, r: x["c"]["visible"]["OC"].update(V=85),
        ]
        for k, b in enumerate(breaks):
            x, r = copy.deepcopy(ok), [row("c", "OC", 86, refused=[])]
            b(x, r)
            with self.assertRaises(RuntimeError, msg=k):
                Q.check_ceiling(x, r)
        # a refused OC attempt leaves ALL*'s solution unmade: no claim on V(OC) then
        x = copy.deepcopy(ok)
        x["c"]["visible"]["OC"].update(V=85)
        self.assertNotIn("oc_visible_all", Q.check_ceiling(x, [row("c", "OC", 85, refused=[6])]))

    def test_replay_of_keeps_what_the_ceiling_needs(self):
        r = row("c", "OM-L", 3, attempts=(7, 8), sol=(1, 2, 3))
        r["final_read"]["status"] = "FEASIBLE"
        self.assertEqual(Q.replay_of([r]), {"OM-L": dict(attempts=[7, 8], sol=[1, 2, 3], status="FEASIBLE", routed=3)})

    def test_no_arm_above_the_ceiling(self):
        ceils = {"c": dict(ALL=86)}
        self.assertTrue(Q.below_ceiling([row("c", "OC", 86), row("c", "OM-T", 80)], ceils))
        self.assertFalse(Q.below_ceiling([row("c", "OC", 86), row("c", "OM-T", 87)], ceils))


@frozen.needs("n4")
class RealCellTests(unittest.TestCase):
    """One T100 cell whose OM-L row spends an attempt on a slot with no u1 candidate."""
    cell = "f2-n100-s21"

    @classmethod
    def setUpClass(cls):
        cls.info, (cls.oml, cls.omt, cls.omta) = Q._prep_body(cls.cell)       # the official worker
        cls.env = RP.env_of(cls.cell)
        cls.rp = next(r for r in RS.read(Q.RP_OUT / "baselines.json") if r["arm"] == "OM-L" and r["cell"] == cls.cell)
        cls.absent = O.absent(cls.env)

    def test_om_run_is_the_environments_om_l(self):
        self.assertEqual([r["arm"] for r in (self.oml, self.omt, self.omta)], ["OM-L", "OM-T", "OM-TA"])
        self.assertTrue(RS.same_run(self.oml, self.rp))
        self.assertTrue(set(self.rp["refused"]) & set(self.absent))
        self.assertEqual(self.info["absent"], len(self.absent))
        self.assertEqual(Q.check_prepare({self.cell: self.info}, [self.oml, self.omt, self.omta], [self.rp]),
                         dict(mechanical=3, oml_rp=1, truth_pairs=self.info["agree_pairs"], start=1))

    def test_truth_agrees_with_the_revealed_rows(self):
        self.assertGreater(self.info["agree_pairs"], 1000)
        self.assertEqual(self.info["agree_bad"], 0)
        self.assertGreater(self.info["lookups_t"]["truth"], 0)
        self.assertGreater(self.info["lookups_t"]["fail"], 0)

    def test_the_true_table_changes_the_run(self):
        self.assertNotEqual(self.omt["attempts"], self.oml["attempts"])
        self.assertTrue(RS.mechanical_ok(self.omt))
        self.assertEqual(self.omt["start_ids"], self.oml["start_ids"])

    def test_told_absence_never_tries_an_absent_slot(self):
        self.assertTrue(set(self.omt["attempts"]) & set(self.absent))
        self.assertFalse(set(self.omta["attempts"]) & set(self.absent))
        self.assertTrue(RS.mechanical_ok(self.omta))

    def test_fewest_is_n1s_b_star_and_the_environment_realizes_it(self):
        replay = Q.replay_of([self.oml, self.omt, self.omta])
        replay["OM-L"]["status"] = "FEASIBLE"                                   # force the replay path once
        x, r = Q._ceil_body(self.cell, replay)                                  # the official worker
        self.assertEqual(x["fewest"]["status"], "OPTIMAL")
        self.assertEqual((len(x["made"]), x["fewest"]["new"], x["fewest"]["routed"]), (x["b_star"], x["b_star"], 86))
        self.assertEqual(len(x["fewest"]["sol"]), 86)
        self.assertTrue(set(x["made"]) <= set(x["fewest"]["sol"]))
        self.assertEqual(x["ALL"], 86)
        self.assertFalse(set(x["made"]) & self.env.base_set)
        self.assertEqual(r["attempts"], x["made"])
        self.assertEqual((r["arm"], r["routed"]), ("OC", 86))
        v = x["visible"]
        self.assertEqual(sorted(v), ["OC", "OM-L", "OM-T", "OM-TA"])
        self.assertEqual((v["OM-L"]["replay_same"], v["OM-L"]["V"], v["OM-L"]["by"]), (True, 86, "OPTIMAL"))
        self.assertEqual(v["OM-T"], dict(V=86, by="finish", replay_same=None))
        self.assertEqual(v["OC"]["V"], 86)
        self.assertEqual(Q.check_ceiling({self.cell: x}, [r]),
                         dict(mechanical=1, optimal_equal=1, replayed=1, visible=4, oc_visible_all=1))

    def test_a_replay_that_differs_is_caught(self):
        x = Q.replay_of([self.oml])["OM-L"]
        x.update(status="FEASIBLE", sol=x["sol"][:-1])
        self.assertIs(Q.visible_of(self.env, x)["replay_same"], False)

    def test_visible_best_is_at_least_the_hint(self):
        final, _ = self.env.finish(O.follow(self.env, self.oml["attempts"]))
        v, info = O.visible_best(self.env, final)
        self.assertEqual((v, info["status"], info["legalized"]), (86, "OPTIMAL", 0))
        short = dataclasses.replace(final, sol=final.sol[:-5])                  # a weaker finish on the same set
        self.assertEqual(O.visible_best(self.env, short)[0], 86)

    def test_follow_stops_at_the_budget(self):
        st = O.follow(self.env, list(self.env.slots[:self.env.budget + 3]))
        self.assertEqual(len(st.attempted), self.env.budget)


if __name__ == "__main__":
    unittest.main()
