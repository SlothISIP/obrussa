"""RP: OM-L's plan as RO's public slot features, the cell sets, the guards and the decision table."""
from pathlib import Path
import sys
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import numpy as np
import gen_env as E
import gen_es as GE
import gen_lplan as LP
import gen_plan as P
import rl_lplan as O
import rl_search as RS


class PlanTests(unittest.TestCase):
    def test_policy_pieces_are_ro_unchanged(self):
        self.assertIs(LP.act, P.act)
        self.assertIs(LP.scores, P.scores)
        self.assertIs(LP.features, P.features)
        self.assertIs(LP.follow, P.follow)
        self.assertEqual((LP.DIM, LP.NPLAN, LP.PLAN_SCALE, LP.FOLLOW), (GE.DIM + 2, 2, 10., 1e6))

    def test_directions_are_seeded_and_new(self):
        a = LP.directions(1, 0)
        self.assertEqual(a.shape, (GE.PAIRS, LP.DIM))
        self.assertTrue(np.array_equal(a, LP.directions(1, 0)))
        self.assertFalse(np.array_equal(a, LP.directions(1, 1)))
        self.assertFalse(np.array_equal(a, LP.directions(2, 0)))
        self.assertFalse(np.allclose(a, P.directions(1, 0)))
        self.assertTrue(np.array_equal(a, np.random.default_rng([20261120, 1, 0]).standard_normal((GE.PAIRS, LP.DIM))))

    def test_control_matches_the_move_length(self):
        start = LP.join(np.random.default_rng(8).standard_normal(GE.DIM), [0., 0.])
        final = start + np.random.default_rng(9).standard_normal(LP.DIM) * .3
        r = LP.control(2, start, final)
        self.assertAlmostEqual(float(np.linalg.norm(r - start)), float(np.linalg.norm(final - start)))
        self.assertFalse(np.allclose(r, final))
        self.assertFalse(np.allclose(r, P.control(2, start, final)))
        self.assertTrue(np.array_equal(LP.control(2, start, start), start))
        d = np.random.default_rng([20261120, 2, 999]).standard_normal(LP.DIM)
        want = start + d * (np.linalg.norm(final - start) / np.linalg.norm(d))
        self.assertTrue(np.allclose(r, want))

    @frozen.needs("n1")
    def test_no_table_is_ro_plan_on_a_real_cell(self):
        cell = "f3-n100-s10"
        env = RS.env_of(cell)
        meta = E.D.N3.Meta(env.dc)
        self.assertEqual(LP.initial_plan(env, meta, None), P.initial_plan(env, meta))


@frozen.needs("n4")
class OmlPlanTests(unittest.TestCase):
    """One T100 cell: the plan with N-4's frozen table is OM-L's first batch (RN's OM-L row)."""
    cell = "f2-n100-s21"

    @classmethod
    def setUpClass(cls):
        cls.env = O.env_of(cls.cell)
        cls.meta = E.D.N3.Meta(cls.env.dc)
        cls.qtab = E.D.q_table(cls.env.dc, cls.meta)[0]
        cls.plan = LP.initial_plan(cls.env, cls.meta, cls.qtab)

    def test_plan_is_omls_first_batch(self):
        oml = next(r for r in RS.read(ROOT / "build/rn-search-1118/baselines.json")
                   if r["cell"] == self.cell and r["arm"] == "OM-L")
        self.assertTrue(self.plan["sol_b_is_start"])
        self.assertTrue(O.prefix_ok(self.plan, oml))
        self.assertGreater(len(self.plan["order"]), 0)
        self.assertFalse(set(self.plan["order"]) & set(self.env.initial.sol))

    def test_the_table_changes_the_plan(self):
        self.assertNotEqual(self.plan["order"], LP.initial_plan(self.env, self.meta, None)["order"])

    def test_tasks_run_the_named_plan(self):
        """Worker path: S (phi 0) is RN's S-s1 row, F walks OM-L's plan, G with RO's plan is RO's O-s1 row."""
        ro_plan = RS.read(ROOT / "build/ro-plan-1119/plans.json")[self.cell]["order"]
        O._init(self.cell, {"U-s1": str(RS.MODELS["U-s1"])}, {"L": self.plan["order"], "G": ro_plan})
        rn_found = RS.read(ROOT / "build/rn-search-1118/search.json")
        ro_found = RS.read(ROOT / "build/ro-plan-1119/search.json")["O"]
        s = O._task_body(O.policy_task(self.cell, "U-s1", O.start_center(rn_found, 1), "L", arm="S-s1"))
        rn = RS.read(ROOT / "build/rn-search-1118/eval.test.json")
        want = next(r for r in rn["rows"] if r["cell"] == self.cell and r["arm"] == rn["alias"]["S-s1"])
        self.assertTrue(RS.same_run(s, want))
        f = O._task_body(O.policy_task(self.cell, "U-s1", LP.follow(rn_found["1"]["final"]), "L", arm="F-s1"))
        n = len(self.plan["order"])
        self.assertEqual(f["attempts"][:n], self.plan["order"])
        self.assertEqual(f["plan_attempts"], n)
        g = O._task_body(O.policy_task(self.cell, "U-s1", ro_found["1"]["final"], "G", arm="G-s1"))
        ro = RS.read(ROOT / "build/ro-plan-1119/eval.test.json")
        want = next(r for r in ro["rows"] if r["cell"] == self.cell and r["arm"] == ro["alias"]["O-s1"])
        self.assertTrue(RS.same_run(g, want))
        self.assertEqual(g["plan_attempts"], len(set(g["attempts"]) & set(ro_plan)))


class DriverTests(unittest.TestCase):
    def test_cell_sets_and_workers(self):
        self.assertEqual(O.TRAIN, RS.T100)
        self.assertEqual(len(O.TRAIN), 10)
        self.assertEqual(len(O.TEST), 12)
        self.assertEqual({c.split("-")[0] for c in O.TEST}, {"f6", "f7", "f8"})
        self.assertEqual({c.split("-")[2] for c in O.TEST}, {"s100", "s101", "s102", "s103"})
        self.assertFalse(set(O.TRAIN) & set(O.TEST))
        self.assertFalse(set(O.PREP) & (set(RS.TRAIN100) | set(RS.DEV250)))
        self.assertEqual(set(O.PREP), set(O.TRAIN) | set(O.TEST))
        self.assertLessEqual(sum(O.WORKERS[c] for c in O.TRAIN), 20)
        self.assertLessEqual(sum(O.WORKERS[c] for c in O.TEST), 18)

    def test_prep_arms(self):
        self.assertEqual(O.prep_arms(O.H12[3]), ("H", "T4", "PF-G", "OM-G", "OM-L"))
        self.assertEqual(O.prep_arms(O.T100[3]), ("OM-L",))

    @frozen.needs("n5")
    def test_cell_dirs(self):
        for c in O.TEST:
            base, union = O.cell_dirs(c)
            self.assertEqual(base, ROOT / "build/n5/m0b" / c)
            self.assertEqual(union, ROOT / "build/n5/n1" / c)
            self.assertTrue((base / "pool.l2.json").is_file() and (union / "table.v1.json").is_file())
        self.assertEqual(O.cell_dirs("f1-n100-s21"), RS.cell_dirs("f1-n100-s21"))
        with self.assertRaises(ValueError):
            O.cell_dirs("f1-n100-s9")

    def test_no_cell_trained_the_frozen_table(self):
        L = E.D.L
        mp, kp = E.D.model_files()
        model, kind = L.Model(mp), E.D.A.load(kp)
        for c in O.PREP:
            L.model_cells_ok(c, model, kind)   # sys.exit on a training cell or its twin
        with self.assertRaises(SystemExit):
            L.model_cells_ok("f1-n100-s9", model, kind)

    @frozen.needs("n5")
    def test_heldout_env_builds(self):
        env = O.env_of("f8-n100-s103")
        self.assertEqual(env.cell, "f8-n100-s103")
        self.assertGreater(env.budget, 0)

    def test_guard_follow(self):
        plans = {"a": {"order": [1, 2, 3], "budget": 3}, "b": {"order": [1], "budget": 3}}
        oml = {"a": {"attempts": [1, 2, 3], "sol": [7]}, "b": {"attempts": [1, 4, 5], "sol": [8]}}
        rows = [{"arm": "F-s1", "cell": "a", "attempts": [1, 2, 3], "sol": [7]},
                {"arm": "F-s1", "cell": "b", "attempts": [1, 6, 5], "sol": [9]},
                {"arm": "O-s1", "cell": "a", "attempts": [3, 2, 1], "sol": [7]}]
        self.assertEqual(O.guard_follow(rows, plans, oml), 1)
        rows[0]["sol"] = [6]
        with self.assertRaises(RuntimeError):
            O.guard_follow(rows, plans, oml)

    def test_guard_old_and_start(self):
        old = {"rows": [{"cell": "c", "arm": "B-s1", "attempts": [1], "sol": [2]}], "alias": {"O-s1": "B-s1", "B-s1": "B-s1"}}
        self.assertEqual(O.guard_old([{"cell": "c", "arm": "G-s1", "attempts": [1], "sol": [2]},
                                      {"cell": "c", "arm": "F-s1", "attempts": [9], "sol": [9]}], old, "G", "O"), 1)
        with self.assertRaises(RuntimeError):
            O.guard_old([{"cell": "c", "arm": "G-s1", "attempts": [1], "sol": [3]}], old, "G", "O")
        rn = {"rows": [{"cell": "c", "arm": "U-s1", "attempts": [4], "sol": [5]}], "alias": {"S-s1": "U-s1"}}
        rows = [{"cell": "c", "seed": 1, "role": "center", "attempts": [4], "sol": [5]},
                {"cell": "c", "seed": 1, "role": "cand", "attempts": [6], "sol": [5]}]
        self.assertEqual(O.guard_start(rows, rn), 1)
        rows[0]["attempts"] = [6]
        with self.assertRaises(RuntimeError):
            O.guard_start(rows, rn)

    def test_check_prepare(self):
        t, h = O.T100[0], O.H12[0]
        def row(cell, arm, att, sol=(7,)):
            return {"cell": cell, "arm": arm, "attempts": list(att), "sol": list(sol), "valid": True, "budget": 5,
                    "final_read": {"legalized": False}}
        def case():
            pl = {t: {"order": [1, 2], "sol_b_is_start": True}, h: {"order": [3], "sol_b_is_start": True}}
            pg = {t: {"order": [4], "sol_b_is_start": True}, h: {"order": [5, 6], "sol_b_is_start": True}}
            rows = [row(t, "OM-L", [1, 2, 9]), row(h, "OM-L", [3, 8]), row(h, "OM-G", [5, 6, 2])]
            return pl, pg, rows, [row(t, "OM-L", [1, 2, 9])], {t: {"order": [4]}}
        pl, pg, rows, rn, ro = case()
        self.assertEqual(O.check_prepare((h, t), pl, pg, rows, rn, ro),
                         {"mechanical": 3, "oml_rn": 1, "omg_plan_ro": 1, "oml_prefix": 2, "omg_prefix": 1, "start": 2})
        breaks = [lambda pl, pg, rows, rn, ro: rn[0].update(sol=[8]),
                  lambda pl, pg, rows, rn, ro: ro[t].update(order=[5]),
                  lambda pl, pg, rows, rn, ro: rows[1].update(attempts=[8, 3]),
                  lambda pl, pg, rows, rn, ro: rows[2].update(attempts=[6, 5]),
                  lambda pl, pg, rows, rn, ro: pg[h].update(sol_b_is_start=False),
                  lambda pl, pg, rows, rn, ro: rows[2].update(attempts=[5, 6, 6]),        # repeats after the plan
                  lambda pl, pg, rows, rn, ro: rows[1].update(valid=False),               # mechanical only
                  lambda pl, pg, rows, rn, ro: rows[2].update(final_read={"legalized": True}),
                  lambda pl, pg, rows, rn, ro: rows[1].update(attempts=[3, 8, 10, 11, 12, 13])]
        for i, brk in enumerate(breaks):
            pl, pg, rows, rn, ro = case()
            brk(pl, pg, rows, rn, ro)
            with self.assertRaises(RuntimeError, msg=i):
                O.check_prepare((h, t), pl, pg, rows, rn, ro)

    def test_unique_arms_keep_the_plan(self):
        c = np.zeros(LP.DIM)
        alias = O.unique_arms({"S-s1": ("U-s1", c, "L"), "O-s1": ("U-s1", c, "L"), "G-s1": ("U-s1", c, "G")})
        self.assertEqual(alias, {"S-s1": "S-s1", "O-s1": "S-s1", "G-s1": "G-s1"})

    def test_arms_of(self):
        def run(v):
            return {"model": "U-s%d" % v, "start": [0.] * LP.DIM, "final": [1.] * LP.DIM, "best": [2.] * LP.DIM,
                    "follow": [3.] * LP.DIM, "control": [4.] * LP.DIM}
        found = {str(k): run(k) for k in O.SEEDS}
        ro = {str(k): {"final": [5.] * LP.DIM} for k in O.SEEDS}
        arms = O.arms_of(found, ro)
        self.assertEqual(len(arms), len(O.ARMS) * len(O.SEEDS))
        for a, v in {"S": 0., "O": 1., "B": 2., "F": 3., "R": 4., "G": 5.}.items():
            model, center, plan = arms[f"{a}-s3"]
            self.assertEqual(model, "U-s3")
            self.assertTrue(np.all(center == v), a)
            self.assertEqual(plan, "G" if a == "G" else "L")
        self.assertEqual(set(O.arms_of(found, ro, ("F", "R", "G"))), {f"{a}-s{k}" for a in "FRG" for k in O.SEEDS})
        self.assertEqual(O.policy_task("c", "U-s1", [0.])["plan"], "L")   # the search's tasks name no plan

    def test_start_center(self):
        c = O.start_center({"2": {"final": list(np.arange(GE.DIM, dtype=float))}}, 2)
        self.assertTrue(np.array_equal(c[:GE.DIM], np.arange(GE.DIM)))
        self.assertTrue(np.array_equal(c[GE.DIM:], [0., 0.]))

    def test_train_table(self):
        hist = [dict(gen=g, center_cells={c: g for c in O.T100}) for g in range(3)]
        found = {str(k): {"history": hist, "best_gen": 1} for k in O.SEEDS}
        t = O.train_table(found, [{"cell": O.T100[0], "arm": "F-s1", "routed": 99}])
        c = O.T100[0]
        self.assertEqual((t[c]["S-s1"], t[c]["O-s1"], t[c]["B-s1"], t[c]["F-s1"]), (0, 2, 1, 99))


def tables(o_train=0., o_h=0., f_h=0., s_h=0., o_min=None, oml_h=80, strong_h=None):
    """Synthetic tables: OM-L 79 per T100 cell (790) and oml_h per H12 cell; each arm's per-seed value is the given
    per-cell offset over 80 (H12) or 79 (T100); o_min sets seed 1's H12 offset of O."""
    train = {c: {} for c in O.T100}
    test = {c: {} for c in O.H12}
    for k in O.SEEDS:
        for c in O.T100:
            for a in O.ARMS:
                train[c][f"{a}-s{k}"] = 79 + (o_train if a == "O" else 0.)
        for c in O.H12:
            for a in O.ARMS:
                off = {"O": o_h, "F": f_h, "S": s_h}.get(a, 0.)
                if a == "O" and k == 1 and o_min is not None:
                    off = o_min
                test[c][f"{a}-s{k}"] = 80 + off
    oml = {c: 79 for c in O.T100}
    other = {"H": 74, "T4": 76, "PF-G": 77, "OM-G": 78}
    if strong_h is not None:
        other["OM-G"] = strong_h
    rivals = [{"cell": c, "arm": a, "routed": other.get(a, oml_h)} for c in O.H12 for a in O.RIVALS]
    return train, test, oml, rivals


class GateTests(unittest.TestCase):
    def decide(self, **kw):
        return O.gate(*tables(**kw))

    def test_decision_rows(self):
        self.assertEqual(self.decide(o_train=.125)["decision"], "no-train")
        self.assertEqual(self.decide(o_train=.25, o_h=.125, f_h=0.)["decision"], "plan-only")
        self.assertEqual(self.decide(o_train=.25, o_h=.25, f_h=0., oml_h=81)["decision"], "above-F")
        self.assertEqual(self.decide(o_train=.25, o_h=.25, f_h=0., strong_h=81)["decision"], "above-OM-L")
        self.assertEqual(self.decide(o_train=.25, o_h=.25, f_h=0.)["decision"], "pass")

    def test_g0_is_two_runs_over_oml_on_t100(self):
        g = self.decide(o_train=.25)
        self.assertEqual(g["oml_train"], 790)
        self.assertTrue(g["checks"]["G0_train_above_OML"])
        self.assertFalse(self.decide(o_train=.1875)["checks"]["G0_train_above_OML"])

    def test_g1_is_the_increment_over_f(self):
        g = self.decide(o_train=.25, o_h=1., f_h=.875)
        self.assertFalse(g["checks"]["G1_h12_above_F"])
        self.assertEqual(g["decision"], "plan-only")
        self.assertAlmostEqual(g["readings"]["O_minus_F_h12"], 1.5)
        self.assertTrue(self.decide(o_train=.25, o_h=1., f_h=.75)["checks"]["G1_h12_above_F"])

    def test_g3_strongest_and_g4_every_seed(self):
        g = self.decide(o_train=.25, o_h=.25, f_h=0., strong_h=80.125)
        self.assertEqual(g["strongest_h12"], "OM-G")
        self.assertFalse(g["checks"]["G3_h12_above_strongest"])
        g = self.decide(o_train=.25, o_h=.5, f_h=0., o_min=-.125)
        self.assertTrue(g["checks"]["G3_h12_above_strongest"])
        self.assertFalse(g["checks"]["G4_every_seed_above_OML"])
        self.assertEqual(g["decision"], "above-OM-L")

    def test_ties_go_to_the_earlier_rival(self):
        g = self.decide(o_train=.25, strong_h=80)
        self.assertEqual(g["strongest_h12"], "OM-G")

    def test_readings(self):
        g = self.decide(o_train=.25, o_h=.5, f_h=.25, s_h=-1.)
        rd = g["readings"]
        self.assertAlmostEqual(rd["O_minus_S_h12"], 18.)
        self.assertAlmostEqual(rd["O_minus_F_h12"], 3.)
        self.assertAlmostEqual(rd["F_minus_OML_h12"], 3.)
        self.assertAlmostEqual(rd["O_minus_OML_train"], 2.5)
        self.assertAlmostEqual(rd["O_minus_cellbest_h12"], 6.)
        self.assertEqual(rd["O_minus_F_h12_family"], {"f6": 1., "f7": 1., "f8": 1.})
        self.assertFalse(g["production_adoption"] or g["heldout_claim"] or g["kernel_checked"])


if __name__ == "__main__":
    unittest.main()
