"""RY: the price policy on X100 (rl/gen_pprice.py): its constants, the samples and the ES step, the features, the
priced pen, the planner loop (theta 0 is gen_omplan.gen_om_x's call for call) and the planner wrapper."""
import copy
import math
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import gen_pprice as Y

C, P, G = Y.C, Y.P, Y.G


class Constants(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(Y.FEATS, ("conf", "tight", "deg", "layer"))
        self.assertEqual((Y.PEN_MIN, Y.SIGMA, Y.ZERO), (-0.9, 1.0, "t0"))
        self.assertEqual(Y.SPEC, dict(det=100., cap=True, det2=30., rule=None))
        self.assertIs(Y.SPEC, C.ARMS["X100"])
        self.assertEqual(Y.SAMPLES, ("p1", "m1", "p2", "m2", "p3", "m3", "p4", "m4",
                                     "p5", "m5", "p6", "m6", "p7", "m7", "p8", "m8"))

    def test_directions_are_the_axes_and_the_hadamard_rows(self):
        self.assertEqual(Y.DIRS[:4], ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.)))
        self.assertEqual(Y.DIRS[4:], ((.5, .5, .5, .5), (.5, -.5, .5, -.5), (.5, .5, -.5, -.5), (.5, -.5, -.5, .5)))
        for d in Y.DIRS:
            self.assertTrue(math.isclose(sum(v * v for v in d), 1.0))
        h = np.asarray(Y.DIRS[4:])
        self.assertTrue(np.allclose(h @ h.T, np.eye(4)))

    def test_theta_of(self):
        self.assertEqual(Y.theta_of("t0"), (0., 0., 0., 0.))
        self.assertEqual(Y.theta_of("p1"), (1., 0., 0., 0.))
        self.assertEqual(Y.theta_of("m3"), (-0., -0., -1., -0.))
        self.assertEqual(Y.theta_of("m5"), (-.5, -.5, -.5, -.5))
        self.assertEqual(Y.theta_of("p6"), (.5, -.5, .5, -.5))
        self.assertEqual(Y.theta_of("p2", sigma=2.), (0., 2., 0., 0.))
        with self.assertRaises(KeyError):
            Y.theta_of("x1")


class EsStep(unittest.TestCase):
    def fit(self, **kw):
        f = {n: 10 for n in Y.SAMPLES}
        f.update(kw)
        return f

    def test_a_flat_generation_gives_zero(self):
        self.assertEqual(Y.es_step(self.fit()), (0., 0., 0., 0.))

    def test_one_axis(self):
        self.assertEqual(Y.es_step(self.fit(p1=12, m1=8)), (1., 0., 0., 0.))
        self.assertEqual(Y.es_step(self.fit(p3=8, m3=12)), (0., 0., -1., 0.))

    def test_the_step_has_length_sigma_along_the_weighted_directions(self):
        th = Y.es_step(self.fit(p1=12, m1=10, p5=11, m5=10), sigma=2.)
        g = np.asarray([2., 0., 0., 0.]) + 1. * np.asarray([.5, .5, .5, .5])
        self.assertTrue(np.allclose(th, 2. * g / np.linalg.norm(g)))
        self.assertTrue(math.isclose(float(np.linalg.norm(th)), 2.))

    def test_only_the_difference_of_a_pair_counts(self):
        self.assertEqual(Y.es_step(self.fit(p2=30, m2=30)), (0., 0., 0., 0.))


class Features(unittest.TestCase):
    def test_standardise(self):
        z = Y.standardise([1., 2., 3.])
        self.assertTrue(np.allclose(z, [-1.224744871, 0., 1.224744871]))
        self.assertEqual(list(Y.standardise([4., 4.])), [0., 0.])
        self.assertEqual(len(Y.standardise([])), 0)

    def fake_k(self):
        slack = np.ones((10, 3))
        slack[5] = (0.2, 0.5, 0.9)
        slack[6] = (0.7, 0.8, -0.1)
        static = np.zeros((10, 30))
        static[1, 11], static[2, 11], static[3, 11] = .3, .1, .2
        static[2, 5] = 1.
        env = types.SimpleNamespace(_slacks=lambda st: slack, _static=static)
        return types.SimpleNamespace(env=env, state="S", P={1: 5, 2: 6, 3: 5})

    def test_the_columns_and_pen(self):
        k = self.fake_k()
        blocks = {1: (-0.5, 0.7), 2: (0.0, 0.0), 3: (-1.5, 1.9)}
        with mock.patch.object(G, "exp_block", lambda k_, c, bp: blocks[c]):
            pen, phi, raw = Y.features(k, [1, 2, 3], "BP")
        self.assertEqual(pen, {1: 0.5, 2: -0.0, 3: 1.5})
        self.assertEqual(phi.shape, (3, 4))
        cols = {"conf": [.7, 0., 1.9], "tight": [-.2, .1, -.2], "deg": [.3, .1, .2], "layer": [0., 1., 0.]}
        for j, f in enumerate(Y.FEATS):
            self.assertTrue(np.allclose(phi[:, j], Y.standardise(cols[f])), f)
            self.assertTrue(math.isclose(raw[f]["mean"], float(np.mean(cols[f]))), f)
            self.assertTrue(math.isclose(raw[f]["sd"], float(np.std(cols[f]))), f)

    def test_no_unmade_candidate(self):
        pen, phi, raw = Y.features(self.fake_k(), [], "BP")
        self.assertEqual((pen, phi.shape), ({}, (0, 4)))
        self.assertEqual(raw["conf"], dict(mean=0., sd=0.))

    def test_priced_zero_theta_is_the_pen_bit_for_bit(self):
        pen = {1: 0.5, 2: -0.0, 3: 1.2345678901234567}
        phi = np.asarray([[1., -2., .5, 0.], [-1., 1., 0., 3.], [0., 1., -.5, -3.]])
        out, clamped, term = Y.priced(pen, phi, [1, 2, 3], (0., 0., 0., 0.))
        self.assertEqual(out, pen)
        self.assertEqual(out[3].hex(), pen[3].hex())
        self.assertEqual((clamped, term), (0, 0.))

    def test_priced_adds_the_term_and_clamps_at_the_floor(self):
        pen = {1: 0.5, 2: 0.0, 3: 1.0}
        phi = np.asarray([[1., 0., 0., 0.], [-1., 0., 0., 0.], [0., 0., 0., 2.]])
        out, clamped, term = Y.priced(pen, phi, [1, 2, 3], (1., 0., 0., -1.))
        self.assertEqual(out, {1: 1.5, 2: Y.PEN_MIN, 3: -0.9})
        self.assertEqual(clamped, 2)
        self.assertTrue(math.isclose(term, (1 + 1 + 2) / 3))


# ---------------------------------------------------------------- the planner loop
class FakeK:
    """Six candidates of three runs; 1, 3, 5 are the base solution; making past `budget` ends the plan."""
    def __init__(self, budget=3):
        self.X = [1, 2, 3, 4, 5, 6, 7]
        self.P = {1: None, 2: 1, 3: None, 4: 3, 5: None, 6: 5, 7: 5}
        self.made, self.order, self.sol_b, self.budget = set(), [], [1, 3, 5], budget
        self.env = "ENV"
        self.state = "S"

    def make(self, c):
        if len(self.order) >= self.budget:
            raise Y.E.BudgetDone()
        self.order.append(c)
        self.made.add(c)

    def solve(self, det, hint):
        return list(self.order) + [1, 3], {"status": "RJ_COMMON_REPAIR", "legalized": 0}


class Loop(unittest.TestCase):
    def setUp(self):
        self.masters = []

        def master(k, tau, hint, det, pen, cap=None, det2=0.):
            self.masters.append(dict(tau=tau, hint=list(hint), det=det, pen=dict(pen), cap=cap, det2=det2,
                                     made=sorted(k.made)))
            unmade = sorted(pen)
            uy = unmade[:2] if len(self.masters) == 1 else []
            return [], uy, 3, "FEASIBLE", 7, dict(status1="FEASIBLE", runs1=3, used1=len(uy), status2=None,
                                                    used2=None)
        blocks = {2: (-0.25, 0.3), 4: (-1.0, 1.1), 6: (0.0, 0.0), 7: (-0.5, 0.4)}
        slack = np.ones((10, 3))
        static = np.zeros((10, 30))
        static[4, 5] = 1.
        static[6, 11] = .5
        self.env = types.SimpleNamespace(_slacks=lambda st: slack, _static=static)
        for target, name, new in ((P, "master", master), (G, "exp_block", lambda k, c, bp: blocks[c]),
                                  (G, "by_parent", lambda k, sol: tuple(sol))):
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)

    def k(self):
        k = FakeK()
        k.env = self.env
        return k

    def test_theta_zero_is_gen_om_x_call_for_call(self):
        kx, kp = self.k(), self.k()
        order_x, path_x = P.gen_om_x(kx, 3, .75, 100., .05, True, 30.)
        mx = copy.deepcopy(self.masters)
        self.masters.clear()
        order_p, path_p = Y.gen_om_p(kp, 3, .75, 100., .05, True, 30., (0., 0., 0., 0.))
        self.assertEqual(self.masters, mx)
        self.assertEqual(order_p, order_x)
        same = ("made", "left", "master", "used", "master_status", "status1", "runs1", "used1", "status2", "used2",
                "routed", "status", "clauses", "legalized")
        self.assertEqual([{k: x.get(k) for k in same} for x in path_p], [{k: x.get(k) for k in same} for x in path_x])
        self.assertEqual([x["unmade"] for x in path_p], [4, 2])
        self.assertEqual([x["clamped"] for x in path_p], [0, 0])

    def test_theta_moves_the_pen_by_the_standardised_features(self):
        kp = self.k()
        Y.gen_om_p(kp, 3, .75, 100., .05, True, 30., (0., 0., 0., 1.))
        pen = self.masters[0]["pen"]
        z = Y.standardise([0., 1., 0., 0.])
        self.assertEqual(pen, {2: 0.25 + z[0], 4: 1.0 + z[1], 6: max(Y.PEN_MIN, 0.0 + z[2]), 7: 0.5 + z[3]})
        self.assertEqual(self.masters[0]["cap"], 3)

    def test_a_price_under_the_floor_is_clamped_and_counted(self):
        path = []
        Y.gen_om_p(self.k(), 3, .75, 100., .05, True, 30., (0., 0., 0., 3.), path=path)
        pen = self.masters[0]["pen"]
        self.assertEqual(sorted(c for c, v in pen.items() if v == Y.PEN_MIN), [2, 6, 7])
        self.assertEqual(path[0]["clamped"], 3)

    def test_solve_is_hinted_with_the_best_solution_so_far_as_in_gen_om_x(self):
        def master(k, tau, hint, det, pen, cap=None, det2=0.):
            uy = sorted(pen)[:1 if k.made else 2]
            return [], uy, 3, "FEASIBLE", 7, dict(status1="FEASIBLE", runs1=3, used1=len(uy), status2=None,
                                                    used2=None)
        hints = {}
        for name, fn, extra in (("x", P.gen_om_x, ()), ("p", Y.gen_om_p, ((0., 0., 0., 0.),))):
            k = self.k()
            seen = hints.setdefault(name, [])

            def solve(det, hint, k=k, seen=seen):
                seen.append(list(hint))
                return list(k.order) + [1, 3], {"status": "RJ_COMMON_REPAIR", "legalized": 0}
            k.solve = solve
            with mock.patch.object(P, "master", master):
                fn(k, 3, .75, 100., .05, True, 30., *extra)
        self.assertEqual(hints["x"], [[1, 3, 5], [2, 4, 1, 3]])
        self.assertEqual(hints["p"], hints["x"])

    def test_the_path_is_kept_when_the_budget_ends_the_plan(self):
        kp = self.k()
        kp.budget = 1
        path = []
        with self.assertRaises(Y.E.BudgetDone):
            Y.gen_om_p(kp, 3, .75, 100., .05, True, 30., (0., 0., 0., 0.), path=path)
        self.assertEqual(len(path), 1)

    def test_an_uncapped_call_passes_no_cap(self):
        Y.gen_om_p(self.k(), 3, .75, 100., .05, False, 30., (0., 0., 0., 0.))
        self.assertIsNone(self.masters[0]["cap"])


class Wrapper(unittest.TestCase):
    def test_plan_run_runs_x100s_arguments_inside_the_learned_table_and_ends_on_the_budget(self):
        calls, inside = [], []

        class Known:
            def __init__(self, env, meta, qtab):
                self.state, self.args = "end", (env, meta, qtab)

        def gp(k, L_, tau, det, sdet, cap, det2, theta, path=None):
            calls.append((k.args, L_, tau, det, sdet, cap, det2, theta))
            inside.append(G.q_of is Y.L.q_learn)
            path.append("p")
            raise Y.E.BudgetDone()
        env = types.SimpleNamespace(budget=9)
        with mock.patch.object(Y.E, "Known", Known), mock.patch.object(Y, "gen_om_p", gp):
            st, path = Y.plan_run(env, "M", "Q", (1., 0., 0., 0.))
        self.assertEqual((st, path), ("end", ["p"]))
        self.assertEqual(calls, [((env, "M", "Q"), 9, C.TAU, 100., C.SDET, True, 30., (1., 0., 0., 0.))])
        self.assertEqual(inside, [True])
        self.assertIsNot(G.q_of, Y.L.q_learn)

    def test_cost_is_x100s_spec_cost(self):
        path = [dict(status2=None), dict(status2="FEASIBLE"), dict(status2=None, cost=7.)]
        self.assertEqual(Y.cost(path), 100. + 130. + 7.)
        self.assertEqual(Y.cost(path), sum(C.spec_cost(C.ARMS["X100"], x) for x in path))


if __name__ == "__main__":
    unittest.main()
