"""RZ: the noise of a plan and of a finish (rl/gen_pnoise.py): the master's seed inside seeded() reaches both CP-SAT
solves of gen_omplan.master and nothing else changes, plan_run is gen_omcost.plan_run with that seed, and finish is
gen_env.Environment.finish with the seed of its solve as an argument."""
from collections import Counter
from pathlib import Path
import sys
import types
import unittest
from unittest import mock
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import gen_pnoise as Z
import test_n2_gen as T2
import test_rl_omplan as T3

C, E, G, P = Z.C, Z.E, Z.G, Z.P
toy = T2.toy


class Recorder:
    """cp_model.CpSolver whose solve() records the seed it was given."""
    def __init__(self):
        from ortools.sat.python import cp_model
        seeds = self.seeds = []

        class Rec(cp_model.CpSolver):
            def solve(self, m, *a, **kw):
                seeds.append(self.parameters.random_seed)
                return super().solve(m, *a, **kw)
        self.patch = mock.patch.object(cp_model, "CpSolver", Rec)


class Constants(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(Z.ARMS, ("X100", "X30E"))
        self.assertEqual(Z.BASE_SEED, 1)
        self.assertEqual(G.SEED, 1)
        self.assertEqual(C.ARMS["X100"], dict(det=100., cap=True, det2=30., rule=None))
        self.assertEqual(C.ARMS["X30E"], dict(det=30., cap=True, det2=30., rule="E"))

    def test_the_environment_solves_its_own_plan_steps(self):
        # the plan's k.solve is the environment's repair, not n2_gen's seeded solve: the master is the seed's only reader
        self.assertIsNot(E.Known.solve, G.Known.solve)
        self.assertTrue(issubclass(E.Known, G.Known))


class Seeded(unittest.TestCase):
    def test_the_seed_is_set_inside_and_restored_after(self):
        with Z.seeded(7):
            self.assertEqual(G.SEED, 7)
        self.assertEqual(G.SEED, 1)

    def test_the_seed_is_restored_after_an_error(self):
        with self.assertRaises(ValueError):
            with Z.seeded(4):
                raise ValueError()
        self.assertEqual(G.SEED, 1)

    def test_another_seed_before_a_plan_stops_and_is_left_alone(self):
        G.SEED = 3
        self.addCleanup(setattr, G, "SEED", 1)
        with self.assertRaises(RuntimeError):
            with Z.seeded(2):
                self.fail("ran inside a wrong seed")
        self.assertEqual(G.SEED, 3)

    def test_both_solves_of_the_master_get_the_seed(self):
        base, union, fails = T3.lopsided()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with toy(base, union, fails, n1_outputs=False, sol_b=[1, 2], b_star=1) as t:
                k = G.Known(G.Cell(t.cell))
                outs = {}
                for seed in (None, 1, 7):
                    r = Recorder()
                    with r.patch:
                        if seed is None:
                            outs[seed] = P.master(k, 0.75, [1, 2], 30.0, {3: 50.0}, det2=30.0)
                        else:
                            with Z.seeded(seed):
                                outs[seed] = P.master(k, 0.75, [1, 2], 30.0, {3: 50.0}, det2=30.0)
                    self.assertEqual(r.seeds, [1, 1] if seed in (None, 1) else [seed, seed], seed)
                    self.assertEqual(outs[seed][5]["status2"], "OPTIMAL", seed)
        self.assertEqual(outs[1], outs[None])

    def test_a_seeded_plan_is_reproducible_and_seed_1_is_the_unseeded_plan(self):
        for toy_seed in (16, 17):
            base, union, fails = T2.hard(toy_seed)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)

                def plan(seed):
                    path = []
                    if seed is None:
                        order, _ = P.gen_om_x(G.Known(c), 5, .75, 30., 5., cap=True, det2=30., path=path)
                    else:
                        with Z.seeded(seed):
                            order, _ = P.gen_om_x(G.Known(c), 5, .75, 30., 5., cap=True, det2=30., path=path)
                    return order, [(x["made"], x["used"], x["master"], x["status1"], x["status2"]) for x in path]
                ref = plan(None)
                self.assertTrue(ref[0], toy_seed)
                self.assertEqual(plan(1), ref, toy_seed)
                for seed in (2, 3):
                    self.assertEqual(plan(seed), plan(seed), (toy_seed, seed))


class PlanRun(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def fake(env, meta, qtab, arm):
            self.calls.append((env, meta, qtab, arm, G.SEED))
            if arm == "boom":
                raise ValueError()
            return "STATE", ["path"]
        p = mock.patch.object(C, "plan_run", fake)
        p.start()
        self.addCleanup(p.stop)

    def test_plan_run_is_gen_omcosts_inside_the_seed(self):
        for arm, seed in (("X100", 1), ("X100", 5), ("X30E", 9)):
            self.calls.clear()
            self.assertEqual(Z.plan_run("env", "meta", "q", arm, seed), ("STATE", ["path"]))
            self.assertEqual(self.calls, [("env", "meta", "q", arm, seed)])
            self.assertEqual(G.SEED, 1)

    def test_an_arm_outside_rz_stops_before_planning(self):
        for arm in ("X", "X30", "X30H", "base", "L/X100"):
            with self.assertRaises(KeyError):
                Z.plan_run("env", "meta", "q", arm, 2)
        self.assertEqual(self.calls, [])

    def test_the_seed_is_restored_when_the_plan_fails(self):
        with mock.patch.object(Z, "ARMS", Z.ARMS + ("boom",)):
            with self.assertRaises(ValueError):
                Z.plan_run("env", "meta", "q", "boom", 6)
        self.assertEqual(self.calls[0][4], 6)
        self.assertEqual(G.SEED, 1)

    def test_cost_is_the_arms_spec_cost(self):
        path = [dict(status2=None, det=30., cost=31.), dict(status2="FEASIBLE", det=100., cost=130.)]
        for arm in Z.ARMS:
            self.assertEqual(Z.cost(arm, path), sum(C.spec_cost(C.ARMS[arm], x) for x in path))
        self.assertEqual(Z.cost("X100", [dict(status2=None), dict(status2="FEASIBLE")]), 100. + 130.)
        self.assertEqual(Z.cost("X30E", [dict(status2=None), dict(status2="FEASIBLE")]), 30. + 60.)


# ---------------------------------------------------------------- finish
class St:
    def __init__(self, sol=(4, 9), attempted=(4, 9, 11)):
        self.attempted, self.accepted, self.refused, self.sol = tuple(attempted), tuple(attempted), (), tuple(sol)


def fake_env(final_det=300.):
    env = types.SimpleNamespace(final_det=final_det, work=Counter(), valid=[])
    env.public_pool = lambda st: ("pool", st.sol)
    env.rows = lambda st: ("rows", st.sol)
    env.visible = lambda st: ("vis", st.sol)
    env.assert_valid = lambda final: env.valid.append(final.sol)
    return env


class Finish(unittest.TestCase):
    def setUp(self):
        self.solves, self.result = [], None

        def sub_instance(pool, rows, vis):
            return ("inst", pool, rows, vis), {0: 4, 1: 9, 2: 11, 3: 2}, {4: 0, 9: 1, 11: 2, 2: 3}

        def solve(inst, **kw):
            self.solves.append((inst, kw))
            return self.result
        for name, new in (("sub_instance", sub_instance), ("solve", solve)):
            p = mock.patch.object(E.A, name, new)
            p.start()
            self.addCleanup(p.stop)

    def both(self, seed, result):
        """(the env's finish, finish at seed): each (state's solution, info without total_s, solve kwargs, valid)."""
        out = []
        for fn in (lambda env, st: E.Environment.finish(env, st), lambda env, st: Z.finish(env, st, seed)):
            self.result, self.solves = result, []
            env = fake_env()
            final, info = fn(env, St())
            self.assertTrue(final.stopped)
            self.assertEqual((final.attempted, final.accepted, final.refused), ((4, 9, 11), (4, 9, 11), ()))
            self.assertEqual(env.work, Counter(final_solve_calls=1, final_solve_s=info["total_s"]))
            out.append((final.sol, {k: v for k, v in info.items() if k != "total_s"}, self.solves, env.valid))
        return out

    def test_seed_1_is_the_environments_finish(self):
        env_out, z_out = self.both(1, ([0, 1, 2, 3], dict(status="FEASIBLE", routed=4, legalized=0)))
        self.assertEqual(z_out, env_out)
        self.assertEqual(z_out[0], (2, 4, 9, 11))
        self.assertEqual(z_out[2], [(("inst", ("pool", (4, 9)), ("rows", (4, 9)), ("vis", (4, 9))),
                                     dict(workers=1, seed=1, det=300., hint=[0, 1]))])
        self.assertEqual(z_out[3], [(2, 4, 9, 11)])

    def test_another_seed_reaches_the_solve_and_nothing_else(self):
        env_out, z_out = self.both(3, ([0, 1, 2], dict(status="FEASIBLE", routed=3, legalized=0)))
        self.assertEqual(z_out[2][0][1].pop("seed"), 3)
        self.assertEqual(env_out[2][0][1].pop("seed"), 1)
        self.assertEqual(z_out, env_out)

    def test_a_solution_no_larger_than_the_states_keeps_the_states(self):
        for sol in ([1, 0], [2, 3], [3]):                       # as large as the state's, or smaller
            env_out, z_out = self.both(2, (sol, dict(status="FEASIBLE", routed=len(sol), legalized=0)))
            self.assertEqual(z_out[0], (4, 9))
            self.assertEqual(z_out[0], env_out[0])

    def test_an_illegal_solve_stops(self):
        self.result = ([0, 1, 2], dict(status="FEASIBLE", routed=3, legalized=1))
        with self.assertRaises(RuntimeError):
            Z.finish(fake_env(), St(), 2)

    def test_the_det_is_the_environments(self):
        self.result = ([0, 1], dict(status="UNKNOWN", routed=0, legalized=0))
        Z.finish(fake_env(final_det=3.), St(), 5)
        self.assertEqual(self.solves[0][1]["det"], 3.)


if __name__ == "__main__":
    unittest.main()
