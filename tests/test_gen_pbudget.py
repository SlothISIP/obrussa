"""SF: the planners under the line (rl/gen_pbudget.py). The registry (the six arms, the line, their charges); on toys
gen_om_b under a line that never binds is gen_omplan.gen_om_x (gen_ptight.gen_om_t with f on an estimate source) with
its costs, spent and clauses added; a master starts only when its largest charge fits in what is left (X30's second
stage counted before it runs, a stuck plan charged its first stage); the three stops; plan_run's dispatch (the source
with f only, gen_env.BudgetDone as the attempts' stop).
Standard library, ortools.
  python tests/test_gen_pbudget.py"""
import contextlib
import math
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import gen_omcost as C
import gen_pbudget as B
import test_n2_gen as T2

PF, W, P, E, G, L = B.PF, B.W, B.P, B.E, B.G, B.L
toy = T2.toy
INF = float("inf")
SECONDS = ("master_s", "build_s")
MINE = ("det", "cost", "spent", "model_clauses")
PLAIN = ("S30", "X30", "S70", "C70")
WITH_F = ("S70fe", "C70fe")


def strip(path, drop=SECONDS + MINE):
    return [{k: v for k, v in x.items() if k not in drop} for x in path]


class Cut:
    """gen_omplan.master with its plan cut to keep(i, uy) at the i-th call; a cut to nothing is a stuck plan (its
    second stage did not run, as gen_omplan.master records one that used no unmade candidate)."""

    def __init__(self, keep):
        self.keep, self.calls, self.orig = keep, [], P.master

    def __call__(self, k, tau, hint, det, pen, cap=None, det2=0.):
        self.calls.append(dict(made=len(k.order), det=det, cap=cap, det2=det2, hint=list(hint)))
        ux, uy, val, st, clauses, info = self.orig(k, tau, hint, det, pen, cap, det2)
        uy = list(self.keep(len(self.calls) - 1, uy))
        if not uy:
            info = dict(info, used1=0, runs1=len(ux), status2=None, used2=None)
        return ux, uy, len(ux) + len(uy), st, clauses, info

    def __enter__(self):
        P.master = self
        return self

    def __exit__(self, *a):
        P.master = self.orig


def one_each(i, uy):
    return uy[:1]


def checked(test, path, spec):
    """The costs, spent and clauses gen_om_b adds to a path."""
    test.assertEqual([x["det"] for x in path], [spec["det"]] * len(path))
    test.assertEqual([x["cost"] for x in path], [C.cost(spec["det"], spec["det2"], x) for x in path])
    test.assertEqual([x["spent"] for x in path], [sum(y["cost"] for y in path[:i + 1]) for i in range(len(path))])
    for x in path:
        if "clauses" in x:
            test.assertEqual(x["clauses"], x["model_clauses"])


class Registry(unittest.TestCase):
    def test_the_six_arms_the_line_and_their_charges(self):
        self.assertEqual(B.ARMS, {"S30": dict(det=30., cap=False, det2=0., f=False),
                                  "X30": dict(det=30., cap=True, det2=30., f=False),
                                  "S70": dict(det=70., cap=False, det2=0., f=False),
                                  "C70": dict(det=70., cap=True, det2=0., f=False),
                                  "S70fe": dict(det=70., cap=False, det2=0., f=True),
                                  "C70fe": dict(det=70., cap=True, det2=0., f=True)})
        self.assertEqual(B.LINE, 70.)
        self.assertEqual(B.LINE, math.ceil(1040 / 3 / 5))          # X100's det on RV500, a fifth a cell
        self.assertEqual(B.STOPS, ("no-new", "line", "attempts"))
        self.assertEqual({a: B.charge(s) for a, s in B.ARMS.items()},
                         {"S30": 30., "X30": 60., "S70": 70., "C70": 70., "S70fe": 70., "C70fe": 70.})
        self.assertTrue(all(B.charge(s) <= B.LINE for s in B.ARMS.values()))
        self.assertEqual({k: B.ARMS["S30"][k] for k in ("det", "cap", "det2")}, P.PLANNERS["base"])
        self.assertEqual({k: B.ARMS["X30"][k] for k in ("det", "cap", "det2")},
                         {k: C.ARMS["X30"][k] for k in ("det", "cap", "det2")})
        self.assertEqual(C.ARMS["X100"]["cap"], B.ARMS["C70"]["cap"])
        self.assertEqual((B.TAU, B.SDET), (P.TAU, P.SDET))
        self.assertEqual(B.cost([dict(cost=30.), dict(cost=60.)]), 90.)


class Unbound(unittest.TestCase):
    def test_a_line_that_never_binds_is_gen_om_x(self):
        many = stuck = 0
        for seed in (16, 17):
            base, union, fails = T2.hard(seed)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                for arm in PLAIN:
                    s = B.ARMS[arm]
                    o1, p1 = P.gen_om_x(G.Known(c), 8, B.TAU, s["det"], B.SDET, s["cap"], s["det2"])
                    o2, p2, stop = B.gen_om_b(G.Known(c), 8, B.TAU, s, B.SDET, INF)
                    self.assertEqual(o2, o1, (seed, arm))
                    self.assertEqual(strip(p2), strip(p1), (seed, arm))
                    checked(self, p2, s)
                    self.assertEqual(stop, "no-new" if p2[-1]["used"] == 0 else "attempts", (seed, arm))
                    self.assertTrue(all("hint_n" not in x for x in p2))
                    many += len(p2) > 1
                    stuck += p2[0]["used"] == 0
        self.assertGreater(many, 0)

    def test_with_f_a_line_that_never_binds_is_gen_om_t_on_the_estimate(self):
        many = 0
        for seed in (16, 17):
            base, union, fails = T2.hard(seed)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                for arm in WITH_F:
                    s = B.ARMS[arm]
                    for det in (s["det"], 30.):
                        sd = dict(s, det=det)
                        k1, k2 = G.Known(c), G.Known(c)
                        s1, s2 = PF.Source(k1), PF.Source(k2)
                        o1, p1 = W.gen_om_t(k1, 8, B.TAU, det, B.SDET, s["cap"], s["det2"], "f", s1)
                        o2, p2, stop = B.gen_om_b(k2, 8, B.TAU, sd, B.SDET, INF, s2)
                        self.assertEqual(o2, o1, (seed, arm, det))
                        self.assertEqual(strip(p2), strip(p1), (seed, arm, det))
                        self.assertEqual(dict(s2.n), dict(s1.n))
                        self.assertGreater(s2.n["est"], 0)
                        self.assertEqual([x["hint_n"] for x in p2], [x["hint_n"] for x in p1])
                        checked(self, p2, sd)
                        many += len(p2) > 1
        self.assertGreater(many, 0)

    def test_with_f_the_master_gets_the_specs_second_stage(self):
        """No arm with f has det2; gen_om_b still hands det2 to the master on the estimate, as gen_om_t does."""
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            sd = dict(B.ARMS["C70fe"], det=30., det2=30.)
            k1, k2 = G.Known(c), G.Known(c)
            s1, s2 = PF.Source(k1), PF.Source(k2)
            o1, p1 = W.gen_om_t(k1, 8, B.TAU, 30., B.SDET, True, 30., "f", s1)
            o2, p2, stop = B.gen_om_b(k2, 8, B.TAU, sd, B.SDET, INF, s2)
            self.assertEqual(o2, o1)
            self.assertEqual(strip(p2), strip(p1))
            self.assertTrue(any(x["status2"] is not None for x in p2))
            checked(self, p2, sd)

    def test_f_reads_the_source_and_only_f(self):
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            k = G.Known(c)
            with self.assertRaises(RuntimeError):
                B.gen_om_b(k, 8, B.TAU, B.ARMS["C70fe"], B.SDET, INF, None)
            with self.assertRaises(RuntimeError):
                B.gen_om_b(k, 8, B.TAU, B.ARMS["C70"], B.SDET, INF, PF.Source(k))
            self.assertEqual(k.order, [])


class Line(unittest.TestCase):
    def runs(self, arm, line, keep=one_each, L_=8, seed=16):
        base, union, fails = T2.hard(seed)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            with Cut(keep) as f:
                o, p, stop = B.gen_om_b(G.Known(c), L_, B.TAU, B.ARMS[arm], B.SDET, line)
            return o, p, stop, f.calls

    def test_a_master_starts_only_when_its_largest_charge_fits(self):
        o_all, p_all, stop_all, _ = self.runs("S30", INF)
        self.assertGreaterEqual(len(p_all), 4)
        self.assertEqual([x["used"] for x in p_all[:4]], [1, 1, 1, 1])
        for line, n in ((29., 0), (30., 1), (59., 1), (60., 2), (89., 2), (90., 3), (120., 4)):
            o, p, stop, calls = self.runs("S30", line)
            self.assertEqual((len(p), len(calls), stop), (n, n, "line"), line)
            self.assertEqual(strip(p, SECONDS), strip(p_all[:n], SECONDS), line)
            self.assertEqual(o, o_all[:n], line)
            self.assertEqual(B.cost(p), 30. * n)
            self.assertLessEqual(B.cost(p), line)

    def test_x30_pays_its_second_stage_and_the_line_counts_it_before_the_master(self):
        _, p_all, _, _ = self.runs("X30", INF)
        self.assertGreaterEqual(len(p_all), 3)
        self.assertEqual([x["cost"] for x in p_all[:2]], [60., 60.])      # a plan that used some ran det2
        for line, n in ((59., 0), (60., 1), (119., 1), (120., 2), (179., 2)):
            o, p, stop, calls = self.runs("X30", line)
            self.assertEqual((len(p), len(calls), stop), (n, n, "line"), line)
            self.assertEqual(B.cost(p), 60. * n)

    def test_a_stuck_first_plan_stops_and_pays_its_first_stage(self):
        for arm, line in (("X30", 60.), ("C70", 70.), ("S30", 70.)):
            o, p, stop, calls = self.runs(arm, line, keep=lambda i, uy: [])
            self.assertEqual((o, len(p), stop), ([], 1, "no-new"), arm)
            self.assertEqual(p[0]["cost"], B.ARMS[arm]["det"])
            self.assertEqual(p[0]["used"], 0)
            self.assertIn("routed", p[0])
            self.assertNotIn("clauses", p[0])
            self.assertGreater(p[0]["model_clauses"], 0)

    def test_the_attempts_end_the_plan(self):
        o, p, stop, calls = self.runs("S30", INF, L_=2)
        self.assertEqual((len(o), len(p), stop), (2, 2, "attempts"))
        o, p, stop, calls = self.runs("S30", 30., L_=1)
        self.assertEqual((len(o), len(p), stop), (1, 1, "attempts"))   # the attempts before the line

    def test_the_cap_is_the_attempts_left(self):
        o, p, stop, calls = self.runs("C70", INF, keep=lambda i, uy: uy, L_=3)
        self.assertEqual([x["cap"] for x in calls], [3 - x["made"] for x in calls])
        self.assertTrue(all(x["used"] <= x["left"] for x in p))
        o, p, stop, calls = self.runs("S70", INF, keep=lambda i, uy: uy, L_=3)
        self.assertEqual([x["cap"] for x in calls], [None] * len(calls))


class PlanRun(unittest.TestCase):
    def setUp(self):
        self.calls, self.inside = [], []
        self.was = (B.E.Known, B.L.learned, B.gen_om_b)

        @contextlib.contextmanager
        def learned():
            self.inside.append(True)
            try:
                yield
            finally:
                self.inside.append(False)

        def known(env, meta, qtab):
            return types.SimpleNamespace(state=("state", meta, qtab), env=env)

        def om_b(k, L_, tau, spec, sdet, line, src, path):
            self.calls.append((L_, tau, spec, sdet, line, src))
            self.assertEqual(self.inside, [True])
            path.append({"made": 0})
            if src is not None:
                self.assertIs(src.k, k)
                self.assertIsNone(src.truth)
                src.n["est"] += 3
            if self.end:
                raise E.BudgetDone()
            return [], path, "line"

        B.E.Known, B.L.learned, B.gen_om_b = known, learned, om_b

    def tearDown(self):
        B.E.Known, B.L.learned, B.gen_om_b = self.was

    def test_dispatch_the_source_and_the_attempts(self):
        env = types.SimpleNamespace(budget=5)
        for arm in B.ARMS:
            for end in (False, True):
                self.calls, self.inside, self.end = [], [], end
                st, path, reads, stop = B.plan_run(env, "M", "Q", arm)
                self.assertEqual(st, ("state", "M", "Q"))
                self.assertEqual(path, [{"made": 0}])
                self.assertEqual(stop, "attempts" if end else "line")
                self.assertEqual(self.inside, [True, False])
                (L_, tau, spec, sdet, line, src), = self.calls
                self.assertEqual((L_, tau, spec, sdet, line), (5, B.TAU, B.ARMS[arm], B.SDET, B.LINE))
                self.assertEqual(src is not None, B.ARMS[arm]["f"], arm)
                self.assertEqual(reads, {"est": 3} if B.ARMS[arm]["f"] else {})
        self.calls, self.inside, self.end = [], [], False
        B.plan_run(env, "M", "Q", "C70", line=12.)
        self.assertEqual(self.calls[0][4], 12.)
        with self.assertRaises(KeyError):
            B.plan_run(env, "M", "Q", "X100")


if __name__ == "__main__":
    unittest.main()
