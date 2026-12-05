"""SC: the public fill estimate (rl/gen_pfill.py). The registry; Source's rules (a made candidate's data is the pool's;
with no truth an unmade slot's data is its parent's, a made candidate of B, read from the planner's public pool; with
a truth the u1 data of a slot it has and the estimate of one it lacks; it counts its reads); on toys gen_ptight.build
with a Source holding the whole truth is gen_ptight's f (the same model) and with no truth it is f with each slot's
data its parent's (the same model as a truth of the parents' data); the estimate is exact where the child holds its
parent's trays and misses a load where it does not; plan_run's dispatch and errors. On a real 250-run cell: every
unmade slot with a parent has a made parent of B, the estimate reads its public data (the slot's own entry is a stub),
the control reads the truth where it has the slot and the estimate where it does not, and build() with the control is
gen_ptight's with that merged truth.
Standard library, ortools.
  python tests/test_gen_pfill.py"""
import contextlib
from collections import defaultdict
from pathlib import Path
import sys
import types
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import gen_pfill as PF
import test_gen_ptight as TP
import test_n2_gen as T2

W, P, E, G, L = PF.W, PF.P, PF.E, PF.G, PF.L
c_, pools, toy = T2.c_, T2.pools, T2.toy
digest, made_toy, truth_of, full_tray = TP.digest, TP.made_toy, TP.truth_of, TP.full_tray


def moved_tray():
    """full_tray with the child of d (3) on tray 1 alone: in truth a, b and 3 route the three runs; d's data (the
    estimate of 3) is on tray 0."""
    cands = [c_(0, 0, 0, 0, 0, trays=(0,), A_=500.0), c_(1, 1, 0, 0, 0, trays=(0,), A_=500.0),
             c_(2, 2, 0, 0, 0, trays=(0,), A_=500.0), c_(3, 2, 0, 0, 1, trays=(1,), A_=500.0)]
    base, union = pools(cands, 3)
    return base, union, {}


def parents_truth(c, k, ids):
    """A gen_ptight.Truth whose data of each of ids is its parent's (the estimate written as a truth)."""
    pub = k._cell.union["cands"]
    return W.Truth({i: pub[k.P[i]] for i in ids}, c.adj, c.run_of)


def built(k, hint, pen, cap, truth, fill=True):
    m, every, y, price, stats = W.build(k, W.TAU, hint, pen, cap, truth=truth, fill=fill)
    return digest(m), sorted(every), sorted(y), price, stats


class Registry(unittest.TestCase):
    def test_the_planners_are_x100_with_f_from_the_estimate_or_the_u1_data(self):
        self.assertEqual(PF.PLANNERS, {"X100": ("", None), "X100h": ("h", None), "X100fe": ("f", "est"),
                                       "X100hfe": ("hf", "est"), "X100hf": ("hf", "u1"), "X100f": ("f", "u1")})
        self.assertEqual(PF.PUBLIC, ("X100", "X100h", "X100fe", "X100hfe"))
        self.assertEqual((PF.TAU, PF.SDET, PF.X100), (W.TAU, W.SDET, W.X100))
        for p, (tight, src) in PF.PLANNERS.items():
            self.assertNotIn("p", tight, p)                      # Source has no failing pairs
            self.assertEqual(src is None, "f" not in tight, p)   # f's data has a source, and only f's
        self.assertEqual({p: PF.PLANNERS[p][0] for p in ("X100", "X100h", "X100hf")},
                         {p: W.PLANNERS[p] for p in ("X100", "X100h", "X100hf")})


class SourceRules(unittest.TestCase):
    def test_an_unmade_slot_reads_its_parents_public_data_without_a_truth(self):
        n = 0
        for seed in (50, 51, 52):
            with made_toy(seed) as (c, k, unmade, pen):
                src = PF.Source(k)
                pub = k._cell.union["cands"]
                for x in unmade:
                    self.assertIs(src.data(x), pub[k.P[x]])
                    self.assertIn(k.P[x], k.made)
                    self.assertEqual(k.K[k.P[x]], 0)
                self.assertEqual(src.n["est"], len(unmade))
                n += len(unmade)
        self.assertGreater(n, 0)

    def test_with_a_truth_a_slot_it_has_reads_the_truth_and_one_it_lacks_the_estimate(self):
        with made_toy(53) as (c, k, unmade, pen):
            self.assertGreaterEqual(len(unmade), 4)
            full = truth_of(c)
            src = PF.Source(k, full)
            for x in unmade:
                self.assertIs(src.data(x), full._cands[x])
            self.assertEqual((dict(src.n), dict(full.n)), ({}, {"data": len(unmade)}))
            half = W.Truth({x: full._cands[x] for x in unmade[::2]}, c.adj, c.run_of)
            src = PF.Source(k, half)
            pub = k._cell.union["cands"]
            for i, x in enumerate(unmade):
                self.assertIs(src.data(x), full._cands[x] if i % 2 == 0 else pub[k.P[x]])
            self.assertEqual((src.n["est"], half.n["data"]), (len(unmade) // 2, (len(unmade) + 1) // 2))

    def test_a_made_candidate_and_a_slot_without_a_made_parent_of_b_raise(self):
        with made_toy(54) as (c, k, unmade, pen):
            for tr in (None, truth_of(c)):
                src = PF.Source(k, tr)
                for x in sorted(k.made)[:3]:
                    with self.assertRaises(RuntimeError):
                        src.data(x)                              # a made candidate's data is the pool's
                self.assertEqual(dict(src.n), {})
                if tr is not None:
                    self.assertEqual(dict(tr.n), {})
        pub = [{"id": i} for i in range(10)]
        # slot 3's parent is unmade and not B, 4's is made but not B, 5 is a B slot of its own, 6 has no parent; 7's
        # is B's 0; 8's is B's 9, which is not made; 9 is a B slot of its own that is not made
        k = types.SimpleNamespace(P=[0, 1, 2, 4, 1, 5, None, 0, 9, 9], K=[0, 1, 0, 1, 1, 0, 1, 1, 1, 0],
                                  made={0, 1, 2}, _cell=types.SimpleNamespace(union={"cands": pub}))
        src = PF.Source(k)
        for x in (0, 1, 2, 3, 4, 5, 6, 8, 9):
            with self.assertRaises(RuntimeError):
                src.data(x)
        for x in (0, 2):                                         # a made B slot is its own parent: no estimate of it
            with self.assertRaises(RuntimeError):
                src.estimate(x)
        self.assertIs(src.data(7), pub[0])
        self.assertEqual(dict(src.n), {"est": 1})
        tr = W.Truth({3: {"id": 30}}, {}, [0] * 10)
        src = PF.Source(k, tr)
        self.assertEqual(src.data(3), {"id": 30})                # the truth first: no estimate is needed
        with self.assertRaises(RuntimeError):
            src.data(4)
        self.assertEqual((dict(src.n), dict(tr.n)), ({}, {"data": 1}))


class Build(unittest.TestCase):
    def test_a_source_with_the_whole_truth_is_gen_ptights_f(self):
        for seed in (40, 41, 42, 43):
            with made_toy(seed, p_fail=0.35) as (c, k, unmade, pen):
                hint = sorted(k.made)[:3]
                for cap in (None, 2):
                    tr, tr2 = truth_of(c), truth_of(c)
                    src = PF.Source(k, tr2)
                    self.assertEqual(built(k, hint, pen, cap, src), built(k, hint, pen, cap, tr), (seed, cap))
                    self.assertEqual((dict(tr2.n), dict(src.n)), (dict(tr.n), {}))
                    self.assertEqual(tr.n["data"], 2 * len(unmade))

    def test_a_source_without_a_truth_is_f_with_each_slots_data_its_parents(self):
        differs = 0
        for seed in (40, 41, 42, 43):
            with made_toy(seed, p_fail=0.35) as (c, k, unmade, pen):
                hint = sorted(k.made)[:3]
                for cap in (None, 2):
                    est = parents_truth(c, k, unmade)
                    src = PF.Source(k)
                    got = built(k, hint, pen, cap, src)
                    self.assertEqual(got, built(k, hint, pen, cap, est), (seed, cap))
                    self.assertEqual((dict(src.n), est.n["data"]), ({"est": 2 * len(unmade)}, 2 * len(unmade)))
                    differs += got[0] != built(k, hint, pen, cap, truth_of(c))[0]
        self.assertGreater(differs, 0)                           # the estimate is not the truth on these toys

    def test_without_f_the_source_is_not_read(self):
        with made_toy(45) as (c, k, unmade, pen):
            src = PF.Source(k)
            self.assertEqual(built(k, [], pen, None, src, fill=False), built(k, [], pen, None, None, fill=False))
            self.assertEqual(dict(src.n), {})


class Estimate(unittest.TestCase):
    def test_the_estimate_is_exact_where_the_child_holds_its_parents_trays(self):
        base, union, fails = full_tray()
        with toy(base, union, fails, n1_outputs=False, sol_b=[0, 1], b_star=1) as t:
            c = G.Cell(t.cell)
            k = G.Known(c)
            self.assertEqual(c.P[3], 2)
            want = W.master(k, W.TAU, [0, 1], 30., {}, truth=truth_of(c), fill=True)
            src = PF.Source(k)
            got = W.master(k, W.TAU, [0, 1], 30., {}, truth=src, fill=True)
            self.assertEqual((got[1], got[2], got[3]), ([], 2, "OPTIMAL"))
            self.assertEqual(got[:4], want[:4])
            self.assertEqual(dict(src.n), {"est": 2})

    def test_the_estimate_misses_a_child_on_another_tray(self):
        base, union, fails = moved_tray()
        with toy(base, union, fails, n1_outputs=False, sol_b=[0, 1], b_star=1) as t:
            c = G.Cell(t.cell)
            k = G.Known(c)
            self.assertEqual(c.P[3], 2)
            none = P.master(k, W.TAU, [0, 1], 30., {})
            true = W.master(k, W.TAU, [0, 1], 30., {}, truth=truth_of(c), fill=True)
            ctrl = W.master(k, W.TAU, [0, 1], 30., {}, truth=PF.Source(k, truth_of(c)), fill=True)
            est = W.master(k, W.TAU, [0, 1], 30., {}, truth=PF.Source(k), fill=True)
            self.assertEqual((none[1], none[2]), ([3], 3))            # no f: 3's load is not seen
            self.assertEqual((true[1], true[2], true[3]), ([3], 3, "OPTIMAL"))
            self.assertEqual(ctrl[:4], true[:4])
            self.assertEqual((est[1], est[2], est[3]), ([], 2, "OPTIMAL"))   # d's tray: 3 cannot join a and b


class PlanRun(unittest.TestCase):
    def setUp(self):
        self.calls, self.inside, self.learned_at = [], [], []
        self.was = (W.E.Known, W.plan_run, W.gen_om_t, W.L.learned)

        @contextlib.contextmanager
        def learned():                                       # n4_learn.learned: OM-L's q_of inside the block
            self.inside.append(True)
            try:
                yield
            finally:
                self.inside.append(False)

        def known(env, meta, qtab):
            k = G.Known(self.cell)
            k.X = list(k.X)                                  # gen_env.Known's own copies
            k.extras_of = defaultdict(list, {r: list(v) for r, v in k.extras_of.items()})
            k.state = ("state", qtab)
            self.k = k
            return k

        def plan(env, meta, qtab, planner, drop=(), truth=None):
            self.calls.append(("w", planner, tuple(drop), truth))
            return ("w-state", qtab), [{"made": 0}]

        def om_t(k, L_, tau, det, sdet, cap, det2, tight, truth=None, path=None):
            self.calls.append(("t", L_, tau, det, sdet, cap, det2, tight, truth, list(k.X)))
            self.learned_at.append(self.inside[-1:] == [True])
            truth.data(next(c for c in k.X if c not in k.made and k.P[c] is not None))
            path.append({"made": 1})
            raise E.BudgetDone()

        W.E.Known, W.plan_run, W.gen_om_t, W.L.learned = known, plan, om_t, learned

    def tearDown(self):
        W.E.Known, W.plan_run, W.gen_om_t, W.L.learned = self.was

    def test_dispatch_drop_the_source_and_the_end_of_budget(self):
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            self.cell = G.Cell(t.cell)
            env = types.SimpleNamespace(budget=5)
            for planner in ("X100", "X100h"):
                self.assertEqual(PF.plan_run(env, "M", "Q", planner, (7,)), (("w-state", "Q"), [{"made": 0}], {}))
            self.assertEqual(self.calls, [("w", "X100", (7,), None), ("w", "X100h", (7,), None)])
            drop = [self.cell.X[0], self.cell.X[3], 10 ** 6]
            truth = truth_of(self.cell)
            for i, (planner, tr) in enumerate((("X100fe", None), ("X100hfe", None), ("X100hf", truth),
                                               ("X100f", truth))):
                st, path, est = PF.plan_run(env, "M", "Q", planner, drop if i == 0 else (), tr)
                call = self.calls[2 + i]
                self.assertEqual(call[:8], ("t", 5, W.TAU, 100., W.SDET, True, 30., PF.PLANNERS[planner][0]))
                self.assertIsInstance(call[8], PF.Source)
                self.assertIs(call[8].k, self.k)
                self.assertIs(call[8].truth, tr)
                self.assertEqual((st, path), (("state", "Q"), [{"made": 1}]))
                self.assertEqual(est, {} if tr is not None else {"est": 1})
                if i == 0:
                    self.assertNotIn(drop[0], call[9])
                    self.assertNotIn(drop[1], call[9])
                    self.assertNotIn(drop[1], self.k.extras_of[self.k.run_of[drop[1]]])
                else:
                    self.assertIn(drop[0], call[9])
            self.assertEqual(truth.n["data"], 2)
            self.assertEqual(self.learned_at, [True] * 4)            # every planner with f reads OM-L's q_of
            self.assertEqual(self.inside, [True, False] * 4)

    def test_the_truth_goes_to_the_u1_planners_only(self):
        for planner in ("X100hf", "X100f"):
            with self.assertRaises(RuntimeError):
                PF.plan_run(None, None, None, planner)
        for planner in ("X100fe", "X100hfe"):
            with self.assertRaises(RuntimeError):
                PF.plan_run(None, None, None, planner, (), object())
        for planner in ("X100hfp", "X100p", "X100e"):
            with self.assertRaises(KeyError):
                PF.plan_run(None, None, None, planner)
        self.assertEqual(self.calls, [])


class RealCell(unittest.TestCase):
    @frozen.needs("n7")
    def test_the_estimate_reads_a_made_parent_of_b_on_a_250_run_cell(self):
        import gen_oracle as O
        import rl_omplan as RT
        import rl_search as RS
        cell, rt = "f2-n250-s9", ROOT / "build/rt-omplan-1120"    # RT's L table of RU's 250-run cell (SB's smoke)
        env = RS.env_of(cell)
        meta = E.D.N3.Meta(env.dc)
        qtab = RT.read_q(rt / "q" / f"{cell}.npz", RS.read(rt / "q.json")[cell]["sha256"])
        k = E.Known(env, meta, qtab)                                # table L: the slots with no u1 candidate stay
        tr = W.Truth.of_env(env)
        gone = set(O.absent(env))
        unmade = [c for c in k.X if c not in k.made and k.P[c] is not None]
        pub = k._cell.union["cands"]
        est = PF.Source(k)
        for c in unmade:
            self.assertNotIn("fill", pub[c])                      # the slot's own entry is a stub
            self.assertIs(est.data(c), pub[k.P[c]])
            self.assertIn("fill", pub[k.P[c]])
        self.assertEqual(dict(est.n), {"est": len(unmade)})
        ctl = PF.Source(k, tr)
        for c in unmade:
            self.assertIs(ctl.data(c), tr._cands[c] if c in tr.uid else pub[k.P[c]])
        n_gone = sum(c in gone for c in unmade)
        self.assertGreater(n_gone, 0)
        self.assertEqual((ctl.n["est"], tr.n["data"]), (n_gone, len(unmade) - n_gone))
        self.assertEqual({c for c in unmade if c not in tr.uid}, {c for c in unmade if c in gone})
        merged = W.Truth({c: (tr._cands[c] if c in tr.uid else pub[k.P[c]]) for c in unmade}, tr._adj, tr.run_of)
        sol = list(k.state.sol)
        pen = {c: 0.5 for c in unmade}
        with L.learned():
            want = built(k, sol, pen, 50, merged)
            got = built(k, sol, pen, 50, PF.Source(k, W.Truth.of_env(env)))
        self.assertEqual(got, want)
        self.assertGreater(want[4]["fill_rows"], 0)


if __name__ == "__main__":
    unittest.main()
