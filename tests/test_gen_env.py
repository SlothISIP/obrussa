import copy
import inspect
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import numpy as np
import gen_env as E
import gen_search as S
import test_n6_demand as T


class GenerationTests(unittest.TestCase):
    def test_t4_preserves_the_round_robin_prefix_when_first_run_stays_unrouted(self):
        state = SimpleNamespace(sol=(), attempted=())
        env = SimpleNamespace(initial=state, budget=2, terminal=lambda st: len(st.attempted) >= 2)
        k = SimpleNamespace(state=state, runs=[0, 1], run_of=[0, 0, 1, 1],
                            extras_of={0: [0, 1], 1: [2, 3]}, order=[], made=set(), X=[0, 1, 2, 3],
                            K=[E.A.P] * 4, _cell=SimpleNamespace(adj={}, parent={}))
        def make(c):
            k.order.append(c)
            k.made.add(c)
            state.attempted += (c,)
        k.make = make
        with patch.object(E, "Known", return_value=k):
            final = E.baseline(env, "T4", None)
        self.assertEqual(final.attempted, (0, 2))

    def test_optimized_capacity_nonempty_asymmetric_rows_and_replacement(self):
        def cand(r, own, mem):
            return dict(pair=r, fill=dict(own=[dict(c=own, A=10., closed=False)], mem=mem))
        pool = dict(pairs=[dict(spec=s) for s in ("a", "b", "c")], eps=0., specs={
            "a": dict(area=4., ds="A", limit=.8), "b": dict(area=2., ds="B", limit=.5),
            "c": dict(area=3., ds="A", limit=.9)})
        data = {0: cand(0, "T", {"A": [], "B": ["T"]}),
                1: cand(0, "U", {"A": ["U"], "B": ["U"]}),
                2: cand(1, "T", {"A": ["T"], "B": []}),
                3: cand(2, "T", {"A": ["T"], "B": ["T"]})}
        e = E.Environment.__new__(E.Environment)
        e.dc = SimpleNamespace(n=4, runs=[0, 1, 2], run_of=[0, 0, 1, 2], union=pool)
        e.run_of = np.asarray(e.dc.run_of)
        e.base_set = frozenset(data)
        e._data, e._resource_cache, e._resource_ids = data, {}, {}
        for selected in ((), (0,), (1,), (2,), (0, 2), (1, 2), (0, 3), (1, 3)):
            state = E.State((), (), (), selected)
            actual = e._slacks(state)
            for c in data:
                np.testing.assert_allclose(actual[c], E.resource_slack(pool, data, c, selected), atol=1e-6)

    def env(self, t):
        dc = E.D.DemandCell(t.cell, "real", E.D.U1Backend(t.cell, t.ud), base_dir=t.bd)
        return E.Environment(t.cell, dc=dc)

    def test_hidden_changes_and_sibling_cache_do_not_change_observation(self):
        made, _ = T.incomplete(1)
        with T.toy(made, bk_drop=2) as t:
            e = self.env(t)
            before = e.observation(e.initial)
            a = next(c for c in e.slots if e.dc.keys[c] in e.backend.at)
            child = e.step(e.initial, a)
            self.assertIn(a, child.attempted)
            e.backend.at.pop(e.dc.keys[a])
            for key in ("x", "run", "adj", "mask"):
                np.testing.assert_array_equal(before[key], e.observation(e.initial)[key])
            self.assertNotIn("segs", e.public_pool(e.initial)["cands"][a])

    def test_failures_consume_budget_and_repeated_action_is_rejected(self):
        made, drop = T.incomplete(2)
        with T.toy(made, bk_drop=2) as t:
            e = self.env(t)
            a = next(c for c in e.slots if e.dc.keys[c] in drop)
            after = e.step(e.initial, a)
            self.assertEqual(after.refused, (a,))
            self.assertEqual(after.sol, e.initial.sol)
            self.assertFalse(e.observation(after)["mask"][a])
            with self.assertRaises(ValueError):
                e.step(after, a)
            e.budget = 1
            with self.assertRaises(ValueError):
                e.step(after, next(c for c in e.slots if c != a))

    def test_resource_features_agree_with_exact_reference(self):
        with T.toy(T.T3.geo_cell(1), bk_drop=1) as t:
            e = self.env(t)
            slack = e._slacks(e.initial)
            for c in e.base:
                np.testing.assert_allclose(slack[c], E.resource_slack(e.dc.union, e._data, c, e.initial.sol), atol=1e-6)

    def test_capacity_witness_is_distinguishable(self):
        # RI's same alive-set/selected-count T-versus-U witness.
        from types import SimpleNamespace
        def cand(run, tray):
            return dict(pair=run, fill=dict(mem={"d": [tray]}, own=[dict(c=tray, A=10., closed=False)]))
        pool = dict(pairs=[dict(spec="s")] * 3, specs={"s": dict(ds="d", area=4., limit=1.)}, eps=0.)
        data = {0: cand(0, "T"), 1: cand(0, "U"), 2: cand(1, "T"), 3: cand(2, "T")}
        a, b = (E.resource_slack(pool, data, 2, (x,))[0] for x in (0, 1))
        self.assertAlmostEqual(a, .2)
        self.assertAlmostEqual(b, .6)
        self.assertNotEqual(a, b)

    def test_known_views_and_solver_states_are_independent(self):
        with T.toy(T.T3.geo_cell(1), bk_drop=2) as t:
            e = self.env(t)
            meta = E.D.N3.Meta(e.dc)
            a, b = E.Known(e, meta, None), E.Known(e, meta, None)
            act = next(c for c in e.slots if e.dc.keys[c] in e.backend.at)
            a.make(act)
            self.assertNotEqual(a.order, b.order)
            self.assertEqual(b.made, set(e.base))
            self.assertNotIn("segs", b._cell.union["cands"][act])
            self.assertNotIn("segs", e.dc.union["cands"][act])
            e.assert_valid(a.state)

    def test_zero_conflict_generation_is_valid(self):
        with T.toy(T.T3.geo_cell(1), bk_drop=2) as t:
            e = self.env(t)
            e.backend.fail = {}
            e.backend.adj = E.A.adjacency({})
            e._base_fail = {}
            e._base_adj = E.A.adjacency({})
            a = next(c for c in e.slots if e.dc.keys[c] in e.backend.at)
            after = e.step(e.initial, a)
            e.assert_valid(after)
            self.assertGreaterEqual(len(after.sol), len(e.initial.sol))

    def test_search_is_paid_deterministic_and_branch_local(self):
        with T.toy(T.T3.geo_cell(1), bk_drop=2) as t:
            e = self.env(t)
            before = e.observation(e.initial)
            a = S.search(e, e.initial, sims=6, depth=2)
            b = S.search(e, e.initial, sims=6, depth=2)
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[-1], b[-1])
            self.assertEqual(sum(a[-1]["visits"]), 6)
            self.assertGreater(e.work["attempts"], 0)
            np.testing.assert_array_equal(before["x"], e.observation(e.initial)["x"])

    def test_all_baselines_obey_attempt_cap_and_handle_refusal(self):
        made, _ = T.incomplete(1, frac=.75)
        with T.toy(made, bk_drop=2) as t:
            for arm in ("T4", "PF-G", "CG-G", "OM-G"):
                e = self.env(t)
                e.budget = 2
                state = E.baseline(e, arm, E.D.N3.Meta(e.dc))
                self.assertLessEqual(len(state.attempted), 2, arm)
                self.assertEqual(len(set(state.attempted)), len(state.attempted))
                e.assert_valid(state)


if __name__ == "__main__":
    unittest.main()
