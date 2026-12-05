"""Round RF: full-alive policy gradients and bidirectional C-FILL guards."""
import sys
from pathlib import Path
import unittest
import frozen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import as_env as E
import test_as_env as T


class CapacityTests(unittest.TestCase):
    def instance(self):
        inst = T.synth(0, runs=3, per=1, p=0)
        p = inst.pool
        p["eps"] = 0.
        p["specs"] = {"S0": {"area": 4., "ds": "d", "limit": .5},
                      "S1": {"area": 2., "ds": "d", "limit": 1.}}
        for i, c in enumerate(p["cands"]):
            p["pairs"][i]["spec"] = "S0" if i == 0 else "S1"
            c["fill"] = {"own": [{"c": "t", "A": 10., "closed": False}], "mem": {"d": ["t"]}}
        return T.S.SparseInstance(p, {})

    def test_existing_stricter_candidate_blocks_new_candidate_that_itself_passes(self):
        inst = self.instance()
        self.assertTrue(inst.sur.fill_ok(1, [0])[0])
        game = E.Game(inst, capacity_mask=True)
        st = game.step(game.init(), 0)
        self.assertFalse(st.alive[1])
        self.assertFalse(st.alive[2])
        self.assertEqual(game.final(st), [0])

    def test_new_stricter_candidate_is_blocked_and_search_branches_are_independent(self):
        game = E.Game(self.instance(), capacity_mask=True)
        root = game.init()
        a = game.step(root, 1)
        b = game.step(root, 2)
        self.assertFalse(a.alive[0])
        self.assertTrue(a.alive[2])
        self.assertTrue(b.alive[1])
        self.assertTrue(root.alive.all())
        end = game.step(a, 2)
        self.assertEqual(game.final(end), [1, 2])
        self.assertEqual(end.n_alive, 0)

    def test_ratio_rounding_boundary_is_checked_even_if_static_fill_rows_omit_it(self):
        p = self.instance().pool
        for spec in p["specs"].values():
            spec.update(area=.1, limit=.1)
        for c in p["cands"]:
            c["fill"]["own"][0]["A"] = 3.
        inst = T.S.SparseInstance(p, {})
        self.assertEqual(inst.fill_rows, [])
        game = E.Game(inst, capacity_mask=True)
        st = game.step(game.step(game.init(), 0), 1)
        self.assertFalse(st.alive[2])

    def test_different_sampling_steps_and_own_tray_missing_from_self_membership(self):
        p = self.instance().pool
        p["specs"]["S1"]["ds"] = "e"
        for c in p["cands"]:
            c["fill"]["mem"]["e"] = []
        inst = T.S.SparseInstance(p, {})
        self.assertTrue(inst.sur.fill_ok(1, [0])[0])
        game = E.Game(inst, capacity_mask=True)
        self.assertFalse(game.step(game.init(), 0).alive[1])
        self.assertFalse(game.step(game.init(), 1).alive[0])

    def test_closed_initial_candidates_are_removed_and_empty_game_finishes(self):
        p = self.instance().pool
        for c in p["cands"]:
            c["fill"]["own"][0]["closed"] = True
        game = E.Game(T.S.SparseInstance(p, {}), capacity_mask=True)
        st = game.init()
        self.assertTrue(game.done(st))
        self.assertEqual(game.final(st), [])

    @frozen.needs("as1")
    def test_real_prefix_alive_set_matches_whole_set_recheck_and_degrees(self):
        inst = T.real("f1-n25-s0")
        game = E.Game(inst, capacity_mask=True)
        st = game.init()
        for _ in range(8):
            chosen = game.solution(st)
            structural = T.alive_by_hand(inst, game.g, st.chosen)
            for i in T.np.flatnonzero(structural):
                full = sorted(chosen + [int(game.g.ids[i])])
                ok = all(v[0] for v in inst.sur.recheck(full).values())
                self.assertEqual(bool(st.alive[i]), ok, (chosen, int(game.g.ids[i])))
            self.assertEqual(st.n_alive, int(st.alive.sum()))
            expected = [sum(st.alive[game.g.nbrs(i)]) for i in range(game.g.n)]
            T.np.testing.assert_array_equal(st.deg, expected)
            if game.done(st):
                break
            st = game.step(st, game.pick_h(st))


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import as_learn
        cls.L = as_learn
        cls.t = as_learn.torch

    def test_outside_alive_logit_has_gradient_but_dead_and_padding_do_not(self):
        t, L = self.t, self.L
        lg = t.tensor([[.5, -1., 4., 100.]], dtype=t.float64, requires_grad=True)
        acts = t.tensor([[0, 1, -1]])
        probs = t.tensor([[.75, .25, 0.]], dtype=t.float64)
        loss = L.alive_cross_entropy(lg, t.tensor([[True, True, True, False]]), acts, probs)
        expected = t.logsumexp(lg[0, :3], 0) - (.75 * lg[0, 0] + .25 * lg[0, 1])
        self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=12)
        loss.backward()
        self.assertGreater(float(lg.grad[0, 2]), .9)
        self.assertEqual(float(lg.grad[0, 3]), 0.)
        self.assertTrue(t.isfinite(lg.grad).all())
        t.testing.assert_close(lg.grad[0, :3], t.softmax(lg.detach()[0, :3], 0) - t.tensor([.75, .25, 0.], dtype=t.float64))
        shifted = L.alive_cross_entropy(lg.detach() + 1e8, t.tensor([[True, True, True, False]]), acts, probs)
        self.assertAlmostEqual(float(shifted), float(loss.detach()), places=12)

    def test_complete_teacher_support_equals_legacy_loss_and_gradient(self):
        t, L = self.t, self.L
        lg = t.tensor([[.4, -.3, 2.]], dtype=t.float64, requires_grad=True)
        probs = t.tensor([[.2, .3, .5]], dtype=t.float64)
        old = -(probs * t.log_softmax(lg, 1)).sum(1).mean()
        new = L.alive_cross_entropy(lg, t.ones_like(lg, dtype=t.bool), t.tensor([[0, 1, 2]]), probs)
        t.testing.assert_close(new, old, rtol=0, atol=0)
        t.testing.assert_close(t.autograd.grad(new, lg, retain_graph=True)[0], t.autograd.grad(old, lg)[0], rtol=0, atol=0)

    def test_full_dynamic_features_match_game_after_conflicts_and_run_removal(self):
        t, L = self.t, self.L
        game = E.Game(T.synth(17))
        g = game.g
        states = [game.init()]
        states.append(game.step(states[-1], game.pick_h(states[-1])))
        states.append(game.step(states[-1], game.pick_h(states[-1])))
        alive = t.from_numpy(T.np.stack([s.alive for s in states])).to(t.float64)
        indptr, indices = t.from_numpy(g.indptr), t.from_numpy(g.indices)
        gr = {"runk": t.from_numpy(g.runk), "nr": g.nr, "n": g.n,
              "raw_A": t.sparse_csr_tensor(indptr, indices, t.ones(len(indices), dtype=t.float64), size=(g.n, g.n))}
        dyn = L.full_dynamic(gr, alive).numpy()
        for row, st in enumerate(states):
            idx, expected, _ = game.dyn(st)
            T.np.testing.assert_allclose(dyn[row, idx], expected, rtol=0, atol=1e-14)

    def test_full_dynamic_features_follow_capacity_only_pruning(self):
        t, L = self.t, self.L
        game = E.Game(CapacityTests().instance(), capacity_mask=True)
        st = game.step(game.init(), 1)
        self.assertFalse(st.alive[0])
        self.assertTrue(st.alive[2])
        g = game.g
        gr = {"runk": t.from_numpy(g.runk), "nr": g.nr, "n": g.n,
              "raw_A": t.sparse_csr_tensor(t.from_numpy(g.indptr), t.from_numpy(g.indices),
                                            t.ones(len(g.indices), dtype=t.float64), size=(g.n, g.n))}
        actual = L.full_dynamic(gr, t.from_numpy(st.alive[None]).to(t.float64)).numpy()[0]
        idx, expected, _ = game.dyn(st)
        T.np.testing.assert_allclose(actual[idx], expected, rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
