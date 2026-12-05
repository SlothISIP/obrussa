"""Round RH: diverse proposals, paid first visits, and rollout-verified teacher labels."""
import sys
import unittest
import frozen
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_as_env as T
import as_gen
import as_teacher


class TeacherTests(unittest.TestCase):
    def test_verified_choice_rejects_a_misleading_teacher_and_keeps_ties(self):
        self.assertEqual(as_teacher.verified_choice(7, {7: [1, 2, 3], 1: [4, 5]}), 7)
        self.assertEqual(as_teacher.verified_choice(7, {7: [1, 2, 3], 1: [4, 5, 6]}), 7)
        self.assertEqual(as_teacher.verified_choice(7, {7: [1, 2, 3], 1: [4, 5, 6, 8]}), 1)
        with self.assertRaises(ValueError):
            as_teacher.verified_choice(7, {1: [4]})

    @frozen.needs("as1")
    def test_paired_states_produce_legal_completion_labels_and_consistent_tensors(self):
        inst = T.real("f1-n25-s0")
        weights = T.E.load_weights(str(Path(T.REPO) / "build/as2/EB/r0/w.json"))
        graph, data, meta = as_teacher.collect(inst, weights, max_states=2, sims=96)
        self.assertEqual(meta["states"], 2)
        for a, b in zip(data["policy"], data["diverse"]):
            T.np.testing.assert_array_equal(a["alive"], b["alive"])
            T.np.testing.assert_array_equal(a["glob"], b["glob"])
            for d in (a, b):
                self.assertEqual(d["probs"].sum(), 1)
                self.assertEqual(d["q"], d["z"])
                self.assertGreaterEqual(d["z"], meta["baseline_routed"] / graph.nr)
                alive = T.np.unpackbits(d["alive"])[:graph.n].astype(bool)
                self.assertTrue(alive[d["acts"]].all())
        for row in meta["records"]:
            self.assertTrue(set(row["prefix"] + [row["selected"]]) <= set(row["selected_solution"]))
            self.assertTrue(inst.evaluate(row["selected_solution"])["valid"])
            self.assertEqual(row["routed"], len(row["selected_solution"]))
            self.assertEqual(row["work"]["sims"], 96)

    def test_diverse_root_keeps_top8_and_visits_all_proposals_inside_budget(self):
        game = T.E.Game(T.synth(4, runs=12, per=10, p=.02), capacity_mask=True)
        state = game.init()
        pol = T.E.NetNP(T.rand_weights(3, .05))
        ctx = pol.prep(game)
        baseline = T.E.Search(game, pol, ctx, 96, K=8, teacher=True).run(state)
        search = T.E.Search(game, pol, ctx, 96, K=8, teacher=True, proposal="diverse", visit_once=True)
        root = search.run(state)
        acts = [k.act for k in root.kids]
        self.assertTrue({k.act for k in baseline.kids} <= set(acts))
        self.assertGreater(len(acts), 8)
        self.assertLessEqual(len(acts), 80)
        self.assertEqual(len(acts), len(set(acts)))
        self.assertTrue(all(k.N >= 1 for k in root.kids))
        self.assertEqual(sum(k.N for k in root.kids), 96)
        self.assertEqual(search.work["sims"], 96)
        for j, child in enumerate(root.kids):
            self.assertTrue(state.alive[child.act])
            self.assertEqual(child.act, root.idx[root.order[j]])
        T.np.testing.assert_array_equal(root.D[root.order], game.dyn(state)[1][root.order])

    def test_holes_small_support_and_padding_keep_candidate_mapping(self):
        game = T.E.Game(T.synth(13, runs=4, per=3, p=.1), capacity_mask=True)
        state = game.step(game.init(), 1)
        pol = T.E.NetNP(T.rand_weights(5, .05)); ctx = pol.prep(game)
        root = T.E.Search(game, pol, ctx, 96, K=8, teacher=True, proposal="diverse", visit_once=True).run(state)
        acts = T.np.array([k.act for k in root.kids])
        self.assertEqual(set(acts), set(T.np.flatnonzero(state.alive)))
        sample = {"alive": T.np.packbits(state.alive), "acts": acts, "probs": T.np.array([k.N / 96 for k in root.kids]),
                  "dyn": root.D[root.order], "glob": root.G, "z": .5, "q": .5}
        saved = as_gen.pack([sample], game.g.n, 80)
        self.assertTrue((saved["acts"][0, len(acts):] == -1).all())
        self.assertTrue((saved["probs"][0, len(acts):] == 0).all())
        self.assertTrue((saved["dyn"][0, len(acts):] == 0).all())

    def test_insufficient_visit_budget_is_refused_and_legacy_defaults_are_identical(self):
        game = T.E.Game(T.synth(2, runs=12, per=10, p=.01))
        pol = T.E.NetNP(T.rand_weights(2, .05)); ctx = pol.prep(game)
        with self.assertRaises(ValueError):
            T.E.Search(game, pol, ctx, 4, teacher=True, proposal="diverse", visit_once=True).run(game.init())
        a = T.E.Search(game, pol, ctx, 16).run(game.init())
        b = T.E.Search(game, pol, ctx, 16, proposal="policy", visit_once=False).run(game.init())
        self.assertEqual([(c.act, c.N, c.W) for c in a.kids], [(c.act, c.N, c.W) for c in b.kids])


if __name__ == "__main__":
    unittest.main()
