"""RN: the searched policy, the ES update, the matched-norm control and the decision table."""
from pathlib import Path
import sys
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import numpy as np
import gen_env as E
import gen_es as G
import rl_search as S


def obs_toy():
    x = np.zeros((5, len(E.FEATURES)), np.float32)
    x[:, 3] = [1, 0, 0, 1, 0]       # P
    x[:, 16] = [1, 1, 0, 0, 0]      # run_selected
    mask = np.array([True, True, True, True, False])
    return {"x": x, "mask": mask}


class PolicyTests(unittest.TestCase):
    def test_zero_theta_is_the_frozen_score_itself(self):
        obs = obs_toy()
        q = np.array([.5, .9, .1, .3, 5.], np.float32)
        self.assertIs(G.scores(obs, q, np.zeros(G.DIM)), q)
        self.assertEqual(G.act(obs, q, np.zeros(G.DIM)), E.select(obs, q))

    def test_correction_is_scaled_by_live_spread(self):
        obs = obs_toy()
        q = np.array([.5, .9, .1, .3, 5.], np.float32)
        theta = np.zeros(G.DIM)
        theta[G.LIVE.index(16)] = -1.
        s = np.std(np.asarray(q, np.float64)[obs["mask"]])
        want = np.asarray(q, np.float64) - s * obs["x"][:, 16]
        self.assertTrue(np.allclose(G.scores(obs, q, theta), want))
        # The masked slot 4 never wins, however large its score.
        self.assertEqual(G.act(obs, q, theta), int(np.argmax(np.where(obs["mask"], want, -np.inf))))
        theta[G.LIVE.index(3)] = 3.
        self.assertEqual(G.act(obs, q, theta), 3)

    def test_expand_and_live_features(self):
        theta = np.arange(1, G.DIM + 1, dtype=float)
        full = G.expand(theta)
        self.assertEqual(len(full), len(E.FEATURES))
        self.assertTrue(np.array_equal(full[list(G.LIVE)], theta))
        dead = sorted(set(range(len(E.FEATURES))) - set(G.LIVE))
        self.assertEqual(dead, [15, 18, 19, 23, 24, 28])
        self.assertTrue(np.all(full[dead] == 0))

    @frozen.needs("n1")
    def test_left_out_features_are_constant_on_live_slots_of_a_real_cell(self):
        env = S.env_of("f2-n100-s10")
        st = env.initial
        for _ in range(3):
            obs = env.observation(st)
            live = obs["x"][obs["mask"]]
            for j in sorted(set(range(len(E.FEATURES))) - set(G.LIVE)):
                self.assertEqual(float(live[:, j].min()), float(live[:, j].max()), E.FEATURES[j])
            st = env.step(st, E.select(obs, E.heuristic(obs)))
        varying = [j for j in G.LIVE if live[:, j].min() != live[:, j].max()]
        self.assertGreaterEqual(len(varying), 10)


class SearchTests(unittest.TestCase):
    def test_directions_are_seeded(self):
        a, b = G.directions(1, 0), G.directions(1, 0)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(a.shape, (G.PAIRS, G.DIM))
        self.assertFalse(np.array_equal(a, G.directions(2, 0)))
        self.assertFalse(np.array_equal(a, G.directions(1, 1)))

    def test_candidates_are_antithetic(self):
        c = np.linspace(-1, 1, G.DIM)
        eps = G.directions(3, 4)
        cand = G.candidates(c, eps)
        self.assertEqual(len(cand), 2 * G.PAIRS)
        self.assertTrue(np.allclose(cand[0], c + G.SIGMA * eps[0]))
        self.assertTrue(np.allclose(cand[1], c - G.SIGMA * eps[0]))
        self.assertTrue(np.allclose(cand.mean(0), c))

    def test_weights_and_ties(self):
        w = G.weights()
        self.assertAlmostEqual(float(w.sum()), 1.)
        self.assertTrue(np.all(np.diff(w) < 0))
        rw = G.rank_weights([5, 9, 1, 9, 3, 0, 2, 2, 7, 8])
        self.assertAlmostEqual(float(rw.sum()), 1.)
        self.assertEqual(rw[1], rw[3])                    # tied best share the first two weights
        self.assertAlmostEqual(rw[1], (w[0] + w[1]) / 2)
        self.assertEqual(rw[6], rw[7])                    # a tie that straddles nothing still shares
        self.assertEqual(rw[5], 0.)
        self.assertEqual(int((rw > 0).sum()), G.MU)
        c = np.linspace(0, 1, G.DIM)
        cand = G.candidates(c, G.directions(1, 0))
        self.assertTrue(np.allclose(G.recombine(cand, [4] * len(cand)), c))

    def test_recombination_climbs_a_linear_objective(self):
        rng = np.random.default_rng(0)
        d = rng.standard_normal(G.DIM)
        c = np.zeros(G.DIM)
        for g in range(6):
            cand = G.candidates(c, G.directions(1, g))
            c = G.recombine(cand, [float(x @ d) for x in cand])
        self.assertGreater(float(c @ d), 0.)

    def test_control_matches_the_norm_only(self):
        th = np.zeros(G.DIM)
        self.assertTrue(np.array_equal(G.control(1, th), np.zeros(G.DIM)))
        th[0] = 3.
        r = G.control(1, th)
        self.assertAlmostEqual(float(np.linalg.norm(r)), 3.)
        self.assertTrue(np.allclose(r, G.control(1, -th)))   # direction of theta is not used
        self.assertFalse(np.allclose(r, G.control(2, th)))

    def test_best_generation_prefers_the_earliest_tie(self):
        h = [dict(gen=0, center_train=10), dict(gen=1, center_train=12), dict(gen=2, center_train=12)]
        self.assertEqual(S.best_generation(h)["gen"], 1)

    def test_unique_arms(self):
        z = np.zeros(G.DIM)
        one = np.ones(G.DIM)
        alias = S.unique_arms({"U-s1": ("U-s1", z), "S-s1": ("U-s1", one), "B-s1": ("U-s1", one), "R-s1": ("U-s1", z),
                               "EI2": ("EI2", z)})
        self.assertEqual(alias, {"U-s1": "U-s1", "S-s1": "S-s1", "B-s1": "S-s1", "R-s1": "U-s1", "EI2": "EI2"})


class CellTests(unittest.TestCase):
    def test_cell_sets(self):
        self.assertEqual(len(S.TRAIN), 13)
        self.assertEqual(len(S.TEST), 12)
        self.assertFalse(set(S.TRAIN) & set(S.TEST))
        self.assertEqual(S.cell_dirs("f1-n100-s21")[1], ROOT / "build/n4/n1/f1-n100-s21")
        self.assertEqual(S.cell_dirs("f1-n100-s9")[0], ROOT / "build/m0b/f1-n100-s9")
        self.assertEqual(S.cell_dirs("f4-n250-s9")[1], ROOT / "build/n7/n1/f4-n250-s9")
        with self.assertRaises(ValueError):
            S.cell_dirs("f6-n100-s100")
        self.assertNotIn("OM-L", S.TRAIN_RIVALS)


def tables(s_train, s_dev, s_t100, u=(100, 50, 200), rival_t100=200, fast=(30, 20)):
    """Synthetic train/test tables: every seed of an arm gets the same values, spread over cells."""
    train = {c: {} for c in S.TRAIN}
    test = {c: {} for c in S.TEST}
    def put(tab, cells, prefix, total):
        for k in S.SEEDS:
            for i, c in enumerate(cells):
                tab[c][f"{prefix}-s{k}"] = total if i == 0 else 0
    for p, (tr, dv, tt) in {"U": u, "S": (s_train, s_dev, s_t100), "B": u, "R": u}.items():
        put(train, S.TRAIN, p, tr)
        put(test, S.DEV250, p, dv)
        put(test, S.T100, p, tt)
    for c in S.TEST:
        test[c]["EI2"] = 0
    base = [dict(cell=c, arm=a, routed=rival_t100 if i == 0 else 0) for i, c in enumerate(S.T100) for a in S.RIVALS]
    fastd = dict(zip(S.DEV250, (0, 0)))
    return train, test, base, fastd


class GateTests(unittest.TestCase):
    def test_decision_rows(self):
        cases = [((101, 60, 210), "no-train"), ((102, 51, 201), "overfit"), ((102, 52, 201), "dev-only"),
                 ((102, 51, 202), "t100-only"), ((102, 52, 202), "not-strong"), ((102, 52, 203), "pass")]
        for (tr, dv, tt), row in cases:
            train, test, base, fast = tables(tr, dv, tt, rival_t100=201)
            g = S.gate(train, test, base, fast)
            self.assertEqual(g["decision"], row, (tr, dv, tt))
            self.assertEqual(g["development_pass"], row == "pass")

    def test_g3_needs_the_strongest_rival_and_fast_cells(self):
        train, test, base, fast = tables(102, 52, 203, rival_t100=201)
        base.append(dict(cell=S.T100[1], arm="OM-L", routed=1))   # OM-L becomes the strongest (202)
        g = S.gate(train, test, base, fast)
        self.assertEqual(g["strongest_rival"], "OM-L")
        self.assertFalse(g["checks"]["G3_above_rivals"])
        train, test, base, fast = tables(102, 52, 203, rival_t100=201)
        fast[S.DEV250[0]] = 53                                   # a DEV cell above S
        self.assertFalse(S.gate(train, test, base, fast)["checks"]["G3_above_rivals"])

    def test_g4_every_seed(self):
        train, test, base, fast = tables(102, 52, 203, rival_t100=201)
        test[S.DEV250[0]]["S-s3"] = 49      # one seed below U's mean (50); the mean is still +2 or more
        for k in (1, 2, 4):
            test[S.DEV250[0]][f"S-s{k}"] = 53
        g = S.gate(train, test, base, fast)
        self.assertTrue(g["checks"]["G1_dev_above_U"])
        self.assertFalse(g["checks"]["G4_every_seed_above_U_mean"])
        self.assertEqual(g["decision"], "not-strong")


if __name__ == "__main__":
    unittest.main()
