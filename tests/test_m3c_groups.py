"""M-3c tests (docs/orders/m3c-learning-order.md sections 4.3 and 4.6): the group collection of scripts/m3c_groups.py and the proxy gain of
rl/ls2_eval.py. No kernel, no file under build/ (synthetic instances), no torch.
  python tests/test_m3c_groups.py
`scripts/m3c_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import os
import random
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.environ.get("M3_RL") or os.path.join(REPO, "rl")
SCRIPTS = os.environ.get("M3_SCRIPTS") or os.path.join(REPO, "scripts")
os.environ.setdefault("M3_RL", RL)
os.environ.setdefault("M3_SCRIPTS", SCRIPTS)
os.environ.setdefault("M0B_RL", RL)
os.environ.setdefault("M0B_SCRIPTS", SCRIPTS)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, RL)
sys.path.insert(0, os.path.join(REPO, "tests"))
import numpy as np  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import ls2_eval as EV  # noqa: E402
import ls2_model as M2  # noqa: E402
import m3c_groups as G  # noqa: E402
from test_assign_lns import sparse  # noqa: E402

SAMPLE = {3: 3.0, 6: 3.0, 9: 6.0}
KW = dict(seeds=[21, 22], iters=9, group=5, k=8, n_draw=4, sample=SAMPLE)


def make(seed=801, n_run=36):
    return sparse(random.Random(seed), n_run, 4, p_fail=0.35)


class Collect(unittest.TestCase):
    def test_the_arrays_have_the_shapes_the_weights_and_the_order_of_the_states(self):
        inst = make()
        arr, meta, finals = G.collect_arrays(inst, **KW)
        S = 2 * len(SAMPLE)
        self.assertEqual(arr["t"].tolist(), [3, 6, 9, 3, 6, 9])
        self.assertEqual(arr["seed"].tolist(), [21] * 3 + [22] * 3)
        self.assertEqual(arr["w"].tolist(), [3.0, 3.0, 6.0] * 2)
        self.assertEqual(arr["Xagg"].shape, (S, len(inst.runs), M2.IN_DIM))
        self.assertEqual(arr["idx"].shape, (S, 5, 8))
        self.assertEqual(arr["hand"].shape, (S, 5, 9))
        self.assertEqual(arr["gain"].shape, (S, 5))
        self.assertEqual(str(arr["Xagg"].dtype), "float64")
        self.assertTrue((arr["gain"] >= 0).all())
        self.assertTrue((arr["routed"] >= 1).all())
        self.assertEqual(meta["sample_t"], [3, 6, 9])
        self.assertEqual(sorted(finals), [21, 22])
        for s in range(S):                                         # every neighbourhood of a state: k distinct runs
            for g in range(5):
                self.assertEqual(len(set(arr["idx"][s, g].tolist())), 8)

    def test_the_sub_solver_limits_are_the_registered_ones(self):
        self.assertEqual((G.SUB_DET, G.SUB_WALL), (2.0, 20.0))

    def test_the_default_sample_is_four_hundred_iterations_of_weight_per_seed(self):
        self.assertEqual(len(EV.SAMPLE_T), 40)
        self.assertEqual(sum(EV.WEIGHT.values()), 400)
        self.assertEqual(sum(1 for t in EV.SAMPLE_T if t <= 100), 25)
        self.assertEqual(EV.SAMPLE_T[0], 4)
        self.assertEqual(EV.SAMPLE_T[24], 100)
        self.assertEqual(EV.SAMPLE_T[25], 120)
        self.assertEqual(EV.SAMPLE_T[-1], 400)

    def test_the_trajectory_is_the_one_of_an_unobserved_b2_run(self):
        inst = make(802)
        arr, meta, finals = G.collect_arrays(inst, **KW)
        for seed in KW["seeds"]:
            sol, _ = L2.lns2(inst, float("inf"), KW["k"], KW["n_draw"], L2.Cover(inst), seed, max_iters=KW["iters"])
            self.assertEqual(finals[seed], sorted(sol))

    def test_a_collection_is_a_function_of_the_cell_and_the_seeds(self):
        inst = make(803)
        a, _, _ = G.collect_arrays(inst, **KW)
        b, _, _ = G.collect_arrays(inst, **KW)
        for k in a:
            self.assertTrue(np.array_equal(a[k], b[k]), k)
        c, _, _ = G.collect_arrays(inst, **dict(KW, seeds=[23, 24]))
        self.assertFalse(np.array_equal(a["idx"], c["idx"]))

    def test_the_gain_of_a_neighbourhood_is_its_exact_sub_solve(self):
        inst = make(804)
        arr, meta, _ = G.collect_arrays(inst, **KW)
        prep = L.prepare(inst)
        runs = list(inst.runs)
        seen = {}

        def cb(d, seed):
            t = d["it"] + 1
            if t in SAMPLE:
                seen[(seed, t)] = list(d["cur"])
        for seed in KW["seeds"]:
            L2.lns2(inst, float("inf"), KW["k"], KW["n_draw"], L2.Cover(inst), seed, max_iters=KW["iters"], on_iter=lambda d, s=seed: cb(d, s))
        pos = 0
        for s in range(len(arr["t"])):
            seed, t = int(arr["seed"][s]), int(arr["t"][s])
            cur = seen[(seed, t)]
            self.assertEqual(int(arr["routed"][s]), len(cur))
            rng = random.Random(seed * 7919 + t)                    # the registered sampler: B2's draws, a stream of their own
            for j in range(KW["group"]):
                free = {runs[i] for i in arr["idx"][s, j]}
                self.assertEqual(free, L.neighbourhood(inst, cur, "rand", KW["k"], rng, t), (s, j))
                new, name, ncand, det, cut = L2.fast_subsolve(inst, prep, cur, free, G.SUB_DET, G.SUB_WALL, seed * 1000003 + t * 64 + j)
                self.assertEqual(int(arr["gain"][s, j]), len(new) - len(cur), (s, j))
                pos += arr["gain"][s, j] > 0
        self.assertGreater(pos, 0)                                  # the alignment of gains and neighbourhoods is exercised on a hit

    def test_a_stopped_sub_solve_is_excluded_not_a_zero(self):
        inst = make(805)
        real = L2.fast_subsolve
        calls = [0]

        def fake(inst_, prep, cur, free, det, wall, seed):
            calls[0] += 1
            out = real(inst_, prep, cur, free, det, wall, seed)
            return (out[0], out[1], out[2], out[3], True) if calls[0] % 3 == 0 else out
        L2.fast_subsolve = fake
        try:
            arr, _, _ = G.collect_arrays(inst, **dict(KW, seeds=[21]))
        finally:
            L2.fast_subsolve = real
        flat = arr["gain"].reshape(-1)
        self.assertGreater(int((flat < 0).sum()), 0)
        self.assertTrue(set(np.unique(flat).tolist()) >= {-1})
        self.assertEqual(int((EV.counts({"gain": arr["gain"], "t": arr["t"]}))["excluded"]), int((flat < 0).sum()))

    def test_a_group_file_round_trips(self):
        inst = make(806)
        arr, meta, _ = G.collect_arrays(inst, **dict(KW, seeds=[21]))
        meta.update({"root": "build/x", "cell": "f1-n36-s1"})
        with tempfile.TemporaryDirectory() as td:
            p = G.group_path(td, "build/x", "f1-n36-s1")
            self.assertTrue(p.endswith("x.f1-n36-s1.npz"))
            EV.save(p, arr, meta)
            back, meta2 = EV.load(p)
            self.assertEqual(meta2, meta)
            for k in arr:
                self.assertTrue(np.array_equal(back[k], arr[k]), k)
                self.assertEqual(str(back[k].dtype), str(arr[k].dtype), k)


class Eval(unittest.TestCase):
    def test_top1_averages_ties_and_leaves_the_excluded_out(self):
        g = np.array([0, 2, 0, 1, -1], dtype=np.int16)
        self.assertEqual(EV.top1(g, np.array([1.0, 3.0, 3.0, 2.0, 9.0])), 1.0)           # the tie (2 and 0) averages to 1; the excluded 9.0 is not a candidate
        self.assertEqual(EV.top1(g, np.array([1.0, 2.0, 3.0, 4.0, 0.0])), 1.0)
        self.assertEqual(EV.top1(g, np.zeros(5)), 0.75)                                  # all tied: the mean of the included
        self.assertIsNone(EV.top1(np.array([-1, -1]), np.array([1.0, 2.0])))
        self.assertEqual(EV.top1_hit(g, np.array([1.0, 3.0, 3.0, 2.0, 9.0])), 0.5)
        self.assertEqual(EV.oracle(g), 2.0)
        self.assertEqual(EV.mean_gain(g), 0.75)

    def test_the_cell_value_is_the_weighted_mean_over_the_states_that_have_a_value(self):
        self.assertAlmostEqual(EV.weighted([1.0, None, 3.0], [4, 100, 20]), (4 * 1.0 + 20 * 3.0) / 24)
        self.assertIsNone(EV.weighted([None], [4]))
        data = {"gain": np.array([[0, 2], [1, 1], [-1, -1]], dtype=np.int16), "w": np.array([4.0, 20.0, 99.0], dtype=np.float32)}
        sc = np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
        self.assertAlmostEqual(EV.cell_pg(data, sc), (4 * 2.0 + 20 * 1.0) / 24)
        self.assertAlmostEqual(EV.cell_pg_oracle(data), (4 * 2.0 + 20 * 1.0) / 24)
        self.assertAlmostEqual(EV.cell_pg_random(data), (4 * 1.0 + 20 * 1.0) / 24)

    def test_the_scorer_views_of_a_cell_match_the_online_scorers(self):
        inst = make(811, n_run=40)
        arr, meta, _ = G.collect_arrays(inst, **dict(KW, seeds=[21]))
        rng = np.random.default_rng(5)
        d = 16
        t = {k: (rng.standard_normal(s) * 0.4).astype(np.float32) for k, s in M2.l2_shapes(d).items()}
        model = M2.L2Model(t, d, 1)
        h = M2.H2Model({"mean": np.zeros(9, np.float32), "std": np.ones(9, np.float32), "w": rng.standard_normal(9).astype(np.float32)})
        sl = EV.scores_l2(model, arr)
        sh = EV.scores_h2(h, arr)
        sv = EV.scores_cov(arr)
        self.assertEqual(sl.shape, arr["gain"].shape)
        self.assertTrue(np.array_equal(sv, arr["hand"][:, :, 0].astype(np.float64)))
        # the online scorer on the state the first stored row came from
        seen = {}
        L2.lns2(inst, float("inf"), KW["k"], KW["n_draw"], L2.Cover(inst), 21, max_iters=KW["iters"], on_iter=lambda d_: seen.__setitem__(d_["it"] + 1, list(d_["cur"])))
        runs = list(inst.runs)
        for s in range(len(arr["t"])):
            cur = seen[int(arr["t"][s])]
            frees = [{runs[i] for i in arr["idx"][s, g]} for g in range(arr["idx"].shape[1])]
            on = M2.Ls2Scorer(inst, model)
            on.rebuild(cur)
            self.assertTrue(np.allclose(on.score_many(frees), sl[s], atol=1e-9), s)
            oh = M2.Ls2Scorer(inst, hmodel=h)
            oh.rebuild(cur)
            self.assertTrue(np.allclose(oh.score_many(frees), sh[s], atol=1e-9), s)

    def test_counts_split_the_bands_at_a_hundred_iterations(self):
        gain = np.array([[0, 1], [2, -1], [0, 0], [1, 1]], dtype=np.int16)
        t = np.array([4, 100, 120, 400], dtype=np.int16)
        c = EV.counts({"gain": gain, "t": t})
        self.assertEqual(c["A"], {"states": 2, "draws": 3, "positives": 2, "states_with_positive": 2})
        self.assertEqual(c["B"], {"states": 2, "draws": 4, "positives": 2, "states_with_positive": 1})
        self.assertEqual((c["excluded"], c["total"]), (1, 8))


if __name__ == "__main__":
    unittest.main(verbosity=1)
