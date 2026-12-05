"""Tests of scripts/m3e_rank.py (the third learning attempt of docs/orders/m3e-potential-order.md section 5.6): the move groups, the conditional
logit, the map from a ranking to a potential, the run with its adoption and confirmation rules, and the data generator on a toy instance."""
import json
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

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
import m3d_run as R  # noqa: E402
import m3e_pot as P  # noqa: E402
import m3e_pot2 as P2  # noqa: E402
import m3e_rank as K  # noqa: E402
import m3e_train2 as T2  # noqa: E402
from test_m3e_run import toy  # noqa: E402

BETA = np.array([-0.8, 0.0, 0.3, -0.5, -1.0, 0.0, -0.4, 0.2])
SCALES = np.array([30.0, 5.0, 1.0, 1.0, 70.0, 2.0, 1e4, 3.0])
OFFSET = np.array([20.0, 4.0, 0.5, 0.2, 40.0, 1.0, 5e3, 1.0])


def synth_groups(rs, cell, n, beta=BETA):
    """n groups whose final pick is drawn from the softmax of the standardised features under beta."""
    out = []
    for _ in range(n):
        m = int(rs.randint(3, 8))
        X = rs.randn(m, 8) * SCALES + OFFSET
        s = ((X - OFFSET) / SCALES) @ beta
        p = np.exp(s - s.max())
        p /= p.sum()
        out.append((cell, X, int(rs.choice(m, p=p))))
    return out


def rows_of(groups):
    """The (rows, final) of the file gen_one writes, for groups of the shape move_groups returns: run g, candidates g * 100 + j, the current pick g * 100 + 99."""
    rows, final = [], {}
    for g, (_, X, y) in enumerate(groups):
        for j, f in enumerate(X):
            rows.append([0, 0, g, g * 100 + j, list(map(float, f)), 0])
        rows.append([0, 0, g, g * 100 + 99, [0.0] * 8, 1])
        final[str(g)] = g * 100 + y
    return rows, final


class Groups(unittest.TestCase):
    def test_only_the_runs_that_moved_to_one_of_two_other_candidates_are_groups(self):
        f = lambda v: [float(v)] * 8                                                          # noqa: E731
        rows = [
            [0, 0, 1, 10, f(1), 1], [0, 0, 1, 11, f(2), 0], [0, 0, 1, 12, f(3), 0],              # moved to 12: a group, y = 1
            [0, 0, 2, 20, f(4), 1], [0, 0, 2, 21, f(5), 0], [0, 0, 2, 22, f(6), 0],              # stayed on 20
            [0, 0, 3, 30, f(7), 1], [0, 0, 3, 31, f(8), 0], [0, 0, 3, 32, f(9), 0],              # no final pick (unrouted at the end)
            [0, 0, 4, 40, f(1), 1], [0, 0, 4, 41, f(2), 0], [0, 0, 4, 42, f(3), 0],              # the final pick is not a candidate here
            [0, 0, 5, 50, f(1), 1], [0, 0, 5, 51, f(2), 0],                                      # moved, but only one other candidate
            [0, 0, 6, 60, f(1), 0], [0, 0, 6, 61, f(5), 0], [0, 0, 6, 62, f(6), 0],              # unrouted now, routed at the end: all three are others
            [1, 2, 1, 10, f(1), 1], [1, 2, 1, 11, f(2), 0], [1, 2, 1, 12, f(3), 0],              # the same run in another state: its own group
        ]
        final = {"1": 12, "2": 20, "4": 49, "5": 51, "6": 62}
        got = K.move_groups(rows, final, "cell")
        self.assertEqual([(g[0], g[2]) for g in got], [("cell", 1), ("cell", 2), ("cell", 1)])
        self.assertEqual(got[0][1].tolist(), [f(2), f(3)])                                    # the current pick is not a candidate of the group
        self.assertEqual(got[1][1].tolist(), [f(1), f(5), f(6)])
        self.assertEqual(got[2][1].tolist(), [f(2), f(3)])

    def test_the_groups_of_a_directory_are_named_by_their_cell(self):
        rs = np.random.RandomState(1)
        with tempfile.TemporaryDirectory() as tmp:
            for root, cell in (("build/a", "c1"), ("build/b", "c1")):
                rows, final = rows_of(synth_groups(rs, "x", 5))
                with open(os.path.join(tmp, "gen-%s-%s-s1.json" % (root.replace("/", "_"), cell)), "w") as f:
                    json.dump({"root": root, "cell": cell, "seed": 1, "final_n": 5, "final": final, "rows": rows}, f)
            with open(os.path.join(tmp, "other.json"), "w") as f:
                f.write("not a gen file")
            got = K.load_groups(tmp)
        self.assertEqual(sorted({g[0] for g in got}), ["build_a/c1", "build_b/c1"])
        self.assertEqual(len(got), 10)


class Model(unittest.TestCase):
    def test_the_gradient_is_the_gradient_of_the_value(self):
        rs = np.random.RandomState(2)
        groups = synth_groups(rs, "c", 12)
        mu, sd = K.standardiser(groups)
        beta = rs.randn(8) * 0.3
        val, grad = K.nll(beta, groups, mu, sd, l2=0.05)
        for j in range(8):
            e = np.zeros(8)
            e[j] = 1e-6
            num = (K.nll(beta + e, groups, mu, sd, 0.05)[0] - K.nll(beta - e, groups, mu, sd, 0.05)[0]) / 2e-6
            self.assertAlmostEqual(float(grad[j]), float(num), places=5)

    def test_the_value_is_the_mean_log_loss_of_the_final_picks(self):
        X = np.array([[0.0] * 8, [1.0] * 8])
        mu, sd = np.zeros(8), np.ones(8)
        beta = np.zeros(8)
        beta[0] = 1.0
        val, _ = K.nll(beta, [("c", X, 1)], mu, sd, l2=0.0)
        self.assertAlmostEqual(val, float(np.log(1 + np.exp(-1.0))), places=9)
        val, _ = K.nll(beta, [("c", X, 1)], mu, sd, l2=0.5)
        self.assertAlmostEqual(val, float(np.log(1 + np.exp(-1.0))) + 0.5, places=9)

    def test_the_fit_recovers_the_ranking_it_was_drawn_from(self):
        groups = synth_groups(np.random.RandomState(3), "c", 4000)
        m = K.fit_logit(groups, l2=1e-4)
        self.assertEqual(m["n_groups"], 4000)
        for got, want in zip(m["beta"], BETA):
            self.assertAlmostEqual(got, want, delta=0.12)
        self.assertGreater(K.top1(m, groups), 0.45)
        self.assertEqual(m["mu"], [float(x) for x in np.concatenate([g[1] for g in groups]).mean(0)])

    def test_a_stronger_penalty_shrinks_the_weights(self):
        groups = synth_groups(np.random.RandomState(4), "c", 600)
        small = np.linalg.norm(K.fit_logit(groups, l2=1e-4)["beta"])
        big = np.linalg.norm(K.fit_logit(groups, l2=1.0)["beta"])
        self.assertLess(big, 0.5 * small)
        default = K.fit_logit(groups)                                                         # the registered penalty is the default
        self.assertEqual(default["beta"], K.fit_logit(groups, l2=K.L2_PENALTY)["beta"])
        self.assertNotEqual(default["beta"], K.fit_logit(groups, l2=0.0)["beta"])

    def test_the_units_of_a_feature_change_sd_and_not_the_ranking(self):
        groups = synth_groups(np.random.RandomState(5), "c", 300)
        rescaled = [(c, X * np.array([1, 1, 1, 1, 1, 1, 1, 10.0]), y) for c, X, y in groups]
        a, b = K.fit_logit(groups), K.fit_logit(rescaled)
        self.assertEqual([round(x, 4) for x in a["beta"]], [round(x, 4) for x in b["beta"]])
        self.assertAlmostEqual(b["sd"][7], 10.0 * a["sd"][7], places=9)
        rel = [1.0] * 8
        za, zb = K.direction(a, rel), K.direction(b, rel)
        self.assertEqual(za[:7], zb[:7])
        self.assertAlmostEqual(zb[7], za[7] / 10.0, places=3)                                 # the raw weight per unit of the feature follows its unit

    def test_a_feature_that_never_varies_gets_no_weight(self):
        groups = synth_groups(np.random.RandomState(6), "c", 200)
        flat = [(c, np.concatenate([X[:, :7], np.full((len(X), 1), 3.0)], 1), y) for c, X, y in groups]
        m = K.fit_logit(flat)
        self.assertEqual(m["beta"][7], 0.0)
        self.assertEqual(m["sd"][7], 1.0)

    def test_the_cell_that_is_held_out_is_not_in_the_fit(self):
        rs = np.random.RandomState(7)
        groups = synth_groups(rs, "a", 60) + synth_groups(rs, "b", 60) + synth_groups(rs, "c", 60)
        seen = []
        real = K.fit_logit

        def spy(gs, l2=K.L2_PENALTY):
            seen.append({g[0] for g in gs})
            return real(gs, l2)
        with mock.patch.object(K, "fit_logit", spy):
            rep = K.loco(groups)
        self.assertEqual([r[0] for r in rep], ["a", "b", "c"])
        self.assertEqual(seen, [{"b", "c"}, {"a", "c"}, {"a", "b"}])
        self.assertEqual([r[1] for r in rep], [60, 60, 60])
        for _, _, acc, rnd in rep:
            self.assertGreater(acc, rnd)
            self.assertAlmostEqual(rnd, sum(1.0 / m for m in range(3, 8)) / 5, delta=0.05)     # groups of 3 to 7 candidates


class Direction(unittest.TestCase):
    def test_a_high_score_is_a_low_potential_in_units_of_the_features(self):
        model = {"beta": [-1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "sd": [2.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}
        rel = [0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.assertEqual(K.direction(model, rel), (1.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            K.direction({"beta": [0.0] * 8, "sd": [1.0] * 8}, rel)

    def test_the_mixes_are_frag_and_the_direction_normalised(self):
        d = (1.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0)
        m = K.mixes(d, (0.0, 0.5, 1.0))
        self.assertEqual(m[0.0], (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(m[0.5], (0.8333, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(m[1.0], d)
        self.assertEqual(sorted(K.mixes(d)), [0.25, 0.5, 1.0])
        self.assertEqual(K.LAMBDAS, (0.25, 0.5, 1.0))
        for z in K.mixes(d).values():
            self.assertEqual(max(abs(x) for x in z), 1.0)


class Run(unittest.TestCase):
    D = [0.2, -0.4, 0.6, 1.0, 0.1, -0.3, 0.5, 0.0]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fit = os.path.join(self.tmp.name, "fit.json")
        with open(self.fit, "w") as f:
            json.dump({"names": list(P2.NAMES), "z_dir": self.D}, f)
        self.weights = os.path.join(self.tmp.name, "p3.json")
        self.n_out = 0

    def run_with(self, jfun, cj=None, weights=None):
        calls = []

        def fake(z, rel, seeds, workers, cells):
            calls.append((None if z is None else tuple(z), tuple(seeds)))
            j = (cj if tuple(seeds) == T2.CONFIRM_SEEDS else jfun)(None if z is None else tuple(z))
            return {"J": j, "n": 36, "its": 100.0}, []
        with mock.patch.object(K, "WEIGHTS", weights or self.weights), mock.patch.object(T2, "evaluate", fake), \
                mock.patch.object(P, "cells_of", lambda which: [("r", "c")]):
            self.n_out += 1                                                                    # a new evaluation directory: the old one would answer from its cache
            rc = K.cmd_run([os.path.join(self.tmp.name, "out%d" % self.n_out), "--fit", self.fit, "--workers", "1"])
        self.assertEqual(rc, 0)
        with open(weights or self.weights) as f:
            return json.load(f), calls

    def jf(self, start, best_lam=None, best=0.0):
        mx = K.mixes(self.D)

        def f(z):
            if z is None:
                return 300.0
            if z == T2.start_point():
                return start
            for lam, zz in mx.items():
                if z == zz:
                    return start + (best if lam == best_lam else -0.5)
            raise AssertionError(z)
        return f

    def test_the_start_and_the_three_mixes_are_measured_on_seeds_1_to_3(self):
        res, calls = self.run_with(self.jf(308.0), cj=lambda z: 307.0)
        main = [c for c in calls if c[1] == T2.SEEDS]
        self.assertEqual(sorted(main), sorted([(T2.start_point(), T2.SEEDS)] + [(z, T2.SEEDS) for z in K.mixes(self.D).values()]))
        self.assertEqual([c[0] for c in main][0], T2.start_point())                           # the start first, the mixes after it
        self.assertEqual(sorted(c["lambda"] for c in res["candidates"]), [0.25, 0.5, 1.0])

    def test_nothing_a_third_of_a_run_above_the_start_is_not_adopted(self):
        res, calls = self.run_with(self.jf(308.0, 0.5, 0.29), cj=lambda z: 306.0 if z is None else 307.0)
        self.assertFalse(res["accepted"])
        self.assertFalse(res["go_screen"])
        self.assertEqual(res["z"], list(T2.start_point()))
        self.assertEqual(res["confirm"], {"B2": 306.0, "start": 307.0, "final": 307.0})
        self.assertEqual(sum(1 for c in calls if c[1] == T2.CONFIRM_SEEDS), 2)                # B2 and the start, once each
        self.assertEqual(res["J_train"], 308.0)

    def test_the_best_mix_that_is_three_tenths_above_is_confirmed_on_the_other_seeds(self):
        mx = K.mixes(self.D)
        cj = lambda z: 305.0 if z is None else 308.0 if z == T2.start_point() else 308.4         # noqa: E731
        res, calls = self.run_with(self.jf(308.0, 0.5, 0.3), cj=cj)
        self.assertTrue(res["accepted"])
        self.assertEqual(tuple(res["z"]), mx[0.5])
        self.assertEqual(res["J_train"], 308.3)
        self.assertEqual(sum(1 for c in calls if c[1] == T2.CONFIRM_SEEDS), 3)
        self.assertTrue(res["go_screen"])                                                      # +0.4 over the start on the new seeds
        self.assertEqual(res["w"], T2.raw(mx[0.5], res["rel"]))
        self.assertEqual(res["confirm"]["final"], 308.4)

    def test_an_accepted_mix_that_does_not_hold_on_the_other_seeds_stays_home(self):
        cj = lambda z: 305.0 if z is None else 308.0 if z == T2.start_point() else 308.2         # noqa: E731
        res, _ = self.run_with(self.jf(308.0, 1.0, 0.6), cj=cj)
        self.assertTrue(res["accepted"])
        self.assertFalse(res["go_screen"])                                                     # +0.2 < +0.3 on the new seeds
        cj = lambda z: 310.0 if z is None else 308.0 if z == T2.start_point() else 308.9         # noqa: E731
        os.remove(self.weights)
        res, _ = self.run_with(self.jf(308.0, 1.0, 0.6), cj=cj)
        self.assertTrue(res["go_screen"])                                                      # the comparison is with the start, not with B2

    def test_the_mix_is_chosen_by_its_value_not_by_its_place(self):
        res, _ = self.run_with(self.jf(308.0, 0.25, 0.9), cj=lambda z: 308.0)
        self.assertEqual(tuple(res["z"]), K.mixes(self.D)[0.25])
        os.remove(self.weights)
        res, _ = self.run_with(self.jf(308.0, 1.0, 0.9), cj=lambda z: 308.0)
        self.assertEqual(tuple(res["z"]), K.mixes(self.D)[1.0])

    def test_an_existing_weights_file_is_kept_and_nothing_is_measured(self):
        with open(self.weights, "w") as f:
            f.write("mine")
        calls = []
        with mock.patch.object(K, "WEIGHTS", self.weights), mock.patch.object(T2, "evaluate", lambda *a: calls.append(a)):
            with self.assertRaises(SystemExit):
                K.cmd_run([os.path.join(self.tmp.name, "out"), "--fit", self.fit])
        self.assertEqual(calls, [])
        self.assertEqual(open(self.weights).read(), "mine")

    def test_a_fit_of_other_features_is_refused(self):
        with open(self.fit, "w") as f:
            json.dump({"names": list(P.NAMES), "z_dir": [1, 0, 0, 0, 0]}, f)
        with mock.patch.object(K, "WEIGHTS", self.weights), self.assertRaises(SystemExit):
            K.cmd_run([os.path.join(self.tmp.name, "out"), "--fit", self.fit])
        self.assertFalse(os.path.exists(self.weights))

    def test_the_registered_constants(self):
        self.assertEqual((K.GEN_SEEDS, K.GEN_T, K.SNAPS, K.NHOOD, K.L2_PENALTY), ((1, 2, 3), 200.0, (15.0, 30.0, 60.0, 100.0), 4, 0.01))
        self.assertEqual(K.B4_W, (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(os.path.basename(K.WEIGHTS), "p3-weights.json")
        self.assertEqual((T2.T, T2.SCALE, T2.SEEDS, T2.CONFIRM_SEEDS, T2.MIN_GAIN), (40.0, 4.0, (1, 2, 3), (4, 5, 6), 0.3))


class Fit(unittest.TestCase):
    def test_the_fit_command_reports_and_writes_once(self):
        rs = np.random.RandomState(8)
        with tempfile.TemporaryDirectory() as tmp:
            for k, (root, cell) in enumerate((("build/a", "c1"), ("build/b", "c2"))):
                rows, final = rows_of(synth_groups(rs, "x", 150))
                with open(os.path.join(tmp, "gen-%s-%s-s1.json" % (root.replace("/", "_"), cell)), "w") as f:
                    json.dump({"root": root, "cell": cell, "seed": 1, "final_n": 1, "final": final, "rows": rows}, f)
            out = os.path.join(tmp, "fit.json")
            self.assertEqual(K.cmd_fit([tmp, out]), 0)
            with open(out) as f:
                res = json.load(f)
            self.assertEqual(res["names"], list(P2.NAMES))
            self.assertEqual(len(res["loco"]), 2)
            self.assertEqual(max(abs(x) for x in res["z_dir"]), 1.0)
            self.assertEqual(sorted(res["mixes"]), ["0.25", "0.5", "1.0"])
            self.assertEqual(res["z_dir"], list(K.direction(res["model"], T2.load_rel())))
            self.assertEqual(len(res["gen_files"]), 2)
            with self.assertRaises(SystemExit):
                K.cmd_fit([tmp, out])


class Gen(unittest.TestCase):
    def test_an_existing_run_file_is_returned_and_not_made_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gen-build_x-c-s1.json")
            with open(path, "w") as f:
                f.write("done")
            self.assertEqual(K.gen_one("build/x", "c", 1, tmp), path)
            self.assertEqual(open(path).read(), "done")

    def test_every_design_cell_and_seed_is_made_by_the_pool(self):
        class Pool:
            def __init__(self, max_workers):
                self.max_workers = max_workers

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def map(self, fn, *cols):
                return list(map(fn, *cols))
        seen = []
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(K.cf, "ProcessPoolExecutor", Pool), \
                mock.patch.object(K, "gen_one", lambda *a: seen.append(a) or "p"):
            K.cmd_gen([tmp, "--workers", "2"])
        self.assertEqual(len(seen), 36)
        self.assertEqual([(a[0], a[1]) for a in seen[:3]], [P.cells_of("design")[0]] * 3)       # cell by cell
        self.assertEqual([a[2] for a in seen[:3]], [1, 2, 3])

    def test_a_run_on_a_toy_instance_records_candidates_with_features_and_the_final_picks(self):
        inst = toy(301, 24)
        import assign_lns as L
        prep = L.prepare(inst)
        start = list(inst.legalize([inst.by_run[r][0] for r in inst.runs]))
        asked = []

        def fake_make(w, scale):
            asked.append((tuple(w), scale))
            return None                                                                       # the default exact sub-solver
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(P, "_cell", lambda root, cell: (inst, prep, start)), \
                mock.patch.object(R, "load_frozen", lambda *a, **k: ({"k": 6, "n_draw": 4}, None)), \
                mock.patch.object(P2, "make_sub", fake_make), mock.patch.object(K, "GEN_T", 0.4), mock.patch.object(K, "SNAPS", (0.0, 0.0)):
            path = K.gen_one("build/x", "toy", 2, tmp)
            self.assertEqual(os.path.basename(path), "gen-build_x-toy-s2.json")
            with open(path) as f:
                d = json.load(f)
            self.assertFalse(os.path.exists(path + ".tmp"))
        self.assertEqual(asked, [(K.B4_W, 4.0)])                                              # the trajectories are those of B4
        self.assertTrue(d["rows"])
        self.assertEqual({r[0] for r in d["rows"]}, {0, 1})                                    # one block of rows per snapshot
        self.assertEqual({r[1] for r in d["rows"]}, set(range(4)))                            # four neighbourhoods in each
        self.assertTrue(any(r[5] for r in d["rows"]))                                         # and the current picks are marked
        by_group = {}
        for snap, h, run, c, f, iscur in d["rows"]:
            self.assertEqual(inst.run_of[c], run)
            self.assertEqual(len(f), 8)
            self.assertIn(iscur, (0, 1))
            by_group.setdefault((snap, h, run), []).append(iscur)
        self.assertTrue(all(sum(v) <= 1 for v in by_group.values()))                          # a run has one current pick
        self.assertEqual(len(d["final"]), d["final_n"])
        for r, c in d["final"].items():
            self.assertEqual(inst.run_of[c], int(r))
        self.assertEqual((d["root"], d["cell"], d["seed"]), ("build/x", "toy", 2))


if __name__ == "__main__":
    unittest.main()
