"""Tests of scripts/m3e_pot2.py (the three extra features, the eight-weight sub-model, the scale probe) and scripts/m3e_train2.py (the
response-surface search of docs/orders/m3e-potential-order.md section 5.5)."""
import json
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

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
import assign_lns as L  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import m3e_pot as P  # noqa: E402
import m3e_pot2 as P2  # noqa: E402
import m3e_train2 as T2  # noqa: E402
from test_m3e_run import brute, toy, trial  # noqa: E402


def phi8(inst, prep, cur, free, fixed, cand, w, scale):
    ft = P.features(inst, cur, free, cand, set(fixed))
    ex = P2.extras(inst, prep, cur, free, cand, set(fixed))
    return {c: int(round(scale * sum(wi * fi for wi, fi in zip(w, ft[c] + ex[c])))) for c in cand}


class Extras(unittest.TestCase):
    def test_the_extra_features_are_their_definitions(self):
        seen = [0, 0, 0]
        for seed in range(16):
            inst, prep, cur, free, fixed, cand = trial(seed)
            fset = set(fixed)
            rows, rev = prep
            routed = {inst.run_of[c] for c in cur}
            O = {u for r in inst.runs if r not in routed and r not in free for u in inst.by_run[r]}
            Lv = {u for u in O if not (inst.conf[u] & fset)}
            n_live = {}
            for u in Lv:
                n_live[inst.run_of[u]] = n_live.get(inst.run_of[u], 0) + 1
            ex = P2.extras(inst, prep, cur, free, cand, fset)
            ft = P.features(inst, cur, free, cand, fset)
            self.assertEqual(sorted(ex), sorted(cand))
            for c in cand:
                f2 = sum(1.0 / n_live[inst.run_of[u]] ** 2 for u in inst.conf[c] & Lv)
                exlen = inst.length[c] - min(inst.length[x] for x in inst.by_run[inst.run_of[c]])
                fb = 0.0
                for j in Lv:
                    for (own, terms, cap, closed) in rows.get(j, ()):
                        if not closed and c in terms:
                            fb += terms[c] / cap
                got = ex[c]
                self.assertAlmostEqual(got[0], f2, places=9, msg=(seed, c))
                self.assertAlmostEqual(got[1], exlen, places=9, msg=(seed, c))
                self.assertAlmostEqual(got[2], fb, places=9, msg=(seed, c))
                self.assertLessEqual(got[0], ft[c][2] + 1e-9)                        # 1 / n^2 <= 1 / n
                self.assertGreaterEqual(got[1], -1e-9)
                for i in range(3):
                    seen[i] += got[i] > 0
        self.assertTrue(all(x >= 5 for x in seen), seen)                              # none of the three is always zero on the toys

    def test_a_feature_that_is_not_needed_is_zero_and_not_computed(self):
        inst, prep, cur, free, fixed, cand = trial(3)
        full = P2.extras(inst, prep, cur, free, cand, set(fixed))
        for need in ((), (0,), (1,), (2,), (0, 2), (1, 2)):
            with mock.patch.object(P2, "_live", wraps=P2._live) as live:
                part = P2.extras(inst, prep, cur, free, cand, set(fixed), need)
            self.assertEqual(live.call_count, 1 if (0 in need or 2 in need) else 0, need)
            for c in cand:
                for i in range(3):
                    self.assertEqual(part[c][i], full[c][i] if i in need else 0.0, (need, c, i))

    def test_exlen_reads_the_lengths_only_when_it_is_needed(self):
        inst, prep, cur, free, fixed, cand = trial(3)

        class Spy(dict):
            reads = 0

            def __getitem__(self, k):
                Spy.reads += 1
                return dict.__getitem__(self, k)
        real = inst.length
        inst.length = Spy(real)
        try:
            for need, reads in (((), False), ((0,), False), ((2,), False), ((0, 2), False), ((1,), True), ((0, 1, 2), True)):
                Spy.reads = 0
                P2.extras(inst, prep, cur, free, cand, set(fixed), need)
                self.assertEqual(Spy.reads > 0, reads, need)
        finally:
            inst.length = real

    def test_the_names(self):
        self.assertEqual(P2.NAMES, ("kill", "live", "frag", "churn", "deg", "frag2", "exlen", "fillb"))
        self.assertEqual(P2.N_BASE, 5)


class SubSolve(unittest.TestCase):
    def run_sub(self, sub, t, seed=1):
        inst, prep, cur, free, fixed, cand = t
        return sub(inst, prep, cur, free, 5.0, 30.0, seed)

    def test_eight_weights_with_zero_extras_are_the_sub_model_of_five(self):
        rnd = random.Random(7)
        for seed in range(16):
            t = trial(seed)
            w5 = [round(rnd.uniform(-1.5, 1.5), 2) for _ in range(5)]
            a = self.run_sub(P.make_sub(w5, 4.0), t)
            with mock.patch.object(P2, "extras", side_effect=AssertionError("computed although every extra weight is 0")) as ex:
                b = self.run_sub(P2.make_sub(w5 + [0.0, 0.0, 0.0], 4.0), t)
            self.assertEqual(ex.call_count, 0)
            self.assertEqual(sorted(a[0]), sorted(b[0]), seed)
            self.assertEqual(a[1:3], b[1:3], seed)

    def test_the_count_stays_maximal_and_the_eight_feature_potential_is_minimal_among_the_maximal_sets(self):
        strict = 0
        for seed in range(40):
            rnd = random.Random(2000 + seed)
            t = trial(seed)
            inst, prep, cur, free, fixed, cand = t
            w = [round(rnd.uniform(-1.5, 1.5), 2) for _ in P2.NAMES]
            if seed % 4 == 0:
                w[5:] = [0.0, 0.0, 0.0]
            elif seed % 4 == 1:
                w[:5] = [0.0] * 5
            scale = (1.0, 4.0)[seed % 2]
            phi = phi8(inst, prep, cur, free, fixed, cand, w, scale)
            new, name, ncand, det, cut = self.run_sub(P2.make_sub(w, scale), t)
            self.assertEqual(name, "OPTIMAL", seed)
            self.assertFalse(cut)
            self.assertTrue(set(fixed) <= set(new), seed)
            self.assertTrue(inst.evaluate(new)["valid"], seed)
            best = brute(inst, fixed, free, phi)
            got = (-(len(new) - len(fixed)), sum(phi[c] for c in new if c in phi))
            self.assertEqual(got, best, (seed, w, scale))
            dflt = self.run_sub(L2.fast_subsolve, t)[0]
            self.assertEqual(len(dflt), len(new), seed)
            strict += got[1] < sum(phi[c] for c in dflt if c in phi)
        self.assertGreaterEqual(strict, 3)

    def test_an_extra_weight_changes_the_choice(self):
        moved = 0
        for seed in range(40):
            t = trial(seed)
            inst, prep, cur, free, fixed, cand = t
            for k in range(3):
                w = [0.0] * 8
                w[5 + k] = 1.0
                a = self.run_sub(P2.make_sub(w, 1.0), t)[0]
                b = self.run_sub(P2.make_sub([-x for x in w], 1.0), t)[0]
                self.assertEqual(len(a), len(b))
                phi = phi8(inst, prep, cur, free, fixed, cand, w, 1.0)
                self.assertLessEqual(sum(phi[c] for c in a if c in phi), sum(phi[c] for c in b if c in phi))
                moved += sorted(a) != sorted(b)
        self.assertGreaterEqual(moved, 6)

    def test_the_feature_hook_of_the_library_is_restored(self):
        orig = P.features
        t = trial(2)
        self.run_sub(P2.make_sub([0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.0], 4.0), t)
        self.assertIs(P.features, orig)
        with mock.patch.object(P, "make_sub", lambda w, s: (_ for _ in ()).throw(RuntimeError("inner"))):
            with self.assertRaises(RuntimeError):
                P2.make_sub([0.0] * 8, 4.0)
        boom = mock.Mock(side_effect=RuntimeError("inside the solve"))
        with mock.patch.object(P, "make_sub", lambda w, s: boom):
            with self.assertRaises(RuntimeError):
                self.run_sub(P2.make_sub([0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.0], 4.0), t)
        self.assertIs(P.features, orig)

    def test_it_needs_eight_weights(self):
        for w in (None, [0.0] * 5, [0.0] * 9):
            with self.assertRaises(ValueError):
                P2.make_sub(w, 4.0)

    def test_the_run_uses_the_eight_feature_sub_model(self):
        with mock.patch.object(P, "run_one", return_value={"ok": 1}) as ro:
            self.assertEqual(P2.run_one("r", "c", [0.0] * 8, 4.0, 1, 40.0), {"ok": 1})
        self.assertEqual(ro.call_args.args, ("r", "c", [0.0] * 8, 4.0, 1, 40.0))
        self.assertIs(ro.call_args.kwargs["make"], P2.make_sub)


class Scale(unittest.TestCase):
    def test_rel_is_the_rms_ratio_to_frag(self):
        rms, rel = P2.scale_of([4.0, 9.0, 1.0, 16.0, 0.0, 25.0, 36.0, 49.0], 1)
        self.assertEqual(rms, [2.0, 3.0, 1.0, 4.0, 0.0, 5.0, 6.0, 7.0])
        self.assertEqual(rel[2], 1.0)
        self.assertAlmostEqual(rel[0], 0.5)
        self.assertAlmostEqual(rel[7], 1.0 / 7.0)
        self.assertEqual(rel[4], 1.0)                                                  # a feature that is always zero keeps scale 1
        _, rel2 = P2.scale_of([8.0, 18.0, 2.0, 32.0, 0.0, 50.0, 72.0, 98.0], 2)       # a count of 2 gives the same rms
        self.assertEqual(rel, rel2)

    def test_the_probe_sums_the_squares_at_the_named_calls(self):
        inst = toy()
        prep = L.prepare(inst)
        start = inst.legalize([inst.by_run[r][0] for r in inst.runs])
        calls = []
        real = L2.fast_subsolve

        def spy(inst_, prep_, cur, free, det, wall, seed):
            calls.append((list(cur), set(free)))
            return real(inst_, prep_, cur, free, det, wall, seed)
        import m3b_run as B
        import m3d_run as R
        with mock.patch.object(P2, "SCALE_CALLS", (2, 3)), mock.patch.object(P, "_cell", lambda root, cell: (inst, prep, start)), \
                mock.patch.object(R, "load_frozen", lambda: ({"k": 8, "n_draw": 4}, None)), mock.patch.object(L2, "fast_subsolve", spy), \
                mock.patch.object(B, "SUB_DET", 2.0), mock.patch.object(B, "SUB_WALL", 20.0):
            acc, count = P2.probe_cell("r", "c")
        self.assertEqual(len(calls), 3)                                                 # it stops after the last named call
        want, n = [0.0] * 8, 0
        for cur, free in calls[1:3]:
            fixed = [c for c in cur if inst.run_of[c] not in free]
            fset = set(fixed)
            cand = [c for r in sorted(free) for c in inst.by_run[r] if inst.conf[c].isdisjoint(fset)]
            ft = P.features(inst, cur, free, cand, fset)
            ex = P2.extras(inst, prep, cur, free, cand, fset)
            for c in cand:
                for i, v in enumerate(ft[c] + ex[c]):
                    want[i] += v * v
            n += len(cand)
        self.assertEqual(count, n)
        for a, b in zip(acc, want):
            self.assertAlmostEqual(a, b, places=9)
        self.assertGreater(n, 0)

    def test_the_registered_probe(self):
        self.assertEqual(P2.SCALE_CALLS, (5, 20, 50, 100))
        self.assertEqual([c for _, c in P2.SCALE_CELLS], ["f1-n500-s8", "f3-n500-s9", "f5-n500-s10", "f3-n500-s11"])
        import m3d_run as R
        self.assertTrue(set(P2.SCALE_CELLS) <= set(R.SPENT))                           # design cells only

    def test_the_scale_file_keeps_the_first_five_and_scales_the_rest_by_frag(self):
        with open(os.path.join(REPO, "rl", "data", "m3e", "feature-scale.json"), encoding="utf-8") as f:
            old = json.load(f)
        acc = {c: ([float(i + 1) * k for i in range(8)], 10) for k, (_, c) in enumerate(P2.SCALE_CELLS, 1)}
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "scale2.json")
            with mock.patch.object(P2, "probe_cell", lambda root, cell: acc[cell]):
                self.assertEqual(P2.cmd_scale([out]), 0)
                with open(out, encoding="utf-8") as f:
                    res = json.load(f)
                with self.assertRaises(SystemExit):                                     # never overwritten
                    P2.cmd_scale([out])
            sums = [sum(acc[c][0][i] for _, c in P2.SCALE_CELLS) for i in range(8)]
            rms, rel = P2.scale_of(sums, 40)
            self.assertEqual(res["names"], list(P2.NAMES))
            self.assertEqual(res["rel"][:5], old["rel"])
            self.assertEqual(res["rel"][5:], [float("%.4g" % x) for x in rel[5:]])
            self.assertEqual(res["rel_of_this_probe"], [float("%.4g" % x) for x in rel])
            self.assertEqual(res["candidates"], 40)
            self.assertEqual(res["rms_of_the_first_five_in_feature-scale.json"], old["rms"])
            with mock.patch.object(P2, "SCALE_CELLS", (("build/m3e", "f1-n500-s16"),)), mock.patch.object(P2, "probe_cell", side_effect=AssertionError("probed")):
                with self.assertRaises(SystemExit):                                     # a fresh cell is never probed
                    P2.cmd_scale([os.path.join(tmp, "other.json")])

    def test_the_run_of_the_library_builds_its_sub_solver_with_the_factory_it_is_given(self):
        inst = toy()
        prep = L.prepare(inst)
        start = inst.legalize([inst.by_run[r][0] for r in inst.runs])
        import m3d_run as R
        made = []

        def factory(w, scale):
            made.append((list(w), scale))
            return L2.fast_subsolve
        with mock.patch.object(P, "_cell", lambda root, cell: (inst, prep, start)), mock.patch.object(R, "load_frozen", lambda: ({"k": 8, "n_draw": 4}, None)):
            r = P.run_one("r", "c", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 4.0, 1, 0.05, make=factory)
            self.assertEqual(made, [([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 4.0)])
            self.assertGreaterEqual(r["iters"], 1)
            made.clear()
            P.run_one("r", "c", None, 4.0, 1, 0.05, make=factory)                       # B2 makes no sub-solver
            self.assertEqual(made, [])


class Search(unittest.TestCase):
    def test_the_registered_constants(self):
        self.assertEqual((T2.T, T2.SCALE, T2.SEEDS, T2.CONFIRM_SEEDS), (40.0, 4.0, (1, 2, 3), (4, 5, 6)))
        self.assertEqual((T2.N_SAMPLES, T2.SD, T2.BOUND, T2.SIG, T2.MIN_GAIN, T2.RNG_SEED), (40, 0.35, 0.7, 1.0, 0.3, 20261027))
        self.assertEqual((T2.DIM, T2.FRAG), (8, 2))
        self.assertEqual(os.path.basename(T2.WEIGHTS), "p2-weights.json")
        self.assertEqual(os.path.basename(T2.SCALE_FILE), "feature-scale2.json")

    def test_the_start_is_frag_and_the_sample_is_seeded(self):
        z0 = T2.start_point()
        self.assertEqual(z0, (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        pts = T2.sample_points()
        self.assertEqual(len(pts), 40)
        self.assertEqual(len(set(pts)), 40)
        self.assertNotIn(z0, pts)
        self.assertEqual(pts, T2.sample_points())
        self.assertNotEqual(pts, T2.sample_points(seed=1))
        for z in pts:
            self.assertEqual(len(z), 8)
            self.assertEqual(z[2], 1.0)
            self.assertTrue(all(-1.0 <= x <= 1.0 for x in z))
            self.assertEqual(T2.start_point()[2], z[2])
        spread = [max(z[i] for z in pts) - min(z[i] for z in pts) for i in (0, 1, 3, 4, 5, 6, 7)]
        self.assertTrue(all(s > 0.4 for s in spread), spread)                           # every free coordinate is varied

    def test_the_sample_is_clipped_to_the_box_and_never_the_start(self):
        wide = T2.sample_points(n=200, sd=3.0)
        flat = [x for z in wide for i, x in enumerate(z) if i != 2]
        self.assertEqual(max(flat), 1.0)                                                  # clipped, not dropped
        self.assertEqual(min(flat), -1.0)
        self.assertTrue(all(-1.0 <= x <= 1.0 for x in flat))
        tiny = T2.sample_points(n=150, sd=0.00006)                                        # most coordinates round to 0: the start would be drawn
        self.assertNotIn(T2.start_point(), tiny)
        self.assertEqual(len(set(tiny)), 150)

    def test_a_first_search_point_is_widened_with_zeros(self):
        self.assertEqual(T2.widen((0.5, 0.0, 1.0, 0.0, 0.0)), (0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def synthetic(self, zs, g, h, batch, b=0.0, noise=0.0, seed=0):
        rnd = random.Random(seed)
        z0 = T2.start_point()
        free = [i for i in range(8) if i != 2]
        return [300.0 + sum(g[k] * (z[i] - z0[i]) + h[k] * (z[i] - z0[i]) ** 2 for k, i in enumerate(free)) + b * bb + rnd.gauss(0, noise)
                for z, bb in zip(zs, batch)]

    def test_the_fit_recovers_a_diagonal_quadratic_and_the_batch_offset(self):
        g = [1.5, -0.8, 0.0, 0.3, 2.0, -1.0, 0.5]
        h = [-3.0, -2.0, -1.0, -4.0, -2.5, -1.5, 0.5]
        zs = [T2.start_point()] + T2.sample_points() + [T2.widen(z) for z in ((0.5, 0, 1, 0, 0), (-0.5, 0, 1, 0, 0), (0, 0.5, 1, 0, 0), (0, -0.5, 1, 0, 0),
                                                                             (0, 0, 1, 0.5, 0), (0, 0, 1, -0.5, 0), (0, 0, 1, 0, 0.5), (0, 0, 1, 0, -0.5))]
        batch = [0] * 41 + [1] * 8
        js = self.synthetic(zs, g, h, batch, b=0.7, noise=0.05)
        fit = T2.fit_quadratic(zs, js, batch)
        self.assertEqual(fit["free"], [0, 1, 3, 4, 5, 6, 7])
        for got, want in zip(fit["g"], g):
            self.assertAlmostEqual(got, want, delta=0.15)
        for got, want in zip(fit["h"], h):
            self.assertAlmostEqual(got, want, delta=0.5)
        self.assertAlmostEqual(fit["batch"], 0.7, delta=0.15)
        self.assertAlmostEqual(fit["a"], 300.0, delta=0.1)
        self.assertEqual(fit["n"], 49)
        self.assertEqual(fit["dof"], 49 - 16)
        self.assertTrue(all(s > 0 for s in fit["se_g"]))
        self.assertLess(fit["sd"], 0.15)

    def test_the_standard_errors_are_the_textbook_ones(self):
        import numpy as np
        zs = [T2.start_point()] + T2.sample_points()
        rnd = random.Random(5)
        js = [300.0 + 2.0 * z[0] - 3.0 * (z[0] - 1) ** 2 + rnd.gauss(0, 0.6) for z in zs]
        batch = [0] * (len(zs) - 8) + [1] * 8
        fit = T2.fit_quadratic(zs, js, batch)
        free = [0, 1, 3, 4, 5, 6, 7]
        X = np.array([[1.0] + [z[i] - (i == 2) for i in free] + [(z[i] - (i == 2)) ** 2 for i in free] + [float(b)] for z, b in zip(zs, batch)])
        y = np.array(js)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        rss = float(((y - X @ beta) ** 2).sum())
        dof = len(y) - X.shape[1]
        se = np.sqrt(rss / dof * np.diag(np.linalg.inv(X.T @ X)))
        self.assertEqual(fit["dof"], dof)
        self.assertAlmostEqual(fit["sd"], (rss / dof) ** 0.5, places=9)
        for got, want in zip(fit["se_g"], se[1:8]):
            self.assertAlmostEqual(got, float(want), places=9)
        for got, want in zip(fit["se_h"], se[8:15]):
            self.assertAlmostEqual(got, float(want), places=9)
        self.assertAlmostEqual(fit["se_batch"], float(se[15]), places=9)
        self.assertAlmostEqual(fit["batch"], float(beta[15]), places=9)
        self.assertAlmostEqual(fit["a"], float(beta[0]), places=9)

    def fit_of(self, g, h, se):
        return {"free": [0, 1, 3, 4, 5, 6, 7], "g": g, "h": h, "se_g": se}

    def test_a_coordinate_moves_only_when_its_slope_is_significant(self):
        se = [0.2] * 7
        fit = self.fit_of([1.0, 0.1, 0.19, -0.4, 0.2, -0.201, 0.0], [-2.0] * 7, se)
        z = T2.propose(fit)
        self.assertEqual(z[2], 1.0)
        self.assertEqual(z[0], 0.25)                                                      # -g / (2 h) = 1.0 / 4
        self.assertEqual((z[1], z[3]), (0.0, 0.0))                                        # 0.1 and 0.19 are under one standard error
        self.assertEqual(z[4], -0.1)                                                      # -(-0.4) / (2 * -2) = -0.1
        self.assertEqual(z[5], 0.0)                                                       # exactly one standard error does not move
        self.assertEqual(z[6], round(0.201 / -4.0, 4))                                    # a little over one standard error moves
        self.assertEqual(z[7], 0.0)

    def test_the_step_is_clipped_to_the_box_and_a_convex_slope_goes_to_the_edge(self):
        fit = self.fit_of([4.0, -4.0, 2.0, -2.0, 1.0, 0.0, 3.0], [-1.0, -1.0, 0.5, 0.5, 0.0, -1.0, 0.0], [0.1] * 7)
        z = T2.propose(fit)
        self.assertEqual(z[0], 0.7)                                                       # 2.0 -> clipped
        self.assertEqual(z[1], -0.7)                                                      # -2.0 -> clipped
        self.assertEqual(z[3], 0.7)                                                       # convex, g > 0
        self.assertEqual(z[4], -0.7)                                                      # convex, g < 0
        self.assertEqual(z[5], 0.7)                                                       # h = 0 counts as convex
        self.assertEqual(z[6], 0.0)                                                       # g = 0
        self.assertEqual(z[7], 0.7)
        self.assertEqual(T2.propose(self.fit_of([0.0] * 7, [-1.0] * 7, [0.0] * 7)), T2.start_point())          # a perfectly flat fit stays

    def test_halfway(self):
        z = (0.4, 0.0, 1.0, -0.6, 0.0, 0.0, 0.0, 0.2)
        self.assertEqual(T2.halfway(z), (0.2, 0.0, 1.0, -0.3, 0.0, 0.0, 0.0, 0.1))

    def test_raw_is_z_times_rel(self):
        self.assertEqual(T2.raw((0.0, 0.5, 1.0, -1.0), (2.0, 4.0, 1.0, 0.5)), [0.0, 2.0, 1.0, -0.5])

    def test_the_value_of_a_point_is_the_mean_routed_count_at_t_over_the_runs_that_reach_t(self):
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

        def fake_run(root, cell, w, scale, seed, T):
            seen.append((root, cell, w, scale, seed, T))
            full = [[1.0, 100, 0, 0], [39.0, 110 + seed, 0, 0], [41.0, 999, 0, 0]]
            return {"curve": full if seed != 3 else [[1.0, 50, 0, 0], [20.0, 60, 0, 0]], "iters": 100 * seed}
        cells = [("ra", "ca"), ("rb", "cb")]
        with mock.patch.object(T2.cf, "ProcessPoolExecutor", Pool), mock.patch.object(P2, "run_one", fake_run):
            res, runs = T2.evaluate((0.0, 0.5, 1.0, 0, 0, 0, 0, 0), [2.0, 4.0, 1.0, 1, 1, 1, 1, 1], (1, 2, 3), 3, cells)
            res0, _ = T2.evaluate(None, [2.0] * 8, (1,), 1, cells[:1])
        self.assertEqual(res["n"], 4)                                                      # seed 3 never reached T = 40
        self.assertEqual(res["J"], round((111 + 112 + 111 + 112) / 4, 4))                  # the count after the last iteration within T (999 is later)
        self.assertEqual(res["its"], round((100 + 200 + 300) / 3, 1))
        self.assertEqual(len(runs), 6)
        self.assertEqual(seen[0], ("ra", "ca", [0.0, 2.0, 1.0, 0, 0, 0, 0, 0], 4.0, 1, 40.0))
        self.assertEqual([x[4] for x in seen[:6]], [1, 2, 3, 1, 2, 3])                     # cell by cell, seed by seed
        self.assertEqual([x[1] for x in seen[:6]], ["ca"] * 3 + ["cb"] * 3)
        self.assertEqual(seen[6][2], None)                                                 # B2: no weights
        self.assertEqual(res0["J"], 111.0)

    def test_the_scale_file_of_another_set_of_features_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scale.json")
            for names, frag in ((list(P2.NAMES), 1.0), (list(P.NAMES), 1.0), (list(P2.NAMES), 2.0), (list(reversed(P2.NAMES)), 1.0)):
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"names": names, "rel": [0.1, 0.2, frag, 0.4, 0.5, 0.6, 0.7, 0.8]}, f)
                with mock.patch.object(T2, "SCALE_FILE", path):
                    if names == list(P2.NAMES) and frag == 1.0:
                        self.assertEqual(T2.load_rel(), [0.1, 0.2, 1.0, 0.4, 0.5, 0.6, 0.7, 0.8])
                    else:
                        with self.assertRaises(SystemExit):
                            T2.load_rel()
        with open(T2.SCALE_FILE, encoding="utf-8") as f:                                    # the registered file
            reg = json.load(f)
        self.assertEqual(reg["names"], list(P2.NAMES))
        self.assertEqual(reg["rel"][2], 1.0)

    def test_only_the_first_search_points_on_seeds_1_to_3_are_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "first.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"z": [0.5, 0, 1, 0, 0], "seeds": [1, 2, 3], "J": 308.0, "tag": "a"}) + "\n")
                f.write(json.dumps({"z": [0.25, 0, 1, 0, 0.5], "seeds": [4, 5, 6], "J": 307.0, "tag": "confirm"}) + "\n")
            with mock.patch.object(T2, "FIRST_EVALS", path):
                self.assertEqual(T2.first_search_points(), [((0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0), 308.0)])

    # -- the whole run on a synthetic J -------------------------------------------------------------------------------------------
    def run_search(self, tmp, jfun, first=(), confirm=None):
        calls = []

        def fake(z, rel, seeds, workers, cells):
            calls.append((z, tuple(seeds)))
            j = (jfun(z) if z is not None else 305.0) + (0.0 if tuple(seeds) == T2.SEEDS else (confirm or (lambda zz: 0.0))(z))
            return {"J": round(j, 4), "n": 36, "its": 100.0}, []
        scale = os.path.join(tmp, "scale.json")
        with open(scale, "w", encoding="utf-8") as f:
            json.dump({"names": list(P2.NAMES), "rel": [0.03, 0.18, 1.0, 1.19, 0.013, 0.9, 0.001, 0.4]}, f)
        first_path = os.path.join(tmp, "first.jsonl")
        with open(first_path, "w", encoding="utf-8") as f:
            for z, j in first:
                f.write(json.dumps({"z": list(z), "seeds": [1, 2, 3], "J": j, "tag": "r1"}) + "\n")
        weights = os.path.join(tmp, "p2.json")
        out = os.path.join(tmp, "run")
        with mock.patch.object(T2, "evaluate", fake), mock.patch.object(T2, "SCALE_FILE", scale), mock.patch.object(T2, "FIRST_EVALS", first_path), \
                mock.patch.object(T2, "WEIGHTS", weights), mock.patch.object(P, "cells_of", lambda which: [("r", "c")]):
            self.assertEqual(T2.cmd_run([out, "--workers", "1"]), 0)
            with open(weights, encoding="utf-8") as f:
                res = json.load(f)
            n1 = len(calls)
            os.remove(weights)
            self.assertEqual(T2.cmd_run([out, "--workers", "1"]), 0)                      # the same run again asks for nothing new
            self.assertEqual(len(calls), n1)
        return res, calls

    def test_a_run_finds_a_reachable_optimum_and_confirms_it(self):
        target = {0: 0.3, 6: -0.4}

        def jfun(z):
            return 310.0 - 4.0 * sum((z[i] - target.get(i, 0.0)) ** 2 for i in range(8) if i != 2)
        with tempfile.TemporaryDirectory() as tmp:
            res, calls = self.run_search(tmp, jfun, first=[(T2.widen((0.5, 0, 1, 0, 0)), jfun(T2.widen((0.5, 0, 1, 0, 0))))])
        self.assertTrue(res["accepted"])
        self.assertTrue(res["go_screen"])
        self.assertAlmostEqual(res["z"][0], 0.3, delta=0.02)
        self.assertAlmostEqual(res["z"][6], -0.4, delta=0.02)
        self.assertEqual(res["z"][2], 1.0)
        self.assertEqual(len(res["w"]), 8)
        self.assertAlmostEqual(res["w"][6], res["z"][6] * 0.001, places=6)                # w = z * rel
        self.assertEqual(sum(1 for z, s in calls if s == T2.SEEDS and z is not None and z != T2.start_point()), 42)       # 40 points + the 2 fitted steps
        self.assertEqual(res["confirm"]["B2"], 305.0)
        self.assertEqual(sum(1 for z, s in calls if s == T2.CONFIRM_SEEDS), 3)               # B2, the start and the final, once each
        self.assertGreater(res["confirm"]["final"], res["confirm"]["start"] + 0.3)
        self.assertAlmostEqual(res["J_start_train"], 310.0 - 4.0 * (0.09 + 0.16), places=3)

    def test_the_first_search_enters_the_fit_as_its_own_batch(self):
        target = {0: 0.3, 6: -0.4}

        def jfun(z):
            return 310.0 - 4.0 * sum((z[i] - target.get(i, 0.0)) ** 2 for i in range(8) if i != 2)
        pts = [(0.5, 0, 1, 0, 0), (-0.5, 0, 1, 0, 0), (0, 0.5, 1, 0, 0), (0, 0, 1, 0.5, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            res, _ = self.run_search(tmp, jfun, first=[(T2.widen(z), jfun(T2.widen(z)) + 2.0) for z in pts])      # the first search ran on a busier day
        fit = res["history"][0]["fit"]
        self.assertEqual(fit["n"], 45)
        self.assertAlmostEqual(fit["batch"], 2.0, delta=0.05)
        self.assertAlmostEqual(res["z"][0], 0.3, delta=0.02)                                               # the offset did not bend the optimum

    def test_an_existing_weights_file_is_never_overwritten_and_a_foreign_scale_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            scale = os.path.join(tmp, "scale.json")
            weights = os.path.join(tmp, "p2.json")
            with open(weights, "w", encoding="utf-8") as f:
                f.write("recorded")
            calls = []

            def fake(z, rel, seeds, workers, cells):
                calls.append(z)
                return {"J": 309.0, "n": 36, "its": 100.0}, []
            # (names in the scale file, rel[frag], does the search run before it stops?)
            for names, frag, runs in ((list(P2.NAMES), 1.0, True), (list(P.NAMES), 1.0, False), (list(P2.NAMES), 0.9, False)):
                with open(scale, "w", encoding="utf-8") as f:
                    json.dump({"names": names, "rel": [0.03, 0.18, frag, 1.19, 0.013, 0.9, 0.001, 0.4]}, f)
                before = len(calls)
                with mock.patch.object(T2, "evaluate", fake), mock.patch.object(T2, "SCALE_FILE", scale), mock.patch.object(T2, "WEIGHTS", weights),                         mock.patch.object(T2, "FIRST_EVALS", os.path.join(tmp, "none.jsonl")), mock.patch.object(P, "cells_of", lambda which: [("r", "c")]),                         self.assertRaises(SystemExit):
                    T2.cmd_run([os.path.join(tmp, "run-%s-%s" % (len(names), frag)), "--workers", "1"])
                with open(weights, encoding="utf-8") as f:
                    self.assertEqual(f.read(), "recorded")
                if runs:
                    self.assertGreater(len(calls) - before, 40)                           # the whole search ran, then the file stopped it
                else:
                    self.assertEqual(len(calls) - before, 0)                              # the scale file stopped it before any evaluation

    def test_a_flat_surface_leaves_the_search_at_frag(self):
        with tempfile.TemporaryDirectory() as tmp:
            res, calls = self.run_search(tmp, lambda z: 309.0)
        self.assertFalse(res["accepted"])
        self.assertFalse(res["go_screen"])
        self.assertEqual(res["z"], list(T2.start_point()))
        self.assertEqual(res["w"], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(sum(1 for z, s in calls if s == T2.SEEDS and z is not None and z != T2.start_point()), 40)       # no fitted step to try

    def test_a_gain_under_the_line_is_not_accepted(self):
        def jfun(z):
            return 310.0 - 4.0 * (z[0] - 0.1) ** 2 - sum(4.0 * z[i] ** 2 for i in (1, 3, 4, 5, 6, 7))
        with tempfile.TemporaryDirectory() as tmp:
            res, _ = self.run_search(tmp, jfun)
        self.assertAlmostEqual(res["J_start_train"], 310.0 - 0.04, places=3)
        self.assertFalse(res["accepted"])                                               # the best fitted step gains 0.04 < 0.3
        self.assertEqual(res["z"], list(T2.start_point()))

    def test_a_step_that_does_not_hold_on_new_seeds_does_not_go_to_the_screen(self):
        target = {5: 0.5}

        def jfun(z):
            return 310.0 - 4.0 * sum((z[i] - target.get(i, 0.0)) ** 2 for i in range(8) if i != 2)

        def confirm(z):
            return 0.0 if z is None or z == T2.start_point() else -2.0                  # on seeds 4-6 every other point is worse
        with tempfile.TemporaryDirectory() as tmp:
            res, _ = self.run_search(tmp, jfun, confirm=confirm)
        self.assertTrue(res["accepted"])
        self.assertFalse(res["go_screen"])


if __name__ == "__main__":
    unittest.main()
