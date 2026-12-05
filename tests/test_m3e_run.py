"""M-3e tests (docs/orders/m3e-potential-order.md sections 4-5): the potential sub-solver of scripts/m3e_pot.py and the driver scripts/m3e_run.py. No kernel,
no file under build/ (the cells are toy instances, the kernel and the ship scripts are replaced by fakes). Needs ortools, numpy; never torch.
  python tests/test_m3e_run.py
`scripts/m3e_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import itertools
import json
import os
import random
import subprocess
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
import as1  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import m3d_run as R  # noqa: E402
import m3e_pot as P  # noqa: E402
import m3e_run as M  # noqa: E402
from test_assign_lns import sparse  # noqa: E402

CFG = {"k": 8, "n_draw": 4, "arms": ["B2", "B4", "P"], "scale": 4.0, "b4_w": [0.0, 0.0, 1.0, 0.0, 0.0], "p_w": [0.01, 0.0, 0.8, -0.2, 0.0],
       "weights_sha256": "x"}


def toy(seed=301, n_run=24):
    return sparse(random.Random(seed), n_run, 4, p_fail=0.2, tray_area=450.0)


def trial(seed):
    """(inst, prep, cur, free, fixed, cand) of one small neighbourhood of a random toy instance."""
    rnd = random.Random(seed)
    inst = sparse(rnd, rnd.randint(8, 12), 3, p_fail=0.15, tray_area=(250.0, 450.0, 700.0, 1000.0)[seed % 4])
    cur = inst.legalize([rnd.choice(inst.by_run[r]) for r in inst.runs])
    free = set(rnd.sample(inst.runs, rnd.randint(2, 4)))
    fixed = [c for c in cur if inst.run_of[c] not in free]
    fset = set(fixed)
    cand = [c for r in sorted(free) for c in inst.by_run[r] if inst.conf[c].isdisjoint(fset)]
    return inst, L.prepare(inst), cur, free, fixed, cand


def phi_of(inst, cur, free, fixed, cand, w, scale):
    ft = P.features(inst, cur, free, cand, set(fixed))
    return {c: int(round(scale * sum(wi * fi for wi, fi in zip(w, ft[c])))) for c in cand}


def brute(inst, fixed, free, phi):
    """(-routed runs, potential) of the best assignment of the freed runs by exhaustive search."""
    best = None
    for combo in itertools.product(*[[None] + list(inst.by_run[r]) for r in sorted(free)]):
        pick = [c for c in combo if c is not None]
        sol = list(fixed) + pick
        if not (inst.independent(sol) and inst.evaluate(sol)["valid"]):
            continue
        key = (-len(pick), sum(phi[c] for c in pick))
        if best is None or key < best:
            best = key
    return best


class Cells(unittest.TestCase):
    def test_the_fresh_cells_are_the_three_families_of_the_four_new_seeds(self):
        self.assertEqual(len(M.FRESH), 12)
        self.assertEqual(sorted(M.FRESH), sorted("f%d-n500-s%d" % (f, s) for f in (1, 3, 5) for s in (16, 17, 18, 19)))
        self.assertFalse(set(M.FRESH) & set(R.JUDGING))
        self.assertFalse(set(M.FRESH) & {c for _, c in R.SPENT})
        self.assertEqual(M.ROOT, "build/m3e")
        self.assertFalse(any(as1.parse(c)[2] >= 100 for c in M.FRESH))                     # no sealed seed

    def test_the_registered_constants(self):
        self.assertEqual((M.ARMS, M.READ_SEEDS, M.PASS_MEAN, M.SCALE, M.B4_WEIGHTS), (("B2", "B4", "P"), (1, 2, 3), 0.5, 4.0, [0.0, 0.0, 1.0, 0.0, 0.0]))
        self.assertEqual(P.NAMES, ("kill", "live", "frag", "churn", "deg"))
        self.assertEqual((M.B.SUB_DET, M.B.SUB_WALL, M.B.OVER), (2.0, 20.0, 1.25))
        self.assertEqual(os.path.basename(os.path.dirname(M.CONFIG)), "m3e")

    def test_the_library_offers_no_fresh_cell(self):
        for which in ("fresh", "judging", "m3e"):
            with self.assertRaises(SystemExit):
                P.cells_of(which)
        for root, cell in P.cells_of("design") + P.cells_of("screen"):
            self.assertNotIn(cell, M.FRESH)


class Features(unittest.TestCase):
    def test_the_features_are_the_definitions_of_section_4(self):
        for seed in range(12):
            inst, prep, cur, free, fixed, cand = trial(seed)
            fset = set(fixed)
            routed = {inst.run_of[c] for c in cur}
            O = {u for r in inst.runs if r not in routed and r not in free for u in inst.by_run[r]}
            Lv = {u for u in O if not (inst.conf[u] & fset)}
            n_live = {}
            for u in Lv:
                n_live[inst.run_of[u]] = n_live.get(inst.run_of[u], 0) + 1
            mine = {c for c in cur if inst.run_of[c] in free}
            ft = P.features(inst, cur, free, cand, fset)
            self.assertEqual(sorted(ft), sorted(cand))
            for c in cand:
                kill = len(inst.conf[c] & O)
                live = len(inst.conf[c] & Lv)
                frag = sum(1.0 / n_live[inst.run_of[u]] for u in inst.conf[c] & Lv)
                churn = len(inst.conf[c] & mine)
                deg = len(inst.conf[c])
                got = ft[c]
                self.assertEqual((got[0], got[1], got[3], got[4]), (kill, live, churn, deg), (seed, c))
                self.assertAlmostEqual(got[2], frag, places=9)
                self.assertGreaterEqual(kill, live)
                self.assertLessEqual(frag, live + 1e-9)

    def test_some_instances_have_something_to_tell_apart(self):
        seen = 0
        for seed in range(12):
            inst, prep, cur, free, fixed, cand = trial(seed)
            ft = P.features(inst, cur, free, cand, set(fixed))
            seen += len({tuple(v) for v in ft.values()}) > 1
        self.assertGreaterEqual(seen, 8)


class SubSolve(unittest.TestCase):
    def run_sub(self, sub, t, seed=1):
        inst, prep, cur, free, fixed, cand = t
        return sub(inst, prep, cur, free, 5.0, 30.0, seed)

    def test_without_weights_it_is_the_default_sub_solver(self):
        for seed in range(10):
            t = trial(seed)
            a = self.run_sub(P.make_sub(None, 4.0), t)
            b = self.run_sub(L2.fast_subsolve, t)
            self.assertEqual(a[1:3], b[1:3], seed)
            self.assertEqual(sorted(a[0]), sorted(b[0]), seed)

    def test_the_count_stays_maximal_and_the_potential_is_minimal_among_the_maximal_sets(self):
        strict = 0
        for seed in range(40):
            rnd = random.Random(1000 + seed)
            t = trial(seed)
            inst, prep, cur, free, fixed, cand = t
            w = [round(rnd.uniform(-1.5, 1.5), 2) for _ in P.NAMES]
            scale = (1.0, 4.0)[seed % 2]
            phi = phi_of(inst, cur, free, fixed, cand, w, scale)
            new, name, ncand, det, cut = self.run_sub(P.make_sub(w, scale), t)
            self.assertEqual(name, "OPTIMAL", seed)
            self.assertFalse(cut)
            self.assertEqual(ncand, len(cand))
            self.assertTrue(set(fixed) <= set(new), seed)
            self.assertTrue(inst.evaluate(new)["valid"], seed)
            best = brute(inst, fixed, free, phi)
            got = (-(len(new) - len(fixed)), sum(phi[c] for c in new if c in phi))
            self.assertEqual(got, best, (seed, w, scale))
            dflt = self.run_sub(L2.fast_subsolve, t)[0]
            self.assertEqual(len(dflt), len(new), seed)
            self.assertLessEqual(got[1], sum(phi[c] for c in dflt if c in phi))
            strict += got[1] < sum(phi[c] for c in dflt if c in phi)
        self.assertGreaterEqual(strict, 3)                                                    # the potential does choose between equal-count sets

    def test_the_sign_of_a_weight_turns_the_choice_around(self):
        up = down = 0
        for seed in range(40):
            t = trial(seed)
            inst, prep, cur, free, fixed, cand = t
            w = [1.0, 0.0, 0.0, 0.0, 0.0]
            phi = phi_of(inst, cur, free, fixed, cand, w, 1.0)
            a = self.run_sub(P.make_sub(w, 1.0), t)[0]
            b = self.run_sub(P.make_sub([-x for x in w], 1.0), t)[0]
            self.assertEqual(len(a), len(b), seed)
            pa, pb = (sum(phi[c] for c in s if c in phi) for s in (a, b))
            self.assertLessEqual(pa, pb, seed)
            up += pa < pb
        self.assertGreaterEqual(up, 3)

    def test_the_feature_values_enter_through_the_scale_and_rounding(self):
        t = trial(3)
        inst, prep, cur, free, fixed, cand = t
        w = [0.3, 0.0, 0.7, 0.0, 0.1]
        seen = []

        class Spy:
            pass

        orig = P.features

        def spy(*a, **k):
            seen.append(a[3])
            return orig(*a, **k)

        with mock.patch.object(P, "features", spy):
            self.run_sub(P.make_sub(w, 4.0), t)
            self.run_sub(P.make_sub(None, 4.0), t)
        self.assertEqual(len(seen), 1)                                                        # w None never computes a feature
        self.assertEqual(sorted(seen[0]), sorted(cand))


class Curve(unittest.TestCase):
    def test_the_routed_count_at_a_cpu_time_is_the_last_iteration_that_ended_within_it(self):
        curve = [[1.0, 10, 1, True], [2.0, 11, 1, True], [2.5, 11, 0, False], [3.0, 13, 2, True]]
        self.assertIsNone(P.routed_at(curve, 0.5))
        self.assertEqual(P.routed_at(curve, 1.0), 10)
        self.assertEqual(P.routed_at(curve, 2.0), 11)
        self.assertEqual(P.routed_at(curve, 2.9), 11)
        self.assertEqual(P.routed_at(curve, 3.0), 13)
        self.assertEqual(P.routed_at(curve, 99.0), 13)


class Run(unittest.TestCase):
    def test_b2_is_the_plain_run_and_b4_and_p_use_the_potential_with_the_frozen_weights(self):
        inst = toy()
        made = []

        def fake_make(w, scale):
            made.append((w, scale))
            return "SUB-%d" % len(made)

        seen = {}

        def fake(inst, budget_s, k, n_draw, scorer, seed, **kw):
            seen[len(seen)] = (scorer, kw.get("sub"), k, n_draw, seed)
            return [], {}

        with mock.patch.object(M.P, "make_sub", fake_make), mock.patch.object(M.L2, "lns2", fake), mock.patch.object(M.B.L2, "lns2", fake):
            for name in ("B2", "B4", "P"):
                M.run_method(inst, name, CFG, 7, 1.0)
        self.assertEqual(made, [(CFG["b4_w"], 4.0), (CFG["p_w"], 4.0)])
        self.assertEqual([s[1] for s in seen.values()], [None, "SUB-1", "SUB-2"])
        self.assertTrue(all(isinstance(s[0], L2.Cover) for s in seen.values()))
        self.assertEqual({(s[2], s[3], s[4]) for s in seen.values()}, {(8, 4, 7)})

    def test_every_arm_gives_a_valid_assignment_and_a_record_of_the_registered_shape(self):
        inst = toy()
        out = {n: M.run_method(inst, n, CFG, 1, float("inf"), max_iters=6) for n in M.ARMS}
        for n, r in out.items():
            self.assertEqual((r["method"], r["k"], r["n_draw"]), (n, 8, 4))
            self.assertTrue(r["valid"])
            self.assertFalse(r["over_budget"])
            self.assertNotIn("wall", r["info"])
            self.assertEqual(r["routed"], len(r["sol"]))
            self.assertEqual(r["info"]["scorer"], "Cover")
        for bad in ("B0", "B1", "B3", "L", "L3"):
            with self.assertRaises(ValueError):
                M.run_method(inst, bad, CFG, 1, 1.0)

    def test_the_potential_is_inside_the_budget(self):
        inst = toy()
        real = P.make_sub
        seen = {}

        def slow_make(w, scale):
            import time
            time.sleep(0.15)
            return real(w, scale)

        def fake(inst, budget_s, k, n_draw, scorer, seed, **kw):
            seen["left"] = budget_s
            return [], {}

        with mock.patch.object(M.P, "make_sub", slow_make), mock.patch.object(M.L2, "lns2", fake):
            r = M.run_method(inst, "B4", CFG, 1, 1.0)
        self.assertLess(seen["left"], 0.9)
        self.assertGreater(seen["left"], 0.0)
        self.assertGreaterEqual(r["wall"], 0.14)                                                # sleep may return a few ms early on Windows

    def test_over_budget_is_exactly_beyond_one_and_a_quarter_budgets_on_a_fixed_clock(self):
        inst = toy()

        class Clock:
            def __init__(self, ticks):
                self.ticks = iter(ticks)

            def perf_counter(self):
                return next(self.ticks)

        for name in ("B4", "P"):
            for wall, over in ((0.9, False), (1.2, False), (1.25, False), (1.26, True), (3.0, True)):
                with mock.patch.object(M.L2, "lns2", lambda *a, **kw: ([], {})), mock.patch.object(M, "time", Clock([0.0, 0.0, wall])):
                    self.assertEqual(M.run_method(inst, name, CFG, 1, 1.0)["over_budget"], over, (name, wall))

    def test_a_read_has_three_seeds_per_arm_in_the_registered_order_and_every_replay_is_equal(self):
        inst = toy()
        out = []
        res = M.read_cell(inst, "toy", CFG, per_run=0.03, log=out.append)
        self.assertEqual(res["seeds"], [1, 2, 3])
        self.assertEqual(list(res["methods"]), ["B2", "B4", "P"])
        for m in CFG["arms"]:
            self.assertEqual([r["seed"] for r in res["methods"][m]], [1, 2, 3])
            self.assertTrue(all(r["valid"] for r in res["methods"][m]))
            self.assertTrue(res["replay"][m]["equal"], m)
        self.assertEqual(res["runs"], 24)
        self.assertAlmostEqual(res["budget_s"], 0.72)
        self.assertEqual(res["config"], {k: CFG[k] for k in ("k", "n_draw", "arms", "scale", "b4_w", "p_w", "weights_sha256")})
        order = [(int(s.split()[1]), s.split()[2]) for s in out if s.startswith("  seed")]
        self.assertEqual(order, [(s, m) for s in (1, 2, 3) for m in CFG["arms"]])
        json.dumps(res)

    def test_only_the_frozen_arms_are_read(self):
        res = M.read_cell(toy(), "toy", dict(CFG, arms=["B2", "B4"]), per_run=0.02, log=lambda s: None)
        self.assertEqual(list(res["methods"]), ["B2", "B4"])
        self.assertEqual(list(res["replay"]), ["B2", "B4"])

    def test_a_replay_that_gives_another_solution_is_reported_as_different(self):
        inst = toy()
        calls = {"n": 0}
        real = M.run_method

        def odd(inst_, name, cfg, seed, budget, max_iters=None, skip=()):
            r = real(inst_, name, cfg, seed, budget, max_iters=max_iters, skip=skip)
            if name == "B4" and budget == float("inf"):
                r = dict(r, sol=r["sol"] + [-1])
            return r

        with mock.patch.object(M, "run_method", odd):
            res = M.read_cell(inst, "toy", CFG, per_run=0.02, log=lambda s: None)
        self.assertEqual({m: res["replay"][m]["equal"] for m in CFG["arms"]}, {"B2": True, "B4": False, "P": True})


class Frozen(unittest.TestCase):
    W = [0.01, 0.0, 0.8, -0.2, 0.0]

    def weights(self, tmp, kn=(90, 128), **change):
        d = {"names": list(P.NAMES), "w": list(self.W), "z": [0.35, 0.0, 0.8, -0.17, 0.0], "scale": 4.0, "J_train": 330.1, "J_start_train": 329.0,
             "confirm": {"B2": 1.0, "start": 2.0, "final": 3.0}, "n_evals": 21}
        d.update(change)
        p = os.path.join(tmp, "p-weights.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f)
        b2 = os.path.join(tmp, "b2.json")
        with open(b2, "w", encoding="utf-8") as f:
            json.dump({"k": kn[0], "n_draw": kn[1]}, f)
        return p, b2

    def frozen(self, tmp, kn=(90, 128), **change):
        p, b2 = self.weights(tmp, kn)
        out = os.path.join(tmp, "m3e")
        with mock.patch.object(M, "B2_CONFIG", b2):
            self.assertEqual(M.cmd_freeze(["--weights", p, "--out", out]), 0)
        cp = os.path.join(out, "config.json")
        if change:
            with open(cp, encoding="utf-8") as f:
                c = json.load(f)
            c.update(change)
            with open(cp, "w", encoding="utf-8") as f:
                json.dump(c, f)
        return cp, b2

    def test_the_freeze_writes_the_configuration_and_the_weights_next_to_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, b2 = self.frozen(tmp)
            self.assertTrue(os.path.exists(os.path.join(os.path.dirname(cp), "p-weights.json")))
            with open(cp, encoding="utf-8") as f:
                c = json.load(f)
            self.assertEqual((c["k"], c["n_draw"], c["arms"], c["scale"], c["b4_w"], c["p_w"]), (90, 128, ["B2", "B4", "P"], 4.0, M.B4_WEIGHTS, self.W))
            self.assertEqual(c["weights_sha256"], M.B.sha256_file(os.path.join(os.path.dirname(cp), "p-weights.json")))
            self.assertEqual(c["train"]["confirm"], {"B2": 1.0, "start": 2.0, "final": 3.0})
            with mock.patch.object(M, "B2_CONFIG", b2), mock.patch.object(M.B, "frozen_ok", lambda p: True):
                cfg = M.load_frozen(cp)
            self.assertEqual(cfg, {k: c[k] for k in ("k", "n_draw", "arms", "scale", "b4_w", "p_w", "weights_sha256")})

    def test_a_second_freeze_is_refused_and_a_file_that_is_not_the_trainers_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.frozen(tmp)
            p, b2 = os.path.join(tmp, "p-weights.json"), os.path.join(tmp, "b2.json")
            with mock.patch.object(M, "B2_CONFIG", b2), self.assertRaises(SystemExit):
                M.cmd_freeze(["--weights", p, "--out", os.path.join(tmp, "m3e")])
        for change in ({"names": ["kill", "live", "frag", "churn"]}, {"scale": 1.0}, {"w": [1.0, 2.0]}, {"z": [1.0]}):
            with tempfile.TemporaryDirectory() as tmp:
                p, b2 = self.weights(tmp, **change)
                with mock.patch.object(M, "B2_CONFIG", b2), self.assertRaises(SystemExit, msg=change):
                    M.cmd_freeze(["--weights", p, "--out", os.path.join(tmp, "m3e")])

    def test_another_weights_file_of_the_same_name_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, b2 = self.weights(tmp)
            out = os.path.join(tmp, "m3e")
            os.makedirs(out)
            other = os.path.join(out, "p-weights.json")
            with open(other, "w", encoding="utf-8") as f:
                f.write("another search")
            with mock.patch.object(M, "B2_CONFIG", b2), self.assertRaises(SystemExit):
                M.cmd_freeze(["--weights", p, "--out", out])
            with open(other, encoding="utf-8") as f:
                self.assertEqual(f.read(), "another search")
            self.assertFalse(os.path.exists(os.path.join(out, "config.json")))

    def test_a_p_that_holds_the_hand_potential_or_the_wrong_number_of_weights_is_refused_although_its_file_is_consistent(self):
        # the file and the sha256 agree with the configuration, so only the check of P's weights themselves can refuse
        for w in (list(M.B4_WEIGHTS), [1.0, 2.0], [0.01, 0.0, 0.8, -0.2, 0.0, 0.0]):
            with tempfile.TemporaryDirectory() as tmp:
                cp, b2 = self.frozen(tmp)
                wp = os.path.join(os.path.dirname(cp), "p-weights.json")
                with open(wp, "w", encoding="utf-8") as f:
                    json.dump({"w": w}, f)
                with open(cp, encoding="utf-8") as f:
                    c = json.load(f)
                c.update({"p_w": w, "weights_sha256": M.B.sha256_file(wp)})
                with open(cp, "w", encoding="utf-8") as f:
                    json.dump(c, f)
                with mock.patch.object(M, "B2_CONFIG", b2), mock.patch.object(M.B, "frozen_ok", lambda q: True), self.assertRaises(SystemExit, msg=w):
                    M.load_frozen(cp)

    def test_a_search_that_found_nothing_leaves_no_second_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, b2 = self.weights(tmp, w=[0.0, 0.0, 1.0, 0.0, 0.0])
            out = os.path.join(tmp, "m3e")
            with mock.patch.object(M, "B2_CONFIG", b2):
                M.cmd_freeze(["--weights", p, "--out", out])
                with open(os.path.join(out, "config.json"), encoding="utf-8") as f:
                    c = json.load(f)
                self.assertEqual((c["arms"], c["p_w"], c["p_not_read"]), (["B2", "B4"], None, "equals B4"))
                self.assertEqual(os.listdir(out), ["config.json"])
                with mock.patch.object(M.B, "frozen_ok", lambda q: True):
                    self.assertEqual(M.load_frozen(os.path.join(out, "config.json"))["arms"], ["B2", "B4"])

    def test_p_is_left_out_without_weights_or_on_request_and_nothing_of_it_is_frozen(self):
        for args, why in (([], "no weights"), (["--weights", "W"], None), (["--weights", "W", "--without-p"], "--without-p")):
            with tempfile.TemporaryDirectory() as tmp:
                p, b2 = self.weights(tmp)
                out = os.path.join(tmp, "m3e")
                args = [p if x == "W" else x for x in args]
                with mock.patch.object(M, "B2_CONFIG", b2):
                    self.assertEqual(M.cmd_freeze(args + ["--out", out]), 0)
                    with open(os.path.join(out, "config.json"), encoding="utf-8") as f:
                        c = json.load(f)
                    self.assertEqual(c["p_not_read"], why)
                    if why:
                        self.assertEqual((c["arms"], c["p_w"], c["weights_file"], c["weights_sha256"]), (["B2", "B4"], None, None, None))
                        self.assertEqual(os.listdir(out), ["config.json"])                         # no weights file is copied
                        with mock.patch.object(M.B, "frozen_ok", lambda q: True):
                            self.assertEqual(M.load_frozen(os.path.join(out, "config.json"))["arms"], ["B2", "B4"])
                    else:
                        self.assertEqual(c["arms"], ["B2", "B4", "P"])
                    if args:
                        self.assertEqual(c["train"]["confirm"], {"B2": 1.0, "start": 2.0, "final": 3.0})

    def test_a_changed_weights_file_or_a_foreign_configuration_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, b2 = self.frozen(tmp)
            with open(os.path.join(os.path.dirname(cp), "p-weights.json"), "ab") as f:
                f.write(b" ")
            with mock.patch.object(M, "B2_CONFIG", b2), mock.patch.object(M.B, "frozen_ok", lambda p: True), self.assertRaises(SystemExit):
                M.load_frozen(cp)
        for change in ({"k": 60}, {"n_draw": 64}, {"scale": 1.0}, {"b4_w": [1.0, 0.0, 0.0, 0.0, 0.0]}, {"arms": ["B4", "B2", "P"]}, {"arms": ["B2", "P"]},
                       {"arms": ["B2", "B4", "P", "B4"]}, {"arms": ["B2"]}, {"arms": ["B2", "B4"]}, {"names": ["a", "b", "c", "d", "e"]},
                       {"p_w": [0.0, 0.0, 1.0, 0.0, 0.0], "weights_sha256": "0" * 64}, {"weights_sha256": "0" * 64}, {"p_w": [0.01, 0.0, 0.8, -0.2, 0.1]}):
            with tempfile.TemporaryDirectory() as tmp:
                cp, b2 = self.frozen(tmp, **change)
                with mock.patch.object(M, "B2_CONFIG", b2), mock.patch.object(M.B, "frozen_ok", lambda p: True), self.assertRaises(SystemExit, msg=change):
                    M.load_frozen(cp)

    def test_a_read_needs_the_freeze_and_is_done_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, b2 = self.frozen(tmp)
            with mock.patch.object(M, "B2_CONFIG", b2), mock.patch.object(M.B, "frozen_ok", lambda p: False), self.assertRaises(SystemExit):
                M.load_frozen(cp)
            out = os.path.join(tmp, "out")
            os.makedirs(os.path.join(out, "f1-n500-s16"))
            with open(os.path.join(out, "f1-n500-s16", "m3e.t.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            with mock.patch.object(M, "load_frozen", side_effect=AssertionError("must refuse before loading")):
                with self.assertRaises(SystemExit):
                    M.cmd_read([M.ROOT, "f1-n500-s16", "t", "--config", cp, "--out", out])

    def test_only_a_fresh_cell_of_the_root_is_read(self):
        with mock.patch.object(M, "load_frozen", side_effect=AssertionError("must refuse before loading")):
            for root, cell in ((M.ROOT, "f1-n500-s15"), (M.ROOT, "f1-n500-s9"), (M.ROOT, "f1-n500-s100"), ("build/m3c", "f1-n500-s16"),
                               ("build/m3e", "f2-n500-s16"), (M.ROOT, "toy")):
                with self.assertRaises(SystemExit, msg=(root, cell)):
                    M.cmd_read([root, cell, "t", "--out", "x"])

    def test_a_read_writes_its_file_and_a_second_read_is_refused(self):
        inst = toy()
        with tempfile.TemporaryDirectory() as tmp:
            cp, b2 = self.frozen(tmp, kn=(8, 4))
            out = os.path.join(tmp, "out")
            args = [M.ROOT, "f1-n500-s16", "t", "--config", cp, "--out", out, "--budget-per-run", "0.02"]
            with mock.patch.object(M, "B2_CONFIG", b2), mock.patch.object(M.B, "frozen_ok", lambda p: True), \
                    mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)), \
                    mock.patch.object(M.B, "head_commit", lambda: "abc"):
                self.assertEqual(M.cmd_read(list(args)), 0)
                with open(os.path.join(out, "f1-n500-s16", "m3e.t.json"), encoding="utf-8") as f:
                    rd = json.load(f)
                self.assertEqual(rd["config"]["arms"], ["B2", "B4", "P"])
                self.assertEqual((rd["config"]["k"], rd["config"]["n_draw"], rd["head"]), (8, 4, "abc"))
                self.assertTrue(all(rd["replay"][m]["equal"] for m in rd["config"]["arms"]))
                with self.assertRaises(SystemExit):
                    M.cmd_read(list(args))


ITERS = {"B2": 120, "B4": 100, "P": 110}


def make_read(cell, vals, arms, bad=None, same=()):
    methods = {m: [{"method": m, "seed": s, "k": 90, "n_draw": 128, "routed": x, "cost": 1.0, "valid": True, "wall": 49.0, "over_budget": False,
                    "info": {"iters": ITERS[m] + 10 * i, "legalized": 0, "start": 250, "gain": 1, "time_cut": 0, "cut_iters": []},
                    "sol": [sum(map(ord, m)), s, x]} for i, (s, x) in enumerate(zip((1, 2, 3), v))] for m, v in vals.items()}
    for (a, b), s in same:
        methods[b][s - 1]["sol"] = list(methods[a][s - 1]["sol"])
    rd = {"cell": cell, "seeds": [1, 2, 3], "config": {"k": 90, "n_draw": 128, "arms": list(arms), "scale": 4.0, "b4_w": M.B4_WEIGHTS,
                                                        "p_w": CFG["p_w"], "weights_sha256": "x"},
          "methods": methods, "replay": {m: {"equal": True} for m in arms}}
    if bad:
        bad(rd)
    return rd


def twelve_reads(gains, arms=("B2", "B4", "P")):
    """gains: {arm: its gain over B2 on each of the twelve cells (a list of 12) in the order of M.FRESH}."""
    reads = {}
    for i, cell in enumerate(M.FRESH):
        base = 300 + 3 * i
        b2 = [base, base + 1, base - 1]
        vals = {"B2": b2}
        for m in arms:
            if m != "B2":
                vals[m] = [x + gains[m][i] for x in b2]
        reads[cell] = make_read(cell, vals, arms)
    return reads


ARMS3 = ["B2", "B4", "P"]


class Gate(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(M.classify(0.5, 0.01), "pass")
        self.assertEqual(M.classify(0.49, 0.5), "borderline")
        self.assertEqual(M.classify(0.8, -0.1), "borderline")
        self.assertEqual(M.classify(0.49, -0.1), "fail")
        self.assertEqual(M.classify(0.8, 0.0), "borderline")
        self.assertEqual(M.classify(0.3, 0.0), "fail")

    def test_g3f_is_b4_over_b2_and_g3g_is_p_over_b4(self):
        g4 = [0.5, 1.0, 0.0, 1.5, 0.5, 1.0, 0.0, 1.0, 0.5, 1.5, 1.0, 0.5]
        gp = [x + 0.7 + (0.2 if i % 2 else -0.1) for i, x in enumerate(g4)]
        g = M.gate_reads(twelve_reads({"B4": g4, "P": gp}), ARMS3)
        self.assertTrue(g["ok"], g["problems"])
        order = {c: i for i, c in enumerate(M.FRESH)}
        f = dict(zip(g["cells"], g["g3f"]["values"]))
        gg = dict(zip(g["cells"], g["g3g"]["values"]))
        pb = dict(zip(g["cells"], g["p_minus_b2"]["values"]))
        for c in M.FRESH:
            self.assertAlmostEqual(f[c], g4[order[c]], places=9)
            self.assertAlmostEqual(gg[c], gp[order[c]] - g4[order[c]], places=9)
            self.assertAlmostEqual(pb[c], gp[order[c]], places=9)
        self.assertEqual(g["g3f"]["verdict"], M.classify(g["g3f"]["mean"], g["g3f"]["lower"]))
        self.assertEqual(g["g3g"]["verdict"], M.classify(g["g3g"]["mean"], g["g3g"]["lower"]))
        self.assertEqual(g["p_minus_b2"]["verdict"], M.classify(g["p_minus_b2"]["mean"], g["p_minus_b2"]["lower"]))        # G3h
        # without P (a search that found nothing): only G3f
        g = M.gate_reads(twelve_reads({"B4": g4}, arms=("B2", "B4")), ["B2", "B4"])
        self.assertTrue(g["ok"], g["problems"])
        self.assertEqual((g["g3g"], g["p_minus_b2"]), (None, None))
        self.assertEqual(g["g3f"]["verdict"], M.classify(g["g3f"]["mean"], g["g3f"]["lower"]))
        # B2 alone is not a comparison
        g = M.gate_reads(twelve_reads({}, arms=("B2",)), ["B2"])
        self.assertTrue(g["ok"], g["problems"])
        self.assertEqual((g["g3f"], g["g3g"]), (None, None))

    def test_the_verdict_is_the_bootstrap_of_the_cell_differences(self):
        gains = [1.0, 0.5, 1.5, 1.0, 0.0, 2.0, 1.0, 0.5, 1.5, 1.0, 1.0, 0.5]
        g = M.gate_reads(twelve_reads({"B4": gains, "P": [x + 1.0 for x in gains]}), ARMS3)
        import m0b_gate
        self.assertAlmostEqual(g["g3f"]["mean"], sum(gains) / 12)
        self.assertEqual(g["g3f"]["lower"], m0b_gate.bootstrap_lower(g["g3f"]["values"]))
        self.assertEqual(g["g3g"]["lower"], m0b_gate.bootstrap_lower(g["g3g"]["values"]))
        self.assertAlmostEqual(g["g3g"]["mean"], 1.0)
        self.assertEqual(g["g3g"]["verdict"], "pass")
        self.assertEqual((g["seed"], g["draws"], g["pass_mean"]), (20260925, 10000, 0.5))

    def test_values_are_the_means_over_the_three_seeds(self):
        g = M.gate_reads(twelve_reads({"B4": [3.0] * 12, "P": [1.0] * 12}), ARMS3)
        self.assertEqual(g["cells"], sorted(M.FRESH))
        i = g["cells"].index("f3-n500-s17")
        k = M.FRESH.index("f3-n500-s17")
        base = 300 + 3 * k
        self.assertAlmostEqual(g["values"]["B2"][i], base + 0.0, places=9)
        self.assertAlmostEqual(g["values"]["B4"][i], base + 3.0, places=9)
        self.assertAlmostEqual(g["values"]["P"][i], base + 1.0, places=9)

    def test_the_report_items(self):
        reads = twelve_reads({"B4": [1.0] * 12, "P": [2.0] * 12})
        for c in M.FRESH[:5]:
            for s in (1, 2):
                reads[c]["methods"]["P"][s - 1]["sol"] = list(reads[c]["methods"]["B4"][s - 1]["sol"])
        g = M.gate_reads(reads, ARMS3)
        self.assertEqual(g["same_solution"], {"B4-B2": {"pairs": 0, "of": 36}, "P-B2": {"pairs": 0, "of": 36}, "P-B4": {"pairs": 10, "of": 36}})
        self.assertEqual({m: round(v, 6) for m, v in g["iters"].items()}, {"B2": 130.0, "B4": 110.0, "P": 120.0})
        self.assertEqual(sorted(g["by_family"]["B4"]), ["f1", "f3", "f5"])
        i1 = [i for i, c in enumerate(M.FRESH) if c.startswith("f1")]
        self.assertAlmostEqual(g["by_family"]["B2"]["f1"], sum(300 + 3 * i for i in i1) / len(i1))
        self.assertFalse(g["weak_power"])

    def test_a_run_that_is_not_clean_is_a_problem(self):
        def invalid(rd):
            rd["methods"]["P"][1]["valid"] = False

        def over(rd):
            rd["methods"]["B2"][2]["over_budget"] = True

        def legalized(rd):
            rd["methods"]["B4"][0]["info"]["legalized"] = 2

        def replay(rd):
            rd["replay"]["B4"]["equal"] = False

        def no_replay(rd):
            del rd["replay"]["P"]

        def few(rd):
            rd["methods"]["B4"].pop()

        def other_k(rd):
            rd["methods"]["B4"][0]["k"] = 60

        def other_n(rd):
            rd["methods"]["P"][2]["n_draw"] = 64

        def config(rd):
            rd["config"]["p_w"] = [0.0, 0.0, 0.0, 0.0, 1.0]

        def no_arm(rd):
            del rd["methods"]["B4"]

        def other_arms(rd):
            rd["config"]["arms"] = ["B2", "P", "B4"]

        for bad, word in ((invalid, "valid"), (over, "over_budget"), (legalized, "legalized"), (replay, "replay"), (no_replay, "replay"), (few, "has 2 runs"),
                          (other_k, "k 60"), (other_n, "N 64"), (config, "another configuration"), (other_arms, "another configuration"), (no_arm, "has 0 runs")):
            reads = twelve_reads({"B4": [1.0] * 12, "P": [1.0] * 12})
            bad(reads["f5-n500-s18"])
            g = M.gate_reads(reads, ARMS3)
            self.assertFalse(g["ok"], word)
            self.assertTrue(any(word in p and "f5-n500-s18" in p for p in g["problems"]), (word, g["problems"]))
        self.assertTrue(M.gate_reads(twelve_reads({"B4": [1.0] * 12, "P": [1.0] * 12}), ARMS3)["ok"])

    def test_a_missing_or_foreign_cell_and_other_frozen_arms_are_problems(self):
        reads = twelve_reads({"B4": [1.0] * 12, "P": [1.0] * 12})
        del reads["f1-n500-s19"]
        g = M.gate_reads(reads, ARMS3)
        self.assertFalse(g["ok"])
        self.assertTrue(any("f1-n500-s19" in p and "not read" in p for p in g["problems"]))
        for foreign in ("f1-n500-s15", "f1-n500-s9", "f1-n500-s100"):
            reads = twelve_reads({"B4": [1.0] * 12, "P": [1.0] * 12})
            reads[foreign] = reads["f1-n500-s16"]
            g = M.gate_reads(reads, ARMS3)
            self.assertTrue(any(foreign in p and "not a fresh cell" in p for p in g["problems"]), foreign)
        g = M.gate_reads(twelve_reads({"B4": [1.0] * 12, "P": [1.0] * 12}), ["B2", "B4"])           # the reads hold an arm the freeze did not name
        self.assertEqual(sum("another configuration" in p for p in g["problems"]), 12)

    def test_fewer_than_ten_cells_is_weak_power(self):
        reads = twelve_reads({"B4": [1.0] * 12, "P": [1.0] * 12})
        for n, weak in ((9, True), (10, False), (12, False)):
            g = M.gate_reads({c: reads[c] for c in M.FRESH[:n]}, ARMS3, expected=M.FRESH[:n])
            self.assertEqual(g["weak_power"], weak, n)
            self.assertEqual(len(g["cells"]), n)

    def test_the_command_reads_the_cells_of_the_root_writes_once_and_exits_nonzero_on_a_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, reads_dir = os.path.join(tmp, "root"), os.path.join(tmp, "reads")
            reads = twelve_reads({"B4": [1.0] * 12, "P": [2.0] * 12})
            for c, rd in reads.items():
                os.makedirs(os.path.join(root, c))
                os.makedirs(os.path.join(reads_dir, c))
                with open(os.path.join(reads_dir, c, "m3e.t.json"), "w", encoding="utf-8") as f:
                    json.dump(rd, f)
            os.makedirs(os.path.join(root, "f1-n500-s99"))                      # a cell without a read is ignored
            cp = os.path.join(tmp, "config.json")
            with open(cp, "w", encoding="utf-8") as f:
                json.dump({"arms": ARMS3}, f)
            out = os.path.join(tmp, "g3.json")
            seen = []
            with mock.patch.object(as1, "refuse", lambda d: seen.append(os.path.basename(d))), mock.patch.object(M.R, "freeze_before_reads", lambda c, p: []):
                self.assertEqual(M.cmd_gate([out, "--root", root, "--reads", reads_dir, "--name", "t", "--config", cp]), 0)
                self.assertEqual(sorted(seen), sorted(M.FRESH))
                with open(out, encoding="utf-8") as f:
                    g = json.load(f)
                self.assertEqual((g["arms"], g["g3f"]["verdict"], g["g3g"]["verdict"], len(g["cells"])), (ARMS3, "pass", "pass", 12))
                with self.assertRaises(SystemExit):
                    M.cmd_gate([out, "--root", root, "--reads", reads_dir, "--name", "t", "--config", cp])
            with mock.patch.object(as1, "refuse", lambda d: None), mock.patch.object(M.R, "freeze_before_reads", lambda c, p: ["too early"]):
                self.assertEqual(M.cmd_gate([os.path.join(tmp, "g2.json"), "--root", root, "--reads", reads_dir, "--name", "t", "--config", cp]), 1)
                with open(os.path.join(tmp, "g2.json"), encoding="utf-8") as f:
                    self.assertFalse(json.load(f)["ok"])


class Verify(unittest.TestCase):
    def test_the_kernel_check_is_for_a_pass_or_a_borderline_of_either_gate(self):
        ok = {"ok": True}
        for f, g, want in (("pass", None, True), ("borderline", None, True), ("fail", "pass", True), ("fail", "borderline", True), ("fail", "fail", False),
                           ("fail", None, False)):
            gate = dict(ok, g3f={"verdict": f}, g3g=None if g is None else {"verdict": g})
            self.assertEqual(M.verify_allowed(gate), want, (f, g))
        self.assertFalse(M.verify_allowed({"ok": False, "g3f": {"verdict": "pass"}, "g3g": None}))
        self.assertFalse(M.verify_allowed({"ok": True, "g3f": None, "g3g": None}))

    def gate_file(self, tmp, verdict):
        gp = os.path.join(tmp, "g.json")
        with open(gp, "w", encoding="utf-8") as f:
            json.dump({"ok": True, "g3f": {"verdict": verdict}, "g3g": None}, f)
        return gp

    def test_it_stops_before_the_kernel_when_it_is_not_allowed(self):
        import ship_run
        with tempfile.TemporaryDirectory() as tmp:
            gp = self.gate_file(tmp, "fail")
            # the ship root is the right one and the cell does not exist: only the gate can be what stops it
            with mock.patch.object(ship_run, "SHIP", M.ROOT), self.assertRaises(SystemExit) as e:
                M.cmd_verify([M.ROOT, "f1-n500-s16", "t", "--gate", gp])
            self.assertIn("the kernel check is for", str(e.exception))

    def test_it_stops_when_the_ship_root_of_the_kernel_runner_is_not_the_cells_root(self):
        import ship_run
        with tempfile.TemporaryDirectory() as tmp:
            gp = self.gate_file(tmp, "pass")
            with mock.patch.object(ship_run, "SHIP", os.path.join(tmp, "elsewhere")), self.assertRaises(SystemExit) as e:
                M.cmd_verify([M.ROOT, "f1-n500-s16", "t", "--gate", gp])
            self.assertIn("SHIP_ROOT", str(e.exception))


if __name__ == "__main__":
    unittest.main()
