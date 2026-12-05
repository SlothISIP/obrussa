"""RO: OM-G's plan as public slot features, the hand rule F, the guards and the decision table."""
from pathlib import Path
import sys
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import numpy as np
import gen_env as E
import gen_es as GE
import gen_plan as P
import rl_plan as O
import rl_search as RS


def obs_toy(n=8, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, len(E.FEATURES))).astype(np.float32)
    mask = np.ones(n, bool)
    mask[-1] = False
    return {"x": x, "mask": mask}


def walk(center, order, n=8, steps=None, seed=0):
    """Pick slots one by one on a fixed toy observation, masking what was tried."""
    obs = obs_toy(n, seed)
    q = np.random.default_rng(seed + 1).standard_normal(n).astype(np.float32)
    tried, out = set(), []
    for _ in range(steps or int(obs["mask"].sum())):
        a = P.act(obs, q, center, order, tried)
        out.append(a)
        tried.add(a)
        obs["mask"][a] = False
    return out


class PlanFeatureTests(unittest.TestCase):
    def test_zero_phi_is_rn_policy(self):
        obs = obs_toy()
        q = np.random.default_rng(3).standard_normal(8).astype(np.float32)
        theta = np.random.default_rng(4).standard_normal(GE.DIM)
        center = P.join(theta, np.zeros(P.NPLAN))
        self.assertTrue(np.array_equal(P.scores(obs, q, center, [2, 5], set()), GE.scores(obs, q, theta)))
        self.assertEqual(P.act(obs, q, center, [2, 5], set()), GE.act(obs, q, theta))
        self.assertIs(P.scores(obs, q, np.zeros(P.DIM), [2, 5], set()), q)

    def test_features_rank_and_tried(self):
        z = P.features(5, [3, 1, 0], {1})
        self.assertEqual(z.shape, (5, P.NPLAN))
        self.assertTrue(np.array_equal(z[3], [1., 1.]))
        self.assertTrue(np.array_equal(z[1], [0., 0.]))
        self.assertTrue(np.allclose(z[0], [1., 1. / 3.]))
        self.assertTrue(np.array_equal(z[[2, 4]], np.zeros((2, 2))))

    def test_plan_term_is_scaled_by_live_spread(self):
        obs = obs_toy()
        q = np.random.default_rng(5).standard_normal(8).astype(np.float32)
        theta = np.random.default_rng(6).standard_normal(GE.DIM)
        phi = np.array([.3, -.2])
        order, tried = [4, 0, 6], {0}
        got = P.scores(obs, q, P.join(theta, phi), order, tried)
        s = np.std(np.asarray(q, np.float64)[obs["mask"]])
        want = GE.scores(obs, q, theta) + s * P.PLAN_SCALE * (P.features(8, order, tried) @ phi)
        self.assertTrue(np.allclose(got, want))
        self.assertEqual(P.PLAN_SCALE, 10.)

    def test_follow_walks_the_plan_then_the_policy(self):
        theta = np.random.default_rng(7).standard_normal(GE.DIM)
        order, center = [5, 2, 6], P.follow(theta)
        obs = obs_toy()
        q = np.random.default_rng(1).standard_normal(8).astype(np.float32)
        tried, got = set(), []
        for step in range(7):
            a = P.act(obs, q, center, order, tried)
            if step >= len(order):
                self.assertEqual(a, GE.act(obs, q, theta))
            got.append(a)
            tried.add(a)
            obs["mask"][a] = False
        self.assertEqual(got[:3], order)

    def test_masked_plan_slot_never_wins(self):
        got = walk(P.follow(np.zeros(GE.DIM)), [7, 1])
        self.assertNotIn(7, got)
        self.assertEqual(got[0], 1)

    def test_in_plan_weight_moves_plan_slots_up(self):
        theta = np.zeros(GE.DIM)
        base = walk(P.join(theta, [0., 0.]), [], steps=1)[0]
        late = [a for a in range(7) if a != base][-1]
        self.assertEqual(walk(P.join(theta, [100., 0.]), [late], steps=1)[0], late)
        self.assertEqual(walk(P.join(theta, [-100., 0.]), [base], steps=1)[0] != base, True)

    def test_split_join_follow(self):
        theta = np.arange(GE.DIM, dtype=float)
        c = P.join(theta, [1., 2.])
        self.assertEqual(P.DIM, GE.DIM + 2)
        t, ph = P.split(c)
        self.assertTrue(np.array_equal(t, theta))
        self.assertTrue(np.array_equal(ph, [1., 2.]))
        self.assertTrue(np.array_equal(P.split(P.follow(theta))[1], [0., P.FOLLOW]))
        with self.assertRaises(ValueError):
            P.split(theta)

    def test_directions_are_seeded_and_new(self):
        a, b = P.directions(1, 0), P.directions(1, 0)
        self.assertEqual(a.shape, (GE.PAIRS, P.DIM))
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, P.directions(1, 1)))
        self.assertFalse(np.array_equal(a, P.directions(2, 0)))
        self.assertFalse(np.allclose(a[:, :GE.DIM], GE.directions(1, 0)))
        self.assertTrue(np.array_equal(a, np.random.default_rng([20261119, 1, 0]).standard_normal((GE.PAIRS, P.DIM))))

    def test_control_matches_the_move_length(self):
        start = P.join(np.random.default_rng(8).standard_normal(GE.DIM), [0., 0.])
        final = start + np.random.default_rng(9).standard_normal(P.DIM) * .3
        r = P.control(2, start, final)
        self.assertAlmostEqual(float(np.linalg.norm(r - start)), float(np.linalg.norm(final - start)))
        self.assertFalse(np.allclose(r, final))
        self.assertTrue(np.array_equal(P.control(2, start, start), start))

    @frozen.needs("n1")
    def test_zero_phi_equals_rn_on_a_real_cell(self):
        env = RS.env_of("f2-n100-s10")
        import gen_model as M
        model = M.Model(RS.MODELS["U-s1"])
        theta = np.random.default_rng(10).standard_normal(GE.DIM) * .2
        st = env.initial
        for _ in range(3):
            obs = env.observation(st)
            q = model.predict(obs)[0]
            a = P.act(obs, q, P.join(theta, [0., 0.]), [0, 1, 2], set(st.attempted))
            self.assertEqual(a, GE.act(obs, q, theta))
            st = env.step(st, a)


    @frozen.needs("n1")
    def test_plan_is_omg_first_batch_on_a_real_cell(self):
        cell = "f3-n100-s10"
        env = RS.env_of(cell)
        plan = P.initial_plan(env, E.D.N3.Meta(env.dc))
        omg = next(r for r in RS.read(ROOT / "build/rn-search-1118/baselines.json") if r["cell"] == cell and r["arm"] == "OM-G")
        self.assertTrue(plan["sol_b_is_start"])
        self.assertEqual((len(plan["order"]), env.budget), (28, 30))
        self.assertEqual(omg["attempts"][:28], plan["order"])
        self.assertFalse(set(plan["order"]) & set(env.initial.sol))


class DriverTests(unittest.TestCase):
    def test_cell_sets_and_workers(self):
        self.assertEqual(O.TRAIN, RS.TRAIN100)
        self.assertEqual(len(O.TRAIN), 10)
        self.assertEqual(O.TEST, RS.T100 + RS.DEV250)
        self.assertFalse(set(O.TRAIN) & set(O.TEST))
        self.assertEqual(set(O.PREP), set(O.TRAIN) | set(O.TEST))
        self.assertLessEqual(sum(O.WORKERS[c] for c in O.TRAIN), 20)
        self.assertLessEqual(sum(O.WORKERS[c] for c in O.TEST), 18)
        self.assertNotIn("OM-L", O.FAST)

    def test_n_search_holds_phi_at_zero(self):
        o, n = O.search_directions("O", 3, 4), O.search_directions("N", 3, 4)
        self.assertTrue(np.array_equal(o[:, :GE.DIM], n[:, :GE.DIM]))
        self.assertTrue(np.all(n[:, GE.DIM:] == 0))
        self.assertTrue(np.any(o[:, GE.DIM:] != 0))

    def test_start_center(self):
        found = {"2": {"final": list(np.arange(GE.DIM, dtype=float))}}
        c = O.start_center(found, 2)
        self.assertTrue(np.array_equal(c[:GE.DIM], np.arange(GE.DIM)))
        self.assertTrue(np.array_equal(c[GE.DIM:], [0., 0.]))

    def test_prefix_ok(self):
        plan = {"order": [5, 3, 9]}
        self.assertTrue(O.prefix_ok(plan, {"attempts": [5, 3]}))
        self.assertTrue(O.prefix_ok(plan, {"attempts": [5, 3, 9, 7]}))
        self.assertFalse(O.prefix_ok(plan, {"attempts": [3, 5]}))
        self.assertTrue(O.prefix_ok({"order": []}, {"attempts": []}))
        self.assertFalse(O.prefix_ok({"order": []}, {"attempts": [2]}))

    def test_guard_follow(self):
        plans = {"a": {"order": [1, 2, 3], "budget": 3}, "b": {"order": [1], "budget": 3}}
        omg = {"a": {"attempts": [1, 2, 3], "sol": [7]}, "b": {"attempts": [1, 4, 5], "sol": [8]}}
        rows = [{"arm": "F-s1", "cell": "a", "attempts": [1, 2, 3], "sol": [7]},
                {"arm": "F-s1", "cell": "b", "attempts": [1, 6, 5], "sol": [9]},
                {"arm": "O-s1", "cell": "a", "attempts": [3, 2, 1], "sol": [7]}]
        self.assertEqual(O.guard_follow(rows, plans, omg), 1)
        rows[0]["sol"] = [6]
        with self.assertRaises(RuntimeError):
            O.guard_follow(rows, plans, omg)

    def test_guard_s_and_start(self):
        rn = {"rows": [{"cell": "c", "arm": "O-s1", "attempts": [1], "sol": [2]}], "alias": {"S-s1": "O-s1", "O-s1": "O-s1"}}
        self.assertEqual(O.guard_s([{"cell": "c", "arm": "S-s1", "attempts": [1], "sol": [2]}], rn), 1)
        with self.assertRaises(RuntimeError):
            O.guard_s([{"cell": "c", "arm": "S-s1", "attempts": [1], "sol": [3]}], rn)
        gen12 = [{"cell": "c", "seed": 1, "role": "center", "attempts": [4], "sol": [5]},
                 {"cell": "c", "seed": 1, "role": "cand", "attempts": [6], "sol": [5]}]
        rows = [{"cell": "c", "seed": 1, "role": "center", "search": s, "attempts": [4], "sol": [5]} for s in "ON"]
        self.assertEqual(O.guard_start(rows, gen12), 2)
        rows[1]["attempts"] = [6]
        with self.assertRaises(RuntimeError):
            O.guard_start(rows, gen12)

    def test_arms_of(self):
        def run(v):
            return {"model": "U-s%d" % v, "start": [0.] * P.DIM, "final": [1.] * P.DIM, "best": [2.] * P.DIM,
                    "follow": [3.] * P.DIM, "control": [4.] * P.DIM}
        found = {"O": {str(k): run(k) for k in O.SEEDS}, "N": {str(k): dict(run(k), final=[5.] * P.DIM) for k in O.SEEDS}}
        arms = O.arms_of(found)
        self.assertEqual(len(arms), len(O.ARMS) * len(O.SEEDS))
        want = {"S": 0., "O": 1., "B": 2., "F": 3., "R": 4., "N": 5.}
        for a, v in want.items():
            self.assertEqual(arms[f"{a}-s2"][0], "U-s2")
            self.assertTrue(np.all(arms[f"{a}-s2"][1] == v), a)

    def test_train_table(self):
        hist = [dict(gen=g, center_cells={c: g for c in O.TRAIN100}) for g in range(3)]
        found = {"O": {str(k): {"history": hist, "best_gen": 1} for k in O.SEEDS},
                 "N": {str(k): {"history": [dict(h, center_cells={c: 10 + h["gen"] for c in O.TRAIN100}) for h in hist]}
                       for k in O.SEEDS}}
        t = O.train_table(found, [{"cell": O.TRAIN100[0], "arm": "F-s1", "routed": 99}])
        c = O.TRAIN100[0]
        self.assertEqual((t[c]["S-s1"], t[c]["O-s1"], t[c]["B-s1"], t[c]["N-s1"], t[c]["F-s1"]), (0, 2, 1, 12, 99))


def tables(o100=0., o_train=0., n100=0., s100=0., f100=0., o_min=None):
    """Synthetic tables around fixed rivals: OM-G 70 per T100 cell (700) and 74 per TRAIN100 cell (740); OM-L 72 (720).
    Each arm's per-seed value is the given offset per cell; o_min sets seed 1's T100 offset of O."""
    base = {c: 70 for c in O.T100}
    train, test = {c: {} for c in O.TRAIN100}, {c: {} for c in O.TEST}
    for k in O.SEEDS:
        for c in O.TRAIN100:
            for a in O.ARMS:
                train[c][f"{a}-s{k}"] = 74 + (o_train if a == "O" else 0.)
        for c in O.T100:
            for a in O.ARMS:
                off = {"O": o100, "N": n100, "S": s100, "F": f100}.get(a, 0.)
                if a == "O" and k == 1 and o_min is not None:
                    off = o_min
                test[c][f"{a}-s{k}"] = base[c] + off
        for c in O.DEV250:
            for a in O.ARMS:
                test[c][f"{a}-s{k}"] = 180
    omg = {**{c: 74 for c in O.TRAIN100}, **{c: 70 for c in O.T100}, **{c: 183 for c in O.DEV250}}
    rivals = [{"cell": c, "arm": a, "routed": {"H": 66, "T4": 68, "PF-G": 69, "OM-L": 72}[a]}
              for c in O.T100 for a in ("H", "T4", "PF-G", "OM-L")]
    fast = {c: {"H": 170, "T4": 181, "PF-G": 175} for c in O.DEV250}
    return train, test, omg, rivals, fast


class GateTests(unittest.TestCase):
    def decide(self, **kw):
        return O.gate(*tables(**kw))

    def test_decision_rows(self):
        self.assertEqual(self.decide(o_train=.125)["decision"], "no-train")
        self.assertEqual(self.decide(o_train=.25, o100=-1., s100=-1.)["decision"], "overfit")
        self.assertEqual(self.decide(o_train=.25, o100=0., s100=-1.)["decision"], "above-S")
        self.assertEqual(self.decide(o_train=.25, o100=.25, s100=-1.)["decision"], "above-OM-G")
        self.assertEqual(self.decide(o_train=.25, o100=2.25, s100=-1.)["decision"], "pass")

    def test_g0_threshold_is_two_runs_over_omg_on_train100(self):
        g = self.decide(o_train=.25)
        self.assertEqual(g["omg"]["train100"], 740)
        self.assertTrue(g["checks"]["G0_train100_above_OMG"])
        self.assertFalse(self.decide(o_train=.1875)["checks"]["G0_train100_above_OMG"])

    def test_g3_uses_the_strongest_t100_rival(self):
        g = self.decide(o_train=.25, o100=2.125, s100=-1.)
        self.assertEqual(g["strongest_t100"], "OM-L")
        self.assertEqual(g["t100_rivals"]["OM-L"], 720)
        self.assertFalse(g["checks"]["G3_t100_above_strongest"])
        self.assertEqual(g["decision"], "above-OM-G")

    def test_g4_every_seed_above_omg(self):
        g = self.decide(o_train=.25, o100=3.5, s100=-1., o_min=-.125)
        self.assertTrue(g["checks"]["G3_t100_above_strongest"])
        self.assertFalse(g["checks"]["G4_every_seed_above_OMG"])
        self.assertEqual(g["decision"], "above-OM-G")

    def test_g5_needs_the_plan_share(self):
        g = self.decide(o_train=.25, o100=2.25, n100=2.125, s100=-1.)
        self.assertFalse(g["checks"]["G5_plan_share"])
        self.assertEqual(g["decision"], "above-OM-G")
        self.assertAlmostEqual(g["readings"]["O_minus_N_t100"], 1.25)

    def test_readings(self):
        g = self.decide(o_train=.25, o100=.5, s100=-1., f100=.25)
        rd = g["readings"]
        self.assertAlmostEqual(rd["O_minus_S_t100"], 15.)
        self.assertAlmostEqual(rd["F_minus_OMG_t100"], 2.5)
        self.assertAlmostEqual(rd["O_minus_OML_t100"], -15.)
        self.assertAlmostEqual(rd["O_minus_dev_best_dev250"], -6.)
        self.assertFalse(g["production_adoption"] or g["heldout_claim"] or g["kernel_checked"])


if __name__ == "__main__":
    unittest.main()
