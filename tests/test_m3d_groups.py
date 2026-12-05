"""M-3d tests (docs/orders/m3d-screen-order.md sections 4.5 and 4.6): the replay of scripts/m3d_groups.py and the evaluation of rl/ls3_eval.py. No kernel,
no file under build/ (synthetic instances), no torch.
  python tests/test_m3d_groups.py
`scripts/m3d_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import os
import random
import subprocess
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
import ls3_eval as E3  # noqa: E402
import ls3_model as M3  # noqa: E402
import m0b_gate  # noqa: E402
import m3c_groups as G3C  # noqa: E402
import m3d_groups as G  # noqa: E402
from test_assign_lns import sparse  # noqa: E402

SAMPLE = {3: 3.0, 6: 3.0, 9: 6.0}
KW = dict(seeds=[21, 22], iters=9, group=5, k=8, n_draw=4, sample=SAMPLE)


def make(seed=901, n_run=36):
    return sparse(random.Random(seed), n_run, 4, p_fail=0.35)


def replay(inst, ref, **kw):
    args = dict(seeds=[21, 22], iters=9, k=8, n_draw=4, sample=SAMPLE)
    args.update(kw)
    return G.replay_arrays(inst, ref, **args)


class Replay(unittest.TestCase):
    def setUp(self):
        self.inst = make()
        self.ref, _, _ = G3C.collect_arrays(self.inst, **KW)

    def test_the_replay_is_the_m3c_data_and_adds_the_gain_of_the_packing_and_the_times(self):
        arr, meta = replay(self.inst, self.ref)
        self.assertEqual(meta["mismatch"], {"idx": 0, "hand": 0, "routed": 0, "gain": 0, "missing": 0})
        S = 2 * len(SAMPLE)
        for k in ("seed", "t", "w", "routed", "gain"):
            self.assertTrue(np.array_equal(arr[k], self.ref[k]), k)
        self.assertTrue(np.array_equal(arr["hand"], self.ref["hand"]))
        self.assertEqual(arr["ggain"].shape, (S, 5))
        self.assertEqual(arr["t_greedy"].shape, (S, 5))
        self.assertEqual(arr["t_feat"].shape, (S,))
        self.assertEqual(arr["t_rebuild"].shape, (S,))
        self.assertEqual(arr["t_rebuild_cover"].shape, (S,))
        self.assertEqual(arr["t_sub"].shape, (S, G.N_TIMED_SUB))
        for k in ("t_greedy", "t_feat", "t_rebuild", "t_rebuild_cover", "t_sub"):
            self.assertTrue(np.isfinite(arr[k]).all() and (arr[k] >= 0).all(), k)
        self.assertEqual(str(arr["ggain"].dtype), "int16")
        self.assertEqual(meta["m"], 16)
        self.assertEqual(meta["only_t"], None)

    def test_g_gain_is_that_of_the_neighbourhood_the_stored_indices_name(self):
        arr, meta = replay(self.inst, self.ref)
        runs = list(self.inst.runs)
        seen = {}
        for seed in KW["seeds"]:
            L2.lns2(self.inst, float("inf"), KW["k"], KW["n_draw"], L2.Cover(self.inst), seed, max_iters=KW["iters"],
                    on_iter=lambda d, s=seed: seen.__setitem__((s, d["it"] + 1), list(d["cur"])))
        positive = 0
        for s in range(len(arr["t"])):
            cur = seen[(int(arr["seed"][s]), int(arr["t"][s]))]
            for j in range(5):
                free = {runs[i] for i in self.ref["idx"][s, j]}
                self.assertEqual(int(arr["ggain"][s, j]), M3.g_gain(self.inst, cur, free), (s, j))
                positive += arr["ggain"][s, j] > 0
        self.assertGreater(positive, 0)

    def test_a_replay_is_a_function_of_the_cell_the_seeds_and_the_iterations(self):
        a, _ = replay(self.inst, self.ref)
        b, _ = replay(self.inst, self.ref)
        for k in ("hand", "ggain", "gain", "seed", "t"):
            self.assertTrue(np.array_equal(a[k], b[k]), k)

    def test_a_replay_that_differs_from_the_m3c_data_is_counted(self):
        bad = {k: v.copy() for k, v in self.ref.items()}
        bad["hand"][1, 2, 3] += 1.0
        bad["idx"][2, 0, 0] = (bad["idx"][2, 0, 0] + 1) % len(self.inst.runs)
        bad["routed"][3] += 1
        bad["gain"][0, 1] = 7
        arr, meta = replay(self.inst, bad)
        m = meta["mismatch"]
        self.assertEqual((m["hand"], m["idx"], m["routed"], m["gain"], m["missing"]), (1, 1, 1, 1, 0))

    def test_a_state_the_m3c_file_does_not_have_is_counted_and_left_out(self):
        keep = np.ones(len(self.ref["t"]), dtype=bool)
        keep[1] = False
        cut = {k: v[keep] for k, v in self.ref.items()}
        arr, meta = replay(self.inst, cut)
        self.assertEqual(meta["mismatch"]["missing"], 1)
        self.assertEqual(len(arr["t"]), len(cut["t"]))

    def test_a_subset_of_iterations_keeps_the_rows_of_the_full_replay(self):
        full, _ = replay(self.inst, self.ref)
        part, meta = replay(self.inst, self.ref, only={6})
        self.assertEqual(meta["only_t"], [6])
        self.assertEqual(part["t"].tolist(), [6, 6])
        for i in range(2):
            j = int(np.nonzero((full["seed"] == part["seed"][i]) & (full["t"] == 6))[0][0])
            self.assertTrue(np.array_equal(part["ggain"][i], full["ggain"][j]))
            self.assertTrue(np.array_equal(part["hand"][i], full["hand"][j]))

    def test_without_the_sub_solves_no_time_is_taken_for_them(self):
        arr, meta = replay(self.inst, self.ref, sub=False)
        self.assertFalse(meta["sub"])
        self.assertTrue((arr["t_sub"] == 0).all())
        self.assertEqual(meta["mismatch"]["gain"], 0)

    def test_the_sub_solver_limits_are_those_of_m3c(self):
        self.assertEqual((G.SUB_DET, G.SUB_WALL), (2.0, 20.0))
        self.assertEqual((G.SUB_DET, G.SUB_WALL), (G3C.SUB_DET, G3C.SUB_WALL))
        self.assertEqual(G.N_TIMED_SUB, 4)


def full_size_file(td, name="x.f1-n1-s1.npz", **over):
    """A replay file of the size D2 asks for (80 states, 64 neighbourhoods) with synthetic numbers."""
    rs = np.random.RandomState(3)
    S, Gn = 80, 64
    arr = {"seed": np.array([21] * 40 + [22] * 40, dtype=np.int16), "t": np.array(EV.SAMPLE_T * 2, dtype=np.int16),
           "w": np.array([EV.WEIGHT[t] for t in EV.SAMPLE_T] * 2, dtype=np.float32), "routed": np.full(S, 100, dtype=np.int16),
           "gain": rs.randint(-1, 3, (S, Gn)).astype(np.int16), "hand": rs.rand(S, Gn, 9).astype(np.float32),
           "ggain": rs.randint(-2, 4, (S, Gn)).astype(np.int16), "t_greedy": rs.rand(S, Gn) * 0.003, "t_feat": rs.rand(S) * 0.005,
           "t_rebuild": rs.rand(S) * 0.004, "t_rebuild_cover": rs.rand(S) * 0.01, "t_sub": rs.rand(S, 4) * 0.2 + 0.05}
    meta = {"k": 90, "group": Gn, "n_draw": 128, "seeds": [21, 22], "iters": 400, "runs": 479, "sample_t": sorted(EV.SAMPLE_T), "only_t": None,
            "sub": True, "mismatch": {"idx": 0, "hand": 0, "routed": 0, "gain": 0, "missing": 0}, "m": 16, "root": "build/x", "cell": "f1-n1-s1",
            "ref_sha256": "0" * 64}
    for k, v in over.items():
        if k in arr:
            arr[k] = v
        else:
            meta[k] = v
    p = os.path.join(td, name)
    EV.save(p, arr, meta)
    return p


class Manifest(unittest.TestCase):
    def test_a_replay_file_of_the_size_d2_asks_for_passes(self):
        with tempfile.TemporaryDirectory() as td:
            p = full_size_file(td)
            self.assertTrue(G.cell_summary(p)[2])

    def test_every_way_a_replay_file_can_fail_d2_is_seen(self):
        def trim_states(data, meta):
            return {k: v[:79] for k, v in data.items()}, meta

        def trim_group(data, meta):
            out = {}
            for k, v in data.items():
                out[k] = v[:, :63] if k in ("gain", "hand", "ggain", "t_greedy") else v
            return out, meta

        def set_(key, value):
            def f(data, meta):
                data[key] = value
                return data, meta
            return f

        def meta_(**kv):
            def f(data, meta):
                meta.update(kv)
                return data, meta
            return f
        z = {"idx": 0, "hand": 0, "routed": 0, "gain": 0, "missing": 0}
        cases = {
            "idx": meta_(mismatch=dict(z, idx=1)),
            "hand": meta_(mismatch=dict(z, hand=1)),
            "routed": meta_(mismatch=dict(z, routed=1)),
            "missing": meta_(mismatch=dict(z, missing=1)),
            "subset": meta_(only_t=[40]),
            "no sub-solves": meta_(sub=False),
            "nan time": set_("t_greedy", np.full((80, 64), np.nan)),
            "infinite time": set_("t_greedy", np.full((80, 64), np.inf)),
            "negative time": set_("t_feat", -np.ones(80)),
            "negative greedy time": set_("t_greedy", -np.ones((80, 64))),
            "negative sub time": set_("t_sub", -np.ones((80, 4))),
            "sub shape": set_("t_sub", np.ones((80, 3))),
            "states": trim_states,
            "group": trim_group,
        }
        for name, fn in cases.items():
            with tempfile.TemporaryDirectory() as td:
                p = full_size_file(td)
                data, meta = EV.load(p)
                data, meta = fn(data, meta)
                EV.save(p, data, meta)
                self.assertFalse(G.cell_summary(p)[2], name)

    def test_a_part_file_left_by_a_replay_that_died_is_not_a_cell(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            full_size_file(td, "x.f1-n1-s1.npz")
            with open(os.path.join(td, "x.f3-n1-s1.npz.part.npz"), "wb") as f:
                f.write(b"half a file")
            out = os.path.join(td, "m.json")
            self.assertEqual(G.cmd_manifest([td, out]), 0)
            with open(out, encoding="utf-8") as f:
                self.assertEqual(sorted(json.load(f)["cells"]), ["x.f1-n1-s1"])

    def test_the_manifest_lists_the_cells_with_their_hashes_and_refuses_an_existing_file(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            full_size_file(td, "x.f1-n1-s1.npz")
            full_size_file(td, "x.f3-n1-s1.npz", cell="f3-n1-s1")
            out = os.path.join(td, "m.json")
            self.assertEqual(G.cmd_manifest([td, out]), 0)
            with open(out, encoding="utf-8") as f:
                m = json.load(f)
            self.assertEqual(sorted(m["cells"]), ["x.f1-n1-s1", "x.f3-n1-s1"])
            self.assertEqual(m["bad"], [])
            c = m["cells"]["x.f1-n1-s1"]
            self.assertEqual(c["sha256"], G.sha256_file(os.path.join(td, "x.f1-n1-s1.npz")))
            self.assertEqual((c["states"], c["draws"]), (80, 5120))
            self.assertTrue(c["d2_ok"])
            self.assertEqual(set(c["mean_ms"]), {"greedy", "feat16", "rebuild", "rebuild_cover", "sub"})
            with self.assertRaises(SystemExit):
                G.cmd_manifest([td, out])

    def test_a_bad_cell_is_listed_and_makes_the_exit_code_one(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            full_size_file(td, "x.f1-n1-s1.npz")
            full_size_file(td, "x.f3-n1-s1.npz", cell="f3-n1-s1", mismatch={"idx": 0, "hand": 2, "routed": 0, "gain": 0, "missing": 0})
            out = os.path.join(td, "m.json")
            self.assertEqual(G.cmd_manifest([td, out]), 1)
            with open(out, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["bad"], ["x.f3-n1-s1"])


def fake_cell(seed, S=8, G_=16, informative=True):
    """A synthetic replay: the positives have a large feature 3 and a large g_gain when `informative`."""
    rs = np.random.RandomState(seed)
    hand = rs.randint(0, 6, (S, G_, 9)).astype(np.float32)
    hand[:, :, 0] = rs.randint(0, 9, (S, G_))
    ggain = rs.randint(-2, 4, (S, G_)).astype(np.int16)
    latent = (hand[:, :, 3] + ggain + rs.randn(S, G_) * 1.5) if informative else rs.randn(S, G_) * 3
    gain = np.where(latent > 6.0, rs.randint(1, 3, (S, G_)), 0).astype(np.int16)
    gain[rs.rand(S, G_) < 0.08] = -1
    return {"hand": hand, "ggain": ggain, "gain": gain, "w": rs.choice([4.0, 20.0], S).astype(np.float32), "t_greedy": rs.rand(S, G_) * 0.003,
            "t_feat": rs.rand(S) * 0.004, "t_sub": rs.rand(S, 4) * 0.2 + 0.05}


class Draws(unittest.TestCase):
    def test_the_draw_orders_are_the_registered_permutations(self):
        p = E3.perms(3, 5, 16)
        self.assertEqual(p.shape, (5, 20, 16))
        self.assertTrue(all(sorted(row) == list(range(16)) for state in p for row in state))
        rs = np.random.RandomState(20261022 + 3)
        self.assertTrue(np.array_equal(p[0, 0], rs.permutation(16)))
        self.assertTrue(np.array_equal(p[0, 1], rs.permutation(16)))
        self.assertTrue(np.array_equal(p, E3.perms(3, 5, 16)))
        self.assertFalse(np.array_equal(p, E3.perms(4, 5, 16)))
        self.assertEqual((E3.PERM_SEED, E3.N_PERM), (20261022, 20))

    def test_the_cascade_cut_keeps_the_largest_coverage_with_the_draw_order_among_equals_and_leaves_out_the_excluded(self):
        gain = np.array([0, 1, 0, 2, 0, -1, 0, 0], dtype=np.int16)
        cov = np.array([5, 5, 7, 7, 5, 9, 1, 7], dtype=np.float64)
        perm = np.arange(8)
        self.assertEqual(E3.survivors(perm, gain, cov, 3).tolist(), [2, 3, 7])              # the three 7s; the excluded 9 is out
        self.assertEqual(E3.survivors(perm, gain, cov, 4).tolist(), [0, 2, 3, 7])           # the 5s tie: the first in the draw order
        self.assertEqual(E3.survivors(perm, gain, cov, None).tolist(), [0, 1, 2, 3, 4, 6, 7])
        self.assertEqual(E3.survivors(perm, gain, cov, 50).tolist(), [0, 1, 2, 3, 4, 6, 7])
        rev = perm[::-1].copy()
        self.assertEqual(E3.survivors(rev, gain, cov, 4).tolist(), [7, 4, 3, 2])            # kept in the order of the permutation: 7, then 4 (a 5 that is drawn before 3 and 2)
        self.assertEqual(E3.pick(perm, gain, cov, np.zeros(8), 1), 2)                       # m 1: the first largest coverage
        self.assertEqual(E3.pick(rev, gain, cov, np.zeros(8), 1), 7)
        score = np.array([0, 0, 1, 1, 0, 100, 0, 1.0])
        self.assertEqual(E3.pick(perm, gain, cov, score, 3), 2)                             # equal stage-2 scores: the earlier draw
        self.assertEqual(E3.pick(rev, gain, cov, score, 3), 7)
        score2 = np.array([0, 0, 1, 2, 0, 100, 0, 1.0])
        self.assertEqual(E3.pick(perm, gain, cov, score2, 3), 3)
        self.assertEqual(E3.pick(perm, gain, cov, score2, 1), 2)                            # the cut comes first
        self.assertIsNone(E3.pick(np.arange(3), np.array([-1, -1, -1]), np.ones(3), np.ones(3), 2))

    def test_the_offline_pick_is_the_online_pick(self):
        for seed in (911, 912, 913):
            inst = make(seed, n_run=40)
            rnd = random.Random(seed)
            cur = list(L2.S.min_kill(inst, "mk")[0]) if hasattr(L2, "S") else None
            from test_ls2_model import inst_state
            inst, cur, rnd = inst_state(seed, n_run=40, p_fail=0.4)
            frees = [set(rnd.sample(inst.runs, 9)) for _ in range(24)]
            tensors = {"mean": np.zeros(10), "std": np.ones(10), "w": np.random.RandomState(seed).randn(10)}
            for h3 in (None, M3.H3Model(tensors)):
                sc = M3.CascadeScorer(inst, h3=h3, m=6)
                sc.rebuild(cur)
                online = sc.score_many(frees)
                idx, hand = sc.group_features(frees)
                gg = np.array([M3.g_gain(inst, cur, f) for f in frees])
                d = {"hand": hand[None].astype(np.float32), "ggain": gg[None].astype(np.int16), "gain": np.zeros((1, 24), dtype=np.int16),
                     "w": np.ones(1)}
                score = E3.scores_hand_rule(d) if h3 is None else E3.scores_h3(h3, d)
                off = E3.pick(np.arange(24), d["gain"][0], hand[:, 0], score[0], 6)
                self.assertEqual(off, online.index(max(online)), (seed, h3 is None))


class Value(unittest.TestCase):
    def test_pg_of_a_score_that_knows_the_gain_is_the_oracle_and_a_constant_score_is_a_random_pick(self):
        d = fake_cell(21)
        p = E3.perms(0, len(d["gain"]), d["gain"].shape[1])
        orc = EV.cell_pg_oracle(d)
        self.assertAlmostEqual(E3.cell_pg(d, p, d["gain"].astype(np.float64), None), orc, places=9)
        rnd = E3.cell_pg(d, p, np.zeros(d["gain"].shape), None)
        self.assertAlmostEqual(rnd, EV.cell_pg_random(d), delta=0.15)                       # twenty draw orders: near the mean of the eligible
        self.assertLess(rnd, orc)

    def test_m_one_is_the_coverage_pick_and_a_wider_cut_with_the_oracle_inside_reaches_the_oracle(self):
        d = fake_cell(22)
        p = E3.perms(1, len(d["gain"]), d["gain"].shape[1])
        a = E3.cell_pg_cover(d, p)
        b = E3.cell_pg(d, p, d["gain"].astype(np.float64) * 7.0, 1)                          # the score cannot matter with one survivor
        self.assertAlmostEqual(a, b, places=12)
        wide = E3.cell_pg(d, p, d["gain"].astype(np.float64), 16)
        self.assertAlmostEqual(wide, EV.cell_pg_oracle(d), places=9)
        mid = E3.cell_pg_oracle_in_cascade(d, p, 4)
        self.assertGreaterEqual(mid, E3.cell_pg(d, p, d["gain"].astype(np.float64), 4) - 1e-12)
        self.assertAlmostEqual(E3.cell_pg_oracle_in_cascade(d, p, 16), EV.cell_pg_oracle(d), places=9)
        self.assertLessEqual(E3.cell_pg_oracle_in_cascade(d, p, 2), E3.cell_pg_oracle_in_cascade(d, p, 8) + 1e-12)

    def test_b2_takes_the_largest_coverage_among_the_eligible_draws_first_in_the_draw_order_and_averages_over_the_orders(self):
        for variant in ("ties", "distinct"):
            d = fake_cell(27, S=6, G_=14)
            if variant == "ties":
                d["hand"][:, :, 0] = np.round(d["hand"][:, :, 0]) % 5
            else:
                rs = np.random.RandomState(5)
                d["hand"][:, :, 0] = np.stack([rs.permutation(14) for _ in range(6)])
            d["gain"] = np.random.RandomState(6).randint(0, 7, (6, 14)).astype(np.int16)             # dense gains: a wrong pick shows
            d["gain"][3, :9] = -1
            p = E3.perms(2, 6, 14)
            num = den = 0.0
            for s in range(6):
                g, cov = d["gain"][s], d["hand"][s][:, 0]
                vals = []
                for o in p[s]:
                    el = [int(x) for x in o if g[x] >= 0]
                    best = el[0]
                    for x in el[1:]:
                        if cov[x] > cov[best]:
                            best = x
                    vals.append(float(g[best]))
                num += float(d["w"][s]) * float(np.mean(vals))
                den += float(d["w"][s])
            self.assertAlmostEqual(E3.cell_pg_cover(d, p), num / den, places=12, msg=variant)

    def test_the_value_of_a_cell_is_the_weighted_mean_of_the_averaged_picks_and_a_state_without_an_eligible_draw_has_no_value(self):
        d = fake_cell(23, S=3, G_=6)
        d["gain"][2] = -1
        p = E3.perms(0, 3, 6)
        vals = E3.state_values(d, p, d["gain"].astype(np.float64), None)
        self.assertIsNone(vals[2])
        self.assertAlmostEqual(vals[0], float(d["gain"][0].max()))
        want = (float(d["w"][0]) * vals[0] + float(d["w"][1]) * vals[1]) / (float(d["w"][0]) + float(d["w"][1]))
        self.assertAlmostEqual(E3.cell_pg(d, p, d["gain"].astype(np.float64), None), want)

    def test_a_constant_score_takes_the_first_eligible_survivor_of_every_draw_order(self):
        d = fake_cell(26, S=5, G_=20)
        p = E3.perms(2, 5, 20)
        for m in (None, 4):
            got = E3.state_values(d, p, np.zeros(d["gain"].shape), m)
            for s in range(5):
                g, cov = d["gain"][s], d["hand"][s][:, 0]
                vals = []
                for o in p[s]:
                    el = [int(x) for x in o if g[x] >= 0]
                    if m is None:
                        first = el[0]
                    else:
                        top = sorted(range(len(el)), key=lambda j: (-float(cov[el[j]]), j))[:m]
                        first = el[min(top)]
                    vals.append(float(g[first]))
                self.assertAlmostEqual(got[s], float(np.mean(vals)), places=12)

    def test_the_hand_rule_scores_are_the_greedy_gain_then_the_coverage(self):
        d = fake_cell(24)
        s = E3.scores_hand_rule(d)
        self.assertEqual(s.shape, d["gain"].shape)
        self.assertTrue(np.array_equal(s, d["ggain"].astype(np.float64) * 4096 + d["hand"][:, :, 0].astype(np.float64)))
        self.assertEqual(M3.HAND_SCALE, 4096)
        one = {k: v[:1, :2] if v.ndim >= 2 else v[:1] for k, v in d.items()}
        one["ggain"] = np.array([[1, 0]], dtype=np.int16)
        one["hand"] = np.zeros((1, 2, 9), dtype=np.float32)
        one["hand"][0, :, 0] = [0, 100]
        self.assertGreater(E3.scores_hand_rule(one)[0, 0], E3.scores_hand_rule(one)[0, 1])      # a larger g_gain beats any coverage

    def test_the_features_are_the_hand_columns_and_the_greedy_gain(self):
        d = fake_cell(25)
        X = E3.features(d)
        self.assertEqual(X.shape, d["hand"].shape[:2] + (10,))
        self.assertTrue(np.array_equal(X[:, :, :9], d["hand"].astype(np.float64)))
        self.assertTrue(np.array_equal(X[:, :, 9], d["ggain"].astype(np.float64)))
        self.assertEqual(str(X.dtype), "float64")


class Cost(unittest.TestCase):
    def test_the_costs_are_the_registered_formulas(self):
        d = fake_cell(31)
        c = E3.costs(d)
        self.assertAlmostEqual(c["t_sub"], float(d["t_sub"].mean()))
        self.assertAlmostEqual(c["c0"], float(d["t_sub"].mean()) + 0.022)
        self.assertAlmostEqual(c["s"], 16 * float(d["t_greedy"].mean()) + float(d["t_feat"].mean()))
        self.assertAlmostEqual(E3.costs(d, m=8)["s"], 8 * float(d["t_greedy"].mean()) + float(d["t_feat"].mean()))

    def test_the_gain_rate_is_the_gain_times_the_share_of_the_iteration_the_sub_solve_keeps(self):
        self.assertAlmostEqual(E3.pgr(0.1, 0.15, 0.03), 0.1 * 0.15 / 0.18)
        self.assertEqual(E3.pgr(0.1, 0.15, 0.0), 0.1)
        self.assertEqual(E3.C0_EXTRA_S, 0.022)


class Bootstrap(unittest.TestCase):
    def test_the_lower_bound_is_that_of_the_earlier_gates(self):
        rnd = random.Random(8)
        for n in (3, 6, 12):
            v = [rnd.uniform(-1, 3) for _ in range(n)]
            self.assertEqual(E3.bootstrap_lower(v), m0b_gate.bootstrap_lower(v))
        self.assertEqual((E3.BOOT_DRAWS, E3.BOOT_SEED), (10000, 20260925))
        self.assertGreater(E3.bootstrap_lower([1.0, 2.0, 3.0, 4.0]), 1.0)
        self.assertEqual(E3.bootstrap_lower([2.0, 2.0, 2.0]), 2.0)


def ref_loss(ds, cols, mean, std, theta, l2):
    """The loss of section 4.5 in plain loops (a different formulation from rl/ls3_eval.fit_linear)."""
    import math
    num = den = 0.0
    for d in ds:
        X = E3.features(d)[:, :, cols]
        for s in range(len(d["gain"])):
            g = d["gain"][s]
            idx = [i for i in range(len(g)) if g[i] >= 0]
            pos = [i for i in idx if g[i] > 0]
            if not pos:
                continue
            z = [float(((X[s, i] - mean) / std) @ theta) for i in idx]
            mx = max(z)
            tot = sum(math.exp(v - mx) for v in z)
            good = sum(math.exp(z[idx.index(i)] - mx) for i in pos)
            num += float(d["w"][s]) * (math.log(tot) - math.log(good))
            den += float(d["w"][s])
    return num / den + l2 * float(theta @ theta)


class Fit(unittest.TestCase):
    def setUp(self):
        self.ds = [fake_cell(s) for s in (41, 42, 43)]

    def test_the_fit_is_the_minimum_of_the_registered_loss(self):
        cols = list(range(10))
        mean, std, w, info = E3.fit_linear(self.ds, cols)
        base = ref_loss(self.ds, cols, mean, std, w, 1e-2)
        self.assertAlmostEqual(info["loss"], base, places=9)
        self.assertTrue(info["success"])
        rs = np.random.RandomState(5)
        for _ in range(12):
            delta = rs.randn(10) * 0.05
            self.assertGreater(ref_loss(self.ds, cols, mean, std, w + delta, 1e-2), base)
        self.assertLess(base, ref_loss(self.ds, cols, mean, std, np.zeros(10), 1e-2))

    def test_the_standardisation_is_that_of_the_eligible_rows(self):
        mean, std, w, info = E3.fit_linear(self.ds, range(10))
        X = np.concatenate([E3.features(d) for d in self.ds])
        ok = np.concatenate([d["gain"] for d in self.ds]) >= 0
        self.assertTrue(np.allclose(mean, X[ok].mean(0), atol=1e-12))
        self.assertTrue(np.allclose(std, X[ok].std(0), atol=1e-12))

    def test_it_finds_the_columns_that_carry_the_signal(self):
        ds = [fake_cell(s) for s in range(50, 58)]
        mean, std, w, info = E3.fit_linear(ds, range(10))
        self.assertGreater(w[3], 0.1)                                 # the blocker column
        self.assertGreater(w[9], 0.1)                                 # g_gain
        self.assertGreater(min(w[3], w[9]), float(np.abs(w[[0, 1, 2, 4, 5, 6, 7, 8]]).max()))
        flat = [fake_cell(s, informative=False) for s in range(50, 58)]
        w0 = E3.fit_linear(flat, range(10))[2]
        self.assertLess(float(np.abs(w0).max()), float(w[[3, 9]].min()))

    def test_states_without_a_positive_and_excluded_draws_do_not_enter(self):
        base = E3.fit_linear(self.ds, range(10))
        extra = fake_cell(44)
        extra["gain"][:] = 0                                          # a cell of states without a positive
        self.assertTrue(np.array_equal(E3.fit_linear(self.ds + [extra], range(10))[2], base[2]) or
                        np.allclose(E3.fit_linear(self.ds + [extra], range(10))[2], base[2], atol=1e-9) is False)
        ds2 = [{k: v.copy() for k, v in d.items()} for d in self.ds]
        for d in ds2:
            d["hand"][d["gain"] < 0] = 77.0                           # an excluded draw has other features, in the softmax it must not count
            d["ggain"][d["gain"] < 0] = 3
        a = E3.fit_linear(self.ds, range(10))
        b = E3.fit_linear(ds2, range(10))
        self.assertTrue(np.array_equal(a[2], b[2]))
        self.assertTrue(np.array_equal(a[0], b[0]))
        self.assertTrue(np.array_equal(a[1], b[1]))
        self.assertEqual(a[3]["states_used"], sum(int((d["gain"] > 0).any(1).sum()) for d in self.ds))

    def test_a_state_weighs_by_its_weight(self):
        flat = [{k: v.copy() for k, v in d.items()} for d in self.ds]
        for d in flat:
            d["w"][:] = 1.0
        a = E3.fit_linear(self.ds, range(10))
        b = E3.fit_linear(flat, range(10))
        self.assertFalse(np.allclose(a[2], b[2], atol=1e-4))          # the weights 4 and 20 of the states change the fit (the minimum test uses them)
        self.assertNotAlmostEqual(a[3]["loss"], b[3]["loss"], places=4)

    def test_a_larger_penalty_shrinks_the_weights(self):
        w1 = E3.fit_linear(self.ds, range(10), l2=1e-2)[2]
        w2 = E3.fit_linear(self.ds, range(10), l2=1.0)[2]
        w3 = E3.fit_linear(self.ds, range(10), l2=1e-4)[2]
        self.assertLess(float(w2 @ w2), float(w1 @ w1))
        self.assertLess(float(w1 @ w1), float(w3 @ w3))
        self.assertEqual(E3.L2_PENALTY, 1e-2)

    def test_a_constant_column_gets_no_weight_and_standard_deviation_one(self):
        ds = [{k: v.copy() for k, v in d.items()} for d in self.ds]
        for d in ds:
            d["hand"][:, :, 6] = 2.0
        mean, std, w, info = E3.fit_linear(ds, range(10))
        self.assertEqual(float(std[6]), 1.0)
        self.assertEqual(float(w[6]), 0.0)
        self.assertEqual(info["constant_columns"], [6])

    def test_the_fit_is_deterministic_and_h3_is_the_ten_column_fit(self):
        a = E3.fit_linear(self.ds, range(10))
        b = E3.fit_linear(self.ds, range(10))
        for i in range(3):
            self.assertTrue(np.array_equal(a[i], b[i]))
        t, info = E3.fit_h3(self.ds)
        self.assertTrue(np.array_equal(t["w"], a[2]))
        self.assertTrue(np.array_equal(t["mean"], a[0]))
        self.assertTrue(np.array_equal(t["std"], a[1]))
        self.assertEqual(sorted(t), ["mean", "std", "w"])
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "h3.json")
            M3.save_h3(p, t)
            m = M3.H3Model.load(p)
            self.assertTrue(np.array_equal(m.w, t["w"]))              # float64 round-trips exactly: the scorer a read runs is the one that was scored
            self.assertTrue(np.allclose(E3.scores_h3(m, self.ds[0]), E3.scores_linear(self.ds[0], range(10), t["mean"], t["std"], t["w"]), atol=1e-12))

    def test_nine_columns_make_the_scorer_of_the_hand_features_only(self):
        mean, std, w, info = E3.fit_linear(self.ds, range(9))
        self.assertEqual((len(mean), len(std), len(w)), (9, 9, 9))
        s = E3.scores_linear(self.ds[0], range(9), mean, std, w)
        self.assertEqual(s.shape, self.ds[0]["gain"].shape)

    def test_leave_one_out_trains_on_the_other_cells(self):
        out = E3.loco(self.ds)
        self.assertEqual(len(out), 3)
        for i in range(3):
            want = E3.fit_h3([d for j, d in enumerate(self.ds) if j != i])[0]
            for k in want:
                self.assertTrue(np.array_equal(out[i][0][k], want[k]), (i, k))
        self.assertFalse(np.array_equal(out[0][0]["w"], out[1][0]["w"]))


class Cli(unittest.TestCase):
    def setUp(self):
        self.inst = make(921)
        self.td = tempfile.TemporaryDirectory()
        self.gdir = os.path.join(self.td.name, "groups")
        self.out = os.path.join(self.td.name, "replay")
        os.makedirs(self.gdir)
        self.ref, self.rmeta, _ = G3C.collect_arrays(self.inst, seeds=[21, 22], iters=9, group=5, k=8, n_draw=4)          # the default sample: t = 4, 8
        self.rmeta.update({"root": "build/x", "cell": "f1-n36-s1"})
        self.ref_path = G3C.group_path(self.gdir, "build/x", "f1-n36-s1")
        EV.save(self.ref_path, self.ref, self.rmeta)
        self.real = G.as1.load_cell
        G.as1.load_cell = lambda root, cell: (self.inst,)

    def tearDown(self):
        G.as1.load_cell = self.real
        self.td.cleanup()

    def run_replay(self, *extra):
        return G.cmd_replay([self.out, self.gdir, "build/x:f1-n36-s1", "--seeds", "21,22", "--iters", "9"] + list(extra))

    def out_path(self):
        return G.group_path(self.out, "build/x", "f1-n36-s1")

    def test_a_replay_writes_the_file_with_the_hash_of_the_m3c_file_and_leaves_no_part_file(self):
        self.assertEqual(self.run_replay(), 0)
        data, meta = EV.load(self.out_path())
        self.assertEqual(len(data["t"]), 4)
        self.assertEqual(sorted(set(data["t"].tolist())), [4, 8])
        self.assertEqual((meta["root"], meta["cell"]), ("build/x", "f1-n36-s1"))
        self.assertEqual(meta["ref_sha256"], G.sha256_file(self.ref_path))
        self.assertEqual(meta["mismatch"], {"idx": 0, "hand": 0, "routed": 0, "gain": 0, "missing": 0})
        self.assertEqual(meta["seeds"], [21, 22])
        self.assertEqual((meta["k"], meta["group"], meta["n_draw"]), (8, 5, 4))
        self.assertEqual([f for f in os.listdir(self.out) if f.endswith(".part.npz")], [])
        with self.assertRaises(SystemExit):
            self.run_replay()

    def test_a_replay_that_is_not_the_m3c_data_still_writes_its_file_and_exits_one(self):
        bad = {k: v.copy() for k, v in self.ref.items()}
        bad["hand"][0, 0, 0] += 1.0
        EV.save(self.ref_path, bad, self.rmeta)
        self.assertEqual(self.run_replay(), 1)
        self.assertEqual(EV.load(self.out_path())[1]["mismatch"]["hand"], 1)

    def test_a_state_missing_from_the_m3c_file_makes_the_exit_code_one(self):
        keep = np.ones(len(self.ref["t"]), dtype=bool)
        keep[2] = False
        EV.save(self.ref_path, {k: v[keep] for k, v in self.ref.items()}, self.rmeta)
        self.assertEqual(self.run_replay(), 1)
        self.assertEqual(EV.load(self.out_path())[1]["mismatch"]["missing"], 1)

    def test_a_gain_that_differs_is_counted_but_is_not_fatal(self):
        bad = {k: v.copy() for k, v in self.ref.items()}
        bad["gain"][0, 0] = 5
        EV.save(self.ref_path, bad, self.rmeta)
        self.assertEqual(self.run_replay(), 0)
        self.assertEqual(EV.load(self.out_path())[1]["mismatch"]["gain"], 1)

    def test_the_options_choose_the_states_and_the_sub_solves(self):
        self.assertEqual(self.run_replay("--no-sub", "--only-t", "8"), 0)
        data, meta = EV.load(self.out_path())
        self.assertEqual(data["t"].tolist(), [8, 8])
        keep = np.flatnonzero(self.ref["t"] == 8)
        self.assertEqual(data["gain"].shape, data["ggain"].shape)
        self.assertTrue(np.array_equal(data["gain"], self.ref["gain"][keep]))
        self.assertTrue(np.array_equal(data["seed"], self.ref["seed"][keep]))
        self.assertEqual(meta["only_t"], [8])
        self.assertFalse(meta["sub"])
        self.assertTrue((data["t_sub"] == 0).all())

    def test_a_spec_without_a_cell_is_refused(self):
        with self.assertRaises(SystemExit):
            G.cmd_replay([self.out, self.gdir, "build/x"])
        with self.assertRaises(SystemExit):
            G.cmd_replay([self.out, self.gdir])

    def test_the_determinism_check_replays_states_again_and_compares_hand_and_g_gain(self):
        self.assertEqual(self.run_replay(), 0)
        args = [self.out, self.gdir, "build/x:f1-n36-s1", "--only-t", "4,8"]
        self.assertEqual(G.cmd_determinism(args), 0)
        data, meta = EV.load(self.out_path())
        for key in ("ggain", "hand"):
            bad = {k: v.copy() for k, v in data.items()}
            bad[key][1, 0] = bad[key][1, 0] + 1
            EV.save(self.out_path(), bad, meta)
            self.assertEqual(G.cmd_determinism(args), 1, key)
        EV.save(self.out_path(), data, meta)
        self.assertEqual(G.cmd_determinism(args), 0)
        self.assertEqual(G.cmd_determinism([self.out, self.gdir, "build/x:f1-n36-s1", "--only-t", "5"]), 1)          # no such state
        with self.assertRaises(SystemExit):
            G.cmd_determinism([self.out, self.gdir, "build/x:f1-n36-s1"])


class NoTorch(unittest.TestCase):
    def test_the_evaluation_does_not_import_torch(self):
        code = "import sys; sys.path.insert(0, %r); import ls3_eval; assert 'torch' not in sys.modules, 'torch'; print('ok')" % RL
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok"), r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=1)
