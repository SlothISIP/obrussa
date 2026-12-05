"""M-3c tests (docs/orders/m3c-learning-order.md section 4.4): the scorers L2 and H2 of rl/ls2_model.py. No kernel, no file under build/, no torch
(the torch side is checked through rl/ls2_train.py selftest).
  python tests/test_ls2_model.py
`scripts/m3c_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import json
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
import assign_scale as S  # noqa: E402
import ls_model as M  # noqa: E402
import ls2_model as M2  # noqa: E402
from test_assign_lns import sparse  # noqa: E402


def inst_state(seed, n_run=30, p_fail=0.3, tray_area=450.0):
    rnd = random.Random(seed)
    inst = sparse(rnd, n_run, 4, p_fail=p_fail, tray_area=tray_area)
    cur = list(S.min_kill(inst, "mk")[0])
    return inst, cur, rnd


def ref_profile(inst, cur, free):
    """[cov, p0..p3] by the definition, plain python."""
    cs = set(cur)
    pick_run = {c: inst.run_of[c] for c in cur}
    routed = set(pick_run.values())
    out = [0, 0, 0, 0, 0]
    for u in free:
        if u in routed:
            continue
        best = None
        for c in inst.by_run[u]:
            blockers = {pick_run[b] for b in inst.conf[c] & cs}
            if blockers <= set(free):
                if best is None or len(blockers) < best:
                    best = len(blockers)
        if best is not None:
            out[0] += 1
            out[1 + min(best, 3)] += 1
    return out


def ref_hand(inst, cur, free):
    """The nine hand features of a neighbourhood by the definition."""
    cs = set(cur)
    pick_run = {c: inst.run_of[c] for c in cur}
    routed = set(pick_run.values())
    blocks = set()
    for u in inst.runs:
        if u not in routed:
            for c in inst.by_run[u]:
                for b in inst.conf[c] & cs:
                    blocks.add(pick_run[b])
    m1 = m2 = blk = unr = 0
    for r in free:
        if r in routed:
            blk += 1 if r in blocks else 0
            continue
        unr += 1
        nb = min(len(inst.conf[c] & cs) for c in inst.by_run[r])
        m1 += 1 if nb <= 1 else 0
        m2 += 1 if nb <= 2 else 0
    p = ref_profile(inst, cur, free)
    return [p[0], m1, m2, blk, unr, p[1], p[2], p[3], p[4]]


def l2_tensors(d, seed, scale=0.4):
    rng = np.random.default_rng(seed)
    return {k: (rng.standard_normal(s) * scale).astype(np.float32) for k, s in M2.l2_shapes(d).items()}


def h2_tensors(seed):
    rng = np.random.default_rng(seed)
    return {"mean": rng.uniform(0, 3, 9).astype(np.float32), "std": rng.uniform(0.5, 2, 9).astype(np.float32),
            "w": rng.standard_normal(9).astype(np.float32)}


class Weights(unittest.TestCase):
    def test_a_weight_file_round_trips_and_its_id_is_the_fnv_of_its_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            t = l2_tensors(16, 1)
            p = os.path.join(td, "w.json")
            mid = M2.save_l2(p, t, 16, 1)
            self.assertTrue(mid.startswith("ls2-"))
            with open(p, "rb") as f:
                data = f.read()
            self.assertEqual(mid, "ls2-%016x" % M.fnv64(data))
            self.assertEqual(mid, M2.file_id(p))
            t2, d, cp = M2.load_l2_weights(p)
            self.assertEqual((d, cp), (16, 1))
            for k in t:
                self.assertTrue(np.array_equal(t2[k], t[k].astype(np.float64)), k)
            m = M2.L2Model.load(p)
            self.assertEqual(m.id, mid)
            h = os.path.join(td, "h.json")
            hid = M2.save_h2(h, h2_tensors(2))
            self.assertTrue(hid.startswith("h2-"))
            self.assertEqual(hid, M2.file_id(h))
            self.assertEqual(M2.H2Model.load(h).id, hid)
            self.assertNotEqual(mid, M2.save_l2(os.path.join(td, "w2.json"), l2_tensors(16, 2), 16, 1))
            self.assertNotEqual(mid, M2.save_l2(os.path.join(td, "w3.json"), t, 16, 0))        # cp is part of the file

    def test_a_file_of_another_kind_or_shape_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "w.json")
            M2.save_l2(p, l2_tensors(16, 3), 16, 1)
            h = os.path.join(td, "h.json")
            M2.save_h2(h, h2_tensors(4))
            with self.assertRaises(ValueError):
                M2.load_h2_weights(p)
            with self.assertRaises(ValueError):
                M2.load_l2_weights(h)
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            d["arch"]["cp"] = 2
            bad = os.path.join(td, "bad.json")
            with open(bad, "w", encoding="utf-8") as f:
                json.dump(d, f)
            with self.assertRaises(ValueError):
                M2.load_l2_weights(bad)
            t = l2_tensors(16, 5)
            t["head1.weight"] = t["head1.weight"][:, :-1]                       # the M-3b head width
            with self.assertRaises(AssertionError):
                M2.save_l2(os.path.join(td, "x.json"), t, 16, 1)
            with self.assertRaises(ValueError):                                 # an M-3b file is not an L2 file
                M2.load_l2_weights(os.path.join(REPO, "rl", "data", "m3b", "ls-caa9b57be50ab482.json"))

    def test_the_numpy_side_never_imports_torch(self):
        self.assertNotIn("torch", sys.modules)


class Profile(unittest.TestCase):
    def test_the_profile_is_the_definition_and_its_sum_is_the_coverage_score(self):
        seen = [0, 0, 0, 0, 0]
        for seed in (601, 602, 603, 604, 606, 607, 608, 609):
            inst, cur, rnd = inst_state(seed, n_run=34, p_fail=0.35 if seed < 605 else 0.5)
            cov = M2.Cover2(inst)
            cov.rebuild(cur)
            base = L2.Cover(inst)
            base.rebuild(cur)
            for _ in range(40):
                free = set(rnd.sample(inst.runs, rnd.choice((4, 8, 12, 20))))
                got = cov.profile(free)
                self.assertEqual(got, ref_profile(inst, cur, free), (seed, sorted(free)))
                self.assertEqual(got[0], sum(got[1:]))
                self.assertEqual(got[0], base.score(free))
                for i in range(5):
                    seen[i] += got[i]
        self.assertTrue(all(v > 0 for v in seen), seen)                          # every class p0..p3 is exercised

    def test_no_unrouted_run_in_the_neighbourhood_is_all_zero_and_the_full_set_covers_all_that_can_be(self):
        inst, cur, rnd = inst_state(605, n_run=30, p_fail=0.4)
        cov = M2.Cover2(inst)
        cov.rebuild(cur)
        routed = {inst.run_of[c] for c in cur}
        self.assertEqual(cov.profile(set(routed)), [0, 0, 0, 0, 0])
        self.assertEqual(cov.profile(set(inst.runs)), ref_profile(inst, cur, set(inst.runs)))
        self.assertGreater(cov.profile(set(inst.runs))[0], 0)


class Features(unittest.TestCase):
    def test_the_group_features_are_the_definition(self):
        for seed in (611, 612, 613):
            inst, cur, rnd = inst_state(seed, n_run=36, p_fail=0.35)
            sc = M2.Ls2Scorer(inst)
            sc.rebuild(cur)
            frees = [set(rnd.sample(inst.runs, 10)) for _ in range(16)]
            idx, hand = sc.group_features(frees)
            self.assertEqual(idx.shape, (16, 10))
            for i, f in enumerate(frees):
                self.assertEqual(sorted(sc.runs[j] for j in idx[i]), sorted(f))
                self.assertEqual(list(hand[i]), ref_hand(inst, cur, f), (seed, i))
            self.assertGreater(hand[:, 0].max(), 0)

    def test_neighbourhoods_of_different_sizes_are_refused(self):
        inst, cur, rnd = inst_state(615, n_run=36)
        sc = M2.Ls2Scorer(inst)
        sc.rebuild(cur)
        with self.assertRaises(AssertionError):
            sc.group_features([set(rnd.sample(inst.runs, 5)), set(rnd.sample(inst.runs, 6))])

    def test_a_set_and_the_same_runs_in_another_insertion_order_score_alike(self):
        inst, cur, rnd = inst_state(614, n_run=36)
        sc = M2.Ls2Scorer(inst, M2.L2Model(l2_tensors(16, 6), 16, 1))
        sc.rebuild(cur)
        f = set(rnd.sample(inst.runs, 10))
        g = set()
        for r in reversed(sorted(f)):
            g.add(r)
        self.assertEqual(sc.score(f), sc.score(g))


class Scorers(unittest.TestCase):
    def make(self, seed, d, cp):
        inst, cur, rnd = inst_state(seed, n_run=40, p_fail=0.35)
        model = M2.L2Model(l2_tensors(d, seed), d, cp)
        sc = M2.Ls2Scorer(inst, model)
        sc.rebuild(cur)
        frees = [set(rnd.sample(inst.runs, 9)) for _ in range(14)]
        return inst, cur, model, sc, frees

    def test_the_l2_logit_is_the_formula(self):
        for seed, d, cp in ((621, 16, 1), (622, 32, 1), (623, 16, 0)):
            inst, cur, model, sc, frees = self.make(seed, d, cp)
            got = sc.score_many(frees)
            t = {k: np.asarray(v, dtype=np.float64) for k, v in model.t.items()}
            X = sc.Xagg
            Z = np.maximum(np.maximum(X @ t["node1.weight"].T + t["node1.bias"], 0) @ t["node2.weight"].T + t["node2.bias"], 0)
            for f, g in zip(frees, got):
                h = np.array(ref_hand(inst, cur, f), dtype=np.float64)
                zb = Z[[sc.ri[r] for r in f]].mean(axis=0)
                u = np.concatenate([zb, [h[0] / 10.0, h[4] / len(f)], cp * h[5:9] / 10.0])
                y = np.maximum(u @ t["head1.weight"].T + t["head1.bias"], 0) @ t["head2.weight"].T + t["head2.bias"]
                self.assertAlmostEqual(g, float(y[0]), places=9)
            self.assertGreater(max(got) - min(got), 1e-6)

    def test_the_online_score_is_the_offline_score_from_the_stored_features(self):
        inst, cur, model, sc, frees = self.make(624, 16, 1)
        idx, hand = sc.group_features(frees)
        off = model.score_group(sc.Xagg, idx, hand)
        self.assertTrue(np.allclose(off, sc.score_many(frees), atol=1e-12))
        hm = M2.H2Model(h2_tensors(7))
        sh = M2.Ls2Scorer(inst, hmodel=hm)
        sh.rebuild(cur)
        self.assertTrue(np.allclose(hm.score_group(hand), sh.score_many(frees), atol=1e-12))

    def test_the_profile_columns_matter_only_with_cp_one(self):
        inst, cur, model1, sc1, frees = self.make(625, 16, 1)
        t = {k: v.copy() for k, v in model1.t.items()}
        m0 = M2.L2Model(t, 16, 0)
        idx, hand = sc1.group_features(frees)
        hand2 = hand.copy()
        hand2[:, 5:9] = hand[:, 5:9][::-1]
        self.assertFalse(np.array_equal(hand[:, 5:9], hand2[:, 5:9]))
        self.assertTrue(np.array_equal(m0.score_from_embedding(sc1.Z, idx, hand), m0.score_from_embedding(sc1.Z, idx, hand2)))
        self.assertFalse(np.allclose(model1.score_from_embedding(sc1.Z, idx, hand), model1.score_from_embedding(sc1.Z, idx, hand2)))

    def test_h2_is_the_standardised_linear_score(self):
        inst, cur, rnd = inst_state(626, n_run=36)
        tz = h2_tensors(8)
        sc = M2.Ls2Scorer(inst, hmodel=M2.H2Model(tz))
        sc.rebuild(cur)
        frees = [set(rnd.sample(inst.runs, 9)) for _ in range(10)]
        got = sc.score_many(frees)
        for f, g in zip(frees, got):
            h = np.array(ref_hand(inst, cur, f), dtype=np.float64)
            want = float(((h - tz["mean"].astype(np.float64)) / tz["std"].astype(np.float64)) @ tz["w"].astype(np.float64))
            self.assertAlmostEqual(g, want, places=9)

    def test_a_score_depends_on_the_picks_and_the_neighbourhood_only(self):
        inst, cur, model, sc, frees = self.make(627, 16, 1)
        a = sc.score_many(frees)
        sc2 = M2.Ls2Scorer(inst, model)
        sc2.rebuild(cur)
        self.assertEqual(a, sc2.score_many(frees))
        sc.rebuild(list(inst.legalize([inst.by_run[r][0] for r in inst.runs])))
        self.assertNotEqual(a, sc.score_many(frees))
        sc.rebuild(cur)
        self.assertEqual(a, sc.score_many(frees))

    def test_one_model_at_a_time(self):
        inst, cur, rnd = inst_state(628)
        with self.assertRaises(ValueError):
            M2.Ls2Scorer(inst, M2.L2Model(l2_tensors(16, 1), 16, 1), M2.H2Model(h2_tensors(1)))
        with self.assertRaises(ValueError):
            sc = M2.Ls2Scorer(inst)
            sc.rebuild(cur)
            sc.score_many([set(rnd.sample(inst.runs, 5))])


class InsideTheSearch(unittest.TestCase):
    def test_a_model_that_passes_the_coverage_through_ranks_like_the_b2_rule(self):
        inst, cur, rnd = inst_state(631, n_run=40, p_fail=0.35)
        d = 16
        t = {k: np.zeros(s, dtype=np.float32) for k, s in M2.l2_shapes(d).items()}
        t["head1.weight"][0, d] = 1.0                      # unit 0 reads the coverage / 10
        t["head2.weight"][0, 0] = 1.0
        sc = M2.Ls2Scorer(inst, M2.L2Model(t, d, 1))
        sc.rebuild(cur)
        cov = L2.Cover(inst)
        cov.rebuild(cur)
        for f in (set(rnd.sample(inst.runs, 10)) for _ in range(30)):
            self.assertAlmostEqual(sc.score(f), cov.score(f) / 10.0, places=12)
        sol_l, _ = L2.lns2(inst, 60.0, 8, 8, sc, 3, max_iters=12)
        sol_c, _ = L2.lns2(inst, 60.0, 8, 8, "cover", 3, max_iters=12)
        self.assertEqual(sorted(sol_l), sorted(sol_c))

    def test_both_scorers_run_a_search_and_replay_to_the_same_solution(self):
        for kind in ("l2", "h2"):
            inst, cur, rnd = inst_state(632, n_run=40, p_fail=0.35)
            sols = []
            for _ in range(2):
                sc = (M2.Ls2Scorer(inst, M2.L2Model(l2_tensors(16, 9), 16, 1)) if kind == "l2" else M2.Ls2Scorer(inst, hmodel=M2.H2Model(h2_tensors(9))))
                sol, info = L2.lns2(inst, 60.0, 8, 8, sc, 5, max_iters=10)
                self.assertTrue(inst.evaluate(sol)["valid"])
                sols.append(sorted(sol))
            self.assertEqual(sols[0], sols[1], kind)


if __name__ == "__main__":
    unittest.main(verbosity=1)
