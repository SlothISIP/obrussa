"""M-3b tests (docs/orders/m3b-ladder-order.md section 1.4): the learned neighbourhood scorer of rl/ls_model.py. No kernel, no file under
build/, no torch (the torch side is checked by tests/test_ls_torch.py through rl/ls_train.py selftest).
  python tests/test_ls_model.py
`scripts/m3b_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import hashlib
import math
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
import assign_scale as S  # noqa: E402
import ls_model as M  # noqa: E402
from test_assign_lns import sparse  # noqa: E402


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def inst_state(seed, n_run=30, p_fail=0.25, tray_area=450.0):
    rnd = random.Random(seed)
    inst = sparse(rnd, n_run, 4, p_fail=p_fail, tray_area=tray_area)
    cur = S.min_kill(inst, "mk")[0]
    return inst, list(cur), rnd


def ref_state(inst, cur):
    """The node features and the three operators by their definitions, plain python."""
    runs = inst.runs
    n = len(runs)
    ri = {r: i for i, r in enumerate(runs)}
    cs = set(cur)
    pick_run = {c: inst.run_of[c] for c in cur}
    routed = set(pick_run.values())
    adj = [[0.0] * n for _ in range(n)]
    for c in inst.ids:
        for b in inst.conf[c]:
            adj[ri[inst.run_of[c]]][ri[inst.run_of[b]]] = 1.0
    deg = [sum(row) for row in adj]
    x = [[0.0] * M.F_NODE for _ in range(n)]
    W = [[0.0] * n for _ in range(n)]
    for i, r in enumerate(runs):
        x[i][0] = 1.0 if r in routed else 0.0
        x[i][1] = 0.0 if r in routed else 1.0
        x[i][2] = math.log(1 + len(inst.by_run[r]))
        x[i][5] = deg[i] / 50.0
        if r not in routed:
            nb = [len(inst.conf[c] & cs) for c in inst.by_run[r]]
            x[i][3] = min(nb) / 5.0
            x[i][4] = sum(1 for v in nb if v <= 1) / len(nb)
            for c in inst.by_run[r]:
                for b in inst.conf[c] & cs:
                    W[i][ri[pick_run[b]]] += 1.0 / len(nb)

    def norm(A):
        out = []
        for row in A:
            s = sum(row)
            out.append([v / s if s > 0 else 0.0 for v in row])
        return np.array(out)
    As = norm(adj)
    Ain = norm(W)
    Aout = norm([[W[u][b] for u in range(n)] for b in range(n)])
    return np.array(x), As, Ain, Aout, W, ri


class Weights(unittest.TestCase):
    def test_a_weight_file_round_trips_and_its_id_is_the_fnv_of_its_bytes(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as tmp:
            for d, T in ((16, 1), (32, 2)):
                t = M.random_tensors(d, T, rng)
                p = os.path.join(tmp, "w%d%d.json" % (d, T))
                mid = M.save_weights(p, t, d, T)
                raw = read_bytes(p)
                self.assertEqual(mid, "ls-%016x" % M.fnv64(raw))
                self.assertEqual(mid, M.model_id(p))
                back, dd, TT = M.load_weights(p)
                self.assertEqual((dd, TT), (d, T))
                for k in t:
                    self.assertTrue(np.array_equal(back[k], t[k].astype(np.float64)), k)       # float32 written as the float64 it equals
                p2 = os.path.join(tmp, "again.json")
                self.assertEqual(M.save_weights(p2, back, d, T), mid)                           # the bytes do not depend on the run
                self.assertEqual(read_bytes(p2), raw)

    def test_the_fnv_matches_the_published_vectors(self):
        self.assertEqual(M.fnv64(b""), 0xcbf29ce484222325)
        self.assertEqual(M.fnv64(b"a"), 0xaf63dc4c8601ec8c)
        self.assertEqual(M.fnv64(b"foobar"), 0x85944171f73967e8)

    def test_a_bad_file_is_refused(self):
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as tmp:
            t = M.random_tensors(16, 1, rng)
            p = os.path.join(tmp, "w.json")
            M.save_weights(p, t, 16, 1)
            raw = read_bytes(p).decode()
            for name, bad in (("format", raw.replace(M.FORMAT, "other")), ("arch", raw.replace('"T":1', '"T":2')),
                              ("tensor", raw.replace("node1.bias", "node1.bias2"))):
                q = os.path.join(tmp, name + ".json")
                with open(q, "w", encoding="utf-8") as f:
                    f.write(bad)
                with self.assertRaises(ValueError, msg=name):
                    M.load_weights(q)
            with self.assertRaises(AssertionError):
                bad = dict(t)
                bad["head2.bias"] = np.zeros(3, dtype=np.float32)
                M.canonical_weights(bad, 16, 1)

    def test_the_input_width_follows_the_layer_count(self):
        self.assertEqual((M.in_dim(1), M.in_dim(2)), (24, 78))
        self.assertEqual(M.tensor_shapes(32, 2)["node1.weight"], (32, 78))
        self.assertEqual(M.tensor_shapes(16, 1)["head1.weight"], (16, 18))


class State(unittest.TestCase):
    def test_the_static_operator_is_the_run_adjacency_of_the_conflicts(self):
        for seed in (301, 302, 303):
            inst, cur, _ = inst_state(seed)
            sc = M.LsScorer(inst, None, 1)
            x, As, Ain, Aout, W, ri = ref_state(inst, cur)
            self.assertTrue(np.allclose(sc.A_s.toarray(), As))
            self.assertTrue(np.allclose(sc.deg / 50.0, x[:, 5]))
            self.assertGreater(sc.A_s.nnz, 0)

    def test_node_features_and_operators_are_their_definitions(self):
        for seed in (311, 312, 313):
            inst, cur, _ = inst_state(seed, p_fail=0.3)
            for T in (1, 2):
                sc = M.LsScorer(inst, None, T)
                sc.rebuild(cur)
                x, As, Ain, Aout, W, ri = ref_state(inst, cur)
                self.assertTrue(np.allclose(sc.x, x), (seed, T))
                ops = (As, Ain, Aout)
                blocks = [x] + [A @ x for A in ops]
                if T == 2:
                    for A in ops:
                        for B in ops:
                            blocks.append(B @ (A @ x))
                ref = np.concatenate(blocks, axis=1)
                self.assertEqual(sc.Xagg.shape, (len(inst.runs), M.in_dim(T)))
                self.assertTrue(np.allclose(sc.Xagg, ref, atol=1e-12), (seed, T))
                self.assertGreater(float(np.abs(Ain).sum()), 0)
                self.assertGreater(float(np.abs(Aout).sum()), 0)

    def test_block_rows_are_probability_vectors_and_in_and_out_are_transposed_supports(self):
        inst, cur, _ = inst_state(321, p_fail=0.3)
        x, As, Ain, Aout, W, ri = ref_state(inst, cur)
        routed = x[:, 0] == 1.0
        for i in range(len(inst.runs)):
            if routed[i]:
                self.assertEqual(Ain[i].sum(), 0.0)
            else:
                self.assertTrue(abs(Ain[i].sum() - 1.0) < 1e-12 or Ain[i].sum() == 0.0)
            self.assertTrue(abs(Aout[i].sum() - 1.0) < 1e-12 or Aout[i].sum() == 0.0)
        Wn = np.array(W)
        self.assertTrue(np.array_equal(Wn > 0, (Aout > 0).T))

    def test_the_state_follows_the_picks(self):
        inst, cur, rnd = inst_state(331)
        sc = M.LsScorer(inst, None, 2)
        sc.rebuild(cur)
        a = sc.Xagg.copy()
        other = inst.legalize([rnd.choice(inst.by_run[r]) for r in inst.runs])
        sc.rebuild(other)
        x, *_ = ref_state(inst, other)
        self.assertTrue(np.allclose(sc.x, x))
        self.assertFalse(np.allclose(a, sc.Xagg))
        sc.rebuild(cur)
        self.assertTrue(np.array_equal(a, sc.Xagg))

    def test_the_order_of_the_picks_does_not_matter(self):
        inst, cur, rnd = inst_state(332)
        sc = M.LsScorer(inst, None, 2)
        sc.rebuild(cur)
        a = sc.Xagg.copy()
        sc.rebuild(list(reversed(cur)))
        self.assertTrue(np.allclose(a, sc.Xagg, atol=1e-12))


def ref_scores(model, sc, frees):
    """The scores by their definition, plain python and numpy on one neighbourhood at a time."""
    out = []
    for f in frees:
        idx = [sc.ri[r] for r in f]
        z = model.embed(sc.Xagg)
        zbar = z[idx].mean(0)
        covn = sc.cov.score(f) / 10.0
        frac = sum(1.0 for i in idx if sc.unr[i] > 0.5) / len(idx)
        u = np.concatenate([zbar, [covn, frac]])
        h = np.maximum(u @ model.H1 + model.c1, 0.0)
        out.append(float(h @ model.H2[:, 0] + model.c2[0]))
    return out


class Scorer(unittest.TestCase):
    def make(self, seed, d=16, T=2):
        inst, cur, rnd = inst_state(seed, n_run=40, p_fail=0.25)
        model = M.LsModel(M.random_tensors(d, T, np.random.default_rng(seed)), d, T)
        sc = M.LsScorer(inst, model)
        sc.rebuild(cur)
        frees = [set(rnd.sample(inst.runs, 9)) for _ in range(12)]
        return inst, cur, model, sc, frees

    def test_the_scores_are_the_definition(self):
        for seed, d, T in ((341, 16, 1), (342, 32, 2)):
            inst, cur, model, sc, frees = self.make(seed, d, T)
            ref = ref_scores(model, sc, frees)
            got = sc.score_many(frees)
            self.assertTrue(np.allclose(ref, got, atol=1e-10), (seed, ref, got))
            for f, r in zip(frees, ref):
                self.assertAlmostEqual(sc.score(f), r, places=10)
            self.assertGreater(max(ref) - min(ref), 1e-6)                 # the weights do tell neighbourhoods apart

    def test_a_score_depends_on_the_picks_and_the_neighbourhood_only(self):
        inst, cur, model, sc, frees = self.make(343)
        a = sc.score_many(frees)
        sc2 = M.LsScorer(inst, model)
        sc2.rebuild(cur)
        self.assertEqual(a, sc2.score_many(frees))                          # a second scorer on the same state, bit for bit
        sc.rebuild(list(inst.legalize([inst.by_run[r][0] for r in inst.runs])))
        self.assertNotEqual(a, sc.score_many(frees))
        sc.rebuild(cur)
        self.assertTrue(np.allclose(a, sc.score_many(frees), atol=1e-12))

    def test_a_model_that_passes_the_coverage_through_ranks_like_the_b2_rule(self):
        inst, cur, rnd = inst_state(344, n_run=40, p_fail=0.3)
        d, T = 16, 1
        t = {k: np.zeros(s, dtype=np.float32) for k, s in M.tensor_shapes(d, T).items()}
        t["head1.weight"][0, d] = 1.0                      # unit 0 reads the coverage / 10
        t["head2.weight"][0, 0] = 1.0
        model = M.LsModel(t, d, T)
        sc = M.LsScorer(inst, model)
        sc.rebuild(cur)
        cov = L2.Cover(inst)
        cov.rebuild(cur)
        frees = [set(rnd.sample(inst.runs, 10)) for _ in range(40)]
        got = sc.score_many(frees)
        for f, g in zip(frees, got):
            self.assertAlmostEqual(g, cov.score(f) / 10.0, places=12)
        sol_l, il = L2.lns2(inst, 60.0, 8, 8, sc, 3, max_iters=12)
        sol_c, ic = L2.lns2(inst, 60.0, 8, 8, "cover", 3, max_iters=12)
        self.assertEqual(sorted(sol_l), sorted(sol_c))
        self.assertEqual((il["gain"], il["plateau"], il["version"]), (ic["gain"], ic["plateau"], ic["version"]))

    def test_a_scorer_runs_in_the_search_and_is_deterministic(self):
        inst, cur, model, sc, frees = self.make(345)
        a, ia = L2.lns2(inst, 60.0, 8, 16, sc, 2, max_iters=16)
        sc2 = M.LsScorer(inst, model)
        b, ib = L2.lns2(inst, 60.0, 8, 16, sc2, 2, max_iters=16)
        self.assertEqual(sorted(a), sorted(b))
        for key in ("iters", "gain", "plateau", "version", "rebuilds", "cut_iters"):
            self.assertEqual(ia[key], ib[key], key)
        self.assertEqual(ia["scorer"], "LsScorer")
        self.assertEqual(ia["legalized"], 0)
        self.assertTrue(inst.evaluate(a)["valid"])

    def test_the_hand_made_features_and_the_trainer_inputs(self):
        inst, cur, model, sc, frees = self.make(346)
        X, covn, frac, hand = sc.sample_inputs(frees)
        k = len(frees[0])
        self.assertEqual(X.shape, (len(frees), k, M.in_dim(2)))
        self.assertEqual(X.dtype, np.float32)
        cov = L2.Cover(inst)
        cov.rebuild(cur)
        x, As, Ain, Aout, W, ri = ref_state(inst, cur)
        routed = {inst.run_of[c] for c in cur}
        cs = set(cur)
        for j, f in enumerate(frees):
            self.assertAlmostEqual(covn[j], cov.score(f) / 10.0, places=12)
            unr = [r for r in f if r not in routed]
            self.assertAlmostEqual(frac[j], len(unr) / k, places=12)
            self.assertEqual(hand[j, 0], cov.score(f))
            mins = [min(len(inst.conf[c] & cs) for c in inst.by_run[r]) for r in unr]
            self.assertEqual(hand[j, 1], sum(1 for m in mins if m <= 1))
            self.assertEqual(hand[j, 2], sum(1 for m in mins if m <= 2))
            self.assertEqual(hand[j, 4], len(unr))
            blockers = {inst.run_of[b] for u in unr for c in inst.by_run[u] for b in inst.conf[c] & cs}
            self.assertEqual(hand[j, 3], len({r for r in f if r in blockers}))
            rows = [sc.ri[r] for r in sorted(f)]
            self.assertTrue(np.allclose(X[j], sc.Xagg[rows].astype(np.float32)))

    def test_the_blocker_features_stop_at_one_and_at_two(self):
        found = 0
        for seed in range(346, 366):                                           # states with an unrouted run of exactly three blockers are rare
            inst, cur, rnd = inst_state(seed, n_run=40, p_fail=0.25)
            sc = M.LsScorer(inst, None, 2)
            sc.rebuild(cur)
            cs = set(cur)
            routed = {inst.run_of[c] for c in cur}
            mins = {r: min(len(inst.conf[c] & cs) for c in inst.by_run[r]) for r in inst.runs if r not in routed}
            for r in [r for r, m in mins.items() if m == 3]:
                others = [x for x in inst.runs if x != r]
                f = {r} | set(rnd.sample(others, 8))
                X, covn, frac, hand = sc.sample_inputs([f])
                ms = [mins[x] for x in f if x in mins]
                self.assertEqual(hand[0, 1], sum(1 for m in ms if m <= 1))
                self.assertEqual(hand[0, 2], sum(1 for m in ms if m <= 2))
                self.assertLess(hand[0, 2], len(ms))                                # the run of three is not counted
                row = sc.ri[r]
                self.assertAlmostEqual(sc.x[row, 3], 3 / 5.0)
                found += 1
        self.assertGreater(found, 0)

    def test_the_search_loop_uses_the_batch_scorer_when_there_is_one(self):
        inst, cur, model, sc, frees = self.make(347)
        calls = {"many": 0, "one": 0}
        many, one = sc.score_many, sc.score

        def m(fs):
            calls["many"] += 1
            return many(fs)

        def o(f):
            calls["one"] += 1
            return one(f)

        sc.score_many, sc.score = m, o
        L2.lns2(inst, 60.0, 8, 8, sc, 1, max_iters=3)
        self.assertEqual(calls["many"], 3)
        self.assertEqual(calls["one"], 0)

    def test_no_torch_is_imported(self):
        code = "import sys; sys.path.insert(0, %r); import ls_model; assert 'torch' not in sys.modules, 'torch'" % RL
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-400:])


if __name__ == "__main__":
    unittest.main()
